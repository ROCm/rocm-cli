// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A stand-in for the two executables a Lemonade runtime installs: the `lemonade`
//! CLI and the `lemond` server.
//!
//! `@id:serve-lemonade-preparation-recovery` needs Lemonade's llama.cpp backend
//! install to fail deterministically, twice, so the scenario can pin the retry
//! count and the terminal recovery guidance. That failure used to be a
//! `#[cfg(feature = "e2e-test-hooks")]` branch compiled into the Lemonade engine
//! itself, plus a second one in `rocm serve` that waived its no-GPU pre-flight.
//! Driving it from here keeps both out of the binary under test: the CLI spawns
//! these as real subprocesses over the interface it uses for a real runtime, and
//! only the runtime is fake.
//!
//! The harness copies this one binary into a planted runtime directory under
//! both names, so the role is taken from `argv[0]`:
//!
//! - `lemond` -- the server `rocm serve` spawns. It has to stay alive (the
//!   CLI's readiness check polls the `lemonade` CLI, not this process) and
//!   answer `POST /api/v1/install` on the `--host`/`--port` it was given: the
//!   engine now sends the install request straight to `lemond` over HTTP
//!   rather than shelling out to `lemonade backends install` (ROCMAI-788), so
//!   the failure this scenario is about has to come from here.
//! - `lemonade` -- the CLI the engine shells out to. Two calls matter, and the
//!   real binary's contract for each is what this reproduces:
//!   - `--host H --port P status` -> exit 0, which is how the engine decides the
//!     server came up.
//!   - `backends` -> [`BACKENDS_TABLE`], the recipe/backend/status table the
//!     engine scrapes. Reporting `llamacpp rocm` as `installable` (not
//!     `installed`) is what makes the engine attempt an install rather than
//!     reuse one.

use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use e2e_cucumber::fixture_binary::FAKE_LEMONADE_INSTALL_REFUSAL;

/// What `lemonade backends` prints here.
///
/// A data file rather than a literal so the Lemonade engine's own unit tests
/// can `include_str!` the same file and check that the engine parses it into a
/// `llamacpp:rocm` install attempt.
const BACKENDS_TABLE: &str = include_str!("../../fixtures/lemonade_backends_table.txt");

fn main() -> ExitCode {
    // Copied rather than symlinked (self-hosted Windows runners commonly lack
    // SeCreateSymbolicLinkPrivilege), so the file name is the only role signal.
    let argv0 = std::env::args_os().next().unwrap_or_default();
    let role = Path::new(&argv0)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let args: Vec<String> = std::env::args().skip(1).collect();

    match role.as_str() {
        "lemond" => run_lemond(&args),
        "lemonade" => run_lemonade_cli(&args),
        other => {
            eprintln!(
                "fake-lemonade: copied to an unexpected name {other:?}; expected `lemond` or \
                 `lemonade`"
            );
            ExitCode::FAILURE
        }
    }
}

/// Stay alive until the engine that spawned us stops us, or is itself gone.
///
/// Exiting while the engine still runs would turn the scenario's expected
/// backend-install failure into a spurious "server exited" diagnosis. The
/// engine stops this process itself when the backend install fails:
/// `serve_router` in `engines/lemonade/src/router_serve.rs` runs backend
/// selection inside the block whose error calls `stop_server`. The exit rule in
/// [`lemond_should_exit`] is the backstop for an engine that never gets there
/// (killed, or crashed): on Unix the fake exits once it has been re-parented,
/// and on every platform after [`LEMOND_MAX_LIFETIME`], so no process is left
/// behind.
///
/// Also answers `POST /api/v1/install` on the `--host`/`--port` `args` gives it
/// ([`install_listener_addr`]), on a thread of its own: `rocm` now sends the
/// backend install request straight to `lemond` over HTTP instead of shelling
/// out to `lemonade backends install` (ROCMAI-788), so the planted refusal has
/// to come from there — see [`serve_install_refusals`]. A `lemond` spawned
/// without `--host`/`--port` (not how the engine spawns it) just stays alive.
fn run_lemond(args: &[String]) -> ExitCode {
    if let Some(addr) = install_listener_addr(args) {
        std::thread::spawn(move || serve_install_refusals(&addr));
    }
    #[cfg(unix)]
    let spawned_by = Some(std::os::unix::process::parent_id());
    #[cfg(not(unix))]
    let spawned_by = None;
    let started = std::time::Instant::now();
    loop {
        #[cfg(unix)]
        let parent_now = Some(std::os::unix::process::parent_id());
        #[cfg(not(unix))]
        let parent_now = None;
        if lemond_should_exit(started.elapsed(), spawned_by, parent_now) {
            return ExitCode::SUCCESS;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// The `--host`/`--port` pair `lemond` was spawned with.
///
/// Not `cli_call`'s pairwise walk: `spawn_lemond_unchecked` in
/// `engines/lemonade/src/process.rs` puts a runtime-dir path argument ahead of
/// `--host`/`--port` (the `lemonade` CLI calls `cli_call` reads never carry
/// one), and that odd positional throws off a walk that consumes two tokens at
/// a time — `--host`/`--port` then land in the *value* half of a pair instead
/// of the flag half, and are never matched. This scans one token at a time
/// instead, so a flag is found wherever it falls.
fn install_listener_addr(args: &[String]) -> Option<String> {
    let mut host = None;
    let mut port = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = Some(args[i + 1].clone());
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    Some(format!("{}:{}", host?, port?))
}

/// Answer every `POST /api/v1/install` on `addr` with an HTTP error, so
/// `rocm serve`'s install client (`install_backend_at` in
/// `engines/lemonade/src/backend_install.rs`) reports a refusal rather than a
/// connection failure. No route parsing: this `lemond` has exactly one caller
/// and one answer, both times it is asked.
fn serve_install_refusals(addr: &str) {
    let listener = match TcpListener::bind(addr) {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("fake-lemonade: lemond could not bind {addr} for the install route: {error}");
            return;
        }
    };
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        std::thread::spawn(move || answer_install_refusal(stream));
    }
}

fn answer_install_refusal(mut stream: TcpStream) {
    // Best-effort drain of the request so the client's write does not race a
    // `Connection: close` reset; the request is small (one JSON body) and
    // already in the kernel's receive buffer by the time a request reaches
    // this far, so one bounded read is enough. The body is never parsed: this
    // fake answers the same refusal to every request.
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let mut discard = [0_u8; 8192];
    let _ = stream.read(&mut discard);

    // Printed to this process's own stderr, not the HTTP response body: `lemond`'s
    // stdio is redirected into the service log (`spawn_lemond_unchecked`), which is
    // what the scenario's assertion reads to tell this fake's refusal apart from a
    // real runtime's. The response body stays a generic refusal instead, so the
    // marker is not *also* echoed back through `rocm serve`'s own error chain
    // (`Lemonade backend installation failed; retrying once: ...`, then again in its
    // `Caused by:` chain once the retry is exhausted) and double-counted there.
    eprintln!("{FAKE_LEMONADE_INSTALL_REFUSAL} for @id:serve-lemonade-preparation-recovery");

    let body = "{\"error\":\"fake-lemonade: refusing to install a backend\"}";
    let response = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
}

/// Whether the fake `lemond` should exit: once [`LEMOND_MAX_LIFETIME`] has
/// passed, or once its parent is no longer the process that spawned it (Unix
/// re-parenting). A platform that cannot see its parent passes `None` for both
/// and relies on the cap alone.
fn lemond_should_exit(elapsed: Duration, spawned_by: Option<u32>, parent_now: Option<u32>) -> bool {
    elapsed >= LEMOND_MAX_LIFETIME || spawned_by != parent_now
}

/// Backstop on the fake server's lifetime, for a parent that never exits or a
/// platform where re-parenting is not observable. The scenario finishes in
/// seconds, so this is far longer than any run needs.
const LEMOND_MAX_LIFETIME: Duration = Duration::from_mins(10);

fn run_lemonade_cli(args: &[String]) -> ExitCode {
    match cli_call(args) {
        CliCall::BackendsInstall => {
            // Fail loudly on stderr: the engine passes the child's stderr
            // through, and the scenario asserts this line to prove the install
            // it saw fail was this fake's rather than a real runtime's.
            eprintln!(
                "{FAKE_LEMONADE_INSTALL_REFUSAL} for @id:serve-lemonade-preparation-recovery"
            );
            ExitCode::FAILURE
        }
        CliCall::Backends => {
            print!("{BACKENDS_TABLE}");
            ExitCode::SUCCESS
        }
        // `status` succeeds, and so does any other subcommand: the scenario
        // never reaches model load, and failing here would mask the failure it
        // is actually asserting.
        CliCall::Status | CliCall::Other => ExitCode::SUCCESS,
    }
}

/// Which of the calls this fake answers `args` is.
#[derive(Debug, PartialEq, Eq)]
enum CliCall {
    Status,
    Backends,
    BackendsInstall,
    Other,
}

/// Classifies a `lemonade` call by its subcommand: the first word after the
/// global `--host H` and `--port P` options the engine passes ahead of it.
/// Matching the subcommand position, not a word anywhere in `args`, keeps an
/// argument that merely equals `status` or `backends` from being taken as one.
fn cli_call(args: &[String]) -> CliCall {
    let mut rest = args;
    while let [flag, _value, tail @ ..] = rest {
        if flag != "--host" && flag != "--port" {
            break;
        }
        rest = tail;
    }
    match rest {
        [command] if command == "status" => CliCall::Status,
        [command, action, ..] if command == "backends" && action == "install" => {
            CliCall::BackendsInstall
        }
        // Any other `backends` call lists, so a flag the engine may add later
        // still gets the table rather than an empty success.
        [command, ..] if command == "backends" => CliCall::Backends,
        _ => CliCall::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CliCall, LEMOND_MAX_LIFETIME, cli_call, install_listener_addr, lemond_should_exit,
    };
    use std::time::Duration;

    fn call(args: &[&str]) -> CliCall {
        cli_call(&args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>())
    }

    #[test]
    fn the_engine_calls_are_recognised_after_the_global_options() {
        assert_eq!(
            call(&["--host", "127.0.0.1", "--port", "8000", "status"]),
            CliCall::Status
        );
        assert_eq!(call(&["backends"]), CliCall::Backends);
        assert_eq!(call(&["backends", "--verbose"]), CliCall::Backends);
        assert_eq!(
            call(&[
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "backends",
                "install",
                "llamacpp:rocm",
            ]),
            CliCall::BackendsInstall
        );
    }

    #[test]
    fn the_fake_lemond_exits_when_reparented_or_past_its_cap() {
        let early = Duration::from_secs(1);
        assert!(!lemond_should_exit(early, Some(10), Some(10)));
        assert!(lemond_should_exit(early, Some(10), Some(1)));
        assert!(lemond_should_exit(LEMOND_MAX_LIFETIME, Some(10), Some(10)));
        // No parent to watch: only the cap ends it.
        assert!(!lemond_should_exit(early, None, None));
        assert!(lemond_should_exit(LEMOND_MAX_LIFETIME, None, None));
    }

    #[test]
    fn a_word_outside_the_subcommand_position_is_not_a_subcommand() {
        assert_eq!(call(&["pull", "status"]), CliCall::Other);
        assert_eq!(call(&["pull", "backends", "install"]), CliCall::Other);
        assert_eq!(call(&["--host", "status", "pull"]), CliCall::Other);
        assert_eq!(call(&["status", "extra"]), CliCall::Other);
        assert_eq!(call(&[]), CliCall::Other);
    }

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn the_install_listener_binds_the_hosts_own_host_and_port() {
        assert_eq!(
            install_listener_addr(&args(&["--host", "127.0.0.1", "--port", "11435"])),
            Some("127.0.0.1:11435".to_owned())
        );
    }

    /// `spawn_lemond_unchecked` puts the runtime-dir path ahead of `--host`;
    /// a walk that skips it one token at a time must still find the flags.
    #[test]
    fn a_leading_runtime_dir_argument_does_not_shift_the_flags_out_of_place() {
        assert_eq!(
            install_listener_addr(&args(&[
                "/runtime/dir",
                "--host",
                "127.0.0.1",
                "--port",
                "11435",
            ])),
            Some("127.0.0.1:11435".to_owned())
        );
    }

    #[test]
    fn a_lemond_spawned_without_host_or_port_answers_no_install_route() {
        assert_eq!(install_listener_addr(&args(&[])), None);
        assert_eq!(install_listener_addr(&args(&["--host", "127.0.0.1"])), None);
        assert_eq!(install_listener_addr(&args(&["--port", "11435"])), None);
    }
}
