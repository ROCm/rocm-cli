// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask remote-ssh`: check the assumptions `rocm remote` makes about the
//! tools it drives, against a real OpenSSH server rather than a stand-in.
//!
//! Scope, stated plainly: this exercises the *tools and their contracts* (ssh,
//! scp, the service listing, the serve config), not the Rust call paths of
//! `rocm remote`, which are unit-tested against a scripted transport. The
//! transport is private to a binary crate, so no integration test can reach it.
//! What is proven here is that the behaviour those unit tests assume is the
//! behaviour the real tools have. That the CLI itself works end to end against
//! the same container image is checked by the `@requires-docker` scenarios in
//! `tests/e2e-cucumber/features/remote.feature`.
//!
//! Requires `docker`, `ssh`, `scp` and `ssh-keygen`; `script` is used for one
//! check that is skipped without it. No GPU, no ROCm, no tailnet.
//!
//! The checks take a [`Machine`], so their pass and fail wiring is unit-tested
//! against an in-memory stand-in (`tests::StandIn`); [`SshMachine`] is the real
//! one, which only a run against the container exercises (CI's `remote-ssh` job).

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rocm_core::process::run_with_timeout;
use serde_json::Value;

use crate::paths;

/// The image built from [`FIXTURE_DIR`].
const IMAGE: &str = "rocm-remote-ssh-test";
/// The repo-relative directory holding the image's Dockerfile and its stand-ins.
const FIXTURE_DIR: &str = "tests/remote-ssh";
/// The key-only account the control channel uses.
const REMOTE_USER: &str = "root";
/// The account the Dockerfile gives a password, so the batch-mode check has
/// something real to refuse.
const PASSWORD_USER: &str = "prompt-only";
/// That account's password, as the Dockerfile sets it.
const PASSWORD_USER_SECRET: &str = "correct-horse";
/// Tools the run cannot start without.
const REQUIRED_TOOLS: [&str; 4] = ["docker", "ssh", "scp", "ssh-keygen"];

/// Where the stand-in `rocm` records the arguments it was run with.
const LAST_ARGV: &str = "/var/lib/fake-rocm/last-argv";
/// Where it records the API key it was handed in its environment.
const LAST_API_KEY: &str = "/var/lib/fake-rocm/last-api-key";
/// The environment variable `rocm serve` reads its API key from, and so the one
/// the remote shell exports after reading the key off stdin.
const API_KEY_ENV: &str = "ROCM_SERVE_API_KEY";
/// What the stand-in `tailscale` says to a `funnel` on a port Funnel cannot serve.
const FUNNEL_PORT_REFUSAL: &str = "funnel is only supported on ports 443, 8443 and 10000";

/// How many times to try to start the container on a port that was free a moment ago.
const PORT_ATTEMPTS: u32 = 10;
/// How many times to ask the container's sshd to answer before giving up.
const SSH_READY_ATTEMPTS: u32 = 60;
const SSH_READY_INTERVAL: Duration = Duration::from_millis(250);
/// The longest one `ssh` or `scp` call may take. The control channel's own
/// `ConnectTimeout=10` bounds a dead host; this bounds a remote command that
/// never returns.
const SSH_DEADLINE: Duration = Duration::from_mins(1);
/// How long the batch-mode refusal may take before it is read as a hang.
const BATCH_REFUSAL_DEADLINE: Duration = Duration::from_secs(20);
/// A refusal slower than this is not "prompt".
const PROMPT_REFUSAL: Duration = Duration::from_secs(15);
/// How long the same account is given to prompt for a password without batch mode.
const INTERACTIVE_DEADLINE: Duration = Duration::from_secs(15);
/// Image build, docker start and key setup. A build pulls a base image and
/// packages, so it is the long one.
const DOCKER_BUILD_DEADLINE: Duration = Duration::from_mins(15);
const DOCKER_DEADLINE: Duration = Duration::from_mins(2);

// ── Reporting ──────────────────────────────────────────────────────

/// The run's output and how many checks failed, in the shape `run.sh` printed.
struct Report<'a> {
    out: &'a mut dyn Write,
    failures: usize,
}

impl<'a> Report<'a> {
    fn new(out: &'a mut dyn Write) -> Self {
        Self { out, failures: 0 }
    }

    /// A write to a closed stdout is not a check failure and must not panic.
    fn line(&mut self, text: &str) {
        let _ = writeln!(self.out, "{text}");
    }

    fn section(&mut self, title: &str) {
        self.line("");
        self.line(title);
    }

    fn pass(&mut self, name: &str) {
        self.line(&format!("  ok    {name}"));
    }

    fn fail(&mut self, name: &str, detail: Option<&str>) {
        self.failures += 1;
        match detail {
            Some(detail) => self.line(&format!("  FAIL  {name} — {detail}")),
            None => self.line(&format!("  FAIL  {name}")),
        }
    }

    fn skip(&mut self, text: &str) {
        self.line(&format!("  skip  {text}"));
    }

    /// Compare an actual value with an expected one.
    fn expect(&mut self, name: &str, expected: &str, actual: &str) {
        if actual == expected {
            self.pass(name);
        } else {
            self.fail(
                name,
                Some(&format!("expected '{expected}', got '{actual}'")),
            );
        }
    }

    /// Assert a value contains a substring. For output whose exact wording is not
    /// the point but whose identity is: distinguishing a tool's own refusal from
    /// ssh failing for reasons of its own, say.
    fn expect_contains(&mut self, name: &str, needle: &str, haystack: &str) {
        if haystack.contains(needle) {
            self.pass(name);
        } else {
            self.fail(
                name,
                Some(&format!("expected to find '{needle}' in:\n{haystack}")),
            );
        }
    }

    /// Assert a property holds over a JSON document. `filter` is the property
    /// written as the `jq` filter it stands for, which is what a failure quotes.
    fn expect_json(&mut self, name: &str, filter: &str, document: &str, holds: fn(&Value) -> bool) {
        let held = serde_json::from_str::<Value>(document)
            .ok()
            .is_some_and(|value| holds(&value));
        if held {
            self.pass(name);
        } else {
            self.fail(name, Some(&format!("filter '{filter}' did not hold")));
        }
    }

    fn finish(&mut self) -> Result<()> {
        self.line("");
        if self.failures == 0 {
            self.line("all checks passed");
            Ok(())
        } else {
            let failures = self.failures;
            self.line(&format!("{failures} check(s) failed"));
            bail!("{failures} check(s) failed")
        }
    }
}

// ── JSON properties ────────────────────────────────────────────────
//
// What `run.sh` asked `jq -e` of each document. A value that is `null` or
// `false` is not a pass, as with `jq -e`.

const fn truthy(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false))
}

/// `.TCP."<port>"`: the forward for a port. Integer map keys serialize as
/// strings; a parser looking for a number would match nothing and report every
/// endpoint as absent.
fn tcp_entry<'a>(config: &'a Value, port: &str) -> Option<&'a Value> {
    config
        .get("TCP")?
        .get(port)
        .filter(|entry| !entry.is_null())
}

fn allow_funnel(config: &Value) -> Option<&serde_json::Map<String, Value>> {
    config.get("AllowFunnel")?.as_object()
}

fn listing_has_service_on(listing: &Value, port: u64) -> bool {
    let has_port = |entry: &Value| entry.get("port").and_then(Value::as_f64) == Some(port as f64);
    match listing {
        Value::Array(entries) => entries.iter().any(has_port),
        Value::Object(entries) => entries.values().any(has_port),
        _ => false,
    }
}

fn listing_lacks_service(listing: &Value, service_id: &str) -> bool {
    let is_service =
        |entry: &Value| entry.get("service_id").and_then(Value::as_str) == Some(service_id);
    match listing {
        Value::Array(entries) => !entries.iter().any(is_service),
        Value::Object(entries) => !entries.values().any(is_service),
        _ => false,
    }
}

// ── The machine ────────────────────────────────────────────────────

/// What a command run on the machine did.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Run {
    /// `None` when the command ended without an exit code (a signal).
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Run {
    /// Standard output as `$(...)` yields it: without its trailing newlines.
    fn text(&self) -> &str {
        self.stdout.trim_end_matches('\n')
    }

    /// Both streams, for output whose stream does not matter.
    fn combined(&self) -> String {
        format!("{}{}", self.stdout, self.stderr)
            .trim_end_matches('\n')
            .to_owned()
    }

    /// The run's standard output, or an error when it did not exit 0: a command
    /// whose failure would make the checks after it meaningless.
    fn require_success(self, what: &str) -> Result<String> {
        if self.code == Some(0) {
            Ok(self.text().to_owned())
        } else {
            bail!(
                "{what} failed ({}): {}",
                self.code
                    .map_or_else(|| "no exit code".to_owned(), |code| format!("exit {code}")),
                self.stderr.trim()
            )
        }
    }

    fn code_text(&self) -> String {
        self.code
            .map_or_else(|| "none".to_owned(), |code| code.to_string())
    }
}

impl From<Output> for Run {
    fn from(output: Output) -> Self {
        Self {
            code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        }
    }
}

/// How the batch-mode login to the password account ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchAttempt {
    code: Option<i32>,
    /// The deadline passed and the attempt was killed: it was waiting for input.
    timed_out: bool,
    elapsed: Duration,
}

/// What the same login did without batch mode, on a pty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interactive {
    /// It sat waiting for a password nobody would type.
    Hung,
    /// It ended on its own, with this exit code.
    GaveUp(Option<i32>),
    /// There is no `script` to allocate a pty with.
    NoScript,
}

/// The stand-in remote, as the checks see it.
trait Machine {
    /// Run `command` as the key-only account, the way the control channel does.
    /// An `Err` is a harness failure (the tool would not start, or never
    /// returned), not a check failing: a command that exits non-zero is a `Run`.
    fn run(&self, command: &str) -> Result<Run>;
    /// The same, with `input` on the command's standard input.
    fn run_with_stdin(&self, input: &str, command: &str) -> Result<Run>;
    /// Copy a file with `contents` to `remote_path` the way `rocm remote` does.
    fn copy_to(&self, contents: &str, remote_path: &str) -> Result<()>;
    /// Log in to the password account with batch mode on, giving it a password.
    fn password_account_batch(&self) -> Result<BatchAttempt>;
    /// Log in to it without batch mode, on a pty.
    fn password_account_interactive(&self) -> Result<Interactive>;
}

// ── The checks ─────────────────────────────────────────────────────

fn check_control_channel(machine: &dyn Machine, report: &mut Report) -> Result<()> {
    report.section("control channel");

    report.expect(
        "runs a command and returns its output",
        "hello",
        machine.run("echo hello")?.text(),
    );

    // A non-zero remote exit must be a readable outcome, not a transport
    // failure. Quoted as one string: ssh joins its arguments into a single
    // remote command, so `sh -c 'exit 7'` as separate arguments would reach the
    // remote as `sh -c exit 7` and run `exit` with an ignored argument.
    report.expect(
        "a non-zero remote exit arrives as an exit code",
        "7",
        &machine.run("exit 7")?.code_text(),
    );

    // The `--` guard: an argument starting with a dash must reach the remote
    // intact rather than being eaten by the local ssh.
    report.expect(
        "an argument starting with a dash reaches the remote",
        "--managed",
        machine.run("echo --managed")?.text(),
    );

    // The property behind passing a credential on stdin instead of in the command.
    report.expect(
        "a value piped in arrives on the remote's stdin",
        "sekrit",
        machine
            .run_with_stdin("sekrit", r#"IFS= read -r K; printf %s "$K""#)?
            .text(),
    );

    machine.copy_to("hello-from-here\n", "/tmp/pushed.txt")?;
    report.expect(
        "scp copies a file, taking its port as -P",
        "hello-from-here",
        machine.run("cat /tmp/pushed.txt")?.text(),
    );

    // Batch mode is what stops a status poll hanging forever on a host that wants
    // a password. The container has one account that genuinely asks for one, so
    // the two settings behave differently: against a key-only account both fail
    // for lack of a key and the check would prove nothing.
    //
    // Batch mode: refused immediately, without reading the password waiting on stdin.
    let attempt = machine.password_account_batch()?;
    if !attempt.timed_out && attempt.code != Some(0) {
        report.pass("an account that wants a password is refused, not prompted");
    } else {
        let rc = if attempt.timed_out {
            "124".to_owned()
        } else {
            attempt
                .code
                .map_or_else(|| "none".to_owned(), |code| code.to_string())
        };
        report.fail(
            "an account that wants a password is refused, not prompted",
            Some(&format!("rc={rc}")),
        );
    }
    if attempt.elapsed < PROMPT_REFUSAL {
        report.pass("and refused promptly");
    } else {
        report.fail(
            "and refused promptly",
            Some(&format!("took {}s", attempt.elapsed.as_secs())),
        );
    }

    // The counterfactual, which is what makes the check above mean anything: the
    // same account, the same server, without batch mode. ssh reads a password from
    // the terminal rather than from stdin, so this needs a pty to reproduce what a
    // user would hit, and there it sits waiting for input nobody will type, which
    // is precisely the hang batch mode exists to prevent. Hanging here is the
    // expected result.
    match machine.password_account_interactive()? {
        Interactive::Hung => {
            report.pass("and without batch mode the same host waits for input instead");
        }
        // Not a product failure: some ssh builds give up on a pty with no reader.
        // Reported as `skip`, not `pass`: this environment did not reproduce the
        // hang, so it demonstrated nothing, and calling that a pass would make the
        // check unable to fail for the property it exists to show.
        Interactive::GaveUp(code) => {
            let rc = code.map_or_else(|| "none".to_owned(), |code| code.to_string());
            report.skip(&format!(
                "batch-mode counterfactual (no hang to observe here, rc={rc})"
            ));
        }
        Interactive::NoScript => {
            report.skip("batch-mode counterfactual (no 'script' to allocate a pty)");
        }
    }
    Ok(())
}

fn check_service_registry(machine: &dyn Machine, report: &mut Report) -> Result<()> {
    report.section("service registry contract");

    machine
        .run("rocm serve m --managed --host 127.0.0.1 --port 11434")?
        .require_success("starting a service on the remote")?;
    let listing = machine
        .run("rocm services list --json")?
        .require_success("listing the remote's services")?;
    report.expect_json("the listing is JSON", ".", &listing, truthy);
    report.expect_json(
        "the started service appears on its port",
        ".[] | select(.port == 11434)",
        &listing,
        |listing| listing_has_service_on(listing, 11434),
    );

    // The credential must have travelled by stdin, not in the command line: both
    // machines expose command arguments in their process tables.
    report.expect(
        "the key reached the remote process",
        "sekrit-key",
        machine
            .run_with_stdin(
                "sekrit-key",
                &format!(
                    "IFS= read -r K; export {API_KEY_ENV}=\"$K\"; \
                     rocm serve m --port 11500 >/dev/null; cat {LAST_API_KEY}"
                ),
            )?
            .text(),
    );
    // Read so that failing to read it is loud: an unreadable file yields an empty
    // string, which trivially does not contain the key, so the absence check below
    // would pass having verified nothing. This is the check backing the claim that
    // a credential never reaches a process table, so it has to fail when it cannot
    // look.
    let recorded_argv = machine
        .run(&format!("cat {LAST_ARGV}"))?
        .require_success("reading the arguments the remote rocm last ran with")?;
    if recorded_argv.is_empty() {
        report.fail(
            "and never appeared in the command line",
            Some(&format!(
                "could not read {LAST_ARGV}, so nothing was actually checked"
            )),
        );
    } else if recorded_argv.contains("sekrit-key") {
        report.fail(
            "and never appeared in the command line",
            Some(&format!("found in: {recorded_argv}")),
        );
    } else {
        report.pass("and never appeared in the command line");
    }
    Ok(())
}

fn serve_status(machine: &dyn Machine) -> Result<String> {
    machine
        .run("tailscale serve status --json")?
        .require_success("reading the remote's serve config")
}

fn check_endpoint_publishing(machine: &dyn Machine, report: &mut Report) -> Result<()> {
    report.section("endpoint publishing");

    machine
        .run("tailscale serve --bg --tcp=8000 tcp://127.0.0.1:11434")?
        .require_success("publishing a port on the remote")?;
    let serve_config = serve_status(machine)?;
    // Integer map keys serialize as strings; a parser looking for a number would
    // match nothing and report every endpoint as absent.
    report.expect_json(
        "the published port is keyed as a string",
        ".TCP.\"8000\"",
        &serve_config,
        |config| tcp_entry(config, "8000").is_some_and(truthy),
    );
    report.expect_json(
        "it forwards to the model server's loopback port",
        ".TCP.\"8000\".TCPForward == \"127.0.0.1:11434\"",
        &serve_config,
        |config| {
            tcp_entry(config, "8000").and_then(|entry| entry.get("TCPForward"))
                == Some(&Value::String("127.0.0.1:11434".to_owned()))
        },
    );

    // The one that matters most. A publish is configuration, not a process: it
    // outlives reboots, so a withdrawal that quietly does nothing leaves a GPU
    // endpoint exposed with nothing tracking it.
    machine
        .run("tailscale serve --tcp=8000 off")?
        .require_success("withdrawing a port on the remote")?;
    report.expect_json(
        "withdrawing actually removes the forward",
        ".TCP.\"8000\" == null",
        &serve_status(machine)?,
        |config| tcp_entry(config, "8000").is_none(),
    );

    // Funnel is the hazard the publish path refuses over, and it lives in a
    // different key than the forwards do. Asserting its shape here is what lets the
    // `rocm remote serve` scenario that refuses a Funnel-exposed port mean
    // something: without it, a stand-in that wrote AllowFunnel in the wrong place
    // would make the CLI look correctly cautious while actually reading nothing.
    //
    // 443 rather than 8000: Funnel only serves 443, 8443 and 10000, so an
    // AllowFunnel entry for any other port is a document the daemon cannot produce.
    machine
        .run("tailscale funnel --tcp=443 on")?
        .require_success("allowing Funnel on the remote")?;
    let funnel_config = serve_status(machine)?;
    report.expect_json(
        "allowing Funnel is keyed host:port, not by port alone",
        ".AllowFunnel | keys | length == 1 and (.[0] | endswith(\":443\"))",
        &funnel_config,
        |config| {
            allow_funnel(config).is_some_and(|entries| {
                entries.len() == 1 && entries.keys().all(|key| key.ends_with(":443"))
            })
        },
    );
    report.expect_json(
        "and records it as allowed rather than merely present",
        ".AllowFunnel | to_entries[0].value == true",
        &funnel_config,
        |config| {
            allow_funnel(config).and_then(|entries| entries.values().next())
                == Some(&Value::Bool(true))
        },
    );
    report.expect_json(
        "and says nothing about a forward, which is a separate question",
        ".TCP.\"443\" == null",
        &funnel_config,
        |config| tcp_entry(config, "443").is_none(),
    );

    // Asserting on the message, not merely on a non-zero exit: the machine is
    // reached through ssh, and ssh fails non-zero for its own reasons too (a
    // dropped control socket, a missing fixture). Taking any failure as proof would
    // let a broken harness report this as passing.
    let refusal = machine.run("tailscale funnel --tcp=8000 on")?.combined();
    report.expect_contains(
        "a port Funnel cannot serve is refused",
        FUNNEL_PORT_REFUSAL,
        &refusal,
    );

    machine
        .run("tailscale funnel --tcp=443 off")?
        .require_success("turning Funnel off on the remote")?;
    report.expect_json(
        "turning Funnel off clears the exposure",
        "(.AllowFunnel // {}) | length == 0",
        &serve_status(machine)?,
        |config| match config.get("AllowFunnel") {
            None | Some(Value::Null | Value::Bool(false)) => true,
            Some(Value::Object(entries)) => entries.is_empty(),
            Some(_) => false,
        },
    );
    Ok(())
}

fn check_teardown(machine: &dyn Machine, report: &mut Report) -> Result<()> {
    report.section("teardown");
    machine
        .run("rocm services stop svc-fake-11434 --yes")?
        .require_success("stopping the service on the remote")?;
    let listing = machine
        .run("rocm services list --json")?
        .require_success("listing the remote's services")?;
    report.expect_json(
        "the stopped service leaves the registry",
        "map(select(.service_id == \"svc-fake-11434\")) | length == 0",
        &listing,
        |listing| listing_lacks_service(listing, "svc-fake-11434"),
    );
    Ok(())
}

/// Every check, in the order `run.sh` ran them, ending with the verdict.
fn run_checks(machine: &dyn Machine, report: &mut Report) -> Result<()> {
    check_control_channel(machine, report)?;
    check_service_registry(machine, report)?;
    check_endpoint_publishing(machine, report)?;
    check_teardown(machine, report)?;
    report.finish()
}

// ── The real machine ───────────────────────────────────────────────

/// The options the control channel builds: never prompt, fail fast. Host-key
/// checking is off only because the container is recreated with a new key every
/// run.
fn common_options(key: &Path) -> Vec<OsString> {
    let mut options: Vec<OsString> = [
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-i",
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    options.push(key.as_os_str().to_owned());
    options
}

/// `program` with the contents of `stdin_file` as its standard input, as one process.
///
/// The bounded executor gives every child a null stdin and, on a timeout, kills only
/// the child it started. So the program is not run as a stage of a pipeline, where
/// a timeout would kill the shell and leave the program running: `exec` makes the
/// shell become the program, with the file as its stdin, and the child the executor
/// kills is the program itself (`a_timed_out_call_with_stdin_leaves_no_child_behind`).
/// The file and the program travel as positional parameters, so neither is ever
/// parsed as shell text.
fn with_stdin_from(stdin_file: &Path, program: &str, arguments: Vec<OsString>) -> Command {
    let mut command = Command::new("sh");
    command
        .arg("-c")
        .arg(r#"stdin=$1; shift; exec "$@" < "$stdin""#)
        .arg("sh")
        .arg(stdin_file)
        .arg(program)
        .args(arguments);
    command
}

/// Whether `error` is the bounded executor's timeout, as opposed to a program
/// that would not start. Its text is the only thing that tells the two apart;
/// `a_timeout_is_recognised` runs a real timeout through this, and
/// `a_program_that_cannot_start_is_not_a_timeout` a spawn failure.
fn is_timeout(error: &anyhow::Error) -> bool {
    format!("{error:#}").contains("s timeout")
}

struct SshMachine {
    port: u16,
    key: PathBuf,
    scratch: PathBuf,
}

impl SshMachine {
    fn ssh_args(&self, control_master: bool, user: &str, command: &str) -> Vec<OsString> {
        let mut args = common_options(&self.key);
        if control_master {
            args.extend(
                ["-o", "ControlMaster=auto", "-o", "ControlPersist=60s"].map(OsString::from),
            );
        }
        args.extend(["-p".into(), self.port.to_string().into()]);
        args.push(format!("{user}@127.0.0.1").into());
        // `--` so a command starting with a dash reaches the remote intact.
        args.extend(["--".into(), command.into()]);
        args
    }

    fn ssh(&self, control_master: bool, command: &str) -> Command {
        let mut ssh = Command::new("ssh");
        ssh.args(self.ssh_args(control_master, REMOTE_USER, command));
        ssh
    }

    /// A scratch file holding `input`, to be a program's stdin through
    /// [`with_stdin_from`]. It is removed when dropped, which is after the call.
    fn stdin_file(&self, input: &str) -> Result<tempfile::NamedTempFile> {
        let mut file = tempfile::NamedTempFile::new_in(&self.scratch)
            .context("failed to make a stdin file")?;
        file.write_all(input.as_bytes())
            .context("failed to write a stdin file")?;
        Ok(file)
    }
}

impl Machine for SshMachine {
    fn run(&self, command: &str) -> Result<Run> {
        run_with_timeout(self.ssh(true, command), SSH_DEADLINE, "ssh").map(Run::from)
    }

    fn run_with_stdin(&self, input: &str, command: &str) -> Result<Run> {
        let args = self.ssh_args(false, REMOTE_USER, command);
        let stdin = self.stdin_file(input)?;
        run_with_timeout(
            with_stdin_from(stdin.path(), "ssh", args),
            SSH_DEADLINE,
            "ssh",
        )
        .map(Run::from)
    }

    fn copy_to(&self, contents: &str, remote_path: &str) -> Result<()> {
        let local = self.scratch.join("pushed.txt");
        fs::write(&local, contents)
            .with_context(|| format!("failed to write {}", local.display()))?;
        let mut scp = Command::new("scp");
        scp.args(common_options(&self.key))
            .args(["-P".into(), self.port.to_string()])
            .arg(&local)
            .arg(format!("{REMOTE_USER}@127.0.0.1:{remote_path}"));
        let run = Run::from(run_with_timeout(scp, SSH_DEADLINE, "scp")?);
        run.require_success("scp").map(|_| ())
    }

    fn password_account_batch(&self) -> Result<BatchAttempt> {
        let mut args = common_options(&self.key);
        args.extend(["-p".into(), self.port.to_string().into()]);
        args.push(format!("{PASSWORD_USER}@127.0.0.1").into());
        args.extend(["--".into(), "true".into()]);
        let stdin = self.stdin_file(&format!("{PASSWORD_USER_SECRET}\n"))?;
        let started = Instant::now();
        let outcome = run_with_timeout(
            with_stdin_from(stdin.path(), "ssh", args),
            BATCH_REFUSAL_DEADLINE,
            "ssh",
        );
        let elapsed = started.elapsed();
        match outcome {
            Ok(output) => Ok(BatchAttempt {
                code: output.status.code(),
                timed_out: false,
                elapsed,
            }),
            Err(error) if is_timeout(&error) => Ok(BatchAttempt {
                code: None,
                timed_out: true,
                elapsed,
            }),
            Err(error) => Err(error),
        }
    }

    fn password_account_interactive(&self) -> Result<Interactive> {
        if !on_path("script") {
            return Ok(Interactive::NoScript);
        }
        let ssh = format!(
            "ssh -o BatchMode=no -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
             -o LogLevel=ERROR -o NumberOfPasswordPrompts=1 -o ConnectTimeout=10 \
             -p {} {PASSWORD_USER}@127.0.0.1 -- true",
            self.port
        );
        let mut script = Command::new("script");
        script.args(["-qec", &ssh, "/dev/null"]);
        match run_with_timeout(script, INTERACTIVE_DEADLINE, "script") {
            Ok(output) => Ok(Interactive::GaveUp(output.status.code())),
            Err(error) if is_timeout(&error) => Ok(Interactive::Hung),
            Err(error) => Err(error),
        }
    }
}

// ── The container ──────────────────────────────────────────────────

/// Whether `path` is a file the harness can run: a regular file that carries an
/// execute bit where the platform has one.
fn is_runnable(path: &Path) -> bool {
    path.is_file() && is_executable(path)
}

/// Whether `name` can be started from one of the directories of `path`. The walk
/// of `PATH` is the shared one (`rocm_core::which_in`, the lookup `rocm examine`
/// uses): it skips empty entries, searches a `PATH` that is not Unicode and, on
/// Windows, tries the `PATHEXT` spellings. The harness adds only its own test of
/// what counts as the tool.
fn on_path_in(name: &str, path: &OsStr) -> bool {
    rocm_core::which_in(name, path, is_runnable)
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    fs::metadata(path).is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
}

/// Without an execute bit, a file on `PATH` is a candidate as it stands. `const`
/// because it reads nothing: clippy's `missing_const_for_fn` flags the stub on the
/// platforms that compile it, which the Unix build never sees.
#[cfg(not(unix))]
const fn is_executable(_path: &Path) -> bool {
    true
}

fn on_path(name: &str) -> bool {
    on_path_in(name, &std::env::var_os("PATH").unwrap_or_default())
}

/// The first of `tools` that `present` does not find.
fn first_missing<'a>(tools: &[&'a str], present: impl Fn(&str) -> bool) -> Option<&'a str> {
    tools.iter().copied().find(|tool| !present(tool))
}

/// Run `program` and fail with its own error text when it exits non-zero.
fn docker_checked(args: &[&str], deadline: Duration, label: &str) -> Result<Output> {
    let mut command = Command::new("docker");
    command.args(args);
    let output = run_with_timeout(command, deadline, label)?;
    if output.status.success() {
        Ok(output)
    } else {
        bail!(
            "{label} failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )
    }
}

/// A port that was free a moment ago. Only a candidate: the listener is closed
/// before docker uses the port, so another process can take it in between, which
/// is why [`start_on_a_free_port`] retries and why a caller never assumes it can
/// bind the port.
fn free_port() -> Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0))
        .context("failed to find a free port")?
        .local_addr()?
        .port())
}

/// The running container, removed when dropped so a failed run leaves none behind.
struct Container(String);

impl Drop for Container {
    fn drop(&mut self) {
        let _ = Command::new("docker").args(["rm", "-f", &self.0]).output();
    }
}

/// Start the stand-in on a loopback port, retrying if the port was taken between
/// picking it and publishing it.
///
/// An explicit host port, not an ephemeral one: some Docker setups do not forward
/// ephemeral or loopback-bound publications to the host at all. Loopback-only, with
/// no fallback: this image ships a password account (the Dockerfile's
/// `prompt-only`) so the batch-mode check has something real to refuse, and
/// falling back to an all-interfaces publish on a failed loopback bind would put
/// that guessable-password shell on the LAN instead of just failing.
fn start_on_a_free_port(name: &str) -> Result<(Container, u16)> {
    let mut last_error = String::new();
    for _ in 0..PORT_ATTEMPTS {
        let port = free_port()?;
        match docker_checked(
            &[
                "run",
                "-d",
                "--name",
                name,
                "-p",
                &format!("127.0.0.1:{port}:22"),
                IMAGE,
            ],
            DOCKER_DEADLINE,
            "docker run",
        ) {
            Ok(_) => return Ok((Container(name.to_owned()), port)),
            Err(error) => {
                last_error = format!("{error:#}");
                // A failed `run` can still leave the named container behind, which
                // would make every retry fail on the name rather than the port.
                drop(Container(name.to_owned()));
            }
        }
    }
    bail!("failed to start the stand-in remote after {PORT_ATTEMPTS} attempts: {last_error}")
}

/// Poll `probe` until it holds or `attempts` run out, sleeping between tries.
fn wait_until(attempts: u32, mut probe: impl FnMut() -> bool, sleep: impl Fn()) -> bool {
    for attempt in 0..attempts {
        if probe() {
            return true;
        }
        if attempt + 1 < attempts {
            sleep();
        }
    }
    false
}

fn run_harness(out: &mut dyn Write) -> Result<()> {
    if let Some(tool) = first_missing(&REQUIRED_TOOLS, on_path) {
        bail!("missing required tool: {tool}");
    }
    let fixtures = paths::workspace_root()?.join(FIXTURE_DIR);
    let scratch = tempfile::tempdir().context("failed to make a scratch directory")?;

    let _ = writeln!(out, "building the stand-in remote");
    // ROCM_TEST_APK_REPOS lets a network that intercepts TLS point the package
    // manager at plain-HTTP mirrors. Unset everywhere else, which is the default.
    let apk_flags = std::env::var("ROCM_TEST_APK_REPOS").unwrap_or_default();
    docker_checked(
        &[
            "build",
            "-q",
            "--build-arg",
            &format!("APK_REPO_FLAGS={apk_flags}"),
            "-t",
            IMAGE,
            &fixtures.to_string_lossy(),
        ],
        DOCKER_BUILD_DEADLINE,
        "docker build",
    )?;

    let (container, port) = start_on_a_free_port(&format!("{IMAGE}-{}", std::process::id()))?;
    let _ = writeln!(out, "starting it on port {port}");

    let key = scratch.path().join("id");
    let mut keygen = Command::new("ssh-keygen");
    keygen.args(["-q", "-t", "ed25519", "-N", "", "-f"]);
    keygen.arg(&key).args(["-C", "rocm-remote-test"]);
    let keygen = run_with_timeout(keygen, DOCKER_DEADLINE, "ssh-keygen")?;
    Run::from(keygen).require_success("ssh-keygen")?;
    let public_key = key.with_extension("pub");
    let install = with_stdin_from(
        &public_key,
        "docker",
        [
            "exec",
            "-i",
            container.0.as_str(),
            "sh",
            "-c",
            "cat >> /root/.ssh/authorized_keys",
        ]
        .map(OsString::from)
        .to_vec(),
    );
    Run::from(run_with_timeout(install, DOCKER_DEADLINE, "docker exec")?)
        .require_success("authorizing the test key")?;
    docker_checked(
        &[
            "exec",
            &container.0,
            "chmod",
            "600",
            "/root/.ssh/authorized_keys",
        ],
        DOCKER_DEADLINE,
        "docker exec",
    )?;

    let machine = SshMachine {
        port,
        key,
        scratch: scratch.path().to_path_buf(),
    };
    // Wait for sshd rather than sleeping a fixed amount.
    let ready = wait_until(
        SSH_READY_ATTEMPTS,
        || machine.run("true").is_ok_and(|run| run.code == Some(0)),
        || std::thread::sleep(SSH_READY_INTERVAL),
    );
    if !ready {
        bail!("the stand-in remote never accepted a connection");
    }

    let mut report = Report::new(out);
    let result = run_checks(&machine, &mut report);
    drop(container);
    result
}

/// `cargo xtask remote-ssh`.
pub(crate) fn run() -> Result<()> {
    run_harness(&mut std::io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    /// A way the in-memory stand-in can differ from the real one, so a check is
    /// shown to fail when the property it guards is broken.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Quirk {
        NonZeroExitReadsAsZero,
        DashArgumentEaten,
        StdinDropped,
        ScpDropsTheFile,
        BatchModePrompts,
        BatchModeSlow,
        ServiceNotListed,
        KeyNeverArrives,
        KeyLeaksIntoArguments,
        ArgumentsUnreadable,
        ForwardNotListed,
        ForwardKeyedByNumber,
        WithdrawDoesNothing,
        FunnelKeyedByPortAlone,
        FunnelRecordedAsFalse,
        FunnelAnyPort,
        FunnelOffDoesNothing,
        StopLeavesTheService,
    }

    /// An in-memory machine answering the exact commands the checks send, the way
    /// the real stand-ins do, with optional deviations.
    struct StandIn {
        quirk: Option<Quirk>,
        interactive: Interactive,
        state: RefCell<State>,
    }

    #[derive(Default)]
    struct State {
        services: BTreeSet<u16>,
        forwards: BTreeMap<String, String>,
        funnel: BTreeSet<String>,
        last_argv: String,
        last_key: String,
        copied: String,
    }

    fn ok(stdout: &str) -> Run {
        Run {
            code: Some(0),
            stdout: stdout.to_owned(),
            stderr: String::new(),
        }
    }

    impl StandIn {
        fn new(quirk: Option<Quirk>) -> Self {
            Self {
                quirk,
                interactive: Interactive::Hung,
                state: RefCell::new(State::default()),
            }
        }

        fn is(&self, quirk: Quirk) -> bool {
            self.quirk == Some(quirk)
        }

        fn serve_config(&self) -> String {
            let state = self.state.borrow();
            let mut config = serde_json::Map::new();
            if !state.forwards.is_empty() && !self.is(Quirk::ForwardNotListed) {
                let mut tcp = serde_json::Map::new();
                for (port, target) in &state.forwards {
                    let value = if self.is(Quirk::ForwardKeyedByNumber) {
                        // A number where the daemon writes a string key's value.
                        serde_json::json!(port.parse::<u64>().unwrap_or(0))
                    } else {
                        serde_json::json!({ "TCPForward": target })
                    };
                    tcp.insert(port.clone(), value);
                }
                config.insert("TCP".into(), Value::Object(tcp));
            }
            if !state.funnel.is_empty() {
                let mut allow = serde_json::Map::new();
                for port in &state.funnel {
                    let key = if self.is(Quirk::FunnelKeyedByPortAlone) {
                        port.clone()
                    } else {
                        format!("fake-gpu.tail1234.ts.net:{port}")
                    };
                    allow.insert(key, Value::Bool(!self.is(Quirk::FunnelRecordedAsFalse)));
                }
                config.insert("AllowFunnel".into(), Value::Object(allow));
            }
            Value::Object(config).to_string()
        }

        fn service_listing(&self) -> String {
            if self.is(Quirk::ServiceNotListed) {
                return "[]".to_owned();
            }
            let entries: Vec<Value> = self
                .state
                .borrow()
                .services
                .iter()
                .map(|port| serde_json::json!({ "service_id": format!("svc-fake-{port}"), "port": port }))
                .collect();
            Value::Array(entries).to_string()
        }
    }

    impl Machine for StandIn {
        fn run(&self, command: &str) -> Result<Run> {
            let mut state = self.state.borrow_mut();
            Ok(match command {
                "echo hello" => ok("hello\n"),
                "true" => ok(""),
                "exit 7" => Run {
                    code: Some(if self.is(Quirk::NonZeroExitReadsAsZero) {
                        0
                    } else {
                        7
                    }),
                    stdout: String::new(),
                    stderr: String::new(),
                },
                "echo --managed" => ok(if self.is(Quirk::DashArgumentEaten) {
                    "\n"
                } else {
                    "--managed\n"
                }),
                "cat /tmp/pushed.txt" => ok(&state.copied),
                "rocm serve m --managed --host 127.0.0.1 --port 11434" => {
                    state.services.insert(11434);
                    state.last_argv = command.trim_start_matches("rocm ").to_owned();
                    ok("started svc-fake-11434\n")
                }
                "rocm services list --json" => {
                    drop(state);
                    ok(&self.service_listing())
                }
                "rocm services stop svc-fake-11434 --yes" => {
                    if !self.is(Quirk::StopLeavesTheService) {
                        state.services.remove(&11434);
                    }
                    ok("stopped svc-fake-11434\n")
                }
                "cat /var/lib/fake-rocm/last-argv" => ok(if self.is(Quirk::ArgumentsUnreadable) {
                    ""
                } else {
                    &state.last_argv
                }),
                "tailscale serve --bg --tcp=8000 tcp://127.0.0.1:11434" => {
                    state
                        .forwards
                        .insert("8000".into(), "127.0.0.1:11434".into());
                    ok("")
                }
                "tailscale serve --tcp=8000 off" => {
                    if !self.is(Quirk::WithdrawDoesNothing) {
                        state.forwards.remove("8000");
                    }
                    ok("")
                }
                "tailscale serve status --json" => {
                    drop(state);
                    ok(&self.serve_config())
                }
                "tailscale funnel --tcp=443 on" => {
                    state.funnel.insert("443".into());
                    ok("")
                }
                "tailscale funnel --tcp=443 off" => {
                    if !self.is(Quirk::FunnelOffDoesNothing) {
                        state.funnel.remove("443");
                    }
                    ok("")
                }
                "tailscale funnel --tcp=8000 on" => {
                    if self.is(Quirk::FunnelAnyPort) {
                        state.funnel.insert("8000".into());
                        ok("")
                    } else {
                        Run {
                            code: Some(1),
                            stdout: String::new(),
                            stderr: format!("fake tailscale: {FUNNEL_PORT_REFUSAL}\n"),
                        }
                    }
                }
                other => bail!("the stand-in was sent a command it does not know: {other}"),
            })
        }

        fn run_with_stdin(&self, input: &str, command: &str) -> Result<Run> {
            let mut state = self.state.borrow_mut();
            if command.contains("rocm serve m --port 11500") {
                state.last_key = if self.is(Quirk::KeyNeverArrives) {
                    String::new()
                } else {
                    input.to_owned()
                };
                state.last_argv = if self.is(Quirk::KeyLeaksIntoArguments) {
                    format!("serve m --port 11500 --api-key {input}")
                } else {
                    "serve m --port 11500".to_owned()
                };
                Ok(ok(&state.last_key))
            } else if command.contains("printf %s") {
                Ok(ok(if self.is(Quirk::StdinDropped) {
                    ""
                } else {
                    input
                }))
            } else {
                bail!("the stand-in was sent a stdin command it does not know: {command}")
            }
        }

        fn copy_to(&self, contents: &str, remote_path: &str) -> Result<()> {
            assert_eq!(remote_path, "/tmp/pushed.txt");
            if !self.is(Quirk::ScpDropsTheFile) {
                self.state.borrow_mut().copied = contents.to_owned();
            }
            Ok(())
        }

        fn password_account_batch(&self) -> Result<BatchAttempt> {
            Ok(if self.is(Quirk::BatchModePrompts) {
                BatchAttempt {
                    code: None,
                    timed_out: true,
                    elapsed: BATCH_REFUSAL_DEADLINE,
                }
            } else if self.is(Quirk::BatchModeSlow) {
                BatchAttempt {
                    code: Some(255),
                    timed_out: false,
                    elapsed: Duration::from_secs(16),
                }
            } else {
                BatchAttempt {
                    code: Some(255),
                    timed_out: false,
                    elapsed: Duration::from_millis(300),
                }
            })
        }

        fn password_account_interactive(&self) -> Result<Interactive> {
            Ok(self.interactive)
        }
    }

    /// The run's output and its verdict.
    fn run_against(machine: &StandIn) -> (String, Result<()>) {
        let mut out = Vec::new();
        let result = run_checks(machine, &mut Report::new(&mut out));
        (String::from_utf8(out).expect("the report is text"), result)
    }

    /// The names of the checks that failed in `output`.
    fn failed(output: &str) -> Vec<&str> {
        output
            .lines()
            .filter_map(|line| line.strip_prefix("  FAIL  "))
            .map(|rest| rest.split(" — ").next().unwrap_or(rest))
            .collect()
    }

    #[test]
    fn a_machine_that_behaves_like_the_stand_in_passes_every_check_in_the_order_run_sh_ran_them() {
        let (output, result) = run_against(&StandIn::new(None));
        result.expect("every check passes");
        assert_eq!(
            output,
            "\ncontrol channel\n\
             \x20 ok    runs a command and returns its output\n\
             \x20 ok    a non-zero remote exit arrives as an exit code\n\
             \x20 ok    an argument starting with a dash reaches the remote\n\
             \x20 ok    a value piped in arrives on the remote's stdin\n\
             \x20 ok    scp copies a file, taking its port as -P\n\
             \x20 ok    an account that wants a password is refused, not prompted\n\
             \x20 ok    and refused promptly\n\
             \x20 ok    and without batch mode the same host waits for input instead\n\
             \nservice registry contract\n\
             \x20 ok    the listing is JSON\n\
             \x20 ok    the started service appears on its port\n\
             \x20 ok    the key reached the remote process\n\
             \x20 ok    and never appeared in the command line\n\
             \nendpoint publishing\n\
             \x20 ok    the published port is keyed as a string\n\
             \x20 ok    it forwards to the model server's loopback port\n\
             \x20 ok    withdrawing actually removes the forward\n\
             \x20 ok    allowing Funnel is keyed host:port, not by port alone\n\
             \x20 ok    and records it as allowed rather than merely present\n\
             \x20 ok    and says nothing about a forward, which is a separate question\n\
             \x20 ok    a port Funnel cannot serve is refused\n\
             \x20 ok    turning Funnel off clears the exposure\n\
             \nteardown\n\
             \x20 ok    the stopped service leaves the registry\n\
             \nall checks passed\n"
        );
    }

    /// Each deviation fails the one check that guards the property it breaks, and
    /// the run as a whole. A check that stayed green here would not be a check.
    #[test]
    fn each_broken_property_fails_exactly_the_check_that_guards_it() {
        let cases: [(Quirk, &[&str]); 18] = [
            (
                Quirk::NonZeroExitReadsAsZero,
                &["a non-zero remote exit arrives as an exit code"],
            ),
            (
                Quirk::DashArgumentEaten,
                &["an argument starting with a dash reaches the remote"],
            ),
            (
                Quirk::StdinDropped,
                &["a value piped in arrives on the remote's stdin"],
            ),
            (
                Quirk::ScpDropsTheFile,
                &["scp copies a file, taking its port as -P"],
            ),
            (
                Quirk::BatchModePrompts,
                &[
                    "an account that wants a password is refused, not prompted",
                    "and refused promptly",
                ],
            ),
            (Quirk::BatchModeSlow, &["and refused promptly"]),
            (
                Quirk::ServiceNotListed,
                &["the started service appears on its port"],
            ),
            (
                Quirk::KeyNeverArrives,
                &["the key reached the remote process"],
            ),
            (
                Quirk::KeyLeaksIntoArguments,
                &["and never appeared in the command line"],
            ),
            (
                Quirk::ArgumentsUnreadable,
                &["and never appeared in the command line"],
            ),
            (
                Quirk::ForwardNotListed,
                &[
                    "the published port is keyed as a string",
                    "it forwards to the model server's loopback port",
                ],
            ),
            (
                Quirk::ForwardKeyedByNumber,
                &["it forwards to the model server's loopback port"],
            ),
            (
                Quirk::WithdrawDoesNothing,
                &["withdrawing actually removes the forward"],
            ),
            (
                Quirk::FunnelKeyedByPortAlone,
                &["allowing Funnel is keyed host:port, not by port alone"],
            ),
            (
                Quirk::FunnelRecordedAsFalse,
                &["and records it as allowed rather than merely present"],
            ),
            (
                Quirk::FunnelAnyPort,
                &[
                    "a port Funnel cannot serve is refused",
                    "turning Funnel off clears the exposure",
                ],
            ),
            (
                Quirk::FunnelOffDoesNothing,
                &["turning Funnel off clears the exposure"],
            ),
            (
                Quirk::StopLeavesTheService,
                &["the stopped service leaves the registry"],
            ),
        ];
        for (quirk, expected) in cases {
            let (output, result) = run_against(&StandIn::new(Some(quirk)));
            assert_eq!(failed(&output), expected, "{quirk:?}:\n{output}");
            let error = result.expect_err("a failed check fails the run");
            assert!(
                format!("{error}").ends_with("check(s) failed"),
                "{quirk:?}: {error}"
            );
            assert!(
                output.contains(&format!("{} check(s) failed", expected.len())),
                "{quirk:?}:\n{output}"
            );
        }
    }

    #[test]
    fn an_unreadable_argument_record_says_nothing_was_checked_rather_than_passing() {
        let (output, _) = run_against(&StandIn::new(Some(Quirk::ArgumentsUnreadable)));
        assert!(
            output.contains(
                "  FAIL  and never appeared in the command line — could not read \
                 /var/lib/fake-rocm/last-argv, so nothing was actually checked"
            ),
            "{output}"
        );
    }

    #[test]
    fn a_leaked_key_is_reported_with_the_arguments_it_was_found_in() {
        let (output, _) = run_against(&StandIn::new(Some(Quirk::KeyLeaksIntoArguments)));
        assert!(
            output.contains(
                "  FAIL  and never appeared in the command line — found in: \
                 serve m --port 11500 --api-key sekrit-key"
            ),
            "{output}"
        );
    }

    #[test]
    fn a_refusal_that_is_only_a_failed_ssh_does_not_count_as_funnel_refusing_the_port() {
        // The machine exits non-zero without saying why Funnel refused.
        struct SilentRefusal(StandIn);
        impl Machine for SilentRefusal {
            fn run(&self, command: &str) -> Result<Run> {
                if command == "tailscale funnel --tcp=8000 on" {
                    return Ok(Run {
                        code: Some(255),
                        stdout: String::new(),
                        stderr: "ssh: connection lost\n".into(),
                    });
                }
                self.0.run(command)
            }
            fn run_with_stdin(&self, input: &str, command: &str) -> Result<Run> {
                self.0.run_with_stdin(input, command)
            }
            fn copy_to(&self, contents: &str, remote_path: &str) -> Result<()> {
                self.0.copy_to(contents, remote_path)
            }
            fn password_account_batch(&self) -> Result<BatchAttempt> {
                self.0.password_account_batch()
            }
            fn password_account_interactive(&self) -> Result<Interactive> {
                self.0.password_account_interactive()
            }
        }
        let mut out = Vec::new();
        let machine = SilentRefusal(StandIn::new(None));
        run_checks(&machine, &mut Report::new(&mut out)).expect_err("the refusal was not Funnel's");
        let output = String::from_utf8(out).expect("text");
        assert_eq!(
            failed(&output),
            ["a port Funnel cannot serve is refused"],
            "{output}"
        );
        assert!(output.contains("expected to find 'funnel is only supported on ports 443, 8443 and 10000' in:\nssh: connection lost"), "{output}");
    }

    #[test]
    fn a_command_whose_failure_would_make_the_rest_meaningless_stops_the_run() {
        // `rocm serve` failing is not a check failing: nothing after it means anything.
        struct ServeFails(StandIn);
        impl Machine for ServeFails {
            fn run(&self, command: &str) -> Result<Run> {
                if command.starts_with("rocm serve ") {
                    return Ok(Run {
                        code: Some(2),
                        stdout: String::new(),
                        stderr: "no such engine\n".into(),
                    });
                }
                self.0.run(command)
            }
            fn run_with_stdin(&self, input: &str, command: &str) -> Result<Run> {
                self.0.run_with_stdin(input, command)
            }
            fn copy_to(&self, contents: &str, remote_path: &str) -> Result<()> {
                self.0.copy_to(contents, remote_path)
            }
            fn password_account_batch(&self) -> Result<BatchAttempt> {
                self.0.password_account_batch()
            }
            fn password_account_interactive(&self) -> Result<Interactive> {
                self.0.password_account_interactive()
            }
        }
        let mut out = Vec::new();
        let error = run_checks(&ServeFails(StandIn::new(None)), &mut Report::new(&mut out))
            .expect_err("the run stops");
        let message = format!("{error:#}");
        assert!(
            message.contains("starting a service on the remote failed (exit 2): no such engine"),
            "{message}"
        );
        let output = String::from_utf8(out).expect("text");
        assert!(
            !output.contains("service registry contract\n  ok"),
            "{output}"
        );
        assert!(!output.contains("all checks passed"), "{output}");
    }

    #[test]
    fn a_counterfactual_that_does_not_hang_is_a_skip_not_a_pass() {
        let mut machine = StandIn::new(None);
        machine.interactive = Interactive::GaveUp(Some(255));
        let (output, result) = run_against(&machine);
        result.expect("a skip is not a failure");
        assert!(
            output.contains("  skip  batch-mode counterfactual (no hang to observe here, rc=255)"),
            "{output}"
        );
        assert!(
            !output.contains("without batch mode the same host waits"),
            "{output}"
        );

        machine.interactive = Interactive::NoScript;
        let (output, result) = run_against(&machine);
        result.expect("a skip is not a failure");
        assert!(
            output.contains("  skip  batch-mode counterfactual (no 'script' to allocate a pty)"),
            "{output}"
        );
    }

    #[test]
    fn the_json_properties_read_the_document_shapes_the_stand_in_writes() {
        let config: Value = serde_json::from_str(
            r#"{"TCP":{"8000":{"TCPForward":"127.0.0.1:11434"},"9":null},"AllowFunnel":{"h.ts.net:443":true}}"#,
        )
        .expect("json");
        assert!(tcp_entry(&config, "8000").is_some_and(truthy));
        assert!(
            tcp_entry(&config, "443").is_none(),
            "an absent port is not a forward"
        );
        assert!(
            tcp_entry(&config, "9").is_none(),
            "a null forward is not a forward"
        );
        assert_eq!(allow_funnel(&config).map(serde_json::Map::len), Some(1));
        assert!(
            !truthy(&Value::Null) && !truthy(&Value::Bool(false)) && truthy(&serde_json::json!([]))
        );
        let listing = serde_json::json!([{"service_id": "svc-fake-11434", "port": 11434}]);
        assert!(listing_has_service_on(&listing, 11434));
        assert!(!listing_has_service_on(&listing, 11500));
        assert!(!listing_lacks_service(&listing, "svc-fake-11434"));
        assert!(listing_lacks_service(
            &serde_json::json!([]),
            "svc-fake-11434"
        ));
        assert!(
            !listing_lacks_service(&Value::Null, "svc-fake-11434"),
            "a non-listing proves nothing"
        );
    }

    #[test]
    fn a_failure_prints_its_detail_after_a_dash_and_a_skip_is_not_counted() {
        let mut out = Vec::new();
        let mut report = Report::new(&mut out);
        report.fail("named", None);
        report.fail("with detail", Some("why"));
        report.skip("not run");
        report.expect("equal", "a", "a");
        report.expect("unequal", "a", "b");
        report.expect_contains("contains", "x", "y");
        assert_eq!(report.failures, 4);
        assert_eq!(
            String::from_utf8(out).expect("text"),
            "  FAIL  named\n\
             \x20 FAIL  with detail — why\n\
             \x20 skip  not run\n\
             \x20 ok    equal\n\
             \x20 FAIL  unequal — expected 'a', got 'b'\n\
             \x20 FAIL  contains — expected to find 'x' in:\ny\n"
        );
    }

    #[test]
    fn the_options_are_the_control_channels_and_the_command_follows_a_double_dash() {
        let machine = SshMachine {
            port: 2222,
            key: PathBuf::from("/k/id"),
            scratch: PathBuf::from("/s"),
        };
        let args: Vec<String> = machine
            .ssh_args(true, "root", "echo --managed")
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "LogLevel=ERROR",
                "-i",
                "/k/id",
                "-o",
                "ControlMaster=auto",
                "-o",
                "ControlPersist=60s",
                "-p",
                "2222",
                "root@127.0.0.1",
                "--",
                "echo --managed",
            ]
        );
        let without_control: Vec<String> = machine
            .ssh_args(false, "root", "true")
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(
            !without_control
                .iter()
                .any(|arg| arg.starts_with("ControlMaster"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_files_contents_reach_a_programs_stdin_unparsed() {
        // Quotes, a leading dash, a variable and a trailing newline all arrive as
        // written: the file and the program are positional parameters, never shell
        // text, and the program's stdin is the file's bytes.
        let dir = tempfile::tempdir().expect("scratch");
        let input = "-n 'quoted' $HOME `id` \"x\"\n";
        let stdin_file = dir.path().join("stdin");
        fs::write(&stdin_file, input).expect("write the stdin file");
        let output = run_with_timeout(
            with_stdin_from(&stdin_file, "cat", Vec::new()),
            Duration::from_secs(20),
            "cat",
        )
        .expect("cat runs");
        assert_eq!(String::from_utf8_lossy(&output.stdout), input);
        let exit = run_with_timeout(
            with_stdin_from(&stdin_file, "sh", vec!["-c".into(), "exit 3".into()]),
            Duration::from_secs(20),
            "sh",
        )
        .expect("sh runs");
        assert_eq!(exit.status.code(), Some(3), "the program's own exit code");
    }

    /// Needs a program that outlives its deadline, so it runs where `sleep` does.
    #[cfg(unix)]
    #[test]
    fn a_timeout_is_recognised() {
        let mut sleeper = Command::new("sleep");
        sleeper.arg("30");
        let timeout =
            run_with_timeout(sleeper, Duration::from_secs(1), "sleeper").expect_err("times out");
        assert!(is_timeout(&timeout), "{timeout:#}");
    }

    /// Needs no tool at all: a program that cannot start is the other thing the
    /// executor reports as an error, and it must not read as a timeout.
    #[test]
    fn a_program_that_cannot_start_is_not_a_timeout() {
        let missing = run_with_timeout(
            Command::new("no-such-program-for-remote-ssh"),
            Duration::from_secs(5),
            "ghost",
        )
        .expect_err("cannot start");
        assert!(!is_timeout(&missing), "{missing:#}");
    }

    /// A call that outlives its deadline must leave no process behind. The bounded
    /// executor kills only the child it started, so the program given the stdin has
    /// to be that child and not a process further down a pipeline. The stand-in for
    /// `ssh` records its pid and then sleeps far past the deadline.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_timed_out_call_with_stdin_leaves_no_child_behind() {
        let dir = tempfile::tempdir().expect("scratch");
        let pid_file = dir.path().join("pid");
        let stdin_file = dir.path().join("stdin");
        fs::write(&stdin_file, "input").expect("write the stdin file");
        let ssh_like = vec![
            "-c".into(),
            "echo $$ > \"$1\"; exec sleep 300".into(),
            "sh".into(),
            pid_file.clone().into(),
        ];
        let error = run_with_timeout(
            with_stdin_from(&stdin_file, "sh", ssh_like),
            Duration::from_secs(1),
            "ssh-like",
        )
        .expect_err("outlives its deadline");
        assert!(is_timeout(&error), "{error:#}");
        let pid: u32 = fs::read_to_string(&pid_file)
            .expect("the stand-in recorded its pid")
            .trim()
            .parse()
            .expect("a pid");
        let gone = wait_until(
            20,
            || !Path::new(&format!("/proc/{pid}")).exists(),
            || std::thread::sleep(Duration::from_millis(100)),
        );
        if !gone {
            // Do not leave the sleeper running because the assertion below fails.
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
        assert!(gone, "the ssh-like child (pid {pid}) outlived the timeout");
    }

    #[test]
    fn a_tool_is_found_only_as_an_executable_file_in_a_path_directory() {
        let dir = tempfile::tempdir().expect("scratch");
        let tool = dir.path().join("docker");
        fs::write(&tool, "#!/bin/sh\n").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&tool, fs::Permissions::from_mode(0o644)).expect("chmod");
            assert!(
                !on_path_in("docker", dir.path().as_os_str()),
                "a file that cannot run is not a tool"
            );
            fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        assert!(on_path_in("docker", dir.path().as_os_str()));
        assert!(!on_path_in("scp", dir.path().as_os_str()));
        fs::create_dir(dir.path().join("ssh")).expect("mkdir");
        assert!(
            !on_path_in("ssh", dir.path().as_os_str()),
            "a directory is not a tool"
        );

        let present = |name: &str| name == "docker" || name == "ssh-keygen";
        assert_eq!(first_missing(&REQUIRED_TOOLS, present), Some("ssh"));
        assert_eq!(first_missing(&["docker"], present), None);
    }

    #[test]
    fn the_wait_for_sshd_stops_at_the_first_answer_and_gives_up_after_its_attempts() {
        let slept = RefCell::new(0);
        let mut calls = 0;
        assert!(wait_until(
            60,
            || {
                calls += 1;
                calls == 3
            },
            || *slept.borrow_mut() += 1,
        ));
        assert_eq!((calls, *slept.borrow()), (3, 2));

        let slept = RefCell::new(0);
        let mut calls = 0;
        assert!(!wait_until(
            4,
            || {
                calls += 1;
                false
            },
            || *slept.borrow_mut() += 1,
        ));
        assert_eq!(
            (calls, *slept.borrow()),
            (4, 3),
            "no sleep after the last attempt"
        );
    }

    /// What `free_port` guarantees without racing anything: a port no listener of
    /// ours holds right now. The listeners held here stay open for the whole call,
    /// so the answer cannot be one of them whatever else binds ports meanwhile.
    #[test]
    fn a_free_port_is_not_one_that_is_held() {
        let held: Vec<TcpListener> = (0..8)
            .map(|_| TcpListener::bind(("127.0.0.1", 0)).expect("a held port"))
            .collect();
        let held_ports: Vec<u16> = held
            .iter()
            .map(|listener| listener.local_addr().expect("local address").port())
            .collect();

        let port = free_port().expect("a port");

        assert!(port > 0);
        assert!(
            !held_ports.contains(&port),
            "{port} is held by a listener that is still open: {held_ports:?}"
        );
    }

    /// The port is only a candidate (another process may take it between the close
    /// and the next bind, which is why [`start_on_a_free_port`] retries), so a
    /// test that binds it again has to allow for a miss in the same way: it passes
    /// when any of `PORT_ATTEMPTS` fresh candidates binds, and a `free_port` that
    /// answered a port nobody can bind fails every attempt.
    #[test]
    fn a_free_port_can_be_bound_again_within_the_attempts_the_harness_allows() {
        let bound = (0..PORT_ATTEMPTS).any(|_| {
            let port = free_port().expect("a port");
            TcpListener::bind(("127.0.0.1", port)).is_ok()
        });
        assert!(
            bound,
            "no free port could be bound in {PORT_ATTEMPTS} attempts"
        );
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    /// The harness names files, accounts and messages that the container's stand-ins
    /// define. This reads those definitions, so a rename in either place turns this
    /// red instead of turning a check into one that cannot pass.
    #[test]
    fn the_names_the_harness_relies_on_are_the_ones_the_stand_ins_define() {
        let rocm = fs::read_to_string(repo_root().join("tests/remote-ssh/fake-rocm.sh"))
            .expect("the stand-in rocm");
        let state_dir = "/var/lib/fake-rocm";
        assert!(
            rocm.contains(&format!("STATE_DIR=\"${{FAKE_ROCM_STATE:-{state_dir}}}\"")),
            "{rocm}"
        );
        assert!(
            rocm.contains("KEY_RECORD=\"${STATE_DIR}/last-api-key\""),
            "{rocm}"
        );
        assert!(
            rocm.contains("ARGV_RECORD=\"${STATE_DIR}/last-argv\""),
            "{rocm}"
        );
        assert_eq!(LAST_API_KEY, format!("{state_dir}/last-api-key"));
        assert_eq!(LAST_ARGV, format!("{state_dir}/last-argv"));
        assert!(rocm.contains("service_id=\"svc-fake-${port}\""), "{rocm}");
        assert!(rocm.contains(&format!("${{{API_KEY_ENV}:-}}")), "{rocm}");

        let tailscale = fs::read_to_string(repo_root().join("tests/remote-ssh/fake-tailscale.sh"))
            .expect("the stand-in tailscale");
        assert!(
            tailscale.contains(&format!("echo \"fake tailscale: {FUNNEL_PORT_REFUSAL}\"")),
            "{tailscale}"
        );

        let dockerfile = fs::read_to_string(repo_root().join("tests/remote-ssh/Dockerfile"))
            .expect("the Dockerfile");
        assert!(
            dockerfile.contains(&format!(
                "echo '{PASSWORD_USER}:{PASSWORD_USER_SECRET}' | chpasswd"
            )),
            "{dockerfile}"
        );
        assert!(dockerfile.contains("ARG APK_REPO_FLAGS"), "{dockerfile}");
        assert!(dockerfile.contains("/root/.ssh"), "{dockerfile}");
    }
}
