// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Reading back the log a managed serve wrote, for failure diagnostics.
//!
//! When `rocm serve --managed` returns `readiness: starting` and the model never
//! appears on `/v1/models`, the harness sees only a timeout: the engine's own
//! reason (an out-of-memory at engine init, a stalled weight download, a runtime
//! that failed to import) is written to the service log in a per-scenario temp
//! directory that no report artifact captures. Quoting its tail into the failure
//! is what makes such a stall diagnosable from CI output alone.
//!
//! `--managed` is what makes a stall this opaque: `rocm serve` returns as soon as
//! the supervisor is launched, so an engine that dies afterwards leaves a **zero**
//! exit code and no CLI-side error at all. Nothing about the failure is visible
//! from the exit status, which is why this module collects the evidence from
//! elsewhere — the CLI's own output, the engine's log, and the device state.
//!
//! Two things come out of here, and a failing serve step wants both:
//!
//! - [`service_log_tail`] — the last lines, quoted straight into the panic so the
//!   job log explains itself without downloading anything;
//! - [`archive_service_log`] — the whole file, copied into the results directory
//!   CI uploads, because the tail cannot show the engine's STARTUP banner (which
//!   backend and device it chose), and the temp directory holding the original is
//!   deleted with the scenario.
//!
//! The file also holds the loopback-port probing the harness uses when a fixed
//! port is not usable: [`port_is_bindable`] (does a bind succeed),
//! [`wait_for_port_usable`] (poll until it does, or report who holds it),
//! [`kill_listeners_on_port_async`] (the bounded kill that wait retries with) and
//! [`port_holders`] / [`port_holders_async`] / [`probe_text`] (the holder listing
//! a failure quotes). The serve steps call all but the listing; `http_server.rs`
//! calls only [`port_holders_async`], from the bind-failure path of its in-process
//! test servers, which is not a serve step.

use std::path::Path;
use std::time::Duration;

/// Extra time the `rocm serve` process gets beyond the model readiness timeout.
///
/// The CLI's own readiness wait starts only after its pre-launch work (backend
/// and weights fetch), while the harness clock starts at spawn. Bounding the
/// process by the bare timeout would kill it first and lose the CLI's own
/// diagnostic in a slow cold start. The margin still bounds a stuck serve.
pub const SERVE_CLI_MARGIN_SECS: u64 = 300;

/// How long to let a `rocm serve` process run: the readiness timeout plus
/// [`SERVE_CLI_MARGIN_SECS`]. Model readiness polling keeps the plain timeout.
pub const fn serve_cli_budget(timeout_secs: u64) -> Duration {
    Duration::from_secs(timeout_secs.saturating_add(SERVE_CLI_MARGIN_SECS))
}

/// How many trailing lines of a stalled service's log to quote in a failure.
const DEFAULT_TAIL_LINES: usize = 40;

/// Subdirectory of the results directory that archived service logs land in.
/// Its parent is what CI uploads, so this path is also how the log is addressed
/// inside the artifact.
const ARCHIVE_SUBDIR: &str = "service-logs";

/// Cap on one archived service log.
///
/// A runaway engine log — a stalled download's progress bars, a crash loop —
/// must not inflate the CI artifact. Past the cap the head and tail are kept and
/// the middle elided: llama.cpp and vLLM announce the backend and device they
/// selected in their FIRST lines and fail in their LAST, and it takes both halves
/// to tell "picked the wrong backend" apart from "died loading the weights".
const MAX_ARCHIVED_LOG_BYTES: u64 = 4 * 1024 * 1024;

/// The `log_path:` a `rocm serve --managed` plan reports for the service it
/// launched, if the output carries one.
fn parse_log_path(serve_stdout: &str) -> Option<&str> {
    serve_stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("log_path:"))
        .map(str::trim)
        .filter(|path| !path.is_empty())
}

/// The selected engine, if the serve reached the point of printing its plan.
#[must_use]
pub fn reported_engine(serve_stdout: &str) -> Option<&str> {
    serve_stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("engine:"))
        .map(str::trim)
        .filter(|engine| !engine.is_empty())
}

/// What `rocm serve` appends to the base URL on the summary table's `endpoint`
/// row (`chat_endpoint` in `apps/rocm/src/serve_cmd.rs`'s `serve`).
const CHAT_COMPLETIONS_SUFFIX: &str = "/chat/completions";

/// The OpenAI-compatible base URL a serve printed for itself, if any.
///
/// `rocm serve` without `--port` takes the first bindable port from 11435
/// (or from the start of the window `ROCM_CLI_SERVE_PORT_RANGE` names) upward,
/// so a port something else holds moves the service (#1130); what it printed is
/// the only account of where it went. Two renderings carry it, and
/// both are read:
///
/// - the `endpoint: <base>/v1` row of a piped or `--verbose` launch
///   (`print_managed_launch_plain` in `apps/rocm/src/service_launch/start.rs`);
/// - the `endpoint  <base>/v1/chat/completions` row, with no colon, of the
///   summary table an interactive launch leaves on a terminal
///   (`render_summary` in `apps/rocm/src/serve_summary.rs`).
///
/// The last matching row wins, so a retried serve that reprints its banner is
/// read at its final port, and `anthropic endpoint` rows are not matched.
#[must_use]
pub fn reported_endpoint(serve_output: &str) -> Option<&str> {
    serve_output
        .lines()
        .filter_map(endpoint_row_base_url)
        .next_back()
}

/// The `/v1` base URL on one `endpoint` row, in either rendering.
fn endpoint_row_base_url(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix("endpoint")?;
    let url = rest.strip_prefix(':').unwrap_or(rest).trim();
    let base = url.strip_suffix(CHAT_COMPLETIONS_SUFFIX).unwrap_or(url);
    (base.starts_with("http://") && base.ends_with("/v1")).then_some(base)
}

/// The engine named on a `rocm serve` command line.
///
/// Accepts `--engine X` and `--engine=X`. `None` when no engine was requested:
/// the CLI then picks a default, which only the printed plan reveals (see
/// [`reported_engine`]). A value that starts with `--` is another flag, not an
/// engine (`serve m --engine --managed`), so it counts as absent too: reporting
/// `--managed` as the engine would skip the backend inventory without the
/// [`ENGINE_UNKNOWN_EVIDENCE`] line that makes the skip visible.
#[must_use]
pub fn engine_from_serve_args<'a>(args: &[&'a str]) -> Option<&'a str> {
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        let value = if let Some(inline) = arg.strip_prefix("--engine=") {
            Some(inline)
        } else if arg == "--engine" {
            args.next()
        } else {
            continue;
        };
        return value.filter(|engine| !engine.is_empty() && !engine.starts_with("--"));
    }
    None
}

/// What a failed serve's report says when no engine could be determined, so a
/// skipped backend inventory is visible rather than silently absent.
pub const ENGINE_UNKNOWN_EVIDENCE: &str = "engine unknown: backend evidence skipped";

/// The last `max` lines of `text`.
fn tail_lines(text: &str, max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(max)..].join("\n")
}

/// The tail of the log written by the managed service `serve_stdout` launched.
///
/// Never fails: every reason the log can't be quoted (no `log_path` line, the
/// file is missing or unreadable, the engine wrote nothing) becomes part of the
/// returned text, because this only ever runs while reporting another failure.
#[must_use]
pub fn service_log_tail(serve_stdout: &str) -> String {
    let Some(path) = parse_log_path(serve_stdout) else {
        return "<no log_path in serve output>".to_owned();
    };
    // Read bytes, not a `String`: an engine log carries progress bars and ANSI
    // and can hold a partially written multi-byte sequence, so a strict UTF-8
    // read would discard the whole tail over one bad byte — in precisely the
    // failure this exists to explain. Replace the bad bytes and quote the rest.
    match std::fs::read(path) {
        Ok(bytes) => {
            let log = String::from_utf8_lossy(&bytes);
            if log.trim().is_empty() {
                format!("<{path} is empty>")
            } else {
                tail_lines(&log, DEFAULT_TAIL_LINES)
            }
        }
        Err(error) => format!("<failed to read {path}: {error}>"),
    }
}

/// A filename-safe form of a scenario name: lowercase, non-alphanumerics folded
/// to single dashes. Different names can fold to the same slug. Where the
/// filename also carries the service id (the serve archive) that id keeps the
/// files apart; where the slug is the whole name (the Lemonade runtime
/// evidence), a repeated or colliding scenario name overwrites the earlier file.
pub(crate) fn slugify(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "scenario".to_owned()
    } else {
        slug.to_owned()
    }
}

/// Read at most `max` bytes of `path` for archiving, plus a note describing any
/// elision. A file that fits is returned verbatim; a larger one is returned as
/// its head and tail with the middle skipped and the gap marked.
///
/// Bounded by SEEKING rather than by reading the file and trimming it after,
/// because the input is an engine log that has already misbehaved: a crash loop
/// or a stuck progress bar can leave one arbitrarily large, and an allocation
/// failure ABORTS the process rather than unwinding — destroying the very report
/// this is collecting. Seeking keeps the cost fixed however big the log grows.
///
/// The log may still be being written, so `len` is a snapshot: the head and tail
/// are always real, and only the elided count can be slightly stale. A log that
/// grows past the cap after the size was taken is clamped the same way and the
/// note says it grew (see [`read_clamped_file`]); no caller gets a silent
/// truncation. Callers: `archive_service_log` (the note lands on the archived-path
/// line) and the Lemonade report's pins and `version.txt` reads (the note follows
/// the quoted text); its manifest read discards the note, but a truncated JSON
/// manifest fails to parse and the report says so.
pub(crate) fn read_clamped(path: &Path, max: u64) -> std::io::Result<(Vec<u8>, String)> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    read_clamped_file(file, len, max)
}

/// [`read_clamped`] on an open file whose size was read as `len`. Split out so a
/// test can hand it a `len` that has gone stale, which is what a log that grows
/// between the size check and the read looks like.
///
/// A file that fits is read in full, but one byte past `max` is asked for: if it
/// is there, the log grew after `len` was taken. That is not allowed to pass as
/// "fits" with the surplus dropped without a word, so the read falls back to the
/// head and tail of the file as it is now and the note says it grew. A file that
/// shrank instead is returned as read, with a note that it changed.
pub(crate) fn read_clamped_file(
    mut file: std::fs::File,
    len: u64,
    max: u64,
) -> std::io::Result<(Vec<u8>, String)> {
    use std::io::{Read as _, Seek as _, SeekFrom};

    let mut len = len;
    let mut grown = false;
    if len <= max {
        let mut body = Vec::new();
        file.by_ref()
            .take(max.saturating_add(1))
            .read_to_end(&mut body)?;
        if body.len() as u64 <= max {
            return Ok((body, String::new()));
        }
        len = file.metadata()?.len();
        if len <= max {
            body.truncate(usize::try_from(max).unwrap_or(usize::MAX));
            return Ok((
                body,
                format!(" (truncated at {max} bytes: the file changed while it was read)"),
            ));
        }
        file.seek(SeekFrom::Start(0))?;
        grown = true;
    }
    // `len > max >= 2 * half`, so the two halves can never overlap.
    let half = max / 2;
    let mut head = vec![0u8; half as usize];
    file.read_exact(&mut head)?;
    file.seek(SeekFrom::Start(len - half))?;
    let mut tail = vec![0u8; half as usize];
    file.read_exact(&mut tail)?;

    let elided = len - 2 * half;
    let marker = format!("\n\n<<< {elided} bytes elided by the E2E harness >>>\n\n");
    let mut body = head;
    body.extend_from_slice(marker.as_bytes());
    body.extend_from_slice(&tail);
    let grown_note = if grown {
        "; the file grew while it was read"
    } else {
        ""
    };
    Ok((
        body,
        format!(" ({elided} bytes elided from the middle{grown_note})"),
    ))
}

/// Copy the log written by the managed service `serve_stdout` launched into
/// `results_dir`, and say where it landed.
///
/// The original lives in the scenario's isolated temp data dir and is deleted
/// with that `TempDir` when the scenario ends, while CI uploads only the results
/// directory — so today a run keeps nothing of the one file that holds the
/// engine's own account of itself. Copying it there is what lets the NEXT red
/// run be root-caused, instead of the run after that.
///
/// Returns the archived path relative to `results_dir` (which is how it is
/// addressed inside the uploaded artifact), or a bracketed reason it could not
/// be archived.
///
/// Never fails, for the same reason [`service_log_tail`] never fails: it only
/// ever runs while another failure is already being reported, and panicking here
/// would replace that report with a double panic.
#[must_use]
pub fn archive_service_log(serve_stdout: &str, results_dir: &Path, scenario: &str) -> String {
    let Some(source) = parse_log_path(serve_stdout) else {
        return "<not archived: no log_path in serve output>".to_owned();
    };
    let source = Path::new(source);
    let (body, note) = match read_clamped(source, MAX_ARCHIVED_LOG_BYTES) {
        Ok(read) => read,
        Err(error) => {
            return format!(
                "<not archived: failed to read {}: {error}>",
                source.display()
            );
        }
    };
    let dir = results_dir.join(ARCHIVE_SUBDIR);
    if let Err(error) = std::fs::create_dir_all(&dir) {
        return format!(
            "<not archived: failed to create {}: {error}>",
            dir.display()
        );
    }
    // The service id already makes the source name unique per launch; the
    // scenario slug in front says which scenario owns it without opening it.
    let name = format!(
        "{}--{}",
        slugify(scenario),
        source
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("service.log")
    );
    match std::fs::write(dir.join(&name), body) {
        Ok(()) => format!("archived to {ARCHIVE_SUBDIR}/{name}{note}"),
        Err(error) => format!(
            "<not archived: failed to write {}: {error}>",
            dir.join(&name).display()
        ),
    }
}

/// Everything one `rocm serve --managed` attempt left behind, in the order a
/// reader needs it.
///
/// Collected as a struct rather than passed positionally because the fields are
/// interchangeable strings, and getting two of them the wrong way round would
/// silently mislabel the evidence in a report nobody can cross-check.
#[derive(Debug, Clone, Copy)]
pub struct ServeAttempt<'a> {
    /// One line saying what went wrong, including the invocation and exit code.
    /// The caller owns this because only it knows whether the serve failed
    /// outright or exited 0 and then never served.
    pub headline: &'a str,
    /// What the device and the serve ports looked like before this attempt
    /// started (see the serve steps' `ensure_serve_port_free`). An undrained GPU
    /// or a port a previous engine still holds is a common cause of a serve that
    /// never becomes ready, and is invisible from anything else here.
    pub device_state: &'a str,
    /// The listeners and engine processes at the moment of failure
    /// ([`crate::host_state::HostState::render`]), read BEFORE the service was
    /// stopped. Set against `device_state` it shows what appeared in between.
    pub host_state_at_failure: &'a str,
    pub stdout: &'a str,
    pub stderr: &'a str,
    /// [`service_log_tail`], read BEFORE the service was stopped so it reflects
    /// what the engine wrote on its own rather than what the stop provoked.
    pub log_tail: &'a str,
    /// [`archive_service_log`]'s account of where the full log was saved.
    pub archived_log: &'a str,
    /// How stopping this attempt's service went. A stop that found no record, or
    /// failed, means the engine may still hold the port and the device — which
    /// changes how every later failure in the run should be read.
    pub stop_status: &'a str,
    /// Only Lemonade attempts carry the optional backend inventory.
    pub backend_evidence: Option<&'a str>,
}

/// Render one serve attempt's evidence as a failure message.
///
/// Every section is always present and empty ones are marked, on the same
/// reasoning as [`crate::cli_failure_report`]: a silent engine and a harness that
/// dropped the output look identical otherwise, and they call for opposite next
/// steps.
#[must_use]
pub fn serve_attempt_report(attempt: &ServeAttempt<'_>) -> String {
    use crate::section;
    let mut report = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        attempt.headline,
        section("state before launch", attempt.device_state),
        section("host state at failure", attempt.host_state_at_failure),
        section("stdout", attempt.stdout),
        section("stderr", attempt.stderr),
        section("service log (tail)", attempt.log_tail),
        section("service log (full)", attempt.archived_log),
        section("stop", attempt.stop_status),
    );
    if let Some(evidence) = attempt.backend_evidence {
        report.push_str("\n--- Lemonade backend evidence ---\n");
        report.push_str(evidence);
    }
    report
}

/// Whether a loopback bind on `port` succeeds right now.
///
/// A refused `connect()` only proves nothing is *listening*; a socket that is
/// bound but not listening refuses connections yet still fails every later
/// `bind`, which is what a harness step that claims the port needs. Binding is
/// the check that matches that use. The probe listener is dropped before
/// returning.
pub fn port_is_bindable(port: u16) -> std::io::Result<()> {
    std::net::TcpListener::bind(("127.0.0.1", port)).map(drop)
}

/// How long each holder probe (`ss`, `fuser`) runs before it is killed.
///
/// Both answer in milliseconds on a healthy host; `fuser` walks every process's
/// `/proc/<pid>/fd` and can stall on a descriptor that points at a hung mount,
/// so the listing cannot be left unbounded: it is built on the branch that
/// reports a timeout.
#[cfg(target_os = "linux")]
const HOLDER_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a finished or killed holder probe gets for its output pipes to close
/// ([`crate::capability::output_within`]'s `grace`).
#[cfg(target_os = "linux")]
const HOLDER_PROBE_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Text naming whatever holds loopback TCP `port`, for a failure message.
///
/// Runs `ss` (every socket state, so a bound-but-not-listening or lingering
/// socket shows too) and `fuser -v`, and reports each tool's output or why it
/// could not run, then the same sockets read from `/proc` with the process that
/// holds each ([`crate::host_state::port_listing`]), which needs neither tool.
/// Best-effort and Linux-only; elsewhere it says so. Each tool
/// is killed after `HOLDER_PROBE_TIMEOUT` (5 s) and the `/proc` read gives up
/// after the owner scan's own budget (2 s,
/// [`crate::host_state::port_listing`]), so this returns within about twelve
/// seconds at worst, but it still blocks its thread for that long: async callers
/// use [`port_holders_async`].
pub fn port_holders(port: u16) -> String {
    #[cfg(target_os = "linux")]
    {
        let ss = probe_text(
            "ss",
            &["-tanp", &format!("sport = :{port}")],
            HOLDER_PROBE_TIMEOUT,
            HOLDER_PROBE_DRAIN_GRACE,
        );
        let fuser = probe_text(
            "fuser",
            &["-v", &format!("{port}/tcp")],
            HOLDER_PROBE_TIMEOUT,
            HOLDER_PROBE_DRAIN_GRACE,
        );
        // Read from /proc by the host-state reader, because neither tool above is
        // installed on every lane (the MI325X queue lane has neither).
        let proc_view = crate::host_state::port_listing(port);
        format!(
            "ss -tanp 'sport = :{port}':\n{ss}\nfuser -v {port}/tcp:\n{fuser}\n/proc view of \
             port {port} (every socket state, with the owning process):\n{proc_view}"
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        format!("no holder listing for port {port} on this platform")
    }
}

/// [`port_holders`] off the async worker.
///
/// The probes block their thread while they wait, so they run under
/// `spawn_blocking`. The deadline inside
/// [`probe_text`] is what ends a stalled probe; `spawn_blocking` alone would only
/// drop the join handle and leave it running.
pub async fn port_holders_async(port: u16) -> String {
    match tokio::task::spawn_blocking(move || port_holders(port)).await {
        Ok(text) => text,
        Err(error) => format!("(the holder listing for port {port} did not complete: {error})"),
    }
}

/// Run `program args` for at most `timeout` and describe how it went.
///
/// The text is its output (stdout then stderr, because `fuser -v` prints its
/// table on stderr and `ss` on stdout), or why there is none. A program still
/// running at the deadline is killed and reaped by
/// [`crate::capability::output_within`].
pub fn probe_text(program: &str, args: &[&str], timeout: Duration, grace: Duration) -> String {
    let mut command = std::process::Command::new(program);
    command.args(args);
    describe_probe(
        program,
        crate::capability::output_within(command, timeout, grace),
        timeout,
    )
}

fn describe_probe(
    program: &str,
    result: std::io::Result<crate::capability::Finished>,
    timeout: Duration,
) -> String {
    use crate::capability::Finished;
    match result {
        Err(e) => format!("(could not run {program}: {e})"),
        Ok(Finished::WaitFailed(e)) => format!("({program} could not be waited on: {e})"),
        Ok(Finished::TimedOut { stderr }) => {
            let stderr = String::from_utf8_lossy(&stderr);
            let stderr = stderr.trim_end();
            if stderr.is_empty() {
                format!("({program} did not exit within {timeout:?} and was killed)")
            } else {
                format!("({program} did not exit within {timeout:?} and was killed)\n{stderr}")
            }
        }
        Ok(Finished::Exited { output, .. }) => {
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            let text = text.trim_end();
            if text.is_empty() {
                format!("(no output, {})", output.status)
            } else {
                text.to_string()
            }
        }
    }
}

/// How long the listener-kill command runs before it is killed.
///
/// `fuser -k` walks every process's `/proc/<pid>/fd` like the listing probes
/// (see `HOLDER_PROBE_TIMEOUT`), and PowerShell's `Get-NetTCPConnection` is
/// slow to start on a loaded Windows runner, so the bound is generous; it is
/// only there so a stall cannot outlast the port wait that retries the kill.
const KILL_LISTENERS_TIMEOUT: Duration = Duration::from_secs(15);

/// How long a finished or killed kill command gets for its output pipes to close
/// ([`crate::capability::output_within`]'s `grace`).
const KILL_LISTENERS_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// The program and arguments that kill whatever listens on TCP `port`.
fn kill_listeners_command(port: u16) -> (&'static str, Vec<String>) {
    #[cfg(not(windows))]
    {
        // `fuser -k <port>/tcp` kills listeners; fall back to lsof→kill if absent.
        (
            "bash",
            vec![
                "-c".to_owned(),
                format!(
                    "fuser -k {port}/tcp 2>/dev/null || \
                     (for p in $(lsof -t -iTCP:{port} -sTCP:LISTEN 2>/dev/null); do kill -9 \"$p\"; done)"
                ),
            ],
        )
    }
    #[cfg(windows)]
    {
        (
            "powershell",
            vec![
                "-NoProfile".to_owned(),
                "-Command".to_owned(),
                format!(
                    "Get-NetTCPConnection -LocalPort {port} -State Listen -EA SilentlyContinue | \
                     ForEach-Object {{ Stop-Process -Id $_.OwningProcess -Force -EA SilentlyContinue }}"
                ),
            ],
        )
    }
}

/// Run `program args` for at most `timeout` and say what went wrong, if anything.
///
/// `None` when the program ran to its end, whatever its exit status: the kill is
/// best-effort, and the port wait that calls it is what decides whether the port
/// came free. `Some` when it could not be started, could not be waited on, or was
/// still running at the deadline and was killed
/// ([`crate::capability::output_within`]). That kills the direct child only, so
/// a grandchild stuck on a hung mount (the `fuser` under `bash`) can outlive it;
/// the wait does not depend on it finishing.
///
/// Blocks its thread for up to `timeout`; async callers use
/// [`kill_bounded_async`].
pub fn kill_bounded(
    program: &str,
    args: &[String],
    timeout: Duration,
    grace: Duration,
) -> Option<String> {
    use crate::capability::Finished;
    let mut command = std::process::Command::new(program);
    command.args(args);
    match crate::capability::output_within(command, timeout, grace) {
        Err(e) => Some(format!("(could not run {program}: {e})")),
        Ok(Finished::WaitFailed(e)) => Some(format!("({program} could not be waited on: {e})")),
        Ok(Finished::TimedOut { .. }) => Some(format!(
            "({program} did not exit within {timeout:?} and was killed)"
        )),
        Ok(Finished::Exited { .. }) => None,
    }
}

/// [`kill_bounded`] off the async worker.
///
/// The command blocks its thread while it waits, so it runs under
/// `spawn_blocking`; the deadline inside [`kill_bounded`] is what ends a stalled
/// one, since `spawn_blocking` alone would only drop the join handle.
pub async fn kill_bounded_async(
    program: &'static str,
    args: Vec<String>,
    timeout: Duration,
    grace: Duration,
) -> Option<String> {
    match tokio::task::spawn_blocking(move || kill_bounded(program, &args, timeout, grace)).await {
        Ok(note) => note,
        Err(error) => Some(format!("({program} did not complete: {error})")),
    }
}

/// Kill whatever process is listening on `port`, off the async worker.
///
/// Best-effort and platform-specific: the caller only needs the port eventually
/// free, verified by polling, so a failure comes back as a note to print, never
/// as an error. Bounded by `KILL_LISTENERS_TIMEOUT`.
pub async fn kill_listeners_on_port_async(port: u16) -> Option<String> {
    let (program, args) = kill_listeners_command(port);
    kill_bounded_async(
        program,
        args,
        KILL_LISTENERS_TIMEOUT,
        KILL_LISTENERS_DRAIN_GRACE,
    )
    .await
}

/// Wait until loopback `port` both refuses connects and can be bound, or
/// `budget` runs out.
///
/// `probe` answers one poll: `(connect_was_refused, bind_result)`. `retry` runs
/// between polls and is awaited: the harness uses it to kill listeners again,
/// which blocks a thread for up to `KILL_LISTENERS_TIMEOUT` and so must not run
/// on the async worker. Returns `None` once the port is usable, or a note
/// naming what was still wrong and who holds the port ([`port_holders`]) when
/// the budget ran out. Never fails: a serve that follows reports the note in its
/// own failure evidence.
pub async fn wait_for_port_usable<P, Fut, R, RFut>(
    port: u16,
    budget: Duration,
    poll: Duration,
    mut probe: P,
    mut retry: R,
) -> Option<String>
where
    P: FnMut() -> Fut,
    Fut: std::future::Future<Output = (bool, std::io::Result<()>)>,
    R: FnMut() -> RFut,
    RFut: std::future::Future<Output = ()>,
{
    let deadline = tokio::time::Instant::now() + budget;
    loop {
        let (refused, bindable) = probe().await;
        if refused && bindable.is_ok() {
            return None;
        }
        if tokio::time::Instant::now() >= deadline {
            return Some(format!(
                "port {port} still unavailable after {budget:?} (connect refused: {refused}, bind: {bindable:?})\n{}",
                port_holders_async(port).await
            ));
        }
        retry().await;
        tokio::time::sleep(poll).await;
    }
}

/// How long the router's `/health` gets to answer while a chat failure is being
/// reported. It is asked after the chat itself gave up, so a router that hangs
/// must not hang the report as well.
const HEALTH_PROBE_BUDGET: Duration = Duration::from_secs(5);

/// How much of a reply body a failure report quotes: the `/health` reply and the
/// body of a refused request.
const MAX_HEALTH_BYTES: usize = 2048;

/// `body` clipped to [`MAX_HEALTH_BYTES`] characters, so a runaway reply cannot
/// inflate a failure message.
fn clip_body(body: &str) -> String {
    body.chars().take(MAX_HEALTH_BYTES).collect()
}

/// The JSON reply to a non-streaming Anthropic request, or one failure line.
///
/// `success` is whether `status` is a success status. A non-success status is a
/// failure whatever its body looks like, so a gateway's `{}` or an HTML page is
/// not taken for a reply; a success status whose body is not JSON is one too. A
/// success status with an error envelope is returned as the reply, for
/// [`anthropic_error_reply`] to report.
///
/// # Errors
/// The failure line: the status and the start of the body, or why the body is
/// not JSON.
pub fn anthropic_reply(
    success: bool,
    status: impl std::fmt::Display,
    body: &str,
) -> Result<serde_json::Value, String> {
    if !success {
        return Err(http_status_failure("request", status, body));
    }
    serde_json::from_str(body)
        .map_err(|error| format!("the reply was not JSON ({error}): {}", clip_body(body)))
}

/// `reply` as one failure line when it is an Anthropic error envelope (`{"type":
/// "error", "error": {"type": ..., "message": ...}}`), and `None` for any other
/// reply.
///
/// The Anthropic endpoint answers with an envelope when the engine behind it is
/// gone or refused the request, and the steps that sent the request used to
/// record it and fail a later assertion with the reply alone. Recognising it
/// where the reply arrives lets the step fail with the service's own evidence
/// beside it.
#[must_use]
pub fn anthropic_error_reply(reply: &serde_json::Value) -> Option<String> {
    if reply["type"] != "error" {
        return None;
    }
    let kind = reply["error"]["type"].as_str().unwrap_or("unknown");
    let message = reply["error"]["message"].as_str().unwrap_or("<no message>");
    Some(format!(
        "the Anthropic endpoint answered an error ({kind}): {}",
        clip_body(message)
    ))
}

/// One failure line for a request that `what` names and the server answered
/// with a non-success `status`, quoting the start of its `body`.
///
/// A step that only checked the status dropped the body, which is where an
/// engine says why it refused.
#[must_use]
pub fn http_status_failure(what: &str, status: impl std::fmt::Display, body: &str) -> String {
    let body = if body.trim().is_empty() {
        "<empty body>".to_owned()
    } else {
        clip_body(body)
    };
    format!("{what} answered HTTP {status}: {body}")
}

/// The log of the managed service whose record names `endpoint`, if there is
/// exactly one.
///
/// A record is `<services_dir>/<service_id>.json` and the service's log is
/// `<services_dir>/<service_id>.log`, the `log_path:` that `rocm serve --managed`
/// prints. Matching by endpoint is what ties a chat to its service when the
/// scenario's own steps did not keep the serve output.
fn service_log_for_endpoint(
    services_dir: &Path,
    endpoint: &str,
) -> Result<std::path::PathBuf, String> {
    let entries = std::fs::read_dir(services_dir)
        .map_err(|error| format!("cannot read {}: {error}", services_dir.display()))?;
    let mut matches = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            continue;
        };
        if record["endpoint_url"].as_str() == Some(endpoint)
            && let Some(id) = record["service_id"].as_str()
        {
            matches.push(services_dir.join(format!("{id}.log")));
        }
    }
    match matches.len() {
        1 => Ok(matches.remove(0)),
        0 => Err(format!(
            "no service record in {} names {endpoint}",
            services_dir.display()
        )),
        count => Err(format!(
            "{count} service records in {} name {endpoint}",
            services_dir.display()
        )),
    }
}

/// `GET {endpoint}/health`, spelled out for a failure report.
///
/// Lemonade's router answers it (under `/v1`, not at the server root) with each
/// model it has loaded, whether that model's backend is alive and whether it is
/// busy generating, which tells a backend that is still generating from a router
/// that is gone.
async fn health_report(endpoint: &str) -> String {
    let url = format!("{}/health", endpoint.trim_end_matches('/'));
    let client = match reqwest::Client::builder()
        .timeout(HEALTH_PROBE_BUDGET)
        .build()
    {
        Ok(client) => client,
        Err(error) => return format!("GET {url}: <no HTTP client: {error}>"),
    };
    match client.get(&url).send().await {
        Ok(response) => {
            let status = response.status();
            let body = response
                .text()
                .await
                .unwrap_or_else(|error| format!("<unreadable body: {error}>"));
            let body = clip_body(&body);
            format!("GET {url}: {status} {body}")
        }
        Err(error) => format!(
            "GET {url}: <failed within {}s: {error}>",
            HEALTH_PROBE_BUDGET.as_secs()
        ),
    }
}

/// What a chat that never completed leaves to be read: the service's own log
/// and the router's `/health`.
///
/// The harness only sees the client side of such a failure (a timeout reads the
/// same whether the backend was generating, hung or gone), and the service log
/// is deleted with the scenario's temp directory when teardown stops the
/// service, so the log is copied into `results_dir` here, as a failed serve step
/// does. Everything is reported as text rather than failed, because this only
/// runs while another failure is being reported (see [`archive_service_log`]).
pub async fn chat_failure_evidence(
    endpoint: &str,
    services_dir: &Path,
    results_dir: &Path,
    scenario: &str,
) -> String {
    use crate::section;

    let health = health_report(endpoint).await;
    let log = match service_log_for_endpoint(services_dir, endpoint) {
        Ok(path) => {
            let pointer = format!("log_path: {}", path.display());
            let tail = service_log_tail(&pointer);
            let archived = archive_service_log(&pointer, results_dir, scenario);
            format!(
                "{}\n{}",
                section("service log (tail)", &tail),
                section("service log (full)", &archived)
            )
        }
        Err(reason) => section("service log", &format!("<not read: {reason}>")),
    };
    format!("{}\n{log}", section("router health", &health))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{
        MAX_ARCHIVED_LOG_BYTES, SERVE_CLI_MARGIN_SECS, ServeAttempt, anthropic_error_reply,
        anthropic_reply, archive_service_log, chat_failure_evidence, engine_from_serve_args,
        health_report, http_status_failure, parse_log_path, port_is_bindable, probe_text,
        read_clamped, read_clamped_file, reported_endpoint, reported_engine, serve_attempt_report,
        serve_cli_budget, service_log_for_endpoint, service_log_tail, slugify, tail_lines,
        wait_for_port_usable,
    };
    use super::{
        kill_bounded, kill_bounded_async, kill_listeners_command, port_holders, port_holders_async,
    };

    /// What an interactive `rocm serve` leaves on an 80-column terminal: the
    /// rows `render_summary` writes (`apps/rocm/src/serve_summary.rs`; its
    /// `summary_shows_endpoint_model_and_metrics` pins the endpoint row's
    /// value), here with the endpoint on the port the serve moved to. The rows
    /// were copied from that renderer's output for a ready, smoke-tested launch.
    const SUMMARY_SCREEN: &str = "\
Deployment summary
  status               ready
  engine               vllm
  device               rocm gpu 0 (AMD Instinct MI300X)
  model                Qwen/Qwen2.5-7B-Instruct
  endpoint             http://127.0.0.1:11436/v1/chat/completions
  anthropic endpoint   http://127.0.0.1:41000
  time to first token  180 ms
  throughput (approx)  42.1 tok/s
  service              vllm-qwen-1720000000
  stop                 rocm services stop vllm-qwen-1720000000 --yes
  logs                 rocm logs --service vllm-qwen-1720000000
";

    #[test]
    fn reported_endpoint_reads_the_port_the_serve_moved_to() {
        let out = "Port: automatic; endpoint shown after launch\n  endpoint: http://127.0.0.1:11436/v1\n  anthropic endpoint: http://127.0.0.1:11436/anthropic\n";
        assert_eq!(reported_endpoint(out), Some("http://127.0.0.1:11436/v1"));
    }

    #[test]
    fn reported_endpoint_reads_the_interactive_summary_table_row() {
        assert_eq!(
            reported_endpoint(SUMMARY_SCREEN),
            Some("http://127.0.0.1:11436/v1")
        );
    }

    #[test]
    fn reported_endpoint_takes_the_last_row_a_retried_serve_printed() {
        let plain = "managed service already running\n  endpoint: http://127.0.0.1:11435/v1\n\
                     launched again\n  endpoint: http://127.0.0.1:11437/v1\n  status: ready\n";
        assert_eq!(reported_endpoint(plain), Some("http://127.0.0.1:11437/v1"));
        let table = "  endpoint             http://127.0.0.1:11435/v1/chat/completions\n\
                     retrying\n\
                     \x20 endpoint             http://127.0.0.1:11438/v1/chat/completions\n";
        assert_eq!(reported_endpoint(table), Some("http://127.0.0.1:11438/v1"));
        // A later row of the other rendering still wins.
        let mixed = format!("  endpoint: http://127.0.0.1:11435/v1\n{SUMMARY_SCREEN}");
        assert_eq!(reported_endpoint(&mixed), Some("http://127.0.0.1:11436/v1"));
    }

    #[test]
    fn reported_endpoint_is_none_without_a_usable_row() {
        assert_eq!(reported_endpoint(""), None);
        assert_eq!(reported_endpoint("endpoint: shown after launch\n"), None);
        assert_eq!(
            reported_endpoint("anthropic endpoint: http://127.0.0.1:1/v1\n"),
            None
        );
        // The anthropic row of the summary table names a different service URL.
        assert_eq!(
            reported_endpoint("  anthropic endpoint   http://127.0.0.1:41000/v1\n"),
            None
        );
    }

    #[test]
    fn cli_budget_outlasts_the_readiness_timeout_by_a_bounded_margin() {
        for timeout in [90, 2400] {
            let budget = serve_cli_budget(timeout).as_secs();
            assert!(budget > timeout, "the CLI must outlive the readiness wait");
            assert_eq!(budget, timeout + SERVE_CLI_MARGIN_SECS);
        }
        assert_eq!(serve_cli_budget(u64::MAX).as_secs(), u64::MAX);
    }

    const SERVE_PLAN: &str = "\
serve plan
  requested model: Qwen/Qwen3.5-0.8B
  engine: vllm
managed service launched
  service_id: vllm-qwen-qwen3-5-0-8b-1785145816856
  log_path: /tmp/rocm-e2e-abc123/data/services/vllm-qwen.log
  readiness: starting
";

    #[test]
    fn engine_lookup_is_safe_for_missing_or_incomplete_serve_plans() {
        assert_eq!(reported_engine(SERVE_PLAN), Some("vllm"));
        assert_eq!(reported_engine("  engine: lemonade\n"), Some("lemonade"));
        for output in ["", "serve failed", "  engine:   \n"] {
            assert_eq!(reported_engine(output), None);
        }
    }

    #[test]
    fn engine_is_read_from_both_flag_forms_and_absent_otherwise() {
        assert_eq!(
            engine_from_serve_args(&["serve", "m", "--engine", "lemonade", "--managed"]),
            Some("lemonade")
        );
        assert_eq!(
            engine_from_serve_args(&["serve", "m", "--engine=lemonade", "--managed"]),
            Some("lemonade")
        );
        for args in [
            &["serve", "m", "--managed"][..],
            &["serve", "m", "--engine"],
            &["serve", "m", "--engine="],
            &["serve", "m", "--engine", ""],
            &["serve", "m", "--engine", "--managed"],
            &["serve", "m", "--engine=--managed"],
            &["serve", "--engine-version=1"],
        ] {
            assert_eq!(engine_from_serve_args(args), None, "{args:?}");
        }
    }

    #[test]
    fn log_path_is_read_from_the_indented_plan_line() {
        assert_eq!(
            parse_log_path(SERVE_PLAN),
            Some("/tmp/rocm-e2e-abc123/data/services/vllm-qwen.log")
        );
    }

    #[test]
    fn output_without_a_log_path_yields_none() {
        assert_eq!(parse_log_path("serve plan\n  engine: vllm\n"), None);
        assert_eq!(parse_log_path("  log_path:   \n"), None);
    }

    #[test]
    fn tail_keeps_the_last_lines_and_never_panics_on_short_input() {
        let text = (1..=5)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(tail_lines(&text, 2), "4\n5");
        assert_eq!(tail_lines(&text, 99), text);
        assert_eq!(tail_lines("", 3), "");
    }

    #[test]
    fn tail_of_a_real_file_is_quoted_verbatim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("service.log");
        std::fs::write(&path, "boot\nENGINE ERROR: out of memory\n").expect("write log");
        let stdout = format!("managed service launched\n  log_path: {}\n", path.display());
        assert_eq!(
            service_log_tail(&stdout),
            "boot\nENGINE ERROR: out of memory"
        );
    }

    #[test]
    fn invalid_utf8_still_yields_the_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("service.log");
        // A truncated multi-byte sequence, as a killed engine's part-written
        // progress bar leaves behind. The readable lines must survive it.
        let mut bytes = b"loading weights \xff\xfe\nENGINE ERROR: out of memory\n".to_vec();
        bytes.extend_from_slice(b"\xe2\x82");
        std::fs::write(&path, &bytes).expect("write log");
        let stdout = format!("  log_path: {}\n", path.display());
        let reported = service_log_tail(&stdout);
        assert!(
            reported.contains("ENGINE ERROR: out of memory"),
            "tail lost to invalid UTF-8: {reported}"
        );
        assert!(
            reported.starts_with("loading weights "),
            "unexpected tail: {reported}"
        );
    }

    #[test]
    fn every_unreadable_case_explains_itself_instead_of_failing() {
        assert_eq!(
            service_log_tail("managed service launched\n"),
            "<no log_path in serve output>"
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let empty = dir.path().join("empty.log");
        std::fs::write(&empty, "  \n").expect("write log");
        assert_eq!(
            service_log_tail(&format!("  log_path: {}\n", empty.display())),
            format!("<{} is empty>", empty.display())
        );

        let missing = dir.path().join("missing.log");
        let reported = service_log_tail(&format!("  log_path: {}\n", missing.display()));
        assert!(
            reported.starts_with(&format!("<failed to read {}", missing.display())),
            "unexpected message: {reported}"
        );
    }

    /// Write a service log and return the serve stdout that points at it.
    fn planted_log(dir: &std::path::Path, name: &str, body: &[u8]) -> String {
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write log");
        format!("managed service launched\n  log_path: {}\n", path.display())
    }

    /// The whole point: the file the scenario's `TempDir` is about to delete ends
    /// up under the results directory CI uploads, byte for byte.
    #[test]
    fn the_full_log_is_copied_into_the_results_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let results = tempfile::tempdir().expect("tempdir");
        // A startup banner the 40-line tail could not have shown, plus the
        // failure at the end — archiving has to preserve both.
        let body = b"ggml_cuda_init: found 1 ROCm device\nload: failed to load model\n";
        let stdout = planted_log(dir.path(), "lemonade-qwen3-0-6b-1785145816856.log", body);

        let reported =
            archive_service_log(&stdout, results.path(), "14 - A canonical HF checkpoint");

        let expected_name = "14-a-canonical-hf-checkpoint--lemonade-qwen3-0-6b-1785145816856.log";
        assert_eq!(
            reported,
            format!("archived to service-logs/{expected_name}"),
            "the report must name the path as it appears inside the artifact"
        );
        let archived = results.path().join("service-logs").join(expected_name);
        assert_eq!(
            std::fs::read(&archived).expect("archived log"),
            body,
            "the archived copy must be the log verbatim"
        );
    }

    /// Read a log of `body` under an explicit cap. The cap is a parameter so the
    /// boundary can be probed with bytes instead of megabytes.
    fn read_log(body: &[u8], max: u64) -> (Vec<u8>, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("service.log");
        std::fs::write(&path, body).expect("write log");
        read_clamped(&path, max).expect("read log")
    }

    /// A log that grows after its size was read must not be cut at the cap without
    /// saying so. `len` is handed in stale (10 bytes under a 20-byte cap) for a file
    /// that now holds 60: the read keeps the head and tail of what is there and the
    /// note says it grew. Cutting at the cap silently turns this red, and a file
    /// that really fits (stale or not) stays verbatim with no note.
    #[test]
    fn a_log_that_grew_after_its_size_was_read_is_clamped_and_says_so() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("service.log");
        let body: Vec<u8> = (0..60u8).map(|i| b'a' + i % 26).collect();
        std::fs::write(&path, &body).expect("write log");

        let (clamped, note) =
            read_clamped_file(std::fs::File::open(&path).expect("open"), 10, 20).expect("read");
        assert!(note.contains("the file grew while it was read"), "{note}");
        assert!(note.contains("40 bytes elided from the middle"), "{note}");
        let text = String::from_utf8_lossy(&clamped);
        assert!(text.starts_with(&String::from_utf8_lossy(&body[..10]).to_string()));
        assert!(text.ends_with(&String::from_utf8_lossy(&body[50..]).to_string()));

        let (whole, note) =
            read_clamped_file(std::fs::File::open(&path).expect("open"), 60, 100).expect("read");
        assert_eq!((whole, note), (body.clone(), String::new()));
        let (exact, note) =
            read_clamped_file(std::fs::File::open(&path).expect("open"), 60, 60).expect("read");
        assert_eq!((exact, note), (body, String::new()));
    }

    /// A runaway log is bounded, but never at the cost of the startup banner:
    /// both ends survive and the gap says so.
    #[test]
    fn an_oversized_log_keeps_both_ends_and_marks_the_gap() {
        // 26 bytes under a 10-byte cap: 5 from each end, 16 elided.
        let body = b"HEAD-rocm-backend-selected";
        let (clamped, note) = read_log(body, 10);

        let text = String::from_utf8_lossy(&clamped);
        assert!(text.starts_with("HEAD-"), "head lost: {text}");
        assert!(text.ends_with("ected"), "tail lost: {text}");
        assert!(
            text.contains("<<< 16 bytes elided by the E2E harness >>>"),
            "the elision must be stated, not silent: {text}"
        );
        assert_eq!(note, " (16 bytes elided from the middle)");
    }

    /// The cap itself: at exactly the limit nothing may be dropped, and one byte
    /// over must drop exactly that byte — the halves must never overlap and so
    /// never duplicate content into the archive.
    #[test]
    fn the_cap_boundary_neither_over_nor_under_trims() {
        let body = b"abcdefgh";

        let (at_cap, note) = read_log(body, 8);
        assert_eq!(at_cap, body, "a log exactly at the cap must be verbatim");
        assert!(note.is_empty(), "no elision note expected: {note}");

        // One byte over: half = 3, so "abc" and "fgh" survive and "de" is the gap.
        // Asserted whole, so an overlap (which would duplicate bytes) cannot pass.
        let (over_cap, note) = read_log(body, 7);
        assert_eq!(
            String::from_utf8_lossy(&over_cap),
            "abc\n\n<<< 2 bytes elided by the E2E harness >>>\n\nfgh"
        );
        assert_eq!(note, " (2 bytes elided from the middle)");
    }

    /// Reading is bounded by seeking, not by loading the log and trimming it, so
    /// a log far larger than the cap costs no more than a log at the cap.
    #[test]
    fn a_log_far_over_the_cap_is_still_read_in_bounded_space() {
        let body = vec![b'x'; 1024];
        let (clamped, note) = read_log(&body, 16);
        assert_eq!(clamped.len(), 16 + note_marker_len(1008));
        assert_eq!(note, " (1008 bytes elided from the middle)");
    }

    fn note_marker_len(elided: u64) -> usize {
        format!("\n\n<<< {elided} bytes elided by the E2E harness >>>\n\n").len()
    }

    #[test]
    fn every_unarchivable_case_explains_itself_instead_of_failing() {
        let results = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            archive_service_log("managed service launched\n", results.path(), "s"),
            "<not archived: no log_path in serve output>"
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing.log");
        let reported = archive_service_log(
            &format!("  log_path: {}\n", missing.display()),
            results.path(),
            "s",
        );
        assert!(
            reported.starts_with("<not archived: failed to read"),
            "unexpected message: {reported}"
        );
    }

    /// An elided archive still says so in the one line that reaches the failure
    /// message, so nobody reads a truncated log as the whole story.
    #[test]
    fn an_elided_archive_says_so_in_the_report_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let results = tempfile::tempdir().expect("tempdir");
        let body = vec![b'x'; MAX_ARCHIVED_LOG_BYTES as usize + 32];
        let stdout = planted_log(dir.path(), "svc.log", &body);

        let reported = archive_service_log(&stdout, results.path(), "s");

        assert_eq!(
            reported,
            "archived to service-logs/s--svc.log (32 bytes elided from the middle)"
        );
    }

    #[test]
    fn scenario_names_become_filename_safe_slugs() {
        assert_eq!(
            slugify("14 - A canonical Hugging Face checkpoint"),
            "14-a-canonical-hugging-face-checkpoint"
        );
        assert_eq!(slugify("serve/model:Q4_0"), "serve-model-q4-0");
        assert_eq!(slugify("   "), "scenario");
        assert_eq!(slugify(""), "scenario");
    }

    /// The regression #260 is about: a serve that exits 0 and never serves must
    /// carry the engine's own reason, the device it started on, and where the
    /// full log went — none of which the plain readiness timeout reported.
    #[test]
    fn a_stalled_serve_report_carries_every_piece_of_evidence() {
        let mut attempt = ServeAttempt {
            headline: "`rocm serve unsloth/Qwen3-0.6B-GGUF:Q4_0 --engine lemonade --managed` \
                       exited 0, but the endpoint never served `Qwen3-0.6B` within 600s",
            device_state: "device state: drained (48000 MiB free of 49000 MiB, floor 44100 MiB)",
            host_state_at_failure: "host state at failure (unix 5s)\n    none",
            stdout: "managed service launched\n  readiness: starting",
            stderr: "",
            log_tail: "load: failed to load model",
            archived_log: "archived to service-logs/scenario--svc.log",
            stop_status: "lemonade-qwen: stopped",
            backend_evidence: None,
        };
        let report = serve_attempt_report(&attempt);
        assert!(!report.contains("Lemonade backend evidence"), "{report}");
        attempt.backend_evidence = Some("fixture backend identity");
        assert_eq!(
            serve_attempt_report(&attempt),
            format!("{report}\n--- Lemonade backend evidence ---\nfixture backend identity")
        );

        for expected in [
            "exited 0",
            "device state: drained",
            "host state at failure (unix 5s)",
            "readiness: starting",
            "load: failed to load model",
            "service-logs/scenario--svc.log",
            "lemonade-qwen: stopped",
        ] {
            assert!(
                report.contains(expected),
                "'{expected}' missing from the report:\n{report}"
            );
        }
        // Each piece sits under its own header, in the order a reader compares
        // them: what the host looked like before the launch, then at the failure.
        let before = report
            .find("--- state before launch ---\ndevice state: drained")
            .unwrap_or_else(|| panic!("the pre-launch state is not under its header:\n{report}"));
        let at_failure = report
            .find("--- host state at failure ---\nhost state at failure (unix 5s)")
            .unwrap_or_else(|| panic!("the failure-time state is not under its header:\n{report}"));
        let stdout = report
            .find("--- stdout ---")
            .unwrap_or_else(|| panic!("no stdout section:\n{report}"));
        assert!(before < at_failure && at_failure < stdout, "{report}");
        // A silent stream is a finding, so it is labelled rather than dropped.
        assert!(report.contains("stderr: (empty)"), "{report}");
    }

    #[test]
    fn bindable_check_reports_a_held_port() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        assert!(port_is_bindable(port).is_err());
        drop(held);
        assert!(port_is_bindable(port).is_ok());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn port_holders_lists_the_socket_holding_the_port() {
        // Skip where `ss` is absent: the listing then holds only the failure text.
        if std::process::Command::new("ss").arg("-V").output().is_err() {
            return;
        }
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        let text = port_holders(port);
        let ss_section = text.split("fuser -v").next().unwrap();
        assert!(ss_section.contains("LISTEN"), "{text}");
        assert!(ss_section.contains(&format!("127.0.0.1:{port}")), "{text}");
    }

    /// Whatever the two tools say or fail to say, the listing ends with the same
    /// port read from `/proc` and names this process as the holder: that is the
    /// part that works on a lane without `ss` and `fuser`.
    #[cfg(target_os = "linux")]
    #[test]
    fn port_holders_ends_with_the_proc_view_naming_the_holder() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();
        let text = port_holders(port);
        let proc_view = text
            .split_once("/proc view of port")
            .unwrap_or_else(|| panic!("no /proc view in the listing:\n{text}"))
            .1;
        assert!(
            proc_view.contains(&format!("LISTEN 127.0.0.1:{port} ")),
            "{text}"
        );
        assert!(
            proc_view.contains(&format!("owner=pid {} (", std::process::id())),
            "{text}"
        );
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn wait_for_port_usable_waits_out_a_bound_but_refused_port() {
        let polls = std::cell::Cell::new(0u32);
        let retries = std::cell::Cell::new(0u32);
        let note = wait_for_port_usable(
            1,
            Duration::from_secs(5),
            Duration::from_millis(1),
            || {
                polls.set(polls.get() + 1);
                // Refused throughout, but bind fails for the first 3 polls.
                let bind = if polls.get() <= 3 {
                    Err(std::io::Error::from(std::io::ErrorKind::AddrInUse))
                } else {
                    Ok(())
                };
                std::future::ready((true, bind))
            },
            || {
                retries.set(retries.get() + 1);
                std::future::ready(())
            },
        )
        .await;
        assert_eq!(note, None);
        assert_eq!((polls.get(), retries.get()), (4, 3));
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn wait_for_port_usable_reports_the_port_when_the_budget_runs_out() {
        let note = wait_for_port_usable(
            1,
            Duration::from_millis(20),
            Duration::from_millis(5),
            || {
                std::future::ready((
                    true,
                    Err(std::io::Error::from(std::io::ErrorKind::AddrInUse)),
                ))
            },
            || std::future::ready(()),
        )
        .await
        .expect("a port that never frees must produce a note");
        assert!(note.contains("port 1 still unavailable"), "{note}");
        assert!(note.contains("AddrInUse"), "{note}");
    }

    /// A stand-in for `fuser` stuck on a hung mount: a program that does not exit
    /// by itself within the test.
    #[cfg(unix)]
    fn never_exits() -> (&'static str, &'static [&'static str]) {
        ("sleep", &["30"])
    }

    #[cfg(windows)]
    fn never_exits() -> (&'static str, &'static [&'static str]) {
        ("ping.exe", &["-n", "30", "127.0.0.1"])
    }

    /// The deadline is what bounds a stalled holder probe: it returns at the
    /// deadline with the text saying so, rather than at the program's own end.
    /// Delete the deadline (pass a timeout longer than the program runs) and the
    /// elapsed assertion fails after the stand-in exits on its own.
    #[test]
    fn a_probe_that_never_exits_is_killed_at_its_deadline() {
        let (program, args) = never_exits();
        let started = std::time::Instant::now();
        let text = probe_text(
            program,
            args,
            Duration::from_millis(300),
            Duration::from_millis(200),
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(15),
            "returned after {elapsed:?}, far past the 300ms deadline"
        );
        assert!(
            text.contains("did not exit within 300ms and was killed"),
            "{text}"
        );
    }

    #[test]
    fn a_probe_that_is_not_installed_says_so() {
        let text = probe_text(
            "rocm-cli-test-no-such-holder-tool",
            &[],
            Duration::from_secs(5),
            Duration::from_millis(200),
        );
        assert!(
            text.starts_with("(could not run rocm-cli-test-no-such-holder-tool: "),
            "{text}"
        );
    }

    /// A tool that fails still gets its stderr into the listing, which is where
    /// `fuser -v` prints. Unix only: it needs `sh`.
    #[cfg(unix)]
    #[test]
    fn a_probe_that_writes_stderr_and_fails_keeps_both_streams() {
        let text = probe_text(
            "sh",
            &["-c", "echo on-stdout; echo on-stderr >&2; exit 1"],
            Duration::from_secs(10),
            Duration::from_secs(2),
        );
        assert_eq!(text, "on-stdout\non-stderr");
    }

    /// The async listing returns promptly on every platform and has the same
    /// shape as the blocking one: on Linux both tools named, each followed by its
    /// output or why not; elsewhere the fallback line.
    #[tokio::test(flavor = "current_thread")]
    async fn the_async_holder_listing_returns_promptly_and_names_its_source() {
        let started = std::time::Instant::now();
        let text = port_holders_async(1).await;
        let elapsed = started.elapsed();
        // Two probes at 5 s each is the worst case on Linux; the fallback is instant.
        assert!(
            elapsed < Duration::from_secs(30),
            "took {elapsed:?}: {text}"
        );
        if cfg!(target_os = "linux") {
            assert!(text.contains("ss -tanp 'sport = :1':"), "{text}");
            assert!(text.contains("fuser -v 1/tcp:"), "{text}");
        } else {
            assert_eq!(text, "no holder listing for port 1 on this platform");
        }
    }

    /// Where there is no `ss`/`fuser` to run, the listing says so rather than
    /// returning nothing: a failure message with an empty holder section would
    /// read as "nothing holds the port".
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn port_holders_says_it_cannot_list_off_linux() {
        assert_eq!(
            port_holders(8080),
            "no holder listing for port 8080 on this platform"
        );
    }

    fn owned(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    /// The deadline is what bounds the listener kill: a command that never exits
    /// is killed and reported at it. Delete the deadline (a timeout longer than
    /// the stand-in runs) and the elapsed assertion fails once the stand-in exits
    /// on its own.
    #[test]
    fn a_kill_that_never_exits_is_killed_at_its_deadline() {
        let (program, args) = never_exits();
        let started = std::time::Instant::now();
        let note = kill_bounded(
            program,
            &owned(args),
            Duration::from_millis(300),
            Duration::from_millis(200),
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(15),
            "returned after {elapsed:?}, far past the 300ms deadline"
        );
        assert_eq!(
            note.as_deref(),
            Some(&*format!(
                "({program} did not exit within 300ms and was killed)"
            ))
        );
    }

    /// A kill that ran to its end is not a problem to report, whatever it exited
    /// with: `fuser -k` exits 1 when nothing listens, which is the normal case.
    #[test]
    fn a_kill_that_finishes_reports_nothing_even_when_it_fails() {
        #[cfg(unix)]
        let (program, args) = ("sh", owned(&["-c", "exit 1"]));
        #[cfg(windows)]
        let (program, args) = ("cmd.exe", owned(&["/C", "exit 1"]));
        assert_eq!(
            kill_bounded(
                program,
                &args,
                Duration::from_secs(10),
                Duration::from_secs(2)
            ),
            None
        );
    }

    #[test]
    fn a_kill_that_is_not_installed_says_so() {
        let note = kill_bounded(
            "rocm-cli-test-no-such-kill-tool",
            &[],
            Duration::from_secs(5),
            Duration::from_millis(200),
        )
        .expect("a missing program must be reported");
        assert!(
            note.starts_with("(could not run rocm-cli-test-no-such-kill-tool: "),
            "{note}"
        );
    }

    /// The kill command names the port it was asked about, on both platforms.
    #[test]
    fn the_kill_command_targets_the_port() {
        let (program, args) = kill_listeners_command(11435);
        assert_eq!(program, if cfg!(windows) { "powershell" } else { "bash" });
        assert!(args.iter().any(|arg| arg.contains("11435")), "{args:?}");
    }

    /// The async kill runs the blocking command off the worker: on a
    /// single-threaded runtime a ticker keeps ticking for the whole 300 ms the
    /// stand-in is allowed. Replace `spawn_blocking` with a direct call and the
    /// worker is held for those 300 ms, the ticker gets none.
    #[tokio::test(flavor = "current_thread")]
    async fn the_async_kill_does_not_hold_the_worker() {
        let (program, args) = never_exits();
        let ticks = std::sync::atomic::AtomicU32::new(0);
        let ticker = async {
            loop {
                tokio::time::sleep(Duration::from_millis(20)).await;
                ticks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let kill = kill_bounded_async(
            program,
            owned(args),
            Duration::from_millis(300),
            Duration::from_millis(200),
        );
        let note = tokio::select! {
            note = kill => note,
            () = ticker => unreachable!("the ticker never ends"),
        };
        assert!(
            note.is_some_and(|note| note.contains("was killed")),
            "the stand-in must be killed at its deadline"
        );
        let ticks = ticks.load(std::sync::atomic::Ordering::Relaxed);
        assert!(ticks >= 3, "the worker was held: only {ticks} ticks");
    }

    /// A scenario's services directory as `rocm serve --managed` leaves it: a
    /// record and a log per service, named by the service id.
    fn services_dir_with(records: &[(&str, &str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("cannot create a temp dir");
        for (id, endpoint, log) in records {
            std::fs::write(
                dir.path().join(format!("{id}.json")),
                serde_json::json!({"service_id": id, "endpoint_url": endpoint}).to_string(),
            )
            .expect("cannot write the record");
            std::fs::write(dir.path().join(format!("{id}.log")), log)
                .expect("cannot write the log");
        }
        dir
    }

    #[test]
    fn the_log_found_is_the_one_of_the_service_serving_the_endpoint() {
        let dir = services_dir_with(&[
            ("svc-a", "http://127.0.0.1:1111/v1", "log a"),
            ("svc-b", "http://127.0.0.1:2222/v1", "log b"),
        ]);

        let log = service_log_for_endpoint(dir.path(), "http://127.0.0.1:2222/v1")
            .expect("one record names the endpoint");
        assert_eq!(log, dir.path().join("svc-b.log"));

        // No record, or two, is a reason in the report rather than a guess.
        let missing = "http://127.0.0.1:3333/v1";
        let reason = service_log_for_endpoint(dir.path(), missing).expect_err("no record");
        assert!(reason.contains(missing), "{reason}");
        let twice = services_dir_with(&[
            ("svc-a", "http://127.0.0.1:1111/v1", ""),
            ("svc-c", "http://127.0.0.1:1111/v1", ""),
        ]);
        let reason = service_log_for_endpoint(twice.path(), "http://127.0.0.1:1111/v1")
            .expect_err("two records");
        assert!(reason.starts_with("2 service records"), "{reason}");
    }

    /// Issue #1157: a chat that timed out left no trace of the router or backend.
    /// The report quotes the log, archives it where CI uploads it, and says what
    /// `/health` answered (here: nothing listens, which is itself the finding).
    #[tokio::test]
    async fn a_failed_chat_reports_the_service_log_and_archives_it() {
        let endpoint = {
            let port = std::net::TcpListener::bind("127.0.0.1:0")
                .expect("cannot reserve a port")
                .local_addr()
                .expect("no local address")
                .port();
            format!("http://127.0.0.1:{port}/v1")
        };
        let services = services_dir_with(&[(
            "lemonade-qwen",
            &endpoint,
            "router: loading\nbackend: llama-server stalled\n",
        )]);
        let results = tempfile::tempdir().expect("cannot create a results dir");

        let report = chat_failure_evidence(
            &endpoint,
            services.path(),
            results.path(),
            "serve-57 - A registered vision GGUF",
        )
        .await;

        assert!(report.contains("backend: llama-server stalled"), "{report}");
        assert!(
            report.contains(
                "archived to service-logs/serve-57-a-registered-vision-gguf--lemonade-qwen.log"
            ),
            "{report}"
        );
        assert!(report.contains("/health: <failed within"), "{report}");
        let archived = results
            .path()
            .join("service-logs/serve-57-a-registered-vision-gguf--lemonade-qwen.log");
        assert_eq!(
            std::fs::read_to_string(archived).expect("the log was not archived"),
            "router: loading\nbackend: llama-server stalled\n"
        );
    }

    /// A chat with no service record still reports, with the reason, rather
    /// than failing the failure report.
    #[tokio::test]
    async fn a_failed_chat_without_a_service_record_says_so() {
        let services = tempfile::tempdir().expect("cannot create a temp dir");
        let results = tempfile::tempdir().expect("cannot create a results dir");

        let report = chat_failure_evidence(
            "http://127.0.0.1:9/v1",
            services.path(),
            results.path(),
            "scenario",
        )
        .await;

        assert!(report.contains("<not read: no service record"), "{report}");
        assert!(!results.path().join("service-logs").exists());
    }

    /// The probe asks `{endpoint}/health`, where Lemonade's router answers (the
    /// server root has none, it is a 404), and quotes what it said: `is_busy`
    /// is what tells a backend still generating from one that is gone.
    #[tokio::test]
    async fn the_health_report_quotes_what_the_endpoints_health_route_says() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("cannot bind");
        let port = listener.local_addr().expect("no local address").port();
        let server = std::thread::spawn(move || {
            use std::io::{Read as _, Write as _};
            let (mut stream, _) = listener.accept().expect("no request");
            let mut request = [0_u8; 1024];
            let read = stream.read(&mut request).expect("cannot read the request");
            let body = r#"{"all_models_loaded":[{"is_busy":true}]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .expect("cannot answer");
            String::from_utf8_lossy(&request[..read]).into_owned()
        });

        let report = health_report(&format!("http://127.0.0.1:{port}/v1")).await;

        let request = server.join().expect("the server thread panicked");
        assert!(request.starts_with("GET /v1/health "), "{request}");
        assert!(report.contains("200 OK"), "{report}");
        assert!(report.contains(r#""is_busy":true"#), "{report}");
    }

    /// The error envelope the Anthropic endpoint answers with when the engine
    /// behind it is gone is a failure, named with its type and message; a Message
    /// is not, and neither is a value that is not an object.
    #[test]
    fn an_anthropic_error_envelope_is_a_failure_and_a_message_is_not() {
        let envelope = serde_json::json!({
            "type": "error",
            "error": {"type": "api_error", "message": "cannot schedule new futures after shutdown"},
        });
        assert_eq!(
            anthropic_error_reply(&envelope).as_deref(),
            Some(
                "the Anthropic endpoint answered an error (api_error): cannot schedule new \
                 futures after shutdown"
            )
        );
        let message = serde_json::json!({"type": "message", "role": "assistant", "content": []});
        assert_eq!(anthropic_error_reply(&message), None);
        assert_eq!(anthropic_error_reply(&serde_json::Value::Null), None);
    }

    /// An envelope with no detail is still a failure, and says what it lacked
    /// instead of quoting an empty string.
    #[test]
    fn an_anthropic_error_envelope_without_detail_still_fails_and_says_so() {
        let reply = serde_json::json!({"type": "error"});
        assert_eq!(
            anthropic_error_reply(&reply).as_deref(),
            Some("the Anthropic endpoint answered an error (unknown): <no message>")
        );
    }

    /// A refused request quotes the start of the body the server sent, marks an
    /// empty one, and never quotes more than the bound however long the body is.
    #[test]
    fn a_refused_request_quotes_a_bounded_body_and_marks_an_empty_one() {
        assert_eq!(
            http_status_failure("streaming request", 500, "engine core is gone"),
            "streaming request answered HTTP 500: engine core is gone"
        );
        assert_eq!(
            http_status_failure("streaming request", 502, "  \n"),
            "streaming request answered HTTP 502: <empty body>"
        );
        let long = "x".repeat(10_000);
        let line = http_status_failure("streaming request", 500, &long);
        let prefix = "streaming request answered HTTP 500: ";
        assert_eq!(line.chars().count(), prefix.len() + super::MAX_HEALTH_BYTES);
    }

    /// A non-success status is a failure whatever the body looks like, so a
    /// gateway's `{}` or an HTML page is not taken for a reply; a success status
    /// returns the JSON, an error envelope included, and a success status with a
    /// body that is not JSON is a failure that quotes it.
    #[test]
    fn a_non_success_status_is_never_taken_for_an_anthropic_reply() {
        assert_eq!(
            anthropic_reply(false, 502, "{}"),
            Err("request answered HTTP 502: {}".to_owned())
        );
        assert_eq!(
            anthropic_reply(false, 503, "<html>bad gateway</html>"),
            Err("request answered HTTP 503: <html>bad gateway</html>".to_owned())
        );
        assert_eq!(
            anthropic_reply(true, 200, r#"{"type":"message"}"#),
            Ok(serde_json::json!({"type": "message"}))
        );
        let envelope = r#"{"type":"error","error":{"type":"api_error","message":"gone"}}"#;
        let reply = anthropic_reply(true, 200, envelope).expect("an envelope is returned");
        assert!(anthropic_error_reply(&reply).is_some(), "{reply}");
        let failure = anthropic_reply(true, 200, "not json").expect_err("not JSON");
        assert!(
            failure.starts_with("the reply was not JSON (") && failure.ends_with("): not json"),
            "{failure}"
        );
    }
}
