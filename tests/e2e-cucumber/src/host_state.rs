// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A snapshot of who listens on the serve ports and which engine processes are
//! alive, for failure reports and the teardown audit.
//!
//! A serve step that fails because a port or the device is still held shows the
//! client side only. The holder is usually gone by the time the report is
//! written, so the report needs a listing taken *before* the launch and another
//! taken at the moment of failure; the difference between them is the evidence.
//! [`port_holders`](crate::serve_log::port_holders) answers the narrower
//! question of who holds one port that never became usable.
//!
//! The parsing is separate from the probing so it is tested on fixed text:
//! [`snapshot`] takes the probe runner as an argument and reads `ss -tanp` and
//! `ps -eo pid,ppid,stat,etimes,args` through it, and [`capture`] runs it with the
//! real tools on Linux. A probe that could not be read is a [`Reading::Unread`]
//! with its reason, never an empty list, so a missing tool is not read as
//! "nothing is running"; other platforms report both probes unread.

use std::path::Path;
#[cfg(target_os = "linux")]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

/// The ports `rocm serve` scans when `--port` is omitted: `AUTO_PORT_FIRST`
/// through `AUTO_PORT_LAST` in `apps/rocm/src/serve_port.rs`.
///
/// Only a diagnostic filter: a value that drifted from the product would narrow
/// the listing, not change any scenario's outcome.
const SERVE_PORTS: std::ops::RangeInclusive<u16> = 11435..=11535;

/// Other ports a scenario's engine or the CLI's built-in assistant can hold:
/// vLLM's own default, the assistant (`ASSISTANT_PORT` in `serving_steps.rs`)
/// and Lemonade's router.
const OTHER_ENGINE_PORTS: [u16; 3] = [8000, 8001, 13305];

/// A process whose command line contains one of these is listed. Engines show
/// up under the name of their server (`vllm`, its `EngineCore` child, `lemond`,
/// `llama-server`) and ROCm's own supervisors under `rocmd` or `rocm-engine`.
const ENGINE_MARKERS: [&str; 7] = [
    "vllm",
    "EngineCore",
    "lemond",
    "lemonade",
    "llama-server",
    "rocmd",
    "rocm-engine",
];

/// Longest line kept from `ps`: a vLLM command line can run to kilobytes.
const MAX_LINE_CHARS: usize = 240;

/// How long each probe (`ss`, `ps`) runs before it is killed; both answer in
/// milliseconds on a healthy host.
#[cfg(target_os = "linux")]
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a finished or killed probe gets for its output pipes to close.
#[cfg(target_os = "linux")]
const PROBE_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// What one probe found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reading {
    /// The probe ran; the rows it kept, possibly none.
    Rows(Vec<String>),
    /// The probe could not be read, and why. This is not "none".
    Unread(String),
}

impl Reading {
    /// The rows found; empty for an unread probe.
    #[must_use]
    pub fn rows(&self) -> &[String] {
        match self {
            Self::Rows(rows) => rows,
            Self::Unread(_) => &[],
        }
    }

    fn render(&self) -> String {
        match self {
            Self::Rows(rows) if rows.is_empty() => "    none".to_owned(),
            Self::Rows(rows) => rows
                .iter()
                .map(|row| format!("    {row}"))
                .collect::<Vec<_>>()
                .join("\n"),
            Self::Unread(reason) => format!("    not read: {reason}"),
        }
    }
}

/// What was listening and running at one moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostState {
    /// Seconds since the Unix epoch when the snapshot was taken.
    pub taken_at_unix_secs: u64,
    /// `ss` rows whose local port is a watched one, every socket state: a
    /// `TIME-WAIT` row has no process behind it and still blocks a bind.
    pub listeners: Reading,
    /// `ps` rows (pid, parent, state, age in seconds, command line) of live engine
    /// processes; unreaped (zombie) ones are left out.
    pub processes: Reading,
}

impl HostState {
    /// Whether an engine process or a socket that is still in use was found. A
    /// run with neither is not worth a line in the teardown audit.
    ///
    /// A `TIME-WAIT` row does not count: any scenario that served a request
    /// leaves one on its port for a minute after a clean stop, so counting it
    /// would record nearly every serve. It is still listed when something else
    /// qualifies the entry, and the listings taken before a launch and at a
    /// failure show it either way.
    #[must_use]
    pub fn has_findings(&self) -> bool {
        !self.processes.rows().is_empty()
            || self
                .listeners
                .rows()
                .iter()
                .any(|row| !row.starts_with("TIME-WAIT"))
    }

    /// The snapshot as report text, under `label` (for example `before launch`).
    #[must_use]
    pub fn render(&self, label: &str) -> String {
        format!(
            "host state {label} (unix {}s)\n  listeners on {}-{} and {}:\n{}\n  engine processes \
             (pid ppid state age_s command):\n{}",
            self.taken_at_unix_secs,
            SERVE_PORTS.start(),
            SERVE_PORTS.end(),
            OTHER_ENGINE_PORTS.map(|port| port.to_string()).join(", "),
            self.listeners.render(),
            self.processes.render(),
        )
    }
}

/// A snapshot in which neither probe could be read, for `reason`.
#[must_use]
pub fn unread(reason: &str) -> HostState {
    HostState {
        taken_at_unix_secs: now_unix_secs(),
        listeners: Reading::Unread(reason.to_owned()),
        processes: Reading::Unread(reason.to_owned()),
    }
}

/// Whether a serve can use `port`: one of the ports `rocm serve` scans, or one
/// an engine or the built-in assistant holds.
#[must_use]
pub fn is_watched_port(port: u16) -> bool {
    SERVE_PORTS.contains(&port) || OTHER_ENGINE_PORTS.contains(&port)
}

/// The local port of one `ss -tan` row: its fourth column, `<address>:<port>`
/// with a bracketed IPv6 address or a `*` wildcard.
fn local_port(row: &str) -> Option<u16> {
    row.split_whitespace()
        .nth(3)?
        .rsplit_once(':')?
        .1
        .parse()
        .ok()
}

fn truncated(line: &str) -> String {
    let line = line.trim();
    if line.chars().count() <= MAX_LINE_CHARS {
        return line.to_owned();
    }
    let kept: String = line.chars().take(MAX_LINE_CHARS).collect();
    format!("{kept}…")
}

/// The rows of `ss -tanp` output whose *local* port satisfies `watch`.
///
/// A client connection to a watched port has that port in the peer column only
/// and is left out: it is not what holds the port. The header row has no numeric
/// local port, so it never matches.
fn listeners_where(ss_output: &str, watch: &dyn Fn(u16) -> bool) -> Vec<String> {
    ss_output
        .lines()
        .filter(|row| local_port(row).is_some_and(watch))
        .map(truncated)
        .collect()
}

/// The columns [`snapshot`] asks `ps` for. [`engine_process_lines`] reads the
/// state from the column at [`PS_STATE_COLUMN`], so the two move together.
const PS_COLUMNS: &str = "pid,ppid,stat,etimes,args";

/// Where `stat` sits in [`PS_COLUMNS`], counting from zero.
const PS_STATE_COLUMN: usize = 2;

/// Whether a `ps` row is a zombie: an exited process its parent has not reaped.
/// It still has a row (and a name that can match an engine marker, as in
/// `[vllm] <defunct>`) but holds no socket and no device memory, so it is not a
/// leftover engine.
fn is_zombie(row: &str) -> bool {
    row.split_whitespace()
        .nth(PS_STATE_COLUMN)
        .is_some_and(|state| state.starts_with('Z'))
}

/// The rows of `ps -eo` [`PS_COLUMNS`] output that belong to a live engine or to
/// ROCm's supervisors.
fn engine_process_lines(ps_output: &str) -> Vec<String> {
    ps_output
        .lines()
        .filter(|row| !is_zombie(row))
        .filter(|row| ENGINE_MARKERS.iter().any(|marker| row.contains(marker)))
        .map(truncated)
        .collect()
}

/// A probe runner: runs a program with arguments and returns its stdout, or why
/// it could not be read.
pub type ProbeRunner = dyn Fn(&str, &[&str]) -> Result<String, String>;

/// Run `ss` and `ps` through `run` and keep the rows whose local port satisfies
/// `watch`.
///
/// The runner is an argument so a test can feed fixed output and so a failed
/// probe is exercised on every platform; [`capture`] passes the real one.
#[must_use]
pub fn snapshot(run: &ProbeRunner, watch: &dyn Fn(u16) -> bool) -> HostState {
    let rows = |reading: Result<String, String>, keep: &dyn Fn(&str) -> Vec<String>| match reading {
        Ok(text) => Reading::Rows(keep(&text)),
        Err(reason) => Reading::Unread(reason),
    };
    HostState {
        taken_at_unix_secs: now_unix_secs(),
        listeners: rows(run("ss", &["-tanp"]), &|text| listeners_where(text, watch)),
        processes: rows(run("ps", &["-eo", PS_COLUMNS]), &|text| {
            engine_process_lines(text)
        }),
    }
}

#[cfg(target_os = "linux")]
fn run_probe(program: &str, args: &[&str]) -> Result<String, String> {
    use crate::capability::Finished;
    let mut command = std::process::Command::new(program);
    command.args(args);
    match crate::capability::output_within(command, PROBE_TIMEOUT, PROBE_DRAIN_GRACE) {
        Err(error) => Err(format!("could not run {program}: {error}")),
        Ok(Finished::WaitFailed(error)) => {
            Err(format!("{program} could not be waited on: {error}"))
        }
        Ok(Finished::TimedOut { .. }) => Err(format!(
            "{program} did not exit within {PROBE_TIMEOUT:?} and was killed"
        )),
        Ok(Finished::Exited { output, .. }) if output.status.success() => {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        }
        Ok(Finished::Exited { output, .. }) => Err(format!(
            "{program} exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )),
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// [`snapshot`] with the ports a serve can use ([`is_watched_port`]): what
/// [`capture`] takes, with the probe runner left to the caller so a test can
/// check that filter against fixed output.
#[must_use]
pub fn capture_with(run: &ProbeRunner) -> HostState {
    snapshot(run, &is_watched_port)
}

/// Take a snapshot now.
///
/// Blocks its thread for the probes (bounded, a few milliseconds when healthy);
/// async callers use [`capture_async`]. Linux only: elsewhere both probes are
/// reported unread.
#[must_use]
pub fn capture() -> HostState {
    #[cfg(target_os = "linux")]
    {
        capture_with(&run_probe)
    }
    #[cfg(not(target_os = "linux"))]
    {
        unread("the listing reads `ss` and `ps`, which this harness runs on Linux only")
    }
}

/// [`capture`] off the async worker.
pub async fn capture_async() -> HostState {
    match tokio::task::spawn_blocking(capture).await {
        Ok(state) => state,
        Err(error) => unread(&format!("the snapshot did not complete: {error}")),
    }
}

/// Start of the account `stop_managed_services` (in `tests/e2e.rs`) returns when
/// the scenario's isolated root has no service directory.
pub const NO_SERVICE_RECORDS: &str = "no service records";

/// Start of the account `stop_managed_services` returns when the directory holds
/// no record to stop.
pub const NO_SERVICES_RECORDED: &str = "no services recorded";

/// A service whose `rocm services stop` exited non-zero. `stop_managed_services`
/// puts this in its outcome line and [`teardown_audit_entry`] looks for it, so
/// the two cannot drift apart.
pub const STOP_FAILED: &str = "STOP FAILED";

/// A service whose `rocm services stop` could not be started.
pub const STOP_NOT_RUN: &str = "STOP NOT RUN";

/// A service record that could not be read, so its service was not stopped.
pub const RECORD_UNREADABLE: &str = "UNREADABLE record";

/// A service record that could not be parsed, so its service was not stopped.
pub const RECORD_UNPARSABLE: &str = "UNPARSABLE record";

/// A service record with no `service_id`, so its service was not stopped.
pub const RECORD_NO_SERVICE_ID: &str = "record has no service_id";

/// The markers of a stop outcome line that mean the engine it started may still
/// be running.
const UNSTOPPED_MARKERS: [&str; 5] = [
    STOP_FAILED,
    STOP_NOT_RUN,
    RECORD_UNREADABLE,
    RECORD_UNPARSABLE,
    RECORD_NO_SERVICE_ID,
];

/// Whether `stop_outcomes` (what `stop_managed_services` returned) says the
/// scenario launched no service, so there is no teardown to audit.
#[must_use]
pub fn launched_nothing(stop_outcomes: &str) -> bool {
    stop_outcomes.starts_with(NO_SERVICE_RECORDS) || stop_outcomes.starts_with(NO_SERVICES_RECORDED)
}

/// The `host-state.log` entry for one scenario's teardown, or `None` when
/// nothing about it is worth recording.
///
/// An entry is worth writing when a service was not stopped or when `state`,
/// read after the stops, still shows a live socket or an engine process: either
/// is how a later scenario's serve meets a port or a device it cannot get. A
/// scenario that launched no service has no teardown to audit, whatever else is
/// running on the host, so a quiet host and an unrelated process are not
/// recorded.
///
/// The listing is of the whole host. Where scenarios run concurrently (the
/// lanes without a GPU) an entry can therefore name another scenario's process.
#[must_use]
pub fn teardown_audit_entry(
    scenario: &str,
    stop_outcomes: &str,
    state: &HostState,
) -> Option<String> {
    if launched_nothing(stop_outcomes) {
        return None;
    }
    let stop_failed = UNSTOPPED_MARKERS
        .iter()
        .any(|marker| stop_outcomes.contains(marker));
    if !stop_failed && !state.has_findings() {
        return None;
    }
    Some(format!(
        "=== {scenario} ===\nstops: {stop_outcomes}\n{}\n",
        state.render("after teardown")
    ))
}

/// The file in the results directory that [`append_audit_entry`] writes.
pub const AUDIT_LOG_NAME: &str = "host-state.log";

/// Append `entry` to [`AUDIT_LOG_NAME`] in `results_dir`.
///
/// The directory and the file are created when they are missing. Earlier entries
/// are kept: the log holds one entry per scenario that left something behind.
///
/// # Errors
/// Returns the I/O error from creating the directory or writing the file.
pub fn append_audit_entry(results_dir: &Path, entry: &str) -> std::io::Result<()> {
    use std::io::Write as _;
    std::fs::create_dir_all(results_dir)?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results_dir.join(AUDIT_LOG_NAME))?
        .write_all(entry.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real `ss -tanp` shape, with the rows that must be left out: an
    /// unrelated port, a port just past the range, and a client connection that
    /// names a watched port only as its peer.
    const SS: &str = "\
State     Recv-Q Send-Q Local Address:Port  Peer Address:Port Process
LISTEN    0      2048   127.0.0.1:11435     0.0.0.0:*     users:((\"python3\",pid=4242,fd=7))
TIME-WAIT 0      0      127.0.0.1:11436     127.0.0.1:50000
LISTEN    0      128    [::1]:11500         [::]:*
LISTEN    0      128    *:8001              *:*
ESTAB     0      0      127.0.0.1:41753     127.0.0.1:11435
LISTEN    0      128    0.0.0.0:22          0.0.0.0:*
LISTEN    0      128    127.0.0.1:11536     0.0.0.0:*
";

    /// A real `ps -eo pid,ppid,stat,etimes,args` shape. Two rows are zombies of an
    /// engine that exited and was not reaped, which `ps` still prints under the
    /// engine's name.
    const PS: &str = "\
    PID    PPID STAT ELAPSED COMMAND
      1       0 Ss     90000 /sbin/init
   4242    4200 Sl       120 /opt/runtimes/bin/python3 /opt/runtimes/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct
   4300    4242 Sl       118 VLLM::EngineCore
   4400       1 Ssl       60 /usr/local/bin/lemond --port 13305
   4500    4400 Sl        59 /usr/bin/llama-server -m model.gguf
   4600       1 Ss       500 /build/release/rocmd run
   4700    4242 Z          5 [vllm] <defunct>
   4701    4242 ZN         5 [lemond] <defunct>
   9998    9990 R          0 ps -eo pid,ppid,stat,etimes,args
";

    fn fixed(
        ss: &'static str,
        ps: &'static str,
    ) -> impl Fn(&str, &[&str]) -> Result<String, String> {
        move |program, _args| match program {
            "ss" => Ok(ss.to_owned()),
            "ps" => Ok(ps.to_owned()),
            other => Err(format!("unexpected probe {other}")),
        }
    }

    fn quiet() -> HostState {
        HostState {
            taken_at_unix_secs: 9,
            listeners: Reading::Rows(Vec::new()),
            processes: Reading::Rows(Vec::new()),
        }
    }

    fn with_process() -> HostState {
        HostState {
            processes: Reading::Rows(vec!["4242 1 5 vllm serve".to_owned()]),
            ..quiet()
        }
    }

    fn ports_of(reading: &Reading) -> Vec<u16> {
        reading
            .rows()
            .iter()
            .filter_map(|row| local_port(row))
            .collect()
    }

    #[test]
    fn the_production_filter_keeps_only_rows_held_on_a_watched_local_port() {
        let state = capture_with(&fixed(SS, PS));
        assert_eq!(
            ports_of(&state.listeners),
            [11435, 11436, 11500, 8001],
            "{state:#?}"
        );
        assert!(
            state
                .listeners
                .rows()
                .iter()
                .any(|row| row.starts_with("TIME-WAIT") && row.contains(":11436")),
            "a TIME-WAIT row blocks a bind and has no process: {state:#?}"
        );
    }

    #[test]
    fn the_range_edges_are_inside_and_their_neighbours_outside() {
        assert!(is_watched_port(11435) && is_watched_port(11535));
        assert!(!is_watched_port(11434) && !is_watched_port(11536));
        assert!(is_watched_port(8000) && is_watched_port(8001) && is_watched_port(13305));
    }

    #[test]
    fn the_header_row_and_unparsable_rows_never_match() {
        assert!(
            listeners_where("State Recv-Q Send-Q Local Address:Port\nnot a row", &|_| {
                true
            })
            .is_empty()
        );
        assert_eq!(local_port("LISTEN 0 0 *:notaport"), None);
    }

    #[test]
    fn engine_and_supervisor_processes_are_listed_and_the_rest_are_not() {
        let state = capture_with(&fixed(SS, PS));
        let pids: Vec<_> = state
            .processes
            .rows()
            .iter()
            .filter_map(|row| row.split_whitespace().next())
            .collect();
        assert_eq!(pids, ["4242", "4300", "4400", "4500", "4600"], "{state:#?}");
    }

    #[test]
    fn an_exited_engine_that_was_not_reaped_is_not_listed() {
        let state = capture_with(&fixed(SS, PS));
        let rows = state.processes.rows();
        for zombie in ["4700", "4701"] {
            assert!(
                !rows
                    .iter()
                    .any(|row| row.split_whitespace().next() == Some(zombie)),
                "a zombie holds no port or device memory, so it is no leftover: {rows:#?}"
            );
        }
        assert!(
            !rows.iter().any(|row| row.contains("<defunct>")),
            "{rows:#?}"
        );
    }

    #[test]
    fn a_host_holding_only_zombies_has_no_findings() {
        const ONLY_ZOMBIES: &str = "\
    PID    PPID STAT ELAPSED COMMAND
   4700    4242 Z          5 [vllm] <defunct>
   4701    4242 ZN         5 [lemond] <defunct>
";
        let state = capture_with(&fixed("State Recv-Q\n", ONLY_ZOMBIES));
        assert_eq!(state.processes, Reading::Rows(Vec::new()));
        assert!(!state.has_findings());
        assert_eq!(
            teardown_audit_entry("s", "vllm-x: stopped", &state),
            None,
            "a clean stop that only left an unreaped engine is not worth an entry"
        );
    }

    #[test]
    fn the_state_the_parser_reads_is_the_column_ps_is_asked_for() {
        assert_eq!(
            PS_COLUMNS.split(',').nth(PS_STATE_COLUMN),
            Some("stat"),
            "{PS_COLUMNS}"
        );
        let asked = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = std::rc::Rc::clone(&asked);
        let run = move |program: &str, args: &[&str]| {
            sink.borrow_mut()
                .push(format!("{program} {}", args.join(" ")));
            Ok(String::new())
        };
        let _ = snapshot(&run, &is_watched_port);
        assert!(
            asked.borrow().contains(&format!("ps -eo {PS_COLUMNS}")),
            "{:?}",
            asked.borrow()
        );
    }

    #[test]
    fn a_long_command_line_is_cut_with_an_ellipsis() {
        let long = format!("PID COMMAND\n1 vllm {}", "x".repeat(1000));
        let rows = engine_process_lines(&long);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].chars().count(), MAX_LINE_CHARS + 1);
        assert!(rows[0].ends_with('…'));
    }

    #[test]
    fn a_probe_that_failed_says_why_and_never_says_none() {
        let run = |program: &str, _: &[&str]| match program {
            "ss" => Err("could not run ss: not found".to_owned()),
            _ => Ok(PS.to_owned()),
        };
        let state = snapshot(&run, &is_watched_port);
        assert_eq!(
            state.listeners,
            Reading::Unread("could not run ss: not found".to_owned())
        );
        assert!(!state.processes.rows().is_empty());
        let text = state.render("at failure");
        assert!(
            text.contains("not read: could not run ss: not found"),
            "{text}"
        );
        assert!(
            !text.contains("none"),
            "the ss probe was not read, so it found nothing to report: {text}"
        );
    }

    #[test]
    fn a_probe_that_ran_and_found_nothing_says_none() {
        let state = snapshot(
            &fixed("State Recv-Q\n", "PID COMMAND\n1 /sbin/init\n"),
            &is_watched_port,
        );
        let text = state.render("before launch");
        assert!(text.contains("host state before launch (unix"), "{text}");
        assert_eq!(text.matches("none").count(), 2, "{text}");
        assert!(!text.contains("not read"), "{text}");
        assert!(!state.has_findings());
    }

    #[test]
    fn an_unread_snapshot_reports_both_probes_unread() {
        let state = unread("no tools here");
        let text = state.render("at failure");
        assert_eq!(text.matches("not read: no tools here").count(), 2, "{text}");
        assert!(!text.contains("none"), "{text}");
        assert!(!state.has_findings());
    }

    #[test]
    fn render_lists_every_finding() {
        let state = HostState {
            taken_at_unix_secs: 1,
            listeners: Reading::Rows(vec!["LISTEN 0 1 127.0.0.1:11435 0.0.0.0:*".to_owned()]),
            processes: Reading::Rows(vec!["4242 1 5 vllm serve".to_owned()]),
        };
        let text = state.render("after teardown");
        assert!(text.contains("    LISTEN 0 1 127.0.0.1:11435"), "{text}");
        assert!(text.contains("    4242 1 5 vllm serve"), "{text}");
        assert!(!text.contains("none"), "{text}");
        assert!(state.has_findings());
    }

    /// The probes against the real tools, with the watch narrowed to a port this
    /// test owns, so a developer's own serve on 11435 cannot change the answer.
    /// Skipped, saying so, only where `ss` itself cannot be read.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_listener_is_found_by_the_live_capture() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let state = snapshot(&run_probe, &|candidate| candidate == port);
        if let Reading::Unread(reason) = &state.listeners {
            eprintln!("skipped: `ss` is not usable here: {reason}");
            return;
        }
        assert!(
            state
                .listeners
                .rows()
                .iter()
                .any(|row| row.contains(&format!(":{port}")) && row.starts_with("LISTEN")),
            "the listener this test holds on {port} was not reported: {state:#?}"
        );
        drop(listener);
    }

    #[test]
    fn a_scenario_that_launched_nothing_is_never_audited() {
        for stops in [
            format!("{NO_SERVICE_RECORDS}: /tmp/x/data/services (not found)"),
            format!("{NO_SERVICES_RECORDED} in /tmp/x/data/services"),
        ] {
            assert!(launched_nothing(&stops), "{stops}");
            assert_eq!(
                teardown_audit_entry("s", &stops, &with_process()),
                None,
                "{stops}"
            );
        }
        assert!(!launched_nothing("vllm-x: stopped"));
    }

    #[test]
    fn a_clean_stop_on_a_quiet_host_is_not_recorded() {
        assert_eq!(teardown_audit_entry("s", "vllm-x: stopped", &quiet()), None);
    }

    #[test]
    fn a_leftover_after_a_clean_stop_is_recorded_with_the_scenario_name() {
        let entry = teardown_audit_entry("serve-05 - vLLM", "vllm-x: stopped", &with_process())
            .expect("a leftover engine is worth an entry");
        assert!(entry.starts_with("=== serve-05 - vLLM ===\n"), "{entry}");
        assert!(entry.contains("stops: vllm-x: stopped"), "{entry}");
        assert!(entry.contains("4242 1 5 vllm serve"), "{entry}");
        assert!(entry.contains("after teardown"), "{entry}");
    }

    #[test]
    fn every_outcome_that_leaves_a_service_running_is_recorded_even_on_a_quiet_host() {
        for marker in UNSTOPPED_MARKERS {
            let outcome = format!("vllm-x: {marker} (detail)");
            assert!(
                teardown_audit_entry("s", &outcome, &quiet()).is_some(),
                "{outcome}"
            );
        }
        assert_eq!(
            UNSTOPPED_MARKERS.len(),
            5,
            "a new outcome marker needs a case above"
        );
    }

    #[test]
    fn a_lingering_time_wait_socket_alone_is_not_a_finding_but_is_still_listed_with_one() {
        let time_wait = "TIME-WAIT 0 0 127.0.0.1:11435 127.0.0.1:50000".to_owned();
        let lingering = HostState {
            listeners: Reading::Rows(vec![time_wait.clone()]),
            ..quiet()
        };
        assert!(!lingering.has_findings());
        assert_eq!(
            teardown_audit_entry("s", "vllm-x: stopped", &lingering),
            None,
            "a clean stop that only left TIME-WAIT is not worth an entry"
        );

        let with_engine = HostState {
            processes: with_process().processes,
            ..lingering
        };
        assert!(with_engine.has_findings());
        let entry = teardown_audit_entry("s", "vllm-x: stopped", &with_engine)
            .expect("a leftover engine qualifies the entry");
        assert!(entry.contains(&time_wait), "{entry}");

        let listening = HostState {
            listeners: Reading::Rows(vec!["LISTEN 0 1 127.0.0.1:11435 0.0.0.0:*".to_owned()]),
            ..quiet()
        };
        assert!(listening.has_findings());
    }

    #[test]
    fn entries_are_appended_to_one_log_in_a_directory_that_is_created_on_demand() {
        let results = tempfile::tempdir().expect("tempdir");
        let dir = results.path().join("not").join("yet");
        append_audit_entry(&dir, "=== first ===\n").expect("first entry");
        append_audit_entry(&dir, "=== second ===\n").expect("second entry");
        let text = std::fs::read_to_string(dir.join(AUDIT_LOG_NAME)).expect("log");
        assert_eq!(text, "=== first ===\n=== second ===\n");
    }
}
