// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Optional-command capture for the host probes.
//!
//! Runs a tool that may not be installed under a short timeout and keeps its
//! stdout only on success, trying each spelling of the program that
//! [`crate::probe_exec::tool_path_candidates`] gives (`PATHEXT` and the fixed
//! Windows system locations included). A missing, slow or failing tool reads as
//! `None`, never as an error. A spelling that could not be started or that failed
//! moves on to the next; one that timed out, or whose wait failed, ends the
//! capture, because it names a program that is there and hung.
//! Each run is [`crate::process::run_bounded`].

use crate::command_capture::{CommandCapture, CommandOutcome};
use crate::probe_exec::tool_path_candidates;
use crate::process::run_bounded;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

pub(super) const OPTIONAL_COMMAND_TIMEOUT: Duration = Duration::from_millis(1_500);

pub(super) fn capture_optional_command(program: &str, args: &[&str]) -> Option<String> {
    capture_optional_command_with_timeout(program, args, OPTIONAL_COMMAND_TIMEOUT)
}

pub(super) fn capture_optional_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<String> {
    optional_capture_with(
        &tool_path_candidates(program),
        |path| run_candidate(path, args, timeout),
        &mut debug_command_capture,
    )
}

/// One spelling of the program, run through [`run_bounded`], the executor every
/// host probe shares; [`optional_stdout`] says what the run is worth.
fn run_candidate(program: &Path, args: &[&str], timeout: Duration) -> CommandCapture {
    let mut command = Command::new(program);
    command.args(args);
    run_bounded(command, timeout, "process")
}

/// [`capture_optional_command_with_timeout`] with the spellings, the runner and
/// the place the debug lines go passed in, so a test on any host can say how each
/// run ends and read what was said about it. The sink is handed every line;
/// whether it is printed is its own decision.
///
/// The first spelling that gives an answer is the answer. A spelling that gives
/// none lets the next one be tried, unless the run started a program and then
/// could not be seen through: one that hit its time limit, or whose wait failed
/// (the two outcomes `run_bounded` in `process/bounded.rs` reports only for a
/// child that was spawned, where a spawn error is `NotFound` or `SpawnFailed`),
/// ends the capture with no answer, so a program that hung is not started again
/// under another spelling and its limit is not paid once per spelling. A spelling
/// that could not be started, exited non-zero or wrote output that is not UTF-8
/// does not decide anything about the others.
fn optional_capture_with(
    candidates: &[String],
    mut run: impl FnMut(&Path) -> CommandCapture,
    debug: &mut impl FnMut(String),
) -> Option<String> {
    for candidate in candidates {
        let program = Path::new(candidate);
        let capture = run(program);
        let hung = matches!(
            capture.outcome,
            CommandOutcome::TimedOut | CommandOutcome::WaitFailed
        );
        if let Some(note) = capture.incomplete_output_note() {
            debug(format!(
                "rocm debug: command capture output from {} may be incomplete: {note}",
                program.display()
            ));
        }
        match optional_stdout(capture) {
            Ok(Some(stdout)) => return Some(stdout),
            Ok(None) => {}
            Err((stage, detail)) => debug(format!(
                "rocm debug: command capture {stage} failed for {}: {detail}",
                program.display()
            )),
        }
        if hung {
            return None;
        }
    }
    None
}

/// What an optional capture makes of a finished run: the stdout of a program
/// that exited 0 and wrote valid UTF-8, and nothing for any other run.
///
/// `Ok(None)` is a successful run whose output is not UTF-8, which reads as no
/// answer and is not worth a debug line. `Err` is a run that did not succeed,
/// with the stage and wording for that line. A pipe that failed to read part way
/// does not change the answer: the bytes that arrived are used, as they were
/// before the capture moved onto the shared executor.
fn optional_stdout(capture: CommandCapture) -> Result<Option<String>, (&'static str, String)> {
    match capture.outcome {
        CommandOutcome::Exited(0) => Ok(String::from_utf8(capture.stdout_raw).ok()),
        CommandOutcome::Exited(_) | CommandOutcome::Signaled(_) => Err((
            "exit",
            capture.status.map_or_else(
                || "no status".to_owned(),
                |status| format!("status {status}"),
            ),
        )),
        CommandOutcome::TimedOut => Err(("timeout", "timed out".to_owned())),
        CommandOutcome::WaitFailed => Err(("wait", "failed to wait".to_owned())),
        CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) => Err((
            "spawn",
            capture
                .detail
                .unwrap_or_else(|| "failed to start".to_owned()),
        )),
    }
}

/// Print one debug line, when `ROCM_CLI_DEBUG_COMMAND_CAPTURE` asks for them.
fn debug_command_capture(line: String) {
    if !crate::runtime::env_flag("ROCM_CLI_DEBUG_COMMAND_CAPTURE") {
        return;
    }
    eprintln!("{line}");
}

/// The subprocess-runners pair of `docs/host-probing.md`: the three runners the
/// host probes use, which are the summary stack's
/// `capture_optional_command_with_timeout` (this file), the examination stack's
/// `run` ([`crate::probe_exec`]), and `run_with_timeout`
/// ([`crate::process`]), with the first two now thin adapters over the
/// executor `run_with_timeout` shares.
///
/// Every case runs one stand-in program through all three and pins what each
/// returns. The cases that stayed as the characterisation left them are the
/// adapters keeping their old answers; the ones that moved are the differences
/// the note lists, each named for the answer it now gives. Programs are planted
/// with [`crate::fake_executable::write_fake_executable`] and started by
/// absolute path, so no `PATH` is involved. Each case that leaves a descendant
/// holding a pipe gives it a short, fixed life, so a runner that waits for it is
/// slow and cannot hang the suite.
#[cfg(test)]
#[cfg(unix)]
mod subprocess_runners_pair {
    use super::{capture_optional_command_with_timeout, optional_capture_with, run_candidate};
    use crate::command_capture::CommandOutcome;
    use crate::fake_executable::write_fake_executable;
    use crate::probe_exec::{run, run_utf16le};
    use crate::process::run_with_timeout;
    use std::os::unix::process::ExitStatusExt as _;
    use std::process::{Command, Output};
    use std::time::{Duration, Instant};

    /// How long a descendant that keeps a pipe open lives. An unbounded reader
    /// join waits this long; a bounded one does not.
    const DESCENDANT_LIFE: &str = "2";

    /// Under this a call did not wait for a [`DESCENDANT_LIFE`] descendant, and
    /// over it a call did, with the margin on both sides for a loaded host.
    const WAITED: Duration = Duration::from_millis(1_500);

    struct Fixture {
        _dir: tempfile::TempDir,
        program: String,
    }

    /// Plant `body` as a shell script and return where it is.
    fn fixture(body: &str) -> Fixture {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("fake-tool");
        write_fake_executable(&path, format!("#!/bin/sh\n{body}\n")).expect("plant the fake");
        let program = path.to_str().expect("a UTF-8 temp path").to_owned();
        Fixture { _dir: dir, program }
    }

    fn timed<T>(call: impl FnOnce() -> T) -> (T, Duration) {
        let started = Instant::now();
        let value = call();
        (value, started.elapsed())
    }

    fn bounded(program: &str, timeout: Duration) -> anyhow::Result<Output> {
        run_with_timeout(Command::new(program), timeout, "process")
    }

    const LONG: Duration = Duration::from_secs(20);

    /// How a `run` ended, in terms that do not depend on how `run` reports it:
    /// the cases below assert on this, so they stay the same when only
    /// [`observe`] changes.
    #[derive(Debug, PartialEq)]
    enum Ended {
        Exited(i32),
        Signaled,
        TimedOut,
        NotStarted,
    }

    fn ended_of(outcome: CommandOutcome) -> Ended {
        match outcome {
            CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) => Ended::NotStarted,
            CommandOutcome::TimedOut | CommandOutcome::WaitFailed => Ended::TimedOut,
            CommandOutcome::Signaled(_) => Ended::Signaled,
            CommandOutcome::Exited(code) => Ended::Exited(code),
        }
    }

    /// What `run` gave for one program: how it ended and both streams as text.
    fn observe(program: &str, args: &[&str], timeout: Duration) -> (Ended, String, String) {
        let capture = run(program, args, timeout);
        (ended_of(capture.outcome), capture.stdout, capture.stderr)
    }

    /// What `run_utf16le` gave: how it ended and its decoded stdout.
    fn observe_utf16le(program: &str, args: &[&str], timeout: Duration) -> (Ended, String) {
        let (outcome, stdout) = run_utf16le(program, args, timeout);
        (ended_of(outcome), stdout)
    }

    /// [`optional_capture_with`] over the one spelling `program`, run for real.
    fn one_candidate_with_debug(
        program: &str,
        timeout: Duration,
        debug: &mut impl FnMut(String),
    ) -> Option<String> {
        optional_capture_with(
            &[program.to_owned()],
            |path| run_candidate(path, &[], timeout),
            debug,
        )
    }

    #[test]
    fn a_program_that_succeeds_is_read_alike_by_all_three() {
        let tool = fixture("printf 'out\\n'; printf 'err\\n' >&2; exit 0");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (Ended::Exited(0), "out\n".to_owned(), "err\n".to_owned())
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            Some("out\n".to_owned()),
            "the optional capture keeps stdout and discards stderr"
        );
        let output = bounded(&tool.program, LONG).expect("a success is not an error");
        assert!(output.status.success());
        assert_eq!(output.stdout, b"out\n");
        assert_eq!(output.stderr, b"err\n");
    }

    #[test]
    fn a_non_zero_exit_keeps_its_output_for_run_but_reads_as_nothing_to_the_optional_capture() {
        let tool = fixture("printf 'partial\\n'; printf 'bad\\n' >&2; exit 3");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (Ended::Exited(3), "partial\n".to_owned(), "bad\n".to_owned())
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            None,
            "the optional capture keeps stdout only on success"
        );
        let output = bounded(&tool.program, LONG).expect("a non-zero exit is not an error");
        assert_eq!(output.status.code(), Some(3));
        assert_eq!(output.stdout, b"partial\n");
        assert_eq!(output.stderr, b"bad\n");
    }

    #[test]
    fn a_program_that_cannot_be_started_is_127_empty_none_or_an_error() {
        let missing = "/nonexistent-dir-for-the-runner-pair/tool";

        assert_eq!(
            observe(missing, &[], LONG),
            (Ended::NotStarted, String::new(), String::new())
        );
        assert_eq!(
            capture_optional_command_with_timeout(missing, &[], LONG),
            None
        );
        let error = bounded(missing, LONG).expect_err("a spawn failure is an error here");
        assert!(
            format!("{error:#}").contains("failed to spawn process"),
            "{error:#}"
        );
    }

    #[test]
    fn a_timeout_keeps_partial_output_for_run_and_quotes_it_for_the_bounded_executor() {
        // `exec` so killing the shell at the deadline leaves no descendant on the
        // pipe: this case is about what a timeout returns, not about the join.
        let tool = fixture("printf 'before\\n'; exec sleep 30");
        // Room for a loaded host to start the shell and run its `printf` before
        // the deadline, since the assertion is on what was printed by then.
        let timeout = Duration::from_secs(3);

        assert_eq!(
            observe(&tool.program, &[], timeout),
            (Ended::TimedOut, "before\n".to_owned(), String::new())
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], timeout),
            None
        );
        let error = bounded(&tool.program, timeout).expect_err("a timeout is an error here");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("exceeded 3s timeout"), "{rendered}");
        assert!(rendered.contains("before"), "{rendered}");
    }

    /// The difference the note asks to be pinned first: the child prints `early`
    /// and exits 0, and a descendant prints `late` half a second later, past the
    /// 200 ms the executor gives the readers once the child has gone. All three
    /// now return `early` alone; `run` and the optional capture used to join
    /// their readers and return both lines.
    #[test]
    fn output_written_more_than_the_drain_grace_after_the_child_exits_is_lost_to_all_three() {
        let tool = fixture("printf 'early\\n'; (sleep 0.5; printf 'late\\n') &");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (Ended::Exited(0), "early\n".to_owned(), String::new())
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            Some("early\n".to_owned())
        );
        let output = bounded(&tool.program, LONG).expect("the child exited 0");
        assert_eq!(output.stdout, b"early\n");
    }

    /// The other side of the grace: a descendant that writes 0.1 s after the
    /// child exits is inside the 200 ms the readers are given, so every runner
    /// still returns both lines. This is what keeps a probe whose tool leaves a
    /// short-lived helper behind from losing its tail.
    #[test]
    fn output_written_within_the_drain_grace_after_the_child_exits_is_kept_by_all_three() {
        let tool = fixture("printf 'early\\n'; (sleep 0.1; printf 'late\\n') &");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (Ended::Exited(0), "early\nlate\n".to_owned(), String::new())
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            Some("early\nlate\n".to_owned())
        );
        let output = bounded(&tool.program, LONG).expect("the child exited 0");
        assert_eq!(output.stdout, b"early\nlate\n");
    }

    /// A descendant holds both pipes for [`DESCENDANT_LIFE`] seconds after the
    /// child exits 0. `run` and the optional capture used to join their readers
    /// with no limit, so each call lasted as long as the descendant; now none of
    /// the three waits for it, and each still returns what the child wrote.
    #[test]
    fn a_descendant_holding_the_pipe_no_longer_extends_run_or_the_optional_capture() {
        let tool = fixture(&format!("printf 'ready\\n'; sleep {DESCENDANT_LIFE} &"));

        let (answer, elapsed) = timed(|| observe(&tool.program, &[], LONG));
        assert_eq!(
            answer,
            (Ended::Exited(0), "ready\n".to_owned(), String::new())
        );
        assert!(elapsed < WAITED, "run returned after {elapsed:?}");

        let (answer, elapsed) =
            timed(|| capture_optional_command_with_timeout(&tool.program, &[], LONG));
        assert_eq!(answer, Some("ready\n".to_owned()));
        assert!(
            elapsed < WAITED,
            "the optional capture returned after {elapsed:?}"
        );

        let (answer, elapsed) = timed(|| bounded(&tool.program, LONG));
        assert_eq!(answer.expect("the child exited 0").stdout, b"ready\n");
        assert!(elapsed < WAITED, "the executor returned after {elapsed:?}");
    }

    /// The same descendant behind a child that is killed at its deadline: the
    /// timeout used to bound nothing for the two older runners (issue 623), and
    /// now bounds all three. `run` keeps the partial output and its `124`.
    #[test]
    fn a_descendant_holding_the_pipe_no_longer_outlasts_the_timeout_of_run_or_the_optional_capture()
    {
        let tool = fixture(&format!(
            "printf 'start\\n'; sleep {DESCENDANT_LIFE} & wait"
        ));
        let timeout = Duration::from_millis(500);

        let (answer, elapsed) = timed(|| observe(&tool.program, &[], timeout));
        // The rc and the time are the point here; what was printed before the
        // deadline is `a_timeout_keeps_partial_output_for_run_...`'s, with room
        // for a loaded host that this short deadline does not leave.
        assert_eq!(answer.0, Ended::TimedOut);
        assert!(elapsed < WAITED, "run returned after {elapsed:?}");

        let (answer, elapsed) =
            timed(|| capture_optional_command_with_timeout(&tool.program, &[], timeout));
        assert_eq!(answer, None);
        assert!(
            elapsed < WAITED,
            "the optional capture returned after {elapsed:?}"
        );

        let (answer, elapsed) = timed(|| bounded(&tool.program, timeout));
        assert!(answer.is_err(), "a timeout is an error here");
        assert!(elapsed < WAITED, "the executor returned after {elapsed:?}");
    }

    /// What the optional capture says on its debug channel for the same two
    /// runs: a descendant that writes after the grace gives a short answer and a
    /// line saying so, and a run that finished cleanly gives no line. The answer
    /// and the line are read from one call, so the line cannot be claiming a
    /// shortfall the answer does not have.
    #[test]
    fn a_short_answer_from_the_optional_capture_comes_with_a_debug_line_and_a_whole_one_does_not() {
        let late = fixture("printf 'early\\n'; (sleep 0.5; printf 'late\\n') &");
        let mut lines = Vec::new();
        let answer = one_candidate_with_debug(&late.program, LONG, &mut |line| {
            lines.push(line);
        });
        assert_eq!(answer, Some("early\n".to_owned()));
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].starts_with("rocm debug: command capture output from ")
                && lines[0].contains(&late.program)
                && lines[0].contains("may be incomplete: output was still arriving"),
            "{}",
            lines[0]
        );

        let whole = fixture("printf 'early\\n'; (sleep 0.1; printf 'late\\n') &");
        let mut lines = Vec::new();
        let answer = one_candidate_with_debug(&whole.program, LONG, &mut |line| {
            lines.push(line);
        });
        assert_eq!(answer, Some("early\nlate\n".to_owned()));
        assert!(lines.is_empty(), "{lines:?}");
    }

    /// A run that failed is described by the failure line alone, not also as an
    /// incomplete answer: the second line would add nothing to the first.
    #[test]
    fn a_failed_run_gets_its_failure_line_and_no_incomplete_line() {
        let tool = fixture("printf 'partial\\n'; (sleep 0.5; printf 'late\\n') & exit 3");
        let mut lines = Vec::new();
        let answer = one_candidate_with_debug(&tool.program, LONG, &mut |line| {
            lines.push(line);
        });
        assert_eq!(answer, None);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].starts_with("rocm debug: command capture exit failed for "),
            "{}",
            lines[0]
        );
    }

    /// A descendant that holds only stderr. The optional capture used to send
    /// stderr to the null device, so such a descendant held nothing of its and
    /// the call returned at once; it now pipes stderr like the others and gives
    /// the descendant the drain grace. The answer is unchanged. The extra cost,
    /// up to the 200 ms grace, is too small for a timing assertion to tell from
    /// none, so the assertion is only that the call does not wait out the
    /// descendant's life. `run` pipes stderr as it always did, and used to wait
    /// the descendant out and return its late line.
    #[test]
    fn a_descendant_holding_only_stderr_costs_the_optional_capture_at_most_the_drain_grace() {
        let tool = fixture(&format!(
            "printf 'x\\n'; (exec >/dev/null; sleep {DESCENDANT_LIFE}; printf 'y\\n' >&2) &"
        ));

        let (answer, elapsed) =
            timed(|| capture_optional_command_with_timeout(&tool.program, &[], LONG));
        assert_eq!(answer, Some("x\n".to_owned()));
        assert!(elapsed < WAITED, "returned after {elapsed:?}");

        let (answer, elapsed) = timed(|| observe(&tool.program, &[], LONG));
        assert_eq!(answer, (Ended::Exited(0), "x\n".to_owned(), String::new()));
        assert!(elapsed < WAITED, "run returned after {elapsed:?}");
    }

    #[test]
    fn output_that_is_not_utf8_is_lossy_for_run_none_for_the_optional_capture_and_raw_for_the_executor()
     {
        let tool = fixture("printf 'ok\\377done\\n'");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (
                Ended::Exited(0),
                "ok\u{FFFD}done\n".to_owned(),
                String::new()
            )
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            None,
            "strict UTF-8: a stray byte reads as no answer"
        );
        let output = bounded(&tool.program, LONG).expect("the child exited 0");
        assert_eq!(output.stdout, b"ok\xffdone\n");
    }

    #[test]
    fn utf16le_output_is_decoded_by_declaration_from_the_raw_bytes() {
        // `h` `i` as UTF-16LE, preceded by the byte order mark.
        let tool = fixture("printf '\\377\\376h\\000i\\000'");

        assert_eq!(
            observe_utf16le(&tool.program, &[], LONG),
            (Ended::Exited(0), "hi".to_owned())
        );
    }

    #[test]
    fn utf16le_reports_how_the_run_ended_as_run_does() {
        let failing = fixture("printf '\\377\\376h\\000i\\000'; exit 3");
        assert_eq!(
            observe_utf16le(&failing.program, &[], LONG),
            (Ended::Exited(3), "hi".to_owned()),
            "the output of a run that failed is still decoded"
        );
        assert_eq!(
            observe_utf16le("/nonexistent-dir-for-the-runner-pair/tool", &[], LONG),
            (Ended::NotStarted, String::new())
        );
    }

    #[test]
    fn a_program_killed_by_a_signal_has_no_exit_code() {
        let tool = fixture("printf 'partial\\n'; kill -9 $$");

        assert_eq!(
            observe(&tool.program, &[], LONG),
            (Ended::Signaled, "partial\n".to_owned(), String::new()),
            "a status with no code is a signal"
        );
        assert_eq!(
            capture_optional_command_with_timeout(&tool.program, &[], LONG),
            None
        );
        let output = bounded(&tool.program, LONG).expect("a signal death is not an error");
        assert_eq!(output.status.code(), None);
        assert_eq!(output.status.signal(), Some(9));
        assert_eq!(output.stdout, b"partial\n");
    }
}

/// A finished run built by hand, for the test modules below that script how a
/// run ends without starting a process. Its stderr is a fixed marker: neither
/// [`optional_stdout`] nor [`optional_capture_with`] reads it.
#[cfg(test)]
fn scripted_capture(
    outcome: CommandOutcome,
    stdout: &[u8],
    detail: Option<&str>,
) -> CommandCapture {
    CommandCapture::from_run(
        vec!["tool".to_owned()],
        outcome,
        None,
        stdout.to_vec(),
        b"ignored".to_vec(),
        detail.map(str::to_owned),
    )
}

/// What the optional capture makes of each way a run can end. Runs on every
/// host, over captures built by hand, so the Windows job checks the translation
/// the real-process cases above cannot drive there.
#[cfg(test)]
mod optional_stdout_tests {
    use super::{CommandOutcome, optional_stdout, scripted_capture as capture};

    #[test]
    fn a_program_that_exited_0_gives_its_stdout_and_nothing_else() {
        assert_eq!(
            optional_stdout(capture(CommandOutcome::Exited(0), b"out\n", None)),
            Ok(Some("out\n".to_owned()))
        );
    }

    #[test]
    fn a_program_that_exited_0_with_output_that_is_not_utf8_gives_no_answer_and_no_debug_line() {
        assert_eq!(
            optional_stdout(capture(CommandOutcome::Exited(0), b"ok\xffdone", None)),
            Ok(None)
        );
    }

    #[test]
    fn a_pipe_that_failed_to_read_does_not_change_the_answer() {
        // Kept as it was: the bytes that arrived are used, and the error is not
        // an answer of its own.
        assert_eq!(
            optional_stdout(capture(
                CommandOutcome::Exited(0),
                b"partial",
                Some("failed to read the output: broken pipe")
            )),
            Ok(Some("partial".to_owned()))
        );
    }

    #[test]
    fn every_other_way_a_run_ends_is_no_answer_with_its_stage_named() {
        let cases = [
            (CommandOutcome::Exited(3), "exit"),
            (CommandOutcome::Signaled(Some(9)), "exit"),
            (CommandOutcome::TimedOut, "timeout"),
            (CommandOutcome::WaitFailed, "wait"),
            (CommandOutcome::NotFound, "spawn"),
            (
                CommandOutcome::SpawnFailed(std::io::ErrorKind::PermissionDenied),
                "spawn",
            ),
        ];
        for (outcome, stage) in cases {
            // Stdout the child wrote before ending badly is not an answer.
            let result = optional_stdout(capture(outcome, b"partial", Some("the os said no")));
            assert_eq!(
                result.map_err(|(stage, _)| stage),
                Err(stage),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_spawn_failure_reports_the_error_the_os_gave() {
        let (stage, detail) = optional_stdout(capture(
            CommandOutcome::NotFound,
            b"",
            Some("No such file or directory (os error 2)"),
        ))
        .expect_err("a program that cannot be started is no answer");

        assert_eq!(stage, "spawn");
        assert_eq!(detail, "No such file or directory (os error 2)");
    }
}

/// How the optional capture walks the spellings of a program, with a scripted
/// runner in place of real processes. Runs on every host, so the Windows job
/// checks the loop that only a Windows host runs with more than one spelling.
#[cfg(test)]
mod candidate_loop_tests {
    use super::{CommandCapture, CommandOutcome, optional_capture_with, scripted_capture};
    use std::io::ErrorKind;

    fn ended(outcome: CommandOutcome, stdout: &[u8]) -> CommandCapture {
        scripted_capture(outcome, stdout, None)
    }

    /// What one scripted capture returned: the answer, the spellings the runner
    /// was asked to start in order, and the debug lines.
    struct Walk {
        answer: Option<String>,
        started: Vec<String>,
        lines: Vec<String>,
    }

    /// Walk `spellings`, where the runner gives the nth spelling the nth ending.
    fn walk(spellings: &[&str], endings: Vec<CommandCapture>) -> Walk {
        let candidates: Vec<String> = spellings.iter().map(|&s| s.to_owned()).collect();
        let mut endings = endings.into_iter();
        let mut started = Vec::new();
        let mut lines = Vec::new();
        let answer = optional_capture_with(
            &candidates,
            |path| {
                started.push(path.display().to_string());
                endings
                    .next()
                    .expect("the runner was asked for a spelling the script has no ending for")
            },
            &mut |line| lines.push(line),
        );
        Walk {
            answer,
            started,
            lines,
        }
    }

    fn ok() -> CommandCapture {
        ended(CommandOutcome::Exited(0), b"ok")
    }

    #[test]
    fn a_spelling_that_timed_out_ends_the_capture() {
        let walked = walk(
            &["first", "second"],
            vec![ended(CommandOutcome::TimedOut, b""), ok()],
        );

        assert_eq!(walked.answer, None);
        assert_eq!(
            walked.started,
            ["first"],
            "a program that hung is not started again under another spelling"
        );
    }

    #[test]
    fn a_spelling_whose_wait_failed_ends_the_capture() {
        let walked = walk(
            &["first", "second"],
            vec![ended(CommandOutcome::WaitFailed, b""), ok()],
        );

        assert_eq!(walked.answer, None);
        assert_eq!(walked.started, ["first"]);
    }

    #[test]
    fn a_spelling_that_timed_out_still_says_so_on_the_debug_channel() {
        let walked = walk(
            &["first", "second"],
            vec![ended(CommandOutcome::TimedOut, b""), ok()],
        );

        assert_eq!(
            walked.lines,
            ["rocm debug: command capture timeout failed for first: timed out"]
        );
    }

    #[test]
    fn the_only_spelling_timing_out_is_no_answer() {
        let walked = walk(&["only"], vec![ended(CommandOutcome::TimedOut, b"")]);

        assert_eq!(walked.answer, None);
        assert_eq!(walked.started, ["only"]);
    }

    /// The other side of the rule: a spelling that gave no answer without hanging
    /// says nothing about the next one, which is how a tool found only under a
    /// second spelling is still found.
    #[test]
    fn a_spelling_that_failed_without_hanging_lets_the_next_one_be_tried() {
        let cases = [
            ("not found", ended(CommandOutcome::NotFound, b"")),
            (
                "spawn failed",
                ended(
                    CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
                    b"",
                ),
            ),
            (
                "non-zero exit",
                ended(CommandOutcome::Exited(3), b"partial"),
            ),
            (
                "killed by a signal",
                ended(CommandOutcome::Signaled(Some(9)), b"partial"),
            ),
            (
                "output that is not UTF-8",
                ended(CommandOutcome::Exited(0), b"ok\xffdone"),
            ),
        ];
        for (name, first) in cases {
            let walked = walk(&["first", "second"], vec![first, ok()]);

            assert_eq!(walked.answer, Some("ok".to_owned()), "{name}");
            assert_eq!(walked.started, ["first", "second"], "{name}");
        }
    }

    #[test]
    fn the_first_spelling_that_answers_is_the_answer() {
        let walked = walk(
            &["first", "second"],
            vec![ok(), ended(CommandOutcome::Exited(0), b"other")],
        );

        assert_eq!(walked.answer, Some("ok".to_owned()));
        assert_eq!(walked.started, ["first"]);
    }

    #[test]
    fn no_spellings_is_no_answer() {
        let walked = walk(&[], Vec::new());

        assert_eq!(walked.answer, None);
        assert!(walked.started.is_empty());
    }
}
