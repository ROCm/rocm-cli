// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The result of running a command.
//!
//! [`CommandCapture`] is the one carrier of a command's result: the raw bytes
//! of both streams, a typed [`CommandOutcome`] and the status, for the host
//! probes the bounded executor ([`crate::process`]) runs as well as for the
//! `rocm` captures [`crate::rocm_capture`] runs, and [`command_capture_text`] is
//! the one text formatter. Both apps run `rocm` as a child — `rocmd`'s sandbox
//! and MCP clusters, and `rocm`'s chat tool bridge when it replays an approved
//! mutating command — so both use these.
//!
//! This is the bottom of the subprocess modules: it imports neither
//! [`crate::process`] nor [`crate::probe_exec`], which import it. Running a
//! child, bounded or not, is theirs; `xtask`'s `module_import_contract.rs` fails
//! the build if an import of either is added here.

use std::io::ErrorKind;
use std::process::{ExitStatus, Output};

/// How a command ended, as far as the bounded executor
/// ([`crate::process::run_with_timeout`]'s core) can tell.
///
/// The variants are the ways a run can end that a caller handles differently:
/// a probe treats "not installed" quietly, "timed out" as a finding, and "exited
/// with a code" by reading the code. Telling a child killed by a signal from one
/// that exited with `1` is what the old integer `exit_status` could not do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandOutcome {
    /// The program does not exist ([`ErrorKind::NotFound`] from the spawn).
    NotFound,
    /// The program could not be started for another reason, for example
    /// [`ErrorKind::PermissionDenied`].
    SpawnFailed(ErrorKind),
    /// The deadline passed and the child was killed.
    TimedOut,
    /// The executor could not poll or reap the child, killed it and gave up.
    WaitFailed,
    /// The child exited with this code.
    Exited(i32),
    /// The child ended without an exit code: killed by a signal. The number is
    /// the signal where the platform reports one (Unix), else `None`.
    Signaled(Option<i32>),
}

impl CommandOutcome {
    /// The outcome of a spawn that failed with `kind`.
    #[must_use]
    pub fn from_spawn_error(kind: ErrorKind) -> Self {
        if kind == ErrorKind::NotFound {
            Self::NotFound
        } else {
            Self::SpawnFailed(kind)
        }
    }

    /// The outcome of a child that was waited for and not timed out: an exit
    /// code when there is one, else a signal. Takes the two parts rather than an
    /// [`ExitStatus`] so every host can check it with the values a Windows or a
    /// Unix status would give.
    #[must_use]
    pub const fn from_exit(code: Option<i32>, signal: Option<i32>) -> Self {
        match code {
            Some(code) => Self::Exited(code),
            None => Self::Signaled(signal),
        }
    }

    /// The exit code when the child exited with one.
    #[must_use]
    pub const fn exit_code(self) -> Option<i32> {
        match self {
            Self::Exited(code) => Some(code),
            _ => None,
        }
    }

    /// Whether the child exited with code `0`: the one ending a caller that only
    /// asks "did it work" counts as working. A timeout, a failure to wait, a
    /// program that could not be started and a signal are not, and neither is any
    /// other exit code.
    #[must_use]
    pub const fn succeeded(self) -> bool {
        matches!(self, Self::Exited(0))
    }

    /// Whether the run ended at the executor's deadline: a timeout, or a failure
    /// to wait, which counts because the executor kills the child when it cannot
    /// wait for it (`Settled::WaitFailed` in `process/bounded.rs`) and the output
    /// is whatever had arrived. An exit code of `124` is not folded in: a program
    /// that prints something and exits `124` on its own did not run into this
    /// deadline, and the one reader that does read it as a timeout
    /// (`empty_probe_note` in `examine/framework.rs`) keeps that for an answer
    /// with no output at all, for compatibility.
    #[must_use]
    pub const fn ran_out_of_time(self) -> bool {
        matches!(self, Self::TimedOut | Self::WaitFailed)
    }

    /// Whether the run ended without saying anything about what it was asked: it
    /// ran out of time ([`Self::ran_out_of_time`]) or a signal killed it. A program
    /// that exited with a code, whatever the code, answered, and one that could not
    /// be started is "not installed" to every reader that treats a missing program
    /// quietly, so neither is here.
    #[must_use]
    pub const fn ended_without_an_answer(self) -> bool {
        matches!(self, Self::TimedOut | Self::WaitFailed | Self::Signaled(_))
    }
}

/// The outcome of a child that was waited for to the end of its life.
pub(crate) fn outcome_of_status(status: ExitStatus) -> CommandOutcome {
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(not(unix))]
    let signal = None;
    CommandOutcome::from_exit(status.code(), signal)
}

/// What a command printed, and how it ended.
///
/// Filled in by [`crate::run_rocm_capture_with_env`] from a real child, and by the
/// bounded executor for the host probes. The chat tool bridge also builds one by
/// hand ([`Self::from_text`]) for read-only commands it answers in-process, with
/// no child at all (the daemon's tests build them the same way), so the shape is
/// "a command's result", not proof that anything was spawned.
///
/// The text fields are the lossy form of the raw ones, kept because most callers
/// read text; a caller that must decode the bytes itself (UTF-16LE from
/// `wsl.exe`, or a strict UTF-8 check) reads `stdout_raw` and `stderr_raw`.
#[derive(Debug)]
pub struct CommandCapture {
    /// The program followed by its arguments.
    pub argv: Vec<String>,
    /// The exit code; `1` when there was none (a signal, a timeout, a program
    /// that could not be started). Read [`Self::outcome`] to tell those apart.
    pub exit_status: i32,
    /// Standard output, lossily decoded from [`Self::stdout_raw`].
    pub stdout: String,
    /// Standard error, lossily decoded from [`Self::stderr_raw`].
    pub stderr: String,
    /// Standard output as the child wrote it. On a timeout, whatever arrived
    /// before the deadline and the drain grace.
    pub stdout_raw: Vec<u8>,
    /// Standard error as the child wrote it.
    pub stderr_raw: Vec<u8>,
    /// How the command ended.
    pub outcome: CommandOutcome,
    /// The status the operating system reported for a child that was reaped, for
    /// a caller that prints it. `None` for a program that was never started or a
    /// capture built by hand.
    pub status: Option<ExitStatus>,
    /// What the executor saw go wrong, in words: the spawn or wait error, or the
    /// read error that cut a pipe short (the outcome is then still what the
    /// child did, and the bytes are what arrived before the error).
    pub detail: Option<String>,
}

impl CommandCapture {
    /// A capture of a command that was answered without a child.
    #[must_use]
    pub fn from_text(argv: Vec<String>, exit_status: i32, stdout: String, stderr: String) -> Self {
        Self {
            argv,
            exit_status,
            stdout_raw: stdout.clone().into_bytes(),
            stderr_raw: stderr.clone().into_bytes(),
            stdout,
            stderr,
            outcome: CommandOutcome::Exited(exit_status),
            status: None,
            detail: None,
        }
    }

    /// A capture of a finished child's [`Output`].
    pub(crate) fn from_output(argv: Vec<String>, output: Output) -> Self {
        let outcome = outcome_of_status(output.status);
        Self::from_run(
            argv,
            outcome,
            Some(output.status),
            output.stdout,
            output.stderr,
            None,
        )
    }

    /// The capture the bounded executor builds from what a run left behind.
    #[must_use]
    pub(crate) fn from_run(
        argv: Vec<String>,
        outcome: CommandOutcome,
        status: Option<ExitStatus>,
        stdout_raw: Vec<u8>,
        stderr_raw: Vec<u8>,
        detail: Option<String>,
    ) -> Self {
        Self {
            argv,
            exit_status: outcome.exit_code().unwrap_or(1),
            stdout: String::from_utf8_lossy(&stdout_raw).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_raw).into_owned(),
            stdout_raw,
            stderr_raw,
            outcome,
            status,
            detail,
        }
    }

    /// Whether the command exited with code `0` ([`CommandOutcome::succeeded`]).
    #[must_use]
    pub const fn succeeded(&self) -> bool {
        self.outcome.succeeded()
    }

    /// Why the stdout of a run that exited `0` may be shorter than the program
    /// wrote: a descendant still writing when the executor stopped waiting for
    /// it, or a pipe that failed to read. The bytes that arrived are in
    /// [`Self::stdout_raw`] either way, so this is the only place the shortfall
    /// shows.
    ///
    /// `None` for a capture that is whole, and for any run that did not exit `0`:
    /// those have a failure of their own to report, and the note would add
    /// nothing to it. The words are [`Self::detail`]'s, the executor's.
    #[must_use]
    pub(crate) fn incomplete_output_note(&self) -> Option<&str> {
        match self.outcome {
            CommandOutcome::Exited(0) => self.detail.as_deref(),
            _ => None,
        }
    }
}

/// Render a capture as the text shown to a tool caller: stdout alone when
/// stderr is blank, stderr alone (labelled) when stdout is blank, and both
/// labelled otherwise. Each stream is trimmed.
pub fn command_capture_text(output: &CommandCapture) -> String {
    if output.stderr.trim().is_empty() {
        output.stdout.trim().to_owned()
    } else if output.stdout.trim().is_empty() {
        format!("stderr:\n{}", output.stderr.trim())
    } else {
        format!(
            "stdout:\n{}\n\nstderr:\n{}",
            output.stdout.trim(),
            output.stderr.trim()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_capture_text_prefers_stdout_only_when_stderr_is_blank() {
        let output = CommandCapture::from_text(
            vec!["rocm".to_owned()],
            0,
            "  all good  \n".to_owned(),
            "  \n".to_owned(),
        );
        assert_eq!(command_capture_text(&output), "all good");
    }

    #[test]
    fn command_capture_text_falls_back_to_stderr_when_stdout_is_blank() {
        let output = CommandCapture::from_text(
            vec!["rocm".to_owned()],
            1,
            "   ".to_owned(),
            "boom".to_owned(),
        );
        assert_eq!(command_capture_text(&output), "stderr:\nboom");
    }

    #[test]
    fn command_capture_text_joins_both_streams_when_present() {
        let output = CommandCapture::from_text(
            vec!["rocm".to_owned()],
            1,
            "out".to_owned(),
            "err".to_owned(),
        );
        assert_eq!(
            command_capture_text(&output),
            "stdout:\nout\n\nstderr:\nerr"
        );
    }

    #[test]
    fn an_exit_code_outranks_a_signal_and_no_code_is_a_signal() {
        assert_eq!(
            CommandOutcome::from_exit(Some(3), Some(9)),
            CommandOutcome::Exited(3)
        );
        assert_eq!(
            CommandOutcome::from_exit(Some(0), None),
            CommandOutcome::Exited(0)
        );
        assert_eq!(
            CommandOutcome::from_exit(None, Some(9)),
            CommandOutcome::Signaled(Some(9))
        );
        assert_eq!(
            CommandOutcome::from_exit(None, None),
            CommandOutcome::Signaled(None),
            "a status with neither (no signal number on Windows) is still not an exit"
        );
        assert_eq!(CommandOutcome::Exited(3).exit_code(), Some(3));
        for outcome in [
            CommandOutcome::NotFound,
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            assert_eq!(outcome.exit_code(), None, "{outcome:?}");
        }
    }

    #[test]
    fn only_a_missing_program_is_not_found() {
        assert_eq!(
            CommandOutcome::from_spawn_error(ErrorKind::NotFound),
            CommandOutcome::NotFound
        );
        assert_eq!(
            CommandOutcome::from_spawn_error(ErrorKind::PermissionDenied),
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied)
        );
    }

    #[test]
    fn only_a_timeout_or_a_failed_wait_ran_out_of_time() {
        assert!(CommandOutcome::TimedOut.ran_out_of_time());
        assert!(CommandOutcome::WaitFailed.ran_out_of_time());
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(124),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::Signaled(None),
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            assert!(!outcome.ran_out_of_time(), "{outcome:?}");
        }
    }

    #[test]
    fn only_a_run_that_ran_out_of_time_or_was_killed_ended_without_an_answer() {
        for outcome in [
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::Signaled(None),
        ] {
            assert!(outcome.ended_without_an_answer(), "{outcome:?}");
        }
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(1),
            CommandOutcome::Exited(124),
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            assert!(!outcome.ended_without_an_answer(), "{outcome:?}");
        }
    }

    #[test]
    fn only_an_exit_with_code_0_succeeded() {
        assert!(CommandOutcome::Exited(0).succeeded());
        for outcome in [
            CommandOutcome::Exited(1),
            CommandOutcome::Exited(124),
            CommandOutcome::Exited(127),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::Signaled(None),
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            assert!(!outcome.succeeded(), "{outcome:?}");
        }
        // The capture asks its outcome, not the legacy `exit_status`, which reads
        // `1` for a run with no code and `0` for a hand-built success alike.
        assert!(CommandCapture::from_text(Vec::new(), 0, String::new(), String::new()).succeeded());
        assert!(
            !CommandCapture::from_run(
                Vec::new(),
                CommandOutcome::TimedOut,
                None,
                Vec::new(),
                Vec::new(),
                None
            )
            .succeeded()
        );
    }

    #[test]
    fn only_a_run_that_exited_0_with_something_cutting_its_output_short_is_called_incomplete() {
        let capture = |outcome, detail: Option<&str>| {
            CommandCapture::from_run(
                vec!["tool".to_owned()],
                outcome,
                None,
                b"x".to_vec(),
                Vec::new(),
                detail.map(str::to_owned),
            )
        };
        let note = "output was still arriving when the drain grace ended";
        assert_eq!(
            capture(CommandOutcome::Exited(0), Some(note)).incomplete_output_note(),
            Some(note)
        );
        assert_eq!(
            capture(CommandOutcome::Exited(0), None).incomplete_output_note(),
            None,
            "a whole capture has nothing to report"
        );
        // Every other ending already has a failure of its own to report.
        for outcome in [
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::NotFound,
        ] {
            assert_eq!(
                capture(outcome, Some(note)).incomplete_output_note(),
                None,
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_status_is_an_exit_code_or_a_signal() {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt as _;
            // The raw wait status: the exit code in the second byte, or the
            // signal number in the low bits.
            assert_eq!(
                outcome_of_status(ExitStatus::from_raw(3 << 8)),
                CommandOutcome::Exited(3)
            );
            assert_eq!(
                outcome_of_status(ExitStatus::from_raw(9)),
                CommandOutcome::Signaled(Some(9))
            );
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt as _;
            assert_eq!(
                outcome_of_status(ExitStatus::from_raw(3)),
                CommandOutcome::Exited(3)
            );
        }
    }

    #[test]
    fn a_hand_built_capture_is_an_exit_whose_bytes_are_its_text() {
        let capture = CommandCapture::from_text(
            vec!["rocm".to_owned()],
            2,
            "out".to_owned(),
            "err".to_owned(),
        );

        assert_eq!(capture.outcome, CommandOutcome::Exited(2));
        assert_eq!(capture.exit_status, 2);
        assert_eq!(capture.stdout_raw, b"out");
        assert_eq!(capture.stderr_raw, b"err");
        assert!(capture.status.is_none() && capture.detail.is_none());
    }

    #[test]
    fn a_run_keeps_its_raw_bytes_and_reports_text_from_them_lossily() {
        let capture = CommandCapture::from_run(
            vec!["tool".to_owned()],
            CommandOutcome::TimedOut,
            None,
            b"ok\xffdone".to_vec(),
            Vec::new(),
            None,
        );

        assert_eq!(capture.stdout_raw, b"ok\xffdone");
        assert_eq!(capture.stdout, "ok\u{FFFD}done");
        assert_eq!(capture.exit_status, 1, "no exit code to report");

        let exited = CommandCapture::from_run(
            Vec::new(),
            CommandOutcome::Exited(7),
            None,
            Vec::new(),
            Vec::new(),
            None,
        );
        assert_eq!(exited.exit_status, 7);
    }
}
