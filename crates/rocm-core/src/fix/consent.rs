// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Consent and the shared execution helpers of `rocm fix`.
//!
//! A step's failure ([`Step`], [`StepFailure`]) carries the line printed and the exit
//! code returned as one value, so a timeout cannot be reported as an exit code, nor an
//! unfinished change as "NOT changed".

use crate::command_capture::{CommandCapture, CommandOutcome};
use crate::confirm::{ask_yes_no, interactive_terminal, require_yes_or_interactive_with};
use crate::exit_code as exit;
use crate::{runtime_is_linux, runtime_is_windows};
use std::io::Write;
use std::process::Command;
use std::time::Duration;

pub(super) const RUN_TIMEOUT: Duration = Duration::from_mins(1);
pub(super) const QUERY_TIMEOUT: Duration = Duration::from_secs(8);

/// What `rocm fix` says on stderr when it is not given `--yes` in a shell with no
/// terminal, where nobody can be asked.
///
/// `pub` only so the eval-fixture generator in `xtask` replays the same text the
/// command prints, from this one constant; hidden from the docs because it is not an
/// API to build on.
#[doc(hidden)]
pub const NON_INTERACTIVE_REFUSAL: &str =
    "Non-interactive shell and --yes not passed; refusing to apply.";

/// The line a runner prints after a plan when `--dry-run` stopped it before acting.
///
/// `pub` only for the same reason as [`NON_INTERACTIVE_REFUSAL`].
#[doc(hidden)]
pub const DRY_RUN_NOTICE: &str = "(dry-run; not executed)";

/// Print a failure explanation to stderr, ignoring write failures (closed
/// stderr, full disk) so an I/O error while explaining a failure can't itself
/// panic the process.
macro_rules! fail {
    ($($arg:tt)*) => {{
        let _ = writeln!(std::io::stderr(), $($arg)*);
    }};
}
pub(super) use fail;

/// Relay a captured command's stdout/stderr, ignoring write failures for the
/// same reason `fail!` does — relaying subprocess output can't itself panic
/// the process if the pipe on the other end is closed.
pub(super) fn relay_output(out: &str, err: &str) {
    let _ = write!(std::io::stdout(), "{out}");
    let _ = write!(std::io::stderr(), "{err}");
}

/// Run one host command of a fix under `timeout` and say how it ended.
///
/// The runners take this as an injected
/// `FnMut(&str, &[&str], Duration) -> CommandCapture`, so their tests drive
/// every [`CommandOutcome`] without a real `setx`, `PowerShell` or `sudo`. It
/// calls the bounded executor directly, naming the program in the executor's
/// messages, rather than `probe_exec::run`, which returns the same capture and
/// labels it `process`. Before `run` returned the capture it folded a timeout
/// and a failed wait into exit code `124` and a program that cannot start into
/// `127` -- which is how a timed-out `usermod` used to be reported as "usermod
/// exited 124".
///
/// The executor stops the direct child only (see `process/bounded.rs`), so a
/// command run under `sudo` may still finish after a timeout; [`Step::failure`]
/// says so rather than claiming nothing changed.
pub(super) fn run_step(program: &str, args: &[&str], timeout: Duration) -> CommandCapture {
    let mut command = Command::new(program);
    command.args(args);
    crate::process::run_bounded(command, timeout, program)
}

/// How a command ended, as the first half of a sentence: "`label` timed out
/// after 60s and was stopped". `timeout` is the bound the command ran under.
fn outcome_phrase(label: &str, outcome: CommandOutcome, timeout: Duration) -> String {
    match outcome {
        CommandOutcome::Exited(code) => format!("{label} exited {code}"),
        CommandOutcome::NotFound => format!("{label} could not be started: it was not found"),
        CommandOutcome::SpawnFailed(kind) => format!("{label} could not be started: {kind}"),
        CommandOutcome::TimedOut => format!(
            "{label} timed out after {}s and was stopped",
            timeout.as_secs()
        ),
        CommandOutcome::WaitFailed => {
            format!("{label} could not be waited for and was stopped")
        }
        CommandOutcome::Signaled(Some(signal)) => {
            format!("{label} was killed by signal {signal} before it finished")
        }
        CommandOutcome::Signaled(None) => format!("{label} was killed before it finished"),
    }
}

/// Whether a command that ended this way may have made its change anyway.
///
/// A command that ran to its own exit with a failure code, or never started,
/// did not. One that was stopped from outside -- the deadline, a failed wait,
/// a signal -- may have been part-way through, or (under `sudo`) may still be
/// running, so the honest answer is "may or may not".
const fn may_have_acted(outcome: CommandOutcome) -> bool {
    matches!(
        outcome,
        CommandOutcome::TimedOut | CommandOutcome::WaitFailed | CommandOutcome::Signaled(_)
    )
}

/// One host command a fix runs to make its change, and how to recover when
/// the command is stopped before it reports.
pub(super) struct Step<'a> {
    /// The program run.
    pub(super) program: &'a str,
    /// Its arguments.
    pub(super) args: &'a [&'a str],
    /// The command as messages name it (`setx`, `PowerShell`, `sudo usermod`).
    pub(super) label: &'a str,
    /// What the command changes, as the subject of "... NOT changed."
    pub(super) what: &'a str,
    /// A command the user can run to see whether the change was made.
    pub(super) check: &'a str,
    /// Where `check` runs, which the line names when it is not a plain shell.
    pub(super) check_in: CheckIn,
    /// The `rocm fix` invocation that makes the change if it was not made.
    pub(super) rerun: &'a str,
    /// The bound the command runs under; also the number the timeout line names.
    pub(super) timeout: Duration,
}

/// Where a [`Step`]'s `check` command is run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CheckIn {
    /// Any shell: "Check with `id -nG alice`".
    Shell,
    /// A PowerShell expression, which `cmd` cannot run: "Check in PowerShell
    /// with `[Environment]::GetEnvironmentVariable(...)`".
    PowerShell,
}

impl CheckIn {
    /// The words before the backticked command.
    const fn lead(self) -> &'static str {
        match self {
            Self::Shell => "Check with",
            Self::PowerShell => "Check in PowerShell with",
        }
    }
}

/// A failed step: the line to print on stderr and the exit code to return,
/// decided together so the two cannot disagree.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StepFailure {
    pub(super) code: i32,
    pub(super) line: String,
}

impl Step<'_> {
    /// `None` when the command exited `0`; otherwise what to print and return.
    pub(super) fn failure(&self, outcome: CommandOutcome) -> Option<StepFailure> {
        if outcome == CommandOutcome::Exited(0) {
            return None;
        }
        let phrase = outcome_phrase(self.label, outcome, self.timeout);
        let line = if may_have_acted(outcome) {
            format!(
                "{phrase}; {} may or may not have changed. {} `{}`, then re-run `{}` if it did not.",
                self.what,
                self.check_in.lead(),
                self.check,
                self.rerun
            )
        } else {
            format!("{phrase}; {} NOT changed.", self.what)
        };
        Some(StepFailure {
            code: exit::FAILED,
            line,
        })
    }

    /// Run the command through `run`, relay what it printed, and on failure
    /// write the [`StepFailure`] line to `err` and return its code.
    pub(super) fn run(
        &self,
        run: &mut impl FnMut(&str, &[&str], Duration) -> CommandCapture,
        err: &mut impl Write,
    ) -> Result<(), i32> {
        let capture = run(self.program, self.args, self.timeout);
        relay_output(&capture.stdout, &capture.stderr);
        match self.failure(capture.outcome) {
            None => Ok(()),
            Some(failure) => {
                let _ = writeln!(err, "{}", failure.line);
                Err(failure.code)
            }
        }
    }
}

/// A read that a fix depends on did not complete: nothing has been changed
/// yet, and the fix stops rather than guess what the value was.
pub(super) fn read_failure(
    subject: &str,
    label: &str,
    outcome: CommandOutcome,
    timeout: Duration,
) -> StepFailure {
    StepFailure {
        code: exit::FAILED,
        line: format!(
            "Could not read {subject}: {}; nothing was changed.",
            outcome_phrase(label, outcome, timeout)
        ),
    }
}

/// The platform family a recipe is selected by.
///
/// WSL is its own family, which is why recipes valid on both have to name `wsl`
/// explicitly. Not `const fn`: unlike the OS, WSL has to be probed at runtime.
pub(super) fn current_os() -> &'static str {
    if runtime_is_windows() {
        "windows"
    } else if runtime_is_linux() {
        if crate::is_wsl_host() { "wsl" } else { "linux" }
    } else {
        "other"
    }
}

/// Whether the user approves applying a fix: `--yes` approves, a shell with nobody
/// to ask *refuses* rather than silently proceeding, and otherwise the user is
/// asked `prompt`.
///
/// The decision is the shared [`require_yes_or_interactive_with`] and the question
/// is the shared [`ask_yes_no`], so `rocm fix` refuses outside a terminal exactly
/// when every other prompting command does (stdin *and* stdout a terminal), with
/// only the refusal text and the exit code its own. A question that could not be
/// shown or an answer that could not be read is a no, so nothing is applied on a
/// terminal that cannot be talked to. `interactive` and `ask` are
/// passed in so the tests take either side of the guard without a controlled
/// terminal; a test that drove the real prompt would block on `read_line`
/// whenever the suite happened to run with a terminal attached.
fn confirm_with(
    prompt: &str,
    assume_yes: bool,
    interactive: impl FnOnce() -> bool,
    ask: impl FnOnce(&str) -> anyhow::Result<bool>,
) -> bool {
    match require_yes_or_interactive_with(assume_yes, "fix", interactive) {
        Ok(true) => return true,
        Ok(false) => {}
        Err(_) => {
            fail!("{NON_INTERACTIVE_REFUSAL}");
            return false;
        }
    }
    let confirmed = ask(prompt).unwrap_or(false);
    if !confirmed {
        fail!("Not confirmed; refusing to apply.");
    }
    confirmed
}

pub(super) fn confirm(prompt: &str, assume_yes: bool) -> bool {
    confirm_with(prompt, assume_yes, interactive_terminal, ask_yes_no)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `wsl` answer selects the per-platform class, the plan, the recipe
    /// printer and the listing, so it must be the real host detector's answer
    /// and not a second, drifting one.
    #[test]
    fn current_os_reports_wsl_exactly_when_is_wsl_host_does() {
        // `current_os()`'s wsl branch is `crate::is_wsl_host()`, which is
        // `crate::wsl_signals_indicate_wsl()` against the real `/dev/dxg` and
        // `/proc/version` -- `$WSL_DISTRO_NAME` plays no part any more, so
        // there is nothing left to force portably here. The table-driven
        // coverage of the predicate itself lives with
        // `wsl_signals_indicate_wsl` in lib.rs; this test only checks that
        // `current_os()` reports the same answer `is_wsl_host()` does on
        // whatever machine actually runs it, whether that is a bare-metal CI
        // runner, Windows, or a real WSL host.
        //
        // In an `e2e-test-hooks` build both calls read through the simulated
        // host root, which another test may be setting and clearing, so hold
        // its lock to compare two answers about the same host. Without the
        // feature the lock is uncontended and costs nothing.
        let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(
            current_os() == "wsl",
            crate::is_wsl_host(),
            "current_os() must agree with is_wsl_host()"
        );
    }

    const STEP: Step<'static> = Step {
        program: "setx",
        args: &[],
        label: "setx",
        what: "User-scope X",
        check: "check-x",
        check_in: CheckIn::Shell,
        rerun: "rocm fix fix-x",
        timeout: RUN_TIMEOUT,
    };

    /// What [`Step::failure`] reports for `outcome`, written out per variant.
    /// The `match` is exhaustive on purpose: a new [`CommandOutcome`] does not
    /// compile here until someone decides what a stopped fix says about it.
    fn expected(outcome: CommandOutcome) -> Option<String> {
        let maybe = "User-scope X may or may not have changed. Check with `check-x`, then \
                     re-run `rocm fix fix-x` if it did not.";
        let not_changed = "User-scope X NOT changed.";
        Some(match outcome {
            CommandOutcome::Exited(0) => return None,
            CommandOutcome::Exited(_) => format!("setx exited 1; {not_changed}"),
            CommandOutcome::NotFound => {
                format!("setx could not be started: it was not found; {not_changed}")
            }
            CommandOutcome::SpawnFailed(_) => {
                format!("setx could not be started: permission denied; {not_changed}")
            }
            CommandOutcome::TimedOut => {
                format!("setx timed out after 60s and was stopped; {maybe}")
            }
            CommandOutcome::WaitFailed => {
                format!("setx could not be waited for and was stopped; {maybe}")
            }
            CommandOutcome::Signaled(Some(_)) => {
                format!("setx was killed by signal 9 before it finished; {maybe}")
            }
            CommandOutcome::Signaled(None) => {
                format!("setx was killed before it finished; {maybe}")
            }
        })
    }

    /// The line and the code come from one value: every outcome but a clean
    /// exit is exit 4, a timeout says "timed out" with the bound it ran under,
    /// and only a command that ran to its own end (or never started) is
    /// reported as having changed nothing.
    ///
    /// This pins the wording against a stand-in step. What each line claims is
    /// proved where a runner prints it, in `fix/runners.rs`:
    /// `render_group_child_failure_says_nothing_changed_and_returns_4` and
    /// `unset_override_setx_failure_returns_4` (an exit code: NOT changed);
    /// `render_group_missing_program_says_it_could_not_start` (never started);
    /// `render_group_timeout_says_timed_out_and_how_to_check_not_that_nothing_changed`
    /// and `unset_override_setx_timeout_says_timed_out_and_how_to_check` (a
    /// timeout: may have changed, how to check, what to re-run); and
    /// `every_rerun_id_names_a_recipe_with_a_runner` (the re-run command exists).
    /// No runner test drives `WaitFailed` or `Signaled`; they take the
    /// timeout's "may or may not have changed" wording from this match.
    #[test]
    fn step_failure_reports_each_outcome_with_its_own_wording() {
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(1),
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(std::io::ErrorKind::PermissionDenied),
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::Signaled(None),
        ] {
            let got = STEP.failure(outcome);
            match expected(outcome) {
                None => assert_eq!(got, None, "{outcome:?} is success"),
                Some(line) => assert_eq!(
                    got,
                    Some(StepFailure {
                        code: exit::FAILED,
                        line
                    }),
                    "{outcome:?}"
                ),
            }
        }
    }

    /// The runner the production paths use reports a program that is not
    /// there as `NotFound`, not as the legacy adapter's `127`, so the line a
    /// runner prints for it is "could not be started".
    #[test]
    fn run_step_reports_a_missing_program_as_not_found() {
        let capture = run_step("rocm-fix-no-such-program-345", &[], QUERY_TIMEOUT);
        assert_eq!(capture.outcome, CommandOutcome::NotFound);
    }

    /// A PowerShell expression is not something `cmd` can run, so the line
    /// says where to run it; a plain shell command keeps "Check with".
    #[test]
    fn a_powershell_check_says_to_run_it_in_powershell() {
        let step = Step {
            check_in: CheckIn::PowerShell,
            ..STEP
        };
        let line = step
            .failure(CommandOutcome::TimedOut)
            .expect("a failure")
            .line;
        assert!(
            line.contains(" Check in PowerShell with `check-x`, then re-run"),
            "{line}"
        );
    }

    #[test]
    fn a_timeout_names_the_bound_the_step_ran_under() {
        let step = Step {
            timeout: QUERY_TIMEOUT,
            ..STEP
        };
        let line = step
            .failure(CommandOutcome::TimedOut)
            .expect("a failure")
            .line;
        assert!(line.starts_with("setx timed out after 8s "), "{line}");
    }

    /// Pins the wording. That a runner really stops before writing anything
    /// after a failed read is proved in `fix/runners.rs` by
    /// `pin_device_read_timeout_stops_before_setx`,
    /// `unset_override_user_read_timeout_stops_before_anything_is_reported_or_cleared`
    /// and `a_read_that_exits_non_zero_stops_every_windows_fix_without_writing`.
    #[test]
    fn a_failed_read_says_nothing_was_changed() {
        assert_eq!(
            read_failure(
                "the current User PATH",
                "PowerShell",
                CommandOutcome::Exited(1),
                QUERY_TIMEOUT
            ),
            StepFailure {
                code: exit::FAILED,
                line: "Could not read the current User PATH: PowerShell exited 1; nothing was \
                       changed."
                    .to_owned()
            }
        );
    }

    /// Never reached when the guard holds: a call is a failure of the test.
    fn never_asked(_prompt: &str) -> anyhow::Result<bool> {
        panic!("nobody can answer, so nothing may be asked")
    }

    #[test]
    fn yes_flag_approves_without_probing_the_terminal_or_asking() {
        assert!(confirm_with(
            "Update User PATH?",
            true,
            || panic!("--yes must short-circuit before the terminal probe"),
            never_asked
        ));
    }

    /// The rule the skill relies on: without --yes and with nothing to prompt,
    /// the answer is a definite NO, never an implicit yes. The probe is the one
    /// `rocm fix` hands the guard (`interactive_terminal`, which needs stdin and
    /// stdout both to be a terminal): a stdout that is piped makes it `false`,
    /// which is what this simulates, and nothing is asked.
    #[test]
    fn non_interactive_shell_refuses_instead_of_proceeding() {
        assert!(!confirm_with(
            "Update User PATH?",
            false,
            || false,
            never_asked
        ));
    }

    #[test]
    fn interactive_shell_without_yes_asks_the_question_it_was_given() {
        let mut asked = Vec::new();
        let approved = confirm_with(
            "Update User PATH?",
            false,
            || true,
            |prompt| {
                asked.push(prompt.to_owned());
                Ok(true)
            },
        );
        assert!(approved);
        assert_eq!(asked, ["Update User PATH?"]);
    }

    #[test]
    fn a_no_an_unreadable_answer_and_an_unwritable_question_all_decline() {
        assert!(!confirm_with(
            "Update User PATH?",
            false,
            || true,
            |_| Ok(false)
        ));
        assert!(!confirm_with(
            "Update User PATH?",
            false,
            || true,
            |_| { Err(anyhow::anyhow!("failed to read the confirmation")) }
        ));
    }
}
