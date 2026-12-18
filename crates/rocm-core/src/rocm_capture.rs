// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Running the `rocm` CLI as a child process and capturing what it printed.
//!
//! Both apps run `rocm` as a child — `rocmd`'s sandbox and MCP clusters, and
//! `rocm`'s chat tool bridge when it replays an approved mutating command — so
//! both use the spawn wrappers here: [`run_rocm_capture_with_env`] runs the
//! current executable and [`run_program_capture_with_env`] a program the caller
//! located, as `rocmd` does. Each returns the shared [`CommandCapture`], which
//! [`crate::command_capture_text`] formats.
//!
//! The bounded-execution half — draining both pipes, the deadline, quoting a
//! timed-out child's output — is [`crate::process::run_with_timeout`]'s, not this
//! module's. This module sits above [`crate::process`] and
//! [`crate::command_capture`] (the carrier, which imports neither), so the
//! subprocess modules import in one direction.
//!
//! The environment the child gets is the caller's to choose: each app passes
//! the variables it wants set (in practice the `ROCM_CLI_*_DIR` overrides that
//! keep the child on the same config/data/cache roots as its parent) rather
//! than this crate deciding for both.

use crate::binary_paths::daemon_binary_path;
use crate::command_capture::CommandCapture;
use crate::process::run_with_timeout;
use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

/// Run the current executable ([`daemon_binary_path`]) with `args`, `env` set
/// on top of the inherited environment, bounded by `timeout`.
///
/// That is the `rocm` binary only when the caller is `rocm` (or a cargo test
/// binary with a built `rocm` beside it). A caller that may be another binary,
/// such as `rocmd`, locates `rocm` itself and passes it to
/// [`run_program_capture_with_env`].
///
/// A non-zero exit is not an error: it comes back as a [`CommandCapture`]
/// carrying that exit status. `Err` means the call itself failed — the binary
/// could not be located or spawned, or the deadline passed.
///
/// # Errors
///
/// Fails when [`daemon_binary_path`] cannot resolve the binary, or when
/// [`run_with_timeout`] fails to spawn it or the child outlives `timeout`.
pub fn run_rocm_capture_with_env(
    args: &[&str],
    env: &[(&str, &Path)],
    timeout: Duration,
) -> Result<CommandCapture> {
    run_program_capture_with_env(&daemon_binary_path()?, args, env, timeout)
}

/// Run `program` with `args`, `env` set on top of the inherited environment,
/// bounded by `timeout`, and capture what it printed.
///
/// The result is the one [`run_rocm_capture_with_env`] returns: a non-zero
/// exit comes back as a [`CommandCapture`], and `Err` means the call itself
/// failed.
///
/// # Errors
///
/// Fails when [`run_with_timeout`] fails to spawn `program` or the child
/// outlives `timeout`.
pub fn run_program_capture_with_env(
    program: &Path,
    args: &[&str],
    env: &[(&str, &Path)],
    timeout: Duration,
) -> Result<CommandCapture> {
    let mut command = Command::new(program);
    // Stdio left to `run_with_timeout`, which sets it itself.
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = run_with_timeout(command, timeout, "process")
        .with_context(|| format!("failed to run {}", program.display()))?;
    Ok(CommandCapture::from_output(
        std::iter::once(program.display().to_string())
            .chain(args.iter().map(|value| (*value).to_owned()))
            .collect(),
        output,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The caller-supplied `env` reaches the child, and a non-zero exit comes
    /// back as a capture — argv, exit status and both streams — rather than an
    /// error. Exercised through `run_program_capture_with_env` because `run_rocm_capture_with_env`
    /// spawns `daemon_binary_path()`, which from this crate's unit tests is the
    /// built `rocm` next to the harness when there is one and the harness itself
    /// when there is not — neither a child this test can script.
    #[test]
    fn a_failing_child_is_captured_with_the_env_it_was_given() {
        const VAR: &str = "ROCM_CLI_COMMAND_CAPTURE_TEST_VALUE";
        let value = Path::new("marker-value");
        let (program, args): (&Path, &[&str]) = if cfg!(windows) {
            // No space around `&`: cmd would carry a trailing one into the
            // echoed text.
            (
                Path::new("cmd"),
                &[
                    "/C",
                    "echo %ROCM_CLI_COMMAND_CAPTURE_TEST_VALUE%&echo oops 1>&2&exit 3",
                ],
            )
        } else {
            (
                Path::new("sh"),
                &[
                    "-c",
                    "echo \"$ROCM_CLI_COMMAND_CAPTURE_TEST_VALUE\"; echo oops >&2; exit 3",
                ],
            )
        };

        let output =
            run_program_capture_with_env(program, args, &[(VAR, value)], Duration::from_secs(10))
                .expect("a non-zero exit must be captured, not returned as an error");

        assert_eq!(
            output.argv,
            std::iter::once(program.display().to_string())
                .chain(args.iter().map(|arg| (*arg).to_owned()))
                .collect::<Vec<_>>()
        );
        assert_eq!(output.exit_status, 3);
        assert_eq!(output.stdout.trim(), "marker-value");
        assert_eq!(output.stderr.trim(), "oops");
    }

    /// Subprocess-runners pair of `docs/host-probing.md`: a child killed by a
    /// signal has no exit code, so the legacy `exit_status` reads `1`, which is
    /// also what a child that exits with `1` reads; the typed `outcome` is what
    /// tells them apart.
    #[cfg(unix)]
    #[test]
    fn a_child_killed_by_a_signal_reads_as_exit_status_1() {
        use crate::command_capture::CommandOutcome;

        let killed = run_program_capture_with_env(
            Path::new("sh"),
            &["-c", "echo partial; kill -9 $$"],
            &[],
            Duration::from_secs(10),
        )
        .expect("a signal death is captured, not an error");
        let exited = run_program_capture_with_env(
            Path::new("sh"),
            &["-c", "echo partial; exit 1"],
            &[],
            Duration::from_secs(10),
        )
        .expect("a non-zero exit is captured, not an error");

        assert_eq!(killed.exit_status, 1);
        assert_eq!(killed.stdout.trim(), "partial");
        assert_eq!(
            killed.exit_status, exited.exit_status,
            "the two cannot be told apart from the exit status"
        );
        assert_eq!(killed.outcome, CommandOutcome::Signaled(Some(9)));
        assert_eq!(exited.outcome, CommandOutcome::Exited(1));
    }

    /// A program that cannot be started is an error carrying the program, not a
    /// capture, so a caller cannot tell "not installed" from a timeout except by
    /// the text of the message.
    #[test]
    fn a_program_that_cannot_be_started_is_an_error_naming_it() {
        let missing = Path::new("/nonexistent-dir-for-the-runner-pair/tool");
        let error = run_program_capture_with_env(missing, &[], &[], Duration::from_secs(10))
            .expect_err("a spawn failure is an error here");

        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(&format!("failed to run {}", missing.display())),
            "{rendered}"
        );
        assert!(rendered.contains("failed to spawn process"), "{rendered}");
    }
}
