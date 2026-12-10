// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Host variables a `TuiSession` does not inherit.
//!
//! The provider credentials it also drops are removed in the driver itself
//! (`tests/e2e/tui_driver.rs`), after the overlays.

use std::ffi::OsString;

use portable_pty::CommandBuilder;

/// Variables of the process running the suite that a `TuiSession` does not
/// inherit, because each would change what a step observes.
///
/// - `RUST_LOG`: steps count the info-level lines `rocm` writes to the client
///   log under its default filter, which a `RUST_LOG` in the shell running the
///   suite would replace (e.g. `warn` drops every such line).
/// - `RUST_BACKTRACE` and `RUST_LIB_BACKTRACE`: the
///   `actions-rust-lang/setup-rust-toolchain` step of the `e2e` job in
///   `.github/workflows/ci.yml` exports `RUST_BACKTRACE=short`. With
///   `RUST_LIB_BACKTRACE`, or where it is unset `RUST_BACKTRACE`, set to
///   anything but `0`, anyhow (through std's `Backtrace::capture`) captures a
///   backtrace that
///   `rocm`'s `render_error_for_terminal` (`apps/rocm/src/main.rs`) prints after
///   the error, from `BACKTRACE_SECTION_START`
///   (`crates/rocm-core/src/recovery_hint.rs`) on. On the PTY's fixed-size
///   screen that block can scroll the error line above it out of view of a step
///   that reads the visible screen, which is what a user sees:
///   `serve_fails_with_process_exited` in `tests/e2e/serving_steps.rs` (serve-65
///   and serve-74 in `model_serving.feature`) reads it through
///   `startup_exit_screen`. A user's shell sets neither variable by default.
///
/// Piped runs still inherit all three.
pub const DROPPED_HOST_VARS: [&str; 3] = ["RUST_LOG", "RUST_BACKTRACE", "RUST_LIB_BACKTRACE"];

/// Copy `parent` into `cmd`'s environment, then remove [`DROPPED_HOST_VARS`].
///
/// Call it before any overlay, so a scenario that sets one of those variables
/// itself still can. The removal goes through `CommandBuilder::env_remove`,
/// which also drops the copy `CommandBuilder::new` seeds from the process
/// environment.
///
/// Pure of any PTY on purpose, like [`crate::terminal_size`]: the driver lives
/// in the cucumber binary, where plain `#[test]`s never run, so what it removes
/// is covered here by `cargo test -p e2e-cucumber --lib`. That the driver calls
/// it before its overlays is not: serve-65 and serve-74 guard that, on a run
/// whose environment sets `RUST_BACKTRACE`.
pub fn inherit_parent_env(
    cmd: &mut CommandBuilder,
    parent: impl IntoIterator<Item = (OsString, OsString)>,
) {
    for (key, value) in parent {
        cmd.env(key, value);
    }
    for key in DROPPED_HOST_VARS {
        cmd.env_remove(key);
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::*;

    fn parent_with(vars: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        vars.iter()
            .map(|(key, value)| (OsString::from(key), OsString::from(value)))
            .collect()
    }

    #[test]
    fn drops_the_log_and_backtrace_variables_and_keeps_the_rest() {
        let mut cmd = CommandBuilder::new("rocm");
        inherit_parent_env(
            &mut cmd,
            parent_with(&[
                ("RUST_LOG", "warn"),
                ("RUST_BACKTRACE", "short"),
                ("RUST_LIB_BACKTRACE", "1"),
                ("E2E_PTY_ENV_KEPT", "kept"),
            ]),
        );
        // Literal names, not `DROPPED_HOST_VARS`: a constant that lost one of
        // them must fail this test rather than shrink what it checks.
        for key in ["RUST_LOG", "RUST_BACKTRACE", "RUST_LIB_BACKTRACE"] {
            assert_eq!(cmd.get_env(key), None, "{key} reached the PTY session");
        }
        assert_eq!(cmd.get_env("E2E_PTY_ENV_KEPT"), Some(OsStr::new("kept")));
    }
}
