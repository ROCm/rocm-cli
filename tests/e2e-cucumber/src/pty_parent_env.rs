// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The environment a `TuiSession`'s `rocm` child gets, built on a
//! `CommandBuilder`.
//!
//! [`apply_terminal_env`] is the whole recipe, in order: the host variables the
//! child inherits minus [`DROPPED_HOST_VARS`], the scenario's layer, a step's
//! overrides, the removal of [`DROPPED_CREDENTIAL_VARS`], and the fixed terminal
//! type and size. The driver (`TuiSession::spawn_binary_with_env` in
//! `tests/e2e/tui_driver.rs`) lives in the cucumber binary, where plain
//! `#[test]`s never run, so the order is decided here, where
//! `cargo test -p e2e-cucumber --lib` covers it. Which layer the driver passes in
//! which slot of [`apply_terminal_env`] is not covered here, since the three
//! layers share one type: serve-65 and serve-74 would notice `parent` in the
//! wrong slot, on a run whose environment sets `RUST_BACKTRACE`.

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

/// Provider configuration that a `TuiSession` does not let reach its child
/// from any layer, a step's overrides included.
///
/// The PTY journeys exercise deterministic local/mock chat, so the developer's
/// shell or the CI credential environment must not select a cloud backend.
/// `ROCMDASH_CHAT_API_KEY`, `OPENAI_API_KEY` and `OPENAI_BASE_URL` do: the dash
/// chat looks for a local server only while `chat_url`, `chat_env_url` and
/// `chat_api_key` are all unset (`chat_api_key_from_env` and the read of
/// `OPENAI_BASE_URL` into `chat_env_url` are in `apps/rocm/src/dash.rs`; the
/// check is `should_detect_local_chat` in
/// `crates/rocm-dash-tui/src/app/chat.rs`).
///
/// `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL` are not part of that check:
/// the key reaches the dash as `anthropic_api_key` (`anthropic_api_key_for_dash`
/// in `apps/rocm/src/dash.rs`), and the URL is the endpoint the Anthropic
/// provider adapter posts to (`remote_endpoint` in
/// `apps/rocm/src/providers.rs`). They are listed beside their OpenAI
/// counterparts so no host value reaches a journey, and neither is known to
/// change which backend the dash chat picks.
pub const DROPPED_CREDENTIAL_VARS: [&str; 5] = [
    "ROCMDASH_CHAT_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
];

/// Copy `parent` into `cmd`'s environment, then remove [`DROPPED_HOST_VARS`].
///
/// [`apply_terminal_env`] calls it before any overlay, so a scenario that sets
/// one of those variables itself still can. The removal goes through
/// `CommandBuilder::env_remove`, which also drops the copy
/// `CommandBuilder::new` seeds from the process environment.
///
/// Pure of any PTY on purpose, like [`crate::terminal_size`]: what it removes is
/// covered here by `cargo test -p e2e-cucumber --lib`.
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

/// Build the child's whole environment on `cmd`.
///
/// The order is: `parent` inherited minus [`DROPPED_HOST_VARS`]
/// ([`inherit_parent_env`]), then `scenario` (the world's isolation, the
/// PTY-only isolation and the fixtures a `Given` step attached), then
/// `step_overrides` (a step's own, e.g. `HOME`/`SHELL` for state it planted),
/// which win over `scenario`.
///
/// [`DROPPED_CREDENTIAL_VARS`] are removed after both overlays, so no
/// `step_overrides` entry can reinstate a credential and select a cloud backend.
/// The terminal type and size are set last: the PTY ioctl size is authoritative
/// for crossterm, with `COLUMNS`/`LINES` as a belt-and-braces fallback.
///
/// What this does differently from the piped `run_rocm` path
/// (`std::process::Command`, which inherits everything): it drops the variables
/// in those two lists and pins the terminal type and size.
pub fn apply_terminal_env(
    cmd: &mut CommandBuilder,
    parent: impl IntoIterator<Item = (OsString, OsString)>,
    scenario: impl IntoIterator<Item = (OsString, OsString)>,
    step_overrides: impl IntoIterator<Item = (OsString, OsString)>,
    rows: u16,
    cols: u16,
) {
    inherit_parent_env(cmd, parent);
    for (key, value) in scenario.into_iter().chain(step_overrides) {
        cmd.env(key, value);
    }
    for key in DROPPED_CREDENTIAL_VARS {
        cmd.env_remove(key);
    }
    cmd.env("TERM", "xterm-256color");
    cmd.env("COLUMNS", cols.to_string());
    cmd.env("LINES", rows.to_string());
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

    #[test]
    fn a_scenario_or_a_step_can_still_set_a_backtrace_for_its_own_child() {
        let mut cmd = CommandBuilder::new("rocm");
        apply_terminal_env(
            &mut cmd,
            parent_with(&[("RUST_BACKTRACE", "short"), ("RUST_LIB_BACKTRACE", "0")]),
            parent_with(&[("RUST_BACKTRACE", "full")]),
            parent_with(&[("RUST_LIB_BACKTRACE", "1"), ("RUST_LOG", "debug")]),
            24,
            80,
        );
        assert_eq!(cmd.get_env("RUST_BACKTRACE"), Some(OsStr::new("full")));
        assert_eq!(cmd.get_env("RUST_LIB_BACKTRACE"), Some(OsStr::new("1")));
        assert_eq!(cmd.get_env("RUST_LOG"), Some(OsStr::new("debug")));
    }

    #[test]
    fn a_step_override_beats_the_scenario_which_beats_the_inherited_value() {
        let mut cmd = CommandBuilder::new("rocm");
        apply_terminal_env(
            &mut cmd,
            parent_with(&[("HOME", "/inherited"), ("SHELL", "/inherited/sh")]),
            parent_with(&[("HOME", "/scenario"), ("SHELL", "/scenario/sh")]),
            parent_with(&[("HOME", "/step")]),
            24,
            80,
        );
        assert_eq!(cmd.get_env("HOME"), Some(OsStr::new("/step")));
        assert_eq!(cmd.get_env("SHELL"), Some(OsStr::new("/scenario/sh")));
    }

    #[test]
    fn no_layer_can_reinstate_a_provider_credential() {
        let mut cmd = CommandBuilder::new("rocm");
        apply_terminal_env(
            &mut cmd,
            parent_with(&[("OPENAI_API_KEY", "from-the-shell")]),
            parent_with(&[("ANTHROPIC_API_KEY", "from-a-fixture")]),
            parent_with(&[
                ("OPENAI_BASE_URL", "from-a-step"),
                ("ANTHROPIC_BASE_URL", "from-a-step"),
                ("ROCMDASH_CHAT_API_KEY", "from-a-step"),
            ]),
            24,
            80,
        );
        // Literal names, not `DROPPED_CREDENTIAL_VARS`, for the reason the first
        // test gives about `DROPPED_HOST_VARS`.
        for key in [
            "ROCMDASH_CHAT_API_KEY",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
        ] {
            assert_eq!(cmd.get_env(key), None, "{key} reached the PTY session");
        }
    }

    #[test]
    fn the_terminal_type_and_size_are_fixed() {
        let mut cmd = CommandBuilder::new("rocm");
        apply_terminal_env(
            &mut cmd,
            parent_with(&[("TERM", "dumb")]),
            parent_with(&[("TERM", "vt52"), ("LINES", "5")]),
            parent_with(&[("COLUMNS", "200")]),
            24,
            80,
        );
        assert_eq!(cmd.get_env("TERM"), Some(OsStr::new("xterm-256color")));
        assert_eq!(cmd.get_env("COLUMNS"), Some(OsStr::new("80")));
        assert_eq!(cmd.get_env("LINES"), Some(OsStr::new("24")));
    }
}
