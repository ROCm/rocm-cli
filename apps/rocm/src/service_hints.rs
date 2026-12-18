// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The one place every `rocm services <action> <id> --yes` hint is built, and
//! the `rocm logs --service <id>` hints beside them.
//!
//! A caller that needs this text calls a function here instead of writing
//! another `format!`, so the callers cannot drift apart: a hint that names a
//! command that refuses without `--yes` outside a terminal carries `--yes`. The
//! hints are `service_action_hint` (and `service_stop_hint`,
//! `remote_service_stop_hint`), the forced-removal hint
//! (`service_forced_remove_hint`, `rocm services remove <id> --force --yes`) and
//! the `rocm logs --service <id>` hints with and without `--follow`
//! (`service_logs_hint`, `service_logs_follow_hint`).
//!
//! The module also holds the small helpers that turn a service tool name
//! (`stop_server`, `restart_server`) into the words those hints and messages
//! are built from — the command (`service_action_command`), the progressive
//! verb (`service_action_verb`) and the past tense (`service_action_past_tense`)
//! — plus `sandbox_tool_arg_from_service_tool`, which maps the tool name to its
//! `SandboxToolArg`. `services_cmd.rs` calls all four: `service_action_approved`
//! uses `service_action_verb` and `service_action_command`,
//! `run_approved_service_action_with` uses
//! `service_action_past_tense` and `sandbox_tool_arg_from_service_tool`, and
//! `finish_service_action` uses `service_action_past_tense`. `services_text.rs`
//! reads `service_action_past_tense` from here too.
//!
//! The service id goes through [`shell_quote`] here, once, so every hint is a
//! line whose words are exactly the argv it names: an id that is not a single
//! inert word still pastes back as one argument. An ordinary id is inert and is
//! printed unchanged.

use anyhow::{Result, bail};

use crate::SandboxToolArg;
use crate::shell_quote::shell_quote;

/// The directly-runnable `rocm services <action> <id> --yes` hint for a local
/// managed service. `action` is typically `"stop"` or `"restart"` — whatever
/// [`service_action_command`] returns for the gate in question — but
/// any `rocm services` subcommand name that takes `--yes` works, e.g.
/// `"remove"`.
pub(crate) fn service_action_hint(action: &str, service_id: &str) -> String {
    format!("rocm services {action} {} --yes", shell_quote(service_id))
}

/// The directly-runnable `rocm services remove <id> --force --yes` hint: the
/// removal that goes ahead for a record whose recorded processes cannot be
/// queried (see `remove_managed_service_record`).
pub(crate) fn service_forced_remove_hint(service_id: &str) -> String {
    format!(
        "rocm services remove {} --force --yes",
        shell_quote(service_id)
    )
}

/// The directly-runnable `rocm logs --service <id>` hint, which prints a local
/// managed service's own log, for a message that sends the user there to see
/// why the server exited.
pub(crate) fn service_logs_hint(service_id: &str) -> String {
    format!("rocm logs --service {}", shell_quote(service_id))
}

/// The directly-runnable `rocm logs --service <id> --follow` hint, which keeps
/// printing a local managed service's log as it grows.
pub(crate) fn service_logs_follow_hint(service_id: &str) -> String {
    // Spelled out rather than built on `service_logs_hint`, so the advised-command
    // contract test reads `--follow` too.
    format!("rocm logs --service {} --follow", shell_quote(service_id))
}

/// The directly-runnable `rocm services stop <id> --yes` hint.
pub(crate) fn service_stop_hint(service_id: &str) -> String {
    service_action_hint("stop", service_id)
}

/// The directly-runnable `<remote_cli> services stop <id> --yes` hint for a
/// service on a remote machine, where `remote_cli` is that machine's own
/// `rocm` binary name (not necessarily `"rocm"` — it is whatever the remote
/// session recorded). `service_id` is quoted here, so the same line is both
/// the human-readable hint and the command a transport's `exec` hands to the
/// remote shell; callers pass it unquoted. `remote_cli` is not quoted: it is
/// the command word itself, which [`shell_quote`] does not cover (see
/// [`rocm_core::posix_shell_quote`]'s note on `=`).
pub(crate) fn remote_service_stop_hint(remote_cli: &str, service_id: &str) -> String {
    format!(
        "{remote_cli} services stop {} --yes",
        shell_quote(service_id)
    )
}

pub(crate) fn sandbox_tool_arg_from_service_tool(tool: &str) -> Result<SandboxToolArg> {
    match tool {
        "stop_server" => Ok(SandboxToolArg::StopServer),
        "restart_server" => Ok(SandboxToolArg::RestartServer),
        "list_servers" => Ok(SandboxToolArg::ListServers),
        other => bail!("unsupported service tool `{other}`"),
    }
}

pub(crate) fn service_action_command(tool: &str) -> &'static str {
    match tool {
        "restart_server" => "restart",
        "stop_server" => "stop",
        _ => "run",
    }
}

pub(crate) fn service_action_verb(tool: &str) -> &'static str {
    match tool {
        "restart_server" => "Restarting",
        "stop_server" => "Stopping",
        _ => "Changing",
    }
}

pub(crate) fn service_action_past_tense(tool: &str) -> &'static str {
    match tool {
        "restart_server" => "restarted",
        "stop_server" => "stopped",
        _ => "updated",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shell_quote::hostile::arg as hostile_arg;
    use proptest::prelude::*;

    // An ordinary id is inert, so every hint the tests elsewhere pin
    // byte-for-byte is unchanged by the quoting.
    #[test]
    fn an_ordinary_service_id_is_printed_unchanged() {
        assert_eq!(
            service_stop_hint("vllm-qwen-8000"),
            "rocm services stop vllm-qwen-8000 --yes"
        );
        assert_eq!(
            remote_service_stop_hint("rocm", "vllm-qwen-8000"),
            "rocm services stop vllm-qwen-8000 --yes"
        );
        assert_eq!(
            service_logs_hint("vllm-qwen-8000"),
            "rocm logs --service vllm-qwen-8000"
        );
    }

    proptest! {
        // Mutation: printing `service_id` bare in either builder fails this
        // for any id carrying whitespace or a quote.
        #[test]
        fn a_hint_denotes_the_argv_it_names(service_id in hostile_arg()) {
            for (hint, program) in [
                (service_action_hint("restart", &service_id), "rocm"),
                (remote_service_stop_hint("rocm-remote", &service_id), "rocm-remote"),
            ] {
                let action = if program == "rocm" { "restart" } else { "stop" };
                prop_assert_eq!(
                    shlex::split(&hint),
                    Some(vec![
                        program.to_owned(),
                        "services".to_owned(),
                        action.to_owned(),
                        service_id.clone(),
                        "--yes".to_owned(),
                    ]),
                    "{}",
                    hint
                );
            }
        }

        // Mutation: printing `service_id` bare in either logs builder fails this
        // for any id carrying whitespace or a quote.
        #[test]
        fn the_logs_hint_denotes_the_argv_it_names(service_id in hostile_arg()) {
            let argv = |follow: bool| {
                let mut argv = vec![
                    "rocm".to_owned(),
                    "logs".to_owned(),
                    "--service".to_owned(),
                    service_id.clone(),
                ];
                if follow {
                    argv.push("--follow".to_owned());
                }
                Some(argv)
            };
            let hint = service_logs_hint(&service_id);
            prop_assert_eq!(shlex::split(&hint), argv(false), "{}", hint);
            let hint = service_logs_follow_hint(&service_id);
            prop_assert_eq!(shlex::split(&hint), argv(true), "{}", hint);
        }
    }
}
