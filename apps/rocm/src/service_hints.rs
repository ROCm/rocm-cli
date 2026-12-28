// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The hints that send the user to a `rocm services` command are built in
//! [`rocm_core::service_hints`], which `rocm-core`'s own messages also reach;
//! this module re-exports the builders this crate calls and keeps the helpers
//! that map a service tool to its verb.
//!
//! `rocm-dash-tui` may not depend on `rocm-core`, so it keeps a copy of the
//! hints it prints (`rocm_dash_tui::ui::service_hints`); the tests below hold
//! that copy to the builders.

use anyhow::{Result, bail};

use crate::SandboxToolArg;

pub(crate) use rocm_core::service_hints::{
    PruneHint, ServiceRef, remote_service_stop_hint, remote_services_list_hint,
    service_action_hint, service_forced_remove_hint, service_logs_follow_hint, service_logs_hint,
    service_stop_hint, services_list_all_hint, services_list_hint, services_logs_hint,
    services_overview_hint, services_prune_hint,
};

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

    // The dash-TUI prints these hints from a copy, because it may not depend on
    // `rocm-core` (see `rocm_dash_tui::ui::service_hints`).
    #[test]
    fn the_dash_tui_copy_names_what_the_builders_name() {
        use rocm_dash_tui::ui::service_hints as tui;

        assert_eq!(tui::services_overview_hint(), services_overview_hint());
        assert_eq!(tui::services_list_all_hint(), services_list_all_hint());
        assert_eq!(
            tui::SERVICES_FAMILY_LABEL,
            format!("{} …", services_overview_hint())
        );
    }

    proptest! {
        // Mutation: dropping the quoting from the dash-TUI copy fails this for
        // any id carrying whitespace or a quote, and so does a different
        // command word in the preview or in the arguments the job runs.
        #[test]
        fn the_dash_tui_copy_prints_and_runs_the_command_the_builders_name(
            service_id in hostile_arg()
        ) {
            use rocm_dash_tui::ui::service_hints as tui;

            prop_assert_eq!(
                tui::service_stop_hint(&service_id),
                service_stop_hint(&service_id)
            );
            for (action, hint) in [
                ("stop", service_action_hint("stop", &service_id)),
                ("restart", service_action_hint("restart", &service_id)),
            ] {
                prop_assert_eq!(
                    tui::service_action_preview("rocm", action, &service_id),
                    hint.clone()
                );
                let mut argv = vec!["rocm".to_owned()];
                argv.extend(tui::service_action_args(action, &service_id));
                prop_assert_eq!(shlex::split(&hint), Some(argv), "{}", hint);
                prop_assert!(
                    hint.starts_with(&format!("rocm {} ", tui::service_action_words(action))),
                    "{}",
                    hint
                );
            }
        }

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
