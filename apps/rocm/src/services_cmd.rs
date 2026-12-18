// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm services`: the command handler (`services`), which dispatches the
//! `list`, `logs`, `stop`, `restart`, `remove` and `prune` subcommands, and
//! `run_approved_service_action`, the approval-gated stop/restart path (`--yes`,
//! or a `[y/N]` answer at a terminal), with `finish_service_action`, which
//! renders its result and fails a stop that could not confirm the server gone.
//!
//! `service_action_approved` decides the approval: `--yes` approves, a terminal
//! is asked `[y/N]` (default no) naming the server, engine and model, and
//! otherwise it refuses with the command that carries `--yes`. At a terminal it
//! reads the record as it is on disk, so an unknown id fails before the question
//! and a no changes nothing.
//!
//! `ServicesCommand`, the clap enum `services` matches on, lives in
//! `cli/subcommands.rs` with the other subcommand enums. `main.rs`'s `dispatch()`
//! calls `services` through the re-import `use crate::services_cmd::services;`,
//! and `advised_commands.rs`'s test reaches the approval step as
//! `super::service_action_approved` through a test-only re-import in `main.rs`.
//! Both are `pub(crate)` for those callers.
//!
//! This module reads from `services_text.rs` (the status, logs and action-result
//! text), `service_control.rs` (the sandbox tool call), `service_records.rs`
//! (remove and prune) and `service_hints.rs` (the advice text), and records its
//! audit events through `cli_audit.rs`; none of those modules calls back into
//! this one outside tests (`service_control.rs`'s tests drive
//! `finish_service_action` directly).
//!
//! Its tests live in this module's own `mod tests`: the approval step with an
//! injected terminal probe and answer, and the stop and restart renderers. They
//! reach the shared `test_paths` fixture through `crate::tests::`.

use anyhow::{Context, Result, bail};
use rocm_core::AppPaths;
use rocm_core::confirm::{
    interactive_terminal, print_prompt, read_answer, require_yes_or_interactive_with,
};
use rocm_core::recovery_hint::advise;
use std::io;

use crate::ServicesCommand;
use crate::cli_audit::record_cli_audit_event;
use crate::service_control::run_internal_sandbox_tool;
use crate::service_hints::{
    self, sandbox_tool_arg_from_service_tool, service_action_command, service_action_past_tense,
    service_action_verb,
};
use crate::service_log_follow::follow_service_logs;
use crate::service_records::{
    prune_managed_service_records, remove_managed_service_record_with, service_prune_min_age_hours,
};
use crate::services_text::{
    read_managed_service_manifest, render_service_action_result,
    render_service_action_result_with_helper_note, render_service_logs_text, render_services_json,
    render_services_text, service_stop_unconfirmed, validate_service_id,
};

pub(crate) fn services(command: Option<ServicesCommand>) -> Result<()> {
    let paths = AppPaths::discover()?;
    match command.unwrap_or(ServicesCommand::List {
        all: false,
        json: false,
    }) {
        ServicesCommand::List { all, json } => {
            if json {
                print!("{}", render_services_json(&paths, all)?);
            } else {
                print!("{}", render_services_text(&paths, all)?);
            }
            Ok(())
        }
        ServicesCommand::Logs { service_id, follow } => {
            if follow {
                follow_service_logs(&paths, &service_id)
            } else {
                print!("{}", render_service_logs_text(&paths, &service_id)?);
                Ok(())
            }
        }
        ServicesCommand::Stop { service_id, yes } => {
            run_approved_service_action(&paths, "stop_server", &service_id, yes)
        }
        ServicesCommand::Restart { service_id, yes } => {
            run_approved_service_action(&paths, "restart_server", &service_id, yes)
        }
        ServicesCommand::Remove {
            service_id,
            yes,
            force,
        } => {
            let removed = remove_managed_service_record_with(
                &paths,
                &service_id,
                yes,
                force,
                rocm_core::probe_process,
            )?;
            print!("{}", removed.text);
            let message = if removed.forced {
                format!(
                    "removed local server record {service_id} (--force: a recorded process could not be queried)"
                )
            } else {
                format!("removed local server record {service_id}")
            };
            record_cli_audit_event(
                &paths,
                "service",
                "remove_record",
                "info",
                message,
                Some(&service_id),
            );
            Ok(())
        }
        ServicesCommand::Prune {
            older_than_hours,
            any_age,
            dry_run,
            yes,
        } => {
            let older_than_hours = service_prune_min_age_hours(older_than_hours, any_age);
            let outcome = prune_managed_service_records(&paths, older_than_hours, dry_run, yes)?;
            print!("{}", outcome.text);
            if !dry_run && (outcome.removed_records > 0 || outcome.removed_files > 0) {
                record_cli_audit_event(
                    &paths,
                    "service",
                    "prune_records",
                    "info",
                    format!(
                        "removed {} local server record(s) and {} leftover file(s) older than {older_than_hours}h",
                        outcome.removed_records, outcome.removed_files
                    ),
                    None,
                );
            }
            // Deliberately after the print and the audit event: a file this run
            // could not delete still has to fail the command, but not at the
            // cost of the record of what it *did* delete.
            if !outcome.failures.is_empty() {
                // Only reachable through this dispatch, so no unit test covers
                // it: `service-cleanup-06` in
                // `features/service_record_cleanup.feature` is its cover.
                bail!(
                    "{} file(s) could not be removed; see the list above",
                    outcome.failures.len()
                );
            }
            Ok(())
        }
    }
}

pub(crate) fn run_approved_service_action(
    paths: &AppPaths,
    tool: &str,
    service_id: &str,
    yes: bool,
) -> Result<()> {
    run_approved_service_action_with(
        paths,
        tool,
        service_id,
        yes,
        interactive_terminal,
        confirm_service_action,
    )
}

/// `run_approved_service_action` with the terminal probe and the way to ask
/// passed in, so a test can take either side of the probe and either answer.
fn run_approved_service_action_with(
    paths: &AppPaths,
    tool: &str,
    service_id: &str,
    yes: bool,
    interactive: impl FnOnce() -> bool,
    confirm: impl FnOnce(&str) -> Result<bool>,
) -> Result<()> {
    if !service_action_approved(paths, tool, service_id, yes, interactive, confirm)? {
        println!("nothing was {}", service_action_past_tense(tool));
        return Ok(());
    }
    let sandbox_tool = sandbox_tool_arg_from_service_tool(tool)?;
    let result = run_internal_sandbox_tool(paths, sandbox_tool, Some(service_id.to_owned()), true)?;
    print!(
        "{}",
        finish_service_action(paths, tool, service_id, &result)?
    );
    Ok(())
}

/// Whether the stop or restart of `service_id` may go ahead: `Ok(true)` with
/// `--yes` or after a yes at a terminal, `Ok(false)` after a no, and otherwise
/// the shared `--yes` refusal, ending with the same command confirmed. The
/// refusal comes before any disk access. At a terminal the record is read
/// as it is on disk (not through `load_managed_service`, which may rewrite it)
/// so an unknown id fails before the question and a no leaves the record alone.
pub(crate) fn service_action_approved(
    paths: &AppPaths,
    tool: &str,
    service_id: &str,
    yes: bool,
    interactive: impl FnOnce() -> bool,
    confirm: impl FnOnce(&str) -> Result<bool>,
) -> Result<bool> {
    validate_service_id(service_id)?;
    let action = format!("{} local server `{service_id}`", service_action_verb(tool));
    let already_approved =
        require_yes_or_interactive_with(yes, &action, interactive).map_err(|refusal| {
            advise(
                refusal,
                &service_hints::service_action_hint(service_action_command(tool), service_id),
            )
        })?;
    if already_approved {
        return Ok(true);
    }
    let (record, _) = read_managed_service_manifest(paths, service_id)?;
    let question = match tool {
        "restart_server" => "Restart",
        _ => "Stop",
    };
    confirm(&format!(
        "{question} local server `{service_id}` ({}, {})? [y/N]: ",
        record.engine, record.model_ref
    ))
}

fn confirm_service_action(prompt: &str) -> Result<bool> {
    print_prompt(&mut io::stdout(), prompt)
        .context("failed to write the local server confirmation prompt")?;
    read_answer(&mut io::stdin().lock(), &mut io::stdout())
        .context("failed to read the local server confirmation")
}

/// The text a completed `rocm services <action>` prints, with its audit
/// event. A stop that could not confirm every recorded process gone is an
/// error, not a success with a caveat: the same verdict `rocmd`'s MCP
/// `stop_server` reports as `isError`, and a script chaining on the exit status
/// must not move on as if the service were down.
pub(crate) fn finish_service_action(
    paths: &AppPaths,
    tool: &str,
    service_id: &str,
    result: &serde_json::Value,
) -> Result<String> {
    if tool == "stop_server" && service_stop_unconfirmed(result) {
        record_cli_audit_event(
            paths,
            "service",
            tool,
            "error",
            format!("stop of managed service {service_id} not confirmed"),
            Some(service_id),
        );
        bail!("{}", render_service_action_result(tool, result).trim_end());
    }
    // The background-helper note describes what is left running after a stop,
    // so it follows only a confirmed one; the unconfirmed report above already
    // says what was kept.
    let rendered = render_service_action_result_with_helper_note(paths, tool, result);
    record_cli_audit_event(
        paths,
        "service",
        tool,
        "info",
        format!(
            "{} managed service {service_id}",
            service_action_past_tense(tool)
        ),
        Some(service_id),
    );
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::test_paths;
    use rocm_core::ManagedServiceRecord;
    use rocm_core::recovery_hint::try_command;

    /// A record for `service_id` on a port nothing listens on, so a stop that
    /// does run fails fast instead of reaching a real server. Returns the
    /// manifest bytes as they are on disk, to compare against later.
    fn planted_service(paths: &AppPaths, service_id: &str) -> Vec<u8> {
        paths.ensure().unwrap();
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        ManagedServiceRecord::new(
            paths,
            service_id,
            "lemonade",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            port,
            "managed",
            999_999_999,
            None,
            None,
            None,
        )
        .write()
        .unwrap();
        std::fs::read(paths.service_manifest_path(service_id)).unwrap()
    }

    fn never_asked(_: &str) -> Result<bool> {
        panic!("a question was asked where none is allowed")
    }

    #[test]
    fn service_actions_require_yes_and_render_sandbox_result() {
        let (_root, paths) = test_paths("services-action-approval");
        let error = service_action_approved(
            &paths,
            "stop_server",
            "svc-qwen",
            false,
            || false,
            never_asked,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("requires --yes outside an interactive terminal"));
        assert!(error.contains("rocm services stop svc-qwen --yes"));

        let rendered = crate::services_text::render_service_action_result(
            "stop_server",
            &serde_json::json!({
                "output": {
                    "status": "stopped",
                    "result": {
                        "service": {
                            "service_id": "svc-qwen",
                            "status": "stopped",
                            "endpoint_url": "http://127.0.0.1:11435/v1"
                        },
                        "signaled_pids": [1234, 5678]
                    }
                }
            }),
        );

        assert!(rendered.contains("Local server stopped"));
        assert!(rendered.contains("service: svc-qwen"));
        assert!(rendered.contains("status: stopped"));
        assert!(rendered.contains("stopped processes: 2"));
    }

    /// The stop report production hands the renderer is the one
    /// `stop_internal_managed_service` builds: `service_id` and `status` sit
    /// directly on `result`, not under `result.service`. Scenario
    /// `@id:serve-lemonade-simple-registered-direct-route` asserts the service id
    /// in the stop output, so the renderer must print it for this shape.
    #[test]
    fn service_stop_render_prints_the_in_process_stop_report_shape() {
        let rendered = crate::services_text::render_service_action_result(
            "stop_server",
            &serde_json::json!({
                "output": {
                    "result": {
                        "service_id": "svc-qwen",
                        "status": "stopped",
                        "engine_stop": {"attempted": true, "stopped": true, "graceful": true},
                        "signaled_pids": [1234]
                    }
                }
            }),
        );

        assert!(rendered.contains("Local server stopped"));
        assert!(rendered.contains("service: svc-qwen"), "{rendered}");
        assert!(rendered.contains("status: stopped"), "{rendered}");
        assert!(rendered.contains("stopped processes: 1"));
    }

    #[test]
    fn without_a_terminal_a_stop_or_restart_is_refused_with_the_command_that_clears_it() {
        let (_root, paths) = test_paths("services-refusal-no-terminal");
        for (tool, verb, advised) in [
            (
                "stop_server",
                "Stopping",
                "rocm services stop svc-qwen --yes",
            ),
            (
                "restart_server",
                "Restarting",
                "rocm services restart svc-qwen --yes",
            ),
        ] {
            let error =
                service_action_approved(&paths, tool, "svc-qwen", false, || false, never_asked)
                    .unwrap_err()
                    .to_string();
            assert!(
                error.starts_with(&format!(
                    "{verb} local server `svc-qwen` requires --yes outside an interactive terminal"
                )),
                "{error}"
            );
            assert_eq!(try_command(&error), Some(advised), "{error}");
        }
    }

    #[test]
    fn yes_approves_without_a_terminal_probe_a_question_or_a_record() {
        let (_root, paths) = test_paths("services-yes-no-question");
        for tool in ["stop_server", "restart_server"] {
            let approved = service_action_approved(
                &paths,
                tool,
                "svc-not-planted",
                true,
                || panic!("--yes must not probe for a terminal"),
                never_asked,
            )
            .unwrap();
            assert!(approved);
        }
    }

    #[test]
    fn a_terminal_asks_naming_the_server_and_a_yes_approves() {
        let (_root, paths) = test_paths("services-terminal-yes");
        planted_service(&paths, "svc-qwen");
        for (tool, question) in [("stop_server", "Stop"), ("restart_server", "Restart")] {
            let mut prompt = String::new();
            let approved = service_action_approved(
                &paths,
                tool,
                "svc-qwen",
                false,
                || true,
                |asked| {
                    prompt = asked.to_owned();
                    Ok(true)
                },
            )
            .unwrap();
            assert!(approved);
            assert_eq!(
                prompt,
                format!("{question} local server `svc-qwen` (lemonade, model-ref)? [y/N]: ")
            );
        }
    }

    #[test]
    fn a_no_at_the_prompt_runs_nothing_and_leaves_the_record_as_it_was() {
        let (_root, paths) = test_paths("services-terminal-no");
        let before = planted_service(&paths, "svc-qwen");
        for tool in ["stop_server", "restart_server"] {
            assert!(
                !service_action_approved(&paths, tool, "svc-qwen", false, || true, |_| Ok(false))
                    .unwrap()
            );
            // A no that went on to run the action would stop the recorded
            // server and rewrite the manifest.
            run_approved_service_action_with(
                &paths,
                tool,
                "svc-qwen",
                false,
                || true,
                |_| Ok(false),
            )
            .unwrap();
            assert_eq!(
                std::fs::read(paths.service_manifest_path("svc-qwen")).unwrap(),
                before,
                "{tool}"
            );
        }
    }

    #[test]
    fn an_id_that_is_not_a_safe_path_component_is_rejected_before_any_approval_step() {
        let (_root, paths) = test_paths("services-invalid-id");
        for id in ["../escape", "a/b", ""] {
            for yes in [false, true] {
                let error = service_action_approved(
                    &paths,
                    "stop_server",
                    id,
                    yes,
                    || panic!("an invalid id must not reach the terminal probe"),
                    never_asked,
                )
                .unwrap_err();
                assert!(
                    try_command(&error.to_string()).is_none(),
                    "an invalid id gets its validation error, not advice naming it: {error:#}"
                );
            }
        }
    }

    #[test]
    fn an_unknown_server_fails_before_the_question_is_asked() {
        let (_root, paths) = test_paths("services-terminal-unknown");
        let error =
            service_action_approved(&paths, "stop_server", "nope", false, || true, never_asked)
                .unwrap_err();
        assert!(
            error
                .downcast_ref::<rocm_core::service_record::ManagedServiceNotFound>()
                .is_some(),
            "{error:#}"
        );
    }
}
