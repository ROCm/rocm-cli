// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm services`: the command handler (`services`), which dispatches the
//! `list`, `docs` (to `services_docs.rs`), `logs`, `stop`, `restart`,
//! `remove` and `prune` subcommands, and
//! `run_approved_service_action`, the approval-gated stop/restart path, with
//! `finish_service_action`, which renders its result and fails a stop that
//! could not confirm the server gone.
//!
//! Mechanically relocated from `main.rs` with no behavior change; see
//! `docs/architecture.md`. `ServicesCommand`, the clap enum it matches on,
//! lives in `cli/subcommands.rs`, re-exported through `cli.rs` with the rest of
//! the `Command`/`Cli` definition.
//! `main.rs`'s `dispatch()` calls `services` through the re-import
//! `use crate::services_cmd::services;`, and `advised_commands.rs`'s test
//! reaches `run_approved_service_action` as `super::run_approved_service_action`
//! through a test-only re-import in `main.rs`. Both are `pub(crate)` for those
//! callers.
//!
//! This module reads from `services_text.rs` (the status, logs and action-result
//! text), `service_control.rs` (the sandbox tool call), `service_records.rs`
//! (remove and prune) and `service_hints.rs` (the advice text), and records its
//! audit events through `cli_audit.rs`; none of those modules calls back into
//! this one outside tests (`service_control.rs`'s tests drive
//! `finish_service_action` directly).
//!
//! The cluster's one regression test lives in this module's own `mod tests`,
//! reaching the shared `test_paths` fixture through `crate::tests::`.

use anyhow::{Result, bail};
use rocm_core::AppPaths;
use rocm_core::recovery_hint::with_try;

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
    render_service_action_result, render_service_action_result_with_helper_note,
    render_service_logs_text, render_services_json, render_services_text, service_stop_unconfirmed,
    validate_service_id,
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
        ServicesCommand::Docs { service_id, port } => {
            crate::services_docs::run(&paths, service_id.as_deref(), port)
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
    validate_service_id(service_id)?;
    if !yes {
        bail!(with_try(
            format_args!(
                "{} local server `{service_id}` requires --yes.",
                service_action_verb(tool)
            ),
            &service_hints::service_action_hint(service_action_command(tool), service_id)
        ));
    }
    let sandbox_tool = sandbox_tool_arg_from_service_tool(tool)?;
    let result = run_internal_sandbox_tool(paths, sandbox_tool, Some(service_id.to_owned()), true)?;
    print!(
        "{}",
        finish_service_action(paths, tool, service_id, &result)?
    );
    Ok(())
}

/// The text a completed `rocm services <action> --yes` prints, with its audit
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

    #[test]
    fn service_actions_require_yes_and_render_sandbox_result() {
        let (_root, paths) = test_paths("services-action-approval");
        let error = run_approved_service_action(&paths, "stop_server", "svc-qwen", false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires --yes"));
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
}
