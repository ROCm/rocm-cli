// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm services`: the command handler and the approval-gated stop/restart path.
//!
//! `ServicesCommand`, the clap enum `services` matches on, lives in
//! `cli/subcommands.rs` with the other subcommand enums.

use anyhow::{Result, bail};
use rocm_core::confirm::{ask_yes_no, interactive_terminal, require_yes_or_interactive_with};
use rocm_core::recovery_hint::advise;
use rocm_core::{AppPaths, ManagedServiceRecord};

use crate::ServicesCommand;
use crate::cli_audit::record_cli_audit_event;
use crate::cli_report::print_json;
use crate::service_control::{restart_internal_managed_service, stop_internal_managed_service};
use crate::service_hints::{
    self, service_action_command, service_action_past_tense, service_action_verb,
};
use crate::service_log_follow::follow_service_logs;
use crate::service_records::{
    prune_managed_service_records, remove_managed_service_record_with, service_prune_min_age_hours,
};
use crate::services_text::{
    ServiceStopReport, listed_services_for_json, read_managed_service_manifest,
    render_service_logs_text, render_service_restart_result, render_service_stop_result,
    render_service_stop_result_with_helper_note, render_services_text, validate_service_id,
};

pub(crate) fn services(command: Option<ServicesCommand>) -> Result<()> {
    let paths = AppPaths::discover()?;
    match command.unwrap_or(ServicesCommand::List {
        all: false,
        json: false,
    }) {
        ServicesCommand::List { all, json } => {
            if json {
                print_json(&listed_services_for_json(&paths, all)?)?;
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
        ask_yes_no,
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
    match tool {
        "stop_server" => {
            let report = stop_internal_managed_service(paths, service_id)?;
            print!("{}", finish_service_stop(paths, service_id, &report)?);
        }
        "restart_server" => {
            let record = restart_internal_managed_service(paths, service_id, None)?;
            print!("{}", finish_service_restart(paths, service_id, &record));
        }
        other => bail!("unsupported service tool `{other}`"),
    }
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
        "{question} local server `{service_id}` ({}, {})?",
        record.engine, record.model_ref
    ))
}

/// The text a completed `rocm services stop` prints, with its audit event. A
/// stop that could not confirm every recorded process gone is an error, not a
/// success with a caveat: the same verdict `rocmd`'s MCP `stop_server` reports
/// as `isError`, and a script chaining on the exit status must not move on as
/// if the service were down.
pub(crate) fn finish_service_stop(
    paths: &AppPaths,
    service_id: &str,
    report: &ServiceStopReport,
) -> Result<String> {
    if !report.stopped {
        record_cli_audit_event(
            paths,
            "service",
            "stop_server",
            "error",
            format!("stop of managed service {service_id} not confirmed"),
            Some(service_id),
        );
        bail!("{}", render_service_stop_result(report).trim_end());
    }
    // The background-helper note describes what is left running after a stop,
    // so it follows only a confirmed one; the unconfirmed report above already
    // says what was kept.
    let rendered = render_service_stop_result_with_helper_note(paths, report);
    record_cli_audit_event(
        paths,
        "service",
        "stop_server",
        "info",
        format!(
            "{} managed service {service_id}",
            service_action_past_tense("stop_server")
        ),
        Some(service_id),
    );
    Ok(rendered)
}

/// The text a completed `rocm services restart` prints, with its audit event.
pub(crate) fn finish_service_restart(
    paths: &AppPaths,
    service_id: &str,
    record: &ManagedServiceRecord,
) -> String {
    let rendered = render_service_restart_result(record);
    record_cli_audit_event(
        paths,
        "service",
        "restart_server",
        "info",
        format!(
            "{} managed service {service_id}",
            service_action_past_tense("restart_server")
        ),
        Some(service_id),
    );
    rendered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::test_paths;
    use rocm_core::ManagedServiceRecord;
    use rocm_core::confirm::yes_no_prompt;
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
    fn service_actions_require_yes_outside_a_terminal() {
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
    }

    /// Scenario `@id:serve-lemonade-simple-registered-direct-route` asserts the
    /// service id in the stop output, so a confirmed stop must print it.
    #[test]
    fn a_confirmed_stop_prints_the_service_its_status_and_the_processes_it_signalled() {
        let report = ServiceStopReport {
            signaled_pids: vec![1234, 5678],
            ..ServiceStopReport::confirmed_for_test("svc-qwen")
        };

        let rendered = render_service_stop_result(&report);

        assert_eq!(
            rendered,
            "Local server stopped\n  service: svc-qwen\n  status: stopped\n  stopped processes: 2\n"
        );
    }

    /// Each action reaches its own function. A keyless public-bind record tells
    /// them apart: a restart refuses it before stopping anything, where a stop
    /// goes ahead and settles it.
    #[test]
    fn each_service_action_runs_its_own_function_and_an_unknown_one_runs_none() {
        let (_root, paths) = test_paths("services-action-dispatch");
        paths.ensure().unwrap();
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-public",
            "lemonade",
            "model-ref",
            "canonical/model",
            "0.0.0.0",
            std::net::TcpListener::bind(("127.0.0.1", 0))
                .unwrap()
                .local_addr()
                .unwrap()
                .port(),
            "managed",
            999_999_999,
            None,
            None,
            None,
        );
        record.requires_api_key = false;
        record.write().unwrap();
        let run = |tool: &str| {
            run_approved_service_action_with(
                &paths,
                tool,
                "svc-public",
                true,
                || panic!("--yes must not probe for a terminal"),
                never_asked,
            )
        };

        let refused = run("restart_server").expect_err("a keyless public server is not restarted");
        assert!(
            format!("{refused:#}").contains("--allow-public-bind"),
            "{refused:#}"
        );
        // A stop leaves the moment it was asked for, settled, in the record.
        let (refused_record, _) = read_managed_service_manifest(&paths, "svc-public").unwrap();
        assert_eq!(
            refused_record.settled_stop_unix_ms, None,
            "the refusal came before anything was stopped"
        );

        run("stop_server").expect("a stop of a server whose process is gone confirms");
        let (stopped, _) = read_managed_service_manifest(&paths, "svc-public").unwrap();
        assert!(stopped.settled_stop_unix_ms.is_some(), "{stopped:?}");

        let unknown = run("frobnicate").expect_err("no such action");
        assert_eq!(unknown.to_string(), "unsupported service tool `frobnicate`");
    }

    #[test]
    fn a_restart_prints_the_service_its_status_and_its_endpoint() {
        let (_root, paths) = test_paths("services-restart-render");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-qwen",
            "lemonade",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            11435,
            "managed",
            999_999_999,
            None,
            None,
            None,
        );
        "ready".clone_into(&mut record.status);

        assert_eq!(
            render_service_restart_result(&record),
            "Local server restarted\n  service: svc-qwen\n  status: ready\n  endpoint: http://127.0.0.1:11435/v1\n"
        );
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
            // The question, then what `ask_yes_no` prints after every question: the
            // bytes the user sees are the ones this command always printed.
            assert_eq!(
                yes_no_prompt(&prompt),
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
