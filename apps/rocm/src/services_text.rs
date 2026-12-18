// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Local-server log rendering and the `rocm services` status/log surfaces,
//! plus the managed-service record reads and the `stop_server` answer shape the
//! stop and restart paths build on.
//!
//! The process-control cluster (stop, restart and the internal sandbox-tool
//! runner) lives in `service_control.rs`, and the `--follow` tail
//! (`follow_service_logs`, `FollowCursor`, `FollowFooter`) in
//! `service_log_follow.rs`. The log *views* here read a bounded tail
//! (`rocm_core::LogTail`), which is not what a `FollowCursor` does.
//!
//! This module owns: the CLI/TUI logs browser (`render_logs_text`,
//! `render_logs_browser_text`, `render_logs_browser_page_text`,
//! `render_logs_browser_page_text_with_options`, `logs_browser_total_pages`,
//! the `LogBrowserEntry` type, `collect_log_browser_entries`,
//! `filter_log_browser_entries`, `log_browser_source_label`,
//! `write_past_attempts_hint`), the `rocm services`/`rocm services logs`
//! status surfaces (`render_services_text`, `render_services_json`,
//! `render_service_logs_text`, `render_service_logs_text_with_options`,
//! `render_service_action_result`, `read_managed_service_manifest`,
//! `load_managed_service`), the internal `rocmd`-compatible
//! status surface (`render_internal_status_text`), the `stop_server` answer shape
//! (`internal_stop_server_value`, `service_stop_unconfirmed`) and its renderer
//! (`render_unconfirmed_service_stop`, `process_check_command`), plus
//! `validate_service_id`, `list_log_files`, `read_optional_tail_lines`, and the
//! CLI-lifecycle-log tail formatting helpers (`format_cli_lifecycle_tail_line`,
//! `lifecycle_event_label`, `humanize_log_label`, `lifecycle_field`,
//! `read_log_tail`).
//!
//! The `LogBrowserEntry` struct stays private to this module.
//!
//! `render_services_text` names a server's backend ROCm version on a
//! `backend ROCm:` line, read from the service record (the value the engine
//! published once when it reported the server ready), not queried live.
//!
//! `dispatch()` calls directly into this module at several points —
//! `render_internal_status_text`, `render_service_logs_text`,
//! `render_logs_browser_text`, and `render_logs_text` — re-imported via
//! `use crate::services_text::{...};`. `services_cmd.rs`'s `services()` calls
//! `render_services_text`, `render_services_json` and
//! `render_service_logs_text` through its own imports, its
//! `service_action_approved` reads `validate_service_id` and
//! `read_managed_service_manifest`, and its `finish_service_action` reads
//! `render_service_action_result`, `render_service_action_result_with_helper_note`
//! and `service_stop_unconfirmed`. `service_records.rs`
//! reads `validate_service_id` (in `service_record_artifacts` and
//! `remove_managed_service_record`) and
//! `load_managed_service` (in `remove_managed_service_record` and
//! `apply_service_prune_plan`).
//! `load_managed_service` is `pub(crate)` and read from `runtime_services.rs`
//! (reconciling live servers against a runtime activation), from
//! `service_control.rs` and from `managed_service_status.rs`'s own test module;
//! `read_managed_service_manifest` (also read from `services_cmd.rs`),
//! `internal_stop_server_value` and `process_check_command` are `pub(crate)` for
//! `service_control.rs` (the last one only for its tests); `load_managed_service` and
//! `render_service_logs_text` are also what `service_log_follow.rs` calls back
//! into this module for (the liveness re-read and the snapshot it prints before
//! the follow starts); `read_log_tail`, `render_logs_text`,
//! `render_logs_browser_text`, `render_services_text` and
//! `render_service_logs_text` are also `pub(crate)` and read from
//! `chat/mcp_bridge.rs`'s read-only command runner; `validate_service_id` is also
//! `pub(crate)` and read from `tool_policy.rs`'s service-tool validation,
//! `services_cmd.rs` and `service_records.rs`; `read_optional_tail_lines` and
//! `render_service_action_result` are also `pub(crate)` and read from
//! `service_launch.rs`'s managed-spawn/attach path. Every other item in this
//! list has no caller outside this module and stays private.
//!
//! The regression tests for what stays here live in this module's own
//! `mod tests`, reaching shared fixtures (`test_paths`) through `crate::tests::`.
//! The tests that drive the stop and restart paths live in `service_control.rs`
//! and the ones that drive the `--follow` tail in `service_log_follow.rs`;
//! `assert_no_retry_line` stays here as a `pub(crate)` helper because it checks
//! this module's unconfirmed-stop rendering and `service_launch.rs`'s tests read
//! it too. Two
//! tests that call `load_managed_service` only incidentally — their primary
//! subject is `runtime_services::pin_service_record_to_runtime`/
//! `restore_service_record_pin` and
//! `runtime_services::restart_service_onto_runtime_with`'s outcome
//! classification respectively — stay in `main.rs`'s shared `mod tests`
//! instead.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, ManagedServiceRecord};
use rocm_engine_protocol::DEFAULT_LOG_TAIL_LINES;

use crate::engine_ipc::fetch_service_devices;
use crate::managed_service_status::{
    load_managed_services, local_server_sidebar_status, managed_service_is_live,
    managed_service_sidebar_counts, refresh_managed_service_runtime_liveness,
};
use crate::service_hints::{self, service_action_past_tense};
use crate::shell_quote::shell_quote;
use crate::{SandboxToolArg, cli_lifecycle_log_path};

pub(crate) fn render_logs_text(paths: &AppPaths) -> String {
    render_logs_browser_text(paths, None)
}

pub(crate) fn render_logs_browser_text(paths: &AppPaths, query: Option<&str>) -> String {
    render_logs_browser_page_text(paths, query, 0, 24)
}

fn render_logs_browser_page_text(
    paths: &AppPaths,
    query: Option<&str>,
    page: usize,
    page_size: usize,
) -> String {
    render_logs_browser_page_text_with_options(paths, query, page, page_size, true)
}

fn render_logs_browser_page_text_with_options(
    paths: &AppPaths,
    query: Option<&str>,
    page: usize,
    page_size: usize,
    show_file_locations: bool,
) -> String {
    let mut output = String::new();
    let lifecycle_path = cli_lifecycle_log_path(paths);
    let action_dir = paths.data_dir.join("logs").join("cli");
    let screen_dir = paths.data_dir.join("logs").join("tui");
    let query = query.map(str::trim).filter(|value| !value.is_empty());
    let page_size = page_size.max(1);
    let _ = writeln!(output, "Logs");
    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "File locations: {}",
        if show_file_locations {
            "shown"
        } else {
            "hidden"
        }
    );
    if show_file_locations {
        let _ = writeln!(
            output,
            "  Folder: {}",
            paths.data_dir.join("logs").display()
        );
        let _ = writeln!(output, "  Activity log: {}", lifecycle_path.display());
        let _ = writeln!(output, "  Command logs: {}", action_dir.display());
        let _ = writeln!(output, "  Screen command logs: {}", screen_dir.display());
        let _ = writeln!(
            output,
            "  Audit events: {}",
            paths.audit_events_path().display()
        );
    } else {
        let _ = writeln!(output, "  Choose Show file locations to see exact paths.");
    }
    let action_logs = list_log_files(&action_dir, 12);
    let screen_logs = list_log_files(&screen_dir, 12);
    if show_file_locations {
        if action_logs.is_empty() && screen_logs.is_empty() {
            let _ = writeln!(output, "  Recent command files: none yet");
        } else {
            let _ = writeln!(output, "  Recent command files:");
            for log in action_logs {
                let display = log.strip_prefix(&action_dir).unwrap_or(&log);
                let _ = writeln!(output, "    cli/{}", display.display());
            }
            for log in screen_logs {
                let display = log.strip_prefix(&screen_dir).unwrap_or(&log);
                let _ = writeln!(output, "    screen/{}", display.display());
            }
        }
    }
    let _ = writeln!(output);
    if query.is_some() {
        let _ = writeln!(output, "Recent activity: filtered by search");
    } else {
        let recent = read_optional_log_tail(&lifecycle_path, 8, "CLI lifecycle log");
        if recent.newest_line_exceeds_the_read_bound() {
            let _ = writeln!(
                output,
                "Recent activity: none shown; {}",
                rocm_core::newest_line_exceeds_bound_notice()
            );
        } else if recent.lines.is_empty() {
            let _ = writeln!(output, "Recent activity: no activity yet");
        } else {
            let _ = writeln!(
                output,
                "Recent activity: last {} line(s)",
                recent.lines.len()
            );
            for line in recent.lines {
                let _ = writeln!(output, "  {}", format_cli_lifecycle_tail_line(&line));
            }
        }
    }

    let entries = collect_log_browser_entries(paths);
    let matching_entries = filter_log_browser_entries(&entries, query);
    let total_pages = logs_browser_total_pages(matching_entries.len(), page_size);
    let page = page.min(total_pages.saturating_sub(1));
    let start = page.saturating_mul(page_size);
    let end = start.saturating_add(page_size).min(matching_entries.len());
    let _ = writeln!(output);
    let _ = writeln!(output, "Matching lines");
    let _ = writeln!(output, "  Search: {}", query.unwrap_or("none"));
    let _ = writeln!(
        output,
        "  Lines: {} of {} recent line(s)",
        matching_entries.len(),
        entries.len()
    );
    let _ = writeln!(output, "  Page: {} of {}", page + 1, total_pages);
    if matching_entries.is_empty() {
        let _ = writeln!(output, "  Showing: 0 of 0");
    } else {
        let _ = writeln!(
            output,
            "  Showing: {}-{} of {}",
            start + 1,
            end,
            matching_entries.len()
        );
    }
    if entries.is_empty() {
        let _ = writeln!(output, "  No logs found yet.");
    } else if matching_entries.is_empty() {
        let _ = writeln!(output, "  No matching lines.");
    } else {
        let _ = writeln!(output, "  Lines:");
        for entry in matching_entries.into_iter().skip(start).take(page_size) {
            let _ = writeln!(
                output,
                "    {}: {}",
                log_browser_source_label(&entry.source, show_file_locations),
                entry.line
            );
        }
    }
    output
}

fn logs_browser_total_pages(item_count: usize, page_size: usize) -> usize {
    item_count.div_ceil(page_size).max(1)
}

#[derive(Debug, Clone)]
struct LogBrowserEntry {
    source: String,
    line: String,
}

fn collect_log_browser_entries(paths: &AppPaths) -> Vec<LogBrowserEntry> {
    let lifecycle_path = cli_lifecycle_log_path(paths);
    let mut entries = Vec::new();
    let lifecycle = read_optional_log_tail(&lifecycle_path, 8, "CLI lifecycle log");
    if lifecycle.newest_line_exceeds_the_read_bound() {
        // Not a lifecycle record, so it is not formatted as one.
        entries.push(LogBrowserEntry {
            source: "lifecycle".to_owned(),
            line: omitted_output_placeholder("CLI lifecycle log"),
        });
    }
    for line in lifecycle.lines {
        entries.push(LogBrowserEntry {
            source: "lifecycle".to_owned(),
            line: format_cli_lifecycle_tail_line(&line),
        });
    }

    let action_dir = paths.data_dir.join("logs").join("cli");
    for path in list_log_files(&action_dir, 12) {
        let display = path
            .strip_prefix(&action_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        for line in read_optional_tail_lines(&path, 12, "CLI action log") {
            entries.push(LogBrowserEntry {
                source: format!("action/{display}"),
                line,
            });
        }
    }

    let screen_dir = paths.data_dir.join("logs").join("tui");
    for path in list_log_files(&screen_dir, 12) {
        let display = path
            .strip_prefix(&screen_dir)
            .unwrap_or(&path)
            .display()
            .to_string();
        for line in read_optional_tail_lines(&path, 12, "screen command log") {
            entries.push(LogBrowserEntry {
                source: format!("screen/{display}"),
                line,
            });
        }
    }
    entries
}

fn filter_log_browser_entries<'a>(
    entries: &'a [LogBrowserEntry],
    query: Option<&str>,
) -> Vec<&'a LogBrowserEntry> {
    let Some(query) = query else {
        return entries.iter().collect();
    };
    let query = query.to_ascii_lowercase();
    entries
        .iter()
        .filter(|entry| {
            entry.source.to_ascii_lowercase().contains(&query)
                || entry.line.to_ascii_lowercase().contains(&query)
        })
        .collect()
}

fn log_browser_source_label(source: &str, show_file_locations: bool) -> String {
    if source == "lifecycle" {
        "recent activity".to_owned()
    } else if let Some(path) = source.strip_prefix("action/") {
        if show_file_locations {
            format!("command log {path}")
        } else {
            "command output".to_owned()
        }
    } else if let Some(path) = source.strip_prefix("screen/") {
        if show_file_locations {
            format!("screen command log {path}")
        } else {
            "screen command output".to_owned()
        }
    } else {
        source.to_owned()
    }
}

/// Tell the default (`!all`) view about local server records it is hiding.
///
/// The default view lists only live servers, so a host whose serves all failed
/// saw an empty list with no hint that anything was recorded. Name the command
/// that lists them, the one that reads a specific log (with a real id, so that
/// line can be pasted as-is), and the one that deletes them.
///
/// `prune` is named last and without qualification on purpose. Every record
/// carries an unrotated engine log, so on a host that has served real models
/// this block is pointing at the only thing on disk the user can get back — and
/// the other two lines only ever let them *look*. Nothing is said here about
/// how `prune` decides what to remove: that is its own command's output, and
/// its behaviour is under change on a sibling branch.
fn write_past_attempts_hint(output: &mut String, past_attempts: usize, newest_id: Option<&str>) {
    if past_attempts == 0 {
        return;
    }
    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "Past attempts: {past_attempts} local server record(s) that are no longer running."
    );
    let _ = writeln!(output, "  See them: rocm services list --all");
    if let Some(id) = newest_id {
        // Quoted like every other `rocm services … <id>` hint, so the line is
        // the argv it names even for an id that is not one inert word.
        let _ = writeln!(
            output,
            "  Read the newest: rocm services logs {}",
            shell_quote(id)
        );
    }
    let _ = writeln!(output, "  Reclaim the space: rocm services prune");
}

/// The `anthropic endpoint:` row of a service listing.
///
/// Only a service that reports `ready` is probed: the endpoint is published when
/// the engine first lists its model and is gone with the process, so for any
/// other status the answer would say nothing the status does not. The probe is
/// the same cheap `/v1/models` listing the OpenAI endpoint is judged by.
fn anthropic_endpoint_line(paths: &AppPaths, record: &ManagedServiceRecord, url: &str) -> String {
    let responding = record.status != "ready"
        || rocm_core::anthropic_endpoint_ready(
            url,
            Some(record.served_model_name()),
            crate::endpoint_keys::endpoint_api_key(paths, &record.service_id).as_deref(),
            Duration::from_millis(750),
        );
    format_anthropic_endpoint_line(url, responding)
}

fn format_anthropic_endpoint_line(url: &str, responding: bool) -> String {
    if responding {
        format!("  anthropic endpoint: {url}")
    } else {
        format!("  anthropic endpoint: {url} (not responding)")
    }
}

/// `rocm services list`, and `rocm chat`'s `services` command, which runs this
/// in process and renders the same text. Not the MCP tool of the same name,
/// which has its own renderer and no `device:` row.
///
/// **No longer a pure local read.** Since ROCMAI-550 it makes one live
/// `Healthcheck` RPC per *ready* service to fill the `device:` row, bounded in
/// aggregate by `engine_ipc::SERVICE_DEVICE_PROBE_BUDGET` — see that constant
/// for the ~18s worst case and for which `services` surface pays it. The chat
/// command pays it too, rather than show a device-less view of the same list.
pub(crate) fn render_services_text(paths: &AppPaths, all: bool) -> Result<String> {
    render_services_text_with_devices(paths, all, |ready| fetch_service_devices(paths, ready))
}

/// [`render_services_text`] with the live device probe injected.
///
/// Split out because the probe is the one thing a unit test cannot have: in
/// default CI it answers nothing, so deleting the `device:` row would stay
/// green outside the GPU lanes. The seam takes only the probe — which services
/// are offered to it and where the row lands stay in the shared body, so a
/// test can pin both.
fn render_services_text_with_devices(
    paths: &AppPaths,
    all: bool,
    probe_devices: impl FnOnce(Vec<(&str, &str)>) -> HashMap<String, String>,
) -> Result<String> {
    // Counts describe the WHOLE registry, not the rows this view keeps. The
    // default view hides records that are not live, and counting the filtered
    // list made the header say "none ready" on a host whose only local servers
    // had failed - the records were on disk and nothing mentioned them. Rows
    // stay filtered; only the header and the hint below see everything.
    let all_records = load_managed_services(paths)?;
    let counts = managed_service_sidebar_counts(&all_records);
    // `load_managed_services` sorts newest-first, so the first record that is
    // not live is the newest one - the id worth putting in a pasteable hint.
    let newest_past_attempt = all_records
        .iter()
        .find(|record| !managed_service_is_live(record))
        .map(|record| record.service_id.clone());
    let mut records = all_records
        .into_iter()
        .filter(|record| all || managed_service_is_live(record))
        .collect::<Vec<_>>();
    let mut output = String::new();
    let _ = writeln!(output, "Local Servers");
    let _ = writeln!(output);
    let _ = writeln!(output, "Status: {}", local_server_sidebar_status(&counts));
    let _ = writeln!(output);
    if records.is_empty() {
        let _ = if all {
            writeln!(output, "No local server records yet.")
        } else {
            writeln!(output, "No local servers are running.")
        };
        // Gated on the same condition as the hint, not just `!all`:
        // `write_past_attempts_hint` early-returns at zero, so a host that has
        // never served would otherwise gain a stray blank line here.
        if !all && counts.past_attempts > 0 {
            write_past_attempts_hint(
                &mut output,
                counts.past_attempts,
                newest_past_attempt.as_deref(),
            );
            let _ = writeln!(output);
        }
        let _ = writeln!(
            output,
            "Start one with `rocm serve <model> --managed`, or run `rocm` and choose Serve."
        );
        return Ok(output);
    }

    // Queried live from each engine's `Healthcheck` RPC, not persisted on the
    // record: a persisted value would go stale across a restart or backend
    // realignment, and the whole point is that this matches what the server
    // actually reports right now. (The `backend ROCm:` line below is the other
    // kind: a value the engine publishes once when it is ready, kept on the record.) Only asked of engines ready to answer, the
    // same gate `rocm serve`'s summary uses, and capped in aggregate by
    // `fetch_service_devices` so a long list (or one unresponsive server)
    // cannot turn what used to be a local-only render into a long wait.
    let devices = probe_devices(
        records
            .iter()
            .filter(|record| record.status == "ready")
            .map(|record| (record.service_id.as_str(), record.engine.as_str()))
            .collect(),
    );
    refresh_published_anthropic_endpoints(&mut records);

    let _ = writeln!(output, "Servers");
    for record in &records {
        let _ = writeln!(output, "- {}", record.service_id);
        let _ = writeln!(output, "  status: {}", record.status);
        let _ = writeln!(output, "  engine: {}", record.engine);
        if let Some(device) = devices.get(&record.service_id) {
            let _ = writeln!(output, "  device: {device}");
        }
        // Read from the record, unlike the device above: the engine publishes the
        // ROCm version of its backend once, when it reports the server ready, and the
        // record adopts it, so the line names what this server started on (a later
        // install does not change a server already running, and a restart publishes
        // its own). It is the same value `rocm serve` prints in its summary and the
        // dashboard shows.
        if let Some(version) = &record.backend_rocm_version {
            let _ = writeln!(output, "  backend ROCm: {version}");
        }
        let _ = writeln!(output, "  model: {}", record.model_ref);
        let _ = writeln!(output, "  endpoint: {}", record.endpoint_url);
        if let Some(anthropic) = &record.anthropic_endpoint_url {
            let _ = writeln!(
                output,
                "{}",
                anthropic_endpoint_line(paths, record, anthropic)
            );
        }
        let _ = writeln!(
            output,
            "  logs: rocm services logs {}",
            shell_quote(&record.service_id)
        );
        if matches!(
            record.status.as_str(),
            "ready" | "running" | "starting" | "recovering"
        ) {
            let _ = writeln!(
                output,
                "  stop: {}",
                service_hints::service_stop_hint(&record.service_id)
            );
        } else {
            let _ = writeln!(
                output,
                "  restart: {}",
                service_hints::service_action_hint("restart", &record.service_id)
            );
        }
    }
    // A host can have one server ready and three failed, so the populated
    // branch needs the hint just as much as the empty one.
    if !all {
        write_past_attempts_hint(
            &mut output,
            counts.past_attempts,
            newest_past_attempt.as_deref(),
        );
    }
    Ok(output)
}

/// Re-read each live record's published Anthropic endpoint from the engine
/// state file, after the device probe and before anything is printed.
///
/// [`render_services_text_with_devices`] snapshots every record once, up front,
/// via `load_managed_services`. That was a local read, so the snapshot was
/// effectively taken at print time. Since ROCMAI-550 the device probe sits
/// between the two and can spend seconds (up to
/// `engine_ipc::SERVICE_DEVICE_PROBE_BUDGET`) on live `Healthcheck` RPCs, and
/// the serving process publishes the Anthropic endpoint at roughly the moment
/// the engine first lists its model — the same moment the device probe starts
/// getting an answer. So the gap this PR opened is exactly the window in which
/// a freshly ready service renders with no `anthropic endpoint:` row, from a
/// snapshot that predates the publication.
///
/// `serve_cmd.rs`'s post-launch summary hit the same race and answers it with
/// `rocm_core::wait_for_published_anthropic_endpoint`; this is the same read,
/// with no wait. A wait is right there — that command has just launched the
/// server and is standing by for it — and wrong here: `rocm services list`
/// reports on whatever exists, and must not start blocking on a service that
/// has not published yet and may never. Reading once restores the timing the
/// listing had before the probe existed.
///
/// Gated on the same statuses as `ManagedServiceRecord::refresh_from_engine_state`,
/// which is what put the field on the snapshot in the first place: for anything
/// else the state file is a finished run's leftovers and the record's own value
/// is the one to keep.
fn refresh_published_anthropic_endpoints(records: &mut [ManagedServiceRecord]) {
    for record in records {
        if !matches!(
            record.status.as_str(),
            "starting" | "running" | "recovering" | "ready"
        ) {
            continue;
        }
        if let Some(url) = rocm_core::wait_for_published_anthropic_endpoint(
            &record.engine_state_path,
            Duration::ZERO,
        ) {
            record.anthropic_endpoint_url = Some(url);
        }
    }
}

/// The machine-readable counterpart to [`render_services_text`].
///
/// Applies the same liveness filter as the text form so `--json` and the table
/// agree on which services they consider current — the two must not disagree
/// about what is running. Emits the `ManagedServiceRecord`s verbatim rather than
/// a bespoke projection: `rocm remote` deserializes them back into the same type
/// on the other side of its control channel, so any field this dropped would be
/// a field the remote orchestration could never see.
pub(crate) fn render_services_json(paths: &AppPaths, all: bool) -> Result<String> {
    let records = load_managed_services(paths)?
        .into_iter()
        .filter(|record| all || managed_service_is_live(record))
        .collect::<Vec<_>>();
    let mut output = serde_json::to_string_pretty(&records)
        .context("failed to serialize the managed service records as JSON")?;
    output.push('\n');
    Ok(output)
}

pub(crate) fn render_service_logs_text(paths: &AppPaths, service_id: &str) -> Result<String> {
    render_service_logs_text_with_options(paths, service_id, true)
}

fn render_service_logs_text_with_options(
    paths: &AppPaths,
    service_id: &str,
    show_file_locations: bool,
) -> Result<String> {
    let record = load_managed_service(paths, service_id)?;
    let recent = read_optional_log_tail(&record.log_path, DEFAULT_LOG_TAIL_LINES, "service log");

    let mut output = String::new();
    let _ = writeln!(output, "Service Log");
    let _ = writeln!(output);
    let _ = writeln!(output, "Service: {}", record.service_id);
    let _ = writeln!(output, "Engine: {}", record.engine);
    let _ = writeln!(output, "Status: {}", record.status);
    let _ = writeln!(output, "Endpoint: {}", record.endpoint_url);
    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "File locations: {}",
        if show_file_locations {
            "shown"
        } else {
            "hidden"
        }
    );
    if show_file_locations {
        let _ = writeln!(output, "  Details file: {}", record.manifest_path.display());
        let _ = writeln!(output, "  Log file: {}", record.log_path.display());
    } else {
        let _ = writeln!(output, "  Choose Show file locations to see exact paths.");
    }
    let _ = writeln!(output);
    if recent.newest_line_exceeds_the_read_bound() {
        let _ = writeln!(
            output,
            "Recent output: none shown; {}",
            rocm_core::newest_line_exceeds_bound_notice()
        );
    } else if recent.lines.is_empty() {
        let _ = writeln!(output, "Recent output: no output yet");
    } else {
        let _ = writeln!(output, "Recent output: last {} line(s)", recent.lines.len());
        for line in recent.lines {
            let _ = writeln!(output, "  {line}");
        }
    }
    Ok(output)
}

/// [`render_service_action_result`], plus — for a stop — the note about the
/// background automation helper when it outlives the stopped service.
pub(crate) fn render_service_action_result_with_helper_note(
    paths: &AppPaths,
    tool: &str,
    value: &serde_json::Value,
) -> String {
    let mut text = render_service_action_result(tool, value);
    if tool == "stop_server"
        && let Some(note) = crate::background_helper::background_helper_note(paths)
    {
        let _ = writeln!(text, "  note: {}", note.text);
    }
    text
}

pub(crate) fn render_service_action_result(tool: &str, value: &serde_json::Value) -> String {
    let output = value.get("output").unwrap_or(value);
    if tool == "stop_server" && service_stop_unconfirmed(value) {
        return render_unconfirmed_service_stop(output);
    }
    let action = service_action_past_tense(tool);
    // Restart nests the record under `service`; the in-process stop report
    // ([`stop_internal_managed_service`]) is itself the record's summary, with
    // `service_id` and `status` directly on `result`.
    let service = output
        .get("service")
        .or_else(|| {
            output
                .get("result")
                .and_then(|result| result.get("service"))
        })
        .or_else(|| {
            output
                .get("result")
                .filter(|result| result.get("service_id").is_some())
        });
    let mut text = String::new();
    let _ = writeln!(text, "Local server {action}");
    if let Some(service) = service {
        if let Some(service_id) = service
            .get("service_id")
            .and_then(serde_json::Value::as_str)
        {
            let _ = writeln!(text, "  service: {service_id}");
        }
        if let Some(status) = service.get("status").and_then(serde_json::Value::as_str) {
            let _ = writeln!(text, "  status: {status}");
        }
        if let Some(endpoint) = service
            .get("endpoint_url")
            .and_then(serde_json::Value::as_str)
        {
            let _ = writeln!(text, "  endpoint: {endpoint}");
        }
    }
    if let Some(result) = output.get("result")
        && let Some(count) = result
            .get("signaled_pids")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len)
    {
        let _ = writeln!(text, "  stopped processes: {count}");
    }
    text
}

/// A `stop_server` answer whose stop could not confirm that every recorded
/// process is gone. The stop kept the record's processes, its stop request and
/// any endpoint key (see `stop_internal_managed_service_confirmed_with` in
/// `service_control.rs`), so this says so instead of claiming a stop, with a
/// line for each reason it found:
///
/// - a process that was signalled and that, or a process under it, outlived
///   the deadline (`timed_out`);
/// - a process that is gone, with the separate kill of the processes under it
///   not completed (`descendants_unconfirmed`, Windows): this stop saw the
///   recorded process exit, so it does not say anything outlived a deadline, but
///   one of the processes under it may still be running;
/// - a recorded process that exited by itself before the processes under it
///   could be taken down (`exited_before_tree_kill`, Windows), with no other
///   recorded process confirmed gone to vouch for what was under it: nothing
///   was signalled, and one of them may still be running;
/// - a process that was not signalled because its identity could not be
///   verified (`unverified`), with how to look at it. There are two routes to
///   it: a recorded start-time that can no longer be read back from a running
///   process, and, on Windows, a PID that cannot be queried at all. It may have
///   exited meanwhile: the identity read can fail because the process is going
///   away;
/// - the record changed while the stop ran, typically because a restart
///   recorded new processes, so the stop's verdict says nothing about what the
///   record names now.
///
/// It names no command to run the stop again, like `rocmd`'s MCP answer: a
/// second stop cannot be relied on to finish the job. When the recorded
/// process is gone and only a process under it survived, the second stop finds
/// the recorded one gone and confirms without reaching the survivor.
fn render_unconfirmed_service_stop(output: &serde_json::Value) -> String {
    let result = output.get("result");
    let service_id = result
        .and_then(|result| result.get("service_id"))
        .and_then(serde_json::Value::as_str);
    let outcomes = result
        .and_then(|result| result.get("pid_outcomes"))
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let with_outcome = |label: &str| -> Vec<(u64, &str)> {
        outcomes
            .iter()
            .filter(|entry| entry.get("outcome").and_then(serde_json::Value::as_str) == Some(label))
            .filter_map(|entry| {
                Some((
                    entry.get("pid").and_then(serde_json::Value::as_u64)?,
                    entry
                        .get("role")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("process"),
                ))
            })
            .collect()
    };
    let timed_out = with_outcome(rocm_core::TerminationOutcome::TimedOut.as_str());
    let descendants_unconfirmed =
        with_outcome(rocm_core::TerminationOutcome::DescendantsUnconfirmed.as_str());
    let exited_before_tree_kill =
        with_outcome(rocm_core::TerminationOutcome::ExitedBeforeTreeKill.as_str());
    let unverified = with_outcome(rocm_core::TerminationOutcome::Unverified.as_str());

    let mut text = String::new();
    let _ = writeln!(text, "Local server stop not confirmed");
    if let Some(service_id) = service_id {
        let _ = writeln!(text, "  service: {service_id}");
    }
    // No `status:` line: a record the liveness refresh already read as
    // `stopped` keeps that status through a stop that confirmed nothing, so
    // printing it here would contradict the header.
    if let Some(count) = result
        .and_then(|result| result.get("signaled_pids"))
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
    {
        let _ = writeln!(text, "  signaled processes: {count}");
    }
    for (pid, role) in &timed_out {
        let _ = writeln!(
            text,
            "  still running: process {pid} ({role}) or a process under it did not exit after it was signaled"
        );
    }
    for (pid, role) in &descendants_unconfirmed {
        let _ = writeln!(
            text,
            "  not confirmed: process {pid} ({role}) exited, but a process under it may still be running, because taking the processes under it down did not complete; rocm does not keep this warning, so a later stop or listing will find the process gone and report the stop confirmed"
        );
    }
    for (pid, role) in &exited_before_tree_kill {
        let _ = writeln!(
            text,
            "  not confirmed: process {pid} ({role}) was already gone when the processes under it were to be taken down, and nothing else the server recorded vouches for them, so one of them may still be running; rocm does not keep this warning, so a later stop or listing will find the process gone and report the stop confirmed"
        );
    }
    for (pid, role) in &unverified {
        let _ = writeln!(
            text,
            "  not signaled: process {pid} ({role}) could not be verified as this server's; it may still be running"
        );
    }
    let record_changed = result
        .and_then(|result| result.get("record_changed"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if record_changed {
        let _ = writeln!(
            text,
            "  note: the record changed while the stop ran, so it may now name processes this stop did not handle"
        );
    }
    if result
        .and_then(|result| result.get("engine_stop_unconfirmed"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        let why = result
            .and_then(|result| result.pointer("/engine_stop/error"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("it did not answer");
        let _ = writeln!(text, "  not confirmed: the engine's own stop failed: {why}");
    }
    let endpoint_key_kept = result
        .and_then(|result| result.get("endpoint_key_kept"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if endpoint_key_kept {
        let _ = writeln!(
            text,
            "  kept: the server record, which still names its processes, and its endpoint key, which the server may still be enforcing"
        );
    } else {
        let _ = writeln!(
            text,
            "  kept: the server record, which still names its processes"
        );
    }
    for (pid, _) in &unverified {
        let _ = writeln!(
            text,
            "  check: `{}` shows whether process {pid} is still running; stop it yourself only if it belongs to this server",
            process_check_command(*pid)
        );
    }
    if record_changed {
        let _ = writeln!(
            text,
            "  check: `rocm services` lists what the record names now"
        );
    }
    text
}

/// A stock OS command that shows whether `pid` is running, for a process a
/// stop left alone because it could not verify it. Not a `rocm` command: the
/// CLI deliberately does not act on that process, so the user decides.
///
/// Linux and Windows can both produce that outcome, by two routes. On both, a
/// recorded start-time that can no longer be read back from a running process
/// (`rocm_core::process_start_ticks` records one on both). On Windows also, a PID
/// that cannot be queried at all, such as a live process this one may not open,
/// which reads as unverifiable with or without a recorded token. So the command
/// is the one the host has: `ps` on Linux, `tasklist` on Windows.
pub(crate) fn process_check_command(pid: u64) -> String {
    process_check_command_for(cfg!(windows), pid)
}

/// [`process_check_command`] for a chosen platform, so a test reads both forms
/// on every host.
fn process_check_command_for(windows: bool, pid: u64) -> String {
    if windows {
        format!("tasklist /FI \"PID eq {pid}\"")
    } else {
        format!("ps -p {pid} -o pid,args")
    }
}

/// A managed service's record exactly as it is on disk, without the engine-state
/// and liveness refresh [`load_managed_service`] applies (and may persist).
pub(crate) fn read_managed_service_manifest(
    paths: &AppPaths,
    service_id: &str,
) -> Result<(ManagedServiceRecord, PathBuf)> {
    validate_service_id(service_id)?;
    let manifest_path = paths.service_manifest_path(service_id);
    let mut record = ManagedServiceRecord::read_manifest(paths, service_id)?;
    record.normalize_paths_for_host();
    Ok((record, manifest_path))
}

pub(crate) fn load_managed_service(
    paths: &AppPaths,
    service_id: &str,
) -> Result<ManagedServiceRecord> {
    let (mut record, manifest_path) = read_managed_service_manifest(paths, service_id)?;
    let refreshed_from_engine = record.refresh_from_engine_state().unwrap_or(false);
    let refreshed_liveness = refresh_managed_service_runtime_liveness(paths, &mut record);
    if refreshed_from_engine || refreshed_liveness {
        let _ = record.write();
    }
    if record.service_id != service_id {
        bail!(
            "managed service manifest {} contains service_id `{}`, expected `{service_id}`",
            manifest_path.display(),
            record.service_id
        );
    }
    Ok(record)
}

pub(crate) fn render_internal_status_text(paths: &AppPaths) -> Result<String> {
    let services = load_managed_services(paths)?;
    let mut output = String::new();
    let _ = writeln!(output, "rocmd status");
    let _ = writeln!(output, "  config dir: {}", paths.config_dir.display());
    let _ = writeln!(output, "  data dir: {}", paths.data_dir.display());
    let _ = writeln!(
        output,
        "  policy: built into rocm; no separate rocmd binary is required"
    );
    let _ = writeln!(output, "  services: {}", services.len());
    Ok(output)
}

/// Whether a `stop_internal_managed_service` report (see `service_control.rs`)
/// confirms that every recorded process is gone. A report without the verdict
/// counts as unconfirmed, so a missing field can never read as a completed
/// stop. Same rule as `rocmd`'s `stop_report_confirmed`.
fn stop_report_confirmed(report: &serde_json::Value) -> bool {
    report.get("stopped").and_then(serde_json::Value::as_bool) == Some(true)
}

/// The `stop_server` sandbox tool's answer for a stop report: `stopped` only
/// when the stop confirmed it, `stop_unconfirmed` otherwise — the same status
/// `rocmd`'s `stop_server` tool reports, taken from the same verdict that
/// decided what the stop wrote to the record.
pub(crate) fn internal_stop_server_value(report: serde_json::Value) -> serde_json::Value {
    let status = if stop_report_confirmed(&report) {
        "stopped"
    } else {
        "stop_unconfirmed"
    };
    serde_json::json!({
        "tool": SandboxToolArg::StopServer.as_cli_value(),
        "status": status,
        "mutating": true,
        "result": report,
    })
}

/// Whether a `stop_server` tool answer reports a stop it could not confirm.
pub(crate) fn service_stop_unconfirmed(value: &serde_json::Value) -> bool {
    let output = value.get("output").unwrap_or(value);
    output.get("status").and_then(serde_json::Value::as_str) == Some("stop_unconfirmed")
}

pub(crate) fn validate_service_id(service_id: &str) -> Result<()> {
    // Single source of truth for what makes an id safe as a filesystem path
    // component (rejects empty, path separators, `..`, control chars).
    rocm_core::ServiceId::new(service_id)?;
    Ok(())
}

fn list_log_files(dir: &Path, limit: usize) -> Vec<PathBuf> {
    if limit == 0 || !dir.is_dir() {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|value| value.to_str()) == Some("log"))
        .collect::<Vec<_>>();
    paths.sort();
    paths.into_iter().take(limit).collect()
}

/// The last `limit` lines of a log that may not exist. A log that has content
/// but none of it fits the read budget comes back as one
/// [`omitted_output_placeholder`] line, like a read error comes back as one
/// `<failed to read ...>` line, so a caller that lists the lines never takes a
/// log with content for an empty one. A missing or empty log is an empty list.
pub(crate) fn read_optional_tail_lines(path: &Path, limit: usize, label: &str) -> Vec<String> {
    let tail = read_optional_log_tail(path, limit, label);
    if tail.newest_line_exceeds_the_read_bound() {
        vec![omitted_output_placeholder(label)]
    } else {
        tail.lines
    }
}

/// The line that stands in for a log whose newest line is longer than the
/// budget a log view reads, so nothing of it could be shown.
fn omitted_output_placeholder(label: &str) -> String {
    format!(
        "<no output shown from {label}: {}>",
        rocm_core::newest_line_exceeds_bound_notice()
    )
}

/// [`read_optional_tail_lines`], keeping what the byte budget left unread so
/// a caller that describes an empty result can tell an empty log from one
/// whose newest line is too long to show.
pub(crate) fn read_optional_log_tail(path: &Path, limit: usize, label: &str) -> rocm_core::LogTail {
    if !path.is_file() {
        return rocm_core::LogTail::default();
    }
    match read_log_tail(path, limit, label) {
        Ok(tail) => tail,
        Err(error) => rocm_core::LogTail {
            lines: vec![format!("<failed to read {label}: {error}>")],
            skipped_bytes: 0,
        },
    }
}

fn format_cli_lifecycle_tail_line(line: &str) -> String {
    let level = lifecycle_field(line, "level").unwrap_or("info");
    let category = lifecycle_field(line, "category").unwrap_or("cli");
    let action = lifecycle_field(line, "action").unwrap_or("event");
    let message = line
        .split_once(" message=")
        .map_or(line, |(_, message)| message)
        .trim();
    let label = lifecycle_event_label(category, action);
    if level == "info" {
        format!("{label}: {message}")
    } else {
        format!("{label} ({level}): {message}")
    }
}

fn lifecycle_event_label(category: &str, action: &str) -> String {
    match action {
        "runtime_activate" => "Runtime changed".to_owned(),
        "runtime_import" | "runtime_adopt" => "Runtime added".to_owned(),
        "runtime_uninstall" => "Runtime removed".to_owned(),
        "runtime_update" | "update_apply" | "update_check" => "Update check".to_owned(),
        "install_sdk" | "install_driver" => "Install".to_owned(),
        "engine_install" | "engine_switch" => "Engine changed".to_owned(),
        "service_start" | "service_stop" | "service_restart" | "serve" => {
            "Service event".to_owned()
        }
        "automation" | "watcher" => "Automation".to_owned(),
        "event" => humanize_log_label(category),
        other => humanize_log_label(other),
    }
}

fn humanize_log_label(value: &str) -> String {
    let mut words = value
        .split(['_', '-', '/'])
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>();
    if words.is_empty() {
        return "Activity".to_owned();
    }
    let first = words.remove(0);
    let mut output = String::new();
    let mut chars = first.chars();
    if let Some(ch) = chars.next() {
        output.extend(ch.to_uppercase());
        output.push_str(chars.as_str());
    }
    for word in words {
        output.push(' ');
        output.push_str(word);
    }
    output
}

fn lifecycle_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|part| part.strip_prefix(&prefix))
        .filter(|value| !value.is_empty())
}

/// The last `limit` lines of a log, read through the shared bounded tail
/// routine, with what the byte budget left unread; `label` names the log in the
/// error ("service log", "CLI action log").
pub(crate) fn read_log_tail(path: &Path, limit: usize, label: &str) -> Result<rocm_core::LogTail> {
    rocm_core::tail_log_decoded(
        path,
        limit,
        rocm_core::LOG_VIEW_MAX_TAIL_READ,
        rocm_core::LogDecode::PLAIN,
    )
    .with_context(|| format!("failed to read {label} {}", path.display()))
}
#[cfg(test)]
pub(crate) mod tests {
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::providers;
    use crate::service_control::run_internal_sandbox_tool;
    use crate::test_support::TestRoot;
    use crate::tests::test_paths;

    /// The lines of [`read_log_tail`], for the tests that only look at those.
    fn read_tail_lines(path: &Path, limit: usize, label: &str) -> Result<Vec<String>> {
        Ok(read_log_tail(path, limit, label)?.lines)
    }

    /// A log holding `bytes`, in a root the caller holds while it reads it.
    fn tail_fixture(name: &str, bytes: &[u8]) -> Result<(TestRoot, PathBuf)> {
        let (root, _paths) = test_paths(name);
        let path = root.join("service.log");
        fs::write(&path, bytes)?;
        Ok((root, path))
    }

    /// 5 MiB: a marked first line, 5120 lines of 1 KiB, a marked last line.
    fn large_log_with_head_marker() -> Vec<u8> {
        let mut bytes = b"HEAD-MARKER\n".to_vec();
        let filler = format!("{}\n", "x".repeat(1023));
        for _ in 0..5120 {
            bytes.extend_from_slice(filler.as_bytes());
        }
        bytes.extend_from_slice(b"TAIL-MARKER\n");
        bytes
    }

    #[test]
    fn read_tail_lines_a_large_file_is_read_through_a_bounded_window() -> Result<()> {
        // A line far outside the tail window is not returned however large the
        // limit: the log is not streamed whole.
        let (_log_root, log) = tail_fixture("services-tail-large", &large_log_with_head_marker())?;

        let lines = read_tail_lines(&log, 10_000, "service log")?;
        fs::remove_file(&log)?;

        assert!(!lines.iter().any(|line| line == "HEAD-MARKER"));
        assert_eq!(lines.last().map(String::as_str), Some("TAIL-MARKER"));
        assert!(lines.len() < 5122, "got {} lines", lines.len());
        assert!(lines.len() > 3500, "the window holds about 4 MiB of lines");
        Ok(())
    }

    #[test]
    fn read_tail_lines_shows_a_sixteen_bit_log_as_lossy_text_instead_of_failing() -> Result<()> {
        // Service logs are the child's own bytes, read as UTF-8; a UTF-16 log
        // is not detected here (only the ComfyUI log view does that), but it no
        // longer aborts the view.
        let mut bytes = vec![0xff, 0xfe];
        for unit in "[INFO] one\r\n".encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let (_log_root, log) = tail_fixture("services-tail-utf16", &bytes)?;

        let lines = read_tail_lines(&log, 5, "service log")?;

        assert!(
            lines[0].starts_with("\u{FFFD}\u{FFFD}["),
            "the byte order mark is replaced, the rest kept: {lines:?}"
        );
        Ok(())
    }

    #[test]
    fn read_tail_lines_keeps_ansi_colour_codes() -> Result<()> {
        let (_log_root, log) = tail_fixture("services-tail-ansi", b"\x1b[32mgreen\x1b[0m done\n")?;

        assert_eq!(
            read_tail_lines(&log, 5, "service log")?,
            vec!["\u{1b}[32mgreen\u{1b}[0m done"]
        );
        Ok(())
    }

    #[test]
    fn read_tail_lines_decodes_invalid_eight_bit_text_lossily() -> Result<()> {
        let (_log_root, log) = tail_fixture("services-tail-invalid", b"ok\nbad\xffbyte\nlast\n")?;

        let expected = vec![
            "ok".to_owned(),
            "bad\u{FFFD}byte".to_owned(),
            "last".to_owned(),
        ];
        assert_eq!(read_tail_lines(&log, 5, "service log")?, expected);
        // The optional reader shows the same lines, not a failure placeholder.
        assert_eq!(read_optional_tail_lines(&log, 5, "service log"), expected);
        Ok(())
    }

    #[test]
    fn read_tail_lines_missing_file_is_a_labelled_error_naming_the_path() {
        let (root, _paths) = test_paths("services-tail-missing");
        let missing = root.join("absent.log");

        let error =
            read_tail_lines(&missing, 5, "service log").expect_err("a missing log must not read");

        assert_eq!(
            error.to_string(),
            format!("failed to read service log {}", missing.display())
        );
        assert!(
            format!("{error:#}").contains(&format!("failed to open {}", missing.display())),
            "the cause names the failing step: {error:#}"
        );
        // read_optional_tail_lines guards on is_file first and stays quiet.
        assert!(read_optional_tail_lines(&missing, 5, "service log").is_empty());
    }

    #[test]
    fn read_tail_lines_limit_zero_returns_nothing_without_opening_the_file() {
        let (root, _paths) = test_paths("services-tail-zero");

        let lines = read_tail_lines(&root.join("absent.log"), 0, "service log")
            .expect("limit 0 returns before the file is opened");

        assert!(lines.is_empty());
    }

    #[test]
    fn read_tail_lines_returns_every_line_when_fewer_than_the_limit() -> Result<()> {
        let (_log_root, log) = tail_fixture("services-tail-few", b"a\nb\n")?;

        assert_eq!(read_tail_lines(&log, 50, "service log")?, vec!["a", "b"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_keeps_a_final_line_without_a_trailing_newline() -> Result<()> {
        let (_log_root, log) = tail_fixture("services-tail-no-newline", b"a\nb\nc")?;

        assert_eq!(read_tail_lines(&log, 2, "service log")?, vec!["b", "c"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_strips_crlf_line_endings() -> Result<()> {
        let (_log_root, log) = tail_fixture("services-tail-crlf", b"a\r\nb\r\n")?;

        assert_eq!(read_tail_lines(&log, 5, "service log")?, vec!["a", "b"]);
        Ok(())
    }

    #[test]
    fn render_logs_text_preserves_directory_summary() {
        let (_root, paths) = test_paths("logs-summary");
        let rendered = render_logs_text(&paths);

        assert!(rendered.contains("Logs"));
        assert!(rendered.contains("File locations: shown"));
        assert!(rendered.contains(&format!(
            "  Folder: {}",
            paths.data_dir.join("logs").display()
        )));
        assert!(rendered.contains(&format!(
            "  Activity log: {}",
            cli_lifecycle_log_path(&paths).display()
        )));
        assert!(rendered.contains("  Command logs:"));
        assert!(rendered.contains("  Screen command logs:"));
        assert!(rendered.contains(&format!(
            "  Audit events: {}",
            paths.audit_events_path().display()
        )));
        assert!(rendered.contains("  Recent command files: none yet"));
        assert!(rendered.contains("Recent activity: no activity yet"));
        assert!(rendered.contains("Matching lines"));
        assert!(rendered.contains("  Search: none"));
        assert!(rendered.contains("  No logs found yet."));
    }

    #[test]
    fn render_logs_text_lists_action_logs_and_recent_lifecycle_tail() -> Result<()> {
        let (root, paths) = test_paths("logs-navigation");
        fs::create_dir_all(paths.data_dir.join("logs").join("cli"))?;
        fs::write(
            cli_lifecycle_log_path(&paths),
            (0..10).fold(String::new(), |mut acc, index| {
                let _ = writeln!(
                    acc,
                    "{index} level=info category=runtime action=install_sdk message=event-{index}"
                );
                acc
            }),
        )?;
        fs::write(
            paths
                .data_dir
                .join("logs")
                .join("cli")
                .join("runtime-install_sdk.log"),
            "install event\n",
        )?;
        fs::write(
            paths
                .data_dir
                .join("logs")
                .join("cli")
                .join("update-update_check.log"),
            "update event\n",
        )?;

        let rendered = render_logs_text(&paths);

        assert!(rendered.contains("  Recent command files:"));
        assert!(rendered.contains("runtime-install_sdk.log"));
        assert!(rendered.contains("update-update_check.log"));
        assert!(rendered.contains("Recent activity: last 8 line(s)"));
        assert!(!rendered.contains("event-0"));
        assert!(!rendered.contains("event-1"));
        assert!(rendered.contains("Install: event-2"));
        assert!(rendered.contains("event-2"));
        assert!(rendered.contains("event-9"));
        assert!(rendered.contains("  Lines: 10 of 10 recent line(s)"));
        assert!(rendered.contains("    command log runtime-install_sdk.log: install event"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn render_logs_text_lists_screen_command_logs() -> Result<()> {
        let (root, paths) = test_paths("logs-screen-command");
        let screen_dir = paths.data_dir.join("logs").join("tui");
        fs::create_dir_all(&screen_dir)?;
        let screen_log = screen_dir.join("12345-install-the-rock-sdk.log");
        fs::write(
            &screen_log,
            "title: Install TheRock SDK\n\
             recent_live_output:\n\
             Output: resolving torch wheels\n\
             command_output:\n\
             stdout:\n\
             resolved torch\n",
        )?;

        let rendered = render_logs_text(&paths);

        assert!(rendered.contains("  Screen command logs:"));
        assert!(rendered.contains("screen/12345-install-the-rock-sdk.log"));
        assert!(rendered.contains("screen command log 12345-install-the-rock-sdk.log"));
        assert!(rendered.contains("Output: resolving torch wheels"));
        assert!(rendered.contains("  Lines: 6 of 6 recent line(s)"));
        let filtered = render_logs_browser_text(&paths, Some("torch wheels"));
        assert!(filtered.contains("Search: torch wheels"));
        assert!(filtered.contains("Output: resolving torch wheels"));
        assert!(filtered.contains("screen command log 12345-install-the-rock-sdk.log"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn render_logs_browser_text_filters_lifecycle_and_action_logs() -> Result<()> {
        let (root, paths) = test_paths("logs-browser-search");
        fs::create_dir_all(paths.data_dir.join("logs").join("cli"))?;
        fs::write(
            cli_lifecycle_log_path(&paths),
            "1 level=info category=runtime action=install_sdk message=installed sdk\n\
             2 level=info category=service action=serve message=server ready\n",
        )?;
        fs::write(
            paths
                .data_dir
                .join("logs")
                .join("cli")
                .join("service-serve.log"),
            "server ready\nmodel warmed\n",
        )?;

        let rendered = render_logs_browser_text(&paths, Some("server"));

        assert!(rendered.contains("  Search: server"));
        assert!(rendered.contains("  Lines: 2 of 4 recent line(s)"));
        assert!(rendered.contains("    recent activity: Service event: server ready"));
        assert!(rendered.contains("    command log service-serve.log: server ready"));
        assert!(!rendered.contains("installed sdk"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn render_logs_browser_page_text_paginates_matching_lines() -> Result<()> {
        let (root, paths) = test_paths("logs-browser-pages");
        let action_dir = paths.data_dir.join("logs").join("cli");
        fs::create_dir_all(&action_dir)?;
        fs::write(action_dir.join("a.log"), "alpha-1\nalpha-2\nalpha-3\n")?;
        fs::write(action_dir.join("b.log"), "alpha-4\nalpha-5\nalpha-6\n")?;

        let rendered = render_logs_browser_page_text(&paths, Some("alpha"), 1, 4);

        assert!(rendered.contains("  Page: 2 of 2"));
        assert!(rendered.contains("  Showing: 5-6 of 6"));
        assert!(!rendered.contains("alpha-1"));
        assert!(rendered.contains("alpha-5"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn cli_lifecycle_tail_lines_render_compactly() {
        let rendered = format_cli_lifecycle_tail_line(
            "42 level=error category=runtime action=install_sdk service_id=<none> message=line one",
        );

        assert_eq!(rendered, "Install (error): line one");
    }

    /// `logs`, `stop` and `restart` for an id with no record all fail with the
    /// shared not-found error alone — one plain line, no OS cause under it.
    /// `remove` and `rocm logs --service` reach the same `load_managed_service`.
    #[test]
    fn service_commands_report_an_unknown_id_without_an_os_cause() -> Result<()> {
        let (root, paths) = test_paths("service-unknown-id");
        paths.ensure()?;
        let expected = "No local server named `nope`. See `rocm services list --all`.";
        let errors = [
            render_service_logs_text(&paths, "nope").map(drop),
            run_internal_sandbox_tool(
                &paths,
                SandboxToolArg::StopServer,
                Some("nope".to_owned()),
                true,
            )
            .map(drop),
            run_internal_sandbox_tool(
                &paths,
                SandboxToolArg::RestartServer,
                Some("nope".to_owned()),
                true,
            )
            .map(drop),
        ];
        for error in errors {
            let error = error.expect_err("no record exists for `nope`");
            assert!(
                error
                    .downcast_ref::<rocm_core::ManagedServiceNotFound>()
                    .is_some(),
                "{error:?}"
            );
            // anyhow appends a backtrace when RUST_BACKTRACE is set, as CI does.
            let rendered = format!("{error:?}");
            assert_eq!(
                rocm_core::recovery_hint::without_backtrace(&rendered),
                expected
            );
        }
        assert!(!paths.service_manifest_path("nope").exists());
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn render_service_logs_text_tails_manifest_log() -> Result<()> {
        let (root, paths) = test_paths("service-logs");
        paths.ensure()?;

        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc_qwen35_primary",
            "vllm",
            "qwen3.5",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11435,
            "managed",
            std::process::id(),
            Some("therock-release".to_owned()),
            None,
            Some("gpu_preferred".to_owned()),
        );
        record.status = "ready".to_owned();
        record.write()?;

        let mut log = String::new();
        for index in 1..=90 {
            let _ = writeln!(log, "entry-{index:03}");
        }
        fs::write(&record.log_path, log)?;

        let rendered = render_service_logs_text(&paths, "svc_qwen35_primary")?;
        assert!(rendered.contains("Service Log"));
        assert!(rendered.contains("Service: svc_qwen35_primary"));
        assert!(rendered.contains("Engine: vllm"));
        assert!(rendered.contains("Status: starting"));
        assert!(rendered.contains("File locations: shown"));
        assert!(rendered.contains(&format!(
            "  Details file: {}",
            record.manifest_path.display()
        )));
        assert!(rendered.contains(&format!("  Log file: {}", record.log_path.display())));
        assert!(!rendered.contains("entry-010"));
        assert!(rendered.contains("entry-011"));
        assert!(rendered.contains("entry-090"));

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// What `rocm services logs` prints for a service whose log holds `bytes`
    /// (or has no file when `None`), with the log's size on disk, so a message
    /// is asserted together with the state it describes.
    fn render_service_log_with(name: &str, bytes: Option<&[u8]>) -> Result<(String, Option<u64>)> {
        let (root, paths) = test_paths(name);
        paths.ensure()?;
        let record = ManagedServiceRecord::new(
            &paths,
            "svc_tail_notice",
            "vllm",
            "qwen3.5",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11435,
            "managed",
            std::process::id(),
            Some("therock-release".to_owned()),
            None,
            Some("gpu_preferred".to_owned()),
        );
        record.write()?;
        let size = match bytes {
            Some(bytes) => {
                fs::write(&record.log_path, bytes)?;
                Some(fs::metadata(&record.log_path)?.len())
            }
            None => None,
        };
        let rendered = render_service_logs_text(&paths, "svc_tail_notice")?;
        let _ = fs::remove_dir_all(root);
        Ok((rendered, size))
    }

    #[test]
    fn service_logs_say_no_output_only_for_an_empty_log_and_name_the_bound_otherwise() -> Result<()>
    {
        let bound = rocm_core::LOG_VIEW_MAX_TAIL_READ;
        assert_eq!(
            bound,
            4 * 1024 * 1024,
            "the notice below names this many MiB"
        );
        let notice =
            "Recent output: none shown; the newest line is longer than the 4 MiB a log view reads";
        let over_the_bound = usize::try_from(bound)? + 1024;

        // No log file and an empty one: nothing was written, and it says so.
        let (rendered, size) = render_service_log_with("service-logs-none", None)?;
        assert_eq!(size, None);
        assert!(
            rendered.contains("Recent output: no output yet"),
            "{rendered}"
        );
        let (rendered, size) = render_service_log_with("service-logs-empty", Some(b""))?;
        assert_eq!(size, Some(0));
        assert!(
            rendered.contains("Recent output: no output yet"),
            "{rendered}"
        );

        // One line longer than the bound, with and without a final newline:
        // the file has content, so "no output yet" would be false.
        let one_line = "x".repeat(over_the_bound).into_bytes();
        let mut with_newline = one_line.clone();
        with_newline.push(b'\n');
        for (name, bytes) in [
            ("service-logs-long-line", one_line),
            ("service-logs-long-line-newline", with_newline),
        ] {
            let (rendered, size) = render_service_log_with(name, Some(&bytes))?;
            assert!(size.is_some_and(|size| size > bound), "{name}: {size:?}");
            assert!(rendered.contains(notice), "{name}: {rendered}");
            assert!(!rendered.contains("no output yet"), "{name}: {rendered}");
            assert!(!rendered.contains("last 0 line(s)"), "{name}: {rendered}");
        }

        // A big log whose newest lines are short is shown, not described.
        let (rendered, size) =
            render_service_log_with("service-logs-big", Some(&large_log_with_head_marker()))?;
        assert!(size.is_some_and(|size| size > bound));
        assert!(rendered.contains("TAIL-MARKER"), "{rendered}");
        assert!(!rendered.contains(notice), "{rendered}");
        Ok(())
    }

    /// One newline-terminated line longer than the budget a log view reads.
    fn line_longer_than_the_read_bound() -> Result<Vec<u8>> {
        let mut bytes = vec![b'x'; usize::try_from(rocm_core::LOG_VIEW_MAX_TAIL_READ)? + 1024];
        bytes.push(b'\n');
        Ok(bytes)
    }

    #[test]
    fn read_optional_tail_lines_names_a_log_it_could_not_show_instead_of_returning_nothing()
    -> Result<()> {
        let (_over_root, over) = tail_fixture(
            "services-optional-over",
            &line_longer_than_the_read_bound()?,
        )?;
        let (_empty_root, empty) = tail_fixture("services-optional-empty", b"")?;

        assert_eq!(
            read_optional_tail_lines(&over, 5, "CLI action log"),
            vec![
                "<no output shown from CLI action log: the newest line is longer than the 4 MiB a log view reads>"
            ]
        );
        // An empty log has nothing to show and stays an empty list.
        assert!(read_optional_tail_lines(&empty, 5, "CLI action log").is_empty());
        Ok(())
    }

    #[test]
    fn the_logs_browser_does_not_call_a_log_with_an_oversized_line_absent() -> Result<()> {
        let over = line_longer_than_the_read_bound()?;
        // Each log holds the one oversized line and nothing else, in turn.
        for (name, relative) in [
            ("logs-over-action", "logs/cli/probe-action.log"),
            ("logs-over-screen", "logs/tui/probe-screen.log"),
        ] {
            let (root, paths) = test_paths(name);
            let path = paths.data_dir.join(relative);
            fs::create_dir_all(path.parent().expect("a log has a directory"))?;
            fs::write(&path, &over)?;

            let rendered = render_logs_text(&paths);
            let _ = fs::remove_dir_all(root);

            let label = if relative.contains("cli") {
                "CLI action log"
            } else {
                "screen command log"
            };
            assert!(
                !rendered.contains("No logs found yet."),
                "{name}: {rendered}"
            );
            assert!(
                rendered.contains("  Lines: 1 of 1 recent line(s)"),
                "{name}: {rendered}"
            );
            assert!(
                rendered.contains(&format!(
                    "<no output shown from {label}: the newest line is longer than the 4 MiB a log view reads>"
                )),
                "{name}: {rendered}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_recent_activity_summary_does_not_call_an_oversized_lifecycle_entry_no_activity()
    -> Result<()> {
        let (root, paths) = test_paths("logs-over-lifecycle");
        let lifecycle = cli_lifecycle_log_path(&paths);
        fs::create_dir_all(lifecycle.parent().expect("a log has a directory"))?;
        fs::write(&lifecycle, line_longer_than_the_read_bound()?)?;

        let rendered = render_logs_text(&paths);
        let _ = fs::remove_dir_all(root);

        assert!(!rendered.contains("no activity yet"), "{rendered}");
        assert!(
            rendered.contains("  Lines: 1 of 1 recent line(s)"),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "Recent activity: none shown; the newest line is longer than the 4 MiB a log view reads"
            ),
            "{rendered}"
        );
        assert!(!rendered.contains("No logs found yet."), "{rendered}");
        Ok(())
    }

    #[test]
    fn a_startup_failure_detail_does_not_call_a_log_with_an_oversized_line_empty() -> Result<()> {
        let (_over_root, over) =
            tail_fixture("startup-detail-over", &line_longer_than_the_read_bound()?)?;
        let (_empty_root, empty) = tail_fixture("startup-detail-empty", b"")?;

        let detail =
            crate::service_launch::managed_engine_startup_failure_detail(" with status 1", &over);
        assert!(
            detail.ends_with(
                "recent startup log output:\n<no output shown from service log: the newest line is longer than the 4 MiB a log view reads>"
            ),
            "{detail}"
        );
        // A log that really is empty still gets the short form.
        let detail =
            crate::service_launch::managed_engine_startup_failure_detail(" with status 1", &empty);
        assert_eq!(
            detail,
            format!(
                "managed engine exited immediately with status 1; inspect {}",
                empty.display()
            )
        );
        Ok(())
    }

    #[test]
    fn anthropic_endpoint_row_says_when_the_endpoint_is_not_responding() {
        assert_eq!(
            format_anthropic_endpoint_line("http://127.0.0.1:41000", true),
            "  anthropic endpoint: http://127.0.0.1:41000"
        );
        assert_eq!(
            format_anthropic_endpoint_line("http://127.0.0.1:41000", false),
            "  anthropic endpoint: http://127.0.0.1:41000 (not responding)"
        );
    }

    #[test]
    fn services_listing_shows_the_published_anthropic_endpoint_without_probing_a_stopped_service()
    -> Result<()> {
        let (_guard, paths) = test_paths("services-anthropic-row");
        let mut record = crate::tests::plant_service_record(&paths, "svc-anthropic", "stopped", 0)?;
        record.anthropic_endpoint_url = Some("http://127.0.0.1:1".to_owned());
        record.anthropic_endpoint_mode = Some("proxy".to_owned());
        record.write()?;

        let rendered = render_services_text(&paths, true)?;

        assert!(
            rendered.contains("\n  anthropic endpoint: http://127.0.0.1:1\n"),
            "{rendered}"
        );
        Ok(())
    }

    #[test]
    fn render_services_text_lists_live_services_by_default_and_all_on_request() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (root, paths) = test_paths("services-list");
        paths.ensure()?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let ready_port = listener.local_addr()?.port();
        // The ready service is listed and then asked to complete a request:
        // readiness is not granted on the model listing alone.
        let server = thread::spawn(move || -> Result<()> {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2)))?;
                let mut request = [0_u8; 512];
                let read = stream.read(&mut request)?;
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#
                } else {
                    r#"{"data":[{"id":"Qwen/Qwen3.5"}]}"#
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
            }
            Ok(())
        });
        let current_pid = std::process::id();

        for (service_id, status, port) in [
            ("svc-ready", "ready", ready_port),
            ("svc-starting", "starting", 11436_u16),
            ("svc-failed", "failed", 11437_u16),
        ] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                current_pid,
                Some("therock-release".to_owned()),
                None,
                Some("gpu_required".to_owned()),
            );
            record.status = status.to_owned();
            record.write()?;
        }

        let rendered = render_services_text(&paths, false)?;
        server
            .join()
            .expect("fake models server should not panic")?;
        let all = render_services_text(&paths, true)?;
        let _ = fs::remove_dir_all(root);

        assert!(rendered.contains("Local Servers"));
        // The header counts the whole registry, so the hidden `failed` record
        // is admitted to rather than silently dropped from the default view.
        assert!(
            rendered.contains("Status: 1 ready, 1 starting, 1 not running"),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("Past attempts: 1 local server record(s) that are no longer running."),
            "{rendered}"
        );
        assert!(
            rendered.contains("  Read the newest: rocm services logs svc-failed"),
            "{rendered}"
        );
        assert!(rendered.contains("- svc-ready"));
        assert!(rendered.contains("  stop: rocm services stop svc-ready --yes"));
        // No real engine state file backs this record, so the engine's own
        // Healthcheck reports `device: "unknown"` - not more informative than
        // omitting the line, so it must not appear.
        assert!(!rendered.contains("device:"), "{rendered}");
        assert!(!rendered.contains("- svc-failed"));
        assert!(all.contains("- svc-failed"));
        assert!(all.contains("  restart: rocm services restart svc-failed --yes"));
        assert!(!rendered.contains("running servers"));
        Ok(())
    }

    /// The version reaches the dashboard through the manifest file alone, so loading
    /// a ready service whose engine has published one writes it back to disk, and the
    /// copy a reader of the manifest sees names it. Without this the summary and the
    /// list would show the version (they refresh in memory) and the dashboard never.
    #[test]
    fn loading_a_service_persists_the_backend_rocm_version_its_engine_published() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (root, paths) = test_paths("services-load-persists-backend-rocm");
        paths.ensure()?;
        // A serving endpoint and an already-verified record, so the liveness half of
        // the load has nothing to change and a write can only come from the adoption.
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(2)))?;
            let mut request = [0_u8; 512];
            let _ = stream.read(&mut request)?;
            let body = r#"{"data":[{"id":"Qwen/Qwen3.5"}]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )?;
            Ok(())
        });
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-persist",
            "lemonade",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            port,
            "managed",
            std::process::id(),
            Some("therock-release".to_owned()),
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "ready".to_owned();
        record.inference_verified_at_unix_ms = Some(1);
        record.write()?;
        if let Some(parent) = record.engine_state_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(
            &record.engine_state_path,
            serde_json::to_vec(&serde_json::json!({
                "status": "ready",
                rocm_core::BACKEND_ROCM_VERSION_STATE_KEY: "7.13.0",
            }))?,
        )?;
        assert_eq!(
            read_managed_service_manifest(&paths, "svc-persist")?
                .0
                .backend_rocm_version,
            None,
            "premise: the manifest names no version before the service is loaded"
        );

        let loaded = load_managed_service(&paths, "svc-persist")?;
        server
            .join()
            .expect("fake models server should not panic")?;
        let on_disk = read_managed_service_manifest(&paths, "svc-persist")?.0;
        let _ = fs::remove_dir_all(root);

        assert_eq!(loaded.status, "ready", "premise: the service stayed ready");
        assert_eq!(loaded.backend_rocm_version.as_deref(), Some("7.13.0"));
        assert_eq!(on_disk.backend_rocm_version.as_deref(), Some("7.13.0"));
        Ok(())
    }

    /// A backend that fell back to another ROCm version is named in the list, with the
    /// service that runs on it and no other.
    #[test]
    fn render_services_text_shows_the_backend_rocm_version_a_launch_recorded() -> Result<()> {
        let (root, paths) = test_paths("services-list-backend-rocm");
        paths.ensure()?;
        let current_pid = std::process::id();
        for (service_id, port, version) in [
            ("svc-fell-back", 11441_u16, Some("7.13.0")),
            ("svc-plain", 11442_u16, None),
        ] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "lemonade",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                current_pid,
                Some("therock-release".to_owned()),
                None,
                Some("gpu_required".to_owned()),
            );
            record.backend_rocm_version = version.map(str::to_owned);
            record.write()?;
        }

        let rendered = render_services_text_with_devices(&paths, false, |_| HashMap::new())?;
        let _ = fs::remove_dir_all(root);

        let fell_back = rendered
            .split("\n- ")
            .find(|block| block.starts_with("svc-fell-back"))
            .expect("the service that fell back is listed");
        assert!(
            fell_back.contains("  engine: lemonade\n  backend ROCm: 7.13.0\n  model: "),
            "the backend version belongs with the engine, above the model:\n{rendered}"
        );
        assert_eq!(
            rendered.matches("  backend ROCm: ").count(),
            1,
            "only the service that recorded a version gets a row:\n{rendered}"
        );
        Ok(())
    }

    /// The *positive* half of the `device:` row, which nothing in default CI
    /// could assert before: it needs a running engine to answer a `Healthcheck`,
    /// and this suite has none, so the row rendered nowhere and deleting the
    /// `if let` that writes it stayed green off the GPU lanes.
    ///
    /// Three things are pinned here, all of which a plausible edit could undo
    /// while the rest of the suite stayed green: that only `ready` services are
    /// probed at all (a `starting` server has nothing to report and probing it
    /// would spend the shared budget on a certain miss), that a device that
    /// *is* known reaches the output, and that it lands between `engine:` and
    /// `model:` rather than merely appearing somewhere in the text.
    #[test]
    fn render_services_text_shows_the_device_a_ready_engine_reports() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (root, paths) = test_paths("services-list-device");
        paths.ensure()?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let ready_port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2)))?;
                let mut request = [0_u8; 512];
                let read = stream.read(&mut request)?;
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#
                } else {
                    r#"{"data":[{"id":"Qwen/Qwen3.5"}]}"#
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
            }
            Ok(())
        });
        let current_pid = std::process::id();
        for (service_id, status, port) in [
            ("svc-ready", "ready", ready_port),
            ("svc-starting", "starting", 11438_u16),
        ] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                current_pid,
                Some("therock-release".to_owned()),
                None,
                Some("gpu_required".to_owned()),
            );
            record.status = status.to_owned();
            record.write()?;
        }

        let mut offered: Vec<(String, String)> = Vec::new();
        let rendered = render_services_text_with_devices(&paths, false, |ready| {
            offered = ready
                .iter()
                .map(|(id, engine)| ((*id).to_owned(), (*engine).to_owned()))
                .collect();
            HashMap::from([(
                "svc-ready".to_owned(),
                "rocm gpu 0 (AMD Instinct MI300X)".to_owned(),
            )])
        })?;
        server
            .join()
            .expect("fake models server should not panic")?;
        let _ = fs::remove_dir_all(root);

        assert_eq!(
            offered,
            [("svc-ready".to_owned(), "vllm".to_owned())],
            "only a service ready to answer may be probed"
        );
        assert!(
            rendered.contains("  device: rocm gpu 0 (AMD Instinct MI300X)\n"),
            "the device the engine reported must reach the list:\n{rendered}"
        );
        assert!(
            rendered
                .contains("  engine: vllm\n  device: rocm gpu 0 (AMD Instinct MI300X)\n  model: "),
            "the device belongs with the engine that selected it, above the \
             model:\n{rendered}"
        );
        // The service the probe said nothing about keeps no row of its own.
        assert_eq!(
            rendered.matches("  device: ").count(),
            1,
            "only the service with a reported device gets a row:\n{rendered}"
        );
        Ok(())
    }

    /// The `anthropic endpoint:` row must survive the device probe's gap.
    ///
    /// `render_services_text_with_devices` snapshots every record once, up
    /// front. That used to be a local read taken effectively at print time;
    /// since the device probe went in between, the snapshot can be seconds old
    /// by the time a row is written. The serving process publishes the
    /// Anthropic endpoint to the engine state file at about the moment the
    /// engine first lists its model — the same moment the probe starts getting
    /// an answer — so that gap is precisely the window in which a freshly
    /// ready service renders with no `anthropic endpoint:` row at all.
    ///
    /// The probe closure here *is* that window: it publishes the endpoint
    /// while it runs. Rendering from the pre-probe snapshot therefore shows no
    /// row and this test fails; only a re-read after the probe passes it. The
    /// fixture cannot be "the endpoint is simply on the record", which the
    /// stopped-service test above already covers and which passes either way.
    #[test]
    fn services_listing_shows_an_anthropic_endpoint_published_while_the_probe_ran() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (root, paths) = test_paths("services-anthropic-after-probe");
        paths.ensure()?;
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let ready_port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2)))?;
                let mut request = [0_u8; 512];
                let read = stream.read(&mut request)?;
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#
                } else {
                    r#"{"data":[{"id":"Qwen/Qwen3.5"}]}"#
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
            }
            Ok(())
        });
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-anthropic-late",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            ready_port,
            "managed",
            std::process::id(),
            Some("therock-release".to_owned()),
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "ready".to_owned();
        record.write()?;
        // Nothing is published when the snapshot is taken: no state file exists,
        // so `refresh_from_engine_state` has nothing to adopt.
        assert!(!record.engine_state_path.exists());
        let state_path = record.engine_state_path;

        let rendered = render_services_text_with_devices(&paths, false, |_ready| {
            // What the serving process does while the probe is in flight.
            if let Some(parent) = state_path.parent() {
                fs::create_dir_all(parent).expect("engine state dir");
            }
            fs::write(
                &state_path,
                r#"{"status": "ready", "anthropic_endpoint_url": "http://127.0.0.1:1", "anthropic_endpoint_mode": "proxy"}"#,
            )
            .expect("publish the anthropic endpoint mid-probe");
            HashMap::new()
        })?;
        server
            .join()
            .expect("fake models server should not panic")?;
        let _ = fs::remove_dir_all(root);

        // Port 1 is closed, so the row says "(not responding)". What is pinned
        // is that the row exists and names the published URL — the five Strix
        // Halo scenarios that regressed look for exactly this prefix.
        assert!(
            rendered.contains("  anthropic endpoint: http://127.0.0.1:1"),
            "an endpoint published during the device probe must still reach the \
             row, not be lost to the pre-probe snapshot:\n{rendered}"
        );
        Ok(())
    }

    /// The default view lists only live servers. The counts used to be taken
    /// from that already-filtered list, so a host whose local servers had all
    /// failed was told "none ready" and shown an empty list - the records were
    /// on disk, unmentioned, and nothing on screen said how to reach them.
    /// Counts now come from the unfiltered registry; the rows stay filtered.
    #[test]
    fn render_services_text_surfaces_records_the_default_view_hides() -> Result<()> {
        let (root, paths) = test_paths("services-past-attempts-only");
        paths.ensure()?;
        // Not live, so `refresh_managed_service_runtime_liveness` returns before
        // any endpoint probe or pid check: no network, no timing dependence.
        for (service_id, created_at) in [("svc-older", 1_000_u128), ("svc-newest", 2_000_u128)] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                11500,
                "managed",
                999_999_999,
                None,
                None,
                None,
            );
            record.status = "failed".to_owned();
            record.created_at_unix_ms = created_at;
            record.write()?;
        }

        let rendered = render_services_text(&paths, false)?;
        let all = render_services_text(&paths, true)?;
        let _ = fs::remove_dir_all(root);

        assert!(rendered.contains("Status: 2 not running"), "{rendered}");
        assert!(!rendered.contains("none ready"), "{rendered}");
        assert!(
            rendered.contains("No local servers are running."),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("Past attempts: 2 local server record(s) that are no longer running."),
            "{rendered}"
        );
        assert!(
            rendered.contains("  See them: rocm services list --all"),
            "{rendered}"
        );
        // A real id, newest first, so the line can be pasted as-is.
        assert!(
            rendered.contains("  Read the newest: rocm services logs svc-newest"),
            "{rendered}"
        );
        // The other two lines only let the user look. Each record keeps an
        // unrotated engine log, so `prune` is the only line here that gets any
        // of that space back - without it the block is a dead end on exactly
        // the host that needs it most.
        assert!(
            rendered.contains("  Reclaim the space: rocm services prune"),
            "{rendered}"
        );
        // The `--all` header is fixed by the same change; it lists the rows, so
        // it does not repeat the pointer.
        assert!(all.contains("Status: 2 not running"), "{all}");
        assert!(all.contains("- svc-newest"), "{all}");
        assert!(!all.contains("Past attempts:"), "{all}");
        Ok(())
    }

    /// Both `rocm services logs <id>` lines the list prints — the per-row
    /// `logs:` line and the default view's "Read the newest" pointer — are
    /// commands a user is told to paste, so each must split back to exactly
    /// that argv whatever the id holds. Mutation: interpolating the id bare in
    /// either line fails this.
    #[test]
    fn render_services_text_logs_hints_denote_the_argv_they_name() -> Result<()> {
        let service_id = "svc 'a b'";
        let (root, paths) = test_paths("services-logs-hint-awkward-id");
        paths.ensure()?;
        // Not live, so no endpoint probe or pid check runs.
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11500,
            "managed",
            999_999_999,
            None,
            None,
            None,
        );
        record.status = "failed".to_owned();
        record.write()?;

        let default_view = render_services_text(&paths, false);
        let all_view = render_services_text(&paths, true);
        let _ = fs::remove_dir_all(root);
        let (default_view, all_view) = (default_view?, all_view?);

        let expected = Some(
            ["rocm", "services", "logs", service_id]
                .map(str::to_owned)
                .to_vec(),
        );
        let newest = default_view
            .lines()
            .find_map(|line| line.strip_prefix("  Read the newest: "))
            .expect("the default view points at the newest past attempt");
        assert_eq!(shlex::split(newest), expected, "{default_view}");
        let row = all_view
            .lines()
            .find_map(|line| line.strip_prefix("  logs: "))
            .expect("the --all view lists the record with its logs command");
        assert_eq!(shlex::split(row), expected, "{all_view}");
        Ok(())
    }

    /// The host this change is NOT meant to touch: nothing has ever been served,
    /// so there is no record to point at and the output must read exactly as it
    /// did before. Every other test here plants at least one record, so without
    /// this one the zero case has no coverage at all - and it is the case the
    /// hint's separator regressed, by printing a blank line the old output never
    /// had between "No local servers are running." and the next line.
    #[test]
    fn render_services_text_leaves_a_host_that_never_served_untouched() -> Result<()> {
        let (root, paths) = test_paths("services-never-served");
        paths.ensure()?;

        let rendered = render_services_text(&paths, false)?;
        let _ = fs::remove_dir_all(root);

        assert_eq!(
            rendered,
            "Local Servers\n\
             \n\
             Status: none ready\n\
             \n\
             No local servers are running.\n\
             Start one with `rocm serve <model> --managed`, or run `rocm` and choose Serve.\n",
            "{rendered}"
        );
        Ok(())
    }

    /// A host can have one server running and several that failed, so the
    /// populated branch of the default view needs the same pointer as the empty
    /// one - the failed records are hidden there too.
    #[test]
    fn render_services_text_points_at_past_attempts_beside_a_live_server() -> Result<()> {
        let (root, paths) = test_paths("services-past-attempts-mixed");
        paths.ensure()?;
        let current_pid = std::process::id();
        // `starting` skips the endpoint probe and this process is a
        // guaranteed-live pid, so the record stays live without any network.
        let mut live = ManagedServiceRecord::new(
            &paths,
            "svc-live",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11501,
            "managed",
            current_pid,
            None,
            None,
            None,
        );
        live.status = "starting".to_owned();
        live.engine_pid = Some(current_pid);
        live.created_at_unix_ms = 3_000;
        live.write()?;
        for (service_id, created_at) in [
            ("svc-failed-older", 1_000_u128),
            ("svc-failed-newest", 2_000_u128),
        ] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                11502,
                "managed",
                999_999_999,
                None,
                None,
                None,
            );
            record.status = "failed".to_owned();
            record.created_at_unix_ms = created_at;
            record.write()?;
        }

        let rendered = render_services_text(&paths, false)?;
        let _ = fs::remove_dir_all(root);

        assert!(
            rendered.contains("Status: 1 starting, 2 not running"),
            "{rendered}"
        );
        // Rows stay filtered: only the live server is listed.
        assert!(rendered.contains("- svc-live"), "{rendered}");
        assert!(!rendered.contains("- svc-failed-newest"), "{rendered}");
        assert!(
            rendered
                .contains("Past attempts: 2 local server record(s) that are no longer running."),
            "{rendered}"
        );
        assert!(
            rendered.contains("  See them: rocm services list --all"),
            "{rendered}"
        );
        assert!(
            rendered.contains("  Read the newest: rocm services logs svc-failed-newest"),
            "{rendered}"
        );
        Ok(())
    }

    /// What `rocm services list --json` leaves out while a value is unknown is what
    /// its `--help` and the README say it leaves out. The keys come from one list in
    /// `rocm-core`, which a test there holds equal to the record's own skip rules;
    /// this one holds the real output, the help text and the README paragraph to it.
    #[test]
    fn services_json_leaves_out_the_keys_the_help_and_the_readme_name() -> Result<()> {
        let flat = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");

        let (root, paths) = test_paths("services-json-omitted");
        paths.ensure()?;
        ManagedServiceRecord::new(
            &paths,
            "svc-omitted",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11442,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        )
        .write()?;
        let output = render_services_json(&paths, true)?;
        let _ = fs::remove_dir_all(root);

        let listed: serde_json::Value = serde_json::from_str(&output)?;
        let record = listed
            .get(0)
            .and_then(serde_json::Value::as_object)
            .expect("one record is listed");
        for key in rocm_core::SERVICE_RECORD_KEYS_OMITTED_WHEN_UNKNOWN {
            assert!(
                !record.contains_key(key),
                "`{key}` is left out of a record that has no value for it:\n{output}"
            );
        }

        // The help and the README both say "six keys": a list of another length
        // has to change that sentence with it.
        assert_eq!(rocm_core::SERVICE_RECORD_KEYS_OMITTED_WHEN_UNKNOWN.len(), 6);

        let mut cli = crate::cli_command();
        let help = cli
            .find_subcommand_mut("services")
            .and_then(|services| services.find_subcommand_mut("list"))
            .expect("services list subcommand")
            .render_long_help()
            .to_string();
        let help = flat(&help);

        let readme = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md"))?;
        let paragraph = readme
            .split("\n\n")
            .find(|paragraph| paragraph.starts_with("`rocm services list --json` prints"))
            .map(flat)
            .expect("the README paragraph on `rocm services list --json`");

        for key in rocm_core::SERVICE_RECORD_KEYS_OMITTED_WHEN_UNKNOWN {
            assert!(help.contains(&format!("`{key}`")), "help names `{key}`");
            assert!(
                paragraph.contains(&format!("`{key}`")),
                "the README paragraph names `{key}`"
            );
        }
        for text in [&help, &paragraph] {
            assert!(text.contains("six keys"), "{text}");
        }
        Ok(())
    }

    /// The help and the README say a listing can be what writes
    /// `settled_stop_unix_ms` (a requested stop is confirmed by whichever of the
    /// stop, a listing, `rocm dash` or the daemon sees the processes gone first)
    /// and that `relaunch_started_unix_ms` belongs to `rocm services restart`
    /// alone. This drives the listing: a record carrying a stop request and naming
    /// no process gets the stamp in the output and on disk, and no relaunch stamp.
    /// The text naming the keys is `services_json_leaves_out_the_keys_the_help_and_the_readme_name`'s.
    #[test]
    fn a_listing_confirms_a_requested_stop_and_never_stamps_a_relaunch() -> Result<()> {
        let (root, paths) = test_paths("services-json-settles-stop");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-stop-requested",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11443,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        "stopped".clone_into(&mut record.status);
        record.clear_recorded_processes();
        record.stop_requested_unix_ms = Some(1234);
        record.write()?;
        assert!(record.settled_stop_unix_ms.is_none(), "premise");

        let output = render_services_json(&paths, true)?;
        let on_disk = ManagedServiceRecord::read_manifest(&paths, "svc-stop-requested")?;
        let _ = fs::remove_dir_all(root);

        let listed: serde_json::Value = serde_json::from_str(&output)?;
        let listed = listed.get(0).expect("the record is listed");
        assert_eq!(
            listed.get("settled_stop_unix_ms"),
            Some(&serde_json::json!(1234)),
            "the listing carries the stamp of the stop it confirmed:\n{output}"
        );
        assert!(
            listed
                .get("stop_requested_unix_ms")
                .is_some_and(serde_json::Value::is_null),
            "the request itself is consumed:\n{output}"
        );
        assert!(
            listed.get("relaunch_started_unix_ms").is_none(),
            "only a restart stamps a relaunch:\n{output}"
        );
        assert_eq!(
            on_disk.settled_stop_unix_ms,
            Some(1234),
            "the listing persisted what it confirmed"
        );
        Ok(())
    }

    #[test]
    fn services_json_round_trips_and_applies_the_same_liveness_filter_as_the_table() -> Result<()> {
        // This JSON is a contract, not a convenience: `rocm remote` parses it
        // back over its control channel to learn which service a remote serve
        // just started. Two things have to hold — every record survives the
        // round trip, and `--json` agrees with the table about what is live. If
        // they disagreed, the remote orchestration would act on a different set
        // of services than the operator sees.
        let (root, paths) = test_paths("services-json");
        paths.ensure()?;
        let current_pid = std::process::id();
        for (service_id, status, port) in [
            ("svc-live", "starting", 11440_u16),
            ("svc-past", "failed", 11441_u16),
        ] {
            let mut record = ManagedServiceRecord::new(
                &paths,
                service_id,
                "vllm",
                "qwen",
                "Qwen/Qwen3.5",
                "127.0.0.1",
                port,
                "managed",
                current_pid,
                Some("therock-release".to_owned()),
                None,
                Some("gpu_required".to_owned()),
            );
            record.status = status.to_owned();
            record.write()?;
        }

        let live = render_services_json(&paths, false)?;
        let every = render_services_json(&paths, true)?;
        let _ = fs::remove_dir_all(root);

        let live: Vec<ManagedServiceRecord> = serde_json::from_str(&live)?;
        let every: Vec<ManagedServiceRecord> = serde_json::from_str(&every)?;

        assert_eq!(
            live.iter()
                .map(|r| r.service_id.as_str())
                .collect::<Vec<_>>(),
            vec!["svc-live"],
            "the default listing must hide past attempts, exactly as the table does"
        );
        let mut every_ids = every
            .iter()
            .map(|r| r.service_id.as_str())
            .collect::<Vec<_>>();
        every_ids.sort_unstable();
        assert_eq!(every_ids, vec!["svc-live", "svc-past"]);

        // The fields remote orchestration actually reads must survive intact.
        let record = &live[0];
        assert_eq!(record.port, 11440);
        assert_eq!(record.status, "starting");
        // Note for remote orchestration: the recorded endpoint is already the
        // OpenAI-compatible base, `/v1` suffix included — not a bare origin.
        assert_eq!(record.endpoint_url, "http://127.0.0.1:11440/v1");
        assert_eq!(record.canonical_model_id, "Qwen/Qwen3.5");
        Ok(())
    }

    #[test]
    fn render_services_text_demotes_stale_ready_record() -> Result<()> {
        let (root, paths) = test_paths("services-stale-ready");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-stale-ready",
            "lemonade",
            "qwen",
            providers::BUILTIN_ASSISTANT_MODEL_ID,
            "127.0.0.1",
            9,
            "managed",
            999_999_999,
            Some("therock-release".to_owned()),
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "ready".to_owned();
        record.engine_pid = Some(999_999_999);
        record.write()?;

        let rendered = render_services_text(&paths, false)?;
        let all = render_services_text(&paths, true)?;
        let reloaded = load_managed_service(&paths, "svc-stale-ready")?;
        let _ = fs::remove_dir_all(root);

        assert!(rendered.contains("No local servers are running."));
        // The transition this test is named for reaches the header too: once the
        // record is demoted it is a past attempt, so the header says so instead
        // of the old "none ready" - which described the live set correctly and
        // the disk misleadingly.
        assert!(rendered.contains("Status: 1 not running"), "{rendered}");
        assert!(all.contains("- svc-stale-ready"));
        assert!(all.contains("  status: stopped"));
        assert_eq!(reloaded.status, "stopped");
        Ok(())
    }

    /// No line of an unconfirmed-stop report offers a command to run the stop
    /// again — no `retry:` line, and no `services stop` anywhere: a second stop
    /// can confirm without reaching a surviving process under the recorded one.
    pub(crate) fn assert_no_retry_line(rendered: &str) {
        assert!(
            !rendered.lines().any(|line| {
                line.trim_start().starts_with("retry:") || line.contains("services stop")
            }),
            "an unconfirmed stop names no stop command: {rendered}"
        );
    }

    #[test]
    fn services_stop_reports_a_report_without_a_verdict_as_unconfirmed() {
        let answer = internal_stop_server_value(serde_json::json!({
            "service_id": "svc-legacy",
            "status": "ready",
            "signaled_pids": [],
        }));
        assert_eq!(answer["status"], "stop_unconfirmed", "{answer}");
    }

    /// The check a stop that could not verify a process tells the user to run
    /// is a command the host has: `ps` on Linux, `tasklist` on Windows, where a
    /// Windows record now carries a creation time that can fail to read back.
    /// The wording is pinned here; that the Windows form shows whether a PID is
    /// running is what the `service-stop-07` steps rely on, which look a PID up
    /// with the same `tasklist /FI "PID eq <pid>"` filter.
    #[test]
    fn the_process_check_command_is_the_one_the_host_has() {
        assert_eq!(process_check_command_for(false, 42), "ps -p 42 -o pid,args");
        assert_eq!(
            process_check_command_for(true, 42),
            "tasklist /FI \"PID eq 42\""
        );
        assert_eq!(
            process_check_command(42),
            process_check_command_for(cfg!(windows), 42),
            "production picks by the host it runs on"
        );
    }
}
