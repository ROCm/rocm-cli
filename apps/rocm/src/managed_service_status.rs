// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Managed-service liveness classification and the dashboard-sidebar
//! status/counts helpers derived from it.
//!
//! Mechanically relocated from `main.rs` with no behavior change (the
//! `relocation` class in `docs/architecture.md`). `dispatch()`'s call sites are
//! unaffected: none of this module's functions are called directly from
//! `dispatch()`.
//!
//! This module owns: reading and liveness-refreshing the on-disk managed-service
//! registry (`load_managed_services`, `refresh_managed_service_runtime_liveness`,
//! `recorded_service_pids`, `settle_pending_stop_key_cleanup`), the idempotency
//! guard that finds an already-live service for a given engine+model
//! (`existing_live_managed_service_in`, and the records-in-hand match rule
//! `find_live_managed_service` serve's reuse check uses), the serve reuse pre-gate that decides whether
//! asking the engine about reuse is worth a round-trip
//! (`live_managed_services_for_model`), the check that a live service already
//! runs exactly the recipe a request would pass, so serve's shared-memory
//! default does not make a reusable server look different
//! (`live_service_started_with`), the "is this record live" classifier
//! (`managed_service_is_live`), and the dashboard sidebar's ready/starting/past-
//! attempts counts and one-line status text
//! (`ManagedServiceSidebarCounts`/`managed_service_sidebar_counts`/
//! `local_server_sidebar_status`) plus the engine display-name helper
//! (`friendly_engine_label`), which only `chat/summaries.rs` reads. `service_records.rs`
//! calls into it for the in-use check behind service-record removal and pruning
//! (`managed_service_is_live`, `recorded_service_pids`) and for
//! `load_managed_services` in prune planning, and `bridge_snapshot.rs` calls
//! `load_managed_services` for the codex-bridge snapshot;
//! `services_text.rs` reads the sidebar helpers for the local-servers view;
//! `chat/turn.rs` and `chat/mcp_bridge.rs` call into it for the services tool
//! and the local-assistant readiness check;
//! `runtime_services.rs` calls into it when reconciling live servers against a
//! runtime activation; `service_launch.rs` is the only caller of the
//! `existing_live_managed_service_in` duplicate-launch guard it runs before
//! spawning a new managed service. Shared types/config (`ManagedServiceRecord`,
//! `AppPaths`) and the `endpoint_keys` module stay reachable through
//! `crate::`/`rocm_core::`, as for other mechanically relocated modules.

use std::fs;
use std::time::Duration;

use anyhow::{Context, Result};
use rocm_core::{
    AppPaths, EndpointReadiness, EndpointReadinessOutcome, ManagedServiceRecord, ProcessProbe,
    managed_service_endpoint_readiness,
};

use crate::endpoint_keys;
use crate::engine_runtime_select::service_model_names_match;

pub(crate) fn friendly_engine_label(engine: &str) -> &str {
    match engine {
        "lemonade" => "Lemonade",
        "vllm" => "vLLM",
        "aim" => "AIM",
        other => other,
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ManagedServiceSidebarCounts {
    pub(crate) ready: usize,
    pub(crate) starting: usize,
    pub(crate) past_attempts: usize,
}

pub(crate) fn managed_service_sidebar_counts(
    records: &[ManagedServiceRecord],
) -> ManagedServiceSidebarCounts {
    let mut counts = ManagedServiceSidebarCounts::default();
    for record in records {
        match record.status.as_str() {
            "ready" | "running" => counts.ready += 1,
            "starting" | "recovering" => counts.starting += 1,
            _ => counts.past_attempts += 1,
        }
    }
    counts
}

pub(crate) fn managed_service_is_live(record: &ManagedServiceRecord) -> bool {
    record.is_live()
}

/// Idempotency guard for managed launches: returns an already-live managed
/// service for this engine+model, if any, from an already-refreshed live set.
/// The caller compares its effective launch recipe before deciding whether reuse
/// is safe.
///
/// Keyed on `(engine, canonical_model_id)` — NOT `service_id`. `generate_service_id`
/// embeds `unix_time_millis()`, so every launch mints a unique id; matching on it
/// would never catch a duplicate. `load_managed_services` refreshes liveness, so
/// stale manifests (dead PIDs) demote to "stopped" and are skipped, letting a
/// genuine relaunch proceed. Records are sorted newest-first, so `find` returns
/// the newest live match. Prevents a second `serve --managed` for the same
/// engine+model from spawning a duplicate process once the TUI job-bridge guard
/// has cleared.
///
/// Takes the snapshot rather than the paths so the allocation transaction loads
/// it once and uses it for both this check and the port reservations: duplicate
/// detection and candidate selection can never observe different states.
pub(crate) fn existing_live_managed_service_in<'a>(
    live: &'a [ManagedServiceRecord],
    engine: &str,
    canonical_model_id: &str,
) -> Option<&'a ManagedServiceRecord> {
    live.iter()
        .find(|record| record.engine == engine && record.canonical_model_id == canonical_model_id)
}

/// The serve-side match rule behind [`existing_live_managed_service_in`] (which
/// takes a set already filtered to live records), over records already in hand.
///
/// Split out so a caller that has just loaded and liveness-refreshed the
/// registry can ask the same question again without a second disk scan, and so
/// the two spellings of "which record would be reused" cannot drift apart.
pub(crate) fn find_live_managed_service<'a>(
    records: &'a [ManagedServiceRecord],
    engine: &str,
    canonical_model_id: &str,
) -> Option<&'a ManagedServiceRecord> {
    records.iter().find(|record| {
        record.engine == engine
            && record.canonical_model_id == canonical_model_id
            && managed_service_is_live(record)
    })
}

/// The liveness-refreshed registry, returned only when one of its records is a
/// live service for `engine` that plausibly already serves `model_ref` —
/// decided from the records alone, with no canonical model id and so no engine
/// round-trip.
///
/// Pre-gate for the reuse detection in `serve`. Everything that check does is
/// real engine work: a `ResolveModel` round-trip and, for a self-managing
/// engine, an `ensure_self_managed_engine_ready` that may print
/// "Preparing <engine> for GPU serving..." and install. That work runs ahead of
/// the no-usable-GPU pre-flight, so it must be reserved for invocations that can
/// actually reuse something: keying on the engine alone let a live service for an
/// unrelated model pull an install in front of the bail on a GPU-less host.
///
/// Cheap only *relative* to what it guards — it is not free. `load_managed_services`
/// refreshes liveness for every record before this function's model filter is
/// applied, so each live record can cost an endpoint listing probe, an inference
/// probe, and a `record.write()`. It buys no engine round-trip and no install;
/// it does not buy "no I/O".
///
/// Hands the whole refreshed `Vec` back rather than a `bool` precisely because
/// that scan is not free: the caller's follow-up canonical-id lookup runs over
/// these records via [`find_live_managed_service`] instead of paying for the
/// same scan a second time. The authoritative check inside
/// `spawn_managed_engine_child` still re-reads from disk, and must: it runs
/// under the launch lock, after GPU selection, and detecting that this set went
/// stale in the meantime is the whole point of it.
///
/// Matching uses [`service_model_names_match`] — the same lenient relation the
/// service-listing surfaces already use to tie a user-typed name to a record — so
/// a short-vs-canonical spelling still reaches the probe. The probe then decides
/// reuse authoritatively on the canonical id; this only decides whether asking is
/// worth the engine round-trip.
pub(crate) fn live_managed_services_for_model(
    paths: &AppPaths,
    engine: &str,
    model_ref: &str,
) -> Option<Vec<ManagedServiceRecord>> {
    let records = load_managed_services(paths).ok()?;
    records
        .iter()
        .any(|record| {
            record.engine == engine
                && (service_model_names_match(&record.model_ref, model_ref)
                    || service_model_names_match(&record.canonical_model_id, model_ref))
                && managed_service_is_live(record)
        })
        .then_some(records)
}

/// Whether a live managed service for `engine` and `model_ref` was started with
/// exactly `recipe`, as `rocm serve` would record it.
///
/// This is the equality [`crate::service_launch::managed_service_reuse_refusal`]
/// requires of a recipe before it lets a running service be reused, asked early
/// enough for the caller to leave something out of the recipe it is about to
/// request. The record is found as reuse finds it ([`find_live_managed_service`]:
/// same engine, canonical model id equal to `model_ref`), so a model whose name
/// merely contains another's never answers true. That is exact only for an engine
/// whose canonical id is the request ref, which holds for vLLM (`resolve_model_response`
/// in `engines/vllm/src/process.rs`); the caller passes the request ref. Costs
/// what [`live_managed_services_for_model`] costs, a liveness refresh of the registry.
pub(crate) fn live_service_started_with(
    paths: &AppPaths,
    engine: &str,
    model_ref: &str,
    recipe: Option<&rocm_engine_protocol::EngineRecipeHint>,
) -> bool {
    // Encoding a hint cannot fail: every field of `EngineRecipeHint` is a string,
    // a list or a string-keyed map (`rocm-engine-protocol`). So this `else` is
    // unreachable, and answers "not the same recipe" rather than threading a
    // `Result` through the `wanted_here` callback of
    // `serve_recipe::engine_recipe_with_shared_memory_default`. The siblings that
    // add `.context("failed to encode engine recipe hint")?`
    // (`service_launch/spawn.rs`, `service_launch/readiness.rs`) are already
    // fallible.
    let Ok(requested) = recipe.map(serde_json::to_string).transpose() else {
        return false;
    };
    live_managed_services_for_model(paths, engine, model_ref).is_some_and(|records| {
        find_live_managed_service(&records, engine, model_ref)
            .is_some_and(|record| record.engine_recipe_json == requested)
    })
}

const SERVICE_LIVENESS_CHECK_TIMEOUT: Duration = Duration::from_millis(750);

/// The real process ids a record tracks.
///
/// The launcher pid is always recorded; `engine_pid` is adopted once the engine
/// state file reports one. A `0` pid is a placeholder, never a real process.
pub(crate) fn recorded_service_pids(record: &ManagedServiceRecord) -> Vec<u32> {
    [record.engine_pid, Some(record.supervisor_pid)]
        .into_iter()
        .flatten()
        .filter(|pid| *pid != 0)
        .collect()
}

/// Whether any process the record names may still be running: everything but a
/// confirmed exit counts (see [`ProcessProbe::may_be_running`]), and a `0`
/// placeholder PID is never asked about.
///
/// The one reading behind every destructive decision made from a recorded
/// process's liveness: the deferred key cleanup, the reconciliation to
/// `stopped`, and the in-use check behind `rocm services remove` and `prune`.
/// Kept in one place so those cannot drift apart on what counts as gone.
pub(crate) fn recorded_pids_may_be_running(
    record: &ManagedServiceRecord,
    probe: impl Fn(u32) -> ProcessProbe,
) -> bool {
    recorded_service_pids(record)
        .iter()
        .any(|pid| probe(*pid).may_be_running())
}

/// Whether the record is a container-backed engine's stop that was requested and
/// has not been confirmed.
///
/// Such a stop is decided by the engine `Stop` (`engine_stop_decides_confirmation`),
/// not by the recorded supervisor, which can be gone while the container still
/// runs. Until a `services stop` confirms it, nothing here may read the record as
/// stopped, complete its cleanup, or let `remove`/`prune` delete it, on the
/// evidence of the supervisor's PID alone.
pub(crate) fn container_stop_unresolved(record: &ManagedServiceRecord) -> bool {
    record.stop_requested_unix_ms.is_some()
        && rocm_core::engine_stop_decides_confirmation(&record.engine)
}

/// Complete a stop that was requested but could not confirm termination, once
/// the processes are actually observed gone: drop the endpoint key, clear the
/// marker, forget the recorded processes and read the record as stopped. Returns
/// whether the record changed.
///
/// This is deliberately keyed on `stop_requested_unix_ms` rather than on "the
/// tracked pids are dead". A *crashed* service also has dead pids, but its
/// operator never asked for it to go away and will want it back: dropping the
/// key there would make `rocm services restart` and daemon recovery refuse it
/// permanently — fail-closed guards have no way to re-mint a key. The cost of
/// this choice is that a crashed public service's owner-only key file outlives the
/// process until the service is stopped or successfully restarted.
///
/// Called before the liveness gate in
/// [`refresh_managed_service_runtime_liveness`], so a record that reached
/// "stopped" by another route still gets its deferred cleanup rather than
/// stranding the key.
///
/// A container-backed engine never completes this way: its supervisor can exit
/// while the container runs, so only a stop whose engine `Stop` confirms may end
/// it.
///
/// "Observed gone" means every recorded process is *confirmed* gone: a process
/// that could not be queried (on Windows, a live one this process may not open)
/// is not gone, and the stop that reported it unverified must keep its key and
/// its marker until it is.
fn settle_pending_stop_key_cleanup(
    paths: &AppPaths,
    record: &mut ManagedServiceRecord,
    probe: impl Fn(u32) -> ProcessProbe,
) -> bool {
    if record.stop_requested_unix_ms.is_none() {
        return false;
    }
    // A container-backed engine (`engine_stop_decides_confirmation`) is stopped by
    // its engine `Stop`, not by the recorded supervisor: that process can be gone
    // while the container still runs, so PID evidence alone cannot say the stop
    // completed. The stop that could not confirm keeps its key, marker and
    // recorded processes, and the next `services stop` asks the engine again.
    if container_stop_unresolved(record) {
        return false;
    }
    if recorded_pids_may_be_running(record, probe) {
        return false;
    }
    endpoint_keys::clear_endpoint_api_key(paths, &record.service_id);
    // Moved, not dropped — on *both* branches below, the same way
    // `service_control::stop_internal_managed_service_confirmed_with` and
    // `rocmd`'s stop move theirs.
    //
    // The non-empty branch used to consume this marker and discard it, leaving
    // `status: "stopped"` as the only trace of the stop. That is not evidence:
    // `refresh_managed_service_runtime_liveness` writes the same status for a
    // record whose tracked PIDs are merely gone, and
    // `service_launch::readiness::managed_service_stop_was_requested` now reads
    // these two fields precisely *because* the status cannot tell a stop from a
    // crash. This helper runs ahead of the stop's own confirmation whenever a
    // concurrent `rocm services`/`rocm dash`/`rocmd` liveness refresh observes
    // the signalled PIDs dead first — the race
    // `stop_internal_managed_service_confirmed_with`'s own comment anticipates —
    // so dropping the marker here ended the record `stopped` with both fields
    // unset, and the next read called the operator's own stop a crash
    // (ROCMAI-541's symptom, through the one path its fix did not touch).
    //
    // Written as a guarded move rather than `= take()`, but — unlike the
    // identical-looking line in
    // `service_control::stop_internal_managed_service_confirmed_with`, where the
    // guard is what closes a live race — this one cannot currently fire: the
    // `stop_requested_unix_ms.is_none()` early return at the top of this
    // function already means the marker is `Some` by the time control reaches
    // here, so a second listing arriving after the first settled the stop
    // returns above instead. The guard states that precondition locally and
    // keeps the line correct if the early return is ever relaxed, which is the
    // whole difference it makes; `= take()` would silently assign `None` over
    // an already-settled timestamp the moment that happened, re-creating the
    // both-fields-unset record this move exists to prevent.
    //
    // Pinned by `a_second_listing_does_not_clear_the_stop_a_first_one_settled`,
    // which asserts the outcome (the settled stamp survives a second listing)
    // rather than this line: it stays green if either protection is removed and
    // goes red only when both are.
    if let Some(consumed_marker) = record.stop_requested_unix_ms.take() {
        record.settled_stop_unix_ms = Some(consumed_marker);
    }
    // A record that named no process has no stop to complete: the key and the
    // stale marker go, as they always did, but it is not read as stopped. It may
    // be a launch that has not recorded its supervisor yet. The marker's value
    // stays on the record (`settled_stop_unix_ms`), because a stop that began on
    // this empty record and finds it with no marker would otherwise read this
    // cleanup as a relaunch and report itself unconfirmed.
    if recorded_service_pids(record).is_empty() {
        return true;
    }
    // Every recorded process is confirmed gone, so none of them is the
    // service's any more, and their PIDs are stale from here on. Left in the
    // record, a later `services stop` would signal whatever the OS has handed
    // those numbers to, and a PID recorded without a start-time token cannot be
    // refuted, so on Windows the tree kill would take that process and its
    // subtree. The same forgetting as a stop that confirmed the exit itself
    // (`clear_recorded_processes`), and it is done only here, behind the
    // confirmed-gone check above: a process that may still be running stays named.
    record.clear_recorded_processes();
    // And the status a confirmed stop leaves, whatever the record read before:
    // `stopped`, as `rocm services stop` and `rocmd`'s stop set on a confirmed
    // stop for a `failed` record too. Set here rather than left to the
    // reconciliation below, which has no PID to read once they are cleared, so a
    // `ready` or `running` record would stay live; and not only for a live status,
    // because a `failed` record with its processes cleared is not the `stopped`
    // record `is_covered_by_stop_of` accepts as this same stop completing, so a
    // stop still finalizing would report itself unconfirmed. Setting it also makes
    // the caller's liveness gate return at once, so the one write the caller makes
    // covers the key cleanup, the cleared processes and the status together.
    "stopped".clone_into(&mut record.status);
    true
}

pub(crate) fn refresh_managed_service_runtime_liveness(
    paths: &AppPaths,
    record: &mut ManagedServiceRecord,
) -> bool {
    refresh_managed_service_runtime_liveness_with(paths, record, rocm_core::probe_process)
}

/// [`refresh_managed_service_runtime_liveness`] with the read of each recorded
/// PID supplied by the caller, so a test drives the answer a host can give for a
/// process it cannot query. Every decision here that a process is gone (the
/// deferred key cleanup, the status reconciled to `stopped`) takes a confirmed
/// exit; a process that could not be queried counts as possibly running.
pub(crate) fn refresh_managed_service_runtime_liveness_with(
    paths: &AppPaths,
    record: &mut ManagedServiceRecord,
    probe: impl Fn(u32) -> ProcessProbe,
) -> bool {
    let settled_pending_stop = settle_pending_stop_key_cleanup(paths, record, &probe);
    if !managed_service_is_live(record) {
        return settled_pending_stop;
    }

    // Probe with the service's key so a protected public service is not mistaken
    // for dead (an anonymous /v1/models would 401).
    let endpoint_api_key = endpoint_keys::endpoint_api_key(paths, &record.service_id);
    let outcome = if matches!(record.status.as_str(), "ready" | "running") {
        managed_service_endpoint_readiness(
            record,
            endpoint_api_key.as_deref(),
            SERVICE_LIVENESS_CHECK_TIMEOUT,
            rocm_core::INFERENCE_PROBE_TIMEOUT,
        )
    } else {
        EndpointReadinessOutcome {
            readiness: EndpointReadiness::Unreachable,
            record_changed: false,
        }
    };
    let readiness = outcome.readiness;
    if readiness == EndpointReadiness::Serving {
        // Mirror `providers.rs::ready_local_services()`: a live, probe-passing
        // service should be persisted as "ready", not left stuck at "running".
        if record.status == "running" {
            record.status = "ready".to_owned();
            return true;
        }
        // A newly latched verification is itself worth persisting, so the next
        // check reads it instead of sending another inference request.
        return settled_pending_stop || outcome.record_changed;
    }
    if readiness == EndpointReadiness::Listing {
        // The server is up and advertising the model; the weights are simply not
        // usable yet. Leave the status alone rather than demoting to "starting" —
        // `rocmd` restarts a service that sits in "starting" past its stale
        // window, which for a slow-loading model would restart it mid-load and
        // begin the wait all over again. Still report a change when the probe
        // bookkeeping moved, so the retry throttle is persisted and the next
        // process does not spend another full probe timeout.
        return settled_pending_stop || outcome.record_changed;
    }

    // An unresolved container stop is not read as stopped from the supervisor's
    // PID, whether or not the endpoint answers: only the engine `Stop` decides it.
    if container_stop_unresolved(record) {
        return settled_pending_stop || outcome.record_changed;
    }
    let tracked_pids = recorded_service_pids(record);
    let has_tracked_pid = !tracked_pids.is_empty();
    let has_live_pid = recorded_pids_may_be_running(record, &probe);
    if has_tracked_pid && !has_live_pid {
        // Reconcile the status only. The endpoint key is *not* dropped here:
        // dead pids alone do not distinguish a stopped service from a crashed
        // one, and a crashed public service needs its key to be restartable.
        // `settle_pending_stop_key_cleanup` above owns that cleanup, gated on a
        // stop having actually been requested.
        if record.status != "stopped" {
            record.status = "stopped".to_owned();
            return true;
        }
        return settled_pending_stop;
    }

    if matches!(record.status.as_str(), "ready" | "running") {
        let new_status = if has_live_pid { "starting" } else { "stopped" };
        if record.status != new_status {
            record.status = new_status.to_owned();
            return true;
        }
    }

    settled_pending_stop
}

/// One-line header for the local-servers views.
///
/// Records that are neither ready nor starting used to be invisible here, so a
/// host with three failed servers and nothing live read "none ready" - true of
/// the live set, misleading about what is on disk. They now get their own
/// clause. The ready/starting wording is unchanged, so a header with no past
/// attempts reads exactly as before; one with past attempts gains a third
/// clause ("1 ready, 1 starting, 1 not running").
pub(crate) fn local_server_sidebar_status(counts: &ManagedServiceSidebarCounts) -> String {
    let mut parts = Vec::new();
    if counts.ready > 0 {
        parts.push(format!("{} ready", counts.ready));
    }
    if counts.starting > 0 {
        parts.push(format!("{} starting", counts.starting));
    }
    if counts.past_attempts > 0 {
        parts.push(format!("{} not running", counts.past_attempts));
    }
    if parts.is_empty() {
        "none ready".to_owned()
    } else {
        parts.join(", ")
    }
}

pub(crate) fn load_managed_services(paths: &AppPaths) -> Result<Vec<ManagedServiceRecord>> {
    let services_dir = paths.services_dir();
    if !services_dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut records = Vec::new();
    for entry in fs::read_dir(&services_dir)
        .with_context(|| format!("failed to read {}", services_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let bytes =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        if let Ok(mut record) = serde_json::from_slice::<ManagedServiceRecord>(&bytes) {
            record.normalize_paths_for_host();
            let refreshed_from_engine = record.refresh_from_engine_state().unwrap_or(false);
            let refreshed_liveness = refresh_managed_service_runtime_liveness(paths, &mut record);
            if refreshed_from_engine || refreshed_liveness {
                let _ = record.write();
            }
            records.push(record);
        }
    }

    records.sort_by_key(|record| std::cmp::Reverse(record.created_at_unix_ms));
    Ok(records)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::services_text::load_managed_service;
    use crate::tests::test_paths;

    #[test]
    fn a_loading_service_keeps_its_status_instead_of_being_demoted() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        // A model that is listed but cannot serve yet is coming up normally. It
        // must not be demoted to "starting": `rocmd` restarts a service that sits
        // in "starting" past its stale window, which would kill a slow-loading
        // model mid-load and start the wait over.
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        // Keeps listing the model for as long as the test asks, so a second
        // readiness check reaches the probe throttle rather than an unanswered
        // socket. Counts the inference requests that actually got sent.
        let probes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_probes = std::sync::Arc::clone(&probes);
        let server = thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut buffer = [0_u8; 1024];
                let Ok(read) = stream.read(&mut buffer) else {
                    continue;
                };
                let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
                if request.starts_with("POST /v1/chat/completions ") {
                    server_probes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let body = r#"{"error":"loading model"}"#;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                } else {
                    let body = r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                }
            }
        });

        let (root, paths) = test_paths("liveness-loading-service");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-loading",
            "vllm",
            "Qwen3-0.6B-GGUF",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            port,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        record.status = "running".to_owned();
        record.write()?;

        let changed = refresh_managed_service_runtime_liveness(&paths, &mut record);

        assert_eq!(
            record.status, "running",
            "a loading service keeps its status rather than being demoted"
        );
        assert!(
            record.inference_verified_at_unix_ms.is_none(),
            "nothing is latched until inference actually answers"
        );
        assert!(
            changed && record.inference_probe_attempted_at_unix_ms.is_some(),
            "the probe attempt is recorded and reported so the caller persists \
             the retry throttle"
        );

        // Second pass, inside the retry interval: the throttle holds, so the
        // model is not asked to generate again just because someone re-listed.
        let changed_again = refresh_managed_service_runtime_liveness(&paths, &mut record);
        assert!(!changed_again, "a throttled check changes nothing");
        assert_eq!(record.status, "running");
        assert_eq!(
            probes.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a warming service must not be re-probed by every poll"
        );

        drop(server);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn load_managed_services_promotes_running_to_ready_once_probe_passes() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        // Three requests hit this mock. `load_managed_services` lists the model
        // and then confirms inference, which promotes the record and latches the
        // verification; the `load_managed_service` re-read below (which proves the
        // promotion was persisted, not just returned in-memory) reads that latch
        // and so only re-lists.
        let server = thread::spawn(move || -> Result<Vec<String>> {
            let mut requests = Vec::new();
            for _ in 0..3 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut request_bytes = Vec::new();
                let mut buffer = [0_u8; 1024];
                loop {
                    let read = stream.read(&mut buffer)?;
                    if read == 0 {
                        break;
                    }
                    request_bytes.extend_from_slice(&buffer[..read]);
                    if String::from_utf8_lossy(&request_bytes).contains("\r\n\r\n") {
                        break;
                    }
                }
                let request = String::from_utf8_lossy(&request_bytes).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#
                } else {
                    r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#
                };
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )?;
                requests.push(request);
            }
            Ok(requests)
        });

        let (root, paths) = test_paths("load-managed-services-promote-ready");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-qwen-promote",
            "vllm",
            "Qwen3-0.6B-GGUF",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            port,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        // A supervisor that has already observed the engine come up reports
        // "running"; only the HTTP model-ready probe should promote it further.
        record.status = "running".to_owned();
        record.write()?;

        let records = load_managed_services(&paths)?;
        let promoted = records
            .iter()
            .find(|found| found.service_id == "svc-qwen-promote")
            .expect("service should be present");
        assert_eq!(promoted.status, "ready");

        // Re-read the manifest file directly (bypassing any code path that
        // could itself re-run the promotion) to prove the transition was
        // actually written to disk, not just returned in the in-memory
        // `Vec<ManagedServiceRecord>` above. `load_managed_service` below
        // also calls `refresh_managed_service_runtime_liveness` on every
        // read, so asserting only on its return value would pass even if
        // `load_managed_services` never persisted anything.
        let on_disk_bytes = fs::read(&record.manifest_path)?;
        let on_disk = serde_json::from_slice::<ManagedServiceRecord>(&on_disk_bytes)?;
        assert_eq!(on_disk.status, "ready");

        // The promotion must have been persisted to disk, not just returned
        // in-memory, since chat's `pick_managed_chat_endpoint` re-reads it.
        let reloaded = load_managed_service(&paths, "svc-qwen-promote")?;
        assert_eq!(reloaded.status, "ready");
        assert!(
            reloaded.inference_verified_at_unix_ms.is_some(),
            "the inference verification is persisted with the promotion"
        );

        let requests = server.join().expect("server thread should not panic")?;
        let lines: Vec<&str> = requests
            .iter()
            .filter_map(|request| request.lines().next())
            .collect();
        assert_eq!(
            lines,
            vec![
                "GET /v1/models HTTP/1.1",
                "POST /v1/chat/completions HTTP/1.1",
                "GET /v1/models HTTP/1.1",
            ],
            "promotion confirms inference once; the re-read reads the latch"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// A public record with a dead pid and a stored endpoint key, for the
    /// liveness-refresh cases below. The port is one nothing listens on, so the
    /// refresh's endpoint probe fails and it falls through to the pid check.
    fn dead_public_service_with_key(
        paths: &AppPaths,
        service_id: &str,
        port: u16,
    ) -> ManagedServiceRecord {
        paths.ensure().unwrap();
        let mut record = ManagedServiceRecord::new(
            paths,
            service_id,
            "vllm",
            "model-ref",
            "canonical/model",
            "0.0.0.0",
            port,
            "managed",
            // A pid far above any plausible live process, as in
            // `dead_managed_service_allows_relaunch`.
            999_999_999,
            None,
            None,
            None,
        );
        record.status = "running".to_owned();
        record.write().unwrap();
        endpoint_keys::store_endpoint_api_key(paths, service_id, "secret-key").unwrap();
        record
    }

    #[test]
    fn crashed_public_service_keeps_its_endpoint_key() {
        // A crash (OOM kill, host reboot, panic) leaves the record at "running"
        // with dead pids and no stop marker. Dropping the key here would make
        // the fail-closed respawn guards refuse every later `rocm services
        // restart` and every daemon recovery attempt — permanently, because
        // nothing can re-mint the key. The refresh happens on every read
        // (`rocm services list`), so this must survive it.
        let (root, paths) = test_paths("liveness-crash-keeps-key");
        let service_id = "svc-crashed-public";
        let mut record = dead_public_service_with_key(&paths, service_id, 11982);

        let changed = refresh_managed_service_runtime_liveness(&paths, &mut record);

        assert!(changed, "a dead service must be demoted to stopped");
        assert_eq!(record.status, "stopped");
        assert_eq!(
            endpoint_keys::endpoint_api_key(&paths, service_id).as_deref(),
            Some("secret-key"),
            "a crashed public service must stay restartable"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn unconfirmed_stop_clears_the_endpoint_key_once_the_processes_are_gone() {
        // The other half: a stop that could not confirm termination leaves the
        // key in place (the engine may still be alive and enforcing it) and
        // records the intent. Once the processes are observed gone, the deferred
        // cleanup runs, so no plaintext secret is stranded for a service the
        // operator did ask to stop.
        let (root, paths) = test_paths("liveness-pending-stop-clears-key");
        let service_id = "svc-pending-stop";
        let mut record = dead_public_service_with_key(&paths, service_id, 11983);
        record.stop_requested_unix_ms = Some(1);

        let changed = refresh_managed_service_runtime_liveness(&paths, &mut record);

        assert!(changed);
        assert_eq!(record.status, "stopped");
        assert_eq!(
            endpoint_keys::endpoint_api_key(&paths, service_id),
            None,
            "a requested stop must still drop the key"
        );
        assert_eq!(
            record.stop_requested_unix_ms, None,
            "the marker is consumed, so the cleanup does not run again"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn pending_stop_cleanup_runs_even_once_the_record_reads_stopped() {
        // Proves the cleanup sits *before* the `managed_service_is_live` gate:
        // a record that reached "stopped" by another route (an engine state
        // refresh, a concurrent writer) would otherwise early-return and strand
        // the key of a service the operator stopped.
        let (root, paths) = test_paths("liveness-pending-stop-when-stopped");
        let service_id = "svc-pending-stop-stopped";
        let mut record = dead_public_service_with_key(&paths, service_id, 11984);
        record.status = "stopped".to_owned();
        record.stop_requested_unix_ms = Some(1);

        let changed = refresh_managed_service_runtime_liveness(&paths, &mut record);

        assert!(
            changed,
            "consuming the marker is a record change worth writing"
        );
        assert_eq!(endpoint_keys::endpoint_api_key(&paths, service_id), None);
        assert_eq!(record.stop_requested_unix_ms, None);
        let _ = fs::remove_dir_all(root);
    }

    /// Write one live managed record and report what the reuse pre-gate makes of
    /// a serve for `queried_model_ref`.
    fn reuse_pregate_for(
        label: &str,
        record_model_ref: &str,
        record_canonical_model_id: &str,
        queried_engine: &str,
        queried_model_ref: &str,
    ) -> Result<bool> {
        reuse_pregate_for_record(
            label,
            record_model_ref,
            record_canonical_model_id,
            queried_engine,
            queried_model_ref,
            "starting",
        )
    }

    /// As [`reuse_pregate_for`], but with the record's `status` chosen by the
    /// caller so the liveness arm of the pre-gate can be discriminated. Every
    /// other test plants a live record, which left `managed_service_is_live`
    /// deletable with the suite still green.
    fn reuse_pregate_for_record(
        label: &str,
        record_model_ref: &str,
        record_canonical_model_id: &str,
        queried_engine: &str,
        queried_model_ref: &str,
        record_status: &str,
    ) -> Result<bool> {
        let (root, paths) = test_paths(label);
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            format!("lemonade-{label}"),
            "lemonade",
            record_model_ref,
            record_canonical_model_id,
            "127.0.0.1",
            11_520,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        record.status = record_status.to_owned();
        record.engine_pid = Some(std::process::id());
        record.write()?;

        let gated =
            live_managed_services_for_model(&paths, queried_engine, queried_model_ref).is_some();
        let _ = fs::remove_dir_all(root);
        Ok(gated)
    }

    #[test]
    fn reuse_pregate_skips_engine_work_for_an_unrelated_live_model() -> Result<()> {
        // EAI-8059 review: the reuse probe runs a `ResolveModel` round-trip and,
        // for a self-managing engine, an install that prints "Preparing ... for
        // GPU serving" — all of it ahead of the no-usable-GPU bail. Keying the
        // pre-gate on the engine alone let a live service for a model this
        // invocation can never reuse pull that work in front of the bail. Gating
        // on the model keeps the fail-fast contract true.
        assert!(
            !reuse_pregate_for(
                "reuse-pregate-other-model",
                "other",
                "other-canonical",
                "lemonade",
                "qwen",
            )?,
            "a live service for an unrelated model must not unlock the reuse probe"
        );
        Ok(())
    }

    #[test]
    fn reuse_pregate_admits_the_same_model_including_a_short_spelling() -> Result<()> {
        // The probe must still be reached for anything that could genuinely be
        // reused, so the gate must not narrow reuse detection: an exact ref, a
        // canonical-id-only match, and a short-vs-canonical spelling all pass.
        // The probe then decides reuse authoritatively on the canonical id.
        assert!(
            reuse_pregate_for(
                "reuse-pregate-exact",
                "qwen",
                "qwen-canonical",
                "lemonade",
                "qwen",
            )?,
            "the same raw model ref must unlock the reuse probe"
        );
        assert!(
            reuse_pregate_for(
                "reuse-pregate-canonical",
                "some-alias",
                "Qwen/Qwen3-8B",
                "lemonade",
                "Qwen/Qwen3-8B",
            )?,
            "a canonical-id match must unlock the reuse probe"
        );
        assert!(
            reuse_pregate_for(
                "reuse-pregate-short",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen3-8B",
                "lemonade",
                "qwen3-8b",
            )?,
            "a short spelling of the same model must unlock the reuse probe"
        );
        Ok(())
    }

    #[test]
    fn reuse_pregate_admits_the_model_id_the_reuse_scenario_plants() -> Result<()> {
        // `@id:serve-reuse-exempt-from-no-gpu-refusal` plants a live record for
        // this exact id and then serves it, relying on the reuse short-circuit
        // to reach the summary on a GPU-less host. That scenario only runs on
        // the `@requires-no-gpu` mock lane, so pin the pre-gate's verdict for
        // its literal model id here too: a matcher change that silently turned
        // the scenario into a launch attempt would otherwise only show up there.
        assert!(
            reuse_pregate_for(
                "reuse-pregate-e2e-reuse",
                "e2e/reuse-model",
                "e2e/reuse-model",
                "lemonade",
                "e2e/reuse-model",
            )?,
            "the reuse scenario's planted service must unlock the reuse probe"
        );
        Ok(())
    }

    #[test]
    fn reuse_pregate_admits_a_match_on_the_raw_model_ref_alone() -> Result<()> {
        // Discriminates the `record.model_ref` arm. Every other positive case
        // also matches on `canonical_model_id` (`"qwen-canonical"` contains
        // `"qwen"`, and the rest use identical fields), so deleting that arm
        // left the whole suite green. Here the canonical id shares nothing with
        // the query, so only the raw ref can open the gate — which is the case
        // that matters in practice: a user types the name they launched with
        // before the engine has reported any canonical id for it.
        assert!(
            reuse_pregate_for(
                "reuse-pregate-model-ref-only",
                "qwen",
                "unrelated-canonical-id",
                "lemonade",
                "qwen",
            )?,
            "a match on the record's raw model ref alone must unlock the reuse probe"
        );
        Ok(())
    }

    #[test]
    fn reuse_pregate_rejects_a_record_that_is_no_longer_live() -> Result<()> {
        // Discriminates the `managed_service_is_live(record)` arm. The shared
        // helper otherwise always plants a live record, so deleting that arm
        // also left the suite green. A stopped or failed service cannot be
        // reused, so letting its record open the gate would drag the
        // `ResolveModel` round-trip and any self-managed engine install in front
        // of the no-usable-GPU bail for nothing — exactly the fail-fast contract
        // the pre-gate exists to keep.
        for status in ["stopped", "failed"] {
            assert!(
                !reuse_pregate_for_record(
                    &format!("reuse-pregate-{status}"),
                    "qwen",
                    "qwen-canonical",
                    "lemonade",
                    "qwen",
                    status,
                )?,
                "a {status} service must not unlock the reuse probe"
            );
        }
        Ok(())
    }

    #[test]
    fn reuse_pregate_still_keys_on_the_engine() -> Result<()> {
        assert!(
            !reuse_pregate_for(
                "reuse-pregate-other-engine",
                "qwen",
                "qwen-canonical",
                "vllm",
                "qwen",
            )?,
            "a live service for a different engine must not unlock the reuse probe"
        );
        Ok(())
    }

    /// The canonical-id lookup the serve path runs over the pre-gate's own
    /// records must agree with the disk-reading guard the spawn uses, or the
    /// single-scan optimisation would have changed behaviour rather than cost.
    #[test]
    fn find_live_managed_service_agrees_with_the_disk_reading_guard() -> Result<()> {
        let (root, paths) = test_paths("find-live-matches-existing");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "lemonade-find-live",
            "lemonade",
            "qwen",
            "qwen-canonical",
            "127.0.0.1",
            11_521,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        record.status = "starting".to_owned();
        record.engine_pid = Some(std::process::id());
        record.write()?;

        let records = live_managed_services_for_model(&paths, "lemonade", "qwen")
            .expect("the planted live record opens the pre-gate");
        // What the spawn-time guard sees: the same registry, narrowed to live
        // records, as `service_launch`'s allocation transaction loads it.
        let live: Vec<_> = records
            .iter()
            .filter(|r| managed_service_is_live(r))
            .cloned()
            .collect();
        assert_eq!(
            find_live_managed_service(&records, "lemonade", "qwen-canonical")
                .map(|r| r.service_id.clone()),
            existing_live_managed_service_in(&live, "lemonade", "qwen-canonical")
                .map(|r| r.service_id.clone()),
        );
        assert!(
            find_live_managed_service(&records, "lemonade", "not-this-model").is_none(),
            "the canonical-id term must still discriminate"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The recipe check a request makes before adding a default: a live service
    /// started with exactly the recipe counts, one started with another, or none
    /// for this engine and model, does not.
    #[test]
    fn a_live_service_counts_only_when_it_was_started_with_the_same_recipe() -> Result<()> {
        use rocm_engine_protocol::{ENGINE_RECIPE_CONTRACT_VERSION, EngineRecipeHint};

        let hint = |flags: &[&str]| EngineRecipeHint {
            contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: "vllm".to_owned(),
            required_flags: flags.iter().map(|flag| (*flag).to_owned()).collect(),
            ..EngineRecipeHint::default()
        };
        let (root, paths) = test_paths("live-service-started-with");
        paths.ensure()?;
        let mut record = ManagedServiceRecord::new(
            &paths,
            "vllm-started-with",
            "vllm",
            "qwen",
            "qwen",
            "127.0.0.1",
            11_522,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        record.status = "starting".to_owned();
        record.engine_pid = Some(std::process::id());
        record.engine_recipe_json = None;
        record.write()?;

        // Started with no recipe at all, as a server from before the default was.
        assert!(live_service_started_with(&paths, "vllm", "qwen", None));
        assert!(
            !live_service_started_with(&paths, "vllm", "qwen", Some(&hint(&["--x"]))),
            "a different recipe is not the one the service runs"
        );
        // The common real case: a server of a model whose catalog recipe carries
        // tool-parser flags recorded `Some`. Equal counts; `None` and another
        // value do not. Weakening the comparison to "both absent" turns the
        // first assertion red.
        record.engine_recipe_json = Some(serde_json::to_string(&hint(&["--x"]))?);
        record.write()?;
        assert!(
            live_service_started_with(&paths, "vllm", "qwen", Some(&hint(&["--x"]))),
            "a service started with this exact recipe is the one requested"
        );
        assert!(
            !live_service_started_with(&paths, "vllm", "qwen", None),
            "a recorded recipe is not the same as asking for none"
        );
        assert!(
            !live_service_started_with(&paths, "vllm", "qwen", Some(&hint(&["--y"]))),
            "a service started with another recipe is not the one requested"
        );
        record.engine_recipe_json = None;
        record.write()?;
        assert!(
            !live_service_started_with(&paths, "lemonade", "qwen", None),
            "another engine's service is not this one"
        );
        assert!(
            !live_service_started_with(&paths, "vllm", "another-model", None),
            "another model's service is not this one"
        );
        // A name that merely contains the served one is another model: reuse
        // matches the canonical id exactly, so this must not count.
        assert!(
            !live_service_started_with(&paths, "vllm", "qwen-72b", None),
            "a longer name is not the served model"
        );
        assert!(
            !live_service_started_with(&paths, "vllm", "qw", None),
            "a shorter name is not the served model"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A record whose stop was requested but not confirmed, with its endpoint
    /// key on disk: the state a stop leaves when a recorded process cannot be
    /// verified.
    fn pending_stop_record(paths: &AppPaths, service_id: &str) -> Result<ManagedServiceRecord> {
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))?
            .local_addr()?
            .port();
        let mut record = ManagedServiceRecord::new(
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
        );
        record.status = "ready".to_owned();
        record.stop_requested_unix_ms = Some(1);
        record.write()?;
        endpoint_keys::store_endpoint_api_key(paths, service_id, "key-123")?;
        Ok(record)
    }

    /// A process that cannot be queried (on Windows, a live one this process may
    /// not open) is not one that is gone. Whatever is reading liveness must keep
    /// the key and the stop marker the unverified stop left, and must not
    /// reconcile the record to `stopped`; only a confirmed exit may.
    #[test]
    fn a_pending_stop_keeps_its_key_and_marker_while_a_process_cannot_be_queried() -> Result<()> {
        let (root, paths) = test_paths("liveness-unqueryable-pending-stop");
        paths.ensure()?;
        let service_id = "svc-unqueryable";
        let mut record = pending_stop_record(&paths, service_id)?;
        // The dangerous shape: a supervisor recorded without a start-time token,
        // and an engine with one.
        record.supervisor_pid = 4242;
        record.supervisor_start_ticks = None;
        record.engine_pid = Some(4243);
        record.engine_start_ticks = Some(77);

        let _ = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Unqueryable
        });
        assert_eq!(
            (
                record.supervisor_pid,
                record.engine_pid,
                record.engine_start_ticks
            ),
            (4242, Some(4243), Some(77)),
            "a process that may still be running stays named: the record is the only thing that names it"
        );

        assert!(
            endpoint_keys::endpoint_key_file_if_present(&paths, service_id).is_some(),
            "the key of a service that may still be running is kept"
        );
        assert_eq!(
            record.stop_requested_unix_ms,
            Some(1),
            "so is the stop marker that hands the cleanup to a later confirmed exit"
        );
        assert_ne!(
            record.status, "stopped",
            "a process that could not be looked at does not make the service stopped"
        );

        // The same record once the process is confirmed gone: now the deferred
        // cleanup and the reconciliation both happen.
        let _ = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Gone
        });
        assert!(
            endpoint_keys::endpoint_key_file_if_present(&paths, service_id).is_none(),
            "a confirmed exit drops the key"
        );
        assert_eq!(record.stop_requested_unix_ms, None);
        assert_eq!(record.status, "stopped");
        assert_eq!(
            (
                record.supervisor_pid,
                record.supervisor_start_ticks,
                record.engine_pid,
                record.engine_start_ticks
            ),
            (0, None, None, None),
            "the processes confirmed gone are forgotten, so a later stop cannot reach a recycled PID"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The deferred cleanup forgets the PIDs, so the reconciliation after it has
    /// none to read: every live status must still end as `stopped`, in the one
    /// refresh, rather than a record such as `starting` staying live with no
    /// process behind it, and a `failed` one must too, as a confirmed stop makes it.
    /// A container-backed engine's supervisor can be gone while the container
    /// still runs, and its stop is decided by the engine `Stop`, which the
    /// unconfirmed stop did not get. A listing that sees the supervisor gone must
    /// not complete that stop: key, marker and recorded processes stay for the
    /// next `services stop`. A process engine with the same PID evidence does
    /// complete (the sibling tests above).
    #[test]
    fn a_pending_stop_of_a_container_engine_is_not_completed_by_a_gone_supervisor() -> Result<()> {
        assert!(rocm_core::engine_stop_decides_confirmation("aim"));
        let (root, paths) = test_paths("liveness-container-pending-stop");
        paths.ensure()?;
        let service_id = "svc-container";
        let mut record = pending_stop_record(&paths, service_id)?;
        "aim".clone_into(&mut record.engine);
        record.supervisor_pid = 4242;
        record.supervisor_start_ticks = Some(5);

        let _ = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Gone
        });

        assert!(
            endpoint_keys::endpoint_key_file_if_present(&paths, service_id).is_some(),
            "the key stays: the container may still be serving with it"
        );
        assert_eq!(record.stop_requested_unix_ms, Some(1));
        assert_eq!(
            (record.supervisor_pid, record.supervisor_start_ticks),
            (4242, Some(5)),
            "the record keeps naming what the stop could not confirm"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A record that names no process has no stop to complete: a `starting`
    /// record with a stale stop marker gets the marker and key cleaned, as before,
    /// but is not read as stopped, since it may be a launch that has not recorded
    /// its supervisor yet.
    #[test]
    fn a_stale_stop_marker_on_a_record_naming_no_process_is_cleaned_without_reading_it_stopped()
    -> Result<()> {
        let (root, paths) = test_paths("liveness-pending-stop-no-process");
        paths.ensure()?;
        let service_id = "svc-no-process";
        let mut record = pending_stop_record(&paths, service_id)?;
        "starting".clone_into(&mut record.status);
        record.clear_recorded_processes();

        let changed = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Gone
        });

        assert!(changed, "the stale marker is consumed and persisted");
        assert_eq!(record.stop_requested_unix_ms, None);
        assert!(endpoint_keys::endpoint_key_file_if_present(&paths, service_id).is_none());
        assert_eq!(record.status, "starting", "it is not read as stopped");
        assert_eq!(
            record.settled_stop_unix_ms,
            Some(1),
            "the consumed marker's stamp stays, so a stop that began on this record can tell its own marker was consumed from a relaunch having cleared it"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// Completing a pending stop here must *move* its marker, not drop it
    /// (ROCMAI-541 review).
    ///
    /// This branch is how a deliberate stop most often finishes: it runs ahead
    /// of `service_control::stop_internal_managed_service_confirmed_with`'s own
    /// re-read whenever a concurrent `rocm services`/`rocm dash`/`rocmd`
    /// liveness refresh sees the signalled PIDs dead first, which is the race
    /// that function's own comment anticipates. It used to `take()` the marker
    /// and discard it, leaving `status: "stopped"` as the only trace — and the
    /// status is not evidence, because this very function writes `"stopped"` for
    /// a record whose PIDs are merely gone, saying so in its own comment.
    ///
    /// So the stamp below is the whole assertion: with both fields unset, the
    /// next `service_launch::readiness::managed_service_stop_was_requested` —
    /// the attached `--verbose` session's `ServerExited` check among them —
    /// finds no evidence of the stop the operator asked for and reports it as a
    /// crash. That is ROCMAI-541's original symptom, reached through the one
    /// path its fix did not touch. Asserting `supervisor_pid == 0` and
    /// `status == "stopped"` alone passed with the marker dropped.
    #[test]
    fn a_completed_pending_stop_reads_stopped_and_keeps_its_evidence() -> Result<()> {
        for status in ["starting", "running", "ready", "recovering", "failed"] {
            let (root, paths) = test_paths(&format!("liveness-pending-stop-{status}"));
            paths.ensure()?;
            let mut record = pending_stop_record(&paths, "svc-status")?;
            record.status = status.to_owned();

            let changed =
                refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
                    ProcessProbe::Gone
                });

            assert!(changed, "{status}");
            assert_eq!(record.status, "stopped", "{status}");
            assert_eq!(record.supervisor_pid, 0, "{status}");
            assert_eq!(
                record.stop_requested_unix_ms, None,
                "{status}: the pending marker is consumed"
            );
            assert_eq!(
                record.settled_stop_unix_ms,
                Some(1),
                "{status}: the consumed marker must move to the settled stamp, or this stop ends \
                 with no evidence it was deliberate and the next read calls it a crash"
            );
            let _ = fs::remove_dir_all(root);
        }
        Ok(())
    }

    /// ROCMAI-541 review: the *second* listing must not undo what the first
    /// one settled.
    ///
    /// The test above starts from a marker that is still there, so it passes
    /// whether the move is guarded or an unconditional
    /// `settled_stop_unix_ms = stop_requested_unix_ms.take()`. This helper runs
    /// on every `rocm services`/`rocm dash`/`rocmd` listing, so two of them
    /// racing — or one racing the stop's own finalization — reach it with the
    /// marker already consumed. `.take()` on a field that is already `None` is
    /// `None`, and assigning that across wipes the timestamp the first listing
    /// correctly wrote, leaving the record `stopped` with both fields unset:
    /// indistinguishable from a crash a liveness refresh reconciled, which is
    /// the state this move exists to prevent.
    ///
    /// Two separate things stop that today — `settle_pending_stop_key_cleanup`
    /// returns early when the marker is already `None`, and its move is written
    /// as a guarded `if let` — so this asserts the **outcome** rather than
    /// either mechanism. It stays green if either one is removed on its own and
    /// goes red when both are, which is the honest strength of it: the guard is
    /// not independently falsifiable, because the early return makes it
    /// unreachable. Said plainly here rather than implied, since the line it
    /// backs reads exactly like the one in `service_control` that *does* close
    /// a live race.
    #[test]
    fn a_second_listing_does_not_clear_the_stop_a_first_one_settled() -> Result<()> {
        let (root, paths) = test_paths("liveness-pending-stop-resettle");
        paths.ensure()?;
        let mut record = pending_stop_record(&paths, "svc-status")?;

        // The first listing: consumes the marker and settles the stamp.
        assert!(refresh_managed_service_runtime_liveness_with(
            &paths,
            &mut record,
            |_| ProcessProbe::Gone
        ));
        assert_eq!(record.stop_requested_unix_ms, None);
        assert_eq!(record.settled_stop_unix_ms, Some(1));

        // The second listing, over the record the first one left. It has no
        // marker to move; it must leave the evidence standing rather than
        // moving `None` over it. The status is put back to a live one so the
        // helper is actually re-entered instead of short-circuiting.
        "ready".clone_into(&mut record.status);
        record.supervisor_pid = 999_999_999;
        record.write()?;
        let _ = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Gone
        });

        assert_eq!(
            record.settled_stop_unix_ms,
            Some(1),
            "a stop already settled must survive the next listing, or the pair of \
             them ends with the same both-fields-unset record a crash leaves"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The end-to-end consequence of the stamp above, through the predicate that
    /// actually consumes it.
    ///
    /// `managed_service_stop_was_requested` reads the persisted manifest, so it
    /// is only satisfied if the refresh *wrote* the settled stamp rather than
    /// merely leaving it on the in-memory record. Dropping the marker in
    /// `settle_pending_stop_key_cleanup` makes this read `false` — a deliberate
    /// stop reported as a crash.
    #[test]
    fn a_stop_settled_by_a_concurrent_liveness_refresh_is_still_readable_as_a_stop() -> Result<()> {
        let (root, paths) = test_paths("liveness-pending-stop-evidence-persisted");
        paths.ensure()?;
        let service_id = "svc-status";
        let mut record = pending_stop_record(&paths, service_id)?;
        "ready".clone_into(&mut record.status);

        let changed = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Gone
        });
        assert!(changed);
        record.write()?;

        assert!(
            crate::service_launch::managed_service_stop_was_requested(&paths, service_id),
            "a stop the liveness refresh settled must still read as a stop, not a crash"
        );
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn a_pending_stop_keeps_its_key_and_marker_while_a_process_runs() -> Result<()> {
        let (root, paths) = test_paths("liveness-running-pending-stop");
        paths.ensure()?;
        let service_id = "svc-running";
        let mut record = pending_stop_record(&paths, service_id)?;

        let _ = refresh_managed_service_runtime_liveness_with(&paths, &mut record, |_| {
            ProcessProbe::Running
        });

        assert!(endpoint_keys::endpoint_key_file_if_present(&paths, service_id).is_some());
        assert_eq!(record.stop_requested_unix_ms, Some(1));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The one reading behind the three destructive decisions: any recorded
    /// process that is not confirmed gone counts, both roles are asked about, and
    /// a placeholder `0` PID never is.
    #[test]
    fn recorded_pids_may_be_running_unless_every_recorded_process_is_confirmed_gone() {
        use std::cell::RefCell;

        let (root, paths) = test_paths("recorded-pids-may-be-running");
        let mut record = pending_stop_record(&paths, "svc-pids").expect("record");
        let _ = fs::remove_dir_all(root);
        record.supervisor_pid = 111;
        record.engine_pid = Some(222);

        let asked_cell = RefCell::new(Vec::new());
        let asked = &asked_cell;
        let by_pid = |running: &'static [(u32, ProcessProbe)]| {
            move |pid: u32| {
                asked.borrow_mut().push(pid);
                running
                    .iter()
                    .find(|(candidate, _)| *candidate == pid)
                    .map_or(ProcessProbe::Gone, |(_, probe)| *probe)
            }
        };

        assert!(recorded_pids_may_be_running(
            &record,
            by_pid(&[(222, ProcessProbe::Unqueryable)])
        ));
        assert!(recorded_pids_may_be_running(
            &record,
            by_pid(&[(111, ProcessProbe::Running)])
        ));
        assert!(!recorded_pids_may_be_running(&record, by_pid(&[])));
        let engine_only = asked.borrow().iter().filter(|pid| **pid == 222).count();
        assert!(engine_only >= 1, "the engine PID is asked about too");

        record.supervisor_pid = 0;
        record.engine_pid = None;
        asked.borrow_mut().clear();
        assert!(!recorded_pids_may_be_running(
            &record,
            by_pid(&[(0, ProcessProbe::Running)])
        ));
        assert!(asked.borrow().is_empty(), "a 0 placeholder is never probed");
    }
}
