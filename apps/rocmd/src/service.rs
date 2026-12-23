// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Stopping a managed service for the daemon.
//!
//! Terminating the recorded processes is `rocm_core`'s `terminate_recorded_service_pids`
//! in `proc_lifecycle.rs`; this module keeps no copy of it or of its grace constant (the test
//! `this_module_carries_no_private_copy_of_the_shared_stop_routine` checks this).

use anyhow::{Context, Result};
use rocm_core::{AppPaths, ManagedServiceRecord};
use rocm_engine_protocol::{EngineMethod, StopRequest, StopResponse};
use serde_json::Value;
use serde_json::json;

pub(crate) fn stop_managed_service(paths: &AppPaths, service_id: &str) -> Result<Value> {
    stop_managed_service_with(paths, service_id, rocm_core::terminate_recorded_pid)
}

fn find_managed_service(paths: &AppPaths, service_id: &str) -> Result<ManagedServiceRecord> {
    crate::persistence::load_managed_services(paths)?
        .into_iter()
        .find(|record| record.service_id == service_id)
        .with_context(|| format!("managed service `{service_id}` not found"))
}

/// [`stop_managed_service`], with the per-PID termination supplied by the
/// caller. Production passes [`rocm_core::terminate_recorded_pid`]; a test
/// passes a stand-in for the outcomes it cannot construct on demand. Only the signalling
/// and its verdict are replaced: building the PID list, the manifest writes,
/// the key cleanup and the report all run for real.
pub(crate) fn stop_managed_service_with(
    paths: &AppPaths,
    service_id: &str,
    terminate: impl Fn(&rocm_core::ProcessIdentity) -> rocm_core::TerminationOutcome,
) -> Result<Value> {
    stop_managed_service_via(paths, service_id, terminate, request_engine_stop)
}

fn request_engine_stop(paths: &AppPaths, record: &ManagedServiceRecord) -> Result<StopResponse> {
    crate::engine_ipc::engine_request::<_, StopResponse>(
        paths,
        &record.engine,
        &record.service_id,
        EngineMethod::Stop,
        &StopRequest {
            service_id: record.service_id.clone(),
            force: true,
        },
    )
}

/// [`stop_managed_service_with`], with the engine `Stop` request supplied by the
/// caller as well, so a test can see what was asked of the engine and make it
/// fail.
pub(crate) fn stop_managed_service_via(
    paths: &AppPaths,
    service_id: &str,
    terminate: impl Fn(&rocm_core::ProcessIdentity) -> rocm_core::TerminationOutcome,
    engine_stop: impl Fn(&AppPaths, &ManagedServiceRecord) -> Result<StopResponse>,
) -> Result<Value> {
    let mut stopping = find_managed_service(paths, service_id)?;
    // Record the request before the stop starts, not only after it ends. A stop
    // can take up to `rocm_core::MANAGED_STOP_GRACE` twice per recorded PID, and for that
    // whole window the service still reads `ready`/`running` while its endpoint
    // stops answering — exactly what the daemon's `server-recover` watcher
    // restarts. The marker is what that watcher skips (`stop_requested`), so it
    // has to be on disk while the stop is in flight.
    let requested_at = rocm_core::unix_time_millis();
    stopping.stop_requested_unix_ms = Some(requested_at);
    stopping.write()?;
    // Also in the service log, where the engine's own output is: the manifest
    // alone never reaches a reader of that log tail.
    stopping.note_stop_requested_in_log("rocmd");
    // Ask the engine to stop before signalling recorded PIDs. Lemonade is
    // skipped: `rocm services stop` unloads its model over HTTP rather than
    // sending it an engine `Stop`, and this path has never touched it. For a
    // container-backed engine (`aim`) this is the only thing that stops the
    // container, since its recorded PIDs are only the supervisor that follows it.
    let engine_stop = (stopping.engine != "lemonade").then(|| engine_stop(paths, &stopping));
    let stops = rocm_core::terminate_recorded_service_pids(&stopping, terminate);
    let pids_where = |keep: fn(rocm_core::RecordedPidStop) -> bool| -> Vec<u32> {
        stops
            .iter()
            .copied()
            .filter(|stop| keep(*stop))
            .map(|stop| stop.pid)
            .collect()
    };
    let signaled_pids = pids_where(rocm_core::RecordedPidStop::signaled);
    let force_signaled_pids = pids_where(rocm_core::RecordedPidStop::forced);
    // Everything that was deliberately not signalled, which is no longer one
    // kind of thing: the stopping process itself; a PID that was already gone;
    // a PID that is live but provably belongs to somebody else now; and a live
    // PID whose identity could not be read at all, which may still be the engine
    // and may still hold the device. Only `pid_outcomes` separates them, and
    // only `stopped` reports that the last of those is not a completed stop.
    let skipped_pids = pids_where(|stop| !stop.signaled());
    let pid_outcomes = stops
        .iter()
        .map(|stop| stop.report_entry())
        .collect::<Vec<_>>();
    // Re-read the record rather than write back the copy loaded before the
    // stop: `write` replaces the whole file, and other writers — a supervisor
    // recording its startup phase, `rocm`'s liveness refresh, a restart — may
    // have persisted something while the stop ran. Only this stop's own changes
    // are applied on top of what is there now.
    let mut record = find_managed_service(paths, service_id)?;
    // The verdict covers only the processes this stop actually handled. If the
    // record names different ones now — a restart recorded fresh PIDs while the
    // stop was running — those are processes it never touched, and claiming the
    // service stopped, clearing their PIDs or dropping the key they serve with
    // would each be false.
    //
    // An engine `Stop` that ended its process but could not confirm the processes
    // under it gone decides as well, for any engine: it has ended the recorded
    // process by the time the PIDs are signalled, so the pass below finds it gone
    // and cannot see what was under it. vLLM's `EngineCore` worker is that case.
    let engine_left_descendants_unconfirmed = matches!(
        &engine_stop,
        Some(Ok(response)) if response.descendants_unconfirmed
    );
    let engine_stop_confirms = (!rocm_core::engine_stop_decides_confirmation(&stopping.engine)
        || engine_stop.as_ref().is_some_and(Result::is_ok))
        && !engine_left_descendants_unconfirmed;
    let all_stopped = stops.iter().all(|stop| stop.stopped())
        && record.is_covered_by_stop_of(&stopping)
        && engine_stop_confirms;
    // A PID whose identity cannot be read at all — `/proc/<pid>/stat`
    // unreadable while `kill(pid, 0)` still answers: another uid, `hidepid`, an
    // LSM — comes back `Unverified`, which never counts as stopped. Nor can it
    // be forced: `terminate_verified` returns before it consults `force`, so a
    // service holding such a PID stays unconfirmed and cannot be stopped from
    // the CLI at all. Deliberate: signalling a process nobody could identify is
    // the blind kill the identity check exists to prevent.
    // Claim a stop only when every recorded process is confirmed gone, and
    // otherwise record that one was *asked for*. `rocm services stop`
    // (`stop_internal_managed_service`) keeps the same contract on these same
    // records — marker persisted before anything is signalled, then status,
    // marker and key changed only on a confirmed stop — so a daemon watching
    // either one sees the same thing. Clearing the recorded PIDs below is this
    // stop's alone.
    if all_stopped {
        record.status = "stopped".to_owned();
        // Moved, not dropped — the same move `rocm services stop` makes on its
        // confirmed path, and for the same reason. Since
        // `managed_service_stop_was_requested` stopped accepting
        // `status == "stopped"` as proof (a liveness reconciliation writes that
        // for a record whose pids are merely gone), this marker is the *only*
        // evidence a death was asked for. Clearing it here left a daemon- or
        // `rocm dash`-initiated stop with no evidence at all, so it read as a
        // crash and was stamped `failed` — the exact symptom ROCMAI-541 exists
        // to remove, reintroduced through the one stop path that is not
        // `rocm services stop`.
        //
        // Guarded, like the identical move in `service_control.rs` and
        // `managed_service_status.rs`: a concurrent listing's liveness refresh
        // may have settled this stop first. `.take()` on an already-emptied
        // field yields `None`, and assigning that over a `settled_stop_unix_ms`
        // the refresh had just written correctly erases the only durable
        // evidence the death was asked for, leaving both fields unset — which
        // reads as a crash. That is this change's own defect, reachable through
        // the one stop path its table did not name.
        if let Some(requested) = record.stop_requested_unix_ms.take() {
            record.settled_stop_unix_ms = Some(requested);
        }
        // Recorded PIDs go stale the instant their processes exit, and a stale
        // PID is exactly what the identity check exists to catch — so do not
        // leave one behind for the next stop to find. The same call
        // `rocm services stop` makes on its confirmed path.
        record.clear_recorded_processes();
    } else {
        // The recorded PIDs stay: an unconfirmed survivor is still the
        // service's, and the record is what names it.
        //
        // The marker that tells a service the operator stopped from one that
        // merely crashed. While it is set the daemon will not recover the
        // service (`stop_requested`), so an unconfirmed stop is not undone.
        //
        // It is also what the deferred key cleanup keys on — but that cleanup
        // lives in the `rocm` binary (`settle_pending_stop_key_cleanup`, run by
        // its liveness refresh), not here. A caller that only ever drives
        // `rocmd` keeps both the marker and the key on disk until a later stop
        // confirms; that confirmation is only as good as the check above it,
        // which cannot see a survivor under a dead recorded root.
        record.stop_requested_unix_ms = Some(requested_at);
    }
    record.write()?;
    // Drop the owner-only endpoint key file with the service, rather than stranding a
    // plaintext secret on disk for something that is no longer running.
    // Best-effort and idempotent: a missing key file is not an error, so a
    // loopback service that never had one, and a repeated stop, both pass
    // through here harmlessly.
    //
    // Gated, because an unconfirmed stop may have left the engine alive and
    // still enforcing that key — and this is the only copy. Discarding it would
    // lock the CLI's own probes, chat and service discovery out of a service
    // that is otherwise fine, with no way to re-mint it. The marker written
    // above defers the cleanup instead; see there for who performs it.
    if all_stopped {
        // With any staged copy a store killed before publishing left beside it.
        rocm_engine_protocol::remove_endpoint_key_files(paths, service_id);
    }
    Ok(json!({
        "service": record,
        "signaled_pids": signaled_pids,
        "force_signaled_pids": force_signaled_pids,
        "skipped_pids": skipped_pids,
        "pid_outcomes": pid_outcomes,
        "engine_stop": engine_stop_report(engine_stop),
        "stopped": all_stopped,
    }))
}

/// The engine `Stop` outcome as it appears in a stop report; `null` when no
/// engine `Stop` was sent.
fn engine_stop_report(engine_stop: Option<Result<StopResponse>>) -> Value {
    match engine_stop {
        None => Value::Null,
        Some(Ok(response)) => json!({
            "attempted": true,
            "stopped": response.stopped,
            "graceful": response.graceful,
            "descendants_unconfirmed": response.descendants_unconfirmed,
        }),
        Some(Err(error)) => json!({
            "attempted": true,
            "error": error.to_string(),
        }),
    }
}

/// Whether a [`stop_managed_service`] report confirms that every recorded
/// process is gone. A report without the verdict counts as unconfirmed, so a
/// caller can never mistake a missing field for a completed stop.
pub(crate) fn stop_report_confirmed(report: &Value) -> bool {
    report.get("stopped").and_then(Value::as_bool) == Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::load_service_record;
    use crate::test_support::{UNCONFIRMED_STOP_PID, seed_keyed_service, temp_app_paths};
    use crate::watchers::stop_requested;
    use std::fs;
    #[cfg(unix)]
    use std::process::{Command as ProcessCommand, Stdio};

    #[test]
    fn stop_managed_service_removes_endpoint_key_file() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-removes-endpoint-key");
        paths.ensure()?;
        let current_pid = std::process::id();
        let service_id = "svc-endpoint-key-stop";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "0.0.0.0",
            11435,
            "managed",
            current_pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(current_pid);
        record.status = "ready".to_owned();
        record.write()?;

        let key_path = rocm_engine_protocol::endpoint_key_file_path(&paths, service_id);
        fs::create_dir_all(paths.services_dir())?;
        fs::write(&key_path, "secret-key")?;
        assert!(key_path.exists());
        // What a `rocm` store killed between staging and publishing leaves: a
        // second copy of the key, named by the shared atomic writer.
        let staged =
            rocm_core::atomic_write::stage_owner_only_file_unpublished(&key_path, b"secret-key")?;

        let result = stop_managed_service(&paths, service_id);
        // Observe the real filesystem state before the blanket temp-dir cleanup,
        // otherwise remove_dir_all would delete the key file and mask a missing
        // production cleanup (the regression this test guards).
        let key_removed = !key_path.exists();
        let staged_removed = !staged.exists();
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(
            value
                .get("service")
                .and_then(|service| service.get("status"))
                .and_then(Value::as_str),
            Some("stopped")
        );
        assert!(key_removed, "endpoint key file must be removed after stop");
        assert!(staged_removed, "a staged copy of the key must go with it");
        Ok(())
    }

    #[test]
    fn stop_managed_service_without_endpoint_key_file_succeeds() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-no-endpoint-key");
        paths.ensure()?;
        let current_pid = std::process::id();
        let service_id = "svc-no-endpoint-key-stop";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11435,
            "managed",
            current_pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(current_pid);
        record.status = "ready".to_owned();
        record.write()?;

        // Loopback service: no endpoint key file was ever written for it.
        let key_path = rocm_engine_protocol::endpoint_key_file_path(&paths, service_id);
        assert!(!key_path.exists());

        let result = stop_managed_service(&paths, service_id);
        let reloaded = crate::persistence::load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(
            value
                .get("service")
                .and_then(|service| service.get("status"))
                .and_then(Value::as_str),
            Some("stopped")
        );
        assert_eq!(reloaded?.status, "stopped");
        assert!(!key_path.exists());
        Ok(())
    }

    /// Look up the reported outcome for `pid` in a stop result.
    #[cfg(unix)]
    fn stop_outcome_for_pid(value: &Value, pid: u32) -> Option<String> {
        value
            .get("pid_outcomes")?
            .as_array()?
            .iter()
            .find(|entry| entry.get("pid").and_then(Value::as_u64) == Some(u64::from(pid)))?
            .get("outcome")?
            .as_str()
            .map(ToOwned::to_owned)
    }

    #[cfg(unix)]
    fn pids_in(value: &Value, key: &str) -> Vec<u64> {
        value
            .get(key)
            .and_then(Value::as_array)
            .map(|pids| pids.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default()
    }

    /// A PID whose recorded start-time no longer matches the kernel's belongs to
    /// a different process: the recorded service already exited and its PID was
    /// recycled. The stop must refuse it rather than signal a stranger.
    ///
    /// Linux-only: it stages the bystander with `sleep` and offsets its token
    /// read from `/proc`. The same refusal on Windows, where the token is the
    /// process creation time, is asserted in `rocm-core`'s `proc_lifecycle`
    /// tests (`terminate_recorded_pid_refuses_a_pid_whose_recorded_identity_no_longer_matches`
    /// and its Windows-only neighbour) and by scenario `service-stop-08`.
    #[cfg(target_os = "linux")]
    #[test]
    fn stop_managed_service_refuses_a_pid_whose_recorded_identity_no_longer_matches() -> Result<()>
    {
        let (root, paths) = temp_app_paths("stop-stale-pid-identity");
        paths.ensure()?;

        let mut bystander = ProcessCommand::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let bystander_pid = bystander.id();
        let live_ticks =
            rocm_core::process_start_ticks(bystander_pid).context("read start ticks")?;
        let recorded_ticks = live_ticks.wrapping_add(1);

        let recorded_identity =
            rocm_core::ProcessIdentity::new(bystander_pid, Some(recorded_ticks));
        assert_eq!(
            rocm_core::identity_state(&recorded_identity),
            rocm_core::IdentityState::Recycled,
            "precondition: the recorded identity must be refutable"
        );

        let service_id = "svc-stale-pid-identity";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11439,
            "managed",
            bystander_pid,
            None,
            None,
            None,
        );
        record.supervisor_start_ticks = Some(recorded_ticks);
        record.status = "ready".to_owned();
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        let exited = bystander.try_wait()?;
        let _ = bystander.kill();
        let _ = bystander.wait();
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert!(
            !pids_in(&value, "signaled_pids").contains(&u64::from(bystander_pid)),
            "a refuted PID must never be signalled: {value}"
        );
        assert!(
            exited.is_none(),
            "the unrelated live process must survive the stop"
        );
        assert!(
            pids_in(&value, "skipped_pids").contains(&u64::from(bystander_pid)),
            "a refuted PID must be reported as skipped: {value}"
        );
        // Refuted is not the same as absent, and the result must say which.
        assert_eq!(
            stop_outcome_for_pid(&value, bystander_pid).as_deref(),
            Some("identity_mismatch"),
            "{value}"
        );
        Ok(())
    }

    /// The blast radius of a refuted PID is not limited to the PID itself: the
    /// stop used to expand each recorded PID into its *current* descendants, so
    /// a recycled PID dragged that process's whole subtree into the kill set.
    ///
    /// Linux-only for the same reason as the test above: the refuted identity it
    /// starts from cannot exist on a platform without `/proc` start-times.
    #[cfg(target_os = "linux")]
    #[test]
    fn stop_managed_service_leaves_the_subtree_of_a_refuted_pid_running() -> Result<()> {
        use std::io::{BufRead, BufReader};

        let (root, paths) = temp_app_paths("stop-stale-pid-subtree");
        paths.ensure()?;

        // A parent with a child of its own, standing in for any unrelated
        // process tree that happens to hold the recorded PID.
        let mut parent = ProcessCommand::new("sh")
            .args(["-c", "sleep 60 & echo $!; wait"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut line = String::new();
        BufReader::new(parent.stdout.take().context("piped stdout")?).read_line(&mut line)?;
        let child_pid: u32 = line.trim().parse().context("child pid")?;
        let parent_pid = parent.id();

        let recorded_ticks = rocm_core::process_start_ticks(parent_pid)
            .context("start ticks")?
            .wrapping_add(1);

        let service_id = "svc-stale-pid-subtree";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11440,
            "managed",
            parent_pid,
            None,
            None,
            None,
        );
        record.supervisor_start_ticks = Some(recorded_ticks);
        record.status = "ready".to_owned();
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        let child_running = rocm_core::process_is_running(child_pid);
        let _ = parent.kill();
        let _ = parent.wait();
        let _ = ProcessCommand::new("kill")
            .args(["-KILL", &child_pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert!(
            !pids_in(&value, "signaled_pids").contains(&u64::from(child_pid)),
            "a descendant of a refuted PID must never be signalled: {value}"
        );
        assert!(
            child_running,
            "the unrelated process subtree must survive the stop"
        );
        Ok(())
    }

    /// A PID that is simply not running is a different situation from one that
    /// is running as somebody else, and the result must let a caller tell them
    /// apart: nothing was signalled in either case, but only the refuted one
    /// means "this PID is now owned by an unrelated process".
    #[cfg(unix)]
    #[test]
    fn stop_managed_service_reports_an_absent_pid_as_already_gone() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-absent-pid");
        paths.ensure()?;

        // Far above any attainable pid_max, so it cannot be live.
        let absent_pid = 999_999_999;
        let service_id = "svc-absent-pid";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11441,
            "managed",
            absent_pid,
            None,
            None,
            None,
        );
        record.status = "ready".to_owned();
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert!(
            !pids_in(&value, "signaled_pids").contains(&u64::from(absent_pid)),
            "{value}"
        );
        assert_eq!(
            stop_outcome_for_pid(&value, absent_pid).as_deref(),
            Some("already_gone"),
            "{value}"
        );
        Ok(())
    }

    /// A completed stop must not leave the PIDs it just terminated in the
    /// record. They are stale the instant the processes exit, and a second stop
    /// (or any later one) would re-signal whatever the kernel has since handed
    /// those numbers to.
    #[cfg(unix)]
    #[test]
    fn stop_managed_service_clears_recorded_pids_once_the_processes_are_gone() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-clears-recorded-pids");
        paths.ensure()?;

        let mut child = ProcessCommand::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let child_pid = child.id();

        // No start-ticks: a record written before identity was captured. These
        // are exactly the records for which a stale PID cannot be refuted, so
        // clearing the PIDs is the only thing standing between a repeat stop
        // and an unrelated process.
        let service_id = "svc-clears-recorded-pids";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11442,
            "managed",
            child_pid,
            None,
            None,
            None,
        );
        record.status = "ready".to_owned();
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        let reloaded = load_service_record(&paths, service_id);
        let _ = child.kill();
        let _ = child.wait();
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert!(
            pids_in(&value, "signaled_pids").contains(&u64::from(child_pid)),
            "precondition: the recorded process must have been stopped: {value}"
        );
        assert_eq!(value.get("stopped").and_then(Value::as_bool), Some(true));

        let reloaded = reloaded?;
        assert_eq!(
            reloaded.supervisor_pid, 0,
            "a confirmed stop must clear the supervisor PID"
        );
        assert_eq!(
            reloaded.engine_pid, None,
            "a confirmed stop must clear the engine PID"
        );
        Ok(())
    }

    /// A confirmed stop closes out the pending-stop protocol it shares with
    /// `rocm services stop`: the deferred-cleanup marker is for a stop that
    /// could *not* be confirmed, so leaving one set behind a completed stop
    /// would keep asking `rocm`'s liveness refresh to finish work that is done.
    ///
    /// `rocmd` never wrote this field at all before it could tell a completed
    /// stop from an attempted one, so a marker left by `rocm` outlived a `rocmd`
    /// stop of the same service.
    #[cfg(unix)]
    #[test]
    fn a_confirmed_stop_clears_the_pending_stop_marker() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-clears-pending-marker");
        paths.ensure()?;

        let service_id = "svc-pending-marker";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11445,
            "managed",
            // Not running, so the stop is confirmed without signalling anything.
            999_999_999,
            None,
            None,
            None,
        );
        record.status = "ready".to_owned();
        record.stop_requested_unix_ms = Some(1);
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(value.get("stopped").and_then(Value::as_bool), Some(true));
        let reloaded = reloaded?;
        assert_eq!(reloaded.status, "stopped");
        assert_eq!(
            reloaded.stop_requested_unix_ms, None,
            "a confirmed stop must clear the deferred-cleanup marker"
        );
        // Cleared, but not lost: it moves to `settled_stop_unix_ms`, which is
        // the only evidence left that this death was asked for.
        // `managed_service_stop_was_requested` no longer accepts
        // `status == "stopped"` as proof, because a liveness reconciliation
        // writes that for a record whose pids are merely gone — so a daemon or
        // `rocm dash` stop that dropped the marker here would be read as a
        // crash and stamped `failed`. `rocm services stop` makes the same move;
        // the two paths have to agree or one of them reports every stop as a
        // crash.
        // Presence, not the planted value: the stop re-stamps
        // `stop_requested_unix_ms` with its own `requested_at` before
        // signalling anything, so what lands here is that timestamp rather
        // than the `Some(1)` seeded above.
        assert!(
            reloaded.settled_stop_unix_ms.is_some(),
            "the marker must be moved, not dropped, or this stop reads as a crash"
        );
        Ok(())
    }

    /// The stop request is on disk for the whole of the stop, not only once it
    /// ends: a stop can take tens of seconds, and recovery must not restart the
    /// service partway through it.
    #[test]
    fn the_stop_request_is_recorded_before_any_process_is_signalled() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-request-before-signal");
        paths.ensure()?;
        let service_id = "svc-stop-request-before-signal";
        seed_keyed_service(&paths, service_id, 11452)?;

        let seen_during_stop = std::cell::Cell::new(None);
        let result = stop_managed_service_with(&paths, service_id, |_| {
            seen_during_stop.set(Some(
                load_service_record(&paths, service_id).map(|record| stop_requested(&record)),
            ));
            rocm_core::TerminationOutcome::Graceful
        });
        fs::remove_dir_all(root).ok();

        result?;
        assert!(
            seen_during_stop
                .take()
                .context("the stop never reached a termination")??,
            "the stop request must be on disk while the processes are being stopped"
        );
        Ok(())
    }

    /// Seeds a keyed service and relabels it as belonging to `engine`.
    fn seed_service_for_engine(
        paths: &AppPaths,
        service_id: &str,
        port: u16,
        engine: &str,
    ) -> Result<()> {
        seed_keyed_service(paths, service_id, port)?;
        let mut record = load_service_record(paths, service_id)?;
        record.engine = engine.to_owned();
        record.write()
    }

    /// A container-backed service (`aim`) has no process whose exit proves it
    /// stopped, so a stop must send the engine a `Stop` and report its result.
    #[test]
    fn stopping_an_aim_service_sends_the_engine_a_forced_stop() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-aim-sends-engine-stop");
        paths.ensure()?;
        let service_id = "svc-stop-aim-sends-engine-stop";
        seed_service_for_engine(&paths, service_id, 11460, "aim")?;
        let requested = std::cell::RefCell::new(Vec::new());

        let result = stop_managed_service_via(
            &paths,
            service_id,
            |_| rocm_core::TerminationOutcome::Graceful,
            |_, record| {
                requested
                    .borrow_mut()
                    .push((record.engine.clone(), record.service_id.clone()));
                Ok(StopResponse {
                    stopped: true,
                    graceful: false,
                    descendants_unconfirmed: false,
                })
            },
        );
        fs::remove_dir_all(root).ok();

        let report = result?;
        assert_eq!(
            requested.into_inner(),
            vec![("aim".to_owned(), service_id.to_owned())]
        );
        assert_eq!(report["stopped"], true);
        assert_eq!(report["engine_stop"]["attempted"], true);
        assert_eq!(report["engine_stop"]["stopped"], true);
        Ok(())
    }

    /// If the container cannot be stopped the service is still running, however
    /// cleanly its supervisor process went away.
    #[test]
    fn a_failed_engine_stop_leaves_an_aim_service_unconfirmed() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-aim-engine-stop-fails");
        paths.ensure()?;
        let service_id = "svc-stop-aim-engine-stop-fails";
        seed_service_for_engine(&paths, service_id, 11461, "aim")?;

        let result = stop_managed_service_via(
            &paths,
            service_id,
            |_| rocm_core::TerminationOutcome::Graceful,
            |_, _| anyhow::bail!("docker kill failed"),
        );
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let report = result?;
        assert_eq!(report["stopped"], false);
        assert!(
            report["engine_stop"]["error"]
                .as_str()
                .is_some_and(|error| error.contains("docker kill failed")),
            "{report}"
        );
        let reloaded = reloaded?;
        assert_ne!(reloaded.status, "stopped");
        assert!(reloaded.stop_requested_unix_ms.is_some());
        Ok(())
    }

    /// A PID-supervised engine whose own `Stop` ended its process but could not
    /// confirm the processes under it gone (vLLM and its `EngineCore` worker): the
    /// recorded-PID pass then finds the process already gone, which is a stop, and
    /// the engine's word is what keeps the service unconfirmed. The record, its
    /// stop request and the key are kept for the liveness refresh, and the report
    /// says why.
    #[test]
    fn an_engine_stop_that_could_not_confirm_its_descendants_leaves_the_stop_unconfirmed()
    -> Result<()> {
        let (root, paths) = temp_app_paths("stop-engine-descendants-unconfirmed");
        paths.ensure()?;
        let service_id = "svc-stop-engine-descendants-unconfirmed";
        seed_service_for_engine(&paths, service_id, 11464, "vllm")?;
        let key_path = rocm_engine_protocol::endpoint_key_file_path(&paths, service_id);
        fs::create_dir_all(paths.services_dir())?;
        fs::write(&key_path, "secret-key")?;

        let report = stop_managed_service_via(
            &paths,
            service_id,
            |_| rocm_core::TerminationOutcome::AlreadyGone,
            |_, _| {
                Ok(StopResponse {
                    stopped: false,
                    graceful: false,
                    descendants_unconfirmed: true,
                })
            },
        );
        let reloaded = load_service_record(&paths, service_id);
        let key_kept = key_path.exists();
        fs::remove_dir_all(root).ok();

        let report = report?;
        assert_eq!(report["stopped"], false, "{report}");
        assert_eq!(report["engine_stop"]["descendants_unconfirmed"], true);
        let reloaded = reloaded?;
        assert_ne!(reloaded.status, "stopped");
        assert!(reloaded.stop_requested_unix_ms.is_some());
        assert!(key_kept, "an unconfirmed stop keeps the key");
        Ok(())
    }

    /// Lemonade is unloaded over HTTP by `rocm services stop`, never sent an
    /// engine `Stop`; this path must not newly start doing so. A PID-supervised
    /// engine gets the `Stop` but its PIDs stay authoritative for the verdict.
    #[test]
    fn engine_stop_is_skipped_for_lemonade_and_advisory_for_pid_engines() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-engine-stop-policy");
        paths.ensure()?;
        seed_service_for_engine(&paths, "svc-stop-policy-lemonade", 11462, "lemonade")?;
        seed_service_for_engine(&paths, "svc-stop-policy-vllm", 11463, "vllm")?;

        let lemonade = stop_managed_service_via(
            &paths,
            "svc-stop-policy-lemonade",
            |_| rocm_core::TerminationOutcome::Graceful,
            |_, _| panic!("lemonade must not be sent an engine Stop"),
        );
        let vllm = stop_managed_service_via(
            &paths,
            "svc-stop-policy-vllm",
            |_| rocm_core::TerminationOutcome::Graceful,
            |_, _| anyhow::bail!("engine unreachable"),
        );
        fs::remove_dir_all(root).ok();

        let lemonade = lemonade?;
        assert_eq!(lemonade["stopped"], true);
        assert!(lemonade["engine_stop"].is_null());
        let vllm = vllm?;
        assert_eq!(
            vllm["stopped"], true,
            "the PIDs decide for a process engine"
        );
        assert!(vllm["engine_stop"]["error"].is_string());
        Ok(())
    }

    /// The stop applies its result to the record as it is *after* the stop, not
    /// to the copy it loaded before: anything another writer persisted in the
    /// meantime survives.
    #[test]
    fn a_stop_keeps_what_another_writer_persisted_while_it_ran() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-keeps-concurrent-write");
        paths.ensure()?;
        let service_id = "svc-stop-keeps-concurrent-write";
        let key_path = seed_keyed_service(&paths, service_id, 11453)?;

        let result = stop_managed_service_with(&paths, service_id, |_| {
            let mut on_disk = load_service_record(&paths, service_id).expect("record");
            on_disk.startup_phase = Some("loading".to_owned());
            on_disk.write().expect("concurrent write");
            rocm_core::TerminationOutcome::Graceful
        });
        let key_removed = !key_path.exists();
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        assert_eq!(result?.get("stopped").and_then(Value::as_bool), Some(true));
        let reloaded = reloaded?;
        assert_eq!(reloaded.status, "stopped");
        assert_eq!(
            reloaded.startup_phase.as_deref(),
            Some("loading"),
            "a write made during the stop must not be discarded"
        );
        assert!(key_removed);
        Ok(())
    }

    /// If the record names different processes once the stop is over — a
    /// restart recorded fresh PIDs while it ran — those are live processes the
    /// stop never touched. It must not claim the service stopped, clear their
    /// PIDs, or drop the key they serve with.
    #[test]
    fn a_stop_does_not_clear_processes_recorded_while_it_ran() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-keeps-restarted-pids");
        paths.ensure()?;
        let service_id = "svc-stop-keeps-restarted-pids";
        let key_path = seed_keyed_service(&paths, service_id, 11454)?;
        let restarted_pid = UNCONFIRMED_STOP_PID - 1;

        let result = stop_managed_service_with(&paths, service_id, |_| {
            let mut on_disk = load_service_record(&paths, service_id).expect("record");
            on_disk.supervisor_pid = restarted_pid;
            on_disk.supervisor_start_ticks = Some(42);
            on_disk.write().expect("concurrent restart write");
            rocm_core::TerminationOutcome::Graceful
        });
        let key_kept = key_path.exists();
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(
            value.get("stopped").and_then(Value::as_bool),
            Some(false),
            "the processes now recorded were never stopped: {value}"
        );
        let reloaded = reloaded?;
        assert_eq!(reloaded.status, "ready");
        assert_eq!(reloaded.supervisor_pid, restarted_pid);
        assert_eq!(reloaded.supervisor_start_ticks, Some(42));
        assert!(reloaded.stop_requested_unix_ms.is_some());
        assert!(key_kept, "the restarted service's key must be kept");
        Ok(())
    }

    /// A `rocm` listing that sees every process gone completes the pending stop
    /// and persists it (marker and key cleared, recorded processes forgotten,
    /// `stopped`), possibly before this stop reads the record again. That record
    /// names no process, which is not a restart: the stop is still confirmed and
    /// the marker is not put back. The write below is exactly the one the
    /// listing's cleanup makes (it lives in the `rocm` binary, which this crate
    /// cannot call; `rocm` has the test that runs the real refresh).
    #[test]
    fn a_stop_completed_by_a_concurrent_listing_is_still_confirmed() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-listing-completed-it");
        paths.ensure()?;
        let service_id = "svc-stop-listing-completed-it";
        let key_path = seed_keyed_service(&paths, service_id, 11455)?;

        let result = stop_managed_service_with(&paths, service_id, |_| {
            let mut on_disk = load_service_record(&paths, service_id).expect("record");
            on_disk.clear_recorded_processes();
            on_disk.stop_requested_unix_ms = None;
            on_disk.status = "stopped".to_owned();
            on_disk.write().expect("concurrent listing write");
            rocm_core::TerminationOutcome::Graceful
        });
        let key_removed = !key_path.exists();
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(
            value.get("stopped").and_then(Value::as_bool),
            Some(true),
            "{value}"
        );
        let reloaded = reloaded?;
        assert_eq!(reloaded.status, "stopped");
        assert_eq!(
            reloaded.stop_requested_unix_ms, None,
            "a confirmed stop does not put the marker back"
        );
        assert!(key_removed);
        Ok(())
    }

    /// The listing's cleanup of an empty record (see above) leaves a `starting` or
    /// `failed` record at its status with the marker gone and the marker's stamp
    /// kept: that is the stop's own marker consumed, not a relaunch, so the stop
    /// is confirmed. A record naming no process has no PID to terminate, so the
    /// per-PID callback never runs; the engine `Stop` does (for every engine but
    /// lemonade), and that is where the listing's write is made, with an assertion
    /// that it happened. `rocm` has the test that runs the real refresh.
    #[test]
    fn a_stop_of_an_empty_record_whose_marker_a_listing_consumed_is_still_confirmed() -> Result<()>
    {
        for status in ["starting", "failed"] {
            let (root, paths) = temp_app_paths(&format!("stop-empty-listing-{status}"));
            paths.ensure()?;
            let service_id = "svc-stop-empty-listing";
            let key_path = seed_keyed_service(&paths, service_id, 11457)?;
            let mut empty = load_service_record(&paths, service_id)?;
            empty.clear_recorded_processes();
            status.clone_into(&mut empty.status);
            empty.write()?;
            let interleaved = std::cell::Cell::new(false);

            let result = stop_managed_service_via(
                &paths,
                service_id,
                |_| unreachable!("a record naming no process has no PID to terminate"),
                |_, _| {
                    let mut on_disk = load_service_record(&paths, service_id).expect("record");
                    assert!(on_disk.stop_requested_unix_ms.is_some(), "{status}");
                    on_disk.settled_stop_unix_ms = on_disk.stop_requested_unix_ms.take();
                    on_disk.write().expect("concurrent listing write");
                    interleaved.set(true);
                    Ok(StopResponse {
                        stopped: true,
                        graceful: true,
                        descendants_unconfirmed: false,
                    })
                },
            );
            let key_removed = !key_path.exists();
            let reloaded = load_service_record(&paths, service_id);
            fs::remove_dir_all(root).ok();

            assert!(interleaved.get(), "{status}: premise: the listing ran");
            let value = result?;
            assert_eq!(
                value.get("stopped").and_then(Value::as_bool),
                Some(true),
                "{status}: {value}"
            );
            let reloaded = reloaded?;
            assert_eq!(reloaded.status, "stopped", "{status}");
            assert_eq!(reloaded.stop_requested_unix_ms, None, "{status}");
            // The field the guarded marker move exists to protect. An empty
            // `stop_requested_unix_ms` here means a concurrent listing settled
            // this stop first; an unguarded `take()`-and-assign writes that
            // `None` over the `settled_stop_unix_ms` the listing had just
            // written, leaving both unset — which reads as a crash. Without
            // this assertion the unguarded form, which did ship earlier in this
            // PR before being caught, passes every test in this file unchanged.
            assert!(
                reloaded.settled_stop_unix_ms.is_some(),
                "{status}: the stop's durable evidence must survive a listing \
                 that consumed the live marker first"
            );
            assert!(key_removed, "{status}");
        }
        Ok(())
    }

    /// A restart that has begun launching but recorded no process yet reads
    /// `starting` with nothing named: not the stop completing, so the stop does
    /// not claim it or drop the key.
    #[test]
    fn a_stop_does_not_claim_a_restart_that_has_recorded_no_process_yet() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-restart-in-flight");
        paths.ensure()?;
        let service_id = "svc-stop-restart-in-flight";
        let key_path = seed_keyed_service(&paths, service_id, 11456)?;

        let result = stop_managed_service_with(&paths, service_id, |_| {
            let mut on_disk = load_service_record(&paths, service_id).expect("record");
            on_disk.clear_recorded_processes();
            on_disk.stop_requested_unix_ms = None;
            on_disk.status = "starting".to_owned();
            on_disk.write().expect("concurrent restart write");
            rocm_core::TerminationOutcome::Graceful
        });
        let key_kept = key_path.exists();
        let reloaded = load_service_record(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        assert_eq!(
            value.get("stopped").and_then(Value::as_bool),
            Some(false),
            "{value}"
        );
        assert_eq!(reloaded?.status, "starting");
        assert!(key_kept, "the restarting service's key must be kept");
        Ok(())
    }

    /// A launcher that is also the server is recorded under both roles. The
    /// stop handles that PID once, and must report it under both.
    #[test]
    fn a_pid_recorded_as_supervisor_and_engine_is_reported_under_both_roles() -> Result<()> {
        let (root, paths) = temp_app_paths("stop-aliased-pid-role");
        paths.ensure()?;
        // Not running, so the stop confirms it without signalling anything.
        let aliased_pid = 999_999_999;
        let service_id = "svc-aliased-pid-role";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11449,
            "managed",
            aliased_pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(aliased_pid);
        record.status = "ready".to_owned();
        record.write()?;

        let result = stop_managed_service(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let value = result?;
        let outcomes = value
            .get("pid_outcomes")
            .and_then(Value::as_array)
            .context("pid_outcomes")?;
        assert_eq!(outcomes.len(), 1, "{value}");
        assert_eq!(
            outcomes[0].get("role").and_then(Value::as_str),
            Some("supervisor_and_engine"),
            "{value}"
        );
        Ok(())
    }

    // ---- This module's stop, through the routine it shares with `rocm`. ----
    //
    // The routine itself (visiting order, start-time pairing, the `self` row,
    // the per-outcome classification, the Windows tree-kill step) is tested in
    // `rocm-core`'s `proc_lifecycle.rs`. These check that this caller reaches it
    // and reports what it returns. The termination is a stand-in throughout, so
    // no process is signalled and the tests behave the same on every host.

    const SUPERVISOR_PID: u32 = 999_999_998;
    const ENGINE_PID: u32 = 999_999_997;

    /// Plant a record naming `supervisor` and `engine`, with the given start-time
    /// tokens, and return the paths it lives under.
    fn plant_record_naming(
        name: &str,
        supervisor: u32,
        supervisor_ticks: Option<u64>,
        engine: Option<u32>,
        engine_ticks: Option<u64>,
    ) -> Result<(crate::test_support::TestRoot, AppPaths, &'static str)> {
        let (root, paths) = temp_app_paths(name);
        paths.ensure()?;
        let service_id = "svc-stop-through-the-shared-routine";
        let mut record = ManagedServiceRecord::new(
            &paths,
            service_id,
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            9,
            "managed",
            supervisor,
            None,
            None,
            None,
        );
        record.supervisor_start_ticks = supervisor_ticks;
        record.engine_pid = engine;
        record.engine_start_ticks = engine_ticks;
        record.status = "ready".to_owned();
        record.write()?;
        Ok((root, paths, service_id))
    }

    fn pids_listed(report: &Value, key: &str) -> Vec<u64> {
        report[key]
            .as_array()
            .unwrap_or_else(|| panic!("no `{key}` in {report}"))
            .iter()
            .filter_map(Value::as_u64)
            .collect()
    }

    #[test]
    fn a_stop_terminates_the_supervisor_then_the_engine_each_with_its_own_start_time() -> Result<()>
    {
        let (root, paths, service_id) = plant_record_naming(
            "stop-order",
            SUPERVISOR_PID,
            Some(11),
            Some(ENGINE_PID),
            Some(22),
        )?;
        let seen = std::cell::RefCell::new(Vec::new());

        let report = stop_managed_service_with(&paths, service_id, |identity| {
            seen.borrow_mut().push(*identity);
            rocm_core::TerminationOutcome::Graceful
        });
        fs::remove_dir_all(root).ok();

        let report = report?;
        assert_eq!(
            seen.into_inner(),
            vec![
                rocm_core::ProcessIdentity::new(SUPERVISOR_PID, Some(11)),
                rocm_core::ProcessIdentity::new(ENGINE_PID, Some(22)),
            ]
        );
        assert_eq!(
            report["pid_outcomes"],
            json!([
                {"pid": SUPERVISOR_PID, "role": "supervisor", "outcome": "graceful"},
                {"pid": ENGINE_PID, "role": "engine", "outcome": "graceful"},
            ])
        );
        assert_eq!(
            pids_listed(&report, "signaled_pids"),
            vec![u64::from(SUPERVISOR_PID), u64::from(ENGINE_PID)]
        );
        Ok(())
    }

    /// The stopping process's own PID is reported as `self`, never handed to the
    /// termination, and does not stand in the way of a confirmed stop.
    #[test]
    fn a_stop_reports_its_own_pid_as_self_and_skips_it() -> Result<()> {
        let own = std::process::id();
        let (root, paths, service_id) =
            plant_record_naming("stop-own-pid", own, None, Some(ENGINE_PID), None)?;
        let seen = std::cell::RefCell::new(Vec::new());

        let report = stop_managed_service_with(&paths, service_id, |identity| {
            seen.borrow_mut().push(identity.pid);
            rocm_core::TerminationOutcome::Graceful
        });
        fs::remove_dir_all(root).ok();

        let report = report?;
        assert_eq!(seen.into_inner(), vec![ENGINE_PID]);
        assert_eq!(
            report["pid_outcomes"][0],
            json!({"pid": own, "role": "supervisor", "outcome": "self"})
        );
        assert_eq!(pids_listed(&report, "skipped_pids"), vec![u64::from(own)]);
        assert_eq!(
            pids_listed(&report, "signaled_pids"),
            vec![u64::from(ENGINE_PID)]
        );
        assert_eq!(report["stopped"], true);
        Ok(())
    }

    #[test]
    fn a_stop_sorts_each_outcome_into_the_signaled_forced_and_skipped_lists() -> Result<()> {
        use rocm_core::TerminationOutcome::{
            AlreadyGone, DescendantsUnconfirmed, Forced, Graceful, IdentityMismatch, TimedOut,
            TreeNotSeen, Unverified,
        };
        // (outcome, signaled, forced, skipped, stopped)
        let expected = [
            (AlreadyGone, false, false, true, true),
            (IdentityMismatch, false, false, true, true),
            (Unverified, false, false, true, false),
            (Graceful, true, false, false, true),
            (Forced, true, true, false, true),
            (TimedOut, true, true, false, false),
            // The root went away, with what was under it not accounted for: after
            // `SIGKILL` it is force-signalled, after `SIGTERM` alone it is not.
            (DescendantsUnconfirmed, true, true, false, false),
            (TreeNotSeen, true, false, false, false),
        ];
        for (outcome, signaled, forced, skipped, stopped) in expected {
            let (root, paths, service_id) =
                plant_record_naming("stop-classes", SUPERVISOR_PID, None, None, None)?;

            let report = stop_managed_service_with(&paths, service_id, |_| outcome);
            fs::remove_dir_all(root).ok();

            let report = report?;
            let listed = |key| !pids_listed(&report, key).is_empty();
            assert_eq!(
                (
                    listed("signaled_pids"),
                    listed("force_signaled_pids"),
                    listed("skipped_pids"),
                    report["stopped"].as_bool()
                ),
                (signaled, forced, skipped, Some(stopped)),
                "{outcome:?}: {report}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_production_stop_reports_an_absent_pid_as_already_gone() -> Result<()> {
        let (root, paths, service_id) =
            plant_record_naming("stop-production-absent", SUPERVISOR_PID, None, None, None)?;

        let report = stop_managed_service(&paths, service_id);
        fs::remove_dir_all(root).ok();

        let report = report?;
        assert_eq!(report["pid_outcomes"][0]["outcome"], "already_gone");
        assert_eq!(report["stopped"], true);
        Ok(())
    }

    /// A second copy of the shared routine, or of its grace constant, is how the
    /// two binaries diverged in the first place; the shared one lives in
    /// `rocm-core`'s `proc_lifecycle.rs`. The needles are assembled so that this
    /// test does not match itself.
    #[test]
    fn this_module_carries_no_private_copy_of_the_shared_stop_routine() {
        let source = include_str!("service.rs");
        for needle in [
            ["const ", "MANAGED_STOP_GRACE"].concat(),
            ["fn ", "terminate_recorded_service_pids"].concat(),
            ["fn ", "terminate_recorded_pid"].concat(),
            ["Command::new(\"task", "kill\")"].concat(),
        ] {
            assert!(
                !source.contains(&needle),
                "`{needle}` is defined in `rocm-core`, not here"
            );
        }
    }

    /// A root that exited by itself before its tree could be taken down confirms
    /// the stop only through the record's other roles, as this caller folds
    /// them: the supervisor's own row is not enough, and the record, its PIDs,
    /// its stop marker and its key are kept unless the engine role is
    /// confirmed gone too.
    #[test]
    fn a_root_that_exited_alone_confirms_the_stop_only_when_the_engine_role_does() -> Result<()> {
        use rocm_core::TerminationOutcome::{ExitedBeforeTreeKill, Forced, TimedOut};

        for (engine, confirmed) in [(Forced, true), (TimedOut, false)] {
            let (root, paths, service_id) = plant_record_naming(
                "stop-root-exited-alone",
                SUPERVISOR_PID,
                None,
                Some(ENGINE_PID),
                None,
            )?;
            let key = rocm_engine_protocol::endpoint_key_file_path(&paths, service_id);
            fs::create_dir_all(paths.services_dir())?;
            fs::write(&key, "secret-key")?;

            let report = stop_managed_service_with(&paths, service_id, |identity| {
                if identity.pid == SUPERVISOR_PID {
                    ExitedBeforeTreeKill
                } else {
                    engine
                }
            })?;
            let record = find_managed_service(&paths, service_id)?;
            let key_kept = key.exists();
            fs::remove_dir_all(root).ok();

            assert_eq!(
                stop_report_confirmed(&report),
                confirmed,
                "{engine:?}: {report}"
            );
            assert_eq!(
                report["pid_outcomes"][0]["outcome"],
                if confirmed {
                    "already_gone"
                } else {
                    "exited_before_tree_kill"
                },
                "{engine:?}: {report}"
            );
            if confirmed {
                assert_eq!(record.status, "stopped");
                assert_eq!(
                    record.supervisor_pid, 0,
                    "the confirmed stop clears the PIDs"
                );
                assert!(!key_kept, "and the key");
            } else {
                assert_eq!(record.status, "ready", "{engine:?}");
                assert_eq!(record.supervisor_pid, SUPERVISOR_PID, "the PIDs are kept");
                assert!(
                    record.stop_requested_unix_ms.is_some(),
                    "the marker is kept"
                );
                assert!(key_kept, "the key is kept");
            }
        }
        Ok(())
    }

    /// A root that exited by itself with no other role recorded cannot be
    /// vouched for, so this caller does not clear the record on its say-so.
    #[test]
    fn a_lone_root_that_exited_alone_leaves_the_stop_unconfirmed() -> Result<()> {
        let (root, paths, service_id) = plant_record_naming(
            "stop-lone-root-exited-alone",
            SUPERVISOR_PID,
            None,
            None,
            None,
        )?;

        let report = stop_managed_service_with(&paths, service_id, |_| {
            rocm_core::TerminationOutcome::ExitedBeforeTreeKill
        })?;
        let record = find_managed_service(&paths, service_id)?;
        fs::remove_dir_all(root).ok();

        assert!(!stop_report_confirmed(&report), "{report}");
        assert_eq!(record.supervisor_pid, SUPERVISOR_PID);
        assert!(record.stop_requested_unix_ms.is_some());
        Ok(())
    }
}
