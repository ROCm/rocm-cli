// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What `rocm serve`'s summary reads from the engine, and when it may spend a probe.
//!
//! The device row is one decision, lifted out of `serve_cmd.rs` so that file stays
//! inside the module-size limit. It is a pure predicate over what the launch report
//! says happened, which is also what makes the cost — not just the rendered row —
//! assertable without a running engine. The `backend ROCm` row beside it reads the
//! service's record and spends no probe.

/// Whether the deployment summary may spend a device probe, given what the
/// launch report says happened.
///
/// `!already_running` is the load-bearing half, not a cosmetic echo of the
/// smoke test's gate. A service that was already running is `"ready"` by
/// definition, so keying on the status alone opens this on *every* repeat
/// `rocm serve` of a live model — and the probe is not free: on a miss it costs
/// `engine_ipc::SERVE_DEVICE_PROBE_BUDGET` plus one in-flight probe, about 14s
/// with Lemonade's 8s inference probe, paid sequentially before the summary's
/// remaining waits. That is a long stall bought for a row this command cannot
/// learn anything new for — the engine answered the same thing when the service
/// was launched, and a *running* service's device is what `rocm services list`
/// reads, with its own budget for exactly that.
///
/// `probe` is a closure rather than a value for that reason: on the reuse path
/// the cost must not be paid at all, which is what the unit test pins.
pub(crate) fn serve_device_probe_opens<T>(
    already_running: bool,
    status: &str,
    probe: impl FnOnce() -> Option<T>,
) -> Option<T> {
    (!already_running && status == "ready")
        .then(probe)
        .flatten()
}

/// The `device:` row for a launch this command just performed.
///
/// Pairs [`serve_device_probe_opens`]'s gate with the probe it gates, so
/// `serve_cmd.rs` carries the call rather than the reasoning — the same
/// module-size pressure this file was split out for.
///
/// Reads what the engine actually selected rather than guessing from the
/// pre-launch GPU plan: that plan's `gpu_indices` can be empty for a
/// Vulkan-only GPU ROCm/amd-smi never enumerates, even though the server is
/// running fine on it. Asked more than once, briefly, because
/// `engines/lemonade` answers `"unknown"` until its own inference probe
/// returns — a real window right after a launch reports ready. The wait is
/// bounded by `engine_ipc::SERVE_DEVICE_PROBE_BUDGET`, and `None` is a
/// supported answer: no `device:` row, and `rocm services list` shows it once
/// it can.
pub(crate) fn serve_device_after_launch(
    paths: &rocm_core::AppPaths,
    engine: &str,
    report: &crate::service_launch::ManagedLaunchReport,
) -> Option<String> {
    serve_device_probe_opens(report.already_running, &report.status, || {
        crate::engine_ipc::fetch_service_device_briefly(paths, engine, &report.service_id)
    })
}

/// The `backend ROCm` row for a service this command launched or reused (ROCMAI-790):
/// the ROCm version of its engine's GPU backend, as its record holds it.
///
/// Read from the record, which adopts the engine's own report from its state file
/// (`rocm_core::BACKEND_ROCM_VERSION_STATE_KEY`) each time the service is loaded,
/// and not from a model resolution made for this invocation. A resolution reads what
/// the engine would use now, so on a reused service it could name a backend that
/// service never started on after a reinstall; the record names the one it did, the
/// same value `rocm services list` and the dashboard read.
///
/// Spends no probe, so it is not gated like the `device:` row and is safe on the reuse
/// path that gate keeps clear: it reads the manifest and the engine's state file and
/// nothing else. It does not go through `services_text::load_managed_service`, whose
/// liveness refresh makes a models request (and an inference probe when none is
/// latched) and can rewrite the record's status. A changed version is written back
/// because the dashboard daemon reads the manifest alone, but only that field, onto a
/// fresh read of the manifest ([`persist_backend_rocm_version`]): the refreshed record
/// also carries the status and PIDs the state file reports, and the state file of an
/// engine that never writes `ready` (vLLM, AIM) says `running` where the CLI has
/// already promoted the record to `ready`, so persisting it whole would demote a
/// verified service.
pub(crate) fn serve_backend_rocm_version(
    paths: &rocm_core::AppPaths,
    service_id: &str,
) -> Option<String> {
    let (mut record, _) =
        crate::services_text::read_managed_service_manifest(paths, service_id).ok()?;
    let recorded = record.backend_rocm_version.clone();
    if record.refresh_from_engine_state().unwrap_or(false)
        && record.backend_rocm_version != recorded
    {
        persist_backend_rocm_version(paths, service_id, record.backend_rocm_version.clone());
    }
    record.backend_rocm_version
}

/// Writes `version` into the service's manifest and nothing else, onto the manifest as
/// it is now rather than as it was when the caller read it, so a status or PID a
/// `rocm services stop` or restart wrote since is kept. The read and the write are
/// still two separate file operations with no lock around them, so a change landing
/// between them is not excluded. A failed read or write leaves the manifest as it
/// was: the next load adopts the version again.
fn persist_backend_rocm_version(
    paths: &rocm_core::AppPaths,
    service_id: &str,
    version: Option<String>,
) {
    let Ok((mut current, _)) =
        crate::services_text::read_managed_service_manifest(paths, service_id)
    else {
        return;
    };
    if current.backend_rocm_version != version {
        current.backend_rocm_version = version;
        let _ = current.write();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A service's summary row follows its record: the version its engine published,
    /// kept for a service that is reused (a state file that says nothing leaves the
    /// record's), and none for a service that never had one.
    #[test]
    fn the_backend_rocm_row_follows_the_record_of_the_service_it_describes() {
        let root = crate::test_support::TestRoot::new("rocm-cli-serve-backend-rocm");
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths.ensure().unwrap();
        let plant =
            |service_id: &str, port: u16, state: serde_json::Value, recorded: Option<&str>| {
                let mut record = rocm_core::ManagedServiceRecord::new(
                    &paths,
                    service_id,
                    "lemonade",
                    "qwen",
                    "Qwen3-0.6B-GGUF",
                    "127.0.0.1",
                    port,
                    "managed",
                    std::process::id(),
                    None,
                    None,
                    Some("gpu_required".to_owned()),
                );
                record.status = "ready".to_owned();
                record.engine_state_path = root.join(format!("{service_id}-state.json"));
                std::fs::write(&record.engine_state_path, state.to_string()).unwrap();
                record.backend_rocm_version = recorded.map(str::to_owned);
                record.write().unwrap();
            };
        plant(
            "svc-published",
            11461,
            serde_json::json!({ "status": "ready", rocm_core::BACKEND_ROCM_VERSION_STATE_KEY: "7.13.0" }),
            None,
        );
        plant(
            "svc-reused",
            11462,
            serde_json::json!({ "status": "ready" }),
            Some("7.13.0"),
        );
        plant(
            "svc-plain",
            11463,
            serde_json::json!({ "status": "ready" }),
            None,
        );

        assert_eq!(
            serve_backend_rocm_version(&paths, "svc-published").as_deref(),
            Some("7.13.0"),
            "what the engine published reaches the row"
        );
        assert_eq!(
            serve_backend_rocm_version(&paths, "svc-reused").as_deref(),
            Some("7.13.0"),
            "a reused service keeps the version it started on"
        );
        assert_eq!(serve_backend_rocm_version(&paths, "svc-plain"), None);
        assert_eq!(serve_backend_rocm_version(&paths, "svc-unknown"), None);
        assert_eq!(
            crate::services_text::read_managed_service_manifest(&paths, "svc-published")
                .unwrap()
                .0
                .backend_rocm_version
                .as_deref(),
            Some("7.13.0"),
            "what the row adopted is on disk for the dashboard, which reads the manifest"
        );
    }

    /// Adopting the version writes the version and nothing the state file also says:
    /// an engine whose state file reports `running` (vLLM and AIM never write
    /// `ready`; the CLI promotes the record) must not demote a verified record, and
    /// the PID its state file names must not replace the recorded one.
    #[test]
    fn adopting_the_version_leaves_a_ready_record_ready() {
        let root = crate::test_support::TestRoot::new("rocm-cli-serve-backend-rocm-status");
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths.ensure().unwrap();
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-running-state",
            "lemonade",
            "qwen",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            11464,
            "managed",
            std::process::id(),
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "ready".to_owned();
        record.engine_state_path = root.join("svc-running-state-state.json");
        std::fs::write(
            &record.engine_state_path,
            serde_json::json!({
                "status": "running",
                "server_pid": 4_000_000_u32,
                rocm_core::BACKEND_ROCM_VERSION_STATE_KEY: "7.13.0",
            })
            .to_string(),
        )
        .unwrap();
        record.write().unwrap();

        assert_eq!(
            serve_backend_rocm_version(&paths, "svc-running-state").as_deref(),
            Some("7.13.0")
        );

        let (on_disk, _) =
            crate::services_text::read_managed_service_manifest(&paths, "svc-running-state")
                .unwrap();
        assert_eq!(on_disk.backend_rocm_version.as_deref(), Some("7.13.0"));
        assert_eq!(
            on_disk.status, "ready",
            "the state file's `running` must not replace the status the CLI recorded"
        );
        assert_eq!(
            on_disk.engine_pid, None,
            "the state file's PID must not be written by the version's adoption"
        );
    }

    /// The version is written onto the manifest as it is when written, not as it was
    /// when read: a stop that landed in between keeps its status.
    #[test]
    fn persisting_the_version_keeps_what_a_stop_wrote_since_the_read() {
        let root = crate::test_support::TestRoot::new("rocm-cli-serve-backend-rocm-stopped");
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths.ensure().unwrap();
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-stopped",
            "lemonade",
            "qwen",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            11465,
            "managed",
            std::process::id(),
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "stopped".to_owned();
        record.write().unwrap();

        persist_backend_rocm_version(&paths, "svc-stopped", Some("7.13.0".to_owned()));

        let (on_disk, _) =
            crate::services_text::read_managed_service_manifest(&paths, "svc-stopped").unwrap();
        assert_eq!(on_disk.backend_rocm_version.as_deref(), Some("7.13.0"));
        assert_eq!(
            on_disk.status, "stopped",
            "a record stopped since it was read must stay stopped"
        );
    }

    /// The row is read on the reuse path too, so it must cost no request to the
    /// service: a record whose endpoint is a listening socket sees no connection.
    #[test]
    fn the_backend_rocm_row_makes_no_request_to_the_service() {
        let root = crate::test_support::TestRoot::new("rocm-cli-serve-backend-rocm-no-probe");
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths.ensure().unwrap();
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-listening",
            "lemonade",
            "qwen",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            listener.local_addr().unwrap().port(),
            "managed",
            std::process::id(),
            None,
            None,
            Some("gpu_required".to_owned()),
        );
        record.status = "ready".to_owned();
        record.backend_rocm_version = Some("7.13.0".to_owned());
        record.write().unwrap();

        assert_eq!(
            serve_backend_rocm_version(&paths, "svc-listening").as_deref(),
            Some("7.13.0")
        );

        listener.set_nonblocking(true).unwrap();
        let connection = listener.accept();
        assert!(
            matches!(&connection, Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "reading the row must not connect to the service: {connection:?}"
        );
    }

    /// Regression coverage for the device probe's gate (ROCMAI-550 review).
    ///
    /// The gate shipped as `report.status == "ready"` alone, under a comment
    /// claiming it was "the same gate as the smoke test" — which it was not: the
    /// smoke test and the Anthropic-endpoint wait beside it both also require
    /// `!already_running`. A reused service is `"ready"` by definition, so the
    /// omission made every repeat `rocm serve` of a live model pay the probe's
    /// full retry budget (plus one in-flight probe, ~14s with Lemonade) before
    /// printing a summary of a launch that did not happen.
    ///
    /// The probe is asserted *not consulted*, not merely that the row is absent:
    /// the cost is the bug, and a gate that probed and then discarded the answer
    /// would satisfy a value-only assertion.
    #[test]
    fn the_device_probe_is_not_spent_on_a_service_that_was_already_running() {
        let mut probed = false;
        assert!(
            serve_device_probe_opens(true, "ready", || {
                probed = true;
                Some("gpu")
            })
            .is_none(),
            "a reused service must not open the device probe: it is `ready` by \
             definition, so the budget would be spent on every repeat `serve`"
        );
        assert!(
            !probed,
            "the probe must not even be called on the reuse path — the wall time \
             is the regression, not the `device:` row"
        );

        // A launch that is not ready has nothing to ask the engine about yet.
        let mut probed_starting = false;
        assert!(
            serve_device_probe_opens(false, "starting", || {
                probed_starting = true;
                Some("gpu")
            })
            .is_none()
        );
        assert!(!probed_starting);

        // The row itself still works for the case it was added for: a fresh
        // launch that reached ready, where the engine knows what it selected.
        assert_eq!(
            serve_device_probe_opens(false, "ready", || Some("gpu")),
            Some("gpu"),
            "a fresh ready launch must still read the engine's device, or the \
             Vulkan-only `device:` row this PR adds is gone"
        );
        // `None` from the engine stays a supported answer: no row, no error.
        assert_eq!(
            serve_device_probe_opens(false, "ready", || Option::<&str>::None),
            None
        );
    }
}
