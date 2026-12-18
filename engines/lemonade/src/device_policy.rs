// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Device policy and GPU selection for Lemonade: GPU required, never a CPU fallback.
//!
//! Holds the GPU-required check, `--device`/`--gpu` parsing, the GPU ordinals to pin before a
//! launch, the device availability `detect` reports, the device string a running service
//! reports, and the notice that names a non-ROCm GPU backend (Vulkan) as the one serving.

use crate::ROCM_BACKEND_NAME;
use anyhow::{Result, bail};
use rocm_engine_protocol::{DevicePolicy, EngineDeviceAvailability, GpuSelection};
use serde_json::Value;
use std::path::Path;

pub(crate) fn normalize_device_policy(policy: Option<DevicePolicy>) -> Result<DevicePolicy> {
    match policy.unwrap_or(DevicePolicy::GpuRequired) {
        DevicePolicy::GpuRequired | DevicePolicy::GpuPreferred => Ok(DevicePolicy::GpuRequired),
        DevicePolicy::CpuOnly => {
            bail!("Lemonade adapter requires ROCm GPU execution; no CPU fallback is used")
        }
    }
}

pub(crate) fn require_gpu_required(policy: &DevicePolicy) -> Result<()> {
    match policy {
        DevicePolicy::GpuRequired | DevicePolicy::GpuPreferred => Ok(()),
        DevicePolicy::CpuOnly => {
            bail!("Lemonade adapter requires ROCm GPU execution; no CPU fallback is used")
        }
    }
}

/// Probe real GPU availability and resolve the device ordinal(s) to pin before a
/// GPU-required launch. Returns the resolved indices, or an error that stops
/// serving before any process is spawned:
/// - no usable device → fail with actionable guidance (no CPU/GPU-0 fallback);
/// - `auto` (empty `requested`) → the first present, visible device;
/// - explicit index not among the usable devices → fail.
///
/// When availability cannot be probed on this platform, the requested selection
/// is passed through unchanged so serving is not blocked on that basis.
pub(crate) fn resolve_serve_gpu_indices(requested: &[u32]) -> Result<Vec<u32>> {
    resolve_gpu_indices_against(requested, rocm_core::usable_amd_gpu_indices())
}

/// Pure resolution used by [`resolve_serve_gpu_indices`], split out so the
/// auto/explicit/no-device policy can be unit-tested without real hardware.
/// `usable` is the probe result: `None` (unprobeable) passes the request
/// through; `Some(_)` is authoritative.
fn resolve_gpu_indices_against(requested: &[u32], usable: Option<Vec<u32>>) -> Result<Vec<u32>> {
    let Some(usable) = usable else {
        return Ok(requested.to_vec());
    };
    if usable.is_empty() {
        bail!(
            "no usable AMD GPU detected; `rocm serve` requires a GPU under the default \
             GPU-required policy and does not fall back to CPU. Check the driver with \
             `rocm examine --verbose`, confirm /dev/kfd is present, and ensure HIP_VISIBLE_DEVICES / \
             ROCR_VISIBLE_DEVICES are not masking every device."
        );
    }
    if requested.is_empty() {
        return Ok(vec![usable[0]]);
    }
    for index in requested {
        if !usable.contains(index) {
            let visible = usable
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "requested GPU {index} is not available on this host; usable GPU indices: [{visible}]"
            );
        }
    }
    Ok(requested.to_vec())
}

/// GPU device availability for `detect`, sourced from the real device probe. When
/// the probe is authoritative it reports true/false with a reason; when it cannot
/// determine availability on this platform, it falls back to whether the runtime
/// is installed so `detect` stays informative.
pub(crate) fn gpu_availability_device(runtime_installed: bool) -> EngineDeviceAvailability {
    match rocm_core::usable_amd_gpu_indices() {
        Some(indices) if !indices.is_empty() => EngineDeviceAvailability {
            kind: "rocm_gpu".to_owned(),
            available: true,
            reason: None,
        },
        Some(_) => EngineDeviceAvailability {
            kind: "rocm_gpu".to_owned(),
            available: false,
            reason: Some(
                "no AMD GPU detected, or every device is masked by \
                 HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES"
                    .to_owned(),
            ),
        },
        None => EngineDeviceAvailability {
            kind: "rocm_gpu".to_owned(),
            available: runtime_installed,
            reason: if runtime_installed {
                None
            } else {
                Some("Lemonade embeddable runtime is not installed".to_owned())
            },
        },
    }
}

pub(crate) fn parse_device_policy_arg(value: Option<&str>) -> Result<DevicePolicy> {
    match value.unwrap_or("gpu_required") {
        "gpu" | "gpu_required" | "gpu_preferred" => Ok(DevicePolicy::GpuRequired),
        "cpu" | "cpu_only" => Ok(DevicePolicy::CpuOnly),
        other => bail!("unknown device policy `{other}`"),
    }
}

/// Parse a `--gpu` CLI value into an optional `GpuSelection` for `LaunchRequest`.
pub(crate) fn parse_gpu_selection_arg(value: Option<&str>) -> Result<Option<GpuSelection>> {
    value
        .map(|raw| GpuSelection::parse_cli_value(raw).map_err(anyhow::Error::msg))
        .transpose()
}

/// Parse a `--gpu` CLI value into explicit device ordinals (empty for `auto`).
pub(crate) fn parse_gpu_indices_arg(value: Option<&str>) -> Result<Vec<u32>> {
    Ok(rocm_engine_protocol::launch_gpu_indices(
        parse_gpu_selection_arg(value)?.as_ref(),
    ))
}

pub(crate) const fn device_policy_name(policy: &DevicePolicy) -> &'static str {
    match policy {
        DevicePolicy::GpuRequired => "gpu_required",
        DevicePolicy::GpuPreferred => "gpu_preferred",
        DevicePolicy::CpuOnly => "cpu_only",
    }
}

/// The backend word the `device:` row leads with for a recorded
/// `backend_requested`.
///
/// The router route records the Lemonade backend word (`rocm`, `vulkan`); the
/// direct route records the `bin/llamacpp/<dir>` its packaged llama-server runs
/// from (`direct_llama.rs`), and for ROCm that is a build channel such as
/// `rocm-stable` or `rocm-nightly`. A channel is a build directory inside the ROCm
/// family, not a backend, so `rocm` and `rocm-<channel>` (ignoring case and
/// surrounding whitespace) report as `rocm`. Every other word, Vulkan included,
/// is reported as recorded; that is narrower than `non_rocm_backend_notice`,
/// which treats any word starting `rocm` as ROCm, and no writer records a word
/// the two would disagree on. Only the report folds: the state keeps the directory,
/// which the e2e step `assert_simple_model_served_directly` reads to check the
/// served directory belongs to the selected backend.
pub(crate) fn reported_backend(backend: &str) -> &str {
    let trimmed = backend.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == ROCM_BACKEND_NAME || lower.starts_with("rocm-") {
        ROCM_BACKEND_NAME
    } else {
        trimmed
    }
}

/// The device string reported once a model is loaded: the backend this service
/// was launched on (`rocm`, `vulkan`, …), the pinned GPU ordinal when known, and
/// the GPU name recorded at launch.
///
/// Read back from the service's own recorded `backend_requested` rather than
/// from a hardcoded value — so it follows the backend selection this launch
/// actually made, including a ROCm-to-Vulkan fallback, folded to the backend word
/// by [`reported_backend`]. It is this engine's
/// account of what it asked llama.cpp for, not an independent measurement of
/// which device executed, which is why the CLI's docs say the row *reports* a
/// device rather than naming the one observed.
///
/// Formatted by [`rocm_engine_protocol::format_reported_device`] so all three
/// engines render one shape; see that function for why the ordinal-less row
/// drops the `gpu` noun rather than printing a bare `vulkan gpu`. The ordinal
/// is read by [`rocm_engine_protocol::first_gpu_index_from_state`] for the same
/// reason — `engines/vllm` reads the same `gpu_indices` key out of a state file
/// of the same shape, and kept a byte-identical copy of that read until it
/// moved next to the formatter.
pub(crate) fn reported_device(state: Option<&Value>, backend: &str) -> String {
    rocm_engine_protocol::format_reported_device(
        reported_backend(backend),
        state.and_then(rocm_engine_protocol::first_gpu_index_from_state),
        state.and_then(gpu_name_from_state).as_deref(),
    )
}

/// The GPU name recorded in service state at launch, if any.
///
/// Read back rather than re-probed: `healthcheck_service` runs on the
/// `rocm services list` render path (see `fetch_service_devices`), where an
/// extra host probe per service is latency the row is not worth, and the launch
/// host is the one whose GPU actually ran the server.
fn gpu_name_from_state(state: &Value) -> Option<String> {
    crate::state::value_string(state, "gpu_name")
}

/// A one-line notice naming the backend actually serving when it is a GPU
/// backend other than ROCm (Vulkan), so it is never read as a ROCm serve. `None`
/// for ROCm backends. The text is derived from the same backend name the engine
/// records in its state (`backend_requested`), so it cannot disagree with it.
pub(crate) fn non_rocm_backend_notice(backend: &str) -> Option<String> {
    let backend = backend.trim();
    (!backend.to_ascii_lowercase().starts_with("rocm")).then(|| {
        format!(
            "Lemonade is serving on the {backend} GPU backend, not ROCm; no CPU fallback is used."
        )
    })
}

/// Print the non-ROCm backend notice and append it to the serve log, because a
/// managed serve runs with its stdout and stderr discarded and the log is the only
/// place the user can read it. Returns the notice, or `None` for a ROCm backend.
pub(crate) fn announce_non_rocm_backend(backend: &str, log_path: Option<&Path>) -> Option<String> {
    use std::io::Write as _;
    let notice = non_rocm_backend_notice(backend)?;
    eprintln!("{notice}");
    if let Some(log_path) = log_path
        && let Some(mut log) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .ok()
    {
        let _ = writeln!(log, "{notice}");
    }
    Some(notice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serve_gpu_resolution_fails_fast_when_no_device_usable() {
        // No-device / masked-device path: the probe authoritatively reports zero
        // usable GPUs, so serving is refused before any process is spawned.
        let error = resolve_gpu_indices_against(&[], Some(vec![]))
            .expect_err("zero usable devices must be rejected");
        let text = error.to_string();
        assert!(text.contains("no usable AMD GPU"), "{text}");
        assert!(text.contains("rocm examine --verbose"), "{text}");
    }

    #[test]
    fn serve_gpu_resolution_auto_pins_first_present_device() {
        // `auto` (empty request) resolves to the first present device — never an
        // assumed device 0 when device 0 is not present.
        assert_eq!(
            resolve_gpu_indices_against(&[], Some(vec![1, 2])).unwrap(),
            vec![1]
        );
    }

    #[test]
    fn serve_gpu_resolution_validates_explicit_index() {
        // An explicitly requested present device is honored.
        assert_eq!(
            resolve_gpu_indices_against(&[2], Some(vec![0, 1, 2])).unwrap(),
            vec![2]
        );
        // A requested device that is not present is rejected rather than silently
        // remapped to another GPU.
        let error = resolve_gpu_indices_against(&[3], Some(vec![0, 1]))
            .expect_err("absent device must be rejected");
        assert!(
            error
                .to_string()
                .contains("requested GPU 3 is not available")
        );
    }

    #[test]
    fn serve_gpu_resolution_passes_through_when_unprobeable() {
        // When availability cannot be determined, the request is passed through
        // unchanged so serving is not blocked on that basis.
        assert_eq!(
            resolve_gpu_indices_against(&[], None).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(resolve_gpu_indices_against(&[1], None).unwrap(), vec![1]);
    }

    #[test]
    fn reported_device_reflects_backend_pinned_ordinal_and_gpu_name() {
        let state = json!({ "gpu_indices": [1], "gpu_name": "AMD Instinct MI300X" });
        assert_eq!(
            reported_device(Some(&state), "vulkan"),
            "vulkan gpu 1 (AMD Instinct MI300X)"
        );
        // Without a recorded ordinal the backend is still reported truthfully.
        assert_eq!(reported_device(None, "rocm"), "rocm");
    }

    #[test]
    fn reported_device_names_the_backend_family_not_the_build_directory() {
        // The direct route records the `bin/llamacpp/<dir>` its packaged
        // llama-server runs from (`rocm-stable`, `rocm-nightly`) as
        // `backend_requested`; the row is documented to carry the backend.
        let state = json!({ "gpu_indices": [0], "gpu_name": "AMD Instinct MI300X" });
        for recorded in [
            "rocm",
            "ROCM",
            "rocm-stable",
            "rocm-nightly",
            "ROCm-Stable",
            " rocm ",
        ] {
            assert_eq!(
                reported_device(Some(&state), recorded),
                "rocm gpu 0 (AMD Instinct MI300X)",
                "recorded backend `{recorded}`"
            );
        }
        assert_eq!(reported_device(None, "rocm-stable"), "rocm");
        // Only the ROCm family folds: Vulkan and anything else keep their own word.
        assert_eq!(reported_device(None, "vulkan"), "vulkan");
        assert_eq!(reported_device(None, "rocmish"), "rocmish");
    }

    #[test]
    fn reported_device_names_the_gpu_when_no_ordinal_was_pinned() {
        let state = json!({ "gpu_indices": [], "gpu_name": "AMD Radeon(TM) Graphics" });
        assert_eq!(
            reported_device(Some(&state), "vulkan"),
            "vulkan (AMD Radeon(TM) Graphics)"
        );

        // An older state file, written before `gpu_name` was recorded, still
        // reports its backend rather than a dangling noun.
        let legacy = json!({ "gpu_indices": [] });
        assert_eq!(reported_device(Some(&legacy), "vulkan"), "vulkan");
    }

    #[test]
    fn device_policy_rejects_cpu_without_fallback() {
        let error = normalize_device_policy(Some(DevicePolicy::CpuOnly))
            .expect_err("cpu should be rejected")
            .to_string();
        assert!(error.contains("no CPU fallback"));
    }
}
