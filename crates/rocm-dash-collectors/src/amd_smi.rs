// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! amd-smi subprocess + JSON parse.
//!
//! Field paths are vendored from the TypeScript `AmdSmiProvider` in
//! instinct-dash. The GPU-device pre-flight is not restated here: detection
//! calls `rocm_core::amd_smi_preflight_passes`.

use std::ffi::OsString;
use std::io;
use std::time::Duration;

use rocm_dash_core::metrics::{GpuMetrics, GpuSystemInfo};
use rocm_dash_core::partition::{ComputePartitionMode, MemoryPartitionMode};
use rocm_dash_core::traits::GpuProcess;
use serde_json::Value;
use tokio::process::Command;
use tokio::time::timeout;
use tracing::warn;

const DETECT_TIMEOUT: Duration = Duration::from_secs(5);
const RUN_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug)]
pub struct AmdSmiCollector {
    binary: OsString,
}

impl AmdSmiCollector {
    /// Uses an explicit `amd-smi` binary path. Returns `Some` only if
    /// [`rocm_core::amd_smi_preflight_passes`] allows a launch on this host and
    /// `amd-smi version` succeeds.
    ///
    /// The device pre-flight is mandatory: without an accessible `/dev/kfd` on
    /// bare-metal Linux, `amd-smi` can block in uninterruptible kernel sleep
    /// (D-state) that no signal can escape. The rule, including the WSL case
    /// (no `/dev/kfd` there, so a reachable GPU stands in for it) and the
    /// simulated-host-root handling, is stated once in `rocm-core`, which is
    /// also what gates `serve` and `rocmd`; nothing is passed in here, so the
    /// dashboard cannot reach a different verdict about the same host.
    ///
    /// The managed ROCm SDK ships `amd-smi` inside the runtime wheel's bin
    /// directory rather than on `PATH`, so callers resolve the path or command
    /// name (via `rocm_core::resolve_amd_smi_binary`) and pass it here.
    pub async fn detect_with_binary(binary: impl Into<OsString>) -> Option<Self> {
        Self::detect_gated(binary, false, rocm_core::amd_smi_preflight_passes).await
    }

    /// Like [`detect_with_binary`](Self::detect_with_binary) but skips the
    /// mandatory GPU-device pre-flight.
    ///
    /// **Test-only.** The device pre-flight is a safety guard: against a *real*
    /// `amd-smi` on a host without an accessible `/dev/kfd`, the process can
    /// block in uninterruptible kernel sleep (D-state) that no signal can
    /// escape. This entry point exists solely so daemon integration tests can
    /// point [`detect_with_binary`](Self::detect_with_binary) at a *fake*
    /// script (for which the hang cannot happen) and have it actually run on a
    /// GPU-less CI host, instead of short-circuiting to `None` and turning the
    /// test into a no-op. Never call it against a real binary in production.
    #[doc(hidden)]
    pub async fn detect_with_binary_skipping_device_preflight(
        binary: impl Into<OsString>,
    ) -> Option<Self> {
        Self::detect_gated(binary, true, rocm_core::amd_smi_preflight_passes).await
    }

    /// Detection with the pre-flight passed in, so a test can drive both of its
    /// verdicts without a device. The two public entry points pass
    /// [`rocm_core::amd_smi_preflight_passes`] and nothing else.
    async fn detect_gated(
        binary: impl Into<OsString>,
        skip_device_preflight: bool,
        preflight: impl FnOnce() -> bool + Send + 'static,
    ) -> Option<Self> {
        if !preflight_passes_off_thread(skip_device_preflight, preflight).await {
            return None;
        }
        let me = Self {
            binary: binary.into(),
        };
        me.probe_version(DETECT_TIMEOUT).await
    }

    /// Runs `amd-smi version` and keeps the collector only if it answers within
    /// `limit`. Split out of detection so a test can shorten the limit.
    async fn probe_version(self, limit: Duration) -> Option<Self> {
        match timeout(limit, self.run(&["version"])).await {
            Ok(Ok(_)) => Some(self),
            Ok(Err(e)) => {
                warn!(error = %e, binary = ?self.binary, "amd-smi present but `version` failed");
                None
            }
            Err(_) => {
                warn!(binary = ?self.binary, "amd-smi `version` timed out");
                None
            }
        }
    }

    pub async fn metrics(&self) -> io::Result<Vec<GpuMetrics>> {
        let v = self.run_json(&["metric", "--json"]).await?;
        Ok(parse_metrics(&v))
    }

    /// Per-GPU power caps (W) from `amd-smi static --json`, keyed by the same
    /// `gpu-N` id [`metrics`] uses. GPUs with no readable cap are omitted.
    pub async fn power_limits(&self) -> io::Result<std::collections::HashMap<String, f32>> {
        let v = self.run_json(&["static", "--json"]).await?;
        Ok(parse_power_limits(&v))
    }

    /// Per-process GPU VRAM usage from `amd-smi process --json`.
    ///
    /// Inherent async (mirrors [`metrics`]); the runner uses this directly
    /// rather than the sync `GpuCollector::processes` trait method. Parsing is
    /// delegated to the defensive pure [`parse_processes`]; see its docs for
    /// the assumed schema and version-variance handling.
    pub async fn processes(&self) -> io::Result<Vec<GpuProcess>> {
        let v = self.run_json(&["process", "--json"]).await?;
        Ok(parse_processes(&v))
    }

    /// Best-effort system info — each sub-call is tolerated independently
    /// (matches the `Promise.allSettled` pattern in instinct-dash).
    pub async fn system_info(&self) -> GpuSystemInfo {
        let (ver, stat, topo) = tokio::join!(
            self.run_json(&["version", "--json"]),
            self.run_json(&["static", "--json"]),
            self.run_json(&["topology", "--json"]),
        );
        parse_system_info(ver.ok(), stat.ok(), topo.ok())
    }

    async fn run(&self, args: &[&str]) -> io::Result<String> {
        // `kill_on_drop`: both callers await this under a `timeout`, and a timeout
        // that fires drops this future. Without it the child would keep running
        // (and keep a GPU query open) after the caller had given up on it.
        let out = Command::new(&self.binary)
            .args(args)
            .kill_on_drop(true)
            .output()
            .await?;
        if !out.status.success() {
            return Err(io::Error::other(format!(
                "amd-smi {args:?} exited {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    async fn run_json(&self, args: &[&str]) -> io::Result<Value> {
        self.run_json_within(RUN_TIMEOUT, args).await
    }

    /// [`run_json`](Self::run_json) with an explicit time limit, so a test can
    /// shorten it.
    async fn run_json_within(&self, limit: Duration, args: &[&str]) -> io::Result<Value> {
        let s = timeout(limit, self.run(args))
            .await
            .map_err(|_| io::Error::other(format!("amd-smi {args:?} timed out")))??;
        serde_json::from_str(&s).map_err(|e| io::Error::other(format!("parse: {e}")))
    }
}

/// Runs `preflight` on the blocking pool, or not at all when the caller skips
/// it.
///
/// [`rocm_core::amd_smi_preflight_passes`] blocks: it waits on a bounded
/// device `open`, up to `rocm-core`'s 2s `KFD_OPEN_TIMEOUT` per probe, and under
/// a simulated host root there are two probes, so ~4s. The only caller is an
/// `async fn` reached from a `tokio::spawn` in `rocm-dash-daemon`'s run loop,
/// and AGENTS.md puts blocking work on the blocking pool rather than on an
/// async worker.
///
/// Deliberately no `timeout` wrapped around the `spawn_blocking`: that would
/// drop only the `JoinHandle` and leave the blocking thread running, and the
/// probe is already bounded from the inside, which is the bound that matters.
///
/// The skip branch short-circuits *before* the thread hop, so -- relevant to the
/// `#[doc(hidden)]` skip entry point -- it never needs a runtime with a
/// blocking pool at all.
///
/// A `JoinError` reads as "not readable", matching
/// `rocm-core`'s `device_readable_within_budget`: every branch that fails to
/// get an answer declines rather than falling back to a blocking open on the
/// caller's thread.
async fn preflight_passes_off_thread(
    skip_device_preflight: bool,
    preflight: impl FnOnce() -> bool + Send + 'static,
) -> bool {
    if skip_device_preflight {
        return true;
    }
    tokio::task::spawn_blocking(preflight)
        .await
        .unwrap_or(false)
}

fn val_u64(v: Option<&Value>) -> Option<u64> {
    v?.as_u64()
        .or_else(|| v?.as_f64().map(|x| x.round() as u64))
}

fn val_f32(v: Option<&Value>) -> Option<f32> {
    v?.as_f64().map(|x| x as f32)
}

fn nested<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    path.iter().try_fold(v, |cur, k| cur.get(*k))
}

pub fn parse_metrics(v: &Value) -> Vec<GpuMetrics> {
    let Some(gpus) = v.get("gpu_data").and_then(|x| x.as_array()) else {
        return Vec::new();
    };
    gpus.iter()
        .map(|g| {
            let id = g
                .get("gpu")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            // Prefer hotspot — edge is N/A on MI300X SR-IOV.
            let temperature_c = val_f32(nested(g, &["temperature", "hotspot", "value"]))
                .or_else(|| val_f32(nested(g, &["temperature", "edge", "value"])))
                .unwrap_or(0.0);
            GpuMetrics {
                device_id: format!("gpu-{id}"),
                vram_used_mb: val_u64(nested(g, &["mem_usage", "used_vram", "value"])).unwrap_or(0),
                vram_total_mb: val_u64(nested(g, &["mem_usage", "total_vram", "value"]))
                    .unwrap_or(0),
                gpu_utilization_pct: val_f32(nested(g, &["usage", "gfx_activity", "value"]))
                    .unwrap_or(0.0),
                temperature_c,
                power_w: val_f32(nested(g, &["power", "socket_power", "value"])).unwrap_or(0.0),
                clock_mhz: val_f32(nested(g, &["clock", "gfx_0", "clk", "value"])),
                // Filled by the runner from `power_limits`; not in `metric`.
                power_limit_w: None,
            }
        })
        .collect()
}

/// Candidate keys under a GPU's `limit` object for its power cap, in priority
/// order: the cap currently in force, then the maximum the part allows.
const POWER_LIMIT_KEYS: [&str; 2] = ["socket_power", "max_power"];

/// Parse `amd-smi static --json` into per-GPU power caps (W), keyed `gpu-N`.
///
/// Assumed schema (not verified against every amd-smi release): top level
/// `{ "gpu_data": [ <gpu>, ... ] }` or a bare array; each `<gpu>` has
/// `{ "gpu": N, "limit": { "socket_power" | "max_power": <watts> } }` where the
/// value is a raw number or a `{ "value": W, "unit": "W" }` wrapper. A missing,
/// non-numeric, non-finite or non-positive cap (`N/A`, `0`) is omitted, so an
/// unrecognised schema yields an empty map and callers treat the cap as
/// unknown rather than guessing one.
pub fn parse_power_limits(v: &Value) -> std::collections::HashMap<String, f32> {
    let entries: Vec<&Value> = if let Some(arr) = v.get("gpu_data").and_then(|x| x.as_array()) {
        arr.iter().collect()
    } else if let Some(arr) = v.as_array() {
        arr.iter().collect()
    } else {
        return std::collections::HashMap::new();
    };
    entries
        .into_iter()
        .filter_map(|g| {
            let id = g.get("gpu").and_then(serde_json::Value::as_u64)?;
            let limit = g.get("limit")?;
            // Validity is judged per key, so an unreadable or zero current cap
            // falls through to the part's maximum instead of masking it.
            let watts = POWER_LIMIT_KEYS.iter().find_map(|k| {
                let raw = limit.get(*k)?;
                let w = val_f32(Some(raw)).or_else(|| val_f32(raw.get("value")))?;
                (w.is_finite() && w > 0.0).then_some(w)
            })?;
            Some((format!("gpu-{id}"), watts))
        })
        .collect()
}

/// Candidate `(parent, child)` JSON paths for a process's VRAM figure, in
/// priority order. amd-smi naming varies by version, so we probe several.
const VRAM_PATHS: &[(&str, &str)] = &[
    ("memory_usage", "vram_mem"),
    ("mem_usage", "vram_mem"),
    ("memory_usage", "vram_usage"),
    ("mem_usage", "vram_usage"),
];

/// Convert a memory figure to MB given its unit string. Unrecognized or absent
/// units are treated as MB (the unit amd-smi reports for the structured
/// `{value,unit}` form). Case-insensitive; binary multiples (KiB/GiB) alias the
/// decimal-looking unit names amd-smi emits.
fn mem_unit_to_mb(value: u64, unit: &str) -> u64 {
    match unit.to_ascii_uppercase().as_str() {
        "B" | "BYTES" => value / (1024 * 1024),
        "KB" | "KIB" => value / 1024,
        "GB" | "GIB" => value * 1024,
        // "MB" / "MIB" / unknown → already MB.
        _ => value,
    }
}

/// Extract a u64 from a value that is either a raw number or a `{value}` wrapper.
fn u64_or_wrapped(v: &Value) -> Option<u64> {
    val_u64(Some(v)).or_else(|| val_u64(v.get("value")))
}

/// Resolve a process entry's VRAM in MB across schema variants. A raw numeric
/// VRAM (no `{value,unit}` wrapper) is assumed to be **bytes** — the form
/// amd-smi's `vram_mem` field takes when emitted without a unit annotation.
/// Absent → 0.
fn process_vram_mb(p: &Value) -> u64 {
    let raw = VRAM_PATHS
        .iter()
        .find_map(|(parent, child)| p.get(parent).and_then(|m| m.get(child)));
    let Some(v) = raw else { return 0 };
    if v.is_object() {
        let value = val_u64(v.get("value")).unwrap_or(0);
        let unit = v.get("unit").and_then(|x| x.as_str()).unwrap_or("MB");
        mem_unit_to_mb(value, unit)
    } else {
        // Raw number with no unit → bytes (documented assumption).
        mem_unit_to_mb(val_u64(Some(v)).unwrap_or(0), "B")
    }
}

/// Parse `amd-smi process --json` into per-process VRAM records.
///
/// **Defensive across amd-smi versions.** Assumed schema (GPU-indexed):
///  - Top level: `{ "gpu_data": [ <gpu>, ... ] }` OR a bare `[ <gpu>, ... ]`.
///  - Each `<gpu>`: `{ "gpu": <index>, "process_list" | "processes": [ <item>, ... ] }`.
///  - Each `<item>`: flat, or wrapped in `{ "process_info": { ... } }`.
///  - PID: `pid` as a raw number or a `{ "value": N }` wrapper.
///  - VRAM: `memory_usage.vram_mem` (or `mem_usage.vram_mem` /
///    `*.vram_usage`); a `{value,unit}` wrapper (unit normalized to MB) or a
///    raw number (assumed bytes). See [`process_vram_mb`].
///
/// Entries with no resolvable PID are skipped; VRAM defaults to 0 when absent.
/// Never panics on shape mismatch — unknown shapes yield an empty `Vec`.
pub fn parse_processes(v: &Value) -> Vec<GpuProcess> {
    let entries: Vec<&Value> = if let Some(arr) = v.get("gpu_data").and_then(|x| x.as_array()) {
        arr.iter().collect()
    } else if let Some(arr) = v.as_array() {
        arr.iter().collect()
    } else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for g in entries {
        let id = g
            .get("gpu")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let device_id = format!("gpu-{id}");
        let plist = g
            .get("process_list")
            .and_then(|x| x.as_array())
            .or_else(|| g.get("processes").and_then(|x| x.as_array()));
        let Some(plist) = plist else { continue };
        for item in plist {
            let p = item.get("process_info").unwrap_or(item);
            let Some(pid) = p.get("pid").and_then(u64_or_wrapped) else {
                continue;
            };
            out.push(GpuProcess {
                pid: pid as u32,
                device_id: device_id.clone(),
                vram_used_mb: process_vram_mb(p),
            });
        }
    }
    out
}

pub fn parse_system_info(
    ver: Option<Value>,
    stat: Option<Value>,
    topo: Option<Value>,
) -> GpuSystemInfo {
    let mut info = GpuSystemInfo::default();

    if let Some(v) = ver {
        let item = match v {
            Value::Array(mut a) if !a.is_empty() => a.swap_remove(0),
            other => other,
        };
        info.rocm_version = item
            .get("rocm_version")
            .or_else(|| item.get("ROCm_version"))
            .and_then(|x| x.as_str())
            .map(str::to_owned);
        info.driver_version = item
            .get("amdgpu_version")
            .or_else(|| item.get("driver"))
            .and_then(|x| x.as_str())
            .map(str::to_owned);
    }

    if let Some(s) = stat
        && let Some(gpus) = s.get("gpu_data").and_then(|x| x.as_array())
    {
        info.physical_gpu_count = gpus.len() as u32;
        info.logical_gpu_count = info.physical_gpu_count;
        if let Some(first) = gpus.first() {
            info.gpu_model = nested(first, &["asic", "market_name"])
                .and_then(|x| x.as_str())
                .filter(|s| *s != "N/A")
                .or_else(|| nested(first, &["board", "product_name"]).and_then(|x| x.as_str()))
                .map_or_else(|| "Unknown".into(), str::to_owned);
        }
    }

    if let Some(t) = topo {
        info.partition_mode = parse_compute(
            t.get("partition_mode")
                .or_else(|| t.get("compute_partition_mode")),
        );
        info.memory_partition_mode = parse_memory(t.get("memory_partition_mode"));
        info.compute_partition_mode = parse_compute(
            t.get("compute_partition_mode")
                .or_else(|| t.get("partition_mode")),
        );
    }

    info
}

fn parse_compute(v: Option<&Value>) -> ComputePartitionMode {
    match v
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_ascii_uppercase()
        .as_str()
    {
        "SPX" => ComputePartitionMode::Spx,
        "DPX" => ComputePartitionMode::Dpx,
        "QPX" => ComputePartitionMode::Qpx,
        "CPX" => ComputePartitionMode::Cpx,
        _ => ComputePartitionMode::Unknown,
    }
}

fn parse_memory(v: Option<&Value>) -> MemoryPartitionMode {
    match v
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_ascii_uppercase()
        .as_str()
    {
        "NPS1" => MemoryPartitionMode::Nps1,
        "NPS2" => MemoryPartitionMode::Nps2,
        "NPS4" => MemoryPartitionMode::Nps4,
        _ => MemoryPartitionMode::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule itself lives in `rocm-core` (`amd_smi_preflight_passes`) with
    /// its own tests; what is pinned here is only how detection uses a verdict.
    #[tokio::test(flavor = "current_thread")]
    async fn a_skipped_preflight_is_never_consulted() {
        assert!(preflight_passes_off_thread(true, || panic!("the pre-flight must not run")).await);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_preflight_verdict_is_passed_through_unchanged() {
        assert!(preflight_passes_off_thread(false, || true).await);
        assert!(!preflight_passes_off_thread(false, || false).await);
    }

    /// A pre-flight that panics reads as declined, like every other branch that
    /// gets no answer (a `JoinError` from the blocking pool).
    #[tokio::test(flavor = "current_thread")]
    async fn a_preflight_that_dies_declines() {
        assert!(!preflight_passes_off_thread(false, || panic!("probe died")).await);
    }

    /// A script that answers every subcommand, so detection reaches `Some`
    /// whenever the pre-flight lets it.
    #[cfg(unix)]
    fn write_answering_amd_smi(dir: &std::path::Path) -> std::path::PathBuf {
        let fake = dir.join("amd-smi-ok");
        rocm_core::fake_executable::write_fake_executable(&fake, "#!/bin/sh\necho '{}'\n").unwrap();
        fake
    }

    /// Detection launches `amd-smi` exactly when the pre-flight allows it.
    /// Both directions are pinned: a detection that ignored the verdict would
    /// pass one of them.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detection_follows_the_preflight_verdict() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_answering_amd_smi(dir.path());

        assert!(
            AmdSmiCollector::detect_gated(fake.clone().into_os_string(), false, || true)
                .await
                .is_some(),
            "an allowed pre-flight must reach the fake amd-smi, or the declined case proves \
             nothing"
        );
        assert!(
            AmdSmiCollector::detect_gated(fake.into_os_string(), false, || false)
                .await
                .is_none(),
            "a declined pre-flight must stop the launch"
        );
    }

    /// The public entry point is wired to `rocm-core`'s verdict and nothing
    /// else: it launches the fake exactly when that verdict allows it. On a
    /// host with no readable `/dev/kfd` and no WSL GPU the verdict is `false`,
    /// so a detection that substituted its own (or none) would launch the fake
    /// and fail the assertion.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_public_detection_gates_on_the_rocm_core_preflight() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_answering_amd_smi(dir.path());

        let expected = tokio::task::spawn_blocking(rocm_core::amd_smi_preflight_passes)
            .await
            .unwrap();
        let detected = AmdSmiCollector::detect_with_binary(fake.into_os_string()).await;

        assert_eq!(
            detected.is_some(),
            expected,
            "detection must launch amd-smi exactly when rocm_core::amd_smi_preflight_passes allows"
        );
    }

    #[test]
    fn power_limits_prefer_current_cap_and_skip_unreadable() {
        let v: Value = serde_json::from_str(
            r#"{ "gpu_data": [
              { "gpu": 0, "limit": { "socket_power": { "value": 600, "unit": "W" },
                                      "max_power":    { "value": 750, "unit": "W" } } },
              { "gpu": 1, "limit": { "max_power": 750 } },
              { "gpu": 2, "limit": { "socket_power": "N/A" } },
              { "gpu": 3, "limit": { "max_power": { "value": 0, "unit": "W" } } },
              { "gpu": 4 }
            ] }"#,
        )
        .unwrap();
        let m = parse_power_limits(&v);
        assert_eq!(m.get("gpu-0"), Some(&600.0), "current cap wins over max");
        assert_eq!(m.get("gpu-1"), Some(&750.0), "raw number falls back to max");
        assert_eq!(m.len(), 2, "N/A, zero and absent caps are unknown: {m:?}");
        // Unrecognised shapes are an empty map, not a panic.
        assert!(parse_power_limits(&Value::Null).is_empty());
    }

    #[test]
    fn a_zero_current_cap_falls_through_to_the_maximum() {
        let v: Value = serde_json::from_str(
            r#"[ { "gpu": 0, "limit": { "socket_power": 0, "max_power": 750 } },
                 { "gpu": 1, "limit": { "socket_power": "N/A", "max_power": 600 } } ]"#,
        )
        .unwrap();
        let m = parse_power_limits(&v);
        assert_eq!(m.get("gpu-0"), Some(&750.0), "0 must not mask max_power");
        assert_eq!(m.get("gpu-1"), Some(&600.0), "N/A falls through too");
    }

    /// The blocking pre-flight must not be run on the async worker.
    ///
    /// `rocm_core::amd_smi_preflight_passes` parks its caller for up to
    /// `rocm-core`'s 2s `KFD_OPEN_TIMEOUT`, and the only production caller is an
    /// `async fn` reached from `rocm-dash-daemon`'s `tokio::spawn`. A
    /// single-worker (`current_thread`) runtime is what makes the difference
    /// observable: a ticker task can only make progress while the pre-flight is
    /// *not* occupying the one worker, so an inline call -- the shape this had
    /// before -- records zero ticks, while the `spawn_blocking` version lets the
    /// ticker run for the whole probe.
    ///
    /// The pre-flight is a closure that sleeps, standing in for a probe whose
    /// open blocks; the real probe's own bound is `rocm-core`'s to test.
    #[tokio::test(flavor = "current_thread")]
    async fn the_device_preflight_does_not_run_on_the_async_worker() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker_ticks = Arc::clone(&ticks);
        let ticker = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(20)).await;
                ticker_ticks.fetch_add(1, Ordering::Relaxed);
            }
        });

        let passed = preflight_passes_off_thread(false, || {
            std::thread::sleep(Duration::from_millis(500));
            false
        })
        .await;
        ticker.abort();
        let observed = ticks.load(Ordering::Relaxed);

        assert!(
            !passed,
            "the closure's verdict is `false`, so the timing assertion below must not be \
             reading a passed pre-flight"
        );
        assert!(
            observed >= 5,
            "the async worker was parked by the pre-flight: a 20ms ticker got {observed} ticks \
             during a 500ms blocking probe, so the probe is not on the blocking pool"
        );
    }

    const SAMPLE_METRIC: &str = r#"{
      "gpu_data": [
        {
          "gpu": 0,
          "mem_usage":   { "used_vram":  { "value": 1234, "unit": "MB" },
                           "total_vram": { "value": 196608, "unit": "MB" } },
          "usage":       { "gfx_activity":  { "value": 42.5, "unit": "%" } },
          "temperature": { "hotspot":  { "value": 68.0, "unit": "C" },
                           "edge":     { "value": null } },
          "power":       { "socket_power": { "value": 410.5, "unit": "W" } }
        }
      ]
    }"#;

    #[test]
    fn parses_a_single_gpu_metric_block() {
        let v: Value = serde_json::from_str(SAMPLE_METRIC).unwrap();
        let m = parse_metrics(&v);
        assert_eq!(m.len(), 1);
        let g = &m[0];
        assert_eq!(g.device_id, "gpu-0");
        assert_eq!(g.vram_used_mb, 1234);
        assert_eq!(g.vram_total_mb, 196_608);
        assert!((g.gpu_utilization_pct - 42.5).abs() < 0.01);
        assert!((g.temperature_c - 68.0).abs() < 0.01);
        assert!((g.power_w - 410.5).abs() < 0.01);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn missing_fields_default_safely() {
        let v: Value = serde_json::from_str(r#"{ "gpu_data": [ { "gpu": 7 } ] }"#).unwrap();
        let m = parse_metrics(&v);
        assert_eq!(m[0].device_id, "gpu-7");
        assert_eq!(m[0].vram_used_mb, 0);
        assert_eq!(m[0].temperature_c, 0.0);
    }

    #[test]
    fn temperature_falls_back_to_edge_when_no_hotspot() {
        let v: Value = serde_json::from_str(
            r#"{ "gpu_data": [ { "gpu": 0, "temperature": { "edge": { "value": 55.0 } } } ] }"#,
        )
        .unwrap();
        let m = parse_metrics(&v);
        assert!((m[0].temperature_c - 55.0).abs() < 0.01);
    }

    #[test]
    fn partition_modes_parse_case_insensitive() {
        let topo = serde_json::json!({
            "partition_mode": "spx",
            "memory_partition_mode": "NPS4",
            "compute_partition_mode": "QPX"
        });
        let info = parse_system_info(None, None, Some(topo));
        assert_eq!(info.partition_mode, ComputePartitionMode::Spx);
        assert_eq!(info.memory_partition_mode, MemoryPartitionMode::Nps4);
        assert_eq!(info.compute_partition_mode, ComputePartitionMode::Qpx);
    }

    #[test]
    fn system_info_uses_market_name_when_available() {
        let stat = serde_json::json!({
            "gpu_data": [
                { "asic": { "market_name": "Instinct MI300X" } },
                { "asic": { "market_name": "Instinct MI300X" } }
            ]
        });
        let info = parse_system_info(None, Some(stat), None);
        assert_eq!(info.physical_gpu_count, 2);
        assert_eq!(info.gpu_model, "Instinct MI300X");
    }

    // --- process parsing -------------------------------------------------

    // gpu_data wrapper + process_list + process_info wrapper +
    // memory_usage.vram_mem {value, unit:"MB"}; second entry has no pid.
    const SAMPLE_PROCESS_WRAPPED: &str = r#"{
      "gpu_data": [
        {
          "gpu": 0,
          "process_list": [
            { "process_info": { "pid": 12345, "name": "vllm",
                "memory_usage": { "vram_mem": { "value": 4096, "unit": "MB" } } } },
            { "process_info": { "name": "no-pid",
                "memory_usage": { "vram_mem": { "value": 100, "unit": "MB" } } } }
          ]
        }
      ]
    }"#;

    // bare top-level array + flat process (no process_info) + raw-bytes vram_mem.
    const SAMPLE_PROCESS_BARE: &str = r#"[
      { "gpu": 3, "processes": [ { "pid": 999, "mem_usage": { "vram_mem": 2147483648 } } ] }
    ]"#;

    #[test]
    fn parses_wrapped_process_list_value_unit_mb() {
        let v: Value = serde_json::from_str(SAMPLE_PROCESS_WRAPPED).unwrap();
        let procs = parse_processes(&v);
        assert_eq!(procs.len(), 1, "the no-pid entry must be skipped");
        assert_eq!(procs[0].pid, 12345);
        assert_eq!(procs[0].device_id, "gpu-0");
        assert_eq!(procs[0].vram_used_mb, 4096);
    }

    #[test]
    fn parses_bare_array_flat_process_raw_bytes() {
        let v: Value = serde_json::from_str(SAMPLE_PROCESS_BARE).unwrap();
        let procs = parse_processes(&v);
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0].pid, 999);
        assert_eq!(procs[0].device_id, "gpu-3");
        // 2 GiB raw bytes → 2048 MB.
        assert_eq!(procs[0].vram_used_mb, 2048);
    }

    #[test]
    fn vram_unit_normalization_bytes_and_mb() {
        // {value, unit:"B"}: 1 GiB → 1024 MB.
        let v: Value = serde_json::from_str(
            r#"{ "gpu_data": [ { "gpu": 0, "process_list": [
                { "pid": 1, "memory_usage": { "vram_mem": { "value": 1073741824, "unit": "B" } } }
            ] } ] }"#,
        )
        .unwrap();
        assert_eq!(parse_processes(&v)[0].vram_used_mb, 1024);

        // {value, unit:"MB"} stays as-is.
        let v: Value = serde_json::from_str(
            r#"{ "gpu_data": [ { "gpu": 0, "process_list": [
                { "pid": 2, "memory_usage": { "vram_mem": { "value": 512, "unit": "MB" } } }
            ] } ] }"#,
        )
        .unwrap();
        assert_eq!(parse_processes(&v)[0].vram_used_mb, 512);
    }

    #[test]
    fn empty_and_garbage_yield_no_processes() {
        assert!(parse_processes(&serde_json::json!({})).is_empty());
        assert!(parse_processes(&serde_json::json!([])).is_empty());
        assert!(parse_processes(&serde_json::json!("garbage")).is_empty());
        assert!(parse_processes(&serde_json::json!(42)).is_empty());
        // gpu entry present but no process list.
        assert!(parse_processes(&serde_json::json!({ "gpu_data": [ { "gpu": 0 } ] })).is_empty());
    }

    #[test]
    fn process_without_pid_is_skipped() {
        let v: Value = serde_json::from_str(
            r#"{ "gpu_data": [ { "gpu": 0, "process_list": [
                { "memory_usage": { "vram_mem": { "value": 100, "unit": "MB" } } }
            ] } ] }"#,
        )
        .unwrap();
        assert!(parse_processes(&v).is_empty());
    }

    /// The limit the timeout tests give the collector. The clock starts at the
    /// call, not when the fake script has written its pid file, so a limit near
    /// the time a loaded runner needs to start a shell would end the run before
    /// the child existed and fail the test as "never started".
    #[cfg(target_os = "linux")]
    const TEST_LIMIT: Duration = Duration::from_secs(10);

    /// A fake `amd-smi` that records its own pid and then sleeps far past any
    /// limit a test sets. `exec` makes the recorded pid the sleeper's own, so
    /// the test watches the process the collector spawned and not a shell that
    /// could exit separately.
    #[cfg(target_os = "linux")]
    fn write_sleeping_amd_smi(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let pid_file = dir.join("child.pid");
        let binary = dir.join("amd-smi");
        rocm_core::fake_executable::write_fake_executable(
            &binary,
            format!(
                "#!/bin/sh\necho $$ > '{}'\nexec sleep 60\n",
                pid_file.display()
            ),
        )
        .unwrap();
        (binary, pid_file)
    }

    /// True while `pid` is a live process. A zombie that only awaits reaping
    /// counts as gone: it has been killed and runs no code.
    #[cfg(target_os = "linux")]
    fn process_is_running(pid: u32) -> bool {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            // The state letter follows the parenthesised command name.
            Ok(stat) => stat
                .rsplit_once(") ")
                .and_then(|(_, rest)| rest.chars().next())
                .is_some_and(|state| state != 'Z' && state != 'X'),
            Err(_) => false,
        }
    }

    /// Waits for the process `pid` to stop running, killing it first if it is
    /// still alive after `grace` so a failing run does not leave a sleeper
    /// behind. Returns whether it was gone without that kill.
    #[cfg(target_os = "linux")]
    async fn gone_within(pid: u32, grace: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + grace;
        while process_is_running(pid) {
            if tokio::time::Instant::now() >= deadline {
                let _ = std::process::Command::new("kill")
                    .args(["-9", &pid.to_string()])
                    .status();
                return false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        true
    }

    #[cfg(target_os = "linux")]
    fn recorded_pid(pid_file: &std::path::Path) -> u32 {
        std::fs::read_to_string(pid_file)
            .expect("the fake amd-smi never started, so the timeout proved nothing")
            .trim()
            .parse()
            .unwrap()
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn run_json_timeout_kills_the_amd_smi_child() {
        let dir = tempfile::tempdir().unwrap();
        let (binary, pid_file) = write_sleeping_amd_smi(dir.path());
        let collector = AmdSmiCollector {
            binary: binary.into(),
        };

        let err = collector
            .run_json_within(TEST_LIMIT, &["metric", "--json"])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"), "{err}");

        let pid = recorded_pid(&pid_file);
        assert!(
            gone_within(pid, Duration::from_secs(5)).await,
            "amd-smi child {pid} was still running after its timeout fired"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn detection_timeout_kills_the_amd_smi_child() {
        let dir = tempfile::tempdir().unwrap();
        let (binary, pid_file) = write_sleeping_amd_smi(dir.path());
        let collector = AmdSmiCollector {
            binary: binary.into(),
        };

        assert!(collector.probe_version(TEST_LIMIT).await.is_none());

        let pid = recorded_pid(&pid_file);
        assert!(
            gone_within(pid, Duration::from_secs(5)).await,
            "amd-smi child {pid} was still running after the detection timeout fired"
        );
    }

    #[tokio::test]
    #[ignore = "requires a real AMD GPU + amd-smi; run manually on hardware"]
    async fn live_processes_no_panic() {
        if let Some(c) = AmdSmiCollector::detect_with_binary("amd-smi").await {
            // Either Ok or Err is acceptable; the contract is "does not panic".
            let _ = c.processes().await;
        }
    }
}
