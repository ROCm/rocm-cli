// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The GPU stage of a tick: adopting the background amd-smi detection, then
//! reading GPU metrics, power caps and system info.

use std::collections::HashMap;

use rocm_dash_collectors::amd_smi::AmdSmiCollector;
use rocm_dash_core::metrics::{GpuMetrics, GpuSystemInfo};
use tracing::{info, warn};

use super::{AmdSmiDetectPlan, RunnerOptions, amd_smi_detect_plan};

/// What the background detection task sends back: the collector, if amd-smi
/// found a usable GPU, and the first `system_info()` read through it.
type Detection = (Option<AmdSmiCollector>, Option<GpuSystemInfo>);

/// Everything the loop knows about the GPU from one tick to the next.
pub(super) struct GpuStage {
    init_rx: tokio::sync::oneshot::Receiver<Detection>,
    init_done: bool,
    collector: Option<AmdSmiCollector>,
    system_info: Option<GpuSystemInfo>,
    last_sysinfo_refresh: u64,
    /// Static per-GPU power caps (`amd-smi static`), refreshed on the sysinfo
    /// cadence and stamped onto each tick's metrics. Empty until first fetched.
    power_limits: HashMap<String, f32>,
    last_power_limit_refresh: Option<u64>,
    warned_no_power_limits: bool,
}

impl GpuStage {
    /// Start amd-smi detection off the critical path and return the stage that
    /// will adopt its result.
    ///
    /// GPU detection plus the first `system_info()` can take up to ~15s on some
    /// hosts (subprocess spawn plus the per-call detect/run timeouts). Doing it
    /// inline blocked the run loop's very first tick — and thus managed-service
    /// discovery and the first snapshot broadcast — behind it, so an
    /// already-running model did not surface in the dashboard until GPU
    /// detection finished (a visible ~15-20s "0 models running" lag while
    /// `rocm services` already reported it). Run detection off the critical
    /// path: the loop starts ticking immediately (surfacing serving instances
    /// within one discovery tick) and GPU metrics fill in the moment detection
    /// lands.
    pub(super) fn spawn_detection(opts: &RunnerOptions) -> Self {
        let detect_plan = amd_smi_detect_plan(
            opts.amd_smi_binary.clone(),
            opts.amd_smi_skip_device_preflight,
            opts.amd_smi_gpu_reachable,
            opts.amd_smi_host_kfd_device.clone(),
        );
        let (init_tx, init_rx) = tokio::sync::oneshot::channel::<Detection>();
        tokio::spawn(async move {
            let gpu = match detect_plan {
                AmdSmiDetectPlan::SkipDevicePreflight(binary) => {
                    AmdSmiCollector::detect_with_binary_skipping_device_preflight(binary).await
                }
                AmdSmiDetectPlan::Detect(binary, gpu_reachable, host_kfd_device) => {
                    AmdSmiCollector::detect_with_binary(binary, gpu_reachable, &host_kfd_device)
                        .await
                }
            };
            let info = match &gpu {
                Some(g) => Some(g.system_info().await),
                None => None,
            };
            let _ = init_tx.send((gpu, info));
        });
        Self {
            init_rx,
            init_done: false,
            collector: None,
            system_info: None,
            last_sysinfo_refresh: 0,
            power_limits: HashMap::new(),
            last_power_limit_refresh: None,
            warned_no_power_limits: false,
        }
    }

    /// The collector, once detection has found one.
    pub(super) const fn collector(&self) -> Option<&AmdSmiCollector> {
        self.collector.as_ref()
    }

    /// The last system info read, for the snapshot.
    pub(super) fn system_info(&self) -> Option<GpuSystemInfo> {
        self.system_info.clone()
    }

    /// Adopt the background amd-smi detection result the moment it lands,
    /// without ever blocking the loop while it is still in flight. Until then
    /// the collector stays `None` (GPU panels read "unavailable") but discovery
    /// and snapshots run every tick, so serving instances appear promptly.
    pub(super) fn adopt_detection(&mut self, tick_count: u64) {
        if self.init_done {
            return;
        }
        match self.init_rx.try_recv() {
            Ok((detected, info)) => {
                self.init_done = true;
                if let Some(i) = &info {
                    info!(
                        gpus = i.physical_gpu_count,
                        model = %i.gpu_model,
                        rocm = i.rocm_version.as_deref().unwrap_or("?"),
                        "amd-smi detected"
                    );
                } else {
                    warn!(
                        "amd-smi not available (no accessible GPU device or `amd-smi version` failed); GPU disabled"
                    );
                }
                self.collector = detected;
                self.system_info = info;
                self.last_sysinfo_refresh = tick_count;
            }
            // The detection task dropped its sender without ever sending.
            // It has no fallible await today, so this is latent rather than
            // a live path — but if it ever regressed, polling `Empty`
            // forever would hang `init_done` at false and suppress the
            // honest "unavailable" warning below. Settle as unavailable and
            // say so once, so the badge resolves instead of silently never
            // clearing.
            Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                self.init_done = true;
                warn!("amd-smi detection task ended without a result; GPU disabled");
            }
            Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {}
        }
    }

    /// This tick's GPU metrics, with each GPU's power cap stamped on, and the
    /// system info refreshed when its cadence is due. A problem worth the
    /// header's ⚠ badge goes onto `warnings`.
    pub(super) async fn sample(
        &mut self,
        tick_count: u64,
        sysinfo_refresh_ticks: u64,
        gpu_reachable: bool,
        warnings: &mut Vec<String>,
    ) -> Vec<GpuMetrics> {
        // Power caps are static, so they refresh on the sysinfo cadence. Fetch
        // them alongside this tick's metrics instead of ahead of it, so the
        // refresh tick pays one amd-smi round trip, not two in a row.
        let refresh_limits = self.collector.is_some()
            && self
                .last_power_limit_refresh
                .is_none_or(|at| tick_count.saturating_sub(at) >= sysinfo_refresh_ticks);
        let mut gpus = if let Some(g) = &self.collector {
            let (limits, metrics) = tokio::join!(
                async {
                    if refresh_limits {
                        Some(g.power_limits().await)
                    } else {
                        None
                    }
                },
                g.metrics()
            );
            if let Some(res) = limits {
                self.note_power_limits(res.ok(), tick_count);
            }
            match metrics {
                Ok(v) => v,
                Err(e) => {
                    warnings.push(format!("amd-smi metric: {e}"));
                    Vec::new()
                }
            }
        } else if self.init_done {
            // If the caller passed `amd_smi_gpu_reachable: true` (in practice,
            // only the WSL wiring in `apps/rocm/src/dash.rs` does — it gates the
            // rocm-core verdict on `is_wsl_host()`) and amd-smi *still* found
            // nothing, that's a real contradiction worth calling out — plumbing
            // readiness (e.g. `wsl_rocdxg_ready`) is not the same as amd-smi
            // enumerating a supported GPU, and a generic "device inaccessible"
            // message would flatly contradict what `examine` just told the same
            // user. Otherwise (bare metal, or nothing told us the GPU is
            // reachable) the device pre-flight itself may have failed, or it
            // passed but the binary was missing/unresolvable/failed to run —
            // both causes are named since either is possible here.
            warnings.push(if gpu_reachable {
                "amd-smi is missing, unresolvable, or failed to run, even though a GPU was \
                 detected by other means (WSL ROCDXG bridge) - if it is installed, this GPU \
                 model may not be supported by the installed amd-smi/ROCm, or not supported on \
                 WSL yet"
                    .into()
            } else {
                "amd-smi unavailable (not installed, unresolvable, or the GPU device is \
                 inaccessible)"
                    .into()
            });
            Vec::new()
        } else {
            // Detection is still in flight (spawned off the critical path), so
            // no collector is transient here. Stay silent instead of flashing a
            // false "unavailable" alarm on healthy hardware for the ~15s window
            // until the first detection result lands.
            Vec::new()
        };

        for g in &mut gpus {
            g.power_limit_w = self.power_limits.get(&g.device_id).copied();
        }

        if let Some(g) = &self.collector
            && tick_count.saturating_sub(self.last_sysinfo_refresh) >= sysinfo_refresh_ticks
        {
            self.system_info = Some(g.system_info().await);
            self.last_sysinfo_refresh = tick_count;
        }
        gpus
    }

    /// Fold a power-cap fetch into what the stage holds. `limits` is `None`
    /// when the fetch failed.
    fn note_power_limits(&mut self, limits: Option<HashMap<String, f32>>, tick_count: u64) {
        match limits {
            // An empty map (a schema the parser no longer matches) must
            // not wipe caps we already hold, and is worth saying once.
            Some(l) if l.is_empty() => {
                if self.power_limits.is_empty() && !self.warned_no_power_limits {
                    warn!("amd-smi static reported no readable power cap; power stays uncolored");
                    self.warned_no_power_limits = true;
                }
            }
            Some(l) => self.power_limits = l,
            // A failed fetch keeps the previous caps; retry next interval.
            None => {}
        }
        self.last_power_limit_refresh = Some(tick_count);
    }
}
