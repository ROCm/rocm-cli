// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The last stage of a tick: building the [`Snapshot`] from the reducer state
//! and what this tick's stages collected, and publishing it.

use chrono::{DateTime, Utc};
use rocm_dash_core::metrics::{GpuMetrics, Instance, Snapshot};
use rocm_dash_core::observation::GenerationObservationTracker;
use rocm_dash_core::protocol::Event;
use rocm_dash_core::state::StateEvent;
use tracing::trace;

use super::{
    RunLoop, broadcast_and_persist, count_vram_join_misses, enrich_instance_vram, snapshot_latency,
};

impl RunLoop {
    /// Build this tick's snapshot. `warnings` holds what the GPU stage said;
    /// the discovery and scrape warnings are added after it, in that order.
    pub(super) fn assemble_snapshot(
        &mut self,
        gpus: Vec<GpuMetrics>,
        mut warnings: Vec<String>,
        cycle_at: DateTime<Utc>,
        procs_nonempty: bool,
    ) -> Snapshot {
        let mut instances: Vec<Instance> = self.runner.state.instances.values().cloned().collect();
        self.apply_trackers(&mut instances, cycle_at);
        self.attribute_efficiency(&mut instances, &gpus, &mut warnings);
        self.write_back_live_fields(&instances);
        // Attribute per-instance VRAM (per-process where the cgroup join hit,
        // device-summed otherwise). Pure; uses this tick's `gpus` for totals.
        enrich_instance_vram(&mut instances, &gpus, &self.per_container_used);
        self.note_vram_join_misses(&instances, &gpus, procs_nonempty);
        warnings.extend(self.docker_warn.iter().cloned());
        warnings.extend(self.registry_warn.iter().cloned());
        warnings.extend(self.lemonade.discovery_warn.iter().cloned());
        warnings.extend(self.scrape_warns.iter().cloned());
        Snapshot {
            timestamp: cycle_at,
            host: self.host.tick(),
            gpus,
            gpu_system_info: self.gpu.system_info(),
            instances,
            warnings,
        }
    }

    /// Apply the new snapshot to the reducer, the replay ring and the
    /// subscribers.
    pub(super) fn publish(&mut self, snap: Snapshot) {
        self.runner.state.apply(StateEvent::Tick(snap.clone()));
        if let Ok(mut r) = self.ring.lock() {
            r.push(snap.clone());
        }
        broadcast_and_persist(&self.tx, self.persist.as_ref(), Event::Snapshot(snap));
        trace!(tick = self.tick_count, "snapshot broadcast");
    }

    /// EAI-7960: apply per-instance tracker snapshots (gen_tps + observation
    /// metadata) before computing tokens_per_watt so the efficiency field
    /// always derives from the current cycle's valid/held/expired rate.
    fn apply_trackers(&mut self, instances: &mut [Instance], cycle_at: DateTime<Utc>) {
        for inst in instances {
            let (gen_tps, meta) = self
                .telemetry
                .gen_trackers
                .get_mut(&inst.container_id)
                .map_or((None, None), |t| t.snapshot(cycle_at));
            inst.gen_tps = gen_tps;
            inst.gen_tps_observation = meta;
            (inst.ttft_ms, inst.ttft_observation) =
                snapshot_latency(&mut self.telemetry.prev_ttft, &inst.container_id, cycle_at);
            (inst.tpot_ms, inst.tpot_observation) =
                snapshot_latency(&mut self.telemetry.prev_tpot, &inst.container_id, cycle_at);
            inst.gen_tps_last_request = self
                .telemetry
                .gen_trackers
                .get(&inst.container_id)
                .is_some_and(GenerationObservationTracker::is_direct);
        }
    }

    /// Derive per-instance efficiency now that this tick's GPU power is known
    /// and gen_tps reflects the tracker state for this cycle.
    /// Count instances that have throughput + live GPUs but whose gpu_ids
    /// don't line up with any amd-smi device_id — the silent-None failure
    /// mode on real hardware, surfaced via the header ⚠ badge.
    fn attribute_efficiency(
        &self,
        instances: &mut [Instance],
        gpus: &[GpuMetrics],
        warnings: &mut Vec<String>,
    ) {
        let mut id_join_misses = 0usize;
        // Split each GPU's power among the instances sharing it, so two
        // instances on one board don't both claim all of it.
        let attributed = rocm_dash_core::efficiency::attribute_power_w(
            instances,
            gpus,
            &self.per_container_used,
        );
        for (inst, power_w) in instances.iter_mut().zip(attributed) {
            inst.power_w = power_w;
            inst.tokens_per_watt =
                rocm_dash_core::efficiency::instance_tokens_per_watt(inst, power_w);
            if inst.gen_tps.is_some()
                && !inst.gpu_ids.is_empty()
                && !gpus.is_empty()
                && !rocm_dash_core::efficiency::gpu_ids_overlap(&inst.gpu_ids, gpus)
            {
                id_join_misses += 1;
            }
        }
        if id_join_misses > 0 {
            warnings.push(format!(
                "tokens_per_watt: gpu_ids matched no GPU for {id_join_misses} instance(s) \
                 (check HIP_VISIBLE_DEVICES vs amd-smi device_id)"
            ));
        }
    }

    /// Write tracker-derived gen_tps, observation metadata, and TPW back into
    /// the reducer's instances so that the next discovery merge reads current
    /// values (not stale pre-snapshot values from the last upsert).
    fn write_back_live_fields(&mut self, instances: &[Instance]) {
        for inst in instances {
            if let Some(entry) = self.runner.state.instances.get_mut(&inst.container_id) {
                entry.gen_tps = inst.gen_tps;
                entry.gen_tps_observation = inst.gen_tps_observation.clone();
                entry.ttft_ms = inst.ttft_ms;
                entry.ttft_observation = inst.ttft_observation.clone();
                entry.tpot_ms = inst.tpot_ms;
                entry.tpot_observation = inst.tpot_observation.clone();
                entry.gen_tps_last_request = inst.gen_tps_last_request;
                entry.tokens_per_watt = inst.tokens_per_watt;
                entry.power_w = inst.power_w;
            }
        }
    }

    /// Warn only when a real process scrape happened but an instance with
    /// live GPUs still fell back to device-summed (cgroup join missed).
    fn note_vram_join_misses(
        &mut self,
        instances: &[Instance],
        gpus: &[GpuMetrics],
        procs_nonempty: bool,
    ) {
        if !procs_nonempty {
            return;
        }
        let vram_fallbacks = count_vram_join_misses(
            instances,
            gpus,
            &self.per_container_used,
            &self.discovery.managed_roots,
            &self.discovery.managed_non_vllm,
        );
        if vram_fallbacks > 0 {
            self.scrape_warns.push(format!(
                "vram attribution: {vram_fallbacks} instance(s) fell back to device-summed \
                 VRAM (no per-process cgroup or ancestry match; check /proc access)"
            ));
        }
    }
}
