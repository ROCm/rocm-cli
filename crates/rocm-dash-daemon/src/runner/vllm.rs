// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The vLLM stage of a tick: scraping each instance's Prometheus endpoint and
//! feeding the throughput trackers and the latency windows.

use chrono::{DateTime, Utc};
use rocm_dash_collectors::parallel::parallel_scrape;
use rocm_dash_core::metrics::InstanceStatus;
use rocm_dash_core::observation::GenerationObservationTracker;
use rocm_dash_core::state::StateEvent;
use rocm_dash_core::traits::{DiscoveredService, InstanceSample};
use tracing::trace;

use super::discovery::vllm_scrape_targets;
use super::{Due, RunLoop, observe_latency, rebaseline_latency};

impl RunLoop {
    /// Per-instance vLLM metric scrape, parallel, on its own cadence.
    /// Lemonade rows are scraped via their endpoint collectors, so they are
    /// excluded from the vLLM Prometheus targets. Managed non-vLLM services are
    /// excluded too (their engine uses a different parser).
    pub(super) async fn scrape_vllm(&mut self, due: Due, cycle_at: DateTime<Utc>) {
        let Some(prom) = self
            .vllm
            .as_ref()
            .filter(|_| due.instance && !self.runner.state.instances.is_empty())
        else {
            return;
        };
        let targets = vllm_scrape_targets(
            &self.runner.state.instances,
            &self.discovery.lemonade_ids,
            &self.discovery.managed_non_vllm,
        );
        let prom = prom.clone();
        let results = parallel_scrape(targets, move |(id, port)| {
            let prom = prom.clone();
            async move {
                let svc = DiscoveredService {
                    container_id: id.clone(),
                    port: Some(port),
                    ..Default::default()
                };
                prom.fetch_async(&svc).await
            }
        })
        .await;
        let mut fail_count: usize = 0;
        let mut last_err: Option<String> = None;
        for ((id, _port), fetch) in results {
            match fetch {
                Ok(sample) => self.apply_vllm_sample(&id, &sample, cycle_at),
                Err(e) => {
                    fail_count += 1;
                    let msg = format!("{e}");
                    trace!(id = %id, error = %msg, "vllm scrape failed");
                    last_err = Some(msg);
                    // EAI-7960: do NOT clear or remove gen_trackers on failure.
                    // The tracker holds the last-observed rate for the validity
                    // window (clamp(3×instance_tick, 6s, 30s)) and only clears
                    // it after expiry — satisfying the "held" contract.
                    //
                    // Drop the TTFT/TPOT baselines so recovery re-baselines
                    // from the next successful scrape; the trackers keep the
                    // last windowed value Held until its validity lapses.
                    rebaseline_latency(&mut self.telemetry.prev_ttft, &id);
                    rebaseline_latency(&mut self.telemetry.prev_tpot, &id);
                }
            }
        }
        if fail_count > 0 {
            self.scrape_warns.push(match last_err {
                Some(e) => format!("vllm scrape: {fail_count} failed (last: {e})"),
                None => format!("vllm scrape: {fail_count} failed"),
            });
        }
    }

    /// Fold one successful scrape of instance `id` into the trackers, the
    /// latency windows and the instance's KV/request fields.
    fn apply_vllm_sample(&mut self, id: &str, sample: &InstanceSample, cycle_at: DateTime<Utc>) {
        // EAI-7960: drive the per-instance tracker with the
        // cumulative counter when present; omitted counter leaves
        // the tracker (and its held value) untouched.
        if let Some(cur) = sample.gen_tokens_total {
            self.telemetry
                .gen_trackers
                .entry(id.to_string())
                .or_insert_with(|| GenerationObservationTracker::new(self.opts.instance_tick))
                .observe_counter(cur, cycle_at);
        }
        // gen_tps is written to the instance in the snapshot
        // assembly (tracker.snapshot per cycle_at).
        //
        // Windowed avg latency (ms) from the cumulative TTFT/TPOT
        // histograms. Only a window with new requests produces a
        // value; the tracker holds it, then expires it, in the
        // snapshot assembly.
        observe_latency(
            &mut self.telemetry.prev_ttft,
            id,
            self.opts.instance_tick,
            sample.ttft_sum_s,
            sample.ttft_count,
            cycle_at,
        );
        observe_latency(
            &mut self.telemetry.prev_tpot,
            id,
            self.opts.instance_tick,
            sample.tpot_sum_s,
            sample.tpot_count,
            cycle_at,
        );
        if let Some(mut inst) = self.runner.state.instances.get(id).cloned() {
            inst.kv_cache_usage_pct = sample.kv_cache_usage_pct;
            inst.running_reqs = sample.running_reqs;
            inst.waiting_reqs = sample.waiting_reqs;
            // Docker-discovered instances have no
            // `ManagedServiceRecord` to promote their status, so
            // they start life as `Starting`. A successful vLLM
            // Prometheus scrape is the first hard evidence the
            // instance is actually serving requests, so promote
            // it to `Ready` here.
            if matches!(inst.status, InstanceStatus::Starting { .. }) {
                inst.status = InstanceStatus::Ready;
            }
            self.runner.state.apply(StateEvent::InstanceUpserted(inst));
        }
    }
}
