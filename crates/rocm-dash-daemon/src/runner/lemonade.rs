// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The Lemonade stage of a tick: probing the external endpoint and the managed
//! ones, reconciling what an external probe discovers, and attributing the
//! last-request throughput to the one row it belongs to.

use std::collections::HashMap;
use std::time::Duration;

use chrono::{DateTime, Utc};
use rocm_dash_collectors::lemonade::LemonadeCollector;
use rocm_dash_collectors::parallel::parallel_scrape;
use rocm_dash_core::observation::GenerationObservationTracker;
use rocm_dash_core::traits::{CollectorError, DiscoveredService, InstanceSample};
use tracing::info;

use super::discovery::Reconcile;
use super::{Due, RunLoop, RunnerOptions};

/// Row identity and accepted model names for singleton Lemonade attribution.
#[derive(Clone)]
struct LemonadeRow {
    id: String,
    model_names: Vec<String>,
}

#[derive(Clone)]
struct LemonadeEndpoint {
    host: String,
    port: u16,
    collector: LemonadeCollector,
    rows: Vec<LemonadeRow>,
    /// The endpoint is the external probe (not a registry-managed target). This
    /// decides how strictly health is read: an external server that starts to
    /// require credentials is a failure to report, a managed target that does not
    /// serve the Lemonade protocol is not. It is a property of the endpoint, not
    /// of the tick.
    external: bool,
    /// This tick is a discovery tick: rows are rebuilt from health. External
    /// endpoints also appear on scrape-only ticks, with this `false`.
    discover_external: bool,
}

impl LemonadeEndpoint {
    fn warning(&self, phase: &str, error: &impl std::fmt::Display) -> String {
        let mut ids: Vec<&str> = self.rows.iter().map(|row| row.id.as_str()).collect();
        ids.sort_unstable();
        format!(
            "lemonade {phase} {}:{} [{}]: {error}",
            self.host,
            self.port,
            ids.join(", ")
        )
    }
}

/// What probing one endpoint returned.
struct Probed {
    /// The services the endpoint's health lists; `Some` only on a discovery
    /// probe of an external endpoint.
    discovered: Option<Vec<DiscoveredService>>,
    rows: Vec<LemonadeRow>,
    /// The one row the last-request stats belong to, if exactly one qualifies.
    attributed_id: Option<String>,
    /// The stats ride with the id they belong to, so a fetch cannot exist
    /// without the row that attribution picked.
    stats: Option<(String, Result<InstanceSample, CollectorError>)>,
}

/// What the loop keeps about Lemonade from one tick to the next.
pub(super) struct LemonadeStage {
    /// The external probe's collector; `None` unless `enable_lemonade` is set.
    collector: Option<LemonadeCollector>,
    /// Persistent endpoint collectors share their reqwest connection pools
    /// across cycles.
    managed_collectors: HashMap<(String, u16), LemonadeCollector>,
    /// The last external discovery's warning. Discovery runs on its own (slower)
    /// cadence, so the warning is kept until that cadence runs again instead of
    /// blinking the header ⚠ badge on and off.
    pub(super) discovery_warn: Option<String>,
}

impl LemonadeStage {
    /// Probe-based Lemonade discovery, gated on `opts.enable_lemonade` (the
    /// dashboard config default is on; `RunnerOptions::default()` is off).
    /// Distinct from Docker/vLLM discovery — a local server, not a container —
    /// so it is tracked separately from the Docker known set.
    pub(super) fn new(opts: &RunnerOptions) -> Self {
        let collector = opts.enable_lemonade.then(|| {
            info!(
                host = %opts.lemonade_host,
                port = opts.lemonade_port,
                "lemonade discovery enabled"
            );
            LemonadeCollector::new(
                opts.lemonade_host.clone(),
                opts.lemonade_port,
                Duration::from_millis(1500),
            )
        });
        Self {
            collector,
            managed_collectors: HashMap::new(),
            discovery_warn: None,
        }
    }
}

impl RunLoop {
    /// Independent endpoints run concurrently, but health always precedes
    /// stats within each endpoint. Last-request stats have no model identity:
    /// only a singleton loaded set matching exactly one row can own the rate.
    pub(super) async fn probe_lemonade(&mut self, due: Due, cycle_at: DateTime<Utc>) {
        if !(due.discovery || due.instance) {
            return;
        }
        let managed_endpoint = self.discovery.managed_lemonade.iter().any(|target| {
            crate::registry::endpoints_match(
                &target.host,
                target.port,
                &self.opts.lemonade_host,
                self.opts.lemonade_port,
            )
        });
        let mut endpoints = Vec::new();
        endpoints.extend(self.external_endpoint(managed_endpoint, due));
        endpoints.extend(self.managed_endpoints(due.instance));
        let scrape_now = due.instance;
        let results = parallel_scrape(endpoints, move |endpoint| {
            probe_endpoint(endpoint, scrape_now)
        })
        .await;
        for (endpoint, result) in results {
            self.apply_probe(&endpoint, result, cycle_at);
        }
    }

    /// The external endpoint to probe this tick, if any. When a registry target
    /// already owns the configured endpoint, the registry binding wins: the
    /// external rows are dropped and no external probe runs.
    fn external_endpoint(&mut self, managed_endpoint: bool, due: Due) -> Option<LemonadeEndpoint> {
        let collector = self.lemonade.collector.as_ref()?;
        if managed_endpoint && due.discovery {
            // Registry binding wins even if its configured model differs
            // from health. Never attach external controls to that binding.
            Reconcile {
                state: &mut self.runner.state,
                telemetry: &mut self.telemetry,
                tx: &self.tx,
                persist: self.persist.as_ref(),
            }
            .reconcile_lemonade(&[], &mut self.discovery.lemonade_ids);
            self.lemonade.discovery_warn = None;
            None
        } else if !managed_endpoint && (due.discovery || !self.discovery.lemonade_ids.is_empty()) {
            Some(LemonadeEndpoint {
                host: self.opts.lemonade_host.clone(),
                port: self.opts.lemonade_port,
                collector: collector.clone(),
                rows: self
                    .discovery
                    .lemonade_ids
                    .iter()
                    .filter_map(|id| {
                        self.runner.state.instances.get(id).map(|inst| LemonadeRow {
                            id: id.clone(),
                            model_names: vec![inst.model_name.clone()],
                        })
                    })
                    .collect(),
                external: true,
                discover_external: due.discovery,
            })
        } else {
            None
        }
    }

    /// The managed endpoints to scrape this tick: the registry's Lemonade
    /// targets grouped by endpoint, one collector per group. The cached
    /// collectors of endpoints no target uses any more are dropped on every
    /// pass; endpoints are returned only when a scrape is due.
    fn managed_endpoints(&mut self, scrape_now: bool) -> Vec<LemonadeEndpoint> {
        let mut groups: HashMap<(String, u16), Vec<LemonadeRow>> = HashMap::new();
        for target in &self.discovery.managed_lemonade {
            // Use the registry's endpoint equivalence without rewriting the
            // selected request host or conflating IPv4 and IPv6 listeners.
            // Prefer the cached representative so reorder keeps its client.
            // A cached collector dials a fixed address, so it is reused
            // only when it would dial the same host as this target.
            let endpoint = groups
                .keys()
                .find(|(host, port)| {
                    crate::registry::endpoints_match(host, *port, &target.host, target.port)
                        && crate::registry::cached_collector_reusable(host, &target.host)
                })
                .or_else(|| {
                    self.lemonade
                        .managed_collectors
                        .keys()
                        .find(|(host, port)| {
                            crate::registry::endpoints_match(host, *port, &target.host, target.port)
                                && crate::registry::cached_collector_reusable(host, &target.host)
                        })
                })
                .cloned()
                .unwrap_or_else(|| (target.host.clone(), target.port));
            groups.entry(endpoint).or_default().push(LemonadeRow {
                id: target.service_id.clone(),
                model_names: vec![target.model_ref.clone(), target.canonical_model_id.clone()],
            });
        }
        self.lemonade
            .managed_collectors
            .retain(|endpoint, _| groups.contains_key(endpoint));
        if !scrape_now {
            return Vec::new();
        }
        let mut endpoints = Vec::new();
        for ((host, port), rows) in groups {
            let collector = self
                .lemonade
                .managed_collectors
                .entry((host.clone(), port))
                .or_insert_with(|| {
                    LemonadeCollector::new(
                        crate::registry::scrape_host(&host),
                        port,
                        Duration::from_millis(1500),
                    )
                })
                .clone();
            endpoints.push(LemonadeEndpoint {
                host,
                port,
                collector,
                rows,
                external: false,
                discover_external: false,
            });
        }
        endpoints
    }

    /// Fold one endpoint's probe into the loop's state: reconcile what an
    /// external discovery found, drop the attribution of rows the evidence no
    /// longer supports, and feed the attributed row's tracker.
    fn apply_probe(
        &mut self,
        endpoint: &LemonadeEndpoint,
        result: Result<Probed, CollectorError>,
        cycle_at: DateTime<Utc>,
    ) {
        let Probed {
            discovered,
            rows,
            attributed_id,
            stats,
        } = match result {
            Ok(probed) => {
                if endpoint.discover_external {
                    self.lemonade.discovery_warn = None;
                }
                probed
            }
            Err(error) => {
                // A failed external discovery still removes rows immediately,
                // but reports why they disappeared. A never-seen endpoint
                // with nothing listening stays quiet; one that answers with
                // an HTTP or body error warns even on first contact.
                // Managed failures retain only the existing hold.
                if !endpoint.discover_external {
                    self.scrape_warns.push(endpoint.warning("health", &error));
                    return;
                }
                let absent = endpoint.rows.is_empty()
                    && rocm_dash_collectors::lemonade::is_connect_error(&error);
                self.lemonade.discovery_warn =
                    (!absent).then(|| endpoint.warning("health", &error));
                Probed {
                    discovered: Some(Vec::new()),
                    rows: Vec::new(),
                    attributed_id: None,
                    stats: None,
                }
            }
        };
        if let Some(services) = discovered {
            Reconcile {
                state: &mut self.runner.state,
                telemetry: &mut self.telemetry,
                tx: &self.tx,
                persist: self.persist.as_ref(),
            }
            .reconcile_lemonade(&services, &mut self.discovery.lemonade_ids);
        }
        // Healthy contradictory/ambiguous evidence invalidates prior
        // attribution immediately, even off the stats cadence.
        for row in &rows {
            if Some(&row.id) != attributed_id.as_ref() {
                self.telemetry.gen_trackers.remove(&row.id);
            }
        }
        if let Some((stats_id, stats)) = stats {
            match stats {
                Ok(sample) => {
                    if let Some(rate) = sample.gen_tps {
                        self.telemetry
                            .gen_trackers
                            .entry(stats_id)
                            .or_insert_with(|| {
                                GenerationObservationTracker::new(self.opts.instance_tick)
                            })
                            .observe_direct(rate, cycle_at);
                    }
                }
                Err(error) => self.scrape_warns.push(endpoint.warning("stats", &error)),
            }
        }
    }
}

/// Probe one endpoint: health first, then — when a scrape is due and exactly one
/// row owns the last request — that row's stats.
async fn probe_endpoint(
    endpoint: LemonadeEndpoint,
    scrape_now: bool,
) -> Result<Probed, CollectorError> {
    // A managed row can be a server without the Lemonade protocol
    // (a direct llama-server). It stays listed with throughput
    // unavailable and no standing warning; real failures still warn.
    let health = if endpoint.external {
        endpoint.collector.fetch_health().await?
    } else if let Some(health) = endpoint.collector.fetch_health_if_router().await? {
        health
    } else {
        return Ok(Probed {
            discovered: None,
            rows: endpoint.rows.clone(),
            attributed_id: None,
            stats: None,
        });
    };
    let discovered = endpoint.discover_external.then(|| {
        rocm_dash_collectors::lemonade::services_from_health(&endpoint.host, endpoint.port, &health)
    });
    let rows = discovered.as_ref().map_or_else(
        || endpoint.rows.clone(),
        |services| {
            services
                .iter()
                .map(|service| LemonadeRow {
                    id: service.container_id.clone(),
                    model_names: vec![service.model_name.clone()],
                })
                .collect()
        },
    );
    let attribution = health.stats_model();
    let mut matching = rows.iter().filter(|row| {
        attribution
            .as_ref()
            .is_some_and(|model| row.model_names.iter().any(|name| name == model))
    });
    let attributed_id = matching
        .next()
        .filter(|_| matching.next().is_none())
        .map(|row| row.id.clone());
    let stats = match attributed_id.clone() {
        Some(id) if scrape_now => Some((id, endpoint.collector.fetch_stats().await)),
        _ => None,
    };
    Ok(Probed {
        discovered,
        rows,
        attributed_id,
        stats,
    })
}
