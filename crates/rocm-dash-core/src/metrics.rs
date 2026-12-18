// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Live metric types. snake_case + units encoded in field names.
//!
//! `InstanceStatus`'s predicates and labels are the shared ones for that status; the colours
//! that show it are chosen in the dash-TUI's `ui/theme.rs`.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::partition::{ComputePartitionMode, MemoryPartitionMode};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Snapshot {
    pub timestamp: DateTime<Utc>,
    pub host: SystemMetrics,
    pub gpus: Vec<GpuMetrics>,
    pub gpu_system_info: Option<GpuSystemInfo>,
    pub instances: Vec<Instance>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SystemMetrics {
    pub cpu_overall_pct: f32,
    pub cpu_per_core_pct: Vec<f32>,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
    pub swap_used_mb: u64,
    pub swap_total_mb: u64,
    pub disk_read_bps: u64,
    pub disk_write_bps: u64,
    pub net_rx_bps: u64,
    pub net_tx_bps: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GpuMetrics {
    pub device_id: String,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub gpu_utilization_pct: f32,
    pub temperature_c: f32,
    pub power_w: f32,
    /// The board's power cap (W), when the platform reports one. Warning
    /// thresholds are derived from it; `None` means unknown (never `0`), and
    /// consumers must not substitute another part's limit. Serde-default so
    /// older recordings load.
    #[serde(default)]
    pub power_limit_w: Option<f32>,
    pub clock_mhz: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GpuSystemInfo {
    pub rocm_version: Option<String>,
    pub driver_version: Option<String>,
    pub gpu_model: String,
    pub physical_gpu_count: u32,
    pub logical_gpu_count: u32,
    pub partition_mode: ComputePartitionMode,
    pub memory_partition_mode: MemoryPartitionMode,
    pub compute_partition_mode: ComputePartitionMode,
    pub vram_per_logical_gpu_mb: u64,
    pub llama_server_build: Option<String>,
    pub ccr_version: Option<String>,
    pub llamacpp_backend: Option<String>,
}

/// A coarse phase within an instance's startup, parsed from the serve logs.
///
/// Ordered by the lifecycle it represents: pull the weights, load them onto
/// the device, then warm the engine up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StartupPhase {
    /// Fetching model weights (e.g. a Hugging Face download).
    Downloading,
    /// Loading weights onto the device / initializing the engine.
    Loading,
    /// Weights loaded; warming up (CUDA-graph capture, warmup requests).
    Warmup,
}

impl StartupPhase {
    /// Short UPPERCASE label for status chips.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Downloading => "DOWNLOADING",
            Self::Loading => "LOADING",
            Self::Warmup => "WARMUP",
        }
    }

    /// Parse a lowercase phase token (as persisted in a `ManagedServiceRecord`'s
    /// `startup_phase` field) back into a phase. Unknown tokens yield `None`.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "downloading" => Some(Self::Downloading),
            "loading" => Some(Self::Loading),
            "warmup" => Some(Self::Warmup),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum InstanceStatus {
    /// The endpoint has passed its model-ready probe (HTTP `/v1/models` or
    /// equivalent) and is serving inference requests.
    Ready,
    Running,
    /// Coming up but not yet ready. `phase` carries a coarse startup stage
    /// parsed from the serve logs when known (`None` for sources that expose
    /// no readiness detail, e.g. Docker-discovered containers).
    Starting {
        phase: Option<StartupPhase>,
    },
    Stopped,
    Error,
    #[default]
    Unknown,
}

impl InstanceStatus {
    /// True for a status that means "actively serving" from the user's point
    /// of view. `Ready` is the precise state; `Running` is kept as a synonym
    /// for sources that have not yet been wired to the real readiness probe
    /// (e.g. Docker-discovered containers before their first successful scrape).
    #[must_use]
    pub const fn is_serving(self) -> bool {
        matches!(self, Self::Ready | Self::Running)
    }

    /// True while the instance is coming up but not yet ready.
    #[must_use]
    pub const fn is_starting(self) -> bool {
        matches!(self, Self::Starting { .. })
    }

    /// True for a status that belongs in a "running" listing: serving, or on
    /// its way there (`Starting`). A starting service is otherwise invisible
    /// until its readiness probe passes.
    #[must_use]
    pub const fn counts_as_running(self) -> bool {
        self.is_serving() || self.is_starting()
    }

    /// Short UPPERCASE label for status chips. `Starting` surfaces its startup
    /// phase (e.g. `LOADING`) when one is known, else the generic `STARTING`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ready => "READY",
            Self::Running => "RUNNING",
            Self::Starting { phase: Some(phase) } => phase.label(),
            Self::Starting { phase: None } => "STARTING",
            Self::Stopped => "STOPPED",
            Self::Error => "ERROR",
            Self::Unknown => "UNKNOWN",
        }
    }
}

/// Whether a sampled metric value originated in the current scrape window or
/// was carried forward from a prior one.
///
/// A `gen_tps` paired with `Held` means the counter did not advance during the
/// last window; the value is shown for continuity. A `gen_tps` with no metadata
/// (i.e. `gen_tps_observation == None`) means the freshness is unknown —
/// typically a legacy snapshot recorded before this field was introduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationFreshness {
    /// Value measured during the most recent scrape window.
    Fresh,
    /// Value carried forward from a prior scrape; the source counter did not
    /// advance in the last window.
    Held,
}

/// Provenance metadata for a sampled observation.
///
/// Attached to an `Option<ObservationMetadata>` field alongside the numeric
/// value. Absent metadata (`None`) means freshness is unknown — never fabricated
/// as `Fresh` for legacy payloads.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObservationMetadata {
    /// UTC instant at which this value was recorded.
    pub observed_at: DateTime<Utc>,
    /// Whether the value is from the current scrape or held from a prior one.
    pub freshness: ObservationFreshness,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Instance {
    /// Lifecycle ownership proven by discovery from a managed-service record.
    /// Missing ownership in legacy snapshots is not permission to mutate.
    #[serde(default)]
    pub managed: bool,
    pub container_id: String,
    pub container_name: String,
    pub status: InstanceStatus,
    pub model_name: String,
    pub gpu_ids: Vec<String>,
    pub partition_info: Option<String>,
    pub quantization: Option<String>,
    /// The ROCm version pinned for the instance's GPU backend, when the
    /// engine reported one. Omitted from JSON when `None`; a snapshot or replay
    /// written before this field has no such key and reads back as `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_rocm_version: Option<String>,
    pub tensor_parallel_size: u32,
    pub port: Option<u16>,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub kv_cache_usage_pct: Option<f32>,
    pub running_reqs: Option<u32>,
    pub waiting_reqs: Option<u32>,
    /// Live generation throughput (tokens/s), derived from the vLLM
    /// `generation_tokens_total` counter rate. `None` until two scrapes seen.
    #[serde(default)]
    pub gen_tps: Option<f64>,
    /// Freshness provenance for [`Instance::gen_tps`]. `None` when unknown
    /// (legacy snapshots) — absence is never interpreted as `Fresh`.
    /// Omitted from JSON when `None` to preserve wire back-compat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_tps_observation: Option<ObservationMetadata>,
    /// True when [`Instance::gen_tps`] is the endpoint's most recent completed
    /// request rate (Lemonade `/stats`), which stays unchanged while the server is
    /// idle, rather than a live counter rate. Omitted from JSON when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gen_tps_last_request: bool,
    /// Efficiency: `gen_tps` ÷ the power (W) attributed to this instance
    /// ([`Instance::power_w`]). `None` when throughput or GPU power telemetry
    /// is unavailable.
    #[serde(default)]
    pub tokens_per_watt: Option<f64>,
    /// Board power (W) attributed to this instance: each GPU's power split among
    /// the instances sharing it (see `efficiency::attribute_power_w`). `None`
    /// when no occupied GPU reports power. Serde-default for replay back-compat.
    #[serde(default)]
    pub power_w: Option<f64>,
    /// Live average time-to-first-token (ms), windowed from the vLLM TTFT
    /// histogram. `None` until a window sees new requests (or absent for
    /// non-vLLM engines); Observe shows `—`. Serde-default for NDJSON replay back-compat.
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    /// Freshness provenance for [`Instance::ttft_ms`]. A value with no new
    /// requests in the latest scrape window is `Held` until the observation
    /// validity window lapses, then cleared. `None` when unknown (legacy
    /// snapshots). Omitted from JSON when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_observation: Option<ObservationMetadata>,
    /// Live average time-per-output-token (ms), windowed from the vLLM TPOT
    /// histogram. `None` until a window sees new requests (or absent);
    /// Observe shows `—`.
    #[serde(default)]
    pub tpot_ms: Option<f64>,
    /// Freshness provenance for [`Instance::tpot_ms`]; same semantics as
    /// [`Instance::ttft_observation`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_observation: Option<ObservationMetadata>,
    pub launch_args: Vec<String>,
    pub env_vars: std::collections::BTreeMap<String, String>,
    pub log_file: Option<String>,
}

impl Instance {
    /// External Lemonade discovery uses the engine marker, not the instance id.
    /// This identifies provenance independently of the current serving status.
    #[must_use]
    pub fn is_external_lemonade(&self) -> bool {
        !self.managed && self.container_name == "lemonade"
    }

    /// The finite throughput that is current, for figures that sum instances.
    ///
    /// A rate that is only the endpoint's last completed request
    /// ([`Instance::gen_tps_last_request`]) is excluded: it stays unchanged while
    /// the server is idle, so adding it to a node total would show an idle server
    /// as still generating. The Instances views show such a rate, labelled, and
    /// so do the Services overlay rows and its quick preview.
    #[must_use]
    pub fn live_gen_tps(&self) -> Option<f64> {
        self.gen_tps
            .filter(|v| v.is_finite() && !self.gen_tps_last_request)
    }

    /// [`Instance::tokens_per_watt`] when it derives from live throughput; `None`
    /// when it derives from a last-request rate (see [`Instance::live_gen_tps`]).
    #[must_use]
    pub fn live_tokens_per_watt(&self) -> Option<f64> {
        self.tokens_per_watt.filter(|_| !self.gen_tps_last_request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_deserializes_without_efficiency_fields() {
        // Replay back-compat: NDJSON sessions recorded before tokens_per_watt /
        // ttft_ms / tpot_ms existed must still load, defaulting them to None.
        let legacy = r#"{
            "container_id": "c1", "container_name": "vllm-a", "status": "running",
            "model_name": "deepseek-r1", "gpu_ids": ["0"], "partition_info": null,
            "quantization": null, "tensor_parallel_size": 1, "port": 8000,
            "vram_used_mb": 0, "vram_total_mb": 0, "kv_cache_usage_pct": 42.0,
            "running_reqs": 3, "waiting_reqs": 0, "launch_args": [], "env_vars": {},
            "log_file": null
        }"#;
        let inst: Instance = serde_json::from_str(legacy).expect("legacy instance must parse");
        assert!(
            !inst.managed,
            "legacy snapshots do not grant lifecycle control"
        );
        assert_eq!(inst.gen_tps, None);
        assert_eq!(inst.tokens_per_watt, None);
        assert_eq!(inst.ttft_ms, None);
        assert_eq!(inst.tpot_ms, None);
        assert_eq!(inst.kv_cache_usage_pct, Some(42.0));
    }

    #[test]
    fn gpu_metrics_deserializes_without_power_limit() {
        // Replay back-compat: recordings made before `power_limit_w` existed
        // must load with the limit unknown, never 0.
        let legacy = r#"{
            "device_id": "gpu-0", "vram_used_mb": 1, "vram_total_mb": 2,
            "gpu_utilization_pct": 3.0, "temperature_c": 4.0, "power_w": 5.0,
            "clock_mhz": null
        }"#;
        let g: GpuMetrics = serde_json::from_str(legacy).expect("legacy GPU must parse");
        assert_eq!(g.power_limit_w, None);
        assert!((g.power_w - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn instance_ownership_round_trips_and_defaults_to_false() {
        assert!(!Instance::default().managed);
        for managed in [false, true] {
            let inst = Instance {
                managed,
                ..Instance::default()
            };
            let json = serde_json::to_value(&inst).expect("serialize");
            assert_eq!(json["managed"], managed);
            let back: Instance = serde_json::from_value(json).expect("deserialize");
            assert_eq!(back.managed, managed);
        }
    }

    #[test]
    fn a_last_request_rate_is_not_live_throughput_or_live_efficiency() {
        let live = Instance {
            gen_tps: Some(40.0),
            tokens_per_watt: Some(0.5),
            ..Instance::default()
        };
        assert_eq!(live.live_gen_tps(), Some(40.0));
        assert_eq!(live.live_tokens_per_watt(), Some(0.5));
        let last = Instance {
            gen_tps_last_request: true,
            ..live
        };
        assert_eq!(last.live_gen_tps(), None);
        assert_eq!(last.live_tokens_per_watt(), None);
        // The rate itself is still there for views that label it.
        assert_eq!(last.gen_tps, Some(40.0));
        for bad in [f64::NAN, f64::INFINITY] {
            let inst = Instance {
                gen_tps: Some(bad),
                ..Instance::default()
            };
            assert_eq!(inst.live_gen_tps(), None);
        }
    }

    #[test]
    fn external_lemonade_predicate_ignores_ids_and_requires_engine_marker() {
        for id in ["svc-looks-managed", "lemonade-looks-external"] {
            for managed in [false, true] {
                for marker in ["lemonade", "vllm", ""] {
                    let inst = Instance {
                        managed,
                        container_id: id.into(),
                        container_name: marker.into(),
                        ..Instance::default()
                    };
                    assert_eq!(
                        inst.is_external_lemonade(),
                        !managed && marker == "lemonade"
                    );
                }
            }
        }
    }

    #[test]
    fn instance_round_trips_ttft_tpot_through_serde() {
        // The new live-latency fields survive a serialize → deserialize cycle.
        let inst = Instance {
            container_id: "c1".into(),
            ttft_ms: Some(180.5),
            tpot_ms: Some(22.0),
            ..Default::default()
        };
        let json = serde_json::to_string(&inst).expect("serialize");
        let back: Instance = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.ttft_ms, Some(180.5));
        assert_eq!(back.tpot_ms, Some(22.0));
    }

    #[test]
    fn instance_latency_observation_is_omitted_when_unknown_and_round_trips() {
        // Legacy payloads carry no freshness: it stays `None`, never `Fresh`,
        // and is not written back out.
        let json = serde_json::to_string(&Instance::default()).expect("serialize");
        assert!(!json.contains("ttft_observation") && !json.contains("tpot_observation"));
        let inst = Instance {
            ttft_ms: Some(100.0),
            ttft_observation: Some(ObservationMetadata {
                observed_at: Utc::now(),
                freshness: ObservationFreshness::Held,
            }),
            ..Default::default()
        };
        let back: Instance =
            serde_json::from_str(&serde_json::to_string(&inst).expect("serialize")).expect("parse");
        assert_eq!(
            back.ttft_observation.map(|m| m.freshness),
            Some(ObservationFreshness::Held)
        );
        assert!(back.tpot_observation.is_none());
    }

    #[test]
    fn instance_backend_rocm_version_is_omitted_when_unknown_and_round_trips() {
        let json = serde_json::to_string(&Instance::default()).expect("serialize");
        assert!(!json.contains("backend_rocm_version"), "{json}");
        let inst = Instance {
            backend_rocm_version: Some("7.13.0".to_owned()),
            ..Default::default()
        };
        let json = serde_json::to_string(&inst).expect("serialize");
        assert!(
            json.contains(r#""backend_rocm_version":"7.13.0""#),
            "{json}"
        );
        let back: Instance = serde_json::from_str(&json).expect("parse");
        assert_eq!(back.backend_rocm_version.as_deref(), Some("7.13.0"));
        // A snapshot from before the field existed.
        let old: Instance =
            serde_json::from_str(&serde_json::to_string(&Instance::default()).expect("serialize"))
                .expect("parse");
        assert_eq!(old.backend_rocm_version, None);
    }

    #[test]
    fn instance_status_ready_round_trips_as_lowercase_json() {
        // The new `Ready` variant must serialize/deserialize the same way the
        // pre-existing variants do (bare lowercase string, no wrapper object).
        let json = serde_json::to_string(&InstanceStatus::Ready).expect("serialize");
        assert_eq!(json, "\"ready\"");
        let back: InstanceStatus = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, InstanceStatus::Ready);
    }

    #[test]
    fn instance_status_is_serving_covers_ready_and_running_only() {
        assert!(InstanceStatus::Ready.is_serving());
        assert!(InstanceStatus::Running.is_serving());
        assert!(!InstanceStatus::Starting { phase: None }.is_serving());
        assert!(
            !InstanceStatus::Starting {
                phase: Some(StartupPhase::Loading)
            }
            .is_serving()
        );
        assert!(!InstanceStatus::Stopped.is_serving());
        assert!(InstanceStatus::Starting { phase: None }.counts_as_running());
        assert!(InstanceStatus::Ready.counts_as_running());
        assert!(!InstanceStatus::Starting { phase: None }.is_serving());
        assert!(!InstanceStatus::Stopped.counts_as_running());
        assert!(!InstanceStatus::Error.counts_as_running());
        assert!(!InstanceStatus::Error.is_serving());
        assert!(!InstanceStatus::Unknown.is_serving());
    }

    #[test]
    fn instance_status_label_surfaces_startup_phase() {
        assert_eq!(InstanceStatus::Starting { phase: None }.label(), "STARTING");
        assert_eq!(
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Downloading)
            }
            .label(),
            "DOWNLOADING"
        );
        assert_eq!(
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Loading)
            }
            .label(),
            "LOADING"
        );
        assert_eq!(
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Warmup)
            }
            .label(),
            "WARMUP"
        );
        assert_eq!(InstanceStatus::Ready.label(), "READY");
    }

    #[test]
    fn old_recordings_with_a_retired_lemond_version_key_still_load() {
        // Recorded sessions written before the field was removed still carry
        // the key. This guards loading them (unknown keys are ignored); it does
        // not prove the field's removal, which the compiler already enforces.
        let mut value = serde_json::to_value(GpuSystemInfo::default()).expect("serialize");
        value["lemond_version"] = serde_json::json!("10.4.0");
        let info: GpuSystemInfo = serde_json::from_value(value).expect("deserialize old snapshot");
        assert_eq!(info.llama_server_build, None);
    }

    #[test]
    fn instance_status_starting_round_trips_through_serde() {
        // The data-carrying variant serializes as an externally-tagged object
        // and survives a round trip, both with and without a phase.
        for status in [
            InstanceStatus::Starting { phase: None },
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Warmup),
            },
        ] {
            let json = serde_json::to_string(&status).expect("serialize");
            let back: InstanceStatus = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, status);
        }
    }

    #[test]
    fn startup_phase_from_token_round_trips_labels() {
        for phase in [
            StartupPhase::Downloading,
            StartupPhase::Loading,
            StartupPhase::Warmup,
        ] {
            let token = phase.label().to_ascii_lowercase();
            assert_eq!(StartupPhase::from_token(&token), Some(phase));
        }
        assert_eq!(StartupPhase::from_token("nonsense"), None);
    }

    // ── Observation metadata tests (EAI-7960) ────────────────────────────────

    fn fixed_ts() -> chrono::DateTime<chrono::Utc> {
        chrono::DateTime::parse_from_rfc3339("2024-01-15T12:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc)
    }

    #[test]
    fn instance_legacy_gen_tps_deserializes_without_observation() {
        // Legacy JSON with gen_tps but no observation metadata must deserialize
        // with gen_tps_observation == None (unknown freshness, numeric value preserved).
        let legacy = r#"{
            "container_id": "c1", "container_name": "vllm-a", "status": "running",
            "model_name": "deepseek-r1", "gpu_ids": ["0"], "partition_info": null,
            "quantization": null, "tensor_parallel_size": 1, "port": 8000,
            "vram_used_mb": 0, "vram_total_mb": 0, "gen_tps": 42.5,
            "launch_args": [], "env_vars": {}, "log_file": null
        }"#;
        let inst: Instance = serde_json::from_str(legacy).expect("legacy instance must parse");
        assert_eq!(inst.gen_tps, Some(42.5), "numeric value must be preserved");
        assert!(
            inst.gen_tps_observation.is_none(),
            "legacy JSON must not fabricate a freshness claim"
        );
    }

    #[test]
    fn observation_freshness_fresh_round_trips() {
        let ts = fixed_ts();
        let meta = ObservationMetadata {
            observed_at: ts,
            freshness: ObservationFreshness::Fresh,
        };
        let json = serde_json::to_string(&meta).expect("serialize");
        let back: ObservationMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.observed_at, ts, "UTC timestamp must be preserved");
        assert_eq!(back.freshness, ObservationFreshness::Fresh);
    }

    #[test]
    fn observation_freshness_held_round_trips() {
        let ts = fixed_ts();
        let meta = ObservationMetadata {
            observed_at: ts,
            freshness: ObservationFreshness::Held,
        };
        let json = serde_json::to_string(&meta).expect("serialize");
        let back: ObservationMetadata = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.observed_at, ts, "UTC timestamp must be preserved");
        assert_eq!(back.freshness, ObservationFreshness::Held);
    }

    #[test]
    fn freshness_serializes_as_snake_case_strings() {
        let fresh_json = serde_json::to_string(&ObservationFreshness::Fresh).expect("serialize");
        let held_json = serde_json::to_string(&ObservationFreshness::Held).expect("serialize");
        assert_eq!(fresh_json, "\"fresh\"");
        assert_eq!(held_json, "\"held\"");
    }

    #[test]
    fn instance_gen_tps_observation_none_omitted_in_serialization() {
        // skip_serializing_if = "Option::is_none" must suppress the field entirely.
        let inst = Instance {
            gen_tps: Some(10.0),
            gen_tps_observation: None,
            ..Default::default()
        };
        let json = serde_json::to_string(&inst).expect("serialize");
        assert!(
            !json.contains("gen_tps_observation"),
            "None observation must be omitted, not encoded as null; got: {json}"
        );
    }

    #[test]
    fn instance_gen_tps_observation_some_round_trips() {
        let ts = fixed_ts();
        let inst = Instance {
            gen_tps: Some(10.0),
            gen_tps_observation: Some(ObservationMetadata {
                observed_at: ts,
                freshness: ObservationFreshness::Fresh,
            }),
            ..Default::default()
        };
        let json = serde_json::to_string(&inst).expect("serialize");
        assert!(
            json.contains("gen_tps_observation"),
            "metadata must be present when Some"
        );
        assert!(json.contains("\"fresh\""), "freshness must be present");
        let back: Instance = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.gen_tps, Some(10.0));
        let obs = back.gen_tps_observation.expect("must deserialize metadata");
        assert_eq!(obs.observed_at, ts);
        assert_eq!(obs.freshness, ObservationFreshness::Fresh);
    }

    #[test]
    fn instance_held_observation_round_trips() {
        // gen_tps is the sole numeric carrier; Held metadata accompanies the same
        // value without duplicating it into a separate held field.
        let ts = fixed_ts();
        let inst = Instance {
            gen_tps: Some(5.0),
            gen_tps_observation: Some(ObservationMetadata {
                observed_at: ts,
                freshness: ObservationFreshness::Held,
            }),
            ..Default::default()
        };
        let json = serde_json::to_string(&inst).expect("serialize");
        let back: Instance = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(
            back.gen_tps,
            Some(5.0),
            "numeric value preserved through held round-trip"
        );
        let obs = back
            .gen_tps_observation
            .expect("held metadata must survive round-trip");
        assert_eq!(obs.observed_at, ts);
        assert_eq!(obs.freshness, ObservationFreshness::Held);
    }
}
