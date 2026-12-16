// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Managed-service registry → scrape-target seam.
//!
//! The rocm-cli `serve` lifecycle records every managed engine as a
//! `ManagedServiceRecord` JSON file under `AppPaths::services_dir()`. This
//! module reads that registry and converts live records into the collector
//! pipeline's existing [`DiscoveredService`] shape, so a model served via
//! `rocm serve` shows up in the dashboard and gets scraped for `gen_tps` —
//! without going through Docker discovery.
//!
//! The on-disk record is read through [`ServiceRecord`], a minimal mirror of the
//! stable fields of `rocm_core::ManagedServiceRecord` (every field
//! `#[serde(default)]`, unknown fields ignored). This keeps the async daemon
//! decoupled from `rocm-core`'s sync/ureq surface and its churn; the shape is
//! drift-tolerant because rocm-cli serializes the record as a JSON object and we
//! read only the fields the scrape seam needs.
//!
//! **Port authority:** the bound port comes from the registry record
//! (`ServiceRecord.port`), never a hardcoded default. The engine defaults
//! (`EngineKind::default_port`, `docker.rs`, `lemonade.rs`) remain only as a
//! fallback for *unmanaged/external* discovery.
//!
//! **Lifecycle ownership:** only this registry seam marks discovered services
//! as managed. External protocol and container discovery remain read-only;
//! instance ids and engine markers are not evidence of lifecycle ownership.
//!
//! **Host scope:** managed Lemonade telemetry honors `record.host` and port.
//! The vLLM collector still scrapes `opts.vllm_metrics_host` (default
//! `127.0.0.1`) at the record's port, so a non-loopback vLLM service is surfaced
//! but its metrics use the configured collector host. External Lemonade
//! discovery uses its own configured host and port.
//!
//! **A registry that cannot be read in full (trade-off):** a record file that
//! exists but cannot be opened (a root-owned file left by `sudo rocm serve`, a
//! symlink loop) makes [`read_service_records`] fail the pass, because the
//! service that file held cannot be told apart from one that is gone, and the
//! daemon's rule is that a failed read never retires anything. The failure
//! carries what the pass did read ([`RegistryReadError::partial`]), so the daemon
//! still adds and refreshes those services: a new `rocm serve` appears on the
//! next discovery tick even beside a stale unreadable record. What stays frozen,
//! for as long as the file is unreadable (there is no timeout), is retirement:
//! a service that has stopped or whose record was removed keeps its row (with its
//! last live fields) until the registry reads in full, and the header warning
//! names the unreadable path throughout. Retiring on a deadline would reintroduce
//! the wrongly vanishing row this rule exists to prevent, so the freeze is
//! visible rather than bounded.

use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use rocm_dash_collectors::engine_registry::EngineKind;
use rocm_dash_core::metrics::{InstanceStatus, StartupPhase};
use rocm_dash_core::traits::DiscoveredService;
use serde::Deserialize;

/// Minimal read-only view of a rocm-cli `ManagedServiceRecord` on disk.
///
/// Mirrors the stable subset the scrape seam needs; the engine and supervisor
/// pids (with their start times) are kept to match GPU processes by ancestry;
/// unknown fields (manifest paths, recipe json, …) are ignored. Every field
/// defaults so partial/older records still parse.
#[derive(Debug, Clone, Deserialize)]
pub struct ServiceRecord {
    #[serde(default)]
    pub service_id: String,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub model_ref: String,
    #[serde(default)]
    pub canonical_model_id: String,
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub port: u16,
    #[serde(default)]
    pub status: String,
    /// Coarse startup stage (`downloading`/`loading`/`warmup`) the rocm-cli
    /// supervisor parsed from the serve logs while the service was coming up.
    /// Absent on older records and once the service reaches `ready`.
    #[serde(default)]
    pub startup_phase: Option<String>,
    /// GPU indices the service was launched on (`rocm serve --gpu`), empty when
    /// none were recorded. These become the instance's `gpu_ids`, which is what
    /// joins it to GPU power and VRAM.
    #[serde(default)]
    pub gpu_indices: Vec<u32>,
    /// The ROCm version Lemonade pinned for the engine's GPU backend, as the record
    /// holds it once a `rocm` command that loaded the record adopted it from the
    /// engine. Absent on older records, before such a load, and for engines that
    /// report none.
    #[serde(default)]
    pub backend_rocm_version: Option<String>,
    /// The launcher process rocm-cli recorded for the service.
    #[serde(default)]
    pub supervisor_pid: u32,
    /// Kernel start time of the supervisor, which tells it from a recycled PID.
    #[serde(default)]
    pub supervisor_start_ticks: Option<u64>,
    /// The engine server process, once the supervisor has seen it.
    #[serde(default)]
    pub engine_pid: Option<u32>,
    /// Kernel start time of the engine server process.
    #[serde(default)]
    pub engine_start_ticks: Option<u64>,
    #[serde(default)]
    pub created_at_unix_ms: u128,
}

impl ServiceRecord {
    /// The recorded processes whose descendants are this service's GPU
    /// processes: the engine server and its launcher. Either can be absent on
    /// an old or half-written record, and a PID that is zero (not recorded) or
    /// 1 (init, an ancestor of everything) is never a root, since it would claim
    /// processes that belong to no service.
    pub fn ancestry_roots(&self) -> Vec<rocm_dash_collectors::ancestry::Root> {
        let root = |pid: u32, start_ticks| rocm_dash_collectors::ancestry::Root {
            pid,
            start_ticks,
            owner: self.service_id.clone(),
        };
        let usable = |pid: u32| pid >= rocm_dash_collectors::ancestry::MIN_ROOT_PID;
        let mut roots = Vec::new();
        if let Some(pid) = self.engine_pid.filter(|p| usable(*p)) {
            roots.push(root(pid, self.engine_start_ticks));
        }
        if usable(self.supervisor_pid) {
            roots.push(root(self.supervisor_pid, self.supervisor_start_ticks));
        }
        roots
    }
}

/// Service statuses worth scraping.
///
/// Matches the live set the rocm-cli supervisor overlays onto a record
/// (`ready`/`running`/`starting`/`recovering` — see e.g. `apps/rocm/src/main.rs`'s
/// own "is this service live" checks); a `failed`/`stopped` record is skipped
/// so we never poll a dead port.
pub fn is_scrapeable_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "ready" | "running" | "starting" | "recovering"
    )
}

/// Map a rocm-cli managed-service record's `status` string (plus any parsed
/// `startup_phase`) onto the dashboard's `InstanceStatus`. Only called after
/// `is_scrapeable_status` has already filtered out `failed`/`stopped`/unrecognized
/// strings, so the `_` fallback arm is unreachable in practice but kept total
/// for safety.
///
/// **`running` + `startup_phase` overlap:** the rocm-cli supervisor
/// (`apps/rocmd/src/supervise.rs::supervise_service`) flips the on-disk record to
/// `running` immediately after spawning the engine child — *before* it starts
/// polling and parsing `startup_phase` from the serve log — and only clears
/// `startup_phase` once the service reaches `ready`. So a record can be
/// `running` with a `startup_phase` still set while the model is downloading
/// or loading; a *recognized* phase there must surface as `Starting{phase}`,
/// not `Running`, or the coarse phase never renders during a real cold start.
///
/// A `running` record with **no** phase (the steady-state case) — or with a
/// phase token we don't recognize (a forward/foreign value from a newer
/// producer) — is a genuinely serving instance and stays plain `Running`. An
/// unrecognized token must **not** downgrade it to a non-serving `Starting`;
/// only the pinned tokens (`downloading`/`loading`/`warmup`) do.
fn instance_status_for_record(status: &str, startup_phase: Option<&str>) -> InstanceStatus {
    let phase = startup_phase.and_then(StartupPhase::from_token);
    match status.trim().to_ascii_lowercase().as_str() {
        "ready" => InstanceStatus::Ready,
        "running" => phase.map_or(InstanceStatus::Running, |phase| InstanceStatus::Starting {
            phase: Some(phase),
        }),
        "starting" | "recovering" => InstanceStatus::Starting { phase },
        _ => InstanceStatus::Unknown,
    }
}

/// What one read of the registry directory found.
#[derive(Debug, Default)]
pub struct RegistryRead {
    /// Every well-formed record, newest first.
    pub records: Vec<ServiceRecord>,
    /// `*.json` files that were read but are not a JSON object this module can
    /// parse, sorted by path. They are left out of `records`, and nothing else is
    /// hidden by them: one corrupt record does not stop the others loading.
    pub malformed: Vec<PathBuf>,
}

/// The registry could not be read in full, so what it holds is unknown.
///
/// This is not the same as an empty registry: a caller that retires services
/// which are missing from a read must not do so on this. It may still use what was read
/// around the failure ([`RegistryReadError::partial`]) to add or refresh services,
/// because a record that was read is evidence that its service exists, whereas a
/// record that was not read is no evidence of anything.
#[derive(Debug)]
pub struct RegistryReadError {
    /// The directory that could not be listed, or the first record file that
    /// could not be read.
    pub path: PathBuf,
    pub source: std::io::Error,
    /// What the pass did read: every well-formed record it could open, and the
    /// malformed ones. Empty when the directory itself could not be listed.
    pub partial: RegistryRead,
}

impl std::fmt::Display for RegistryReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot read {}: {}", self.path.display(), self.source)
    }
}

impl std::error::Error for RegistryReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Read every managed-service record under `services_dir`, telling a registry
/// that is confirmed empty apart from one that could not be read.
///
/// * A directory that does not exist is confirmed empty: it is created the first
///   time something is served, so its absence means there are no services. A
///   directory that exists but cannot be listed (or a regular file where it
///   should be) is a read failure with nothing partial to offer.
/// * A record file that vanishes between the listing and the read was removed
///   on purpose and is skipped. Any other failure to read a record (a permission
///   or I/O error) is a read failure for the pass: the record's service cannot be
///   told apart from one that is gone, and nothing is known about which service
///   the unreadable file belonged to. The scan still reads the remaining records,
///   so [`RegistryReadError::partial`] holds every record that could be read.
/// * A record that reads but does not parse is malformed. It is reported in
///   [`RegistryRead::malformed`] and the other records still load, because the
///   rocm-cli writer replaces a record atomically, so a corrupt file is corrupt
///   for good rather than half-written.
///
/// Side-effect-free, and the canonical rocm-cli `load_managed_services` semantics
/// minus the engine-state status overlay, which the supervisor owns.
pub fn read_service_records(services_dir: &Path) -> Result<RegistryRead, RegistryReadError> {
    read_service_records_with(services_dir, |path| fs::read(path))
}

/// [`read_service_records`] with the record reader injected, so a test can make
/// one record unreadable on every platform (a mode-000 file works only on Unix,
/// and not as root).
fn read_service_records_with(
    services_dir: &Path,
    read_record: impl Fn(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<RegistryRead, RegistryReadError> {
    let entries = match fs::read_dir(services_dir) {
        Ok(entries) => entries,
        Err(source) => {
            let absent = matches!(
                fs::metadata(services_dir),
                Err(ref e) if e.kind() == ErrorKind::NotFound
            );
            return if absent {
                Ok(RegistryRead::default())
            } else {
                Err(RegistryReadError {
                    path: services_dir.to_path_buf(),
                    source,
                    partial: RegistryRead::default(),
                })
            };
        }
    };
    let mut read = RegistryRead::default();
    // The first failure; later ones add nothing a caller can act on.
    let mut failure: Option<(PathBuf, std::io::Error)> = None;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(source) => {
                // The rest of the listing is unknown, so stop reading it.
                failure.get_or_insert_with(|| (services_dir.to_path_buf(), source));
                break;
            }
        };
        let path = entry.path();
        if path.extension().and_then(|v| v.to_str()) != Some("json") || path.is_dir() {
            continue;
        }
        let bytes = match read_record(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(source) => {
                failure.get_or_insert((path, source));
                continue;
            }
        };
        match serde_json::from_slice::<ServiceRecord>(&bytes) {
            Ok(record) => read.records.push(record),
            Err(_) => read.malformed.push(path),
        }
    }
    read.records
        .sort_by_key(|record| std::cmp::Reverse(record.created_at_unix_ms));
    read.malformed.sort();
    match failure {
        None => Ok(read),
        Some((path, source)) => Err(RegistryReadError {
            path,
            source,
            partial: read,
        }),
    }
}

/// Load every managed-service record under `services_dir`, newest first.
///
/// Best-effort, for the one-shot readers (the dashboard's launcher and exit
/// prompt) that have nothing to retire: a directory that cannot be listed yields
/// an empty list, and a record that cannot be read or parsed is skipped on its
/// own, so one bad file never hides the services beside it. The daemon's
/// discovery loop must not use this, because it cannot tell an unreadable
/// registry from an empty one; it calls [`read_service_records`] and keeps the
/// services it could not confirm gone.
pub fn load_service_records(services_dir: &Path) -> Vec<ServiceRecord> {
    load_service_records_with(services_dir, |path| fs::read(path))
}

/// [`load_service_records`] with the record reader injected (see
/// [`read_service_records_with`]).
fn load_service_records_with(
    services_dir: &Path,
    read_record: impl Fn(&Path) -> std::io::Result<Vec<u8>>,
) -> Vec<ServiceRecord> {
    read_service_records_with(services_dir, read_record)
        .unwrap_or_else(|failed| failed.partial)
        .records
}

/// Convert a managed-service record into a [`DiscoveredService`] for the
/// collector pipeline, or `None` when the record is not in a scrapeable state.
///
/// The port is taken verbatim from the registry (`record.port`) — the registry
/// is the authority, never a hardcoded default. `gpu_ids` come from the
/// record's `gpu_indices`; when none were recorded they stay empty and VRAM and
/// tokens/W attribution degrade gracefully (device-summed / `None`).
pub fn discovered_from_record(record: &ServiceRecord) -> Option<DiscoveredService> {
    if !is_scrapeable_status(&record.status) {
        return None;
    }
    // A `#[serde(default)]` u16 missing from the JSON deserializes to 0; an
    // unbound/malformed port is not a real scrape target (would poll :0 forever).
    if record.port == 0 {
        return None;
    }
    let model_name = if record.model_ref.is_empty() {
        record.canonical_model_id.clone()
    } else {
        record.model_ref.clone()
    };
    Some(DiscoveredService {
        managed: true,
        container_id: record.service_id.clone(),
        container_name: record.service_id.clone(),
        model_name,
        port: Some(record.port),
        status: instance_status_for_record(&record.status, record.startup_phase.as_deref()),
        gpu_ids: record.gpu_indices.iter().map(u32::to_string).collect(),
        backend_rocm_version: record.backend_rocm_version.clone(),
        ..Default::default()
    })
}

/// The engine kind for a record's `engine` label, if recognized. Lets the
/// scrape pipeline pick the right per-engine parser (vLLM Prometheus vs
/// Lemonade JSON) for a managed service.
pub fn engine_kind_for(record: &ServiceRecord) -> Option<EngineKind> {
    EngineKind::from_label(&record.engine)
}

/// The result of turning a batch of registry records into dashboard instances.
///
/// Contains the live instances to upsert, their ids (`seen`), and the subset whose engine
/// is NOT vLLM (`non_vllm`, excluded from the vLLM Prometheus scrape so they are
/// not mis-parsed). Pure — the runner applies it (upsert/broadcast/Gone-diff).
#[derive(Debug, Default)]
pub struct ManagedDiscovery {
    pub svcs: Vec<DiscoveredService>,
    pub seen: HashSet<String>,
    pub non_vllm: HashSet<String>,
    /// Read-only Lemonade telemetry targets at registry-owned endpoints.
    pub lemonade: Vec<ManagedLemonadeTarget>,
    /// How many records were skipped because they are no longer running
    /// (`failed`/`stopped`/unrecognized status). These are dropped from the
    /// scrape set on purpose - polling a dead port is pointless - but they are
    /// still on disk, and a dashboard that only ever showed the live set gave
    /// no sign they existed. Counted so the services overlay can say so.
    ///
    /// A live record with no bound port is NOT counted: it is skipped for a
    /// different reason and is not a past attempt.
    pub past_attempts: usize,
    /// Ancestry roots of every live service surfaced, so a GPU process can be
    /// attributed to the managed service it belongs to.
    pub roots: Vec<rocm_dash_collectors::ancestry::Root>,
    /// Ids of records that were read in this pass and found no longer running.
    /// A partial read keeps what it did not see; it must still drop the roots
    /// of a service it saw stop, or a dead service's PID would stay matchable.
    pub retired: HashSet<String>,
}

/// A managed Lemonade endpoint, including both display and canonical names so
/// a CLI alias does not prevent safe last-request attribution.
#[derive(Debug, Clone)]
pub struct ManagedLemonadeTarget {
    pub service_id: String,
    pub host: String,
    pub port: u16,
    pub model_ref: String,
    pub canonical_model_id: String,
}

/// The loopback families a bind host is reachable through. `::` is a
/// dual-stack wildcard (both loopbacks); `::1` is IPv6-only; `localhost`,
/// empty, `127.0.0.1` and `0.0.0.0` are IPv4-only. No DNS is resolved.
enum HostReach {
    Loopback { v4: bool, v6: bool },
    Other(String),
}

fn normalized_host(host: &str) -> String {
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase()
}

fn host_reach(host: &str) -> HostReach {
    let host = normalized_host(host);
    match host.as_str() {
        "" | "localhost" | "127.0.0.1" | "0.0.0.0" => HostReach::Loopback {
            v4: true,
            v6: false,
        },
        "::" => HostReach::Loopback { v4: true, v6: true },
        "::1" => HostReach::Loopback {
            v4: false,
            v6: true,
        },
        _ => HostReach::Other(host),
    }
}

/// Whether two co-located HTTP bindings address the same service. Wildcard
/// binds are reachable through loopback (`::` through both families); unrelated
/// remote hosts are not aliases.
pub fn endpoints_match(left_host: &str, left_port: u16, right_host: &str, right_port: u16) -> bool {
    if left_port != right_port {
        return false;
    }
    match (host_reach(left_host), host_reach(right_host)) {
        (HostReach::Loopback { v4: l4, v6: l6 }, HostReach::Loopback { v4: r4, v6: r6 }) => {
            (l4 && r4) || (l6 && r6)
        }
        (HostReach::Other(left), HostReach::Other(right)) => left == right,
        _ => false,
    }
}

/// The host a collector should dial for a registry bind host: wildcards are not
/// valid destinations on every platform, so `::` is reached through `::1`.
pub fn scrape_host(host: &str) -> String {
    match normalized_host(host).as_str() {
        "" | "localhost" | "0.0.0.0" => "127.0.0.1".to_string(),
        "::" | "::1" => "::1".to_string(),
        host => host.to_string(),
    }
}

/// Whether a collector cached for `cached_host` may serve `target_host`.
///
/// `endpoints_match` is deliberately non-transitive (`::` covers `127.0.0.1`), so
/// a match alone is not enough: the cached collector dials a fixed address, and
/// reusing it for a target in another address family probes the wrong listener.
pub fn cached_collector_reusable(cached_host: &str, target_host: &str) -> bool {
    scrape_host(cached_host) == scrape_host(target_host)
}

/// Convert the loaded registry records into a [`ManagedDiscovery`] — the pure core of the daemon's managed-service discovery tick.
///
/// Non-scrapeable records (bad status / port 0) are dropped; vLLM-engine services flow to the
/// Prometheus scrape, others are flagged in `non_vllm`.
///
/// Managed Lemonade endpoints are routed to the existing Lemonade collector.
/// Servers without that protocol (including direct llama-server) keep their
/// registry row, with throughput unavailable rather than fabricated.
pub fn discover_managed_services(records: &[ServiceRecord]) -> ManagedDiscovery {
    let mut out = ManagedDiscovery::default();
    for record in records {
        let Some(svc) = discovered_from_record(record) else {
            // Two things land here: a record that is no longer running, and a
            // live record with no bound port. Only the first is a past attempt.
            if !is_scrapeable_status(&record.status) {
                out.past_attempts += 1;
                out.retired.insert(record.service_id.clone());
            }
            continue;
        };
        if engine_kind_for(record) == Some(EngineKind::Lemonade) {
            // Keep a `::` bind as `::`: it is dual-stack, which only
            // `endpoints_match` can see. The runner dials it via `scrape_host`.
            let host = match record.host.trim() {
                "" | "localhost" | "0.0.0.0" => "127.0.0.1".to_string(),
                "[::]" => "::".to_string(),
                "[::1]" => "::1".to_string(),
                host => host.to_string(),
            };
            out.lemonade.push(ManagedLemonadeTarget {
                service_id: svc.container_id.clone(),
                host,
                port: record.port,
                model_ref: record.model_ref.clone(),
                canonical_model_id: record.canonical_model_id.clone(),
            });
        }
        out.seen.insert(svc.container_id.clone());
        out.roots.extend(record.ancestry_roots());
        if engine_kind_for(record) != Some(EngineKind::Vllm) {
            out.non_vllm.insert(svc.container_id.clone());
        }
        out.svcs.push(svc);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, TimeZone, Utc};
    use rocm_core::test_scratch::TestRoot;
    use rocm_dash_core::observation::GenerationObservationTracker;
    use std::path::PathBuf;
    use std::time::Duration;

    #[test]
    fn endpoint_matching_does_not_conflate_distinct_ports_hosts_or_ip_families() {
        let same = [
            ("localhost", "127.0.0.1"),
            ("0.0.0.0", "127.0.0.1"),
            ("", "127.0.0.1"),
            ("[::]", "::1"),
            ("::", "::1"),
            ("::", "127.0.0.1"),
            ("[::]", "localhost"),
            ("::", "0.0.0.0"),
            ("::", "::"),
            ("::1", "[::1]"),
            ("Remote.Example", "remote.example"),
        ];
        for (l, r) in same {
            assert!(endpoints_match(l, 13305, r, 13305), "{l} ~ {r}");
            assert!(endpoints_match(r, 13305, l, 13305), "{r} ~ {l}");
        }
        let distinct = [
            ("::1", "127.0.0.1"),
            ("::1", "localhost"),
            ("::1", "0.0.0.0"),
            ("::1", ""),
            ("::", "remote.example"),
            ("127.0.0.1", "remote.example"),
            ("remote.example", "other.example"),
        ];
        for (l, r) in distinct {
            assert!(!endpoints_match(l, 13305, r, 13305), "{l} !~ {r}");
            assert!(!endpoints_match(r, 13305, l, 13305), "{r} !~ {l}");
        }
        assert!(!endpoints_match("::", 13306, "::", 13305));
        assert!(!endpoints_match("127.0.0.1", 13306, "127.0.0.1", 13305));
    }

    #[test]
    fn cached_collector_is_reused_only_when_it_dials_the_same_host() {
        // Same dialed address: reuse across spelling differences.
        for (cached, target) in [
            ("127.0.0.1", "localhost"),
            ("0.0.0.0", "127.0.0.1"),
            ("::", "[::]"),
            ("::1", "::"),
            ("remote.example", "remote.example"),
        ] {
            assert!(
                cached_collector_reusable(cached, target),
                "{cached} -> {target}"
            );
        }
        // `endpoints_match` accepts these, but the cached collector would dial
        // the other address family.
        for (cached, target) in [("::", "127.0.0.1"), ("127.0.0.1", "::"), ("::", "0.0.0.0")] {
            assert!(endpoints_match(cached, 13305, target, 13305));
            assert!(
                !cached_collector_reusable(cached, target),
                "{cached} -> {target}"
            );
        }
    }

    #[test]
    fn dual_stack_bind_keeps_its_host_and_is_dialed_through_ipv6_loopback() {
        let record: ServiceRecord = serde_json::from_str(
            r#"{"service_id":"s","engine":"lemonade","model_ref":"m","host":"::","port":13305,"status":"ready"}"#,
        )
        .unwrap();
        let disc = discover_managed_services(&[record]);
        assert_eq!(disc.lemonade[0].host, "::");
        assert_eq!(scrape_host("::"), "::1");
        assert_eq!(scrape_host("[::]"), "::1");
        assert_eq!(scrape_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(scrape_host("10.0.0.5"), "10.0.0.5");
    }

    fn at(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn test_dir(name: &str) -> TestRoot {
        TestRoot::new(&format!("daemon-registry-{name}"))
    }

    #[test]
    fn test_dir_gives_each_call_its_own_directory_even_for_one_label() {
        let first = test_dir("same-label");
        let second = test_dir("same-label");
        assert_ne!(
            first.path(),
            second.path(),
            "two calls with one label must not share a root"
        );
    }

    /// A `ManagedServiceRecord`-shaped JSON object (extra rocm-cli fields the
    /// seam ignores are included to prove unknown-field tolerance).
    fn record_json(
        service_id: &str,
        engine: &str,
        port: u16,
        status: &str,
        created: u128,
    ) -> String {
        format!(
            r#"{{
              "service_id": "{service_id}",
              "engine": "{engine}",
              "model_ref": "meta-llama/Llama-3.1-8B",
              "canonical_model_id": "llama-3.1-8b",
              "host": "127.0.0.1",
              "port": {port},
              "endpoint_url": "http://127.0.0.1:{port}/v1",
              "mode": "managed",
              "status": "{status}",
              "supervisor_pid": 4242,
              "manifest_path": "/tmp/{service_id}.json",
              "log_path": "/tmp/{service_id}.log",
              "engine_state_path": "/tmp/{service_id}-state.json",
              "created_at_unix_ms": {created}
            }}"#
        )
    }

    #[test]
    fn load_missing_services_dir_is_empty() {
        let root = test_dir("absent");
        let dir = root.join("nope");
        assert!(load_service_records(&dir).is_empty());
    }

    #[test]
    fn load_reads_json_records_newest_first() {
        let dir = test_dir("load-sort");
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();
        fs::write(
            dir.join("b.json"),
            record_json("svc-b", "vllm", 8001, "running", 200),
        )
        .unwrap();
        // A non-json file and a malformed json are skipped, not fatal.
        fs::write(dir.join("notes.txt"), "ignore me").unwrap();
        fs::write(dir.join("bad.json"), "{ not valid").unwrap();

        let records = load_service_records(&dir);
        assert_eq!(records.len(), 2);
        // Newest (created=200) first.
        assert_eq!(records[0].service_id, "svc-b");
        assert_eq!(records[1].service_id, "svc-a");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_missing_dir_is_confirmed_empty() {
        let root = test_dir("read-absent");
        let dir = root.join("nope");
        let read = read_service_records(&dir).expect("an absent registry is confirmed empty");
        assert!(read.records.is_empty());
        assert!(read.malformed.is_empty());
    }

    #[test]
    fn read_empty_dir_is_confirmed_empty() {
        let dir = test_dir("read-empty");
        let read = read_service_records(&dir).expect("an empty registry is confirmed empty");
        assert!(read.records.is_empty());
        assert!(read.malformed.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_regular_file_where_the_dir_should_be_is_a_read_failure() {
        let dir = test_dir("read-file-not-dir");
        let not_a_dir = dir.join("services");
        fs::write(&not_a_dir, "not a directory").unwrap();

        let err = read_service_records(&not_a_dir)
            .expect_err("a file where the registry should be must not read as empty");
        assert_eq!(err.path, not_a_dir);
        assert!(err.to_string().contains("cannot read"), "{err}");
        assert!(
            err.partial.records.is_empty() && err.partial.malformed.is_empty(),
            "a directory that cannot be listed has nothing partial to offer"
        );
        // The best-effort wrapper keeps its old answer for the one-shot readers.
        assert!(load_service_records(&not_a_dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_keeps_well_formed_records_beside_a_malformed_one() {
        let dir = test_dir("read-malformed");
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();
        fs::write(
            dir.join("b.json"),
            record_json("svc-b", "vllm", 8001, "running", 200),
        )
        .unwrap();
        fs::write(dir.join("bad.json"), "{ not valid").unwrap();
        fs::write(dir.join("also-bad.json"), "42").unwrap();
        fs::write(dir.join("notes.txt"), "ignore me").unwrap();

        let read = read_service_records(&dir).expect("a malformed record is not a read failure");
        let ids: Vec<&str> = read.records.iter().map(|r| r.service_id.as_str()).collect();
        assert_eq!(ids, ["svc-b", "svc-a"]);
        assert_eq!(
            read.malformed,
            [dir.join("also-bad.json"), dir.join("bad.json")]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_skips_a_directory_named_like_a_record() {
        let dir = test_dir("read-dir-named-json");
        fs::create_dir(dir.join("looks-like-a-record.json")).unwrap();
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();

        let read = read_service_records(&dir).expect("a stray directory is not a read failure");
        assert_eq!(read.records.len(), 1);
        assert!(read.malformed.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Unix only (no mode bits on Windows), and skipped when the process can
    /// read a mode-000 file anyway (running as root).
    #[cfg(unix)]
    #[test]
    fn read_unreadable_record_file_is_a_read_failure() {
        use std::os::unix::fs::PermissionsExt;
        let dir = test_dir("read-unreadable-record");
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();
        let locked = dir.join("locked.json");
        fs::write(
            &locked,
            record_json("svc-locked", "vllm", 8001, "running", 200),
        )
        .unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(&locked).is_ok() {
            eprintln!("skipped: this process can read a mode-000 file (running as root)");
            let _ = fs::remove_dir_all(&dir);
            return;
        }

        let result = read_service_records(&dir);
        let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o644));
        let err = result.expect_err("an unreadable record must not read as a missing one");
        assert_eq!(err.path, locked);
        assert_eq!(err.partial.records.len(), 1, "the readable record is kept");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The one-shot readers (launcher, exit prompt, services overlay) stay
    /// best-effort per record: one unreadable record file hides only itself,
    /// while the strict reader the daemon's loop uses fails on the same
    /// registry. Unix only for the real mode-000 file, and skipped as root; the
    /// portable twin below injects the failing read.
    #[cfg(unix)]
    #[test]
    fn load_skips_one_unreadable_record_and_keeps_the_readable_ones() {
        use std::os::unix::fs::PermissionsExt;
        let dir = test_dir("load-unreadable-record");
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();
        fs::write(
            dir.join("b.json"),
            record_json("svc-b", "vllm", 8001, "running", 300),
        )
        .unwrap();
        let locked = dir.join("locked.json");
        fs::write(
            &locked,
            record_json("svc-locked", "vllm", 8002, "running", 200),
        )
        .unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read(&locked).is_ok() {
            eprintln!("skipped: this process can read a mode-000 file (running as root)");
            let _ = fs::remove_dir_all(&dir);
            return;
        }

        let loaded = load_service_records(&dir);
        let strict = read_service_records(&dir);
        let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o644));
        let ids: Vec<&str> = loaded.iter().map(|r| r.service_id.as_str()).collect();
        assert_eq!(ids, ["svc-b", "svc-a"]);
        assert_eq!(
            strict.expect_err("the strict reader must still fail").path,
            locked
        );
        let _ = fs::remove_dir_all(&dir);
    }

    /// A registry with three records, one of which the injected reader refuses
    /// with a permission error. Runs on every platform, unlike the mode-000 test.
    fn registry_with_one_record_refused() -> (TestRoot, impl Fn(&Path) -> std::io::Result<Vec<u8>>)
    {
        let dir = test_dir("scan-refused-record");
        for (name, id, created) in [
            ("a", "svc-a", 100),
            ("locked", "svc-locked", 200),
            ("b", "svc-b", 300),
        ] {
            fs::write(
                dir.join(format!("{name}.json")),
                record_json(id, "vllm", 8000, "running", created),
            )
            .unwrap();
        }
        let refused = dir.join("locked.json");
        let read_record = move |path: &Path| {
            if path == refused {
                Err(std::io::Error::from(ErrorKind::PermissionDenied))
            } else {
                fs::read(path)
            }
        };
        (dir, read_record)
    }

    #[test]
    fn load_keeps_the_readable_records_beside_one_that_cannot_be_read() {
        let (dir, read_record) = registry_with_one_record_refused();
        let loaded = load_service_records_with(&dir, read_record);
        let ids: Vec<&str> = loaded.iter().map(|r| r.service_id.as_str()).collect();
        assert_eq!(ids, ["svc-b", "svc-a"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_fails_the_pass_on_a_record_that_cannot_be_read() {
        let (dir, read_record) = registry_with_one_record_refused();
        let err = read_service_records_with(&dir, read_record)
            .expect_err("the strict reader must not read an unreadable record as a missing one");
        assert_eq!(err.path, dir.join("locked.json"));
        assert_eq!(err.source.kind(), ErrorKind::PermissionDenied);
        // The failure does not stop the scan: both readable records are in the
        // partial read, newest first, whichever side of the locked one they sort.
        let ids: Vec<&str> = err
            .partial
            .records
            .iter()
            .map(|r| r.service_id.as_str())
            .collect();
        assert_eq!(ids, ["svc-b", "svc-a"]);
        assert!(err.partial.malformed.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The compatibility loader and the strict reader share one scan, and a
    /// registry with one corrupt record and two readable ones gives both the two
    /// readable records (a corrupt record is malformed in both, never a failure).
    #[test]
    fn load_and_read_agree_on_a_registry_with_one_corrupt_record() {
        let dir = test_dir("load-read-corrupt");
        fs::write(
            dir.join("a.json"),
            record_json("svc-a", "vllm", 8000, "running", 100),
        )
        .unwrap();
        fs::write(dir.join("corrupt.json"), "{ not valid").unwrap();
        fs::write(
            dir.join("b.json"),
            record_json("svc-b", "vllm", 8001, "running", 200),
        )
        .unwrap();

        let loaded: Vec<String> = load_service_records(&dir)
            .into_iter()
            .map(|r| r.service_id)
            .collect();
        let read = read_service_records(&dir).expect("a corrupt record is not a read failure");
        let strict: Vec<String> = read.records.into_iter().map(|r| r.service_id).collect();
        assert_eq!(loaded, ["svc-b", "svc-a"]);
        assert_eq!(strict, loaded);
        assert_eq!(read.malformed, [dir.join("corrupt.json")]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovered_uses_registry_port_as_authority() {
        let dir = test_dir("port-authority");
        // A non-default port (8123, not the vLLM hardcoded 8000) must survive.
        fs::write(
            dir.join("svc.json"),
            record_json("svc-hot", "vllm", 8123, "running", 1),
        )
        .unwrap();
        let records = load_service_records(&dir);
        let svc = discovered_from_record(&records[0]).expect("live record converts");
        assert!(svc.managed, "registry discovery proves lifecycle ownership");
        assert_eq!(svc.port, Some(8123));
        assert_eq!(svc.container_id, "svc-hot");
        assert_eq!(svc.model_name, "meta-llama/Llama-3.1-8B");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovered_skips_non_scrapeable_status() {
        for dead in ["stopped", "failed", "exited", ""] {
            let rec: ServiceRecord =
                serde_json::from_str(&record_json("svc", "vllm", 8000, dead, 1)).unwrap();
            assert!(
                discovered_from_record(&rec).is_none(),
                "status {dead:?} must not be scraped"
            );
        }
        for live in ["running", "ready", "starting", "RUNNING"] {
            let rec: ServiceRecord =
                serde_json::from_str(&record_json("svc", "vllm", 8000, live, 1)).unwrap();
            assert!(
                discovered_from_record(&rec).is_some(),
                "status {live:?} must be scraped"
            );
        }
    }

    #[test]
    fn discovered_from_record_maps_status_string_to_instance_status() {
        // The registry seam must surface the record's real lifecycle state,
        // not silently downgrade everything to `Running`/`Unknown`.
        let cases = [
            ("ready", InstanceStatus::Ready),
            ("running", InstanceStatus::Running),
            ("RUNNING", InstanceStatus::Running),
            ("starting", InstanceStatus::Starting { phase: None }),
            ("recovering", InstanceStatus::Starting { phase: None }),
        ];
        for (status, expected) in cases {
            let rec: ServiceRecord =
                serde_json::from_str(&record_json("svc", "vllm", 8000, status, 1)).unwrap();
            let svc = discovered_from_record(&rec)
                .unwrap_or_else(|| panic!("status {status:?} must be scrapeable"));
            assert_eq!(svc.status, expected, "status {status:?}");
        }
    }

    #[test]
    fn ancestry_roots_come_from_the_recorded_engine_and_supervisor() {
        let with = record_json("svc", "vllm", 8000, "ready", 1).replace(
            r#""supervisor_pid": 4242,"#,
            r#""supervisor_pid": 4242, "supervisor_start_ticks": 11, "engine_pid": 4300, "engine_start_ticks": 22,"#,
        );
        let rec: ServiceRecord = serde_json::from_str(&with).unwrap();
        let roots = rec.ancestry_roots();
        let got: Vec<_> = roots.iter().map(|r| (r.pid, r.start_ticks)).collect();
        assert_eq!(got, vec![(4300, Some(22)), (4242, Some(11))]);
        assert!(roots.iter().all(|r| r.owner == "svc"));
        // An old record: no engine yet, no start times. The supervisor alone.
        let old: ServiceRecord =
            serde_json::from_str(&record_json("svc", "vllm", 8000, "ready", 1)).unwrap();
        let got: Vec<_> = old
            .ancestry_roots()
            .iter()
            .map(|r| (r.pid, r.start_ticks))
            .collect();
        assert_eq!(got, vec![(4242, None)]);
        // Zero is "not recorded" and 1 is init: neither is ever a root, or it
        // would own every process on the host.
        for bad in [0, 1] {
            let json = format!(
                r#"{{"service_id":"z","engine":"vllm","port":1,"status":"ready","supervisor_pid":{bad},"engine_pid":{bad}}}"#
            );
            let rec: ServiceRecord = serde_json::from_str(&json).unwrap();
            assert!(
                rec.ancestry_roots().is_empty(),
                "pid {bad} must not be a root"
            );
        }
    }

    #[test]
    fn recorded_pids_survive_the_producer_to_daemon_serde_handoff() {
        // Same contract as the startup-phase test above, for the pid fields the
        // ancestry join reads: serialize the producer's real type and read it
        // back as ours, so a rename or retype on either side fails here.
        use rocm_core::{AppPaths, ManagedServiceRecord};

        let root = PathBuf::from("/tmp/rocm-xcrate-pids");
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let mut produced = ManagedServiceRecord::new(
            &paths,
            "svc-pids",
            "vllm",
            "M/pids",
            "M/pids",
            "127.0.0.1",
            8000,
            "serve",
            4242,
            None,
            None,
            None,
        );
        produced.status = "ready".to_owned();
        produced.supervisor_start_ticks = Some(111);
        produced.engine_pid = Some(4300);
        produced.engine_start_ticks = Some(222);

        let json = serde_json::to_string(&produced).expect("producer record serializes");
        let consumed: ServiceRecord =
            serde_json::from_str(&json).expect("daemon record deserializes the producer's JSON");
        let got: Vec<_> = consumed
            .ancestry_roots()
            .iter()
            .map(|r| (r.pid, r.start_ticks, r.owner.clone()))
            .collect();
        assert_eq!(
            got,
            vec![
                (4300, Some(222), "svc-pids".to_string()),
                (4242, Some(111), "svc-pids".to_string()),
            ],
            "engine and supervisor pids and start times must cross the serde handoff by name"
        );
    }

    #[test]
    fn discover_managed_services_collects_roots_only_for_live_services() {
        let live = record_json("live", "vllm", 8000, "ready", 1);
        let dead = record_json("dead", "vllm", 8001, "stopped", 1).replace("4242", "5252");
        let recs: Vec<ServiceRecord> = [live, dead]
            .iter()
            .map(|j| serde_json::from_str(j).unwrap())
            .collect();
        let disc = discover_managed_services(&recs);
        let owners: Vec<_> = disc.roots.iter().map(|r| r.owner.as_str()).collect();
        assert_eq!(owners, vec!["live"], "a stopped service owns nothing");
        assert!(disc.retired.contains("dead") && !disc.retired.contains("live"));
    }

    #[test]
    fn discovered_from_record_carries_the_backend_rocm_version() {
        let with = record_json("svc", "lemonade", 11434, "ready", 1).replace(
            r#""mode": "managed","#,
            r#""mode": "managed", "backend_rocm_version": "7.13.0","#,
        );
        let rec: ServiceRecord = serde_json::from_str(&with).unwrap();
        assert_eq!(
            discovered_from_record(&rec)
                .unwrap()
                .backend_rocm_version
                .as_deref(),
            Some("7.13.0")
        );

        // A record written before the field existed names no version.
        let rec: ServiceRecord =
            serde_json::from_str(&record_json("svc", "lemonade", 11434, "ready", 1)).unwrap();
        assert_eq!(
            discovered_from_record(&rec).unwrap().backend_rocm_version,
            None
        );
    }

    #[test]
    fn discovered_from_record_carries_gpu_indices_as_gpu_ids() {
        // The recorded launch GPUs are what join an instance to GPU power and
        // VRAM; without them a `rocm serve` model can never show tok/W.
        let with = record_json("svc", "vllm", 8000, "ready", 1).replace(
            r#""mode": "managed","#,
            r#""mode": "managed", "gpu_indices": [0, 2],"#,
        );
        let rec: ServiceRecord = serde_json::from_str(&with).unwrap();
        let svc = discovered_from_record(&rec).unwrap();
        assert_eq!(svc.gpu_ids, vec!["0".to_string(), "2".to_string()]);

        // Older records and `--gpu auto` selecting nothing: empty, not a guess.
        let rec: ServiceRecord =
            serde_json::from_str(&record_json("svc", "vllm", 8000, "ready", 1)).unwrap();
        assert!(discovered_from_record(&rec).unwrap().gpu_ids.is_empty());
    }

    #[test]
    fn discovered_from_record_surfaces_startup_phase_while_starting() {
        // A `starting`/`recovering` record with a parsed phase must carry that
        // phase into the instance status so the dashboard can show
        // DOWNLOADING/LOADING/WARMUP.
        for status in ["starting", "recovering"] {
            let rec: ServiceRecord = serde_json::from_str(&format!(
                r#"{{
                  "service_id": "svc-load", "engine": "vllm", "model_ref": "m",
                  "canonical_model_id": "m", "host": "127.0.0.1", "port": 8000,
                  "status": "{status}", "startup_phase": "loading",
                  "created_at_unix_ms": 1
                }}"#
            ))
            .unwrap();
            let svc = discovered_from_record(&rec).expect("record is scrapeable");
            assert_eq!(
                svc.status,
                InstanceStatus::Starting {
                    phase: Some(StartupPhase::Loading)
                },
                "status {status:?}"
            );
        }

        // An unrecognized phase token degrades to a phase-less Starting.
        let rec: ServiceRecord = serde_json::from_str(
            r#"{
              "service_id": "svc-x", "engine": "vllm", "model_ref": "m",
              "canonical_model_id": "m", "host": "127.0.0.1", "port": 8000,
              "status": "starting", "startup_phase": "bogus",
              "created_at_unix_ms": 1
            }"#,
        )
        .unwrap();
        let svc = discovered_from_record(&rec).expect("starting record is scrapeable");
        assert_eq!(svc.status, InstanceStatus::Starting { phase: None });
    }

    #[test]
    fn discovered_from_record_surfaces_startup_phase_while_running() {
        // The real producer (`apps/rocmd/src/supervise.rs::supervise_service`) flips
        // the on-disk record to `running` *before* it starts polling and
        // parsing `startup_phase` from the serve log, and only clears
        // `startup_phase` once the service reaches `ready`. Exercise that
        // exact `running` + `startup_phase` shape end to end through
        // `load_service_records` + `discovered_from_record` (not a
        // hand-picked shape the producer never writes) to prove the coarse
        // phase actually renders during a real cold start.
        let dir = test_dir("running-phase");
        fs::write(
            dir.join("svc.json"),
            r#"{
              "service_id": "svc-cold", "engine": "vllm", "model_ref": "m",
              "canonical_model_id": "m", "host": "127.0.0.1", "port": 8000,
              "status": "running", "startup_phase": "downloading",
              "created_at_unix_ms": 1
            }"#,
        )
        .unwrap();

        let records = load_service_records(&dir);
        let svc = discovered_from_record(&records[0]).expect("running record is scrapeable");
        assert_eq!(
            svc.status,
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Downloading)
            },
            "a `running` record with a live startup_phase must still render as Starting"
        );
        let _ = fs::remove_dir_all(&dir);

        // Once the supervisor clears `startup_phase` (service reached
        // `ready`... though status flips to `ready` too — this proves the
        // `running`-with-no-phase steady state still maps to plain Running).
        let dir = test_dir("running-no-phase");
        fs::write(
            dir.join("svc.json"),
            r#"{
              "service_id": "svc-steady", "engine": "vllm", "model_ref": "m",
              "canonical_model_id": "m", "host": "127.0.0.1", "port": 8000,
              "status": "running", "created_at_unix_ms": 1
            }"#,
        )
        .unwrap();
        let records = load_service_records(&dir);
        let svc = discovered_from_record(&records[0]).expect("running record is scrapeable");
        assert_eq!(svc.status, InstanceStatus::Running);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovered_running_with_unknown_phase_stays_serving() {
        // Robustness against a forward/foreign phase token: a genuinely
        // serving `running` instance whose `startup_phase` we don't recognize
        // (e.g. a newer producer emits a token this dashboard predates) must
        // stay `Running`/serving — never be downgraded to a non-serving
        // `Starting`. Only the pinned tokens flip a `running` record to
        // Starting; everything else leaves it serving.
        let dir = test_dir("running-unknown-phase");
        fs::write(
            dir.join("svc.json"),
            r#"{
              "service_id": "svc-fwd", "engine": "vllm", "model_ref": "m",
              "canonical_model_id": "m", "host": "127.0.0.1", "port": 8000,
              "status": "running", "startup_phase": "quantizing",
              "created_at_unix_ms": 1
            }"#,
        )
        .unwrap();
        let records = load_service_records(&dir);
        let svc = discovered_from_record(&records[0]).expect("running record is scrapeable");
        assert_eq!(
            svc.status,
            InstanceStatus::Running,
            "an unrecognized phase token must not downgrade a running instance"
        );
        assert!(
            svc.status.is_serving(),
            "a running instance with an unknown phase token is still serving"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn managed_service_record_startup_phase_survives_cross_crate_serde() {
        // Cross-crate wire contract: the rocm-cli supervisor persists a
        // `rocm_core::ManagedServiceRecord`, and this daemon reads it back as
        // the local `ServiceRecord`. The `startup_phase` handoff currently
        // relies on both structs naming the field identically; nothing but a
        // hand-written JSON literal pins that today. Serialize the *producer's*
        // real type and deserialize it as *our* type so a future
        // `#[serde(rename)]` on either side fails here instead of silently
        // dropping the phase on the floor at runtime.
        use rocm_core::{AppPaths, ManagedServiceRecord};

        let root = PathBuf::from("/tmp/rocm-xcrate-test");
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let mut produced = ManagedServiceRecord::new(
            &paths,
            "svc-xcrate",
            "vllm",
            "meta-llama/Llama-3.1-8B",
            "meta-llama/Llama-3.1-8B",
            "127.0.0.1",
            8000,
            "serve",
            4242,
            None,
            None,
            None,
        );
        produced.status = "running".to_owned();
        produced.startup_phase = Some("loading".to_owned());

        let json = serde_json::to_string(&produced).expect("producer record serializes");
        let consumed: ServiceRecord =
            serde_json::from_str(&json).expect("daemon record deserializes the producer's JSON");

        assert_eq!(
            consumed.startup_phase.as_deref(),
            Some("loading"),
            "startup_phase must survive the producer→daemon serde handoff by field name"
        );
        // The field name is the actual contract; prove the map end to end
        // resolves the live phase (guards a rename on either side *and* the
        // consumer-side mapping in one shot).
        let svc = discovered_from_record(&consumed).expect("running record is scrapeable");
        assert_eq!(
            svc.status,
            InstanceStatus::Starting {
                phase: Some(StartupPhase::Loading)
            }
        );
    }

    #[test]
    fn managed_service_record_backend_rocm_version_survives_cross_crate_serde() {
        // The same producer-to-consumer pin as the startup phase above, for the ROCm
        // version `rocm serve` records: a rename on either side fails here instead of
        // dropping the version from the dashboard at runtime.
        use rocm_core::{AppPaths, ManagedServiceRecord};

        let root = PathBuf::from("/tmp/rocm-xcrate-backend-rocm-test");
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let mut produced = ManagedServiceRecord::new(
            &paths,
            "svc-xcrate-backend",
            "lemonade",
            "Qwen3-0.6B-GGUF",
            "Qwen3-0.6B-GGUF",
            "127.0.0.1",
            11434,
            "managed",
            4242,
            None,
            None,
            None,
        );
        produced.status = "ready".to_owned();
        produced.backend_rocm_version = Some("7.13.0".to_owned());

        let json = serde_json::to_string(&produced).expect("producer record serializes");
        let consumed: ServiceRecord =
            serde_json::from_str(&json).expect("daemon record deserializes the producer's JSON");
        assert_eq!(consumed.backend_rocm_version.as_deref(), Some("7.13.0"));
        assert_eq!(
            discovered_from_record(&consumed)
                .expect("a ready record is scrapeable")
                .backend_rocm_version
                .as_deref(),
            Some("7.13.0")
        );

        // A record that has none (an engine that reports none) writes no key at all,
        // and the daemon reads it as none.
        produced.backend_rocm_version = None;
        let json = serde_json::to_string(&produced).expect("producer record serializes");
        assert!(!json.contains("backend_rocm_version"), "{json}");
        let consumed: ServiceRecord = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(consumed.backend_rocm_version, None);
    }

    #[test]
    fn discovered_skips_zero_port() {
        // A record whose port field is absent (serde default 0) is not a real
        // scrape target even when its status is live.
        let rec: ServiceRecord =
            serde_json::from_str(&record_json("svc", "vllm", 0, "running", 1)).unwrap();
        assert!(discovered_from_record(&rec).is_none());
        // A missing `port` key entirely → default 0 → also skipped.
        let rec: ServiceRecord =
            serde_json::from_str(r#"{"service_id":"x","engine":"vllm","status":"running"}"#)
                .unwrap();
        assert_eq!(rec.port, 0);
        assert!(discovered_from_record(&rec).is_none());
    }

    #[test]
    fn discover_managed_services_classifies_and_filters() {
        let records: Vec<ServiceRecord> = [
            record_json("svc-vllm", "vllm", 8000, "running", 3),
            record_json("svc-lemon", "lemonade", 13305, "ready", 2),
            record_json("svc-dead", "vllm", 9000, "stopped", 1),
            record_json("svc-noport", "vllm", 0, "running", 0),
        ]
        .iter()
        .map(|j| serde_json::from_str(j).unwrap())
        .collect();

        let disc = discover_managed_services(&records);
        // Two live, scrapeable instances (dead + zero-port dropped).
        assert_eq!(disc.svcs.len(), 2);
        assert!(disc.seen.contains("svc-vllm"));
        assert!(disc.seen.contains("svc-lemon"));
        assert!(!disc.seen.contains("svc-dead"));
        assert!(!disc.seen.contains("svc-noport"));
        // Only the Lemonade service is excluded from the vLLM scrape.
        assert!(disc.non_vllm.contains("svc-lemon"));
        assert!(!disc.non_vllm.contains("svc-vllm"));
        // Instances carry the registry port + Running status.
        let vllm = disc
            .svcs
            .iter()
            .find(|s| s.container_id == "svc-vllm")
            .unwrap();
        assert_eq!(vllm.port, Some(8000));
        assert_eq!(
            vllm.status,
            rocm_dash_core::metrics::InstanceStatus::Running
        );
    }

    #[test]
    fn discover_managed_services_counts_records_that_are_no_longer_running() {
        // Dead records are dropped from the scrape set on purpose, but they are
        // still on disk; the dashboard only ever showed the live set, so a host
        // whose services had all failed looked as if nothing was ever served.
        let records: Vec<ServiceRecord> = [
            record_json("svc-vllm", "vllm", 8000, "running", 4),
            record_json("svc-stopped", "vllm", 9000, "stopped", 3),
            record_json("svc-failed", "lemonade", 9001, "failed", 2),
            // Live, but with no bound port: skipped for a different reason and
            // NOT a past attempt.
            record_json("svc-noport", "vllm", 0, "running", 1),
        ]
        .iter()
        .map(|j| serde_json::from_str(j).unwrap())
        .collect();

        let disc = discover_managed_services(&records);
        assert_eq!(
            disc.svcs.len(),
            1,
            "only the one live, bound record scrapes"
        );
        assert_eq!(
            disc.past_attempts, 2,
            "stopped + failed only - never the zero-port live record"
        );
    }

    /// Deterministic end-to-end of the registry→scrape→dashboard data path (no
    /// GPU required): a `rocm serve`-style managed record on disk → loaded →
    /// converted to a scrape target on the **registry port** → the engine-kind
    /// parser turns two successive vLLM Prometheus bodies into a cumulative
    /// counter → the tracker yields a live `gen_tps`. This is the
    /// test-level proof for Phase-2 acceptance criterion 3 (no ROCm GPU here).
    #[test]
    fn serve_record_to_live_gen_tps_end_to_end() {
        let dir = test_dir("e2e-gen-tps");
        fs::write(
            dir.join("svc.json"),
            record_json("svc-llama", "vllm", 8123, "running", 1),
        )
        .unwrap();

        // 1. Registry → scrape target (port authority is the registry's 8123).
        let records = load_service_records(&dir);
        assert_eq!(records.len(), 1);
        let svc = discovered_from_record(&records[0]).expect("live record");
        let scrape_port = svc.port.expect("registry port");
        assert_eq!(scrape_port, 8123);

        // 2. Engine-kind seam picks the vLLM Prometheus parser for this record.
        let kind = engine_kind_for(&records[0]).expect("known engine");
        assert_eq!(kind, EngineKind::Vllm);

        // 3. Two successive scrapes of that port's /metrics → cumulative counter.
        let body_t0 = "vllm:generation_tokens_total 1000\n";
        let body_t1 = "vllm:generation_tokens_total 1400\n";
        let s0 = kind.parse_sample(body_t0);
        let s1 = kind.parse_sample(body_t1);
        let c0 = s0.gen_tokens_total.expect("counter at t0");
        let c1 = s1.gen_tokens_total.expect("counter at t1");

        // 4. Tracker-based delta → live gen_tps: 400 tokens over 2 s = 200 tok/s.
        let mut tracker = GenerationObservationTracker::new(Duration::from_secs(2));
        tracker.observe_counter(c0, at(10));
        tracker.observe_counter(c1, at(12));
        let (gen_tps, _meta) = tracker.snapshot(at(12));
        assert_eq!(gen_tps, Some(200.0));
        let _ = fs::remove_dir_all(&dir);
    }
}
