// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm dash` — launch the unified telemetry dashboard.
//!
//! Folds the rocm-dash launch verb into the `rocm` binary. It builds the
//! telemetry daemon's [`RunnerOptions`] — wiring `services_dir =
//! AppPaths::services_dir()` so the managed services that `rocm serve --managed`
//! writes there surface live in the dashboard (the D7 registry→scrape→`gen_tps`
//! seam) — keeps the embedded telemetry daemon available through
//! [`crate::dash_daemon`] (served by whichever open dashboard owns the socket),
//! and runs the ratatui dashboard TUI.
//!
//! The rest of `rocm` is synchronous; the async daemon/TUI run on a tokio
//! runtime built here. The TUI lives entirely in the `rocm-dash-tui` crate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use rocm_core::{AppPaths, RocmCliConfig, builtin_model_recipes, builtin_watchers};
use rocm_dash_daemon::runner::RunnerOptions;
use rocm_dash_tui::app::{ActiveTab, Focus, ResolvedArgs};
use rocm_dash_tui::registry_probe::{ManagedRegistryProbe, ManagedRegistrySnapshot};
use rocm_dash_tui::ui::automations_manager::AutomationSummary;
use rocm_dash_tui::ui::launcher::LauncherChoice;
use rocm_dash_tui::ui::model_picker::ModelRecipeSummary;
use rocm_dash_tui::ui::runtime_manager::RuntimeSummary;

use crate::ChatInferenceParams;
use crate::therock;

/// Build the telemetry-daemon options from the unified dashboard config.
///
/// `services_dir` is the load-bearing wire: pointing it at
/// [`AppPaths::services_dir`] makes the daemon discover managed services written
/// by `rocm serve --managed` and surface their `gen_tps` in the dashboard.
// Used by the #[cfg(unix)] embedded-daemon path and by tests; on Windows the
// non-test build never calls it (the daemon is unix-only), so allow dead_code there.
#[cfg_attr(windows, allow(dead_code))]
pub fn runner_options(
    config: &RocmCliConfig,
    paths: &AppPaths,
    enable_docker: bool,
) -> RunnerOptions {
    let d = &config.dashboard.daemon;
    RunnerOptions {
        bench_csv: Some(
            d.bench_results_dir
                .clone()
                .unwrap_or_else(|| default_bench_csv_path(paths)),
        ),
        enable_docker,
        image_patterns: None,
        gpu_tick: Duration::from_secs_f64(d.gpu_tick_secs),
        discovery_tick: Duration::from_secs_f64(d.discovery_tick_secs),
        instance_tick: Duration::from_secs_f64(d.instance_tick_secs),
        disable_vllm_metrics: false,
        vllm_metrics_host: "127.0.0.1".into(),
        // Read-only discovery of local external Lemonade; managed registry
        // discovery remains independent of this switch.
        enable_lemonade: d.enable_lemonade,
        lemonade_host: d.lemonade_host.clone(),
        lemonade_port: d.lemonade_port,
        persist_dir: Some(paths.telemetry_state_dir()),
        // D7 seam consumer: managed services from `rocm serve --managed`.
        services_dir: Some(paths.services_dir()),
        // amd-smi ships inside the managed runtime wheel's bin dir, not on PATH;
        // resolve the path so the GPU collector can find it.
        amd_smi_binary: Some(rocm_core::resolve_amd_smi_binary()),
        // Production always runs the real GPU-device pre-flight; only daemon
        // integration tests with a fake binary skip it.
        amd_smi_skip_device_preflight: false,
        // Runs once per dashboard launch here, not per refresh tick, so the
        // extra subprocess spawn is negligible.
        amd_smi_gpu_reachable: gpu_reachable_for_preflight(
            rocm_core::is_wsl_host(),
            rocm_core::has_usable_amd_gpu(),
        ),
        // The same `/dev/kfd` the rest of `rocm` probes, so a simulated E2E
        // host can hide the GPU from the dashboard too. `host_path` is the
        // identity outside an `e2e-test-hooks` build with a host root set, and
        // the pre-flight still requires the real device either way.
        amd_smi_host_kfd_device: rocm_core::host_path(rocm_dash_daemon::runner::KFD_DEVICE),
        test_clock_offset_path: dash_test_clock_offset_path(paths),
    }
}

/// The verdict may only substitute for the device open on WSL: `has_usable_amd_gpu()`
/// is deliberately fail-open on an unprobeable platform (so it never blocks a
/// launch), which is the wrong polarity for this pre-flight's hang guard — an
/// unknown verdict must NOT skip the real `/dev/kfd` open. Restricting the
/// substitution to WSL (where there is no device node the dash crates can
/// probe directly, only the shared ROCDXG-plumbing probe this same function
/// backs) keeps bare-metal behaviour byte-identical to a plain `/dev/kfd` check.
const fn gpu_reachable_for_preflight(is_wsl_host: bool, has_usable_gpu: bool) -> bool {
    is_wsl_host && has_usable_gpu
}

/// Path of the daemon's logical observation clock, or `None` to use wall time.
///
/// State-based, not compile-time-gated: the file simply does not exist on a
/// user's machine, and nothing in `rocm` ever creates it — only the E2E harness
/// plants one, in the isolated data root it hands this process via
/// `ROCM_CLI_DATA_DIR`. That keeps the binary under test byte-identical to the
/// binary that ships, the same way the Lemonade recovery scenario plants a
/// runtime manifest that production code reads through its normal path. A
/// `#[cfg(feature = ...)]` seam cannot make that claim: it makes the tested
/// binary a different binary.
///
/// The existence check is load-bearing, not an optimisation. `RunnerOptions::
/// test_clock_offset_path` selects wall time *only* on `None`; a `Some(path)`
/// whose file is absent leaves the daemon on its default
/// `TestClockDirective::FreeRunning(0)` logical clock. Returning the path
/// unconditionally would therefore take production off `Utc::now()`.
///
/// Because this runs in every build, not just under the harness, a stray copy
/// of the file in a real data dir would otherwise move the dashboard onto a
/// logical clock with nothing to show for it. The clock is not display-only:
/// its value is the cycle timestamp for counter and direct observation, the
/// histogram average, the tracker snapshot and the snapshot's own timestamp, so
/// it is the denominator of generation throughput, the window for latency
/// averages and the basis of the Fresh/Held/expired verdict — and it is what
/// gets written into persisted session records. Finding the file is therefore
/// logged at WARN naming the path, so a user whose throughput numbers look
/// wrong is pointed at the cause rather than having to guess. The warning says
/// *restart* as well as remove, because the resolved path is captured once for
/// the life of the run loop and a read that fails — including the file having
/// been deleted — leaves the directive frozen at its last value, pinning the
/// logical clock rather than restoring wall time. The warning goes to `tracing`, not
/// stdout/stderr. It is reached through [`runner_options`], which runtime code
/// calls only from [`crate::dash_daemon::spawn_keeper`]; `run_async` calls that only
/// when [`should_spawn_daemon`] holds, i.e. for a live `rocm dash` and for an
/// interactive `rocm chat` (including the launcher's routes into them; a
/// non-interactive `rocm chat` renders text and never enters `run_async`), not
/// for a focused overlay or `rocm dash --replay`/`--demo`. All of this is
/// unix-only: on Windows [`crate::dash_daemon::spawn_keeper`] never calls
/// [`runner_options`], so no entry point reaches the warning. On the paths that
/// do reach it, the process is about to hand the terminal to the TUI, and the
/// client log is file-only (see `logging.rs`), so a stray stdout/stderr write
/// would corrupt the display.
fn dash_test_clock_offset_path(paths: &AppPaths) -> Option<PathBuf> {
    let path = paths.dash_test_clock_file();
    if !path.is_file() {
        return None;
    }
    tracing::warn!(
        test_clock_file = %path.display(),
        "dashboard telemetry clock is in TEST mode, not wall time: a logical \
         clock read from this file drives displayed timestamps, the timestamps \
         written into persisted session records, and every figure derived from \
         them - generation throughput, latency averages and metric freshness. \
         Only the E2E harness creates it; remove it and restart the dashboard to \
         return to wall time (deleting it mid-run pins the logical clock instead)."
    );
    Some(path)
}

/// API key precedence — sourced from the environment ONLY (never TOML/CLI/source/
/// logs); see the chat invariant.
///
/// Key-sourcing asymmetry (intentional): the chat/OpenAI-compatible key is
/// env-only (`ROCMDASH_CHAT_API_KEY`, `OPENAI_API_KEY`) — this preserves the
/// long-standing chat invariant and is deliberately NOT extended to the secure
/// store. The Anthropic key (see [`anthropic_api_key_for_dash`]) additionally
/// consults the OS secure store via `provider_keys`, because the Anthropic
/// provider was added later with secure-store onboarding. Do not "harmonize"
/// these by adding secure-store lookup here without revisiting the invariant.
fn chat_api_key_from_env() -> Option<String> {
    ["ROCMDASH_CHAT_API_KEY", "OPENAI_API_KEY"]
        .into_iter()
        .find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
}

/// Anthropic API key for the dash chat seam — sourced env-first (`ANTHROPIC_API_KEY`)
/// then the OS secure store, via the shared `provider_keys` resolver. The key
/// rides in-process through `ResolvedArgs` (NEVER argv). A missing key or an
/// unavailable store yields `None` (the dash still launches; switching to the
/// Anthropic provider then surfaces an actionable error turn).
fn anthropic_api_key_for_dash() -> Option<String> {
    crate::provider_keys::provider_credential("anthropic", "ANTHROPIC_API_KEY")
        .ok()
        .map(crate::provider_keys::ProviderCredential::into_value)
}

/// Adapt the built-in `rocm-core` model recipes into the TUI-local summaries the
/// serve-wizard picker consumes (the bin owns the `rocm-core` dependency so
/// `rocm-dash-tui`, which `crate_edges.rs` still forbids one, stays free of it).
fn model_recipe_summaries(config: &RocmCliConfig) -> Vec<ModelRecipeSummary> {
    model_recipe_summaries_on(
        rocm_core::runtime_is_windows(),
        config.default_engine.as_deref(),
    )
}

/// [`model_recipe_summaries`] with the host's OS injected, so both branches are
/// assertable from Linux CI (see [`crate::serve_engine_select::select_serve_engine_on`]).
///
/// A recipe is marked unavailable when the engine `rocm serve` *would actually
/// pick for it here* is one the platform gate refuses. That question is put to
/// the resolver rather than answered again from `preferred_engines`, because
/// the two give different answers: a recipe listing `["aim", "vllm"]` falls
/// past both on native Windows and lands on Lemonade, so reading the list
/// would condemn 36 recipes that serve perfectly well.
fn model_recipe_summaries_on(
    windows: bool,
    configured_default_engine: Option<&str>,
) -> Vec<ModelRecipeSummary> {
    builtin_model_recipes()
        .into_iter()
        .map(|r| {
            let unavailable_reason =
                recipe_unavailable_reason(&r, windows, configured_default_engine);
            ModelRecipeSummary {
                // Same rule as the chat planner: a host-gated AIM first choice is
                // not pre-selected when the recipe lists another engine.
                preferred_engine: crate::freeform_planner::planner_recipe_engine(&r)
                    .map(str::to_owned),
                unavailable_reason,
                id: r.canonical_model_id,
                aliases: r.aliases,
                task: r.task,
            }
        })
        .collect()
}

/// Why `rocm serve <recipe>` would be refused on this host, if it would be.
///
/// No GPU summary is passed: that branch of the resolver only fires for the
/// Instinct families, which do not exist on native Windows, so it cannot change
/// the verdict — and probing the GPU to draw a list would put a hardware scan on
/// the dash's launch path.
fn recipe_unavailable_reason(
    recipe: &rocm_core::ModelRecipeRecord,
    windows: bool,
    configured_default_engine: Option<&str>,
) -> Option<String> {
    let selection = crate::serve_engine_select::select_serve_engine_on(
        None,
        configured_default_engine,
        Some(recipe),
        None,
        windows,
    );
    // Docker is treated as reachable, as the early `ensure_engine_allowed_on_os`
    // gate does: whether a daemon is up is a different question from whether
    // this OS has the adapter at all, and the dash must not shell out to
    // `docker info` to draw a list.
    let ruled_out =
        crate::model_fit::engine_ruled_out_by_platform_on(&selection.engine, windows, || true);
    crate::model_fit::unsupported_here_for(&selection.engine, ruled_out)
}

/// The serve-wizard engines this host has no adapter for, with the reason.
///
/// Driven off the wizard's own `ENGINES` inventory so the two cannot drift, and
/// skipping its automatic entry, which names no engine — the CLI resolves that
/// one, and only ever to something this host can run.
fn unavailable_engines_on(windows: bool) -> Vec<(String, String)> {
    rocm_dash_tui::ui::serve_wizard::ENGINES
        .iter()
        .skip(rocm_dash_tui::ui::serve_wizard::ENGINE_AUTO + 1)
        .filter_map(|engine| {
            let ruled_out =
                crate::model_fit::engine_ruled_out_by_platform_on(engine, windows, || true);
            crate::model_fit::unsupported_here_for(engine, ruled_out)
                .map(|reason| ((*engine).to_owned(), reason))
        })
        .collect()
}

/// Adapt the registered ROCm runtimes into the TUI-local summaries the runtime
/// manager consumes (the bin owns `rocm-core` / `therock`, so the dash crates
/// stay free of them). Tolerant: a load failure yields an empty list rather
/// than blocking the dashboard launch — the in-TUI refresh re-reads live.
fn runtime_summaries(paths: &AppPaths, config: &RocmCliConfig) -> Vec<RuntimeSummary> {
    let Ok(manifests) = therock::load_runtime_manifests(paths) else {
        return Vec::new();
    };
    let active_key = config.active_runtime_key.as_deref();
    let prev_key = config.previous_runtime_key.as_deref();
    let default_id = config.default_runtime_id.as_deref();
    // The dash matches exactly: a runtime is active when its key equals
    // active_runtime_key, or, with no active_runtime_key, when it is the single
    // runtime whose id equals default_runtime_id; it is the rollback target
    // when its key equals previous_runtime_key. docs/json-output.md compares
    // these rules with what `rocm runtimes list` marks.
    let default_matches: Vec<&str> = manifests
        .iter()
        .filter(|m| Some(m.runtime_id.as_str()) == default_id)
        .map(|m| m.runtime_key.as_str())
        .collect();
    let single_default_key = if active_key.is_none() && default_matches.len() == 1 {
        Some(default_matches[0].to_string())
    } else {
        None
    };
    manifests
        .iter()
        .map(|m| {
            let active = active_key == Some(m.runtime_key.as_str())
                || single_default_key.as_deref() == Some(m.runtime_key.as_str());
            let rollback = prev_key == Some(m.runtime_key.as_str());
            RuntimeSummary {
                key: m.runtime_key.clone(),
                id: m.runtime_id.clone(),
                channel: m.channel.clone(),
                version: m.version.clone(),
                root: m.install_root.display().to_string(),
                active,
                rollback,
            }
        })
        .collect()
}

/// Adapt the built-in background checks into the TUI-local summaries the
/// automations manager consumes (enabled-state + effective mode come from the
/// unified config; the bin owns `rocm-core`).
fn automation_summaries(config: &RocmCliConfig) -> Vec<AutomationSummary> {
    builtin_watchers()
        .iter()
        .map(|w| AutomationSummary {
            id: w.id.to_string(),
            summary: w.summary.to_string(),
            enabled: config.watcher_enabled(w),
            mode: config.effective_watcher_mode(w).as_str().to_string(),
        })
        .collect()
}

/// Read-only managed-engine inventory, independent of GPU telemetry and
/// endpoint liveness. An unavailable detect response means unknown, not absent.
fn lemonade_managed_installed(paths: &AppPaths) -> Option<bool> {
    let detect = crate::engine_ipc::engine_request::<_, rocm_engine_protocol::DetectResponse>(
        Some(paths),
        "lemonade",
        rocm_engine_protocol::EngineMethod::Detect,
        &rocm_engine_protocol::DetectRequest::default(),
    )
    .ok();
    managed_installed_from_detect(detect.as_ref())
}

/// Pure verdict over a Detect result: `None` when Detect failed (unknown, not
/// absent); otherwise installed only counts when the runtime is managed. A
/// legacy response without `managed_env` is not proof of a managed install.
fn managed_installed_from_detect(
    detect: Option<&rocm_engine_protocol::DetectResponse>,
) -> Option<bool> {
    let detect = detect?;
    Some(detect.installed && detect.managed_env == Some(true))
}

/// Resolve the TUI args from the unified config + environment.
///
/// MUST be called on a synchronous thread *before* any tokio runtime is entered:
/// the Anthropic-key secure-store fallback ([`anthropic_api_key_for_dash`]) uses
/// a blocking zbus client that spins its own runtime, which panics ("cannot
/// start a runtime from within a runtime") if invoked from inside `run_async`.
/// The sync entry points `run`/`run_chat` call this and pass the result in.
pub fn resolved_args(
    config: &RocmCliConfig,
    paths: &AppPaths,
    initial_tab: ActiveTab,
) -> ResolvedArgs {
    let t = &config.dashboard.tui;
    let service_records = rocm_dash_daemon::registry::load_service_records(&paths.services_dir());
    // One read of the managed-service registry AND one classification pass
    // over it (`discover_managed_services`), feeding `services_past_attempts`
    // below. `managed_registry_probe` does NOT reuse this: it needs its own
    // fresh read on every `snapshot()` call for the life of the session (see
    // `LiveManagedRegistryProbe`'s own doc comment), not the one-shot read
    // taken here at launch.
    let discovery = rocm_dash_daemon::registry::discover_managed_services(&service_records);
    ResolvedArgs {
        connect: t.connect.clone(),
        token: config.dashboard.daemon.token.clone(),
        theme: t.theme.clone(),
        replay: None,
        initial_tab,
        // Default: not a focused host. `run_focused` sets this per launcher flow.
        focus: None,
        chat_url: t.chat_url.clone(),
        chat_model: t.chat_model.clone(),
        chat_auth_header: t.chat_auth_header.clone(),
        chat_temperature: t.chat_temperature,
        chat_top_p: t.chat_top_p,
        chat_max_tokens: t.chat_max_tokens,
        chat_env_url: std::env::var("OPENAI_BASE_URL")
            .ok()
            .filter(|v| !v.is_empty()),
        chat_api_key: chat_api_key_from_env(),
        anthropic_api_key: anthropic_api_key_for_dash(),
        chat_auto_consent: false,
        chat_mock: false,
        model_recipes: model_recipe_summaries(config),
        unavailable_engines: unavailable_engines_on(rocm_core::runtime_is_windows()),
        runtimes: runtime_summaries(paths, config),
        automations: automation_summaries(config),
        // The dash chat used to send a four-sentence preamble that never said
        // which machine it was on, so platform questions were answered from
        // pretraining ("ROCm is not compatible with Windows"). Compose the real
        // assistant prompt plus this host's facts here — the bin is the only
        // side with both — and hand the TUI a plain String.
        chat_system_prompt: Some(crate::chat::rocm_chat_tool_system_prompt_for_host(Some(
            paths,
        ))),
        // The real executor is injected in `run_async` for a live dash; None
        // here keeps demo/replay/mock behaving exactly as today.
        tool_executor: None,
        bench_results_dir: config.dashboard.daemon.bench_results_dir.clone(),
        services_past_attempts: services_past_attempts(&discovery),
        // Live registry-read seam (issue #145): re-reads `services_dir` fresh
        // on every call rather than carrying the one-shot `discovery` above
        // (which still backs only `services_past_attempts`, an intentional
        // snapshot — see its own doc comment). See
        // `ManagedRegistryProbe`/`LiveManagedRegistryProbe`.
        managed_registry_probe: Some(Arc::new(LiveManagedRegistryProbe {
            services_dir: paths.services_dir(),
        })),
        // Set by the caller for a launcher-hosted session (`run`/`run_chat`);
        // `resolved_args` itself has no opinion, so this always starts `false`
        // here.
        launcher_hosted: false,
        lemonade_managed_installed: lemonade_managed_installed(paths),
    }
}

/// Live, synchronous read of the managed-service registry — the
/// `rocm-dash-tui`-side `ManagedRegistryProbe` seam `ResolvedArgs::managed_registry_probe`
/// carries (issue #145's live-read fix). `rocm-dash-tui` has no dependency on
/// `rocm-core`/`rocm-dash-daemon` (crate-layering invariants, AGENTS.md §6),
/// so the actual disk read lives here in the bin and crosses the seam as a
/// plain trait object, mirroring `tool_exec::RocmToolExecutor`.
///
/// Re-reads `services_dir` fresh on every [`snapshot`](ManagedRegistryProbe::snapshot)
/// call: a local JSON-file read, no daemon round-trip, no network I/O — cheap
/// enough for the quit-confirm gate to call on every render while the prompt
/// is open, and the only source of truth at all on Windows, where
/// `rocm_dash_tui::client`'s `#[cfg(windows)]` arm does connect and stream
/// live GPU/CPU/memory every tick but — by design, there being no
/// `rocmdashd` unix socket to source one from (`dash_daemon::spawn_keeper`
/// is unix-only) — never sends an instance snapshot, so this probe is also
/// where `AppState::instances` comes from there: the dashboard polls it
/// (`ManagedRegistrySnapshot::instances`) once a second off the UI thread.
///
/// **Known divergence, same shape as [`services_past_attempts`]'s:** this
/// reads the record's raw on-disk `status`, not process liveness. A service
/// whose engine crashed moments ago still reads `ready`/`running` here until
/// some `rocm services` invocation reconciles the record
/// (`refresh_managed_service_runtime_liveness`) — see [`ManagedRegistryProbe`]'s
/// own doc comment for why a local pid check was not added to close that gap.
#[derive(Debug, Clone)]
struct LiveManagedRegistryProbe {
    services_dir: PathBuf,
}

impl ManagedRegistryProbe for LiveManagedRegistryProbe {
    fn snapshot(&self) -> ManagedRegistrySnapshot {
        use rocm_dash_daemon::registry::{discover_managed_services, load_service_records};
        let records = load_service_records(&self.services_dir);
        let discovery = discover_managed_services(&records);
        ManagedRegistrySnapshot {
            has_live_service: discovery.svcs.iter().any(|svc| svc.status.is_serving()),
            instances: managed_instances(&discovery),
            managed_ids: discovery.seen,
        }
    }
}

/// The live managed services as dashboard instances with no telemetry yet —
/// the same mapping the daemon applies to a newly discovered service.
fn managed_instances(
    discovery: &rocm_dash_daemon::registry::ManagedDiscovery,
) -> Vec<rocm_dash_core::metrics::Instance> {
    discovery
        .svcs
        .iter()
        .map(|svc| {
            rocm_dash_core::traits::merge_instance(
                svc,
                &rocm_dash_core::traits::InstanceSample::default(),
                0,
                0,
            )
        })
        .collect()
}

/// Managed-service records that are no longer running, read from the same
/// registry `rocm services` reads. A status-only read over already-loaded
/// records: no readiness probes, no daemon, no disk I/O of its own.
///
/// **Known divergence — this can read lower than `rocm services list --all`,
/// which is the command the overlay's own note points at.** The CLI path goes
/// through `main.rs::load_managed_services`, which per record calls
/// `refresh_from_engine_state` and then
/// `refresh_managed_service_runtime_liveness`, demoting a crashed server's
/// stale `running` record to `stopped` and writing it back. `stopped` is not a
/// scrapeable status, so the CLI counts it; the raw status here is still
/// `running`, so this does not. The two agree again as soon as any
/// `rocm services` invocation rewrites the record.
///
/// Not refreshed here, for two reasons, in this order:
///
/// 1. It would not actually make the surfaces agree. This is a one-shot
///    snapshot taken in `resolved_args` before the TUI starts (see
///    `ResolvedArgs::services_past_attempts` — "a snapshot, not a live feed"),
///    and nothing recomputes it for the life of the session. A server that
///    crashes a minute into the dashboard diverges again regardless of how
///    accurate this read was at launch. Closing the gap properly needs a live
///    feed, not a better snapshot.
/// 2. The CLI's verdict is not reachable without network I/O.
///    `refresh_managed_service_runtime_liveness` decides liveness from
///    `managed_service_endpoint_readiness`, which probes the endpoint — a model
///    listing bounded by `SERVICE_LIVENESS_CHECK_TIMEOUT`, and for a record
///    that lists but has not latched a verification, a real inference request
///    bounded by `INFERENCE_PROBE_TIMEOUT` (8s). Those are per record and would
///    be paid serially on the plain synchronous thread that `resolved_args`
///    runs on, delaying the dashboard's first paint by seconds on exactly the
///    hosts that serve models. It also *writes* records, which launching a
///    read-only view should not do.
///
/// A cheaper approximation exists — adopt the engine state file and check the
/// recorded pids with `process_is_running`, both local — but it is deliberately
/// not taken: it trades this undercount for an *overcount* whenever a record's
/// pids are dead while its endpoint still answers, and duplicates the CLI's
/// liveness classification in a second place that could drift from it. Reading
/// low is the safer failure: the note under this count invites the user to run
/// `rocm services list --all`, which then shows them the true figure.
const fn services_past_attempts(discovery: &rocm_dash_daemon::registry::ManagedDiscovery) -> usize {
    discovery.past_attempts
}

/// Build the multi-thread tokio runtime the async daemon/TUI run on. Shared by
/// the synchronous [`run`] and [`run_chat`] entry points (the rest of `rocm` is
/// synchronous; only the dashboard needs an async reactor).
fn build_dashboard_runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building tokio runtime for the dashboard")
}

/// Compute a private, per-run path for a `--demo` session file.
///
/// Written under the per-user data dir (`{data_dir}/demo`, created `0o700` on
/// Unix), never a fixed name in the world-shared temp dir. The name is unique
/// per run, not secret — confidentiality rests on the `0o700` dir / `0o600` file
/// permissions (the file is created `0o600` by `demo::generate_file`). Stale
/// sessions are pruned so the directory does not accumulate.
fn demo_session_path(paths: &AppPaths) -> Result<PathBuf> {
    let dir = paths.data_dir.join("demo");
    create_private_dir(&dir)?;
    let file = format!(
        "session-{}-{}.ndjson",
        std::process::id(),
        rocm_core::unix_time_millis()
    );
    let target = dir.join(file);
    prune_stale_demo_sessions(&dir, &target);
    Ok(target)
}

/// Create `dir` restricted to the owner (`0o700`) on Unix. `DirBuilder::mode`
/// applies at creation so there is no umask window; a pre-existing directory is
/// tightened best-effort afterward (matching `server.rs`/`agent/clients.rs`).
#[cfg(unix)]
fn create_private_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .with_context(|| format!("creating demo session dir {}", dir.display()))?;
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    Ok(())
}

#[cfg(not(unix))]
fn create_private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating demo session dir {}", dir.display()))
}

/// Best-effort prune of old demo sessions so the directory stays bounded,
/// without deleting a session a concurrent `rocm dash --demo` may be replaying:
/// the file we are about to write and any file modified in the last hour are
/// kept.
fn prune_stale_demo_sessions(dir: &Path, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        if path == *keep || path.extension().and_then(|e| e.to_str()) != Some("ndjson") {
            continue;
        }
        let recently_touched = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age < std::time::Duration::from_hours(1));
        if recently_touched {
            continue;
        }
        let _ = std::fs::remove_file(path);
    }
}

/// Validate a user-supplied `--replay` path before the dashboard takes over the
/// terminal. Fails fast with a clear error (and, via the returned `Err`, a
/// non-zero exit) when the file is missing, is a directory, or is not readable —
/// rather than entering the alt-screen and only then surfacing a disconnect
/// inside the TUI. Pure filesystem check → unit-testable without a terminal.
///
/// Only a *directory* is rejected on shape, not "not a regular file": the replay
/// reader is `std::fs::read_to_string`, which happily reads FIFOs, `/dev/stdin`,
/// and process-substitution paths (`--replay <(zcat rec.ndjson.gz)`), all of
/// which `metadata().is_file()` would reject. A missing-vs-unreadable distinction
/// is made by matching the `metadata` error kind, so a permission-denied parent
/// is not mislabelled "not found".
fn validate_replay_path(path: &Path) -> Result<()> {
    let meta = std::fs::metadata(path).map_err(|err| match err.kind() {
        std::io::ErrorKind::NotFound => {
            anyhow::anyhow!("replay file not found: {}", path.display())
        }
        _ => anyhow::anyhow!("cannot read replay file: {}: {err}", path.display()),
    })?;
    if meta.is_dir() {
        anyhow::bail!(
            "replay path is a directory, not a recording: {}",
            path.display()
        );
    }
    // Confirm a *regular* file actually opens for reading — a successful `stat`
    // only needs a traversable parent, not a readable file — so a mode-0
    // recording fails here instead of after the alt-screen has taken over. Only
    // regular files are pre-opened: opening a FIFO / `/dev/stdin` / process
    // substitution would block on, or consume, the one-shot stream the replay
    // reader (`read_to_string`) is about to read, so those are left to the reader.
    if meta.is_file() {
        std::fs::File::open(path)
            .with_context(|| format!("replay file is not readable: {}", path.display()))?;
    }
    Ok(())
}

/// Entry point for `rocm dash`. Builds a tokio runtime and runs the dashboard.
///
/// `launcher_hosted` is `true` only when this session was opened FROM the
/// pre-dashboard launcher's own hub loop ([`run_launcher`]) rather than
/// directly via `rocm dash` — see `ResolvedArgs::launcher_hosted`'s doc
/// comment for why that changes this session's own quit behavior (issue
/// #145's launcher double-prompt fix).
pub fn run(
    replay: Option<PathBuf>,
    demo: bool,
    chat_mock: bool,
    launcher_hosted: bool,
) -> Result<()> {
    // Validate a user-supplied `--replay` path up front — before building the
    // runtime or entering the alt-screen — so a missing/unreadable file fails
    // fast with a clear error and non-zero exit instead of silently taking over
    // the terminal and surfacing a disconnect inside the TUI. `--demo` writes
    // its own session below, so it is exempt: `--demo` overwrites `replay` with
    // that generated path, so a caller-supplied one is never read in demo mode
    // and must not be rejected. `conflicts_with` rules the pair out on the CLI,
    // but this is a `pub fn` whose two flags arrive independently, so the guard
    // is a real precondition at this boundary rather than dead code.
    if !demo && let Some(path) = replay.as_deref() {
        validate_replay_path(path)?;
    }
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths)?;
    // `--demo` writes a synthetic session and replays it, so the dashboard shows
    // populated data with no GPU and no daemon. The session is written under the
    // per-user data dir with an unpredictable name (not a fixed world-shared
    // temp path) and created `0o600` by `demo::generate_file`.
    let replay = if demo {
        let path = demo_session_path(&paths)?;
        rocm_dash_daemon::demo::generate_file(
            &rocm_dash_daemon::demo::DemoOptions::default(),
            &path,
        )
        .context("generating the demo session")?;
        Some(path)
    } else {
        replay
    };
    // Resolve TUI args — including the OS secure-store (keyring) lookup for the
    // Anthropic key — on this plain synchronous thread, BEFORE entering the tokio
    // runtime. The secure-store path (`provider_keys` → secret-service) uses
    // `zbus::blocking`, which builds its own runtime and `block_on`s internally;
    // doing that on a dash runtime worker thread panics with "Cannot start a
    // runtime from within a runtime". See `run_async`.
    let mut args = resolved_args(&config, &paths, ActiveTab::Home);
    args.launcher_hosted = launcher_hosted;
    let rt = build_dashboard_runtime()?;
    rt.block_on(run_async(config, paths, args, replay, chat_mock))
}

/// Where a launcher choice leads. Pure mapping so the hub-loop body stays
/// trivial and the routing is unit-testable without a terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LauncherRoute {
    /// Run in place via the focused host (Set up / Serve / Diagnose).
    Focused(Focus),
    /// Escalate into the full dashboard with the Chat tab focused.
    Chat,
    /// Escalate into the full dashboard (Home).
    Dashboard,
}

/// Map a launcher row to its destination. Set up / Serve / Diagnose run in place
/// (focused host); Chat and Open-dashboard are the only escalations into the
/// full Dash.
const fn launcher_route(choice: LauncherChoice) -> LauncherRoute {
    match choice {
        LauncherChoice::SetUp => LauncherRoute::Focused(Focus::Setup),
        LauncherChoice::Serve => LauncherRoute::Focused(Focus::Serve),
        LauncherChoice::Diagnose => LauncherRoute::Focused(Focus::Examine),
        LauncherChoice::Chat => LauncherRoute::Chat,
        LauncherChoice::OpenDashboard => LauncherRoute::Dashboard,
    }
}

/// Whether a route escalates into a session the launcher itself hosts —
/// `run`/`run_chat`'s own `q`/Esc must then exit straight back to this loop
/// rather than open a second, redundant quit-confirm prompt (issue #145's
/// double-prompt fix; see `ResolvedArgs::launcher_hosted`'s doc comment). Only
/// `Chat` and `Dashboard` escalate at all — `Focused` runs in place via
/// `run_focused`, which never touches `launcher_hosted`. Named and tested on
/// its own rather than left as two independent `true` literals at the two
/// call sites below, so a future route added by copying the nearest example
/// can't silently pass the wrong one.
const fn launcher_route_hosts_session(route: &LauncherRoute) -> bool {
    matches!(route, LauncherRoute::Chat | LauncherRoute::Dashboard)
}

/// Entry point for bare `rocm`: the launcher as a persistent hub.
///
/// Draws the minimal front door; runs the chosen flow; then redraws the menu so
/// the user can run several flows without relaunching. Set up / Serve / Diagnose
/// run in place via the focused host ([`run_focused`]); Chat and Open-dashboard
/// escalate into the full Dash. `q`/`Esc` (the `None` choice) leaves. A flow
/// error breaks the loop and propagates.
pub fn run_launcher(chat_mock: bool) -> Result<()> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let theme = config.dashboard.tui.theme;

    // Bare `rocm` is a persistent hub: it outlives each session's Tokio runtime
    // and returns to a synchronous, raw-mode launcher menu between flows. Each
    // session builds and drops its own runtime, and Tokio never unregisters the
    // libc signal handler it installs — so once a session's runtime is dropped
    // nothing drains the signal pipe and a per-session watcher goes deaf. The
    // menu would then hold the terminal in raw mode while SIGTERM/SIGINT are
    // caught-and-discarded: an unkillable, worse form of the very bug this
    // fixes. Keep ONE runtime alive for the whole hub and spawn a single
    // process-lifetime watcher on it, so every window — the menu and each
    // session alike — has a live reactor to restore the terminal and exit
    // `128 + signo`. The watcher is registered before the first menu paint, so
    // even the very first launcher screen is covered.
    let signal_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .context("building the launcher signal runtime")?;
    // Register + spawn inside the runtime context; the returned watcher handle is
    // dropped on purpose (dropping a `JoinHandle` detaches the task, it does not
    // abort it), so the hub keeps `signal_rt`'s worker draining the signal pipe
    // for the whole loop below and the watcher lives for the process.
    //
    // This watcher deliberately COEXISTS with the one `app::run` installs when a
    // flow escalates into a full dashboard session. Tokio's signal registry is
    // process-global, so a single `kill` wakes both. That is safe because the
    // watcher body arbitrates on a process-global latch: only the first one
    // through restores the terminal and exits, so the two never race
    // unsynchronised stdout writes or concurrent `process::exit` calls. See
    // `spawn_termination_watcher`.
    let _watcher = signal_rt
        .block_on(async { rocm_dash_tui::app::spawn_termination_watcher() })
        .map_err(|e| anyhow::anyhow!("installing launcher termination-signal handlers: {e}"))?;

    loop {
        // Re-read the managed-service registry on each pass so the front door
        // reflects models started (or stopped) during a prior flow. This is a
        // cheap status-only file read — no telemetry daemon and no network
        // readiness probes, so the front door stays instant.
        let serving = launcher_serving_instances(&paths);
        match rocm_dash_tui::ui::launcher::run_launcher(&theme, serving)? {
            None => return Ok(()),
            Some(choice) => {
                let route = launcher_route(choice);
                // This session's own `q`/Esc must not re-ask "May still be
                // serving — quit anyway?" (issue #145's double-prompt fix) — the
                // launcher's own gate, re-entered at the top of this loop, is
                // what actually governs process exit. Derived from `route`
                // itself (`launcher_route_hosts_session`) rather than a bare
                // `true` literal at each arm below, so the two can't drift.
                let launcher_hosted = launcher_route_hosts_session(&route);
                match route {
                    LauncherRoute::Focused(focus) => run_focused(focus)?,
                    LauncherRoute::Chat => {
                        run_chat(chat_mock, ChatInferenceParams::default(), launcher_hosted)?;
                    }
                    LauncherRoute::Dashboard => run(None, false, chat_mock, launcher_hosted)?,
                }
            }
        }
    }
}

/// Serving instances for the launcher front door, read from the managed-service
/// registry (the same authority `rocm services` reads).
///
/// Deliberately cheap: a status-only registry read with no network readiness
/// probes and no telemetry daemon, so the front door renders instantly.
fn launcher_serving_instances(paths: &AppPaths) -> Vec<rocm_dash_core::metrics::Instance> {
    use rocm_dash_daemon::registry::{discover_managed_services, load_service_records};
    let records = load_service_records(&paths.services_dir());
    managed_instances(&discover_managed_services(&records))
}

/// Entry point for a focused launcher flow (Set up / Serve / Diagnose).
///
/// Opens the dashboard runtime hosting exactly the one overlay for `focus` — no
/// embedded daemon (see [`should_spawn_daemon`]), no tab shell — and returns to
/// the launcher when that overlay is closed at its root. The keyring lookup in
/// [`resolved_args`] runs here on the synchronous thread, before the runtime
/// (nested-runtime invariant).
pub fn run_focused(focus: Focus) -> Result<()> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths)?;
    let mut args = resolved_args(&config, &paths, ActiveTab::Home);
    args.focus = Some(focus);
    let rt = build_dashboard_runtime()?;
    rt.block_on(run_async(config, paths, args, None, false))
}

/// Entry point for interactive `rocm chat`. Opens the unified dashboard with the
/// Chat tab focused. Thin wrapper over the same runtime/`run_async` path as
/// [`run`]; no replay/demo, embedded daemon as usual. `inference` carries the
/// `--temperature`/`--top-p`/`--max-tokens` CLI flags, which override any
/// values configured under `[dashboard.tui]`. `launcher_hosted` is the same
/// seam `run` takes — see its own doc comment.
pub fn run_chat(
    chat_mock: bool,
    inference: ChatInferenceParams,
    launcher_hosted: bool,
) -> Result<()> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths)?;
    // See `run`: resolve args (incl. the keyring lookup) before the runtime so the
    // secure-store `zbus::blocking` path never runs on a runtime worker thread.
    let mut args = resolved_args(&config, &paths, ActiveTab::Chat);
    args.launcher_hosted = launcher_hosted;
    // CLI flags win over the persisted `[dashboard.tui]` chat_* values.
    if let Some(t) = inference.temperature {
        args.chat_temperature = Some(t);
    }
    if let Some(p) = inference.top_p {
        args.chat_top_p = Some(p);
    }
    if let Some(m) = inference.max_tokens {
        args.chat_max_tokens = Some(m);
    }
    let rt = build_dashboard_runtime()?;
    rt.block_on(run_async(config, paths, args, None, chat_mock))
}

/// CLI arguments for `rocm bench load`.
pub struct BenchLoadArgs {
    pub endpoint: String,
    pub model: Option<String>,
    pub concurrency: Vec<u32>,
    pub isl: u32,
    pub osl: u32,
    pub requests: u32,
    pub out: Option<std::path::PathBuf>,
    pub auto_ramp: bool,
}

/// Default `--out` path for `rocm bench load`: the same file the telemetry
/// daemon tails by default (`DashboardDaemonConfig::bench_results_dir`), so a
/// plain CLI run populates the dashboard's Bench panel without any config
/// edits. Extracted as a pure function of `AppPaths` for testability.
fn default_bench_csv_path(paths: &AppPaths) -> std::path::PathBuf {
    paths.data_dir.join("bench").join("results.csv")
}

fn ensure_bench_csv_parent(csv_path: &std::path::Path) -> Result<()> {
    if let Some(parent) = csv_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating bench output dir {}", parent.display()))?;
    }
    Ok(())
}

/// Entry point for `rocm bench load`.
///
/// Runs a concurrency sweep against a local http:// endpoint and appends one
/// aggregate CSV row per concurrency level. Output defaults to the daemon's
/// tailed `<data_dir>/bench/results.csv` unless `--out` is specified explicitly.
pub fn run_bench(a: BenchLoadArgs) -> Result<()> {
    use rocm_dash_daemon::bench_load::{LoadSpec, run_and_append_csv, run_auto_ramp, v1_base};

    let BenchLoadArgs {
        endpoint,
        model,
        concurrency,
        isl,
        osl,
        requests,
        out,
        auto_ramp,
    } = a;

    // Reject https:// — no TLS backend compiled in for the load generator.
    // Compare on the lowercased scheme so HTTPS:// is also caught.
    if endpoint.to_lowercase().starts_with("https://") {
        anyhow::bail!(
            "rocm bench load supports http:// endpoints only (no TLS backend compiled in)"
        );
    }

    // Normalise once, here, so the model probe and the load generator agree on
    // where the API root is. They used to disagree — the probe appended
    // `/v1/models` while the generator appended `/chat/completions` — so
    // whichever form the user supplied, one of the two 404'd.
    let endpoint = v1_base(&endpoint);

    // Resolve the model: use the provided value or probe GET {endpoint}/models.
    //
    // First-listed, not the served-model preference `rocm_dash_tui::llm::pick_served_model`
    // applies for the chat tab's managed endpoints: `--endpoint` is a URL the user
    // named, so nothing records what it was launched with and there is no model to
    // prefer. `--model` is the explicit override when the first listed is wrong.
    let model = if let Some(m) = model {
        m
    } else {
        let models_url = format!("{endpoint}/models");
        let resp = ureq::get(&models_url)
            .timeout(std::time::Duration::from_secs(5))
            .call()
            .with_context(|| format!("fetching {models_url} to detect the default model"))?;
        let body: serde_json::Value = resp
            .into_json()
            .with_context(|| format!("parsing the {models_url} response"))?;
        rocm_dash_tui::llm::pick_first_model(&body)
            .with_context(|| format!("no model found at {models_url} - pass --model explicitly"))?
    };

    // Resolve the output path: default to the same `<data_dir>/bench/results.csv`
    // file the daemon tails. Rows are appended, matching the `CsvBenchTailer`
    // semantics. Create parents for explicit and default paths alike.
    let csv_path = match out {
        Some(path) => path,
        None => default_bench_csv_path(&AppPaths::discover()?),
    };
    ensure_bench_csv_parent(&csv_path)?;

    let spec = LoadSpec {
        endpoint: endpoint.clone(),
        model: model.clone(),
        input_len: isl,
        output_len: osl,
        requests,
    };

    println!("mode: raw serving throughput (synthetic prompts) - not agent-workload.");
    if auto_ramp {
        println!(
            "endpoint={endpoint} model={model} mode=auto-ramp isl={isl} osl={osl} requests={requests}"
        );
    } else {
        println!(
            "endpoint={endpoint} model={model} concurrency={} isl={isl} osl={osl} requests={requests}",
            concurrency
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }

    let rt = build_dashboard_runtime()?;
    let reports = if auto_ramp {
        rt.block_on(run_auto_ramp(&spec, &csv_path))
            .context("running bench auto-ramp")?
    } else {
        rt.block_on(run_and_append_csv(&spec, &concurrency, &csv_path))
            .context("running bench load sweep")?
    };

    for report in &reports {
        let row = &report.row;
        let conc = row
            .concurrency
            .map_or_else(|| "-".to_string(), |v| v.to_string());
        let gen_tps = row
            .gen_tps
            .map_or_else(|| "-".to_string(), |v| format!("{v:.1}"));
        let prompt_tps = row
            .prompt_tps
            .map_or_else(|| "-".to_string(), |v| format!("{v:.1}"));
        let wall = row
            .wall_s
            .map_or_else(|| "-".to_string(), |v| format!("{v:.2}"));
        let n = row
            .n_requests
            .map_or_else(|| "-".to_string(), |v| v.to_string());
        println!(
            "cell={} concurrency={conc} gen_tps={gen_tps} prompt_tps={prompt_tps} wall={wall}s n={n}",
            row.cell
        );
        // Name the failures. A cell that measured nothing used to print the same
        // dashes as an idle one, leaving the user no way to tell a broken
        // endpoint from a slow model.
        if report.failed > 0 {
            let reason = report
                .first_error
                .as_deref()
                .unwrap_or("no reason recorded");
            eprintln!(
                "warning: {}/{} requests failed in {} - first failure: {reason}",
                report.failed, report.attempted, row.cell
            );
        }
        // `engine` is a rollup key, so rows this file already holds for the cell
        // without one — written before the column was populated, or by a run
        // whose /metrics was unreachable — do not group with the rows written
        // now. N trials become two smaller groups and the Bench panel has no
        // `engine` column to explain it, so the run has to say so itself. The
        // sweep raises this at most once, so it prints once per run.
        if let Some(notice) = &report.engine_split {
            eprintln!(
                "warning: {} already has rows for {} with a blank engine column; `engine` is a rollup key, so those trials group separately from this run's engine=vllm rows",
                notice.path, notice.cell
            );
            eprintln!(
                "hint: rotate or move that file if you are comparing trials across the change"
            );
        }
    }
    println!(
        "note: local saturation smoke-test - client-measured throughput, not an official ROCm/AMD benchmark."
    );
    println!("wrote {} row(s) to {}", reports.len(), csv_path.display());

    // Nothing measured anywhere is a failed benchmark, not a clean run. Exiting 0
    // here is what let a wrong request path look like a successful empty result.
    // The emptiness guard matters: `all` is vacuously true for no cells at all,
    // which would report "every request failed" for a run that sent none.
    if !reports.is_empty() && reports.iter().all(|report| report.succeeded == 0) {
        let reason = reports
            .iter()
            .find_map(|report| report.first_error.as_deref())
            .unwrap_or("no reason recorded");
        anyhow::bail!(
            "every benchmark request failed against {endpoint} - first failure: {reason}"
        );
    }

    Ok(())
}

/// Entry point for `rocm bootstrap setup`. Routes to the same focused Setup host
/// as the launcher's "Set up this system" row — the first-run onboarding wizard
/// (install ROCm SDK / adopt an existing folder), with no daemon or tab shell.
pub fn run_bootstrap() -> Result<()> {
    run_focused(bootstrap_focus())
}

/// The focused flow `rocm bootstrap setup` routes to — the onboarding host,
/// identical to the launcher's "Set up this system".
const fn bootstrap_focus() -> Focus {
    Focus::Setup
}

async fn run_async(
    config: RocmCliConfig,
    paths: AppPaths,
    mut args: ResolvedArgs,
    replay: Option<PathBuf>,
    chat_mock: bool,
) -> Result<()> {
    // `args` is built by the synchronous caller (`run`/`run_chat`) so the keyring
    // lookup inside `resolved_args` never runs on a runtime worker thread (it uses
    // `zbus::blocking`, which would otherwise panic: runtime-within-a-runtime).
    args.replay = replay.clone();
    args.chat_mock = chat_mock;
    // Inject the bin-side tool-execution seam for a live dash only. Demo/replay
    // and the offline chat mock keep `tool_executor = None` and behave as today.
    if !chat_mock && replay.is_none() {
        let executor: rocm_dash_tui::tool_exec::SharedRocmToolExecutor =
            std::sync::Arc::new(crate::dash_seam::BinToolExecutor::new(paths.clone()));
        args.tool_executor = Some(executor);
    }
    // A live daemon is only needed for a connected full dashboard; replay/demo
    // feeds events straight into the TUI, and a focused host draws no telemetry
    // and streams its own job via the job-bridge — both skip the embedded daemon.
    let keeper = if should_spawn_daemon(&args) {
        crate::dash_daemon::spawn_keeper(&args.connect, &config, &paths).await
    } else {
        None
    };

    // A signal or a typed Ctrl-C ends the process inside the TUI, so the
    // report after `run` below never runs on those exits; this prints it from
    // there instead. Dropped as soon as `run` returns, so after that only the
    // report below is printed -- except for a signal that resolved in the
    // instant before `run` cancelled its watcher (see `set_pre_exit_hook` in
    // rocm-dash-tui's `app/terminal.rs`), which can print it once more.
    let report_on_forced_exit = keeper
        .as_ref()
        .map(|keeper| crate::dash_daemon::report_on_forced_exit(keeper, paths.client_log_dir()));
    let result = rocm_dash_tui::app::run(args)
        .await
        .map_err(|e| anyhow::anyhow!(e.to_string()));
    drop(report_on_forced_exit);

    // Stop this dashboard's keeper before the runtime goes. If it owned the
    // daemon, that removes the daemon's socket so another open dashboard can
    // take over; if it did not, the owner's socket is left alone.
    if let Some(keeper) = keeper
        && let Some(failure) = crate::dash_daemon::stop_keeper(keeper).await
    {
        // The TUI has left the alternate screen by now, so this lands on the
        // terminal instead of inside the dashboard.
        eprintln!(
            "{}",
            crate::dash_daemon::failure_report(&failure, &paths.client_log_dir())
        );
    }
    result
}

/// Whether `run_async` should run the embedded telemetry daemon's keeper: only for
/// a live, non-replay FULL dashboard. A focused host (`args.focus.is_some()`)
/// draws no telemetry and streams its own job via the job-bridge, so it needs no
/// daemon — and must not re-surface the socket-crash class for a flow that never
/// uses it. Replay/demo (`args.replay.is_some()`) feeds events straight in.
/// Pure predicate → unit-testable. Call after `args.replay` is set in `run_async`.
const fn should_spawn_daemon(args: &ResolvedArgs) -> bool {
    args.replay.is_none() && args.focus.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect(installed: bool, managed_env: Option<bool>) -> rocm_engine_protocol::DetectResponse {
        let mut v = serde_json::json!({
            "installed": installed, "env_id": null, "python_version": null,
            "torch_version": null, "transformers_version": null,
            "available_devices": [], "notes": [],
            "capabilities": {"cpu": false, "rocm_gpu": false, "openai_compatible": true,
                "tool_calling": false, "quantized_models": "", "reasoning_parser": false}
        });
        if let Some(m) = managed_env {
            v["managed_env"] = m.into();
        }
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn managed_installed_verdict_follows_detect_result() {
        assert_eq!(
            managed_installed_from_detect(Some(&detect(true, Some(true)))),
            Some(true)
        );
        assert_eq!(
            managed_installed_from_detect(Some(&detect(true, Some(false)))),
            Some(false)
        );
        // Legacy response without the ownership field proves nothing managed.
        assert_eq!(
            managed_installed_from_detect(Some(&detect(true, None))),
            Some(false)
        );
        assert_eq!(
            managed_installed_from_detect(Some(&detect(false, Some(true)))),
            Some(false)
        );
        // A failed Detect is unknown, never "not installed".
        assert_eq!(managed_installed_from_detect(None), None);
    }

    #[test]
    fn lemonade_discovery_defaults_and_overrides_reach_daemon() {
        let default = runner_options(&RocmCliConfig::default(), &paths(), false);
        assert!(default.enable_lemonade);
        assert_eq!(default.lemonade_host, "127.0.0.1");
        assert_eq!(default.lemonade_port, 13305);
        let config: RocmCliConfig = serde_json::from_str(
            r#"{
            "dashboard": {"daemon": {"enable_lemonade": false,
                "lemonade_host": "localhost", "lemonade_port": 14567}}
        }"#,
        )
        .unwrap();
        let overridden = runner_options(&config, &paths(), false);
        assert!(!overridden.enable_lemonade);
        assert_eq!(overridden.lemonade_host, "localhost");
        assert_eq!(overridden.lemonade_port, 14567);
        assert_eq!(overridden.services_dir, Some(paths().services_dir()));
    }

    fn cfg() -> RocmCliConfig {
        RocmCliConfig::default()
    }

    fn paths() -> AppPaths {
        AppPaths {
            config_dir: PathBuf::from("/tmp/rocm-cfg"),
            data_dir: PathBuf::from("/tmp/rocm-data"),
            cache_dir: PathBuf::from("/tmp/rocm-cache"),
        }
    }

    /// `resolved_args` always injects a probe (issue #145's live-read fix);
    /// read it now for the assertions below, the same way `AppState` would at
    /// the moment it actually needs an answer.
    fn probe_snapshot(args: &ResolvedArgs) -> ManagedRegistrySnapshot {
        args.managed_registry_probe
            .as_ref()
            .expect("resolved_args always injects a live registry probe")
            .snapshot()
    }

    /// The services overlay renders only live instances, so the count of
    /// records that are no longer running has to be adapted by the bin like
    /// `model_recipes` / `runtimes` / `automations` are.
    ///
    /// This is also the only test here that pins that the count is read off
    /// `services_dir()` at all — its sibling
    /// [`resolved_args_does_not_refresh_liveness_so_a_stale_running_record_is_missed`]
    /// asserts 0 and so still passes against an empty registry. Keep both.
    #[test]
    fn resolved_args_counts_records_that_are_no_longer_running() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "past-attempts-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("dead.json"),
            br#"{"service_id":"svc-dead","engine":"vllm","port":8000,"status":"failed","created_at_unix_ms":1}"#,
        )
        .unwrap();
        std::fs::write(
            p.services_dir().join("live.json"),
            br#"{"service_id":"svc-live","engine":"vllm","port":8001,"status":"running","created_at_unix_ms":2}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert_eq!(args.services_past_attempts, 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Pins the divergence documented on [`services_past_attempts`]: this count
    /// is a raw status read, so a crashed server whose record still says
    /// `running` is NOT counted here, while `rocm services list --all` refreshes
    /// liveness, demotes it to `stopped` and does count it.
    ///
    /// Witnessed rather than left implicit because the overlay's note sends the
    /// user to that very command, so the two surfaces can disagree in front of
    /// them. The record below is stale by construction: its status still says
    /// `running`, and there is no process or listener behind it. That status
    /// string is the whole of what decides the count — this path never consults
    /// a pid and never probes the port, and the on-disk view it deserializes
    /// into (`rocm_dash_daemon::registry::ServiceRecord`) does carry pid fields
    /// now, for the daemon's process attribution. Discovery on this path derives
    /// ancestry roots from them too, but the count asserted here comes from the
    /// record's status string alone and never reads a pid. Asserting 0 is asserting that no refresh happens on this path —
    /// if someone later adds one, this test fails and they are pointed at the
    /// doc comment explaining the trade-off rather than silently flipping a
    /// launch-time read into network I/O.
    ///
    /// Asserting 0 would also hold if the registry were never read, so this test
    /// does not on its own show that any record reached the count;
    /// [`resolved_args_counts_records_that_are_no_longer_running`] is what pins
    /// that. Keep the two together.
    #[test]
    fn resolved_args_does_not_refresh_liveness_so_a_stale_running_record_is_missed() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "past-attempts-stale-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        // A crashed server as this path can see one: the status string was never
        // rewritten, so it still says `running`.
        std::fs::write(
            p.services_dir().join("stale.json"),
            br#"{"service_id":"svc-crashed","engine":"vllm","port":8002,"status":"running","created_at_unix_ms":3}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert_eq!(
            args.services_past_attempts, 0,
            "the overlay count is a raw status snapshot; refreshing it here \
             would put per-service endpoint probes on the dashboard launch path"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Paired with `has_live_instance_trusts_a_live_registry_read_before_first_real_snapshot_lands`
    /// (`rocm-dash-tui`, `app::mod` tests), which proves the quit-confirm gate
    /// consults the registry read before trusting an empty `instances` map —
    /// this is the half that proves the bin side actually reads something off
    /// the registry rather than always returning `false`.
    #[test]
    fn resolved_args_reports_a_live_managed_service_at_startup() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "startup-live-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("live.json"),
            br#"{"service_id":"svc-live","engine":"vllm","port":8001,"status":"running","created_at_unix_ms":2}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(probe_snapshot(&args).has_live_service);
        assert_eq!(
            probe_snapshot(&args).managed_ids,
            std::collections::HashSet::from(["svc-live".to_string()]),
            "the live record's id must be reachable via `rocm services stop`"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Proves the injected probe re-reads the registry on every `snapshot()`
    /// call rather than caching the state it saw when `resolved_args` built
    /// it. Every other `resolved_args_*` registry test writes its record(s)
    /// *before* calling `resolved_args` and never mutates afterward, so a
    /// probe that cached its first read would also pass every one of them —
    /// this is the one that would actually catch that regression.
    #[test]
    fn live_registry_probe_reflects_a_record_written_after_resolved_args_was_built() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "reread-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();

        // Built against an empty services dir: nothing live yet.
        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(!probe_snapshot(&args).has_live_service);

        // Write a running record *after* `args` was built, with no call back
        // into `resolved_args`. A cached probe would still report `false` here.
        let record_path = p.services_dir().join("live.json");
        std::fs::write(
            &record_path,
            br#"{"service_id":"svc-live","engine":"vllm","port":8001,"status":"running","created_at_unix_ms":2}"#,
        )
        .unwrap();
        assert!(
            probe_snapshot(&args).has_live_service,
            "the probe must re-read the registry, not cache the state it saw at build time"
        );

        // Remove it again: the probe must flip back, not latch on the first
        // `true` it ever saw.
        std::fs::remove_file(&record_path).unwrap();
        assert!(
            !probe_snapshot(&args).has_live_service,
            "the probe must reflect the current registry state, not a one-shot snapshot"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Windows has no daemon, so the dashboard's instance list comes from the
    /// probe's `instances` (see `AppState::push_host_gpu_snapshot`). A ready
    /// Lemonade record must come through with its model and port; a stopped
    /// record and one with no bound port must not.
    #[test]
    fn live_registry_probe_carries_the_live_managed_instances() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "probe-instances-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("ready.json"),
            br#"{"service_id":"lemonade-qwen","engine":"lemonade","model_ref":"Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M","port":11436,"status":"ready","created_at_unix_ms":3}"#,
        )
        .unwrap();
        std::fs::write(
            p.services_dir().join("stopped.json"),
            br#"{"service_id":"lemonade-old","engine":"lemonade","model_ref":"Qwen/Qwen2.5-1.5B-Instruct","port":11435,"status":"stopped","created_at_unix_ms":2}"#,
        )
        .unwrap();
        std::fs::write(
            p.services_dir().join("unbound.json"),
            br#"{"service_id":"lemonade-unbound","engine":"lemonade","port":0,"status":"ready","created_at_unix_ms":1}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        let instances = probe_snapshot(&args).instances;
        assert_eq!(
            instances.len(),
            1,
            "only the live, bound record: {instances:?}"
        );
        let inst = &instances[0];
        assert_eq!(inst.container_id, "lemonade-qwen");
        assert_eq!(inst.model_name, "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M");
        assert_eq!(inst.port, Some(11436));
        assert_eq!(inst.status, rocm_dash_core::metrics::InstanceStatus::Ready);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Paired with `resolved_args_reports_no_live_managed_service_when_none_are_ready_or_running`:
    /// `managed_ids` and `has_live_service` (`ManagedRegistrySnapshot`) are two
    /// different questions over the same live read (liveness vs. reachability), so a record
    /// that is not live can still be a managed id — `discover_managed_services`
    /// only drops a record for a bad status or an unbound port, not for being
    /// `starting`/`recovering`.
    #[test]
    fn resolved_args_managed_ids_includes_a_starting_record() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "managed-ids-starting-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("starting.json"),
            br#"{"service_id":"svc-starting","engine":"vllm","port":8003,"status":"starting","created_at_unix_ms":4}"#,
        )
        .unwrap();
        std::fs::write(
            p.services_dir().join("dead.json"),
            br#"{"service_id":"svc-dead","engine":"vllm","port":8000,"status":"failed","created_at_unix_ms":1}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(!probe_snapshot(&args).has_live_service);
        assert_eq!(
            probe_snapshot(&args).managed_ids,
            std::collections::HashSet::from(["svc-starting".to_string()]),
            "a starting (not yet live) record is still this host's to stop; a \
             failed one is not a scrape target and must not appear"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Isolated `ready`-only fixture: the sibling test above
    /// (`resolved_args_reports_a_live_managed_service_at_startup`) writes only
    /// a `running` record, so nothing there actually exercises the `"ready"`
    /// status on its own (mapped to `InstanceStatus::Ready`, hence
    /// `is_serving()`, by `registry.rs`'s `instance_status_for_record` —
    /// `LiveManagedRegistryProbe::snapshot` now delegates to that via
    /// `discover_managed_services` rather than matching the string itself) —
    /// a mutation breaking that one status would still pass that sibling test
    /// via the `running` record.
    #[test]
    fn resolved_args_reports_a_ready_managed_service_at_startup() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "startup-live-ready-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("ready.json"),
            br#"{"service_id":"svc-ready","engine":"vllm","port":8005,"status":"ready","created_at_unix_ms":7}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(probe_snapshot(&args).has_live_service);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A `ready`/`running` record with no bound port never becomes a live
    /// `Instance` in the authoritative view either (`discovered_from_record`'s
    /// own `port == 0` exclusion, `registry.rs`), so it must not count here —
    /// otherwise this startup read would diverge from, rather than merely
    /// precede, the real snapshot it stands in for.
    #[test]
    fn resolved_args_does_not_count_a_record_with_no_bound_port() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "startup-live-noport-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("unbound.json"),
            br#"{"service_id":"svc-unbound","engine":"vllm","port":0,"status":"ready","created_at_unix_ms":6}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(!probe_snapshot(&args).has_live_service);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// `starting`/`recovering` records exist on disk but neither counts as
    /// "actively serving" here — matching `Instance::status.is_serving()`
    /// (`Ready`/`Running` only) rather than the broader `is_scrapeable_status`
    /// set `managed_service_is_live` (`apps/rocm/src/main.rs`) uses.
    #[test]
    fn resolved_args_reports_no_live_managed_service_when_none_are_ready_or_running() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "startup-live-none-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("starting.json"),
            br#"{"service_id":"svc-starting","engine":"vllm","port":8003,"status":"starting","created_at_unix_ms":4}"#,
        )
        .unwrap();
        std::fs::write(
            p.services_dir().join("dead.json"),
            br#"{"service_id":"svc-dead","engine":"vllm","port":8000,"status":"failed","created_at_unix_ms":1}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(!probe_snapshot(&args).has_live_service);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A `running` record still carrying a recognized `startup_phase`
    /// (`downloading`/`loading`/`warmup`) is the supervisor's own cold-start
    /// window — it flips the record to `running` before it starts polling
    /// `startup_phase` from the serve log (`registry.rs::instance_status_for_record`'s
    /// own doc comment). That record is `Starting`, not serving, in the
    /// authoritative live view, so it must not count here either — matching
    /// `is_serving()` exactly, not just the bare status string.
    #[test]
    fn resolved_args_does_not_count_a_running_record_still_in_a_startup_phase() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("dash")
            .join(format!(
                "startup-live-phase-{}-{}",
                std::process::id(),
                rocm_core::unix_time_millis()
            ));
        let p = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        std::fs::create_dir_all(p.services_dir()).unwrap();
        std::fs::write(
            p.services_dir().join("loading.json"),
            br#"{"service_id":"svc-loading","engine":"vllm","port":8004,"status":"running","startup_phase":"loading","created_at_unix_ms":5}"#,
        )
        .unwrap();

        let args = resolved_args(&cfg(), &p, ActiveTab::Home);
        assert!(!probe_snapshot(&args).has_live_service);

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A private scratch directory under `target/`, matching the convention the
    /// bench-parent test below already uses (no `tempfile` dev-dependency in
    /// this crate). Named per test so parallel tests cannot collide.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("{name}-{}", crate::test_support::unique_suffix()));
        std::fs::remove_dir_all(&dir).ok();
        dir
    }

    #[test]
    fn scratch_dir_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| scratch_dir("same-label"));
    }

    /// `AppPaths` rooted at a real directory, so the clock file's presence can
    /// actually be varied (the shared [`paths`] fixture points at `/tmp`).
    fn paths_at(root: &Path) -> AppPaths {
        AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        }
    }

    /// In-memory `tracing` sink.
    #[derive(Clone, Default)]
    struct LogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl LogCapture {
        fn contents(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    impl std::io::Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl tracing_subscriber::fmt::MakeWriter<'_> for LogCapture {
        type Writer = Self;

        fn make_writer(&self) -> Self::Writer {
            self.clone()
        }
    }

    /// Run `f` under a capturing `tracing` subscriber and return what it wrote.
    ///
    /// `with_default` installs the subscriber for this thread only, so a
    /// concurrently-running test in the same binary neither sees these records
    /// nor leaks its own into them.
    fn captured_logs(f: impl FnOnce()) -> String {
        let capture = LogCapture::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(capture.clone())
            .with_ansi(false)
            .finish();
        tracing::subscriber::with_default(subscriber, f);
        capture.contents()
    }

    /// The clock seam is state-based, so it is live in every build, not only
    /// under the harness. A stray file in a real data dir therefore moves the
    /// dashboard off wall time — not just in the timestamps on screen but in
    /// throughput, latency averages, freshness and the session records written
    /// to disk. Finding one must say so, naming the file, or a user has no way
    /// to explain the numbers they are shown.
    #[test]
    fn dash_test_clock_offset_path_warns_when_the_file_is_present() {
        let root = scratch_dir("dash-clock-warn");
        let p = paths_at(&root);
        std::fs::create_dir_all(p.telemetry_state_dir()).unwrap();
        let clock = p.dash_test_clock_file();
        std::fs::write(&clock, "0").unwrap();

        let mut resolved = None;
        let logs = captured_logs(|| resolved = dash_test_clock_offset_path(&p));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(resolved, Some(clock.clone()));
        assert!(logs.contains("WARN"), "expected a WARN record, got: {logs}");
        assert!(
            logs.contains(&clock.display().to_string()),
            "the warning must name the offending file, got: {logs}"
        );
    }

    /// The overwhelmingly common case — no file, wall time — must stay silent.
    /// A warning on every launch would be noise, and would drain the signal out
    /// of the one above.
    #[test]
    fn dash_test_clock_offset_path_is_silent_when_the_file_is_absent() {
        let root = scratch_dir("dash-clock-silent");
        let p = paths_at(&root);
        std::fs::create_dir_all(p.telemetry_state_dir()).unwrap();

        let mut resolved = Some(PathBuf::new());
        let logs = captured_logs(|| resolved = dash_test_clock_offset_path(&p));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(resolved, None, "an absent file must resolve to wall time");
        assert!(
            logs.is_empty(),
            "a wall-time launch must log nothing, got: {logs}"
        );
    }

    #[test]
    fn runner_options_wires_services_dir_to_registry() {
        let p = paths();
        let opts = runner_options(&cfg(), &p, false);
        // The serve→dashboard wire: daemon reads the managed-service registry.
        assert_eq!(opts.services_dir, Some(p.services_dir()));
        assert_eq!(opts.persist_dir, Some(p.telemetry_state_dir()));
        assert!(!opts.enable_docker);
    }

    /// EAI-7359 regression: the embedded daemon (`dash_daemon::spawn_keeper`)
    /// always calls `runner_options(.., enable_docker=false)`, so the vLLM
    /// Prometheus scraper must NOT be gated on `enable_docker` — otherwise it
    /// is permanently dead in the common no-Docker / managed-vLLM case even
    /// though `vllm_prom.rs` has zero Docker dependency (plain HTTP GET).
    /// The scrape stays on by default; `disable_vllm_metrics` is the internal
    /// gate that would turn it off, but it is not currently wired to any CLI
    /// flag or config field, so today it is always `false`.
    #[test]
    fn runner_options_keeps_vllm_metrics_enabled_without_docker() {
        let p = paths();
        let opts = runner_options(&cfg(), &p, false);
        assert!(!opts.enable_docker);
        assert!(
            !opts.disable_vllm_metrics,
            "vLLM metrics must stay on by default even when Docker discovery is off"
        );
    }

    #[test]
    fn runner_options_never_skips_the_device_preflight() {
        let p = paths();
        let opts = runner_options(&cfg(), &p, false);
        assert!(!opts.amd_smi_skip_device_preflight);
    }

    /// Without a simulated host root the host-root view of `/dev/kfd` is the
    /// real device, so the pre-flight is the single check it always was. A
    /// build with `e2e-test-hooks` would honour a root set in the test
    /// environment, so only the release configuration is pinned here.
    #[cfg(not(feature = "e2e-test-hooks"))]
    #[test]
    fn runner_options_points_the_kfd_preflight_at_the_real_device() {
        let p = paths();
        let opts = runner_options(&cfg(), &p, false);
        assert_eq!(
            opts.amd_smi_host_kfd_device,
            std::path::PathBuf::from("/dev/kfd")
        );
    }

    /// Truth-tables the WSL gate as a pure function, independent of the test
    /// host's actual environment: a regression back to the un-gated
    /// `has_usable_amd_gpu()` would flip the `(false, true)` bare-metal case
    /// to `true`, since the fail-open verdict fires on any unprobeable
    /// platform, not just WSL.
    ///
    /// This pins the helper's body only. The call site's binding — that
    /// `runner_options` passes `is_wsl_host()` itself rather than a literal —
    /// is not pinned by any test: on an ordinary CI host with no usable GPU,
    /// `has_usable_amd_gpu()` is already `false`, so a mutant literal `true`
    /// there is indistinguishable from the real call from this crate's tests.
    #[test]
    fn gpu_reachable_for_preflight_only_substitutes_on_wsl() {
        assert!(!gpu_reachable_for_preflight(false, true));
        assert!(!gpu_reachable_for_preflight(false, false));
        assert!(!gpu_reachable_for_preflight(true, false));
        assert!(gpu_reachable_for_preflight(true, true));
    }

    #[test]
    fn runner_options_derives_default_bench_csv_from_current_paths() {
        let p = paths();
        let opts = runner_options(&cfg(), &p, false);
        assert_eq!(opts.bench_csv, Some(default_bench_csv_path(&p)));
    }

    #[test]
    fn runner_options_preserves_explicit_bench_csv_override() {
        let p = paths();
        let mut config = cfg();
        let explicit = PathBuf::from("/var/rocm/custom-bench.csv");
        config.dashboard.daemon.bench_results_dir = Some(explicit.clone());

        let opts = runner_options(&config, &p, false);
        assert_eq!(opts.bench_csv, Some(explicit));
    }

    #[test]
    fn ensure_bench_csv_parent_creates_explicit_output_directory() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("bench-parent-test-{}", std::process::id()));
        let csv = root.join("nested").join("results.csv");

        ensure_bench_csv_parent(&csv).unwrap();
        assert!(csv.parent().unwrap().is_dir());

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn demo_session_path_is_private_and_unique() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-demo-test-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let p = AppPaths {
            config_dir: root.join("cfg"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };

        let path = demo_session_path(&p).expect("demo session path");

        // Under the per-user data dir, never the shared temp dir with a fixed name.
        assert!(
            path.starts_with(p.data_dir.join("demo")),
            "demo file must live under the data dir: {}",
            path.display()
        );
        assert_ne!(
            path.file_name().and_then(|n| n.to_str()),
            Some("rocm-dash-demo.ndjson"),
            "demo file name must not be the old predictable shared-temp name"
        );

        // The generated file is created private to the owner.
        rocm_dash_daemon::demo::generate_file(
            &rocm_dash_daemon::demo::DemoOptions::default(),
            &path,
        )
        .expect("generate demo session");
        assert!(path.exists(), "demo session file should exist");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600, "demo session file must be 0o600");
            let dir_mode = std::fs::metadata(p.data_dir.join("demo"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700, "demo dir must be 0o700");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bootstrap_routes_to_focused_setup() {
        // `rocm bootstrap setup` must route to the same focused Setup host as the
        // launcher's "Set up this system" row (onboarding, no daemon/tab shell).
        assert_eq!(bootstrap_focus(), Focus::Setup);
    }

    #[test]
    fn launcher_route_maps_every_choice() {
        // Set up / Serve / Diagnose run in place; Chat / Open-dashboard escalate.
        assert_eq!(
            launcher_route(LauncherChoice::SetUp),
            LauncherRoute::Focused(Focus::Setup)
        );
        assert_eq!(
            launcher_route(LauncherChoice::Serve),
            LauncherRoute::Focused(Focus::Serve)
        );
        assert_eq!(
            launcher_route(LauncherChoice::Diagnose),
            LauncherRoute::Focused(Focus::Examine),
        );
        assert_eq!(launcher_route(LauncherChoice::Chat), LauncherRoute::Chat);
        assert_eq!(
            launcher_route(LauncherChoice::OpenDashboard),
            LauncherRoute::Dashboard
        );
    }

    #[test]
    fn launcher_route_hosts_session_is_true_only_for_the_two_escalations() {
        // `launcher_hosted` must be derived from the route
        // (`launcher_route_hosts_session`), not a bare `true`/`false` literal
        // written by hand at each escalation arm: a literal can be flipped
        // without any other test failing, while deriving it from the route
        // ties the value to what actually hosts the session, so a future
        // route added by copying the nearest example can't silently carry
        // the wrong value.
        assert!(launcher_route_hosts_session(&LauncherRoute::Chat));
        assert!(launcher_route_hosts_session(&LauncherRoute::Dashboard));
        for focus in [Focus::Setup, Focus::Serve, Focus::Examine] {
            assert!(!launcher_route_hosts_session(&LauncherRoute::Focused(
                focus
            )));
        }
    }

    #[test]
    fn resolved_args_default_has_no_focus() {
        // Normal `rocm dash` / `rocm chat` are NOT focused hosts.
        let args = resolved_args(&cfg(), &paths(), ActiveTab::Home);
        assert!(args.focus.is_none());
    }

    #[test]
    fn focused_and_replay_suppress_the_embedded_daemon() {
        // Full live dash → spawn the embedded daemon.
        let mut args = resolved_args(&cfg(), &paths(), ActiveTab::Home);
        assert!(should_spawn_daemon(&args), "full dash spawns the daemon");
        // Focused host → never spawn a daemon (avoids the socket-crash class).
        args.focus = Some(Focus::Examine);
        assert!(!should_spawn_daemon(&args), "focused host: no daemon");
        // Replay also suppresses it.
        args.focus = None;
        args.replay = Some(PathBuf::from("/tmp/x.ndjson"));
        assert!(!should_spawn_daemon(&args), "replay: no daemon");
    }

    #[test]
    fn resolved_args_take_connect_and_theme_from_config() {
        let c = cfg();
        let args = resolved_args(&c, &paths(), ActiveTab::Home);
        assert_eq!(args.connect, c.dashboard.tui.connect);
        assert_eq!(args.theme, c.dashboard.tui.theme);
        assert!(!args.chat_mock);
        assert!(args.replay.is_none());
        // The serve-wizard recipe picker is fed from the built-in recipes.
        assert!(
            !args.model_recipes.is_empty(),
            "built-in model recipes flow through to the wizard"
        );
    }

    #[test]
    fn model_recipe_summaries_carry_id_and_engine() {
        let records = builtin_model_recipes();
        let summaries = model_recipe_summaries_on(false, None);
        assert!(!summaries.is_empty());
        assert_eq!(summaries.len(), records.len(), "no recipes dropped");
        // Every summary has a non-empty canonical id (the serve argv target).
        assert!(summaries.iter().all(|s| !s.id.is_empty()));
        // The preferred engine is actually plumbed (not zeroed) — at least one
        // recipe declares one, and the first summary mirrors its record.
        assert!(
            summaries.iter().any(|s| s.preferred_engine.is_some()),
            "preferred_engine forwarded"
        );
        let first = &records[0];
        let first_summary = &summaries[0];
        assert_eq!(first_summary.id, first.canonical_model_id);
        assert_eq!(first_summary.aliases, first.aliases);
        assert_eq!(first_summary.task, first.task);
        assert_eq!(
            first_summary.preferred_engine.as_ref(),
            first.preferred_engines.first()
        );
    }

    /// Exactly which recipes the picker marks on native Windows.
    ///
    /// Named rather than counted on purpose. The tempting shortcut — mark
    /// anything whose engines mention vLLM — would condemn the 36 `aim, vllm`
    /// recipes too, and a bare count or an `any()` would not notice. Both lists
    /// are asserted, so over-marking fails as loudly as under-marking.
    #[test]
    fn native_windows_marks_the_vllm_only_recipes_and_no_others() {
        let summaries = model_recipe_summaries_on(true, None);
        let marked: Vec<&str> = summaries
            .iter()
            .filter(|s| !s.is_available())
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(
            marked,
            vec![
                "Qwen/Qwen2.5-0.5B-Instruct",
                "Qwen/Qwen3.5-4B",
                "Qwen/Qwen3-32B-FP8",
                "zai-org/GLM-5-FP8",
                "meta-llama/Llama-3.2-3B-Instruct",
                "sshleifer/tiny-gpt2",
                "Qwen/Qwen3.6-27B",
                "google/gemma-4-31B-it",
            ],
            "only the recipes whose resolved engine is vLLM"
        );
        // The rest are servable, and the catalog is not silently shortened.
        assert_eq!(summaries.len(), builtin_model_recipes().len());
        for s in summaries.iter().filter(|s| s.is_available()) {
            assert_eq!(s.unavailable_reason, None, "{}", s.id);
        }
        // A recipe listing AIM first and vLLM second falls past both here and
        // lands on Lemonade, so it stays available — this is the case the
        // shortcut above gets wrong.
        let aim_then_vllm = summaries
            .iter()
            .find(|s| s.id == "meta-llama/Llama-3.3-70B-Instruct")
            .expect("an aim,vllm recipe");
        assert!(aim_then_vllm.is_available());
    }

    #[test]
    fn nothing_is_marked_where_every_engine_has_an_adapter() {
        let summaries = model_recipe_summaries_on(false, None);
        let marked: Vec<&str> = summaries
            .iter()
            .filter(|s| !s.is_available())
            .map(|s| s.id.as_str())
            .collect();
        assert!(marked.is_empty(), "nothing marked off Windows: {marked:?}");
    }

    /// A configured `default_engine` wins over every recipe preference in
    /// `select_serve_engine`, so on native Windows it condemns the whole
    /// catalog — and the picker has to say so rather than imply otherwise.
    #[test]
    fn a_configured_vllm_default_marks_every_recipe_on_native_windows() {
        let summaries = model_recipe_summaries_on(true, Some("vllm"));
        assert!(
            summaries.iter().all(|s| !s.is_available()),
            "a vLLM default rules out every recipe here"
        );
        assert!(
            model_recipe_summaries_on(true, Some("lemonade"))
                .iter()
                .all(ModelRecipeSummary::is_available),
            "a Lemonade default rules out none"
        );
    }

    #[test]
    fn the_engine_gate_names_vllm_and_aim_on_native_windows_only() {
        let gated = unavailable_engines_on(true);
        assert_eq!(
            gated.iter().map(|(e, _)| e.as_str()).collect::<Vec<_>>(),
            vec!["vllm", "aim"],
            "lemonade stays available, and `automatic` is not an engine"
        );
        for (engine, reason) in &gated {
            assert!(reason.contains("native Windows"), "{engine}: {reason}");
            assert!(reason.contains("WSL or Linux"), "{engine}: {reason}");
        }
        assert!(
            unavailable_engines_on(false).is_empty(),
            "every engine is available off Windows"
        );
    }

    /// The launcher front-door seam that regressed: a `ready` managed vLLM
    /// service recorded on disk must map into a live `Instance` (id, model,
    /// port, status) so bare `rocm` shows it instead of "Idle". Reads the same
    /// registry `rocm services` reads — status-only, no daemon, no network.
    #[test]
    fn launcher_serving_instances_maps_ready_registry_record() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-launcher-serving-test-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let p = AppPaths {
            config_dir: root.join("cfg"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let services_dir = p.services_dir();
        std::fs::create_dir_all(&services_dir).unwrap();
        std::fs::write(
            services_dir.join("svc.json"),
            r#"{"service_id":"vllm-launcher","engine":"vllm",
                "model_ref":"meta-llama/Llama-3.1-8B","canonical_model_id":"m",
                "host":"127.0.0.1","port":11435,
                "endpoint_url":"http://127.0.0.1:11435/v1","mode":"managed",
                "status":"ready","created_at_unix_ms":1}"#,
        )
        .unwrap();

        let instances = launcher_serving_instances(&p);

        assert_eq!(instances.len(), 1, "the ready managed service must surface");
        let inst = &instances[0];
        assert_eq!(inst.container_id, "vllm-launcher");
        assert_eq!(inst.model_name, "meta-llama/Llama-3.1-8B");
        assert_eq!(inst.port, Some(11435));
        assert_eq!(inst.status, rocm_dash_core::metrics::InstanceStatus::Ready);
        // Registry records are owned by this CLI; the flag must survive the map
        // so lifecycle surfaces treat the launcher row as managed.
        assert!(inst.managed, "registry-owned record must stay managed");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A non-scrapeable record (unbound `port:0`) must NOT surface as a live
    /// instance on the front door — the registry is the authority and `:0` is
    /// never a real serving endpoint.
    #[test]
    fn launcher_serving_instances_skips_unbound_record() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-launcher-serving-skip-test-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let p = AppPaths {
            config_dir: root.join("cfg"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let services_dir = p.services_dir();
        std::fs::create_dir_all(&services_dir).unwrap();
        std::fs::write(
            services_dir.join("svc.json"),
            r#"{"service_id":"vllm-unbound","engine":"vllm","model_ref":"m",
                "canonical_model_id":"m","host":"127.0.0.1","port":0,
                "mode":"managed","status":"ready","created_at_unix_ms":1}"#,
        )
        .unwrap();

        assert!(
            launcher_serving_instances(&p).is_empty(),
            "an unbound (:0) record must not surface as a live instance"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// EAI-8366 regression: `rocm dash --replay <missing>` must fail the upfront
    /// validation with a clear "not found" error (→ non-zero exit) instead of
    /// entering the alt-screen and surfacing a disconnect inside the TUI.
    #[test]
    fn validate_replay_path_rejects_missing_file() {
        let missing = std::env::temp_dir().join(format!(
            "rocm-cli-replay-missing-{}-{}.ndjson",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        // Guard against a pre-existing file from a prior crashed run.
        let _ = std::fs::remove_file(&missing);

        let err = validate_replay_path(&missing).expect_err("missing file must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("replay file not found"),
            "error must name the missing replay file: {msg}"
        );
    }

    /// A directory passed to `--replay` is present but is not a replayable
    /// recording; validation must reject it up front rather than in the TUI.
    #[test]
    fn validate_replay_path_rejects_directory() {
        let dir = std::env::temp_dir().join(format!(
            "rocm-cli-replay-dir-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let err = validate_replay_path(&dir).expect_err("a directory must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("is a directory"),
            "error must explain the path is a directory: {msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// EAI-8366 regression for the readability branch the PR advertises but did
    /// not cover: a present, regular recording that cannot be opened (mode 0o000)
    /// must be rejected up front — not after the alt-screen has taken over. Unix
    /// only (Windows has no equivalent open-time read bit) and skipped as root,
    /// where the mode is not enforced.
    #[cfg(unix)]
    #[test]
    fn validate_replay_path_rejects_unreadable_file() {
        use std::os::unix::fs::PermissionsExt;

        if rocm_core::openmpi::running_as_root() {
            // Mode 0o000 is not enforced for uid 0, so the open would succeed and
            // the branch under test cannot be exercised.
            return;
        }

        let file = std::env::temp_dir().join(format!(
            "rocm-cli-replay-unreadable-{}-{}.ndjson",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        std::fs::write(&file, "{}\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();

        let err = validate_replay_path(&file).expect_err("an unreadable file must be rejected");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("not readable") || msg.contains("Permission denied"),
            "error must explain the file is not readable: {msg}"
        );

        // Restore permissions so cleanup can remove the file.
        let _ = std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600));
        let _ = std::fs::remove_file(&file);
    }

    /// EAI-8366 regression covering *both* halves of the non-regular-file
    /// contract, on a real one-shot stream rather than a stand-in:
    ///
    /// 1. a FIFO must not be rejected on shape — only a directory is a shape
    ///    error, and requiring a regular file would break `--replay <(...)`;
    /// 2. validation must not *pre-open* it. `open(2)` on a writer-less FIFO
    ///    blocks until a writer arrives, so dropping the `is_file()` narrowing
    ///    around the readability probe hangs `rocm dash` before the TUI starts
    ///    (and, with a writer, would consume the stream the replay reader is
    ///    about to read). The validation therefore runs on a worker thread and
    ///    must report back well inside the timeout below.
    ///
    /// A readable character device such as `/dev/null` cannot stand in here: it
    /// opens instantly, so it passes with or without the narrowing.
    ///
    /// Unix only: `mkfifo` has no Windows equivalent, and Windows named pipes
    /// live in the `\\.\pipe\` namespace rather than on the filesystem, so the
    /// blocking-open behaviour this pins cannot be staged there. The narrowing
    /// under test is platform-independent, so this covers it for every target.
    #[cfg(unix)]
    #[allow(unsafe_code)] // libc FFI: mkfifo has no std equivalent
    #[test]
    fn validate_replay_path_accepts_a_fifo_without_opening_it() {
        use std::os::unix::ffi::OsStrExt;

        let fifo = std::env::temp_dir().join(format!(
            "rocm-cli-replay-fifo-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated C string that outlives the
        // call, and `mkfifo` only reads it.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());

        // No writer is ever opened for this FIFO, so any `open` of it blocks
        // indefinitely. The worker thread is deliberately not joined: if the
        // validation regresses it stays parked in `open` until the test process
        // exits, and the timeout below is what fails the test.
        let (tx, rx) = std::sync::mpsc::channel();
        let probe = fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(validate_replay_path(&probe).map_err(|err| format!("{err:#}")));
        });
        let outcome = rx.recv_timeout(std::time::Duration::from_secs(10));

        let _ = std::fs::remove_file(&fifo);
        let validation = outcome.unwrap_or_else(|err| {
            panic!(
                "validate_replay_path never returned for a writer-less FIFO ({err}): \
                 non-regular replay paths must not be pre-opened"
            )
        });
        validation.expect("a FIFO must pass validation, not be rejected on shape");
    }

    /// A present, readable recording passes validation so the normal replay
    /// flow proceeds into the dashboard unchanged.
    #[test]
    fn validate_replay_path_accepts_readable_file() {
        let file = std::env::temp_dir().join(format!(
            "rocm-cli-replay-ok-{}-{}.ndjson",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        std::fs::write(&file, "{}\n").unwrap();

        validate_replay_path(&file).expect("a readable file must pass validation");

        let _ = std::fs::remove_file(&file);
    }
}
