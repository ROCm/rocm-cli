// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

// Cucumber step functions share one uniform signature — `async fn(world: &mut
// E2eWorld, ...)` — so the `#[given/when/then]` macros can register them the
// same way. Many steps neither `.await` nor mutate the world; allow both rather
// than splitting the step API into sync/async and mut/non-mut variants.
#![allow(clippy::unused_async, clippy::needless_pass_by_ref_mut)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "cucumber step definitions run without `#[test]` fns; a failed step must panic its scenario"
)]

use std::path::{Path, PathBuf};

use cucumber::{World as _, WriterExt as _};
use e2e_cucumber::cli_failure_report;
use e2e_cucumber::loopback_http::LoopbackServer;
use e2e_cucumber::mock_server::{MockServer, ServiceRecordOptions, write_service_record_with};
use e2e_cucumber::paced_download::PacedDownloadServer;
use tempfile::TempDir;

mod e2e {
    pub mod artifact_steps;
    pub mod automations_steps;
    pub mod bench_steps;
    pub mod bootstrap_steps;
    pub mod chat_steps;
    pub mod comfyui_steps;
    pub mod config_steps;
    pub mod dash_steps;
    pub mod dependency_guard_steps;
    pub mod diagnose_steps;
    pub mod driver_steps;
    pub mod engines_steps;
    pub mod examine_steps;
    pub mod host_guard;
    pub mod lemonade_install_steps;
    pub mod lifecycle_steps;
    pub mod logs_steps;
    pub mod model_catalog_steps;
    pub mod planner_steps;
    pub mod remote_steps;
    pub mod runtime_lifecycle_steps;
    pub mod runtime_side_by_side_steps;
    pub mod runtime_steps;
    pub mod service_cleanup_steps;
    pub mod service_stop_steps;
    pub mod service_unknown_id_steps;
    pub mod serving_steps;
    pub mod skill_steps;
    pub mod storage_steps;
    pub mod symptom_file_steps;
    pub mod therock_steps;
    pub mod tui_driver;
    pub mod uninstall_managed_python_steps;
    pub mod uninstall_python_steps;
    pub mod uninstall_steps;
    pub mod update_steps;
    pub mod vllm_companion_steps;
    pub mod vllm_runtime_steps;
    pub mod vllm_tensorizer_steps;
}

// ── World ──────────────────────────────────────────────────────────

#[derive(Debug, cucumber::World)]
pub struct E2eWorld {
    pub mock: Option<MockServer>,
    pub lemonade_protocol: Option<e2e_cucumber::lemonade_protocol::LemonadeProtocolServer>,
    /// Loopback file server used by artifact-prefetch scenarios. Kept on the
    /// World so it remains alive while the real `rocmd` subprocess downloads.
    pub artifact_server: Option<LoopbackServer>,
    /// Paced download server used by the download-progress-spinner PTY
    /// scenario. Kept on the World so it remains alive while the real `rocm`
    /// subprocess downloads.
    pub paced_download_server: Option<PacedDownloadServer>,
    /// The stand-in Lemonade server the backend-install scenarios script. Held on
    /// the World so it keeps answering while the real `rocm serve` runs.
    pub fake_lemond: Option<e2e_cucumber::fake_lemond_install::FakeLemond>,
    /// The port a stand-in for a running ComfyUI answers on. Held on the World
    /// so the port keeps answering, as a started ComfyUI's does, for the rest
    /// of the scenario.
    pub comfyui_port_listener: Option<std::net::TcpListener>,
    /// Listener that deliberately occupies the default serve port while a real
    /// `rocm serve` invocation proves automatic allocation advances past it.
    pub automatic_port_guard: Option<std::net::TcpListener>,
    /// The device, listener and process state recorded around a launch or a
    /// restart that failed, for the step that asserts on the outcome to quote.
    /// Only the low-VRAM plan step (`user_previews_vllm_low_vram_serve_plan`) and
    /// the runtime restart step (`activate_current_restart_services`) set it, and
    /// each clears it when its command succeeds, so a later failure never quotes
    /// an earlier command's state: a
    /// `serve_and_wait` launch puts the same evidence in its own report, and the
    /// other launches that do not go through it are left as they were.
    pub serve_host_state: Option<String>,
    /// How many requests a stand-in Hugging Face endpoint has answered, for
    /// scenarios that must show the CLI did or did not reach out.
    /// The serving thread stops once the World drops its handle.
    pub hub_requests: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    /// Cache-marker destination discovered from `rocmd`'s own JSON report.
    pub artifact_marker_path: Option<PathBuf>,
    pub endpoint: Option<String>,
    pub model_name: Option<String>,
    /// Stdout of the `rocm serve` that this scenario's Given step launched,
    /// kept so a Then can assert on the deployment summary it printed.
    ///
    /// Separate from `cli_output`, which belongs to the scenario's When step:
    /// these serves happen in a *precondition*, and overwriting `cli_output`
    /// from a Given would change what every existing Then on those scenarios
    /// reads. `None` when the scenario served nothing.
    pub serve_summary: Option<String>,
    pub chat_response: Option<serde_json::Value>,
    /// The reply to a request sent to the served model's Anthropic-compatible
    /// `/v1/messages` endpoint.
    pub anthropic_response: Option<serde_json::Value>,
    /// The raw server-sent-event body of a streaming request sent to the same
    /// endpoint.
    pub anthropic_stream: Option<String>,
    pub cli_output: Option<String>,
    pub cli_outputs: Option<Vec<String>>,
    pub cli_stderr: Option<String>,
    /// Output of a SECOND command, for a scenario whose point is that two commands
    /// agree: the human `examine` report against its `--json` form, help examples
    /// against the model listing. Usually that command's stdout.
    ///
    /// Keep `cli_stderr` for what a command wrote to stderr: a step that reads a
    /// second command's stdout out of it looks like a claim about stderr.
    pub cli_other_output: Option<String>,
    pub cli_rc: Option<i32>,
    /// One entry per `rocm serve` run a scenario made, with the stderr and exit
    /// code `cli_outputs` has no room for (see `e2e_cucumber::serve_plan`).
    pub serve_runs: Option<Vec<e2e_cucumber::serve_plan::ServeRun>>,
    /// Wall-clock time the last measured `rocm` invocation took, for scenarios
    /// where the *duration* bounds the behaviour under test —
    /// `service-cleanup-07`, where a prune that returned while the managed-launch
    /// lock was still held cannot have waited for it, and `examine-48`, where an
    /// inspection that finished long before a probe tool's background process
    /// did cannot have waited for it. Both assert the short side of a one-sided
    /// bound: the measurement brackets the whole child process, so a long elapsed
    /// time does not establish that the command blocked. Set by the When step
    /// that measures it; `None` everywhere else.
    pub cli_elapsed: Option<std::time::Duration>,
    /// The `ROCM_CLI_DATA_DIR` value a refusal told the user to set, read from
    /// its stderr by the first step that follows that advice, so later steps
    /// can follow it again after other commands have replaced `cli_stderr`.
    pub suggested_data_dir: Option<String>,
    /// The folder of the project Python environment a diagnose scenario
    /// planted, when it is not the default one (`project_python_env` in the
    /// diagnose steps).
    pub project_python_env: Option<PathBuf>,
    /// The file a refusal told the user to rename and the name to give it,
    /// read from its stderr by the step that checks the refusal, for the step
    /// that follows that advice after other commands have replaced `cli_stderr`.
    pub suggested_settings_rename: Option<(String, String)>,
    /// What `config-12`'s concurrent settings writers found: one line per
    /// command that failed and per change a writer saw undone. Set by the When
    /// step that runs them, read by its Then steps.
    pub concurrent_settings_findings: Option<e2e::config_steps::ConcurrentSettingsFindings>,
    /// Extra environment for `rocm remote` scenarios: a `PATH` carrying the
    /// tailscale stand-in, and the status document it should serve. Set by a
    /// Given step so the When steps stay about what the user does.
    pub remote_env: Vec<(String, String)>,
    /// Tells `service-cleanup-07`'s staged launch to let go of the managed-launch
    /// lock. Set by the Given that takes the lock, taken by the When that spawns
    /// the prune, so the hold begins at the spawn and cannot be eaten by however
    /// long the harness took between the two steps.
    ///
    /// On the World rather than in a `static`: the suite runs up to 64 scenarios
    /// concurrently (see `max_concurrent` below) and two of them share that When
    /// step's text, so a process-global slot could be filled by one scenario and
    /// emptied by another. A World is constructed per scenario, so "only the
    /// launch-lock scenario sees a sender" holds by construction.
    pub launch_release: Option<std::sync::mpsc::Sender<()>>,
    /// The thread holding that lock. Kept so `Drop` can join it before the
    /// `TempDir` goes, instead of leaving it detached to write a record into a
    /// directory that may already have been removed. Dropping `launch_release`
    /// first disconnects its channel, so a scenario that never reached the When
    /// step does not wait out the thread's receive timeout.
    pub launch_stage: Option<std::thread::JoinHandle<()>>,
    /// Container standing in for a second machine, for the `@requires-docker`
    /// scenarios. Held on the World so it lives for the scenario and is torn
    /// down when the World drops, even if a step panics.
    pub remote_machine: Option<e2e::remote_steps::RemoteMachine>,
    /// Name of the scenario currently executing, set by the `before` hook. Used
    /// to tie each recorded `rocm` invocation to its scenario so the coverage
    /// report can join commands to pass/fail results.
    pub current_scenario: Option<String>,
    /// Per-scenario isolated config/data/cache root. A `TempDir` so it is unique
    /// per World and auto-removed on drop; using `tempfile` also keeps the OS
    /// temp-dir lookup out of our source (avoids a CodeQL path-injection
    /// false positive on `env::temp_dir()`).
    pub isolated_root: Option<TempDir>,
    /// When a scenario plants a fake pre-existing (non-CLI) ROCm install, this
    /// holds its path; `isolate_cmd` then exports it as `ROCM_PATH` so `rocm
    /// examine` detects unmanaged ROCm on any platform (see `plant_unmanaged_rocm`).
    pub legacy_rocm_path: Option<PathBuf>,
    /// Per-scenario serve-readiness timeout override (seconds), set by the
    /// `before` hook from `expectations.toml` when this scenario is a known bug
    /// with a `serve_timeout_secs` (which wins over a `@serve-timeout` tag), else
    /// from that tag. Lets an xfail serve that never becomes ready fail fast
    /// instead of burning the full cold-start window. `None` → the
    /// step's default / `E2E_SERVE_TIMEOUT_SECS`.
    pub serve_timeout_override: Option<u64>,
    /// Whether `expectations.toml` marks this scenario a known bug on this host,
    /// set by the `before` hook. Steps use it to avoid spending real GPU time on
    /// a run whose failure is already the expected outcome — see the relaunch
    /// budget in `setup_gpu_model`.
    pub expect_xfail: bool,
    /// The engine the scenario effectively serves with: its `@requires-engine`
    /// pin, else the host's default (`ScenarioDecl::effective_engine`), set by
    /// the `before` hook. The GPU serve precondition serves it rather than the
    /// host's default engine, which a name-selected run can pair with a scenario
    /// about the other one.
    pub serve_engine: String,
    /// Which kind of GPU memory a `model_catalog.feature` Given step planted,
    /// so the step that checks the offered rows can require the one label that
    /// host must produce instead of accepting either. Recorded here rather than
    /// read back from `command_env`, which the first `rocm` invocation drains.
    /// `None` outside those scenarios.
    pub listing_gpu_memory_kind: Option<e2e::model_catalog_steps::ListingMemoryKind>,
    /// Extra environment for this scenario's next `rocm` invocation. A Given step
    /// records a behavioral precondition here; the When step remains a plain user
    /// action and consumes the fixture without exposing its mechanism in Gherkin.
    pub command_env: Vec<(&'static str, std::ffi::OsString)>,
    /// Variables the next `rocm` invocation is run without, though the runner has
    /// them. Consumed by [`run_rocm_with_scenario_env`] like `command_env`, and
    /// applied before it, so a scenario can remove a variable and then set it.
    pub command_env_remove: Vec<&'static str>,
    /// The working directory for this scenario's next `rocm` invocation, for a
    /// scenario whose subject is what the CLI finds in the directory it is run
    /// from. Consumed by [`run_rocm_with_scenario_env`] like `command_env`; `None`
    /// leaves the harness's own working directory.
    pub command_dir: Option<PathBuf>,
    /// `(request, HTTP status)` for each server route a step called directly,
    /// in call order, for a later Then step to judge.
    pub route_statuses: Vec<(String, u16)>,
    /// The interactive dash/chat TUI spawned under a pseudo-terminal for this
    /// scenario, if any (see `e2e::tui_driver`). Torn down in `Drop` before the
    /// mock server and isolated directory so the child process never outlives
    /// the scenario. `None` for the non-interactive (piped `Command`) scenarios.
    pub tui: Option<e2e::tui_driver::TuiSession>,
    /// A second dashboard open at the same time as `tui`, sharing its isolated
    /// environment and so its telemetry socket (dash-56). Torn down in `Drop`
    /// right after `tui`, for the same reasons.
    pub second_tui: Option<e2e::tui_driver::TuiSession>,
    /// How many dashboard connections to a telemetry daemon the client log
    /// held when the first of two dashboards was quit (dash-56, dash-58), so a
    /// later step can tell the surviving one has connected again.
    pub dash_connections_before_quit: Option<usize>,
    /// Set by the "interactive chat uses an offline assistant" step so the chat
    /// launch step knows to pass `--chat-mock` (deterministic offline agent, no
    /// endpoint detection) instead of driving the real detection/consent path.
    pub chat_use_mock: bool,
    /// The managed runtime's torch/torchvision/torchaudio versions captured BEFORE a
    /// ComfyUI install (EAI-8051), so the post-install step can require them to be
    /// unchanged. Comparing exact versions catches a swap to any other build, labelled
    /// or not (e.g. stock PyPI `2.13.0`, which is CUDA yet carries no `+cu` label).
    pub comfyui_baseline_torch_stack: Option<String>,
    /// The managed runtime's installed distribution names captured BEFORE a ComfyUI
    /// install (EAI-8051), so the post-install step can require the set to have
    /// grown. Without it a run that installs nothing — `comfyui::install` skips the
    /// whole `uv` step on an empty requirement list and still exits 0 — would pass
    /// every runtime-preservation assertion having exercised nothing.
    pub comfyui_baseline_distributions: Option<Vec<String>>,
    /// Per-scenario release-lifecycle state (packaging dirs, signing keys, install
    /// dir, captured logs). `Some` only for `@lifecycle` scenarios; all its paths
    /// are rooted in `isolated_root` so teardown removes them with the temp dir.
    pub lifecycle: Option<e2e::lifecycle_steps::LifecycleState>,
    /// The runtimes a side-by-side scenario planted, with the bytes of their
    /// install records as planted and what each activation left behind, so a
    /// later step can tell an untouched record from a rewritten one. `Some`
    /// only for the side-by-side scenarios in `runtime_lifecycle.feature`.
    pub side_by_side: Option<e2e::runtime_side_by_side_steps::SideBySide>,
    /// Raw text of `skills/rocm-doctor/reference.md`, loaded by the rocm-doctor
    /// skill scenarios. That document is the EXPECTED-value fixture for the
    /// skill↔CLI contract checks — see `e2e::skill_steps`.
    pub skill_reference: Option<String>,
    /// The symptom text a rocm-doctor scenario hands to `rocm diagnose`. Its own
    /// field rather than borrowing `model_name`, which means a served model and
    /// has nothing to do with a user's error report.
    pub skill_symptom: Option<String>,
    /// The eval replay of `rocm fix` that skill-08 holds the real command to, and
    /// what the command printed. See `e2e::skill_steps`.
    pub skill_apply: Option<e2e::skill_steps::ApplyReplay>,
    /// The `therock.version` Lemonade's `backend_versions.json` held after
    /// runtime-33's failed alignment had reverted it, so the install that follows
    /// can be held to leaving exactly that pin in place.
    pub lemonade_pin_after_failed_alignment: Option<String>,
    /// The Lemonade runtime tree runtime-33's install reported, so a failed
    /// check can attach what the tree holds (see `lemonade_runtime_evidence`).
    pub lemonade_runtime_dir: Option<PathBuf>,
    /// The pasted error a diagnose-59 or diagnose-60 scenario hands to
    /// `rocm diagnose --symptom-file`. Its own field for the reason
    /// `skill_symptom` is.
    pub symptom_paste: Option<String>,
    /// The `rocm diagnose --symptom-file` runs a diagnose-59 to diagnose-61
    /// scenario made: one per shell that piped a paste, or one per file the
    /// CLI was pointed at.
    pub symptom_file_runs: Vec<e2e::symptom_file_steps::SymptomFileRun>,
    /// The background helper (`rocm daemon`) a scenario saw running, captured
    /// while it was known live, so `Drop` can stop it by a verified identity if
    /// an earlier step failed before the scenario disabled the watcher.
    pub helper_identity: Option<rocm_core::ProcessIdentity>,
    /// A live process a scenario recorded as a managed server's own, so a stop
    /// has something real to terminate. Held here so `Drop` can kill and reap
    /// it whatever the scenario's outcome, and so the stop's effect on it can
    /// be observed through the handle rather than by PID alone.
    ///
    /// Also doubles as the disposable `sleep` child `dash-28` points
    /// "e2e-mock"'s `supervisor_pid`/`engine_pid` at. `register_mock_service`
    /// deliberately points those fields at *this harness's own* PID so startup
    /// liveness checks see a live process — fine for every scenario that only
    /// reads the record, but a real `rocm services stop e2e-mock --yes` would
    /// then signal the harness process itself.
    pub recorded_process: Option<std::process::Child>,
    /// The scripted-engine `service_id` a serve step captured from the CLI's
    /// own printed output (ROCMAI-541) — not by scanning the services dir
    /// for "the newest record" after the fact, which a concurrent recovery
    /// mechanism could make ambiguous. Set as soon as the id is known; read
    /// by the later `Then` steps instead of re-deriving it.
    pub scripted_service_id: Option<String>,
    /// The identity of a process the recorded one started (`service-stop-07`'s
    /// `ping`). Teardown ends it on its own account, because a stop that fails
    /// to take it down leaves it running with a dead parent, where nothing else
    /// can find it.
    pub recorded_descendant: Option<rocm_core::ProcessIdentity>,
    /// Whether the Doctor report preview in the dashboard console was the CLI's
    /// refusal envelope (it carries a `refused` key). Recorded when the preview
    /// is read, so a later step can check the card against what the CLI said.
    pub dash_report_refused: Option<bool>,
    /// The `rocmd run` a daemon-driven automations scenario started, with the
    /// local webhook it listens on. Held here so `Drop` can kill and reap it
    /// whatever the scenario's outcome.
    pub automation_daemon: Option<e2e::automations_steps::AutomationDaemon>,
    /// Every file of a tree, with its bytes, recorded before a command runs so
    /// a Then can show the command left that tree exactly as it was: a planted
    /// Lemonade tree a refused install must not touch, or the CLI's settings
    /// and data folders a diagnosis must not change (diagnose-89).
    pub planted_tree_snapshot: Option<Vec<(PathBuf, Vec<u8>)>>,
    /// The size of this machine's `/dev/shm`, in bytes, as a Given measured it,
    /// so a Then can show a fix that only explains itself left it as it was.
    pub shm_allowance_before: Option<u64>,
}

/// One scenario's resolved expectation plus the identity needed to report it.
///
/// Recorded by `filter_run`, which sees every scenario — including the ones it
/// filters OUT. A filtered (skipped) scenario never reaches `report.json`, so
/// this is the only place its feature and name survive to `platform.json`.
struct Resolution {
    expectation: e2e_cucumber::expectation::Expectation,
    /// Effective serve engine for this scenario on this host.
    engine: String,
    feature: String,
    scenario: String,
    /// Tagged `@requires-gpu` or `@requires-multi-gpu`, for the post-run check
    /// that a GPU-declaring lane executed at least one of them.
    requires_gpu: bool,
}

/// Resolve a CI-provided shared-directory env var to a validated, existing path.
///
/// The value is CI-controlled, but validate it before it reaches a filesystem
/// sink: require an absolute path with no `..` traversal components. This both
/// rejects a malformed/relative override (which would create a directory in an
/// unexpected place) and sanitises the taint flow for path-injection analysis.
/// Returns `None` when the var is unset (local runs) or fails validation.
fn validated_shared_dir(env_var: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os(env_var)?);
    if !dir.is_absolute()
        || dir
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return None;
    }
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// A persistent directory shared across scenarios for heavy, immutable artifacts
/// (HF model weights, the pip cache, and the CLI's own therock/tool archive
/// download cache). Set by CI to a path on the runner's persistent disk; unset
/// for local runs, where every scenario stays fully isolated (nothing shared).
///
/// Sharing these read-only artifacts avoids re-downloading the therock
/// SDK/tool archives and model weights per scenario. Only immutable artifacts
/// are shared — service records, config, and the runtimes registry stay
/// isolated per scenario (see [`shared_runtimes_dir`] for the runtimes' own,
/// opt-in, shared tree, which is what actually covers engine backends like
/// `llamacpp:rocm`).
fn shared_cache_dir() -> Option<PathBuf> {
    validated_shared_dir("E2E_SHARED_CACHE_DIR")
}

/// The `ROCM_CLI_CACHE_DIR` a scenario rooted at `root` resolves to: the shared
/// dir when CI provides one, else the scenario-local `<root>/cache`. The one
/// definition both [`E2eWorld::isolate_env`] (which hands this to the spawned
/// process as an env var) and [`E2eWorld::app_paths`] (which a step reads or
/// writes fixtures through directly) call, so the two cannot drift apart the
/// way they once did: a fixture written through `app_paths()` must land where
/// the CLI's own `ROCM_CLI_CACHE_DIR` actually points, shared cache or not.
fn cache_dir_for(root: &Path) -> PathBuf {
    shared_cache_dir().map_or_else(|| root.join("cache"), |shared| shared.join("rocm-cli"))
}

/// A persistent `uv` download/build cache shared across scenarios (`UV_CACHE_DIR`).
///
/// `rocm install sdk` fetches TheRock runtime wheels with `uv`, which are large
/// and identical across scenarios. Sharing uv's content-addressed cache turns a
/// cold ~160s install into a ~34s warm one (measured on MI300X) without sharing
/// any mutable state — the runtimes *registry* the suite asserts on still lives
/// in each scenario's isolated `<data>/runtimes` (see `default()`). Kept as its
/// own env var (not derived from `E2E_SHARED_CACHE_DIR`) because it has a
/// placement constraint the weights cache does not: uv can only hardlink out of
/// it into a managed environment when the two are reachable without crossing a
/// mount point, so CI must put it under the same mount as the runtimes it
/// populates — the same volume is not enough. Unset locally → no sharing.
fn shared_uv_cache_dir() -> Option<PathBuf> {
    validated_shared_dir("E2E_SHARED_UV_CACHE_DIR")
}

/// A persistent directory holding the installed managed-runtime trees
/// (`runtimes/registry/*` + the TheRock venvs) shared across scenarios that only
/// need *a* runtime active. Set by CI (`E2E_SHARED_RUNTIMES_DIR`) on the runner's
/// persistent disk; unset for local runs, where every scenario installs its own.
///
/// Why opt-in and not global: a cold `rocm install sdk` installs a multi-GiB
/// TheRock runtime (`--devel`, when passed, unpacks an additional ~8.8 GiB
/// compiler/headers tarball), and each scenario's isolated data dir made it
/// re-run per scenario — the GPU job then exceeds its time cap. Scenarios that
/// just need a runtime present
/// ("a managed runtime is active") point their `data/runtimes` at this shared tree
/// (see [`E2eWorld::use_shared_runtimes`]) so the install happens once per runner.
/// Scenarios that ASSERT a clean slate ("a machine with no CLI-managed runtimes",
/// "Installing the SDK") deliberately do NOT opt in — they keep their empty
/// isolated runtimes dir.
///
/// The tree may hold MORE THAN ONE runtime: `xtask e2e-prewarm` installs a newer
/// one side by side when the channel index publishes it, so the count tracks
/// upstream releases rather than anything the suite controls. A serve therefore
/// cannot lean on the CLI's `single_ready_runtime` fallback, which deliberately
/// refuses to guess once two are installed — the scenario names its runtime
/// explicitly instead (see [`E2eWorld::activate_shared_runtime`]).
fn shared_runtimes_dir() -> Option<PathBuf> {
    validated_shared_dir("E2E_SHARED_RUNTIMES_DIR")
}

impl Default for E2eWorld {
    fn default() -> Self {
        // A fresh TempDir per World gives each scenario its own isolated
        // config/data/cache root (unique — concurrent scenarios never share a
        // tree) and auto-removes it on drop.
        let root = TempDir::with_prefix("rocm-e2e-").expect("failed to create temp dir");
        for sub in ["config", "data", "cache"] {
            std::fs::create_dir_all(root.path().join(sub)).ok();
        }

        // By default <data>/runtimes stays isolated: the runtimes *registry* is
        // STATE the suite asserts on — "Installing the SDK" and "a machine with no
        // CLI-managed runtimes" require an empty slate a shared registry would
        // break. Only scenarios that merely need *a* runtime active OPT IN via
        // `use_shared_runtimes()` (see shared_runtimes_dir), which symlinks this
        // scenario's runtimes dir at a shared, install-once tree so `install sdk`
        // runs once per runner instead of per scenario. State-free content-
        // addressed caches (HF weights, pip, uv) are always shared, in isolate_cmd.

        Self {
            mock: None,
            lemonade_protocol: None,
            artifact_server: None,
            paced_download_server: None,
            fake_lemond: None,
            comfyui_port_listener: None,
            automatic_port_guard: None,
            serve_host_state: None,
            hub_requests: None,
            artifact_marker_path: None,
            endpoint: None,
            model_name: None,
            serve_summary: None,
            chat_response: None,
            anthropic_response: None,
            anthropic_stream: None,
            cli_output: None,
            cli_outputs: None,
            cli_stderr: None,
            cli_other_output: None,
            cli_rc: None,
            serve_runs: None,
            cli_elapsed: None,
            suggested_data_dir: None,
            project_python_env: None,
            suggested_settings_rename: None,
            concurrent_settings_findings: None,
            remote_env: Vec::new(),
            launch_release: None,
            launch_stage: None,
            remote_machine: None,
            current_scenario: None,
            isolated_root: Some(root),
            legacy_rocm_path: None,
            serve_timeout_override: None,
            expect_xfail: false,
            serve_engine: e2e_cucumber::capability::host_capability()
                .effective_serve_engine
                .clone(),
            listing_gpu_memory_kind: None,
            command_env: Vec::new(),
            command_env_remove: Vec::new(),
            command_dir: None,
            route_statuses: Vec::new(),
            tui: None,
            second_tui: None,
            dash_connections_before_quit: None,
            chat_use_mock: false,
            comfyui_baseline_torch_stack: None,
            comfyui_baseline_distributions: None,
            lifecycle: None,
            side_by_side: None,
            skill_reference: None,
            skill_symptom: None,
            skill_apply: None,
            lemonade_pin_after_failed_alignment: None,
            lemonade_runtime_dir: None,
            symptom_paste: None,
            symptom_file_runs: Vec::new(),
            helper_identity: None,
            recorded_process: None,
            scripted_service_id: None,
            recorded_descendant: None,
            dash_report_refused: None,
            automation_daemon: None,
            planted_tree_snapshot: None,
            shm_allowance_before: None,
        }
    }
}

impl E2eWorld {
    /// The scenario's managed-service directory and its name: the two values
    /// [`chat_failure_report`] needs from the world. The directory is empty when
    /// the scenario has no isolated root.
    pub fn chat_evidence_inputs(&self) -> (PathBuf, String) {
        let services_dir = self
            .isolated_root
            .as_ref()
            .map(|root| root.path().join("data").join("services"))
            .unwrap_or_default();
        let scenario = self
            .current_scenario
            .clone()
            .unwrap_or_else(|| "scenario".to_owned());
        (services_dir, scenario)
    }

    /// The `AppPaths` the CLI under test resolves for this scenario: the same
    /// roots [`isolate_env`] hands it as `ROCM_CLI_*_DIR`. Shared by any step
    /// that needs to read or write fixtures exactly where the spawned `rocm`
    /// process will look for them.
    pub fn app_paths(&self) -> rocm_core::AppPaths {
        let root = self
            .isolated_root
            .as_ref()
            .expect("scenario has no isolated root")
            .path();
        rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: cache_dir_for(root),
        }
    }

    /// The isolation/behaviour environment every spawned `rocm` gets, as owned
    /// `(key, value)` pairs. Shared by the piped `std::process::Command` path and
    /// the pseudo-terminal path; PTY-only isolation is added by [`pty_env`].
    pub fn isolate_env(&self) -> Vec<(&'static str, std::ffi::OsString)> {
        let mut env = Vec::new();
        if let Some(root) = &self.isolated_root {
            let root = root.path();
            env.push(("ROCM_CLI_CONFIG_DIR", root.join("config").into_os_string()));
            env.push(("ROCM_CLI_DATA_DIR", root.join("data").into_os_string()));
            // The CLI's own therock/tool archive download cache — every archive
            // in it is content-addressed and re-fetchable (see
            // storage::download_cache_dir / tool_download_cache_dir). Route it
            // through the same shared, persistent dir as HF_HOME/PIP_CACHE_DIR
            // below instead of this scenario's TempDir, so therock SDK/tool
            // archives are downloaded once per runner rather than once per
            // scenario. Local runs (no shared dir) keep the old fully-isolated
            // cache. This does NOT cover the ~3.3GB llamacpp:rocm Lemonade backend
            // (EAI-8572) — that lives under the shared runtimes tree (see
            // `use_shared_runtimes`) and was actually fixed by making
            // `prepare_embeddable` stop wiping that shared tree on every scenario
            // (rocm-engine-lemonade's `RUNTIME_VERSION_MARKER`).
            //
            // Two paths under this cache are mutable rather than content-
            // addressed: `cache/therock/startup-update-check.json` and
            // `cache/therock/metadata/*.json` (the etag revalidation cache).
            // Both are now written atomically (`save_startup_update_check` /
            // `write_cached_http_entry`), so concurrent scenarios sharing this
            // dir can't tear either into a state `load_startup_update_check`
            // would hard-error on.
            env.push(("ROCM_CLI_CACHE_DIR", cache_dir_for(root).into_os_string()));
        }
        // Share only STATE-FREE, content-addressed caches across scenarios when
        // CI provides a persistent shared dir (see shared_cache_dir): HF model
        // weights (HF_HOME — engines honour it for download + discovery; weights
        // are content-addressed and immutable) and the pip cache. We do NOT share
        // runtimes or engine envs — those carry state the suite asserts on (see
        // the note in `default()`).
        if let Some(shared) = shared_cache_dir() {
            env.push(("HF_HOME", shared.join("huggingface").into_os_string()));
            env.push(("PIP_CACHE_DIR", shared.join("pip").into_os_string()));
        }
        // Share uv's content-addressed download/build cache (the wheels `rocm
        // install sdk` fetches) so only the first scenario pays the cold download.
        // Independent of the weights cache above because it has to sit under the
        // same mount as the runtimes it populates or uv copies instead of
        // hardlinking; the runtimes registry the suite asserts on stays isolated.
        if let Some(uv_cache) = shared_uv_cache_dir() {
            env.push(("UV_CACHE_DIR", uv_cache.into_os_string()));
        }
        // A scenario that opted into the shared runtimes tree installs `uv`'s
        // interpreters beside that tree, not into its own data dir: a runtime it
        // adds to the tree links to its interpreter, and the scenario's data dir
        // is deleted when it ends. `python_install_dir_env` in
        // `tests/e2e-cucumber/src/shared_runtime.rs` decides, and its unit tests
        // pin the variable and the folder; this call only passes it the scenario's
        // data dir, the shared tree and the ambient value.
        if let Some(root) = &self.isolated_root
            && let Some((name, dir)) = e2e_cucumber::shared_runtime::python_install_dir_env(
                &root.path().join("data"),
                shared_runtimes_dir().as_deref(),
                std::env::var_os(rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV).as_deref(),
            )
        {
            env.push((name, dir.into_os_string()));
        }
        // A scenario that planted a fake pre-existing ROCm install points the
        // CLI's legacy-ROCm probe at it via ROCM_PATH, so `rocm examine` detects
        // "unmanaged ROCm" hermetically on any platform (see plant_unmanaged_rocm).
        if let Some(path) = &self.legacy_rocm_path {
            env.push(("ROCM_PATH", path.clone().into_os_string()));
        }
        // When a scenario declares a serve-readiness window (via a
        // `@serve-timeout:<secs>` tag, or a matching xfail row's
        // `serve_timeout_secs`, which wins over the tag and can be shorter →
        // serve_timeout_override), also set the CLI's OWN per-engine readiness
        // cap(s) to match, lowering them when the override is shorter. `rocm serve --managed`
        // otherwise kills/fails a server that isn't ready within its default (5
        // min, EAI-7393), which a large model's cold load legitimately exceeds —
        // so extending only the harness's poll (`model_is_ready`) isn't enough;
        // the CLI would terminate the server first. Keeping them in lockstep
        // makes the big-model serve actually reach ready (vLLM verified on
        // MI300X with Qwen3.6-27B; AIM verified on Strix Halo with a 9B model's
        // cold-start HF download). Setting both vars unconditionally is harmless
        // — the unused one is a no-op for whichever engine isn't in play.
        if let Some(secs) = self.serve_timeout_override {
            env.push(("ROCM_CLI_VLLM_READY_TIMEOUT_SECS", secs.to_string().into()));
            env.push(("ROCM_CLI_AIM_READY_TIMEOUT_SECS", secs.to_string().into()));
        }
        env
    }

    /// Additional isolation for interactive sessions. The dashboard socket
    /// default is derived from HOME/XDG rather than the CLI AppPaths, so a PTY
    /// must not inherit the host daemon's socket location. Piped scenarios keep
    /// their historical HOME/XDG environment, including GPU/runtime defaults.
    pub fn pty_env(&self) -> Vec<(&'static str, std::ffi::OsString)> {
        let Some(root) = &self.isolated_root else {
            return Vec::new();
        };
        let home = root.path().join("home");
        let runtime = root.path().join("runtime");
        std::fs::create_dir_all(&home).expect("failed to create isolated HOME");
        std::fs::create_dir_all(&runtime).expect("failed to create isolated runtime dir");
        vec![
            ("HOME", home.into_os_string()),
            ("XDG_RUNTIME_DIR", runtime.into_os_string()),
        ]
    }

    pub fn isolate_cmd(&self, cmd: &mut std::process::Command) {
        for key in AMBIENT_ENV_TO_CLEAR {
            cmd.env_remove(key);
        }
        for (key, value) in self.isolate_env() {
            cmd.env(key, value);
        }
    }

    /// Create `link` as a directory link to `target`.
    ///
    /// Self-hosted Windows runners commonly lack `SeCreateSymbolicLinkPrivilege`,
    /// so a failed symlink falls back to a directory junction, which needs neither
    /// developer mode nor an elevated token and looks the same to the CLI.
    #[allow(unused_variables)]
    fn link_directory(target: &Path, link: &Path) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link)
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(target, link).or_else(|_| {
                let status = std::process::Command::new("cmd")
                    .args(["/C", "mklink", "/J"])
                    .arg(link)
                    .arg(target)
                    .status()?;
                if status.success() {
                    Ok(())
                } else {
                    Err(std::io::Error::other(format!(
                        "mklink /J exited with {status}"
                    )))
                }
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(std::io::Error::other(
                "directory links are unsupported here",
            ))
        }
    }

    /// Opt this scenario into the shared managed-runtime tree (see
    /// [`shared_runtimes_dir`]): replace its empty isolated `data/runtimes` with a
    /// directory link to the shared dir, so an `install sdk` here populates the
    /// shared tree once and later scenarios find the runtime already present.
    ///
    /// `data/python` — the managed, portable interpreter `install sdk` downloads
    /// before it can run `uv` at all — is NOT linked here, deliberately. The venv
    /// `install sdk` writes into the shared `runtimes` folder keeps a `bin/python`
    /// that is a link to that interpreter, so an isolated `data/python` leaves the
    /// shared runtime unusable (`runtime Python executable is missing`) for every
    /// scenario after the one that installed it — but the fix for that is
    /// [`e2e_cucumber::shared_runtime::python_install_dir_env`], which hands `uv`
    /// the pre-warm's own folder through `UV_PYTHON_INSTALL_DIR` in
    /// [`E2eWorld::isolate_env`] (rocm-cli#1260). Linking `data/python` as well
    /// would be a second, redundant route to the same folder, and the link is made
    /// before anything has created the shared tree's `python` folder — a dangling
    /// link `uv` then fails to `mkdir` over (`os error 183` on the Windows lane).
    /// See ROCMAI-1591.
    ///
    /// No-op when `E2E_SHARED_RUNTIMES_DIR` is unset (local runs stay fully
    /// isolated) or when a link can't be created (falls back to an isolated
    /// install). Only scenarios that need *a* runtime active should call this —
    /// never the clean-slate scenarios that assert "no CLI-managed runtimes".
    pub fn use_shared_runtimes(&self) {
        let Some(shared) = shared_runtimes_dir() else {
            return;
        };
        let Some(root) = &self.isolated_root else {
            return;
        };
        let data = root.path().join("data");
        if std::fs::create_dir_all(&data).is_err() {
            return;
        }
        let link = data.join("runtimes");
        let _ = std::fs::remove_dir_all(&link);
        if Self::link_directory(&shared, &link).is_err() {
            let _ = std::fs::create_dir_all(&link);
        }
    }

    /// Point this scenario's `data/runtimes` at a sibling folder inside its own
    /// isolated tree, and return that folder.
    ///
    /// The same shape as [`use_shared_runtimes`] without the shared tree: for
    /// scenarios that need to observe what the CLI does when its runtimes folder is
    /// reached through a link, but must not write anywhere a later run can see.
    pub fn link_runtimes_within_scenario(&self) -> std::io::Result<PathBuf> {
        let root = self
            .isolated_root
            .as_ref()
            .expect("scenario has no isolated root")
            .path();
        let data = root.join("data");
        std::fs::create_dir_all(&data)?;
        let real = data.join("real-runtimes");
        std::fs::create_dir_all(&real)?;
        let link = data.join("runtimes");
        let _ = std::fs::remove_dir_all(&link);
        Self::link_directory(&real, &link)?;
        Ok(real)
    }

    /// The `data/runtimes` folder this scenario's `rocm` commands read: a link to
    /// the shared tree when [`Self::use_shared_runtimes`] made one, a plain
    /// directory when it could not, and absent when the scenario never opted in.
    /// `None` only when the scenario has no isolated root, which `Default::default` always sets;
    /// the `Option` keeps a report from panicking over the evidence it is making.
    pub fn scenario_runtimes_dir(&self) -> Option<PathBuf> {
        self.isolated_root
            .as_ref()
            .map(|root| root.path().join("data").join("runtimes"))
    }

    /// The report of a `rocm runtimes activate <key>` that failed here: the CLI's
    /// failure plus what this scenario's runtimes folder holds, with a fresh
    /// `rocm runtimes list` taken after the failure (see
    /// [`e2e_cucumber::shared_runtime::activation_failure_report`]). One place for
    /// both activation sites, so each carries the same evidence.
    pub fn activation_failure_report(
        &self,
        key: &str,
        rc: i32,
        stdout: &str,
        stderr: &str,
    ) -> String {
        let (list_out, list_err, list_rc) = run_rocm(self, &["runtimes", "list"]);
        // A poisoned registry entry can make the list itself fail, and its stderr
        // is then the only account of why.
        let inventory = if list_rc == 0 {
            list_out
        } else {
            format!("`rocm runtimes list` failed (rc={list_rc})\n{list_out}\n{list_err}")
        };
        e2e_cucumber::shared_runtime::activation_failure_report(
            self.scenario_runtimes_dir().as_deref(),
            key,
            rc,
            stdout,
            stderr,
            &inventory,
        )
    }

    /// Point this scenario's config at a specific runtime in the shared tree.
    ///
    /// The shared tree is reached through a symlinked `data/runtimes`, but the
    /// config dir stays per-scenario — so the activation `xtask e2e-prewarm`
    /// performed is invisible here and every scenario starts with no active
    /// runtime. That was harmless only while the CLI could auto-select, which it
    /// stops doing as soon as the tree holds a second runtime (serve then fails
    /// with "no active ROCm runtime is configured"). Re-activating from the
    /// tree's own `active.json` makes the choice explicit and independent of how
    /// many runtimes the pre-warm has accumulated.
    ///
    /// Also writes the shared tree's `active.json`, because for a symlinked
    /// scenario that marker IS the shared one — the activation is not confined
    /// to this scenario's config.
    ///
    /// Best-effort: a no-op for local runs (no shared tree), and it does not
    /// fail the scenario when the tree names no runtime or the activation is
    /// refused. Both of those leave the serve that follows failing with "no
    /// active ROCm runtime is configured", and NEITHER precondition assertion
    /// can see it — `installed: none` reports an empty registry, not an
    /// unset active key, and `engines list` scans every manifest regardless of
    /// which is active. So say what happened on stderr instead of failing here:
    /// the serve's own failure is the one worth reading, and this is the line
    /// that explains it.
    pub fn activate_shared_runtime(&self) {
        let Some(shared) = shared_runtimes_dir() else {
            return;
        };
        let Some(key) = e2e_cucumber::shared_runtime::runtime_key_to_activate(&shared) else {
            eprintln!(
                "shared runtime: no runtime to activate in {}; a serve will fail unless exactly \
                 one is installed. Installed: {:?}",
                shared.display(),
                e2e_cucumber::shared_runtime::registry_runtime_keys(&shared)
            );
            return;
        };
        let (stdout, stderr, rc) = run_rocm(self, &["runtimes", "activate", &key]);
        if rc != 0 {
            eprintln!(
                "shared runtime: {}",
                self.activation_failure_report(&key, rc, &stdout, &stderr)
            );
        }
    }

    /// Plant a fake pre-existing (non-CLI) ROCm install in the scenario's isolated
    /// tree and record its path so `isolate_cmd` exports it as `ROCM_PATH`. The
    /// CLI's `detect_legacy_rocm_summary` treats any directory containing a known
    /// marker (here `.info/version`) as an unmanaged ROCm install, so `rocm
    /// examine` then reports it as pre-existing and suggests a managed install —
    /// on every platform, instead of depending on an ambient system `/opt/rocm`
    /// that exists on the MI300X box but not on the Strix Windows runner.
    pub fn plant_unmanaged_rocm(&mut self) {
        self.plant_unmanaged_rocm_reporting("6.0.0");
    }

    /// [`Self::plant_unmanaged_rocm`], with the version its `.info/version`
    /// reports chosen by the scenario — for the install preview's note about a
    /// host ROCm newer than the SDK it selects.
    pub fn plant_unmanaged_rocm_reporting(&mut self, version: &str) {
        let root = self.isolated_root.as_ref().expect("no isolated root");
        let rocm = root.path().join("legacy-rocm");
        std::fs::create_dir_all(rocm.join(".info")).expect("failed to create legacy rocm dir");
        std::fs::write(rocm.join(".info").join("version"), format!("{version}\n"))
            .expect("failed to write legacy rocm marker");
        self.legacy_rocm_path = Some(rocm);
    }

    /// Plant a Lemonade runtime whose llama.cpp backend install always fails, on
    /// a simulated host with one AMD GPU, so
    /// `@id:serve-lemonade-preparation-recovery` can pin the retry count and the
    /// terminal recovery guidance without a real GPU or a multi-gigabyte
    /// runtime download.
    ///
    /// This replaces two `#[cfg(feature = "e2e-test-hooks")]` branches: one in
    /// the Lemonade engine that failed the install on an environment variable,
    /// and one in `rocm serve` that waived its no-GPU pre-flight for the same
    /// variable. The failure now happens at the boundary a broken install fails
    /// at -- a non-zero `lemonade backends install` -- and the pre-flight runs
    /// unchanged against a host that has a GPU.
    ///
    /// **The runtime.** Black-box, like [`Self::register_mock_service`]: the
    /// manifest is plain JSON matching the engine's on-disk schema, not a typed
    /// import. `resolve_runtime` accepts it because it checks only that the
    /// manifest parses and that `lemond` is a file; no checksum, version or
    /// signature is on this path, so nothing here weakens a check the product
    /// performs. `env_id` is the one field that cannot be a sentinel: `serve`
    /// skips its own install only when `Detect` reports the id
    /// `managed_engine_runtime_id` builds for the pinned version, and a
    /// placeholder makes it quietly run the real install instead. So its
    /// version is read from the workspace pin file, `runtime-deps.toml`, the
    /// same file the product builds that id from, rather than copied.
    ///
    /// It goes under the scenario's own `data/engines/lemonade`, because this
    /// scenario does not call [`Self::use_shared_runtimes`]: with an empty
    /// runtimes registry the CLI resolves no env root, so `lemonade_root` is the
    /// isolated engine dir.
    ///
    /// **The GPU.** One KFD GPU node under a simulated host root
    /// (`ROCM_CLI_TEST_HOST_ROOT`), which is what `rocm serve`'s pre-flight
    /// counts. The root holds nothing else, so a GPU runner's real devices do
    /// not take part either. The host root is honoured only by the
    /// `e2e-test-hooks` build and re-roots Linux paths only, which is why the
    /// scenario is `@requires-os:linux`. The serve must therefore run through
    /// `run_rocm_with_scenario_env`.
    pub fn plant_failing_lemonade_runtime(&mut self) {
        let root = self
            .isolated_root
            .as_ref()
            .expect("no isolated root")
            .path()
            .to_owned();
        let engine = root.join("data").join("engines").join("lemonade");
        let runtime_dir = engine.join("runtime");
        // The fixture binaries go under `runtime/` and the manifest under
        // `manifests/`; `resolve_runtime` reads that manifest and requires its
        // `lemond` to be a file. The engine's launch creates its own state and
        // log directories, so they are not planted here.
        for dir in [&runtime_dir, &engine.join("manifests")] {
            std::fs::create_dir_all(dir)
                .unwrap_or_else(|e| panic!("failed to create {}: {e}", dir.display()));
        }

        // One fixture under both names; it takes its role from argv[0].
        let lemond = runtime_dir.join(e2e_cucumber::fixture_binary::fixture_target_name("lemond"));
        let lemonade = runtime_dir.join(e2e_cucumber::fixture_binary::fixture_target_name(
            "lemonade",
        ));
        install_fixture_binary_as("fake-lemonade", &[&lemond, &lemonade]);

        let version = e2e_cucumber::runtime_pins::pinned_version("lemonade");
        let manifest = serde_json::json!({
            // Mirrors `rocm_deps::lemonade_env_id`, which the engine and `rocm`
            // both use; the suite cannot import it. A drift sends `serve` to
            // the real multi-gigabyte install, and serve-18's refusal count
            // catches it only afterwards: it fails late, not fast.
            "env_id": format!("lemonade-embeddable-{version}"),
            "version": version,
            "runtime_dir": runtime_dir,
            "lemond": lemond,
            "lemonade": lemonade,
            "backend_recipe": "llamacpp",
            "backend_name": "rocm",
            "installed_at_unix_ms": 0,
        });
        let path = engine.join("manifests").join("runtime.json");
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&manifest).expect("manifest json"),
        )
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));

        let host_root = root.join("host-root");
        let node = host_root.join("sys/class/kfd/kfd/topology/nodes/1");
        std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
        std::fs::write(
            node.join("properties"),
            "cpu_cores_count 0\nsimd_count 120\ngfx_target_version 110001\n",
        )
        .expect("failed to write planted KFD node properties");
        self.command_env
            .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));

        // The engine prepares a runtime directory for `lemond` under
        // `XDG_RUNTIME_DIR`, falling back to the real `$HOME`. Give it one inside
        // the scenario, so the fake server writes nothing outside the isolated
        // tree and a runner whose `$HOME` is not writable still gets this far.
        let runtime = root.join("runtime");
        std::fs::create_dir_all(&runtime).expect("failed to create isolated runtime dir");
        self.command_env
            .push(("XDG_RUNTIME_DIR", runtime.into_os_string()));
    }

    /// Register the running mock server with the CLI by writing a managed-service
    /// record into the isolated services directory (`<data>/services/`), exactly
    /// as `rocm serve --managed` would. This lets `rocm services list` and the
    /// `local` chat provider discover the mock — so scenarios exercise the real
    /// binary instead of asserting against the test's own helper. Black-box: the
    /// record is plain JSON matching the CLI's on-disk schema, not a typed import
    /// from the rocm-cli crates. The schema itself lives in
    /// `mock_server::write_service_record_with`; this only supplies the World's
    /// own lifecycle defaults (a record kept alive by this test process).
    pub fn register_mock_service(&self) {
        self.register_mock_service_with(ServiceRecordOptions::default());
    }

    pub fn register_mock_service_with(&self, options: ServiceRecordOptions) {
        let root = self.isolated_root.as_ref().expect("no isolated root");
        let mock = self.mock.as_ref().expect("no mock server running");
        let model = self.model_name.as_deref().expect("no model name set");
        let port = mock.port();
        let services = root.path().join("data").join("services");

        // Keep the planted record live when the CLI overlays process liveness
        // during startup; this test process owns the mock server. Overrides
        // whatever PIDs the caller passed in `options` — the World always wants
        // a live-looking record, unlike `rocm-demo-env`'s supervisor-less one.
        let options = ServiceRecordOptions {
            supervisor_pid: std::process::id(),
            engine_pid: Some(std::process::id()),
            ..options
        };
        write_service_record_with(&services, model, port, options);
    }
}

impl Drop for E2eWorld {
    fn drop(&mut self) {
        // Restore any release-lifecycle side effects FIRST — most importantly the
        // Windows user PATH a scenario may have mutated — even if a step panicked
        // and left the scenario mid-way. `LifecycleState`'s own Drop does the
        // restoration; taking it here makes the ordering explicit.
        if let Some(lifecycle) = self.lifecycle.take() {
            drop(lifecycle);
        }
        // Kill/reap any interactive TUI child FIRST — before the mock server it
        // may be talking to stops and before the isolated dir it reads is
        // removed — so it never outlives the scenario or races teardown.
        if let Some(tui) = self.tui.take() {
            drop(tui);
        }
        if let Some(tui) = self.second_tui.take() {
            drop(tui);
        }
        // Stop the automation daemon before the isolated directory it writes its
        // state and logs into is removed, so it never outlives the scenario.
        if let Some(daemon) = self.automation_daemon.take() {
            drop(daemon);
        }
        // Let `service-cleanup-07`'s staged launch finish and join it, so its last
        // write lands while the isolated root still exists rather than panicking
        // in a detached thread after the TempDir below is gone. Dropping the
        // sender first disconnects the channel the thread is blocked on, so a
        // scenario that failed before the When step returns immediately instead of
        // waiting out that thread's receive timeout.
        self.launch_release.take();
        if let Some(stage) = self.launch_stage.take() {
            let _ = stage.join();
        }
        // A no-op when the scenario's stop already took it; otherwise it would
        // outlive the harness, since nothing else knows its PID.
        if let Some(mut process) = self.recorded_process.take() {
            let _ = process.kill();
            let _ = process.wait();
        }
        // The process the recorded one started: ended too when it is still the
        // process that was recorded, so a failed scenario does not leave it
        // running until its own timeout.
        if let Some(descendant) = self.recorded_descendant.take() {
            use e2e_cucumber::stray_process::{Leftover, RecordedState, leftover_action};
            let state = match rocm_core::identity_state(&descendant) {
                rocm_core::IdentityState::Matches => RecordedState::Same,
                rocm_core::IdentityState::Gone => RecordedState::Gone,
                rocm_core::IdentityState::Recycled => RecordedState::Reused,
                rocm_core::IdentityState::Indeterminate => RecordedState::Unconfirmed,
            };
            if leftover_action(state) == Leftover::Terminate {
                let _ = rocm_core::terminate_recorded_pid(&descendant);
            }
        }
        // A scenario that enabled a watcher started a real detached `rocm daemon`,
        // which only exits once the watcher is disabled. If a step failed first,
        // nothing else would stop it, and it would keep polling a config dir
        // that is about to be deleted.
        if self.isolated_root.is_some() {
            e2e::automations_steps::stop_leftover_helper(
                &self.app_paths(),
                self.helper_identity.take(),
            );
        }
        if let Some(mock) = self.mock.take() {
            mock.stop();
        }
        self.lemonade_protocol.take();
        self.artifact_server.take();
        self.paced_download_server.take();
        self.fake_lemond.take();
        // A scenario that ran `rocm serve --managed` left a DETACHED supervisor +
        // engine process (vLLM / llama-server) that outlives this harness — the
        // TempDir drop below removes the on-disk record but never kills those
        // processes, so on a persistent runner they accumulate and hold the GPU.
        // Stop every managed service recorded in this scenario's isolated root
        // before the directory is removed. Best-effort: this is teardown, so a
        // failed stop does not panic (which would abort the run); `audit_teardown`
        // records it, and what is still running, to `host-state.log` instead. The
        // serve retry, where a failed stop changes the next attempt's meaning,
        // reads the same status.
        if let Some(root) = &self.isolated_root {
            let env = self.isolate_env();
            let stops = stop_managed_services(root.path(), &env);
            audit_teardown(self.current_scenario.as_deref(), &stops);
        }
        // A scenario that made the audit directory read-only must give it back
        // before the TempDir below tries to remove it, even if a step panicked.
        #[cfg(unix)]
        if self.isolated_root.is_some() {
            e2e::automations_steps::restore_audit_dir_permissions(&self.app_paths().audit_dir());
        }
        // Likewise the telemetry socket's directory (dash-59).
        #[cfg(unix)]
        if let Some(root) = &self.isolated_root {
            e2e::dash_steps::restore_telemetry_socket_dir_permissions(root.path());
        }
        // `isolated_root` is a `TempDir`; its own Drop removes the directory.
    }
}

/// Stop every ROCm-managed service recorded under an isolated root's
/// `data/services/*.json`, so detached engine processes don't leak past the
/// scenario. Black-box: reads the service_id from each on-disk record and calls
/// `rocm services stop <id> --yes` with the same isolated env the scenario used.
///
/// Returns an account of what it found and how each stop went, one line per
/// service (see [`e2e_cucumber::join_stop_outcomes`]). A stop that failed quotes
/// the stop's stderr as one line, header first and cut to a maximum length (see
/// [`e2e_cucumber::stop_failure_summary`]), since stderr is where the stop says
/// why.
///
/// Teardown does not fail on it — a failure to stop is unfortunate there — but
/// passes it to `audit_teardown`, which records a stop that left a service
/// running (the markers are `e2e_cucumber::host_state`'s). The serve retry quotes
/// it, because there this is the load-bearing step: if no record existed yet, or
/// the stop failed, the next attempt runs against a device the previous one still
/// owns, and the run must say so rather than let it look like a genuinely broken
/// serve.
fn stop_managed_services(
    root: &std::path::Path,
    env: &[(&'static str, std::ffi::OsString)],
) -> String {
    let services_dir = root.join("data").join("services");
    let entries = match std::fs::read_dir(&services_dir) {
        Ok(entries) => entries,
        Err(error) => {
            return format!(
                "{}: {} ({error})",
                e2e_cucumber::host_state::NO_SERVICE_RECORDS,
                services_dir.display()
            );
        }
    };
    let mut outcomes = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            outcomes.push(format!(
                "{}: {}",
                path.display(),
                e2e_cucumber::host_state::RECORD_UNREADABLE
            ));
            continue;
        };
        let Ok(record) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            outcomes.push(format!(
                "{}: {}",
                path.display(),
                e2e_cucumber::host_state::RECORD_UNPARSABLE
            ));
            continue;
        };
        let Some(service_id) = record.get("service_id").and_then(|v| v.as_str()) else {
            outcomes.push(format!(
                "{}: {}",
                path.display(),
                e2e_cucumber::host_state::RECORD_NO_SERVICE_ID
            ));
            continue;
        };
        // The planted mock record has no real process to stop; skip it.
        if service_id == "e2e-mock" {
            continue;
        }
        let mut cmd = std::process::Command::new(rocm_binary());
        cmd.args(["services", "stop", service_id, "--yes"]);
        for key in AMBIENT_ENV_TO_CLEAR {
            cmd.env_remove(key);
        }
        // The scenario's own environment (`E2eWorld::isolate_env`), not a rebuilt
        // subset of it: the cache directory in particular is not always
        // `root/cache` (a CI lane redirects it to a shared dir, see `cache_dir_for`),
        // so a hand-rolled copy runs the stop against a different cache
        // directory than the scenario used.
        for (key, value) in env {
            cmd.env(key, value);
        }
        outcomes.push(match cmd.output() {
            Ok(out) if out.status.success() => format!("{service_id}: stopped"),
            Ok(out) => format!(
                "{service_id}: {} (rc={}) {}",
                e2e_cucumber::host_state::STOP_FAILED,
                out.status.code().unwrap_or(-1),
                e2e_cucumber::stop_failure_summary(&String::from_utf8_lossy(&out.stderr))
            ),
            Err(error) => format!(
                "{service_id}: {} ({error})",
                e2e_cucumber::host_state::STOP_NOT_RUN
            ),
        });
    }
    if outcomes.is_empty() {
        return format!(
            "{} in {}",
            e2e_cucumber::host_state::NO_SERVICES_RECORDED,
            services_dir.display()
        );
    }
    e2e_cucumber::join_stop_outcomes(&outcomes)
}

/// Record, without failing anything, what a scenario's teardown left running.
///
/// A serve that cannot get a port or the device usually meets what a previous
/// scenario's engine left behind, and nothing else says which scenario that was:
/// the stop result is otherwise unread, and the leaked-engine scan
/// (`.github/scripts/gpu-preflight.sh` calling `scripts/reclaim-gpu.sh
/// --assert-clear`) runs once before the suite starts. Entries land in
/// `host-state.log` in the results directory, which CI uploads, so the engine
/// that outlived a scenario is named next to the scenario. The host is read once,
/// right after the stops, so an engine that is still exiting shows up; the next
/// serve step's own listing (`ensure_serve_port_free`) says whether it was gone
/// by then. A scenario that launched nothing is skipped before the host is read,
/// which is most of them.
///
/// The read happens on a thread of its own (see
/// `e2e_cucumber::host_state::audit_teardown_in_background`): this runs in a
/// `Drop`, on the thread the whole suite is polled on. `run_suite` waits for
/// the threads still running once the run is over.
fn audit_teardown(scenario: Option<&str>, stop_outcomes: &str) {
    e2e_cucumber::host_state::audit_teardown_in_background(
        results_path(),
        scenario.unwrap_or("scenario").to_owned(),
        stop_outcomes.to_owned(),
    );
}

// ── Shared helpers ─────────────────────────────────────────────────

/// The suite's artifact directory.
///
/// This is the ONLY path CI uploads (see the `upload-artifact` steps in
/// `.github/workflows/e2e-selfhosted.yml`), so anything a failure needs to
/// survive the run has to be written under here; a scenario's own isolated
/// `TempDir` is gone by the time the artifact is collected.
///
/// Unlike [`results_dir`] this only computes the path and never creates it, so
/// it is safe to call from a failure path where a second panic would replace the
/// report being written.
pub fn results_path() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/results"))
}

pub fn rocm_binary() -> String {
    std::env::var("ROCM_CLI_BINARY").unwrap_or_else(|_| "rocm".to_string())
}

/// The `rocmd` a rocmd-backed scenario drives.
///
/// Unlike [`rocm_binary`] there is no fallback to `PATH`: the harness must be
/// told which build to pair with the `rocm` under test, or it could silently
/// test a different `rocmd`.
pub fn rocmd_binary() -> PathBuf {
    let configured = std::env::var_os("ROCM_CLI_ROCMD_BINARY").unwrap_or_else(|| {
        panic!(
            "this rocmd-backed scenario requires ROCM_CLI_ROCMD_BINARY; when using a prebuilt \
             ROCM_CLI_BINARY, provide the matching prebuilt rocmd path explicitly"
        )
    });
    let configured = PathBuf::from(configured);
    configured.canonicalize().unwrap_or_else(|error| {
        panic!(
            "failed to resolve ROCM_CLI_ROCMD_BINARY {}: {error}",
            configured.display()
        )
    })
}

/// Plants the `[[bin]]` fixture `name` (see `e2e_cucumber::fixture_binary`)
/// at the exact path `dest`.
///
/// Parent dirs are created as needed. Shared so the three stand-ins
/// (`fake-tailscale`, `fake-uv`, `fake-python`) don't each repeat the same
/// create-then-write body.
///
/// Lives here rather than in `e2e_cucumber::fixture_binary` because it needs
/// `rocm_core::fake_executable::write_fake_executable` to avoid reopening the
/// `ETXTBSY` race a plain `std::fs::copy` would — holding a write fd on `dest`
/// for the duration of the copy is exactly the window that race exploits —
/// and `rocm-core` is a dev-dependency this crate's library target cannot
/// reach, only this test binary.
pub fn install_fixture_binary(name: &str, dest: &Path) {
    install_fixture_binary_as(name, &[dest]);
}

/// [`install_fixture_binary`] under several names, reading the fixture once.
pub fn install_fixture_binary_as(name: &str, dests: &[&Path]) {
    let contents = std::fs::read(e2e_cucumber::fixture_binary::fixture_binary(name))
        .unwrap_or_else(|e| panic!("failed to read the {name} stand-in: {e}"));
    for dest in dests {
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
        }
        rocm_core::fake_executable::write_fake_executable(dest, &contents).unwrap_or_else(|e| {
            panic!(
                "failed to install the {name} stand-in at {}: {e}",
                dest.display()
            )
        });
    }
}

/// Spawn the real `rocm` binary with the scenario's isolated env.
///
/// Returns `(stdout, stderr, rc)`. Every scenario goes through here, so this is
/// also where each invocation is recorded for the command-coverage report.
pub fn run_rocm(world: &E2eWorld, args: &[&str]) -> (String, String, i32) {
    let binary = rocm_binary();
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

/// Like [`run_rocm`], but gives up after `timeout` instead of blocking forever.
///
/// [`run_rocm`] uses `Command::output`, which waits for the pipes to close. A
/// `rocm serve --managed` that leaves a supervisor holding an inherited pipe, or
/// that never returns, therefore stalls the whole lane with no report. Here the
/// child writes to files, so an inherited handle cannot keep us waiting, and the
/// child is killed once the deadline passes. A timeout is reported as rc `-1`
/// with a note appended to stderr.
pub fn run_rocm_bounded(
    world: &E2eWorld,
    args: &[&str],
    timeout: std::time::Duration,
) -> (String, String, i32) {
    run_rocm_bounded_with_env(world, args, &[], timeout)
}

/// Like [`run_rocm_bounded`], but sets `envs` on the child on top of the
/// scenario's isolated env, for a value that must not appear in the recorded
/// argv (an endpoint API key).
pub fn run_rocm_bounded_with_env(
    world: &E2eWorld,
    args: &[&str],
    envs: &[(&str, &str)],
    timeout: std::time::Duration,
) -> (String, String, i32) {
    run_rocm_bounded_in(
        &world.isolate_env(),
        world.current_scenario.as_deref(),
        args,
        envs,
        timeout,
    )
}

/// [`run_rocm_bounded_with_env`] with the scenario's environment and name
/// passed in rather than read from the world, for steps that run commands from
/// several threads at once.
pub fn run_rocm_bounded_in(
    env: &[(&'static str, std::ffi::OsString)],
    scenario: Option<&str>,
    args: &[&str],
    envs: &[(&str, &str)],
    timeout: std::time::Duration,
) -> (String, String, i32) {
    use std::process::Stdio;

    let binary = rocm_binary();
    let dir = tempfile::tempdir().expect("temp dir for bounded command output");
    let out_path = dir.path().join("stdout");
    let err_path = dir.path().join("stderr");
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    for key in AMBIENT_ENV_TO_CLEAR {
        cmd.env_remove(key);
    }
    for (key, value) in env {
        cmd.env(key, value);
    }
    cmd.envs(envs.iter().copied());
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::from(
        std::fs::File::create(&out_path).expect("stdout file"),
    ));
    cmd.stderr(Stdio::from(
        std::fs::File::create(&err_path).expect("stderr file"),
    ));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    let deadline = std::time::Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait on rocm") {
            break Some(status);
        }
        if std::time::Instant::now() >= deadline {
            timed_out = true;
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    };
    let rc = status.and_then(|s| s.code()).unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&std::fs::read(&out_path).unwrap_or_default()).to_string();
    let mut stderr =
        String::from_utf8_lossy(&std::fs::read(&err_path).unwrap_or_default()).to_string();
    if timed_out {
        stderr = format!(
            "{stderr}\n`rocm {}` did not return within {}s and was killed\n",
            args.join(" "),
            timeout.as_secs()
        );
    }
    record_command(scenario, args, rc, &stdout);
    (stdout, stderr, rc)
}

/// Run `rocm`, returning stdout, and panic with the full diagnostic bundle
/// ([`cli_failure_report`]) if it exits non-zero.
///
/// Use this instead of asserting on [`run_rocm`]'s `rc` by hand — that idiom is
/// what left a failed step undiagnosable in EAI-8031.
pub fn run_rocm_ok(world: &E2eWorld, args: &[&str]) -> String {
    let (stdout, stderr, rc) = run_rocm(world, args);
    assert!(
        rc == 0,
        "{}",
        cli_failure_report(args, rc, &stdout, &stderr)
    );
    stdout
}

/// The two folders `rocm storage report` measures that other tools share: the
/// scenario's own empty `uv` cache and Hugging Face home.
///
/// Without them the report walks the host's real `~/.cache/uv` and
/// `~/.cache/huggingface`, which hold gigabytes on a runner or a workstation.
/// The walk runs inside a step, and a step blocks the one thread every
/// concurrent scenario is polled on, so a slow walk stalled every dashboard
/// scenario beside it for minutes (see [`e2e_cucumber::polled_deadline`]). The
/// shared-cache lanes point both at one persistent directory (see
/// [`E2eWorld::isolate_env`]); this overrides that too, because the report
/// scenarios assert on the report's own rows and none of them wants a model
/// cache in it.
pub fn storage_report_cache_dirs(world: &E2eWorld) -> (PathBuf, PathBuf) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path();
    (root.join("uv-cache"), root.join("hf-home"))
}

/// Run `rocm storage report` against this scenario's own copies of the caches
/// it shares with other tools ([`storage_report_cache_dirs`]), and panic with
/// the diagnostic bundle if it exits non-zero.
pub fn run_storage_report(world: &E2eWorld) -> String {
    let (uv, hf) = storage_report_cache_dirs(world);
    let (uv, hf) = (uv.display().to_string(), hf.display().to_string());
    let args = ["storage", "report"];
    let (stdout, stderr, rc) = run_rocm_with_env(
        world,
        &args,
        &[("UV_CACHE_DIR", uv.as_str()), ("HF_HOME", hf.as_str())],
    );
    assert!(
        rc == 0,
        "{}",
        cli_failure_report(&args, rc, &stdout, &stderr)
    );
    stdout
}

/// [`run_rocm_ok`] that lets an SDK preview fail only with `dry_run_refusal:`.
///
/// For a scenario about what an earlier-layout plan resolved, not about the GPU
/// target. That layout takes its exact target from the host, so on a host with no
/// matching GPU the preview prints its whole plan and then exits non-zero with a
/// `dry_run_refusal:` line, the refusal a real install makes (scenario runtime-34
/// asserts that itself). Any other failure still fails the step.
pub fn run_rocm_sdk_plan(world: &E2eWorld, args: &[&str]) -> String {
    let (stdout, stderr, rc) = run_rocm(world, args);
    assert!(
        rc == 0 || stdout.contains("\n  dry_run_refusal:"),
        "{}",
        cli_failure_report(args, rc, &stdout, &stderr)
    );
    stdout
}

/// Like [`run_rocm`], but writes `stdin` to the child's standard input and sets
/// extra environment variables on the child.
///
/// Used by scenarios that drive a command reading from stdin — e.g. `config
/// set-provider-key`, which reads the secret from stdin non-interactively. The
/// scenario can then assert on both the exit code and that the piped secret is
/// never echoed back. `envs` lets a scenario also control the child's environment
/// (e.g. point the secret store at an unreachable D-Bus so the save deterministically
/// fails), applied on top of the scenario's isolated config/data/cache env.
pub fn run_rocm_with_stdin(
    world: &E2eWorld,
    args: &[&str],
    stdin: &str,
    envs: &[(&str, &str)],
) -> (String, String, i32) {
    use std::io::Write as _;
    use std::process::Stdio;

    let binary = rocm_binary();
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    child
        .stdin
        .take()
        .expect("child stdin was not piped")
        .write_all(stdin.as_bytes())
        .expect("failed to write to child stdin");
    let output = child
        .wait_with_output()
        .unwrap_or_else(|e| panic!("failed to wait on {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

/// Like [`run_rocm`], but with extra environment variables set on the child.
///
/// Used by scenarios that must control the device environment the CLI and engine
/// see — e.g. masking every GPU via `HIP_VISIBLE_DEVICES=""` to prove a
/// GPU-required serve is refused. The vars are applied on top of the scenario's
/// isolated config/data/cache env.
pub fn run_rocm_with_env(
    world: &E2eWorld,
    args: &[&str],
    envs: &[(&str, &str)],
) -> (String, String, i32) {
    run_rocm_with_env_and_unset(world, args, envs, &[])
}

/// Shell variables cleared from every command a scenario runs, and from the
/// shell a PTY session inherits.
///
/// An activated Python environment (`VIRTUAL_ENV`) makes `rocm diagnose` print a
/// hint on stderr, and the other two change which Python the CLI uses and where
/// it looks for its own environments. A scenario that wants one sets it through
/// `command_env`.
pub const AMBIENT_ENV_TO_CLEAR: [&str; 3] = [
    "VIRTUAL_ENV",
    "ROCM_CLI_PYTHON",
    rocm_core::ENGINE_ENVS_ROOT_ENV,
];

/// Like [`run_rocm_with_env`], but first removes each of `unset` from the env.
///
/// For a scenario about what the CLI resolves when one of the
/// `ROCM_CLI_*_DIR` settings is left out. Everything the scenario keeps set
/// still points inside its isolated root.
pub fn run_rocm_with_env_and_unset(
    world: &E2eWorld,
    args: &[&str],
    envs: &[(&str, &str)],
    unset: &[&str],
) -> (String, String, i32) {
    let binary = rocm_binary();
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    for key in unset {
        cmd.env_remove(key);
    }
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

/// Runs `command` as the assistant's `rocm_command` tool does.
///
/// It goes through the hidden `rocm mcp-call` the chat and the dashboard use,
/// and returns what the command printed, then what `mcp-call` wrote to stderr,
/// then its exit code.
///
/// The printed text is the tool result's `structuredContent.stdout`. It is empty
/// when the call failed or its result is not JSON, so a scenario that expects
/// output fails on that rather than on a parse error here, and the stderr says
/// why.
pub fn run_assistant_rocm_command(
    world: &E2eWorld,
    command: &[&str],
    envs: &[(&str, &str)],
) -> (String, String, i32) {
    let arguments = serde_json::json!({ "args": command }).to_string();
    let (stdout, stderr, rc) = run_rocm_with_env(
        world,
        &["mcp-call", "rocm_command", "--arguments-json", &arguments],
        envs,
    );
    let printed = serde_json::from_str::<serde_json::Value>(&stdout)
        .ok()
        .and_then(|result| {
            result["structuredContent"]["stdout"]
                .as_str()
                .map(str::to_owned)
        })
        .unwrap_or_default();
    (printed, stderr, rc)
}

/// Like [`run_rocm`], but without `ROCM_CLI_DATA_DIR`, so the CLI has to work
/// out its data folder from its own settings file as it does for a user who
/// never set it.
///
/// The home directory is pointed inside the scenario's sandbox as well, so the
/// default data folder the CLI falls back to (`~/.rocm`) is never the real
/// one on the runner.
pub fn run_rocm_without_data_dir_override(
    world: &E2eWorld,
    args: &[&str],
) -> (String, String, i32) {
    let binary = rocm_binary();
    let home = world
        .isolated_root
        .as_ref()
        .expect("scenario has an isolated root")
        .path()
        .join("home");
    std::fs::create_dir_all(&home).expect("failed to create sandbox home");
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    cmd.env_remove("ROCM_CLI_DATA_DIR");
    cmd.env("HOME", &home);
    cmd.env("USERPROFILE", &home);
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

/// Run `rocm` with the behavioral fixture established by a Given step, then
/// consume it so it cannot leak into a later action in the same scenario.
pub fn run_rocm_with_scenario_env(world: &mut E2eWorld, args: &[&str]) -> (String, String, i32) {
    run_rocm_with_scenario_env_unsetting(world, args, &[])
}

/// [`run_rocm_with_scenario_env`] with each of `unset` removed from the
/// child's environment.
///
/// For a scenario whose answer a variable the runner may carry would change
/// (a device mask on a GPU runner, say). A variable the scenario sets itself
/// must not be in `unset`: removing runs last, so it would drop the
/// scenario's own value.
pub fn run_rocm_with_scenario_env_unsetting(
    world: &mut E2eWorld,
    args: &[&str],
    unset: &[&str],
) -> (String, String, i32) {
    for (key, _) in &world.command_env {
        assert!(
            !unset.contains(key),
            "{key} is both set by the scenario and in `unset`"
        );
    }
    let (mut cmd, binary) = scenario_command(world, args);
    for key in unset {
        cmd.env_remove(key);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    scenario_command_result(world, args, &output)
}

/// [`run_rocm_with_scenario_env`] for a run that may take long, waited for on
/// a blocking thread instead of the one the whole suite is polled on.
///
/// The cucumber run is one future under `block_on` (see `main`), so a
/// synchronous wait inside a step stops every other concurrent scenario for as
/// long as it lasts. A fix that waits out its one-minute timeout (diagnose-68)
/// stalled the TUI scenarios running beside it past their own wall-clock caps
/// ("the harness left this step unpolled"). The same reason
/// `probe_device_memory` in `serving_steps.rs` runs on `spawn_blocking`.
pub async fn run_rocm_with_scenario_env_off_executor(
    world: &mut E2eWorld,
    args: &[&str],
) -> (String, String, i32) {
    let (mut cmd, binary) = scenario_command(world, args);
    let output = tokio::task::spawn_blocking(move || cmd.output())
        .await
        .unwrap_or_else(|e| panic!("the thread running {binary} failed: {e}"))
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    scenario_command_result(world, args, &output)
}

/// The `rocm` command [`run_rocm_with_scenario_env`] runs, with the scenario's
/// fixture moved into it, and the binary's name for messages.
fn scenario_command(world: &mut E2eWorld, args: &[&str]) -> (std::process::Command, String) {
    let binary = rocm_binary();
    // A binary given as a relative path was meant relative to this process's
    // directory, not to the scenario's, so it is made absolute before the child
    // moves. A bare name (`rocm`, found on `PATH`) stays as it is, even if the
    // harness's directory happens to hold a file of that name.
    let program = if world.command_dir.is_some() {
        e2e_cucumber::binary_path::program_for_moved_child(&binary, |path| {
            std::fs::canonicalize(path)
        })
    } else {
        PathBuf::from(&binary)
    };
    let mut cmd = std::process::Command::new(program);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    for key in std::mem::take(&mut world.command_env_remove) {
        cmd.env_remove(key);
    }
    for (key, value) in std::mem::take(&mut world.command_env) {
        cmd.env(key, value);
    }
    if let Some(dir) = world.command_dir.take() {
        cmd.current_dir(dir);
    }
    (cmd, binary)
}

/// `(stdout, stderr, rc)` of a finished scenario command, recorded for the
/// command-coverage report.
fn scenario_command_result(
    world: &E2eWorld,
    args: &[&str],
    output: &std::process::Output,
) -> (String, String, i32) {
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

/// Append one `rocm` invocation to `results/commands.jsonl` so the consolidated
/// report can build a command × platform coverage table tied to real results.
/// Best-effort: a recording failure must never fail a scenario.
fn record_command(scenario: Option<&str>, args: &[&str], rc: i32, stdout: &str) {
    use std::io::Write as _;
    let subcommand = derive_subcommand(args);
    let model = positional_model(args);
    // The full command as executed, so the coverage table shows the real
    // invocation (including the `--engine <value>` the signature strips).
    let command = format!("rocm {}", args.join(" "));
    // The engine that actually ran: the explicit `--engine` value if given, else
    // — for `serve` only — the engine the CLI resolved itself (parsed from the
    // serve plan's `engine: <name>` line), flagged so the report can show
    // "<engine> (default)". Restricted to `serve` so an `engine:` line in some
    // other command's output (e.g. `services list`) is never misattributed.
    let (engine, engine_is_default) = match flag_value(args, "--engine") {
        Some(e) => (Some(e), false),
        None if args.first() == Some(&"serve") => (resolved_engine(stdout), true),
        None => (None, false),
    };
    let record = serde_json::json!({
        "scenario": scenario,
        "argv": args,
        "rc": rc,
        "subcommand": subcommand,
        "command": command,
        "model": model,
        "engine": engine,
        "engine_is_default": engine_is_default,
    });
    let dir = results_path();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    if let Ok(mut line) = serde_json::to_string(&record) {
        line.push('\n');
        // Append; concurrent scenarios each add their own lines.
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("commands.jsonl"))
        {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

/// The signature used to group invocations in the coverage table: the leading
/// subcommand plus the flags that materially change behaviour (e.g. `--engine`,
/// `--managed`), but not values like the model name (shown in its own column).
fn derive_subcommand(args: &[&str]) -> String {
    // First non-flag token(s): most rocm subcommands are one word (`serve`,
    // `examine`, `chat`), a few are two (`install sdk`, `services list`,
    // `runtimes activate`).
    let words: Vec<&str> = args
        .iter()
        .take_while(|a| !a.starts_with('-'))
        .copied()
        .collect();
    let base = match words.as_slice() {
        [] => "rocm".to_string(),
        [one] => (*one).to_string(),
        [first, second, ..] => format!("{first} {second}"),
    };
    // Note the behaviour-shaping flags so `serve` vs `serve --engine vllm` vs
    // `serve` (default engine) are distinct rows.
    let mut sig = format!("rocm {base}");
    if args.contains(&"--engine") {
        sig.push_str(" --engine");
    } else if base == "serve" {
        sig.push_str(" (default engine)");
    }
    sig
}

/// The engine the CLI resolved on its own, parsed from a serve plan's
/// `engine: <name>` line in stdout. Used only when no explicit `--engine` was
/// passed, to record the engine a default serve actually used. Best-effort:
/// `None` when there is no such line (non-serve commands, or serve output that
/// failed before printing a plan).
fn resolved_engine(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .find_map(|l| l.trim().strip_prefix("engine:"))
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Value following `flag` in argv, if present (e.g. the engine after `--engine`).
fn flag_value(args: &[&str], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| *a == flag)
        .and_then(|i| args.get(i + 1))
        .map(|s| (*s).to_string())
}

/// The model positional for model-taking subcommands (`serve <model>`). Returns
/// the first non-flag token after the subcommand that looks like a model ref.
fn positional_model(args: &[&str]) -> Option<String> {
    // Only `serve` takes a model positional in this suite.
    if args.first() != Some(&"serve") {
        return None;
    }
    args.iter()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .map(|s| (*s).to_string())
}

/// How long a single inference request may take before the harness gives up.
///
/// This bounds the test's wall-clock, not the product: a genuinely hung backend
/// (e.g. EAI-7052, lemonade falling back to Vulkan) would otherwise block the
/// HTTP call forever and let a known-bug scenario run until the CI job limit.
/// Capping it turns the hang into a prompt failure — exactly the expected
/// outcome for an `@expected-failure` scenario. 10s is ample for a small model
/// that is already loaded (serve readiness is waited for separately) to answer a
/// one-word prompt; override with `E2E_INFERENCE_TIMEOUT_SECS` if needed.
fn inference_timeout_secs() -> u64 {
    std::env::var("E2E_INFERENCE_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10)
}

/// The inference client timeout for a specific scenario. A large model in eager
/// mode (e.g. the 27B `@serve-timeout:2400` nightly scenario) can take far longer
/// than the 10s default just to produce its FIRST token — the model is loaded,
/// but prefill+generation for a cold BF16 27B exceeds 10s, so the flat cap aborts
/// the POST with "error sending request" (a client timeout, not a server fault;
/// this is why a manual `curl -m 60` passed while the suite failed). A scenario
/// that declared a long serve-readiness budget via `@serve-timeout` clearly runs
/// a heavy model, so give its inference the same headroom — floor the timeout at
/// the serve override. Normal/known-bug scenarios have no override and keep the
/// fast 10s fail-fast (which the EAI-7052 hang-detection relies on).
fn inference_timeout_for(world: &E2eWorld) -> u64 {
    inference_timeout_secs().max(world.serve_timeout_override.unwrap_or(0))
}

/// POST one chat completion to the scenario's served model, returning the
/// decoded response.
///
/// The model is discovered over `/models` from `world.model_name`, so a router
/// listing several models is not chatted with at its first entry.
///
/// `tools` is merged into the request body for the tool-definitions scenario.
/// `thinking` says whether a reasoning model may think first; see
/// [`e2e_cucumber::chat_request::Thinking`]. The exchange itself lives in
/// [`e2e_cucumber::chat_request`], which runs it off the scenario-polling thread
/// so a step blocked on a `rocm` command elsewhere cannot time it out.
///
/// When every attempt fails, the panic carries the scenario's service log and
/// the router's `/health` next to the attempts' diagnostics (see
/// [`e2e_cucumber::serve_log::chat_failure_evidence`]): the log is archived
/// here because teardown stops the service and deletes it.
///
/// Retries once on a TRANSPORT failure of either request, and only for a
/// scenario expected to PASS — the same rule the serve relaunch uses. The FIRST
/// inference after a serve pays a cold start (weights paged in on demand), and
/// on a busy runner that has exceeded the flat inference timeout even though
/// the steady-state request on the very same host takes ~1s: run 30614673685
/// (Strix-Windows) failed this at exactly 10.000s while the next scenario's chat
/// answered in 1.4s. The aborted attempt still leaves the model resident, so the
/// retry runs warm. A known-bug scenario keeps its single attempt so hang
/// detection stays as prompt as `inference_timeout_secs` documents.
pub async fn request_chat_completion(
    world: &mut E2eWorld,
    prompt: &str,
    tools: Option<serde_json::Value>,
    thinking: e2e_cucumber::chat_request::Thinking,
) -> serde_json::Value {
    let endpoint = world.endpoint.clone().expect("no endpoint configured");
    // Only the FIRST attempt gets this scenario's full (possibly `@serve-timeout`
    // -inflated) budget; the retry is capped at the flat default. The retry's
    // whole premise is that it runs WARM, so it has no use for headroom that
    // exists solely to cover a cold first token — and granting it would let one
    // step spend 2x2400s on the large-model nightly scenario and blow the job's
    // 90-minute limit, losing the results of every scenario behind it. This is
    // the same job-level protection the serve relaunch gets from its run-wide
    // `relaunch_budget`, expressed as a per-attempt cap instead of a shared one.
    let first = std::time::Duration::from_secs(inference_timeout_for(world));
    let retry = std::time::Duration::from_secs(inference_timeout_secs());
    let budgets = if world.expect_xfail {
        vec![first]
    } else {
        vec![first, retry]
    };
    let failure = match e2e_cucumber::chat_request::request_chat_completion(
        &endpoint,
        world.model_name.as_deref(),
        prompt,
        tools,
        thinking,
        &budgets,
    )
    .await
    {
        Ok(response) => return response,
        Err(failure) => failure,
    };
    let (services_dir, scenario) = world.chat_evidence_inputs();
    let evidence = chat_failure_report(&services_dir, &scenario, &endpoint).await;
    panic!("{failure}\n{evidence}");
}

/// What a failed chat step quotes besides its own message.
///
/// That is the service's log, the router's health and the listeners and engine
/// processes at that moment ([`e2e_cucumber::serve_log::chat_failure_evidence`],
/// [`e2e_cucumber::host_state`]).
///
/// A server that answers with an error body is a failure the request helper
/// does not raise, so the steps that assert on the body call this as well.
///
/// Takes the two values it reads from the world (see
/// [`E2eWorld::chat_evidence_inputs`]) rather than the world itself: the world
/// holds handles that are not `Sync`, so an `async fn` borrowing it across an
/// await is not `Send`, which `clippy::future_not_send` rejects here.
pub async fn chat_failure_report(
    services_dir: &std::path::Path,
    scenario: &str,
    endpoint: &str,
) -> String {
    let evidence = e2e_cucumber::serve_log::chat_failure_evidence(
        endpoint,
        services_dir,
        &results_path(),
        scenario,
    )
    .await;
    let host_state = e2e_cucumber::host_state::capture_async()
        .await
        .render("at failure");
    format!("{evidence}\n{host_state}")
}

/// The chat of the scenarios that only assert a reply from the right model.
///
/// It asks for no thinking, which on a small reasoning model is what keeps the
/// reply inside the inference budget (see
/// [`e2e_cucumber::chat_request::Thinking`]).
pub async fn send_chat(world: &mut E2eWorld) {
    let response = request_chat_completion(
        world,
        "Hello",
        None,
        e2e_cucumber::chat_request::Thinking::Off,
    )
    .await;
    world.chat_response = Some(response);
}

// ── Runner ─────────────────────────────────────────────────────────

fn results_dir() -> PathBuf {
    let dir = results_path();
    std::fs::create_dir_all(&dir).expect("failed to create results directory");
    dir
}

/// Load the per-scenario expectation matrix that lives next to the features.
fn load_expectations() -> e2e_cucumber::expectation::Expectations {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/expectations.toml");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read expectations.toml ({path}): {e}"));
    e2e_cucumber::expectation::Expectations::parse(&text)
        .unwrap_or_else(|e| panic!("failed to parse expectations.toml: {e}"))
}

/// Stack for the thread that drives the whole suite.
///
/// The cucumber run is one future polled by `block_on` on the calling thread, so
/// every step future, and the evidence-gathering futures a failing serve step
/// awaits, is held on that thread's stack. Windows gives a main thread 1 MiB
/// against 8 MiB on Linux, and a stalled serve-06 overflowed it (#1003) instead
/// of reporting a failure. A spawned thread's stack is whatever is asked for here.
const SUITE_STACK_BYTES: usize = 64 * 1024 * 1024;

fn main() {
    let suite = std::thread::Builder::new()
        .name("e2e-suite".to_owned())
        .stack_size(SUITE_STACK_BYTES)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to build the tokio runtime")
                .block_on(run_suite());
        })
        .expect("failed to spawn the e2e suite thread");
    if let Err(payload) = suite.join() {
        std::panic::resume_unwind(payload);
    }
}

// `block_on` needs no `Send`, and the cucumber writers held across awaits are not.
#[allow(clippy::future_not_send)]
async fn run_suite() {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use cucumber::writer::{self, Stats as _};
    use e2e_cucumber::capability::host_capability;
    use e2e_cucumber::expectation::{
        Expectation, ScenarioDecl, lifecycle_lane_includes, resolve, unmatched_also_run_ids,
    };
    use e2e_cucumber::lane_verdict;
    use e2e_cucumber::monotonic_clock::MonotonicClockWriter;

    let dir = results_dir();

    // Baseline for the diagnostics log the lane uploads; see the `run()` boundary
    // below and `harness_diagnostics` for what it is answering.
    e2e_cucumber::harness_diagnostics::record_startup(&dir);
    let json_file =
        std::fs::File::create(dir.join("report.json")).expect("failed to create report.json");
    let junit_file =
        std::fs::File::create(dir.join("junit.xml")).expect("failed to create junit.xml");

    // Probe the host once and load the xfail matrix. Every scenario's outcome
    // (pass / xfail / skip) is resolved from these two inputs + its tags —
    // replacing the old global @expected-failure tag filter.
    let cap = host_capability();
    // Leaked so both the `filter_run` closure and the `before` hook (which sets
    // the per-scenario serve-timeout override) can borrow it for 'static.
    let matrix: &'static e2e_cucumber::expectation::Expectations =
        Box::leak(Box::new(load_expectations()));
    // Expensive `@nightly` scenarios (e.g. the large-model serve) are skipped
    // unless the nightly workflow opts in via `E2E_INCLUDE_NIGHTLY`, keeping the
    // per-PR / on-demand GPU run fast.
    let include_nightly = std::env::var_os("E2E_INCLUDE_NIGHTLY").is_some_and(|v| v == "1");
    // Expensive, OS-mutating `@lifecycle` scenarios (packaging + real installer +
    // install/uninstall) are skipped unless the caller opts in via
    // `E2E_INCLUDE_LIFECYCLE`, so the default `cargo xtask e2e` stays fast.
    let include_lifecycle = std::env::var_os("E2E_INCLUDE_LIFECYCLE").is_some_and(|v| v == "1");
    // The container-backed remote scenarios need a runner that can *build* the
    // fixture image, which a working daemon alone does not guarantee — a
    // restricted network gives you one without the other. Opt in explicitly on
    // the lanes where it holds.
    let include_docker = std::env::var_os("E2E_INCLUDE_DOCKER").is_some_and(|v| v == "1");
    // CI runs just the lifecycle set after opting in. Keep this selection inside
    // our custom filter instead of cucumber's `--tags`/`-n`: cucumber 0.23 uses
    // either its CLI filter OR this closure, so CLI selection would bypass OS,
    // nightly/lifecycle, ID, and expectation resolution entirely.
    let only_lifecycle = std::env::var_os("E2E_ONLY_LIFECYCLE").is_some_and(|v| v == "1");
    // A `E2E_ONLY_LIFECYCLE` lane can fold in specific non-`@lifecycle`
    // scenarios by `@id` (comma-separated) instead of running the full suite —
    // e.g. the Windows lane adding the hermetic comfyui scenarios so they get
    // required-CI coverage there without being tagged `@lifecycle`, which would
    // also pull them out of `nightly.yml` and `e2e-selfhosted.yml` (neither sets
    // `E2E_INCLUDE_LIFECYCLE`, so a `@lifecycle` tag would drop them from both).
    let also_run_ids: Vec<String> = std::env::var("E2E_ALSO_RUN_IDS")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    // Heavy `@merge-queue` serves run only in the merge queue (a cheaper
    // per-engine canary covers them on the PR fast path); set by
    // e2e-selfhosted.yml on the `merge_group` event.
    let include_merge_queue = std::env::var_os("E2E_MERGE_QUEUE").is_some_and(|v| v == "1");
    eprintln!(
        "Host capability: platform={} os={} gpu={} effective_engine={}",
        cap.platform_slug, cap.os_family, cap.has_amd_gpu, cap.effective_serve_engine,
    );

    // Refuse to run when the result could not mean anything: a probe that could
    // not read the binary, or a lane that declares a GPU the probe did not find,
    // would resolve every GPU scenario to skip and pass. See `lane_verdict`.
    let preflight = lane_verdict::preflight(
        std::env::var_os(lane_verdict::EXPECT_GPU_ENV).as_deref(),
        cap.probe_error.as_deref(),
        cap.has_amd_gpu,
        &e2e_cucumber::capability::probe_facts_summary(cap),
    )
    .unwrap_or_else(|fatal| lane_failure(&fatal));
    print_lane_notes(&preflight.notes);
    let gpu_declaration = preflight.declaration;

    // Shared record of each scenario's resolved expectation, keyed by @id.
    // Populated by `filter_run` (which sees every scenario, run or skipped) so
    // the post-run evaluation and platform.json can reconcile by id — including
    // skipped scenarios, which never appear in cucumber's report.json.
    // id → (resolved expectation, effective engine, feature name, scenario name).
    // The feature/scenario names travel with the resolution so platform.json can
    // place even a SKIPPED scenario under its feature in the report's grouped
    // grid — a skip never reaches report.json, which is the only other source.
    let resolutions: &'static Mutex<BTreeMap<String, Resolution>> =
        Box::leak(Box::new(Mutex::new(BTreeMap::new())));

    // `.run()` records failures into the writers but never sets a non-zero exit
    // code — only the returned writer knows. Capture it (summarized, so it tracks
    // failed/parsing/hook counts) and exit non-zero below if anything failed, so
    // CI actually gates on the result.
    // `summarized()` must wrap the stdout writer (only `Basic` accepts the
    // summary's arbitrary string writes); the file writers are teed in with
    // `discard_stats_writes()` so the `Tee` bound (both sides implement `Stats`)
    // is satisfied — `Tee`'s counts then come from the summarized side.
    // On a GPU host, serve scenarios share one card and the fixed serve port
    // (11435) — cucumber-rs defaults to 64 concurrent scenarios, which would run
    // several serves at once and collide on the port + oversubscribe VRAM. Pin to
    // one scenario at a time whenever a GPU is present. The no-GPU mock job keeps
    // the default parallelism (its scenarios use isolated in-process mock servers
    // on OS-assigned ports, so they're safe to run concurrently).
    //
    // This `max_concurrent == 1` is ALSO what makes it safe for a GPU lane to
    // point `shared_cache_dir()`/`shared_runtimes_dir()`/`shared_uv_cache_dir()`
    // at one persistent dir (see `isolate_env`): readers extracting an archive
    // and a concurrent `remove_file`/`remove_dir_all` of that same archive or
    // runtime tree after another scenario's extract (`uv.rs`, `therock/process.rs`,
    // rocm-engine-lemonade's `prepare_embeddable`) would otherwise race.
    // `cap.has_amd_gpu` is a capability *probe* that can disagree with what a
    // lane actually exports (e.g. a missing GPU driver reads `false` while a
    // shared dir env var is still set) — so derive the cap from the hazards
    // themselves rather than only from the probe. `shared_uv_cache_dir()` is
    // deliberately excluded: uv's cache is content-addressed and uv does its
    // own locking. A lane that races becomes serialized-and-slower instead.
    let max_concurrent =
        if cap.has_amd_gpu || shared_cache_dir().is_some() || shared_runtimes_dir().is_some() {
            1
        } else {
            64
        };
    // Wrapped, not hooked — see `harness_diagnostics::run_or_record`, which this is
    // handed to below. cucumber replaces the panic hook with an empty one for the
    // whole run, so a panic raised by the *writer* unwinds out of here with that
    // silencing hook still installed and prints nothing at all.
    let cucumber_run = E2eWorld::cucumber()
        .max_concurrent_scenarios(max_concurrent)
        // Record the scenario name on the World before each scenario so every
        // `rocm` invocation can be tied back to its scenario for the coverage
        // report.
        .before(move |_feature, _rule, scenario, world| {
            world.current_scenario = Some(scenario.name.clone());
            // If this scenario is a known bug with a serve-timeout override that
            // applies on this host, hand it to the serve steps so an xfail serve
            // that never becomes ready fails fast instead of burning the full
            // cold-start window (keeps the collapsed one-job-per-platform run
            // inside its time budget).
            let decl = ScenarioDecl::from_tags(&scenario.tags);
            world.serve_engine = decl.effective_engine(cap).to_owned();
            if decl.id.is_some() {
                // A matching xfail matrix override (fail-fast for a known-bug
                // serve) takes precedence; otherwise a `@serve-timeout:<secs>` tag
                // (a genuinely slow serve, e.g. a large model) applies. Absent
                // both → the step default.
                world.serve_timeout_override = matrix.serve_timeout_override(&decl, cap);
                world.expect_xfail = matrix.is_xfail(&decl, cap);
            }
            Box::pin(async {})
        })
        // The clock correction wraps the whole stack, so it sees events in
        // arrival order — it must stay OUTSIDE `.normalized()`. `Normalize`
        // re-emits events grouped by scenario rather than chronologically, and
        // up to 64 scenarios run at once, so after normalisation a timestamp
        // lower than its predecessor is ordinary. Correcting there would fire
        // constantly on healthy runs and flatten the durations this is meant
        // to protect. Before it, a backward move means the wall clock moved:
        // the Strix Halo WSL2 guest steps its clock back (34 s observed) when
        // Hyper-V resynchronises it, and both writers below turn the resulting
        // negative duration into a panic that cucumber silences (EAI-9018).
        .with_writer(MonotonicClockWriter::new(
            writer::Basic::raw(std::io::stdout(), writer::Coloring::Auto, 1)
                .summarized()
                .tee(writer::Json::new(json_file).discard_stats_writes())
                .tee(writer::JUnit::new(junit_file, 0).discard_stats_writes())
                .normalized(),
        ))
        // Resolve every scenario's expectation from its tags + host capability +
        // the xfail matrix. Scenarios resolving to `Skip` (not-applicable on this
        // host — e.g. a required engine can't start) are filtered out and never
        // run; their resolution is still recorded so platform.json can show N/A.
        .filter_run(concat!(env!("CARGO_MANIFEST_DIR"), "/features/"), {
            // Cloned so the outer `also_run_ids` survives this `move` closure —
            // it is checked against every recorded scenario id after the run,
            // to catch a listed id that matched nothing.
            let also_run_ids = also_run_ids.clone();
            move |feature, _rule, scenario| {
                let decl = ScenarioDecl::from_tags(&scenario.tags);
                let expectation = resolve(
                    &decl,
                    cap,
                    matrix,
                    e2e_cucumber::expectation::Included {
                        nightly: include_nightly,
                        lifecycle: include_lifecycle,
                        docker: include_docker,
                        merge_queue: include_merge_queue,
                    },
                );
                let run = (!only_lifecycle || lifecycle_lane_includes(&decl, &also_run_ids))
                    && !matches!(expectation, Expectation::Skip { .. });
                if let Some(id) = &decl.id {
                    let engine = decl.effective_engine(cap).to_owned();
                    let prev = resolutions.lock().expect("resolutions poisoned").insert(
                        id.clone(),
                        Resolution {
                            expectation,
                            engine,
                            feature: feature.name.clone(),
                            scenario: scenario.name.clone(),
                            requires_gpu: lane_verdict::needs_gpu(&decl),
                        },
                    );
                    // Two scenarios sharing an `@id` would silently overwrite each
                    // other's resolution (e.g. a copy-paste with a forgotten id
                    // change) — the report grid keys on @id, so the collision would
                    // hide one scenario. Fail loudly instead.
                    assert!(
                        prev.is_none(),
                        "duplicate scenario @id '{id}' — ids must be unique"
                    );
                }
                run
            }
        });
    let summary = e2e_cucumber::harness_diagnostics::run_or_record(&dir, cucumber_run).await;
    // The last scenarios' teardown audits may still be reading the host; the
    // artifact upload must not miss their entries.
    e2e_cucumber::host_state::finish_background_audits();

    // Generate the HTML report before exiting so the artifact still uploads on
    // failure.
    e2e_cucumber::report::generate(&dir.join("report.json"), &dir.join("report.html"))
        .expect("failed to generate HTML report");

    eprintln!("Report: {}/report.html", dir.display());

    // A parse/hook error means the run did not execute cleanly — always fatal,
    // regardless of per-scenario expectations.
    if summary.parsing_errors() > 0 || summary.hook_errors() > 0 {
        eprintln!(
            "E2E run errored: {} parsing error(s), {} hook error(s)",
            summary.parsing_errors(),
            summary.hook_errors(),
        );
        std::process::exit(1);
    }

    // Per-scenario reconciliation: join each scenario's resolved expectation
    // against its actual result (from report.json, keyed by @id) and classify.
    let actual = e2e_cucumber::report::scenario_results_by_id(&dir.join("report.json"))
        .expect("failed to read scenario results");
    let resolutions = resolutions.lock().expect("resolutions poisoned");

    // Every scenario's id was recorded above regardless of whether it ran, so
    // an `E2E_ALSO_RUN_IDS` entry missing from `resolutions` means no scenario
    // in the suite carries that `@id` — a rename or typo that would otherwise
    // silently drop the scenario from this lane while CI stayed green.
    let known_ids: Vec<String> = resolutions.keys().cloned().collect();
    let unmatched = unmatched_also_run_ids(&also_run_ids, &known_ids);
    assert!(
        unmatched.is_empty(),
        "E2E_ALSO_RUN_IDS listed id(s) that no scenario carries (rename or typo?): {unmatched:?}"
    );

    // Collect component versions (OS/ROCm/vLLM/lemonade) for the report heading.
    // OS is always collected (every platform, incl. mock); ROCm/vLLM/lemonade come
    // from the shared runtimes tree CI provides (E2E_SHARED_RUNTIMES_DIR) — absent
    // on mock (no runtime) and on local runs (per-scenario dirs already dropped),
    // where those render as "n/a". Best-effort. Collected before the lane check
    // so that, once decided, nothing stands between it and platform.json.
    let shared = shared_runtimes_dir();
    let versions = e2e_cucumber::capability::collect_versions(shared.as_deref());

    // A run with nothing to fail passes; check it executed something, and on
    // a GPU-declaring lane something that needed the GPU. `resolutions` is empty
    // when a cucumber `--name`/`--tags` filter replaced `filter_run`, and then
    // which scenarios need a GPU is unknown. The verdict goes into platform.json,
    // so the consolidated report shows a failed lane check as red.
    let resolved: Vec<lane_verdict::ResolvedRun<'_>> = resolutions
        .iter()
        .map(|(id, r)| lane_verdict::ResolvedRun {
            id,
            feature: &r.feature,
            scenario: &r.scenario,
            engine: &r.engine,
            expectation: &r.expectation,
            needs_gpu: r.requires_gpu,
        })
        .collect();
    let executed: Vec<&str> = actual.iter().map(|(id, _)| id.as_str()).collect();
    let (post_run, manifest) =
        lane_verdict::finish_run(cap, versions, &resolved, &executed, gpu_declaration);
    print_lane_notes(&post_run.notes);

    // Write the platform.json sidecar (probed capability + every resolution,
    // including skips, + any lane failure) for the central report's grid.
    let written = serde_json::to_string_pretty(&manifest)
        .map_err(|error| error.to_string())
        .and_then(|json| {
            std::fs::write(dir.join("platform.json"), json).map_err(|error| error.to_string())
        });
    if let Err(error) = written {
        eprintln!("warning: could not write platform.json: {error}");
    }

    // Classify actual results against the matrix. A deterministic XPASS is
    // fatal because its expectation is stale. A flaky expectation deliberately
    // accepts either outcome while keeping the intermittent bug visible.
    let mut stale_xpass = Vec::new();
    let mut flaky_xpass = Vec::new();
    let mut unexpected_fail = Vec::new();
    let mut xfail_count = 0u32;
    for (id, passed) in &actual {
        match resolutions.get(id).map(|r| &r.expectation) {
            Some(Expectation::ExpectXfail { bug, flaky, .. }) => {
                if *passed {
                    let label = format!("{id} ({bug})");
                    if *flaky {
                        flaky_xpass.push(label);
                    } else {
                        stale_xpass.push(label);
                    }
                } else {
                    xfail_count += 1;
                }
            }
            // ExpectPass, or no recorded resolution (untagged) → must pass.
            _ => {
                if !passed {
                    unexpected_fail.push(id.clone());
                }
            }
        }
    }

    eprintln!(
        "Reconciliation: {xfail_count} xfail (failed as expected), {} XPASS ({} flaky, {} stale), {} unexpected failure(s).",
        flaky_xpass.len() + stale_xpass.len(),
        flaky_xpass.len(),
        stale_xpass.len(),
        unexpected_fail.len(),
    );
    for x in &flaky_xpass {
        eprintln!(
            "XPASS (flaky, tolerated): '{x}' passed this run; the intermittent bug remains tracked."
        );
    }
    if lane_verdict::run_failed(stale_xpass.len(), unexpected_fail.len(), &post_run) {
        for x in &stale_xpass {
            eprintln!(
                "XPASS: '{x}' is expected to fail on this host but PASSED \u{2014} the bug appears \
                 fixed here; update expectations.toml.",
            );
        }
        for f in &unexpected_fail {
            eprintln!(
                "FAIL: '{f}' was expected to pass on this host but FAILED \u{2014} a regression."
            );
        }
        if let Some(fatal) = &post_run.fatal {
            lane_failure(fatal);
        }
        std::process::exit(1);
    }
}

/// Print a lane-check failure (see `lane_verdict::failure_lines`) and exit
/// non-zero.
fn lane_failure(message: &str) -> ! {
    for line in e2e_cucumber::lane_verdict::failure_lines(message) {
        eprintln!("{line}");
    }
    std::process::exit(1);
}

fn print_lane_notes(notes: &[String]) {
    for note in notes {
        eprintln!("{}", e2e_cucumber::lane_verdict::note_line(note));
    }
}
