// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm-engine-lemonade` crate root: command-line and engine-protocol dispatch, and
//! the service-lifecycle orchestration that calls across the modules.
//!
//! `stdio` reads its request to the end of stdin and answers it through the shared
//! `rocm_engine_protocol::answer_engine_request`; a request for an engine protocol this
//! engine cannot serve is refused before its payload is read (`handle_envelope`).
//! `apps/rocm` runs the engine in process through `builtin_handle_envelope` and
//! `builtin_serve_http`, and reads the install-tree view of `footprint` re-exported here for
//! `rocm storage` and `rocm runtimes uninstall`.
//!
//! With the `e2e-test-hooks` feature, `install_response` also compiles in the seams the
//! scenarios use to script a failing backend install, run the backend test run against a
//! planted `llama-server`, and send a backend install to a stand-in `lemond`.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use rocm_core::{AppPaths, DEFAULT_LOCAL_PORT, normalize_runtime_path_for_host, runtime_is_linux};
use rocm_engine_protocol::{
    DetectRequest, DetectResponse, DevicePolicy, EndpointRequest, EndpointResponse,
    EngineCapabilities, EngineMethod, EngineRequestEnvelope, EngineResponseEnvelope,
    HealthcheckRequest, HealthcheckResponse, InstallRequest, InstallResponse, LaunchRequest,
    LaunchResponse, LogsRequest, LogsResponse, ResolveModelRequest, ResolveModelResponse,
    StopRequest, StopResponse,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The command that re-extracts the Lemonade runtime tree and reinstalls the best
/// llama.cpp backend, as every message advising it prints it. A macro so that a
/// constant message can be built with `concat!`; elsewhere use
/// [`REINSTALL_LEMONADE_COMMAND`]. Defined before the modules so they can use it.
macro_rules! reinstall_lemonade_command {
    () => {
        "rocm engines install lemonade --reinstall"
    };
}

/// `reinstall_lemonade_command!` as a `&str`: the one place the recovery
/// command is spelled, so the messages that name it cannot drift apart.
pub(crate) const REINSTALL_LEMONADE_COMMAND: &str = reinstall_lemonade_command!();

mod alignment_record;
mod archive_cache;
mod archive_extract;
/// Shared archive generator and filesystem oracle for the extraction property
/// tests in `archive_extract` and `install`.
#[cfg(all(test, unix))]
#[path = "../../../crates/rocm-core/src/archive_props.rs"]
mod archive_props;
mod backend_alignment;
mod backend_install;
mod backend_probe;
mod context_size;
mod device_policy;
mod direct_llama;
mod footprint;
// Linux only: Windows `lemond` has no glibc or OpenSSL floor to check.
#[cfg(any(target_os = "linux", test))]
mod host_libraries;
mod install;
mod llamacpp_backend;
mod process;
mod router_serve;
mod runtime_dir;
mod sdk_root;
mod state;
#[cfg(test)]
mod test_http;
#[cfg(test)]
mod test_support;

// Re-exported because `backend_alignment` is a private module: this crate-root
// name is the public path to the constant for a crate that depends on this
// library target.
pub use backend_alignment::LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV;
// The read-only view of Lemonade's install trees and record that `apps/rocm`
// needs for `rocm storage` and `rocm runtimes uninstall`; see `footprint`.
pub use footprint::{
    InstallRecord, RecordCleanup, forget_install_record_inside, install_record, install_tree_dirs,
    install_tree_root, recorded_runtime_dir,
};

pub(crate) const ENGINE_NAME: &str = "lemonade";
pub(crate) const DEFAULT_HOST: &str = "127.0.0.1";
pub(crate) const DEFAULT_MODEL: &str = "Qwen3-4B-Instruct-2507-GGUF";
pub(crate) const LLAMACPP_RECIPE: &str = "llamacpp";
pub(crate) const ROCM_BACKEND_NAME: &str = "rocm";
#[cfg(feature = "e2e-test-hooks")]
const BACKEND_INSTALL_FAILURE_TEST_ENV: &str = "ROCM_E2E_LEMONADE_BACKEND_INSTALL_FAILURE";
/// Points the backend test run at a `llama-server` the scenario planted, so the
/// real check -- its two runs, its messages and its fix id -- is exercised from
/// outside the CLI on a lane with no GPU, no Lemonade download and no `lemond`.
/// Only the binary's location is injected; everything the user sees is
/// production code. It is read here, in the install, because that is the run a
/// mock lane can reach: the serve-time run needs a real `llama-server` under
/// the runtime tree, which only a real Lemonade download puts there. See
/// `serve-88` and `serve-89` in
/// `tests/e2e-cucumber/features/model_serving.feature`.
#[cfg(feature = "e2e-test-hooks")]
const BACKEND_TEST_RUN_BINARY_TEST_ENV: &str = "ROCM_E2E_LEMONADE_BACKEND_TEST_RUN_BINARY";
/// The base URL of a stand-in `lemond` the backend install is sent to instead
/// of the real one, so a scenario can script the event stream it answers with.
/// The `ROCM_E2E_LEMONADE_*` names this seam uses (this one, and the stall limit and
/// the progress period in `backend_install.rs`) are repeated as literals in the e2e
/// steps, which cannot import them, and this one also in `serve_cmd.rs`; a test in
/// `backend_install.rs` fails when one drifts. Declared in every build so that test
/// can read it; only the hook build uses it.
#[cfg_attr(not(feature = "e2e-test-hooks"), allow(dead_code))]
const BACKEND_INSTALL_ENDPOINT_TEST_ENV: &str = "ROCM_E2E_LEMONADE_BACKEND_INSTALL_ENDPOINT";
/// What a scripted install prints when it has finished, and ends the process with;
/// `lemonade_install_steps.rs` looks for it.
#[cfg_attr(not(feature = "e2e-test-hooks"), allow(dead_code))]
const SCRIPTED_BACKEND_INSTALL_FINISHED: &str = "scripted Lemonade backend install finished";
const DEFAULT_LOG_TAIL_LINES: usize = 200;
/// How long a stop waits for the server to actually exit after each signal
/// before reporting a timeout (or, under `force`, escalating to `SIGKILL`).
pub(crate) const STOP_GRACE: Duration = Duration::from_secs(10);
/// The scope a stop by recorded state uses. The recorded `server_pid` is the
/// `llama-server` itself on the direct-serve path, but `lemond` on the router
/// path, which runs the model in a `llama-server` child of its own. A
/// `Single` stop of `lemond` that escalates to `SIGKILL` can therefore leave
/// that child running; widening the scope is a follow-up.
const STOP_SCOPE: rocm_core::KillScope = rocm_core::KillScope::Single;

#[derive(Parser)]
#[command(name = "rocm-engine-lemonade")]
struct Cli {
    #[command(subcommand)]
    command: CommandKind,
}

#[derive(Subcommand)]
enum CommandKind {
    Detect,
    Capabilities,
    Install {
        #[arg(long)]
        runtime_id: String,
        #[arg(long)]
        reinstall: bool,
    },
    ResolveModel {
        model_ref: String,
    },
    Launch {
        service_id: String,
        model_ref: String,
        #[arg(long, default_value = DEFAULT_HOST)]
        host: String,
        #[arg(long, default_value_t = DEFAULT_LOCAL_PORT)]
        port: u16,
        #[arg(long)]
        device_policy: Option<String>,
        #[arg(long)]
        runtime_id: Option<String>,
        #[arg(long)]
        env_id: Option<String>,
        #[arg(long)]
        gpu: Option<String>,
    },
    Stdio,
    ServeHttp {
        service_id: String,
        model_ref: String,
        #[arg(long, default_value = DEFAULT_HOST)]
        host: String,
        #[arg(long, default_value_t = DEFAULT_LOCAL_PORT)]
        port: u16,
        #[arg(long)]
        device_policy: Option<String>,
        #[arg(long)]
        runtime_id: Option<String>,
        #[arg(long)]
        env_id: Option<String>,
        #[arg(long)]
        state_path: PathBuf,
        #[arg(long)]
        log_path: Option<PathBuf>,
        #[arg(long)]
        engine_recipe_json: Option<String>,
        #[arg(long)]
        gpu: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct ServeHttpRequest {
    pub(crate) service_id: String,
    pub(crate) model_ref: String,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) device_policy: DevicePolicy,
    pub(crate) gpu_indices: Vec<u32>,
    pub(crate) runtime_id: Option<String>,
    pub(crate) env_id: Option<String>,
    pub(crate) state_path: PathBuf,
    pub(crate) log_path: Option<PathBuf>,
    pub(crate) engine_recipe: Option<rocm_engine_protocol::EngineRecipeHint>,
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        CommandKind::Detect => print_json(&detect_response())?,
        CommandKind::Capabilities => print_json(&capabilities())?,
        CommandKind::Install {
            runtime_id,
            reinstall,
        } => print_json(&install_response(InstallRequest {
            runtime_id,
            python_version: None,
            env_root: None,
            reinstall,
        })?)?,
        CommandKind::ResolveModel { model_ref } => {
            print_json(&resolve_model_response(ResolveModelRequest {
                model_ref,
                runtime_id: None,
                device_policy: None,
                recipe_override: None,
                engine_recipe: None,
            })?)?;
        }
        CommandKind::Launch {
            service_id,
            model_ref,
            host,
            port,
            device_policy,
            runtime_id,
            env_id,
            gpu,
        } => print_json(&launch_service(LaunchRequest {
            service_id,
            env_id,
            runtime_id,
            model_ref,
            host,
            port,
            device_policy: Some(crate::device_policy::parse_device_policy_arg(
                device_policy.as_deref(),
            )?),
            endpoint_mode: Some("openai".to_owned()),
            engine_recipe: None,
            gpu_selection: crate::device_policy::parse_gpu_selection_arg(gpu.as_deref())?,
        })?)?,
        CommandKind::Stdio => {
            print_json(&answer_stdio(&read_request()?))?;
        }
        CommandKind::ServeHttp {
            service_id,
            model_ref,
            host,
            port,
            device_policy,
            runtime_id,
            env_id,
            state_path,
            log_path,
            engine_recipe_json,
            gpu,
        } => serve_http(ServeHttpRequest {
            service_id,
            model_ref,
            host,
            port,
            device_policy: crate::device_policy::parse_device_policy_arg(device_policy.as_deref())?,
            gpu_indices: crate::device_policy::parse_gpu_indices_arg(gpu.as_deref())?,
            runtime_id,
            env_id,
            state_path,
            log_path,
            engine_recipe: crate::state::parse_engine_recipe_json(engine_recipe_json)?,
        })?,
    }
    Ok(())
}

pub fn builtin_handle_envelope(envelope: EngineRequestEnvelope) -> EngineResponseEnvelope {
    handle_envelope(envelope)
}

#[allow(clippy::too_many_arguments)]
pub fn builtin_serve_http(
    service_id: String,
    model_ref: String,
    host: String,
    port: u16,
    device_policy: DevicePolicy,
    gpu_indices: Vec<u32>,
    runtime_id: Option<String>,
    env_id: Option<String>,
    state_path: PathBuf,
    log_path: Option<PathBuf>,
    engine_recipe: Option<rocm_engine_protocol::EngineRecipeHint>,
) -> Result<()> {
    serve_http(ServeHttpRequest {
        service_id,
        model_ref,
        host,
        port,
        device_policy,
        gpu_indices,
        runtime_id,
        env_id,
        state_path,
        log_path,
        engine_recipe,
    })
}

fn handle_envelope(envelope: EngineRequestEnvelope) -> EngineResponseEnvelope {
    // Refuse a request made for a protocol this engine cannot serve before its
    // payload is read: in another protocol the payload may mean something else.
    if let Some(refusal) = rocm_engine_protocol::incompatible_request_response(&envelope) {
        return refusal;
    }
    match envelope.method {
        EngineMethod::Detect => {
            deserialize_and_respond::<DetectRequest, _, _>(envelope.payload, |_| {
                Ok(detect_response())
            })
        }
        EngineMethod::Capabilities => EngineResponseEnvelope::success(capabilities()),
        EngineMethod::Install => {
            deserialize_and_respond::<InstallRequest, _, _>(envelope.payload, install_response)
        }
        EngineMethod::ResolveModel => deserialize_and_respond::<ResolveModelRequest, _, _>(
            envelope.payload,
            resolve_model_response,
        ),
        EngineMethod::Launch => {
            deserialize_and_respond::<LaunchRequest, _, _>(envelope.payload, launch_service)
        }
        EngineMethod::Healthcheck => deserialize_and_respond::<HealthcheckRequest, _, _>(
            envelope.payload,
            healthcheck_service,
        ),
        EngineMethod::Endpoint => {
            deserialize_and_respond::<EndpointRequest, _, _>(envelope.payload, endpoint_response)
        }
        EngineMethod::Stop => {
            deserialize_and_respond::<StopRequest, _, _>(envelope.payload, stop_service)
        }
        EngineMethod::Logs => {
            deserialize_and_respond::<LogsRequest, _, _>(envelope.payload, logs_response)
        }
    }
}

fn deserialize_and_respond<T, F, U>(payload: Value, handler: F) -> EngineResponseEnvelope
where
    T: for<'de> Deserialize<'de>,
    F: FnOnce(T) -> Result<U>,
    U: Serialize,
{
    match serde_json::from_value::<T>(payload) {
        Ok(request) => match handler(request) {
            Ok(response) => EngineResponseEnvelope::success(response),
            Err(error) => EngineResponseEnvelope::failure("request_failed", format_error(&error)),
        },
        Err(error) => EngineResponseEnvelope::failure(
            rocm_engine_protocol::INVALID_PAYLOAD_CODE,
            error.to_string(),
        ),
    }
}

fn format_error(error: &anyhow::Error) -> String {
    let mut lines = Vec::new();
    for cause in error.chain() {
        let text = cause.to_string();
        if !lines.iter().any(|line| line == &text) {
            lines.push(text);
        }
    }
    lines.join(": ")
}

fn capabilities() -> EngineCapabilities {
    EngineCapabilities {
        cpu: false,
        rocm_gpu: true,
        openai_compatible: true,
        tool_calling: true,
        quantized_models:
            "GGUF through Lemonade llama.cpp (ROCm or Vulkan GPU backend auto-selected)".to_owned(),
        reasoning_parser: false,
    }
}

fn detect_response() -> DetectResponse {
    let runtime = crate::install::resolve_runtime().ok();
    let mut notes = Vec::new();
    if let Some(runtime) = runtime.as_ref() {
        notes.push(format!(
            "Lemonade embeddable {} is installed at {}",
            runtime.manifest.version,
            runtime.manifest.runtime_dir.display()
        ));
        notes.push(format!(
            "Lemonade llama.cpp backend selected for this GPU: {}:{}",
            runtime.manifest.backend_recipe, runtime.manifest.backend_name
        ));
    } else {
        notes.push(
            "Lemonade embeddable is not installed yet; run `rocm engines install lemonade`"
                .to_owned(),
        );
    }
    DetectResponse {
        installed: runtime.is_some(),
        env_id: runtime
            .as_ref()
            .map(|runtime| runtime.manifest.env_id.clone()),
        runtime_kind: Some("lemonade_embeddable".to_owned()),
        runtime_executable: runtime
            .as_ref()
            .map(|runtime| runtime.manifest.lemond.display().to_string()),
        managed_env: Some(true),
        python_version: None,
        torch_version: None,
        transformers_version: None,
        available_devices: vec![crate::device_policy::gpu_availability_device(
            runtime.is_some(),
        )],
        capabilities: capabilities(),
        notes,
    }
}

/// The install proper: extract the embeddable, pick and align the llama.cpp
/// backend, then write the install record, replacing whatever was there.
///
/// The record is written, never read, on this path: a corrupt record is
/// overwritten by the next plain install and the current tree is kept, which is
/// why that is what the CLI advises when it cannot read the record. The two
/// steps are parameters so a test can run this real sequence without
/// downloading anything or running `lemonade`.
fn install_and_record(
    paths: &AppPaths,
    env_root: Option<&std::path::Path>,
    reinstall: bool,
    prepare_embeddable: impl FnOnce(
        &AppPaths,
        Option<&std::path::Path>,
        bool,
    ) -> Result<crate::install::LemonadeInstallManifest>,
    prepare_backend: impl FnOnce(
        &AppPaths,
        &mut crate::install::LemonadeInstallManifest,
    ) -> Result<Option<String>>,
) -> Result<(crate::install::LemonadeInstallManifest, Option<String>)> {
    let mut manifest = prepare_embeddable(paths, env_root, reinstall)?;
    eprintln!("Detecting best supported Lemonade llama.cpp backend...");
    let aligned_version = prepare_backend(paths, &mut manifest)?;
    crate::install::write_manifest(paths, &manifest)?;
    Ok((manifest, aligned_version))
}

fn install_response(request: InstallRequest) -> Result<InstallResponse> {
    let paths = AppPaths::discover()?;
    paths.ensure()?;
    // Debug builds expose a deterministic failure seam for the black-box CLI
    // scenario that pins retry count and terminal recovery guidance. Keep it at
    // the backend phase: the real defect happens after the embeddable is ready,
    // and exercising it must not download or alter a runtime on the test host.
    #[cfg(feature = "e2e-test-hooks")]
    if std::env::var_os(BACKEND_INSTALL_FAILURE_TEST_ENV).is_some() {
        crate::llamacpp_backend::install_llamacpp_backend_with_retry(|| {
            anyhow::bail!("scripted Lemonade backend install failure")
        })?;
    }
    // Same seam, for the backend test run: the real check against a planted
    // `llama-server`, so a backend that crashes stops the install here instead
    // of becoming a readiness timeout two minutes into a serve (ROCMAI-545).
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(binary) = std::env::var_os(BACKEND_TEST_RUN_BINARY_TEST_ENV) {
        crate::backend_probe::verify_backend_runs(
            ROCM_BACKEND_NAME,
            std::path::Path::new(&binary),
            &[],
        )?;
    }
    // The same seam for a backend install that succeeds: the scenario's stand-in
    // `lemond` answers the real install call, which is reached the way the
    // production caller reaches it (a host and a port, the endpoint key from the
    // environment), and the install ends there rather than going on to download an
    // engine onto the test host. The process outlives the install by two progress
    // periods before it ends, so a progress thread the install left running would
    // write a line a scenario can see.
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(endpoint) = std::env::var_os(BACKEND_INSTALL_ENDPOINT_TEST_ENV) {
        let endpoint = endpoint.to_string_lossy().into_owned();
        let (host, port) = rocm_core::parse_http_endpoint(&endpoint)
            .with_context(|| format!("unsupported scripted Lemonade endpoint `{endpoint}`"))?;
        crate::llamacpp_backend::install_backend_with_retry(&host, port, ROCM_BACKEND_NAME)?;
        eprintln!("{SCRIPTED_BACKEND_INSTALL_FINISHED}");
        std::thread::sleep(crate::backend_install::scripted_wait_after_install());
        anyhow::bail!("{SCRIPTED_BACKEND_INSTALL_FINISHED}");
    }
    let env_root = request
        .env_root
        .as_deref()
        .map(normalize_runtime_path_for_host);
    // Refused before anything is downloaded: a `lemond` built against a newer
    // glibc or OpenSSL than the host has exits at once with a loader error,
    // which used to reach the user only as "did not become ready".
    // The line saying what the refusal left undone follows the branch: an
    // install whose pinned tree is already in place would have downloaded
    // nothing anyway.
    #[cfg(target_os = "linux")]
    crate::host_libraries::refuse_if_host_too_old(
        rocm_deps::LEMONADE_VERSION,
        &crate::install::LINUX_LEMOND_NEEDS,
        &crate::host_libraries::probe_host_libraries(),
        &crate::footprint::host_refusal_outcome(
            crate::footprint::pinned_tree_in_place(&paths, env_root.as_deref()).as_deref(),
        ),
        crate::host_libraries::host_library_check_disabled(),
    )?;
    // Announced and space-checked before anything is downloaded: a fresh tree
    // is a multi-gigabyte install, and `rocm serve` reaches this on its own.
    if let Some(mut preflight) = crate::footprint::plan_install_preflight(
        &paths,
        env_root.as_deref(),
        request.reinstall,
        crate::footprint::available_space_for_install,
    ) {
        // Resolved the way the install resolves it, so the notice names the SDK
        // the install offers. An environment that cannot be resolved is left
        // out of the notice; the steps below resolve it again and report why.
        if let Ok(process_env) = crate::process::lemonade_process_environment() {
            preflight.sdk_offer = process_env.sdk_offer;
        }
        for line in preflight.notice_lines() {
            eprintln!("{line}");
        }
        match preflight.space_verdict() {
            crate::footprint::SpaceVerdict::Fits => {}
            crate::footprint::SpaceVerdict::Tight(warning) => eprintln!("{warning}"),
            crate::footprint::SpaceVerdict::Refuse(message) => bail!(message),
        }
    }
    eprintln!(
        "Preparing Lemonade embeddable {}...",
        rocm_deps::LEMONADE_VERSION
    );
    let (manifest, aligned_version) = install_and_record(
        &paths,
        env_root.as_deref(),
        request.reinstall,
        crate::install::prepare_embeddable,
        crate::backend_alignment::prepare_llamacpp_backend_for_active_rocm,
    )?;
    let mut warnings = vec![
        "Lemonade is installed as a rocm-cli managed embeddable runtime".to_owned(),
        format!(
            "Selected the best supported llama.cpp backend for this GPU: {}:{}",
            manifest.backend_recipe, manifest.backend_name
        ),
    ];
    if let Some(version) = aligned_version {
        warnings.push(format!(
            "Aligned Lemonade's ROCm llama.cpp backend to match the installed ROCm SDK ({version})"
        ));
    }
    Ok(InstallResponse {
        env_id: manifest.env_id.clone(),
        env_path: manifest.runtime_dir.display().to_string(),
        python_executable: manifest.lemonade.display().to_string(),
        runtime_kind: Some("lemonade_embeddable".to_owned()),
        runtime_executable: Some(manifest.lemond.display().to_string()),
        managed_env: Some(true),
        installed_packages: vec![
            format!("lemonade-embeddable=={}", manifest.version),
            format!(
                "lemonade-backend={}:{}",
                manifest.backend_recipe, manifest.backend_name
            ),
        ],
        capabilities: capabilities(),
        lock_hash: crate::state::manifest_lock_hash(&manifest),
        warnings,
    })
}

fn resolve_model_response(request: ResolveModelRequest) -> Result<ResolveModelResponse> {
    // Refuse an unservable model reference on the pre-launch round trip `rocm serve`
    // makes, not only in `require_checkpoint_variant`. That backstop runs three layers down,
    // inside the background engine process — which on Windows is spawned with no
    // stdout or stderr, and whose exit status nobody reads — so its refusal is
    // invisible there: the user gets an empty log, exit 0, and a service recorded as
    // stopped, with nothing anywhere saying what was wrong. Answering here puts the
    // reason on the user's terminal before any engine starts or any record is written.
    if let Some(message) = crate::direct_llama::hf_checkpoint_variant_required(&request.model_ref) {
        bail!("{message}");
    }
    let device_policy = crate::device_policy::normalize_device_policy(request.device_policy)?;
    let engine_recipe = crate::state::accepted_engine_recipe(request.engine_recipe)?;
    let canonical_model_id = crate::state::resolve_lemonade_model_ref(&request.model_ref);
    Ok(ResolveModelResponse {
        canonical_model_id,
        served_model_id: None,
        task: "chat-completions".to_owned(),
        source: "lemonade".to_owned(),
        revision: "main".to_owned(),
        loader: "llamacpp".to_owned(),
        trust_remote_code: false,
        chat_template_mode: "lemonade".to_owned(),
        dtype: "gguf".to_owned(),
        device_policy,
        estimated_memory: "about 4 GiB plus context for Qwen3-4B-Instruct-2507-GGUF".to_owned(),
        launch_defaults: json!({
            "host": DEFAULT_HOST,
            "port": DEFAULT_LOCAL_PORT,
            "endpoint_mode": "openai"
        }),
        engine_recipe,
        warnings: vec![
            "Lemonade auto-selects the best supported GPU llama.cpp backend for this host (ROCm, then Vulkan); CPU is never used under the GPU-required policy".to_owned(),
        ],
    })
}

fn launch_service(mut request: LaunchRequest) -> Result<LaunchResponse> {
    rocm_core::require_nonempty(&request.service_id, "service_id")?;
    rocm_core::require_nonempty(&request.model_ref, "model_ref")?;
    request.device_policy = Some(crate::device_policy::normalize_device_policy(
        request.device_policy.clone(),
    )?);
    request.engine_recipe = crate::state::accepted_engine_recipe(request.engine_recipe)?;
    let runtime = crate::install::resolve_runtime()?;
    let paths = AppPaths::discover()?;
    paths.ensure()?;
    std::fs::create_dir_all(paths.engine_logs_dir(ENGINE_NAME))?;
    std::fs::create_dir_all(paths.engine_state_dir(ENGINE_NAME))?;
    let log_path = paths
        .engine_logs_dir(ENGINE_NAME)
        .join(format!("{}.log", request.service_id));
    let state_path = paths
        .engine_state_dir(ENGINE_NAME)
        .join(format!("{}.json", request.service_id));
    let endpoint_url = crate::state::endpoint_url(&request.host, request.port);
    let serve_request = launch_serve_request(&request, &state_path, &log_path);
    let current_exe =
        std::env::current_exe().context("failed to discover current Lemonade engine binary")?;
    let args = crate::process::serve_http_command_args(&serve_request)?;
    crate::state::write_running_state(
        &serve_request,
        &runtime,
        std::process::id(),
        None,
        "starting",
    )?;
    let wrapper_pid = crate::process::spawn_serve_http_background(&current_exe, &args)?;
    crate::state::merge_json_state(
        &state_path,
        &json!({
            "pid": wrapper_pid,
            "wrapper_pid": wrapper_pid,
            // Refresh the identity token in lockstep with the PID so a stop that
            // lands before the wrapper rewrites its own state still verifies it.
            "start_ticks": rocm_core::process_start_ticks(wrapper_pid),
        }),
    )?;
    Ok(LaunchResponse {
        service_id: request.service_id,
        pid: wrapper_pid,
        endpoint_url,
        log_path: log_path.display().to_string(),
        state_path: state_path.display().to_string(),
    })
}

/// The serve request the wrapper process is started with. The model reference is
/// normalized once here, so a launch serves (and records) the same identity that
/// `resolve` reports for it: `qwen-smoke` launches as `Qwen3-0.6B-GGUF`. A
/// canonical Hugging Face checkpoint passes through unchanged. `serve-http` itself
/// never normalizes, so a direct serve-http run keeps exactly the name it was given.
fn launch_serve_request(
    request: &LaunchRequest,
    state_path: &Path,
    log_path: &Path,
) -> ServeHttpRequest {
    ServeHttpRequest {
        service_id: request.service_id.clone(),
        model_ref: crate::state::resolve_lemonade_model_ref(&request.model_ref),
        host: request.host.clone(),
        port: request.port,
        device_policy: request
            .device_policy
            .clone()
            .unwrap_or(DevicePolicy::GpuRequired),
        gpu_indices: rocm_engine_protocol::launch_gpu_indices(request.gpu_selection.as_ref()),
        runtime_id: request.runtime_id.clone(),
        env_id: request.env_id.clone(),
        state_path: state_path.to_path_buf(),
        log_path: Some(log_path.to_path_buf()),
        engine_recipe: request.engine_recipe.clone(),
    }
}

/// Everything a serve needs from its environment, resolved once up front so tests
/// can supply their own (a confined cache and parent environment, a fake runtime).
struct ServeContext {
    runtime: crate::install::LemonadeRuntime,
    process_env: crate::process::LemonadeProcessEnvironment,
    paths: AppPaths,
    parent: crate::runtime_dir::ParentRuntimeEnvironment,
    /// Whether this host is Linux: the route choice and the router-to-direct
    /// fallback both depend on it, and a test cannot change the host.
    is_linux: bool,
}

fn serve_http(request: ServeHttpRequest) -> Result<()> {
    serve_http_resolving(request, |request| {
        crate::device_policy::require_gpu_required(&request.device_policy)?;
        // Verify a real GPU is available before launching anything: zero usable
        // devices fails fast, `auto` resolves to the first present device (never an
        // assumed device 0), and an explicit `--gpu` index is rejected when it is not
        // actually present. This runs before any server process is spawned.
        request.gpu_indices =
            crate::device_policy::resolve_serve_gpu_indices(&request.gpu_indices)?;
        let runtime = crate::install::resolve_runtime()?;
        let mut process_env = crate::process::lemonade_process_environment()?;
        process_env.gpu_indices = request.gpu_indices.clone();
        Ok(ServeContext {
            runtime,
            process_env,
            paths: AppPaths::discover()?,
            parent: crate::runtime_dir::ParentRuntimeEnvironment::current(),
            is_linux: runtime_is_linux(),
        })
    })
}

/// Run a serve and make its outcome visible in the persisted state: any error,
/// whichever step raised it, marks a state file that exists `failed` rather
/// than leaving the `starting`/`running` it last recorded, and the error is
/// returned unchanged. A state file that is empty, torn or not a JSON object
/// refuses the mark and is left as it was. Servers spawned inside
/// [`serve_with_context`] are stopped by the code that spawned them, which owns
/// the child.
fn serve_http_resolving(
    mut request: ServeHttpRequest,
    resolve: impl FnOnce(&mut ServeHttpRequest) -> Result<ServeContext>,
) -> Result<()> {
    let state_path = request.state_path.clone();
    let result = resolve(&mut request).and_then(|context| serve_with_context(&request, context));
    if result.is_err() && state_path.is_file() {
        let _ = crate::state::mark_json_status(&state_path, "failed");
    }
    result
}

fn serve_with_context(request: &ServeHttpRequest, context: ServeContext) -> Result<()> {
    let ServeContext {
        runtime,
        process_env,
        paths,
        parent,
        is_linux,
    } = context;
    let log_path = request.log_path.as_deref();
    crate::state::write_running_state(request, &runtime, std::process::id(), None, "starting")?;
    let route = crate::direct_llama::serving_route(&runtime.manifest, request, is_linux)?;
    // Each route test-runs its backend before it launches anything with it. A
    // backend that crashes on launch used to surface only as a readiness wait
    // running out minutes later, with no exit code anywhere (ROCMAI-545), and
    // one that sees no GPU used to serve on the CPU without saying so.
    //
    // Never before `serving_route`: it can refuse a request from its shape
    // alone before anything is downloaded or installed, and that refusal must
    // stay exactly as fast and as silent about the backend as it was -- a
    // request that was never going to reach an engine must not pay for a probe
    // on its way to being refused.
    //
    // And per route rather than once here, because the two learn which backend
    // they are using at different moments. The direct route is already
    // committed to one: `serving_route` resolved its server out of
    // `manifest.backend_name`, so the manifest in hand names the binary that is
    // about to be started. The router route has not chosen yet -- its
    // `select_backend` step queries `lemond` live and can install and record a
    // different backend than the manifest came in with, and that is the one
    // `lemond` loads. Probing here would have test-run the backend the manifest
    // held *before* the selection, leaving the one actually served unchecked;
    // so the router does it in `select_backend`, once the answer is known.
    let router_model_ref = match route {
        crate::direct_llama::ServeRoute::Direct { model, server } => {
            record_backend_test_run(request, &runtime.manifest, &process_env, &parent, true)?;
            let model_path = crate::direct_llama::ensure_model_in(
                &paths,
                request,
                &runtime,
                &process_env,
                log_path,
                &model,
                &parent,
            )?;
            let backend = crate::direct_llama::llama_server_backend_label(&server);
            return crate::direct_llama::serve_direct_llama_server(
                request,
                &runtime,
                &process_env,
                &server,
                &model_path,
                log_path,
                &format!("using Lemonade packaged {backend} llama-server directly"),
                &parent,
            );
        }
        crate::direct_llama::ServeRoute::Router { model_ref } => model_ref,
    };
    let mut steps = crate::router_serve::LemondRouterSteps {
        runtime,
        request,
        process_env: &process_env,
        log_path,
        parent,
        child: None,
    };
    let result = crate::router_serve::serve_router(request, &mut steps, &router_model_ref);
    with_direct_fallback(
        result,
        &paths,
        request,
        &steps.runtime,
        &process_env,
        log_path,
        &steps.parent,
        is_linux,
    )
}

/// Test-run the backend this serve is about to use and write what came of it
/// into the service state (`backend_state`), then let a failure stop the serve.
///
/// `backend_state` already carried `ready`, written once the model is loaded and
/// has answered a chat request. This adds the step before it:
///
/// - `verified` — the backend ran and listed a GPU device. The serve goes on,
///   and the later `ready` replaces it.
/// - `skipped` — the test run is turned off ([`backend_probe`]'s opt-out). Not
///   `verified`: nothing was verified, and a reader must be able to tell.
/// - `unusable` — it would not run, or it saw no GPU. The serve stops here, and
///   this is the state a reader finds beside the `failed` status, with the
///   reason in `backend_test_run.detail`.
/// - `uncheckable` — the test run itself could not be carried out (a full
///   `TMPDIR` being the case to picture), so nothing is known about the backend
///   one way or the other. Not `unusable`: that would record a backend as
///   broken on the strength of a temporary file that could not be made.
///
/// A state write that fails does not stop a serve that is otherwise fine: the
/// record is for a reader after the fact, and the engine has already said the
/// same thing on stderr. A test run that fails does stop it -- that is the point.
///
/// `manifest` has to be the one that names the backend this serve will actually
/// load, which is why this takes it rather than reading one for itself: on the
/// router route that is only true after `select_backend` has run, and the
/// router calls this from there (see [`crate::router_serve::LemondRouterSteps`]).
///
/// One outcome writes no state patch at all: if resolving the probe's own
/// environment ([`crate::process::lemonade_process_environment_vars`]) fails,
/// this returns before either `verified`/`unusable`/`uncheckable` is decided,
/// so a reader of the state file sees neither value, only whatever was last
/// written (`starting`). The serve itself still fails loudly with the same
/// error, so nothing is silently lost -- the gap is in what the state file
/// alone can tell a later reader, not in what the user is told at the time.
pub(crate) fn record_backend_test_run(
    request: &ServeHttpRequest,
    manifest: &crate::install::LemonadeInstallManifest,
    process_env: &crate::process::LemonadeProcessEnvironment,
    parent: &crate::runtime_dir::ParentRuntimeEnvironment,
    augment_for_direct_route: bool,
) -> Result<()> {
    let backend = manifest.backend_name.clone();
    // No binary to run: the router serves through `lemond`, which has none of
    // its own, and the direct route refuses with its own advice when the
    // selected backend's server is missing. Nothing to record either way.
    let Some(binary) =
        crate::llamacpp_backend::find_llama_server_binary_for_backend(manifest, &backend)
    else {
        return Ok(());
    };
    // The direct route pushes the server's own directory onto the path and
    // library search entries before it actually launches `binary`
    // (`serve_direct_llama_server_within`), because the packaged server can need
    // its own directory on the library path to start at all. Probing with the
    // plain, un-augmented environment would test a narrower environment than
    // the one the real launch uses, and could refuse a backend that the real
    // launch would have started fine. The router route has no such step: it
    // serves through `lemond`, which resolves its own backend's library needs,
    // so the plain environment is the right one to probe with there.
    let mut probe_env = process_env.clone();
    if augment_for_direct_route && let Some(server_dir) = binary.parent() {
        crate::direct_llama::push_existing_path(
            &mut probe_env.path_entries,
            server_dir.to_path_buf(),
        );
        crate::direct_llama::push_existing_path(
            &mut probe_env.library_entries,
            server_dir.to_path_buf(),
        );
    }
    let env_vars = crate::process::lemonade_process_environment_vars(&probe_env, parent)?;
    let outcome = crate::backend_probe::verify_backend_runs(&backend, &binary, &env_vars);
    let patch = backend_test_run_patch(&backend, &binary, &outcome);
    let _ = crate::state::merge_json_state(&request.state_path, &patch);
    outcome.map(|_| ())
}

/// The state [`record_backend_test_run`] writes for `outcome`.
///
/// Apart from the probe so that each of the four states it can write is a test
/// rather than a host nobody has: `skipped` needs the opt-out set in the
/// process, and `uncheckable` needs a `TMPDIR` that cannot hold a file.
fn backend_test_run_patch(
    backend: &str,
    binary: &Path,
    outcome: &Result<crate::backend_probe::BackendTestRun>,
) -> serde_json::Value {
    match outcome {
        Ok(run) => json!({
            "backend_state": if run.skipped { "skipped" } else { "verified" },
            "backend_requested": backend,
            "backend_test_run": {
                "status": run.status(),
                "binary": binary,
                "devices": run.devices,
            },
        }),
        Err(error) => {
            // A check that could not be carried out says nothing about the
            // backend, so it must not be written down as one that was found
            // broken: a reader (and `rocm serve`'s own failure advice) would
            // otherwise go looking at a backend that was never run.
            let state = if crate::backend_probe::is_check_unavailable(error) {
                "uncheckable"
            } else {
                "unusable"
            };
            json!({
                "backend_state": state,
                "backend_requested": backend,
                "backend_test_run": {
                    "status": state,
                    "binary": binary,
                    "detail": format!("{error:#}"),
                },
            })
        }
    }
}

/// Route a router serve's outcome. The router already stopped its server and,
/// for a load or verification failure, left the state at `running`. Only a model load or verification failure may be
/// retried, and only through the GPU llama-server of the backend Lemonade
/// selected; every other outcome is returned as it is.
#[allow(clippy::too_many_arguments)]
fn with_direct_fallback(
    result: Result<()>,
    paths: &AppPaths,
    request: &ServeHttpRequest,
    runtime: &crate::install::LemonadeRuntime,
    process_env: &crate::process::LemonadeProcessEnvironment,
    log_path: Option<&Path>,
    parent: &crate::runtime_dir::ParentRuntimeEnvironment,
    is_linux: bool,
) -> Result<()> {
    match result {
        Err(error) if crate::router_serve::is_router_load_failure(&error) => {
            crate::direct_llama::serve_direct_after_router_failure(
                paths,
                request,
                runtime,
                process_env,
                log_path,
                parent,
                is_linux,
                error,
            )
        }
        result => result,
    }
}

fn healthcheck_service(request: HealthcheckRequest) -> Result<HealthcheckResponse> {
    rocm_core::require_nonempty(&request.service_id, "service_id")?;
    let files = crate::state::service_files(&request.service_id)?;
    healthcheck_service_at(&files.state_path)
}

fn healthcheck_service_at(state_path: &Path) -> Result<HealthcheckResponse> {
    let state = crate::state::read_service_state(state_path).ok();
    let endpoint_url = state
        .as_ref()
        .and_then(crate::state::endpoint_url_from_state);
    let state_status = state
        .as_ref()
        .and_then(|value| crate::state::value_string(value, "status"))
        .unwrap_or_else(|| "unknown".to_owned());
    let model_ref = state
        .as_ref()
        .and_then(|value| {
            crate::state::value_string(value, "canonical_model_id")
                .or_else(|| crate::state::value_string(value, "model_ref"))
        })
        .unwrap_or_default();
    let backend = state
        .as_ref()
        .and_then(|value| crate::state::value_string(value, "backend_requested"))
        .unwrap_or_else(|| ROCM_BACKEND_NAME.to_owned());
    let listed = state_status == "ready"
        && !model_ref.is_empty()
        && endpoint_url
            .as_deref()
            .map(|endpoint| {
                crate::process::query_loaded_model_endpoint(endpoint, &model_ref, &backend)
            })
            .transpose()
            .unwrap_or(None)
            .unwrap_or(false);
    // Listing a model is not the same as being able to serve it: the endpoint can
    // answer within seconds while the weights load for minutes. Confirm inference
    // once before reporting ready.
    let ready = listed
        && endpoint_url.as_deref().is_some_and(|endpoint| {
            crate::state::inference_verified(state_path, state.as_ref(), endpoint, &model_ref)
        });
    let device = if ready {
        crate::device_policy::reported_device(state.as_ref(), &backend)
    } else {
        "unknown".to_owned()
    };
    Ok(HealthcheckResponse::for_readiness(
        listed,
        ready,
        &state_status,
        &device,
    ))
}

fn endpoint_response(request: EndpointRequest) -> Result<EndpointResponse> {
    rocm_core::require_nonempty(&request.service_id, "service_id")?;
    let files = crate::state::service_files(&request.service_id)?;
    let state = crate::state::read_service_state(&files.state_path)
        .with_context(|| format!("service state not found for `{}`", request.service_id))?;
    let endpoint_url = crate::state::endpoint_url_from_state(&state)
        .with_context(|| format!("service `{}` has no endpoint URL", request.service_id))?;
    Ok(EndpointResponse {
        endpoint_url,
        api_style: "openai".to_owned(),
        supported_routes: vec![
            "/v1/health".to_owned(),
            "/v1/models".to_owned(),
            "/v1/chat/completions".to_owned(),
            "/v1/completions".to_owned(),
        ],
    })
}

fn logs_response(request: LogsRequest) -> Result<LogsResponse> {
    rocm_core::require_nonempty(&request.service_id, "service_id")?;
    let files = crate::state::service_files(&request.service_id)?;
    let limit = request.tail_lines.unwrap_or(DEFAULT_LOG_TAIL_LINES);
    Ok(LogsResponse {
        log_path: files.log_path.display().to_string(),
        recent_lines: if files.log_path.is_file() {
            rocm_core::tail_lines(&files.log_path, limit, crate::state::MAX_TAIL_READ)?
        } else {
            Vec::new()
        },
    })
}

fn stop_service(request: StopRequest) -> Result<StopResponse> {
    rocm_core::require_nonempty(&request.service_id, "service_id")?;
    let files = crate::state::service_files(&request.service_id)?;
    let state = crate::state::read_service_state(&files.state_path).ok();
    // Verify the recorded PID still belongs to our server before signalling it,
    // then wait for it to actually exit so the reported result is truthful.
    let outcome = state
        .as_ref()
        .and_then(crate::state::identity_from_state)
        .map(|identity| {
            rocm_core::terminate_verified(&identity, STOP_SCOPE, STOP_GRACE, request.force)
        });
    let (stopped, graceful) = match outcome {
        Some(outcome) => (outcome.stopped(), outcome.graceful()),
        None => (false, false),
    };
    if stopped {
        crate::state::mark_json_status(&files.state_path, "stopped")?;
    }
    Ok(StopResponse { stopped, graceful })
}

pub(crate) fn current_unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

/// The request text on stdin, read to its end. It is decoded by
/// [`answer_stdio`], which judges its protocol version first.
fn read_request() -> Result<String> {
    let mut buffer = String::new();
    std::io::stdin()
        .read_to_string(&mut buffer)
        .context("failed to read stdin for engine request")?;
    Ok(buffer)
}

/// The answer to the request `text` read on stdin: its protocol version is
/// judged before its method or payload is decoded (see
/// [`rocm_engine_protocol::answer_engine_request`]), then it is handled.
fn answer_stdio(text: &str) -> EngineResponseEnvelope {
    rocm_engine_protocol::answer_engine_request(text, handle_envelope)
}

fn print_json<T: Serialize>(value: &T) -> Result<()> {
    use std::io::Write;

    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    serde_json::to_writer_pretty(&mut handle, value)?;
    writeln!(&mut handle)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characterization: health and chat read the served name from the persisted
    /// state. That part holds with or without the device-row fold
    /// (`healthcheck_service_at` already preferred `canonical_model_id`), so it
    /// guards the reading, not the writing;
    /// `router_state_keeps_requested_text_and_records_router_name` covers what a
    /// router serve persists. The same run also pins the backend word the health
    /// answer's `device` leads with for each route's recorded `backend_requested`,
    /// which does depend on the fold in `device_policy::reported_device`.
    #[test]
    fn health_and_chat_read_the_served_name_from_the_persisted_state() {
        use crate::test_http::{Reply, spawn_fixture};
        // `backend_requested` as each route records it: the router writes the
        // Lemonade backend word, the direct route the `bin/llamacpp/<dir>` its
        // packaged llama-server runs from (`router_serve.rs`, `direct_llama.rs`).
        for (tag, served_name, recorded_backend, reported_backend) in [
            ("router", "Qwen3-0.6B-GGUF", "vulkan", "vulkan"),
            ("direct", "qwen-smoke", "rocm-stable", "rocm"),
        ] {
            let expected = served_name.to_owned();
            let (port, server) = spawn_fixture(Duration::from_secs(5), move |recorded| {
                let chat = recorded.method == "POST";
                Reply {
                    status: 200,
                    body: if chat {
                        json!({"choices": [{"message": {"content": "ok"}}]})
                    } else {
                        json!({"all_models_loaded": [{"model_name": expected, "recipe_options": {"llamacpp_backend": recorded_backend}}]})
                    }
                    .to_string(),
                    last: chat,
                }
            });
            let temporary = tempfile::tempdir().unwrap();
            let dir = temporary.path();
            let request = ServeHttpRequest {
                service_id: tag.to_owned(),
                model_ref: "qwen-smoke".to_owned(),
                host: "127.0.0.1".to_owned(),
                port,
                device_policy: DevicePolicy::GpuRequired,
                gpu_indices: vec![1],
                runtime_id: None,
                env_id: None,
                state_path: dir.join("state.json"),
                log_path: None,
                engine_recipe: None,
            };
            let runtime = crate::install::LemonadeRuntime {
                manifest: crate::install::LemonadeInstallManifest {
                    env_id: "test".to_owned(),
                    version: "test".to_owned(),
                    runtime_dir: dir.join("runtime"),
                    lemond: dir.join("lemond"),
                    lemonade: dir.join("lemonade"),
                    backend_recipe: LLAMACPP_RECIPE.to_owned(),
                    backend_name: "vulkan".to_owned(),
                    installed_at_unix_ms: 0,
                },
            };
            if tag == "direct" {
                crate::state::write_running_state(
                    &request,
                    &runtime,
                    std::process::id(),
                    None,
                    "ready",
                )
                .unwrap();
            } else {
                crate::state::write_running_state_for_model(
                    &request,
                    &runtime,
                    std::process::id(),
                    None,
                    "ready",
                    served_name,
                )
                .unwrap();
            }
            crate::state::merge_json_state(
                &request.state_path,
                &json!({"backend_requested": recorded_backend}),
            )
            .unwrap();
            let response = healthcheck_service_at(&request.state_path).unwrap();
            let seen = server.join().unwrap();
            let chat = seen
                .iter()
                .find(|recorded| recorded.method == "POST")
                .expect("health inference request was not received");
            assert_eq!(chat.path, "/v1/chat/completions");
            let chat_model = serde_json::from_str::<Value>(&chat.body).unwrap()["model"]
                .as_str()
                .unwrap()
                .to_owned();
            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(response.status, "ready");
            // The message and the state together: the row leads with the backend
            // family, while the state still holds the directory that
            // `assert_simple_model_served_directly` (serve-58) reads.
            assert_eq!(
                response.device.split_whitespace().next(),
                Some(reported_backend),
                "{tag}: {}",
                response.device
            );
            assert_eq!(state["backend_requested"], recorded_backend);
            assert_eq!(state["model_ref"], "qwen-smoke");
            assert_eq!(chat_model, served_name);
            assert_eq!(state["canonical_model_id"], served_name);
            assert!(state.get(rocm_core::INFERENCE_VERIFIED_STATE_KEY).is_some());
        }
    }

    fn launch_request(model_ref: &str) -> LaunchRequest {
        LaunchRequest {
            service_id: "svc".to_owned(),
            env_id: None,
            runtime_id: None,
            model_ref: model_ref.to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: None,
            endpoint_mode: None,
            engine_recipe: None,
            gpu_selection: None,
        }
    }

    #[test]
    fn launch_serves_the_identity_resolve_reports() {
        // The engine's Launch method normalizes the requested reference once, so what
        // it serves and records is what `resolve` reports for it. `serve-http`
        // itself never normalizes (direct serving keeps the exact name it is given).
        for (requested, reported) in [
            ("qwen-smoke", "Qwen3-0.6B-GGUF"),
            ("assistant", DEFAULT_MODEL),
            ("owner/repo:Q4_0", "owner/repo:Q4_0"),
            ("Some-Registered-Model", "Some-Registered-Model"),
        ] {
            let resolved = resolve_model_response(ResolveModelRequest {
                model_ref: requested.to_owned(),
                runtime_id: None,
                device_policy: None,
                recipe_override: None,
                engine_recipe: None,
            })
            .unwrap();
            assert_eq!(resolved.canonical_model_id, reported);
            let serve = launch_serve_request(
                &launch_request(requested),
                Path::new("state.json"),
                Path::new("service.log"),
            );
            assert_eq!(serve.model_ref, resolved.canonical_model_id, "{requested}");
            // The wrapper process is started with that same identity.
            let args = crate::process::serve_http_command_args(&serve).unwrap();
            assert_eq!(args[2], reported, "{args:?}");
        }
    }

    /// A confined serve environment: a fake runtime under `dir`, a model cache under
    /// `dir/cache`, and a parent environment rooted at `dir`.
    #[cfg(target_os = "linux")]
    fn fake_context(dir: &Path, manifest: install::LemonadeInstallManifest) -> ServeContext {
        ServeContext {
            runtime: crate::install::LemonadeRuntime { manifest },
            process_env: crate::process::LemonadeProcessEnvironment::default(),
            paths: AppPaths {
                config_dir: dir.join("config"),
                data_dir: dir.join("data"),
                cache_dir: dir.join("cache"),
            },
            parent: crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(dir),
            is_linux: true,
        }
    }

    #[cfg(target_os = "linux")]
    fn fake_request(dir: &Path, model_ref: &str) -> ServeHttpRequest {
        ServeHttpRequest {
            service_id: "svc".to_owned(),
            model_ref: model_ref.to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: dir.join("state.json"),
            log_path: None,
            engine_recipe: None,
        }
    }

    /// Plant a stand-in `llama-server` that answers the backend test run like a
    /// working GPU backend, and does what `script` says for everything else.
    ///
    /// Every serve now runs the selected backend briefly once a route is chosen
    /// ([`record_backend_test_run`]), so a stand-in that answers neither
    /// `--version` nor `--list-devices` is refused before the behaviour under
    /// test is reached. These fixtures all stand for a backend that works, so
    /// they answer as one; the ones that stand for a backend that does not are
    /// in [`crate::backend_probe`], where that is the subject.
    #[cfg(target_os = "linux")]
    fn install_fake_llama_server(manifest: &install::LemonadeInstallManifest, script: &str) {
        let body = script.strip_prefix("#!/bin/sh\n").unwrap_or(script);
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            &format!(
                "#!/bin/sh\n\
                 case \"$1\" in\n\
                 --version) echo 'version: 0 (test)'; exit 0 ;;\n\
                 --list-devices) echo 'Available devices:'; \
                 echo '  Vulkan0: Test GPU (16384 MiB, 16384 MiB free)'; exit 0 ;;\n\
                 esac\n\
                 {body}"
            ),
        );
    }

    #[cfg(target_os = "linux")]
    fn write_registry(manifest: &install::LemonadeInstallManifest) {
        write_registry_with_labels(manifest, &["reasoning"]);
    }

    #[cfg(target_os = "linux")]
    fn write_registry_with_labels(manifest: &install::LemonadeInstallManifest, labels: &[&str]) {
        let resources = manifest.runtime_dir.join("resources");
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::write(
            resources.join("server_models.json"),
            json!({
                "Qwen3-0.6B-GGUF": {
                    "recipe": "llamacpp",
                    "checkpoint": "owner/serve-test-repo:Q4_0",
                    "suggested": true,
                    "size": 0.38,
                    "labels": labels
                }
            })
            .to_string(),
        )
        .unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn serve_errors_before_the_server_starts_leave_state_failed() {
        use crate::test_http::fake_runtime;
        // Each case fails somewhere between the `starting` state being written and a
        // server being spawned. None may leave the state at `starting`, and the
        // error that reaches the caller is the original one.
        for (case, model_ref, with_binary, pull_exit, expected) in [
            // serving_route: the selected backend's binary is missing.
            (
                "missing binary",
                "owner/serve-test-repo:Q4_0",
                false,
                0,
                "no selected GPU llama-server",
            ),
            // serving_route: a checkpoint without a variant.
            (
                "invalid checkpoint",
                "owner/serve-test-repo",
                true,
                0,
                "needs an explicit GGUF variant",
            ),
            // ensure_model_in: the download fails.
            (
                "failed pull",
                "owner/serve-test-repo:Q4_0",
                true,
                7,
                "Lemonade pull of `owner/serve-test-repo:Q4_0` failed",
            ),
            // ensure_model_in: the download succeeds but yields no usable GGUF.
            (
                "pull without file",
                "owner/serve-test-repo:Q4_0",
                true,
                0,
                "did not download",
            ),
        ] {
            let temporary = tempfile::tempdir().unwrap();
            let dir = temporary.path();
            let manifest = fake_runtime::manifest(dir, pull_exit, None);
            if with_binary {
                install_fake_llama_server(&manifest, "#!/bin/sh\nexit 0\n");
            }
            let request = fake_request(dir, model_ref);
            let context = fake_context(dir, manifest);
            let error = serve_http_resolving(request.clone(), |_| Ok(context))
                .expect_err(case)
                .to_string();
            assert!(error.contains(expected), "{case}: {error}");
            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(state["status"], "failed", "{case}");
            assert_eq!(state["model_ref"], model_ref, "{case}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn serve_error_while_resolving_the_runtime_marks_launch_state_failed() {
        // `launch` wrote `starting` before the wrapper ran; a wrapper that fails to
        // resolve its runtime must not leave that behind.
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let request = fake_request(dir, "qwen-smoke");
        std::fs::write(
            &request.state_path,
            json!({"status": "starting"}).to_string(),
        )
        .unwrap();
        let error = serve_http_resolving(request.clone(), |_| anyhow::bail!("no runtime"))
            .unwrap_err()
            .to_string();
        assert_eq!(error, "no runtime");
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["status"], "failed");
        // With no state file there is nothing to mark, and none is invented.
        let missing = fake_request(&dir.join("elsewhere"), "qwen-smoke");
        let _ = serve_http_resolving(missing.clone(), |_| anyhow::bail!("no runtime"));
        assert!(!missing.state_path.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_serve_through_serve_http_uses_the_requested_alias() {
        use crate::test_http::{Reply, SERVE_FIXTURE_DEADLINE, fake_runtime, spawn_fixture};
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_runtime::manifest(dir, 0, None);
        write_registry(&manifest);
        let args_file = dir.join("server-args.txt");
        install_fake_llama_server(
            &manifest,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexit 0\n",
                args_file.display()
            ),
        );
        // The registered checkpoint is already cached, so nothing is downloaded.
        let gguf = dir.join(
            "cache/huggingface/hub/models--owner--serve-test-repo/snapshots/rev/model-Q4_0.gguf",
        );
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"gguf").unwrap();
        let (port, server) = spawn_fixture(SERVE_FIXTURE_DEADLINE, |recorded| {
            let chat = recorded.method == "POST";
            Reply {
                status: 200,
                body: if chat {
                    json!({"choices": [{"message": {"content": "ok"}}]})
                } else {
                    json!({"data": [{"id": "qwen-smoke"}]})
                }
                .to_string(),
                last: chat,
            }
        });
        let mut request = fake_request(dir, "qwen-smoke");
        request.port = port;
        let context = fake_context(dir, manifest);
        serve_http_resolving(request.clone(), |_| Ok(context)).unwrap();

        let args = std::fs::read_to_string(&args_file)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let after = |flag: &str| {
            let at = args.iter().position(|arg| arg == flag).expect(flag);
            args[at + 1].clone()
        };
        // Served under exactly the name that was requested, not the registered name.
        assert_eq!(after("--alias"), "qwen-smoke", "{args:?}");
        assert_eq!(after("-m"), gguf.display().to_string(), "{args:?}");
        assert_eq!(after("--port"), port.to_string(), "{args:?}");
        let chat = server
            .join()
            .unwrap()
            .into_iter()
            .find(|recorded| recorded.method == "POST")
            .expect("smoke request");
        assert_eq!(
            serde_json::from_str::<Value>(&chat.body).unwrap()["model"],
            "qwen-smoke"
        );
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["model_ref"], "qwen-smoke");
        assert_eq!(state["canonical_model_id"], "qwen-smoke");
        assert_eq!(state["status"], "stopped");
    }

    /// The pinned 2026.47.1 catalog labels its small chat models `chat`. A serve
    /// of such a name must take the direct route, not start the router; the
    /// recorded load method says which one served.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_registered_name_labelled_chat_is_served_directly_through_serve_http() {
        use crate::test_http::{Reply, SERVE_FIXTURE_DEADLINE, fake_runtime, spawn_fixture};
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_runtime::manifest(dir, 0, None);
        write_registry_with_labels(&manifest, &["chat", "reasoning"]);
        install_fake_llama_server(&manifest, "#!/bin/sh\nexit 0\n");
        let gguf = dir.join(
            "cache/huggingface/hub/models--owner--serve-test-repo/snapshots/rev/model-Q4_0.gguf",
        );
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"gguf").unwrap();
        let (port, server) = spawn_fixture(SERVE_FIXTURE_DEADLINE, |recorded| {
            let chat = recorded.method == "POST";
            Reply {
                status: 200,
                body: if chat {
                    json!({"choices": [{"message": {"content": "ok"}}]})
                } else {
                    json!({"data": [{"id": "Qwen3-0.6B-GGUF"}]})
                }
                .to_string(),
                last: chat,
            }
        });
        let mut request = fake_request(dir, "Qwen3-0.6B-GGUF");
        request.port = port;
        let context = fake_context(dir, manifest);
        serve_http_resolving(request.clone(), |_| Ok(context)).unwrap();
        server.join().unwrap();

        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(
            state["load_response"]["method"], "lemonade-packaged-llama-server",
            "{state}"
        );
        assert_eq!(state["backend_mode"], "lemonade-packaged-llama-server");
    }

    /// Every serve records what the backend test run found, before the model
    /// is loaded and `backend_state` becomes `ready`: a reader looking at a
    /// service that never got that far can tell a backend that was checked and
    /// works from one that was never checked at all (ROCMAI-545).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_serve_records_that_the_backend_was_test_run_before_the_model_is_loaded() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        install_fake_llama_server(&manifest, "#!/bin/sh\nexit 0\n");
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        crate::state::write_running_state(
            &request,
            &install::LemonadeRuntime {
                manifest: manifest.clone(),
            },
            std::process::id(),
            None,
            "starting",
        )
        .unwrap();

        record_backend_test_run(
            &request,
            &manifest,
            &crate::process::LemonadeProcessEnvironment::default(),
            &crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(dir),
            true,
        )
        .unwrap();

        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["backend_state"], "verified", "{state}");
        assert_eq!(state["backend_requested"], "vulkan", "{state}");
        assert_eq!(state["backend_test_run"]["status"], "ok", "{state}");
        assert_eq!(
            state["backend_test_run"]["devices"],
            json!(["Vulkan0"]),
            "the devices the backend listed are what make `verified` mean anything: {state}"
        );
    }

    /// Each of the four things the test run can have found reaches the service
    /// state as a different word, because a reader has to be able to tell them
    /// apart: a backend that passed, one nobody checked, one that was checked
    /// and found broken, and one where the check itself could not be carried
    /// out. `skipped` read as `verified` would claim a verification that never
    /// happened; `uncheckable` read as `unusable` would blame a backend for a
    /// `TMPDIR` that was full.
    #[test]
    fn what_the_test_run_found_reaches_the_state_as_four_distinguishable_words() {
        let binary = Path::new("/opt/lemonade/bin/llamacpp/vulkan/llama-server");
        let patch = |outcome| backend_test_run_patch("vulkan", binary, &outcome);

        let verified = patch(Ok(crate::backend_probe::BackendTestRun {
            devices: vec!["Vulkan0".to_owned()],
            skipped: false,
        }));
        assert_eq!(verified["backend_state"], "verified");
        assert_eq!(verified["backend_test_run"]["devices"], json!(["Vulkan0"]));

        let skipped = patch(Ok(crate::backend_probe::BackendTestRun {
            devices: Vec::new(),
            skipped: true,
        }));
        assert_eq!(skipped["backend_state"], "skipped", "{skipped}");
        assert_eq!(skipped["backend_test_run"]["status"], "skipped");
        assert_eq!(skipped["backend_test_run"]["devices"], json!([]));

        let unusable = patch(Err(anyhow::anyhow!("it ended with exit code 134")));
        assert_eq!(unusable["backend_state"], "unusable", "{unusable}");
        assert!(
            unusable["backend_test_run"]["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("exit code 134")),
            "{unusable}"
        );

        let uncheckable = patch(crate::backend_probe::verify_backend_runs_with(
            "vulkan",
            binary,
            &mut |_| {
                crate::backend_probe::ProbeRun::CheckUnavailable(
                    "No space left on device".to_owned(),
                )
            },
        ));
        assert_eq!(uncheckable["backend_state"], "uncheckable", "{uncheckable}");
        assert_eq!(uncheckable["backend_test_run"]["status"], "uncheckable");
    }

    /// The serve path runs the backend once a route has been chosen and before
    /// that route launches anything: a backend that will not run stops
    /// `serve_http` where it stands, rather than at a readiness wait minutes
    /// later (ROCMAI-545). Reached through the real entry point, so removing the
    /// step fails this test rather than only the ones that call it directly.
    /// (That the probe runs *after* routing, never before it, is
    /// `a_request_serving_route_refuses_by_shape_never_reaches_the_backend_probe`.)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_serve_stops_at_once_when_the_backend_will_not_run() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        write_registry(&manifest);
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            "#!/bin/sh\nexit 134\n",
        );
        let gguf = dir.join(
            "cache/huggingface/hub/models--owner--serve-test-repo/snapshots/rev/model-Q4_0.gguf",
        );
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"gguf").unwrap();
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        let context = fake_context(dir, manifest);

        let started = std::time::Instant::now();
        let error = serve_http_resolving(request.clone(), |_| Ok(context))
            .expect_err("a backend that will not run cannot serve")
            .to_string();

        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the serve waited rather than test-running the backend"
        );
        assert!(error.contains("will not run"), "{error}");
        assert!(error.contains("exit code 134 (0x00000086)"), "{error}");
        assert!(
            error.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "{error}"
        );
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["status"], "failed", "{state}");
        assert_eq!(state["backend_state"], "unusable", "{state}");
    }

    /// And a backend that will not run is recorded as unusable, with the reason,
    /// rather than leaving the last thing written (`starting`) to be read as a
    /// backend nobody had any trouble with.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_serve_whose_backend_will_not_run_records_it_as_unusable_with_the_reason() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        // Not through `install_fake_llama_server`: this one stands for a
        // backend that does not work, which is the case that helper exists to
        // keep out of every other test.
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            "#!/bin/sh\nexit 134\n",
        );
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        crate::state::write_running_state(
            &request,
            &install::LemonadeRuntime {
                manifest: manifest.clone(),
            },
            std::process::id(),
            None,
            "starting",
        )
        .unwrap();

        let error = record_backend_test_run(
            &request,
            &manifest,
            &crate::process::LemonadeProcessEnvironment::default(),
            &crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(dir),
            true,
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("will not run"), "{error}");
        assert!(error.contains("exit code 134 (0x00000086)"), "{error}");
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["backend_state"], "unusable", "{state}");
        assert!(
            state["backend_test_run"]["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("exit code 134")),
            "the reason has to survive into the record, not only the terminal: {state}"
        );
    }

    /// A backend that genuinely needs its own directory on the library search
    /// path to start — not a hypothetical: the packaged server can ship a
    /// shared library beside itself — must be probed with that directory
    /// already in place for the direct route, the same way
    /// `serve_direct_llama_server_within` augments the environment before the
    /// real launch (ROCMAI-545 review B1). Probing with the plain environment
    /// would refuse a backend the real launch would have started fine.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_direct_routes_probe_sees_the_servers_own_directory_on_the_library_path() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        // Fails outright unless its own directory is already on
        // `LD_LIBRARY_PATH` — standing in for a packaged server whose shared
        // library sits beside it.
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            "#!/bin/sh\n\
             case \":$LD_LIBRARY_PATH:\" in\n\
             *:\"$(cd \"$(dirname \"$0\")\" && pwd)\":*) ;;\n\
             *) exit 127 ;;\n\
             esac\n\
             case \"$1\" in\n\
             --list-devices) echo 'Available devices:'; \
             echo '  ROCm0: Test GPU (16384 MiB, 16384 MiB free)' ;;\n\
             esac\n",
        );
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        crate::state::write_running_state(
            &request,
            &install::LemonadeRuntime {
                manifest: manifest.clone(),
            },
            std::process::id(),
            None,
            "starting",
        )
        .unwrap();

        record_backend_test_run(
            &request,
            &manifest,
            &crate::process::LemonadeProcessEnvironment::default(),
            &crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(dir),
            true,
        )
        .unwrap();

        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(
            state["backend_state"], "verified",
            "the direct route's probe must see the server's own directory on \
             the library path, as the real launch will: {state}"
        );
    }

    /// The router route's probe is not augmented: `lemond`, not `rocm`, runs
    /// the backend on that route, and resolves its own library needs. Probing
    /// with the direct route's augmentation would test an environment the
    /// router's real launch never uses.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_router_routes_probe_does_not_see_the_direct_routes_own_library_addition() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            "#!/bin/sh\n\
             case \":$LD_LIBRARY_PATH:\" in\n\
             *:\"$(cd \"$(dirname \"$0\")\" && pwd)\":*) exit 0 ;;\n\
             esac\n\
             exit 127\n",
        );
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        crate::state::write_running_state(
            &request,
            &install::LemonadeRuntime {
                manifest: manifest.clone(),
            },
            std::process::id(),
            None,
            "starting",
        )
        .unwrap();

        record_backend_test_run(
            &request,
            &manifest,
            &crate::process::LemonadeProcessEnvironment::default(),
            &crate::runtime_dir::ParentRuntimeEnvironment::rooted_at(dir),
            false,
        )
        .unwrap_err();

        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(
            state["backend_state"], "unusable",
            "the router route must not be probed with the direct route's own \
             library addition: {state}"
        );
    }

    /// The ordering this guards: the backend probe must run only after
    /// `serving_route` has already decided whether this request can be served
    /// at all, so a request refused by its own shape never pays for a probe it
    /// was never going to need. A recipe mismatch is the case to pin, rather
    /// than a missing binary: `serving_route`'s missing-binary bail and the
    /// probe's own no-op both key off the same "binary absent" condition, so a
    /// probe running ahead of that particular bail would still look like a
    /// no-op. A recipe mismatch fires independently of whether a binary
    /// exists, so if the probe ran before routing here, it would reach and
    /// invoke the real binary this test plants, not silently skip it
    /// (ROCMAI-545).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_request_serving_route_refuses_by_shape_never_reaches_the_backend_probe() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let mut manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        manifest.backend_recipe = "oga".to_owned();
        let probed_marker = dir.join("probed.marker");
        crate::test_http::fake_runtime::write_executable(
            &manifest
                .runtime_dir
                .join("bin/llamacpp/vulkan/llama-server"),
            &format!("#!/bin/sh\ntouch '{}'\nexit 0\n", probed_marker.display()),
        );
        let request = fake_request(dir, "owner/serve-test-repo:Q4_0");
        let context = fake_context(dir, manifest);

        let error = serve_http_resolving(request, |_| Ok(context))
            .expect_err("a recipe that cannot serve this checkpoint directly refuses it")
            .to_string();

        assert!(
            error.contains("does not support direct HF checkpoint serving"),
            "{error}"
        );
        assert!(
            !probed_marker.exists(),
            "the backend probe ran even though serving_route had already refused the request"
        );
    }

    #[cfg(target_os = "linux")]
    fn fallback_fixture(
        dir: &Path,
        script: &str,
    ) -> (
        ServeContext,
        ServeHttpRequest,
        std::path::PathBuf,
        u16,
        std::thread::JoinHandle<Vec<crate::test_http::Recorded>>,
    ) {
        fallback_fixture_with(dir, script, true)
    }

    /// `cached` is whether the GGUF is already in the hub cache. When it is not,
    /// the fake `lemonade pull` puts it there, so the fallback runs a pull.
    #[cfg(target_os = "linux")]
    fn fallback_fixture_with(
        dir: &Path,
        script: &str,
        cached: bool,
    ) -> (
        ServeContext,
        ServeHttpRequest,
        std::path::PathBuf,
        u16,
        std::thread::JoinHandle<Vec<crate::test_http::Recorded>>,
    ) {
        use crate::test_http::{Reply, SERVE_FIXTURE_DEADLINE, fake_runtime, spawn_fixture};
        let pulled = "models--owner--serve-test-repo/snapshots/rev/model-Q4_0.gguf";
        let manifest = fake_runtime::manifest(dir, 0, (!cached).then_some(pulled));
        write_registry(&manifest);
        install_fake_llama_server(&manifest, script);
        let gguf = dir.join("cache/huggingface/hub").join(pulled);
        if cached {
            std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
            std::fs::write(&gguf, b"gguf").unwrap();
        }
        let (port, server) = spawn_fixture(SERVE_FIXTURE_DEADLINE, |recorded| {
            let chat = recorded.method == "POST";
            Reply {
                status: 200,
                body: if chat {
                    json!({"choices": [{"message": {"content": "ok"}}]})
                } else {
                    json!({"data": [{"id": "qwen-smoke"}]})
                }
                .to_string(),
                last: chat,
            }
        });
        let mut request = fake_request(dir, "qwen-smoke");
        request.port = port;
        request.log_path = Some(dir.join("serve.log"));
        (fake_context(dir, manifest), request, gguf, port, server)
    }

    #[cfg(target_os = "linux")]
    fn args_script(args_file: &Path) -> String {
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexit 0\n",
            args_file.display()
        )
    }

    // The Linux fallback from a failed router load to direct serving has no
    // Gherkin scenario: forcing the router to reject a model needs a real
    // `lemond` failure that no safe, deterministic e2e hook produces. These
    // tests and `only_a_load_or_verification_failure_is_eligible_for_direct_fallback`
    // in router_serve.rs cover it; `serve-57` stays the real-hardware check of
    // the router route.
    #[cfg(target_os = "linux")]
    fn marked_load_failure() -> anyhow::Error {
        anyhow::Error::msg("load exploded").context(crate::router_serve::RouterLoadFailure(
            "failed to load qwen-smoke".to_owned(),
        ))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn router_load_failure_falls_back_to_the_selected_gpu_llama_server() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let args_file = dir.join("server-args.txt");
        let (context, request, gguf, port, server) =
            fallback_fixture(dir, &args_script(&args_file));
        with_direct_fallback(
            Err(marked_load_failure()),
            &context.paths,
            &request,
            &context.runtime,
            &context.process_env,
            request.log_path.as_deref(),
            &context.parent,
            true,
        )
        .unwrap();
        server.join().unwrap();

        // The state shows a direct serve that ran, under the requested name.
        let args = std::fs::read_to_string(&args_file).unwrap();
        assert!(
            args.contains(&format!("-m\n{}\n", gguf.display())),
            "{args}"
        );
        assert!(args.contains(&format!("--port\n{port}\n")), "{args}");
        assert!(args.contains("--alias\nqwen-smoke\n"), "{args}");
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["status"], "stopped");
        // The message names the backend of the server it launched, derived from
        // the same path, and says it is not ROCm.
        let log = std::fs::read_to_string(request.log_path.as_ref().unwrap()).unwrap();
        assert!(
            log.contains("serving it directly with the selected vulkan GPU llama-server"),
            "{log}"
        );
        assert!(log.contains("load exploded"), "{log}");
        assert!(
            log.contains("Lemonade is serving on the vulkan GPU backend, not ROCm"),
            "{log}"
        );
        assert!(!log.contains("cpu"), "{log}");
    }

    /// The router leaves the state at `running`, naming its own server. While the
    /// fallback pulls the model, a reader must see `starting` and no server pid:
    /// `identity_from_state` prefers `server_pid`, so a dead router's pid left in
    /// place would point `stop` at the wrong process. The fake `lemonade pull`
    /// copies the state file as it is at that moment, and the server then runs to
    /// completion.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_state_says_starting_while_the_fallback_pulls_the_model() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let args_file = dir.join("server-args.txt");
        let (context, request, _gguf, _port, server) =
            fallback_fixture_with(dir, &args_script(&args_file), false);
        // What the failed router serve left behind.
        crate::state::merge_json_state(
            &request.state_path,
            &serde_json::json!({
                "status": "running",
                "pid": std::process::id(),
                "server_pid": 4_000_000,
                "server_start_ticks": 7,
            }),
        )
        .unwrap();
        with_direct_fallback(
            Err(marked_load_failure()),
            &context.paths,
            &request,
            &context.runtime,
            &context.process_env,
            request.log_path.as_deref(),
            &context.parent,
            true,
        )
        .unwrap();
        server.join().unwrap();
        let during: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("state-at-pull.json")).expect("a pull ran"),
        )
        .unwrap();
        assert_eq!(during["status"], "starting", "{during}");
        assert!(during["server_pid"].is_null(), "{during}");
        assert!(during["server_start_ticks"].is_null(), "{during}");
        // Until the direct server runs, the launcher is the process to stop.
        assert_eq!(
            crate::state::identity_from_state(&during).map(|identity| identity.pid),
            Some(std::process::id()),
            "{during}"
        );
        // The fallback then went on to serve.
        assert!(args_file.exists(), "the direct server ran");
    }

    /// The router leaves the state at `running`; the fallback sets `starting`
    /// before it downloads or spawns and puts `failed` back when it does not
    /// produce a server, so a reader never sees a stuck `starting` after a
    /// fallback that does not.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_fallback_that_cannot_get_the_model_ends_failed_not_starting() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        // `lemonade pull` exits 1 and no GGUF is cached.
        let manifest = crate::test_http::fake_runtime::manifest(dir, 1, None);
        write_registry(&manifest);
        install_fake_llama_server(&manifest, "#!/bin/sh\nexit 0\n");
        let mut request = fake_request(dir, "qwen-smoke");
        request.log_path = Some(dir.join("serve.log"));
        let context = fake_context(dir, manifest);
        let error = with_direct_fallback(
            Err(marked_load_failure()),
            &context.paths,
            &request,
            &context.runtime,
            &context.process_env,
            request.log_path.as_deref(),
            &context.parent,
            true,
        )
        .unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("load exploded"), "{text}");
        assert!(text.contains("fallback also failed"), "{text}");
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["status"], "failed", "{state}");
    }

    /// The Windows half of the fallback rule, through the whole serve: a router
    /// that fails to verify its model is not retried directly when the host is not
    /// Linux, though a GPU llama-server is installed and the model is cached.
    /// `is_linux` comes from the serve context, so this fails if either the route
    /// choice or the fallback reads the host instead.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_router_load_failure_is_not_served_directly_when_the_host_is_not_linux() {
        use crate::test_http::{Reply, SERVE_FIXTURE_DEADLINE, fake_runtime, spawn_fixture};
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_runtime::manifest(dir, 0, None);
        // `lemonade backends` lists vulkan as installed, whatever server it is told to
        // ask; every other call succeeds.
        fake_runtime::write_executable(
            &manifest.lemonade,
            "#!/bin/sh\ncase \" $* \" in\n  *\" backends \"*) echo 'llamacpp vulkan installed ok' ;;\nesac\nexit 0\n",
        );
        write_registry(&manifest);
        let args_file = dir.join("server-args.txt");
        install_fake_llama_server(&manifest, &args_script(&args_file));
        let gguf = dir.join(
            "cache/huggingface/hub/models--owner--serve-test-repo/snapshots/rev/model-Q4_0.gguf",
        );
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"gguf").unwrap();
        // The endpoint answers, but never lists the model: the router's load is
        // verified false, which is a tagged load failure.
        let (port, _server) = spawn_fixture(SERVE_FIXTURE_DEADLINE, |_| Reply {
            status: 200,
            body: json!({"data": []}).to_string(),
            last: false,
        });
        let mut request = fake_request(dir, "qwen-smoke");
        request.port = port;
        request.log_path = Some(dir.join("serve.log"));
        let mut context = fake_context(dir, manifest);
        context.is_linux = false;
        let error = serve_http_resolving(request.clone(), |_| Ok(context))
            .unwrap_err()
            .to_string();
        assert!(error.contains("failed to verify qwen-smoke"), "{error}");
        assert!(!args_file.exists(), "no llama-server may have started");
        let state = crate::state::read_service_state(&request.state_path).unwrap();
        assert_eq!(state["status"], "failed", "{state}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_a_router_load_failure_may_fall_back_and_only_on_linux() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let args_file = dir.join("server-args.txt");
        let (context, request, _gguf, _port, server) =
            fallback_fixture(dir, &args_script(&args_file));
        let run = |result: Result<()>, is_linux: bool| {
            with_direct_fallback(
                result,
                &context.paths,
                &request,
                &context.runtime,
                &context.process_env,
                request.log_path.as_deref(),
                &context.parent,
                is_linux,
            )
        };
        // A server that never became ready, a failed backend selection or a later
        // exit is returned as it is, though a direct route is open.
        let other = run(
            Err(anyhow::anyhow!("Lemonade server did not become ready")),
            true,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(other, "Lemonade server did not become ready");
        // Off Linux the router's own error is returned unchanged.
        let windows = run(Err(marked_load_failure()), false)
            .unwrap_err()
            .to_string();
        assert_eq!(windows, "failed to load qwen-smoke");
        assert!(!args_file.exists(), "no llama-server may have started");
        assert!(!request.log_path.as_ref().unwrap().exists());
        // The state the router left is settled by the fallback; with no direct
        // route open the failure is final.
        assert_eq!(
            crate::state::read_service_state(&request.state_path).unwrap()["status"],
            "failed"
        );
        drop(server);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn fallback_never_serves_through_a_missing_or_cpu_backend() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = crate::test_http::fake_runtime::manifest(dir, 0, None);
        write_registry(&manifest);
        let request = fake_request(dir, "qwen-smoke");
        // The selected GPU backend has no llama-server: nothing to fall back to.
        assert!(crate::direct_llama::direct_fallback_route(&manifest, &request, true).is_none());
        // Only a CPU llama-server exists and the backend is CPU: still refused.
        let mut cpu = manifest.clone();
        cpu.backend_name = "cpu".to_owned();
        crate::test_http::fake_runtime::write_executable(
            &cpu.runtime_dir.join("bin/llamacpp/cpu/llama-server"),
            "#!/bin/sh\nexit 0\n",
        );
        assert!(crate::direct_llama::direct_fallback_route(&cpu, &request, true).is_none());
        // With the selected GPU backend installed the route opens on Linux only.
        install_fake_llama_server(&manifest, "#!/bin/sh\nexit 0\n");
        assert!(crate::direct_llama::direct_fallback_route(&manifest, &request, true).is_some());
        assert!(crate::direct_llama::direct_fallback_route(&manifest, &request, false).is_none());
    }

    #[test]
    fn stop_scope_targets_only_the_recorded_lemonade_server() {
        assert_eq!(STOP_SCOPE, rocm_core::KillScope::Single);
    }

    /// A `ResolveModel` request as `rocm serve` makes it for a plain
    /// `rocm serve <model> --engine lemonade`: no runtime, no device policy, no
    /// recipe, so only the model reference is under test.
    fn resolve_model_request(model_ref: &str) -> ResolveModelRequest {
        ResolveModelRequest {
            model_ref: model_ref.to_owned(),
            runtime_id: None,
            device_policy: None,
            recipe_override: None,
            engine_recipe: None,
        }
    }

    #[test]
    fn resolving_a_hugging_face_repo_without_a_variant_is_refused() {
        let error = resolve_model_response(resolve_model_request("Qwen/Qwen2.5-1.5B-Instruct"))
            .expect_err("a bare owner/repo has no GGUF to serve and must be refused up front");
        let message = error.to_string();
        assert!(
            message.contains("`owner/repo:<variant>`"),
            "the refusal must show the form that would work, got:\n{message}"
        );
        // The repository was never inspected, so naming a quantization would be a
        // guess — and a wrong guess sends the user into a second failure. This
        // repo, for one, ships only safetensors and has no `Q4_K_M` build.
        assert!(
            !message.contains("Q4_K_M") && !message.contains("Q4_0"),
            "the refusal must not suggest a quantization the CLI has not seen, got:\n{message}"
        );
    }

    #[test]
    fn resolving_a_servable_model_still_succeeds() {
        // An `owner/repo:variant` is passed through verbatim: the user named an
        // exact checkpoint and quantization, and nothing may substitute for it.
        for model_ref in [
            "Qwen/Qwen2.5-1.5B-Instruct:Q4_K_M",
            "unsloth/Qwen3-0.6B-GGUF:Q4_0",
        ] {
            let response = resolve_model_response(resolve_model_request(model_ref))
                .unwrap_or_else(|error| panic!("{model_ref} must still resolve: {error}"));
            assert_eq!(response.canonical_model_id, model_ref);
        }
        // Short names are not checkpoints at all, so the guard must leave them to
        // the alias expansion that has always handled them.
        for model_ref in ["qwen", DEFAULT_MODEL] {
            let response = resolve_model_response(resolve_model_request(model_ref))
                .unwrap_or_else(|error| panic!("{model_ref} must still resolve: {error}"));
            assert_eq!(response.canonical_model_id, DEFAULT_MODEL);
        }
    }

    /// The engine protocol contract, the same check every engine runs: see
    /// [`rocm_engine_protocol::engine_contract`].
    #[test]
    fn stdio_answers_hold_the_engine_protocol_contract() {
        rocm_engine_protocol::engine_contract::assert_engine_holds_protocol_contract(
            "lemonade",
            answer_stdio,
            handle_envelope,
        );
    }
}
