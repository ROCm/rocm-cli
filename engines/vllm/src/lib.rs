// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The vLLM engine adapter (`rocm-engine-vllm`): the crate root, which dispatches the CLI
//! subcommands and engine request envelopes to the domain modules.
//!
//! Over `stdio` a request is read through the shared `rocm_engine_protocol::answer_engine_request`,
//! which refuses one for an incompatible protocol before its payload is read. Besides dispatch the
//! root keeps only the few items shared across modules, and the `rocm install sdk` lookups
//! (`verified_torchaudio_release`, `verified_torch_stack_series`) that read the discovery table.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use rocm_core::{AppPaths, DEFAULT_LOCAL_PORT};
use rocm_engine_protocol::{
    DetectRequest, DetectResponse, DevicePolicy, EndpointRequest, EngineCapabilities,
    EngineDeviceAvailability, EngineMethod, EngineRecipeHint, EngineRequestEnvelope,
    EngineResponseEnvelope, HealthcheckRequest, InstallRequest, LaunchRequest, LogsRequest,
    ResolveModelRequest, StopRequest,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::io::{Read, Write};
use std::path::PathBuf;

mod discover_builds;
mod endpoint_auth;
mod flash_attn_smoke;
mod install;
mod process;
mod repair;
mod runtime;
mod startup_diagnostics;
mod state;
mod wheel_builds;

pub(crate) const ENGINE_NAME: &str = "vllm";

/// The torchaudio release (no `+rocm…` local label) confirmed on hardware for
/// `rocm_sdk_version`'s ROCm `major.minor` line, if one is recorded.
///
/// The single source of truth is this crate's ROCm 10.x discover-build table,
/// which pins it for the vLLM install; `rocm install sdk` reads it here so the
/// SDK pins the same build instead of keeping a second copy. `None` means no
/// build has been verified for that line, not that none works.
pub fn verified_torchaudio_release(rocm_sdk_version: &str) -> Option<&'static str> {
    wheel_builds::verified_torchaudio_release(rocm_sdk_version)
}

/// The `(torch, torchvision)` series the vLLM discover table pairs for
/// `rocm_sdk_version`'s ROCm `major.minor` line, if it has a row.
///
/// Like [`verified_torchaudio_release`], read by `rocm install sdk` so the SDK
/// and its vLLM install share one table instead of two copies of the pairing.
pub fn verified_torch_stack_series(rocm_sdk_version: &str) -> Option<(&'static str, &'static str)> {
    wheel_builds::verified_torch_stack_series(rocm_sdk_version)
}

/// Test-only: the message this engine fails a launch with when the vLLM server
/// process exits before becoming ready.
///
/// Behind `e2e-test-hooks`, so it is compiled out of shipped binaries. The
/// message is computed for a startup log the caller planted.
///
/// `rocm serve`'s e2e fault injection calls this so a GPU-less lane can drive
/// the real startup-failure text — including the diagnostic hints the engine
/// derives from that log — without a vLLM runtime or a GPU to fail on. The
/// failure condition and the log contents are fabricated; everything read out of
/// the log, and the whole message built around it, is the production path.
#[cfg(feature = "e2e-test-hooks")]
pub fn e2e_exited_before_ready_message(
    status: &str,
    log_path: &std::path::Path,
    reservation: rocm_core::VllmMemoryReservation,
) -> String {
    startup_diagnostics::exited_before_ready_message(status, Some(log_path), reservation)
}

pub(crate) const DEFAULT_HOST: &str = "127.0.0.1";

#[derive(Parser, Debug)]
#[command(name = "rocm-engine-vllm", about = "rocm-cli vLLM engine adapter")]
struct Cli {
    #[command(subcommand)]
    command: CommandKind,
}

#[derive(Subcommand, Debug)]
enum CommandKind {
    Detect,
    Capabilities,
    Install {
        #[arg(long, default_value = "external-vllm")]
        runtime_id: String,
        #[arg(long)]
        reinstall: bool,
    },
    ResolveModel {
        model_ref: String,
        #[arg(long)]
        device_policy: Option<String>,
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
        gpu: Option<String>,
        #[arg(long)]
        runtime_id: Option<String>,
        #[arg(long)]
        env_id: Option<String>,
    },
    Stdio,
    ServeHttp {
        service_id: String,
        model_ref: String,
        #[arg(long, default_value = DEFAULT_HOST)]
        host: String,
        #[arg(long, default_value_t = DEFAULT_LOCAL_PORT)]
        port: u16,
        #[arg(long, default_value = "gpu_required")]
        device_policy: String,
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long)]
        runtime_id: Option<String>,
        #[arg(long)]
        env_id: Option<String>,
        #[arg(long)]
        state_path: PathBuf,
        #[arg(long)]
        engine_recipe_json: Option<String>,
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
    pub(crate) engine_recipe: Option<EngineRecipeHint>,
}

/// Required launch flags an accepted engine recipe carries for `vllm serve`.
///
/// Shared by `process.rs` (building the actual argv) and `state.rs` (mirroring
/// those flags into the running-state payload) so neither has to depend on the
/// other for it.
pub(crate) fn engine_recipe_launch_args(engine_recipe: Option<&EngineRecipeHint>) -> Vec<String> {
    engine_recipe
        .map(|hint| hint.required_flags.clone())
        .unwrap_or_default()
}

pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        CommandKind::Detect => print_json(&detect_response())?,
        CommandKind::Capabilities => print_json(&capabilities())?,
        CommandKind::Install {
            runtime_id,
            reinstall,
        } => print_json(&crate::install::install_response(InstallRequest {
            runtime_id,
            python_version: None,
            env_root: None,
            reinstall,
        })?)?,
        CommandKind::ResolveModel {
            model_ref,
            device_policy,
        } => print_json(&crate::process::resolve_model_response(
            ResolveModelRequest {
                model_ref,
                runtime_id: None,
                device_policy: device_policy
                    .as_deref()
                    .map(|value| crate::process::parse_device_policy_arg(Some(value)))
                    .transpose()?,
                recipe_override: None,
                engine_recipe: None,
            },
        )?)?,
        CommandKind::Launch {
            service_id,
            model_ref,
            host,
            port,
            device_policy,
            gpu,
            runtime_id,
            env_id,
        } => print_json(&crate::process::launch_service(LaunchRequest {
            service_id,
            env_id,
            runtime_id,
            model_ref,
            host,
            port,
            device_policy: Some(crate::process::parse_device_policy_arg(
                device_policy.as_deref(),
            )?),
            endpoint_mode: Some("openai".to_owned()),
            engine_recipe: None,
            gpu_selection: crate::process::parse_gpu_selection_arg(gpu.as_deref())?,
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
            gpu,
            runtime_id,
            env_id,
            state_path,
            engine_recipe_json,
        } => {
            let log_path = AppPaths::discover()?
                .engine_logs_dir(ENGINE_NAME)
                .join(format!("{service_id}.log"));
            crate::process::serve_http(ServeHttpRequest {
                service_id,
                model_ref,
                host,
                port,
                device_policy: crate::process::parse_device_policy_arg(Some(&device_policy))?,
                gpu_indices: crate::process::parse_gpu_indices_arg(gpu.as_deref())?,
                runtime_id,
                env_id,
                state_path,
                log_path: Some(log_path),
                engine_recipe: crate::process::parse_engine_recipe_json(engine_recipe_json)?,
            })?;
        }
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
    engine_recipe: Option<EngineRecipeHint>,
) -> Result<()> {
    crate::process::serve_http(ServeHttpRequest {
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
        EngineMethod::Install => deserialize_and_respond::<InstallRequest, _, _>(
            envelope.payload,
            crate::install::install_response,
        ),
        EngineMethod::ResolveModel => deserialize_and_respond::<ResolveModelRequest, _, _>(
            envelope.payload,
            crate::process::resolve_model_response,
        ),
        EngineMethod::Launch => deserialize_and_respond::<LaunchRequest, _, _>(
            envelope.payload,
            crate::process::launch_service,
        ),
        EngineMethod::Healthcheck => deserialize_and_respond::<HealthcheckRequest, _, _>(
            envelope.payload,
            crate::state::healthcheck_service,
        ),
        EngineMethod::Endpoint => deserialize_and_respond::<EndpointRequest, _, _>(
            envelope.payload,
            crate::state::endpoint_response,
        ),
        EngineMethod::Stop => deserialize_and_respond::<StopRequest, _, _>(
            envelope.payload,
            crate::process::stop_service,
        ),
        EngineMethod::Logs => deserialize_and_respond::<LogsRequest, _, _>(
            envelope.payload,
            crate::state::logs_response,
        ),
    }
}

fn deserialize_and_respond<T, F, U>(payload: Value, handler: F) -> EngineResponseEnvelope
where
    T: DeserializeOwned,
    F: FnOnce(T) -> Result<U>,
    U: Serialize,
{
    match serde_json::from_value::<T>(payload) {
        Ok(request) => match handler(request) {
            Ok(response) => EngineResponseEnvelope::success(response),
            Err(error) => EngineResponseEnvelope::failure("request_failed", error.to_string()),
        },
        Err(error) => EngineResponseEnvelope::failure(
            rocm_engine_protocol::INVALID_PAYLOAD_CODE,
            error.to_string(),
        ),
    }
}

fn detect_response() -> DetectResponse {
    detect_response_for(crate::runtime::resolve_vllm_runtime(None))
}

fn detect_response_for(runtime: anyhow::Result<crate::runtime::VllmRuntime>) -> DetectResponse {
    let installed = runtime.is_ok();
    let mut notes = Vec::new();
    if cfg!(windows) {
        notes.push(windows_unsupported_message().to_owned());
    } else if let Err(error) = runtime.as_ref() {
        notes.push(error.to_string());
    }
    let runtime = runtime.ok();
    if let Some(runtime) = runtime.as_ref() {
        notes.push(format!(
            "vLLM command resolved from {}; no CPU fallback is used",
            runtime.source
        ));
    }
    // Installed is not usable: a vLLM built against another torch resolves and
    // reports a version, yet cannot start. Say so here rather than at serve time.
    let extension_problem = runtime
        .as_ref()
        .filter(|_| !cfg!(windows))
        .and_then(crate::process::vllm_extension_import_problem);
    if let Some(problem) = extension_problem.as_ref() {
        notes.push(problem.clone());
    }

    DetectResponse {
        installed,
        env_id: runtime.as_ref().map(|runtime| runtime.env_id.clone()),
        runtime_kind: Some("external_vllm".to_owned()),
        runtime_executable: runtime
            .as_ref()
            .map(|runtime| runtime.command.display().to_string()),
        managed_env: Some(
            runtime
                .as_ref()
                .is_some_and(crate::runtime::runtime_is_managed),
        ),
        python_version: runtime
            .as_ref()
            .and_then(|runtime| runtime.version.as_ref())
            .map(|version| format!("vllm {version}")),
        torch_version: None,
        transformers_version: None,
        available_devices: vec![rocm_gpu_availability(
            installed,
            cfg!(windows),
            extension_problem,
        )],
        capabilities: capabilities(),
        notes,
    }
}

/// The `rocm_gpu` device entry. An installed vLLM whose compiled extensions
/// cannot import is not available, and says why.
fn rocm_gpu_availability(
    installed: bool,
    windows: bool,
    extension_problem: Option<String>,
) -> EngineDeviceAvailability {
    EngineDeviceAvailability {
        kind: "rocm_gpu".to_owned(),
        available: installed && !windows && extension_problem.is_none(),
        reason: if windows {
            Some(windows_unsupported_message().to_owned())
        } else if let Some(problem) = extension_problem {
            Some(problem)
        } else if installed {
            None
        } else {
            Some("vLLM is not installed in a Linux/WSL ROCm Python environment".to_owned())
        },
    }
}

pub(crate) fn capabilities() -> EngineCapabilities {
    EngineCapabilities {
        cpu: false,
        rocm_gpu: !cfg!(windows),
        openai_compatible: true,
        tool_calling: false,
        quantized_models: "vllm-supported".to_owned(),
        reasoning_parser: false,
    }
}

pub(crate) const fn windows_unsupported_message() -> &'static str {
    "vLLM ROCm serving is supported by rocm-cli only on Linux/WSL; native Windows vLLM is skipped. No CPU fallback is used."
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
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    serde_json::to_writer_pretty(&mut handle, value)?;
    writeln!(&mut handle)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_engine_protocol::ENGINE_RECIPE_CONTRACT_VERSION;
    use serde_json::json;

    #[cfg(unix)]
    #[test]
    fn detect_reports_a_runtime_whose_extensions_do_not_import_as_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let python = dir.path().join("python");
        // Not `fs::write` then run: a concurrent test's fork can keep the write fd
        // open, and the run fails with `Text file busy`.
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\necho '{\"failures\": [{\"module\": \"vllm._rocm_C\", \"error\": \"undefined symbol: x\"}]}'\n",
        )
        .expect("write stand-in interpreter");
        let runtime = crate::runtime::VllmRuntime {
            python_executable: Some(python),
            ..crate::runtime::VllmRuntime::for_test()
        };
        let detect = detect_response_for(Ok(runtime));
        assert!(detect.installed);
        let device = &detect.available_devices[0];
        assert!(!device.available);
        assert!(
            device
                .reason
                .as_deref()
                .is_some_and(|r| r.contains("vllm._rocm_C")),
            "{:?}",
            device.reason
        );
        assert!(
            detect
                .notes
                .iter()
                .any(|note| note.contains("undefined symbol: x")),
            "{:?}",
            detect.notes
        );
    }

    #[test]
    fn engine_recipe_launch_args_forward_required_flags() {
        let hint = EngineRecipeHint {
            contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: ENGINE_NAME.to_owned(),
            required_flags: vec!["--enable-auto-tool-choice".to_owned()],
            notes: vec!["test recipe".to_owned()],
            ..EngineRecipeHint::default()
        };

        assert_eq!(
            engine_recipe_launch_args(Some(&hint)),
            vec!["--enable-auto-tool-choice".to_owned()]
        );
    }

    #[test]
    fn an_installed_vllm_with_an_extension_problem_is_not_available() {
        let ready = rocm_gpu_availability(true, false, None);
        assert!(ready.available);
        assert_eq!(ready.reason, None);

        let broken = rocm_gpu_availability(true, false, Some("extensions do not import".into()));
        assert!(!broken.available);
        assert_eq!(broken.reason.as_deref(), Some("extensions do not import"));

        let missing = rocm_gpu_availability(false, false, None);
        assert!(!missing.available);
        assert!(missing.reason.is_some());

        let windows = rocm_gpu_availability(true, true, Some("ignored".into()));
        assert!(!windows.available);
        assert_eq!(
            windows.reason.as_deref(),
            Some(windows_unsupported_message())
        );
    }

    /// What `rocm-engine-vllm capabilities` prints. The engine never serves on a
    /// CPU, so there is no CPU fallback to report; ROCm GPU serving is reported
    /// everywhere but native Windows.
    #[test]
    fn the_engine_reports_rocm_gpu_serving_and_never_a_cpu_path() {
        let capabilities = capabilities();
        assert!(!capabilities.cpu, "vLLM must not report CPU support");
        assert_eq!(capabilities.rocm_gpu, !cfg!(windows));
        assert!(capabilities.openai_compatible);
    }

    #[test]
    fn stdio_protocol_routes_all_methods_without_side_effects() {
        let service_id = format!(
            "missing-protocol-{}-{}",
            std::process::id(),
            crate::state::current_unix_millis()
        );
        let success_cases = [
            (EngineMethod::Detect, json!({})),
            (EngineMethod::Capabilities, json!({})),
            (
                EngineMethod::ResolveModel,
                json!({
                    "model_ref": "Qwen/Qwen3.5-4B",
                    "device_policy": "gpu_required"
                }),
            ),
            (
                EngineMethod::Healthcheck,
                json!({
                    "service_id": service_id.as_str()
                }),
            ),
            (
                EngineMethod::Logs,
                json!({
                    "service_id": service_id.as_str(),
                    "tail_lines": 4
                }),
            ),
            (
                EngineMethod::Stop,
                json!({
                    "service_id": service_id.as_str(),
                    "force": false
                }),
            ),
        ];

        for (method, payload) in success_cases {
            let response = handle_envelope(EngineRequestEnvelope::new(method, payload));
            assert!(
                response.ok,
                "expected protocol method to return a typed success envelope: {:?}",
                response.error
            );
            assert_eq!(
                response.protocol_version.as_deref(),
                Some(rocm_engine_protocol::ENGINE_PROTOCOL_VERSION)
            );
        }

        let endpoint = handle_envelope(EngineRequestEnvelope::new(
            EngineMethod::Endpoint,
            json!({
                "service_id": service_id.as_str()
            }),
        ));
        assert!(!endpoint.ok);
        assert_eq!(
            endpoint.protocol_version.as_deref(),
            Some(rocm_engine_protocol::ENGINE_PROTOCOL_VERSION)
        );
        assert_eq!(
            endpoint.error.as_ref().map(|error| error.code.as_str()),
            Some("request_failed")
        );

        for method in [EngineMethod::Install, EngineMethod::Launch] {
            let response = handle_envelope(EngineRequestEnvelope::new(method, json!({})));
            assert!(!response.ok);
            assert_eq!(
                response.protocol_version.as_deref(),
                Some(rocm_engine_protocol::ENGINE_PROTOCOL_VERSION)
            );
            assert_eq!(
                response.error.as_ref().map(|error| error.code.as_str()),
                Some(rocm_engine_protocol::INVALID_PAYLOAD_CODE)
            );
        }
    }

    /// The engine protocol contract, the same check every engine runs: see
    /// [`rocm_engine_protocol::engine_contract`].
    #[test]
    fn stdio_answers_hold_the_engine_protocol_contract() {
        rocm_engine_protocol::engine_contract::assert_engine_holds_protocol_contract(
            "vllm",
            answer_stdio,
            handle_envelope,
        );
    }
}
