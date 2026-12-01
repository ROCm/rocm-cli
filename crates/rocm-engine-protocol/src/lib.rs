// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

#[cfg(all(unix, any(test, feature = "test-support")))]
pub mod fake_engine;

mod protocol_version;
#[cfg(any(test, feature = "test-support"))]
pub use protocol_version::engine_contract;
pub use protocol_version::{
    INCOMPATIBLE_PROTOCOL_CODE, INVALID_PAYLOAD_CODE, INVALID_REQUEST_CODE,
    PRE_VERSIONING_PROTOCOL, ProtocolMismatch, RESPONSE_SERIALIZATION_FAILED_CODE,
    UNKNOWN_METHOD_CODE, answer_engine_request, engine_protocol_compatible,
    incompatible_request_response,
};
mod stdio_client;
pub use stdio_client::{
    ENGINE_PROGRESS_STDERR_ENV, EngineStdioOptions, decode_engine_response,
    engine_request_envelope, run_engine_stdio,
};

use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub mod endpoint_auth;

/// The version of the engine stdio protocol this build speaks.
///
/// It is carried in every request and answer as `protocol_version`. See the
/// `protocol_version` module for what a missing field means, the compatibility
/// rule and when to raise it.
pub const ENGINE_PROTOCOL_VERSION: &str = "0.1.0";
pub const ENGINE_RECIPE_CONTRACT_VERSION: &str = "0.1.0";
pub const ENGINE_PLUGIN_BINARY_PREFIX: &str = "rocm-engine-";
pub const DEFAULT_LOG_TAIL_LINES: usize = 80;

/// Environment variable holding a *path* to an owner-only file whose contents are the
/// endpoint API key.
///
/// `rocm serve` sets this explicitly on the internal `__engine-serve-http` child
/// (never argv), and each engine adapter reads it to decide whether to enforce
/// authentication. A path — not the secret value — is what the detached-spawn
/// primitives accept as an env override, and a key file keeps the secret off both
/// the argv and the environment block.
///
/// The adapter reads *only* this explicitly-set carrier, never a value-bearing
/// variable: the engine child inherits the launching shell's environment, so
/// reading a variable like `ROCM_SERVE_API_KEY` would let a stray value in the
/// user's shell silently authenticate an endpoint we intended to leave open
/// (e.g. a loopback bind).
pub const ENDPOINT_API_KEY_FILE_ENV: &str = "ROCM_SERVE_API_KEY_FILE";

/// Resolve the endpoint API key an engine adapter must enforce, if any.
///
/// Reads the key file named by [`ENDPOINT_API_KEY_FILE_ENV`]. Returns `None` when
/// the variable is unset or the file is empty/missing — i.e. an unauthenticated
/// (loopback) endpoint. The value is trimmed of surrounding whitespace/newlines.
pub fn resolve_endpoint_api_key() -> Option<String> {
    let path = std::env::var(ENDPOINT_API_KEY_FILE_ENV).ok()?;
    endpoint_api_key_from_file(std::path::Path::new(&path))
}

/// Resolve the *path* to the endpoint API key file, for engines that authenticate
/// from a file rather than an env var (e.g. llama-server's `--api-key-file`).
///
/// Returns the path named by [`ENDPOINT_API_KEY_FILE_ENV`] when it exists and holds
/// a non-empty key — the same condition under which [`resolve_endpoint_api_key`]
/// returns `Some`. Handing the child the CLI-managed key file directly (rather than
/// copying the secret into a second file) keeps the key's lifecycle owned by
/// `rocm serve`, which creates the file before spawn and deletes it on stop, so no
/// stale plaintext copy is ever left behind.
pub fn resolve_endpoint_api_key_file() -> Option<PathBuf> {
    endpoint_api_key_file_if_valid(&PathBuf::from(
        std::env::var(ENDPOINT_API_KEY_FILE_ENV).ok()?,
    ))
}

/// Return `path` when it holds a non-empty endpoint key, otherwise `None`.
///
/// Uses [`endpoint_api_key_from_file`] for the key check. Split out from
/// [`resolve_endpoint_api_key_file`] so the key-presence gate is testable without
/// mutating the process environment.
pub fn endpoint_api_key_file_if_valid(path: &std::path::Path) -> Option<PathBuf> {
    endpoint_api_key_from_file(path).map(|_| path.to_path_buf())
}

/// Read and trim an endpoint API key from `path`.
///
/// Returns `None` for a missing file or empty/whitespace-only contents. Split out
/// from [`resolve_endpoint_api_key`] so it is testable without mutating the
/// process environment.
pub fn endpoint_api_key_from_file(path: &std::path::Path) -> Option<String> {
    let contents = std::fs::read_to_string(path).ok()?;
    let trimmed = contents.trim();
    // The key is interpolated verbatim into raw `Authorization: Bearer` header
    // lines, so a key file holding an embedded control character (e.g. CR/LF) is
    // treated as no valid key rather than passed through — defense in depth behind
    // the CLI's input validation, which already rejects such keys before writing.
    if trimmed.is_empty() || rocm_core::endpoint_api_key_has_forbidden_chars(trimmed) {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Deterministic path of the owner-only endpoint key file for `service_id`.
///
/// Shared so both binaries that need to locate a service's key file — `rocm`
/// (which owns writing and clearing it) and `rocmd` (which only re-threads
/// [`ENDPOINT_API_KEY_FILE_ENV`] onto engine children it spawns for daemon
/// recovery and healthchecks) — derive the same path without either depending
/// on the other's private modules.
///
/// Callers must pass a validated id (see [`rocm_core::ServiceId`]); as
/// defense-in-depth this asserts the built path is a direct child of the
/// services directory, so a stray separator or `..` in `service_id` fails
/// closed here rather than silently escaping the directory.
#[must_use]
pub fn endpoint_key_file_path(paths: &rocm_core::AppPaths, service_id: &str) -> PathBuf {
    let services_dir = paths.services_dir();
    let path = services_dir.join(format!("{service_id}.endpoint-key"));
    assert_eq!(
        path.parent(),
        Some(services_dir.as_path()),
        "endpoint key path must be a direct child of the services directory; \
         got service id {service_id:?}"
    );
    path
}

/// The key file path if it exists, for handing to an engine child via
/// [`ENDPOINT_API_KEY_FILE_ENV`]. `None` for loopback services with no stored
/// key.
///
/// This is only an existence check, not a validity check — callers that need
/// to know whether the file holds a *usable* key (as opposed to deciding
/// whether to set the env var at all) should read it with
/// [`endpoint_api_key_from_file`] instead.
#[must_use]
pub fn endpoint_key_file_if_present(
    paths: &rocm_core::AppPaths,
    service_id: &str,
) -> Option<PathBuf> {
    let path = endpoint_key_file_path(paths, service_id);
    path.exists().then_some(path)
}

/// Remove `service_id`'s endpoint key file and any leftover staged copy of it.
///
/// A store killed between staging and publishing leaves a staged copy beside
/// the key (see `rocm_core::atomic_write::staged_siblings`), and this removes
/// the copies it finds along with the key. Best-effort and idempotent: a
/// missing file is not an error, a file it cannot remove is left where it is,
/// and if the folder cannot be listed the staged copies are left, all without
/// being reported, because no caller can act on a failed cleanup.
///
/// It removes the key and the staged copies present when the folder is
/// listed. It does not exclude a store for the same service running at the
/// same time, which may still publish a key or may fail.
pub fn remove_endpoint_key_files(paths: &rocm_core::AppPaths, service_id: &str) {
    let key = endpoint_key_file_path(paths, service_id);
    for path in std::iter::once(key.clone()).chain(rocm_core::atomic_write::staged_siblings(&key)) {
        let _ = fs::remove_file(&path);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnginePluginDescriptor {
    pub id: String,
    pub executable_path: PathBuf,
}

pub fn platform_engine_plugin_binary_name(engine_id: &str) -> String {
    let binary_name = format!("{ENGINE_PLUGIN_BINARY_PREFIX}{engine_id}");
    rocm_core::platform_binary_name(&binary_name)
}

pub fn engine_id_from_plugin_binary_name(name: &str) -> Option<String> {
    if name.contains('/') || name.contains('\\') {
        return None;
    }
    let name = strip_optional_exe_suffix(name);
    let engine_id = name.strip_prefix(ENGINE_PLUGIN_BINARY_PREFIX)?;
    is_valid_engine_id(engine_id).then(|| engine_id.to_owned())
}

pub fn discover_engine_plugins<I, P>(plugin_dirs: I) -> std::io::Result<Vec<EnginePluginDescriptor>>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    let mut plugins = Vec::new();
    for plugin_dir in plugin_dirs {
        let plugin_dir = plugin_dir.as_ref();
        if !plugin_dir.is_dir() {
            continue;
        }

        for entry in fs::read_dir(plugin_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
                continue;
            };
            let Some(id) = engine_id_from_plugin_binary_name(name) else {
                continue;
            };
            if plugins
                .iter()
                .any(|plugin: &EnginePluginDescriptor| plugin.id == id)
            {
                continue;
            }
            plugins.push(EnginePluginDescriptor {
                id,
                executable_path: path,
            });
        }
    }
    plugins.sort_by(|left, right| {
        left.id
            .cmp(&right.id)
            .then_with(|| left.executable_path.cmp(&right.executable_path))
    });
    Ok(plugins)
}

fn strip_optional_exe_suffix(name: &str) -> &str {
    if name
        .get(name.len().saturating_sub(4)..)
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".exe"))
    {
        &name[..name.len() - 4]
    } else {
        name
    }
}

fn is_valid_engine_id(engine_id: &str) -> bool {
    !engine_id.is_empty()
        && engine_id != "."
        && engine_id != ".."
        && engine_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EngineMethod {
    Detect,
    Install,
    Capabilities,
    ResolveModel,
    Launch,
    Healthcheck,
    Endpoint,
    Stop,
    Logs,
}

impl EngineMethod {
    /// Every method, in declaration order. `every_method_is_in_all` holds this
    /// list to the enum's derived decoder, so a new method that is not added
    /// here fails a test rather than slipping past every loop over it.
    pub const ALL: [Self; 9] = [
        Self::Detect,
        Self::Install,
        Self::Capabilities,
        Self::ResolveModel,
        Self::Launch,
        Self::Healthcheck,
        Self::Endpoint,
        Self::Stop,
        Self::Logs,
    ];

    /// The method's name on the wire (`install`, `resolve_model`, ...).
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Install => "install",
            Self::Capabilities => "capabilities",
            Self::ResolveModel => "resolve_model",
            Self::Launch => "launch",
            Self::Healthcheck => "healthcheck",
            Self::Endpoint => "endpoint",
            Self::Stop => "stop",
            Self::Logs => "logs",
        }
    }

    /// Whether the client checks the engine's protocol version before sending
    /// this request: the methods that install or start something (a runtime, a
    /// server), which must never reach an engine that would misread them. The
    /// others are answered in the engine's protocol and that answer's version is
    /// checked instead.
    ///
    /// `stop` changes state too, and is left out on purpose: it starts no extra
    /// child for a check first, so a stop is never held behind one. An engine
    /// that checks the version refuses a `stop` made for a protocol it cannot
    /// serve, before reading its payload. An engine from before the field ignores
    /// the version and acts on the `stop`; its answer names no version and reads
    /// as `0.1.0`, so the client accepts it while this release's protocol is
    /// `0.1.x` and refuses it once the protocol is past that. When the engine's
    /// answer is an error or is refused, the stop paths in `rocm` and `rocmd`
    /// still signal the server's recorded processes themselves; only for an
    /// engine whose stop alone can confirm it (`aim`) does that leave the stop
    /// unconfirmed.
    #[must_use]
    pub const fn requires_protocol_handshake(&self) -> bool {
        matches!(self, Self::Install | Self::Launch)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DevicePolicy {
    GpuRequired,
    GpuPreferred,
    CpuOnly,
}

/// Which GPU device a server should run on. `Auto` lets the CLI pick the first
/// free GPU; `Index` pins one explicit GPU ordinal. Running a single model
/// across multiple GPUs is not supported.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GpuSelection {
    Auto,
    Index(u32),
}

impl GpuSelection {
    /// Parse a CLI value (`auto` or a single GPU index like `1`) into a
    /// selection. Returns an error for non-numeric input or for a comma list,
    /// since serving a model across multiple GPUs is not supported.
    pub fn parse_cli_value(value: &str) -> Result<Self, String> {
        let trimmed = value.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if trimmed.contains(',') {
            return Err(format!(
                "invalid --gpu value `{value}`: serving across multiple GPUs is not supported; pass a single GPU index or `auto`"
            ));
        }
        let index: u32 = trimmed.parse().map_err(|_| {
            format!("invalid --gpu value `{value}`: `{trimmed}` is not a GPU index")
        })?;
        Ok(Self::Index(index))
    }
}

/// The two arguments `flag value` when `value` is set, none when it is not, for
/// building the command line of an engine or supervisor child. Shared so `rocm`
/// and `rocmd` spell optional flags the same way.
#[must_use]
pub fn optional_arg(flag: &str, value: Option<&str>) -> Vec<String> {
    match value {
        Some(value) => vec![flag.to_owned(), value.to_owned()],
        None => Vec::new(),
    }
}

/// Render an explicit GPU ordinal as a comma-separated `HIP_VISIBLE_DEVICES`
/// value. Returns `None` when the slice is empty (no pinning requested).
#[must_use]
pub fn gpu_indices_to_csv(indices: &[u32]) -> Option<String> {
    if indices.is_empty() {
        return None;
    }
    Some(
        indices
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    )
}

/// Pin the resolved GPU ordinals onto a child process by exporting
/// `HIP_VISIBLE_DEVICES`.
///
/// This is the single contract point engines use to make `--gpu`/`auto`
/// selection visible to the spawned server; an empty slice is a no-op (the
/// engine keeps its default device visibility, never a CPU fallback).
pub fn apply_gpu_visibility(command: &mut std::process::Command, gpu_indices: &[u32]) {
    if let Some(csv) = gpu_indices_to_csv(gpu_indices) {
        command.env("HIP_VISIBLE_DEVICES", csv);
    }
}

/// The explicit GPU ordinal carried by an optional `GpuSelection`, as a list.
///
/// Used by engine launch paths. `Auto` and `None` yield an empty list (engine
/// default visibility), so engines only pin when the CLI resolved a concrete
/// index.
#[must_use]
pub fn launch_gpu_indices(selection: Option<&GpuSelection>) -> Vec<u32> {
    match selection {
        Some(GpuSelection::Index(index)) => vec![*index],
        _ => Vec::new(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineRequestEnvelope {
    /// The protocol the request was written in; absent means
    /// [`PRE_VERSIONING_PROTOCOL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<String>,
    pub method: EngineMethod,
    #[serde(default)]
    pub payload: Value,
}

impl EngineRequestEnvelope {
    /// A request for `method` with `payload`, written in this build's
    /// [`ENGINE_PROTOCOL_VERSION`].
    #[must_use]
    pub fn new(method: EngineMethod, payload: Value) -> Self {
        Self {
            protocol_version: Some(ENGINE_PROTOCOL_VERSION.to_owned()),
            method,
            payload,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineErrorDetail {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineResponseEnvelope {
    /// The protocol the answer was written in; absent means
    /// [`PRE_VERSIONING_PROTOCOL`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<String>,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<EngineErrorDetail>,
}

impl EngineResponseEnvelope {
    /// A successful envelope carrying `data`.
    ///
    /// Every response type here serializes infallibly in practice; should one
    /// ever fail (a map with non-string keys, a custom `Serialize` error), the
    /// engine answers with a [`RESPONSE_SERIALIZATION_FAILED_CODE`] failure envelope
    /// instead of panicking mid-request.
    pub fn success<T>(data: T) -> Self
    where
        T: Serialize,
    {
        match serde_json::to_value(data) {
            Ok(value) => Self {
                protocol_version: Some(ENGINE_PROTOCOL_VERSION.to_owned()),
                ok: true,
                data: Some(value),
                error: None,
            },
            Err(error) => Self::failure(
                RESPONSE_SERIALIZATION_FAILED_CODE,
                format!("failed to serialize the engine response: {error}"),
            ),
        }
    }

    pub fn failure(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            protocol_version: Some(ENGINE_PROTOCOL_VERSION.to_owned()),
            ok: false,
            data: None,
            error: Some(EngineErrorDetail {
                code: code.into(),
                message: message.into(),
            }),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectRequest {
    pub runtime_id: Option<String>,
    pub device_filter: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallRequest {
    pub runtime_id: String,
    pub python_version: Option<String>,
    #[serde(default)]
    pub reinstall: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_root: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveModelRequest {
    pub model_ref: String,
    pub runtime_id: Option<String>,
    pub device_policy: Option<DevicePolicy>,
    pub recipe_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_recipe: Option<EngineRecipeHint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchRequest {
    pub service_id: String,
    pub env_id: Option<String>,
    pub runtime_id: Option<String>,
    pub model_ref: String,
    pub host: String,
    pub port: u16,
    pub device_policy: Option<DevicePolicy>,
    pub endpoint_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_recipe: Option<EngineRecipeHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_selection: Option<GpuSelection>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthcheckRequest {
    pub service_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointRequest {
    pub service_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StopRequest {
    pub service_id: String,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogsRequest {
    pub service_id: String,
    pub tail_lines: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineDeviceAvailability {
    pub kind: String,
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCapabilities {
    pub cpu: bool,
    pub rocm_gpu: bool,
    pub openai_compatible: bool,
    pub tool_calling: bool,
    pub quantized_models: String,
    pub reasoning_parser: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectResponse {
    pub installed: bool,
    pub env_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_executable: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub managed_env: Option<bool>,
    pub python_version: Option<String>,
    pub torch_version: Option<String>,
    pub transformers_version: Option<String>,
    pub available_devices: Vec<EngineDeviceAvailability>,
    pub capabilities: EngineCapabilities,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallResponse {
    pub env_id: String,
    pub env_path: String,
    pub python_executable: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_executable: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub managed_env: Option<bool>,
    pub installed_packages: Vec<String>,
    pub capabilities: EngineCapabilities,
    pub lock_hash: String,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveModelResponse {
    pub canonical_model_id: String,
    /// The model name the running server advertises in `/v1/models` and accepts
    /// in requests, when it differs from `canonical_model_id` (a container
    /// engine's `canonical_model_id` is the image to pull, not the served name).
    /// `None` means they are the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_model_id: Option<String>,
    pub task: String,
    pub source: String,
    pub revision: String,
    pub loader: String,
    pub trust_remote_code: bool,
    pub chat_template_mode: String,
    pub dtype: String,
    pub device_policy: DevicePolicy,
    pub estimated_memory: String,
    pub launch_defaults: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_recipe: Option<EngineRecipeHint>,
    pub warnings: Vec<String>,
}

impl ResolveModelResponse {
    /// The model name the running server answers to: `served_model_id` when the
    /// engine reported one, else `canonical_model_id`.
    #[must_use]
    pub fn served_model_name(&self) -> &str {
        self.served_model_id
            .as_deref()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or(&self.canonical_model_id)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineRecipeHint {
    pub contract_version: String,
    pub engine: String,
    #[serde(default)]
    pub required_flags: Vec<String>,
    #[serde(default)]
    pub parser_settings: BTreeMap<String, String>,
    /// Engine-specific environment variables to pass through verbatim to the
    /// engine's own process/container (e.g. AIM's `AIM_PROFILE_ID` override).
    /// Generic by design — only `engines/aim` currently reads this.
    /// Omitted when empty so a recipe hint serialises as it did before the
    /// field existed (duplicate-serve reuse compares the JSON as a string).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_endpoint: Option<EngineRecipeEndpointHint>,
    #[serde(default)]
    pub unsupported_combinations: Vec<EngineRecipeUnsupportedCombinationHint>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineRecipeEndpointHint {
    pub endpoint_mode: String,
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineRecipeUnsupportedCombinationHint {
    pub combination: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchResponse {
    pub service_id: String,
    pub pid: u32,
    pub endpoint_url: String,
    pub log_path: String,
    pub state_path: String,
}

/// The [`HealthcheckResponse::device`] string, in the one shape every engine
/// reports and the `device:` row of `rocm serve` / `rocm services list` prints
/// verbatim.
///
/// ROCMAI-550 asks those two surfaces for "the llama.cpp backend actually
/// chosen (`vulkan`/`rocm`) **and the device name**", so both halves are named
/// arguments here rather than text each engine formats for itself:
///
/// | backend | ordinal | name | rendered |
/// | --- | --- | --- | --- |
/// | `vulkan` | `Some(0)` | `Some("AMD Radeon Graphics")` | `vulkan gpu 0 (AMD Radeon Graphics)` |
/// | `vulkan` | `Some(0)` | `None` | `vulkan gpu 0` |
/// | `vulkan` | `None` | `Some("AMD Radeon Graphics")` | `vulkan (AMD Radeon Graphics)` |
/// | `vulkan` | `None` | `None` | `vulkan` |
///
/// The last row deliberately drops the `gpu` noun rather than printing a
/// dangling `vulkan gpu`. That bare form is not hypothetical: it is what the
/// ticket's own host produces. `gpu_indices` comes from
/// `engines/lemonade`'s `resolve_serve_gpu_indices`, whose probe
/// (`rocm_core::usable_amd_gpu_indices`) returns `None` off Linux, so a default
/// `rocm serve` on Windows pins no ordinal and records an empty list — and
/// Windows on a gfx90c Vega iGPU is exactly the machine ROCMAI-550 was filed
/// from. `device: vulkan gpu` would answer "which GPU?" with the word "gpu".
///
/// The name is whatever the engine recorded for the host at launch; it is not
/// per-ordinal. On a multi-GPU host the ordinal is the precise half and the
/// name is context, which is why the ordinal is never dropped in favour of it.
#[must_use]
pub fn format_reported_device(
    backend: &str,
    gpu_index: Option<u32>,
    gpu_name: Option<&str>,
) -> String {
    use std::fmt::Write as _;

    let mut device = backend.to_owned();
    if let Some(index) = gpu_index {
        let _ = write!(device, " gpu {index}");
    }
    if let Some(name) = gpu_name.map(str::trim).filter(|name| !name.is_empty()) {
        let _ = write!(device, " ({name})");
    }
    device
}

/// The first pinned GPU ordinal recorded in a service state file, if any.
///
/// The ordinal half of what [`format_reported_device`] renders, read from the
/// state file every engine writes at launch. It lives beside that function for
/// the same reason that one does: `rocm serve`'s `device:` row and
/// `rocm services list` print whichever engine answered verbatim, so the two
/// engines that pin ordinals (`engines/lemonade`, `engines/vllm`) have to agree
/// on *which* ordinal they report, not only on how it is spelled. They had
/// byte-identical private copies of this, which is one keystroke away from
/// disagreeing silently — the same duplication `format_reported_device` was
/// centralized to end.
///
/// `None` covers every shape that is not a usable ordinal: no `gpu_indices`
/// key, a non-array value, an empty list (a launch that pinned nothing, which
/// is the default on Windows — see `format_reported_device`), a non-integer
/// entry, and a value too large for `u32`. Those are "no ordinal to report",
/// not errors: state files are written by engine processes of possibly
/// different versions, and a row that says less is better than one that
/// invents an ordinal or refuses to render.
#[must_use]
pub fn first_gpu_index_from_state(state: &Value) -> Option<u32> {
    state
        .get("gpu_indices")
        .and_then(Value::as_array)
        .and_then(|indices| indices.first())
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthcheckResponse {
    /// Engine-reported service state. `ready` is reserved for a service that has
    /// served inference; an engine whose model is listed but not yet able to
    /// answer should report `loading`. Do not report `failed`, `unreachable`, or
    /// `exited` for a model that is merely still coming up — the supervisor
    /// treats those as recoverable and will restart the service mid-load.
    pub status: String,
    /// Whether the model can actually serve requests **now**. This must reflect a
    /// completed inference request, not the model appearing in `/v1/models`: an
    /// engine typically lists a model within seconds of accepting its name, while
    /// the weights can take minutes to become usable, and callers wait on this
    /// field before sending traffic.
    pub model_loaded: bool,
    pub device: String,
    pub uptime_sec: u64,
    pub queue_depth: u32,
    pub last_error: Option<String>,
    pub tokens_per_sec: Option<f32>,
}

impl HealthcheckResponse {
    /// Report a service by how far its endpoint got, applying the [`status`] and
    /// [`model_loaded`] contract above.
    ///
    /// `listed` means the endpoint advertises the model; `ready` means an inference
    /// request has actually come back. The gap between the two is the point: a model
    /// that lists but cannot yet serve is still coming up, so it reports `loading`
    /// and never the engine's own status — reporting `failed`/`exited` there would
    /// have the supervisor restart the service mid-load, which is exactly the
    /// slow-loading case this signal exists for. `state_status` is therefore
    /// consulted only when the endpoint is not listing at all, which is where a
    /// genuine crash surfaces.
    ///
    /// Both engines share this mapping; only what counts as *listed*, and how the
    /// device is named, differ.
    ///
    /// [`status`]: Self::status
    /// [`model_loaded`]: Self::model_loaded
    pub fn for_readiness(listed: bool, ready: bool, state_status: &str, device: &str) -> Self {
        let status = if ready {
            "ready"
        } else if listed {
            "loading"
        } else {
            state_status
        };
        Self {
            status: status.to_owned(),
            model_loaded: ready,
            device: device.to_owned(),
            uptime_sec: 0,
            queue_depth: 0,
            last_error: None,
            tokens_per_sec: None,
        }
    }
}

/// The OpenAI-compatible routes every chat server answers.
///
/// Each engine reports them, after its own health route, in
/// [`EndpointResponse::supported_routes`] (built by
/// [`engine_supported_routes`]), and the API docs describe the same list.
pub const OPENAI_CHAT_ROUTES: [&str; 3] = ["/v1/models", "/v1/chat/completions", "/v1/completions"];

/// Each engine's health route, keyed by engine id.
///
/// It is the one route an engine's chat server answers besides
/// [`OPENAI_CHAT_ROUTES`]. The engines' own `supported_routes` and the API
/// docs both read it here, so neither can describe an engine's server as
/// another engine's. A new engine adds a row.
pub const ENGINE_HEALTH_ROUTES: [(&str, &str); 3] = [
    ("lemonade", "/v1/health"),
    ("vllm", "/health"),
    ("aim", "/health"),
];

/// The health route of `engine`'s server, or `None` for an engine this table
/// does not know.
#[must_use]
pub fn engine_health_route(engine: &str) -> Option<&'static str> {
    ENGINE_HEALTH_ROUTES
        .iter()
        .find(|(id, _)| *id == engine)
        .map(|(_, route)| *route)
}

/// `supported_routes` for `engine`'s chat server: its health route, when
/// [`ENGINE_HEALTH_ROUTES`] knows it, then [`OPENAI_CHAT_ROUTES`].
#[must_use]
pub fn engine_supported_routes(engine: &str) -> Vec<String> {
    engine_health_route(engine)
        .into_iter()
        .chain(OPENAI_CHAT_ROUTES)
        .map(str::to_owned)
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointResponse {
    pub endpoint_url: String,
    pub api_style: String,
    pub supported_routes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StopResponse {
    pub stopped: bool,
    pub graceful: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogsResponse {
    pub log_path: String,
    pub recent_lines: Vec<String>,
}

#[cfg(test)]
mod tests {
    /// The `device:` row has to carry a device, not the word "gpu".
    ///
    /// The ordinal-less case is the one ROCMAI-550 was filed about: on Windows
    /// `rocm_core::usable_amd_gpu_indices` cannot probe, so a default
    /// `rocm serve` records an empty `gpu_indices` and the old formatting
    /// rendered a bare `vulkan gpu`. The name is what makes that row answer the
    /// question; with neither, the noun goes too rather than dangling.
    #[test]
    fn reported_device_never_renders_a_dangling_gpu_noun() {
        assert_eq!(
            super::format_reported_device("vulkan", Some(0), Some("AMD Radeon Graphics")),
            "vulkan gpu 0 (AMD Radeon Graphics)"
        );
        assert_eq!(
            super::format_reported_device("vulkan", None, Some("AMD Radeon Graphics")),
            "vulkan (AMD Radeon Graphics)"
        );
        assert_eq!(
            super::format_reported_device("rocm", Some(1), None),
            "rocm gpu 1"
        );
        // The regression this exists to stop: nothing known beyond the backend
        // must not be padded out with a noun that names no device.
        assert_eq!(
            super::format_reported_device("vulkan", None, None),
            "vulkan"
        );
    }

    /// A name the host probe could not fill in arrives as `Some("")` or
    /// `Some("  ")` just as easily as `None` (the Windows display-adapter probe
    /// and the Linux DRM read both build it from scraped text), and
    /// `vulkan ()` is worse than no parenthetical at all.
    #[test]
    fn reported_device_treats_a_blank_gpu_name_as_absent() {
        assert_eq!(
            super::format_reported_device("vulkan", Some(0), Some("")),
            "vulkan gpu 0"
        );
        assert_eq!(
            super::format_reported_device("vulkan", None, Some("   ")),
            "vulkan"
        );
        assert_eq!(
            super::format_reported_device("rocm", Some(2), Some("  MI300X  ")),
            "rocm gpu 2 (MI300X)"
        );
    }

    /// Every shape a state file can carry in `gpu_indices` resolves to "an
    /// ordinal" or "no ordinal", never to a panic or an invented value.
    ///
    /// This used to be two byte-identical private helpers in `engines/lemonade`
    /// and `engines/vllm`, neither of which tested the shapes below; only the
    /// happy path was reachable from either engine's own tests. Centralizing it
    /// is what makes the edge cases testable in one place for both callers.
    #[test]
    fn the_first_pinned_ordinal_is_read_and_every_other_shape_is_absent() {
        use serde_json::json;

        assert_eq!(
            super::first_gpu_index_from_state(&json!({"gpu_indices": [1, 2]})),
            Some(1),
            "the first pinned ordinal is the one reported"
        );
        // A launch that pinned nothing — the default on Windows, which is the
        // host ROCMAI-550 was filed from.
        assert_eq!(
            super::first_gpu_index_from_state(&json!({"gpu_indices": []})),
            None
        );
        assert_eq!(super::first_gpu_index_from_state(&json!({})), None);
        // A state file written by some other version of an engine must degrade
        // to "no ordinal", not to a wrong one.
        assert_eq!(
            super::first_gpu_index_from_state(&json!({"gpu_indices": "0"})),
            None
        );
        assert_eq!(
            super::first_gpu_index_from_state(&json!({"gpu_indices": [-1]})),
            None
        );
        assert_eq!(
            super::first_gpu_index_from_state(&json!({"gpu_indices": [u64::from(u32::MAX) + 1]})),
            None
        );
    }

    /// A payload whose `Serialize` impl always fails.
    struct Unserializable;

    impl Serialize for Unserializable {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("refused on purpose"))
        }
    }

    #[test]
    fn success_with_an_unserializable_payload_is_a_failure_envelope() {
        let envelope = EngineResponseEnvelope::success(Unserializable);
        assert!(!envelope.ok);
        assert!(envelope.data.is_none());
        let error = envelope.error.expect("a failure envelope carries an error");
        assert_eq!(error.code, RESPONSE_SERIALIZATION_FAILED_CODE);
        assert!(
            error.message.contains("refused on purpose"),
            "the serializer's own error is kept: {}",
            error.message
        );
    }

    #[test]
    fn success_with_a_serializable_payload_carries_it() {
        let envelope = EngineResponseEnvelope::success(serde_json::json!({"k": 1}));
        assert!(envelope.ok);
        assert!(envelope.error.is_none());
        assert_eq!(envelope.data, Some(serde_json::json!({"k": 1})));
    }

    fn resolve_response(served: Option<&str>) -> ResolveModelResponse {
        ResolveModelResponse {
            canonical_model_id: "image:tag".to_owned(),
            served_model_id: served.map(str::to_owned),
            task: "chat".to_owned(),
            source: "s".to_owned(),
            revision: "r".to_owned(),
            loader: "l".to_owned(),
            trust_remote_code: false,
            chat_template_mode: "auto".to_owned(),
            dtype: "auto".to_owned(),
            device_policy: DevicePolicy::GpuRequired,
            estimated_memory: "1 GiB".to_owned(),
            launch_defaults: Value::Null,
            engine_recipe: None,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn served_model_name_prefers_a_non_blank_served_id() {
        assert_eq!(resolve_response(Some("qwen")).served_model_name(), "qwen");
        assert_eq!(resolve_response(Some(" ")).served_model_name(), "image:tag");
        assert_eq!(resolve_response(None).served_model_name(), "image:tag");
    }

    #[test]
    fn each_engine_reports_its_own_health_route_before_the_chat_routes() {
        for (engine, health) in [
            ("lemonade", "/v1/health"),
            ("vllm", "/health"),
            ("aim", "/health"),
        ] {
            assert_eq!(engine_health_route(engine), Some(health), "{engine}");
            assert_eq!(
                engine_supported_routes(engine),
                [
                    health,
                    "/v1/models",
                    "/v1/chat/completions",
                    "/v1/completions"
                ],
                "{engine}"
            );
        }
        assert_eq!(engine_health_route("unknown"), None);
        assert_eq!(
            engine_supported_routes("unknown"),
            OPENAI_CHAT_ROUTES,
            "an engine the table does not know gets no guessed health route"
        );
    }

    use super::*;

    #[test]
    fn healthcheck_reports_ready_only_once_inference_has_answered() {
        let response = HealthcheckResponse::for_readiness(true, true, "running", "rocm_gpu");
        assert_eq!(response.status, "ready");
        assert!(
            response.model_loaded,
            "a service that answered inference must set model_loaded"
        );
    }

    #[test]
    fn healthcheck_reports_a_listed_but_unservable_model_as_loading() {
        // The restart-loop hazard: `rocmd` restarts a service left in a recoverable
        // state, so a model that lists while its weights load must not surface the
        // engine's own status here — it would be restarted mid-load.
        let response = HealthcheckResponse::for_readiness(true, false, "failed", "unknown");
        assert_eq!(
            response.status, "loading",
            "a listed-but-unservable model must read as still coming up"
        );
        assert!(
            !response.model_loaded,
            "listing a model is not being able to serve it"
        );
    }

    #[test]
    fn healthcheck_surfaces_the_engine_status_when_the_endpoint_is_not_listing() {
        // Not listing at all is where a genuine crash shows up, so the engine's own
        // status has to survive rather than be masked as `loading`.
        for state_status in ["failed", "exited", "starting", "unknown"] {
            let response =
                HealthcheckResponse::for_readiness(false, false, state_status, "unknown");
            assert_eq!(
                response.status, state_status,
                "a non-listing service must report its engine status verbatim"
            );
            assert!(!response.model_loaded);
        }
    }

    #[test]
    fn endpoint_api_key_from_file_reads_and_trims() {
        let dir = unique_temp_dir("endpoint-key");
        std::fs::create_dir_all(&dir).unwrap();
        let key_file = dir.join("endpoint-api-key");
        std::fs::write(&key_file, "  secret-key-value\n").unwrap();
        assert_eq!(
            endpoint_api_key_from_file(&key_file),
            Some("secret-key-value".to_owned())
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn endpoint_api_key_from_file_none_for_missing_or_empty() {
        let dir = unique_temp_dir("endpoint-key-empty");
        std::fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("does-not-exist");
        assert_eq!(endpoint_api_key_from_file(&missing), None);
        let empty = dir.join("empty");
        std::fs::write(&empty, "   \n").unwrap();
        assert_eq!(endpoint_api_key_from_file(&empty), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn endpoint_api_key_from_file_rejects_embedded_control_chars() {
        // A key file whose contents carry an embedded CR/LF would, if passed
        // through, inject extra lines into the raw `Authorization: Bearer` header.
        // Trimming only strips the ends, so the reader must reject it outright.
        let dir = unique_temp_dir("endpoint-key-crlf");
        std::fs::create_dir_all(&dir).unwrap();
        let key_file = dir.join("endpoint-key");
        std::fs::write(&key_file, "good-key\r\nX-Injected: value\n").unwrap();
        assert_eq!(endpoint_api_key_from_file(&key_file), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn endpoint_api_key_file_if_valid_returns_path_only_when_key_present() {
        let dir = unique_temp_dir("endpoint-key-file-if-valid");
        std::fs::create_dir_all(&dir).unwrap();
        // A file holding a key resolves to that same path — the packaged
        // llama-server fallback hands this to `--api-key-file` instead of writing a
        // copy, so cleanup stays owned by the caller's key file.
        let key_file = dir.join("endpoint-key");
        std::fs::write(&key_file, "secret-key-value\n").unwrap();
        assert_eq!(
            endpoint_api_key_file_if_valid(&key_file),
            Some(key_file.clone())
        );
        // A missing or empty file is an unauthenticated (loopback) endpoint: no
        // `--api-key-file` should be passed.
        assert_eq!(endpoint_api_key_file_if_valid(&dir.join("missing")), None);
        let empty = dir.join("empty");
        std::fs::write(&empty, "\n").unwrap();
        assert_eq!(endpoint_api_key_file_if_valid(&empty), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn test_app_paths(label: &str) -> rocm_core::AppPaths {
        let root = unique_temp_dir(label);
        std::fs::create_dir_all(root.join("data").join("services")).unwrap();
        rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        }
    }

    #[test]
    fn endpoint_key_file_path_is_deterministic_per_service_under_services_dir() {
        let paths = test_app_paths("key-file-path");
        let path = endpoint_key_file_path(&paths, "svc-1");
        assert_eq!(path, paths.services_dir().join("svc-1.endpoint-key"));
        // Same inputs, same path: callers on both sides of a spawn (writer and
        // the env-threading reader) must agree without coordination.
        assert_eq!(path, endpoint_key_file_path(&paths, "svc-1"));
        // Different service ids never collide.
        assert_ne!(path, endpoint_key_file_path(&paths, "svc-2"));
        std::fs::remove_dir_all(&paths.data_dir).ok();
    }

    /// A store killed between staging and publishing leaves a staged copy of
    /// the key; removing the service's key takes that copy too, and leaves
    /// another service's key and staged copy alone.
    #[test]
    fn remove_endpoint_key_files_takes_the_key_and_its_leftover_staged_copies() {
        let paths = test_app_paths("key-file-remove");
        let key = endpoint_key_file_path(&paths, "svc-a");
        std::fs::create_dir_all(key.parent().unwrap()).unwrap();
        std::fs::write(&key, "published").unwrap();
        let staged =
            rocm_core::atomic_write::stage_owner_only_file_unpublished(&key, b"staged").unwrap();
        let other_key = endpoint_key_file_path(&paths, "svc-ab");
        let other_staged =
            rocm_core::atomic_write::stage_owner_only_file_unpublished(&other_key, b"other")
                .unwrap();

        remove_endpoint_key_files(&paths, "svc-a");
        let left = (key.exists(), staged.exists(), other_staged.exists());
        // A second removal finds nothing and is a no-op.
        remove_endpoint_key_files(&paths, "svc-a");
        std::fs::remove_dir_all(&paths.data_dir).ok();

        assert_eq!(left, (false, false, true));
    }

    #[test]
    fn endpoint_key_file_if_present_reflects_existence_only() {
        let paths = test_app_paths("key-file-if-present");
        let service_id = "svc-present";
        // No file written yet: not present, regardless of what a future key
        // would contain.
        assert_eq!(endpoint_key_file_if_present(&paths, service_id), None);

        let path = endpoint_key_file_path(&paths, service_id);
        // Existence is all this helper checks — even an empty file (which
        // `endpoint_api_key_from_file` would treat as "no key") counts as
        // present, since callers use it to decide whether to set the env var
        // at all, not whether the key is valid.
        std::fs::write(&path, "").unwrap();
        assert_eq!(
            endpoint_key_file_if_present(&paths, service_id),
            Some(path.clone())
        );

        std::fs::remove_file(&path).unwrap();
        assert_eq!(endpoint_key_file_if_present(&paths, service_id), None);
        std::fs::remove_dir_all(&paths.data_dir).ok();
    }

    #[test]
    fn request_roundtrip_preserves_method() {
        let envelope = EngineRequestEnvelope::new(
            EngineMethod::Detect,
            serde_json::json!({ "runtime_id": "therock-release" }),
        );

        let serialized = serde_json::to_string(&envelope).unwrap();
        let parsed: EngineRequestEnvelope = serde_json::from_str(&serialized).unwrap();
        assert_eq!(parsed.method, EngineMethod::Detect);
        assert_eq!(
            parsed.protocol_version.as_deref(),
            Some(ENGINE_PROTOCOL_VERSION)
        );
    }

    /// Every message this build writes names the protocol it was written in,
    /// and a message from before the field existed still reads, with no version.
    #[test]
    fn envelopes_carry_this_builds_protocol_version_and_tolerate_its_absence() {
        let request = serde_json::to_value(EngineRequestEnvelope::new(
            EngineMethod::Stop,
            serde_json::json!({}),
        ))
        .unwrap();
        assert_eq!(request["protocol_version"], ENGINE_PROTOCOL_VERSION);
        let success = serde_json::to_value(EngineResponseEnvelope::success(1)).unwrap();
        assert_eq!(success["protocol_version"], ENGINE_PROTOCOL_VERSION);
        let failure = serde_json::to_value(EngineResponseEnvelope::failure("c", "m")).unwrap();
        assert_eq!(failure["protocol_version"], ENGINE_PROTOCOL_VERSION);

        let legacy_request: EngineRequestEnvelope =
            serde_json::from_str(r#"{"method":"stop","payload":{}}"#).unwrap();
        assert_eq!(legacy_request.protocol_version, None);
        let legacy_response: EngineResponseEnvelope =
            serde_json::from_str(r#"{"ok":true,"data":{}}"#).unwrap();
        assert_eq!(legacy_response.protocol_version, None);

        // And a message with no version is written without the field, as one
        // from before it was.
        let mut request = EngineRequestEnvelope::new(EngineMethod::Stop, serde_json::json!({}));
        request.protocol_version = None;
        let request = serde_json::to_value(request).unwrap();
        assert!(request.get("protocol_version").is_none(), "{request}");
        let mut response = EngineResponseEnvelope::success(1);
        response.protocol_version = None;
        let response = serde_json::to_value(response).unwrap();
        assert!(response.get("protocol_version").is_none(), "{response}");
    }

    /// `EngineMethod::ALL` lists every variant, checked against the enum's own
    /// derive: decoding a name that is not a method fails with the full list of
    /// method names serde knows, so a variant added to the enum and not to
    /// `ALL` fails here.
    #[test]
    fn every_method_is_in_all() {
        let error = serde_json::from_value::<EngineMethod>(serde_json::json!("not-a-method"))
            .unwrap_err()
            .to_string();
        let known: Vec<&str> = error
            .split_once("expected one of ")
            .unwrap_or_else(|| panic!("unexpected serde error: {error}"))
            .1
            .split(", ")
            .map(|name| name.trim_matches('`'))
            .collect();
        let listed: Vec<&str> = EngineMethod::ALL.iter().map(EngineMethod::name).collect();
        assert_eq!(listed, known);
    }

    /// Each method is put on one side of the protocol check by hand: the match
    /// is exhaustive, so a new method does not compile here until someone
    /// decides whether the client checks the engine's protocol before sending it.
    #[test]
    fn every_method_is_placed_on_one_side_of_the_protocol_check() {
        for method in EngineMethod::ALL {
            let checked_first = match method {
                EngineMethod::Install | EngineMethod::Launch => true,
                EngineMethod::Detect
                | EngineMethod::Capabilities
                | EngineMethod::ResolveModel
                | EngineMethod::Healthcheck
                | EngineMethod::Endpoint
                | EngineMethod::Stop
                | EngineMethod::Logs => false,
            };
            assert_eq!(
                method.requires_protocol_handshake(),
                checked_first,
                "{method:?}"
            );
        }
    }

    #[test]
    fn error_codes_have_their_wire_spellings() {
        assert_eq!(INCOMPATIBLE_PROTOCOL_CODE, "incompatible_protocol");
        assert_eq!(UNKNOWN_METHOD_CODE, "unknown_method");
        assert_eq!(INVALID_REQUEST_CODE, "invalid_request");
        assert_eq!(INVALID_PAYLOAD_CODE, "invalid_payload");
        assert_eq!(
            RESPONSE_SERIALIZATION_FAILED_CODE,
            "response_serialization_failed"
        );
    }

    /// A field this build does not know, as a newer protocol on the same minor
    /// may add, is ignored in both envelopes rather than refused.
    #[test]
    fn envelopes_ignore_a_field_they_do_not_know() {
        let request: EngineRequestEnvelope = serde_json::from_str(
            r#"{"protocol_version":"0.1.9","method":"stop","payload":{},"hint":"new"}"#,
        )
        .unwrap();
        assert_eq!(request.method, EngineMethod::Stop);
        let response: EngineResponseEnvelope = serde_json::from_str(
            r#"{"protocol_version":"0.1.9","ok":true,"data":{"stopped":true},"hint":"new"}"#,
        )
        .unwrap();
        assert!(response.ok);
        assert_eq!(response.data, Some(serde_json::json!({"stopped": true})));
    }

    #[test]
    fn method_names_match_the_wire_spelling() {
        for method in EngineMethod::ALL {
            assert_eq!(
                serde_json::to_value(&method).unwrap(),
                serde_json::json!(method.name())
            );
        }
    }

    #[test]
    fn gpu_selection_parses_auto_variants() {
        assert_eq!(
            GpuSelection::parse_cli_value("auto").unwrap(),
            GpuSelection::Auto
        );
        assert_eq!(
            GpuSelection::parse_cli_value("AUTO").unwrap(),
            GpuSelection::Auto
        );
        assert_eq!(
            GpuSelection::parse_cli_value("  ").unwrap(),
            GpuSelection::Auto
        );
    }

    #[test]
    fn gpu_selection_parses_single_index() {
        assert_eq!(
            GpuSelection::parse_cli_value("1").unwrap(),
            GpuSelection::Index(1)
        );
        assert_eq!(
            GpuSelection::parse_cli_value("  2 ").unwrap(),
            GpuSelection::Index(2)
        );
    }

    #[test]
    fn gpu_selection_rejects_invalid_values() {
        assert!(GpuSelection::parse_cli_value("gpu0").is_err());
        assert!(GpuSelection::parse_cli_value("-1").is_err());
        // Multiple GPUs are no longer supported.
        assert!(GpuSelection::parse_cli_value("0,1").is_err());
        assert!(GpuSelection::parse_cli_value("0,2,3").is_err());
    }

    #[test]
    fn optional_arg_is_the_flag_and_value_or_nothing() {
        assert_eq!(
            optional_arg("--runtime-id", Some("therock-release:gfx120X-all")),
            ["--runtime-id", "therock-release:gfx120X-all"]
        );
        assert!(optional_arg("--runtime-id", None).is_empty());
    }

    #[test]
    fn gpu_indices_helpers_handle_auto_and_pinned() {
        assert_eq!(gpu_indices_to_csv(&[]), None);
        assert_eq!(gpu_indices_to_csv(&[1]), Some("1".to_owned()));
        assert!(launch_gpu_indices(None).is_empty());
        assert!(launch_gpu_indices(Some(&GpuSelection::Auto)).is_empty());
        assert_eq!(launch_gpu_indices(Some(&GpuSelection::Index(2))), vec![2]);
    }

    #[test]
    fn apply_gpu_visibility_sets_hip_visible_devices_on_command() {
        let mut command = std::process::Command::new("true");
        apply_gpu_visibility(&mut command, &[2]);
        let hip = command
            .get_envs()
            .find(|(key, _)| *key == std::ffi::OsStr::new("HIP_VISIBLE_DEVICES"))
            .and_then(|(_, value)| value)
            .map(|value| value.to_string_lossy().into_owned());
        assert_eq!(hip.as_deref(), Some("2"));
    }

    #[test]
    fn apply_gpu_visibility_is_noop_without_pinned_indices() {
        let mut command = std::process::Command::new("true");
        apply_gpu_visibility(&mut command, &[]);
        assert!(
            command
                .get_envs()
                .all(|(key, _)| key != std::ffi::OsStr::new("HIP_VISIBLE_DEVICES"))
        );
    }

    #[test]
    fn engine_recipe_hint_roundtrips_through_resolve_request() {
        let request = ResolveModelRequest {
            model_ref: "Qwen/Test".to_owned(),
            runtime_id: None,
            device_policy: Some(DevicePolicy::GpuRequired),
            recipe_override: None,
            engine_recipe: Some(EngineRecipeHint {
                contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
                engine: "vllm".to_owned(),
                required_flags: vec!["--enable-auto-tool-choice".to_owned()],
                parser_settings: BTreeMap::from([(
                    "reasoning_parser".to_owned(),
                    "qwen3".to_owned(),
                )]),
                extra_env: BTreeMap::from([("AIM_PROFILE_ID".to_owned(), "foo".to_owned())]),
                preferred_endpoint: Some(EngineRecipeEndpointHint {
                    endpoint_mode: "openai".to_owned(),
                    settings: BTreeMap::from([("streaming".to_owned(), "true".to_owned())]),
                }),
                unsupported_combinations: vec![EngineRecipeUnsupportedCombinationHint {
                    combination: "native Windows GPU serving".to_owned(),
                    reason: "vLLM ROCm serving is Linux/WSL only".to_owned(),
                }],
                notes: vec!["signed recipe metadata".to_owned()],
            }),
        };

        let serialized = serde_json::to_string(&request).unwrap();
        let parsed: ResolveModelRequest = serde_json::from_str(&serialized).unwrap();

        let hint = parsed.engine_recipe.expect("hint should roundtrip");
        assert_eq!(hint.contract_version, ENGINE_RECIPE_CONTRACT_VERSION);
        assert_eq!(hint.engine, "vllm");
        assert_eq!(hint.required_flags, vec!["--enable-auto-tool-choice"]);
        assert_eq!(
            hint.parser_settings
                .get("reasoning_parser")
                .map(String::as_str),
            Some("qwen3")
        );
        assert_eq!(
            hint.preferred_endpoint
                .as_ref()
                .map(|endpoint| endpoint.endpoint_mode.as_str()),
            Some("openai")
        );
        assert_eq!(hint.unsupported_combinations.len(), 1);
        assert_eq!(hint.notes, vec!["signed recipe metadata"]);
        assert_eq!(
            hint.extra_env.get("AIM_PROFILE_ID").map(String::as_str),
            Some("foo")
        );
    }

    #[test]
    fn engine_recipe_hint_roundtrips_through_launch_request() {
        let request = LaunchRequest {
            service_id: "svc".to_owned(),
            env_id: None,
            runtime_id: Some("runtime".to_owned()),
            model_ref: "Qwen/Test".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: Some(DevicePolicy::GpuRequired),
            endpoint_mode: Some("openai".to_owned()),
            engine_recipe: Some(EngineRecipeHint {
                contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
                engine: "vllm".to_owned(),
                required_flags: vec!["--enable-auto-tool-choice".to_owned()],
                parser_settings: BTreeMap::new(),
                extra_env: BTreeMap::new(),
                preferred_endpoint: None,
                unsupported_combinations: Vec::new(),
                notes: Vec::new(),
            }),
            gpu_selection: None,
        };

        let serialized = serde_json::to_string(&request).unwrap();
        let parsed: LaunchRequest = serde_json::from_str(&serialized).unwrap();

        assert_eq!(
            parsed
                .engine_recipe
                .expect("hint should roundtrip")
                .required_flags,
            vec!["--enable-auto-tool-choice"]
        );
    }

    #[test]
    fn plugin_binary_names_normalize_to_engine_ids() {
        assert_eq!(
            engine_id_from_plugin_binary_name("rocm-engine-lemonade"),
            Some("lemonade".to_owned())
        );
        assert_eq!(
            engine_id_from_plugin_binary_name("rocm-engine-vllm.EXE"),
            Some("vllm".to_owned())
        );
        assert_eq!(engine_id_from_plugin_binary_name("rocm-engine-"), None);
        assert_eq!(engine_id_from_plugin_binary_name("rocm"), None);
        assert_eq!(
            engine_id_from_plugin_binary_name("rocm-engine-bad id"),
            None
        );
        assert_eq!(
            engine_id_from_plugin_binary_name("nested/rocm-engine-lemonade"),
            None
        );
    }

    #[test]
    fn discover_engine_plugins_returns_sorted_unique_plugin_binaries() {
        let root = unique_temp_dir("discover");
        let first_dir = root.join("first");
        let second_dir = root.join("second");
        fs::create_dir_all(&first_dir).unwrap();
        fs::create_dir_all(&second_dir).unwrap();

        // The `.exe` suffix is optional in `engine_id_from_plugin_binary_name`, so
        // the bare `rocm-engine-<id>` names are discovered on every platform.
        let first_lemonade = first_dir.join("rocm-engine-lemonade");
        let first_vllm = first_dir.join("rocm-engine-vllm");
        let second_lemonade = second_dir.join("rocm-engine-lemonade");
        fs::write(&first_lemonade, b"lemonade").unwrap();
        fs::write(&first_vllm, b"vllm").unwrap();
        fs::write(&second_lemonade, b"duplicate lemonade").unwrap();
        fs::write(first_dir.join("not-an-engine"), b"ignore").unwrap();
        // A directory matching the plugin naming must be ignored (only files count).
        fs::create_dir_all(second_dir.join("rocm-engine-ghost")).unwrap();

        let plugins =
            discover_engine_plugins([root.join("missing"), first_dir, second_dir]).unwrap();
        let ids = plugins
            .iter()
            .map(|plugin| plugin.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["lemonade", "vllm"]);
        assert_eq!(
            plugins
                .iter()
                .find(|plugin| plugin.id == "lemonade")
                .unwrap()
                .executable_path,
            first_lemonade
        );

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn logs_payload_roundtrip_preserves_tail_request_and_lines() {
        let request = LogsRequest {
            service_id: "svc_qwen35_primary".to_owned(),
            tail_lines: Some(DEFAULT_LOG_TAIL_LINES),
        };

        let serialized = serde_json::to_string(&request).unwrap();
        let parsed: LogsRequest = serde_json::from_str(&serialized).unwrap();
        assert_eq!(parsed.service_id, "svc_qwen35_primary");
        assert_eq!(parsed.tail_lines, Some(DEFAULT_LOG_TAIL_LINES));

        let response = LogsResponse {
            log_path: "/tmp/service.log".to_owned(),
            recent_lines: vec!["ready".to_owned(), "listening".to_owned()],
        };
        let serialized = serde_json::to_string(&response).unwrap();
        let parsed: LogsResponse = serde_json::from_str(&serialized).unwrap();
        assert_eq!(parsed.log_path, "/tmp/service.log");
        assert_eq!(
            parsed.recent_lines,
            vec!["ready".to_owned(), "listening".to_owned()]
        );
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rocm-engine-protocol-{label}-{}-{unique}",
            std::process::id()
        ))
    }
}
