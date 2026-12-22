// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Engine plugin binary resolution and the engine IPC request/response
//! envelope: locating an engine's executable (packaged plugin vs. the
//! platform-packaged fallback), talking to it over JSON-over-stdio, and the
//! built-in (in-process) fast path for `lemonade`/`vllm`/`aim` that skips
//! spawning a child process entirely.
//!
//! The stdio conversation itself is not implemented here. The request framing,
//! the child's environment, stderr handling, the SIGPIPE guard around the write
//! and the reading of the answer are the client in
//! [`rocm_engine_protocol`]'s `stdio_client` module, which `rocmd` uses too.
//! This module chooses what to run (the built-in handler, or the resolved
//! engine binary with `stdio`) and what `rocm` asks of the client for it
//! ([`engine_stdio_child_request`]).
//!
//! A built-in engine answers in-process, so `with_scoped_builtin_engine_env`
//! sets environment variables process-wide for the duration of one call,
//! serialized on `BUILTIN_ENGINE_ENV_LOCK`.

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
// `thread` is reached only from `run_scripted_e2e_engine_serve_http`, which is
// itself behind this feature; ungated it is unused in a default build.
// `Duration` is NOT gated alongside it the way it was before ROCMAI-550: the
// serve device probe uses it in a default build, so it is imported
// unconditionally with `Instant`.
#[cfg(feature = "e2e-test-hooks")]
use std::thread;

#[cfg(feature = "e2e-test-hooks")]
use anyhow::bail;
use anyhow::{Context, Result};
use rocm_core::{
    AppPaths, ENGINE_ENVS_ROOT_ENV, ManagedServiceRecord, engine_binary_path, engine_plugin_dirs,
};
use rocm_engine_protocol::{
    DevicePolicy, EngineMethod, EnginePluginDescriptor, EngineRecipeHint, EngineRequestEnvelope,
    EngineResponseEnvelope, EngineStdioOptions, HealthcheckRequest, HealthcheckResponse,
    decode_engine_response, engine_request_envelope, optional_arg, run_engine_stdio,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::device_policy_name;
use crate::engine_runtime_select::engine_recipe_json_arg;
use crate::gpu_policy::parse_device_policy;

static BUILTIN_ENGINE_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

pub(crate) fn resolve_engine_binary_path(engine: &str) -> Result<PathBuf> {
    let paths = AppPaths::discover()?;
    resolve_engine_binary_path_with_paths(engine, &paths)
}

pub(crate) fn resolve_engine_binary_path_with_paths(
    engine: &str,
    paths: &AppPaths,
) -> Result<PathBuf> {
    if let Some(path) = find_engine_plugin_binary(engine, engine_plugin_dirs(paths))? {
        return Ok(path);
    }
    engine_binary_path(engine)
}

fn find_engine_plugin_binary<I, P>(engine: &str, plugin_dirs: I) -> Result<Option<PathBuf>>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    Ok(rocm_engine_protocol::discover_engine_plugins(plugin_dirs)
        .context("failed to discover engine plugin binaries")?
        .into_iter()
        .find(|plugin: &EnginePluginDescriptor| plugin.id == engine)
        .map(|plugin| plugin.executable_path))
}

pub(crate) fn engine_request<T, R>(
    paths: Option<&AppPaths>,
    engine: &str,
    method: EngineMethod,
    request: &T,
) -> Result<R>
where
    T: Serialize,
    R: DeserializeOwned,
{
    engine_request_with_env_root(paths, engine, method, request, None)
}

pub(crate) fn engine_request_with_env_root<T, R>(
    paths: Option<&AppPaths>,
    engine: &str,
    method: EngineMethod,
    request: &T,
    env_root: Option<&Path>,
) -> Result<R>
where
    T: Serialize,
    R: DeserializeOwned,
{
    engine_request_with_scoped_env(paths, engine, method, request, env_root, None)
}

/// [`engine_request_with_env_root`], additionally handing a **built-in** engine
/// the 0600 endpoint key file for one service via `ROCM_SERVE_API_KEY_FILE`.
///
/// An engine that probes its own server's HTTP endpoint while answering a
/// request reads that variable to authenticate
/// (`rocm_engine_protocol::resolve_endpoint_api_key`, reached from
/// `engines/lemonade`'s and `engines/vllm`'s `/v1/models` probes). Without it,
/// a public or `--require-api-key` service answers 401 and the engine reports
/// the service as not listed - indistinguishable, from the CLI's side, from a
/// server that is simply down. It is threaded per call rather than per process
/// because the key is per service id.
///
/// **External plugin children are not given it.** The built-in engines run
/// in-process, so the variable is set and restored around one call
/// ([`with_scoped_builtin_engine_env`]); a plugin is a third-party binary this
/// process spawns, and a variable put in its environment is readable from
/// `/proc/<pid>/environ` and inherited by every grandchild it starts. That is
/// more exposure than an informational `device:` row is worth — the only caller
/// that passes a key file is [`fetch_service_device`]. The cost is that a
/// plugin-backed service with endpoint auth reports no device; it is a row the
/// summary already declares optional.
///
/// This is a reduction in incidental exposure, not a security boundary: a
/// plugin child is handed `ROCM_CLI_DATA_DIR` by [`apply_app_path_env`] and the
/// key file's location under it is a documented, deterministic convention
/// (`rocm_engine_protocol::endpoint_key_file_path`), so a plugin that wants the
/// key can still derive the path. What changes is that it must go looking.
fn engine_request_with_scoped_env<T, R>(
    paths: Option<&AppPaths>,
    engine: &str,
    method: EngineMethod,
    request: &T,
    env_root: Option<&Path>,
    endpoint_key_file: Option<&Path>,
) -> Result<R>
where
    T: Serialize,
    R: DeserializeOwned,
{
    let stream_progress = matches!(&method, EngineMethod::Install);
    let envelope = engine_request_envelope(method, request)?;
    if let Some(envelope) =
        with_scoped_builtin_engine_env(paths, env_root, endpoint_key_file, || {
            builtin_engine_request(engine, &envelope)
        })
    {
        return decode_engine_response(envelope);
    }

    let engine_binary = resolve_engine_binary_path(engine).with_context(|| {
        format!(
            "unable to locate engine binary for {engine}; build the workspace or install the engine package"
        )
    })?;
    engine_stdio_child_request(&engine_binary, paths, &envelope, env_root, stream_progress)
}

/// The out-of-process half of [`engine_request_with_env_root`]: run
/// `engine_binary stdio` through the client `rocm` shares with `rocmd`, send
/// `envelope` on its stdin and decode its answer.
///
/// What `rocm` asks of that client: the child runs on this process's app paths
/// when it has them and on the engine environments root when the request names
/// one, an install asks for progress on stderr, and the child's stderr is
/// written to this process's as it arrives, which is how a terminal user
/// watches an install. No endpoint key is handed over, because none of the
/// requests `rocm` makes is about a running service's endpoint. Split out so a
/// test can point it at a stand-in binary.
fn engine_stdio_child_request<R>(
    engine_binary: &Path,
    paths: Option<&AppPaths>,
    envelope: &EngineRequestEnvelope,
    env_root: Option<&Path>,
    stream_progress: bool,
) -> Result<R>
where
    R: DeserializeOwned,
{
    let options = stdio_options(paths, env_root, stream_progress);
    decode_engine_response(run_engine_stdio(
        engine_binary,
        ["stdio"],
        &options,
        envelope,
    )?)
}

/// What `rocm` asks of the shared stdio client; see
/// [`engine_stdio_child_request`].
const fn stdio_options<'a>(
    paths: Option<&'a AppPaths>,
    env_root: Option<&'a Path>,
    stream_progress: bool,
) -> EngineStdioOptions<'a> {
    EngineStdioOptions {
        app_paths: paths,
        env_root,
        endpoint_key_file: None,
        // An external plugin is a third-party binary: never hand it a path to
        // a live endpoint credential, including one we inherited ourselves.
        withhold_inherited_key_file: true,
        request_progress: stream_progress,
        forward_stderr: true,
        note_failing_exit_after_answer: false,
    }
}

struct ScopedEnvVar {
    key: &'static str,
    previous: Option<OsString>,
}

impl ScopedEnvVar {
    #[allow(unsafe_code)] // std::env::set_var is unsafe in edition 2024
    fn set_path(key: &'static str, value: &Path) -> Self {
        let previous = std::env::var_os(key);
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for ScopedEnvVar {
    #[allow(unsafe_code)] // std::env::set_var/remove_var are unsafe in edition 2024
    fn drop(&mut self) {
        unsafe {
            match self.previous.as_ref() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

/// Hold the lock `with_scoped_builtin_engine_env` takes while it rewrites the
/// `ROCM_CLI_*` variables, for a test that reads them and must not see a
/// built-in engine call's values in the middle of a parallel test.
#[cfg(test)]
pub(crate) fn builtin_engine_env_test_lock() -> std::sync::MutexGuard<'static, ()> {
    BUILTIN_ENGINE_ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn with_scoped_builtin_engine_env<R>(
    paths: Option<&AppPaths>,
    env_root: Option<&Path>,
    endpoint_key_file: Option<&Path>,
    f: impl FnOnce() -> R,
) -> R {
    if paths.is_none() && env_root.is_none() && endpoint_key_file.is_none() {
        return f();
    }
    let lock = BUILTIN_ENGINE_ENV_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut vars = Vec::new();
    if let Some(paths) = paths {
        for (key, value) in paths.env_vars() {
            vars.push(ScopedEnvVar::set_path(key, value));
        }
    }
    if let Some(env_root) = env_root {
        vars.push(ScopedEnvVar::set_path(ENGINE_ENVS_ROOT_ENV, env_root));
    }
    if let Some(endpoint_key_file) = endpoint_key_file {
        vars.push(ScopedEnvVar::set_path(
            rocm_engine_protocol::ENDPOINT_API_KEY_FILE_ENV,
            endpoint_key_file,
        ));
    }
    let result = f();
    drop(vars);
    result
}

/// How a built-in engine answers a decoded request.
type BuiltinEngineHandler = fn(EngineRequestEnvelope) -> EngineResponseEnvelope;

/// The handler of the engine built into this binary under `engine`, or `None`.
/// The in-process request path, `rocm __engine-stdio` and
/// [`builtin_engine_available`] all ask it; `run_builtin_engine_serve_http`
/// keeps its own match over the same engines.
fn builtin_engine_handler(engine: &str) -> Option<BuiltinEngineHandler> {
    match engine {
        "lemonade" => Some(rocm_engine_lemonade::builtin_handle_envelope),
        "vllm" => Some(rocm_engine_vllm::builtin_handle_envelope),
        "aim" => Some(rocm_engine_aim::builtin_handle_envelope),
        _ => None,
    }
}

fn builtin_engine_request(
    engine: &str,
    envelope: &EngineRequestEnvelope,
) -> Option<EngineResponseEnvelope> {
    builtin_engine_handler(engine).map(|handle| handle(envelope.clone()))
}

pub(crate) fn run_builtin_engine_stdio(engine: &str) -> Result<()> {
    let handle = builtin_engine_handler(engine)
        .with_context(|| format!("engine `{engine}` is not built into this rocm binary"))?;
    let mut input = String::new();
    io::stdin()
        .read_to_string(&mut input)
        .context("failed to read engine stdio request")?;
    let response = answer_builtin_engine_stdio(handle, &input);
    print!("{}", serde_json::to_string(&response)?);
    Ok(())
}

/// Best-effort query of the backend/device a running managed service actually
/// selected (e.g. `"vulkan gpu 0"` / `"rocm gpu 0"`), via the same
/// `Healthcheck` RPC every engine plugin already answers
/// (`engines/lemonade` reads it back from its own `backend_requested` state;
/// `engines/vllm` and `engines/aim` report the ROCm device they pinned). Read
/// from the engine, never guessed from the launch-time GPU selection, so it
/// reflects what the server is actually running on. `None` on any failure -
/// this is informational text, not worth failing `serve`/`services list` over.
///
/// How long one call can take, since `rocm services list` makes one per ready
/// service: [`engine_request`] itself imposes no deadline, so the bound comes
/// from the engine. The three built-in engines answer in-process and every
/// endpoint probe they make is timeout-bounded (`engines/vllm`'s and
/// `engines/aim`'s own `HEALTHCHECK_TIMEOUT_MS`, `engines/lemonade`'s
/// `rocm_core::INFERENCE_PROBE_TIMEOUT`), so a stalled server costs seconds,
/// not forever. An *external* plugin is a spawned child that
/// `engine_request` waits on unbounded, exactly as every other engine call
/// site in the CLI does. [`fetch_service_devices`] is what keeps a list of
/// services from multiplying that cost by the number of services.
pub(crate) fn fetch_service_device(
    paths: &AppPaths,
    engine: &str,
    service_id: &str,
) -> Option<String> {
    // Hand the engine this service's 0600 key file. Both built-in engines
    // authenticate their own `/v1/models` probe from
    // `ROCM_SERVE_API_KEY_FILE`, so without it a public or `--require-api-key`
    // service answers 401, the engine reports it as not listed, and the device
    // comes back `"unknown"` - the row would vanish for exactly the services
    // that are protected. `None` for a loopback service, which has no key file
    // and needs none.
    let endpoint_key_file = crate::endpoint_keys::endpoint_key_file_if_present(paths, service_id);
    let response: HealthcheckResponse = engine_request_with_scoped_env(
        Some(paths),
        engine,
        EngineMethod::Healthcheck,
        &HealthcheckRequest {
            service_id: service_id.to_owned(),
        },
        None,
        endpoint_key_file.as_deref(),
    )
    .ok()?;
    device_worth_reporting(response.device)
}

/// The engine's reported device, or `None` when it said nothing usable.
///
/// `"unknown"` is the engines' own "I cannot say yet", and it is not more
/// informative than showing nothing — a `device: unknown` row claims the CLI
/// asked and learned something, which is the opposite of what happened.
///
/// *When* an engine stops saying it is not uniform, and that difference is why
/// [`SERVE_DEVICE_PROBE_BUDGET`] exists at all:
///
/// * `engines/vllm` and `engines/aim` answer as soon as a state file exists
///   for the service id (`Some(state) => reported_device(state)`,
///   `None => "unknown"`), so the row is available from the launch write
///   onwards, readiness or not;
/// * `engines/lemonade` keeps answering `"unknown"` while a state file plainly
///   exists — its `healthcheck_service_at` reports a device only once the
///   service is `ready`, which there means its own inference probe has come
///   back.
///
/// So this filter is what keeps the slowest of the three from printing a row
/// that says nothing; it is not a uniform no-state-on-disk guard.
///
/// A named function rather than an inline `then_some` because the only caller
/// is an RPC to a live engine: in default CI that call never succeeds, so the
/// filter is unreachable there and deleting it would be invisible until a
/// freshly-launched Lemonade service printed `device: unknown` on a GPU lane.
fn device_worth_reporting(device: String) -> Option<String> {
    (!device.trim().is_empty() && device != "unknown").then_some(device)
}

/// How long `rocm serve`'s deployment summary may keep asking the engine which
/// device it selected, and how long it waits between asks.
///
/// A managed launch reports `ready` as soon as its server answers, but
/// `engines/lemonade` reports `device: "unknown"` until its own
/// `inference_verified` probe has come back — so asking once, immediately,
/// loses the row on exactly the Vulkan case ROCMAI-550 is about. One retry
/// window closes the common case: the default smoke test has just put a real
/// completion through the server, so the engine's own probe is a cache hit.
///
/// **It cannot close every case, and is not meant to.** A server that reported
/// `ready` while weights are still loading can stay unverified for minutes, and
/// waiting that out would hold the terminal hostage for an informational row
/// that `rocm services list` will show as soon as it exists. So the row is
/// *optional by contract* — see [`crate::serve_summary::DeploymentSummary`]'s
/// `device` field, `docs/manual-testing.md` and README.md, which all say it can
/// be absent.
///
/// The budget is a start gate, like [`SERVICE_DEVICE_PROBE_BUDGET`]: it is
/// tested before each attempt, never inside one, so the worst-case addition to
/// `rocm serve` is this budget plus one in-flight probe — about 14s with
/// Lemonade's 8s `rocm_core::INFERENCE_PROBE_TIMEOUT`, and only on a launch
/// that was going to have no row at all.
const SERVE_DEVICE_PROBE_BUDGET: Duration = Duration::from_secs(6);
/// Pause between the attempts [`SERVE_DEVICE_PROBE_BUDGET`] allows. Short
/// enough that the common case (the engine is a second away from verifying)
/// resolves quickly, long enough not to spin on an engine that answers
/// instantly.
const SERVE_DEVICE_PROBE_INTERVAL: Duration = Duration::from_secs(2);

/// [`fetch_service_device`], retried briefly, for `rocm serve`'s one-shot
/// deployment summary.
///
/// `None` is a legitimate answer and must stay cheap to get: see
/// [`SERVE_DEVICE_PROBE_BUDGET`] for why the wait is bounded and why the
/// summary prints no `device:` row rather than blocking on one.
pub(crate) fn fetch_service_device_briefly(
    paths: &AppPaths,
    engine: &str,
    service_id: &str,
) -> Option<String> {
    let started = Instant::now();
    retry_service_device(
        || started.elapsed(),
        || fetch_service_device(paths, engine, service_id),
        std::thread::sleep,
    )
}

/// The retry loop of [`fetch_service_device_briefly`], with the clock, the
/// probe and the wait injected.
///
/// Split out for the same reason as [`collect_service_devices`]: driving this
/// against the live clock would mean a test that really sleeps out
/// [`SERVE_DEVICE_PROBE_BUDGET`] against a real engine. What has to be
/// guaranteed is not just that a late answer is reported but that the loop
/// *stops* — an unbounded retry here would hang every `rocm serve` whose engine
/// never verifies.
fn retry_service_device<C, P, S>(mut elapsed: C, mut probe: P, mut wait: S) -> Option<String>
where
    C: FnMut() -> Duration,
    P: FnMut() -> Option<String>,
    S: FnMut(Duration),
{
    loop {
        if let Some(device) = probe() {
            return Some(device);
        }
        if elapsed() >= SERVE_DEVICE_PROBE_BUDGET {
            return None;
        }
        wait(SERVE_DEVICE_PROBE_INTERVAL);
    }
}

/// How long [`fetch_service_devices`] may spend on live `Healthcheck` RPCs in
/// total, across however many services were listed.
///
/// `rocm services list` was pure local I/O before the `device:` row; the row is
/// worth a short wait but not an unbounded one, and the cost has to stay flat
/// in the number of services rather than growing with it. Sized to let a
/// couple of healthy engines answer (`engines/lemonade`'s endpoint probe is
/// the slowest at `rocm_core::INFERENCE_PROBE_TIMEOUT`, 8s worst case, and
/// only on a miss) while still bounding the whole render.
///
/// **Worst-case wall time for `rocm services list` is this budget plus one
/// in-flight probe, i.e. ~18s** with the built-in engines, not 10s. The budget
/// is a *start* gate: it is tested before each probe, never inside one, so a
/// probe begun at 9.99s still runs to its own timeout. The arithmetic is 10s
/// of elapsed budget plus Lemonade's 8s `INFERENCE_PROBE_TIMEOUT`. That bound
/// applies equally to `rocm chat` when its natural-language interpreter
/// resolves a request to the `services` command: that path runs the real
/// command in process (`chat::mcp_bridge`'s `run_rocm_read_only_in_process`)
/// and so renders through the same
/// [`crate::services_text::render_services_text`].
///
/// It does *not* apply to the structured MCP tool that is also named
/// `services`. That one renders through `chat::mcp_bridge`'s
/// `render_services_tool_result_text`, a different and older function with no
/// `device:` row, so a bridge client calling the tool makes no probe and waits
/// for nothing — unlike the sibling `engines` MCP tool, which ROCMAI-550 did
/// make host-aware. The shared name is the trap, so this says which surface it
/// means; giving the tool the row is a change in its own
/// right, not something this constant may be read as already covering.
///
/// # The decision, recorded
///
/// This is accepted rather than merely observed. `rocm services list` and
/// `rocm chat`'s `services` command can both block ~18s on a host whose
/// engines are slow to answer, and for the duration the built-in probe holds
/// the process-wide engine env lock [`with_scoped_builtin_engine_env`] takes,
/// so a concurrent caller waits behind it.
///
/// Two cheaper options were considered and not taken. Moving the probe off the
/// render path means the row stops reflecting the host at the moment it is
/// printed, which is the whole reason ROCMAI-550 added it — the `device:` row
/// exists to answer "what is this actually running on *now*". Probing once and
/// printing nothing for the rest makes the output depend on service ordering,
/// which reads as a bug to anyone who lists twice and sees different rows.
///
/// Both remain reasonable calls and this one is reversible: it is a constant and
/// a start gate, not a structural choice. If a maintainer prefers a 10s hard
/// cap, the change is a per-probe deadline, which needs a cancellable probe
/// (see below) rather than a smaller number here.
///
/// Why not a per-probe deadline that would hold the total at 10s: the probe is
/// `engine_request`, which for a built-in engine is a synchronous in-process
/// call and for an external plugin is a `wait()` on a spawned child. Neither
/// can be cancelled from here without either a thread per probe (ruled out by
/// the process-wide env/mutex scoping `fetch_service_devices` documents) or a
/// kill path for a child mid-RPC. Both are larger changes than the row is
/// worth; the start gate is what keeps the cost flat in the number of
/// services, which is the growth that actually matters.
pub(crate) const SERVICE_DEVICE_PROBE_BUDGET: Duration = Duration::from_secs(10);

/// Devices for several services at once, keyed by service id, under one shared
/// time budget.
///
/// The probes run sequentially on purpose. They cannot usefully be run in
/// parallel: [`engine_request`] routes the built-in engines through
/// [`with_scoped_builtin_engine_env`], which takes a process-wide mutex *and*
/// mutates process-wide `ROCM_CLI_*` env vars for the duration, so concurrent
/// callers would serialize on that lock anyway and racing them would be
/// unsound. What this does instead is cap the aggregate: once
/// [`SERVICE_DEVICE_PROBE_BUDGET`] is spent, the remaining services are left
/// without a `device:` row rather than each adding its own wait. The row is
/// informational, so dropping it is strictly better than making
/// `rocm services list --all` hang behind one unresponsive server.
///
/// The budget is checked between probes, not inside one: a single external
/// plugin that never exits still blocks, because `engine_request` waits on its
/// child unbounded. That is the pre-existing behavior of every engine call
/// site in the CLI and is not made worse here. See
/// [`SERVICE_DEVICE_PROBE_BUDGET`] for what that makes the worst-case wall
/// time of a `rocm services list`.
pub(crate) fn fetch_service_devices<'a, I>(
    paths: &AppPaths,
    services: I,
) -> std::collections::HashMap<String, String>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let started = Instant::now();
    collect_service_devices(
        services,
        || started.elapsed(),
        |service_id, engine| fetch_service_device(paths, engine, service_id),
    )
}

/// The budget loop of [`fetch_service_devices`], with the clock and the probe
/// injected.
///
/// Split out so the budget-exhausted exit has a test. In the real function the
/// clock is `Instant::elapsed` and the probe is a live engine RPC, so covering
/// that branch would otherwise mean making a test wait out
/// [`SERVICE_DEVICE_PROBE_BUDGET`] against real engines — which is both slow
/// and exactly the timing-dependent shape that flakes. What the branch has to
/// guarantee is not just that later services lack a `device:` row but that
/// they were never *probed*, since the whole point is to stop paying; only an
/// injected probe can observe that.
fn collect_service_devices<'a, I, C, P>(
    services: I,
    mut elapsed: C,
    mut probe: P,
) -> std::collections::HashMap<String, String>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
    C: FnMut() -> Duration,
    P: FnMut(&str, &str) -> Option<String>,
{
    let mut devices = std::collections::HashMap::new();
    for (service_id, engine) in services {
        if elapsed() >= SERVICE_DEVICE_PROBE_BUDGET {
            break;
        }
        if let Some(device) = probe(service_id, engine) {
            devices.insert(service_id.to_owned(), device);
        }
    }
    devices
}

/// The answer a built-in engine's `handle` gives to the request `text` read on
/// stdin: the version is judged before the method or payload is decoded (see
/// [`rocm_engine_protocol::answer_engine_request`]), as a separately built
/// engine's `stdio` command does.
fn answer_builtin_engine_stdio(handle: BuiltinEngineHandler, text: &str) -> EngineResponseEnvelope {
    rocm_engine_protocol::answer_engine_request(text, handle)
}

pub(crate) fn builtin_engine_available(engine: &str) -> bool {
    builtin_engine_handler(engine).is_some()
}

/// Entry point for the hidden `__engine-serve-http` subcommand: the process
/// `spawn_managed_engine_child`/`restart_internal_managed_service_with` launch
/// detached to actually run the engine.
///
/// ROCMAI-541: on Windows this process's stdout/stderr reach the service log
/// only because the parent attached them at spawn time
/// (`rocm_core::spawn_detached_with_log_watching_startup`); a gap there (or in a future
/// caller that spawns this subcommand some other way) would otherwise lose an
/// engine's failure reason completely, since nothing else reads a detached
/// child's output. So this wrapper does not rely on that attachment alone: on
/// any error from the engine dispatch below, it appends a one-line summary of
/// the error chain directly to the service log file named by `--log-path` (the
/// same file `rocm services logs <service_id>` tails) — one line, because this process's
/// stderr reaches that same file, so the full chain is already there whenever
/// the attachment worked — and the full chain to this process's own
/// structured log, and marks the engine state file `failed` — regardless of
/// whether the engine already did either on this particular error path.
///
/// With one exception, which the sentence above used to omit: a **deliberate
/// stop** is not a failure. When the engine state file already says the stop was
/// asked for, `record_engine_serve_http_failure` writes a `stopped:` line rather
/// than a `failed:` one and stamps nothing, so an operator's own `rocm services
/// stop` is not recorded as a crash.
///
/// A later success (this function only runs once per process, so there is no
/// later state to race against) is unaffected; only the error path writes
/// anything here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_builtin_engine_serve_http(
    engine: &str,
    service_id: String,
    model_ref: String,
    host: String,
    port: u16,
    device_policy: &str,
    gpu_indices: Vec<u32>,
    runtime_id: Option<String>,
    env_id: Option<String>,
    state_path: PathBuf,
    log_path: Option<PathBuf>,
    engine_recipe: Option<EngineRecipeHint>,
    supervisor: Option<&str>,
) -> Result<()> {
    // A host that `rocmd supervise` started ends its engine and itself when that
    // supervisor is gone; any other host is left alone. Before every branch
    // below, the scripted engine included, so none of them runs unwatched.
    if engine_follows_its_supervisor(engine) {
        let (lost_service, lost_state) = (service_id.clone(), state_path.clone());
        let loss = SupervisorLoss::since(SystemTime::now());
        rocm_core::supervisor_watch::watch_supervisor(supervisor, move |lost, phase| {
            record_supervisor_lost(&lost_service, &lost_state, lost, phase, &loss);
        });
    }
    let result = serve_builtin_engine_http(
        engine,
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
    );
    // An engine that ended because its supervisor is gone is being cleaned up by
    // the watch, which exits the process when it is done: returning from here
    // would end the process, and the cleanup with it, before a worker that
    // ignores `SIGTERM` is killed. Every way out of the serve goes through this
    // one return, the failures that are recorded before the engine starts
    // included.
    rocm_core::supervisor_watch::wait_if_ending();
    result
}

/// What [`run_builtin_engine_serve_http`] runs once the watch on the supervisor is
/// started: the scripted engine or the real one, and the record of a failure.
#[allow(clippy::too_many_arguments)]
fn serve_builtin_engine_http(
    engine: &str,
    service_id: String,
    model_ref: String,
    host: String,
    port: u16,
    device_policy: &str,
    gpu_indices: Vec<u32>,
    runtime_id: Option<String>,
    env_id: Option<String>,
    state_path: PathBuf,
    log_path: Option<PathBuf>,
    engine_recipe: Option<EngineRecipeHint>,
) -> Result<()> {
    // ROCMAI-541: short-circuit every real engine entirely when the
    // scripted-engine E2E hook is armed, so a scenario can exercise a managed
    // child that survives its early-startup liveness checks and then dies (or
    // runs until stopped) without any real engine logic — GPU, Python venv, or
    // network download — in the way. Ahead of the Anthropic endpoint below,
    // which fronts a real engine this path never starts. See
    // `run_scripted_e2e_engine_serve_http`.
    #[cfg(feature = "e2e-test-hooks")]
    if std::env::var_os("ROCM_E2E_SCRIPTED_ENGINE").is_some() {
        let result =
            run_scripted_e2e_engine_serve_http(&service_id, &state_path, log_path.as_deref());
        if let Err(error) = &result {
            record_engine_serve_http_failure(&service_id, &state_path, log_path.as_deref(), error);
        }
        return result;
    }
    // Not `?`: an unparseable policy is as much an engine failure as any other,
    // and the state file has to say so or the service reads `starting` forever
    // (ROCMAI-541).
    let parsed_policy = match parse_device_policy(Some(device_policy)) {
        Ok(policy) => policy,
        Err(error) => {
            record_engine_serve_http_failure(&service_id, &state_path, log_path.as_deref(), &error);
            return Err(error);
        }
    };
    // Every engine is fronted the same way, so the Anthropic endpoint is started
    // here once rather than inside each adapter. It runs on a thread of this
    // process, which is the service's supervisor: it ends when the service does.
    rocmd::anthropic_proxy::spawn_alongside_engine(rocmd::anthropic_proxy::AnthropicProxyConfig {
        host: host.clone(),
        engine_port: port,
        served_model: model_ref.clone(),
        state_path: state_path.clone(),
        probe_api_key: rocm_engine_protocol::resolve_endpoint_api_key(),
    });
    let result = match engine {
        "lemonade" => rocm_engine_lemonade::builtin_serve_http(
            service_id.clone(),
            model_ref,
            host,
            port,
            parsed_policy,
            gpu_indices,
            runtime_id,
            env_id,
            state_path.clone(),
            log_path.clone(),
            engine_recipe,
        ),
        "vllm" => rocm_engine_vllm::builtin_serve_http(
            service_id.clone(),
            model_ref,
            host,
            port,
            parsed_policy,
            gpu_indices,
            runtime_id,
            env_id,
            state_path.clone(),
            log_path.clone(),
            engine_recipe,
        ),
        "aim" => rocm_engine_aim::builtin_serve_http(
            service_id.clone(),
            model_ref,
            host,
            port,
            parsed_policy,
            gpu_indices,
            runtime_id,
            env_id,
            state_path.clone(),
            log_path.clone(),
            engine_recipe,
        ),
        other => Err(anyhow::anyhow!(
            "engine `{other}` is not built into this rocm binary"
        )),
    };
    if let Err(error) = &result {
        record_engine_serve_http_failure(&service_id, &state_path, log_path.as_deref(), error);
    }
    result
}

/// Whether a host running `engine` ends itself when its supervisor is gone.
///
/// Every engine whose server is a process under the host does. AIM's is not: its
/// server is a container that Docker owns, which ending the host's process tree
/// does not reach, and its `serve_http` polls that container to record its exit,
/// which a host that left would stop doing. AIM keeps its existing lifecycle until
/// the watch can stop the container too.
fn engine_follows_its_supervisor(engine: &str) -> bool {
    engine != "aim"
}

/// How long the loss of a supervisor waits for a lock before it is recorded without
/// what the lock guards: the managed launch lock, and the lock of each state file.
/// The host exits after the record, so a writer that holds a lock and stalls must
/// not hold the host up with it.
const LOSS_RECORD_LOCK_WAIT: Duration = Duration::from_secs(1);

/// What a host keeps between finding its supervisor gone and recording it.
struct SupervisorLoss {
    /// When this host started. The engine's state file outlives the launch that
    /// wrote it, and a new launch reuses it without replacing it at once, so a
    /// `stopped` or `stopping` it still holds from before this launch is nobody's
    /// request to stop this one: only a status written since is.
    launched_at: SystemTime,
    /// Whether a stop was asked for, decided once at [`LossPhase::Detected`].
    stop_asked: Mutex<Option<bool>>,
}

impl SupervisorLoss {
    const fn since(launched_at: SystemTime) -> Self {
        Self {
            launched_at,
            stop_asked: Mutex::new(None),
        }
    }
}

/// What the watch does about the loss of the supervisor: it decides, when it finds
/// the supervisor gone ([`LossPhase::Detected`]), whether a stop was asked for, and
/// once the engine has been ended and the host's own thread has stopped writing
/// ([`LossPhase::Finished`]) it records the loss: the service's record and the
/// engine's state file read `failed`, for the launch the supervisor ran, unless a
/// stop was asked for.
///
/// `failed` is what the daemon's recovery restarts. It is written last, and not
/// before the engine is ended, for two reasons. The engine's own last write comes
/// first (a clean exit on `SIGTERM` reads `stopped`), and so does any service
/// listing that ran meanwhile: it demotes a record whose processes are gone to
/// `stopped` (`load_managed_services` in `managed_service_status.rs`), which
/// recovery skips, and the record written here is the last word over both. And a
/// `failed` record is a restart candidate for the daemon's recovery, which would
/// start a second engine beside one that is still loading or shutting down: the
/// restart's own check of the port cannot see an engine that has not bound it yet.
///
/// Four things leave the record alone. A stop the operator asked for
/// ([`supervisor_stop_was_asked_in`]), decided once at [`LossPhase::Detected`], while
/// the engine's own `stopped` is not yet there to be mistaken for one, and asked again
/// of the record before the last write. A record that names another supervisor,
/// which is a newer launch of the service that this host must not write over, and one
/// that is gone, which a removal deleted. And a lock that stays held
/// ([`LOSS_RECORD_LOCK_WAIT`]), which is reported and does not stop the host from
/// exiting.
fn record_supervisor_lost(
    service_id: &str,
    state_path: &Path,
    supervisor: &rocm_core::ProcessIdentity,
    phase: rocm_core::supervisor_watch::LossPhase,
    loss: &SupervisorLoss,
) {
    record_supervisor_lost_in(
        AppPaths::discover().ok().as_ref(),
        service_id,
        state_path,
        supervisor,
        phase,
        loss,
    );
}

/// [`record_supervisor_lost`] with the paths injected, for the reason
/// [`engine_stop_was_deliberate_in`] is split out.
fn record_supervisor_lost_in(
    paths: Option<&AppPaths>,
    service_id: &str,
    state_path: &Path,
    supervisor: &rocm_core::ProcessIdentity,
    phase: rocm_core::supervisor_watch::LossPhase,
    loss: &SupervisorLoss,
) {
    use rocm_core::supervisor_watch::LossPhase;

    let mut decided = loss
        .stop_asked
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match phase {
        LossPhase::Detected => {
            let asked =
                supervisor_stop_was_asked_in(paths, service_id, state_path, loss.launched_at);
            *decided = Some(asked);
            let _ = writeln!(
                std::io::stderr(),
                "{}",
                supervisor_lost_message(service_id, asked)
            );
            return;
        }
        LossPhase::Finished => {
            if *decided != Some(false) {
                return;
            }
        }
    }
    drop(decided);
    stamp_supervisor_lost(paths, service_id, state_path, supervisor);
}

/// The line the host writes to the service log when it finds its supervisor gone.
/// Built from the decision the record is taken on, so the line cannot say that no
/// failure is recorded for a service whose loss is recorded.
fn supervisor_lost_message(service_id: &str, stop_asked: bool) -> String {
    let recorded = if stop_asked {
        ", and a stop of the service was asked for, so no failure is recorded"
    } else {
        ""
    };
    format!("rocm: the supervisor of service {service_id} is gone{recorded}; ending its engine")
}

/// Whether a stop of this service was asked for, as far as the watch can tell
/// when it finds the supervisor gone.
///
/// Two places hold that evidence. The service's record says so for every engine
/// (`stop_requested_unix_ms` before a stop signals anything, `settled_stop_unix_ms`
/// once it has been confirmed), and it is the record of the current launch.
/// The engine's own state file says `stopping` or `stopped`, but only evidence of
/// this launch if it was written since the host started (`launched_at`): the file
/// is the previous launch's until the engine replaces it, and a `stopped` left
/// there by that launch is not a request to stop this one.
fn supervisor_stop_was_asked_in(
    paths: Option<&AppPaths>,
    service_id: &str,
    state_path: &Path,
    launched_at: SystemTime,
) -> bool {
    let engine_says_stopped = fs::metadata(state_path)
        .and_then(|metadata| metadata.modified())
        .is_ok_and(|written| written >= launched_at)
        && engine_state_status(state_path)
            .is_some_and(|status| matches!(status.as_str(), "stopping" | "stopped"));
    engine_says_stopped
        || paths.is_some_and(|paths| {
            ManagedServiceRecord::read_manifest(paths, service_id)
                .is_ok_and(|record| crate::service_launch::record_shows_stop_was_requested(&record))
        })
}

/// Write `failed` into the service's record and the engine's state file, for the
/// launch `supervisor` ran and while no stop has been asked for.
///
/// Under the managed launch lock, which a launch, a restart, the daemon's recovery
/// and `rocm services prune` take around their writes to a service's record, and
/// with the record read again once the lock is held: a launch, restart or recovery
/// that finished since the watch last looked is seen and not written over, and so
/// is a record that is gone, that carries a stop marker, or that cannot be read
/// (which says so on stderr). A stop and
/// `rocm services remove` do not take that lock, so one that lands between the
/// read and the write is not excluded; the write replaces only `status`, so a stop
/// marker it leaves is still there for the stop's own finishing and for recovery,
/// which does not restart a service that has one. The lock is waited for no longer
/// than [`LOSS_RECORD_LOCK_WAIT`]; past that nothing is written, which is said, and
/// the host exits anyway.
fn stamp_supervisor_lost(
    paths: Option<&AppPaths>,
    service_id: &str,
    state_path: &Path,
    supervisor: &rocm_core::ProcessIdentity,
) {
    let Some(paths) = paths else {
        // Nothing says where the service's record is: the engine's own file is all
        // there is to mark.
        record_failed_within(state_path, "engine state");
        return;
    };
    let _launch_lock = match rocm_core::FileLock::try_acquire_within(
        paths.managed_launch_lock_path(),
        LOSS_RECORD_LOCK_WAIT,
    ) {
        Ok(Some(lock)) => lock,
        Ok(None) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not record the loss of the supervisor: the launch lock stayed \
                 held for {LOSS_RECORD_LOCK_WAIT:?}; exiting anyway"
            );
            return;
        }
        Err(error) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not record the loss of the supervisor: {error:#}; exiting anyway"
            );
            return;
        }
    };
    let record = match ManagedServiceRecord::read_manifest(paths, service_id) {
        Ok(record) => record,
        // Removed: there is no service left to mark, and writing the engine's file
        // would put one back under a directory the removal cleared.
        Err(error)
            if error
                .downcast_ref::<rocm_core::ManagedServiceNotFound>()
                .is_some() =>
        {
            return;
        }
        // Unreadable or corrupt: the record cannot say whether this supervisor
        // still owns the launch, so nothing is written on a guess.
        Err(error) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not record the loss of the supervisor: the service record could \
                 not be read: {error:#}"
            );
            return;
        }
    };
    let still_this_launch = record.supervisor_pid == supervisor.pid
        && match (record.supervisor_start_ticks, supervisor.start_ticks) {
            (Some(recorded), Some(lost)) => recorded == lost,
            _ => true,
        };
    if !still_this_launch || crate::service_launch::record_shows_stop_was_requested(&record) {
        return;
    }
    record_failed_within(&record.manifest_path, "service record");
    record_failed_within(state_path, "engine state");
}

/// The `status` an engine's state file reads, if it can be read.
fn engine_state_status(state_path: &Path) -> Option<String> {
    fs::read(state_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|state| {
            state
                .get("status")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
}

/// Merge `failed` into `path` without waiting on its lock for longer than
/// [`LOSS_RECORD_LOCK_WAIT`]; what could not be written is said on stderr.
fn record_failed_within(path: &Path, what: &str) {
    let failed = serde_json::json!({ "status": "failed" });
    match rocm_core::merge_json_state_file_within(path, &failed, LOSS_RECORD_LOCK_WAIT) {
        Ok(true) => {}
        Ok(false) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not record the loss of the supervisor in the {what}: its lock \
                 stayed held for {LOSS_RECORD_LOCK_WAIT:?}; exiting anyway"
            );
        }
        Err(error) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not record the loss of the supervisor in the {what}: {error:#}"
            );
        }
    }
}

/// Best-effort, platform-generic failure capture for
/// [`run_builtin_engine_serve_http`] — see its doc comment for why this exists
/// alongside the Windows stdio-attach fix rather than instead of it.
///
/// Never fails itself: a service already failing must not fail a second time,
/// less legibly, because its own failure-reporting hit an error.
fn record_engine_serve_http_failure(
    service_id: &str,
    state_path: &Path,
    log_path: Option<&Path>,
    error: &anyhow::Error,
) {
    let detail = format!("{error:?}");
    tracing::error!(service_id, %detail, "managed engine serve-http failed");
    // Decided before anything is written: `lemonade` returns `Err` for a
    // SIGTERM from `rocm services stop` too (and `vllm` does on its
    // pre-readiness path — see `engine_stop_was_deliberate`), and a line
    // reading "failed:" in `rocm services logs` is wrong for a stop the
    // operator asked for — the state file was already being spared, but the
    // log was not.
    let deliberate = engine_stop_was_deliberate(service_id, state_path);
    if let Some(log_path) = log_path
        && let Ok(mut file) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
    {
        // One compact line (`{:#}`), not the full `{:?}` chain `detail` holds:
        // this process's stderr is attached to this same log, so whatever the
        // binary prints on its way out already lands here. The backstop still
        // has to exist — that attach is exactly what can be missing — but
        // writing the identical multi-line chain made `rocm services logs`
        // show it twice. A single `service_id`-tagged summary stays legible
        // beside the real stderr copy, and is still the only record when
        // there is none.
        let outcome = if deliberate { "stopped" } else { "failed" };
        let _ = writeln!(
            file,
            "__engine-serve-http service_id={service_id} {outcome}: {error:#}"
        );
    }
    if deliberate {
        return;
    }
    let _ =
        rocm_core::merge_json_state_file(state_path, &serde_json::json!({ "status": "failed" }));
}

/// Whether this exit is an operator-requested stop rather than a crash, so the
/// blanket `failed` stamp above must not fire.
///
/// Needed because the adapters disagree. `aim` makes the distinction itself
/// (`finish_after_exit` reads `stopping`/`stopped` off its own state file,
/// writes `stopped` and returns `Ok`), so it never reaches the stamp.
/// `lemonade` has no such carve-out: a SIGTERM from `rocm services stop` makes
/// `status.success()` false, so it writes `failed` itself and returns `Err`,
/// landing here.
///
/// `vllm` reaches this only on its *pre-readiness* failure path. Its
/// `serve_http` (`engines/vllm/src/process.rs`) writes its own terminal state
/// and then ends an unsuccessful run by leaving the process
/// (`supervisor_watch::exit_process`, which is `std::process::exit` unless the
/// host is being ended) instead of returning `Err`, so a post-readiness stop or crash never unwinds this far —
/// that one is settled supervisor-side by `settle_exited_service`. The check
/// still has to cover `vllm`, because a stop can land in the pre-readiness
/// window, but this is not what spares a stopped vLLM server after readiness.
///
/// They were already mislabelling a deliberate stop before this change — the
/// stamp would merely agree with them — but agreeing with a wrong answer is
/// still wrong, so check both places an intent is recorded:
///
/// - the engine's own state file, which is what `aim`'s `stop_service` stamps
///   `stopping` before it kills anything; and
/// - the service manifest's `stop_requested_unix_ms`, which
///   `stop_internal_managed_service_confirmed_with` writes before it signals
///   anything, for every engine.
///
/// Best-effort on purpose: when neither can be read this returns `false` and the
/// stamp proceeds, because failing to prove a stop must never swallow a crash
/// report.
fn engine_stop_was_deliberate(service_id: &str, state_path: &Path) -> bool {
    engine_stop_was_deliberate_in(AppPaths::discover().ok().as_ref(), service_id, state_path)
}

/// [`engine_stop_was_deliberate`] with the paths injected.
///
/// Split so a test can plant the manifest marker under an isolated root: the
/// production entry point resolves `AppPaths::discover()`, which reads the real
/// environment, so a test calling it would answer from the developer's own
/// services directory rather than its fixture.
fn engine_stop_was_deliberate_in(
    paths: Option<&AppPaths>,
    service_id: &str,
    state_path: &Path,
) -> bool {
    if matches!(
        engine_state_status(state_path).as_deref(),
        Some("stopping" | "stopped")
    ) {
        return true;
    }
    paths.is_some_and(|paths| {
        ManagedServiceRecord::read_manifest(paths, service_id)
            .is_ok_and(|record| record.stop_requested_unix_ms.is_some())
    })
}

/// ROCMAI-541 E2E hook, armed by `ROCM_E2E_SCRIPTED_ENGINE`: stands in for
/// every real engine so a scenario can exercise a managed child dying (or being
/// stopped) *after* its early-startup window, on a host with no GPU — the gap
/// the original ROCMAI-541 fix left uncovered (see
/// `serve-scripted-death-after-startup` and
/// `serve-scripted-external-stop-while-attached` in `model_serving.feature`).
///
/// Marks the engine state file `running` (mirroring a real engine reaching
/// that point) and appends a progress line to the service log — the same two
/// signals `finalize_managed_launch_readiness`/`managed_engine_exit_failure_detail`
/// read — then either:
///
/// - `ROCM_E2E_SCRIPTED_ENGINE_DEATH_MS` set to a parseable delay: sleeps that
///   long (long enough to clear both platforms' early-startup liveness checks,
///   short enough to land well inside the 45s readiness window) and returns an
///   error, simulating a crash after startup;
/// - unset: loops until something kills this process (e.g. `rocm services
///   stop`), capped at a generous safety ceiling so a scenario that forgets to
///   stop it cannot hang a CI job forever.
///
/// Compiled only into the `e2e-test-hooks` binary; production builds never see
/// this function or the env vars it reads.
#[cfg(feature = "e2e-test-hooks")]
fn run_scripted_e2e_engine_serve_http(
    service_id: &str,
    state_path: &Path,
    log_path: Option<&Path>,
) -> Result<()> {
    let append_log = |line: &str| {
        if let Some(log_path) = log_path
            && let Ok(mut file) = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log_path)
        {
            let _ = writeln!(file, "{line}");
        }
    };
    append_log(&format!(
        "scripted e2e engine: started service_id={service_id} pid={}",
        std::process::id()
    ));
    let _ =
        rocm_core::merge_json_state_file(state_path, &serde_json::json!({ "status": "running" }));
    // A process of the engine's own, as a real engine has: the watch on a killed
    // supervisor has to end this one with the engine, and the scenario reads its
    // PID from the file `ROCM_E2E_SCRIPTED_ENGINE_CHILD_PID_FILE` names. Held
    // until the function returns; a `Child` does not kill on drop.
    #[cfg(unix)]
    let _own_process =
        std::env::var_os("ROCM_E2E_SCRIPTED_ENGINE_CHILD_PID_FILE").and_then(|pid_file| {
            // Through the host's start gate, as the production adapters start theirs.
            let child = rocm_core::supervisor_watch::start_child(|| {
                std::process::Command::new("sleep").arg("120").spawn()
            })
            .ok()?;
            fs::write(pid_file, child.id().to_string()).ok()?;
            Some(child)
        });
    let death_after_ms = std::env::var("ROCM_E2E_SCRIPTED_ENGINE_DEATH_MS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok());
    if let Some(delay_ms) = death_after_ms {
        thread::sleep(Duration::from_millis(delay_ms));
        append_log("scripted e2e engine: dying on schedule");
        bail!("scripted e2e engine death after startup (service `{service_id}`)");
    }
    // No scheduled death: run until something stops this process. The ceiling
    // only guards against a scenario that forgot to stop it — a real scenario
    // kills this well before 2 minutes.
    let deadline = std::time::Instant::now() + Duration::from_mins(2);
    while std::time::Instant::now() < deadline {
        thread::sleep(Duration::from_millis(200));
        // As the adapters do: a host that is being ended leaves the rest to the watch.
        rocm_core::supervisor_watch::wait_if_ending();
    }
    append_log("scripted e2e engine: safety ceiling reached, exiting cleanly");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn builtin_engine_serve_http_args(
    engine: &str,
    service_id: &str,
    canonical_model_id: &str,
    host: &str,
    port: u16,
    device_policy: &DevicePolicy,
    gpu_indices: &[u32],
    runtime_id: Option<&str>,
    env_id: Option<&str>,
    engine_recipe: Option<&EngineRecipeHint>,
    state_path: &Path,
    log_path: Option<&Path>,
) -> Result<Vec<String>> {
    let mut args = vec![
        "__engine-serve-http".to_owned(),
        engine.to_owned(),
        service_id.to_owned(),
        canonical_model_id.to_owned(),
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "--device-policy".to_owned(),
        device_policy_name(device_policy).to_owned(),
    ];
    if let Some(csv) = rocm_engine_protocol::gpu_indices_to_csv(gpu_indices) {
        args.extend(["--gpu".to_owned(), csv]);
    }
    if env_id.is_none() {
        args.extend(optional_arg("--runtime-id", runtime_id));
    }
    args.extend(optional_arg("--env-id", env_id));
    args.extend(engine_recipe_json_arg(engine_recipe)?);
    args.extend(["--state-path".to_owned(), state_path.display().to_string()]);
    if let Some(log_path) = log_path {
        args.extend(["--log-path".to_owned(), log_path.display().to_string()]);
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::tests::test_paths;

    /// `run_builtin_engine_serve_http` itself, which no test reached: it has one
    /// production call site (`main.rs`), and the e2e scenarios arm
    /// `ROCM_E2E_SCRIPTED_ENGINE`, which takes the early-return hook above and
    /// never runs the wrapper's own error wiring. So the tests "covering" the
    /// backstop all called `record_engine_serve_http_failure` directly, and
    /// unwiring it from this function would have stayed green.
    ///
    /// Driven through the unparseable-device-policy arm, which is the one error
    /// this function can be made to take in-process: the `match engine` arm
    /// below it is only reachable *after* `spawn_alongside_engine` starts the
    /// Anthropic proxy thread, which a unit test must not do. That arm's own
    /// wiring is therefore still uncovered — see the PR body.
    #[test]
    fn the_serve_http_wrapper_stamps_a_failure_it_returns_rather_than_only_returning_it() {
        let (root, _paths) = test_paths("engine-ipc-wrapper");
        let state_path = root.join("engine-state.json");
        let log_path = root.join("service.log");
        fs::create_dir_all(&root).unwrap();
        fs::write(&state_path, br#"{"status":"starting"}"#).unwrap();

        let error = run_builtin_engine_serve_http(
            "lemonade",
            "svc-wrapper".to_owned(),
            "model/one".to_owned(),
            "127.0.0.1".to_owned(),
            0,
            "not-a-device-policy",
            Vec::new(),
            None,
            None,
            state_path.clone(),
            Some(log_path.clone()),
            None,
            None,
        )
        .expect_err("an unparseable device policy is an engine failure");

        let log = fs::read_to_string(&log_path).unwrap_or_default();
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            state["status"], "failed",
            "the service must not be left reading `starting` forever: {error:#}"
        );
        assert!(
            log.contains("svc-wrapper") && log.contains("failed:"),
            "and the reason must reach the service log: {log}"
        );
    }

    /// The backstop itself, which nothing covered directly: on Linux the same
    /// text also arrives through the stderr attach, so deleting the file write
    /// would have stayed green on every lane that runs.
    ///
    /// Pins all three of its outputs together — the log line, the `failed`
    /// stamp, and the fact that a deliberate stop gets neither verdict.
    #[test]
    fn the_serve_http_backstop_writes_the_log_line_and_the_stamp() {
        let (root, _paths) = test_paths("engine-ipc-backstop");
        let state_path = root.join("engine-state.json");
        let log_path = root.join("service.log");
        fs::create_dir_all(&root).unwrap();
        fs::write(&state_path, br#"{"status":"running"}"#).unwrap();
        let error = anyhow::anyhow!("engine blew up").context("while serving");

        record_engine_serve_http_failure(
            "svc-backstop",
            &state_path,
            Some(log_path.as_path()),
            &error,
        );

        let log = fs::read_to_string(&log_path).unwrap();
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        assert!(
            log.contains("svc-backstop") && log.contains("failed:"),
            "the crash must reach the service log even with no stderr attach: {log}"
        );
        assert!(
            log.contains("engine blew up"),
            "and it must carry the engine's own reason: {log}"
        );
        assert_eq!(state["status"], "failed");

        // A deliberate stop gets neither verdict: not stamped, and not called
        // "failed" in a log the user reads.
        fs::write(&state_path, br#"{"status":"stopping"}"#).unwrap();
        fs::write(&log_path, b"").unwrap();
        record_engine_serve_http_failure(
            "svc-backstop",
            &state_path,
            Some(log_path.as_path()),
            &error,
        );
        let log = fs::read_to_string(&log_path).unwrap();
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        let _ = fs::remove_dir_all(root);
        assert!(
            !log.contains("failed:"),
            "a stop the operator asked for must not read as a failure: {log}"
        );
        assert_ne!(state["status"], "failed");
    }

    /// The blanket `failed` stamp must not relabel an operator-requested stop.
    ///
    /// `aim` already makes this distinction itself and returns `Ok`, so it never
    /// reaches the stamp; `lemonade` and `vllm` do not — a SIGTERM from
    /// `rocm services stop` makes `status.success()` false and they return
    /// `Err`. This is the guard that keeps the stamp from agreeing with them.
    #[test]
    fn a_deliberate_stop_is_not_stamped_failed_by_the_backstop() {
        let (root, paths) = test_paths("engine-ipc-deliberate-stop");
        let state_path = root.join("engine-state.json");
        fs::create_dir_all(&root).unwrap();

        // What `aim`'s `stop_service` writes before it kills the container.
        fs::write(&state_path, br#"{"status":"stopping"}"#).unwrap();
        assert!(
            engine_stop_was_deliberate_in(Some(&paths), "svc-stopping", &state_path),
            "a `stopping` engine state is an operator stop, not a crash"
        );

        fs::write(&state_path, br#"{"status":"running"}"#).unwrap();
        assert!(
            !engine_stop_was_deliberate_in(Some(&paths), "svc-no-such-service", &state_path),
            "a running engine with no stop recorded anywhere must still be \
             reported as a crash — failing to prove a stop must never swallow one"
        );

        // The manifest-marker branch, which is the one `lemonade` and `vllm`
        // actually rely on: their engine state never says `stopping`, so the
        // only trace of an operator stop is `stop_requested_unix_ms` on the
        // record. Planted under the isolated root, not the real environment.
        paths.ensure().unwrap();
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-marked-stopping",
            "lemonade",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            11_500,
            "managed",
            std::process::id(),
            None,
            None,
            None,
        );
        record.stop_requested_unix_ms = Some(1_234);
        record.write().unwrap();
        assert!(
            engine_stop_was_deliberate_in(Some(&paths), "svc-marked-stopping", &state_path),
            "a stop marker on the manifest is an operator stop even when the \
             engine state file says nothing about it"
        );

        let _ = fs::remove_dir_all(root);
    }

    /// A service record with the supervisor `supervisor_pid` and the status `status`,
    /// and an engine state file that reads `engine_status`, under an isolated root.
    fn lost_supervisor_fixture(
        paths: &AppPaths,
        service_id: &str,
        supervisor_pid: u32,
        status: &str,
        engine_status: &str,
    ) -> rocm_core::ManagedServiceRecord {
        paths.ensure().unwrap();
        let mut record = rocm_core::ManagedServiceRecord::new(
            paths,
            service_id,
            "lemonade",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            11_501,
            "managed",
            supervisor_pid,
            None,
            None,
            None,
        );
        record.record_supervisor_identity(supervisor_pid);
        status.clone_into(&mut record.status);
        record.write().unwrap();
        fs::create_dir_all(record.engine_state_path.parent().unwrap()).unwrap();
        fs::write(
            &record.engine_state_path,
            format!(r#"{{"status":"{engine_status}","engine_pid":4242}}"#),
        )
        .unwrap();
        record
    }

    /// The status the record and the engine's state file read now.
    fn statuses_of(record: &rocm_core::ManagedServiceRecord, paths: &AppPaths) -> (String, String) {
        let manifest = rocm_core::ManagedServiceRecord::read_manifest(paths, &record.service_id)
            .unwrap()
            .status;
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&record.engine_state_path).unwrap()).unwrap();
        (
            manifest,
            state["status"].as_str().unwrap_or_default().to_owned(),
        )
    }

    /// What the watch does about a lost supervisor: it is told when the loss is
    /// found, and again once the engine has been ended.
    fn find_loss(
        paths: &AppPaths,
        service_id: &str,
        state_path: &Path,
        supervisor: &rocm_core::ProcessIdentity,
        loss: &SupervisorLoss,
    ) {
        record_supervisor_lost_in(
            Some(paths),
            service_id,
            state_path,
            supervisor,
            rocm_core::supervisor_watch::LossPhase::Detected,
            loss,
        );
    }

    /// [`find_loss`]'s other half, for the engine that has been ended.
    fn finish_loss(
        paths: &AppPaths,
        service_id: &str,
        state_path: &Path,
        supervisor: &rocm_core::ProcessIdentity,
        loss: &SupervisorLoss,
    ) {
        record_supervisor_lost_in(
            Some(paths),
            service_id,
            state_path,
            supervisor,
            rocm_core::supervisor_watch::LossPhase::Finished,
            loss,
        );
    }

    /// A lost supervisor is recorded as a failure in the service's record and in
    /// the engine's state file, which is what the daemon's recovery restarts, and
    /// only once the engine has been ended: finding the loss writes nothing, so no
    /// record that recovery would restart exists while the engine is still up, and
    /// the engine's own clean exit on `SIGTERM` (`stopped`) and a service listing
    /// that demoted the record meanwhile cannot be the last word.
    #[test]
    fn a_lost_supervisor_is_recorded_as_a_failure_once_the_engine_has_been_ended() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let record = lost_supervisor_fixture(&paths, "svc-lost", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);

        find_loss(&paths, "svc-lost", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned()),
            "a failed record is a restart candidate: none exists while the engine is up"
        );

        // The engine exits cleanly on SIGTERM and writes `stopped`, and a listing
        // that ran in the meantime demoted the record the same way.
        let manifest = fs::read_to_string(&record.manifest_path).unwrap();
        fs::write(
            &record.manifest_path,
            manifest.replace("\"running\"", "\"stopped\""),
        )
        .unwrap();
        fs::write(
            &record.engine_state_path,
            br#"{"status":"stopped","engine_pid":4242}"#,
        )
        .unwrap();
        finish_loss(&paths, "svc-lost", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("failed".to_owned(), "failed".to_owned()),
            "the record of a lost supervisor is the failure, whatever came before it"
        );
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&record.engine_state_path).unwrap()).unwrap();
        assert_eq!(
            state["engine_pid"], 4242,
            "only the status is replaced, the rest of the engine's state stays"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// A stop the operator asked for is not turned into a failure, and the record
    /// respects what finding the loss decided: the engine's own `stopped` is no
    /// evidence of a stop asked for, a stop that was asked for after the loss was
    /// found still is.
    #[test]
    fn a_lost_supervisor_does_not_overwrite_a_stop_that_was_asked_for() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-stop");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());

        // Asked for before the loss: nothing is written.
        let mut record = lost_supervisor_fixture(&paths, "svc-a", me.pid, "running", "running");
        record.stop_requested_unix_ms = Some(1_234);
        record.write().unwrap();
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-a", &record.engine_state_path, &me, &loss);
        finish_loss(&paths, "svc-a", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned())
        );
        // The line the host logs says so, from the decision the record was left on.
        assert_eq!(*loss.stop_asked.lock().unwrap(), Some(true));
        assert!(
            supervisor_lost_message("svc-a", true).contains("no failure is recorded"),
            "the log line claims what the state above shows"
        );
        assert!(
            !supervisor_lost_message("svc-a", false).contains("no failure"),
            "a loss that is recorded is not logged as one that is not"
        );

        // Asked for by the engine's own state (`stopping`): the same.
        let record = lost_supervisor_fixture(&paths, "svc-b", me.pid, "running", "stopping");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-b", &record.engine_state_path, &me, &loss);
        finish_loss(&paths, "svc-b", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "stopping".to_owned())
        );

        // Asked for between finding the loss and recording it: the record is left
        // as the stop has it.
        let mut record = lost_supervisor_fixture(&paths, "svc-c", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-c", &record.engine_state_path, &me, &loss);
        record.status = "stopped".to_owned();
        record.stop_requested_unix_ms = Some(1_234);
        record.write().unwrap();
        finish_loss(&paths, "svc-c", &record.engine_state_path, &me, &loss);
        assert_eq!(
            rocm_core::ManagedServiceRecord::read_manifest(&paths, "svc-c")
                .unwrap()
                .status,
            "stopped",
            "a stop asked for after the loss was found is not overwritten"
        );

        // Never found, never recorded.
        let record = lost_supervisor_fixture(&paths, "svc-d", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        finish_loss(&paths, "svc-d", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned())
        );
        let _ = fs::remove_dir_all(root);
    }

    /// A record that names another supervisor belongs to a newer launch of the
    /// service, which a host that is ending must not write over; one that names
    /// the lost supervisor does, with or without a start-time to tell them apart.
    #[test]
    fn a_lost_supervisor_does_not_write_over_a_newer_launch() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-newer");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let record_for = |service_id: &str, recorded: u32| {
            let record =
                lost_supervisor_fixture(&paths, service_id, recorded, "running", "running");
            let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
            find_loss(&paths, service_id, &record.engine_state_path, &me, &loss);
            finish_loss(&paths, service_id, &record.engine_state_path, &me, &loss);
            statuses_of(&record, &paths)
        };

        // The record's supervisor is another process: a newer launch.
        let other_pid = if me.pid == 1 { 2 } else { 1 };
        assert_eq!(
            record_for("svc-newer", other_pid),
            ("running".to_owned(), "running".to_owned()),
            "a record naming another supervisor is left as it is"
        );
        // The same PID with another start-time is another process too.
        let mut record =
            lost_supervisor_fixture(&paths, "svc-reused", me.pid, "running", "running");
        record.supervisor_start_ticks = me.start_ticks.map(|ticks| ticks + 1);
        record.write().unwrap();
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-reused", &record.engine_state_path, &me, &loss);
        finish_loss(&paths, "svc-reused", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned()),
            "the same PID with another start-time is a recycled PID, not this launch"
        );
        // The lost supervisor's own record is written.
        assert_eq!(
            record_for("svc-own", me.pid),
            ("failed".to_owned(), "failed".to_owned())
        );
        let _ = fs::remove_dir_all(root);
    }

    /// With no record to read, the engine's state file is still marked, so the loss
    /// is not forgotten where only the engine's own file survives.
    #[test]
    fn a_lost_supervisor_with_no_readable_record_still_marks_the_engine_state() {
        use rocm_core::supervisor_watch::LossPhase;

        let (root, _paths) = test_paths("engine-ipc-supervisor-lost-norecord");
        let state_path = root.join("engine-state.json");
        fs::create_dir_all(&root).unwrap();
        fs::write(&state_path, br#"{"status":"running"}"#).unwrap();
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        for phase in [LossPhase::Detected, LossPhase::Finished] {
            record_supervisor_lost_in(None, "svc-none", &state_path, &me, phase, &loss);
        }
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        assert_eq!(state["status"], "failed");
        let _ = fs::remove_dir_all(root);
    }

    /// A writer that holds the engine state's lock and stalls does not hold the
    /// host up: the record is given up on after the bound, and the call returns.
    #[test]
    fn a_lost_supervisor_does_not_wait_on_a_state_lock_that_stays_held() {
        use rocm_core::supervisor_watch::LossPhase;

        let (root, _paths) = test_paths("engine-ipc-supervisor-lost-lock");
        let state_path = root.join("engine-state.json");
        fs::create_dir_all(&root).unwrap();
        fs::write(&state_path, br#"{"status":"running"}"#).unwrap();
        let holder =
            rocm_core::FileLock::acquire(rocm_core::json_state_lock_path(&state_path)).unwrap();
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);

        let started = Instant::now();
        for phase in [LossPhase::Detected, LossPhase::Finished] {
            record_supervisor_lost_in(None, "svc-lock", &state_path, &me, phase, &loss);
        }
        let waited = started.elapsed();
        drop(holder);

        assert!(
            waited < Duration::from_secs(5),
            "the record waited on a lock that never came free: {waited:?}"
        );
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&state_path).unwrap()).unwrap();
        assert_eq!(
            state["status"], "running",
            "nothing was written without the lock"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// The engine's state file is the previous launch's until the engine replaces
    /// it, and a `stopped` it still holds from then is not a request to stop this
    /// launch: the loss is recorded. The same status written since the host started
    /// is the engine's own report of a stop, and is left.
    #[test]
    fn a_stop_the_state_file_holds_from_before_this_launch_is_not_a_stop_of_it() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-stale");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());

        let stale = lost_supervisor_fixture(&paths, "svc-stale", me.pid, "running", "stopped");
        let started_later = SupervisorLoss::since(SystemTime::now() + Duration::from_hours(1));
        find_loss(
            &paths,
            "svc-stale",
            &stale.engine_state_path,
            &me,
            &started_later,
        );
        finish_loss(
            &paths,
            "svc-stale",
            &stale.engine_state_path,
            &me,
            &started_later,
        );
        assert_eq!(
            statuses_of(&stale, &paths),
            ("failed".to_owned(), "failed".to_owned()),
            "a `stopped` written before this host started says nothing about this launch"
        );

        let fresh = lost_supervisor_fixture(&paths, "svc-fresh", me.pid, "running", "stopped");
        let started_earlier = SupervisorLoss::since(SystemTime::now() - Duration::from_hours(1));
        find_loss(
            &paths,
            "svc-fresh",
            &fresh.engine_state_path,
            &me,
            &started_earlier,
        );
        finish_loss(
            &paths,
            "svc-fresh",
            &fresh.engine_state_path,
            &me,
            &started_earlier,
        );
        assert_eq!(
            statuses_of(&fresh, &paths),
            ("running".to_owned(), "stopped".to_owned()),
            "a `stopped` written since this host started is the engine's own stop"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// A stop the record shows as confirmed (`settled_stop_unix_ms`) is a stop that
    /// was asked for, as it is for the record itself: both ask the one question.
    #[test]
    fn a_confirmed_stop_in_the_record_is_a_stop_that_was_asked_for() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-settled");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let mut record =
            lost_supervisor_fixture(&paths, "svc-settled", me.pid, "running", "running");
        record.settled_stop_unix_ms = Some(77);
        record.write().unwrap();
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-settled", &record.engine_state_path, &me, &loss);
        assert_eq!(*loss.stop_asked.lock().unwrap(), Some(true));
        finish_loss(&paths, "svc-settled", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned())
        );
        let _ = fs::remove_dir_all(root);
    }

    /// The record is written under the managed launch lock, and the host does not
    /// wait on it for longer than the bound: a launch that holds it does not hold
    /// the host up, and nothing is written without it.
    #[test]
    fn a_lost_supervisor_does_not_wait_on_a_launch_lock_that_stays_held() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-launch-lock");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let record = lost_supervisor_fixture(&paths, "svc-busy", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-busy", &record.engine_state_path, &me, &loss);
        let holder = rocm_core::FileLock::acquire(paths.managed_launch_lock_path()).unwrap();

        let started = Instant::now();
        finish_loss(&paths, "svc-busy", &record.engine_state_path, &me, &loss);
        let waited = started.elapsed();
        assert_eq!(
            statuses_of(&record, &paths),
            ("running".to_owned(), "running".to_owned()),
            "nothing was written without the launch lock"
        );
        drop(holder);

        assert!(
            waited >= LOSS_RECORD_LOCK_WAIT && waited < Duration::from_secs(5),
            "the record waited for the lock for the bound and no longer: {waited:?}"
        );
        finish_loss(&paths, "svc-busy", &record.engine_state_path, &me, &loss);
        assert_eq!(
            statuses_of(&record, &paths),
            ("failed".to_owned(), "failed".to_owned()),
            "with the lock free the record is written"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// A service that was removed has no record to mark, and the engine's own file
    /// is not written either: that would put a file back under a directory the
    /// removal cleared.
    #[test]
    fn a_lost_supervisor_does_not_recreate_a_removed_service() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-removed");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let record = lost_supervisor_fixture(&paths, "svc-gone", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(&paths, "svc-gone", &record.engine_state_path, &me, &loss);
        fs::remove_file(&record.manifest_path).unwrap();

        finish_loss(&paths, "svc-gone", &record.engine_state_path, &me, &loss);
        assert!(!record.manifest_path.exists(), "the record was put back");
        let state: serde_json::Value =
            serde_json::from_slice(&fs::read(&record.engine_state_path).unwrap()).unwrap();
        assert_eq!(state["status"], "running", "the engine's file was written");
        let _ = fs::remove_dir_all(root);
    }

    /// A record that cannot be read is not evidence that the lost supervisor still
    /// owns the launch: it may be a newer launch's, so neither the record nor the
    /// engine's file is written, and the host says why.
    #[test]
    fn a_lost_supervisor_does_not_write_when_its_record_cannot_be_read() {
        let (root, paths) = test_paths("engine-ipc-supervisor-lost-unreadable");
        let me = rocm_core::ProcessIdentity::capture(std::process::id());
        let engine_status = |record: &rocm_core::ManagedServiceRecord| {
            engine_state_status(&record.engine_state_path).unwrap_or_default()
        };

        // A record that does not parse.
        let corrupt = lost_supervisor_fixture(&paths, "svc-corrupt", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(
            &paths,
            "svc-corrupt",
            &corrupt.engine_state_path,
            &me,
            &loss,
        );
        fs::write(&corrupt.manifest_path, b"{ not a record").unwrap();
        finish_loss(
            &paths,
            "svc-corrupt",
            &corrupt.engine_state_path,
            &me,
            &loss,
        );
        assert_eq!(engine_status(&corrupt), "running", "corrupt record");
        assert_eq!(fs::read(&corrupt.manifest_path).unwrap(), b"{ not a record");

        // A record that exists but cannot be read as a file.
        let unreadable =
            lost_supervisor_fixture(&paths, "svc-unreadable", me.pid, "running", "running");
        let loss = SupervisorLoss::since(SystemTime::UNIX_EPOCH);
        find_loss(
            &paths,
            "svc-unreadable",
            &unreadable.engine_state_path,
            &me,
            &loss,
        );
        fs::remove_file(&unreadable.manifest_path).unwrap();
        fs::create_dir(&unreadable.manifest_path).unwrap();
        finish_loss(
            &paths,
            "svc-unreadable",
            &unreadable.engine_state_path,
            &me,
            &loss,
        );
        assert_eq!(engine_status(&unreadable), "running", "unreadable record");
        let _ = fs::remove_dir_all(root);
    }

    /// Every engine whose server is a process under the host follows its
    /// supervisor; AIM's server is a container that ending the host would leave
    /// running, so it keeps its own lifecycle.
    #[test]
    fn only_an_engine_whose_server_is_under_the_host_follows_its_supervisor() {
        assert!(engine_follows_its_supervisor("vllm"));
        assert!(engine_follows_its_supervisor("lemonade"));
        assert!(!engine_follows_its_supervisor("aim"));
    }

    /// The `unknown` filter, which nothing else can reach: its caller is an RPC
    /// to a live engine, so in default CI it never runs and deleting it stays
    /// green.
    #[test]
    fn a_device_the_engine_does_not_know_is_not_reported_as_one() {
        for nothing in ["unknown", "", "   "] {
            assert_eq!(
                device_worth_reporting(nothing.to_owned()),
                None,
                "`{nothing}` is the engine saying it has no answer yet, and a \
                 `device:` row would claim otherwise"
            );
        }
        for device in ["rocm gpu 0", "vulkan (AMD Radeon Graphics)"] {
            assert_eq!(
                device_worth_reporting(device.to_owned()),
                Some(device.to_owned())
            );
        }
    }

    /// `rocm` must actually ASK for the withholding, not merely be able to.
    ///
    /// The protocol crate's own test proves the flag causes the clearing; this
    /// is the other half of the chain, and without it flipping the value here
    /// to `false` would re-open the leak with every test still green. Asserted
    /// on `stdio_options` rather than on a built `Command` because
    /// `engine_stdio_command` is private to the protocol crate.
    #[test]
    fn every_external_plugin_spawn_asks_to_withhold_the_endpoint_key_file() {
        for stream_progress in [false, true] {
            let options = stdio_options(None, None, stream_progress);
            assert!(
                options.withhold_inherited_key_file,
                "an engine plugin is a third-party binary: `rocm` must withhold \
                 an inherited key-file path from it, whatever else this request \
                 asks for"
            );
            assert!(
                options.endpoint_key_file.is_none(),
                "and it must never hand one over either"
            );
        }
    }

    /// The endpoint key file reaches a built-in engine through the process
    /// environment, and is gone again afterwards.
    ///
    /// Both halves matter and neither was covered. Without the variable a
    /// `--require-api-key` service's own `/v1/models` probe answers 401, the
    /// engine reports the service as unlisted, and the `device:` row silently
    /// vanishes for exactly the protected services. Without the restore, one
    /// service's key would leak into the next service's probe in the same
    /// `rocm services list` — `with_scoped_builtin_engine_env` mutates
    /// process-wide state, which is why the probes are serialized in the first
    /// place.
    #[test]
    fn the_endpoint_key_file_is_scoped_to_one_builtin_engine_call() {
        let key = rocm_engine_protocol::ENDPOINT_API_KEY_FILE_ENV;
        // SAFETY-adjacent: the scoped setter takes the same process-wide lock
        // this test observes through, so no other engine call can interleave.
        let before = std::env::var_os(key);
        let seen = with_scoped_builtin_engine_env(
            None,
            None,
            Some(Path::new("/tmp/rocm-e2e-endpoint-key")),
            || std::env::var_os(key),
        );
        assert_eq!(
            seen.as_deref(),
            Some(std::ffi::OsStr::new("/tmp/rocm-e2e-endpoint-key")),
            "the engine must be able to read the key file path it was given"
        );
        assert_eq!(
            std::env::var_os(key),
            before,
            "the key must not outlive the call it was scoped to"
        );

        // And nothing is set when no key file was supplied: a loopback service
        // has none, and inventing one would point the engine at a file that
        // does not exist.
        assert_eq!(
            with_scoped_builtin_engine_env(None, None, None, || std::env::var_os(key)),
            before
        );
    }

    /// Every service inside the budget is probed and reported.
    #[test]
    fn service_device_probes_run_while_the_budget_holds() {
        let mut probed = Vec::new();
        let devices = collect_service_devices(
            [("svc-a", "lemonade"), ("svc-b", "vllm")],
            || Duration::ZERO,
            |service_id, engine| {
                probed.push(service_id.to_owned());
                Some(format!("{engine}-device"))
            },
        );

        assert_eq!(probed, ["svc-a", "svc-b"]);
        assert_eq!(
            devices.get("svc-a").map(String::as_str),
            Some("lemonade-device")
        );
        assert_eq!(
            devices.get("svc-b").map(String::as_str),
            Some("vllm-device")
        );
    }

    /// Once [`SERVICE_DEVICE_PROBE_BUDGET`] is spent the remaining services are
    /// *not probed at all*, and what was already learned is still rendered.
    ///
    /// This is the branch that keeps `rocm services list` — and the chat
    /// `services` tool, which renders through the same
    /// `render_services_text` — from scaling its wall time with the number of
    /// services. Dropping the later rows is only half of it; the point is to
    /// stop paying for them, so the probe counter below is the real assertion.
    /// Asserting it against the live clock and live engines would mean a test
    /// that waits out ten real seconds, which is why the loop takes both
    /// injected.
    #[test]
    fn service_device_probes_stop_once_the_budget_is_exhausted() {
        let mut probed = Vec::new();
        // Inside the budget for the first service, over it from then on.
        let mut tick = 0;
        let devices = collect_service_devices(
            [
                ("svc-fast", "lemonade"),
                ("svc-hung", "vllm"),
                ("svc-never-reached", "aim"),
            ],
            || {
                tick += 1;
                if tick <= 1 {
                    Duration::ZERO
                } else {
                    SERVICE_DEVICE_PROBE_BUDGET
                }
            },
            |service_id, _engine| {
                probed.push(service_id.to_owned());
                Some("rocm gpu 0".to_owned())
            },
        );

        assert_eq!(
            probed,
            ["svc-fast"],
            "the budget must stop further probing, not merely hide its results"
        );
        assert_eq!(
            devices.get("svc-fast").map(String::as_str),
            Some("rocm gpu 0"),
            "what was learned before the budget ran out is still reported"
        );
        assert!(
            !devices.contains_key("svc-hung") && !devices.contains_key("svc-never-reached"),
            "an unprobed service must get no `device:` row: {devices:?}"
        );
    }

    /// The serve summary asks again when the first answer is `None`: the
    /// engine can be seconds from verifying its own inference probe, which is
    /// the `device: "unknown"` window `engines/lemonade` has right after a
    /// launch reports ready.
    #[test]
    fn the_serve_summary_probe_waits_for_a_device_that_is_not_ready_yet() {
        let mut attempts = 0;
        let mut waited = Duration::ZERO;
        let device = retry_service_device(
            || Duration::ZERO,
            || {
                attempts += 1;
                (attempts > 2).then(|| "vulkan gpu 0".to_owned())
            },
            |interval| waited += interval,
        );

        assert_eq!(device.as_deref(), Some("vulkan gpu 0"));
        assert_eq!(attempts, 3);
        assert_eq!(
            waited,
            SERVE_DEVICE_PROBE_INTERVAL * 2,
            "the retries must pace themselves rather than spin"
        );
    }

    /// And it gives up. A lemonade service whose weights are still loading can
    /// stay `unknown` for minutes; the summary prints no `device:` row rather
    /// than holding the terminal, which is why the row is documented as
    /// optional.
    #[test]
    fn the_serve_summary_probe_gives_up_within_its_budget() {
        let mut attempts = 0;
        // Inside the budget for the first attempt, past it from then on.
        let mut tick = 0;
        let device = retry_service_device(
            || {
                tick += 1;
                if tick <= 1 {
                    Duration::ZERO
                } else {
                    SERVE_DEVICE_PROBE_BUDGET
                }
            },
            || {
                attempts += 1;
                None
            },
            |_| {},
        );

        assert_eq!(device, None);
        assert_eq!(
            attempts, 2,
            "the budget must end the retries, not merely discard their results"
        );
    }

    /// A service whose engine cannot answer costs its own probe and nothing
    /// more: it is skipped, and the services after it are still probed.
    #[test]
    fn a_service_whose_probe_fails_does_not_suppress_the_rest() {
        let devices = collect_service_devices(
            [("svc-quiet", "lemonade"), ("svc-ok", "vllm")],
            || Duration::ZERO,
            |service_id, _engine| (service_id == "svc-ok").then(|| "rocm gpu 1".to_owned()),
        );

        assert!(!devices.contains_key("svc-quiet"), "{devices:?}");
        assert_eq!(
            devices.get("svc-ok").map(String::as_str),
            Some("rocm gpu 1")
        );
    }

    /// Every engine built into this binary holds the engine protocol contract on
    /// both of its paths: the decoded request `rocm` hands it in-process, and
    /// `answer_builtin_engine_stdio`, the function `rocm __engine-stdio <engine>`
    /// (which `rocmd` runs) answers request text with. The verb's own stdin
    /// reading is not run here; e2e engine-ipc-08 to -12 cover it, for `vllm`
    /// only. A refusal reaches the caller through the same
    /// `decode_engine_response` as a child's answer, naming the engine's code.
    #[test]
    fn every_built_in_engine_holds_the_protocol_contract() {
        assert!(!builtin_engine_available("not-an-engine"));
        assert!(
            builtin_engine_request(
                "not-an-engine",
                &EngineRequestEnvelope::new(EngineMethod::Capabilities, serde_json::json!({}))
            )
            .is_none()
        );
        for engine in crate::cli::SUPPORTED_ENGINES {
            assert!(builtin_engine_available(engine), "{engine}");
            let handle = builtin_engine_handler(engine).expect("built in");
            rocm_engine_protocol::engine_contract::assert_engine_holds_protocol_contract(
                engine,
                |text| answer_builtin_engine_stdio(handle, text),
                |envelope| builtin_engine_request(engine, &envelope).expect("built in"),
            );
            let mut request = EngineRequestEnvelope::new(EngineMethod::Stop, serde_json::json!({}));
            request.protocol_version = Some("9.0.0".to_owned());
            let refusal = builtin_engine_request(engine, &request).expect("built in");
            assert_eq!(
                decode_engine_response::<serde_json::Value>(refusal)
                    .unwrap_err()
                    .to_string(),
                format!(
                    "incompatible_protocol: this engine speaks engine protocol \
                     {}; the request was made for protocol 9.0.0, which \
                     it cannot serve",
                    rocm_engine_protocol::ENGINE_PROTOCOL_VERSION
                ),
                "{engine}"
            );
        }
    }

    /// Each built-in engine id reaches that engine's own handler: its
    /// capabilities answer is the one the engine crate itself gives, and the
    /// three engines' answers differ, so a swapped mapping shows.
    #[test]
    fn each_built_in_engine_id_reaches_its_own_engine() {
        let capabilities =
            || EngineRequestEnvelope::new(EngineMethod::Capabilities, serde_json::json!({}));
        let own: [(&str, BuiltinEngineHandler); 3] = [
            ("lemonade", rocm_engine_lemonade::builtin_handle_envelope),
            ("vllm", rocm_engine_vllm::builtin_handle_envelope),
            ("aim", rocm_engine_aim::builtin_handle_envelope),
        ];
        let mut answers = Vec::new();
        for (engine, handle) in own {
            let mapped = builtin_engine_handler(engine).expect("built in");
            let expected = handle(capabilities()).data;
            assert_eq!(mapped(capabilities()).data, expected, "{engine}");
            answers.push(expected);
        }
        assert_ne!(answers[0], answers[1]);
        assert_ne!(answers[1], answers[2]);
        assert_ne!(answers[0], answers[2]);
    }

    #[test]
    fn engine_plugin_discovery_finds_runtime_binary() -> Result<()> {
        let (root, paths) = test_paths("engine-plugin");
        let plugin_dir = paths.primary_engine_plugin_dir();
        fs::create_dir_all(&plugin_dir)?;
        let plugin_path = plugin_dir.join(
            rocm_engine_protocol::platform_engine_plugin_binary_name("vllm"),
        );
        fs::write(&plugin_path, "plugin")?;

        let discovered = find_engine_plugin_binary("vllm", engine_plugin_dirs(&paths))?;
        let _ = fs::remove_dir_all(root);

        assert_eq!(discovered, Some(plugin_path));
        Ok(())
    }

    #[test]
    fn engine_plugin_discovery_prefers_primary_plugin_dir() -> Result<()> {
        let (root, paths) = test_paths("engine-plugin-precedence");
        let primary_dir = paths.primary_engine_plugin_dir();
        let compatibility_dir = paths.data_dir.join("engines");
        fs::create_dir_all(&primary_dir)?;
        fs::create_dir_all(&compatibility_dir)?;
        let name = rocm_engine_protocol::platform_engine_plugin_binary_name("vllm");
        let primary_path = primary_dir.join(&name);
        fs::write(&primary_path, "primary")?;
        fs::write(compatibility_dir.join(&name), "compatibility")?;

        let discovered = find_engine_plugin_binary("vllm", engine_plugin_dirs(&paths))?;
        let _ = fs::remove_dir_all(root);

        assert_eq!(discovered, Some(primary_path));
        Ok(())
    }

    // ---- What `rocm` asks of the shared stdio client. ----
    //
    // The conversation itself (framing, SIGPIPE guard, exit status and answer
    // handling) is the client's, tested in `rocm-engine-protocol`. These tests
    // run `rocm`'s entry point against a stand-in engine child and pin what
    // `rocm` chooses: the verb, the environment and the stderr handling. The
    // other caller's choices are pinned in `apps/rocmd/src/engine_ipc.rs`.

    #[test]
    fn rocm_asks_for_forwarded_stderr_and_no_endpoint_key() {
        let (root, paths) = crate::tests::test_paths("engine-ipc-options");
        let env_root = root.join("envs");

        let options = stdio_options(Some(&paths), Some(&env_root), true);
        assert_eq!(
            options.app_paths.map(|p| &p.data_dir),
            Some(&paths.data_dir)
        );
        assert_eq!(options.env_root, Some(env_root.as_path()));
        assert!(options.request_progress);
        // The terminal user watches an install through the child's stderr.
        assert!(options.forward_stderr);
        assert!(!options.note_failing_exit_after_answer);
        // No request `rocm` makes is about a running service's endpoint.
        assert_eq!(options.endpoint_key_file, None);

        let bare = stdio_options(None, None, false);
        assert!(bare.app_paths.is_none() && bare.env_root.is_none());
        assert!(!bare.request_progress);
        assert!(bare.forward_stderr);
        let _ = fs::remove_dir_all(root);
    }

    /// A test that panicked while holding the env lock must not take every
    /// later scoped request down with it.
    #[test]
    fn scoped_engine_env_recovers_a_poisoned_lock() {
        let lock = BUILTIN_ENGINE_ENV_LOCK.get_or_init(|| Mutex::new(()));
        let (root, paths) = crate::tests::test_paths("engine-ipc-poisoned-lock");
        let poisoner = std::thread::spawn(move || {
            let _guard = lock.lock();
            panic!("poison the engine env lock");
        });
        assert!(poisoner.join().is_err());
        assert!(lock.is_poisoned());

        // `None` for the endpoint key file: this branch added that parameter
        // after main wrote this test, and what the test is about is the
        // poisoned lock and the config dir, not a key file.
        let seen = with_scoped_builtin_engine_env(Some(&paths), None, None, || {
            std::env::var("ROCM_CLI_CONFIG_DIR").ok()
        });
        lock.clear_poison();
        let _ = fs::remove_dir_all(root);

        assert_eq!(seen.as_deref(), paths.config_dir.to_str());
    }

    #[cfg(unix)]
    mod stdio_child {
        use super::*;
        use rocm_engine_protocol::fake_engine::FakeEngine;
        use serde_json::{Value, json};
        use std::os::unix::process::ExitStatusExt as _;

        const STOPPED: &str = r#"{"ok":true,"data":{"stopped":true}}"#;

        fn envelope(method: EngineMethod, payload: serde_json::Value) -> EngineRequestEnvelope {
            EngineRequestEnvelope::new(method, payload)
        }

        fn stop_request() -> EngineRequestEnvelope {
            envelope(EngineMethod::Stop, json!({"service_id": "svc"}))
        }

        fn request(
            engine: &FakeEngine,
            paths: Option<&AppPaths>,
            env_root: Option<&Path>,
            stream_progress: bool,
        ) -> Result<Value> {
            engine_stdio_child_request::<Value>(
                engine.path(),
                paths,
                &stop_request(),
                env_root,
                stream_progress,
            )
        }

        /// Run `f` holding the lock that serialises every test that sets
        /// `ROCM_CLI_*` process-wide (`with_scoped_builtin_engine_env`), so that
        /// what a child inherits when `f` starts it and what [`ambient`] reads
        /// inside `f` come from the same instant.
        fn under_env_lock<R>(f: impl FnOnce() -> R) -> R {
            let lock = BUILTIN_ENGINE_ENV_LOCK.get_or_init(|| Mutex::new(()));
            let _guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            f()
        }

        fn ambient(key: &str) -> Option<String> {
            std::env::var(key).ok()
        }

        #[test]
        fn the_child_gets_the_stdio_verb_and_one_line_of_request() {
            let engine = FakeEngine::answering("rocm-framing", STOPPED, 0);
            let answer = request(&engine, None, None, false).unwrap();

            assert_eq!(answer, json!({"stopped": true}));
            assert_eq!(engine.argv(), ["stdio"]);
            assert_eq!(
                engine.stdin(),
                format!(
                    "{{\"protocol_version\":\"{}\",\"method\":\"stop\",\
                     \"payload\":{{\"service_id\":\"svc\"}}}}\n",
                    rocm_engine_protocol::ENGINE_PROTOCOL_VERSION
                )
            );
        }

        #[test]
        fn the_child_runs_on_the_callers_app_paths_when_given_them() {
            let (root, paths) = crate::tests::test_paths("engine-ipc-app-paths");
            let engine = FakeEngine::answering("rocm-app-paths", STOPPED, 0);
            request(&engine, Some(&paths), None, false).unwrap();
            let _ = fs::remove_dir_all(root);

            assert_eq!(
                engine.env("ROCM_CLI_CONFIG_DIR").as_deref(),
                paths.config_dir.to_str()
            );
            assert_eq!(
                engine.env("ROCM_CLI_DATA_DIR").as_deref(),
                paths.data_dir.to_str()
            );
            assert_eq!(
                engine.env("ROCM_CLI_CACHE_DIR").as_deref(),
                paths.cache_dir.to_str()
            );
        }

        #[test]
        fn the_child_inherits_the_callers_environment_when_no_app_paths_are_given() {
            const KEYS: [&str; 3] = [
                "ROCM_CLI_CONFIG_DIR",
                "ROCM_CLI_DATA_DIR",
                "ROCM_CLI_CACHE_DIR",
            ];
            let engine = FakeEngine::answering("rocm-no-app-paths", STOPPED, 0);
            let expected = under_env_lock(|| {
                request(&engine, None, None, false).unwrap();
                KEYS.map(ambient)
            });

            for (key, expected) in KEYS.into_iter().zip(expected) {
                assert_eq!(engine.env(key), expected, "{key}");
            }
        }

        /// The comparison of a child's inherited environment with the ambient one
        /// holds while another thread scopes `ROCM_CLI_*` process-wide, which
        /// other tests of this module do: the spawn and the read happen under the
        /// same lock. Without the lock the child can start while the variables
        /// are scoped and the read see them restored (or the other way round).
        #[test]
        fn the_inherited_environment_is_compared_at_the_instant_the_child_starts() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};

            let (root, paths) = crate::tests::test_paths("engine-ipc-env-race");
            let done = Arc::new(AtomicBool::new(false));
            let flipper = {
                let done = Arc::clone(&done);
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        with_scoped_builtin_engine_env(Some(&paths), None, None, || {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        });
                        // Outside the lock, so the test's own turn is not starved.
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                })
            };

            for round in 0..25 {
                let engine = FakeEngine::answering("rocm-env-race", STOPPED, 0);
                let expected = under_env_lock(|| {
                    request(&engine, None, None, false).unwrap();
                    ambient("ROCM_CLI_DATA_DIR")
                });
                assert_eq!(engine.env("ROCM_CLI_DATA_DIR"), expected, "round {round}");
            }

            done.store(true, Ordering::Relaxed);
            flipper.join().unwrap();
            let _ = fs::remove_dir_all(root);
        }

        #[test]
        fn an_env_root_reaches_the_child_as_the_engine_envs_root() {
            let engine = FakeEngine::answering("rocm-env-root", STOPPED, 0);
            let env_root = Path::new("/an/engine/envs/root");
            request(&engine, None, Some(env_root), false).unwrap();
            assert_eq!(
                engine.env("ROCM_CLI_ENGINE_ENVS_ROOT").as_deref(),
                Some("/an/engine/envs/root")
            );

            let without = FakeEngine::answering("rocm-no-env-root", STOPPED, 0);
            let expected = under_env_lock(|| {
                request(&without, None, None, false).unwrap();
                ambient("ROCM_CLI_ENGINE_ENVS_ROOT")
            });
            assert_eq!(without.env("ROCM_CLI_ENGINE_ENVS_ROOT"), expected);
        }

        #[test]
        fn progress_streaming_is_asked_for_only_when_the_caller_wants_it() {
            let streaming = FakeEngine::answering("rocm-progress-on", STOPPED, 0);
            request(&streaming, None, None, true).unwrap();
            assert_eq!(
                streaming.env("ROCM_ENGINE_PROGRESS_STDERR").as_deref(),
                Some("1")
            );

            let quiet = FakeEngine::answering("rocm-progress-off", STOPPED, 0);
            let expected = under_env_lock(|| {
                request(&quiet, None, None, false).unwrap();
                ambient("ROCM_ENGINE_PROGRESS_STDERR")
            });
            assert_eq!(quiet.env("ROCM_ENGINE_PROGRESS_STDERR"), expected);
        }

        #[test]
        fn the_endpoint_key_is_not_passed_to_the_child() {
            // `rocm`'s requests are not about a running service's endpoint (detect,
            // install, resolve-model, stop), so this client has no service to find
            // a key for. `rocmd`'s healthcheck is the call that threads one.
            let engine = FakeEngine::answering("rocm-no-key", STOPPED, 0);
            let key = rocm_engine_protocol::ENDPOINT_API_KEY_FILE_ENV;
            let expected = under_env_lock(|| {
                request(&engine, None, None, false).unwrap();
                ambient(key)
            });
            assert_eq!(engine.env(key), expected);
        }

        #[test]
        fn a_nonzero_exit_that_still_answered_is_decoded_not_discarded() {
            // The engine's own error envelope is the useful diagnostic, so an
            // answer on stdout wins over the exit status.
            let engine = FakeEngine::answering(
                "rocm-answers-then-fails",
                r#"{"ok":false,"error":{"code":"stop_failed","message":"it broke"}}"#,
                1,
            );
            let error = request(&engine, None, None, false).unwrap_err();
            assert_eq!(error.to_string(), "stop_failed: it broke");

            let engine = FakeEngine::answering("rocm-answers-then-exits-2", STOPPED, 2);
            assert_eq!(
                request(&engine, None, None, false).unwrap(),
                json!({"stopped": true})
            );
        }

        /// The write of a request to an engine that has already exited must come
        /// back as an error even where SIGPIPE is at its default action, which is
        /// how `main` runs `rocm`. Re-executes this test in a fresh process that
        /// installs `SIG_DFL` first (the test harness leaves SIGPIPE ignored, and
        /// changing it process-wide would race sibling tests).
        #[test]
        fn a_request_to_an_engine_that_already_exited_is_an_error_under_sig_dfl() {
            if std::env::var_os("ROCM_TEST_ENGINE_SIGPIPE_ARM").is_some() {
                crate::reset_sigpipe();
                let engine = FakeEngine::new("rocm-sigpipe", false, "exit 3");
                // Larger than a pipe buffer, so the write reaches the closed read end.
                let big = "x".repeat(1 << 20);
                let result = engine_stdio_child_request::<Value>(
                    engine.path(),
                    None,
                    &envelope(EngineMethod::Stop, json!({ "blob": big })),
                    None,
                    false,
                );
                let error = result.expect_err("the engine never answered");
                assert!(
                    format!("{error:#}").contains("failed to write engine request"),
                    "{error:#}"
                );
                return;
            }

            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "engine_ipc::tests::stdio_child::a_request_to_an_engine_that_already_exited_is_an_error_under_sig_dfl",
                    "--exact",
                    "--nocapture",
                ])
                .env("ROCM_TEST_ENGINE_SIGPIPE_ARM", "1")
                .status()
                .unwrap();
            assert_eq!(
                status.signal(),
                None,
                "SIGPIPE killed the process instead of surfacing as an error: {status:?}"
            );
            assert!(status.success(), "{status:?}");
        }
    }
}
