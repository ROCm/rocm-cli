// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use anyhow::{Context, Result, anyhow, bail};
use rocm_core::{AppPaths, DEFAULT_LOCAL_PORT, require_nonempty};
use rocm_engine_protocol::{
    DevicePolicy, ENGINE_RECIPE_CONTRACT_VERSION, EngineRecipeHint, GpuSelection, LaunchRequest,
    LaunchResponse, ResolveModelRequest, ResolveModelResponse, StopRequest, StopResponse,
};
use serde_json::json;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::time::{Duration, Instant};

use crate::runtime::{
    VllmRuntime, ensure_therock_compat_shims, runtime_bin_paths, runtime_has_discover_build,
    therock_library_path_entries, therock_library_path_entries_for_launch,
};
use crate::startup_diagnostics::{FatalLogWatch, fatal_startup_message, startup_log_context};
use crate::{ServeHttpRequest, engine_recipe_launch_args};

/// How long a stop waits for the server to actually exit after each signal
/// before reporting a timeout (or, under `force`, escalating to `SIGKILL`).
const STOP_GRACE: Duration = Duration::from_secs(10);
/// vLLM launches worker descendants that retain GPU allocations.
const STOP_SCOPE: rocm_core::KillScope = rocm_core::KillScope::Tree;
/// Default time to wait for vLLM to report readiness before giving up.
const DEFAULT_VLLM_READY_TIMEOUT: Duration = Duration::from_mins(5);

pub(crate) fn resolve_model_response(request: ResolveModelRequest) -> Result<ResolveModelResponse> {
    let device_policy = normalize_vllm_device_policy(request.device_policy)?;
    let engine_recipe = accepted_engine_recipe(request.engine_recipe)?;
    Ok(ResolveModelResponse {
        canonical_model_id: request.model_ref,
        served_model_id: None,
        task: "text-generation".to_owned(),
        source: "huggingface_or_local".to_owned(),
        revision: "main".to_owned(),
        loader: "vllm".to_owned(),
        trust_remote_code: false,
        chat_template_mode: "engine_default".to_owned(),
        dtype: "auto".to_owned(),
        device_policy,
        estimated_memory: "engine-reported".to_owned(),
        launch_defaults: json!({
            "endpoint_mode": "openai",
            "host": crate::DEFAULT_HOST,
            "port": DEFAULT_LOCAL_PORT
        }),
        engine_recipe,
        warnings: vec![
            "vLLM is treated as a ROCm GPU engine in rocm-cli; select another engine explicitly for CPU serving".to_owned(),
        ],
    })
}

fn accepted_engine_recipe(
    engine_recipe: Option<EngineRecipeHint>,
) -> Result<Option<EngineRecipeHint>> {
    if let Some(hint) = &engine_recipe {
        if hint.engine != crate::ENGINE_NAME {
            bail!(
                "engine_recipe target `{}` does not match adapter `{}`",
                hint.engine,
                crate::ENGINE_NAME
            );
        }
        if hint.contract_version != ENGINE_RECIPE_CONTRACT_VERSION {
            bail!(
                "engine_recipe contract `{}` is unsupported; expected `{}`",
                hint.contract_version,
                ENGINE_RECIPE_CONTRACT_VERSION
            );
        }
    }
    Ok(engine_recipe)
}

pub(crate) fn parse_engine_recipe_json(value: Option<String>) -> Result<Option<EngineRecipeHint>> {
    value
        .map(|text| {
            serde_json::from_str::<EngineRecipeHint>(&text)
                .context("failed to parse engine recipe JSON")
        })
        .transpose()
        .and_then(accepted_engine_recipe)
}

pub(crate) fn launch_service(request: LaunchRequest) -> Result<LaunchResponse> {
    let device_policy = normalize_vllm_device_policy(request.device_policy)?;
    let engine_recipe = accepted_engine_recipe(request.engine_recipe)?;
    let requested_gpu_indices =
        rocm_engine_protocol::launch_gpu_indices(request.gpu_selection.as_ref());
    let gpu_indices = resolve_serve_gpu_indices(&requested_gpu_indices)?;
    let runtime = crate::runtime::resolve_vllm_runtime(request.runtime_id.as_deref())?;
    let state_path = AppPaths::discover()?
        .engine_state_dir(crate::ENGINE_NAME)
        .join(format!("{}.json", request.service_id));
    let log_path = AppPaths::discover()?
        .engine_logs_dir(crate::ENGINE_NAME)
        .join(format!("{}.log", request.service_id));
    let serve_request = ServeHttpRequest {
        service_id: request.service_id.clone(),
        model_ref: request.model_ref.clone(),
        host: request.host.clone(),
        port: request.port,
        device_policy,
        gpu_indices,
        runtime_id: request.runtime_id.clone(),
        env_id: request.env_id.clone(),
        state_path: state_path.clone(),
        log_path: Some(log_path.clone()),
        engine_recipe,
    };
    let child = spawn_vllm_server(&serve_request, &runtime, Some(&log_path))?;
    let pid = child.id();
    crate::state::write_running_state(&serve_request, &runtime, pid)?;
    Ok(LaunchResponse {
        service_id: request.service_id,
        pid,
        endpoint_url: crate::state::endpoint_url(&request.host, request.port),
        log_path: log_path.display().to_string(),
        state_path: state_path.display().to_string(),
    })
}

/// Tear down a server that never became ready: stop its process tree, reap it,
/// and record the service as `failed`. A state file that cannot be written is
/// reported on stderr rather than returned, so the readiness failure stays the
/// error the caller reports.
///
/// A server still held unreaped is stopped with [`stop_spawned_server`] and
/// [`STOP_GRACE`]. When that stop is not confirmed, the reason is written to
/// stderr and the server is killed (`SIGKILL`): this process owns it and has not
/// reaped it, so its PID cannot belong to anyone else. That kill is what bounds
/// the wait after an `Unverified` stop, which signals nothing. The wait that
/// follows is therefore bounded on every path but one: a server that survives
/// `SIGKILL`, such as one in uninterruptible sleep in the kernel, is waited on
/// until it leaves that state. A process under a server whose stop was not
/// confirmed is not reached by the kill.
///
/// The readiness poll may already have reaped the server, because it exited
/// before becoming ready. Its PID may then belong to an unrelated process, so
/// nothing is signalled, and any worker it left running is not reached either:
/// a reaped process can no longer be walked for its children.
fn fail_unready_server(child: &mut std::process::Child, state_path: &Path) {
    fail_unready_server_with(child, state_path, |pid| {
        stop_spawned_server(pid, STOP_GRACE)
    });
}

/// [`fail_unready_server`] with the stop supplied by the caller, so a test can
/// drive an outcome a real process cannot be made to produce on demand.
fn fail_unready_server_with(
    child: &mut std::process::Child,
    state_path: &Path,
    stop: impl FnOnce(u32) -> rocm_core::TerminationOutcome,
) {
    let already_reaped = matches!(child.try_wait(), Ok(Some(_)));
    if !already_reaped {
        let outcome = stop(child.id());
        if let Some(reason) = outcome.unconfirmed_reason() {
            eprintln!(
                "Warning: process {} was not confirmed stopped: {reason}. Killing it; processes under it are not reached by that kill.",
                child.id()
            );
            let _ = child.kill();
        }
    }
    let _ = child.wait();
    if let Err(error) = crate::state::write_terminal_state(state_path, "failed") {
        eprintln!(
            "Warning: could not record the vLLM service as failed in {}: {error:#}",
            state_path.display()
        );
    }
}

/// Force-stop the server tree this process spawned and still holds as an
/// unreaped child.
///
/// `SIGTERM` to the whole tree, then `SIGKILL` for whatever outlives `grace`, so
/// the call returns within about twice `grace`. That alone does not bound a
/// following `child.wait()`: an `Unverified` outcome means nothing was signalled,
/// and a server that survives `SIGKILL` outlives the stop (`TimedOut`), so the
/// caller handles both ([`fail_unready_server_with`]). The identity is captured
/// here, which is safe only while the caller holds the unreaped child: until it
/// is reaped its PID cannot be reused. [`fail_unready_server_with`] checks
/// that before calling it.
fn stop_spawned_server(pid: u32, grace: Duration) -> rocm_core::TerminationOutcome {
    rocm_core::terminate_verified(
        &rocm_core::ProcessIdentity::capture(pid),
        STOP_SCOPE,
        grace,
        true,
    )
}

/// The memory reservation a launch started from `engine_recipe` carries, which is
/// what [`wait_for_vllm_ready`]'s failure advice is about. Read from the same
/// `required_flags` [`vllm_serve_args`] puts on the command line.
fn launch_reservation(
    engine_recipe: Option<&EngineRecipeHint>,
) -> rocm_core::VllmMemoryReservation {
    rocm_core::VllmMemoryReservation::from_launch_flags(
        engine_recipe.map_or(&[][..], |recipe| recipe.required_flags.as_slice()),
    )
}

pub(crate) fn serve_http(mut request: ServeHttpRequest) -> Result<()> {
    request.gpu_indices = resolve_serve_gpu_indices(&request.gpu_indices)?;
    let runtime = crate::runtime::resolve_vllm_runtime(request.runtime_id.as_deref())?;
    let mut child = spawn_vllm_server(&request, &runtime, request.log_path.as_deref())?;
    crate::state::write_running_state(&request, &runtime, child.id())?;

    // Wait for the server to become ready, with comprehensive error logging
    if let Err(e) = wait_for_vllm_ready(
        &mut child,
        &request.host,
        request.port,
        &request.model_ref,
        vllm_ready_timeout(),
        request.log_path.as_deref(),
        // What this launch was given, read off the recipe it was started with, so
        // an out-of-memory failure is advised on that and not on vLLM's default.
        launch_reservation(request.engine_recipe.as_ref()),
    ) {
        // Terminate the whole vLLM process tree so the EngineCore worker (which
        // holds the GPU allocation) does not survive and leak device memory, and
        // escalate so a server ignoring SIGTERM is killed rather than waited on.
        // The teardown still blocks on a server that survives SIGKILL, such as
        // one in uninterruptible sleep in the kernel. A server that already
        // exited is not signalled; see `fail_unready_server`.
        fail_unready_server(&mut child, &request.state_path);
        return Err(e);
    }

    let status =
        wait_for_ready_server_to_end(&mut child, &request.state_path, request.log_path.as_deref())?;
    if status.success() {
        Ok(())
    } else {
        std::process::exit(status.code().unwrap_or(rocm_core::exit_code::INTERNAL));
    }
}

/// Sends the server's output to the service log, starting the log over and
/// through an append-mode handle (`rocm_core::start_service_log`).
///
/// The handle the server writes through has to append: the CLI and the daemon
/// append a line to this log when they stop the service, while the server is
/// still writing, and a handle with its own offset would write over that line.
fn attach_service_log(command: &mut ProcessCommand, log_path: &Path) -> Result<()> {
    let log = rocm_core::start_service_log(log_path)
        .with_context(|| format!("failed to start {}", log_path.display()))?;
    command.stdout(Stdio::from(
        log.try_clone().context("failed to clone log handle")?,
    ));
    command.stderr(Stdio::from(log));
    Ok(())
}

/// What `serve_http` does once the server has reported ready: wait for it to
/// end, write how it ended to the service log ([`note_ready_server_exit`]), and
/// record the terminal state, `stopped` for a clean exit and `failed` otherwise.
fn wait_for_ready_server_to_end(
    child: &mut std::process::Child,
    state_path: &Path,
    log_path: Option<&Path>,
) -> Result<std::process::ExitStatus> {
    let ready_at = Instant::now();
    let server_pid = child.id();
    let status = child.wait().context("failed waiting for vLLM server")?;
    note_ready_server_exit(log_path, server_pid, ready_at.elapsed(), status);
    crate::state::write_terminal_state(
        state_path,
        if status.success() {
            "stopped"
        } else {
            "failed"
        },
    )?;
    Ok(status)
}

/// The line the service log gets when the server this process spawned ends
/// after it reported ready: its PID, how long after ready it ended, and how,
/// as the platform words it (`signal: 9 (SIGKILL)`, `exit status: 1`).
///
/// The service state records only `stopped` or `failed`, and the log held only
/// what vLLM itself printed before it went. A server killed from outside (the
/// out-of-memory killer sends `SIGKILL`) prints nothing, so without this line
/// it cannot be told from one that crashed or was stopped.
fn ready_server_exit_note(
    pid: u32,
    after_ready: Duration,
    status: std::process::ExitStatus,
) -> String {
    format!(
        "rocm: vLLM server (pid {pid}) ended {}s after it reported ready: {status}",
        after_ready.as_secs()
    )
}

/// Appends [`ready_server_exit_note`] to the service log, when there is one.
///
/// Written through the log path, not to this process's stderr: the stderr
/// attach is what `record_engine_serve_http_failure` in `apps/rocm`'s
/// `engine_ipc.rs` calls "exactly what can be missing". There is a log path only
/// for a launch that passes `--log-path`, as `rocm serve` and `rocm services
/// restart` do; a server `rocmd` supervises has none, and writes no note. The
/// note is also written by the process that supervises the server, so a
/// supervisor that is itself killed writes nothing. Best-effort, through
/// [`rocm_core::append_to_service_log`]: a log that cannot be written to must not
/// change how the server's exit is recorded.
fn note_ready_server_exit(
    log_path: Option<&Path>,
    pid: u32,
    after_ready: Duration,
    status: std::process::ExitStatus,
) {
    if let Some(log_path) = log_path {
        rocm_core::append_to_service_log(
            log_path,
            &ready_server_exit_note(pid, after_ready, status),
        );
    }
}

fn spawn_vllm_server(
    request: &ServeHttpRequest,
    runtime: &VllmRuntime,
    log_path: Option<&Path>,
) -> Result<std::process::Child> {
    require_nonempty(&request.service_id, "service_id")?;
    require_nonempty(&request.model_ref, "model_ref")?;
    if !matches!(request.device_policy, DevicePolicy::GpuRequired) {
        bail!("vLLM launch requires ROCm GPU execution; no CPU fallback is used");
    }

    // Before the host-library checks below: a torch that cannot import because a
    // library is missing reports nothing here, so those checks still give their
    // own guidance, and a wheel that does not match its torch is named first. The
    // gate probes with the launch's loader path, so it runs the shim step (which
    // is idempotent) here, and a check below that then refuses the launch has
    // already run it.
    require_importable_extensions(runtime)?;

    // Fail fast when the OpenMPI runtime is missing. vLLM's ROCm torch wheel
    // dlopen()s the OpenMPI libraries during `import torch`; without them the
    // process dies with the cryptic `libmpi_cxx.so.40: cannot open shared object
    // file` error from deep inside torch. Surface a clear, actionable message
    // here instead so the user knows exactly what to install.
    if !cfg!(windows) && !rocm_core::openmpi::detect_openmpi().present {
        bail!(
            "vLLM requires the OpenMPI runtime (libmpi.so / libmpi_cxx.so and mpirun), which was not found; \
without it `import torch` fails with `libmpi_cxx.so.40: cannot open shared object file`. \
{}, then retry.",
            rocm_core::openmpi::install_hint()
                .or("run `rocm engines install vllm --yes` to install it automatically")
        );
    }

    // Fail fast when the libatomic runtime is missing. PyTorch's ROCm wheel links
    // `libatomic.so.1`, so `import torch` dies with `libatomic.so.1: cannot open
    // shared object file` on minimal hosts (notably RHEL UBI, which ships only
    // GCC's libatomic.so linker script). Unlike libnuma it is not bundled by the
    // ROCm SDK, so it must be installed from the system package manager.
    if !cfg!(windows) && !rocm_core::openmpi::libatomic_present() {
        bail!(
            "vLLM requires the libatomic runtime (libatomic.so.1), which was not found; \
without it `import torch` fails with `libatomic.so.1: cannot open shared object file`. \
{}, then retry.",
            rocm_core::openmpi::libatomic_install_hint()
                .or("run `rocm engines install vllm --yes` to install it automatically")
        );
    }

    // Fail fast when the real numactl runtime is missing. PyTorch's `libc10.so`
    // binds `libnuma.so.1`'s `libnuma_1.2` symbol version. The ROCm SDK bundles
    // numa only under a renamed soname with rewritten symbol versions, so it
    // cannot satisfy that binding and `import torch` dies with
    // `libnuma.so.1: ... version 'libnuma_1.2' not found`. The upstream numactl
    // runtime must be installed from the system package manager.
    if !cfg!(windows) && !rocm_core::openmpi::libnuma_present() {
        bail!(
            "vLLM requires the system numactl runtime (libnuma.so.1 with the libnuma_1.2 symbols), which was not found; \
the ROCm SDK's bundled numa uses renamed symbol versions and cannot satisfy it, so `import torch` fails with \
`libnuma.so.1: version 'libnuma_1.2' not found`. \
{}, then retry.",
            rocm_core::openmpi::libnuma_install_hint()
                .or("run `rocm engines install vllm --yes` to install it automatically")
        );
    }

    if let Some(parent) = request.state_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    if let Some(log_path) = log_path
        && let Some(parent) = log_path.parent()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }

    // When `rocm serve` protects an endpoint, the key arrives via the key file
    // (never argv). It reaches vLLM through the environment, which keeps it out
    // of the process table, and is enforced on every route by the middleware
    // `endpoint_auth` installs: vLLM's own `VLLM_API_KEY` check alone leaves
    // routes such as `/invocations` open.
    let api_key = rocm_engine_protocol::resolve_endpoint_api_key();
    let mut command = vllm_server_command(
        request,
        runtime,
        api_key.as_deref(),
        || Ok(crate::endpoint_auth::module_dir(&AppPaths::discover()?)),
        vllm_enforce_eager_enabled(),
    )?;
    if let Some(log_path) = log_path {
        attach_service_log(&mut command, log_path)?;
        let handover = std::env::var(rocm_engine_protocol::HANDOVER_PORT_SNAPSHOT_ENV).ok();
        write_bind_evidence(log_path, request, runtime, handover.as_deref());
    }

    command.spawn().map_err(|error| {
        let base = anyhow::Error::new(error).context(format!(
            "failed to spawn vLLM command {}",
            runtime.command.display()
        ));
        match stale_interpreter_hint(&runtime.command) {
            Some(hint) => base.context(hint),
            None => base,
        }
    })
}
/// How long the probe of vLLM's bind options may run.
const VLLM_BIND_OPTIONS_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Prints one line saying whether the installed vLLM's `create_server_socket`
/// sets `SO_REUSEADDR` and `SO_REUSEPORT` on the listening socket, and which
/// `vllm` it read. The options come first, because the line is cut at
/// [`VLLM_BIND_OPTIONS_STDERR_KEPT`] characters on its way to the log and the
/// paths after them can be long.
///
/// It reads the source of the installed package and imports none of it:
/// `importlib.util.find_spec` locates `vllm` without running its `__init__`, so
/// the probe costs an interpreter start, not a `torch` import. It parses the
/// function with `ast`, so a mention in a comment or a docstring is not a call,
/// and an option set only under a condition reads "set conditionally". The line
/// says what the source does and says so ("not observed on the running server"):
/// it is not an observation of the running server's socket, and it runs the
/// interpreter without the server's TheRock environment.
const VLLM_BIND_OPTIONS_SCRIPT: &str = r#"
import ast, importlib.metadata, importlib.util, os
OPTIONS = ("SO_REUSEADDR", "SO_REUSEPORT")
try:
    version = importlib.metadata.version("vllm")
except Exception:
    version = "unknown version"
spec = importlib.util.find_spec("vllm")
roots = list(spec.submodule_search_locations or []) if spec else []
if not roots:
    print("vllm is not importable by this interpreter")
    raise SystemExit

def options_set(function):
    found = {}
    def visit(node, conditional):
        for child in ast.iter_child_nodes(node):
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "setsockopt"):
                for part in ast.walk(child):
                    if isinstance(part, ast.Attribute) and part.attr in OPTIONS:
                        if conditional:
                            found.setdefault(part.attr, "set conditionally")
                        else:
                            found[part.attr] = "set"
            visit(child, conditional or isinstance(
                child, (ast.If, ast.IfExp, ast.Try, ast.For, ast.While)))
    visit(function, False)
    return found

for root in roots:
    for directory, _, names in sorted(os.walk(os.path.join(root, "entrypoints"))):
        for name in sorted(names):
            path = os.path.join(directory, name)
            if not name.endswith(".py"):
                continue
            try:
                with open(path, encoding="utf-8") as handle:
                    source = handle.read()
                if "create_server_socket" not in source:
                    continue
                tree = ast.parse(source)
            except Exception:
                continue
            for node in ast.walk(tree):
                if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name == "create_server_socket"):
                    found = options_set(node)
                    print("%s (read from the source of vllm %s, not observed on the running server: create_server_socket in %s, installed at %s)" % (
                        ", ".join("%s %s" % (option, found.get(option, "not set")) for option in OPTIONS),
                        version, os.path.relpath(path, root), root))
                    raise SystemExit
print("no create_server_socket under vllm/entrypoints (vllm %s at %s)" % (version, roots[0]))
"#;

/// How much of a failed probe's output the evidence line keeps.
const VLLM_BIND_OPTIONS_STDERR_KEPT: usize = 200;

/// Text that another program or the environment supplied, as bounded text for the
/// service log: the ends trimmed, control sequences and line breaks removed by
/// `rocm_core::terminal`'s `strip_terminal_control_sequences`, so it cannot pass
/// for a log line of its own, and cut at `max_chars` characters.
fn bounded_log_text(text: &str, max_chars: usize) -> String {
    rocm_core::terminal::strip_terminal_control_sequences(text.trim())
        .chars()
        .take(max_chars)
        .collect()
}

/// A failed probe's output or an error, as one line for the service log, cut at
/// [`VLLM_BIND_OPTIONS_STDERR_KEPT`] characters.
fn evidence_text(text: &str) -> String {
    bounded_log_text(text, VLLM_BIND_OPTIONS_STDERR_KEPT)
}

/// The one line [`VLLM_BIND_OPTIONS_SCRIPT`] prints, or why there is none.
fn vllm_bind_options_evidence(runtime: &VllmRuntime) -> String {
    vllm_bind_options_evidence_within(runtime, VLLM_BIND_OPTIONS_PROBE_TIMEOUT)
}

/// [`vllm_bind_options_evidence`] with the probe's deadline given, so a test can
/// show that a probe that hangs is stopped at it.
fn vllm_bind_options_evidence_within(runtime: &VllmRuntime, timeout: Duration) -> String {
    let Some(python) = runtime.python_executable.as_ref() else {
        return "no python interpreter is recorded for this vLLM runtime".to_owned();
    };
    let command = probe_command(python, VLLM_BIND_OPTIONS_SCRIPT);
    match rocm_core::process::run_with_timeout(command, timeout, "vLLM bind options probe") {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout)
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map_or_else(
                || "the bind options probe printed nothing".to_owned(),
                evidence_text,
            ),
        Ok(output) => format!(
            "the bind options probe {}: {}",
            output.status.code().map_or_else(
                || "was ended by a signal".to_owned(),
                |code| format!("exited with code {code}")
            ),
            evidence_text(&String::from_utf8_lossy(&output.stderr))
        ),
        Err(error) => format!(
            "the bind options probe did not run: {}",
            evidence_text(&format!("{error:#}"))
        ),
    }
}

/// The CLI's handed-over snapshot as log lines of rocm's own: each line bounded
/// by [`bounded_log_text`] and started with
/// [`rocm_core::port_sockets::LOG_LINE_PREFIX`] where it does not already. The
/// text comes from the environment, which anything may have set, so it is not
/// written as it stands.
fn handover_log_lines(handover: &str) -> String {
    let prefix = rocm_core::port_sockets::LOG_LINE_PREFIX;
    handover
        .lines()
        .take(HANDOVER_LINES_KEPT)
        .map(|line| {
            let line = bounded_log_text(line, HANDOVER_LINE_CHARS_KEPT);
            if line.starts_with(prefix) {
                format!("{line}\n")
            } else {
                format!("{prefix}{line}\n")
            }
        })
        .collect()
}

/// How much of each line of the handed-over snapshot is written to the log.
const HANDOVER_LINE_CHARS_KEPT: usize = 400;

/// How many lines of the handed-over snapshot are written to the log. The CLI's
/// snapshot is a heading and the capped row listing of `rocm_core::port_sockets`,
/// well under this; the cap bounds what an environment that anything may have set
/// can put at the head of the log.
const HANDOVER_LINES_KEPT: usize = 100;

/// Write the bind evidence into the service log, as its first lines, for an
/// engine that fails to bind its port (#1419). It is called after
/// [`attach_service_log`] has started the log over and before the server is
/// spawned, so the server's own output follows it.
///
/// In order: a line saying what the lines that follow are
/// ([`rocm_core::port_sockets::LOG_HEAD_LEGEND`]), the CLI's snapshot of the port
/// from the moment it let go of it (`handover`, taken from the environment by the
/// caller), whether this vLLM sets `SO_REUSEADDR` on its listener, and a snapshot
/// taken last, as close to the server's start as this process can get. The probe
/// runs first because it can take seconds, and the snapshot is only worth having
/// if nothing sits between it and the spawn. The lines are appended through `rocm_core::append_to_service_log`,
/// the way the CLI and the daemon note a stop. A failed write or a failed probe
/// costs only these lines.
fn write_bind_evidence(
    log_path: &Path,
    request: &ServeHttpRequest,
    runtime: &VllmRuntime,
    handover: Option<&str>,
) {
    let probe = vllm_bind_options_evidence(runtime);
    rocm_core::append_to_service_log(log_path, rocm_core::port_sockets::LOG_HEAD_LEGEND);
    if let Some(handover) = handover {
        let lines = handover_log_lines(handover);
        if !lines.is_empty() {
            rocm_core::append_to_service_log(log_path, lines.trim_end_matches('\n'));
        }
    }
    rocm_core::append_to_service_log(
        log_path,
        &format!("{}{probe}", rocm_core::port_sockets::LOG_LINE_PREFIX),
    );
    rocm_core::append_to_service_log(
        log_path,
        rocm_core::port_sockets::port_snapshot_log_block(
            request.port,
            "just before the vLLM server starts",
        )
        .trim_end_matches('\n'),
    );
}

/// The `vllm serve` command for `request`, short of where its output goes:
/// argv, TheRock environment and GPU visibility, plus, with an `api_key`, the
/// endpoint-key protection: the `--middleware` argument, `VLLM_API_KEY`, and
/// the middleware module written to `module_dir()` and put at the front of
/// `PYTHONPATH`. `--middleware` depends on the other two: vLLM has to import
/// the module from `PYTHONPATH`, and the middleware refuses to construct
/// without `VLLM_API_KEY`. So all three are built in one place and asserted
/// together by one test. `module_dir` is consulted only for a keyed launch.
fn vllm_server_command(
    request: &ServeHttpRequest,
    runtime: &VllmRuntime,
    api_key: Option<&str>,
    module_dir: impl FnOnce() -> Result<PathBuf>,
    enforce_eager: bool,
) -> Result<ProcessCommand> {
    let mut command = ProcessCommand::new(&runtime.command);
    command
        .args(vllm_serve_args(
            &request.model_ref,
            &request.host,
            request.port,
            enforce_eager,
            request.engine_recipe.as_ref(),
            api_key.is_some(),
        ))
        .stdin(Stdio::null());
    apply_therock_env(&mut command, runtime)?;
    // The CLI's port snapshot is written to the service log by `write_bind_evidence`,
    // and the server must not inherit a copy of it.
    command.env_remove(rocm_engine_protocol::HANDOVER_PORT_SNAPSHOT_ENV);
    // After `apply_therock_env`, which may set its own `PYTHONPATH` entry.
    if let Some(api_key) = api_key {
        crate::endpoint_auth::protect_endpoint(&mut command, api_key, &module_dir()?)?;
    }
    rocm_engine_protocol::apply_gpu_visibility(&mut command, &request.gpu_indices);
    Ok(command)
}
/// Explain a spawn that failed on a script whose `#!` interpreter is gone.
///
/// The kernel reports the missing *interpreter* as ENOENT against the *script*,
/// so the raw error names a file that is plainly there. A virtualenv whose folder
/// was recorded under one path and now lives at another produces exactly this: the
/// entry points still exist, and not one of them can start.
///
/// Returns `None` whenever the ordinary reading is the right one — a genuinely
/// absent file, a binary, or a shebang whose interpreter is present — so this only
/// ever speaks up when it has something to add.
fn stale_interpreter_hint(command: &Path) -> Option<String> {
    if !command.is_file() {
        return None;
    }
    let head = fs::read(command).ok()?;
    let first_line = head.split(|byte| *byte == b'\n').next()?;
    let text = String::from_utf8_lossy(first_line);
    let shebang = text.strip_prefix("#!")?.trim();
    // `#!/usr/bin/env python` names the launcher, not the interpreter; the path
    // that goes stale is the direct one a venv writes.
    let interpreter = shebang.split_whitespace().next()?;
    if Path::new(interpreter).is_file() {
        return None;
    }
    Some(format!(
        "`{}` is present, but the interpreter on its `#!` line is not: {interpreter}. \
         Its environment was recorded at a folder that is no longer there, so none of \
         its entry points can start. Reinstall it with `rocm install sdk`.",
        command.display()
    ))
}

pub(crate) fn stop_service(request: StopRequest) -> Result<StopResponse> {
    require_nonempty(&request.service_id, "service_id")?;
    let files = crate::state::service_files(&request.service_id)?;
    let state = crate::state::read_service_state(&files.state_path).ok();
    let outcome = state
        .as_ref()
        .and_then(crate::state::identity_from_state)
        // vLLM spawns an `EngineCore` worker that pins the GPU allocation, so
        // the whole process tree must be signalled — but only after the recorded
        // PID is confirmed to still be our server, never a recycled stranger.
        .map(|identity| {
            rocm_core::terminate_verified(&identity, STOP_SCOPE, STOP_GRACE, request.force)
        });
    let (stopped, graceful) = match outcome {
        Some(outcome) => (outcome.stopped(), outcome.graceful()),
        // No PID recorded: nothing we can confirm stopping.
        None => (false, false),
    };
    if stopped {
        crate::state::write_terminal_state(&files.state_path, "stopped")?;
    }
    Ok(StopResponse { stopped, graceful })
}
/// Resolve and validate the GPU ordinal before spawning vLLM. An authoritative
/// empty probe result fails under the adapter's GPU-only policy; `auto` selects
/// the first visible device. Unknown availability remains permissive so WSL and
/// unsupported probe surfaces are not blocked.
fn resolve_serve_gpu_indices(requested: &[u32]) -> Result<Vec<u32>> {
    resolve_gpu_indices_against(requested, rocm_core::usable_amd_gpu_indices())
}

fn resolve_gpu_indices_against(requested: &[u32], usable: Option<Vec<u32>>) -> Result<Vec<u32>> {
    let Some(usable) = usable else {
        return Ok(requested.to_vec());
    };
    if usable.is_empty() {
        bail!(
            "no usable AMD GPU detected; vLLM requires ROCm GPU execution and does not fall back \
             to CPU. Check the driver with `rocm examine --verbose` and ensure \
             HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES are not masking every device."
        );
    }
    if requested.is_empty() {
        return Ok(vec![usable[0]]);
    }
    for index in requested {
        if !usable.contains(index) {
            let visible = usable
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "requested GPU {index} is not available on this host; usable GPU indices: [{visible}]"
            );
        }
    }
    Ok(requested.to_vec())
}

fn normalize_vllm_device_policy(policy: Option<DevicePolicy>) -> Result<DevicePolicy> {
    match policy.unwrap_or(DevicePolicy::GpuRequired) {
        DevicePolicy::GpuRequired => Ok(DevicePolicy::GpuRequired),
        DevicePolicy::GpuPreferred => Ok(DevicePolicy::GpuRequired),
        DevicePolicy::CpuOnly => {
            bail!("vLLM adapter is ROCm GPU-only in rocm-cli; no CPU fallback is used")
        }
    }
}

pub(crate) fn parse_device_policy_arg(policy: Option<&str>) -> Result<DevicePolicy> {
    match policy.unwrap_or("gpu_required") {
        "gpu" | "gpu_required" => Ok(DevicePolicy::GpuRequired),
        "gpu_preferred" => Ok(DevicePolicy::GpuPreferred),
        "cpu" | "cpu_only" => Ok(DevicePolicy::CpuOnly),
        other => bail!("unsupported device policy: {other}"),
    }
}
/// Parse a `--gpu` CLI value into an optional `GpuSelection` for `LaunchRequest`.
pub(crate) fn parse_gpu_selection_arg(value: Option<&str>) -> Result<Option<GpuSelection>> {
    value
        .map(|raw| GpuSelection::parse_cli_value(raw).map_err(anyhow::Error::msg))
        .transpose()
}
/// Parse a `--gpu` CLI value into explicit device ordinals (empty for `auto`).
pub(crate) fn parse_gpu_indices_arg(value: Option<&str>) -> Result<Vec<u32>> {
    Ok(rocm_engine_protocol::launch_gpu_indices(
        parse_gpu_selection_arg(value)?.as_ref(),
    ))
}

pub(crate) fn apply_therock_env(command: &mut ProcessCommand, runtime: &VllmRuntime) -> Result<()> {
    apply_therock_env_with(command, runtime, rocm_core::openmpi::ensure_mpi_cxx_compat)
}

/// Same as [`apply_therock_env`], with the `libmpi_cxx` probe
/// [`ensure_therock_compat_shims`] takes injectable, so a test can exercise
/// the whole "no shim needed" hand-off into `LD_LIBRARY_PATH` without
/// depending on this host's own OpenMPI/compiler state. The launch path always
/// goes through [`apply_therock_env`]; the read-only form is
/// [`apply_therock_env_read_only`].
fn apply_therock_env_with(
    command: &mut ProcessCommand,
    runtime: &VllmRuntime,
    ensure_mpi_cxx_compat: impl FnOnce(&Path) -> Option<PathBuf>,
) -> Result<()> {
    apply_therock_env_using(command, runtime, |runtime| {
        let compat_shim = ensure_therock_compat_shims(runtime, ensure_mpi_cxx_compat);
        therock_library_path_entries_for_launch(runtime, compat_shim)
    })
}

/// [`apply_therock_env`] for a caller that only reads: the same environment, but
/// the compat-shim step (which writes a `libmpi_cxx` stub and removes a stale
/// numa symlink) is not run, and the loader path is derived without it.
fn apply_therock_env_read_only(command: &mut ProcessCommand, runtime: &VllmRuntime) -> Result<()> {
    apply_therock_env_using(command, runtime, therock_library_path_entries)
}

fn apply_therock_env_using(
    command: &mut ProcessCommand,
    runtime: &VllmRuntime,
    library_path_entries: impl FnOnce(&VllmRuntime) -> Vec<PathBuf>,
) -> Result<()> {
    command.env("VLLM_TARGET_DEVICE", "rocm");
    if runtime_has_discover_build(runtime) {
        apply_vllm_rocm10_discover_env(command, runtime)?;
    }
    let Some(root) = runtime.sdk_root.as_ref() else {
        return Ok(());
    };
    let bin = runtime.sdk_bin.as_ref();
    command
        .env("ROCM_SDK_ROOT", root)
        .env("ROCM_PATH", root)
        .env("ROCM_HOME", root)
        .env("HIP_PATH", root)
        .env("ROCM_CLI_THEROCK_RUNTIME_ID", &runtime.runtime_id);
    if let Some(bin) = bin {
        command.env("ROCM_CLI_THEROCK_SDK_BIN", bin).env(
            "PATH",
            prepend_path_entries(&runtime_bin_paths(runtime), std::env::var_os("PATH"))?,
        );
    } else if !runtime.sdk_bin_paths.is_empty() {
        command.env(
            "PATH",
            prepend_path_entries(&runtime_bin_paths(runtime), std::env::var_os("PATH"))?,
        );
    }
    if !cfg!(windows) {
        command.env(
            "LD_LIBRARY_PATH",
            prepend_path_entries(
                &library_path_entries(runtime),
                std::env::var_os("LD_LIBRARY_PATH"),
            )?,
        );
    }
    Ok(())
}
/// Imports vLLM's compiled extensions the way the server will (after torch, and
/// in the serve gate in the server's own environment, see [`ProbeEnv`]).
///
/// `import torch` first: the extensions link against libtorch and fail to load
/// without it, which would blame vLLM for a missing import order. A torch that
/// does not import is a different failure with its own checks, so it reports
/// nothing here instead of being charged to the extensions.
const VLLM_EXTENSION_PROBE_SCRIPT: &str = r#"import importlib, json
failures = []
try:
    import torch  # noqa: F401
except Exception:
    print(json.dumps({"failures": []}))
    raise SystemExit(0)
for name in ("vllm._C", "vllm._rocm_C", "vllm._C_stable_libtorch"):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        # Only the extension itself being absent means it is not built into
        # this wheel (`_rocm_C` on a non-ROCm build): vLLM carries on without
        # it. A module the extension needs being missing is a broken install.
        if error.name != name:
            failures.append({"module": name, "error": str(error)[:400]})
    except ImportError as error:
        failures.append({"module": name, "error": str(error)[:400]})
print(json.dumps({"failures": failures}))
"#;
/// How long the extension probe may run. Importing torch takes seconds on a warm
/// cache and longer cold; a hang must not stall `rocm engines list` past this.
const VLLM_EXTENSION_PROBE_TIMEOUT: Duration = Duration::from_mins(1);

/// Why vLLM's compiled extensions cannot be imported in `runtime`, or `None`
/// when they import or the check could not run.
///
/// A wheel built against a different torch than the one beside it installs and
/// reports a version, yet its `_C`/`_rocm_C` fail with undefined `c10::hip`
/// symbols; the server then dies deep in engine start-up with an unrelated
/// `AttributeError`. This surfaces the cause up front. Best-effort: any trouble
/// running the probe yields `None`, never a false alarm.
///
/// This is the read-only form `detect` uses (see [`ProbeEnv`]).
pub(crate) fn vllm_extension_import_problem(runtime: &VllmRuntime) -> Option<String> {
    extension_import_problem_within(runtime, VLLM_EXTENSION_PROBE_TIMEOUT, ProbeEnv::ReadOnly)
}

/// Which environment the extension probe runs in.
#[derive(Clone, Copy)]
enum ProbeEnv {
    /// `detect`, which `rocm engines list` and the assistant's read-only
    /// engines tool reach: nothing in the runtime is written. The loader path
    /// comes from a listing of the compat directory, so `import torch` can fail
    /// when a needed stub was not written yet, or when a stale `libnuma.so.1`
    /// link is there. The probe reports a torch failure as nothing, so a listing
    /// can read `ready` for a broken wheel until a launch has fixed the shims.
    ReadOnly,
    /// The serve gate: the probe gets `apply_therock_env`'s loader path and runs
    /// the same shim step a successful launch runs (whether or not serve then goes
    /// ahead), so it cannot pass on a torch that only imports once the shims exist.
    Launch,
}

/// `rocm serve` refuses to launch a vLLM that cannot load its extensions.
fn require_importable_extensions(runtime: &VllmRuntime) -> Result<()> {
    if cfg!(windows) {
        return Ok(());
    }
    match extension_import_problem_within(runtime, VLLM_EXTENSION_PROBE_TIMEOUT, ProbeEnv::Launch) {
        Some(problem) => bail!("{problem}"),
        None => Ok(()),
    }
}

fn extension_import_problem_within(
    runtime: &VllmRuntime,
    timeout: Duration,
    env: ProbeEnv,
) -> Option<String> {
    let mut command = probe_command(
        runtime.python_executable.as_ref()?,
        VLLM_EXTENSION_PROBE_SCRIPT,
    );
    match env {
        ProbeEnv::ReadOnly => apply_therock_env_read_only(&mut command, runtime),
        ProbeEnv::Launch => apply_therock_env(&mut command, runtime),
    }
    .ok()?;
    let output = rocm_core::process::run_with_timeout(command, timeout, "vLLM extension probe")
        .ok()
        .filter(|output| output.status.success())?;
    extension_import_problem_from_probe(&String::from_utf8_lossy(&output.stdout), runtime)
}

/// A command that runs `script` with the runtime's interpreter, as both probes of
/// the installed vLLM need it.
///
/// `python -c` puts the working directory first on `sys.path`, which the
/// `vllm serve` launcher does not: run from a vLLM source checkout, or any
/// directory holding a `torch/` or `vllm/`, a probe would import that instead of
/// the install. The interpreter's own directory holds no packages, so the command
/// runs there. Python writes `__pycache__` for what it imports unless told not to.
fn probe_command(python: &Path, script: &str) -> ProcessCommand {
    let python = absolute_probe_python(python);
    let mut command = ProcessCommand::new(&python);
    command.arg("-c").arg(script);
    if let Some(dir) = python.parent().filter(|dir| dir.is_dir()) {
        command.current_dir(dir);
    }
    command.env("PYTHONDONTWRITEBYTECODE", "1");
    command
}

/// The interpreter as an absolute path. The probe runs from the interpreter's
/// directory, and a relative program path is resolved against the new working
/// directory, so a relative `ROCM_CLI_VLLM_PYTHON` would otherwise fail to spawn
/// and read as "the check could not run". Not canonicalized: a venv interpreter
/// is a symlink whose own path is what finds the venv.
fn absolute_probe_python(python: &Path) -> PathBuf {
    std::path::absolute(python).unwrap_or_else(|_| python.to_path_buf())
}

/// Reads the probe's JSON into the guidance a user can act on.
fn extension_import_problem_from_probe(output: &str, runtime: &VllmRuntime) -> Option<String> {
    let value: serde_json::Value =
        serde_json::from_str(output.lines().rev().find(|line| !line.trim().is_empty())?).ok()?;
    let failures = value.get("failures")?.as_array()?;
    if failures.is_empty() {
        return None;
    }
    let details = failures
        .iter()
        .filter_map(|failure| {
            Some(format!(
                "{}: {}",
                failure.get("module")?.as_str()?,
                failure.get("error")?.as_str()?
            ))
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!(
        "vLLM is installed in runtime `{}` but its compiled extensions do not import ({details}). \
This usually means the vLLM wheel was built against a different torch than the one in this \
runtime, so serving would fail during engine start-up. Install a vLLM build that matches the \
runtime's torch (for example from source against it), or switch to a runtime vLLM supports.",
        runtime.runtime_id
    ))
}
/// The venv root a runtime's vLLM lives in, derived from its own python
/// executable (`<venv>/bin/python` → `<venv>`) rather than the TheRock SDK
/// root: the ROCm 10.x discovery install lands packages in the venv's own
/// site-packages, not under the SDK tree.
fn vllm_venv_root(runtime: &VllmRuntime) -> Result<PathBuf> {
    let python = runtime.python_executable.as_ref().ok_or_else(|| {
        anyhow!(
            "runtime `{}` has no python executable to derive a venv root from",
            runtime.runtime_id
        )
    })?;
    rocm_core::runtime_python_env_root_for_executable(python).ok_or_else(|| {
        anyhow!(
            "python executable `{}` is not inside a venv (bin/Scripts) layout",
            python.display()
        )
    })
}
/// Finds `<venv>/lib/python3.*/site-packages`, the one location a venv keeps
/// its packages under. Bails on anything other than exactly one `python3.*`
/// directory: zero means `venv` isn't a real venv, and more than one means
/// the layout is ambiguous and picking one would be a guess.
fn venv_site_packages_dir(venv: &Path) -> Result<PathBuf> {
    let lib_dir = venv.join("lib");
    let mut python_dirs = fs::read_dir(&lib_dir)
        .with_context(|| format!("failed to read {}", lib_dir.display()))?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("python3."))
        })
        .collect::<Vec<_>>();
    match python_dirs.len() {
        1 => Ok(python_dirs.remove(0).join("site-packages")),
        0 => bail!("no python3.* directory found under {}", lib_dir.display()),
        n => bail!(
            "found {n} python3.* directories under {}, expected exactly one",
            lib_dir.display()
        ),
    }
}
/// Environment vLLM needs on ROCm 10.x discovery installs, beyond the shared
/// TheRock env `apply_therock_env` already sets: `amd_smi` lives under the
/// venv's own site-packages rather than the SDK tree, and Triton's ROCm
/// flash-attention backend needs to be opted into explicitly.
fn apply_vllm_rocm10_discover_env(
    command: &mut ProcessCommand,
    runtime: &VllmRuntime,
) -> Result<()> {
    let venv = vllm_venv_root(runtime)?;
    let site_packages = venv_site_packages_dir(&venv)?;
    command.env(
        "PYTHONPATH",
        prepend_path_entries(
            &[site_packages
                .join("_rocm_sdk_core")
                .join("share")
                .join("amd_smi")],
            std::env::var_os("PYTHONPATH"),
        )?,
    );
    command.env("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE");
    Ok(())
}
/// Full argument vector for `vllm serve`, as built into the launch command by
/// [`vllm_server_command`].
///
/// Kept as a pure function so the exact argv can be asserted in tests: memory
/// and graph-mode flags materially change how much VRAM vLLM claims, and a
/// wiring mistake there is invisible until a live GPU launch.
///
/// Notably absent: `--gpu-memory-utilization`. This function supplies none:
/// vLLM's own default applies unless `rocm serve` put the flag in the engine
/// recipe's `required_flags`, which it does for an explicit
/// `--gpu-memory-utilization`, for a catalog recipe's own value, and for a GPU
/// that shares system memory (`engine_recipe_with_shared_memory_default` in the
/// `rocm` binary's `serve_recipe.rs`).
///
/// `require_api_key` adds the `--middleware` that enforces the endpoint key on
/// every route (see [`crate::endpoint_auth`]).
fn vllm_serve_args(
    model_ref: &str,
    host: &str,
    port: u16,
    enforce_eager: bool,
    engine_recipe: Option<&EngineRecipeHint>,
    require_api_key: bool,
) -> Vec<String> {
    let mut args = vec![
        "serve".to_owned(),
        model_ref.to_owned(),
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
    ];
    // vLLM's FULL CUDA-graph replay hangs ROCm gfx94x GPUs on the first decode
    // (surfaces as `HW Exception ... reason :GPU Hang`, which kills the engine and
    // drops every inference request). Eager mode disables CUDA graphs and keeps
    // inference stable. Allow opting back in via env once a runtime ships a fix.
    if enforce_eager {
        args.push("--enforce-eager".to_owned());
    }
    args.extend(engine_recipe_launch_args(engine_recipe));
    if require_api_key {
        args.extend(rocm_engine_protocol::endpoint_auth::middleware_args());
    }
    args
}
/// Whether to launch vLLM with `--enforce-eager` (CUDA graphs disabled).
///
/// Defaults to enabled because FULL CUDA-graph replay hangs ROCm gfx94x GPUs
/// during decode. Set `ROCM_CLI_VLLM_ENFORCE_EAGER` to `0`/`false`/`no`/`off`
/// to re-enable CUDA graphs on runtimes where the hang is fixed.
fn vllm_enforce_eager_enabled() -> bool {
    std::env::var("ROCM_CLI_VLLM_ENFORCE_EAGER")
        .ok()
        .is_none_or(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
}
/// Time to wait for vLLM to become ready before terminating the process tree.
///
/// Defaults to [`DEFAULT_VLLM_READY_TIMEOUT`]. A valid-but-slow cold start
/// (large weight download, first-decode compile) can exceed the default, so the
/// timeout is configurable via `ROCM_CLI_VLLM_READY_TIMEOUT_SECS` (a positive
/// integer number of seconds).
fn vllm_ready_timeout() -> Duration {
    resolve_vllm_ready_timeout(std::env::var("ROCM_CLI_VLLM_READY_TIMEOUT_SECS").ok())
}

fn resolve_vllm_ready_timeout(override_value: Option<String>) -> Duration {
    override_value
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .map_or(DEFAULT_VLLM_READY_TIMEOUT, Duration::from_secs)
}

pub(crate) fn prepend_path_entries(
    entries: &[PathBuf],
    current: Option<OsString>,
) -> Result<OsString> {
    let mut parts = Vec::new();
    for entry in entries {
        if !entry.as_os_str().is_empty() && !parts.iter().any(|part: &PathBuf| part == entry) {
            parts.push(entry.clone());
        }
    }
    if let Some(current) = current {
        for entry in std::env::split_paths(&current) {
            if !entry.as_os_str().is_empty() && !parts.iter().any(|part| part == &entry) {
                parts.push(entry);
            }
        }
    }
    std::env::join_paths(parts).context("failed to compose runtime path")
}
/// Polls the vLLM endpoint until it reports the model is loaded, or times out.
/// Uses a monotonic clock (`Instant`) so wall-clock adjustments cannot corrupt the
/// timeout, and surfaces an early process exit immediately instead of waiting out
/// the full readiness window. The child exiting is not the only way a startup
/// fails: the API server outlives a dead engine core, so the startup log is
/// followed too and a fatal line in it (see [`FatalLogWatch`]) ends the wait at
/// once, with the line named.
fn wait_for_vllm_ready(
    child: &mut std::process::Child,
    host: &str,
    port: u16,
    model_ref: &str,
    timeout: Duration,
    log_path: Option<&Path>,
    reservation: rocm_core::VllmMemoryReservation,
) -> Result<()> {
    let start = Instant::now();
    let endpoint = format!("http://{host}:{port}");
    let poll_interval = Duration::from_millis(500);
    let mut fatal_watch = FatalLogWatch::new(log_path);

    loop {
        // Surface an early process exit (bad model ref, missing deps, etc.)
        // immediately instead of waiting out the full readiness timeout.
        if let Some(status) = child
            .try_wait()
            .context("failed to poll vLLM server process status")?
        {
            bail!(
                "{}",
                crate::startup_diagnostics::exited_before_ready_message(
                    &status.to_string(),
                    log_path,
                    reservation
                )
            );
        }

        if let Some(fatal_line) = fatal_watch.poll() {
            bail!(
                "{}",
                fatal_startup_message(&fatal_line, log_path, reservation)
            );
        }

        if start.elapsed() > timeout {
            let log_context = startup_log_context(log_path, reservation);
            bail!(
                "vLLM server at {host}:{port} failed to become ready within {} seconds{log_context}",
                timeout.as_secs()
            );
        }

        // Listing the model is not enough to hand the endpoint to a caller: vLLM
        // advertises it well before the first request can be served. Only return
        // once inference has actually answered.
        match crate::state::query_loaded_model_endpoint(&endpoint, Some(model_ref)) {
            Ok(true)
                if crate::state::query_inference_probe_endpoint(&endpoint, model_ref)
                    .unwrap_or(false) =>
            {
                return Ok(());
            }
            _ => std::thread::sleep(poll_interval),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ENGINE_NAME;
    use crate::runtime::VllmRuntime;

    /// A throwaway directory for the shebang cases. Scoped per test and per
    /// thread so the suite can keep running these concurrently.
    fn shebang_scratch(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "vllm-shebang-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::remove_dir_all(&root).ok();
        fs::create_dir_all(&root).expect("create scratch dir");
        root
    }
    #[test]
    fn a_dead_shebang_interpreter_is_named() {
        // The reported confusion: ENOENT against a script that is plainly there,
        // because the kernel reports the missing interpreter against the script.
        let root = shebang_scratch("dead");
        let script = root.join("vllm");
        fs::write(&script, "#!/gone/bin/python\nprint()\n").unwrap();

        let hint = stale_interpreter_hint(&script).expect("a dead interpreter must be named");

        assert!(hint.contains("/gone/bin/python"), "{hint}");
        assert!(hint.contains("is present"), "{hint}");
        fs::remove_dir_all(&root).ok();
    }
    #[test]
    fn a_live_shebang_interpreter_gets_no_hint() {
        // Nothing to add: the ordinary reading of the error is the right one.
        let root = shebang_scratch("live");
        let interpreter = root.join("python");
        fs::write(&interpreter, "").unwrap();
        let script = root.join("vllm");
        fs::write(&script, format!("#!{}\n", interpreter.display())).unwrap();

        assert!(stale_interpreter_hint(&script).is_none());
        fs::remove_dir_all(&root).ok();
    }
    #[test]
    fn a_genuinely_missing_command_gets_no_hint() {
        let root = shebang_scratch("absent");
        assert!(stale_interpreter_hint(&root.join("not-there")).is_none());
        fs::remove_dir_all(&root).ok();
    }
    #[test]
    fn a_command_with_no_shebang_gets_no_hint() {
        // A real binary. Reading its first bytes must not produce a hint.
        let root = shebang_scratch("binary");
        let binary = root.join("vllm");
        fs::write(&binary, [0x7f, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00]).unwrap();

        assert!(stale_interpreter_hint(&binary).is_none());
        fs::remove_dir_all(&root).ok();
    }
    #[test]
    fn shebang_arguments_do_not_hide_the_interpreter() {
        // `#!/path/python -X foo` names the interpreter first; the flags are not
        // part of the path being checked.
        let root = shebang_scratch("args");
        let script = root.join("vllm");
        fs::write(&script, "#!/gone/bin/python -X utf8\n").unwrap();

        let hint = stale_interpreter_hint(&script).expect("interpreter must still be found");

        assert!(hint.contains("/gone/bin/python"), "{hint}");
        assert!(
            !hint.contains("-X"),
            "the flags are not part of the path: {hint}"
        );
        fs::remove_dir_all(&root).ok();
    }
    fn test_engine_recipe(engine: &str, contract_version: &str) -> EngineRecipeHint {
        EngineRecipeHint {
            contract_version: contract_version.to_owned(),
            engine: engine.to_owned(),
            required_flags: vec!["--enable-auto-tool-choice".to_owned()],
            parser_settings: std::collections::BTreeMap::default(),
            extra_env: std::collections::BTreeMap::default(),
            preferred_endpoint: None,
            unsupported_combinations: Vec::new(),
            notes: vec!["test recipe".to_owned()],
        }
    }
    #[test]
    fn parse_gpu_args_map_to_indices() {
        assert_eq!(parse_gpu_indices_arg(None).unwrap(), Vec::<u32>::new());
        assert_eq!(
            parse_gpu_indices_arg(Some("auto")).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(parse_gpu_indices_arg(Some("2")).unwrap(), vec![2]);
        assert!(parse_gpu_selection_arg(Some("nope")).is_err());
        assert!(parse_gpu_selection_arg(Some("0,1")).is_err());
    }
    #[test]
    fn gpu_required_launch_rejects_no_usable_device() {
        let error = resolve_gpu_indices_against(&[], Some(Vec::new()))
            .expect_err("zero usable devices must be rejected");
        let text = error.to_string();
        assert!(text.contains("no usable AMD GPU"), "{text}");
        assert!(text.contains("rocm examine --verbose"), "{text}");
    }
    #[test]
    fn gpu_required_launch_selects_and_validates_visible_devices() {
        assert_eq!(
            resolve_gpu_indices_against(&[], Some(vec![1, 2])).unwrap(),
            vec![1]
        );
        assert_eq!(
            resolve_gpu_indices_against(&[2], Some(vec![1, 2])).unwrap(),
            vec![2]
        );
        let error = resolve_gpu_indices_against(&[0], Some(vec![1, 2]))
            .expect_err("masked device must be rejected");
        assert!(error.to_string().contains("not available"));
    }
    #[test]
    fn gpu_required_launch_allows_unprobeable_hosts() {
        assert_eq!(
            resolve_gpu_indices_against(&[], None).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(resolve_gpu_indices_against(&[3], None).unwrap(), vec![3]);
    }
    #[test]
    fn cpu_policy_is_rejected_without_fallback() {
        let error = normalize_vllm_device_policy(Some(DevicePolicy::CpuOnly))
            .expect_err("vLLM CPU policy must fail");
        assert!(error.to_string().contains("no CPU fallback is used"));
    }
    #[test]
    fn gpu_preferred_resolves_to_gpu_required() -> Result<()> {
        assert_eq!(
            normalize_vllm_device_policy(Some(DevicePolicy::GpuPreferred))?,
            DevicePolicy::GpuRequired
        );
        Ok(())
    }
    #[test]
    fn resolve_model_omits_gpu_memory_utilization_default() -> Result<()> {
        let response = resolve_model_response(ResolveModelRequest {
            model_ref: "facebook/opt-125m".to_owned(),
            runtime_id: None,
            device_policy: Some(DevicePolicy::GpuRequired),
            recipe_override: None,
            engine_recipe: None,
        })?;

        assert!(
            response
                .launch_defaults
                .get("gpu_memory_utilization")
                .is_none(),
            "rocm-cli defers to vLLM's own default, so it must not advertise one: {}",
            response.launch_defaults
        );
        Ok(())
    }

    #[test]
    fn vllm_serve_args_omit_gpu_memory_utilization_without_override() {
        let args = vllm_serve_args("facebook/opt-125m", "127.0.0.1", 8000, false, None, false);

        assert_eq!(
            args,
            vec![
                "serve",
                "facebook/opt-125m",
                "--host",
                "127.0.0.1",
                "--port",
                "8000"
            ]
        );
        assert!(
            !args.iter().any(|arg| arg == "--gpu-memory-utilization"),
            "vLLM must apply its own default when the user asked for nothing: {args:?}"
        );
    }
    #[test]
    fn vllm_serve_args_forward_recipe_gpu_memory_utilization() {
        let hint = EngineRecipeHint {
            contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: ENGINE_NAME.to_owned(),
            required_flags: vec!["--gpu-memory-utilization".to_owned(), "0.35".to_owned()],
            ..EngineRecipeHint::default()
        };

        let args = vllm_serve_args(
            "facebook/opt-125m",
            "127.0.0.1",
            8000,
            true,
            Some(&hint),
            false,
        );

        let position = args
            .iter()
            .position(|arg| arg == "--gpu-memory-utilization")
            .expect("explicit utilization must reach the spawned argv");
        assert_eq!(args.get(position + 1).map(String::as_str), Some("0.35"));
        assert!(args.contains(&"--enforce-eager".to_owned()));
    }
    #[test]
    fn vllm_serve_args_install_the_auth_middleware_when_a_key_is_required() {
        let args = vllm_serve_args("facebook/opt-125m", "0.0.0.0", 8000, false, None, true);

        let position = args
            .iter()
            .position(|arg| arg == "--middleware")
            .expect("a keyed endpoint must be launched with the auth middleware");
        assert_eq!(
            args.get(position + 1).map(String::as_str),
            Some(rocm_engine_protocol::endpoint_auth::MIDDLEWARE_IMPORT_PATH)
        );
        assert!(
            !args.iter().any(|arg| arg.contains("api-key")),
            "the key itself must never reach argv: {args:?}"
        );
    }
    #[test]
    fn vllm_serve_args_omit_the_auth_middleware_without_a_key() {
        let args = vllm_serve_args("facebook/opt-125m", "127.0.0.1", 8000, false, None, false);
        assert!(
            !args.iter().any(|arg| arg == "--middleware"),
            "an unkeyed endpoint must not load the middleware, which refuses to construct \
             without a key: {args:?}"
        );
    }
    fn keyed_launch_request() -> ServeHttpRequest {
        ServeHttpRequest {
            service_id: "svc-vllm".to_owned(),
            model_ref: "facebook/opt-125m".to_owned(),
            host: "0.0.0.0".to_owned(),
            port: 8000,
            device_policy: DevicePolicy::GpuRequired,
            gpu_indices: vec![1],
            runtime_id: None,
            env_id: None,
            state_path: PathBuf::from("state.json"),
            log_path: None,
            engine_recipe: None,
        }
    }
    #[test]
    fn keyed_vllm_server_command_installs_middleware_key_and_pythonpath_together() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let module_dir = temp.path().join("python");
        // A ROCm 10 discover runtime, whose TheRock environment sets its own
        // `PYTHONPATH` entry (`amd_smi` in the venv). The middleware directory
        // has to be prepended after that, or the TheRock value replaces it.
        let venv = temp.path().join("venv");
        let site_packages = venv.join("lib").join("python3.12").join("site-packages");
        fs::create_dir_all(&site_packages)?;
        let runtime = test_vllm_runtime(
            Some(venv.join("bin").join("python")),
            Some("10.0.0".to_owned()),
        );
        let command = vllm_server_command(
            &keyed_launch_request(),
            &runtime,
            Some("secret-key"),
            || Ok(module_dir.clone()),
            false,
        )?;

        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        let position = args
            .iter()
            .position(|arg| arg == "--middleware")
            .expect("a keyed launch must pass the auth middleware to vllm serve");
        assert_eq!(
            args.get(position + 1).map(String::as_str),
            Some(rocm_engine_protocol::endpoint_auth::MIDDLEWARE_IMPORT_PATH)
        );
        assert!(
            !args.iter().any(|arg| arg.contains("secret-key")),
            "the key must never reach argv: {args:?}"
        );
        assert!(
            !args.iter().any(|arg| arg == "--enforce-eager"),
            "enforce_eager was false: {args:?}"
        );
        assert_eq!(
            crate::endpoint_auth::env_of(&command, "VLLM_API_KEY"),
            Some("secret-key".into()),
            "the middleware and vLLM's own check both read the key from VLLM_API_KEY"
        );
        let pythonpath = crate::endpoint_auth::env_of(&command, "PYTHONPATH")
            .expect("a keyed launch must put the middleware directory on PYTHONPATH");
        let entries: Vec<PathBuf> = std::env::split_paths(&pythonpath).collect();
        let amd_smi = site_packages
            .join("_rocm_sdk_core")
            .join("share")
            .join("amd_smi");
        assert_eq!(
            entries.get(..2),
            Some(&[module_dir.clone(), amd_smi][..]),
            "vLLM imports the middleware by module name, so its directory goes first, \
             ahead of the runtime's own entry, which is kept: {entries:?}"
        );
        assert_eq!(
            crate::endpoint_auth::env_of(&command, "HIP_VISIBLE_DEVICES"),
            Some("1".into()),
            "the GPU the request selected must still be applied to a keyed launch"
        );
        assert!(
            module_dir.join("rocm_cli_vllm_auth.py").is_file(),
            "the middleware module must be written where PYTHONPATH points"
        );
        Ok(())
    }
    #[test]
    fn vllm_server_command_forwards_enforce_eager() -> Result<()> {
        let command = vllm_server_command(
            &keyed_launch_request(),
            &VllmRuntime::for_test(),
            None,
            || panic!("an unkeyed launch must not need the middleware directory"),
            true,
        )?;
        assert!(
            command.get_args().any(|arg| arg == "--enforce-eager"),
            "enforce_eager was true: {:?}",
            command.get_args().collect::<Vec<_>>()
        );
        Ok(())
    }
    #[test]
    fn unkeyed_vllm_server_command_carries_no_key_protection() -> Result<()> {
        // The same TheRock runtime as the keyed test, so `PYTHONPATH` has a value
        // of its own that a stray middleware entry would be prepended to.
        let temp = tempfile::tempdir()?;
        let venv = temp.path().join("venv");
        let site_packages = venv.join("lib").join("python3.12").join("site-packages");
        fs::create_dir_all(&site_packages)?;
        let runtime = test_vllm_runtime(
            Some(venv.join("bin").join("python")),
            Some("10.0.0".to_owned()),
        );
        let command = vllm_server_command(
            &keyed_launch_request(),
            &runtime,
            None,
            || panic!("an unkeyed launch must not need the middleware directory"),
            false,
        )?;
        assert!(
            !command.get_args().any(|arg| arg == "--middleware"),
            "an unkeyed launch must not load the middleware, which refuses to start without a key"
        );
        assert_eq!(crate::endpoint_auth::env_of(&command, "VLLM_API_KEY"), None);
        let pythonpath = crate::endpoint_auth::env_of(&command, "PYTHONPATH")
            .expect("the TheRock runtime sets its own PYTHONPATH entry");
        let entries: Vec<PathBuf> = std::env::split_paths(&pythonpath).collect();
        let amd_smi = site_packages
            .join("_rocm_sdk_core")
            .join("share")
            .join("amd_smi");
        // The runtime's own value: its entry ahead of whatever PYTHONPATH this
        // process inherited.
        let expected: Vec<PathBuf> = std::env::split_paths(&prepend_path_entries(
            &[amd_smi],
            std::env::var_os("PYTHONPATH"),
        )?)
        .collect();
        assert_eq!(
            entries, expected,
            "an unkeyed launch keeps the runtime's PYTHONPATH exactly, with no middleware directory"
        );
        Ok(())
    }
    #[test]
    fn resolve_model_echoes_matching_engine_recipe() -> Result<()> {
        let hint = test_engine_recipe(ENGINE_NAME, ENGINE_RECIPE_CONTRACT_VERSION);
        let response = resolve_model_response(ResolveModelRequest {
            model_ref: "facebook/opt-125m".to_owned(),
            runtime_id: None,
            device_policy: Some(DevicePolicy::GpuRequired),
            recipe_override: None,
            engine_recipe: Some(hint.clone()),
        })?;

        assert_eq!(response.engine_recipe, Some(hint));
        Ok(())
    }
    #[test]
    fn resolve_model_rejects_mismatched_engine_recipe() {
        let error = resolve_model_response(ResolveModelRequest {
            model_ref: "facebook/opt-125m".to_owned(),
            runtime_id: None,
            device_policy: Some(DevicePolicy::GpuRequired),
            recipe_override: None,
            engine_recipe: Some(test_engine_recipe(
                "lemonade",
                ENGINE_RECIPE_CONTRACT_VERSION,
            )),
        })
        .expect_err("mismatched engine recipe should fail");

        assert!(error.to_string().contains("does not match adapter"));
    }
    #[test]
    fn resolve_model_rejects_unsupported_engine_recipe_contract() {
        let error = resolve_model_response(ResolveModelRequest {
            model_ref: "facebook/opt-125m".to_owned(),
            runtime_id: None,
            device_policy: Some(DevicePolicy::GpuRequired),
            recipe_override: None,
            engine_recipe: Some(test_engine_recipe(ENGINE_NAME, "999.0.0")),
        })
        .expect_err("unsupported recipe contract should fail");

        assert!(error.to_string().contains("unsupported"));
    }
    /// The engine core dies and the API server stays up and silent (the
    /// reported failure): the stand-in writes the fatal line, then sleeps far
    /// past the readiness timeout. The wait must end on the line, within a poll
    /// or two, naming it and carrying the log tail, not at the timeout.
    #[cfg(unix)]
    #[test]
    fn a_fatal_engine_error_ends_the_readiness_wait_at_once() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log = dir.path().join("vllm.log");
        let log_file = fs::File::create(&log).expect("create log");
        let mut child = std::process::Command::new("sh")
            .args([
                "-c",
                "echo 'INFO loading weights'; \
                 echo '(EngineCore pid=7) ERROR HSA_STATUS_ERROR_EXCEPTION: hardware exception'; \
                 echo '(EngineCore pid=7) ERROR EngineCore failed to start.'; \
                 exec sleep 60",
            ])
            .stdout(log_file)
            .spawn()
            .expect("spawn stand-in server");

        let started = Instant::now();
        let outcome = wait_for_vllm_ready(
            &mut child,
            "127.0.0.1",
            1,
            "some/model",
            Duration::from_mins(1),
            Some(&log),
            rocm_core::VllmMemoryReservation::VllmDefault,
        );
        let waited = started.elapsed();
        child.kill().ok();
        child.wait().ok();

        let message = format!(
            "{:#}",
            outcome.expect_err("a fatal engine error must fail the wait")
        );
        assert!(
            waited < Duration::from_secs(20),
            "the wait ran {waited:?}, far past the fatal line: {message}"
        );
        assert!(
            message.contains("HSA_STATUS_ERROR_EXCEPTION: hardware exception"),
            "the first fatal line is the cause the message names: {message}"
        );
        assert!(message.contains("Startup log, last"), "{message}");
        assert!(message.contains("INFO loading weights"), "{message}");
        assert!(
            !message.contains("failed to become ready within"),
            "this is not the timeout path: {message}"
        );
    }

    /// A fault raised as a Python exception: vLLM's `logger.exception` writes
    /// the `EngineCore failed to start.` wrapper first and the traceback with
    /// the cause after it. The wait must name the cause, not the wrapper that
    /// precedes it.
    #[cfg(unix)]
    #[test]
    fn a_traceback_after_the_wrapper_names_the_cause_not_the_wrapper() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log = dir.path().join("vllm.log");
        let log_file = fs::File::create(&log).expect("create log");
        let mut child = std::process::Command::new("sh")
            .args([
                "-c",
                "printf '%s\\n' 'INFO loading weights' \
                    '(EngineCore pid=7) ERROR EngineCore failed to start.' \
                    'Traceback (most recent call last):' \
                    'RuntimeError: HIP error: hipErrorIllegalAddress'; \
                 exec sleep 60",
            ])
            .stdout(log_file)
            .spawn()
            .expect("spawn stand-in server");

        let started = Instant::now();
        let outcome = wait_for_vllm_ready(
            &mut child,
            "127.0.0.1",
            1,
            "some/model",
            Duration::from_mins(1),
            Some(&log),
            rocm_core::VllmMemoryReservation::VllmDefault,
        );
        let waited = started.elapsed();
        child.kill().ok();
        child.wait().ok();

        let message = format!(
            "{:#}",
            outcome.expect_err("a fatal engine error must fail the wait")
        );
        assert!(waited < Duration::from_secs(20), "{waited:?}: {message}");
        assert!(
            message.starts_with(&format!(
                "{}RuntimeError: HIP error: hipErrorIllegalAddress)",
                rocm_core::VLLM_FATAL_STARTUP_DETECTED_PREFIX
            )),
            "the cause under the wrapper is the line named: {message}"
        );
    }

    /// The same child with no fatal line is still waited on: the early exit is
    /// driven by the line, not by the log having content. A non-regression pin
    /// (the wait ran to its timeout before the log was followed at all): it
    /// fails if following the log ever ends the wait on a healthy one.
    #[cfg(unix)]
    #[test]
    fn a_healthy_log_does_not_end_the_readiness_wait() {
        let dir = tempfile::tempdir().expect("scratch dir");
        let log = dir.path().join("vllm.log");
        let log_file = fs::File::create(&log).expect("create log");
        let mut child = std::process::Command::new("sh")
            .args(["-c", "echo 'INFO loading weights: 40%'; exec sleep 60"])
            .stdout(log_file)
            .spawn()
            .expect("spawn stand-in server");

        let outcome = wait_for_vllm_ready(
            &mut child,
            "127.0.0.1",
            1,
            "some/model",
            Duration::from_secs(2),
            Some(&log),
            rocm_core::VllmMemoryReservation::VllmDefault,
        );
        child.kill().ok();
        child.wait().ok();

        let message = format!("{:#}", outcome.expect_err("never ready"));
        assert!(
            message.contains("failed to become ready within 2 seconds"),
            "a healthy log runs the wait to its timeout: {message}"
        );
    }
    #[test]
    fn a_launch_reports_the_reservation_its_command_line_carries() {
        let recipe = EngineRecipeHint {
            required_flags: vec!["--gpu-memory-utilization".to_owned(), "0.3".to_owned()],
            ..EngineRecipeHint::default()
        };
        assert_eq!(
            launch_reservation(Some(&recipe)),
            rocm_core::VllmMemoryReservation::Chosen(0.3)
        );
        // The argv the engine is started with is where it comes from.
        let args = vllm_serve_args("m", "127.0.0.1", 8000, false, Some(&recipe), false);
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--gpu-memory-utilization", "0.3"]),
            "{args:?}"
        );
        assert_eq!(
            launch_reservation(None),
            rocm_core::VllmMemoryReservation::VllmDefault
        );
    }

    #[test]
    fn vllm_ready_timeout_uses_default_without_override() {
        assert_eq!(resolve_vllm_ready_timeout(None), DEFAULT_VLLM_READY_TIMEOUT);
    }
    #[test]
    fn vllm_ready_timeout_honors_positive_override() {
        assert_eq!(
            resolve_vllm_ready_timeout(Some(" 900 ".to_owned())),
            Duration::from_mins(15)
        );
    }
    #[test]
    fn vllm_ready_timeout_ignores_invalid_or_zero_override() {
        assert_eq!(
            resolve_vllm_ready_timeout(Some("0".to_owned())),
            DEFAULT_VLLM_READY_TIMEOUT
        );
        assert_eq!(
            resolve_vllm_ready_timeout(Some("not-a-number".to_owned())),
            DEFAULT_VLLM_READY_TIMEOUT
        );
    }
    #[test]
    fn launch_env_sets_vllm_rocm_target_device() -> Result<()> {
        let runtime = VllmRuntime::for_test();
        let mut command = ProcessCommand::new("vllm");

        apply_therock_env(&mut command, &runtime)?;

        let target_device = command
            .get_envs()
            .find_map(|(key, value)| (key == "VLLM_TARGET_DEVICE").then_some(value))
            .flatten();
        assert_eq!(target_device, Some(std::ffi::OsStr::new("rocm")));
        Ok(())
    }
    #[test]
    fn extension_probe_with_no_failures_reports_no_problem() {
        let runtime = test_vllm_runtime(None, None);
        assert_eq!(
            extension_import_problem_from_probe(r#"{"failures": []}"#, &runtime),
            None
        );
        assert_eq!(
            extension_import_problem_from_probe("not json", &runtime),
            None
        );
    }
    #[test]
    fn extension_probe_failures_name_the_module_symbol_and_runtime() {
        let runtime = test_vllm_runtime(None, None);
        let problem = extension_import_problem_from_probe(
            r#"{"failures": [{"module": "vllm._C", "error": "undefined symbol: _ZN3c103hip19getCurrentHIPStreamEa"}]}"#,
            &runtime,
        )
        .expect("a failing extension is a problem");
        assert!(problem.contains("vllm._C"), "{problem}");
        assert!(problem.contains("getCurrentHIPStreamEa"), "{problem}");
        assert!(problem.contains("`test`"), "{problem}");
        assert!(problem.contains("different torch"), "{problem}");
    }
    #[cfg(unix)]
    #[test]
    fn extension_check_runs_the_probe_with_the_runtimes_python() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // Stands in for the interpreter: answers only to `-c <probe script>` (see
        // `stand_in_python`) and prints a failing probe.
        let python = stand_in_python(
            dir.path(),
            r#"echo '{"failures": [{"module": "vllm._rocm_C", "error": "undefined symbol: x"}]}'"#,
        )?;
        let runtime = test_vllm_runtime(Some(python), None);
        let problem = vllm_extension_import_problem(&runtime).expect("the probe failure surfaces");
        assert!(problem.contains("vllm._rocm_C"), "{problem}");
        Ok(())
    }
    #[cfg(unix)]
    fn stand_in_python(dir: &Path, body: &str) -> Result<PathBuf> {
        // Never `fs::write` then run: another test thread's fork can hold the
        // write fd open and the first run fails with `Text file busy`, which the
        // best-effort probe turns into a silent `None`.
        let python = dir.join("python");
        // The stand-in answers only when invoked the way the probe invokes an
        // interpreter (`-c <the probe script>`), so mangling that argv fails
        // the tests that go through the production command.
        let argv_guard = "[ \"$1\" = \"-c\" ] || exit 97\ncase \"$2\" in *vllm._C_stable_libtorch*) ;; *) exit 97 ;; esac";
        rocm_core::fake_executable::write_fake_executable(
            &python,
            format!("#!/bin/sh\n{argv_guard}\n{body}\n"),
        )?;
        Ok(python)
    }
    #[cfg(unix)]
    #[test]
    fn serve_refuses_a_vllm_whose_extensions_do_not_import() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = stand_in_python(
            dir.path(),
            r#"echo '{"failures": [{"module": "vllm._C", "error": "undefined symbol: x"}]}'"#,
        )?;
        let request = ServeHttpRequest {
            service_id: "svc-vllm".to_owned(),
            model_ref: "facebook/opt-125m".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11439,
            device_policy: DevicePolicy::GpuRequired,
            gpu_indices: Vec::new(),
            runtime_id: None,
            env_id: None,
            state_path: dir.path().join("state.json"),
            log_path: None,
            engine_recipe: None,
        };
        // Through the launch path itself, so removing the gate from it fails here
        // rather than only the helper's own test.
        let error = spawn_vllm_server(&request, &test_vllm_runtime(Some(python), None), None)
            .expect_err("a failing extension blocks serve")
            .to_string();
        assert!(error.contains("vllm._C"), "{error}");
        assert!(error.contains("do not import"), "{error}");
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn a_clean_extension_probe_does_not_block_serve() -> Result<()> {
        let clean = tempfile::tempdir()?;
        // The marker proves the stand-in passed its argv guard and really ran:
        // without it a probe that never started would read as a clean one.
        let marker = clean.path().join("ran");
        let python = stand_in_python(
            clean.path(),
            &format!(r#"touch '{}'; echo '{{"failures": []}}'"#, marker.display()),
        )?;
        require_importable_extensions(&test_vllm_runtime(Some(python), None))?;
        assert!(marker.exists(), "the probe interpreter was never run");
        Ok(())
    }
    #[test]
    fn a_relative_interpreter_path_is_made_absolute_for_the_probe() {
        let relative = Path::new("venv/bin/python");
        let absolute = absolute_probe_python(relative);
        assert!(absolute.is_absolute(), "{}", absolute.display());
        assert!(absolute.ends_with(relative), "{}", absolute.display());
    }
    #[cfg(unix)]
    #[test]
    fn the_probe_runs_from_the_interpreters_directory_not_the_callers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // Reports where it ran, so the failure text shows the working directory.
        let python = stand_in_python(
            dir.path(),
            r#"echo "{\"failures\": [{\"module\": \"vllm._C\", \"error\": \"cwd=$(pwd -P)\"}]}""#,
        )?;
        let problem = vllm_extension_import_problem(&test_vllm_runtime(Some(python.clone()), None))
            .expect("the stand-in reports a failure");
        let ran_in = python.parent().expect("parent").canonicalize()?;
        assert!(
            problem.contains(&format!("cwd={}", ran_in.display())),
            "{problem}"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn a_failing_probe_exit_reports_nothing_even_with_failures_on_stdout() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = stand_in_python(
            dir.path(),
            r#"echo '{"failures": [{"module": "vllm._C", "error": "x"}]}'; exit 1"#,
        )?;
        assert_eq!(
            extension_import_problem_within(
                &test_vllm_runtime(Some(python), None),
                Duration::from_secs(20),
                ProbeEnv::Launch
            ),
            None
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_probe_result_is_the_last_non_empty_line_of_its_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = stand_in_python(
            dir.path(),
            r#"echo 'import-time log line'; echo '{"failures": [{"module": "vllm._C", "error": "x"}]}'; echo; echo"#,
        )?;
        let problem = extension_import_problem_within(
            &test_vllm_runtime(Some(python), None),
            Duration::from_secs(20),
            ProbeEnv::Launch,
        )
        .expect("trailing blank lines do not hide the result");
        assert!(problem.contains("vllm._C: x"), "{problem}");
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn a_long_probe_error_is_cut_to_what_fits_in_guidance() -> Result<()> {
        let out = run_probe_script("", &[("_C", "raise ImportError('y' * 5000)")])?;
        let problem = extension_import_problem_from_probe(&out, &test_vllm_runtime(None, None))
            .expect("a failing _C is a problem");
        // Exactly the first 400 characters of the error survive.
        assert!(problem.contains(&"y".repeat(400)), "{problem}");
        assert!(!problem.contains(&"y".repeat(401)), "{problem}");
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn extension_check_gives_up_on_a_hung_probe() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = stand_in_python(dir.path(), "exec sleep 30")?;
        let started = Instant::now();
        let problem = extension_import_problem_within(
            &test_vllm_runtime(Some(python), None),
            Duration::from_millis(200),
            ProbeEnv::Launch,
        );
        assert_eq!(problem, None);
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the probe was not stopped at its deadline"
        );
        Ok(())
    }
    /// Runs the probe script under `python3` against stub `torch` and `vllm`
    /// modules, returning its stdout. Panics when there is no `python3`: these
    /// are the only tests of the script itself, so they must not pass unrun.
    #[cfg(unix)]
    fn run_probe_script(torch: &str, extensions: &[(&str, &str)]) -> Result<String> {
        let dir = tempfile::tempdir()?;
        let vllm = dir.path().join("vllm");
        fs::create_dir(&vllm)?;
        fs::write(dir.path().join("torch.py"), torch)?;
        fs::write(vllm.join("__init__.py"), "")?;
        for (module, body) in extensions {
            fs::write(vllm.join(format!("{module}.py")), body)?;
        }
        let output = ProcessCommand::new("python3")
            .arg("-c")
            .arg(VLLM_EXTENSION_PROBE_SCRIPT)
            .env("PYTHONPATH", dir.path())
            .output()
            .unwrap_or_else(|error| {
                panic!("python3 is required to run the probe-script tests: {error}")
            });
        assert!(output.status.success(), "{output:?}");
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
    #[cfg(unix)]
    #[test]
    fn extension_probe_script_reports_each_extension_that_fails_to_load() -> Result<()> {
        let runtime = test_vllm_runtime(None, None);
        let fails = "raise ImportError('undefined symbol: boom')";
        // `_C` fails to load; a `_rocm_C` that is merely absent is not a mismatch.
        let out = run_probe_script("", &[("_C", fails)])?;
        let problem =
            extension_import_problem_from_probe(&out, &runtime).expect("a failing _C is a problem");
        assert!(
            problem.contains("vllm._C: undefined symbol: boom"),
            "{problem}"
        );
        assert!(!problem.contains("_rocm_C"), "{problem}");
        // The ROCm extension, which the issue is about, is probed on its own.
        let out = run_probe_script("", &[("_C", ""), ("_rocm_C", fails)])?;
        let problem = extension_import_problem_from_probe(&out, &runtime)
            .expect("a failing _rocm_C is a problem");
        assert!(
            problem.contains("vllm._rocm_C: undefined symbol: boom"),
            "{problem}"
        );
        // So is the stable-libtorch extension: dropping it from the probe would
        // let a wheel that only that one breaks read as healthy.
        let out = run_probe_script("", &[("_C", ""), ("_C_stable_libtorch", fails)])?;
        let problem = extension_import_problem_from_probe(&out, &runtime)
            .expect("a failing _C_stable_libtorch is a problem");
        assert!(
            problem.contains("vllm._C_stable_libtorch: undefined symbol: boom"),
            "{problem}"
        );
        // A dependency's missing-module error is cut like any other error.
        let out = run_probe_script("", &[("_C", "__import__('m' * 5000)")])?;
        let problem = extension_import_problem_from_probe(&out, &runtime)
            .expect("a missing dependency of _C is a problem");
        assert!(problem.contains(&"m".repeat(380)), "{problem}");
        assert!(!problem.contains(&"m".repeat(400)), "{problem}");
        // Two failing extensions are both named, joined by `; `.
        let out = run_probe_script("", &[("_C", fails), ("_rocm_C", fails)])?;
        let problem = extension_import_problem_from_probe(&out, &runtime)
            .expect("two failing extensions are a problem");
        assert!(
            problem
                .contains("vllm._C: undefined symbol: boom; vllm._rocm_C: undefined symbol: boom"),
            "{problem}"
        );
        // An extension that is present but needs a module that is missing is a
        // broken install, not an extension absent from the wheel.
        let out = run_probe_script("", &[("_C", "import a_module_vllm_needs_but_lacks")])?;
        let problem = extension_import_problem_from_probe(&out, &runtime)
            .expect("a missing dependency of _C is a problem");
        assert!(
            problem.contains("a_module_vllm_needs_but_lacks"),
            "{problem}"
        );
        // Everything loads.
        let out = run_probe_script("", &[("_C", ""), ("_rocm_C", "")])?;
        assert_eq!(extension_import_problem_from_probe(&out, &runtime), None);
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn extension_probe_script_stops_at_a_torch_that_does_not_import() -> Result<()> {
        let fails = "raise ImportError('undefined symbol: boom')";
        let out = run_probe_script("raise ImportError('no torch')", &[("_C", fails)])?;
        // Exactly the empty report: the extensions are not tried (and so not blamed).
        assert_eq!(out.trim(), r#"{"failures": []}"#);
        // Whatever torch raises on import, not only an `ImportError`: an
        // unrelated torch failure is never charged to the extensions.
        let out = run_probe_script("raise RuntimeError('torch is broken')", &[("_C", fails)])?;
        assert_eq!(out.trim(), r#"{"failures": []}"#);
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn extension_probe_runs_with_the_runtimes_sdk_environment() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // Reports a failure only when the TheRock environment reached the interpreter.
        let python = stand_in_python(
            dir.path(),
            r#"if [ -n "$ROCM_CLI_THEROCK_RUNTIME_ID" ]; then echo '{"failures": [{"module": "vllm._C", "error": "x"}]}'; else echo '{"failures": []}'; fi"#,
        )?;
        let mut runtime = test_vllm_runtime(Some(python), None);
        runtime.sdk_root = Some(dir.path().to_path_buf());
        assert!(vllm_extension_import_problem(&runtime).is_some());
        Ok(())
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn the_read_only_extension_probe_leaves_the_compat_dir_alone() -> Result<()> {
        // `rocm engines list` and the assistant's read-only engines tool reach the
        // probe, so it must not run the compat-shim step, which removes a stale
        // numa symlink and may write a `libmpi_cxx` stub in the runtime.
        let (_guard, runtime, compat_dir, stale_shim) = probe_runtime_with_stale_shim(
            |_stale_shim, sdk| {
                // Fails only when `<sdk>/lib` is on `LD_LIBRARY_PATH`.
                format!(
                    r#"case "$LD_LIBRARY_PATH" in *"{}"*) echo '{{"failures": [{{"module": "vllm._C", "error": "x"}}]}}';; *) echo '{{"failures": []}}';; esac"#,
                    sdk.join("lib").display()
                )
            },
        )?;
        let before = dir_names(&compat_dir)?;
        let problem = vllm_extension_import_problem(&runtime);
        // The stand-in fails only when the SDK's lib dir reached `LD_LIBRARY_PATH`,
        // so a probe that never ran, or ran without that path, reads as `None`.
        assert!(problem.is_some(), "the probe saw no SDK library path");
        assert!(
            stale_shim.symlink_metadata().is_ok(),
            "the probe ran the compat-shim step"
        );
        assert_eq!(dir_names(&compat_dir)?, before);
        Ok(())
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn the_serve_gate_probes_after_the_launch_environment_ran_the_shim_step() -> Result<()> {
        // The stand-in reports a failure only once the stale numa link is gone, so
        // the gate refuses only when the shim step ran before the probe started.
        // (The gate's loader path is `apply_therock_env`'s, which its own tests pin.)
        let (_guard, runtime, _compat_dir, _stale_shim) = probe_runtime_with_stale_shim(
            |stale_shim, _sdk| {
                format!(
                    r#"if [ -L '{}' ]; then echo '{{"failures": []}}'; else echo '{{"failures": [{{"module": "vllm._C", "error": "launch-env"}}]}}'; fi"#,
                    stale_shim.display()
                )
            },
        )?;
        let error = require_importable_extensions(&runtime).expect_err("the gate refuses");
        assert!(error.to_string().contains("launch-env"), "{error}");
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_probe_does_not_let_python_write_bytecode_into_the_runtime() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = stand_in_python(
            dir.path(),
            r#"echo "{\"failures\": [{\"module\": \"vllm._C\", \"error\": \"pydwb=$PYTHONDONTWRITEBYTECODE\"}]}""#,
        )?;
        let runtime = test_vllm_runtime(Some(python), None);
        let listed = vllm_extension_import_problem(&runtime).expect("the stand-in fails");
        assert!(listed.contains("pydwb=1"), "{listed}");
        let gate = require_importable_extensions(&runtime).expect_err("the gate refuses");
        assert!(gate.to_string().contains("pydwb=1"), "{gate}");
        Ok(())
    }
    #[cfg(target_os = "linux")]
    fn dir_names(dir: &Path) -> Result<Vec<String>> {
        let mut names = fs::read_dir(dir)?
            .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
            .collect::<Result<Vec<_>>>()?;
        names.sort();
        Ok(names)
    }
    /// A runtime whose compat dir holds a stale `libnuma.so.1` symlink, and whose
    /// stand-in interpreter runs the body `body(stale_shim, sdk_root)` returns.
    #[cfg(target_os = "linux")]
    fn probe_runtime_with_stale_shim(
        body: impl FnOnce(&Path, &Path) -> String,
    ) -> Result<(tempfile::TempDir, VllmRuntime, PathBuf, PathBuf)> {
        let guard = tempfile::tempdir()?;
        let env = guard.path().to_path_buf();
        let bin = env.join("bin");
        fs::create_dir_all(&bin)?;
        let sdk = env.join("sdk");
        let compat_dir = env.join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir)?;
        let stale_shim = compat_dir.join("libnuma.so.1");
        std::os::unix::fs::symlink("/does/not/exist", &stale_shim)?;
        let python = stand_in_python(&bin, &body(&stale_shim, &sdk))?;
        let runtime = VllmRuntime {
            python_executable: Some(python),
            sdk_root: Some(sdk),
            ..VllmRuntime::for_test()
        };
        Ok((guard, runtime, compat_dir, stale_shim))
    }
    #[cfg(unix)]
    #[test]
    fn a_relative_interpreter_path_still_runs_the_probe() -> Result<()> {
        // Through `vllm_extension_import_problem` itself: the probe runs from the
        // interpreter's directory, so a relative program path would not spawn and
        // the check would silently report nothing.
        let dir = tempfile::tempdir_in(std::env::current_dir()?)?;
        stand_in_python(
            dir.path(),
            r#"echo '{"failures": [{"module": "vllm._C", "error": "x"}]}'"#,
        )?;
        let relative = Path::new(dir.path().file_name().expect("tempdir name")).join("python");
        assert!(relative.is_relative());
        let problem = vllm_extension_import_problem(&test_vllm_runtime(Some(relative), None));
        assert!(problem.is_some(), "a relative interpreter was never run");
        Ok(())
    }
    #[test]
    fn extension_check_is_silent_without_a_python_executable() {
        assert_eq!(
            vllm_extension_import_problem(&test_vllm_runtime(None, None)),
            None
        );
    }
    #[test]
    fn stop_scope_includes_vllm_workers() {
        assert_eq!(STOP_SCOPE, rocm_core::KillScope::Tree);
    }
    #[test]
    fn the_server_environment_points_at_the_managed_sdk_and_names_its_runtime() -> Result<()> {
        // These variables are what the nightly `serve-90` scenario reads back from
        // the running server process (`vllm_server_env::check_managed_env`).
        let root = PathBuf::from("/managed/sdk/_rocm_sdk_core");
        let bin = root.join("bin");
        let runtime = VllmRuntime {
            sdk_root: Some(root.clone()),
            sdk_bin: Some(bin.clone()),
            ..VllmRuntime::for_test()
        };
        let mut command = ProcessCommand::new("vllm");

        apply_therock_env_read_only(&mut command, &runtime)?;

        let env_of = |name: &str| {
            command
                .get_envs()
                .find(|(key, _)| *key == std::ffi::OsStr::new(name))
                .and_then(|(_, value)| value.map(PathBuf::from))
        };
        for name in ["ROCM_SDK_ROOT", "ROCM_PATH", "ROCM_HOME", "HIP_PATH"] {
            assert_eq!(env_of(name), Some(root.clone()), "{name}");
        }
        assert_eq!(env_of("ROCM_CLI_THEROCK_SDK_BIN"), Some(bin));
        assert_eq!(
            env_of("ROCM_CLI_THEROCK_RUNTIME_ID"),
            Some(PathBuf::from(&runtime.runtime_id))
        );
        Ok(())
    }
    #[test]
    #[cfg(target_os = "linux")]
    fn apply_therock_env_actually_runs_the_compat_shim_step() -> Result<()> {
        // The stale-numa-shim removal `ensure_therock_compat_shims` performs
        // does not depend on host state — it always removes a `libnuma.so.1`
        // symlink it finds — so assert on that as proof the call actually
        // happened. See `apply_therock_env_writes_libmpi_cxx_stub_when_needed`
        // below for the other half of that call, the mpi_cxx stub write,
        // which does depend on host state and needs its own oracle.
        let env = tempfile::tempdir()?;
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir)?;
        let stale_shim = compat_dir.join("libnuma.so.1");
        std::os::unix::fs::symlink("/does/not/exist", &stale_shim)?;

        let runtime = VllmRuntime {
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(env.path().join("sdk")),
            ..VllmRuntime::for_test()
        };
        let mut command = ProcessCommand::new("vllm");

        apply_therock_env(&mut command, &runtime)?;

        assert!(
            stale_shim.symlink_metadata().is_err(),
            "ensure_therock_compat_shims must have removed the stale numa shim"
        );
        Ok(())
    }
    #[test]
    #[cfg(target_os = "linux")]
    fn apply_therock_env_writes_libmpi_cxx_stub_when_needed() -> Result<()> {
        // Whether this host needs the `libmpi_cxx.so.40` stub depends on host
        // state this test does not control: a real `libmpi_cxx.so*` already
        // present, or no stub embedded at compile time (no C compiler on the
        // build host). Use `ensure_mpi_cxx_compat` itself as the oracle,
        // against a throwaway directory so probing does not touch the
        // directory this test actually asserts on. When it answers `None`
        // here, `apply_therock_env`'s own call cannot write a stub either, and
        // there is nothing this test can check on this host.
        let probe = tempfile::tempdir()?;
        if rocm_core::openmpi::ensure_mpi_cxx_compat(probe.path()).is_none() {
            return Ok(());
        }

        let env = tempfile::tempdir()?;
        let runtime = VllmRuntime {
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(env.path().join("sdk")),
            ..VllmRuntime::for_test()
        };
        let mut command = ProcessCommand::new("vllm");

        apply_therock_env(&mut command, &runtime)?;

        let compat_dir = env.path().join("rocm-cli-lib-compat");
        let stub = compat_dir.join("libmpi_cxx.so.40");
        assert!(
            stub.is_file(),
            "ensure_therock_compat_shims must have written the libmpi_cxx stub"
        );

        let ld_library_path = command
            .get_envs()
            .find_map(|(key, value)| (key == "LD_LIBRARY_PATH").then_some(value))
            .flatten()
            .expect("LD_LIBRARY_PATH set");
        assert!(
            std::env::split_paths(ld_library_path).any(|entry| entry == compat_dir),
            "ensure_therock_compat_shims's answer must reach LD_LIBRARY_PATH: \
             {ld_library_path:?} should contain {compat_dir:?}"
        );
        Ok(())
    }
    #[test]
    #[cfg(target_os = "linux")]
    fn apply_therock_env_excludes_a_leftover_stub_this_launch_does_not_need() -> Result<()> {
        // The opposite host state from
        // `apply_therock_env_writes_libmpi_cxx_stub_when_needed`, made
        // deterministic (rather than dependent on this host's own OpenMPI
        // install or compiler) by injecting the `ensure_mpi_cxx_compat`
        // answer through `apply_therock_env_with`: when this launch's probe
        // says no shim is needed, a stub some earlier run left behind in
        // `compat_dir` must not keep that directory on the loader path.
        let env = tempfile::tempdir()?;
        let runtime = VllmRuntime {
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(env.path().join("sdk")),
            ..VllmRuntime::for_test()
        };

        // Plant the leftover directly, bypassing `ensure_mpi_cxx_compat`:
        // this is what a prior launch leaves behind on a host that has since
        // gained a real `libmpi_cxx.so*`.
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir)?;
        fs::write(compat_dir.join("libmpi_cxx.so.40"), b"stale stub")?;

        let mut command = ProcessCommand::new("vllm");

        apply_therock_env_with(&mut command, &runtime, |_compat_dir| None)?;

        let ld_library_path = command
            .get_envs()
            .find_map(|(key, value)| (key == "LD_LIBRARY_PATH").then_some(value))
            .flatten()
            .expect("LD_LIBRARY_PATH set");
        assert!(
            !std::env::split_paths(ld_library_path).any(|entry| entry == compat_dir),
            "a leftover stub must not keep the compat dir on the loader path \
             when this launch does not need one: {ld_library_path:?} should \
             not contain {compat_dir:?}"
        );
        Ok(())
    }
    fn test_vllm_runtime(
        python_executable: Option<PathBuf>,
        rocm_sdk_version: Option<String>,
    ) -> VllmRuntime {
        VllmRuntime {
            runtime_id: "test".to_owned(),
            env_id: "test".to_owned(),
            python_executable,
            source: "test".to_owned(),
            rocm_sdk_version,
            ..VllmRuntime::for_test()
        }
    }
    #[test]
    fn vllm_venv_root_fails_without_a_python_executable() {
        let runtime = test_vllm_runtime(None, None);
        let error = vllm_venv_root(&runtime)
            .expect_err("no python executable")
            .to_string();
        assert!(error.contains("no python executable"), "{error}");
    }
    #[test]
    fn vllm_venv_root_derives_the_venv_from_bin_python() {
        let runtime = test_vllm_runtime(Some(PathBuf::from("/opt/venv/bin/python")), None);
        assert_eq!(
            vllm_venv_root(&runtime).unwrap(),
            PathBuf::from("/opt/venv")
        );
    }
    /// The runtime's venv is found by the rule every caller shares (see
    /// `rocm_core::runtime_python_env_root_for_executable`): an interpreter in
    /// an unrelated folder is refused, not mapped to that folder's parent,
    /// which would send the site-packages lookup into a folder that is not a
    /// venv.
    #[test]
    fn vllm_venv_root_needs_a_bin_or_scripts_folder() {
        for (python, expected) in [
            ("/opt/venv/bin/python", Some("/opt/venv")),
            ("/opt/venv/Scripts/python.exe", Some("/opt/venv")),
            ("/opt/venv/SCRIPTS/python.exe", Some("/opt/venv")),
            ("/opt/venv/tools/python", None),
            ("python", None),
            ("/python", None),
        ] {
            let runtime = test_vllm_runtime(Some(PathBuf::from(python)), None);
            let root = vllm_venv_root(&runtime);
            if let Some(expected) = expected {
                assert_eq!(root.unwrap(), PathBuf::from(expected), "{python}");
            } else {
                let error = root.expect_err(python).to_string();
                assert!(error.contains("is not inside a venv"), "{python}: {error}");
            }
        }
    }
    #[test]
    fn venv_site_packages_dir_finds_the_single_python3_dir() -> Result<()> {
        let venv = tempfile::tempdir()?;
        fs::create_dir_all(
            venv.path()
                .join("lib")
                .join("python3.12")
                .join("site-packages"),
        )?;
        let site_packages = venv_site_packages_dir(venv.path())?;
        assert_eq!(
            site_packages,
            venv.path()
                .join("lib")
                .join("python3.12")
                .join("site-packages")
        );
        Ok(())
    }
    #[test]
    fn venv_site_packages_dir_fails_with_zero_or_multiple_python3_dirs() -> Result<()> {
        let venv = tempfile::tempdir()?;
        fs::create_dir_all(venv.path().join("lib"))?;
        let error = venv_site_packages_dir(venv.path())
            .expect_err("no python3.* dir")
            .to_string();
        assert!(error.contains("no python3.*"), "{error}");

        fs::create_dir_all(venv.path().join("lib").join("python3.11"))?;
        fs::create_dir_all(venv.path().join("lib").join("python3.12"))?;
        let error = venv_site_packages_dir(venv.path())
            .expect_err("ambiguous python3.* dirs")
            .to_string();
        assert!(error.contains("found 2 python3.*"), "{error}");
        Ok(())
    }
    #[test]
    fn apply_vllm_rocm10_discover_env_sets_pythonpath_and_flash_attention_flag() -> Result<()> {
        let venv = tempfile::tempdir()?;
        fs::create_dir_all(
            venv.path()
                .join("lib")
                .join("python3.12")
                .join("site-packages"),
        )?;
        let runtime = test_vllm_runtime(
            Some(venv.path().join("bin").join("python")),
            Some("10.0.0".to_owned()),
        );
        let mut command = ProcessCommand::new("vllm");
        apply_vllm_rocm10_discover_env(&mut command, &runtime)?;

        let pythonpath = command
            .get_envs()
            .find_map(|(key, value)| (key == "PYTHONPATH").then_some(value))
            .flatten()
            .expect("PYTHONPATH set");
        let expected_entry = venv
            .path()
            .join("lib")
            .join("python3.12")
            .join("site-packages")
            .join("_rocm_sdk_core")
            .join("share")
            .join("amd_smi");
        assert!(
            std::env::split_paths(pythonpath).any(|entry| entry == expected_entry),
            "{pythonpath:?} should contain {expected_entry:?}"
        );

        let flag = command
            .get_envs()
            .find_map(|(key, value)| (key == "FLASH_ATTENTION_TRITON_AMD_ENABLE").then_some(value))
            .flatten();
        assert_eq!(flag, Some(std::ffi::OsStr::new("TRUE")));
        Ok(())
    }
    #[test]
    fn apply_therock_env_dispatches_to_discover_env_for_a_discover_rocm_sdk_version() -> Result<()>
    {
        let venv = tempfile::tempdir()?;
        fs::create_dir_all(
            venv.path()
                .join("lib")
                .join("python3.12")
                .join("site-packages"),
        )?;
        let runtime = test_vllm_runtime(
            Some(venv.path().join("bin").join("python")),
            Some("10.0.0".to_owned()),
        );
        let mut command = ProcessCommand::new("vllm");
        apply_therock_env(&mut command, &runtime)?;

        let flag = command
            .get_envs()
            .find_map(|(key, value)| (key == "FLASH_ATTENTION_TRITON_AMD_ENABLE").then_some(value))
            .flatten();
        assert_eq!(flag, Some(std::ffi::OsStr::new("TRUE")));
        Ok(())
    }

    /// Spawn `sh -c script`, which prints one line once it is ready, and return
    /// the child with that line.
    #[cfg(target_os = "linux")]
    fn spawn_ready(script: &str) -> (std::process::Child, String) {
        use std::io::BufRead;
        let mut child = ProcessCommand::new("sh")
            .args(["-c", script])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn test child");
        let mut line = String::new();
        std::io::BufReader::new(child.stdout.take().expect("piped stdout"))
            .read_line(&mut line)
            .expect("read readiness line");
        (child, line.trim().to_owned())
    }

    /// `SIGKILL` `identity` if it is still that process, so a failing test does
    /// not leave a stray process behind.
    #[cfg(target_os = "linux")]
    fn kill_if_running(identity: &rocm_core::ProcessIdentity) {
        if rocm_core::identity_state(identity) == rocm_core::IdentityState::Matches {
            let _ = ProcessCommand::new("kill")
                .args(["-KILL", &identity.pid.to_string()])
                .status();
        }
    }

    /// The `sh` script for a server that ignores `SIGTERM` and has a worker that
    /// ignores it too (`SIG_IGN` survives `exec`). The inner shell prints its
    /// PID once it runs, which is after the outer trap is set.
    #[cfg(target_os = "linux")]
    const TRAPPING_TREE: &str = r#"trap '' TERM; sh -c "echo \$\$; exec sleep 300" & wait"#;

    /// Run `teardown` on a fresh [`TRAPPING_TREE`] in a thread, bounded so a
    /// teardown that hangs fails the test instead, and return the reaped server's
    /// exit status, whether the worker is gone, and how long the teardown took.
    #[cfg(target_os = "linux")]
    fn tear_down_trapping_tree(
        bound: Duration,
        teardown: impl FnOnce(&mut std::process::Child) + Send + 'static,
    ) -> (std::process::ExitStatus, bool, Duration) {
        let (mut child, worker_pid) = spawn_ready(TRAPPING_TREE);
        let worker = rocm_core::ProcessIdentity::capture(worker_pid.parse().expect("worker pid"));
        let server = rocm_core::ProcessIdentity::capture(child.id());
        let (done, finished) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let started = Instant::now();
            teardown(&mut child);
            let _ = done.send(started.elapsed());
            child
        });
        let elapsed = finished.recv_timeout(bound);
        if elapsed.is_err() {
            // Unblock the teardown's `wait` so the test fails rather than hangs.
            kill_if_running(&worker);
            kill_if_running(&server);
        }
        let mut child = thread.join().expect("teardown thread");
        let worker_gone = matches!(
            rocm_core::identity_state(&worker),
            rocm_core::IdentityState::Gone | rocm_core::IdentityState::Recycled
        );
        kill_if_running(&worker);
        let elapsed =
            elapsed.unwrap_or_else(|_| panic!("the teardown did not return within {bound:?}"));
        let status = child
            .try_wait()
            .expect("try_wait")
            .expect("the teardown reaps the server");
        (status, worker_gone, elapsed)
    }

    /// The server's output reaches the log through [`attach_service_log`], and a
    /// line appended meanwhile, as a stop does, is still there after the
    /// server's next write: its handle appends rather than keeping its own
    /// offset.
    #[cfg(unix)]
    #[test]
    fn a_line_appended_beside_the_servers_log_handle_survives_its_next_write() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("svc.log");
        let go = dir.path().join("go");
        fs::write(&log, "an earlier run\n").expect("plant an old log");
        let mut command = ProcessCommand::new("sh");
        command
            .args([
                "-c",
                r#"echo serving; while [ ! -e "$1" ]; do sleep 0.05; done; echo shutting down"#,
                "sh",
            ])
            .arg(&go);
        attach_service_log(&mut command, &log).expect("attach the log");
        let mut child = command.spawn().expect("spawn sh");
        // Wait until the server has written its first line.
        let started = Instant::now();
        while fs::read_to_string(&log).expect("read log").is_empty() {
            assert!(started.elapsed() < Duration::from_secs(10), "no output");
            std::thread::sleep(Duration::from_millis(20));
        }

        rocm_core::append_to_service_log(&log, "rocm: a stop was requested");
        fs::write(&go, "").expect("let the server go on");
        child.wait().expect("wait");

        assert_eq!(
            fs::read_to_string(&log).expect("read log"),
            "serving\nrocm: a stop was requested\nshutting down\n",
            "the log starts over for the run, and the note survives"
        );
    }

    /// `serve_http`'s part after readiness, with a real server that is killed
    /// from outside: the log ends with how it ended and the state reads `failed`.
    #[cfg(unix)]
    #[test]
    fn a_ready_server_killed_from_outside_is_noted_in_the_log_and_recorded_failed() {
        use std::os::unix::process::ExitStatusExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let (log, state) = (dir.path().join("svc.log"), dir.path().join("state.json"));
        let mut command = ProcessCommand::new("sh");
        command.args(["-c", "echo serving; kill -KILL $$"]);
        attach_service_log(&mut command, &log).expect("attach the log");
        let mut child = command.spawn().expect("spawn sh");

        let status =
            wait_for_ready_server_to_end(&mut child, &state, Some(&log)).expect("wait for it");

        assert_eq!(status.signal(), Some(9), "{status}");
        let text = fs::read_to_string(&log).expect("read log");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.first(), Some(&"serving"), "{text}");
        assert_eq!(lines.len(), 2, "{text}");
        assert!(
            lines[1].starts_with("rocm: vLLM server (pid ")
                && lines[1].ends_with("signal: 9 (SIGKILL)"),
            "{text}"
        );
        let state = crate::state::read_service_state(&state).expect("state");
        assert_eq!(state["status"], "failed");
    }

    /// A clean exit is recorded `stopped`, and a server without a log path still
    /// has its end recorded: the note is bookkeeping and never the record.
    #[cfg(unix)]
    #[test]
    fn a_ready_server_that_exits_cleanly_is_recorded_stopped_with_or_without_a_log() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = dir.path().join("state.json");
        let mut child = ProcessCommand::new("sh")
            .args(["-c", "exit 0"])
            .spawn()
            .expect("spawn sh");

        let status = wait_for_ready_server_to_end(&mut child, &state, None).expect("wait");

        assert!(status.success(), "{status}");
        let recorded = crate::state::read_service_state(&state).expect("state");
        assert_eq!(recorded["status"], "stopped");

        let log = dir.path().join("svc.log");
        let mut command = ProcessCommand::new("sh");
        command.args(["-c", "echo serving; exit 0"]);
        attach_service_log(&mut command, &log).expect("attach the log");
        let mut child = command.spawn().expect("spawn sh");

        let status = wait_for_ready_server_to_end(&mut child, &state, Some(&log)).expect("wait");

        assert!(status.success(), "{status}");
        let text = fs::read_to_string(&log).expect("read log");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.first(), Some(&"serving"), "{text}");
        assert_eq!(lines.len(), 2, "{text}");
        assert!(
            lines[1].starts_with("rocm: vLLM server (pid ") && lines[1].ends_with("exit status: 0"),
            "{text}"
        );
        let recorded = crate::state::read_service_state(&state).expect("state");
        assert_eq!(recorded["status"], "stopped");
    }

    /// The exit status of a real process that runs `script` under `sh`.
    #[cfg(unix)]
    fn exit_status_of(script: &str) -> std::process::ExitStatus {
        ProcessCommand::new("sh")
            .args(["-c", script])
            .status()
            .expect("run sh")
    }

    /// A server killed from outside, as the out-of-memory killer does, is named
    /// by its signal; one that exits on its own is named by its code. The two
    /// are what the service log could not tell apart before.
    #[cfg(unix)]
    #[test]
    fn the_exit_note_names_the_signal_of_a_killed_server_and_the_code_of_one_that_exited() {
        let killed = ready_server_exit_note(
            4242,
            Duration::from_millis(12_900),
            exit_status_of("kill -KILL $$"),
        );
        assert_eq!(
            killed,
            "rocm: vLLM server (pid 4242) ended 12s after it reported ready: signal: 9 (SIGKILL)"
        );

        let exited = ready_server_exit_note(7, Duration::ZERO, exit_status_of("exit 3"));
        assert_eq!(
            exited,
            "rocm: vLLM server (pid 7) ended 0s after it reported ready: exit status: 3"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_exit_note_is_appended_after_what_the_server_printed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("svc.log");
        fs::write(&log, "INFO Application startup complete.\n").expect("write log");

        note_ready_server_exit(
            Some(&log),
            4242,
            Duration::from_secs(5),
            exit_status_of("kill -TERM $$"),
        );

        let text = fs::read_to_string(&log).expect("read log");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.first(), Some(&"INFO Application startup complete."));
        assert_eq!(lines.len(), 2, "{text}");
        assert!(lines[1].ends_with("signal: 15 (SIGTERM)"), "{text}");
    }

    /// A service without a log, or whose log cannot be opened, ends the same way
    /// it always did: the note is bookkeeping and never an error.
    #[cfg(unix)]
    #[test]
    fn the_exit_note_is_skipped_without_a_writable_log() {
        let dir = tempfile::tempdir().expect("tempdir");
        note_ready_server_exit(None, 1, Duration::ZERO, exit_status_of("exit 0"));
        // A directory where the log should be: opening it for append fails.
        note_ready_server_exit(
            Some(dir.path()),
            1,
            Duration::ZERO,
            exit_status_of("exit 0"),
        );
        assert!(
            fs::read_dir(dir.path()).expect("read dir").next().is_none(),
            "nothing was written"
        );

        // The same call on a log that can be written does write, so the skip
        // above is a failed attempt and not a call that does nothing.
        let log = dir.path().join("svc.log");
        fs::write(&log, "").expect("plant a log");
        note_ready_server_exit(Some(&log), 1, Duration::ZERO, exit_status_of("exit 0"));
        let text = fs::read_to_string(&log).expect("read log");
        assert!(
            text.starts_with("rocm: vLLM server (pid 1) ended 0s") && text.ends_with('\n'),
            "{text:?}"
        );
    }

    /// The readiness-failure teardown with a real stop and a short grace: a
    /// server that ignores `SIGTERM`, and its worker, are killed, the teardown
    /// returns within about twice the grace period, and the service is recorded
    /// as failed.
    #[cfg(target_os = "linux")]
    #[test]
    fn fail_unready_server_kills_a_tree_that_ignores_sigterm_and_records_failed() {
        use std::os::unix::process::ExitStatusExt;
        let grace = Duration::from_millis(500);
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("state.json");
        let thread_state_path = state_path.clone();

        let (status, worker_gone, _) =
            // The margin is wide: the bound only turns a hang into a failure, and a
            // loaded host can be slow to run the stop.
            tear_down_trapping_tree(grace * 2 + Duration::from_secs(10), move |child| {
                fail_unready_server_with(child, &thread_state_path, |pid| {
                    stop_spawned_server(pid, grace)
                });
            });

        assert_eq!(status.signal(), Some(9), "{status}");
        assert!(
            worker_gone,
            "the worker under the server must be stopped too"
        );
        let state = crate::state::read_service_state(&state_path).expect("state");
        assert_eq!(state["status"], "failed");
    }

    /// `fail_unready_server` itself, as `serve_http` calls it: the production
    /// grace passes before the escalation, then the tree is killed and the
    /// service recorded as failed. Takes about [`STOP_GRACE`].
    #[cfg(target_os = "linux")]
    #[test]
    fn fail_unready_server_escalates_after_the_stop_grace() {
        use std::os::unix::process::ExitStatusExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("state.json");
        let thread_state_path = state_path.clone();

        let (status, worker_gone, elapsed) =
            tear_down_trapping_tree(STOP_GRACE * 2 + Duration::from_secs(5), move |child| {
                fail_unready_server(child, &thread_state_path);
            });

        assert!(
            elapsed >= STOP_GRACE,
            "the server must get the whole stop grace before SIGKILL: {elapsed:?}"
        );
        assert_eq!(status.signal(), Some(9), "{status}");
        assert!(
            worker_gone,
            "the worker under the server must be stopped too"
        );
        let state = crate::state::read_service_state(&state_path).expect("state");
        assert_eq!(state["status"], "failed");
    }

    /// A server the readiness poll already reaped is not signalled: its PID may
    /// belong to another process by now.
    #[cfg(target_os = "linux")]
    #[test]
    fn fail_unready_server_does_not_signal_a_server_the_readiness_poll_reaped() {
        let mut child = ProcessCommand::new("true")
            .stdin(Stdio::null())
            .spawn()
            .expect("spawn test child");
        let deadline = Instant::now() + Duration::from_secs(5);
        while child.try_wait().expect("try_wait").is_none() {
            assert!(Instant::now() < deadline, "the child did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("state.json");
        let mut signalled = Vec::new();

        fail_unready_server_with(&mut child, &state_path, |pid| {
            signalled.push(pid);
            rocm_core::TerminationOutcome::Forced
        });

        assert!(
            signalled.is_empty(),
            "a reaped server's PID must not be signalled: {signalled:?}"
        );
        let state = crate::state::read_service_state(&state_path).expect("state");
        assert_eq!(state["status"], "failed");
    }

    /// What `fail_unready_server` writes to stderr, read from the real stderr of
    /// a process running it, together with the state it describes. The test
    /// re-runs itself in a child process (selected by an environment variable),
    /// because a warning on this process's stderr cannot be read back here.
    ///
    /// - A stop that sends nothing and reports `Unverified` is warned about, and
    ///   the server is then killed and reaped rather than waited on.
    /// - A state file that cannot be written is warned about, and the teardown
    ///   still completes.
    /// - A confirmed stop is not warned about and is not followed by a kill, and
    ///   the server is reaped before the teardown returns.
    #[cfg(target_os = "linux")]
    #[test]
    fn fail_unready_server_reports_on_stderr_and_kills_a_server_it_could_not_confirm_stopped() {
        use std::os::unix::process::ExitStatusExt;
        const ARM: &str = "ROCM_TEST_VLLM_UNREADY_TEARDOWN_ARM";
        if let Some(dir) = std::env::var_os(ARM) {
            let dir = std::path::PathBuf::from(dir);
            // Bounded, so a teardown that fails to kill it ends within 30 s
            // instead of hanging the parent.
            let (mut child, _) = spawn_ready("echo ready; exec sleep 30");
            let pid = child.id();
            let state_path = dir.join("state.json");
            fail_unready_server_with(&mut child, &state_path, |_| {
                rocm_core::TerminationOutcome::Unverified
            });
            let signal = child
                .try_wait()
                .expect("try_wait")
                .and_then(|status| status.signal());
            // On lines of their own: the harness has already printed the test's
            // name without a line break.
            println!("\nunverified={pid} signal={signal:?}");

            // A state path that is a directory cannot be written as a file.
            let (mut child, _) = spawn_ready("echo ready; exec sleep 30");
            let unwritable = dir.join("unwritable");
            std::fs::create_dir(&unwritable).expect("create the unwritable path");
            fail_unready_server_with(&mut child, &unwritable, |pid| {
                stop_spawned_server(pid, Duration::from_millis(500))
            });
            println!(
                "\nunwritable reaped={}",
                child.try_wait().expect("try_wait").is_some()
            );

            // A confirmed stop that leaves the server to exit by itself, with a
            // status only that exit produces: a kill would end it with signal 9,
            // and a teardown that did not wait would return while it still runs.
            let (mut child, _) = spawn_ready("echo ready; sleep 1; exit 7");
            let pid = child.id();
            fail_unready_server_with(&mut child, &dir.join("confirmed.json"), |_| {
                rocm_core::TerminationOutcome::Graceful
            });
            let status = child
                .try_wait()
                .expect("try_wait")
                .map(|status| (status.code(), status.signal()));
            println!("\nconfirmed={pid} status={status:?}");
            return;
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let output = ProcessCommand::new(std::env::current_exe().expect("current test executable"))
            .args([
                "process::tests::fail_unready_server_reports_on_stderr_and_kills_a_server_it_could_not_confirm_stopped",
                "--exact",
                "--nocapture",
            ])
            .env(ARM, dir.path())
            .stdin(Stdio::null())
            .output()
            .expect("re-run the test arm in a child process");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        let pid: u32 = stdout
            .lines()
            .find_map(|line| line.strip_prefix("unverified="))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|pid| pid.parse().ok())
            .unwrap_or_else(|| panic!("no unverified= line in: {stdout}"));

        assert!(
            stdout.contains(&format!("unverified={pid} signal=Some(9)")),
            "a server whose stop was not confirmed is killed: {stdout}"
        );
        assert!(
            stderr.contains(&format!(
                "Warning: process {pid} was not confirmed stopped: its identity could not be \
                 confirmed, so it was not signalled. Killing it; processes under it are not \
                 reached by that kill."
            )),
            "{stderr}"
        );
        let state =
            crate::state::read_service_state(&dir.path().join("state.json")).expect("state");
        assert_eq!(state["status"], "failed");

        let confirmed: u32 = stdout
            .lines()
            .find_map(|line| line.strip_prefix("confirmed="))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|pid| pid.parse().ok())
            .unwrap_or_else(|| panic!("no confirmed= line in: {stdout}"));
        assert!(
            stdout.contains(&format!(
                "confirmed={confirmed} status=Some((Some(7), None))"
            )),
            "a confirmed stop is neither followed by a kill nor left unreaped: {stdout}"
        );
        assert!(
            !stderr.contains(&format!("process {confirmed} was not confirmed stopped")),
            "a confirmed stop must not warn: {stderr}"
        );
        let state =
            crate::state::read_service_state(&dir.path().join("confirmed.json")).expect("state");
        assert_eq!(state["status"], "failed");

        assert!(stdout.contains("unwritable reaped=true"), "{stdout}");
        assert!(
            stderr.contains(&format!(
                "Warning: could not record the vLLM service as failed in {}",
                dir.path().join("unwritable").display()
            )),
            "{stderr}"
        );
    }
    /// Runs the bind options script on the real `python3` against a throwaway
    /// `vllm` package whose `entrypoints/server.py` holds `source`, and returns the
    /// line it prints with the throwaway directory's path left out.
    #[cfg(unix)]
    fn bind_options_for_fake_vllm(source: &str) -> Result<String> {
        let dir = tempfile::tempdir()?;
        let line = bind_options_line_in(dir.path(), source)?;
        let root = dir.path().join("vllm");
        assert!(line.contains(&root.display().to_string()), "{line}");
        Ok(line.replace(&root.display().to_string(), "<vllm>"))
    }
    /// The line the bind options script prints for a throwaway `vllm` package
    /// under `parent`, as it prints it.
    #[cfg(unix)]
    fn bind_options_line_in(parent: &Path, source: &str) -> Result<String> {
        let entrypoints = parent.join("vllm").join("entrypoints");
        fs::create_dir_all(&entrypoints)?;
        fs::write(
            parent.join("vllm").join("__init__.py"),
            "raise RuntimeError('imported')",
        )?;
        fs::write(entrypoints.join("server.py"), source)?;
        let output = ProcessCommand::new("python3")
            .arg("-c")
            .arg(VLLM_BIND_OPTIONS_SCRIPT)
            .env("PYTHONPATH", parent)
            .output()?;
        assert!(output.status.success(), "{output:?}");
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    }
    /// A package under a long installation path, which the evidence line's bound
    /// must not turn into a line without the options.
    #[cfg(unix)]
    #[test]
    fn a_long_installation_path_does_not_cut_the_options_out_of_the_evidence() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let parent = dir.path().join("a".repeat(120)).join("b".repeat(120));
        let source = "import socket\n\
            def create_server_socket(addr):\n    s = socket.socket()\n\
            \x20   s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n    return s\n";
        let line = bind_options_line_in(&parent, source)?;
        assert!(
            line.chars().count() > VLLM_BIND_OPTIONS_STDERR_KEPT,
            "{line}"
        );
        let kept = evidence_text(&line);
        assert!(
            kept.starts_with("SO_REUSEADDR set, SO_REUSEPORT not set"),
            "{kept}"
        );
        // The same for a package whose source has no such function.
        let line = bind_options_line_in(&parent, "x = 1\n")?;
        assert!(
            evidence_text(&line).starts_with("no create_server_socket under vllm/entrypoints"),
            "{line}"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_bind_options_probe_reads_the_option_from_the_function_that_makes_the_socket()
    -> Result<()> {
        // `SO_REUSEPORT` is set in a function before it and in one after it: not
        // charged to `create_server_socket`, which sets `SO_REUSEADDR` itself.
        let set = "import socket\n\
            def other():\n    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n\
            def create_server_socket(addr):\n    s = socket.socket()\n\
            \x20   s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n    s.bind(addr)\n    return s\n\
            def later():\n    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n";
        assert_eq!(
            bind_options_for_fake_vllm(set)?,
            "SO_REUSEADDR set, SO_REUSEPORT not set (read from the source of vllm unknown \
             version, not observed on the running server: create_server_socket in \
             entrypoints/server.py, installed at <vllm>)"
        );
        let unset = "import socket\n\
            def create_server_socket(addr):\n    s = socket.socket()\n    s.bind(addr)\n    return s\n\
            def later():\n    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n";
        assert_eq!(
            bind_options_for_fake_vllm(unset)?,
            "SO_REUSEADDR not set, SO_REUSEPORT not set (read from the source of vllm unknown \
             version, not observed on the running server: create_server_socket in \
             entrypoints/server.py, installed at <vllm>)"
        );
        // The package's `__init__` raises, so reading the source never imported it.
        assert!(
            bind_options_for_fake_vllm("x = 1\n")?
                .starts_with("no create_server_socket under vllm/entrypoints (vllm ")
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_bind_options_probe_counts_calls_and_not_words() -> Result<()> {
        // A comment, a docstring and a string are not calls; a decorated or an
        // `async` definition is still found; a statement after the function is not
        // charged to it; an option set under a condition says so.
        let source = "import functools, socket\n\
            @functools.cache\n\
            async def create_server_socket(addr, reuse_port):\n\
            \x20   '''Sets SO_REUSEADDR, they say.'''\n\
            \x20   # s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
            \x20   note = 'SO_REUSEADDR'\n\
            \x20   if reuse_port:\n\
            \x20       s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)\n\
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n";
        assert_eq!(
            bind_options_for_fake_vllm(source)?,
            "SO_REUSEADDR not set, SO_REUSEPORT set conditionally (read from the source of \
             vllm unknown version, not observed on the running server: create_server_socket \
             in entrypoints/server.py, installed at <vllm>)"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_bind_options_evidence_says_why_when_it_has_no_line() -> Result<()> {
        let dir = tempfile::tempdir()?;
        assert_eq!(
            vllm_bind_options_evidence(&test_vllm_runtime(None, None)),
            "no python interpreter is recorded for this vLLM runtime"
        );
        let python = dir.path().join("python");
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\necho 'Traceback: it broke' >&2\nexit 3\n",
        )?;
        let evidence = vllm_bind_options_evidence(&test_vllm_runtime(Some(python), None));
        assert!(
            evidence.starts_with("the bind options probe exited with code 3: ")
                && evidence.ends_with(": Traceback: it broke"),
            "{evidence}"
        );
        // An interpreter that cannot be started: the cause, not only the context.
        let evidence = vllm_bind_options_evidence(&test_vllm_runtime(
            Some(dir.path().join("no-such-python")),
            None,
        ));
        assert!(
            evidence.starts_with("the bind options probe did not run: ")
                && evidence.contains("No such file or directory"),
            "{evidence}"
        );
        // What another program printed is one bounded line, not log lines.
        let noisy = dir.path().join("python-noisy");
        rocm_core::fake_executable::write_fake_executable(
            &noisy,
            "#!/bin/sh\nprintf 'line one\\nrocm: forged\\n' >&2\nexit 3\n",
        )?;
        let evidence = vllm_bind_options_evidence(&test_vllm_runtime(Some(noisy), None));
        assert!(!evidence.contains('\n'), "{evidence:?}");
        assert_eq!(
            evidence_text(&"x".repeat(500)).len(),
            VLLM_BIND_OPTIONS_STDERR_KEPT
        );
        // The line a probe prints is bounded and has no control sequences either.
        let loud = dir.path().join("python-loud");
        rocm_core::fake_executable::write_fake_executable(
            &loud,
            format!("#!/bin/sh\nprintf 'vllm \\033[31m{}\\n'\n", "x".repeat(500)),
        )?;
        let evidence = vllm_bind_options_evidence(&test_vllm_runtime(Some(loud), None));
        assert_eq!(evidence.len(), VLLM_BIND_OPTIONS_STDERR_KEPT, "{evidence}");
        assert!(evidence.starts_with("vllm x"), "{evidence}");
        let python = dir.path().join("python-out");
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\n[ \"$1\" = \"-c\" ] || exit 97\necho 'SO_REUSEADDR set, SO_REUSEPORT not set (vllm 9 at /v: create_server_socket in a.py)'\n",
        )?;
        assert_eq!(
            vllm_bind_options_evidence(&test_vllm_runtime(Some(python), None)),
            "SO_REUSEADDR set, SO_REUSEPORT not set (vllm 9 at /v: create_server_socket in a.py)"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_bind_options_evidence_gives_up_on_a_hung_probe() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let python = dir.path().join("python");
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\n[ \"$1\" = \"-c\" ] || exit 97\nexec sleep 30\n",
        )?;
        let started = Instant::now();
        let evidence = vllm_bind_options_evidence_within(
            &test_vllm_runtime(Some(python), None),
            Duration::from_millis(200),
        );
        assert!(
            evidence.starts_with("the bind options probe did not run: "),
            "{evidence}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the probe was not stopped at its deadline"
        );
        Ok(())
    }
    #[cfg(unix)]
    #[test]
    fn the_service_log_starts_with_the_handover_then_the_probe_then_the_last_snapshot() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let python = dir.path().join("python");
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\necho 'vllm 9: probe line'\n",
        )?;
        let runtime = test_vllm_runtime(Some(python), None);
        let log_path = dir.path().join("service.log");
        // The order a launch runs in: the log is started afresh (a log left by an
        // earlier launch is not appended to), the evidence is written, and then the
        // server spawns and writes through the handle it was given.
        let launch = |handover: Option<&str>| -> Result<()> {
            fs::write(&log_path, "stale line from an earlier launch\n")?;
            let mut server = ProcessCommand::new("sh");
            server.args(["-c", "echo 'server output'"]);
            attach_service_log(&mut server, &log_path)?;
            write_bind_evidence(&log_path, &keyed_launch_request(), &runtime, handover);
            assert!(server.spawn()?.wait()?.success());
            Ok(())
        };
        // Text from the environment: an escape sequence and a line with no prefix.
        let handover = "rocm: socket snapshot, from the CLI:\n\u{1b}[31mport 8000: nothing\n";
        launch(Some(handover))?;
        let text = fs::read_to_string(&log_path)?;
        let lines: Vec<&str> = text.lines().collect();
        assert!(!text.contains("stale line"), "{text}");
        assert_eq!(
            lines[..4],
            [
                rocm_core::port_sockets::LOG_HEAD_LEGEND,
                "rocm: socket snapshot, from the CLI:",
                "rocm: port 8000: nothing",
                "rocm: vllm 9: probe line",
            ],
            "{text}"
        );
        assert_eq!(
            lines[4], "rocm: socket snapshot, just before the vLLM server starts:",
            "{text}"
        );
        assert!(lines[5].starts_with("rocm: port 8000: "), "{text}");
        // The legend says the engine's own output follows the rocm lines, and it does.
        assert_eq!(lines.last(), Some(&"server output"), "{text}");
        assert!(
            lines[..lines.len() - 1]
                .iter()
                .all(|line| line.starts_with(rocm_core::port_sockets::LOG_LINE_PREFIX)),
            "{text}"
        );
        // Without a handover there is no snapshot block from the CLI, and nothing
        // else changes: the legend still comes first.
        launch(None)?;
        let text = fs::read_to_string(&log_path)?;
        assert!(
            text.starts_with(&format!(
                "{}\nrocm: vllm 9: probe line\n",
                rocm_core::port_sockets::LOG_HEAD_LEGEND
            )),
            "{text}"
        );
        Ok(())
    }
    /// The handed-over text comes from the environment: whatever is set there is
    /// written only as bounded `rocm: ` lines with no control sequences.
    #[test]
    fn the_handover_is_written_as_bounded_prefixed_lines() {
        let handover = format!(
            "rocm: socket snapshot, from the CLI:\n\u{1b}[31munprefixed\u{1b}[0m\n{}\n",
            "y".repeat(1000)
        );
        let lines = handover_log_lines(&handover);
        let lines: Vec<&str> = lines.lines().collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0], "rocm: socket snapshot, from the CLI:");
        assert_eq!(lines[1], "rocm: unprefixed");
        assert!(lines[2].starts_with("rocm: yyy"), "{}", lines[2]);
        assert_eq!(
            lines[2].len(),
            "rocm: ".len() + HANDOVER_LINE_CHARS_KEPT,
            "{}",
            lines[2]
        );
    }

    #[test]
    fn a_handover_with_very_many_lines_is_cut_at_the_line_cap() {
        let handover = "line\n".repeat(HANDOVER_LINES_KEPT * 5);
        let written = handover_log_lines(&handover);
        assert_eq!(written.lines().count(), HANDOVER_LINES_KEPT, "{written}");
    }

    #[test]
    fn the_server_does_not_inherit_the_cli_s_port_snapshot() -> Result<()> {
        let runtime = test_vllm_runtime(None, None);
        let command = vllm_server_command(
            &keyed_launch_request(),
            &runtime,
            None,
            || Ok(PathBuf::new()),
            false,
        )?;
        // Removed is recorded as an override with no value.
        assert!(
            command.get_envs().any(|(name, value)| {
                name == rocm_engine_protocol::HANDOVER_PORT_SNAPSHOT_ENV && value.is_none()
            }),
            "{:?}",
            command.get_envs().collect::<Vec<_>>()
        );
        Ok(())
    }
}
