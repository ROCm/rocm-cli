// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Model resolution and the direct serve route: a packaged `llama-server` run on a GGUF file.
//!
//! Resolves Hugging Face checkpoints and GGUF files (including a registered model name through
//! the installed Lemonade catalog), chooses which route a name serves by (`serving_route`), and
//! runs `serve_direct_llama_server` with its readiness wait. The wait is bounded by the CLI's
//! startup deadline and by how long the server log stays silent, ends at once when the server
//! exits, and fails with the log tail (escape sequences and `\r` progress frames reduced by
//! `quoted_startup_log_tail` in `process.rs`). Only this route stops a silent server; the router
//! route (`router_serve.rs`) does not. The ready state it writes publishes the ROCm version of
//! the backend that is serving.

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, format_http_base_url, http_get_text_with_auth, runtime_home_dir};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command as ProcessCommand, ExitStatus, Stdio};
use std::time::Duration;

use crate::install::{LemonadeInstallManifest, LemonadeRuntime};
use crate::llamacpp_backend::{backend_server_dirs, find_llama_server_binary_for_backend};
use crate::process::{
    LemonadeProcessEnvironment, LogMode, ServerProcess, apply_environment_vars,
    describe_exit_status, hide_child_console_window, lemonade_process_environment_vars,
    query_chat_smoke_endpoint, quoted_startup_log_tail, run_lemonade_pull_with_parent,
    spawn_lemond_with_parent, wait_for_lemonade_cli_status_with_parent,
};
use crate::runtime_dir::ParentRuntimeEnvironment;
use crate::state::{
    free_local_port, mark_json_status, merge_json_state, resolve_lemonade_model_ref, terminate_pid,
    write_running_state,
};
use crate::{DEFAULT_HOST, ROCM_BACKEND_NAME, ServeHttpRequest};

/// Direct serving is only available for a local GGUF or an exact checkpoint.
/// Unsupported registered recipes stay on the Lemonade router path.
#[derive(Debug)]
pub(crate) enum DirectLlamaModel {
    Local(PathBuf),
    Checkpoint(HfCheckpoint),
}

#[derive(Debug)]
pub(crate) enum ServeRoute {
    Direct {
        model: DirectLlamaModel,
        server: PathBuf,
    },
    Router {
        model_ref: String,
    },
}

/// Choose the serving path before downloading or launching a server.
pub(crate) fn serving_route(
    manifest: &LemonadeInstallManifest,
    request: &ServeHttpRequest,
    is_linux: bool,
) -> Result<ServeRoute> {
    crate::device_policy::require_gpu_required(&request.device_policy)?;
    let explicit_checkpoint = parse_hf_checkpoint(&request.model_ref).is_some();
    // Windows serves a registered name through the router on purpose: direct
    // serving passes `-m`, `--n-gpu-layers`, `--alias` and the recipe flags, and does
    // not apply the router's per-model launch defaults, so only an explicit
    // checkpoint is served directly there.
    if (is_linux || explicit_checkpoint)
        && let Some(model) = resolve_direct_llama_model(manifest, &request.model_ref)?
        && let Some(server) = direct_serve_binary(manifest)
    {
        return Ok(ServeRoute::Direct { model, server });
    }
    if explicit_checkpoint {
        if manifest.backend_recipe != crate::LLAMACPP_RECIPE {
            bail!(
                "selected Lemonade recipe `{}` does not support direct HF checkpoint serving; a GPU llama.cpp recipe is required",
                manifest.backend_recipe
            );
        }
        if backend_server_dirs(&manifest.backend_name).is_none() {
            bail!(
                "selected Lemonade backend `{}` does not support GPU direct serving; no CPU fallback is used",
                manifest.backend_name
            );
        }
        // The backend is a supported GPU one, so only its binary is absent. A
        // reinstall re-extracts the runtime and reinstalls the best backend, which
        // restores the file whatever state Lemonade recorded for it.
        bail!(
            "no selected GPU llama-server backend `{}` is installed under {} for direct serving of `{}`; run `{}` to restore it",
            manifest.backend_name,
            manifest.runtime_dir.display(),
            request.model_ref,
            crate::REINSTALL_LEMONADE_COMMAND
        );
    }
    Ok(ServeRoute::Router {
        model_ref: resolve_lemonade_model_ref(&request.model_ref),
    })
}

/// The direct route still open after the router failed to load or verify a
/// model: Linux only, a model the registry resolves to a safe checkpoint, and the
/// llama-server of the backend Lemonade selected (read from the manifest the
/// router serve updated). A CPU or unknown backend never yields a server, so this
/// cannot become a CPU fallback.
pub(crate) fn direct_fallback_route(
    manifest: &LemonadeInstallManifest,
    request: &ServeHttpRequest,
    is_linux: bool,
) -> Option<(DirectLlamaModel, PathBuf)> {
    if !is_linux {
        return None;
    }
    let model = resolve_direct_llama_model(manifest, &request.model_ref)
        .ok()
        .flatten()?;
    let server = direct_serve_binary(manifest)?;
    Some((model, server))
}

/// Serve directly after the router failed to load or verify the model, or return
/// the router's error unchanged when no direct route is open. The line it prints
/// and logs names the backend taken from the server path it launches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_direct_after_router_failure(
    paths: &AppPaths,
    request: &ServeHttpRequest,
    runtime: &LemonadeRuntime,
    process_env: &LemonadeProcessEnvironment,
    log_path: Option<&Path>,
    parent: &ParentRuntimeEnvironment,
    is_linux: bool,
    router_error: anyhow::Error,
) -> Result<()> {
    let Some((model, server)) = direct_fallback_route(&runtime.manifest, request, is_linux) else {
        // No direct route is open, so the router's failure is final. The router
        // left its state for this function to settle.
        let _ = crate::state::mark_json_status(&request.state_path, "failed");
        return Err(router_error);
    };
    let backend = llama_server_backend_label(&server);
    let reason = format!(
        "Lemonade router could not serve {} ({router_error:#}); serving it directly with the selected {backend} GPU llama-server",
        request.model_ref
    );
    eprintln!("{reason}");
    // The router left the state at `running`, with a server that is already
    // stopped. A reader that sees it while the download or the spawn is still
    // running would report a server that is gone, and one that sees `failed`
    // would record the service as failed for good (`refresh_from_engine_state`
    // ignores later states once a record is `failed`), so the state says
    // `starting` for the whole fallback and goes to `failed` if the fallback
    // does not produce a running server (unless the file has become unusable,
    // which refuses the mark and is left as it was). The router's server pid
    // goes too: `identity_from_state` prefers it over the launcher's, so leaving
    // the dead router's pid in place would point a `stop` during the fallback at a
    // process that is gone (or, once reused, at an unrelated one) instead of the
    // launcher that is about to start the direct server.
    crate::state::merge_json_state(
        &request.state_path,
        &serde_json::json!({
            "engine": crate::ENGINE_NAME,
            "status": "starting",
            "server_pid": null,
            "server_start_ticks": null,
        }),
    )
    .with_context(|| {
        format!(
            "failed to record that the direct serving fallback is starting (the router had failed: {router_error:#})"
        )
    })?;
    let outcome = ensure_model_in(
        paths,
        request,
        runtime,
        process_env,
        log_path,
        &model,
        parent,
    )
    .with_context(|| format!("{router_error:#}; the direct serving fallback also failed"))
    .and_then(|model_path| {
        serve_direct_llama_server(
            request,
            runtime,
            process_env,
            &server,
            &model_path,
            log_path,
            &reason,
            parent,
        )
    });
    if outcome.is_err() {
        let _ = crate::state::mark_json_status(&request.state_path, "failed");
    }
    outcome
}

pub(crate) fn resolve_direct_llama_model(
    manifest: &LemonadeInstallManifest,
    model_ref: &str,
) -> Result<Option<DirectLlamaModel>> {
    let path = PathBuf::from(model_ref);
    if path.is_file()
        && path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Ok(Some(DirectLlamaModel::Local(path)));
    }
    Ok(resolve_direct_llama_checkpoint(manifest, model_ref)?.map(DirectLlamaModel::Checkpoint))
}

/// Resolve the cached file without choosing an arbitrary quantization. The same
/// resolution is used before downloading and immediately before server launch.
pub(crate) fn direct_llama_model_path(
    paths: &AppPaths,
    model: &DirectLlamaModel,
) -> Result<Option<PathBuf>> {
    match model {
        DirectLlamaModel::Local(path) => Ok(path.is_file().then(|| path.clone())),
        DirectLlamaModel::Checkpoint(checkpoint) => {
            let matches = hf_checkpoint_gguf_matches(paths, checkpoint);
            // A split model is one model: serve it from its first shard, which
            // llama-server uses to load the remaining shards beside it.
            if let Some(first) = first_shard_of_complete_set(&matches) {
                return Ok(Some(first));
            }
            // Some but not all shards of one model (an interrupted download): treat
            // the model as absent so it is downloaded again, never served partial.
            if is_incomplete_shard_set(&matches) {
                return Ok(None);
            }
            if matches.len() > 1 {
                let names = matches
                    .iter()
                    .filter_map(|path| path.file_name())
                    .map(|name| name.to_string_lossy())
                    .collect::<Vec<_>>()
                    .join(", ");
                let example = matches
                    .first()
                    .and_then(|path| path.file_name())
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                bail!(
                    "variant `{}` matches multiple files ({names}); specify an exact quantization or filename, e.g. `{}/{}:{example}`",
                    checkpoint.variant.as_deref().unwrap_or_default(),
                    checkpoint.owner,
                    checkpoint.repo
                );
            }
            Ok(matches.into_iter().next())
        }
    }
}

/// Return the GGUF for `model`, downloading it first when absent. The cache
/// location and parent runtime environment are supplied by the caller. The hub
/// lookup also reads HF cache environment variables and the user's home directory;
/// tests use unique checkpoint names to avoid matching unrelated cached models.
pub(crate) fn ensure_model_in(
    paths: &AppPaths,
    request: &ServeHttpRequest,
    runtime: &LemonadeRuntime,
    process_env: &LemonadeProcessEnvironment,
    log_path: Option<&Path>,
    model: &DirectLlamaModel,
    parent: &ParentRuntimeEnvironment,
) -> Result<PathBuf> {
    ensure_model_with_download(paths, &request.model_ref, model, |checkpoint_ref| {
        let download_port = free_local_port()?;
        let mut child = spawn_lemond_with_parent(
            &runtime.manifest,
            DEFAULT_HOST,
            download_port,
            log_path,
            process_env,
            parent,
            // The log may already hold why a router failed and this fallback is running.
            LogMode::Append,
        )?;
        let result = (|| -> Result<()> {
            wait_for_lemonade_cli_status_with_parent(
                &runtime.manifest,
                DEFAULT_HOST,
                download_port,
                Duration::from_secs(30),
                log_path,
                process_env,
                parent,
                &mut || child.state(),
            )?;
            // Pull downloads without a model load, so this path neither guesses a
            // backend nor masks load errors.
            run_lemonade_pull_with_parent(
                &runtime.manifest,
                DEFAULT_HOST,
                download_port,
                checkpoint_ref,
                log_path,
                process_env,
                parent,
            )
        })();
        let _ = terminate_pid(child.id(), true);
        let _ = child.wait();
        result
    })
}

/// Return the cached GGUF, downloading it first when absent. `download` receives
/// the validated checkpoint reference (`owner/repo:variant`), never the alias the
/// user typed, and its error is returned as is.
fn ensure_model_with_download(
    paths: &AppPaths,
    requested: &str,
    model: &DirectLlamaModel,
    download: impl FnOnce(&str) -> Result<()>,
) -> Result<PathBuf> {
    if let Some(path) = direct_llama_model_path(paths, model)? {
        return Ok(path);
    }
    let DirectLlamaModel::Checkpoint(checkpoint) = model else {
        bail!("local GGUF `{requested}` is missing");
    };
    download(&checkpoint.model_ref())?;
    direct_llama_model_path(paths, model)?.with_context(|| {
        format!(
            "Lemonade did not download `{requested}` for direct serving (searched {})",
            describe_hf_cache_roots(paths)
        )
    })
}

/// Run one of Lemonade's packaged `llama-server` binaries (`server`) directly on a
/// GGUF file, exposing the model under `request.model_ref` via `--alias`. This is how
/// a canonical Hugging Face name is served under exactly that name — Lemonade's router
/// renames registered models, but an llama-server alias is a free-form string.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_direct_llama_server(
    request: &ServeHttpRequest,
    runtime: &LemonadeRuntime,
    process_env: &LemonadeProcessEnvironment,
    server: &Path,
    model_path: &Path,
    log_path: Option<&Path>,
    reason: &str,
    parent: &ParentRuntimeEnvironment,
) -> Result<()> {
    serve_direct_llama_server_within(
        request,
        runtime,
        process_env,
        server,
        model_path,
        log_path,
        reason,
        parent,
        DIRECT_SERVER_READY_POLICY,
    )
}

/// How long a direct llama-server may take to answer `/v1/models` before the serve
/// is treated as failed. (The chat smoke test that follows is a separate probe
/// outside this policy.)
///
/// A fixed budget cannot tell a server that is slow from one that is stuck: loading a
/// large GGUF is bounded by disk and host-to-GPU copy speed, which differ by orders of
/// magnitude between hosts. So the wait is bounded by how long the server's log stays
/// silent, with the whole-startup deadline only as a ceiling.
#[derive(Clone, Copy, Debug)]
struct DirectReadyPolicy {
    /// Ceiling on the whole wait, however much the server keeps writing.
    deadline: Duration,
    /// How long the server's log may stay unchanged before it counts as stuck.
    silent_limit: Duration,
    /// Pause between readiness probes.
    poll_interval: Duration,
}

/// The production policy. `deadline` is [`rocm_core::SERVE_STARTUP_DEADLINE`], the
/// bound `rocm serve` follows a start for and the age past which `rocmd`'s
/// server-recover watcher (`live_startup_still_in_progress` in
/// `apps/rocmd/src/watchers/server_recover.rs`) stops sparing a live startup, so the
/// engine does not kill a server the rest of the CLI still waits for. `silent_limit`
/// is [`rocm_core::SERVE_SILENT_LOAD_LIMIT`], the same constant the interactive wait
/// in `apps/rocm/src/serve_progress.rs` uses; the two measure silence differently
/// (log growth here, an unchanged latest log line there).
const DIRECT_SERVER_READY_POLICY: DirectReadyPolicy = DirectReadyPolicy {
    deadline: rocm_core::SERVE_STARTUP_DEADLINE,
    silent_limit: rocm_core::SERVE_SILENT_LOAD_LIMIT,
    poll_interval: Duration::from_millis(500),
};

/// Log lines quoted in a readiness failure.
const READY_FAILURE_LOG_TAIL_LINES: usize = 20;

#[allow(clippy::too_many_arguments)]
fn serve_direct_llama_server_within(
    request: &ServeHttpRequest,
    runtime: &LemonadeRuntime,
    process_env: &LemonadeProcessEnvironment,
    server: &Path,
    model_path: &Path,
    log_path: Option<&Path>,
    reason: &str,
    parent: &ParentRuntimeEnvironment,
    ready_policy: DirectReadyPolicy,
) -> Result<()> {
    if !model_path.is_file() {
        bail!(
            "GGUF for `{}` is missing at {}",
            request.model_ref,
            model_path.display()
        );
    }
    if !server.is_file() {
        bail!("Lemonade llama-server is missing at {}", server.display());
    }
    let backend = llama_server_backend_label(server);

    if let Some(log_path) = log_path
        && let Some(parent) = log_path.parent()
    {
        fs::create_dir_all(parent)?;
    }
    if let Some(log_path) = log_path {
        let mut log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("failed to open {}", log_path.display()))?;
        writeln!(
            log,
            "\nLaunching Lemonade packaged {backend} llama-server directly: {reason}"
        )
        .ok();
    }

    let mut direct_env = process_env.clone();
    if let Some(server_dir) = server.parent() {
        push_existing_path(&mut direct_env.path_entries, server_dir.to_path_buf());
        push_existing_path(&mut direct_env.library_entries, server_dir.to_path_buf());
    }

    // Nothing on this route reaches the router, so its sizing never runs here;
    // llama-server would otherwise pick its own default on a host whose shared
    // pool is exactly what this is meant to size against. Read after the log
    // file exists, so the line it writes lands where a managed serve can show it.
    let context_size = crate::context_size::direct_context_size(request, model_path);
    let mut command = direct_llama_server_command(request, server, model_path, context_size);
    // Packaged llama-server is raw llama.cpp — it does not read `LEMONADE_API_KEY`.
    // When `rocm serve` protects a public endpoint, hand llama-server the *existing*
    // CLI-managed owner-only key file via `--api-key-file` (a path, not the value, so the
    // secret never lands in the process table). Reusing the managed file rather than
    // writing a copy keeps the key's lifecycle owned by `rocm serve` — created before
    // spawn, deleted on stop — with no stale plaintext copy left behind on teardown.
    if let Some(key_file) = rocm_engine_protocol::resolve_endpoint_api_key_file() {
        command.arg("--api-key-file").arg(&key_file);
    }
    if let Some(log_path) = log_path {
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("failed to open {}", log_path.display()))?;
        command.stdout(Stdio::from(log.try_clone()?));
        command.stderr(Stdio::from(log));
    } else {
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    let vars = lemonade_process_environment_vars(&direct_env, parent)?;
    apply_environment_vars(&mut command, &vars);
    hide_child_console_window(&mut command);
    let mut child = command
        .spawn()
        .with_context(|| format!("failed to start {}", server.display()))?;
    let mut steps = RealDirectServerSteps {
        request,
        runtime,
        backend: &backend,
        model_path,
        log_path,
        ready_policy,
    };
    supervise_direct_server(&mut child, &request.state_path, &mut steps)
}

/// The fallible steps that follow spawning a direct llama-server, so the failure
/// handling in [`supervise_direct_server`] is exercised without a live server.
trait DirectServerSteps {
    fn record_running(&mut self, server_pid: u32) -> Result<()>;
    /// Wait until the server answers. `server` reports whether its process is still
    /// running, so a server that exited is reported at once rather than waited on.
    fn wait_ready(&mut self, server: &mut dyn FnMut() -> ServerProcess) -> Result<()>;
    fn record_ready(&mut self, server_pid: u32) -> Result<()>;
    /// Announce what is now true. Called only once the server answered, passed its
    /// chat smoke test and the `ready` state is written: an earlier announcement
    /// would claim a serve that a failed readiness check then contradicts.
    fn announce_serving(&mut self);
    fn wait_exit(&mut self, child: &mut Child) -> std::io::Result<ExitStatus> {
        child.wait()
    }
}

struct RealDirectServerSteps<'a> {
    request: &'a ServeHttpRequest,
    runtime: &'a LemonadeRuntime,
    backend: &'a str,
    model_path: &'a Path,
    log_path: Option<&'a Path>,
    ready_policy: DirectReadyPolicy,
}

impl DirectServerSteps for RealDirectServerSteps<'_> {
    fn record_running(&mut self, server_pid: u32) -> Result<()> {
        write_running_state(
            self.request,
            self.runtime,
            std::process::id(),
            Some(server_pid),
            "running",
        )
    }

    fn wait_ready(&mut self, server: &mut dyn FnMut() -> ServerProcess) -> Result<()> {
        let request = self.request;
        wait_for_openai_models_ready(
            &request.host,
            request.port,
            &request.model_ref,
            self.ready_policy,
            self.log_path,
            server,
        )?;
        if !query_chat_smoke_endpoint(&request.host, request.port, &request.model_ref)? {
            bail!("Lemonade packaged llama-server did not pass a chat-completion smoke test");
        }
        Ok(())
    }

    fn record_ready(&mut self, server_pid: u32) -> Result<()> {
        let request = self.request;
        merge_json_state(
            &request.state_path,
            &json!({
                "status": "ready",
                "server_pid": server_pid,
                // Identity token for the server PID, captured while the child is alive.
                "server_start_ticks": rocm_core::process_start_ticks(server_pid),
                "backend_state": "ready",
                "backend_requested": self.backend,
                (rocm_core::BACKEND_ROCM_VERSION_STATE_KEY): crate::backend_alignment::backend_rocm_version(
                    &self.runtime.manifest,
                    self.backend,
                ),
                "backend_mode": "lemonade-packaged-llama-server",
                "load_response": {
                    "status": "loaded",
                    "method": "lemonade-packaged-llama-server",
                    "model_name": request.model_ref,
                    "model_path": self.model_path,
                    "llamacpp_backend": self.backend
                },
            }),
        )
    }

    fn announce_serving(&mut self) {
        crate::device_policy::announce_non_rocm_backend(self.backend, self.log_path);
    }
}

/// Stop `child` with `terminate` and reap it, unless it was already reaped.
///
/// A child the readiness wait already reaped has no process left to signal, and its
/// pid may have been handed to another one. `try_wait` keeps the status it reaped,
/// so this holds however long ago that was.
fn stop_unless_reaped(child: &mut Child, terminate: &mut dyn FnMut(u32)) {
    if !matches!(child.try_wait(), Ok(Some(_))) {
        terminate(child.id());
        let _ = child.wait();
    }
}

/// Own a just-spawned direct llama-server. Every step after the spawn, state
/// writes and the final wait included, runs under one guard: any failure stops and
/// reaps the child (`Child` does not kill on drop), so the server can never keep
/// running with no state that stop and health can reach, and then marks the state
/// `failed`. A state file that is empty, torn or not a JSON object refuses that
/// mark and is left as it was.
fn supervise_direct_server<S: DirectServerSteps>(
    child: &mut Child,
    state_path: &Path,
    steps: &mut S,
) -> Result<()> {
    let server_pid = child.id();
    let stop_and_fail = |child: &mut Child| {
        stop_unless_reaped(child, &mut |pid| {
            let _ = terminate_pid(pid, true);
        });
        let _ = mark_json_status(state_path, "failed");
    };
    let started = (|| -> Result<()> {
        steps.record_running(server_pid)?;
        steps.wait_ready(&mut || match child.try_wait() {
            Ok(Some(status)) => ServerProcess::Exited(describe_exit_status(&status)),
            // A failed look is not an exit: keep waiting, and let the readiness
            // probe and the deadline decide.
            Ok(None) | Err(_) => ServerProcess::Running,
        })?;
        steps.record_ready(server_pid)?;
        steps.announce_serving();
        Ok(())
    })();
    if let Err(error) = started {
        stop_and_fail(child);
        return Err(error);
    }
    let status = match steps.wait_exit(child) {
        Ok(status) => status,
        Err(error) => {
            stop_and_fail(child);
            return Err(anyhow::Error::new(error)
                .context("failed waiting for Lemonade packaged llama-server"));
        }
    };
    mark_json_status(
        state_path,
        if status.success() {
            "stopped"
        } else {
            "failed"
        },
    )?;
    if status.success() {
        Ok(())
    } else {
        bail!(
            "Lemonade packaged llama-server exited with {}",
            describe_exit_status(&status)
        )
    }
}

/// `context_size` is the window [`crate::context_size::direct_context_size`]
/// chose for this host, or `None` to leave it to llama-server. It is never set
/// when the recipe names one itself, so the flags that follow cannot contradict
/// it; they are still passed last, so an authored recipe wins either way.
pub(crate) fn direct_llama_server_command(
    request: &ServeHttpRequest,
    server: &Path,
    model_path: &Path,
    context_size: Option<u64>,
) -> ProcessCommand {
    let mut command = ProcessCommand::new(server);
    command
        .arg("-m")
        .arg(model_path)
        .arg("--host")
        .arg(&request.host)
        .arg("--port")
        .arg(request.port.to_string())
        .arg("--n-gpu-layers")
        .arg("999")
        .arg("--alias")
        .arg(&request.model_ref)
        .stdin(Stdio::null());
    if let Some(context_size) = context_size {
        command.arg("--ctx-size").arg(context_size.to_string());
    }
    if let Some(recipe) = request.engine_recipe.as_ref() {
        command.args(&recipe.required_flags);
    }
    command
}

/// Poll `/v1/models` until it lists `model_ref`, or give up.
///
/// A loading llama-server answers `503` until it is done, so a failing probe alone
/// says nothing about whether it is stuck. The wait gives up when the process exits
/// (at once), when its log has been silent for `policy.silent_limit`, or at
/// `policy.deadline`; each failure names which of these it was, whether the process
/// was still running, the last probe result and the log's tail.
fn wait_for_openai_models_ready(
    host: &str,
    port: u16,
    model_ref: &str,
    policy: DirectReadyPolicy,
    log_path: Option<&Path>,
    server: &mut dyn FnMut() -> ServerProcess,
) -> Result<()> {
    let endpoint = format_http_base_url(host, port);
    let endpoint_api_key = rocm_engine_protocol::resolve_endpoint_api_key();
    let start = std::time::Instant::now();
    let mut log_size = log_path.and_then(file_len);
    let mut last_output = start;
    loop {
        let last_check = match http_get_text_with_auth(
            &endpoint,
            "/v1/models",
            endpoint_api_key.as_deref(),
            Duration::from_secs(3),
        )
        .and_then(|body| parse_models_ready(&body, model_ref))
        {
            Ok(true) => return Ok(()),
            Ok(false) => "model was not reported by /v1/models".to_owned(),
            Err(error) => error.to_string(),
        };
        // No fix id here, deliberately. This server is the binary
        // `record_backend_test_run` ran `--version` and `--list-devices`
        // against moments ago, so it is not the backend the crash entry
        // describes: a server that answered both and then exited while loading
        // a model died of something that entry cannot explain -- running out of
        // memory on the model being the case the test below pins. What this
        // failure has to carry is the exit status and the server's own log,
        // which say what actually happened. The router-route wait
        // (`wait_for_lemonade_cli_status_with_parent`) leaves it out for the
        // same reason.
        if let ServerProcess::Exited(status) = server() {
            bail!(
                "Lemonade packaged llama-server did not become ready: the server exited \
                 ({status}) before it listed the model (last readiness check: \
                 {last_check})\n{}",
                quoted_log_tail(log_path)
            );
        }
        let now = std::time::Instant::now();
        let current_size = log_path.and_then(file_len);
        if current_size != log_size {
            log_size = current_size;
            last_output = now;
        }
        let cause = if now.duration_since(start) >= policy.deadline {
            Some(format!(
                "it did not list the model within {}",
                describe_duration(policy.deadline)
            ))
        } else if current_size.is_some() && now.duration_since(last_output) >= policy.silent_limit {
            Some(format!(
                "its log had no new output for {}",
                describe_duration(policy.silent_limit)
            ))
        } else {
            None
        };
        if let Some(cause) = cause {
            bail!(
                "Lemonade packaged llama-server did not become ready: {cause}. The server \
                 process was still running and is being stopped (last readiness check: \
                 {last_check}). A very slow model load, from a slow disk or slow host-to-GPU \
                 copies, looks the same.\n{}",
                quoted_log_tail(log_path)
            );
        }
        std::thread::sleep(policy.poll_interval);
    }
}

/// The server log's tail for a readiness failure: [`quoted_startup_log_tail`]
/// at this wait's own line limit. The sanitizing itself -- stripping whole
/// terminal escape sequences, collapsing `\r`-redrawn progress frames, capping
/// line length -- lives there now, alongside `summarize_startup_log_tail`, so
/// the `lemonade status` poll's own readiness failure in [`crate::process`]
/// gets the same untrusted-log treatment rather than reimplementing it.
/// Credential redaction (`redact_log_line` in `apps/rocm/src/serve_progress.rs`)
/// is done where the CLI shows a log, not here.
pub(crate) fn quoted_log_tail(log_path: Option<&Path>) -> String {
    quoted_startup_log_tail(log_path, READY_FAILURE_LOG_TAIL_LINES)
}

/// Size of the file at `path`: the only progress signal a server writing to a log
/// gives without reading it, and one that works whatever the server prints.
fn file_len(path: &Path) -> Option<u64> {
    fs::metadata(path).ok().map(|metadata| metadata.len())
}

/// `300s` as "5 minutes", `90s` as "90 seconds".
fn describe_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    match seconds {
        60 => "1 minute".to_owned(),
        s if s > 60 && s % 60 == 0 => format!("{} minutes", s / 60),
        1 => "1 second".to_owned(),
        s => format!("{s} seconds"),
    }
}

fn parse_models_ready(body: &str, model_ref: &str) -> Result<bool> {
    let value = serde_json::from_str::<Value>(body.trim())
        .context("failed to parse /v1/models response")?;
    Ok(models_payload_has_loaded_model(&value, model_ref))
}

fn models_payload_has_loaded_model(value: &Value, model_ref: &str) -> bool {
    value
        .get("data")
        .or_else(|| value.get("models"))
        .and_then(Value::as_array)
        .is_some_and(|models| {
            models.iter().any(|model| {
                ["id", "model", "name"]
                    .into_iter()
                    .filter_map(|field| model.get(field).and_then(Value::as_str))
                    .any(|loaded| loaded == model_ref)
            })
        })
}

pub(crate) fn push_existing_path(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !path.exists() || paths.iter().any(|existing| existing == &path) {
        return;
    }
    paths.push(path);
}

/// A canonical Hugging Face checkpoint reference: `owner/repo` with an optional
/// `:variant` suffix (a quantization label such as `BF16`/`Q4_0`, or an exact
/// `file.gguf`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HfCheckpoint {
    owner: String,
    repo: String,
    variant: Option<String>,
}

impl HfCheckpoint {
    fn model_ref(&self) -> String {
        format!(
            "{}/{}:{}",
            self.owner,
            self.repo,
            self.variant.as_deref().unwrap_or_default()
        )
    }
}

/// Parse a model reference as a canonical Hugging Face checkpoint. Returns `None` for
/// anything not of the form `owner/repo[:variant]` — built-in Lemonade aliases and
/// bare registered names all fall through unchanged.
///
/// Every component is validated against the Hugging Face id / quantization charset
/// (`[A-Za-z0-9._-]`, and never `.`/`..`). This is a security boundary as well as a
/// correctness one: the components are used to build a filesystem path into the model
/// cache, so rejecting path separators and traversal tokens prevents a crafted model
/// reference from escaping the cache directory.
pub(crate) fn parse_hf_checkpoint(model_ref: &str) -> Option<HfCheckpoint> {
    let trimmed = model_ref.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Split off an optional `:variant` suffix on the first colon; the owner/repo pair
    // never contains a colon, so any remainder is the variant.
    let (repo_path, variant) = match trimmed.split_once(':') {
        Some((path, variant)) => (path, Some(variant)),
        None => (trimmed, None),
    };
    let (owner, repo) = repo_path.split_once('/')?;
    if !is_safe_hf_component(owner) || !is_safe_hf_component(repo) {
        return None;
    }
    if variant.is_some_and(|variant| !is_safe_hf_component(variant)) {
        return None;
    }
    Some(HfCheckpoint {
        owner: owner.to_owned(),
        repo: repo.to_owned(),
        variant: variant.map(str::to_owned),
    })
}

/// Why `model_ref` cannot be served, when it is a canonical Hugging Face checkpoint
/// given without a `:variant`. `None` means this particular objection does not apply —
/// the reference carries a variant, or is not an `owner/repo` checkpoint at all.
///
/// The refusal lives here, beside the parser, because two callers at very different
/// depths need the same answer: the pre-launch `ResolveModel` the CLI makes before it
/// starts anything, and the direct serve inside the background engine process.
/// Only one of the two is visible to the user on a given platform, so wording written
/// out twice would drift and leave whichever one the user actually sees as the stale
/// copy.
///
/// It deliberately names no quantization. Nothing on this path has looked inside the
/// repository, so any example label would be invented: the repo may ship only
/// safetensors and have no GGUF build at all, or ship GGUFs under labels that cannot be
/// guessed from the name. Advice that fails a second time is worse than advice that
/// sends the user to look.
///
/// ASCII only: this reaches a Windows console, where the OEM code page renders
/// non-ASCII punctuation as mojibake (ROCMAI-543), and Windows is the platform where
/// this is the user's one and only sight of the problem.
pub(crate) fn hf_checkpoint_variant_required(model_ref: &str) -> Option<String> {
    let checkpoint = parse_hf_checkpoint(model_ref)?;
    checkpoint.variant.is_none().then(|| {
        format!(
            "`{model_ref}` needs an explicit GGUF variant to serve; use \
             `owner/repo:<variant>` with a quantization listed in the repo's \
             `.gguf` files. A repo with no `.gguf` files cannot be served by \
             Lemonade: look for a GGUF build of the model"
        )
    })
}

/// A safe Hugging Face path component: a non-empty run of `[A-Za-z0-9._-]` that is not
/// a `.`/`..` traversal token. Matches the Hugging Face id and quantization-label
/// charset and, by excluding `/`, `\`, and traversal tokens, keeps a user-supplied
/// component from escaping the model cache directory when used to build a path.
fn is_safe_hf_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && component
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Directory names under `bin/llamacpp/` that [`llama_server_backend_label`]
/// recognizes when it names the backend of a packaged `llama-server`. GPU backends
/// only; `cpu` is intentionally absent so a CPU build is never labelled as, or
/// mistaken for, a direct-serve backend. This is only a label lookup: which
/// directories are searched for a selected backend is decided by
/// [`crate::llamacpp_backend::backend_server_dirs`].
const DIRECT_LLAMA_SERVER_BACKENDS: [&str; 4] = ["rocm-stable", "rocm-nightly", "rocm", "vulkan"];

/// The backend label for a packaged llama-server, taken from the nearest ancestor
/// directory matching a known backend name (e.g. `vulkan`, `rocm-stable`) so it still
/// resolves correctly when Lemonade nests the binary under a build-numbered
/// subdirectory; falls back to the ROCm backend name.
pub(crate) fn llama_server_backend_label(server: &Path) -> String {
    server
        .ancestors()
        .filter_map(|dir| dir.file_name())
        .filter_map(|name| name.to_str())
        .find(|name| DIRECT_LLAMA_SERVER_BACKENDS.contains(name))
        .unwrap_or(ROCM_BACKEND_NAME)
        .to_owned()
}

/// Registered model names are exact keys after known shorthand normalization.
/// Metadata is untrusted: it must name a safe HF checkpoint with an explicit
/// variant, never a local path or a model guessed from the registered name.
pub(crate) fn resolve_direct_llama_checkpoint(
    manifest: &LemonadeInstallManifest,
    model_ref: &str,
) -> Result<Option<HfCheckpoint>> {
    if let Some(checkpoint) = parse_hf_checkpoint(model_ref) {
        return require_checkpoint_variant(checkpoint, model_ref).map(Some);
    }
    let registry_path = manifest.runtime_dir.join("resources/server_models.json");
    let Ok(bytes) = fs::read(&registry_path) else {
        return Ok(None);
    };
    let Ok(registry) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Ok(None);
    };
    let Some(entries) = registry.as_object() else {
        return Ok(None);
    };
    let name = resolve_lemonade_model_ref(model_ref);
    let Some(metadata) = entries.get(&name) else {
        return Ok(None);
    };
    if metadata.get("recipe").and_then(serde_json::Value::as_str) != Some(crate::LLAMACPP_RECIPE) {
        return Ok(None);
    }
    let Some(checkpoint_ref) = metadata
        .get("checkpoint")
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(None);
    };
    // A registered checkpoint that is not a plain `owner/repo:variant` is not
    // this module's to serve: Lemonade's catalog writes `*` for "every file", for
    // one. Nothing here builds a path from it, so it goes to the router, which
    // served it before. Only a reference the user typed is an error (above).
    let Some(checkpoint) = parse_hf_checkpoint(checkpoint_ref) else {
        return Ok(None);
    };
    let Some(fields) = metadata.as_object() else {
        return Ok(None);
    };
    // Only the single-checkpoint shape is supported directly. Extra files,
    // multimodal inputs, options and unknown fields belong to Lemonade's router.
    // size/suggested describe catalog entries and labels classify them (`chat`,
    // `reasoning`, `tool-calling`, ...). Only `mtp` and `dflash` change launch
    // flags, so only those are refused (`DIRECT_REJECTED_LABELS`): an allow-list
    // silently disabled this route when 2026.44.1 added a `chat` label to every
    // llamacpp entry.
    if checkpoint.variant.is_none()
        || fields.iter().any(|(key, value)| match key.as_str() {
            "recipe" | "checkpoint" => false,
            "size" => !value.as_f64().is_some_and(|size| size >= 0.0),
            "suggested" => !value.is_boolean(),
            "labels" => !value.as_array().is_some_and(|labels| {
                labels.iter().all(|label| {
                    label
                        .as_str()
                        .is_some_and(|label| !DIRECT_REJECTED_LABELS.contains(&label))
                })
            }),
            _ => true,
        })
    {
        return Ok(None);
    }
    Ok(Some(checkpoint))
}

/// Catalog labels that change how Lemonade launches llama-server, so the entry
/// must go through the router. Every other label is classification only.
const DIRECT_REJECTED_LABELS: [&str; 2] = ["mtp", "dflash"];

fn require_checkpoint_variant(checkpoint: HfCheckpoint, model_ref: &str) -> Result<HfCheckpoint> {
    if let Some(message) = hf_checkpoint_variant_required(model_ref) {
        bail!("{message}");
    }
    Ok(checkpoint)
}

pub(crate) fn direct_serve_binary(manifest: &LemonadeInstallManifest) -> Option<PathBuf> {
    if manifest.backend_recipe != crate::LLAMACPP_RECIPE {
        return None;
    }
    find_llama_server_binary_for_backend(manifest, &manifest.backend_name)
}

fn hf_cache_roots(paths: &AppPaths) -> Vec<PathBuf> {
    hf_cache_roots_from(
        paths,
        |name| std::env::var_os(name).map(PathBuf::from),
        runtime_home_dir,
    )
}

/// `home_dir` is only consulted when `HOME` is unset, which is always true on Windows
/// (Lemonade still caches under `%USERPROFILE%\.cache\huggingface\hub`); it's injected
/// so the fallback can be exercised without depending on the host's actual platform.
fn hf_cache_roots_from<F, H>(paths: &AppPaths, mut env_path: F, home_dir: H) -> Vec<PathBuf>
where
    F: FnMut(&str) -> Option<PathBuf>,
    H: FnOnce() -> Option<PathBuf>,
{
    let mut roots = Vec::new();
    if let Some(hub_cache) = env_path("HUGGINGFACE_HUB_CACHE") {
        push_hf_cache_root(&mut roots, hub_cache);
    }
    if let Some(hf_home) = env_path("HF_HOME") {
        push_hf_cache_root(&mut roots, hf_home.join("hub"));
    }
    push_hf_cache_root(&mut roots, paths.cache_dir.join("huggingface").join("hub"));
    if let Some(home) = env_path("HOME").or_else(home_dir) {
        push_hf_cache_root(
            &mut roots,
            home.join(".cache").join("huggingface").join("hub"),
        );
    }
    roots
}

/// Render the cache directories `hf_cache_roots` searches, for use in an error message
/// when none of them held the expected file.
fn describe_hf_cache_roots(paths: &AppPaths) -> String {
    render_hf_cache_roots(&hf_cache_roots(paths))
}

/// The rendering half of [`describe_hf_cache_roots`], split out so the error text can be
/// asserted against the same root list `hf_cache_roots_from` produces, without depending
/// on the host's real environment.
fn render_hf_cache_roots(roots: &[PathBuf]) -> String {
    if roots.is_empty() {
        return "no Hugging Face cache directories could be determined".to_owned();
    }
    roots
        .iter()
        .map(|root| root.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn push_hf_cache_root(roots: &mut Vec<PathBuf>, path: PathBuf) {
    if path.as_os_str().is_empty() || roots.iter().any(|existing| existing == &path) {
        return;
    }
    roots.push(path);
}

/// All cached GGUF files for a checkpoint's repo under one hub cache root (unfiltered
/// by variant).
fn collect_hf_checkpoint_ggufs(cache_root: &Path, checkpoint: &HfCheckpoint) -> Vec<PathBuf> {
    let repo_dir = format!("models--{}--{}", checkpoint.owner, checkpoint.repo);
    let snapshots = cache_root.join(repo_dir).join("snapshots");
    let mut ggufs = Vec::new();
    if let Ok(entries) = fs::read_dir(snapshots) {
        for entry in entries.flatten() {
            collect_gguf_files(&entry.path(), &mut ggufs, 0);
        }
    }
    ggufs
}

/// Every cached GGUF matching a checkpoint's variant, across all hub cache roots,
/// deduplicated by file name, in cache-root then path order with a complete shard
/// set ahead of partial copies of the same files.
///
/// More than one match means the variant names more than one file, which may be
/// the shards of a single split model ([`first_shard_of_complete_set`] says which)
/// or genuinely different quantizations. What to do about that is each caller's:
/// serving refuses to pick arbitrarily, sizing falls back to reading the header
/// from the hub.
pub(crate) fn hf_checkpoint_gguf_matches(
    paths: &AppPaths,
    checkpoint: &HfCheckpoint,
) -> Vec<PathBuf> {
    hf_checkpoint_gguf_matches_in_roots(&hf_cache_roots(paths), checkpoint)
}

fn hf_checkpoint_gguf_matches_in_roots(
    roots: &[PathBuf],
    checkpoint: &HfCheckpoint,
) -> Vec<PathBuf> {
    // Keep root priority and path order, but prefer a complete split model over
    // partial copies of the same files. Deduplicating first could combine shards
    // from two revisions, hiding a usable complete download behind an older one.
    let mut candidates = roots
        .iter()
        .flat_map(|root| {
            filter_ggufs_by_variant(
                collect_hf_checkpoint_ggufs(root, checkpoint),
                checkpoint.variant.as_deref(),
            )
        })
        .collect::<Vec<_>>();
    let mut groups = std::collections::HashMap::new();
    for path in &candidates {
        if let Some((stem, _, total)) = parse_gguf_shard(path) {
            groups
                .entry((path.parent().map(Path::to_path_buf), stem, total))
                .or_insert_with(Vec::new)
                .push(path.clone());
        }
    }
    let complete = groups
        .into_iter()
        .filter_map(|(key, paths)| first_shard_of_complete_set(&paths).map(|_| key))
        .collect::<std::collections::HashSet<_>>();
    candidates.sort_by_key(|path| {
        parse_gguf_shard(path).is_some_and(|(stem, _, total)| {
            !complete.contains(&(path.parent().map(Path::to_path_buf), stem, total))
        })
    });
    let mut seen_names = std::collections::HashSet::new();
    candidates.retain(|path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| seen_names.insert(name.to_owned()))
    });
    candidates
}

/// Split a split-GGUF file name (`<stem>-00001-of-00002.gguf`) into its stem,
/// 1-based shard number and shard count.
fn parse_gguf_shard(path: &Path) -> Option<(String, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    if !name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    // The suffix is ASCII, so this slice is on a character boundary.
    let stem = &name[..name.len() - ".gguf".len()];
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (stem, index) = rest.rsplit_once('-')?;
    let digits = |text: &str| text.len() == 5 && text.chars().all(|c| c.is_ascii_digit());
    if stem.is_empty() || !digits(index) || !digits(total) {
        return None;
    }
    Some((stem.to_owned(), index.parse().ok()?, total.parse().ok()?))
}

/// The first shard when `matches` is exactly one complete split model (every shard
/// of one stem present once), `None` otherwise. Several unrelated files, or an
/// incomplete set, are still ambiguous or missing and are handled by the caller.
pub(crate) fn first_shard_of_complete_set(matches: &[PathBuf]) -> Option<PathBuf> {
    let shards = matches
        .iter()
        .map(|path| parse_gguf_shard(path).map(|shard| (path, shard)))
        .collect::<Option<Vec<_>>>()?;
    let (first_path, (stem, _, total)) = shards.first()?;
    // llama-server finds the remaining shards beside the first one, so shards
    // spread over several cache roots or snapshot revisions are not a usable set.
    let directory = first_path.parent();
    let complete = shards.len() == usize::try_from(*total).ok()?
        && shards.iter().all(|(path, (other, _, other_total))| {
            other == stem && other_total == total && path.parent() == directory
        })
        && (1..=*total).all(|wanted| shards.iter().any(|(_, (_, index, _))| *index == wanted));
    if !complete {
        return None;
    }
    shards
        .iter()
        .find(|(_, (_, index, _))| *index == 1)
        .map(|(path, _)| (*path).clone())
}

/// Whether `matches` are only shards of a single split model, with some missing.
fn is_incomplete_shard_set(matches: &[PathBuf]) -> bool {
    let Some(shards) = matches
        .iter()
        .map(|path| parse_gguf_shard(path))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some((stem, _, total)) = shards.first() else {
        return false;
    };
    shards
        .iter()
        .all(|(other, _, other_total)| other == stem && other_total == total)
}

/// Collect `*.gguf` files under a snapshot revision directory. GGUFs usually sit at the
/// snapshot root, but sharded variants live one folder down, so recurse a few levels.
fn collect_gguf_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 3 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(&path, out, depth + 1);
        } else if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

/// All GGUFs matching a requested variant, sorted by path. With no variant, every file
/// matches. With a variant, a case-insensitive exact filename match (`:model.gguf`)
/// wins outright; otherwise every file whose name contains the quantization label
/// (`:BF16`, `:Q4_0`) matches — more than one indicates an ambiguous variant.
fn filter_ggufs_by_variant(mut ggufs: Vec<PathBuf>, variant: Option<&str>) -> Vec<PathBuf> {
    ggufs.sort();
    ggufs.dedup();
    let Some(variant) = variant else {
        return ggufs;
    };
    let file_name = |path: &Path| -> Option<String> {
        path.file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned)
    };
    let exact_matches = ggufs
        .iter()
        .filter(|path| file_name(path).is_some_and(|name| name.eq_ignore_ascii_case(variant)))
        .collect::<Vec<_>>();
    if !exact_matches.is_empty() {
        // A shard names its whole split model: serving needs every shard, and the
        // ambiguity error suggests a shard's exact filename. The same shard name
        // can exist in several snapshot revisions; prefer one with the full set.
        let shard_set = |exact: &PathBuf| -> Option<Vec<PathBuf>> {
            let (stem, _, total) = parse_gguf_shard(exact)?;
            Some(
                ggufs
                    .iter()
                    .filter(|path| {
                        path.parent() == exact.parent()
                            && parse_gguf_shard(path).is_some_and(|(other, _, other_total)| {
                                other == stem && other_total == total
                            })
                    })
                    .cloned()
                    .collect(),
            )
        };
        let sets = exact_matches
            .iter()
            .filter_map(|exact| shard_set(exact))
            .collect::<Vec<_>>();
        if let Some(set) = sets
            .iter()
            .find(|set| first_shard_of_complete_set(set).is_some())
            .or_else(|| sets.first())
        {
            return set.clone();
        }
        return vec![exact_matches[0].clone()];
    }
    let variant_lower = variant.to_ascii_lowercase();
    // An explicit filename is not a quantization substring. If absent, download
    // that exact file rather than serve another file with the same suffix.
    if Path::new(variant)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Vec::new();
    }
    ggufs
        .into_iter()
        .filter(|path| {
            file_name(path).is_some_and(|name| name.to_ascii_lowercase().contains(&variant_lower))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::install::platform_binary_name;
    use crate::process::{QUOTED_CHILD_OUTPUT_LINE_CHARS, models_payload_has_ready_model};
    use crate::test_support::scratch_dir;
    use crate::{DEFAULT_MODEL, LLAMACPP_RECIPE};
    use rocm_engine_protocol::EngineRecipeHint;
    use std::fs;

    fn write_registry(manifest: &LemonadeInstallManifest, registry: serde_json::Value) {
        let resources = manifest.runtime_dir.join("resources");
        fs::create_dir_all(&resources).unwrap();
        fs::write(
            resources.join("server_models.json"),
            serde_json::to_vec(&registry).unwrap(),
        )
        .unwrap();
    }

    fn serve_request(model_ref: &str) -> ServeHttpRequest {
        ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: model_ref.to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![1],
            runtime_id: None,
            env_id: None,
            state_path: PathBuf::from("state.json"),
            log_path: None,
            engine_recipe: None,
        }
    }

    #[test]
    fn serving_route_covers_platform_recipe_binary_and_policy_boundaries() {
        let dir = scratch_dir("serving-routes");
        let mut manifest = test_manifest(dir.join("runtime"));
        manifest.backend_name = "vulkan".to_owned();
        write_registry(
            &manifest,
            serde_json::json!({
                "Qwen3-0.6B-GGUF": {"recipe": "llamacpp", "checkpoint": "owner/repo:Q4_0", "suggested": true, "size": 0.38, "labels": ["chat", "reasoning"]},
                "Complex": {"recipe": "llamacpp", "checkpoint": "owner/repo:Q4_0", "mmproj": "owner/repo:mmproj.gguf"},
                "OtherRecipe": {"recipe": "oga", "checkpoint": "owner/repo"}
            }),
        );
        let binary = manifest
            .runtime_dir
            .join("bin/llamacpp/vulkan")
            .join(platform_binary_name("llama-server"));
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"x").unwrap();
        for is_linux in [true, false] {
            let requested = serve_request("qwen-smoke");
            let route = serving_route(&manifest, &requested, is_linux).unwrap();
            if is_linux {
                let ServeRoute::Direct { server, .. } = route else {
                    panic!("a registered alias with a selected-backend binary serves directly");
                };
                assert_eq!(server, binary);
                // The `--alias` the server is started with is asserted through the
                // production serve path in
                // `direct_serve_through_serve_http_uses_the_requested_alias` (lib.rs).
            } else {
                assert!(
                    matches!(route, ServeRoute::Router { model_ref } if model_ref == "Qwen3-0.6B-GGUF")
                );
            }
            assert!(matches!(
                serving_route(&manifest, &serve_request("owner/repo:Q4_0"), is_linux).unwrap(),
                ServeRoute::Direct { .. }
            ));
            assert!(serving_route(&manifest, &serve_request("owner/repo"), is_linux).is_err());
            for name in ["Complex", "Unknown", "OtherRecipe"] {
                assert!(
                    matches!(serving_route(&manifest, &serve_request(name), is_linux).unwrap(), ServeRoute::Router { model_ref } if model_ref == name)
                );
            }
            let mut cpu_request = serve_request("qwen-smoke");
            cpu_request.device_policy = rocm_engine_protocol::DevicePolicy::CpuOnly;
            assert!(
                serving_route(&manifest, &cpu_request, is_linux)
                    .unwrap_err()
                    .to_string()
                    .contains("no CPU fallback")
            );
        }
        fs::remove_file(&binary).unwrap();
        for is_linux in [true, false] {
            assert!(matches!(
                serving_route(&manifest, &serve_request("qwen-smoke"), is_linux).unwrap(),
                ServeRoute::Router { .. }
            ));
            // The selected backend is supported but its binary is gone: the error is
            // returned (no route, so nothing is started) and names the command that
            // restores it. `rocm engines install lemonade --reinstall` is a real
            // invocation: the `engines install` subcommand takes `--reinstall`, which
            // re-extracts the runtime and reinstalls the best backend.
            let error = serving_route(&manifest, &serve_request("owner/repo:Q4_0"), is_linux)
                .unwrap_err()
                .to_string();
            assert!(error.contains("no selected GPU llama-server"), "{error}");
            // This pins the wording only. That the command exists and takes `--reinstall`
            // is exercised by `@id:runtime-lemonade-backend-alignment-reported` and
            // `@id:runtime-lemonade-backend-alignment-opt-out` (runtime_setup.feature),
            // which run `rocm engines install lemonade --reinstall` and require it to
            // succeed.
            // That first scenario (runtime-16) deletes the selected backend's
            // llama-server, reinstalls, and requires the file to be back, using the
            // same layout as `direct_serve_binary`.
            // That a reinstall re-extracts the runtime over an existing one is
            // `a_version_change_forces_re_extraction_over_the_existing_runtime`
            // (install.rs).
            assert!(
                error.contains(&format!(
                    "run `{}` to restore it",
                    crate::REINSTALL_LEMONADE_COMMAND
                )),
                "{error}"
            );
        }
        // Recipe/backend refusal is independent of a missing packaged binary.
        fs::write(&binary, b"x").unwrap();
        let cpu_binary = manifest
            .runtime_dir
            .join("bin/llamacpp/cpu")
            .join(platform_binary_name("llama-server"));
        fs::create_dir_all(cpu_binary.parent().unwrap()).unwrap();
        fs::write(cpu_binary, b"x").unwrap();
        for (recipe, backend) in [
            ("oga", "vulkan"),
            (LLAMACPP_RECIPE, "cpu"),
            (LLAMACPP_RECIPE, "unknown"),
        ] {
            manifest.backend_recipe = recipe.to_owned();
            manifest.backend_name = backend.to_owned();
            for is_linux in [true, false] {
                assert!(matches!(
                    serving_route(&manifest, &serve_request("qwen-smoke"), is_linux).unwrap(),
                    ServeRoute::Router { .. }
                ));
                let error = serving_route(&manifest, &serve_request("owner/repo:Q4_0"), is_linux)
                    .unwrap_err()
                    .to_string();
                let expected = if recipe == LLAMACPP_RECIPE {
                    "does not support GPU direct serving"
                } else {
                    "does not support direct HF checkpoint serving"
                };
                assert!(error.contains(expected), "{error}");
                // A reinstall cannot make a CPU or non-llama.cpp backend servable, and
                // their binary may well be present, so neither claims it is missing.
                assert!(!error.contains("is installed under"), "{error}");
                assert!(!error.contains("--reinstall"), "{error}");
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_variant_errors_suggest_only_what_was_seen() {
        let dir = scratch_dir("variant-examples");
        let manifest = test_manifest(dir.join("runtime"));
        let error = resolve_direct_llama_model(&manifest, "owner/repo")
            .unwrap_err()
            .to_string();
        assert!(error.contains("`owner/repo` needs an explicit"), "{error}");
        // No quantization is suggested for a repo nothing has looked inside.
        assert!(error.contains("`owner/repo:<variant>`"), "{error}");
        assert!(!error.contains("Q4_K_M"), "{error}");
        // The same failure through the serve entry point returns the error and
        // no route, so nothing is downloaded or started.
        let error = serving_route(&manifest, &serve_request("owner/repo"), true)
            .unwrap_err()
            .to_string();
        assert!(error.contains("`owner/repo:<variant>`"), "{error}");
        assert!(!error.contains("Q4_K_M"), "{error}");

        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let snapshot = paths
            .cache_dir
            .join("huggingface/hub/models--owner--repo/snapshots/revision");
        fs::create_dir_all(&snapshot).unwrap();
        for file in ["model-Q4_0.gguf", "model-Q4_K_M.gguf"] {
            fs::write(snapshot.join(file), b"x").unwrap();
        }
        let ambiguous = parse_hf_checkpoint("owner/repo:Q4").unwrap();
        let error = direct_llama_model_path(&paths, &DirectLlamaModel::Checkpoint(ambiguous))
            .unwrap_err()
            .to_string();
        assert!(error.contains("matches multiple files"), "{error}");
        // The example is a real, unambiguous reference: it resolves to one file.
        assert!(
            error.contains("e.g. `owner/repo:model-Q4_0.gguf`"),
            "{error}"
        );
        let example = parse_hf_checkpoint("owner/repo:model-Q4_0.gguf").unwrap();
        assert!(
            direct_llama_model_path(&paths, &DirectLlamaModel::Checkpoint(example))
                .unwrap()
                .is_some()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_regression_complex_registered_models_use_router() {
        let dir = scratch_dir("registered-complex");
        let manifest = test_manifest(dir.join("runtime"));
        for (key, value) in [
            ("mmproj", serde_json::json!("owner/repo:mmproj.gguf")),
            (
                "checkpoints",
                serde_json::json!(["owner/repo:Q4_0", "owner/repo:mmproj.gguf"]),
            ),
            ("extra_files", serde_json::json!(["tokenizer.json"])),
            ("options", serde_json::json!({"ctx_size": 8192})),
            ("source", serde_json::json!("alternate")),
            ("unknown_option", serde_json::json!(true)),
            ("recipe_options", serde_json::json!({"ctx_size": 8192})),
            ("labels", serde_json::json!(["chat", "mtp"])),
            ("labels", serde_json::json!(["chat", "dflash"])),
            ("labels", serde_json::json!([123])),
            ("labels", serde_json::json!("reasoning")),
            ("size", serde_json::json!("0.38")),
            ("suggested", serde_json::json!(1)),
        ] {
            let mut metadata =
                serde_json::json!({"recipe": "llamacpp", "checkpoint": "owner/repo:Q4_0"});
            metadata[key] = value;
            write_registry(&manifest, serde_json::json!({"Complex-GGUF": metadata}));
            assert!(
                resolve_direct_llama_model(&manifest, "Complex-GGUF")
                    .unwrap()
                    .is_none(),
                "{key}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Classification labels do not change how a model is launched, so an entry
    /// carrying only those still serves directly, `chat` (added to every llamacpp
    /// entry by 2026.44.1) included. A label nobody has listed yet serves directly
    /// too: only the launch-flag labels are refused.
    #[test]
    fn simple_registered_models_with_chat_labels_serve_directly() {
        let dir = scratch_dir("registered-labels");
        let manifest = test_manifest(dir.join("runtime"));
        for label in [
            "chat",
            "reasoning",
            "tool-calling",
            "tools",
            "vision",
            "hot",
        ] {
            write_registry(
                &manifest,
                serde_json::json!({"Labelled-GGUF": {
                    "recipe": "llamacpp",
                    "checkpoint": "owner/repo:Q4_0",
                    "labels": [label],
                }}),
            );
            assert!(
                matches!(
                    resolve_direct_llama_model(&manifest, "Labelled-GGUF").unwrap(),
                    Some(DirectLlamaModel::Checkpoint(_))
                ),
                "{label}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Admitting `chat` must not let a launch-changing label or field ride along
    /// with it: any one launch-changing entry sends the model to the router.
    #[test]
    fn serving_regression_chat_label_with_launch_changing_entry_uses_router() {
        let dir = scratch_dir("registered-chat-mixed");
        let manifest = test_manifest(dir.join("runtime"));
        for (name, labels, mmproj) in [
            ("mtp after chat", serde_json::json!(["chat", "mtp"]), false),
            ("mtp before chat", serde_json::json!(["mtp", "chat"]), false),
            ("chat with mmproj", serde_json::json!(["chat"]), true),
        ] {
            let mut metadata = serde_json::json!({
                "recipe": "llamacpp",
                "checkpoint": "owner/repo:Q4_0",
                "labels": labels,
            });
            if mmproj {
                metadata["mmproj"] = serde_json::json!("owner/repo:mmproj.gguf");
            }
            write_registry(&manifest, serde_json::json!({"Mixed-GGUF": metadata}));
            assert!(
                resolve_direct_llama_model(&manifest, "Mixed-GGUF")
                    .unwrap()
                    .is_none(),
                "{name}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_regression_safe_variantless_registered_model_uses_router() {
        let dir = scratch_dir("registered-variantless");
        let manifest = test_manifest(dir.join("runtime"));
        write_registry(
            &manifest,
            serde_json::json!({
                "Variantless": {"recipe": "llamacpp", "checkpoint": "owner/repo"}
            }),
        );
        assert!(
            resolve_direct_llama_model(&manifest, "Variantless")
                .unwrap()
                .is_none()
        );
        assert!(resolve_direct_llama_model(&manifest, "owner/repo").is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_regression_unusable_catalog_uses_router() {
        let dir = scratch_dir("registered-unusable");
        let manifest = test_manifest(dir.join("runtime"));
        let catalog = manifest.runtime_dir.join("resources/server_models.json");
        fs::create_dir_all(catalog.parent().unwrap()).unwrap();
        for bytes in [b"[]".as_slice(), b"null".as_slice(), b"invalid".as_slice()] {
            fs::write(&catalog, bytes).unwrap();
            assert!(
                resolve_direct_llama_model(&manifest, "qwen-smoke")
                    .unwrap()
                    .is_none()
            );
        }
        fs::remove_file(&catalog).unwrap();
        fs::create_dir(&catalog).unwrap();
        assert!(
            resolve_direct_llama_model(&manifest, "qwen-smoke")
                .unwrap()
                .is_none()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_regression_registered_alias_resolves_exact_checkpoint() {
        let dir = scratch_dir("registered-alias");
        let manifest = test_manifest(dir.join("runtime"));
        write_registry(
            &manifest,
            serde_json::json!({
                "Qwen3-0.6B-GGUF": {"recipe": "llamacpp", "checkpoint": "unsloth/Qwen3-0.6B-GGUF:Q4_0"},
                "Other-GGUF": {"recipe": "llamacpp", "checkpoint": "owner/Other-GGUF:Q8_0"}
            }),
        );
        for alias in ["qwen-smoke", "tiny", " QWEN3-0.6B-GGUF "] {
            assert_eq!(
                resolve_direct_llama_checkpoint(&manifest, alias).unwrap(),
                parse_hf_checkpoint("unsloth/Qwen3-0.6B-GGUF:Q4_0")
            );
        }
        assert_eq!(
            resolve_direct_llama_checkpoint(&manifest, "Other-GGUF").unwrap(),
            parse_hf_checkpoint("owner/Other-GGUF:Q8_0")
        );
        assert_eq!(
            resolve_direct_llama_checkpoint(&manifest, "Other").unwrap(),
            None
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_regression_routes_unsafe_registered_metadata_to_the_router() {
        let dir = scratch_dir("registered-unsafe");
        let manifest = test_manifest(dir.join("runtime"));
        for checkpoint in [
            "../../etc/passwd:Q4_0",
            "owner/repo:../secret",
            "/tmp/model.gguf",
        ] {
            write_registry(
                &manifest,
                serde_json::json!({
                    "Unsafe-GGUF": {"recipe": "llamacpp", "checkpoint": checkpoint}
                }),
            );
            // Never served directly, and never turned into a path: the router
            // gets the name, as it did before direct serving existed.
            assert_eq!(
                resolve_direct_llama_checkpoint(&manifest, "Unsafe-GGUF").unwrap(),
                None,
                "{checkpoint}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Lemonade's own catalog writes `*` for "every file". It is not a safe
    /// filename, so direct serving cannot take it, but it is not malformed either:
    /// the serve must go to the router, and the fallback must agree.
    #[test]
    fn a_registered_wildcard_variant_routes_to_the_router_not_an_error() {
        let dir = scratch_dir("registered-wildcard");
        let mut manifest = test_manifest(dir.join("runtime"));
        manifest.backend_name = "vulkan".to_owned();
        write_registry(
            &manifest,
            serde_json::json!({
                "Wildcard-GGUF": {
                    "checkpoint": "owner/repo:*",
                    "recipe": "llamacpp",
                    "suggested": true,
                    "labels": ["chat", "reasoning"],
                    "size": 1.0
                }
            }),
        );
        let binary = manifest
            .runtime_dir
            .join("bin/llamacpp/vulkan")
            .join(platform_binary_name("llama-server"));
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"x").unwrap();
        for is_linux in [true, false] {
            assert!(
                matches!(
                    serving_route(&manifest, &serve_request("Wildcard-GGUF"), is_linux).unwrap(),
                    ServeRoute::Router { ref model_ref } if model_ref == "Wildcard-GGUF"
                ),
                "is_linux {is_linux}"
            );
            assert!(
                direct_fallback_route(&manifest, &serve_request("Wildcard-GGUF"), is_linux)
                    .is_none(),
                "is_linux {is_linux}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// `size` is part of the single-checkpoint shape: a negative one is not a
    /// catalog entry this module understands, and zero is.
    #[test]
    fn a_registered_entry_with_a_negative_size_stays_with_the_router() {
        let dir = scratch_dir("registered-size");
        let manifest = test_manifest(dir.join("runtime"));
        for (size, direct) in [(-1.0, false), (0.0, true), (0.38, true)] {
            write_registry(
                &manifest,
                serde_json::json!({
                    "Sized-GGUF": {
                        "checkpoint": "owner/repo:Q4_0",
                        "recipe": "llamacpp",
                        "size": size
                    }
                }),
            );
            assert_eq!(
                resolve_direct_llama_checkpoint(&manifest, "Sized-GGUF")
                    .unwrap()
                    .is_some(),
                direct,
                "size {size}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// Two different split models with the same shard count are not one set,
    /// whatever their indexes: serving the first would leave llama-server looking
    /// for shards of a model that is not there.
    #[test]
    fn shards_of_two_different_models_are_not_a_complete_set() {
        let dir = Path::new("/snapshots/rev");
        let paths = |names: [&str; 2]| names.map(|name| dir.join(name)).to_vec();
        assert_eq!(
            first_shard_of_complete_set(&paths(["a-00001-of-00002.gguf", "b-00002-of-00002.gguf"])),
            None
        );
        assert_eq!(
            first_shard_of_complete_set(&paths(["a-00002-of-00002.gguf", "a-00001-of-00002.gguf"])),
            Some(dir.join("a-00001-of-00002.gguf"))
        );
    }

    /// A variant that names a `.gguf` file is an exact filename, not a quantization
    /// label: when no file has that name, nothing matches, even though another
    /// file's name ends with the same text.
    #[test]
    fn an_exact_gguf_variant_that_is_absent_does_not_match_a_longer_file_name() {
        let ggufs = vec![PathBuf::from("/snapshots/rev/model-Q4_0.gguf")];
        assert_eq!(
            filter_ggufs_by_variant(ggufs.clone(), Some("Q4_0.gguf")),
            Vec::<PathBuf>::new()
        );
        // The same text as a label still matches by substring.
        assert_eq!(filter_ggufs_by_variant(ggufs.clone(), Some("Q4_0")), ggufs);
    }

    #[test]
    fn serving_regression_selected_backend_ignores_stale_rocm() {
        let dir = scratch_dir("selected-backend");
        let mut manifest = test_manifest(dir.join("runtime"));
        manifest.backend_name = "vulkan".to_owned();
        let base = manifest.runtime_dir.join("bin/llamacpp");
        for backend in ["rocm-stable", "vulkan", "cpu"] {
            fs::create_dir_all(base.join(backend)).unwrap();
            fs::write(
                base.join(backend)
                    .join(platform_binary_name("llama-server")),
                b"x",
            )
            .unwrap();
        }
        assert_eq!(
            direct_serve_binary(&manifest),
            Some(
                base.join("vulkan")
                    .join(platform_binary_name("llama-server"))
            )
        );
        fs::remove_dir_all(base.join("vulkan")).unwrap();
        assert_eq!(direct_serve_binary(&manifest), None);
        manifest.backend_name = "cpu".to_owned();
        assert_eq!(direct_serve_binary(&manifest), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_registered_recipe_boundaries_and_missing_registry() {
        let dir = scratch_dir("registry-boundaries");
        let manifest = test_manifest(dir.join("runtime"));
        assert!(
            resolve_direct_llama_model(&manifest, "qwen-smoke")
                .unwrap()
                .is_none()
        );
        write_registry(
            &manifest,
            serde_json::json!({
                "RecipeModel": {"recipe": "oga", "checkpoint": "not/a/gguf"},
                "NoCheckpoint": {"recipe": "llamacpp"},
                "MalformedCheckpoint": {"recipe": "llamacpp", "checkpoint": 123},
                "Exact-GGUF": {"recipe": "llamacpp", "checkpoint": "owner/repo:Q8_0"}
            }),
        );
        for name in [
            "RecipeModel",
            "Unknown-GGUF",
            "exact-gguf",
            "Exact",
            "../../escape",
            "NoCheckpoint",
            "MalformedCheckpoint",
        ] {
            assert!(
                resolve_direct_llama_model(&manifest, name)
                    .unwrap()
                    .is_none(),
                "{name}"
            );
        }
        assert!(resolve_direct_llama_model(&manifest, "owner/repo").is_err());
        for json in [b"[]".as_slice(), b"invalid".as_slice()] {
            fs::write(
                manifest.runtime_dir.join("resources/server_models.json"),
                json,
            )
            .unwrap();
            assert!(
                resolve_direct_llama_model(&manifest, "Exact-GGUF")
                    .unwrap()
                    .is_none()
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_registered_checkpoint_cache_rejects_ambiguous_variants() {
        let dir = scratch_dir("registry-cache");
        let manifest = test_manifest(dir.join("runtime"));
        let roots = vec![dir.join("hub-one"), dir.join("hub-two")];
        for root in &roots {
            let snapshot = root.join("models--owner--repo/snapshots/revision");
            fs::create_dir_all(&snapshot).unwrap();
            for file in ["model-Q4_0.gguf", "model-Q4_K_M.gguf"] {
                fs::write(snapshot.join(file), b"x").unwrap();
            }
            // A GGUF suffix on a directory is not a downloaded model file. This
            // fixture is handled by the `is_dir()` branch of `collect_gguf_files`; the
            // `is_file()` filter is covered by
            // `collect_gguf_files_skips_dangling_symlinks`.
            fs::create_dir_all(snapshot.join("directory-Q4.gguf")).unwrap();
        }
        write_registry(
            &manifest,
            serde_json::json!({
                "Exact-GGUF": {"recipe": "llamacpp", "checkpoint": "owner/repo:model-Q4_0.gguf"},
                "Ambiguous-GGUF": {"recipe": "llamacpp", "checkpoint": "owner/repo:Q4"}
            }),
        );
        let exact = resolve_direct_llama_checkpoint(&manifest, "Exact-GGUF")
            .unwrap()
            .unwrap();
        let matches = hf_checkpoint_gguf_matches_in_roots(&roots, &exact);
        assert_eq!(
            matches.len(),
            1,
            "same filename across cache roots is one quantization"
        );
        assert_eq!(matches[0].file_name().unwrap(), "model-Q4_0.gguf");
        let ambiguous = resolve_direct_llama_checkpoint(&manifest, "Ambiguous-GGUF")
            .unwrap()
            .unwrap();
        assert_eq!(
            hf_checkpoint_gguf_matches_in_roots(&roots, &ambiguous).len(),
            2
        );
        // Path resolution must reject ambiguous matching, not pick sorted first.
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let snapshot = paths
            .cache_dir
            .join("huggingface/hub/models--owner--repo/snapshots/revision");
        fs::create_dir_all(&snapshot).unwrap();
        for file in ["model-Q4_0.gguf", "model-Q4_K_M.gguf"] {
            fs::write(snapshot.join(file), b"x").unwrap();
        }
        assert!(direct_llama_model_path(&paths, &DirectLlamaModel::Checkpoint(ambiguous)).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_local_gguf_is_explicit_not_registry_path_metadata() {
        let dir = scratch_dir("local-gguf");
        let manifest = test_manifest(dir.join("runtime"));
        let model = dir.join("model.GGUF");
        fs::write(&model, b"x").unwrap();
        let local = resolve_direct_llama_model(&manifest, model.to_str().unwrap())
            .unwrap()
            .unwrap();
        assert!(matches!(local, DirectLlamaModel::Local(ref path) if path == &model));
        write_registry(
            &manifest,
            serde_json::json!({
                "Path-GGUF": {"recipe": "llamacpp", "checkpoint": model}
            }),
        );
        // A registry entry never names a local file to serve: it is left to the
        // router, not read as a path.
        assert!(
            resolve_direct_llama_model(&manifest, "Path-GGUF")
                .unwrap()
                .is_none()
        );
        let non_gguf = dir.join("model.txt");
        fs::write(&non_gguf, b"x").unwrap();
        assert!(
            resolve_direct_llama_model(&manifest, non_gguf.to_str().unwrap())
                .unwrap()
                .is_none()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parses_canonical_hugging_face_checkpoints() {
        assert_eq!(
            parse_hf_checkpoint("LiquidAI/LFM2.5-230M-GGUF:Q4_0"),
            Some(HfCheckpoint {
                owner: "LiquidAI".to_owned(),
                repo: "LFM2.5-230M-GGUF".to_owned(),
                variant: Some("Q4_0".to_owned()),
            })
        );
        assert_eq!(
            parse_hf_checkpoint("unsloth/Qwen3-0.6B-GGUF"),
            Some(HfCheckpoint {
                owner: "unsloth".to_owned(),
                repo: "Qwen3-0.6B-GGUF".to_owned(),
                variant: None,
            })
        );
    }

    #[test]
    fn rejects_non_checkpoint_model_refs() {
        // Built-in aliases and bare registered names have no owner/repo pair.
        assert!(parse_hf_checkpoint("qwen").is_none());
        assert!(parse_hf_checkpoint(DEFAULT_MODEL).is_none());
        assert!(parse_hf_checkpoint("").is_none());
        assert!(parse_hf_checkpoint("/model.gguf").is_none());
        assert!(parse_hf_checkpoint("owner/").is_none());
        assert!(parse_hf_checkpoint("owner/repo/extra").is_none());
        assert!(parse_hf_checkpoint("owner/repo:").is_none());
    }

    #[test]
    fn checkpoint_matches_prefer_the_highest_priority_cache_root() {
        let dir = scratch_dir("root-priority");
        // The higher-priority root sorts after the lower one alphabetically, so a
        // merged-then-sorted list would pick the wrong file.
        let high = dir.join("zz-high");
        let low = dir.join("aa-low");
        let roots = vec![high.clone(), low.clone()];
        let checkpoint = parse_hf_checkpoint("owner/repo:model-Q4_0.gguf").unwrap();
        let snapshot_file =
            |root: &Path| root.join("models--owner--repo/snapshots/revision/model-Q4_0.gguf");
        for root in [&high, &low] {
            let file = snapshot_file(root);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, b"x").unwrap();
        }
        assert_eq!(
            hf_checkpoint_gguf_matches_in_roots(&roots, &checkpoint),
            vec![snapshot_file(&high)],
            "the highest-priority root wins, not the alphabetically first path"
        );

        // A file present only in the lower-priority root is still found.
        fs::remove_file(snapshot_file(&high)).unwrap();
        assert_eq!(
            hf_checkpoint_gguf_matches_in_roots(&roots, &checkpoint),
            vec![snapshot_file(&low)]
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_path_traversal_in_checkpoint_components() {
        // A crafted reference must not be able to escape the model cache directory.
        assert!(parse_hf_checkpoint("../../etc/passwd").is_none());
        assert!(parse_hf_checkpoint("..:Q4_0").is_none());
        assert!(parse_hf_checkpoint("owner/..").is_none());
        assert!(parse_hf_checkpoint("owner/repo:../secret").is_none());
        assert!(parse_hf_checkpoint(r"owner\..\..--x/repo").is_none());
        assert!(parse_hf_checkpoint("owner/repo:a/b.gguf").is_none());
    }

    #[test]
    fn serving_regression_exact_filename_never_substitutes_suffix_match() {
        assert!(
            filter_ggufs_by_variant(
                vec![PathBuf::from("/cache/other-model.gguf")],
                Some("model.gguf")
            )
            .is_empty()
        );
    }

    #[test]
    fn only_a_variantless_checkpoint_needs_a_variant() {
        let message = hf_checkpoint_variant_required("owner/repo")
            .expect("a bare owner/repo names no GGUF file and cannot be served");
        assert!(
            message.contains("`owner/repo:<variant>`"),
            "the refusal must show the form that would work, got:\n{message}"
        );
        // Nothing here has read the repository's file list, so an example
        // quantization would be invented — and following invented advice fails a
        // second time.
        assert!(
            !message.contains("Q4_K_M") && !message.contains("Q4_0"),
            "the refusal must not suggest a quantization the CLI has not seen, got:\n{message}"
        );
        // On Windows this refusal is the user's only sight of the problem, and a
        // Windows console on the OEM code page turns non-ASCII punctuation into
        // mojibake (ROCMAI-543).
        assert!(
            message.is_ascii(),
            "the refusal must be ASCII-only to survive a Windows console, got:\n{message}"
        );
        // A variant was given, so this objection does not apply.
        assert_eq!(hf_checkpoint_variant_required("owner/repo:Q4_0"), None);
        // Short names are not checkpoints, so this check has no opinion on them.
        assert_eq!(hf_checkpoint_variant_required("qwen"), None);
        assert_eq!(hf_checkpoint_variant_required(DEFAULT_MODEL), None);
    }

    #[test]
    fn selects_gguf_by_variant() {
        // Real filenames use the quant label without the `-GGUF` repo suffix, so a
        // substring match on the `:variant` selects the right file.
        let ggufs = vec![
            PathBuf::from("/cache/LFM2.5-230M-Q4_0.gguf"),
            PathBuf::from("/cache/LFM2.5-230M-Q8_0.gguf"),
        ];
        assert_eq!(
            filter_ggufs_by_variant(ggufs.clone(), Some("q4_0"))
                .into_iter()
                .next(),
            Some(PathBuf::from("/cache/LFM2.5-230M-Q4_0.gguf"))
        );
        assert_eq!(
            filter_ggufs_by_variant(ggufs.clone(), Some("LFM2.5-230M-Q8_0.gguf"))
                .into_iter()
                .next(),
            Some(PathBuf::from("/cache/LFM2.5-230M-Q8_0.gguf"))
        );
        assert_eq!(
            filter_ggufs_by_variant(ggufs.clone(), None)
                .into_iter()
                .next(),
            Some(PathBuf::from("/cache/LFM2.5-230M-Q4_0.gguf"))
        );
        assert_eq!(
            filter_ggufs_by_variant(ggufs, Some("Q2_K"))
                .into_iter()
                .next(),
            None
        );
    }

    #[test]
    fn ambiguous_variant_matches_multiple_ggufs() {
        // A partial label like `Q4` matches several quants; the caller must refuse to
        // pick. A full label or exact filename resolves to exactly one.
        let ggufs = vec![
            PathBuf::from("/cache/LFM2.5-230M-Q4_0.gguf"),
            PathBuf::from("/cache/LFM2.5-230M-Q4_K_M.gguf"),
        ];
        assert_eq!(filter_ggufs_by_variant(ggufs.clone(), Some("Q4")).len(), 2);
        assert_eq!(
            filter_ggufs_by_variant(ggufs.clone(), Some("Q4_0")).len(),
            1
        );
        assert_eq!(
            filter_ggufs_by_variant(ggufs, Some("LFM2.5-230M-Q4_K_M.gguf")).len(),
            1
        );
    }

    #[test]
    fn direct_serve_binary_uses_selected_gpu_backend_and_skips_cpu() {
        let dir = scratch_dir("find-server");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        for backend in ["cpu", "vulkan"] {
            let backend_dir = llamacpp.join(backend);
            fs::create_dir_all(&backend_dir).unwrap();
            fs::write(backend_dir.join(platform_binary_name("llama-server")), b"x").unwrap();
        }
        let mut manifest = test_manifest(runtime_dir);
        manifest.backend_name = "vulkan".to_owned();
        // Both cpu and vulkan exist; the GPU backend is chosen and cpu is never selected.
        assert_eq!(
            direct_serve_binary(&manifest),
            Some(
                llamacpp
                    .join("vulkan")
                    .join(platform_binary_name("llama-server"))
            )
        );
        // With only cpu present, nothing is returned (no silent CPU fallback).
        fs::remove_dir_all(llamacpp.join("vulkan")).unwrap();
        assert_eq!(direct_serve_binary(&manifest), None);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn direct_serve_binary_finds_build_numbered_nesting() {
        // Some Lemonade llama.cpp releases extract one level deeper than
        // `<backend>/llama-server`, e.g. `rocm-stable/llama-b11580/llama-server`.
        let dir = scratch_dir("find-server-nested");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let nested = llamacpp.join("rocm-stable").join("llama-b11580");
        fs::create_dir_all(&nested).unwrap();
        let server = nested.join(platform_binary_name("llama-server"));
        fs::write(&server, b"x").unwrap();
        let manifest = test_manifest(runtime_dir);
        assert_eq!(direct_serve_binary(&manifest), Some(server.clone()));
        assert_eq!(llama_server_backend_label(&server), "rocm-stable");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn direct_serve_binary_for_rocm_follows_family_priority() {
        let dir = scratch_dir("find-server-priority");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        let install = |backend: &str| {
            let backend_dir = llamacpp.join(backend);
            fs::create_dir_all(&backend_dir).unwrap();
            fs::write(backend_dir.join(&server), b"x").unwrap();
        };
        let manifest = test_manifest(runtime_dir);

        // The manifest selects `rocm`. A host whose ROCm build sits in the nightly
        // directory still serves from it, and a vulkan install is never used.
        install("rocm-nightly");
        install("vulkan");
        assert_eq!(
            direct_serve_binary(&manifest),
            Some(llamacpp.join("rocm-nightly").join(&server))
        );

        // With rocm-stable also present, it wins: it is first in the ROCm family order.
        install("rocm-stable");
        assert_eq!(
            direct_serve_binary(&manifest),
            Some(llamacpp.join("rocm-stable").join(&server))
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn collect_gguf_files_recurses_and_filters() {
        let dir = scratch_dir("collect-gguf");
        fs::create_dir_all(dir.join("shard")).unwrap();
        fs::write(dir.join("model-Q4_0.gguf"), b"x").unwrap();
        fs::write(dir.join("notes.txt"), b"x").unwrap();
        fs::write(dir.join("shard").join("model-Q8_0.gguf"), b"x").unwrap();
        let mut found = Vec::new();
        collect_gguf_files(&dir, &mut found, 0);
        let mut names = found
            .iter()
            .filter_map(|path| path.file_name().and_then(|name| name.to_str()))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, vec!["model-Q4_0.gguf", "model-Q8_0.gguf"]);
        fs::remove_dir_all(&dir).ok();
    }

    /// Hugging Face snapshots hold symlinks into `blobs/`; one whose blob is gone (an
    /// interrupted download) is neither a directory nor a file, so only the `is_file()`
    /// check keeps it out of the model list.
    #[cfg(unix)]
    #[test]
    fn collect_gguf_files_skips_dangling_symlinks() {
        let dir = scratch_dir("collect-gguf-dangling");
        fs::write(dir.join("real-Q4_0.gguf"), b"x").unwrap();
        std::os::unix::fs::symlink(dir.join("missing-blob"), dir.join("dangling-Q8_0.gguf"))
            .unwrap();
        assert!(!dir.join("dangling-Q8_0.gguf").is_dir());
        let mut found = Vec::new();
        collect_gguf_files(&dir, &mut found, 0);
        assert_eq!(found, vec![dir.join("real-Q4_0.gguf")]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn download_uses_validated_checkpoint_ref_not_the_alias_and_returns_the_file() {
        let dir = scratch_dir("download-ref");
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let checkpoint = parse_hf_checkpoint("pull-test-owner/pull-test-repo:Q4_0").unwrap();
        let model = DirectLlamaModel::Checkpoint(checkpoint);
        let snapshot = paths
            .cache_dir
            .join("huggingface/hub/models--pull-test-owner--pull-test-repo/snapshots/revision");
        let mut pulled = Vec::new();
        let path = ensure_model_with_download(&paths, "qwen-smoke", &model, |reference| {
            pulled.push(reference.to_owned());
            fs::create_dir_all(&snapshot).unwrap();
            fs::write(snapshot.join("Qwen3-0.6B-Q4_0.gguf"), b"x").unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!(pulled, ["pull-test-owner/pull-test-repo:Q4_0"]);
        assert_eq!(path, snapshot.join("Qwen3-0.6B-Q4_0.gguf"));
        // A cached file is served without pulling again.
        let path = ensure_model_with_download(&paths, "qwen-smoke", &model, |_| {
            panic!("cached model must not be pulled")
        })
        .unwrap();
        assert_eq!(path, snapshot.join("Qwen3-0.6B-Q4_0.gguf"));
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn real_download_closure_pulls_the_checkpoint_not_the_requested_alias() {
        use crate::test_http::fake_runtime;
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        // The fake `lemonade pull` drops the GGUF into the cache, as the real one does.
        let manifest = fake_runtime::manifest(
            dir,
            0,
            Some("models--pull-test-owner--pull-test-repo/snapshots/rev/model-Q4_0.gguf"),
        );
        let runtime = LemonadeRuntime { manifest };
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        // A request whose text is an alias, resolved to a registered checkpoint.
        let request = serve_request("qwen-smoke");
        let model = DirectLlamaModel::Checkpoint(
            parse_hf_checkpoint("pull-test-owner/pull-test-repo:Q4_0").unwrap(),
        );
        let path = ensure_model_in(
            &paths,
            &request,
            &runtime,
            &LemonadeProcessEnvironment::default(),
            None,
            &model,
            &ParentRuntimeEnvironment::rooted_at(dir),
        )
        .unwrap();
        assert!(path.is_file(), "{}", path.display());
        let pulls = fake_runtime::calls(dir)
            .into_iter()
            .filter(|call| call.contains(" pull "))
            .collect::<Vec<_>>();
        assert_eq!(pulls.len(), 1, "{pulls:?}");
        let argv = pulls[0].split_whitespace().collect::<Vec<_>>();
        assert_eq!(
            argv[argv.len() - 2..],
            ["pull", "pull-test-owner/pull-test-repo:Q4_0"],
            "{pulls:?}"
        );
        assert!(!pulls[0].contains("qwen-smoke"), "{pulls:?}");
    }

    /// The download path spawns its own `lemond` and waits for it, and the
    /// wiring that ends that wait early is this call site's own
    /// `&mut || child.state()`. The pull test above never exercises it -- its
    /// `lemond` idles until it is killed -- and a test of the shared wait
    /// function with a hand-fed closure cannot catch a mistake here (a closure
    /// that always says `Running`, or one capturing the wrong child). So this
    /// drives the real call site with a real `lemond` that dies at its first
    /// instruction: the download fails at once with that exit code, rather than
    /// idling out the 30-second timeout (ROCMAI-545).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_download_readiness_wait_ends_at_once_when_the_lemond_it_spawned_has_exited() {
        use crate::test_http::fake_runtime;
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_runtime::manifest(dir, 0, None);
        // Over the idling `lemond` and the argv-recording `lemonade` the shared
        // fixture plants: this one exits at once, and `status` never succeeds,
        // so only the child's own exit can end the wait.
        fake_runtime::write_executable(&dir.join("lemond"), "#!/bin/sh\nexit 7\n");
        fake_runtime::write_executable(&dir.join("lemonade"), "#!/bin/sh\nexit 1\n");
        let runtime = LemonadeRuntime { manifest };
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        // A checkpoint name nothing else can have cached, so the download the
        // wait guards is actually attempted.
        let request = serve_request("exited-lemond-owner/exited-lemond-repo:Q4_0");
        let model = DirectLlamaModel::Checkpoint(
            parse_hf_checkpoint("exited-lemond-owner/exited-lemond-repo:Q4_0").unwrap(),
        );

        let started = std::time::Instant::now();
        let error = ensure_model_in(
            &paths,
            &request,
            &runtime,
            &LemonadeProcessEnvironment::default(),
            None,
            &model,
            &ParentRuntimeEnvironment::rooted_at(dir),
        )
        .expect_err("a `lemond` that exited cannot download the model");
        let rendered = format!("{error:#}");

        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the download sat out its readiness timeout against a server that had already exited"
        );
        assert!(rendered.contains("the server exited"), "{rendered}");
        assert!(rendered.contains("exit code 7 (0x00000007)"), "{rendered}");
    }

    // Split (sharded) GGUF resolution has no Gherkin scenario: it needs a real
    // multi-shard checkpoint of several GiB, or a staged Lemonade runtime the
    // e2e harness cannot fabricate.
    #[test]
    fn split_gguf_variant_resolves_to_its_first_shard() {
        let dir = scratch_dir("sharded");
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let model = DirectLlamaModel::Checkpoint(
            parse_hf_checkpoint("shard-test-owner/shard-test-repo:Q4_K_M").unwrap(),
        );
        let folder = paths
            .cache_dir
            .join("huggingface/hub/models--shard-test-owner--shard-test-repo/snapshots/rev/Q4_K_M");
        fs::create_dir_all(&folder).unwrap();
        // One shard of two: the set is incomplete, so it counts as not downloaded
        // (and is pulled again) rather than being served partial.
        fs::write(folder.join("model-Q4_K_M-00002-of-00002.gguf"), b"x").unwrap();
        assert_eq!(direct_llama_model_path(&paths, &model).unwrap(), None);
        // Both shards present: one model, served from the first shard.
        fs::write(folder.join("model-Q4_K_M-00001-of-00002.gguf"), b"x").unwrap();
        assert_eq!(
            direct_llama_model_path(&paths, &model).unwrap(),
            Some(folder.join("model-Q4_K_M-00001-of-00002.gguf"))
        );
        // An unrelated file with the same label makes it ambiguous again.
        fs::write(folder.join("other-Q4_K_M.gguf"), b"x").unwrap();
        let error = direct_llama_model_path(&paths, &model)
            .unwrap_err()
            .to_string();
        assert!(error.contains("matches multiple files"), "{error}");
        fs::remove_dir_all(&dir).ok();
    }

    fn shard_test_paths(dir: &Path) -> AppPaths {
        AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        }
    }

    fn shard_checkpoint(variant: &str) -> DirectLlamaModel {
        DirectLlamaModel::Checkpoint(
            parse_hf_checkpoint(&format!("shard-test-owner/shard-test-repo:{variant}")).unwrap(),
        )
    }

    fn shard_snapshot(paths: &AppPaths, revision: &str) -> PathBuf {
        let folder = paths.cache_dir.join(format!(
            "huggingface/hub/models--shard-test-owner--shard-test-repo/snapshots/{revision}"
        ));
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn split_set_ambiguity_suggestion_resolves_to_the_whole_set() {
        let dir = scratch_dir("shard-suggestion");
        let paths = shard_test_paths(&dir);
        let folder = shard_snapshot(&paths, "rev");
        for file in [
            "model-Q4_K_M-00001-of-00002.gguf",
            "model-Q4_K_M-00002-of-00002.gguf",
            "other-Q4_K_M.gguf",
        ] {
            fs::write(folder.join(file), b"x").unwrap();
        }
        let error = direct_llama_model_path(&paths, &shard_checkpoint("Q4_K_M"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("matches multiple files"), "{error}");
        let suggestion = error
            .split_once("e.g. `shard-test-owner/shard-test-repo:")
            .and_then(|(_, rest)| rest.split_once('`'))
            .map_or_else(
                || panic!("no suggestion in {error}"),
                |(variant, _)| variant.to_owned(),
            );
        assert!(suggestion.contains("-of-"), "{suggestion}");
        // The suggestion, fed back, serves the split model from its first shard.
        assert_eq!(
            direct_llama_model_path(&paths, &shard_checkpoint(&suggestion)).unwrap(),
            Some(folder.join("model-Q4_K_M-00001-of-00002.gguf"))
        );
        // A shard name alone never serves a partial set.
        fs::remove_file(folder.join("model-Q4_K_M-00002-of-00002.gguf")).unwrap();
        assert_eq!(
            direct_llama_model_path(&paths, &shard_checkpoint(&suggestion)).unwrap(),
            None
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shards_spread_over_cache_roots_are_not_a_complete_set() {
        let dir = scratch_dir("shard-roots");
        let checkpoint = parse_hf_checkpoint("shard-test-owner/shard-test-repo:Q4_K_M").unwrap();
        let mut roots = Vec::new();
        for (name, shard) in [("h1", 1), ("h2", 2)] {
            let root = dir.join(name);
            let folder = root.join("models--shard-test-owner--shard-test-repo/snapshots/rev");
            fs::create_dir_all(&folder).unwrap();
            fs::write(
                folder.join(format!("model-Q4_K_M-0000{shard}-of-00002.gguf")),
                b"x",
            )
            .unwrap();
            roots.push(root);
        }
        let matches = hf_checkpoint_gguf_matches_in_roots(&roots, &checkpoint);
        assert_eq!(matches.len(), 2, "{matches:?}");
        assert_eq!(first_shard_of_complete_set(&matches), None);
        assert!(is_incomplete_shard_set(&matches));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shards_spread_over_snapshot_revisions_are_not_a_complete_set() {
        let dir = scratch_dir("shard-revisions");
        let paths = shard_test_paths(&dir);
        for (revision, shard) in [("revA", 1), ("revB", 2)] {
            fs::write(
                shard_snapshot(&paths, revision)
                    .join(format!("model-Q4_K_M-0000{shard}-of-00002.gguf")),
                b"x",
            )
            .unwrap();
        }
        assert_eq!(
            direct_llama_model_path(&paths, &shard_checkpoint("Q4_K_M")).unwrap(),
            None
        );
        // The same two shards in one revision are served.
        let folder = shard_snapshot(&paths, "revA");
        fs::write(folder.join("model-Q4_K_M-00002-of-00002.gguf"), b"x").unwrap();
        assert_eq!(
            direct_llama_model_path(&paths, &shard_checkpoint("Q4_K_M")).unwrap(),
            Some(folder.join("model-Q4_K_M-00001-of-00002.gguf"))
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn complete_snapshot_is_not_shadowed_by_an_older_partial_download() {
        let temporary = tempfile::tempdir().unwrap();
        let paths = shard_test_paths(temporary.path());
        let partial = shard_snapshot(&paths, "aaa");
        let complete = shard_snapshot(&paths, "bbb");
        let first = "model-Q4_K_M-00001-of-00002.gguf";
        fs::write(partial.join(first), b"x").unwrap();
        for file in [first, "model-Q4_K_M-00002-of-00002.gguf"] {
            fs::write(complete.join(file), b"x").unwrap();
        }
        for variant in ["Q4_K_M", first] {
            let model = shard_checkpoint(variant);
            let file = ensure_model_with_download(&paths, "req", &model, |_| {
                panic!("a complete cached revision must not trigger a pull")
            })
            .unwrap();
            assert_eq!(file, complete.join(first));
        }
        // A second unrelated model remains ambiguous; preferring a complete
        // revision must not turn a broad quantization into an arbitrary choice.
        fs::write(complete.join("other-Q4_K_M.gguf"), b"x").unwrap();
        assert!(
            direct_llama_model_path(&paths, &shard_checkpoint("Q4_K_M"))
                .unwrap_err()
                .to_string()
                .contains("matches multiple files")
        );
    }

    #[test]
    fn shard_indexes_outside_the_declared_range_are_not_a_complete_set() {
        let dir = scratch_dir("shard-range");
        let paths = shard_test_paths(&dir);
        let folder = shard_snapshot(&paths, "rev");
        for file in [
            "model-Q4_K_M-00001-of-00002.gguf",
            "model-Q4_K_M-00003-of-00002.gguf",
        ] {
            fs::write(folder.join(file), b"x").unwrap();
        }
        assert_eq!(
            direct_llama_model_path(&paths, &shard_checkpoint("Q4_K_M")).unwrap(),
            None
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn shard_parsing_requires_the_split_naming_scheme() {
        let parse = |name: &str| parse_gguf_shard(Path::new(name));
        assert_eq!(
            parse("gpt-oss-120b-Q4_K_M-00001-of-00002.gguf"),
            Some(("gpt-oss-120b-Q4_K_M".to_owned(), 1, 2))
        );
        assert_eq!(parse("model-Q4_K_M.gguf"), None);
        assert_eq!(parse("model-1-of-2.gguf"), None);
        assert_eq!(parse("model-00001-of-00002.bin"), None);
        assert_eq!(parse("-00001-of-00002.gguf"), None);
    }

    #[test]
    fn download_error_is_returned_and_missing_file_after_pull_is_an_error() {
        let dir = scratch_dir("download-error");
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let model = DirectLlamaModel::Checkpoint(
            parse_hf_checkpoint("pull-test-owner/pull-test-repo:model-Q4_0.gguf").unwrap(),
        );
        let error = ensure_model_with_download(&paths, "alias", &model, |_| {
            anyhow::bail!("Lemonade pull of `pull-test-owner/pull-test-repo:model-Q4_0.gguf` failed with status 7")
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("failed with status 7"), "{error}");
        // A pull that exits zero without leaving the file is still an error.
        let error = ensure_model_with_download(&paths, "alias", &model, |_| Ok(()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("did not download `alias`"), "{error}");
        // A missing local GGUF is never pulled.
        let local = DirectLlamaModel::Local(dir.join("gone.gguf"));
        let error = ensure_model_with_download(&paths, "gone.gguf", &local, |_| {
            panic!("a local GGUF has nothing to pull")
        })
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("local GGUF `gone.gguf` is missing"),
            "{error}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// Entries shaped like the released 2026.44.1 `server_models.json`, where every
    /// llamacpp entry carries a `chat` label. Entries labelled `mtp` or `dflash`
    /// route to the router; the `mmproj` and `*` entries below do so for their shape.
    fn released_catalog_entries() -> serde_json::Value {
        serde_json::json!({
            "Qwen3-4B-Instruct-2507-GGUF": {
                "checkpoint": "unsloth/Qwen3-4B-Instruct-2507-GGUF:Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                "recipe": "llamacpp",
                "suggested": true,
                "labels": ["chat"],
                "size": 2.5
            },
            "Qwen3-0.6B-GGUF": {
                "checkpoint": "unsloth/Qwen3-0.6B-GGUF:Q4_0",
                "recipe": "llamacpp",
                "suggested": true,
                "labels": ["chat", "reasoning"],
                "size": 0.38
            },
            "Qwen3.5-0.8B-GGUF": {
                "checkpoint": "unsloth/Qwen3.5-0.8B-GGUF:Qwen3.5-0.8B-UD-Q4_K_XL.gguf",
                "mmproj": "mmproj-F16.gguf",
                "recipe": "llamacpp",
                "suggested": true,
                "labels": ["chat", "vision"],
                "size": 0.764
            },
            "gpt-oss-120b-mxfp-GGUF": {
                "checkpoint": "ggml-org/gpt-oss-120b-GGUF:*",
                "recipe": "llamacpp",
                "suggested": true,
                "labels": ["chat", "reasoning", "tool-calling"],
                "size": 63.0
            }
        })
    }

    /// The entry for the default small model as the pinned 2026.47.1 release
    /// ships it (unchanged since 2026.44.1): the same checkpoint as in 11.5.1,
    /// now also labelled `chat`.
    #[test]
    fn the_pinned_release_catalog_entry_for_the_small_model_routes_direct() {
        let dir = scratch_dir("pinned-release-catalog");
        let mut manifest = test_manifest(dir.join("runtime"));
        manifest.backend_name = "vulkan".to_owned();
        write_registry(
            &manifest,
            serde_json::json!({
                "Qwen3-0.6B-GGUF": {
                    "checkpoint": "unsloth/Qwen3-0.6B-GGUF:Q4_0",
                    "recipe": "llamacpp",
                    "suggested": true,
                    "labels": ["chat", "reasoning"],
                    "size": 0.38
                }
            }),
        );
        let binary = manifest
            .runtime_dir
            .join("bin/llamacpp/vulkan")
            .join(platform_binary_name("llama-server"));
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"x").unwrap();
        let route = serving_route(&manifest, &serve_request("Qwen3-0.6B-GGUF"), true).unwrap();
        let ServeRoute::Direct { model, server } = route else {
            panic!(
                "a `chat`-labelled registered GGUF should serve directly, not through the router"
            );
        };
        assert_eq!(server, binary);
        assert!(
            matches!(&model, DirectLlamaModel::Checkpoint(found) if found.model_ref() == "unsloth/Qwen3-0.6B-GGUF:Q4_0"),
            "{model:?}"
        );
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn released_catalog_default_model_routes_direct_with_binary_and_router_without() {
        let dir = scratch_dir("released-catalog");
        let mut manifest = test_manifest(dir.join("runtime"));
        manifest.backend_name = "vulkan".to_owned();
        write_registry(&manifest, released_catalog_entries());
        let binary = manifest
            .runtime_dir
            .join("bin/llamacpp/vulkan")
            .join(platform_binary_name("llama-server"));

        // The engine default is the first released entry.
        assert_eq!(DEFAULT_MODEL, "Qwen3-4B-Instruct-2507-GGUF");
        let direct_checkpoints = [
            (
                DEFAULT_MODEL,
                "unsloth/Qwen3-4B-Instruct-2507-GGUF:Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            ),
            ("Qwen3-0.6B-GGUF", "unsloth/Qwen3-0.6B-GGUF:Q4_0"),
        ];

        // No selected-backend binary: every entry stays on the router.
        for name in [DEFAULT_MODEL, "Qwen3-0.6B-GGUF", "Qwen3.5-0.8B-GGUF"] {
            assert!(
                matches!(
                    serving_route(&manifest, &serve_request(name), true).unwrap(),
                    ServeRoute::Router { ref model_ref } if model_ref == name
                ),
                "{name}"
            );
        }

        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"x").unwrap();
        for (name, checkpoint) in direct_checkpoints {
            let route = serving_route(&manifest, &serve_request(name), true).unwrap();
            let ServeRoute::Direct { model, server } = route else {
                panic!("{name} should serve directly with a selected-backend binary");
            };
            assert_eq!(server, binary);
            assert!(
                matches!(&model, DirectLlamaModel::Checkpoint(found) if found.model_ref() == checkpoint),
                "{name}: {model:?}"
            );
        }
        // The multimodal entry carries `mmproj`, which only the router handles.
        assert!(matches!(
            serving_route(&manifest, &serve_request("Qwen3.5-0.8B-GGUF"), true).unwrap(),
            ServeRoute::Router { model_ref } if model_ref == "Qwen3.5-0.8B-GGUF"
        ));
        // `ggml-org/gpt-oss-120b-GGUF:*` is how the catalog says "every file". Its
        // variant is not a filename, so it is never served directly; with the
        // binary present it still goes to the router on Linux and elsewhere, and
        // is not an error on either. The fallback after a router failure agrees.
        let wildcard = "gpt-oss-120b-mxfp-GGUF";
        for is_linux in [true, false] {
            assert!(
                matches!(
                    serving_route(&manifest, &serve_request(wildcard), is_linux).unwrap(),
                    ServeRoute::Router { ref model_ref } if model_ref == wildcard
                ),
                "is_linux {is_linux}"
            );
            assert!(
                direct_fallback_route(&manifest, &serve_request(wildcard), is_linux).is_none(),
                "is_linux {is_linux}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rocm_channel_names_are_not_manifest_backends() {
        // Installs record `rocm` or `vulkan`; `rocm-stable` and `rocm-nightly` are only
        // directory names inside the `rocm` family, so a manifest naming one finds
        // nothing and is refused as an unsupported backend, not as a missing install.
        let dir = scratch_dir("channel-names");
        let mut manifest = test_manifest(dir.join("runtime"));
        let stable = manifest.runtime_dir.join("bin/llamacpp/rocm-stable");
        fs::create_dir_all(&stable).unwrap();
        fs::write(stable.join(platform_binary_name("llama-server")), b"x").unwrap();
        assert!(direct_serve_binary(&manifest).is_some());
        for name in ["rocm-stable", "rocm-nightly"] {
            manifest.backend_name = name.to_owned();
            assert_eq!(direct_serve_binary(&manifest), None, "{name}");
            let error = serving_route(&manifest, &serve_request("owner/repo:Q4_0"), true)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("does not support GPU direct serving"),
                "{error}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    fn test_manifest(runtime_dir: PathBuf) -> LemonadeInstallManifest {
        LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: rocm_deps::LEMONADE_VERSION.to_owned(),
            runtime_dir,
            lemond: PathBuf::from("lemond"),
            lemonade: PathBuf::from("lemonade"),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: ROCM_BACKEND_NAME.to_owned(),
            installed_at_unix_ms: 0,
        }
    }

    #[test]
    fn direct_qwen_lookup_checks_huggingface_cache_env() {
        let paths = AppPaths {
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("rocm-cache"),
        };
        let roots = hf_cache_roots_from(
            &paths,
            |name| match name {
                "HUGGINGFACE_HUB_CACHE" => Some(PathBuf::from("hf-hub")),
                "HF_HOME" => Some(PathBuf::from("hf-home")),
                "HOME" => Some(PathBuf::from("home")),
                _ => None,
            },
            // `HOME` is set above, so the fallback must never be consulted.
            || panic!("home_dir fallback must not run when HOME is set"),
        );

        assert_eq!(
            roots,
            vec![
                PathBuf::from("hf-hub"),
                PathBuf::from("hf-home").join("hub"),
                PathBuf::from("rocm-cache").join("huggingface").join("hub"),
                PathBuf::from("home")
                    .join(".cache")
                    .join("huggingface")
                    .join("hub"),
            ]
        );
    }

    #[test]
    fn hf_cache_roots_falls_back_to_platform_home_when_home_unset() {
        // Windows never sets `HOME`, but Lemonade still caches under
        // `%USERPROFILE%\.cache\huggingface\hub`; the lookup must fall back to the
        // platform home directory (here standing in for `runtime_home_dir`, which
        // itself resolves `USERPROFILE` on Windows) rather than skip the hub cache.
        let paths = AppPaths {
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("rocm-cache"),
        };
        let roots = hf_cache_roots_from(
            &paths,
            |_name| None,
            || Some(PathBuf::from(r"C:\Users\dev")),
        );

        assert_eq!(
            roots,
            vec![
                PathBuf::from("rocm-cache").join("huggingface").join("hub"),
                PathBuf::from(r"C:\Users\dev")
                    .join(".cache")
                    .join("huggingface")
                    .join("hub"),
            ]
        );
    }

    #[test]
    fn hf_cache_roots_skips_home_fallback_when_platform_home_unavailable() {
        let paths = AppPaths {
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("rocm-cache"),
        };
        let roots = hf_cache_roots_from(&paths, |_name| None, || None);

        assert_eq!(
            roots,
            vec![PathBuf::from("rocm-cache").join("huggingface").join("hub")]
        );
    }

    /// The "did not download" errors claim they searched a specific set of directories.
    /// Assert that claim against the roots `hf_cache_roots_from` actually returns, so the
    /// message cannot drift from the lookup it describes — in particular, that the
    /// Windows `USERPROFILE` fallback this fix adds is named in the text a user sees.
    #[test]
    fn hf_cache_root_description_names_every_searched_root() {
        let paths = AppPaths {
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("rocm-cache"),
        };
        let roots = hf_cache_roots_from(
            &paths,
            |_name| None,
            || Some(PathBuf::from(r"C:\Users\dev")),
        );
        let described = render_hf_cache_roots(&roots);

        for root in &roots {
            assert!(
                described.contains(&root.display().to_string()),
                "error text {described:?} omits searched root {}",
                root.display()
            );
        }
        assert!(
            described.contains(&PathBuf::from(r"C:\Users\dev").display().to_string()),
            "error text {described:?} must name the platform-home fallback root"
        );
    }

    #[test]
    fn hf_cache_root_description_reports_when_no_roots_resolve() {
        assert_eq!(
            render_hf_cache_roots(&[]),
            "no Hugging Face cache directories could be determined"
        );
    }

    /// A stand-in llama-server that stays up until it is signalled.
    #[cfg(target_os = "linux")]
    fn fake_llama_server(dir: &Path) -> PathBuf {
        let server = dir.join("bin/llamacpp/vulkan/llama-server");
        fs::create_dir_all(server.parent().unwrap()).unwrap();
        // The script records its own PID before `exec`: afterwards the process
        // is `sleep 30` and its command line no longer names the script, so the
        // PID is the only reliable way to find it again.
        rocm_core::fake_executable::write_fake_executable(
            &server,
            "#!/bin/sh\nprintf '%s' \"$$\" > \"$(dirname \"$0\")/server.pid\"\nexec sleep 30\n",
        )
        .unwrap();
        server
    }

    /// The PID the fake server recorded, if it got as far as running its script.
    /// Waits briefly for it, so a server that was NOT stopped is seen.
    #[cfg(target_os = "linux")]
    fn recorded_server_pid(server: &Path) -> Option<u32> {
        let pid_file = server.parent().unwrap().join("server.pid");
        for _ in 0..40 {
            if let Some(pid) = fs::read_to_string(&pid_file)
                .ok()
                .and_then(|text| text.trim().parse().ok())
            {
                return Some(pid);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        None
    }

    /// Kills and reaps a spawned child when dropped, so a failing assertion
    /// cannot leave a fake server running.
    #[cfg(target_os = "linux")]
    struct KillOnDrop(Child);

    #[cfg(target_os = "linux")]
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[cfg(target_os = "linux")]
    fn process_exists(pid: u32) -> bool {
        Path::new(&format!("/proc/{pid}")).exists()
    }

    #[cfg(target_os = "linux")]
    #[derive(Clone, Copy, Debug)]
    enum DirectFail {
        RecordRunning,
        NotReady,
        RecordReady,
        Wait,
    }

    #[cfg(target_os = "linux")]
    struct FailingSteps(DirectFail);

    #[cfg(target_os = "linux")]
    impl DirectServerSteps for FailingSteps {
        fn record_running(&mut self, _server_pid: u32) -> Result<()> {
            if matches!(self.0, DirectFail::RecordRunning) {
                bail!("injected record_running failure");
            }
            Ok(())
        }
        fn wait_ready(&mut self, _server: &mut dyn FnMut() -> ServerProcess) -> Result<()> {
            if matches!(self.0, DirectFail::NotReady) {
                bail!("injected readiness failure");
            }
            Ok(())
        }
        fn record_ready(&mut self, _server_pid: u32) -> Result<()> {
            if matches!(self.0, DirectFail::RecordReady) {
                bail!("injected record_ready failure");
            }
            Ok(())
        }
        fn announce_serving(&mut self) {
            // Only a failure after the server became ready (the final wait) may
            // follow an announcement; every earlier failure must not announce.
            assert!(
                matches!(self.0, DirectFail::Wait),
                "{:?}: announced serving although a step before ready failed",
                self.0
            );
        }
        fn wait_exit(&mut self, _child: &mut Child) -> std::io::Result<ExitStatus> {
            Err(std::io::Error::other("injected wait failure"))
        }
    }

    /// A policy in milliseconds so the wait's decisions run in a test's time.
    fn test_ready_policy(deadline_ms: u64, silent_ms: u64) -> DirectReadyPolicy {
        DirectReadyPolicy {
            deadline: Duration::from_millis(deadline_ms),
            silent_limit: Duration::from_millis(silent_ms),
            poll_interval: Duration::from_millis(20),
        }
    }

    /// Wait on a port nothing listens on, so the model is never listed and only the
    /// wait's own decisions end it.
    fn wait_on_unlistened_port(
        policy: DirectReadyPolicy,
        log_path: Option<&Path>,
        server: &mut dyn FnMut() -> ServerProcess,
    ) -> String {
        let port = crate::state::free_local_port().unwrap();
        wait_for_openai_models_ready(
            "127.0.0.1",
            port,
            "owner/repo:Q4_0",
            policy,
            log_path,
            server,
        )
        .unwrap_err()
        .to_string()
    }

    /// The production wait uses the constants the rest of the CLI waits by, and
    /// the silence limit sits inside the ceiling.
    #[test]
    fn the_production_ready_policy_uses_the_shared_startup_constants() {
        assert_eq!(
            DIRECT_SERVER_READY_POLICY.deadline,
            rocm_core::SERVE_STARTUP_DEADLINE
        );
        assert_eq!(
            DIRECT_SERVER_READY_POLICY.silent_limit,
            rocm_core::SERVE_SILENT_LOAD_LIMIT
        );
        assert!(DIRECT_SERVER_READY_POLICY.silent_limit < DIRECT_SERVER_READY_POLICY.deadline);
    }

    /// A server that exits is reported at once, with its status and its log, instead
    /// of being waited on until a deadline.
    #[test]
    fn a_direct_server_that_exits_before_ready_fails_at_once_with_its_status_and_log() {
        let dir = scratch_dir("direct-exited-early");
        let log_path = dir.join("serve.log");
        fs::write(
            &log_path,
            "load_tensors: loading model\nerror: out of memory\n",
        )
        .unwrap();
        let started = std::time::Instant::now();
        let error = wait_on_unlistened_port(
            test_ready_policy(60_000, 60_000),
            Some(&log_path),
            &mut || ServerProcess::Exited("exit status: 137".to_owned()),
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "waited on a dead server"
        );
        assert!(error.contains("did not become ready"), "{error}");
        assert!(error.contains("exited (exit status: 137)"), "{error}");
        assert!(!error.contains("still running"), "{error}");
        assert!(error.contains("error: out of memory"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    /// A live server whose log has gone quiet is given up on after the silence limit,
    /// well before the ceiling, and the message says it was still running.
    #[test]
    fn a_direct_server_with_a_silent_log_is_given_up_on_at_the_silence_limit() {
        let dir = scratch_dir("direct-silent");
        let log_path = dir.join("serve.log");
        fs::write(&log_path, "load_tensors: offloading 32 layers to GPU\n").unwrap();
        let started = std::time::Instant::now();
        let error =
            wait_on_unlistened_port(test_ready_policy(60_000, 300), Some(&log_path), &mut || {
                ServerProcess::Running
            });
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "ran to the ceiling"
        );
        assert!(error.contains("its log had no new output"), "{error}");
        assert!(
            error.contains("still running and is being stopped"),
            "{error}"
        );
        assert!(error.contains("last readiness check:"), "{error}");
        assert!(error.contains("offloading 32 layers"), "{error}");
        fs::remove_dir_all(dir).unwrap();
    }

    /// A server that keeps writing is a slow load, not a stuck one: it is not given up
    /// on at the silence limit, only at the ceiling.
    #[test]
    fn a_direct_server_that_keeps_writing_outlasts_the_silence_limit_until_the_ceiling() {
        use std::io::Write as _;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let dir = scratch_dir("direct-progress");
        let log_path = dir.join("serve.log");
        fs::write(&log_path, "start\n").unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let writer = {
            let (stop, log_path) = (Arc::clone(&stop), log_path.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let mut log = fs::OpenOptions::new().append(true).open(&log_path).unwrap();
                    writeln!(log, ".").unwrap();
                    std::thread::sleep(Duration::from_millis(50));
                }
            })
        };
        let started = std::time::Instant::now();
        let error =
            wait_on_unlistened_port(test_ready_policy(2_000, 400), Some(&log_path), &mut || {
                ServerProcess::Running
            });
        let waited = started.elapsed();
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
        assert!(
            error.contains("did not list the model within 2 seconds"),
            "{error}"
        );
        assert!(
            waited >= Duration::from_millis(1_900),
            "gave up after {waited:?}, before the ceiling, on a server that kept writing"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// With no log to watch there is no silence to measure, so a live server is
    /// judged on the ceiling alone and the message does not claim a quiet log.
    #[test]
    fn a_direct_server_with_no_log_is_given_up_on_only_at_the_ceiling() {
        let started = std::time::Instant::now();
        let error = wait_on_unlistened_port(test_ready_policy(600, 100), None, &mut || {
            ServerProcess::Running
        });
        assert!(
            started.elapsed() >= Duration::from_millis(550),
            "gave up on silence with no log to watch"
        );
        assert!(!error.contains("no new output"), "{error}");
        assert!(error.contains("did not list the model within"), "{error}");
        assert!(
            error.contains("no Lemonade startup log path was configured"),
            "{error}"
        );
    }

    /// A log is untrusted text: whole escape sequences (not just their control
    /// byte), earlier `\r` progress frames and very long lines do not reach the
    /// failure message. The cleaned text is asserted exactly: the old per-character
    /// filter left `[2J` and `]0;title` behind and kept every progress frame.
    #[test]
    fn a_readiness_failure_quotes_the_log_without_control_sequences() {
        let dir = scratch_dir("direct-quote");
        let log_path = dir.join("serve.log");
        let long = "x".repeat(QUOTED_CHILD_OUTPUT_LINE_CHARS * 3);
        fs::write(
            &log_path,
            format!(
                "\x1b[2Jevil\x1b]0;title\x07\nDownloading: 10%\rDownloading: 55%\r\x1b[32mDownloading: 100%\x1b[0m\n{long}\n"
            ),
        )
        .unwrap();
        let quoted = quoted_log_tail(Some(&log_path));
        let lines: Vec<&str> = quoted.lines().collect();
        // The first line is the summary's own header, naming the log's path.
        assert!(lines[0].contains("serve.log"), "{quoted:?}");
        assert_eq!(
            lines[1..],
            [
                "evil",
                "Downloading: 100%",
                &long[..QUOTED_CHILD_OUTPUT_LINE_CHARS]
            ],
            "{quoted:?}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// A child that is already reaped is not signalled (its pid may be reused); a
    /// running one is.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_reaped_child_is_not_signalled_again_but_a_running_one_is() {
        let mut reaped = ProcessCommand::new("sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        reaped.wait().unwrap();
        let mut signalled = Vec::new();
        stop_unless_reaped(&mut reaped, &mut |pid| signalled.push(pid));
        assert!(
            signalled.is_empty(),
            "signalled a reaped child: {signalled:?}"
        );

        let mut running = KillOnDrop(ProcessCommand::new("sleep").arg("30").spawn().unwrap());
        let pid = running.0.id();
        stop_unless_reaped(&mut running.0, &mut |p| {
            signalled.push(p);
            let _ = terminate_pid(p, true);
        });
        assert_eq!(signalled, vec![pid]);
    }

    /// The seam between the real child and the readiness wait: a llama-server that
    /// exits non-zero while loading is reported at once, with its status and its log
    /// tail, and the state says `failed`. Without the exit probe the wait would run to
    /// the (long) ceiling.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_direct_serve_whose_server_exits_while_loading_fails_at_once_with_its_log() {
        let dir = crate::test_support::scratch_dir("direct-exits");
        let server = dir.join("bin/llamacpp/vulkan/llama-server");
        fs::create_dir_all(server.parent().unwrap()).unwrap();
        rocm_core::fake_executable::write_fake_executable(
            &server,
            "#!/bin/sh\necho 'error: out of memory' >&2\nexit 3\n",
        )
        .unwrap();
        let model = dir.join("model.gguf");
        fs::write(&model, b"x").unwrap();
        let state_path = dir.join("state.json");
        fs::write(&state_path, r#"{"status":"starting"}"#).unwrap();
        let log_path = dir.join("serve.log");
        let request = ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "owner/repo:Q4_0".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: crate::state::free_local_port().unwrap(),
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: state_path.clone(),
            log_path: Some(log_path.clone()),
            engine_recipe: None,
        };
        let runtime = LemonadeRuntime {
            manifest: test_manifest(dir.join("runtime")),
        };
        let started = std::time::Instant::now();
        let error = serve_direct_llama_server_within(
            &request,
            &runtime,
            &LemonadeProcessEnvironment::default(),
            &server,
            &model,
            Some(&log_path),
            "test",
            &ParentRuntimeEnvironment::rooted_at(&dir),
            test_ready_policy(60_000, 60_000),
        )
        .unwrap_err()
        .to_string();
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "waited on a dead server"
        );
        // The exit code in hex as well as in decimal: 0xC0000005 is what
        // names a Windows crash, and the decimal form of it names nothing
        // (ROCMAI-545).
        assert!(
            error.contains("exited (exit code 3 (0x00000003))"),
            "{error}"
        );
        assert!(error.contains("error: out of memory"), "{error}");
        // And no crash fix id. This server answered `--version` and
        // `--list-devices` for the backend test run before it was ever started
        // with a model, so it is not a backend that will not run -- it ran out
        // of memory loading this one, which is what its log says and what the
        // fix-27 recipe (reinstall the backend, update the Visual C++ runtime)
        // cannot do anything about.
        assert!(
            !error.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "a backend the probe already proved runnable must not be sent to the \
             crashing-backend entry: {error}"
        );
        let state = fs::read_to_string(&state_path).unwrap();
        assert!(state.contains("failed"), "{state}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn durations_in_a_readiness_failure_read_as_minutes_or_seconds() {
        assert_eq!(describe_duration(Duration::from_mins(30)), "30 minutes");
        assert_eq!(describe_duration(Duration::from_mins(1)), "1 minute");
        assert_eq!(describe_duration(Duration::from_secs(90)), "90 seconds");
        assert_eq!(describe_duration(Duration::from_secs(1)), "1 second");
    }

    /// `supervise_direct_server` hands the wait a probe of the real child: a server
    /// that exits while the wait runs is seen as exited, the serve fails and the state
    /// says `failed`. (That a reaped child is not signalled again is
    /// `a_reaped_child_is_not_signalled_again_but_a_running_one_is`.)
    #[cfg(target_os = "linux")]
    #[test]
    fn supervise_gives_the_readiness_wait_a_probe_that_sees_the_child_exit() {
        struct WaitsForExit;
        impl DirectServerSteps for WaitsForExit {
            fn record_running(&mut self, _server_pid: u32) -> Result<()> {
                Ok(())
            }
            fn wait_ready(&mut self, server: &mut dyn FnMut() -> ServerProcess) -> Result<()> {
                for _ in 0..500 {
                    if let ServerProcess::Exited(status) = server() {
                        bail!("server exited: {status}");
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                bail!("the probe never saw the child exit")
            }
            fn record_ready(&mut self, _server_pid: u32) -> Result<()> {
                Ok(())
            }
            fn announce_serving(&mut self) {
                panic!("announced serving for a server that exited");
            }
        }
        let dir = scratch_dir("direct-probe");
        let state_path = dir.join("state.json");
        fs::write(&state_path, r#"{"status":"running"}"#).unwrap();
        let mut guard = KillOnDrop(
            ProcessCommand::new("sh")
                .args(["-c", "exit 3"])
                .stdin(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let error = supervise_direct_server(&mut guard.0, &state_path, &mut WaitsForExit)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("server exited: exit code 3 (0x00000003)"),
            "{error}"
        );
        let state = fs::read_to_string(&state_path).unwrap();
        assert!(state.contains("failed"), "{state}");
        fs::remove_dir_all(dir).unwrap();
    }

    /// The ready state is where the engine publishes the ROCm version of the backend
    /// that is serving (ROCMAI-790), under the key the service record adopts it from.
    #[test]
    fn a_direct_server_publishes_the_rocm_version_of_a_rocm_backend_when_it_is_ready() {
        for (backend, expected) in [
            ("rocm", serde_json::json!("7.13.0")),
            ("rocm-stable", serde_json::json!("7.13.0")),
            ("rocm-nightly", serde_json::json!("7.13.0")),
            ("vulkan", serde_json::Value::Null),
        ] {
            let dir = scratch_dir("direct-publishes-rocm-version");
            let request = ServeHttpRequest {
                service_id: "test".to_owned(),
                model_ref: "owner/repo:Q4_0".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 1,
                device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
                gpu_indices: vec![0],
                runtime_id: None,
                env_id: None,
                state_path: dir.join("state.json"),
                log_path: None,
                engine_recipe: None,
            };
            let runtime = LemonadeRuntime {
                manifest: test_manifest(dir.join("runtime")),
            };
            let resources = runtime.manifest.runtime_dir.join("resources");
            fs::create_dir_all(&resources).unwrap();
            fs::write(
                resources.join("backend_versions.json"),
                r#"{"therock":{"version":"7.13.0"}}"#,
            )
            .unwrap();
            fs::write(&request.state_path, "{}").unwrap();
            let model_path = dir.join("model.gguf");
            let mut steps = RealDirectServerSteps {
                request: &request,
                runtime: &runtime,
                backend,
                model_path: &model_path,
                log_path: None,
                ready_policy: test_ready_policy(5_000, 5_000),
            };

            steps.record_ready(4_000_000).unwrap();

            let state = crate::state::read_service_state(&request.state_path).unwrap();
            assert_eq!(
                state.get(rocm_core::BACKEND_ROCM_VERSION_STATE_KEY),
                Some(&expected),
                "{backend}: {state}"
            );
            fs::remove_dir_all(dir).ok();
        }
    }

    /// `wait_ready` gates `ready` on a chat completion as well as on
    /// `/v1/models`: a server that lists the model but cannot answer a chat
    /// request is not serving it.
    #[test]
    fn a_direct_server_that_lists_the_model_but_fails_its_chat_smoke_test_is_not_ready() {
        use crate::test_http::{Reply, spawn_fixture};
        let (port, server) = spawn_fixture(Duration::from_secs(10), |recorded| {
            if recorded.path.starts_with("/v1/models") {
                Reply {
                    status: 200,
                    body: r#"{"data":[{"id":"owner/repo:Q4_0"}]}"#.to_owned(),
                    last: false,
                }
            } else {
                Reply {
                    status: 500,
                    body: "{}".to_owned(),
                    last: true,
                }
            }
        });
        let dir = scratch_dir("direct-smoke-fails");
        let request = ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "owner/repo:Q4_0".to_owned(),
            host: "127.0.0.1".to_owned(),
            port,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: dir.join("state.json"),
            log_path: None,
            engine_recipe: None,
        };
        let runtime = LemonadeRuntime {
            manifest: test_manifest(dir.join("runtime")),
        };
        let model_path = dir.join("model.gguf");
        let mut steps = RealDirectServerSteps {
            request: &request,
            runtime: &runtime,
            backend: "vulkan",
            model_path: &model_path,
            log_path: None,
            ready_policy: test_ready_policy(5_000, 5_000),
        };
        let error = steps
            .wait_ready(&mut || ServerProcess::Running)
            .unwrap_err()
            .to_string();
        assert!(error.contains("chat-completion smoke test"), "{error}");
        let paths: Vec<String> = server
            .join()
            .unwrap()
            .into_iter()
            .map(|recorded| recorded.path)
            .collect();
        assert!(
            paths
                .iter()
                .any(|path| path.starts_with("/v1/chat/completions")),
            "{paths:?}"
        );
        fs::remove_dir_all(dir).ok();
    }

    /// Every step succeeded, so how the server ends decides the record: a clean
    /// exit is `stopped` and the serve returns `Ok`, a non-zero one is `failed` and
    /// the serve returns the exit status.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_ready_direct_server_that_exits_is_recorded_by_how_it_exited() {
        struct ReadySteps;
        impl DirectServerSteps for ReadySteps {
            fn record_running(&mut self, _server_pid: u32) -> Result<()> {
                Ok(())
            }
            fn wait_ready(&mut self, _server: &mut dyn FnMut() -> ServerProcess) -> Result<()> {
                Ok(())
            }
            fn record_ready(&mut self, _server_pid: u32) -> Result<()> {
                Ok(())
            }
            fn announce_serving(&mut self) {}
        }
        for (code, status) in [(0, "stopped"), (1, "failed")] {
            let dir = scratch_dir("direct-exit");
            let server = dir.join("llama-server");
            rocm_core::fake_executable::write_fake_executable(
                &server,
                format!("#!/bin/sh\nexit {code}\n"),
            )
            .unwrap();
            let state_path = dir.join("state.json");
            fs::write(&state_path, r#"{"status":"ready"}"#).unwrap();
            let mut child = ProcessCommand::new(&server).spawn().unwrap();
            let outcome = supervise_direct_server(&mut child, &state_path, &mut ReadySteps);
            if code == 0 {
                outcome.unwrap();
            } else {
                let error = outcome.unwrap_err().to_string();
                assert!(
                    error.contains("exited with exit code 1 (0x00000001)"),
                    "{error}"
                );
            }
            let state: Value =
                serde_json::from_str(&fs::read_to_string(&state_path).unwrap()).unwrap();
            assert_eq!(state["status"], status, "exit {code}: {state}");
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_server_step_failure_stops_the_child_and_marks_state_failed() {
        for fail in [
            DirectFail::RecordRunning,
            DirectFail::NotReady,
            DirectFail::RecordReady,
            DirectFail::Wait,
        ] {
            let dir = crate::test_support::scratch_dir("direct-supervise");
            let server = fake_llama_server(&dir);
            let state_path = dir.join("state.json");
            fs::write(&state_path, r#"{"status":"running"}"#).unwrap();
            let mut guard = KillOnDrop(ProcessCommand::new(&server).spawn().unwrap());
            let pid = guard.0.id();
            assert!(process_exists(pid), "{fail:?}: fake server did not start");
            let error = supervise_direct_server(&mut guard.0, &state_path, &mut FailingSteps(fail))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("injected") || error.contains("waiting"),
                "{error}"
            );
            assert!(
                !process_exists(pid),
                "{fail:?}: server {pid} is still running after the failure"
            );
            let state = fs::read_to_string(&state_path).unwrap();
            assert!(
                state.contains(r#""status": "failed""#) || state.contains(r#""status":"failed""#),
                "{fail:?}: {state}"
            );
            fs::remove_dir_all(dir).unwrap();
        }
    }

    /// A direct serve whose server never becomes ready must not leave a log line
    /// claiming Lemonade is serving: the log is where a managed serve is read, and
    /// the state next to it says `failed`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_direct_serve_that_never_becomes_ready_does_not_log_that_it_is_serving() {
        let dir = crate::test_support::scratch_dir("direct-not-ready");
        let server = fake_llama_server(&dir);
        let model = dir.join("model.gguf");
        fs::write(&model, b"x").unwrap();
        let state_path = dir.join("state.json");
        fs::write(&state_path, r#"{"status":"starting"}"#).unwrap();
        let log_path = dir.join("serve.log");
        let request = ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "owner/repo:Q4_0".to_owned(),
            host: "127.0.0.1".to_owned(),
            // Nothing listens here, so the readiness probe can only time out.
            port: 11438,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: state_path.clone(),
            log_path: Some(log_path.clone()),
            engine_recipe: None,
        };
        let runtime = LemonadeRuntime {
            manifest: test_manifest(dir.join("runtime")),
        };
        let error = serve_direct_llama_server_within(
            &request,
            &runtime,
            &LemonadeProcessEnvironment::default(),
            &server,
            &model,
            Some(&log_path),
            "test",
            &ParentRuntimeEnvironment::rooted_at(&dir),
            test_ready_policy(1_000, 1_000),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("did not become ready"), "{error}");
        // The server was alive and loading, not dead: the failure says so, and quotes
        // the log the user would otherwise have to go and find.
        assert!(error.contains("still running"), "{error}");
        assert!(
            error.contains("Launching Lemonade packaged vulkan"),
            "the log tail is quoted: {error}"
        );
        let still_running = recorded_server_pid(&server)
            .is_some_and(|pid| Path::new(&format!("/proc/{pid}")).exists());
        if still_running && let Some(pid) = recorded_server_pid(&server) {
            let _ = terminate_pid(pid, true);
        }
        assert!(!still_running, "the server outlived the failed serve");
        let state = fs::read_to_string(&state_path).unwrap();
        assert!(state.contains("failed"), "{state}");
        let log = fs::read_to_string(&log_path).unwrap();
        assert!(log.contains("Launching Lemonade packaged vulkan"), "{log}");
        assert!(!log.contains("is serving on"), "{log}");
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_server_stops_when_state_cannot_be_written_after_spawn() {
        let dir = crate::test_support::scratch_dir("direct-unwritable");
        let server = fake_llama_server(&dir);
        let model = dir.join("model.gguf");
        fs::write(&model, b"x").unwrap();
        // A directory at the state path makes the first post-spawn write fail.
        let state_path = dir.join("state.json");
        fs::create_dir_all(&state_path).unwrap();
        let request = ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "owner/repo:Q4_0".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11437,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path,
            log_path: None,
            engine_recipe: None,
        };
        let runtime = LemonadeRuntime {
            manifest: test_manifest(dir.join("runtime")),
        };
        let result = serve_direct_llama_server(
            &request,
            &runtime,
            &LemonadeProcessEnvironment::default(),
            &server,
            &model,
            None,
            "test",
            &ParentRuntimeEnvironment::rooted_at(&dir),
        );
        // A server that was not stopped runs its script and records its PID; one
        // that was stopped first either never got that far or is gone by now.
        let still_running = recorded_server_pid(&server)
            .is_some_and(|pid| Path::new(&format!("/proc/{pid}")).exists());
        // Clean up before asserting so a failure cannot leave the server behind.
        if still_running && let Some(pid) = recorded_server_pid(&server) {
            let _ = terminate_pid(pid, true);
        }
        assert!(result.is_err());
        assert!(!still_running, "the direct server was left running");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn serving_direct_command_preserves_alias_model_path_and_gpu_backend() {
        let request = ServeHttpRequest {
            service_id: "test".to_owned(),
            model_ref: "qwen-smoke".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: rocm_engine_protocol::DevicePolicy::GpuRequired,
            gpu_indices: vec![0],
            runtime_id: None,
            env_id: None,
            state_path: PathBuf::from("test-state"),
            log_path: None,
            engine_recipe: Some(EngineRecipeHint {
                required_flags: vec!["--ctx-size".to_owned(), "8192".to_owned()],
                ..EngineRecipeHint::default()
            }),
        };
        let server = Path::new("runtime/bin/llamacpp/vulkan/llama-build/llama-server");
        let model = Path::new("cache/model-Q4_0.gguf");
        // The recipe names the window, so the host sizing passes `None` here;
        // see `context_size::direct_context_size_from`.
        let command = direct_llama_server_command(&request, server, model, None);
        assert_eq!(command.get_program(), server.as_os_str());
        let args = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            args,
            [
                "-m",
                "cache/model-Q4_0.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "11435",
                "--n-gpu-layers",
                "999",
                "--alias",
                "qwen-smoke",
                "--ctx-size",
                "8192"
            ]
        );
        assert_eq!(llama_server_backend_label(server), "vulkan");
        assert!(
            parse_models_ready(r#"{"data":[{"id":"qwen-smoke"}]}"#, &request.model_ref).unwrap()
        );
        assert!(
            !parse_models_ready(r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#, &request.model_ref)
                .unwrap()
        );
    }

    #[test]
    fn serving_regression_direct_readiness_requires_requested_alias() {
        assert!(parse_models_ready(r#"{"data":[{"id":"qwen-smoke"}]}"#, "qwen-smoke").unwrap());
        assert!(
            !parse_models_ready(r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#, "qwen-smoke").unwrap()
        );
        // The router deliberately normalizes known aliases, unlike direct serving.
        assert!(models_payload_has_ready_model(
            &json!({"data": [{
                "id": "Qwen3-0.6B-GGUF", "recipe_options": {"llamacpp_backend": "vulkan"}
            }]}),
            "qwen-smoke",
            "vulkan"
        ));
    }
}
