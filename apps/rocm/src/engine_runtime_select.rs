// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Engine/runtime selection and HTTP readiness polling: deciding which
//! runtime (or TheRock env) a `serve`/`engines install` invocation resolves
//! to (`EngineSelection`, `resolve_engine_selection`,
//! `validate_engine_selection_runtime`, `single_ready_runtime_key`,
//! `resolve_runtime_selector_to_exact_key`), small argv-building helpers used
//! when relaunching a managed engine (`engine_recipe_json_arg`,
//! `parse_engine_recipe_json_arg`,
//! `daemon_run_argv`, `managed_service_launcher_path`), the `ROCM_CLI_*`
//! environment variables every managed child inherits
//! (`app_path_env_var_values`/`app_path_env_var_refs`, over
//! [`AppPaths::env_vars`]; a command gets them from `AppPaths::apply_env`, and a `rocm`
//! child also gets the folders' sources from `rocm_child_app_path_env`), and polling a freshly launched service until it can
//! actually answer inference requests
//! (`wait_for_service_http_ready_with_progress`,
//! `service_http_readiness_paths`, `http_get_local_service`,
//! `http_post_local_service_json`, `service_http_readiness_response_ready`,
//! `lemonade_health_ready_for_model`, `model_list_ready_for_model`,
//! `service_model_gpu_ready`, `service_model_reports_gpu_backend`,
//! `service_model_names_match`).
//!
//! Mechanically relocated from `main.rs` with no behavior change (the
//! `relocation` class in `docs/architecture.md`). The cluster ended where the
//! file's single shared `#[cfg(test)] mod tests` block starts: the function
//! immediately after it in the original file, `treat_as_natural_language`, is
//! dispatch-adjacent natural-language-invocation routing that stays in
//! `main.rs` on purpose — it is not part of this module and is not touched by
//! this change. Behavior here has changed since the move: a Lemonade router
//! entry served on Vulkan now counts as ready (`service_model_gpu_ready`), not
//! only one served on ROCm.
//!
//! One item physically interleaved in this span in `main.rs` stayed there
//! instead of moving: `const fn status_for_readiness` sits between
//! `wait_for_service_http_ready_with_progress` and
//! `service_http_readiness_paths`, but it already had callers outside this
//! cluster — `service_control.rs`'s `record_restart_readiness` (which
//! `restart_internal_managed_service_with` calls) and `service_launch.rs`,
//! which reaches it unqualified via `use crate::{...};` — so it stays a shared
//! crate-root function. Within this module only the retained tests below call
//! it, via `use crate::status_for_readiness;`.
//!
//! `EngineSelection` is not named in isolation anywhere in `main.rs`'s
//! dispatch/call-site re-import contract, but it is this cluster's own type —
//! returned by `resolve_engine_selection`/`validate_engine_selection_runtime`
//! and read nowhere else — so it moves with the functions that produce it,
//! the same way `ServeEngineSelection` stayed with `select_serve_engine`
//! when both moved to `serve_engine_select.rs`.
//!
//! `resolve_engine_selection` and `validate_engine_selection_runtime` are
//! `pub(crate)`, read from `engines_cmd.rs` and `serve_cmd.rs` (neither is
//! called from `main.rs` itself outside its own now-relocated tests);
//! `EngineSelection`, and its fields, are `pub(crate)` too, since those two
//! callers read `.runtime_id`/`.env_id`/`.source` directly off the value
//! `resolve_engine_selection`/`validate_engine_selection_runtime` return.
//! `resolve_runtime_selector_to_exact_key` is also `pub(crate)`: `engines_cmd.rs`
//! calls it in production, and `runtimes_cmd.rs`'s own test module calls it
//! directly too. `single_ready_runtime_key` is called only from
//! `validate_engine_selection_runtime` in this same module and stays private;
//! it does not decide which runtime counts as "the one ready runtime" itself,
//! it asks `runtime_adopt::select_single_ready_runtime`, the rule
//! `rocm comfyui install` shares.
//! `engine_recipe_json_arg` is `pub(crate)`, read from `engine_ipc.rs`'s
//! `engine_request`; `parse_engine_recipe_json_arg` is `pub(crate)`, read
//! from `main.rs`'s `dispatch()` and `service_control.rs`'s `restart_child_argv`.
//! `rocm_child_app_path_env` is `pub(crate)`, read from `chat/mcp_bridge.rs`;
//! `app_path_env_var_values`/
//! `app_path_env_var_refs` are `pub(crate)`, read from `service_launch.rs`
//! and `service_control.rs`'s `restart_internal_managed_service_with`.
//! `daemon_run_argv` is `pub(crate)`, read from `main.rs`'s `dispatch()`;
//! `managed_service_launcher_path` is `pub(crate)`, read from
//! `service_launch.rs` and `service_control.rs`'s `restart_internal_managed_service_with`.
//! `wait_for_service_http_ready_with_progress` is `pub(crate)`, read from
//! `service_launch.rs` and from `service_control.rs`'s
//! `restart_internal_managed_service_with` — the latter for its per-tick hook
//! rather than for progress, so a stop landing inside the readiness wait is
//! seen (ROCMAI-541). Both callers also pass it a liveness check now
//! (ROCMAI-482): `service_launch.rs`'s `wait_for_record_ready` passes
//! `service_still_live`, and `restart_internal_managed_service_with` passes
//! `ManagedChildLiveness::is_running` over the restarted child it already
//! holds, so an engine that exits after the per-caller post-spawn startup
//! check — but before the HTTP poll's own `timeout` — ends the poll as soon
//! as the next tick notices, rather than being polled over HTTP for the rest
//! of the readiness budget. `service_http_lists_model` and
//! `service_http_inference_answers`, the two halves of its readiness probe, are
//! `pub(crate)`, read from `serve_progress.rs`'s `wait_for_serve_startup`. `http_post_local_service_json`
//! is `pub(crate)`, read from `service_control.rs`'s `unload_lemonade_service_model`.
//! `service_model_names_match` is `pub(crate)`, read from `chat/turn.rs`.
//! `service_http_readiness_paths`, `http_get_local_service`,
//! `service_http_readiness_response_ready`, `lemonade_health_ready_for_model`,
//! `model_list_ready_for_model`, `service_model_gpu_ready`, and
//! `service_model_reports_gpu_backend` have no callers outside this module
//! and stay private.
//!
//! The cluster's regression tests live in this module's own `mod tests`,
//! reaching the shared `test_app_paths` fixture (needed by the
//! `app_path_env_*` tests) through `crate::tests::test_app_paths` the same
//! way other mechanically relocated modules reach shared fixtures, and
//! `status_for_readiness` (needed by the readiness-wait tests) through
//! `crate::status_for_readiness`, since it stays at the crate root per above.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rocm_core::{
    AppPaths, EndpointReadiness, RocmCliConfig, connect_tcp_stream, daemon_binary_path,
    format_host_port, format_http_base_url, read_http_response_bounded, write_all_tcp_stream,
};
use rocm_engine_protocol::EngineRecipeHint;

use crate::runtime_adopt::{SetupRecovery, SingleReadyRuntime, select_single_ready_runtime};
use crate::runtimes_cmd::{recover_setup_runtime_registration, select_runtime_manifest};
use crate::therock;

#[derive(Debug, Clone)]
pub(crate) struct EngineSelection {
    pub(crate) runtime_id: Option<String>,
    pub(crate) env_id: Option<String>,
    pub(crate) source: Option<String>,
}

pub(crate) fn resolve_engine_selection(
    config: &RocmCliConfig,
    engine: &str,
    runtime_id: Option<&str>,
    env_id: Option<&str>,
) -> EngineSelection {
    if let Some(env_id) = env_id {
        return EngineSelection {
            runtime_id: None,
            env_id: Some(env_id.to_owned()),
            source: Some("cli_env_id".to_owned()),
        };
    }
    if let Some(runtime_id) = runtime_id {
        return EngineSelection {
            runtime_id: Some(runtime_id.to_owned()),
            env_id: None,
            source: Some("cli_runtime_id".to_owned()),
        };
    }

    if let Some(runtime_key) = config.active_runtime_key.as_ref() {
        return EngineSelection {
            runtime_id: Some(runtime_key.clone()),
            env_id: None,
            source: Some("config_active_runtime_key".to_owned()),
        };
    }

    if let Some(entry) = config.engine_config(engine) {
        if let Some(env_id) = entry.preferred_env_id.as_ref() {
            return EngineSelection {
                runtime_id: None,
                env_id: Some(env_id.clone()),
                source: Some("config_preferred_env_id".to_owned()),
            };
        }
        if let Some(runtime_id) = entry.preferred_runtime_id.as_ref() {
            return EngineSelection {
                runtime_id: Some(runtime_id.clone()),
                env_id: None,
                source: Some("config_preferred_runtime_id".to_owned()),
            };
        }
        if let Some(env_id) = entry.last_installed_env_id.as_ref() {
            return EngineSelection {
                runtime_id: None,
                env_id: Some(env_id.clone()),
                source: Some("config_last_installed_env_id".to_owned()),
            };
        }
        if let Some(runtime_id) = entry.last_installed_runtime_id.as_ref() {
            return EngineSelection {
                runtime_id: Some(runtime_id.clone()),
                env_id: None,
                source: Some("config_last_installed_runtime_id".to_owned()),
            };
        }
    }

    if let Some(runtime_id) = config.default_runtime_id.as_ref() {
        return EngineSelection {
            runtime_id: Some(runtime_id.clone()),
            env_id: None,
            source: Some("config_default_runtime_id".to_owned()),
        };
    }

    EngineSelection {
        runtime_id: None,
        env_id: None,
        source: None,
    }
}

pub(crate) fn validate_engine_selection_runtime(
    paths: &AppPaths,
    mut selection: EngineSelection,
) -> Result<EngineSelection> {
    if let Some(runtime_id) = selection.runtime_id.as_deref() {
        let source = selection.source.as_deref().unwrap_or("runtime selection");
        selection.runtime_id = Some(resolve_runtime_selector_to_exact_key(
            paths, runtime_id, source,
        )?);
    } else if selection.env_id.is_none()
        && let Some(runtime_key) = single_ready_runtime_key(paths)?
    {
        selection.runtime_id = Some(runtime_key);
        selection.source = Some("single_ready_runtime".to_owned());
    }
    Ok(selection)
}

fn single_ready_runtime_key(paths: &AppPaths) -> Result<Option<String>> {
    let config = RocmCliConfig::load(paths).unwrap_or_default();
    // Zero or several ready runtimes leave the selection open: the caller that
    // needs a runtime says so in its own words.
    Ok(
        match select_single_ready_runtime(paths, &config, SetupRecovery::Persist)? {
            SingleReadyRuntime::One(manifest) => Some(manifest.runtime_key),
            SingleReadyRuntime::Zero { .. } | SingleReadyRuntime::Many { .. } => None,
        },
    )
}

pub(crate) fn resolve_runtime_selector_to_exact_key(
    paths: &AppPaths,
    selector: &str,
    source: &str,
) -> Result<String> {
    let manifests = therock::load_runtime_manifests(paths)?;
    match select_runtime_manifest(&manifests, selector) {
        Ok(manifest) => Ok(manifest.runtime_key.clone()),
        Err(error) => {
            let config = RocmCliConfig::load(paths).unwrap_or_default();
            if recover_setup_runtime_registration(paths, &config)?.is_some() {
                let manifests = therock::load_runtime_manifests(paths)?;
                if let Ok(manifest) = select_runtime_manifest(&manifests, selector) {
                    return Ok(manifest.runtime_key.clone());
                }
            }
            bail!(
                "runtime selector `{selector}` from {source} is not an exact usable runtime: {error}; run `rocm runtimes list` and `rocm runtimes activate <runtime_key>`, or pass --runtime-id <runtime_key>"
            )
        }
    }
}

pub(crate) fn engine_recipe_json_arg(
    engine_recipe: Option<&EngineRecipeHint>,
) -> Result<Vec<String>> {
    match engine_recipe {
        Some(engine_recipe) => Ok(vec![
            "--engine-recipe-json".to_owned(),
            serde_json::to_string(engine_recipe).context("failed to encode engine recipe hint")?,
        ]),
        None => Ok(Vec::new()),
    }
}

pub(crate) fn parse_engine_recipe_json_arg(
    value: Option<String>,
) -> Result<Option<EngineRecipeHint>> {
    value
        .map(|value| {
            serde_json::from_str(&value).context("failed to parse --engine-recipe-json payload")
        })
        .transpose()
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn app_path_env_var_values(
    paths: &AppPaths,
    env_root: Option<&Path>,
) -> Vec<(&'static str, PathBuf)> {
    let mut vars = paths
        .env_vars()
        .into_iter()
        .map(|(key, value)| (key, value.to_path_buf()))
        .collect::<Vec<_>>();
    if let Some(env_root) = env_root {
        vars.push(("ROCM_CLI_ENGINE_ENVS_ROOT", env_root.to_path_buf()));
    }
    vars
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn app_path_env_var_refs<'a>(
    vars: &'a [(&'static str, PathBuf)],
) -> Vec<(&'static str, &'a Path)> {
    vars.iter()
        .map(|(key, value)| (*key, value.as_path()))
        .collect()
}

/// Argv passed to the embedded `rocmd` library to run the real foreground
/// automation loop (the same path as `rocmd run --automations-enabled`).
pub(crate) fn daemon_run_argv() -> Vec<OsString> {
    vec![
        OsString::from("rocmd"),
        OsString::from("run"),
        OsString::from("--automations-enabled"),
    ]
}

pub(crate) fn managed_service_launcher_path() -> Result<PathBuf> {
    let current_exe = daemon_binary_path()?;
    if rocm_core::runtime_is_windows() {
        return Ok(rocm_core::normalize_runtime_path_for_storage(&current_exe));
    }
    Ok(current_exe)
}

/// [`AppPaths::env_vars`] for a `rocm` child run on the user's behalf (the
/// dashboard's and assistant's approved commands). The variables pin the
/// child's folders, which would make it report every one as "set by
/// ROCM_CLI_*_DIR"; this also tells it where each pinned folder really came
/// from, so a refusal names a setting the user can change. Not used for an
/// interactive shell or an engine, which have no use for it.
pub(crate) fn rocm_child_app_path_env(paths: &AppPaths) -> Vec<(&'static str, OsString)> {
    let mut vars = paths
        .env_vars()
        .into_iter()
        .map(|(key, value)| (key, value.as_os_str().to_owned()))
        .collect::<Vec<_>>();
    if let Ok(sources) =
        serde_json::to_string(&rocm_core::ForwardedAppPathSources::for_paths(paths))
    {
        vars.push((rocm_core::APP_PATH_SOURCES_ENV, OsString::from(sources)));
    }
    vars
}

/// Wait until the service can actually serve, reporting how far it got.
///
/// A health or model-listing endpoint answering is not enough to call a service
/// ready: engines advertise a model within seconds of accepting its name, while
/// the weights can take minutes to become usable, so a caller that sends its
/// first request on that signal gets a hang. Only [`EndpointReadiness::Serving`]
/// — an inference request that came back — means ready; a service that lists the
/// model without answering one is [`EndpointReadiness::Listing`], and the best
/// result seen before `timeout` is what gets returned.
///
/// Polls until `timeout` elapses or `still_alive` reports the engine gone,
/// invoking `on_tick(elapsed)` once per iteration that keeps polling — the
/// iteration that ends the wait early because `still_alive` turned false
/// returns before calling `on_tick` for it, so a caller does not get a tick
/// for an iteration it never animates past. Engine-neutral:
/// `service_http_readiness_paths` maps each engine to the right listing path.
/// `endpoint_api_key` is sent as a bearer token so both the listing check and
/// the inference probe still succeed against a public endpoint that requires
/// authentication.
///
/// `still_alive` is sampled once per poll, after the HTTP probe and before the
/// 250ms sleep (ROCMAI-482). Without it, an engine that exited after its
/// caller's own post-spawn startup check — 200ms on Unix, the Windows
/// startup-window watch `ROCMAI-675` added — was still polled over HTTP for
/// whatever was left of `timeout`, up to the full 45s readiness budget on both
/// the initial launch and a restart: `on_tick` fires, the socket just refuses
/// the connection, and nothing says *why*. Ending the poll here as soon as
/// `still_alive` turns false hands that back to the caller a timeout sooner;
/// it decides nothing about why the engine died, and deliberately returns
/// `best` rather than a dedicated "dead" variant, because every caller already
/// re-checks liveness itself once this returns (`service_still_live` on the
/// launch path, `ManagedChildLiveness::is_running` on the restart path) to
/// settle the crash-vs-stop verdict, the same way it does when this returns at
/// `timeout` instead.
///
/// Skipping `on_tick` on that same exiting iteration also skips one sample of
/// the restart path's `StopWatch` (`service_control.rs`'s
/// `restart_internal_managed_service_with`) and of the launch path's own
/// per-tick stop watch. The sample that is skipped was only ever a narrowing
/// of an already-narrow window, never a closure of it (see `StopWatch`'s own
/// doc comment): the restart path's `record_restart_readiness` makes a final,
/// independent check after this returns, through
/// `managed_service_stop_was_requested`, and the launch (`--wait`) path's
/// `died_during_wait` reaches the same evidence through
/// `settle_exited_service`'s `record_shows_stop_was_requested` before
/// `finalize_managed_launch_readiness` is ever reached — that function backs
/// the *non*-`--wait` background launch instead, which polls through
/// `serve_progress::wait_for_serve_startup`, not this function, so it has no
/// tick of this function's to lose in the first place. Either way the read is
/// `ManagedServiceRecord::settled_stop_unix_ms` straight from disk — a durable
/// field a confirmed stop *moves* its evidence into rather than dropping. So a
/// stop confirmed on exactly the skipped tick is still caught by that final
/// check, not lost.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_for_service_http_ready_with_progress(
    engine: &str,
    host: &str,
    port: u16,
    model_name: &dyn Fn() -> String,
    endpoint_api_key: Option<&str>,
    timeout: Duration,
    on_tick: &mut dyn FnMut(Duration),
    still_alive: &mut dyn FnMut() -> bool,
) -> EndpointReadiness {
    let start = std::time::Instant::now();
    let mut best = EndpointReadiness::Unreachable;
    while start.elapsed() < timeout {
        // Re-evaluated each pass: a container engine reports the name its server
        // answers to only after it starts, so a name fixed up front can be wrong.
        match probe_service_http_readiness(engine, host, port, &model_name(), endpoint_api_key) {
            EndpointReadiness::Serving => return EndpointReadiness::Serving,
            EndpointReadiness::Listing => best = EndpointReadiness::Listing,
            EndpointReadiness::Unreachable => {}
        }
        if !still_alive() {
            // ROCMAI-482: do not poll a dead engine for the rest of `timeout`.
            return best;
        }
        on_tick(start.elapsed());
        thread::sleep(Duration::from_millis(250));
    }
    best
}

/// One readiness probe: [`EndpointReadiness::Serving`] only after an inference
/// request comes back, [`EndpointReadiness::Listing`] when the model is
/// advertised but that request does not, otherwise unreachable.
///
/// Probes inference on every call. [`crate::serve_progress::wait_for_serve_startup`]
/// spaces those probes out instead, through [`service_http_lists_model`] and
/// [`service_http_inference_answers`], the same two checks, so the interactive
/// status line and this wait cannot disagree about "ready".
fn probe_service_http_readiness(
    engine: &str,
    host: &str,
    port: u16,
    canonical_model_id: &str,
    endpoint_api_key: Option<&str>,
) -> EndpointReadiness {
    if !service_http_lists_model(engine, host, port, canonical_model_id, endpoint_api_key) {
        return EndpointReadiness::Unreachable;
    }
    if service_http_inference_answers(host, port, canonical_model_id, endpoint_api_key) {
        return EndpointReadiness::Serving;
    }
    EndpointReadiness::Listing
}

/// The cheap half of a readiness probe: the endpoint answers and advertises
/// the model (a short GET per readiness path).
pub(crate) fn service_http_lists_model(
    engine: &str,
    host: &str,
    port: u16,
    canonical_model_id: &str,
    endpoint_api_key: Option<&str>,
) -> bool {
    service_http_readiness_paths(engine).iter().any(|path| {
        http_get_local_service(
            host,
            port,
            path,
            endpoint_api_key,
            Duration::from_millis(750),
        )
        .is_ok_and(|(status, body)| {
            service_http_readiness_response_ready(engine, path, status, &body, canonical_model_id)
        })
    })
}

/// The expensive half: a real one-token chat request, which can wait up to
/// [`rocm_core::INFERENCE_PROBE_TIMEOUT`] on a model that is still loading.
pub(crate) fn service_http_inference_answers(
    host: &str,
    port: u16,
    canonical_model_id: &str,
    endpoint_api_key: Option<&str>,
) -> bool {
    rocm_core::openai_chat_completion_probe(
        &format_http_base_url(host, port),
        canonical_model_id,
        endpoint_api_key,
        rocm_core::INFERENCE_PROBE_TIMEOUT,
    )
    .unwrap_or(false)
}

fn service_http_readiness_paths(engine: &str) -> &'static [&'static str] {
    match engine {
        "lemonade" => &["/v1/health", "/v1/models"],
        _ => &["/v1/models", "/v1/health", "/health", "/healthz"],
    }
}

fn http_get_local_service(
    host: &str,
    port: u16,
    path: &str,
    endpoint_api_key: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String)> {
    let deadline = std::time::Instant::now() + timeout;
    let mut stream = connect_tcp_stream(host, port, timeout)?;
    let host_header = format_host_port(host, port);
    // Authenticate the probe when the endpoint is protected; loopback endpoints
    // pass `None` and the header is omitted.
    let auth_header = match endpoint_api_key {
        Some(key) => format!("Authorization: Bearer {key}\r\n"),
        None => String::new(),
    };
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\n{auth_header}Connection: close\r\n\r\n"
    );
    write_all_tcp_stream(&mut stream, request.as_bytes())
        .context("failed to write service readiness request")?;
    let response = read_http_response_bounded(&mut stream, deadline)
        .context("failed to read service readiness response")?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .unwrap_or((response.as_str(), ""));
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, body.to_owned()))
}

pub(crate) fn http_post_local_service_json(
    host: &str,
    port: u16,
    path: &str,
    body: &serde_json::Value,
    timeout: Duration,
) -> Result<(u16, String)> {
    let deadline = std::time::Instant::now() + timeout;
    let mut stream = connect_tcp_stream(host, port, timeout)?;
    let host_header = format_host_port(host, port);
    let body = serde_json::to_string(body).context("failed to serialize service request")?;
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    write_all_tcp_stream(&mut stream, request.as_bytes())
        .context("failed to write service request")?;
    let response = read_http_response_bounded(&mut stream, deadline)
        .context("failed to read service response")?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .unwrap_or((response.as_str(), ""));
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, body.to_owned()))
}

fn service_http_readiness_response_ready(
    engine: &str,
    path: &str,
    status: u16,
    body: &str,
    canonical_model_id: &str,
) -> bool {
    if status != 200 {
        return false;
    }
    match (engine, path) {
        ("lemonade", "/v1/health") => lemonade_health_ready_for_model(body, canonical_model_id),
        ("lemonade", "/v1/models") => model_list_ready_for_model(body, canonical_model_id, true),
        (_, "/v1/models") => model_list_ready_for_model(body, canonical_model_id, false),
        _ => false,
    }
}

fn lemonade_health_ready_for_model(body: &str, canonical_model_id: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return false;
    };
    value
        .get("all_models_loaded")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|models| {
            models.iter().any(|model| {
                let name_matches = ["model_name", "id", "name"]
                    .into_iter()
                    .filter_map(|field| model.get(field).and_then(serde_json::Value::as_str))
                    .any(|loaded| service_model_names_match(loaded, canonical_model_id));
                name_matches && service_model_reports_gpu_backend(model)
            })
        })
}

fn model_list_ready_for_model(
    body: &str,
    canonical_model_id: &str,
    require_gpu_backend: bool,
) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return false;
    };
    value
        .get("data")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|models| {
            models.iter().any(|model| {
                let name_matches = ["id", "model", "name"]
                    .into_iter()
                    .filter_map(|field| model.get(field).and_then(serde_json::Value::as_str))
                    .any(|loaded| service_model_names_match(loaded, canonical_model_id));
                name_matches && (!require_gpu_backend || service_model_gpu_ready(model))
            })
        })
}

/// Whether a lemonade `/v1/models` entry is served on GPU. A stock `llama-server`
/// (direct-serve) entry has no `recipe_options` and is accepted (that path only runs
/// GPU backends); a Lemonade-router entry carries `recipe_options`, so it must report a
/// GPU backend (ROCm or Vulkan) — which keeps a registered-but-unloaded model (empty `recipe_options`)
/// from reading as ready.
fn service_model_gpu_ready(model: &serde_json::Value) -> bool {
    match model.get("recipe_options") {
        None => true,
        Some(_) => service_model_reports_gpu_backend(model),
    }
}

fn service_model_reports_gpu_backend(model: &serde_json::Value) -> bool {
    model
        .get("recipe_options")
        .and_then(|options| options.get("llamacpp_backend"))
        .or_else(|| model.get("llamacpp_backend"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|backend| {
            // The GPU backends the engine can select (ROCm, else Vulkan); never `cpu`.
            let backend = backend.trim().to_ascii_lowercase();
            backend.starts_with("rocm") || backend.starts_with("vulkan")
        })
}

/// Whether two model names refer to the same model, leniently.
///
/// Deliberately a bidirectional `contains` after suffix/case normalisation, so
/// the abbreviated names people actually type match the canonical ones the
/// engines report. The bound that buys: it admits any *overlapping* name, so a
/// live service for `qwen3-8b-instruct` satisfies a query for `qwen`. On the
/// serve reuse pre-gate that means the `ResolveModel` round-trip and any
/// self-managed engine install can run ahead of the no-usable-GPU bail for a
/// service this invocation cannot actually reuse.
///
/// Left lenient on purpose: tightening it would trade that bounded, visible
/// cost for false negatives that silently break legitimate reuse, which is the
/// worse failure. Recorded here rather than implied, since four call sites
/// share this one relation.
pub(crate) fn service_model_names_match(left: &str, right: &str) -> bool {
    let left = left.trim();
    let right = right.trim();
    if left.is_empty() || right.is_empty() {
        return false;
    }
    if left.eq_ignore_ascii_case(right) {
        return true;
    }
    let left = left
        .trim_end_matches(".gguf")
        .trim_end_matches(".safetensors")
        .to_ascii_lowercase();
    let right = right
        .trim_end_matches(".gguf")
        .trim_end_matches(".safetensors")
        .to_ascii_lowercase();
    left.contains(&right) || right.contains(&left)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::runtime_registry::validate_runtime_manifest_for_activation;
    use crate::status_for_readiness;
    use crate::test_support::write_test_pip_runtime;
    use crate::tests::{test_app_paths, test_paths};

    #[test]
    fn service_http_readiness_requires_loaded_lemonade_model() {
        let loading = json!({ "all_models_loaded": [] }).to_string();
        assert!(!service_http_readiness_response_ready(
            "lemonade",
            "/v1/health",
            200,
            &loading,
            "Qwen3-0.6B-GGUF"
        ));

        let loaded = json!({
            "all_models_loaded": [{
                "model_name": "Qwen3-0.6B-GGUF",
                "recipe_options": { "llamacpp_backend": "rocm" }
            }]
        })
        .to_string();
        assert!(service_http_readiness_response_ready(
            "lemonade",
            "/v1/health",
            200,
            &loaded,
            "Qwen3-0.6B-GGUF"
        ));

        let loaded_cpu = json!({
            "all_models_loaded": [{
                "model_name": "Qwen3-0.6B-GGUF",
                "recipe_options": { "llamacpp_backend": "cpu" }
            }]
        })
        .to_string();
        assert!(!service_http_readiness_response_ready(
            "lemonade",
            "/v1/health",
            200,
            &loaded_cpu,
            "Qwen3-0.6B-GGUF"
        ));
    }

    #[test]
    fn service_http_readiness_requires_model_list_entry() {
        let empty = json!({ "data": [] }).to_string();
        assert!(!service_http_readiness_response_ready(
            "vllm",
            "/v1/models",
            200,
            &empty,
            "tiny.gguf"
        ));

        let models = json!({ "data": [{ "id": "tiny.gguf" }] }).to_string();
        assert!(service_http_readiness_response_ready(
            "vllm",
            "/v1/models",
            200,
            &models,
            "tiny.gguf"
        ));

        let lemonade_cpu_models = json!({
            "data": [{
                "id": "Qwen3-0.6B-GGUF",
                "recipe_options": { "llamacpp_backend": "cpu" }
            }]
        })
        .to_string();
        assert!(!service_http_readiness_response_ready(
            "lemonade",
            "/v1/models",
            200,
            &lemonade_cpu_models,
            "Qwen3-0.6B-GGUF"
        ));

        let lemonade_rocm_models = json!({
            "data": [{
                "id": "Qwen3-0.6B-GGUF",
                "recipe_options": { "llamacpp_backend": "rocm" }
            }]
        })
        .to_string();
        assert!(service_http_readiness_response_ready(
            "lemonade",
            "/v1/models",
            200,
            &lemonade_rocm_models,
            "Qwen3-0.6B-GGUF"
        ));

        assert!(!service_http_readiness_response_ready(
            "vllm",
            "/health",
            200,
            "OK",
            "tiny.gguf"
        ));
        assert!(!service_http_readiness_response_ready(
            "vllm",
            "/healthz",
            200,
            "OK",
            "Qwen3-0.6B-GGUF"
        ));
    }

    #[test]
    fn lemonade_direct_serve_model_reads_ready_without_recipe_options() {
        // The HF direct-serve path runs a stock llama-server whose `/v1/models` entry
        // has no `recipe_options`. It must read as ready by name (that path is GPU-only),
        // while a registered-but-unloaded lemonade entry (empty `recipe_options`) must not.
        let direct = json!({
            "data": [{ "id": "LiquidAI/LFM2.5-230M-GGUF:Q4_0", "object": "model" }]
        })
        .to_string();
        assert!(service_http_readiness_response_ready(
            "lemonade",
            "/v1/models",
            200,
            &direct,
            "LiquidAI/LFM2.5-230M-GGUF:Q4_0"
        ));

        let registered = json!({
            "data": [{ "id": "LiquidAI/LFM2.5-230M-GGUF:Q4_0", "recipe_options": {} }]
        })
        .to_string();
        assert!(!service_http_readiness_response_ready(
            "lemonade",
            "/v1/models",
            200,
            &registered,
            "LiquidAI/LFM2.5-230M-GGUF:Q4_0"
        ));
    }

    #[test]
    fn lemonade_router_readiness_accepts_any_gpu_backend_the_engine_selects() {
        // The engine selects ROCm first and Vulkan otherwise, and records either as
        // `backend_requested`; a router-served model on a Vulkan host must read as
        // ready on both probe paths. CPU (or no backend) must never read as ready.
        for (backend, ready) in [
            ("rocm", true),
            ("rocm-stable", true),
            ("vulkan", true),
            ("Vulkan", true),
            ("cpu", false),
            ("", false),
        ] {
            let health = json!({
                "all_models_loaded": [{
                    "model_name": "Qwen3-0.6B-GGUF",
                    "recipe_options": { "llamacpp_backend": backend }
                }]
            })
            .to_string();
            let models = json!({
                "data": [{
                    "id": "Qwen3-0.6B-GGUF",
                    "recipe_options": { "llamacpp_backend": backend }
                }]
            })
            .to_string();
            for (path, body) in [("/v1/health", &health), ("/v1/models", &models)] {
                assert_eq!(
                    service_http_readiness_response_ready(
                        "lemonade",
                        path,
                        200,
                        body,
                        "Qwen3-0.6B-GGUF"
                    ),
                    ready,
                    "{path} with backend `{backend}`"
                );
            }
        }
    }

    #[test]
    fn serve_readiness_wait_withholds_ready_while_the_model_only_lists() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        // This is the wait behind `rocm serve`, and its verdict is what
        // `services list` later prints. A model listing on `/v1/models` while
        // inference still fails must come back as `Listing` — reporting it ready
        // is the false positive users and automation trip over.
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            // Serve until the wait below gives up and the test drops the socket.
            while let Ok((mut stream, _)) = listener.accept() {
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut buffer = [0_u8; 1024];
                let Ok(read) = stream.read(&mut buffer) else {
                    continue;
                };
                let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
                let (status_line, body) = if request.starts_with("POST /v1/chat/completions ") {
                    ("HTTP/1.1 503 Service Unavailable", r#"{"error":"loading"}"#)
                } else {
                    ("HTTP/1.1 200 OK", r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#)
                };
                let _ = write!(
                    stream,
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
            }
            Ok(())
        });

        let readiness = wait_for_service_http_ready_with_progress(
            "vllm",
            "127.0.0.1",
            port,
            &|| "Qwen3-0.6B-GGUF".to_owned(),
            None,
            Duration::from_millis(600),
            &mut |_elapsed| {},
            &mut || true,
        );

        assert_eq!(
            readiness,
            EndpointReadiness::Listing,
            "a listed-but-unservable model is not ready"
        );
        assert_eq!(
            status_for_readiness(readiness),
            "running",
            "a loading service must not be recorded as `starting`, which rocmd \
             restarts once stale"
        );
        drop(server);
        Ok(())
    }

    #[test]
    fn serve_readiness_wait_reports_ready_once_inference_answers() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            while let Ok((mut stream, _)) = listener.accept() {
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut buffer = [0_u8; 1024];
                let Ok(read) = stream.read(&mut buffer) else {
                    continue;
                };
                let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
                let body = if request.starts_with("POST /v1/chat/completions ") {
                    r#"{"choices":[{"message":{"content":"ok"}}]}"#
                } else {
                    r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
            }
            Ok(())
        });

        let readiness = wait_for_service_http_ready_with_progress(
            "vllm",
            "127.0.0.1",
            port,
            &|| "Qwen3-0.6B-GGUF".to_owned(),
            None,
            Duration::from_secs(5),
            &mut |_elapsed| {},
            &mut || true,
        );

        assert_eq!(readiness, EndpointReadiness::Serving);
        assert_eq!(status_for_readiness(readiness), "ready");
        drop(server);
        Ok(())
    }

    #[test]
    fn serve_readiness_ready_verdict_does_not_wait_for_the_peer_to_close() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::Instant;

        // Regression test for the other half of this PR's fix: a response is
        // read to completion by its own framing, not by waiting for the peer
        // to close. Before this fix, `read_tcp_stream_to_string` blocked
        // until EOF, so a keep-alive engine that answers correctly but never
        // closes the socket looked identical to a hung one — the readiness
        // probe ran out its timeout and reported not-ready even though the
        // answer had already arrived.
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                thread::spawn(move || {
                    stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                    let mut buffer = [0_u8; 1024];
                    let Ok(read) = stream.read(&mut buffer) else {
                        return;
                    };
                    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
                    let body = if request.starts_with("POST /v1/chat/completions ") {
                        r#"{"choices":[{"message":{"content":"ok"}}]}"#
                    } else {
                        r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#
                    };
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    // Hold the connection open well past the readiness wait's
                    // timeout below, and deliberately omit `Connection:
                    // close`. The client must not need EOF to recognize the
                    // response as complete.
                    thread::sleep(Duration::from_secs(10));
                });
            }
        });

        let started = Instant::now();
        let readiness = wait_for_service_http_ready_with_progress(
            "vllm",
            "127.0.0.1",
            port,
            &|| "Qwen3-0.6B-GGUF".to_owned(),
            None,
            Duration::from_secs(5),
            &mut |_elapsed| {},
            &mut || true,
        );

        assert_eq!(readiness, EndpointReadiness::Serving);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "a complete response must be recognized without waiting on the peer to close"
        );
        // `server`'s accept loop runs forever; dropping the JoinHandle detaches
        // it rather than joining, and the thread dies with the test process.
        drop(server);
        Ok(())
    }

    /// ROCMAI-482: the wait used to have no way to learn the engine was gone,
    /// so a dead engine was polled over HTTP for the rest of `timeout` — up to
    /// the full 45s readiness budget both `service_launch::readiness`'s
    /// `--wait` path and `service_control`'s restart path use in production.
    /// Nothing listens on the port below, so with the old behavior this test
    /// would have to sleep out the whole timeout to finish.
    #[test]
    fn serve_readiness_wait_ends_as_soon_as_the_engine_is_reported_dead() {
        let listener =
            std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind a throwaway port");
        let port = listener.local_addr().expect("local_addr").port();
        // Nothing ever accepts on it: every probe below fails to connect.
        drop(listener);

        let mut checks = 0_u32;
        let mut ticks = 0_u32;
        let started = std::time::Instant::now();
        let readiness = wait_for_service_http_ready_with_progress(
            "vllm",
            "127.0.0.1",
            port,
            &|| "Qwen3-0.6B-GGUF".to_owned(),
            None,
            Duration::from_secs(45),
            &mut |_elapsed| ticks += 1,
            &mut || {
                checks += 1;
                // A fixed count, not derived from the wait's own internals:
                // alive for the first check, reported dead from the second
                // on, so a regression that stops calling `still_alive` at all
                // is caught too.
                checks < 2
            },
        );

        assert_eq!(
            readiness,
            EndpointReadiness::Unreachable,
            "an endpoint nothing ever answers reports no readiness"
        );
        assert!(
            checks >= 2,
            "the liveness check must run at least until it reports the engine dead"
        );
        assert_eq!(
            ticks,
            checks - 1,
            "still_alive must be checked before on_tick fires, so the iteration \
             that reports the engine dead must not tick for it — a regression \
             moving the check below on_tick would leave ticks == checks"
        );
        // The `checks`/`ticks` assertions above already pin the dead-engine
        // exit deterministically, independent of how long each poll round
        // happens to take. This is only a backstop against the regression
        // this test exists to catch in the first place (polling out the
        // whole budget instead of exiting after the second liveness check):
        // a refused-connection readiness probe is known to run close to its
        // own per-path timeout on some runners rather than failing near
        // instantly, so a tight bound here measures the OS, not the fix.
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "a dead engine must end the wait well before the 45s timeout runs \
             out, not poll it out in full (took {:?})",
            started.elapsed()
        );
    }

    /// ROCMAI-482: combines the two prior regressions. The model is listed
    /// (readiness reaches `Listing`) before the engine is reported dead, so
    /// the dead-engine early exit must carry that `Listing` forward as `best`
    /// rather than collapsing to `Unreachable` — the value `best` happens to
    /// be initialized to, and the value every dead-engine test above also
    /// happens to end on, so none of them would notice the early-exit branch
    /// returning a hardcoded `Unreachable` instead of `best`.
    #[test]
    fn serve_readiness_wait_carries_listing_forward_when_a_listing_engine_dies_mid_poll()
    -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        let server = thread::spawn(move || -> Result<()> {
            while let Ok((mut stream, _)) = listener.accept() {
                stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
                let mut buffer = [0_u8; 1024];
                let Ok(read) = stream.read(&mut buffer) else {
                    continue;
                };
                let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
                let (status_line, body) = if request.starts_with("POST /v1/chat/completions ") {
                    ("HTTP/1.1 503 Service Unavailable", r#"{"error":"loading"}"#)
                } else {
                    ("HTTP/1.1 200 OK", r#"{"data":[{"id":"Qwen3-0.6B-GGUF"}]}"#)
                };
                let _ = write!(
                    stream,
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
            }
            Ok(())
        });

        let mut checks = 0_u32;
        let started = std::time::Instant::now();
        let readiness = wait_for_service_http_ready_with_progress(
            "vllm",
            "127.0.0.1",
            port,
            &|| "Qwen3-0.6B-GGUF".to_owned(),
            None,
            Duration::from_secs(45),
            &mut |_elapsed| {},
            &mut || {
                checks += 1;
                // Alive long enough for a `Listing` probe to land at least
                // once before the engine is reported dead.
                checks < 3
            },
        );

        assert_eq!(
            readiness,
            EndpointReadiness::Listing,
            "a model already listed when the engine dies must not be reported \
             as `Unreachable`"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "a dead engine must end the wait almost immediately, not poll out the \
             45s timeout (took {:?})",
            started.elapsed()
        );
        drop(server);
        Ok(())
    }

    #[test]
    fn app_path_env_var_values_include_engine_env_root_when_needed() {
        let paths = test_app_paths();
        let engine_root = PathBuf::from("D:/rocm-data/runtime/engines");
        let vars = app_path_env_var_values(&paths, Some(&engine_root));

        assert_eq!(
            vars.last().map(|(key, value)| (*key, value.as_path())),
            Some(("ROCM_CLI_ENGINE_ENVS_ROOT", engine_root.as_path()))
        );
    }

    #[test]
    fn resolve_engine_selection_uses_default_runtime_after_engine_prefs() {
        let mut config = RocmCliConfig {
            default_runtime_id: Some("therock-release:gfx120X-all".to_owned()),
            ..RocmCliConfig::default()
        };

        let selection = resolve_engine_selection(&config, "vllm", None, None);
        assert_eq!(
            selection.runtime_id.as_deref(),
            Some("therock-release:gfx120X-all")
        );
        assert_eq!(
            selection.source.as_deref(),
            Some("config_default_runtime_id")
        );

        config.active_runtime_key = Some("release-pip-gfx120x-all-7-13-0".to_owned());
        let selection = resolve_engine_selection(&config, "vllm", None, None);
        assert_eq!(
            selection.runtime_id.as_deref(),
            Some("release-pip-gfx120x-all-7-13-0")
        );
        assert_eq!(
            selection.source.as_deref(),
            Some("config_active_runtime_key")
        );

        config.engine_config_mut("vllm").preferred_runtime_id =
            Some("therock-nightly:gfx120X-all".to_owned());
        let selection = resolve_engine_selection(&config, "vllm", None, None);
        assert_eq!(
            selection.runtime_id.as_deref(),
            Some("release-pip-gfx120x-all-7-13-0")
        );
        assert_eq!(
            selection.source.as_deref(),
            Some("config_active_runtime_key")
        );

        config.active_runtime_key = None;
        let selection = resolve_engine_selection(&config, "vllm", None, None);
        assert_eq!(
            selection.runtime_id.as_deref(),
            Some("therock-nightly:gfx120X-all")
        );
        assert_eq!(
            selection.source.as_deref(),
            Some("config_preferred_runtime_id")
        );
    }

    #[test]
    fn engine_selection_uses_single_ready_runtime_without_active_marker() -> Result<()> {
        let (root, paths) = test_paths("single-ready-runtime-selection");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
            "therock-release:gfx120X-all",
            "7.14.0",
            20,
        )?;
        let selection = validate_engine_selection_runtime(
            &paths,
            resolve_engine_selection(&RocmCliConfig::default(), "vllm", None, None),
        )?;

        assert_eq!(
            selection.runtime_id.as_deref(),
            Some(manifest.runtime_key.as_str())
        );
        assert_eq!(selection.source.as_deref(), Some("single_ready_runtime"));
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn engine_selection_keeps_multiple_ready_runtimes_explicit() -> Result<()> {
        let (root, paths) = test_paths("multiple-ready-runtime-selection");
        write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            10,
        )?;
        write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
            "therock-release:gfx120X-all",
            "7.14.0",
            20,
        )?;
        let selection = validate_engine_selection_runtime(
            &paths,
            resolve_engine_selection(&RocmCliConfig::default(), "vllm", None, None),
        )?;

        assert!(selection.runtime_id.is_none());
        assert!(selection.env_id.is_none());
        assert!(selection.source.is_none());
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Zero ready runtimes, the registry empty: the engine path answers with no
    /// selection rather than an error, and writes nothing. The caller reports
    /// the missing runtime in its own words (`engines_cmd.rs` and `serve_cmd.rs`).
    #[test]
    fn engine_selection_with_no_registered_runtime_stays_unselected_and_writes_nothing()
    -> Result<()> {
        let (root, paths) = test_paths("no-registered-runtime-selection");
        let selection = validate_engine_selection_runtime(
            &paths,
            resolve_engine_selection(&RocmCliConfig::default(), "vllm", None, None),
        )?;

        assert!(selection.runtime_id.is_none());
        assert!(selection.env_id.is_none());
        assert!(selection.source.is_none());
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            Vec::<String>::new()
        );
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Zero ready runtimes, one registered but unusable: still no selection.
    /// Readiness is `validate_runtime_manifest_for_activation`, so a runtime
    /// whose interpreter is gone does not count, and it is not picked as "the
    /// only one" either.
    #[test]
    fn engine_selection_does_not_count_an_unusable_runtime_as_ready() -> Result<()> {
        let (root, paths) = test_paths("unusable-runtime-selection");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
            "therock-release:gfx120X-all",
            "7.14.0",
            20,
        )?;
        let python = manifest
            .python_executable
            .as_deref()
            .expect("the fixture records an interpreter");
        std::fs::remove_file(python)?;
        assert!(validate_runtime_manifest_for_activation(&manifest).is_err());

        let selection = validate_engine_selection_runtime(
            &paths,
            resolve_engine_selection(&RocmCliConfig::default(), "vllm", None, None),
        )?;

        assert!(selection.runtime_id.is_none());
        assert!(selection.source.is_none());
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// The setup-recovery half of the rule: a ready runtime that only
    /// `recover_setup_runtime_registration` can make visible is found by the
    /// engine path, and finding it re-files its registry entry, so the message
    /// and the state are one fact (the selection names a key that
    /// `rocm runtimes list` now shows).
    #[test]
    fn engine_selection_recovers_the_setup_runtime_the_registry_lost() -> Result<()> {
        let (root, paths) = test_paths("setup-recovery-selection");
        let manifest = crate::test_support::write_test_setup_runtime_missing_from_registry(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
        )?;
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            Vec::<String>::new(),
            "the registry must start without the runtime for this test to mean anything"
        );

        let selection = validate_engine_selection_runtime(
            &paths,
            resolve_engine_selection(&RocmCliConfig::default(), "vllm", None, None),
        )?;

        assert_eq!(
            selection.runtime_id.as_deref(),
            Some(manifest.runtime_key.as_str())
        );
        assert_eq!(selection.source.as_deref(), Some("single_ready_runtime"));
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            vec![format!("{}.json", manifest.runtime_key)]
        );
        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Recovering the setup runtime writes its registry entry, and a registry
    /// that cannot take it is reported as that on every path that recovers:
    /// an explicit `--runtime-id` and the one-ready-runtime default (which
    /// `serve` and `engines install` both reach). Neither may answer as if there
    /// were no runtime, or carry on without one: the runtime is there, and the
    /// failure is what stops the command. The error and the registry are
    /// asserted together.
    #[test]
    fn engine_selection_reports_a_registry_that_cannot_take_the_setup_runtime_back() -> Result<()> {
        for explicit in [true, false] {
            let (root, paths) = test_paths("setup-recovery-unwritable-registry");
            let manifest = crate::test_support::write_test_setup_runtime_missing_from_registry(
                &paths,
                "release-pip-gfx120x-all-7-14-0",
            )?;
            let registry = crate::test_support::make_runtime_registry_unwritable(&paths)?;
            let runtime_id = explicit.then_some(manifest.runtime_key.as_str());

            let error = validate_engine_selection_runtime(
                &paths,
                resolve_engine_selection(&RocmCliConfig::load(&paths)?, "vllm", runtime_id, None),
            )
            .expect_err("a registry that cannot be written cannot take the entry back");

            let message = format!("{error:#}");
            assert!(
                message.contains(&format!(
                    "failed to restore setup runtime `{}`",
                    manifest.runtime_key
                )),
                "explicit: {explicit}, got: {message}"
            );
            assert_eq!(
                std::fs::read_to_string(&registry)?,
                "not a directory",
                "explicit: {explicit}: a failed restore leaves the registry as it was"
            );
            let _ = std::fs::remove_dir_all(root);
        }
        Ok(())
    }
}
