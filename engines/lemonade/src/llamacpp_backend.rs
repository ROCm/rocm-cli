// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use anyhow::{Context, Result, bail};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::time::Duration;

use crate::backend_install::{NotRetried, resolve_install_api_key, run_lemonade_backend_install};
use crate::install::{LemonadeInstallManifest, platform_binary_name};
use crate::process::{
    LemonadeProcessEnvironment, apply_lemonade_process_environment_with_parent,
    hide_child_console_window, lemonade_process_environment, spawn_lemond,
    wait_for_lemonade_cli_status,
};
use crate::runtime_dir::ParentRuntimeEnvironment;
use crate::state::{free_local_port, terminate_pid};
use crate::{DEFAULT_HOST, LLAMACPP_RECIPE, ROCM_BACKEND_NAME};

/// Preferred llama.cpp backends, best first. Lemonade reports per-GPU support;
/// we pick the highest-priority backend it considers supported on this host.
/// GPU backends only — `cpu` is intentionally excluded so the router path never
/// selects CPU under the GPU-required policy (AGENTS.md §6, matching
/// `DIRECT_LLAMA_SERVER_BACKENDS`). When only CPU is usable, selection returns
/// `None` and the caller fails with actionable guidance.
const LLAMACPP_BACKEND_PRIORITY: [&str; 2] = ["rocm", "vulkan"];

pub(crate) fn install_best_llamacpp_backend(
    manifest: &mut LemonadeInstallManifest,
    force_reinstall: bool,
) -> Result<()> {
    let port = free_local_port()?;
    let log_path_buf = manifest.runtime_dir.join("install-lemond.log");
    let log_path = Some(log_path_buf.as_path());
    let process_env = lemonade_process_environment()?;
    let mut child = spawn_lemond(manifest, DEFAULT_HOST, port, log_path, &process_env)?;
    let result = (|| -> Result<String> {
        wait_for_lemonade_cli_status(
            manifest,
            DEFAULT_HOST,
            port,
            Duration::from_secs(30),
            log_path,
            &process_env,
        )?;
        ensure_best_llamacpp_backend(manifest, DEFAULT_HOST, port, &process_env, force_reinstall)
    })();
    let _ = terminate_pid(child.id(), true);
    let _ = child.wait();
    manifest.backend_name = result?;
    Ok(())
}

/// Which llama.cpp backend Lemonade would select on this host
/// (`LLAMACPP_BACKEND_PRIORITY`), without installing anything -- mirrors
/// [`install_best_llamacpp_backend`]'s spawn/query steps but stops short of the
/// install, so the ROCm backend alignment dance can check whether it is even
/// reachable before patching `backend_versions.json` or forcing a single reinstall.
pub(crate) fn best_llamacpp_backend_for_host(
    manifest: &LemonadeInstallManifest,
) -> Result<Option<String>> {
    let port = free_local_port()?;
    let log_path_buf = manifest.runtime_dir.join("install-lemond.log");
    let log_path = Some(log_path_buf.as_path());
    let process_env = lemonade_process_environment()?;
    let mut child = spawn_lemond(manifest, DEFAULT_HOST, port, log_path, &process_env)?;
    let result = (|| -> Result<Option<String>> {
        wait_for_lemonade_cli_status(
            manifest,
            DEFAULT_HOST,
            port,
            Duration::from_secs(30),
            log_path,
            &process_env,
        )?;
        let listing = run_lemonade_backends_list(
            manifest,
            DEFAULT_HOST,
            port,
            &process_env,
            &ParentRuntimeEnvironment::current(),
        )?;
        let backends = parse_llamacpp_backend_statuses(&listing);
        Ok(select_best_llamacpp_backend(&backends).map(|(name, _)| name))
    })();
    let _ = terminate_pid(child.id(), true);
    let _ = child.wait();
    result
}

/// The context [`install_llamacpp_backend_with_retry`] puts on the second
/// failure: the recovery the user is pointed at.
pub(crate) const BACKEND_INSTALL_RETRY_FAILED: &str = concat!(
    "Lemonade backend installation failed again; run `",
    reinstall_lemonade_command!(),
    "` and then retry `rocm serve`"
);

/// A failed backend install as the user reads it where the CLI goes on by itself:
/// every layer of the error except the advice to reinstall and retry, which is right
/// only where nothing follows (see [`BACKEND_INSTALL_RETRY_FAILED`]). Only the
/// outermost layer is dropped, and only when it is that advice, which is where
/// [`install_llamacpp_backend_with_retry`] puts it: a layer of the same text further
/// in would be a cause, and stays. The rest of the chain stays, because its outer
/// layers say what was being done and the inner ones why it failed.
pub(crate) fn without_retry_advice(error: &anyhow::Error) -> String {
    error
        .chain()
        .enumerate()
        .filter(|(depth, layer)| *depth != 0 || layer.to_string() != BACKEND_INSTALL_RETRY_FAILED)
        .map(|(_, layer)| layer.to_string())
        .collect::<Vec<_>>()
        .join(": ")
}

/// Ask Lemonade which llama.cpp backends it supports on this GPU, choose the best
/// one (`LLAMACPP_BACKEND_PRIORITY`), install it if necessary, and return its name.
/// Retry the backend install itself once (but not a failure the install client marked
/// [`NotRetried`], which a second request would make worse), rather than the whole
/// Lemonade runtime
/// preparation. The embeddable download already has bounded transport retries;
/// repeating that outer operation would redo deterministic failures and may
/// re-extract a healthy runtime. What the retry covers is an install that ended
/// with a failure: an `error` event before `complete`, a refusal, a `lemond` that
/// could not be reached, or one that closed the stream without saying the install
/// finished. A second call can reuse the backend cache immediately without a delay.
pub(crate) fn install_llamacpp_backend_with_retry(
    mut install: impl FnMut() -> Result<()>,
) -> Result<()> {
    match install() {
        Ok(()) => Ok(()),
        Err(first_error) => {
            // The install client says when a second request would be wrong: it
            // could run beside the first, or be answered `complete` for an install
            // that failed (`NotRetried` in `backend_install.rs` says where).
            let not_retried = first_error
                .downcast_ref::<NotRetried>()
                .map(NotRetried::context);
            if let Some(context) = not_retried {
                return Err(first_error.context(context));
            }
            eprintln!("Lemonade backend installation failed; retrying once: {first_error:#}");
            install().context(BACKEND_INSTALL_RETRY_FAILED)
        }
    }
}

/// Install the `backend` of the llama.cpp recipe through the `lemond` at `host:port`,
/// with the one retry. The one composition of the retry and the install client: the
/// serve-time install and the scripted install the e2e hook runs both go through it,
/// so the scenarios exercise the retry the product uses.
pub(crate) fn install_backend_with_retry(host: &str, port: u16, backend: &str) -> Result<()> {
    // Before the first attempt, so a key that cannot be sent is refused once and not
    // retried.
    let api_key = resolve_install_api_key()?;
    install_llamacpp_backend_with_retry(|| {
        run_lemonade_backend_install(host, port, backend, api_key.as_deref())
    })
}

pub(crate) fn ensure_best_llamacpp_backend(
    manifest: &mut LemonadeInstallManifest,
    host: &str,
    port: u16,
    process_env: &LemonadeProcessEnvironment,
    force_reinstall: bool,
) -> Result<String> {
    ensure_best_llamacpp_backend_with_parent(
        manifest,
        host,
        port,
        process_env,
        force_reinstall,
        &ParentRuntimeEnvironment::current(),
    )
}

/// [`ensure_best_llamacpp_backend`] with the parent runtime environment supplied
/// by the caller, so a serve that was given a confined parent never reads or
/// creates anything in the host's own.
pub(crate) fn ensure_best_llamacpp_backend_with_parent(
    manifest: &mut LemonadeInstallManifest,
    host: &str,
    port: u16,
    process_env: &LemonadeProcessEnvironment,
    force_reinstall: bool,
    parent: &ParentRuntimeEnvironment,
) -> Result<String> {
    let listing = run_lemonade_backends_list(manifest, host, port, process_env, parent)?;
    let backends = parse_llamacpp_backend_statuses(&listing);
    let Some((backend, already_installed)) = select_best_llamacpp_backend(&backends) else {
        bail!(
            "Lemonade reports no supported GPU llama.cpp backend for this host (status: {}). \
             The GPU-required policy does not fall back to CPU; install a ROCm or Vulkan \
             backend (e.g. `rocm engines install lemonade`) or verify the GPU driver with \
             `rocm examine`.",
            describe_llamacpp_backends(&backends)
        );
    };
    // Record the attempted backend before the fallible install step below, so a caller
    // verifying the result can scope its check to this backend even when the install
    // itself errors out.
    manifest.backend_name = backend.clone();
    if already_installed && !force_reinstall {
        eprintln!("Using installed Lemonade {LLAMACPP_RECIPE}:{backend} backend.");
    } else {
        eprintln!("Installing Lemonade {LLAMACPP_RECIPE}:{backend} backend...");
        install_backend_with_retry(host, port, &backend)?;
    }
    Ok(backend)
}

/// Parse `lemonade backends` table output into `(backend, status)` pairs for the
/// `llamacpp` recipe only. Status is one of `installed`/`installable`/`unsupported`.
///
/// Lemonade also reports two update states, read here as the state they act
/// like: `update_available` (an installed build that still runs, with a newer
/// release out) as `installed`, and `update_required` (an installed build
/// Lemonade will not run until it is reinstalled, e.g. after the pin in
/// `backend_versions.json` moved) as `installable`, so it is reinstalled rather
/// than reused or dropped. Lemonade's own `Action` for such a row is
/// `lemonade backends install <recipe>:<backend>`, the command rocm-cli runs,
/// and its `BackendManager::install_backend` has no early return for an
/// installed native backend while online (`src/cpp/server/system_info.cpp` and
/// `src/cpp/server/backend_manager.cpp` at 2026.44.1 and at 2026.47.1, where
/// the early returns it gained are for container backends and for handing the
/// install to its download manager, which runs it again). At both tags, for
/// such a `llamacpp:rocm` row it also removes and fetches TheRock again where
/// Lemonade supplies TheRock itself (`will_install_therock`). The other state
/// Lemonade defines, `action_required`, leaves the row out, whichever recipe it
/// is on. At 2026.47.1 `llamacpp` rows can carry it, for example a container
/// backend whose host setup check fails (`mark_container_setup` in
/// `src/cpp/server/system_info.cpp`), and such a row is never chosen.
///
/// A row that starts in the first column and has a state in its Status column
/// names its recipe; an indented row continues the recipe above it with another
/// backend. Any other line, such as a warning, is skipped and leaves the current
/// recipe as it was, even when its text contains a state word: the state is read
/// at the column the header names, not from anywhere in the line. The recipe is read from
/// the layout rather than matched against a list of known recipe names: each
/// Lemonade release adds recipes (`llamacpp-hrx`, `ds4`, `thenoise` in
/// 2026.44), and a row for a recipe missing from such a list used to be read as
/// one more `llamacpp` backend, along with every indented row below it.
fn parse_llamacpp_backend_statuses(output: &str) -> Vec<(String, String)> {
    fn is_state(token: &str) -> bool {
        token.starts_with("update_available")
            || matches!(
                token,
                "installed" | "installable" | "update_required" | "unsupported" | "action_required"
            )
    }
    fn usable_status(token: &str) -> Option<&'static str> {
        // Lemonade pads the status column to 16 characters with no separator
        // after it, so the one 16-character state runs straight into the
        // message (`update_availableNewer upstream release ...`).
        if token.starts_with("update_available") {
            return Some("installed");
        }
        match token {
            "installed" => Some("installed"),
            "installable" | "update_required" => Some("installable"),
            "unsupported" => Some("unsupported"),
            _ => None,
        }
    }
    // A recipe name as Lemonade spells one: lower case, digits, `-` and `_`.
    // Rules out a warning's first word (`Warning:`) in a table with no header.
    fn is_recipe_name(token: &str) -> bool {
        token
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    }
    // Each whitespace-separated token with the byte offset it starts at.
    fn tokens_at(line: &str) -> Vec<(usize, &str)> {
        let mut tokens = Vec::new();
        let mut start = None;
        for (index, ch) in line.char_indices() {
            match (ch.is_whitespace(), start) {
                (true, Some(from)) => {
                    tokens.push((from, &line[from..index]));
                    start = None;
                }
                (false, None) => start = Some(index),
                _ => {}
            }
        }
        if let Some(from) = start {
            tokens.push((from, &line[from..]));
        }
        tokens
    }
    // Where the header puts the Status column, once the header is read.
    let mut status_column: Option<usize> = None;
    let mut current_recipe = String::new();
    let mut result = Vec::new();
    for line in output.lines() {
        let tokens = tokens_at(line);
        let Some(&(_, first)) = tokens.first() else {
            continue;
        };
        if first == "Recipe" {
            status_column = line.find("Status");
            continue;
        }
        if first.starts_with("---") {
            continue;
        }
        let continues_recipe = line.starts_with(char::is_whitespace);
        let backend_index = usize::from(!continues_recipe);
        let Some(&(_, backend)) = tokens.get(backend_index) else {
            continue;
        };
        // The row's state: with a header, the first token that starts at or
        // after the Status column (a field wider than its column pushes the
        // status right, never left); without one, the first state word after
        // the backend. A line whose state slot holds no state is not a row,
        // such as a warning Lemonade printed mid-table, even one with a state
        // word in its text, and is skipped without ending the recipe above it,
        // so the indented rows that follow still count for that recipe.
        let state = match status_column {
            Some(column) => tokens
                .iter()
                .skip(backend_index + 1)
                .find(|(offset, _)| *offset >= column)
                .map(|(_, token)| *token)
                .filter(|token| is_state(token)),
            None if continues_recipe || is_recipe_name(first) => tokens
                .iter()
                .skip(backend_index + 1)
                .map(|(_, token)| *token)
                .find(|token| is_state(token)),
            None => None,
        };
        let Some(state) = state else {
            continue;
        };
        if !continues_recipe {
            first.clone_into(&mut current_recipe);
        }
        if current_recipe != LLAMACPP_RECIPE {
            continue;
        }
        if let Some(status) = usable_status(state) {
            result.push((backend.to_owned(), status.to_owned()));
        }
    }
    result
}

/// Choose the highest-priority backend Lemonade considers usable (installed or
/// installable). Returns `(backend, already_installed)`.
fn select_best_llamacpp_backend(backends: &[(String, String)]) -> Option<(String, bool)> {
    for candidate in LLAMACPP_BACKEND_PRIORITY {
        if let Some((name, status)) = backends
            .iter()
            .find(|(b, s)| b == candidate && (s == "installed" || s == "installable"))
        {
            return Some((name.clone(), status == "installed"));
        }
    }
    None
}

fn describe_llamacpp_backends(backends: &[(String, String)]) -> String {
    if backends.is_empty() {
        return "none reported".to_owned();
    }
    backends
        .iter()
        .map(|(b, s)| format!("{b}={s}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `lemonade backends` asked of the server at `host:port`, the one this engine
/// started. Without `--host` and `--port` the client asks `127.0.0.1:13305`
/// first, and any other `lemond` it hears from when nothing answers there
/// (`discover_local_server_port` and its caller in `src/cpp/cli/main.cpp`, at
/// the Lemonade version `runtime-deps.toml` pins; discovery is skipped when
/// `--host` or `--port` is given), so a `lemond` already running on the host
/// would answer with its own install state instead of the state of the
/// backends in this runtime, and the install would reinstall a backend that is
/// there, or skip one that is not.
fn run_lemonade_backends_list(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<String> {
    let mut command = ProcessCommand::new(&manifest.lemonade);
    command
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .arg("backends")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    apply_lemonade_process_environment_with_parent(&mut command, process_env, parent)?;
    hide_child_console_window(&mut command);
    let output = command
        .output()
        .with_context(|| format!("failed to run {}", manifest.lemonade.display()))?;
    if !output.status.success() {
        bail!(
            "Lemonade backends query failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The ROCm-family llama.cpp backend directory names under `bin/llamacpp/`. Lemonade's
/// installer extracts each build into its own build-numbered subdirectory rather than
/// replacing one in place, so all three names can accumulate across attempts.
pub(crate) const ROCM_LLAMACPP_BACKEND_DIRS: [&str; 3] = ["rocm-stable", "rocm-nightly", "rocm"];

/// The `bin/llamacpp/` directories that may hold the `llama-server` for a manifest's
/// selected backend, or `None` when that backend cannot be served directly. Only
/// `rocm` and `vulkan` are valid manifest backend names: installs record whatever
/// Lemonade selects from its `rocm`/`vulkan` priority list, so the `rocm-stable` and
/// `rocm-nightly` directory names are members of the `rocm` family, never backend
/// names of their own. `cpu` and unknown names fail closed (no CPU fallback).
pub(crate) fn backend_server_dirs(backend_name: &str) -> Option<&'static [&'static str]> {
    match backend_name {
        ROCM_BACKEND_NAME => Some(&ROCM_LLAMACPP_BACKEND_DIRS),
        "vulkan" => Some(&["vulkan"]),
        _ => None,
    }
}

/// Find a GPU llama-server scoped to the backend Lemonade selected
/// (`manifest.backend_name`, one of `LLAMACPP_BACKEND_PRIORITY`'s `"rocm"` /
/// `"vulkan"`), rather than scanning every known backend directory. `rocm` accepts
/// its directory family (`rocm-stable`, `rocm-nightly`, `rocm`); Vulkan never crosses
/// over to a stale ROCm install or the reverse. This is what lets alignment
/// verification reject a stale ROCm directory left by an earlier attempt when this
/// round actually picked `vulkan`. CPU and unknown names fail closed. Both flat and
/// one-level build-numbered extraction layouts are supported.
pub(crate) fn find_llama_server_binary_for_backend(
    manifest: &LemonadeInstallManifest,
    backend_name: &str,
) -> Option<PathBuf> {
    let llamacpp_dir = manifest.runtime_dir.join("bin").join("llamacpp");
    let binary = platform_binary_name("llama-server");
    backend_server_dirs(backend_name)?
        .iter()
        .find_map(|backend| find_binary_in(&llamacpp_dir.join(backend), &binary))
}

/// Look for `binary` directly in `dir`, then one level down in each subdirectory.
pub(crate) fn find_binary_in(dir: &Path, binary: &str) -> Option<PathBuf> {
    let direct = dir.join(binary);
    if direct.is_file() {
        return Some(direct);
    }
    fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .map(|subdir| subdir.join(binary))
        .find(|candidate| candidate.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::scratch_dir;
    use std::fs;

    #[test]
    fn backend_install_succeeds_without_retry() {
        let mut attempts = 0;

        install_llamacpp_backend_with_retry(|| {
            attempts += 1;
            Ok(())
        })
        .unwrap();

        assert_eq!(attempts, 1);
    }

    #[test]
    fn backend_install_recovers_on_the_second_attempt() {
        let mut attempts = 0;

        install_llamacpp_backend_with_retry(|| {
            attempts += 1;
            if attempts == 1 {
                bail!("first backend connection was interrupted");
            }
            Ok(())
        })
        .unwrap();

        assert_eq!(attempts, 2);
    }

    #[test]
    fn backend_install_stops_after_one_retry_with_reinstall_guidance() {
        let mut attempts = 0;

        let error = install_llamacpp_backend_with_retry(|| {
            attempts += 1;
            if attempts == 1 {
                bail!("first backend connection was interrupted");
            }
            bail!("second backend connection was interrupted");
        })
        .unwrap_err();
        let rendered = format!("{error:#}");

        assert_eq!(attempts, 2);
        assert!(
            rendered.contains("second backend connection was interrupted"),
            "{rendered}"
        );
        assert!(
            !rendered.contains("first backend connection was interrupted"),
            "the terminal error must be the retry's failure: {rendered}"
        );
        // Through the shared constants, so the test fails if the context stops
        // naming the one command every Lemonade remediation message names.
        assert!(
            rendered.contains(BACKEND_INSTALL_RETRY_FAILED),
            "{rendered}"
        );
        assert!(
            BACKEND_INSTALL_RETRY_FAILED
                .contains(&format!("`{}`", crate::REINSTALL_LEMONADE_COMMAND)),
            "{BACKEND_INSTALL_RETRY_FAILED}"
        );
        assert!(rendered.contains("retry `rocm serve`"), "{rendered}");
    }

    #[test]
    fn without_retry_advice_drops_only_the_outermost_advice_layer() {
        let from_the_retry =
            install_llamacpp_backend_with_retry(|| bail!("disk full")).unwrap_err();
        assert_eq!(without_retry_advice(&from_the_retry), "disk full");

        // The same text as a cause is not the advice put on by the retry, so it stays.
        let as_a_cause = anyhow::anyhow!("disk full")
            .context(BACKEND_INSTALL_RETRY_FAILED)
            .context("could not install the backend");
        assert_eq!(
            without_retry_advice(&as_a_cause),
            format!("could not install the backend: {BACKEND_INSTALL_RETRY_FAILED}: disk full")
        );
    }

    #[test]
    fn a_failure_the_install_client_marked_not_retried_is_not_retried() {
        for context in [
            crate::backend_install::NOT_RETRIED_AFTER_COMPLETE,
            crate::backend_install::NOT_RETRIED_STREAM_LOST,
        ] {
            let mut attempts = 0;

            let error = install_llamacpp_backend_with_retry(|| {
                attempts += 1;
                Err(crate::backend_install::NotRetried::new("disk full", context).into())
            })
            .unwrap_err();
            let rendered = format!("{error:#}");

            assert_eq!(attempts, 1, "{rendered}");
            assert!(rendered.contains("disk full"), "{rendered}");
            assert!(rendered.contains(context), "{rendered}");
        }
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

    /// The E2E fake runtime's `lemonade backends` table must drive this engine
    /// to attempt a `llamacpp:rocm` install: that attempt is the whole premise
    /// of `@id:serve-lemonade-preparation-recovery`, which then fails it.
    ///
    /// The table is read out of the fixture's own source rather than copied, so
    /// editing it there is checked here, on every lane that runs unit tests. A
    /// parser change that stopped accepting it would otherwise make the
    /// scenario stop reaching the failure it asserts, with no unit test
    /// noticing.
    #[test]
    fn the_e2e_fake_runtime_table_drives_a_rocm_backend_install() {
        const FIXTURE: &str = include_str!("../../../tests/e2e-cucumber/src/bin/fake-lemonade.rs");
        let table = FIXTURE
            .split_once("const BACKENDS_TABLE: &str = r\"")
            .and_then(|(_, rest)| rest.split_once("\";"))
            .map(|(table, _)| table)
            .expect("fake-lemonade.rs must declare BACKENDS_TABLE as a raw string literal without hashes");
        let backends = parse_llamacpp_backend_statuses(table);
        assert_eq!(
            backends,
            vec![
                ("rocm".to_owned(), "installable".to_owned()),
                ("vulkan".to_owned(), "unsupported".to_owned()),
            ]
        );
        // `false` = not already installed, which is what makes the engine run
        // the install the fixture then refuses. `installed` would skip it, and
        // the scenario would never see a failure.
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("rocm".to_owned(), false))
        );
    }

    #[test]
    fn parses_llamacpp_backends_from_table() {
        let output = "\
Recipe              Backend     Status          Message/Version                               Action
----------------------------------------------------------------------------------------------------
kokoro              cpu         installable     Backend is supported but not installed.       lemonade backends install kokoro:cpu
                    metal       unsupported     Requires macOS                                -
llamacpp            cpu         installable     Backend is supported but not installed.       lemonade backends install llamacpp:cpu
                    metal       unsupported     Requires macOS                                -
                    rocm        unsupported     Unsupported GPU                               -
                    system      unsupported     Requires Linux                               -
                    vulkan      installable     Backend is supported but not installed.       lemonade backends install llamacpp:vulkan
vllm                rocm        unsupported     Requires Linux                               -
";
        let backends = parse_llamacpp_backend_statuses(output);
        assert_eq!(
            backends,
            vec![
                ("cpu".to_owned(), "installable".to_owned()),
                ("metal".to_owned(), "unsupported".to_owned()),
                ("rocm".to_owned(), "unsupported".to_owned()),
                ("system".to_owned(), "unsupported".to_owned()),
                ("vulkan".to_owned(), "installable".to_owned()),
            ]
        );
    }

    /// `lemonade backends` as Lemonade 2026.44.1 prints it on a Linux host with
    /// an AMD GPU: a `Tier` and a `Format` column, and recipes (`ds4`,
    /// `llamacpp-hrx`, `thenoise`) no earlier release listed.
    const LEMONADE_2026_44_BACKENDS_TABLE: &str = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
acestep             rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install acestep:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install acestep:vulkan
ds4                 rocm        guest         native     installable     Backend is supported but not installed.        lemonade backends install ds4:rocm
flm                 npu         core          native     installable     Backend is supported but not installed.        lemonade backends install flm:npu
kokoro              cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install kokoro:cpu
llamacpp            cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:cpu
                    rocm        core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:rocm
                    vulkan      core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:vulkan
llamacpp-hrx        hrx         experimental  native     installable     Backend is supported but not installed.        lemonade backends install llamacpp-hrx:hrx
moonshine           cpu         core          python     installable     Backend is supported but not installed.        lemonade backends install moonshine:cpu
onnxruntime         cpu         experimental  native     installable     Backend is supported but not installed.        lemonade backends install onnxruntime:cpu
openmoss            vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install openmoss:vulkan
sd-cpp              cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:cpu
                    rocm        core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:rocm
                    vulkan      core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:vulkan
thenoise            rocm        core          python     installable     Backend is supported but not installed.        lemonade backends install thenoise:rocm
thinksound          rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install thinksound:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install thinksound:vulkan
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
";

    #[test]
    fn parses_only_llamacpp_rows_from_the_2026_44_table() {
        let backends = parse_llamacpp_backend_statuses(LEMONADE_2026_44_BACKENDS_TABLE);
        assert_eq!(
            backends,
            vec![
                ("cpu".to_owned(), "installable".to_owned()),
                ("rocm".to_owned(), "installable".to_owned()),
                ("vulkan".to_owned(), "installable".to_owned()),
            ]
        );
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("rocm".to_owned(), false))
        );
    }

    /// `lemonade backends` as Lemonade 2026.47.1 printed it on a Linux host with
    /// a Strix Halo GPU and its `llamacpp:rocm` backend installed. Unlike
    /// 2026.44.1's, it lists container backends, two of them (`halobox`,
    /// `nathanw`) as indented `llamacpp` rows, and ends with a line after the
    /// closing rule.
    const LEMONADE_2026_47_BACKENDS_TABLE: &str = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
acestep             rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install acestep:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install acestep:vulkan
ds4                 rocm        guest         container  installable     Backend is supported but not installed.        lemonade backends install ds4:rocm
flm                 npu         core          native     installable     Backend is supported but not installed.        lemonade backends install flm:npu
gufo                rocm        guest         container  installable     Backend is supported but not installed.        lemonade backends install gufo:rocm
halogen             rocm        guest         container  installable     Backend is supported but not installed.        lemonade backends install halogen:rocm
kokoro              cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install kokoro:cpu
llamacpp            cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:cpu
                    halobox     guest         container  installable     Backend is supported but not installed.        lemonade backends install llamacpp:halobox
                    nathanw     guest         container  installable     Backend is supported but not installed.        lemonade backends install llamacpp:nathanw
                    rocm        core          native     installed       b12109                                         -
                    vulkan      core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:vulkan
llamacpp-hrx        hrx         experimental  native     installable     Backend is supported but not installed.        lemonade backends install llamacpp-hrx:hrx
moonshine           cpu         core          python     installable     Backend is supported but not installed.        lemonade backends install moonshine:cpu
onnxruntime         cpu         experimental  native     installable     Backend is supported but not installed.        lemonade backends install onnxruntime:cpu
openmoss            vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install openmoss:vulkan
rocmfpx             rocm        guest         container  installable     Backend is supported but not installed.        lemonade backends install rocmfpx:rocm
sd-cpp              cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:cpu
                    rocm        core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:rocm
                    vulkan      core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:vulkan
thenoise            rocm        core          python     installable     Backend is supported but not installed.        lemonade backends install thenoise:rocm
thinksound          rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install thinksound:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install thinksound:vulkan
trellis             rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install trellis:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install trellis:vulkan
vllm                rocm        experimental  python     installable     Backend is supported but not installed.        lemonade backends install vllm:rocm
whispercpp          cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install whispercpp:cpu
                    rocm        core          native     installable     Backend is supported but not installed.        lemonade backends install whispercpp:rocm
                    vulkan      core          native     installable     Backend is supported but not installed.        lemonade backends install whispercpp:vulkan
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Use `lemonade backends info RECIPE:BACKEND` to see a backend's description, author and license.
";

    /// The container backends 2026.47.1 lists under `llamacpp` are read as
    /// `llamacpp` backends, and the installed ROCm build is reused as installed.
    #[test]
    fn parses_the_2026_47_table_and_picks_the_installed_rocm_backend() {
        let backends = parse_llamacpp_backend_statuses(LEMONADE_2026_47_BACKENDS_TABLE);
        assert_eq!(
            backends,
            vec![
                ("cpu".to_owned(), "installable".to_owned()),
                ("halobox".to_owned(), "installable".to_owned()),
                ("nathanw".to_owned(), "installable".to_owned()),
                ("rocm".to_owned(), "installed".to_owned()),
                ("vulkan".to_owned(), "installable".to_owned()),
            ]
        );
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("rocm".to_owned(), true))
        );
    }

    /// A container backend is never chosen, since the GPU priority names only
    /// `rocm` and `vulkan`: with only the `cpu` and container rows of the
    /// 2026.47.1 table, as it printed them, selection finds nothing rather than
    /// picking one.
    #[test]
    fn a_container_backend_listed_under_llamacpp_is_never_chosen() {
        let table = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
llamacpp            cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:cpu
                    halobox     guest         container  installable     Backend is supported but not installed.        lemonade backends install llamacpp:halobox
                    nathanw     guest         container  installable     Backend is supported but not installed.        lemonade backends install llamacpp:nathanw
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
";
        let backends = parse_llamacpp_backend_statuses(table);
        assert_eq!(
            backends,
            vec![
                ("cpu".to_owned(), "installable".to_owned()),
                ("halobox".to_owned(), "installable".to_owned()),
                ("nathanw".to_owned(), "installable".to_owned()),
            ]
        );
        assert_eq!(select_best_llamacpp_backend(&backends), None);
    }

    /// Lines that are not rows between a `llamacpp` row and its indented rows
    /// do not end the `llamacpp` rows: a warning with no state word, one whose
    /// text contains a state word (`installed`), and one whose first word looks
    /// like a recipe name. With a header the state is read at its Status column.
    #[test]
    fn a_warning_line_inside_the_table_does_not_end_the_llamacpp_rows() {
        let table = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
---------------------------------------------------------------------------------------------------------------
llamacpp            cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:cpu
Warning: could not reach GitHub to check for updates
Warning: llamacpp:rocm is installed but outdated
lemonade is installed but update_required for llamacpp:rocm
                    rocm        core          native     update_required Backend update is required before use.         lemonade backends install llamacpp:rocm
                    vulkan      core          native     installed       b11580
sd-cpp              cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:cpu
                    rocm        core          native     installable     Backend is supported but not installed.        lemonade backends install sd-cpp:rocm
";
        let expected = vec![
            ("cpu".to_owned(), "installable".to_owned()),
            ("rocm".to_owned(), "installable".to_owned()),
            ("vulkan".to_owned(), "installed".to_owned()),
        ];
        assert_eq!(parse_llamacpp_backend_statuses(table), expected);
    }

    /// Without a header there is no Status column to read, so a first-column
    /// line names a recipe only if its first word is shaped like one: a
    /// `Warning:` line with a state word in it is still skipped.
    #[test]
    fn a_warning_with_a_state_word_does_not_end_the_llamacpp_rows_without_a_header() {
        let table = "\
llamacpp            cpu         installable     Backend is supported but not installed.
Warning: llamacpp:rocm is installed but outdated
                    rocm        update_required Backend update is required before use.
                    vulkan      installed       b11580
sd-cpp              cpu         installable     Backend is supported but not installed.
";
        assert_eq!(
            parse_llamacpp_backend_statuses(table),
            vec![
                ("cpu".to_owned(), "installable".to_owned()),
                ("rocm".to_owned(), "installable".to_owned()),
                ("vulkan".to_owned(), "installed".to_owned()),
            ]
        );
    }

    /// A field wider than its column pushes the Status column right; the state
    /// is still the first token at or after the header's Status column.
    #[test]
    fn a_field_wider_than_its_column_still_finds_the_state() {
        let table = "\
Recipe              Backend     Tier          Format     Status          Message/Version
llamacpp            rocm        core          native-overflowing installed  b11580
";
        assert_eq!(
            parse_llamacpp_backend_statuses(table),
            vec![("rocm".to_owned(), "installed".to_owned())]
        );
    }

    #[test]
    fn another_recipes_backend_is_never_read_as_a_llamacpp_backend() {
        // Plain `lemonade backends` (no `--all`) leaves unsupported backends
        // out, so on a host with no GPU backend for llama.cpp its only row is
        // `cpu`. The indented `vulkan` row belongs to `openmoss`; read as a
        // `llamacpp` backend, it would select a GPU backend Lemonade does not
        // offer for llama.cpp here.
        let output = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
llamacpp            cpu         core          native     installable     Backend is supported but not installed.        lemonade backends install llamacpp:cpu
openmoss            rocm        experimental  native     installable     Backend is supported but not installed.        lemonade backends install openmoss:rocm
                    vulkan      experimental  native     installable     Backend is supported but not installed.        lemonade backends install openmoss:vulkan
";
        let backends = parse_llamacpp_backend_statuses(output);
        assert_eq!(backends, vec![("cpu".to_owned(), "installable".to_owned())]);
        assert_eq!(select_best_llamacpp_backend(&backends), None);
    }

    #[test]
    fn update_states_read_as_the_state_they_act_like() {
        // `update_required`: the installed build will not run until it is
        // reinstalled, so it must be installed again, not reused. An
        // `update_available` build still runs and is reused; Lemonade prints
        // that 16-character state with no space before the message. An
        // `action_required` row is left out, whatever words its message holds.
        let output = "\
Recipe              Backend     Tier          Format     Status          Message/Version                               Action
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
llamacpp            rocm        core          native     update_required Backend update is required before use.         lemonade backends install llamacpp:rocm
                    vulkan      core          native     update_availableNewer upstream release available: b11400       lemonade backends install llamacpp:vulkan
                    system      core          native     action_required Use the installed driver instead.              -
";
        let backends = parse_llamacpp_backend_statuses(output);
        assert_eq!(
            backends,
            vec![
                ("rocm".to_owned(), "installable".to_owned()),
                ("vulkan".to_owned(), "installed".to_owned()),
            ]
        );
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("rocm".to_owned(), false)),
            "an update_required rocm backend is reinstalled, not dropped for vulkan"
        );
    }

    #[test]
    fn selects_vulkan_when_rocm_unsupported() {
        let backends = vec![
            ("cpu".to_owned(), "installable".to_owned()),
            ("rocm".to_owned(), "unsupported".to_owned()),
            ("vulkan".to_owned(), "installable".to_owned()),
        ];
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("vulkan".to_owned(), false))
        );
    }

    #[test]
    fn prefers_installed_rocm_when_supported() {
        let backends = vec![
            ("rocm".to_owned(), "installed".to_owned()),
            ("vulkan".to_owned(), "installable".to_owned()),
        ];
        assert_eq!(
            select_best_llamacpp_backend(&backends),
            Some(("rocm".to_owned(), true))
        );
    }

    #[test]
    fn never_selects_cpu_when_no_gpu_backend() {
        // Under the GPU-required policy there is no silent CPU fallback: when only
        // a CPU backend is usable, selection returns nothing and the caller fails.
        let backends = vec![
            ("rocm".to_owned(), "unsupported".to_owned()),
            ("cpu".to_owned(), "installable".to_owned()),
        ];
        assert_eq!(select_best_llamacpp_backend(&backends), None);
    }

    #[test]
    fn selects_nothing_when_all_unsupported() {
        let backends = vec![("rocm".to_owned(), "unsupported".to_owned())];
        assert_eq!(select_best_llamacpp_backend(&backends), None);
    }

    #[test]
    fn find_llama_server_binary_for_backend_scopes_to_rocm_family() {
        let dir = scratch_dir("find-server-scoped-rocm");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        // A stale vulkan install from an earlier attempt must never satisfy a "rocm"
        // scoped lookup.
        let vulkan_dir = llamacpp.join("vulkan");
        fs::create_dir_all(&vulkan_dir).unwrap();
        fs::write(vulkan_dir.join(&server), b"x").unwrap();
        let manifest = test_manifest(runtime_dir);
        assert_eq!(
            find_llama_server_binary_for_backend(&manifest, ROCM_BACKEND_NAME),
            None
        );

        // Any directory in the ROCm family satisfies it, matching the unscoped scan's
        // priority order.
        let nightly_dir = llamacpp.join("rocm-nightly");
        fs::create_dir_all(&nightly_dir).unwrap();
        fs::write(nightly_dir.join(&server), b"x").unwrap();
        assert_eq!(
            find_llama_server_binary_for_backend(&manifest, ROCM_BACKEND_NAME),
            Some(nightly_dir.join(&server))
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn find_llama_server_binary_for_backend_scopes_to_vulkan_only() {
        let dir = scratch_dir("find-server-scoped-vulkan");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        // A stale rocm-stable install from an earlier attempt must never satisfy a
        // "vulkan" scoped lookup, even though it would win the unscoped priority scan.
        let rocm_dir = llamacpp.join("rocm-stable");
        fs::create_dir_all(&rocm_dir).unwrap();
        fs::write(rocm_dir.join(&server), b"x").unwrap();
        let manifest = test_manifest(runtime_dir);
        assert_eq!(
            find_llama_server_binary_for_backend(&manifest, "vulkan"),
            None
        );

        let vulkan_dir = llamacpp.join("vulkan");
        fs::create_dir_all(&vulkan_dir).unwrap();
        fs::write(vulkan_dir.join(&server), b"x").unwrap();
        assert_eq!(
            find_llama_server_binary_for_backend(&manifest, "vulkan"),
            Some(vulkan_dir.join(&server))
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn find_llama_server_binary_for_backend_fails_closed_for_cpu_and_unknown() {
        let dir = scratch_dir("find-server-fail-closed");
        let runtime_dir = dir.join("runtime");
        let llamacpp = runtime_dir.join("bin").join("llamacpp");
        let server = platform_binary_name("llama-server");
        // Every directory holds a server, so a fallback to any of them would be
        // found: only failing closed returns None.
        for backend in [
            "rocm-stable",
            "rocm-nightly",
            "rocm",
            "vulkan",
            "cpu",
            "mystery",
        ] {
            fs::create_dir_all(llamacpp.join(backend)).unwrap();
            fs::write(llamacpp.join(backend).join(&server), b"x").unwrap();
        }
        let manifest = test_manifest(runtime_dir);
        // `rocm-stable`/`rocm-nightly` are directories of the `rocm` family, never
        // backend names a manifest records.
        for backend in ["cpu", "mystery", "", "rocm-stable", "rocm-nightly"] {
            assert_eq!(backend_server_dirs(backend), None, "{backend:?}");
            assert_eq!(
                find_llama_server_binary_for_backend(&manifest, backend),
                None,
                "{backend:?} must not fall back to another backend's server"
            );
        }
        fs::remove_dir_all(&dir).ok();
    }

    /// The `lemonade` stand-in for a host where another `lemond` already runs
    /// on the client's default port. The server this engine started, at
    /// `engine_port`, lists the `llamacpp:rocm` backend as installed; a client
    /// given any other port, or none, is answered by a server that lists it as
    /// not installed. Every call's arguments are recorded in `argv.txt` beside
    /// the script.
    #[cfg(target_os = "linux")]
    fn lemonade_beside_a_resident_server(dir: &Path, engine_port: u16) -> PathBuf {
        let installed_here = LEMONADE_2026_44_BACKENDS_TABLE
            .lines()
            .map(|line| {
                if line.contains("backends install llamacpp:rocm") {
                    // Same width as `installable`, so the Status column holds.
                    line.replacen("installable     ", "installed       ", 1)
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("table-engine.txt"), installed_here).unwrap();
        fs::write(
            dir.join("table-resident.txt"),
            LEMONADE_2026_44_BACKENDS_TABLE,
        )
        .unwrap();
        let script = dir.join("lemonade");
        rocm_core::fake_executable::write_fake_executable(
            &script,
            format!(
                r#"#!/bin/sh
dir=$(dirname "$0")
echo "$*" >> "$dir/argv.txt"
port=13305
while [ "$#" -gt 0 ]; do
  case "$1" in
    --host) shift ;;
    --port) port=$2; shift ;;
    backends) break ;;
  esac
  shift
done
if [ "$port" = {engine_port} ]; then
  cat "$dir/table-engine.txt"
else
  cat "$dir/table-resident.txt"
fi
"#
            ),
        )
        .unwrap();
        script
    }

    #[cfg(target_os = "linux")]
    fn manifest_with_lemonade(dir: &Path, lemonade: PathBuf) -> LemonadeInstallManifest {
        LemonadeInstallManifest {
            lemonade,
            ..test_manifest(dir.join("runtime"))
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_backend_listing_asks_the_server_the_engine_started() {
        let dir = scratch_dir("backends-list-target");
        let engine_port = free_local_port().unwrap();
        let manifest =
            manifest_with_lemonade(&dir, lemonade_beside_a_resident_server(&dir, engine_port));
        let parent = ParentRuntimeEnvironment::rooted_at(&dir);

        let engine_listing = run_lemonade_backends_list(
            &manifest,
            "127.0.0.1",
            engine_port,
            &LemonadeProcessEnvironment::default(),
            &parent,
        )
        .unwrap();

        // The stand-in answers a client given the engine's port from the engine's
        // table and one given no port from the resident server's, which is what
        // tells the two apart here; it also records what it was run with.
        assert_eq!(
            fs::read_to_string(dir.join("argv.txt")).unwrap().trim(),
            format!("--host 127.0.0.1 --port {engine_port} backends")
        );
        assert_eq!(
            parse_llamacpp_backend_statuses(&engine_listing)
                .into_iter()
                .find(|(backend, _)| backend == "rocm"),
            Some(("rocm".to_owned(), "installed".to_owned())),
            "{engine_listing}"
        );
    }

    /// A host where another `lemond` answers a client that names no server, and
    /// lists `llamacpp:rocm` as not installed, while the server the engine
    /// started lists it as installed. The install must go by the engine's own
    /// server and reuse the backend: nothing listens on the engine's port here,
    /// so an install request would fail the call.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_installed_backend_is_reused_whatever_a_resident_server_lists() {
        let dir = scratch_dir("backend-reuse-resident");
        let engine_port = free_local_port().unwrap();
        let mut manifest =
            manifest_with_lemonade(&dir, lemonade_beside_a_resident_server(&dir, engine_port));
        let parent = ParentRuntimeEnvironment::rooted_at(&dir);

        let backend = ensure_best_llamacpp_backend_with_parent(
            &mut manifest,
            "127.0.0.1",
            engine_port,
            &LemonadeProcessEnvironment::default(),
            false,
            &parent,
        )
        .unwrap();

        assert_eq!(backend, "rocm");
        assert_eq!(manifest.backend_name, "rocm");
    }

    /// A control for the test above, not a test of the change: it shows that
    /// where the server asked does not list the backend as installed, the call
    /// goes on to install it, which fails here for want of a server on that
    /// port, so the reuse test's success cannot come from a call that never
    /// installs.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_install_runs_when_the_server_asked_lists_no_backend() {
        let dir = scratch_dir("backend-install-not-listed");
        let engine_port = free_local_port().unwrap();
        let mut manifest =
            manifest_with_lemonade(&dir, lemonade_beside_a_resident_server(&dir, engine_port));
        let parent = ParentRuntimeEnvironment::rooted_at(&dir);
        let other_port = free_local_port().unwrap();
        assert_ne!(other_port, engine_port);

        let error = ensure_best_llamacpp_backend_with_parent(
            &mut manifest,
            "127.0.0.1",
            other_port,
            &LemonadeProcessEnvironment::default(),
            false,
            &parent,
        )
        .unwrap_err();

        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(BACKEND_INSTALL_RETRY_FAILED),
            "{rendered}"
        );
    }
}
