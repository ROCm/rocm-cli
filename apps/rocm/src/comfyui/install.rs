// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Installing ComfyUI: fetching and unpacking its source, installing its Python
//! dependencies into the selected ROCm runtime, and checking the AMD GPU.
//!
//! [`install`] is the `rocm comfyui install` action, including its dry run and
//! the reinstall path that replaces ComfyUI's code (see
//! [`super::source_swap`]) while refusing to do so under a running ComfyUI. The
//! dependency step pins the runtime's own torch stack with a constraints file so
//! a transitive dependency cannot replace it with a CUDA build, takes the
//! installed `triton`, which torch requires an exact build of, as that
//! requirement with an overrides file, and streams uv's output to the install log.
//!
//! The manifest, the log paths and the GPU probe stay in the parent module. A GPU check
//! that does not finish in time ends the install with an error, not with a report of
//! no GPU.

use super::process::{refuse_while_running, running_advice, running_from};
use super::runtime_env::{
    apply_runtime_environment, runtime_environment_from_runtime, select_runtime,
};
use super::{
    APP_ID, APP_NAME, COMFYUI_SOURCE_ARCHIVE_NAME, ComfyUiInstallOptions, ComfyUiManifest,
    ComfyUiProbe, ComfyUiRuntimeEnvironment, TORCH_STACK_PROBE_TIMEOUT, capture_configured_command,
    comfyui_source_archive_url, install_log_path_from_app_root, interrupted_reinstall_advice,
    models_folder_for_source, probe_comfyui, quote_log_arg, reused_source_url, runtime_app_root,
    save_manifest, source_path_from_app_root, source_swap, unfinished_install_advice,
};
use crate::cli_progress::AnimatedSpinner;
use crate::freeform_planner::format_structured_tool_call;
use crate::runtime_adopt::SetupRecovery;
use crate::therock;
use anyhow::{Context, Result, bail};
use flate2::read::GzDecoder;
use rocm_core::{
    AppPaths, RocmCliConfig, download_file_to_path_with_progress, ensure_uv_binary,
    unix_time_millis, uv_command_env, uv_pip_install_base,
};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{self, IsTerminal, Read, Write as IoWrite};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

pub(crate) fn install(
    paths: &AppPaths,
    config: &RocmCliConfig,
    options: ComfyUiInstallOptions,
) -> Result<String> {
    paths.ensure()?;
    // A preview names the runtime the real run will use but does not write the
    // registry entry that run would restore.
    let runtime = select_runtime(
        paths,
        config,
        options.runtime_id.as_deref(),
        SetupRecovery::for_dry_run(options.dry_run),
    )?;
    let app_root = runtime_app_root(&runtime.manifest);
    let source_path = source_path_from_app_root(&app_root);
    let log_path = install_log_path_from_app_root(&app_root);
    let requirements_path = source_path.join("requirements.txt");
    let models_folder = models_folder_for_source(&source_path);
    let runtime_env = runtime_environment_from_runtime(&runtime.manifest, &runtime.python);

    let mut output = String::new();
    writeln!(output, "{APP_NAME}")?;
    writeln!(output, "  action: install")?;
    writeln!(
        output,
        "  ROCm runtime: {}",
        therock::runtime_version_display(&runtime.manifest.version)
    )?;
    writeln!(output, "  folder: {}", source_path.display())?;
    writeln!(output, "  models path: {}", models_folder.display())?;

    // A reinstall that was interrupted part-way through replacing the code is
    // finished by the next install, with or without `--reinstall`, rather than
    // left as a half-replaced tree that would be reused as it is.
    let finishes_interrupted = source_swap::swap_interrupted(&source_path);
    let replaces_existing = source_path.exists() && (options.reinstall || finishes_interrupted);
    if options.dry_run {
        writeln!(output, "  mode: dry-run")?;
        if replaces_existing {
            if finishes_interrupted {
                writeln!(
                    output,
                    "  note: a previous reinstall was interrupted; installing finishes it"
                )?;
            }
            writeln!(
                output,
                "  reinstall: replaces the ComfyUI code in {}",
                source_path.display()
            )?;
            // The real run checks the same thing and refuses.
            let mut warnings = Vec::new();
            if let Some(state) = running_from(paths, &source_path, &mut warnings)? {
                writeln!(
                    output,
                    "  note: {}; a reinstall is refused until then",
                    running_advice(&source_path, &state)
                )?;
            }
            for warning in warnings {
                writeln!(output, "  note: {warning}")?;
            }
            // The same list the real run reports as `kept:` — read from the
            // interrupted run's marker when there is one.
            let keeps = source_swap::planned_kept(&source_path);
            if !keeps.is_empty() {
                writeln!(output, "  keeps: {}", keeps.join(", "))?;
            }
            // Which entries those are is only known once the new release is
            // unpacked. `source_swap`'s
            // `swap_replaces_release_code_and_leaves_everything_else_in_place`,
            // `user_entry_named_like_new_release_code_is_set_aside` and
            // `install_from_before_the_record_removes_only_what_the_new_release_ships`
            // prove these lines; comfyui-05 and comfyui-10 the lines the real
            // run prints.
            if source_swap::has_release_record(&source_path) {
                writeln!(
                    output,
                    "  leaves in place: everything else in that folder that the installed release \
                     did not ship"
                )?;
                writeln!(
                    output,
                    "  sets aside: anything of yours named like code the new release adds, \
                     renamed to <name>{}<time>",
                    source_swap::SET_ASIDE_INFIX
                )?;
            } else {
                writeln!(
                    output,
                    "  replaces: anything in that folder named like code the new release ships \
                     (this install has no record of what its release shipped)"
                )?;
                writeln!(output, "  leaves in place: everything else in that folder")?;
            }
        }
        let mut command = vec![
            "comfyui".to_owned(),
            "install".to_owned(),
            "--runtime-id".to_owned(),
            runtime.manifest.runtime_key,
        ];
        if options.reinstall {
            command.push("--reinstall".to_owned());
        }
        writeln!(
            output,
            "  install command: {}",
            format_structured_tool_call("rocm", &command)
        )?;
        return Ok(output);
    }

    // Checked before the download, so a refusal costs nothing, and again
    // just before the code is replaced, so a `rocm comfyui start` during a
    // long download is caught. `start` takes no lock, so one that begins
    // during the swap itself is not; it refuses once the swap's marker exists.
    let mut first_warnings = Vec::new();
    if replaces_existing {
        let running = running_from(paths, &source_path, &mut first_warnings)?;
        for warning in &first_warnings {
            println!("Note: {warning}");
        }
        refuse_while_running(&source_path, running)?;
    }
    // `comfyui-12` (e2e, Linux) is what proves this wiring: it starts a
    // ComfyUI during the download and expects this check to refuse.
    let recheck_running = || {
        recheck_before_swap(
            paths,
            &source_path,
            replaces_existing,
            &first_warnings,
            &mut io::stdout(),
        )
    };

    fs::create_dir_all(
        log_path
            .parent()
            .context("ComfyUI install log path has no parent directory")?,
    )?;
    let mut log = fs::File::create(&log_path)
        .with_context(|| format!("failed to create {}", log_path.display()))?;
    writeln!(log, "{APP_NAME} install")?;
    writeln!(log, "runtime_key={}", runtime.manifest.runtime_key)?;
    writeln!(log, "python={}", runtime.python.display())?;

    let mut swap = source_swap::SwapReport::default();
    let mut swapped = false;
    let source_url = if source_path.exists() && !replaces_existing {
        println!("Using existing ComfyUI source folder...");
        let _ = io::stdout().flush();
        writeln!(
            log,
            "Using existing ComfyUI folder at {}.",
            source_path.display()
        )?;
        reused_source_url(paths)
    } else {
        if finishes_interrupted && !options.reinstall {
            println!("Finishing an interrupted ComfyUI reinstall...");
        }
        println!("Downloading ComfyUI source...");
        let _ = io::stdout().flush();
        // The new source is fully downloaded and unpacked before the existing
        // folder is touched, so a failed download or a bad archive leaves the
        // current install as it was. The user's content in it is never moved.
        let (source_url, report) =
            download_and_extract_source(&app_root, &source_path, &mut log, &recheck_running)
                .map_err(|error| {
                    // Whatever stopped the swap part-way, the install for this
                    // runtime is what finishes it.
                    if source_swap::swap_interrupted(&source_path) {
                        error.context(interrupted_reinstall_advice(&runtime.manifest.runtime_key))
                    } else {
                        error
                    }
                })?;
        for warning in &report.warnings {
            println!("Note: {warning}");
        }
        swap = report;
        swapped = true;
        source_url
    };
    // A failure from here on, after new code was put in place, leaves an
    // install that is not finished. The error says how to finish it, and
    // names the entries the swap replaced or set aside, which the success
    // report would have listed.
    let finish = || -> Result<ComfyUiProbe> {
        fs::create_dir_all(&models_folder)
            .with_context(|| format!("failed to create {}", models_folder.display()))?;

        let packages = filtered_requirement_specs(&requirements_path)?;
        writeln!(
            log,
            "Installing {} ComfyUI dependency specs.",
            packages.len()
        )?;
        if !packages.is_empty() {
            println!("Installing ComfyUI dependencies...");
            let _ = io::stdout().flush();
            let uv = ensure_uv_binary(paths)
                .context("failed to acquire uv binary for ComfyUI dependency install")?;
            // Pin the managed runtime's ROCm torch stack to its exact installed
            // versions so a transitive ComfyUI dependency cannot resolve `torch` (and
            // its `nvidia-*` CUDA deps) from PyPI and clobber it (EAI-8051). Filtering
            // torch out of the direct specs is not enough — the resolver reaches it
            // transitively. A constraint fails loudly on a genuine version conflict,
            // which leaves the runtime intact rather than silently corrupting it.
            // The packages torch names in an exact requirement of its own are
            // overridden to what is installed, so a runtime whose engine replaced
            // one of them (`triton` under vLLM) still resolves; see
            // `TORCH_STACK_OVERRIDE_PACKAGES`.
            let pins = torch_stack_pins(&runtime.python, Some(&runtime_env), &mut log)?;
            if !pins.overrides.is_empty() {
                let named = requirements_naming_overridden_packages(&packages);
                if !named.is_empty() {
                    writeln!(
                        log,
                        "ComfyUI's requirements name {}; the override gives them the runtime's installed version.",
                        named.join(", ")
                    )?;
                }
            }
            let constraints_path = write_pin_file(
                &app_root,
                "torch-constraints.txt",
                "torch constraints",
                &pins.constraints,
                &mut log,
            )?;
            let overrides_path = write_pin_file(
                &app_root,
                "torch-overrides.txt",
                "torch overrides",
                &pins.overrides,
                &mut log,
            )?;
            run_uv_logged_command(
                paths,
                &uv,
                uv_install_args(
                    &runtime.python,
                    &packages,
                    constraints_path.as_deref(),
                    overrides_path.as_deref(),
                ),
                Some(&runtime_env),
                &mut log,
                &log_path,
                "install ComfyUI dependencies",
                "Resolving and installing packages with uv…",
            )?;
        }

        println!("Checking AMD GPU access for ComfyUI...");
        let _ = io::stdout().flush();
        let probe = probe_comfyui(&runtime.python, &source_path, Some(&runtime_env))?;
        if !probe.torch_cuda_available {
            bail!("ComfyUI install finished, but the AMD GPU check failed. No CPU mode was used.");
        }
        let manifest = ComfyUiManifest {
            app_id: APP_ID.to_owned(),
            runtime_key: runtime.manifest.runtime_key.clone(),
            runtime_id: runtime.manifest.runtime_id.clone(),
            runtime_version: runtime.manifest.version.clone(),
            runtime_root: runtime.manifest.install_root.clone(),
            python_executable: runtime.python.clone(),
            source_url,
            source_path: source_path.clone(),
            requirements_path,
            pip_cache_dir: None,
            log_path,
            torch_version: probe.torch_version.clone(),
            torch_cuda_available: probe.torch_cuda_available,
            installed_at_unix_ms: unix_time_millis(),
        };
        save_manifest(paths, &manifest)?;
        Ok(probe)
    };
    let probe = finish().map_err(|error| {
        if !swapped {
            return error;
        }
        let changes = swap_changes_summary(&swap)
            .map(|summary| format!(" ({summary})"))
            .unwrap_or_default();
        error.context(unfinished_install_advice(
            &changes,
            &runtime.manifest.runtime_key,
        ))
    })?;

    writeln!(output, "  installed: yes")?;
    if !swap.kept.is_empty() {
        writeln!(output, "  kept: {}", swap.kept.join(", "))?;
    }
    if !swap.replaced.is_empty() {
        writeln!(output, "  replaced: {}", swap.replaced.join(", "))?;
    }
    if !swap.set_aside.is_empty() {
        let renamed: Vec<String> = swap
            .set_aside
            .iter()
            .map(|(name, new_name)| format!("{name} (now {new_name})"))
            .collect();
        writeln!(output, "  set aside: {}", renamed.join(", "))?;
    }
    if !swap.left_in_place.is_empty() {
        writeln!(output, "  left in place: {}", swap.left_in_place.join(", "))?;
    }
    writeln!(
        output,
        "  AMD GPU: ready ({} device{})",
        probe.device_count,
        if probe.device_count == 1 { "" } else { "s" }
    )?;
    if !probe.devices.is_empty() {
        writeln!(output, "  GPU: {}", probe.devices.join(", "))?;
    }
    writeln!(output, "  next step: rocm comfyui start")?;
    Ok(output)
}

/// Names the entries a finished swap replaced or set aside, if any.
fn swap_changes_summary(swap: &source_swap::SwapReport) -> Option<String> {
    let mut parts = Vec::new();
    if !swap.replaced.is_empty() {
        parts.push(format!("replaced: {}", swap.replaced.join(", ")));
    }
    if !swap.set_aside.is_empty() {
        let renamed: Vec<String> = swap
            .set_aside
            .iter()
            .map(|(name, new_name)| format!("{name} (now {new_name})"))
            .collect();
        parts.push(format!("set aside: {}", renamed.join(", ")));
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// The check a reinstall makes again just before it replaces the code: it
/// refuses for a ComfyUI started during the download, and fails on a saved
/// state that cannot be read at all. An install that replaces nothing checks
/// nothing. Each warning it finds is written to `out` as a `Note:` line,
/// unless the first check already printed it, so a record that became
/// unparseable during the download is still reported.
fn recheck_before_swap(
    paths: &AppPaths,
    source_path: &Path,
    replaces_existing: bool,
    already_printed: &[String],
    out: &mut dyn IoWrite,
) -> Result<()> {
    if !replaces_existing {
        return Ok(());
    }
    let mut warnings = Vec::new();
    let running = running_from(paths, source_path, &mut warnings)?;
    for warning in warnings
        .iter()
        .filter(|warning| !already_printed.contains(warning))
    {
        writeln!(out, "Note: {warning}")?;
    }
    refuse_while_running(source_path, running)
}

/// Downloads (if not already cached) and unpacks the ComfyUI source archive
/// into a staging folder, then installs its code at `source_path` with
/// [`source_swap::install_release_tree`]. Returns the source URL it resolved
/// — so the caller can record it on the install manifest without re-resolving
/// [`comfyui_source_archive_url`] a second time — and the swap's report: what
/// it kept, replaced, set aside and left in place, and its warnings.
///
/// Nothing at `source_path` is touched until the new tree is fully unpacked
/// and `before_swap` has allowed it, so a failed download, a bad archive, one
/// that is not a ComfyUI release, or a refusal from `before_swap` leaves an
/// existing install as it was.
fn download_and_extract_source(
    app_root: &Path,
    source_path: &Path,
    log: &mut fs::File,
    before_swap: &dyn Fn() -> Result<()>,
) -> Result<(String, source_swap::SwapReport)> {
    let source_url = comfyui_source_archive_url();
    let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
    fs::create_dir_all(
        archive_path
            .parent()
            .context("ComfyUI archive path has no parent directory")?,
    )?;
    if archive_path.is_file() {
        writeln!(
            log,
            "Using downloaded source archive {}.",
            archive_path.display()
        )?;
    } else {
        writeln!(log, "Downloading {source_url}.")?;
        let download_label = "Fetching ComfyUI source archive…";
        let spinner = AnimatedSpinner::start(download_label);
        let download_result = download_file(&source_url, &archive_path, &mut |bytes, total| {
            spinner.set_progress(download_label, bytes, total);
        });
        drop(spinner);
        download_result?;
    }
    let extract_root = app_root
        .join("extract")
        .join(format!("source-{}", unix_time_millis()));
    // Replacing an install with something that is not ComfyUI would leave
    // nothing startable where it was; a first install has nothing to lose.
    let replaces_an_install = fs::symlink_metadata(source_path).is_ok();
    let result = unpack_source_archive(&archive_path, &extract_root, replaces_an_install).and_then(
        |extracted| {
            before_swap()?;
            let report = source_swap::install_release_tree(&extracted, source_path)?;
            writeln!(log, "Installed source at {}.", source_path.display())?;
            for name in &report.kept {
                writeln!(log, "Kept {name}.")?;
            }
            for name in &report.replaced {
                writeln!(log, "Replaced {name}.")?;
            }
            for (name, new_name) in &report.set_aside {
                writeln!(log, "Set aside {name} as {new_name}.")?;
            }
            for name in &report.left_in_place {
                writeln!(log, "Left in place {name}.")?;
            }
            for warning in &report.warnings {
                writeln!(log, "Warning: {warning}")?;
            }
            Ok(report)
        },
    );
    fs::remove_dir_all(&extract_root).ok();
    Ok((source_url, result?))
}

/// Unpacks `archive_path` under `extract_root` and returns the archive's
/// top-level folder. With `require_main_py` (an install is there to be
/// replaced), an archive that is not a ComfyUI release (no `main.py` in that
/// folder) is refused. A cached archive that cannot be unpacked, or that is
/// refused, is dropped, so the next attempt downloads a fresh copy instead of
/// failing the same way.
fn unpack_source_archive(
    archive_path: &Path,
    extract_root: &Path,
    require_main_py: bool,
) -> Result<PathBuf> {
    fs::create_dir_all(extract_root)
        .with_context(|| format!("failed to create {}", extract_root.display()))?;
    let archive = fs::File::open(archive_path)
        .with_context(|| format!("failed to open {}", archive_path.display()))?;
    let mut tar = tar::Archive::new(GzDecoder::new(archive));
    let unpacked = tar
        .unpack(extract_root)
        .with_context(|| format!("failed to extract {}", archive_path.display()))
        .and_then(|()| first_child_dir(extract_root))
        .and_then(|release| {
            if !require_main_py || release.join("main.py").is_file() {
                Ok(release)
            } else {
                bail!(
                    "{} is not a ComfyUI release: it has no main.py in {}",
                    archive_path.display(),
                    release.display()
                )
            }
        });
    if unpacked.is_err() {
        fs::remove_file(archive_path).ok();
    }
    unpacked
}

fn first_child_dir(root: &Path) -> Result<PathBuf> {
    for entry in fs::read_dir(root).with_context(|| format!("failed to read {}", root.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            return Ok(path);
        }
    }
    bail!("ComfyUI source archive did not contain a directory")
}

fn download_file(
    url: &str,
    destination: &Path,
    on_progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<()> {
    download_file_to_path_with_progress(url, destination, Duration::from_mins(2), on_progress)
}

fn filtered_requirement_specs(requirements_path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(requirements_path)
        .with_context(|| format!("failed to read {}", requirements_path.display()))?;
    let mut output = Vec::new();
    for token in requirement_tokens(&text) {
        if requirement_package_name(&token)
            .is_some_and(|name| matches!(name.as_str(), "torch" | "torchvision" | "torchaudio"))
        {
            continue;
        }
        output.push(token);
    }
    Ok(output)
}

/// The requirement specs that name a package of [`TORCH_STACK_OVERRIDE_PACKAGES`],
/// which the dependency install resolves to the runtime's installed version whatever
/// version they ask for.
fn requirements_naming_overridden_packages(specs: &[String]) -> Vec<&str> {
    specs
        .iter()
        .map(String::as_str)
        .filter(|spec| {
            requirement_package_name(spec).is_some_and(|name| {
                TORCH_STACK_OVERRIDE_PACKAGES
                    .iter()
                    .any(|overridden| *overridden == name)
            })
        })
        .collect()
}

fn requirement_tokens(text: &str) -> Vec<String> {
    text.lines()
        .flat_map(|line| {
            line.split('#')
                .next()
                .unwrap_or_default()
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|token| !token.trim().is_empty())
        .collect()
}

fn requirement_package_name(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.starts_with('-') || trimmed.contains("://") {
        return None;
    }
    let end = trimmed
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.'))
        .unwrap_or(trimmed.len());
    (end > 0).then(|| trimmed[..end].replace('_', "-").to_ascii_lowercase())
}

fn uv_install_args(
    venv_python: &Path,
    packages: &[String],
    constraints_path: Option<&Path>,
    overrides_path: Option<&Path>,
) -> Vec<String> {
    let mut args = uv_pip_install_base(venv_python);
    args.push("--upgrade".to_owned());
    if let Some(path) = constraints_path {
        args.push("--constraint".to_owned());
        args.push(path.to_string_lossy().into_owned());
    }
    if let Some(path) = overrides_path {
        args.push("--override".to_owned());
        args.push(path.to_string_lossy().into_owned());
    }
    args.extend(packages.iter().cloned());
    args
}

/// The torch-stack packages whose managed ROCm versions must be preserved across
/// a ComfyUI dependency install.
const TORCH_STACK_PACKAGES: [&str; 3] = ["torch", "torchvision", "torchaudio"];

/// The packages the runtime's torch names in an exact requirement of its own, whose
/// installed version the dependency resolution must take as given.
///
/// A managed ROCm torch requires one exact `triton` build (`torch==2.14.0+rocm10.2.0`
/// requires `triton==3.9.0+git0a6e13e6.rocm10.2.0`), and the runtime can hold another:
/// the vLLM wheel for ROCm 10.2 requires its own exact `triton`
/// (`triton==3.8.0+git669b31ac`), so a runtime that has vLLM holds that one. Pinning
/// torch to its installed version then makes `uv` resolve torch's requirement as
/// well, and it fails with "no version of triton==..." because the default index
/// has no such build. An override replaces that requirement with the installed
/// version, so the install leaves the package where it is. It is the same package
/// set as `SDK_TORCH_STACK_PACKAGES` less the packages [`TORCH_STACK_PACKAGES`]
/// already pins by constraint (`pinned_packages_are_the_sdk_torch_stack` checks it).
///
/// An override replaces every requirement on the package, not only torch's, so a
/// ComfyUI requirement that asked for a different `triton` would meet the installed
/// one without a conflict. ComfyUI's requirements file does not name `triton` at
/// the time of writing, but the source is the upstream archive
/// (`COMFYUI_SOURCE_ARCHIVE_URL` in `comfyui.rs`), which can change, so nothing here
/// relies on it: `requirements_naming_overridden_packages` finds the
/// requirements that do and the install log records them (see `install`).
const TORCH_STACK_OVERRIDE_PACKAGES: [&str; 1] = ["triton"];

/// Probe of an installed distribution's version, read from metadata WITHOUT
/// importing the package (importing torch needs the runtime's native env). Emits
/// JSON: a map from package name to version string for the ones present. It reads
/// every package of [`TORCH_STACK_PACKAGES`] and [`TORCH_STACK_OVERRIDE_PACKAGES`];
/// `torch_stack_probe_reads_every_pinned_package` ties the two.
const TORCH_STACK_VERSION_PROBE: &str = "import json,sys\n\
     from importlib import metadata\n\
     out={}\n\
     for name in ('torch','torchvision','torchaudio','triton'):\n\
     \x20 try:\n\
     \x20   out[name]=metadata.version(name)\n\
     \x20 except Exception:\n\
     \x20   pass\n\
     sys.stdout.write(json.dumps(out))\n";

/// What the ComfyUI dependency install holds fixed at the runtime's installed
/// versions: constraints for the torch stack and overrides for the packages torch
/// itself requires exactly.
struct TorchStackPins {
    constraints: Vec<String>,
    overrides: Vec<String>,
}

/// Read the exact installed versions of the managed runtime's torch stack via
/// dist metadata (no native import). Returns constraint lines (`torch==X`) for
/// each package currently present, so the ComfyUI dependency resolution is pinned
/// to them and cannot pull a CUDA build, and override lines (`triton==X`) for the
/// packages torch requires exactly, so that resolution does not try to replace
/// them (see [`TORCH_STACK_OVERRIDE_PACKAGES`]). An absent package yields no line — we
/// only pin what the runtime actually ships.
///
/// Constraining only the installed packages is safe here because the full
/// torch/torchvision/torchaudio trio is an invariant of a managed runtime:
/// `therock` installs all three atomically and refuses to install unless it finds
/// a mutually-compatible set (see `select_matching_pip_package_versions` — it
/// bails with "no mutually compatible ... torch, torchvision, and torchaudio
/// versions"), and
/// ComfyUI install only ever targets such a runtime (`select_runtime` requires a
/// managed wheel install). So there is no "torch present, torchvision/torchaudio
/// absent" runtime in which an unpinned CUDA `torchvision` could resolve against
/// the release part of the pinned ROCm torch and install a mixed CUDA/ROCm stack.
fn torch_stack_pins(
    python: &Path,
    runtime_env: Option<&ComfyUiRuntimeEnvironment>,
    log: &mut fs::File,
) -> Result<TorchStackPins> {
    let versions = probe_torch_stack_versions(python, runtime_env)?;
    let pins = TorchStackPins {
        constraints: torch_constraint_lines(&versions),
        overrides: torch_override_lines(&versions),
    };
    writeln!(
        log,
        "Pinning managed torch stack: {}",
        if pins.constraints.is_empty() {
            "none found".to_owned()
        } else {
            pins.constraints.join(", ")
        }
    )?;
    if !pins.overrides.is_empty() {
        writeln!(
            log,
            "Overriding the torch stack's own requirements to the installed: {}",
            pins.overrides.join(", ")
        )?;
    }
    Ok(pins)
}

fn probe_torch_stack_versions(
    python: &Path,
    runtime_env: Option<&ComfyUiRuntimeEnvironment>,
) -> Result<Vec<(String, String)>> {
    let mut command = Command::new(python);
    command.arg("-c").arg(TORCH_STACK_VERSION_PROBE);
    if let Some(runtime_env) = runtime_env {
        apply_runtime_environment(&mut command, runtime_env)?;
    }
    let output = capture_configured_command(
        command,
        &format!("probe managed torch stack with {}", python.display()),
        TORCH_STACK_PROBE_TIMEOUT,
    )?;
    if !output.status.success() {
        bail!(
            "failed to read the managed runtime's torch versions (status {}).\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: std::collections::BTreeMap<String, String> = serde_json::from_str(stdout.trim())
        .with_context(|| format!("failed to parse torch stack version probe output: {stdout}"))?;
    Ok(parsed.into_iter().collect())
}

/// Build `name==version` constraint lines for the torch-stack packages that were
/// found, in a stable order. Pure and side-effect free for unit testing.
fn torch_constraint_lines(versions: &[(String, String)]) -> Vec<String> {
    pinned_lines(&TORCH_STACK_PACKAGES, versions)
}

/// Build `name==version` override lines for the packages torch requires exactly
/// that were found, in a stable order. Pure and side-effect free for unit testing.
fn torch_override_lines(versions: &[(String, String)]) -> Vec<String> {
    pinned_lines(&TORCH_STACK_OVERRIDE_PACKAGES, versions)
}

fn pinned_lines(packages: &[&str], versions: &[(String, String)]) -> Vec<String> {
    packages
        .iter()
        .filter_map(|package| {
            versions
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(package))
                .map(|(_, version)| format!("{package}=={version}"))
        })
        .collect()
}

/// Write `lines` to `file_name` under the app root, for uv to read via
/// `--constraint` or `--override`. Returns `None` when there is nothing to pin (no
/// file is needed).
fn write_pin_file(
    app_root: &Path,
    file_name: &str,
    description: &str,
    lines: &[String],
    log: &mut fs::File,
) -> Result<Option<PathBuf>> {
    if lines.is_empty() {
        return Ok(None);
    }
    let path = app_root.join(file_name);
    fs::create_dir_all(
        path.parent()
            .context("ComfyUI pin file path has no parent directory")?,
    )?;
    let mut contents = lines.join("\n");
    contents.push('\n');
    fs::write(&path, contents).with_context(|| format!("failed to write {}", path.display()))?;
    writeln!(log, "Wrote {description} to {}.", path.display())?;
    Ok(Some(path))
}

#[allow(clippy::too_many_arguments)]
fn run_uv_logged_command(
    paths: &AppPaths,
    uv: &Path,
    args: Vec<String>,
    runtime_env: Option<&ComfyUiRuntimeEnvironment>,
    log: &mut fs::File,
    log_path: &Path,
    context_text: &str,
    spinner_label: &str,
) -> Result<()> {
    writeln!(
        log,
        "command: {} {}",
        uv.display(),
        args.iter()
            .map(|arg| quote_log_arg(arg))
            .collect::<Vec<_>>()
            .join(" ")
    )?;
    let mut command = Command::new(uv);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in uv_command_env(paths) {
        command.env(key, value);
    }
    if let Some(runtime_env) = runtime_env {
        apply_runtime_environment(&mut command, runtime_env)?;
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("{context_text}: failed to run {}", uv.display()))?;
    let stdout = child
        .stdout
        .take()
        .context("child stdout was not captured")?;
    let stderr = child
        .stderr
        .take()
        .context("child stderr was not captured")?;
    let stdout_log = log
        .try_clone()
        .context("failed to clone ComfyUI install log for stdout")?;
    let stderr_log = log
        .try_clone()
        .context("failed to clone ComfyUI install log for stderr")?;
    // `AnimatedSpinner` (see cli_progress.rs) is TTY-gated and a hard no-op off
    // a terminal, so on its own a piped/CI install would print nothing for the
    // entire uv resolve, indistinguishable from a hang. `stream_logged_output`
    // below is the off-TTY fallback: it tees the child's stdout/stderr through
    // to our real stdout/stderr whenever stderr isn't a terminal, so a
    // non-interactive install still shows live progress.
    let spinner = AnimatedSpinner::start(spinner_label);
    let stdout_thread =
        thread::spawn(move || stream_logged_output(stdout, stdout_log, OutputTarget::Stdout));
    let stderr_thread =
        thread::spawn(move || stream_logged_output(stderr, stderr_log, OutputTarget::Stderr));
    let status = child
        .wait()
        .with_context(|| format!("{context_text}: failed waiting for {}", uv.display()))?;
    stdout_thread
        .join()
        .map_err(|_| anyhow::anyhow!("{context_text}: stdout reader failed"))?
        .context("failed to stream command stdout")?;
    stderr_thread
        .join()
        .map_err(|_| anyhow::anyhow!("{context_text}: stderr reader failed"))?
        .context("failed to stream command stderr")?;
    drop(spinner);
    if status.success() {
        return Ok(());
    }
    bail!(
        "{context_text}: uv exited with {status}; see {} for details",
        log_path.display()
    );
}

/// Which real stream a `stream_logged_output` reader mirrors to when not
/// attached to a terminal.
enum OutputTarget {
    Stdout,
    Stderr,
}

fn stream_logged_output<R: Read>(
    mut reader: R,
    mut log: fs::File,
    target: OutputTarget,
) -> io::Result<()> {
    // When stderr is a terminal, the `AnimatedSpinner` is the progress signal
    // and raw uv output would visually clash with it, so only tee through
    // when we're not attached to one (piped output, CI, etc).
    let tee = !io::stderr().is_terminal();
    let mut buffer = [0_u8; 8192];
    loop {
        let len = reader.read(&mut buffer)?;
        if len == 0 {
            break;
        }
        log.write_all(&buffer[..len])?;
        if tee {
            match target {
                OutputTarget::Stdout => {
                    let mut stdout = io::stdout().lock();
                    stdout.write_all(&buffer[..len])?;
                    stdout.flush()?;
                }
                OutputTarget::Stderr => {
                    let mut stderr = io::stderr().lock();
                    stderr.write_all(&buffer[..len])?;
                    stderr.flush()?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::comfyui::load_manifest;
    #[cfg(unix)]
    use crate::comfyui::process::ensure_source_is_startable;
    use crate::comfyui::tests::{
        assert_user_files_intact, ready_runtime_manifest, reinstall_fixture, reinstall_options,
        spawn_stand_in_process, test_paths, unused_local_port, write_runtime_manifest,
    };
    #[cfg(unix)]
    use crate::comfyui::tests::{plant_cached_source_archive, plant_installable_release};
    use crate::comfyui::{
        ComfyUiRunState, ComfyUiState, app_root, evaluate_running_state, save_state, state_path,
        stop,
    };
    use rocm_core::format_http_base_url;
    use std::net::TcpListener;

    #[test]
    fn requirements_filter_preserves_therock_torch_stack() {
        let text = "torch torchvision>=1 torchaudio\nnumpy>=1.25\n# comment\naiohttp\n";
        assert_eq!(
            requirement_tokens(text),
            vec![
                "torch".to_owned(),
                "torchvision>=1".to_owned(),
                "torchaudio".to_owned(),
                "numpy>=1.25".to_owned(),
                "aiohttp".to_owned()
            ]
        );
        let kept = requirement_tokens(text)
            .into_iter()
            .filter(|token| {
                !requirement_package_name(token).is_some_and(|name| {
                    matches!(name.as_str(), "torch" | "torchvision" | "torchaudio")
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(kept, vec!["numpy>=1.25".to_owned(), "aiohttp".to_owned()]);
    }

    #[test]
    fn torch_constraint_lines_pin_present_stack_in_stable_order() {
        // Probe output arrives unordered and case-mixed; constraints come out in
        // the canonical torch/torchvision/torchaudio order, one per present pkg.
        let versions = vec![
            ("torchvision".to_owned(), "0.22.0+gitabc".to_owned()),
            ("Torch".to_owned(), "2.11.0+gitd0c8b1f".to_owned()),
        ];
        assert_eq!(
            torch_constraint_lines(&versions),
            vec![
                "torch==2.11.0+gitd0c8b1f".to_owned(),
                "torchvision==0.22.0+gitabc".to_owned(),
            ]
        );
    }

    #[test]
    fn torch_constraint_lines_empty_when_stack_absent() {
        assert!(torch_constraint_lines(&[]).is_empty());
        assert!(torch_constraint_lines(&[("numpy".to_owned(), "1.25.0".to_owned())]).is_empty());
    }

    #[test]
    fn torch_override_lines_pin_the_installed_triton_only() {
        // torch requires one exact triton build, and the runtime can hold another
        // (vLLM's). The override names the installed one; the other packages in the
        // probe output are constraints' business, not overrides'.
        let versions = vec![
            ("torch".to_owned(), "2.14.0+rocm10.2.0".to_owned()),
            ("Triton".to_owned(), "3.8.0+git669b31ac".to_owned()),
        ];
        assert_eq!(
            torch_override_lines(&versions),
            vec!["triton==3.8.0+git669b31ac".to_owned()]
        );
        assert_eq!(
            torch_constraint_lines(&versions),
            vec!["torch==2.14.0+rocm10.2.0".to_owned()],
            "triton is overridden, not constrained"
        );

        // A runtime without triton gets no override, whatever else it holds.
        assert!(torch_override_lines(&[]).is_empty());
        assert!(
            torch_override_lines(&[("torch".to_owned(), "2.14.0+rocm10.2.0".to_owned())])
                .is_empty()
        );
    }

    #[test]
    fn requirements_naming_an_overridden_package_are_found_by_name() {
        // The override replaces what such a requirement asks for, so the install
        // log records them. Matching is on the package name, as the torch filter's is.
        let specs: Vec<String> = [
            "numpy>=1.25",
            "triton>=3.0",
            "Triton==3.9.0",
            "triton-kernels",
            "torchsde",
        ]
        .iter()
        .map(|spec| (*spec).to_owned())
        .collect();
        assert_eq!(
            requirements_naming_overridden_packages(&specs),
            vec!["triton>=3.0", "Triton==3.9.0"]
        );
        assert!(requirements_naming_overridden_packages(&[]).is_empty());
    }

    #[test]
    fn torch_stack_probe_reads_every_pinned_package() {
        // The probe script names its packages in its own text, so a package added to
        // either list without the probe reading it would never be pinned.
        for package in TORCH_STACK_PACKAGES
            .iter()
            .chain(TORCH_STACK_OVERRIDE_PACKAGES.iter())
        {
            assert!(
                TORCH_STACK_VERSION_PROBE.contains(&format!("'{package}'")),
                "the version probe does not read {package}"
            );
        }
    }

    #[test]
    fn pinned_packages_are_the_sdk_torch_stack() {
        // Every package the SDK installs together with torch is pinned, by constraint
        // or by override, and none is pinned twice.
        let mut pinned: Vec<&str> = TORCH_STACK_PACKAGES
            .iter()
            .chain(TORCH_STACK_OVERRIDE_PACKAGES.iter())
            .copied()
            .collect();
        pinned.sort_unstable();
        let mut sdk: Vec<&str> = rocm_core::SDK_TORCH_STACK_PACKAGES.to_vec();
        sdk.sort_unstable();
        assert_eq!(pinned, sdk);
    }

    #[test]
    fn write_pin_file_writes_the_lines_and_skips_an_empty_set() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-write-pin-file");
        fs::create_dir_all(&paths.cache_dir)?;
        let mut log = fs::File::create(paths.cache_dir.join("install.log"))?;

        let written = write_pin_file(
            &paths.cache_dir,
            "torch-overrides.txt",
            "torch overrides",
            &["triton==3.8.0+git669b31ac".to_owned()],
            &mut log,
        )?
        .expect("a pin file is written when there is a line to pin");
        assert_eq!(fs::read_to_string(&written)?, "triton==3.8.0+git669b31ac\n");

        let skipped = write_pin_file(
            &paths.cache_dir,
            "torch-empty.txt",
            "torch overrides",
            &[],
            &mut log,
        )?;
        assert!(skipped.is_none(), "nothing to pin writes no file");
        assert!(!paths.cache_dir.join("torch-empty.txt").exists());
        Ok(())
    }

    #[test]
    fn uv_install_args_include_constraint_and_override_flags_when_pinned() {
        let python = Path::new("/runtime/bin/python");
        let packages = vec!["numpy".to_owned()];
        let constraints = PathBuf::from("/tmp/torch-constraints.txt");
        let overrides = PathBuf::from("/tmp/torch-overrides.txt");

        let with_pin = uv_install_args(python, &packages, Some(&constraints), Some(&overrides));
        assert!(
            with_pin
                .windows(2)
                .any(|pair| pair == ["--constraint".to_owned(), constraints.display().to_string()]),
            "expected --constraint <path> in {with_pin:?}"
        );
        assert!(
            with_pin
                .windows(2)
                .any(|pair| pair == ["--override".to_owned(), overrides.display().to_string()]),
            "expected --override <path> in {with_pin:?}"
        );
        assert_eq!(
            with_pin.last().map(String::as_str),
            Some("numpy"),
            "the requirements come after the pin flags"
        );

        let without_pin = uv_install_args(python, &packages, None, None);
        assert!(
            !without_pin
                .iter()
                .any(|arg| arg == "--constraint" || arg == "--override"),
            "no pin flags expected when nothing to pin: {without_pin:?}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn run_uv_logged_command_reports_concrete_log_path_on_failure() -> Result<()> {
        // `rocm comfyui logs` can still find this run's log via a directory
        // scan even without a saved manifest, but naming the path directly
        // in the error is more precise and needs no second command.
        use rocm_core::fake_executable::write_fake_executable;

        let (_root, paths) = test_paths("comfyui-uv-failure");
        fs::create_dir_all(&paths.cache_dir)?;
        let uv_path = paths.cache_dir.join("fake-uv");
        write_fake_executable(&uv_path, "#!/bin/sh\nexit 1\n")?;

        let log_path = paths.cache_dir.join("install.log");
        let mut log = fs::File::create(&log_path)?;

        let error = run_uv_logged_command(
            &paths,
            &uv_path,
            vec!["pip".to_owned(), "install".to_owned()],
            None,
            &mut log,
            &log_path,
            "install ComfyUI dependencies",
            "Resolving and installing packages with uv…",
        )
        .expect_err("uv exiting non-zero should fail");

        let message = error.to_string();
        assert!(
            message.contains(&log_path.display().to_string()),
            "error should name the concrete log path so a failed install's log stays discoverable: {message}"
        );

        Ok(())
    }

    #[test]
    fn install_dry_run_uses_selected_runtime_folder() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-selected-runtime-folder");
        let runtime = ready_runtime_manifest(&paths, "selected-runtime")?;
        write_runtime_manifest(&paths, &runtime)?;
        let config = RocmCliConfig {
            active_runtime_key: Some(runtime.runtime_key.clone()),
            ..Default::default()
        };

        let rendered = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: None,
                reinstall: false,
                dry_run: true,
            },
        )?;

        let runtime_app = runtime_app_root(&runtime);
        assert!(rendered.contains(&runtime_app.display().to_string()));
        assert!(!rendered.contains(&app_root(&paths).display().to_string()));
        // The runtime is labelled "ROCm runtime" to match the noun used by the
        // `select_runtime` error messages this command can also emit; the stale
        // "ROCm install:" label must not come back.
        assert!(
            rendered.contains("ROCm runtime:"),
            "install output should label the runtime as `ROCm runtime:`, got: {rendered}"
        );
        assert!(
            !rendered.contains("ROCm install:"),
            "install output must not reintroduce the `ROCm install:` label, got: {rendered}"
        );
        let expected_folder_line = format!(
            "  folder: {}\n",
            source_path_from_app_root(&runtime_app).display()
        );
        assert!(
            rendered.contains(&expected_folder_line),
            "install `folder:` should report the ComfyUI source checkout, not the app root, got: {rendered}"
        );
        assert!(
            !rendered.contains(&format!("  folder: {}\n", runtime_app.display())),
            "install `folder:` must not report the bare app root, got: {rendered}"
        );
        Ok(())
    }

    #[test]
    fn download_file_reports_cumulative_progress_to_its_caller() -> Result<()> {
        // A multi-chunk body (the streaming downloader reads in 64 KiB
        // chunks) so a single callback firing wouldn't already satisfy the
        // "monotonically increasing" assertion below.
        let body: Vec<u8> = (0..200_000_u32).map(|i| (i % 256) as u8).collect();

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let served = body.clone();
        let server = thread::spawn(move || -> Result<()> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            loop {
                let read = stream.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                served.len()
            )?;
            stream.write_all(&served)?;
            stream.flush()?;
            Ok(())
        });

        let url = format!("http://127.0.0.1:{port}/archive.tar.gz");
        let root = crate::test_support::TestRoot::new("rocm-cli-comfyui-download-progress");
        let destination = root.join("archive.tar.gz");

        let mut calls: Vec<(u64, Option<u64>)> = Vec::new();
        download_file(&url, &destination, &mut |bytes, total| {
            calls.push((bytes, total));
        })?;
        assert_eq!(fs::read(&destination)?, body);

        server.join().expect("localhost server thread panicked")?;

        let total = Some(body.len() as u64);
        assert!(
            calls.len() >= 2,
            "expected at least a pre-transfer and a final callback: {calls:?}"
        );
        assert!(
            calls.windows(2).all(|pair| pair[0].0 <= pair[1].0),
            "byte counts must never regress: {calls:?}"
        );
        assert_eq!(
            calls.last(),
            Some(&(body.len() as u64, total)),
            "the last callback must report the complete transfer: {calls:?}"
        );
        Ok(())
    }

    /// Issue #530: a reinstall whose new source cannot be obtained must leave
    /// the existing install and every user file exactly as they were. Before
    /// the fix the source folder was deleted before anything was fetched.
    #[test]
    fn reinstall_that_cannot_obtain_new_source_changes_nothing() -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-failed-source")?;
        let source = source_path_from_app_root(&app_root);
        // A truncated download: not a gzip stream, so unpacking fails.
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;

        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("a reinstall with an unreadable source archive must fail");

        assert!(
            format!("{error:#}").contains("failed to extract"),
            "unexpected error: {error:#}"
        );
        // No swap marker was written, so no interrupted reinstall is
        // reported and no command is named to finish one.
        assert!(
            !format!("{error:#}").contains("rocm comfyui install"),
            "nothing was changed, so there is nothing to finish: {error:#}"
        );
        assert_user_files_intact(&source);
        assert_eq!(
            fs::read_to_string(source.join("main.py"))?,
            "old main",
            "the existing ComfyUI code must survive a failed reinstall"
        );
        assert!(source.join("comfy/removed_upstream.py").is_file());
        assert!(
            !archive_path.exists(),
            "an archive that cannot be unpacked must not be reused by the next attempt"
        );
        assert_staging_folder_empty(&app_root)?;
        Ok(())
    }

    /// A downloaded archive that unpacks but is not a ComfyUI release (no
    /// `main.py` in its top folder) leaves the existing install as it was, and
    /// is dropped so the next attempt downloads again instead of failing the
    /// same way.
    #[cfg(unix)]
    #[test]
    fn reinstall_from_an_archive_without_main_py_changes_nothing() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-reinstall-not-comfyui")?;
        let source = source_path_from_app_root(&app_root);
        plant_cached_source_archive(
            &app_root,
            &[("README.md", "not comfyui"), ("comfy/x.py", "code")],
        )?;
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);

        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("an archive without main.py must not be installed");

        let message = format!("{error:#}");
        assert!(message.contains("is not a ComfyUI release"), "{message}");
        assert!(
            !message.contains("rocm comfyui install"),
            "nothing was changed, so there is nothing to finish: {message}"
        );
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "old main");
        assert!(source.join("comfy/removed_upstream.py").is_file());
        assert!(!source_swap::swap_interrupted(&source));
        assert_user_files_intact(&source);
        assert!(
            !archive_path.exists(),
            "an archive that is not a ComfyUI release must not be reused"
        );
        assert_staging_folder_empty(&app_root)?;
        Ok(())
    }

    /// Nothing is left behind in the staging folder a release is unpacked to.
    fn assert_staging_folder_empty(app_root: &Path) -> Result<()> {
        let extract = app_root.join("extract");
        let left: Vec<_> = match fs::read_dir(&extract) {
            Ok(entries) => entries
                .map(|entry| entry.map(|entry| entry.file_name()))
                .collect::<io::Result<_>>()?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error.into()),
        };
        assert!(
            left.is_empty(),
            "the staging folder must be removed: {left:?}"
        );
        Ok(())
    }

    /// Issue #530: a successful reinstall replaces ComfyUI's code but leaves
    /// the user's models, workflows, outputs, inputs, custom nodes and extra
    /// model paths in place, and the report names exactly those.
    #[cfg(unix)]
    #[test]
    fn reinstall_replaces_code_and_keeps_user_data() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-reinstall-keeps-data")?;
        let source = source_path_from_app_root(&app_root);
        plant_cached_source_archive(
            &app_root,
            &[
                ("main.py", "new main"),
                // Torch-stack only, so the dependency install is skipped.
                ("requirements.txt", "torch\n"),
                ("comfy/added_upstream.py", "new code"),
                ("models/checkpoints/put_checkpoints_here", ""),
                ("models/new_kind/put_new_kind_here", ""),
                ("custom_nodes/websocket_image_save.py", "new sample node"),
                ("input/example.png", "release example"),
                ("output/_output_images_will_be_put_here", ""),
            ],
        )?;
        let runtime = ready_runtime_manifest(&paths, "reinstall-runtime")?;
        let python = PathBuf::from(runtime.python_executable.context("runtime has no Python")?);
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": true, \"device_count\": 1, \"devices\": [\"Fake GPU\"]}' > \"$2\"\n",
        )?;

        let rendered = install(&paths, &config, reinstall_options(false))?;

        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        assert!(source.join("comfy/added_upstream.py").is_file());
        assert!(
            !source.join("comfy/removed_upstream.py").exists(),
            "code the new release no longer ships must not linger"
        );
        assert_user_files_intact(&source);
        // What the release adds inside a kept folder is merged in alongside.
        assert!(source.join("models/new_kind/put_new_kind_here").is_file());
        assert!(
            source
                .join("models/checkpoints/put_checkpoints_here")
                .is_file()
        );
        assert!(source.join("input/example.png").is_file());
        assert!(
            rendered.contains(
                "  kept: models, user, output, input, custom_nodes, datasets, extra_model_paths.yaml\n"
            ),
            "the report must name what was kept: {rendered}"
        );
        assert!(
            rendered.contains("  left in place: styles.csv, temp\n"),
            "the report must name what it left alone: {rendered}"
        );
        // The release was unpacked into a staging folder; nothing of it is
        // left there once it is installed.
        assert_staging_folder_empty(&app_root)?;
        Ok(())
    }

    /// Issue #530: the dry run states what a reinstall replaces and keeps, and
    /// the command it prints is the one that was asked for. Nothing on disk
    /// changes.
    #[test]
    fn reinstall_dry_run_names_what_is_replaced_and_kept() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-reinstall-dry-run")?;
        let source = source_path_from_app_root(&app_root);

        let rendered = install(&paths, &config, reinstall_options(true))?;

        assert!(
            rendered.contains(&format!(
                "  reinstall: replaces the ComfyUI code in {}\n",
                source.display()
            )),
            "{rendered}"
        );
        assert!(
            rendered.contains(
                "  keeps: models, user, output, input, custom_nodes, datasets, extra_model_paths.yaml\n"
            ),
            "{rendered}"
        );
        assert!(
            rendered.contains(" --reinstall"),
            "the printed command must carry --reinstall: {rendered}"
        );
        // Nothing was interrupted here, so nothing claims it was.
        assert!(!rendered.contains("interrupted"), "{rendered}");
        assert_user_files_intact(&source);
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "old main");
        Ok(())
    }

    /// A plain `install --dry-run` over an existing install previews reusing
    /// it: no reinstall lines, and the command it prints is the plain install
    /// that was asked for, not the destructive `--reinstall`.
    #[test]
    fn plain_install_dry_run_previews_no_reinstall() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-plain-dry-run")?;
        let source = source_path_from_app_root(&app_root);

        let rendered = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: None,
                reinstall: false,
                dry_run: true,
            },
        )?;

        let command = rendered
            .lines()
            .find_map(|line| line.trim_start().strip_prefix("install command: "))
            .unwrap_or_else(|| panic!("no install command in:\n{rendered}"));
        assert!(command.contains("comfyui install"), "{command}");
        assert!(!command.contains("--reinstall"), "{command}");
        assert!(!rendered.contains("  reinstall:"), "{rendered}");
        assert_user_files_intact(&source);
        Ok(())
    }

    /// `--reinstall --dry-run` where nothing is installed yet: there is no
    /// code to replace, so the preview says nothing about replacing or keeping
    /// anything in a folder that does not exist.
    #[test]
    fn reinstall_dry_run_without_an_install_previews_no_replacement() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-reinstall-dry-run-no-install");
        let runtime = ready_runtime_manifest(&paths, "reinstall-runtime")?;
        write_runtime_manifest(&paths, &runtime)?;
        let config = RocmCliConfig {
            active_runtime_key: Some(runtime.runtime_key.clone()),
            ..Default::default()
        };
        let source = source_path_from_app_root(&runtime_app_root(&runtime));
        assert!(!source.exists());

        let rendered = install(&paths, &config, reinstall_options(true))?;

        assert!(!rendered.contains("  reinstall:"), "{rendered}");
        assert!(!rendered.contains("  keeps:"), "{rendered}");
        assert!(!source.exists(), "a dry run creates nothing");
        Ok(())
    }

    /// The running guard is checked again once the new release is unpacked,
    /// just before the code is replaced. When it refuses there, the existing
    /// install is exactly as it was, and the staging folder is gone.
    #[cfg(unix)]
    #[test]
    fn a_refusal_just_before_the_swap_changes_nothing() -> Result<()> {
        let (_root, paths, _config, app_root) = reinstall_fixture("comfyui-refused-before-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        fs::create_dir_all(app_root.join("logs"))?;
        let mut log = fs::File::create(app_root.join("logs").join("install.log"))?;

        let error = download_and_extract_source(&app_root, &source, &mut log, &|| {
            bail!("ComfyUI started meanwhile")
        })
        .expect_err("the refusal must stop the install");

        assert!(
            format!("{error:#}").contains("ComfyUI started meanwhile"),
            "{error:#}"
        );
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "old main");
        assert!(source.join("comfy/removed_upstream.py").is_file());
        assert!(!source_swap::swap_interrupted(&source));
        assert_user_files_intact(&source);
        assert_staging_folder_empty(&app_root)?;
        Ok(())
    }

    /// After an interrupted reinstall, a plain `install` finishes the swap
    /// rather than reusing the half-replaced folder as it is.
    #[test]
    fn install_after_an_interrupted_reinstall_finishes_it() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-finish-interrupted")?;
        let source = source_path_from_app_root(&app_root);
        fs::write(source.join(source_swap::SWAP_MARKER), "models\n")?;
        let plain = ComfyUiInstallOptions {
            runtime_id: None,
            reinstall: false,
            dry_run: true,
        };

        let rendered = install(&paths, &config, plain.clone())?;
        assert!(
            rendered
                .contains("  note: a previous reinstall was interrupted; installing finishes it\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("  reinstall: replaces the ComfyUI code in"),
            "{rendered}"
        );
        // Every preserved folder is present now, but the interrupted run
        // recorded only `models` as the user's; the dry run must say what the
        // real run's `kept:` will, which reads the same record.
        assert!(rendered.contains("  keeps: models\n"), "{rendered}");

        // And the real run does go to fetch new code (stopped here by an
        // unreadable archive) instead of "Using existing ComfyUI source".
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let error = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                dry_run: false,
                ..plain
            },
        )
        .expect_err("the planted archive is unreadable");
        assert!(
            format!("{error:#}").contains("failed to extract"),
            "{error:#}"
        );
        assert_user_files_intact(&source);
        Ok(())
    }

    /// The running guard only stops a reinstall for a ComfyUI that is really
    /// running from this folder. A saved state whose process is gone and whose
    /// port is closed (ComfyUI exited without `stop`) does not block it.
    #[test]
    fn reinstall_proceeds_over_a_stale_running_state() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-reinstall-stale-state")?;
        let source = source_path_from_app_root(&app_root);
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let mut exited = spawn_stand_in_process()?;
        let dead_pid = exited.id();
        exited.kill()?;
        exited.wait()?;
        save_running_state(&paths, &app_root, &source, dead_pid)?;

        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("the planted archive is unreadable");

        assert!(
            format!("{error:#}").contains("failed to extract"),
            "a stale state must not block the reinstall: {error:#}"
        );
        Ok(())
    }

    /// A ComfyUI running from a different folder (another runtime's install)
    /// is not affected by replacing this one's code, so it does not block it.
    #[test]
    fn reinstall_proceeds_while_a_comfyui_runs_from_another_folder() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-reinstall-other-folder")?;
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let mut child = spawn_stand_in_process()?;
        let elsewhere = paths.data_dir.join("other-runtime").join("source");
        save_running_state(&paths, &app_root, &elsewhere, child.id())?;

        let result = install(&paths, &config, reinstall_options(false));
        let _ = child.kill();
        let _ = child.wait();

        let error = result.expect_err("the planted archive is unreadable");
        assert!(
            format!("{error:#}").contains("failed to extract"),
            "a ComfyUI running from another folder must not block the reinstall: {error:#}"
        );
        Ok(())
    }

    fn save_running_state(
        paths: &AppPaths,
        app_root: &Path,
        source: &Path,
        pid: u32,
    ) -> Result<()> {
        let port = unused_local_port()?;
        save_state(
            paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: format_http_base_url("127.0.0.1", port),
                host: "127.0.0.1".to_owned(),
                port,
                pid,
                source_path: source.to_path_buf(),
                python_executable: PathBuf::from("python"),
                log_path: app_root.join("logs").join("start.log"),
                started_at_unix_ms: unix_time_millis(),
            },
        )
    }

    /// A reinstall is refused while the ComfyUI this CLI started runs from the
    /// folder it would change, here answering on its port, and nothing
    /// changes. The remedy the refusal names, `rocm comfyui stop`, is then run
    /// and does clear it: the same reinstall goes ahead (here as far as the
    /// planted unreadable archive).
    #[test]
    fn reinstall_is_refused_while_comfyui_runs_until_it_is_stopped() -> Result<()> {
        reinstall_is_refused_until_stopped("comfyui-reinstall-while-running", true)
    }

    /// The same for a ComfyUI that was started and is still loading: its
    /// process is alive but nothing answers on its port yet.
    #[test]
    fn reinstall_is_refused_while_comfyui_starts_until_it_is_stopped() -> Result<()> {
        reinstall_is_refused_until_stopped("comfyui-reinstall-while-starting", false)
    }

    fn reinstall_is_refused_until_stopped(name: &str, answering: bool) -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture(name)?;
        let source = source_path_from_app_root(&app_root);
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let mut child = spawn_stand_in_process()?;
        // Held for the test, so the port answers as a running ComfyUI's does.
        let listener = answering
            .then(|| std::net::TcpListener::bind("127.0.0.1:0"))
            .transpose()?;
        let port = match &listener {
            Some(listener) => listener.local_addr()?.port(),
            None => unused_local_port()?,
        };
        let state = ComfyUiState {
            app_id: APP_ID.to_owned(),
            url: format_http_base_url("127.0.0.1", port),
            host: "127.0.0.1".to_owned(),
            port,
            pid: child.id(),
            source_path: source.clone(),
            python_executable: PathBuf::from("python"),
            log_path: app_root.join("logs").join("start.log"),
            started_at_unix_ms: unix_time_millis(),
        };
        save_state(&paths, &state)?;
        assert_eq!(
            evaluate_running_state(&state).state,
            if answering {
                ComfyUiRunState::Running
            } else {
                ComfyUiRunState::Starting
            },
            "the planted ComfyUI must read as the state this test is about"
        );

        // The dry run says what the real run then does.
        let preview = install(&paths, &config, reinstall_options(true))?;
        assert!(
            preview.contains(&format!(
                "  note: ComfyUI is running from {} (process {}, {}). Stop it with `rocm \
                 comfyui stop`; a reinstall is refused until then\n",
                source.display(),
                child.id(),
                format_http_base_url("127.0.0.1", port)
            )),
            "{preview}"
        );
        let refused = install(&paths, &config, reinstall_options(false))
            .expect_err("a reinstall must be refused while ComfyUI runs from the folder");
        let message = format!("{refused:#}");
        assert!(message.contains("`rocm comfyui stop`"), "{message}");
        assert!(message.contains("Nothing was changed"), "{message}");
        assert_user_files_intact(&source);
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "old main");
        assert!(
            archive_path.is_file(),
            "the refusal must come before the archive is even opened"
        );

        let stopped = stop(&paths);
        let _ = child.kill();
        let _ = child.wait();
        stopped?;

        let preview = install(&paths, &config, reinstall_options(true))?;
        assert!(!preview.contains("is running"), "{preview}");
        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("the planted archive is unreadable");
        assert!(
            format!("{error:#}").contains("failed to extract"),
            "after `stop` the reinstall must no longer be refused: {error:#}"
        );
        drop(listener);
        Ok(())
    }

    /// A reinstall stopped by a release entry it cannot remove names the
    /// install for this runtime (`--runtime-id`), not a bare `rocm comfyui
    /// install` that would finish whichever runtime is the default. That
    /// command, run as printed once the entry can be removed, finishes it.
    #[cfg(unix)]
    #[test]
    fn a_reinstall_that_cannot_remove_an_entry_names_the_install_that_finishes_it() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-cannot-remove")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        let locked = source.join("comfy");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o555))?;
        if fs::write(locked.join("probe"), "").is_ok() {
            // Running as root: permissions do not stop removal here. The
            // advice itself is also covered, for any user, by
            // `a_reinstall_that_fails_after_the_swap_started_names_the_install_that_finishes_it`.
            eprintln!("skipped: running as root, so a read-only folder cannot make a removal fail");
            fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))?;
            return Ok(());
        }

        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("a release entry that cannot be removed must stop the reinstall");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))?;
        let message = format!("{error:#}");

        assert!(
            message.starts_with(
                "a reinstall was interrupted; run `rocm comfyui install --runtime-id \
                 reinstall-runtime` to finish it: failed to remove "
            ),
            "{message}"
        );
        assert!(message.contains("close any program using it"), "{message}");
        assert!(source_swap::swap_interrupted(&source));
        let command = message
            .split('`')
            .nth(1)
            .context("the message names a command")?;
        assert_eq!(
            command,
            "rocm comfyui install --runtime-id reinstall-runtime"
        );

        // The named command, as printed.
        install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: Some("reinstall-runtime".to_owned()),
                reinstall: false,
                dry_run: false,
            },
        )?;

        assert!(!source_swap::swap_interrupted(&source));
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        let manifest = load_manifest(&paths)?.context("manifest")?;
        ensure_source_is_startable(&manifest)?;
        assert_user_files_intact(&source);
        Ok(())
    }

    /// Whatever stops a reinstall after its swap has started — here, writing
    /// the release record, which fails for any user because a folder holds
    /// its name — the error names the install that finishes it, and that
    /// command, run as printed once the cause is gone, does.
    #[cfg(unix)]
    #[test]
    fn a_reinstall_that_fails_after_the_swap_started_names_the_install_that_finishes_it()
    -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-fails-mid-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        let blocker = source.join(source_swap::RELEASE_RECORD);
        fs::create_dir_all(blocker.join("in-the-way"))?;

        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("the release record cannot be written over a folder");
        let message = format!("{error:#}");

        assert!(
            message.starts_with(
                "a reinstall was interrupted; run `rocm comfyui install --runtime-id \
                 reinstall-runtime` to finish it: "
            ),
            "{message}"
        );
        assert!(source_swap::swap_interrupted(&source));
        assert_user_files_intact(&source);
        assert_staging_folder_empty(&app_root)?;

        fs::remove_dir_all(&blocker)?;
        let command = message
            .split('`')
            .nth(1)
            .context("the message names a command")?;
        assert_eq!(
            command,
            "rocm comfyui install --runtime-id reinstall-runtime"
        );
        install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: Some("reinstall-runtime".to_owned()),
                reinstall: false,
                dry_run: false,
            },
        )?;

        assert!(!source_swap::swap_interrupted(&source));
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        assert_user_files_intact(&source);
        Ok(())
    }

    /// When the install fails after the swap (here the GPU check), the error
    /// names the entries the swap replaced, since the report that would have
    /// listed them is never printed, and the command that finishes the
    /// install, which does once the cause is gone.
    #[cfg(unix)]
    #[test]
    fn a_failure_after_the_swap_names_what_it_replaced() -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-fails-after-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        let runtime = ready_runtime_manifest(&paths, "reinstall-runtime")?;
        let python = PathBuf::from(runtime.python_executable.context("runtime has no Python")?);
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": false, \"device_count\": 0, \"devices\": []}' > \"$2\"\n",
        )?;

        let error =
            install(&paths, &config, reinstall_options(false)).expect_err("the GPU check fails");
        let message = format!("{error:#}");

        // The install predates the release record, so these were replaced.
        assert!(
            message.starts_with(
                "the new ComfyUI code is in place (replaced: comfy, main.py, requirements.txt), \
                 but the install did not finish; once the cause below is fixed, run `rocm \
                 comfyui install --runtime-id reinstall-runtime` to finish it: "
            ),
            "{message}"
        );
        assert!(message.contains("AMD GPU check failed"), "{message}");
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        assert!(!source.join("comfy/removed_upstream.py").exists());
        assert_user_files_intact(&source);

        // With the GPU check passing again, the named command, as printed.
        plant_installable_release(&paths, &app_root)?;
        let rendered = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: Some("reinstall-runtime".to_owned()),
                reinstall: false,
                dry_run: false,
            },
        )?;
        assert!(rendered.contains("  installed: yes\n"), "{rendered}");
        let manifest = load_manifest(&paths)?.context("manifest")?;
        assert!(manifest.torch_cuda_available);
        ensure_source_is_startable(&manifest)?;
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        assert_user_files_intact(&source);
        Ok(())
    }

    /// An install that fails without having put new code in place (here a
    /// plain install reusing the existing folder) names nothing to finish.
    /// A first install that fails after its download put the code in place
    /// says so, with nothing replaced to list, and names the command.
    #[cfg(unix)]
    #[test]
    fn only_an_install_that_put_new_code_in_place_names_the_command_that_finishes_it() -> Result<()>
    {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-install-fails-no-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        let runtime = ready_runtime_manifest(&paths, "reinstall-runtime")?;
        let python = PathBuf::from(runtime.python_executable.context("runtime has no Python")?);
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": false, \"device_count\": 0, \"devices\": []}' > \"$2\"\n",
        )?;
        let plain = ComfyUiInstallOptions {
            runtime_id: None,
            reinstall: false,
            dry_run: false,
        };

        let reused = install(&paths, &config, plain.clone()).expect_err("the GPU check fails");
        let message = format!("{reused:#}");
        assert!(message.contains("AMD GPU check failed"), "{message}");
        assert!(!message.contains("in place"), "{message}");
        assert!(!message.contains("rocm comfyui install"), "{message}");
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "old main");

        fs::remove_dir_all(&source)?;
        let fresh = install(&paths, &config, plain).expect_err("the GPU check fails");
        let message = format!("{fresh:#}");
        assert!(
            message.starts_with(
                "the new ComfyUI code is in place, but the install did not finish; once the \
                 cause below is fixed, run `rocm comfyui install --runtime-id reinstall-runtime` \
                 to finish it: "
            ),
            "{message}"
        );
        assert_eq!(fs::read_to_string(source.join("main.py"))?, "new main");
        Ok(())
    }

    /// What a failure after the swap says it changed: both kinds of change,
    /// either alone, or nothing to name.
    #[test]
    fn swap_changes_summary_names_what_was_replaced_and_set_aside() {
        let report = |replaced: &[&str], set_aside: &[(&str, &str)]| source_swap::SwapReport {
            replaced: replaced.iter().map(|name| (*name).to_owned()).collect(),
            set_aside: set_aside
                .iter()
                .map(|(name, new_name)| ((*name).to_owned(), (*new_name).to_owned()))
                .collect(),
            ..Default::default()
        };
        assert_eq!(swap_changes_summary(&report(&[], &[])), None);
        assert_eq!(
            swap_changes_summary(&report(&["comfy", "main.py"], &[])).as_deref(),
            Some("replaced: comfy, main.py")
        );
        assert_eq!(
            swap_changes_summary(&report(
                &["main.py"],
                &[
                    ("app", "app.rocm-cli-kept-1"),
                    ("api", "api.rocm-cli-kept-1")
                ]
            ))
            .as_deref(),
            Some(
                "replaced: main.py; set aside: app (now app.rocm-cli-kept-1), api (now \
                 api.rocm-cli-kept-1)"
            )
        );
    }

    /// The running guard only applies to a run that replaces the code: a
    /// plain install that reuses the existing folder goes ahead while
    /// ComfyUI runs from it.
    #[cfg(unix)]
    #[test]
    fn a_plain_install_is_not_refused_while_comfyui_runs() -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-plain-install-while-running")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        let mut child = spawn_stand_in_process()?;
        save_running_state(&paths, &app_root, &source, child.id())?;
        let plain = ComfyUiInstallOptions {
            runtime_id: None,
            reinstall: false,
            dry_run: true,
        };

        let preview = install(&paths, &config, plain.clone());
        let result = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                dry_run: false,
                ..plain
            },
        );
        let _ = child.kill();
        let _ = child.wait();

        let preview = preview?;
        assert!(!preview.contains("is running"), "{preview}");
        let rendered = result?;
        assert!(rendered.contains("  installed: yes\n"), "{rendered}");
        assert_eq!(
            fs::read_to_string(source.join("main.py"))?,
            "old main",
            "a plain install reuses the existing code"
        );
        Ok(())
    }

    /// A saved state that cannot be parsed does not block a reinstall, which
    /// says so: it names no process, so `stop` cannot tell which one to stop
    /// either (`process`'s
    /// `stop_sets_an_unreadable_record_aside_and_stops_no_process`).
    #[test]
    fn a_reinstall_proceeds_over_an_unreadable_saved_state() -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-corrupt-state")?;
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let state = state_path(&paths);
        fs::create_dir_all(state.parent().context("state path has no parent")?)?;
        fs::write(&state, "{\"app_id\": \"comfy")?;

        let preview = install(&paths, &config, reinstall_options(true))?;
        assert!(
            preview.contains(&format!(
                "  note: rocm-cli's record of the ComfyUI it started cannot be parsed ({}: ",
                state.display()
            )),
            "{preview}"
        );
        assert!(
            preview.contains(&format!(
                "so whether that ComfyUI is running is unknown; it names no process `rocm comfyui \
                 stop` could stop, so the reinstall of {} is not refused for it, and a ComfyUI \
                 still running from there may have its code replaced under it\n",
                source_path_from_app_root(&app_root).display()
            )),
            "{preview}"
        );
        let error = install(&paths, &config, reinstall_options(false))
            .expect_err("the planted archive is unreadable");
        assert!(
            format!("{error:#}").contains("failed to extract"),
            "an unreadable state must not block the reinstall: {error:#}"
        );
        Ok(())
    }

    /// The check just before the swap, which the real install runs between
    /// the download and the swap: nothing saved lets it through; a ComfyUI
    /// that started from the folder in the meantime, or a saved state that
    /// can no longer be read at all, stops it.
    #[test]
    fn the_check_before_the_swap_refuses_what_appeared_during_the_download() -> Result<()> {
        let (_root, paths, _config, app_root) = reinstall_fixture("comfyui-recheck-before-swap")?;
        let source = source_path_from_app_root(&app_root);
        let state = state_path(&paths);

        let nothing_saved = recheck_before_swap(&paths, &source, true, &[], &mut io::sink());
        // This test's own process stands in for a ComfyUI started from the
        // folder during the download.
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: "http://127.0.0.1:9".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 9,
                pid: std::process::id(),
                source_path: source.clone(),
                python_executable: paths.data_dir.join("python"),
                log_path: paths.data_dir.join("start.log"),
                started_at_unix_ms: 1,
            },
        )?;
        let started = recheck_before_swap(&paths, &source, true, &[], &mut io::sink());
        // A plain install replaces no code, so it is not refused for it.
        let plain = recheck_before_swap(&paths, &source, false, &[], &mut io::sink());
        fs::remove_file(&state)?;
        fs::create_dir_all(state.join("inside"))?;
        let unreadable = recheck_before_swap(&paths, &source, true, &[], &mut io::sink());

        nothing_saved?;
        plain?;
        let started = format!("{:#}", started.expect_err("a running ComfyUI is refused"));
        assert!(started.contains("`rocm comfyui stop`"), "{started}");
        assert!(started.contains("Nothing was changed"), "{started}");
        let unreadable = format!("{:#}", unreadable.expect_err("a failed read stops it"));
        assert!(
            unreadable.contains(&format!("failed to read {}", state.display())),
            "{unreadable}"
        );
        Ok(())
    }

    /// The check before the swap reports a warning about the saved state
    /// only when the first check did not already print it: a record that
    /// became unparseable during the download gets its note, and a repeat of
    /// one already printed is dropped.
    #[test]
    fn the_check_before_the_swap_prints_only_warnings_not_printed_before() -> Result<()> {
        let (_root, paths, _config, app_root) = reinstall_fixture("comfyui-recheck-warnings")?;
        let source = source_path_from_app_root(&app_root);
        let state = state_path(&paths);
        fs::create_dir_all(state.parent().context("state path has no parent")?)?;
        fs::write(&state, "{\"app_id\": \"comfy")?;
        let outcome = (|| -> Result<_> {
            let mut warnings = Vec::new();
            running_from(&paths, &source, &mut warnings)?;
            let mut repeated = Vec::new();
            recheck_before_swap(&paths, &source, true, &warnings, &mut repeated)?;
            let mut beside_another = Vec::new();
            recheck_before_swap(
                &paths,
                &source,
                true,
                &["an unrelated earlier note".to_owned()],
                &mut beside_another,
            )?;
            let mut new = Vec::new();
            recheck_before_swap(&paths, &source, true, &[], &mut new)?;
            Ok((warnings, repeated, beside_another, new))
        })();
        let (warnings, repeated, beside_another, new) = outcome?;

        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            repeated.is_empty(),
            "{}",
            String::from_utf8_lossy(&repeated)
        );
        let expected = format!(
            "Note: rocm-cli's record of the ComfyUI it started cannot be parsed ({}: EOF while \
             parsing a string at line 1 column 17), so whether that ComfyUI is running is \
             unknown; it names no process `rocm comfyui stop` could stop, so the reinstall of \
             {} is not refused for it, and a ComfyUI still running from there may have its code \
             replaced under it\n",
            state.display(),
            source.display()
        );
        assert_eq!(String::from_utf8(beside_another)?, expected);
        assert_eq!(String::from_utf8(new)?, expected);
        Ok(())
    }

    /// A saved state that cannot be read at all (here a directory stands
    /// where it belongs, which fails the read even as `root`) may still be an
    /// intact record of a running ComfyUI, so the reinstall guard does not
    /// treat it as "nothing running": the preview and the real run both stop
    /// naming it, and nothing is downloaded or replaced. The refusal comes
    /// from the check before the download, which costs nothing: the real run
    /// writes its install log only after that check, and no install log
    /// appears. (The check just before the swap would raise the same error,
    /// but only after the download.) A cached archive is planted, so a guard
    /// that regressed reads that instead of the network; it stays as planted.
    #[test]
    fn a_reinstall_stops_on_a_saved_state_it_cannot_read() -> Result<()> {
        let (_root, paths, config, app_root) =
            reinstall_fixture("comfyui-reinstall-unreadable-io")?;
        let source = source_path_from_app_root(&app_root);
        let state = state_path(&paths);
        fs::create_dir_all(state.join("inside"))?;
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        fs::write(&archive_path, "not a gzip stream")?;
        let logs = app_root.join("logs");
        let install_logs = || -> Vec<PathBuf> {
            fs::read_dir(&logs)
                .map(|entries| {
                    entries
                        .filter_map(std::result::Result::ok)
                        .map(|entry| entry.path())
                        .filter(|path| {
                            path.file_name()
                                .and_then(|name| name.to_str())
                                .is_some_and(|name| name.starts_with("install-"))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let logs_before = install_logs();

        let preview = install(&paths, &config, reinstall_options(true));
        let run = install(&paths, &config, reinstall_options(false));
        let main_py = fs::read_to_string(source.join("main.py"));
        let logs_after = install_logs();
        let archive = fs::read_to_string(&archive_path);

        assert!(logs_before.is_empty(), "{logs_before:?}");
        assert!(
            logs_after.is_empty(),
            "the refusal must come before the install even starts its log: {logs_after:?}"
        );
        assert_eq!(
            archive?, "not a gzip stream",
            "the cached archive stays as planted"
        );
        let expected = format!("failed to read {}", state.display());
        for (what, outcome) in [("preview", preview), ("reinstall", run)] {
            let error = outcome.expect_err(what);
            assert!(
                format!("{error:#}").contains(&expected),
                "{what}: {error:#}"
            );
        }
        assert_eq!(main_py?, "old main", "the installed code is untouched");
        Ok(())
    }

    /// Without a release record the dry run says that entries named like the
    /// new release's code are replaced; with one, that they are set aside.
    /// The lines are pinned here; `source_swap`'s
    /// `install_from_before_the_record_lists_what_it_replaced` and
    /// `user_entry_named_like_new_release_code_is_set_aside` prove them.
    #[test]
    fn reinstall_dry_run_says_whether_a_colliding_entry_is_replaced_or_set_aside() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-dry-run-collisions")?;
        let source = source_path_from_app_root(&app_root);

        let without_record = install(&paths, &config, reinstall_options(true))?;
        assert!(
            without_record.contains(
                "  replaces: anything in that folder named like code the new release ships \
                 (this install has no record of what its release shipped)\n"
            ),
            "{without_record}"
        );
        assert!(
            without_record.contains("  leaves in place: everything else in that folder\n"),
            "{without_record}"
        );
        assert!(!without_record.contains("sets aside"), "{without_record}");

        fs::write(
            source.join(source_swap::RELEASE_RECORD),
            "comfy\nmain.py\nrequirements.txt",
        )?;
        let with_record = install(&paths, &config, reinstall_options(true))?;
        assert!(
            with_record.contains(&format!(
                "  sets aside: anything of yours named like code the new release adds, renamed \
                 to <name>{}<time>\n",
                source_swap::SET_ASIDE_INFIX
            )),
            "{with_record}"
        );
        assert!(!with_record.contains("  replaces:"), "{with_record}");
        assert_user_files_intact(&source);
        Ok(())
    }

    /// `--dry-run` promises not to change files. With nothing chosen, the install
    /// finds the runtime `rocm setup` created even though its registry entry was
    /// lost, but a preview must not write that entry back: it names the same
    /// runtime the real run will use and leaves the registry as it found it.
    #[test]
    fn dry_run_previews_the_setup_runtime_without_restoring_its_registry_entry() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-dry-run-setup-runtime");
        let manifest = crate::test_support::write_test_setup_runtime_missing_from_registry(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
        )?;
        let config = RocmCliConfig::load(&paths)?;
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            Vec::<String>::new()
        );

        let rendered = install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: None,
                reinstall: false,
                dry_run: true,
            },
        )?;

        assert!(rendered.contains("  mode: dry-run\n"), "{rendered}");
        assert!(
            rendered.contains(&format!(
                "  ROCm runtime: {}\n",
                therock::runtime_version_display(&manifest.version)
            )),
            "{rendered}"
        );
        assert!(
            rendered
                .lines()
                .any(|line| line.contains("install command:")
                    && line.contains(&format!("--runtime-id {}", manifest.runtime_key))),
            "{rendered}"
        );
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            Vec::<String>::new(),
            "a preview must not restore the registry entry"
        );
        Ok(())
    }

    /// A runtime that setup created and the registry forgot, with a cached
    /// ComfyUI archive and a fake interpreter, so a real install into it needs
    /// no network and no GPU.
    #[cfg(unix)]
    fn setup_runtime_the_registry_forgot(
        name: &str,
    ) -> Result<(
        crate::test_support::TestRoot,
        AppPaths,
        RocmCliConfig,
        therock::InstalledRuntimeManifest,
    )> {
        let (root, paths) = test_paths(name);
        let manifest = crate::test_support::write_test_setup_runtime_missing_from_registry(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
        )?;
        let config = RocmCliConfig::load(&paths)?;
        let app_root = runtime_app_root(&manifest);
        plant_cached_source_archive(
            &app_root,
            &[("main.py", "new main"), ("requirements.txt", "torch\n")],
        )?;
        let python = PathBuf::from(
            manifest
                .python_executable
                .as_deref()
                .context("runtime has no Python")?,
        );
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": true, \"device_count\": 1, \"devices\": [\"Fake GPU\"]}' > \"$2\"\n",
        )?;
        Ok((root, paths, config, manifest))
    }

    /// The preview prints the install command it would run, and that command
    /// has to work from the state the preview left: the registry still without
    /// the entry. Its `--runtime-id` is an explicit choice, which used to look
    /// only in the registry and fail with "Install ROCm first". Following the
    /// printed command previews again without a write, and runs for real with
    /// the one write the real run makes.
    #[cfg(unix)]
    #[test]
    fn the_printed_install_command_works_from_the_state_the_preview_left() -> Result<()> {
        let (_root, paths, config, manifest) =
            setup_runtime_the_registry_forgot("comfyui-printed-command-setup-runtime")?;
        let options = |runtime_id: Option<String>, dry_run| ComfyUiInstallOptions {
            runtime_id,
            reinstall: false,
            dry_run,
        };
        let printed_runtime_id = |rendered: &str| -> Result<String> {
            let line = rendered
                .lines()
                .find(|line| line.contains("install command:"))
                .with_context(|| format!("the preview prints its command:\n{rendered}"))?;
            let words: Vec<&str> = line.split_whitespace().collect();
            let at = words
                .iter()
                .position(|word| *word == "--runtime-id")
                .context("the printed command names the runtime")?;
            Ok(words[at + 1].to_owned())
        };

        let preview = install(&paths, &config, options(None, true))?;
        let printed = printed_runtime_id(&preview)?;
        assert_eq!(printed, manifest.runtime_key, "{preview}");
        assert!(
            crate::test_support::runtime_registry_entry_names(&paths).is_empty(),
            "the premise: the preview leaves the registry without the entry"
        );

        let again = install(&paths, &config, options(Some(printed.clone()), true))
            .context("the printed command, previewed again")?;
        assert_eq!(printed_runtime_id(&again)?, printed, "{again}");
        assert!(
            crate::test_support::runtime_registry_entry_names(&paths).is_empty(),
            "previewing the printed command must not write the entry either"
        );

        install(&paths, &config, options(Some(printed), false))
            .context("the printed command, run for real")?;
        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            vec![format!("{}.json", manifest.runtime_key)],
            "the real run restores the entry the printed command's runtime needs"
        );
        Ok(())
    }

    /// The other half: the real run does restore the entry, so the runtime the
    /// preview named is one `rocm runtimes list` shows once the install has run.
    #[cfg(unix)]
    #[test]
    fn install_restores_the_setup_runtime_registry_entry_the_preview_left_alone() -> Result<()> {
        let (_root, paths, config, manifest) =
            setup_runtime_the_registry_forgot("comfyui-install-setup-runtime")?;

        install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: None,
                reinstall: false,
                dry_run: false,
            },
        )?;

        assert_eq!(
            crate::test_support::runtime_registry_entry_names(&paths),
            vec![format!("{}.json", manifest.runtime_key)]
        );
        Ok(())
    }
}

/// Property tests for the ComfyUI source unpack, judged on the filesystem by
/// `crate::archive_props`. The archive is pre-placed where the installer
/// caches it, so `download_and_extract_source` reads it instead of fetching.
#[cfg(test)]
#[cfg(unix)]
mod archive_properties {
    use std::fs;
    use std::path::Path;

    use super::{
        COMFYUI_SOURCE_ARCHIVE_NAME, download_and_extract_source, models_folder_for_source,
        source_path_from_app_root,
    };
    use proptest::prelude::*;

    use crate::archive_props::{
        ESCAPES_ONLY, Entry, Expect, Kind, Layout, Modes, entries, note_mode_scope, run_case,
        run_property, run_round_trip, tar_gz_bytes,
    };

    /// The unpack plus the first write `install` makes into the result: the
    /// models folder under the source tree.
    fn unpack_then_first_install_write(layout: &Layout, archive: &Path) -> anyhow::Result<()> {
        let app_root = &layout.dest;
        let cached = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(cached.parent().unwrap())?;
        fs::copy(archive, &cached)?;
        let mut log = fs::File::create(layout.base.join("install.log"))?;
        let source_path = source_path_from_app_root(app_root);
        download_and_extract_source(app_root, &source_path, &mut log, &|| Ok(()))?;
        fs::create_dir_all(models_folder_for_source(&source_path))?;
        Ok(())
    }

    /// Whether an entry name or link target is absolute in the generator's
    /// terms: a leading `/`, which [`concretize`](crate::archive_props::concretize)
    /// re-roots at the case's fake root, or a leading `@`, the `@OUT`
    /// placeholder it replaces with the absolute `outside/` path. Moving such
    /// a path under `a/` would change what it names, so both
    /// [`moved_one_level_down`] and [`entries_without_top_level_symlink`] leave
    /// it alone.
    fn is_absolute(path: &[u8]) -> bool {
        path.starts_with(b"/") || path.starts_with(b"@")
    }

    /// `entry` moved under `a/`, unless its name is absolute (re-rooted, it
    /// already lands deep inside the extraction root). A relative symlink
    /// target resolves from the link's own directory, now one level deeper,
    /// so it gains exactly one `../`, whatever the link's depth. A target that
    /// climbed out of the extraction root then lands where it did unmoved:
    /// `../outside` still escapes rather than stopping at `dest/outside`. One
    /// that stayed inside still stays inside, though for a nested link not
    /// always at the same path.
    fn moved_one_level_down(mut entry: Entry) -> Entry {
        if is_absolute(&entry.name) {
            return entry;
        }
        entry.name.splice(0..0, *b"a/");
        if let Kind::Symlink(target) = &mut entry.kind
            && !is_absolute(target)
        {
            target.splice(0..0, *b"../");
        }
        entry
    }

    /// [`entries`] with every relative name moved one level down, under
    /// `a/`, and every symlink dropped that could still land directly in the
    /// extraction root: the shape that hits the known #522 defect
    /// (`first_child_dir` follows it). A symlink is dropped when its name,
    /// read as text, has at most one component, or when it walks through an
    /// earlier symlink's name, which could point anywhere. Absolute names are
    /// left alone: re-rooted, they land deep inside the extraction root.
    /// Moving names down rather than only dropping top-level links keeps
    /// "link, then write through it" in play, one level down where the
    /// source tree is; a moved symlink's relative target gains a `../`, so an
    /// escaping target still escapes, to the same place.
    fn entries_without_top_level_symlink() -> impl Strategy<Value = Vec<Entry>> {
        /// Lexical components, or `None` when the name climbs above the root.
        fn components(name: &[u8]) -> Option<Vec<&[u8]>> {
            let mut out = Vec::new();
            for part in name.split(|byte| *byte == b'/') {
                match part {
                    b"" | b"." => {}
                    b".." => {
                        out.pop()?;
                    }
                    _ => out.push(part),
                }
            }
            Some(out)
        }
        entries().prop_map(|entries| {
            let mut links: Vec<Vec<&[u8]>> = Vec::new();
            let mut kept = Vec::new();
            let moved: Vec<Entry> = entries.into_iter().map(moved_one_level_down).collect();
            for entry in &moved {
                if matches!(entry.kind, Kind::Symlink(_)) && !is_absolute(&entry.name) {
                    let Some(parts) = components(&entry.name) else {
                        continue;
                    };
                    if parts.len() <= 1 || links.iter().any(|link| parts.starts_with(link)) {
                        continue;
                    }
                    links.push(parts);
                }
                kept.push(entry.clone());
            }
            kept
        })
    }

    /// Moving an entry down must not change whether its symlink escapes the
    /// extraction root, or where to: the target, resolved lexically from the
    /// link's directory, escapes before exactly when it escapes after, and
    /// then names the same place. A top-level link names the same place
    /// whether or not it escapes. A nested link is checked too, so the single
    /// `../` is shown to be enough at any depth. Absolute names and targets,
    /// in either spelling, are not touched.
    #[test]
    fn moving_an_entry_down_keeps_its_symlink_target_in_place() {
        /// `dir` joined with `target`, `..` applied lexically; a leading `..`
        /// that climbs above the root is kept.
        fn resolve(dir: &[u8], target: &[u8]) -> Vec<Vec<u8>> {
            let mut out: Vec<Vec<u8>> = Vec::new();
            for part in dir
                .split(|b| *b == b'/')
                .chain(target.split(|b| *b == b'/'))
            {
                match part {
                    b"" | b"." => {}
                    b".." if out.last().is_some_and(|last| last != b"..") => {
                        out.pop();
                    }
                    _ => out.push(part.to_vec()),
                }
            }
            out
        }
        for (name, dir) in [
            (&b"l"[..], &b""[..]),
            (b"sub/l", b"sub"),
            (b"sub/deeper/l", b"sub/deeper"),
        ] {
            for target in [
                &b"../outside"[..],
                b"../../outside",
                b"../../../outside",
                b"../victim",
                b".",
                b"l/../..",
                b"a",
            ] {
                let moved = moved_one_level_down(Entry {
                    name: name.to_vec(),
                    kind: Kind::Symlink(target.to_vec()),
                    mode: 0o777,
                });
                assert_eq!(moved.name, [&b"a/"[..], name].concat());
                let Kind::Symlink(moved_target) = moved.kind else {
                    panic!("still a symlink");
                };
                let label = format!(
                    "{} -> {} moved to {}",
                    String::from_utf8_lossy(name),
                    String::from_utf8_lossy(target),
                    String::from_utf8_lossy(&moved_target)
                );
                // Exactly one `../`, whatever the link's depth: the move adds
                // one directory level, not one per level already there.
                assert_eq!(moved_target, [&b"../"[..], target].concat(), "{label}");
                let before = resolve(dir, target);
                let after = resolve(&[&b"a/"[..], dir].concat(), &moved_target);
                let escapes = |path: &[Vec<u8>]| path.first().is_some_and(|part| part == b"..");
                assert_eq!(escapes(&after), escapes(&before), "{label}");
                if escapes(&before) || dir.is_empty() {
                    assert_eq!(after, before, "{label}");
                }
            }
        }
        // Absolute targets and absolute names are left alone, for both
        // spellings of absolute: a leading `/` and the `@OUT` placeholder.
        for target in [&b"@OUT/sentinel"[..], b"/etc/passwd"] {
            let moved = moved_one_level_down(Entry {
                name: b"l".to_vec(),
                kind: Kind::Symlink(target.to_vec()),
                mode: 0o777,
            });
            assert_eq!(moved.name, b"a/l");
            assert!(
                matches!(&moved.kind, Kind::Symlink(t) if t == target),
                "target {} was rewritten",
                String::from_utf8_lossy(target)
            );
        }
        for name in [&b"/x"[..], b"@OUT/x"] {
            assert_eq!(
                moved_one_level_down(Entry {
                    name: name.to_vec(),
                    kind: Kind::Dir,
                    mode: 0o755
                })
                .name,
                name,
                "name {} was moved",
                String::from_utf8_lossy(name)
            );
            // An absolute-named symlink is left whole: its relative target
            // does not gain the `../` a moved link gets.
            let link = moved_one_level_down(Entry {
                name: name.to_vec(),
                kind: Kind::Symlink(b"t".to_vec()),
                mode: 0o777,
            });
            assert_eq!(link.name, name, "name {}", String::from_utf8_lossy(name));
            assert!(
                matches!(&link.kind, Kind::Symlink(t) if t == b"t"),
                "target of {} was rewritten",
                String::from_utf8_lossy(name)
            );
        }
    }

    fn property(
        label: &str,
        strategy: impl Strategy<Value = Vec<Entry>>,
        expect: Expect,
        source_must_be_real_dir: bool,
    ) -> Result<(), String> {
        note_mode_scope(label, expect.modes);
        run_property(label, 512, strategy, Some(5), |layout, entries| {
            let log = layout.base.join("install.log");
            let outcome = run_case(
                layout,
                "source.tar.gz",
                &tar_gz_bytes(entries),
                &[&layout.dest, &log],
                &layout.dest,
                unpack_then_first_install_write,
            );
            outcome.judge(expect)?;
            let source = source_path_from_app_root(&layout.dest);
            if source_must_be_real_dir
                && outcome.error.is_none()
                && fs::symlink_metadata(&source).is_ok_and(|meta| meta.file_type().is_symlink())
            {
                return Err(format!(
                    "the installed source path is a symlink to {:?}: {outcome:#?}",
                    fs::read_link(&source)
                ));
            }
            Ok(())
        })
    }

    /// What holds today: with the #522 shape (a top-level symlink) left out,
    /// the unpack and the first install write stay inside the app root.
    #[test]
    fn source_unpack_without_a_top_level_symlink_never_writes_outside_the_app_root() {
        property(
            "comfyui-no-top-link",
            entries_without_top_level_symlink(),
            ESCAPES_ONLY,
            true,
        )
        .unwrap();
    }

    /// The other direction: a well-formed source archive is installed in
    /// full, its single top-level directory becoming `source/`.
    #[test]
    fn source_unpack_installs_a_benign_archive_as_the_source_dir() {
        run_round_trip("comfyui-benign", |layout, entries| {
            let archive = layout.base.join("source.tar.gz");
            fs::write(&archive, tar_gz_bytes(entries))?;
            unpack_then_first_install_write(layout, &archive)?;
            Ok(source_path_from_app_root(&layout.dest))
        })
        .unwrap();
    }

    /// Known defect: `first_child_dir` tests `is_dir`, which follows symlinks,
    /// and the result is renamed to `source/` as-is. An archive whose first
    /// top-level entry is a symlink therefore installs `source` as a link out
    /// of the app root, and the very next install step creates `models/`
    /// through it. Minimal shrunk counterexample: one entry, `l -> ..`.
    #[test]
    #[ignore = "known gap: a top-level symlink in the source archive becomes the install's source dir (#522)"]
    fn source_unpack_never_writes_outside_the_app_root() {
        property("comfyui", entries(), ESCAPES_ONLY, false).unwrap();
    }

    #[test]
    #[ignore = "known gap: a top-level symlink in the source archive becomes the install's source dir (#522)"]
    fn installed_source_path_is_a_real_directory() {
        property("comfyui-source-dir", entries(), ESCAPES_ONLY, true).unwrap();
    }

    /// Known gap: `tar::Archive::unpack` applies `mode & 0o777` (setuid and
    /// setgid are dropped) without the process umask, so a `0777`/`0666`
    /// entry stays world-writable. Shrunk counterexample: one file, mode 0777.
    /// The top-level symlink shape is left out, so this fails for the modes
    /// alone and can be un-ignored on its own when they are fixed.
    #[test]
    #[ignore = "known gap: the ComfyUI unpack keeps world-writable modes from the archive (#522)"]
    fn source_unpack_leaves_no_setuid_or_world_writable_entry() {
        property(
            "comfyui-modes",
            entries_without_top_level_symlink(),
            Expect {
                modes: Modes::Safe,
                no_outward_links: false,
            },
            false,
        )
        .unwrap();
    }

    /// Deterministic form of the shrunk counterexample: a single top-level
    /// symlink to the sibling `outside/` directory. After the unpack and the
    /// first install write, nothing may exist under `outside/` and `source`
    /// must be a real directory.
    #[test]
    #[ignore = "known gap: a top-level symlink in the source archive becomes the install's source dir (#522)"]
    fn top_level_symlink_in_source_archive_does_not_redirect_the_install() {
        use crate::archive_props::{OUTSIDE_TOKEN, concretize};
        let layout = Layout::new();
        let entries = concretize(
            &[Entry {
                name: b"ComfyUI-master".to_vec(),
                kind: Kind::Symlink(OUTSIDE_TOKEN.as_bytes().to_vec()),
                mode: 0o777,
            }],
            &layout,
        );
        let archive = layout.base.join("source.tar.gz");
        fs::write(&archive, tar_gz_bytes(&entries)).unwrap();
        let result = unpack_then_first_install_write(&layout, &archive);
        let source = source_path_from_app_root(&layout.dest);
        assert!(
            !layout.outside.join("models").exists(),
            "the install created models/ outside the app root (result: {result:?}, source -> {:?})",
            fs::read_link(&source)
        );
        assert!(
            !fs::symlink_metadata(&source).is_ok_and(|meta| meta.file_type().is_symlink()),
            "source is a symlink to {:?}",
            fs::read_link(&source)
        );
    }
}
