// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Examine and engine-inventory rendering: the `rocm examine` report (both
//! its JSON-adjacent text path and its plain-language human report, in a short
//! default form and the full `--verbose` one) and the `rocm engines`/`examine`
//! engine-inventory listing.
//!
//! Relocated from `main.rs` with no behavior change (see
//! `docs/architecture.md`). The `rocm model` catalog renderer used to live
//! here too; it moved to `model_catalog_text.rs`, which this module does not
//! call into.
//!
//! This module owns: the launch-summary/examine text surfaces
//! (`render_launch_summary`, `render_examine_text`,
//! `render_examine_text_with_paths`, `examine_human_report`,
//! `examine_concise_report`, `render_examine_concise`, `examine_summary_lines`,
//! `render_examine_plain_header`, `next_step_line`) and the
//! engine-inventory listing shared by `rocm engines` and `rocm examine`
//! (`write_default_engine_legend`, the `DEFAULT_ENGINE_MARKER` constant,
//! `render_engine_inventory_text_with_paths`, `append_examine_runtime_state`,
//! `append_examine_engine_inventory`, `append_engine_detect_summary`,
//! `friendly_engine_runtime_kind`, `friendly_engine_detect_notes`,
//! `friendly_engine_detect_note_fallback`, `engine_runtime_status_label`,
//! `runtime_status_label_with_extension_check`, `engine_reports_unusable_device`
//! and `runtime_status_label_for`). `DEFAULT_ENGINE_MARKER` is shared by both
//! engine-inventory renderers so the two copies cannot drift apart.
//!
//! Callers: `examine_cmd.rs`'s `examine()`, which the `Command::Examine` arm
//! calls, imports and calls `examine_concise_report` by default and
//! `examine_human_report` for `--verbose`. The full report is the one
//! `render_examine_text*` return: the assistant and the bridge read its keys
//! (`chat/summaries.rs` scrapes `driver_detail`, `detected_gfx_target` and
//! others), so they do not get the short form. `main.rs`'s own
//! `launch_default` calls `render_launch_summary`, re-imported there.
//! `render_examine_text`, `render_examine_text_with_paths` and
//! `render_engine_inventory_text_with_paths` are `pub(crate)`, read from
//! [`chat/mcp_bridge.rs`](../apps/rocm/src/chat/mcp_bridge.rs)'s read-only
//! command runner; `render_engine_inventory_text_with_paths` is also read from
//! [`engines_cmd.rs`](../apps/rocm/src/engines_cmd.rs)'s
//! `render_engine_inventory_text`. `append_examine_runtime_state` is also
//! `pub(crate)`, read only from
//! [`runtimes_cmd.rs`](../apps/rocm/src/runtimes_cmd.rs)'s own test module, so
//! `main.rs`'s re-import of it is itself `#[cfg(test)]`, since it would
//! otherwise be an unused import in a non-test build. `next_step_line` is
//! `pub(crate)` too, called from `examine_cmd.rs`'s `examine()`. Every other
//! item in this list has no caller outside this module and stays private.
//!
//! This module reaches three items that live at the crate root because they
//! have other callers: `engine_inventory()` (the built-in engine list, also
//! read from `update_cmd.rs` and `bridge_snapshot.rs`), `PlatformRuleOut`
//! (which `runtime_status_label_with_extension_check` matches on) and
//! `engine_ruled_out_by_platform` (both defined in `model_fit.rs` and
//! re-imported in `main.rs`) — all reached via `use crate::{...};`.
//!
//! The regression tests for these surfaces live in this module's own
//! `mod tests`, reaching the shared `test_paths` fixture through
//! `crate::tests::` and `write_test_pip_runtime` through
//! `crate::test_support::`. The note the `rocm model --verbose` listing prints
//! for a rule-out engine is tested in `model_catalog_text.rs`, next to the
//! renderer that prints it.

use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::Result;
use rocm_core::{
    AppPaths, ExamineSummary, RocmCliConfig, engine_plugin_dirs, managed_pip_cache_dir,
};
use rocm_engine_protocol::{DetectRequest, DetectResponse, EngineMethod};

use crate::cli_report::write_marked_row;
use crate::engine_ipc::{
    builtin_engine_available, engine_request, resolve_engine_binary_path,
    resolve_engine_binary_path_with_paths,
};
use crate::freeform_planner;
use crate::runtimes_cmd::{
    current_runtime_manifest, default_runtime_id_matches, recover_setup_runtime_registration,
    runtime_keys_text, runtime_usability_status, setup_runtime_paths, toolchain_state_text,
};
use crate::therock;
use crate::{PlatformRuleOut, engine_inventory, engine_ruled_out_by_platform};

pub(crate) fn render_launch_summary(paths: &AppPaths, config: &RocmCliConfig) -> String {
    // User-facing text, so it must agree with what `serve` would pick — the same
    // contradiction `examine` used to show on Instinct.
    let selected_default_engine = config
        .default_engine
        .as_deref()
        .unwrap_or_else(|| freeform_planner::host_default_engine(Some(paths)));
    let mut output = String::new();
    let _ = writeln!(output, "rocm interactive shell");
    let _ = writeln!(output, "  terminal: non-interactive");
    let _ = writeln!(output, "  default engine: {selected_default_engine}");
    let _ = writeln!(
        output,
        "  default runtime: {}",
        config.default_runtime_id.as_deref().unwrap_or("<unset>")
    );
    let _ = writeln!(
        output,
        "  active runtime key: {}",
        config.active_runtime_key.as_deref().unwrap_or("<unset>")
    );
    let _ = writeln!(output, "  config dir: {}", paths.config_dir.display());
    let _ = writeln!(output, "  config file: {}", paths.config_path().display());
    let _ = writeln!(output, "  data dir: {}", paths.data_dir.display());
    let _ = writeln!(output, "  cache dir: {}", paths.cache_dir.display());
    let _ = writeln!(
        output,
        "  note: launch from an interactive terminal to enter the TUI."
    );
    output
}

pub(crate) fn render_examine_text() -> Result<String> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    render_examine_text_with_paths(&paths, &config)
}

pub(crate) fn render_examine_text_with_paths(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<String> {
    Ok(examine_human_report(paths, config)?.0)
}

/// The short report, with the `ExamineSummary` it was built from. Runs the same
/// registry recovery and the same probe as [`examine_human_report`]: only what
/// is printed differs.
pub(crate) fn examine_concise_report(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<(String, ExamineSummary)> {
    recover_setup_runtime_registration(paths, config)?;
    let summary = ExamineSummary::gather()?;
    Ok((render_examine_concise(&summary), summary))
}

/// Build the full human examine report and return it alongside the `ExamineSummary`
/// it was built from, so callers can derive scope/exit-code without re-probing.
pub(crate) fn examine_human_report(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<(String, ExamineSummary)> {
    recover_setup_runtime_registration(paths, config)?;
    let summary = ExamineSummary::gather()?;
    let mut output = render_examine_plain_header(&summary);
    output.push_str(&summary.render_text());
    append_examine_runtime_state(&mut output, paths, config)?;
    // `summary` already carries the Vulkan probe result, so the support level
    // here is the verified one: this is the surface other messages send people
    // to when they want a real answer.
    let gpu_support_level = rocm_core::gpu_support_level_for_examine(&summary);
    append_examine_engine_inventory(
        &mut output,
        paths,
        config,
        &summary.default_engine,
        gpu_support_level,
    );
    Ok((output, summary))
}

/// The three result lines both reports open with: whether a GPU was found, what
/// ROCm installs exist, and the driver state. Indented as the report prints them.
fn examine_summary_lines(summary: &ExamineSummary) -> [String; 3] {
    let gpu = if summary.detected_gfx_target.is_some() {
        "AMD GPU detected"
    } else {
        "AMD GPU not detected yet"
    };
    // This line counted only CLI-managed runtimes, so a machine with ROCm
    // already installed was greeted with "No ROCm installs saved yet" -- read,
    // reasonably, as "nothing is installed". Now that the resolver finds those
    // installs and their versions, say what is actually on the machine, and that
    // a pre-existing install is left alone on purpose rather than missed.
    let managed = match summary.managed_runtime_count {
        0 => None,
        1 => Some("1 ROCm install saved".to_owned()),
        count => Some(format!("{count} ROCm installs saved")),
    };
    // An install the resolver found by path, and the distribution's own package,
    // which has no path to find: either, or both, is on the machine.
    let existing = summary.legacy_rocm.describe_existing(
        |_, version| {
            version.map_or_else(
                || "existing ROCm install found, left unmanaged by design".to_owned(),
                |version| format!("existing ROCm {version} found, left unmanaged by design"),
            )
        },
        |sdk| {
            sdk.version.as_deref().map_or_else(
                || "ROCm installed from the distribution, left unmanaged by design".to_owned(),
                |version| {
                    format!(
                        "ROCm {version} installed from the distribution, left unmanaged by design"
                    )
                },
            )
        },
    );
    let runtime = match (managed, existing) {
        (Some(managed), Some(existing)) => format!("{managed}; {existing}"),
        (Some(managed), None) => managed,
        (None, Some(existing)) => format!("No ROCm installs saved yet; {existing}"),
        (None, None) => "No ROCm installs saved yet".to_owned(),
    };
    [
        format!("  {gpu}"),
        format!("  {runtime}"),
        format!("  Driver: {}", summary.driver.plain_label()),
    ]
}

/// What the full report opens with: the result lines, then the `Details`
/// heading the key:value dump follows.
fn render_examine_plain_header(summary: &ExamineSummary) -> String {
    format!(
        "ROCm setup check\n{}\n\nDetails\n",
        examine_summary_lines(summary).join("\n")
    )
}

/// The short report `rocm examine` prints by default: the result lines, what is
/// missing when the driver is not ready, and whether ROCm can use the GPU, then
/// where the rest is.
///
/// The support sentence is [`ExamineSummary::rocm_support_sentence`], the one
/// the full report prints on its `rocm_support` line, so the two reports cannot
/// make different claims. The driver detail is printed only while the driver is
/// not ready: for a ready one it is a fact about where the driver lives, not
/// something to act on. The footer names the two forms that carry everything
/// else, and `examine_cmd.rs`'s `examine()` appends the WSL note after it, then
/// the [`next_step_line`] that both reports end on.
fn render_examine_concise(summary: &ExamineSummary) -> String {
    let mut output = String::from("ROCm setup check\n");
    for line in examine_summary_lines(summary) {
        output.push_str(&line);
        output.push('\n');
    }
    if !summary.driver.is_ready()
        && let Some(detail) = summary.driver.detail.as_deref()
    {
        let _ = writeln!(output, "    {detail}");
    }
    let _ = writeln!(
        output,
        "  ROCm support: {}",
        summary.rocm_support_sentence()
    );
    output.push_str(
        "\nFull report: `rocm examine --verbose` (machine-readable: `rocm examine --json`)\n",
    );
    output
}

/// The last line both `rocm examine` reports end on, naming the one command that
/// is the next step for this host, in the form `rocm diagnose` closes with
/// (`Next step: run` and the command in backticks, then a full stop). A command
/// that carries the `<model>` placeholder says what goes there. `None` where the
/// support sentence's advice is not a `rocm` command.
///
/// The command is [`ExamineSummary::next_step_command`], derived in `rocm-core`
/// from the same facts as the support sentence printed above it.
pub(crate) fn next_step_line(summary: &ExamineSummary) -> Option<String> {
    summary.next_step_command().map(|command| {
        // `<model>` is a placeholder the user fills in, and pasted as printed it
        // is a shell syntax error, so the line says what goes there and where to
        // find one. `rocm model` lists the recommended models.
        let placeholder_note = if command.contains("<model>") {
            " (`<model>` is a model name; `rocm model` lists recommended ones)"
        } else {
            ""
        };
        format!("Next step: run `{command}`{placeholder_note}.")
    })
}

/// Marker shown beside the engine `serve`/CLI commands default to. Every
/// place that renders this glyph MUST use this constant so the rendered
/// character and the legend text stay in sync.
const DEFAULT_ENGINE_MARKER: &str = "*";

/// Writes the legend line explaining [`DEFAULT_ENGINE_MARKER`]. Shared by both
/// engine-inventory renderers so the two copies cannot drift apart; their rows
/// share [`write_marked_row`] for the same reason.
fn write_default_engine_legend(output: &mut String) {
    let _ = writeln!(output, "  legend: {DEFAULT_ENGINE_MARKER} = default engine");
}

pub(crate) fn render_engine_inventory_text_with_paths(paths: Option<&AppPaths>) -> String {
    // Mark the engine this GPU actually serves on as primary. Using the platform
    // constant put the `*` on Lemonade even on Instinct, where `serve` picks vLLM.
    let host_gpu = rocm_core::detect_host_gpu_summary(paths);
    render_engine_inventory_text_for_host(
        paths,
        rocm_core::default_engine_for_host(&host_gpu),
        // No Vulkan probe on this listing path, for the reason given on
        // `host_gpu_support_level`: `rocm engines` is cheap by design, and
        // `rocm examine` is where the verified answer lives.
        rocm_core::gpu_support_level_for_host_gpu(&host_gpu, rocm_core::VulkanStatus::Unknown),
    )
}

/// `rocm engines` for a host whose preferred engine and GPU support level the
/// caller has already probed.
///
/// Split from [`render_engine_inventory_text_with_paths`] for the same reason
/// [`append_examine_engine_inventory`] takes both as parameters: the host probe
/// reads real sysfs, so a test cannot otherwise reach the Vulkan-only branch -
/// no CI runner has a GPU that is detected *and* confirmed to have no ROCm
/// build. Both values come from one `detect_host_gpu_summary` call above, so
/// the marker and the note still cannot disagree about the same host.
fn render_engine_inventory_text_for_host(
    paths: Option<&AppPaths>,
    host_default_engine: &str,
    gpu_support_level: rocm_core::GpuSupportLevel,
) -> String {
    // A configured `default_engine` still wins over the host preference, mirroring
    // `select_serve_engine` (and `append_examine_engine_inventory`). Without this,
    // the legend could mark an engine `serve` will not actually default to.
    let configured_default_engine = paths.and_then(|paths| {
        RocmCliConfig::load(paths)
            .ok()
            .and_then(|config| config.default_engine)
    });
    // Mirrors `select_serve_engine`'s guard: a blank configured value must not
    // out-rank the host preference, or the marker would land on an engine name
    // that is empty rather than falling back.
    let default_engine = configured_default_engine
        .as_deref()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(host_default_engine);
    // A configured default naming an external plugin (or a stale/typo'd name)
    // won't appear in `engine_inventory()`'s built-ins list below — printing
    // the legend in that case would explain a marker that lands on zero rows.
    let any_marked = engine_inventory()
        .iter()
        .any(|(name, _)| *name == default_engine);
    let mut output = String::new();
    let _ = writeln!(output, "Local model engines");
    let _ = writeln!(
        output,
        "  Built-in engines are included with rocm-cli. External plugins are optional."
    );
    let _ = writeln!(output, "{}", gpu_execution_line(gpu_support_level));
    if let Some(paths) = paths {
        let _ = writeln!(output, "  Plugin folders:");
        for (index, path) in engine_plugin_dirs(paths).iter().enumerate() {
            let note = if index == 0 { "primary" } else { "legacy" };
            let _ = writeln!(output, "    {}. {} ({note})", index + 1, path.display());
        }
    } else {
        let _ = writeln!(output, "  Plugin folders: not checked");
    }
    if any_marked {
        write_default_engine_legend(&mut output);
    }
    for (name, note) in engine_inventory() {
        let marker = (*name == default_engine).then_some(DEFAULT_ENGINE_MARKER);
        let note =
            engine_inventory_note(name, note, gpu_support_level, InventorySurface::Standalone);
        write_marked_row(&mut output, "", marker, format_args!("{name:10} {note}"));
        append_engine_detect_summary(&mut output, name, paths);
    }
    let _ = writeln!(
        output,
        "  protocol: {}",
        rocm_engine_protocol::ENGINE_PROTOCOL_VERSION
    );
    output
}

/// The `rocm engines` banner stating what these engines will and will not run
/// on, for a host at `level`.
///
/// This line used to be the constant `"  ROCm GPU execution is required."`,
/// printed a few rows above the per-engine notes. That was consistent while
/// lemonade's note was the same static ROCm-only sentence, and stopped being
/// consistent the moment [`crate::engine_inventory_note`] made that note
/// host-aware: on a `VulkanOnly` host the banner asserted ROCm was required
/// directly above a row saying this GPU has no ROCm support — reinstating, on
/// the same screen, the stale claim ROCMAI-550 exists to remove.
///
/// What is actually invariant across every level is the *refusal*, not the
/// backend: rocm-cli serves on a GPU and never silently falls back to CPU, and
/// Vulkan is one of the GPU paths it serves on rather than a fallback from
/// one. So "GPU execution is required" is said at every level and the ROCm
/// half is said only where the classifier establishes it. `Unknown` drops it
/// too, and that is the point of preferring this over a `VulkanOnly`-only
/// special case: "ROCm is required" on a host whose support level is unknown
/// is the same unfounded claim, just on the hosts the CLI knows least about.
/// `Unknown` does not re-name `rocm examine` either — lemonade's own row
/// already does, two lines below.
///
/// Matched exhaustively, like the notes it has to agree with, so a sixth
/// support level is a compile error here instead of silently inheriting a
/// claim about ROCm. That is not hypothetical: this function arrived with
/// three variants and the Vulkan probe added two more, and the compile error
/// is what forced the decision below rather than letting either new level
/// fall through to a sentence about a backend nothing had established.
const fn gpu_execution_line(level: rocm_core::GpuSupportLevel) -> &'static str {
    match level {
        rocm_core::GpuSupportLevel::RocmHip => "  ROCm GPU execution is required.",
        rocm_core::GpuSupportLevel::VulkanOnly => {
            "  GPU execution is required; on this GPU that is the Vulkan backend, not ROCm."
        }
        // The three levels that establish no usable backend share one
        // sentence, because the banner's job is to state the refusal and all
        // three refuse identically. What differs between them is *why*, and
        // that is the per-engine row's job two lines below — lemonade's note
        // already distinguishes "could not be determined" from "no Vulkan
        // driver was found", and repeating a weaker version of it up here
        // would only risk the two drifting apart.
        //
        // Neither new level may borrow the `RocmHip` arm. `NoGpuBackend` is a
        // host the catalog confirmed has no ROCm build and the probe
        // confirmed has no Vulkan driver; `VulkanUnconfirmed` has the same
        // confirmed absence of a ROCm build with the Vulkan half still open.
        // On both, "ROCm GPU execution is required" is precisely the stale
        // claim this stack exists to delete — stated directly above a row
        // saying this GPU has no ROCm/HIP support.
        //
        // The other half is kept rather than softened: on `NoGpuBackend` it is
        // tempting to read "no backend can run here" as licence to mention the
        // CPU, but rocm-cli refuses CPU execution at every level and Vulkan
        // counts as a GPU path rather than a fallback from one. The sentence
        // that is true on all three is that a GPU is required and the CPU is
        // not an alternative, which is what it says.
        rocm_core::GpuSupportLevel::VulkanUnconfirmed
        | rocm_core::GpuSupportLevel::NoGpuBackend
        | rocm_core::GpuSupportLevel::Unknown => {
            "  GPU execution is required; CPU execution is not supported."
        }
    }
}

pub(crate) fn append_examine_runtime_state(
    output: &mut String,
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<()> {
    let manifests = therock::load_runtime_manifests(paths)?;
    let active = current_runtime_manifest(config, &manifests);
    let default_runtime_matches = default_runtime_id_matches(config, &manifests);
    let ambiguous_default_keys =
        if config.active_runtime_key.is_none() && default_runtime_matches.len() > 1 {
            Some(runtime_keys_text(&default_runtime_matches))
        } else {
            None
        };
    let _ = writeln!(output, "runtime_state:");
    let _ = writeln!(
        output,
        "  active_runtime_id: {}",
        config.default_runtime_id.as_deref().unwrap_or("<unset>")
    );
    let _ = writeln!(
        output,
        "  active_runtime_key: {}",
        config.active_runtime_key.as_deref().unwrap_or("<unset>")
    );
    let _ = writeln!(
        output,
        "  previous_runtime_key: {}",
        config.previous_runtime_key.as_deref().unwrap_or("<unset>")
    );
    let active_status = match active {
        Some(manifest) => runtime_usability_status(manifest),
        None if ambiguous_default_keys.is_some() => "ambiguous_runtime_id".to_owned(),
        None if config.active_runtime_key.is_some() || config.default_runtime_id.is_some() => {
            "missing_manifest".to_owned()
        }
        None => "unset".to_owned(),
    };
    let _ = writeln!(output, "  active_runtime_status: {active_status}");
    if let Some(keys) = ambiguous_default_keys {
        let _ = writeln!(output, "  active_runtime_matches: {keys}");
        let _ = writeln!(
            output,
            "  active_runtime_action: rocm runtimes activate <runtime_key>"
        );
    }
    if let Some(manifest) = active {
        let _ = writeln!(
            output,
            "  active_runtime_root: {}",
            manifest.install_root.display()
        );
        let pip_cache_dir = manifest
            .pip_cache_dir
            .clone()
            .unwrap_or_else(|| managed_pip_cache_dir(&manifest.install_root));
        let _ = writeln!(
            output,
            "  active_runtime_pip_cache_dir: {}",
            pip_cache_dir.display()
        );
        let _ = writeln!(
            output,
            "  active_runtime_version: {}",
            therock::runtime_version_display(&manifest.version)
        );
        let _ = writeln!(output, "  active_runtime_family: {}", manifest.family);
        // The same fact `rocm runtimes list` reports as `toolchain=`, for the
        // one runtime that is actually in use. `examine` is where a user looks
        // when a build fails on a missing `hipcc`, and without this line the
        // command that exists to answer "what is my ROCm state" could not say
        // whether the active runtime has a compiler at all.
        let _ = writeln!(
            output,
            "  active_runtime_toolchain: {}",
            toolchain_state_text(manifest.includes_devel())
        );
        let mode = if manifest.read_only {
            "read-only"
        } else {
            "managed"
        };
        let _ = writeln!(output, "  active_runtime_mode: {mode}");
        // Where the active runtime came from, from the same fields and in the
        // same words as the `provenance:` line `rocm runtimes list` prints for
        // it, so the two commands cannot describe one runtime differently.
        for (name, value) in manifest.provenance().fields() {
            let _ = writeln!(output, "  active_runtime_{name}: {value}");
        }
    }
    if let Some((setup_root, pip_cache_dir)) = setup_runtime_paths(config) {
        let _ = writeln!(output, "  setup_runtime_root: {}", setup_root.display());
        let _ = writeln!(
            output,
            "  setup_runtime_pip_cache_dir: {}",
            pip_cache_dir.display()
        );
    }
    let keys = if manifests.is_empty() {
        "<none>".to_owned()
    } else {
        manifests
            .iter()
            .map(|manifest| manifest.runtime_key.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(output, "  registered_runtime_keys: {keys}");
    Ok(())
}

/// `host_default_engine` is the engine this GPU serves on, already resolved by
/// the caller from the `ExamineSummary` it holds — passed in rather than
/// re-probed so the two halves of one `rocm examine` run cannot disagree.
fn append_examine_engine_inventory(
    output: &mut String,
    paths: &AppPaths,
    config: &RocmCliConfig,
    host_default_engine: &str,
    gpu_support_level: rocm_core::GpuSupportLevel,
) {
    // Mirrors `select_serve_engine`'s guard: a blank configured value must not
    // out-rank the host preference, or `effective_default` below would become
    // an engine name that is empty rather than falling back.
    let configured_default = config
        .default_engine
        .as_deref()
        .filter(|value| !value.trim().is_empty());
    // A configured value still wins, mirroring `select_serve_engine`. Only the
    // fallback becomes GPU-aware: it used to be the platform constant, which
    // reported Lemonade on Instinct where serve picks vLLM.
    let effective_default = configured_default.unwrap_or(host_default_engine);
    // A configured default naming an external plugin (or a stale/typo'd name)
    // won't appear in `engine_inventory()`'s built-ins list below — printing
    // the legend in that case would explain a marker that lands on zero rows.
    let any_marked = engine_inventory()
        .iter()
        .any(|(name, _)| *name == effective_default);
    let _ = writeln!(output, "engine_inventory:");
    // Unchanged on purpose: this line means "what the user configured", so an
    // unset value must keep reading as unset rather than borrowing the host default.
    let _ = writeln!(
        output,
        "  configured_default_engine: {}",
        configured_default.unwrap_or("<platform default>")
    );
    let _ = writeln!(output, "  effective_default_engine: {effective_default}");
    // Say so when a configured engine is holding this host off the one its GPU
    // would pick. Installs provisioned before the installer stopped seeding
    // `default_engine` still carry `lemonade` on disk, and nothing distinguishes
    // that seed from a deliberate choice -- so point at the fix rather than
    // rewriting a file the user owns on a guess. This also catches a genuinely
    // stale choice made by hand, which no migration would have covered.
    if let Some(configured) = configured_default
        && configured != host_default_engine
    {
        let _ = writeln!(
            output,
            "  configured_default_note: overrides this host's {host_default_engine} preference; run `rocm config clear-default-engine` to follow the host"
        );
    }
    let _ = writeln!(
        output,
        "  plugin_policy: first-party engines are built in; external data-dir plugins are optional overrides"
    );
    let _ = writeln!(
        output,
        "  external_plugin_policy: optional overrides only; no fallback engine is selected automatically"
    );
    let _ = writeln!(
        output,
        "  plugin_dirs: {}",
        engine_plugin_dirs(paths)
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    if any_marked {
        write_default_engine_legend(output);
    }
    for (engine, note) in engine_inventory() {
        let marker = (*engine == effective_default).then_some(DEFAULT_ENGINE_MARKER);
        let adapter = if builtin_engine_available(engine) {
            "built_in".to_owned()
        } else {
            match resolve_engine_binary_path_with_paths(engine, paths) {
                Ok(path) => format!("external path={}", path.display()),
                Err(error) => format!("missing reason={error}"),
            }
        };
        let runtime_pref = config
            .engine_config(engine)
            .and_then(|entry| {
                entry
                    .preferred_runtime_id
                    .as_deref()
                    .or(entry.preferred_env_id.as_deref())
                    .or(entry.last_installed_runtime_id.as_deref())
                    .or(entry.last_installed_env_id.as_deref())
            })
            .unwrap_or("<unset>");
        let note = engine_inventory_note(
            engine,
            note,
            gpu_support_level,
            InventorySurface::ExamineReport,
        );
        write_marked_row(
            output,
            "  ",
            marker,
            format_args!("{engine} adapter={adapter} runtime_pref={runtime_pref} note={note}"),
        );
    }
}

fn append_engine_detect_summary(output: &mut String, engine: &str, paths: Option<&AppPaths>) {
    let engine_binary = if builtin_engine_available(engine) {
        Ok(PathBuf::new())
    } else {
        match paths {
            Some(paths) => resolve_engine_binary_path_with_paths(engine, paths),
            None => resolve_engine_binary_path(engine),
        }
    };
    let binary_status = if builtin_engine_available(engine) {
        "adapter: built-in".to_owned()
    } else {
        match &engine_binary {
            Ok(_) => "adapter: available".to_owned(),
            Err(_) => "adapter: not found".to_owned(),
        }
    };
    let _ = writeln!(output, "    {binary_status}");

    let Ok(detect) = engine_request::<_, DetectResponse>(
        paths,
        engine,
        EngineMethod::Detect,
        &DetectRequest {
            runtime_id: None,
            device_filter: None,
        },
    ) else {
        return;
    };

    let _ = writeln!(
        output,
        "    runtime: {}",
        engine_runtime_status_label(engine, &detect)
    );
    if let Some(kind) = detect.runtime_kind.as_deref() {
        let _ = writeln!(
            output,
            "    runtime kind: {}",
            friendly_engine_runtime_kind(kind)
        );
    }
    if detect.runtime_executable.is_some() {
        let _ = writeln!(output, "    runtime executable: available");
    }
    if let Some(note) = friendly_engine_detect_notes(engine, &detect.notes) {
        let _ = writeln!(output, "    note: {note}");
    }
}

fn friendly_engine_runtime_kind(kind: &str) -> String {
    kind.replace('_', " ")
}

fn friendly_engine_detect_notes(engine: &str, notes: &[String]) -> Option<String> {
    if notes.is_empty() {
        return None;
    }
    let combined = notes.join("; ");
    let lower = combined.to_ascii_lowercase();
    if engine.eq_ignore_ascii_case("lemonade") {
        if lower.contains("not installed") || lower.contains("not found") {
            return Some("Lemonade is not installed yet.".to_owned());
        }
        if lower.contains("lemonade embeddable")
            || lower.contains("llamacpp:rocm")
            || lower.contains("configured")
        {
            return Some("Lemonade is ready on your AMD GPU.".to_owned());
        }
    }
    if engine.eq_ignore_ascii_case("vllm")
        && (lower.contains("not installed") || lower.contains("command was not found"))
    {
        return Some("vLLM is not installed in a Linux/WSL ROCm Python environment.".to_owned());
    }
    if rocm_core::runtime_is_windows()
        && (lower.contains("unsupported_native_windows")
            || lower.contains("native windows")
            || lower.contains("linux/wsl")
            || lower.contains("wsl/linux"))
    {
        return Some(format!("{engine} is available from WSL/Linux on Windows."));
    }
    Some(friendly_engine_detect_note_fallback(&combined))
}

fn friendly_engine_detect_note_fallback(note: &str) -> String {
    let lower = note.to_ascii_lowercase();
    if rocm_core::runtime_is_windows()
        && (lower.contains("unsupported_native_windows")
            || lower.contains("native windows")
            || lower.contains("linux/wsl")
            || lower.contains("wsl/linux"))
    {
        return "This engine is available from WSL/Linux on Windows.".to_owned();
    }
    note.to_owned()
}

/// The `runtime:` label `rocm engines list` prints for an engine.
///
/// `unsupported_native_windows` comes from `engine_ruled_out_by_platform`, the
/// same decision `rocm serve` and `rocm engines install` refuse on
/// (`ensure_engine_allowed_on_platform`), so the inventory cannot call an
/// engine unsupported while those commands go ahead with it, or the reverse.
/// An installed vLLM whose detect reports an unusable device (its compiled
/// extensions do not import) is labelled `installed, not usable`, not `ready`.
fn engine_runtime_status_label(engine: &str, detect: &DetectResponse) -> &'static str {
    runtime_status_label_with_extension_check(engine, detect, engine_ruled_out_by_platform(engine))
}

/// [`engine_runtime_status_label`] with the platform decision passed in, so the
/// platform clause of the `installed, not usable` branch runs on any host.
fn runtime_status_label_with_extension_check(
    engine: &str,
    detect: &DetectResponse,
    ruled_out: PlatformRuleOut,
) -> &'static str {
    if detect.installed
        && engine.eq_ignore_ascii_case("vllm")
        && ruled_out != PlatformRuleOut::NativeWindowsVllm
        && engine_reports_unusable_device(detect)
    {
        "installed, not usable"
    } else {
        runtime_status_label_for(detect.installed, ruled_out)
    }
}

/// An installed vLLM whose own detect says a device is unavailable and gives a
/// reason. vLLM's detect reports an unavailable device only when its compiled
/// extensions do not import (or on native Windows, which the caller rules out
/// first), so this reads that as "installed but not usable" rather than `ready`,
/// which would send the user to a serve that is certain to fail.
fn engine_reports_unusable_device(detect: &DetectResponse) -> bool {
    detect
        .available_devices
        .iter()
        .any(|device| !device.available && device.reason.is_some())
}

/// The installed / native-Windows / not-found labels, with the platform
/// decision passed in rather than re-derived, so every platform branch is
/// unit-testable on any host (the same seam as `unsupported_here_for` and
/// `platform_refusal`). The vLLM extension branch sits one level up, in
/// [`runtime_status_label_with_extension_check`].
fn runtime_status_label_for(installed: bool, ruled_out: PlatformRuleOut) -> &'static str {
    if installed {
        "ready"
    } else if ruled_out == PlatformRuleOut::NativeWindowsVllm {
        "unsupported_native_windows"
    } else {
        "not found"
    }
}

/// The inventory note to print for `engine`, given the row `catalog_note` the
/// static catalogue carries for it and what this host actually supports.
///
/// The one place the lemonade substitution lives. All three host-aware
/// inventory renderers — [`render_engine_inventory_text_for_host`]
/// (`rocm engines`), [`append_examine_engine_inventory`] (`rocm examine`) and
/// [`builtin_codex_bridge_engine_inventory`] (the codex bridge and its
/// `engines` MCP tool) — route their note through this, so the three cannot
/// drift into disagreeing about the same host. Tests exercise the renderers
/// rather than this function: asserting on it directly would only restate the
/// condition below instead of proving a surface prints it.
pub(crate) fn engine_inventory_note(
    engine: &str,
    catalog_note: &'static str,
    gpu_support_level: rocm_core::GpuSupportLevel,
    surface: InventorySurface,
) -> &'static str {
    if engine == "lemonade" {
        lemonade_engine_note(gpu_support_level, surface)
    } else {
        catalog_note
    }
}

/// Which surface is rendering an engine-inventory note.
///
/// Exists for exactly one clause. The `Unknown` note sends the reader to
/// `rocm examine` for this host's support level, which is right from
/// `rocm engines` and from the bridge's `engines` tool — and circular inside
/// `rocm examine`'s own report, where it lands a few lines under the
/// `rocm_support:` line that already answers it. Every other arm is identical
/// across surfaces, so the three still cannot disagree about what a host *is*;
/// they differ only in where they send the reader next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum InventorySurface {
    /// `rocm engines`, and the codex bridge's `engines` MCP tool.
    Standalone,
    /// The engine inventory printed inside `rocm examine`'s own report.
    ExamineReport,
}

/// The lemonade engine note shown in `rocm examine`, `rocm engines` and the
/// codex-bridge engine inventory, adjusted for whether this host's detected GPU
/// can actually use the ROCm llama.cpp backend.
///
/// All three of those have a live `GpuSupportLevel` in scope. The two places
/// that still print the note statically — the dashboard TUI's engine-manager
/// pane and `rocmd`'s own `rocmd_engine_inventory` in
/// `apps/rocmd/src/host_snapshot.rs` — keep the
/// unconditional ROCm wording, and that is deliberate rather than an oversight:
/// the TUI pane renders a hard-coded descriptive list with no probe behind it,
/// and `rocmd` is the daemon answering for whichever host a client asks about,
/// not necessarily the one it runs on. Both are their own change if they ever
/// need to be host-aware.
///
/// The match is exhaustive rather than a catch-all on purpose. `Unknown` is
/// "no GPU detected yet, or a gfx target this catalog does not recognize", and
/// folding it into the ROCm arm reproduced the exact bug ROCMAI-550 exists to
/// fix - asserting ROCm support on a host where nothing establishes it, just
/// on the hosts where the CLI knows least. It does not get the Vulkan wording
/// either: that is a confirmed absence, and a detection gap is not one. So it
/// claims no backend and names the command that can answer. A new
/// `GpuSupportLevel` variant now has to be classified here rather than
/// silently inheriting the ROCm claim.
///
/// What the `Unknown` arm promises is bounded by what the named command
/// delivers. It used to say `rocm examine` would show "which llama.cpp backend
/// this GPU uses", and examine showed no such thing — it printed a
/// `rocm_support` line only for `VulkanOnly`, so on exactly the hosts that got
/// this note it printed nothing at all. `ExamineSummary::rocm_support_line`
/// now answers for every level, and this says what that answer is: the support
/// level, not the backend. The backend is settled by launching one, which that
/// line in turn points at.
const fn lemonade_engine_note(
    level: rocm_core::GpuSupportLevel,
    surface: InventorySurface,
) -> &'static str {
    match level {
        rocm_core::GpuSupportLevel::VulkanOnly => {
            "default embedded Lemonade server; this GPU has no ROCm/HIP support, so it runs on the Vulkan llama.cpp backend"
        }
        rocm_core::GpuSupportLevel::RocmHip => {
            "default embedded Lemonade server with ROCm llama.cpp backend"
        }
        // Looked at and inconclusive. Says the same "no ROCm/HIP" fact as the
        // arm below, but stops short of its claim about Vulkan, because
        // nothing here established it either way.
        //
        // Reached by every caller that passes a real `VulkanStatus`, which is
        // `rocm examine` *and* `build_codex_bridge_snapshot` (the
        // `InternalBridgeSnapshot` command and the MCP `bridge_snapshot` tool),
        // which builds the level from `examine.vulkan_status()` rather than the
        // cheap `host_gpu_support_level`. The MCP `engines` tool is deliberately
        // NOT in that list: it goes through `host_gpu_support_level`, which
        // always passes `VulkanStatus::Unknown`, so it can never land on these
        // two arms.
        //
        // So the advice here cannot be "run `rocm examine`": this very note is
        // rendered *inside* that command's own output, through
        // `examine_human_report` -> `append_examine_engine_inventory`, and
        // would tell its reader to run the command they were already reading.
        // This arm names the thing that would actually settle the question
        // instead, which is why it needs no [`InventorySurface`] split the way
        // the `Unknown` arm below does.
        //
        // The claim and the next step are `rocm_core`'s
        // `VULKAN_UNCONFIRMED_CLAIM` and `VULKAN_UNCONFIRMED_NEXT_STEP`,
        // spelled out here only because this is a `const fn` returning a
        // `&'static str` and a constant cannot be interpolated into one.
        // `the_lemonade_note_and_the_support_line_make_the_same_unconfirmed_claim`
        // holds the two in step; both strings appear in the *same* `rocm
        // examine` report, a few lines apart, so a divergence is visible to the
        // user immediately.
        //
        // In particular this must not say "install a Vulkan driver"
        // unconditionally: a working Windows Adrenalin machine lands in this
        // level, since the Khronos key it reads is legacy there. Nor "install
        // `vulkaninfo`": on a driverless Linux host that tool is already
        // installed, prints "Found no drivers!" and exits 1, which is another
        // of the shapes that lands here.
        rocm_core::GpuSupportLevel::VulkanUnconfirmed => {
            "default embedded Lemonade server; this GPU has no ROCm/HIP support, and whether a \
             Vulkan driver is present could not be determined here - run `vulkaninfo` yourself \
             to see what it reports, and install a Vulkan driver (Mesa RADV on Linux, the AMD \
             display driver on Windows) if it finds none"
        }
        rocm_core::GpuSupportLevel::NoGpuBackend => {
            "default embedded Lemonade server; this GPU has no ROCm/HIP support and no Vulkan driver was found, so no GPU backend can run here"
        }
        // The only remaining arm that names a next step, and so the only one
        // that can be circular. The arms above answer it by naming `vulkaninfo`
        // instead; this one has no such substitute, so it varies by surface.
        // See [`InventorySurface`].
        rocm_core::GpuSupportLevel::Unknown => match surface {
            InventorySurface::Standalone => {
                "default embedded Lemonade server; run `rocm examine` for this host's GPU support level, which says how to find the backend"
            }
            InventorySurface::ExamineReport => {
                "default embedded Lemonade server; the `rocm_support` line above gives this host's GPU support level and how to find the backend"
            }
        },
    }
}

/// This host's GPU support level from the cheap host probe, for the call sites
/// that need it without gathering a whole [`ExamineSummary`].
///
/// The same two inputs `rocm examine` derives it from, read through
/// `detect_host_gpu_summary` rather than the full examine gather — exactly what
/// `render_engine_inventory_text_with_paths` (i.e. `rocm engines`) already does.
///
/// **The Vulkan probe is deliberately not run here**, so this stays the cheap
/// probe its callers chose it for: the probe spawns `vulkaninfo` on Linux and
/// PowerShell on Windows, and `rocm engines` is a listing command that would
/// pay that on every invocation. Passing [`VulkanStatus::Unknown`] keeps these
/// surfaces answering exactly as they did before this probe existed — a
/// Vulkan-capable-by-the-table host still reads `VulkanOnly` — while `rocm
/// examine`, which already gathers the probe, is the surface that can tell a
/// host with a Vulkan driver from one without. That split is why
/// `lemonade_engine_note` sends the user to `rocm examine` for a real answer.
pub(crate) fn host_gpu_support_level(paths: Option<&AppPaths>) -> rocm_core::GpuSupportLevel {
    rocm_core::gpu_support_level_for_host_gpu(
        &rocm_core::detect_host_gpu_summary(paths),
        rocm_core::VulkanStatus::Unknown,
    )
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    /// The lemonade note and `rocm examine`'s `rocm_support` line both render
    /// `VulkanUnconfirmed`, and both appear in the same `rocm examine` report a
    /// few lines apart. They must make the same claim about the host and offer
    /// the same next step, so both are held against the constants `rocm-core`
    /// defines; this note spells them out only because a `const fn` returning
    /// `&'static str` cannot interpolate a constant.
    ///
    /// Neither may tell a host to install a Vulkan driver unconditionally: a
    /// working Windows Adrenalin machine reaches this level, because the
    /// Khronos registry key the probe reads is legacy there.
    #[test]
    fn the_lemonade_note_and_the_support_line_make_the_same_unconfirmed_claim() {
        let note = lemonade_engine_note(
            rocm_core::GpuSupportLevel::VulkanUnconfirmed,
            InventorySurface::ExamineReport,
        );

        // This arm settles the question by naming `vulkaninfo`, so unlike the
        // `Unknown` arm it needs no per-surface wording. Pinned, so a future
        // split here has to be deliberate.
        assert_eq!(
            note,
            lemonade_engine_note(
                rocm_core::GpuSupportLevel::VulkanUnconfirmed,
                InventorySurface::Standalone,
            ),
            "the unconfirmed arm must read the same on every surface"
        );

        assert!(
            note.contains(rocm_core::VULKAN_UNCONFIRMED_CLAIM),
            "the note must make the shared claim verbatim: {note}"
        );
        assert!(
            note.contains(rocm_core::VULKAN_UNCONFIRMED_NEXT_STEP),
            "and offer the shared next step verbatim: {note}"
        );
        assert!(
            !note.contains("no Vulkan driver was found"),
            "a level a working Adrenalin laptop reaches must not deny its driver: {note}"
        );
    }
    use crate::runtimes_cmd::runtime_manifest_path;
    use crate::test_support::write_test_pip_runtime;
    use crate::tests::test_paths;

    /// An `ExamineSummary` with the install-reporting fields under test and
    /// everything else inert.
    fn summary_with_legacy(
        managed_runtime_count: usize,
        found_by_path: bool,
        legacy_version: Option<&str>,
    ) -> ExamineSummary {
        let legacy_status = if found_by_path {
            "detected_unmanaged"
        } else {
            "not_detected"
        };
        ExamineSummary {
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            kernel: None,
            distro: None,
            cpu: None,
            system_ram_gib: None,
            interactive_terminal: false,
            default_engine: "lemonade".to_owned(),
            detected_gfx_target: None,
            compatible_therock_family: None,
            detected_therock_family: None,
            vulkan: None,
            driver: rocm_core::DriverSummary {
                policy: "linux_official_amd_dkms_wrapper".to_owned(),
                status: "amdgpu_available".to_owned(),
                detail: None,
                windows: None,
            },
            legacy_rocm: rocm_core::LegacyRocmSummary {
                status: legacy_status.to_owned(),
                paths: if found_by_path {
                    vec![PathBuf::from("/opt/rocm")]
                } else {
                    Vec::new()
                },
                detail: None,
                version: legacy_version.map(str::to_owned),
                distro_sdk: None,
            },
            wsl: None,
            managed_runtime_count,
            managed_service_count: 0,
            unlinked_runtime_librocdxg: Vec::new(),
            model_cache_entries: 0,
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("cache"),
        }
    }

    /// A summary for the concise report: a GPU target (or none), the managed
    /// SDK family installed, and the driver state, everything else inert.
    fn concise_summary(
        gfx_target: Option<&str>,
        installed_family: Option<&str>,
        driver_status: &str,
        driver_detail: Option<&str>,
    ) -> ExamineSummary {
        let mut summary = summary_with_legacy(usize::from(installed_family.is_some()), false, None);
        summary.detected_gfx_target = gfx_target.map(str::to_owned);
        summary.compatible_therock_family =
            gfx_target.and_then(rocm_core::normalize_therock_family);
        summary.detected_therock_family = installed_family.map(str::to_owned);
        summary.driver.status = driver_status.to_owned();
        summary.driver.detail = driver_detail.map(str::to_owned);
        summary
    }

    fn with_vulkan(mut summary: ExamineSummary, status: rocm_core::VulkanStatus) -> ExamineSummary {
        summary.vulkan = Some(rocm_core::VulkanSupport {
            status,
            ..rocm_core::VulkanSupport::default()
        });
        summary
    }

    /// The short report is about ten rows. This bound sits well inside any
    /// terminal and is crossed as soon as the details block comes back.
    const ONE_SCREEN_ROWS: usize = 12;

    fn assert_short_report(output: &str) {
        assert!(
            output.lines().count() <= ONE_SCREEN_ROWS,
            "the short report must fit one screen:\n{output}"
        );
        for full_only in ["Details", "runtime_state:", "engine_inventory:", "os: "] {
            assert!(
                !output.contains(full_only),
                "`{full_only}` belongs to the full report:\n{output}"
            );
        }
        assert!(
            output.contains("rocm examine --verbose") && output.contains("rocm examine --json"),
            "the short report names where the rest is:\n{output}"
        );
    }

    /// The ready host the ticket measures: a supported GPU, a ready driver and a
    /// managed SDK for it. Its driver detail is a fact about where the driver is,
    /// so it must not be printed.
    #[test]
    fn the_short_report_for_a_ready_host_is_its_result_and_nothing_else() {
        let summary = concise_summary(
            Some("gfx1100"),
            rocm_core::normalize_therock_family("gfx1100").as_deref(),
            "amdgpu_available",
            Some("/dev/kfd is present"),
        );
        let output = render_examine_concise(&summary);

        assert_short_report(&output);
        assert!(output.starts_with("ROCm setup check\n  AMD GPU detected\n  1 ROCm install saved\n  Driver: amdgpu available\n"), "{output}");
        assert!(
            output.contains("  ROCm support: GPU detected (gfx1100) with full ROCm/HIP support, and the managed ROCm SDK for"),
            "{output}"
        );
        assert!(
            !output.contains("/dev/kfd is present"),
            "a ready driver's detail is not an issue:\n{output}"
        );
    }

    #[test]
    fn the_short_report_for_a_supported_gpu_without_an_sdk_names_the_install() {
        let summary = concise_summary(Some("gfx1100"), None, "amdgpu_available", None);
        let output = render_examine_concise(&summary);

        assert_short_report(&output);
        assert!(
            output.contains("  No ROCm installs saved yet\n"),
            "{output}"
        );
        assert!(output.contains("`rocm install sdk`"), "{output}");
    }

    /// The closing line names a command that fits the state, in the form
    /// `rocm diagnose` closes with. The states and their commands are decided and
    /// tested in `rocm-core` (`ExamineSummary::next_step_command`); this holds the
    /// line a user reads, and that the states with no command print no line. The
    /// ordering, last after the WSL note, is held by the scenarios that run the
    /// command on a WSL machine (`@id:examine-report-ends-on-diagnose-when-the-gpu-is-out-of-reach`
    /// and `@id:examine-report-ends-on-diagnose-for-a-host-gpu-the-distro-cannot-reach`).
    #[test]
    fn the_closing_line_names_the_next_step_in_the_diagnose_form() {
        let no_gpu = concise_summary(None, None, "not_detected", None);
        assert_eq!(
            next_step_line(&no_gpu).as_deref(),
            Some("Next step: run `rocm diagnose`.")
        );

        let supported = concise_summary(Some("gfx1100"), None, "amdgpu_available", None);
        assert_eq!(
            next_step_line(&supported).as_deref(),
            Some("Next step: run `rocm install sdk`.")
        );

        // A command with the `<model>` placeholder says what goes there, and the
        // `rocm model` it points at is a command that exists.
        let serving = concise_summary(
            Some("gfx1100"),
            rocm_core::normalize_therock_family("gfx1100").as_deref(),
            "amdgpu_available",
            None,
        );
        assert_eq!(
            next_step_line(&serving).as_deref(),
            Some(
                "Next step: run `rocm serve <model>` (`<model>` is a model name; `rocm model` \
                 lists recommended ones)."
            )
        );

        let mut wsl_not_ready = concise_summary(
            Some("gfx1100"),
            None,
            rocm_core::WSL_GPU_PLUMBING_MISSING,
            Some("missing /dev/dxg"),
        );
        wsl_not_ready.wsl = Some(rocm_core::WslSummary {
            is_wsl: true,
            dxg_device: false,
            dxcore: false,
            librocdxg: false,
            rocdxg_dids: false,
            ldconfig_librocdxg: false,
            librocdxg_on_ld_library_path: false,
            librocdxg_beside_runtime: false,
            rocminfo: false,
            cargo: false,
            detail: Some("missing /dev/dxg".to_owned()),
        });
        assert_eq!(
            next_step_line(&wsl_not_ready).as_deref(),
            Some("Next step: run `rocm diagnose`."),
            "a detected target must not outrank a GPU path that is not ready on WSL"
        );

        for status in [
            rocm_core::VulkanStatus::Inconclusive,
            rocm_core::VulkanStatus::Absent,
        ] {
            let no_command = with_vulkan(
                concise_summary(Some("gfx90c"), None, "amdgpu_available", None),
                status,
            );
            assert_eq!(next_step_line(&no_command), None, "{status:?}");
        }
    }

    /// The verdict a bare summary would hide: a GPU the header calls "detected"
    /// that ROCm cannot use. One row per Vulkan outcome, because each has its
    /// own sentence.
    #[test]
    fn the_short_report_keeps_the_verdict_for_a_gpu_rocm_cannot_use() {
        for status in [
            rocm_core::VulkanStatus::Available,
            rocm_core::VulkanStatus::Inconclusive,
            rocm_core::VulkanStatus::Absent,
        ] {
            let summary = with_vulkan(
                concise_summary(Some("gfx90c"), None, "amdgpu_available", None),
                status,
            );
            let output = render_examine_concise(&summary);

            assert_short_report(&output);
            assert!(
                output.contains("but not supported by ROCm"),
                "{status:?}:\n{output}"
            );
        }
    }

    #[test]
    fn the_short_report_for_a_machine_with_no_gpu_says_how_to_find_out_why() {
        let summary = concise_summary(None, None, "not_detected", None);
        let output = render_examine_concise(&summary);

        assert_short_report(&output);
        assert!(output.contains("  AMD GPU not detected yet\n"), "{output}");
        assert!(output.contains("run `rocm diagnose`"), "{output}");
    }

    /// A driver that is not ready is reported with what is missing, directly
    /// under the `Driver:` line it explains. A host whose driver is ready, or
    /// whose status carries no detail, gets no extra row.
    #[test]
    fn the_short_report_prints_the_driver_detail_only_while_the_driver_is_not_ready() {
        let detail = "missing /dev/dxg, librocdxg.so";
        let not_ready = render_examine_concise(&concise_summary(
            None,
            None,
            rocm_core::WSL_GPU_PLUMBING_MISSING,
            Some(detail),
        ));
        assert_short_report(&not_ready);
        assert!(
            not_ready.contains(&format!(
                "  Driver: WSL GPU setup incomplete: GPU device or library missing\n    {detail}\n"
            )),
            "the detail sits under the driver line:\n{not_ready}"
        );
        assert!(
            !not_ready.contains("plumbing"),
            "the driver status reads in plain words:\n{not_ready}"
        );

        for ready_status in [
            rocm_core::WSL_ROCDXG_READY,
            "amd_display_driver_detected",
            "amdgpu_available",
        ] {
            let output =
                render_examine_concise(&concise_summary(None, None, ready_status, Some(detail)));
            assert!(
                !output.contains(detail),
                "{ready_status} is ready, so its detail is not printed:\n{output}"
            );
        }

        let no_detail = render_examine_concise(&concise_summary(None, None, "not_detected", None));
        assert_eq!(
            no_detail.lines().count(),
            7,
            "no detail, no row:\n{no_detail}"
        );
    }

    /// The short and the full report make one claim about whether ROCm can use
    /// the GPU: the short one prints the sentence the full one prints on its
    /// `rocm_support` line, for every support level.
    #[test]
    fn the_short_and_full_reports_make_the_same_support_claim() {
        let hosts = [
            concise_summary(None, None, "not_detected", None),
            concise_summary(Some("gfx9999"), None, "amdgpu_available", None),
            with_vulkan(
                concise_summary(Some("gfx90c"), None, "amdgpu_available", None),
                rocm_core::VulkanStatus::Absent,
            ),
            concise_summary(Some("gfx1100"), None, "amdgpu_available", None),
        ];
        for host in hosts {
            let sentence = host.rocm_support_sentence();
            assert!(
                render_examine_concise(&host).contains(&format!("  ROCm support: {sentence}\n")),
                "short report: {sentence}"
            );
            assert!(
                host.render_text()
                    .contains(&format!("  rocm_support: {sentence}\n")),
                "full report: {sentence}"
            );
        }
    }

    /// Advice in the support sentence says "see the Driver line above" (`rocm_support_sentence`
    /// in `rocm-core`'s `host_gpu/render.rs`), so the `Driver:` line has to come
    /// first in both report forms.
    #[test]
    fn the_driver_line_comes_before_the_support_sentence_in_both_reports() {
        let summary = concise_summary(Some("gfx1100"), None, "amdgpu_available", None);
        let short = render_examine_concise(&summary);
        let full = format!(
            "{}{}",
            render_examine_plain_header(&summary),
            summary.render_text()
        );
        for (name, report, support) in [
            ("short", &short, "ROCm support:"),
            ("full", &full, "rocm_support:"),
        ] {
            let driver = report.find("  Driver:").expect("a Driver line");
            let sentence = report.find(support).expect("a support line");
            assert!(driver < sentence, "{name} report:\n{report}");
        }
    }

    /// The full report opens with the same three result lines the short one
    /// does, so a reader who adds `--verbose` sees the same start.
    #[test]
    fn the_full_report_opens_with_the_lines_the_short_one_opens_with() {
        let summary = concise_summary(Some("gfx1100"), None, "amdgpu_available", None);
        let short = render_examine_concise(&summary);
        let full = render_examine_plain_header(&summary);

        let opening: String = short.lines().take(4).collect::<Vec<_>>().join("\n");
        assert!(full.starts_with(&opening), "{full}");
        assert!(full.ends_with("\n\nDetails\n"), "{full}");
    }

    #[test]
    fn header_does_not_claim_nothing_is_installed_when_rocm_is_present() {
        // The reported case: ROCm on the machine, none of it CLI-managed. The
        // header counted only managed runtimes, so it said "No ROCm installs
        // saved yet" — read as "nothing is installed".
        let header = render_examine_plain_header(&summary_with_legacy(0, true, Some("7.14.0")));
        assert!(
            header.contains("existing ROCm 7.14.0 found"),
            "the detected install and its version must appear:\n{header}"
        );
        assert!(
            header.contains("left unmanaged by design"),
            "it must read as a deliberate choice, not an oversight:\n{header}"
        );
    }

    #[test]
    fn header_reports_a_detected_install_whose_version_is_unknown() {
        // Degrades to naming the install without inventing a version.
        let header = render_examine_plain_header(&summary_with_legacy(0, true, None));
        assert!(
            header.contains("existing ROCm install found"),
            "the install must still be reported:\n{header}"
        );
        assert!(
            !header.contains("<unknown>"),
            "an unknown version must not leak a placeholder into the summary:\n{header}"
        );
    }

    #[test]
    fn header_accounts_for_managed_and_existing_installs_together() {
        let header = render_examine_plain_header(&summary_with_legacy(2, true, Some("6.4.1")));
        assert!(
            header.contains("2 ROCm installs saved"),
            "the managed count must survive:\n{header}"
        );
        assert!(
            header.contains("existing ROCm 6.4.1 found"),
            "the unmanaged install must be reported alongside it:\n{header}"
        );
    }

    fn with_distro_sdk(mut summary: ExamineSummary, version: Option<&str>) -> ExamineSummary {
        summary.legacy_rocm.distro_sdk = Some(rocm_core::DistroSdk {
            package_manager: "dpkg".to_owned(),
            package: "librocm-core1".to_owned(),
            version: version.map(str::to_owned),
        });
        summary
    }

    #[test]
    fn header_says_a_distribution_sdk_came_from_the_distribution() {
        // Installed under /usr by the distribution's packages, so there is no path
        // for the resolver to find: it used to read as "No ROCm installs saved yet".
        let header = render_examine_plain_header(&with_distro_sdk(
            summary_with_legacy(0, false, Some("7.1.0")),
            Some("7.1.0"),
        ));
        assert!(
            header.contains("ROCm 7.1.0 installed from the distribution"),
            "the SDK, its version and where it came from must appear:\n{header}"
        );
        assert!(
            !header
                .lines()
                .any(|line| line.trim() == "No ROCm installs saved yet"),
            "an SDK was found, so the summary must not say there is none:\n{header}"
        );
    }

    #[test]
    fn header_reports_a_distribution_sdk_whose_version_is_unknown() {
        let header = render_examine_plain_header(&with_distro_sdk(
            summary_with_legacy(0, false, None),
            None,
        ));
        assert!(
            header.contains("ROCm installed from the distribution"),
            "{header}"
        );
        assert!(!header.contains("<unknown>"), "{header}");
    }

    #[test]
    fn header_decides_found_by_path_from_the_paths_not_the_status_spelling() {
        // The status is a label for other readers; the header says an install was
        // found by path only where the summary lists one.
        let mut summary =
            with_distro_sdk(summary_with_legacy(0, false, Some("7.1.0")), Some("7.1.0"));
        summary.legacy_rocm.status = "some_other_spelling".to_owned();
        let header = render_examine_plain_header(&summary);
        assert!(!header.contains("existing ROCm"), "{header}");
        assert!(
            header.contains("installed from the distribution"),
            "{header}"
        );

        let mut summary = summary_with_legacy(0, true, Some("7.2.0"));
        summary.legacy_rocm.status = "some_other_spelling".to_owned();
        let header = render_examine_plain_header(&summary);
        assert!(header.contains("existing ROCm 7.2.0 found"), "{header}");
    }

    #[test]
    fn header_reports_an_install_by_path_beside_a_distribution_sdk() {
        // The two can coexist, and each is reported with its own version.
        let header = render_examine_plain_header(&with_distro_sdk(
            summary_with_legacy(0, true, Some("7.2.0")),
            Some("7.1.0"),
        ));
        assert!(header.contains("existing ROCm 7.2.0 found"), "{header}");
        assert!(
            header.contains("ROCm 7.1.0 installed from the distribution"),
            "{header}"
        );
    }

    #[test]
    fn header_still_says_nothing_is_installed_when_nothing_is() {
        // The wording only changes when there is something to report.
        let header = render_examine_plain_header(&summary_with_legacy(0, false, None));
        assert!(
            header.contains("No ROCm installs saved yet"),
            "an empty machine must keep the original wording:\n{header}"
        );
        assert!(
            !header.contains("existing ROCm"),
            "nothing should be claimed on an empty machine:\n{header}"
        );
    }

    #[test]
    fn render_engine_inventory_text_surfaces_external_plugin_policy() {
        let (root, paths) = test_paths("engine-plugin-policy");

        let rendered = render_engine_inventory_text_with_paths(Some(&paths));
        let _ = fs::remove_dir_all(root);

        assert!(rendered.contains("Local model engines"));
        assert!(rendered.contains("Built-in engines are included with rocm-cli"));
        // Not `"ROCm GPU execution is required"`: this renderer probes the real
        // host, so the ROCm half of that sentence is now whatever this runner's
        // `GpuSupportLevel` is (see `gpu_execution_line`). The part that holds
        // on every runner — and the part this test is about — is that engines
        // need a GPU at all. Which backend is claimed for which level is pinned
        // by `engines_banner_and_engine_note_cannot_contradict_each_other`.
        assert!(rendered.contains("GPU execution is required"));
        assert!(rendered.contains("Plugin folders:"));
        assert!(rendered.contains(&paths.primary_engine_plugin_dir().display().to_string()));
    }

    #[test]
    fn render_engine_inventory_text_includes_marker_legend() {
        let (root, paths) = test_paths("engine-inventory-marker-legend");
        let host_default =
            rocm_core::default_engine_for_host(&rocm_core::detect_host_gpu_summary(Some(&paths)));

        let rendered = render_engine_inventory_text_with_paths(Some(&paths));
        let _ = fs::remove_dir_all(root);

        let legend = format!("legend: {DEFAULT_ENGINE_MARKER} = default engine");
        let legend_pos = rendered.find(&legend).expect("legend line present");
        // Anchor on the marked row itself (not just `"{DEFAULT_ENGINE_MARKER} "`,
        // which also matches inside the legend line and would pass even if no
        // row were actually marked).
        let marker_pos = rendered
            .find(&format!("{DEFAULT_ENGINE_MARKER} {host_default}"))
            .expect("the default engine entry present");
        assert!(
            legend_pos < marker_pos,
            "legend must appear before the entries it explains:\n{rendered}"
        );
    }

    #[test]
    fn render_engine_inventory_text_keeps_every_row_in_the_marker_layout() {
        let (root, paths) = test_paths("engine-inventory-row-layout");
        let host_default =
            rocm_core::default_engine_for_host(&rocm_core::detect_host_gpu_summary(Some(&paths)));

        let rendered = render_engine_inventory_text_with_paths(Some(&paths));
        let _ = fs::remove_dir_all(root);

        for (name, _) in engine_inventory() {
            let expected = if *name == host_default {
                format!("{DEFAULT_ENGINE_MARKER} {name:10} ")
            } else {
                format!("  {name:10} ")
            };
            assert!(
                rendered.lines().any(|line| line.starts_with(&expected)),
                "expected a row starting {expected:?}:\n{rendered}"
            );
        }
    }

    #[test]
    fn render_engine_inventory_text_omits_legend_when_configured_default_matches_nothing() {
        // A configured default naming an external plugin (or a stale/typo'd
        // name) matches zero rows in `engine_inventory()`'s built-ins list —
        // the legend would then explain a marker that appears nowhere.
        let (root, paths) = test_paths("engine-inventory-unmatched-default");
        let config = RocmCliConfig {
            default_engine: Some("totally-unknown-plugin".to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths).expect("save config");

        let rendered = render_engine_inventory_text_with_paths(Some(&paths));
        let _ = fs::remove_dir_all(root);

        assert!(
            !rendered.contains("legend:"),
            "legend must be absent when the configured default matches no built-in engine; got:\n{rendered}"
        );
    }

    #[test]
    fn render_engine_inventory_text_honors_configured_default_engine() {
        // Regression: this renderer used to mark only `default_engine_for_host`,
        // ignoring a configured `default_engine` — the same host-vs-configured
        // precedence `select_serve_engine` and `append_examine_engine_inventory`
        // already honor. Pick whichever engine the host does NOT prefer so the
        // configured value is guaranteed to actually change the marked engine.
        let (root, paths) = test_paths("engine-inventory-configured-default");
        let host_default =
            rocm_core::default_engine_for_host(&rocm_core::detect_host_gpu_summary(Some(&paths)));
        let configured = if host_default == "vllm" {
            "lemonade"
        } else {
            "vllm"
        };
        let config = RocmCliConfig {
            default_engine: Some(configured.to_owned()),
            ..RocmCliConfig::default()
        };
        config.save(&paths).expect("save config");

        let rendered = render_engine_inventory_text_with_paths(Some(&paths));
        let _ = fs::remove_dir_all(root);

        assert!(
            rendered.contains(&format!("{DEFAULT_ENGINE_MARKER} {configured}")),
            "configured default engine {configured} must be marked; got:\n{rendered}"
        );
        assert!(
            !rendered.contains(&format!("{DEFAULT_ENGINE_MARKER} {host_default}")),
            "host default {host_default} must not be marked once a different engine is configured; got:\n{rendered}"
        );
    }

    #[test]
    fn examine_treats_a_blank_configured_engine_as_unset() {
        // Mirrors `select_serve_engine`'s guard: a config file with
        // `default_engine = ""` must fall back to the host preference rather
        // than reporting an empty engine name as "effective" and marking none
        // of the real ones.
        let (root, paths) = test_paths("examine-engine-inventory-blank-configured");
        let config = RocmCliConfig {
            default_engine: Some(String::new()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );

        assert!(
            output.contains("configured_default_engine: <platform default>"),
            "a blank configured value must read as unset:\n{output}"
        );
        assert!(
            output.contains("effective_default_engine: vllm"),
            "a blank configured value must fall back to the host default:\n{output}"
        );
        assert!(
            output.contains("  * vllm "),
            "the '*' marker must land on the host's default, not an empty name:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn friendly_engine_detect_notes_hide_probe_and_path_noise() {
        let lemonade = friendly_engine_detect_notes(
            "lemonade",
            &["Lemonade embeddable 10.6.0 is installed at D:/ROCm/temp/runtime; Lemonade is configured for llamacpp:rocm; no CPU fallback is used".to_owned()],
        )
        .expect("lemonade note");
        assert_eq!(lemonade, "Lemonade is ready on your AMD GPU.");

        let vllm = friendly_engine_detect_notes(
            "vllm",
            &["vLLM is not installed in a Linux/WSL ROCm Python environment. Native Windows is skipped; no CPU fallback is used.".to_owned()],
        )
        .expect("vllm note");
        assert_eq!(
            vllm,
            "vLLM is not installed in a Linux/WSL ROCm Python environment."
        );
        // Raw install paths from the probe body must not leak into the friendly note.
        assert!(!lemonade.contains("D:/"));
    }

    #[test]
    fn linux_only_engine_runtime_status_is_explicit_on_native_windows() {
        let detect = DetectResponse {
            installed: false,
            env_id: None,
            runtime_kind: Some("external_vllm".to_owned()),
            runtime_executable: None,
            managed_env: Some(false),
            python_version: None,
            torch_version: None,
            transformers_version: None,
            available_devices: vec![rocm_engine_protocol::EngineDeviceAvailability {
                kind: "rocm_gpu".to_owned(),
                available: false,
                reason: Some(
                    "vLLM ROCm serving is supported by rocm-cli only on Linux/WSL; native Windows vLLM is skipped. No CPU fallback is used."
                        .to_owned(),
                ),
            }],
            capabilities: rocm_engine_protocol::EngineCapabilities {
                cpu: false,
                rocm_gpu: false,
                openai_compatible: true,
                tool_calling: false,
                quantized_models: "vllm-supported".to_owned(),
                reasoning_parser: false,
            },
            notes: Vec::new(),
        };

        if cfg!(windows) {
            assert_eq!(
                engine_runtime_status_label("vllm", &detect),
                "unsupported_native_windows"
            );
        } else {
            assert_eq!(engine_runtime_status_label("vllm", &detect), "not found");
        }
    }

    /// The native-Windows branch of the `runtime:` label, exercised with an
    /// injected platform decision so it runs on every host rather than only on
    /// a Windows runner. An engine that is installed stays `ready`; only an
    /// engine that is absent AND ruled out gets the platform label, and an
    /// engine ruled out for another reason (AIM) does not borrow it.
    #[test]
    fn runtime_status_label_names_the_native_windows_rule_out_on_any_host() {
        assert_eq!(
            runtime_status_label_for(false, PlatformRuleOut::NativeWindowsVllm),
            "unsupported_native_windows"
        );
        assert_eq!(
            runtime_status_label_for(true, PlatformRuleOut::NativeWindowsVllm),
            "ready"
        );
        assert_eq!(
            runtime_status_label_for(false, PlatformRuleOut::Allowed),
            "not found"
        );
        assert_eq!(
            runtime_status_label_for(false, PlatformRuleOut::NativeWindowsAim),
            "not found"
        );
        assert_eq!(
            runtime_status_label_for(false, PlatformRuleOut::AimDockerUnavailable),
            "not found"
        );
    }

    #[test]
    fn installed_vllm_whose_extensions_do_not_import_is_not_reported_ready() {
        let detect = |installed: bool, available: bool, reason: Option<&str>| DetectResponse {
            installed,
            env_id: None,
            runtime_kind: None,
            runtime_executable: None,
            managed_env: None,
            python_version: None,
            torch_version: None,
            transformers_version: None,
            available_devices: vec![rocm_engine_protocol::EngineDeviceAvailability {
                kind: "rocm_gpu".to_owned(),
                available,
                reason: reason.map(str::to_owned),
            }],
            capabilities: rocm_engine_protocol::EngineCapabilities {
                cpu: false,
                rocm_gpu: true,
                openai_compatible: true,
                tool_calling: false,
                quantized_models: "vllm-supported".to_owned(),
                reasoning_parser: false,
            },
            notes: Vec::new(),
        };
        // The platform decision is passed in, so these run on every host: a vLLM
        // that native Windows rules out is not charged with an extension problem,
        // and a device that is available keeps the runtime `ready` whatever its
        // reason says.
        let broken = detect(true, false, Some("compiled extensions do not import"));
        assert_eq!(
            runtime_status_label_with_extension_check(
                "vllm",
                &broken,
                PlatformRuleOut::NativeWindowsVllm
            ),
            "ready"
        );
        assert_eq!(
            runtime_status_label_with_extension_check("vllm", &broken, PlatformRuleOut::Allowed),
            "installed, not usable"
        );
        assert_eq!(
            runtime_status_label_with_extension_check(
                "vllm",
                &detect(true, true, Some("a note")),
                PlatformRuleOut::Allowed
            ),
            "ready"
        );
        if cfg!(windows) {
            return;
        }
        assert_eq!(
            engine_runtime_status_label("vllm", &detect(true, true, None)),
            "ready"
        );
        assert_eq!(
            engine_runtime_status_label(
                "vllm",
                &detect(true, false, Some("compiled extensions do not import"))
            ),
            "installed, not usable"
        );
        assert_eq!(
            engine_runtime_status_label("vllm", &detect(false, false, Some("not installed"))),
            "not found"
        );
        // Only vLLM runs the extension check: another engine stays `ready`, and
        // an unavailable device with no stated reason is not a vLLM problem.
        assert_eq!(
            engine_runtime_status_label(
                "lemonade",
                &detect(true, false, Some("compiled extensions do not import"))
            ),
            "ready"
        );
        assert_eq!(
            engine_runtime_status_label("vllm", &detect(true, false, None)),
            "ready"
        );
    }

    #[test]
    fn examine_runtime_state_reports_active_runtime_key_and_status() -> Result<()> {
        let (root, paths) = test_paths("examine-runtime-state");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all",
            "therock-release:gfx120X-all",
            "7.13.0a20260416",
            1,
        )?;
        let config = RocmCliConfig {
            default_runtime_id: Some(manifest.runtime_id.clone()),
            active_runtime_key: Some(manifest.runtime_key),
            previous_runtime_key: Some("older-release".to_owned()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_runtime_state(&mut output, &paths, &config)?;

        assert!(output.contains("runtime_state:"));
        assert!(output.contains("active_runtime_id: therock-release:gfx120X-all"));
        assert!(output.contains("active_runtime_key: release-pip-gfx120x-all"));
        assert!(output.contains("previous_runtime_key: older-release"));
        assert!(output.contains("active_runtime_status: ready"));
        assert!(output.contains("active_runtime_family: gfx120X-all"));
        assert!(output.contains("registered_runtime_keys: release-pip-gfx120x-all"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// `rocm examine` is the first command a user runs when something ROCm is
    /// wrong, and "my build cannot find `hipcc`" is now a reachable state by
    /// design. Reporting the toolchain only from `rocm runtimes list` leaves
    /// the primary diagnostic unable to answer the question the opt-in
    /// created. Both polarities are pinned, because a field hardcoded to either
    /// word reads as working from a single run.
    #[test]
    fn examine_runtime_state_reports_whether_the_active_runtime_has_the_toolchain() -> Result<()> {
        let (root, paths) = test_paths("examine-runtime-toolchain");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            10,
        )?;
        let config = RocmCliConfig {
            active_runtime_key: Some(manifest.runtime_key.clone()),
            ..RocmCliConfig::default()
        };

        // The fixture records `devel: true` with no composition.
        let mut output = String::new();
        append_examine_runtime_state(&mut output, &paths, &config)?;
        assert!(
            output.contains("active_runtime_toolchain: included"),
            "a toolchain runtime must say so:\n{output}"
        );

        // A runtime-only install reports the other way. Written through the
        // recorded specs, which is what `includes_devel` actually reads, so
        // this exercises the same path a real `rocm install sdk` produces.
        let runtime_only = therock::InstalledRuntimeManifest {
            devel: false,
            wheel_composition: Some(therock::WheelRuntimeComposition {
                source_layout_generation: "canonical".to_owned(),
                package_specs: vec!["rocm[libraries,device-gfx1201]==7.13.0".to_owned()],
                rocm_sdk_target: Some("gfx1201".to_owned()),
            }),
            ..manifest
        };
        fs::write(
            runtime_manifest_path(&paths, &runtime_only.runtime_key),
            serde_json::to_vec_pretty(&runtime_only)?,
        )?;
        output.clear();
        append_examine_runtime_state(&mut output, &paths, &config)?;
        assert!(
            output.contains("active_runtime_toolchain: excluded"),
            "a runtime-only runtime must say so:\n{output}"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn examine_runtime_state_reports_ambiguous_default_runtime_id() -> Result<()> {
        let (root, paths) = test_paths("examine-runtime-ambiguous");
        write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all",
            "therock-release:gfx120X-all",
            "7.13.0a20260416",
            1,
        )?;
        write_test_pip_runtime(
            &paths,
            "vllm-source-pip-gfx120x-all",
            "therock-release:gfx120X-all",
            "7.13.0a20260416",
            2,
        )?;
        let mut config = RocmCliConfig {
            default_runtime_id: Some("therock-release:gfx120X-all".to_owned()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_runtime_state(&mut output, &paths, &config)?;

        assert!(output.contains("active_runtime_status: ambiguous_runtime_id"));
        assert!(output.contains("active_runtime_matches:"));
        assert!(output.contains("release-pip-gfx120x-all"));
        assert!(output.contains("vllm-source-pip-gfx120x-all"));
        assert!(output.contains("active_runtime_action: rocm runtimes activate <runtime_key>"));
        assert!(!output.contains("active_runtime_status: missing_manifest"));

        config.active_runtime_key = Some("release-pip-gfx120x-all".to_owned());
        output.clear();
        append_examine_runtime_state(&mut output, &paths, &config)?;

        assert!(output.contains("active_runtime_status: ready"));
        assert!(!output.contains("ambiguous_runtime_id"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn examine_engine_inventory_reports_config_without_engine_detect() {
        let (root, paths) = test_paths("examine-engine-inventory");
        let mut config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        config.engine_config_mut("vllm").preferred_runtime_id =
            Some("therock-release:gfx120X-all".to_owned());
        let mut output = String::new();

        // Host default deliberately disagrees with the configured value: an
        // engine the user chose must outrank whatever the GPU would prefer.
        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::Unknown,
        );

        assert!(output.contains("engine_inventory:"));
        assert!(output.contains("configured_default_engine: vllm"));
        assert!(output.contains("effective_default_engine: vllm"));
        assert!(output.contains("* vllm"));
        assert!(output.contains("runtime_pref=therock-release:gfx120X-all"));
        assert!(output.contains("plugin_dirs:"));
        let _ = fs::remove_dir_all(root);
    }

    /// `rocm examine`'s own report must not answer a question by telling the
    /// reader to run `rocm examine`.
    ///
    /// The `Unknown` lemonade note is the only arm that names a next step, and
    /// the `rocm engines` / bridge wording for it is "run `rocm examine` for
    /// this host's GPU support level". Printed inside the examine report that
    /// advice is circular, and it lands a few lines under the `rocm_support:`
    /// line that already answers it with something actionable.
    ///
    /// The pair is the test: the same level rendered for the standalone
    /// surface must still send the reader to `rocm examine`, or this would pass
    /// just as well if the clause were deleted everywhere.
    #[test]
    fn the_examine_report_does_not_tell_the_reader_to_run_examine() {
        let (root, paths) = test_paths("examine-inventory-not-circular");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::Unknown,
        );
        let _ = fs::remove_dir_all(root);

        assert!(
            output.contains("lemonade"),
            "premise: the lemonade row must be rendered at all:\n{output}"
        );
        assert!(
            !output.contains("run `rocm examine`"),
            "the examine report must not send the reader back to examine:\n{output}"
        );
        assert!(
            output.contains("the `rocm_support` line above"),
            "it must point at the answer already in this same report:\n{output}"
        );

        // The standalone surface keeps the original advice, where it is correct.
        assert!(
            lemonade_engine_note(
                rocm_core::GpuSupportLevel::Unknown,
                InventorySurface::Standalone,
            )
            .contains("run `rocm examine`"),
            "`rocm engines` and the bridge still point at examine"
        );
    }

    #[test]
    fn examine_engine_inventory_includes_marker_legend() {
        let (root, paths) = test_paths("examine-engine-inventory-marker-legend");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );
        let _ = fs::remove_dir_all(root);

        let legend = format!("legend: {DEFAULT_ENGINE_MARKER} = default engine");
        let legend_pos = output.find(&legend).expect("legend line present");
        let marker_pos = output
            .find(&format!("{DEFAULT_ENGINE_MARKER} vllm"))
            .expect("the default engine entry present");
        assert!(
            legend_pos < marker_pos,
            "legend must appear before the entries it explains:\n{output}"
        );
    }

    #[test]
    fn examine_engine_inventory_keeps_every_row_in_the_marker_layout() {
        let (root, paths) = test_paths("examine-engine-inventory-row-layout");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::RocmHip,
        );
        let _ = fs::remove_dir_all(root);

        for (engine, _) in engine_inventory() {
            let expected = if *engine == "vllm" {
                format!("  {DEFAULT_ENGINE_MARKER} {engine} adapter=")
            } else {
                format!("    {engine} adapter=")
            };
            assert!(
                output.lines().any(|line| line.starts_with(&expected)),
                "expected a row starting {expected:?}:\n{output}"
            );
        }
    }

    #[test]
    fn examine_engine_inventory_omits_legend_when_effective_default_matches_nothing() {
        // Same gap as `render_engine_inventory_text_with_paths`: an effective
        // default naming an external plugin (or a stale/typo'd name) matches
        // zero rows in `engine_inventory()`'s built-ins list.
        let (root, paths) = test_paths("examine-engine-inventory-unmatched-default");
        let config = RocmCliConfig {
            default_engine: Some("totally-unknown-plugin".to_owned()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );
        let _ = fs::remove_dir_all(root);

        assert!(
            !output.contains("legend:"),
            "legend must be absent when the effective default matches no built-in engine; got:\n{output}"
        );
    }

    // ---------- engine shell prompt shim ----------

    #[test]
    fn examine_engine_inventory_falls_back_to_the_host_engine_when_unconfigured() {
        // With nothing configured, the reported default must be the engine this
        // GPU actually serves on. On an Instinct host that is vLLM; reporting the
        // platform constant here is what made `examine` contradict `serve`.
        let (root, paths) = test_paths("examine-engine-inventory-host");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );

        // The configured line still reads as unset — the host default must not be
        // mistaken for something the user chose.
        assert!(output.contains("configured_default_engine: <platform default>"));
        assert!(output.contains("effective_default_engine: vllm"));
        assert!(
            output.contains("* vllm"),
            "the primary marker should follow the host engine:\n{output}"
        );
        // Nothing is being overridden, so there is nothing to warn about.
        assert!(
            !output.contains("configured_default_note"),
            "an unconfigured host must not be warned about an override:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn examine_flags_a_configured_engine_that_overrides_the_host() {
        // Installs provisioned before the installer stopped seeding
        // `default_engine` still carry `lemonade` on disk. That seed is
        // indistinguishable from a deliberate choice, so it is not rewritten --
        // but the user is told why their Instinct box is not on vLLM, and how to
        // change it.
        let (root, paths) = test_paths("examine-engine-inventory-override");
        let config = RocmCliConfig {
            default_engine: Some("lemonade".to_owned()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );

        assert!(
            output.contains("effective_default_engine: lemonade"),
            "the configured engine still wins:\n{output}"
        );
        assert!(
            output.contains("configured_default_note:"),
            "the override must be called out:\n{output}"
        );
        assert!(
            output.contains("rocm config clear-default-engine"),
            "the note must name the remedy, not just the problem:\n{output}"
        );
        assert!(
            output.contains("  * lemonade "),
            "the '*' marker must land on the configured engine, not the host's:\n{output}"
        );
        assert!(
            !output.contains("  * vllm "),
            "the host's preferred engine must not also be marked once overridden:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn examine_is_silent_when_the_configured_engine_agrees_with_the_host() {
        let (root, paths) = test_paths("examine-engine-inventory-agrees");
        let config = RocmCliConfig {
            default_engine: Some("vllm".to_owned()),
            ..RocmCliConfig::default()
        };
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "vllm",
            rocm_core::GpuSupportLevel::Unknown,
        );

        assert!(
            !output.contains("configured_default_note"),
            "there is no override to report when the two agree:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn examine_engine_inventory_names_vulkan_for_a_gpu_with_no_rocm_support() {
        // A gfx90c host (or any confirmed-no-ROCm-build GPU) actually runs
        // Lemonade's Vulkan backend, not the ROCm one the static catalog text
        // always claimed.
        let (root, paths) = test_paths("examine-engine-inventory-vulkan-only");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::VulkanOnly,
        );

        assert!(
            output.contains("no ROCm/HIP support") && output.contains("Vulkan llama.cpp backend"),
            "{output}"
        );
        assert!(
            !output.contains("note=default embedded Lemonade server with ROCm"),
            "{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn examine_engine_inventory_keeps_rocm_note_for_a_rocm_capable_gpu() {
        let (root, paths) = test_paths("examine-engine-inventory-rocm-capable");
        let config = RocmCliConfig::default();
        let mut output = String::new();

        append_examine_engine_inventory(
            &mut output,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::RocmHip,
        );

        assert!(
            output.contains("note=default embedded Lemonade server with ROCm llama.cpp backend"),
            "{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// The two support levels this change added carry new user-facing wording
    /// on both renderers, and nothing exercised either of them. They are each
    /// other's nearest neighbour -- both say "no ROCm/HIP" -- so each case
    /// asserts what the *other* one would have said is absent; otherwise a
    /// single arm doing duty for both would still pass.
    #[test]
    fn examine_engine_inventory_separates_an_unconfirmed_vulkan_from_no_backend_at_all() {
        let (root, paths) = test_paths("examine-engine-inventory-vulkan-tiers");
        let config = RocmCliConfig::default();

        let mut unconfirmed = String::new();
        append_examine_engine_inventory(
            &mut unconfirmed,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::VulkanUnconfirmed,
        );
        assert!(
            unconfirmed.contains("could not be determined"),
            "an unprobed Vulkan path must read as unknown, not as a verdict:\n{unconfirmed}"
        );
        assert!(
            !unconfirmed.contains("no Vulkan driver was found"),
            "`VulkanUnconfirmed` must not borrow `NoGpuBackend`'s confirmed absence:\n{unconfirmed}"
        );
        assert!(
            !unconfirmed.contains("so it runs on the Vulkan llama.cpp backend"),
            "nor may it promise the backend `VulkanOnly` promises:\n{unconfirmed}"
        );

        let mut none = String::new();
        append_examine_engine_inventory(
            &mut none,
            &paths,
            &config,
            "lemonade",
            rocm_core::GpuSupportLevel::NoGpuBackend,
        );
        assert!(
            none.contains("no Vulkan driver was found")
                && none.contains("no GPU backend can run here"),
            "a confirmed absence must say so plainly:\n{none}"
        );
        assert!(
            !none.contains("could not be determined"),
            "`NoGpuBackend` is the probed answer, not the missing one:\n{none}"
        );

        assert_ne!(
            unconfirmed, none,
            "'we could not tell' and 'we looked and there is none' are different facts"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// `rocm engines` renders the same two notes through a different renderer,
    /// so it needs the same pair -- this is the counterpart to
    /// `examine_engine_inventory_separates_an_unconfirmed_vulkan_from_no_backend_at_all`.
    #[test]
    fn engines_inventory_separates_an_unconfirmed_vulkan_from_no_backend_at_all() {
        let (root, paths) = test_paths("engines-inventory-vulkan-tiers");

        let unconfirmed = render_engine_inventory_text_for_host(
            Some(&paths),
            "lemonade",
            rocm_core::GpuSupportLevel::VulkanUnconfirmed,
        );
        assert!(
            unconfirmed.contains("could not be determined")
                && unconfirmed.contains("no ROCm/HIP support"),
            "`rocm engines` must report the same unprobed Vulkan state examine does:\n{unconfirmed}"
        );
        assert!(
            !unconfirmed.contains("Lemonade server with ROCm llama.cpp backend"),
            "a host with no ROCm build must not be told it has one:\n{unconfirmed}"
        );

        let none = render_engine_inventory_text_for_host(
            Some(&paths),
            "lemonade",
            rocm_core::GpuSupportLevel::NoGpuBackend,
        );
        assert!(
            none.contains("no GPU backend can run here"),
            "`rocm engines` must not keep promising a backend that was ruled out:\n{none}"
        );
        assert!(
            !none.contains("could not be determined"),
            "the probed answer must not be softened into the unprobed one:\n{none}"
        );

        assert_ne!(
            unconfirmed, none,
            "the two levels exist precisely because they are not the same claim"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// `rocm engines` makes the same claim `rocm examine` does, through a
    /// different renderer, so it needs the same pair of tests:
    /// `examine_engine_inventory_names_vulkan_for_a_gpu_with_no_rocm_support`
    /// is this test's counterpart on the examine surface.
    #[test]
    fn engines_inventory_names_vulkan_for_a_gpu_with_no_rocm_support() {
        let (root, paths) = test_paths("engines-inventory-vulkan-only");

        let output = render_engine_inventory_text_for_host(
            Some(&paths),
            "lemonade",
            rocm_core::GpuSupportLevel::VulkanOnly,
        );

        assert!(
            output.contains("no ROCm/HIP support") && output.contains("Vulkan llama.cpp backend"),
            "`rocm engines` must name the backend this GPU really runs on:\n{output}"
        );
        assert!(
            !output.contains("Lemonade server with ROCm llama.cpp backend"),
            "`rocm engines` must not keep asserting ROCm support on a host without it:\n{output}"
        );
        // The substitution is lemonade's alone; vLLM's row is not host-aware.
        assert!(
            output.contains("Linux/WSL ROCm GPU serving engine through external vLLM"),
            "only lemonade's note is support-level aware:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn engines_inventory_keeps_rocm_note_for_a_rocm_capable_gpu() {
        let (root, paths) = test_paths("engines-inventory-rocm-capable");

        let output = render_engine_inventory_text_for_host(
            Some(&paths),
            "vllm",
            rocm_core::GpuSupportLevel::RocmHip,
        );

        assert!(
            output.contains("default embedded Lemonade server with ROCm llama.cpp backend"),
            "a ROCm-capable host must keep the ROCm wording:\n{output}"
        );
        assert!(
            !output.contains("Vulkan llama.cpp backend"),
            "a ROCm-capable host must not be told it is on Vulkan:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// An unrecognized or undetected GPU is a gap in what the catalog knows,
    /// not a confirmed absence of ROCm - printing the Vulkan wording for it
    /// would turn that gap into a false claim about the hardware, which is the
    /// distinction `GpuSupportLevel::Unknown` exists to preserve. It must not
    /// get the *ROCm* wording either: that was the original bug, reappearing
    /// on precisely the hosts where support is least known.
    #[test]
    fn engines_inventory_does_not_claim_vulkan_for_an_unrecognized_gpu() {
        let (root, paths) = test_paths("engines-inventory-unknown");

        let output = render_engine_inventory_text_for_host(
            Some(&paths),
            "lemonade",
            rocm_core::GpuSupportLevel::Unknown,
        );

        assert!(
            !output.contains("no ROCm/HIP support"),
            "an unrecognized GPU must not be reported as confirmed ROCm-less:\n{output}"
        );
        assert!(
            !output.contains("Lemonade server with ROCm llama.cpp backend"),
            "an unrecognized GPU must not be told it has ROCm support either:\n{output}"
        );
        assert!(
            output.contains("rocm examine"),
            "claiming no backend still has to leave a way to find out:\n{output}"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// `rocm engines` must not assert and deny ROCm support on one screen.
    ///
    /// The three tests above each check one half of the page — the per-engine
    /// note — and would all pass with the banner above it flatly contradicting
    /// them, which is exactly the state this test was added for: the banner was
    /// the constant `"ROCm GPU execution is required."` printed a few lines
    /// over "this GPU has no ROCm/HIP support".
    ///
    /// Stated as a relation between the two lines rather than as expected text
    /// per level, so it keeps holding if either sentence is reworded: the claim
    /// under test is that the banner requires ROCm on exactly the hosts whose
    /// row says they have it. That covers every level and not just the
    /// `VulkanOnly` one — `Unknown` must not be told ROCm is required either,
    /// when its own row says the support level is not yet known.
    #[test]
    fn engines_banner_and_engine_note_cannot_contradict_each_other() {
        let (root, paths) = test_paths("engines-banner-vs-note");

        // All five levels, not the three this test was written against: the
        // Vulkan probe added `VulkanUnconfirmed` and `NoGpuBackend`, and both
        // are hosts whose own lemonade row states there is no ROCm/HIP
        // support — exactly the shape of the contradiction this test exists
        // to catch, so leaving them out would leave the new levels free to
        // reintroduce it.
        for level in [
            rocm_core::GpuSupportLevel::RocmHip,
            rocm_core::GpuSupportLevel::VulkanOnly,
            rocm_core::GpuSupportLevel::VulkanUnconfirmed,
            rocm_core::GpuSupportLevel::NoGpuBackend,
            rocm_core::GpuSupportLevel::Unknown,
        ] {
            let output = render_engine_inventory_text_for_host(Some(&paths), "lemonade", level);

            // The invariant that survives every level: these engines serve on a
            // GPU, never on the CPU. Dropping the banner entirely would make the
            // contradiction assertions below vacuously true.
            assert!(
                output.contains("GPU execution is required"),
                "{level:?}: the GPU requirement must still be stated:\n{output}"
            );

            let banner_requires_rocm = output.contains("ROCm GPU execution is required");
            let note_claims_rocm =
                output.contains("default embedded Lemonade server with ROCm llama.cpp backend");
            assert_eq!(
                banner_requires_rocm,
                matches!(level, rocm_core::GpuSupportLevel::RocmHip),
                "{level:?}: the banner may require ROCm only where the classifier \
                 establishes it:\n{output}"
            );
            assert_eq!(
                banner_requires_rocm, note_claims_rocm,
                "{level:?}: the banner and lemonade's row must make the same ROCm claim \
                 about the same host:\n{output}"
            );
        }

        let _ = fs::remove_dir_all(root);
    }

    /// The other half of the banner, and the half nothing asserted:
    /// `gpu_execution_line` tells a `VulkanOnly` host which backend it has,
    /// and tells the other three that the CPU is not an alternative. Neither
    /// sentence appeared anywhere outside that function, so merging the
    /// `VulkanOnly` arm into the shared one below it left every test green —
    /// including the ROCm-parity sweep above, which only reads the word "ROCm
    /// GPU execution is required" and is satisfied by either sentence.
    ///
    /// The discrimination is the finding, not either sentence on its own:
    /// `VulkanOnly` is the single level where the classifier established a GPU
    /// backend, and "CPU execution is not supported" there is true but silent
    /// about the backend this host actually has. So each level asserts its own
    /// banner present *and* the other's absent, and the three no-usable-backend
    /// levels are swept rather than sampled, so a future arm cannot quietly
    /// pick up the Vulkan claim.
    #[test]
    fn engines_banner_claims_a_vulkan_backend_only_where_one_was_established() {
        let (root, paths) = test_paths("engines-banner-vulkan-only");
        let banner = |level| {
            render_engine_inventory_text_for_host(Some(&paths), "lemonade", level)
                .lines()
                .find(|line| line.contains("GPU execution is required"))
                .expect("every level prints the GPU-execution banner")
                .to_owned()
        };

        let vulkan_only = banner(rocm_core::GpuSupportLevel::VulkanOnly);
        assert!(
            vulkan_only.contains("that is the Vulkan backend, not ROCm"),
            "the one level with an established GPU backend must name it:\n{vulkan_only}"
        );
        assert!(
            !vulkan_only.contains("CPU execution is not supported"),
            "and must not borrow the sentence of the levels that have none:\n{vulkan_only}"
        );

        for level in [
            rocm_core::GpuSupportLevel::VulkanUnconfirmed,
            rocm_core::GpuSupportLevel::NoGpuBackend,
            rocm_core::GpuSupportLevel::Unknown,
        ] {
            let line = banner(level);
            assert!(
                !line.contains("that is the Vulkan backend, not ROCm"),
                "{level:?} established no Vulkan backend and must not claim one:\n{line}"
            );
            assert!(
                line.contains("CPU execution is not supported"),
                "but the refusal is what is invariant across them, so it is still \
                 said:\n{line}"
            );
            assert_ne!(
                line, vulkan_only,
                "{level:?} must not render the `VulkanOnly` banner"
            );
        }

        // `RocmHip` is the fourth answer, and the only one that may still
        // require ROCm. Without it the sweep above would pass on a banner that
        // had lost that arm too.
        let rocm_hip = banner(rocm_core::GpuSupportLevel::RocmHip);
        assert!(
            rocm_hip.contains("ROCm GPU execution is required"),
            "a ROCm-capable host keeps the original claim:\n{rocm_hip}"
        );
        assert_ne!(
            rocm_hip, vulkan_only,
            "and it is not the Vulkan sentence either"
        );

        let _ = fs::remove_dir_all(root);
    }
}
