// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm update`'s own handler (`update`) and its rendering and activation
//! logic: the read-only status report (`render_update_text`,
//! `append_update_surfaces`), the predicate deciding whether `update` should
//! route into the mutating path instead of that report
//! (`update_should_preview_or_apply`), applying a runtime update
//! (`apply_runtime_update`, `append_update_activate_summary`), and the
//! update-source/installed-runtime pickers behind it
//! (`select_runtime_update_source`, `select_installed_update_runtime`).
//!
//! Mechanically relocated from `main.rs` with no behavior change (the
//! `relocation` class in `docs/architecture.md`).
//! The `update` command arm of `dispatch()` calls `update`, the handler whose
//! body was that arm's own and which was relocated here verbatim, re-imported
//! via `use crate::update_cmd::update;`; `update` in turn calls
//! `update_should_preview_or_apply(apply, dry_run)`,
//! `apply_runtime_update(...)`, and `render_update_text(&paths)`. `chat/mcp_bridge.rs`'s
//! read-only `rocm update` handling also calls `render_update_text`,
//! outside `dispatch()`.
//!
//! One item physically interleaved in this span in `main.rs` stayed there
//! instead of moving: `const ROLLBACK_RECOVERY_HINT` sits between
//! `apply_runtime_update` and `append_update_activate_summary`, but it
//! already had callers outside this cluster — `runtimes_cmd.rs`'s
//! `RuntimesCommand::Activate` handler and `runtime_install_finalize.rs`'s
//! `render_sdk_install_success` both reach it unqualified via
//! `use crate::{...}` — so it stays a shared crate-root constant, reached
//! from here the same way via `use crate::ROLLBACK_RECOVERY_HINT;`.
//!
//! `update` is `pub(crate)` for `dispatch()` and `render_update_text` for
//! `chat/mcp_bridge.rs`; `apply_runtime_update` and `update_should_preview_or_apply` keep
//! the `pub(crate)` they had when `dispatch()` called them directly, though
//! only `update` calls them now. `select_runtime_update_source` is also
//! `pub(crate)`: it is
//! reached from `therock_version_proptests.rs`'s property tests via
//! `crate::update_cmd::select_runtime_update_source`. `append_update_surfaces`,
//! `append_update_activate_summary`, and `select_installed_update_runtime`
//! have no callers outside this module and stay private.
//!
//! The cluster's regression tests live in this module's own `mod tests`,
//! reaching shared fixtures (`test_paths`, `test_runtime_manifest_for_update`)
//! through `crate::tests::` and `write_test_pip_runtime` through
//! `crate::test_support::`, the same way other mechanically relocated modules
//! do.

use std::fmt::Write as _;

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, ModelRecipeRegistrySource, RocmCliConfig, load_model_recipe_registry};

use crate::cli_audit::record_cli_audit_event;
use crate::runtimes_cmd::{
    RuntimeActivationResult, activate_runtime, current_runtime_manifest, select_runtime_manifest,
};
use crate::{
    ROLLBACK_RECOVERY_HINT, engine_inventory, runtime_services, sanitize_log_value, therock,
};

#[allow(clippy::fn_params_excessive_bools)]
pub(crate) fn update(
    apply: bool,
    runtime: Option<String>,
    activate: bool,
    dry_run: bool,
    json: bool,
    timeout_secs: Option<u64>,
) -> Result<()> {
    let paths = AppPaths::discover()?;
    if !apply && !dry_run && (runtime.is_some() || activate) {
        bail!(
            "--runtime and --activate require --apply or --dry-run; \
             run `rocm update --dry-run` to preview or add --apply to update"
        );
    }
    if update_should_preview_or_apply(apply, dry_run) {
        let mut config = RocmCliConfig::load(&paths)?;
        match apply_runtime_update(&paths, &mut config, runtime.as_deref(), activate, dry_run) {
            Ok(text) => {
                print!("{text}");
                record_cli_audit_event(
                    &paths,
                    "runtime",
                    if dry_run {
                        "runtime_update_dry_run"
                    } else {
                        "runtime_update_apply"
                    },
                    "info",
                    format!(
                        "runtime update completed runtime={} activate={} dry_run={}",
                        runtime.as_deref().unwrap_or("<selected>"),
                        activate,
                        dry_run
                    ),
                    None,
                );
            }
            Err(error) => {
                record_cli_audit_event(
                    &paths,
                    "runtime",
                    if dry_run {
                        "runtime_update_dry_run"
                    } else {
                        "runtime_update_apply"
                    },
                    "error",
                    format!(
                        "runtime update failed runtime={} activate={} dry_run={}: {error}",
                        runtime.as_deref().unwrap_or("<selected>"),
                        activate,
                        dry_run
                    ),
                    None,
                );
                return Err(error);
            }
        }
        return Ok(());
    }
    if json {
        match therock::render_update_json(&paths, timeout_secs) {
            Ok(document) => {
                println!("{}", serde_json::to_string(&document)?);
                record_cli_audit_event(
                    &paths,
                    "update",
                    "update_check",
                    "info",
                    "rendered update report (json)",
                    None,
                );
            }
            Err(error) => {
                record_cli_audit_event(
                    &paths,
                    "update",
                    "update_check",
                    "error",
                    format!("update report failed: {error}"),
                    None,
                );
                return Err(error);
            }
        }
        return Ok(());
    }
    match render_update_text(&paths) {
        Ok(text) => {
            print!("{text}");
            record_cli_audit_event(
                &paths,
                "update",
                "update_check",
                "info",
                "rendered update report",
                None,
            );
        }
        Err(error) => {
            record_cli_audit_event(
                &paths,
                "update",
                "update_check",
                "error",
                format!("update report failed: {error}"),
                None,
            );
            return Err(error);
        }
    }
    Ok(())
}

pub(crate) fn render_update_text(paths: &AppPaths) -> Result<String> {
    let mut output = therock::render_update_report(paths)?;
    append_update_surfaces(&mut output);
    Ok(output)
}

fn append_update_surfaces(output: &mut String) {
    let _ = writeln!(output, "  update_surfaces:");
    let _ = writeln!(
        output,
        "    cli: installed={} status=not_configured reason=repository-owned CLI update feed is not published yet",
        crate::cli_version_number()
    );
    let engine_ids = engine_inventory()
        .iter()
        .map(|(engine, _)| *engine)
        .collect::<Vec<_>>()
        .join(",");
    let _ = writeln!(
        output,
        "    engines: status=package_managed packaged=[{engine_ids}] reason=first-party engine binaries update with the rocm-cli package; data-dir plugins are user-managed"
    );
    match load_model_recipe_registry() {
        Ok(registry) => match registry.source {
            ModelRecipeRegistrySource::BuiltIn => {
                let _ = writeln!(
                    output,
                    "    model_recipes: status=built_in count={} reason=external signed recipe index is not configured",
                    registry.recipes.len()
                );
            }
            ModelRecipeRegistrySource::SignedIndex {
                index_path,
                signature_path,
                public_key_path,
            } => {
                let _ = writeln!(
                    output,
                    "    model_recipes: status=signed_index count={} index={} signature={} public_key={} reason=loaded signed recipe index; recipe update feed is not live in this build",
                    registry.recipes.len(),
                    index_path.display(),
                    signature_path.display(),
                    public_key_path.display()
                );
            }
        },
        Err(error) => {
            let _ = writeln!(
                output,
                "    model_recipes: status=error reason={}",
                sanitize_log_value(&error.to_string())
            );
        }
    }
    let runtime_status = if output.contains("  managed runtimes: none") {
        "none_configured"
    } else {
        "checked_above"
    };
    let _ = writeln!(
        output,
        "    runtimes: status={runtime_status} reason=TheRock runtime update checks above are the only live update checks in this build"
    );
    let _ = writeln!(
        output,
        "  note: `rocm update --apply` applies runtime updates only; CLI, engine, and recipe update feeds require published metadata before they can mutate state"
    );
}

/// Whether `rocm update` should route into the runtime update path
/// (`apply_runtime_update`) instead of the read-only status report.
///
/// `--dry-run` alone must take this path too, since `apply_runtime_update`
/// only mutates anything when `dry_run` is false — a plain status report
/// would silently ignore `--dry-run` and never show what `--apply` would do.
pub(crate) const fn update_should_preview_or_apply(apply: bool, dry_run: bool) -> bool {
    apply || dry_run
}

/// Which planner each path takes is pinned in two places. The `--dry-run` choice,
/// the check and not the plan, is pinned on every platform by
/// `a_dry_run_takes_the_check_and_an_apply_takes_the_plan` below, which runs
/// `apply_runtime_update_with`. That `runtime_update_check` is the check and
/// `runtime_update_plan` the plan, which the two arguments below cannot tell
/// apart by type, is pinned only on Unix: by
/// `the_update_checks_prepare_no_python_and_the_apply_plan_does` in
/// `therock/update.rs` and by scenario `update-10` on Linux. No test on Windows
/// pins that pairing.
pub(crate) fn apply_runtime_update(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    runtime_selector: Option<&str>,
    activate: bool,
    dry_run: bool,
) -> Result<String> {
    apply_runtime_update_with(
        paths,
        config,
        runtime_selector,
        activate,
        dry_run,
        |source, manifests| therock::runtime_update_check(paths, source, manifests, None),
        |source, manifests| therock::runtime_update_plan(paths, source, manifests, None),
    )
}

/// The update flow with its two planners passed in. A `--dry-run` only previews,
/// so it takes `check`, which prepares nothing; a real apply takes `apply_plan`,
/// which prepares the Python the install that follows needs. Taking them as
/// arguments lets a test run the choice on every platform without a host that
/// has no Python.
fn apply_runtime_update_with(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    runtime_selector: Option<&str>,
    activate: bool,
    dry_run: bool,
    check: impl FnOnce(
        &therock::InstalledRuntimeManifest,
        &[therock::InstalledRuntimeManifest],
    ) -> Result<therock::RuntimeUpdatePlan>,
    apply_plan: impl FnOnce(
        &therock::InstalledRuntimeManifest,
        &[therock::InstalledRuntimeManifest],
    ) -> Result<therock::RuntimeUpdatePlan>,
) -> Result<String> {
    let manifests = therock::load_runtime_manifests(paths)?;
    let source = select_runtime_update_source(&manifests, config, runtime_selector)?;
    let planned = if dry_run {
        check(source, &manifests)
    } else {
        apply_plan(source, &manifests)
    };
    let plan = planned?;
    let mut output = String::new();
    let _ = writeln!(output, "runtime update");
    let _ = writeln!(output, "  source_runtime_key: {}", source.runtime_key);
    let _ = writeln!(output, "  source_runtime_id: {}", source.runtime_id);
    let _ = writeln!(output, "  channel: {}", source.channel);
    let _ = writeln!(output, "  format: {}", source.format);
    let _ = writeln!(output, "  family: {}", source.family);
    let _ = writeln!(
        output,
        "  installed_version: {}",
        therock::runtime_version_display(&source.version)
    );
    let _ = writeln!(
        output,
        "  latest_version: {}",
        therock::runtime_version_display(&plan.latest_version)
    );
    let _ = writeln!(output, "  status: {}", plan.status);
    let _ = writeln!(output, "  target_runtime_key: {}", plan.target_runtime_key);
    let _ = writeln!(output, "  activate_after_install: {activate}");
    if !plan.update_available {
        let _ = writeln!(output, "  result: no newer runtime found");
        return Ok(output);
    }

    // The plan's `python_note` is not printed here: the preview below prints its
    // own `python_note:` from the decision a real install takes (scenario
    // `update-10` asserts it), so a second line would say the same thing twice.
    // A dry run that finds nothing newer returned above and prints neither; the
    // plain `rocm update` report is where the check's note shows.
    if dry_run {
        let _ = writeln!(output, "  mode: dry-run");
        let install_plan = therock::install_sdk_for_update(
            paths,
            &source.channel,
            &source.format,
            &source.family,
            plan.device_target.as_deref(),
            plan.source_layout_generation.as_deref(),
            source.includes_devel(),
            therock::recorded_python_version(source),
            true,
            activate,
        )?;
        let _ = writeln!(output, "  install_plan:");
        for line in install_plan.output.lines() {
            let _ = writeln!(output, "    {line}");
        }
        return Ok(output);
    }

    // `activate` rather than a bare `true`: the update path is preapproved either
    // way (its approval comes from the runtime the user selected, not from a
    // flag, and `rocm update` has no terminal contract), but the approval line it
    // prints must not promise an activation that only `--activate` performs
    // below.
    let install_output = therock::install_sdk_for_update(
        paths,
        &source.channel,
        &source.format,
        &source.family,
        plan.device_target.as_deref(),
        plan.source_layout_generation.as_deref(),
        // Reinstall what the user originally chose rather than silently
        // adding or dropping the compiler toolchain on update.
        source.includes_devel(),
        therock::recorded_python_version(source),
        false,
        activate,
    )?;
    let manifests_after = therock::load_runtime_manifests(paths)?;
    // By exact key, never by version: a same-version repair installs a sibling
    // that shares the source's channel, format, family AND version, so a
    // version match would just as happily return the stale runtime this update
    // was meant to replace, and then activate it.
    let installed = select_installed_update_runtime(&manifests_after, &plan.target_runtime_key)
        .with_context(|| {
            format!(
                "runtime install completed but no manifest was written for the planned runtime key `{}`",
                plan.target_runtime_key
            )
        })?;
    let _ = writeln!(output, "  installed_runtime_key: {}", installed.runtime_key);
    let _ = writeln!(
        output,
        "  installed_runtime_root: {}",
        installed.install_root.display()
    );
    if activate {
        // No `config.save` after this: `activate_runtime` already saved the
        // activation, starting from the settings on disk under the config lock,
        // and hands back in `config` what it left there. A second write could
        // only fail after an activation that fully succeeded — sending the user
        // to re-run a command that already worked — or undo a change another
        // command saved since.
        activate_updated_runtime(
            paths,
            config,
            &installed.runtime_key,
            rocm_core::is_wsl_host(),
            &mut output,
        )?;
    } else {
        let _ = writeln!(
            output,
            "  next step: rocm runtimes activate {}",
            installed.runtime_key
        );
    }
    let _ = writeln!(output, "  install_output:");
    for line in install_output.output.lines() {
        let _ = writeln!(output, "    {line}");
    }
    Ok(output)
}

/// Activates the runtime an `update --apply --activate` just installed and
/// appends the activation summary, then the host advisory for that runtime
/// ([`crate::runtime_advisory`]), to `output`. `is_wsl` is the host's answer,
/// passed in so a test can run both hosts: the install before this call needs a
/// download, so no scenario reaches it on the mock lane.
fn activate_updated_runtime(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    runtime_key: &str,
    is_wsl: bool,
    output: &mut String,
) -> Result<()> {
    let activation = activate_runtime(paths, config, runtime_key)?;
    append_update_activate_summary(output, &activation);
    if let Some(advisory) =
        crate::runtime_advisory::advisory_for_runtime_key_on(is_wsl, paths, &activation.runtime_key)
    {
        let _ = writeln!(output, "{advisory}");
    }
    Ok(())
}

/// Appends the `--activate` branch of the `update --apply` summary. The
/// rollback hint is only shown when a previous runtime was actually recorded —
/// `rocm runtimes rollback` hard-errors otherwise (no prior runtime to return
/// to), so hinting it unconditionally would point users at a command that
/// immediately fails on their very first activation.
fn append_update_activate_summary(output: &mut String, activation: &RuntimeActivationResult) {
    let _ = writeln!(
        output,
        "  activated_runtime_key: {}",
        activation.runtime_key
    );
    let _ = writeln!(
        output,
        "  previous_runtime_key: {}",
        activation
            .previous_runtime_key
            .as_deref()
            .unwrap_or("<unset>")
    );
    let _ = write!(
        output,
        "{}",
        runtime_services::render_runtime_service_reconciliation(
            &activation.services,
            &activation.runtime_key
        )
    );
    if activation.previous_runtime_key.is_some() {
        let _ = writeln!(output, "{ROLLBACK_RECOVERY_HINT}");
    }
}

pub(crate) fn select_runtime_update_source<'a>(
    manifests: &'a [therock::InstalledRuntimeManifest],
    config: &RocmCliConfig,
    runtime_selector: Option<&str>,
) -> Result<&'a therock::InstalledRuntimeManifest> {
    if let Some(selector) = runtime_selector {
        return select_runtime_manifest(manifests, selector);
    }
    if let Some(active) = current_runtime_manifest(config, manifests) {
        return Ok(active);
    }
    match manifests {
        [] => bail!(
            "no managed runtimes are registered; run `rocm install sdk --channel release --format wheel` first"
        ),
        [only] => Ok(only),
        _ => bail!(
            "multiple runtimes are registered and no active runtime is configured; pass `--runtime <runtime-key>`"
        ),
    }
}

fn select_installed_update_runtime<'a>(
    manifests: &'a [therock::InstalledRuntimeManifest],
    target_runtime_key: &str,
) -> Option<&'a therock::InstalledRuntimeManifest> {
    manifests
        .iter()
        .find(|manifest| manifest.runtime_key == target_runtime_key)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use anyhow::Result;
    use rocm_core::RocmCliConfig;

    use super::*;
    use crate::test_support::write_test_pip_runtime;
    use crate::tests::{test_paths, test_runtime_manifest_for_update};

    /// A `--dry-run` takes its plan from the check and an apply from the plan,
    /// and calls only that one: the check must never be the one that prepares a
    /// Python, and an apply must still get the plan that does. Both planners
    /// report nothing newer, so the flow returns before it installs or previews
    /// anything and the test needs no host without a Python, which runs it on
    /// every platform. Which `therock` function is the check is pinned only on
    /// Unix, by `the_update_checks_prepare_no_python_and_the_apply_plan_does` in
    /// `therock/update.rs`, and by scenario `update-10`.
    #[test]
    fn a_dry_run_takes_the_check_and_an_apply_takes_the_plan() -> Result<()> {
        let (root, paths) = test_paths("update-takes-check-or-plan");
        write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all",
            "therock-release:gfx120X-all",
            "7.13.0a20260416",
            1,
        )?;
        let calls = std::cell::RefCell::new(Vec::new());
        let planner = |name: &'static str| {
            let calls = &calls;
            move |source: &therock::InstalledRuntimeManifest,
                  _: &[therock::InstalledRuntimeManifest]| {
                calls.borrow_mut().push(name);
                Ok(therock::RuntimeUpdatePlan {
                    latest_version: source.version.clone(),
                    latest_source: String::new(),
                    format: source.format.clone(),
                    status: "up_to_date".to_owned(),
                    target_runtime_key: source.runtime_key.clone(),
                    device_target: None,
                    source_layout_generation: None,
                    repair_required: false,
                    update_available: false,
                    python_note: None,
                })
            }
        };
        let take = |dry_run: bool| -> Result<(String, Vec<&'static str>)> {
            calls.borrow_mut().clear();
            let output = apply_runtime_update_with(
                &paths,
                &mut RocmCliConfig::default(),
                None,
                false,
                dry_run,
                planner("check"),
                planner("plan"),
            )?;
            Ok((output, calls.borrow().clone()))
        };
        let (output, taken) = take(true)?;
        assert_eq!(taken, ["check"], "a --dry-run took the plan: {output}");
        assert!(
            output.contains("result: no newer runtime found"),
            "{output}"
        );
        let (output, taken) = take(false)?;
        assert_eq!(taken, ["plan"], "an apply took the check: {output}");
        assert!(
            output.contains("result: no newer runtime found"),
            "{output}"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn render_update_text_reports_all_update_surfaces() -> Result<()> {
        let (root, paths) = test_paths("update-surfaces");

        let rendered = render_update_text(&paths)?;
        fs::remove_dir_all(root).ok();

        assert!(rendered.contains("update_surfaces:"));
        // One token, taken from the same string `rocm version` prints. Which
        // leading version a tag, `main`, or an unknown ref produces is the
        // `format_cli_version_*` tests in `build-support/version.rs`.
        let installed = crate::cli_version_number();
        assert!(!installed.contains(' '), "{installed}");
        assert!(crate::cli_version_string().starts_with(&installed));
        assert!(
            rendered.contains(&format!("cli: installed={installed} status=not_configured")),
            "{rendered}"
        );
        assert!(rendered.contains("status=not_configured"));
        assert!(rendered.contains("engines: status=package_managed"));
        assert!(rendered.contains("model_recipes: status="));
        assert!(rendered.contains("runtimes: status=none_configured"));
        assert!(rendered.contains("`rocm update --apply` applies runtime updates only"));
        Ok(())
    }

    // This only pins the free predicate's truth table. The actual dispatch
    // wiring — that `rocm update --dry-run` really does reach the preview
    // path without requiring --apply — is covered by e2e scenario
    // `update-dry-run-reaches-preview-path-without-apply`
    // (tests/e2e-cucumber/features/update.feature).
    #[test]
    fn update_should_preview_or_apply_includes_dry_run() {
        assert!(
            !update_should_preview_or_apply(false, false),
            "plain `rocm update` should stay on the read-only status report"
        );
        assert!(
            update_should_preview_or_apply(false, true),
            "the predicate must say dry-run alone should preview"
        );
        assert!(update_should_preview_or_apply(true, false));
        assert!(update_should_preview_or_apply(true, true));
    }

    #[test]
    fn runtime_update_source_uses_active_runtime_and_requires_selector_when_ambiguous() -> Result<()>
    {
        let (root, paths) = test_paths("runtime-update-source");
        let first = write_test_pip_runtime(
            &paths,
            "release-pip-gfx110x-all",
            "therock-release:gfx110X-all",
            "7.13.0a20260416",
            1,
        )?;
        let second = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all",
            "therock-release:gfx120X-all",
            "7.13.0a20260416",
            2,
        )?;
        let manifests = therock::load_runtime_manifests(&paths)?;
        let active_config = RocmCliConfig {
            default_runtime_id: Some(second.runtime_id.clone()),
            active_runtime_key: Some(second.runtime_key.clone()),
            ..RocmCliConfig::default()
        };

        let selected = select_runtime_update_source(&manifests, &active_config, None)?;
        assert_eq!(selected.runtime_key, second.runtime_key);

        let explicit = select_runtime_update_source(
            &manifests,
            &RocmCliConfig::default(),
            Some(&first.runtime_key),
        )?;
        assert_eq!(explicit.runtime_key, first.runtime_key);

        let error = select_runtime_update_source(&manifests, &RocmCliConfig::default(), None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("multiple runtimes"));
        assert!(error.contains("--runtime <runtime-key>"));
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn installed_update_runtime_is_selected_by_exact_target_key() {
        // Everything a version match would have keyed on is identical here:
        // same channel, format, family and version. Only the composition-keyed
        // runtime key tells the freshly installed repair apart from the stale
        // runtime it was installed to replace.
        let stale = test_runtime_manifest_for_update(
            "release-wheel-multi-arch-7-14-0",
            "therock-release:gfx120X-all",
            "gfx120X-all",
            "7.14.0",
        );
        let wrong_family = test_runtime_manifest_for_update(
            "release-wheel-multi-arch-7-14-0-ffffffffffffffff",
            "therock-release:gfx110X-all",
            "gfx110X-all",
            "7.14.0",
        );
        let repaired = test_runtime_manifest_for_update(
            "release-wheel-multi-arch-7-14-0-0123456789abcdef",
            "therock-release:gfx120X-all",
            "gfx120X-all",
            "7.14.0",
        );
        let manifests = vec![stale, wrong_family, repaired.clone()];

        let selected = select_installed_update_runtime(&manifests, &repaired.runtime_key)
            .expect("the side-by-side repair must be selected by its exact key");
        assert_eq!(selected.runtime_key, repaired.runtime_key);

        assert!(
            select_installed_update_runtime(&manifests, "release-wheel-multi-arch-7-15-0")
                .is_none(),
            "an install that wrote no manifest for the planned key must not resolve to a sibling"
        );
    }

    #[test]
    fn update_activate_summary_hints_rollback_only_when_a_previous_runtime_exists() {
        let with_previous = RuntimeActivationResult {
            runtime_id: "therock-release:gfx942".to_owned(),
            runtime_key: "release-wheel-gfx942".to_owned(),
            previous_runtime_key: Some("release-wheel-gfx942-old".to_owned()),
            reactivated: false,
            // No live services: this test is about the rollback hint, and an
            // empty reconciliation is what an update on a machine with nothing
            // serving produces.
            services: runtime_services::RuntimeServiceReconciliation::default(),
        };
        let mut rendered = String::new();
        append_update_activate_summary(&mut rendered, &with_previous);
        assert!(
            rendered.contains("services_on_previous_runtime: 0"),
            "the update summary reports service state the same way `runtimes \
             activate` does, including when there is none:\n{rendered}"
        );
        assert!(
            rendered.contains("next step: if this causes problems, run `rocm runtimes rollback`"),
            "a previous runtime is recorded, so rollback is a valid recovery path:\n{rendered}"
        );
        assert!(
            rendered.contains("only one step back is remembered"),
            "the hint should state the single-step limit up front, not just in --help:\n{rendered}"
        );

        let without_previous = RuntimeActivationResult {
            runtime_id: "therock-release:gfx942".to_owned(),
            runtime_key: "release-wheel-gfx942".to_owned(),
            previous_runtime_key: None,
            reactivated: false,
            services: runtime_services::RuntimeServiceReconciliation::default(),
        };
        let mut rendered = String::new();
        append_update_activate_summary(&mut rendered, &without_previous);
        assert!(
            !rendered.contains("rocm runtimes rollback"),
            "no previous runtime is recorded, so `rocm runtimes rollback` would hard-error; \
             must not hint at a command that immediately fails:\n{rendered}"
        );
    }

    /// `update --apply --activate` ends its report with the slow-SDK advisory when
    /// the runtime it activated is ROCm SDK 10.2.0 on a WSL2 host, and with nothing
    /// extra on another host or for another version. The activation is asserted
    /// alongside the message: the warning describes a runtime that is active.
    /// The wording is pinned in `runtime_advisory.rs`; this is about the wiring,
    /// which no scenario reaches because the install ahead of it needs a download.
    #[test]
    fn an_update_activation_carries_the_slow_sdk_advisory_on_wsl_only() -> Result<()> {
        let (root, paths) = test_paths("update-activate-advisory");
        write_test_pip_runtime(
            &paths,
            "slow-10-2-0",
            "therock-release:gfx1151",
            "10.2.0",
            2,
        )?;
        write_test_pip_runtime(
            &paths,
            "fast-10-1-0",
            "therock-release:gfx1151",
            "10.1.0",
            1,
        )?;
        let advisory = crate::runtime_advisory::advisory_for(true, "10.2.0")
            .expect("10.2.0 on WSL2 is the advised case");

        let activate = |is_wsl: bool, key: &str| -> Result<(String, Option<String>)> {
            let mut config = RocmCliConfig::default();
            let mut output = String::new();
            activate_updated_runtime(&paths, &mut config, key, is_wsl, &mut output)?;
            Ok((output, config.active_runtime_key))
        };

        let (output, active) = activate(true, "slow-10-2-0")?;
        assert!(
            output.contains("  activated_runtime_key: slow-10-2-0\n")
                && output.lines().any(|line| line == advisory),
            "the advisory follows the activation summary:\n{output}"
        );
        assert_eq!(active.as_deref(), Some("slow-10-2-0"));

        let (output, _) = activate(false, "slow-10-2-0")?;
        assert!(
            output.contains("activated_runtime_key: slow-10-2-0")
                && !output.contains("warning: ROCm SDK"),
            "a host that is not WSL2 gets no advisory:\n{output}"
        );
        let (output, active) = activate(true, "fast-10-1-0")?;
        assert!(
            !output.contains("warning: ROCm SDK"),
            "the known-good version gets no advisory:\n{output}"
        );
        assert_eq!(active.as_deref(), Some("fast-10-1-0"));
        fs::remove_dir_all(root).ok();
        Ok(())
    }
}
