// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm runtimes uninstall`: planning the removal of a registered runtime,
//! re-validating that plan after the confirmation prompt, and applying it.
//! When the runtime's install root holds the Lemonade install its record points
//! at (a self-managed engine installs inside the active runtime's folder), the
//! plan says so and applying it clears the record, so Lemonade does not keep
//! naming deleted files. A ComfyUI install inside the folder is handled the same
//! way: the plan names its code and the user data in it, a ComfyUI that is
//! running refuses the uninstall, and its records are cleared once the folder is
//! gone.
//!
//! The active-runtime marker check and update (`active_runtime_marker_matches`,
//! `forget_active_runtime_rollback_target`) and the path comparison it needs
//! live in `runtime_registry.rs`, so this module does not depend on
//! `runtimes_cmd.rs` in production code.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, RocmCliConfig};
use rocm_engine_lemonade::RecordCleanup;

use crate::cli_report;
use crate::comfyui;
use crate::runtime_registry::{
    active_runtime_marker_matches, active_runtime_marker_path, current_runtime_manifest,
    forget_active_runtime_rollback_target, paths_equivalent, runtime_manifest_path,
    select_runtime_manifest,
};
use crate::therock;

#[derive(Debug, Clone)]
pub(crate) struct RuntimeUninstallResult {
    pub(crate) runtime_id: String,
    pub(crate) runtime_key: String,
    pub(crate) registry_path: PathBuf,
    pub(crate) removed_install_root: Option<PathBuf>,
    /// What happened to Lemonade's install record once the folder was removed:
    /// cleared, left dangling because deleting it failed, or not checkable.
    pub(crate) lemonade_record: RecordCleanup,
    /// What the removal did to a ComfyUI installed inside the folder and to the
    /// records that named it.
    pub(crate) comfyui: comfyui::Removal,
    pub(crate) read_only: bool,
    pub(crate) manifest_mismatch: bool,
    pub(crate) was_active: bool,
    pub(crate) default_runtime_cleared: bool,
}

/// A runtime's install folder is only ever removed when ROCm CLI is confident
/// it owns that folder; `ReadOnly` and `ManifestMismatch` are distinct reasons
/// for leaving it alone, surfaced separately so a real problem (a stale or
/// corrupt local manifest) doesn't look identical to an intentional no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstallRootDecision {
    Remove,
    ReadOnly,
    ManifestMismatch,
}

impl InstallRootDecision {
    pub(crate) const fn should_remove(self) -> bool {
        matches!(self, Self::Remove)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimeUninstallPlan {
    manifest: therock::InstalledRuntimeManifest,
    registry_path: PathBuf,
    was_active: bool,
    /// Whether applying this plan will clear `config.default_runtime_id`.
    /// This is true when the config's default still points at this
    /// manifest's `runtime_id` and either this manifest was the active one,
    /// or it is the last remaining install sharing that `runtime_id` (the
    /// id is shared across side-by-side installs, so removing one sibling
    /// does not by itself orphan the default while others remain).
    clears_default_runtime: bool,
    install_root_decision: InstallRootDecision,
    /// Lemonade's runtime folder when its install record points inside this
    /// runtime's folder: a self-managed engine installs there while the runtime
    /// is active, so removing the folder removes that engine too.
    lemonade_install_inside: Option<PathBuf>,
    /// Whether this runtime's folder holds a Lemonade tree at all, installed or
    /// partly installed. Only then can an unreadable install record matter to
    /// this uninstall.
    holds_lemonade_tree: bool,
    /// The ComfyUI installed inside this runtime's folder, and the user data in
    /// it, when applying the plan removes the folder and so removes them too.
    /// `None` for an external or imported runtime, whose folder is never removed.
    comfyui_inside: Option<comfyui::InstalledInside>,
}

impl RuntimeUninstallPlan {
    fn will_remove_install_root(&self) -> bool {
        self.install_root_decision.should_remove() && self.manifest.install_root.exists()
    }
}

/// The line `runtimes uninstall` (and `storage remove-old-installs`, which
/// delegates to it) report about Lemonade's install record, or `None` when the
/// removed runtime had nothing to do with it.
///
/// Built from the outcome the record handling returned, so each claim is the one
/// that happened: "no longer recorded" only follows a record that was deleted,
/// and a record that could not be deleted or read says so and how to fix it.
pub(crate) fn lemonade_record_report_line(outcome: &RecordCleanup) -> Option<String> {
    match outcome {
        RecordCleanup::NotAffected => None,
        RecordCleanup::Cleared(lemonade) => Some(format!(
            "its install at {} was inside this runtime and was removed with it; \
             Lemonade is no longer recorded as installed",
            lemonade.display()
        )),
        RecordCleanup::Failed {
            runtime_dir,
            record,
            error,
        } => Some(format!(
            "its install at {} was inside this runtime and was removed with it, but \
             Lemonade's install record could not be deleted ({error}); delete {} \
             so Lemonade is not left pointing at files that are gone",
            runtime_dir.display(),
            record.display()
        )),
        RecordCleanup::Unreadable(error) => Some(format!(
            "Lemonade's install record could not be read ({error}), so it was not \
             checked against this runtime; `rocm engines install lemonade` rewrites it \
             and keeps a current Lemonade install"
        )),
    }
}

pub(crate) fn print_runtime_uninstall_plan(plan: &RuntimeUninstallPlan) {
    print!("{}", render_runtime_uninstall_plan(plan));
}

fn render_runtime_uninstall_plan(plan: &RuntimeUninstallPlan) -> String {
    let install_folder = if plan.will_remove_install_root() {
        format!(
            "{} (would be removed)",
            plan.manifest.install_root.display()
        )
    } else {
        match plan.install_root_decision {
            InstallRootDecision::Remove => "not present, nothing to remove".to_owned(),
            InstallRootDecision::ReadOnly => {
                "left untouched (external/read-only runtime)".to_owned()
            }
            InstallRootDecision::ManifestMismatch => {
                "left untouched (local runtime manifest did not match the registry)".to_owned()
            }
        }
    };

    let mut report = cli_report::ActionReport::new("runtime uninstall plan")
        .detail("runtime_id", &plan.manifest.runtime_id)
        .detail("runtime_key", &plan.manifest.runtime_key)
        .detail("registry_entry", plan.registry_path.display())
        .detail("install_folder", install_folder);
    if plan.clears_default_runtime {
        report = report.detail("default_runtime", "would be cleared");
    }
    if plan.will_remove_install_root()
        && let Some(lemonade) = plan.lemonade_install_inside.as_ref()
    {
        report = report.detail(
            "lemonade",
            format!(
                "its install at {} is inside this runtime folder and would be removed with it",
                lemonade.display()
            ),
        );
    }
    if plan.will_remove_install_root()
        && let Some(comfyui) = plan.comfyui_inside.as_ref()
    {
        for line in comfyui.plan_lines() {
            report = report.detail("comfyui", line);
        }
    }
    report.render()
}

pub(crate) fn plan_runtime_uninstall(
    paths: &AppPaths,
    config: &RocmCliConfig,
    selector: &str,
) -> Result<RuntimeUninstallPlan> {
    let manifests = therock::load_runtime_manifests(paths)?;
    let manifest = select_runtime_manifest(&manifests, selector)?.clone();
    let registry_path = runtime_manifest_path(paths, &manifest.runtime_key);
    let (was_active, clears_default_runtime) =
        active_and_default_state(config, &manifests, &manifest);
    let install_root_decision = should_remove_runtime_install_root(&manifest)?;
    let holds_lemonade_tree =
        rocm_engine_lemonade::install_tree_dirs(&rocm_engine_lemonade::install_tree_root(
            paths,
            Some(&manifest.install_root.join("engines")),
        ))
        .iter()
        .any(|part| part.exists());
    let lemonade_install_inside = rocm_engine_lemonade::recorded_runtime_dir(paths)
        .filter(|dir| rocm_core::runtime_path_is_same_or_inside(dir, &manifest.install_root));
    let comfyui_inside = if install_root_decision.should_remove() && manifest.install_root.exists()
    {
        comfyui::installed_inside(paths, &manifest)?
    } else {
        None
    };
    // Refused while the plan is made, so a dry run, the plan the confirmation
    // prompt re-derives and `storage remove-old-installs` all stop at a running
    // ComfyUI.
    if let Some(comfyui) = comfyui_inside.as_ref() {
        comfyui.refuse_while_running()?;
    }
    Ok(RuntimeUninstallPlan {
        manifest,
        registry_path,
        was_active,
        clears_default_runtime,
        install_root_decision,
        lemonade_install_inside,
        holds_lemonade_tree,
        comfyui_inside,
    })
}

/// Whether `manifest` is the runtime `config` has in use, and whether removing
/// it clears `config.default_runtime_id`: the default names this manifest's
/// `runtime_id` and either this manifest was the active one, or no other
/// install in `manifests` shares that id (the id is shared across side-by-side
/// installs, so removing one sibling does not by itself orphan the default
/// while others remain). `manifests` includes `manifest`.
fn active_and_default_state(
    config: &RocmCliConfig,
    manifests: &[therock::InstalledRuntimeManifest],
    manifest: &therock::InstalledRuntimeManifest,
) -> (bool, bool) {
    let was_active = current_runtime_manifest(config, manifests)
        .is_some_and(|current| current.runtime_key == manifest.runtime_key);
    let clears_default_runtime = config
        .default_runtime_id
        .as_deref()
        .is_some_and(|runtime_id| runtime_id.eq_ignore_ascii_case(&manifest.runtime_id))
        && (was_active
            || !manifests.iter().any(|other| {
                other.runtime_key != manifest.runtime_key
                    && other.runtime_id.eq_ignore_ascii_case(&manifest.runtime_id)
            }));
    (was_active, clears_default_runtime)
}

/// Re-derives the uninstall plan from disk and refuses to proceed if it no
/// longer matches what the user approved. The interactive confirmation this
/// guards can wait indefinitely; if another process activates a different
/// runtime or replaces the install folder while the prompt is open, applying
/// the stale plan could clear the wrong `active_runtime_key` or recursively
/// delete a folder that is no longer the one that was vetted as safe to
/// remove.
fn revalidate_runtime_uninstall_plan(
    paths: &AppPaths,
    config: &RocmCliConfig,
    plan: RuntimeUninstallPlan,
) -> Result<RuntimeUninstallPlan> {
    let fresh = plan_runtime_uninstall(paths, config, &plan.manifest.runtime_key)?;
    if fresh.manifest.runtime_id != plan.manifest.runtime_id
        || fresh.manifest.install_root != plan.manifest.install_root
        || fresh.was_active != plan.was_active
        || fresh.clears_default_runtime != plan.clears_default_runtime
        || fresh.install_root_decision != plan.install_root_decision
        || fresh
            .comfyui_inside
            .as_ref()
            .map(comfyui::InstalledInside::source_path)
            != plan
                .comfyui_inside
                .as_ref()
                .map(comfyui::InstalledInside::source_path)
    {
        bail!(
            "runtime state for {} changed while waiting for confirmation; re-run `rocm runtimes uninstall {}` to review the current plan before approving it",
            plan.manifest.runtime_key,
            plan.manifest.runtime_key
        );
    }
    Ok(fresh)
}

pub(crate) enum RuntimeUninstallConfirmation {
    Cancelled,
    // `RuntimeUninstallPlan`/`RocmCliConfig` are large; box them so the two
    // variants stay a similar size (clippy::large_enum_variant).
    Confirmed {
        plan: Box<RuntimeUninstallPlan>,
        config: Box<RocmCliConfig>,
    },
}

/// Runs the confirm-then-revalidate sequence used by an interactive
/// `runtimes uninstall`: waits for the caller-supplied confirmation, then
/// reloads config from disk and re-derives the plan against it, so a state
/// change that happened while the (potentially indefinite) prompt was open
/// cannot be applied against stale data.
pub(crate) fn confirm_and_revalidate_runtime_uninstall(
    paths: &AppPaths,
    plan: RuntimeUninstallPlan,
    confirm: impl FnOnce() -> Result<bool>,
) -> Result<RuntimeUninstallConfirmation> {
    if !confirm()? {
        return Ok(RuntimeUninstallConfirmation::Cancelled);
    }
    let config = RocmCliConfig::load(paths)?;
    let plan = revalidate_runtime_uninstall_plan(paths, &config, plan)?;
    Ok(RuntimeUninstallConfirmation::Confirmed {
        plan: Box::new(plan),
        config: Box::new(config),
    })
}

pub(crate) fn uninstall_runtime(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    selector: &str,
) -> Result<RuntimeUninstallResult> {
    let plan = plan_runtime_uninstall(paths, config, selector)?;
    apply_runtime_uninstall(paths, config, plan)
}

pub(crate) fn apply_runtime_uninstall(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    plan: RuntimeUninstallPlan,
) -> Result<RuntimeUninstallResult> {
    let RuntimeUninstallPlan {
        manifest,
        registry_path,
        was_active: _,
        clears_default_runtime: _,
        install_root_decision,
        lemonade_install_inside: _,
        holds_lemonade_tree,
        comfyui_inside: _,
    } = plan;

    let mut removed_install_root = None;
    let mut comfyui_removed = None;
    if install_root_decision.should_remove() && manifest.install_root.exists() {
        // The plan may be minutes old (the confirmation prompt) and may have
        // found no ComfyUI: what the folder holds and runs now is looked at
        // again, whatever the plan said, right before it is deleted. What
        // is reported as removed is what this found.
        comfyui_removed = comfyui::installed_inside(paths, &manifest)?;
        if let Some(now) = comfyui_removed.as_ref() {
            now.refuse_while_running()?;
        }
        fs::remove_dir_all(&manifest.install_root).with_context(|| {
            format!(
                "failed to remove runtime folder {} - the runtime registry entry has not \
                 been removed yet, so `rocm runtimes list` will still show this runtime as \
                 installed and pointing at this (now possibly partially deleted) folder \
                 until the removal succeeds",
                manifest.install_root.display()
            )
        })?;
        removed_install_root = Some(manifest.install_root.clone());
    }

    if registry_path.exists() {
        fs::remove_file(&registry_path).with_context(|| {
            format!(
                "failed to remove runtime registry entry {}",
                registry_path.display()
            )
        })?;
    }

    let (was_active, default_runtime_cleared) = forget_removed_runtime(paths, config, &manifest)?;

    // Decided from the folder actually removed, not from the plan: the record
    // is only stale once its files are gone.
    let lemonade_record = removed_install_root
        .as_deref()
        .map_or(RecordCleanup::NotAffected, |removed| {
            rocm_engine_lemonade::forget_install_record_inside(paths, removed)
        });
    // An unreadable record says nothing about this runtime unless the runtime
    // could have held Lemonade; otherwise the line would repeat on every runtime
    // uninstall for as long as the record stays unreadable.
    let lemonade_record = match lemonade_record {
        RecordCleanup::Unreadable(_) if !holds_lemonade_tree => RecordCleanup::NotAffected,
        other => other,
    };

    // Like Lemonade's record, cleared from the folder actually removed: the
    // records are only stale once the files they name are gone.
    let comfyui =
        removed_install_root
            .as_deref()
            .map_or_else(comfyui::Removal::default, |removed| {
                comfyui::forget_after_removal(paths, comfyui_removed.as_ref(), removed)
                    .unless_unreadable_without_comfyui(comfyui_removed.is_some())
            });

    Ok(RuntimeUninstallResult {
        runtime_id: manifest.runtime_id,
        runtime_key: manifest.runtime_key,
        registry_path,
        removed_install_root,
        lemonade_record,
        comfyui,
        read_only: manifest.read_only,
        manifest_mismatch: matches!(install_root_decision, InstallRootDecision::ManifestMismatch),
        was_active,
        default_runtime_cleared,
    })
}

/// Drop every reference the settings and the active-runtime marker hold to
/// the runtime whose registry entry was just removed, and return whether it
/// was the active runtime and whether the default runtime was cleared.
///
/// Both are decided here, from the settings on disk under the config lock, not
/// taken from the plan: the plan may be minutes old (the confirmation prompt,
/// the folder removal), another command may have activated a different runtime
/// meanwhile, and saving the copy the plan was made from would undo whatever
/// that command saved. The caller's `config` gets the settings as saved.
fn forget_removed_runtime(
    paths: &AppPaths,
    config: &mut RocmCliConfig,
    manifest: &therock::InstalledRuntimeManifest,
) -> Result<(bool, bool)> {
    let lock = RocmCliConfig::lock(paths)?;
    *config = lock.load()?;
    // The registry entry is gone, so it is added back for the decision the
    // plan made with it present.
    let mut manifests = therock::load_runtime_manifests(paths)?;
    manifests.retain(|other| other.runtime_key != manifest.runtime_key);
    manifests.push(manifest.clone());
    let (was_active, clears_default_runtime) =
        active_and_default_state(config, &manifests, manifest);

    let mut config_changed = false;
    if config
        .active_runtime_key
        .as_deref()
        .is_some_and(|runtime_key| runtime_key.eq_ignore_ascii_case(&manifest.runtime_key))
    {
        config.active_runtime_key = None;
        config_changed = true;
    }
    if config
        .previous_runtime_key
        .as_deref()
        .is_some_and(|runtime_key| runtime_key.eq_ignore_ascii_case(&manifest.runtime_key))
    {
        config.previous_runtime_key = None;
        config_changed = true;
    }
    if clears_default_runtime {
        config.default_runtime_id = None;
        config_changed = true;
    }
    if config
        .setup
        .therock_venv
        .as_ref()
        .is_some_and(|path| paths_equivalent(path, &manifest.install_root))
    {
        config.setup.therock_venv = None;
        config.setup.completed = false;
        config.onboarding_dismissed = false;
        config_changed = true;
    }
    if config_changed {
        lock.save(config)?;
    }

    if active_runtime_marker_matches(paths, &manifest.runtime_key)? {
        let marker_path = active_runtime_marker_path(paths);
        if marker_path.exists() {
            fs::remove_file(&marker_path).with_context(|| {
                format!(
                    "failed to remove active runtime marker {}",
                    marker_path.display()
                )
            })?;
        }
    } else {
        // The marker keeps naming the runtime in use; only a rollback target
        // that names the removed runtime is dropped, as the config already did.
        forget_active_runtime_rollback_target(paths, &manifest.runtime_key)?;
    }
    Ok((was_active, clears_default_runtime))
}

pub(crate) fn should_remove_runtime_install_root(
    manifest: &therock::InstalledRuntimeManifest,
) -> Result<InstallRootDecision> {
    if manifest.read_only || manifest.imported_from.is_some() {
        return Ok(InstallRootDecision::ReadOnly);
    }
    if !local_runtime_manifest_matches(manifest)? {
        return Ok(InstallRootDecision::ManifestMismatch);
    }
    ensure_runtime_install_root_is_safe_to_remove(&manifest.install_root)?;
    Ok(InstallRootDecision::Remove)
}

fn local_runtime_manifest_matches(manifest: &therock::InstalledRuntimeManifest) -> Result<bool> {
    let local_path = manifest.install_root.join(".rocm-cli-runtime.json");
    if !local_path.is_file() {
        return Ok(false);
    }
    let bytes = fs::read(&local_path)
        .with_context(|| format!("failed to read {}", local_path.display()))?;
    let local: therock::InstalledRuntimeManifest = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse {}", local_path.display()))?;
    Ok(local.runtime_key == manifest.runtime_key
        && local.runtime_id == manifest.runtime_id
        && paths_equivalent(&local.install_root, &manifest.install_root))
}

fn ensure_runtime_install_root_is_safe_to_remove(path: &Path) -> Result<()> {
    ensure_runtime_install_root_is_safe_to_remove_for_home(
        path,
        rocm_core::runtime_home_dir().as_deref(),
    )
}

/// [`ensure_runtime_install_root_is_safe_to_remove`] judged against `home`.
fn ensure_runtime_install_root_is_safe_to_remove_for_home(
    path: &Path,
    home: Option<&Path>,
) -> Result<()> {
    if path.as_os_str().is_empty() || path.parent().is_none() || path.file_name().is_none() {
        bail!(
            "refusing to remove unsafe runtime folder {}",
            path.display()
        );
    }
    // Belt and braces: a hand-edited or corrupted registry entry could point
    // `install_root` at a protected system location while still carrying a
    // matching in-tree `.rocm-cli-runtime.json`, slipping past
    // `local_runtime_manifest_matches`. `prune` already refuses these before
    // ever calling this function (see storage.rs); check it here too so the
    // runtime-folder rule (`rocm uninstall`'s own roots have their own) refuses
    // it for every caller, including a direct `runtimes uninstall <key>`.
    if let Some(why) = rocm_core::runtime_protected_location_for_home(path, home) {
        bail!(
            "refusing to remove runtime folder {} because it is {}",
            path.display(),
            why.describe()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_adopt::import_runtime_manifest;
    use crate::test_support::write_test_pip_runtime;
    use crate::tests::test_paths;

    /// While a runtime is active, `rocm serve` installs Lemonade inside that
    /// runtime's folder and records it there. Uninstalling the runtime deletes
    /// the folder; the record must go with it, or Lemonade keeps pointing at
    /// files that no longer exist. A record pointing elsewhere is left alone.
    #[test]
    fn runtime_uninstall_clears_a_lemonade_record_pointing_into_the_removed_folder() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-lemonade");
        let held = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-14-1",
            "therock-release:gfx1151",
            "7.14.1",
            20,
        )?;
        let other = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let tree = rocm_engine_lemonade::install_tree_root(
            &paths,
            Some(&held.install_root.join("engines")),
        );
        crate::test_support::plant_lemonade_tree(&tree, 16)?;
        crate::test_support::record_lemonade_install(&paths, &tree)?;
        let mut config = RocmCliConfig::default();

        // Removing a runtime that does not hold the tree keeps the record.
        let removed = uninstall_runtime(&paths, &mut config, &other.runtime_key)?;
        assert_eq!(removed.lemonade_record, RecordCleanup::NotAffected);
        assert_eq!(
            rocm_engine_lemonade::recorded_runtime_dir(&paths),
            Some(tree.join("runtime"))
        );

        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;
        assert_eq!(plan.lemonade_install_inside, Some(tree.join("runtime")));
        let removed = apply_runtime_uninstall(&paths, &mut config, plan)?;

        assert_eq!(
            removed.lemonade_record,
            RecordCleanup::Cleared(tree.join("runtime"))
        );
        assert!(!tree.exists());
        assert_eq!(rocm_engine_lemonade::recorded_runtime_dir(&paths), None);
        let line = lemonade_record_report_line(&removed.lemonade_record).unwrap();
        assert!(
            line.contains(&tree.join("runtime").display().to_string())
                && line.ends_with("Lemonade is no longer recorded as installed"),
            "{line}"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// `comfyui::source_swap::PRESERVED_SOURCE_ENTRIES` as the plan prints it,
    /// kept as text so the tests assert the exact line; that list is the owner,
    /// and a change to it fails the tests that use this.
    const COMFYUI_USER_DATA: &str =
        "models, user, output, input, custom_nodes, datasets, extra_model_paths.yaml";

    /// The two records rocm-cli keeps of ComfyUI, outside any runtime: the
    /// install's and the run's.
    fn comfyui_records(paths: &AppPaths) -> (PathBuf, PathBuf) {
        let app = paths.data_dir.join("apps").join("comfyui");
        (
            app.join("manifests").join("current.json"),
            app.join("state").join("running.json"),
        )
    }

    fn pip_runtime(paths: &AppPaths, key: &str) -> Result<therock::InstalledRuntimeManifest> {
        write_test_pip_runtime(paths, key, "therock-release:gfx1151", "7.14.1", 20)
    }

    /// `rocm comfyui install` puts ComfyUI's code and the user's models,
    /// workflows and outputs inside the runtime's folder, so removing the folder
    /// removes them. The plan must say so before the confirmation, and afterwards
    /// no record of ComfyUI may still point at the folder.
    #[test]
    fn runtime_uninstall_names_comfyui_and_its_data_and_clears_its_records() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Stopped)?;
        let (manifest_record, run_record) = comfyui_records(&paths);
        let mut config = RocmCliConfig::default();
        assert!(manifest_record.is_file() && run_record.is_file());

        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;
        let rendered = render_runtime_uninstall_plan(&plan);
        assert!(
            rendered.contains(&format!(
                "its install at {} is inside this runtime folder and would be removed with it",
                source.display()
            )),
            "{rendered}"
        );
        assert!(
            rendered.contains(&format!(
                "your ComfyUI data in {} ({COMFYUI_USER_DATA}) would be removed with it",
                source.display()
            )),
            "{rendered}"
        );
        // Describing the plan changes nothing.
        assert!(source.join("models").join("mine.txt").is_file());

        let removed = apply_runtime_uninstall(&paths, &mut config, plan)?;

        assert!(!held.install_root.exists());
        assert!(!manifest_record.exists(), "the install record dangles");
        assert!(!run_record.exists(), "the run record dangles");
        let lines = removed.comfyui.report_lines();
        for expected in [
            format!(
                "its install at {} was inside this runtime and was removed with it",
                source.display()
            ),
            format!(
                "your ComfyUI data in {} ({COMFYUI_USER_DATA}) was removed with it",
                source.display()
            ),
            "ComfyUI is no longer recorded as installed".to_owned(),
            "the saved record of the ComfyUI it ran was removed".to_owned(),
        ] {
            assert!(lines.contains(&expected), "missing `{expected}`: {lines:?}");
        }
        // The CLI's own view agrees: nothing is installed any more.
        let status = comfyui::render_status(&paths, &config)?;
        assert!(status.contains("installed: no"), "{status}");

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A running ComfyUI keeps writing into the folder and its code goes with
    /// it, so the uninstall refuses and names the command that stops it.
    /// Stopping it (which removes the run record) clears the refusal.
    #[test]
    fn runtime_uninstall_refuses_while_comfyui_runs_from_the_runtime() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-running");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Running)?;
        let (manifest_record, run_record) = comfyui_records(&paths);
        let mut config = RocmCliConfig::default();

        for error in [
            plan_runtime_uninstall(&paths, &config, &held.runtime_key).unwrap_err(),
            uninstall_runtime(&paths, &mut config, &held.runtime_key).unwrap_err(),
        ] {
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("ComfyUI is running from {}", source.display()))
                    && message.contains("Stop it with `rocm comfyui stop`")
                    && message.ends_with("Nothing was changed."),
                "{message}"
            );
        }
        // "Nothing was changed" is true.
        assert!(source.join("models").join("mine.txt").is_file());
        assert!(runtime_manifest_path(&paths, &held.runtime_key).is_file());
        assert!(manifest_record.is_file() && run_record.is_file());

        // What `rocm comfyui stop` does to the record it names.
        fs::remove_file(&run_record)?;
        uninstall_runtime(&paths, &mut config, &held.runtime_key)?;
        assert!(!held.install_root.exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The confirmation prompt can wait for minutes. A ComfyUI started from the
    /// folder meanwhile is refused when the approved plan is applied, and the
    /// approval is not carried over to a plan that names something else.
    #[test]
    fn runtime_uninstall_rechecks_for_a_running_comfyui_when_it_applies_the_plan() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-started-meanwhile");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::None)?;
        let mut config = RocmCliConfig::default();
        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;

        comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Running)?;
        let revalidated = revalidate_runtime_uninstall_plan(&paths, &config, plan.clone());
        assert!(
            format!("{:#}", revalidated.unwrap_err()).contains("rocm comfyui stop"),
            "the plan is re-derived with the running ComfyUI in it"
        );
        let error = apply_runtime_uninstall(&paths, &mut config, plan).unwrap_err();

        assert!(
            format!("{error:#}").contains("ComfyUI is running from"),
            "{error:#}"
        );
        assert!(source.join("models").join("mine.txt").is_file());
        assert!(runtime_manifest_path(&paths, &held.runtime_key).is_file());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A run record that cannot be read leaves it unknown whether a ComfyUI runs
    /// from a runtime that holds one, so that runtime is not removed; a runtime
    /// without ComfyUI is not held up by it.
    #[test]
    fn an_unreadable_run_record_holds_up_only_a_runtime_that_holds_comfyui() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-unreadable-run");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let bare = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::None)?;
        // Something that is not a file at the run record's path: read as an
        // error, not as a record that cannot be parsed.
        let (_, run_record) = comfyui_records(&paths);
        fs::create_dir_all(&run_record)?;
        let mut config = RocmCliConfig::default();

        uninstall_runtime(&paths, &mut config, &bare.runtime_key)?;
        let error = uninstall_runtime(&paths, &mut config, &held.runtime_key).unwrap_err();

        assert!(
            format!("{error:#}").contains(&run_record.display().to_string()),
            "{error:#}"
        );
        assert!(held.install_root.is_dir());
        assert!(!bare.install_root.exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A ComfyUI installed into the runtime while the prompt is open was not in
    /// the plan the user approved, so the plan is refused rather than applied.
    #[test]
    fn runtime_uninstall_revalidation_detects_a_comfyui_installed_meanwhile() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-installed-meanwhile");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let config = RocmCliConfig::default();
        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;
        assert!(plan.comfyui_inside.is_none());

        comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::None)?;
        let error = revalidate_runtime_uninstall_plan(&paths, &config, plan).unwrap_err();

        assert!(
            format!("{error:#}").contains("changed while waiting for confirmation"),
            "{error:#}"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A run record that cannot be parsed names no process, so whether a ComfyUI
    /// runs from the folder is unknown, and the removal would delete its code and
    /// the user's data under it. The uninstall refuses, as for a running
    /// ComfyUI, and names the command that moves the record aside. A runtime
    /// that holds no ComfyUI is not held up by it.
    #[test]
    fn runtime_uninstall_refuses_when_the_run_record_cannot_be_parsed() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-unknown-run");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let bare = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Running)?;
        let (manifest_record, run_record) = comfyui_records(&paths);
        fs::write(&run_record, b"{ not json at all")?;
        let mut config = RocmCliConfig::default();

        for error in [
            plan_runtime_uninstall(&paths, &config, &held.runtime_key).unwrap_err(),
            uninstall_runtime(&paths, &mut config, &held.runtime_key).unwrap_err(),
        ] {
            let message = format!("{error:#}");
            assert!(
                message.contains("whether that ComfyUI is running is unknown")
                    && message.contains("run `rocm comfyui stop`")
                    && message.ends_with("then try again. Nothing was changed."),
                "{message}"
            );
        }
        assert!(held.install_root.is_dir());
        assert!(source.join("models").join("mine.txt").is_file());
        assert!(manifest_record.is_file() && run_record.is_file());

        // A runtime without a ComfyUI is not held up by the record.
        uninstall_runtime(&paths, &mut config, &bare.runtime_key)?;
        assert!(!bare.install_root.exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The check runs again when the plan is applied, whatever the plan found: a
    /// ComfyUI installed and started in the folder after a plan that saw none is
    /// still refused, and one that is installed but not running is named in what
    /// the removal reports.
    #[test]
    fn apply_checks_the_folder_again_when_the_plan_saw_no_comfyui() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-after-plan");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let mut config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;
        assert!(plan.comfyui_inside.is_none());
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Running)?;

        let error = apply_runtime_uninstall(&paths, &mut config, plan).unwrap_err();

        assert!(
            format!("{error:#}").contains(&format!("ComfyUI is running from {}", source.display())),
            "{error:#}"
        );
        assert!(held.install_root.is_dir());
        assert!(source.join("models").join("mine.txt").is_file());
        assert!(runtime_manifest_path(&paths, &held.runtime_key).is_file());

        // The ComfyUI has exited by the time an old plan is applied: the
        // removal goes through and reports the ComfyUI it found.
        let (manifest_record, run_record) = comfyui_records(&paths);
        fs::remove_file(&run_record)?;
        let plan = plan_runtime_uninstall(&paths, &config, &held.runtime_key)?;
        assert!(plan.comfyui_inside.is_some());
        let stale = RuntimeUninstallPlan {
            comfyui_inside: None,
            ..plan
        };
        let removed = apply_runtime_uninstall(&paths, &mut config, stale)?;

        assert!(!held.install_root.exists());
        assert!(!manifest_record.exists());
        assert!(
            removed
                .comfyui
                .report_lines()
                .iter()
                .any(|line| line.contains("was inside this runtime and was removed with it")),
            "{:?}",
            removed.comfyui.report_lines()
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// Records that name another runtime's ComfyUI stay, and a runtime without
    /// ComfyUI has nothing to say about it.
    #[test]
    fn runtime_uninstall_leaves_the_records_of_a_comfyui_in_another_runtime() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-elsewhere");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let bare = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let source = comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::Stopped)?;
        let (manifest_record, run_record) = comfyui_records(&paths);
        let mut config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &bare.runtime_key)?;
        assert!(!render_runtime_uninstall_plan(&plan).contains("  comfyui: "));
        let removed = apply_runtime_uninstall(&paths, &mut config, plan)?;

        assert!(!bare.install_root.exists());
        assert_eq!(removed.comfyui, comfyui::Removal::default());
        assert_eq!(removed.comfyui.report_lines(), Vec::<String>::new());
        assert!(manifest_record.is_file() && run_record.is_file());
        assert!(source.join("models").join("mine.txt").is_file());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// An external or imported runtime's folder is never removed, so its
    /// ComfyUI is not named as removed, a running one does not stop the
    /// unregistering, and the records that name the folder stay true.
    #[test]
    fn runtime_uninstall_of_a_read_only_runtime_leaves_its_comfyui_and_records() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-read-only");
        let manifest = pip_runtime(&paths, "external-pip-gfx120x-all-7-13-0")?;
        let exported_manifest = root.join("external-runtime.json");
        fs::write(&exported_manifest, serde_json::to_vec_pretty(&manifest)?)?;
        fs::remove_file(runtime_manifest_path(&paths, &manifest.runtime_key))?;
        fs::remove_file(manifest.install_root.join(".rocm-cli-runtime.json"))?;
        import_runtime_manifest(&paths, &exported_manifest, false)?;
        let source = comfyui::plant_for_test(&paths, &manifest, comfyui::PlantedRun::Running)?;
        let (manifest_record, run_record) = comfyui_records(&paths);
        let mut config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        assert!(!render_runtime_uninstall_plan(&plan).contains("  comfyui: "));
        let removed = apply_runtime_uninstall(&paths, &mut config, plan)?;

        assert!(removed.read_only);
        assert_eq!(removed.comfyui.report_lines(), Vec::<String>::new());
        assert!(source.join("models").join("mine.txt").is_file());
        assert!(manifest_record.is_file() && run_record.is_file());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A record that cannot be parsed may name the folder being removed, so when
    /// the runtime held a ComfyUI the uninstall says it could not check it and
    /// leaves the file; a runtime that held none does not repeat the line.
    #[test]
    fn runtime_uninstall_reports_a_comfyui_record_it_could_not_read() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-comfyui-unreadable");
        let held = pip_runtime(&paths, "release-pip-gfx1151-7-14-1")?;
        let bare = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        comfyui::plant_for_test(&paths, &held, comfyui::PlantedRun::None)?;
        let (manifest_record, _) = comfyui_records(&paths);
        fs::write(&manifest_record, b"{ not json")?;
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &bare.runtime_key)?;
        assert_eq!(removed.comfyui.report_lines(), Vec::<String>::new());

        let removed = uninstall_runtime(&paths, &mut config, &held.runtime_key)?;
        let lines = removed.comfyui.report_lines();
        assert!(
            lines.iter().any(|line| line.contains(&format!(
                "ComfyUI's record {} could not be read",
                manifest_record.display()
            )) && line
                .contains("so it was not checked against this runtime")),
            "{lines:?}"
        );
        assert!(manifest_record.is_file(), "an unreadable record is kept");

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// Removing the rollback target forgets it in both places that record it.
    /// The config already lost it; the active-runtime marker kept naming it as
    /// previous, and storage retention reads that field as a runtime to hold.
    /// The marker must still name the runtime in use, unchanged.
    #[test]
    fn uninstalling_the_rollback_target_clears_it_from_the_active_marker() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-rollback-target-marker");
        let previous = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let active = write_test_pip_runtime(
            &paths,
            "nightly-pip-gfx1151-7-14-0a1",
            "therock-nightly:gfx1151",
            "7.14.0a1",
            20,
        )?;
        let mut config = RocmCliConfig::default();
        crate::runtimes_cmd::activate_runtime(&paths, &mut config, &previous.runtime_key)?;
        crate::runtimes_cmd::activate_runtime(&paths, &mut config, &active.runtime_key)?;
        let read_marker = || -> Result<crate::runtime_registry::ActiveRuntimeMarker> {
            Ok(serde_json::from_slice(&fs::read(
                active_runtime_marker_path(&paths),
            )?)?)
        };
        let before = read_marker()?;
        assert_eq!(
            before.previous_runtime_key.as_deref(),
            Some(previous.runtime_key.as_str())
        );

        uninstall_runtime(&paths, &mut config, &previous.runtime_key)?;

        let after = read_marker()?;
        assert_eq!(after.previous_runtime_key, None, "{after:?}");
        assert_eq!(after.previous_runtime_id, None, "{after:?}");
        assert_eq!(after.runtime_key, before.runtime_key);
        assert_eq!(after.runtime_id, before.runtime_id);
        assert_eq!(after.manifest_path, before.manifest_path);
        assert_eq!(after.install_root, before.install_root);
        assert_eq!(after.activated_at_unix_ms, before.activated_at_unix_ms);
        assert_eq!(config.previous_runtime_key, None);
        assert_eq!(
            config.active_runtime_key.as_deref(),
            Some(active.runtime_key.as_str())
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The config and the marker record the rollback target separately and can
    /// disagree: here the config has already let it go while the marker still
    /// names it. Uninstalling that runtime must clear it from the marker anyway,
    /// leaving the runtime in use as it was.
    #[test]
    fn uninstall_clears_a_rollback_target_only_the_marker_still_names() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-marker-only-rollback-target");
        let previous = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let active = write_test_pip_runtime(
            &paths,
            "nightly-pip-gfx1151-7-14-0a1",
            "therock-nightly:gfx1151",
            "7.14.0a1",
            20,
        )?;
        let mut config = RocmCliConfig::default();
        crate::runtimes_cmd::activate_runtime(&paths, &mut config, &previous.runtime_key)?;
        crate::runtimes_cmd::activate_runtime(&paths, &mut config, &active.runtime_key)?;
        assert_eq!(
            config.previous_runtime_key.as_deref(),
            Some(previous.runtime_key.as_str())
        );
        // Saved: the uninstall reads the settings from disk, under the config
        // lock, not from the copy passed to it.
        config.previous_runtime_key = None;
        config.save(&paths)?;
        let read_marker = || -> Result<crate::runtime_registry::ActiveRuntimeMarker> {
            Ok(serde_json::from_slice(&fs::read(
                active_runtime_marker_path(&paths),
            )?)?)
        };
        let before = read_marker()?;
        assert_eq!(
            before.previous_runtime_key.as_deref(),
            Some(previous.runtime_key.as_str())
        );
        assert_eq!(RocmCliConfig::load(&paths)?.previous_runtime_key, None);

        uninstall_runtime(&paths, &mut config, &previous.runtime_key)?;

        let after = read_marker()?;
        assert_eq!(after.previous_runtime_key, None, "{after:?}");
        assert_eq!(after.previous_runtime_id, None, "{after:?}");
        assert_eq!(after.runtime_key, before.runtime_key);
        assert_eq!(after.runtime_id, before.runtime_id);
        assert_eq!(after.manifest_path, before.manifest_path);
        assert_eq!(after.install_root, before.install_root);
        assert_eq!(after.activated_at_unix_ms, before.activated_at_unix_ms);
        assert_eq!(
            config.active_runtime_key.as_deref(),
            Some(active.runtime_key.as_str())
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// Something other than a file at the marker path is not a marker: the
    /// active-runtime check reads it as no marker, and so must the rollback-target
    /// step, or uninstalling an unrelated runtime fails after its folder and
    /// registry entry are already gone.
    #[test]
    fn uninstall_treats_a_folder_at_the_marker_path_as_no_marker() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-marker-path-is-a-folder");
        let runtime = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let marker_path = active_runtime_marker_path(&paths);
        fs::create_dir_all(&marker_path)?;
        let mut config = RocmCliConfig::default();

        uninstall_runtime(&paths, &mut config, &runtime.runtime_key)?;

        assert!(!runtime.install_root.exists());
        assert!(!runtime_manifest_path(&paths, &runtime.runtime_key).exists());
        assert!(marker_path.is_dir());
        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// A record that cannot be read may well name the runtime being removed, so
    /// the uninstall cannot tell whether it is left dangling. When the runtime
    /// held a Lemonade tree it must say so rather than treat the record as
    /// absent, name the cheap command that rewrites it (a plain
    /// `rocm engines install lemonade`, shown to do so by
    /// `a_plain_install_replaces_a_corrupt_record_and_keeps_the_current_tree` in
    /// the engine), not the wiping `--reinstall`, and leave the file alone.
    #[test]
    fn runtime_uninstall_reports_a_lemonade_record_it_could_not_read() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-lemonade-unreadable");
        let held = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-14-1",
            "therock-release:gfx1151",
            "7.14.1",
            20,
        )?;
        crate::test_support::plant_lemonade_tree(
            &rocm_engine_lemonade::install_tree_root(
                &paths,
                Some(&held.install_root.join("engines")),
            ),
            16,
        )?;
        let record = paths.engine_manifests_dir("lemonade").join("runtime.json");
        fs::create_dir_all(record.parent().expect("record has a parent"))?;
        fs::write(&record, b"{ not json")?;
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &held.runtime_key)?;

        assert!(
            matches!(removed.lemonade_record, RecordCleanup::Unreadable(_)),
            "{:?}",
            removed.lemonade_record
        );
        let line = lemonade_record_report_line(&removed.lemonade_record).unwrap();
        assert!(line.contains("could not be read"), "{line}");
        assert!(
            line.contains("`rocm engines install lemonade` rewrites it"),
            "{line}"
        );
        assert!(!line.contains("--reinstall"), "{line}");
        assert!(record.exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// The same unreadable record must not be reported on a runtime that never
    /// held Lemonade: nothing about that uninstall depends on it, and the line
    /// would otherwise repeat on every runtime uninstall.
    #[test]
    fn an_unreadable_lemonade_record_is_not_reported_for_a_runtime_without_lemonade() -> Result<()>
    {
        let (root, paths) = test_paths("runtime-uninstall-lemonade-unrelated");
        let runtime = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-14-1",
            "therock-release:gfx1151",
            "7.14.1",
            20,
        )?;
        let record = paths.engine_manifests_dir("lemonade").join("runtime.json");
        fs::create_dir_all(record.parent().expect("record has a parent"))?;
        fs::write(&record, b"{ not json")?;
        let mut config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &runtime.runtime_key)?;
        assert!(!plan.holds_lemonade_tree);
        let removed = apply_runtime_uninstall(&paths, &mut config, plan)?;

        assert_eq!(removed.lemonade_record, RecordCleanup::NotAffected);
        assert_eq!(lemonade_record_report_line(&removed.lemonade_record), None);
        assert!(
            removed.removed_install_root.is_some(),
            "the runtime was removed"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    /// Each outcome's line says only what happened. A failed deletion must
    /// name the record to delete and must not claim Lemonade is no longer
    /// recorded; no outcome for an unrelated runtime prints anything. (That
    /// deleting the named record really clears the condition is shown by
    /// `a_record_that_cannot_be_deleted_is_reported_not_swallowed` in the
    /// engine.)
    #[test]
    fn the_lemonade_record_line_matches_what_happened() {
        assert_eq!(
            lemonade_record_report_line(&RecordCleanup::NotAffected),
            None
        );
        let cleared =
            lemonade_record_report_line(&RecordCleanup::Cleared(PathBuf::from("/rt/lemonade")))
                .unwrap();
        assert!(
            cleared.contains("no longer recorded as installed"),
            "{cleared}"
        );
        let failed = lemonade_record_report_line(&RecordCleanup::Failed {
            runtime_dir: PathBuf::from("/rt/lemonade"),
            record: PathBuf::from("/data/engines/lemonade/manifests/runtime.json"),
            error: "sharing violation".to_owned(),
        })
        .unwrap();
        assert!(failed.contains("sharing violation"), "{failed}");
        assert!(
            failed.contains("delete /data/engines/lemonade/manifests/runtime.json"),
            "{failed}"
        );
        assert!(!failed.contains("no longer recorded"), "{failed}");
    }

    #[test]
    fn runtime_uninstall_unregisters_read_only_runtime_without_deleting_external_root() -> Result<()>
    {
        let (root, paths) = test_paths("runtime-uninstall-read-only");
        let manifest = write_test_pip_runtime(
            &paths,
            "external-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let exported_manifest = root.join("external-runtime.json");
        fs::write(&exported_manifest, serde_json::to_vec_pretty(&manifest)?)?;
        fs::remove_file(runtime_manifest_path(&paths, &manifest.runtime_key))?;
        fs::remove_file(manifest.install_root.join(".rocm-cli-runtime.json"))?;
        import_runtime_manifest(&paths, &exported_manifest, false)?;
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)?;

        assert_eq!(removed.runtime_key, manifest.runtime_key);
        assert!(removed.read_only);
        assert_eq!(removed.removed_install_root, None);
        assert!(manifest.install_root.exists());
        assert!(!runtime_manifest_path(&paths, &manifest.runtime_key).exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_removes_rocm_cli_managed_custom_prefix_root() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-prefix");
        let mut manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let prefix_root = root.join("user-chosen-prefix");
        fs::rename(&manifest.install_root, &prefix_root)?;
        manifest.install_root = prefix_root.clone();
        let python = prefix_root
            .join(if cfg!(windows) { "Scripts" } else { "bin" })
            .join(if cfg!(windows) {
                "python.exe"
            } else {
                "python"
            });
        manifest.python_executable = Some(python.display().to_string());
        fs::write(
            runtime_manifest_path(&paths, &manifest.runtime_key),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        fs::write(
            prefix_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)?;

        assert_eq!(
            removed.removed_install_root.as_deref(),
            Some(prefix_root.as_path())
        );
        assert!(!prefix_root.exists());
        assert!(!runtime_manifest_path(&paths, &manifest.runtime_key).exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_leaves_folder_on_local_manifest_mismatch() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-manifest-mismatch");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        fs::remove_file(manifest.install_root.join(".rocm-cli-runtime.json"))?;
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)?;

        assert!(removed.manifest_mismatch);
        assert!(!removed.read_only);
        assert_eq!(removed.removed_install_root, None);
        assert!(manifest.install_root.exists());
        assert!(!runtime_manifest_path(&paths, &manifest.runtime_key).exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn ensure_runtime_install_root_rejects_protected_system_path() {
        // `prune` (storage.rs) refuses a runtime whose folder sits in a
        // protected system location before it ever calls
        // `should_remove_runtime_install_root`. A hand-edited or corrupted
        // registry entry could point a direct `runtimes uninstall <key>`
        // manifest's `install_root` at the same kind of path while still
        // carrying a matching in-tree `.rocm-cli-runtime.json`, slipping past
        // `local_runtime_manifest_matches`. The runtime-folder rule for
        // "may ROCm CLI delete this folder?" must refuse it too, regardless
        // of caller.
        let protected = if cfg!(windows) {
            PathBuf::from("C:/Windows/rocm-cli-test-runtime")
        } else {
            PathBuf::from("/etc/rocm-cli-test-runtime")
        };

        let err = ensure_runtime_install_root_is_safe_to_remove(&protected)
            .expect_err("protected system path must be refused");
        assert!(err.to_string().contains("protected system location"));
    }

    /// `rocm runtimes uninstall` and `rocm storage remove-old-installs` judge a
    /// runtime folder by the runtime-folder rule (`runtime_protected_location`),
    /// which refuses the home folder as `rocm uninstall`'s own rule does, so a
    /// runtime whose `install_root` is the home folder itself (`--prefix ~`) is
    /// refused — and the refusal says it is the home folder, not a system
    /// location.
    #[test]
    fn ensure_runtime_install_root_refuses_the_home_folder_by_name() {
        // A fixed home, so the check cannot fall back to some other refusal
        // on a host whose home is `/`.
        let home = Path::new("/home/alice");
        let err = ensure_runtime_install_root_is_safe_to_remove_for_home(home, Some(home))
            .expect_err("the home folder must be refused");
        assert_eq!(
            err.to_string(),
            "refusing to remove runtime folder /home/alice because it is your home folder"
        );
        // The real gate consults the real home.
        let real_home = rocm_core::runtime_home_dir().expect("a home directory");
        if real_home.parent().is_some() {
            let err = ensure_runtime_install_root_is_safe_to_remove(&real_home)
                .expect_err("the real home folder must be refused");
            assert!(err.to_string().ends_with("is your home folder"), "{err}");
        }
    }

    /// The refusal above stops a real `rocm runtimes uninstall` before it
    /// touches anything: a runtime whose matching in-tree manifest says its
    /// folder is the home folder is refused, and the folder, its files and its
    /// registry entry are all still there afterwards. Home is pointed at the
    /// runtime's own sandbox folder, under the process-wide env locks.
    #[test]
    fn runtime_uninstall_of_a_runtime_in_the_home_folder_is_refused_and_removes_nothing()
    -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-home-folder");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let home = manifest.install_root.clone();
        let registry = runtime_manifest_path(&paths, &manifest.runtime_key);
        let mut config = RocmCliConfig::default();
        let result = {
            let _process_env = crate::test_support::PROCESS_ENV_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut env = crate::tests::ScopedTestEnv::new();
            env.set("HOME", &home.display().to_string());
            env.set("USERPROFILE", &home.display().to_string());
            uninstall_runtime(&paths, &mut config, &manifest.runtime_key)
        };
        let folder_kept = home.join(".rocm-cli-runtime.json").is_file()
            && manifest
                .python_executable
                .as_deref()
                .is_some_and(|python| Path::new(python).is_file());
        let registry_kept = registry.is_file();
        let _ = fs::remove_dir_all(&root);
        let err = result.expect_err("a runtime in the home folder must be refused");
        assert!(
            err.to_string().ends_with("because it is your home folder"),
            "{err}"
        );
        assert!(folder_kept, "the home folder's contents were removed");
        assert!(registry_kept, "the registry entry was removed");
        Ok(())
    }

    /// The gate above is the last thing between a registry entry and
    /// `fs::remove_dir_all`, and the path it is handed is text somebody else
    /// wrote. One folder has many spellings, so the refusal has to survive all
    /// of them — a trailing separator, a doubled one, a `.`, or a `..` that
    /// walks back out of the user's home directory. Each of these names `/etc`.
    #[test]
    #[cfg(unix)]
    fn ensure_runtime_install_root_rejects_every_spelling_of_a_protected_path() {
        let home = rocm_core::runtime_home_dir().expect("a home directory");
        let home = home.display().to_string();
        let spellings = [
            "/etc/".to_owned(),
            "//etc".to_owned(),
            "/./etc".to_owned(),
            "/etc/.".to_owned(),
            format!("{home}/../../etc"),
        ];

        let accepted: Vec<String> = spellings
            .into_iter()
            .filter(|text| ensure_runtime_install_root_is_safe_to_remove(Path::new(text)).is_ok())
            .collect();

        assert!(
            accepted.is_empty(),
            "accepted as safe to recursively delete: {accepted:?}"
        );
    }

    #[test]
    fn plan_runtime_uninstall_does_not_mutate() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-plan-dry-run");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;

        assert!(plan.will_remove_install_root());
        assert!(manifest.install_root.exists());
        assert!(runtime_manifest_path(&paths, &manifest.runtime_key).exists());

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_revalidation_detects_install_root_change() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-revalidate-install-root");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        assert!(plan.will_remove_install_root());

        // Simulate another process relocating this runtime's install root
        // while the uninstall confirmation prompt was waiting on the user.
        let relocated_root = paths
            .data_dir
            .join("runtimes")
            .join("wheel")
            .join("relocated-install-root");
        fs::rename(&manifest.install_root, &relocated_root)?;
        let mut relocated_manifest = manifest.clone();
        relocated_manifest.install_root = relocated_root.clone();
        fs::write(
            relocated_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&relocated_manifest)?,
        )?;
        fs::write(
            runtime_manifest_path(&paths, &manifest.runtime_key),
            serde_json::to_vec_pretty(&relocated_manifest)?,
        )?;

        let result = revalidate_runtime_uninstall_plan(&paths, &config, plan);
        assert!(
            result.is_err(),
            "revalidation should refuse a plan whose install_root moved since it was shown"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_revalidation_detects_runtime_id_change() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-revalidate-runtime-id");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        assert!(plan.will_remove_install_root());

        // Simulate another process re-registering this runtime_key under a
        // different runtime_id while the uninstall confirmation prompt was
        // waiting on the user. Both the registry entry and the local marker
        // are updated together so `install_root_decision` stays `Remove` and
        // only `runtime_id` differs from the plan the user approved.
        let mut relabeled_manifest = manifest.clone();
        relabeled_manifest.runtime_id = "therock-release:gfx120X-all-relabeled".to_owned();
        fs::write(
            manifest.install_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&relabeled_manifest)?,
        )?;
        fs::write(
            runtime_manifest_path(&paths, &manifest.runtime_key),
            serde_json::to_vec_pretty(&relabeled_manifest)?,
        )?;

        let result = revalidate_runtime_uninstall_plan(&paths, &config, plan);
        assert!(
            result.is_err(),
            "revalidation should refuse a plan whose runtime_id changed since it was shown"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_revalidation_detects_was_active_change() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-revalidate-was-active");
        let target = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let other = write_test_pip_runtime(
            &paths,
            "release-pip-gfx110x-all-7-12-0",
            "therock-release:gfx110X-all",
            "7.12.0",
            10,
        )?;
        let mut config = RocmCliConfig {
            active_runtime_key: Some(other.runtime_key),
            ..RocmCliConfig::default()
        };

        let plan = plan_runtime_uninstall(&paths, &config, &target.runtime_key)?;
        assert!(!plan.was_active);

        // Simulate another process activating the target runtime while the
        // uninstall confirmation prompt was waiting on the user.
        config.active_runtime_key = Some(target.runtime_key);
        config.save(&paths)?;

        let result = revalidate_runtime_uninstall_plan(&paths, &config, plan);
        assert!(
            result.is_err(),
            "revalidation should refuse a plan whose was_active changed since it was shown"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_revalidation_detects_clears_default_runtime_change() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-revalidate-clears-default");
        let shared_runtime_id = "therock-release:gfx120X-all";
        let target = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            shared_runtime_id,
            "7.13.0",
            20,
        )?;
        let other = write_test_pip_runtime(
            &paths,
            "release-pip-gfx110x-all-7-12-0",
            "therock-release:gfx110X-all",
            "7.12.0",
            10,
        )?;
        let config = RocmCliConfig {
            default_runtime_id: Some(shared_runtime_id.to_owned()),
            active_runtime_key: Some(other.runtime_key),
            ..RocmCliConfig::default()
        };

        let plan = plan_runtime_uninstall(&paths, &config, &target.runtime_key)?;
        assert!(!plan.was_active);
        assert!(
            plan.clears_default_runtime,
            "target is the only install with the stale default runtime_id"
        );

        // Simulate another process installing a sibling that shares the
        // target's runtime_id while the uninstall confirmation prompt was
        // waiting on the user; the default would then survive on that
        // sibling instead of being cleared.
        write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-1",
            shared_runtime_id,
            "7.13.1",
            30,
        )?;

        let result = revalidate_runtime_uninstall_plan(&paths, &config, plan);
        assert!(
            result.is_err(),
            "revalidation should refuse a plan whose clears_default_runtime changed since it was shown"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_revalidation_detects_install_root_decision_change() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-revalidate-install-root-decision");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        assert_eq!(plan.install_root_decision, InstallRootDecision::Remove);

        // Simulate another process overwriting the in-tree marker with one
        // for a different install while the uninstall confirmation prompt
        // was waiting on the user; the registry entry (and thus runtime_id
        // and install_root) is left untouched, so only install_root_decision
        // should differ from the plan the user approved.
        let mut mismatched_marker = manifest.clone();
        mismatched_marker.runtime_key = "some-other-runtime-key".to_owned();
        fs::write(
            manifest.install_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&mismatched_marker)?,
        )?;

        let result = revalidate_runtime_uninstall_plan(&paths, &config, plan);
        assert!(
            result.is_err(),
            "revalidation should refuse a plan whose install_root_decision changed since it was shown"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn confirm_and_revalidate_runtime_uninstall_refuses_state_changed_during_confirmation()
    -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-confirm-and-revalidate-wiring");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let config = RocmCliConfig::default();
        config.save(&paths)?;

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        assert!(plan.will_remove_install_root());

        // The injected "confirm" closure plays the role of the user
        // approving the prompt; it relocates the install root before
        // returning, simulating another process racing the confirmation
        // exactly as `runtime_uninstall_revalidation_detects_install_root_change`
        // does for the leaf function. This exercises the actual
        // confirm -> reload-config -> revalidate wiring, not just the
        // revalidation function in isolation: if the reload/revalidate
        // calls were ever dropped from `confirm_and_revalidate_runtime_uninstall`,
        // the call would silently succeed on the stale plan and this
        // test's `result.is_err()` assertion below would fail, catching
        // the regression.
        let relocated_root = paths
            .data_dir
            .join("runtimes")
            .join("wheel")
            .join("relocated-install-root");
        let install_root = manifest.install_root.clone();
        let runtime_key = manifest.runtime_key.clone();
        let paths_for_confirm = paths.clone();
        let result = confirm_and_revalidate_runtime_uninstall(&paths, plan, move || {
            fs::rename(&install_root, &relocated_root)?;
            let mut relocated_manifest = manifest.clone();
            relocated_manifest.install_root = relocated_root.clone();
            fs::write(
                relocated_root.join(".rocm-cli-runtime.json"),
                serde_json::to_vec_pretty(&relocated_manifest)?,
            )?;
            fs::write(
                runtime_manifest_path(&paths_for_confirm, &runtime_key),
                serde_json::to_vec_pretty(&relocated_manifest)?,
            )?;
            Ok(true)
        });

        assert!(
            result.is_err(),
            "confirm_and_revalidate_runtime_uninstall must refuse to proceed when the runtime \
             state changed while the confirmation callback was running"
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn runtime_uninstall_clears_default_runtime_id_for_last_sibling_even_when_not_active()
    -> Result<()> {
        // `runtime_id` is shared across side-by-side installs of the same
        // release, while `runtime_key` is unique per install and
        // `config.default_runtime_id` tracks by the shared `runtime_id`,
        // independently of `config.active_runtime_key`. A stale
        // `default_runtime_id` left over from before a *different* runtime
        // was activated must still be cleared once its last remaining
        // sibling is uninstalled — even though that sibling is not, and
        // never was, the active runtime (`was_active` is pinned to the
        // unrelated active runtime and never falls back to the
        // default-id-uniqueness check while that active runtime is still
        // installed).
        let (root, paths) = test_paths("runtime-uninstall-shared-default-id");
        let shared_runtime_id = "therock-release:gfx120X-all";
        let manifest_a = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0-a",
            shared_runtime_id,
            "7.13.0",
            20,
        )?;
        let manifest_b = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0-b",
            shared_runtime_id,
            "7.13.0",
            21,
        )?;
        let active_manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-14-0",
            "therock-release:gfx1151",
            "7.14.0",
            22,
        )?;
        // `default_runtime_id` is stale, left over from before
        // `active_manifest` was activated; `active_runtime_key` now points
        // at a manifest with a completely different `runtime_id`.
        let mut config = RocmCliConfig {
            default_runtime_id: Some(shared_runtime_id.to_owned()),
            active_runtime_key: Some(active_manifest.runtime_key.clone()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;

        // Removing the first sibling leaves the other one behind, so the
        // stale default (which still resolves to a real, remaining install)
        // must not be cleared.
        let plan_b = plan_runtime_uninstall(&paths, &config, &manifest_b.runtime_key)?;
        assert!(!plan_b.was_active);
        assert!(!plan_b.clears_default_runtime);
        let removed_b = uninstall_runtime(&paths, &mut config, &manifest_b.runtime_key)?;
        assert!(!removed_b.was_active);
        assert!(!removed_b.default_runtime_cleared);
        assert_eq!(
            config.default_runtime_id.as_deref(),
            Some(shared_runtime_id)
        );

        // Removing the last remaining sibling must clear the stale default
        // even though this install was never the active one, and
        // `active_runtime_key` still points at the unrelated, still-installed
        // `active_manifest` throughout.
        let plan_a = plan_runtime_uninstall(&paths, &config, &manifest_a.runtime_key)?;
        assert!(!plan_a.was_active);
        assert!(plan_a.clears_default_runtime);
        let removed_a = uninstall_runtime(&paths, &mut config, &manifest_a.runtime_key)?;
        assert!(!removed_a.was_active);
        assert!(removed_a.default_runtime_cleared);
        assert_eq!(config.default_runtime_id, None);
        assert_eq!(
            config.active_runtime_key.as_deref(),
            Some(active_manifest.runtime_key.as_str())
        );

        let _ = fs::remove_dir_all(root);
        Ok(())
    }

    // ── Settings changed while an uninstall ran ────────────────────

    /// Two installed runtimes, `old` activated and then `new`, so `new` is the
    /// active runtime and `old` its rollback target, in the settings on disk.
    fn two_activated_runtimes(
        paths: &AppPaths,
    ) -> Result<(
        therock::InstalledRuntimeManifest,
        therock::InstalledRuntimeManifest,
    )> {
        let old = write_test_pip_runtime(
            paths,
            "release-pip-gfx1151-7-13-0",
            "therock-release:gfx1151",
            "7.13.0",
            10,
        )?;
        let new = write_test_pip_runtime(
            paths,
            "nightly-pip-gfx1151-7-14-0a1",
            "therock-nightly:gfx1151",
            "7.14.0a1",
            20,
        )?;
        let mut config = RocmCliConfig::default();
        crate::runtimes_cmd::activate_runtime(paths, &mut config, &old.runtime_key)?;
        crate::runtimes_cmd::activate_runtime(paths, &mut config, &new.runtime_key)?;
        Ok((old, new))
    }

    /// The uninstall changes the settings on disk, not the copy it was handed:
    /// a setting another command saved after that copy was read survives, and
    /// so does the uninstall's own change (the rollback target it removed).
    #[test]
    fn uninstall_keeps_a_setting_saved_after_its_settings_were_read() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-keeps-newer-setting");
        let (old, new) = two_activated_runtimes(&paths)?;
        let mut stale = RocmCliConfig::load(&paths)?;
        RocmCliConfig::update(&paths, |config| {
            config.telemetry.mode = rocm_core::TELEMETRY_MODE_OFF.to_owned();
            Ok(())
        })?;

        uninstall_runtime(&paths, &mut stale, &old.runtime_key)?;

        let saved = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(root);
        assert_eq!(
            saved.telemetry.mode,
            rocm_core::TELEMETRY_MODE_OFF,
            "the uninstall saved its stale copy over a newer setting"
        );
        assert_eq!(saved.previous_runtime_key, None);
        assert_eq!(
            saved.active_runtime_key.as_deref(),
            Some(new.runtime_key.as_str())
        );
        assert_eq!(
            serde_json::to_value(&stale)?,
            serde_json::to_value(&saved)?,
            "the caller gets the settings as saved"
        );
        Ok(())
    }

    /// The plan is made while `new` is active and says the default runtime
    /// would be cleared. Before it is applied another command activates `old`.
    /// The uninstall decides again from the settings on disk: `new` is no
    /// longer the active runtime and the default now names `old`, so the
    /// default is kept and the result does not report it cleared.
    #[test]
    fn uninstall_decides_the_default_from_the_settings_it_changes() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-redecides-default");
        let (old, new) = two_activated_runtimes(&paths)?;
        let mut config = RocmCliConfig::load(&paths)?;
        let plan = plan_runtime_uninstall(&paths, &config, &new.runtime_key)?;
        assert!(plan.was_active && plan.clears_default_runtime);
        let mut other_terminal = RocmCliConfig::load(&paths)?;
        crate::runtimes_cmd::activate_runtime(&paths, &mut other_terminal, &old.runtime_key)?;

        let result = apply_runtime_uninstall(&paths, &mut config, plan)?;

        let saved = RocmCliConfig::load(&paths)?;
        let _ = fs::remove_dir_all(root);
        assert_eq!(
            saved.active_runtime_key.as_deref(),
            Some(old.runtime_key.as_str())
        );
        assert_eq!(
            saved.default_runtime_id.as_deref(),
            Some(old.runtime_id.as_str())
        );
        assert!(!result.was_active, "{result:?}");
        assert!(!result.default_runtime_cleared, "{result:?}");
        Ok(())
    }
}
