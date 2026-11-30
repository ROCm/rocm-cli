// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm runtimes uninstall`: planning the removal of a registered runtime,
//! re-validating that plan after the confirmation prompt, and applying it
//! (unregistering the runtime, clearing the active, rollback and default state
//! that named it in both the config and the active-runtime marker, and removing
//! its install root when that folder is shown to be ROCm CLI's, refusing the
//! whole uninstall when it is not: `runtime_folder_is_established_ours`, which
//! the venv rebuild in `therock/python.rs` applies too). When that root
//! holds the Lemonade install its record points at (a self-managed engine
//! installs inside the active runtime's folder), the plan says so and applying
//! it clears the record, so Lemonade does not keep naming deleted files.
//!
//! Relocated from `runtimes_cmd.rs`; the Lemonade record handling is new.
//! `runtimes_cmd.rs` calls into this module from `runtimes()` and re-exports
//! `uninstall_runtime`, `should_remove_runtime_install_root`,
//! `InstallRootDecision` and `lemonade_record_report_line` for `storage.rs`.
//! The active-runtime marker check and update this module makes
//! (`active_runtime_marker_matches` and `forget_active_runtime_rollback_target`,
//! which writes through the same `write_active_runtime_marker` activation uses)
//! and the path comparison it needs live in `runtime_registry.rs`, so this
//! module does not depend on `runtimes_cmd.rs`.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, RocmCliConfig};
use rocm_engine_lemonade::RecordCleanup;

use crate::cli_report;
use crate::runtime_registry::{
    active_runtime_marker_matches, active_runtime_marker_path, current_runtime_manifest,
    forget_active_runtime_rollback_target, paths_equivalent, runtime_manifest_path,
    select_runtime_manifest,
};
use crate::therock;
use crate::uninstall_plan::{Canonicalize, is_root_marker};

#[derive(Debug, Clone)]
pub(crate) struct RuntimeUninstallResult {
    pub(crate) runtime_id: String,
    pub(crate) runtime_key: String,
    pub(crate) registry_path: PathBuf,
    pub(crate) removed_install_root: Option<PathBuf>,
    /// What happened to Lemonade's install record once the folder was removed:
    /// cleared, left dangling because deleting it failed, or not checkable.
    pub(crate) lemonade_record: RecordCleanup,
    pub(crate) read_only: bool,
    /// What the plan decided about the install folder; a folder it kept is
    /// reported with [`InstallRootDecision::kept_folder_note`]. Never
    /// `NotEstablished`, which [`apply_runtime_uninstall`] refuses.
    pub(crate) install_root_decision: InstallRootDecision,
    pub(crate) was_active: bool,
    pub(crate) default_runtime_cleared: bool,
}

/// A runtime's install folder is only ever removed when ROCm CLI is confident
/// it owns that folder; `ReadOnly`, `ManifestMismatch` and `NotEstablished` are
/// distinct reasons for leaving it alone, surfaced separately so a real problem
/// (a stale or corrupt local manifest) doesn't look identical to an intentional
/// no-op, and so the folder's owner is told what would make it removable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstallRootDecision {
    Remove,
    ReadOnly,
    ManifestMismatch,
    /// The registry and the folder's own manifest agree, but nothing shows the
    /// folder is ROCm CLI's: it is not a runtime folder in ROCm CLI's data
    /// folder and holds no [`rocm_core::ROCM_CLI_ROOT_MARKER`]
    /// ([`runtime_folder_is_established_ours`]). Unlike the other two, the
    /// uninstall is refused, registration included
    /// ([`InstallRootDecision::uninstall_refusal`]).
    NotEstablished,
}

/// Why a [`InstallRootDecision::NotEstablished`] folder is refused, shared by
/// every line that reports one so they cannot describe different rules.
const NOT_ESTABLISHED_WHY: &str = "ROCm CLI cannot confirm it created this folder: it removes \
     only the runtime folders it installs in its own data folder and folders holding a \
     .rocm-cli-root file";

/// The way out of a [`InstallRootDecision::NotEstablished`] refusal, shared by
/// every line that reports one: the marker file that makes
/// [`runtime_folder_is_established_ours`] return `true` for `folder`
/// (`runtime_uninstall_removes_an_unestablished_folder_once_it_is_marked`).
fn create_marker_advice(folder: &Path) -> String {
    format!(
        "if ROCm CLI created that folder, create {}",
        folder.join(rocm_core::ROCM_CLI_ROOT_MARKER).display()
    )
}

impl InstallRootDecision {
    pub(crate) const fn should_remove(self) -> bool {
        matches!(self, Self::Remove)
    }

    /// Why `rocm runtimes uninstall` refuses `runtime_key` outright, keeping its
    /// registration and every file, or `None` when it goes ahead. Only
    /// `NotEstablished` is refused this way; `ReadOnly` and `ManifestMismatch`
    /// unregister the runtime and keep the folder. Checked by
    /// [`RuntimeUninstallPlan::ensure_not_refused`], which both the command and
    /// [`apply_runtime_uninstall`] call before anything is removed.
    fn uninstall_refusal(self, runtime_key: &str, folder: &Path) -> Option<String> {
        match self {
            Self::Remove | Self::ReadOnly | Self::ManifestMismatch => None,
            Self::NotEstablished => Some(format!(
                "refusing to uninstall runtime {runtime_key}: its folder {} was left untouched \
                 and the runtime stays registered ({NOT_ESTABLISHED_WHY}); {} and re-run \
                 `rocm runtimes uninstall {runtime_key}`",
                folder.display(),
                create_marker_advice(folder)
            )),
        }
    }

    /// The `install_folder` line of the uninstall plan for a folder this
    /// decision does not remove. For `NotEstablished` it says the uninstall
    /// would be refused and names the marker that makes the folder removable:
    /// once it exists, [`runtime_folder_is_established_ours`] returns `true`
    /// and the plan becomes `Remove`
    /// (`runtime_uninstall_removes_an_unestablished_folder_once_it_is_marked`).
    fn kept_folder_plan_text(self, folder: &Path) -> String {
        match self {
            Self::Remove => "not present, nothing to remove".to_owned(),
            Self::ReadOnly => "left untouched (external/read-only runtime)".to_owned(),
            Self::ManifestMismatch => {
                "left untouched (local runtime manifest did not match the registry)".to_owned()
            }
            Self::NotEstablished => format!(
                "{} (uninstall would be refused: {NOT_ESTABLISHED_WHY}; {} and re-run)",
                folder.display(),
                create_marker_advice(folder)
            ),
        }
    }

    /// The `note` line `rocm runtimes uninstall` reports once the registry entry
    /// is gone and the folder was kept, or `None` when there is nothing to say.
    /// `NotEstablished` never gets here: the uninstall refuses it before
    /// anything is removed ([`Self::uninstall_refusal`]).
    pub(crate) fn kept_folder_note(self) -> Option<String> {
        match self {
            Self::Remove | Self::ReadOnly | Self::NotEstablished => None,
            Self::ManifestMismatch => Some(
                "local runtime manifest did not match the registry; the folder was left in \
                 place to avoid deleting the wrong install"
                    .to_owned(),
            ),
        }
    }

    /// Why `rocm storage remove-old-installs` leaves `runtime_key` alone, or
    /// `None` when it removes it. Prune skips the runtime without touching its
    /// registry entry, so re-running after creating the marker removes it
    /// (`build_prune_plan_skips_an_unestablished_install_until_it_is_marked`).
    pub(crate) fn prune_skip_reason(self, runtime_key: &str, folder: &Path) -> Option<String> {
        match self {
            Self::Remove => None,
            Self::ReadOnly => Some(format!(
                "{runtime_key}: ROCm CLI did not create this folder, so it is left in place"
            )),
            Self::ManifestMismatch => Some(format!(
                "{runtime_key}: local runtime manifest did not match the registry, so it is left \
                 in place"
            )),
            Self::NotEstablished => Some(format!(
                "{runtime_key}: uninstalling it is refused, so it stays registered and its \
                 folder {} is left in place ({NOT_ESTABLISHED_WHY}); {} and re-run",
                folder.display(),
                create_marker_advice(folder)
            )),
        }
    }
}

/// The `uninstall:` line `rocm runtimes list` writes under a runtime that
/// `rocm runtimes uninstall` would refuse, or `None` when it would not. Worded
/// from `verdict`, the result of [`should_remove_runtime_install_root`] that
/// the uninstall itself acts on: an `Err` stops the uninstall, and
/// `NotEstablished` is refused ([`InstallRootDecision::uninstall_refusal`]).
pub(crate) fn uninstall_refused_note(
    verdict: &Result<InstallRootDecision>,
    runtime_folder: &Path,
) -> Option<String> {
    match verdict {
        Ok(InstallRootDecision::NotEstablished) => Some(format!(
            "refused ({NOT_ESTABLISHED_WHY}); {} first",
            create_marker_advice(runtime_folder)
        )),
        Ok(_) => None,
        Err(error) => Some(format!("refused ({error:#})")),
    }
}

/// The note `rocm storage report` writes under a Lemonade copy inside a
/// runtime's folder, saying what `rocm runtimes uninstall` would do to that
/// copy. Worded from `verdict`, the result of
/// [`should_remove_runtime_install_root`] that the uninstall itself acts on, so
/// the report cannot promise anything the uninstall then does differently: an
/// `Err` stops the uninstall before anything is removed, and so does
/// `NotEstablished`, for which it names the marker that makes the folder
/// removable, as the uninstall's refusal does.
pub(crate) fn lemonade_copy_note(
    verdict: &Result<InstallRootDecision>,
    runtime_folder: &Path,
) -> String {
    const COUNTED: &str = "also counted in that ROCm install's size above";
    match verdict {
        Ok(InstallRootDecision::Remove) => format!("{COUNTED}, and removed with it"),
        Ok(InstallRootDecision::ReadOnly) => format!(
            "{COUNTED}; ROCm CLI does not delete that install's folder (external or imported), \
             so uninstalling it leaves this copy"
        ),
        Ok(InstallRootDecision::ManifestMismatch) => format!(
            "{COUNTED}; that install's local runtime manifest does not match the registry, so \
             uninstalling it leaves its folder, and this copy, in place"
        ),
        Ok(InstallRootDecision::NotEstablished) => format!(
            "{COUNTED}; uninstalling that install is refused, so its folder, and this copy, \
             stay ({NOT_ESTABLISHED_WHY}); {} first to have them removed with it",
            create_marker_advice(runtime_folder)
        ),
        Err(error) => format!(
            "{COUNTED}; uninstalling it is refused before anything is removed ({error:#}), so \
             this copy stays"
        ),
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
}

impl RuntimeUninstallPlan {
    fn will_remove_install_root(&self) -> bool {
        self.install_root_decision.should_remove() && self.manifest.install_root.exists()
    }

    /// Fails with the refusal when this plan's decision refuses the uninstall
    /// ([`InstallRootDecision::uninstall_refusal`]): `rocm runtimes uninstall`
    /// calls it once the plan is printed, in a dry run too, and
    /// [`apply_runtime_uninstall`] before it removes anything.
    pub(crate) fn ensure_not_refused(&self) -> Result<()> {
        match self
            .install_root_decision
            .uninstall_refusal(&self.manifest.runtime_key, &self.manifest.install_root)
        {
            Some(refusal) => bail!(refusal),
            None => Ok(()),
        }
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
    let install_folder = if plan.will_remove_install_root() {
        format!(
            "{} (would be removed)",
            plan.manifest.install_root.display()
        )
    } else {
        plan.install_root_decision
            .kept_folder_plan_text(&plan.manifest.install_root)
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
    print!("{}", report.render());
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
    let install_root_decision = should_remove_runtime_install_root(paths, &manifest)?;
    let holds_lemonade_tree =
        rocm_engine_lemonade::install_tree_dirs(&rocm_engine_lemonade::install_tree_root(
            paths,
            Some(&manifest.install_root.join("engines")),
        ))
        .iter()
        .any(|part| part.exists());
    let lemonade_install_inside = rocm_engine_lemonade::recorded_runtime_dir(paths)
        .filter(|dir| rocm_core::runtime_path_is_same_or_inside(dir, &manifest.install_root));
    Ok(RuntimeUninstallPlan {
        manifest,
        registry_path,
        was_active,
        clears_default_runtime,
        install_root_decision,
        lemonade_install_inside,
        holds_lemonade_tree,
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
    plan.ensure_not_refused()?;
    let RuntimeUninstallPlan {
        manifest,
        registry_path,
        was_active: _,
        clears_default_runtime: _,
        install_root_decision,
        lemonade_install_inside: _,
        holds_lemonade_tree,
    } = plan;

    let mut removed_install_root = None;
    if install_root_decision.should_remove() && manifest.install_root.exists() {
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

    Ok(RuntimeUninstallResult {
        runtime_id: manifest.runtime_id,
        runtime_key: manifest.runtime_key,
        registry_path,
        removed_install_root,
        lemonade_record,
        read_only: manifest.read_only,
        install_root_decision,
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

/// Whether `rocm runtimes uninstall` (and `rocm storage remove-old-installs`,
/// which delegates to it) deletes `manifest`'s install folder. An `Err` stops
/// the uninstall before anything is removed, registry entry included. It is
/// either a [`RuntimeFolderRefusal`] from [`runtime_folder_is_established_ours`]
/// (a folder that is not a folder path, or is or resolves to a protected
/// location), or a failure to read or parse the folder's own
/// `.rocm-cli-runtime.json` ([`local_runtime_manifest_matches`]).
pub(crate) fn should_remove_runtime_install_root(
    paths: &AppPaths,
    manifest: &therock::InstalledRuntimeManifest,
) -> Result<InstallRootDecision> {
    if manifest.read_only || manifest.imported_from.is_some() {
        return Ok(InstallRootDecision::ReadOnly);
    }
    if !local_runtime_manifest_matches(manifest)? {
        return Ok(InstallRootDecision::ManifestMismatch);
    }
    if !runtime_folder_is_established_ours(&manifest.install_root, &paths.data_dir)? {
        return Ok(InstallRootDecision::NotEstablished);
    }
    Ok(InstallRootDecision::Remove)
}

/// What a [`RuntimeFolderRefusal`] found the folder to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefusedFolder {
    /// Not a folder path at all: empty, or with no parent or no name.
    NotAFolderPath,
    /// A protected location ([`rocm_core::runtime_protected_location_on`]).
    Protected(rocm_core::ProtectedLocation),
}

/// Why ROCm CLI never deletes a runtime folder, whatever marks it: the error
/// [`runtime_folder_is_established_ours_on`] returns, typed so a caller that
/// words its own refusal (`ensure_uv_venv` in `therock/python.rs`) matches it
/// directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RuntimeFolderRefusal {
    pub(crate) folder: PathBuf,
    /// Where the folder resolves to, when that, not the folder as spelled, is
    /// what is refused.
    pub(crate) resolved: Option<PathBuf>,
    pub(crate) what: RefusedFolder,
}

impl RuntimeFolderRefusal {
    /// What the refused folder is, phrased to follow "because": "it is a
    /// protected system location", "it resolves to /etc/x, which is ...".
    pub(crate) fn because(&self) -> String {
        let what = match self.what {
            RefusedFolder::NotAFolderPath => "not a folder path",
            RefusedFolder::Protected(why) => why.describe(),
        };
        match &self.resolved {
            Some(real) => format!("it resolves to {}, which is {what}", real.display()),
            None => format!("it is {what}"),
        }
    }
}

impl std::fmt::Display for RuntimeFolderRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.what == RefusedFolder::NotAFolderPath {
            return write!(
                f,
                "refusing to remove unsafe runtime folder {}",
                self.folder.display()
            );
        }
        write!(
            f,
            "refusing to remove runtime folder {} because {}",
            self.folder.display(),
            self.because()
        )
    }
}

impl std::error::Error for RuntimeFolderRefusal {}

/// How [`runtime_folder_is_established_ours_on`] reaches the host, injected so
/// a test can judge Windows paths on any host and plant a fake filesystem.
pub(crate) struct OwnershipProbe<'a> {
    pub(crate) platform: rocm_core::RuntimePlatform,
    pub(crate) home: Option<&'a Path>,
    pub(crate) canonicalize: Canonicalize<'a>,
    /// Whether a resolved folder holds ROCm CLI's marker as a regular file.
    pub(crate) has_root_marker: &'a dyn Fn(&Path) -> bool,
}

/// [`runtime_folder_is_established_ours_on`] on this host.
pub(crate) fn runtime_folder_is_established_ours(
    folder: &Path,
    data_dir: &Path,
) -> std::result::Result<bool, RuntimeFolderRefusal> {
    let home = rocm_core::runtime_home_dir();
    runtime_folder_is_established_ours_on(
        folder,
        data_dir,
        &OwnershipProbe {
            platform: rocm_core::RuntimePlatform::current(),
            home: home.as_deref(),
            canonicalize: &rocm_core::canonicalize_for_compare,
            has_root_marker: &is_root_marker,
        },
    )
}

/// Whether ROCm CLI may recursively delete `folder` as one of its own runtime
/// folders: `Ok(true)` only when the folder really is (after resolving links,
/// in the folder and in `<data_dir>/runtimes/{wheel|tarball}` alike)
/// `<data_dir>/runtimes/{wheel|tarball}/<name>`, where ROCm CLI installs
/// runtimes, or holds [`rocm_core::ROCM_CLI_ROOT_MARKER`] as a regular file,
/// which ROCm CLI writes into an install folder it creates
/// ([`rocm_core::create_marked_root`]). A folder that cannot be resolved is not
/// established. The folder's own `.rocm-cli-runtime.json` is checked
/// separately, by [`should_remove_runtime_install_root`].
///
/// `Err` when no marker or layout can make the folder removable: it is not a
/// folder path, or it is (as spelled or as resolved) a protected location
/// ([`rocm_core::runtime_protected_location_on`]).
pub(crate) fn runtime_folder_is_established_ours_on(
    folder: &Path,
    data_dir: &Path,
    probe: &OwnershipProbe<'_>,
) -> std::result::Result<bool, RuntimeFolderRefusal> {
    ensure_runtime_install_root_is_safe_to_remove_on(folder, probe.home, probe.platform)?;
    let Ok(real) = (probe.canonicalize)(folder) else {
        return Ok(false);
    };
    // The resolved folder is judged against the resolved home: where home is
    // reached through a link (`/home` -> `/var/home`), the folder resolves under
    // the link's target, which the spelled home does not contain.
    let real_home = probe
        .home
        .map(|home| (probe.canonicalize)(home).unwrap_or_else(|_| home.to_path_buf()));
    if let Some(why) =
        rocm_core::runtime_protected_location_on(&real, real_home.as_deref(), probe.platform)
    {
        return Err(RuntimeFolderRefusal {
            folder: folder.to_path_buf(),
            resolved: Some(real),
            what: RefusedFolder::Protected(why),
        });
    }
    Ok(
        is_managed_runtime_folder(&real, data_dir, real_home.as_deref(), probe)
            || (probe.has_root_marker)(&real),
    )
}

/// Whether the resolved `real` is one folder directly inside
/// `<data_dir>/runtimes/wheel` or `<data_dir>/runtimes/tarball`, each format
/// folder resolved too: where `runtimes` (or a format folder) is a link to
/// another disk, installs record the link's target, and that target is still
/// where ROCm CLI installs. A format folder that cannot be resolved holds no
/// managed folder (a folder that exists cannot be inside one that does not),
/// and neither does one that resolves to a protected location, such as the
/// home folder itself, which would otherwise make every folder directly in it
/// count as managed. `real` comes from the probe's `canonicalize`
/// (`rocm_core::canonicalize_for_compare`, which is `Path::canonicalize`,
/// outside tests), so its last component is a folder name, never `.` or `..`.
fn is_managed_runtime_folder(
    real: &Path,
    data_dir: &Path,
    real_home: Option<&Path>,
    probe: &OwnershipProbe<'_>,
) -> bool {
    // Split by text rather than `Path::parent`, so a Windows path splits on
    // either separator whatever host the rule is judged on.
    let text = real.display().to_string();
    let is_separator = |c: char| c == '/' || (probe.platform.is_windows() && c == '\\');
    let trimmed = text.trim_end_matches(is_separator);
    let Some(at) = trimmed.rfind(is_separator) else {
        return false;
    };
    let parent = &trimmed[..at];
    ["wheel", "tarball"].iter().any(|format| {
        let Ok(real_format) = (probe.canonicalize)(&data_dir.join("runtimes").join(format)) else {
            return false;
        };
        rocm_core::runtime_protected_location_on(&real_format, real_home, probe.platform).is_none()
            && rocm_core::runtime_paths_equivalent_on(
                Path::new(parent),
                &real_format,
                probe.platform,
            )
    })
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

#[cfg(test)]
fn ensure_runtime_install_root_is_safe_to_remove(
    path: &Path,
) -> std::result::Result<(), RuntimeFolderRefusal> {
    ensure_runtime_install_root_is_safe_to_remove_for_home(
        path,
        rocm_core::runtime_home_dir().as_deref(),
    )
}

/// [`ensure_runtime_install_root_is_safe_to_remove`] judged against `home`.
#[cfg(test)]
fn ensure_runtime_install_root_is_safe_to_remove_for_home(
    path: &Path,
    home: Option<&Path>,
) -> std::result::Result<(), RuntimeFolderRefusal> {
    ensure_runtime_install_root_is_safe_to_remove_on(
        path,
        home,
        rocm_core::RuntimePlatform::current(),
    )
}

/// Refuses `path`, as spelled, when it is unsafe to delete on `platform`. The
/// protected locations are checked first, so `/` is refused as the top of the
/// filesystem rather than as no folder path.
fn ensure_runtime_install_root_is_safe_to_remove_on(
    path: &Path,
    home: Option<&Path>,
    platform: rocm_core::RuntimePlatform,
) -> std::result::Result<(), RuntimeFolderRefusal> {
    // Belt and braces: a hand-edited or corrupted registry entry could point
    // `install_root` at a protected system location while still carrying a
    // matching in-tree `.rocm-cli-runtime.json`, slipping past
    // `local_runtime_manifest_matches`. `prune` already refuses these before
    // ever calling this function (see storage.rs); check it here too so the
    // runtime-folder rule (`rocm uninstall`'s own roots have their own) refuses
    // it for every caller, including a direct `runtimes uninstall <key>`.
    if let Some(why) = rocm_core::runtime_protected_location_on(path, home, platform) {
        return Err(RuntimeFolderRefusal {
            folder: path.to_path_buf(),
            resolved: None,
            what: RefusedFolder::Protected(why),
        });
    }
    if path.as_os_str().is_empty() || path.parent().is_none() || path.file_name().is_none() {
        return Err(RuntimeFolderRefusal {
            folder: path.to_path_buf(),
            resolved: None,
            what: RefusedFolder::NotAFolderPath,
        });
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

    /// A runtime ROCm CLI installed with `--prefix`: moved out of the data
    /// folder to `<root>/user-chosen-prefix`, with its registry entry and
    /// in-tree manifest rewritten to match, and no `.rocm-cli-root` marker.
    fn relocate_runtime_to_prefix(
        root: &Path,
        paths: &AppPaths,
        mut manifest: therock::InstalledRuntimeManifest,
    ) -> Result<therock::InstalledRuntimeManifest> {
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
            runtime_manifest_path(paths, &manifest.runtime_key),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        fs::write(
            prefix_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        Ok(manifest)
    }

    /// A `--prefix` install carries the marker ROCm CLI writes into an install
    /// folder it creates (`ensure_marked_uv_venv`, `prepare_tarball_install_root`),
    /// and that marker is what lets uninstall remove it outside the data folder.
    #[test]
    fn runtime_uninstall_removes_rocm_cli_managed_custom_prefix_root() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-prefix");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let manifest = relocate_runtime_to_prefix(&root, &paths, manifest)?;
        let prefix_root = manifest.install_root.clone();
        fs::write(prefix_root.join(rocm_core::ROCM_CLI_ROOT_MARKER), b"")?;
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

    /// After an SDK install with `--prefix`, that prefix is
    /// `setup.therock_venv`, and `AppPaths::with_managed_root` makes it the
    /// data folder (`finalize_successful_sdk_install`), which then holds the
    /// registry too. The uninstall rule still establishes such a prefix when it
    /// is marked, so the plan says it is removed and the uninstall removes it,
    /// as before the rule required the marker. This pins only the uninstall;
    /// it says nothing about rebuilding a venv in such a prefix.
    #[test]
    fn a_marked_prefix_that_became_the_data_folder_is_removed_with_its_runtime() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-prefix-as-data");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let manifest = relocate_runtime_to_prefix(&root, &paths, manifest)?;
        let prefix_root = manifest.install_root.clone();
        fs::write(prefix_root.join(rocm_core::ROCM_CLI_ROOT_MARKER), b"")?;
        let paths = paths.with_managed_root(prefix_root.clone(), false);
        assert_eq!(
            paths.data_dir, prefix_root,
            "the prefix is not the data folder"
        );
        let registry = runtime_manifest_path(&paths, &manifest.runtime_key);
        fs::create_dir_all(registry.parent().expect("registry folder"))?;
        fs::write(&registry, serde_json::to_vec_pretty(&manifest)?)?;
        let mut config = RocmCliConfig::default();

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key);
        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key);
        let prefix_kept = prefix_root.exists();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            plan?.install_root_decision,
            InstallRootDecision::Remove,
            "the plan does not remove the marked prefix"
        );
        assert_eq!(
            removed?.removed_install_root.as_deref(),
            Some(prefix_root.as_path())
        );
        assert!(!prefix_kept, "the prefix is still there");
        Ok(())
    }

    /// The same `--prefix` runtime without the marker: its in-tree manifest
    /// matches, but nothing shows the folder is ROCm CLI's. The plan (the dry
    /// run's too) says the uninstall would be refused and names the marker that
    /// would change that; uninstalling fails with a refusal naming the folder
    /// and that marker, and keeps the registry entry and every file.
    #[test]
    fn runtime_uninstall_refuses_an_unestablished_folder_and_keeps_its_registration() -> Result<()>
    {
        let (root, paths) = test_paths("runtime-uninstall-unestablished");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let manifest = relocate_runtime_to_prefix(&root, &paths, manifest)?;
        let folder = manifest.install_root.clone();
        let marker = folder.join(rocm_core::ROCM_CLI_ROOT_MARKER);
        // Settings that name the runtime, which a forgotten runtime would clear.
        let mut config = RocmCliConfig {
            active_runtime_key: Some(manifest.runtime_key.clone()),
            default_runtime_id: Some(manifest.runtime_id.clone()),
            ..RocmCliConfig::default()
        };
        config.save(&paths)?;
        let config_before = fs::read(paths.config_path())?;

        let plan = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        let plan_text = plan
            .install_root_decision
            .kept_folder_plan_text(&plan.manifest.install_root);
        let will_remove = plan.will_remove_install_root();
        let plan_refusal = plan.ensure_not_refused().map_err(|err| format!("{err:#}"));
        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)
            .map(|_| ())
            .map_err(|err| format!("{err:#}"));
        let files_kept = folder.join(".rocm-cli-runtime.json").is_file()
            && manifest
                .python_executable
                .as_deref()
                .is_some_and(|python| Path::new(python).is_file());
        let registry_kept = runtime_manifest_path(&paths, &manifest.runtime_key).is_file();
        let config_after = fs::read(paths.config_path())?;
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            plan.install_root_decision,
            InstallRootDecision::NotEstablished
        );
        assert!(!will_remove);
        assert_eq!(
            plan_text,
            format!(
                "{} (uninstall would be refused: ROCm CLI cannot confirm it created this folder: \
                 it removes only the runtime folders it installs in its own data folder and \
                 folders holding a .rocm-cli-root file; if ROCm CLI created that folder, create \
                 {} and re-run)",
                folder.display(),
                marker.display()
            )
        );
        let refusal = format!(
            "refusing to uninstall runtime {key}: its folder {} was left untouched and the \
             runtime stays registered (ROCm CLI cannot confirm it created this folder: it \
             removes only the runtime folders it installs in its own data folder and folders \
             holding a .rocm-cli-root file); if ROCm CLI created that folder, create {} and \
             re-run `rocm runtimes uninstall {key}`",
            folder.display(),
            marker.display(),
            key = manifest.runtime_key
        );
        assert_eq!(plan_refusal, Err(refusal.clone()));
        assert_eq!(removed, Err(refusal));
        assert!(files_kept, "the unestablished folder's files were removed");
        assert!(registry_kept, "the registry entry was removed");
        assert_eq!(
            config_after, config_before,
            "the refused uninstall changed the settings"
        );
        Ok(())
    }

    /// The plan's advice for an unestablished folder is true: creating the
    /// marker file it names, before uninstalling, makes uninstall remove the
    /// folder.
    #[test]
    fn runtime_uninstall_removes_an_unestablished_folder_once_it_is_marked() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-unestablished-marked");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let manifest = relocate_runtime_to_prefix(&root, &paths, manifest)?;
        let folder = manifest.install_root.clone();
        let mut config = RocmCliConfig::default();
        let before = plan_runtime_uninstall(&paths, &config, &manifest.runtime_key)?;
        let marker = folder.join(rocm_core::ROCM_CLI_ROOT_MARKER);
        let advice_names_marker = before
            .install_root_decision
            .kept_folder_plan_text(&folder)
            .contains(&format!("create {} and re-run", marker.display()));
        let refused = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)
            .map(|_| ())
            .map_err(|err| format!("{err:#}"));
        fs::write(&marker, b"")?;

        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)?;
        let folder_gone = !folder.exists();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            before.install_root_decision,
            InstallRootDecision::NotEstablished
        );
        assert!(advice_names_marker);
        assert!(
            refused.as_ref().is_err_and(|err| err.contains(&format!(
                "create {} and re-run `rocm runtimes uninstall {}`",
                marker.display(),
                manifest.runtime_key
            ))),
            "the refusal does not name the marker: {refused:?}"
        );
        assert_eq!(removed.install_root_decision, InstallRootDecision::Remove);
        assert_eq!(
            removed.removed_install_root.as_deref(),
            Some(folder.as_path())
        );
        assert!(folder_gone, "the marked folder was not removed");
        Ok(())
    }

    /// `rocm runtimes list` says which runtime `rocm runtimes uninstall` would
    /// refuse, from the same decision: the `uninstall:` line appears under the
    /// unestablished runtime (with the marker that clears it) and under no
    /// other, the uninstall then refuses exactly that runtime, and once the
    /// marker exists the line is gone.
    #[test]
    fn runtimes_list_names_the_uninstall_it_would_refuse() -> Result<()> {
        let (root, paths) = test_paths("runtime-list-uninstall-refused");
        let managed = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-14-0",
            "therock-release:gfx120X-all",
            "7.14.0",
            30,
        )?;
        let elsewhere = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let elsewhere = relocate_runtime_to_prefix(&root, &paths, elsewhere)?;
        let marker = elsewhere.install_root.join(rocm_core::ROCM_CLI_ROOT_MARKER);
        let config = RocmCliConfig::default();
        let uninstall_lines = |text: &str| -> Vec<(String, String)> {
            let mut key = String::new();
            let mut lines = Vec::new();
            for line in text.lines() {
                if let Some(row) = line.split_whitespace().next()
                    && line.contains(" runtime_id=")
                {
                    key = row.to_owned();
                }
                if let Some(note) = line.strip_prefix("      uninstall: ") {
                    lines.push((key.clone(), note.to_owned()));
                }
            }
            lines
        };

        let before = crate::runtimes_cmd::render_runtimes_text(&paths, &config)?;
        let mut scratch = config.clone();
        let refused = [&managed, &elsewhere].map(|manifest| {
            let plan = plan_runtime_uninstall(&paths, &scratch, &manifest.runtime_key);
            plan.is_ok_and(|plan| plan.ensure_not_refused().is_err())
        });
        fs::write(&marker, b"")?;
        let after = crate::runtimes_cmd::render_runtimes_text(&paths, &config)?;
        let removed = uninstall_runtime(&paths, &mut scratch, &elsewhere.runtime_key)
            .map(|result| result.removed_install_root.is_some());
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            uninstall_lines(&before),
            [(
                elsewhere.runtime_key.clone(),
                format!(
                    "refused (ROCm CLI cannot confirm it created this folder: it removes only the \
                     runtime folders it installs in its own data folder and folders holding a \
                     .rocm-cli-root file); if ROCm CLI created that folder, create {} first",
                    marker.display()
                )
            )],
            "{before}"
        );
        assert_eq!(refused, [false, true]);
        assert_eq!(uninstall_lines(&after), [], "{after}");
        assert!(removed?, "the marked folder was not removed");
        Ok(())
    }

    /// The marker counts only as a regular file. A directory by that name, or a
    /// link (which whoever planted it could point at any file), establishes
    /// nothing.
    #[test]
    fn a_marker_that_is_not_a_regular_file_establishes_nothing() -> Result<()> {
        let (root, paths) = test_paths("runtime-ownership-marker-kinds");
        let as_dir = root.join("marker-is-a-dir");
        fs::create_dir_all(as_dir.join(rocm_core::ROCM_CLI_ROOT_MARKER))?;
        fs::create_dir_all(&paths.data_dir)?;
        let dir_marker = runtime_folder_is_established_ours(&as_dir, &paths.data_dir)?;
        #[cfg(unix)]
        let link_marker = {
            let as_link = root.join("marker-is-a-link");
            fs::create_dir_all(&as_link)?;
            let target = root.join("some-file");
            fs::write(&target, b"")?;
            std::os::unix::fs::symlink(&target, as_link.join(rocm_core::ROCM_CLI_ROOT_MARKER))?;
            runtime_folder_is_established_ours(&as_link, &paths.data_dir)?
        };
        let as_file = root.join("marker-is-a-file");
        fs::create_dir_all(&as_file)?;
        fs::write(as_file.join(rocm_core::ROCM_CLI_ROOT_MARKER), b"")?;
        let file_marker = runtime_folder_is_established_ours(&as_file, &paths.data_dir)?;
        let _ = fs::remove_dir_all(&root);

        assert!(
            !dir_marker,
            "a directory named like the marker was accepted"
        );
        #[cfg(unix)]
        assert!(!link_marker, "a link named like the marker was accepted");
        assert!(file_marker, "a regular marker file was not accepted");
        Ok(())
    }

    /// Only a folder directly inside `runtimes/wheel` or `runtimes/tarball` is
    /// the managed layout; its neighbours, its parents and a path that climbs
    /// out of it are not.
    #[test]
    fn only_one_folder_inside_a_managed_format_folder_is_the_managed_layout() -> Result<()> {
        let (root, paths) = test_paths("runtime-ownership-layout");
        let runtimes = paths.data_dir.join("runtimes");
        let elsewhere = root.join("elsewhere");
        let cases = [
            (runtimes.join("wheel").join("key"), true),
            (runtimes.join("tarball").join("key"), true),
            (runtimes.join("wheel"), false),
            (runtimes.join("registry").join("x"), false),
            (runtimes.join("wheel").join("a").join("b"), false),
            (
                runtimes
                    .join("wheel")
                    .join("..")
                    .join("..")
                    .join("..")
                    .join("elsewhere"),
                false,
            ),
        ];
        fs::create_dir_all(&elsewhere)?;
        let mut judged = Vec::new();
        for (folder, _) in &cases {
            fs::create_dir_all(folder)?;
            judged.push(runtime_folder_is_established_ours(folder, &paths.data_dir)?);
        }
        let _ = fs::remove_dir_all(&root);

        for ((folder, expected), got) in cases.iter().zip(judged) {
            assert_eq!(got, *expected, "{}", folder.display());
        }
        Ok(())
    }

    /// A folder spelled inside the managed layout that is itself a link to a
    /// folder elsewhere is judged by where it really is, so it is not the
    /// managed layout.
    #[test]
    #[cfg(unix)]
    fn a_managed_spelling_that_links_elsewhere_is_judged_by_its_real_location() -> Result<()> {
        let (root, paths) = test_paths("runtime-ownership-linked-leaf");
        let outside = root.join("outside").join("key");
        fs::create_dir_all(&outside)?;
        fs::create_dir_all(paths.data_dir.join("runtimes").join("wheel"))?;
        let spelled = paths.data_dir.join("runtimes").join("wheel").join("key");
        std::os::unix::fs::symlink(&outside, &spelled)?;
        let judged = runtime_folder_is_established_ours(&spelled, &paths.data_dir)?;
        let _ = fs::remove_dir_all(&root);

        assert!(
            !judged,
            "a folder outside the data folder passed as managed"
        );
        Ok(())
    }

    /// Where the data folder's `runtimes` is a link to another disk (scenario
    /// runtime-06), installs record the link's target. An unmarked runtime
    /// recorded there is still in ROCm CLI's managed layout, so uninstalling it
    /// removes its folder.
    #[test]
    #[cfg(unix)]
    fn uninstall_removes_an_unmarked_runtime_under_a_linked_runtimes_folder() -> Result<()> {
        let (root, paths) = test_paths("runtime-uninstall-linked-runtimes");
        let manifest = write_test_pip_runtime(
            &paths,
            "release-pip-gfx120x-all-7-13-0",
            "therock-release:gfx120X-all",
            "7.13.0",
            20,
        )?;
        let other_disk = root.join("other-disk");
        fs::create_dir_all(&other_disk)?;
        let real_runtimes = other_disk.join("runtimes");
        fs::rename(paths.data_dir.join("runtimes"), &real_runtimes)?;
        std::os::unix::fs::symlink(&real_runtimes, paths.data_dir.join("runtimes"))?;
        let folder = real_runtimes
            .join("wheel")
            .join(&manifest.runtime_key)
            .canonicalize()?;
        let manifest = therock::InstalledRuntimeManifest {
            install_root: folder.clone(),
            python_executable: Some(folder.join("bin").join("python").display().to_string()),
            ..manifest
        };
        fs::write(
            runtime_manifest_path(&paths, &manifest.runtime_key),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        fs::write(
            folder.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        let unmarked = !folder.join(rocm_core::ROCM_CLI_ROOT_MARKER).exists();
        let mut config = RocmCliConfig::default();

        let removed = uninstall_runtime(&paths, &mut config, &manifest.runtime_key)?;
        let folder_gone = !folder.exists();
        let _ = fs::remove_dir_all(&root);

        assert!(unmarked, "the runtime under test carries the marker");
        assert_eq!(removed.install_root_decision, InstallRootDecision::Remove);
        assert_eq!(
            removed.removed_install_root.as_deref(),
            Some(folder.as_path())
        );
        assert!(folder_gone, "the runtime folder was not removed");
        Ok(())
    }

    /// The format folders are resolved before the comparison: a folder one
    /// level inside the resolved `runtimes/wheel` is managed, one deeper is
    /// not, and a format folder that cannot be resolved, or that resolves to
    /// the home folder itself, makes no folder managed.
    #[test]
    fn the_managed_layout_is_judged_against_the_resolved_format_folder() {
        let linux = rocm_core::RuntimePlatform::Linux;
        let home = Path::new("/home/alice");
        let data = Path::new("/home/alice/.local/share/rocm-cli");
        let unmarked = |_: &Path| false;
        let judge = |folder: &str, wheel_resolves_to: Option<&'static str>| {
            let canonicalize = move |path: &Path| {
                if path == data.join("runtimes").join("wheel") {
                    wheel_resolves_to
                        .map(PathBuf::from)
                        .ok_or_else(|| std::io::Error::other("unresolvable"))
                } else {
                    Ok(path.to_path_buf())
                }
            };
            runtime_folder_is_established_ours_on(
                Path::new(folder),
                data,
                &OwnershipProbe {
                    platform: linux,
                    home: Some(home),
                    canonicalize: &canonicalize,
                    has_root_marker: &unmarked,
                },
            )
            .unwrap()
        };

        assert!(judge(
            "/mnt/disk/runtimes/wheel/key",
            Some("/mnt/disk/runtimes/wheel")
        ));
        assert!(!judge(
            "/mnt/disk/runtimes/wheel/key/sub",
            Some("/mnt/disk/runtimes/wheel")
        ));
        assert!(!judge("/mnt/disk/runtimes/wheel/key", None));
        assert!(!judge("/home/alice/Documents", Some("/home/alice")));
        // On Linux a backslash is part of a folder name, not a separator, so
        // this is one folder named `wheel\key` beside `wheel`, not inside it.
        assert!(!judge(
            r"/mnt/disk/runtimes/wheel\key",
            Some("/mnt/disk/runtimes/wheel")
        ));
    }

    /// The probe [`runtime_folder_is_established_ours_on`] is judged with in
    /// the host-independent cases below: every path already resolved, and the
    /// marker present or not as told.
    fn probe<'a>(
        platform: rocm_core::RuntimePlatform,
        home: &'a Path,
        marked: &'a dyn Fn(&Path) -> bool,
    ) -> OwnershipProbe<'a> {
        OwnershipProbe {
            platform,
            home: Some(home),
            canonicalize: &|path: &Path| Ok(path.to_path_buf()),
            has_root_marker: marked,
        }
    }

    /// Where home is reached through a link (`/home/alice` resolving to
    /// `/data/alice`, `C:\Users\Alice` to `D:\Alice`), the folder that contains
    /// home as spelled is still refused as containing it, marker or not: the
    /// spelled folder is judged against the spelled home. The canonicalizer
    /// matches literal path text, so the case runs the same on every host.
    #[test]
    fn a_folder_containing_a_linked_home_is_refused_as_containing_it() {
        let marked = |_: &Path| true;
        let refusal = |platform, folder: &str, home: &str, link: &str, target: &str| {
            runtime_folder_is_established_ours_on(
                Path::new(folder),
                Path::new(home),
                &OwnershipProbe {
                    platform,
                    home: Some(Path::new(home)),
                    canonicalize: &|path: &Path| {
                        Ok(if path == Path::new(link) {
                            PathBuf::from(target)
                        } else {
                            path.to_path_buf()
                        })
                    },
                    has_root_marker: &marked,
                },
            )
            .expect_err("a folder containing the linked home was not refused")
            .to_string()
        };

        assert_eq!(
            refusal(
                rocm_core::RuntimePlatform::Linux,
                "/home",
                "/home/alice",
                "/home/alice",
                "/data/alice"
            ),
            "refusing to remove runtime folder /home because it is a folder that contains your \
             home folder"
        );
        assert_eq!(
            refusal(
                rocm_core::RuntimePlatform::Windows,
                r"C:\Users",
                r"C:\Users\Alice",
                r"C:\Users\Alice",
                r"D:\Alice"
            ),
            r"refusing to remove runtime folder C:\Users because it is a folder that contains your home folder"
        );
    }

    /// A folder that is home, or contains it, only once home is resolved: home
    /// is reached through a link (`/home/alice` resolving to `/data/alice`,
    /// `C:\Users\Alice` to `D:\Alice`) and the folder, spelled somewhere else
    /// entirely, resolves to home's real location or above it. Judged against
    /// the spelled home it would be neither, and marked, it would be removable;
    /// judged against the resolved home it is refused. The canonicalizer
    /// matches literal path text, so the case runs the same on every host.
    #[test]
    fn a_folder_resolving_to_a_linked_home_is_refused_as_home() {
        let marked = |_: &Path| true;
        let refusal = |platform, folder: &str, home: &str, links: [(&str, &str); 2]| {
            runtime_folder_is_established_ours_on(
                Path::new(folder),
                Path::new("/elsewhere/rocm-cli"),
                &OwnershipProbe {
                    platform,
                    home: Some(Path::new(home)),
                    canonicalize: &|path: &Path| {
                        Ok(links
                            .iter()
                            .find(|(link, _)| path == Path::new(link))
                            .map_or_else(
                                || path.to_path_buf(),
                                |(_, target)| PathBuf::from(*target),
                            ))
                    },
                    has_root_marker: &marked,
                },
            )
            .map_err(|refusal| refusal.to_string())
        };
        let linux = rocm_core::RuntimePlatform::Linux;
        let windows = rocm_core::RuntimePlatform::Windows;
        let linux_home = ("/home/alice", "/data/alice");
        let windows_home = (r"C:\Users\Alice", r"D:\Alice");

        assert_eq!(
            refusal(
                linux,
                "/mnt/link",
                "/home/alice",
                [linux_home, ("/mnt/link", "/data/alice")]
            ),
            Err(
                "refusing to remove runtime folder /mnt/link because it resolves to /data/alice, \
                 which is your home folder"
                    .to_owned()
            )
        );
        assert_eq!(
            refusal(
                linux,
                "/mnt/up",
                "/home/alice",
                [linux_home, ("/mnt/up", "/data")]
            ),
            Err(
                "refusing to remove runtime folder /mnt/up because it resolves to /data, which \
                 is a folder that contains your home folder"
                    .to_owned()
            )
        );
        assert_eq!(
            refusal(
                windows,
                r"E:\link",
                r"C:\Users\Alice",
                [windows_home, (r"E:\link", r"D:\Alice")]
            ),
            Err(r"refusing to remove runtime folder E:\link because it resolves to D:\Alice, which is your home folder".to_owned())
        );
    }

    /// A path that names no folder is refused as such, by the rule and in its
    /// own words: `ensure_uv_venv` words its refusal from `because`, and
    /// `rocm runtimes uninstall` prints the `Display` form.
    #[test]
    fn a_path_naming_no_folder_is_refused_as_not_a_folder_path() {
        let refusal = runtime_folder_is_established_ours_on(
            Path::new("rocm-sdk/.."),
            Path::new("/home/alice/.local/share/rocm-cli"),
            &OwnershipProbe {
                platform: rocm_core::RuntimePlatform::Linux,
                home: Some(Path::new("/home/alice")),
                canonicalize: &|path: &Path| Ok(path.to_path_buf()),
                has_root_marker: &|_: &Path| true,
            },
        )
        .expect_err("a path naming no folder was not refused");

        assert_eq!(refusal.what, RefusedFolder::NotAFolderPath);
        assert_eq!(refusal.because(), "it is not a folder path");
        assert_eq!(
            refusal.to_string(),
            "refusing to remove unsafe runtime folder rocm-sdk/.."
        );
    }

    /// Windows paths, judged on any host: an unmarked folder on another drive is
    /// not established (a list of forbidden places allowed it), the same folder
    /// marked is, the managed layout matches whatever letter case and
    /// separator (`/` or `\`) the folders are spelled in, and a marked folder
    /// in a system location is refused outright.
    #[test]
    fn windows_folders_are_established_only_by_layout_or_marker() {
        let windows = rocm_core::RuntimePlatform::Windows;
        let home = Path::new(r"C:\Users\alice");
        let data = Path::new(r"C:\Users\Alice\AppData\Local\rocm-cli\data");
        let unmarked = |_: &Path| false;
        let marked = |_: &Path| true;

        let other_drive = runtime_folder_is_established_ours_on(
            Path::new(r"D:\x"),
            data,
            &probe(windows, home, &unmarked),
        );
        let other_drive_marked = runtime_folder_is_established_ours_on(
            Path::new(r"D:\x"),
            data,
            &probe(windows, home, &marked),
        );
        let case_folded = runtime_folder_is_established_ours_on(
            Path::new("c:/users/alice/appdata/local/rocm-cli/data/runtimes/wheel/key"),
            data,
            &probe(windows, home, &unmarked),
        );
        let backslashed = runtime_folder_is_established_ours_on(
            Path::new(r"C:\Users\Alice\AppData\Local\rocm-cli\data\runtimes\wheel\key"),
            data,
            &probe(windows, home, &unmarked),
        );
        let case_folded_too_deep = runtime_folder_is_established_ours_on(
            Path::new("c:/users/alice/appdata/local/rocm-cli/data/runtimes/wheel/key/sub"),
            data,
            &probe(windows, home, &unmarked),
        );
        let system = runtime_folder_is_established_ours_on(
            Path::new(r"C:\Windows\rocm-cli-runtime"),
            data,
            &probe(windows, home, &marked),
        );

        assert!(!other_drive.unwrap(), "an unmarked D:\\x was established");
        assert!(
            other_drive_marked.unwrap(),
            "a marked D:\\x was not established"
        );
        assert!(
            case_folded.unwrap(),
            "the case-folded managed layout was not matched"
        );
        assert!(
            backslashed.unwrap(),
            "the managed layout spelled with backslashes was not matched"
        );
        assert!(!case_folded_too_deep.unwrap());
        let err = system.expect_err("a marked folder in C:\\Windows must be refused");
        assert!(
            err.to_string().contains("protected system location"),
            "{err}"
        );
    }

    /// The protected locations stay a floor under the marker: a marked folder
    /// inside one, as spelled or as resolved, is refused, and a folder that
    /// cannot be resolved is not established whatever its marker says.
    #[test]
    fn a_marker_never_opens_a_protected_or_unresolvable_folder() {
        let linux = rocm_core::RuntimePlatform::Linux;
        let home = Path::new("/home/alice");
        let data = Path::new("/home/alice/.local/share/rocm-cli");
        let marked = |_: &Path| true;

        let spelled = runtime_folder_is_established_ours_on(
            Path::new("/usr/rocm-cli-runtime"),
            data,
            &probe(linux, home, &marked),
        );
        let resolved = runtime_folder_is_established_ours_on(
            Path::new("/home/alice/link"),
            data,
            &OwnershipProbe {
                platform: linux,
                home: Some(home),
                canonicalize: &|path: &Path| {
                    Ok(if path == Path::new("/home/alice/link") {
                        PathBuf::from("/etc/rocm-cli-runtime")
                    } else {
                        path.to_path_buf()
                    })
                },
                has_root_marker: &marked,
            },
        );
        let unresolvable = runtime_folder_is_established_ours_on(
            Path::new("/home/alice/gone"),
            data,
            &OwnershipProbe {
                platform: linux,
                home: Some(home),
                canonicalize: &|_: &Path| Err(std::io::Error::other("unresolvable")),
                has_root_marker: &marked,
            },
        );

        let err = spelled.expect_err("a marked folder in /usr must be refused");
        assert!(
            err.to_string().contains("protected system location"),
            "{err}"
        );
        let err = resolved.expect_err("a marked folder resolving into /etc must be refused");
        assert_eq!(
            err.to_string(),
            "refusing to remove runtime folder /home/alice/link because it resolves to \
             /etc/rocm-cli-runtime, which is a protected system location"
        );
        assert!(
            !unresolvable.unwrap(),
            "an unresolvable folder was established"
        );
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

        assert_eq!(
            removed.install_root_decision,
            InstallRootDecision::ManifestMismatch
        );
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
