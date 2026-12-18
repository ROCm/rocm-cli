// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The uninstall plan: what would be removed, how that plan is rendered for
//! review, and the filesystem-removal primitive used to carry it out.
//!
//! First relocated mechanically from `main.rs` (the `relocation` class in
//! `docs/architecture.md`); the protected-root judgment described at the end
//! was added here afterwards.
//! `dispatch()`'s call sites are unaffected: none of this module's functions
//! are called directly from `dispatch()`.
//!
//! This is deliberately a separate file from `uninstall.rs`, not folded into
//! it: `uninstall.rs` owns what `rocm uninstall` itself does — carrying the
//! plan out (`apply_uninstall_plan`, the one step that deletes), undoing the
//! installer's PATH change and deleting the running executable on Windows,
//! which cannot unlink itself. `storage.rs`
//! builds and renders a removal plan of its own (`rocm storage
//! remove-downloads`) and reuses this module's plan type and its
//! file-removal helpers to do it, so keeping them in `uninstall.rs` would
//! make `storage.rs` depend on a module whose name and doc comment both
//! describe the `uninstall` command's own, exclusive logic.
//!
//! This module owns: the plan types (`UninstallOptions`, `UninstallPlan`,
//! `UninstallPlanEntry`, `PlannedAs`, `RefusedRoot`), the `PlanAudience` a
//! rendered plan is written for (a person at a terminal, a captured caller, or
//! the assistant's preview), which decides what the dry-run footer says comes
//! next, building the plan (`build_uninstall_plan`, `build_uninstall_plan_for_home`,
//! `plan_installed_binaries`, and the installed-binary/shared-cache
//! discovery helpers behind them), rendering it (`render_uninstall_dry_run`,
//! `render_uninstall_plan`), the `[y/N]` confirmation prompt
//! (`confirm_uninstall`, and `confirm_proceeding_with`, which names the action
//! it asks about), and the filesystem removal primitive both
//! `uninstall.rs` and `storage.rs` call to carry a plan out (`remove_path`,
//! and the entry-resolution helpers behind it). `uninstall.rs` calls into it
//! for `PlanAudience`/`UninstallOptions`/`UninstallPlan`/`UninstallPlanEntry`/
//! `PlannedAs`/`build_uninstall_plan`/`confirm_uninstall`/`entry_path`/
//! `is_rocm_install_entry_name`/`measure_plan_sizes_with_spinner`/`recorded_location`/
//! `remove_path`/`render_uninstall_plan`; `storage.rs` calls into it for
//! `UninstallPlan`/`UninstallPlanEntry`/`confirm_proceeding_with`; `runtimes_cmd.rs`
//! calls into it for `confirm_uninstall` (the same `[y/N]` prompt, reused for
//! `rocm runtimes uninstall`); `chat/mcp_bridge.rs` calls into it for
//! `render_uninstall_dry_run` (the deterministic uninstall-preview tool
//! result, which renders for `PlanAudience::Assistant` itself and so does not
//! import the type); `deletion_properties.rs`'s recursive-deletion property
//! tests call into it for `PlanAudience` (the `uninstall_case` property renders
//! as `Captured`)/`UninstallOptions`/`build_uninstall_plan`/
//! `build_uninstall_plan_for_home`/`SharedCache`/`shared_cache_notes_for`/
//! `measure_plan_sizes`/`remove_path`/`render_uninstall_plan`.
//!
//! Building the plan also judges each config, data and cache root against the
//! protected locations (`judge_uninstall_root`), so a refused root lands in
//! `UninstallPlan::refused` with the advice that clears it, and records what
//! each planned entry was (`PlannedAs`) so `uninstall.rs` can check it again
//! right before removing it (with `entry_path`). An entry spelled through another
//! planned link is set aside at the end of the build (`finish_actions`), because
//! that path stops naming anything once the link is unlinked.
//!
//! `measure_plan_sizes` returns the sizes its callers store in `UninstallPlan::sizes`
//! before the review is printed, so each listed entry can show what it holds
//! (`PlanSizes`, `EntrySize`); the walk itself is `disk_usage.rs`'s, shared with
//! `rocm storage`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, daemon_binary_path};

use crate::disk_usage::{Measurement, measure_path};
use crate::managed_service_status::load_managed_services;
use crate::remove_with_fallback::first_then_on_failure;
use crate::{format_bytes, python_install, remote, uninstall};

mod links;

use links::leave_entries_behind_planned_links;
pub(crate) use links::recorded_location;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct UninstallOptions {
    pub(crate) yes: bool,
    pub(crate) dry_run: bool,
    pub(crate) keep_binaries: bool,
    pub(crate) keep_config: bool,
    pub(crate) keep_data: bool,
    pub(crate) keep_cache: bool,
    pub(crate) force_dev_binaries: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct UninstallPlanEntry {
    pub(crate) kind: &'static str,
    pub(crate) path: PathBuf,
    /// What the entry was when the review was made, checked again right
    /// before it is removed.
    pub(crate) planned: PlannedAs,
}

/// What a planned entry was at review time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlannedAs {
    /// A real directory, and where it really was.
    Dir(PathBuf),
    /// A symbolic link, and where the folder holding it really was.
    Link { parent: Option<PathBuf> },
    /// A file, and where the folder holding it really was.
    File { parent: Option<PathBuf> },
    /// Not re-checked (`rocm storage remove-downloads` entries, which have
    /// their own removal loop).
    Unchecked,
}

impl PlannedAs {
    /// A non-directory entry as it is now, with its folder resolved.
    pub(crate) fn non_dir(
        path: &Path,
        metadata: &fs::Metadata,
        canonicalize: Canonicalize<'_>,
    ) -> Self {
        let parent = path
            .parent()
            .map(|parent| {
                if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                }
            })
            .and_then(|parent| canonicalize(parent).ok());
        if metadata.file_type().is_symlink() {
            Self::Link { parent }
        } else {
            Self::File { parent }
        }
    }
}

/// A config/data/cache root `rocm uninstall` will not remove, and why.
#[derive(Debug, Clone)]
pub(crate) struct RefusedRoot {
    pub(crate) kind: &'static str,
    pub(crate) path: PathBuf,
    /// Where `path` really is, when only that (not its spelling) is protected:
    /// `.` run from home, or home reached through a symlinked parent.
    pub(crate) resolved: Option<PathBuf>,
    /// The resolved location whether or not it differs from `path`; where the
    /// marker would go for [`rocm_core::ProtectedLocation::NotMarked`].
    pub(crate) real: Option<PathBuf>,
    pub(crate) why: rocm_core::ProtectedLocation,
    pub(crate) source: rocm_core::AppPathSource,
}

impl RefusedRoot {
    /// What would clear this refusal, as one sentence. Every way named here is
    /// one the tests follow: `--keep-<kind>` leaves the root out of the plan;
    /// pointing the environment variable elsewhere moves it; creating the
    /// marker in a folder that is ROCm CLI's makes it removable. For a root
    /// that came from `setup.therock_venv` the flag comes first and moving the
    /// setting is advised against: the ROCm SDK is installed in that folder,
    /// and repointing the setting would leave it there, unknown to ROCm CLI.
    pub(crate) fn advice(&self) -> String {
        let keep = format!("re-run with --keep-{} to leave it in place", self.kind);
        let mut ways = Vec::new();
        if let rocm_core::AppPathSource::Env(var) = &self.source {
            ways.push(format!("point {var} at a folder of ROCm CLI's own"));
        }
        if self.why == rocm_core::ProtectedLocation::NotMarked {
            let real = self.real.as_deref().unwrap_or(&self.path);
            ways.push(format!(
                "if this folder belongs to ROCm CLI, create {}",
                real.join(rocm_core::ROCM_CLI_ROOT_MARKER).display()
            ));
        }
        let therock = matches!(self.source, rocm_core::AppPathSource::TheRockVenv(_));
        if therock {
            ways.insert(0, keep);
        } else {
            ways.push(keep);
        }
        let mut sentence = ways.join(", or ");
        if let Some(first) = sentence.get(..1) {
            sentence.replace_range(..1, &first.to_uppercase());
        }
        sentence.push('.');
        if therock {
            sentence.push_str(
                " Moving setup.therock_venv instead would orphan the ROCm SDK installed there.",
            );
        }
        match self.why {
            rocm_core::ProtectedLocation::NotMarked => sentence.push_str(
                " Folders created by ROCm CLI releases before this one carry no marker; a \
                 config.json or runtime registry inside it is not taken as proof that it is \
                 ROCm CLI's.",
            ),
            // No marker or setting makes these removable, so the claim holds.
            rocm_core::ProtectedLocation::FilesystemRoot
            | rocm_core::ProtectedLocation::Home
            | rocm_core::ProtectedLocation::ContainsHome
            | rocm_core::ProtectedLocation::SharedTopLevel
            | rocm_core::ProtectedLocation::OtherUsersHome
            | rocm_core::ProtectedLocation::System => sentence.push_str(
                " ROCm CLI never removes this folder itself; if you are sure what in it is \
                 ROCm CLI's, remove those files by hand.",
            ),
            // Removable once it resolves, so "never" would be false.
            rocm_core::ProtectedLocation::Unresolvable => {}
        }
        sentence
    }

    /// `<path> is <why> (<source>[; resolves to <resolved>])`.
    pub(crate) fn describe(&self) -> String {
        let resolved = self
            .resolved
            .as_ref()
            .map(|resolved| format!("; resolves to {}", resolved.display()))
            .unwrap_or_default();
        format!(
            "{} is {} ({}{resolved})",
            self.path.display(),
            self.why.describe(),
            self.source.describe()
        )
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct UninstallPlan {
    pub(crate) actions: Vec<UninstallPlanEntry>,
    /// Roots the plan would otherwise remove but that sit in a protected
    /// location. Any entry here refuses the whole uninstall.
    pub(crate) refused: Vec<RefusedRoot>,
    pub(crate) skipped: Vec<String>,
    pub(crate) warnings: Vec<String>,
    /// Installer PATH changes `rocm uninstall` undoes.
    pub(crate) path_edits: Vec<uninstall::PathEdit>,
    /// The installer's record of its PATH change, removed once that change is
    /// undone.
    pub(crate) path_record: Option<PathBuf>,
    /// The running executable, on Windows, which is deleted as the command exits.
    pub(crate) self_delete: Option<PathBuf>,
    /// How much each entry in `actions` holds, when the command measured them
    /// (`measure_plan_sizes`). Empty until then, and the review prints no size.
    pub(crate) sizes: PlanSizes,
}

/// What the review says an entry holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntrySize {
    /// The total below the entry; a floor when part of it could not be read.
    Measured(Measurement),
    /// The entry is a link. Removal unlinks it and never follows it
    /// (`remove_path`), so what it points to is not measured here, and the line
    /// says nothing about whether the target survives: one inside another
    /// planned folder goes with that folder, because `execute_plan` in
    /// `uninstall.rs` removes that folder whole with `remove_path` (scenario
    /// `uninstall-33`).
    LinkOnly,
    /// The entry is a folder inside another planned folder whose figure was read
    /// in full, so it already holds this one: on the default layout the cache
    /// folder sits inside the config and data folder. It is not walked again, and
    /// its line names the outermost such folder. Only when no planned folder
    /// that holds it was read in full is it measured on its own.
    InsideAnother { kind: &'static str },
    /// The entry is the same real folder as an entry listed before it, reached
    /// under another spelling (`dir` and `dir/../dir`, or through a link), so it
    /// is measured once, under the first.
    SameFolder { kind: &'static str },
    /// The entry could not be looked at, for instance because it vanished.
    Unknown,
}

/// The size of each planned entry, by path; nothing pairs two lists by
/// position.
#[derive(Debug, Clone, Default)]
pub(crate) struct PlanSizes(HashMap<PathBuf, EntrySize>);

impl PlanSizes {
    /// The text that follows an entry's path in the review, or nothing when the
    /// entry was not measured.
    fn suffix(&self, path: &Path) -> String {
        match self.0.get(path) {
            None => String::new(),
            Some(EntrySize::Measured(size)) if size.nothing_read() => " (size unknown)".to_owned(),
            Some(EntrySize::Measured(size)) if size.complete => {
                format!(" ({})", format_bytes(size.bytes))
            }
            Some(EntrySize::Measured(size)) => {
                format!(
                    " ({} or more; part could not be read)",
                    format_bytes(size.bytes)
                )
            }
            Some(EntrySize::LinkOnly) => {
                " (a link: this entry unlinks it and does not follow it)".to_owned()
            }
            Some(EntrySize::InsideAnother { kind }) => {
                format!(" (inside the {kind} entry, already counted there)")
            }
            Some(EntrySize::SameFolder { kind }) => {
                format!(" (the same folder as the {kind} entry, counted there)")
            }
            Some(EntrySize::Unknown) => " (size unknown)".to_owned(),
        }
    }
}

/// Measure what each entry of `plan` holds, so the review can show it before
/// anyone is asked.
///
/// A refused plan is not measured: it removes nothing, so there is no size
/// worth the wait. `progress` starts something to show while the tree is
/// walked, held until every entry is done and dropped before this returns, so
/// whatever it drew is gone before the review prints. It is called only when
/// there is a walk to wait for: a plan of links, of folders inside another
/// planned folder, or of entries that are already gone, never starts it.
/// `rocm uninstall` passes a spinner on stderr. The assistant's preview passes
/// nothing, because it runs inside the chat screen, where drawing on stderr
/// would draw over the conversation.
pub(crate) fn measure_plan_sizes<G>(
    plan: &UninstallPlan,
    measure: impl Fn(&Path) -> Measurement,
    progress: impl FnOnce() -> G,
) -> PlanSizes {
    if !plan.refused.is_empty() {
        return PlanSizes::default();
    }
    let mut progress = Some(progress);
    let mut running = None;
    let mut sizes = HashMap::new();
    {
        let mut measure_entry = |entry: &UninstallPlanEntry| {
            if matches!(entry.planned, PlannedAs::Link { .. }) {
                EntrySize::LinkOnly
            } else if fs::symlink_metadata(&entry.path).is_err() {
                EntrySize::Unknown
            } else {
                if running.is_none() {
                    running = progress.take().map(|start| start());
                }
                EntrySize::Measured(measure(&entry.path))
            }
        };
        // A folder listed twice under two spellings is one folder: only the
        // first is measured, since `enclosing_entries` skips an equal location
        // and would otherwise call both outermost and walk each in full.
        let mut first_folder: HashMap<&Path, &UninstallPlanEntry> = HashMap::new();
        let mut same_folder: HashMap<&Path, &'static str> = HashMap::new();
        for entry in &plan.actions {
            if let PlannedAs::Dir(real) = &entry.planned {
                match first_folder.entry(real.as_path()) {
                    Entry::Occupied(first) => {
                        same_folder.insert(entry.path.as_path(), first.get().kind);
                    }
                    Entry::Vacant(slot) => {
                        slot.insert(entry);
                    }
                }
            }
        }
        let measured_here =
            |entry: &&UninstallPlanEntry| !same_folder.contains_key(entry.path.as_path());
        // Outer folders first, so that whether one holds a folder inside it is
        // known from what was read, not assumed from where the folder is.
        for entry in plan.actions.iter().filter(measured_here) {
            if enclosing_entries(plan, entry).next().is_none() {
                sizes.insert(entry.path.clone(), measure_entry(entry));
            }
        }
        // Nested folders by how deep each really is (`PlannedAs::Dir`), not in
        // the order the plan lists them: `build_uninstall_plan_with` sorts
        // `plan.actions` by the path as spelled, so an entry spelled through a
        // link can be listed before the folder that really holds it. Every
        // folder that holds an entry is shallower than it, so is settled before
        // it is looked at.
        let mut nested: Vec<&UninstallPlanEntry> = plan
            .actions
            .iter()
            .filter(measured_here)
            .filter(|entry| enclosing_entries(plan, entry).next().is_some())
            .collect();
        nested.sort_by_key(|entry| real_depth(entry));
        for entry in nested {
            // The outermost folder that holds this one in full is where its
            // bytes appear on a line; it was measured, never counted elsewhere.
            let counted_in = enclosing_entries(plan, entry)
                .filter(|outer| match sizes.get(&outer.path) {
                    Some(EntrySize::Measured(size)) => size.complete,
                    Some(EntrySize::InsideAnother { .. }) => true,
                    _ => false,
                })
                .min_by_key(|outer| real_depth(outer));
            let size = match counted_in {
                Some(outer) => EntrySize::InsideAnother { kind: outer.kind },
                None => measure_entry(entry),
            };
            sizes.insert(entry.path.clone(), size);
        }
        for entry in &plan.actions {
            if let Some(kind) = same_folder.get(entry.path.as_path()) {
                sizes.insert(entry.path.clone(), EntrySize::SameFolder { kind });
            }
        }
    }
    drop(running);
    PlanSizes(sizes)
}

/// Where `entry` really is: the folder itself (`PlannedAs::Dir`), or a file
/// under its own name in the folder that held it (`PlannedAs::File`). A link is
/// never walked and an unchecked entry carries no location, so neither has one.
fn real_location(entry: &UninstallPlanEntry) -> Option<PathBuf> {
    match &entry.planned {
        PlannedAs::Dir(real) => Some(real.clone()),
        PlannedAs::File {
            parent: Some(parent),
        } => entry.path.file_name().map(|name| parent.join(name)),
        PlannedAs::File { parent: None } | PlannedAs::Link { .. } | PlannedAs::Unchecked => None,
    }
}

/// How many components `entry` really is at; a folder that holds another entry
/// is always shallower than it.
fn real_depth(entry: &UninstallPlanEntry) -> usize {
    real_location(entry).map_or(0, |real| real.components().count())
}

/// Every other planned folder that `entry` lies inside, judged on where each
/// really is, so a folder reached through a link is recognised as inside too,
/// and so is a file of the plan that sits in a planned folder. A folder at the
/// very same place is not inside it: the caller tells those apart first.
fn enclosing_entries<'a>(
    plan: &'a UninstallPlan,
    entry: &'a UninstallPlanEntry,
) -> impl Iterator<Item = &'a UninstallPlanEntry> {
    let inner = real_location(entry);
    plan.actions.iter().filter(move |other| {
        matches!((&other.planned, &inner), (PlannedAs::Dir(outer), Some(inner))
            if outer != inner && inner.starts_with(outer))
    })
}

/// [`measure_plan_sizes`] as `rocm uninstall` runs it: the real filesystem walk,
/// with a spinner on stderr while it lasts. Nothing is measured for a run that
/// nobody will decide on: a `--yes` run removes straight after the review, and a
/// run with no terminal and no `--yes` is refused right after it, so the walk
/// would only delay what follows. A dry run is measured whatever else was passed.
pub(crate) fn measure_plan_sizes_with_spinner(
    plan: &UninstallPlan,
    options: &UninstallOptions,
    interactive: bool,
) -> PlanSizes {
    if !options.dry_run && (options.yes || !interactive) {
        return PlanSizes::default();
    }
    measure_plan_sizes(plan, measure_path, || {
        crate::cli_progress::AnimatedSpinner::start("Measuring what would be removed")
    })
}

impl UninstallPlan {
    /// How to get past a refusal, derived from the refused roots themselves:
    /// the setting each one came from, which moves it, and its `--keep-<kind>`
    /// flag, which is exactly what leaves it out of the plan — so the advice
    /// cannot name a flag that does not clear it.
    pub(crate) fn refusal_advice(&self) -> Option<String> {
        if self.refused.is_empty() {
            return None;
        }
        let per_root = self
            .refused
            .iter()
            .map(|root| {
                if self.refused.len() == 1 {
                    root.advice()
                } else {
                    format!("For the {} folder: {}", root.kind, root.advice())
                }
            })
            .collect::<Vec<_>>();
        Some(per_root.join(" "))
    }

    /// The error a real (non-dry-run) uninstall stops with when anything was
    /// refused. It is raised before the confirmation prompt and before the
    /// first removal, which is what makes "nothing was removed" true.
    pub(crate) fn refusal_error(&self) -> Option<String> {
        let advice = self.refusal_advice()?;
        let reasons = self
            .refused
            .iter()
            .map(|root| format!("the {} folder {}", root.kind, root.describe()))
            .collect::<Vec<_>>()
            .join("; ");
        // No blanket "never removes" here: an unmarked folder becomes
        // removable once it carries the marker, which its advice says. The
        // advice adds that sentence only for the kinds it is true of.
        Some(format!(
            "uninstall refused, nothing was removed: {reasons}. {advice}"
        ))
    }
}

/// How a planned root resolves: where it really is, for display and for the
/// check made again right before removal.
pub(crate) type Canonicalize<'a> = &'a dyn Fn(&Path) -> io::Result<PathBuf>;

/// What `rocm uninstall` does with one config, data or cache root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RootJudgment {
    /// Remove it; `planned` is what it is now, to check again before removal.
    Remove { planned: PlannedAs },
    /// Refuse the whole uninstall. `shown` is the resolved location when it
    /// differs from the spelling; `real` is the resolved location regardless.
    Refuse {
        why: rocm_core::ProtectedLocation,
        shown: Option<PathBuf>,
        real: Option<PathBuf>,
    },
}

/// Judge the root `path` by [`rocm_core::uninstall_root_verdict`]: on its
/// spelling first, then on where it really is against where home and the
/// system locations really are — a real directory, the only kind removed
/// recursively, as a whole; a file or link by its resolved folder and its own
/// name. `.` run from home, `..` run from `~/proj`, home
/// reached through a symlinked parent (`/home -> var/home`), or `/usr/lib`
/// where `/lib -> usr/lib`, name a protected place without spelling it.
/// A real directory outside the home folder must also carry the marker.
pub(crate) fn judge_uninstall_root(
    path: &Path,
    metadata: &fs::Metadata,
    home: Option<&Path>,
    canonicalize: Canonicalize<'_>,
) -> RootJudgment {
    use rocm_core::{ProtectedLocation, UninstallRootVerdict};
    if let UninstallRootVerdict::Refused(why) = rocm_core::uninstall_root_verdict(path, home, &[])
        && !(why == ProtectedLocation::OtherUsersHome
            && metadata.is_dir()
            && resolves_inside_own_home(path, home, canonicalize))
    {
        return RootJudgment::Refuse {
            why,
            shown: None,
            real: None,
        };
    }
    let unresolvable = RootJudgment::Refuse {
        why: ProtectedLocation::Unresolvable,
        shown: None,
        real: None,
    };
    // Home is resolved like everything else here, failing closed. Only a home
    // folder that does not exist falls back to its spelling resolved as far as
    // it goes: an existing root cannot really be a place that does not exist,
    // so nothing it is compared against is lost. Any other failure would let a
    // root that really is home miss the comparison: refuse instead
    // (`a_home_folder_that_cannot_be_resolved_refuses_the_root`).
    let resolved_home = match home.map(canonicalize) {
        None => None,
        Some(Ok(real)) => Some(real),
        Some(Err(err)) if err.kind() == io::ErrorKind::NotFound => {
            home.map(rocm_core::resolve_path_through_symlinks)
        }
        Some(Err(_)) => return unresolvable,
    };
    // A system location that exists but cannot be resolved would drop out of
    // the comparison and leave its real location unprotected: refuse instead.
    let Some(resolved_system_roots) = resolved_system_roots(canonicalize) else {
        return unresolvable;
    };
    // `symlink_metadata`: a non-directory root is unlinked, never walked, so
    // the link itself is not followed. The folders above it are, by the OS,
    // so it is judged by where its folder really is: `~/x/config.json` with
    // `~/x -> /etc` is `/etc/config.json`. Only a refusal counts here; a file
    // holds no marker, so anything else is unlinked as before.
    if !metadata.is_dir() {
        let Some(real) = real_location_of_non_dir(path, canonicalize) else {
            return unresolvable;
        };
        if let UninstallRootVerdict::Refused(why) = rocm_core::uninstall_root_verdict(
            &real,
            resolved_home.as_deref(),
            &resolved_system_roots,
        ) {
            return RootJudgment::Refuse {
                why,
                shown: (real != path).then(|| real.clone()),
                real: Some(real),
            };
        }
        return RootJudgment::Remove {
            planned: PlannedAs::non_dir(path, metadata, canonicalize),
        };
    }
    // A directory that cannot be resolved cannot be judged by where it is, and
    // is about to be walked recursively: refuse rather than guess.
    let Ok(resolved) = canonicalize(path) else {
        return unresolvable;
    };
    let shown = (resolved != path).then(|| resolved.clone());
    let refuse = |why| RootJudgment::Refuse {
        why,
        shown: shown.clone(),
        real: Some(resolved.clone()),
    };
    match rocm_core::uninstall_root_verdict(
        &resolved,
        resolved_home.as_deref(),
        &resolved_system_roots,
    ) {
        UninstallRootVerdict::Refused(why) => refuse(why),
        UninstallRootVerdict::NeedsMarker if !is_root_marker(&resolved) => {
            refuse(ProtectedLocation::NotMarked)
        }
        UninstallRootVerdict::Allowed | UninstallRootVerdict::NeedsMarker => RootJudgment::Remove {
            planned: PlannedAs::Dir(resolved),
        },
    }
}

/// Where each of [`rocm_core::uninstall_system_roots`] really is. One that
/// does not exist protects nothing and is left out; `None` when one exists but
/// cannot be resolved.
fn resolved_system_roots(canonicalize: Canonicalize<'_>) -> Option<Vec<PathBuf>> {
    let mut resolved = Vec::new();
    for root in rocm_core::uninstall_system_roots() {
        match canonicalize(&root) {
            Ok(real) => resolved.push(real),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
    }
    Some(resolved)
}

/// A non-directory `path` with its folder resolved and its own name kept, so
/// a link root stays the link; `None` when the folder cannot be resolved.
fn real_location_of_non_dir(path: &Path, canonicalize: Canonicalize<'_>) -> Option<PathBuf> {
    let name = path.file_name()?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    canonicalize(parent).ok().map(|parent| parent.join(name))
}

/// Whether `dir` carries the marker as a regular file of its own. A link named
/// like the marker is not one: anything that can plant a link there could
/// point it at any file, and ROCm CLI only ever writes a plain file.
fn is_root_marker(dir: &Path) -> bool {
    fs::symlink_metadata(dir.join(rocm_core::ROCM_CLI_ROOT_MARKER))
        .is_ok_and(|meta| meta.file_type().is_file())
}

/// Whether the real directory `path` really is the user's home or inside it,
/// though spelled outside it — on Windows the temp folder is often spelled
/// with the home folder's short 8.3 name (`C:\Users\RUNNER~1\...`), which by
/// spelling alone is someone else's folder under `C:\Users`. Such a root is
/// judged by where it really is instead, which allows it inside home and
/// refuses it as the home folder itself.
///
/// A home that resolves to the top of the filesystem decides nothing: every
/// folder is inside it, so it cannot tell another user's folder from one of
/// the user's own.
fn resolves_inside_own_home(
    path: &Path,
    home: Option<&Path>,
    canonicalize: Canonicalize<'_>,
) -> bool {
    let (Some(home), Ok(resolved)) = (home, canonicalize(path)) else {
        return false;
    };
    let Ok(resolved_home) = canonicalize(home) else {
        return false;
    };
    resolved_home.parent().is_some()
        && rocm_core::runtime_path_is_same_or_inside(&resolved, &resolved_home)
}

pub(crate) fn build_uninstall_plan(
    paths: &AppPaths,
    sources: &rocm_core::AppPathSources,
    options: &UninstallOptions,
) -> Result<UninstallPlan> {
    build_uninstall_plan_for_home(
        paths,
        sources,
        options,
        rocm_core::runtime_home_dir().as_deref(),
    )
}

/// [`build_uninstall_plan`] judged against `home` rather than the process's
/// own, so the protected-root check can be tested in a sandbox.
pub(crate) fn build_uninstall_plan_for_home(
    paths: &AppPaths,
    sources: &rocm_core::AppPathSources,
    options: &UninstallOptions,
    home: Option<&Path>,
) -> Result<UninstallPlan> {
    build_uninstall_plan_with(
        paths,
        sources,
        options,
        home,
        &rocm_core::canonicalize_for_compare,
    )
}

/// [`build_uninstall_plan_for_home`] with the resolver passed in, so a test
/// can make a root unresolvable.
pub(crate) fn build_uninstall_plan_with(
    paths: &AppPaths,
    sources: &rocm_core::AppPathSources,
    options: &UninstallOptions,
    home: Option<&Path>,
    canonicalize: Canonicalize<'_>,
) -> Result<UninstallPlan> {
    let mut plan = UninstallPlan::default();

    plan_installed_binaries(
        &mut plan,
        options,
        || daemon_binary_path().context("failed to discover current rocm executable"),
        home,
        canonicalize,
    )?;

    for (keep, kind, path, source) in [
        (
            options.keep_config,
            "config",
            paths.config_dir.clone(),
            &sources.config,
        ),
        (
            options.keep_data,
            "data",
            paths.data_dir.clone(),
            &sources.data,
        ),
        (
            options.keep_cache,
            "cache",
            paths.cache_dir.clone(),
            &sources.cache,
        ),
    ] {
        if keep {
            plan.skipped
                .push(format!("{kind} removal disabled by command line flag"));
            continue;
        }
        // Planned under the spelling `remove_path` acts on, so the review names
        // the entry that is actually removed, and `dir/` and `dir` dedup to one
        // line. Existence is the entry's own, not its target's: a dangling link
        // is listed and then really removed, instead of reported as absent.
        // A failed check is not an absence either: it fails the plan, so the
        // uninstall stops before removing anything instead of leaving a folder
        // that may still be on disk out of the review.
        let Some((path, metadata)) = existing_entry(&path)
            .with_context(|| format!("failed to check the {kind} folder {}", path.display()))?
        else {
            plan.skipped
                .push(format!("{kind} path not present: {}", path.display()));
            continue;
        };
        // These roots come from environment variables or `setup.therock_venv`,
        // so `/` or the home folder is one typo away.
        match judge_uninstall_root(&path, &metadata, home, canonicalize) {
            RootJudgment::Refuse { why, shown, real } => plan.refused.push(RefusedRoot {
                kind,
                path,
                resolved: shown,
                real,
                why,
                source: source.clone(),
            }),
            RootJudgment::Remove { planned } => plan.actions.push(UninstallPlanEntry {
                kind,
                path,
                planned,
            }),
        }
    }

    let managed_services = load_managed_services(paths).unwrap_or_default();
    if !managed_services.is_empty() {
        plan.warnings.push(format!(
            "{} managed service record(s) exist under {}; background processes are not stopped automatically in this pass",
            managed_services.len(),
            paths.services_dir().display()
        ));
    }

    // Only a helper that is running can be left behind. "Uninstall does not stop
    // it" is said only where that is the whole story: with a watcher enabled the
    // helper stays up; an idle one is already on its way out.
    if let Some(note) = crate::background_helper::background_helper_note(paths)
        && note.running
    {
        plan.warnings.push(if note.outlives {
            format!("{}; uninstall does not stop it", note.text)
        } else {
            note.text
        });
    }

    // Remote sessions are worse than local ones to drop silently. The model runs
    // on someone else's machine and its endpoint is published there, so removing
    // the record here does not stop either — it only destroys the last thing that
    // knew they existed. Name them and the command that tears them down properly.
    //
    // A read that fails is reported, not defaulted away. `load_all` already warns
    // past an individual unreadable record and keeps going, so an `Err` here is a
    // directory-level I/O failure, and a missing directory is `Ok`. Taking the
    // default would state "there are none" on the one path where we do not know —
    // and this plan goes on to delete the data directory those records live in,
    // so the warning that something is still published elsewhere would be lost at
    // exactly the moment it was the last copy.
    let loaded = match remote::session::load_all(paths) {
        Ok(loaded) => loaded,
        Err(error) => {
            plan.warnings.push(format!(
                "could not read the remote session records under {}: {error:#}\n\
                 This pass cannot tell whether models are still running on other machines with \
                 their endpoints published. Check with `rocm remote status` before continuing.",
                paths.remote_sessions_dir().display()
            ));
            remote::session::LoadedSessions::default()
        }
    };
    // A refused record is still a session this machine started, and its model
    // may still be running; it is only unsafe to act on. Count it here too, or
    // the uninstall would delete its last trace without a word.
    if !loaded.refused.is_empty() {
        plan.warnings.push(format!(
            "{} remote session record(s) under {} could not be used and may still name models \
             running on remote machines: {}. `rocm remote stop` cannot reach these; check \
             each machine before removing them.",
            loaded.refused.len(),
            paths.remote_sessions_dir().display(),
            loaded
                .refused
                .iter()
                .map(|path| crate::remote::session::shown_path(path))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let remote_sessions = loaded.records;
    if !remote_sessions.is_empty() {
        plan.warnings.push(format!(
            "{} remote session record(s) exist under {}; their models keep running on the \
             remote machines and their endpoints stay published. Removing these records only \
             loses track of them - run `rocm remote stop <session>` for each first: {}",
            remote_sessions.len(),
            paths.remote_sessions_dir().display(),
            remote_sessions
                .iter()
                .map(|session| session.session_id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    finish_actions(&mut plan, &shared_cache_candidates());
    Ok(plan)
}

/// Settle which entries the plan really removes, then describe what that
/// leaves: the notes about shared caches are about the entries that remain, so
/// they are computed after the entries that stay in place have left the list.
fn finish_actions(plan: &mut UninstallPlan, shared: &[SharedCache]) {
    leave_entries_behind_planned_links(plan);
    plan.warnings
        .extend(shared_cache_notes_for(&plan.actions, shared));
    // Sorted so `dedup_by` sees a path planned twice side by side. A path also
    // sorts before every path inside it, so a folder is removed before anything
    // planned inside it, which is then gone by its turn: `recheck` in
    // `uninstall.rs` reports such an entry as removed rather than stopping
    // (`an_entry_removed_with_an_earlier_one_is_still_reported`).
    plan.actions
        .sort_by(|left, right| left.path.cmp(&right.path));
    plan.actions.dedup_by(|left, right| left.path == right.path);
}

/// Plan removing the installed binaries beside the running one, which
/// `current_exe` names, undoing the installer's PATH change for their folder,
/// and removing the fish completion script it recorded writing for them.
/// `--keep-binaries` keeps all three, and so does a cargo build's folder or a
/// Python environment a package manager may own (`python_install.rs`).
pub(crate) fn plan_installed_binaries(
    plan: &mut UninstallPlan,
    options: &UninstallOptions,
    current_exe: impl FnOnce() -> Result<PathBuf>,
    home: Option<&Path>,
    canonicalize: Canonicalize<'_>,
) -> Result<()> {
    if options.keep_binaries {
        // The PATH change and the completions only serve the binaries, so
        // they stay with them.
        plan.skipped.push(
            "binary removal disabled by --keep-binaries, so any PATH change and fish completions \
             the installer made stay too"
                .to_owned(),
        );
        return Ok(());
    }
    let current_exe = current_exe()?;
    if is_dev_binary_layout(&current_exe) && !options.force_dev_binaries {
        plan.skipped.push(format!(
            "binary removal skipped because {} looks like a cargo target build; pass --force-dev-binaries to remove sibling debug/release binaries",
            current_exe.display()
        ));
        return Ok(());
    }
    // A wheel's files are listed in its `RECORD`; deleting them behind pip's
    // back leaves pip reporting a package it can no longer remove.
    // `--force-dev-binaries` does not reach this: it is read only in the
    // `is_dev_binary_layout` check above, and nothing here consults it (the unit
    // test `force_dev_binaries_does_not_reach_a_python_environment` in
    // `python_install.rs` runs the plan with it set).
    if python_install::is_python_managed_layout(&current_exe) {
        plan.skipped.push(python_install::skip_notice(&current_exe));
        return Ok(());
    }
    let binaries = collect_installed_binary_candidates(&current_exe)?;
    for path in &binaries {
        // Windows will not unlink a running image; it is deleted as the
        // command exits instead.
        if is_running_executable(path, &current_exe, cfg!(windows)) {
            plan.self_delete = Some(path.clone());
            continue;
        }
        // The PATH record goes only once its change is undone; see
        // `uninstall::plan_path_edits`.
        if path.file_name().and_then(|name| name.to_str()) == Some(uninstall::PATH_EDIT_RECORD) {
            continue;
        }
        let planned = fs::symlink_metadata(path).map_or(PlannedAs::Unchecked, |meta| {
            PlannedAs::non_dir(path, &meta, canonicalize)
        });
        plan.actions.push(UninstallPlanEntry {
            kind: "binary",
            path: path.clone(),
            planned,
        });
    }
    if let Some(bin_dir) = current_exe.parent() {
        uninstall::plan_path_edits(plan, bin_dir, &binaries, home);
    }
    Ok(())
}

/// Whether `path`, an entry of the running executable's folder, is the running
/// executable itself, which only Windows has to treat specially. Windows names
/// are case-insensitive, and the running image may report its own name in
/// another case, or in its 8.3 short form (`ROCM.EXE`), than the folder listing
/// does; missing it would plan an ordinary removal that Windows refuses.
fn is_running_executable(path: &Path, current_exe: &Path, windows: bool) -> bool {
    if !windows {
        return false;
    }
    path == current_exe
        || (path.parent() == current_exe.parent()
            && path
                .file_name()
                .zip(current_exe.file_name())
                .is_some_and(|(name, exe)| {
                    name.to_string_lossy()
                        .eq_ignore_ascii_case(&exe.to_string_lossy())
                }))
}

/// The in-process `uninstall --dry-run` the assistant and dashboard run.
///
/// Honours the same `--keep-*` and `--force-dev-binaries` flags as the real
/// command: a refusal's advice is to re-run with `--keep-<kind>`, and a preview
/// that ignored the flag would keep repeating that advice after it was taken.
///
/// Where each folder came from is derived from `paths` itself
/// ([`rocm_core::AppPathSources::for_paths`]): the source of a folder
/// discovery would pick is discovery's, and a folder it would not pick is
/// reported as pinned — so the source shown can never belong to a different
/// folder than the one judged.
pub(crate) fn render_uninstall_dry_run(paths: &AppPaths, args: &[String]) -> Result<String> {
    let sources = rocm_core::AppPathSources::for_paths(paths);
    render_uninstall_dry_run_with(
        paths,
        &sources,
        args,
        rocm_core::runtime_home_dir().as_deref(),
    )
}

pub(crate) fn render_uninstall_dry_run_with(
    paths: &AppPaths,
    sources: &rocm_core::AppPathSources,
    args: &[String],
    home: Option<&Path>,
) -> Result<String> {
    let options = UninstallOptions {
        dry_run: true,
        keep_binaries: crate::rocm_argv::chat_cli_has_flag(args, "--keep-binaries"),
        keep_config: crate::rocm_argv::chat_cli_has_flag(args, "--keep-config"),
        keep_data: crate::rocm_argv::chat_cli_has_flag(args, "--keep-data"),
        keep_cache: crate::rocm_argv::chat_cli_has_flag(args, "--keep-cache"),
        force_dev_binaries: crate::rocm_argv::chat_cli_has_flag(args, "--force-dev-binaries"),
        ..UninstallOptions::default()
    };
    let mut plan = build_uninstall_plan_for_home(paths, sources, &options, home)?;
    // No progress indicator: this runs inside the chat screen (see
    // `measure_plan_sizes`).
    plan.sizes = measure_plan_sizes(&plan, measure_path, || ());
    Ok(render_uninstall_plan(
        &plan,
        &options,
        PlanAudience::Assistant,
    ))
}

/// Who reads a rendered plan, which decides what its dry-run footer can truthfully
/// say comes next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanAudience {
    /// A person at a terminal ran `rocm uninstall --dry-run` themselves: running
    /// the same command again without `--dry-run` is the next step.
    Terminal,
    /// The output is captured by a caller (a script, the dashboard, the daemon's
    /// tool). Whatever drives that caller has its own way to proceed, so there
    /// is no next step to name; "run it again" would address the wrong reader.
    Captured,
    /// The assistant's read-only preview tool: it offers no command to run next,
    /// since the removal itself goes through an approval step. (A refused
    /// preview still names the `--keep-<kind>` flag that clears the refusal.)
    Assistant,
}

impl PlanAudience {
    /// The audience for `rocm uninstall` itself, from whether `interactive_terminal`
    /// holds: stdin and stdout are both terminals. A dry run with either one
    /// redirected, `--dry-run < /dev/null` at a terminal for one, is `Captured`
    /// and prints no footer.
    pub(crate) const fn for_command(interactive_terminal: bool) -> Self {
        if interactive_terminal {
            Self::Terminal
        } else {
            Self::Captured
        }
    }

    /// What a dry run says to do next, if anything.
    const fn dry_run_footer(self) -> Option<&'static str> {
        match self {
            Self::Terminal => {
                Some("Nothing was removed. To remove these items, run it again without --dry-run.")
            }
            Self::Captured => None,
            // The assistant's own uninstall is an approval action; see
            // `lifecycle_read_mutate_split_is_honest` in `tool_policy.rs`.
            Self::Assistant => Some("Nothing was removed. Removal needs your approval."),
        }
    }
}

pub(crate) fn render_uninstall_plan(
    plan: &UninstallPlan,
    options: &UninstallOptions,
    audience: PlanAudience,
) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Uninstall review");
    let _ = writeln!(output);
    let removals = uninstall::removal_count(plan);
    if uninstall::plan_is_empty(plan) {
        let _ = writeln!(output, "Nothing managed by rocm-cli would be removed.");
    } else if removals > 0 {
        let _ = writeln!(output, "{removals} item(s) would be removed:");
        for entry in &plan.actions {
            let _ = writeln!(
                output,
                "  - {}: {}{}",
                entry.kind,
                entry.path.display(),
                plan.sizes.suffix(&entry.path)
            );
        }
    }
    uninstall::render_extra_plan(&mut output, plan);
    // Said on every real run that will remove something, with or without a
    // question first: `--yes` skips the question, not the permanence. A dry run
    // removes nothing and ends with its own footer, and a refused plan removes
    // nothing either.
    if removals > 0 && !options.dry_run && plan.refused.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(
            output,
            "Removal is permanent: nothing is moved to a trash, and rocm keeps no copy."
        );
    }
    if !plan.refused.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(
            output,
            "Refused (nothing is removed while any of these is listed):"
        );
    }
    for root in &plan.refused {
        let _ = writeln!(output, "  - {}: {}", root.kind, root.describe());
    }
    if !plan.warnings.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(output, "Please review:");
    }
    for warning in &plan.warnings {
        let _ = writeln!(output, "  - {warning}");
    }
    if !plan.skipped.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(output, "Left alone:");
    }
    for skipped in &plan.skipped {
        let _ = writeln!(output, "  - {skipped}");
    }
    if options.dry_run {
        if let Some(advice) = plan.refusal_advice() {
            // Whoever reads it, a refused dry run says what clears the refusal
            // instead of a next step: there is none until it is cleared.
            let _ = writeln!(output);
            let _ = writeln!(output, "This uninstall would be refused. {advice}");
        } else if !uninstall::plan_is_empty(plan)
            && let Some(footer) = audience.dry_run_footer()
        {
            // An empty plan has nothing to approve, so a dry run says nothing
            // about a next step.
            let _ = writeln!(output);
            let _ = writeln!(output, "{footer}");
        }
    }
    output
}

/// A shared cache, named the two ways a plan may need to talk about it.
pub(crate) struct SharedCache {
    pub(crate) path: PathBuf,
    /// Leads the "left in place" note, which ends "... not removed: <path>".
    pub(crate) kept: &'static str,
    /// What the cache is, for the "will be deleted" warning.
    pub(crate) name: &'static str,
    /// Why losing it matters, as a sentence.
    pub(crate) loss: &'static str,
    /// `it` or `them`, to agree with `name`.
    pub(crate) pronoun: &'static str,
}

/// Caches that ROCm CLI causes to be filled but does not own.
///
/// These are usually the largest things on disk after an install, so a plan
/// that stays silent about them reads as a clean slate it does not deliver.
/// Each one that exists is reported either way: left in place when it sits
/// outside every root being removed, or deleted when it sits inside one — the
/// case where staying silent would be worst, because a root pointed at
/// something like `~/.cache` takes these caches with it.
///
/// Takes the candidates as an argument so the classification is testable
/// without depending on the caller's real environment.
///
/// A planned root only takes a cache with it when it is a real directory: a
/// root that is a symlink is unlinked, never followed, so what sits behind it
/// survives. Containment is judged on resolved paths when both resolve, so a
/// cache reached through a linked ancestor is still recognised as inside.
pub(crate) fn shared_cache_notes_for(
    planned: &[UninstallPlanEntry],
    candidates: &[SharedCache],
) -> Vec<String> {
    let removed_dirs: Vec<&UninstallPlanEntry> = planned
        .iter()
        // `symlink_metadata` reports a symlink as not a directory.
        .filter(|entry| fs::symlink_metadata(&entry.path).is_ok_and(|metadata| metadata.is_dir()))
        .collect();
    let inside = |cache: &Path, root: &Path| match (cache.canonicalize(), root.canonicalize()) {
        (Ok(cache), Ok(root)) => cache.starts_with(root),
        _ => cache.starts_with(root),
    };

    let mut deleted = Vec::new();
    let mut kept = Vec::new();
    for cache in candidates.iter().filter(|cache| cache.path.exists()) {
        if let Some(root) = removed_dirs
            .iter()
            .find(|root| inside(&cache.path, &root.path))
        {
            deleted.push(format!(
                "{} WILL BE DELETED: {} is inside the {} folder being removed ({}). {} \
                 Re-run with --keep-{} to keep {}.",
                cache.name,
                cache.path.display(),
                root.kind,
                root.path.display(),
                cache.loss,
                root.kind,
                cache.pronoun,
            ));
        } else {
            kept.push(format!(
                "{} not removed: {}",
                cache.kept,
                cache.path.display()
            ));
        }
    }
    // Deletions first: they are the notes a reader must not skim past.
    deleted.extend(kept);
    deleted
}

/// The shared caches worth reporting, with why each matters.
fn shared_cache_candidates() -> Vec<SharedCache> {
    let mut candidates = Vec::new();

    // `uv` writes to `UV_CACHE_DIR` when set, otherwise its own default. Read it
    // rather than assuming a location, so this stays correct wherever the cache
    // has been pointed.
    let uv_cache = env_path("UV_CACHE_DIR")
        .or_else(|| rocm_core::runtime_home_dir().map(|home| home.join(".cache").join("uv")));
    if let Some(path) = uv_cache {
        candidates.push(SharedCache {
            path,
            kept: "the uv package cache is shared with other uv projects on this computer and is",
            name: "the uv package cache",
            loss: "It is shared with other uv projects on this computer.",
            pronoun: "it",
        });
    }

    let hf_cache = env_path("HF_HOME")
        .map(|home| home.join("hub"))
        .or_else(|| env_path("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| {
            rocm_core::runtime_home_dir()
                .map(|home| home.join(".cache").join("huggingface").join("hub"))
        });
    if let Some(path) = hf_cache {
        candidates.push(SharedCache {
            path,
            kept: "downloaded model files are slow to fetch again and may include your own, so they are",
            name: "downloaded model files",
            loss: "They are slow to fetch again and may include your own.",
            pronoun: "them",
        });
    }

    candidates
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

pub(crate) fn confirm_uninstall() -> Result<bool> {
    confirm_proceeding_with("uninstall")
}

/// Ask `Proceed with <action>? [y/N]: ` on the terminal, so a command that
/// reuses this plan names what it is about to do rather than an uninstall.
pub(crate) fn confirm_proceeding_with(action: &str) -> Result<bool> {
    rocm_core::confirm::print_prompt(&mut io::stdout(), &proceed_prompt(action))
        .context("failed to write the confirmation prompt")?;
    rocm_core::confirm::read_answer(&mut io::stdin().lock(), &mut io::stdout())
        .context("failed to read the confirmation")
}

fn proceed_prompt(action: &str) -> String {
    format!("Proceed with {action}? [y/N]: ")
}

fn collect_installed_binary_candidates(current_exe: &Path) -> Result<Vec<PathBuf>> {
    let binary_dir = current_exe
        .parent()
        .context("current executable has no parent directory")?;
    let mut binaries = Vec::new();
    for entry in fs::read_dir(binary_dir)
        .with_context(|| format!("failed to read {}", binary_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !path.is_file() {
            continue;
        }
        if is_rocm_install_entry_name(name) {
            binaries.push(path);
        }
    }
    binaries.sort();
    Ok(binaries)
}

pub(crate) fn is_rocm_install_entry_name(name: &str) -> bool {
    if name == ".rocm-cli-manifest" || name == uninstall::PATH_EDIT_RECORD {
        return true;
    }
    let normalized = name.strip_suffix(".exe").unwrap_or(name);
    normalized == "rocm"
        || normalized == "rocmd"
        || normalized == "rocm-codex"
        || normalized.starts_with("rocm-engine-")
}

fn is_dev_binary_layout(path: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(parent_name) = parent.file_name().and_then(|value| value.to_str()) else {
        return false;
    };
    if parent_name != "debug" && parent_name != "release" {
        return false;
    }
    parent
        .parent()
        .and_then(|value| value.file_name())
        .and_then(|value| value.to_str())
        == Some("target")
}

/// `path` respelled so it names the final entry itself.
///
/// A trailing separator (`link/`) or a trailing `.` (`link/.`) makes the kernel
/// resolve a final symlink, so `symlink_metadata` reports the link's *target*
/// directory and a recursive delete walks into it. Rebuilding the path from its
/// components drops exactly those spellings (plus repeated separators and
/// interior `.`), none of which otherwise change which entry is named. `..` is
/// kept: dropping it lexically would change the meaning through a link.
pub(crate) fn entry_path(path: &Path) -> PathBuf {
    path.components().collect()
}

/// Does `path`'s text end in a separator or a final `.` (`x/`, `x/.`)? The
/// kernel only lets such a spelling name a directory, so `notes.txt/` names
/// nothing even though `notes.txt` exists.
fn spelled_as_directory(path: &Path) -> bool {
    let text = path.as_os_str().as_encoded_bytes();
    let is_separator = |byte: u8| std::path::is_separator(char::from(byte));
    match text {
        [.., last] if is_separator(*last) => true,
        [.., before, b'.'] => is_separator(*before),
        _ => false,
    }
}

/// The entry `path` names, as [`entry_path`] spells it, with its own
/// (link-not-followed) metadata — or `None` when nothing is there.
///
/// A spelling that can only name a directory (see [`spelled_as_directory`])
/// names nothing when the entry is a regular file, so that counts as absent
/// rather than letting the respelling turn `notes.txt/` into `notes.txt`. A
/// symlink is still the entry: it is what [`remove_path`] unlinks.
fn existing_entry(path: &Path) -> io::Result<Option<(PathBuf, fs::Metadata)>> {
    let entry = entry_path(path);
    // Not `path.exists()`: that follows links, so a dangling link would read as
    // already gone, be skipped, and still be reported as removed by the caller.
    // "Not a directory" means a folder on the way is really a file (as in
    // `notes.txt/../x`), so the path names nothing, the same as "not found".
    // Any other failure is a real error, not an absence.
    let metadata = match fs::symlink_metadata(&entry) {
        Ok(metadata) => metadata,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if spelled_as_directory(path) && !metadata.is_dir() && !metadata.file_type().is_symlink() {
        return Ok(None);
    }
    Ok(Some((entry, metadata)))
}

/// Remove the entry `path` names: a file or symlink is unlinked (never
/// followed, however `path` is spelled), a real directory is removed
/// recursively, and an entry that is already gone is a no-op.
///
/// Normalizing here rather than only at plan time covers every caller —
/// `rocm uninstall` and `rocm storage remove-downloads` — whatever spelling
/// their plan carries.
pub(crate) fn remove_path(path: &Path) -> Result<()> {
    let Some((path, metadata)) =
        existing_entry(path).with_context(|| format!("failed to stat {}", path.display()))?
    else {
        return Ok(());
    };
    let path = path.as_path();
    if metadata.file_type().is_symlink() || metadata.is_file() {
        // A directory symlink or junction on Windows is removed with
        // `remove_dir`; `first_then_on_failure`'s own doc comment covers why
        // this is shared with `comfyui::source_swap::remove_path_io` instead
        // of duplicated.
        first_then_on_failure(|| fs::remove_file(path), || fs::remove_dir(path))
            .with_context(|| format!("failed to remove {}", path.display()))?;
    } else if metadata.is_dir() {
        fs::remove_dir_all(path).with_context(|| format!("failed to remove {}", path.display()))?;
    } else {
        bail!("unsupported filesystem entry for {}", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{ScopedTestEnv, test_paths};
    use serde_json::json;

    fn plan_with_a_binary() -> UninstallPlan {
        UninstallPlan {
            self_delete: Some(PathBuf::from("/opt/bin/rocm")),
            ..UninstallPlan::default()
        }
    }

    fn dry_run() -> UninstallOptions {
        UninstallOptions {
            dry_run: true,
            ..UninstallOptions::default()
        }
    }

    /// A person at a terminal who dry-runs is told to run the same command again
    /// without `--dry-run`: the next step is a rerun, not a control the command
    /// line lacks. The scenario `uninstall-07` runs it again at a terminal and
    /// checks that the listed folder goes.
    #[test]
    fn terminal_dry_run_footer_says_to_run_it_again_without_dry_run() {
        let output =
            render_uninstall_plan(&plan_with_a_binary(), &dry_run(), PlanAudience::Terminal);
        assert!(
            output.ends_with(
                "\nNothing was removed. To remove these items, run it again without --dry-run.\n"
            ),
            "unexpected footer in:\n{output}"
        );
        assert!(!output.contains("Review uninstall"), "{output}");
    }

    /// Output a caller captures is not addressed to someone who can rerun it, so
    /// it carries no next step (the dashboard's `/uninstall` and the daemon's
    /// `rocm_command` tool run the dry run as a subprocess, where the real step
    /// is theirs to offer).
    #[test]
    fn captured_dry_run_names_no_next_step() {
        let output =
            render_uninstall_plan(&plan_with_a_binary(), &dry_run(), PlanAudience::Captured);
        assert!(!output.contains("Nothing was removed."), "{output}");
        assert!(!output.contains("run it again"), "{output}");
        assert!(output.contains("1 item(s) would be removed:"), "{output}");
    }

    /// The command picks its audience from whether it has a terminal.
    #[test]
    fn the_command_is_addressed_to_a_terminal_only_when_it_has_one() {
        assert_eq!(PlanAudience::for_command(true), PlanAudience::Terminal);
        assert_eq!(PlanAudience::for_command(false), PlanAudience::Captured);
    }

    /// An empty plan has nothing to approve, so a dry run adds no next step for
    /// anyone; a real run adds none either, since its confirmation prompt follows.
    #[test]
    fn footer_is_only_for_a_dry_run_that_has_something_to_remove() {
        for audience in [
            PlanAudience::Terminal,
            PlanAudience::Captured,
            PlanAudience::Assistant,
        ] {
            let empty = render_uninstall_plan(&UninstallPlan::default(), &dry_run(), audience);
            assert!(!empty.contains("Nothing was removed."), "{empty}");
            let real_run = render_uninstall_plan(
                &plan_with_a_binary(),
                &UninstallOptions::default(),
                audience,
            );
            assert!(!real_run.contains("Nothing was removed."), "{real_run}");
        }
    }

    /// The assistant's preview has no command line to offer, so it must not point at a
    /// command line it cannot run; what it can truthfully say is that removal
    /// needs approval (`lifecycle_read_mutate_split_is_honest` in `tool_policy.rs` pins
    /// that its own `uninstall` is an approval action). It does not say "these
    /// items": the preview always plans with the default options, while the
    /// approval carries the user's own.
    #[test]
    fn assistant_dry_run_footer_names_no_command() {
        let output =
            render_uninstall_plan(&plan_with_a_binary(), &dry_run(), PlanAudience::Assistant);
        assert!(
            output.ends_with("\nNothing was removed. Removal needs your approval.\n"),
            "unexpected footer in:\n{output}"
        );
        assert!(!output.contains("rocm uninstall"), "{output}");
        assert!(!output.contains("these items"), "{output}");
    }

    fn test_shared_cache(path: PathBuf) -> super::SharedCache {
        super::SharedCache {
            path,
            kept: "the uv package cache is shared with other uv projects on this computer and is",
            name: "the uv package cache",
            loss: "It is shared with other uv projects on this computer.",
            pronoun: "it",
        }
    }

    fn planned_root(kind: &'static str, path: PathBuf) -> super::UninstallPlanEntry {
        super::UninstallPlanEntry {
            kind,
            path,
            planned: super::PlannedAs::Unchecked,
        }
    }

    /// A shared cache inside a root uninstall removes is deleted with it, so the
    /// plan must say so — loudly, with the flag that keeps it — rather than
    /// drop the note it would otherwise print. This is the `~/.cache` case:
    /// the warning used to vanish exactly when the cache was about to go.
    #[test]
    fn shared_cache_inside_a_removed_root_is_reported_as_deleted() {
        let root = std::env::temp_dir().join(format!("rocm-shared-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let cache = root.join("dot-cache");
        let inside = cache.join("uv");
        std::fs::create_dir_all(&inside).unwrap();

        let notes = super::shared_cache_notes_for(
            &[planned_root("cache", cache.clone())],
            &[test_shared_cache(inside.clone())],
        );
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(notes.len(), 1, "{notes:?}");
        let note = &notes[0];
        assert!(note.contains("WILL BE DELETED"), "{note}");
        assert!(note.contains(&inside.display().to_string()), "{note}");
        assert!(note.contains(&cache.display().to_string()), "{note}");
        // The advice is checked against the plan in
        // `uninstall_keep_flag_named_by_the_shared_cache_warning_keeps_it`.
        assert!(note.contains("--keep-cache"), "{note}");
    }

    /// The flag the warning names really keeps the cache: with it, the root
    /// leaves the plan and the same cache is reported as left in place.
    #[test]
    fn uninstall_keep_flag_named_by_the_shared_cache_warning_keeps_it() {
        let root = std::env::temp_dir().join(format!("rocm-shared-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("dot-cache"),
        };
        let inside = paths.cache_dir.join("uv");
        std::fs::create_dir_all(&inside).unwrap();
        let options = super::UninstallOptions {
            keep_binaries: true,
            keep_cache: true,
            ..super::UninstallOptions::default()
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &options,
            None,
        )
        .unwrap();
        let notes = super::shared_cache_notes_for(&plan.actions, &[test_shared_cache(inside)]);
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            plan.actions.iter().all(|entry| entry.kind != "cache"),
            "{plan:?}"
        );
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("not removed"), "{notes:?}");
    }

    /// A root that is a symlink is unlinked, never followed, so a cache behind
    /// it survives and must not be reported as deleted.
    #[test]
    #[cfg(unix)]
    fn shared_cache_behind_a_linked_root_is_not_reported_as_deleted() {
        let root = std::env::temp_dir().join(format!("rocm-shared-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let real = root.join("real-cache");
        let inside = real.join("uv");
        std::fs::create_dir_all(&inside).unwrap();
        let link = root.join("cache-link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let notes = super::shared_cache_notes_for(
            &[planned_root("cache", link)],
            &[test_shared_cache(link_join_uv(&root))],
        );
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("not removed"), "{notes:?}");
    }

    #[cfg(unix)]
    fn link_join_uv(root: &Path) -> PathBuf {
        root.join("cache-link").join("uv")
    }

    /// A cache that exists outside everything being removed is reported, with
    /// its path, so the plan does not imply a clean slate it will not deliver.
    #[test]
    fn shared_cache_notes_report_paths_left_behind() {
        let root = std::env::temp_dir().join(format!("rocm-shared-out-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let outside = root.join("elsewhere").join("uv");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(root.join("data")).unwrap();

        let notes = super::shared_cache_notes_for(
            &[planned_root("data", root.join("data"))],
            &[test_shared_cache(outside.clone())],
        );

        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains("not removed"), "{notes:?}");
        assert!(
            notes[0].contains(&outside.display().to_string()),
            "{notes:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A cache that does not exist is not worth mentioning.
    #[test]
    fn shared_cache_notes_ignore_missing_paths() {
        let missing = std::env::temp_dir().join("rocm-definitely-not-here-12345");
        let notes = super::shared_cache_notes_for(
            &[planned_root("cache", std::env::temp_dir())],
            &[test_shared_cache(missing)],
        );
        assert!(notes.is_empty(), "{notes:?}");
    }

    /// `ROCM_CLI_DATA_DIR=/` used to plan `- data: /`. The root is refused, the
    /// review names it, why, and the flag that clears it — and that flag does.
    /// The "nothing was removed" half of the message is proven where removal
    /// happens: `uninstall_refuses_and_removes_nothing_when_a_root_is_protected`
    /// below and the `uninstall-20` E2E scenario.
    #[test]
    fn uninstall_plan_refuses_the_filesystem_root() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-root-{}", std::process::id()));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: PathBuf::from("/"),
            cache_dir: root.join("cache"),
        };
        let options = super::UninstallOptions {
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &options,
            None,
        )
        .unwrap();
        assert!(
            plan.actions
                .iter()
                .all(|entry| entry.path != Path::new("/")),
            "{plan:?}"
        );
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].kind, "data");
        assert_eq!(
            plan.refused[0].why,
            rocm_core::ProtectedLocation::FilesystemRoot
        );
        let error = plan.refusal_error().expect("a refusal error");
        assert!(
            // The root prints in the host's own spelling (`\\` on Windows).
            error.contains(&format!(
                "data folder {} is the top of the filesystem",
                plan.refused[0].path.display()
            )),
            "{error}"
        );
        assert!(error.contains("--keep-data"), "{error}");
        // True of `/`: the plan above holds no entry for it, whatever is set.
        assert!(
            error.contains("ROCm CLI never removes this folder itself"),
            "{error}"
        );
        let rendered = super::render_uninstall_plan(
            &plan,
            &super::UninstallOptions {
                dry_run: true,
                ..options
            },
            super::PlanAudience::Captured,
        );
        assert!(
            rendered.contains(&format!(
                "  - data: {} is the top of the filesystem",
                plan.refused[0].path.display()
            )),
            "{rendered}"
        );
        // On a terminal, where a dry run otherwise ends by inviting a real
        // run, a refused one says what clears it instead.
        let on_terminal = super::render_uninstall_plan(
            &plan,
            &super::UninstallOptions {
                dry_run: true,
                ..options
            },
            super::PlanAudience::Terminal,
        );
        assert!(
            on_terminal.contains("This uninstall would be refused."),
            "{on_terminal}"
        );
        assert!(
            !on_terminal.contains("To remove these items"),
            "{on_terminal}"
        );

        let keep = super::UninstallOptions {
            keep_data: true,
            ..options
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &keep,
            None,
        )
        .unwrap();
        assert!(
            plan.refused.is_empty(),
            "--keep-data must clear it: {plan:?}"
        );
    }

    /// The home folder itself — `setup.therock_venv` set to `$HOME` reaches the
    /// data root this way — is refused, and nothing at all is removed: not the
    /// home folder, and not the other roots either.
    #[test]
    // Unix only: it needs a folder outside the sandbox home that is not another
    // user's, and on Windows the temp folder is itself inside `C:\\Users\\<runner>`,
    // where everything outside the sandbox home counts as another user's home.
    #[cfg(unix)]
    fn uninstall_refuses_and_removes_nothing_when_a_root_is_protected() {
        let root = sandbox_base().join(format!("rocm-refuse-home-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = root.join("users").join("home");
        std::fs::create_dir_all(home.join("Documents")).unwrap();
        std::fs::write(home.join("Documents").join("thesis.txt"), b"keep").unwrap();
        // A config folder ROCm CLI created (marked), so only the home folder is
        // refused and the test can show that refusal still removes nothing.
        rocm_core::create_marked_root(&root.join("config")).unwrap();
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: PathBuf::from(format!("{}/", home.display())),
            cache_dir: root.join("cache"),
        };
        let options = super::UninstallOptions {
            yes: true,
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &options,
            Some(&home),
        )
        .unwrap();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let thesis_left = home.join("Documents").join("thesis.txt").is_file();
        let config_left = root.join("config").is_dir();
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].why, rocm_core::ProtectedLocation::Home);
        let error = format!("{:#}", outcome.expect_err("a refused plan must not apply"));
        assert!(error.contains("nothing was removed"), "{error}");
        assert!(error.contains("is your home folder"), "{error}");
        assert!(thesis_left, "the home folder was emptied");
        assert!(config_left, "a refused plan still removed another root");
    }

    /// `~/.rocm` is a link to another disk and the default cache sits inside it,
    /// spelled through the link. Removal unlinks the link and never follows it,
    /// so the cache could not be reached afterwards: it is left alone and the
    /// review says so, rather than listing it as removed.
    #[test]
    #[cfg(unix)]
    fn an_entry_spelled_through_a_linked_root_is_left_alone_and_said_so() {
        let root = std::env::temp_dir().join(format!("rocm-behind-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = root.join("home");
        let real = home.join("bigdisk").join("rocm");
        std::fs::create_dir_all(real.join("cache")).unwrap();
        let link = home.join(".rocm");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let paths = AppPaths {
            config_dir: link.clone(),
            data_dir: home.join("data"),
            cache_dir: link.join("cache"),
        };
        let options = super::UninstallOptions {
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &options,
            Some(&home),
        )
        .unwrap();
        let text = plan.skipped.join("\n");
        let kinds: Vec<_> = plan.actions.iter().map(|entry| entry.kind).collect();
        let canonical_cache = rocm_core::canonicalize_for_compare(&real.join("cache")).unwrap();
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(kinds, ["config"], "{plan:?}");
        assert!(
            text.contains(&format!(
                "cache {} is behind the link {}, which is removed without being followed, so it \
                 is left in place (really at {}); delete it yourself if you no longer need it",
                link.join("cache").display(),
                link.display(),
                canonical_cache.display()
            )),
            "{text}"
        );
    }

    fn entry_planned_as(
        kind: &'static str,
        path: &Path,
        planned: super::PlannedAs,
    ) -> super::UninstallPlanEntry {
        super::UninstallPlanEntry {
            kind,
            path: path.to_path_buf(),
            planned,
        }
    }

    /// The warning about a shared cache is about what the plan still removes: a
    /// cache left in place behind a link is "not removed", and must not also be
    /// announced as deleted with a `--keep-cache` advice that changes nothing.
    #[test]
    #[cfg(unix)]
    fn a_cache_left_behind_a_link_is_not_announced_as_deleted() {
        let root = std::env::temp_dir().join(format!("rocm-notes-left-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let real = root.join("bigdisk");
        std::fs::create_dir_all(real.join("cache").join("hub")).unwrap();
        let link = root.join("config");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let cache = link.join("cache");
        let mut plan = super::UninstallPlan {
            actions: vec![
                entry_planned_as(
                    "config",
                    &link,
                    super::PlannedAs::Link {
                        parent: Some(root.clone()),
                    },
                ),
                entry_planned_as("cache", &cache, super::PlannedAs::Dir(real.join("cache"))),
            ],
            ..super::UninstallPlan::default()
        };
        super::finish_actions(&mut plan, &[test_shared_cache(cache.join("hub"))]);
        let notes = plan.warnings.join("\n");
        let kinds: Vec<_> = plan.actions.iter().map(|entry| entry.kind).collect();
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(kinds, ["config"], "{plan:?}");
        assert!(!notes.contains("WILL BE DELETED"), "{notes}");
        assert!(notes.contains("not removed"), "{notes}");
    }

    /// The cache is spelled through the link, but a data folder set to where the
    /// link points removes the folder holding it. The review must not promise it
    /// stays: it goes with that folder, and says so.
    #[test]
    fn an_entry_behind_a_link_goes_with_a_real_folder_that_holds_it() {
        let link = Path::new("/h").join(".rocm");
        let real = Path::new("/h").join("bigdisk").join("rocm");
        let cache = link.join("cache");
        let mut plan = super::UninstallPlan {
            actions: vec![
                entry_planned_as(
                    "config",
                    &link,
                    super::PlannedAs::Link {
                        parent: Some(PathBuf::from("/h")),
                    },
                ),
                entry_planned_as("cache", &cache, super::PlannedAs::Dir(real.join("cache"))),
                entry_planned_as("data", &real, super::PlannedAs::Dir(real.clone())),
            ],
            ..super::UninstallPlan::default()
        };
        super::leave_entries_behind_planned_links(&mut plan);
        let kinds: Vec<_> = plan.actions.iter().map(|entry| entry.kind).collect();
        let warnings = plan.warnings.join("\n");

        assert_eq!(kinds, ["config", "data"], "{plan:?}");
        assert!(
            warnings.contains(&format!(
                "cache {} is behind the link {}, which is removed without being followed, so it \
                 is not removed by that path; it goes with the data folder {}, which holds it \
                 (really at {})",
                cache.display(),
                link.display(),
                real.display(),
                real.join("cache").display()
            )),
            "{warnings}"
        );
        // A removal is not filed as something left alone.
        assert!(plan.skipped.is_empty(), "{:?}", plan.skipped);
    }

    /// A link nested in another planned link is cut off by that one, so an entry
    /// behind both is said to be behind the outer link, which is the one that
    /// goes first.
    #[test]
    fn an_entry_behind_nested_links_names_the_outermost() {
        let outer = Path::new("/h").join(".rocm");
        let inner = outer.join("conf");
        let cache = inner.join("cache");
        let link = |kind, path: &Path| {
            entry_planned_as(
                kind,
                path,
                super::PlannedAs::Link {
                    parent: Some(PathBuf::from("/real")),
                },
            )
        };
        let mut plan = super::UninstallPlan {
            actions: vec![
                link("config", &inner),
                link("data", &outer),
                entry_planned_as("cache", &cache, super::PlannedAs::Unchecked),
            ],
            ..super::UninstallPlan::default()
        };
        super::leave_entries_behind_planned_links(&mut plan);
        let skipped = plan.skipped.join("\n");

        assert!(
            skipped.contains(&format!(
                "cache {} is behind the link {},",
                cache.display(),
                outer.display()
            )),
            "{skipped}"
        );
        assert!(
            !skipped.contains(&format!("the link {},", inner.display())),
            "{skipped}"
        );
    }

    /// An entry that is itself a link or a file, behind a planned link, is left
    /// in place with where it really is, as a folder is: the location comes from
    /// the same value the run reads.
    #[test]
    fn a_link_or_file_behind_a_link_is_left_in_place_with_where_it_is() {
        let link = Path::new("/h").join(".rocm");
        let parent = Path::new("/h").join("bigdisk").join("rocm");
        let mut plan = super::UninstallPlan {
            actions: vec![
                entry_planned_as(
                    "config",
                    &link,
                    super::PlannedAs::Link {
                        parent: Some(PathBuf::from("/h")),
                    },
                ),
                entry_planned_as(
                    "cache",
                    &link.join("cache-link"),
                    super::PlannedAs::Link {
                        parent: Some(parent.clone()),
                    },
                ),
                entry_planned_as(
                    "binary",
                    &link.join("rocm"),
                    super::PlannedAs::File {
                        parent: Some(parent.clone()),
                    },
                ),
                entry_planned_as("config", &link.join("x"), super::PlannedAs::Unchecked),
            ],
            ..super::UninstallPlan::default()
        };
        super::leave_entries_behind_planned_links(&mut plan);
        let note = plan.skipped.join("\n");

        assert_eq!(plan.actions.len(), 1, "{plan:?}");
        for name in ["cache-link", "rocm"] {
            assert!(
                note.contains(&format!(
                    "left in place (really at {})",
                    parent.join(name).display()
                )),
                "{note}"
            );
        }
        assert!(
            note.ends_with(&format!(
                "config {} is behind the link {}, which is removed without being followed, so it \
                 is left in place; delete it yourself if you no longer need it",
                link.join("x").display(),
                link.display()
            )),
            "an entry with no recorded location still says it is left: {note}"
        );
    }

    /// The other side of the order: a spelling the plan does not match to the
    /// link, here a `..` before it, that sorts before the link is removed while
    /// the link still exists, so it goes through the link to the real folder. The
    /// order comes from `finish_actions`, which this builds the plan through.
    #[test]
    #[cfg(unix)]
    fn an_unmatched_spelling_that_sorts_before_the_link_is_removed_through_it() {
        let root = std::env::temp_dir().join(format!("rocm-sort-before-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let home = root.join("home");
        let real = home.join("bigdisk").join("rocm");
        std::fs::create_dir_all(real.join("cache")).unwrap();
        std::fs::write(real.join("cache").join("blob"), b"x").unwrap();
        std::fs::create_dir_all(home.join(".a")).unwrap();
        let link = home.join(".rocm");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let cache = home.join(".a").join("..").join(".rocm").join("cache");
        let paths = AppPaths {
            config_dir: link.clone(),
            data_dir: home.join("data"),
            cache_dir: cache,
        };
        let options = super::UninstallOptions {
            yes: true,
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &options,
            Some(&home),
        )
        .unwrap();
        let order: Vec<_> = plan.actions.iter().map(|entry| entry.kind).collect();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let cache_left = real.join("cache").exists();
        let link_left = std::fs::symlink_metadata(&link).is_ok();
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(order, ["cache", "config"], "{plan:?}");
        outcome.expect("the plan applies");
        assert!(!cache_left, "the cache was kept although it sorts first");
        assert!(!link_left, "the config link was not removed");
    }

    fn refused_plan(root: &Path) -> super::UninstallPlan {
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: PathBuf::from("/"),
            cache_dir: root.join("cache"),
        };
        let sources = rocm_core::AppPathSources {
            data: rocm_core::AppPathSource::Env("ROCM_CLI_DATA_DIR".to_owned()),
            ..rocm_core::AppPathSources::default()
        };
        let options = super::UninstallOptions {
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        super::build_uninstall_plan_for_home(&paths, &sources, &options, None).unwrap()
    }

    /// The prompt names the action it is asked for, and an uninstall's own text
    /// stays what it was. This pins the wording only; `uninstall-07`, `-13`, `-14`
    /// and `-15` wait for that exact prompt on a terminal, and the scenarios in
    /// `storage.feature` that answer `remove-downloads`' and `remove-old-installs`'
    /// questions wait for those commands' own prompts the same way, which is what
    /// shows `storage.rs` passes each command's own action.
    #[test]
    fn the_confirmation_prompt_names_the_action_it_asks_about() {
        assert_eq!(
            proceed_prompt("uninstall"),
            "Proceed with uninstall? [y/N]: "
        );
        assert_eq!(
            proceed_prompt("removing old ROCm installs"),
            "Proceed with removing old ROCm installs? [y/N]: "
        );
    }

    /// The refusal is decided before anything else in the command, and in
    /// particular before the confirmation prompt: a refused uninstall must not
    /// ask "Proceed?" first.
    #[test]
    fn a_refused_uninstall_stops_before_the_prompt() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-prompt-{}", std::process::id()));
        let plan = refused_plan(&root);
        let options = super::UninstallOptions {
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let mut asked = false;
        let outcome = crate::uninstall::run_uninstall_plan(
            &plan,
            &options,
            || true,
            || {
                asked = true;
                Ok(true)
            },
        );
        let error = format!("{:#}", outcome.expect_err("a refused plan must fail"));
        assert!(!asked, "the confirmation prompt ran before the refusal");
        assert!(
            error.contains("uninstall refused, nothing was removed"),
            "{error}"
        );
    }

    /// A plan nothing refused still needs `--yes` or a person to say yes, through
    /// the shared `require_yes_or_interactive` guard: with neither it is
    /// refused before the prompt, and at a terminal the prompt decides.
    /// Either way a "no" removes nothing.
    #[test]
    fn an_accepted_plan_needs_yes_or_a_terminal_answer() {
        let root = std::env::temp_dir().join(format!("rocm-accept-gate-{}", std::process::id()));
        let config = root.join("config");
        std::fs::create_dir_all(&config).unwrap();
        let plan = super::UninstallPlan {
            actions: vec![planned_root("config", config.clone())],
            ..super::UninstallPlan::default()
        };
        let options = super::UninstallOptions {
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };

        let mut asked = false;
        let no_terminal = crate::uninstall::run_uninstall_plan(
            &plan,
            &options,
            || false,
            || {
                asked = true;
                Ok(true)
            },
        );
        let asked_without_terminal = asked;
        let declined = crate::uninstall::run_uninstall_plan(
            &plan,
            &options,
            || true,
            || {
                asked = true;
                Ok(false)
            },
        );
        let config_left = config.is_dir();
        let _ = std::fs::remove_dir_all(&root);

        let error = format!("{:#}", no_terminal.expect_err("no --yes and no terminal"));
        assert!(
            error.starts_with("uninstall requires --yes outside an interactive terminal"),
            "{error}"
        );
        // The refusal ends with the same uninstall confirmed; `uninstall-16`
        // runs that line as printed and checks what it removes and keeps.
        assert_eq!(
            rocm_core::recovery_hint::try_command(&error),
            Some("rocm uninstall --keep-binaries --yes"),
            "{error}"
        );
        assert!(!asked_without_terminal, "asked with no terminal to answer");
        // A "no" is not an error to explain, but it is not success either: it
        // ends with the declined status and nothing more on stderr. `uninstall-15`
        // proves the same on a real terminal, with the config folder untouched.
        let mut stderr = Vec::new();
        assert_eq!(
            crate::exit_code_reporting_to(declined, &mut stderr),
            std::process::ExitCode::from(5),
            "a declined uninstall must end with the declined status"
        );
        assert!(
            stderr.is_empty(),
            "a decline prints no error: {}",
            String::from_utf8_lossy(&stderr)
        );
        assert!(asked, "a terminal without --yes must be asked");
        assert!(
            config_left,
            "a refused or declined uninstall removed the config"
        );
    }

    /// A dry run of a refused plan fails too, so a script that previews before
    /// it removes does not read the refusal as a go-ahead.
    #[test]
    fn a_refused_dry_run_fails() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-dry-{}", std::process::id()));
        let plan = refused_plan(&root);
        let options = super::UninstallOptions {
            dry_run: true,
            keep_binaries: true,
            ..super::UninstallOptions::default()
        };
        let outcome =
            crate::uninstall::run_uninstall_plan(&plan, &options, || true, || panic!("no prompt"));
        let error = format!("{:#}", outcome.expect_err("a refused dry run must fail"));
        assert!(error.contains("would be refused"), "{error}");
    }

    /// The refusal names where the folder came from, and points at that
    /// setting as well as at the `--keep-` flag. This pins the wording only:
    /// `pointing_the_named_variable_elsewhere_clears_the_refusal` shows the
    /// named variable clears it, and `uninstall-20` the named flag.
    #[test]
    fn a_refusal_names_the_setting_the_folder_came_from() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-source-{}", std::process::id()));
        let plan = refused_plan(&root);
        let error = plan.refusal_error().expect("refused");
        assert!(
            error.contains(&format!(
                "the data folder {} is the top of the filesystem (set by ROCM_CLI_DATA_DIR)",
                plan.refused[0].path.display()
            )),
            "{error}"
        );
        assert!(
            error.contains(
                "Point ROCM_CLI_DATA_DIR at a folder of ROCm CLI's own, or re-run with \
                 --keep-data to leave it in place."
            ),
            "{error}"
        );
    }

    /// The assistant's and dashboard's in-process `uninstall --dry-run` honours
    /// the `--keep-<kind>` flag the refusal advises, so following the advice
    /// there clears the refusal instead of repeating it.
    #[test]
    fn in_process_uninstall_dry_run_honours_the_advised_keep_flag() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-chat-{}", std::process::id()));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: PathBuf::from("/"),
            cache_dir: root.join("cache"),
        };
        let sources = rocm_core::AppPathSources::default();
        let args = |extra: &[&str]| -> Vec<String> {
            ["--dry-run", "--keep-binaries"]
                .iter()
                .chain(extra)
                .map(|arg| (*arg).to_owned())
                .collect()
        };

        let refused =
            super::render_uninstall_dry_run_with(&paths, &sources, &args(&[]), None).unwrap();
        assert!(refused.contains("would be refused"), "{refused}");
        assert!(refused.contains("--keep-data"), "{refused}");

        let kept =
            super::render_uninstall_dry_run_with(&paths, &sources, &args(&["--keep-data"]), None)
                .unwrap();
        assert!(!kept.contains("Refused"), "{kept}");
        assert!(!kept.contains("would be refused"), "{kept}");
        assert!(
            kept.contains("data removal disabled by command line flag"),
            "{kept}"
        );

        // And the in-process dispatcher hands it the flags.
        let dispatched = crate::chat::run_rocm_read_only_in_process(
            &paths,
            &[
                "uninstall".to_owned(),
                "--dry-run".to_owned(),
                "--keep-binaries".to_owned(),
                "--keep-data".to_owned(),
            ],
        )
        .unwrap();
        assert!(!dispatched.contains("Refused"), "{dispatched}");
    }

    /// Every `--keep-<kind>` the refusal can advise reaches the assistant's
    /// preview: with the refused root set to `/`, the flag for that kind, and
    /// only that one, clears the refusal.
    #[test]
    fn in_process_uninstall_dry_run_honours_every_keep_flag() {
        let root = std::env::temp_dir().join(format!("rocm-keep-each-{}", std::process::id()));
        let sources = rocm_core::AppPathSources::default();
        for kind in ["config", "data", "cache"] {
            let at = |own: &str| {
                if own == kind {
                    PathBuf::from("/")
                } else {
                    root.join(own)
                }
            };
            let paths = AppPaths {
                config_dir: at("config"),
                data_dir: at("data"),
                cache_dir: at("cache"),
            };
            for flag in ["--keep-config", "--keep-data", "--keep-cache"] {
                let args = ["--dry-run", "--keep-binaries", flag].map(str::to_owned);
                let text =
                    super::render_uninstall_dry_run_with(&paths, &sources, &args, None).unwrap();
                let clears = flag == format!("--keep-{kind}");
                assert_eq!(
                    !text.contains("would be refused"),
                    clears,
                    "{kind} root at /, {flag}:\n{text}"
                );
            }
        }
    }

    /// The approval-gated assistant/dashboard uninstall keeps the advised flag
    /// on its way to the real command.
    #[test]
    fn approved_uninstall_keeps_the_keep_flags() {
        let action = crate::chat::chat_rocm_command_action_from_args(vec![
            "uninstall".to_owned(),
            "--keep-data".to_owned(),
        ])
        .unwrap();
        let crate::chat::ChatRocmCommandAction::Approval { args, .. } = action else {
            panic!("a real uninstall must be approval-gated");
        };
        assert!(args.iter().any(|arg| arg == "--keep-data"), "{args:?}");
    }

    /// A relative path from this process's working directory to `target`, built
    /// from `..` segments, so a test can spell a folder relatively without
    /// changing the (process-global) working directory.
    #[cfg(unix)]
    fn relative_from_cwd(target: &Path) -> PathBuf {
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        let target = target.canonicalize().unwrap();
        let mut rel = PathBuf::new();
        for _ in cwd.components().skip(1) {
            rel.push("..");
        }
        rel.join(target.strip_prefix("/").unwrap())
    }

    /// The text check alone let these through: `.` run from home and `..` run
    /// from `~/proj` are relative, and home reached through a symlinked parent
    /// (the `/home -> var/home` layout) is spelled differently from `$HOME`.
    /// A real directory is also judged by where it really is.
    #[test]
    #[cfg(unix)]
    fn home_is_refused_however_it_is_reached() {
        let root = std::env::temp_dir().join(format!("rocm-refuse-reached-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let home = root.join("var").join("home").join("alice");
        std::fs::create_dir_all(home.join("proj")).unwrap();
        std::fs::write(home.join("keep.txt"), b"keep").unwrap();
        let _ = std::os::unix::fs::symlink(root.join("var").join("home"), root.join("home"));

        let spellings = [
            relative_from_cwd(&home),
            relative_from_cwd(&home.join("proj")).join(".."),
            root.join("home").join("alice"),
        ];
        let options = super::UninstallOptions {
            yes: true,
            keep_binaries: true,
            keep_config: true,
            keep_cache: true,
            ..super::UninstallOptions::default()
        };
        let mut failures = Vec::new();
        for data_dir in &spellings {
            let paths = AppPaths {
                config_dir: root.join("config"),
                data_dir: data_dir.clone(),
                cache_dir: root.join("cache"),
            };
            let plan = super::build_uninstall_plan_for_home(
                &paths,
                &rocm_core::AppPathSources::default(),
                &options,
                Some(&home),
            )
            .unwrap();
            let refused_as_home = plan.refused.iter().any(|refused| {
                refused.why == rocm_core::ProtectedLocation::Home && refused.resolved.is_some()
            });
            if !refused_as_home {
                failures.push(format!("{}: {plan:?}", data_dir.display()));
            }
            let _ = crate::uninstall::apply_uninstall_plan(&plan);
        }
        let kept = home.join("keep.txt").is_file();
        let _ = std::fs::remove_dir_all(&root);
        assert!(kept, "home was emptied");
        assert!(failures.is_empty(), "not refused as home: {failures:#?}");
    }

    fn keep_binaries() -> super::UninstallOptions {
        super::UninstallOptions {
            yes: true,
            keep_binaries: true,
            ..super::UninstallOptions::default()
        }
    }

    fn data_only(data_dir: PathBuf, root: &Path) -> AppPaths {
        AppPaths {
            config_dir: root.join("no-config"),
            data_dir,
            cache_dir: root.join("no-cache"),
        }
    }

    /// A refusal says ROCm CLI never removes the folder only where no marker,
    /// setting or later run can make it removable: `NotMarked` clears once the
    /// marker exists (`creating_the_advised_marker_clears_the_refusal`), and
    /// `Unresolvable` once the folder resolves. `never` is an exhaustive
    /// match, so a new kind fails to compile here until it is decided.
    #[test]
    fn only_a_refusal_nothing_can_clear_says_never_removes() {
        use rocm_core::ProtectedLocation as Why;
        const fn never(why: Why) -> bool {
            match why {
                Why::FilesystemRoot
                | Why::Home
                | Why::ContainsHome
                | Why::System
                | Why::OtherUsersHome
                | Why::SharedTopLevel => true,
                Why::NotMarked | Why::Unresolvable => false,
            }
        }
        for why in [
            Why::FilesystemRoot,
            Why::Home,
            Why::ContainsHome,
            Why::System,
            Why::OtherUsersHome,
            Why::SharedTopLevel,
            Why::NotMarked,
            Why::Unresolvable,
        ] {
            let never = never(why);
            let refused = super::RefusedRoot {
                kind: "data",
                path: PathBuf::from("/x"),
                resolved: None,
                real: None,
                why,
                source: rocm_core::AppPathSource::Default,
            };
            let plan = super::UninstallPlan {
                refused: vec![refused],
                ..super::UninstallPlan::default()
            };
            let error = plan.refusal_error().expect("refused");
            assert_eq!(error.contains("never removes"), never, "{why:?}: {error}");
        }
    }

    /// Where these tests build their fake homes: the temp folder, unless it
    /// is inside a folder of homes. There a fake home's siblings are judged
    /// as other users' homes (`homes_parents_on` in rocm-core's
    /// `runtime/deletion_guards.rs` lists `/home` and `/Users`), which these
    /// tests do not mean, so such a temp folder is swapped for `/tmp`.
    fn sandbox_base() -> PathBuf {
        let temp = std::env::temp_dir();
        if cfg!(unix) && (temp.starts_with("/home") || temp.starts_with("/Users")) {
            PathBuf::from("/tmp")
        } else {
            temp
        }
    }

    fn sandbox(label: &str) -> PathBuf {
        let root = sandbox_base().join(format!("rocm-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root.canonicalize().unwrap()
    }

    /// README's "It never removes" list names exactly the system roots
    /// `rocm uninstall` refuses, on both platforms: every root in the list is
    /// named there, and every system folder named there is refused as one.
    /// Not `cfg(unix)`: both platforms are parameters, so this runs on every
    /// lane. README is read at run time rather than embedded, so it is not
    /// compiled into the test binary as data; `rocm` is already a README
    /// reader in xtask's `cross_crate_reads`, so a README change runs it.
    #[test]
    fn readme_names_every_uninstall_system_root() {
        let readme =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md"))
                .expect("README.md at the repo root");
        let section = readme
            .split_once("It never removes:")
            .and_then(|(_, rest)| rest.split_once("Anywhere else outside your home folder"))
            .map(|(section, _)| section)
            .expect("README's `rocm uninstall` section lists what it never removes");
        let bullet = section
            .split("\n- ")
            .find(|bullet| bullet.starts_with("`/usr`"))
            .expect("the system-folder bullet");
        let named: Vec<&str> = bullet.split('`').skip(1).step_by(2).collect();
        for (platform, drive) in [
            (rocm_core::RuntimePlatform::Linux, "C:"),
            (rocm_core::RuntimePlatform::Windows, "C:"),
        ] {
            for root in rocm_core::uninstall_system_roots_on(platform, drive) {
                let shown = if platform.is_windows() {
                    root.file_name().unwrap().to_string_lossy().into_owned()
                } else {
                    root.display().to_string()
                };
                assert!(named.contains(&shown.as_str()), "README omits `{shown}`");
            }
        }
        for name in named.iter().filter(|name| !name.contains('<')) {
            let (path, platform) = if name.starts_with('/') {
                ((*name).to_owned(), rocm_core::RuntimePlatform::Linux)
            } else {
                (format!("C:/{name}"), rocm_core::RuntimePlatform::Windows)
            };
            assert_eq!(
                rocm_core::uninstall_root_verdict_on(Path::new(&path), None, &[], platform, "C:"),
                rocm_core::UninstallRootVerdict::Refused(rocm_core::ProtectedLocation::System),
                "README names `{name}` as a system folder"
            );
        }
    }

    /// A planned root's path is its compared spelling, with Windows' `\\?\`
    /// prefix stripped (`canonicalize_for_compare`). A root longer than
    /// `MAX_PATH` is still removed from that spelling: `std::fs` adds the
    /// prefix back itself for a long absolute path.
    #[test]
    #[cfg(windows)]
    fn a_root_longer_than_max_path_is_removed_from_its_compared_spelling() {
        let root = sandbox("long-root");
        let mut deep = root.clone();
        while deep.as_os_str().len() < 300 {
            deep.push("a-folder-name-long-enough-to-pass-max-path");
        }
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join("file.txt"), b"x").unwrap();
        let compared = rocm_core::canonicalize_for_compare(&deep).unwrap();
        let spelling = compared.display().to_string();
        let removed = super::remove_path(&compared);
        let gone = !deep.exists();
        let _ = std::fs::remove_dir_all(&root);
        assert!(!spelling.starts_with(r"\\?\"), "{spelling}");
        assert!(spelling.len() > 260, "{spelling}");
        removed.unwrap();
        assert!(gone, "the long root is still there");
    }

    /// Plants `link` as a directory symlink to `target`, falling back to a
    /// junction when the host grants no `SeCreateSymbolicLinkPrivilege` (common
    /// on self-hosted CI runners) — `rocm_core::directory_link`'s fixture
    /// helper, which `tests/e2e-cucumber/tests/e2e.rs`'s `link_directory` uses
    /// for the same fallback, so the two never drift apart under separate
    /// copies.
    #[cfg(windows)]
    fn plant_directory_symlink(target: &Path, link: &Path) {
        rocm_core::directory_link::plant_directory_symlink_or_junction(target, link)
            .unwrap_or_else(|error| {
                panic!(
                    "failed to plant a directory link at {}: {error}",
                    link.display()
                )
            });
    }

    /// Plants `link` as a directory junction to `target` unconditionally, so
    /// junction removal is covered even on a host where
    /// [`plant_directory_symlink`] already fell back to one itself.
    #[cfg(windows)]
    fn plant_junction(target: &Path, link: &Path) {
        rocm_core::directory_link::plant_directory_junction(target, link).unwrap_or_else(|error| {
            panic!("failed to plant a junction at {}: {error}", link.display())
        });
    }

    /// A function that plants a directory link of one kind or another
    /// (`plant_directory_symlink`, `plant_junction`) at `link`, pointing at
    /// `target`. Named so the table below in
    /// `a_directory_symlink_or_junction_root_is_unlinked_not_followed` reads as
    /// a plain array type instead of tripping clippy's `type_complexity` lint.
    #[cfg(windows)]
    type DirectoryLinkPlanter = fn(&Path, &Path);

    /// `remove_path` unlinks a directory symlink or junction root itself,
    /// never following it into its target — the Windows side of the bug this
    /// module's `remove_path` fixed: `fs::remove_file` alone (`DeleteFileW`)
    /// rejects a directory symlink or junction, which needs `fs::remove_dir`
    /// (`RemoveDirectoryW`) instead. Covers both kinds of link, each with and
    /// without a trailing `\` in the path handed to `remove_path` (`entry_path`
    /// already strips that before the metadata check, so this does not repeat
    /// the Linux trailing-slash scenarios' own coverage of that part).
    #[test]
    #[cfg(windows)]
    fn a_directory_symlink_or_junction_root_is_unlinked_not_followed() {
        let root = sandbox("windows-link-removal");
        let kinds: [(&str, DirectoryLinkPlanter); 2] = [
            ("symlink", plant_directory_symlink),
            ("junction", plant_junction),
        ];
        for (kind, plant) in kinds {
            for trailing_slash in [false, true] {
                let target = root.join(format!("{kind}-{trailing_slash}-target"));
                let link = root.join(format!("{kind}-{trailing_slash}-link"));
                std::fs::create_dir_all(&target).unwrap();
                std::fs::write(target.join("keep.txt"), b"user data").unwrap();
                plant(&target, &link);
                let spelling = if trailing_slash {
                    PathBuf::from(format!(r"{}\", link.display()))
                } else {
                    link.clone()
                };
                super::remove_path(&spelling).unwrap_or_else(|error| {
                    panic!(
                        "failed to remove the {kind} link (trailing_slash={trailing_slash}): {error}"
                    )
                });
                assert!(
                    std::fs::symlink_metadata(&link).is_err(),
                    "the {kind} link is still there"
                );
                assert!(
                    target.join("keep.txt").exists(),
                    "the {kind}'s target was followed and deleted"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The review's dry run planned all of these for deletion. Each is refused
    /// now, judged on the real host folders (plan only: nothing is removed).
    #[test]
    #[cfg(target_os = "linux")]
    fn system_folders_the_review_found_are_refused() {
        let root = std::env::temp_dir();
        for (folder, why) in [
            ("/usr/local", rocm_core::ProtectedLocation::System),
            ("/etc/ssl", rocm_core::ProtectedLocation::System),
            ("/usr/bin", rocm_core::ProtectedLocation::System),
            ("/usr/lib", rocm_core::ProtectedLocation::System),
            ("/var/lib", rocm_core::ProtectedLocation::SharedTopLevel),
        ] {
            if !Path::new(folder).is_dir() {
                continue;
            }
            let plan = super::build_uninstall_plan_for_home(
                &data_only(PathBuf::from(folder), &root),
                &rocm_core::AppPathSources::default(),
                &keep_binaries(),
                Some(Path::new("/home/alice")),
            )
            .unwrap();
            assert!(plan.actions.is_empty(), "{folder}: {plan:?}");
            assert_eq!(plan.refused.len(), 1, "{folder}: {plan:?}");
            assert_eq!(plan.refused[0].why, why, "{folder}");
        }
    }

    /// A real directory outside home without the marker is refused, and the
    /// advice to create the marker is true: once it exists, the same plan goes
    /// ahead and removes the folder.
    #[test]
    // Unix only: it needs a folder outside the sandbox home that is not another
    // user's, and on Windows the temp folder is itself inside `C:\\Users\\<runner>`,
    // where everything outside the sandbox home counts as another user's home.
    #[cfg(unix)]
    fn creating_the_advised_marker_clears_the_refusal() {
        let root = sandbox("marker-advice");
        let home = root.join("users").join("home");
        std::fs::create_dir_all(&home).unwrap();
        let data = root.join("srv").join("rocm");
        std::fs::create_dir_all(&data).unwrap();
        let paths = data_only(data.clone(), &root);
        let sources = rocm_core::AppPathSources::default();

        let plan =
            super::build_uninstall_plan_for_home(&paths, &sources, &keep_binaries(), Some(&home))
                .unwrap();
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].why, rocm_core::ProtectedLocation::NotMarked);
        let error = plan.refusal_error().unwrap();
        let marker = data.join(rocm_core::ROCM_CLI_ROOT_MARKER);
        let advised = format!(
            "f this folder belongs to ROCm CLI, create {}",
            marker.display()
        );
        assert!(error.contains(&advised), "{error}");
        // The error must not also claim the folder is never removed: the rest
        // of this test removes it by following the advice.
        assert!(!error.contains("never removes"), "{error}");

        // Follow the advice.
        std::fs::write(&marker, b"").unwrap();
        let plan =
            super::build_uninstall_plan_for_home(&paths, &sources, &keep_binaries(), Some(&home))
                .unwrap();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let left = data.exists();
        let _ = std::fs::remove_dir_all(&root);
        assert!(plan.refused.is_empty(), "{plan:?}");
        assert!(outcome.is_ok(), "{outcome:?}");
        assert!(!left, "the marked folder was not removed");
    }

    /// "Point ROCM_CLI_DATA_DIR at a folder of ROCm CLI's own" is advice that
    /// works: the same uninstall with the variable repointed is not refused.
    #[test]
    fn pointing_the_named_variable_elsewhere_clears_the_refusal() {
        let root = sandbox("point-advice");
        let home = root.join("home");
        std::fs::create_dir_all(home.join(".rocm").join("data")).unwrap();
        let sources = rocm_core::AppPathSources {
            data: rocm_core::AppPathSource::Env("ROCM_CLI_DATA_DIR".to_owned()),
            ..rocm_core::AppPathSources::default()
        };
        let refused = super::build_uninstall_plan_for_home(
            &data_only(home.clone(), &root),
            &sources,
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let error = refused.refusal_error().unwrap();
        assert!(
            error.contains("Point ROCM_CLI_DATA_DIR at a folder of ROCm CLI's own"),
            "{error}"
        );

        let repointed = super::build_uninstall_plan_for_home(
            &data_only(home.join(".rocm").join("data"), &root),
            &sources,
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(repointed.refused.is_empty(), "{repointed:?}");
        assert_eq!(repointed.actions.len(), 1, "{repointed:?}");
    }

    /// When the folder came from `setup.therock_venv`, the advice leads with
    /// `--keep-data` and warns that moving the setting would orphan the SDK —
    /// and `--keep-data` clears the refusal.
    #[test]
    // Unix only: it needs a folder outside the sandbox home that is not another
    // user's, and on Windows the temp folder is itself inside `C:\\Users\\<runner>`,
    // where everything outside the sandbox home counts as another user's home.
    #[cfg(unix)]
    fn a_therock_venv_refusal_advises_keep_data_first() {
        let root = sandbox("venv-advice");
        let home = root.join("users").join("home");
        std::fs::create_dir_all(&home).unwrap();
        let sources = rocm_core::AppPathSources {
            data: rocm_core::AppPathSource::TheRockVenv(root.join("config.json")),
            ..rocm_core::AppPathSources::default()
        };
        let paths = data_only(home.clone(), &root);
        let plan =
            super::build_uninstall_plan_for_home(&paths, &sources, &keep_binaries(), Some(&home))
                .unwrap();
        let advice = plan.refusal_advice().unwrap();
        let keep = super::UninstallOptions {
            keep_data: true,
            ..keep_binaries()
        };
        let kept =
            super::build_uninstall_plan_for_home(&paths, &sources, &keep, Some(&home)).unwrap();
        // With a second way out (an unmarked prefix outside home), --keep-data
        // still comes first.
        let prefix = root.join("sdk");
        std::fs::create_dir_all(&prefix).unwrap();
        let unmarked = super::build_uninstall_plan_for_home(
            &data_only(prefix, &root),
            &sources,
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let unmarked_advice = unmarked.refusal_advice().unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            advice.starts_with("Re-run with --keep-data to leave it in place."),
            "{advice}"
        );
        assert!(
            unmarked_advice.starts_with("Re-run with --keep-data to leave it in place, or if"),
            "{unmarked_advice}"
        );
        assert!(advice.contains("would orphan the ROCm SDK"), "{advice}");
        assert!(!advice.contains("point setup.therock_venv"), "{advice}");
        assert!(kept.refused.is_empty(), "{kept:?}");
    }

    /// A real directory whose location cannot be resolved is refused rather
    /// than judged by its spelling alone.
    #[test]
    fn an_unresolvable_root_is_refused() {
        let root = sandbox("unresolvable");
        let home = root.join("home");
        std::fs::create_dir_all(home.join("data")).unwrap();
        let fail: &dyn Fn(&Path) -> std::io::Result<PathBuf> =
            &|_| Err(std::io::Error::other("cannot resolve"));
        let plan = super::build_uninstall_plan_with(
            &data_only(home.join("data"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
            fail,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(
            plan.refused[0].why,
            rocm_core::ProtectedLocation::Unresolvable
        );
    }

    /// HOME is spelled through a symlinked parent (`/home -> var/home`) and the
    /// data folder is the real path: only comparing against the RESOLVED home
    /// shows they are the same folder, and it is refused as home, not merely
    /// as an unmarked folder.
    #[test]
    #[cfg(unix)]
    fn the_real_home_is_refused_when_home_is_spelled_through_a_link() {
        let root = sandbox("resolved-home");
        let real_home = root.join("var").join("home").join("alice");
        std::fs::create_dir_all(&real_home).unwrap();
        std::os::unix::fs::symlink(root.join("var").join("home"), root.join("home")).unwrap();
        let home_as_set = root.join("home").join("alice");
        let plan = super::build_uninstall_plan_for_home(
            &data_only(real_home, &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home_as_set),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].why, rocm_core::ProtectedLocation::Home);
    }

    /// A system location that is itself a link (Silverblue: `/media -> run/media`)
    /// protects where it really is: a folder under its target is refused as a
    /// system location although the target is not on the list as written. The
    /// resolver is injected so the layout can be built in a sandbox.
    #[test]
    #[cfg(unix)]
    fn a_system_root_reached_through_its_link_target_is_refused() {
        let root = sandbox("linked-system-root");
        let home = root.join("users").join("home");
        let real_mnt = root.join("var").join("mnt");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(real_mnt.join("data")).unwrap();
        let mnt_target = real_mnt.clone();
        let resolve: &dyn Fn(&Path) -> std::io::Result<PathBuf> = &move |path: &Path| {
            if path == Path::new("/media") {
                Ok(mnt_target.clone())
            } else {
                rocm_core::canonicalize_for_compare(path)
            }
        };
        let plan = super::build_uninstall_plan_with(
            &data_only(real_mnt.join("data"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
            resolve,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].why, rocm_core::ProtectedLocation::System);
    }

    /// A file root spelled inside home but reached through a linked folder is
    /// judged by where its folder really is: `~/x/conf` with `~/x` linked to a
    /// system location is that location's `conf`, and the plan refuses it
    /// rather than unlinking a file there. The system location is a sandbox
    /// folder the injected resolver reports as `/etc`'s real place.
    #[test]
    #[cfg(unix)]
    fn a_file_root_reached_through_a_linked_folder_is_judged_where_it_really_is() {
        let root = sandbox("file-through-link");
        let home = root.join("users").join("home");
        let real_etc = root.join("real-etc");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&real_etc).unwrap();
        std::fs::write(real_etc.join("conf"), b"system").unwrap();
        std::os::unix::fs::symlink(&real_etc, home.join("x")).unwrap();
        let etc_target = real_etc.clone();
        let resolve: &dyn Fn(&Path) -> std::io::Result<PathBuf> = &move |path: &Path| {
            if path == Path::new("/etc") {
                Ok(etc_target.clone())
            } else {
                rocm_core::canonicalize_for_compare(path)
            }
        };
        let plan = super::build_uninstall_plan_with(
            &data_only(home.join("x").join("conf"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
            resolve,
        )
        .unwrap();
        let kept = real_etc.join("conf").is_file();
        let _ = std::fs::remove_dir_all(&root);
        assert!(plan.actions.is_empty(), "{plan:?}");
        assert_eq!(plan.refused.len(), 1, "{plan:?}");
        assert_eq!(plan.refused[0].why, rocm_core::ProtectedLocation::System);
        assert_eq!(
            plan.refused[0].resolved.as_deref(),
            Some(real_etc.join("conf").as_path())
        );
        assert!(kept);
    }

    /// The same layout with the link pointing at another folder in home plans
    /// the file as before, and a root that is itself a link stays the link:
    /// only its folder is resolved, so the plan unlinks the link and does not
    /// reach the folder it points at.
    #[test]
    #[cfg(unix)]
    fn a_file_or_link_root_whose_folder_really_is_in_home_is_planned() {
        let root = sandbox("file-link-in-home");
        let home = root.join("users").join("home");
        let elsewhere = home.join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("conf"), b"mine").unwrap();
        std::os::unix::fs::symlink(&elsewhere, home.join("x")).unwrap();
        let file = super::build_uninstall_plan_for_home(
            &data_only(home.join("x").join("conf"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let link = super::build_uninstall_plan_for_home(
            &data_only(home.join("x"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(file.refused.is_empty(), "{file:?}");
        assert_eq!(file.actions.len(), 1, "{file:?}");
        assert!(link.refused.is_empty(), "{link:?}");
        assert_eq!(link.actions.len(), 1, "{link:?}");
        assert_eq!(link.actions[0].path, home.join("x"), "{link:?}");
        assert!(
            matches!(link.actions[0].planned, super::PlannedAs::Link { .. }),
            "{link:?}"
        );
    }

    /// A root that is itself a link stays the link: only its folder is
    /// resolved, so a link in home pointing at a system location is planned
    /// as the link, to be unlinked, not refused as the place it points at.
    /// The system location is a sandbox folder the injected resolver reports
    /// as `/etc`'s real place.
    #[test]
    #[cfg(unix)]
    fn a_link_root_pointing_at_a_system_location_is_planned_as_the_link() {
        let root = sandbox("link-to-system");
        let home = root.join("users").join("home");
        let real_etc = root.join("real-etc");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&real_etc).unwrap();
        std::os::unix::fs::symlink(&real_etc, home.join("venv")).unwrap();
        let resolve: &dyn Fn(&Path) -> std::io::Result<PathBuf> = &move |path: &Path| {
            if path == Path::new("/etc") {
                Ok(real_etc.clone())
            } else {
                rocm_core::canonicalize_for_compare(path)
            }
        };
        let plan = super::build_uninstall_plan_with(
            &data_only(home.join("venv"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
            resolve,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(plan.refused.is_empty(), "{plan:?}");
        assert_eq!(plan.actions.len(), 1, "{plan:?}");
        assert_eq!(plan.actions[0].path, home.join("venv"), "{plan:?}");
        assert!(
            matches!(plan.actions[0].planned, super::PlannedAs::Link { .. }),
            "{plan:?}"
        );
    }

    /// A link root outside home needs no marker to be removed: `judge_uninstall_root`'s
    /// `!metadata.is_dir()` branch acts on `Refused` alone and waves `NeedsMarker` through
    /// unchecked, unlike its directory branch's `NeedsMarker if !is_root_marker(..)` arm,
    /// which refuses as `NotMarked` without one. No file here is ever created as
    /// `rocm_core::ROCM_CLI_ROOT_MARKER`, so a refusal would mean the asymmetry broke.
    /// This is now the only coverage of that asymmetry: `tests/e2e-cucumber`'s
    /// `uninstall-01`/`-02`/`-31` planted their cache link outside the scenario home
    /// the same way until ROCMAI-709 moved it inside home (to clear Windows's
    /// `OtherUsersHome` refusal there), which took the e2e scenarios off this branch.
    #[test]
    // Unix only: it needs a folder outside the sandbox home that is not another
    // user's, and on Windows the temp folder is itself inside `C:\\Users\\<runner>`,
    // where everything outside the sandbox home counts as another user's home.
    #[cfg(unix)]
    fn a_link_root_outside_home_is_planned_without_a_marker() {
        let root = sandbox("link-outside-home-no-marker");
        let home = root.join("users").join("home");
        let target = root.join("elsewhere-target");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        let link = root.join("rocm-cache");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let plan = super::build_uninstall_plan_for_home(
            &data_only(link.clone(), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert!(plan.refused.is_empty(), "{plan:?}");
        assert_eq!(plan.actions.len(), 1, "{plan:?}");
        assert_eq!(plan.actions[0].path, link, "{plan:?}");
        assert!(
            matches!(plan.actions[0].planned, super::PlannedAs::Link { .. }),
            "{plan:?}"
        );
    }

    /// A system location that exists but cannot be resolved refuses the root
    /// as unresolvable instead of dropping out of the comparison; one that
    /// does not exist protects nothing and is skipped.
    #[test]
    fn a_system_location_that_cannot_be_resolved_refuses_the_root() {
        let root = sandbox("system-root-unresolvable");
        let home = root.join("home");
        std::fs::create_dir_all(home.join("data")).unwrap();
        let system = rocm_core::uninstall_system_roots()[0].clone();
        let plan_with = |kind: std::io::ErrorKind| {
            let system = system.clone();
            let resolve = move |path: &Path| {
                if path == system {
                    Err(std::io::Error::from(kind))
                } else {
                    rocm_core::canonicalize_for_compare(path)
                }
            };
            super::build_uninstall_plan_with(
                &data_only(home.join("data"), &root),
                &rocm_core::AppPathSources::default(),
                &keep_binaries(),
                Some(&home),
                &resolve,
            )
            .unwrap()
        };
        let denied = plan_with(std::io::ErrorKind::PermissionDenied);
        let missing = plan_with(std::io::ErrorKind::NotFound);
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(denied.refused.len(), 1, "{denied:?}");
        assert_eq!(
            denied.refused[0].why,
            rocm_core::ProtectedLocation::Unresolvable
        );
        assert!(denied.actions.is_empty(), "{denied:?}");
        assert!(missing.refused.is_empty(), "{missing:?}");
        assert_eq!(missing.actions.len(), 1, "{missing:?}");
    }

    /// A home folder that exists but cannot be resolved refuses the root as
    /// unresolvable, as a system location does: otherwise a root that really
    /// is home could miss the comparison. A home folder that does not exist
    /// is compared by its spelling, so a root elsewhere is still planned.
    #[test]
    fn a_home_folder_that_cannot_be_resolved_refuses_the_root() {
        let root = sandbox("home-unresolvable");
        let home = root.join("home");
        std::fs::create_dir_all(home.join("data")).unwrap();
        let plan_with = |kind: std::io::ErrorKind| {
            let unresolvable = home.clone();
            let resolve = move |path: &Path| {
                if path == unresolvable {
                    Err(std::io::Error::from(kind))
                } else {
                    rocm_core::canonicalize_for_compare(path)
                }
            };
            super::build_uninstall_plan_with(
                &data_only(home.join("data"), &root),
                &rocm_core::AppPathSources::default(),
                &keep_binaries(),
                Some(&home),
                &resolve,
            )
            .unwrap()
        };
        let denied = plan_with(std::io::ErrorKind::PermissionDenied);
        let missing = plan_with(std::io::ErrorKind::NotFound);
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(denied.refused.len(), 1, "{denied:?}");
        assert_eq!(
            denied.refused[0].why,
            rocm_core::ProtectedLocation::Unresolvable
        );
        assert!(denied.actions.is_empty(), "{denied:?}");
        assert!(missing.refused.is_empty(), "{missing:?}");
        assert_eq!(missing.actions.len(), 1, "{missing:?}");
    }

    /// A root spelled beside home that really is inside it — Windows spells the
    /// temp folder with the home folder's short 8.3 name (`RUNNER~1`) — is
    /// judged by where it really is and planned; a real folder in another
    /// user's home is still refused. Here a link stands in for the short name.
    #[test]
    #[cfg(unix)]
    fn a_root_spelled_beside_home_but_inside_it_is_planned() {
        let root = sandbox("short-name-home");
        let users = root.join("users");
        let home = users.join("home");
        let data = home.join(".rocm").join("data");
        std::fs::create_dir_all(&data).unwrap();
        let short = users.join("HOME~1");
        std::os::unix::fs::symlink(&home, &short).unwrap();
        let other = users.join("bob").join("data");
        std::fs::create_dir_all(&other).unwrap();

        let own = super::build_uninstall_plan_for_home(
            &data_only(short.join(".rocm").join("data"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let bobs = super::build_uninstall_plan_for_home(
            &data_only(other, &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

        assert!(own.refused.is_empty(), "{own:?}");
        assert_eq!(own.actions.len(), 1, "{own:?}");
        assert_eq!(bobs.refused.len(), 1, "{bobs:?}");
        assert_eq!(
            bobs.refused[0].why,
            rocm_core::ProtectedLocation::OtherUsersHome
        );
    }

    /// The cases that bound the short-name allowance in
    /// [`super::judge_uninstall_root`], each judged directly with the real
    /// resolver unless it says otherwise. `users/` is home's parent, so by
    /// spelling alone everything under it but home is another user's.
    #[test]
    #[cfg(unix)]
    fn the_short_name_allowance_applies_only_to_a_real_folder_in_home() {
        use rocm_core::ProtectedLocation::{Home, OtherUsersHome, System};
        let root = sandbox("short-name-bounds");
        let users = root.join("users");
        let home = users.join("home");
        let data = home.join(".rocm").join("data");
        std::fs::create_dir_all(&data).unwrap();
        let elsewhere = root.join("elsewhere").join("data");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let resolve: Canonicalize<'_> = &rocm_core::canonicalize_for_compare;
        let judge = |path: &Path, home: &Path, resolve: Canonicalize<'_>| {
            let metadata = std::fs::symlink_metadata(path).unwrap();
            super::judge_uninstall_root(path, &metadata, Some(home), resolve)
        };
        let why = |judgment: &super::RootJudgment| match judgment {
            super::RootJudgment::Refuse { why, .. } => Some(*why),
            super::RootJudgment::Remove { .. } => None,
        };

        // A link spelled beside home, pointing into it, is still another
        // user's: only a real folder is judged by where it is.
        let link = users.join("LINK~1");
        std::os::unix::fs::symlink(&data, &link).unwrap();
        let as_link = judge(&link, &home, resolve);

        // A real folder spelled beside home that is home itself is refused
        // as the home folder, by where it really is.
        let alias = users.join("ALIAS~1");
        std::os::unix::fs::symlink(&users, &alias).unwrap();
        let home_itself = judge(&alias.join("home"), &home, resolve);

        // Home given through a link of its own still counts as home.
        let home_link = root.join("home-link");
        std::os::unix::fs::symlink(&home, &home_link).unwrap();
        let through_linked_home = judge(
            &alias.join("home").join(".rocm").join("data"),
            &home_link,
            resolve,
        );

        // A folder spelled under users/ that really is somewhere else
        // entirely keeps the refusal its spelling earns.
        let away = users.join("AWAY~1");
        std::os::unix::fs::symlink(elsewhere.parent().unwrap(), &away).unwrap();
        let spelled_away = judge(&away.join("data"), &home, resolve);

        // A system location is refused by its spelling even when it resolves
        // into home; the resolver is told so, as no real `/usr` does.
        let system = Path::new("/usr/rocm-short-name-test");
        let into_home = data.clone();
        let fake: &dyn Fn(&Path) -> std::io::Result<PathBuf> = &move |path: &Path| {
            if path == system {
                Ok(into_home.clone())
            } else {
                rocm_core::canonicalize_for_compare(path)
            }
        };
        let system_metadata = std::fs::symlink_metadata(&data).unwrap();
        let spelled_system =
            super::judge_uninstall_root(system, &system_metadata, Some(&home), fake);
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(why(&as_link), Some(OtherUsersHome), "{as_link:?}");
        assert_eq!(why(&home_itself), Some(Home), "{home_itself:?}");
        assert_eq!(why(&through_linked_home), None, "{through_linked_home:?}");
        assert_eq!(why(&spelled_away), Some(OtherUsersHome), "{spelled_away:?}");
        assert_eq!(why(&spelled_system), Some(System), "{spelled_system:?}");
    }

    /// With home at the top of the filesystem every folder is inside it, so
    /// the allowance decides nothing and the spelling's refusal stands.
    #[test]
    fn a_home_at_the_filesystem_root_grants_no_short_name_allowance() {
        let root = sandbox("short-name-root-home");
        let top = if cfg!(windows) {
            Path::new(r"C:\")
        } else {
            Path::new("/")
        };
        let resolve: Canonicalize<'_> = &rocm_core::canonicalize_for_compare;
        assert!(!super::resolves_inside_own_home(&root, Some(top), resolve));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A link named like the marker does not mark a folder: only the plain
    /// file ROCm CLI writes does.
    #[test]
    #[cfg(unix)]
    fn a_linked_marker_does_not_mark_a_folder() {
        let root = sandbox("linked-marker");
        let home = root.join("users").join("home");
        std::fs::create_dir_all(&home).unwrap();
        let data = root.join("srv").join("rocm");
        std::fs::create_dir_all(&data).unwrap();
        let elsewhere = root.join("any-file");
        std::fs::write(&elsewhere, b"").unwrap();
        std::os::unix::fs::symlink(&elsewhere, data.join(rocm_core::ROCM_CLI_ROOT_MARKER)).unwrap();
        let linked = super::build_uninstall_plan_for_home(
            &data_only(data.clone(), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        std::fs::remove_file(data.join(rocm_core::ROCM_CLI_ROOT_MARKER)).unwrap();
        std::fs::write(data.join(rocm_core::ROCM_CLI_ROOT_MARKER), b"").unwrap();
        let marked = super::build_uninstall_plan_for_home(
            &data_only(data, &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(linked.refused.len(), 1, "{linked:?}");
        assert_eq!(
            linked.refused[0].why,
            rocm_core::ProtectedLocation::NotMarked
        );
        assert!(marked.refused.is_empty(), "{marked:?}");
    }

    /// Check, then act, for a root that was a symbolic link at review time:
    /// replaced by a real folder while the prompt was open, it must not be
    /// removed recursively; the same goes for a file that became a folder.
    #[test]
    #[cfg(unix)]
    fn a_link_or_file_root_that_became_a_folder_is_not_removed() {
        let root = sandbox("link-became-dir");
        let home = root.join("users").join("home");
        std::fs::create_dir_all(&home).unwrap();
        let target = root.join("target");
        std::fs::create_dir_all(&target).unwrap();
        let link = home.join("cache");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let file = home.join("config");
        std::fs::write(&file, b"settings").unwrap();
        let paths = AppPaths {
            config_dir: file.clone(),
            data_dir: home.join("no-data"),
            cache_dir: link.clone(),
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        assert_eq!(plan.actions.len(), 2, "{plan:?}");

        // The swaps, as if they happened while the prompt was open.
        std::fs::remove_file(&link).unwrap();
        std::fs::create_dir_all(&link).unwrap();
        std::fs::write(link.join("precious.txt"), b"keep").unwrap();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let precious = link.join("precious.txt").is_file();

        std::fs::remove_dir_all(&link).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir_all(&file).unwrap();
        std::fs::write(file.join("precious.txt"), b"keep").unwrap();
        let file_outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let file_precious = file.join("precious.txt").is_file();
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            precious,
            "a link replaced by a folder was removed recursively"
        );
        let error = format!("{:#}", outcome.expect_err("must stop"));
        assert!(
            error.contains("was a symbolic link when reviewed"),
            "{error}"
        );
        assert!(
            file_precious,
            "a file replaced by a folder was removed recursively"
        );
        let error = format!("{:#}", file_outcome.expect_err("must stop"));
        assert!(error.contains("was a file when reviewed"), "{error}");
    }

    /// A symlink root is unlinked only where the review saw it: if the folder
    /// holding it is swapped for a link to somewhere else, a link of the same
    /// name there is not touched.
    #[test]
    #[cfg(unix)]
    fn a_link_root_whose_folder_moved_is_not_unlinked() {
        let root = sandbox("link-parent-moved");
        let home = root.join("users").join("home");
        let holder = home.join("holder");
        std::fs::create_dir_all(&holder).unwrap();
        std::os::unix::fs::symlink(root.join("target"), holder.join("cache")).unwrap();
        let elsewhere = root.join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::os::unix::fs::symlink(root.join("theirs"), elsewhere.join("cache")).unwrap();
        let plan = super::build_uninstall_plan_for_home(
            &AppPaths {
                config_dir: home.join("no-config"),
                data_dir: home.join("no-data"),
                cache_dir: holder.join("cache"),
            },
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        assert_eq!(plan.actions.len(), 1, "{plan:?}");
        std::fs::rename(&holder, home.join("holder-old")).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &holder).unwrap();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let theirs_left = std::fs::symlink_metadata(elsewhere.join("cache")).is_ok();
        let _ = std::fs::remove_dir_all(&root);
        assert!(
            theirs_left,
            "the link in the swapped-in folder was unlinked"
        );
        let error = format!("{:#}", outcome.expect_err("must stop"));
        assert!(error.contains("folder holding it now resolves"), "{error}");
    }

    /// A planned folder that is already gone when its turn comes (inside one
    /// removed earlier, or removed by hand during the prompt) is skipped, and
    /// the rest of the plan still runs.
    #[test]
    fn a_planned_folder_already_gone_is_skipped() {
        let root = sandbox("already-gone");
        let home = root.join("users").join("home");
        let config = home.join(".rocm").join("config");
        let data = home.join(".rocm").join("data");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        let paths = AppPaths {
            config_dir: config.clone(),
            data_dir: data.clone(),
            cache_dir: home.join("no-cache"),
        };
        let plan = super::build_uninstall_plan_for_home(
            &paths,
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        assert_eq!(plan.actions.len(), 2, "{plan:?}");
        std::fs::remove_dir_all(&config).unwrap();
        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let data_left = data.exists();
        let _ = std::fs::remove_dir_all(&root);
        assert!(outcome.is_ok(), "{outcome:?}");
        assert!(!data_left, "the rest of the plan did not run");
    }

    /// Check, then act: a parent swapped for a symlink between the review and
    /// the removal must not redirect the removal to another folder.
    #[test]
    #[cfg(unix)]
    fn a_root_that_moved_after_the_review_is_not_removed() {
        let root = sandbox("check-then-act");
        let home = root.join("home");
        let parent = home.join("parent");
        std::fs::create_dir_all(parent.join("data")).unwrap();
        let elsewhere = root.join("elsewhere");
        std::fs::create_dir_all(elsewhere.join("data")).unwrap();
        std::fs::write(elsewhere.join("data").join("precious"), b"keep").unwrap();
        let plan = super::build_uninstall_plan_for_home(
            &data_only(parent.join("data"), &root),
            &rocm_core::AppPathSources::default(),
            &keep_binaries(),
            Some(&home),
        )
        .unwrap();
        assert_eq!(plan.actions.len(), 1, "{plan:?}");

        // The swap, as if it happened while the prompt was open.
        std::fs::rename(&parent, home.join("parent-old")).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &parent).unwrap();

        let outcome = crate::uninstall::apply_uninstall_plan(&plan);
        let precious = elsewhere.join("data").join("precious").is_file();
        let _ = std::fs::remove_dir_all(&root);
        assert!(precious, "the removal followed the swapped-in link");
        let error = format!(
            "{:#}",
            outcome.expect_err("a moved root must stop the removal")
        );
        assert!(error.contains("now resolves to"), "{error}");
    }

    /// `discover_with_sources` against real environment and config state:
    /// `setup.therock_venv` moves the data and cache folders and is named as
    /// their source; a parent's forwarded sources win for pinned folders.
    #[test]
    fn discover_with_sources_reads_the_real_environment_and_config() {
        let root = sandbox("discover-sources");
        let config = root.join("config");
        let sdk = root.join("sdk");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::write(
            config.join("config.json"),
            serde_json::to_vec(&json!({ "setup": { "therock_venv": sdk } })).unwrap(),
        )
        .unwrap();
        // Every lock that guards the `ROCM_CLI_*` variables: `ScopedTestEnv`
        // has its own, other tests that set them hold the shared process lock,
        // and a built-in engine call rewrites them under the engine lock.
        let _process_env = crate::test_support::PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _engine_env = crate::engine_ipc::builtin_engine_env_test_lock();
        let mut env = ScopedTestEnv::new();
        env.set("ROCM_CLI_CONFIG_DIR", &config.display().to_string());
        env.clear("ROCM_CLI_DATA_DIR");
        env.clear("ROCM_CLI_CACHE_DIR");
        env.clear(rocm_core::APP_PATH_SOURCES_ENV);
        let (paths, sources) = AppPaths::discover_with_sources().unwrap();

        // A parent pins the data folder and forwards where it came from.
        let forwarded_json =
            serde_json::to_string(&rocm_core::ForwardedAppPathSources::for_paths(&paths)).unwrap();
        env.set("ROCM_CLI_DATA_DIR", &paths.data_dir.display().to_string());
        env.set(rocm_core::APP_PATH_SOURCES_ENV, &forwarded_json);
        let (_, forwarded) = AppPaths::discover_with_sources().unwrap();
        // Stale or forged: the variable now names a different folder than
        // the forwarded entry describes, so the entry is ignored.
        env.set(
            "ROCM_CLI_DATA_DIR",
            &root.join("elsewhere").display().to_string(),
        );
        let (_, stale) = AppPaths::discover_with_sources().unwrap();
        env.set("ROCM_CLI_DATA_DIR", &paths.data_dir.display().to_string());
        env.clear(rocm_core::APP_PATH_SOURCES_ENV);
        let (_, unforwarded) = AppPaths::discover_with_sources().unwrap();
        drop(env);
        assert_eq!(
            stale.data,
            rocm_core::AppPathSource::Env("ROCM_CLI_DATA_DIR".to_owned())
        );
        let _ = std::fs::remove_dir_all(&root);

        let venv = rocm_core::AppPathSource::TheRockVenv(config.join("config.json"));
        assert_eq!(paths.data_dir, sdk);
        assert_eq!(
            sources.config,
            rocm_core::AppPathSource::Env("ROCM_CLI_CONFIG_DIR".to_owned())
        );
        assert_eq!(sources.data, venv);
        assert_eq!(sources.cache, venv);
        assert_eq!(forwarded.data, venv);
        assert_eq!(forwarded.cache, venv);
        assert_eq!(
            unforwarded.data,
            rocm_core::AppPathSource::Env("ROCM_CLI_DATA_DIR".to_owned())
        );
        // With no cache setting, the cache folder follows the data folder, so
        // the data folder's setting is named for it, not the default location.
        assert_eq!(
            unforwarded.cache,
            rocm_core::AppPathSource::Env("ROCM_CLI_DATA_DIR".to_owned())
        );
    }

    /// The dashboard and assistant path: with `setup.therock_venv` set to the
    /// home folder, `rocm_command uninstall --dry-run` (in-process) names
    /// `setup.therock_venv` and advises `--keep-data`, never a variable the
    /// user did not set; and a `rocm` child started for an approved command is
    /// told the same sources.
    #[test]
    // Unix only: it needs a folder outside the sandbox home that is not another
    // user's, and on Windows the temp folder is itself inside `C:\\Users\\<runner>`,
    // where everything outside the sandbox home counts as another user's home.
    #[cfg(unix)]
    fn the_dashboard_path_names_the_setting_the_user_made() {
        let root = sandbox("dash-sources");
        let home = root.join("home");
        let config = root.join("config");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&config).unwrap();
        std::fs::write(
            config.join("config.json"),
            serde_json::to_vec(&json!({ "setup": { "therock_venv": home } })).unwrap(),
        )
        .unwrap();
        // Every lock that guards the `ROCM_CLI_*` variables: `ScopedTestEnv`
        // has its own, other tests that set them hold the shared process lock,
        // and a built-in engine call rewrites them under the engine lock.
        let _process_env = crate::test_support::PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _engine_env = crate::engine_ipc::builtin_engine_env_test_lock();
        let mut env = ScopedTestEnv::new();
        env.set("HOME", &home.display().to_string());
        env.set("ROCM_CLI_CONFIG_DIR", &config.display().to_string());
        env.set(
            "ROCM_CLI_CACHE_DIR",
            &root.join("cache").display().to_string(),
        );
        env.clear("ROCM_CLI_DATA_DIR");
        env.clear(rocm_core::APP_PATH_SOURCES_ENV);
        let paths = AppPaths::discover().unwrap();
        let shown = crate::chat::run_internal_mcp_call(
            &paths,
            "rocm_command",
            json!({ "args": ["uninstall", "--dry-run", "--keep-binaries"] }),
            false,
        )
        .unwrap();
        let child = crate::engine_runtime_select::rocm_child_app_path_env(&paths);
        // An interactive shell or an engine gets the folders, not the sources.
        let mut shell = std::process::Command::new("true");
        paths.apply_env(&mut shell);
        let shell_gets_sources = shell
            .get_envs()
            .any(|(key, _)| key == rocm_core::APP_PATH_SOURCES_ENV);
        assert!(
            !shell_gets_sources,
            "sources were passed to a non-rocm child"
        );
        let forwarded = child
            .iter()
            .find(|(key, _)| *key == rocm_core::APP_PATH_SOURCES_ENV)
            .map(|(_, value)| value.to_string_lossy().into_owned());
        drop(env);
        let _ = std::fs::remove_dir_all(&root);

        let text = shown.to_string();
        assert!(text.contains("set by setup.therock_venv"), "{text}");
        assert!(text.contains("Re-run with --keep-data"), "{text}");
        assert!(!text.contains("ROCM_CLI_DATA_DIR"), "{text}");
        let forwarded: rocm_core::ForwardedAppPathSources =
            serde_json::from_str(&forwarded.expect("sources forwarded")).unwrap();
        assert!(
            matches!(
                forwarded.data.source,
                rocm_core::AppPathSource::TheRockVenv(_)
            ),
            "{forwarded:?}"
        );
        assert_eq!(forwarded.data.path, paths.data_dir);
    }

    #[test]
    fn uninstall_binary_matcher_includes_packaged_codex_binary() {
        assert!(is_rocm_install_entry_name("rocm-codex"));
        assert!(is_rocm_install_entry_name("rocm-codex.exe"));
    }

    /// Windows names are case-insensitive, and the running image may report its
    /// own name in another case, or in its 8.3 short form, than the folder
    /// listing does; `is_running_executable` must still recognize it.
    #[test]
    fn the_running_executable_is_matched_whatever_case_windows_reports_it_in() {
        let exe = Path::new(r"C:\Users\me\.local\bin\rocm.exe");
        let listed = Path::new(r"C:\Users\me\.local\bin\ROCM.EXE");
        assert!(is_running_executable(listed, exe, true));
        assert!(is_running_executable(exe, exe, true));
        let rocmd = Path::new(r"C:\Users\me\.local\bin\rocmd.exe");
        assert!(!is_running_executable(rocmd, exe, true));
        // Elsewhere the running binary is unlinked like any other.
        assert!(!is_running_executable(exe, exe, false));
    }

    /// `rocm uninstall`'s review warns that a remote session keeps running on
    /// someone else's machine, and names the command that stops it properly.
    ///
    /// Nothing exercised that warning before: no test planted a remote session
    /// record, so the whole sentence -- including the ASCII punctuation this
    /// change put in it (ROCMAI-543) -- shipped uncovered. The remediation is
    /// asserted alongside the encoding because a warning that stops naming
    /// `rocm remote stop` leaves the user with no way to act on it.
    #[test]
    fn uninstall_warns_about_remote_sessions_in_ascii_and_names_the_stop_command() -> Result<()> {
        let (root, paths) = test_paths("uninstall-remote-session-warning");
        paths.ensure()?;
        let session = crate::remote::session::RemoteSessionRecord {
            session_id: crate::remote::session::RemoteSessionRecord::id_for("dev-box", 8000),
            target: "dev-box".to_owned(),
            peer_host: "dev-box".to_owned(),
            ssh_port: None,
            model: "qwen".to_owned(),
            remote_service_id: "svc-remote".to_owned(),
            remote_cli: "rocm".to_owned(),
            remote_port: 8000,
            tailnet_port: 8000,
            base_url: "http://dev-box:8000/v1".to_owned(),
            created_at_unix_ms: 1,
        };
        session.write(&paths)?;

        // `keep_binaries` so the plan never reaches outside the sandbox: the
        // binary paths are the host's real ones and have nothing to do with
        // this warning.
        let options = UninstallOptions {
            dry_run: true,
            keep_binaries: true,
            ..UninstallOptions::default()
        };
        let plan = build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options);
        let _ = fs::remove_dir_all(&root);
        let plan = plan?;

        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("remote session record(s)"))
            .unwrap_or_else(|| {
                panic!("a planted remote session must be warned about: {plan:#?}");
            });
        assert!(
            warning.contains(&session.session_id),
            "the warning must name the session it found: {warning}"
        );
        assert!(
            warning.contains("rocm remote stop <session>"),
            "the warning must name the command that stops the remote model: {warning}"
        );
        // ROCMAI-543: printed verbatim by `render_uninstall_plan`, so non-ASCII
        // punctuation here renders as mojibake like "ΓÇö" on a Windows console
        // using the OEM code page.
        assert!(
            warning.is_ascii(),
            "the remote-session warning must be ASCII-only (ROCMAI-543): {warning}"
        );
        Ok(())
    }

    /// A remote session record `rocm remote` refuses to act on is still a
    /// session this machine started, so the uninstall review counts it too,
    /// rather than deleting its last trace without a word.
    #[test]
    fn uninstall_warns_about_refused_remote_session_records() -> Result<()> {
        let (root, paths) = test_paths("uninstall-refused-remote-session");
        paths.ensure()?;
        let session_id = crate::remote::session::RemoteSessionRecord::id_for("dev-box", 8000);
        let directory = paths.remote_sessions_dir();
        fs::create_dir_all(&directory)?;
        let record_path = directory.join(format!("{session_id}.json"));
        fs::write(
            &record_path,
            format!(
                r#"{{"session_id":"{session_id}","target":"dev-box","peer_host":"dev-box",
                    "model":"qwen","remote_service_id":"svc-remote","remote_cli":"rocm; true #",
                    "remote_port":8000,"tailnet_port":8000,"base_url":"http://dev-box:8000/v1",
                    "created_at_unix_ms":1}}"#
            ),
        )?;

        let options = UninstallOptions {
            dry_run: true,
            keep_binaries: true,
            ..UninstallOptions::default()
        };
        let plan = build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options);
        let _ = fs::remove_dir_all(&root);
        let plan = plan?;

        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("could not be used"))
            .unwrap_or_else(|| panic!("a refused record must be warned about: {plan:#?}"));
        assert!(
            warning.starts_with("1 remote session record(s)")
                && warning.contains(&record_path.display().to_string()),
            "{warning}"
        );
        assert!(warning.is_ascii(), "{warning}");
        Ok(())
    }

    /// The refused record's file name is whatever is in the directory, so the
    /// warning shows it escaped rather than handing the terminal what it holds.
    #[cfg(unix)]
    #[test]
    fn uninstall_shows_a_refused_record_name_escaped() -> Result<()> {
        let (root, paths) = test_paths("uninstall-refused-remote-session-escaped");
        paths.ensure()?;
        let directory = paths.remote_sessions_dir();
        fs::create_dir_all(&directory)?;
        fs::write(directory.join("remote-dev-box-\u{1b}[2J.json"), "{}")?;

        let options = UninstallOptions {
            dry_run: true,
            keep_binaries: true,
            ..UninstallOptions::default()
        };
        let plan = build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options);
        let _ = fs::remove_dir_all(&root);
        let plan = plan?;

        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("could not be used"))
            .unwrap_or_else(|| panic!("a refused record must be warned about: {plan:#?}"));
        assert!(
            warning.contains("remote-dev-box-\\u{1b}[2J.json") && !warning.contains('\u{1b}'),
            "{warning:?}"
        );
        Ok(())
    }

    fn set_helper_facts(paths: &AppPaths, watcher_enabled: bool, helper_running: bool) {
        let mut config = rocm_core::RocmCliConfig::default();
        config.watcher_config_mut("server-recover").enabled = watcher_enabled;
        config.save(paths).expect("save config");
        rocm_core::AutomationRuntimeState {
            running: helper_running,
            automations_enabled: true,
            daemon_pid: std::process::id(),
            started_at_unix_ms: 1,
            last_tick_unix_ms: 1,
            local_webhook_endpoint: None,
            active_watchers: Vec::new(),
        }
        .write(paths)
        .expect("write runtime state");
    }

    /// ROCMAI-827: uninstall does not stop the automation helper, and the plan
    /// says so only where it is true. The exact warning for each state: a helper
    /// that stays up (a watcher is enabled) is named with the command that ends it
    /// and "uninstall does not stop it"; one that is idle and about to exit says
    /// only that, since uninstall leaving it is not the whole story; none running
    /// is not mentioned.
    #[test]
    fn plan_warns_about_a_helper_uninstall_leaves_running_only_when_there_is_one() {
        let (root, paths) = test_paths("uninstall-helper-warning");
        paths.ensure().expect("create app dirs");
        let options = UninstallOptions {
            keep_binaries: true,
            ..UninstallOptions::default()
        };
        let helper_warnings = |plan: &UninstallPlan| -> Vec<String> {
            plan.warnings
                .iter()
                .filter(|w| w.contains("background automation helper"))
                .cloned()
                .collect()
        };

        set_helper_facts(&paths, false, false);
        let none = helper_warnings(
            &build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options)
                .expect("plan"),
        );
        set_helper_facts(&paths, true, false);
        let enabled_dead = helper_warnings(
            &build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options)
                .expect("plan"),
        );
        set_helper_facts(&paths, false, true);
        let idle = helper_warnings(
            &build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options)
                .expect("plan"),
        );
        set_helper_facts(&paths, true, true);
        let outlives = helper_warnings(
            &build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &options)
                .expect("plan"),
        );
        let _ = std::fs::remove_dir_all(&root);

        assert!(none.is_empty(), "{none:?}");
        assert!(
            enabled_dead.is_empty(),
            "nothing is running to leave: {enabled_dead:?}"
        );
        assert_eq!(
            idle,
            [
                "the background automation helper (`rocm daemon`) is still running; no automation is enabled, so it exits on its own within a few seconds"
            ]
        );
        assert_eq!(
            outlives,
            [
                "the background automation helper (`rocm daemon`) keeps running while an automation is enabled (server-recover); to stop it, run `rocm automations disable server-recover`, after which it exits on its own within a few seconds; uninstall does not stop it"
            ]
        );
    }

    // -- What the review says each entry holds ---------------------------------

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rocm-plan-sizes-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entry_as(kind: &'static str, path: &Path, planned: PlannedAs) -> UninstallPlanEntry {
        UninstallPlanEntry {
            kind,
            path: path.to_path_buf(),
            planned,
        }
    }

    fn real_run(plan: &UninstallPlan) -> String {
        render_uninstall_plan(plan, &UninstallOptions::default(), PlanAudience::Captured)
    }

    fn measured_as(bytes: u64, complete: bool) -> impl Fn(&Path) -> Measurement {
        move |_| Measurement { bytes, complete }
    }

    /// What the review shows after a path is the size the measurer reported, in
    /// the unit `rocm storage` uses; and an entry nobody measured shows none.
    #[test]
    fn the_review_shows_what_each_entry_holds() {
        let dir = scratch("holds");
        let mut plan = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let unmeasured = real_run(&plan);
        plan.sizes = measure_plan_sizes(&plan, measured_as(3 * 1024 * 1024 * 1024, true), || ());
        let measured = real_run(&plan);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            unmeasured.contains(&format!("  - config: {}\n", dir.display())),
            "an unmeasured entry prints its path alone:\n{unmeasured}"
        );
        assert!(
            measured.contains(&format!("  - config: {} (3.0 GiB)\n", dir.display())),
            "{measured}"
        );
    }

    /// A tree with an unreadable part is a floor, and says so; a tree that could
    /// not be opened at all is not "0 bytes or more".
    #[test]
    fn a_partly_or_wholly_unreadable_entry_is_not_given_a_size_it_does_not_have() {
        let dir = scratch("unreadable");
        let plan = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let render_with = |bytes, complete| {
            let sizes = measure_plan_sizes(&plan, measured_as(bytes, complete), || ());
            real_run(&UninstallPlan {
                sizes,
                ..plan.clone()
            })
        };
        let partly = render_with(2048, false);
        let wholly = render_with(0, false);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            partly.contains("(2.0 KiB or more; part could not be read)"),
            "{partly}"
        );
        assert!(wholly.contains("(size unknown)"), "{wholly}");
        assert!(!wholly.contains("or more"), "{wholly}");
    }

    /// Removal unlinks a link and never follows it (`remove_path`), so the review
    /// must not credit it with the size of what it points to, and must not walk
    /// there at all. The line pins the wording only: that a target inside another
    /// planned folder goes with it, which is why the line does not say the target
    /// is kept, is proved by scenario `uninstall-33` in `uninstall.feature`.
    #[test]
    fn a_link_is_not_credited_with_its_targets_size_and_is_never_walked() {
        let dir = scratch("link");
        let plan = UninstallPlan {
            actions: vec![entry_as("config", &dir, PlannedAs::Link { parent: None })],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes(
            &plan,
            |_| panic!("a link's target was walked"),
            || panic!("progress started for a plan with nothing to walk"),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            text.contains(&format!(
                "  - config: {} (a link: this entry unlinks it and does not follow it)\n",
                dir.display()
            )),
            "{text}"
        );
    }

    /// An entry that is already gone has nothing to walk and nothing to show.
    #[test]
    fn an_entry_that_is_gone_is_reported_unknown_without_a_walk() {
        let dir = scratch("gone");
        let gone = dir.join("not-there");
        let plan = UninstallPlan {
            actions: vec![planned_root("cache", gone.clone())],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes(
            &plan,
            |_| panic!("a missing entry was walked"),
            || panic!("progress started for a plan with nothing to walk"),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            text.contains(&format!("  - cache: {} (size unknown)\n", gone.display())),
            "{text}"
        );
    }

    /// On the default layout the cache folder sits inside the config and data
    /// folder, whose size already holds it. It is not walked a second time, and
    /// its line says where it is counted, so adding the lines up does not count it
    /// twice.
    #[test]
    fn a_folder_inside_another_planned_folder_is_not_walked_again() {
        let outer = scratch("nested");
        let inner = outer.join("cache");
        std::fs::create_dir_all(&inner).unwrap();
        let walks = std::cell::RefCell::new(Vec::new());
        let plan = UninstallPlan {
            actions: vec![
                entry_as("config", &outer, PlannedAs::Dir(outer.clone())),
                entry_as("cache", &inner, PlannedAs::Dir(inner.clone())),
            ],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes(
            &plan,
            |path| {
                walks.borrow_mut().push(path.to_path_buf());
                Measurement {
                    bytes: 1024,
                    complete: true,
                }
            },
            || (),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&outer);

        assert_eq!(
            *walks.borrow(),
            std::slice::from_ref(&outer),
            "the inner folder was walked"
        );
        assert!(
            text.contains(&format!("  - config: {} (1.0 KiB)\n", outer.display())),
            "{text}"
        );
        assert!(
            text.contains(&format!(
                "  - cache: {} (inside the config entry, already counted there)\n",
                inner.display()
            )),
            "{text}"
        );
    }

    /// A plan that will be refused removes nothing, so nothing is walked for it,
    /// whoever asks: the command and the assistant's preview share this.
    #[test]
    fn a_refused_plan_is_never_measured() {
        let dir = scratch("refused-sizes");
        let mut plan = refused_plan(&dir);
        plan.actions.push(planned_root("config", dir.clone()));
        let sizes = measure_plan_sizes(
            &plan,
            |_| panic!("a refused plan was walked"),
            || panic!("progress started for a refused plan"),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            !text.contains("bytes)") && !text.contains("(size unknown)"),
            "{text}"
        );
    }

    /// An empty folder that was read completely holds nothing, which is a size:
    /// it is not "size unknown", which is for a folder that could not be opened.
    #[test]
    fn an_empty_folder_read_completely_shows_zero_bytes() {
        let dir = scratch("empty");
        let plan = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes(&plan, measured_as(0, true), || ());
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            text.contains(&format!("  - config: {} (0 bytes)\n", dir.display())),
            "{text}"
        );
    }

    /// Nothing is measured for a run that nobody will decide on: a `--yes` run
    /// removes straight after the review, and a run with no terminal and no
    /// `--yes` is refused right after it. A run that asks, and a dry run
    /// whatever else was passed, are measured.
    #[test]
    fn only_a_run_somebody_decides_on_is_measured() {
        let dir = scratch("decides");
        std::fs::write(dir.join("weights"), vec![0_u8; 1000]).unwrap();
        let plan = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let render_for = |options: UninstallOptions, interactive: bool| {
            let sizes = measure_plan_sizes_with_spinner(&plan, &options, interactive);
            render_uninstall_plan(
                &UninstallPlan {
                    sizes,
                    ..plan.clone()
                },
                &options,
                PlanAudience::Captured,
            )
        };
        let yes = || UninstallOptions {
            yes: true,
            ..UninstallOptions::default()
        };
        let dry = || UninstallOptions {
            dry_run: true,
            ..UninstallOptions::default()
        };
        let asked = render_for(UninstallOptions::default(), true);
        let approved = render_for(yes(), true);
        let approved_dry = render_for(
            UninstallOptions {
                dry_run: true,
                ..yes()
            },
            true,
        );
        let refused = render_for(UninstallOptions::default(), false);
        let dry_no_terminal = render_for(dry(), false);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(asked.contains("(1000 bytes)"), "{asked}");
        assert!(
            !approved.contains("bytes)"),
            "a --yes run was measured:\n{approved}"
        );
        assert!(approved_dry.contains("(1000 bytes)"), "{approved_dry}");
        assert!(
            !refused.contains("bytes)"),
            "a run to be refused was measured:\n{refused}"
        );
        assert!(
            dry_no_terminal.contains("(1000 bytes)"),
            "{dry_no_terminal}"
        );
    }

    /// "Already counted there" is only said when it is true: an outer folder that
    /// could not be read in full does not hold the folder inside it, so that
    /// folder is measured on its own instead of appearing on no line.
    #[test]
    fn a_folder_inside_an_outer_one_that_was_not_read_in_full_is_measured_itself() {
        let outer = scratch("nested-partial");
        let inner = outer.join("cache");
        std::fs::create_dir_all(&inner).unwrap();
        let plan = UninstallPlan {
            actions: vec![
                entry_as("config", &outer, PlannedAs::Dir(outer.clone())),
                entry_as("cache", &inner, PlannedAs::Dir(inner.clone())),
            ],
            ..UninstallPlan::default()
        };
        let outer_path = outer.clone();
        let sizes = measure_plan_sizes(
            &plan,
            |path| Measurement {
                bytes: if path == outer_path { 2048 } else { 512 },
                complete: path != outer_path,
            },
            || (),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&outer);

        assert!(
            text.contains("(2.0 KiB or more; part could not be read)"),
            "{text}"
        );
        assert!(
            text.contains(&format!("  - cache: {} (512 bytes)\n", inner.display())),
            "the inner folder's bytes are on no line:\n{text}"
        );
        assert!(!text.contains("already counted"), "{text}");
    }

    /// Two roots spelled differently that are one real folder (`dir` and
    /// `other/../dir`, no link needed) are not "inside" each other by their
    /// location, so both used to be walked in full and the same bytes shown
    /// twice. The folder is measured once, under whichever is listed first, and
    /// the other line says it is the same folder.
    #[test]
    fn a_folder_listed_under_two_spellings_is_measured_once() {
        let root = scratch("two-spellings");
        let real = root.join("shared");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        let alias = root.join("other").join("..").join("shared");
        let plan = UninstallPlan {
            actions: vec![
                entry_as("config", &real, PlannedAs::Dir(real.clone())),
                entry_as("data", &alias, PlannedAs::Dir(real.clone())),
            ],
            ..UninstallPlan::default()
        };
        let walks = std::cell::Cell::new(0_u32);
        let sizes = measure_plan_sizes(
            &plan,
            |_| {
                walks.set(walks.get() + 1);
                Measurement {
                    bytes: 512,
                    complete: true,
                }
            },
            || (),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(walks.get(), 1, "the one folder was walked twice:\n{text}");
        assert!(
            text.contains(&format!("  - config: {} (512 bytes)\n", real.display())),
            "{text}"
        );
        assert!(
            text.contains(&format!(
                "  - data: {} (the same folder as the config entry, counted there)\n",
                alias.display()
            )),
            "{text}"
        );
        assert_eq!(text.matches("512 bytes").count(), 1, "{text}");
    }

    /// A file of the plan that sits in a planned folder is counted in that folder
    /// and not again on its own line.
    #[test]
    fn a_file_in_a_measured_folder_is_not_counted_twice() {
        let dir = scratch("file-in-folder");
        let file = dir.join("completion.fish");
        std::fs::write(&file, b"x").unwrap();
        let plan = UninstallPlan {
            actions: vec![
                entry_as("config", &dir, PlannedAs::Dir(dir.clone())),
                entry_as(
                    "shell completions",
                    &file,
                    PlannedAs::File {
                        parent: Some(dir.clone()),
                    },
                ),
            ],
            ..UninstallPlan::default()
        };
        let walks = std::cell::Cell::new(0_u32);
        let sizes = measure_plan_sizes(
            &plan,
            |_| {
                walks.set(walks.get() + 1);
                Measurement {
                    bytes: 512,
                    complete: true,
                }
            },
            || (),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(walks.get(), 1, "the file was measured again:\n{text}");
        assert!(
            text.contains(&format!(
                "  - shell completions: {} (inside the config entry, already counted there)\n",
                file.display()
            )),
            "{text}"
        );
    }

    /// The same when the outer folder is gone by the time it is walked.
    #[test]
    fn a_folder_inside_an_outer_one_that_vanished_is_measured_itself() {
        let root = scratch("nested-gone");
        let outer = root.join("gone");
        let inner = outer.join("cache");
        let real_inner = root.join("elsewhere");
        std::fs::create_dir_all(&real_inner).unwrap();
        let plan = UninstallPlan {
            actions: vec![
                entry_as("config", &outer, PlannedAs::Dir(outer.clone())),
                // Spelled under the outer folder, which no longer exists, and
                // really there: only `PlannedAs::Dir` places it inside.
                entry_as("cache", &real_inner, PlannedAs::Dir(inner)),
            ],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes(&plan, measured_as(512, true), || ());
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            text.contains(&format!("  - config: {} (size unknown)\n", outer.display())),
            "{text}"
        );
        assert!(
            text.contains(&format!(
                "  - cache: {} (512 bytes)\n",
                real_inner.display()
            )),
            "{text}"
        );
    }

    /// Three planned folders nested in one another, listed innermost first and
    /// spelled through an alias (the lexical path is a real folder, the
    /// `PlannedAs::Dir` is where it resolves to). Whichever outer folder is
    /// listed first must not decide: the outermost one holds both, so neither
    /// inner folder is walked again and each says where it is counted.
    #[test]
    fn nested_folders_listed_innermost_first_are_counted_once() {
        let root = scratch("nested-depth");
        let (cfg, data, cache) = (root.join("cfg"), root.join("data"), root.join("cache"));
        for dir in [&cfg, &data, &cache] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let canonical = Path::new("/resolves/to/config");
        let plan = UninstallPlan {
            actions: vec![
                entry_as(
                    "cache",
                    &cache,
                    PlannedAs::Dir(canonical.join("data").join("cache")),
                ),
                entry_as("data", &data, PlannedAs::Dir(canonical.join("data"))),
                entry_as("config", &cfg, PlannedAs::Dir(canonical.to_path_buf())),
            ],
            ..UninstallPlan::default()
        };
        let walks = std::cell::RefCell::new(Vec::new());
        let sizes = measure_plan_sizes(
            &plan,
            |path| {
                walks.borrow_mut().push(path.to_path_buf());
                Measurement {
                    bytes: 1024,
                    complete: true,
                }
            },
            || (),
        );
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(*walks.borrow(), std::slice::from_ref(&cfg));
        for (kind, inner) in [("data", &data), ("cache", &cache)] {
            assert!(
                text.contains(&format!(
                    "  - {kind}: {} (inside the config entry, already counted there)\n",
                    inner.display()
                )),
                "{text}"
            );
        }
    }

    /// The same nesting when the outermost folder could not be read in full: the
    /// middle one was, so it holds the innermost, and the innermost is not walked
    /// again just because an outer folder that holds nothing is listed before or
    /// after it. Both listing orders are checked, since each is the one a different
    /// shortcut gets wrong.
    #[test]
    fn a_folder_is_counted_by_a_nearer_outer_folder_when_the_outermost_was_not_read_in_full() {
        let root = scratch("nested-depth-partial");
        let (cfg, data, cache) = (root.join("cfg"), root.join("data"), root.join("cache"));
        for dir in [&cfg, &data, &cache] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let canonical = Path::new("/resolves/to/config");
        let config = || entry_as("config", &cfg, PlannedAs::Dir(canonical.to_path_buf()));
        let data_entry = || entry_as("data", &data, PlannedAs::Dir(canonical.join("data")));
        let cache_entry = || {
            entry_as(
                "cache",
                &cache,
                PlannedAs::Dir(canonical.join("data").join("cache")),
            )
        };
        for (listed, actions) in [
            (
                "outermost first",
                vec![config(), data_entry(), cache_entry()],
            ),
            (
                "innermost first",
                vec![cache_entry(), data_entry(), config()],
            ),
        ] {
            let plan = UninstallPlan {
                actions,
                ..UninstallPlan::default()
            };
            let walks = std::cell::RefCell::new(Vec::new());
            let outermost = cfg.clone();
            let sizes = measure_plan_sizes(
                &plan,
                |path| {
                    walks.borrow_mut().push(path.to_path_buf());
                    Measurement {
                        bytes: 1024,
                        complete: path != outermost,
                    }
                },
                || (),
            );
            let text = real_run(&UninstallPlan { sizes, ..plan });

            let mut walked = walks.borrow().clone();
            walked.sort();
            assert_eq!(walked, [cfg.clone(), data.clone()], "{listed}:\n{text}");
            assert!(
                text.contains(&format!(
                    "  - cache: {} (inside the data entry, already counted there)\n",
                    cache.display()
                )),
                "{listed}:\n{text}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Whatever `progress` draws is held for the whole walk, started once, and
    /// gone before the sizes come back, so the review prints on a clean line.
    /// A plan with nothing to walk never starts it.
    #[test]
    fn progress_spans_the_walk_and_is_gone_before_the_sizes_return() {
        struct Shown<'a>(&'a std::cell::RefCell<Vec<&'static str>>);
        impl Drop for Shown<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().push("progress gone");
            }
        }

        let root = scratch("progress");
        let (one, two) = (root.join("one"), root.join("two"));
        std::fs::create_dir_all(&one).unwrap();
        std::fs::create_dir_all(&two).unwrap();
        let events = std::cell::RefCell::new(Vec::new());
        let walk = |_: &Path| {
            events.borrow_mut().push("walk");
            Measurement {
                bytes: 1,
                complete: true,
            }
        };
        let start = || {
            events.borrow_mut().push("progress shown");
            Shown(&events)
        };

        let walked = UninstallPlan {
            actions: vec![planned_root("config", one), planned_root("data", two)],
            ..UninstallPlan::default()
        };
        let _ = measure_plan_sizes(&walked, walk, start);
        let during = events.borrow().clone();

        events.borrow_mut().clear();
        let nothing_to_walk = UninstallPlan {
            actions: vec![planned_root("cache", root.join("not-there"))],
            ..UninstallPlan::default()
        };
        let _ = measure_plan_sizes(&nothing_to_walk, walk, start);
        let idle = events.borrow().clone();
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(
            during,
            ["progress shown", "walk", "walk", "progress gone"],
            "shown once, across both walks, and gone before the sizes returned"
        );
        assert!(idle.is_empty(), "{idle:?}");
    }

    /// The real walk, through the function the command calls: a folder holding
    /// one file shows that file's size.
    #[test]
    fn the_command_walk_totals_the_files_below_an_entry() {
        let dir = scratch("real");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        std::fs::write(dir.join("models").join("weights"), vec![0_u8; 1000]).unwrap();
        let plan = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let sizes = measure_plan_sizes_with_spinner(&plan, &UninstallOptions::default(), true);
        let text = real_run(&UninstallPlan { sizes, ..plan });
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            text.contains(&format!("  - config: {} (1000 bytes)\n", dir.display())),
            "{text}"
        );
    }

    /// The permanence line is on every real run that will remove something, with
    /// or without a question first: `--yes` skips the question, not the fact.
    /// A dry run removes nothing, a refused plan removes nothing, and an empty
    /// plan has nothing to remove. That a removal really deletes and leaves no
    /// copy or trash behind is proven by `uninstall_removes_exactly_what_the_review_lists`
    /// in `deletion_properties.rs`; this test pins the text and where it prints.
    #[test]
    fn the_review_says_removal_is_permanent_on_every_real_run_that_removes_something() {
        let dir = scratch("gate");
        let with_entry = UninstallPlan {
            actions: vec![planned_root("config", dir.clone())],
            ..UninstallPlan::default()
        };
        let line = "Removal is permanent: nothing is moved to a trash, and rocm keeps no copy.";

        let asked = real_run(&with_entry);
        let approved = render_uninstall_plan(
            &with_entry,
            &UninstallOptions {
                yes: true,
                ..UninstallOptions::default()
            },
            PlanAudience::Captured,
        );
        let dry = render_uninstall_plan(&with_entry, &dry_run(), PlanAudience::Captured);
        let empty = real_run(&UninstallPlan::default());
        let mut refused = refused_plan(&dir);
        refused.actions.push(planned_root("config", dir.clone()));
        let refused = real_run(&refused);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(asked.contains(line), "{asked}");
        assert!(approved.contains(line), "{approved}");
        assert!(!dry.contains(line), "{dry}");
        assert!(!empty.contains(line), "{empty}");
        assert!(!refused.contains(line), "{refused}");
    }

    /// The assistant's preview is the same review, so it carries the sizes too,
    /// and it is a dry run, so it does not say removal is permanent.
    #[test]
    fn the_assistants_preview_shows_sizes() {
        let root = scratch("assistant");
        std::fs::create_dir_all(root.join("config")).unwrap();
        std::fs::write(root.join("config").join("settings"), vec![0_u8; 1000]).unwrap();
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let args = vec!["--dry-run".to_owned(), "--keep-binaries".to_owned()];
        let preview = super::render_uninstall_dry_run_with(
            &paths,
            &rocm_core::AppPathSources::default(),
            &args,
            Some(&root),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            preview.contains(&format!(
                "  - config: {} (1000 bytes)\n",
                paths.config_dir.display()
            )),
            "{preview}"
        );
        assert!(!preview.contains("Removal is permanent"), "{preview}");
    }
}
