// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm uninstall` command handler.
//!
//! The plan itself is built by `build_uninstall_plan` in `uninstall_plan.rs`,
//! which `rocm storage` shares the plan and removal shape with. This module
//! owns what only uninstall does on top of removing files:
//!
//! - undoing the PATH change the installer recorded making;
//! - removing the fish completion script and the manual page the Linux
//!   installer recorded writing, when each is still the installer's own file;
//! - deleting the running `rocm.exe` on Windows, which cannot unlink itself.
//!
//! [`apply_uninstall_plan`] lives here too: it is the one step that deletes,
//! and it refuses a plan with a protected root on its own.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rocm_core::confirm::require_yes_or_interactive_with;
use rocm_core::recovery_hint::{advise, with_try};
use rocm_core::{AppPaths, interactive_terminal};

use crate::uninstall_plan::{
    PlanAudience, PlannedAs, UninstallOptions, UninstallPlan, UninstallPlanEntry,
    build_uninstall_plan, confirm_uninstall, entry_path, is_rocm_install_entry_name, remove_path,
    render_uninstall_plan,
};

/// The file, next to the installed binaries, in which `install.sh` and
/// `install.ps1` record the PATH change they made, one per line:
/// `profile <shell profile>`, `path-expr <how the block spells the folder>`,
/// `completions <fish completion script>` and `man <manual page>` from
/// `install.sh`, `user-path <dir>` from `install.ps1`.
pub(crate) const PATH_EDIT_RECORD: &str = ".rocm-cli-path-edit";

const PROFILE_BLOCK_START: &str = "# >>> rocm-cli path >>>";
const PROFILE_BLOCK_END: &str = "# <<< rocm-cli path <<<";

/// A PATH change the installer made that uninstall will undo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PathEdit {
    /// Remove the marked block `install.sh` appended to a shell profile.
    ShellProfile {
        profile: PathBuf,
        /// The spellings of the install folder the block may use: the ones
        /// the installer recorded, the literal path, and the `$HOME/...` form.
        /// Kept as the OS spells them, since a path need not be UTF-8.
        path_exprs: Vec<OsString>,
    },
    /// Remove the entry `install.ps1` added to the user `Path`.
    UserPath { dir: PathBuf },
}

impl PathEdit {
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::ShellProfile { profile, .. } => {
                format!(
                    "shell profile: the rocm-cli PATH lines in {}",
                    profile.display()
                )
            }
            Self::UserPath { dir } => format!("user PATH: {}", dir.display()),
        }
    }
}

/// `rocm uninstall` has no `--force`; the flag is declared (hidden) only so this
/// can answer it. Left undeclared, clap's nearest-name guess for `--force` is
/// `--force-dev-binaries`, which removes development binaries, and a near miss
/// such as `--forc` gets that same suggestion. Declared, those guesses land here
/// instead, before anything is planned or removed.
///
/// The refusal ends with the command the user meant: the same `options`, with
/// `--yes` in place of `--force`.
pub(crate) fn reject_force(force: bool, options: &UninstallOptions) -> Result<()> {
    if force {
        bail!(with_try(
            "`--force` is not an option of `rocm uninstall`; use `--yes` to skip the confirmation",
            &uninstall_command_line(&confirmed(options))
        ));
    }
    Ok(())
}

/// The `rocm uninstall` command line that runs with `options`, flags in a fixed
/// order. It names only real flags, so never `--force`, and repeats every other
/// flag as given, so following it is the same command the user typed with
/// `--yes` added. Settings made through the environment (`ROCM_CLI_CONFIG_DIR`
/// and the like) are not repeated: the advice is for the same shell the refused
/// command ran in.
pub(crate) fn uninstall_command_line(options: &UninstallOptions) -> String {
    let UninstallOptions {
        yes,
        dry_run,
        keep_binaries,
        keep_config,
        keep_data,
        keep_cache,
        force_dev_binaries,
    } = options;
    let flags = [
        (dry_run, "--dry-run"),
        (keep_binaries, "--keep-binaries"),
        (keep_config, "--keep-config"),
        (keep_data, "--keep-data"),
        (keep_cache, "--keep-cache"),
        (force_dev_binaries, "--force-dev-binaries"),
        (yes, "--yes"),
    ];
    let mut line = String::from("rocm uninstall");
    for (_, flag) in flags.iter().filter(|(set, _)| **set) {
        line.push(' ');
        line.push_str(flag);
    }
    line
}

/// What `rocm uninstall --help` prints after the flags: what it never removes,
/// and examples. Kept beside the command it describes; `cli.rs` attaches it.
pub(crate) const UNINSTALL_AFTER_HELP: &str = "Never removes /, your home folder or one containing it, another user's home, a \
system location (/usr, /etc, /lib, /run, ...; Windows, Program Files, ProgramData, ...), or a shared \
folder (anything directly under /, /var/lib, /mnt/<drive>, ...). Outside your home folder it \
removes only a folder holding the .rocm-cli-root file ROCm CLI writes into folders it creates. A \
refusal stops the whole uninstall and says what clears it. A rocm run from a Python environment \
(installed by pip, pipx or uv tool) is left in place, with the command that removes it: `pip \
uninstall rocm-cli`, `pipx uninstall rocm-cli` or `uv tool uninstall rocm-cli`. See the README for \
the full rules.\n\n\
EXAMPLES:\n  \
rocm uninstall --dry-run\n  \
rocm uninstall\n  \
rocm uninstall --keep-data --yes";

/// `options` with the confirmation given, as the advice in a refusal runs it.
fn confirmed(options: &UninstallOptions) -> UninstallOptions {
    UninstallOptions {
        yes: true,
        ..options.clone()
    }
}

/// Whether `options` may remove what its plan lists without asking: `Ok(true)`
/// with `--yes`, `Ok(false)` when there is a terminal to ask at, and otherwise
/// the shared `--yes` refusal, ending with the same command confirmed.
/// `interactive` is the terminal probe, injected so a test can take either
/// side of it.
pub(crate) fn approval(
    options: &UninstallOptions,
    interactive: impl FnOnce() -> bool,
) -> Result<bool> {
    require_yes_or_interactive_with(options.yes, "uninstall", interactive)
        .map_err(|refusal| advise(refusal, &uninstall_command_line(&confirmed(options))))
}

pub(crate) fn uninstall(options: UninstallOptions) -> Result<()> {
    let (paths, sources) = AppPaths::discover_with_sources()?;
    let mut plan = build_uninstall_plan(&paths, &sources, &options)?;
    plan.sizes = crate::uninstall_plan::measure_plan_sizes_with_spinner(
        &plan,
        &options,
        interactive_terminal(),
    );
    print!(
        "{}",
        render_uninstall_plan(
            &plan,
            &options,
            PlanAudience::for_command(interactive_terminal())
        )
    );
    run_uninstall_plan(&plan, &options, interactive_terminal, confirm_uninstall)
}

/// Everything after the review is printed: refuse, preview, confirm, remove.
///
/// How to tell whether the terminal is interactive and how to ask are passed
/// in, so tests can prove the refusal comes before the prompt rather than only
/// before the first removal.
pub(crate) fn run_uninstall_plan(
    plan: &UninstallPlan,
    options: &UninstallOptions,
    interactive: impl FnOnce() -> bool,
    confirm: impl FnOnce() -> Result<bool>,
) -> Result<()> {
    // A refused root stops the whole command, before the prompt and before the
    // first removal: removing the rest and then failing would leave a partial
    // uninstall behind a folder that was never going to be removed. A dry run
    // fails too, so `rocm uninstall --dry-run && rocm uninstall --yes` cannot
    // read a refusal as a go-ahead; its review above already carries the advice.
    if let Some(error) = plan.refusal_error() {
        if options.dry_run {
            bail!("uninstall would be refused; see the review above");
        }
        bail!(error);
    }

    if plan_is_empty(plan) || options.dry_run {
        return Ok(());
    }

    let already_approved = approval(options, interactive)?;
    if !already_approved && !confirm()? {
        println!("uninstall cancelled");
        return Err(crate::declined());
    }

    apply_uninstall_plan(plan)?;
    println!("uninstall complete");
    Ok(())
}

/// Remove everything `plan` lists, reporting each step as it happens.
///
/// Refuses again on its own, so no caller can reach a removal with a protected
/// root in the plan, whatever it checked first.
pub(crate) fn apply_uninstall_plan(plan: &UninstallPlan) -> Result<()> {
    execute_plan(plan, &mut |line| println!("{line}"))
}

/// Carry out `plan`, handing `report` a line for each step as soon as it is
/// done, so a failure partway still leaves the user told what already changed.
///
/// A plan with a refused root is refused here before anything changes. The
/// PATH changes are undone first, so a change that cannot be undone stops
/// the uninstall before anything is removed: `rocm`, the user's settings, and
/// the record of the change are all still there to retry with. Then the
/// config, data, and cache go, while `rocm` is still there to retry a failure
/// with; then the binaries, and the record only once every change is undone,
/// and only once nothing in it still needs a later uninstall to look again
/// (a fish completion script or manual page `changed_since_review` catches is
/// left in place and keeps naming it, rewritten rather than deleted). A fish
/// completion script or manual page that cannot be removed outright is
/// reported as a warning and the rest goes on.
fn execute_plan(plan: &UninstallPlan, report: &mut dyn FnMut(String)) -> Result<()> {
    execute_plan_with(plan, report, installer_marker_owner)
}

/// [`execute_plan`] with the reading of an installer file's marker line
/// supplied, so a file that cannot be read again is testable without relying
/// on file permissions, which root ignores.
fn execute_plan_with(
    plan: &UninstallPlan,
    report: &mut dyn FnMut(String),
    read_owner: impl Fn(&Path, &[u8]) -> std::io::Result<Option<PathBuf>>,
) -> Result<()> {
    if let Some(error) = plan.refusal_error() {
        bail!(error);
    }
    // Every entry is checked once before anything changes, so one that moved
    // since the review stops the uninstall with the PATH change still in place,
    // and again right before its own removal below.
    for entry in &plan.actions {
        recheck(entry)?;
    }
    for edit in &plan.path_edits {
        match apply_path_edit(edit) {
            Ok(line) => report(line),
            Err(error) => bail!(
                "could not undo the installer's PATH change ({}): {error:#}\n\
                 Nothing else was removed, so you can fix this and run `rocm uninstall` again.",
                edit.describe()
            ),
        }
    }

    // An installer file that `changed_since_review` catches is left in place
    // below, but it is still named in the install record: the record has to
    // outlive this uninstall so a later one can look again, the same
    // principle `plan_installer_file_removals` follows for a file it could
    // not even check. Collected as `(record_kind, path)` pairs so the record
    // can be rewritten with exactly these lines, in the installer's own
    // `kind target` format, if anything survives the loop below.
    let mut still_pending_installer_files: Vec<(&'static str, PathBuf)> = Vec::new();

    let is_binary = |kind: &str| kind == "binary";
    let non_binaries = plan.actions.iter().filter(|entry| !is_binary(entry.kind));
    let binaries = plan.actions.iter().filter(|entry| is_binary(entry.kind));
    for entry in non_binaries.chain(binaries) {
        let installer_file = installer_file(entry.kind);
        // The review may have sat at a prompt, so a completion script or
        // manual page is checked again just before it goes, as it was when
        // planned: one that is no longer a regular file starting with this
        // install's marker is left in place.
        let changed = installer_file.and_then(|file| {
            match plan.installer_files_owner.as_deref() {
                Some(owner) => changed_since_review(&entry.path, file, owner, &read_owner),
                // Only planning that checked the file's marker sets the
                // owner, so without one the file was never checked.
                None => Some(
                    "no install folder was checked against its marker when the uninstall was \
                     planned"
                        .to_owned(),
                ),
            }
        });
        if let Some(why) = changed {
            report(format!(
                "warning: left {} {} in place: {why}",
                entry.kind,
                entry.path.display()
            ));
            if let Some(file) = installer_file {
                still_pending_installer_files.push((file.record_kind, entry.path.clone()));
            }
            continue;
        }
        if let Some(file) = installer_file {
            match remove_path(&entry.path) {
                Ok(()) => report(format!("removed {} {}", entry.kind, entry.path.display())),
                // Completions and the manual page are best effort when
                // installed, so one that cannot be removed does not stop the
                // uninstall either. Unlike the `changed_since_review` case
                // above, this is an outright removal failure of the file the
                // review checked, not a sign that another install owns it
                // now, so (as before) it does not keep the record around.
                Err(error) => report(format!(
                    "warning: could not remove {} {}: {error:#}\n  \
                     The uninstall went on without it; delete that file yourself {}.",
                    entry.kind,
                    entry.path.display(),
                    file.left_behind
                )),
            }
            continue;
        }
        let Some(target) = recheck(entry)? else {
            // Already gone, as for a cache folder inside a data folder removed
            // just before it: the review listed it and it is gone, so it is
            // reported like every other entry rather than left unaccounted for.
            report(format!("removed {} {}", entry.kind, entry.path.display()));
            continue;
        };
        remove_path(&target)
            .with_context(|| format!("failed to remove {}", entry.path.display()))?;
        report(format!("removed {} {}", entry.kind, entry.path.display()));
    }
    if let Some(record) = &plan.path_record {
        if still_pending_installer_files.is_empty() {
            remove_path(record)
                .with_context(|| format!("failed to remove {}", record.display()))?;
            report(format!("removed install record {}", record.display()));
        } else {
            write_installer_file_record(record, &still_pending_installer_files)
                .with_context(|| format!("failed to update {}", record.display()))?;
            report(format!(
                "kept install record {} for what was left in place above",
                record.display()
            ));
        }
    }

    if let Some(exe) = &plan.self_delete {
        report(delete_running_executable(exe)?);
    }
    Ok(())
}

/// Check `entry` again against what the review saw, and return what to
/// remove: `None` when it is already gone (for example inside a folder removed
/// earlier in the plan).
///
/// Check, then act on what was checked. The review judged where a real
/// directory resolved to when it was made; a parent swapped for a
/// symlink while the prompt was open would point the same spelling at
/// a different folder. Resolve again, refuse if it moved, and remove
/// the resolved location rather than re-walking the spelling.
fn recheck(entry: &UninstallPlanEntry) -> Result<Option<PathBuf>> {
    let target = match &entry.planned {
        PlannedAs::Unchecked => entry.path.clone(),
        PlannedAs::Dir(planned) => match rocm_core::canonicalize_for_compare(&entry.path) {
            Ok(now) if &now == planned => now,
            Ok(now) => bail!(
                "stopped before removing the {} folder {}: it now resolves to {}, not {} as \
                 the review showed. Anything reported as removed above is gone; nothing \
                 after it was touched. Check the folder and run the uninstall again.",
                entry.kind,
                entry.path.display(),
                now.display(),
                planned.display()
            ),
            // Already gone, e.g. inside a folder removed earlier in the plan.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "failed to resolve {} before removing it",
                        entry.path.display()
                    )
                });
            }
        },
        // A link or file is unlinked, never walked — unless it has turned
        // into something else since the review: a link replaced by a real
        // folder would otherwise be removed recursively, unreviewed.
        PlannedAs::Link { parent } | PlannedAs::File { parent } => {
            let was_link = matches!(entry.planned, PlannedAs::Link { .. });
            let spelled = entry_path(&entry.path);
            let now = match std::fs::symlink_metadata(&spelled) {
                Ok(now) => now,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("failed to check {} before removing it", spelled.display())
                    });
                }
            };
            let unchanged = if was_link {
                now.file_type().is_symlink()
            } else {
                now.is_file()
            };
            if !unchanged {
                bail!(
                    "stopped before removing the {} {}: it was a {} when reviewed and is \
                     not one now. Anything reported as removed above is gone; nothing after \
                     it was touched. Check it and run the uninstall again.",
                    entry.kind,
                    entry.path.display(),
                    if was_link { "symbolic link" } else { "file" }
                );
            }
            let parent_now = spelled
                .parent()
                .map(|p| {
                    if p.as_os_str().is_empty() {
                        std::path::Path::new(".")
                    } else {
                        p
                    }
                })
                .and_then(|p| rocm_core::canonicalize_for_compare(p).ok());
            if parent.is_some() && &parent_now != parent {
                bail!(
                    "stopped before removing the {} {}: the folder holding it now resolves \
                     somewhere else than the review showed. Anything reported as removed \
                     above is gone; nothing after it was touched.",
                    entry.kind,
                    entry.path.display()
                );
            }
            spelled
        }
    };
    Ok(Some(target))
}

pub(crate) const fn plan_is_empty(plan: &UninstallPlan) -> bool {
    plan.actions.is_empty()
        && plan.path_edits.is_empty()
        && plan.path_record.is_none()
        && plan.self_delete.is_none()
}

/// How many entries the review lists as removed.
pub(crate) fn removal_count(plan: &UninstallPlan) -> usize {
    plan.actions.len()
        + usize::from(plan.path_record.is_some())
        + usize::from(plan.self_delete.is_some())
}

/// Append the parts of the review only uninstall has: the install record, the
/// running executable, and the PATH changes it undoes.
pub(crate) fn render_extra_plan(output: &mut String, plan: &UninstallPlan) {
    if let Some(record) = &plan.path_record {
        let _ = writeln!(output, "  - install record: {}", record.display());
    }
    if let Some(exe) = &plan.self_delete {
        let _ = writeln!(
            output,
            "  - binary: {} (the running program; deleted as this command exits)",
            exe.display()
        );
    }
    if !plan.path_edits.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(
            output,
            "PATH changes from the installer that would be undone:"
        );
        for edit in &plan.path_edits {
            let _ = writeln!(output, "  - {}", edit.describe());
        }
    }
}

// ---------------------------------------------------------------------------
// PATH changes
// ---------------------------------------------------------------------------

/// Plan undoing the PATH change the installer made for `bin_dir`, the folder
/// whose ROCm CLI entries `removed` lists, and (on Linux) removing the fish
/// completion script and manual page it recorded writing for them.
///
/// Only a change the installer recorded (or the shell-profile block it marks as
/// its own) is undone, never a PATH line the user wrote. And it is left in place
/// when other programs live in the same folder, since they may depend on it
/// being on PATH; the record then stays too, so a later uninstall still knows.
pub(crate) fn plan_path_edits(
    plan: &mut UninstallPlan,
    bin_dir: &Path,
    removed: &[PathBuf],
    home: Option<&Path>,
) {
    let record_path = bin_dir.join(PATH_EDIT_RECORD);
    // Read as bytes: the installer writes paths as the shell spells them, and
    // a home folder need not be UTF-8.
    let record = match fs::read(&record_path) {
        Ok(record) => Some(record),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            plan.warnings.push(format!(
                "could not read {}, so the installer's PATH change is left in place: {error}",
                record_path.display()
            ));
            return;
        }
    };
    let entries = record
        .as_deref()
        .map(parse_path_edit_record)
        .unwrap_or_default();

    let mut edits = Vec::new();
    // A profile that could not be read may still hold a block, so the record
    // that names it must outlive this uninstall.
    let mut unreadable = false;
    if cfg!(windows) {
        for (kind, target) in &entries {
            if *kind == "user-path" {
                edits.push(PathEdit::UserPath {
                    dir: PathBuf::from(target),
                });
            }
        }
        let on_path = std::env::var("PATH").is_ok_and(|path| {
            rocm_core::user_path::remove_path_list_entry(&path, bin_dir).is_some()
        });
        if edits.is_empty() && on_path {
            plan.skipped.push(format!(
                "{} is on PATH, but this installation did not record adding it, so it is left in place",
                bin_dir.display()
            ));
        }
    } else {
        if plan_installer_file_removals(plan, &entries, bin_dir) {
            unreadable = true;
        }
        let mut path_exprs = profile_path_exprs(bin_dir, home);
        for (kind, target) in &entries {
            if *kind == "path-expr" && !path_exprs.contains(target) {
                path_exprs.push(target.clone());
            }
        }
        let recorded: Vec<PathBuf> = entries
            .iter()
            .filter(|(kind, _)| *kind == "profile")
            .map(|(_, target)| PathBuf::from(target))
            .collect();
        // The record names the profile of the latest install, but an earlier
        // install from another shell may have marked a different one, and
        // installs from before the record named none. The marked block is the
        // installer's own wherever it is, so look everywhere it writes one.
        let mut candidates = recorded.clone();
        for profile in home.map(legacy_profile_candidates).unwrap_or_default() {
            if !candidates.contains(&profile) {
                candidates.push(profile);
            }
        }
        for profile in candidates {
            match profile_has_block(&profile, &path_exprs) {
                Ok(true) => edits.push(PathEdit::ShellProfile {
                    profile,
                    path_exprs: path_exprs.clone(),
                }),
                Ok(false) if recorded.contains(&profile) => plan.skipped.push(format!(
                    "{} no longer has the rocm-cli PATH lines, so there is nothing to undo there",
                    profile.display()
                )),
                Ok(false) => {}
                // The installer recorded writing its block here, so it is
                // most likely still there: undoing it is attempted like any
                // other, and if the profile still cannot be read then, the
                // uninstall stops before removing anything, as for any PATH
                // change it cannot undo.
                Err(error) if recorded.contains(&profile) => {
                    plan.warnings.push(format!(
                        "could not read {}, which the installer recorded adding its PATH lines to: {error:#}\n\
                         Unless it can be read when the uninstall runs, nothing will be removed.",
                        profile.display()
                    ));
                    edits.push(PathEdit::ShellProfile {
                        profile,
                        path_exprs: path_exprs.clone(),
                    });
                }
                Err(error) => {
                    unreadable = true;
                    plan.warnings.push(format!(
                        "could not read {}, so any rocm-cli PATH lines in it are left in place: {error:#}",
                        profile.display()
                    ));
                }
            }
        }
    }

    if edits.is_empty() {
        if record.is_some() && !unreadable {
            plan.path_record = Some(record_path);
        }
        return;
    }
    match other_entries(bin_dir, removed) {
        Ok(others) if others.is_empty() => {
            plan.path_edits = edits;
            if record.is_some() && !unreadable {
                plan.path_record = Some(record_path);
            }
        }
        Ok(others) => {
            let kept_record = if record.is_some() {
                format!(
                    "; its record {} stays with it, so a later uninstall can still undo it",
                    record_path.display()
                )
            } else {
                String::new()
            };
            plan.skipped.push(format!(
                "PATH change left in place: {} also holds {}, which may rely on it being on PATH{kept_record}",
                bin_dir.display(),
                others.join(", ")
            ));
        }
        Err(error) => plan.warnings.push(format!(
            "could not list {} to see whether other programs rely on it being on PATH, so the \
             installer's PATH change is left in place: {error}",
            bin_dir.display()
        )),
    }
}

/// The plan entry kind for a fish completion script `install.sh` wrote. A
/// failure to remove one is a warning, not a stop: the installer treats
/// completions as best effort, so uninstall does too.
pub(crate) const SHELL_COMPLETIONS_KIND: &str = "shell completions";

/// The plan entry kind for the manual page `install.sh` wrote. Best effort, as
/// for completions.
pub(crate) const MANUAL_PAGE_KIND: &str = "manual page";

/// The first line of the fish completion script `install.sh` writes, followed
/// by the folder it installed into. Kept in step with `FISH_COMPLETIONS_MARKER`
/// in `install.sh`, which a test below checks.
const FISH_COMPLETIONS_MARKER: &[u8] = b"# rocm-cli fish completions for ";

/// The first line of the manual page `install.sh` writes, a roff comment
/// followed by the folder it installed into. Kept in step with
/// `MAN_PAGE_MARKER` in `install.sh`, which a test below checks.
const MAN_PAGE_MARKER: &[u8] = b".\\\" rocm-cli manual page for ";

/// A file `install.sh` writes outside the install folder for the binaries in
/// it, and records in [`PATH_EDIT_RECORD`] so uninstall can remove it.
struct InstallerFile {
    /// The kind of its line in the record.
    record_kind: &'static str,
    /// The kind of its entry in the plan.
    plan_kind: &'static str,
    /// What the review calls it.
    noun: &'static str,
    /// The folder name and file name its recorded path must end in.
    parent: &'static str,
    file_name: &'static str,
    /// Its first line, before the install folder.
    marker: &'static [u8],
    /// Why to delete it by hand when it cannot be removed.
    left_behind: &'static str,
}

const INSTALLER_FILES: [InstallerFile; 2] = [
    InstallerFile {
        record_kind: "completions",
        plan_kind: SHELL_COMPLETIONS_KIND,
        noun: "fish completions",
        parent: "completions",
        file_name: "rocm.fish",
        marker: FISH_COMPLETIONS_MARKER,
        left_behind: "so fish stops completing rocm",
    },
    InstallerFile {
        record_kind: "man",
        plan_kind: MANUAL_PAGE_KIND,
        noun: "manual page",
        parent: "man1",
        file_name: "rocm.1",
        marker: MAN_PAGE_MARKER,
        left_behind: "so `man rocm` stops showing a page for a rocm that is gone",
    },
];

/// The installer file whose plan entries are of `plan_kind`, if any.
fn installer_file(plan_kind: &str) -> Option<&'static InstallerFile> {
    INSTALLER_FILES
        .iter()
        .find(|file| file.plan_kind == plan_kind)
}

/// Plan removing the files outside the install folder that `install.sh`
/// recorded writing for its binaries: the fish completion script and the
/// manual page.
///
/// They only describe the binaries being removed, so they go with them even
/// when the PATH change stays for other programs in the folder. Each is one
/// fixed path that the user, or another install folder, may have written
/// since, so a file is removed only when it is still a regular file whose
/// first line is the installer's marker naming `bin_dir`. Any other file the
/// record names is left in place, and the review says why.
///
/// Returns whether a file could not be checked, in which case the record has
/// to outlive this uninstall so a later one can look again.
fn plan_installer_file_removals(
    plan: &mut UninstallPlan,
    entries: &[(&str, OsString)],
    bin_dir: &Path,
) -> bool {
    plan_installer_file_removals_with(plan, entries, bin_dir, installer_marker_owner)
}

/// [`plan_installer_file_removals`] with the reading of a file's marker line
/// supplied, so a file that cannot be read is testable without relying on
/// file permissions, which root ignores.
fn plan_installer_file_removals_with(
    plan: &mut UninstallPlan,
    entries: &[(&str, OsString)],
    bin_dir: &Path,
    read_owner: impl Fn(&Path, &[u8]) -> std::io::Result<Option<PathBuf>>,
) -> bool {
    let mut unchecked = false;
    for (kind, target) in entries {
        let Some(file) = INSTALLER_FILES
            .iter()
            .find(|file| file.record_kind == *kind)
        else {
            continue;
        };
        let noun = file.noun;
        let path = PathBuf::from(target);
        if !is_recorded_installer_path(&path, file) {
            plan.skipped.push(format!(
                "the install record names {} as {noun}, which is not an absolute path ending \
                 in {}/{} without `..`, so it is left in place",
                path.display(),
                file.parent,
                file.file_name
            ));
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            // Already gone: nothing to remove or to say.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                plan.warnings.push(format!(
                    "could not look at {} to check that the installer wrote it, so it is left \
                     in place: {error}",
                    path.display()
                ));
                unchecked = true;
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            plan.skipped.push(format!(
                "{noun} {} left in place: it is a link, and the installer writes a file",
                path.display()
            ));
            continue;
        }
        if !meta.is_file() {
            plan.skipped.push(format!(
                "{noun} {} left in place: it is not a regular file, and the installer writes \
                 a file",
                path.display()
            ));
            continue;
        }
        match read_owner(&path, file.marker) {
            Ok(Some(owner)) if same_folder(&owner, bin_dir) => {
                plan.installer_files_owner = Some(bin_dir.to_path_buf());
                plan.actions.push(UninstallPlanEntry {
                    kind: file.plan_kind,
                    path,
                    // Re-checked by its own rule in `execute_plan`.
                    planned: PlannedAs::Unchecked,
                });
            }
            Ok(Some(owner)) => plan.skipped.push(format!(
                "{noun} {} left in place: the rocm-cli install in {} wrote it, not this one \
                 in {}",
                path.display(),
                owner.display(),
                bin_dir.display()
            )),
            Ok(None) => plan.skipped.push(format!(
                "{noun} {} left in place: it does not start with the rocm-cli installer's \
                 marker, so the installer did not write it",
                path.display()
            )),
            Err(error) => {
                plan.warnings.push(format!(
                    "could not read {} to check that the installer wrote it, so it is left in \
                     place; delete it yourself if you no longer want it: {error}",
                    path.display()
                ));
                unchecked = true;
            }
        }
    }
    unchecked
}

/// Why the installer file planned at `path` is no longer the one the review
/// listed, if it is not: it became a link or a folder, or a regular file whose
/// first line, read with `read_owner`, is not `file`'s marker naming `owner`,
/// the folder it named when planned, or cannot be read. A path that is gone,
/// or that cannot be looked at, is still the planned one: the removal that
/// follows then reports that itself.
fn changed_since_review(
    path: &Path,
    file: &InstallerFile,
    owner: &Path,
    read_owner: impl Fn(&Path, &[u8]) -> std::io::Result<Option<PathBuf>>,
) -> Option<String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => {
            Some("it is no longer the regular file that was reviewed".to_owned())
        }
        Ok(_) => match read_owner(path, file.marker) {
            Ok(Some(found)) if same_folder(&found, owner) => None,
            Ok(_) => Some(format!(
                "it no longer starts with the marker of the rocm-cli install in {}, so it is \
                 not the file that was reviewed",
                owner.display()
            )),
            Err(error) => Some(format!(
                "it could not be read again to check that it is the file that was reviewed: \
                 {error}"
            )),
        },
        Err(_) => None,
    }
}

/// Whether a record line names a path `install.sh` writes for `file`:
/// absolute, with no `..`, and ending in its folder and file name
/// (`completions/rocm.fish`, `man1/rocm.1`). The record sits in a
/// user-writable folder, so a line naming anything else is not one the
/// installer wrote.
fn is_recorded_installer_path(path: &Path, file: &InstallerFile) -> bool {
    path.is_absolute()
        && !path
            .components()
            .any(|part| part == std::path::Component::ParentDir)
        && path.file_name().is_some_and(|name| name == file.file_name)
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == file.parent)
}

/// The install folder named by `marker` on the first line of `path`, or
/// `None` when that line is not the installer's marker.
fn installer_marker_owner(path: &Path, marker: &[u8]) -> std::io::Result<Option<PathBuf>> {
    use std::io::{BufRead as _, BufReader};
    let mut first = Vec::new();
    BufReader::new(fs::File::open(path)?).read_until(b'\n', &mut first)?;
    let line = first.strip_suffix(b"\n").unwrap_or(&first);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    Ok(line
        .strip_prefix(marker)
        .filter(|dir| !dir.is_empty())
        .map(|dir| PathBuf::from(os_string_from_bytes(dir))))
}

/// Whether `a` and `b` name the same folder, as spelled or with links
/// resolved: the installer names the folder as `$HOME` spelled it, while the
/// running binary reports it resolved.
fn same_folder(a: &Path, b: &Path) -> bool {
    a == b
        || matches!(
            (fs::canonicalize(a), fs::canonicalize(b)),
            (Ok(a), Ok(b)) if a == b
        )
}

/// Rewrite the install record at `path` to hold only `entries`: one
/// `kind target` line per installer file still left in place, in the same
/// format [`parse_path_edit_record`] reads. Used only when something an
/// uninstall planned to remove survived the run (`changed_since_review`
/// caught it), so the record has to outlive this uninstall for a later one
/// to find it again; a record with nothing left in it is removed outright by
/// the caller instead of being rewritten empty.
fn write_installer_file_record(
    path: &Path,
    entries: &[(&'static str, PathBuf)],
) -> std::io::Result<()> {
    let mut bytes = Vec::new();
    for (kind, target) in entries {
        bytes.extend_from_slice(kind.as_bytes());
        bytes.push(b' ');
        bytes.extend_from_slice(&path_to_bytes(target));
        bytes.push(b'\n');
    }
    fs::write(path, bytes)
}

#[cfg(unix)]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt as _;
    path.as_os_str().as_bytes().to_vec()
}

/// `install.ps1` writes the record as UTF-8; mirrors [`os_string_from_bytes`].
#[cfg(not(unix))]
fn path_to_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().into_owned().into_bytes()
}

/// The `kind target` lines of a PATH-edit record. A target is kept as the
/// bytes the installer wrote, so a path that is not UTF-8 still names its file.
fn parse_path_edit_record(record: &[u8]) -> Vec<(&str, OsString)> {
    record
        .split(|byte| *byte == b'\n')
        .filter_map(|line| {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            let space = line.iter().position(|byte| *byte == b' ')?;
            let (kind, target) = (&line[..space], &line[space + 1..]);
            let kind = std::str::from_utf8(kind).ok()?;
            (!target.trim_ascii().is_empty()).then(|| (kind, os_string_from_bytes(target)))
        })
        .collect()
}

#[cfg(unix)]
fn os_string_from_bytes(bytes: &[u8]) -> OsString {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;
    OsStr::from_bytes(bytes).to_owned()
}

/// `install.ps1` writes the record as UTF-8.
#[cfg(not(unix))]
fn os_string_from_bytes(bytes: &[u8]) -> OsString {
    OsString::from(String::from_utf8_lossy(bytes).into_owned())
}

/// How `install.sh` may have spelled `bin_dir` in the block: `$HOME/...` when it
/// is under the home directory, and always the literal path. Each is tried as
/// given and with links resolved, since the running binary reports its folder
/// resolved while the installer wrote it as the user's `$HOME` named it.
fn profile_path_exprs(bin_dir: &Path, home: Option<&Path>) -> Vec<OsString> {
    let resolve = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut bins = vec![bin_dir.to_path_buf()];
    let resolved_bin = resolve(bin_dir);
    if resolved_bin != bin_dir {
        bins.push(resolved_bin);
    }
    let mut homes: Vec<PathBuf> = home.map(Path::to_path_buf).into_iter().collect();
    if let Some(home) = home {
        let resolved_home = resolve(home);
        if resolved_home != home {
            homes.push(resolved_home);
        }
    }

    let mut exprs = Vec::new();
    let mut push = |expr: OsString| {
        if !exprs.contains(&expr) {
            exprs.push(expr);
        }
    };
    for bin in &bins {
        push(bin.as_os_str().to_owned());
        for home in &homes {
            if bin == home {
                push(OsString::from("$HOME"));
            } else if let Ok(relative) = bin.strip_prefix(home) {
                let mut expr = OsString::from("$HOME/");
                expr.push(relative.as_os_str());
                push(expr);
            }
        }
    }
    exprs
}

/// Every profile `install.sh` can pick, by shell, under `home`.
fn legacy_profile_candidates(home: &Path) -> Vec<PathBuf> {
    vec![
        home.join(".bashrc"),
        home.join(".zshrc"),
        home.join(".config").join("fish").join("config.fish"),
        home.join(".kshrc"),
        home.join(".profile"),
    ]
}

/// Whether `profile` holds the installer's block for one of `path_exprs`. A
/// profile that does not exist has none; one that cannot be read is an error,
/// not an absence.
fn profile_has_block(profile: &Path, path_exprs: &[OsString]) -> Result<bool> {
    match fs::read(profile) {
        Ok(bytes) => Ok(remove_profile_block_bytes(&bytes, path_exprs).is_some()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// `text` without the installer's marked PATH block for one of `path_exprs`, or
/// `None` when it has none.
///
/// A block naming a different folder belongs to another install and stays. The
/// blank line the installer writes in front of the block goes with it, so the
/// profile reads back as it did before the install. Works on bytes: a profile
/// is not required to be UTF-8, and every byte outside the block is kept.
fn remove_profile_block_bytes(text: &[u8], path_exprs: &[OsString]) -> Option<Vec<u8>> {
    let lines: Vec<&[u8]> = text.split_inclusive(|byte| *byte == b'\n').collect();
    let contains = |haystack: &[u8], needle: &[u8]| {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    };
    // The block quotes the folder the way `install.sh`'s
    // `escape_for_double_quotes` does.
    let needles: Vec<[Vec<u8>; 2]> = path_exprs
        .iter()
        .map(|expr| {
            let mut escaped = Vec::new();
            for byte in expr.as_encoded_bytes() {
                if matches!(byte, b'\\' | b'"') {
                    escaped.push(b'\\');
                }
                escaped.push(*byte);
            }
            let quoted = [&b"\""[..], &escaped, b"\""].concat();
            let listed = [&b"\""[..], &escaped, b":"].concat();
            [quoted, listed]
        })
        .collect();
    let names_dir = |body: &[u8]| {
        needles
            .iter()
            .flatten()
            .any(|needle| contains(body, needle))
    };
    let mut kept: Vec<&[u8]> = Vec::with_capacity(lines.len());
    let mut removed = false;
    let mut index = 0;
    while index < lines.len() {
        if lines[index].trim_ascii_end() == PROFILE_BLOCK_START.as_bytes() {
            let end = (index + 1..lines.len()).find(|&candidate| {
                lines[candidate].trim_ascii_end() == PROFILE_BLOCK_END.as_bytes()
            });
            if let Some(end) = end
                && names_dir(&lines[index + 1..end].concat())
            {
                if kept.last().is_some_and(|line| line.trim_ascii().is_empty()) {
                    kept.pop();
                }
                removed = true;
                index = end + 1;
                continue;
            }
        }
        kept.push(lines[index]);
        index += 1;
    }
    removed.then(|| kept.concat())
}

/// [`remove_profile_block_bytes`] for text, so tests read naturally.
#[cfg(test)]
fn remove_profile_block(text: &str, path_exprs: &[OsString]) -> Option<String> {
    remove_profile_block_bytes(text.as_bytes(), path_exprs)
        .map(|bytes| String::from_utf8(bytes).expect("removing whole lines keeps UTF-8"))
}

/// Names of entries in `bin_dir` that are not ROCm CLI's and are not being
/// removed: anything there that PATH may still be serving.
///
/// A folder or entry that cannot be read is an error, not an absence: the
/// caller then keeps the PATH change, since a program it cannot see may still
/// rely on it. A name that is not UTF-8 is not ROCm CLI's, so it counts.
fn other_entries(bin_dir: &Path, removed: &[PathBuf]) -> std::io::Result<Vec<String>> {
    let mut others = Vec::new();
    for entry in fs::read_dir(bin_dir)? {
        let entry = entry?;
        if removed.contains(&entry.path()) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_rocm_install_entry_name(&name) {
            others.push(name);
        }
    }
    others.sort();
    Ok(others)
}

fn apply_path_edit(edit: &PathEdit) -> Result<String> {
    match edit {
        PathEdit::ShellProfile {
            profile,
            path_exprs,
        } => {
            let text = fs::read(profile)
                .with_context(|| format!("failed to read {}", profile.display()))?;
            let Some(updated) = remove_profile_block_bytes(&text, path_exprs) else {
                return Ok(format!(
                    "{} no longer had the rocm-cli PATH lines",
                    profile.display()
                ));
            };
            // A profile kept as a link (a dotfiles manager's, say) is edited
            // where it lives, so the link stays a link.
            let target = fs::canonicalize(profile)
                .with_context(|| format!("failed to resolve {}", profile.display()))?;
            write_replacing(&target, &updated)?;
            Ok(format!(
                "removed the rocm-cli PATH lines from {}; new terminals will not have them",
                profile.display()
            ))
        }
        PathEdit::UserPath { dir } => remove_user_path(dir),
    }
}

#[cfg(windows)]
fn remove_user_path(dir: &Path) -> Result<String> {
    Ok(if rocm_core::user_path::remove_user_path_entry(dir)? {
        format!(
            "removed {} from your user PATH; new terminals will not have it",
            dir.display()
        )
    } else {
        format!("{} was no longer on your user PATH", dir.display())
    })
}

#[cfg(not(windows))]
fn remove_user_path(dir: &Path) -> Result<String> {
    // Only planned on Windows; see `plan_path_edits`.
    bail!("{} is a Windows user PATH entry", dir.display())
}

/// Replace `path`'s contents in one step, keeping its permissions, so an
/// interrupted write never leaves a truncated shell profile behind.
///
/// The replacement is written beside `path` as `<name>.rocm-uninstall.tmp`. It
/// never has wider permissions than `path`, even while it is being written, so
/// a profile only its owner can read never briefly becomes readable to others.
fn write_replacing(path: &Path, contents: &[u8]) -> Result<()> {
    let file_name = path
        .file_name()
        .with_context(|| format!("{} has no file name", path.display()))?;
    let mut temp_name = file_name.to_owned();
    temp_name.push(".rocm-uninstall.tmp");
    let temp = path.with_file_name(temp_name);
    let permissions = fs::metadata(path)
        .with_context(|| format!("failed to read the permissions of {}", path.display()))?
        .permissions();
    // A file at that name is one an interrupted uninstall left; anything else
    // stays, and fails the write below.
    if fs::symlink_metadata(&temp).is_ok_and(|metadata| !metadata.is_dir()) {
        let _ = fs::remove_file(&temp);
    }
    let mut file = create_replacement(&temp, &permissions)
        .with_context(|| format!("failed to create {}", temp.display()))?;
    let result = file
        .write_all(contents)
        .and_then(|()| file.sync_all())
        .and_then(|()| {
            drop(file);
            // The umask may have taken bits off at creation; put them back.
            fs::set_permissions(&temp, permissions)
        })
        .and_then(|()| fs::rename(&temp, path));
    if let Err(error) = result {
        let _ = fs::remove_file(&temp);
        return Err(error).with_context(|| format!("failed to replace {}", path.display()));
    }
    Ok(())
}

/// Create `temp` as a new file (never through a link left at that name) that
/// is no more readable than `permissions` allow.
fn create_replacement(temp: &Path, permissions: &fs::Permissions) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        options.mode(permissions.mode() & 0o777);
    }
    #[cfg(not(unix))]
    let _ = permissions;
    options.open(temp)
}

// ---------------------------------------------------------------------------
// The running executable
// ---------------------------------------------------------------------------

/// Delete `exe`, the program running this command. Windows will not unlink a
/// running image, so `self_replace` moves it out of the install folder (into
/// the temp folder, or failing that, beside itself under a hidden name) and
/// deletes it once this process exits.
#[cfg(windows)]
fn delete_running_executable(exe: &Path) -> Result<String> {
    self_replace::self_delete_at(exe)
        .with_context(|| format!("failed to remove the running program {}", exe.display()))?;
    Ok(if exe.exists() {
        format!("removed binary {} as this command exits", exe.display())
    } else {
        format!("removed binary {}", exe.display())
    })
}

/// Only Windows plans one; elsewhere the running binary is unlinked like any
/// other file.
#[cfg(not(windows))]
fn delete_running_executable(exe: &Path) -> Result<String> {
    remove_path(exe)?;
    Ok(format!("removed binary {}", exe.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_help_and_the_python_skip_notice_name_the_same_commands() {
        // The help's claim that a binary in a Python environment is left in place
        // is proved by scenario `uninstall-26` (the notice and no planned binary);
        // this pins that help and notice name the same removal commands, which
        // `python_install::skip_notice` is the source of.
        let notice = crate::python_install::skip_notice(Path::new("venv/bin/rocm"));
        for command in [
            "pip uninstall rocm-cli",
            "pipx uninstall rocm-cli",
            "uv tool uninstall rocm-cli",
        ] {
            assert!(
                UNINSTALL_AFTER_HELP.contains(command),
                "help lacks {command}"
            );
            assert!(notice.contains(command), "notice lacks {command}");
        }
    }

    /// A fresh directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Result<Self> {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rocm-uninstall-{label}-{}-{unique}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir)?;
            Ok(Self(dir))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn exprs() -> Vec<OsString> {
        profile_path_exprs(
            Path::new("/home/me/.local/bin"),
            Some(Path::new("/home/me")),
        )
    }

    fn os(texts: &[&str]) -> Vec<OsString> {
        texts.iter().map(OsString::from).collect()
    }

    /// Run `plan`, collecting the lines it reports, including those reported
    /// before a failure.
    #[cfg(unix)]
    fn run(plan: &UninstallPlan) -> (Vec<String>, Result<()>) {
        let mut lines = Vec::new();
        let result = execute_plan(plan, &mut |line| lines.push(line));
        (lines, result)
    }

    const POSIX_BLOCK: &str = "\n# >>> rocm-cli path >>>\ncase \":$PATH:\" in\n  *:\"$HOME/.local/bin\":*) ;;\n  *) export PATH=\"$HOME/.local/bin:$PATH\" ;;\nesac\n# <<< rocm-cli path <<<\n";

    #[test]
    fn profile_exprs_cover_the_literal_and_home_relative_forms() {
        assert_eq!(exprs(), os(&["/home/me/.local/bin", "$HOME/.local/bin"]));
        assert_eq!(
            profile_path_exprs(Path::new("/home/me"), Some(Path::new("/home/me"))),
            os(&["/home/me", "$HOME"])
        );
        assert_eq!(
            profile_path_exprs(Path::new("/opt/rocm-cli"), Some(Path::new("/home/me"))),
            os(&["/opt/rocm-cli"])
        );
    }

    #[test]
    fn removing_the_block_restores_the_profile_as_it_was() {
        let before = "alias ll='ls -l'\nexport EDITOR=vim\n";
        let after_install = format!("{before}{POSIX_BLOCK}");
        assert_eq!(
            remove_profile_block(&after_install, &exprs()).as_deref(),
            Some(before)
        );
    }

    #[test]
    fn a_block_in_a_profile_the_installer_created_leaves_it_empty() {
        assert_eq!(
            remove_profile_block(POSIX_BLOCK, &exprs()).as_deref(),
            Some("")
        );
    }

    #[test]
    fn the_fish_block_and_the_literal_path_form_are_removed() {
        let profile = "set -gx EDITOR vim\n\n# >>> rocm-cli path >>>\nif not contains -- \"/home/me/.local/bin\" $PATH\n    set -gx PATH \"/home/me/.local/bin\" $PATH\nend\n# <<< rocm-cli path <<<\n";
        assert_eq!(
            remove_profile_block(profile, &exprs()).as_deref(),
            Some("set -gx EDITOR vim\n")
        );
    }

    #[test]
    fn crlf_profiles_are_handled() {
        let profile = POSIX_BLOCK.replace('\n', "\r\n");
        let profile = format!("export A=1\r\n{profile}export B=2\r\n");
        assert_eq!(
            remove_profile_block(&profile, &exprs()).as_deref(),
            Some("export A=1\r\nexport B=2\r\n")
        );
    }

    #[test]
    fn a_users_own_path_line_is_never_touched() {
        let profile = "export PATH=\"$HOME/.local/bin:$PATH\"\n";
        assert_eq!(remove_profile_block(profile, &exprs()), None);
    }

    #[test]
    fn a_block_for_another_install_folder_stays() {
        let other = POSIX_BLOCK.replace("$HOME/.local/bin", "/opt/other/bin");
        assert_eq!(remove_profile_block(&other, &exprs()), None);
    }

    #[test]
    fn an_unterminated_block_is_left_alone() {
        let profile = "# >>> rocm-cli path >>>\nexport PATH=\"$HOME/.local/bin:$PATH\"\n";
        assert_eq!(remove_profile_block(profile, &exprs()), None);
    }

    #[test]
    fn the_record_parses_each_kind_and_skips_blank_or_malformed_lines() {
        let record = b"profile /home/me/my profile/.bashrc\r\n\nuser-path C:\\Users\\me\\.local\\bin\ngarbage\nprofile \n";
        assert_eq!(
            parse_path_edit_record(record),
            vec![
                ("profile", OsString::from("/home/me/my profile/.bashrc")),
                ("user-path", OsString::from("C:\\Users\\me\\.local\\bin")),
            ]
        );
    }

    #[test]
    fn other_entries_ignore_rocm_cli_files_and_what_is_being_removed() -> Result<()> {
        let dir = Scratch::new("others")?;
        for name in ["rocm", "rocmd", PATH_EDIT_RECORD, "uv", "notes.txt"] {
            fs::write(dir.path().join(name), "")?;
        }
        let removed = vec![dir.path().join("notes.txt")];
        assert_eq!(other_entries(dir.path(), &removed)?, vec!["uv".to_owned()]);
        Ok(())
    }

    /// A folder that cannot be listed may hold programs that rely on it being
    /// on PATH, so it is an error the caller keeps the change for.
    #[test]
    fn a_folder_that_cannot_be_listed_is_an_error_not_an_empty_one() -> Result<()> {
        let dir = Scratch::new("unlistable")?;
        let not_a_folder = dir.path().join("rocm");
        fs::write(&not_a_folder, "")?;
        assert!(other_entries(&not_a_folder, &[]).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_program_whose_name_is_not_utf8_still_counts_as_another_program() -> Result<()> {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;
        let dir = Scratch::new("non-utf8-other")?;
        fs::write(dir.path().join("rocm"), "")?;
        fs::write(dir.path().join(OsStr::from_bytes(b"tool-\xff")), "")?;
        assert_eq!(
            other_entries(dir.path(), &[dir.path().join("rocm")])?,
            vec!["tool-\u{fffd}".to_owned()]
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn the_replacement_profile_is_never_more_readable_than_the_original() -> Result<()> {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = Scratch::new("replacement-mode")?;
        let temp = dir.path().join("profile.rocm-uninstall.tmp");
        // Created here at 0600 whatever the umask (which only ever takes bits
        // away), rather than at the umask default and narrowed afterwards.
        let file = create_replacement(&temp, &fs::Permissions::from_mode(0o600))?;
        assert_eq!(file.metadata()?.permissions().mode() & 0o777, 0o600);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_replacement_left_by_an_interrupted_uninstall_does_not_block_the_next() -> Result<()> {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = Scratch::new("stale-replacement")?;
        let profile = dir.path().join("profile");
        fs::write(&profile, "old\n")?;
        fs::set_permissions(&profile, fs::Permissions::from_mode(0o600))?;
        fs::write(dir.path().join("profile.rocm-uninstall.tmp"), "partial")?;
        write_replacing(&profile, b"new\n")?;
        assert_eq!(fs::read_to_string(&profile)?, "new\n");
        assert_eq!(fs::metadata(&profile)?.permissions().mode() & 0o777, 0o600);
        assert!(!dir.path().join("profile.rocm-uninstall.tmp").exists());
        Ok(())
    }

    /// Pins only the review's wording. The behavior each line promises is
    /// proven end to end: the running exe by
    /// `@id:lifecycle-windows-installed-binary-smoke`, the PATH undo by
    /// `@id:lifecycle-linux-uninstall-full-purge` and
    /// `@id:lifecycle-windows-uninstall-restores-user-path`.
    #[test]
    fn the_review_lists_the_record_the_running_exe_and_the_path_changes() {
        let plan = UninstallPlan {
            path_edits: vec![PathEdit::ShellProfile {
                profile: PathBuf::from("/home/me/.bashrc"),
                path_exprs: Vec::new(),
            }],
            path_record: Some(PathBuf::from("/opt/bin/.rocm-cli-path-edit")),
            self_delete: Some(PathBuf::from("/opt/bin/rocm.exe")),
            ..UninstallPlan::default()
        };
        let output =
            render_uninstall_plan(&plan, &UninstallOptions::default(), PlanAudience::Captured);
        for expected in [
            "2 item(s) would be removed:",
            "  - install record: /opt/bin/.rocm-cli-path-edit",
            "  - binary: /opt/bin/rocm.exe (the running program; deleted as this command exits)",
            "PATH changes from the installer that would be undone:\n  - shell profile: the rocm-cli PATH lines in /home/me/.bashrc",
        ] {
            assert!(
                output.contains(expected),
                "missing {expected:?} in:\n{output}"
            );
        }
        assert!(!plan_is_empty(&plan));
        assert!(plan_is_empty(&UninstallPlan::default()));
    }

    #[cfg(unix)]
    mod plan {
        use super::*;

        struct Layout {
            _root: Scratch,
            home: PathBuf,
            bin: PathBuf,
            removed: Vec<PathBuf>,
        }

        fn layout() -> Result<Layout> {
            let root = Scratch::new("plan")?;
            let home = root.path().join("home");
            let bin = home.join(".local").join("bin");
            fs::create_dir_all(&bin)?;
            let mut removed = Vec::new();
            for name in ["rocm", "rocmd"] {
                let path = bin.join(name);
                fs::write(&path, "")?;
                removed.push(path);
            }
            Ok(Layout {
                _root: root,
                home,
                bin,
                removed,
            })
        }

        fn record(layout: &Layout, lines: &str) -> Result<PathBuf> {
            let path = layout.bin.join(PATH_EDIT_RECORD);
            fs::write(&path, lines)?;
            Ok(path)
        }

        fn plan_for(layout: &Layout) -> UninstallPlan {
            let mut plan = UninstallPlan::default();
            plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
            plan
        }

        fn profiles(plan: &UninstallPlan) -> Vec<PathBuf> {
            plan.path_edits
                .iter()
                .filter_map(|edit| match edit {
                    PathEdit::ShellProfile { profile, .. } => Some(profile.clone()),
                    PathEdit::UserPath { .. } => None,
                })
                .collect()
        }

        /// A plan that removes `layout`'s binaries after undoing `plan`'s PATH
        /// changes, as `build_uninstall_plan` lays it out.
        fn with_binaries(layout: &Layout, mut plan: UninstallPlan) -> UninstallPlan {
            plan.actions = layout
                .removed
                .iter()
                .map(|path| crate::uninstall_plan::UninstallPlanEntry {
                    kind: "binary",
                    path: path.clone(),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                })
                .collect();
            plan
        }

        /// `plan` also removing a config folder holding the user's settings,
        /// as a plain `rocm uninstall` does.
        fn with_config(
            layout: &Layout,
            mut plan: UninstallPlan,
        ) -> Result<(UninstallPlan, PathBuf)> {
            let config = layout.home.join("config");
            fs::create_dir_all(&config)?;
            fs::write(config.join("config.json"), "{}")?;
            plan.actions.insert(
                0,
                crate::uninstall_plan::UninstallPlanEntry {
                    kind: "config",
                    path: config.clone(),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                },
            );
            Ok((plan, config))
        }

        /// The check made again right before each removal treats an entry
        /// that is already gone as removed (`recheck`'s `NotFound` arm), so a
        /// planned folder an earlier step removed with its parent — the cache
        /// folder inside the data folder, when only the data folder is set —
        /// neither stops the uninstall as unresolvable nor goes unreported.
        #[test]
        fn an_entry_removed_with_an_earlier_one_is_still_reported() -> Result<()> {
            let layout = layout()?;
            let data = layout.home.join(".rocm").join("data");
            let cache = data.join("cache");
            fs::create_dir_all(&cache)?;
            let dir = |kind, path: &Path| -> Result<crate::uninstall_plan::UninstallPlanEntry> {
                Ok(crate::uninstall_plan::UninstallPlanEntry {
                    kind,
                    path: path.to_path_buf(),
                    planned: PlannedAs::Dir(rocm_core::canonicalize_for_compare(path)?),
                })
            };
            let plan = UninstallPlan {
                actions: vec![dir("data", &data)?, dir("cache", &cache)?],
                ..UninstallPlan::default()
            };

            let (lines, result) = run(&plan);
            result?;
            assert_eq!(
                lines,
                vec![
                    format!("removed data {}", data.display()),
                    format!("removed cache {}", cache.display()),
                ]
            );
            assert!(!data.exists());
            Ok(())
        }

        /// A refused root stops the uninstall before the installer's PATH
        /// change is undone, not only before the first removal: "nothing was
        /// removed" covers the shell profile too.
        #[test]
        fn a_refused_plan_leaves_the_path_change_in_place() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            let contents = format!("export A=1\n{POSIX_BLOCK}");
            fs::write(&profile, &contents)?;
            let record = record(&layout, &format!("profile {}\n", profile.display()))?;
            let mut plan = with_binaries(&layout, plan_for(&layout));
            assert!(!plan.path_edits.is_empty(), "{plan:?}");
            // A fish completion script the installer wrote, planned for
            // removal: the refusal keeps it too, despite its softer rule.
            let fish = layout.home.join("completions").join("rocm.fish");
            fs::create_dir_all(fish.parent().expect("parent"))?;
            fs::write(&fish, "# rocm-cli fish completions for x\n")?;
            plan.actions.insert(
                0,
                crate::uninstall_plan::UninstallPlanEntry {
                    kind: SHELL_COMPLETIONS_KIND,
                    path: fish.clone(),
                    planned: PlannedAs::Unchecked,
                },
            );
            plan.refused.push(crate::uninstall_plan::RefusedRoot {
                kind: "data",
                path: layout.home.clone(),
                resolved: None,
                real: None,
                why: rocm_core::ProtectedLocation::Home,
                source: rocm_core::AppPathSource::Default,
            });

            let (lines, result) = run(&plan);
            let error = format!("{:#}", result.expect_err("a refused plan must fail"));
            assert!(error.contains("nothing was removed"), "{error}");
            assert!(lines.is_empty(), "nothing may be reported: {lines:?}");
            assert_eq!(fs::read_to_string(&profile)?, contents);
            assert!(record.exists() && layout.removed.iter().all(|path| path.exists()));
            assert!(
                fish.is_file(),
                "a refused plan removed the fish completions"
            );
            Ok(())
        }

        /// A binary that is no longer what the review saw stops the uninstall
        /// before anything changes, PATH change included: the entries are all
        /// checked once before the first step, with the resolver the plan was
        /// built with.
        #[test]
        fn a_binary_that_became_a_folder_stops_before_the_path_change() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            let contents = format!("export A=1\n{POSIX_BLOCK}");
            fs::write(&profile, &contents)?;
            record(&layout, &format!("profile {}\n", profile.display()))?;
            let mut plan = UninstallPlan::default();
            crate::uninstall_plan::plan_installed_binaries(
                &mut plan,
                &UninstallOptions::default(),
                || Ok(layout.removed[0].clone()),
                Some(&layout.home),
                &rocm_core::canonicalize_for_compare,
            )?;
            assert!(!plan.path_edits.is_empty(), "{plan:?}");
            let swapped = &layout.removed[1];
            fs::remove_file(swapped)?;
            fs::create_dir(swapped)?;
            fs::write(swapped.join("keep.txt"), "user data")?;

            let (lines, result) = run(&plan);
            let error = format!("{:#}", result.expect_err("a changed binary must stop"));
            assert!(
                error.contains("stopped before removing the binary"),
                "{error}"
            );
            assert!(lines.is_empty(), "nothing may be reported: {lines:?}");
            assert_eq!(fs::read_to_string(&profile)?, contents);
            assert!(swapped.join("keep.txt").is_file() && layout.removed[0].is_file());
            Ok(())
        }

        #[test]
        fn a_recorded_profile_block_is_undone_and_the_record_goes_last() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join("my-profile");
            fs::write(&profile, format!("export A=1\n{POSIX_BLOCK}"))?;
            let record = record(&layout, &format!("profile {}\n", profile.display()))?;
            let plan = plan_for(&layout);
            assert_eq!(profiles(&plan), vec![profile.clone()], "{plan:?}");
            assert_eq!(plan.path_record.as_ref(), Some(&record));

            let (lines, result) = run(&with_binaries(&layout, plan));
            result?;
            assert_eq!(fs::read_to_string(&profile)?, "export A=1\n");
            assert!(!record.exists() && !layout.removed[0].exists());
            let undo = lines
                .iter()
                .position(|line| line.starts_with("removed the rocm-cli PATH lines"));
            let binary = lines
                .iter()
                .position(|line| line.starts_with("removed binary"));
            assert!(undo < binary, "the PATH change is undone first: {lines:?}");
            Ok(())
        }

        #[test]
        fn a_path_change_that_cannot_be_undone_stops_before_the_binaries_go() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            let contents = format!("export A=1\n{POSIX_BLOCK}");
            fs::write(&profile, &contents)?;
            let page = man_page(&layout)?;
            let record = record(
                &layout,
                &format!("profile {}\nman {}\n", profile.display(), page.display()),
            )?;
            // The edit writes its replacement beside the profile first; a folder
            // in that spot makes the write fail even for root.
            fs::create_dir(layout.home.join(".bashrc.rocm-uninstall.tmp"))?;
            // `with_binaries` replaces the actions, so the edits, and the
            // recorded page with them, are planned after it.
            let planned = || {
                let mut plan = with_binaries(&layout, UninstallPlan::default());
                plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
                with_config(&layout, plan)
            };
            let (plan, config) = planned()?;
            assert_eq!(man_actions(&plan), vec![page.clone()], "{plan:?}");

            let (lines, result) = run(&plan);
            let message = format!("{:#}", result.expect_err("the PATH undo fails"));
            // The message claims nothing else went; the state below proves it.
            assert!(
                message.contains("could not undo the installer's PATH change")
                    && message.contains("Nothing else was removed")
                    && message.contains("`rocm uninstall` again"),
                "{message}"
            );
            assert!(lines.is_empty(), "nothing was reported removed: {lines:?}");
            assert_eq!(fs::read_to_string(&profile)?, contents);
            assert!(layout.removed.iter().all(|path| path.exists()));
            assert!(config.join("config.json").exists(), "the settings stay");
            assert!(page.exists(), "the manual page stays");
            assert!(record.exists(), "the record stays for the retry");

            // And the retry the message names does clear it.
            fs::remove_dir(layout.home.join(".bashrc.rocm-uninstall.tmp"))?;
            let (plan, _) = planned()?;
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&profile)?, "export A=1\n");
            assert!(!config.exists() && !record.exists() && !page.exists());
            Ok(())
        }

        /// A step that fails after the PATH undo must not hide what was
        /// already done: each line is reported as its step finishes.
        #[test]
        fn a_failure_after_the_path_undo_still_reports_what_was_done() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, format!("export A=1\n{POSIX_BLOCK}"))?;
            let (mut plan, config) =
                with_config(&layout, with_binaries(&layout, plan_for(&layout)))?;
            // A name too long for any filesystem fails to remove, even for root.
            plan.actions
                .push(crate::uninstall_plan::UninstallPlanEntry {
                    kind: "binary",
                    path: layout.bin.join("x".repeat(300)),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                });

            let (lines, result) = run(&plan);
            assert!(result.is_err(), "the last removal fails: {lines:?}");
            // Each reported line matches what really happened.
            assert_eq!(fs::read_to_string(&profile)?, "export A=1\n");
            assert!(!config.exists() && !layout.removed[0].exists());
            for expected in [
                format!("removed the rocm-cli PATH lines from {}", profile.display()),
                format!("removed config {}", config.display()),
                format!("removed binary {}", layout.removed[0].display()),
            ] {
                assert!(
                    lines.iter().any(|line| line.starts_with(&expected)),
                    "missing {expected:?} in {lines:?}"
                );
            }
            Ok(())
        }

        #[test]
        fn without_a_record_the_marked_block_in_a_known_profile_is_found() -> Result<()> {
            let layout = layout()?;
            fs::write(layout.home.join(".bashrc"), POSIX_BLOCK)?;
            fs::write(
                layout.home.join(".zshrc"),
                "export PATH=\"$HOME/.local/bin:$PATH\"\n",
            )?;
            let plan = plan_for(&layout);
            assert_eq!(profiles(&plan), vec![layout.home.join(".bashrc")]);
            assert_eq!(plan.path_record, None);
            Ok(())
        }

        #[test]
        fn a_block_from_an_earlier_install_in_another_shell_is_also_undone() -> Result<()> {
            let layout = layout()?;
            fs::write(layout.home.join(".bashrc"), POSIX_BLOCK)?;
            fs::write(layout.home.join(".zshrc"), POSIX_BLOCK)?;
            record(
                &layout,
                &format!("profile {}\n", layout.home.join(".zshrc").display()),
            )?;
            let plan = plan_for(&layout);
            assert_eq!(
                profiles(&plan),
                vec![layout.home.join(".zshrc"), layout.home.join(".bashrc")]
            );
            Ok(())
        }

        #[test]
        fn another_program_in_the_folder_keeps_the_change_and_its_record() -> Result<()> {
            let layout = layout()?;
            fs::write(layout.home.join(".bashrc"), POSIX_BLOCK)?;
            record(
                &layout,
                &format!("profile {}\n", layout.home.join(".bashrc").display()),
            )?;
            fs::write(layout.bin.join("uv"), "")?;
            let plan = plan_for(&layout);
            assert!(plan.path_edits.is_empty(), "{plan:?}");
            assert_eq!(plan.path_record, None, "the record stays with the change");
            let record = layout.bin.join(PATH_EDIT_RECORD);
            assert!(
                plan.skipped
                    .iter()
                    .any(|note| note.starts_with("PATH change left in place")
                        && note.contains("uv")
                        && note.contains(&format!("its record {} stays", record.display()))),
                "{plan:?}"
            );
            Ok(())
        }

        #[test]
        fn a_recorded_profile_without_the_block_is_reported_not_edited() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, "export A=1\n")?;
            let record = record(&layout, &format!("profile {}\n", profile.display()))?;
            let plan = plan_for(&layout);
            assert!(plan.path_edits.is_empty());
            assert!(
                plan.skipped
                    .iter()
                    .any(|note| note.contains("nothing to undo"))
            );
            assert_eq!(plan.path_record, Some(record), "a spent record goes");
            Ok(())
        }

        /// A profile the installer recorded writing to most likely still holds
        /// its block, so one that cannot be read stops the uninstall like any
        /// change that cannot be undone: before anything is removed.
        #[test]
        fn a_recorded_profile_that_cannot_be_read_stops_before_anything_goes() -> Result<()> {
            let layout = layout()?;
            // A folder where the profile should be cannot be read as one, even
            // by root.
            let profile = layout.home.join("my-profile");
            fs::create_dir(&profile)?;
            let record = record(&layout, &format!("profile {}\n", profile.display()))?;
            let plan = plan_for(&layout);
            assert_eq!(profiles(&plan), vec![profile], "{plan:?}");
            assert!(
                plan.warnings
                    .iter()
                    .any(|note| note.starts_with("could not read")
                        && note.contains("my-profile")
                        && note.contains("nothing will be removed")),
                "{plan:?}"
            );

            let (plan, config) = with_config(&layout, with_binaries(&layout, plan))?;
            let message = format!("{:#}", run(&plan).1.expect_err("the profile is unreadable"));
            assert!(message.contains("could not undo"), "{message}");
            assert!(layout.removed.iter().all(|path| path.exists()));
            assert!(config.exists() && record.exists());
            Ok(())
        }

        /// A profile only scanned for, not recorded, may not hold a block at
        /// all, so one that cannot be read is reported and does not stop the
        /// uninstall.
        #[test]
        fn an_unrecorded_profile_that_cannot_be_read_is_a_warning_not_an_absence() -> Result<()> {
            let layout = layout()?;
            fs::create_dir(layout.home.join(".bashrc"))?;
            let plan = plan_for(&layout);
            assert!(plan.path_edits.is_empty(), "{plan:?}");
            assert!(
                plan.warnings
                    .iter()
                    .any(|note| note.starts_with("could not read")
                        && note.contains(".bashrc")
                        && note.contains("left in place")),
                "{plan:?}"
            );
            Ok(())
        }

        #[test]
        fn a_record_naming_a_profile_that_is_not_utf8_is_still_followed() -> Result<()> {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt as _;
            let layout = layout()?;
            let profile = layout.home.join(OsStr::from_bytes(b"caf\xe9-profile"));
            fs::write(&profile, format!("export A=1\n{POSIX_BLOCK}"))?;
            let mut record_bytes = b"profile ".to_vec();
            record_bytes.extend_from_slice(profile.as_os_str().as_bytes());
            record_bytes.push(b'\n');
            fs::write(layout.bin.join(PATH_EDIT_RECORD), record_bytes)?;
            let plan = plan_for(&layout);
            assert!(plan.warnings.is_empty(), "{plan:?}");
            assert_eq!(profiles(&plan), vec![profile.clone()]);
            apply_path_edit(&plan.path_edits[0])?;
            assert_eq!(fs::read(&profile)?, b"export A=1\n");
            Ok(())
        }

        #[test]
        fn an_install_folder_whose_path_is_not_utf8_is_still_found() -> Result<()> {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt as _;
            let layout = layout()?;
            // Outside the home folder, so the block spells it literally.
            let bin = layout.home.with_file_name(OsStr::from_bytes(b"bin-\xff"));
            fs::create_dir_all(&bin)?;
            let mut block = b"\n# >>> rocm-cli path >>>\ncase \":$PATH:\" in\n  *:\"".to_vec();
            block.extend_from_slice(bin.as_os_str().as_bytes());
            block.extend_from_slice(b"\":*) ;;\nesac\n# <<< rocm-cli path <<<\n");
            fs::write(layout.home.join(".bashrc"), &block)?;
            let mut plan = UninstallPlan::default();
            plan_path_edits(&mut plan, &bin, &[], Some(&layout.home));
            assert_eq!(
                profiles(&plan),
                vec![layout.home.join(".bashrc")],
                "{plan:?}"
            );
            Ok(())
        }

        #[test]
        fn a_profile_that_is_not_utf8_is_still_edited_byte_for_byte() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            let before = b"# caf\xe9 latin-1\nexport A=1\n".to_vec();
            let mut installed = before.clone();
            installed.extend_from_slice(POSIX_BLOCK.as_bytes());
            fs::write(&profile, &installed)?;
            fs::write(layout.home.join(".zshrc"), b"# \xff not ours\n")?;
            let plan = plan_for(&layout);
            assert!(plan.warnings.is_empty(), "{plan:?}");
            assert_eq!(profiles(&plan), vec![profile.clone()]);
            apply_path_edit(&plan.path_edits[0])?;
            assert_eq!(fs::read(&profile)?, before);
            Ok(())
        }

        #[test]
        fn a_block_written_through_a_linked_home_is_still_found() -> Result<()> {
            let layout = layout()?;
            // The installer saw HOME as a link; the binary reports its folder
            // resolved, under the real home.
            let link = layout.home.with_file_name("home-link");
            std::os::unix::fs::symlink(&layout.home, &link)?;
            fs::write(layout.home.join(".bashrc"), POSIX_BLOCK)?;
            let mut plan = UninstallPlan::default();
            plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&link));
            assert_eq!(profiles(&plan), vec![link.join(".bashrc")], "{plan:?}");
            Ok(())
        }

        #[test]
        fn a_recorded_spelling_is_matched_even_when_no_derived_one_is() -> Result<()> {
            let layout = layout()?;
            let block = POSIX_BLOCK.replace("$HOME/.local/bin", "/elsewhere/bin/");
            fs::write(layout.home.join(".bashrc"), &block)?;
            record(&layout, "path-expr /elsewhere/bin/\n")?;
            assert_eq!(
                profiles(&plan_for(&layout)),
                vec![layout.home.join(".bashrc")]
            );
            Ok(())
        }

        /// `--keep-binaries` keeps the installer's PATH change, its fish
        /// completions, its manual page, and its record with the binaries, and
        /// says so. Run against an installed folder that holds all of them, so
        /// the same plan without the flag would remove them.
        #[test]
        fn keeping_the_binaries_keeps_the_path_change_and_says_so() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, POSIX_BLOCK)?;
            let completions = fish_completions(&layout)?;
            let page = man_page(&layout)?;
            let record = record(
                &layout,
                &format!(
                    "profile {}\ncompletions {}\nman {}\n",
                    profile.display(),
                    completions.display(),
                    page.display()
                ),
            )?;
            let plan_with = |keep_binaries| -> Result<UninstallPlan> {
                let mut plan = UninstallPlan::default();
                let options = UninstallOptions {
                    keep_binaries,
                    ..UninstallOptions::default()
                };
                crate::uninstall_plan::plan_installed_binaries(
                    &mut plan,
                    &options,
                    || Ok(layout.removed[0].clone()),
                    Some(&layout.home),
                    &rocm_core::canonicalize_for_compare,
                )?;
                Ok(plan)
            };

            let plan = plan_with(false)?;
            assert_eq!(profiles(&plan), vec![profile.clone()], "{plan:?}");
            assert_eq!(plan.path_record.as_ref(), Some(&record));
            assert_eq!(
                completion_actions(&plan),
                vec![completions.clone()],
                "{plan:?}"
            );
            assert_eq!(man_actions(&plan), vec![page.clone()], "{plan:?}");

            let plan = plan_with(true)?;
            assert!(
                plan.actions.is_empty() && plan.path_edits.is_empty(),
                "{plan:?}"
            );
            assert_eq!(plan.path_record, None, "{plan:?}");
            assert!(
                plan.skipped
                    .iter()
                    .any(|note| note.contains("--keep-binaries")
                        && note.contains(
                            "any PATH change, fish completions and manual page the installer \
                             made stay too"
                        )),
                "{plan:?}"
            );
            // Carrying the plan out leaves the change, the completions, the
            // manual page, their record, and the binaries where they are.
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&profile)?, POSIX_BLOCK);
            assert!(record.exists() && layout.removed.iter().all(|path| path.exists()));
            assert!(
                completions.exists(),
                "the completions stay with the binaries"
            );
            assert!(page.exists(), "the manual page stays with the binaries");
            Ok(())
        }

        #[test]
        fn a_linked_profile_is_edited_where_it_lives_and_stays_a_link() -> Result<()> {
            use std::os::unix::fs::PermissionsExt as _;
            let layout = layout()?;
            let dotfiles = layout.home.join("dotfiles");
            fs::create_dir(&dotfiles)?;
            let real = dotfiles.join("bashrc");
            fs::write(&real, format!("export A=1\n{POSIX_BLOCK}"))?;
            fs::set_permissions(&real, fs::Permissions::from_mode(0o640))?;
            let profile = layout.home.join(".bashrc");
            std::os::unix::fs::symlink(&real, &profile)?;
            let plan = plan_for(&layout);
            let line = apply_path_edit(&plan.path_edits[0])?;
            assert!(
                line.starts_with("removed the rocm-cli PATH lines"),
                "{line}"
            );
            assert!(fs::symlink_metadata(&profile)?.is_symlink());
            assert_eq!(fs::read_to_string(&real)?, "export A=1\n");
            assert_eq!(fs::metadata(&real)?.permissions().mode() & 0o777, 0o640);
            Ok(())
        }

        /// The fish completion script `install.sh` writes for the install in
        /// `bin`: its marker line naming that folder, then the script.
        fn marked_script(bin: &Path) -> String {
            format!(
                "{}{}\ncomplete -c rocm\n",
                String::from_utf8_lossy(FISH_COMPLETIONS_MARKER),
                bin.display()
            )
        }

        /// Write `contents` to `path`, creating its folder.
        fn write_script(path: &Path, contents: &str) -> Result<()> {
            fs::create_dir_all(path.parent().expect("has a folder"))?;
            fs::write(path, contents)?;
            Ok(())
        }

        /// Where `install.sh` writes fish completions under `layout`'s home,
        /// written there as it writes them.
        fn fish_completions(layout: &Layout) -> Result<PathBuf> {
            let path = layout
                .home
                .join(".config")
                .join("fish")
                .join("completions")
                .join("rocm.fish");
            write_script(&path, &marked_script(&layout.bin))?;
            Ok(path)
        }

        fn completion_actions(plan: &UninstallPlan) -> Vec<PathBuf> {
            plan.actions
                .iter()
                .filter(|entry| entry.kind == SHELL_COMPLETIONS_KIND)
                .map(|entry| entry.path.clone())
                .collect()
        }

        /// The plan for `layout` with its binaries, after checking that planning
        /// itself chose no completion script to remove. `with_binaries` replaces
        /// the plan's actions, so asserting on the result alone could not fail.
        fn binaries_with_completions_planned_for_none(layout: &Layout) -> UninstallPlan {
            let planned = plan_for(layout);
            assert_eq!(
                completion_actions(&planned),
                Vec::<PathBuf>::new(),
                "{planned:?}"
            );
            with_binaries(layout, planned)
        }

        fn completions_record(layout: &Layout, completions: &Path) -> Result<PathBuf> {
            record(layout, &format!("completions {}\n", completions.display()))
        }

        #[test]
        fn recorded_fish_completions_are_removed_with_the_binaries() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, format!("export A=1\n{POSIX_BLOCK}"))?;
            let completions = fish_completions(&layout)?;
            let record = record(
                &layout,
                &format!(
                    "profile {}\ncompletions {}\n",
                    profile.display(),
                    completions.display()
                ),
            )?;
            let mut plan = with_binaries(&layout, UninstallPlan::default());
            plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
            assert_eq!(
                completion_actions(&plan),
                vec![completions.clone()],
                "{plan:?}"
            );

            let (lines, result) = run(&plan);
            result?;
            assert!(!completions.exists(), "the completion script is gone");
            assert!(
                completions.parent().is_some_and(Path::exists),
                "only the script goes, not the user's completions folder"
            );
            assert!(!record.exists() && !layout.removed[0].exists());
            assert!(
                lines
                    .iter()
                    .any(|line| line
                        == &format!("removed shell completions {}", completions.display())),
                "{lines:?}"
            );
            Ok(())
        }

        #[test]
        fn fish_completions_go_even_when_the_path_change_stays_for_other_programs() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, POSIX_BLOCK)?;
            fs::write(layout.bin.join("uv"), "")?;
            let completions = fish_completions(&layout)?;
            record(
                &layout,
                &format!(
                    "profile {}\ncompletions {}\n",
                    profile.display(),
                    completions.display()
                ),
            )?;
            let plan = plan_for(&layout);
            assert!(plan.path_edits.is_empty(), "{plan:?}");
            assert_eq!(completion_actions(&plan), vec![completions], "{plan:?}");
            Ok(())
        }

        #[test]
        fn the_manual_page_goes_even_when_the_path_change_stays_for_other_programs() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, POSIX_BLOCK)?;
            fs::write(layout.bin.join("uv"), "")?;
            let page = man_page(&layout)?;
            record(
                &layout,
                &format!("profile {}\nman {}\n", profile.display(), page.display()),
            )?;
            let plan = plan_for(&layout);
            assert!(plan.path_edits.is_empty(), "{plan:?}");
            assert_eq!(man_actions(&plan), vec![page], "{plan:?}");
            Ok(())
        }

        /// Every file below carries this install's marker, so what stops each
        /// one is the check on the recorded path or on the kind of file.
        #[test]
        fn a_completions_line_naming_another_file_is_not_trusted() -> Result<()> {
            let layout = layout()?;
            let marked = marked_script(&layout.bin);
            let elsewhere = layout.home.join("completions").join("other.fish");
            write_script(&elsewhere, &marked)?;
            let folder = layout
                .home
                .join("dir")
                .join("completions")
                .join("rocm.fish");
            fs::create_dir_all(folder.join("keep"))?;
            let not_completions = layout.home.join("notcompletions").join("rocm.fish");
            write_script(&not_completions, &marked)?;
            // `..` that lands on a real `completions/rocm.fish` file.
            let dotted = layout
                .home
                .join("x")
                .join("completions")
                .join("..")
                .join("completions")
                .join("rocm.fish");
            write_script(
                &layout.home.join("x").join("completions").join("rocm.fish"),
                &marked,
            )?;
            let missing = layout
                .home
                .join("gone")
                .join("completions")
                .join("rocm.fish");
            // A line of another kind naming a real script this install wrote.
            let other_kind = fish_completions(&layout)?;
            record(
                &layout,
                &format!(
                    "completions {}\ncompletions {}\ncompletions {}\ncompletions {}\n\
                     completions {}\nprofile {}\npath-expr {}\n",
                    elsewhere.display(),
                    folder.display(),
                    missing.display(),
                    not_completions.display(),
                    dotted.display(),
                    other_kind.display(),
                    other_kind.display()
                ),
            )?;
            let plan = plan_for(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            // Each refused line is named in the review, except the missing
            // file, which is simply gone.
            for refused in [&elsewhere, &not_completions, &dotted] {
                assert!(
                    plan.skipped.iter().any(|note| note.starts_with(&format!(
                        "the install record names {} as fish completions",
                        refused.display()
                    ))),
                    "{plan:?}"
                );
            }
            assert!(
                plan.skipped.iter().any(|note| note
                    == &format!(
                        "fish completions {} left in place: it is not a regular file, and the \
                         installer writes a file",
                        folder.display()
                    )),
                "{plan:?}"
            );
            assert!(
                !plan
                    .skipped
                    .iter()
                    .chain(&plan.warnings)
                    .any(|note| note.contains(&missing.display().to_string())),
                "{plan:?}"
            );
            run(&plan).1?;
            assert!(other_kind.exists(), "a line of another kind removed it");
            assert!(folder.join("keep").exists(), "a folder was removed");
            Ok(())
        }

        /// A relative path cannot be tried against the filesystem without
        /// depending on the test's working folder, so the check is pinned
        /// directly.
        #[test]
        fn only_an_absolute_path_to_an_installer_file_is_the_installers() {
            let fish = &INSTALLER_FILES[0];
            assert!(is_recorded_installer_path(
                Path::new("/home/me/.config/fish/completions/rocm.fish"),
                fish
            ));
            for path in [
                ".config/fish/completions/rocm.fish",
                "completions/rocm.fish",
                "/home/me/.config/fish/completions/../completions/rocm.fish",
                "/home/me/.config/fish/completions/other.fish",
                "/home/me/.config/fish/rocm.fish",
            ] {
                assert!(!is_recorded_installer_path(Path::new(path), fish), "{path}");
            }
            let man = &INSTALLER_FILES[1];
            assert!(is_recorded_installer_path(
                Path::new("/home/me/.local/share/man/man1/rocm.1"),
                man
            ));
            for path in [
                ".local/share/man/man1/rocm.1",
                "/home/me/.local/share/man/man1/../man1/rocm.1",
                "/home/me/.local/share/man/man1/rocm.fish",
                "/home/me/.local/share/man/man8/rocm.1",
                "/home/me/.config/fish/completions/rocm.fish",
            ] {
                assert!(!is_recorded_installer_path(Path::new(path), man), "{path}");
            }
        }

        /// A script the installer did not write, such as one the user made
        /// with `rocm completions fish > ...`, stays, and the review shown
        /// before the uninstall runs says so.
        #[test]
        fn unmarked_fish_completions_are_left_in_place_and_the_review_says_so() -> Result<()> {
            let layout = layout()?;
            let completions = fish_completions(&layout)?;
            fs::write(&completions, "complete -c rocm\n")?;
            completions_record(&layout, &completions)?;
            let plan = binaries_with_completions_planned_for_none(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");

            let review =
                render_uninstall_plan(&plan, &UninstallOptions::default(), PlanAudience::Captured);
            let note = format!(
                "  - fish completions {} left in place: it does not start with the rocm-cli \
                 installer's marker, so the installer did not write it",
                completions.display()
            );
            assert!(review.contains(&format!("Left alone:\n{note}")), "{review}");
            let (lines, result) = run(&plan);
            result?;
            assert_eq!(fs::read_to_string(&completions)?, "complete -c rocm\n");
            assert!(!layout.removed[0].exists(), "the binaries still go");
            assert!(
                !lines.iter().any(|line| line.contains("rocm.fish")),
                "{lines:?}"
            );
            Ok(())
        }

        /// `rocm.fish` is one path for every install folder, so the one that
        /// wrote it last owns it: uninstalling another leaves it.
        #[test]
        fn fish_completions_another_install_folder_wrote_are_left_in_place() -> Result<()> {
            let layout = layout()?;
            let other_bin = layout.home.join("opt").join("rocm").join("bin");
            fs::create_dir_all(&other_bin)?;
            let completions = fish_completions(&layout)?;
            fs::write(&completions, marked_script(&other_bin))?;
            completions_record(&layout, &completions)?;
            let plan = binaries_with_completions_planned_for_none(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            let review =
                render_uninstall_plan(&plan, &UninstallOptions::default(), PlanAudience::Captured);
            assert!(
                review.contains(&format!(
                    "fish completions {} left in place: the rocm-cli install in {} wrote it, \
                     not this one in {}",
                    completions.display(),
                    other_bin.display(),
                    layout.bin.display()
                )),
                "{review}"
            );
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&completions)?, marked_script(&other_bin));
            Ok(())
        }

        /// A script that cannot be checked is left in place with a warning, and
        /// the install record stays so a later uninstall can look again.
        #[test]
        fn fish_completions_that_cannot_be_checked_are_left_and_keep_the_record() -> Result<()> {
            let layout = layout()?;
            // A file where a folder is needed: looking at the path fails with
            // something other than "not found", even for root.
            let blocker = layout.home.join("afile");
            fs::write(&blocker, "")?;
            let script = blocker.join("completions").join("rocm.fish");
            let record = completions_record(&layout, &script)?;
            let plan = binaries_with_completions_planned_for_none(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            assert!(
                plan.warnings.iter().any(|note| note.starts_with(&format!(
                    "could not look at {} to check that the installer wrote it, so it is left \
                     in place: ",
                    script.display()
                ))),
                "{plan:?}"
            );
            assert_eq!(
                plan.path_record, None,
                "the record must outlive this uninstall"
            );
            run(&plan).1?;
            assert!(record.exists(), "the record stays for a later uninstall");
            Ok(())
        }

        /// The same for a script whose first line cannot be read, which no file
        /// permission can stage for root, so the reader is supplied.
        #[test]
        fn a_marker_that_cannot_be_read_is_a_warning_and_the_script_stays() -> Result<()> {
            let layout = layout()?;
            let script = fish_completions(&layout)?;
            let entries = vec![("completions", script.clone().into_os_string())];
            let mut plan = UninstallPlan::default();
            let unchecked =
                plan_installer_file_removals_with(&mut plan, &entries, &layout.bin, |_, _| {
                    Err(std::io::Error::other("no access"))
                });
            assert!(unchecked, "{plan:?}");
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            assert_eq!(
                plan.warnings,
                vec![format!(
                    "could not read {} to check that the installer wrote it, so it is left in \
                     place; delete it yourself if you no longer want it: no access",
                    script.display()
                )]
            );
            assert!(script.exists());
            Ok(())
        }

        /// The installer names the folder as `$HOME` spells it, while the
        /// running binary reports it with links resolved.
        #[test]
        fn a_marker_naming_this_folder_through_a_link_still_counts() -> Result<()> {
            let layout = layout()?;
            let linked_bin = layout.home.join("linked-bin");
            std::os::unix::fs::symlink(&layout.bin, &linked_bin)?;
            let completions = fish_completions(&layout)?;
            fs::write(&completions, marked_script(&linked_bin))?;
            completions_record(&layout, &completions)?;
            let plan = plan_for(&layout);
            assert_eq!(completion_actions(&plan), vec![completions], "{plan:?}");
            Ok(())
        }

        #[test]
        fn linked_fish_completions_are_left_in_place() -> Result<()> {
            let layout = layout()?;
            let target = layout.home.join("dotfiles").join("rocm.fish");
            write_script(&target, &marked_script(&layout.bin))?;
            let dir = layout.home.join(".config").join("fish").join("completions");
            fs::create_dir_all(&dir)?;
            let link = dir.join("rocm.fish");
            std::os::unix::fs::symlink(&target, &link)?;
            completions_record(&layout, &link)?;
            let plan = binaries_with_completions_planned_for_none(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            assert!(
                plan.skipped.iter().any(|note| note
                    == &format!(
                        "fish completions {} left in place: it is a link, and the installer \
                         writes a file",
                        link.display()
                    )),
                "{plan:?}"
            );
            run(&plan).1?;
            assert!(fs::symlink_metadata(&link)?.is_symlink(), "the link stays");
            assert!(target.exists(), "what the link points at stays");
            Ok(())
        }

        /// The review may sit at a prompt: a script swapped for a folder before
        /// the removal runs is left alone, with a warning, and the rest goes on.
        /// The install record must survive too: deleting the whole record just
        /// because this one entry changed would make a later `rocm uninstall`
        /// forget the script was ever recorded at all, even once the folder in
        /// its place is cleared away by hand.
        #[test]
        fn a_completions_script_swapped_for_a_folder_after_the_review_is_left_alone() -> Result<()>
        {
            let layout = layout()?;
            let script = fish_completions(&layout)?;
            let record = completions_record(&layout, &script)?;
            let plan = plan_for(&layout);
            assert_eq!(completion_actions(&plan), vec![script.clone()], "{plan:?}");
            assert_eq!(plan.path_record.as_deref(), Some(record.as_path()));
            fs::remove_file(&script)?;
            fs::create_dir_all(script.join("precious"))?;

            let (lines, result) = run(&plan);
            result?;
            assert!(script.join("precious").exists(), "the folder was removed");
            assert!(
                lines.iter().any(|line| line
                    == &format!(
                        "warning: left shell completions {} in place: it is no longer the \
                         regular file that was reviewed",
                        script.display()
                    )),
                "{lines:?}"
            );
            assert!(
                record.exists(),
                "the whole record must not be deleted just because one entry changed"
            );
            assert_eq!(
                fs::read_to_string(&record)?,
                format!("completions {}\n", script.display()),
                "the record must still name the completions script left in place"
            );
            Ok(())
        }

        /// The installer treats completions as best effort, so a script that
        /// cannot be removed is a warning: the binaries and the record still
        /// go, and the uninstall reports success.
        #[test]
        fn fish_completions_that_cannot_be_removed_are_a_warning_and_the_rest_goes_on() -> Result<()>
        {
            let layout = layout()?;
            let record = record(&layout, "")?;
            let mut plan = with_binaries(&layout, plan_for(&layout));
            plan.path_record = Some(record.clone());
            // As planning sets it for an installer file it checked.
            plan.installer_files_owner = Some(layout.bin.clone());
            // A name too long for any filesystem fails to remove, even for root.
            let stuck = layout.home.join("x".repeat(300));
            plan.actions.insert(
                0,
                crate::uninstall_plan::UninstallPlanEntry {
                    kind: SHELL_COMPLETIONS_KIND,
                    path: stuck.clone(),
                    planned: PlannedAs::Unchecked,
                },
            );

            let (lines, result) = run(&plan);
            result?;
            let warning = format!(
                "warning: could not remove shell completions {}: ",
                stuck.display()
            );
            assert!(
                lines.iter().any(|line| line.starts_with(&warning)
                    && line.contains("The uninstall went on without it")),
                "{lines:?}"
            );
            assert!(layout.removed.iter().all(|path| !path.exists()));
            assert!(!record.exists(), "the record still goes last");
            Ok(())
        }

        /// The manual page `install.sh` writes for the install in `bin`: its
        /// marker line naming that folder, then the page.
        fn marked_page(bin: &Path) -> String {
            format!(
                "{}{}\n.TH ROCM 1\n",
                String::from_utf8_lossy(MAN_PAGE_MARKER),
                bin.display()
            )
        }

        /// Where `install.sh` writes the manual page under `layout`'s home,
        /// written there as it writes it.
        fn man_page(layout: &Layout) -> Result<PathBuf> {
            let path = layout
                .home
                .join(".local")
                .join("share")
                .join("man")
                .join("man1")
                .join("rocm.1");
            write_script(&path, &marked_page(&layout.bin))?;
            Ok(path)
        }

        fn man_actions(plan: &UninstallPlan) -> Vec<PathBuf> {
            plan.actions
                .iter()
                .filter(|entry| entry.kind == MANUAL_PAGE_KIND)
                .map(|entry| entry.path.clone())
                .collect()
        }

        fn man_record(layout: &Layout, page: &Path) -> Result<PathBuf> {
            record(layout, &format!("man {}\n", page.display()))
        }

        /// The plan for `layout` with its binaries, after checking that planning
        /// itself chose no manual page to remove.
        fn binaries_with_man_planned_for_none(layout: &Layout) -> UninstallPlan {
            let planned = plan_for(layout);
            assert_eq!(man_actions(&planned), Vec::<PathBuf>::new(), "{planned:?}");
            with_binaries(layout, planned)
        }

        #[test]
        fn a_recorded_manual_page_is_removed_with_the_binaries() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            let record = man_record(&layout, &page)?;
            let mut plan = with_binaries(&layout, UninstallPlan::default());
            plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
            assert_eq!(man_actions(&plan), vec![page.clone()], "{plan:?}");

            let (lines, result) = run(&plan);
            result?;
            assert!(!page.exists(), "the manual page is gone");
            assert!(
                page.parent().is_some_and(Path::exists),
                "only the page goes, not the user's man1 folder"
            );
            assert!(!record.exists() && !layout.removed[0].exists());
            assert!(
                lines
                    .iter()
                    .any(|line| line == &format!("removed manual page {}", page.display())),
                "{lines:?}"
            );
            Ok(())
        }

        /// A page the installer did not write stays, and the review says why.
        #[test]
        fn a_manual_page_without_the_marker_is_left_in_place_and_the_review_says_so() -> Result<()>
        {
            let layout = layout()?;
            let page = man_page(&layout)?;
            fs::write(&page, ".TH ROCM 1\n")?;
            man_record(&layout, &page)?;
            let plan = binaries_with_man_planned_for_none(&layout);
            assert!(
                plan.skipped.iter().any(|note| note
                    == &format!(
                        "manual page {} left in place: it does not start with the rocm-cli \
                         installer's marker, so the installer did not write it",
                        page.display()
                    )),
                "{plan:?}"
            );
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&page)?, ".TH ROCM 1\n");
            Ok(())
        }

        /// A fish completion script's marker does not pass for the manual
        /// page's.
        #[test]
        fn a_manual_page_carrying_the_completions_marker_is_not_the_installers() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            fs::write(&page, marked_script(&layout.bin))?;
            man_record(&layout, &page)?;
            let plan = binaries_with_man_planned_for_none(&layout);
            run(&plan).1?;
            assert!(page.exists());
            Ok(())
        }

        #[test]
        fn a_manual_page_another_install_folder_wrote_is_left_in_place() -> Result<()> {
            let layout = layout()?;
            let other_bin = layout.home.join("other-bin");
            fs::create_dir_all(&other_bin)?;
            let page = man_page(&layout)?;
            fs::write(&page, marked_page(&other_bin))?;
            man_record(&layout, &page)?;
            let plan = binaries_with_man_planned_for_none(&layout);
            assert!(
                plan.skipped.iter().any(|note| note
                    == &format!(
                        "manual page {} left in place: the rocm-cli install in {} wrote it, \
                         not this one in {}",
                        page.display(),
                        other_bin.display(),
                        layout.bin.display()
                    )),
                "{plan:?}"
            );
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&page)?, marked_page(&other_bin));
            Ok(())
        }

        #[test]
        fn a_linked_manual_page_is_left_in_place() -> Result<()> {
            let layout = layout()?;
            let target = layout.home.join("dotfiles").join("rocm.1");
            write_script(&target, &marked_page(&layout.bin))?;
            let page = man_page(&layout)?;
            fs::remove_file(&page)?;
            std::os::unix::fs::symlink(&target, &page)?;
            man_record(&layout, &page)?;
            let plan = binaries_with_man_planned_for_none(&layout);
            assert!(
                plan.skipped.iter().any(|note| note
                    == &format!(
                        "manual page {} left in place: it is a link, and the installer writes \
                         a file",
                        page.display()
                    )),
                "{plan:?}"
            );
            run(&plan).1?;
            assert!(fs::symlink_metadata(&page)?.is_symlink(), "the link stays");
            assert!(target.exists(), "what the link points at stays");
            Ok(())
        }

        /// Every page below carries this install's marker, so what stops each
        /// one is the check on the recorded path.
        #[test]
        fn a_man_line_naming_another_file_is_not_trusted() -> Result<()> {
            let layout = layout()?;
            let marked = marked_page(&layout.bin);
            let other_name = layout.home.join("man1").join("other.1");
            write_script(&other_name, &marked)?;
            let other_section = layout.home.join("man8").join("rocm.1");
            write_script(&other_section, &marked)?;
            let dotted = layout
                .home
                .join("man1")
                .join("..")
                .join("man1")
                .join("rocm.1");
            write_script(&layout.home.join("man1").join("rocm.1"), &marked)?;
            record(
                &layout,
                &format!(
                    "man {}\nman {}\nman {}\n",
                    other_name.display(),
                    other_section.display(),
                    dotted.display()
                ),
            )?;
            let plan = binaries_with_man_planned_for_none(&layout);
            for refused in [&other_name, &other_section, &dotted] {
                assert!(
                    plan.skipped.iter().any(|note| note
                        == &format!(
                            "the install record names {} as manual page, which is not an \
                             absolute path ending in man1/rocm.1 without `..`, so it is left \
                             in place",
                            refused.display()
                        )),
                    "{refused:?}: {plan:?}"
                );
            }
            run(&plan).1?;
            assert!(other_name.exists() && other_section.exists());
            assert!(layout.home.join("man1").join("rocm.1").exists());
            Ok(())
        }

        /// A page that cannot be checked is left in place with a warning, and
        /// the install record stays so a later uninstall can look again.
        #[test]
        fn a_manual_page_that_cannot_be_checked_is_left_and_keeps_the_record() -> Result<()> {
            let layout = layout()?;
            let blocker = layout.home.join("afile");
            fs::write(&blocker, "")?;
            let page = blocker.join("man1").join("rocm.1");
            let record = man_record(&layout, &page)?;
            let plan = binaries_with_man_planned_for_none(&layout);
            assert!(
                plan.warnings.iter().any(|note| note.starts_with(&format!(
                    "could not look at {} to check that the installer wrote it, so it is left \
                     in place: ",
                    page.display()
                ))),
                "{plan:?}"
            );
            assert_eq!(
                plan.path_record, None,
                "the record must outlive this uninstall"
            );
            run(&plan).1?;
            assert!(record.exists(), "the record stays for a later uninstall");
            Ok(())
        }

        /// The same for a page whose first line cannot be read, which no file
        /// permission can stage for root, so the reader is supplied. It is
        /// asked for the manual page's marker, not the completions'.
        #[test]
        fn a_manual_page_whose_marker_cannot_be_read_stays_and_keeps_the_record() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            let entries = vec![("man", page.clone().into_os_string())];
            let mut plan = UninstallPlan::default();
            let unchecked =
                plan_installer_file_removals_with(&mut plan, &entries, &layout.bin, |_, marker| {
                    assert_eq!(marker, MAN_PAGE_MARKER);
                    Err(std::io::Error::other("no access"))
                });
            assert!(unchecked, "{plan:?}");
            assert_eq!(man_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            assert_eq!(
                plan.warnings,
                vec![format!(
                    "could not read {} to check that the installer wrote it, so it is left in \
                     place; delete it yourself if you no longer want it: no access",
                    page.display()
                )]
            );
            assert!(page.exists());
            Ok(())
        }

        /// The installer treats the manual page as best effort, so one that
        /// cannot be removed is a warning saying what to do: the binaries and
        /// the record still go, and the uninstall reports success.
        #[test]
        fn a_manual_page_that_cannot_be_removed_is_a_warning_and_the_rest_goes_on() -> Result<()> {
            let layout = layout()?;
            let record = record(&layout, "")?;
            let mut plan = with_binaries(&layout, plan_for(&layout));
            plan.path_record = Some(record.clone());
            // As planning sets it for an installer file it checked.
            plan.installer_files_owner = Some(layout.bin.clone());
            // A name too long for any filesystem fails to remove, even for root.
            let stuck = layout.home.join("x".repeat(300));
            plan.actions.insert(
                0,
                crate::uninstall_plan::UninstallPlanEntry {
                    kind: MANUAL_PAGE_KIND,
                    path: stuck.clone(),
                    planned: PlannedAs::Unchecked,
                },
            );

            let (lines, result) = run(&plan);
            result?;
            let warning = format!(
                "warning: could not remove manual page {}: ",
                stuck.display()
            );
            assert!(
                lines.iter().any(|line| line.starts_with(&warning)
                    && line.contains(
                        "The uninstall went on without it; delete that file yourself so \
                         `man rocm` stops showing a page for a rocm that is gone."
                    )),
                "{lines:?}"
            );
            assert!(layout.removed.iter().all(|path| !path.exists()));
            assert!(!record.exists(), "the record still goes last");
            Ok(())
        }

        /// A page swapped for a folder after the review is left alone, and the
        /// record must survive with it so a later `rocm uninstall` is not
        /// left believing there is nothing to look at.
        #[test]
        fn a_manual_page_swapped_for_a_folder_after_the_review_is_left_alone() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            let record = man_record(&layout, &page)?;
            let plan = plan_for(&layout);
            assert_eq!(man_actions(&plan), vec![page.clone()], "{plan:?}");
            assert_eq!(plan.path_record.as_deref(), Some(record.as_path()));
            fs::remove_file(&page)?;
            fs::create_dir_all(page.join("precious"))?;

            let (lines, result) = run(&plan);
            result?;
            assert!(page.join("precious").exists(), "the folder was removed");
            assert!(
                lines.iter().any(|line| line
                    == &format!(
                        "warning: left manual page {} in place: it is no longer the regular \
                         file that was reviewed",
                        page.display()
                    )),
                "{lines:?}"
            );
            assert!(
                record.exists(),
                "the whole record must not be deleted just because one entry changed"
            );
            assert_eq!(
                fs::read_to_string(&record)?,
                format!("man {}\n", page.display()),
                "the record must still name the manual page left in place"
            );
            Ok(())
        }

        /// The review may sit at a prompt: a regular file written over the
        /// planned one in the meantime is the user's, or another install's, so
        /// it is left in place with a warning and the rest goes on. Both
        /// installer files take this path.
        #[test]
        fn a_regular_file_written_over_an_installer_file_after_the_review_is_left_alone()
        -> Result<()> {
            let elsewhere = Path::new("/opt/other-rocm/bin");
            for (kind, written_over) in [
                (MANUAL_PAGE_KIND, ".TH MYNOTES 1\nmine\n".to_owned()),
                (MANUAL_PAGE_KIND, marked_page(elsewhere)),
                (
                    SHELL_COMPLETIONS_KIND,
                    "complete -c rocm # mine\n".to_owned(),
                ),
                (SHELL_COMPLETIONS_KIND, marked_script(elsewhere)),
            ] {
                let layout = layout()?;
                let path = if kind == MANUAL_PAGE_KIND {
                    let page = man_page(&layout)?;
                    man_record(&layout, &page)?;
                    page
                } else {
                    let script = fish_completions(&layout)?;
                    completions_record(&layout, &script)?;
                    script
                };
                // `with_binaries` replaces the actions, so the file is planned
                // after it.
                let mut plan = with_binaries(&layout, UninstallPlan::default());
                plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
                assert!(
                    plan.actions
                        .iter()
                        .any(|entry| entry.kind == kind && entry.path == path),
                    "{plan:?}"
                );
                fs::write(&path, &written_over)?;

                let (lines, result) = run(&plan);
                result?;
                assert_eq!(fs::read_to_string(&path)?, written_over, "{lines:?}");
                assert!(
                    lines.iter().any(|line| line
                        == &format!(
                            "warning: left {kind} {} in place: it no longer starts with the \
                             marker of the rocm-cli install in {}, so it is not the file that \
                             was reviewed",
                            path.display(),
                            layout.bin.display()
                        )),
                    "{lines:?}"
                );
                assert!(layout.removed.iter().all(|path| !path.exists()));
            }
            Ok(())
        }

        /// A planned installer file that cannot be read again just before it
        /// goes cannot be shown to be the reviewed one, so it is left in place
        /// with a warning saying why, and the rest goes on.
        #[test]
        fn an_installer_file_that_cannot_be_read_again_is_left_alone() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            man_record(&layout, &page)?;
            // `with_binaries` replaces the actions, so the page is planned
            // after it.
            let mut plan = with_binaries(&layout, UninstallPlan::default());
            plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
            assert_eq!(man_actions(&plan), vec![page.clone()], "{plan:?}");

            let mut lines = Vec::new();
            execute_plan_with(&plan, &mut |line| lines.push(line), |_, _| {
                Err(std::io::Error::other("unreadable for the test"))
            })?;
            assert_eq!(fs::read_to_string(&page)?, marked_page(&layout.bin));
            assert!(
                lines.contains(&format!(
                    "warning: left {MANUAL_PAGE_KIND} {} in place: it could not be read again \
                     to check that it is the file that was reviewed: unreadable for the test",
                    page.display()
                )),
                "{lines:?}"
            );
            assert!(layout.removed.iter().all(|path| !path.exists()));
            Ok(())
        }

        /// Both installer files take `changed_since_review`'s "leave in
        /// place" branch the same way; a file left in place that way must
        /// still be named in the install record afterward, and not just
        /// reported with a warning, or a later `rocm uninstall` can never
        /// find it again. Unlike a swap to a folder or to another install's
        /// marker, an unreadable-again failure here is transient and leaves
        /// the file itself untouched, so a later uninstall that replans from
        /// the (still intact) record with the read restored must plan to
        /// remove the file again rather than having lost track of it.
        #[test]
        fn an_installer_file_left_in_place_keeps_its_place_in_the_record_for_a_later_uninstall()
        -> Result<()> {
            for kind in [MANUAL_PAGE_KIND, SHELL_COMPLETIONS_KIND] {
                let layout = layout()?;
                let (path, record) = if kind == MANUAL_PAGE_KIND {
                    let page = man_page(&layout)?;
                    let record = man_record(&layout, &page)?;
                    (page, record)
                } else {
                    let script = fish_completions(&layout)?;
                    let record = completions_record(&layout, &script)?;
                    (script, record)
                };
                // `with_binaries` replaces the actions, so the file is planned
                // after it.
                let mut plan = with_binaries(&layout, UninstallPlan::default());
                plan_path_edits(&mut plan, &layout.bin, &layout.removed, Some(&layout.home));
                assert!(
                    plan.actions
                        .iter()
                        .any(|entry| entry.kind == kind && entry.path == path),
                    "{plan:?}"
                );
                assert_eq!(
                    plan.path_record.as_deref(),
                    Some(record.as_path()),
                    "planning must have recorded the file's path"
                );

                let mut lines = Vec::new();
                execute_plan_with(&plan, &mut |line| lines.push(line), |_, _| {
                    Err(std::io::Error::other("transient read failure"))
                })?;
                assert!(
                    lines.iter().any(|line| line
                        == &format!(
                            "warning: left {kind} {} in place: it could not be read again to \
                             check that it is the file that was reviewed: transient read \
                             failure",
                            path.display()
                        )),
                    "{kind}: {lines:?}"
                );
                assert!(path.exists(), "{kind}: the file itself was never touched");
                assert!(
                    layout.removed.iter().all(|removed| !removed.exists()),
                    "{kind}: the binaries still go"
                );

                // Not just a warning: the record is not deleted outright
                // because one entry in it changed, and it still names
                // exactly this file.
                assert!(
                    record.exists(),
                    "{kind}: the record must outlive this uninstall"
                );
                let expected_record_kind = installer_file(kind)
                    .expect("installer_file is defined for every plan kind tested here")
                    .record_kind;
                assert_eq!(
                    fs::read_to_string(&record)?,
                    format!("{expected_record_kind} {}\n", path.display()),
                    "{kind}: the record must still name the file left in place"
                );

                // A later `rocm uninstall`, replanning from that (still
                // intact) record with the read restored to normal, must
                // still see the file and plan to remove it: the record
                // surviving this run is only useful if a later run can
                // actually act on it.
                let mut second_plan = with_binaries(&layout, UninstallPlan::default());
                plan_path_edits(
                    &mut second_plan,
                    &layout.bin,
                    &layout.removed,
                    Some(&layout.home),
                );
                assert!(
                    second_plan
                        .actions
                        .iter()
                        .any(|entry| entry.kind == kind && entry.path == path),
                    "{kind}: a later uninstall lost track of the file: {second_plan:?}"
                );
            }
            Ok(())
        }

        /// A plan that lists an installer file but names no install folder
        /// for its marker has nothing to check the file against again, so the
        /// file is left in place with a warning saying so, and the rest goes
        /// on.
        #[test]
        fn an_installer_file_planned_without_an_owner_is_left_alone() -> Result<()> {
            let layout = layout()?;
            let page = man_page(&layout)?;
            let mut plan = with_binaries(&layout, UninstallPlan::default());
            plan.actions
                .push(crate::uninstall_plan::UninstallPlanEntry {
                    kind: MANUAL_PAGE_KIND,
                    path: page.clone(),
                    planned: PlannedAs::Unchecked,
                });
            assert!(plan.installer_files_owner.is_none());

            let (lines, result) = run(&plan);
            result?;
            assert_eq!(fs::read_to_string(&page)?, marked_page(&layout.bin));
            assert!(
                lines.contains(&format!(
                    "warning: left {MANUAL_PAGE_KIND} {} in place: no install folder was \
                     checked against its marker when the uninstall was planned",
                    page.display()
                )),
                "{lines:?}"
            );
            assert!(layout.removed.iter().all(|path| !path.exists()));
            Ok(())
        }

        #[test]
        fn a_record_from_before_completions_were_recorded_still_undoes_the_path_change()
        -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, format!("export A=1\n{POSIX_BLOCK}"))?;
            // An earlier installer wrote the script but no `completions` line,
            // so uninstall has no record of it and leaves it alone, marker or
            // not.
            let completions = fish_completions(&layout)?;
            let record = record(
                &layout,
                &format!(
                    "profile {}\npath-expr $HOME/.local/bin\n",
                    profile.display()
                ),
            )?;
            let plan = plan_for(&layout);
            assert_eq!(completion_actions(&plan), Vec::<PathBuf>::new(), "{plan:?}");
            assert_eq!(profiles(&plan), vec![profile.clone()]);
            run(&with_binaries(&layout, plan)).1?;
            assert_eq!(fs::read_to_string(&profile)?, "export A=1\n");
            assert!(!record.exists() && completions.exists());
            Ok(())
        }
    }

    /// `install.sh` writes the marker this module looks for.
    #[test]
    fn the_installer_writes_the_fish_completions_marker_uninstall_reads() {
        let installer = include_str!("../../../install.sh");
        let marker = std::str::from_utf8(FISH_COMPLETIONS_MARKER).expect("ASCII");
        assert!(
            installer.contains(&format!("FISH_COMPLETIONS_MARKER='{marker}'")),
            "install.sh no longer writes {marker:?} as its fish completions marker"
        );
    }

    /// `install.sh` writes the manual page marker this module looks for.
    #[test]
    fn the_installer_writes_the_manual_page_marker_uninstall_reads() {
        let installer = include_str!("../../../install.sh");
        let marker = std::str::from_utf8(MAN_PAGE_MARKER).expect("ASCII");
        assert!(
            installer.contains(&format!("MAN_PAGE_MARKER='{marker}'")),
            "install.sh no longer writes {marker:?} as its manual page marker"
        );
    }
}
