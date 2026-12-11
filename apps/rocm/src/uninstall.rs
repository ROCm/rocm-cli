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
//! - removing the fish completion script the Linux installer recorded writing,
//!   when it is still the installer's own file;
//! - deleting the running `rocm.exe` on Windows, which cannot unlink itself;
//! - stopping the servers this machine manages before any of that, and
//!   refusing to remove anything when a stop cannot be confirmed (EAI-8014),
//!   plus the report for a removal that stops partway.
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

use crate::uninstall_gate::{
    ManagedServiceStopReport, stop_managed_services_before_uninstall, stopped_during_run_note,
    uninstall_removal_gate,
};
use crate::uninstall_plan::{
    PlanAudience, PlannedAs, UninstallOptions, UninstallPlan, UninstallPlanEntry,
    build_uninstall_plan, confirm_uninstall, entry_path, is_rocm_install_entry_name,
    plan_removes_recovery_tooling, remove_path, render_uninstall_plan,
};

/// The file, next to the installed binaries, in which `install.sh` and
/// `install.ps1` record the PATH change they made, one per line:
/// `profile <shell profile>`, `path-expr <how the block spells the folder>`,
/// and `completions <fish completion script>` from `install.sh`,
/// `user-path <dir>` from `install.ps1`.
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
    uninstall_with_paths_and_sources(&paths, &sources, &options)
}

/// The whole `uninstall` command against a given [`AppPaths`].
///
/// Split from [`uninstall`] so a test can drive the real command — plan,
/// confirm gate, stop pass, removal — against an isolated root, instead of
/// exercising the pieces separately and taking the wiring between them on faith.
#[cfg(all(test, unix))]
pub(crate) fn uninstall_with_paths(paths: &AppPaths, options: &UninstallOptions) -> Result<()> {
    uninstall_with_paths_and_sources(paths, &rocm_core::AppPathSources::default(), options)
}

fn uninstall_with_paths_and_sources(
    paths: &AppPaths,
    sources: &rocm_core::AppPathSources,
    options: &UninstallOptions,
) -> Result<()> {
    let plan = build_uninstall_plan(paths, sources, options)?;
    print!(
        "{}",
        render_uninstall_plan(
            &plan,
            options,
            PlanAudience::for_command(interactive_terminal())
        )
    );
    run_uninstall_plan_with_stop(
        Some(paths),
        &plan,
        options,
        interactive_terminal,
        confirm_uninstall,
    )
}

/// Everything after the review is printed: refuse, preview, confirm, remove.
///
/// How to tell whether the terminal is interactive and how to ask are passed
/// in, so tests can prove the refusal comes before the prompt rather than only
/// before the first removal.
#[cfg(test)]
pub(crate) fn run_uninstall_plan(
    plan: &UninstallPlan,
    options: &UninstallOptions,
    interactive: impl FnOnce() -> bool,
    confirm: impl FnOnce() -> Result<bool>,
) -> Result<()> {
    run_uninstall_plan_with_stop(None, plan, options, interactive, confirm)
}

fn run_uninstall_plan_with_stop(
    paths: Option<&AppPaths>,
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
        return Ok(());
    }

    if let Some(paths) = paths {
        // Only an uninstall that takes away the means of stopping a server has to
        // stop it first; a cache-only run leaves `rocm services stop` and every
        // service record in place.
        let removes_recovery_tooling = plan_removes_recovery_tooling(plan, paths);
        // Serialize against an in-flight `rocm serve --managed` launch (even a
        // first-ever launch on a host where `services_dir` does not exist yet):
        // holding the managed-launch lock ensures any in-flight launch finishes
        // publishing its manifest before our scan reads `services_dir`, and
        // blocks new launches while we stop and remove. `ManagedLaunchLockGuard`
        // cleans up `launch.lock` and any newly created empty directories on
        // drop so a `--keep-data` or refused run leaves no stray files behind.
        // On Windows, the guard's OS handle is released right before
        // `execute_plan_with` removes `data_dir`/`services_dir` so open-handle
        // sharing rules do not block directory removal.
        let launch_lock = if removes_recovery_tooling {
            Some(ManagedLaunchLockGuard::acquire(paths)?)
        } else {
            None
        };
        let services_dir = paths.services_dir();
        stop_managed_services_then_remove_with_lock(
            plan,
            launch_lock,
            Some(services_dir.as_path()),
            || {
                if removes_recovery_tooling {
                    stop_managed_services_before_uninstall(paths)
                } else {
                    Ok(ManagedServiceStopReport::default())
                }
            },
        )?;
    } else {
        apply_uninstall_plan(plan)?;
    }
    println!("uninstall complete");
    Ok(())
}

/// Stop the servers this machine manages, then remove the planned paths — in
/// that order, and only if every stop was confirmed.
///
/// Uninstall used to report success while a publicly-bound, GPU-holding endpoint
/// kept serving, then delete the tooling needed to stop it (EAI-8014). The stop
/// runs first and the gate aborts on any unconfirmed stop, so the recovery
/// tooling stays in place.
///
/// The stop pass is a parameter, not a direct call, so the ordering guarantee is
/// testable rather than merely inspectable: a test can hand in a stop that fails
/// — which no test can reliably provoke from a real process — and assert that
/// not one planned path was removed. Deleting the stop from this function makes
/// those tests fail.
#[cfg(test)]
fn stop_managed_services_then_remove(
    plan: &UninstallPlan,
    stop_managed_services: impl FnOnce() -> Result<ManagedServiceStopReport>,
) -> Result<()> {
    stop_then_remove_with(plan, stop_managed_services, remove_path)
}

/// Holds the managed-launch lock across the uninstall scan, stop, and removal
/// pass. When `uninstall` created `services_dir` (and/or `data_dir`) solely to
/// acquire the lock on a host with no prior managed services, dropping the
/// guard removes `launch.lock` and prunes the newly created empty directories
/// so a `--keep-data` or refused run leaves no stray files behind.
struct ManagedLaunchLockGuard {
    lock: Option<rocm_core::FileLock>,
    lock_path: PathBuf,
    services_dir: PathBuf,
    data_dir: PathBuf,
    created_services_dir: bool,
    created_data_dir: bool,
}

impl ManagedLaunchLockGuard {
    fn acquire(paths: &AppPaths) -> Result<Self> {
        let data_dir = paths.data_dir.clone();
        let services_dir = paths.services_dir();
        let created_data_dir = !data_dir.exists();
        let created_services_dir = !services_dir.exists();
        let lock_path = paths.managed_launch_lock_path();
        let lock = rocm_core::FileLock::acquire(&lock_path)
            .context("failed to acquire managed-launch lock before uninstall")?;
        Ok(Self {
            lock: Some(lock),
            lock_path,
            services_dir,
            data_dir,
            created_services_dir,
            created_data_dir,
        })
    }

    #[cfg(windows)]
    fn release_handle(&mut self) {
        drop(self.lock.take());
    }
}

impl Drop for ManagedLaunchLockGuard {
    fn drop(&mut self) {
        drop(self.lock.take());
        if self.created_services_dir {
            let has_other_entries = fs::read_dir(&self.services_dir)
                .ok()
                .is_some_and(|entries| {
                    entries
                        .filter_map(Result::ok)
                        .any(|entry| entry.path() != self.lock_path)
                });
            if !has_other_entries {
                let _ = fs::remove_file(&self.lock_path);
                let _ = fs::remove_dir(&self.services_dir);
            }
        }
        if self.created_data_dir {
            let _ = fs::remove_dir(&self.data_dir);
        }
    }
}

/// Whether removing `entry_path` or its resolved `target` overlaps
/// `services_dir`, so an open `services/launch.lock` handle must be released
/// immediately before removal on Windows (to avoid `ERROR_SHARING_VIOLATION`).
#[cfg(any(windows, test))]
fn should_release_launch_lock_before_removal(
    entry_path: &Path,
    target: &Path,
    services_dir: &Path,
) -> bool {
    entry_path.starts_with(services_dir)
        || services_dir.starts_with(entry_path)
        || target.starts_with(services_dir)
        || services_dir.starts_with(target)
}

fn stop_managed_services_then_remove_with_lock(
    plan: &UninstallPlan,
    launch_lock: Option<ManagedLaunchLockGuard>,
    services_dir: Option<&Path>,
    stop_managed_services: impl FnOnce() -> Result<ManagedServiceStopReport>,
) -> Result<()> {
    stop_then_remove_writing_to_with_lock(
        plan,
        launch_lock,
        services_dir,
        stop_managed_services,
        remove_path,
        delete_running_executable,
        &mut std::io::stderr(),
    )
}

/// [`stop_managed_services_then_remove`] with the removal of one path supplied,
/// so a test can make it fail partway, which a real filesystem does not do on
/// demand.
#[cfg(test)]
fn stop_then_remove_with(
    plan: &UninstallPlan,
    stop_managed_services: impl FnOnce() -> Result<ManagedServiceStopReport>,
    remove: impl Fn(&Path) -> Result<()>,
) -> Result<()> {
    stop_then_remove_writing_to(plan, stop_managed_services, remove, &mut std::io::stderr())
}

/// [`stop_then_remove_with`] with the stream the stop pass's warnings go to, so
/// a test can read what the operator would see on stderr and in which order
/// relative to the abort.
#[cfg(test)]
fn stop_then_remove_writing_to(
    plan: &UninstallPlan,
    stop_managed_services: impl FnOnce() -> Result<ManagedServiceStopReport>,
    remove: impl Fn(&Path) -> Result<()>,
    warnings_out: &mut impl std::io::Write,
) -> Result<()> {
    stop_then_remove_writing_to_with_lock(
        plan,
        None,
        None,
        stop_managed_services,
        remove,
        delete_running_executable,
        warnings_out,
    )
}

fn stop_then_remove_writing_to_with_lock(
    plan: &UninstallPlan,
    launch_lock: Option<ManagedLaunchLockGuard>,
    services_dir: Option<&Path>,
    stop_managed_services: impl FnOnce() -> Result<ManagedServiceStopReport>,
    remove: impl Fn(&Path) -> Result<()>,
    self_delete: impl Fn(&Path) -> Result<String>,
    warnings_out: &mut impl std::io::Write,
) -> Result<()> {
    let stop_report = stop_managed_services()?;
    // Every fail-open the stop pass took, on stderr rather than stdout: these
    // are the places uninstall proceeded without proving the port was free, so
    // they have to survive the operator piping its output somewhere. Printed
    // before the gate, so they are on screen whether or not it aborts.
    write_stop_warnings(warnings_out, &stop_report);
    if let Some(line) = uninstall_removal_gate(&stop_report)? {
        println!("{line}");
    }

    // PATH changes, the planned entries and the running executable go through
    // `execute_plan_with`, which holds `launch_lock` across the removal (on
    // Windows, dropping it only right before the single entry that removes
    // `services_dir` so open-handle sharing rules do not block deletion) and
    // says exactly what is and is not removed when a step fails partway.
    execute_plan_with(
        plan,
        &stopped_during_run_note(&stop_report),
        launch_lock,
        services_dir,
        &mut |line| println!("{line}"),
        &remove,
        &self_delete,
    )?;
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
/// with; then the binaries, and the record only once every change is undone.
/// A fish completion script that cannot be removed is reported as a warning
/// and the rest goes on.
fn execute_plan(plan: &UninstallPlan, report: &mut dyn FnMut(String)) -> Result<()> {
    execute_plan_with(
        plan,
        "",
        None,
        None,
        report,
        &remove_path,
        &delete_running_executable,
    )
}

/// [`execute_plan`] with the removal of one path and the final self-delete step
/// supplied, so a test can make either fail partway, which a real filesystem
/// does not do on demand.
///
/// The removal is not transactional: there is no rollback, so a failure partway
/// can leave the binaries and service records gone while a server the gate judged
/// stopped is not. The error therefore says what was removed, what failed (and
/// may be partly removed, since a directory is deleted child by child), and what
/// was not attempted, instead of a bare "failed to remove".
enum RemovalStep<'a> {
    Entry {
        name: String,
        entry: &'a UninstallPlanEntry,
    },
    PathRecord {
        name: String,
        path: &'a Path,
    },
}

impl RemovalStep<'_> {
    fn name(&self) -> &str {
        match self {
            Self::Entry { name, .. } | Self::PathRecord { name, .. } => name,
        }
    }
}

fn wrap_removal_failure(
    error: anyhow::Error,
    path: &Path,
    name: &str,
    removed: &[String],
    remaining_steps: &[RemovalStep<'_>],
    self_delete: Option<&PathBuf>,
    stopped_note: &str,
) -> anyhow::Error {
    let untouched: Vec<String> = remaining_steps
        .iter()
        .map(|s| s.name().to_owned())
        .chain(
            self_delete
                .iter()
                .map(|exe| format!("binary {} (the running program)", exe.display())),
        )
        .collect();
    error
        .context(format!("failed to remove {}", path.display()))
        .context(partial_removal_note(
            removed,
            name,
            &untouched,
            stopped_note,
        ))
}

fn execute_plan_with(
    plan: &UninstallPlan,
    stopped_note: &str,
    #[cfg_attr(not(windows), allow(unused_mut))] mut launch_lock: Option<ManagedLaunchLockGuard>,
    #[cfg_attr(not(windows), allow(unused_variables))] services_dir: Option<&Path>,
    report: &mut dyn FnMut(String),
    remove: &dyn Fn(&Path) -> Result<()>,
    self_delete: &dyn Fn(&Path) -> Result<String>,
) -> Result<()> {
    if let Some(error) = plan.refusal_error() {
        bail!(error);
    }
    // Every entry is checked once before anything changes, so one that moved
    // since the review stops the uninstall with the PATH change still in place,
    // and again right before its own removal below.
    for entry in &plan.actions {
        if entry.kind != SHELL_COMPLETIONS_KIND {
            recheck(entry)?;
        }
    }
    for edit in &plan.path_edits {
        match apply_path_edit(edit) {
            Ok(line) => report(line),
            Err(error) => {
                let consequence = if stopped_note.is_empty() {
                    "Nothing else was removed, so you can fix this and run `rocm uninstall` \
                     again."
                        .to_owned()
                } else {
                    format!(
                        "No files were removed, so you can fix this and run `rocm uninstall` \
                         again, but this run already stopped what it manages:{stopped_note}"
                    )
                };
                bail!(
                    "could not undo the installer's PATH change ({}): {error:#}\n{consequence}",
                    edit.describe()
                )
            }
        }
    }

    let is_binary = |kind: &str| kind == "binary";
    let non_binaries = plan.actions.iter().filter(|entry| !is_binary(entry.kind));
    let binaries = plan.actions.iter().filter(|entry| is_binary(entry.kind));
    // Every step in the order it runs, named as the operator will read it.
    let mut steps: Vec<RemovalStep<'_>> = non_binaries
        .chain(binaries)
        .map(|entry| RemovalStep::Entry {
            name: format!("{} {}", entry.kind, entry.path.display()),
            entry,
        })
        .collect();
    if let Some(record) = &plan.path_record {
        steps.push(RemovalStep::PathRecord {
            name: format!("install record {}", record.display()),
            path: record.as_path(),
        });
    }

    let mut removed: Vec<String> = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        match step {
            RemovalStep::Entry { name, entry } if entry.kind == SHELL_COMPLETIONS_KIND => {
                // A fish completion script keeps its own, softer check: the review may
                // have sat at a prompt, so it is looked at again, only the regular file
                // that was planned is removed, and a failure is a warning, not a stop.
                if is_not_a_regular_file(&entry.path) {
                    report(format!(
                        "warning: left {name} in place: it is no longer the regular file that was \
                         reviewed"
                    ));
                    continue;
                }
                match remove(&entry.path) {
                    Ok(()) => {
                        report(format!("removed {name}"));
                        removed.push(name.clone());
                    }
                    // Completions are best effort when installed, so a script that
                    // cannot be removed does not stop the uninstall either.
                    Err(error) => report(format!(
                        "warning: could not remove {name}: {error:#}\n  \
                         The uninstall went on without it; delete that file yourself so fish \
                         stops completing rocm."
                    )),
                }
            }
            RemovalStep::Entry { name, entry } => {
                let Some(target) = recheck(entry)? else {
                    // Already gone, as for a cache folder inside a data folder removed
                    // just before it: the review listed it and it is gone, so it is
                    // reported like every other entry rather than left unaccounted for.
                    report(format!("removed {name}"));
                    removed.push(name.clone());
                    continue;
                };
                // On Windows, an open lock handle inside `services_dir` blocks
                // removing `data_dir` with `ERROR_SHARING_VIOLATION`. Defer
                // releasing `launch_lock` until immediately before the single
                // entry that removes `services_dir`, so earlier steps (rechecks,
                // PATH-edit undo, other entries) remain serialized under the lock.
                #[cfg(windows)]
                if let Some(dir) = services_dir
                    && should_release_launch_lock_before_removal(&entry.path, &target, dir)
                    && let Some(guard) = launch_lock.as_mut()
                {
                    guard.release_handle();
                }
                if let Err(error) = remove(&target) {
                    return Err(wrap_removal_failure(
                        error,
                        &entry.path,
                        name,
                        &removed,
                        &steps[index + 1..],
                        plan.self_delete.as_ref(),
                        stopped_note,
                    ));
                }
                report(format!("removed {name}"));
                removed.push(name.clone());
            }
            RemovalStep::PathRecord { name, path } => {
                if let Err(error) = remove(path) {
                    return Err(wrap_removal_failure(
                        error,
                        path,
                        name,
                        &removed,
                        &steps[index + 1..],
                        plan.self_delete.as_ref(),
                        stopped_note,
                    ));
                }
                report(format!("removed {name}"));
                removed.push(name.clone());
            }
        }
    }

    if let Some(exe) = &plan.self_delete {
        let label = format!("binary {} (the running program)", exe.display());
        match self_delete(exe) {
            Ok(line) => report(line),
            Err(error) => {
                return Err(error.context(partial_removal_note(
                    &removed,
                    &label,
                    &[],
                    stopped_note,
                )));
            }
        }
    }
    drop(launch_lock);
    Ok(())
}

/// One `warning:` line per fail-open the stop pass took, on `out`.
fn write_stop_warnings(out: &mut impl std::io::Write, report: &ManagedServiceStopReport) {
    for warning in &report.warnings {
        let _ = writeln!(out, "warning: {warning}");
    }
}

/// What a removal that stopped partway has to tell its operator.
///
/// The entry that failed is reported apart from the untouched ones: removing a
/// directory deletes its children one by one, so it can fail after deleting
/// some of them, and "still present" would then overstate what is left.
fn partial_removal_note(
    removed: &[String],
    failed: &str,
    untouched: &[String],
    stopped_note: &str,
) -> String {
    let removed_part = if removed.is_empty() {
        "no entry was removed completely".to_owned()
    } else {
        format!("Already removed: {}", removed.join(", "))
    };
    let untouched_part = if untouched.is_empty() {
        String::new()
    } else {
        format!(". Not attempted: {}", untouched.join(", "))
    };
    // What this run's stop pass already did, which a removal failure does not undo.
    let stopped_part = if stopped_note.is_empty() {
        String::new()
    } else {
        format!(".{stopped_note}")
    };
    format!(
        "uninstall stopped partway. {removed_part}. Failed, and may be partly removed: \
         {failed}{untouched_part}. What was already removed can include the `rocm`/`rocmd` \
         binaries and the service records, so `rocm services stop` may no longer work; if a \
         managed server may still be running, find and stop it by hand, then re-run \
         uninstall (or delete what is left) once the cause is fixed{stopped_part}"
    )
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
/// completion script it recorded writing for them.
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
        if plan_completion_removals(plan, &entries, bin_dir) {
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

/// The first line of the fish completion script `install.sh` writes, followed
/// by the folder it installed into. Kept in step with `FISH_COMPLETIONS_MARKER`
/// in `install.sh`, which a test below checks.
const FISH_COMPLETIONS_MARKER: &[u8] = b"# rocm-cli fish completions for ";

/// Plan removing the fish completion scripts `install.sh` recorded writing.
///
/// They only describe the binaries being removed, so they go with them even
/// when the PATH change stays for other programs in the folder. `rocm.fish` is
/// one fixed path that the user, or another install folder, may have written
/// since, so a script is removed only when it is still a regular file whose
/// first line is the installer's marker naming `bin_dir`. Any other script the
/// record names is left in place, and the review says why.
///
/// Returns whether a script could not be checked, in which case the record has
/// to outlive this uninstall so a later one can look again.
fn plan_completion_removals(
    plan: &mut UninstallPlan,
    entries: &[(&str, OsString)],
    bin_dir: &Path,
) -> bool {
    plan_completion_removals_with(plan, entries, bin_dir, fish_completions_owner)
}

/// [`plan_completion_removals`] with the reading of a script's marker line
/// supplied, so a script that cannot be read is testable without relying on
/// file permissions, which root ignores.
fn plan_completion_removals_with(
    plan: &mut UninstallPlan,
    entries: &[(&str, OsString)],
    bin_dir: &Path,
    read_owner: impl Fn(&Path) -> std::io::Result<Option<PathBuf>>,
) -> bool {
    let mut unchecked = false;
    for (kind, target) in entries {
        if *kind != "completions" {
            continue;
        }
        let path = PathBuf::from(target);
        if !is_recorded_fish_script(&path) {
            plan.skipped.push(format!(
                "the install record names {} as fish completions, which is not an absolute \
                 path ending in completions/rocm.fish without `..`, so it is left in place",
                path.display()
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
                "fish completions {} left in place: it is a link, and the installer writes a file",
                path.display()
            ));
            continue;
        }
        if !meta.is_file() {
            plan.skipped.push(format!(
                "fish completions {} left in place: it is not a regular file, and the installer \
                 writes a file",
                path.display()
            ));
            continue;
        }
        match read_owner(&path) {
            Ok(Some(owner)) if same_folder(&owner, bin_dir) => {
                plan.actions.push(UninstallPlanEntry {
                    kind: SHELL_COMPLETIONS_KIND,
                    path,
                    // Re-checked by its own rule in `execute_plan`.
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                });
            }
            Ok(Some(owner)) => plan.skipped.push(format!(
                "fish completions {} left in place: the rocm-cli install in {} wrote it, not \
                 this one in {}",
                path.display(),
                owner.display(),
                bin_dir.display()
            )),
            Ok(None) => plan.skipped.push(format!(
                "fish completions {} left in place: it does not start with the rocm-cli \
                 installer's marker, so the installer did not write it",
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

/// Whether `path` is now something other than a regular file, such as a link
/// or a folder. A path that is gone, or that cannot be looked at, is not: the
/// removal that follows then reports that itself.
fn is_not_a_regular_file(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Ok(meta) if !meta.is_file())
}

/// Whether a `completions` line in the record names a path `install.sh`
/// writes: absolute, with no `..`, and ending in `completions/rocm.fish`. The
/// record sits in a user-writable folder, so a line naming anything else is not
/// one the installer wrote.
fn is_recorded_fish_script(path: &Path) -> bool {
    path.is_absolute()
        && !path
            .components()
            .any(|part| part == std::path::Component::ParentDir)
        && path.file_name().is_some_and(|name| name == "rocm.fish")
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "completions")
}

/// The install folder named by the marker on the first line of `path`, or
/// `None` when that line is not the installer's marker.
fn fish_completions_owner(path: &Path) -> std::io::Result<Option<PathBuf>> {
    use std::io::{BufRead as _, BufReader};
    let mut first = Vec::new();
    BufReader::new(fs::File::open(path)?).read_until(b'\n', &mut first)?;
    let line = first.strip_suffix(b"\n").unwrap_or(&first);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    Ok(line
        .strip_prefix(FISH_COMPLETIONS_MARKER)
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
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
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
            let record = record(&layout, &format!("profile {}\n", profile.display()))?;
            // The edit writes its replacement beside the profile first; a folder
            // in that spot makes the write fail even for root.
            fs::create_dir(layout.home.join(".bashrc.rocm-uninstall.tmp"))?;
            let (plan, config) = with_config(&layout, with_binaries(&layout, plan_for(&layout)))?;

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
            assert!(record.exists(), "the record stays for the retry");

            // And the retry the message names does clear it.
            fs::remove_dir(layout.home.join(".bashrc.rocm-uninstall.tmp"))?;
            let (plan, _) = with_config(&layout, with_binaries(&layout, plan_for(&layout)))?;
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&profile)?, "export A=1\n");
            assert!(!config.exists() && !record.exists());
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
        /// completions, and its record with the binaries, and says so. Run
        /// against an installed folder that holds all of them, so the same plan
        /// without the flag would remove them.
        #[test]
        fn keeping_the_binaries_keeps_the_path_change_and_says_so() -> Result<()> {
            let layout = layout()?;
            let profile = layout.home.join(".bashrc");
            fs::write(&profile, POSIX_BLOCK)?;
            let completions = fish_completions(&layout)?;
            let record = record(
                &layout,
                &format!(
                    "profile {}\ncompletions {}\n",
                    profile.display(),
                    completions.display()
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
                            "PATH change and fish completions the installer made stay too"
                        )),
                "{plan:?}"
            );
            // Carrying the plan out leaves the change, the completions, their
            // record, and the binaries where they are.
            run(&plan).1?;
            assert_eq!(fs::read_to_string(&profile)?, POSIX_BLOCK);
            assert!(record.exists() && layout.removed.iter().all(|path| path.exists()));
            assert!(
                completions.exists(),
                "the completions stay with the binaries"
            );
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
        fn only_an_absolute_completions_rocm_fish_path_is_the_installers() {
            assert!(is_recorded_fish_script(Path::new(
                "/home/me/.config/fish/completions/rocm.fish"
            )));
            for path in [
                ".config/fish/completions/rocm.fish",
                "completions/rocm.fish",
                "/home/me/.config/fish/completions/../completions/rocm.fish",
                "/home/me/.config/fish/completions/other.fish",
                "/home/me/.config/fish/rocm.fish",
            ] {
                assert!(!is_recorded_fish_script(Path::new(path)), "{path}");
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
            let unchecked = plan_completion_removals_with(&mut plan, &entries, &layout.bin, |_| {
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
        #[test]
        fn a_completions_script_swapped_for_a_folder_after_the_review_is_left_alone() -> Result<()>
        {
            let layout = layout()?;
            let script = fish_completions(&layout)?;
            completions_record(&layout, &script)?;
            let plan = plan_for(&layout);
            assert_eq!(completion_actions(&plan), vec![script.clone()], "{plan:?}");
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
            // A name too long for any filesystem fails to remove, even for root.
            let stuck = layout.home.join("x".repeat(300));
            plan.actions.insert(
                0,
                crate::uninstall_plan::UninstallPlanEntry {
                    kind: SHELL_COMPLETIONS_KIND,
                    path: stuck.clone(),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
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
}

#[cfg(test)]
mod stop_gate_tests {
    use std::fs;
    use std::path::PathBuf;

    use anyhow::bail;

    use super::{
        stop_managed_services_then_remove, stop_then_remove_with, stop_then_remove_writing_to,
        write_stop_warnings,
    };
    use crate::uninstall_gate::{
        FailedManagedServiceStop, ManagedServiceStopReport, StopFailureRemedy,
    };
    use crate::uninstall_plan::{UninstallPlan, UninstallPlanEntry};

    /// A port nothing can ever be serving on.
    ///
    /// These tests need a record whose endpoint reads as dead, and the gate
    /// really does probe it. Port 0 resolves — so the probe runs rather than
    /// being skipped by a resolution failure — and the connect always fails,
    /// on every platform. Binding an ephemeral port and dropping it would leave
    /// a window in which something else on a busy runner grabs the port and
    /// fails these tests through the gate's own probe.
    ///
    /// Both users are Linux-only, so the constant is too — `-D warnings` makes
    /// dead code a build failure on the other platforms.
    #[cfg(target_os = "linux")]
    const UNSERVABLE_PORT: u16 = 0;

    /// An isolated root and a plan whose one action removes a real file in it.
    ///
    /// The file is what makes these tests assertions about *removal* rather than
    /// about return values: it exists before the call, and its presence
    /// afterwards is the evidence that the abort happened before the removal
    /// loop, not after it.
    fn plan_removing_one_file(name: &str) -> (PathBuf, UninstallPlan) {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-{name}-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("failed to create the test root");
        let doomed = root.join("rocm");
        fs::write(&doomed, b"binary").expect("failed to seed the file the plan removes");
        (
            root,
            UninstallPlan {
                actions: vec![UninstallPlanEntry {
                    kind: "binary",
                    path: doomed,
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                }],
                skipped: Vec::new(),
                warnings: Vec::new(),
                ..UninstallPlan::default()
            },
        )
    }

    #[test]
    fn a_removal_failure_after_a_stop_says_what_the_stop_already_did() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-removefail-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create the test root");
        let doomed = root.join("config.toml");
        fs::write(&doomed, b"config").expect("seed config");
        let plan = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "config",
                path: doomed.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        let stopped = || {
            Ok(ManagedServiceStopReport {
                stopped: vec!["svc-a".to_owned()],
                relaunch: vec!["rocm serve model-a --port 8001".to_owned()],
                ..ManagedServiceStopReport::default()
            })
        };

        let error = stop_then_remove_with(&plan, stopped, |_| bail!("disk on fire"))
            .expect_err("the removal fails the uninstall");
        let message = format!("{error:#}");
        assert!(message.contains("uninstall stopped partway"), "{message}");
        assert!(
            message.contains("svc-a")
                && message.contains("stay stopped")
                && message.contains("rocm serve model-a --port 8001"),
            "the message names what the stop already did: {message}"
        );
        assert!(doomed.exists(), "the file the failed removal left is there");

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            |_| bail!("disk on fire"),
        )
        .expect_err("the removal still fails");
        assert!(
            !format!("{error:#}").contains("stay stopped"),
            "with nothing stopped there is nothing to add"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn a_path_undo_failure_after_a_stop_says_what_the_stop_already_did() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-pathfail-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create the test root");
        let config = root.join("config.toml");
        fs::write(&config, b"config").expect("seed config");
        // A directory where the profile should be makes the PATH undo fail.
        let profile = root.join(".bashrc");
        fs::create_dir(&profile).expect("seed an unreadable profile");
        let plan = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "config",
                path: config.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            path_edits: vec![super::PathEdit::ShellProfile {
                profile,
                path_exprs: Vec::new(),
            }],
            ..UninstallPlan::default()
        };
        let stopped = || {
            Ok(ManagedServiceStopReport {
                stopped: vec!["svc-a".to_owned()],
                relaunch: vec!["rocm serve model-a --port 8001".to_owned()],
                helper_stopped: true,
                ..ManagedServiceStopReport::default()
            })
        };

        let error = stop_then_remove_with(&plan, stopped, crate::uninstall_plan::remove_path)
            .expect_err("the PATH undo fails the uninstall");
        let message = format!("{error:#}");
        assert!(
            message.contains("could not undo the installer's PATH change"),
            "{message}"
        );
        assert!(
            message.contains("svc-a")
                && message.contains("stay stopped")
                && message.contains("rocm serve model-a --port 8001")
                && message.contains("background helper (rocmd) was stopped"),
            "the message names what the stop already did: {message}"
        );
        assert!(
            !message.contains("Nothing else was removed"),
            "it must not claim nothing happened: {message}"
        );
        assert!(config.exists(), "no file was removed, as the message says");

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            crate::uninstall_plan::remove_path,
        )
        .expect_err("the PATH undo still fails");
        assert!(
            format!("{error:#}").contains("Nothing else was removed"),
            "with nothing stopped the plain wording stays"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_removal_that_fails_partway_says_what_is_gone_and_what_is_left() {
        // The removal is not transactional, so a failure after the first entry
        // leaves that entry gone and the next one behind (config, data and cache
        // go before the binaries). The error has to say so, and the report must
        // match what is actually on disk.
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-partial-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create the test root");
        let binary = root.join("config.toml");
        let data = root.join("data");
        fs::write(&binary, b"binary").expect("seed binary");
        fs::create_dir_all(&data).expect("seed data");
        let plan = UninstallPlan {
            actions: vec![
                UninstallPlanEntry {
                    kind: "config",
                    path: binary.clone(),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                },
                UninstallPlanEntry {
                    kind: "data",
                    path: data.clone(),
                    planned: crate::uninstall_plan::PlannedAs::Unchecked,
                },
            ],
            skipped: Vec::new(),
            warnings: Vec::new(),
            ..UninstallPlan::default()
        };

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            |path| {
                if path == data {
                    bail!("directory not empty")
                }
                fs::remove_file(path)?;
                Ok(())
            },
        )
        .expect_err("a failing removal must fail the uninstall");

        let message = format!("{error:#}");
        assert!(
            message.contains(&format!("Already removed: config {}", binary.display())),
            "{message}"
        );
        assert!(
            message.contains(&format!(
                "Failed, and may be partly removed: data {}",
                data.display()
            )),
            "{message}"
        );
        assert!(message.contains("directory not empty"), "{message}");
        assert!(
            message.contains("`rocm services stop` may no longer work"),
            "{message}"
        );
        // The text above is only true if the disk agrees with it.
        assert!(!binary.exists(), "the entry the note calls removed is gone");
        assert!(
            data.exists(),
            "the data the note calls present is still there"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_removal_failing_in_the_middle_names_the_later_entries_as_not_attempted() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-three-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create the test root");
        let first = root.join("config.toml");
        let middle = root.join("data");
        let last = root.join("cache");
        fs::write(&first, b"config").expect("seed first");
        fs::create_dir_all(&middle).expect("seed middle");
        fs::create_dir_all(&last).expect("seed last");
        let entry = |kind: &'static str, path: &PathBuf| UninstallPlanEntry {
            kind,
            path: path.clone(),
            planned: crate::uninstall_plan::PlannedAs::Unchecked,
        };
        let plan = UninstallPlan {
            actions: vec![
                entry("config", &first),
                entry("data", &middle),
                entry("cache", &last),
            ],
            skipped: Vec::new(),
            warnings: Vec::new(),
            ..UninstallPlan::default()
        };

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            |path| {
                if path == middle {
                    bail!("directory not empty")
                }
                if path.is_dir() {
                    fs::remove_dir_all(path)?;
                } else {
                    fs::remove_file(path)?;
                }
                Ok(())
            },
        )
        .expect_err("a failing removal must fail the uninstall");

        let message = format!("{error:#}");
        assert!(
            message.contains(&format!("Already removed: config {}", first.display())),
            "{message}"
        );
        assert!(
            message.contains(&format!("Not attempted: cache {}", last.display())),
            "{message}"
        );
        assert!(
            !message.contains("Not attempted: data"),
            "the failed entry is reported apart from the untouched ones: {message}"
        );
        assert!(!first.exists(), "removed, as the note says");
        assert!(middle.exists(), "the failed entry is still there");
        assert!(last.exists(), "the not-attempted entry is still on disk");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_removal_that_fails_first_reports_the_failed_entry_as_possibly_partial() {
        let (root, plan) = plan_removing_one_file("fails-first");
        let doomed = plan.actions[0].path.clone();

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            |_| bail!("permission denied"),
        )
        .expect_err("a failing removal must fail the uninstall");

        let message = format!("{error:#}");
        assert!(
            message.contains("no entry was removed completely"),
            "{message}"
        );
        assert!(
            message.contains(&format!(
                "Failed, and may be partly removed: {} {}",
                plan.actions[0].kind,
                doomed.display()
            )),
            "{message}"
        );
        assert!(doomed.is_file(), "nothing was removed, as the note says");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_directory_removal_that_deletes_some_children_then_fails_is_reported_as_partial() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-partial-dir-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        let data = root.join("data");
        fs::create_dir_all(&data).expect("seed data");
        fs::write(data.join("a"), b"a").expect("seed a");
        fs::write(data.join("b"), b"b").expect("seed b");
        let plan = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "data",
                path: data.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            skipped: Vec::new(),
            warnings: Vec::new(),
            ..UninstallPlan::default()
        };

        let error = stop_then_remove_with(
            &plan,
            || Ok(ManagedServiceStopReport::default()),
            |path| {
                // Like `remove_dir_all` failing midway: one child is gone, the
                // directory is not.
                fs::remove_file(path.join("a"))?;
                bail!("directory not empty")
            },
        )
        .expect_err("a failing removal must fail the uninstall");

        let message = format!("{error:#}");
        assert!(
            message.contains(&format!(
                "Failed, and may be partly removed: data {}",
                data.display()
            )),
            "{message}"
        );
        assert!(!data.join("a").exists() && data.join("b").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn every_fail_open_the_stop_pass_took_is_written_as_a_warning_line() {
        let report = ManagedServiceStopReport {
            warnings: vec!["first fail-open".to_owned(), "second fail-open".to_owned()],
            ..ManagedServiceStopReport::default()
        };
        let mut out = Vec::new();
        write_stop_warnings(&mut out, &report);
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            "warning: first fail-open\nwarning: second fail-open\n"
        );
    }

    #[test]
    fn the_stop_warnings_reach_the_operator_whether_or_not_the_run_aborts() {
        // `write_stop_warnings` is tested on its own above; this pins the call
        // site in the command, which a no-op there would otherwise leave green:
        // the fail-opens are the only disclosure that uninstall proceeded without
        // proving a port was free.
        let (root, plan) = plan_removing_one_file("warnings-proceed");
        let mut out = Vec::new();
        stop_then_remove_writing_to(
            &plan,
            || {
                Ok(ManagedServiceStopReport {
                    warnings: vec!["could not check port 9".to_owned()],
                    ..ManagedServiceStopReport::default()
                })
            },
            |path| {
                fs::remove_file(path)?;
                Ok(())
            },
            &mut out,
        )
        .expect("a run with only fail-open warnings proceeds");
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            "warning: could not check port 9\n"
        );
        let _ = fs::remove_dir_all(root);

        // And on the abort path: printed before the gate refuses, so they are on
        // screen even though nothing was removed.
        let (root, plan) = plan_removing_one_file("warnings-abort");
        let doomed = plan.actions[0].path.clone();
        let mut out = Vec::new();
        let error = stop_then_remove_writing_to(
            &plan,
            || {
                Ok(ManagedServiceStopReport {
                    failed: vec![FailedManagedServiceStop {
                        service_id: "svc-stuck".to_owned(),
                        reason: "still \"ready\"".to_owned(),
                        remedy: StopFailureRemedy::StopTheService,
                    }],
                    warnings: vec!["could not check port 9".to_owned()],
                    ..ManagedServiceStopReport::default()
                })
            },
            |_| panic!("an aborted run removes nothing"),
            &mut out,
        )
        .expect_err("a failed stop aborts");
        assert!(format!("{error:#}").contains("svc-stuck"));
        assert_eq!(
            String::from_utf8(out).expect("utf8"),
            "warning: could not check port 9\n"
        );
        assert!(doomed.is_file(), "nothing was removed");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_service_that_cannot_be_stopped_leaves_every_planned_path_in_place() {
        // The EAI-8014 guarantee itself: while a managed server may still be
        // serving, uninstall removes NOTHING — not the binaries, not the service
        // records — so `rocm services stop` is still there to recover with.
        let (root, plan) = plan_removing_one_file("stop-unconfirmed");
        let doomed = plan.actions[0].path.clone();

        let error = stop_managed_services_then_remove(&plan, || {
            Ok(ManagedServiceStopReport {
                stopped: Vec::new(),
                failed: vec![FailedManagedServiceStop {
                    service_id: "svc-stuck".to_owned(),
                    reason: "still \"ready\" after the stop attempt".to_owned(),
                    remedy: StopFailureRemedy::StopTheService,
                }],
                warnings: Vec::new(),
                helper_stopped: false,
                ..ManagedServiceStopReport::default()
            })
        })
        .expect_err("an unconfirmed stop must abort uninstall");

        let message = format!("{error:#}");
        // Assert on text the GATE owns first. `svc-stuck` alone would be this
        // test reading back its own input — the id is folded into the detail
        // whatever the remedy is, so that assertion survives swapping the
        // remedy to the daemon variant and would leave this branch of the
        // remedy selection unexercised while reading as its coverage.
        assert!(
            message.contains("rocm services stop <id> --yes"),
            "the abort must carry the service remedy, not a generic one: {message}"
        );
        assert!(
            !message.contains("restarts managed services on its own"),
            "a service is not the background helper, so its remedy must not be offered: {message}"
        );
        assert!(
            message.contains("svc-stuck"),
            "the abort still names which service: {message}"
        );
        assert!(
            doomed.is_file(),
            "the planned path must survive an aborted uninstall"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_background_helper_that_cannot_be_stopped_leaves_every_planned_path_in_place() {
        // The daemon is the one failure class that is not a service: it restarts
        // managed servers on its own, so removing the tooling while it is up
        // recreates EAI-8014 from the other end. When it was signalled but not
        // confirmed gone, that must abort the uninstall rather than quietly
        // proceed.
        let (root, plan) = plan_removing_one_file("daemon-unconfirmed");
        let doomed = plan.actions[0].path.clone();

        let error = stop_managed_services_then_remove(&plan, || {
            Ok(ManagedServiceStopReport {
                stopped: Vec::new(),
                failed: vec![FailedManagedServiceStop {
                    service_id: "rocmd (pid 4321)".to_owned(),
                    reason: "the background helper was signalled but not confirmed gone".to_owned(),
                    remedy: StopFailureRemedy::StopTheDaemon,
                }],
                warnings: Vec::new(),
                helper_stopped: false,
                ..ManagedServiceStopReport::default()
            })
        })
        .expect_err("an unstopped background helper must abort uninstall");

        let message = format!("{error:#}");
        // Assert on text the GATE owns, not on the strings this test handed it.
        // The service id and reason above are folded into the detail whatever
        // the remedy is, so asserting they appear only proves the input reached
        // the output — it passes with the remedy swapped to the service variant,
        // which would leave this remedy branch unexercised while reading as its
        // coverage. The daemon remedy's own sentence is what distinguishes it.
        assert!(
            message.contains("restarts managed services on its own"),
            "the abort must carry the daemon remedy, not a generic one: {message}"
        );
        assert!(
            !message.contains("rocm services stop <id> --yes"),
            "the daemon is not a service, so the service remedy must not be offered: {message}"
        );
        assert!(
            message.contains("rocmd (pid 4321)"),
            "the abort still names which helper: {message}"
        );
        assert!(
            doomed.is_file(),
            "the planned path must survive an aborted uninstall"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stop_pass_that_cannot_run_leaves_every_planned_path_in_place() {
        // Discovery failing (an unreadable services directory) is the same class
        // of danger as a stop failing: uninstall would be removing the tooling
        // while blind to what it manages.
        let (root, plan) = plan_removing_one_file("stop-undiscoverable");
        let doomed = plan.actions[0].path.clone();

        let error = stop_managed_services_then_remove(&plan, || {
            bail!("failed to read the services directory")
        })
        .expect_err("a stop pass that cannot run must abort uninstall");

        // Unlike the two remedy tests above, there is no gate-owned text to
        // assert on here: a discovery failure never reaches the gate, it is
        // propagated by the `?` on the stop pass. So this substring is
        // deliberately the test's own input, and it pins exactly one thing —
        // that the cause is carried through rather than swallowed or replaced
        // by a generic "uninstall aborted", which is the `.ok()` defect an
        // earlier round found on this path. The survival assertion below is
        // what pins the abort itself.
        assert!(
            error.to_string().contains("services directory"),
            "the abort carries the discovery failure verbatim: {error:#}"
        );
        assert!(
            doomed.is_file(),
            "the planned path must survive an aborted uninstall"
        );
        let _ = fs::remove_dir_all(root);
    }

    // The bounded-exit assertion and its budget are shared with the crate root's
    // test module rather than copied here. Two near-identical copies, carrying
    // near-identical comments, is exactly what made it easy to believe both
    // process-based tests were bounded when only one of them actually was.
    #[cfg(target_os = "linux")]
    use crate::test_support::assert_stopped_within_grace;

    /// Gated to Linux because it spawns a real stand-in process and relies on the
    /// zombie-state detection in `terminate_verified`, which is implemented only there.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_cache_only_uninstall_leaves_a_live_server_running() {
        // The other direction of the recovery-tooling predicate, pinned through
        // the command rather than on the predicate alone. `--keep-binaries
        // --keep-data` leaves `rocm services stop` and every service record in
        // place, so there is nothing to protect by force-stopping a live server
        // — and doing it anyway would kill a user's running model for a run that
        // only clears a cache.
        //
        // Unit tests already assert `plan_removes_recovery_tooling` is false for
        // a cache-only plan, but nothing checked the wiring: forcing that
        // predicate true left every other test green, because they all uninstall
        // something that *does* remove the tooling.
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-cache-only-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths.ensure().expect("create the app directories");
        fs::write(paths.cache_dir.join("blob"), b"cached").expect("seed a cache file");

        let mut server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("failed to spawn the managed server");
        let pid = server.id();
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-cache-only",
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            UNSERVABLE_PORT,
            "managed",
            pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(pid);
        record.supervisor_start_ticks = rocm_core::process_start_ticks(pid);
        record.status = "ready".to_owned();
        record.write().expect("failed to write the service record");

        super::uninstall_with_paths(
            &paths,
            &crate::UninstallOptions {
                yes: true,
                keep_binaries: true,
                keep_data: true,
                ..crate::UninstallOptions::default()
            },
        )
        .expect("a cache-only uninstall must succeed");

        assert!(
            server.try_wait().expect("poll the server").is_none(),
            "a cache-only uninstall must not stop a live managed server"
        );
        assert!(
            record.manifest_path.is_file(),
            "a cache-only uninstall keeps the service records"
        );
        let _ = server.kill();
        let _ = server.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn removal_proceeds_once_every_managed_server_is_confirmed_stopped() {
        let (root, plan) = plan_removing_one_file("stop-confirmed");
        let doomed = plan.actions[0].path.clone();

        stop_managed_services_then_remove(&plan, || {
            Ok(ManagedServiceStopReport {
                stopped: vec!["svc-stopped".to_owned()],
                failed: Vec::new(),
                warnings: Vec::new(),
                helper_stopped: false,
                ..ManagedServiceStopReport::default()
            })
        })
        .expect("a confirmed stop must let uninstall proceed");

        assert!(
            !doomed.exists(),
            "the planned path must be removed once nothing is left serving"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// Gated to Linux: relies on a spawned stand-in and on
    /// the zombie-state detection in `terminate_verified`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_live_managed_server_is_stopped_before_the_planned_paths_are_removed() {
        // The whole ordering, driven through the real stop pass rather than an
        // injected report: a live server dies first, and only then do the files
        // go.
        //
        // The mutation this is sensitive to is the ordering inversion — running
        // the removal loop before the stop pass. That only bites because the
        // plan below also removes the *services directory*: remove-first deletes
        // the record, so the stop pass then finds nothing to stop, the stand-in
        // survives its deadline and the assertion fails. With the plan removing
        // only an unrelated file (as it did originally) the record survived the
        // inversion, the stop still ran, and this test passed under exactly the
        // defect it claims to guard.
        let (root, mut plan) = plan_removing_one_file("live-server");
        let doomed = plan.actions[0].path.clone();
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        plan.actions
            .push(crate::uninstall_plan::UninstallPlanEntry {
                kind: "data",
                path: paths.data_dir.join("services"),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            });
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("failed to spawn the managed server");
        let pid = child.id();
        let free_port = UNSERVABLE_PORT;
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-live",
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            free_port,
            "managed",
            pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(pid);
        record.supervisor_start_ticks = rocm_core::process_start_ticks(pid);
        record.status = "ready".to_owned();
        record.write().expect("failed to write the service record");

        stop_managed_services_then_remove(&plan, || {
            crate::uninstall_gate::stop_managed_services_before_uninstall(&paths)
        })
        .expect("a server that stops must not block uninstall");

        // The stand-in is our own child, so its exit is observable directly —
        // and bounded, so this pins that uninstall killed it rather than that it
        // outlived the test.
        let mut child = child;
        assert_stopped_within_grace(
            &mut child,
            "the managed server must be stopped by uninstall",
        );
        assert!(
            !rocm_core::process_is_running(pid),
            "the managed server must be stopped by uninstall"
        );
        assert!(
            !doomed.exists(),
            "the planned path must be removed once the server is stopped"
        );
        let _ = fs::remove_dir_all(root);
    }

    /// Gated to Linux for the same reason as the test above: a spawned stand-in
    /// and zombie-state detection.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_uninstall_command_itself_stops_a_managed_server_before_removing_anything() {
        // Drives the real command end to end — plan, confirm gate, stop pass,
        // removal — rather than the pieces separately.
        //
        // Two distinct claims, and it is worth being exact about which is which,
        // because an earlier version of this comment claimed both and only
        // delivered one. ORDERING: inlining the old remove-first loop back into
        // `uninstall_with_paths` fails here even though every narrower test
        // still passes. STOPPING: the assertion below is bounded, so skipping
        // the stop pass fails it instead of merely making the suite take as long
        // as the stand-in lives.
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-cmd-test-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        let paths = rocm_core::AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        paths
            .ensure()
            .expect("seed isolated dirs the plan will remove");
        let marker = paths.data_dir.join("state.json");
        fs::write(&marker, b"{}").expect("seed state the removal must delete");

        let server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the managed server");
        let pid = server.id();
        let free_port = UNSERVABLE_PORT;
        let mut record = rocm_core::ManagedServiceRecord::new(
            &paths,
            "svc-cmd-live",
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            free_port,
            "managed",
            pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(pid);
        record.supervisor_start_ticks = rocm_core::process_start_ticks(pid);
        record.status = "ready".to_owned();
        record.write().expect("write the service record");

        // `--keep-binaries` keeps the test off the real executable-discovery
        // path; removing the data dir still takes the service records away, so
        // the stop pass is required to run.
        super::uninstall_with_paths(
            &paths,
            &crate::UninstallOptions {
                yes: true,
                keep_binaries: true,
                ..crate::UninstallOptions::default()
            },
        )
        .expect("uninstall should succeed once the server is stopped");

        let mut server = server;
        assert_stopped_within_grace(
            &mut server,
            "`rocm uninstall` must stop the server it manages",
        );
        assert!(
            !rocm_core::process_is_running(pid),
            "`rocm uninstall` must stop the server it manages"
        );
        assert!(
            !marker.exists(),
            "`rocm uninstall` must remove the planned state once the server is stopped"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_self_delete_failure_after_a_stop_reports_partial_removal_and_stopped_services() {
        let root = std::env::temp_dir().join(format!(
            "rocm-cli-uninstall-test-selfdel-{}-{}",
            std::process::id(),
            rocm_core::unix_time_millis()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create test root");
        let config_file = root.join("config.toml");
        fs::write(&config_file, b"config").expect("seed config");
        let exe_path = root.join("rocm.exe");
        fs::write(&exe_path, b"exe").expect("seed exe");

        let plan = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "config",
                path: config_file.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            self_delete: Some(exe_path.clone()),
            ..UninstallPlan::default()
        };
        let stop_report = ManagedServiceStopReport {
            stopped: vec!["svc-public".to_owned()],
            relaunch: vec![format!(
                "svc-public: `{}`",
                rocm_core::relaunch_command_for("amd/m", "vllm", "0.0.0.0", 8123, true)
            )],
            failed: Vec::new(),
            warnings: Vec::new(),
            helper_stopped: true,
        };
        let mut stderr_buf = Vec::new();
        let error = super::stop_then_remove_writing_to_with_lock(
            &plan,
            None,
            None,
            || Ok(stop_report),
            crate::uninstall_plan::remove_path,
            |exe| anyhow::bail!("simulated self-delete failure for {}", exe.display()),
            &mut stderr_buf,
        )
        .expect_err("self-delete failure must return an error");

        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("uninstall stopped partway"),
            "self-delete failure must carry the partial-removal framing: {rendered}"
        );
        assert!(
            rendered.contains(&config_file.display().to_string()),
            "must list what was already removed: {rendered}"
        );
        assert!(
            rendered.contains(&exe_path.display().to_string()),
            "must name the failing self-delete binary: {rendered}"
        );
        assert!(
            rendered.contains("`rocm services stop` may no longer work"),
            "must warn that recovery tooling may already be gone: {rendered}"
        );
        assert!(
            rendered.contains("svc-public")
                && rendered.contains("--allow-public-bind")
                && rendered.contains("8123"),
            "must include the stopped service relaunch advice: {rendered}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_waits_for_the_managed_launch_lock_before_scanning_and_removing() {
        // A concurrent `rocm serve --managed` holds `managed_launch_lock_path`
        // between creating `.endpoint-key` and writing `<id>.json`. Holding the
        // lock across uninstall's scan/stop forces uninstall to wait until that
        // in-flight launch finishes publishing its manifest (and stops the
        // server it just launched) instead of deleting the tooling out from
        // under an unrecorded server.
        let (root, paths) = crate::tests::test_paths("uninstall-launch-lock");
        paths.ensure().expect("create app dirs");
        fs::create_dir_all(paths.services_dir()).expect("create services dir");
        let lock_holder = rocm_core::FileLock::acquire(paths.managed_launch_lock_path())
            .expect("acquire launch lock as concurrent launcher");

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let uninstall_paths = paths.clone();
        let handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            let result = super::uninstall_with_paths(
                &uninstall_paths,
                &crate::UninstallOptions {
                    yes: true,
                    keep_binaries: true,
                    ..crate::UninstallOptions::default()
                },
            );
            let _ = done_tx.send(result);
        });

        started_rx.recv().expect("uninstall thread started");
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err(),
            "uninstall must block while the managed-launch lock is held"
        );

        // Publish a live service record before releasing the lock, simulating
        // an in-flight `rocm serve --managed` completing its manifest write.
        let mut server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn stand-in server");
        let pid = server.id();
        let mut record = crate::test_support::managed_record_named(
            &paths,
            "svc-in-flight",
            pid,
            rocm_core::process_start_ticks(pid),
        );
        record.status = "ready".to_owned();
        record
            .write()
            .expect("publish manifest before releasing lock");
        drop(lock_holder);

        let outcome = done_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("uninstall should finish once the launch lock is released");
        handle.join().expect("uninstall thread should not panic");
        outcome.expect("uninstall should stop the newly-published server and succeed");

        assert_stopped_within_grace(
            &mut server,
            "uninstall must stop the server whose manifest was published while it waited on the launch lock",
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn should_release_launch_lock_before_removal_matches_overlapping_paths_only() {
        use std::path::Path;

        let data = Path::new("/tmp/rocm-test/data");
        let services = Path::new("/tmp/rocm-test/data/services");
        let lock = Path::new("/tmp/rocm-test/data/services/launch.lock");
        let cache = Path::new("/tmp/rocm-test/cache");
        let symlink = Path::new("/tmp/rocm-test/alias");

        assert!(super::should_release_launch_lock_before_removal(
            data, data, services
        ));
        assert!(super::should_release_launch_lock_before_removal(
            services, services, services
        ));
        assert!(super::should_release_launch_lock_before_removal(
            lock, lock, services
        ));
        assert!(super::should_release_launch_lock_before_removal(
            symlink, data, services
        ));
        assert!(super::should_release_launch_lock_before_removal(
            symlink, lock, services
        ));
        assert!(!super::should_release_launch_lock_before_removal(
            cache, cache, services
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_acquires_launch_lock_even_when_services_dir_does_not_exist_yet() {
        let (root, paths) = crate::tests::test_paths("uninstall-lock-no-services-dir");
        // Mark config/cache roots only; leave `data_dir` and `services_dir` absent
        // so we prove uninstall still acquires the launch lock on a fresh host and
        // leaves no stray `services/` directory behind on a `--keep-data` run.
        rocm_core::create_marked_root(&paths.config_dir).expect("mark config");
        let fake_bin = root.join("bin").join("rocm");
        fs::create_dir_all(fake_bin.parent().expect("bin dir")).expect("create bin dir");
        fs::write(&fake_bin, b"bin").expect("write fake bin");
        assert!(!paths.services_dir().exists());

        let mut plan = UninstallPlan::default();
        plan.actions.push(UninstallPlanEntry {
            kind: "binary",
            path: fake_bin.clone(),
            planned: super::PlannedAs::Unchecked,
        });
        let options = crate::UninstallOptions {
            yes: true,
            keep_data: true,
            ..crate::UninstallOptions::default()
        };

        super::run_uninstall_plan_with_stop(Some(&paths), &plan, &options, || false, || Ok(true))
            .expect("uninstall succeeds");
        assert!(!fake_bin.exists(), "planned binary was removed");
        assert!(
            !paths.services_dir().exists(),
            "fresh host must not be left with a stray services/ directory"
        );
        assert!(
            !paths.data_dir.exists(),
            "fresh host must not be left with a stray data/ directory"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn tree_scope_words_match_uninstall_help_and_readme() {
        use clap::CommandFactory;

        let normalize = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
        let help = crate::cli::Cli::command()
            .find_subcommand("uninstall")
            .expect("uninstall subcommand")
            .clone()
            .render_long_help()
            .to_string();
        let help_norm = normalize(&help);
        let readme_norm = normalize(include_str!("../../../README.md"));

        for phrase in [
            crate::uninstall_gate::LINUX_TREE_SCOPE_WORDS,
            crate::uninstall_gate::WINDOWS_RECORDED_PROCESS_SCOPE_WORDS,
        ] {
            assert!(
                help_norm.contains(phrase),
                "rocm uninstall --help must contain `{phrase}`"
            );
            assert!(
                readme_norm.contains(phrase),
                "README.md must contain `{phrase}`"
            );
        }
        let runtime_words = crate::uninstall_gate::tree_scope_words();
        assert!(
            runtime_words.contains(crate::uninstall_gate::LINUX_TREE_SCOPE_WORDS)
                || runtime_words
                    .contains(crate::uninstall_gate::WINDOWS_RECORDED_PROCESS_SCOPE_WORDS),
            "tree_scope_words() must use one of the shared scope phrases: {runtime_words}"
        );
    }
}
