// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What `rocm runtimes uninstall` needs to know about the ComfyUI inside the
//! runtime folder it deletes: what is in there, whether it is running, and
//! which of rocm-cli's records name it. The layout and the records belong to
//! the parent module, so the questions are answered here, next to them, and
//! the uninstall asks them.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use rocm_core::AppPaths;
use serde::de::DeserializeOwned;

use super::process::{evaluate_running_state, running_advice};
use super::source_swap::preserved_entries_present;
use super::{
    ComfyUiManifest, ComfyUiRunState, ComfyUiState, DefaultAddressCheck, SavedRunState,
    check_default_address, manifest_path, read_saved_state, runtime_app_root,
    source_path_from_app_root, state_path, unreadable_next_step,
};
use crate::therock;

/// A ComfyUI inside a runtime's folder, which deleting the folder deletes.
#[derive(Debug, Clone)]
pub(crate) struct InstalledInside {
    /// ComfyUI's code folder, which also holds the user's data.
    source_path: PathBuf,
    /// The user's own content in it (models, workflows, outputs and so on),
    /// the entries a reinstall keeps, that exist now.
    user_data: Vec<&'static str>,
    /// A ComfyUI rocm-cli started that still runs from this folder.
    running: Option<ComfyUiState>,
    /// Why whether a ComfyUI runs from this folder is unknown: rocm-cli's record
    /// of the one it started cannot be parsed, so no process can be ruled out.
    run_unknown: Option<String>,
}

impl InstalledInside {
    pub(crate) fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// The line the uninstall plan prints about the code, and about the data in
    /// it when there is some.
    pub(crate) fn plan_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "its install at {} is inside this runtime folder and would be removed with it",
            self.source_path.display()
        )];
        if !self.user_data.is_empty() {
            lines.push(format!(
                "your ComfyUI data in {} ({}) would be removed with it",
                self.source_path.display(),
                self.user_data.join(", ")
            ));
        }
        lines
    }

    /// What to do about the ComfyUI [`installed_inside`] found running, or about
    /// not being able to tell whether one runs, or `None` when none does: a
    /// running one keeps writing into the folder the removal deletes, and its
    /// code goes with it.
    pub(crate) fn running_note(&self) -> Option<String> {
        if let Some(state) = self.running.as_ref() {
            return Some(running_advice(&state.source_path, state));
        }
        self.run_unknown.clone()
    }

    /// Refuses while [`Self::running_note`] has something to say.
    pub(crate) fn refuse_while_running(&self) -> Result<()> {
        match self.running_note() {
            Some(note) => bail!("{note}, then try again. Nothing was changed."),
            None => Ok(()),
        }
    }
}

/// The ComfyUI inside `runtime`'s folder, or `None` when the folder holds none.
///
/// Found by what is on disk, not only by the install record: an install that
/// stopped before it saved one still leaves a folder that the uninstall deletes.
/// An install record that cannot be parsed does not stop the lookup, and so does
/// not stop the uninstall, which is how a broken ComfyUI gets cleaned up. The
/// run record is different: whether ComfyUI runs is unknown while it cannot be
/// read, and the removal deletes the user's data too, so a runtime that holds a
/// ComfyUI is refused (`running_note`) over a run record that cannot be parsed,
/// and the lookup is an error when it cannot be read at all. Neither blocks the
/// removal of a runtime that holds none. `rocm comfyui stop` moves an
/// unparseable run record aside, which is the way out, unless something answers
/// on ComfyUI's default address: then `stop` keeps the record, so the refusal
/// says to stop what answers there first, as `status` and `stop` do.
pub(crate) fn installed_inside(
    paths: &AppPaths,
    runtime: &therock::InstalledRuntimeManifest,
) -> Result<Option<InstalledInside>> {
    installed_inside_with(paths, runtime, check_default_address)
}

/// [`installed_inside`] with the check of the default address given, which is
/// only made when the run record cannot be parsed.
fn installed_inside_with(
    paths: &AppPaths,
    runtime: &therock::InstalledRuntimeManifest,
    check_default_address: impl FnOnce() -> DefaultAddressCheck,
) -> Result<Option<InstalledInside>> {
    let app_folder = runtime_app_root(runtime);
    let source_path = read_record::<ComfyUiManifest>(&manifest_path(paths))
        .ok()
        .flatten()
        .map(|manifest| manifest.source_path)
        .filter(|source| points_inside(source, &runtime.install_root))
        .unwrap_or_else(|| source_path_from_app_root(&app_folder));
    let on_disk = app_folder.exists() || source_path.exists();
    let mut run_unknown = None;
    let running = match read_saved_state(paths) {
        Ok(SavedRunState::Saved(state))
            if points_inside(&state.source_path, &runtime.install_root)
                && evaluate_running_state(&state).state != ComfyUiRunState::Stopped =>
        {
            Some(state)
        }
        Ok(SavedRunState::Unreadable(unreadable)) if on_disk => {
            let answering = check_default_address().answering_url();
            run_unknown = Some(format!(
                "{}; {}",
                unreadable.note(),
                unreadable_next_step(&unreadable.path, answering.as_deref())
            ));
            None
        }
        Ok(_) => None,
        Err(error) if on_disk => return Err(error),
        Err(_) => None,
    };
    if !on_disk && running.is_none() {
        return Ok(None);
    }
    let user_data = preserved_entries_present(&source_path);
    Ok(Some(InstalledInside {
        source_path,
        user_data,
        running,
        run_unknown,
    }))
}

fn points_inside(path: &Path, runtime_root: &Path) -> bool {
    rocm_core::runtime_path_is_same_or_inside(path, runtime_root)
}

/// What happened to one of rocm-cli's records of ComfyUI after the runtime
/// folder it named was removed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) enum RecordCleanup {
    /// No record, or one that names something else.
    #[default]
    NotAffected,
    /// The record named the removed folder and was deleted.
    Cleared(PathBuf),
    /// The record names the removed folder and could not be deleted.
    Failed { record: PathBuf, error: String },
    /// The record could not be read, so it was not checked.
    Unreadable { record: PathBuf, error: String },
}

/// What removing a runtime folder did to ComfyUI: what went with the folder and
/// what became of the two records, the install's (`manifests/current.json`) and
/// the run record (`state/running.json`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Removal {
    /// The code folder and the user data in it that were removed with the runtime.
    removed: Option<(PathBuf, Vec<&'static str>)>,
    manifest: RecordCleanup,
    state: RecordCleanup,
}

impl Removal {
    /// The lines `runtimes uninstall` reports about ComfyUI, built from what the
    /// removal did: a record is only called cleared once it was deleted. Empty
    /// when the removed runtime had nothing to do with ComfyUI.
    pub(crate) fn report_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some((source, user_data)) = &self.removed {
            lines.push(format!(
                "its install at {} was inside this runtime and was removed with it",
                source.display()
            ));
            if !user_data.is_empty() {
                lines.push(format!(
                    "your ComfyUI data in {} ({}) was removed with it",
                    source.display(),
                    user_data.join(", ")
                ));
            }
        }
        match &self.manifest {
            RecordCleanup::NotAffected => {}
            RecordCleanup::Cleared(_) => {
                lines.push("ComfyUI is no longer recorded as installed".to_owned());
            }
            RecordCleanup::Failed { record, error } => lines.push(failed_line(record, error)),
            RecordCleanup::Unreadable { record, error } => {
                lines.push(unreadable_line(record, error));
            }
        }
        match &self.state {
            RecordCleanup::NotAffected => {}
            RecordCleanup::Cleared(_) => {
                lines.push("the saved record of the ComfyUI it ran was removed".to_owned());
            }
            RecordCleanup::Failed { record, error } => lines.push(failed_line(record, error)),
            RecordCleanup::Unreadable { record, error } => {
                lines.push(unreadable_line(record, error));
            }
        }
        lines
    }

    /// Drops an unreadable record from the report when the runtime held no
    /// ComfyUI: such a record says nothing about this runtime, and the line would
    /// otherwise repeat on every runtime uninstall while the record stays broken.
    pub(crate) fn unless_unreadable_without_comfyui(mut self, held_comfyui: bool) -> Self {
        if !held_comfyui {
            for record in [&mut self.manifest, &mut self.state] {
                if matches!(record, RecordCleanup::Unreadable { .. }) {
                    *record = RecordCleanup::NotAffected;
                }
            }
        }
        self
    }
}

fn failed_line(record: &Path, error: &str) -> String {
    format!(
        "ComfyUI's record {} names the removed folder but could not be deleted ({error}); \
         delete it so ComfyUI is not left pointing at files that are gone",
        record.display()
    )
}

fn unreadable_line(record: &Path, error: &str) -> String {
    format!(
        "ComfyUI's record {} could not be read ({error}), so it was not checked against \
         this runtime; if it names the ComfyUI that was removed, delete it",
        record.display()
    )
}

/// Deletes the records that point into `removed_root`, a runtime folder that was
/// just removed, and reports what became of them. `installed` is what
/// [`installed_inside`] found before the removal.
///
/// Decided from the records on disk now and the folder actually removed, not
/// from the plan: a record is only stale once the files it names are gone, and
/// one written since the plan was made is judged as it is.
pub(crate) fn forget_after_removal(
    paths: &AppPaths,
    installed: Option<&InstalledInside>,
    removed_root: &Path,
) -> Removal {
    Removal {
        removed: installed
            .map(|installed| (installed.source_path.clone(), installed.user_data.clone())),
        manifest: forget_record::<ComfyUiManifest>(manifest_path(paths), |manifest| {
            points_inside(&manifest.source_path, removed_root)
                || points_inside(&manifest.runtime_root, removed_root)
        }),
        state: forget_record::<ComfyUiState>(state_path(paths), |state| {
            points_inside(&state.source_path, removed_root)
        }),
    }
}

/// Parses `record`, `None` when there is no such file.
fn read_record<T: DeserializeOwned>(record: &Path) -> Result<Option<T>> {
    match fs::read(record) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn forget_record<T: DeserializeOwned>(
    record: PathBuf,
    names_removed_folder: impl FnOnce(&T) -> bool,
) -> RecordCleanup {
    let parsed = match read_record::<T>(&record) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => return RecordCleanup::NotAffected,
        Err(error) => {
            return RecordCleanup::Unreadable {
                record,
                error: error.to_string(),
            };
        }
    };
    if !names_removed_folder(&parsed) {
        return RecordCleanup::NotAffected;
    }
    match fs::remove_file(&record) {
        Ok(()) => RecordCleanup::Cleared(record),
        Err(error) if error.kind() == io::ErrorKind::NotFound => RecordCleanup::Cleared(record),
        Err(error) => RecordCleanup::Failed {
            record,
            error: error.to_string(),
        },
    }
}

/// How a planted ComfyUI's run record reads.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlantedRun {
    /// No run record.
    None,
    /// A record of a ComfyUI that has exited.
    Stopped,
    /// A record of a ComfyUI that is running: this test process stands in.
    Running,
}

/// A ComfyUI installed into `runtime` as `rocm comfyui install` leaves it: the
/// code, one file of the user's in every entry a reinstall keeps, the install
/// record and, as `run` says, the run record. Returns the code folder.
#[cfg(test)]
pub(crate) fn plant_for_test(
    paths: &AppPaths,
    runtime: &therock::InstalledRuntimeManifest,
    run: PlantedRun,
) -> Result<PathBuf> {
    use super::{APP_ID, save_manifest, save_state};

    let app_folder = runtime_app_root(runtime);
    let source_path = source_path_from_app_root(&app_folder);
    fs::create_dir_all(&source_path)?;
    fs::write(source_path.join("main.py"), "print('comfy')")?;
    for name in super::source_swap::PRESERVED_SOURCE_ENTRIES {
        let entry = source_path.join(name);
        if name.contains('.') {
            fs::write(&entry, "users: paths")?;
        } else {
            fs::create_dir_all(&entry)?;
            fs::write(entry.join("mine.txt"), "the user's own file")?;
        }
    }
    let python_executable = runtime.install_root.join("bin").join("python");
    save_manifest(
        paths,
        &ComfyUiManifest {
            app_id: APP_ID.to_owned(),
            runtime_key: runtime.runtime_key.clone(),
            runtime_id: runtime.runtime_id.clone(),
            runtime_version: runtime.version.clone(),
            runtime_root: runtime.install_root.clone(),
            python_executable: python_executable.clone(),
            source_url: "https://example.invalid/comfyui.tar.gz".to_owned(),
            source_path: source_path.clone(),
            requirements_path: source_path.join("requirements.txt"),
            pip_cache_dir: None,
            log_path: app_folder.join("logs").join("install-1.log"),
            torch_version: None,
            torch_cuda_available: true,
            installed_at_unix_ms: 1,
        },
    )?;
    if run != PlantedRun::None {
        // Nothing listens on the port, so a live process reads as starting and
        // a missing one as stopped.
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        save_state(
            paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: format!("http://127.0.0.1:{port}"),
                host: "127.0.0.1".to_owned(),
                port,
                pid: if run == PlantedRun::Running {
                    std::process::id()
                } else {
                    0
                },
                source_path: source_path.clone(),
                python_executable,
                log_path: app_folder.join("logs").join("start-1.log"),
                started_at_unix_ms: 2,
            },
        )?;
    }
    Ok(source_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the refusal over a run record that cannot be parsed advises depends
    /// on what answers on ComfyUI's default address, as `status` and `stop` do:
    /// `stop` moves the record aside only when nothing answers, and otherwise
    /// refuses, so the advice must not send the user there first.
    #[test]
    fn the_refusal_over_an_unparseable_run_record_follows_what_answers_on_the_default_address()
    -> Result<()> {
        let root = crate::test_support::TestRoot::new("rocm-cli-comfyui-removal-unknown-run");
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        let runtime = crate::test_support::write_test_pip_runtime(
            &paths,
            "release-pip-gfx1151-7-14-1",
            "therock-release:gfx1151",
            "7.14.1",
            20,
        )?;
        plant_for_test(&paths, &runtime, PlantedRun::None)?;
        let record = state_path(&paths);
        fs::create_dir_all(record.parent().expect("the record has a folder"))?;
        fs::write(&record, b"{ not json at all")?;
        let note_for = |answers: bool| -> Result<String> {
            let found = installed_inside_with(&paths, &runtime, || DefaultAddressCheck {
                url: "http://127.0.0.1:8188".to_owned(),
                answers,
            })?
            .expect("the runtime holds a ComfyUI");
            Ok(found.running_note().expect("the run record is unknown"))
        };

        let nothing_answers = note_for(false)?;
        assert!(
            nothing_answers
                .contains("run `rocm comfyui stop`, which moves the unreadable record aside")
                && !nothing_answers.contains("stop what answers"),
            "{nothing_answers}"
        );

        let something_answers = note_for(true)?;
        assert!(
            something_answers.contains(
                "stop what answers at http://127.0.0.1:8188 yourself, then run `rocm comfyui stop` again"
            ) && something_answers.contains(&format!("move {} aside yourself", record.display()))
                && !something_answers.contains("which moves the unreadable record aside"),
            "{something_answers}"
        );
        Ok(())
    }

    /// A record that could not be deleted is not reported as cleared: the line
    /// names the file to delete, because the folder it points into is gone.
    #[test]
    fn a_record_that_could_not_be_deleted_is_not_reported_as_cleared() {
        let record = PathBuf::from("current.json");
        let removal = Removal {
            removed: None,
            manifest: RecordCleanup::Failed {
                record,
                error: "permission denied".to_owned(),
            },
            state: RecordCleanup::NotAffected,
        };

        let lines = removal.report_lines();

        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].contains("current.json")
                && lines[0].contains("could not be deleted (permission denied)")
                && lines[0].contains("delete it so ComfyUI is not left pointing"),
            "{lines:?}"
        );
        assert!(!lines.join("\n").contains("no longer recorded"));
    }
}
