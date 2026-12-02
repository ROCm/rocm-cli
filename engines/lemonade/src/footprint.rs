// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What a Lemonade install costs on disk, and where its trees live.
//!
//! A fresh install is a multi-gigabyte download and a tree several times that
//! size: on a Windows gfx1151 host, Lemonade's `llamacpp:rocm` backend fetched
//! 4.7 GB (Lemonade's own `Total:` line) and the finished tree measured 24.3 GiB,
//! almost all of it the ROCm runtime Lemonade bundles with the backend (which it
//! does not, when the active ROCm SDK is offered to it and matches; see
//! [`crate::sdk_root`]). Before
//! this module the only thing a user saw was a one-line "Preparing..." and then,
//! from `rocm serve`, up to ten silent minutes. [`plan_install_preflight`] decides
//! whether an install is about to write a new tree, and [`InstallPreflight`]
//! renders what will be installed, where, how big it is, and refuses up front
//! when the drive cannot hold even the download.
//!
//! The second half is the read-only view `apps/rocm` needs to report Lemonade
//! trees (`rocm storage`) and to forget an install record whose tree a runtime
//! uninstall just deleted. The record and the tree layout belong to this crate,
//! so the knowledge of both stays here rather than being re-parsed by the CLI.

use std::fs;
use std::path::{Path, PathBuf};

use rocm_core::{
    AppPaths, format_bytes, insufficient_space_message, runtime_path_is_same_or_inside,
};

use crate::install::{
    installed_runtime_version, lemonade_root, lemond_path_in, manifest_path, needs_extraction,
    previous_dir_for, runtime_dir_in, staging_dir_for,
};
use crate::sdk_root::SdkOfferStatus;

/// Download size of an install that fetches the llama.cpp ROCm backend: the
/// embeddable archive plus the backend. Lemonade printed `Total: 4.7 GB`
/// (decimal) for the backend on a Windows gfx1151 host; the embeddable archive
/// adds ~5 MB.
///
/// An upper bound, never a promise. The backend is chosen after this preflight
/// (Lemonade reports per-GPU support, and `backend_alignment.rs` falls back to
/// `vulkan` where its ROCm build is unsupported), and the figure varies with the
/// GPU family and Lemonade's pins. So it is printed as "up to about" and only
/// ever warns; see [`MIN_INSTALL_BYTES`] for what can refuse.
pub(crate) const FRESH_INSTALL_DOWNLOAD_BYTES: u64 = 4_700_000_000;

/// Disk space an install that fetches the ROCm backend ends up using: 24.3 GiB
/// measured for the same install, rounded up. An estimate and an upper bound, so
/// it only ever warns (the `rocm_core::disk_space` convention: exact
/// requirements may refuse, estimates only warn).
pub(crate) const FRESH_INSTALL_DISK_BYTES: u64 = 25 * 1024 * 1024 * 1024;

/// What every Lemonade install needs whichever backend is chosen: the embeddable
/// archive (4.8 MB) plus the tree it extracts (10.6 MiB outside `bin`, measured on
/// the same host), rounded up. The one figure that is certain, so the one thing
/// a refusal may rest on: a drive without this much room cannot hold Lemonade at
/// all, however small a backend it picks.
pub(crate) const MIN_INSTALL_BYTES: u64 = 16 * 1024 * 1024;

/// What an install is about to do, decided before anything is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InstallPreflight {
    /// The folder the install writes into (`<root>/runtime`, its downloads...).
    pub(crate) target_root: PathBuf,
    /// The Lemonade install the record points at, when it really holds one and
    /// is a different folder: the install is not going to reuse it. Never set
    /// for a record whose folder no longer holds an install, because nothing is
    /// installed there to be "not reused".
    pub(crate) other_install: Option<PathBuf>,
    /// Whether `rocm storage` lists `other_install`, so the notice may point at
    /// it. Storage lists only the data folder's tree and trees inside registered
    /// ROCm installs; a recorded install anywhere else is announced but not
    /// listed, and a pointer to it would be false.
    pub(crate) other_install_listed: bool,
    /// Bytes of the existing runtime folder when this install replaces it
    /// (`--reinstall`, a new Lemonade version, or a missing server binary),
    /// whose space is normally free by the time the backend download starts:
    /// `swap_in_runtime` removes the folder once the new embeddable tree is in
    /// place, which `lib.rs`'s `install_and_record` completes before it prepares
    /// the backend. That removal is best effort: when it fails the install still
    /// succeeds with a warning and the old tree keeps its space, so the figure
    /// can overstate the room the backend download has. The old folder is also
    /// still on the drive while the new tree is extracted. Zero when the tree
    /// is kept.
    pub(crate) replaced_bytes: u64,
    /// Free bytes on the drive holding `target_root`, when known.
    pub(crate) available: Option<u64>,
    /// What offering the active managed ROCm SDK to Lemonade as its ROCm runtime
    /// came to ([`crate::sdk_root`]): offered, or could not be (the root could
    /// not be staged, so Lemonade gets the SDK root as it is, which it does not
    /// accept on Linux), or nothing to say. Set by the caller from the same
    /// process environment the install then runs with, so the notice says what
    /// the install does.
    pub(crate) sdk_offer: SdkOfferStatus,
}

/// Outcome of comparing the preflight's free space with the install's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpaceVerdict {
    /// Enough room, or free space could not be determined (never block on that).
    Fits,
    /// Room for the download but likely not for the finished tree.
    Tight(String),
    /// Not even room for the download: the install cannot finish.
    Refuse(String),
}

/// Whether installing into `env_root` will write a new Lemonade tree, and if so
/// what the user needs to be told. `None` when the tree there is already current
/// and has a llama.cpp backend, so the install only re-checks it.
pub(crate) fn plan_install_preflight(
    paths: &AppPaths,
    env_root: Option<&Path>,
    reinstall: bool,
    available_space: impl FnOnce(&Path) -> Option<u64>,
) -> Option<InstallPreflight> {
    let target_root = lemonade_root(paths, env_root);
    let runtime_dir = runtime_dir_in(&target_root);
    let extraction = needs_extraction(
        reinstall,
        installed_runtime_version(&runtime_dir).as_deref(),
        rocm_deps::LEMONADE_VERSION,
        lemond_path_in(&runtime_dir).is_file(),
    );
    let backend_missing = !runtime_dir.join("bin").join("llamacpp").is_dir();
    if !extraction && !backend_missing {
        return None;
    }
    let other_install = recorded_install_dir(paths)
        .filter(|recorded| !runtime_path_is_same_or_inside(recorded, &target_root));
    let other_install_listed = other_install
        .as_deref()
        .is_some_and(|other| storage_lists(paths, other));
    // `prepare_embeddable` replaces the whole runtime folder, backends
    // included, whenever `needs_extraction` says so, so that is the space the
    // install normally frees before the backend is prepared.
    let replaced_bytes = if extraction && runtime_dir.exists() {
        directory_bytes(&runtime_dir)
    } else {
        0
    };
    let available = available_space(&target_root);
    Some(InstallPreflight {
        target_root,
        other_install,
        other_install_listed,
        replaced_bytes,
        available,
        sdk_offer: SdkOfferStatus::NotOffered,
    })
}

/// The runtime folder of a tree of the pinned Lemonade already extracted where
/// this install goes, or `None` when the install would download and extract one.
///
/// Linux only outside tests, like its one caller, the host-library refusal
/// ([`crate::host_libraries`]): Windows has no such check.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn pinned_tree_in_place(paths: &AppPaths, env_root: Option<&Path>) -> Option<PathBuf> {
    let runtime_dir = runtime_dir_in(&lemonade_root(paths, env_root));
    let extraction = needs_extraction(
        false,
        installed_runtime_version(&runtime_dir).as_deref(),
        rocm_deps::LEMONADE_VERSION,
        lemond_path_in(&runtime_dir).is_file(),
    );
    (!extraction).then_some(runtime_dir)
}

/// What a host-library refusal of an install left undone, for the branch the
/// install was on: a fresh install had a download ahead of it, while a tree of
/// the pinned version already in place had nothing to fetch and is left as it
/// is, though it cannot start either.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn host_refusal_outcome(installed_tree: Option<&Path>) -> String {
    match installed_tree {
        None => "Nothing was downloaded.".to_owned(),
        Some(tree) => format!(
            "Nothing was changed: the Lemonade {} already installed in {} stays as it is, \
             but its server cannot start on this host either.",
            rocm_deps::LEMONADE_VERSION,
            tree.display()
        ),
    }
}

/// Total size of the files under `dir`, best effort: symlinks are not followed
/// and anything unreadable counts as zero, because this only sizes the space an
/// install is about to replace, and normally frees.
fn directory_bytes(dir: &Path) -> u64 {
    let mut total = 0_u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&current) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if metadata.is_dir() && !metadata.is_symlink() {
                stack.push(entry.path());
            } else {
                total = total.saturating_add(metadata.len());
            }
        }
    }
    total
}

impl InstallPreflight {
    /// The lines printed before the install starts. Every claim is derived from
    /// the fields the install itself acts on: the target is where it writes, and
    /// `other_install` is set only when the record points somewhere else.
    pub(crate) fn notice_lines(&self) -> Vec<String> {
        let free = self
            .available
            .map(|bytes| format!(" ({} free on that drive)", format_bytes(bytes)))
            .unwrap_or_default();
        let mut lines = vec![
            format!(
                "Installing Lemonade {} into {}",
                rocm_deps::LEMONADE_VERSION,
                self.target_root.display()
            ),
            format!(
                "  With its llama.cpp ROCm backend this is a download of up to about {} and up to about {} of disk space{free}; a smaller backend, if Lemonade picks one for this GPU, needs less. It can take several minutes.",
                download_text(),
                disk_text(),
            ),
        ];
        match &self.sdk_offer {
            SdkOfferStatus::Offered(sdk) => {
                // The figures above are what a fresh ROCm runtime costs, which is
                // what is downloaded when the SDK's version is not the one the
                // backend is built for. The line says both, so neither is a surprise.
                lines.push(match sdk.version.as_deref() {
                    Some(version) => format!(
                        "  The active ROCm SDK ({version}) is offered to Lemonade as its ROCm runtime. When its ROCm version matches the one the backend is built for, only the llama.cpp backend is downloaded and those sizes do not apply; when it does not, Lemonade downloads a ROCm runtime of its own."
                    ),
                    // A root with no version file is taken whatever its version, so
                    // there is no mismatch for Lemonade to answer with a download.
                    None => "  The active ROCm SDK is offered to Lemonade as its ROCm runtime. Its version could not be read, so Lemonade takes it as it is: only the llama.cpp backend is downloaded and those sizes do not apply.".to_owned(),
                });
            }
            SdkOfferStatus::Failed(failure) => lines.push(format!(
                "  Lemonade will not reuse the active ROCm SDK ({failure}), so it downloads a ROCm runtime of its own."
            )),
            // No SDK, or one `offer_sdk` leaves unclaimed (see its silent
            // outcomes): nothing is said about an SDK either way.
            SdkOfferStatus::NotOffered => {}
        }
        if self.replaced_bytes > 0 {
            lines.push(format!(
                "  The existing Lemonade install here ({}) is replaced once the new one is extracted beside it, and that space is counted as free for the backend.",
                format_bytes(self.replaced_bytes)
            ));
        }
        if let Some(other) = self.other_install.as_ref() {
            let pointer = if self.other_install_listed {
                " See `rocm storage`."
            } else {
                ""
            };
            lines.push(format!(
                "  Lemonade is already installed at {}; that copy is not reused for this location.{pointer}",
                other.display()
            ));
        }
        lines
    }

    /// What the low-space warnings add when the active ROCm SDK is offered: their
    /// figures include the ROCm runtime Lemonade would otherwise download, which
    /// an SDK of the matching version spares it.
    const fn reuse_caveat(&self) -> &'static str {
        if matches!(self.sdk_offer, SdkOfferStatus::Offered(_)) {
            " Those sizes include a ROCm runtime that the active ROCm SDK may spare Lemonade."
        } else {
            ""
        }
    }

    /// Whether the drive can hold the install.
    ///
    /// Refuses only below [`MIN_INSTALL_BYTES`], the one figure that holds for
    /// every backend. The ROCm backend download and the finished tree are upper
    /// bounds, because the backend is not chosen until after the extraction this
    /// runs before, so a host with less room than they need is warned and
    /// allowed to try: refusing it could turn away a host whose smaller backend
    /// would fit.
    pub(crate) fn space_verdict(&self) -> SpaceVerdict {
        const OPERATION: &str = "install Lemonade";
        let Some(free_now) = self.available else {
            return SpaceVerdict::Fits;
        };
        // The existing runtime folder is normally deleted before the backend
        // downloads, so its space counts for the backend warnings, which say so, so the
        // figure shown is the one compared. The minimum below does not count
        // it: the old folder is still on the drive while the new embeddable
        // tree is extracted beside it.
        let available = free_now.saturating_add(self.replaced_bytes);
        let room = if self.replaced_bytes > 0 {
            format!(
                "{} will be free on the drive holding {} once the existing install there is replaced",
                format_bytes(available),
                self.target_root.display()
            )
        } else {
            format!(
                "only {} is free on the drive holding {}",
                format_bytes(available),
                self.target_root.display()
            )
        };
        let minimum = rocm_core::with_margin(MIN_INSTALL_BYTES);
        if free_now < minimum {
            return SpaceVerdict::Refuse(format!(
                "{} Nothing was downloaded.",
                insufficient_space_message(OPERATION, &self.target_root, minimum, free_now)
            ));
        }
        // The margin is working room for the comparison only. What is printed is
        // the same figure the notice printed, so one run never shows two numbers
        // for the same download.
        if available < rocm_core::with_margin(FRESH_INSTALL_DOWNLOAD_BYTES) {
            return SpaceVerdict::Tight(format!(
                "Warning: {room}, and Lemonade's llama.cpp ROCm backend alone is a download of up to about {} (plus room to unpack it). The install will continue: if Lemonade picks a smaller backend for this GPU it may fit, otherwise it will fail partway through.{}",
                download_text(),
                self.reuse_caveat()
            ));
        }
        if available < rocm_core::with_margin(FRESH_INSTALL_DISK_BYTES) {
            return SpaceVerdict::Tight(format!(
                "Warning: free disk space may be insufficient to install Lemonade's llama.cpp ROCm backend: up to about {} needed (plus room to work in), and {room}. The install will continue, but may fail partway through.{}",
                disk_text(),
                self.reuse_caveat()
            ));
        }
        SpaceVerdict::Fits
    }
}

/// The ROCm backend's download as printed everywhere: by the notice and by both
/// warnings, so they cannot disagree.
fn download_text() -> String {
    format_bytes(FRESH_INSTALL_DOWNLOAD_BYTES)
}

/// The finished install's disk use as printed everywhere; see [`download_text`].
fn disk_text() -> String {
    format_bytes(FRESH_INSTALL_DISK_BYTES)
}

/// Free space on the drive that will hold `path`, with the e2e-only override that
/// lets a black-box scenario reach the refusal without filling a real disk.
pub(crate) fn available_space_for_install(path: &Path) -> Option<u64> {
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(bytes) = std::env::var_os(FREE_SPACE_TEST_ENV)
        .and_then(|value| value.to_str().and_then(|value| value.parse::<u64>().ok()))
    {
        return Some(bytes);
    }
    rocm_core::available_space_for_path(path)
}

/// Test-only override of the free space [`available_space_for_install`] reports.
#[cfg(feature = "e2e-test-hooks")]
const FREE_SPACE_TEST_ENV: &str = "ROCM_E2E_LEMONADE_FREE_SPACE_BYTES";

/// The folder a Lemonade install for `env_root` lives in: `<env_root>/lemonade`,
/// or `<data>/engines/lemonade` when there is none.
pub fn install_tree_root(paths: &AppPaths, env_root: Option<&Path>) -> PathBuf {
    lemonade_root(paths, env_root)
}

/// The parts of a Lemonade tree that make up the install itself.
///
/// That is the extracted runtime with its backends, the cached archive, and
/// leftover scratch: the extraction folder and the `runtime.staging` and
/// `runtime.previous` folders an interrupted reinstall can leave beside the
/// runtime. Deliberately not the whole folder: under
/// `<data>/engines/lemonade` the same folder also holds the install record, logs
/// and server state.
pub fn install_tree_dirs(tree_root: &Path) -> [PathBuf; 5] {
    let runtime_dir = runtime_dir_in(tree_root);
    [
        staging_dir_for(&runtime_dir),
        previous_dir_for(&runtime_dir),
        runtime_dir,
        tree_root.join("downloads"),
        tree_root.join("extract"),
    ]
}

/// What Lemonade's install record says, as far as the CLI can tell.
///
/// Three states rather than an `Option`, because they call for different
/// reporting: a record that cannot be read is not the same as no record, and a
/// record whose folder no longer holds an install means nothing is in use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallRecord {
    /// No record: Lemonade has never been installed by ROCm CLI, or its record
    /// was cleared.
    NotRecorded,
    /// A record file exists but could not be read or parsed.
    Unreadable(String),
    /// The record names `runtime_dir`; `holds_install` is whether the server
    /// binary is still there.
    Recorded {
        runtime_dir: PathBuf,
        holds_install: bool,
    },
}

/// Read Lemonade's install record.
pub fn install_record(paths: &AppPaths) -> InstallRecord {
    let record = manifest_path(paths);
    match fs::read(&record) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => InstallRecord::NotRecorded,
        Err(error) => InstallRecord::Unreadable(format!("{}: {error}", record.display())),
        Ok(bytes) => {
            match serde_json::from_slice::<crate::install::LemonadeInstallManifest>(&bytes) {
                Ok(manifest) => InstallRecord::Recorded {
                    holds_install: lemond_path_in(&manifest.runtime_dir).is_file(),
                    runtime_dir: manifest.runtime_dir,
                },
                Err(error) => InstallRecord::Unreadable(format!("{}: {error}", record.display())),
            }
        }
    }
}

/// The runtime folder the install record points at, if there is a readable one.
pub fn recorded_runtime_dir(paths: &AppPaths) -> Option<PathBuf> {
    match install_record(paths) {
        InstallRecord::Recorded { runtime_dir, .. } => Some(runtime_dir),
        InstallRecord::NotRecorded | InstallRecord::Unreadable(_) => None,
    }
}

/// The runtime folder Lemonade's record points at, only when it still holds an
/// install.
fn recorded_install_dir(paths: &AppPaths) -> Option<PathBuf> {
    match install_record(paths) {
        InstallRecord::Recorded {
            runtime_dir,
            holds_install: true,
        } => Some(runtime_dir),
        InstallRecord::Recorded { .. }
        | InstallRecord::NotRecorded
        | InstallRecord::Unreadable(_) => None,
    }
}

/// The install roots of the ROCm installs registered with ROCm CLI, read from
/// the runtime registry the same way storage finds its runtimes. Best effort: an
/// unreadable entry is skipped.
fn registered_install_roots(paths: &AppPaths) -> Vec<PathBuf> {
    let registry = paths.data_dir.join("runtimes").join("registry");
    let Ok(entries) = fs::read_dir(registry) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .filter_map(|record| record.get("install_root")?.as_str().map(PathBuf::from))
        .collect()
}

/// Whether `rocm storage` lists the Lemonade install at `runtime_dir`: it lists
/// the data folder's tree and the tree inside each registered ROCm install, and
/// nothing else. Both use [`install_tree_root`], so the two cannot drift apart.
fn storage_lists(paths: &AppPaths, runtime_dir: &Path) -> bool {
    runtime_path_is_same_or_inside(runtime_dir, &install_tree_root(paths, None))
        || registered_install_roots(paths).iter().any(|root| {
            runtime_path_is_same_or_inside(
                runtime_dir,
                &install_tree_root(paths, Some(&root.join("engines"))),
            )
        })
}

/// What [`forget_install_record_inside`] did, so a caller can report it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordCleanup {
    /// The record does not name anything inside the removed folder, or there is
    /// no record. Nothing to report.
    NotAffected,
    /// The record named this runtime folder and has been removed.
    Cleared(PathBuf),
    /// The record names a folder that was removed, but deleting the record
    /// failed: Lemonade still points at files that are gone.
    Failed {
        runtime_dir: PathBuf,
        record: PathBuf,
        error: String,
    },
    /// The record could not be read, so it could not be compared with the
    /// removed folder.
    Unreadable(String),
}

/// Forget the install record when the tree it points at was inside `removed_root`,
/// which the caller has just deleted.
///
/// Leaving the record would point Lemonade at files that no longer exist. Without
/// it Lemonade reports itself as not installed, which is the true state. Every
/// outcome that leaves the user with something to know is returned rather than
/// printed, so the uninstall report can carry it.
pub fn forget_install_record_inside(paths: &AppPaths, removed_root: &Path) -> RecordCleanup {
    forget_install_record_inside_with(paths, removed_root, |record| fs::remove_file(record))
}

/// [`forget_install_record_inside`] with the deletion injectable, so the failure
/// outcome can be tested without a file the OS refuses to delete.
fn forget_install_record_inside_with(
    paths: &AppPaths,
    removed_root: &Path,
    remove_record: impl FnOnce(&Path) -> std::io::Result<()>,
) -> RecordCleanup {
    let runtime_dir = match install_record(paths) {
        InstallRecord::NotRecorded => return RecordCleanup::NotAffected,
        InstallRecord::Unreadable(error) => return RecordCleanup::Unreadable(error),
        InstallRecord::Recorded { runtime_dir, .. } => runtime_dir,
    };
    if !runtime_path_is_same_or_inside(&runtime_dir, removed_root) {
        return RecordCleanup::NotAffected;
    }
    let record = manifest_path(paths);
    match remove_record(&record) {
        Ok(()) => RecordCleanup::Cleared(runtime_dir),
        Err(error) => RecordCleanup::Failed {
            runtime_dir,
            record,
            error: error.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::install::{LemonadeInstallManifest, write_manifest};
    use crate::sdk_root::OfferedSdk;

    fn paths_in(root: &Path) -> AppPaths {
        AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        }
    }

    /// Plant an extracted tree the way `prepare_embeddable` leaves one: the
    /// server binary, the version marker, and a llama.cpp backend folder.
    fn plant_current_tree(tree_root: &Path) {
        let runtime_dir = runtime_dir_in(tree_root);
        fs::create_dir_all(runtime_dir.join("bin").join("llamacpp").join("rocm-stable")).unwrap();
        fs::write(lemond_path_in(&runtime_dir), b"").unwrap();
        crate::install::record_runtime_version(&runtime_dir, rocm_deps::LEMONADE_VERSION).unwrap();
    }

    fn record_install_at(paths: &AppPaths, runtime_dir: &Path) {
        write_manifest(
            paths,
            &LemonadeInstallManifest {
                env_id: "lemonade-embeddable-test".to_owned(),
                version: rocm_deps::LEMONADE_VERSION.to_owned(),
                runtime_dir: runtime_dir.to_path_buf(),
                lemond: runtime_dir.join("lemond"),
                lemonade: runtime_dir.join("lemonade"),
                backend_recipe: "llamacpp".to_owned(),
                backend_name: "rocm".to_owned(),
                installed_at_unix_ms: 0,
            },
        )
        .unwrap();
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    /// The host-library refusal's last line follows the install's branch: no
    /// tree, or a tree of another version, would have been downloaded, so
    /// "Nothing was downloaded."; a tree of the pinned version would not, so
    /// the line says it was left in place instead.
    #[test]
    fn the_host_refusal_outcome_follows_whether_the_pinned_tree_is_in_place() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let base = install_tree_root(&paths, None);

        let fresh = pinned_tree_in_place(&paths, None);
        assert_eq!(fresh, None, "an empty folder has no tree in place");
        assert_eq!(
            host_refusal_outcome(fresh.as_deref()),
            "Nothing was downloaded."
        );

        plant_current_tree(&base);
        let runtime_dir = runtime_dir_in(&base);
        crate::install::record_runtime_version(&runtime_dir, "0.0.1").unwrap();
        assert_eq!(
            pinned_tree_in_place(&paths, None),
            None,
            "a tree of another version is replaced, so it counts as not in place"
        );

        crate::install::record_runtime_version(&runtime_dir, rocm_deps::LEMONADE_VERSION).unwrap();
        let in_place = pinned_tree_in_place(&paths, None);
        assert_eq!(in_place.as_deref(), Some(runtime_dir.as_path()));
        let outcome = host_refusal_outcome(in_place.as_deref());
        assert_eq!(
            outcome,
            format!(
                "Nothing was changed: the Lemonade {} already installed in {} stays as it \
                 is, but its server cannot start on this host either.",
                rocm_deps::LEMONADE_VERSION,
                runtime_dir.display()
            )
        );
        assert!(!outcome.contains("downloaded"), "{outcome}");
    }

    /// The release-test sequence: Lemonade installed into the data folder, then
    /// an SDK runtime activated, so the next install targets the runtime's own
    /// folder. The notice must name the new folder and the copy it is not reusing.
    #[test]
    fn a_new_location_is_announced_with_the_install_it_does_not_reuse() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let base = install_tree_root(&paths, None);
        plant_current_tree(&base);
        record_install_at(&paths, &runtime_dir_in(&base));
        let runtime_engines = temp.path().join("runtimes").join("key").join("engines");

        let preflight =
            plan_install_preflight(&paths, Some(&runtime_engines), false, |_| Some(100 * GIB))
                .expect("a folder with no Lemonade in it needs a full install");

        assert_eq!(preflight.target_root, runtime_engines.join("lemonade"));
        assert_eq!(preflight.other_install, Some(runtime_dir_in(&base)));
        assert!(
            preflight.other_install_listed,
            "the data folder's tree is listed"
        );
        let notice = preflight.notice_lines().join("\n");
        assert!(
            notice.contains(&preflight.target_root.display().to_string()),
            "{notice}"
        );
        assert!(
            notice.contains(
                "a download of up to about 4.4 GiB and up to about 25.0 GiB of disk space"
            ),
            "{notice}"
        );
        assert!(
            notice.contains("a smaller backend, if Lemonade picks one for this GPU, needs less"),
            "{notice}"
        );
        assert!(notice.contains("100.0 GiB free on that drive"), "{notice}");
        assert!(
            notice.contains(&format!(
                "Lemonade is already installed at {}; that copy is not reused",
                runtime_dir_in(&base).display()
            )),
            "{notice}"
        );
        assert_eq!(preflight.space_verdict(), SpaceVerdict::Fits);
    }

    /// A current tree with a backend is not a new install: nothing to announce,
    /// so a plain `rocm serve` on a ready host prints nothing extra.
    #[test]
    fn a_current_tree_is_not_announced() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let base = install_tree_root(&paths, None);
        plant_current_tree(&base);

        assert_eq!(plan_install_preflight(&paths, None, false, |_| None), None);
        // `--reinstall` wipes and re-extracts the same tree, so it is announced,
        // and the record pointing into that same tree is not "another" install.
        record_install_at(&paths, &runtime_dir_in(&base));
        let reinstall = plan_install_preflight(&paths, None, true, |_| None).unwrap();
        assert_eq!(reinstall.other_install, None);
        assert!(
            !reinstall
                .notice_lines()
                .join("\n")
                .contains("already installed"),
            "the tree being reinstalled must not be reported as a second copy"
        );
    }

    #[test]
    fn a_tree_without_a_backend_is_announced() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let base = install_tree_root(&paths, None);
        plant_current_tree(&base);
        fs::remove_dir_all(runtime_dir_in(&base).join("bin")).unwrap();

        assert!(plan_install_preflight(&paths, None, false, |_| None).is_some());
    }

    /// A record whose folder lost its install (a runtime uninstalled by a build
    /// that left the record behind) names nothing that is installed, so the
    /// notice must not claim a copy "is already installed" or "not reused".
    #[test]
    fn a_record_naming_a_folder_with_no_install_is_not_announced_as_a_copy() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let gone = temp.path().join("runtimes").join("removed").join("engines");
        record_install_at(
            &paths,
            &runtime_dir_in(&install_tree_root(&paths, Some(&gone))),
        );
        assert!(
            matches!(
                install_record(&paths),
                InstallRecord::Recorded {
                    holds_install: false,
                    ..
                }
            ),
            "the fixture must be a dangling record"
        );

        let preflight = plan_install_preflight(&paths, None, false, |_| Some(100 * GIB))
            .expect("an empty data folder needs a full install");

        assert_eq!(preflight.other_install, None);
        let notice = preflight.notice_lines().join("\n");
        assert!(!notice.contains("already installed"), "{notice}");
        assert!(!notice.contains("not reused"), "{notice}");
    }

    fn preflight_with(available: Option<u64>, replaced_bytes: u64) -> InstallPreflight {
        InstallPreflight {
            target_root: PathBuf::from("/data/engines/lemonade"),
            other_install: None,
            other_install_listed: false,
            replaced_bytes,
            available,
            sdk_offer: SdkOfferStatus::NotOffered,
        }
    }

    /// With an SDK offered the notice says so, with its version, and says what
    /// happens when its version is not the backend's: the sizes it still
    /// prints are those of Lemonade's own ROCm runtime, and that is what is
    /// downloaded then. Without one, nothing is said about an SDK.
    #[test]
    fn the_notice_says_when_the_active_sdk_is_offered_to_lemonade() {
        let without = preflight_with(Some(100 * GIB), 0).notice_lines().join("\n");
        assert!(!without.contains("ROCm SDK"), "{without}");

        let mut preflight = preflight_with(Some(100 * GIB), 0);
        preflight.sdk_offer = SdkOfferStatus::Offered(OfferedSdk {
            version: Some("10.1.0".to_owned()),
        });
        let notice = preflight.notice_lines().join("\n");
        assert!(
            notice.contains(
                "The active ROCm SDK (10.1.0) is offered to Lemonade as its ROCm runtime."
            ),
            "{notice}"
        );
        assert!(
            notice.contains("only the llama.cpp backend is downloaded"),
            "{notice}"
        );
        assert!(
            notice.contains("Lemonade downloads a ROCm runtime of its own"),
            "{notice}"
        );
        // The sizes line is still there, ahead of the line that qualifies it.
        let sizes = notice
            .find("a download of up to about")
            .expect("sizes line");
        let offered = notice.find("is offered to Lemonade").expect("offer line");
        assert!(sizes < offered, "{notice}");

        // A root accepted without a version file is offered without one, and
        // Lemonade takes such a root whatever its version: the line does not
        // threaten a download.
        preflight.sdk_offer = SdkOfferStatus::Offered(OfferedSdk { version: None });
        let notice = preflight.notice_lines().join("\n");
        assert!(
            notice.contains("The active ROCm SDK is offered to Lemonade"),
            "{notice}"
        );
        assert!(notice.contains("Lemonade takes it as it is"), "{notice}");
        assert!(
            !notice.contains("downloads a ROCm runtime of its own"),
            "{notice}"
        );
    }

    /// An SDK that could not be offered is said not to be reused, with the reason,
    /// and not said to be offered. This test checks the text the install prints.
    /// That the state it reports is recorded when staging fails is checked where
    /// the failure is produced, by
    /// `a_root_that_cannot_be_staged_leaves_rocm_path_at_the_sdk` in `process.rs`,
    /// which asserts the state and prints nothing.
    #[test]
    fn the_notice_says_when_the_active_sdk_could_not_be_offered() {
        let mut preflight = preflight_with(Some(100 * GIB), 0);
        preflight.sdk_offer = SdkOfferStatus::Failed("no room to stage".to_owned());
        let notice = preflight.notice_lines().join("\n");
        assert!(
            notice.contains(
                "Lemonade will not reuse the active ROCm SDK (no room to stage), so it downloads a ROCm runtime of its own."
            ),
            "{notice}"
        );
        assert!(!notice.contains("is offered to Lemonade"), "{notice}");
    }

    /// The low-space warnings quote what a fresh ROCm runtime costs, so with an
    /// SDK offered they say it may be spared; without one they do not.
    #[test]
    fn the_low_space_warnings_say_the_active_sdk_may_spare_the_runtime() {
        let warning_for = |offered: bool, available: u64| {
            let mut preflight = preflight_with(Some(available), 0);
            if offered {
                preflight.sdk_offer = SdkOfferStatus::Offered(OfferedSdk {
                    version: Some("10.1.0".to_owned()),
                });
            }
            let SpaceVerdict::Tight(warning) = preflight.space_verdict() else {
                panic!("{available} bytes is below the sizes quoted");
            };
            warning
        };
        // Below the download, and between the download and the finished tree.
        for available in [2 * GIB, 10 * GIB] {
            assert!(
                warning_for(true, available).ends_with("may spare Lemonade."),
                "{available}"
            );
            assert!(
                !warning_for(false, available).contains("may spare Lemonade"),
                "{available}"
            );
        }
    }

    /// Only the one figure that holds for every backend can refuse: the backend
    /// is chosen after this runs, and a host Lemonade gives a smaller backend
    /// must not be turned away for a download it does not need.
    #[test]
    fn only_space_below_the_smallest_install_refuses_and_less_than_the_rocm_backend_warns() {
        const MIB: u64 = 1024 * 1024;
        let preflight = |available| preflight_with(available, 0);
        let SpaceVerdict::Refuse(message) = preflight(Some(2 * MIB)).space_verdict() else {
            panic!("2 MiB cannot hold the Lemonade archive and its extracted files");
        };
        assert!(
            message.contains("not enough free disk space to install Lemonade:"),
            "{message}"
        );
        assert!(message.contains("Nothing was downloaded."), "{message}");
        // The old folder is still on the drive while the new tree is extracted
        // beside it, so its space does not lift the refusal.
        assert!(matches!(
            preflight_with(Some(2 * MIB), 30 * GIB).space_verdict(),
            SpaceVerdict::Refuse(_)
        ));

        // Room for Lemonade itself but not for the ROCm backend download: warned
        // and allowed, because a smaller backend may still fit.
        for available in [200 * MIB, 2 * GIB] {
            let SpaceVerdict::Tight(warning) = preflight(Some(available)).space_verdict() else {
                panic!("{available} bytes is below the ROCm backend download: warn, not refuse");
            };
            assert!(
                warning.contains("if Lemonade picks a smaller backend for this GPU it may fit"),
                "{warning}"
            );
        }
        // Room for the download but not the finished tree.
        let SpaceVerdict::Tight(warning) = preflight(Some(10 * GIB)).space_verdict() else {
            panic!("10 GiB is below the finished install: warn");
        };
        assert!(!warning.contains("smaller backend"), "{warning}");
        assert_eq!(
            preflight(Some(40 * GIB)).space_verdict(),
            SpaceVerdict::Fits
        );
        assert_eq!(preflight(None).space_verdict(), SpaceVerdict::Fits);
    }

    /// The notice and both warnings describe the same download and the same
    /// disk use, so they must print the same figures. The margin is for the
    /// comparison only: with it printed, the notice said 4.4 GiB and the warning
    /// about 4.8 GiB for the same backend.
    #[test]
    fn the_notice_and_the_warnings_print_the_same_download_and_disk_figures() {
        let notice = preflight_with(Some(100 * GIB), 0).notice_lines().join("\n");
        let SpaceVerdict::Tight(download_warning) =
            preflight_with(Some(2 * GIB), 0).space_verdict()
        else {
            panic!("2 GiB is below the ROCm backend download");
        };
        let SpaceVerdict::Tight(disk_warning) = preflight_with(Some(10 * GIB), 0).space_verdict()
        else {
            panic!("10 GiB is below the finished install");
        };

        // Derived from the constants, not retyped: if the notice or a warning
        // ever prints a different number, one of these fails.
        let download = format_bytes(FRESH_INSTALL_DOWNLOAD_BYTES);
        let disk = format_bytes(FRESH_INSTALL_DISK_BYTES);
        assert!(
            notice.contains(&format!("a download of up to about {download}")),
            "{notice}"
        );
        assert!(
            notice.contains(&format!("up to about {disk} of disk space")),
            "{notice}"
        );
        assert!(
            download_warning.contains(&format!("a download of up to about {download}")),
            "{download_warning}"
        );
        assert!(
            disk_warning.contains(&format!("up to about {disk} needed")),
            "{disk_warning}"
        );
        // And the margin-inflated values are not what is shown.
        let inflated_download = format_bytes(rocm_core::with_margin(FRESH_INSTALL_DOWNLOAD_BYTES));
        let inflated_disk = format_bytes(rocm_core::with_margin(FRESH_INSTALL_DISK_BYTES));
        assert_ne!(inflated_download, download);
        assert_ne!(inflated_disk, disk);
        assert!(
            !download_warning.contains(&inflated_download),
            "{download_warning}"
        );
        assert!(!disk_warning.contains(&inflated_disk), "{disk_warning}");
        // The figures themselves, so a constant change is a visible edit here too.
        assert_eq!((download.as_str(), disk.as_str()), ("4.4 GiB", "25.0 GiB"));
    }

    /// An install that replaces the existing runtime folder removes it once the
    /// new embeddable tree is swapped in (`swap_in_runtime`), before the backend
    /// downloads (`prepare_embeddable` removes the whole folder, backends
    /// included), so its space is normally free by then. The preflight sizes that folder,
    /// counts it for the backend warnings, and says so; an install that keeps
    /// the tree frees nothing.
    #[test]
    fn a_reinstall_counts_the_space_of_the_install_it_replaces() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let tree = install_tree_root(&paths, None);
        plant_current_tree(&tree);
        let payload = runtime_dir_in(&tree)
            .join("bin")
            .join("llamacpp")
            .join("rocm-stable");
        fs::write(payload.join("payload.bin"), vec![0_u8; 123_456]).unwrap();

        let reinstall = plan_install_preflight(&paths, None, true, |_| Some(2 * GIB)).unwrap();
        assert!(
            reinstall.replaced_bytes >= 123_456,
            "{}",
            reinstall.replaced_bytes
        );
        let notice = reinstall.notice_lines().join("\n");
        assert!(
            notice.contains(&format!(
                "The existing Lemonade install here ({}) is replaced once the new one is extracted beside it, and that space is counted as free for the backend.",
                format_bytes(reinstall.replaced_bytes)
            )),
            "{notice}"
        );

        // A current tree whose backend is missing is topped up, not wiped.
        fs::remove_dir_all(runtime_dir_in(&tree).join("bin")).unwrap();
        let kept = plan_install_preflight(&paths, None, false, |_| Some(2 * GIB)).unwrap();
        assert_eq!(kept.replaced_bytes, 0);
        assert!(
            !kept
                .notice_lines()
                .join("\n")
                .contains("The existing Lemonade install here")
        );

        // The verdict counts it: 2 GiB free warns for the ROCm backend, but the
        // same drive with a 24 GiB install about to be deleted does not.
        assert!(matches!(
            preflight_with(Some(2 * GIB), 0).space_verdict(),
            SpaceVerdict::Tight(_)
        ));
        assert_eq!(
            preflight_with(Some(2 * GIB), 30 * GIB).space_verdict(),
            SpaceVerdict::Fits
        );
        // When it still does not fit, the warning shows the figure compared.
        let SpaceVerdict::Tight(warning) = preflight_with(Some(GIB), 2 * GIB).space_verdict()
        else {
            panic!("3 GiB is below the ROCm backend download");
        };
        assert!(
            warning.contains("3.0 GiB will be free on the drive holding /data/engines/lemonade once the existing install there is replaced"),
            "{warning}"
        );
    }

    /// The notice points at `rocm storage` only for a copy storage lists: the
    /// data folder's tree and trees inside registered ROCm installs. A recorded
    /// install anywhere else is announced without the pointer, which would be
    /// false for it.
    #[test]
    fn the_storage_pointer_is_only_given_for_a_copy_storage_lists() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let target = temp.path().join("target").join("engines");
        let notice_for = |paths: &AppPaths| {
            let preflight = plan_install_preflight(paths, Some(&target), false, |_| None).unwrap();
            (
                preflight.other_install_listed,
                preflight.notice_lines().join("\n"),
            )
        };

        // 1. In the data folder: listed.
        let base = install_tree_root(&paths, None);
        plant_current_tree(&base);
        record_install_at(&paths, &runtime_dir_in(&base));
        let (listed, notice) = notice_for(&paths);
        assert!(
            listed
                && notice
                    .contains("that copy is not reused for this location. See `rocm storage`."),
            "{notice}"
        );

        // 2. Inside a registered ROCm install: listed.
        let registered = temp.path().join("runtimes").join("registered");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry).unwrap();
        fs::write(
            registry.join("registered.json"),
            serde_json::json!({ "runtime_key": "registered", "install_root": registered })
                .to_string(),
        )
        .unwrap();
        let in_runtime = install_tree_root(&paths, Some(&registered.join("engines")));
        plant_current_tree(&in_runtime);
        record_install_at(&paths, &runtime_dir_in(&in_runtime));
        let (listed, notice) = notice_for(&paths);
        assert!(listed && notice.contains("See `rocm storage`."), "{notice}");

        // 3. Anywhere else: announced, not pointed at.
        let elsewhere =
            install_tree_root(&paths, Some(&temp.path().join("custom").join("engines")));
        plant_current_tree(&elsewhere);
        record_install_at(&paths, &runtime_dir_in(&elsewhere));
        let (listed, notice) = notice_for(&paths);
        assert!(!listed, "{notice}");
        assert!(
            notice.contains(&format!(
                "Lemonade is already installed at {}",
                runtime_dir_in(&elsewhere).display()
            )),
            "{notice}"
        );
        assert!(!notice.contains("rocm storage"), "{notice}");
    }

    /// A runtime uninstall deletes the runtime's folder, Lemonade tree included.
    /// The record pointing into it is forgotten; one pointing elsewhere is kept.
    #[test]
    fn the_record_is_forgotten_only_when_its_tree_was_removed() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let runtime_root = temp.path().join("runtimes").join("key");
        let per_runtime = install_tree_root(&paths, Some(&runtime_root.join("engines")));
        record_install_at(&paths, &runtime_dir_in(&per_runtime));

        let other_runtime = temp.path().join("runtimes").join("other");
        assert_eq!(
            forget_install_record_inside(&paths, &other_runtime),
            RecordCleanup::NotAffected
        );
        assert!(recorded_runtime_dir(&paths).is_some());

        assert_eq!(
            forget_install_record_inside(&paths, &runtime_root),
            RecordCleanup::Cleared(runtime_dir_in(&per_runtime))
        );
        assert_eq!(recorded_runtime_dir(&paths), None);
        assert!(!manifest_path(&paths).exists());
        // Nothing recorded: nothing to forget.
        assert_eq!(
            forget_install_record_inside(&paths, &runtime_root),
            RecordCleanup::NotAffected
        );
    }

    /// The folder is already gone when the record is cleared, so a failed
    /// deletion leaves Lemonade pointing at nothing. That has to come back to
    /// the caller with the record's path, not vanish into a log line.
    #[test]
    fn a_record_that_cannot_be_deleted_is_reported_not_swallowed() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let runtime_root = temp.path().join("runtimes").join("key");
        let per_runtime = install_tree_root(&paths, Some(&runtime_root.join("engines")));
        record_install_at(&paths, &runtime_dir_in(&per_runtime));

        let outcome = forget_install_record_inside_with(&paths, &runtime_root, |_| {
            Err(std::io::Error::other("sharing violation"))
        });

        assert_eq!(
            outcome,
            RecordCleanup::Failed {
                runtime_dir: runtime_dir_in(&per_runtime),
                record: manifest_path(&paths),
                error: "sharing violation".to_owned(),
            }
        );
        assert!(manifest_path(&paths).exists(), "the record was not deleted");

        // The uninstall report tells the user to delete that record. Doing so must
        // clear the condition: Lemonade is then simply not recorded.
        fs::remove_file(manifest_path(&paths)).unwrap();
        assert_eq!(install_record(&paths), InstallRecord::NotRecorded);
        assert_eq!(recorded_runtime_dir(&paths), None);
    }

    /// An unparseable record is not "no record": it may well name the removed
    /// folder, and the caller must be told it could not be checked.
    #[test]
    fn an_unreadable_record_is_distinct_from_no_record() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        assert_eq!(install_record(&paths), InstallRecord::NotRecorded);

        let record = manifest_path(&paths);
        fs::create_dir_all(record.parent().unwrap()).unwrap();
        fs::write(&record, b"{ not json").unwrap();

        let InstallRecord::Unreadable(error) = install_record(&paths) else {
            panic!("a corrupt record must not read as NotRecorded");
        };
        assert!(error.contains("runtime.json"), "{error}");
        assert_eq!(recorded_runtime_dir(&paths), None);
        assert!(matches!(
            forget_install_record_inside(&paths, temp.path()),
            RecordCleanup::Unreadable(_)
        ));
        assert!(record.exists(), "an unreadable record must be left alone");
    }

    /// A record whose runtime folder lost its server binary names an install
    /// that is not there; `holds_install` is what lets the storage report say so.
    #[test]
    fn a_record_reports_whether_its_folder_still_holds_an_install() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let tree = install_tree_root(&paths, None);
        record_install_at(&paths, &runtime_dir_in(&tree));
        assert_eq!(
            install_record(&paths),
            InstallRecord::Recorded {
                runtime_dir: runtime_dir_in(&tree),
                holds_install: false
            }
        );
        plant_current_tree(&tree);
        assert_eq!(
            install_record(&paths),
            InstallRecord::Recorded {
                runtime_dir: runtime_dir_in(&tree),
                holds_install: true
            }
        );
    }

    /// `rocm runtimes uninstall` tells a user whose install record cannot be read
    /// to run a plain `rocm engines install lemonade`. That is only true if the
    /// install path overwrites the record without reading it and keeps the
    /// current tree, so this runs the real record-writing sequence
    /// (`install_and_record`, with nothing to download) over a corrupt record and
    /// asserts the state it leaves: a readable record naming an install that is
    /// there, and the tree untouched (a `--reinstall` would have wiped it).
    #[test]
    fn a_plain_install_replaces_a_corrupt_record_and_keeps_the_current_tree() {
        let temp = tempfile::tempdir().unwrap();
        let paths = paths_in(temp.path());
        let tree = install_tree_root(&paths, None);
        plant_current_tree(&tree);
        let runtime_dir = runtime_dir_in(&tree);
        fs::write(
            crate::install::lemonade_path_in(&runtime_dir),
            b"fake lemonade",
        )
        .unwrap();
        let sentinel = runtime_dir
            .join("bin")
            .join("llamacpp")
            .join("backend.sentinel");
        fs::write(&sentinel, b"a backend already installed").unwrap();

        let record = crate::install::manifest_path(&paths);
        fs::create_dir_all(record.parent().unwrap()).unwrap();
        fs::write(&record, b"{ not json").unwrap();
        assert!(matches!(
            install_record(&paths),
            InstallRecord::Unreadable(_)
        ));

        let archive = b"never parsed: the tree is current, so nothing is extracted";
        let sha256 = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(archive));
        let (manifest, _) = crate::install_and_record(
            &paths,
            None,
            false,
            |paths, env_root, reinstall| {
                crate::install::prepare_embeddable_with(
                    paths,
                    env_root,
                    reinstall,
                    rocm_deps::LEMONADE_VERSION,
                    &sha256,
                    |_, destination| {
                        fs::write(destination, archive)?;
                        Ok(())
                    },
                )
            },
            |_, _| Ok(None),
        )
        .expect("a plain install over a corrupt record succeeds");

        assert_eq!(
            install_record(&paths),
            InstallRecord::Recorded {
                runtime_dir: runtime_dir.clone(),
                holds_install: true
            },
            "the corrupt record was not replaced"
        );
        assert_eq!(manifest.runtime_dir, runtime_dir);
        assert!(
            sentinel.is_file(),
            "a plain install must keep the current tree"
        );
    }
}
