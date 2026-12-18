// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The embeddable Lemonade runtime: download, extraction and manifest persistence, plus the
//! `LemonadeRuntime` handle and `resolve_runtime` over the persisted manifest.
//!
//! The download reports how much has arrived through `rocm_core::step_progress`. The new tree
//! is built in a staging directory beside `runtime/` and swapped in only after extraction
//! succeeds, under a `StepProgress` heartbeat. The pinned archives' digests and what the
//! Linux `lemond` needs from the host (`LINUX_LEMOND_NEEDS`) are recorded here.
//!
//! `LemonadeRuntime` and `resolve_runtime` are defined here, not in `backend_alignment`, so a
//! module that needs the persisted manifest can import this one without importing
//! `backend_alignment`.

use anyhow::{Context, Result, bail};
use rocm_core::step_progress::{ProgressConfig, StepProgress};
use rocm_core::{
    AppPaths, download_file_to_path_with_progress, normalize_runtime_path_for_host,
    runtime_is_windows,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::archive_cache::ensure_cached_archive;
use crate::archive_extract::{copy_tree, extract_archive};
use crate::{ENGINE_NAME, LLAMACPP_RECIPE, ROCM_BACKEND_NAME, current_unix_millis};

/// Records the extracted embeddable version inside the runtime tree itself
/// (not the CLI's own manifest) so the version check survives even when the
/// manifest lives under a data dir that is not shared with the runtime tree
/// (e.g. each e2e scenario's isolated data dir vs. a shared runtime tree).
/// Living inside `runtime_dir` rather than beside it also means replacing the
/// tree replaces the marker in the same operation — "marker present implies
/// extraction completed" holds by construction. Without this marker,
/// [`prepare_embeddable`] can never prove the shared tree is already current,
/// wipes it, and re-extracts on every call — destroying any llama.cpp backend
/// installed into it in the process.
const RUNTIME_VERSION_MARKER: &str = "runtime-version.txt";

/// How deep the extracted tree is searched for the embeddable root before the
/// search gives up. Official archives place the root at the top level, so this
/// only bounds the work spent looking; exceeding it is not an error.
const MAX_EMBEDDABLE_SEARCH_DEPTH: usize = 4;

/// Digests of the pinned embeddable archives. Unlike the archive names and
/// URLs, these cannot be derived from the version in `runtime-deps.toml`: each
/// release has its own digest, so bumping the pin means recording the new pair
/// here as well.
const EMBEDDABLE_WINDOWS_SHA256: &str =
    "1bfa0673cc5e3a4c7ae69c0294331318eac2f200c2f525a478949000fc3070c7";
const EMBEDDABLE_LINUX_SHA256: &str =
    "ce6e044b8fa81040a9b0a7fdd8b41054629bdba905cb8a864fe04b0c9aa289a1";

/// What the `lemond` in the pinned Linux archive needs from the host, read with
/// `objdump -T lemond` (the newest `GLIBC_*` and `OPENSSL_*` versions listed).
/// A host older than either is refused before download and before `lemond`
/// starts; see [`crate::host_libraries`]. Like the digests, these belong to one
/// release: re-read them on every bump and record that archive's digest here,
/// which a unit test holds equal to [`EMBEDDABLE_LINUX_SHA256`]. A release can
/// raise them: the `lemond` of Lemonade 2026.45.3 and 2026.46.2 needs glibc 2.43
/// and OpenSSL 3.2.0, which Ubuntu 24.04 does not have
/// (<https://github.com/lemonade-sdk/lemonade/issues/4123>), so neither was
/// pinned. 2026.47.1 is built on Ubuntu 24.04 again and needs what 2026.44.1 did.
#[cfg(any(target_os = "linux", test))]
pub(crate) const LINUX_LEMOND_NEEDS: crate::host_libraries::LemondHostNeeds =
    crate::host_libraries::LemondHostNeeds {
        archive_sha256: "ce6e044b8fa81040a9b0a7fdd8b41054629bdba905cb8a864fe04b0c9aa289a1",
        glibc: "2.38",
        openssl: "3.0.0",
    };

/// Embeddable asset token and archive extension for the host this adapter runs
/// on. Only `windows-x64` and `ubuntu-x64` are wired up here; the release also
/// publishes `macos-arm64` and `ubuntu-arm64`, which this adapter never selects.
const fn embeddable_os_arch() -> (&'static str, &'static str) {
    if runtime_is_windows() {
        ("windows-x64", "zip")
    } else {
        ("ubuntu-x64", "tar.gz")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LemonadeInstallManifest {
    pub(crate) env_id: String,
    pub(crate) version: String,
    pub(crate) runtime_dir: PathBuf,
    pub(crate) lemond: PathBuf,
    pub(crate) lemonade: PathBuf,
    pub(crate) backend_recipe: String,
    pub(crate) backend_name: String,
    pub(crate) installed_at_unix_ms: u128,
}

/// Whether the embeddable archive must be extracted over the runtime tree.
///
/// Pure so the upgrade case is testable without a real archive. `installed`
/// is the version recorded for the tree already on disk, if any.
pub(crate) fn needs_extraction(
    reinstall: bool,
    installed: Option<&str>,
    wanted: &str,
    server_present: bool,
) -> bool {
    reinstall || !server_present || installed != Some(wanted)
}

/// The Lemonade runtime version last extracted into `runtime_dir`, if any.
pub(crate) fn installed_runtime_version(runtime_dir: &Path) -> Option<String> {
    fs::read_to_string(runtime_dir.join(RUNTIME_VERSION_MARKER))
        .ok()
        .map(|s| s.trim().to_owned())
}

/// Record `version` as installed into `runtime_dir`. Marker lives inside
/// `runtime_dir` (not beside it) so it is swapped out together with the tree it
/// describes — "marker present
/// implies extraction completed" holds by construction, with no separate
/// bookkeeping to keep in sync.
pub(crate) fn record_runtime_version(runtime_dir: &Path, version: &str) -> Result<()> {
    fs::write(runtime_dir.join(RUNTIME_VERSION_MARKER), version).with_context(|| {
        format!(
            "failed to record installed Lemonade runtime version under {}",
            runtime_dir.display()
        )
    })
}

pub(crate) fn prepare_embeddable(
    paths: &AppPaths,
    env_root: Option<&Path>,
    reinstall: bool,
) -> Result<LemonadeInstallManifest> {
    prepare_embeddable_with(
        paths,
        env_root,
        reinstall,
        rocm_deps::LEMONADE_VERSION,
        embeddable_archive_sha256(),
        download_file,
    )
}

/// Same as [`prepare_embeddable`], but with the archive version, its expected
/// sha256, and the download step all injectable — the seam a test uses to
/// exercise the real decision of which source `installed_version` trusts,
/// rather than reimplementing that decision inline.
pub(crate) fn prepare_embeddable_with<F>(
    paths: &AppPaths,
    env_root: Option<&Path>,
    reinstall: bool,
    version: &str,
    expected_sha256: &str,
    download: F,
) -> Result<LemonadeInstallManifest>
where
    F: FnMut(&str, &Path) -> Result<()>,
{
    prepare_embeddable_with_progress(
        paths,
        env_root,
        reinstall,
        version,
        expected_sha256,
        download,
        || StepProgress::start(EXTRACTION_LABEL),
    )
}

const EXTRACTION_LABEL: &str = "Extracting the Lemonade engine";

/// [`prepare_embeddable_with`] with the extraction's progress report supplied by the
/// caller: `start_extraction_progress` runs when an extraction begins and the value
/// it returns is dropped when the extraction ends, as [`StepProgress`] is, so a test
/// sees when the report starts and stops without waiting for a real heartbeat.
pub(crate) fn prepare_embeddable_with_progress<F, P, G>(
    paths: &AppPaths,
    env_root: Option<&Path>,
    reinstall: bool,
    version: &str,
    expected_sha256: &str,
    download: F,
    start_extraction_progress: P,
) -> Result<LemonadeInstallManifest>
where
    F: FnMut(&str, &Path) -> Result<()>,
    P: FnOnce() -> G,
{
    let root = lemonade_root(paths, env_root);
    let version = version.to_owned();
    let archive_name = embeddable_archive_name(&version);
    let archive_url = embeddable_url(&version);
    let downloads = root.join("downloads");
    let archive = downloads.join(&archive_name);
    fs::create_dir_all(&downloads)?;
    // Held until the archive bytes have been extracted and copied out: the
    // verified bytes and the extracted bytes must be the same read.
    let archive_guard = ensure_cached_archive(&archive_url, &archive, expected_sha256, download)?;
    let runtime_dir = runtime_dir_in(&root);
    // The runtime directory is not version-scoped, so a bump downloads a new
    // archive into a tree that already holds `lemond` from the previous
    // version. Without comparing versions the extraction would be skipped and
    // the old binaries reported as the new version.
    //
    // The version is read from a marker inside `runtime_dir` (the same shared
    // tree it describes), not from the CLI's own manifest: the manifest lives
    // under `paths` (the per-invocation data dir), which is not guaranteed to
    // be the same data dir that last extracted into this `runtime_dir` (e.g.
    // each e2e scenario gets an isolated data dir but shares one runtime
    // tree). Sourcing the check from the isolated manifest would report
    // "unknown version" on every call, wipe the shared tree, and re-extract
    // over it — destroying any llama.cpp backend already installed there.
    let installed_version = installed_runtime_version(&runtime_dir);
    if needs_extraction(
        reinstall,
        installed_version.as_deref(),
        &version,
        lemond_path_in(&runtime_dir).is_file(),
    ) {
        let extract_root = root
            .join("extract")
            .join(format!("{}", current_unix_millis()));
        let staging_dir = staging_dir_for(&runtime_dir);
        // Extraction reports no bytes, so the heartbeat is what keeps a slow
        // disk from looking like a hang. It stops when this block ends.
        let _extracting = start_extraction_progress();
        // The new tree is built beside `runtime_dir` and swapped in only once
        // it is complete, so a failed extraction or copy leaves the installed
        // runtime as it was.
        let staged = stage_runtime(&archive, &extract_root, &staging_dir, &version);
        fs::remove_dir_all(&extract_root).ok();
        if let Err(err) = staged {
            fs::remove_dir_all(&staging_dir).ok();
            return Err(err);
        }
        swap_in_runtime(&staging_dir, &runtime_dir)?;
    }
    drop(archive_guard);
    let lemond = lemond_path_in(&runtime_dir);
    let lemonade = lemonade_path_in(&runtime_dir);
    if !lemond.is_file() || !lemonade.is_file() {
        bail!(
            "Lemonade embeddable extraction did not produce lemonade/lemond binaries in {}",
            runtime_dir.display()
        );
    }
    Ok(LemonadeInstallManifest {
        env_id: format!("lemonade-embeddable-{version}"),
        version,
        runtime_dir,
        lemond,
        lemonade,
        backend_recipe: LLAMACPP_RECIPE.to_owned(),
        // Resolved during install once Lemonade reports per-GPU backend support.
        backend_name: ROCM_BACKEND_NAME.to_owned(),
        installed_at_unix_ms: current_unix_millis(),
    })
}

/// Where a new runtime tree is built before it replaces `runtime_dir`: a
/// sibling, so the final rename never crosses a filesystem.
pub(crate) fn staging_dir_for(runtime_dir: &Path) -> PathBuf {
    runtime_dir.with_file_name("runtime.staging")
}

/// Where the runtime being replaced is parked while the new one is moved in.
pub(crate) fn previous_dir_for(runtime_dir: &Path) -> PathBuf {
    runtime_dir.with_file_name("runtime.previous")
}

/// Extracts `archive` and builds the complete runtime tree, version marker
/// included, in `staging_dir`. Touches nothing outside `extract_root` and
/// `staging_dir`; the caller removes `extract_root` either way and
/// `staging_dir` when this fails.
fn stage_runtime(
    archive: &Path,
    extract_root: &Path,
    staging_dir: &Path,
    version: &str,
) -> Result<()> {
    // A leftover from an interrupted run; `copy_tree` needs the path free.
    if staging_dir.exists() {
        fs::remove_dir_all(staging_dir)
            .with_context(|| format!("failed to clear {}", staging_dir.display()))?;
    }
    fs::create_dir_all(extract_root)?;
    extract_archive(archive, extract_root)?;
    let embeddable_root = find_embeddable_root(extract_root)?;
    copy_tree(&embeddable_root, staging_dir)?;
    record_runtime_version(staging_dir, version)
}

/// Replaces `runtime_dir` with the finished tree in `staging_dir`. The old tree
/// is renamed aside rather than deleted first, so a rename that fails puts it
/// back, and it is removed only after the new one is in place. An old tree
/// already aside while `runtime_dir` is missing (a swap interrupted between its
/// two renames) is kept as the one to put back rather than cleared. Removes
/// `staging_dir` on every failure except one that leaves the old tree only in
/// `runtime.previous`, where the new tree is kept beside it.
///
/// `runtime.staging` and `runtime.previous` are not scoped to a version, and
/// only the per-archive lock (`archive_guard`), which is per version, is held
/// across staging and the swap. A second process installing a different
/// version at the same time can therefore delete this process's
/// `runtime.staging` as a leftover, or read its in-flight swap as an
/// interrupted one. Between the two renames `runtime_dir` does not exist, so
/// any other reader of the tree (a running server, `rocm storage`) can also
/// find it missing for that moment. Both stay accepted, unrecovered
/// limitations; the window is one rename, not the whole extraction.
fn swap_in_runtime(staging_dir: &Path, runtime_dir: &Path) -> Result<()> {
    swap_in_runtime_with(staging_dir, runtime_dir, |from, to| fs::rename(from, to))
}

/// [`swap_in_runtime`] with the rename injectable, so a test can fail any one
/// of its renames, which a real filesystem does not do on demand.
fn swap_in_runtime_with(
    staging_dir: &Path,
    runtime_dir: &Path,
    rename: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let warning = swap_in_runtime_using(staging_dir, runtime_dir, rename, |dir| {
        fs::remove_dir_all(dir)
    })?;
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    Ok(())
}

/// The swap itself. Returns the warning for an old tree that could not be
/// removed once the new one was in place, so a test can see it and the tree
/// state it leaves; `remove` is injectable for the same reason as `rename`.
fn swap_in_runtime_using(
    staging_dir: &Path,
    runtime_dir: &Path,
    mut rename: impl FnMut(&Path, &Path) -> std::io::Result<()>,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<Option<String>> {
    let previous_dir = previous_dir_for(runtime_dir);
    if runtime_dir.exists() {
        let moved_aside = (|| -> Result<()> {
            if previous_dir.exists() {
                fs::remove_dir_all(&previous_dir).with_context(|| {
                    format!(
                        "failed to clear {}; the installed runtime was left as it is",
                        previous_dir.display()
                    )
                })?;
            }
            rename(runtime_dir, &previous_dir).with_context(|| {
                format!(
                    "failed to move the installed runtime {} aside; it was left as it is",
                    runtime_dir.display()
                )
            })
        })();
        if let Err(err) = moved_aside {
            fs::remove_dir_all(staging_dir).ok();
            return Err(err);
        }
    }
    // What a failed final rename has to put back: set whenever the old tree is
    // aside, whether this call put it there or an interrupted one did.
    let fallback = previous_dir.exists();
    if let Err(err) = rename(staging_dir, runtime_dir) {
        let restored = fallback && rename(&previous_dir, runtime_dir).is_ok();
        let kept_aside = fallback && !restored;
        if !kept_aside {
            fs::remove_dir_all(staging_dir).ok();
        }
        return Err(err).with_context(|| {
            let state = if restored {
                "; the installed runtime was restored".to_owned()
            } else if kept_aside {
                format!(
                    "; the installed runtime could not be put back and is in {}: rename it to {} to recover it",
                    previous_dir.display(),
                    runtime_dir.display()
                )
            } else {
                String::new()
            };
            format!(
                "failed to move the new runtime into {}{state}",
                runtime_dir.display()
            )
        });
    }
    // Nothing was moved aside on a fresh install, so there is nothing to remove.
    Ok(if fallback {
        remove_previous_runtime(&previous_dir, remove)
    } else {
        None
    })
}

/// Removes the old runtime the swap left in `previous_dir`. The new runtime is
/// already in place, so a failure here does not fail the install (a file held
/// open or a scanner can block it); the returned warning says the old tree is
/// still on the drive.
fn remove_previous_runtime(
    previous_dir: &Path,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Option<String> {
    let err = remove(previous_dir).err()?;
    Some(format!(
        "warning: the new Lemonade runtime is in place, but the previous one in {} could not be removed ({err}); delete it to free its space",
        previous_dir.display()
    ))
}

pub(crate) fn manifest_path(paths: &AppPaths) -> PathBuf {
    paths.engine_install_manifest_path(ENGINE_NAME)
}

pub(crate) fn lemonade_root(paths: &AppPaths, env_root: Option<&Path>) -> PathBuf {
    env_root.map_or_else(
        || paths.engine_dir(ENGINE_NAME),
        |root| normalize_runtime_path_for_host(root).join(ENGINE_NAME),
    )
}

pub(crate) fn runtime_dir_in(root: &Path) -> PathBuf {
    root.join("runtime")
}

pub(crate) fn read_manifest(paths: &AppPaths) -> Result<LemonadeInstallManifest> {
    let path = manifest_path(paths);
    let bytes = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("failed to parse {}", path.display()))
}

pub(crate) fn write_manifest(paths: &AppPaths, manifest: &LemonadeInstallManifest) -> Result<()> {
    let path = manifest_path(paths);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, serde_json::to_vec_pretty(manifest)?)?;
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct LemonadeRuntime {
    pub(crate) manifest: LemonadeInstallManifest,
}

pub(crate) fn resolve_runtime() -> Result<LemonadeRuntime> {
    let paths = AppPaths::discover()?;
    let manifest = read_manifest(&paths)?;
    if !manifest.lemond.is_file() {
        bail!(
            "Lemonade runtime is missing {}; run `rocm engines install lemonade`",
            manifest.lemond.display()
        );
    }
    Ok(LemonadeRuntime { manifest })
}

/// Put `resources/backend_versions.json` back to what the cached embeddable
/// archive ships. Returns `None` when the file already held the packaged
/// values, and otherwise a [`PinFileBackup`] that puts the previous bytes back.
///
/// That file is the one piece of the extracted tree rocm-cli itself edits (ROCm
/// backend alignment pins a ROCm version and a llama.cpp build into it), and
/// the edit outlives the process: the runtime tree is shared and is only
/// re-extracted on a version change or `--reinstall`. A pin kept from an
/// earlier successful alignment can therefore name assets that have since
/// been withdrawn, and nothing but this restore (or a full `--reinstall`)
/// clears it. Only that one file is rewritten, so backends already installed
/// in the tree, and any server running from it, are left alone.
///
/// This runs only after an install has already failed, so it never downloads:
/// the archive is read from the cache `prepare_embeddable_with` filled earlier
/// in the same install, and its digest is verified before any byte of it is
/// trusted. When the cached archive is gone or does not verify, this fails and
/// the caller reports the original install error.
///
/// The pin file is read only after the archive work is done, immediately
/// before the rewrite, so a pin another process wrote in the meantime is
/// neither overwritten blindly nor missing from the backup.
pub(crate) fn restore_packaged_backend_versions(
    manifest: &LemonadeInstallManifest,
    resource: &str,
) -> Result<Option<PinFileBackup>> {
    restore_packaged_backend_versions_with(manifest, resource, embeddable_archive_sha256(), || {})
}

/// [`restore_packaged_backend_versions`] with the archive digest injectable.
/// `after_archive` runs once the archive work is done and before the pin file
/// is read; tests use it to stand in for a writer that gets in between.
fn restore_packaged_backend_versions_with(
    manifest: &LemonadeInstallManifest,
    resource: &str,
    expected_sha256: &str,
    after_archive: impl FnOnce(),
) -> Result<Option<PinFileBackup>> {
    let root = manifest
        .runtime_dir
        .parent()
        .context("Lemonade runtime directory has no parent to hold its archive cache")?;
    let archive = root
        .join("downloads")
        .join(embeddable_archive_name(&manifest.version));
    let target = manifest.runtime_dir.join(resource);

    // Checked first so that a missing cache creates nothing at all.
    if !archive.is_file() {
        bail!(
            "the embeddable archive is not cached at {}; not downloading it while recovering from a failed install",
            archive.display()
        );
    }
    // The download step can only fail: a cached archive that does not verify is
    // dropped by `ensure_cached_archive` and is not replaced from the network.
    let guard = ensure_cached_archive("", &archive, expected_sha256, |_, _| {
        bail!(
            "the cached embeddable archive {} does not match its digest; not downloading it while recovering from a failed install",
            archive.display()
        )
    })?;
    let extract_root = root
        .join("extract")
        .join(format!("{}-packaged-pins", current_unix_millis()));
    fs::create_dir_all(&extract_root)?;
    let packaged = (|| -> Result<Vec<u8>> {
        extract_archive(&archive, &extract_root)?;
        let embeddable_root = find_embeddable_root(&extract_root)?;
        let packaged_path = embeddable_root.join(resource);
        fs::read(&packaged_path).with_context(|| format!("embeddable archive has no {resource}"))
    })();
    fs::remove_dir_all(&extract_root).ok();
    drop(guard);
    let packaged = packaged?;
    after_archive();

    // Read only now, after the archive work above, and used for both the
    // computation and the backup: a pin file written by another process
    // while the archive was being verified and extracted is what gets
    // restored over and backed up, not a stale earlier read.
    // Only "no such file" means there was nothing to keep. Any other failure
    // (a sharing violation from a concurrent writer, a permission error) says
    // nothing about what the file holds, and treating it as absent would make
    // the backup delete a real pin file if the retry fails. Like the other
    // cache-only skips above, it fails the restore, so nothing is rewritten and
    // the caller reports the original install error.
    let current = match fs::read(&target) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "could not read {} to back it up; leaving it as it is",
                    target.display()
                )
            });
        }
    };

    // Only the two pins backend alignment writes are restored, so an edit to any
    // other entry of the file survives and a file that already holds the packaged
    // values for those two is not drift. Compared as JSON, not bytes: an edit
    // re-serializes the file, so the same values can sit in different bytes.
    let packaged_value: serde_json::Value = serde_json::from_slice(&packaged)
        .with_context(|| format!("{resource} in the embeddable archive is not valid JSON"))?;
    let restored = match current
        .as_deref()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(bytes).ok())
    {
        Some(mut value) => {
            if alignment_pins(&value) == alignment_pins(&packaged_value) {
                return Ok(None);
            }
            for (section, key) in ALIGNMENT_PIN_KEYS {
                set_or_remove_pin(&mut value, section, key, &packaged_value);
            }
            serde_json::to_vec_pretty(&value)?
        }
        // Missing (or not JSON): there is nothing of the user's to keep.
        None => packaged,
    };
    write_pin_file(&target, &restored)
        .with_context(|| format!("failed to restore {}", target.display()))?;
    Ok(Some(PinFileBackup {
        target,
        previous: current,
    }))
}

/// Replaces the pin file at `target` through
/// `rocm_core::atomic_write::write_file_atomically`, but only inside a
/// directory that is still there.
///
/// The shared writer creates a missing parent directory. For this file that
/// would rebuild `resources/` in a runtime tree that has been removed, leaving
/// a directory holding nothing but a pin file that looks like the start of an
/// install. The restore and the put-back both run after a failed install, when
/// the tree may be gone, so a missing parent stays a failure, as it was before
/// the shared writer took over.
fn write_pin_file(target: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = target.parent()
        && !parent.is_dir()
    {
        bail!(
            "{} does not exist; not recreating it to hold the pin file",
            parent.display()
        );
    }
    rocm_core::atomic_write::write_file_atomically(target, bytes)
}

/// The two entries of `resources/backend_versions.json` that backend alignment
/// writes: the ROCm version a backend is built for and the llama.cpp build tag.
const ALIGNMENT_PIN_KEYS: [(&str, &str); 2] = [("therock", "version"), ("llamacpp", "rocm-stable")];

fn alignment_pins(value: &serde_json::Value) -> [Option<&serde_json::Value>; 2] {
    ALIGNMENT_PIN_KEYS.map(|(section, key)| value.get(section).and_then(|s| s.get(key)))
}

/// Gives `section.key` of `value` the value it has in `packaged`, or removes it
/// when `packaged` has none, leaving every other entry as it was.
fn set_or_remove_pin(
    value: &mut serde_json::Value,
    section: &str,
    key: &str,
    packaged: &serde_json::Value,
) {
    let packaged_pin = packaged.get(section).and_then(|s| s.get(key));
    match packaged_pin {
        Some(pin) => {
            if !value.is_object() {
                *value = serde_json::json!({});
            }
            if let Some(object) = value.as_object_mut() {
                let section_value = object
                    .entry(section.to_owned())
                    .or_insert_with(|| serde_json::json!({}));
                if !section_value.is_object() {
                    *section_value = serde_json::json!({});
                }
                if let Some(section_object) = section_value.as_object_mut() {
                    section_object.insert(key.to_owned(), pin.clone());
                }
            }
        }
        None => {
            if let Some(section_object) = value.get_mut(section).and_then(|s| s.as_object_mut()) {
                section_object.remove(key);
            }
        }
    }
}

/// What `resources/backend_versions.json` held before
/// [`restore_packaged_backend_versions`] rewrote it. Written back through
/// `rocm_core::atomic_write::write_file_atomically`, like the restore itself.
///
/// A restore is attempted after any failed install, including a transient
/// network or disk error, so a restore whose retry fails too must not leave a
/// pin that was fine discarded.
#[derive(Debug)]
pub(crate) struct PinFileBackup {
    target: PathBuf,
    /// `None` when the file did not exist, so putting it back removes it.
    previous: Option<Vec<u8>>,
}

impl PinFileBackup {
    /// For tests that stand in for the restore step; the real restore builds
    /// the struct itself.
    #[cfg(test)]
    pub(crate) const fn new(target: PathBuf, previous: Option<Vec<u8>>) -> Self {
        Self { target, previous }
    }

    /// Writes the previous bytes back, or removes the file if there were none.
    pub(crate) fn put_back(self) -> Result<()> {
        match self.previous {
            Some(bytes) => write_pin_file(&self.target, &bytes)
                .with_context(|| format!("failed to put back {}", self.target.display())),
            None => match fs::remove_file(&self.target) {
                Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                    Err(err).with_context(|| format!("failed to remove {}", self.target.display()))
                }
                _ => Ok(()),
            },
        }
    }
}

pub(crate) fn lemond_path_in(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join(platform_binary_name("lemond"))
}

pub(crate) fn lemonade_path_in(runtime_dir: &Path) -> PathBuf {
    runtime_dir.join(platform_binary_name("lemonade"))
}

pub(crate) fn platform_binary_name(name: &str) -> String {
    if runtime_is_windows() {
        format!("{name}.exe")
    } else {
        name.to_owned()
    }
}

fn embeddable_archive_name(version: &str) -> String {
    let (os_arch, extension) = embeddable_os_arch();
    rocm_deps::lemonade_archive_name(version, os_arch, extension)
}

fn embeddable_url(version: &str) -> String {
    rocm_deps::lemonade_download_url(version, &embeddable_archive_name(version))
}

const fn embeddable_archive_sha256() -> &'static str {
    if runtime_is_windows() {
        EMBEDDABLE_WINDOWS_SHA256
    } else {
        EMBEDDABLE_LINUX_SHA256
    }
}

const ENGINE_DOWNLOAD_LABEL: &str = "Downloading the Lemonade engine";

fn download_file(url: &str, destination: &Path) -> Result<()> {
    download_file_to(url, destination, Box::new(std::io::stderr()))
}

/// Download `url` to `destination`, writing how much has arrived to `out`, so a
/// test can read what the user would see.
fn download_file_to(
    url: &str,
    destination: &Path,
    out: Box<dyn std::io::Write + Send>,
) -> Result<()> {
    let progress = StepProgress::start_with(ENGINE_DOWNLOAD_LABEL, ProgressConfig::default(), out);
    // Named from the URL: the archive cache downloads to a temporary file whose name
    // is random, which is not what the user is waiting for.
    let name = url
        .split(['?', '#'])
        .next()
        .and_then(|path| path.rsplit('/').next())
        .filter(|name| !name.is_empty());
    download_file_to_path_with_progress(
        url,
        destination,
        Duration::from_mins(15),
        &mut progress.download_callback(name),
    )
}

fn find_embeddable_root(extract_root: &Path) -> Result<PathBuf> {
    let extract_root = fs::canonicalize(extract_root)
        .with_context(|| format!("failed to canonicalize {}", extract_root.display()))?;
    let mut candidates = Vec::new();
    collect_embeddable_roots(&extract_root, &extract_root, &mut candidates, 0)?;
    candidates.into_iter().next().with_context(|| {
        format!(
            "no Lemonade embeddable root found in {}",
            extract_root.display()
        )
    })
}

fn collect_embeddable_roots(
    extract_root: &Path,
    path: &Path,
    candidates: &mut Vec<PathBuf>,
    depth: usize,
) -> Result<()> {
    if depth > MAX_EMBEDDABLE_SEARCH_DEPTH {
        return Ok(());
    }
    let metadata = fs::symlink_metadata(path)?;
    // See the link policy on `archive_extract::extract_archive`.
    if metadata.file_type().is_symlink() {
        bail!("archive contains symlink at {}", path.display());
    }
    if !metadata.file_type().is_dir() {
        bail!("archive contains non-directory entry at {}", path.display());
    }
    let canonical_path = fs::canonicalize(path)?;
    if !canonical_path.starts_with(extract_root) {
        bail!("archive entry escapes extraction root: {}", path.display());
    }

    let lemond = lemond_path_in(path);
    let lemonade = lemonade_path_in(path);
    let lemond_type = fs::symlink_metadata(&lemond)
        .ok()
        .map(|metadata| metadata.file_type());
    let lemonade_type = fs::symlink_metadata(&lemonade)
        .ok()
        .map(|metadata| metadata.file_type());
    if lemond_type.as_ref().is_some_and(fs::FileType::is_symlink)
        || lemonade_type.as_ref().is_some_and(fs::FileType::is_symlink)
    {
        bail!(
            "archive contains symlinked Lemonade binary in {}",
            path.display()
        );
    }
    if lemond_type.as_ref().is_some_and(fs::FileType::is_file)
        && lemonade_type.as_ref().is_some_and(fs::FileType::is_file)
    {
        candidates.push(canonical_path);
        return Ok(());
    }

    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            bail!("archive contains symlink at {}", entry.path().display());
        }
        if file_type.is_dir() {
            collect_embeddable_roots(extract_root, &entry.path(), candidates, depth + 1)?;
        } else if !file_type.is_file() {
            bail!(
                "archive contains non-regular entry at {}",
                entry.path().display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{SharedBuf, TestRoot, retired_pin_temp_path, scratch_dir};
    use rocm_core::crypto::sha256_hex;
    use rocm_core::foreign_temp_probe::assert_write_spares_foreign_temp_files;
    use std::io::Write;

    /// The e2e harness reads this manifest back to describe a failed serve
    /// (`tests/e2e-cucumber/src/lemonade_diagnostics.rs`), by the same path
    /// helper and the field names asserted here. A rename on either side would
    /// otherwise show up only as `unavailable:` in a report from the real lane.
    #[test]
    fn written_manifest_is_where_and_how_the_e2e_failure_report_reads_it() {
        let dir = scratch_dir("manifest-path-and-fields");
        let paths = AppPaths {
            config_dir: dir.join("config"),
            data_dir: dir.join("data"),
            cache_dir: dir.join("cache"),
        };
        let manifest = LemonadeInstallManifest {
            env_id: "lemonade-embeddable-fixture".to_owned(),
            version: "fixture".to_owned(),
            runtime_dir: dir.join("runtime"),
            lemond: dir.join("runtime/lemond"),
            lemonade: dir.join("runtime/lemonade"),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: ROCM_BACKEND_NAME.to_owned(),
            installed_at_unix_ms: 1,
        };
        write_manifest(&paths, &manifest).unwrap();

        let path = paths.engine_install_manifest_path("lemonade");
        assert_eq!(manifest_path(&paths), path);
        let written: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(written["version"], "fixture");
        assert_eq!(written["backend_recipe"], LLAMACPP_RECIPE);
        assert_eq!(written["backend_name"], ROCM_BACKEND_NAME);
        assert_eq!(
            written["runtime_dir"],
            serde_json::json!(manifest.runtime_dir)
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// The engine download is the first long, silent step of `rocm serve`: it
    /// must report how much has arrived, and must still leave the file whole.
    #[test]
    fn the_engine_download_reports_how_much_has_arrived() {
        use crate::test_http::{Reply, spawn_fixture};

        let body = "x".repeat(8192);
        let (port, server) = spawn_fixture(Duration::from_secs(10), {
            let body = body.clone();
            move |_| Reply {
                status: 200,
                body: body.clone(),
                last: true,
            }
        });
        let dir = scratch_dir("engine-download-progress");
        // The name the archive cache really downloads to: random, and not the archive's.
        let destination = dir.join(".lemonade-download-Ab3xYz");
        let out = SharedBuf::default();

        download_file_to(
            &format!("http://127.0.0.1:{port}/lemonade-fixture.zip"),
            &destination,
            Box::new(out.clone()),
        )
        .unwrap();
        server.join().unwrap();

        assert_eq!(fs::read_to_string(&destination).unwrap(), body);
        let written = out.text();
        let lines: Vec<&str> = written.lines().collect();
        assert!(
            lines.first().is_some_and(|line| line.starts_with(
                "Downloading the Lemonade engine: lemonade-fixture.zip 0 B / 8.0 KiB (0%)"
            )),
            "the first line names the file and the expected size: {written:?}"
        );
        assert!(
            lines.last().is_some_and(|line| line.starts_with(
                "Downloading the Lemonade engine: lemonade-fixture.zip 8.0 KiB / 8.0 KiB (100%)"
            )),
            "the last line reports the finished download: {written:?}"
        );
        assert!(
            !written.contains(".lemonade-download"),
            "the archive is named, not the temporary file it arrives in: {written:?}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn embeddable_package_matches_runtime_os() {
        let version = rocm_deps::LEMONADE_VERSION;
        let (os_arch, extension) = embeddable_os_arch();
        let suffix = format!("{os_arch}.{extension}");
        assert!(embeddable_archive_name(version).ends_with(&suffix));
        assert!(embeddable_url(version).ends_with(&suffix));
        if runtime_is_windows() {
            assert_eq!(suffix, "windows-x64.zip");
            assert_eq!(platform_binary_name("lemond"), "lemond.exe");
        } else {
            assert_eq!(suffix, "ubuntu-x64.tar.gz");
            assert_eq!(platform_binary_name("lemond"), "lemond");
        }
    }

    #[test]
    fn valid_embeddable_tree_is_found_and_copied() {
        let dir = scratch_dir("valid-embeddable-tree");
        let extract = dir.join("extract");
        let package = extract.join("package");
        fs::create_dir_all(package.join("lib")).unwrap();
        fs::write(lemond_path_in(&package), b"lemond").unwrap();
        fs::write(lemonade_path_in(&package), b"lemonade").unwrap();
        fs::write(package.join("lib").join("backend"), b"backend").unwrap();

        let found = find_embeddable_root(&extract).unwrap();
        assert_eq!(found, fs::canonicalize(&package).unwrap());
        let destination = dir.join("runtime");
        copy_tree(&found, &destination).unwrap();
        assert_eq!(
            fs::read(destination.join("lib").join("backend")).unwrap(),
            b"backend"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn deeply_nested_embeddable_tree_is_copied() {
        let dir = scratch_dir("deep-embeddable-tree");
        let extract = dir.join("extract");
        let package = extract.join("package");
        let nested = package
            .join("lib")
            .join("site-packages")
            .join("backend")
            .join("kernels")
            .join("gfx");
        fs::create_dir_all(&nested).unwrap();
        fs::write(lemond_path_in(&package), b"lemond").unwrap();
        fs::write(lemonade_path_in(&package), b"lemonade").unwrap();
        fs::write(nested.join("kernel.so"), b"kernel").unwrap();

        let found = find_embeddable_root(&extract).unwrap();
        let destination = dir.join("runtime");
        copy_tree(&found, &destination).unwrap();
        assert_eq!(
            fs::read(
                destination
                    .join("lib")
                    .join("site-packages")
                    .join("backend")
                    .join("kernels")
                    .join("gfx")
                    .join("kernel.so")
            )
            .unwrap(),
            b"kernel"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn embeddable_tree_rejects_external_file_symlink() {
        use std::os::unix::fs::symlink;

        let dir = scratch_dir("external-file-symlink");
        let extract = dir.join("extract");
        let package = extract.join("package");
        fs::create_dir_all(&package).unwrap();
        fs::write(lemond_path_in(&package), b"lemond").unwrap();
        fs::write(lemonade_path_in(&package), b"lemonade").unwrap();
        let outside = dir.join("outside-file");
        fs::write(&outside, b"secret").unwrap();
        symlink(&outside, package.join("linked-file")).unwrap();

        let found = find_embeddable_root(&extract).unwrap();
        let error = copy_tree(&found, &dir.join("runtime")).unwrap_err();
        assert!(error.to_string().contains("symlink"));
        fs::remove_dir_all(&dir).ok();
    }

    /// Windows counterpart to the Unix symlink rejection tests.
    ///
    /// Creating a symlink on Windows needs privilege, but `mklink /J` creates a
    /// directory junction unelevated, and Rust reports junctions as symlinks
    /// (the reparse tag carries the name-surrogate bit) — so this exercises the
    /// same rejection branch on the platform where the zip artifact is
    /// first-class.
    #[cfg(windows)]
    #[test]
    fn embeddable_tree_rejects_external_directory_junction() {
        let dir = scratch_dir("external-directory-junction");
        let extract = dir.join("extract");
        let package = extract.join("package");
        fs::create_dir_all(&package).unwrap();
        fs::write(lemond_path_in(&package), b"lemond").unwrap();
        fs::write(lemonade_path_in(&package), b"lemonade").unwrap();
        let outside = dir.join("outside-directory");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), b"secret").unwrap();

        let junction = package.join("linked-directory");
        rocm_core::directory_link::plant_directory_junction(&outside, &junction)
            .unwrap_or_else(|error| panic!("mklink /J failed: {error}"));
        assert!(
            fs::symlink_metadata(&junction)
                .unwrap()
                .file_type()
                .is_symlink(),
            "junction was not reported as a symlink"
        );

        let found = find_embeddable_root(&extract).unwrap();
        let error = copy_tree(&found, &dir.join("runtime")).unwrap_err();
        assert!(error.to_string().contains("symlink"), "{error}");
        assert!(!dir.join("runtime").join("linked-directory").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn embeddable_tree_rejects_external_directory_symlink() {
        use std::os::unix::fs::symlink;

        let dir = scratch_dir("external-directory-symlink");
        let extract = dir.join("extract");
        fs::create_dir_all(&extract).unwrap();
        let outside = dir.join("outside-package");
        fs::create_dir_all(&outside).unwrap();
        fs::write(lemond_path_in(&outside), b"lemond").unwrap();
        fs::write(lemonade_path_in(&outside), b"lemonade").unwrap();
        symlink(&outside, extract.join("linked-package")).unwrap();

        let error = find_embeddable_root(&extract).unwrap_err();
        assert!(error.to_string().contains("symlink"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pinned_archive_digests_are_two_distinct_sha256_hex_strings() {
        // A digest is pasted by hand on every bump and only a live download
        // checks it, so a dropped character or a value pasted twice would
        // otherwise pass every offline test.
        for digest in [EMBEDDABLE_LINUX_SHA256, EMBEDDABLE_WINDOWS_SHA256] {
            assert_eq!(digest.len(), 64, "{digest}");
            assert!(
                digest
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
                "{digest}"
            );
        }
        assert_ne!(EMBEDDABLE_LINUX_SHA256, EMBEDDABLE_WINDOWS_SHA256);
    }

    /// The host-library needs were read from the archive that is pinned: a bump
    /// that records a new Linux digest without re-reading `lemond`'s glibc and
    /// OpenSSL needs fails here, instead of refusing hosts by the old needs.
    #[test]
    fn linux_lemond_needs_belong_to_the_pinned_linux_archive() {
        assert_eq!(
            LINUX_LEMOND_NEEDS.archive_sha256, EMBEDDABLE_LINUX_SHA256,
            "re-read the pinned lemond's needs with `objdump -T lemond` and record \
             them for this archive"
        );
        for need in [LINUX_LEMOND_NEEDS.glibc, LINUX_LEMOND_NEEDS.openssl] {
            assert!(
                crate::host_libraries::LibVersion::parse(need).is_some(),
                "{need:?} is not a version"
            );
        }
    }

    #[test]
    fn a_version_change_forces_re_extraction_over_the_existing_runtime() {
        let pin = rocm_deps::LEMONADE_VERSION;
        // Same version already unpacked: nothing to do.
        assert!(!needs_extraction(false, Some(pin), pin, true));
        // A bump must not be silently skipped just because `lemond` exists.
        assert!(needs_extraction(false, Some("10.10.0"), pin, true));
        // Nothing recorded, nothing unpacked, or an explicit reinstall.
        assert!(needs_extraction(false, None, pin, true));
        assert!(needs_extraction(false, Some(pin), pin, false));
        assert!(needs_extraction(true, Some(pin), pin, true));
    }

    #[test]
    fn runtime_version_marker_round_trips_through_needs_extraction() {
        // Unit coverage for the helpers themselves and their wiring into
        // `needs_extraction` — NOT a regression test for the bug this marker
        // fixes (see `prepare_embeddable_trusts_the_runtime_tree_over_an_absent_manifest`
        // below for that): this never calls `prepare_embeddable`, so it can't
        // constrain which source it reads `installed_version` from.
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path();

        assert_eq!(installed_runtime_version(runtime_dir), None);

        record_runtime_version(runtime_dir, "1.2.3").unwrap();
        let installed = installed_runtime_version(runtime_dir);
        assert_eq!(installed.as_deref(), Some("1.2.3"));
        assert!(!needs_extraction(
            false,
            installed.as_deref(),
            "1.2.3",
            true
        ));
        assert!(needs_extraction(false, installed.as_deref(), "1.3.0", true));
    }

    #[test]
    fn prepare_embeddable_trusts_the_runtime_tree_over_an_absent_manifest() {
        // The actual regression: `prepare_embeddable` must source
        // `installed_version` from the marker inside `runtime_dir`, not from
        // `paths`' manifest. An isolated caller (fresh `AppPaths`, no
        // manifest on disk) sharing a runtime tree that a *different* caller
        // already extracted must recognize it as current and skip
        // re-extraction. Reverting to a manifest read (the original bug)
        // makes every isolated caller miss, wipe, and re-extract — destroying
        // any llama.cpp backend already installed there. Calling
        // `prepare_embeddable_with` (the real function, seamed for an
        // injectable download step) rather than reimplementing its decision
        // inline is what makes this test fail under that reversion.
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"), // no manifest ever written here
            cache_dir: env_root.path().join("cache"),
        };
        let version = "1.2.3";
        let root = lemonade_root(&paths, Some(env_root.path()));
        let runtime_dir = runtime_dir_in(&root);
        fs::create_dir_all(&runtime_dir).unwrap();
        fs::write(lemond_path_in(&runtime_dir), b"fake lemond").unwrap();
        fs::write(lemonade_path_in(&runtime_dir), b"fake lemonade").unwrap();
        record_runtime_version(&runtime_dir, version).unwrap();
        let sentinel = runtime_dir.join("llamacpp-rocm-backend.sentinel");
        fs::write(&sentinel, b"a backend a prior scenario installed").unwrap();

        let archive_bytes = b"never parsed unless extraction wrongly triggers";
        let expected_sha256 = sha256_hex(archive_bytes);

        let manifest = prepare_embeddable_with(
            &paths,
            Some(env_root.path()),
            false,
            version,
            &expected_sha256,
            |_, destination| {
                fs::write(destination, archive_bytes)?;
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(manifest.version, version);
        assert!(
            sentinel.is_file(),
            "prepare_embeddable wiped the shared runtime tree instead of recognizing it as current"
        );
    }

    /// A real, well-formed embeddable archive holding `lemond` and `lemonade`, in the
    /// format `extract_archive` expects for this platform: it dispatches on the
    /// destination's extension, which `prepare_embeddable_with` derives from
    /// `embeddable_os_arch`, so the bytes must match it and not always be a tar.gz.
    fn write_minimal_embeddable_archive(dir: &Path) -> PathBuf {
        let (_, extension) = embeddable_os_arch();
        let archive = dir.join(format!("embeddable.{extension}"));
        let entry_names = [
            platform_binary_name("lemond"),
            platform_binary_name("lemonade"),
        ];
        if runtime_is_windows() {
            let file = fs::File::create(&archive).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default();
            for name in &entry_names {
                writer
                    .start_file(format!("embeddable/bin/{name}"), options)
                    .unwrap();
                writer.write_all(b"hello").unwrap();
            }
            writer.finish().unwrap();
        } else {
            let file = fs::File::create(&archive).unwrap();
            let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            for name in &entry_names {
                let mut header = tar::Header::new_ustar();
                header.set_size(5);
                header.set_mode(0o755);
                header.set_entry_type(tar::EntryType::Regular);
                header.set_path(format!("embeddable/bin/{name}")).unwrap();
                header.set_cksum();
                builder.append(&header, &b"hello"[..]).unwrap();
            }
            builder.into_inner().unwrap().finish().unwrap();
        }
        archive
    }

    #[test]
    fn prepare_embeddable_records_the_version_after_a_real_extraction() {
        // The write-side sibling of the test above: an isolated caller
        // extracting into an empty `runtime_dir` for the first time must
        // leave a marker behind, or the *next* isolated caller sharing this
        // tree sees no marker, wipes, and re-extracts on every call — the
        // same defect the read-side regression guards against, from the
        // write side instead. Dropping `record_runtime_version`'s call site
        // in `prepare_embeddable` fails this test.
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"),
            cache_dir: env_root.path().join("cache"),
        };
        let version = "1.2.3";

        // A real, well-formed archive (unlike the stub above): this test
        // exercises the extraction branch, so `extract_archive` must succeed.
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = write_minimal_embeddable_archive(archive_dir.path());
        let expected_sha256 = sha256_hex(fs::read(&archive).unwrap());

        let root = lemonade_root(&paths, Some(env_root.path()));
        let runtime_dir = runtime_dir_in(&root);
        assert_eq!(installed_runtime_version(&runtime_dir), None);

        prepare_embeddable_with(
            &paths,
            Some(env_root.path()),
            false,
            version,
            &expected_sha256,
            |_, destination| {
                fs::copy(&archive, destination)?;
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(
            installed_runtime_version(&runtime_dir).as_deref(),
            Some(version),
            "prepare_embeddable extracted the archive but never recorded the version"
        );
    }

    /// What an extraction's progress report did, as the report itself sees it: when it
    /// started, and whether the engine was in place when it ended, which holds only if
    /// it outlived both the staging and the swap into `runtime`.
    struct ExtractionProbe<'a> {
        runtime_dir: PathBuf,
        log: &'a std::cell::RefCell<Vec<String>>,
    }

    impl Drop for ExtractionProbe<'_> {
        fn drop(&mut self) {
            self.log.borrow_mut().push(format!(
                "ended, engine in place: {}",
                lemond_path_in(&self.runtime_dir).is_file()
            ));
        }
    }

    #[test]
    fn an_extraction_is_reported_from_its_start_to_the_engine_being_in_place() {
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"),
            cache_dir: env_root.path().join("cache"),
        };
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = write_minimal_embeddable_archive(archive_dir.path());
        let expected_sha256 = sha256_hex(fs::read(&archive).unwrap());
        let runtime_dir = runtime_dir_in(&lemonade_root(&paths, Some(env_root.path())));
        let log = std::cell::RefCell::new(Vec::new());

        prepare_embeddable_with_progress(
            &paths,
            Some(env_root.path()),
            false,
            "1.2.3",
            &expected_sha256,
            |_, destination| {
                fs::copy(&archive, destination)?;
                Ok(())
            },
            || {
                log.borrow_mut().push(format!(
                    "started, engine in place: {}",
                    lemond_path_in(&runtime_dir).is_file()
                ));
                ExtractionProbe {
                    runtime_dir: runtime_dir.clone(),
                    log: &log,
                }
            },
        )
        .unwrap();

        assert_eq!(
            *log.borrow(),
            [
                "started, engine in place: false",
                "ended, engine in place: true"
            ],
            "the report starts with the extraction and stays until the swap is done"
        );
    }

    #[test]
    fn a_failed_extraction_ends_its_report_and_leaves_no_engine_in_place() {
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"),
            cache_dir: env_root.path().join("cache"),
        };
        let runtime_dir = runtime_dir_in(&lemonade_root(&paths, Some(env_root.path())));
        // The digest matches, so the archive is accepted and then cannot be extracted.
        let archive_bytes = b"not an archive";
        let expected_sha256 = sha256_hex(archive_bytes);
        let log = std::cell::RefCell::new(Vec::new());

        let result = prepare_embeddable_with_progress(
            &paths,
            Some(env_root.path()),
            false,
            "1.2.3",
            &expected_sha256,
            |_, destination| {
                fs::write(destination, archive_bytes)?;
                Ok(())
            },
            || {
                log.borrow_mut().push("started".to_owned());
                ExtractionProbe {
                    runtime_dir: runtime_dir.clone(),
                    log: &log,
                }
            },
        );

        assert!(
            result.is_err(),
            "an unreadable archive must fail the install"
        );
        assert_eq!(
            *log.borrow(),
            ["started", "ended, engine in place: false"],
            "the report ends when the extraction fails, and no engine is in place"
        );
    }

    #[test]
    fn an_install_that_extracts_nothing_reports_no_extraction() {
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"),
            cache_dir: env_root.path().join("cache"),
        };
        let version = "1.2.3";
        let runtime_dir = runtime_dir_in(&lemonade_root(&paths, Some(env_root.path())));
        fs::create_dir_all(&runtime_dir).unwrap();
        fs::write(lemond_path_in(&runtime_dir), b"fake lemond").unwrap();
        fs::write(lemonade_path_in(&runtime_dir), b"fake lemonade").unwrap();
        record_runtime_version(&runtime_dir, version).unwrap();
        let archive_bytes = b"never parsed unless extraction wrongly triggers";
        let expected_sha256 = sha256_hex(archive_bytes);
        let log = std::cell::RefCell::new(Vec::new());

        prepare_embeddable_with_progress(
            &paths,
            Some(env_root.path()),
            false,
            version,
            &expected_sha256,
            |_, destination| {
                fs::write(destination, archive_bytes)?;
                Ok(())
            },
            || {
                log.borrow_mut().push("started".to_owned());
            },
        )
        .unwrap();

        assert!(
            log.borrow().is_empty(),
            "no heartbeat for a step that does not run: {:?}",
            log.borrow()
        );
    }

    /// The recovery the CLI names when a recorded alignment failure skips the
    /// alignment is `--reinstall`. That only holds if a reinstall removes the
    /// record, which it does because the record lives inside the runtime tree a
    /// reinstall deletes and re-extracts. A plain install of the same version
    /// keeps the tree, record included, which is what lets the record skip the
    /// alignment at all.
    #[test]
    fn reinstall_removes_the_record_of_a_failed_alignment() {
        use crate::alignment_record::{
            AlignmentFailure, StoredAlignmentFailure, read_alignment_failure,
            write_alignment_failure,
        };
        let env_root = tempfile::tempdir().unwrap();
        let paths = AppPaths {
            config_dir: env_root.path().join("config"),
            data_dir: env_root.path().join("data"),
            cache_dir: env_root.path().join("cache"),
        };
        let version = "11.5.1";
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("embeddable");
        write_embeddable_with_pins(
            &archive,
            r#"{"therock":{"version":"7.13.0"},"llamacpp":{"rocm-stable":"b9752"}}"#,
        );
        let sha256 = sha256_hex(fs::read(&archive).unwrap());
        let install = |reinstall: bool| {
            prepare_embeddable_with(
                &paths,
                Some(env_root.path()),
                reinstall,
                version,
                &sha256,
                |_, destination| {
                    fs::copy(&archive, destination)?;
                    Ok(())
                },
            )
            .unwrap()
        };
        let runtime_dir = install(false).runtime_dir;
        let failure = AlignmentFailure {
            target_rocm_version: "7.99.0".to_owned(),
            pinned_rocm_version: "7.13.0".to_owned(),
            pinned_llamacpp_tag: Some("b9752".to_owned()),
            latest_llamacpp_tag: None,
            lemonade_version: version.to_owned(),
            failed_at_unix_secs: 1_800_000_000,
        };
        write_alignment_failure(&runtime_dir, &failure).unwrap();

        install(false);
        assert_eq!(
            read_alignment_failure(&runtime_dir),
            StoredAlignmentFailure::Recorded(failure),
            "a plain install keeps the tree and the record in it"
        );

        install(true);
        assert_eq!(
            read_alignment_failure(&runtime_dir),
            StoredAlignmentFailure::Absent,
            "--reinstall must remove the record, or the retry it advertises does not happen"
        );
        assert!(
            lemond_path_in(&runtime_dir).is_file(),
            "the tree was re-extracted"
        );
    }

    /// Runs a `--reinstall` over an installed `1.0.0` runtime (a `lemond`, a
    /// stale file and a backend the user installed) with `archive` as the
    /// download, and returns the result with the runtime directory, the root
    /// and the guard that removes them.
    fn reinstall_over_installed_runtime(
        archive: &Path,
    ) -> (Result<()>, PathBuf, PathBuf, tempfile::TempDir) {
        let guard = tempfile::tempdir().unwrap();
        let env_root = guard.path().to_path_buf();
        let paths = AppPaths {
            config_dir: env_root.join("config"),
            data_dir: env_root.join("data"),
            cache_dir: env_root.join("cache"),
        };
        let root = lemonade_root(&paths, Some(&env_root));
        let runtime_dir = runtime_dir_in(&root);
        fs::create_dir_all(runtime_dir.join("bin").join("llamacpp")).unwrap();
        fs::write(lemond_path_in(&runtime_dir), b"old lemond").unwrap();
        fs::write(lemonade_path_in(&runtime_dir), b"old lemonade").unwrap();
        fs::write(runtime_dir.join("stale.txt"), b"only in 1.0.0").unwrap();
        record_runtime_version(&runtime_dir, "1.0.0").unwrap();
        let sha256 = sha256_hex(fs::read(archive).unwrap());
        let result = prepare_embeddable_with(
            &paths,
            Some(&env_root),
            true,
            "1.1.0",
            &sha256,
            |_, destination| {
                fs::copy(archive, destination)?;
                Ok(())
            },
        )
        .map(|_| ());
        (result, runtime_dir, root, guard)
    }

    /// Nothing the reinstall built beside `runtime/` may outlive it.
    fn assert_no_reinstall_leftovers(root: &Path) {
        assert!(
            !root.join("runtime.staging").exists(),
            "staging left behind"
        );
        assert!(
            !root.join("runtime.previous").exists(),
            "old tree left behind"
        );
        let extracted = fs::read_dir(root.join("extract")).map_or(0, Iterator::count);
        assert_eq!(extracted, 0, "extraction directory left behind");
    }

    /// The bug: `--reinstall` deleted `runtime/` before extracting, so an
    /// extraction that failed left the engine with no binaries. A corrupt
    /// archive whose digest matches (the stand-in here for any extraction
    /// failure, such as a full disk) fails in `extract_archive`, after the old
    /// tree used to be gone. Reverting to delete-then-extract fails this test.
    #[test]
    fn failed_reinstall_extraction_keeps_the_installed_runtime() {
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("corrupt");
        fs::write(&archive, b"not an archive").unwrap();

        let (result, runtime_dir, root, _guard) = reinstall_over_installed_runtime(&archive);

        assert!(result.is_err(), "a corrupt archive must fail the reinstall");
        assert_eq!(
            fs::read(lemond_path_in(&runtime_dir)).unwrap(),
            b"old lemond"
        );
        assert!(runtime_dir.join("stale.txt").is_file());
        assert!(runtime_dir.join("bin").join("llamacpp").is_dir());
        assert_eq!(
            installed_runtime_version(&runtime_dir).as_deref(),
            Some("1.0.0")
        );
        assert_no_reinstall_leftovers(&root);
    }

    /// An archive that extracts but holds no embeddable root (the binaries) must
    /// not replace a working runtime either: `find_embeddable_root` fails before
    /// anything is staged.
    #[test]
    fn reinstall_with_an_archive_lacking_the_embeddable_root_keeps_the_installed_runtime() {
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("no-binaries");
        write_embeddable_archive(&archive, &[("README".to_owned(), b"hello".to_vec())]);

        let (result, runtime_dir, root, _guard) = reinstall_over_installed_runtime(&archive);

        let message = format!("{:#}", result.unwrap_err());
        assert!(
            message.contains("no Lemonade embeddable root found"),
            "{message}"
        );
        assert_eq!(
            fs::read(lemond_path_in(&runtime_dir)).unwrap(),
            b"old lemond"
        );
        assert_eq!(
            installed_runtime_version(&runtime_dir).as_deref(),
            Some("1.0.0")
        );
        assert_no_reinstall_leftovers(&root);
    }

    /// The other half: a reinstall whose extraction succeeds replaces the whole
    /// tree, so nothing only the old version had survives and the marker names
    /// the new version.
    #[test]
    fn successful_reinstall_replaces_the_runtime_with_the_new_tree() {
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("good");
        write_embeddable_with_pins(&archive, "{}");

        let (result, runtime_dir, root, _guard) = reinstall_over_installed_runtime(&archive);

        result.unwrap();
        assert_eq!(fs::read(lemond_path_in(&runtime_dir)).unwrap(), b"lemond");
        assert_eq!(
            fs::read(lemonade_path_in(&runtime_dir)).unwrap(),
            b"lemonade"
        );
        assert!(!runtime_dir.join("stale.txt").exists());
        assert!(
            runtime_dir
                .join("resources/backend_versions.json")
                .is_file()
        );
        assert_eq!(
            installed_runtime_version(&runtime_dir).as_deref(),
            Some("1.1.0")
        );
        assert_no_reinstall_leftovers(&root);
    }

    /// A failure while the new tree is being built, after `runtime.staging`
    /// exists (the disk-full or permissions case the issue names), keeps the old
    /// runtime and removes the staging directory. The archive holds a directory
    /// where the version marker has to be written, so the copy succeeds and
    /// recording the marker is what fails. Removing the cleanup of the staging
    /// directory in `prepare_embeddable_with` fails this test.
    #[test]
    fn failure_after_staging_exists_keeps_the_runtime_and_removes_staging() {
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("marker-is-a-directory");
        write_embeddable_archive(
            &archive,
            &[
                (platform_binary_name("lemond"), b"lemond".to_vec()),
                (platform_binary_name("lemonade"), b"lemonade".to_vec()),
                (format!("{RUNTIME_VERSION_MARKER}/inner"), b"x".to_vec()),
            ],
        );

        let (result, runtime_dir, root, _guard) = reinstall_over_installed_runtime(&archive);

        let message = format!("{:#}", result.unwrap_err());
        assert!(message.contains("failed to record installed"), "{message}");
        assert_eq!(
            fs::read(lemond_path_in(&runtime_dir)).unwrap(),
            b"old lemond"
        );
        assert_no_reinstall_leftovers(&root);
    }

    /// A rename that fails after the old tree was moved aside puts it back.
    #[test]
    fn swap_in_runtime_restores_the_old_tree_when_the_new_one_cannot_move_in() {
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path().join("runtime");
        fs::create_dir_all(&runtime_dir).unwrap();
        fs::write(runtime_dir.join("old.txt"), b"old").unwrap();
        // Nothing to move in: the staging directory was never created.
        let staging_dir = staging_dir_for(&runtime_dir);

        let err = swap_in_runtime(&staging_dir, &runtime_dir).unwrap_err();

        assert!(
            format!("{err:#}").contains("the installed runtime was restored"),
            "{err:#}"
        );
        assert_eq!(fs::read(runtime_dir.join("old.txt")).unwrap(), b"old");
        assert!(!previous_dir_for(&runtime_dir).exists());
    }

    /// A `runtime.staging` left by an interrupted run is cleared before the next
    /// extraction, or `copy_tree` (which needs the path free) would fail the
    /// next install that extracts; that install's failure cleanup would then
    /// remove it.
    #[test]
    fn an_install_clears_a_staging_directory_an_interrupted_run_left() {
        let archive_dir = tempfile::tempdir().unwrap();
        let archive = archive_dir.path().join("good");
        write_embeddable_with_pins(&archive, "{}");
        let guard = tempfile::tempdir().unwrap();
        let env_root = guard.path().to_path_buf();
        let paths = AppPaths {
            config_dir: env_root.join("config"),
            data_dir: env_root.join("data"),
            cache_dir: env_root.join("cache"),
        };
        let root = lemonade_root(&paths, Some(&env_root));
        let stale = staging_dir_for(&runtime_dir_in(&root));
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("stray.txt"), b"half-copied").unwrap();
        let sha256 = sha256_hex(fs::read(&archive).unwrap());

        let manifest = prepare_embeddable_with(
            &paths,
            Some(&env_root),
            false,
            "1.1.0",
            &sha256,
            |_, destination| {
                fs::copy(&archive, destination)?;
                Ok(())
            },
        )
        .unwrap();

        assert!(!manifest.runtime_dir.join("stray.txt").exists());
        assert!(lemond_path_in(&manifest.runtime_dir).is_file());
        assert_no_reinstall_leftovers(&root);
    }

    /// Builds an installed `runtime/` and a finished `runtime.staging/`.
    fn runtime_and_staging(dir: &Path) -> (PathBuf, PathBuf) {
        let runtime_dir = dir.join("runtime");
        let staging_dir = staging_dir_for(&runtime_dir);
        for (tree, name) in [(&runtime_dir, "old.txt"), (&staging_dir, "new.txt")] {
            fs::create_dir_all(tree).unwrap();
            fs::write(tree.join(name), b"x").unwrap();
        }
        (runtime_dir, staging_dir)
    }

    fn denied() -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied")
    }

    /// The new tree cannot move in: the old one is put back, the unusable
    /// staging directory is removed, and the message says both.
    #[test]
    fn failed_final_rename_restores_the_old_tree_and_removes_staging() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());
        let mut calls = 0;

        let err = swap_in_runtime_with(&staging_dir, &runtime_dir, |from, to| {
            calls += 1;
            if from == staging_dir {
                Err(denied())
            } else {
                fs::rename(from, to)
            }
        })
        .unwrap_err();

        assert!(
            format!("{err:#}").contains("the installed runtime was restored"),
            "{err:#}"
        );
        assert_eq!(calls, 3, "aside, failed move in, put back");
        assert!(runtime_dir.join("old.txt").is_file());
        assert!(!staging_dir.exists());
        assert!(!previous_dir_for(&runtime_dir).exists());
    }

    /// Removing the old tree after a successful swap is best effort: when it
    /// fails the swap still succeeds with the new tree in place, and the
    /// warning names the folder still holding the old tree's space.
    #[test]
    fn a_previous_runtime_that_cannot_be_removed_is_reported_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());
        let previous_dir = previous_dir_for(&runtime_dir);

        let warning = swap_in_runtime_using(
            &staging_dir,
            &runtime_dir,
            |from, to| fs::rename(from, to),
            |_| Err(denied()),
        )
        .unwrap()
        .expect("a failed removal is reported");

        assert!(
            warning.contains("the new Lemonade runtime is in place")
                && warning.contains(&previous_dir.display().to_string())
                && warning.contains("could not be removed")
                && warning.contains("delete it to free its space"),
            "{warning}"
        );
        assert!(runtime_dir.join("new.txt").is_file());
        assert!(!runtime_dir.join("old.txt").exists());
        assert!(previous_dir.join("old.txt").is_file());
        assert!(!staging_dir.exists());
    }

    /// A removal that works reports nothing and leaves only the new tree.
    #[test]
    fn a_swap_that_removes_the_previous_runtime_reports_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());

        let warning = swap_in_runtime_using(
            &staging_dir,
            &runtime_dir,
            |from, to| fs::rename(from, to),
            |dir| fs::remove_dir_all(dir),
        )
        .unwrap();

        assert_eq!(warning, None);
        assert!(runtime_dir.join("new.txt").is_file());
        assert!(!previous_dir_for(&runtime_dir).exists());
    }

    /// When the old tree cannot be put back either, the message names where it
    /// is and how to recover it, and the new tree is kept beside it.
    #[test]
    fn failed_restore_names_where_the_old_tree_is() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());
        let previous_dir = previous_dir_for(&runtime_dir);
        fs::write(lemond_path_in(&runtime_dir), b"old lemond").unwrap();
        fs::write(lemonade_path_in(&runtime_dir), b"old lemonade").unwrap();
        record_runtime_version(&runtime_dir, "1.0.0").unwrap();

        let err = swap_in_runtime_with(&staging_dir, &runtime_dir, |from, to| {
            if from == runtime_dir {
                fs::rename(from, to)
            } else {
                Err(denied())
            }
        })
        .unwrap_err();

        let message = format!("{err:#}");
        assert!(
            message.contains(&format!(
                "could not be put back and is in {}: rename it to {} to recover it",
                previous_dir.display(),
                runtime_dir.display()
            )),
            "{message}"
        );
        assert!(previous_dir.join("old.txt").is_file());
        assert!(staging_dir.join("new.txt").is_file());
        assert!(!runtime_dir.exists());

        // The advice the message gives recovers the old tree: it is installed
        // again, at its own version, so a plain install keeps it.
        fs::rename(&previous_dir, &runtime_dir).unwrap();
        let installed = installed_runtime_version(&runtime_dir);
        assert_eq!(installed.as_deref(), Some("1.0.0"));
        assert!(!needs_extraction(
            false,
            installed.as_deref(),
            "1.0.0",
            lemond_path_in(&runtime_dir).is_file()
        ));
    }

    /// The old tree cannot be moved aside (a file in it is held open): nothing
    /// changed, and the message says so.
    #[test]
    fn failed_move_aside_leaves_the_installed_runtime_and_removes_staging() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());

        let err =
            swap_in_runtime_with(&staging_dir, &runtime_dir, |_, _| Err(denied())).unwrap_err();

        assert!(
            format!("{err:#}").contains("it was left as it is"),
            "{err:#}"
        );
        assert!(runtime_dir.join("old.txt").is_file());
        assert!(!staging_dir.exists());
        assert!(!previous_dir_for(&runtime_dir).exists());
    }

    /// A leftover `runtime.previous` that cannot be cleared stops the swap before
    /// anything moves: the installed runtime stays and the error says so.
    #[test]
    fn failed_clear_of_a_leftover_previous_leaves_the_installed_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let (runtime_dir, staging_dir) = runtime_and_staging(dir.path());
        // A file where the directory should be: `remove_dir_all` refuses it.
        fs::write(previous_dir_for(&runtime_dir), "not a directory").unwrap();

        let err = swap_in_runtime_with(&staging_dir, &runtime_dir, |from, to| fs::rename(from, to))
            .unwrap_err();

        assert!(
            format!("{err:#}").contains("the installed runtime was left as it is"),
            "{err:#}"
        );
        assert!(runtime_dir.join("old.txt").is_file());
        assert!(!staging_dir.exists());
    }

    /// `rocm storage` and `runtime uninstall` read the install's parts from this
    /// list: the folders an interrupted reinstall leaves must be among them.
    #[test]
    fn install_tree_dirs_lists_the_reinstall_scratch_folders() {
        let root = Path::new("/data/lemonade");
        let dirs = crate::install_tree_dirs(root);
        for name in [
            "runtime",
            "runtime.staging",
            "runtime.previous",
            "downloads",
            "extract",
        ] {
            assert!(dirs.contains(&root.join(name)), "{name} missing: {dirs:?}");
        }
    }

    /// A fresh install has no runtime to move aside: the new tree moves in and
    /// nothing is left beside it. (The removal warning is printed, not
    /// returned, so this does not assert its absence.)
    #[test]
    fn swap_in_runtime_on_a_fresh_install_moves_the_new_tree_in() {
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path().join("runtime");
        let staging_dir = staging_dir_for(&runtime_dir);
        fs::create_dir_all(&staging_dir).unwrap();
        fs::write(staging_dir.join("new.txt"), b"new").unwrap();

        swap_in_runtime(&staging_dir, &runtime_dir).unwrap();

        assert!(runtime_dir.join("new.txt").is_file());
        assert!(!staging_dir.exists());
        assert!(!previous_dir_for(&runtime_dir).exists());
    }

    /// With no runtime installed there is nothing to restore, so a failed move
    /// must not say there was.
    #[test]
    fn swap_in_runtime_on_a_fresh_install_does_not_claim_a_restore() {
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path().join("runtime");
        let staging_dir = staging_dir_for(&runtime_dir);

        let err = swap_in_runtime(&staging_dir, &runtime_dir).unwrap_err();

        let message = format!("{err:#}");
        assert!(!message.contains("restored"), "{message}");
        assert!(!runtime_dir.exists());
    }

    /// A swap interrupted between its two renames leaves the old tree only in
    /// `runtime.previous`. The next swap must not delete it: when the new tree
    /// cannot move in either, the old one goes back.
    #[test]
    fn swap_in_runtime_keeps_an_old_tree_left_aside_by_an_interrupted_swap() {
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path().join("runtime");
        let previous_dir = previous_dir_for(&runtime_dir);
        fs::create_dir_all(&previous_dir).unwrap();
        fs::write(previous_dir.join("old.txt"), b"old").unwrap();
        let staging_dir = staging_dir_for(&runtime_dir);

        swap_in_runtime(&staging_dir, &runtime_dir).unwrap_err();

        assert_eq!(fs::read(runtime_dir.join("old.txt")).unwrap(), b"old");
        assert!(!previous_dir.exists());
    }

    /// A leftover `runtime.previous` next to an installed runtime is cleared,
    /// and the swap still completes.
    #[test]
    fn swap_in_runtime_replaces_the_runtime_and_clears_a_leftover_previous() {
        let dir = tempfile::tempdir().unwrap();
        let runtime_dir = dir.path().join("runtime");
        let previous_dir = previous_dir_for(&runtime_dir);
        let staging_dir = staging_dir_for(&runtime_dir);
        for (tree, name) in [
            (&runtime_dir, "current.txt"),
            (&previous_dir, "leftover.txt"),
            (&staging_dir, "new.txt"),
        ] {
            fs::create_dir_all(tree).unwrap();
            fs::write(tree.join(name), b"x").unwrap();
        }

        swap_in_runtime(&staging_dir, &runtime_dir).unwrap();

        assert!(runtime_dir.join("new.txt").is_file());
        assert!(!runtime_dir.join("current.txt").exists());
        assert!(!previous_dir.exists());
        assert!(!staging_dir.exists());
    }

    /// Writes an embeddable archive in the host's format holding the two
    /// binaries and a packaged `resources/backend_versions.json`.
    fn write_embeddable_with_pins(archive: &Path, pins: &str) {
        write_embeddable_archive(
            archive,
            &[
                (platform_binary_name("lemond"), b"lemond".to_vec()),
                (platform_binary_name("lemonade"), b"lemonade".to_vec()),
                (
                    "resources/backend_versions.json".to_owned(),
                    pins.as_bytes().to_vec(),
                ),
            ],
        );
    }

    /// Writes an embeddable archive in the host's format holding `files` under
    /// an `embeddable/` root.
    fn write_embeddable_archive(archive: &Path, files: &[(String, Vec<u8>)]) {
        let file = fs::File::create(archive).unwrap();
        if runtime_is_windows() {
            let mut writer = zip::ZipWriter::new(file);
            let options = zip::write::SimpleFileOptions::default();
            for (name, body) in files {
                writer
                    .start_file(format!("embeddable/{name}"), options)
                    .unwrap();
                writer.write_all(body).unwrap();
            }
            writer.finish().unwrap();
        } else {
            let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let mut builder = tar::Builder::new(encoder);
            for (name, body) in files {
                let mut header = tar::Header::new_ustar();
                header.set_size(body.len() as u64);
                header.set_mode(0o755);
                header.set_entry_type(tar::EntryType::Regular);
                header.set_path(format!("embeddable/{name}")).unwrap();
                header.set_cksum();
                builder.append(&header, body.as_slice()).unwrap();
            }
            builder.into_inner().unwrap().finish().unwrap();
        }
    }

    #[test]
    fn restore_packaged_backend_versions_replaces_only_a_pin_file_that_drifted() {
        let dir = scratch_dir("restore-packaged-pins");
        let root = dir.join("lemonade");
        let runtime_dir = runtime_dir_in(&root);
        fs::create_dir_all(runtime_dir.join("resources")).unwrap();
        let pins = runtime_dir.join("resources/backend_versions.json");
        let backend = runtime_dir.join("backends").join("rocm");
        fs::create_dir_all(&backend).unwrap();
        fs::write(backend.join("llama-server"), b"installed backend").unwrap();

        let packaged = r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}"#;
        let source = dir.join("source-archive");
        write_embeddable_with_pins(&source, packaged);
        let sha256 = sha256_hex(fs::read(&source).unwrap());
        let manifest = LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: TEST_LEMONADE_VERSION.to_owned(),
            runtime_dir: runtime_dir.clone(),
            lemond: lemond_path_in(&runtime_dir),
            lemonade: lemonade_path_in(&runtime_dir),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: ROCM_BACKEND_NAME.to_owned(),
            installed_at_unix_ms: 0,
        };
        cache_archive(&root, &source);
        let restore = |manifest: &LemonadeInstallManifest| {
            restore_packaged_backend_versions_with(
                manifest,
                "resources/backend_versions.json",
                &sha256,
                || {},
            )
        };

        // The state an earlier alignment left behind: the active ROCm version
        // and a newer llama.cpp build pinned in place of the packaged ones.
        fs::write(
            &pins,
            r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#,
        )
        .unwrap();
        let backup = restore(&manifest)
            .unwrap()
            .expect("a drifted pin file must be restored");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&fs::read_to_string(&pins).unwrap()).unwrap(),
            serde_json::from_str::<serde_json::Value>(packaged).unwrap()
        );
        assert_no_pin_temp_files(&runtime_dir.join("resources"));
        assert_eq!(
            fs::read(backend.join("llama-server")).unwrap(),
            b"installed backend",
            "restoring the pins must not touch backends already installed in the tree"
        );
        assert!(
            fs::read_dir(root.join("extract")).unwrap().next().is_none(),
            "the scratch extraction must be cleaned up"
        );

        // Re-serialized but equal content is not drift: nothing to restore.
        fs::write(
            &pins,
            serde_json::to_vec_pretty(
                &serde_json::from_str::<serde_json::Value>(packaged).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(restore(&manifest).unwrap().is_none());

        // The backup puts the drifted bytes back exactly, so a restore whose
        // retry fails does not discard the pin that was there.
        backup.put_back().unwrap();
        assert_eq!(
            fs::read_to_string(&pins).unwrap(),
            r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#
        );
        assert_no_pin_temp_files(&runtime_dir.join("resources"));
        fs::remove_dir_all(&dir).ok();
    }

    /// Lemonade version of the restore tests' manifests: synthetic, so a bump
    /// of the real pin does not touch these tests.
    const TEST_LEMONADE_VERSION: &str = "1.2.3";

    /// Puts `source` where `prepare_embeddable_with` leaves the verified
    /// archive of the [`TEST_LEMONADE_VERSION`] test manifests: `<root>/downloads/<name>`.
    fn cache_archive(root: &Path, source: &Path) {
        let downloads = root.join("downloads");
        fs::create_dir_all(&downloads).unwrap();
        fs::copy(
            source,
            downloads.join(embeddable_archive_name(TEST_LEMONADE_VERSION)),
        )
        .unwrap();
    }

    fn assert_no_pin_temp_files(dir: &Path) {
        let leftovers: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "the atomic write must not leave a temp file behind: {leftovers:?}"
        );
    }

    /// Runs the restore against a fake embeddable archive that ships
    /// `{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}`,
    /// with `current` as the pin file already on disk. Returns what the restore
    /// returned and the pin file's content afterwards.
    fn restore_over(tag: &str, current: &str) -> (Option<PinFileBackup>, String) {
        restore_over_packaged(
            tag,
            r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}"#,
            current,
        )
    }

    /// A runtime tree holding a pin file, with a verified embeddable archive
    /// cached that ships its own packaged pin file, ready to be restored over.
    struct RestoreFixture {
        dir: TestRoot,
        pins: PathBuf,
        manifest: LemonadeInstallManifest,
        sha256: String,
    }

    impl RestoreFixture {
        fn new(tag: &str, packaged: &str, current: &str) -> Self {
            let dir = scratch_dir(tag);
            let root = dir.join("lemonade");
            let runtime_dir = runtime_dir_in(&root);
            fs::create_dir_all(runtime_dir.join("resources")).unwrap();
            let pins = runtime_dir.join("resources/backend_versions.json");
            fs::write(&pins, current).unwrap();
            let source = dir.join("source-archive");
            write_embeddable_with_pins(&source, packaged);
            let sha256 = sha256_hex(fs::read(&source).unwrap());
            let manifest = LemonadeInstallManifest {
                env_id: "test".to_owned(),
                version: TEST_LEMONADE_VERSION.to_owned(),
                runtime_dir: runtime_dir.clone(),
                lemond: lemond_path_in(&runtime_dir),
                lemonade: lemonade_path_in(&runtime_dir),
                backend_recipe: LLAMACPP_RECIPE.to_owned(),
                backend_name: ROCM_BACKEND_NAME.to_owned(),
                installed_at_unix_ms: 0,
            };
            cache_archive(&root, &source);
            Self {
                dir,
                pins,
                manifest,
                sha256,
            }
        }

        fn restore(&self) -> Result<Option<PinFileBackup>> {
            restore_packaged_backend_versions_with(
                &self.manifest,
                "resources/backend_versions.json",
                &self.sha256,
                || {},
            )
        }
    }

    /// [`restore_over`] with the pin file the archive ships given too.
    fn restore_over_packaged(
        tag: &str,
        packaged: &str,
        current: &str,
    ) -> (Option<PinFileBackup>, String) {
        let fixture = RestoreFixture::new(tag, packaged, current);
        let backup = fixture.restore().unwrap();
        let after = fs::read_to_string(&fixture.pins).unwrap();
        // The backup, if any, still has to be able to put the file back.
        if let Some(backup) = &backup {
            assert!(backup.previous.is_some());
        }
        (backup, after)
    }

    #[test]
    fn restore_keeps_entries_a_user_edited_and_only_resets_the_alignment_pins() {
        let current = r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783","vulkan":"b1111"},"custom":{"x":1}}"#;
        let (backup, after) = restore_over("restore-keeps-user-edits", current);

        let value: serde_json::Value = serde_json::from_str(&after).unwrap();
        assert_eq!(value["therock"]["version"], "10.1.0");
        assert_eq!(value["llamacpp"]["rocm-stable"], "b11580");
        assert_eq!(value["llamacpp"]["vulkan"], "b1111", "{after}");
        assert_eq!(value["custom"]["x"], 1, "{after}");
        assert!(backup.is_some());
    }

    #[test]
    fn restore_is_a_no_op_when_only_other_entries_differ_from_the_packaged_file() {
        let current = r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580","vulkan":"b1111"}}"#;
        let (backup, after) = restore_over("restore-noop-other-keys", current);

        assert!(backup.is_none(), "the alignment pins already match");
        assert_eq!(after, current, "the file must not be rewritten");
    }

    #[test]
    fn restore_removes_a_pin_the_packaged_file_does_not_have() {
        // A packaged file without `llamacpp.rocm-stable` must not leave the
        // kept alignment pin behind; the user's other entries still survive.
        let packaged = r#"{"therock":{"version":"10.1.0"},"llamacpp":{"vulkan":"b11393"}}"#;
        let current = r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11783","vulkan":"b1111"}}"#;
        let (backup, after) = restore_over_packaged("restore-removes-pin", packaged, current);

        assert!(backup.is_some(), "the kept rocm-stable pin is drift");
        let value: serde_json::Value = serde_json::from_str(&after).unwrap();
        assert!(value["llamacpp"].get("rocm-stable").is_none(), "{after}");
        assert_eq!(value["llamacpp"]["vulkan"], "b1111", "{after}");
        assert_eq!(value["therock"]["version"], "10.1.0");
    }

    #[test]
    fn restore_happens_when_only_the_rocm_stable_pin_drifted() {
        let current = r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11783"}}"#;
        let (backup, after) = restore_over("restore-only-rocm-stable", current);

        assert!(backup.is_some(), "a drifted llama.cpp tag alone is drift");
        let value: serde_json::Value = serde_json::from_str(&after).unwrap();
        assert_eq!(value["llamacpp"]["rocm-stable"], "b11580");
        assert_eq!(value["therock"]["version"], "10.1.0");
    }

    #[test]
    fn restore_replaces_a_pin_file_that_is_not_json_with_the_packaged_one() {
        let (backup, after) = restore_over("restore-not-json", "{ not json");

        assert!(backup.is_some());
        let value: serde_json::Value = serde_json::from_str(&after).unwrap();
        assert_eq!(value["therock"]["version"], "10.1.0");
    }

    /// A runtime tree whose pin file holds a stale kept pin, and the manifest
    /// for it. The archive cache is left empty.
    fn stale_pin_tree(tag: &str) -> (TestRoot, PathBuf, PathBuf, LemonadeInstallManifest) {
        let dir = scratch_dir(tag);
        let root = dir.join("lemonade");
        let runtime_dir = runtime_dir_in(&root);
        fs::create_dir_all(runtime_dir.join("resources")).unwrap();
        let pins = runtime_dir.join("resources/backend_versions.json");
        fs::write(
            &pins,
            r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#,
        )
        .unwrap();
        let manifest = LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: TEST_LEMONADE_VERSION.to_owned(),
            runtime_dir: runtime_dir.clone(),
            lemond: lemond_path_in(&runtime_dir),
            lemonade: lemonade_path_in(&runtime_dir),
            backend_recipe: LLAMACPP_RECIPE.to_owned(),
            backend_name: ROCM_BACKEND_NAME.to_owned(),
            installed_at_unix_ms: 0,
        };
        (dir, root, pins, manifest)
    }

    #[test]
    fn restore_without_a_cached_archive_downloads_nothing_and_leaves_the_pins() {
        // The restore runs after an install already failed (often because the
        // network is down), so it must not start a download of its own.
        let (dir, root, pins, manifest) = stale_pin_tree("restore-no-cache");
        let before = fs::read(&pins).unwrap();

        let error = restore_packaged_backend_versions_with(
            &manifest,
            "resources/backend_versions.json",
            "0000",
            || {},
        )
        .unwrap_err();

        let error = format!("{error:#}");
        assert!(
            error.contains("is not cached") && error.contains("not downloading"),
            "{error}"
        );
        assert_eq!(
            fs::read(&pins).unwrap(),
            before,
            "the pin file is untouched"
        );
        assert!(
            !root.join("downloads").exists() && !root.join("extract").exists(),
            "a missing cache must not create a download or scratch directory"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn restore_does_not_replace_a_cached_archive_that_fails_its_digest() {
        let (dir, root, pins, manifest) = stale_pin_tree("restore-bad-cache");
        let before = fs::read(&pins).unwrap();
        let source = dir.join("source-archive");
        write_embeddable_with_pins(
            &source,
            r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}"#,
        );
        cache_archive(&root, &source);

        let error = restore_packaged_backend_versions_with(
            &manifest,
            "resources/backend_versions.json",
            "not-the-digest-of-the-cached-archive",
            || {},
        )
        .unwrap_err();

        let error = format!("{error:#}");
        assert!(
            error.contains("does not match its digest") && error.contains("not downloading"),
            "{error}"
        );
        assert_eq!(
            fs::read(&pins).unwrap(),
            before,
            "the pin file is untouched"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn restore_reads_the_pin_file_after_the_archive_work_not_before() {
        let (dir, root, pins, manifest) = stale_pin_tree("restore-reads-late");
        let source = dir.join("source-archive");
        write_embeddable_with_pins(
            &source,
            r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}"#,
        );
        let sha256 = sha256_hex(fs::read(&source).unwrap());
        cache_archive(&root, &source);
        // Another process writes the pin file after this one started but
        // before it has finished with the archive.
        let concurrent = r#"{"therock":{"version":"7.14.2"},"llamacpp":{"rocm-stable":"b12000"},"custom":{"x":1}}"#;

        let backup = restore_packaged_backend_versions_with(
            &manifest,
            "resources/backend_versions.json",
            &sha256,
            || fs::write(&pins, concurrent).unwrap(),
        )
        .unwrap()
        .expect("the concurrent pins differ from the packaged ones");

        assert_eq!(
            backup.previous.as_deref(),
            Some(concurrent.as_bytes()),
            "the backup holds what was on disk when the restore wrote, not an earlier read"
        );
        let value: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&pins).unwrap()).unwrap();
        assert_eq!(value["therock"]["version"], "10.1.0");
        assert_eq!(
            value["custom"]["x"], 1,
            "the concurrent writer's other entries survive"
        );
        backup.put_back().unwrap();
        assert_eq!(fs::read_to_string(&pins).unwrap(), concurrent);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn restore_does_not_treat_an_unreadable_pin_file_as_absent() {
        // A directory where the file should be is unreadable on every platform
        // (and, like a sharing violation, is not `NotFound`). The restore must
        // fail without producing a backup that would delete the path later.
        let (dir, root, pins, manifest) = stale_pin_tree("restore-unreadable");
        fs::remove_file(&pins).unwrap();
        fs::create_dir(&pins).unwrap();
        fs::write(pins.join("keep"), b"kept").unwrap();
        let source = dir.join("source-archive");
        write_embeddable_with_pins(
            &source,
            r#"{"therock":{"version":"10.1.0"},"llamacpp":{"rocm-stable":"b11580"}}"#,
        );
        let sha256 = sha256_hex(fs::read(&source).unwrap());
        cache_archive(&root, &source);

        let error = restore_packaged_backend_versions_with(
            &manifest,
            "resources/backend_versions.json",
            &sha256,
            || {},
        )
        .unwrap_err();

        let error = format!("{error:#}");
        assert!(error.contains("could not read"), "{error}");
        assert!(
            pins.is_dir() && pins.join("keep").is_file(),
            "the unreadable path is left exactly as it was"
        );
        assert_no_pin_temp_files(pins.parent().unwrap());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_backup_of_a_missing_pin_file_removes_the_file_again() {
        let dir = scratch_dir("pin-backup-missing");
        let pins = dir.join("backend_versions.json");
        fs::write(&pins, b"restored").unwrap();

        PinFileBackup::new(pins.clone(), None).put_back().unwrap();
        assert!(!pins.exists());
        // Already gone is not an error.
        PinFileBackup::new(pins, None).put_back().unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    /// Restoring the packaged pins never writes through a file another writer
    /// already staged next to `backend_versions.json`. The occupied names are
    /// the ones the retired clock-and-pid temp naming would have picked
    /// (`backend_versions.pins.tmp-<millis>-<pid>`), so a restore that still
    /// used one would truncate a foreign file and rename it into place.
    /// The restore tests above would pass for either writer; the foreign files
    /// are what tell them apart.
    #[test]
    fn restoring_the_packaged_pins_never_reuses_another_writers_temp_file() {
        let drifted = r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#;
        let fixture = RestoreFixture::new(
            "restore-foreign-temp",
            r#"{"therock":{"version":"7.13.0"},"llamacpp":{"rocm-stable":"b9752"}}"#,
            drifted,
        );

        // Each attempt starts from the drifted file again, since a restore of
        // an already restored file writes nothing.
        let mut restored = None;
        assert_write_spares_foreign_temp_files(
            |millis| retired_pin_temp_path(&fixture.pins, millis),
            || {
                fs::write(&fixture.pins, drifted)?;
                restored = fixture.restore()?;
                Ok(())
            },
        )
        .unwrap();

        let after = fs::read_to_string(&fixture.pins).unwrap();
        let value: serde_json::Value = serde_json::from_str(&after).unwrap();
        assert_eq!(value["therock"]["version"], "7.13.0", "{after}");
        assert_eq!(value["llamacpp"]["rocm-stable"], "b9752", "{after}");
        assert!(restored.is_some(), "a drifted pin file must be restored");
        assert_no_pin_temp_files(fixture.pins.parent().unwrap());
        fs::remove_dir_all(&fixture.dir).ok();
    }

    /// Putting a backup back spares foreign staged files for the same reason.
    #[test]
    fn putting_a_pin_file_backup_back_never_reuses_another_writers_temp_file() {
        let dir = scratch_dir("pin-backup-foreign-temp");
        let pins = dir.join("backend_versions.json");
        let previous = br#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#;
        fs::write(&pins, br#"{"therock":{"version":"7.13.0"}}"#).unwrap();

        assert_write_spares_foreign_temp_files(
            |millis| retired_pin_temp_path(&pins, millis),
            || PinFileBackup::new(pins.clone(), Some(previous.to_vec())).put_back(),
        )
        .unwrap();

        assert_eq!(fs::read(&pins).unwrap(), previous);
        assert_no_pin_temp_files(&dir);
        fs::remove_dir_all(&dir).ok();
    }

    /// A put-back onto a runtime tree that has been removed fails, as it did
    /// before the shared atomic writer, and recreates nothing: the shared
    /// writer would build `resources/` just to hold the pin file. The failure
    /// message and the absent directory are asserted together, since the
    /// warning the caller prints says the previous file could not be put back.
    #[test]
    fn putting_a_pin_file_backup_back_into_a_removed_tree_fails_and_recreates_nothing() {
        let dir = scratch_dir("pin-backup-removed-tree");
        let resources = dir.join("runtime").join("resources");
        let pins = resources.join("backend_versions.json");

        let error = PinFileBackup::new(pins, Some(b"{}".to_vec()))
            .put_back()
            .expect_err("the tree is gone, so the previous pins cannot be put back into it");

        let text = format!("{error:#}");
        assert!(
            text.contains("failed to put back") && text.contains("not recreating"),
            "{text}"
        );
        assert!(
            !resources.exists(),
            "put_back recreated {}",
            resources.display()
        );
        assert!(!dir.join("runtime").exists(), "put_back recreated the tree");
        fs::remove_dir_all(&dir).ok();
    }

    /// The restore has the same rule: a runtime tree removed while the archive
    /// was being read is not rebuilt around a freshly written pin file.
    #[test]
    fn restoring_the_packaged_pins_into_a_removed_tree_fails_and_recreates_nothing() {
        let fixture = RestoreFixture::new(
            "restore-removed-tree",
            r#"{"therock":{"version":"7.13.0"},"llamacpp":{"rocm-stable":"b9752"}}"#,
            r#"{"therock":{"version":"7.14.1"},"llamacpp":{"rocm-stable":"b11783"}}"#,
        );
        let runtime_dir = fixture.manifest.runtime_dir.clone();

        let error = restore_packaged_backend_versions_with(
            &fixture.manifest,
            "resources/backend_versions.json",
            &fixture.sha256,
            || fs::remove_dir_all(&runtime_dir).unwrap(),
        )
        .expect_err("the tree is gone, so the packaged pins cannot be written into it");

        let text = format!("{error:#}");
        assert!(
            text.contains("failed to restore") && text.contains("not recreating"),
            "{text}"
        );
        assert!(
            !runtime_dir.exists(),
            "the restore recreated {}",
            runtime_dir.display()
        );
        fs::remove_dir_all(&fixture.dir).ok();
    }

    #[test]
    fn lemonade_root_uses_requested_engine_root() {
        let paths = AppPaths {
            config_dir: PathBuf::from("C:/Users/test/.rocm"),
            data_dir: PathBuf::from("C:/Users/test/.rocm"),
            cache_dir: PathBuf::from("C:/Users/test/.rocm/cache"),
        };
        let engine_root = PathBuf::from("D:/path/to/therock_venvs/engines");

        assert_eq!(
            lemonade_root(&paths, Some(&engine_root)),
            normalize_runtime_path_for_host(&engine_root).join(ENGINE_NAME)
        );
    }
}

/// Property test for the whole install path (`prepare_embeddable_with`), judged
/// on the filesystem by `archive_props` rather than by re-deriving the
/// extractor's own path checks. The extractor's own tar and zip property tests
/// are in `archive_extract::archive_properties`.
#[cfg(all(test, unix))]
mod archive_properties {
    use proptest::prelude::*;
    use rocm_core::crypto::sha256_hex;

    use super::{
        AppPaths, installed_runtime_version, lemonade_path_in, lemonade_root, lemond_path_in,
        prepare_embeddable_with, runtime_dir_in,
    };
    use crate::archive_props::{
        Entry, Expect, Kind, Modes, benign_entries, entries, note_mode_scope, run_case,
        run_property, tar_gz_bytes,
    };

    /// What an install promises: the extractor it runs rejects every link kind
    /// and masks the modes the archive carries, so the installed tree is held to
    /// the whole contract, not just "no escape".
    const FULL: Expect = Expect {
        modes: Modes::Safe,
        no_outward_links: true,
    };

    /// Hostile entries — or benign names carrying hostile modes, which the
    /// extractor accepts — sometimes alongside a well-formed embeddable root,
    /// so the search-and-copy half of the install is reached too. Fully
    /// hostile archives alone almost never get past extraction (the extractor
    /// fails closed on the first bad entry), which would leave the copy step
    /// untested.
    fn install_entries() -> impl Strategy<Value = Vec<Entry>> {
        let modes = prop::sample::select(vec![0o644, 0o755, 0o4755, 0o2775, 0o777, 0o666]);
        let benign = (benign_entries(), modes).prop_map(|(mut entries, mode)| {
            for entry in &mut entries {
                entry.mode = mode;
            }
            entries
        });
        let body = prop_oneof![entries(), benign];
        (body, any::<bool>(), any::<bool>()).prop_map(|(mut entries, with_root, first)| {
            if with_root {
                let root = [
                    Entry {
                        name: b"e/lemond".to_vec(),
                        kind: Kind::File(b"lemond".to_vec()),
                        mode: 0o755,
                    },
                    Entry {
                        name: b"e/lemonade".to_vec(),
                        kind: Kind::File(b"lemonade".to_vec()),
                        mode: 0o755,
                    },
                ];
                if first {
                    entries.splice(0..0, root);
                } else {
                    entries.extend(root);
                }
            }
            entries
        })
    }

    /// The whole `prepare_embeddable` path — digest check, extract, root
    /// search, copy into the runtime tree, version marker — over hostile
    /// archives. Beyond "nothing outside the engine root changes", a failed
    /// install must never leave the version marker that tells the next run the
    /// runtime is complete.
    #[test]
    fn install_never_escapes_and_never_marks_a_failed_install_complete() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Reach of the install half: a property over installs that all fail
        // at extraction would say nothing about the copy step.
        let (cases, installed) = (AtomicUsize::new(0), AtomicUsize::new(0));
        note_mode_scope("lemonade-install", FULL.modes);
        run_property(
            "lemonade-install",
            256,
            install_entries(),
            None,
            |layout, entries| {
                cases.fetch_add(1, Ordering::Relaxed);
                let bytes = tar_gz_bytes(entries);
                let digest = sha256_hex(&bytes);
                let paths = AppPaths {
                    config_dir: layout.dest.join("config"),
                    data_dir: layout.dest.join("data"),
                    cache_dir: layout.dest.join("cache"),
                };
                let mut install_result = None;
                let outcome = run_case(
                    layout,
                    "staged.tar.gz",
                    &bytes,
                    &[&layout.dest],
                    &layout.dest,
                    |layout, archive| {
                        let result = prepare_embeddable_with(
                            &paths,
                            Some(&layout.dest),
                            false,
                            "9.9.9",
                            &digest,
                            |_, destination| {
                                std::fs::copy(archive, destination)?;
                                Ok(())
                            },
                        );
                        install_result = Some(result.is_ok());
                        if result.is_ok() {
                            installed.fetch_add(1, Ordering::Relaxed);
                        }
                        result.map(|_| ())
                    },
                );
                outcome.judge(FULL)?;
                let runtime_dir = runtime_dir_in(&lemonade_root(&paths, Some(&layout.dest)));
                let marker = installed_runtime_version(&runtime_dir);
                if install_result == Some(false) && marker.is_some() {
                    return Err(format!(
                        "failed install left version marker {marker:?}: {outcome:#?}"
                    ));
                }
                if marker.is_some()
                    && !(lemond_path_in(&runtime_dir).is_file()
                        && lemonade_path_in(&runtime_dir).is_file())
                {
                    return Err(format!("marker without binaries: {outcome:#?}"));
                }
                Ok(())
            },
        )
        .unwrap();
        let (cases, installed) = (cases.into_inner(), installed.into_inner());
        eprintln!("[lemonade-install] {installed}/{cases} hostile archives installed successfully");
        assert!(
            installed * 100 / cases.max(1) >= 5,
            "install reach too low: {installed}/{cases} reached a completed install"
        );
    }
}
