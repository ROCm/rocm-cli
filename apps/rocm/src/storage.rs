// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm storage` command handlers.
//!
//! Every SDK install that resolves a new version gets its own multi-gigabyte
//! runtime folder (`runtime_key()` folds the version into the key), and nothing
//! ever removed the old ones. This module adds the two missing halves: a
//! read-only report of what is on disk, and a bounded, heavily guarded way to
//! reclaim the space.
//!
//! The removal path deliberately owns no deletion logic of its own. Runtime
//! removal delegates to [`crate::runtimes_cmd::uninstall_runtime`] per selected key so
//! config/marker cleanup stays in one place, and the guard that decides whether
//! a folder may be touched at all is the existing
//! [`crate::runtime_uninstall::should_remove_runtime_install_root`]. What lives here is only the
//! *selection* policy — which is exactly the part that needs to be conservative,
//! because prune acts on a set the user never enumerated.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rocm_core::{AppPaths, RocmCliConfig, require_yes_or_interactive};
use serde::Serialize;

use crate::cli_report::{JsonOrText, print_json_or_text};
use crate::runtimes_cmd::{
    ActiveRuntimeMarker, InstallRootDecision, active_runtime_marker_path,
    should_remove_runtime_install_root,
};
use crate::uninstall_plan::{UninstallPlan, UninstallPlanEntry, confirm_uninstall, remove_path};
use crate::{StorageCommand, format_bytes, therock};

/// Recent installs kept per retention bucket by default (see
/// [`retention_group`]): the one in use plus one rollback target. This is the
/// natural floor rather than a tuned value — see the maintainer question in the
/// pull request description.
pub(crate) const DEFAULT_KEEP: usize = 2;

// ---------------------------------------------------------------------------
// Best-effort directory sizing
// ---------------------------------------------------------------------------

/// Result of walking one directory tree.
///
/// `complete` is false when any entry below the root could not be read. A
/// partial or failed measurement is never an error: a user who is out of disk
/// needs the rest of the report more than they need strictness (same tolerant
/// posture as `prune_old_logs`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Measurement {
    pub bytes: u64,
    pub complete: bool,
}

/// Walk `path` and total the apparent size of every regular file below it.
///
/// Symlinks *below* the root are counted as their own (tiny) size and never
/// followed, so a symlinked-in model folder is not attributed to the runtime
/// that points at it. The root itself is resolved with `metadata` rather than
/// `symlink_metadata`: relocating a cache to a bigger disk by symlinking it is
/// normal, and measuring the link instead of its target reported a multi-gigabyte
/// cache as a few bytes, marked complete. This also keeps sizing consistent with
/// the `Path::exists` gates in [`PathUsage::measure`] and [`build_report`],
/// which follow the link too.
pub(crate) fn measure_path(path: &Path) -> Measurement {
    let Ok(metadata) = std::fs::metadata(path) else {
        return Measurement {
            bytes: 0,
            complete: false,
        };
    };
    if !metadata.is_dir() {
        return Measurement {
            bytes: metadata.len(),
            complete: true,
        };
    }

    let mut total = 0_u64;
    let mut complete = true;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            complete = false;
            continue;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                complete = false;
                continue;
            };
            let Ok(metadata) = entry
                .metadata()
                .or_else(|_| entry.path().symlink_metadata())
            else {
                complete = false;
                continue;
            };
            if metadata.is_dir() && !metadata.is_symlink() {
                stack.push(entry.path());
            } else {
                total = total.saturating_add(metadata.len());
            }
        }
    }
    Measurement {
        bytes: total,
        complete,
    }
}

/// One measured location in the report.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PathUsage {
    pub label: String,
    pub path: PathBuf,
    pub exists: bool,
    /// `None` when the size could not be determined at all.
    pub size_bytes: Option<u64>,
    /// False when part of the tree was unreadable and the total is a floor.
    pub size_complete: bool,
    /// Plain-English note, used to flag caches shared with other tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl PathUsage {
    fn measure(label: impl Into<String>, path: PathBuf, note: Option<String>) -> Self {
        let exists = path.exists();
        let measurement = exists.then(|| measure_path(&path));
        Self {
            label: label.into(),
            exists,
            size_bytes: measurement.map(|value| value.bytes),
            size_complete: measurement.is_some_and(|value| value.complete),
            note,
            path,
        }
    }

    fn size_text(&self) -> String {
        match self.size_bytes {
            None if !self.exists => "not present".to_owned(),
            None => "unknown size (unreadable)".to_owned(),
            Some(bytes) if self.size_complete => format_bytes(bytes),
            Some(bytes) => format!("{} or more (part unreadable)", format_bytes(bytes)),
        }
    }
}

// ---------------------------------------------------------------------------
// Retention policy
// ---------------------------------------------------------------------------

/// Why a runtime is being kept. Every skip is reported, in the existing
/// "Left alone:" style, so the user can see what prune declined to touch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum HoldReason {
    Active,
    Previous,
    Default,
    Marker,
    NotOwned,
    WithinKeepLimit,
}

impl HoldReason {
    pub(crate) const fn describe(&self) -> &'static str {
        match self {
            Self::Active => "in use right now",
            Self::Previous => "the rollback target for `rocm runtimes rollback`",
            Self::Default => "the configured default",
            Self::Marker => "named by the active install marker",
            Self::NotOwned => "added with adopt or import, so ROCm CLI does not own the folder",
            Self::WithinKeepLimit => {
                "one of the most recent installs kept for this GPU family and toolchain choice"
            }
        }
    }
}

/// The inputs the retention decision depends on, split out from `AppPaths` so
/// the policy is unit-testable without touching the filesystem.
#[derive(Debug, Clone, Default)]
pub(crate) struct RetentionInputs {
    pub active_runtime_key: Option<String>,
    pub previous_runtime_key: Option<String>,
    pub default_runtime_id: Option<String>,
    pub marker_runtime_keys: Vec<String>,
}

impl RetentionInputs {
    fn from_config(config: &RocmCliConfig, marker: Option<&ActiveRuntimeMarker>) -> Self {
        let mut marker_runtime_keys = Vec::new();
        if let Some(marker) = marker {
            marker_runtime_keys.push(marker.runtime_key.clone());
            if let Some(previous) = marker.previous_runtime_key.clone() {
                marker_runtime_keys.push(previous);
            }
        }
        Self {
            active_runtime_key: config.active_runtime_key.clone(),
            previous_runtime_key: config.previous_runtime_key.clone(),
            default_runtime_id: config.default_runtime_id.clone(),
            marker_runtime_keys,
        }
    }
}

fn matches_ignore_case(value: Option<&str>, other: &str) -> bool {
    value.is_some_and(|value| value.eq_ignore_ascii_case(other))
}

/// The install the configured default actually resolves to, if any.
///
/// `default_runtime_id` carries no version — it is `therock-<channel>:<family>`
/// — so every install of one channel and family shares it, and installing or
/// updating sets it on every real machine. Holding every id match would
/// therefore hold the whole family and make `--keep` inert. The default only
/// holds an install when it names exactly one, which is the same
/// "matches exactly one" rule `current_runtime_manifest` applies when it
/// resolves the default everywhere else. When it is ambiguous the install that
/// is genuinely in use is still held by [`HoldReason::Active`].
pub(crate) fn resolved_default_runtime_key(
    manifests: &[therock::InstalledRuntimeManifest],
    inputs: &RetentionInputs,
) -> Option<String> {
    let default_runtime_id = inputs.default_runtime_id.as_deref()?;
    let mut matches = manifests
        .iter()
        .filter(|manifest| manifest.runtime_id.eq_ignore_ascii_case(default_runtime_id));
    let first = matches.next()?;
    matches.next().is_none().then(|| first.runtime_key.clone())
}

/// The hold that applies to a runtime regardless of how recent it is.
///
/// `default_key` is the output of [`resolved_default_runtime_key`] for the same
/// manifest set.
///
/// Ordered most-specific first so the reported reason is the most useful one.
pub(crate) fn unconditional_hold(
    manifest: &therock::InstalledRuntimeManifest,
    inputs: &RetentionInputs,
    default_key: Option<&str>,
) -> Option<HoldReason> {
    let key = manifest.runtime_key.as_str();
    if matches_ignore_case(inputs.active_runtime_key.as_deref(), key) {
        return Some(HoldReason::Active);
    }
    if matches_ignore_case(inputs.previous_runtime_key.as_deref(), key) {
        return Some(HoldReason::Previous);
    }
    if matches_ignore_case(default_key, key) {
        return Some(HoldReason::Default);
    }
    if inputs
        .marker_runtime_keys
        .iter()
        .any(|marker_key| marker_key.eq_ignore_ascii_case(key))
    {
        return Some(HoldReason::Marker);
    }
    if manifest.read_only || manifest.imported_from.is_some() {
        return Some(HoldReason::NotOwned);
    }
    None
}

/// Retention group: a multi-GPU machine legitimately keeps one install per
/// family, so recency is only ever compared inside a
/// channel/format/family/toolchain bucket.
///
/// The toolchain axis exists because the compiler is opt-in: `rocm install sdk`
/// and `rocm install sdk --devel` at the same version produce two *separate*
/// runtimes, since `wheel_runtime_key` hashes the requested package specs.
/// Without this axis they compete for the same `--keep` slots, so prune can
/// retain the newer runtime-only install and delete the toolchain one — a
/// multi-gigabyte download the user explicitly asked for, gone without ever
/// being named as a choice. They are not substitutes for each other, so they do
/// not compete.
fn retention_group(manifest: &therock::InstalledRuntimeManifest) -> (String, String, String, bool) {
    (
        manifest.channel.to_ascii_lowercase(),
        manifest.format.to_ascii_lowercase(),
        manifest.family.to_ascii_lowercase(),
        manifest.includes_devel(),
    )
}

/// Pure retention policy: which runtime keys are eligible for removal, and why
/// each of the others is being kept.
///
/// Filesystem-level guards (`should_remove_runtime_install_root`, the protected
/// path check) are applied later, in [`build_prune_plan`]; this half is
/// deliberately side-effect free so it can be tested directly.
pub(crate) fn select_runtimes_to_remove(
    manifests: &[therock::InstalledRuntimeManifest],
    inputs: &RetentionInputs,
    keep: usize,
) -> (Vec<String>, Vec<(String, HoldReason)>) {
    let mut held: Vec<(String, HoldReason)> = Vec::new();
    let mut groups: BTreeMap<
        (String, String, String, bool),
        Vec<&therock::InstalledRuntimeManifest>,
    > = BTreeMap::new();
    let default_key = resolved_default_runtime_key(manifests, inputs);

    for manifest in manifests {
        if let Some(reason) = unconditional_hold(manifest, inputs, default_key.as_deref()) {
            held.push((manifest.runtime_key.clone(), reason));
            continue;
        }
        groups
            .entry(retention_group(manifest))
            .or_default()
            .push(manifest);
    }

    let mut removable = Vec::new();
    for candidates in groups.values_mut() {
        // Newest first; ties broken by key so the order is deterministic.
        candidates.sort_by(|left, right| {
            right
                .installed_at_unix_ms
                .cmp(&left.installed_at_unix_ms)
                .then_with(|| left.runtime_key.cmp(&right.runtime_key))
        });
        for (index, manifest) in candidates.iter().enumerate() {
            if index < keep {
                held.push((manifest.runtime_key.clone(), HoldReason::WithinKeepLimit));
            } else {
                removable.push(manifest.runtime_key.clone());
            }
        }
    }

    removable.sort();
    held.sort_by(|left, right| left.0.cmp(&right.0));
    (removable, held)
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub(crate) struct RuntimeUsage {
    pub runtime_key: String,
    pub runtime_id: String,
    pub channel: String,
    pub format: String,
    pub family: String,
    pub version: String,
    pub install_root: PathBuf,
    pub size_bytes: Option<u64>,
    pub size_complete: bool,
    pub active: bool,
    pub previous: bool,
    pub default_runtime: bool,
    /// `None` when nothing holds this install back from a future cleanup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hold_reason: Option<HoldReason>,
}

/// Whether Lemonade's install record points at a tree.
///
/// `Unused` means unused right now: the record points at another tree that
/// really holds an install. It says nothing about the future. Lemonade installs
/// into the active ROCm install's folder, so a copy inside a registered ROCm
/// install is reused the moment that install becomes active, and only the data
/// folder's copy, which no ROCm install owns, is ever offered as reclaimable. A
/// record that names a folder with nothing in it, or that cannot be read, leaves
/// it unknown which copy works, so no tree is called unused. In every case the
/// advice must not tell a user to delete a copy that a later serve would reuse,
/// which would force a reinstall of roughly 25 GiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum EngineInstallStatus {
    /// The install record points here, and the install is there.
    InUse,
    /// The record points at another tree that holds an install, so nothing uses
    /// this one.
    Unused,
    /// The record names a folder that holds no install, so no copy is in use.
    RecordWithoutInstall,
    /// A record exists but could not be read, so it is not known which copy is
    /// in use.
    RecordUnreadable,
    /// Lemonade has no install record at all.
    NotRecorded,
}

/// Decide a tree's status from the install record.
fn classify_engine_install(
    record: &rocm_engine_lemonade::InstallRecord,
    tree: &Path,
) -> EngineInstallStatus {
    use rocm_engine_lemonade::InstallRecord;
    match record {
        InstallRecord::NotRecorded => EngineInstallStatus::NotRecorded,
        InstallRecord::Unreadable(_) => EngineInstallStatus::RecordUnreadable,
        InstallRecord::Recorded {
            holds_install: false,
            ..
        } => EngineInstallStatus::RecordWithoutInstall,
        InstallRecord::Recorded { runtime_dir, .. }
            if rocm_core::runtime_path_is_same_or_inside(runtime_dir, tree) =>
        {
            EngineInstallStatus::InUse
        }
        InstallRecord::Recorded { .. } => EngineInstallStatus::Unused,
    }
}

/// One Lemonade install tree found on disk.
///
/// A self-managed engine installs into the active ROCm runtime's own folder
/// when one is active, and into the data folder otherwise, so the same host
/// can carry a full copy in each. Before this row existed the only trace of a
/// second copy was a larger runtime size and data-folder total.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct EngineInstallUsage {
    pub engine: String,
    pub path: PathBuf,
    /// The runtime whose folder holds this tree, `None` for the data folder.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_key: Option<String>,
    pub size_bytes: u64,
    pub size_complete: bool,
    pub status: EngineInstallStatus,
    /// Whether the report offers this copy for deletion: unused right now and
    /// not inside a registered ROCm install, where it would be reused when that
    /// install becomes active.
    pub reclaimable: bool,
    /// Why the status could not be decided, for the two record-problem states.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub record_note: Option<String>,
    /// Whether `rocm runtimes uninstall` deletes this tree along with its
    /// runtime: `true` only when the rule uninstall applies
    /// (`should_remove_runtime_install_root`) decides `Remove`. `ReadOnly` and
    /// `ManifestMismatch` keep the folder, and so the copy; `NotEstablished`
    /// and an `Err` refuse the uninstall. `false` for the data folder's tree,
    /// which belongs to no runtime.
    pub removed_with_runtime: bool,
    /// The report's note on what uninstalling the runtime does to this copy,
    /// worded from that same decision
    /// ([`crate::runtime_uninstall::lemonade_copy_note`]); `None` for the data
    /// folder's tree.
    #[serde(skip)]
    pub runtime_note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct StorageReport {
    pub runtimes: Vec<RuntimeUsage>,
    pub runtimes_total_bytes: u64,
    /// Engine installs ROCm CLI made. A tree inside a runtime folder is also
    /// part of that runtime's size above.
    pub engines: Vec<EngineInstallUsage>,
    pub rocm_cli: Vec<PathUsage>,
    /// Caches ROCm CLI uses but does not own. Reported, never deleted.
    pub shared_with_other_tools: Vec<PathUsage>,
}

fn read_active_runtime_marker(paths: &AppPaths) -> Option<ActiveRuntimeMarker> {
    let path = active_runtime_marker_path(paths);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Cache of downloaded SDK archives — everything here can be fetched again.
fn download_cache_dir(paths: &AppPaths) -> PathBuf {
    paths.cache_dir.join("therock")
}

/// Cache of downloaded helper-tool archives (the `uv` installer today).
fn tool_download_cache_dir(paths: &AppPaths) -> PathBuf {
    paths.cache_dir.join("tools")
}

/// Best guess at the user's shared `uv` cache, which is used by every uv
/// project on the machine, not just ROCm CLI.
fn shared_uv_cache_dir() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("UV_CACHE_DIR").filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(value));
    }
    let home = rocm_core::runtime_home_dir()?;
    if rocm_core::runtime_is_windows() {
        Some(home.join("AppData").join("Local").join("uv").join("cache"))
    } else {
        Some(home.join(".cache").join("uv"))
    }
}

/// Best guess at the shared Hugging Face cache. Model weights are large, slow
/// to refetch, sometimes gated, and often the user's own — reported only.
fn shared_model_cache_dir() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("HF_HOME").filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(value).join("hub"));
    }
    let home = rocm_core::runtime_home_dir()?;
    Some(home.join(".cache").join("huggingface"))
}

/// Every Lemonade tree ROCm CLI could have installed: the data folder's, and
/// one per registered runtime (where it goes while that runtime is active).
/// Only the install parts are measured (`install_tree_dirs`), not the record,
/// logs and server state that share the data folder's tree.
fn lemonade_install_usages(
    paths: &AppPaths,
    manifests: &[therock::InstalledRuntimeManifest],
) -> Vec<EngineInstallUsage> {
    let record = rocm_engine_lemonade::install_record(paths);
    let record_note = match &record {
        rocm_engine_lemonade::InstallRecord::Unreadable(error) => Some(format!(
            "Lemonade's install record could not be read ({error}), so it is not known which copy is in use"
        )),
        rocm_engine_lemonade::InstallRecord::Recorded {
            runtime_dir,
            holds_install: false,
        } => Some(format!(
            "Lemonade's install record names {}, which holds no install, so no copy is in use",
            runtime_dir.display()
        )),
        _ => None,
    };
    let candidates = std::iter::once((
        None,
        rocm_engine_lemonade::install_tree_root(paths, None),
        false,
        None,
    ))
    .chain(manifests.iter().map(|manifest| {
        let verdict = should_remove_runtime_install_root(paths, manifest);
        (
            Some(manifest.runtime_key.clone()),
            rocm_engine_lemonade::install_tree_root(
                paths,
                Some(&manifest.install_root.join("engines")),
            ),
            verdict
                .as_ref()
                .copied()
                .is_ok_and(InstallRootDecision::should_remove),
            Some(crate::runtime_uninstall::lemonade_copy_note(
                &verdict,
                &manifest.install_root,
            )),
        )
    }));
    candidates
        .filter_map(|(runtime_key, path, removed_with_runtime, runtime_note)| {
            let parts = rocm_engine_lemonade::install_tree_dirs(&path);
            let present = parts
                .iter()
                .filter(|part| part.exists())
                .collect::<Vec<_>>();
            if present.is_empty() {
                return None;
            }
            let (size_bytes, size_complete) =
                present
                    .iter()
                    .fold((0_u64, true), |(bytes, complete), part| {
                        let measured = measure_path(part);
                        (
                            bytes.saturating_add(measured.bytes),
                            complete && measured.complete,
                        )
                    });
            let status = classify_engine_install(&record, &path);
            let reclaimable = status == EngineInstallStatus::Unused && runtime_key.is_none();
            Some(EngineInstallUsage {
                engine: "lemonade".to_owned(),
                path,
                runtime_key,
                size_bytes,
                size_complete,
                status,
                reclaimable,
                record_note: record_note.clone(),
                removed_with_runtime,
                runtime_note,
            })
        })
        .collect()
}

pub(crate) fn build_report(paths: &AppPaths, config: &RocmCliConfig) -> Result<StorageReport> {
    let manifests = therock::load_runtime_manifests(paths)?;
    let marker = read_active_runtime_marker(paths);
    let inputs = RetentionInputs::from_config(config, marker.as_ref());
    let default_key = resolved_default_runtime_key(&manifests, &inputs);

    let mut runtimes = Vec::new();
    let mut runtimes_total_bytes = 0_u64;
    for manifest in &manifests {
        let measurement = manifest
            .install_root
            .exists()
            .then(|| measure_path(&manifest.install_root));
        if let Some(measurement) = measurement {
            runtimes_total_bytes = runtimes_total_bytes.saturating_add(measurement.bytes);
        }
        runtimes.push(RuntimeUsage {
            active: matches_ignore_case(
                inputs.active_runtime_key.as_deref(),
                &manifest.runtime_key,
            ),
            previous: matches_ignore_case(
                inputs.previous_runtime_key.as_deref(),
                &manifest.runtime_key,
            ),
            default_runtime: matches_ignore_case(default_key.as_deref(), &manifest.runtime_key),
            hold_reason: unconditional_hold(manifest, &inputs, default_key.as_deref()),
            runtime_key: manifest.runtime_key.clone(),
            runtime_id: manifest.runtime_id.clone(),
            channel: manifest.channel.clone(),
            format: manifest.format.clone(),
            family: manifest.family.clone(),
            version: manifest.version.clone(),
            install_root: manifest.install_root.clone(),
            size_bytes: measurement.map(|value| value.bytes),
            size_complete: measurement.is_some_and(|value| value.complete),
        });
    }
    runtimes.sort_by(|left, right| left.runtime_key.cmp(&right.runtime_key));

    let rocm_cli = vec![
        PathUsage::measure(
            "downloaded ROCm archives",
            download_cache_dir(paths),
            Some("can be downloaded again; safe to remove".to_owned()),
        ),
        PathUsage::measure(
            "downloaded helper tools",
            tool_download_cache_dir(paths),
            Some("can be downloaded again; safe to remove".to_owned()),
        ),
        PathUsage::measure("ROCm CLI cache folder", paths.cache_dir.clone(), None),
        PathUsage::measure("ROCm CLI data folder", paths.data_dir.clone(), None),
        // One JSON record per `rocm serve --managed` launch, kept after the
        // server exits. Never mentioned anywhere and no `rocm storage` command
        // removes them, so the folder was invisible to a user asking what is on
        // disk. Reported, never touched by any prune path here - deleting these
        // belongs to `rocm services prune` / `rocm services remove`, which is
        // why the note names `prune` as the way to reclaim the space.
        //
        // The note names the engine log too, not just the record: `measure`
        // walks the whole folder, and every managed launch leaves an
        // `<service_id>.log` beside the manifest. `ManagedServiceRecord::new`
        // only *computes* that path (via `AppPaths::service_log_path`) - it
        // writes nothing. The file is created by the launch site,
        // `spawn_managed_engine_child` (in `service_launch/spawn.rs`) for
        // `rocm serve --managed` and `supervise_service` in `rocmd` on the
        // supervised/recovery path. What *fills* it differs by platform, so the
        // redirect cannot be stated unqualified: `supervise_service` redirects
        // the engine child's stdout/stderr into it on every platform, and so
        // does `spawn_managed_engine_child` on Unix, but on Windows that
        // function takes the `spawn_detached_no_inherit` branch, which passes
        // no std handles at all. What keeps the Windows file non-empty is the
        // `--log-path` the `rocm serve --managed` path hands the child (see
        // `builtin_engine_serve_http_args`), which makes the engine adapter
        // append the server's own output; on Unix that adapter output lands in
        // the same file on top of the redirect. Nothing rotates that log, so on
        // a host that has served real models the size printed here is dominated
        // by logs - a note promising only "small files" would contradict the
        // number beside it.
        PathUsage::measure(
            "local server records",
            paths.services_dir(),
            Some(
                "one record plus the engine log per local server launch, kept after it stops; list them with `rocm services list --all`, reclaim the space with `rocm services prune`"
                    .to_owned(),
            ),
        ),
    ];

    let mut shared_with_other_tools = vec![PathUsage::measure(
        "downloaded models",
        paths.data_dir.join("models"),
        Some(
            "model files are slow to download again and may be yours; ROCm CLI never removes them"
                .to_owned(),
        ),
    )];
    if let Some(path) = shared_uv_cache_dir() {
        shared_with_other_tools.push(PathUsage::measure(
            "uv package cache",
            path,
            Some("shared with every other uv project on this computer".to_owned()),
        ));
    }
    if let Some(path) = shared_model_cache_dir() {
        shared_with_other_tools.push(PathUsage::measure(
            "Hugging Face model cache",
            path,
            Some("shared with other tools; ROCm CLI never removes it".to_owned()),
        ));
    }

    let engines = lemonade_install_usages(paths, &manifests);

    Ok(StorageReport {
        runtimes,
        runtimes_total_bytes,
        engines,
        rocm_cli,
        shared_with_other_tools,
    })
}

pub(crate) fn render_report(report: &StorageReport) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "disk space used by ROCm CLI");
    let _ = writeln!(output);
    let _ = writeln!(output, "ROCm installs:");
    if report.runtimes.is_empty() {
        let _ = writeln!(output, "  none");
    }
    for runtime in &report.runtimes {
        let size = match runtime.size_bytes {
            None => "unknown size (folder missing or unreadable)".to_owned(),
            Some(bytes) if runtime.size_complete => format_bytes(bytes),
            Some(bytes) => format!("{} or more (part unreadable)", format_bytes(bytes)),
        };
        let _ = writeln!(
            output,
            "  - {} version={} {size}",
            runtime.runtime_key, runtime.version
        );
        let _ = writeln!(output, "      folder: {}", runtime.install_root.display());
        let mut labels = Vec::new();
        if runtime.active {
            labels.push("in use");
        }
        if runtime.previous {
            labels.push("rollback target");
        }
        if runtime.default_runtime {
            labels.push("default");
        }
        if !labels.is_empty() {
            let _ = writeln!(output, "      status: {}", labels.join(", "));
        }
    }
    let _ = writeln!(
        output,
        "  total: {}",
        format_bytes(report.runtimes_total_bytes)
    );

    let _ = writeln!(output);
    let _ = writeln!(output, "Engine installs:");
    if report.engines.is_empty() {
        let _ = writeln!(output, "  none");
    }
    for usage in &report.engines {
        let size = if usage.size_complete {
            format_bytes(usage.size_bytes)
        } else {
            format!(
                "{} or more (part unreadable)",
                format_bytes(usage.size_bytes)
            )
        };
        let location = usage.runtime_key.as_deref().map_or_else(
            || "data folder".to_owned(),
            |key| format!("inside ROCm install {key}"),
        );
        let _ = writeln!(
            output,
            "  - {} ({location}): {size} ({})",
            usage.engine,
            usage.path.display()
        );
        let status = match usage.status {
            EngineInstallStatus::InUse => "in use",
            EngineInstallStatus::Unused => "not used right now; Lemonade runs from another install",
            EngineInstallStatus::RecordWithoutInstall => {
                "not known to be used; the install record names a folder with no install"
            }
            EngineInstallStatus::RecordUnreadable => {
                "not known to be used; the install record could not be read"
            }
            EngineInstallStatus::NotRecorded => "not recorded as installed",
        };
        let _ = writeln!(output, "      status: {status}");
        if usage.reclaimable {
            let _ = writeln!(
                output,
                "      note: reclaimable; Lemonade installs into the active ROCm install's folder, so this copy is only used while no ROCm install is active. Nothing removes it automatically: delete its runtime, downloads and extract folders to free the space"
            );
        } else if usage.status == EngineInstallStatus::Unused {
            let _ = writeln!(
                output,
                "      note: reused if this ROCm install becomes the active one; not marked reclaimable"
            );
        }
        if let Some(note) = usage.record_note.as_deref() {
            let _ = writeln!(output, "      note: {note}; not marked reclaimable");
        }
        if let Some(note) = usage.runtime_note.as_deref() {
            let _ = writeln!(output, "      note: {note}");
        }
    }

    let _ = writeln!(output);
    let _ = writeln!(output, "ROCm CLI folders:");
    for usage in &report.rocm_cli {
        let _ = writeln!(
            output,
            "  - {}: {} ({})",
            usage.label,
            usage.size_text(),
            usage.path.display()
        );
        if let Some(note) = usage.note.as_deref() {
            let _ = writeln!(output, "      note: {note}");
        }
    }

    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "Shared with other tools (never removed by ROCm CLI):"
    );
    for usage in &report.shared_with_other_tools {
        let _ = writeln!(
            output,
            "  - {}: {} ({})",
            usage.label,
            usage.size_text(),
            usage.path.display()
        );
        if let Some(note) = usage.note.as_deref() {
            let _ = writeln!(output, "      note: {note}");
        }
    }

    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "To free space: rocm storage remove-old-installs --dry-run"
    );
    output
}

impl JsonOrText for StorageReport {
    fn render_text(&self) -> String {
        render_report(self)
    }
}

// ---------------------------------------------------------------------------
// Prune plan
// ---------------------------------------------------------------------------

/// One install selected for removal, with the size the user gets back.
#[derive(Debug, Clone)]
pub(crate) struct PruneEntry {
    pub runtime_key: String,
    pub version: String,
    pub install_root: PathBuf,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PrunePlan {
    pub remove: Vec<PruneEntry>,
    pub skipped: Vec<String>,
}

pub(crate) fn build_prune_plan(
    paths: &AppPaths,
    config: &RocmCliConfig,
    keep: usize,
) -> Result<PrunePlan> {
    let manifests = therock::load_runtime_manifests(paths)?;
    let marker = read_active_runtime_marker(paths);
    let inputs = RetentionInputs::from_config(config, marker.as_ref());
    let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, keep);

    let mut plan = PrunePlan::default();
    for (runtime_key, reason) in held {
        plan.skipped
            .push(format!("{runtime_key}: {}", reason.describe()));
    }

    for runtime_key in removable {
        let Some(manifest) = manifests
            .iter()
            .find(|manifest| manifest.runtime_key == runtime_key)
        else {
            continue;
        };

        // Belt and braces on top of `should_remove_runtime_install_root`: prune
        // acts on a set the user never typed out, so a runtime whose folder sits
        // in a protected system location is refused outright.
        if let Some(why) = rocm_core::runtime_protected_location(&manifest.install_root) {
            plan.skipped.push(format!(
                "{runtime_key}: folder {} is {}, so it is left in place",
                manifest.install_root.display(),
                why.describe()
            ));
            continue;
        }

        // The runtime-folder rule for "may ROCm CLI delete this folder?".
        // It refuses read-only and imported records, requires a matching
        // in-tree manifest, and requires the folder to be established as
        // ROCm CLI's (`runtime_folder_is_established_ours`). A folder that is
        // a protected location as spelled took the skip above, so the `Err`
        // arm is the rest of what `should_remove_runtime_install_root`
        // refuses: a folder that resolves to a protected location or is not a
        // folder path, and a `.rocm-cli-runtime.json` that cannot be read or
        // parsed. Each also stops `runtimes uninstall`, so it is never
        // planned.
        match should_remove_runtime_install_root(paths, manifest) {
            Ok(decision) => {
                if let Some(reason) =
                    decision.prune_skip_reason(&runtime_key, &manifest.install_root)
                {
                    plan.skipped.push(reason);
                    continue;
                }
            }
            Err(error) => {
                plan.skipped.push(format!(
                    "{runtime_key}: cannot be removed safely ({error:#})"
                ));
                continue;
            }
        }

        plan.remove.push(PruneEntry {
            runtime_key: manifest.runtime_key.clone(),
            version: manifest.version.clone(),
            size_bytes: measure_path(&manifest.install_root).bytes,
            install_root: manifest.install_root.clone(),
        });
    }

    plan.skipped.sort();
    Ok(plan)
}

pub(crate) fn render_prune_plan(plan: &PrunePlan, keep: usize, dry_run: bool) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Old ROCm install review");
    let _ = writeln!(output);
    let _ = writeln!(
        output,
        "Keeping the {keep} most recent install(s) for each channel, format, GPU family, and \
         toolchain choice."
    );
    let _ = writeln!(output);
    if plan.remove.is_empty() {
        let _ = writeln!(output, "Nothing would be removed.");
    } else {
        let reclaimed: u64 = plan
            .remove
            .iter()
            .fold(0, |total, entry| total.saturating_add(entry.size_bytes));
        let _ = writeln!(
            output,
            "{} install(s) would be removed, freeing about {}:",
            plan.remove.len(),
            format_bytes(reclaimed)
        );
        for entry in &plan.remove {
            let _ = writeln!(
                output,
                "  - {} version={} {} ({})",
                entry.runtime_key,
                entry.version,
                format_bytes(entry.size_bytes),
                entry.install_root.display()
            );
        }
    }
    if !plan.skipped.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(output, "Left alone:");
        for skipped in &plan.skipped {
            let _ = writeln!(output, "  - {skipped}");
        }
    }
    if dry_run {
        let _ = writeln!(output);
        let _ = writeln!(
            output,
            "Nothing was changed. Re-run without --dry-run to remove."
        );
    }
    output
}

// ---------------------------------------------------------------------------
// Downloaded-archive plan
// ---------------------------------------------------------------------------

/// Collect the cached archives that can simply be downloaded again.
///
/// Reuses [`UninstallPlan`] so the review output and the removal loop stay the
/// same shape as `rocm uninstall`.
///
/// Both walk roots are checked with `symlink_metadata` before anything is
/// collected. Relocating the cache to a bigger disk with a symlink is a normal
/// thing for exactly the user running a disk-space command, and following the
/// link would collect real files outside the cache and delete them — with a
/// dry-run that shows them as ordinary cache paths, so nothing looks wrong.
/// Entries *below* the root were already handled correctly and still are.
pub(crate) fn build_downloads_plan(paths: &AppPaths) -> UninstallPlan {
    let mut plan = UninstallPlan::default();
    for (kind, dir) in [
        ("ROCm archive", download_cache_dir(paths)),
        ("helper tool archive", tool_download_cache_dir(paths)),
    ] {
        match std::fs::symlink_metadata(&dir) {
            Ok(metadata) if metadata.is_symlink() => {
                plan.skipped.push(format!(
                    "{} is a link to somewhere else, so its contents are left alone",
                    dir.display()
                ));
                continue;
            }
            Ok(_) => {}
            Err(_) => {
                plan.skipped
                    .push(format!("nothing downloaded in {}", dir.display()));
                continue;
            }
        }
        let mut found = false;
        let mut stack = vec![dir.clone()];
        while let Some(current) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else {
                plan.skipped
                    .push(format!("could not read {}", current.display()));
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let Ok(metadata) = entry.path().symlink_metadata() else {
                    plan.skipped
                        .push(format!("could not read {}", path.display()));
                    continue;
                };
                if metadata.is_dir() && !metadata.is_symlink() {
                    stack.push(path);
                } else {
                    found = true;
                    plan.actions.push(UninstallPlanEntry {
                        kind,
                        path,
                        planned: crate::uninstall_plan::PlannedAs::Unchecked,
                    });
                }
            }
        }
        if !found {
            plan.skipped
                .push(format!("nothing downloaded in {}", dir.display()));
        }
    }
    plan.actions
        .sort_by(|left, right| left.path.cmp(&right.path));
    plan.skipped.sort();
    plan
}

pub(crate) fn render_downloads_plan(plan: &UninstallPlan, dry_run: bool) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "Downloaded file review");
    let _ = writeln!(output);
    if plan.actions.is_empty() {
        let _ = writeln!(output, "Nothing would be removed.");
    } else {
        let total: u64 = plan.actions.iter().fold(0, |total, entry| {
            total.saturating_add(measure_path(&entry.path).bytes)
        });
        let _ = writeln!(
            output,
            "{} downloaded file(s) would be removed, freeing about {}:",
            plan.actions.len(),
            format_bytes(total)
        );
        for entry in &plan.actions {
            let _ = writeln!(output, "  - {}: {}", entry.kind, entry.path.display());
        }
        let _ = writeln!(output);
        let _ = writeln!(output, "ROCm CLI downloads these again when it needs them.");
    }
    if !plan.skipped.is_empty() {
        let _ = writeln!(output);
        let _ = writeln!(output, "Left alone:");
        for skipped in &plan.skipped {
            let _ = writeln!(output, "  - {skipped}");
        }
    }
    if dry_run {
        let _ = writeln!(output);
        let _ = writeln!(
            output,
            "Nothing was changed. Re-run without --dry-run to remove."
        );
    }
    output
}

// ---------------------------------------------------------------------------
// Command entry point
// ---------------------------------------------------------------------------

/// Confirmation gate shared by both mutating verbs. Outside a terminal there is
/// nobody to answer the prompt, so `--yes` is required (same rule as
/// `rocm uninstall`).
fn approved(action: &str, yes: bool) -> Result<bool> {
    if require_yes_or_interactive(yes, action)? {
        return Ok(true);
    }
    confirm_uninstall()
}

pub(crate) fn storage(command: Option<StorageCommand>) -> Result<()> {
    let paths = AppPaths::discover()?;
    // Deliberately not `unwrap_or_default()`. `load` already returns the
    // default for an absent file; an *unparseable* file returns an error, and
    // defaulting it away would silently drop the active, previous and default
    // runtime — every force-keep at once — on the one command here that
    // deletes. Failing loudly is the only safe reading of a corrupt config.
    let mut config = RocmCliConfig::load(&paths)?;

    match command.unwrap_or(StorageCommand::Report { json: false }) {
        StorageCommand::Report { json } => {
            let report = build_report(&paths, &config)?;
            print_json_or_text(json, &report)?;
        }
        StorageCommand::RemoveOldInstalls { keep, dry_run, yes } => {
            let plan = build_prune_plan(&paths, &config, keep)?;
            print!("{}", render_prune_plan(&plan, keep, dry_run));
            if plan.remove.is_empty() || dry_run {
                return Ok(());
            }
            if !approved("removing old ROCm installs", yes)? {
                println!("nothing was removed");
                return Ok(());
            }
            for entry in &plan.remove {
                // The plan was built before the confirmation prompt blocked on
                // stdin, so a runtime could have been activated in another
                // terminal meanwhile. Re-check the holds against config as it
                // is now, immediately before deleting. (The ownership guard is
                // already re-checked inside `uninstall_runtime`.)
                let manifests = therock::load_runtime_manifests(&paths)?;
                let marker = read_active_runtime_marker(&paths);
                let inputs = RetentionInputs::from_config(&config, marker.as_ref());
                let default_key = resolved_default_runtime_key(&manifests, &inputs);
                if let Some(manifest) = manifests
                    .iter()
                    .find(|manifest| manifest.runtime_key == entry.runtime_key)
                    && let Some(reason) =
                        unconditional_hold(manifest, &inputs, default_key.as_deref())
                {
                    println!("left {} alone: {}", entry.runtime_key, reason.describe());
                    continue;
                }

                // Per-key delegation keeps config/marker cleanup in one place.
                // It rests on `select_runtime_manifest` resolving a key back to
                // the very manifest the policy decided about — keys that differ
                // only in letter case are distinct installs here, so a lookup
                // that folded them together would delete a different runtime
                // than the one the user just confirmed.
                let result =
                    crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, &entry.runtime_key)
                        .with_context(|| format!("failed to remove {}", entry.runtime_key))?;
                // `uninstall_runtime` re-evaluates ownership itself. A folder
                // that is no longer established as ROCm CLI's makes it refuse
                // (the `?` above stops the prune there, leaving that runtime
                // registered); a local manifest that no longer matches makes it
                // decline to delete the folder while still clearing the
                // registry entry. Reporting the space as reclaimed then would
                // be a lie the user cannot check: the tree stays, and with its
                // registry record gone it is invisible to `rocm storage report`
                // and un-prunable. Report what actually happened, as
                // `rocm runtimes uninstall` already does.
                if let Some(path) = result.removed_install_root.as_ref() {
                    println!(
                        "removed {} ({}) from {}",
                        result.runtime_key,
                        format_bytes(entry.size_bytes),
                        path.display()
                    );
                    if let Some(line) =
                        crate::runtimes_cmd::lemonade_record_report_line(&result.lemonade_record)
                    {
                        println!("  lemonade: {line}");
                    }
                } else {
                    println!(
                        "removed the registry entry for {}, but left its folder {} in place",
                        result.runtime_key,
                        entry.install_root.display()
                    );
                    println!(
                        "  nothing was freed; remove that folder by hand if you want the space"
                    );
                }
                crate::record_cli_audit_event(
                    &paths,
                    "runtime",
                    "storage_remove_old_installs",
                    "info",
                    format!(
                        "removed runtime_key={} runtime_id={} folder_removed={}",
                        result.runtime_key,
                        result.runtime_id,
                        result.removed_install_root.is_some()
                    ),
                    None,
                );
            }
            println!("old ROCm installs removed");
        }
        StorageCommand::RemoveDownloads { dry_run, yes } => {
            let plan = build_downloads_plan(&paths);
            print!("{}", render_downloads_plan(&plan, dry_run));
            if plan.actions.is_empty() || dry_run {
                return Ok(());
            }
            if !approved("removing downloaded files", yes)? {
                println!("nothing was removed");
                return Ok(());
            }
            for entry in &plan.actions {
                remove_path(&entry.path)
                    .with_context(|| format!("failed to remove {}", entry.path.display()))?;
            }
            println!("{} downloaded file(s) removed", plan.actions.len());
            crate::record_cli_audit_event(
                &paths,
                "runtime",
                "storage_remove_downloads",
                "info",
                format!("removed {} downloaded file(s)", plan.actions.len()),
                None,
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "storage_properties.rs"]
mod properties;

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::interactive_terminal;

    fn manifest(
        runtime_key: &str,
        family: &str,
        version: &str,
        installed_at_unix_ms: u128,
    ) -> therock::InstalledRuntimeManifest {
        therock::InstalledRuntimeManifest {
            runtime_key: runtime_key.to_owned(),
            runtime_id: format!("therock-release:{family}"),
            channel: "release".to_owned(),
            format: "wheel".to_owned(),
            family: family.to_owned(),
            family_source: "test".to_owned(),
            version: version.to_owned(),
            install_root: PathBuf::from("rocm-storage-test").join(runtime_key),
            selected_artifact_url: "https://example.invalid/therock".to_owned(),
            source_layout_generation: None,
            index_url: None,
            tarball_file_name: None,
            python_launcher: None,
            python_executable: None,
            pip_cache_dir: None,
            rocm_sdk: None,
            sdk_torch: None,
            wheel_composition: None,
            read_only: false,
            imported_from: None,
            devel: true,
            installed_at_unix_ms,
        }
    }

    /// The same manifest with the compiler toolchain left out, recorded the way
    /// a real `rocm install sdk` (no `--devel`) records it: the answer lives in
    /// the specs `uv` was handed, and `includes_devel` reads it back out of
    /// them. Writing the `devel` field alone would test a fallback rather than
    /// the path every wheel install actually takes.
    fn runtime_only(
        mut record: therock::InstalledRuntimeManifest,
        device_target: &str,
    ) -> therock::InstalledRuntimeManifest {
        record.devel = false;
        record.wheel_composition = Some(therock::WheelRuntimeComposition {
            source_layout_generation: "canonical".to_owned(),
            package_specs: vec![format!(
                "rocm[libraries,device-{device_target}]=={}",
                record.version
            )],
            rocm_sdk_target: Some(device_target.to_owned()),
        });
        record
    }

    fn test_paths(name: &str) -> (PathBuf, AppPaths) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join(".rocm-work")
            .join("tests")
            .join("storage")
            .join(format!(
                "rocm-cli-storage-test-{name}-{}",
                crate::test_support::unique_suffix()
            ));
        let _ = std::fs::remove_dir_all(&root);
        (
            root.clone(),
            AppPaths {
                config_dir: root.join("config"),
                data_dir: root.join("data"),
                cache_dir: root.join("cache"),
            },
        )
    }

    #[test]
    fn test_paths_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| test_paths("same-label").0);
    }

    /// Write a manifest pair (registry + in-tree copy) plus a payload file, so
    /// the runtime looks exactly like one ROCm CLI installed itself.
    fn install_fixture(
        paths: &AppPaths,
        mut record: therock::InstalledRuntimeManifest,
        payload_bytes: usize,
    ) -> Result<therock::InstalledRuntimeManifest> {
        let install_root = paths
            .data_dir
            .join("runtimes")
            .join("wheel")
            .join(&record.runtime_key);
        record.install_root = install_root.clone();
        std::fs::create_dir_all(install_root.join("lib"))?;
        std::fs::write(
            install_root.join("lib").join("payload.bin"),
            vec![0_u8; payload_bytes],
        )?;
        let registry_dir = paths.data_dir.join("runtimes").join("registry");
        std::fs::create_dir_all(&registry_dir)?;
        let encoded = serde_json::to_vec_pretty(&record)?;
        std::fs::write(
            registry_dir.join(format!("{}.json", record.runtime_key)),
            &encoded,
        )?;
        std::fs::write(install_root.join(".rocm-cli-runtime.json"), &encoded)?;
        Ok(record)
    }

    #[test]
    fn keeps_the_most_recent_installs_per_family_and_removes_the_rest() {
        let manifests = vec![
            manifest("release-wheel-gfx110x-1", "gfx110X-all", "7.10.0", 10),
            manifest("release-wheel-gfx110x-2", "gfx110X-all", "7.11.0", 20),
            manifest("release-wheel-gfx110x-3", "gfx110X-all", "7.12.0", 30),
            // A second GPU family keeps its own N rather than competing with
            // the first: a multi-GPU machine needs one install per family.
            manifest("release-wheel-gfx120x-1", "gfx120X-all", "7.12.0", 5),
        ];

        let (removable, held) =
            select_runtimes_to_remove(&manifests, &RetentionInputs::default(), DEFAULT_KEEP);

        assert_eq!(removable, vec!["release-wheel-gfx110x-1".to_owned()]);
        let kept: Vec<&str> = held.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(
            kept,
            vec![
                "release-wheel-gfx110x-2",
                "release-wheel-gfx110x-3",
                "release-wheel-gfx120x-1",
            ]
        );
        assert!(
            held.iter()
                .all(|(_, reason)| *reason == HoldReason::WithinKeepLimit)
        );
    }

    /// A toolchain install and a runtime-only install of the same channel,
    /// format and family are two separate runtimes, because `wheel_runtime_key`
    /// hashes the requested specs. If they shared a retention bucket, prune
    /// would rank them by recency alone and delete the multi-gigabyte toolchain
    /// the user explicitly asked for — silently, since the failure only shows
    /// up much later as a missing compiler. Only a *non-active* devel runtime
    /// is exposed (the active and default ones are held unconditionally), which
    /// is exactly the case nothing else protects.
    #[test]
    fn a_runtime_only_install_never_evicts_the_toolchain_install_it_sits_beside() {
        let manifests = vec![
            manifest("release-wheel-gfx120x-devel-1", "gfx120X-all", "7.13.0", 10),
            manifest("release-wheel-gfx120x-devel-2", "gfx120X-all", "7.14.0", 20),
            runtime_only(
                manifest("release-wheel-gfx120x-only-1", "gfx120X-all", "7.13.0", 30),
                "gfx1201",
            ),
            runtime_only(
                manifest("release-wheel-gfx120x-only-2", "gfx120X-all", "7.14.0", 40),
                "gfx1201",
            ),
        ];

        // `keep = 1` so each bucket has something to give up: the axis must
        // separate the two toolchain choices without also making `--keep` inert
        // inside either of them.
        let (removable, held) =
            select_runtimes_to_remove(&manifests, &RetentionInputs::default(), 1);

        assert_eq!(
            removable,
            vec![
                "release-wheel-gfx120x-devel-1".to_owned(),
                "release-wheel-gfx120x-only-1".to_owned(),
            ],
            "prune must drop the older install of each toolchain choice, not the \
             older toolchain choice"
        );
        let kept: Vec<&str> = held.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(
            kept,
            vec![
                "release-wheel-gfx120x-devel-2",
                "release-wheel-gfx120x-only-2",
            ],
            "the newest install of each toolchain choice must survive"
        );
    }

    #[test]
    fn never_selects_the_active_previous_default_or_marked_install() {
        let manifests = vec![
            manifest("active", "gfx110X-all", "7.10.0", 1),
            manifest("previous", "gfx110X-all", "7.10.0", 2),
            manifest("marked", "gfx110X-all", "7.10.0", 3),
            manifest("by-default-id", "gfx120X-all", "7.10.0", 4),
            manifest("plain-old", "gfx110X-all", "7.10.0", 5),
            manifest("plain-new", "gfx110X-all", "7.11.0", 6),
        ];
        let inputs = RetentionInputs {
            // Deliberately a different case: keys compare case-insensitively
            // everywhere else in the runtime code.
            active_runtime_key: Some("ACTIVE".to_owned()),
            previous_runtime_key: Some("previous".to_owned()),
            default_runtime_id: Some("therock-release:gfx120X-all".to_owned()),
            marker_runtime_keys: vec!["marked".to_owned()],
        };

        // keep = 0 so nothing survives on recency alone; only hard holds do.
        let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, 0);

        assert_eq!(
            removable,
            vec!["plain-new".to_owned(), "plain-old".to_owned()]
        );
        let reason = |key: &str| {
            held.iter()
                .find(|(held_key, _)| held_key == key)
                .map(|(_, reason)| reason.clone())
        };
        assert_eq!(reason("active"), Some(HoldReason::Active));
        assert_eq!(reason("previous"), Some(HoldReason::Previous));
        assert_eq!(reason("by-default-id"), Some(HoldReason::Default));
        assert_eq!(reason("marked"), Some(HoldReason::Marker));
    }

    /// Regression test for the state every real machine is actually in.
    ///
    /// `runtime_id` is `therock-<channel>:<family>` with no version in it, and
    /// `activate_runtime` sets `default_runtime_id` on every install and every
    /// update — so a machine that has accumulated installs has one id shared by
    /// the whole family. Holding every id match held all of them, which made
    /// `--keep` (including `--keep 0`) do nothing at all. The earlier suite
    /// missed this because its `default_runtime_id` named a *different* family
    /// from the manifests under test, so the Default hold never fired.
    #[test]
    fn keep_still_applies_when_the_default_id_covers_a_whole_family() {
        // Six accumulated installs of one family, as `rocm update --apply`
        // leaves them.
        let manifests = vec![
            manifest("release-wheel-gfx110x-7-10-0", "gfx110X-all", "7.10.0", 10),
            manifest("release-wheel-gfx110x-7-11-0", "gfx110X-all", "7.11.0", 20),
            manifest("release-wheel-gfx110x-7-12-0", "gfx110X-all", "7.12.0", 30),
            manifest("release-wheel-gfx110x-7-13-0", "gfx110X-all", "7.13.0", 40),
            manifest("release-wheel-gfx110x-7-14-0", "gfx110X-all", "7.14.0", 50),
            manifest("release-wheel-gfx110x-7-15-0", "gfx110X-all", "7.15.0", 60),
        ];
        // Written exactly as `activate_runtime` writes it: the active key and
        // the default id both point into the same family.
        let inputs = RetentionInputs {
            active_runtime_key: Some("release-wheel-gfx110x-7-15-0".to_owned()),
            previous_runtime_key: Some("release-wheel-gfx110x-7-14-0".to_owned()),
            default_runtime_id: Some("therock-release:gfx110X-all".to_owned()),
            marker_runtime_keys: Vec::new(),
        };

        // The default id matches all four, so it identifies none of them and
        // must not hold anything; Active and Previous still hold the two the
        // user actually depends on.
        assert_eq!(resolved_default_runtime_key(&manifests, &inputs), None);

        let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, DEFAULT_KEEP);
        assert_eq!(
            removable,
            vec![
                "release-wheel-gfx110x-7-10-0".to_owned(),
                "release-wheel-gfx110x-7-11-0".to_owned(),
            ]
        );
        let reason = |key: &str| {
            held.iter()
                .find(|(held_key, _)| held_key == key)
                .map(|(_, reason)| reason.clone())
        };
        assert_eq!(
            reason("release-wheel-gfx110x-7-15-0"),
            Some(HoldReason::Active)
        );
        assert_eq!(
            reason("release-wheel-gfx110x-7-14-0"),
            Some(HoldReason::Previous)
        );
        assert!(
            held.iter()
                .all(|(_, reason)| *reason != HoldReason::Default),
            "an ambiguous default must not hold anything: {held:?}"
        );

        // `--keep 0` must now be a real button rather than a no-op, while the
        // in-use and rollback installs stay held regardless.
        let (removable, _) = select_runtimes_to_remove(&manifests, &inputs, 0);
        assert_eq!(
            removable,
            vec![
                "release-wheel-gfx110x-7-10-0".to_owned(),
                "release-wheel-gfx110x-7-11-0".to_owned(),
                "release-wheel-gfx110x-7-12-0".to_owned(),
                "release-wheel-gfx110x-7-13-0".to_owned(),
            ]
        );
    }

    /// The other half of the same rule: when the default id names exactly one
    /// install it is a real, specific reference and still holds it.
    #[test]
    fn an_unambiguous_default_still_holds_its_install() {
        let manifests = vec![
            manifest("only-gfx120x", "gfx120X-all", "7.12.0", 10),
            manifest("other-family", "gfx110X-all", "7.12.0", 20),
        ];
        let inputs = RetentionInputs {
            default_runtime_id: Some("therock-release:gfx120X-all".to_owned()),
            ..RetentionInputs::default()
        };

        assert_eq!(
            resolved_default_runtime_key(&manifests, &inputs).as_deref(),
            Some("only-gfx120x")
        );
        let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, 0);
        assert_eq!(removable, vec!["other-family".to_owned()]);
        assert_eq!(
            held.iter()
                .find(|(key, _)| key == "only-gfx120x")
                .map(|(_, reason)| reason.clone()),
            Some(HoldReason::Default)
        );
    }

    /// Every force-keep compares case-insensitively, not just the active one.
    /// Replacing any of these `eq_ignore_ascii_case` calls with `==` must fail
    /// a test.
    #[test]
    fn all_force_keeps_compare_case_insensitively() {
        let manifests = vec![
            manifest("active", "gfx110X-all", "7.10.0", 1),
            manifest("previous", "gfx110X-all", "7.10.0", 2),
            manifest("marked", "gfx110X-all", "7.10.0", 3),
            manifest("by-default-id", "gfx120X-all", "7.10.0", 4),
        ];
        let inputs = RetentionInputs {
            active_runtime_key: Some("ACTIVE".to_owned()),
            previous_runtime_key: Some("PreVioUs".to_owned()),
            default_runtime_id: Some("THEROCK-RELEASE:GFX120X-ALL".to_owned()),
            marker_runtime_keys: vec!["MARKED".to_owned()],
        };

        let (removable, held) = select_runtimes_to_remove(&manifests, &inputs, 0);

        assert!(
            removable.is_empty(),
            "case differences must not defeat a force-keep: {removable:?}"
        );
        let reason = |key: &str| {
            held.iter()
                .find(|(held_key, _)| held_key == key)
                .map(|(_, reason)| reason.clone())
        };
        assert_eq!(reason("active"), Some(HoldReason::Active));
        assert_eq!(reason("previous"), Some(HoldReason::Previous));
        assert_eq!(reason("by-default-id"), Some(HoldReason::Default));
        assert_eq!(reason("marked"), Some(HoldReason::Marker));
    }

    #[test]
    fn never_selects_adopted_imported_or_read_only_installs() {
        let mut adopted = manifest("adopted", "gfx110X-all", "7.10.0", 1);
        adopted.read_only = true;
        let mut imported = manifest("imported", "gfx110X-all", "7.10.0", 2);
        imported.imported_from = Some(PathBuf::from("elsewhere/manifest.json"));
        let manifests = vec![adopted, imported];

        let (removable, held) =
            select_runtimes_to_remove(&manifests, &RetentionInputs::default(), 0);

        assert!(removable.is_empty());
        assert!(
            held.iter()
                .all(|(_, reason)| *reason == HoldReason::NotOwned)
        );
    }

    /// A registry entry whose folder sits in a protected location is left in
    /// place by prune, and the line says which folder and why.
    #[test]
    fn prune_plan_leaves_a_protected_install_folder_and_says_why() -> Result<()> {
        let (root, paths) = test_paths("prune-protected");
        let mut old = install_fixture(&paths, manifest("old", "gfx110X-all", "7.10.0", 10), 64)?;
        install_fixture(&paths, manifest("newer", "gfx110X-all", "7.11.0", 20), 64)?;
        // In the host's own spelling: the registry entry is read back
        // normalized, and the line prints it that way.
        let protected = if cfg!(windows) {
            PathBuf::from(r"C:\Windows\rocm-cli-prune-test")
        } else {
            PathBuf::from("/etc/rocm-cli-prune-test")
        };
        old.install_root = protected.clone();
        std::fs::write(
            paths
                .data_dir
                .join("runtimes")
                .join("registry")
                .join("old.json"),
            serde_json::to_vec_pretty(&old)?,
        )?;

        let plan = build_prune_plan(&paths, &RocmCliConfig::default(), 1)?;
        let _ = std::fs::remove_dir_all(root);

        // "Left in place" is held by the plan: prune removes exactly
        // `plan.remove`, which `prune_removes_the_install_it_named_and_not_a_case_twin_of_it`
        // shows on disk. A protected system folder cannot be staged in a
        // sandbox, so this pins the plan and the line together.
        assert!(plan.remove.is_empty(), "{:?}", plan.remove);
        let expected = format!(
            "old: folder {} is a protected system location, so it is left in place",
            protected.display()
        );
        assert!(
            plan.skipped.contains(&expected),
            "expected `{expected}` in {:?}",
            plan.skipped
        );
        Ok(())
    }

    #[test]
    fn prune_plan_skips_installs_without_a_matching_in_tree_manifest() -> Result<()> {
        let (root, paths) = test_paths("prune-plan");
        install_fixture(&paths, manifest("old", "gfx110X-all", "7.10.0", 10), 2048)?;
        install_fixture(&paths, manifest("newer", "gfx110X-all", "7.11.0", 20), 1024)?;
        // Strip the in-tree copy from a third install: ROCm CLI can no longer
        // prove it owns that folder, so removal must be refused.
        let unowned = install_fixture(&paths, manifest("unowned", "gfx110X-all", "7.9.0", 5), 512)?;
        std::fs::remove_file(unowned.install_root.join(".rocm-cli-runtime.json"))?;

        let plan = build_prune_plan(&paths, &RocmCliConfig::default(), 1)?;

        let removed: Vec<&str> = plan
            .remove
            .iter()
            .map(|entry| entry.runtime_key.as_str())
            .collect();
        assert_eq!(removed, vec!["old"]);
        assert!(plan.remove[0].size_bytes >= 2048);
        assert!(
            plan.skipped.iter().any(|line| line
                .starts_with("unowned: local runtime manifest did not match the registry")),
            "unowned install must be reported as left alone: {:?}",
            plan.skipped
        );
        assert!(
            plan.skipped.iter().any(|line| line.starts_with("newer:")),
            "kept install must be reported: {:?}",
            plan.skipped
        );

        let rendered = render_prune_plan(&plan, 1, true);
        assert!(rendered.contains("1 install(s) would be removed"));
        assert!(rendered.contains("Left alone:"));
        assert!(rendered.contains("Nothing was changed."));

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// An install whose folder is outside ROCm CLI's runtimes folder and holds
    /// no `.rocm-cli-root` file is not established as ROCm CLI's, even with a
    /// matching in-tree manifest: prune skips it with a line saying so and how
    /// to have it removed, applying the plan leaves its folder and its registry
    /// entry while removing a managed sibling, and once the named marker exists
    /// the next plan selects it — so the advice in the line is true.
    #[test]
    fn build_prune_plan_skips_an_unestablished_install_until_it_is_marked() -> Result<()> {
        let (root, paths) = test_paths("prune-unestablished");
        let mut elsewhere = install_fixture(
            &paths,
            manifest("elsewhere", "gfx110X-all", "7.9.0", 5),
            512,
        )?;
        let managed =
            install_fixture(&paths, manifest("managed", "gfx110X-all", "7.10.0", 10), 64)?;
        install_fixture(&paths, manifest("newer", "gfx110X-all", "7.11.0", 20), 64)?;
        let outside = root.join("user-chosen-prefix");
        std::fs::create_dir_all(&root)?;
        std::fs::rename(&elsewhere.install_root, &outside)?;
        elsewhere.install_root = outside.clone();
        let encoded = serde_json::to_vec_pretty(&elsewhere)?;
        let registry = paths
            .data_dir
            .join("runtimes")
            .join("registry")
            .join("elsewhere.json");
        std::fs::write(&registry, &encoded)?;
        std::fs::write(outside.join(".rocm-cli-runtime.json"), &encoded)?;
        let mut config = RocmCliConfig::default();

        let plan = build_prune_plan(&paths, &config, 1)?;
        let planned: Vec<&str> = plan
            .remove
            .iter()
            .map(|entry| entry.runtime_key.as_str())
            .collect();
        for entry in &plan.remove {
            crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, &entry.runtime_key)?;
        }
        let outside_kept = outside.join("lib").join("payload.bin").is_file();
        let registry_kept = registry.is_file();
        let managed_gone = !managed.install_root.exists();
        let marker = outside.join(rocm_core::ROCM_CLI_ROOT_MARKER);
        std::fs::write(&marker, b"")?;
        let replanned = build_prune_plan(&paths, &config, 1)?;
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(planned, vec!["managed"]);
        let expected = format!(
            "elsewhere: uninstalling it is refused, so it stays registered and its folder {} is \
             left in place (ROCm CLI cannot confirm it created this folder: it removes only the \
             runtime folders it installs in its own data folder and folders holding a \
             .rocm-cli-root file); if ROCm CLI created that folder, create {} and re-run",
            outside.display(),
            marker.display()
        );
        assert!(
            plan.skipped.contains(&expected),
            "expected `{expected}` in {:?}",
            plan.skipped
        );
        assert!(
            outside_kept,
            "the unestablished install's folder was removed"
        );
        assert!(
            registry_kept,
            "prune de-registered an install it left alone"
        );
        assert!(managed_gone, "the managed sibling was not removed");
        let replanned: Vec<&str> = replanned
            .remove
            .iter()
            .map(|entry| entry.runtime_key.as_str())
            .collect();
        assert_eq!(
            replanned,
            vec!["elsewhere"],
            "creating the marker the line names must make the install removable"
        );
        Ok(())
    }

    #[test]
    fn report_lists_install_sizes_and_labels_shared_caches() -> Result<()> {
        let (root, paths) = test_paths("report");
        install_fixture(
            &paths,
            manifest("in-use", "gfx110X-all", "7.12.0", 20),
            4096,
        )?;
        let config = RocmCliConfig {
            active_runtime_key: Some("in-use".to_owned()),
            ..RocmCliConfig::default()
        };

        let report = build_report(&paths, &config)?;
        assert_eq!(report.runtimes.len(), 1);
        assert!(report.runtimes[0].active);
        assert_eq!(report.runtimes[0].hold_reason, Some(HoldReason::Active));
        assert!(report.runtimes_total_bytes >= 4096);

        let rendered = render_report(&report);
        assert!(rendered.contains("in-use version=7.12.0"));
        assert!(rendered.contains("status: in use"));
        assert!(rendered.contains("Shared with other tools (never removed by ROCm CLI):"));
        assert!(rendered.contains("downloaded models"));

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// The release-test layout (ROCMAI-825): Lemonade installed into the data
    /// folder, then a runtime activated and `rocm serve` installing a second full
    /// copy inside it, with the record now pointing at the second. Both trees
    /// must be listed with their sizes, and the data folder's flagged as unused.
    #[test]
    fn report_lists_both_lemonade_installs_and_flags_the_unused_one() -> Result<()> {
        let (root, paths) = test_paths("report-lemonade");
        let runtime = install_fixture(&paths, manifest("in-use", "gfx1151", "7.14.1", 20), 4096)?;
        let base = rocm_engine_lemonade::install_tree_root(&paths, None);
        let per_runtime = rocm_engine_lemonade::install_tree_root(
            &paths,
            Some(&runtime.install_root.join("engines")),
        );
        crate::test_support::plant_lemonade_tree(&base, 3000)?;
        crate::test_support::plant_lemonade_tree(&per_runtime, 5000)?;
        crate::test_support::record_lemonade_install(&paths, &per_runtime)?;
        // Record, logs and server state share the data folder's tree; they are
        // not part of the install and must not be counted as reclaimable.
        std::fs::create_dir_all(base.join("state"))?;
        std::fs::write(base.join("state").join("big.log"), vec![0_u8; 100_000])?;

        let report = build_report(&paths, &RocmCliConfig::default())?;

        assert_eq!(report.engines.len(), 2, "{:?}", report.engines);
        let base_row = &report.engines[0];
        assert_eq!(base_row.path, base);
        assert_eq!(base_row.runtime_key, None);
        assert_eq!(base_row.status, EngineInstallStatus::Unused);
        assert!(base_row.size_bytes >= 3000 && base_row.size_bytes < 100_000);
        let runtime_row = &report.engines[1];
        assert_eq!(runtime_row.path, per_runtime);
        assert_eq!(runtime_row.runtime_key.as_deref(), Some("in-use"));
        assert_eq!(runtime_row.status, EngineInstallStatus::InUse);
        assert!(runtime_row.size_bytes >= 5000);

        let rendered = render_report(&report);
        assert!(
            rendered.contains("- lemonade (data folder): "),
            "{rendered}"
        );
        assert!(
            rendered.contains("status: not used right now; Lemonade runs from another install"),
            "{rendered}"
        );
        assert!(
            rendered.contains(&format!(
                "- lemonade (inside ROCm install in-use): {} ({})",
                format_bytes(runtime_row.size_bytes),
                per_runtime.display()
            )),
            "{rendered}"
        );
        assert!(rendered.contains("note: reclaimable"), "{rendered}");
        assert!(base_row.reclaimable && !runtime_row.reclaimable);
        assert!(
            rendered
                .contains("also counted in that ROCm install's size above, and removed with it"),
            "a runtime ROCm CLI owns is deleted with its copy:\n{rendered}"
        );

        // With no record at all, nothing is called unused: the next install may
        // well reuse a current tree.
        std::fs::remove_file(paths.engine_manifests_dir("lemonade").join("runtime.json"))?;
        let report = build_report(&paths, &RocmCliConfig::default())?;
        assert!(
            report
                .engines
                .iter()
                .all(|row| row.status == EngineInstallStatus::NotRecorded)
        );
        assert!(!render_report(&report).contains("note: reclaimable"));

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Two registered runtimes that each hold a Lemonade copy, with the record
    /// pointing at one. The other copy is unused right now but is reused as soon
    /// as its runtime becomes active, so it must not be offered for deletion:
    /// following that advice would force a ~25 GiB reinstall. Only the data
    /// folder's copy, which no runtime owns, is reclaimable.
    #[test]
    fn a_copy_inside_another_registered_runtime_is_not_offered_for_deletion() -> Result<()> {
        let (root, paths) = test_paths("report-lemonade-two-runtimes");
        let active = install_fixture(&paths, manifest("active", "gfx1151", "7.14.1", 20), 4096)?;
        let idle = install_fixture(&paths, manifest("idle", "gfx1151", "7.13.0", 10), 4096)?;
        let base = rocm_engine_lemonade::install_tree_root(&paths, None);
        let tree_of = |runtime: &therock::InstalledRuntimeManifest| {
            rocm_engine_lemonade::install_tree_root(
                &paths,
                Some(&runtime.install_root.join("engines")),
            )
        };
        crate::test_support::plant_lemonade_tree(&base, 3000)?;
        crate::test_support::plant_lemonade_tree(&tree_of(&active), 5000)?;
        crate::test_support::plant_lemonade_tree(&tree_of(&idle), 6000)?;
        crate::test_support::record_lemonade_install(&paths, &tree_of(&active))?;

        let report = build_report(&paths, &RocmCliConfig::default())?;

        let row = |runtime_key: Option<&str>| {
            report
                .engines
                .iter()
                .find(|row| row.runtime_key.as_deref() == runtime_key)
                .expect("the copy is listed")
        };
        assert_eq!(row(Some("active")).status, EngineInstallStatus::InUse);
        assert_eq!(row(Some("idle")).status, EngineInstallStatus::Unused);
        assert!(
            !row(Some("idle")).reclaimable,
            "reused when `idle` is activated"
        );
        assert!(
            row(None).reclaimable,
            "no runtime owns the data folder's copy"
        );
        let rendered = render_report(&report);
        assert_eq!(
            rendered.matches("note: reclaimable").count(),
            1,
            "only the data folder's copy is offered:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "note: reused if this ROCm install becomes the active one; not marked reclaimable"
            ),
            "{rendered}"
        );
        // Reporting only: every copy is still on disk.
        assert!(tree_of(&idle).join("runtime").exists() && base.join("runtime").exists());

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// A record that names a runtime folder holding no install (a runtime
    /// uninstalled by a build that left the record behind) means nothing is in
    /// use. The surviving data-folder copy is then the only one a later serve can
    /// reuse, so the report must not call it unused or reclaimable: following that
    /// advice would force a reinstall of roughly 25 GiB.
    #[test]
    fn a_record_naming_a_folder_with_no_install_does_not_make_the_survivor_reclaimable()
    -> Result<()> {
        let (root, paths) = test_paths("report-lemonade-dangling");
        let base = rocm_engine_lemonade::install_tree_root(&paths, None);
        crate::test_support::plant_lemonade_tree(&base, 3000)?;
        let gone = paths
            .data_dir
            .join("runtimes")
            .join("wheel")
            .join("removed");
        crate::test_support::record_lemonade_install(
            &paths,
            &gone.join("engines").join("lemonade"),
        )?;

        let report = build_report(&paths, &RocmCliConfig::default())?;

        assert_eq!(report.engines.len(), 1, "{:?}", report.engines);
        let row = &report.engines[0];
        assert_eq!(row.status, EngineInstallStatus::RecordWithoutInstall);
        let rendered = render_report(&report);
        assert!(!rendered.contains("note: reclaimable"), "{rendered}");
        assert!(!rendered.contains("status: not used"), "{rendered}");
        assert!(
            rendered.contains("install record names a folder with no install"),
            "{rendered}"
        );
        assert!(
            rendered.contains("holds no install, so no copy is in use; not marked reclaimable")
        );

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// An unparseable record says nothing about which copy works, so it is not
    /// "no record" and no copy is called unused.
    #[test]
    fn an_unreadable_record_leaves_every_copy_unmarked() -> Result<()> {
        let (root, paths) = test_paths("report-lemonade-unreadable");
        let base = rocm_engine_lemonade::install_tree_root(&paths, None);
        crate::test_support::plant_lemonade_tree(&base, 3000)?;
        let record = paths.engine_manifests_dir("lemonade").join("runtime.json");
        std::fs::create_dir_all(record.parent().expect("record has a parent"))?;
        std::fs::write(&record, b"{ not json")?;

        let report = build_report(&paths, &RocmCliConfig::default())?;

        assert_eq!(
            report.engines[0].status,
            EngineInstallStatus::RecordUnreadable
        );
        let rendered = render_report(&report);
        assert!(!rendered.contains("note: reclaimable"), "{rendered}");
        assert!(rendered.contains("could not be read"), "{rendered}");
        assert!(
            !rendered.contains("not recorded as installed"),
            "{rendered}"
        );

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// The status rule on its own, over every record state and tree position.
    #[test]
    fn engine_install_status_follows_the_record() {
        use rocm_engine_lemonade::InstallRecord;
        let tree = PathBuf::from("data").join("engines").join("lemonade");
        let inside = InstallRecord::Recorded {
            runtime_dir: tree.join("runtime"),
            holds_install: true,
        };
        let elsewhere = InstallRecord::Recorded {
            runtime_dir: PathBuf::from("elsewhere").join("runtime"),
            holds_install: true,
        };
        let empty = InstallRecord::Recorded {
            runtime_dir: PathBuf::from("elsewhere").join("runtime"),
            holds_install: false,
        };
        assert_eq!(
            classify_engine_install(&inside, &tree),
            EngineInstallStatus::InUse
        );
        assert_eq!(
            classify_engine_install(&elsewhere, &tree),
            EngineInstallStatus::Unused
        );
        assert_eq!(
            classify_engine_install(&empty, &tree),
            EngineInstallStatus::RecordWithoutInstall
        );
        // A record at this tree whose server binary is gone is not "in use".
        let hollow = InstallRecord::Recorded {
            runtime_dir: tree.join("runtime"),
            holds_install: false,
        };
        assert_eq!(
            classify_engine_install(&hollow, &tree),
            EngineInstallStatus::RecordWithoutInstall
        );
        assert_eq!(
            classify_engine_install(&InstallRecord::Unreadable("x".to_owned()), &tree),
            EngineInstallStatus::RecordUnreadable
        );
        assert_eq!(
            classify_engine_install(&InstallRecord::NotRecorded, &tree),
            EngineInstallStatus::NotRecorded
        );
    }

    /// Uninstalling an external or imported runtime only unregisters it, so its
    /// Lemonade copy stays. The row must not say it is "removed with" the
    /// runtime; the claim comes from the rule uninstall itself applies.
    #[test]
    fn a_read_only_runtimes_lemonade_copy_is_not_said_to_be_removed_with_it() -> Result<()> {
        let (root, paths) = test_paths("report-lemonade-read-only");
        let mut record = manifest("external", "gfx1151", "7.14.1", 20);
        record.read_only = true;
        let runtime = install_fixture(&paths, record, 4096)?;
        let tree = rocm_engine_lemonade::install_tree_root(
            &paths,
            Some(&runtime.install_root.join("engines")),
        );
        crate::test_support::plant_lemonade_tree(&tree, 5000)?;
        crate::test_support::record_lemonade_install(&paths, &tree)?;

        let report = build_report(&paths, &RocmCliConfig::default())?;

        let row = report
            .engines
            .iter()
            .find(|row| row.runtime_key.as_deref() == Some("external"))
            .expect("the runtime's copy is listed");
        assert!(!row.removed_with_runtime);
        let rendered = render_report(&report);
        assert!(!rendered.contains("and removed with it"), "{rendered}");
        assert!(
            rendered.contains("does not delete that install's folder (external or imported)"),
            "{rendered}"
        );
        // The claim matches what uninstall then does to that copy.
        let mut config = RocmCliConfig::default();
        crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, "external")?;
        assert!(tree.join("runtime").exists(), "uninstall deleted the copy");

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// The report's note under a runtime's Lemonade copy, for four decisions
    /// uninstall can take about the runtime's folder: removable (the managed
    /// layout), not shown to be ROCm CLI's (moved outside the data folder, no
    /// marker), a local manifest that does not match, and an unparseable one;
    /// the second and the last stop the uninstall. Each note is then checked against what
    /// `rocm runtimes uninstall` really does to that copy and to the registry
    /// entry. The external/imported case is
    /// `a_read_only_runtimes_lemonade_copy_is_not_said_to_be_removed_with_it`;
    /// a folder in a protected location, another way to stop the uninstall,
    /// gets the same note with its refusal as the reason and is not planted.
    #[test]
    fn the_lemonade_copy_note_says_what_uninstalling_its_runtime_does() -> Result<()> {
        let (root, paths) = test_paths("report-lemonade-each-decision");
        let removable =
            install_fixture(&paths, manifest("removable", "gfx1151", "7.14.1", 40), 64)?;
        let mut elsewhere =
            install_fixture(&paths, manifest("elsewhere", "gfx1151", "7.13.0", 30), 64)?;
        let mismatched =
            install_fixture(&paths, manifest("mismatched", "gfx1151", "7.12.0", 20), 64)?;
        let unreadable =
            install_fixture(&paths, manifest("unreadable", "gfx1151", "7.11.0", 10), 64)?;
        let outside = root.join("user-chosen-prefix");
        std::fs::rename(&elsewhere.install_root, &outside)?;
        elsewhere.install_root = outside.clone();
        let encoded = serde_json::to_vec_pretty(&elsewhere)?;
        std::fs::write(
            paths
                .data_dir
                .join("runtimes")
                .join("registry")
                .join("elsewhere.json"),
            &encoded,
        )?;
        std::fs::write(outside.join(".rocm-cli-runtime.json"), &encoded)?;
        let mut other = mismatched.clone();
        other.runtime_id = "therock-release:someone-else".to_owned();
        std::fs::write(
            mismatched.install_root.join(".rocm-cli-runtime.json"),
            serde_json::to_vec_pretty(&other)?,
        )?;
        std::fs::write(
            unreadable.install_root.join(".rocm-cli-runtime.json"),
            b"not json",
        )?;
        let tree = |install_root: &Path| {
            rocm_engine_lemonade::install_tree_root(&paths, Some(&install_root.join("engines")))
        };
        for install_root in [
            &removable.install_root,
            &outside,
            &mismatched.install_root,
            &unreadable.install_root,
        ] {
            crate::test_support::plant_lemonade_tree(&tree(install_root), 5000)?;
        }

        let report = build_report(&paths, &RocmCliConfig::default())?;
        let rendered = render_report(&report);
        let removed_with_runtime = |key: &str| {
            report
                .engines
                .iter()
                .find(|usage| usage.runtime_key.as_deref() == Some(key))
                .map(|usage| usage.removed_with_runtime)
        };
        let removed_with_runtime =
            ["removable", "elsewhere", "mismatched", "unreadable"].map(removed_with_runtime);
        let mut config = RocmCliConfig::default();
        let uninstalled: Vec<bool> = ["removable", "elsewhere", "mismatched", "unreadable"]
            .iter()
            .map(|key| crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, key).is_ok())
            .collect();
        let copy_kept = |install_root: &Path| tree(install_root).join("runtime").exists();
        let kept = [
            copy_kept(&removable.install_root),
            copy_kept(&outside),
            copy_kept(&mismatched.install_root),
            copy_kept(&unreadable.install_root),
        ];
        let still_registered = ["removable", "elsewhere", "mismatched", "unreadable"].map(|key| {
            paths
                .data_dir
                .join("runtimes")
                .join("registry")
                .join(format!("{key}.json"))
                .is_file()
        });
        let _ = std::fs::remove_dir_all(&root);

        let note_under = |install_root: &Path| {
            let heading = format!("({})", tree(install_root).display());
            let lines: Vec<&str> = rendered.lines().collect();
            let at = lines
                .iter()
                .position(|line| line.ends_with(&heading))
                .unwrap_or_else(|| panic!("no row for {heading}:\n{rendered}"));
            lines[at + 1..]
                .iter()
                .take_while(|line| line.starts_with("      "))
                .filter_map(|line| line.trim().strip_prefix("note: also counted"))
                .map(|note| format!("also counted{note}"))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            note_under(&removable.install_root),
            ["also counted in that ROCm install's size above, and removed with it"]
        );
        assert_eq!(
            note_under(&outside),
            [format!(
                "also counted in that ROCm install's size above; uninstalling that install is \
                 refused, so its folder, and this copy, stay (ROCm CLI cannot confirm it created \
                 this folder: it removes only the runtime folders it installs in its own data \
                 folder and folders holding a .rocm-cli-root file); if ROCm CLI created that \
                 folder, create {} first to have them removed with it",
                outside.join(rocm_core::ROCM_CLI_ROOT_MARKER).display()
            )]
        );
        assert_eq!(
            note_under(&mismatched.install_root),
            [
                "also counted in that ROCm install's size above; that install's local runtime \
              manifest does not match the registry, so uninstalling it leaves its folder, and \
              this copy, in place"
            ]
        );
        // The whole chain: the file it was reading, then serde's cause, whose
        // wording is not pinned.
        let refused_note = note_under(&unreadable.install_root);
        let refused_prefix = format!(
            "also counted in that ROCm install's size above; uninstalling it is refused before \
             anything is removed (failed to parse {}: ",
            unreadable
                .install_root
                .join(".rocm-cli-runtime.json")
                .display()
        );
        assert!(
            matches!(refused_note.as_slice(), [note] if note
                .strip_prefix(&refused_prefix)
                .and_then(|rest| rest.strip_suffix("), so this copy stays"))
                .is_some_and(|cause| !cause.trim().is_empty())),
            "expected `{refused_prefix}<cause>), so this copy stays`, got {refused_note:?}"
        );
        // `--json` carries the same decision: only the removable folder's copy
        // goes with its runtime.
        assert_eq!(
            removed_with_runtime,
            [Some(true), Some(false), Some(false), Some(false)]
        );
        assert!(!rendered.contains("external or imported"), "{rendered}");
        // What uninstall then does: removes the first copy, keeps the other
        // three, and refuses the unestablished and the unreadable ones
        // outright, leaving them registered.
        assert_eq!(uninstalled, [true, false, true, false]);
        assert_eq!(kept, [false, true, true, true]);
        assert_eq!(still_registered, [false, true, false, true]);
        Ok(())
    }

    /// An install whose own `.rocm-cli-runtime.json` cannot be parsed, which
    /// `rocm runtimes uninstall` refuses (`should_remove_runtime_install_root`'s
    /// `Err`), is not planned for removal by `remove-old-installs`: the plan
    /// lists it as unsafe with that refusal, cause included, as the reason.
    #[test]
    fn build_prune_plan_skips_an_install_whose_runtime_manifest_cannot_be_parsed() -> Result<()> {
        let (root, paths) = test_paths("prune-refused");
        let refused = install_fixture(&paths, manifest("refused", "gfx110X-all", "7.9.0", 5), 64)?;
        install_fixture(&paths, manifest("newer", "gfx110X-all", "7.11.0", 20), 64)?;
        let local_manifest = refused.install_root.join(".rocm-cli-runtime.json");
        std::fs::write(&local_manifest, b"not json")?;

        let plan = build_prune_plan(&paths, &RocmCliConfig::default(), 1);
        let _ = std::fs::remove_dir_all(&root);
        let plan = plan?;

        assert!(
            plan.remove
                .iter()
                .all(|entry| entry.runtime_key != "refused"),
            "an install uninstall refuses was planned for removal: {:?}",
            plan.remove
        );
        // The file it failed on, then serde's cause, whose wording is not pinned.
        let prefix = format!(
            "refused: cannot be removed safely (failed to parse {}: ",
            local_manifest.display()
        );
        assert!(
            plan.skipped.iter().any(|line| line
                .strip_prefix(&prefix)
                .and_then(|cause| cause.strip_suffix(')'))
                .is_some_and(|cause| !cause.trim().is_empty())),
            "expected `{prefix}<cause>)` in {:?}",
            plan.skipped
        );
        Ok(())
    }

    /// `rocm serve --managed` leaves one JSON record per launch, kept after the
    /// server exits, and no `rocm storage` command removes them. The report
    /// never named the folder, so a user asking what is on disk could not see
    /// it existed. `rocm services prune` is what reclaims the space, so the
    /// note has to name it - a row that only says how to *look* at a folder
    /// whose size is dominated by unrotated logs is informational, not
    /// actionable.
    #[test]
    fn report_lists_the_local_server_records_folder() -> Result<()> {
        let (root, paths) = test_paths("report-services");
        std::fs::create_dir_all(paths.services_dir())?;
        std::fs::write(paths.services_dir().join("svc.json"), b"{}")?;

        let rendered = render_report(&build_report(&paths, &RocmCliConfig::default())?);
        assert!(rendered.contains("local server records"), "{rendered}");
        assert!(
            rendered.contains(paths.services_dir().display().to_string().as_str()),
            "{rendered}"
        );
        assert!(
            rendered.contains("list them with `rocm services list --all`"),
            "{rendered}"
        );
        // The folder holds the engine's unrotated log as well as the record, and
        // `measure` sums the whole tree - so the note has to name the log, or it
        // contradicts the size printed next to it on a host that has served.
        assert!(
            rendered.contains("one record plus the engine log per local server launch"),
            "{rendered}"
        );
        // No `rocm storage` command removes this folder, so the row is a dead
        // end unless it names the command that does. Pinned separately from the
        // listing pointer above: the two answer different questions ("what is
        // in there" vs "how do I get the space back") and dropping either one
        // would still leave the other's assertion green.
        assert!(
            rendered.contains("reclaim the space with `rocm services prune`"),
            "{rendered}"
        );

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// `rocm storage report` prints through `print_json_or_text`, which writes
    /// `render_text()` verbatim for the text form and `Serialize` for `--json`.
    /// Pin both halves of the `JsonOrText` impl against the report they come
    /// from, so the text form cannot drift from `render_report` and the JSON
    /// form cannot lose a field. The text form is asserted to be the real
    /// report (it names the shared-folders section), not merely equal to
    /// itself. The call site (`StorageCommand::Report` handing `json` to
    /// `print_json_or_text`) writes to the process stdout, so its text form is
    /// pinned black-box by `server-records-01` and `uninstall-05` in
    /// `tests/e2e-cucumber/features/`; no scenario passes `--json`.
    #[test]
    fn json_or_text_impl_renders_the_report_and_serializes_it() -> Result<()> {
        let (root, paths) = test_paths("report-json-or-text");
        let report = build_report(&paths, &RocmCliConfig::default())?;

        let text = report.render_text();
        assert_eq!(text, render_report(&report));
        assert!(
            text.contains("Shared with other tools (never removed by ROCm CLI):"),
            "{text}"
        );

        let json = serde_json::to_value(&report)?;
        let object = json
            .as_object()
            .expect("the report serializes as an object");
        for key in [
            "runtimes",
            "runtimes_total_bytes",
            "rocm_cli",
            "shared_with_other_tools",
        ] {
            assert!(object.contains_key(key), "missing `{key}` in {json}");
        }

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Rendering notes in the `ROCm CLI folders` loop was needed for the row
    /// above, and it also made the two archive rows print the note they have
    /// always carried in the data and in `--json`. That is the most actionable
    /// line in the report - `rocm storage remove-downloads` acts on it - so pin
    /// it rather than leaving it as an unwitnessed side effect a refactor could
    /// drop again. Asserted against the row rather than anywhere in the output
    /// because the note is per-row and the two rows carry the *same* string:
    /// a `contains` check passes on either row alone, so dropping the note from
    /// `downloaded helper tools` would stay green. Anchoring also pins what the
    /// user reads - the `note: ` line directly under its own row - so a loop
    /// that emitted the notes detached from the rows they describe, or beside
    /// the wrong label, would be caught here instead of shipping.
    #[test]
    fn report_marks_the_re_downloadable_folders_as_safe_to_remove() -> Result<()> {
        let (root, paths) = test_paths("report-download-notes");
        let rendered = render_report(&build_report(&paths, &RocmCliConfig::default())?);

        for label in ["downloaded ROCm archives", "downloaded helper tools"] {
            let lines: Vec<&str> = rendered.lines().collect();
            let at = lines
                .iter()
                .position(|line| line.trim_start().starts_with(&format!("- {label}:")))
                .unwrap_or_else(|| panic!("no `{label}` row in:\n{rendered}"));
            assert_eq!(
                lines.get(at + 1).map(|line| line.trim()),
                Some("note: can be downloaded again; safe to remove"),
                "`{label}` must carry its note:\n{rendered}"
            );
        }

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn report_survives_a_missing_install_folder() -> Result<()> {
        let (root, paths) = test_paths("report-missing");
        let gone = install_fixture(&paths, manifest("gone", "gfx110X-all", "7.12.0", 20), 16)?;
        std::fs::remove_dir_all(&gone.install_root)?;

        let rendered = render_report(&build_report(&paths, &RocmCliConfig::default())?);
        assert!(rendered.contains("unknown size (folder missing or unreadable)"));

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    #[test]
    fn measuring_a_missing_path_reports_an_incomplete_zero() {
        let measurement = measure_path(Path::new("definitely-not-here-rocm-storage"));
        assert_eq!(
            measurement,
            Measurement {
                bytes: 0,
                complete: false
            }
        );
    }

    #[test]
    fn downloads_plan_collects_cached_archives_and_never_model_files() -> Result<()> {
        let (root, paths) = test_paths("downloads");
        let archives = paths.cache_dir.join("therock");
        std::fs::create_dir_all(archives.join("metadata"))?;
        std::fs::write(archives.join("sdk.tar.gz"), b"tarball")?;
        std::fs::write(archives.join("metadata").join("index.body"), b"index")?;
        std::fs::create_dir_all(paths.data_dir.join("models"))?;
        std::fs::write(
            paths.data_dir.join("models").join("weights.bin"),
            b"weights",
        )?;

        let plan = build_downloads_plan(&paths);

        let names: Vec<String> = plan
            .actions
            .iter()
            .map(|entry| entry.path.display().to_string())
            .collect();
        assert_eq!(plan.actions.len(), 2, "{names:?}");
        assert!(names.iter().all(|name| !name.contains("models")));
        let rendered = render_downloads_plan(&plan, true);
        assert!(rendered.contains("2 downloaded file(s) would be removed"));

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// Relocating the cache to a bigger disk with a symlink is a normal thing
    /// for exactly the user running a disk-space command. Following the link
    /// collected real files outside the cache and deleted them, and the
    /// dry-run showed them as ordinary cache paths so nothing looked wrong.
    #[cfg(unix)]
    #[test]
    fn downloads_plan_refuses_to_reach_through_a_symlinked_cache_root() -> Result<()> {
        let (root, paths) = test_paths("downloads-symlink-root");
        let outside = root.join("somewhere-else");
        std::fs::create_dir_all(&outside)?;
        std::fs::write(outside.join("not-a-download.bin"), b"precious")?;
        std::fs::create_dir_all(&paths.cache_dir)?;
        std::os::unix::fs::symlink(&outside, paths.cache_dir.join("therock"))?;

        let plan = build_downloads_plan(&paths);

        assert!(
            plan.actions.is_empty(),
            "nothing behind the link may be collected: {:?}",
            plan.actions
        );
        assert!(
            plan.skipped
                .iter()
                .any(|line| line.contains("is a link to somewhere else")),
            "the user must be told why it was skipped: {:?}",
            plan.skipped
        );
        // The plan is what the removal loop iterates, so an empty plan is what
        // keeps the file on disk.
        assert!(outside.join("not-a-download.bin").is_file());

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// A symlinked cache used to measure as the length of the link itself —
    /// about 17 bytes, reported as a complete measurement — which is exactly
    /// backwards for the caches this feature exists to surface.
    #[cfg(unix)]
    #[test]
    fn measuring_a_symlinked_directory_reports_the_target_size() -> Result<()> {
        let (root, paths) = test_paths("measure-symlink-root");
        let target = root.join("real-cache");
        std::fs::create_dir_all(&target)?;
        std::fs::write(target.join("payload.bin"), vec![0_u8; 4096])?;
        std::fs::create_dir_all(&paths.cache_dir)?;
        let link = paths.cache_dir.join("linked");
        std::os::unix::fs::symlink(&target, &link)?;

        let measurement = measure_path(&link);

        assert!(
            measurement.bytes >= 4096,
            "a symlinked cache must measure its target, got {measurement:?}"
        );
        assert!(measurement.complete);

        // Symlinks *below* the root are still counted as themselves and never
        // followed, so a linked-in model folder is not attributed to the
        // runtime pointing at it.
        let runtime_root = root.join("runtime");
        std::fs::create_dir_all(&runtime_root)?;
        std::os::unix::fs::symlink(&target, runtime_root.join("models"))?;
        assert!(measure_path(&runtime_root).bytes < 4096);

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// The whole removal path end to end: plan, ownership guard, deletion,
    /// and the config/registry cleanup `uninstall_runtime` owns.
    #[test]
    fn removing_old_installs_deletes_only_the_planned_folders() -> Result<()> {
        let (root, paths) = test_paths("remove-executes");
        let old = install_fixture(&paths, manifest("old", "gfx110X-all", "7.10.0", 10), 2048)?;
        let kept = install_fixture(&paths, manifest("kept", "gfx110X-all", "7.11.0", 20), 2048)?;
        let active = install_fixture(
            &paths,
            manifest("active", "gfx110X-all", "7.12.0", 30),
            2048,
        )?;
        let mut config = RocmCliConfig {
            active_runtime_key: Some("active".to_owned()),
            // The real-machine state: a family-wide default id alongside the
            // active key.
            default_runtime_id: Some("therock-release:gfx110X-all".to_owned()),
            ..RocmCliConfig::default()
        };

        let plan = build_prune_plan(&paths, &config, 1)?;
        let planned: Vec<&str> = plan
            .remove
            .iter()
            .map(|entry| entry.runtime_key.as_str())
            .collect();
        assert_eq!(planned, vec!["old"]);

        for entry in &plan.remove {
            crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, &entry.runtime_key)?;
        }

        assert!(!old.install_root.exists(), "planned folder must be gone");
        assert!(kept.install_root.is_dir(), "kept folder must survive");
        assert!(active.install_root.is_dir(), "active folder must survive");
        assert!(
            !paths
                .data_dir
                .join("runtimes")
                .join("registry")
                .join("old.json")
                .exists()
        );

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// `rocm runtimes adopt --runtime-key` stores the key the user typed
    /// verbatim, so an adopted runtime can carry a key that differs from an
    /// installed one only in case. The registry is one file per key, and
    /// `ABC.json` and `abc.json` are two files, so nothing rejects the pair.
    ///
    /// Prune resolves the key it selected twice: `build_prune_plan` finds the
    /// manifest with `==`, and the removal it delegates to resolves the same
    /// string through `select_runtime_manifest`. While that second lookup
    /// preferred the newest case-insensitive match, an adopted record — stamped
    /// with the moment it was adopted, so always the newest — won it, and prune
    /// de-registered the adopted runtime while leaving the install the user
    /// confirmed in place, reclaiming nothing.
    ///
    /// Two case twins are only two registry files on a case-sensitive
    /// filesystem, so the situation cannot arise — and cannot be staged — on
    /// Windows, where the second fixture would overwrite the first.
    #[cfg_attr(
        not(target_os = "linux"),
        ignore = "needs a case-sensitive filesystem to hold two registry entries differing only in case"
    )]
    #[test]
    fn prune_removes_the_install_it_named_and_not_a_case_twin_of_it() -> Result<()> {
        let (root, paths) = test_paths("case-twin");
        let old = install_fixture(
            &paths,
            manifest("release-wheel-gfx110x-7-9-0", "gfx110X-all", "7.9.0", 5),
            2048,
        )?;
        let middle = install_fixture(
            &paths,
            manifest("release-wheel-gfx110x-7-10-0", "gfx110X-all", "7.10.0", 10),
            2048,
        )?;
        let newer = install_fixture(
            &paths,
            manifest("release-wheel-gfx110x-7-11-0", "gfx110X-all", "7.11.0", 20),
            2048,
        )?;
        // `rocm runtimes adopt --runtime-key RELEASE-WHEEL-GFX110X-7-9-0`.
        // Adoption always sets read_only and imported_from, and stamps
        // installed_at with the moment it ran, so it is the newest record.
        let mut adopted = manifest("RELEASE-WHEEL-GFX110X-7-9-0", "gfx110X-all", "7.9.0", 99);
        adopted.read_only = true;
        adopted.imported_from = Some(PathBuf::from("/opt/rocm"));
        let adopted = install_fixture(&paths, adopted, 2048)?;
        // The runtime in use is a third one, so neither twin is force-kept by
        // the active pointer. (A pointer at either twin holds *both*, because
        // the holds compare case-insensitively — that is what hides this.)
        let mut config = RocmCliConfig {
            active_runtime_key: Some("release-wheel-gfx110x-7-11-0".to_owned()),
            ..RocmCliConfig::default()
        };
        // Saved, as `storage()` loads it: the uninstall changes the settings
        // on disk under the config lock, not the copy passed in.
        config.save(&paths)?;

        let plan = build_prune_plan(&paths, &config, 1)?;
        let planned: Vec<&str> = plan
            .remove
            .iter()
            .map(|entry| entry.runtime_key.as_str())
            .collect();
        assert_eq!(
            planned,
            vec!["release-wheel-gfx110x-7-9-0"],
            "the plan the user confirms names the lowercase install: {:?}",
            plan.skipped
        );

        // The removal loop in `storage()`, including its last-second re-check.
        for entry in &plan.remove {
            let manifests = therock::load_runtime_manifests(&paths)?;
            let marker = read_active_runtime_marker(&paths);
            let inputs = RetentionInputs::from_config(&config, marker.as_ref());
            let default_key = resolved_default_runtime_key(&manifests, &inputs);
            if let Some(manifest) = manifests
                .iter()
                .find(|manifest| manifest.runtime_key == entry.runtime_key)
                && unconditional_hold(manifest, &inputs, default_key.as_deref()).is_some()
            {
                continue;
            }
            crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, &entry.runtime_key)?;
        }

        let registry = paths.data_dir.join("runtimes").join("registry");
        assert!(
            !old.install_root.exists(),
            "the install the plan named must be the one that is gone"
        );
        assert!(newer.install_root.is_dir());
        assert!(middle.install_root.is_dir());
        assert!(
            adopted.install_root.is_dir(),
            "the adopted runtime's folder must survive"
        );
        assert!(
            !registry.join("release-wheel-gfx110x-7-9-0.json").is_file(),
            "the named install is de-registered too, not just emptied"
        );
        assert!(
            registry.join("RELEASE-WHEEL-GFX110X-7-9-0.json").is_file(),
            "the adopted runtime must still be registered"
        );
        // Belt as well as braces: even if the policy ever did select the
        // adopted twin, the ownership guard would still refuse its folder.
        assert_eq!(
            should_remove_runtime_install_root(&paths, &adopted)?,
            InstallRootDecision::ReadOnly,
            "an adopted install's folder stays off-limits to deletion"
        );
        let saved = RocmCliConfig::load(&paths)?;
        for (which, active) in [
            ("in the caller's settings", &config.active_runtime_key),
            ("on disk", &saved.active_runtime_key),
        ] {
            assert_eq!(
                active.as_deref(),
                Some("release-wheel-gfx110x-7-11-0"),
                "removing an old install must not deactivate the runtime in use ({which})"
            );
        }

        let _ = std::fs::remove_dir_all(root);
        Ok(())
    }

    /// What one generated prune did: the key of the install that was in use
    /// and whether its folder survived, every install the plan named whose
    /// folder is still there afterwards, and every install the plan did not
    /// name whose folder is gone.
    struct AppliedPlan {
        in_use_key: String,
        folder_survives: bool,
        planned_but_left: Vec<String>,
        unplanned_but_gone: Vec<String>,
    }

    /// Removes a test root when it goes out of scope, so a case that fails
    /// part-way through (an early `?`) does not leave its tree behind.
    struct RemoveOnDrop(PathBuf);

    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn apply_generated_plan(
        families: &[&str],
        active_index: usize,
        keep: usize,
    ) -> Result<AppliedPlan> {
        let (root, paths) = test_paths("apply-plan-property");
        let _cleanup = RemoveOnDrop(root);
        let mut installed = Vec::new();
        for (index, family) in families.iter().enumerate() {
            let record = manifest(
                &format!("release-wheel-{family}-7-{index}-0"),
                family,
                &format!("7.{index}.0"),
                index as u128,
            );
            installed.push(install_fixture(&paths, record, 512)?);
        }
        let active = &installed[active_index % installed.len()];
        let mut config = RocmCliConfig {
            active_runtime_key: Some(active.runtime_key.clone()),
            // What `activate_runtime` writes alongside it on a real machine.
            default_runtime_id: Some(active.runtime_id.clone()),
            ..RocmCliConfig::default()
        };

        let plan = build_prune_plan(&paths, &config, keep)?;
        for entry in &plan.remove {
            crate::runtimes_cmd::uninstall_runtime(&paths, &mut config, &entry.runtime_key)?;
        }

        Ok(AppliedPlan {
            in_use_key: active.runtime_key.clone(),
            folder_survives: active.install_root.is_dir(),
            planned_but_left: plan
                .remove
                .iter()
                .filter(|entry| entry.install_root.exists())
                .map(|entry| entry.runtime_key.clone())
                .collect(),
            unplanned_but_gone: installed
                .iter()
                .filter(|install| {
                    !plan
                        .remove
                        .iter()
                        .any(|entry| entry.runtime_key == install.runtime_key)
                })
                .filter(|install| !install.install_root.exists())
                .map(|install| install.runtime_key.clone())
                .collect(),
        })
    }

    proptest::proptest! {
        // Each case writes and deletes a tree, so this matches the other
        // filesystem-backed property suites rather than the pure-policy
        // budget.
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(
            crate::test_support::proptest_cases(256)
        ))]

        /// The same safety invariant as the pure-policy properties, but
        /// driven through real registry files, real install folders and the
        /// real removal call — so it also fails if that removal deletes the
        /// install in use when the plan did not name it, and checks that no
        /// other install the plan left out lost its folder either. It also
        /// checks the other direction: every install the plan named is
        /// actually gone, so a removal that quietly did nothing cannot pass.
        /// Every install here is owned and every key is distinct, so neither
        /// the on-disk ownership guards nor case-twin key lookups are what it
        /// tests.
        ///
        /// It calls `uninstall_runtime` for each planned key directly rather
        /// than going through `storage()`'s removal loop, so that loop's
        /// last-second hold re-check is not exercised here;
        /// `prune_removes_the_install_it_named_and_not_a_case_twin_of_it`
        /// replays the loop, re-check included.
        ///
        /// Keys are lowercase here, as every key ROCm CLI generates is; two
        /// keys differing only in case are covered by
        /// `prune_removes_the_install_it_named_and_not_a_case_twin_of_it`.
        #[test]
        fn applying_a_whole_plan_never_removes_the_install_in_use(
            families in proptest::collection::vec(
                proptest::sample::select(&["gfx110x-all", "gfx120x-all"][..]), 1..5),
            active_index in 0_usize..5,
            keep in 0_usize..3,
        ) {
            let applied = apply_generated_plan(&families, active_index, keep)
                .map_err(|error| {
                    proptest::test_runner::TestCaseError::fail(error.to_string())
                })?;

            proptest::prop_assert!(
                applied.folder_survives,
                "the runtime in use ({}) was removed with --keep {keep}",
                applied.in_use_key,
            );
            proptest::prop_assert!(
                applied.planned_but_left.is_empty(),
                "the plan named {:?} for removal with --keep {keep}, but their folders remain",
                applied.planned_but_left,
            );
            proptest::prop_assert!(
                applied.unplanned_but_gone.is_empty(),
                "the plan left {:?} out with --keep {keep}, but their folders are gone",
                applied.unplanned_but_gone,
            );
        }
    }

    /// `--yes` is required when there is nobody to answer the prompt. This is
    /// the gate standing between a scripted invocation and a multi-gigabyte
    /// deletion, so it is worth a test of its own.
    #[test]
    fn removal_requires_yes_when_there_is_no_terminal_to_prompt() {
        assert!(approved("removing old ROCm installs", true).is_ok_and(|approved| approved));
        if !interactive_terminal() {
            let error = approved("removing old ROCm installs", false)
                .expect_err("must refuse without --yes outside a terminal");
            assert!(error.to_string().contains("requires --yes"));
        }
    }
}
