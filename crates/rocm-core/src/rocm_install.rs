// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Unmanaged ("legacy") ROCm install discovery.
//!
//! `LegacyRocmSummary`, the `discover_rocm_installs*` resolver family, the
//! Linux-siblings/Windows-children layout search, and version ranking. It also
//! holds the helpers that read a ROCm version string (`rocm_release_triple`,
//! `rocm_series`, `rocm_sdk_series_matches`), which the managed-SDK and vLLM
//! torch-stack code share with it.

use crate::distro_sdk::{DistroSdk, detect_distro_sdk};
use crate::runtime_is_windows;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyRocmSummary {
    pub status: String,
    pub paths: Vec<PathBuf>,
    pub detail: Option<String>,
    /// Version of the best-ranked detected install, when one could be read.
    ///
    /// The resolver establishes this already; without carrying it here the human
    /// report named a path but never a version, so a machine with ROCm 7.14
    /// installed could not tell you which ROCm it had.
    ///
    /// `None` when no install was found, or when one was found whose layout
    /// declares no version anywhere.
    ///
    /// Optional and defaulted so the daemon's serialised snapshot
    /// (`apps/rocmd/src/host_snapshot.rs`) written before this field existed still loads.
    #[serde(default)]
    pub version: Option<String>,
    /// The ROCm Core SDK the distribution installed from its own packages, which
    /// lives under `/usr` and so is in none of [`Self::paths`].
    ///
    /// Read from the package record, not the filesystem search, and independent of
    /// it, so a machine reports one of three states: a path install only (`paths`
    /// set, this `None`), the distribution's package only (`paths` empty, this
    /// set), or both, each with its own version. An rpm package whose vendor is AMD
    /// is AMD's install and not this one. No `#[serde(default)]`: serde reads an
    /// absent `Option` as `None`, so a snapshot saved before this field existed
    /// loads without one (the `version` field above carries it from habit).
    pub distro_sdk: Option<DistroSdk>,
}

impl LegacyRocmSummary {
    /// Whether an install was found at a path, as opposed to the distribution's
    /// package alone. Read from the paths themselves, so no consumer matches on
    /// how [`Self::status`] is spelled.
    #[must_use]
    pub const fn found_by_path(&self) -> bool {
        !self.paths.is_empty()
    }

    /// What this host has, as a `"; "`-joined line: the install found by path,
    /// the distribution's package, or both, in that order, and `None` for neither.
    ///
    /// Callers word each part themselves (the opening summary and `rocm version`
    /// say it differently); this owns which parts exist and how they join. The
    /// path part is given the best-ranked install's path and the summary's version.
    #[must_use]
    pub fn describe_existing(
        &self,
        by_path: impl FnOnce(&Path, Option<&str>) -> String,
        from_distro: impl FnOnce(&DistroSdk) -> String,
    ) -> Option<String> {
        let by_path = self
            .paths
            .first()
            .map(|path| by_path(path, self.version.as_deref()));
        let from_distro = self.distro_sdk.as_ref().map(from_distro);
        match (by_path, from_distro) {
            (Some(by_path), Some(from_distro)) => Some(format!("{by_path}; {from_distro}")),
            (found, None) | (None, found) => found,
        }
    }
}

/// Directories that hold conventional unmanaged ROCm install roots on Linux.
///
/// Each is searched for both the unversioned `rocm` root and the versioned
/// `rocm-X.Y[.Z]` siblings that a side-by-side install produces.
const LINUX_ROCM_SEARCH_DIRS: &[&str] = &["/opt", "/usr/local"];

/// Directories the Windows HIP SDK installer writes into.
///
/// Each is an install root in its own right and also the parent of versioned
/// installs — see [`RocmLayout::Children`].
const WINDOWS_ROCM_SEARCH_DIRS: &[&str] = &[r"C:\Program Files\AMD\ROCm", r"C:\Program Files\ROCm"];

/// How versioned installs are arranged under a search directory.
///
/// The two platforms disagree, so the resolver has to be told which shape it is
/// walking rather than assuming one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RocmLayout {
    /// `<dir>/rocm` alongside `rocm-X.Y[.Z]` siblings, e.g. `/opt/rocm` and
    /// `/opt/rocm-6.4.1`.
    Siblings,
    /// `<dir>` itself, with versions as bare `X.Y[.Z]` children, e.g.
    /// `C:\Program Files\AMD\ROCm` and `C:\Program Files\AMD\ROCm\6.4`.
    Children,
}

/// An unmanaged ("legacy") ROCm install root found on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RocmInstall {
    pub(crate) path: PathBuf,
    pub(crate) version: Option<String>,
}

/// The search roots and layout this host's installs use.
fn host_rocm_search() -> (Vec<PathBuf>, RocmLayout) {
    let (dirs, layout) = if runtime_is_windows() {
        (WINDOWS_ROCM_SEARCH_DIRS, RocmLayout::Children)
    } else {
        (LINUX_ROCM_SEARCH_DIRS, RocmLayout::Siblings)
    };
    (dirs.iter().map(PathBuf::from).collect(), layout)
}

/// Every unmanaged ROCm install on this host, best candidate first.
///
/// Supplies the platform's search roots, layout, and `$ROCM_PATH` to
/// [`discover_rocm_installs_in_layout`].
pub(crate) fn discover_rocm_installs() -> Vec<RocmInstall> {
    let env_override = std::env::var_os("ROCM_PATH").map(PathBuf::from);
    let (search_dirs, layout) = host_rocm_search();
    discover_rocm_installs_in_layout(&search_dirs, env_override.as_deref(), layout)
}

/// [`discover_rocm_installs`] with the host's `$ROCM_PATH` and search roots
/// supplied by the caller instead of read from the process.
///
/// Reading `$ROCM_PATH` inside [`discover_rocm_installs`] is what forced its
/// callers' tests to mutate the process environment, and two of them racing on
/// that global is what made the Windows lane flake — that lane runs `cargo test`
/// (threads in one process) where `Test (affected crates)` runs `cargo nextest`
/// (a process per test), so only Windows observed it. Not every Linux lane uses
/// nextest, so that is where it fired rather than where it could. Passing the
/// override in keeps those tests hermetic. Same seam as [`discover_rocm_installs_in`], but
/// keeps the host's layout so the caller under test is the real one.
#[cfg(test)]
pub(crate) fn discover_rocm_installs_on_host_in(
    search_dirs: &[PathBuf],
    env_override: Option<&Path>,
) -> Vec<RocmInstall> {
    discover_rocm_installs_in_layout(search_dirs, env_override, host_rocm_search().1)
}

/// [`discover_rocm_installs_in_layout`] for the Linux sibling layout.
///
/// Production callers go through [`discover_rocm_installs`], which picks the
/// layout for the host; this spares the sibling-layout tests from restating it.
#[cfg(test)]
pub(crate) fn discover_rocm_installs_in(
    search_dirs: &[PathBuf],
    env_override: Option<&Path>,
) -> Vec<RocmInstall> {
    discover_rocm_installs_in_layout(search_dirs, env_override, RocmLayout::Siblings)
}

/// Rank the ROCm installs reachable from `search_dirs`, best candidate first.
///
/// Precedence, highest first:
///
/// 1. `env_override` (`$ROCM_PATH`) — an install the user named explicitly wins
///    over anything found by convention.
/// 2. The conventional active root, which is what lands on `PATH` and in the
///    linker cache on a normal install: `<dir>/rocm` under [`RocmLayout::Siblings`],
///    or `<dir>` itself under [`RocmLayout::Children`].
/// 3. Versioned installs, newest first.
///
/// Versions are ordered by numeric component, not lexically, so `6.10` beats
/// `6.2` — on both layouts. Candidates are deduplicated by canonical path, so
/// the common `/opt/rocm -> /opt/rocm-6.4.1` symlink yields one install rather
/// than two.
pub(crate) fn discover_rocm_installs_in_layout(
    search_dirs: &[PathBuf],
    env_override: Option<&Path>,
    layout: RocmLayout,
) -> Vec<RocmInstall> {
    let mut found: Vec<RocmInstall> = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();

    if let Some(path) = env_override {
        push_rocm_candidate(path.to_path_buf(), &mut found, &mut seen);
    }

    for dir in search_dirs {
        let root = match layout {
            RocmLayout::Siblings => dir.join("rocm"),
            RocmLayout::Children => dir.clone(),
        };
        push_rocm_candidate(root, &mut found, &mut seen);
    }

    for dir in search_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let version_of = |path: &Path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| versioned_dir_version(name, layout))
        };
        let mut versioned: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| version_of(path).is_some())
            .collect();
        // Newest first, by numeric version component.
        versioned.sort_by(|a, b| {
            let key = |path: &Path| {
                version_of(path)
                    .map(|version| rocm_version_sort_key(&version))
                    .unwrap_or_default()
            };
            key(b).cmp(&key(a))
        });
        for candidate in versioned {
            push_rocm_candidate(candidate, &mut found, &mut seen);
        }
    }

    found
}

/// Record `candidate` as an install when it looks like one and is not already
/// recorded under another name (a symlink to a root already seen).
fn push_rocm_candidate(candidate: PathBuf, found: &mut Vec<RocmInstall>, seen: &mut Vec<PathBuf>) {
    if !legacy_rocm_candidate_exists(&candidate) {
        return;
    }
    let key = fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
    if seen.contains(&key) {
        return;
    }
    seen.push(key);
    let version = rocm_install_version(&candidate);
    found.push(RocmInstall {
        path: candidate,
        version,
    });
}

/// The ROCm version an install root reports, if it reports one.
///
/// Prefers the `.info/version*` files the packaged installs ship, and falls
/// back to the version embedded in the resolved directory name — either a
/// `rocm-X.Y[.Z]` root (or the symlink pointing at one) or the bare `X.Y` the
/// Windows installer uses.
pub(crate) fn rocm_install_version(root: &Path) -> Option<String> {
    for name in ["version", "version-utils", "version-libs"] {
        let file = root.join(".info").join(name);
        if let Ok(text) = fs::read_to_string(&file) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    // Only the final component: an ancestor directory may itself contain
    // "rocm-" (a checkout, a home directory) and must not be mistaken for the
    // install's version. Canonicalizing first resolves `/opt/rocm` to the
    // `rocm-X.Y.Z` it points at.
    let resolved = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let name = resolved.file_name().and_then(|name| name.to_str())?;
    extract_rocm_version(name).or_else(|| bare_version(name))
}

/// Pull `X.Y[.Z]` out of a `rocm-X.Y.Z` path component.
fn extract_rocm_version(path: &str) -> Option<String> {
    let idx = path.find("rocm-")?;
    leading_release(&path[idx + "rocm-".len()..])
}

/// The leading dotted numeric release of `text` (`7.1.0` of `7.1.0-0ubuntu1`),
/// or `None` when it has no dot. Shared by the directory-name and the package
/// version readers so they cannot disagree on a suffix.
pub(crate) fn leading_release(text: &str) -> Option<String> {
    let version: String = text
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let trimmed = version.trim_matches('.');
    (trimmed.contains('.')).then(|| trimmed.to_owned())
}

/// The version a directory *name* advertises, for the given layout, or `None`
/// when the name is not a versioned install directory at all.
///
/// The two layouts name their versioned directories differently: Linux uses
/// `rocm-6.4.1` siblings, while the Windows installer uses a bare `6.4` under
/// its ROCm root. Matching the wrong shape is not harmless — accepting a bare
/// number on Linux would sweep in unrelated `/opt` and `/usr/local` entries.
fn versioned_dir_version(name: &str, layout: RocmLayout) -> Option<String> {
    match layout {
        RocmLayout::Siblings => extract_rocm_version(name),
        RocmLayout::Children => bare_version(name),
    }
}

/// `X.Y[.Z]` when `name` is exactly a dotted numeric version, else `None`.
///
/// Requires at least one dot so a lone number cannot pass, and every component
/// to be numeric so a directory such as `6.4-beta` or `docs` is rejected.
fn bare_version(name: &str) -> Option<String> {
    let mut parts = name.split('.');
    let mut count = 0;
    for part in &mut parts {
        if part.is_empty() || !part.chars().all(|ch| ch.is_ascii_digit()) {
            return None;
        }
        count += 1;
    }
    (count >= 2).then(|| name.to_owned())
}

/// Sort key that orders ROCm versions numerically: `6.10` outranks `6.2`.
fn rocm_version_sort_key(version: &str) -> Vec<u32> {
    version
        .split('.')
        .map(|part| part.parse::<u32>().unwrap_or(0))
        .collect()
}

/// The leading `(major, minor, patch)` of a ROCm SDK version, or `None`.
///
/// Whatever follows the patch digits is ignored (`7.13.0a20260423` and
/// `7.2.3.dev0+abc` are `(7, 13, 0)` and `(7, 2, 3)`); fewer than three numeric
/// leading components give `None`.
///
/// This is the rule that decides which row of the vLLM engine's static build
/// table a runtime's live `rocm_sdk.__version__` belongs to, and the one
/// `cargo xtask vllm-route-check` judges the SDKs an unpinned install selects
/// by, so both read it from here and cannot disagree on a suffix.
pub fn rocm_release_triple(version: &str) -> Option<(u64, u64, u64)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    Some((major, minor, leading_number(parts.next()?)?))
}

/// The `(major, minor)` of a ROCm version string, ignoring patch and any
/// dev/pre-release suffix.
pub fn rocm_series(version: &str) -> Option<(u64, u64)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    Some((major, leading_number(parts.next()?)?))
}

/// The number a version component starts with, ignoring what follows it
/// (`0a20260423` is `0`); `None` when it does not start with a digit.
fn leading_number(component: &str) -> Option<u64> {
    let digits: String = component.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether `recorded` and `table_key` name the same ROCm `major.minor` line,
/// ignoring patch and any dev/pre-release suffix.
///
/// The line, not the exact release, is what a per-line table row covers: AMD
/// rotates the patch and the dev tag within a line, so a row keyed to an exact
/// string would silently stop matching, while a major-only row would serve one
/// line's wheels to another.
pub fn rocm_sdk_series_matches(recorded: &str, table_key: &str) -> bool {
    rocm_series(recorded).is_some_and(|version| Some(version) == rocm_series(table_key))
}

pub fn detect_legacy_rocm_summary() -> LegacyRocmSummary {
    // One resolver on both platforms, so the human report, the JSON probe and
    // the fix-6 runner cannot disagree about which installs exist or which one
    // is active. `discover_rocm_installs` picks the search roots and layout for
    // the host.
    // The distribution's own packages leave no `/opt/rocm` for that search to
    // find. The same reading backs the examination, so both reports agree. It is
    // read whether or not a root was found: the two can be on one machine. The
    // summary reads the SDK found and nothing of how an `rpm` question ended: it
    // has no place to say that, and a host whose `rpm` hangs reads as having no
    // package, as it did.
    summarize_legacy_rocm(discover_rocm_installs(), detect_distro_sdk().sdk)
}

/// [`detect_legacy_rocm_summary`] given what was found, so the decision can be
/// tested without a machine that has it.
fn summarize_legacy_rocm(
    installs: Vec<RocmInstall>,
    distro_sdk: Option<DistroSdk>,
) -> LegacyRocmSummary {
    // The resolver ranks best-first, so the leading install's version is the one
    // that describes this machine. Keeping it costs nothing here and is the
    // difference between naming a path and naming the ROCm the user has.
    let version = installs.first().and_then(|install| install.version.clone());
    let paths: Vec<PathBuf> = installs.into_iter().map(|install| install.path).collect();

    let status = if !paths.is_empty() {
        "detected_unmanaged"
    } else if distro_sdk.is_some() {
        "detected_distro"
    } else {
        "not_detected"
    };
    let detail = if !paths.is_empty() {
        Some("legacy ROCm installs are reported for compatibility only; rocm-cli manages TheRock runtimes separately".to_owned())
    } else if distro_sdk.is_some() {
        Some("ROCm installed from the distribution's packages is reported for compatibility only; rocm-cli manages TheRock runtimes separately".to_owned())
    } else {
        None
    };
    // An install found by path describes the machine, and so does its version,
    // read or not: a package's version stands in only where there is no such
    // install, never for one whose own version could not be read.
    let version = if paths.is_empty() {
        distro_sdk.as_ref().and_then(|sdk| sdk.version.clone())
    } else {
        version
    };

    LegacyRocmSummary {
        status: status.to_owned(),
        paths,
        detail,
        version,
        distro_sdk,
    }
}

#[allow(clippy::case_sensitive_file_extension_comparisons)] // ROCm installs the runtime DLL as lowercase `amdhip64.dll`
fn legacy_rocm_candidate_exists(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    if [
        candidate.join("bin").join("rocminfo"),
        candidate.join("bin").join("rocminfo.exe"),
        candidate.join("bin").join("hipcc"),
        candidate.join("bin").join("hipcc.bat"),
        candidate.join("lib").join("libamdhip64.so"),
        candidate.join("lib").join("libhsa-runtime64.so"),
        candidate.join(".info").join("version"),
    ]
    .iter()
    .any(|marker| marker.exists())
    {
        return true;
    }

    fs::read_dir(candidate.join("bin"))
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with("amdhip64") && name.ends_with(".dll"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_app_paths;
    use anyhow::Result;

    #[test]
    fn rocm_version_extracted_from_path() {
        assert_eq!(
            extract_rocm_version("/opt/rocm-6.4.1"),
            Some("6.4.1".to_owned())
        );
        assert_eq!(extract_rocm_version("/opt/rocm"), None);
    }

    #[test]
    fn linux_legacy_rocm_detection_ignores_rocdxg_only_directory() -> Result<()> {
        let (root, _) = temp_app_paths("rocdxg-only");
        let rocm = root.join("rocm");
        fs::create_dir_all(rocm.join("lib"))?;
        fs::write(rocm.join("lib").join("librocdxg.so"), "")?;

        assert!(!legacy_rocm_candidate_exists(&rocm));

        fs::create_dir_all(rocm.join("bin"))?;
        fs::write(rocm.join("bin").join("rocminfo"), "")?;
        assert!(legacy_rocm_candidate_exists(&rocm));

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Plant a directory that `legacy_rocm_candidate_exists` accepts as a real
    /// install, optionally shipping the `.info/version` a packaged install has.
    fn fake_rocm_install(root: &Path, info_version: Option<&str>) -> Result<()> {
        fs::create_dir_all(root.join("bin"))?;
        fs::write(root.join("bin").join("rocminfo"), "")?;
        if let Some(version) = info_version {
            fs::create_dir_all(root.join(".info"))?;
            fs::write(root.join(".info").join("version"), version)?;
        }
        Ok(())
    }

    #[test]
    fn discovers_versioned_rocm_install_without_a_default_root() -> Result<()> {
        // A box whose only ROCm lives at /opt/rocm-6.4.1: before the shared
        // resolver this reported nothing at all, which silently disabled the
        // structural scoring in fix-3, fix-6 and fix-8.
        let (root, _) = temp_app_paths("rocm-versioned-only");
        let opt = root.join("opt");
        fake_rocm_install(&opt.join("rocm-6.4.1"), None)?;

        let found = discover_rocm_installs_in(std::slice::from_ref(&opt), None);

        assert_eq!(found.len(), 1, "expected exactly one install: {found:?}");
        assert_eq!(found[0].path, opt.join("rocm-6.4.1"));
        assert_eq!(
            found[0].version.as_deref(),
            Some("6.4.1"),
            "version must fall back to the directory name"
        );

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn newest_rocm_install_is_chosen_numerically_not_lexically() -> Result<()> {
        // 6.10 outranks 6.2. A lexicographic sort -- the bug still live in the
        // Windows scans -- would pick 6.2 here.
        let (root, _) = temp_app_paths("rocm-newest");
        let opt = root.join("opt");
        fake_rocm_install(&opt.join("rocm-6.2.0"), None)?;
        fake_rocm_install(&opt.join("rocm-6.10.0"), None)?;

        let found = discover_rocm_installs_in(std::slice::from_ref(&opt), None);

        assert_eq!(
            found.len(),
            2,
            "both installs should be reported: {found:?}"
        );
        assert_eq!(
            found[0].path,
            opt.join("rocm-6.10.0"),
            "6.10 must outrank 6.2"
        );

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn explicitly_selected_rocm_install_outranks_the_default_root() -> Result<()> {
        // $ROCM_PATH is the user naming an install; it must beat the
        // conventional root, which is the precedence examine had inverted.
        let (root, _) = temp_app_paths("rocm-env-override");
        let opt = root.join("opt");
        fake_rocm_install(&opt.join("rocm"), None)?;
        let chosen = root.join("elsewhere").join("rocm-6.4.1");
        fake_rocm_install(&chosen, None)?;

        let found = discover_rocm_installs_in(&[opt], Some(&chosen));

        assert_eq!(found[0].path, chosen);

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn conventional_rocm_root_outranks_versioned_siblings() -> Result<()> {
        // Guards the claim that versioned support is purely additive: on a
        // conventional box the answer must not change.
        let (root, _) = temp_app_paths("rocm-conventional");
        let opt = root.join("opt");
        fake_rocm_install(&opt.join("rocm"), None)?;
        fake_rocm_install(&opt.join("rocm-6.2.0"), None)?;

        let found = discover_rocm_installs_in(std::slice::from_ref(&opt), None);

        assert_eq!(found[0].path, opt.join("rocm"));

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn a_default_root_symlinked_to_a_versioned_one_is_reported_once() -> Result<()> {
        // The common packaged layout: /opt/rocm -> /opt/rocm-6.4.1. One
        // install, reported once, carrying the version from the target.
        let (root, _) = temp_app_paths("rocm-symlink");
        let opt = root.join("opt");
        let versioned = opt.join("rocm-6.4.1");
        fake_rocm_install(&versioned, None)?;
        std::os::unix::fs::symlink(&versioned, opt.join("rocm"))?;

        let found = discover_rocm_installs_in(std::slice::from_ref(&opt), None);

        assert_eq!(
            found.len(),
            1,
            "symlink and target are one install: {found:?}"
        );
        assert_eq!(found[0].path, opt.join("rocm"));
        assert_eq!(found[0].version.as_deref(), Some("6.4.1"));

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn a_host_without_rocm_reports_no_installs() -> Result<()> {
        let (root, _) = temp_app_paths("rocm-absent");
        let opt = root.join("opt");
        fs::create_dir_all(opt.join("rocm-6.4.1"))?; // no marker files
        fs::create_dir_all(&opt)?;

        assert!(discover_rocm_installs_in(&[opt], None).is_empty());

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn discovers_windows_versioned_installs_under_the_rocm_root() -> Result<()> {
        // The Windows installer nests versions under its ROCm directory as bare
        // `X.Y` children, rather than the `rocm-X.Y` siblings Linux uses. Before
        // the layout split, only Linux was searched, so a Windows box with no
        // ROCM_PATH reported no install at all.
        let (root, _) = temp_app_paths("rocm-windows-versioned");
        let base = root.join("ROCm");
        fake_rocm_install(&base.join("6.2"), None)?;
        fake_rocm_install(&base.join("6.10"), None)?;

        let found = discover_rocm_installs_in_layout(
            std::slice::from_ref(&base),
            None,
            RocmLayout::Children,
        );

        let paths: Vec<_> = found.iter().map(|install| install.path.clone()).collect();
        let versions: Vec<_> = found
            .iter()
            .map(|install| install.version.clone())
            .collect();
        fs::remove_dir_all(root).ok();

        assert_eq!(
            paths,
            vec![base.join("6.10"), base.join("6.2")],
            "newest first, and 6.10 outranks 6.2 numerically rather than lexically"
        );
        assert_eq!(
            versions,
            vec![Some("6.10".to_owned()), Some("6.2".to_owned())],
            "the bare directory name is the version on this layout"
        );
        Ok(())
    }

    #[test]
    fn windows_layout_treats_the_rocm_root_itself_as_an_install() -> Result<()> {
        // A single-version HIP SDK puts the install directly in the ROCm root
        // with no version subdirectory, and it must outrank any versioned child.
        let (root, _) = temp_app_paths("rocm-windows-root");
        let base = root.join("ROCm");
        fake_rocm_install(&base, None)?;
        fake_rocm_install(&base.join("6.4"), None)?;

        let found = discover_rocm_installs_in_layout(
            std::slice::from_ref(&base),
            None,
            RocmLayout::Children,
        );
        let first = found.first().map(|install| install.path.clone());
        fs::remove_dir_all(root).ok();

        assert_eq!(first, Some(base), "the conventional root wins");
        Ok(())
    }

    #[test]
    fn a_bare_version_directory_is_not_an_install_on_the_linux_layout() -> Result<()> {
        // Guard the layouts against each other: accepting bare numbers under the
        // sibling layout would sweep in unrelated /opt and /usr/local entries.
        let (root, _) = temp_app_paths("rocm-bare-version-linux");
        let opt = root.join("opt");
        fake_rocm_install(&opt.join("6.4"), None)?;

        let found = discover_rocm_installs_in(std::slice::from_ref(&opt), None);
        fs::remove_dir_all(root).ok();

        assert!(found.is_empty(), "expected no installs, got {found:?}");
        Ok(())
    }

    #[test]
    fn bare_version_accepts_only_dotted_numbers() {
        assert_eq!(bare_version("6.4"), Some("6.4".to_owned()));
        assert_eq!(bare_version("6.4.1"), Some("6.4.1".to_owned()));
        // A lone number is a directory name, not a version.
        assert_eq!(bare_version("6"), None);
        // Anything non-numeric in any component disqualifies it.
        assert_eq!(bare_version("6.4-beta"), None);
        assert_eq!(bare_version("docs"), None);
        assert_eq!(bare_version("6."), None);
        assert_eq!(bare_version(".4"), None);
        assert_eq!(bare_version(""), None);
    }

    /// The line is `major.minor` whatever follows: a patch, or a dev or
    /// pre-release suffix on either number, never separates two spellings of it.
    #[test]
    fn the_series_is_the_major_minor_line_and_ignores_the_rest() {
        assert_eq!(rocm_series("10.1.0"), Some((10, 1)));
        assert_eq!(rocm_series("10.1.0a20260928"), Some((10, 1)));
        assert_eq!(rocm_series("10.1"), Some((10, 1)));
        assert_eq!(rocm_series("10.2a20261022"), Some((10, 2)));
        assert_eq!(rocm_series(" 7.2.3\n"), Some((7, 2)));
        assert_eq!(rocm_series("10"), None);
        assert_eq!(rocm_series("rocm"), None);
        assert!(rocm_sdk_series_matches("10.1.0a20260822", "10.1.0"));
        assert!(rocm_sdk_series_matches("10.1.7", "10.1.0"));
        assert!(!rocm_sdk_series_matches("10.2.0", "10.1.0"));
        assert!(!rocm_sdk_series_matches("11.1.0", "10.1.0"));
        assert!(!rocm_sdk_series_matches("garbage", "garbage"));
    }

    #[test]
    fn the_release_triple_ignores_whatever_follows_the_patch() {
        assert_eq!(rocm_release_triple("10.0.0"), Some((10, 0, 0)));
        assert_eq!(rocm_release_triple("7.13.0a20260423"), Some((7, 13, 0)));
        assert_eq!(rocm_release_triple("7.2.3.dev0+abc"), Some((7, 2, 3)));
        assert_eq!(rocm_release_triple(" 7.2.3\n"), Some((7, 2, 3)));
        assert_eq!(rocm_release_triple("10.10.0"), Some((10, 10, 0)));
    }

    #[test]
    fn a_version_without_three_numeric_components_has_no_release_triple() {
        for version in ["", "garbage", "7", "7.2", "7.2.", "7.2.x", "7.x.3", "x.2.3"] {
            assert_eq!(rocm_release_triple(version), None, "{version:?}");
        }
    }

    fn distro_sdk(version: Option<&str>) -> DistroSdk {
        DistroSdk {
            package_manager: "dpkg".to_owned(),
            package: "librocm-core1".to_owned(),
            version: version.map(str::to_owned),
        }
    }

    fn install_at(path: &str, version: &str) -> RocmInstall {
        RocmInstall {
            path: PathBuf::from(path),
            version: Some(version.to_owned()),
        }
    }

    #[test]
    fn a_distribution_sdk_alone_is_reported_as_detected_from_the_distribution() {
        let summary = summarize_legacy_rocm(Vec::new(), Some(distro_sdk(Some("7.1.0"))));

        assert_eq!(summary.status, "detected_distro");
        assert!(summary.paths.is_empty(), "it has no root to name");
        assert_eq!(summary.version.as_deref(), Some("7.1.0"));
        assert_eq!(summary.distro_sdk, Some(distro_sdk(Some("7.1.0"))));
        assert_eq!(
            summary.detail.as_deref(),
            Some(
                "ROCm installed from the distribution's packages is reported for compatibility only; rocm-cli manages TheRock runtimes separately"
            )
        );
    }

    #[test]
    fn nothing_found_is_not_detected() {
        let summary = summarize_legacy_rocm(Vec::new(), None);

        assert_eq!(summary.status, "not_detected");
        assert!(summary.paths.is_empty());
        assert_eq!(summary.version, None);
        assert_eq!(summary.distro_sdk, None);
        assert_eq!(summary.detail, None);
    }

    #[test]
    fn an_install_by_path_keeps_its_own_status_and_version_beside_a_distribution_sdk() {
        // The install a person put at a path describes the machine; given a
        // package as well, the summary keeps the install's own version.
        let summary = summarize_legacy_rocm(
            vec![install_at("/opt/rocm-7.2.0", "7.2.0")],
            Some(distro_sdk(Some("7.1.0"))),
        );

        assert_eq!(summary.status, "detected_unmanaged");
        assert_eq!(summary.paths, vec![PathBuf::from("/opt/rocm-7.2.0")]);
        assert_eq!(summary.version.as_deref(), Some("7.2.0"));
        assert_eq!(summary.distro_sdk, Some(distro_sdk(Some("7.1.0"))));
    }

    #[test]
    fn a_package_version_is_never_given_to_an_install_by_path_without_one() {
        let mut unversioned = install_at("/opt/rocm-7.2.0", "7.2.0");
        unversioned.version = None;

        let summary = summarize_legacy_rocm(vec![unversioned], Some(distro_sdk(Some("7.1.0"))));

        assert_eq!(summary.status, "detected_unmanaged");
        assert_eq!(summary.version, None);
    }

    #[test]
    fn describe_existing_joins_the_path_install_and_the_package_in_that_order() {
        let word = |summary: &LegacyRocmSummary| {
            summary.describe_existing(
                |path, version| format!("path {} {version:?}", path.display()),
                |sdk| format!("pkg {}", sdk.package),
            )
        };
        let by_path = summarize_legacy_rocm(vec![install_at("/opt/rocm-7.2.0", "7.2.0")], None);
        let both = summarize_legacy_rocm(
            vec![install_at("/opt/rocm-7.2.0", "7.2.0")],
            Some(distro_sdk(Some("7.1.0"))),
        );
        let distro_only = summarize_legacy_rocm(Vec::new(), Some(distro_sdk(Some("7.1.0"))));
        let none = summarize_legacy_rocm(Vec::new(), None);

        assert_eq!(
            word(&by_path).as_deref(),
            Some("path /opt/rocm-7.2.0 Some(\"7.2.0\")")
        );
        assert_eq!(
            word(&both).as_deref(),
            Some("path /opt/rocm-7.2.0 Some(\"7.2.0\"); pkg librocm-core1")
        );
        assert_eq!(word(&distro_only).as_deref(), Some("pkg librocm-core1"));
        assert_eq!(word(&none), None);
    }

    #[test]
    fn found_by_path_follows_what_the_summary_produced() {
        let by_path = summarize_legacy_rocm(vec![install_at("/opt/rocm-7.2.0", "7.2.0")], None);
        let both = summarize_legacy_rocm(
            vec![install_at("/opt/rocm-7.2.0", "7.2.0")],
            Some(distro_sdk(Some("7.1.0"))),
        );
        let distro_only = summarize_legacy_rocm(Vec::new(), Some(distro_sdk(Some("7.1.0"))));
        let none = summarize_legacy_rocm(Vec::new(), None);

        assert!(by_path.found_by_path());
        assert!(both.found_by_path());
        assert!(!distro_only.found_by_path());
        assert!(!none.found_by_path());
    }

    #[test]
    fn a_distribution_sdk_with_an_unreadable_version_is_still_detected() {
        let summary = summarize_legacy_rocm(Vec::new(), Some(distro_sdk(None)));

        assert_eq!(summary.status, "detected_distro");
        assert_eq!(summary.version, None);
    }

    #[test]
    fn a_summary_saved_before_the_distribution_field_existed_still_loads() {
        // The daemon's snapshot on disk predates `distro_sdk`.
        let saved = r#"{"status":"detected_unmanaged","paths":["/opt/rocm"],"detail":null}"#;

        let summary: LegacyRocmSummary = serde_json::from_str(saved).expect("loads");

        assert_eq!(summary.distro_sdk, None);
        assert_eq!(summary.version, None);
    }

    /// The summary reads the distribution's package record through the simulated
    /// host root, the same one the examination reads. The ROCm root search reads
    /// the runner itself, so what the status says follows whether the runner has
    /// a root of its own; the package is read either way.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn the_summary_reads_the_distribution_sdk_under_the_simulated_host_root() {
        use crate::hardware_root::{HOST_ROOT_TEST_LOCK, TEST_HOST_ROOT_ENV};
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        std::fs::create_dir_all(root.path().join("var/lib/dpkg")).expect("create dpkg dir");
        std::fs::write(
            root.path().join("var/lib/dpkg/status"),
            "Package: librocm-core1\nStatus: install ok installed\nVersion: 7.1.0-0ubuntu1\n\n",
        )
        .expect("write dpkg status");

        let _guard = HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
        let summary = detect_legacy_rocm_summary();

        assert_eq!(
            summary
                .distro_sdk
                .as_ref()
                .and_then(|sdk| sdk.version.as_deref()),
            Some("7.1.0"),
            "the package is read through the host root"
        );
        if summary.found_by_path() {
            assert_eq!(summary.status, "detected_unmanaged");
        } else {
            assert_eq!(summary.status, "detected_distro");
            assert_eq!(summary.version.as_deref(), Some("7.1.0"));
        }
    }

    #[test]
    fn packaged_version_file_wins_over_the_directory_name() -> Result<()> {
        // A repackaged tree can sit in a differently-named directory; the
        // shipped .info/version is authoritative.
        let (root, _) = temp_app_paths("rocm-info-version");
        let install = root.join("opt").join("rocm-6.2.0");
        fake_rocm_install(&install, Some("6.4.1\n"))?;

        assert_eq!(rocm_install_version(&install).as_deref(), Some("6.4.1"));

        fs::remove_dir_all(root).ok();
        Ok(())
    }
}
