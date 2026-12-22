// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The ROCm install and package-repository probe: how ROCm was installed, and
//! which live repository files configure it.

use super::Examination;
use crate::distro_sdk::{DISTRO_PACKAGE_METHOD, DistroSdk, DistroSdkSearch, RpmQueryProblem};
use crate::probe_exec::{MEDIUM, run, which};
use crate::rocm_install::RocmInstall;
use std::path::Path;

/// AMD ROCm/AMDGPU repo files: `amdgpu.list` / `amdgpu.repo` are written by
/// rocm-cli's own repo-native install flow; `rocm.list` / `radeon.list` /
/// `rocm.repo` are names from AMD's documented manual/legacy setup steps that
/// rocm-cli itself never creates. Either kind marks a package-manager-repo-
/// managed ROCm.
const REPO_NATIVE_INSTALL_MARKERS: &[&str] = &[
    "/etc/apt/sources.list.d/amdgpu.list",
    "/etc/apt/sources.list.d/rocm.list",
    "/etc/apt/sources.list.d/radeon.list",
    "/etc/yum.repos.d/amdgpu.repo",
    "/etc/yum.repos.d/rocm.repo",
    "/etc/zypp/repos.d/amdgpu.repo",
    "/etc/zypp/repos.d/rocm.repo",
];

/// Pure marker-path -> install-method mapping, split out from
/// `probe_rocm_install` so it's testable without touching the real
/// filesystem. `existing` is the subset of `REPO_NATIVE_INSTALL_MARKERS`
/// found present on the host; returns `None` when none are present.
fn repo_native_method_from_markers(existing: &[&str]) -> Option<(&'static str, Vec<String>)> {
    let seen: Vec<String> = REPO_NATIVE_INSTALL_MARKERS
        .iter()
        .filter(|m| existing.contains(m))
        .map(|m| (*m).to_owned())
        .collect();
    if seen.is_empty() {
        None
    } else {
        Some(("repo-native", seen))
    }
}

/// Whether a lowercased repo-directory entry name is a live ROCm/AMDGPU repo
/// file, as opposed to one fix-7/fix-12 already told the user to quarantine
/// (`mv foo foo.bak`). Without this, `amdgpu.list.bak` sitting next to the
/// reinstalled `amdgpu.list` after following that advice counts as a second
/// stale repo and re-triggers the same fix.
// `name` is already lowercased by the caller, so a plain suffix match is fine.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn is_live_rocm_repo_file_name(name: &str) -> bool {
    // Allowlist the known repo-file extensions (apt's one-line-style `.list`,
    // apt's deb822-style `.sources`, dnf/zypper's `.repo`) rather than
    // denylist known quarantine suffixes: quarantining appends to the name
    // (`amdgpu.list` -> `amdgpu.list.bak`), so this also excludes any
    // quarantine convention this file doesn't know about, and stops an
    // unrelated file that merely mentions "rocm"/"amdgpu" in its name (a
    // note, a log) from being swept up as a live repo file.
    (name.ends_with(".list") || name.ends_with(".repo") || name.ends_with(".sources"))
        && (name.contains("rocm") || name.contains("amdgpu") || name.contains("radeon"))
}

/// Full paths of live (non-quarantined) ROCm/AMDGPU repo files directly inside
/// `dir`, split out from `probe_rocm_install` so the `.bak`/`.save`/`.disabled`
/// skip actually gets exercised against a real directory listing, not just the
/// pure `is_live_rocm_repo_file_name` name check in isolation. Silently empty
/// when `dir` does not exist or is not a directory.
fn live_rocm_repo_paths_in_dir(dir: &str) -> Vec<String> {
    // Read through `host_path` so a simulated host root re-roots the scan, but
    // report the logical `dir/name`, which is what a user would `mv`.
    let Ok(entries) = std::fs::read_dir(crate::host_path(dir)) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| {
            is_live_rocm_repo_file_name(&entry.file_name().to_string_lossy().to_lowercase())
        })
        .map(|entry| {
            Path::new(dir)
                .join(entry.file_name())
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

/// `rocm_install_method` for a host with no AMD repository marker and no AMD
/// package: a root on disk is an installer's, and a distribution's package is its
/// own kind. Not `apt`/`dnf`: those say AMD's package installed it, which fix-12
/// reads as a repo-native install to repair, so a distribution's package must not
/// be fed to it.
///
/// A host that has a distribution package and an AMD repository marker never
/// reaches this: the marker decides first and labels it `repo-native`, as it did
/// before distribution SDKs were detected. That is a deliberate choice, not an
/// oversight: it keeps fix-12 (repo-native repair) exactly as it was on every host
/// with a repository marker. The package is still detected there (`rocm_version`,
/// the summary's `distro_sdk`); only the install-method label stays as before.
const fn install_method_without_a_repo(has_root: bool, distro_sdk: bool) -> &'static str {
    if has_root {
        "runfile-or-tarball"
    } else if distro_sdk {
        DISTRO_PACKAGE_METHOD
    } else {
        "none"
    }
}

pub(super) fn probe_rocm_install(e: &mut Examination) {
    // Shared with the human `rocm examine` report and the fix-6 PATH runner so
    // all three agree on which install is the active one. Handles versioned
    // roots (`/opt/rocm-6.4.1`) as well as the conventional `/opt/rocm`.
    probe_rocm_install_from(
        e,
        crate::discover_rocm_installs().into_iter().next(),
        crate::distro_sdk::detect_distro_sdk(),
        installed_runtime_package_method,
    );
}

/// The probe's decisions over what the host reported, so a test can supply every
/// answer that would otherwise come from the machine running it: the root search,
/// the distribution-SDK search and the runtime-package query.
fn probe_rocm_install_from(
    e: &mut Examination,
    install: Option<RocmInstall>,
    distro_sdk: DistroSdkSearch,
    runtime_package_method: impl FnOnce() -> Option<&'static str>,
) {
    record_package_query_problem(e, distro_sdk.query_problem);
    let distro_sdk = record_install(e, install, distro_sdk.sdk);
    e.distro_sdk_installed = distro_sdk;
    record_install_method(e, distro_sdk, runtime_package_method);
}

/// Says in the examination when the `rpm` question did not get a whole answer.
///
/// A run that ended without answering is a `probe_failures` entry: the SDK reads
/// as absent (`distro_sdk_installed` false, and with no root and no repository
/// marker `rocm_install_method` `none` and no ROCm release in the report) when it
/// may be there, which is what an entry exists to say. It grades the examination
/// `degraded` once an AMD GPU is found ([`Examination::compute_status`]), as the
/// Linux `lspci` and `rocminfo` entries do. A short answer is a note: what `rpm`
/// printed is used, so the host is not known to be misreported.
fn record_package_query_problem(e: &mut Examination, problem: Option<RpmQueryProblem>) {
    match problem {
        Some(RpmQueryProblem::Unanswered(entry)) => e.probe_failures.push(entry),
        Some(RpmQueryProblem::MayBeShort(note)) => e.notes.push(note),
        None => {}
    }
}

/// `apt` or `dnf` when the package manager reports `rocm-hip-runtime` installed.
fn installed_runtime_package_method() -> Option<&'static str> {
    installed_runtime_package_method_with("dpkg", "rpm", MEDIUM)
}

/// [`installed_runtime_package_method`] with the two programs and their limit
/// passed in, so a test runs stand-in programs and a limit it can wait out.
fn installed_runtime_package_method_with(
    dpkg: &str,
    rpm: &str,
    timeout: std::time::Duration,
) -> Option<&'static str> {
    if which(dpkg) {
        let capture = run(dpkg, &["-l", "rocm-hip-runtime"], timeout);
        if capture.succeeded() && capture.stdout.contains("rocm-hip-runtime") {
            return Some("apt");
        }
    }
    if which(rpm) {
        let capture = run(rpm, &["-q", "rocm-hip-runtime"], timeout);
        if capture.succeeded() && capture.stdout.contains("rocm-hip-runtime") {
            return Some("dnf");
        }
    }
    None
}

/// Fills the ROCm root and version, and returns whether the distribution's SDK is
/// installed.
///
/// The distribution's own package lives under `/usr`, where the root search does
/// not look. The same detector backs the human report's summary, so the two cannot
/// disagree about whether an SDK is installed. A root found by path and the
/// package can both be there: the examination describes the root, so a root's own
/// version, read or not, is never replaced by the package's. `rocm_path` stays
/// empty for a package: the SDK has no root of its own to name, and `/usr` as one
/// would make the PATH fix and the library-copy scan treat the whole system as an
/// install.
fn record_install(
    e: &mut Examination,
    install: Option<RocmInstall>,
    distro_sdk: Option<DistroSdk>,
) -> bool {
    let has_root = install.is_some();
    e.rocm_path = install
        .as_ref()
        .map(|install| install.path.to_string_lossy().into_owned())
        .unwrap_or_default();
    e.rocm_version = install
        .and_then(|install| install.version)
        .unwrap_or_default();
    let Some(sdk) = distro_sdk else {
        return false;
    };
    if !has_root && let Some(version) = sdk.version {
        e.rocm_version = version;
    }
    true
}

/// Decides `rocm_install_method`: a driver-repository marker means `repo-native`,
/// checked before any package query, whether or not a distribution's SDK is also
/// installed (see [`install_method_without_a_repo`] for why that is deliberate).
/// Markers are read through `host_path` so a simulated host root decides them.
fn record_install_method(
    e: &mut Examination,
    distro_sdk: bool,
    runtime_package_method: impl FnOnce() -> Option<&'static str>,
) {
    let existing_markers: Vec<&str> = REPO_NATIVE_INSTALL_MARKERS
        .iter()
        .copied()
        .filter(|m| crate::host_path(m).exists())
        .collect();
    if let Some((method, seen)) = repo_native_method_from_markers(&existing_markers) {
        e.rocm_install_method = method.to_owned();
        e.rocm_repos_seen.extend(seen);
    }

    if e.rocm_install_method.is_empty()
        && let Some(method) = runtime_package_method()
    {
        method.clone_into(&mut e.rocm_install_method);
    }
    if e.rocm_install_method.is_empty() {
        e.rocm_install_method =
            install_method_without_a_repo(!e.rocm_path.is_empty(), distro_sdk).to_owned();
    }

    merge_live_repo_paths(e, &REPO_SCAN_DIRS);
}

/// The repo directories `probe_rocm_install` scans for live (non-quarantined)
/// ROCm/AMDGPU repo files, named so a test can assert each family's directory
/// is actually present rather than only being provable by reading real system
/// paths (SLES repo detection via `/etc/zypp/repos.d` is new in this PR).
const REPO_SCAN_DIRS: [&str; 3] = [
    "/etc/apt/sources.list.d",
    "/etc/yum.repos.d",
    "/etc/zypp/repos.d",
];

/// Split out from `probe_rocm_install` so the directory loop itself -- not
/// just `is_live_rocm_repo_file_name` and `live_rocm_repo_paths_in_dir` in
/// isolation -- is driven by a test against real (temp) directories standing
/// in for each family's repo path.
fn merge_live_repo_paths(e: &mut Examination, dirs: &[&str]) {
    for dir in dirs {
        for full in live_rocm_repo_paths_in_dir(dir) {
            if !e.rocm_repos_seen.contains(&full) {
                e.rocm_repos_seen.push(full);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_live_rocm_repo_file_name_skips_quarantined_files() {
        assert!(is_live_rocm_repo_file_name("amdgpu.list"));
        assert!(is_live_rocm_repo_file_name("rocm.repo"));
        assert!(!is_live_rocm_repo_file_name("amdgpu.list.bak"));
        assert!(!is_live_rocm_repo_file_name("amdgpu.list.save"));
        assert!(!is_live_rocm_repo_file_name("amdgpu.list.disabled"));
        assert!(!is_live_rocm_repo_file_name("unrelated.list"));
        // Allowlisted by extension, not just denylisted by quarantine suffix:
        // a stray file that merely mentions "rocm" isn't a repo file.
        assert!(!is_live_rocm_repo_file_name("rocm-notes.txt"));
    }

    #[test]
    fn is_live_rocm_repo_file_name_recognizes_deb822_sources_files() {
        // Newer apt defaults to the deb822 `.sources` format (as opposed to
        // the one-line-style `.list`); fix-7's own `ls | grep` advice has no
        // extension filter and already matches these, so this filter must
        // not be the one place that silently misses them.
        assert!(is_live_rocm_repo_file_name("amdgpu.sources"));
        assert!(!is_live_rocm_repo_file_name("amdgpu.sources.bak"));
    }

    #[test]
    fn live_rocm_repo_paths_in_dir_skips_a_real_bak_file_on_disk() {
        // `is_live_rocm_repo_file_name` above only proves the name filter is
        // correct in isolation; this drives an actual `.bak` file (the kind
        // fix-7/fix-12 quarantine advice produces) through the directory scan
        // `probe_rocm_install` runs, closing the gap where only the live file
        // being listed first would still pass if the `.bak` skip were deleted.
        let dir = tempfile::tempdir().expect("create temp dir");
        std::fs::write(dir.path().join("amdgpu.list"), "deb ...\n").expect("write live repo");
        std::fs::write(dir.path().join("amdgpu.list.bak"), "deb ...\n")
            .expect("write quarantined repo");
        std::fs::write(dir.path().join("unrelated.list"), "deb ...\n").expect("write unrelated");

        // The scan reads through `host_path`; hold the lock so another test's
        // host root cannot re-root it.
        let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seen = live_rocm_repo_paths_in_dir(&dir.path().to_string_lossy());
        seen.sort();

        assert_eq!(seen.len(), 1, "seen: {seen:?}");
        assert!(seen[0].ends_with("amdgpu.list"));
    }

    #[test]
    fn repo_scan_dirs_covers_all_three_package_families() {
        // Mutation-proofs the literal dir list `probe_rocm_install` scans:
        // deleting the `/etc/zypp/repos.d` entry (SLES repo detection, new in
        // this PR) left every existing test green because nothing previously
        // asserted this list's contents directly.
        assert!(REPO_SCAN_DIRS.contains(&"/etc/apt/sources.list.d"));
        assert!(REPO_SCAN_DIRS.contains(&"/etc/yum.repos.d"));
        assert!(REPO_SCAN_DIRS.contains(&"/etc/zypp/repos.d"));
    }

    #[test]
    fn merge_live_repo_paths_scans_every_family_dir_including_zypp() {
        // Drives `probe_rocm_install`'s actual scan loop (not just its two
        // helpers in isolation) across temp directories standing in for all
        // three package families, including the zypp one a mutation run
        // showed was silently unscanned by every pre-existing test.
        let apt_dir = tempfile::tempdir().expect("create apt temp dir");
        let yum_dir = tempfile::tempdir().expect("create yum temp dir");
        let zypp_dir = tempfile::tempdir().expect("create zypp temp dir");
        std::fs::write(apt_dir.path().join("amdgpu.list"), "deb ...\n").expect("write apt repo");
        std::fs::write(yum_dir.path().join("amdgpu.repo"), "[amdgpu]\n").expect("write yum repo");
        std::fs::write(zypp_dir.path().join("amdgpu.repo"), "[amdgpu]\n").expect("write zypp repo");

        let mut e = Examination::default();
        let dirs = [
            apt_dir.path().to_string_lossy().into_owned(),
            yum_dir.path().to_string_lossy().into_owned(),
            zypp_dir.path().to_string_lossy().into_owned(),
        ];
        // The scan reads through `host_path`; hold the lock so another test's
        // host root cannot re-root it.
        let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir_refs: Vec<&str> = dirs.iter().map(String::as_str).collect();
        merge_live_repo_paths(&mut e, &dir_refs);

        assert_eq!(e.rocm_repos_seen.len(), 3, "seen: {:?}", e.rocm_repos_seen);
        assert!(
            e.rocm_repos_seen
                .iter()
                .any(|p| p.starts_with(dirs[0].as_str()))
        );
        assert!(
            e.rocm_repos_seen
                .iter()
                .any(|p| p.starts_with(dirs[1].as_str()))
        );
        assert!(
            e.rocm_repos_seen
                .iter()
                .any(|p| p.starts_with(dirs[2].as_str()))
        );
    }

    /// `probe_rocm_install` must scan every family's repo directory: narrowing
    /// its call to fewer of `REPO_SCAN_DIRS` leaves the constant and
    /// `merge_live_repo_paths` tests green, so this drives the probe itself
    /// against a simulated host root with a repo file in each directory.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_rocm_install_scans_every_repo_family_directory() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        for (dir, file) in [
            ("etc/apt/sources.list.d", "amdgpu.list"),
            ("etc/yum.repos.d", "amdgpu.repo"),
            ("etc/zypp/repos.d", "amdgpu.repo"),
        ] {
            std::fs::create_dir_all(root.path().join(dir)).expect("create repo dir");
            std::fs::write(root.path().join(dir).join(file), "x\n").expect("write repo file");
        }
        let mut e = Examination::default();
        {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
            probe_rocm_install(&mut e);
        }
        for want in [
            "/etc/apt/sources.list.d/amdgpu.list",
            "/etc/yum.repos.d/amdgpu.repo",
            "/etc/zypp/repos.d/amdgpu.repo",
        ] {
            assert!(
                e.rocm_repos_seen.iter().any(|p| p == want),
                "missing {want}: {:?}",
                e.rocm_repos_seen
            );
        }
    }

    #[test]
    fn install_method_names_where_an_sdk_without_a_repo_came_from() {
        assert_eq!(
            install_method_without_a_repo(true, false),
            "runfile-or-tarball"
        );
        // A root on disk is the installer's, whatever else is installed.
        assert_eq!(
            install_method_without_a_repo(true, true),
            "runfile-or-tarball"
        );
        assert_eq!(install_method_without_a_repo(false, true), "distro-package");
        assert_eq!(install_method_without_a_repo(false, false), "none");
    }

    fn package(version: Option<&str>) -> DistroSdk {
        DistroSdk {
            package_manager: "dpkg".to_owned(),
            package: "librocm-core1".to_owned(),
            version: version.map(str::to_owned),
        }
    }

    #[test]
    fn a_root_found_by_path_keeps_its_own_version_beside_a_package() {
        let mut e = Examination::default();
        let root = RocmInstall {
            path: "/opt/rocm-7.2.0".into(),
            version: None,
        };

        let distro = record_install(&mut e, Some(root), Some(package(Some("7.1.0"))));

        assert!(distro, "the package is there beside the root");
        assert_eq!(e.rocm_path, "/opt/rocm-7.2.0");
        assert_eq!(e.rocm_version, "", "the package's version is not its own");

        let mut e = Examination::default();
        let root = RocmInstall {
            path: "/opt/rocm-7.2.0".into(),
            version: Some("7.2.0".to_owned()),
        };
        record_install(&mut e, Some(root), Some(package(Some("7.1.0"))));
        assert_eq!(e.rocm_version, "7.2.0");
    }

    #[test]
    fn a_package_with_an_unreadable_version_is_still_recorded_as_installed() {
        let mut e = Examination::default();

        probe_rocm_install_from(&mut e, None, found(package(None)), || None);

        assert!(e.distro_sdk_installed);
        assert_eq!(e.rocm_version, "");
        assert_eq!(e.rocm_path, "");

        let mut e = Examination::default();
        probe_rocm_install_from(&mut e, None, DistroSdkSearch::default(), || None);
        assert!(!e.distro_sdk_installed);
    }

    fn found(sdk: DistroSdk) -> DistroSdkSearch {
        DistroSdkSearch {
            sdk: Some(sdk),
            query_problem: None,
        }
    }

    /// A Linux host with an AMD GPU, which is where a `probe_failures` entry
    /// changes the status.
    fn linux_host_with_an_amd_gpu() -> Examination {
        Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: true,
            ..Examination::default()
        }
    }

    const TIMED_OUT: &str =
        "rpm timed out after 8 s; the distribution's ROCm Core package could not be checked";
    const MAY_BE_SHORT: &str = "rpm output may be incomplete (output was still arriving when the wait ended); the answer about the distribution's ROCm Core package may be incomplete";

    /// The rows of the package-query state matrix as the examination records
    /// them. Timed out: an entry, because the SDK reads as absent and may not be,
    /// so an AMD host is `degraded`.
    #[test]
    fn a_package_query_that_did_not_answer_is_a_failure_and_degrades_an_amd_host() {
        let mut e = linux_host_with_an_amd_gpu();
        let search = DistroSdkSearch {
            sdk: None,
            query_problem: Some(RpmQueryProblem::Unanswered(TIMED_OUT.to_owned())),
        };

        probe_rocm_install_from(&mut e, None, search, || None);

        assert_eq!(e.probe_failures, [TIMED_OUT]);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert!(!e.distro_sdk_installed);
        assert_eq!(e.compute_status(), "degraded");
    }

    /// Short: a note, because what `rpm` printed is used and the host is not
    /// known to be misreported, so the status stays `ok`.
    #[test]
    fn a_package_query_that_may_be_short_is_a_note_and_leaves_the_status_alone() {
        let mut e = linux_host_with_an_amd_gpu();
        let search = DistroSdkSearch {
            sdk: Some(package(Some("7.1.1"))),
            query_problem: Some(RpmQueryProblem::MayBeShort(MAY_BE_SHORT.to_owned())),
        };

        probe_rocm_install_from(&mut e, None, search, || None);

        assert_eq!(e.notes, [MAY_BE_SHORT]);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
        assert!(e.distro_sdk_installed, "the package it printed is used");
        assert_eq!(e.compute_status(), "ok");
    }

    /// Not installed (no `rpm`, or a package it does not have): nothing is said.
    #[test]
    fn a_package_query_with_no_problem_records_nothing() {
        let mut e = linux_host_with_an_amd_gpu();

        probe_rocm_install_from(&mut e, None, DistroSdkSearch::default(), || None);

        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert_eq!(e.compute_status(), "ok");
    }

    #[test]
    fn a_package_alone_fills_the_version_and_no_root() {
        let mut e = Examination::default();

        let distro = record_install(&mut e, None, Some(package(Some("7.1.0"))));

        assert!(distro);
        assert_eq!(e.rocm_path, "");
        assert_eq!(e.rocm_version, "7.1.0");
    }

    /// What the probe records for a simulated host root whose dpkg record holds the
    /// distribution's SDK (or not) and which has an AMD driver repository file (or
    /// not). The root search, the rpm query and the runtime-package query are answered here, so the
    /// machine running the test cannot change the outcome.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    fn probe_simulated_host(distro_package: bool, amd_repository: bool) -> Examination {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        if distro_package {
            std::fs::create_dir_all(root.path().join("var/lib/dpkg")).expect("create dpkg dir");
            std::fs::write(
                root.path().join("var/lib/dpkg/status"),
                "Package: librocm-core1\nStatus: install ok installed\nVersion: 7.1.0-0ubuntu1\n\n",
            )
            .expect("write dpkg status");
        }
        if amd_repository {
            let apt = root.path().join("etc/apt/sources.list.d");
            std::fs::create_dir_all(&apt).expect("create apt dir");
            std::fs::write(apt.join("amdgpu.list"), "deb https://repo.amd.com/\n")
                .expect("write the AMD driver repository");
        }
        let mut e = Examination::default();
        let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
        // No rpm database either: a runner's own `rocm-core` is not the simulated
        // host's.
        let sdk = crate::distro_sdk::detect_distro_sdk_with(crate::distro_sdk::RpmAnswer::default);
        probe_rocm_install_from(&mut e, None, sdk, || None);
        e
    }

    /// The distribution's SDK reaches the examination `rocm diagnose` reads: its
    /// version fills `rocm_version` and `rocm_path` stays empty because the SDK has
    /// no root of its own. With no AMD repository on the host the install method is
    /// the distribution's own, which fix-12 does not read as a repo-native install.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_rocm_install_labels_a_distribution_sdk_with_no_repository_distro_package() {
        let e = probe_simulated_host(true, false);

        assert_eq!(e.rocm_version, "7.1.0");
        assert_eq!(e.rocm_path, "");
        assert_eq!(e.rocm_install_method, DISTRO_PACKAGE_METHOD);
        assert!(e.distro_sdk_installed);
        assert!(e.rocm_repos_seen.is_empty(), "{:?}", e.rocm_repos_seen);
    }

    /// The deliberate choice: a distribution's SDK beside an AMD repository marker
    /// is still detected (version recorded, repository seen) and the install method
    /// is `repo-native`, the label the marker gave before distribution SDKs were
    /// detected, so fix-12 behaves on this host exactly as it always did.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn a_distribution_sdk_beside_an_amd_repository_is_detected_and_labelled_repo_native() {
        let e = probe_simulated_host(true, true);

        assert_eq!(e.rocm_version, "7.1.0");
        assert_eq!(e.rocm_path, "");
        assert!(
            e.distro_sdk_installed,
            "the package is recorded beside the marker that labels the host repo-native"
        );
        assert!(
            e.rocm_repos_seen.iter().any(|p| p.ends_with("amdgpu.list")),
            "the simulated host's repository was read: {:?}",
            e.rocm_repos_seen
        );
        assert_eq!(e.rocm_install_method, "repo-native");
    }

    /// The marker check reads the simulated host root, so a driver repository
    /// file there decides the install method with no distribution package too.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_rocm_install_reads_the_simulated_hosts_repository_for_the_method() {
        let e = probe_simulated_host(false, true);

        assert_eq!(e.rocm_install_method, "repo-native");
        // The simulated host has no ROCm Core package, whatever the runner's own
        // package database holds.
        assert_eq!(e.rocm_version, "");
        assert!(!e.distro_sdk_installed);
    }

    #[test]
    fn merge_live_repo_paths_does_not_duplicate_an_already_seen_path() {
        let dir = tempfile::tempdir().expect("create temp dir");
        std::fs::write(dir.path().join("amdgpu.repo"), "[amdgpu]\n").expect("write repo");
        let dir_str = dir.path().to_string_lossy().into_owned();

        let mut e = Examination::default();
        // `join`, not a hardcoded `/`: the scan records `entry.path()`, which
        // uses the platform separator.
        e.rocm_repos_seen.push(
            dir.path()
                .join("amdgpu.repo")
                .to_string_lossy()
                .into_owned(),
        );
        // The scan reads through `host_path`; hold the lock so another test's
        // host root cannot re-root it.
        let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        merge_live_repo_paths(&mut e, &[dir_str.as_str()]);

        assert_eq!(
            e.rocm_repos_seen.len(),
            1,
            "an already-recorded path must not be duplicated: {:?}",
            e.rocm_repos_seen
        );
    }

    #[test]
    fn no_markers_present_yields_no_repo_native_method() {
        assert!(repo_native_method_from_markers(&[]).is_none());
    }

    #[test]
    fn every_declared_marker_individually_maps_to_repo_native() {
        for marker in REPO_NATIVE_INSTALL_MARKERS {
            let (method, seen) =
                repo_native_method_from_markers(&[marker]).expect("marker should match");
            assert_eq!(method, "repo-native");
            assert_eq!(seen, vec![(*marker).to_owned()]);
        }
    }

    #[test]
    fn multiple_markers_all_recorded_in_declaration_order() {
        // Passed in reverse of REPO_NATIVE_INSTALL_MARKERS' declared order to
        // confirm the output order tracks the constant, not the input.
        let existing = [
            "/etc/zypp/repos.d/amdgpu.repo",
            "/etc/apt/sources.list.d/amdgpu.list",
        ];
        let (method, seen) = repo_native_method_from_markers(&existing).expect("some");
        assert_eq!(method, "repo-native");
        assert_eq!(
            seen,
            vec![
                "/etc/apt/sources.list.d/amdgpu.list".to_owned(),
                "/etc/zypp/repos.d/amdgpu.repo".to_owned(),
            ]
        );
    }

    #[test]
    fn unrelated_paths_do_not_match_any_marker() {
        assert!(
            repo_native_method_from_markers(&["/etc/apt/sources.list.d/some-other.list"]).is_none()
        );
    }
}

/// What the runtime-package query makes of each way `dpkg -l` and `rpm -q` can
/// end, run through the real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod runtime_package_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in as plant};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(1);
    const DPKG_ROW: &str = "ii  rocm-hip-runtime  7.1.1-1  amd64  ROCm HIP runtime";
    const RPM_ROW: &str = "rocm-hip-runtime-7.1.1-1.x86_64";

    /// What `dpkg` ending as `ending` having printed `text` gives, with no `rpm`.
    fn through_dpkg(ending: &Ending, text: &str) -> Option<&'static str> {
        let (_dpkg_dir, dpkg) = plant(ending, text);
        let (_rpm_dir, rpm) = plant(&Ending::Missing, "");
        installed_runtime_package_method_with(&dpkg, &rpm, LIMIT)
    }

    /// What `rpm` ending as `ending` having printed `text` gives, with no `dpkg`.
    fn through_rpm(ending: &Ending, text: &str) -> Option<&'static str> {
        let (_dpkg_dir, dpkg) = plant(&Ending::Missing, "");
        let (_rpm_dir, rpm) = plant(ending, text);
        installed_runtime_package_method_with(&dpkg, &rpm, LIMIT)
    }

    #[test]
    fn neither_package_manager_being_there_reads_as_not_installed_through_a_package() {
        let (_dpkg_dir, dpkg) = plant(&Ending::Missing, "");
        let (_rpm_dir, rpm) = plant(&Ending::Missing, "");
        assert_eq!(
            installed_runtime_package_method_with(&dpkg, &rpm, LIMIT),
            None
        );
    }

    #[test]
    fn a_package_manager_that_lists_the_package_gives_its_method() {
        assert_eq!(
            through_dpkg(&Ending::PrintsThenExits(0), DPKG_ROW),
            Some("apt")
        );
        assert_eq!(
            through_rpm(&Ending::PrintsThenExits(0), RPM_ROW),
            Some("dnf")
        );
    }

    #[test]
    fn a_package_manager_that_does_not_have_the_package_reads_as_not_installed() {
        // `rpm -q` of an absent package prints this and exits 1; `dpkg -l` of one
        // it has never heard of exits 1 too.
        assert_eq!(
            through_rpm(
                &Ending::PrintsThenExits(1),
                "package rocm-hip-runtime is not installed"
            ),
            None
        );
        assert_eq!(through_dpkg(&Ending::PrintsThenExits(1), ""), None);
        assert_eq!(through_dpkg(&Ending::PrintsThenExits(3), DPKG_ROW), None);
    }

    /// The untrue row: a package manager that never answered reads the same as one
    /// that has no such package.
    #[test]
    fn a_package_manager_that_times_out_reads_as_not_installed() {
        assert_eq!(through_dpkg(&Ending::PrintsThenHangs, DPKG_ROW), None);
        assert_eq!(through_rpm(&Ending::PrintsThenHangs, RPM_ROW), None);
    }

    #[test]
    fn a_package_manager_killed_by_a_signal_reads_as_not_installed() {
        assert_eq!(through_dpkg(&Ending::Killed, DPKG_ROW), None);
    }

    #[test]
    fn a_package_manager_that_exits_zero_with_a_writer_left_behind_gives_what_arrived() {
        assert_eq!(
            through_dpkg(&Ending::PrintsThenExitsLeavingAWriter, DPKG_ROW),
            Some("apt")
        );
        // Nothing of the row arrived: not installed, with nothing said.
        assert_eq!(
            through_dpkg(&Ending::PrintsThenExitsLeavingAWriter, ""),
            None
        );
    }

    /// `dpkg` is asked first and `rpm` only when it did not find the package, so a
    /// hung `dpkg` does not stop an `rpm` that has it from answering.
    #[test]
    fn rpm_is_asked_after_a_dpkg_that_did_not_find_the_package() {
        let (_dpkg_dir, dpkg) = plant(&Ending::PrintsThenHangs, DPKG_ROW);
        let (_rpm_dir, rpm) = plant(&Ending::PrintsThenExits(0), RPM_ROW);
        assert_eq!(
            installed_runtime_package_method_with(&dpkg, &rpm, LIMIT),
            Some("dnf")
        );
    }
}
