// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A ROCm Core SDK installed from the distribution's own packages ("in-box").
//!
//! The unmanaged-install search in [`crate::rocm_install`] walks `/opt/rocm` and
//! `/opt/rocm-X.Y`, the layout AMD's installers write. A distribution packages ROCm
//! under `/usr` instead, so that search finds nothing there. What the distribution
//! does leave is a package record, and that is read here: Debian and Ubuntu keep
//! it in the text file `/var/lib/dpkg/status`; Fedora and RHEL keep it in an rpm
//! database that only `rpm` reads.
//!
//! The package that stands for the SDK is the one whose version *is* the ROCm
//! release: `librocm-core1` on Debian and Ubuntu, `rocm-core` on Fedora and on
//! RHEL (through EPEL). It is the library that "provides methods to get information
//! about installed ROCm", so it is present whenever the SDK is. Debian ships it only
//! in `experimental`, and Ubuntu 26.04 carries ROCm 7.1; a distribution release
//! that has no ROCm Core package has no in-box SDK to find.
//!
//! AMD's own repositories publish a package named `rocm-core` as well, so the
//! name alone does not say whose it is. A host with an AMD repository configured,
//! or with a ROCm root the `/opt` search found, has AMD's package: that is an
//! install the other reports already describe, not the distribution's.
//!
//! One detector, read by both `rocm examine` (the summary and the examination) and
//! the examination `rocm diagnose` reasons over, so the two cannot disagree about
//! whether an SDK is there. It only reports; nothing here installs or changes a
//! package.

use crate::probe_exec::{MEDIUM, run, which};
use serde::{Deserialize, Serialize};

/// The dpkg database: one stanza per package, blank-line separated.
const DPKG_STATUS: &str = "/var/lib/dpkg/status";

/// The ROCm Core library package of Debian and Ubuntu.
const DPKG_ROCM_CORE: &str = "librocm-core1";

/// The ROCm Core package of Fedora and EPEL.
const RPM_ROCM_CORE: &str = "rocm-core";

/// `rpm -q` format that prints the name and version of each package on a line.
const RPM_QUERY_FORMAT: &str = "%{NAME} %{VERSION}\\n";

/// AMD repository files: `amdgpu.list` / `amdgpu.repo` are written by rocm-cli's
/// own repo-native install flow; `rocm.list` / `radeon.list` / `rocm.repo` are
/// names from AMD's documented manual/legacy setup steps that rocm-cli itself
/// never creates. Either kind marks a package-manager-repo-managed ROCm.
pub(crate) const REPO_NATIVE_INSTALL_MARKERS: &[&str] = &[
    "/etc/apt/sources.list.d/amdgpu.list",
    "/etc/apt/sources.list.d/rocm.list",
    "/etc/apt/sources.list.d/radeon.list",
    "/etc/yum.repos.d/amdgpu.repo",
    "/etc/yum.repos.d/rocm.repo",
    "/etc/zypp/repos.d/amdgpu.repo",
    "/etc/zypp/repos.d/rocm.repo",
];

/// `rocm_install_method` of a host whose SDK is the distribution's package.
pub(crate) const DISTRO_PACKAGE_METHOD: &str = "distro-package";

/// A ROCm Core SDK a distribution installed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistroSdk {
    /// The package manager whose record named it: `dpkg` or `rpm`.
    pub package_manager: String,
    /// The package that names the SDK.
    pub package: String,
    /// The ROCm release the package's version carries, e.g. `7.1.0`. `None` when
    /// the package is installed but its version does not read as one.
    pub version: Option<String>,
}

impl DistroSdk {
    /// `<version> (<package> via <package manager>)`, the form the report prints.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "{} ({} via {})",
            self.version.as_deref().unwrap_or("<unknown>"),
            self.package,
            self.package_manager
        )
    }
}

/// The distribution's ROCm Core SDK, unless the package is AMD's.
///
/// `has_path_install` is whether the `/opt` search found a ROCm root. A package
/// beside a root, or beside a configured AMD repository, is read as AMD's own, so
/// it is never reported as a second, distribution install of the same SDK.
pub(crate) fn detect_unclaimed_distro_sdk(has_path_install: bool) -> Option<DistroSdk> {
    let amd_repo = REPO_NATIVE_INSTALL_MARKERS
        .iter()
        .any(|marker| std::path::Path::new(marker).exists());
    unclaimed(has_path_install, amd_repo, detect_distro_sdk)
}

/// [`detect_unclaimed_distro_sdk`] given what it observed, so the rule can be
/// tested without a host that has an AMD repository. `detect` is not called
/// when AMD's package is the likelier owner, so `rpm` is not asked either.
fn unclaimed(
    has_path_install: bool,
    amd_repo: bool,
    detect: impl FnOnce() -> Option<DistroSdk>,
) -> Option<DistroSdk> {
    if has_path_install || amd_repo {
        None
    } else {
        detect()
    }
}

/// The ROCm Core SDK this host's distribution installed, if any.
///
/// The dpkg record is read through [`crate::host_path`], so a simulated host root
/// carries it; `rpm` is asked, because its database is not a file to read. Debian
/// family first: a host with both has `rpm` only as a tool, and `dpkg` is its
/// package manager.
pub(crate) fn detect_distro_sdk() -> Option<DistroSdk> {
    if let Ok(status) = std::fs::read_to_string(crate::host_path(DPKG_STATUS))
        && let Some(sdk) = from_dpkg_status(&status)
    {
        return Some(sdk);
    }
    if which("rpm") {
        let (rc, out, _) = run(
            "rpm",
            &["-q", "--qf", RPM_QUERY_FORMAT, RPM_ROCM_CORE],
            MEDIUM,
        );
        if rc == 0 {
            return from_rpm_query(&out);
        }
    }
    None
}

/// The SDK named by the text of a dpkg `status` file.
fn from_dpkg_status(status: &str) -> Option<DistroSdk> {
    status.split("\n\n").find_map(|stanza| {
        let field = |name: &str| {
            stanza
                .lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))
                .map(str::trim)
        };
        // `install ok installed`; `deinstall ok installed` is still on disk, while
        // `install ok config-files` and `... not-installed` are not.
        let installed = field("Status")?.split_whitespace().last() == Some("installed");
        (field("Package")? == DPKG_ROCM_CORE && installed).then(|| DistroSdk {
            package_manager: "dpkg".to_owned(),
            package: DPKG_ROCM_CORE.to_owned(),
            version: field("Version").and_then(rocm_release_of_package_version),
        })
    })
}

/// The SDK named by `rpm -q --qf '%{NAME} %{VERSION}\n'` output.
fn from_rpm_query(output: &str) -> Option<DistroSdk> {
    output.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        (parts.next()? == RPM_ROCM_CORE).then(|| DistroSdk {
            package_manager: "rpm".to_owned(),
            package: RPM_ROCM_CORE.to_owned(),
            version: parts.next().and_then(rocm_release_of_package_version),
        })
    })
}

/// The ROCm release a package version carries: its upstream part, without a
/// Debian epoch (`1:`), the packaging revision (`-0ubuntu1`, `-1~exp1`) or a
/// suffix such as `+dfsg`. `7.1.0-0ubuntu1` is `7.1.0`.
fn rocm_release_of_package_version(version: &str) -> Option<String> {
    let version = version.trim();
    let version = version
        .split_once(':')
        .filter(|(epoch, _)| epoch.chars().all(|c| c.is_ascii_digit()))
        .map_or(version, |(_, rest)| rest);
    let release: String = version
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let release = release.trim_matches('.');
    release.contains('.').then(|| release.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dpkg stanza for an installed package.
    fn stanza(package: &str, status: &str, version: &str) -> String {
        format!(
            "Package: {package}\nStatus: {status}\nPriority: optional\nArchitecture: amd64\n\
             Version: {version}\nDescription: a package\n there is more\n\n"
        )
    }

    #[test]
    fn dpkg_record_of_the_rocm_core_library_is_the_sdk() {
        let status = format!(
            "{}{}{}",
            stanza("coreutils", "install ok installed", "9.4-3ubuntu6"),
            stanza("librocm-core1", "install ok installed", "7.1.0-0ubuntu1"),
            stanza("librocm-core-dev", "install ok installed", "7.1.0-0ubuntu1"),
        );
        assert_eq!(
            from_dpkg_status(&status),
            Some(DistroSdk {
                package_manager: "dpkg".to_owned(),
                package: "librocm-core1".to_owned(),
                version: Some("7.1.0".to_owned()),
            })
        );
    }

    #[test]
    fn dpkg_record_without_the_rocm_core_library_names_no_sdk() {
        // The development package, its debug symbols and a similarly named
        // library are not the SDK.
        let status = format!(
            "{}{}{}",
            stanza("librocm-core-dev", "install ok installed", "7.1.0-0ubuntu1"),
            stanza(
                "librocm-core1-dbgsym",
                "install ok installed",
                "7.1.0-0ubuntu1"
            ),
            stanza("librocm-smi64-7", "install ok installed", "7.1.1-0ubuntu1"),
        );
        assert_eq!(from_dpkg_status(&status), None);
        assert_eq!(from_dpkg_status(""), None);
    }

    #[test]
    fn dpkg_record_of_a_removed_package_names_no_sdk() {
        for status in ["deinstall ok config-files", "install ok not-installed"] {
            let record = stanza("librocm-core1", status, "7.1.0-0ubuntu1");
            assert_eq!(from_dpkg_status(&record), None, "{status}");
        }
        // Marked for removal but still on disk: still installed.
        let record = stanza("librocm-core1", "deinstall ok installed", "7.1.0-0ubuntu1");
        assert!(from_dpkg_status(&record).is_some());
    }

    #[test]
    fn dpkg_record_is_found_in_the_last_stanza_with_no_trailing_blank_line() {
        let status = format!(
            "{}Package: librocm-core1\nStatus: install ok installed\nVersion: 7.2.4-1~exp1",
            stanza("coreutils", "install ok installed", "9.4-3ubuntu6"),
        );
        assert_eq!(
            from_dpkg_status(&status).and_then(|sdk| sdk.version),
            Some("7.2.4".to_owned())
        );
    }

    #[test]
    fn rpm_query_answer_is_the_sdk() {
        assert_eq!(
            from_rpm_query("rocm-core 7.1.1\n"),
            Some(DistroSdk {
                package_manager: "rpm".to_owned(),
                package: "rocm-core".to_owned(),
                version: Some("7.1.1".to_owned()),
            })
        );
    }

    #[test]
    fn rpm_query_that_names_another_package_or_none_is_no_sdk() {
        assert_eq!(from_rpm_query("rocm-core-devel 7.1.1\n"), None);
        assert_eq!(from_rpm_query("package rocm-core is not installed\n"), None);
        assert_eq!(from_rpm_query(""), None);
    }

    #[test]
    fn the_rocm_release_is_the_upstream_part_of_the_package_version() {
        for (package_version, release) in [
            ("7.1.0-0ubuntu1", Some("7.1.0")),
            ("7.2.4-1~exp1", Some("7.2.4")),
            ("1:7.1.0+dfsg-2", Some("7.1.0")),
            ("7.1.0.70100-38~24.04", Some("7.1.0.70100")),
            ("7.2.2", Some("7.2.2")),
            (" 6.4.3 ", Some("6.4.3")),
            // Not a release: a lone number, or text.
            ("7", None),
            ("garbage", None),
            ("", None),
        ] {
            assert_eq!(
                rocm_release_of_package_version(package_version).as_deref(),
                release,
                "{package_version:?}"
            );
        }
    }

    #[test]
    fn an_installed_package_with_an_unreadable_version_is_still_the_sdk() {
        let status = stanza("librocm-core1", "install ok installed", "garbage");
        assert_eq!(from_dpkg_status(&status).map(|sdk| sdk.version), Some(None));
    }

    #[test]
    fn a_package_beside_a_root_or_an_amd_repository_is_not_the_distributions() {
        let found = || Some(from_rpm_query("rocm-core 7.1.1\n").expect("sdk"));
        assert!(unclaimed(false, false, found).is_some());
        assert_eq!(unclaimed(true, false, found), None, "path install");
        assert_eq!(unclaimed(false, true, found), None, "AMD repository");
        assert_eq!(unclaimed(true, true, found), None);
        // Not asked at all, so `rpm` is not run for a host that is AMD's.
        assert_eq!(
            unclaimed(true, false, || panic!("detector must not run")),
            None
        );
    }

    #[test]
    fn describe_names_the_version_package_and_manager() {
        let sdk = from_rpm_query("rocm-core 7.1.1\n").expect("sdk");
        assert_eq!(sdk.describe(), "7.1.1 (rocm-core via rpm)");
    }

    /// The detector reads the dpkg record under a simulated host root, not the
    /// machine's own: dropping `host_path` from the read leaves every pure test
    /// above green, so this drives `detect_distro_sdk` itself.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn detect_reads_the_dpkg_record_under_the_simulated_host_root() {
        use crate::hardware_root::{HOST_ROOT_TEST_LOCK, TEST_HOST_ROOT_ENV};
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        std::fs::create_dir_all(root.path().join("var/lib/dpkg")).expect("create dpkg dir");
        std::fs::write(
            root.path().join("var/lib/dpkg/status"),
            stanza("librocm-core1", "install ok installed", "7.1.0-0ubuntu1"),
        )
        .expect("write dpkg status");

        let _guard = HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
        let sdk = detect_distro_sdk().expect("the simulated host's SDK");

        assert_eq!(sdk.package, "librocm-core1");
        assert_eq!(sdk.version.as_deref(), Some("7.1.0"));
    }
}
