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
//! AMD's own repositories publish a package named `rocm-core` as well, so on an
//! rpm host the name alone does not say whose it is, and the package's own vendor
//! settles it: one whose vendor is AMD is AMD's install, which the other reports
//! already describe, and is not the distribution's. On a Debian host the name
//! does say: AMD's package is `rocm-core`, the distribution's is `librocm-core1`,
//! so the latter is always the distribution's. Neither a configured AMD
//! repository nor a ROCm root under `/opt` is a reason to doubt it: a machine can
//! have the distribution's SDK beside either, and both are reported.
//!
//! One detector, read by `rocm examine` (the summary and the examination), by the
//! examination `rocm diagnose` reasons over, and by `rocm version`, so they cannot
//! disagree about whether an SDK is there. It only reports; nothing here installs or changes a
//! package.

use crate::probe_exec::{MEDIUM, run, which};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// The dpkg database: one stanza per package, blank-line separated.
const DPKG_STATUS: &str = "/var/lib/dpkg/status";

/// The ROCm Core library package of Debian and Ubuntu.
const DPKG_ROCM_CORE: &str = "librocm-core1";

/// The ROCm Core package of Fedora and EPEL.
const RPM_ROCM_CORE: &str = "rocm-core";

/// `rpm -q` format that prints the name, version and vendor of each package on a
/// line. The vendor is last because it may hold spaces.
const RPM_QUERY_FORMAT: &str = "%{NAME} %{VERSION} %{VENDOR}\\n";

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

/// The ROCm Core SDK this host's distribution installed, if any.
///
/// The dpkg record is read through [`crate::host_path`], so a simulated host root
/// carries it; `rpm` is asked, because its database is not a file to read, and it
/// names the package's vendor, so AMD's own `rocm-core` is not taken for the
/// distribution's. Debian family first: a host with both has `rpm` only as a
/// tool, and `dpkg` is its package manager.
pub(crate) fn detect_distro_sdk() -> Option<DistroSdk> {
    detect_distro_sdk_on(cfg!(target_os = "linux"), query_rpm)
}

/// [`detect_distro_sdk`] with the platform and the `rpm` answer supplied. WSL runs
/// the Linux build; anywhere else a package record, or an `rpm` from Cygwin or
/// MSYS, is not a distribution's ROCm.
pub(crate) fn detect_distro_sdk_on(
    is_linux: bool,
    rpm_query: impl FnOnce() -> Option<String>,
) -> Option<DistroSdk> {
    if !is_linux {
        return None;
    }
    detect_distro_sdk_with(rpm_query)
}

/// [`detect_distro_sdk`] with the `rpm` answer supplied, so a test can say what the
/// host's rpm database holds instead of asking the machine running it.
pub(crate) fn detect_distro_sdk_with(
    rpm_query: impl FnOnce() -> Option<String>,
) -> Option<DistroSdk> {
    if let Ok(status) = std::fs::read_to_string(crate::host_path(DPKG_STATUS))
        && let Some(sdk) = from_dpkg_status(&status)
    {
        return Some(sdk);
    }
    from_rpm_query(&rpm_query()?)
}

/// What `rpm` prints for the ROCm Core package, or `None` where there is no `rpm`
/// or it does not have the package.
fn query_rpm() -> Option<String> {
    query_rpm_with("rpm", MEDIUM)
}

/// [`query_rpm`] with the program and its limit passed in, so a test runs a
/// stand-in program and a limit it can wait out.
fn query_rpm_with(program: &str, timeout: Duration) -> Option<String> {
    if !which(program) {
        return None;
    }
    let capture = run(
        program,
        &["-q", "--qf", RPM_QUERY_FORMAT, RPM_ROCM_CORE],
        timeout,
    );
    capture.succeeded().then_some(capture.stdout)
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

/// The SDK named by `rpm -q --qf '%{NAME} %{VERSION} %{VENDOR}\n'` output, unless
/// the package's vendor is AMD: that package is AMD's install, not the
/// distribution's. A vendor that is empty or not recognised is taken for the
/// distribution's too; narrowing that is a follow-up, not decided here.
fn from_rpm_query(output: &str) -> Option<DistroSdk> {
    output.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        if parts.next()? != RPM_ROCM_CORE {
            return None;
        }
        let version = parts.next();
        let vendor = parts.collect::<Vec<_>>().join(" ");
        (!vendor_is_amd(&vendor)).then(|| DistroSdk {
            package_manager: "rpm".to_owned(),
            package: RPM_ROCM_CORE.to_owned(),
            version: version.and_then(rocm_release_of_package_version),
        })
    })
}

/// Whether an rpm vendor names AMD: `Advanced Micro Devices, Inc.`, or `AMD` as a
/// word of its own. `Fedora Project`, `(none)` and an empty vendor are not AMD,
/// and neither is `Amdahl`.
fn vendor_is_amd(vendor: &str) -> bool {
    let vendor = vendor.to_ascii_lowercase();
    vendor.contains("advanced micro devices")
        || vendor
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|word| word == "amd")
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
    crate::rocm_install::leading_release(version)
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
            from_rpm_query("rocm-core 7.1.1 Fedora Project\n"),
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
    fn an_rpm_package_whose_vendor_is_amd_is_not_the_distributions() {
        for vendor in [
            "Advanced Micro Devices, Inc.",
            "advanced micro devices",
            "AMD",
            "AMD ROCm",
            "ROCm by AMD, Inc.",
        ] {
            assert_eq!(
                from_rpm_query(&format!("rocm-core 7.1.1 {vendor}\n")),
                None,
                "{vendor}"
            );
        }
    }

    #[test]
    fn an_rpm_package_from_a_distribution_vendor_is_the_distributions() {
        for vendor in [
            "Fedora Project",
            "Red Hat, Inc.",
            "(none)",
            "",
            "Amdahl Corp",
        ] {
            let sdk = from_rpm_query(&format!("rocm-core 7.1.1 {vendor}\n"))
                .unwrap_or_else(|| panic!("{vendor:?} is not AMD"));
            assert_eq!(sdk.version.as_deref(), Some("7.1.1"), "{vendor:?}");
        }
    }

    #[test]
    fn describe_names_the_version_package_and_manager() {
        let sdk = from_rpm_query("rocm-core 7.1.1 Fedora Project\n").expect("sdk");
        assert_eq!(sdk.describe(), "7.1.1 (rocm-core via rpm)");
    }

    /// With no dpkg record the detector falls to the rpm answer, and only that
    /// answer: the machine running the test is never asked.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn detect_takes_the_rpm_answer_it_is_given_when_dpkg_names_no_sdk() {
        use crate::hardware_root::{HOST_ROOT_TEST_LOCK, TEST_HOST_ROOT_ENV};
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        let _guard = HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());

        let sdk = detect_distro_sdk_with(|| Some("rocm-core 7.1.1 Fedora Project\n".to_owned()))
            .expect("the rpm answer's SDK");
        assert_eq!(sdk.package_manager, "rpm");
        assert_eq!(sdk.version.as_deref(), Some("7.1.1"));
        assert_eq!(detect_distro_sdk_with(|| None), None);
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

    /// Off Linux nothing is reported even with a dpkg record under the host root
    /// and an rpm answer both present; on Linux the same fixtures are found.
    /// Removing the gate turns the `false` arm into `Some`.
    #[cfg(feature = "e2e-test-hooks")]
    #[test]
    fn nothing_is_reported_off_linux_whatever_the_host_holds() {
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
        let rpm = || Some("rocm-core 7.1.1 Fedora Project\n".to_owned());

        assert_eq!(detect_distro_sdk_on(false, rpm), None);
        assert!(detect_distro_sdk_on(true, rpm).is_some());
    }
}

/// What the `rpm` query makes of each way its program can end, run through the
/// real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod rpm_query_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in as plant};

    const ANSWER: &str = "rocm-core 7.1.1 Fedora Project";
    const LIMIT: Duration = Duration::from_secs(1);

    fn query(ending: &Ending, text: &str) -> Option<String> {
        let (_dir, program) = plant(ending, text);
        query_rpm_with(&program, LIMIT)
    }

    #[test]
    fn an_rpm_that_is_not_installed_answers_nothing() {
        assert_eq!(query(&Ending::Missing, ""), None);
    }

    #[test]
    fn a_package_rpm_does_not_have_answers_nothing() {
        // `rpm -q` of a package that is absent prints this and exits 1.
        let text = "package rocm-core is not installed";
        assert_eq!(query(&Ending::PrintsThenExits(1), text), None);
    }

    #[test]
    fn an_rpm_that_exits_non_zero_answers_nothing() {
        assert_eq!(query(&Ending::PrintsThenExits(3), ANSWER), None);
    }

    #[test]
    fn an_rpm_that_times_out_answers_nothing_even_after_printing() {
        assert_eq!(query(&Ending::PrintsThenHangs, ANSWER), None);
    }

    #[test]
    fn an_rpm_killed_by_a_signal_answers_nothing() {
        assert_eq!(query(&Ending::Killed, ANSWER), None);
    }

    #[test]
    fn an_rpm_that_exits_zero_answers_what_it_printed() {
        assert_eq!(
            query(&Ending::PrintsThenExits(0), ANSWER).as_deref(),
            Some("rocm-core 7.1.1 Fedora Project\n")
        );
    }

    #[test]
    fn an_rpm_that_exits_zero_with_a_writer_left_behind_answers_what_arrived() {
        assert_eq!(
            query(&Ending::PrintsThenExitsLeavingAWriter, ANSWER).as_deref(),
            Some("rocm-core 7.1.1 Fedora Project\n")
        );
    }
}
