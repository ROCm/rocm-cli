// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Linux driver access: the kernel modules, the device nodes and who may open
//! them, and Secure Boot.

use super::{Device, Examination};
use crate::command_capture::CommandCapture;
use crate::probe_exec::{SHORT, ended_phrase, read_host_text, read_text, run, which};
use std::time::Duration;

/// Whether the kernel's kfd is present on this host, however it got there.
///
/// On current kernels kfd is not a module of its own: `HSA_AMD` is a `bool`
/// Kconfig option and amdkfd is linked into `amdgpu`, so no `amdkfd` line
/// appears in the module list, built in or not. (Before 4.20 it was a separate
/// `amdkfd` module, which the module-list check still covers.) The kernel's own
/// interfaces are the signal: the `/sys/class/kfd/kfd` class device, or the
/// `/dev/kfd` node.
fn kfd_present_on_host() -> bool {
    crate::host_path("/sys/class/kfd/kfd").exists() || crate::host_path("/dev/kfd").exists()
}

/// Whether the amdgpu driver is present on this host, loaded or built in.
///
/// A built-in driver is absent from the module list. `/sys/module/amdgpu` is
/// no answer: the kernel creates it for a built-in driver at an early initcall,
/// before `amdgpu_init` can bail out (`nomodeset`, `amdgpu.modeset=0`). The PCI
/// driver directory exists only once `amdgpu_init` registered the driver.
fn amdgpu_present_on_host() -> bool {
    crate::host_path("/sys/bus/pci/drivers/amdgpu").exists()
}

/// What the host says about `amdgpu_loaded`: the amdgpu PCI driver is
/// registered, or kfd is present. kfd is linked into amdgpu, so kfd on the
/// host proves amdgpu too: a container that passes `/dev/kfd` through without
/// `/sys/bus/pci` must not report amdkfd up and amdgpu down.
///
/// Neither signal means a GPU is bound. `amdgpu_init` creates kfd's device
/// before it calls `pci_register_driver`, and the PCI driver directory exists
/// once registration succeeds, before any device is probed. Both prove the
/// driver is present, which is what `amdgpu_loaded` reports.
fn amdgpu_implied_by_host() -> bool {
    amdgpu_present_on_host() || kfd_present_on_host()
}

/// Whether `name` is loaded or built in: listed in the module list, or present
/// on the host.
///
/// `modules` is `None` when the module list could not be read; the host
/// answering `true` still answers `true` then, and nothing else is known. The
/// host probe runs only when the module list has not already answered.
fn module_or_host_state(
    modules: Option<&[&str]>,
    name: &str,
    on_host: impl FnOnce() -> bool,
) -> Option<bool> {
    match modules {
        Some(modules) => Some(modules.contains(&name) || on_host()),
        None => on_host().then_some(true),
    }
}

/// `amdgpu_loaded` and `amdkfd_loaded`, in that order, from the module list
/// and the host. kfd on the host answers both; the amdgpu PCI driver answers
/// only `amdgpu_loaded`.
fn driver_states(modules: Option<&[&str]>) -> (Option<bool>, Option<bool>) {
    (
        module_or_host_state(modules, "amdgpu", amdgpu_implied_by_host),
        module_or_host_state(modules, "amdkfd", kfd_present_on_host),
    )
}

/// The kernel's module list, one module per line with its name first: `lsmod`
/// without its header, else `/proc/modules`. `None` when neither can be read.
fn read_module_list() -> Option<String> {
    let capture = run("lsmod", &[], SHORT);
    if capture.succeeded() {
        Some(
            capture
                .stdout
                .lines()
                .skip(1)
                .collect::<Vec<_>>()
                .join("\n"),
        )
    } else {
        let txt = read_host_text("/proc/modules");
        if txt.is_empty() { None } else { Some(txt) }
    }
}

pub(super) fn probe_modules(e: &mut Examination) {
    probe_modules_from(e, read_module_list().as_deref());
}

/// `probe_modules` given the module list, so a test can hand one in instead
/// of reading the machine's own.
fn probe_modules_from(e: &mut Examination, module_text: Option<&str>) {
    let modules: Option<Vec<&str>> = module_text.map(|text| {
        text.lines()
            .filter_map(|line| line.split_whitespace().next())
            .collect()
    });
    (e.amdgpu_loaded, e.amdkfd_loaded) = driver_states(modules.as_deref());

    for dir in ["/etc/modprobe.d", "/usr/lib/modprobe.d", "/run/modprobe.d"] {
        let Ok(entries) = std::fs::read_dir(crate::host_path(dir)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("conf") {
                continue;
            }
            let body = read_text(&path.to_string_lossy());
            if body.lines().any(line_blacklists_amdgpu) {
                // The logical path, not where the probe read it.
                e.amdgpu_blacklisted_in
                    .push(format!("{dir}/{}", entry.file_name().to_string_lossy()));
            }
        }
    }
}

/// Matches `^\s*blacklist\s+amdgpu\b`.
pub(super) fn line_blacklists_amdgpu(line: &str) -> bool {
    // `\s+`: modprobe reads `blacklistamdgpu` as one unknown word, not as the
    // directive, so the directive must be followed by whitespace.
    let Some(rest) = line
        .trim_start()
        .strip_prefix("blacklist")
        .filter(|r| r.starts_with(char::is_whitespace))
    else {
        return false;
    };
    let rest = rest.trim_start();
    rest == "amdgpu"
        || rest.strip_prefix("amdgpu").is_some_and(|tail| {
            tail.is_empty() || !tail.starts_with(|c: char| c.is_alphanumeric() || c == '_')
        })
}

/// `groups` is what [`probe_user`] made of the user's group list: when it could not
/// be trusted, access a device grants through its group is left unknown.
pub(super) fn probe_devices(e: &mut Examination, groups: GroupList) {
    let user_groups = groups.listed(&e.user_groups);
    e.kfd = Some(stat_device("/dev/kfd", &e.user_name, user_groups));
    if let Ok(entries) = std::fs::read_dir(crate::host_path("/dev/dri")) {
        let mut render: Vec<String> = entries
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.starts_with("renderD")
                    .then(|| format!("/dev/dri/{name}"))
            })
            .collect();
        render.sort();
        for path in render {
            e.render_devices
                .push(stat_device(&path, &e.user_name, user_groups));
        }
    }
}

/// Stat the device node at the logical host path `path` (`/dev/kfd`), reading
/// it where [`crate::host_path`] puts it but reporting the logical path.
///
/// `user_groups` is `None` when the user's groups are not known: the user's access
/// is then known only where it does not depend on them, which is when the user
/// owns the node.
pub(super) fn stat_device(path: &str, user_name: &str, user_groups: Option<&[String]>) -> Device {
    let host = crate::host_path(path);
    let mut device = Device {
        path: path.to_owned(),
        exists: host.exists(),
        ..Device::default()
    };
    if !device.exists {
        return device;
    }
    let format = crate::fix::DEVICE_STAT_FORMAT;
    let capture = run("stat", &["-c", format, &host.to_string_lossy()], SHORT);
    record_device_stat(&mut device, &capture, user_name, user_groups);
    device
}

/// Fill `device`'s mode, owners and the user's access from one finished `stat`
/// run. A run that did not exit `0`, or printed another shape, leaves them
/// unknown.
fn record_device_stat(
    device: &mut Device,
    capture: &CommandCapture,
    user_name: &str,
    user_groups: Option<&[String]>,
) {
    if capture.succeeded()
        && let Some((mode, owner_user, owner_group)) =
            crate::fix::parse_device_stat(&capture.stdout)
    {
        device.mode = mode;
        device.owner_user = owner_user;
        device.owner_group = owner_group;
        let (can_read, can_write) = match user_groups {
            Some(groups) => mode_access(
                &device.mode,
                &device.owner_user,
                &device.owner_group,
                user_name,
                groups,
            ),
            None if is_owner(user_name, &device.owner_user) => mode_access(
                &device.mode,
                &device.owner_user,
                &device.owner_group,
                user_name,
                &[],
            ),
            None => (None, None),
        };
        device.user_can_read = can_read;
        device.user_can_write = can_write;
    }
}

/// Whether the user owns the node, which is the class that decides their access
/// whatever groups they are in.
fn is_owner(user_name: &str, owner_user: &str) -> bool {
    !user_name.is_empty() && user_name == owner_user
}

/// Derive read/write access from a `stat`-style mode string and group
/// membership, following POSIX precedence (owner, then group, then other).
pub(super) fn mode_access(
    mode: &str,
    owner_user: &str,
    owner_group: &str,
    user_name: &str,
    user_groups: &[String],
) -> (Option<bool>, Option<bool>) {
    let bytes = mode.as_bytes();
    if bytes.len() < 10 {
        return (None, None);
    }
    let class = if is_owner(user_name, owner_user) {
        1
    } else if user_groups.iter().any(|g| g == owner_group) {
        4
    } else {
        7
    };
    let read = bytes[class] == b'r';
    let write = bytes[class + 1] == b'w';
    (Some(read), Some(write))
}

/// Whether the user's group list can be judged access by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GroupList {
    /// `id` exited `0` with its whole output: the list is what it is.
    Trusted,
    /// `id` did not run to a zero exit (it is not there, timed out, was killed or
    /// exited non-zero) or its output was cut short: a group missing from the
    /// list is not known to be missing from the user.
    Untrusted,
}

impl GroupList {
    /// `groups` as the list access is judged by, `None` when it cannot be.
    fn listed(self, groups: &[String]) -> Option<&[String]> {
        (self == Self::Trusted).then_some(groups)
    }
}

pub(super) fn probe_user(e: &mut Examination) -> GroupList {
    probe_user_with(e, "id", Duration::from_secs(3))
}

/// [`probe_user`] with the program and its limit passed in, so a test runs a
/// stand-in program and a limit it can wait out.
///
/// A run that did not exit `0` (a program that is not there, a timeout, a failed
/// wait, a signal or a non-zero exit) leaves the user's groups unread. `id -Gn` has
/// no non-zero exit that means "no groups": an exit `0` is its only answer, and a
/// non-zero exit is an error whose partial output is not a list to rely on. The
/// groups stay unread: `user_groups` stays empty and `in_render_group` and
/// `in_video_group` stay `None`, which is not the same as `Some(false)`, "the user
/// is in neither". `check_4_render_group` in `diagnose/linux.rs`
/// scores `Some(false)` as evidence for the render-group fix, and a device's
/// `user_can_write` of `Some(false)` as evidence of a permission fault, and a user
/// whose `id` hung has given it neither. The loss is a note and not a
/// `probe_failures` entry: the fields have an unknown of their own, so nothing the
/// examination says is untrue, and `check_4_render_group` compares with
/// `Some(false)`, so it leaves an unknown out; an entry would grade the verdict
/// `degraded` (`Examination::compute_status`) over facts the diagnosis already
/// leaves out. A list cut short is used as far as it goes: a group it names is
/// certain, one it does not name is not known.
fn probe_user_with(e: &mut Examination, program: &str, timeout: Duration) -> GroupList {
    e.user_name = std::env::var("USER")
        .or_else(|_| std::env::var("LOGNAME"))
        .unwrap_or_default();
    user_groups_from(e, &run(program, &["-Gn"], timeout), timeout)
}

/// [`probe_user_with`] on a finished run, so a test can hand it an ending of its
/// choosing, one the executor cannot be made to produce on demand included.
fn user_groups_from(e: &mut Examination, capture: &CommandCapture, timeout: Duration) -> GroupList {
    if !capture.succeeded() {
        e.notes.push(format!(
            "{}; the user's groups were not read, so group membership and access to device \
             nodes the user does not own are not known",
            ended_phrase("id", capture.outcome, timeout)
        ));
        return GroupList::Untrusted;
    }
    let short = capture.incomplete_output_note();
    let mut names: Vec<&str> = capture.stdout.split_whitespace().collect();
    // A capture cut short may end inside a name: `alice video-editors` captured as
    // `alice video` would name the group `video`. A name is whole only if
    // whitespace follows it in what arrived, or the capture is known whole.
    if short.is_some() && !capture.stdout.ends_with(char::is_whitespace) {
        names.pop();
    }
    e.user_groups = names.into_iter().map(str::to_owned).collect();
    if let Some(why) = short {
        e.notes.push(format!(
            "id output may be incomplete ({why}); the user's groups may be cut short"
        ));
    }
    let member = |group: &str| {
        let listed = e.user_groups.iter().any(|g| g == group);
        (listed || short.is_none()).then_some(listed)
    };
    e.in_render_group = member("render");
    e.in_video_group = member("video");
    if short.is_some() {
        GroupList::Untrusted
    } else {
        GroupList::Trusted
    }
}

/// Record which of the groups the render-group fix can name the host's group
/// database resolves ([`Examination::groups_on_host`]). Run after
/// [`probe_devices`], whose `/dev/kfd` owner is one of the groups asked about.
pub(super) fn probe_device_groups(e: &mut Examination) {
    let owner = e.kfd.as_ref().map_or("", |kfd| kfd.owner_group.as_str());
    let capture = run("getent", &crate::fix::getent_args(owner), SHORT);
    // Only an exit that carries a code can be an answer: a timeout, a failure to
    // wait, a signal and a `getent` that could not be started are not one.
    e.groups_on_host = capture
        .outcome
        .exit_code()
        .is_some_and(crate::fix::getent_answered)
        .then(|| crate::fix::parse_getent_group(&capture.stdout));
}

pub(super) fn probe_secure_boot(e: &mut Examination) {
    if !which("mokutil") {
        return;
    }
    let capture = run("mokutil", &["--sb-state"], Duration::from_secs(3));
    if capture.succeeded() {
        let o = capture.stdout.to_lowercase();
        if o.contains("enabled") {
            e.secure_boot = "enabled".to_owned();
        } else if o.contains("disabled") {
            e.secure_boot = "disabled".to_owned();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blacklist_amdgpu_detection() {
        assert!(line_blacklists_amdgpu("blacklist amdgpu"));
        assert!(line_blacklists_amdgpu("  blacklist   amdgpu"));
        assert!(!line_blacklists_amdgpu("blacklist amdgpufoo"));
        assert!(!line_blacklists_amdgpu("# blacklist amdgpu"));
        // #506: no whitespace after the directive is not the directive.
        assert!(!line_blacklists_amdgpu("blacklistamdgpu"));
        assert!(!line_blacklists_amdgpu("  blacklistamdgpu # why"));
        assert!(!line_blacklists_amdgpu("blacklist"));
        assert!(line_blacklists_amdgpu("blacklist\tamdgpu"));
    }

    #[test]
    fn mode_access_owner_group_other_precedence() {
        // crw-rw---- root render: a render member can write, others cannot.
        let groups = vec!["render".to_owned()];
        let (r, w) = mode_access("crw-rw----", "root", "render", "alice", &groups);
        assert_eq!((r, w), (Some(true), Some(true)));
        let (r, w) = mode_access("crw-rw----", "root", "render", "alice", &[]);
        assert_eq!((r, w), (Some(false), Some(false)));
    }

    #[test]
    fn a_module_is_present_when_listed() {
        assert_eq!(
            module_or_host_state(Some(&["amdgpu", "amdkfd"]), "amdkfd", || false),
            Some(true)
        );
        assert_eq!(
            module_or_host_state(Some(&["amdgpu", "drm"]), "amdgpu", || false),
            Some(true)
        );
    }

    /// Built into the kernel, a driver never appears in the module list.
    #[test]
    fn a_module_is_present_when_built_in_and_absent_from_the_module_list() {
        assert_eq!(
            module_or_host_state(Some(&["drm"]), "amdkfd", || true),
            Some(true)
        );
        assert_eq!(
            module_or_host_state(Some(&[]), "amdgpu", || true),
            Some(true)
        );
    }

    #[test]
    fn a_module_is_absent_with_neither_a_listing_nor_the_host() {
        assert_eq!(
            module_or_host_state(Some(&["drm"]), "amdkfd", || false),
            Some(false)
        );
        assert_eq!(
            module_or_host_state(Some(&[]), "amdgpu", || false),
            Some(false)
        );
    }

    /// With no module list, the host still answers; without it the field
    /// stays unknown rather than claiming `false`.
    #[test]
    fn an_unreadable_module_list_follows_the_host() {
        assert_eq!(module_or_host_state(None, "amdgpu", || true), Some(true));
        assert_eq!(module_or_host_state(None, "amdgpu", || false), None);
    }

    /// The host probe is skipped once the module list has answered.
    #[test]
    fn the_host_probe_is_skipped_when_the_module_list_already_answers() {
        assert_eq!(
            module_or_host_state(Some(&["amdgpu"]), "amdgpu", || unreachable!()),
            Some(true)
        );
    }

    /// The host side of the check, against a planted root.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn amdgpu_present_on_host_reads_the_pci_driver_dir() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-amdgpu-present-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("create root");
        let (neither, module_dir_only, planted) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let neither = amdgpu_present_on_host();
            // The module directory a built-in driver keeps even when it never
            // bound: not evidence.
            std::fs::create_dir_all(root.join("sys/module/amdgpu")).expect("plant sysfs");
            let module_dir_only = amdgpu_present_on_host();
            std::fs::create_dir_all(root.join("sys/bus/pci/drivers/amdgpu")).expect("plant sysfs");
            (neither, module_dir_only, amdgpu_present_on_host())
        };
        std::fs::remove_dir_all(&root).ok();
        assert!(!neither, "an empty root has no amdgpu");
        assert!(
            !module_dir_only,
            "/sys/module/amdgpu alone is not a bound driver"
        );
        assert!(planted, "/sys/bus/pci/drivers/amdgpu counts");
    }

    /// A module list, as `read_module_list` returns it, naming neither
    /// `amdgpu` nor `amdkfd`.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    const NO_AMD_MODULES: &str = "snd_hda_intel 61440 3 - Live 0x0000000000000000\n\
                                  nvme 61440 2 - Live 0x0000000000000000";

    /// The module list alone, against an empty host root: on a machine where
    /// the drivers really are modules, each field must come from its own name
    /// in the list. Both named answers both fields; `amdgpu` alone answers
    /// only `amdgpu_loaded`, and `amdkfd` alone only `amdkfd_loaded`, so a
    /// misspelt or swapped name in `driver_states` fails here.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_modules_reports_each_driver_its_module_list_names() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = tempfile::tempdir().expect("create host root");
        let probe = |module_text: &str| {
            let mut e = Examination::default();
            probe_modules_from(&mut e, Some(module_text));
            (e.amdgpu_loaded, e.amdkfd_loaded)
        };
        let (both, amdgpu_only, amdkfd_only) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
            (
                probe(
                    "amdgpu 19378176 12 - Live 0x0000000000000000\n\
                     amdkfd 380928 1 amdgpu, Live 0x0000000000000000\n\
                     nvme 61440 2 - Live 0x0000000000000000",
                ),
                probe(
                    "snd_hda_intel 61440 3 - Live 0x0000000000000000\n\
                     amdgpu 19378176 12 - Live 0x0000000000000000",
                ),
                probe("amdkfd 380928 0 - Live 0x0000000000000000"),
            )
        };
        assert_eq!(both, (Some(true), Some(true)), "both drivers listed");
        assert_eq!(amdgpu_only, (Some(true), Some(false)), "only amdgpu listed");
        assert_eq!(amdkfd_only, (Some(false), Some(true)), "only amdkfd listed");
    }

    /// The wiring, not just the helpers: `probe_modules_from` must consult the
    /// host root. The module list it is handed names neither driver, so
    /// `amdgpu_loaded` can only come from the planted
    /// `/sys/bus/pci/drivers/amdgpu`, and that directory must not make
    /// `amdkfd_loaded` true.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_modules_reports_amdgpu_when_it_is_on_the_host() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-probe-amdgpu-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(root.join("sys/bus/pci/drivers/amdgpu")).expect("plant sysfs");
        let (amdgpu_loaded, amdkfd_loaded) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let mut e = Examination::default();
            probe_modules_from(&mut e, Some(NO_AMD_MODULES));
            (e.amdgpu_loaded, e.amdkfd_loaded)
        };
        std::fs::remove_dir_all(&root).ok();
        assert_eq!(amdgpu_loaded, Some(true));
        assert_eq!(
            amdkfd_loaded,
            Some(false),
            "the amdgpu PCI driver does not imply kfd"
        );
    }

    /// The host side of the check, against a planted root: the sysfs class
    /// device alone, the device node alone, and neither.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn kfd_present_on_host_reads_sysfs_and_the_device_node() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-kfd-present-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("create root");
        let (neither, sysfs_only, dev_only) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let neither = kfd_present_on_host();
            std::fs::create_dir_all(root.join("sys/class/kfd/kfd")).expect("plant sysfs");
            let sysfs_only = kfd_present_on_host();
            std::fs::remove_dir_all(root.join("sys")).expect("unplant sysfs");
            std::fs::create_dir_all(root.join("dev")).expect("plant dev");
            std::fs::write(root.join("dev/kfd"), "").expect("plant /dev/kfd");
            (neither, sysfs_only, kfd_present_on_host())
        };
        std::fs::remove_dir_all(&root).ok();
        assert!(!neither, "an empty root has no kfd");
        assert!(sysfs_only, "/sys/class/kfd/kfd alone counts");
        assert!(dev_only, "/dev/kfd alone counts");
    }

    /// kfd on the host alone answers `amdgpu_loaded`: no amdgpu PCI driver
    /// directory, only a kfd signal, either one.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn kfd_alone_on_the_host_implies_amdgpu() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-kfd-implies-amdgpu-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("create root");
        let (neither, sysfs_only, dev_only) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let neither = amdgpu_implied_by_host();
            std::fs::create_dir_all(root.join("sys/class/kfd/kfd")).expect("plant sysfs");
            let sysfs_only = amdgpu_implied_by_host();
            std::fs::remove_dir_all(root.join("sys")).expect("unplant sysfs");
            std::fs::create_dir_all(root.join("dev")).expect("plant dev");
            std::fs::write(root.join("dev/kfd"), "").expect("plant /dev/kfd");
            (neither, sysfs_only, amdgpu_implied_by_host())
        };
        std::fs::remove_dir_all(&root).ok();
        assert!(!neither, "an empty root implies no amdgpu");
        assert!(sysfs_only, "/sys/class/kfd/kfd alone implies amdgpu");
        assert!(dev_only, "/dev/kfd alone implies amdgpu");
    }

    /// Which host signal answers which field. Each case plants one signal into
    /// an otherwise empty root and hands over the module list directly, so the
    /// answer cannot come from the machine the test runs on: kfd alone answers
    /// both fields, the amdgpu PCI driver alone answers only `amdgpu_loaded`,
    /// and with the module list unreadable the host still answers.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn driver_states_answer_each_field_from_its_own_host_signal() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-driver-states-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("create root");
        let (neither, unread_neither, kfd_only, unread_kfd_only, pci_only, unread_pci_only) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let neither = driver_states(Some(&[]));
            let unread_neither = driver_states(None);
            std::fs::create_dir_all(root.join("dev")).expect("plant dev");
            std::fs::write(root.join("dev/kfd"), "").expect("plant /dev/kfd");
            let kfd_only = driver_states(Some(&[]));
            let unread_kfd_only = driver_states(None);
            std::fs::remove_dir_all(root.join("dev")).expect("unplant dev");
            std::fs::create_dir_all(root.join("sys/bus/pci/drivers/amdgpu")).expect("plant sysfs");
            (
                neither,
                unread_neither,
                kfd_only,
                unread_kfd_only,
                driver_states(Some(&[])),
                driver_states(None),
            )
        };
        std::fs::remove_dir_all(&root).ok();
        assert_eq!(
            neither,
            (Some(false), Some(false)),
            "nothing listed, nothing on the host"
        );
        assert_eq!(
            unread_neither,
            (None, None),
            "nothing read, nothing on the host"
        );
        assert_eq!(kfd_only, (Some(true), Some(true)), "kfd implies amdgpu");
        assert_eq!(
            unread_kfd_only,
            (Some(true), Some(true)),
            "kfd answers without a module list"
        );
        assert_eq!(
            pci_only,
            (Some(true), Some(false)),
            "amdgpu does not imply kfd"
        );
        assert_eq!(
            unread_pci_only,
            (Some(true), None),
            "amdgpu does not imply kfd"
        );
    }

    /// The wiring, not just the helpers: `probe_modules_from` must consult the
    /// host root. The module list it is handed names neither driver, so
    /// `Some(true)` can only come from the planted `/dev/kfd`, which answers
    /// `amdgpu_loaded` too.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_modules_reports_amdkfd_when_kfd_is_on_the_host() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-probe-kfd-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(root.join("dev")).expect("plant dev");
        std::fs::write(root.join("dev/kfd"), "").expect("plant /dev/kfd");
        let (amdgpu_loaded, amdkfd_loaded) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let mut e = Examination::default();
            probe_modules_from(&mut e, Some(NO_AMD_MODULES));
            (e.amdgpu_loaded, e.amdkfd_loaded)
        };
        std::fs::remove_dir_all(&root).ok();
        assert_eq!(amdkfd_loaded, Some(true));
        assert_eq!(amdgpu_loaded, Some(true), "kfd implies amdgpu");
    }
}

/// What the user's group list makes of each way `id` can end, run through the
/// real executor against a stand-in program.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod fact_probe_outcome_tests {
    use super::*;
    use crate::command_capture::CommandOutcome;
    use crate::test_support::{Ending, plant_stand_in as plant};

    const LIMIT: Duration = Duration::from_secs(1);

    fn id_printing(ending: &Ending, text: &str) -> (Examination, GroupList) {
        let (_dir, program) = plant(ending, text);
        let mut e = Examination::default();
        let list = probe_user_with(&mut e, &program, LIMIT);
        (e, list)
    }

    fn id(ending: &Ending) -> (Examination, GroupList) {
        id_printing(ending, "alice render video")
    }

    /// Nothing is claimed about either group, and the one note says why.
    fn assert_the_groups_are_unread_and_say_so(e: &Examination, ended: &str) {
        assert!(e.user_groups.is_empty(), "{:?}", e.user_groups);
        assert_eq!(e.in_render_group, None);
        assert_eq!(e.in_video_group, None);
        assert_eq!(
            e.notes,
            [format!(
                "{ended}; the user's groups were not read, so group membership and access to device nodes the user does not own are not known"
            )]
        );
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn an_id_that_is_not_installed_leaves_the_groups_unread_and_says_so() {
        let (e, list) = id(&Ending::Missing);
        assert_the_groups_are_unread_and_say_so(&e, "id could not be started");
        assert_eq!(list, GroupList::Untrusted);
    }

    /// `id -Gn` has no non-zero exit that means "no groups", and what it printed
    /// before failing may be part of a list, so it is not used.
    #[test]
    fn an_id_that_exits_non_zero_leaves_the_groups_unread_and_says_so() {
        let (e, list) = id(&Ending::PrintsThenExits(1));
        assert_the_groups_are_unread_and_say_so(&e, "id returned non-zero");
        assert_eq!(list, GroupList::Untrusted);
    }

    /// A run that never answered leaves the groups unread, which is not the same as
    /// the user being in neither.
    #[test]
    fn an_id_that_times_out_leaves_the_groups_unread_and_says_so() {
        let (e, list) = id(&Ending::PrintsThenHangs);
        assert_the_groups_are_unread_and_say_so(&e, "id timed out after 1 s");
        assert_eq!(list, GroupList::Untrusted);
    }

    #[test]
    fn an_id_killed_by_a_signal_leaves_the_groups_unread_and_says_so() {
        let (e, list) = id(&Ending::Killed);
        assert_the_groups_are_unread_and_say_so(&e, "id was killed by a signal");
        assert_eq!(list, GroupList::Untrusted);
    }

    #[test]
    fn an_id_that_exits_zero_lists_the_groups_it_printed() {
        let (e, list) = id(&Ending::PrintsThenExits(0));
        assert_eq!(e.user_groups, ["alice", "render", "video"]);
        assert_eq!(e.in_render_group, Some(true));
        assert_eq!(e.in_video_group, Some(true));
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert_eq!(list, GroupList::Trusted);
    }

    #[test]
    fn a_whole_list_that_lacks_a_group_reads_as_not_in_it() {
        let (e, list) = id_printing(&Ending::PrintsThenExits(0), "alice video");
        assert_eq!(e.in_render_group, Some(false));
        assert_eq!(e.in_video_group, Some(true));
        assert_eq!(list, GroupList::Trusted);
    }

    /// Exited `0` with output still arriving: the groups that arrived are used, a
    /// group they name is certain, and the shortfall is a note.
    #[test]
    fn an_id_that_exits_zero_with_a_writer_left_behind_lists_what_arrived_and_notes_it() {
        let (e, list) = id(&Ending::PrintsThenExitsLeavingAWriter);
        assert_eq!(e.user_groups, ["alice", "render", "video"]);
        assert_eq!(e.in_render_group, Some(true));
        assert_eq!(e.in_video_group, Some(true));
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("id output may be incomplete (")
                && e.notes[0].contains("still arriving")
                && e.notes[0].ends_with("); the user's groups may be cut short"),
            "{:?}",
            e.notes
        );
        assert_eq!(list, GroupList::Untrusted);
    }

    /// A group the cut-short list does not name is not known to be missing.
    #[test]
    fn a_short_list_that_lacks_a_group_leaves_that_group_unknown() {
        let (e, _) = id_printing(&Ending::PrintsThenExitsLeavingAWriter, "alice video");
        assert_eq!(e.in_render_group, None);
        assert_eq!(e.in_video_group, Some(true));
    }

    /// A user who owns the node keeps the access its owner bits give, whatever `id`
    /// did, and the note does not claim the access of that node is unknown.
    #[test]
    fn a_node_the_user_owns_keeps_its_access_when_id_failed() {
        let mut e = Examination::default();
        let mut capture =
            CommandCapture::from_text(vec!["id".to_owned()], 1, String::new(), String::new());
        capture.outcome = CommandOutcome::TimedOut;
        let list = user_groups_from(&mut e, &capture, LIMIT);
        assert_eq!(list, GroupList::Untrusted);

        let mut owned = Device::default();
        record_device_stat(
            &mut owned,
            &stat_of("crw-rw----|root|render\n"),
            "root",
            list.listed(&e.user_groups),
        );
        let mut not_owned = Device::default();
        record_device_stat(
            &mut not_owned,
            &stat_of("crw-rw----|root|render\n"),
            "alice",
            list.listed(&e.user_groups),
        );

        assert_eq!(
            (owned.user_can_read, owned.user_can_write),
            (Some(true), Some(true))
        );
        assert_eq!(
            (not_owned.user_can_read, not_owned.user_can_write),
            (None, None)
        );
        assert_eq!(
            e.notes,
            [
                "id timed out after 1 s; the user's groups were not read, so group membership and access to device nodes the user does not own are not known"
            ]
        );
    }

    /// A capture that stops inside a name does not name the group the part spells:
    /// `video-editors` cut to `video` is not the `video` group, nor `render-nodes`
    /// cut to `render` the `render` group.
    #[test]
    fn a_short_list_cut_inside_a_group_name_does_not_name_that_group() {
        let short = Some("output was still arriving when the wait ended");
        for (text, render, video) in [
            ("alice video", None, None),
            ("alice render", None, None),
            ("alice render video", Some(true), None),
            ("alice video render", None, Some(true)),
            ("alice render video\n", Some(true), Some(true)),
        ] {
            let capture = crate::test_support::scripted_capture(
                &["id"],
                CommandOutcome::Exited(0),
                text,
                "",
                short,
            );
            let mut e = Examination::default();
            user_groups_from(&mut e, &capture, LIMIT);
            assert_eq!(e.in_render_group, render, "render from {text:?}");
            assert_eq!(e.in_video_group, video, "video from {text:?}");
        }
    }

    /// A capture known to be whole names its last group, newline or not.
    #[test]
    fn a_whole_list_without_a_final_newline_names_its_last_group() {
        let capture = crate::test_support::scripted_capture(
            &["id"],
            CommandOutcome::Exited(0),
            "alice video",
            "",
            None,
        );
        let mut e = Examination::default();
        user_groups_from(&mut e, &capture, LIMIT);
        assert_eq!(e.in_video_group, Some(true));
        assert_eq!(e.in_render_group, Some(false));
    }

    /// The failed wait the executor cannot be made to produce on demand.
    #[test]
    fn an_id_whose_wait_failed_leaves_the_groups_unread_and_says_so() {
        let mut capture =
            CommandCapture::from_text(vec!["id".to_owned()], 1, String::new(), String::new());
        capture.outcome = CommandOutcome::WaitFailed;
        let mut e = Examination::default();

        let list = user_groups_from(&mut e, &capture, LIMIT);

        assert_the_groups_are_unread_and_say_so(&e, "id could not be waited for");
        assert_eq!(list, GroupList::Untrusted);
    }

    fn stat_of(line: &str) -> CommandCapture {
        CommandCapture::from_text(vec!["stat".to_owned()], 0, line.to_owned(), String::new())
    }

    fn device_for(user: &str, groups: Option<&[String]>) -> Device {
        let mut device = Device::default();
        record_device_stat(
            &mut device,
            &stat_of("crw-rw----|root|render\n"),
            user,
            groups,
        );
        device
    }

    /// `/dev/kfd` owned by `render`, the user not its owner: the user's access is
    /// whatever the group list makes of the `render` group.
    #[test]
    fn a_device_owned_by_a_group_is_read_by_the_group_list_it_is_given() {
        let member = device_for("alice", Some(&["render".to_owned()]));
        assert_eq!(member.user_can_write, Some(true));

        let not_listed = device_for("alice", Some(&[]));
        assert_eq!(
            (not_listed.user_can_read, not_listed.user_can_write),
            (Some(false), Some(false))
        );
    }

    /// With no list to go by, a device the user does not own is not known to be
    /// closed to them, and one they own is open whatever their groups.
    #[test]
    fn a_device_owned_by_a_group_is_unknown_without_a_group_list() {
        let device = device_for("alice", None);
        assert_eq!((device.user_can_read, device.user_can_write), (None, None));
        assert_eq!(
            device.mode, "crw-rw----",
            "what stat said is still recorded"
        );

        let owned = device_for("root", None);
        assert_eq!(
            (owned.user_can_read, owned.user_can_write),
            (Some(true), Some(true))
        );
    }

    #[test]
    fn only_a_trusted_group_list_is_used_to_judge_access() {
        let groups = vec!["render".to_owned()];
        assert_eq!(GroupList::Trusted.listed(&groups), Some(&groups[..]));
        assert_eq!(GroupList::Untrusted.listed(&groups), None);
    }

    #[test]
    fn a_stat_that_did_not_exit_zero_leaves_the_device_unknown() {
        let mut capture = stat_of("crw-rw----|root|render\n");
        capture.outcome = CommandOutcome::TimedOut;
        let mut device = Device::default();
        record_device_stat(&mut device, &capture, "alice", Some(&["render".to_owned()]));
        assert_eq!(device.mode, "");
        assert_eq!(device.user_can_read, None);
        assert_eq!(device.user_can_write, None);
    }

    /// `probe_devices` judges a node's group access by the list only when the list
    /// can be trusted, against a node planted in a simulated host root whose group
    /// is the test's own.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn probe_devices_leaves_group_access_unknown_when_the_group_list_is_untrusted() {
        use crate::hardware_root::{HOST_ROOT_TEST_LOCK, TEST_HOST_ROOT_ENV};
        use crate::test_env::RestoredEnvVar;
        use std::os::unix::fs::PermissionsExt as _;

        let root = tempfile::tempdir().expect("create host root");
        std::fs::create_dir_all(root.path().join("dev")).expect("create /dev");
        let node = root.path().join("dev/kfd");
        std::fs::write(&node, "").expect("plant /dev/kfd");
        std::fs::set_permissions(&node, std::fs::Permissions::from_mode(0o660))
            .expect("set the mode");
        let stat = std::process::Command::new("stat")
            .args(["-c", crate::fix::DEVICE_STAT_FORMAT])
            .arg(&node)
            .output()
            .expect("run stat");
        let (_, _, group) =
            crate::fix::parse_device_stat(&String::from_utf8_lossy(&stat.stdout)).expect("stat");

        let _guard = HOST_ROOT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, root.path());
        let user_can_write = |list: GroupList| {
            let mut e = Examination {
                user_name: "nobody-like-the-owner".to_owned(),
                user_groups: vec![group.clone()],
                ..Examination::default()
            };
            probe_devices(&mut e, list);
            e.kfd.expect("kfd is recorded").user_can_write
        };

        assert_eq!(user_can_write(GroupList::Trusted), Some(true));
        assert_eq!(user_can_write(GroupList::Untrusted), None);
    }
}
