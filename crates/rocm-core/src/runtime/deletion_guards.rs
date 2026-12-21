// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The guards that keep ROCm CLI from recursively deleting a folder it must not:
//! why a folder is protected ([`ProtectedLocation`]), the runtime-folder rule,
//! the verdict `rocm uninstall` reaches for its config, data and cache roots,
//! and the `.rocm-cli-root` marker written into the roots ROCm CLI creates.
//!
//! A private child of `runtime.rs`, which re-exports every public item here, so
//! the `rocm_core::runtime` paths are unchanged. The path-resolution helpers
//! the guards use stay in `runtime.rs`.

use super::{
    RuntimePlatform, comparable_runtime_path_text, runtime_home_dir,
    runtime_path_is_same_or_inside_on, runtime_paths_equivalent_on, split_runtime_path_anchor,
};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Why a folder must never be recursively deleted by ROCm CLI.
///
/// Returned by [`runtime_protected_location`] and [`uninstall_root_verdict`]
/// so a caller that refuses can say *why* from the same value it decided on,
/// instead of restating the rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtectedLocation {
    /// The top of a filesystem: `/`, or a drive root such as `C:\` on Windows.
    FilesystemRoot,
    /// The user's home folder itself.
    Home,
    /// A folder that contains the user's home folder, such as `/home`.
    ContainsHome,
    /// A system location (`/usr`, `/etc`, `C:\Windows`, ...). For runtime
    /// folders this includes anything inside one of
    /// [`runtime_protected_location`]'s roots; for `rocm uninstall`'s roots it
    /// includes anything inside one of [`uninstall_root_verdict`]'s.
    System,
    /// Another user's home folder, or something inside one.
    OtherUsersHome,
    /// A folder many programs share, such as anything directly under `/`
    /// (`/opt`, `/srv`), `/var/lib`, `/tmp`, or a mounted drive (`/mnt/d`).
    SharedTopLevel,
    /// A real directory outside the user's home that does not carry the
    /// [`ROCM_CLI_ROOT_MARKER`] ROCm CLI writes into the roots it creates.
    NotMarked,
    /// A real directory whose location could not be resolved, so it cannot be
    /// shown not to be one of the above. Only `rocm uninstall` reports this.
    Unresolvable,
}

impl ProtectedLocation {
    /// What the folder is, phrased to follow "it is".
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::FilesystemRoot => "the top of the filesystem",
            Self::Home => "your home folder",
            Self::ContainsHome => "a folder that contains your home folder",
            Self::System => "a protected system location",
            Self::OtherUsersHome => "another user's home folder",
            Self::SharedTopLevel => "a folder shared by other programs",
            Self::NotMarked => "outside your home folder and not marked as ROCm CLI's own",
            Self::Unresolvable => "a folder whose real location could not be resolved",
        }
    }
}

/// The file ROCm CLI writes into the roots it creates.
///
/// Config, data and cache roots (and an SDK `--prefix`) get it, so
/// `rocm uninstall` can tell a folder of its own outside the home folder from
/// one that merely happens to be named.
pub const ROCM_CLI_ROOT_MARKER: &str = ".rocm-cli-root";

/// Create `dir` (and its parents), marking it if this call created it.
///
/// The folder itself is made with `create_dir`, which fails when anything is
/// already there, so a folder someone else made — even a moment earlier — is
/// never marked: ROCm CLI did not create it and has no claim to remove it. A
/// failure to write the marker is only a warning (see [`mark_root`]).
pub fn create_marked_root(dir: &Path) -> Result<()> {
    create_marked_root_with(dir, write_root_marker)
}

fn create_marked_root_with(
    dir: &Path,
    write_marker: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<()> {
    if let Some(parent) = dir.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    match std::fs::create_dir(dir) {
        Ok(()) => {
            if let Err(error) = write_marker(dir) {
                warn_root_unmarked(dir, &error);
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => Ok(()),
        Err(error) => Err(error).with_context(|| format!("failed to create {}", dir.display())),
    }
}

/// Mark `dir`, which ROCm CLI has just created, as its own.
///
/// Best effort: a marker that cannot be written is reported and otherwise
/// ignored. Failing the command would gain nothing — the folder would exist on
/// the next run and so never be marked — and an unmarked folder only means
/// `rocm uninstall` asks for the marker before removing it.
pub fn mark_root(dir: &Path) {
    if let Err(error) = write_root_marker(dir) {
        warn_root_unmarked(dir, &error);
    }
}

fn write_root_marker(dir: &Path) -> std::io::Result<()> {
    std::fs::write(
        dir.join(ROCM_CLI_ROOT_MARKER),
        "This folder was created by ROCm CLI; `rocm uninstall` may remove it.\n",
    )
}

fn warn_root_unmarked(dir: &Path, error: &std::io::Error) {
    eprintln!(
        "warning: could not write {} ({error}); `rocm uninstall` will ask for it before \
         removing {}",
        dir.join(ROCM_CLI_ROOT_MARKER).display(),
        dir.display()
    );
}

/// Why `path` is protected, if it is, judged against the current user's home.
pub fn runtime_protected_location(path: &Path) -> Option<ProtectedLocation> {
    runtime_protected_location_for_home(path, runtime_home_dir().as_deref())
}

/// [`runtime_protected_location`] with the home folder passed in, so a caller
/// (or a test) can judge a path against a home other than the process's own.
///
/// Anything strictly inside `home` is never protected, so a user install under
/// `~/.rocm` stays removable even when home itself sits under a protected root
/// (`/root` for a root user). Home itself, and every folder that contains it,
/// is protected: removing either deletes everything the user owns. A `home`
/// that is itself a filesystem root grants no exemption, or it would exempt
/// every folder on the machine. Anything else inside a system location is
/// protected too.
pub fn runtime_protected_location_for_home(
    path: &Path,
    home: Option<&Path>,
) -> Option<ProtectedLocation> {
    protected_location_on(path, home, RuntimePlatform::current())
}

/// The system locations a runtime folder may not be in. On Windows these are
/// `rocm uninstall`'s own, on the system drive. On Unix the two lists differ
/// both ways. `/opt`, `/var` and `/root` are refused here (a runtime prefix
/// there is the system's), while `rocm uninstall` refuses only their top level
/// and lets a marked folder below them go. And `/lib32`, `/libx32`, `/run`,
/// `/media`, `/snap`, `/mnt/wsl` and `/mnt/wslg`, which [`uninstall_system_roots`]
/// refuses, are not refused here, so `rocm runtimes uninstall`, `rocm storage
/// remove-old-installs` and the assistant's SDK `--prefix` check accept a
/// folder inside them. Adding them would change what those accept; the two
/// lists have not been reconciled.
///
/// The two rules also differ in order. [`uninstall_root_verdict_on`] checks
/// the system locations before the home folder, so a home of `/usr/sbin`
/// cannot open up `/usr`; [`protected_location_on`] checks the home folder
/// first, so a runtime under `/root/.rocm` stays removable when `/root` is
/// home (`a_root_users_home_is_refused_as_a_home`).
fn system_roots(platform: RuntimePlatform) -> Vec<PathBuf> {
    if platform.is_windows() {
        return uninstall_system_roots_on(platform, &windows_system_drive());
    }
    [
        "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/opt", "/proc", "/root", "/sbin",
        "/sys", "/usr", "/var",
    ]
    .iter()
    .map(PathBuf::from)
    .collect()
}

/// What the user's own home folder says about a path, when it says anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HomeDecision {
    /// Inside the home folder: removable.
    Inside,
    /// The home folder itself, or a folder containing it.
    Refused(ProtectedLocation),
}

/// The home-folder part of both rules: `None` when home does not decide.
fn own_home_decides_on(
    path: &Path,
    home: Option<&Path>,
    platform: RuntimePlatform,
) -> Option<HomeDecision> {
    let home = home.filter(|home| !is_filesystem_root_on(home, platform))?;
    if runtime_paths_equivalent_on(path, home, platform) {
        return Some(HomeDecision::Refused(ProtectedLocation::Home));
    }
    if runtime_path_is_same_or_inside_on(path, home, platform) {
        return Some(HomeDecision::Inside);
    }
    if runtime_path_is_same_or_inside_on(home, path, platform) {
        return Some(HomeDecision::Refused(ProtectedLocation::ContainsHome));
    }
    None
}

fn protected_location_on(
    path: &Path,
    home: Option<&Path>,
    platform: RuntimePlatform,
) -> Option<ProtectedLocation> {
    if is_filesystem_root_on(path, platform) {
        return Some(ProtectedLocation::FilesystemRoot);
    }
    match own_home_decides_on(path, home, platform) {
        Some(HomeDecision::Inside) => return None,
        Some(HomeDecision::Refused(why)) => return Some(why),
        None => {}
    }
    system_roots(platform)
        .iter()
        .any(|root| runtime_path_is_same_or_inside_on(path, root, platform))
        .then_some(ProtectedLocation::System)
}

/// What `rocm uninstall` may do with one of its config, data or cache roots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UninstallRootVerdict {
    /// Removable as it is: inside the user's own home.
    Allowed,
    /// Never removable.
    Refused(ProtectedLocation),
    /// Removable only if it carries [`ROCM_CLI_ROOT_MARKER`]: somewhere outside
    /// the user's home that is none of the refused places (`/opt`, `/var`,
    /// `/srv`, a second disk, ...).
    NeedsMarker,
}

/// The drive Windows is installed on (`C:` unless `SystemDrive` or `windir`
/// says otherwise).
#[must_use]
pub fn windows_system_drive() -> String {
    let from_env = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.get(..2).map(str::to_owned))
            .filter(|drive| drive.as_bytes()[0].is_ascii_alphabetic() && drive.ends_with(':'))
    };
    from_env("SystemDrive")
        .or_else(|| from_env("windir"))
        .unwrap_or_else(|| "C:".to_owned())
}

/// The locations `rocm uninstall` refuses at AND inside, as written.
#[must_use]
pub fn uninstall_system_roots() -> Vec<PathBuf> {
    uninstall_system_roots_on(RuntimePlatform::current(), &windows_system_drive())
}

/// [`uninstall_system_roots`] on `platform`, with `system_drive` as the Windows system drive.
#[must_use]
pub fn uninstall_system_roots_on(platform: RuntimePlatform, system_drive: &str) -> Vec<PathBuf> {
    if platform.is_windows() {
        [
            "Windows",
            "Program Files",
            "Program Files (x86)",
            "ProgramData",
        ]
        .iter()
        .map(|name| PathBuf::from(format!("{system_drive}/{name}")))
        .collect()
    } else {
        [
            "/usr",
            "/etc",
            "/boot",
            "/bin",
            "/sbin",
            "/lib",
            "/lib32",
            "/lib64",
            "/libx32",
            "/sys",
            "/proc",
            "/dev",
            "/run",
            "/media",
            "/snap",
            "/mnt/wsl",
            "/mnt/wslg",
        ]
        .iter()
        .map(PathBuf::from)
        .collect()
    }
}

/// Folders whose children are users' homes: `/home`, `/Users`, the system
/// drive's `Users`, and the folder the user's own home sits in (unless that is
/// a filesystem root, which would make every folder a "sibling").
fn homes_parents_on(
    home: Option<&Path>,
    platform: RuntimePlatform,
    system_drive: &str,
) -> Vec<PathBuf> {
    let mut parents = if platform.is_windows() {
        vec![PathBuf::from(format!("{system_drive}/Users"))]
    } else {
        vec![PathBuf::from("/home"), PathBuf::from("/Users")]
    };
    if let Some(parent) = home
        .filter(|home| !is_filesystem_root_on(home, platform))
        .and_then(Path::parent)
        .filter(|parent| !is_filesystem_root_on(parent, platform))
    {
        parents.push(parent.to_path_buf());
    }
    parents
}

/// What `rocm uninstall` may do with the root `path`, judged against `home`.
///
/// In order: `/` (or a drive root) is refused; the [`uninstall_system_roots`]
/// and anything inside them are refused, as are `extra_system_roots` (the
/// caller passes their resolved spellings, so `/lib -> usr/lib` and `/usr/lib`
/// are judged alike) — before the home allowance, so an odd home inside a
/// system location does not open it up; the user's own home is refused, as is
/// any folder containing it, while anything inside it is allowed; off Windows,
/// a folder other programs share (anything directly under `/`,
/// `/var/{lib,cache,log,tmp}`, `/mnt/<x>`) is refused; another user's home or
/// anything inside one is refused; anything else needs the marker.
pub fn uninstall_root_verdict(
    path: &Path,
    home: Option<&Path>,
    extra_system_roots: &[PathBuf],
) -> UninstallRootVerdict {
    uninstall_root_verdict_on(
        path,
        home,
        extra_system_roots,
        RuntimePlatform::current(),
        &windows_system_drive(),
    )
}

/// [`uninstall_root_verdict`] on `platform`, with `system_drive` as the Windows system drive.
pub fn uninstall_root_verdict_on(
    path: &Path,
    home: Option<&Path>,
    extra_system_roots: &[PathBuf],
    platform: RuntimePlatform,
    system_drive: &str,
) -> UninstallRootVerdict {
    use UninstallRootVerdict::{Allowed, NeedsMarker, Refused};
    if is_filesystem_root_on(path, platform) {
        return Refused(ProtectedLocation::FilesystemRoot);
    }
    // Before the home allowance, so a home inside a system location (an odd
    // HOME such as `/usr/sbin`) does not open that location up.
    let parts = absolute_parts_on(path, platform);
    if uninstall_system_roots_on(platform, system_drive)
        .iter()
        .chain(extra_system_roots)
        .any(|root| runtime_path_is_same_or_inside_on(path, root, platform))
        || parts.as_deref().is_some_and(is_wsl_drive_system_folder)
    {
        return Refused(ProtectedLocation::System);
    }
    match own_home_decides_on(path, home, platform) {
        Some(HomeDecision::Inside) => return Allowed,
        Some(HomeDecision::Refused(why)) => return Refused(why),
        None => {}
    }
    if !platform.is_windows() && parts.as_deref().is_some_and(is_shared_top_level) {
        return Refused(ProtectedLocation::SharedTopLevel);
    }
    if homes_parents_on(home, platform, system_drive)
        .iter()
        .any(|parent| runtime_path_is_same_or_inside_on(path, parent, platform))
        || parts.as_deref().is_some_and(is_wsl_drive_users_folder)
    {
        return Refused(ProtectedLocation::OtherUsersHome);
    }
    NeedsMarker
}

/// The components of an absolute path after `.`/`..` resolution, or `None`
/// for a relative one (which the caller judges again once resolved).
fn absolute_parts_on(path: &Path, platform: RuntimePlatform) -> Option<Vec<String>> {
    let resolved = comparable_runtime_path_text(path, platform);
    let (anchor, rest) = split_runtime_path_anchor(&resolved, platform);
    (!anchor.is_empty()).then(|| {
        rest.split('/')
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

/// Folders many programs share, refused rather than offered the marker:
/// anything directly under `/`, `/var/{lib,cache,log,tmp}`, and a mounted
/// drive or disk (`/mnt/<name>`, as WSL mounts `C:` at `/mnt/c`).
fn is_shared_top_level(parts: &[String]) -> bool {
    match parts {
        [_] => true,
        [first, second] if first == "var" => {
            matches!(second.as_str(), "lib" | "cache" | "log" | "tmp")
        }
        [first, _] => first == "mnt",
        _ => false,
    }
}

/// `/mnt/<drive>` as WSL mounts a Windows drive.
fn is_wsl_drive(parts: &[String]) -> bool {
    parts.len() >= 2
        && parts[0] == "mnt"
        && parts[1].len() == 1
        && parts[1].as_bytes()[0].is_ascii_alphabetic()
}

/// A Windows system folder seen through WSL: `/mnt/<drive>/Windows`,
/// `Program Files*` or `ProgramData`, or anything inside one.
fn is_wsl_drive_system_folder(parts: &[String]) -> bool {
    is_wsl_drive(parts)
        && parts.get(2).is_some_and(|folder| {
            matches!(
                folder.to_ascii_lowercase().as_str(),
                "windows" | "program files" | "program files (x86)" | "programdata"
            )
        })
}

/// Windows users' homes seen through WSL: `/mnt/<drive>/Users` and below.
fn is_wsl_drive_users_folder(parts: &[String]) -> bool {
    is_wsl_drive(parts)
        && parts
            .get(2)
            .is_some_and(|folder| folder.eq_ignore_ascii_case("users"))
}

/// `/`, a Windows drive root such as `C:/`, or a UNC share root: anchored,
/// with nothing above it once `.`, `..` and repeated separators are resolved
/// (`//..` is `/`).
fn is_filesystem_root_on(path: &Path, platform: RuntimePlatform) -> bool {
    let resolved = comparable_runtime_path_text(path, platform);
    let (anchor, rest) = split_runtime_path_anchor(&resolved, platform);
    !anchor.is_empty() && rest.trim_matches('/').is_empty()
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::super::{runtime_path_is_same_or_inside, runtime_paths_equivalent};
    use super::*;

    /// `windows_containment_sees_through_spelling_and_case`, in `runtime.rs`'s own
    /// tests, exercises the Windows path-resolution rules from a Linux host, but
    /// only through the platform-parameterised helpers. The public gate itself,
    /// [`runtime_protected_location`], still decides which protected-root
    /// list to consult by reading [`runtime_is_windows()`](super::super::runtime_is_windows) — a compile-time
    /// answer — so its Windows arm is reachable only when this binary is
    /// actually running on Windows. Not `#[cfg(unix)]`-gated, so it compiles
    /// and runs on every lane: it follows the same `cfg!(windows)`-at-runtime
    /// shape `ensure_runtime_install_root_rejects_protected_system_path` (in
    /// `apps/rocm`) already uses to pick host-appropriate fixtures, so a lane
    /// that is not Windows still exercises the gate end-to-end against the
    /// Unix answer it already owns.
    #[test]
    fn the_public_gate_refuses_every_spelling_of_a_protected_root_on_its_own_host() {
        let spellings: Vec<PathBuf> = if cfg!(windows) {
            vec![
                PathBuf::from("C:/Windows/"),            // trailing separator
                PathBuf::from("c:/windows"),             // mixed case
                PathBuf::from("C:/Windows//System32"),   // doubled separator
                PathBuf::from("C:/Program Files//"),     // doubled separator
                PathBuf::from("C:/PROGRAM FILES (X86)"), // mixed case
            ]
        } else {
            vec![PathBuf::from("/etc/"), PathBuf::from("//etc")]
        };

        let accepted: Vec<String> = spellings
            .into_iter()
            .filter(|path| runtime_protected_location(path).is_none())
            .map(|path| path.display().to_string())
            .collect();

        assert!(accepted.is_empty(), "accepted as removable: {accepted:?}");
    }

    /// A folder that already exists when ROCm CLI asks for it — even one
    /// created a moment earlier by someone else — is not marked; one this call
    /// creates is. A marker that cannot be written is a warning, not an error.
    #[test]
    fn create_marked_root_marks_only_what_it_creates_and_never_fails_on_the_marker() {
        let root = std::env::temp_dir().join(format!(
            "rocm-core-marked-root-{}-{}",
            std::process::id(),
            crate::unix_time_millis()
        ));
        let theirs = root.join("theirs");
        std::fs::create_dir_all(&theirs).unwrap();
        create_marked_root(&theirs).unwrap();
        let theirs_marked = theirs.join(ROCM_CLI_ROOT_MARKER).exists();

        let ours = root.join("a").join("ours");
        create_marked_root(&ours).unwrap();
        let ours_marked = ours.join(ROCM_CLI_ROOT_MARKER).is_file();

        let unwritable = root.join("unwritable");
        let outcome =
            create_marked_root_with(&unwritable, |_| Err(std::io::Error::other("read-only")));
        let created = unwritable.is_dir();
        std::fs::remove_dir_all(&root).ok();

        assert!(!theirs_marked, "a folder that already existed was marked");
        assert!(ours_marked, "the folder this call created is not marked");
        assert!(
            outcome.is_ok(),
            "a failed marker write failed the call: {outcome:?}"
        );
        assert!(created);
    }

    /// Serializes the tests that set `SystemDrive`/`windir`.
    static SYSTEM_DRIVE_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The system drive comes from `SystemDrive`, then `windir`, then `C:`.
    #[test]
    fn windows_system_drive_reads_the_environment() {
        let _guard = SYSTEM_DRIVE_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let drive = {
            let _a = crate::test_env::RestoredEnvVar::set("SystemDrive", Path::new("D:"));
            let _b = crate::test_env::RestoredEnvVar::set("windir", Path::new("E:\\Windows"));
            windows_system_drive()
        };
        let from_windir = {
            let _a = crate::test_env::RestoredEnvVar::set("SystemDrive", Path::new(""));
            let _b = crate::test_env::RestoredEnvVar::set("windir", Path::new("E:\\Windows"));
            windows_system_drive()
        };
        let fallback = {
            let _a = crate::test_env::RestoredEnvVar::set("SystemDrive", Path::new("not a drive"));
            let _b = crate::test_env::RestoredEnvVar::set("windir", Path::new(""));
            windows_system_drive()
        };
        assert_eq!(drive, "D:");
        assert_eq!(from_windir, "E:");
        assert_eq!(fallback, "C:");
    }

    /// The drive root is the filesystem root on Windows, judged from any
    /// host, in every spelling; on Linux `C:/` is an ordinary relative name.
    /// The system drive is a parameter, not a fixed `C:`. Not `cfg(unix)`:
    /// the platform is a parameter, so this runs on every lane.
    #[test]
    fn windows_roots_follow_the_system_drive() {
        use UninstallRootVerdict::{Allowed, NeedsMarker, Refused};
        let windows = RuntimePlatform::Windows;
        for root in ["C:/", "C:\\", "c:/", "C:/Windows/..", "//server/share/"] {
            assert!(is_filesystem_root_on(Path::new(root), windows), "{root}");
        }
        for not_root in ["C:/Windows", "//server/share/dir"] {
            assert!(
                !is_filesystem_root_on(Path::new(not_root), windows),
                "{not_root}"
            );
        }
        assert!(!is_filesystem_root_on(
            Path::new("C:/"),
            RuntimePlatform::Linux
        ));
        let home = Some(Path::new("D:/Users/alice"));
        for (path, expected) in [
            ("C:\\", Refused(ProtectedLocation::FilesystemRoot)),
            ("D:/Windows/System32", Refused(ProtectedLocation::System)),
            (
                "d:/program files (x86)/x",
                Refused(ProtectedLocation::System),
            ),
            ("D:/ProgramData/rocm", Refused(ProtectedLocation::System)),
            ("D:/Users/bob", Refused(ProtectedLocation::OtherUsersHome)),
            ("D:/Users/alice/rocm", Allowed),
            ("C:/Windows/rocm", NeedsMarker),
            ("E:/rocm-cli", NeedsMarker),
        ] {
            assert_eq!(
                uninstall_root_verdict_on(Path::new(path), home, &[], windows, "D:"),
                expected,
                "{path}"
            );
        }
    }

    /// The runtime-folder rule refuses the same Windows system folders as
    /// `rocm uninstall`, `ProgramData` included, on the system drive.
    #[test]
    fn the_runtime_rule_refuses_the_windows_system_folders_on_the_system_drive() {
        let _guard = SYSTEM_DRIVE_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let drive = windows_system_drive();
        let windows = RuntimePlatform::Windows;
        for folder in [
            "Windows",
            "Program Files",
            "Program Files (x86)",
            "ProgramData",
        ] {
            let path = PathBuf::from(format!("{drive}/{folder}/rocm"));
            assert_eq!(
                protected_location_on(&path, None, windows),
                Some(ProtectedLocation::System),
                "{}",
                path.display()
            );
        }
    }

    // ── Properties: the recursive-delete guard ─────────────────────
    //
    // `runtime_protected_location` is the runtime-folder rule for
    // "may ROCm CLI `remove_dir_all` this folder?". Everything below states a
    // contract it must satisfy for EVERY spelling of a path, because the whole
    // point of the guard is that it is handed a path somebody (or something)
    // else wrote down — a registry entry, an `--prefix` argument, a tool call
    // from the local assistant. Such a path is text, and text has many
    // spellings for one folder.
    //
    // Unix-only: the protected-root list the guard consults is the Unix one,
    // and `runtime_is_windows()` is decided at compile time, so the Windows
    // branch cannot be exercised from here. All pure and in-process.
    #[cfg(unix)]
    mod delete_guard_properties {
        use super::*;
        use proptest::prelude::*;

        /// The Unix roots `runtime_protected_location` refuses, restated
        /// here so a property compares the guard against the policy rather than
        /// against itself.
        const PROTECTED_ROOTS: [&str; 13] = [
            "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/opt", "/proc", "/root", "/sbin",
            "/sys", "/usr", "/var",
        ];

        /// Resolve `.`, `..`, repeated and trailing separators lexically — what
        /// `realpath --no-symlinks`, every shell, and `Path::components` on
        /// Windows all do, and what the kernel does for a path with no symlinks
        /// in it.
        ///
        /// This is the reference the guard is measured against, and it is
        /// derived from POSIX semantics rather than from the implementation on
        /// purpose: an oracle restated from the code under test shares that
        /// code's mistakes and proves nothing. Keep it that way — note it does
        /// NOT treat `\` specially, which is exactly what catches an
        /// unconditional backslash fold leaking into `..` resolution.
        ///
        /// It says nothing about symlinks. The guard is not symlink-safe (see
        /// `lexically_resolved_runtime_path_text`); this reference only pins
        /// that every *spelling* of one folder resolves alike.
        ///
        /// Absolute input only: every generator seed in this module
        /// (`PROTECTED_ROOTS`, `prefix()`, `home_text()`) is already rooted at
        /// `/`, so a relative path never reaches this oracle today. That is a
        /// property of the generators, not of this function's logic, so it is
        /// asserted rather than merely assumed — a generator change that starts
        /// seeding relative text would otherwise desync the oracle from
        /// `runtime_protected_location` (which does handle relative
        /// paths) without a single property failing to say so.
        fn lexically_resolved(path: &str) -> String {
            assert!(
                path.starts_with('/'),
                "lexically_resolved is a POSIX-absolute-path oracle; got relative input {path:?}"
            );
            let mut parts: Vec<&str> = Vec::new();
            for part in path.split('/') {
                match part {
                    "" | "." => {}
                    // POSIX: `/..` is `/`, so popping an empty stack is a no-op.
                    ".." => {
                        parts.pop();
                    }
                    other => parts.push(other),
                }
            }
            format!("/{}", parts.join("/"))
        }

        /// Does `path` really name `base` or something under it, once both are
        /// resolved?
        fn lexically_same_or_inside(path: &str, base: &str) -> bool {
            let path = lexically_resolved(path);
            let base = lexically_resolved(base);
            path == base || path.starts_with(&format!("{}/", base.trim_end_matches('/')))
        }

        /// Does `path` really resolve to a protected system location?
        fn lexically_protected(path: &str) -> bool {
            let resolved = lexically_resolved(path);
            resolved == "/"
                || PROTECTED_ROOTS
                    .iter()
                    .any(|root| lexically_same_or_inside(&resolved, root))
        }

        fn home_text() -> Option<String> {
            runtime_home_dir().map(|home| home.display().to_string())
        }

        /// The guard deliberately exempts anything STRICTLY inside the user's
        /// own home directory, so a user install under `~/.rocm` stays
        /// removable even when home itself sits under a protected root (`/root`
        /// for a root user). A property about protection has to grant the same
        /// exemption, or it would just be re-litigating that decision.
        fn exempt_as_user_owned(path: &str) -> bool {
            home_text().is_some_and(|home| {
                lexically_same_or_inside(path, &home)
                    && lexically_resolved(path) != lexically_resolved(&home)
            })
        }

        /// The spellings [`a_protected_location_is_refused_however_it_is_spelled`]
        /// shrank to, pinned as examples so each stays named even if the
        /// generator is retuned. Every one of these names `/etc` (or `/`), and
        /// every one of them is a plausible way for a path to be written down
        /// by hand, assembled by a script, or produced by joining.
        #[test]
        fn the_delete_guard_refuses_every_spelling_of_a_protected_root() {
            let home = runtime_home_dir().expect("a home directory");
            let home = home.display().to_string();
            let spellings = [
                "/etc".to_owned(),
                "/etc/".to_owned(),
                "//etc".to_owned(),
                "/./etc".to_owned(),
                "/etc/.".to_owned(),
                "/etc//".to_owned(),
                "/usr/../etc".to_owned(),
                "/etc/..".to_owned(),
                format!("{home}/../../etc"),
                format!("{home}/.rocm/../../../etc"),
            ];
            let reported: Vec<(String, bool)> = spellings
                .into_iter()
                .map(|text| {
                    let protected = runtime_protected_location(Path::new(&text)).is_some();
                    (text, protected)
                })
                .collect();
            let removable: Vec<&str> = reported
                .iter()
                .filter(|(_, protected)| !protected)
                .map(|(text, _)| text.as_str())
                .collect();

            assert!(
                removable.is_empty(),
                "reported removable: {removable:?}, full result: {reported:?}"
            );
        }

        /// A naive generator is worthless here. Drawing arbitrary strings would
        /// spend every draw on paths that resolve nowhere near a protected
        /// root, and would pass against a guard that is wide open. So the
        /// alphabet is tiny and entirely made of the components that matter:
        /// `..` and `.` (the ones nothing in the guard resolves), the empty
        /// string (which produces a doubled separator once joined), and the
        /// names of real protected roots.
        fn component() -> impl Strategy<Value = &'static str> {
            prop_oneof![
                6 => Just(".."),
                3 => Just("."),
                2 => Just(""),
                3 => Just("etc"),
                2 => Just("usr"),
                2 => Just("rocm"),
                2 => Just("runtimes"),
                // Off Windows a backslash is an ordinary filename byte, so this
                // is ONE legitimate directory name, not two components. It is in
                // the alphabet because folding `\` to `/` unconditionally and
                // then resolving `..` silently walks out of a protected root;
                // without this component every property below still passes.
                2 => Just(r"..\tmp"),
                // The leaf names a real managed `install_root` ends in, so the
                // generated paths look like the ones the guard actually sees.
                2 => Just("wheel"),
                2 => Just("tarball"),
            ]
        }

        /// Seeded with the places a real `install_root` is written down: the
        /// protected roots themselves, the user's home, and an ordinary
        /// unprotected folder.
        fn prefix() -> impl Strategy<Value = String> {
            let mut seeds: Vec<String> = PROTECTED_ROOTS
                .iter()
                .map(|&root| root.to_owned())
                .collect();
            seeds.push("/".to_owned());
            seeds.push("/tmp".to_owned());
            seeds.push("/home".to_owned());
            if let Some(home) = home_text() {
                seeds.push(format!("{home}/.rocm"));
                seeds.push(home);
            }
            proptest::sample::select(seeds)
        }

        /// Paths rooted at the user's own home, so the exemption that keeps
        /// `~/.rocm/...` removable is sampled densely instead of being drowned
        /// out by the thirteen protected prefixes.
        fn user_owned_text() -> impl Strategy<Value = String> {
            let home = home_text().unwrap_or_else(|| "/home/rocm".to_owned());
            let seeds = vec![
                home.clone(),
                format!("{home}/.rocm"),
                format!("{home}/.rocm/data"),
            ];
            path_text(proptest::sample::select(seeds))
        }

        /// A path is text, and the guard must answer for the folder that text
        /// names, not for the characters it happens to be spelled with.
        fn install_root_text() -> impl Strategy<Value = String> {
            path_text(prefix())
        }

        fn path_text(prefix: impl Strategy<Value = String>) -> impl Strategy<Value = String> {
            (
                prefix,
                proptest::collection::vec(component(), 0..4),
                prop_oneof![4 => Just(""), 2 => Just("/"), 1 => Just("/."), 1 => Just("/..")],
            )
                .prop_map(|(prefix, parts, trailing)| {
                    let mut text = prefix;
                    for part in parts {
                        text.push('/');
                        text.push_str(part);
                    }
                    text.push_str(trailing);
                    text
                })
        }

        proptest::proptest! {
            /// The contract the guard exists for: no path that really resolves
            /// into a protected system location may be reported removable,
            /// however it is spelled. A counterexample here is `remove_dir_all`
            /// on a system directory.
            #[test]
            fn a_protected_location_is_refused_however_it_is_spelled(
                text in install_root_text(),
            ) {
                prop_assume!(!exempt_as_user_owned(&text));
                prop_assume!(lexically_protected(&text));

                prop_assert!(
                    runtime_protected_location(Path::new(&text)).is_some(),
                    "{text} resolves to {} but was reported removable",
                    lexically_resolved(&text)
                );
            }

            /// The guard must not swing the other way either: a folder that
            /// really is the user's own stays removable, or `runtimes uninstall`
            /// refuses the very folder it created.
            #[test]
            fn a_user_owned_location_stays_removable(text in user_owned_text()) {
                // Strictly-inside-home is the whole contract: the exemption is
                // unconditional, so this must hold even when home itself sits
                // under a protected root (`/root` for a root user). Filtering
                // those draws out with `!lexically_protected` would both assume
                // away the interesting case AND reject every draw on such a
                // host, which proptest reports as a hard abort rather than a
                // skip.
                prop_assume!(exempt_as_user_owned(&text));

                prop_assert!(
                    runtime_protected_location(Path::new(&text)).is_none(),
                    "{text} resolves to {} but was refused",
                    lexically_resolved(&text)
                );
            }

            /// Containment is what both the home exemption and the protected
            /// -root check are built out of, so it has to agree with where the
            /// paths actually resolve — in both directions. Answering "inside"
            /// for a path that escaped lets a caller out of the guard;
            /// answering "outside" for one that did not hides a protected root.
            #[test]
            fn containment_agrees_with_where_the_paths_resolve(
                path in install_root_text(),
                base in prefix(),
            ) {
                prop_assert_eq!(
                    runtime_path_is_same_or_inside(Path::new(&path), Path::new(&base)),
                    lexically_same_or_inside(&path, &base),
                    "containment of {} in {} disagrees with {} in {}",
                    path.clone(),
                    base.clone(),
                    lexically_resolved(&path),
                    lexically_resolved(&base)
                );
            }

            /// Two spellings of one folder are one folder.
            #[test]
            fn equivalence_sees_through_spelling(text in install_root_text()) {
                let resolved = lexically_resolved(&text);
                prop_assert!(
                    runtime_paths_equivalent(Path::new(&text), Path::new(&resolved)),
                    "{text} and {resolved} name the same folder but compared unequal"
                );
            }

            /// The runtime-folder rule against an oracle restated from its
            /// policy: `/` is the filesystem root; home is home; anything
            /// strictly inside home is free; a folder containing home protects
            /// it; otherwise the system list and everything inside it decides.
            /// Home is drawn too, including `/` (which must exempt nothing).
            #[test]
            fn the_runtime_rule_agrees_with_its_policy_for_any_home(
                text in path_text(proptest::sample::select(policy_seeds())),
                home in proptest::sample::select(policy_homes()),
            ) {
                let resolved = lexically_resolved(&text);
                prop_assert_eq!(
                    runtime_protected_location_for_home(Path::new(&text), Some(Path::new(&home))),
                    runtime_policy(&resolved, &home),
                    "{} resolves to {}, home {}", text, resolved, home
                );
            }

            /// `rocm uninstall`'s rule against an oracle restated from its
            /// policy (see [`uninstall_policy`]), over seeds that include other
            /// users' homes, `/mnt` drives, `/run`, `/srv`, `/usr/local` and
            /// deeper system descendants, for several homes, and with extra
            /// (resolved) system roots drawn too.
            #[test]
            fn the_uninstall_rule_agrees_with_its_policy_for_any_home(
                text in path_text(proptest::sample::select(policy_seeds())),
                home in proptest::sample::select(policy_homes()),
                extras in proptest::sample::subsequence(
                    vec!["/opt/vendor", "/var/opt", "/srv/shared"],
                    0..=3,
                ),
            ) {
                let resolved = lexically_resolved(&text);
                let extra_roots: Vec<PathBuf> = extras.iter().map(PathBuf::from).collect();
                prop_assert_eq!(
                    uninstall_root_verdict_on(
                        Path::new(&text),
                        Some(Path::new(&home)),
                        &extra_roots,
                        RuntimePlatform::Linux,
                        "C:",
                    ),
                    uninstall_policy(&resolved, &home, &extras),
                    "{} resolves to {}, home {}, extras {:?}", text, resolved, home, extras
                );
            }
        }

        const FIXED_HOME: &str = "/home/alice";

        /// Restated from the policy, not imported from the code under test.
        const UNINSTALL_SYSTEM: [&str; 17] = [
            "/usr",
            "/etc",
            "/boot",
            "/bin",
            "/sbin",
            "/lib",
            "/lib32",
            "/lib64",
            "/libx32",
            "/sys",
            "/proc",
            "/dev",
            "/run",
            "/media",
            "/snap",
            "/mnt/wsl",
            "/mnt/wslg",
        ];

        fn policy_homes() -> Vec<String> {
            [FIXED_HOME, "/", "/root", "/var/lib/svc", "/usr/sbin"]
                .map(str::to_owned)
                .to_vec()
        }

        fn policy_seeds() -> Vec<String> {
            let mut seeds: Vec<String> = PROTECTED_ROOTS
                .iter()
                .chain(UNINSTALL_SYSTEM.iter())
                .map(|root| (*root).to_owned())
                .collect();
            seeds.extend(
                [
                    "/",
                    "/home",
                    FIXED_HOME,
                    "/home/alice/.rocm",
                    "/home/alicex",
                    "/home/bob",
                    "/Users/carol",
                    "/mnt",
                    "/mnt/c",
                    "/mnt/c/Windows/System32",
                    "/mnt/d/Program Files/x",
                    "/mnt/c/Users/bob",
                    "/mnt/d/rocm",
                    "/mnt/data/rocm",
                    "/usr/local",
                    "/usr/sbin/x",
                    "/usr/lib/x86_64-linux-gnu",
                    "/etc/ssl/certs",
                    "/var/lib",
                    "/var/log",
                    "/var/tmp/rocm",
                    "/var/lib/svc/.rocm",
                    "/var/lib/postgres",
                    "/var/cache/rocm-cli",
                    "/var/opt/x",
                    "/opt",
                    "/opt/rocm-cli",
                    "/opt/vendor/x",
                    "/srv/rocm",
                    "/srv/shared/x",
                    "/tmp",
                    "/tmp/rocm",
                ]
                .map(str::to_owned),
            );
            seeds
        }

        /// The home-folder part of both policies, for resolved absolute text.
        /// `None`: home does not decide. `Some(Ok(()))`: inside home, allowed.
        /// `Some(Err(why))`: refused because of home.
        fn home_policy(resolved: &str, home: &str) -> Option<Result<(), ProtectedLocation>> {
            if home == "/" {
                return None;
            }
            if resolved == home {
                return Some(Err(ProtectedLocation::Home));
            }
            if lexically_same_or_inside(resolved, home) {
                return Some(Ok(()));
            }
            if home.starts_with(&format!("{resolved}/")) {
                return Some(Err(ProtectedLocation::ContainsHome));
            }
            None
        }

        fn runtime_policy(resolved: &str, home: &str) -> Option<ProtectedLocation> {
            if resolved == "/" {
                return Some(ProtectedLocation::FilesystemRoot);
            }
            if let Some(verdict) = home_policy(resolved, home) {
                return verdict.err();
            }
            PROTECTED_ROOTS
                .iter()
                .any(|root| lexically_same_or_inside(resolved, root))
                .then_some(ProtectedLocation::System)
        }

        /// In order: `/` is refused; the system list (and any extra resolved
        /// system roots) is refused at and inside, before any home allowance;
        /// your home and anything holding it are refused, anything inside it
        /// is allowed; shared top-level folders (directly under `/`,
        /// `/var/{lib,cache,log,tmp}`, `/mnt/<x>`) are refused; other users'
        /// homes (under `/home`, `/Users`, beside your own, or a WSL drive's
        /// `Users`) are refused; anything else needs the marker. A WSL drive's
        /// Windows system folders count as system locations.
        fn uninstall_policy(resolved: &str, home: &str, extras: &[&str]) -> UninstallRootVerdict {
            use UninstallRootVerdict::{Allowed, NeedsMarker, Refused};
            if resolved == "/" {
                return Refused(ProtectedLocation::FilesystemRoot);
            }
            let parts: Vec<&str> = resolved
                .split('/')
                .filter(|part| !part.is_empty())
                .collect();
            let wsl_drive = parts.len() >= 2
                && parts[0] == "mnt"
                && parts[1].len() == 1
                && parts[1].chars().all(|c| c.is_ascii_alphabetic());
            let wsl_folder = |names: &[&str]| {
                wsl_drive
                    && parts
                        .get(2)
                        .is_some_and(|folder| names.contains(&folder.to_ascii_lowercase().as_str()))
            };
            if UNINSTALL_SYSTEM
                .iter()
                .chain(extras.iter())
                .any(|root| lexically_same_or_inside(resolved, root))
                || wsl_folder(&[
                    "windows",
                    "program files",
                    "program files (x86)",
                    "programdata",
                ])
            {
                return Refused(ProtectedLocation::System);
            }
            if let Some(verdict) = home_policy(resolved, home) {
                return verdict.map_or_else(Refused, |()| Allowed);
            }
            let shared = parts.len() == 1
                || (parts.len() == 2
                    && (parts[0] == "mnt"
                        || (parts[0] == "var"
                            && ["lib", "cache", "log", "tmp"].contains(&parts[1]))));
            if shared {
                return Refused(ProtectedLocation::SharedTopLevel);
            }
            let mut homes_parents = vec!["/home".to_owned(), "/Users".to_owned()];
            if home != "/" {
                let parent = home.rsplit_once('/').map_or("/", |(parent, _)| parent);
                if !parent.is_empty() && parent != "/" {
                    homes_parents.push(parent.to_owned());
                }
            }
            if homes_parents
                .iter()
                .any(|parent| lexically_same_or_inside(resolved, parent))
                || wsl_folder(&["users"])
            {
                return Refused(ProtectedLocation::OtherUsersHome);
            }
            NeedsMarker
        }

        /// One example per class, so each stays named even if the generator
        /// is retuned.
        #[test]
        fn each_uninstall_class_is_decided_as_the_policy_says() {
            use UninstallRootVerdict::{Allowed, NeedsMarker, Refused};
            let home = Some(Path::new(FIXED_HOME));
            for (path, expected) in [
                ("/", Refused(ProtectedLocation::FilesystemRoot)),
                ("/home/alice", Refused(ProtectedLocation::Home)),
                ("/home", Refused(ProtectedLocation::ContainsHome)),
                ("/home/alice/.rocm/data", Allowed),
                ("/usr/local", Refused(ProtectedLocation::System)),
                ("/etc/ssl", Refused(ProtectedLocation::System)),
                ("/usr/lib", Refused(ProtectedLocation::System)),
                ("/run/user/1000", Refused(ProtectedLocation::System)),
                ("/mnt/c/Windows", Refused(ProtectedLocation::System)),
                ("/mnt/wsl/x", Refused(ProtectedLocation::System)),
                ("/opt", Refused(ProtectedLocation::SharedTopLevel)),
                ("/srv", Refused(ProtectedLocation::SharedTopLevel)),
                ("/tmp", Refused(ProtectedLocation::SharedTopLevel)),
                ("/mnt", Refused(ProtectedLocation::SharedTopLevel)),
                ("/mnt/d", Refused(ProtectedLocation::SharedTopLevel)),
                ("/var/lib", Refused(ProtectedLocation::SharedTopLevel)),
                ("/var/log", Refused(ProtectedLocation::SharedTopLevel)),
                ("/home/bob", Refused(ProtectedLocation::OtherUsersHome)),
                ("/Users/carol/x", Refused(ProtectedLocation::OtherUsersHome)),
                (
                    "/mnt/c/Users/bob",
                    Refused(ProtectedLocation::OtherUsersHome),
                ),
                ("/mnt/d/rocm", NeedsMarker),
                ("/var/lib/rocm-cli", NeedsMarker),
                ("/opt/rocm-cli", NeedsMarker),
                ("/tmp/rocm", NeedsMarker),
            ] {
                assert_eq!(
                    uninstall_root_verdict_on(
                        Path::new(path),
                        home,
                        &[],
                        RuntimePlatform::Linux,
                        "C:"
                    ),
                    expected,
                    "{path}"
                );
            }
            // Beside a home that is not under /home: still another user's.
            assert_eq!(
                uninstall_root_verdict_on(
                    Path::new("/srv/users/bob"),
                    Some(Path::new("/srv/users/alice")),
                    &[],
                    RuntimePlatform::Linux,
                    "C:"
                ),
                Refused(ProtectedLocation::OtherUsersHome)
            );
            // A home inside a system location does not open it up.
            assert_eq!(
                uninstall_root_verdict_on(
                    Path::new("/usr/sbin/x"),
                    Some(Path::new("/usr/sbin")),
                    &[],
                    RuntimePlatform::Linux,
                    "C:"
                ),
                Refused(ProtectedLocation::System)
            );
            // A resolved spelling of a system root the caller passes in is
            // refused like the root itself (`/mnt -> var/mnt` on Silverblue
            // makes `/var/mnt` the real `/mnt`; `/lib -> usr/lib` likewise).
            assert_eq!(
                uninstall_root_verdict_on(
                    Path::new("/var/usr-real/lib"),
                    home,
                    &[PathBuf::from("/var/usr-real")],
                    RuntimePlatform::Linux,
                    "C:"
                ),
                Refused(ProtectedLocation::System)
            );
        }

        /// The cases the issue reported, plus the root-user and root-home
        /// shapes, pinned as examples.
        #[test]
        fn home_and_its_ancestors_are_named_for_what_they_are() {
            let home = Some(Path::new(FIXED_HOME));
            let cases: [(&str, Option<ProtectedLocation>); 11] = [
                ("/", Some(ProtectedLocation::FilesystemRoot)),
                ("//", Some(ProtectedLocation::FilesystemRoot)),
                ("//..", Some(ProtectedLocation::FilesystemRoot)),
                ("/home/alice", Some(ProtectedLocation::Home)),
                ("/home/alice/", Some(ProtectedLocation::Home)),
                ("/home/alice/.rocm/..", Some(ProtectedLocation::Home)),
                ("/home", Some(ProtectedLocation::ContainsHome)),
                ("/home/alice/.cache", None),
                ("/home/alicex", None),
                ("/usr/local", Some(ProtectedLocation::System)),
                ("/tmp/rocm", None),
            ];
            for (path, expected) in cases {
                assert_eq!(
                    runtime_protected_location_for_home(Path::new(path), home),
                    expected,
                    "{path}"
                );
            }
        }

        /// Root's home sits under a protected root; it is refused as a home,
        /// and what is inside it stays removable.
        #[test]
        fn a_root_users_home_is_refused_as_a_home() {
            let home = Some(Path::new("/root"));
            assert_eq!(
                runtime_protected_location_for_home(Path::new("/root"), home),
                Some(ProtectedLocation::Home)
            );
            assert_eq!(
                runtime_protected_location_for_home(Path::new("/root/.rocm"), home),
                None
            );
        }

        /// A home of `/` must not exempt the whole machine.
        #[test]
        fn a_home_at_the_filesystem_root_exempts_nothing() {
            let home = Some(Path::new("/"));
            assert_eq!(
                runtime_protected_location_for_home(Path::new("/etc"), home),
                Some(ProtectedLocation::System)
            );
            assert_eq!(
                runtime_protected_location_for_home(Path::new("/"), home),
                Some(ProtectedLocation::FilesystemRoot)
            );
        }

        /// The public gate refuses the real home, which it used to report as
        /// removable.
        #[test]
        fn the_public_gate_refuses_the_users_own_home() {
            let home = runtime_home_dir().expect("a home directory");
            assert!(
                runtime_protected_location(&home).is_some(),
                "{}",
                home.display()
            );
        }
    }
}
