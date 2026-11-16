// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! OpenMPI detection and cross-distro install planning.
//!
//! vLLM's ROCm wheels link against the OpenMPI runtime (`libmpi.so`) and use
//! `mpirun` for multi-process/multi-node execution. OpenMPI is a system library
//! that has no reliable, no-sudo, cross-distro Python wheel, so this module owns:
//!
//! * detecting whether a usable OpenMPI runtime is already present, and
//! * building an approval-gated, distro-aware system-package install plan.
//!
//! It also owns the related compatibility shims and checks for the other system
//! libraries the ROCm torch wheel needs on minimal hosts: a compiled
//! `libmpi_cxx.so.40` stub that supplies the legacy OpenMPI C++ binding symbols
//! OpenMPI 5.x dropped (see [`ensure_mpi_cxx_compat`]) and the runtime checks
//! plus install plans for the `libatomic.so.1` (see [`libatomic_present`] /
//! [`build_libatomic_install_plan`]) and `libnuma.so.1` (see [`libnuma_present`]
//! / [`build_libnuma_install_plan`]) runtimes. The ROCm SDK bundles numa only
//! under a renamed soname with rewritten symbol versions, which cannot satisfy
//! torch's `libnuma_1.2` binding, so the real numactl runtime is installed
//! rather than shimmed.
//!
//! The plan is never executed here; callers present it for explicit approval and
//! run it through their normal privileged-command flow (mirroring the native
//! driver-install plan). Detection is Linux/WSL only — native Windows vLLM is
//! unsupported, so the caller skips this path there.
//!
//! The distro-generic half of that planning — the package-manager model, the
//! plan and command types, reading os-release to plan with a builder, install
//! hints, the root/`sudo` checks and the `apt-get -s` helpers — lives in
//! `package_plan.rs` and is re-exported from here. This module keeps the
//! per-library detection, the builders (`build_openmpi_install_plan`,
//! `build_libatomic_install_plan`, `build_libnuma_install_plan`) and the hints
//! that name each runtime.

use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::process::Command;

// The generic package-manager planning lives in `package_plan.rs`. The public
// names are re-exported so `rocm_core::openmpi::...` paths keep resolving.
#[cfg(any(target_os = "linux", test))]
use crate::package_plan::install_hint_for_read;
pub use crate::package_plan::{
    InstallCommand, InstallHint, InstallPlanBuilder, SystemPackageInstallPlan, apt_simulate_argv,
    can_autoinstall, is_protected_rocm_package, parse_apt_simulate_removals,
    plan_for_os_release_at, plan_for_os_release_read, running_as_root,
};
pub(crate) use crate::package_plan::{PackageManager, resolve_package_manager};

/// Result of probing the host for an OpenMPI runtime.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenMpiStatus {
    /// Whether a usable OpenMPI runtime is available, meaning both `libmpi.so*`
    /// (what vLLM links against at import time) and the `mpirun` launcher (used
    /// for multi-process/multi-node execution) were located. A host with only
    /// one of the two is reported as not present so the warning/install path
    /// still runs.
    pub present: bool,
    /// Path to the discovered `libmpi.so*`, when known.
    pub libmpi_path: Option<PathBuf>,
    /// Path to the discovered `mpirun` launcher, when known.
    pub mpirun_path: Option<PathBuf>,
}

/// Candidate directories that hold OpenMPI shared libraries.
///
/// Covers distributions that install OpenMPI outside the default loader path
/// (notably RHEL-family layouts under `/usr/lib64/openmpi/lib`). Only existing
/// directories are returned.
pub fn openmpi_library_dirs() -> Vec<PathBuf> {
    const CANDIDATES: &[&str] = &[
        "/usr/lib64/openmpi/lib",
        "/usr/lib/x86_64-linux-gnu/openmpi/lib",
        "/usr/lib/openmpi/lib",
        "/usr/lib/aarch64-linux-gnu/openmpi/lib",
    ];
    CANDIDATES
        .iter()
        .map(PathBuf::from)
        .filter(|path| path.is_dir())
        .collect()
}

/// Probe the host for a usable OpenMPI runtime. Returns a default (not present)
/// status on non-Linux hosts, where this path is not exercised.
#[cfg(target_os = "linux")]
pub fn detect_openmpi() -> OpenMpiStatus {
    let libmpi_path = ldconfig_libmpi_path().or_else(scan_libmpi_paths);
    let mpirun_path = find_mpirun_path();
    OpenMpiStatus {
        present: runtime_present(libmpi_path.as_deref(), mpirun_path.as_deref()),
        libmpi_path,
        mpirun_path,
    }
}

/// Whether the located paths constitute a usable OpenMPI runtime.
///
/// A usable runtime needs both the shared library vLLM links against and the
/// `mpirun` launcher; a library-only (or launcher-only) partial install is not
/// considered present so the warning/auto-install path still runs.
// Only the Linux `detect_openmpi` path calls this at runtime; off Linux it is
// exercised solely by cross-platform unit tests.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) const fn runtime_present(
    libmpi_path: Option<&std::path::Path>,
    mpirun_path: Option<&std::path::Path>,
) -> bool {
    libmpi_path.is_some() && mpirun_path.is_some()
}

/// Non-Linux hosts do not exercise the OpenMPI install path.
#[cfg(not(target_os = "linux"))]
pub fn detect_openmpi() -> OpenMpiStatus {
    OpenMpiStatus::default()
}

#[cfg(target_os = "linux")]
fn ldconfig_libmpi_path() -> Option<PathBuf> {
    let output = Command::new("ldconfig").arg("-p").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_ldconfig_libmpi(&text)
}

/// Directories scanned for OpenMPI shared libraries that live outside the
/// default loader path (notably RHEL-family layouts under
/// `/usr/lib64/openmpi/lib`).
#[cfg(target_os = "linux")]
const LIBMPI_SCAN_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/lib64/openmpi/lib",
    "/usr/lib/x86_64-linux-gnu/openmpi/lib",
    "/usr/lib/openmpi/lib",
];

/// Return the path of the first entry across `dirs` whose file name starts with
/// `prefix`; directories that cannot be read are skipped.
///
/// Shared scan behind locating a versioned shared object (for example
/// `libmpi.so`, `libatomic.so.1`, or `libnuma.so.1`) across a set of candidate
/// library directories.
#[cfg(target_os = "linux")]
fn scan_dirs_for_prefix(dirs: &[&str], prefix: &str) -> Option<PathBuf> {
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with(prefix) {
                return Some(entry.path());
            }
        }
    }
    None
}

/// Standard system library directories searched for distro-provided runtime
/// objects such as `libatomic.so.1` and `libnuma.so.1`.
///
/// Distinct from [`LIBMPI_SCAN_DIRS`], which additionally probes the OpenMPI
/// subdirectories and omits `/lib64`.
#[cfg(target_os = "linux")]
const STANDARD_LIB_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib64",
    "/lib64",
    "/usr/lib",
];

/// Scan [`LIBMPI_SCAN_DIRS`] for the first shared library whose file name starts
/// with `name_prefix` (for example `libmpi.so`).
#[cfg(target_os = "linux")]
fn scan_for_shared_lib(name_prefix: &str) -> Option<PathBuf> {
    scan_dirs_for_prefix(LIBMPI_SCAN_DIRS, name_prefix)
}

#[cfg(target_os = "linux")]
fn scan_libmpi_paths() -> Option<PathBuf> {
    scan_for_shared_lib("libmpi.so")
}

#[cfg(target_os = "linux")]
fn find_mpirun_path() -> Option<PathBuf> {
    const EXTRA: &[&str] = &[
        "/usr/lib64/openmpi/bin/mpirun",
        "/usr/lib/x86_64-linux-gnu/openmpi/bin/mpirun",
    ];
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join("mpirun");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    EXTRA
        .iter()
        .map(PathBuf::from)
        .find(|candidate| candidate.is_file())
}

/// Parse the output of `ldconfig -p` and return the path of the first `libmpi.so*`
/// entry, if any.
// Only the Linux `ldconfig_libmpi_path` path calls this at runtime; off Linux it
// is exercised solely by cross-platform unit tests.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_ldconfig_libmpi(output: &str) -> Option<PathBuf> {
    for line in output.lines() {
        let line = line.trim();
        if !line.starts_with("libmpi.so") {
            continue;
        }
        let Some((_, path)) = line.split_once("=>") else {
            continue;
        };
        let path = path.trim();
        if !path.is_empty() {
            return Some(PathBuf::from(path));
        }
    }
    None
}

/// Soname of the legacy OpenMPI C++ bindings library torch needs.
///
/// torch's `libtorch_global_deps.so` lists it as `NEEDED`. It is the file name the
/// stub [`ensure_mpi_cxx_compat`] writes into a compat directory, and the only
/// name a real library is recognised under.
pub const MPI_CXX_STUB_NAME: &str = "libmpi_cxx.so.40";

/// Locate a real `libmpi_cxx.so.40` (the OpenMPI 4.x C++ bindings) in `dirs`.
///
/// Only that exact file name counts, and only when it resolves: torch needs the
/// `.so.40` soname, so a `libmpi_cxx.so.20` from an older OpenMPI, a bare
/// `libmpi_cxx.so` dev symlink or a dangling `libmpi_cxx.so.40` symlink cannot
/// satisfy it, and the stub is still required on such a host.
/// Returns `None` when no such library exists, which is the case on OpenMPI 5.x
/// (it removed the C++ bindings entirely).
#[cfg(target_os = "linux")]
fn find_libmpi_cxx_in<P: AsRef<Path>>(dirs: &[P]) -> Option<PathBuf> {
    dirs.iter()
        .map(|dir| dir.as_ref().join(MPI_CXX_STUB_NAME))
        .find(|candidate| candidate.exists())
}

/// Whether `link` already exists and resolves to `target`.
#[cfg(target_os = "linux")]
fn symlink_points_to(link: &Path, target: &Path) -> bool {
    std::fs::read_link(link).is_ok_and(|dest| dest == target)
}

/// Prebuilt `libmpi_cxx.so.40` stub defining the legacy OpenMPI C++ binding
/// symbols PyTorch references, compiled from `mpi_cxx_stub.cpp` by `build.rs`.
/// Empty when `build.rs` could not build it (no C++ compiler, or the compiler
/// failed; its cargo warning says which), in which case the shim is disabled.
#[cfg(target_os = "linux")]
const MPI_CXX_STUB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libmpi_cxx_stub.so"));

/// Write `bytes` to `compat_dir/name`, creating `compat_dir` as needed, and
/// return `compat_dir` on success. Idempotent: only rewrites when the file is
/// missing or differs (which also replaces a stale symlink left by older
/// rocm-cli versions). The file is marked loadable (mode `0o755`).
#[cfg(target_os = "linux")]
fn write_compat_file(compat_dir: &Path, name: &str, bytes: &[u8]) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;

    if std::fs::create_dir_all(compat_dir).is_err() {
        return None;
    }
    let path = compat_dir.join(name);
    let needs_write = match std::fs::read(&path) {
        Ok(existing) => existing != bytes,
        Err(_) => true,
    };
    if needs_write {
        // Remove first so a stale symlink is replaced rather than written through.
        let _ = std::fs::remove_file(&path);
        std::fs::write(&path, bytes).ok()?;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    }
    Some(compat_dir.to_path_buf())
}

/// Ensure PyTorch wheels built against OpenMPI 4.x can load on hosts that ship
/// OpenMPI 5.x (which removed the legacy MPI C++ bindings, `libmpi_cxx`).
///
/// PyTorch's `libtorch_global_deps.so` lists `libmpi_cxx.so.40` as a `NEEDED`
/// dependency *and* `libtorch_cpu.so` references a few MPI C++ binding symbols
/// (`MPI::Win::Free()`, `MPI::Datatype::Free()`, `MPI::Comm::Comm()`). OpenMPI 5
/// provides neither the soname nor those symbols, so `import torch` aborts —
/// first with `libmpi_cxx.so.40: cannot open shared object file`, and (once the
/// soname is satisfied) with `undefined symbol: _ZN3MPI...`. A symlink to the
/// real `libmpi.so` fixes only the first error, because the C library does not
/// export the C++ symbols.
///
/// Those C++ symbols are never *called* in single-node serving (the C MPI API,
/// resolved from the real `libmpi.so.40` that torch also `NEEDED`s, is what
/// actually runs), so this materializes a tiny stub `libmpi_cxx.so.40` — compiled
/// from C++ declarations of those members (`mpi_cxx_stub.cpp`, see `build.rs`)
/// and embedded — that merely *defines* the symbols so the dynamic loader can
/// resolve torch.
///
/// Returns `None` (no-op) when a real `libmpi_cxx.so.40` is already present
/// (OpenMPI 4.x), when no stub was embedded (`build.rs` could not build it), or
/// when the stub cannot be written. Otherwise it writes `libmpi_cxx.so.40` inside
/// `compat_dir` and returns `compat_dir` for the caller to add to the loader
/// path. The operation is idempotent and replaces a stale symlink left by older
/// rocm-cli versions.
#[cfg(target_os = "linux")]
pub fn ensure_mpi_cxx_compat(compat_dir: &Path) -> Option<PathBuf> {
    ensure_mpi_cxx_compat_with(compat_dir, LIBMPI_SCAN_DIRS, MPI_CXX_STUB)
}

/// [`ensure_mpi_cxx_compat`] with the directories searched for a real library
/// and the stub bytes passed in, so tests can drive every branch.
#[cfg(target_os = "linux")]
fn ensure_mpi_cxx_compat_with<P: AsRef<Path>>(
    compat_dir: &Path,
    scan_dirs: &[P],
    stub: &[u8],
) -> Option<PathBuf> {
    // A real C++ bindings library is present (OpenMPI 4.x); nothing to shim.
    if find_libmpi_cxx_in(scan_dirs).is_some() {
        return None;
    }
    // No stub embedded (`build.rs` could not build it); cannot synthesize the
    // C++ bindings here.
    if stub.is_empty() {
        return None;
    }
    write_compat_file(compat_dir, MPI_CXX_STUB_NAME, stub)
}

/// Whether the host has a real `libmpi_cxx.so.40`.
///
/// That makes the stub [`ensure_mpi_cxx_compat`] writes unnecessary. It tells that
/// case apart from the other reasons that function answers `None` (no stub
/// embedded, stub not writable), where an existing stub may still be in use. It
/// applies the same rule as [`ensure_mpi_cxx_compat`] (only the `.so.40` soname
/// torch needs counts), so a stub that function writes is never removed as stale.
#[cfg(target_os = "linux")]
pub fn real_libmpi_cxx_present() -> bool {
    find_libmpi_cxx_in(LIBMPI_SCAN_DIRS).is_some()
}

/// Whether `compat_dir` holds a `libmpi_cxx.so.40` stub that shadows a real library.
///
/// That is a stub an earlier run wrote, on a host that has since gained a real
/// `libmpi_cxx`. The caller passes whether the host has one, from
/// [`real_libmpi_cxx_present`]. For a caller that puts `compat_dir` on a loader
/// path and may not write.
pub fn mpi_cxx_stub_shadows_real_library(compat_dir: &Path, real_libmpi_cxx_present: bool) -> bool {
    real_libmpi_cxx_present
        && compat_dir
            .join(MPI_CXX_STUB_NAME)
            .symlink_metadata()
            .is_ok()
}

/// Remove the stub [`mpi_cxx_stub_shadows_real_library`] describes.
///
/// A no-op when the host has no real `libmpi_cxx`, because then the stub may be the
/// library torch is loading (see [`real_libmpi_cxx_present`]), and when no stub is
/// there. For a caller that is about to put `compat_dir` on a loader path.
pub fn remove_stale_mpi_cxx_stub(compat_dir: &Path, real_libmpi_cxx_present: bool) {
    if real_libmpi_cxx_present {
        let _ = std::fs::remove_file(compat_dir.join(MPI_CXX_STUB_NAME));
    }
}

/// Non-Linux hosts have no stub to tell apart.
#[cfg(not(target_os = "linux"))]
pub const fn real_libmpi_cxx_present() -> bool {
    false
}

/// Non-Linux hosts never need the OpenMPI C++ bindings shim.
#[cfg(not(target_os = "linux"))]
pub const fn ensure_mpi_cxx_compat(_compat_dir: &std::path::Path) -> Option<PathBuf> {
    None
}

/// Create (idempotently) a `link_name` symlink in `compat_dir` pointing at
/// `target`, returning `compat_dir` on success.
///
/// This is a generic symlink-based shim helper for managed-runtime libraries on
/// hosts whose system or bundled library uses a different soname. It is used for
/// the amd-smi link (see `ensure_amd_smi_compat`). The OpenMPI C++ bindings shim
/// no longer uses this path (it materializes a compiled `libmpi_cxx.so.40` stub
/// via [`ensure_mpi_cxx_compat`]), and libnuma is deliberately *not* shimmed —
/// the real numactl runtime is installed instead.
/// Returns `None` when `target` does not exist or the symlink cannot be created.
#[cfg(target_os = "linux")]
pub fn ensure_compat_symlink(compat_dir: &Path, link_name: &str, target: &Path) -> Option<PathBuf> {
    if !target.exists() {
        return None;
    }
    if std::fs::create_dir_all(compat_dir).is_err() {
        return None;
    }
    let link = compat_dir.join(link_name);
    if symlink_points_to(&link, target) {
        return Some(compat_dir.to_path_buf());
    }
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(target, &link)
        .ok()
        .map(|()| compat_dir.to_path_buf())
}

/// Non-Linux hosts do not create runtime library shims.
#[cfg(not(target_os = "linux"))]
pub const fn ensure_compat_symlink(
    _compat_dir: &std::path::Path,
    _link_name: &str,
    _target: &std::path::Path,
) -> Option<PathBuf> {
    None
}

/// Whether `ldconfig -p` reports a shared library with the exact given soname.
///
/// Used to skip a compatibility shim when the loader can already resolve the
/// library, and to detect whether a required system library (such as
/// `libatomic.so.1`) is installed. Always `false` off Linux or when `ldconfig`
/// is absent.
#[cfg(target_os = "linux")]
pub fn ldconfig_has_soname(soname: &str) -> bool {
    let Ok(output) = Command::new("ldconfig").arg("-p").output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .any(|line| line.split_whitespace().next() == Some(soname))
}

/// Always `false` off Linux, where the loader-path shim is not exercised.
#[cfg(not(target_os = "linux"))]
pub const fn ldconfig_has_soname(_soname: &str) -> bool {
    false
}

/// Whether the `libatomic.so.1` runtime library is available to the dynamic
/// loader.
///
/// PyTorch's ROCm wheels link `libatomic.so.1` (GCC's atomic-operations runtime)
/// as a `NEEDED` dependency, so `import torch` aborts with `libatomic.so.1:
/// cannot open shared object file` when it is missing. Unlike `libnuma`, the
/// ROCm SDK does not bundle libatomic, so there is nothing to shim — it must be
/// installed from the distribution's package manager (see
/// [`build_libatomic_install_plan`]). Minimal container images (notably RHEL UBI)
/// ship only GCC's `libatomic.so` linker script, not the runtime `.so.1`.
///
/// Always `true` off Linux, where this path is not exercised.
#[cfg(target_os = "linux")]
pub fn libatomic_present() -> bool {
    ldconfig_has_soname("libatomic.so.1") || scan_libatomic_path().is_some()
}

/// Non-Linux hosts do not exercise the libatomic dependency path.
#[cfg(not(target_os = "linux"))]
pub const fn libatomic_present() -> bool {
    true
}

/// Locate a real `libatomic.so.1*` shared object in the standard library
/// directories. GCC's `/usr/lib/gcc/.../libatomic.so` is only a linker script
/// (`INPUT(...)`), not a loadable object, so it is intentionally not searched.
#[cfg(target_os = "linux")]
fn scan_libatomic_path() -> Option<PathBuf> {
    scan_dirs_for_prefix(STANDARD_LIB_DIRS, "libatomic.so.1")
}

/// Whether a real system `libnuma.so.1` is resolvable by the dynamic loader.
///
/// PyTorch's ROCm `libc10.so` lists `libnuma.so.1` as a `NEEDED` dependency and
/// binds the versioned symbols `libnuma_1.1` / `libnuma_1.2` from upstream
/// numactl. TheRock *does* bundle numa in the ROCm SDK sysdeps, but under the
/// renamed soname `librocm_sysdeps_numa.so.1` whose version nodes are rewritten
/// to `AMDROCM_SYSDEPS_1.0_libnuma_*`. Those renamed versions cannot satisfy the
/// plain `libnuma_1.2` symbol torch needs, so a symlink to the bundled library
/// fails at load with `version 'libnuma_1.2' not found`. The real numactl
/// runtime must therefore be installed from the distribution's package manager
/// (see [`build_libnuma_install_plan`]); it is intentionally not shimmed.
///
/// Always `true` off Linux, where this path is not exercised.
#[cfg(target_os = "linux")]
pub fn libnuma_present() -> bool {
    ldconfig_has_soname("libnuma.so.1") || scan_libnuma_path().is_some()
}

/// Non-Linux hosts do not exercise the libnuma dependency path.
#[cfg(not(target_os = "linux"))]
pub const fn libnuma_present() -> bool {
    true
}

/// Locate a real `libnuma.so.1*` shared object in the standard system library
/// directories. The ROCm SDK's bundled `librocm_sysdeps_numa.so.1` lives outside
/// these directories (inside the Python site-packages tree) and uses renamed
/// symbol versions, so it is intentionally never matched here.
#[cfg(target_os = "linux")]
fn scan_libnuma_path() -> Option<PathBuf> {
    scan_dirs_for_prefix(STANDARD_LIB_DIRS, "libnuma.so.1")
}

/// Build an approval-gated OpenMPI install plan for a distribution identity.
///
/// `os_id` is the `/etc/os-release` `ID` field and `id_like` is the (possibly
/// empty) `ID_LIKE` field. Matching is case-insensitive.
pub fn build_openmpi_install_plan(os_id: &str, id_like: &str) -> SystemPackageInstallPlan {
    let os_id = os_id.trim().to_ascii_lowercase();
    let id_like = id_like.trim().to_ascii_lowercase();

    let Some(manager) = resolve_package_manager(&os_id, &id_like) else {
        return SystemPackageInstallPlan {
            supported: false,
            package_manager: None,
            packages: Vec::new(),
            commands: Vec::new(),
            preflight_checks: Vec::new(),
            reason: format!(
                "Could not map distribution (ID={}) to a known package manager; install the OpenMPI runtime manually (e.g. your distro's `openmpi` / `libopenmpi` package providing libmpi.so and mpirun).",
                if os_id.is_empty() {
                    "<unknown>"
                } else {
                    &os_id
                }
            ),
        };
    };

    let (packages, commands, reason) = match manager {
        PackageManager::Apt => (
            // `openmpi-bin` provides `mpirun` and pulls in the matching OpenMPI
            // runtime library; `libopenmpi-dev` provides the unversioned
            // `libmpi.so` and depends on the correct runtime package across
            // releases. Both are release-agnostic names, so they keep working
            // across the Debian/Ubuntu `t64` ABI transition where the runtime
            // package was renamed `libopenmpi3` -> `libopenmpi3t64`.
            vec!["openmpi-bin".to_owned(), "libopenmpi-dev".to_owned()],
            vec![
                InstallCommand::sudo(&["apt-get", "update"]),
                InstallCommand::sudo(&[
                    "apt-get",
                    "install",
                    "-y",
                    "openmpi-bin",
                    "libopenmpi-dev",
                ]),
            ],
            "Install the OpenMPI runtime (libmpi.so) and mpirun that vLLM's ROCm wheels require. Requires root via apt; approve before execution.".to_owned(),
        ),
        PackageManager::Dnf => (
            // Only the base `openmpi` package is required: it provides the
            // runtime library (`/usr/lib64/openmpi/lib/libmpi.so.*`) and the
            // launcher (`/usr/lib64/openmpi/bin/mpirun`) that vLLM needs. The
            // `openmpi-devel` package (headers, `mpicc`, the unversioned
            // `libmpi.so` symlink) is *not* needed at runtime and lives in the
            // CodeReady Builder (CRB / PowerTools) repository, which is disabled
            // by default on RHEL. Requiring it previously made the whole `dnf`
            // transaction fail with "No match for argument: openmpi-devel" on
            // stock RHEL hosts, so it is intentionally omitted here.
            vec!["openmpi".to_owned()],
            vec![InstallCommand::sudo(&["dnf", "install", "-y", "openmpi"])],
            "Install the OpenMPI runtime that vLLM's ROCm wheels require. Requires root via dnf; approve before execution. Note: RHEL-family packages install OpenMPI under /usr/lib64/openmpi (use `module load mpi/openmpi-x86_64` for an interactive shell); rocm-cli adds this directory to the vLLM launch library path automatically.".to_owned(),
        ),
        PackageManager::Zypper => (
            vec!["openmpi4".to_owned(), "openmpi4-devel".to_owned()],
            vec![InstallCommand::sudo(&[
                "zypper",
                "install",
                "-y",
                "openmpi4",
                "openmpi4-devel",
            ])],
            "Install the OpenMPI runtime that vLLM's ROCm wheels require. Requires root via zypper; approve before execution. If openmpi4 is unavailable, substitute your distribution's current openmpi package.".to_owned(),
        ),
        PackageManager::Pacman => (
            vec!["openmpi".to_owned()],
            vec![InstallCommand::sudo(&[
                "pacman",
                "-S",
                "--needed",
                "--noconfirm",
                "openmpi",
            ])],
            "Install the OpenMPI runtime that vLLM's ROCm wheels require. Requires root via pacman; approve before execution.".to_owned(),
        ),
    };

    SystemPackageInstallPlan {
        supported: true,
        package_manager: Some(manager.as_str().to_owned()),
        packages,
        commands,
        preflight_checks: vec![
            "root access: run as root, or ensure `sudo -v` succeeds before approval".to_owned(),
            "`sudo` command is available when not running as root".to_owned(),
            format!("`{}` package manager is available", manager.as_str()),
        ],
        reason,
    }
}

/// Build an approval-gated plan for installing the `libatomic` runtime that
/// PyTorch's ROCm wheels require, for a distribution identity.
///
/// Arguments mirror [`build_openmpi_install_plan`]. Unlike OpenMPI, libatomic is
/// not bundled by the ROCm SDK and cannot be shimmed, so missing hosts must
/// install it from the package manager. Arch-family hosts ship libatomic as part
/// of `gcc-libs` (always present), so no install is planned there.
pub fn build_libatomic_install_plan(os_id: &str, id_like: &str) -> SystemPackageInstallPlan {
    let os_id = os_id.trim().to_ascii_lowercase();
    let id_like = id_like.trim().to_ascii_lowercase();

    let Some(manager) = resolve_package_manager(&os_id, &id_like) else {
        return SystemPackageInstallPlan {
            supported: false,
            package_manager: None,
            packages: Vec::new(),
            commands: Vec::new(),
            preflight_checks: Vec::new(),
            reason: format!(
                "Could not map distribution (ID={}) to a known package manager; install the libatomic runtime manually (your distro's `libatomic` / `libatomic1` package providing libatomic.so.1).",
                if os_id.is_empty() {
                    "<unknown>"
                } else {
                    &os_id
                }
            ),
        };
    };

    let (packages, commands): (Vec<String>, Vec<InstallCommand>) = match manager {
        PackageManager::Apt => (
            vec!["libatomic1".to_owned()],
            vec![
                InstallCommand::sudo(&["apt-get", "update"]),
                InstallCommand::sudo(&["apt-get", "install", "-y", "libatomic1"]),
            ],
        ),
        PackageManager::Dnf => (
            vec!["libatomic".to_owned()],
            vec![InstallCommand::sudo(&["dnf", "install", "-y", "libatomic"])],
        ),
        PackageManager::Zypper => (
            vec!["libatomic1".to_owned()],
            vec![InstallCommand::sudo(&[
                "zypper",
                "install",
                "-y",
                "libatomic1",
            ])],
        ),
        // Arch ships libatomic inside `gcc-libs`, which is part of the base
        // install, so there is nothing to install separately.
        PackageManager::Pacman => (Vec::new(), Vec::new()),
    };

    if packages.is_empty() {
        return SystemPackageInstallPlan {
            supported: false,
            package_manager: Some(manager.as_str().to_owned()),
            packages,
            commands,
            preflight_checks: Vec::new(),
            reason: "libatomic ships with the base toolchain on this distribution; no separate install is required.".to_owned(),
        };
    }

    SystemPackageInstallPlan {
        supported: true,
        package_manager: Some(manager.as_str().to_owned()),
        packages,
        commands,
        preflight_checks: vec![
            "root access: run as root, or ensure `sudo -v` succeeds before approval".to_owned(),
            "`sudo` command is available when not running as root".to_owned(),
            format!("`{}` package manager is available", manager.as_str()),
        ],
        reason: "Install the libatomic runtime (libatomic.so.1) that vLLM's ROCm torch wheel links against. Requires root; approve before execution.".to_owned(),
    }
}

/// Build an approval-gated plan for installing the real `libnuma` runtime that
/// PyTorch's ROCm wheels require, for a distribution identity.
///
/// Arguments mirror [`build_openmpi_install_plan`]. Although the ROCm SDK bundles
/// numa, it does so under a renamed soname with rewritten symbol versions that
/// cannot satisfy torch's `libnuma_1.2` binding (see [`libnuma_present`]), so the
/// upstream numactl runtime must be installed from the package manager. Unlike
/// libatomic, numactl is *not* part of the Arch base install, so a pacman plan is
/// produced there as well.
pub fn build_libnuma_install_plan(os_id: &str, id_like: &str) -> SystemPackageInstallPlan {
    let os_id = os_id.trim().to_ascii_lowercase();
    let id_like = id_like.trim().to_ascii_lowercase();

    let Some(manager) = resolve_package_manager(&os_id, &id_like) else {
        return SystemPackageInstallPlan {
            supported: false,
            package_manager: None,
            packages: Vec::new(),
            commands: Vec::new(),
            preflight_checks: Vec::new(),
            reason: format!(
                "Could not map distribution (ID={}) to a known package manager; install the libnuma runtime manually (your distro's `numactl-libs` / `libnuma1` package providing libnuma.so.1).",
                if os_id.is_empty() {
                    "<unknown>"
                } else {
                    &os_id
                }
            ),
        };
    };

    let (packages, commands): (Vec<String>, Vec<InstallCommand>) = match manager {
        PackageManager::Apt => (
            vec!["libnuma1".to_owned()],
            vec![
                InstallCommand::sudo(&["apt-get", "update"]),
                InstallCommand::sudo(&["apt-get", "install", "-y", "libnuma1"]),
            ],
        ),
        PackageManager::Dnf => (
            vec!["numactl-libs".to_owned()],
            vec![InstallCommand::sudo(&[
                "dnf",
                "install",
                "-y",
                "numactl-libs",
            ])],
        ),
        PackageManager::Zypper => (
            vec!["libnuma1".to_owned()],
            vec![InstallCommand::sudo(&[
                "zypper", "install", "-y", "libnuma1",
            ])],
        ),
        PackageManager::Pacman => (
            vec!["numactl".to_owned()],
            vec![InstallCommand::sudo(&[
                "pacman",
                "-S",
                "--needed",
                "--noconfirm",
                "numactl",
            ])],
        ),
    };

    SystemPackageInstallPlan {
        supported: true,
        package_manager: Some(manager.as_str().to_owned()),
        packages,
        commands,
        preflight_checks: vec![
            "root access: run as root, or ensure `sudo -v` succeeds before approval".to_owned(),
            "`sudo` command is available when not running as root".to_owned(),
            format!("`{}` package manager is available", manager.as_str()),
        ],
        reason: "Install the real numactl runtime (libnuma.so.1, providing the libnuma_1.2 symbols) that PyTorch's ROCm wheel links against. The ROCm SDK's bundled numa uses renamed symbol versions and cannot satisfy this. Requires root; approve before execution.".to_owned(),
    }
}

const OPENMPI_MANUAL_HINT: &str = "install your distribution's OpenMPI runtime package (providing libmpi.so / libmpi_cxx.so and mpirun)";
const LIBATOMIC_MANUAL_HINT: &str =
    "install your distribution's libatomic runtime package (providing libatomic.so.1)";
const LIBNUMA_MANUAL_HINT: &str =
    "install your distribution's numactl runtime package (providing libnuma.so.1)";

/// Build a short, distro-aware hint describing how to install the OpenMPI
/// runtime that vLLM requires, for embedding in user-facing error messages.
///
/// On Linux it reads `/etc/os-release` (falling back to `/usr/lib/os-release`
/// per `os-release(5)`) and returns the package-manager command
/// from [`build_openmpi_install_plan`] when the distribution is recognized,
/// otherwise a generic instruction. Off Linux it returns a generic message,
/// since the OpenMPI path is not exercised there.
/// [`InstallHint::or`] offers an automatic install only when that plan
/// installs something.
pub fn install_hint() -> InstallHint {
    #[cfg(target_os = "linux")]
    {
        install_hint_for_read(
            &crate::hardware_root::real_os_release(),
            build_openmpi_install_plan,
            OPENMPI_MANUAL_HINT,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        InstallHint {
            text: OPENMPI_MANUAL_HINT.to_owned(),
            plan_installs: false,
        }
    }
}

/// Build a short, distro-aware hint describing how to install the `libatomic`
/// runtime that vLLM requires, for embedding in user-facing error messages.
///
/// On Linux it reads `/etc/os-release` (falling back to `/usr/lib/os-release`
/// per `os-release(5)`) and returns the package-manager command
/// from [`build_libatomic_install_plan`] when the distribution is recognized,
/// otherwise a generic instruction. Off Linux it returns a generic message.
/// [`InstallHint::or`] offers an automatic install only when that plan
/// installs something.
pub fn libatomic_install_hint() -> InstallHint {
    #[cfg(target_os = "linux")]
    {
        install_hint_for_read(
            &crate::hardware_root::real_os_release(),
            build_libatomic_install_plan,
            LIBATOMIC_MANUAL_HINT,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        InstallHint {
            text: LIBATOMIC_MANUAL_HINT.to_owned(),
            plan_installs: false,
        }
    }
}

/// Build a short, distro-aware hint describing how to install the real `libnuma`
/// runtime that PyTorch requires, for embedding in user-facing error messages.
///
/// On Linux it reads `/etc/os-release` (falling back to `/usr/lib/os-release`
/// per `os-release(5)`) and returns the package-manager command
/// from [`build_libnuma_install_plan`] when the distribution is recognized,
/// otherwise a generic instruction. Off Linux it returns a generic message.
/// [`InstallHint::or`] offers an automatic install only when that plan
/// installs something.
pub fn libnuma_install_hint() -> InstallHint {
    #[cfg(target_os = "linux")]
    {
        install_hint_for_read(
            &crate::hardware_root::real_os_release(),
            build_libnuma_install_plan,
            LIBNUMA_MANUAL_HINT,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        InstallHint {
            text: LIBNUMA_MANUAL_HINT.to_owned(),
            plan_installs: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_libmpi_from_ldconfig() {
        let output = "\tlibm.so.6 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libm.so.6\n\tlibmpi.so.40 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libmpi.so.40\n";
        assert_eq!(
            parse_ldconfig_libmpi(output),
            Some(PathBuf::from("/usr/lib/x86_64-linux-gnu/libmpi.so.40"))
        );
    }

    #[test]
    fn runtime_present_requires_both_libmpi_and_mpirun() {
        let lib = PathBuf::from("/usr/lib/x86_64-linux-gnu/libmpi.so.40");
        let run = PathBuf::from("/usr/bin/mpirun");
        // Both present -> usable runtime.
        assert!(runtime_present(Some(&lib), Some(&run)));
        // Library only (e.g. runtime package without launcher) -> not usable.
        assert!(!runtime_present(Some(&lib), None));
        // Launcher only -> not usable.
        assert!(!runtime_present(None, Some(&run)));
        // Neither -> not usable.
        assert!(!runtime_present(None, None));
    }

    #[test]
    fn install_hint_is_non_empty_and_actionable() {
        // The hint is embedded in the serve preflight error, so it must always
        // give the user something to act on regardless of host distribution.
        let hint = install_hint().text;
        assert!(!hint.trim().is_empty());
        assert!(hint.to_ascii_lowercase().contains("install"));
    }

    /// Every builder, as the package plans and hints call it.
    const BUILDERS: [(&str, InstallPlanBuilder, &str); 3] = [
        ("openmpi", build_openmpi_install_plan, OPENMPI_MANUAL_HINT),
        (
            "libatomic",
            build_libatomic_install_plan,
            LIBATOMIC_MANUAL_HINT,
        ),
        ("libnuma", build_libnuma_install_plan, LIBNUMA_MANUAL_HINT),
    ];

    /// The commands a hint names, joined as the hint joins them.
    fn joined_commands(plan: &SystemPackageInstallPlan) -> String {
        plan.commands
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" && ")
    }

    /// The plan comes from the file's `ID` — and from `ID_LIKE` when `ID` names
    /// a derivative — read as `sh` reads them: single quotes, and the last of
    /// a duplicated key. The derivatives include a multi-word `ID_LIKE`, which
    /// only resolves when `ID` and `ID_LIKE` reach the builder in that order.
    #[test]
    fn a_plan_is_built_for_the_distribution_the_file_declares() {
        for (label, build, _) in BUILDERS {
            let apt = build("ubuntu", "");
            let dnf = build("fedora", "");
            assert_ne!(apt.package_manager, dnf.package_manager, "{label}");
            assert!(dnf.supported && !dnf.commands.is_empty(), "{label}");
            for (text, expected) in [
                ("ID='ubuntu'\n", &apt),
                ("ID=fedora\nID=ubuntu\n", &apt),
                // A derivative `ID` resolves through `ID_LIKE`.
                ("ID=derivative\nID_LIKE='fedora'\n", &dnf),
                ("ID=derivative\nID_LIKE=\"rhel fedora\"\n", &dnf),
            ] {
                assert_eq!(
                    &plan_for_os_release_read(&crate::hardware_root::OsRelease::found(text), build),
                    expected,
                    "{label}: {text:?}"
                );
                // And the hint names exactly the commands the plan would run.
                assert_eq!(
                    install_hint_for_read(
                        &crate::hardware_root::OsRelease::found(text),
                        build,
                        "manual"
                    ),
                    InstallHint {
                        text: format!("install it with `{}`", joined_commands(expected)),
                        plan_installs: true,
                    },
                    "{label}: {text:?}"
                );
            }
            assert_eq!(
                install_hint_for_read(
                    &crate::hardware_root::OsRelease::found("ID=plan9\n"),
                    build,
                    "manual"
                ),
                InstallHint {
                    text: "manual".to_owned(),
                    plan_installs: false,
                },
                "{label}"
            );
        }
    }

    /// Each public hint uses its own runtime's builder and manual advice,
    /// against fixed text rather than the host's file.
    #[test]
    fn each_hint_names_its_own_runtime() {
        let apt = |packages: &str| {
            format!("install it with `sudo apt-get update && sudo apt-get install -y {packages}`")
        };
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=ubuntu\n"),
                build_openmpi_install_plan,
                OPENMPI_MANUAL_HINT
            )
            .text,
            apt("openmpi-bin libopenmpi-dev")
        );
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=ubuntu\n"),
                build_libatomic_install_plan,
                LIBATOMIC_MANUAL_HINT
            )
            .text,
            apt("libatomic1")
        );
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=ubuntu\n"),
                build_libnuma_install_plan,
                LIBNUMA_MANUAL_HINT
            )
            .text,
            apt("libnuma1")
        );
        // And each one's own manual advice for a distribution it cannot map.
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=plan9\n"),
                build_openmpi_install_plan,
                OPENMPI_MANUAL_HINT
            )
            .text,
            "install your distribution's OpenMPI runtime package \
             (providing libmpi.so / libmpi_cxx.so and mpirun)"
        );
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=plan9\n"),
                build_libatomic_install_plan,
                LIBATOMIC_MANUAL_HINT
            )
            .text,
            "install your distribution's libatomic runtime package (providing libatomic.so.1)"
        );
        assert_eq!(
            install_hint_for_read(
                &crate::hardware_root::OsRelease::found("ID=plan9\n"),
                build_libnuma_install_plan,
                LIBNUMA_MANUAL_HINT
            )
            .text,
            "install your distribution's numactl runtime package (providing libnuma.so.1)"
        );
    }

    /// [`install_hint_for_read`] and [`plan_for_os_release_read`] report a
    /// file that exists but could not be read as itself, not as an unknown
    /// distribution — the gap `install_hint_for_at`/`plan_for_os_release_at`
    /// alone cannot close, since by the time they see `text` the distinction
    /// between "absent" and "unreadable" is already lost.
    #[test]
    fn an_unreadable_file_is_reported_as_itself_not_an_unknown_distribution() {
        let read = crate::hardware_root::OsRelease::Unreadable {
            path: "/usr/lib/os-release",
            error: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
        };
        let hint = install_hint_for_read(&read, build_openmpi_install_plan, OPENMPI_MANUAL_HINT);
        assert_eq!(
            hint.text,
            format!(
                "{OPENMPI_MANUAL_HINT}; /usr/lib/os-release could not be read: denied, so the \
                 distribution cannot be read"
            )
        );
        assert!(!hint.plan_installs);

        let plan = plan_for_os_release_read(&read, build_openmpi_install_plan);
        assert!(!plan.supported);
        assert!(plan.commands.is_empty());
        assert!(
            plan.reason
                .starts_with("/usr/lib/os-release could not be read: denied"),
            "{}",
            plan.reason
        );
    }

    /// `install_hint_for_read`/`plan_for_os_release_read` are the one seam
    /// `hardware_root::real_os_release()` hands its result to, from here and
    /// from every caller in the `rocm` binary, so reverting any of them back to
    /// a raw `/etc/os-release` read is a type error, not a silent regression.
    /// This still pins the behaviour at the seam itself: an `OsRelease` that
    /// says the fallback path was read produces the same plan and hint a
    /// primary-path read with the same content would.
    #[test]
    fn a_fallback_read_plans_and_hints_exactly_like_a_primary_read() {
        let fallback = crate::hardware_root::OsRelease::Found {
            path: "/usr/lib/os-release",
            text: "ID=ubuntu\n".to_owned(),
        };
        let primary = crate::hardware_root::OsRelease::found("ID=ubuntu\n");

        assert_eq!(
            plan_for_os_release_read(&fallback, build_openmpi_install_plan),
            plan_for_os_release_read(&primary, build_openmpi_install_plan),
        );
        assert_eq!(
            install_hint_for_read(&fallback, build_openmpi_install_plan, OPENMPI_MANUAL_HINT),
            install_hint_for_read(&primary, build_openmpi_install_plan, OPENMPI_MANUAL_HINT),
        );
        assert_eq!(
            install_hint_for_read(&fallback, build_openmpi_install_plan, OPENMPI_MANUAL_HINT).text,
            "install it with `sudo apt-get update && sudo apt-get install -y openmpi-bin libopenmpi-dev`"
        );
    }

    /// The message and the plan it describes, together: an unreadable file
    /// plans nothing, and both the plan's reason and the hint name the line
    /// and what to change on it, rather than blaming an unknown distribution.
    /// The hint does not offer the automatic install, because the plan that
    /// install runs is this one, and it has no commands.
    #[test]
    fn an_unreadable_file_plans_nothing_and_names_its_line() {
        let text = "ID=ubuntu\nexport ID=debian\n";
        for (label, build, manual) in BUILDERS {
            let plan =
                plan_for_os_release_read(&crate::hardware_root::OsRelease::found(text), build);
            assert!(!plan.supported, "{label}");
            assert_eq!(plan.package_manager, None, "{label}");
            assert!(plan.commands.is_empty(), "{label}");
            assert!(plan.packages.is_empty(), "{label}");
            assert!(
                plan.reason.starts_with(
                    "/etc/os-release line 2 is not a plain assignment: \"export ID=debian\", \
                     so the distribution cannot be read; to fix it, remove that line or \
                     rewrite it as NAME=value. Could not map distribution"
                ),
                "{label}: {}",
                plan.reason
            );
            let hint =
                install_hint_for_read(&crate::hardware_root::OsRelease::found(text), build, manual);
            assert_eq!(
                hint,
                InstallHint {
                    text: format!(
                        "{manual}; /etc/os-release line 2 is not a plain assignment: \
                         \"export ID=debian\", so the distribution cannot be read; to fix it, \
                         remove that line or rewrite it as NAME=value"
                    ),
                    plan_installs: false,
                },
                "{label}"
            );
            assert_eq!(hint.or("rerun with --yes"), hint.text, "{label}");
        }
    }

    /// The same malformed line as
    /// [`an_unreadable_file_plans_nothing_and_names_its_line`], but read
    /// through the fallback path: both the plan's reason and the hint must
    /// name `/usr/lib/os-release`, not `/etc/os-release`. Every malformed-line
    /// test before this one went through either the bare, hardcoded-`/etc`
    /// functions or [`crate::hardware_root::OsRelease::found`] (which also
    /// hardcodes `/etc/os-release`), so a regression that hardcoded the path
    /// back into `plan_for_os_release_read`/`install_hint_for_read` would
    /// have passed every one of them.
    #[test]
    fn a_fallback_reads_malformed_line_names_the_fallback_path() {
        let read = crate::hardware_root::OsRelease::Found {
            path: "/usr/lib/os-release",
            text: "ID=ubuntu\nexport ID=debian\n".to_owned(),
        };
        for (label, build, manual) in BUILDERS {
            let plan = plan_for_os_release_read(&read, build);
            assert!(!plan.supported, "{label}");
            assert!(
                plan.reason.starts_with(
                    "/usr/lib/os-release line 2 is not a plain assignment: \
                     \"export ID=debian\", so the distribution cannot be read; to fix \
                     it, remove that line or rewrite it as NAME=value. Could not map \
                     distribution"
                ),
                "{label}: {}",
                plan.reason
            );

            let hint = install_hint_for_read(&read, build, manual);
            assert_eq!(
                hint.text,
                format!(
                    "{manual}; /usr/lib/os-release line 2 is not a plain assignment: \
                     \"export ID=debian\", so the distribution cannot be read; to fix it, \
                     remove that line or rewrite it as NAME=value"
                ),
                "{label}"
            );
            assert!(!hint.plan_installs, "{label}");
        }
    }

    /// An automatic install is offered exactly when the plan it would run
    /// installs something: for a recognised distribution, and not for an
    /// unknown one or an unreadable file.
    #[test]
    fn the_automatic_install_is_offered_only_when_its_plan_installs() {
        for (label, build, manual) in BUILDERS {
            for text in [
                "ID=ubuntu\n",
                "ID=plan9\n",
                "ID=ubuntu\nNAME=a b\n",
                "ID=ubuntu\r\n",
            ] {
                let plan =
                    plan_for_os_release_read(&crate::hardware_root::OsRelease::found(text), build);
                let hint = install_hint_for_read(
                    &crate::hardware_root::OsRelease::found(text),
                    build,
                    manual,
                );
                let offered = hint.or("rerun with --yes");
                let installs = plan.supported && !plan.commands.is_empty();
                assert_eq!(
                    offered.ends_with(", or rerun with --yes"),
                    installs,
                    "{label}: {text:?}: {offered}"
                );
                assert_eq!(hint.plan_installs, installs, "{label}: {text:?}");
            }
        }
        // The unreadable cases say what to change on the line.
        let crlf = install_hint_for_read(
            &crate::hardware_root::OsRelease::found("ID=ubuntu\r\n"),
            build_openmpi_install_plan,
            "manual",
        );
        assert!(
            crlf.text.ends_with(
                "to fix it, save the file with LF line endings and no control characters"
            ),
            "{}",
            crlf.text
        );
        let unquoted = install_hint_for_read(
            &crate::hardware_root::OsRelease::found("NAME=a b\n"),
            build_openmpi_install_plan,
            "manual",
        );
        assert!(
            unquoted
                .text
                .ends_with("to fix it, put that line's value in single quotes"),
            "{}",
            unquoted.text
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn install_mpi_cxx_symlink_creates_idempotent_link() {
        use std::fs;

        let base = std::env::temp_dir().join(format!(
            "rocm-openmpi-compat-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&base);
        let target = base.join("libmpi.so.40");
        let compat = base.join("compat");
        fs::create_dir_all(&base).unwrap();
        fs::write(&target, b"fake").unwrap();

        // First call creates the shim and returns the compat directory.
        let dir =
            ensure_compat_symlink(&compat, "libmpi_cxx.so.40", &target).expect("symlink created");
        assert_eq!(dir, compat);
        let link = compat.join("libmpi_cxx.so.40");
        assert!(symlink_points_to(&link, &target));
        // The link resolves to the real target contents.
        assert_eq!(fs::read(&link).unwrap(), b"fake");

        // Second call is idempotent and still reports success.
        let dir_again =
            ensure_compat_symlink(&compat, "libmpi_cxx.so.40", &target).expect("idempotent");
        assert_eq!(dir_again, compat);
        assert!(symlink_points_to(&link, &target));

        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ensure_compat_symlink_skips_missing_target() {
        let base = std::env::temp_dir().join(format!(
            "rocm-compat-missing-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let missing_target = base.join("does-not-exist.so");
        let compat = base.join("compat");
        // No shim is created when the target does not exist.
        assert_eq!(
            ensure_compat_symlink(&compat, "libmpi_cxx.so.40", &missing_target),
            None
        );
        assert!(!compat.join("libmpi_cxx.so.40").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Every symbol the stub must define: the ones `libtorch_cpu.so` from the
    /// ROCm torch wheel leaves undefined that the OpenMPI 5.x `libmpi.so` does
    /// not provide. To regenerate, run `nm -D --undefined-only` on that
    /// `libtorch_cpu.so` and keep the `_ZN3MPI*` and `ompi_*` names that
    /// `nm -D --defined-only` on the host's `libmpi.so.40` does not list.
    #[cfg(target_os = "linux")]
    const EXPECTED_MPI_CXX_STUB_SYMBOLS: &[&str] = &[
        "_ZN3MPI3Win4FreeEv",
        "_ZN3MPI4CommC1Ev",
        "_ZN3MPI4CommC2Ev",
        "_ZN3MPI8Datatype4FreeEv",
        "ompi_mpi_cxx_op_intercept",
        "ompi_op_set_cxx_callback",
    ];

    /// What the dynamic loader sees of the stub.
    #[cfg(target_os = "linux")]
    struct StubDynamicInfo {
        /// Global symbols the stub defines.
        exported: std::collections::BTreeSet<String>,
        /// Symbols the stub references but does not define, weak ones included.
        undefined: std::collections::BTreeSet<String>,
        soname: Option<String>,
        needed: Vec<String>,
    }

    #[cfg(target_os = "linux")]
    fn read_stub_dynamic_info(data: &[u8]) -> StubDynamicInfo {
        use object::read::elf::{Dyn as _, ElfFile64};
        use object::{Object as _, ObjectSymbol as _};

        let file = ElfFile64::<object::Endianness>::parse(data).expect("stub is an ELF64 object");
        let name = |symbol: &object::read::elf::ElfSymbol64<'_, '_, object::Endianness>| {
            symbol.name().expect("symbol name").to_owned()
        };
        let exported = file
            .dynamic_symbols()
            .filter(|symbol| symbol.is_definition() && symbol.is_global())
            .map(|symbol| name(&symbol))
            .collect();
        // The iterator skips the null symbol at index 0, so every entry here
        // is a real reference the loader would have to resolve.
        let undefined = file
            .dynamic_symbols()
            .filter(object::ObjectSymbol::is_undefined)
            .map(|symbol| name(&symbol))
            .collect();

        let endian = file.endian();
        let sections = file.elf_section_table();
        // `dynamic` returns the entries with the index of their string table.
        let (entries, strings_index) = sections
            .dynamic(endian, data)
            .expect("dynamic section readable")
            .expect("stub has a dynamic section");
        let strings = sections
            .strings(endian, data, strings_index)
            .expect("dynamic string table");
        let mut soname = None;
        let mut needed = Vec::new();
        for entry in entries {
            let tag = entry.tag32(endian);
            if tag != Some(object::elf::DT_SONAME) && tag != Some(object::elf::DT_NEEDED) {
                continue;
            }
            let value = String::from_utf8(entry.string(endian, strings).expect("string").to_vec())
                .expect("utf-8 dynamic string");
            if tag == Some(object::elf::DT_SONAME) {
                soname = Some(value);
            } else {
                needed.push(value);
            }
        }
        StubDynamicInfo {
            exported,
            undefined,
            soname,
            needed,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn embedded_mpi_cxx_stub_exports_exactly_the_symbols_torch_needs() {
        // The build script embeds an empty stub (disabling the shim) when it
        // cannot build one: no C++ compiler, or the compiler failed. `cargo
        // test` still runs on such a host, but not where the stub is required:
        // on CI, or with `ROCM_CLI_REQUIRE_MPI_CXX_STUB=1`. `build.rs` reads
        // that variable at build time, so when both run from one shell the
        // build itself fails first; the check here covers a test binary built
        // without it and then run with it set.
        if MPI_CXX_STUB.is_empty() {
            let required = std::env::var_os("CI").is_some()
                || std::env::var("ROCM_CLI_REQUIRE_MPI_CXX_STUB").as_deref() == Ok("1");
            assert!(
                !required,
                "the libmpi_cxx stub is empty: build.rs could not build it; its cargo \
                 warning (`cargo build -p rocm-core -vv`) gives the reason"
            );
            eprintln!(
                "SKIPPED: build.rs could not build the libmpi_cxx stub (see its cargo warning), \
                 so it is empty"
            );
            return;
        }

        let info = read_stub_dynamic_info(MPI_CXX_STUB);
        let expected: std::collections::BTreeSet<String> = EXPECTED_MPI_CXX_STUB_SYMBOLS
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        assert_eq!(
            info.exported, expected,
            "exported symbols of the libmpi_cxx stub"
        );
        assert_eq!(info.soname.as_deref(), Some(MPI_CXX_STUB_NAME));
        assert!(
            info.needed.is_empty(),
            "stub must not need other libraries: {:?}",
            info.needed
        );
        // `-nostdlib` drops NEEDED entries but not references: a stub that
        // calls into libstdc++ (say, `operator delete`) still links, carries
        // an undefined `_ZdlPv`, and makes torch's import fail on it.
        assert!(
            info.undefined.is_empty(),
            "stub must not reference symbols it does not define: {:?}",
            info.undefined
        );
    }

    /// The public entry points against the host they run on; the tests above
    /// drive `ensure_mpi_cxx_compat_with` directly. What this catches depends on
    /// the host. On a host without a real `libmpi_cxx.so.40` (most CI runners)
    /// it catches `ensure_mpi_cxx_compat` passing the wrong stub bytes and
    /// `real_libmpi_cxx_present` answering `true`, but not either one ignoring
    /// the scan directories (passing none, or answering `false`): those only
    /// change the result on a host that has the real library.
    #[cfg(target_os = "linux")]
    #[test]
    fn public_mpi_cxx_entry_points_use_the_host_scan_dirs_and_embedded_stub() {
        let real = find_libmpi_cxx_in(LIBMPI_SCAN_DIRS).is_some();
        assert_eq!(real_libmpi_cxx_present(), real);

        let compat = tempfile::tempdir().unwrap();
        let compat_dir = compat.path().join("compat");
        let result = ensure_mpi_cxx_compat(&compat_dir);
        let written = compat_dir.join(MPI_CXX_STUB_NAME);
        if real || MPI_CXX_STUB.is_empty() {
            assert_eq!(result, None);
            assert!(!written.exists());
        } else {
            assert_eq!(result, Some(compat_dir));
            assert_eq!(std::fs::read(&written).unwrap(), MPI_CXX_STUB);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mpi_cxx_compat_skips_stub_when_real_library_present() {
        let lib_dir = tempfile::tempdir().unwrap();
        let compat = tempfile::tempdir().unwrap();
        std::fs::write(lib_dir.path().join("libmpi_cxx.so.40"), b"real").unwrap();

        assert_eq!(
            ensure_mpi_cxx_compat_with(compat.path(), &[lib_dir.path()], b"STUB"),
            None
        );
        assert!(!compat.path().join("libmpi_cxx.so.40").exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mpi_cxx_compat_writes_stub_when_no_library_present() {
        use std::os::unix::fs::PermissionsExt;

        let lib_dir = tempfile::tempdir().unwrap();
        let compat = tempfile::tempdir().unwrap();
        let compat_dir = compat.path().join("compat");

        assert_eq!(
            ensure_mpi_cxx_compat_with(&compat_dir, &[lib_dir.path()], b"STUB"),
            Some(compat_dir.clone())
        );
        let written = compat_dir.join("libmpi_cxx.so.40");
        assert_eq!(std::fs::read(&written).unwrap(), b"STUB");
        assert_eq!(
            std::fs::metadata(&written).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mpi_cxx_compat_writes_stub_when_only_other_sonames_present() {
        // Neither an older soname nor the unversioned dev symlink satisfies
        // torch's `NEEDED` entry for `libmpi_cxx.so.40`.
        let lib_dir = tempfile::tempdir().unwrap();
        let compat = tempfile::tempdir().unwrap();
        std::fs::write(lib_dir.path().join("libmpi_cxx.so.20"), b"old").unwrap();
        std::fs::write(lib_dir.path().join("libmpi_cxx.so"), b"dev").unwrap();

        assert_eq!(
            ensure_mpi_cxx_compat_with(compat.path(), &[lib_dir.path()], b"STUB"),
            Some(compat.path().to_path_buf())
        );
        assert_eq!(
            std::fs::read(compat.path().join("libmpi_cxx.so.40")).unwrap(),
            b"STUB"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mpi_cxx_compat_writes_stub_over_a_dangling_real_library_symlink() {
        // A `libmpi_cxx.so.40` symlink whose target is gone (a half-removed
        // OpenMPI 4.x) cannot be loaded, so it does not count as a real library.
        let lib_dir = tempfile::tempdir().unwrap();
        let compat = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            lib_dir.path().join("libmpi_cxx.so.40.30.0"),
            lib_dir.path().join("libmpi_cxx.so.40"),
        )
        .unwrap();

        assert_eq!(
            ensure_mpi_cxx_compat_with(compat.path(), &[lib_dir.path()], b"STUB"),
            Some(compat.path().to_path_buf())
        );
        assert_eq!(
            std::fs::read(compat.path().join("libmpi_cxx.so.40")).unwrap(),
            b"STUB"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mpi_cxx_compat_is_disabled_when_stub_is_empty() {
        let lib_dir = tempfile::tempdir().unwrap();
        let compat = tempfile::tempdir().unwrap();

        assert_eq!(
            ensure_mpi_cxx_compat_with(compat.path(), &[lib_dir.path()], b""),
            None
        );
        assert!(!compat.path().join("libmpi_cxx.so.40").exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn write_compat_file_is_idempotent_and_replaces_symlink() {
        use std::fs;

        let base = std::env::temp_dir().join(format!(
            "rocm-compat-write-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&base);
        let compat = base.join("compat");

        // Seed a stale symlink (as older rocm-cli versions left behind).
        fs::create_dir_all(&compat).unwrap();
        let stale_target = base.join("stale.so");
        fs::write(&stale_target, b"stale").unwrap();
        std::os::unix::fs::symlink(&stale_target, compat.join("libmpi_cxx.so.40")).unwrap();

        // Writing replaces the symlink with a real file holding the stub bytes.
        let dir = write_compat_file(&compat, "libmpi_cxx.so.40", b"STUBBYTES").expect("written");
        assert_eq!(dir, compat);
        let path = compat.join("libmpi_cxx.so.40");
        assert!(
            !fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&path).unwrap(), b"STUBBYTES");

        // Second call with identical bytes is idempotent.
        let dir_again =
            write_compat_file(&compat, "libmpi_cxx.so.40", b"STUBBYTES").expect("idempotent");
        assert_eq!(dir_again, compat);
        assert_eq!(fs::read(&path).unwrap(), b"STUBBYTES");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ldconfig_without_libmpi_returns_none() {
        let output = "\tlibm.so.6 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libm.so.6\n";
        assert_eq!(parse_ldconfig_libmpi(output), None);
    }

    #[test]
    fn libatomic_plan_for_rhel_uses_base_package() {
        let plan = build_libatomic_install_plan("rhel", "fedora");
        assert!(plan.supported);
        assert_eq!(plan.package_manager.as_deref(), Some("dnf"));
        assert_eq!(plan.packages, vec!["libatomic".to_owned()]);
        assert!(
            plan.commands
                .iter()
                .any(|cmd| cmd.to_string() == "sudo dnf install -y libatomic"),
            "expected base libatomic install command: {:?}",
            plan.commands
        );
    }

    #[test]
    fn libatomic_plan_for_debian_uses_libatomic1() {
        let plan = build_libatomic_install_plan("ubuntu", "debian");
        assert_eq!(plan.package_manager.as_deref(), Some("apt"));
        assert_eq!(plan.packages, vec!["libatomic1".to_owned()]);
    }

    #[test]
    fn libatomic_plan_for_arch_is_unsupported_no_op() {
        // Arch ships libatomic in gcc-libs (base install), so there is nothing
        // to install separately and the plan is marked unsupported (no-op).
        let plan = build_libatomic_install_plan("arch", "");
        assert!(!plan.supported);
        assert!(plan.commands.is_empty());
    }

    #[test]
    fn libnuma_plan_for_rhel_uses_numactl_libs() {
        let plan = build_libnuma_install_plan("rhel", "fedora");
        assert!(plan.supported);
        assert_eq!(plan.package_manager.as_deref(), Some("dnf"));
        assert_eq!(plan.packages, vec!["numactl-libs".to_owned()]);
        assert!(
            plan.commands
                .iter()
                .any(|cmd| cmd.to_string() == "sudo dnf install -y numactl-libs"),
            "expected numactl-libs install command: {:?}",
            plan.commands
        );
    }

    #[test]
    fn libnuma_plan_for_debian_uses_libnuma1() {
        let plan = build_libnuma_install_plan("ubuntu", "debian");
        assert_eq!(plan.package_manager.as_deref(), Some("apt"));
        assert_eq!(plan.packages, vec!["libnuma1".to_owned()]);
    }

    #[test]
    fn libnuma_plan_for_arch_uses_numactl() {
        // Unlike libatomic, numactl is not part of the Arch base install, so a
        // pacman plan is produced.
        let plan = build_libnuma_install_plan("arch", "");
        assert!(plan.supported);
        assert_eq!(plan.package_manager.as_deref(), Some("pacman"));
        assert_eq!(plan.packages, vec!["numactl".to_owned()]);
    }

    #[test]
    fn apt_plan_for_ubuntu() {
        let plan = build_openmpi_install_plan("ubuntu", "debian");
        assert!(plan.supported);
        assert_eq!(plan.package_manager.as_deref(), Some("apt"));
        // Release-agnostic names so the plan survives the `t64` ABI transition
        // (libopenmpi3 -> libopenmpi3t64) on newer Ubuntu/Debian.
        assert!(plan.packages.contains(&"openmpi-bin".to_owned()));
        assert!(plan.packages.contains(&"libopenmpi-dev".to_owned()));
        assert!(
            !plan.packages.iter().any(|pkg| pkg == "libopenmpi3"),
            "apt plan must not pin the release-specific libopenmpi3 name: {:?}",
            plan.packages
        );
        assert!(plan.commands.iter().any(|cmd| {
            cmd.to_string()
                .contains("apt-get install -y openmpi-bin libopenmpi-dev")
        }));
    }

    #[test]
    fn apt_plan_via_id_like() {
        let plan = build_openmpi_install_plan("linuxmint", "ubuntu debian");
        assert_eq!(plan.package_manager.as_deref(), Some("apt"));
    }

    #[test]
    fn dnf_plan_for_rhel_family() {
        for id in ["rhel", "fedora", "rocky", "almalinux", "ol"] {
            let plan = build_openmpi_install_plan(id, "");
            assert_eq!(
                plan.package_manager.as_deref(),
                Some("dnf"),
                "expected dnf for {id}"
            );
            assert!(
                plan.commands
                    .iter()
                    .any(|cmd| cmd.to_string().contains("dnf install"))
            );
        }
    }

    #[test]
    fn dnf_plan_omits_devel_package() {
        // The `openmpi-devel` package lives in the CodeReady Builder (CRB)
        // repository, which is disabled by default on RHEL, so requiring it made
        // `dnf install` fail outright ("No match for argument: openmpi-devel").
        // The vLLM runtime only needs `libmpi.so*` + `mpirun`, both provided by
        // the base `openmpi` package, so the plan must not request `-devel`.
        let plan = build_openmpi_install_plan("rhel", "fedora");
        assert_eq!(plan.packages, vec!["openmpi".to_owned()]);
        assert!(
            !plan.packages.iter().any(|pkg| pkg.contains("devel")),
            "RHEL plan must not require a -devel package: {:?}",
            plan.packages
        );
        assert!(
            plan.commands
                .iter()
                .all(|cmd| !cmd.to_string().contains("openmpi-devel")),
            "RHEL install command must not reference openmpi-devel: {:?}",
            plan.commands
        );
        assert!(
            plan.commands
                .iter()
                .any(|cmd| cmd.to_string() == "sudo dnf install -y openmpi"),
            "expected base openmpi install command: {:?}",
            plan.commands
        );
    }

    #[test]
    fn dnf_plan_via_id_like_rhel() {
        let plan = build_openmpi_install_plan("oraclelinux", "fedora");
        assert_eq!(plan.package_manager.as_deref(), Some("dnf"));
    }

    #[test]
    fn zypper_plan_for_suse() {
        let plan = build_openmpi_install_plan("opensuse-leap", "suse opensuse");
        assert_eq!(plan.package_manager.as_deref(), Some("zypper"));
        assert!(
            plan.commands
                .iter()
                .any(|cmd| cmd.to_string().contains("zypper install"))
        );
    }

    #[test]
    fn pacman_plan_for_arch() {
        let plan = build_openmpi_install_plan("arch", "");
        assert_eq!(plan.package_manager.as_deref(), Some("pacman"));
        assert!(
            plan.commands
                .iter()
                .any(|cmd| cmd.to_string().contains("pacman -S"))
        );
    }

    #[test]
    fn unknown_distro_is_unsupported() {
        let plan = build_openmpi_install_plan("void", "");
        assert!(!plan.supported);
        assert!(plan.package_manager.is_none());
        assert!(plan.commands.is_empty());
        assert!(plan.reason.contains("manually"));
    }
}
