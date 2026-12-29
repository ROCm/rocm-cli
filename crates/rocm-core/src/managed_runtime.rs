// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The TheRock managed-runtime-environment surface.
//!
//! amd-smi binary resolution (`resolve_amd_smi_binary*`) lives in [`crate::amd_smi`].

use crate::gfx_target::normalize_therock_family;
use crate::{
    AppPaths, RocmCliConfig, RuntimePlatform, normalize_runtime_path_for_host, runtime_is_linux,
    runtime_is_windows, runtime_python_executable_in_env,
};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::cmp::Reverse;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

pub fn detect_managed_therock_family(paths: &AppPaths) -> Option<String> {
    newer_therock_family(
        newest_therock_family_in_manifest_dir(&paths.data_dir.join("runtimes").join("registry")),
        newest_therock_family_in_engine_manifests(paths),
    )
    .map(|(_, family)| family)
}

fn newest_therock_family_in_engine_manifests(paths: &AppPaths) -> Option<(u128, String)> {
    let engines_dir = paths.data_dir.join("engines");
    let entries = fs::read_dir(engines_dir).ok()?;
    let mut best = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        best = newer_therock_family(
            best,
            newest_therock_family_in_manifest_dir(&path.join("manifests")),
        );
    }
    best
}

fn newest_therock_family_in_manifest_dir(path: &Path) -> Option<(u128, String)> {
    let entries = fs::read_dir(path).ok()?;
    let mut best = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let Some(record) = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TheRockFamilyManifest>(&bytes).ok())
        else {
            continue;
        };
        let Some(family) = record.therock_family() else {
            continue;
        };
        best = newer_therock_family(
            best,
            Some((record.installed_at_unix_ms.unwrap_or(0), family)),
        );
    }
    best
}

#[derive(Debug, Clone, Default)]
pub struct ManagedRuntimeEnvironment {
    pub rocm_root: Option<PathBuf>,
    pub path_entries: Vec<PathBuf>,
    pub library_entries: Vec<PathBuf>,
}

pub fn active_managed_therock_environment(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<Option<ManagedRuntimeEnvironment>> {
    Ok(select_active_managed_therock_record(paths, config)
        .map(|record| managed_therock_environment_from_record(&record)))
}

/// Channel (`"release"`/`"nightly"`) of the active managed TheRock runtime.
///
/// Reflects the channel recorded at install time. Returns `None` when there is no managed
/// runtime (system or legacy ROCm) or the registry record predates channel recording.
pub fn active_managed_therock_channel(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<Option<String>> {
    Ok(select_active_managed_therock_record(paths, config).and_then(|record| record.channel))
}

/// The interpreter a framework probe should run, plus the loader path its torch
/// needs.
///
/// The library paths are not decoration. A TheRock runtime's torch resolves HIP
/// from a sibling `_rocm_sdk_core` package rather than from its own `torch/lib`,
/// so running the interpreter without them fails the import outright with
/// `libroctx64.so.4: cannot open shared object file`. That reads as a broken
/// runtime rather than as an unconfigured probe, which is a worse answer than
/// the silence it would replace.
#[derive(Debug, Clone)]
pub struct FrameworkInterpreter {
    pub python: PathBuf,
    pub library_paths: Vec<PathBuf>,
    pub origin: InterpreterOrigin,
}

/// Who chose a [`FrameworkInterpreter`], which the examination records as its
/// `framework_source`.
///
/// It decides more than a label. A managed runtime's torch loads ROCm from the
/// runtime, so `check_8_wheel_rocm_mismatch` in `diagnose/host.rs` does not
/// compare it with the system's; a project environment the user named is
/// compared like the `PATH` interpreter. And the `pip` lines a diagnosis
/// prints change whatever `pip` is on `PATH`, so a fix for a torch read from a
/// project environment says which interpreter to run them with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpreterOrigin {
    /// The active managed runtime's interpreter.
    ManagedRuntime,
    /// The interpreter `rocm diagnose --python` named.
    PythonFlag,
}

impl InterpreterOrigin {
    /// The `framework_source` an examination records for a torch this
    /// interpreter answered for.
    #[must_use]
    pub const fn framework_source(self) -> &'static str {
        match self {
            Self::ManagedRuntime => "managed-runtime",
            Self::PythonFlag => "python-flag",
        }
    }

    /// The origin an examination's `framework_source` names, or `None` for one
    /// no interpreter was handed over for (`"path"`, `""`).
    #[must_use]
    pub fn from_framework_source(source: &str) -> Option<Self> {
        [Self::ManagedRuntime, Self::PythonFlag]
            .into_iter()
            .find(|origin| origin.framework_source() == source)
    }

    /// Whether this is a project environment the user named rather than the
    /// managed runtime.
    #[must_use]
    pub const fn is_project_environment(self) -> bool {
        matches!(self, Self::PythonFlag)
    }
}

/// The active managed runtime's Python interpreter, when there is one.
///
/// `None` on an unmanaged host, and also when the runtime records an interpreter
/// that is no longer on disk — a caller that cannot spawn the interpreter is
/// better served by the ambient one than by a path that fails to execute.
///
/// Not the only "which runtime is active" selector on this path. `rocm examine`'s
/// *human* report resolves the runtime through `current_runtime_manifest`, which
/// wants an active key or exactly one matching `default_runtime_id`, whereas the
/// record chosen here falls back to the most recently installed one. With no
/// active key set the two can disagree, so `examine --json` can report a
/// framework read from a runtime the human form calls
/// `active_runtime_status: unset`. The divergence predates this function; it is
/// recorded because reading the framework through the runtime is what first made
/// it observable.
pub fn active_managed_framework_interpreter(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Option<FrameworkInterpreter> {
    let record = select_active_managed_therock_record(paths, config)?;
    let python = managed_therock_python_executable(&record)?;
    Some(FrameworkInterpreter {
        python,
        library_paths: managed_therock_environment_from_record(&record).library_entries,
        origin: InterpreterOrigin::ManagedRuntime,
    })
}

/// Prefer the interpreter the installer recorded over the conventional location
/// inside the install root: an imported or read-only runtime can record an
/// interpreter that does not sit under `install_root` at all.
fn managed_therock_python_executable(record: &TheRockFamilyManifest) -> Option<PathBuf> {
    record
        .python_executable
        .as_deref()
        // Registry paths are used verbatim as stored, so this one still needs
        // host-normalizing; the derived form below is normalized already.
        .map(normalize_runtime_path_for_host)
        .into_iter()
        .chain(
            record
                .install_root
                .as_deref()
                .map(runtime_python_executable_in_env),
        )
        .find(|candidate| candidate.is_file())
}

/// Version (e.g. `"10.0.0"`) of the active managed TheRock runtime.
///
/// Reflects the version recorded at install time. Returns `None` when there is no managed
/// runtime (system or legacy ROCm) or the registry record is malformed or hand-edited.
pub fn active_managed_therock_version(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Result<Option<String>> {
    Ok(select_active_managed_therock_record(paths, config).and_then(|record| record.version))
}

/// Pick the active managed TheRock runtime record: the one matching
/// `config.active_runtime_key`, falling back to the most recently installed.
fn select_active_managed_therock_record(
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> Option<TheRockFamilyManifest> {
    let registry_dir = paths.data_dir.join("runtimes").join("registry");
    let mut records = managed_therock_environment_records(&registry_dir);
    if records.is_empty() {
        return None;
    }

    if let Some(active_key) = config.active_runtime_key.as_deref()
        && let Some((_, record)) = records.iter().find(|(_, record)| {
            record
                .runtime_key
                .as_deref()
                .is_some_and(|key| key.eq_ignore_ascii_case(active_key))
                || record
                    .runtime_id
                    .as_deref()
                    .is_some_and(|id| id.eq_ignore_ascii_case(active_key))
        })
    {
        return Some(record.clone());
    }

    sort_records_newest_install_first(&mut records);
    records.into_iter().next().map(|(_, record)| record)
}

/// The sort key of the one newest-install-first order every registry reader uses.
///
/// Sort ascending by this key and the newest install comes first, ties broken
/// on the runtime key (ascending) and then on the manifest's path.
///
/// Without a tiebreak the order of manifests that share an
/// `installed_at_unix_ms` is whatever `read_dir` returned, so "the most recently
/// installed runtime" would be chosen by the filesystem. Ties are ordinary: a
/// `--devel` install and its plain sibling land in the same millisecond, and a
/// manifest written before the field existed reads as `0` (`None`). A missing
/// runtime key or path sorts before a present one. A reader whose manifests
/// carry no path passes `None`, which leaves full ties in the order it read them.
///
/// The order is shared, not the pick: each reader sorts the manifests it
/// considers, and the readers do not all consider the same ones. The `rocm` CLI
/// sorts every parsed manifest, while the fallbacks in this module only see
/// records [`managed_therock_environment_records`] accepts.
pub fn newest_install_first_key<'a>(
    installed_at_unix_ms: Option<u128>,
    runtime_key: Option<&'a str>,
    path: Option<&'a Path>,
) -> (Reverse<u128>, Option<&'a str>, Option<&'a Path>) {
    (
        Reverse(installed_at_unix_ms.unwrap_or(0)),
        runtime_key,
        path,
    )
}

/// Order registry records newest install first by [`newest_install_first_key`].
/// Shared by `select_active_managed_therock_record`,
/// `managed_therock_sdk_probe_candidates` and the registry lookup in
/// `resolve_amd_smi_binary_in_registry` (`amd_smi.rs` in this crate).
/// `detect_managed_therock_family` keeps its own newest-wins rule
/// (`newer_therock_family`) and does not sort by this key.
pub(crate) fn sort_records_newest_install_first(records: &mut [(PathBuf, TheRockFamilyManifest)]) {
    fn key((path, record): &(PathBuf, TheRockFamilyManifest)) -> impl Ord + '_ {
        newest_install_first_key(
            record.installed_at_unix_ms,
            record.runtime_key.as_deref(),
            Some(path.as_path()),
        )
    }
    records.sort_by(|left, right| key(left).cmp(&key(right)));
}

pub fn prepend_runtime_paths(
    entries: &[PathBuf],
    current: Option<OsString>,
) -> Result<Option<OsString>> {
    let mut parts = Vec::new();
    for entry in entries {
        push_existing_runtime_path(&mut parts, entry.clone());
    }
    if let Some(current) = current
        && !current.is_empty()
    {
        for entry in std::env::split_paths(&current) {
            push_existing_runtime_path(&mut parts, entry);
        }
    }
    if parts.is_empty() {
        Ok(None)
    } else {
        std::env::join_paths(parts)
            .map(Some)
            .context("failed to join runtime environment paths")
    }
}

/// The `PATH` and `LD_LIBRARY_PATH` values that let a child process find a
/// managed runtime's executables and libraries, as `(name, value)` pairs.
///
/// Every engine that launches against a managed runtime (vLLM and Lemonade)
/// builds its environment from this. ComfyUI's own copy of the rule
/// (`apps/rocm/src/comfyui/runtime_env.rs`) has not moved here yet; it converges
/// in the python-app step.
///
/// `PATH` carries `path_entries` and, on Windows, `library_entries` after them:
/// Windows resolves a DLL through `PATH`, and has no other search-path variable
/// for it. `LD_LIBRARY_PATH` carries `library_entries` on Linux only. A value
/// with no entry to put in it, and no `current_*` value to extend, is left out.
/// `current_path` and `current_library_path` are the values the child would
/// otherwise inherit, kept behind the runtime's entries. Every entry, the
/// inherited ones included, is kept only if it exists and is not already in the
/// value, so an inherited folder that is missing or repeated is dropped from
/// the child's value.
pub fn runtime_search_path_vars(
    path_entries: &[PathBuf],
    library_entries: &[PathBuf],
    current_path: Option<OsString>,
    current_library_path: Option<OsString>,
) -> Result<Vec<(&'static str, OsString)>> {
    runtime_search_path_vars_on(
        RuntimePlatform::current(),
        path_entries,
        library_entries,
        current_path,
        current_library_path,
    )
}

fn runtime_search_path_vars_on(
    platform: RuntimePlatform,
    path_entries: &[PathBuf],
    library_entries: &[PathBuf],
    current_path: Option<OsString>,
    current_library_path: Option<OsString>,
) -> Result<Vec<(&'static str, OsString)>> {
    let mut vars = Vec::new();
    let mut path_entries = path_entries.to_vec();
    if platform.is_windows() {
        path_entries.extend(library_entries.iter().cloned());
    }
    if let Some(path) = prepend_runtime_paths(&path_entries, current_path)? {
        vars.push(("PATH", path));
    }
    if platform.is_linux()
        && let Some(library_path) = prepend_runtime_paths(library_entries, current_library_path)?
    {
        vars.push(("LD_LIBRARY_PATH", library_path));
    }
    Ok(vars)
}

pub(crate) fn managed_therock_environment_records(
    registry_dir: &Path,
) -> Vec<(PathBuf, TheRockFamilyManifest)> {
    let Ok(entries) = fs::read_dir(registry_dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|value| value.to_str()) != Some("json") {
                return None;
            }
            let record = fs::read(&path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<TheRockFamilyManifest>(&bytes).ok())?;
            (record.looks_like_therock()
                && record.rocm_sdk.as_ref().is_some_and(|sdk| sdk.import_ok))
            .then_some((path, record))
        })
        .collect()
}

/// Every library entry the environment builder produces for each managed runtime
/// in the registry (`managed_therock_environment_from_record`): the recorded
/// library paths, each root's `lib`, `lib64` and `lib/rocm_sysdeps/lib` (and, as
/// the builder collects them, its `bin`), over the SDK root, runtime roots and
/// install root, plus, on Linux, the host's `/usr/lib/wsl/lib` when it exists
/// (that one is not a runtime's own). A directory shared by two runtimes appears
/// twice.
///
/// `rocm install sdk` links the probe's `library_paths`, which the registry record
/// keeps and this list includes (pinned by
/// `runtime_rocdxg::tests::examine_scans_every_directory_the_install_would_link`),
/// so examine scans at least every directory the install links; the two lists are
/// computed separately.
///
/// For checks that look at what a runtime ships on disk, such as
/// [`crate::runtime_rocdxg`], rather than at the one runtime that is active.
pub(crate) fn managed_runtime_library_dirs(paths: &AppPaths) -> Vec<PathBuf> {
    let registry_dir = paths.data_dir.join("runtimes").join("registry");
    managed_therock_environment_records(&registry_dir)
        .iter()
        .flat_map(|(_, record)| managed_therock_environment_from_record(record).library_entries)
        .collect()
}

fn managed_therock_environment_from_record(
    record: &TheRockFamilyManifest,
) -> ManagedRuntimeEnvironment {
    let mut env = ManagedRuntimeEnvironment::default();
    let sdk = record.rocm_sdk.as_ref();
    env.rocm_root = sdk
        .and_then(|sdk| sdk.root_path.clone())
        .or_else(|| record.install_root.clone());

    if let Some(sdk) = sdk {
        if let Some(bin_path) = sdk.bin_path.as_ref() {
            push_existing_runtime_path(&mut env.path_entries, bin_path.clone());
        }
        for path in &sdk.bin_paths {
            push_existing_runtime_path(&mut env.path_entries, path.clone());
        }
        for path in &sdk.library_paths {
            push_existing_runtime_path(&mut env.library_entries, path.clone());
        }
        if let Some(root_path) = sdk.root_path.as_ref() {
            collect_runtime_environment_paths(root_path, &mut env);
        }
        for root_path in &sdk.runtime_roots {
            collect_runtime_environment_paths(root_path, &mut env);
        }
    }
    if let Some(install_root) = record.install_root.as_ref() {
        collect_runtime_environment_paths(install_root, &mut env);
    }
    if runtime_is_linux() {
        push_existing_runtime_path(&mut env.library_entries, PathBuf::from("/usr/lib/wsl/lib"));
    }
    env
}

fn collect_runtime_environment_paths(root: &Path, env: &mut ManagedRuntimeEnvironment) {
    for path in [
        root.join("bin"),
        root.join("lib"),
        root.join("lib64"),
        root.join("lib").join("rocm_sysdeps").join("lib"),
    ] {
        if !path.is_dir() {
            continue;
        }
        if path.file_name().and_then(|value| value.to_str()) == Some("bin") {
            push_existing_runtime_path(&mut env.path_entries, path.clone());
        }
        push_existing_runtime_path(&mut env.library_entries, path);
    }
}

fn push_existing_runtime_path(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !path.exists() || paths.iter().any(|existing| existing == &path) {
        return;
    }
    paths.push(path);
}

pub(crate) fn managed_sdk_tool_path(bin_path: &Path, tool: &str) -> Option<PathBuf> {
    let mut names = vec![tool.to_owned()];
    if runtime_is_windows() {
        names.push(format!("{tool}.exe"));
    }
    names.push(format!("{tool}.cmd"));
    names.push(format!("{tool}.bat"));
    names
        .into_iter()
        .map(|name| bin_path.join(name))
        .find(|path| path.is_file())
}

fn newer_therock_family(
    left: Option<(u128, String)>,
    right: Option<(u128, String)>,
) -> Option<(u128, String)> {
    match (left, right) {
        (Some(left), Some(right)) if left.0 > right.0 => Some(left),
        (Some(_) | None, Some(right)) => Some(right),
        (Some(left), None) => Some(left),
        (None, None) => None,
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TheRockFamilyManifest {
    #[serde(default)]
    runtime_key: Option<String>,
    #[serde(default)]
    runtime_id: Option<String>,
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    therock_family: Option<String>,
    #[serde(default)]
    channel: Option<String>,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    pub(crate) rocm_sdk: Option<TheRockSdkProbeManifest>,
    #[serde(default)]
    pub(crate) install_root: Option<PathBuf>,
    /// Recorded by the installer. Absent on records written before it was, and
    /// on runtimes whose interpreter was never resolved.
    #[serde(default)]
    python_executable: Option<PathBuf>,
    #[serde(default)]
    pub(crate) installed_at_unix_ms: Option<u128>,
}

impl TheRockFamilyManifest {
    fn therock_family(&self) -> Option<String> {
        if !self.looks_like_therock() {
            return None;
        }
        self.therock_family
            .as_deref()
            .or(self.family.as_deref())
            .and_then(normalize_therock_family)
    }

    pub(crate) fn looks_like_therock(&self) -> bool {
        self.therock_family.is_some()
            || self
                .runtime_id
                .as_deref()
                .is_some_and(|runtime_id| runtime_id.to_ascii_lowercase().starts_with("therock-"))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TheRockSdkProbeManifest {
    #[serde(default)]
    pub(crate) import_ok: bool,
    #[serde(default)]
    pub(crate) root_path: Option<PathBuf>,
    #[serde(default)]
    pub(crate) bin_path: Option<PathBuf>,
    #[serde(default)]
    runtime_roots: Vec<PathBuf>,
    #[serde(default)]
    pub(crate) bin_paths: Vec<PathBuf>,
    #[serde(default)]
    pub(crate) library_paths: Vec<PathBuf>,
}

pub(crate) fn managed_therock_sdk_probe_candidates(
    registry_dir: &Path,
) -> Vec<TheRockSdkProbeCandidate> {
    let Ok(entries) = fs::read_dir(registry_dir) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let Some(record) = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TheRockFamilyManifest>(&bytes).ok())
        else {
            continue;
        };
        if !record.looks_like_therock() {
            continue;
        }
        let sdk_ready = record
            .rocm_sdk
            .as_ref()
            .is_some_and(|sdk| sdk.import_ok && sdk.root_path.is_some() && sdk.bin_path.is_some());
        if !sdk_ready {
            continue;
        }
        records.push((path, record));
    }
    sort_records_newest_install_first(&mut records);
    records
        .into_iter()
        .filter_map(|(_, record)| {
            let sdk = record.rocm_sdk?;
            Some(TheRockSdkProbeCandidate {
                root_path: sdk.root_path?,
                library_paths: sdk.library_paths,
            })
        })
        .collect()
}

pub(crate) fn collect_sdk_library_paths(root: &Path, paths: &mut Vec<PathBuf>) {
    for path in [
        root.join("bin"),
        root.join("lib"),
        root.join("lib64"),
        root.join("lib").join("rocm_sysdeps").join("lib"),
    ] {
        if path.is_dir() {
            paths.push(path);
        }
    }
}

/// The directory, inside a managed Python environment, where rocm-cli keeps the
/// library shims a runtime's processes need on their loader path.
///
/// It holds the amd-smi link, the `libmpi_cxx` stub and, from older releases, a
/// `libnuma.so.1` link. A caller that puts the directory on a loader path exposes
/// all of them, so a shim here can hide a host library: a new one has to say what
/// it would hide and who clears it (see [`ensure_amd_smi_compat`]).
pub const RUNTIME_COMPAT_DIR_NAME: &str = "rocm-cli-lib-compat";

/// The shim directory of the environment `python` belongs to, or `None` for an
/// interpreter that is not in a managed environment's `bin` folder.
fn runtime_compat_dir_for_python(python: &Path) -> Option<PathBuf> {
    crate::runtime_python_env_root_for_executable(python)
        .map(|root| root.join(RUNTIME_COMPAT_DIR_NAME))
}

/// Make `libamd_smi.so` resolvable to the runtime's own amd-smi library.
///
/// The `amdsmi` Python package that ships with the SDK opens `libamd_smi.so` by
/// that bare name, after a lookup relative to its own path that only fits the
/// SDK's own tree and misses in a virtual environment. The SDK ships the library
/// as `libamd_smi.so.<n>` and not under the bare name, so the bare name resolves
/// through the host's loader cache to whatever amd-smi the host has installed (a
/// system ROCm), or else to the copy inside the `amdsmi` package. Either way a
/// second amd-smi library is loaded next to the SDK's own, which torch has already
/// loaded through librccl, and two copies in one process enumerate nothing:
/// `torch.cuda.device_count()` on ROCm counts devices through amd-smi, so it
/// reports 0 while HIP itself sees every device. Measured on an MI300X with SDK
/// 7.14.1 beside a system ROCm 7.2.4.
///
/// This links the bare name, inside `compat_dir`, to the SDK's own library, so a
/// loader path that carries `compat_dir` makes the package open the library that
/// is already loaded rather than a second one. Returns `compat_dir` when it holds
/// the link, for the caller to add to the loader path. Returns `None`, and writes
/// nothing, when no directory in `library_dirs` holds the library, when any
/// directory in `library_dirs` already holds the bare name (the loader finds it
/// ahead of the link, which goes last), or when the link cannot be made. Where
/// more than one soname is present in a directory, the highest by number is used.
///
/// The directory is also the one the vLLM launch keeps a `libmpi_cxx.so.40` stub
/// in, and a loader path that carries it would load a leftover stub ahead of a
/// real host `libmpi_cxx`. So before it returns the directory this removes such a
/// stub where the host has a real library (see
/// [`crate::openmpi::remove_stale_mpi_cxx_stub`]), which keeps every caller that
/// adds the directory to its loader path clear of it. It likewise removes a
/// `libnuma.so.1` link an older release wrote there ([`remove_stale_numa_shim`]).
pub fn ensure_amd_smi_compat(compat_dir: &Path, library_dirs: &[PathBuf]) -> Option<PathBuf> {
    ensure_amd_smi_compat_with(
        compat_dir,
        library_dirs,
        crate::openmpi::real_libmpi_cxx_present,
    )
}

/// [`ensure_amd_smi_compat`] with the "does the host have a real `libmpi_cxx`"
/// answer injected, for the stub cleanup it gates.
fn ensure_amd_smi_compat_with(
    compat_dir: &Path,
    library_dirs: &[PathBuf],
    real_libmpi_cxx_present: impl FnOnce() -> bool,
) -> Option<PathBuf> {
    let library = amd_smi_library_needing_bare_name(library_dirs)?;
    let dir = crate::openmpi::ensure_compat_symlink(compat_dir, "libamd_smi.so", &library)?;
    crate::openmpi::remove_stale_mpi_cxx_stub(&dir, real_libmpi_cxx_present());
    remove_stale_numa_shim(&dir);
    Some(dir)
}

/// Whether `compat_dir` holds the `libnuma.so.1` symlink an older rocm-cli wrote.
///
/// It pointed at the SDK's bundled `librocm_sysdeps_numa.so.1`, whose renamed
/// symbol versions cannot satisfy the `libnuma_1.2` binding PyTorch's `libc10.so`
/// needs, so on a loader path it hides a correctly installed system libnuma and
/// breaks `import torch`. Only a symlink counts: anything else was not written by
/// rocm-cli.
fn stale_numa_shim_present(compat_dir: &Path) -> bool {
    compat_dir
        .join("libnuma.so.1")
        .symlink_metadata()
        .is_ok_and(|meta| meta.file_type().is_symlink())
}

/// Remove the link [`stale_numa_shim_present`] describes.
///
/// For a caller that is about to put `compat_dir` on a loader path. A no-op where
/// there is none. A failed removal is ignored, as for the `libmpi_cxx` stub: the
/// launch carries on, and the diagnostic keeps reporting the directory as not ready.
pub fn remove_stale_numa_shim(compat_dir: &Path) {
    if stale_numa_shim_present(compat_dir) {
        let _ = fs::remove_file(compat_dir.join("libnuma.so.1"));
    }
}

/// The loader-path directories for a managed runtime's `python`: its recorded
/// `library_paths`, plus the shim directory when [`ensure_amd_smi_compat`] made
/// one.
///
/// What a caller that spawns the runtime's interpreter, outside an engine launch,
/// puts on `LD_LIBRARY_PATH`. Exists so each such caller gets the same set.
pub fn runtime_loader_path_entries(python: &Path, library_paths: &[PathBuf]) -> Vec<PathBuf> {
    runtime_loader_path_entries_with(
        python,
        library_paths,
        crate::openmpi::real_libmpi_cxx_present,
    )
}

fn runtime_loader_path_entries_with(
    python: &Path,
    library_paths: &[PathBuf],
    real_libmpi_cxx_present: impl FnOnce() -> bool,
) -> Vec<PathBuf> {
    let mut entries = library_paths.to_vec();
    if let Some(shim) = runtime_compat_dir_for_python(python)
        .and_then(|dir| ensure_amd_smi_compat_with(&dir, library_paths, real_libmpi_cxx_present))
    {
        entries.push(shim);
    }
    entries
}

/// [`runtime_loader_path_entries`] without the write.
///
/// The shim directory is added only where an install or a launch already left it as
/// they would: the link pointing at the library [`ensure_amd_smi_compat`] would
/// pick, no leftover `libmpi_cxx` stub beside it that a real host library should
/// win over, and no `libnuma.so.1` link an older release left. For a diagnostic,
/// which must not change the environment it reports on, and so must not report a
/// link as healthy that a launch would rewrite.
pub fn runtime_loader_path_entries_read_only(
    python: &Path,
    library_paths: &[PathBuf],
) -> Vec<PathBuf> {
    runtime_loader_path_entries_read_only_with(
        python,
        library_paths,
        crate::openmpi::real_libmpi_cxx_present,
    )
}

fn runtime_loader_path_entries_read_only_with(
    python: &Path,
    library_paths: &[PathBuf],
    real_libmpi_cxx_present: impl FnOnce() -> bool,
) -> Vec<PathBuf> {
    let mut entries = library_paths.to_vec();
    entries.extend(amd_smi_ready_dir(
        python,
        library_paths,
        real_libmpi_cxx_present,
    ));
    entries
}

/// Whether `python`'s runtime needs the amd-smi link and has no usable one.
///
/// The SDK ships `libamd_smi.so.<n>` without the bare name ([`ensure_amd_smi_compat`]),
/// and the environment's shim directory does not yet hold what a launch would leave
/// (see [`runtime_loader_path_entries_read_only`]). Reads only. For a diagnostic,
/// since a launch that could not make the link says nothing itself.
///
/// `false` when the interpreter is not in a `bin` or `Scripts` folder: there is
/// then no shim directory for this diagnostic, the ComfyUI launch or the install
/// probe to name, so none of them could write the link. The vLLM launch derives
/// its own directory and can write one where this does not look.
pub fn amd_smi_link_missing(python: &Path, library_paths: &[PathBuf]) -> bool {
    let Some(library) = amd_smi_library_needing_bare_name(library_paths) else {
        return false;
    };
    runtime_compat_dir_for_python(python).is_some_and(|dir| {
        !amd_smi_link_dir_ready(&dir, &library, crate::openmpi::real_libmpi_cxx_present)
    })
}

/// The shim directory of `python`'s environment when it already holds what
/// [`ensure_amd_smi_compat`] would leave there and is safe on a loader path, else
/// `None`. Reads only.
fn amd_smi_ready_dir(
    python: &Path,
    library_dirs: &[PathBuf],
    real_libmpi_cxx_present: impl FnOnce() -> bool,
) -> Option<PathBuf> {
    let library = amd_smi_library_needing_bare_name(library_dirs)?;
    let dir = runtime_compat_dir_for_python(python)?;
    amd_smi_link_dir_ready(&dir, &library, real_libmpi_cxx_present).then_some(dir)
}

/// Whether `dir` holds the link to `library` and nothing that would hide a host
/// library: no stub a real host `libmpi_cxx` should win over, no stale `libnuma`
/// link.
fn amd_smi_link_dir_ready(
    dir: &Path,
    library: &Path,
    real_libmpi_cxx_present: impl FnOnce() -> bool,
) -> bool {
    // The write path repoints a link that goes anywhere else, so one that does is
    // not healthy.
    fs::read_link(dir.join("libamd_smi.so")).is_ok_and(|target| target == library)
        && !crate::openmpi::mpi_cxx_stub_shadows_real_library(dir, real_libmpi_cxx_present())
        && !stale_numa_shim_present(dir)
}

/// The library the bare name has to point at, or `None` when some directory
/// already holds the bare name or none holds a `libamd_smi.so.<n>`.
///
/// Directories are taken in order and the first one holding a soname decides, the
/// highest-numbered one inside it. That assumes the SDK records a single amd-smi
/// soname across its directories; where two differ, the first directory's wins
/// rather than the highest number.
fn amd_smi_library_needing_bare_name(library_dirs: &[PathBuf]) -> Option<PathBuf> {
    // A bare name in any directory is found by the loader before the shim, which
    // sits last on the path, so no shim is needed whichever directory holds it.
    if library_dirs
        .iter()
        .any(|dir| dir.join("libamd_smi.so").exists())
    {
        return None;
    }
    for dir in library_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        // The soname (`libamd_smi.so.26`): digits only after `.so.`, so a fully
        // versioned file (`.so.26.2.2`) beside it is not taken for it. Where an
        // in-place upgrade left an older soname beside the current one, take the
        // highest by number, not by string (`.so.8` sorts after `.so.26`).
        let soname = entries
            .flatten()
            .filter_map(|entry| {
                let version: u64 = entry
                    .file_name()
                    .to_str()?
                    .strip_prefix("libamd_smi.so.")?
                    .parse()
                    .ok()?;
                Some((version, entry.path()))
            })
            .max_by_key(|(version, _)| *version)
            .map(|(_, path)| path);
        if soname.is_some() {
            return soname;
        }
    }
    None
}

#[derive(Debug, Clone)]
pub(crate) struct TheRockSdkProbeCandidate {
    pub(crate) root_path: PathBuf,
    /// The SDK's own recorded library directories -- every package root the
    /// probe script actually imported and asked Python for (see
    /// `ROCM_SDK_PROBE_SCRIPT`'s `add_runtime_root`), not a layout guessed from
    /// `root_path` after the fact. This is what
    /// `probe_runtime_devices` puts on `LD_LIBRARY_PATH` for a served process;
    /// a caller that needs to find a managed runtime's actual libraries (comgr
    /// included) should prefer this over re-deriving the layout.
    pub(crate) library_paths: Vec<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_python_executable_name;
    use crate::test_support::temp_app_paths;
    use crate::unix_time_millis;

    /// A runtime's `bin` and `lib` folders, made real: the variables only keep
    /// folders that exist.
    fn runtime_search_path_fixture(
        name: &str,
    ) -> (
        Vec<PathBuf>,
        Vec<PathBuf>,
        PathBuf,
        crate::test_support::TestRoot,
    ) {
        let (scratch, _paths) = temp_app_paths(name);
        let bin = scratch.join("sdk").join("bin");
        let lib = scratch.join("sdk").join("lib");
        let inherited = scratch.join("inherited");
        for dir in [&bin, &lib, &inherited] {
            fs::create_dir_all(dir).unwrap();
        }
        (vec![bin], vec![lib], inherited, scratch)
    }

    fn search_path_var(vars: &[(&'static str, OsString)], name: &str) -> Option<Vec<PathBuf>> {
        vars.iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| std::env::split_paths(value).collect())
    }

    /// The one place the platform rule lives: every engine's runtime environment
    /// comes from `runtime_search_path_vars`, so pinning it here pins it for all.
    #[test]
    fn windows_gets_the_library_folders_on_path_and_no_loader_variable() -> Result<()> {
        let (bins, libs, inherited, _scratch) =
            runtime_search_path_fixture("search-path-vars-windows");
        let vars = runtime_search_path_vars_on(
            RuntimePlatform::Windows,
            &bins,
            &libs,
            Some(inherited.clone().into()),
            Some("unused".into()),
        )?;
        assert_eq!(
            search_path_var(&vars, "PATH"),
            Some(vec![bins[0].clone(), libs[0].clone(), inherited]),
            "Windows finds a DLL through PATH: the executables first, then the libraries, \
             then what the child inherits"
        );
        assert_eq!(search_path_var(&vars, "LD_LIBRARY_PATH"), None);
        Ok(())
    }

    #[test]
    fn linux_gets_the_library_folders_on_the_loader_path_only() -> Result<()> {
        let (bins, libs, inherited, _scratch) =
            runtime_search_path_fixture("search-path-vars-linux");
        let vars = runtime_search_path_vars_on(
            RuntimePlatform::Linux,
            &bins,
            &libs,
            Some(inherited.clone().into()),
            Some(inherited.clone().into()),
        )?;
        assert_eq!(
            search_path_var(&vars, "PATH"),
            Some(vec![bins[0].clone(), inherited.clone()])
        );
        assert_eq!(
            search_path_var(&vars, "LD_LIBRARY_PATH"),
            Some(vec![libs[0].clone(), inherited])
        );
        Ok(())
    }

    /// Only Windows and Linux are supported hosts; another one gets no library
    /// variable rather than a guess at its loader's name.
    #[test]
    fn another_platform_gets_the_executables_on_path_and_nothing_for_libraries() -> Result<()> {
        let (bins, libs, _inherited, _scratch) =
            runtime_search_path_fixture("search-path-vars-other");
        let vars =
            runtime_search_path_vars_on(RuntimePlatform::Other("other"), &bins, &libs, None, None)?;
        assert_eq!(search_path_var(&vars, "PATH"), Some(bins));
        assert_eq!(search_path_var(&vars, "LD_LIBRARY_PATH"), None);
        Ok(())
    }

    #[test]
    fn a_variable_with_nothing_to_hold_is_left_out() -> Result<()> {
        let vars = runtime_search_path_vars_on(RuntimePlatform::Linux, &[], &[], None, None)?;
        assert!(vars.is_empty(), "{vars:?}");
        Ok(())
    }

    #[test]
    fn a_runtime_with_no_recorded_site_packages_still_contributes_its_library_dirs() -> Result<()> {
        let (scratch, _paths) = temp_app_paths("sdk-library-paths-root-only");
        let sdk_root = scratch.join("sdk-root");
        let lib = sdk_root.join("lib");
        let lib64 = sdk_root.join("lib64");
        let sysdeps = lib.join("rocm_sysdeps").join("lib");
        for dir in [&lib, &lib64, &sysdeps] {
            fs::create_dir_all(dir)?;
        }

        let mut paths = Vec::new();
        collect_sdk_library_paths(&sdk_root, &mut paths);

        assert_eq!(
            paths,
            vec![lib, lib64, sysdeps],
            "every library directory under the root that exists is contributed, and `bin`, \
             which is not on disk, is not"
        );
        fs::remove_dir_all(scratch).ok();
        Ok(())
    }

    #[test]
    fn managed_therock_family_uses_runtime_manifest_not_host_mapping() -> Result<()> {
        let (root, paths) = temp_app_paths("managed-therock-family");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        fs::write(
            registry.join("newest.json"),
            r#"{
                "runtime_id": "therock-release:gfx120X-all",
                "family": "gfx1201",
                "installed_at_unix_ms": 20
            }"#,
        )?;
        fs::write(
            registry.join("older.json"),
            r#"{
                "runtime_id": "therock-release:gfx110X-all",
                "family": "gfx1103",
                "installed_at_unix_ms": 10
            }"#,
        )?;
        fs::write(
            registry.join("not-therock.json"),
            r#"{
                "runtime_id": "other-runtime",
                "family": "gfx1030",
                "installed_at_unix_ms": 30
            }"#,
        )?;

        assert_eq!(
            detect_managed_therock_family(&paths),
            Some("gfx120X-all".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn managed_therock_family_falls_back_to_engine_env_manifest() -> Result<()> {
        let (root, paths) = temp_app_paths("engine-therock-family");
        let manifests = paths.engine_manifests_dir("vllm");
        fs::create_dir_all(&manifests)?;
        fs::write(
            manifests.join("env.json"),
            r#"{
                "runtime_id": "therock-release",
                "therock_family": "gfx1151",
                "installed_at_unix_ms": 15
            }"#,
        )?;

        assert_eq!(
            detect_managed_therock_family(&paths),
            Some("gfx1151".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn managed_therock_family_is_none_without_therock_manifest() -> Result<()> {
        let (root, paths) = temp_app_paths("no-therock-family");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        fs::write(
            registry.join("other.json"),
            r#"{
                "runtime_id": "other-runtime",
                "family": "gfx1201",
                "installed_at_unix_ms": 99
            }"#,
        )?;

        assert_eq!(detect_managed_therock_family(&paths), None);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_channel_reads_recorded_channel() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-channel");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        fs::write(
            registry.join("runtime.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "runtime_id": "therock-nightly:gfx120X-all",
                "family": "gfx120X-all",
                "channel": "nightly",
                "installed_at_unix_ms": 10,
                "rocm_sdk": { "import_ok": true }
            }))?,
        )?;

        let config = RocmCliConfig::default();
        assert_eq!(
            active_managed_therock_channel(&paths, &config)?,
            Some("nightly".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_channel_is_none_without_runtime() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-channel-none");
        let config = RocmCliConfig::default();
        assert_eq!(active_managed_therock_channel(&paths, &config)?, None);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// The one rule every registry reader sorts by, pinned once here; the CLI,
    /// the vLLM engine and this crate's three fallbacks each keep a test that
    /// they feed it the right fields.
    #[test]
    fn newest_install_first_key_orders_time_then_key_then_path() {
        type Row = (Option<u128>, Option<&'static str>, Option<&'static str>);
        // Listed in the order the key must produce. File names mirror the key
        // letters where two rows tie on time, so path order is the reverse of
        // key order: a sort that skipped the key for the path would fail.
        let expected: [(&'static str, Row); 8] = [
            // A later install outranks a higher key.
            ("newest", (Some(3_000), Some("zzz"), Some("a.json"))),
            ("tie-low-key", (Some(2_000), Some("aaa"), Some("z.json"))),
            ("tie-high-key", (Some(2_000), Some("bbb"), Some("y.json"))),
            // A missing key sorts before a present one, then the path decides.
            ("keyless-a", (Some(1_000), None, Some("a.json"))),
            ("keyless-b", (Some(1_000), None, Some("b.json"))),
            ("keyed", (Some(1_000), Some("aaa"), Some("a.json"))),
            // No install time reads as 0: it ties with an explicit 0, so the
            // key decides, and sorts below any real install time.
            ("untimed", (None, Some("aaa"), Some("a.json"))),
            ("zero", (Some(0), Some("bbb"), Some("a.json"))),
        ];
        let sorted = |mut rows: Vec<(&'static str, Row)>| {
            rows.sort_by(|(_, left), (_, right)| {
                let key = |(time, key, path): &Row| {
                    newest_install_first_key(*time, *key, path.map(Path::new))
                };
                key(left).cmp(&key(right))
            });
            rows.into_iter().map(|(label, _)| label).collect::<Vec<_>>()
        };
        let labels: Vec<&'static str> = expected.iter().map(|(label, _)| *label).collect();

        // Whatever order `read_dir` returned them in.
        assert_eq!(sorted(expected.to_vec()), labels);
        assert_eq!(
            sorted(expected.iter().rev().copied().collect::<Vec<_>>()),
            labels
        );

        // A reader whose manifests carry no path leaves a full tie equal.
        assert_eq!(
            newest_install_first_key(Some(5), Some("k"), None),
            newest_install_first_key(Some(5), Some("k"), None)
        );
    }

    #[test]
    fn registry_records_sort_feeds_time_key_and_path_to_the_shared_key() {
        let record = |path: &str, fields: serde_json::Value| {
            (
                PathBuf::from(path),
                serde_json::from_value::<TheRockFamilyManifest>(fields).expect("record"),
            )
        };
        let paths = |records: &[(PathBuf, TheRockFamilyManifest)]| {
            records
                .iter()
                .map(|(path, _)| path.display().to_string())
                .collect::<Vec<_>>()
        };
        // The file names mirror the key letters, so the path decides only when
        // the time and key tie: `keyless` records differ in nothing else.
        for mut records in [
            vec![
                record("b.json", serde_json::json!({ "installed_at_unix_ms": 2 })),
                record("a.json", serde_json::json!({ "installed_at_unix_ms": 2 })),
                record(
                    "y.json",
                    serde_json::json!({ "runtime_key": "bbb", "installed_at_unix_ms": 3 }),
                ),
                record(
                    "z.json",
                    serde_json::json!({ "runtime_key": "aaa", "installed_at_unix_ms": 3 }),
                ),
                record("old.json", serde_json::json!({ "runtime_key": "aaa" })),
            ],
            vec![
                record("old.json", serde_json::json!({ "runtime_key": "aaa" })),
                record(
                    "z.json",
                    serde_json::json!({ "runtime_key": "aaa", "installed_at_unix_ms": 3 }),
                ),
                record(
                    "y.json",
                    serde_json::json!({ "runtime_key": "bbb", "installed_at_unix_ms": 3 }),
                ),
                record("a.json", serde_json::json!({ "installed_at_unix_ms": 2 })),
                record("b.json", serde_json::json!({ "installed_at_unix_ms": 2 })),
            ],
        ] {
            sort_records_newest_install_first(&mut records);
            assert_eq!(
                paths(&records),
                ["z.json", "y.json", "a.json", "b.json", "old.json"]
            );
        }
    }

    #[test]
    fn active_managed_therock_fallback_breaks_install_time_ties_on_the_runtime_key() -> Result<()> {
        // Two runtimes installed in the same millisecond, written under both
        // pairings of file name and runtime key. Whichever file `read_dir`
        // returns first holds `bbb` in one of the two pairings, so a fallback
        // that kept the read order picks the wrong runtime in that one.
        for (first_file_key, second_file_key) in [("aaa", "bbb"), ("bbb", "aaa")] {
            let (root, paths) = temp_app_paths("active-therock-tie");
            let registry = paths.data_dir.join("runtimes").join("registry");
            fs::create_dir_all(&registry)?;
            for (file, key) in [("first", first_file_key), ("second", second_file_key)] {
                fs::write(
                    registry.join(format!("{file}.json")),
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "runtime_key": key,
                        "runtime_id": "therock-release:gfx120X-all",
                        "family": "gfx120X-all",
                        "channel": "release",
                        "version": format!("version-of-{key}"),
                        "installed_at_unix_ms": 2_000,
                        "rocm_sdk": { "import_ok": true }
                    }))?,
                )?;
            }

            let config = RocmCliConfig::default();
            assert_eq!(
                active_managed_therock_version(&paths, &config)?,
                Some("version-of-aaa".to_owned()),
                "files first={first_file_key}, second={second_file_key}"
            );
            fs::remove_dir_all(root).ok();
        }
        Ok(())
    }

    #[test]
    fn active_managed_therock_channel_falls_back_to_most_recent() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-channel-recent");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        write_therock_channel_record(&registry, "older", "release", 10)?;
        write_therock_channel_record(&registry, "newer", "nightly", 20)?;

        // No active_runtime_key set: the most recently installed runtime wins.
        let config = RocmCliConfig::default();
        assert_eq!(
            active_managed_therock_channel(&paths, &config)?,
            Some("nightly".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_channel_prefers_active_runtime_key() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-channel-active-key");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        write_therock_channel_record(&registry, "older", "release", 10)?;
        write_therock_channel_record(&registry, "newer", "nightly", 20)?;

        // The active key points at the older runtime, overriding recency.
        let config = RocmCliConfig {
            active_runtime_key: Some("therock-release:older".to_owned()),
            ..RocmCliConfig::default()
        };
        assert_eq!(
            active_managed_therock_channel(&paths, &config)?,
            Some("release".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Write a registry record for a managed TheRock runtime, always planting a
    /// real interpreter at the conventional location under `install_root` so the
    /// DERIVED candidate exists on disk.
    ///
    /// `recorded_python` decides the record's `python_executable` key:
    ///
    /// - `None` writes no such key at all -- the shape of a record from before
    ///   the installer recorded one, where only the derived candidate exists.
    /// - `Some(path)` records that path verbatim, whether or not anything is
    ///   there. Planting it is the caller's business, so a caller can exercise
    ///   either side of the gate in `managed_therock_python_executable` -- which
    ///   is `is_file()`, not `exists()`.
    fn write_therock_runtime_with_interpreter(
        registry: &Path,
        install_root: &Path,
        name: &str,
        recorded_python: Option<&Path>,
    ) -> Result<()> {
        let bin = install_root.join(if cfg!(windows) { "Scripts" } else { "bin" });
        fs::create_dir_all(&bin)?;
        fs::write(
            bin.join(runtime_python_executable_name()),
            b"#!/bin/sh\nexit 0\n",
        )?;
        let mut record = serde_json::json!({
            "runtime_id": format!("therock-release:{name}"),
            "runtime_key": name,
            "family": "gfx94X-dcgpu",
            "channel": "release",
            "installed_at_unix_ms": 10,
            "install_root": install_root,
            "rocm_sdk": { "import_ok": true },
        });
        if let Some(python) = recorded_python {
            record["python_executable"] = serde_json::json!(python);
        }
        fs::write(
            registry.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&record)?,
        )?;
        Ok(())
    }

    #[test]
    fn the_framework_interpreter_is_none_without_a_managed_runtime() -> Result<()> {
        // An unmanaged host must fall back to the ambient `PATH` probe, which is
        // what `None` selects for the caller.
        let (root, paths) = temp_app_paths("framework-interpreter-none");
        assert!(active_managed_framework_interpreter(&paths, &RocmCliConfig::default()).is_none());
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn the_framework_interpreter_is_derived_when_none_was_recorded() -> Result<()> {
        // Records written before the installer recorded `python_executable` must
        // still resolve, from the conventional location under `install_root`.
        let (root, paths) = temp_app_paths("framework-interpreter-derived");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        let install_root = paths.data_dir.join("rt-derived");
        write_therock_runtime_with_interpreter(&registry, &install_root, "derived", None)?;

        let interpreter = active_managed_framework_interpreter(&paths, &RocmCliConfig::default())
            .expect("a managed runtime with an interpreter on disk must resolve");
        assert_eq!(
            interpreter.python,
            runtime_python_executable_in_env(&install_root)
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn a_recorded_interpreter_outside_the_install_root_wins_over_the_derived_one() -> Result<()> {
        // The branch the e2e scenario's relaxed assertion rests on: an imported
        // or read-only runtime can record an interpreter that does not sit under
        // `install_root`, and preferring the derived path would hand back the
        // wrong interpreter whenever both exist.
        let (root, paths) = temp_app_paths("framework-interpreter-recorded");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        let install_root = paths.data_dir.join("rt-recorded");
        let elsewhere = paths.data_dir.join("outside").join("venv");
        let recorded = runtime_python_executable_in_env(&elsewhere);
        fs::create_dir_all(recorded.parent().expect("an interpreter has a parent"))?;
        fs::write(&recorded, b"#!/bin/sh\nexit 0\n")?;
        // `write_therock_runtime_with_interpreter` also plants the derived
        // interpreter under `install_root`, so both candidates are on disk and
        // the `exists()` gate cannot decide this for us.
        write_therock_runtime_with_interpreter(
            &registry,
            &install_root,
            "recorded",
            Some(&recorded),
        )?;

        let interpreter = active_managed_framework_interpreter(&paths, &RocmCliConfig::default())
            .expect("a managed runtime with an interpreter on disk must resolve");
        assert_eq!(
            interpreter.python, recorded,
            "the recorded interpreter must win over the one derived from install_root"
        );
        assert!(
            !interpreter.python.starts_with(&install_root),
            "the point of the recorded path is that it need not sit under install_root"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn a_recorded_interpreter_that_is_gone_does_not_resolve() -> Result<()> {
        // Handing back a path that cannot be spawned would turn "no torch" into
        // a spawn failure; the ambient probe is the better answer, so this must
        // be `None` rather than the missing path.
        //
        // The record really carries a `python_executable`, which is the whole
        // point: with none recorded this would drive the gate on the DERIVED
        // candidate and stay green however the recorded half of it is mangled.
        let (root, paths) = temp_app_paths("framework-interpreter-missing");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        let install_root = paths.data_dir.join("rt-gone");
        let recorded = runtime_python_executable_in_env(&paths.data_dir.join("gone").join("venv"));
        write_therock_runtime_with_interpreter(&registry, &install_root, "gone", Some(&recorded))?;
        // The helper plants the derived interpreter; take it away so that BOTH
        // candidates are recorded-or-derived paths that are not on disk, and
        // neither can carry the result.
        fs::remove_dir_all(&install_root)?;
        assert!(!recorded.exists(), "the recorded interpreter must be gone");

        assert!(
            active_managed_framework_interpreter(&paths, &RocmCliConfig::default()).is_none(),
            "a recorded interpreter that is not on disk must not be handed back"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn a_recorded_interpreter_that_is_a_directory_is_passed_over() -> Result<()> {
        // `exists()` would accept a directory and hand back something that
        // cannot be spawned, which is the failure the gate exists to prevent;
        // `is_file()` passes over it and the derived interpreter answers
        // instead. Relaxing the predicate is otherwise invisible to the suite.
        let (root, paths) = temp_app_paths("framework-interpreter-dir");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        let install_root = paths.data_dir.join("rt-dir");
        let recorded = runtime_python_executable_in_env(&paths.data_dir.join("dir").join("venv"));
        fs::create_dir_all(&recorded)?;
        write_therock_runtime_with_interpreter(&registry, &install_root, "dir", Some(&recorded))?;

        let interpreter = active_managed_framework_interpreter(&paths, &RocmCliConfig::default())
            .expect("the derived interpreter is on disk, so something must resolve");
        assert_eq!(
            interpreter.python,
            runtime_python_executable_in_env(&install_root),
            "a recorded path that is a directory must not be preferred over a real interpreter"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    fn write_therock_channel_record(
        registry: &Path,
        name: &str,
        channel: &str,
        installed_at_unix_ms: u64,
    ) -> Result<()> {
        fs::write(
            registry.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&serde_json::json!({
                "runtime_id": format!("therock-{channel}:{name}"),
                "family": "gfx120X-all",
                "channel": channel,
                "installed_at_unix_ms": installed_at_unix_ms,
                "rocm_sdk": { "import_ok": true }
            }))?,
        )?;
        Ok(())
    }

    #[test]
    fn active_managed_therock_version_reads_recorded_version() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-version");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        fs::write(
            registry.join("runtime.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "runtime_id": "therock-release:gfx120X-all",
                "family": "gfx120X-all",
                "version": "10.0.0",
                "installed_at_unix_ms": 10,
                "rocm_sdk": { "import_ok": true }
            }))?,
        )?;

        let config = RocmCliConfig::default();
        assert_eq!(
            active_managed_therock_version(&paths, &config)?,
            Some("10.0.0".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_version_is_none_without_runtime() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-version-none");
        let config = RocmCliConfig::default();
        assert_eq!(active_managed_therock_version(&paths, &config)?, None);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_version_falls_back_to_most_recent() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-version-recent");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        write_therock_version_record(&registry, "older", "7.13.0", 10)?;
        write_therock_version_record(&registry, "newer", "10.0.0", 20)?;

        // No active_runtime_key set: the most recently installed runtime wins.
        let config = RocmCliConfig::default();
        assert_eq!(
            active_managed_therock_version(&paths, &config)?,
            Some("10.0.0".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn active_managed_therock_version_prefers_active_runtime_key() -> Result<()> {
        let (root, paths) = temp_app_paths("active-therock-version-active-key");
        let registry = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry)?;
        write_therock_version_record(&registry, "older", "7.13.0", 10)?;
        write_therock_version_record(&registry, "newer", "10.0.0", 20)?;

        // The active key points at the older runtime, overriding recency.
        let config = RocmCliConfig {
            active_runtime_key: Some("therock-release:older".to_owned()),
            ..RocmCliConfig::default()
        };
        assert_eq!(
            active_managed_therock_version(&paths, &config)?,
            Some("7.13.0".to_owned())
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    fn write_therock_version_record(
        registry: &Path,
        name: &str,
        version: &str,
        installed_at_unix_ms: u64,
    ) -> Result<()> {
        fs::write(
            registry.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&serde_json::json!({
                "runtime_id": format!("therock-release:{name}"),
                "family": "gfx120X-all",
                "version": version,
                "installed_at_unix_ms": installed_at_unix_ms,
                "rocm_sdk": { "import_ok": true }
            }))?,
        )?;
        Ok(())
    }

    #[test]
    fn managed_therock_sdk_probe_candidates_break_install_time_ties_on_the_runtime_key()
    -> Result<()> {
        // Same shape as the amd-smi and active-runtime fallback tie tests: both
        // pairings of file name and runtime key, so a read-order pick is wrong
        // in one of them.
        for (first_file_key, second_file_key) in [("aaa", "bbb"), ("bbb", "aaa")] {
            let temp_root = std::env::temp_dir().join(format!(
                "rocm-cli-sdk-probe-tie-{first_file_key}-{}-{}",
                std::process::id(),
                unix_time_millis()
            ));
            let registry_dir = temp_root.join("runtimes/registry");
            fs::create_dir_all(&registry_dir)?;
            for (file, key) in [("first", first_file_key), ("second", second_file_key)] {
                let root = temp_root.join(key);
                let bin = root.join("bin");
                fs::create_dir_all(&bin)?;
                fs::write(
                    registry_dir.join(format!("{file}.json")),
                    serde_json::to_vec(&serde_json::json!({
                        "runtime_key": key,
                        "runtime_id": "therock-stable:gfx94X-dcgpu",
                        "installed_at_unix_ms": 2_000_u128,
                        "rocm_sdk": {
                            "import_ok": true,
                            "root_path": root,
                            "bin_path": bin,
                        },
                    }))?,
                )?;
            }

            let candidates = managed_therock_sdk_probe_candidates(&registry_dir);
            let expected_root_path = temp_root.join("aaa");
            let _ = fs::remove_dir_all(&temp_root);

            assert_eq!(
                candidates
                    .first()
                    .map(|candidate| candidate.root_path.clone()),
                Some(expected_root_path),
                "files first={first_file_key}, second={second_file_key}"
            );
        }
        Ok(())
    }

    /// `managed_therock_sdk_probe_candidates` surfaces the SDK's own recorded
    /// `library_paths` rather than dropping them.
    ///
    /// Those are what `examine`'s comgr/HIP search now reads to find a managed
    /// runtime's libraries (see `known_install_roots`/`install_library_dirs` in
    /// `examine/library_copies.rs`), in place of re-deriving the layout from
    /// `root_path` after the fact -- a guess that does not hold for every
    /// real install shape, which is what left a managed runtime's own code
    /// object manager library unseen on a real host
    /// (`examine-finds-the-managed-runtimes-own-compilation-library`). A
    /// candidate whose `library_paths` came back empty would defeat that fix
    /// silently, so this pins the field surviving the read.
    #[test]
    fn managed_sdk_probe_candidate_carries_recorded_library_paths() -> Result<()> {
        let (root, paths) = temp_app_paths("managed-sdk-library-paths");
        let registry = paths.data_dir.join("runtimes").join("registry");
        let site_packages = root.join("site-packages");
        let sdk_root = site_packages.join("_rocm_sdk_devel");
        let sdk_bin = sdk_root.join("bin");
        let comgr_dir = site_packages.join("_rocm_sdk_core").join("lib");
        fs::create_dir_all(&sdk_bin)?;
        fs::create_dir_all(&comgr_dir)?;
        fs::create_dir_all(&registry)?;
        fs::write(
            registry.join("runtime.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "runtime_id": "therock-release:gfx120X-all",
                "family": "gfx120X-all",
                "installed_at_unix_ms": 10,
                "rocm_sdk": {
                    "import_ok": true,
                    "site_packages": site_packages,
                    "root_path": sdk_root,
                    "bin_path": sdk_bin,
                    "library_paths": [comgr_dir]
                }
            }))?,
        )?;

        let candidates = managed_therock_sdk_probe_candidates(&registry);
        assert_eq!(candidates.len(), 1, "expected exactly one candidate");
        assert_eq!(
            candidates[0].library_paths,
            vec![comgr_dir],
            "the recorded library_paths must survive into the candidate, or the \
             comgr/HIP search has nowhere else reliable to find them"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// The SDK ships `libamd_smi.so.<n>` only; the bare name has to be made.
    #[cfg(target_os = "linux")]
    #[test]
    fn amd_smi_shim_links_the_bare_name_to_the_sdks_own_library() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-links");
        let sdk_lib = root.join("sdk").join("lib");
        let compat = root.join("env").join(RUNTIME_COMPAT_DIR_NAME);
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.1"), b"older")?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
        // The fully versioned file and the static archive beside it are not the
        // soname a dependent asks for.
        fs::write(sdk_lib.join("libamd_smi.so.26.2.2"), b"sdk")?;
        fs::write(sdk_lib.join("libamd_smi_static.a"), b"sdk")?;

        let shim = ensure_amd_smi_compat(&compat, std::slice::from_ref(&sdk_lib));

        assert_eq!(shim.as_deref(), Some(compat.as_path()));
        assert_eq!(
            fs::read_link(compat.join("libamd_smi.so"))?,
            sdk_lib.join("libamd_smi.so.26"),
            "the bare name must open the library torch has already loaded, not a second copy"
        );
        // Run again over a link that is already right, and over one left dangling
        // by an earlier install of another version.
        assert_eq!(
            ensure_amd_smi_compat(&compat, std::slice::from_ref(&sdk_lib)).as_deref(),
            Some(compat.as_path())
        );
        fs::remove_file(compat.join("libamd_smi.so"))?;
        std::os::unix::fs::symlink(
            sdk_lib.join("libamd_smi.so.25"),
            compat.join("libamd_smi.so"),
        )?;
        assert_eq!(
            ensure_amd_smi_compat(&compat, std::slice::from_ref(&sdk_lib)).as_deref(),
            Some(compat.as_path())
        );
        assert_eq!(
            fs::read_link(compat.join("libamd_smi.so"))?,
            sdk_lib.join("libamd_smi.so.26")
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Versions compare by number: `.so.8` is older than `.so.26` though it sorts
    /// after it, and a bare name in a later directory is found by the loader
    /// before the shim, so it needs none.
    #[cfg(target_os = "linux")]
    #[test]
    fn amd_smi_shim_picks_the_highest_soname_and_yields_to_a_later_bare_name() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-numeric");
        let first = root.join("first");
        let later = root.join("later");
        let compat = root.join("env").join(RUNTIME_COMPAT_DIR_NAME);
        fs::create_dir_all(&first)?;
        fs::create_dir_all(&later)?;
        fs::write(first.join("libamd_smi.so.8"), b"stale")?;
        fs::write(first.join("libamd_smi.so.26"), b"sdk")?;

        let dirs = [first.clone(), later.clone()];
        assert!(ensure_amd_smi_compat(&compat, &dirs).is_some());
        assert_eq!(
            fs::read_link(compat.join("libamd_smi.so"))?,
            first.join("libamd_smi.so.26")
        );

        fs::write(later.join("libamd_smi.so"), b"bare")?;
        let other = root.join("env2").join(RUNTIME_COMPAT_DIR_NAME);
        assert_eq!(ensure_amd_smi_compat(&other, &dirs), None);
        assert!(!other.join("libamd_smi.so").exists());
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Pins the current policy, not a layout the SDK is known to ship: the
    /// directory order decides first, so an earlier directory's soname wins over a
    /// numerically higher one in a later directory, and the highest number counts
    /// only among the sonames inside the directory that wins.
    #[cfg(target_os = "linux")]
    #[test]
    fn amd_smi_soname_comes_from_the_first_directory_that_has_one() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-dir-order");
        let first = root.join("first");
        let later = root.join("later");
        fs::create_dir_all(&first)?;
        fs::create_dir_all(&later)?;
        fs::write(first.join("libamd_smi.so.8"), b"lower, earlier directory")?;
        fs::write(
            first.join("libamd_smi.so.9"),
            b"highest in the earlier directory",
        )?;
        fs::write(
            later.join("libamd_smi.so.26"),
            b"higher number, later directory",
        )?;

        assert_eq!(
            amd_smi_library_needing_bare_name(&[first.clone(), later.clone()]),
            Some(first.join("libamd_smi.so.9"))
        );
        // Without the earlier directory the later one is used.
        assert_eq!(
            amd_smi_library_needing_bare_name(std::slice::from_ref(&later)),
            Some(later.join("libamd_smi.so.26"))
        );
        // An earlier directory with no soname, or one that cannot be read, is
        // skipped rather than deciding.
        let empty = root.join("empty");
        fs::create_dir_all(&empty)?;
        assert_eq!(
            amd_smi_library_needing_bare_name(&[empty, root.join("missing"), later.clone()]),
            Some(later.join("libamd_smi.so.26"))
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// A `libnuma.so.1` link an older release left here would hide the host's
    /// libnuma on every loader path that includes the directory. A launch clears
    /// it, and the diagnostic holds the directory back and writes nothing. A file
    /// that is not a symlink was not written by rocm-cli and stays.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_stale_numa_link_is_cleared_by_a_launch_and_held_back_by_a_diagnostic() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-stale-numa");
        let env_root = root.join("env");
        let python = env_root.join("bin").join("python");
        let compat = env_root.join(RUNTIME_COMPAT_DIR_NAME);
        let sdk_lib = root.join("sdk").join("lib");
        fs::create_dir_all(&sdk_lib)?;
        fs::create_dir_all(&compat)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
        let libs = std::slice::from_ref(&sdk_lib);
        let numa = compat.join("libnuma.so.1");

        assert!(ensure_amd_smi_compat_with(&compat, libs, || false).is_some());
        std::os::unix::fs::symlink("/does/not/exist", &numa)?;

        // The diagnostic: the link is right, but the numa link shadows a host
        // library, so the directory is held back and left as it was.
        assert_eq!(
            runtime_loader_path_entries_read_only_with(&python, libs, || false),
            vec![sdk_lib.clone()]
        );
        assert!(amd_smi_link_missing(&python, libs));
        assert!(numa.symlink_metadata().is_ok());

        // A launch clears it, and the diagnostic then accepts the directory.
        assert!(ensure_amd_smi_compat_with(&compat, libs, || false).is_some());
        assert!(numa.symlink_metadata().is_err());
        assert!(!amd_smi_link_missing(&python, libs));

        // Not a symlink: not ours, left alone, and no reason to hold back.
        fs::write(&numa, b"a real file")?;
        assert!(ensure_amd_smi_compat_with(&compat, libs, || false).is_some());
        assert!(numa.exists());
        assert!(!amd_smi_link_missing(&python, libs));
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// An interpreter outside a managed environment's `bin` folder has no shim
    /// directory, so the diagnostic does not call the link missing for it, where
    /// the same library set is reported missing for a managed one.
    #[cfg(target_os = "linux")]
    #[test]
    fn amd_smi_link_is_not_reported_missing_for_an_unmanaged_interpreter() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-link-unmanaged");
        let sdk_lib = root.join("sdk").join("lib");
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
        let libs = std::slice::from_ref(&sdk_lib);

        let managed = root.join("env").join("bin").join("python");
        let unmanaged = root.join("python");
        assert!(amd_smi_link_missing(&managed, libs));
        assert!(!amd_smi_link_missing(&unmanaged, libs));
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// A library directory that already holds the bare name needs no shim: the
    /// loader finds it there before it consults the host's cache.
    #[cfg(target_os = "linux")]
    #[test]
    fn amd_smi_shim_is_not_written_when_the_sdk_ships_the_bare_name() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-bare");
        let sdk_lib = root.join("sdk").join("lib");
        let compat = root.join("env").join(RUNTIME_COMPAT_DIR_NAME);
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
        std::os::unix::fs::symlink("libamd_smi.so.26", sdk_lib.join("libamd_smi.so"))?;

        assert_eq!(ensure_amd_smi_compat(&compat, &[sdk_lib]), None);
        assert!(
            !compat.exists(),
            "nothing may be written when no shim is due"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// No amd-smi library in any recorded directory, or none recorded at all.
    #[test]
    fn amd_smi_shim_is_not_written_without_an_sdk_library() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-none");
        let empty = root.join("sdk").join("lib");
        let compat = root.join("env").join(RUNTIME_COMPAT_DIR_NAME);
        fs::create_dir_all(&empty)?;
        fs::write(empty.join("libamd_smi_static.a"), b"x")?;

        assert_eq!(
            ensure_amd_smi_compat(&compat, &[empty, root.join("missing")]),
            None
        );
        assert_eq!(ensure_amd_smi_compat(&compat, &[]), None);
        assert!(!compat.exists());
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// What an interpreter outside an engine launch gets on its loader path: the
    /// recorded directories first, the shim directory after them.
    #[cfg(target_os = "linux")]
    #[test]
    fn runtime_loader_path_entries_append_the_shim_directory() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-entries");
        let env_root = root.join("env");
        let python = env_root.join("bin").join("python");
        let sdk_lib = root.join("sdk").join("lib");
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;

        let entries = runtime_loader_path_entries(&python, std::slice::from_ref(&sdk_lib));
        assert_eq!(
            entries,
            vec![sdk_lib.clone(), env_root.join(RUNTIME_COMPAT_DIR_NAME)]
        );
        // An interpreter outside a managed environment has nowhere to keep a shim.
        assert_eq!(
            runtime_loader_path_entries(&root.join("python"), std::slice::from_ref(&sdk_lib)),
            vec![sdk_lib]
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Only a fully versioned file is not the soname a dependent asks for.
    #[test]
    fn amd_smi_shim_is_not_written_for_a_fully_versioned_file_alone() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-versioned-only");
        let sdk_lib = root.join("sdk").join("lib");
        let compat = root.join("env").join(RUNTIME_COMPAT_DIR_NAME);
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.26.2.2"), b"sdk")?;
        assert_eq!(ensure_amd_smi_compat(&compat, &[sdk_lib]), None);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// A diagnostic reads the shim directory where it exists and never makes it.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_read_only_entries_never_write_the_shim() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-read-only");
        let env_root = root.join("env");
        let python = env_root.join("bin").join("python");
        let sdk_lib = root.join("sdk").join("lib");
        fs::create_dir_all(&sdk_lib)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;

        let before = runtime_loader_path_entries_read_only(&python, std::slice::from_ref(&sdk_lib));
        assert_eq!(before, vec![sdk_lib.clone()]);
        assert!(!env_root.exists(), "a diagnostic must not create anything");

        runtime_loader_path_entries(&python, std::slice::from_ref(&sdk_lib));
        let after = runtime_loader_path_entries_read_only(&python, std::slice::from_ref(&sdk_lib));
        assert_eq!(after, vec![sdk_lib, env_root.join(RUNTIME_COMPAT_DIR_NAME)]);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// A `libmpi_cxx.so.40` stub in the shim directory shadows a real host
    /// `libmpi_cxx` once the directory is on a loader path, and the amd-smi link
    /// puts it there for every caller. So the shared helpers clear the stub where
    /// the host has a real library, and leave it where the host has none (it may
    /// be the library torch is loading then).
    #[cfg(target_os = "linux")]
    #[test]
    fn the_shared_helpers_clear_a_leftover_mpi_cxx_stub_only_beside_a_real_library() -> Result<()> {
        for (real_libmpi_cxx, stub_remains) in [(true, false), (false, true)] {
            let (root, _) = temp_app_paths("amd-smi-shim-stub");
            let env_root = root.join("env");
            let python = env_root.join("bin").join("python");
            let compat = env_root.join(RUNTIME_COMPAT_DIR_NAME);
            let stub = compat.join("libmpi_cxx.so.40");
            let sdk_lib = root.join("sdk").join("lib");
            fs::create_dir_all(&sdk_lib)?;
            fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
            let libs = std::slice::from_ref(&sdk_lib);

            // The helper a launch calls with the directory.
            fs::create_dir_all(&compat)?;
            fs::write(&stub, b"stub")?;
            assert_eq!(
                ensure_amd_smi_compat_with(&compat, libs, || real_libmpi_cxx).as_deref(),
                Some(compat.as_path())
            );
            assert_eq!(
                stub.exists(),
                stub_remains,
                "real host library: {real_libmpi_cxx}"
            );

            // The helper the install device probe calls with an interpreter.
            fs::write(&stub, b"stub")?;
            let entries = runtime_loader_path_entries_with(&python, libs, || real_libmpi_cxx);
            assert_eq!(entries, vec![sdk_lib.clone(), compat.clone()]);
            assert_eq!(
                stub.exists(),
                stub_remains,
                "real host library: {real_libmpi_cxx}"
            );
            fs::remove_dir_all(root).ok();
        }
        Ok(())
    }

    /// A diagnostic holds the shim directory back where a launch would not leave
    /// it as it is: a link that goes to another library (an in-place SDK upgrade),
    /// or a stub that a real host library should win over. It writes nothing
    /// either way.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_read_only_entries_do_not_trust_a_link_or_a_stub_a_launch_would_change() -> Result<()> {
        let (root, _) = temp_app_paths("amd-smi-shim-read-only-stale");
        let env_root = root.join("env");
        let python = env_root.join("bin").join("python");
        let compat = env_root.join(RUNTIME_COMPAT_DIR_NAME);
        let sdk_lib = root.join("sdk").join("lib");
        fs::create_dir_all(&sdk_lib)?;
        fs::create_dir_all(&compat)?;
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk")?;
        fs::write(root.join("older.so.25"), b"older")?;
        let libs = std::slice::from_ref(&sdk_lib);
        let read = |real: bool| runtime_loader_path_entries_read_only_with(&python, libs, || real);
        let link = compat.join("libamd_smi.so");

        // Another SDK's library, and one that is gone.
        for target in [root.join("older.so.25"), root.join("gone")] {
            std::os::unix::fs::symlink(&target, &link)?;
            assert_eq!(
                read(false),
                vec![sdk_lib.clone()],
                "link to {}",
                target.display()
            );
            assert!(amd_smi_link_missing(&python, libs));
            fs::remove_file(&link)?;
        }

        // The right link, and then a stub beside it.
        std::os::unix::fs::symlink(sdk_lib.join("libamd_smi.so.26"), &link)?;
        let healthy = vec![sdk_lib.clone(), compat.clone()];
        assert_eq!(read(true), healthy);
        assert_eq!(read(false), healthy);
        fs::write(compat.join("libmpi_cxx.so.40"), b"stub")?;
        assert_eq!(
            read(false),
            healthy,
            "no real host library: the stub may be in use"
        );
        assert_eq!(read(true), vec![sdk_lib.clone()]);
        assert!(
            compat.join("libmpi_cxx.so.40").exists(),
            "a diagnostic never removes it"
        );
        fs::remove_dir_all(root).ok();
        Ok(())
    }
}
