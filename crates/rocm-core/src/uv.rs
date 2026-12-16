// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Acquisition and invocation helpers for the [`uv`](https://github.com/astral-sh/uv)
//! package manager.
//!
//! `uv` provisions the managed Python runtimes (virtual environments and their
//! packages).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::runtime::{
    managed_tools_dir, managed_uv_cache_dir, runtime_is_windows, runtime_os_name,
};
use crate::{AppPaths, FileLock, download_file_to_path, unix_time_millis};

/// Default network timeout, in seconds, applied to `uv` HTTP operations.
pub const DEFAULT_UV_TIMEOUT_SECS: u64 = 600;

/// Environment variable consulted to point at a preinstalled `uv` binary, bypassing the
/// managed download (used by orchestrators and for offline/air-gapped hosts).
pub const UV_BINARY_ENV: &str = "ROCM_CLI_UV_BINARY";

/// Environment variable used to choose the downloaded `uv` release (e.g. `0.8.4`, or
/// `latest` for the newest published one). Defaults to [`DEFAULT_UV_VERSION`].
pub const UV_VERSION_ENV: &str = "ROCM_CLI_UV_VERSION";

/// The `uv` release downloaded when [`UV_VERSION_ENV`] names none.
///
/// Pinned rather than `latest`: a new `uv` release can stop accepting a wheel that the
/// one before it installed, and the managed `uv` is what installs the ROCm SDK. `uv`
/// 0.14.0 began rejecting any wheel whose console or GUI script name holds a character
/// other than a letter, digit, `.`, `-` or `_`. `rocm-sdk-core` declares the console
/// script `amdclang++`, so installing the 10.2.0 SDK wheels with a freshly downloaded
/// `uv` failed with `Invalid entry point name in [console_scripts]`. 0.13.17 is the
/// last release before 0.14.0. Raise this once the SDK wheels `rocm install sdk`
/// installs pass that check. `ROCM_CLI_UV_VERSION=latest` fetches the newest release
/// once: the copy is kept in `tools/uv/latest` and reused until it is removed.
/// `resolve_uv_version` is where the default is applied.
pub const DEFAULT_UV_VERSION: &str = "0.13.17";

/// Environment variable used to tune the `uv` network timeout, in seconds. Falls back to
/// the legacy `ROCM_CLI_PIP_TIMEOUT_SECS` for compatibility.
pub const UV_TIMEOUT_ENV: &str = "ROCM_CLI_UV_TIMEOUT_SECS";
const LEGACY_PIP_TIMEOUT_ENV: &str = "ROCM_CLI_PIP_TIMEOUT_SECS";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManagedUvManifest {
    version: String,
    asset: String,
    source_url: String,
    executable: PathBuf,
    installed_at_unix_ms: u128,
}

/// The platform-specific file name of the `uv` executable.
pub const fn uv_binary_name() -> &'static str {
    if runtime_is_windows() { "uv.exe" } else { "uv" }
}

/// The network timeout applied to `uv` operations, honoring `ROCM_CLI_UV_TIMEOUT_SECS`
/// then the legacy `ROCM_CLI_PIP_TIMEOUT_SECS`.
pub fn uv_http_timeout_secs() -> u64 {
    env_secs(UV_TIMEOUT_ENV)
        .or_else(|| env_secs(LEGACY_PIP_TIMEOUT_ENV))
        .unwrap_or(DEFAULT_UV_TIMEOUT_SECS)
}

/// Environment variable `uv` reads to locate its content-addressed cache.
pub const UV_CACHE_DIR_ENV: &str = "UV_CACHE_DIR";

/// Environment variable used to place the `uv` cache explicitly.
///
/// Namespaced like the other rocm-cli knobs in this module so that a `UV_CACHE_DIR` a
/// developer exported for unrelated Python work is distinguishable from a deliberate
/// choice about rocm-cli.
pub const UV_CACHE_DIR_OVERRIDE_ENV: &str = "ROCM_CLI_UV_CACHE_DIR";

/// Environment variable `uv` reads to locate the interpreters `uv python install` fetches.
pub const UV_PYTHON_INSTALL_DIR_ENV: &str = "UV_PYTHON_INSTALL_DIR";

/// Environment variable `uv` reads to decide whether it may download a Python of its own.
/// Set to `never`, `uv` uses only an interpreter it already finds and otherwise fails; left
/// unset, a command that finds none for the version it was asked about (`uv pip compile
/// --python-version`, for one) downloads one into [`UV_PYTHON_INSTALL_DIR_ENV`].
pub const UV_PYTHON_DOWNLOADS_ENV: &str = "UV_PYTHON_DOWNLOADS";

/// Where `uv python install` puts the interpreters rocm-cli provisions.
///
/// Under the managed root so an isolated `ROCM_CLI_DATA_DIR` is self-contained and deleting it leaves no
/// interpreter behind (issue #1137).
///
/// Resolved through symlinks first, the same way the runtime install root is
/// (see `resolved_install_root` in `apps/rocm/src/therock.rs`) and for the
/// same reason: `uv python install` bakes this directory into its own
/// version-alias symlink (e.g. `cpython-3.14 -> cpython-3.14.10-...`), so a
/// root reached through a link leaves that symlink naming the route taken to
/// get there rather than the place the interpreter actually lives. Once the
/// link goes — a data directory moved onto another volume and linked back, or a
/// `$TMPDIR` that is itself a link — every venv created with this interpreter as
/// its base is left with a `bin/python` that resolves nowhere. See ROCMAI-1591.
fn managed_python_dir(root: &Path) -> PathBuf {
    let dir = crate::runtime::normalize_runtime_path_for_host(root).join("python");
    crate::runtime::resolve_path_through_symlinks(&dir)
}

/// Where the `uv` cache for a spawned command comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UvCacheSource {
    /// Derived from the managed data directory.
    Managed(PathBuf),
    /// Set explicitly via [`UV_CACHE_DIR_OVERRIDE_ENV`].
    Override(PathBuf),
    /// Inherited from an ambient [`UV_CACHE_DIR_ENV`] in the environment.
    Inherited(PathBuf),
}

impl UvCacheSource {
    /// The cache directory this source resolves to.
    pub fn path(&self) -> &Path {
        match self {
            Self::Managed(path) | Self::Override(path) | Self::Inherited(path) => path,
        }
    }

    /// Whether the managed colocation was bypassed, so callers can report it.
    pub const fn is_override(&self) -> bool {
        !matches!(self, Self::Managed(_))
    }
}

/// Resolve the `uv` cache directory from the managed paths and the two override
/// variables.
///
/// Precedence: [`UV_CACHE_DIR_OVERRIDE_ENV`] (a deliberate rocm-cli choice), then an
/// ambient [`UV_CACHE_DIR_ENV`] (kept so the e2e harness can share one cache across
/// scenarios), then the managed location beside the environments `uv` populates.
///
/// Blank and whitespace-only values are ignored in both cases, matching `uv_version` and
/// `env_secs` in this module — `UV_CACHE_DIR="   "` is a leftover, not a choice.
pub fn uv_cache_source(paths: &AppPaths) -> UvCacheSource {
    resolve_uv_cache_source(
        paths,
        std::env::var_os(UV_CACHE_DIR_OVERRIDE_ENV).as_deref(),
        std::env::var_os(UV_CACHE_DIR_ENV).as_deref(),
    )
}

fn resolve_uv_cache_source(
    paths: &AppPaths,
    override_dir: Option<&OsStr>,
    inherited_dir: Option<&OsStr>,
) -> UvCacheSource {
    if let Some(value) = meaningful_cache_dir(override_dir) {
        return UvCacheSource::Override(value);
    }
    if let Some(value) = meaningful_cache_dir(inherited_dir) {
        return UvCacheSource::Inherited(value);
    }
    UvCacheSource::Managed(managed_uv_cache_dir(&paths.data_dir))
}

/// A cache path is meaningful only when it is present and not blank. `OsStr` has no
/// `trim`, so trimming is done on the lossy view and the original value is kept when it
/// survives — a path is never silently rewritten.
fn meaningful_cache_dir(value: Option<&OsStr>) -> Option<PathBuf> {
    let value = value?;
    let trimmed = value.to_string_lossy();
    let trimmed = trimmed.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

/// Environment pairs to apply when spawning `uv`.
///
/// Network behavior is configured consistently (uv reads `UV_HTTP_TIMEOUT` rather than
/// accepting a `--timeout` flag) and the cache lives beside the managed environments it
/// populates.
///
/// Without a cache inside the managed root, `uv` caches under `$HOME/.cache/uv`; when
/// reaching that from the data directory crosses a mount point, `uv` cannot hardlink and
/// silently copies every file, so each environment carries a full duplicate of the SDK
/// and torch stack. Note it is the mount, not the filesystem: Linux refuses a hardlink
/// across two mounts even when both resolve to the same underlying filesystem, so a bind
/// mount or a `subPath` volume is enough to trigger the copy fallback.
///
/// It also sets [`UV_PYTHON_INSTALL_DIR_ENV`] to `<data dir>/python` (see
/// `managed_python_dir`), so the interpreters `uv python install` fetches are removed
/// with the data directory; the pair is left out when the ambient
/// [`UV_PYTHON_INSTALL_DIR_ENV`] already names a non-blank directory, which uv then
/// reads as it is (see `resolve_uv_python_install_dir`).
///
/// Note this colocates with the *data directory*, not with a `--prefix` install root; see
/// the `--prefix` caveat in `docs/manual-testing.md`.
pub fn uv_command_env(paths: &AppPaths) -> Vec<(String, String)> {
    uv_command_env_with(
        paths,
        uv_cache_source(paths),
        std::env::var_os(UV_PYTHON_INSTALL_DIR_ENV).as_deref(),
    )
}

/// [`uv_command_env`] with the ambient values passed in, so a test can take either side
/// without touching the process environment.
fn uv_command_env_with(
    paths: &AppPaths,
    cache: UvCacheSource,
    inherited_python_dir: Option<&OsStr>,
) -> Vec<(String, String)> {
    let mut env = uv_command_env_for_cache(cache);
    if let Some(dir) = resolve_uv_python_install_dir(paths, inherited_python_dir) {
        env.push((UV_PYTHON_INSTALL_DIR_ENV.to_owned(), dir));
    }
    env
}

/// The managed interpreter directory to hand `uv`, or `None` when an ambient
/// [`UV_PYTHON_INSTALL_DIR_ENV`] already names one (kept, as the cache variable is, so a
/// deliberate choice is honoured). Blank values count as unset.
fn resolve_uv_python_install_dir(paths: &AppPaths, inherited: Option<&OsStr>) -> Option<String> {
    if meaningful_cache_dir(inherited).is_some() {
        return None;
    }
    Some(
        managed_python_dir(&paths.data_dir)
            .to_string_lossy()
            .into_owned(),
    )
}

fn uv_command_env_for_cache(cache: UvCacheSource) -> Vec<(String, String)> {
    vec![
        (
            "UV_HTTP_TIMEOUT".to_owned(),
            uv_http_timeout_secs().to_string(),
        ),
        (
            UV_CACHE_DIR_ENV.to_owned(),
            cache.path().to_string_lossy().into_owned(),
        ),
    ]
}

/// Arguments for `uv venv`, creating an environment at `env_root` using `python`.
pub fn uv_venv_args(python: &Path, env_root: &Path) -> Vec<String> {
    vec![
        "venv".to_owned(),
        "--python".to_owned(),
        python.to_string_lossy().into_owned(),
        env_root.to_string_lossy().into_owned(),
    ]
}

/// Base arguments for `uv pip install` targeting the interpreter `venv_python`. Callers
/// append index/cache/package arguments.
pub fn uv_pip_install_base(venv_python: &Path) -> Vec<String> {
    vec![
        "pip".to_owned(),
        "install".to_owned(),
        "--python".to_owned(),
        venv_python.to_string_lossy().into_owned(),
    ]
}

/// Arguments for `uv pip freeze` targeting the interpreter `venv_python`.
///
/// `--color never`, same as its sibling [`uv_pip_check_args`]: this output is parsed too,
/// and a `FORCE_COLOR`/`CLICOLOR_FORCE` escape prefix would break the `name==version`
/// line parsing just as it would break the check parsing there.
pub fn uv_pip_freeze_args(venv_python: &Path) -> Vec<String> {
    vec![
        "pip".to_owned(),
        "freeze".to_owned(),
        "--color".to_owned(),
        "never".to_owned(),
        "--python".to_owned(),
        venv_python.to_string_lossy().into_owned(),
    ]
}

/// Arguments for `uv pip check` targeting the interpreter `venv_python`.
///
/// `--color never` is not cosmetic: this output is parsed, and `uv` colorizes its
/// findings whenever `FORCE_COLOR` / `CLICOLOR_FORCE` is exported — even when stderr is
/// a pipe rather than a terminal. The escape prefix would push every finding past the
/// parser, which reads as "the check could not run" and silently restores the very
/// behavior the check exists to catch.
pub fn uv_pip_check_args(venv_python: &Path) -> Vec<String> {
    vec![
        "pip".to_owned(),
        "check".to_owned(),
        "--color".to_owned(),
        "never".to_owned(),
        "--python".to_owned(),
        venv_python.to_string_lossy().into_owned(),
    ]
}

/// One unsatisfied `Requires-Dist` in an environment, as reported by `uv pip check`.
///
/// The managed runtime venv has more than one owner: `rocm install sdk` writes the
/// TheRock torch stack into it, and engines installed against that runtime write their
/// own pinned dependencies over the top. Either side can leave the other's requirements
/// unmet without removing any package, so "the distribution is importable" is not
/// evidence that it can run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyViolation {
    /// Distribution whose `Requires-Dist` is unsatisfied (the requirer, not the
    /// package at the wrong version).
    pub requiring: String,
    /// The line `uv` reported, kept verbatim so the user sees the requirement and the
    /// installed version exactly as the resolver saw them.
    pub detail: String,
}

/// Opening frame of every line `uv pip check` emits about a distribution.
const UV_CHECK_VIOLATION_PREFIX: &str = "The package `";

/// What follows the requirer's name on an unsatisfied-requirement line specifically.
///
/// The trailing backtick is the whole point: `uv` reports several other conditions under
/// the same opening frame — a missing `WHEEL`/`METADATA` file, an unsatisfied
/// `Requires-Python`, a package with multiple installed distributions — and none of them
/// is a `Requires-Dist` a reinstall of the requirer can resolve. Only a requirement
/// `uv` quotes is one.
pub(crate) const UV_CHECK_REQUIREMENT_INFIX: &str = " requires `";

/// Report the unsatisfied `Requires-Dist` entries in the environment at `venv_python`.
///
/// An empty vector means every installed distribution's requirements are met. `uv pip
/// check` writes its findings to stderr and exits non-zero when it finds any, so a
/// non-zero exit with parsed findings is a successful check — but a non-zero exit with
/// nothing parsed is a failed invocation (missing interpreter, unusable `uv`) and is
/// surfaced as an error rather than mistaken for a clean environment.
pub fn check_dependencies(
    paths: &AppPaths,
    venv_python: &Path,
) -> Result<Vec<DependencyViolation>> {
    let uv = ensure_uv_binary(paths).context("failed to acquire uv binary for dependency check")?;
    let output = Command::new(&uv)
        .args(uv_pip_check_args(venv_python))
        .envs(uv_command_env(paths))
        .output()
        .with_context(|| format!("failed to run {} pip check", uv.display()))?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let violations = parse_dependency_violations(&stderr);
    if output.status.success() {
        return Ok(Vec::new());
    }
    if violations.is_empty() {
        bail!(
            "`uv pip check` failed for {}: {}",
            venv_python.display(),
            stderr.trim()
        );
    }
    Ok(violations)
}

/// The violations whose requirer is `distribution`, matched case-insensitively.
///
/// Environments that host an inference engine routinely carry unrelated upstream
/// conflicts between third-party packages. Callers filter to the distribution they own
/// so those do not bury the one finding they can act on.
pub fn violations_requiring<'a>(
    violations: &'a [DependencyViolation],
    distribution: &str,
) -> Vec<&'a DependencyViolation> {
    violations
        .iter()
        .filter(|violation| violation.requiring.eq_ignore_ascii_case(distribution))
        .collect()
}

/// What a violation line is *about*: the required package and what is there instead.
///
/// `DependencyViolation` keeps `uv`'s line verbatim, which is right for display but
/// leaves every caller wanting to reason about a violation to re-parse it. Both the
/// CLI and the vLLM engine need the same two fields to tell a deliberate divergence
/// from a defect, so the parse lives here once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViolationSubject {
    /// The package whose requirement is unsatisfied — `torch` in
    /// ``requires `torch==2.11.0+rocm7.13.0` ``.
    pub package: String,
    /// The exact version the requirement pins, or `None` for any looser requirement.
    ///
    /// Only an exact pin says which release the requirer was built against, which is
    /// the question callers reasoning about a divergence actually have.
    pub required: Option<String>,
    /// The version installed instead, or `None` when `uv` reported the package as
    /// not installed at all.
    pub installed: Option<String>,
}

/// Pull the required package and the installed version out of one violation line.
///
/// `uv` frames the line as ``The package `<requirer>` requires `<spec>`, but
/// `<version>` is installed``. Returns `None` for anything that does not carry both
/// halves of that frame, so a differently-shaped diagnostic yields no subject rather
/// than a confidently wrong one.
pub fn violation_subject(detail: &str) -> Option<ViolationSubject> {
    let (_, rest) = detail.split_once(UV_CHECK_REQUIREMENT_INFIX)?;
    let (spec, rest) = rest.split_once('`')?;
    let package = spec
        .split(|character: char| {
            !(character.is_alphanumeric()
                || character == '-'
                || character == '_'
                || character == '.')
        })
        .next()
        .filter(|name| !name.is_empty())?
        .to_owned();
    // A compound specifier (`>=1.0,<2.0`) pins nothing, and neither does a single
    // inequality; only a lone `==` names the release the requirer was built against.
    let required = spec
        .split_once("==")
        .map(|(_, version)| version.trim())
        .filter(|version| !version.is_empty() && !version.contains(','))
        .map(str::to_owned);
    // `, but it's not installed` carries no version and correctly yields `None`.
    let installed = rest
        .split_once(", but `")
        .and_then(|(_, tail)| tail.split_once('`'))
        .map(|(version, _)| version.to_owned());
    Some(ViolationSubject {
        package,
        required,
        installed,
    })
}

/// Split a version into its public part and its local segment.
///
/// `2.11.0+rocm7.13.0` -> `("2.11.0", Some("rocm7.13.0"))`. The local segment is the
/// build identifier: for TheRock wheels it names the ROCm build, and for an engine's
/// own index it is an opaque commit tag. Telling those two apart is what lets a
/// caller take the release from one source and the build from another.
pub fn split_local_version(version: &str) -> (&str, Option<&str>) {
    match version.split_once('+') {
        Some((base, local)) => (base, Some(local)),
        None => (version, None),
    }
}

/// Pull the unsatisfied-requirement lines out of a `uv pip check` stderr body.
///
/// `uv` frames one as ``The package `<requirer>` requires `<spec>`, but `<version>` is
/// installed`` (or `` but it's not installed``), among progress lines (`Using Python
/// ...`, `Checked N packages ...`, `Found N incompatibilities`) and reports of other
/// conditions that share the opening frame. Both halves of the frame are required, so
/// neither a change in the surrounding chatter nor a differently-shaped `uv` diagnostic
/// can invent a violation.
fn parse_dependency_violations(stderr: &str) -> Vec<DependencyViolation> {
    stderr
        .lines()
        .map(str::trim)
        .filter_map(|line| {
            let requirer = line.strip_prefix(UV_CHECK_VIOLATION_PREFIX)?;
            let (requirer, rest) = requirer.split_once('`')?;
            rest.starts_with(UV_CHECK_REQUIREMENT_INFIX)
                .then(|| DependencyViolation {
                    requiring: requirer.to_owned(),
                    detail: line.to_owned(),
                })
        })
        .collect()
}

/// Ensure a usable `uv` binary is available, downloading and caching one if needed.
/// Returns the path to the executable.
///
/// A binary named by [`UV_BINARY_ENV`] is returned as-is: it is the user's, so it is
/// never locked, downloaded over, or replaced.
pub fn ensure_uv_binary(paths: &AppPaths) -> Result<PathBuf> {
    if let Some(path) = uv_binary_override() {
        return Ok(path);
    }

    let version = uv_version();
    let asset = uv_asset_name()?;
    let url = uv_download_url(&version, &asset);
    install_managed_uv(
        paths,
        &ManagedUvRelease {
            version,
            asset,
            url,
        },
    )
}

/// A `uv` that is already available, without acquiring one.
///
/// That is the binary named by [`UV_BINARY_ENV`], or else the managed copy of the
/// release [`UV_VERSION_ENV`] selects that a previous install left behind: a copy of
/// another release is not found.
///
/// This is [`ensure_uv_binary`] stopped short of its download. It never downloads,
/// takes a lock, or creates a folder (not even the managed tools folder), and `None`
/// is the answer when `ensure_uv_binary` would have had to fetch one. A caller that
/// must leave the machine untouched (a preview) asks this instead and goes without
/// `uv` on `None`. A managed copy is only reported once it runs, which is the same
/// test `ensure_uv_binary` applies before it reuses one.
pub fn find_uv_binary(paths: &AppPaths) -> Option<PathBuf> {
    if let Some(path) = uv_binary_override() {
        return Some(path);
    }
    find_managed_uv(paths, &uv_version())
}

/// The installed managed `uv` of `version`, when it runs. Looks and creates nothing.
fn find_managed_uv(paths: &AppPaths, version: &str) -> Option<PathBuf> {
    usable_uv_in(&managed_uv_install_dir(paths, version), uv_binary_name())
}

/// Where the managed `uv` of `version` is installed: `tools/uv/<version>` under the
/// data folder. Shared by the install and by [`find_uv_binary`] so that a copy one
/// installs is the copy the other finds.
fn managed_uv_install_dir(paths: &AppPaths, version: &str) -> PathBuf {
    managed_uv_root(paths).join(slug(version))
}

fn managed_uv_root(paths: &AppPaths) -> PathBuf {
    managed_tools_dir(&paths.data_dir).join("uv")
}

/// Which `uv` release to install, resolved from the environment by
/// [`ensure_uv_binary`] so the install itself never reads it.
struct ManagedUvRelease {
    version: String,
    asset: String,
    url: String,
}

/// Return the managed `uv` for `release`, downloading and publishing it first if no
/// usable copy is installed.
///
/// Several `rocm` processes can need `uv` at once on a fresh machine (`rocm install
/// sdk` alongside a vLLM or ComfyUI install, say). The download, extract and publish
/// therefore run under a per-version [`FileLock`], and the installed copy is checked
/// again once the lock is held: a process that waited behind another one's install
/// reuses that result instead of downloading again and deleting the copy the first
/// process has just handed to its caller. The unlocked check before it keeps the
/// common already-installed case lock-free.
///
/// The lock is a leaf: nothing below acquires another lock, so it cannot take part in
/// a lock-order inversion with the managed-launch or daemon-autostart locks.
fn install_managed_uv(paths: &AppPaths, release: &ManagedUvRelease) -> Result<PathBuf> {
    let uv_root = managed_uv_root(paths);
    let version_slug = slug(&release.version);
    let install_dir = managed_uv_install_dir(paths, &release.version);
    let binary_name = uv_binary_name();

    if let Some(existing) = usable_uv_in(&install_dir, binary_name) {
        return Ok(existing);
    }

    let _install_lock = FileLock::acquire(uv_install_lock_path(&uv_root, &version_slug))?;
    if let Some(existing) = usable_uv_in(&install_dir, binary_name) {
        return Ok(existing);
    }
    #[cfg(test)]
    test_hooks::before_download(&install_dir);

    let ManagedUvRelease {
        version,
        asset,
        url,
    } = release;
    let archive_path = paths
        .cache_dir
        .join("tools")
        .join("uv")
        .join(&version_slug)
        .join(asset);
    eprintln!("Downloading uv ({version}) from {url}");
    download_file_to_path(
        url,
        &archive_path,
        Duration::from_secs(uv_http_timeout_secs()),
    )
    .with_context(|| format!("failed to download uv from {url}"))?;

    let staging = uv_staging_dir(&uv_root, &version_slug);
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)
        .with_context(|| format!("failed to create {}", staging.display()))?;
    let published = publish_staged_uv(&archive_path, &staging, &install_dir, binary_name);
    if published.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    let binary = published?;

    let manifest = ManagedUvManifest {
        version: version.clone(),
        asset: asset.clone(),
        source_url: url.clone(),
        executable: binary.clone(),
        installed_at_unix_ms: unix_time_millis(),
    };
    write_uv_manifest(paths, &manifest);
    let _ = std::fs::remove_file(&archive_path);

    Ok(binary)
}

/// Extract `archive_path` into `staging`, then move it into place as `install_dir`.
/// The caller must hold the install lock: the publish replaces whatever is there.
fn publish_staged_uv(
    archive_path: &Path,
    staging: &Path,
    install_dir: &Path,
    binary_name: &str,
) -> Result<PathBuf> {
    extract_archive(archive_path, staging)
        .with_context(|| format!("failed to extract uv archive {}", archive_path.display()))?;

    let staged_binary = find_binary_in(staging, binary_name).with_context(|| {
        format!(
            "uv archive {} did not contain a `{binary_name}` executable",
            archive_path.display()
        )
    })?;
    make_executable(&staged_binary)?;

    let _ = std::fs::remove_dir_all(install_dir);
    if let Some(parent) = install_dir.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    std::fs::rename(staging, install_dir).or_else(|_| {
        let _ = std::fs::remove_dir_all(install_dir);
        std::fs::rename(staging, install_dir)
    })?;

    let binary = find_binary_in(install_dir, binary_name).with_context(|| {
        format!(
            "uv executable missing after install at {}",
            install_dir.display()
        )
    })?;
    if !uv_binary_is_usable(&binary) {
        bail!("downloaded uv at {} is not runnable", binary.display());
    }
    Ok(binary)
}

/// The installed `uv` in `install_dir`, if there is one and it runs.
fn usable_uv_in(install_dir: &Path, binary_name: &str) -> Option<PathBuf> {
    find_binary_in(install_dir, binary_name).filter(|binary| uv_binary_is_usable(binary))
}

/// The lock serializing installs of one `uv` version: `tools/uv/<version>.lock`, a
/// sibling of the version directory rather than a file inside it, because the publish
/// deletes and replaces that directory.
fn uv_install_lock_path(uv_root: &Path, version_slug: &str) -> PathBuf {
    uv_root.join(format!("{version_slug}.lock"))
}

/// A fresh staging directory beside the version directory. The name is appended to
/// the version rather than built with `Path::with_extension`, which would read a dotted
/// version such as `0.5.1` as having the extension `1` and drop it.
fn uv_staging_dir(uv_root: &Path, version_slug: &str) -> PathBuf {
    uv_root.join(format!(
        "{version_slug}.tmp-{}-{}",
        std::process::id(),
        unix_time_millis()
    ))
}

#[cfg(test)]
mod test_hooks {
    //! A seam for forcing interleavings in [`super::install_managed_uv`]'s tests.

    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, PoisonError};

    type Hook = Arc<dyn Fn() + Send + Sync>;

    static BEFORE_DOWNLOAD: Mutex<Vec<(PathBuf, Hook)>> = Mutex::new(Vec::new());

    /// Run `hook` whenever an install into `install_dir` has committed to
    /// downloading. Keyed by directory so concurrent tests do not see each other's.
    #[cfg_attr(not(unix), allow(dead_code))] // its only user is a unix-only test
    pub(super) fn set_before_download(install_dir: &Path, hook: Hook) {
        BEFORE_DOWNLOAD
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((install_dir.to_path_buf(), hook));
    }

    #[cfg_attr(not(unix), allow(dead_code))] // its only user is a unix-only test
    pub(super) fn clear_before_download(install_dir: &Path) {
        BEFORE_DOWNLOAD
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(dir, _)| dir != install_dir);
    }

    pub(super) fn before_download(install_dir: &Path) {
        let hooks: Vec<Hook> = BEFORE_DOWNLOAD
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(dir, _)| dir == install_dir)
            .map(|(_, hook)| Arc::clone(hook))
            .collect();
        for hook in hooks {
            hook();
        }
    }
}

fn uv_binary_override() -> Option<PathBuf> {
    let value = std::env::var_os(UV_BINARY_ENV)?;
    if value.is_empty() {
        return None;
    }
    let path = PathBuf::from(value);
    path.is_file().then_some(path)
}

fn uv_version() -> String {
    resolve_uv_version(std::env::var(UV_VERSION_ENV).ok().as_deref())
}

/// The release to download for the value of [`UV_VERSION_ENV`]: that value trimmed, or
/// [`DEFAULT_UV_VERSION`] when it is unset or blank.
fn resolve_uv_version(requested: Option<&str>) -> String {
    requested
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_UV_VERSION)
        .to_owned()
}

fn uv_asset_name() -> Result<String> {
    let triple = match (runtime_os_name(), std::env::consts::ARCH) {
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        ("windows", "aarch64") => "aarch64-pc-windows-msvc",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        (os, arch) => bail!("unsupported platform for uv download: {os}/{arch}"),
    };
    let extension = if runtime_is_windows() {
        "zip"
    } else {
        "tar.gz"
    };
    Ok(format!("uv-{triple}.{extension}"))
}

fn uv_download_url(version: &str, asset: &str) -> String {
    if version == "latest" {
        format!("https://github.com/astral-sh/uv/releases/latest/download/{asset}")
    } else {
        format!("https://github.com/astral-sh/uv/releases/download/{version}/{asset}")
    }
}

fn extract_archive(archive_path: &Path, target_dir: &Path) -> Result<()> {
    // System `tar` handles both `.tar.gz` (-xf auto-detects gzip) and `.zip` (bsdtar on
    // Windows 10+), avoiding extra archive crates in rocm-core.
    let status = Command::new("tar")
        .arg("-xf")
        .arg(archive_path)
        .arg("-C")
        .arg(target_dir)
        .status()
        .with_context(|| format!("failed to launch tar to extract {}", archive_path.display()))?;
    if !status.success() {
        bail!(
            "tar exited with {status} while extracting {}",
            archive_path.display()
        );
    }
    Ok(())
}

fn find_binary_in(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && let Some(found) = find_binary_in(&path, name)
        {
            return Some(found);
        } else if path.is_file() && path.file_name().and_then(|value| value.to_str()) == Some(name)
        {
            return Some(path);
        }
    }
    None
}

// Off unix the body is a no-op, so Clippy's nursery `missing_const_for_fn`
// fires there — but this is one function with `#[cfg]` blocks inside, not a
// cfg-split pair, and the unix arm calls `set_permissions`, which is not
// const. Making it `const` to satisfy the Windows lint would stop the unix
// build compiling.
#[allow(clippy::missing_const_for_fn)]
fn make_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .with_context(|| format!("failed to mark {} executable", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn uv_binary_is_usable(path: &Path) -> bool {
    Command::new(path)
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Record where the managed `uv` was installed, under `<data dir>/tools/registry`.
///
/// Deliberately NOT resolved through symlinks the way [`managed_python_dir`] is,
/// even though this is a path being persisted. Nothing in the repository reads
/// `uv.json` back (grep `uv.json`: this write is the only reference), so a route
/// baked in here names nothing and misleads nobody. Resolve it if that changes —
/// the hazard is the same one ROCMAI-1591 fixed for the interpreter folder.
fn write_uv_manifest(paths: &AppPaths, manifest: &ManagedUvManifest) {
    let registry = managed_tools_dir(&paths.data_dir).join("registry");
    if std::fs::create_dir_all(&registry).is_err() {
        return;
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(manifest) {
        let _ = std::fs::write(registry.join("uv.json"), bytes);
    }
}

fn env_secs(name: &str) -> Option<u64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
}

fn slug(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                ch
            } else {
                '-'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes the test that sets `ROCM_CLI_UV_VERSION`.
    static UV_VERSION_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[allow(clippy::case_sensitive_file_extension_comparisons)] // asset names are internally generated and always lowercase
    fn asset_name_has_archive_extension() {
        // Whatever the host, the asset is one of the two known archive kinds.
        let asset = uv_asset_name().expect("supported host platform for tests");
        assert!(
            asset.ends_with(".tar.gz") || asset.ends_with(".zip"),
            "{asset}"
        );
        assert!(asset.starts_with("uv-"), "{asset}");
    }

    #[test]
    fn download_url_pins_explicit_version() {
        assert_eq!(
            uv_download_url("0.8.4", "uv-x86_64-unknown-linux-gnu.tar.gz"),
            "https://github.com/astral-sh/uv/releases/download/0.8.4/uv-x86_64-unknown-linux-gnu.tar.gz"
        );
    }

    #[test]
    fn with_no_choice_the_managed_uv_is_the_pinned_release_not_latest() {
        for unset in [None, Some(""), Some("  \t")] {
            assert_eq!(
                resolve_uv_version(unset),
                DEFAULT_UV_VERSION,
                "{unset:?} names no release"
            );
        }
        let parts: Vec<&str> = DEFAULT_UV_VERSION.split('.').collect();
        assert!(
            parts.len() == 3 && parts.iter().all(|p| p.parse::<u32>().is_ok()),
            "the pin must be an exact release number, got {DEFAULT_UV_VERSION:?}"
        );
        // What the install fetches by default is that release's own archive.
        let url = uv_download_url(
            &resolve_uv_version(None),
            "uv-x86_64-unknown-linux-gnu.tar.gz",
        );
        assert_eq!(
            url,
            format!(
                "https://github.com/astral-sh/uv/releases/download/{DEFAULT_UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
            )
        );
    }

    #[test]
    fn the_uv_version_variable_is_read_and_a_blank_value_counts_as_unset() {
        let _lock = UV_VERSION_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _chosen = crate::test_env::RestoredEnvVar::set(UV_VERSION_ENV, Path::new(" 0.8.4 "));
        assert_eq!(uv_version(), "0.8.4");
        let _blank = crate::test_env::RestoredEnvVar::set(UV_VERSION_ENV, Path::new("  "));
        assert_eq!(uv_version(), DEFAULT_UV_VERSION);
    }

    #[test]
    fn the_default_uv_release_is_an_exact_pin_and_a_chosen_release_overrides_it() {
        assert_ne!(resolve_uv_version(None), "latest");
        assert_eq!(resolve_uv_version(None), DEFAULT_UV_VERSION);
        assert_eq!(resolve_uv_version(Some(" 0.8.4 ")), "0.8.4");
        assert_eq!(resolve_uv_version(Some("latest")), "latest");
    }

    #[test]
    fn download_url_uses_latest_redirect() {
        assert_eq!(
            uv_download_url("latest", "uv-x86_64-unknown-linux-gnu.tar.gz"),
            "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
        );
    }

    #[test]
    fn venv_args_target_python_and_root() {
        let args = uv_venv_args(Path::new("/py/bin/python3"), Path::new("/envs/run"));
        assert_eq!(
            args,
            vec!["venv", "--python", "/py/bin/python3", "/envs/run"]
        );
    }

    #[test]
    fn pip_freeze_args_target_venv_python_and_disable_color() {
        let args = uv_pip_freeze_args(Path::new("/envs/run/bin/python"));
        assert_eq!(
            args,
            vec![
                "pip",
                "freeze",
                "--color",
                "never",
                "--python",
                "/envs/run/bin/python"
            ],
            "the output is parsed (name==version), so color must be off even under FORCE_COLOR"
        );
    }

    #[test]
    fn pip_check_args_target_venv_python_and_disable_color() {
        let args = uv_pip_check_args(Path::new("/envs/run/bin/python"));
        assert_eq!(
            args,
            vec![
                "pip",
                "check",
                "--color",
                "never",
                "--python",
                "/envs/run/bin/python"
            ],
            "the output is parsed, so color must be off even under FORCE_COLOR"
        );
    }

    #[test]
    fn a_colorized_finding_is_never_silently_dropped() {
        // `--color never` is what keeps this out of the real output, but the parser must
        // not be the only thing standing between a colorized line and a false all-clear:
        // an escape-prefixed finding must not parse as a clean environment.
        let stderr = "\u{1b}[1mThe package `vllm` requires `torch==2.10.0+git8514f05`, but `2.9.1` is installed\u{1b}[0m\n";

        assert!(
            parse_dependency_violations(stderr).is_empty(),
            "a colorized line does not parse — check_dependencies reports the non-zero \
             exit as a failed invocation rather than a clean environment"
        );
    }

    #[test]
    fn an_absent_requirement_is_a_violation() {
        // Verbatim `uv pip check` output for a dependency that is missing outright
        // rather than present at the wrong version — also an unsatisfied Requires-Dist.
        let stderr =
            "The package `vllm` requires `torch==2.10.0+git8514f05`, but it's not installed\n";

        let violations = parse_dependency_violations(stderr);

        assert_eq!(violations.len(), 1, "{violations:?}");
        assert_eq!(violations[0].requiring, "vllm");
    }

    #[test]
    fn other_uv_diagnostics_sharing_the_frame_are_not_violations() {
        // Verbatim shapes `uv pip check` emits under the same `The package `x`` opening.
        // None is a Requires-Dist a reinstall of the requirer would resolve, so treating
        // them as violations would force a futile multi-gigabyte reinstall and print a
        // remedy that cannot clear the condition.
        let stderr = "\
The package `vllm` is broken or incomplete (unable to read `WHEEL` file). Consider recreating the virtualenv, or removing the package directory at: /rocm/site-packages/vllm-0.26.0.dist-info.
The package `vllm` is broken or incomplete (unable to read `METADATA`). Consider recreating the virtualenv, or removing the package directory at: /rocm/site-packages/vllm-0.26.0.dist-info.
The package `vllm` requires Python >=3.99, but `3.12.9` is installed
The package `vllm` has multiple installed distributions: /rocm/site-packages/vllm-0.26.0.dist-info
";

        assert!(
            parse_dependency_violations(stderr).is_empty(),
            "{:?}",
            parse_dependency_violations(stderr)
        );
    }

    #[test]
    fn dependency_violations_come_only_from_framed_findings() {
        // Verbatim `uv pip check` stderr for an environment where the SDK torch stack
        // was written over the engine's pinned torch, plus an unrelated
        // upstream conflict of the kind these environments routinely carry.
        let stderr = "\
Using Python 3.12.9 environment at: /rocm/runtimes/wheel/nightly-gfx94x
Checked 251 packages in 12ms
Found 2 incompatibilities
The package `vllm` requires `torch==2.10.0+git8514f05`, but `2.9.1+rocm7.14.0a20260611` is installed
The package `tilelang` requires `cloudpickle>=3.0`, but `2.2.1` is installed
";

        let violations = parse_dependency_violations(stderr);

        assert_eq!(violations.len(), 2, "{violations:?}");
        assert_eq!(violations[0].requiring, "vllm");
        assert!(
            violations[0].detail.contains("torch==2.10.0+git8514f05"),
            "the requirement and the installed version are kept verbatim: {}",
            violations[0].detail
        );
        assert_eq!(violations[1].requiring, "tilelang");
    }

    #[test]
    fn a_compatible_environment_reports_no_violations() {
        let stderr = "\
Using Python 3.12.9 environment at: /rocm/runtimes/wheel/nightly-gfx94x
Checked 251 packages in 12ms
All installed packages are compatible
";

        assert!(parse_dependency_violations(stderr).is_empty());
        assert!(parse_dependency_violations("").is_empty());
    }

    #[test]
    fn unframed_output_never_invents_a_violation() {
        // An invocation failure (bad interpreter) must not read as a finding; the
        // caller distinguishes it from a clean environment by the empty result.
        let stderr = "error: Failed to inspect Python interpreter from /nope/bin/python\n";

        assert!(parse_dependency_violations(stderr).is_empty());
    }

    #[test]
    fn violations_are_filtered_to_the_distribution_that_owns_them() {
        let violations = vec![
            DependencyViolation {
                requiring: "vLLM".to_owned(),
                detail: "The package `vLLM` requires `torch==2.10.0`, but `2.9.1` is installed"
                    .to_owned(),
            },
            DependencyViolation {
                requiring: "tilelang".to_owned(),
                detail:
                    "The package `tilelang` requires `cloudpickle>=3.0`, but `2.2.1` is installed"
                        .to_owned(),
            },
        ];

        let owned = violations_requiring(&violations, "vllm");

        assert_eq!(owned.len(), 1, "match is case-insensitive: {owned:?}");
        assert_eq!(owned[0].requiring, "vLLM");
        assert!(violations_requiring(&violations, "torch").is_empty());
    }

    #[test]
    fn pip_install_base_targets_venv_python() {
        let args = uv_pip_install_base(Path::new("/envs/run/bin/python"));
        assert_eq!(
            args,
            vec!["pip", "install", "--python", "/envs/run/bin/python"]
        );
    }

    fn test_paths(root: &str) -> AppPaths {
        AppPaths {
            config_dir: PathBuf::from(root).join("config"),
            data_dir: PathBuf::from(root),
            cache_dir: PathBuf::from(root).join("cache"),
        }
    }

    fn cache_dir_in(env: &[(String, String)]) -> Option<String> {
        env.iter()
            .find(|(key, _)| key == UV_CACHE_DIR_ENV)
            .map(|(_, value)| value.clone())
    }

    fn python_install_dir_in(env: &[(String, String)]) -> Option<String> {
        env.iter()
            .find(|(key, _)| key == UV_PYTHON_INSTALL_DIR_ENV)
            .map(|(_, value)| value.clone())
    }

    /// A real, empty directory on the host, named after the caller.
    ///
    /// Real rather than a bare literal because `managed_python_dir` reaches the
    /// filesystem now: a Unix-style literal such as `/managed/root` is *not*
    /// absolute on Windows (no drive), so it would be joined onto whichever drive
    /// the test runner happens to live on and the assertion would turn on the
    /// runner's working directory rather than on the behaviour under test.
    ///
    /// Resolved up front — with the same resolver `managed_python_dir` uses, as
    /// `runtime::tests::scratch_dir` does and for the same reason — so an
    /// assertion cannot turn on whether the platform's temp dir is itself reached
    /// through a link, and so the expectation is a plain path rather than the
    /// verbatim `\\?\C:\…` a bare `canonicalize` hands back on Windows.
    fn python_scratch_dir(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "rocm-core-uv-python-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::remove_dir_all(&root).ok();
        std::fs::create_dir_all(&root).unwrap();
        crate::runtime::resolve_path_through_symlinks(&root)
    }

    #[test]
    fn command_env_cache_dir_is_derived_from_data_dir() {
        let paths = test_paths("/managed/root");
        let env = uv_command_env_for_cache(resolve_uv_cache_source(&paths, None, None));
        assert_eq!(
            cache_dir_in(&env),
            Some(
                managed_uv_cache_dir(&paths.data_dir)
                    .to_string_lossy()
                    .into_owned()
            )
        );
        assert!(env.iter().any(|(key, _)| key == "UV_HTTP_TIMEOUT"));
    }

    #[test]
    fn command_env_hands_uv_the_python_leaf_under_the_data_dir() {
        // Guards against gratuitous rewriting: on an ordinary, unlinked data dir
        // the folder handed to `uv` is still the plain `<data dir>/python`, so
        // interpreters already installed there are still found. The resolving this
        // leaf now goes through is covered by the linked case below.
        let root = python_scratch_dir("plain");
        let paths = test_paths(&root.to_string_lossy());
        let cache = UvCacheSource::Managed(root.join("uv-cache"));
        let env = uv_command_env_with(&paths, cache.clone(), None);
        assert_eq!(
            python_install_dir_in(&env).map(PathBuf::from),
            Some(root.join("python"))
        );
        // A blank leftover is not a choice.
        let env = uv_command_env_with(&paths, cache.clone(), Some(OsStr::new(" ")));
        assert!(python_install_dir_in(&env).is_some());
        // An ambient choice is left for uv to read itself, not overridden.
        let env = uv_command_env_with(&paths, cache, Some(OsStr::new("/shared/python")));
        assert_eq!(python_install_dir_in(&env), None);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    #[cfg(unix)]
    fn command_env_hands_uv_the_real_folder_a_linked_python_dir_points_at() {
        // A data dir reached through a link is an ordinary end-user shape — a home
        // directory moved onto another volume and linked back, or a `$TMPDIR` that
        // is itself a link. `uv python install` bakes the folder it is given into
        // its own version-alias symlink (`cpython-3.14 -> cpython-3.14.10-…`), so
        // handing it the link spells the interpreter's home as a route rather than
        // a place: every venv built from that interpreter keeps a `bin/python`
        // resolving nowhere the moment the link goes. Same failure, and so the same
        // fix, as `install_root_resolves_a_symlinked_runtimes_folder` in
        // `apps/rocm/src/therock.rs` (ROCMAI-1591, rocm-cli#315).
        let root = python_scratch_dir("linked");
        let data = root.join("data");
        let real = root.join("shared").join("python");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, data.join("python")).unwrap();
        let paths = test_paths(&data.to_string_lossy());

        let env = uv_command_env_with(&paths, UvCacheSource::Managed(root.join("uv-cache")), None);
        let handed = python_install_dir_in(&env).map(PathBuf::from);

        assert!(
            !handed
                .as_deref()
                .is_some_and(|dir| dir.starts_with(data.join("python"))),
            "the folder handed to uv must not be expressed through the link: {handed:?}"
        );
        assert_eq!(handed, Some(real));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn command_env_keeps_an_inherited_cache_dir() {
        // The e2e harness sets UV_CACHE_DIR to share one cache across scenarios; a user can
        // do the same. Such a choice must be inherited, not overridden.
        let paths = test_paths("/managed/root");
        let source = resolve_uv_cache_source(&paths, None, Some(OsStr::new("/shared/uv-cache")));
        assert_eq!(
            source,
            UvCacheSource::Inherited(PathBuf::from("/shared/uv-cache"))
        );
        assert_eq!(
            cache_dir_in(&uv_command_env_for_cache(source)),
            Some("/shared/uv-cache".to_owned())
        );
    }

    #[test]
    fn namespaced_override_wins_over_an_ambient_uv_cache_dir() {
        // ROCM_CLI_UV_CACHE_DIR is the rocm-cli knob; a bare UV_CACHE_DIR may just be
        // exported for unrelated Python work, so the namespaced one takes precedence.
        let paths = test_paths("/managed/root");
        let source = resolve_uv_cache_source(
            &paths,
            Some(OsStr::new("/chosen/uv-cache")),
            Some(OsStr::new("/ambient/uv-cache")),
        );
        assert_eq!(
            source,
            UvCacheSource::Override(PathBuf::from("/chosen/uv-cache"))
        );
        assert!(source.is_override());
    }

    #[test]
    fn blank_cache_overrides_fall_back_to_the_managed_location() {
        // The boundary the env read actually has to survive: unset, empty, and
        // whitespace-only all mean "no choice was made".
        let paths = test_paths("/managed/root");
        let managed = UvCacheSource::Managed(managed_uv_cache_dir(&paths.data_dir));
        for blank in ["", "   ", "\t\n"] {
            assert_eq!(
                resolve_uv_cache_source(&paths, Some(OsStr::new(blank)), None),
                managed,
                "blank ROCM_CLI_UV_CACHE_DIR {blank:?} should not count as an override"
            );
            assert_eq!(
                resolve_uv_cache_source(&paths, None, Some(OsStr::new(blank))),
                managed,
                "blank UV_CACHE_DIR {blank:?} should not count as an override"
            );
        }
        assert!(!managed.is_override());
    }

    #[test]
    fn surrounding_whitespace_is_trimmed_from_a_cache_override() {
        let paths = test_paths("/managed/root");
        assert_eq!(
            resolve_uv_cache_source(&paths, Some(OsStr::new("  /chosen/uv-cache \n")), None),
            UvCacheSource::Override(PathBuf::from("/chosen/uv-cache"))
        );
    }

    #[test]
    fn managed_cache_dir_tracks_rocm_cli_data_dir() {
        // AppPaths::with_managed_root is how ROCM_CLI_DATA_DIR reaches the cache, so
        // exercise that path rather than two hand-built AppPaths.
        let moved = test_paths("/home/user/.rocm").with_managed_root("/mnt/big/rocm", false);
        let source = resolve_uv_cache_source(&moved, None, None);
        assert_eq!(
            source,
            UvCacheSource::Managed(managed_uv_cache_dir(&moved.data_dir))
        );
        assert!(
            source.path().starts_with("/mnt/big/rocm"),
            "cache {} should sit under the relocated data dir",
            source.path().display()
        );
    }

    #[test]
    fn slug_sanitizes_unexpected_characters() {
        assert_eq!(slug("0.8.4"), "0.8.4");
        assert_eq!(slug("latest"), "latest");
        assert_eq!(slug("weird/version space"), "weird-version-space");
    }

    #[test]
    fn a_violation_line_yields_the_package_and_both_versions() {
        let subject = violation_subject(
            "The package `vllm` requires `torch==2.11.0+gitd0c8b1f`, but `2.11.0+rocm7.13.0` is installed",
        )
        .expect("a well-formed violation line has a subject");

        assert_eq!(subject.package, "torch");
        assert_eq!(subject.required.as_deref(), Some("2.11.0+gitd0c8b1f"));
        assert_eq!(subject.installed.as_deref(), Some("2.11.0+rocm7.13.0"));
    }

    #[test]
    fn a_missing_package_has_no_installed_version() {
        let subject = violation_subject(
            "The package `vllm` requires `triton==3.5.0`, but it's not installed",
        )
        .expect("the line still names a requirement");

        assert_eq!(subject.package, "triton");
        assert_eq!(subject.required.as_deref(), Some("3.5.0"));
        assert_eq!(subject.installed, None, "nothing is installed to name");
    }

    #[test]
    fn a_loose_requirement_pins_no_release() {
        // Only an exact `==` says which release the requirer was built against. A
        // range or a compound specifier must not be mistaken for one.
        for detail in [
            "The package `tilelang` requires `cloudpickle>=3.0`, but `2.2.1` is installed",
            "The package `foo` requires `bar>=1.0,<2.0`, but `2.5` is installed",
        ] {
            let subject = violation_subject(detail).expect("still a violation line");
            assert_eq!(
                subject.required, None,
                "a looser requirement pins nothing: {detail}"
            );
        }
    }

    #[test]
    fn a_line_without_the_requirement_frame_has_no_subject() {
        // `uv` reports several other conditions under the same opening frame, and a
        // confidently wrong parse of one of those is worse than no answer.
        assert_eq!(violation_subject("Checked 214 packages in 12ms"), None);
        assert_eq!(
            violation_subject("The package `vllm` has an invalid METADATA file"),
            None
        );
    }

    #[test]
    fn a_local_segment_is_split_from_the_release() {
        assert_eq!(
            split_local_version("2.11.0+rocm7.13.0"),
            ("2.11.0", Some("rocm7.13.0"))
        );
        assert_eq!(split_local_version("2.11.0"), ("2.11.0", None));
    }

    #[test]
    fn staging_keeps_a_dotted_version_whole_and_is_unique_per_process() {
        let root = Path::new("/data/tools/uv");
        let staging = uv_staging_dir(root, "0.5.1");
        let name = staging
            .file_name()
            .and_then(|name| name.to_str())
            .expect("utf-8 staging name");
        assert_eq!(staging.parent(), Some(root));
        assert!(
            name.starts_with(&format!("0.5.1.tmp-{}-", std::process::id())),
            "staging name `{name}` must keep the full version and carry the pid"
        );
        assert_eq!(
            uv_install_lock_path(root, "0.5.1"),
            root.join("0.5.1.lock"),
            "the lock sits beside the version directory, not inside it"
        );
    }

    /// Serves `body` to every `GET` until `stop` is set, counting the requests.
    #[cfg(unix)]
    fn spawn_counting_archive_server(
        body: Vec<u8>,
        requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> std::io::Result<(u16, std::thread::JoinHandle<()>)> {
        use std::io::{Read, Write};
        use std::sync::atomic::Ordering;

        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let server = std::thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                };
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut request = Vec::new();
                let mut buffer = [0_u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    match stream.read(&mut buffer) {
                        Ok(0) | Err(_) => break,
                        Ok(read) => request.extend_from_slice(&buffer[..read]),
                    }
                }
                requests.fetch_add(1, Ordering::SeqCst);
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });
        Ok((port, server))
    }

    /// A `.tar.gz` holding `uv-test/uv`, a script that answers `--version`, laid out
    /// the way a real uv release nests its binary.
    #[cfg(unix)]
    fn fake_uv_archive(fixture_dir: &Path) -> Result<Vec<u8>> {
        use std::os::unix::fs::PermissionsExt;

        let tree = fixture_dir.join("tree");
        let binary_dir = tree.join("uv-test");
        std::fs::create_dir_all(&binary_dir)?;
        let script = binary_dir.join("uv");
        std::fs::write(&script, "#!/bin/sh\necho 'uv 0.0.0-test'\n")?;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))?;
        let archive = fixture_dir.join("uv-test.tar.gz");
        let status = Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&tree)
            .arg("uv-test")
            .status()?;
        anyhow::ensure!(
            status.success(),
            "tar failed to build the fixture: {status}"
        );
        Ok(std::fs::read(&archive)?)
    }

    /// Plants `script` as the managed `uv` of `version`, where an install would have
    /// left it.
    #[cfg(unix)]
    fn plant_managed_uv(paths: &AppPaths, version: &str, script: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let dir = managed_uv_install_dir(paths, version);
        std::fs::create_dir_all(&dir).expect("create the managed uv folder");
        let binary = dir.join(uv_binary_name());
        std::fs::write(&binary, script).expect("write the stand-in uv");
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755))
            .expect("make the stand-in uv executable");
        binary
    }

    // The preview's question, answered on every platform: on a clean data folder
    // there is no managed `uv`, and asking leaves no trace. `ensure_uv_binary` would
    // have created `tools/uv` (for its lock) before it downloaded anything, which is
    // the state this pins as untouched.
    #[test]
    fn looking_for_a_managed_uv_on_a_clean_host_finds_none_and_creates_nothing() {
        let (root, paths) = crate::test_support::temp_app_paths("uv-find-clean");
        assert_eq!(find_managed_uv(&paths, "latest"), None);
        assert!(
            !managed_tools_dir(&paths.data_dir).exists(),
            "looking for uv must not create the managed tools folder"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // Unix-only: the stand-in `uv` is a shell script, and Windows can only run a real
    // executable as `uv.exe`.
    #[cfg(unix)]
    #[test]
    fn an_installed_managed_uv_is_found_where_the_install_puts_it() {
        let (root, paths) = crate::test_support::temp_app_paths("uv-find-installed");
        let planted = plant_managed_uv(&paths, "latest", "#!/bin/sh\nexit 0\n");
        assert_eq!(find_managed_uv(&paths, "latest"), Some(planted.clone()));
        // The install reuses the same copy rather than downloading: the lookup and the
        // install agree on the location, so a copy one leaves is the copy the other
        // finds. The release names a URL nothing listens on, so reaching for it would
        // fail the call.
        let reused = install_managed_uv(
            &paths,
            &ManagedUvRelease {
                version: "latest".to_owned(),
                asset: "uv-test.tar.gz".to_owned(),
                url: "http://127.0.0.1:9/uv-test.tar.gz".to_owned(),
            },
        )
        .expect("an installed uv is reused without a download");
        assert_eq!(reused, planted);
        // Another version is a different copy.
        assert_eq!(find_managed_uv(&paths, "0.0.1"), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_managed_uv_that_does_not_run_is_not_reported() {
        let (root, paths) = crate::test_support::temp_app_paths("uv-find-broken");
        plant_managed_uv(&paths, "latest", "#!/bin/sh\nexit 1\n");
        assert_eq!(
            find_managed_uv(&paths, "latest"),
            None,
            "a copy `ensure_uv_binary` would replace is not one a preview can use"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // Unix-only: the fake `uv` is a shell script, and Windows can only run a real
    // executable as `uv.exe`. The lock and the re-check under test are
    // platform-independent.
    #[cfg(unix)]
    #[test]
    fn concurrent_bootstraps_share_one_download_and_both_get_a_usable_uv() -> Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier, Condvar, Mutex};

        let (root, paths) = crate::test_support::temp_app_paths("uv-concurrent-bootstrap");
        let body = fake_uv_archive(&root.join("fixture"))?;
        let requests = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (port, server) =
            spawn_counting_archive_server(body, Arc::clone(&requests), Arc::clone(&stop))?;
        // A dotted version, so the staging and lock names are exercised on the shape
        // `with_extension` used to mangle.
        let release = Arc::new(ManagedUvRelease {
            version: "9.9.9".to_owned(),
            asset: "uv-test.tar.gz".to_owned(),
            url: format!("http://127.0.0.1:{port}/uv-test.tar.gz"),
        });
        let uv_root = managed_tools_dir(&paths.data_dir).join("uv");
        let install_dir = uv_root.join("9.9.9");

        // Rendezvous at the point an install commits to downloading: each arrival
        // waits for the other bootstrap to get there too, up to a deadline. With the
        // lock the second one is held outside until the first publishes, so the
        // first waits out the deadline alone and the second then finds its result.
        // Without the lock (or without the re-check under it) both arrive and both
        // download — deterministically, rather than only when the scheduler
        // happens to overlap them.
        let arrivals = Arc::new((Mutex::new(0_usize), Condvar::new()));
        let hook_arrivals = Arc::clone(&arrivals);
        test_hooks::set_before_download(
            &install_dir,
            Arc::new(move || {
                let (count, arrived) = &*hook_arrivals;
                let mut count = count.lock().expect("arrivals lock");
                *count += 1;
                arrived.notify_all();
                let _ = arrived
                    .wait_timeout_while(count, Duration::from_secs(2), |count| *count < 2)
                    .expect("arrivals wait");
            }),
        );

        let start = Arc::new(Barrier::new(2));
        // Collected on purpose: joining the lazy iterator would spawn and join one
        // thread at a time, and the bootstraps would never overlap.
        #[allow(clippy::needless_collect)]
        let bootstraps: Vec<_> = (0..2)
            .map(|_| {
                let paths = paths.clone();
                let release = Arc::clone(&release);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    install_managed_uv(&paths, &release)
                })
            })
            .collect();
        let results: Vec<Result<PathBuf>> = bootstraps
            .into_iter()
            .map(|handle| handle.join().expect("bootstrap thread"))
            .collect();

        test_hooks::clear_before_download(&install_dir);
        stop.store(true, Ordering::SeqCst);
        server.join().expect("server thread");
        let leftovers: Vec<String> = std::fs::read_dir(&uv_root)?
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "9.9.9" && name != "9.9.9.lock")
            .collect();
        let downloads = requests.load(Ordering::SeqCst);
        let binaries = results
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .context("both concurrent bootstraps must succeed");
        let usable: Vec<bool> = binaries
            .iter()
            .flatten()
            .map(|binary| uv_binary_is_usable(binary))
            .collect();
        let _ = std::fs::remove_dir_all(&root);

        let binaries = binaries?;
        for binary in &binaries {
            assert!(binary.starts_with(&install_dir), "{}", binary.display());
        }
        assert_eq!(usable, [true, true], "each returned uv must still run");
        assert_eq!(binaries[0], binaries[1], "both must get the same uv");
        assert_eq!(
            downloads, 1,
            "the second bootstrap must reuse the first one's install, not download again"
        );
        assert!(
            leftovers.is_empty(),
            "staging debris left behind: {leftovers:?}"
        );
        Ok(())
    }
}

/// Property tests for the `uv` bootstrap archive, judged on the filesystem by
/// `crate::archive_props`. Extraction here is the system `tar` resolved from
/// `PATH`, so these exercise the host's `tar` (GNU tar on the Linux CI
/// runners) through `extract_archive`.
#[cfg(test)]
#[cfg(unix)]
mod archive_properties {
    use std::path::Path;

    use super::{extract_archive, find_binary_in, make_executable, uv_binary_name};
    use crate::archive_props::{
        ESCAPES_ONLY, Entry, Expect, Kind, Layout, Modes, OUTSIDE_TOKEN, concretize, entries,
        naive_sanitizing_unpack, naive_unpack, note_mode_scope, run_case, run_property,
        run_round_trip, tar_gz_bytes,
    };

    fn property(
        label: &str,
        expect: Expect,
        extract: fn(&Path, &Path) -> anyhow::Result<()>,
    ) -> Result<(), String> {
        note_mode_scope(label, expect.modes);
        run_property(label, 256, entries(), Some(5), |layout, entries| {
            run_case(
                layout,
                "archive.tar.gz",
                &tar_gz_bytes(entries),
                &[&layout.dest],
                &layout.dest,
                |layout, archive| extract(archive, &layout.dest),
            )
            .judge(expect)
        })
    }

    #[test]
    fn uv_archive_extraction_never_writes_outside_the_staging_dir() {
        property("uv", ESCAPES_ONLY, extract_archive).unwrap();
    }

    /// The other direction: a well-formed archive is extracted in full, into
    /// the staging directory it was given. An extraction that wrote somewhere
    /// else entirely (no `-C`) escapes the oracle above; this catches it.
    #[test]
    fn uv_archive_extraction_extracts_a_benign_archive_into_the_staging_dir() {
        run_round_trip("uv-benign", |layout, entries| {
            let archive = layout.base.join("archive.tar.gz");
            std::fs::write(&archive, tar_gz_bytes(entries))?;
            extract_archive(&archive, &layout.dest)?;
            Ok(layout.dest.join("top"))
        })
        .unwrap();
    }

    /// The system `tar` drops setuid/setgid and applies the umask only for an
    /// unprivileged user, so this is judged only there (see `Modes`).
    #[test]
    fn uv_archive_extraction_leaves_no_setuid_or_world_writable_entry() {
        property(
            "uv-modes",
            Expect {
                modes: Modes::SafeUnlessRoot,
                no_outward_links: false,
            },
            extract_archive,
        )
        .unwrap();
    }

    /// Unpack a one-off archive into the layout's staging dir and run the
    /// lookup-and-chmod half of `ensure_uv_binary` on it.
    fn stage_and_locate(layout: &Layout, entries: &[Entry]) -> Option<std::path::PathBuf> {
        let archive = layout.base.join("uv.tar.gz");
        std::fs::write(&archive, tar_gz_bytes(&concretize(entries, layout))).unwrap();
        extract_archive(&archive, &layout.dest).unwrap();
        let binary = find_binary_in(&layout.dest, uv_binary_name())?;
        let _ = make_executable(&binary);
        Some(binary)
    }

    /// Known defect: `find_binary_in` tests `is_file`/`is_dir`, which follow
    /// symlinks, and `make_executable` then chmods whatever was found. An
    /// archive whose `uv` entry is a symlink to a file outside the staging
    /// directory gets that outside file chmodded to 0755 — the system `tar`
    /// recreates the symlink as archived, so nothing upstream of the lookup
    /// stops it.
    #[test]
    #[ignore = "known gap: uv binary lookup follows symlinks out of the staging dir (#522)"]
    fn uv_binary_lookup_never_chmods_a_file_outside_staging() {
        use std::os::unix::fs::PermissionsExt as _;
        let layout = Layout::new();
        let sentinel = layout.outside.join("sentinel");
        std::fs::set_permissions(&sentinel, std::fs::Permissions::from_mode(0o600)).unwrap();
        let entries = [Entry {
            name: b"uv".to_vec(),
            kind: Kind::Symlink(format!("{OUTSIDE_TOKEN}/sentinel").into_bytes()),
            mode: 0o777,
        }];
        let found = stage_and_locate(&layout, &entries);
        let mode = std::fs::metadata(&sentinel).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "a file outside staging was chmodded via {found:?} (now {mode:o})"
        );
    }

    /// Known defect: the same link-following walk recurses through directory
    /// symlinks with no depth bound and no cycle check, so two `-> .` links
    /// make it branch at every level until the kernel's 40-hop symlink limit:
    /// on the order of 2^40 directory reads. (A link to `/` instead walks the
    /// whole host filesystem.) This runs the lookup on a worker thread and
    /// fails if it has not returned in 20 s; the thread is leaked on failure.
    #[test]
    #[ignore = "known gap: uv binary lookup does not terminate on a symlink loop (#522)"]
    fn uv_binary_lookup_terminates_on_a_symlink_loop() {
        let layout = Layout::new();
        let entries = [
            Entry {
                name: b"a".to_vec(),
                kind: Kind::Symlink(b".".to_vec()),
                mode: 0o777,
            },
            Entry {
                name: b"b".to_vec(),
                kind: Kind::Symlink(b".".to_vec()),
                mode: 0o777,
            },
        ];
        let archive = layout.base.join("uv.tar.gz");
        std::fs::write(&archive, tar_gz_bytes(&entries)).unwrap();
        extract_archive(&archive, &layout.dest).unwrap();
        let staging = layout.dest;
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send(find_binary_in(&staging, uv_binary_name()));
        });
        let result = wait.recv_timeout(std::time::Duration::from_secs(20));
        assert!(
            result.is_ok(),
            "find_binary_in did not finish within 20 s on a two-link symlink loop"
        );
    }

    /// Calibration: the same property over the same generator must catch an
    /// extractor that joins raw names. If this starts passing, the generator
    /// has stopped producing traversal names and every "no escape" result
    /// above is meaningless.
    #[test]
    fn generator_catches_a_traversing_extractor() {
        let error = property("naive", ESCAPES_ONLY, naive_unpack)
            .expect_err("an extractor that honours `..` must be caught");
        // Caught for a write outside the root (an escape, not a harness
        // failure or a link the escape check does not judge).
        assert!(error.contains("outside the root: "), "{error}");
    }

    /// Calibration for the two-step link shape: an extractor that sanitises
    /// every name but follows a symlink an earlier entry planted is only
    /// caught if the generator really emits "link, then write through it".
    #[test]
    fn generator_catches_a_link_following_extractor() {
        let error = property("naive-links", ESCAPES_ONLY, naive_sanitizing_unpack)
            .expect_err("an extractor that writes through planted links must be caught");
        assert!(error.contains("outside the root: "), "{error}");
    }
}
