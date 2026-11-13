// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use crate::discover_builds::vllm_rocm_discover_build;
use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, split_local_version};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub(crate) struct VllmRuntime {
    pub(crate) runtime_id: String,
    pub(crate) env_id: String,
    pub(crate) command: PathBuf,
    pub(crate) python_executable: Option<PathBuf>,
    pub(crate) version: Option<String>,
    pub(crate) source: String,
    pub(crate) sdk_root: Option<PathBuf>,
    pub(crate) sdk_bin: Option<PathBuf>,
    pub(crate) sdk_bin_paths: Vec<PathBuf>,
    pub(crate) sdk_library_paths: Vec<PathBuf>,
    /// ROCm SDK version recorded in the runtime manifest, if known. Drives
    /// [`crate::wheel_builds::vllm_install_route`] and
    /// [`crate::process::apply_therock_env`]'s ROCm 10.x discovery dispatch.
    pub(crate) rocm_sdk_version: Option<String>,
}

#[cfg(test)]
impl VllmRuntime {
    /// The one place tests outside this struct's own definition get a runtime
    /// from: a managed TheRock runtime with every optional part empty. A test
    /// overrides only the fields it is about, with struct-update syntax
    /// (`VllmRuntime { sdk_root: Some(root), ..VllmRuntime::for_test() }`), so a
    /// field added to the struct is defaulted here once instead of breaking
    /// every test module that builds one.
    pub(crate) fn for_test() -> Self {
        Self {
            runtime_id: "therock-release:gfx120X-all".to_owned(),
            env_id: "external-vllm-therock".to_owned(),
            command: PathBuf::from("vllm"),
            python_executable: None,
            version: None,
            source: "managed_runtime_manifest:test".to_owned(),
            sdk_root: None,
            sdk_bin: None,
            sdk_bin_paths: Vec::new(),
            sdk_library_paths: Vec::new(),
            rocm_sdk_version: None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct TheRockRuntimeManifest {
    #[serde(default)]
    pub runtime_key: Option<String>,
    #[serde(default)]
    pub runtime_id: Option<String>,
    #[serde(default)]
    pub python_executable: Option<PathBuf>,
    #[serde(default)]
    pub rocm_sdk: Option<RocmSdkRuntimeProbe>,
    /// The SDK's own version, used only to reconstruct a build identifier for
    /// manifests written before `sdk_torch` was recorded.
    #[serde(default)]
    pub version: Option<String>,
    /// The torch the SDK install wrote, e.g. `2.11.0+rocm7.13.0`.
    ///
    /// The CLI records it so a later engine install can be told apart from the SDK's
    /// own work. Read here for the same reason in reverse: it is the only way this
    /// engine can recognise a torch the CLI deliberately put back, as opposed to one
    /// some other installer left behind.
    #[serde(default)]
    pub sdk_torch: Option<String>,
    #[serde(default)]
    pub installed_at_unix_ms: Option<u128>,
    /// The wheel index the SDK install resolved its packages from (nightly or
    /// release); absent in manifests written before it was recorded.
    #[serde(default)]
    pub index_url: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(crate) struct RocmSdkRuntimeProbe {
    #[serde(default)]
    pub import_ok: bool,
    #[serde(default)]
    pub root_path: Option<PathBuf>,
    #[serde(default)]
    pub bin_path: Option<PathBuf>,
    #[serde(default)]
    pub bin_paths: Vec<PathBuf>,
    #[serde(default)]
    pub library_paths: Vec<PathBuf>,
    #[serde(default)]
    pub rocm_sdk_version: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ManagedRuntimePython {
    pub runtime_id: String,
    pub python_executable: PathBuf,
    /// ROCm SDK version recorded for the specific manifest this Python came
    /// from. `runtime_id` is the GPU-family identifier shared by every
    /// installed version, so it cannot be used to look this back up: re-deriving
    /// it from `runtime_id` picks whichever version was installed most recently,
    /// not the one this Python executable actually belongs to.
    pub rocm_sdk_version: Option<String>,
}
/// The environment a repair must target: the one that was assessed, named by its own
/// runtime id rather than by the (possibly prefix-matching) id the caller requested.
pub(crate) fn assessed_python_for_repair(runtime: &VllmRuntime) -> Option<ManagedRuntimePython> {
    Some(ManagedRuntimePython {
        runtime_id: runtime.runtime_id.clone(),
        python_executable: runtime.python_executable.clone()?,
        rocm_sdk_version: runtime.rocm_sdk_version.clone(),
    })
}

pub(crate) fn runtime_is_managed(runtime: &VllmRuntime) -> bool {
    runtime.source.starts_with("managed_runtime_manifest")
}

/// Whether `runtime`'s recorded ROCm SDK version has a live discover-build
/// recipe: the same row lookup install routing uses
/// ([`vllm_rocm_discover_build`], over the one discover-build table in
/// `discover_builds.rs`), so a version is a discover build for launch-time
/// environment setup exactly when it is one for install routing. There is no
/// separate list of versions to keep in step with that table. Exposed as
/// runtime metadata so callers outside `wheel_builds` — the vLLM launch path
/// in `process.rs`, specifically — don't need to reach into its
/// build-selection code for a plain yes/no check.
pub(crate) fn runtime_has_discover_build(runtime: &VllmRuntime) -> bool {
    runtime
        .rocm_sdk_version
        .as_deref()
        .is_some_and(|version| vllm_rocm_discover_build(version).is_some())
}

pub(crate) fn vllm_runtime_warnings(runtime: &VllmRuntime) -> Vec<String> {
    let runtime_scope = if runtime_is_managed(runtime) {
        "rocm-cli records this vLLM command from a managed TheRock runtime; `rocm engines install vllm` can install vLLM into that runtime"
    } else {
        "rocm-cli records this as an external vLLM runtime; install/upgrade vLLM in that environment manually"
    };
    let mut warnings = vec![
        runtime_scope.to_owned(),
        "vLLM serving remains ROCm GPU required; no CPU fallback is used".to_owned(),
    ];
    if !cfg!(windows) && !rocm_core::openmpi::detect_openmpi().present {
        warnings.push(format!(
            "OpenMPI runtime (libmpi.so / libmpi_cxx.so / mpirun) was not found; vLLM requires it. {}.",
            rocm_core::openmpi::install_hint()
                .or("rerun `rocm engines install vllm --yes`")
        ));
    }
    if !cfg!(windows) && !rocm_core::openmpi::libatomic_present() {
        warnings.push(format!(
            "libatomic runtime (libatomic.so.1) was not found; vLLM's torch wheel requires it. {}.",
            rocm_core::openmpi::libatomic_install_hint()
                .or("rerun `rocm engines install vllm --yes`")
        ));
    }
    if !cfg!(windows) && !rocm_core::openmpi::libnuma_present() {
        warnings.push(format!(
            "system numactl runtime (libnuma.so.1 with libnuma_1.2) was not found; vLLM's torch wheel requires it and the ROCm SDK's bundled numa cannot satisfy it. {}.",
            rocm_core::openmpi::libnuma_install_hint()
                .or("rerun `rocm engines install vllm --yes`")
        ));
    }
    warnings
}

pub(crate) fn resolve_vllm_runtime(runtime_id: Option<&str>) -> Result<VllmRuntime> {
    if cfg!(windows) {
        bail!("{}", crate::windows_unsupported_message());
    }

    if let Some(command) = std::env::var_os("ROCM_CLI_VLLM_COMMAND")
        .or_else(|| std::env::var_os("VLLM_COMMAND"))
        .map(PathBuf::from)
    {
        let command = resolve_command_path(&command)?;
        return Ok(VllmRuntime {
            runtime_id: runtime_id.unwrap_or("external-vllm").to_owned(),
            env_id: "external-vllm-command".to_owned(),
            command,
            python_executable: None,
            version: None,
            source: "environment command".to_owned(),
            sdk_root: None,
            sdk_bin: None,
            sdk_bin_paths: Vec::new(),
            sdk_library_paths: Vec::new(),
            rocm_sdk_version: None,
        });
    }

    if let Some(python) = std::env::var_os("ROCM_CLI_VLLM_PYTHON")
        .or_else(|| std::env::var_os("VLLM_PYTHON"))
        .map(PathBuf::from)
        .filter(|path| path.is_file())
    {
        return runtime_from_python(ManagedRuntimeCandidate {
            runtime_id: runtime_id.unwrap_or("external-vllm-python").to_owned(),
            source: "environment python".to_owned(),
            python_executable: python,
            sdk_root: None,
            sdk_bin: None,
            sdk_bin_paths: Vec::new(),
            sdk_library_paths: Vec::new(),
            rocm_sdk_version: None,
        });
    }

    if let Some(runtime) = resolve_managed_runtime(runtime_id)? {
        return Ok(runtime);
    }

    if let Some(command) = find_command_on_path("vllm") {
        return Ok(VllmRuntime {
            runtime_id: runtime_id.unwrap_or("external-vllm-path").to_owned(),
            env_id: "external-vllm-path".to_owned(),
            command,
            python_executable: None,
            version: None,
            source: "PATH".to_owned(),
            sdk_root: None,
            sdk_bin: None,
            sdk_bin_paths: Vec::new(),
            sdk_library_paths: Vec::new(),
            rocm_sdk_version: None,
        });
    }

    let base = "vLLM is not installed in a Linux/WSL ROCm Python environment. Install/build vLLM against a ROCm-capable Python environment, then set ROCM_CLI_VLLM_COMMAND, set ROCM_CLI_VLLM_PYTHON, or install it into the active rocm-cli TheRock runtime. Native Windows is skipped; no CPU fallback is used.";
    match describe_skipped_managed_runtimes(runtime_id) {
        Some(skipped) => bail!("{base}\n\n{skipped}"),
        None => bail!("{base}"),
    }
}

fn runtime_from_python(candidate: ManagedRuntimeCandidate) -> Result<VllmRuntime> {
    let python = candidate.python_executable;
    let command = vllm_command_from_python(&python)
        .with_context(|| format!("vLLM command not found beside {}", python.display()))?;
    let version = probe_vllm_version(&python).ok().flatten();
    Ok(VllmRuntime {
        env_id: format!(
            "external-vllm-{}",
            stable_id_component(&candidate.runtime_id)
        ),
        runtime_id: candidate.runtime_id,
        command,
        python_executable: Some(python),
        version,
        source: candidate.source,
        sdk_root: candidate.sdk_root,
        sdk_bin: candidate.sdk_bin,
        sdk_bin_paths: candidate.sdk_bin_paths,
        sdk_library_paths: candidate.sdk_library_paths,
        rocm_sdk_version: candidate.rocm_sdk_version,
    })
}

fn resolve_managed_runtime(runtime_id: Option<&str>) -> Result<Option<VllmRuntime>> {
    let candidates = collect_managed_runtime_candidates(runtime_id)?;
    for candidate in candidates {
        if let Ok(runtime) = runtime_from_python(candidate) {
            return Ok(Some(runtime));
        }
    }
    Ok(None)
}

pub(crate) fn resolve_managed_runtime_python(
    runtime_id: Option<&str>,
) -> Result<Option<ManagedRuntimePython>> {
    let candidates = collect_managed_runtime_candidates(runtime_id)?;
    let Some(candidate) = candidates.into_iter().next() else {
        return Ok(None);
    };
    Ok(Some(ManagedRuntimePython {
        runtime_id: candidate.runtime_id,
        python_executable: candidate.python_executable,
        rocm_sdk_version: candidate.rocm_sdk_version,
    }))
}

#[derive(Debug, Clone)]
struct ManagedRuntimeCandidate {
    runtime_id: String,
    source: String,
    python_executable: PathBuf,
    sdk_root: Option<PathBuf>,
    sdk_bin: Option<PathBuf>,
    sdk_bin_paths: Vec<PathBuf>,
    sdk_library_paths: Vec<PathBuf>,
    rocm_sdk_version: Option<String>,
}
/// The runtime manifests matching `runtime_id`, most recently installed first.
fn load_runtime_manifests(runtime_id: Option<&str>) -> Result<Vec<TheRockRuntimeManifest>> {
    let paths = AppPaths::discover()?;
    let registry = paths.data_dir.join("runtimes").join("registry");
    load_runtime_manifests_in(&registry, runtime_id)
}

/// The registry manifests in `registry` matching `runtime_id`, in
/// [`sort_manifests_newest_install_first`]'s order.
fn load_runtime_manifests_in(
    registry: &Path,
    runtime_id: Option<&str>,
) -> Result<Vec<TheRockRuntimeManifest>> {
    if !registry.is_dir() {
        return Ok(Vec::new());
    }
    let mut manifests = Vec::new();
    for entry in
        fs::read_dir(registry).with_context(|| format!("failed to read {}", registry.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let bytes =
            fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let Ok(manifest) = serde_json::from_slice::<TheRockRuntimeManifest>(&bytes) else {
            continue;
        };
        if !runtime_matches(&manifest, runtime_id) {
            continue;
        }
        manifests.push((path, manifest));
    }
    sort_manifests_newest_install_first(&mut manifests);
    Ok(manifests
        .into_iter()
        .map(|(_, manifest)| manifest)
        .collect())
}

/// Order newest install first, breaking ties on the runtime key and then on the
/// manifest's own file path, so the result is a function of registry contents
/// only rather than of whatever order `read_dir` happened to return — a
/// `--devel` install and its plain sibling land in the same millisecond. A
/// manifest without `installed_at_unix_ms` (written before the field existed)
/// reads as installed at 0. This matches the tiebreak the CLI's own registry
/// order uses.
fn sort_manifests_newest_install_first(manifests: &mut [(PathBuf, TheRockRuntimeManifest)]) {
    manifests.sort_by(|(left_path, left), (right_path, right)| {
        right
            .installed_at_unix_ms
            .unwrap_or(0)
            .cmp(&left.installed_at_unix_ms.unwrap_or(0))
            .then_with(|| left.runtime_key.cmp(&right.runtime_key))
            .then_with(|| left_path.cmp(right_path))
    });
}
/// The wheel index the SDK in the runtime whose interpreter is `python` was installed
/// from, as its manifest in `paths`' runtime registry records it. `Ok(None)` means no
/// manifest for that interpreter recorded one; `Err` means the registry could not be read.
///
/// A discover row that reuses the SDK's own torch stack has to fetch those exact builds
/// again from the index they came from: a nightly SDK's torch is not on the release
/// index and a release SDK's is not on the nightly one.
pub(crate) fn recorded_sdk_index_url(paths: &AppPaths, python: &Path) -> Result<Option<String>> {
    let registry = paths.data_dir.join("runtimes").join("registry");
    let manifests = load_runtime_manifests_in(&registry, None)?;
    Ok(sdk_index_url_for_python(&manifests, python))
}
/// The `index_url` of the manifest whose interpreter is `python`, if it recorded a
/// non-empty one.
fn sdk_index_url_for_python(manifests: &[TheRockRuntimeManifest], python: &Path) -> Option<String> {
    manifests
        .iter()
        .find(|manifest| manifest.python_executable.as_deref() == Some(python))
        .and_then(|manifest| manifest.index_url.as_deref())
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(str::to_owned)
}
/// The torch build the SDK installed into this runtime, as its manifest records it.
///
/// Read from the manifest, never from the environment. By the time this runs the
/// environment may already hold some other installer's build, and taking that for
/// the SDK's would conclude the runtime is correct and leave it wrong for good.
pub(crate) fn recorded_sdk_torch_build(runtime_id: &str) -> Option<String> {
    let manifest = load_runtime_manifests(Some(runtime_id))
        .ok()?
        .into_iter()
        .next()?;
    sdk_torch_build_from_manifest(&manifest)
}
/// The SDK's torch build identifier, with the fallback for older manifests.
///
/// Manifests written before `sdk_torch` was recorded still name the SDK version, and
/// TheRock builds that into the local segment as `rocm<version>`. Mirrors the CLI's
/// `sdk_torch_build_for_key` so both sides agree on what "the SDK's build" means.
pub(crate) fn sdk_torch_build_from_manifest(manifest: &TheRockRuntimeManifest) -> Option<String> {
    if let Some(recorded) = manifest.sdk_torch.as_deref()
        && let Some(build) = split_local_version(recorded).1
    {
        return Some(build.to_owned());
    }
    let version = manifest
        .rocm_sdk
        .as_ref()
        .and_then(|probe| probe.rocm_sdk_version.clone())
        .or_else(|| manifest.version.clone())?;
    (!version.trim().is_empty()).then(|| format!("rocm{version}"))
}
/// The bare ROCm SDK version a manifest records (e.g. `7.2.3`), unlike
/// [`sdk_torch_build_from_manifest`] which wraps it as a `rocm<version>` build tag.
pub(crate) fn rocm_sdk_version_from_manifest(manifest: &TheRockRuntimeManifest) -> Option<String> {
    let version = manifest
        .rocm_sdk
        .as_ref()
        .and_then(|probe| probe.rocm_sdk_version.clone())
        .or_else(|| manifest.version.clone())?;
    (!version.trim().is_empty()).then_some(version)
}
/// Registered runtimes that matched the request but were passed over because the
/// interpreter they record is not there, phrased for the end of an error message.
///
/// [`collect_managed_runtime_candidates`] drops those silently, which is right for
/// resolution — a runtime that cannot run is not a candidate — but leaves the
/// failure describing a registry that looks empty while `rocm runtimes list`
/// happily prints the entry. Naming the manifest and the interpreter turns
/// "nothing resolved" into something actionable.
///
/// Best-effort: this only ever decorates an error that is already being returned,
/// so any problem reading the registry yields no note rather than replacing the
/// original failure.
pub(crate) fn describe_skipped_managed_runtimes(runtime_id: Option<&str>) -> Option<String> {
    let paths = AppPaths::discover().ok()?;
    let registry = paths.data_dir.join("runtimes").join("registry");
    let mut skipped = Vec::new();
    for entry in fs::read_dir(&registry).ok()? {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if path.extension().and_then(|value| value.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else { continue };
        let Ok(manifest) = serde_json::from_slice::<TheRockRuntimeManifest>(&bytes) else {
            continue;
        };
        if !runtime_matches(&manifest, runtime_id) {
            continue;
        }
        let Some(python) = manifest.python_executable.as_ref() else {
            continue;
        };
        if python.is_file() {
            continue;
        }
        let key = manifest.runtime_key.as_deref().unwrap_or("<unnamed>");
        skipped.push(format!("  {key}: {} is missing", python.display()));
    }
    if skipped.is_empty() {
        return None;
    }
    skipped.sort();
    Some(format!(
        "These registered runtimes were skipped because the Python interpreter they \
         record is not there:\n{}\nReinstall one with `rocm install sdk`, or drop it with \
         `rocm runtimes uninstall <runtime_key>`.",
        skipped.join("\n")
    ))
}

fn collect_managed_runtime_candidates(
    runtime_id: Option<&str>,
) -> Result<Vec<ManagedRuntimeCandidate>> {
    let mut candidates = Vec::new();
    for manifest in load_runtime_manifests(runtime_id)? {
        let Some(python) = manifest
            .python_executable
            .clone()
            .filter(|path| path.is_file())
        else {
            continue;
        };
        let runtime_id = manifest
            .runtime_id
            .as_deref()
            .unwrap_or("therock-vllm-runtime")
            .to_owned();
        let source = manifest.runtime_key.as_deref().map_or_else(
            || "managed_runtime_manifest".to_owned(),
            |key| format!("managed_runtime_manifest:{key}"),
        );
        let rocm_sdk_version = rocm_sdk_version_from_manifest(&manifest);
        let (sdk_root, sdk_bin, sdk_bin_paths, sdk_library_paths) = manifest
            .rocm_sdk
            .as_ref()
            .filter(|probe| probe.import_ok)
            .map_or((None, None, Vec::new(), Vec::new()), |probe| {
                (
                    probe.root_path.clone(),
                    probe.bin_path.clone(),
                    probe.bin_paths.clone(),
                    probe.library_paths.clone(),
                )
            });
        candidates.push(ManagedRuntimeCandidate {
            runtime_id,
            source,
            python_executable: python,
            sdk_root,
            sdk_bin,
            sdk_bin_paths,
            sdk_library_paths,
            rocm_sdk_version,
        });
    }
    Ok(candidates)
}

fn runtime_matches(manifest: &TheRockRuntimeManifest, requested: Option<&str>) -> bool {
    let Some(requested) = requested.map(str::trim).filter(|value| !value.is_empty()) else {
        return true;
    };
    let requested = requested.to_ascii_lowercase();
    if requested == "external" || requested == "external-vllm" {
        return false;
    }
    for candidate in [
        manifest.runtime_id.as_deref(),
        manifest.runtime_key.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        let candidate = candidate.to_ascii_lowercase();
        if candidate == requested || candidate.starts_with(&requested) {
            return true;
        }
    }
    false
}

fn stable_id_component(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect()
}

fn vllm_command_from_python(python: &Path) -> Option<PathBuf> {
    let dir = python.parent()?;
    candidate_command_names("vllm")
        .into_iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
}

fn find_command_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for candidate in candidate_command_names(name) {
            let path = dir.join(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn resolve_command_path(command: &Path) -> Result<PathBuf> {
    if command.components().count() > 1 || command.is_absolute() {
        if command.is_file() {
            return Ok(command.to_path_buf());
        }
        bail!(
            "configured vLLM command is not a file: {}",
            command.display()
        );
    }
    find_command_on_path(&command.display().to_string()).with_context(|| {
        format!(
            "configured vLLM command `{}` was not found on PATH",
            command.display()
        )
    })
}

fn candidate_command_names(name: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![
            format!("{name}.exe"),
            format!("{name}.cmd"),
            name.to_owned(),
        ]
    } else {
        vec![name.to_owned()]
    }
}

fn probe_vllm_version(python: &Path) -> Result<Option<String>> {
    let script = r#"import importlib.metadata, importlib.util, json
spec = importlib.util.find_spec("vllm")
version = None
if spec is not None:
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
print(json.dumps({"present": spec is not None, "version": version}))
"#;
    let output = Command::new(python)
        .arg("-c")
        .arg(script)
        .output()
        .with_context(|| format!("failed to probe vLLM with {}", python.display()))?;
    if !output.status.success() {
        bail!(
            "vLLM probe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let value: Value = serde_json::from_slice(&output.stdout).context("invalid vLLM probe JSON")?;
    if value
        .get("present")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        Ok(value
            .get("version")
            .and_then(Value::as_str)
            .map(str::to_owned))
    } else {
        bail!("Python environment does not contain the vLLM package")
    }
}

/// Describes a resolved runtime's TheRock SDK layout for the running-state
/// payload, or `None` when the runtime is not backed by a TheRock SDK root.
/// Performs no filesystem writes: `therock_library_path_entries` only derives
/// paths here, it never writes the compat shims a launch needs those paths to
/// contain — see [`ensure_therock_compat_shims`].
pub(crate) fn therock_runtime_env_payload(runtime: &VllmRuntime) -> Option<Value> {
    let root = runtime.sdk_root.as_ref()?;
    Some(json!({
        "runtime_id": runtime.runtime_id,
        "env_id": runtime.env_id,
        "root": root.display().to_string(),
        "bin": runtime.sdk_bin.as_ref().map(|path| path.display().to_string()),
        "bin_paths": runtime_bin_paths(runtime)
            .into_iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>(),
        "library_paths": therock_library_path_entries(runtime)
            .into_iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>(),
        "source": runtime.source,
    }))
}

pub(crate) fn runtime_bin_paths(runtime: &VllmRuntime) -> Vec<PathBuf> {
    let mut entries = Vec::new();
    if let Some(bin) = runtime.sdk_bin.as_ref() {
        entries.push(bin.clone());
    }
    entries.extend(runtime.sdk_bin_paths.iter().cloned());
    dedupe_paths(entries)
}

/// How [`therock_library_path_entries_inner`] decides whether the compat dir
/// belongs on the loader path.
enum CompatDirSignal {
    /// `ensure_therock_compat_shims`'s answer is not passed in to this
    /// derivation (the running-state payload path and the read-only extension
    /// probe, which never call it).
    /// Falls back to a read-only directory listing of whatever is already on
    /// disk: not authoritative, but the best available signal without
    /// performing a write.
    Unchecked,
    /// This launch's authoritative answer from `ensure_therock_compat_shims`:
    /// on the launch path, `Some(dir)` when a shim was needed and written,
    /// `None` when it was not needed or could not be written — even if one is
    /// still sitting on disk
    /// from an earlier run.
    Checked(Option<PathBuf>),
}

pub(crate) fn therock_library_path_entries(runtime: &VllmRuntime) -> Vec<PathBuf> {
    therock_library_path_entries_inner(runtime, CompatDirSignal::Unchecked)
}

/// Same path derivation as [`therock_library_path_entries`], for the launch
/// path: `compat_shim` is the `Option<PathBuf>` [`ensure_therock_compat_shims`]
/// returned for *this launch*'s `ensure_mpi_cxx_compat` call, and is used as
/// the authoritative answer for whether the compat dir belongs on the loader
/// path. Unlike a directory listing, it is not fooled by a stub some earlier
/// run left behind after the host later gained a real `libmpi_cxx` — that
/// case resolves to `None` here, exactly as `ensure_mpi_cxx_compat` reports
/// it for this launch.
pub(crate) fn therock_library_path_entries_for_launch(
    runtime: &VllmRuntime,
    compat_shim: Option<PathBuf>,
) -> Vec<PathBuf> {
    therock_library_path_entries_inner(runtime, CompatDirSignal::Checked(compat_shim))
}

fn therock_library_path_entries_inner(
    runtime: &VllmRuntime,
    compat_dir_signal: CompatDirSignal,
) -> Vec<PathBuf> {
    let Some(root) = runtime.sdk_root.as_ref() else {
        return dedupe_paths(runtime.sdk_library_paths.clone());
    };
    let mut entries = runtime.sdk_library_paths.clone();
    entries.extend([
        root.join("lib"),
        root.join("lib64"),
        root.join("lib").join("rocm_sysdeps").join("lib"),
    ]);
    if cfg!(target_os = "linux") {
        let wsl_dxcore_lib = PathBuf::from("/usr/lib/wsl/lib");
        if wsl_dxcore_lib.is_dir() {
            entries.push(wsl_dxcore_lib);
        }
        // OpenMPI is installed outside the default loader path on some distros
        // (notably RHEL-family under /usr/lib64/openmpi/lib); make sure vLLM can
        // load libmpi.so at launch when it lives there.
        entries.extend(rocm_core::openmpi::openmpi_library_dirs());

        // The compat shims this directory may hold (see
        // `ensure_therock_compat_shims`) are not ensured here — this function
        // only derives the path, never writes. On the launch path
        // (`Checked`), include the candidate exactly when
        // `ensure_therock_compat_shims` says a shim is needed this launch —
        // this is what keeps a leftover stub from an earlier run (the host
        // has since gained a real `libmpi_cxx.so.40`) from shadowing the loader
        // path. On the running-state payload path and the read-only extension
        // probe (`Unchecked`), which never call that function, fall back to a
        // read-only directory listing of
        // whatever is already there: not authoritative, but the best
        // available signal without performing a write.
        match compat_dir_signal {
            CompatDirSignal::Checked(shim) => entries.extend(shim),
            CompatDirSignal::Unchecked => {
                if let Some(compat_dir) = runtime_compat_dir(runtime)
                    && compat_dir_has_shims(&compat_dir)
                {
                    entries.push(compat_dir);
                }
            }
        }
    }
    dedupe_paths(entries)
}

/// Whether `compat_dir` currently has any entry at all — a plain directory
/// listing, not a check for a specific shim [`ensure_therock_compat_shims`]
/// would recognize. This is the fallback [`therock_library_path_entries`]
/// uses on the running-state payload path and in the read-only extension probe,
/// which never call that function
/// and so has no authoritative answer to consult; see
/// [`therock_library_path_entries_for_launch`] for the path that does.
fn compat_dir_has_shims(compat_dir: &Path) -> bool {
    compat_dir
        .read_dir()
        .is_ok_and(|mut entries| entries.next().is_some())
}
/// Materializes the runtime-owned OpenMPI compatibility shims that
/// `therock_library_path_entries`' `compat_dir` entry depends on. Call it
/// from the launch path, before building the environment a server is spawned
/// with (the serve gate's probe does too, ahead of it) — never from running-state payload assembly, which only needs the
/// path list `therock_library_path_entries` derives, not the shims
/// themselves. Returns the compat dir when a shim is needed for *this* launch:
/// the `libmpi_cxx` stub `ensure_mpi_cxx_compat` wrote, or the amd-smi link
/// [`rocm_core::ensure_amd_smi_compat`] wrote. Pass this on to
/// [`therock_library_path_entries_for_launch`] rather than having that
/// derivation re-check the directory itself. Returns `None` without touching
/// the filesystem when `runtime.sdk_root` is absent, so this function stays
/// safe to call independent of a caller's own gating.
///
/// `ensure_mpi_cxx_compat` is the real probe in production
/// ([`rocm_core::openmpi::ensure_mpi_cxx_compat`]); tests inject a fixed
/// answer here to exercise the rest of this hand-off without depending on
/// this host's own OpenMPI/compiler state.
pub(crate) fn ensure_therock_compat_shims(
    runtime: &VllmRuntime,
    ensure_mpi_cxx_compat: impl FnOnce(&Path) -> Option<PathBuf>,
) -> Option<PathBuf> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    // No-op without `sdk_root`, matching `therock_library_path_entries_inner`'s
    // own gating.
    runtime.sdk_root.as_ref()?;
    let compat_dir = runtime_compat_dir(runtime)?;
    // PyTorch's `libtorch_global_deps.so` lists `libmpi_cxx.so.40` as a
    // NEEDED dependency, but OpenMPI 5.x removed the legacy C++ bindings, so
    // `import torch` aborts with `libmpi_cxx.so.40: cannot open shared object
    // file`. When no real `libmpi_cxx.so.40` exists, materialize an embedded
    // `libmpi_cxx.so.40` stub (compiled from C++ declarations at build time,
    // see rocm-core's build.rs and mpi_cxx_stub.cpp) into this directory. The
    // stub only *defines* the legacy C++ binding symbols torch needs; they are
    // never called in single-node serving, so this is safe.
    let mpi_cxx_shim = ensure_mpi_cxx_compat(&compat_dir);
    // The SDK's `amdsmi` package opens `libamd_smi.so` by its bare name, which the
    // SDK does not ship, so it loads a second amd-smi library beside torch's own
    // and torch counts no devices (see `rocm_core::ensure_amd_smi_compat`). The
    // link goes in the same directory, and the launch path carries the directory
    // when either shim was written. That function also removes a leftover
    // `libmpi_cxx.so.40` stub where the host has a real `libmpi_cxx`, and a stale
    // `libnuma.so.1` link, since the directory can now reach the loader path for
    // the link alone. When it answers `None` the link is not written, but the
    // directory still reaches this launch's loader path if only the mpi stub was
    // written, which is why the numa link is also cleared directly below.
    let amd_smi_shim = rocm_core::ensure_amd_smi_compat(
        &compat_dir,
        &therock_library_path_entries_inner(runtime, CompatDirSignal::Checked(None)),
    );
    // PyTorch's `libc10.so` NEEDS the standard `libnuma.so.1` soname with the
    // upstream `libnuma_1.2` symbol version. TheRock bundles numa only under
    // the renamed soname `librocm_sysdeps_numa.so.1` whose versions are
    // rewritten to `AMDROCM_SYSDEPS_1.0_libnuma_*`, which cannot satisfy that
    // binding. An older rocm-cli release symlinked `libnuma.so.1` to that
    // bundled library; on the loader path it shadowed any real system libnuma
    // and broke `import torch` with `version 'libnuma_1.2' not found`. Remove
    // that stale shim here so the real numactl runtime (installed via the
    // package manager) wins; `libnuma_present()`/`spawn_vllm_server` handle
    // the install/preflight.
    rocm_core::remove_stale_numa_shim(&compat_dir);
    mpi_cxx_shim.or(amd_smi_shim)
}

/// A writable, runtime-owned directory for managed-runtime library compatibility
/// shims (see [`therock_library_path_entries`]). Prefers the managed Python
/// environment root (`<env>/bin/python` -> `<env>`); falls back to the SDK root
/// when no Python launcher is recorded.
fn runtime_compat_dir(runtime: &VllmRuntime) -> Option<PathBuf> {
    const COMPAT_DIR_NAME: &str = rocm_core::RUNTIME_COMPAT_DIR_NAME;
    if let Some(env_root) = runtime
        .python_executable
        .as_ref()
        .and_then(|python| python.parent())
        .and_then(|bin| bin.parent())
    {
        return Some(env_root.join(COMPAT_DIR_NAME));
    }
    runtime
        .sdk_root
        .as_ref()
        .map(|root| root.join(COMPAT_DIR_NAME))
}

fn dedupe_paths(entries: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut deduped = Vec::new();
    for entry in entries {
        if !entry.as_os_str().is_empty() && !deduped.iter().any(|seen| seen == &entry) {
            deduped.push(entry);
        }
    }
    deduped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sdk_index_comes_from_the_manifest_of_that_interpreter() {
        let manifest = |python: &str, index: Option<&str>| TheRockRuntimeManifest {
            python_executable: Some(PathBuf::from(python)),
            index_url: index.map(str::to_owned),
            ..Default::default()
        };
        let manifests = vec![
            manifest(
                "/rt/nightly/bin/python",
                Some("https://nightly.example/whl"),
            ),
            manifest(
                "/rt/release/bin/python",
                Some(" https://stable.example/whl "),
            ),
            manifest("/rt/old/bin/python", None),
            manifest("/rt/blank/bin/python", Some("  ")),
        ];
        let lookup = |python: &str| sdk_index_url_for_python(&manifests, Path::new(python));
        assert_eq!(
            lookup("/rt/nightly/bin/python").as_deref(),
            Some("https://nightly.example/whl")
        );
        assert_eq!(
            lookup("/rt/release/bin/python").as_deref(),
            Some("https://stable.example/whl")
        );
        assert_eq!(lookup("/rt/old/bin/python"), None);
        assert_eq!(lookup("/rt/blank/bin/python"), None);
        assert_eq!(lookup("/rt/unknown/bin/python"), None);
    }
    #[test]
    fn managed_env_reflects_managed_runtime_manifest_source() {
        let mut runtime = VllmRuntime {
            command: PathBuf::from(if cfg!(windows) {
                r"C:\venv\Scripts\vllm.exe"
            } else {
                "/home/user/.venv/bin/vllm"
            }),
            version: Some("test".to_owned()),
            source: "managed_runtime_manifest:vllm-source-pip-gfx120x-all".to_owned(),
            ..VllmRuntime::for_test()
        };

        assert!(runtime_is_managed(&runtime));
        assert!(
            vllm_runtime_warnings(&runtime)
                .iter()
                .any(|warning| warning.contains("managed TheRock runtime"))
        );

        runtime.source = "environment command".to_owned();
        assert!(!runtime_is_managed(&runtime));
        assert!(
            vllm_runtime_warnings(&runtime)
                .iter()
                .any(|warning| warning.contains("external vLLM runtime"))
        );
    }
    #[test]
    fn a_repair_targets_the_environment_that_was_assessed() {
        // `resolve_managed_runtime_python` returns the first candidate unconditionally,
        // while the assessment walked on to the candidate that actually has vLLM. Both
        // match when `runtime_id` matching is by prefix, so the repair must follow the
        // assessed environment or it fixes an interpreter nobody found broken.
        let assessed = VllmRuntime {
            runtime_id: "nightly-wheel-gfx94x-dcgpu-7-14-0a20260611".to_owned(),
            command: PathBuf::from("/rocm/runtimes/wheel/nightly-gfx94x/bin/vllm"),
            python_executable: Some(PathBuf::from(
                "/rocm/runtimes/wheel/nightly-gfx94x/bin/python",
            )),
            version: Some("0.26.0".to_owned()),
            source: "managed_runtime_manifest:nightly-wheel-gfx94x-dcgpu".to_owned(),
            ..VllmRuntime::for_test()
        };

        let target = assessed_python_for_repair(&assessed).expect("a managed runtime has a python");

        assert_eq!(
            target.python_executable,
            PathBuf::from("/rocm/runtimes/wheel/nightly-gfx94x/bin/python")
        );
        assert_eq!(
            target.runtime_id, "nightly-wheel-gfx94x-dcgpu-7-14-0a20260611",
            "the assessed runtime's own id, not the prefix the caller asked for"
        );
    }
    #[test]
    fn a_recorded_sdk_torch_names_the_build() {
        let manifest = TheRockRuntimeManifest {
            sdk_torch: Some("2.11.0+rocm7.13.0".to_owned()),
            ..TheRockRuntimeManifest::default()
        };

        assert_eq!(
            sdk_torch_build_from_manifest(&manifest).as_deref(),
            Some("rocm7.13.0")
        );
    }
    #[test]
    fn a_manifest_without_sdk_torch_reconstructs_the_build_from_the_sdk_version() {
        // Written before `sdk_torch` was recorded. These are the runtimes already on
        // real machines, so the fallback is what repairs them rather than a nicety.
        let manifest = TheRockRuntimeManifest {
            rocm_sdk: Some(RocmSdkRuntimeProbe {
                rocm_sdk_version: Some("7.13.0".to_owned()),
                ..RocmSdkRuntimeProbe::default()
            }),
            ..TheRockRuntimeManifest::default()
        };

        assert_eq!(
            sdk_torch_build_from_manifest(&manifest).as_deref(),
            Some("rocm7.13.0")
        );
    }
    #[test]
    fn a_manifest_that_identifies_no_sdk_build_says_so() {
        assert_eq!(
            sdk_torch_build_from_manifest(&TheRockRuntimeManifest::default()),
            None
        );
    }
    #[test]
    fn a_recorded_rocm_sdk_probe_names_the_bare_version() {
        let manifest = TheRockRuntimeManifest {
            rocm_sdk: Some(RocmSdkRuntimeProbe {
                rocm_sdk_version: Some("7.2.3".to_owned()),
                ..RocmSdkRuntimeProbe::default()
            }),
            ..TheRockRuntimeManifest::default()
        };

        assert_eq!(
            rocm_sdk_version_from_manifest(&manifest).as_deref(),
            Some("7.2.3")
        );
    }
    #[test]
    fn a_manifest_without_an_sdk_probe_falls_back_to_its_own_version() {
        let manifest = TheRockRuntimeManifest {
            version: Some("7.13.0".to_owned()),
            ..TheRockRuntimeManifest::default()
        };

        assert_eq!(
            rocm_sdk_version_from_manifest(&manifest).as_deref(),
            Some("7.13.0")
        );
    }
    #[test]
    fn a_manifest_that_identifies_no_rocm_sdk_version_says_so() {
        assert_eq!(
            rocm_sdk_version_from_manifest(&TheRockRuntimeManifest::default()),
            None
        );
    }
    fn runtime_with_sdk_version(version: Option<&str>) -> VllmRuntime {
        VllmRuntime {
            runtime_id: "nightly-wheel-gfx94x-dcgpu".to_owned(),
            command: PathBuf::from("/rocm/runtimes/wheel/nightly-gfx94x/bin/vllm"),
            source: "managed_runtime_manifest:nightly-wheel-gfx94x-dcgpu".to_owned(),
            rocm_sdk_version: version.map(ToOwned::to_owned),
            ..VllmRuntime::for_test()
        }
    }
    #[test]
    fn runtime_has_discover_build_matches_both_discover_lines() {
        assert!(runtime_has_discover_build(&runtime_with_sdk_version(Some(
            "10.0.0"
        ))));
        assert!(runtime_has_discover_build(&runtime_with_sdk_version(Some(
            "10.1.0a20260611"
        ))));
        assert!(runtime_has_discover_build(&runtime_with_sdk_version(Some(
            "10.2.0"
        ))));
    }
    #[test]
    fn runtime_has_discover_build_rejects_a_line_with_no_discover_row() {
        assert!(!runtime_has_discover_build(&runtime_with_sdk_version(
            Some("10.3.0")
        )));
        assert!(!runtime_has_discover_build(&runtime_with_sdk_version(
            Some("7.2.3")
        )));
    }
    #[test]
    fn runtime_has_discover_build_rejects_no_recorded_version() {
        assert!(!runtime_has_discover_build(&runtime_with_sdk_version(None)));
    }
    #[test]
    fn therock_library_path_entries_include_sysdeps_for_hip_apps() {
        // A fixed path is safe here: this function only derives candidate
        // paths and never writes to disk (see `ensure_therock_compat_shims`
        // for the step that does).
        let root = PathBuf::from("/tmp/rocm-sdk");
        let runtime = VllmRuntime {
            sdk_root: Some(root.clone()),
            sdk_bin: Some(root.join("bin")),
            sdk_bin_paths: vec![root.join("runtime").join("bin")],
            sdk_library_paths: vec![root.join("runtime").join("lib")],
            ..VllmRuntime::for_test()
        };
        let entries = therock_library_path_entries(&runtime);
        assert!(entries.contains(&root.join("runtime").join("lib")));
        assert!(entries.contains(&root.join("lib")));
        assert!(
            entries
                .iter()
                .any(|entry| entry.ends_with(Path::new("lib").join("rocm_sysdeps").join("lib")))
        );
    }

    #[test]
    fn compat_dir_has_shims_reflects_directory_contents() {
        let empty = tempfile::tempdir().unwrap();
        assert!(!compat_dir_has_shims(empty.path()));

        let populated = tempfile::tempdir().unwrap();
        fs::write(populated.path().join("libmpi_cxx.so.40"), b"stub").unwrap();
        assert!(compat_dir_has_shims(populated.path()));

        let missing = empty.path().join("never-created");
        assert!(!compat_dir_has_shims(&missing));
    }

    #[cfg(target_os = "linux")]
    fn runtime_with_compat_dir(env_root: &Path) -> VllmRuntime {
        VllmRuntime {
            python_executable: Some(env_root.join("bin").join("python")),
            sdk_root: Some(env_root.join("sdk")),
            ..VllmRuntime::for_test()
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn therock_library_path_entries_omits_compat_dir_with_nothing_in_it() {
        let env = tempfile::tempdir().unwrap();
        let runtime = runtime_with_compat_dir(env.path());

        let entries = therock_library_path_entries(&runtime);

        assert!(
            !entries.contains(&env.path().join("rocm-cli-lib-compat")),
            "an absent/empty compat dir must not shadow the loader path: {entries:?}"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn therock_library_path_entries_includes_compat_dir_once_a_shim_exists() {
        let env = tempfile::tempdir().unwrap();
        let runtime = runtime_with_compat_dir(env.path());
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir).unwrap();
        fs::write(compat_dir.join("libmpi_cxx.so.40"), b"stub").unwrap();

        let entries = therock_library_path_entries(&runtime);

        assert!(
            entries.contains(&compat_dir),
            "a populated compat dir must be on the loader path: {entries:?}"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn therock_library_path_entries_for_launch_ignores_a_leftover_stub_this_launch_does_not_need() {
        // A leftover `libmpi_cxx.so.40` from an earlier run, now that the host
        // has gained a real `libmpi_cxx` (`ensure_mpi_cxx_compat` reports
        // `None` for this launch), must not shadow the loader path — unlike
        // `therock_library_path_entries`'s directory-listing fallback, which
        // cannot tell a leftover stub from one still needed.
        let env = tempfile::tempdir().unwrap();
        let runtime = runtime_with_compat_dir(env.path());
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir).unwrap();
        fs::write(compat_dir.join("libmpi_cxx.so.40"), b"stale stub").unwrap();

        let entries = therock_library_path_entries_for_launch(&runtime, None);

        assert!(
            !entries.contains(&compat_dir),
            "a stub this launch's ensure call says is not needed must not be \
             included just because one is still on disk: {entries:?}"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn therock_library_path_entries_for_launch_includes_the_shim_ensure_reported() {
        let env = tempfile::tempdir().unwrap();
        let runtime = runtime_with_compat_dir(env.path());
        let compat_dir = env.path().join("rocm-cli-lib-compat");

        let entries = therock_library_path_entries_for_launch(&runtime, Some(compat_dir.clone()));

        assert!(
            entries.contains(&compat_dir),
            "the dir `ensure_therock_compat_shims` reports needed must be on \
             the loader path, even before anything is listed on disk: {entries:?}"
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn ensure_therock_compat_shims_writes_nothing_without_an_sdk_root() {
        // `python_executable` alone (no `sdk_root`) is the real shape of the
        // `ROCM_CLI_VLLM_PYTHON`/`VLLM_PYTHON` external-python runtime that
        // `resolve_vllm_runtime` builds. Exercises this `pub(crate)`
        // function's own `sdk_root` guard directly, independent of whether
        // any caller reaches it with that runtime shape.
        //
        // Whether a write would otherwise happen on this host (a stub
        // embedded at compile time, and no real `libmpi_cxx.so.40` already
        // present) varies by host, so probe `ensure_mpi_cxx_compat` against a
        // throwaway directory first: when it would do nothing anyway, this
        // test cannot distinguish "guarded correctly" from "nothing to guard
        // against", so skip the directory-emptiness assertion in that case —
        // the `shim.is_none()` assertion below still holds either way.
        let probe = tempfile::tempdir().unwrap();
        let would_write_without_the_guard =
            rocm_core::openmpi::ensure_mpi_cxx_compat(probe.path()).is_some();

        let env = tempfile::tempdir().unwrap();
        let runtime = VllmRuntime {
            runtime_id: "external-vllm-python".to_owned(),
            env_id: "external-vllm-python".to_owned(),
            python_executable: Some(env.path().join("bin").join("python")),
            source: "environment python".to_owned(),
            ..VllmRuntime::for_test()
        };

        let shim = ensure_therock_compat_shims(&runtime, rocm_core::openmpi::ensure_mpi_cxx_compat);

        assert!(
            shim.is_none(),
            "no sdk_root means the compat dir is never on the loader path, \
             so there is nothing to report needing a shim for"
        );
        if would_write_without_the_guard {
            assert!(
                !env.path().join("rocm-cli-lib-compat").exists(),
                "must not write into the venv root's compat dir when sdk_root is absent"
            );
        }
    }

    /// The SDK ships `libamd_smi.so.<n>` only, and the `amdsmi` package opens the
    /// bare name, so a launch needs the link on its loader path or torch counts no
    /// devices beside a host ROCm. The mpi shim answers `None` here, as it does on
    /// a host with a real `libmpi_cxx`: the amd-smi link alone must reach the path.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_launch_carries_the_amd_smi_link_even_when_no_mpi_shim_is_due() {
        let env = tempfile::tempdir().unwrap();
        let sdk_root = env.path().join("sdk");
        let sdk_lib = sdk_root.join("lib");
        fs::create_dir_all(&sdk_lib).unwrap();
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk").unwrap();
        let runtime = VllmRuntime {
            runtime_id: "release-wheel".to_owned(),
            env_id: "release-wheel".to_owned(),
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(sdk_root),
            sdk_library_paths: vec![sdk_lib.clone()],
            ..VllmRuntime::for_test()
        };

        let shim = ensure_therock_compat_shims(&runtime, |_| None);

        let compat_dir = env.path().join("rocm-cli-lib-compat");
        assert_eq!(shim.as_deref(), Some(compat_dir.as_path()));
        assert_eq!(
            fs::read_link(compat_dir.join("libamd_smi.so")).unwrap(),
            sdk_lib.join("libamd_smi.so.26")
        );
        let entries = therock_library_path_entries_for_launch(&runtime, shim);
        assert!(
            entries.contains(&compat_dir),
            "the link only helps when its directory is on LD_LIBRARY_PATH: {entries:?}"
        );
        // After the SDK's own directory, so a real bare name found there wins.
        let position = |dir: &Path| entries.iter().position(|entry| entry == dir);
        assert!(
            position(&sdk_lib).unwrap() < position(&compat_dir).unwrap(),
            "the link directory must come after the SDK's: {entries:?}"
        );
    }

    /// The amd-smi link puts the compat directory on the loader path even when the
    /// host has a real `libmpi_cxx`, so the launch removes a stub an earlier run
    /// left there. With no real `libmpi_cxx` on the host the stub may be the one
    /// torch is loading and stays.
    ///
    /// Which of the two holds depends on the host, so the expectation is derived
    /// from the probe the launch uses, and only the half that matches this host
    /// runs here. Both halves, with the host answer injected, are tested in
    /// rocm-core (`the_shared_helpers_clear_a_leftover_mpi_cxx_stub_only_beside_a_real_library`);
    /// this test pins that the launch goes through that helper.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_launch_clears_a_leftover_mpi_cxx_stub_only_beside_a_real_libmpi_cxx() {
        let env = tempfile::tempdir().unwrap();
        let sdk_root = env.path().join("sdk");
        let sdk_lib = sdk_root.join("lib");
        fs::create_dir_all(&sdk_lib).unwrap();
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk").unwrap();
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir).unwrap();
        let stub = compat_dir.join(rocm_core::openmpi::MPI_CXX_STUB_NAME);
        fs::write(&stub, b"stub").unwrap();
        let runtime = VllmRuntime {
            runtime_id: "release-wheel".to_owned(),
            env_id: "release-wheel".to_owned(),
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(sdk_root),
            sdk_library_paths: vec![sdk_lib],
            ..VllmRuntime::for_test()
        };

        // `ensure_mpi_cxx_compat` answers `None`, whatever the reason.
        let shim = ensure_therock_compat_shims(&runtime, |_| None);

        assert_eq!(shim.as_deref(), Some(compat_dir.as_path()));
        assert!(compat_dir.join("libamd_smi.so").exists());
        assert_eq!(
            stub.exists(),
            !rocm_core::openmpi::real_libmpi_cxx_present()
        );
    }

    /// The "a bare name already exists" rule reads the SDK's directories only, not
    /// the compat directory itself: a link there left dangling or pointing at
    /// another SDK is repaired, not taken for the SDK's own bare name.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_existing_amd_smi_link_in_the_compat_dir_is_repaired_not_trusted() {
        let env = tempfile::tempdir().unwrap();
        let sdk_root = env.path().join("sdk");
        let sdk_lib = sdk_root.join("lib");
        fs::create_dir_all(&sdk_lib).unwrap();
        fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk").unwrap();
        let other = env.path().join("other-sdk");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("libamd_smi.so.25"), b"other").unwrap();
        let compat_dir = env.path().join("rocm-cli-lib-compat");
        fs::create_dir_all(&compat_dir).unwrap();
        let link = compat_dir.join("libamd_smi.so");
        let runtime = VllmRuntime {
            runtime_id: "release-wheel".to_owned(),
            env_id: "release-wheel".to_owned(),
            python_executable: Some(env.path().join("bin").join("python")),
            sdk_root: Some(sdk_root),
            sdk_library_paths: vec![sdk_lib.clone()],
            ..VllmRuntime::for_test()
        };

        for stale_target in [env.path().join("gone"), other.join("libamd_smi.so.25")] {
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(&stale_target, &link).unwrap();

            let shim = ensure_therock_compat_shims(&runtime, |_| None);

            assert_eq!(shim.as_deref(), Some(compat_dir.as_path()));
            assert_eq!(
                fs::read_link(&link).unwrap(),
                sdk_lib.join("libamd_smi.so.26"),
                "a link to {} must be repointed",
                stale_target.display()
            );
        }
    }

    #[test]
    fn load_runtime_manifests_breaks_install_time_ties_on_the_runtime_key() -> Result<()> {
        // Both pairings of file name and runtime key, so a read-order pick is wrong
        // in one of them. A third, older manifest proves the tie only applies to
        // manifests that actually share `installed_at_unix_ms`.
        for (first_file_key, second_file_key) in [("aaa", "bbb"), ("bbb", "aaa")] {
            let registry = std::env::temp_dir().join(format!(
                "rocm-engine-vllm-runtime-tie-{first_file_key}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&registry)?;

            for (file, key) in [("first", first_file_key), ("second", second_file_key)] {
                fs::write(
                    registry.join(format!("{file}.json")),
                    serde_json::to_vec(&serde_json::json!({
                        "runtime_key": key,
                        "runtime_id": "therock-stable:gfx94X-dcgpu",
                        "installed_at_unix_ms": 2_000_u128,
                    }))?,
                )?;
            }
            fs::write(
                registry.join("older.json"),
                serde_json::to_vec(&serde_json::json!({
                    "runtime_key": "older",
                    "runtime_id": "therock-stable:gfx94X-dcgpu",
                    "installed_at_unix_ms": 1_000_u128,
                }))?,
            )?;

            let manifests =
                load_runtime_manifests_in(&registry, Some("therock-stable:gfx94X-dcgpu"));
            let _ = fs::remove_dir_all(&registry);
            let manifests = manifests?;

            let keys: Vec<Option<String>> = manifests
                .into_iter()
                .map(|manifest| manifest.runtime_key)
                .collect();
            assert_eq!(
                keys,
                vec![
                    Some("aaa".to_owned()),
                    Some("bbb".to_owned()),
                    Some("older".to_owned())
                ],
                "files first={first_file_key}, second={second_file_key}"
            );
        }
        Ok(())
    }

    #[test]
    fn manifests_without_a_key_or_a_time_still_sort_deterministically() {
        let manifest = |path: &str, fields: serde_json::Value| {
            (
                PathBuf::from(path),
                serde_json::from_value::<TheRockRuntimeManifest>(fields).expect("manifest"),
            )
        };
        let paths = |manifests: &[(PathBuf, TheRockRuntimeManifest)]| {
            manifests
                .iter()
                .map(|(path, _)| path.display().to_string())
                .collect::<Vec<_>>()
        };

        // Two keyless manifests in the same millisecond differ only in their
        // path, so the path is the last tiebreak and decides in both input
        // orders.
        for mut manifests in [
            vec![
                manifest(
                    "b.json",
                    serde_json::json!({ "installed_at_unix_ms": 2_000 }),
                ),
                manifest(
                    "a.json",
                    serde_json::json!({ "installed_at_unix_ms": 2_000 }),
                ),
            ],
            vec![
                manifest(
                    "a.json",
                    serde_json::json!({ "installed_at_unix_ms": 2_000 }),
                ),
                manifest(
                    "b.json",
                    serde_json::json!({ "installed_at_unix_ms": 2_000 }),
                ),
            ],
        ] {
            sort_manifests_newest_install_first(&mut manifests);
            assert_eq!(paths(&manifests), ["a.json", "b.json"]);
        }

        // A manifest written before `installed_at_unix_ms` existed reads as
        // installed at 0: it ties with an explicit 0 (so the key decides) and
        // sorts below any real install time.
        for mut manifests in [
            vec![
                manifest("untimed.json", serde_json::json!({ "runtime_key": "aaa" })),
                manifest(
                    "zero.json",
                    serde_json::json!({ "runtime_key": "bbb", "installed_at_unix_ms": 0 }),
                ),
                manifest(
                    "timed.json",
                    serde_json::json!({ "runtime_key": "zzz", "installed_at_unix_ms": 1 }),
                ),
            ],
            vec![
                manifest(
                    "timed.json",
                    serde_json::json!({ "runtime_key": "zzz", "installed_at_unix_ms": 1 }),
                ),
                manifest(
                    "zero.json",
                    serde_json::json!({ "runtime_key": "bbb", "installed_at_unix_ms": 0 }),
                ),
                manifest("untimed.json", serde_json::json!({ "runtime_key": "aaa" })),
            ],
        ] {
            sort_manifests_newest_install_first(&mut manifests);
            assert_eq!(
                paths(&manifests),
                ["timed.json", "untimed.json", "zero.json"]
            );
        }
    }
}
