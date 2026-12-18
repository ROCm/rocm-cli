// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Host capability probe for the E2E suite.
//!
//! The suite is black-box (it never imports rocm-cli crates), but its
//! per-scenario expectations must still follow the product's real behaviour —
//! chiefly *which serve engine the CLI would pick on this host*. We learn that
//! by spawning the real binary (`rocm examine --verbose` + `rocm engines list`) once at
//! startup and caching the result.
//!
//! IMPORTANT — the effective serve engine is RE-IMPLEMENTED here (see
//! [`effective_serve_engine`]), duplicating the product's `select_serve_engine` /
//! `preferred_serve_engine_for_therock_family` logic. It will drift if the product
//! changes engine support, so the unit tests below guard it.
//!
//! The AMD GPU *count* is re-implemented for the same reason (see
//! `probe_amd_gpu_count`): no `rocm` command reports the count `--gpu`
//! validation is built on. `rocm examine --json`'s `gpus[]` matches it only
//! while KFD reports a GPU node; otherwise it holds whatever the PCI scan,
//! `rocminfo` or the sysfs fallback found, so a scenario whose premise is a
//! multi-GPU host cannot gate on it.
//!
//! `examine`'s `default_engine` reports the host's real engine, so this could in
//! principle be replaced by reading the product's own answer. Deliberately KEEP the
//! re-implementation: the `examine-reports-host-default-engine` scenario asserts the
//! product's value against this one, and that check is only meaningful while the two
//! are derived independently. Reading the product value here would turn it into a
//! tautology.
//!
//! A probe that cannot be read is a [`ProbeError`] saying why (not started, wait
//! failed, non-zero exit, no output, still running at its deadline, or output left
//! open after exit), with the stderr read so far. [`serve_target`] names the model,
//! engine and ready substring a GPU serve precondition uses, and panics for an engine
//! it has no target for rather than serving another one. [`output_within`], the
//! bounded run behind the probes (kill and reap at a deadline, keep stderr and exit
//! status), is shared with the `serve_log` holder probes and `host_state`'s `ps`.

use std::sync::OnceLock;

/// Name of the `rocm` binary under test: `ROCM_CLI_BINARY` or plain `rocm`,
/// read through `env` so a test can supply it without a process-wide variable.
/// Like the test binary's `rocm_binary()`, except that a value that is not
/// UTF-8 is used as given here rather than replaced by `rocm`.
fn rocm_binary(env: &impl Fn(&str) -> Option<std::ffi::OsString>) -> std::ffi::OsString {
    env("ROCM_CLI_BINARY").unwrap_or_else(|| "rocm".into())
}

/// Whether a container runtime is usable here.
///
/// Probed rather than assumed: a developer machine may have the client without
/// a running daemon.
///
/// Necessary but not sufficient for `@requires-docker` — see the
/// `requires_docker` gate in `expectation.rs`, which also wants an explicit
/// opt-in. A daemon answering does not mean the fixture image can be built: a
/// self-hosted runner behind a restricted network has both a working daemon
/// and no route to the package mirror the image installs from.
///
/// Also used by [`HostCapability::engine_available`] for `"aim"`: unlike
/// lemonade/vllm, the AIM adapter is always present in the binary's inventory
/// (a static description, not a liveness probe — see `rocm engines list`), so
/// "can this engine start" must check for a reachable Docker daemon itself.
pub(crate) fn docker_available() -> bool {
    std::process::Command::new("docker")
        .arg("info")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// What `rocm serve <model>` would pick with no `--engine`, from GPU family + OS.
///
/// Mirrors the product precedence in `preferred_serve_engine_for_host_gpu_summary`
/// (rocm-core): vLLM on data-center families (`*-dcgpu`) and gfx906/908/90a,
/// never on native Windows; otherwise the platform default, lemonade.
///
/// This is the single re-implemented rule (decision #1). When the product grows
/// an `effective_serve_engine` probe field, replace the callers with the parsed
/// field and keep this only as the drift-check reference.
pub fn effective_serve_engine(gfx_target: Option<&str>, os_family: &str) -> String {
    // The vLLM adapter bails on native Windows (WSL builds as Linux, so it
    // reports os_family "linux" and stays eligible).
    if os_family.eq_ignore_ascii_case("windows") {
        return "lemonade".to_owned();
    }
    if family_prefers_vllm(gfx_target) {
        "vllm".to_owned()
    } else {
        "lemonade".to_owned()
    }
}

/// What a "serve a real model" precondition requests.
///
/// The model to serve, the engine to name with `--engine`, and a substring of
/// the id the endpoint reports for that model once it is ready.
#[derive(Debug, PartialEq, Eq)]
pub struct ServeTarget {
    pub model: &'static str,
    pub engine: &'static str,
    pub ready_substr: &'static str,
}

/// The target a precondition serves for `engine`.
///
/// `engine` is the engine the scenario effectively serves with, already
/// resolved: the one it pins with `@requires-engine`, else the host's default
/// ([`crate::expectation::ScenarioDecl::effective_engine`], which owns that
/// precedence so this function does not repeat it). A name-selected run
/// (`xtask e2e -- -n ...`) can reach a scenario the harness would have skipped,
/// where the host default names a different engine than the one the scenario's
/// assertions are about; resolving the pin first is what keeps those aligned.
///
/// Only `lemonade` and `vllm` have a serve target here. Any other engine name
/// (`aim`, whose scenarios serve through their own steps, or a misspelt pin)
/// panics rather than silently serving vLLM, so a scenario that reaches this
/// with an engine it has no target for fails on that.
///
/// MODEL-SIZE POLICY: GPU serve scenarios use small models that still satisfy
/// their assertions, because real GPU serves are the long pole on serial
/// hardware. The paths are vLLM `Qwen3.5-0.8B` and lemonade `Qwen3-0.6B-GGUF`;
/// large-model behaviour is exercised once, in the `@nightly`
/// `serve-large-model-inference` scenario. Do not raise a serve scenario's model
/// unless a smaller one cannot prove its assertion.
pub fn serve_target(engine: &str) -> ServeTarget {
    match engine {
        // GGUF via lemonade's llama.cpp backend; the endpoint reports e.g.
        // Qwen3-0.6B-Q4_0.gguf, so "Qwen3-0.6B" is the distinctive substring.
        "lemonade" => ServeTarget {
            model: "Qwen3-0.6B-GGUF",
            engine: "lemonade",
            ready_substr: "Qwen3-0.6B",
        },
        // Safetensors via vLLM; "Qwen3.5-0.8B" is the distinctive substring.
        "vllm" => ServeTarget {
            model: "Qwen/Qwen3.5-0.8B",
            engine: "vllm",
            ready_substr: "Qwen3.5-0.8B",
        },
        other => panic!(
            "no GPU serve target for engine {other:?}; serve_target covers \"lemonade\" and \"vllm\""
        ),
    }
}

/// True when a gfx target's TheRock family is vLLM-preferred: any `*-dcgpu`
/// data-center family, or the explicit gfx906/908/90a set. Mirrors
/// `preferred_serve_engine_for_therock_family` + `normalize_therock_family`.
fn family_prefers_vllm(gfx_target: Option<&str>) -> bool {
    let Some(raw) = gfx_target else {
        return false;
    };
    let family = normalize_family(raw);
    family.ends_with("-dcgpu") || matches!(family.as_str(), "gfx906" | "gfx908" | "gfx90a")
}

/// Coarse gfx-target → TheRock family normalization, matching the subset of
/// `rocm_core::normalize_therock_family` that affects engine preference. We only
/// need enough fidelity to decide vLLM-preference: the data-center families
/// (gfx94x/gfx950 → `*-dcgpu`) and the gfx906/908/90a set. Everything else
/// (e.g. gfx1151 Strix) falls through as itself → not vLLM-preferred.
fn normalize_family(raw: &str) -> String {
    let v = raw.trim().to_ascii_lowercase();
    if v.ends_with("-dcgpu") {
        return v;
    }
    if v.starts_with("gfx90a") {
        return "gfx90a".to_owned();
    }
    if v.starts_with("gfx906") {
        return "gfx906".to_owned();
    }
    if v.starts_with("gfx908") {
        return "gfx908".to_owned();
    }
    // MI300-class (gfx942/gfx94x) and gfx950 are data-center parts.
    if v.starts_with("gfx94") {
        return "gfx94X-dcgpu".to_owned();
    }
    if v.starts_with("gfx950") {
        return "gfx950-dcgpu".to_owned();
    }
    v
}

/// The probed host capability, learned once from the real `rocm` binary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct HostCapability {
    /// `examine`'s `os:` line, lowercased (e.g. "linux", "windows", "macos").
    pub os_family: String,
    /// `examine`'s `wsl:` line.
    pub is_wsl: bool,
    /// First AMD GPU's gfx target from `examine`'s `detected_gfx_target:` line
    /// (e.g. "gfx942", "gfx1151"), if a real one was reported.
    pub gfx_target: Option<String>,
    /// Whether an AMD GPU is present AND usable here, so `@requires-gpu`
    /// scenarios can run. A real `detected_gfx_target`, plus a ready ROCm
    /// driver path on WSL — see `host_has_usable_gpu`.
    pub has_amd_gpu: bool,
    /// How many AMD GPUs the kernel exposes to this job (its KFD GPU nodes,
    /// else the DRM cards where KFD reports none or cannot be read), before
    /// any visibility-mask environment variable. Not the cards on the PCI
    /// bus: a shared host can list more there than this job may use. `None`
    /// where the count could not be determined (non-Linux, unreadable sysfs).
    /// On WSL it is 0, even with a usable GPU behind the `/dev/dxg`
    /// passthrough: WSL has no KFD topology and no amdgpu DRM card, so the
    /// count says nothing about that host's devices there.
    /// Gates `@requires-multi-gpu`; see `probe_amd_gpu_count`.
    pub amd_gpu_count: Option<usize>,
    /// Engine adapters the binary reports as present. Both builtins are always
    /// "built-in", so this is NOT the same as "can start here" — use
    /// [`HostCapability::engine_available`] for that.
    pub available_engines: Vec<String>,
    /// What `serve` picks with no `--engine` on this host (re-implemented rule).
    pub effective_serve_engine: String,
    /// Stable platform identity derived from hardware, not from an artifact name:
    /// "mock" (no AMD GPU), else the family/target (e.g. "mi300x", "strix-halo").
    pub platform_slug: String,
    /// Whether the `rocm` binary under test carries the test-only
    /// `e2e-oom-fault-injection` hook, so the scenarios tagged
    /// `@requires-oom-fault-injection` can simulate a GPU-less launch. It is
    /// compiled out of the shipping binary, and the harness cannot probe for it (no product command
    /// exposes it), so `xtask e2e` reports it via the [`OOM_FAULT_INJECTION_ENV`]
    /// environment variable — set only when xtask built the binary itself with
    /// the feature, and absent for a prebuilt `ROCM_CLI_BINARY` (the self-hosted
    /// lanes' shipping release build). See `probe_host_capability`.
    pub oom_fault_injection: bool,
    /// Whether two file names differing only in letter case are two files under
    /// the temp root the scenarios' isolated roots are created in. Gates
    /// `@requires-case-sensitive-fs`; see `probe_case_sensitive_fs`.
    pub case_sensitive_fs: bool,
    /// Whether a directory made read-only refuses new files to the user
    /// running the suite. Gates `@requires-dir-permissions`; see
    /// `probe_dir_permissions_bind`.
    pub dir_permissions_bind: bool,
    /// `examine`'s `driver_status:` line, empty when it printed none. Only
    /// decides GPU usability on WSL (see `host_has_usable_gpu`); kept so a
    /// lane whose GPU went missing can say why.
    pub driver_status: String,
    /// Why the probe could not read the binary under test, if it could not:
    /// the first failure of `rocm examine` or `rocm engines list` (see
    /// [`ProbeError`]). When set, the rest of this struct holds the same
    /// no-GPU values an empty `examine` would give, so callers never panic, and
    /// the harness refuses to run (see `lane_verdict::preflight_verdict`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
    /// Why the host's serving engine cannot be installed into the pre-warmed
    /// shared runtime although the engine runs on this hardware, as the
    /// pre-warm recorded it ([`ENGINE_NOT_APPLICABLE_MARKER`]). `None` when it
    /// left no such record. The scenarios that need that engine are skipped
    /// with this reason instead of each failing on the missing engine; see
    /// [`engine_not_applicable_reason`].
    pub engine_not_applicable: Option<String>,
}

use e2e_report::ENGINE_NOT_APPLICABLE_MARKER;
/// Environment variable `xtask e2e` sets to `1` when it compiled the binary
/// under test with the `rocm/e2e-oom-fault-injection` feature.
///
/// Re-exported from `e2e-report` — the single source of truth shared with the
/// producer (`xtask::e2e`) — so the two sides cannot drift out of sync.
pub use e2e_report::OOM_FAULT_INJECTION_ENV;

impl HostCapability {
    /// Whether a scenario that only needs *some* served model answering over
    /// HTTP (`a model is served in the background`) is backed by the in-process
    /// mock instead of a real `rocm serve`: on a host with no usable GPU, and
    /// on a lane whose pre-warm recorded the serving engine as not applicable
    /// ([`Self::engine_not_applicable`]), where a real serve can only fail on
    /// the missing engine. Scenarios that assert on real generation are
    /// `@requires-gpu` and skipped there by `expectation::resolve`.
    ///
    /// Only the `engine_not_applicable` clause is temporary: it goes with the
    /// pre-warm marker (`engine_is_not_applicable` in xtask/src/e2e_prewarm.rs).
    /// The `!has_amd_gpu` clause stays, so do not delete the function with it.
    pub const fn backs_background_model_with_mock(&self) -> bool {
        !self.has_amd_gpu || self.engine_not_applicable.is_some()
    }

    /// Whether a given engine can actually START on this host. Distinct from
    /// "adapter present": vLLM's adapter is built-in everywhere but cannot run on
    /// native Windows or on non-vLLM-preferred families; lemonade runs anywhere.
    pub fn engine_available(&self, engine: &str) -> bool {
        match engine {
            "lemonade" => true,
            "vllm" => {
                !self.os_family.eq_ignore_ascii_case("windows")
                    && family_prefers_vllm(self.gfx_target.as_deref())
            }
            "aim" => {
                self.available_engines.iter().any(|e| e == engine)
                    && docker_available()
                    // aim's verified hardware is Radeon (gfx110X/120X) and
                    // Strix Halo (gfx1151) — exactly the families
                    // `family_prefers_vllm` excludes. Without this, a
                    // Docker-equipped Instinct lane would run the Radeon aim
                    // image with a W7900 profile. Strix Halo is verified for the
                    // raw image reference serve-26 uses; the catalog entry
                    // itself is refused on gfx1151 (no profile for it), so
                    // this is not a statement about the catalog.
                    && !family_prefers_vllm(self.gfx_target.as_deref())
            }
            _ => self.available_engines.iter().any(|e| e == engine),
        }
    }
}

/// Component versions on this platform (for the report heading).
///
/// For the consolidated report's per-column heading. All fields are best-effort:
/// `None` when the source isn't present (e.g. an engine that was never installed
/// on this platform). Collected from the harness only — no product command
/// exposes all of these, so we read the OS from `examine`, ROCm from the active
/// managed runtime, and the engine versions from the installed runtime tree (see
/// [`collect_versions`]).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PlatformVersions {
    /// OS distro string, e.g. "Ubuntu 24.04.3 LTS" (`examine`'s `distro:` line).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
    /// Active managed ROCm/TheRock runtime version, e.g. "7.13.0"
    /// (`runtimes list`'s `version=` on the active runtime).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rocm: Option<String>,
    /// Installed vLLM version, e.g. "0.23.0+rocm723" (parsed from the
    /// `vllm-<ver>.dist-info` dir in the active runtime venv).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vllm: Option<String>,
    /// Installed lemonade server version, e.g. "10.6.0" (`lemond --version`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lemonade: Option<String>,
    /// Release channel ("release" | "nightly") the active runtime was installed
    /// under, read from its registry record — never a workflow-passed label, so
    /// a mislabeled `--channel` flag can't misreport what's actually installed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
    /// Exact GFX target the active runtime was installed for, e.g. "gfx1100",
    /// from its recorded wheel composition. `None` for a runtime that records
    /// none (a tarball or legacy install).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gfx_target: Option<String>,
    /// Where the active runtime's packages came from, as recorded in its
    /// registry record: the index URL and, in parentheses, the source layout
    /// generation, e.g. "https://repo.amd.com/rocm/whl-multi-arch (multi-arch-v2)".
    /// Read from the runtime, never from a workflow-passed label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Collect component versions for the report from the installed managed runtime.
///
/// Reads the runtime whose registry lives at `runtimes_dir` (the shared prewarm
/// tree in CI, or a scenario's `data/runtimes` locally). Best-effort: any source
/// that isn't present yields `None`. `os` re-reads `examine`; `rocm`/`vllm`/
/// `lemonade` come from the active runtime, so they're populated only once the SDK
/// / an engine has been installed on this platform.
#[must_use]
pub fn collect_versions(runtimes_dir: Option<&std::path::Path>) -> PlatformVersions {
    let mut v = PlatformVersions::default();

    // OS distro from `examine` — ALWAYS collected (every platform, incl. mock and
    // hosts without a shared runtime dir). Isolated throwaway root reads the host.
    if let Ok(tmp) = tempfile::TempDir::with_prefix("rocm-e2e-ver-") {
        // Best-effort, unlike the capability probe: a failed `examine` here
        // only leaves the report heading's OS blank. The capability probe ran
        // the same command before any scenario and already refused the run if
        // it failed.
        let examine = run_probe(tmp.path(), &["examine", "--verbose"]).unwrap_or_default();
        v.os = examine
            .lines()
            .find_map(|l| l.trim().strip_prefix("distro:"))
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
    }

    // ROCm/vLLM/lemonade versions come from the installed managed runtime. Only
    // available when CI provides a persistent runtimes dir (E2E_SHARED_RUNTIMES_DIR)
    // — mock has no runtime, and per-scenario isolated installs are gone by now.
    if let Some(runtime) = runtimes_dir.and_then(active_runtime_install_root) {
        v.rocm = Some(runtime.version);
        v.channel = runtime.channel;
        v.gfx_target = runtime.gfx_target;
        v.source = runtime.source;
        // vLLM: parse the version out of `.../site-packages/vllm-<ver>.dist-info`.
        v.vllm = vllm_version_from_venv(&runtime.root);
        // lemonade: `<root>/engines/lemonade/runtime/lemond --version`.
        v.lemonade = lemonade_version(&runtime.root);
    }

    v
}

/// What the report reads from the active managed runtime's registry record.
#[derive(Debug)]
struct ActiveRuntime {
    version: String,
    channel: Option<String>,
    root: std::path::PathBuf,
    gfx_target: Option<String>,
    source: Option<String>,
}

/// Read the active managed runtime's version, channel, install root, exact GFX
/// target and package source from the runtimes registry. Returns `None` when
/// the tree names no single runtime.
/// `channel` is `None` for a registry record predating the field.
///
/// Which runtime that is comes from [`crate::shared_runtime::runtime_key_to_activate`],
/// the same answer the scenarios activate — so the version this report attributes
/// a run to is the version the run actually served on. This used to fall back to
/// the first `read_dir` entry when `active.json` named nothing, which was a
/// coin flip as soon as the pre-warm started keeping a newer runtime alongside
/// the old one: the report could name one ROCm version while the serve used
/// another. Reporting no version is the better failure — an absent field reads
/// as unknown, a wrong one reads as fact.
///
/// The install_root is resolved from `runtimes_dir` (the shared tree we were
/// handed) as `<runtimes_dir>/wheel/<runtime_key>`, NOT from the manifest's own
/// `install_root` field, which records where the runtime was first installed and
/// need not be where it lives now. On MI300X the two coincide (the pre-warm
/// installs in place); on Strix they did not, and trusting the field made
/// `vllm`/`lemonade` probe a dead path and report no versions at all.
///
/// The manifest fallback is load-bearing, not legacy — do not read it as dead
/// code. `MANAGED_RUNTIME_FORMATS` is `["wheel", "tarball"]`, and a tarball
/// runtime lives at `<tree>/tarball/<key>`, which the derived `wheel` path never
/// matches. For those the fallback is the only correct answer. It also still
/// covers a tree predating the `wheel/` layout.
///
/// One shape can no longer reach here: a runtime whose recorded root left the
/// tree entirely. `runtime_key_to_activate` now filters those out, so the
/// fallback yields an in-tree path or nothing. Where every entry is such a
/// corpse this returns `None` and the report simply omits the version — absent
/// reads as unknown, which is the honest outcome; a wrong version reads as fact.
fn active_runtime_install_root(runtimes_dir: &std::path::Path) -> Option<ActiveRuntime> {
    let key = crate::shared_runtime::runtime_key_to_activate(runtimes_dir)?;
    let manifest = runtimes_dir.join("registry").join(format!("{key}.json"));
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(manifest).ok()?).ok()?;
    let version = json.get("version")?.as_str()?.to_owned();
    let channel = json
        .get("channel")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    // Resolve the root inside the shared tree first; fall back to the manifest's
    // recorded install_root only if that derived path doesn't exist.
    let derived = runtimes_dir.join("wheel").join(&key);
    let root = if derived.is_dir() {
        derived
    } else {
        std::path::PathBuf::from(json.get("install_root")?.as_str()?)
    };
    // Mirrors the CLI's `wheel_composition_device_target`
    // (`apps/rocm/src/runtime_registry.rs`): a runtime installed with a family
    // label records no `rocm_sdk_target`, only the `device-<target>` extra in its
    // package specs.
    let gfx_target = json
        .pointer("/wheel_composition/rocm_sdk_target")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            json.pointer("/wheel_composition/package_specs")?
                .as_array()?
                .iter()
                .filter_map(serde_json::Value::as_str)
                .find_map(|spec| {
                    let extras = spec.strip_prefix("rocm[")?.split_once(']')?.0;
                    extras
                        .split(',')
                        .map(str::trim)
                        .find_map(|extra| extra.strip_prefix("device-"))
                })
                .map(str::to_owned)
        });
    let source = json
        .get("index_url")
        .and_then(serde_json::Value::as_str)
        .map(|url| {
            // Same two-level fallback as the CLI's `manifest_source_layout`: a
            // manifest older than the top-level field carries the generation on
            // its wheel composition.
            match json
                .get("source_layout_generation")
                .or_else(|| json.pointer("/wheel_composition/source_layout_generation"))
                .and_then(serde_json::Value::as_str)
            {
                Some(generation) => format!("{url} ({generation})"),
                None => url.to_owned(),
            }
        });
    Some(ActiveRuntime {
        version,
        channel,
        root,
        gfx_target,
        source,
    })
}

/// Select the canonical aggregate wheel runtime from `rocm runtimes list` output.
///
/// The list is newest-first, so the first matching key is the runtime installed
/// by the pre-warm refresh when legacy family-keyed entries coexist with it.
/// Matching on the `-wheel-multi-arch-` infix rather than a whole key is what
/// keeps this working once the key carries a composition fingerprint.
pub fn canonical_wheel_runtime_key(inventory: &str) -> Option<&str> {
    inventory.lines().find_map(|line| {
        line.split_whitespace()
            .find(|field| field.contains("-wheel-multi-arch-"))
    })
}

/// Parse the vLLM version from the `vllm-<ver>.dist-info` directory in the
/// runtime venv's site-packages (works without importing vllm).
///
/// The venv layout differs by OS: Linux/macOS put site-packages under
/// `lib/python3.X/site-packages` (the minor version varies), Windows under
/// `Lib/site-packages`. Locate it by probing both rather than hardcoding one, so
/// vLLM is found on every platform where it's installed.
fn vllm_version_from_venv(install_root: &std::path::Path) -> Option<String> {
    site_packages_dirs(install_root)
        .into_iter()
        .find_map(|site| {
            std::fs::read_dir(site).ok()?.find_map(|e| {
                let name = e.ok()?.file_name().into_string().ok()?;
                // "vllm-0.23.0+rocm723.dist-info" -> "0.23.0+rocm723"
                name.strip_prefix("vllm-")?
                    .strip_suffix(".dist-info")
                    .map(str::to_owned)
            })
        })
}

/// Candidate `site-packages` directories for a runtime venv, across OS layouts.
/// Windows: `Lib/site-packages`. Unix: `lib/python3.X/site-packages` for
/// whatever python minor version the runtime shipped (globbed, not hardcoded).
fn site_packages_dirs(install_root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut dirs = Vec::new();
    // Windows layout.
    dirs.push(install_root.join("Lib").join("site-packages"));
    // Unix layout: enumerate lib/python3.* so the minor version isn't pinned.
    if let Ok(entries) = std::fs::read_dir(install_root.join("lib")) {
        for e in entries.flatten() {
            let p = e.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("python3"))
            {
                dirs.push(p.join("site-packages"));
            }
        }
    }
    dirs
}

/// Ask the embedded lemonade server for its version (`lemond --version` →
/// "lemond version 10.6.0"). `None` if lemonade isn't installed in this runtime.
///
/// The binary is `lemond` on Unix and `lemond.exe` on Windows — try both.
fn lemonade_version(install_root: &std::path::Path) -> Option<String> {
    let runtime = install_root.join("engines/lemonade/runtime");
    let lemond = [runtime.join("lemond"), runtime.join("lemond.exe")]
        .into_iter()
        .find(|p| p.is_file())?;
    let out = std::process::Command::new(&lemond)
        .arg("--version")
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    // "lemond version 10.6.0" -> "10.6.0"; fall back to the last whitespace token.
    text.split_whitespace().last().map(str::to_owned)
}

/// Cached, probed once per process.
pub fn host_capability() -> &'static HostCapability {
    static CAP: OnceLock<HostCapability> = OnceLock::new();
    CAP.get_or_init(probe_host_capability)
}

/// Spawn the real binary in an isolated env and build a [`HostCapability`].
/// Deliberately does NOT reuse a scenario's isolated root — the probe runs
/// before any scenario, in its own throwaway temp dir.
fn probe_host_capability() -> HostCapability {
    let tmp =
        tempfile::TempDir::with_prefix("rocm-e2e-probe-").expect("failed to create probe temp dir");
    let root = tmp.path();

    // Parse the full HUMAN `examine` text (`--verbose`: the keys below are not in
    // the short report), not `--json`: the two disagree on GPU
    // detection on the self-hosted runners (the JSON `Examination` reported
    // has_amd_gpu:false / no gfx on a real MI300X, while the human text — the
    // signal the scenarios themselves trust via `detected_gfx_target:` — reports
    // it correctly). Keying on the human text keeps the probe consistent with
    // what the scenarios see.
    let examine = run_probe(root, &["examine", "--verbose"]);
    let engines = run_probe(root, &["engines", "list"]);
    capability_from_probes(examine, engines, root)
}

/// Build a [`HostCapability`] from the two probes' results; `root` is the
/// throwaway directory the filesystem probes write under.
///
/// Split from [`probe_host_capability`] so a test can hand it a failed probe
/// without a binary to run.
fn capability_from_probes(
    examine: Result<String, ProbeError>,
    engines: Result<String, ProbeError>,
    root: &std::path::Path,
) -> HostCapability {
    // The first failure is the one reported; either one means the facts below
    // were not read from the binary, so they fall back to the no-GPU values an
    // empty dump parses to.
    let probe_error = examine
        .as_ref()
        .err()
        .or_else(|| engines.as_ref().err())
        .map(ToString::to_string);
    let examine = examine.unwrap_or_default();
    let engines = engines.unwrap_or_default();

    let ExamineFacts {
        os_family,
        is_wsl,
        gfx_target,
        driver_status,
    } = parse_examine_text(&examine);
    let has_amd_gpu = host_has_usable_gpu(gfx_target.as_deref(), is_wsl, &driver_status);
    let amd_gpu_count = probe_amd_gpu_count();
    let available_engines = parse_engines_list(&engines);
    let effective_serve_engine = effective_serve_engine(gfx_target.as_deref(), &os_family);
    let platform_slug =
        derive_platform_slug(has_amd_gpu, gfx_target.as_deref(), &os_family, is_wsl);
    let oom_fault_injection =
        oom_fault_injection_from_env(std::env::var_os(OOM_FAULT_INJECTION_ENV).as_deref());
    let case_sensitive_fs = probe_case_sensitive_fs(root);
    let dir_permissions_bind = probe_dir_permissions_bind(root);
    let engine_not_applicable = engine_not_applicable_reason(
        std::env::var_os("E2E_SHARED_RUNTIMES_DIR")
            .map(std::path::PathBuf::from)
            .as_deref(),
    );

    HostCapability {
        os_family,
        is_wsl,
        gfx_target,
        has_amd_gpu,
        amd_gpu_count,
        available_engines,
        effective_serve_engine,
        platform_slug,
        oom_fault_injection,
        case_sensitive_fs,
        dir_permissions_bind,
        driver_status,
        probe_error,
        engine_not_applicable,
    }
}

/// The reason `xtask e2e-prewarm` left in the shared runtimes directory for not
/// installing the serving engine, if it left one.
///
/// An absent or empty file is no record: the engine is then expected to be
/// there, and a scenario that cannot find it fails as it always did.
pub fn engine_not_applicable_reason(runtimes_dir: Option<&std::path::Path>) -> Option<String> {
    let text = std::fs::read_to_string(runtimes_dir?.join(ENGINE_NOT_APPLICABLE_MARKER)).ok()?;
    let reason = text.trim();
    (!reason.is_empty()).then(|| reason.to_owned())
}

/// Whether a directory with its write bits cleared refuses to create a file for
/// the user running the suite.
///
/// Probed rather than inferred from the OS: root is not bound by directory
/// permissions, and the self-hosted WSL2 guest runs the suite as root even
/// though it is `os_family` `linux`. A scenario whose fault is "this directory
/// takes no new files" would then pass without exercising anything, so it is
/// skipped where this answers `false`.
///
/// The probe's directory is created under `dir`, the temp root the scenarios'
/// isolated roots follow, so it answers for the filesystem they write to, and
/// its permissions are restored before it returns so the temp root can be
/// removed. Any I/O error answers `false`: the premise has not been shown to
/// hold. Always `false` where there are no Unix permission bits to clear.
#[cfg(unix)]
fn probe_dir_permissions_bind(dir: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    let probe = || -> std::io::Result<bool> {
        let probe_dir = dir.join("permission-probe");
        std::fs::create_dir_all(&probe_dir)?;
        std::fs::set_permissions(&probe_dir, std::fs::Permissions::from_mode(0o555))?;
        let created = std::fs::File::create(probe_dir.join("probe-file"));
        std::fs::set_permissions(&probe_dir, std::fs::Permissions::from_mode(0o755))?;
        Ok(created.is_err())
    };
    probe().unwrap_or(false)
}

#[cfg(not(unix))]
// Platform stub. The Unix arm does I/O and cannot be `const`, so making only
// this arm `const` would give the two platforms different signatures.
#[allow(clippy::missing_const_for_fn)]
fn probe_dir_permissions_bind(_dir: &std::path::Path) -> bool {
    false
}

/// Whether `dir`'s filesystem keeps two names that differ only in letter case
/// apart.
///
/// Probed rather than inferred from the OS: the scenarios' isolated roots are
/// `TempDir`s, which follow `$TMPDIR`, and on Linux that can be a casefolded
/// directory or a mounted Windows/exFAT path — still `os_family` `linux`. The
/// probe's own temp dir is created the same way, so it answers for the same
/// filesystem the scenarios write to.
///
/// Writes a lower-case and an upper-case name, then re-reads the lower-case
/// one: on a case-insensitive filesystem the second write landed on the first
/// file. Checking only that the upper-case path exists would not do, because
/// there it resolves to the lower-case file. Any I/O error answers `false`: the
/// premise has not been shown to hold.
fn probe_case_sensitive_fs(dir: &std::path::Path) -> bool {
    let probe = || -> std::io::Result<bool> {
        let dir = dir.join("case-probe");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("case-twin"), "lower")?;
        std::fs::write(dir.join("CASE-TWIN"), "upper")?;
        Ok(std::fs::read_to_string(dir.join("case-twin"))? == "lower")
    };
    probe().unwrap_or(false)
}

/// Why a probe of the binary under test produced nothing the harness can read.
///
/// Every variant is fatal to the run unless the caller ignores it, as
/// `collect_versions` does: an unreadable probe parses as a host with no GPU,
/// so every capability-gated scenario would resolve to skip and the run would
/// pass without testing them. `command` is the binary and arguments as
/// run, so the message names exactly what failed.
#[derive(Debug)]
pub enum ProbeError {
    /// The binary could not be started at all (wrong path, not executable).
    Spawn {
        command: String,
        source: std::io::Error,
    },
    /// It ran and exited non-zero: the CLI exits 0 for every finding, so this
    /// means it could not examine the host at all.
    Exit {
        command: String,
        status: std::process::ExitStatus,
        stderr_tail: String,
    },
    /// It exited 0 but printed nothing on stdout.
    EmptyOutput { command: String },
    /// It was still running when the deadline ([`PROBE_TIMEOUT_ENV`]) passed,
    /// so it was killed and reaped. `stderr_tail` is what it had written to
    /// stderr by then.
    Timeout {
        command: String,
        after: std::time::Duration,
        stderr_tail: String,
    },
    /// It started, but waiting for it to exit failed.
    Wait {
        command: String,
        source: std::io::Error,
    },
    /// It exited 0, but its stdout was still open `grace` later: a process it
    /// started is holding the pipe, so what it printed cannot be read in full.
    OutputNotClosed {
        command: String,
        grace: std::time::Duration,
        stderr_tail: String,
    },
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn { command, source } => write!(
                f,
                "could not start `{command}`: {source}. Set ROCM_CLI_BINARY to the rocm binary \
                 under test, or run the suite through `cargo xtask e2e`, which builds it and \
                 sets ROCM_CLI_BINARY"
            ),
            Self::Exit {
                command,
                status,
                stderr_tail,
            } => write!(
                f,
                "`{command}` exited with {status}\n{}",
                crate::section("stderr (last lines)", stderr_tail)
            ),
            Self::Timeout {
                command,
                after,
                stderr_tail,
            } => write!(
                f,
                "`{command}` was still running after {after:?}, so it was killed; set \
                 {PROBE_TIMEOUT_ENV} to allow it longer\n{}",
                crate::section("stderr (last lines)", stderr_tail)
            ),
            Self::Wait { command, source } => write!(
                f,
                "`{command}` was started, but waiting for it to exit failed: {source}"
            ),
            Self::OutputNotClosed {
                command,
                grace,
                stderr_tail,
            } => write!(
                f,
                "`{command}` exited 0, but its stdout was still open {grace:?} later (a \
                 process it started may be holding it), so what it printed cannot be read \
                 in full\n{}",
                crate::section("stderr (last lines)", stderr_tail)
            ),
            Self::EmptyOutput { command } => {
                write!(f, "`{command}` exited 0 but produced no output on stdout")
            }
        }
    }
}

impl std::error::Error for ProbeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } | Self::Wait { source, .. } => Some(source),
            Self::Exit { .. }
            | Self::EmptyOutput { .. }
            | Self::Timeout { .. }
            | Self::OutputNotClosed { .. } => None,
        }
    }
}

/// How many trailing stderr lines a [`ProbeError`] keeps.
const PROBE_STDERR_TAIL_LINES: usize = 20;

/// The last [`PROBE_STDERR_TAIL_LINES`] lines of a probe's stderr.
fn stderr_tail(stderr: &[u8]) -> String {
    let stderr = String::from_utf8_lossy(stderr);
    let lines: Vec<&str> = stderr.lines().collect();
    lines[lines.len().saturating_sub(PROBE_STDERR_TAIL_LINES)..].join("\n")
}

/// Turn one probe's spawn result into its stdout, or the reason it has none.
///
/// Pure, so each outcome is unit-tested without a binary to run. Stdout that is
/// only whitespace counts as empty: no `examine` field can be parsed from it.
pub fn classify_probe_output(
    command: &str,
    result: std::io::Result<std::process::Output>,
) -> Result<String, ProbeError> {
    let out = result.map_err(|source| ProbeError::Spawn {
        command: command.to_owned(),
        source,
    })?;
    if !out.status.success() {
        return Err(ProbeError::Exit {
            command: command.to_owned(),
            status: out.status,
            stderr_tail: stderr_tail(&out.stderr),
        });
    }
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if stdout.trim().is_empty() {
        return Err(ProbeError::EmptyOutput {
            command: command.to_owned(),
        });
    }
    Ok(stdout)
}

/// How a bounded probe run ended (see `output_within`).
#[derive(Debug)]
pub enum Finished {
    /// The child exited. `stdout_drained` is false when its stdout was still
    /// open after the drain grace; `output` then holds what had been read by
    /// then. Stderr is read the same way, but one left open does not fail the
    /// probe: it carries only diagnostics.
    Exited {
        output: std::process::Output,
        stdout_drained: bool,
    },
    /// The child was still running at the deadline and has been killed and
    /// reaped; `stderr` is what it had written by then.
    TimedOut { stderr: Vec<u8> },
    /// Waiting for the child failed; it has been killed.
    WaitFailed(std::io::Error),
}

/// [`classify_probe_output`] for a bounded run: a timeout and an output pipe
/// left open are errors of their own, never read as "no output".
pub fn classify_finished(
    command: &str,
    result: std::io::Result<Finished>,
    timeout: std::time::Duration,
    grace: std::time::Duration,
) -> Result<String, ProbeError> {
    match result {
        Err(source) => classify_probe_output(command, Err(source)),
        Ok(Finished::TimedOut { stderr }) => Err(ProbeError::Timeout {
            command: command.to_owned(),
            after: timeout,
            stderr_tail: stderr_tail(&stderr),
        }),
        Ok(Finished::WaitFailed(source)) => Err(ProbeError::Wait {
            command: command.to_owned(),
            source,
        }),
        Ok(Finished::Exited {
            output,
            stdout_drained: false,
        }) if output.status.success() => Err(ProbeError::OutputNotClosed {
            command: command.to_owned(),
            grace,
            stderr_tail: stderr_tail(&output.stderr),
        }),
        Ok(Finished::Exited { output, .. }) => classify_probe_output(command, Ok(output)),
    }
}

/// Run `rocm <args>` with an isolated config/data/cache root and return its
/// stdout, or why there is none. Never panics: the caller decides whether a
/// failure is fatal.
fn run_probe(root: &std::path::Path, args: &[&str]) -> Result<String, ProbeError> {
    run_probe_using(root, args, |name| std::env::var_os(name))
}

/// `run_probe` with the environment lookup passed in.
///
/// The binary comes from `ROCM_CLI_BINARY` and the deadline from
/// [`PROBE_TIMEOUT_ENV`], both read through `env`, so a test can drive both
/// without a process-wide variable.
pub fn run_probe_using(
    root: &std::path::Path,
    args: &[&str],
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<String, ProbeError> {
    run_probe_with(
        &rocm_binary(&env),
        root,
        args,
        probe_timeout_from_env(env(PROBE_TIMEOUT_ENV).as_deref()),
    )
}

/// Environment variable that overrides how long one probe command may run,
/// in whole seconds.
pub const PROBE_TIMEOUT_ENV: &str = "E2E_PROBE_TIMEOUT_SECS";

/// How long one probe command may run when [`PROBE_TIMEOUT_ENV`] is unset.
///
/// `rocm examine` normally answers in seconds; this is generous so a loaded
/// runner does not fail a good probe, while a wedged one still fails the lane
/// with a named reason long before the job's own timeout.
pub const DEFAULT_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(2);

/// The probe deadline from [`PROBE_TIMEOUT_ENV`]'s value.
///
/// Accepts any whole number of seconds of at least 1, with surrounding
/// whitespace ignored; a value too large to add to the current time is waited
/// on without a deadline (see `output_within`). Anything else (unset, empty,
/// zero, negative, a fraction, a non-number, a number past `u64`, or a value
/// that is not UTF-8) gives [`DEFAULT_PROBE_TIMEOUT`] rather than an error.
#[must_use]
pub fn probe_timeout_from_env(value: Option<&std::ffi::OsStr>) -> std::time::Duration {
    value
        .and_then(std::ffi::OsStr::to_str)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|secs| *secs >= 1)
        .map_or(DEFAULT_PROBE_TIMEOUT, std::time::Duration::from_secs)
}

/// `run_probe` with the binary and deadline passed in, so a test can name
/// them without setting process-wide environment variables.
pub fn run_probe_with(
    binary: &std::ffi::OsStr,
    root: &std::path::Path,
    args: &[&str],
    timeout: std::time::Duration,
) -> Result<String, ProbeError> {
    run_probe_bounded(binary, root, args, timeout, PROBE_DRAIN_GRACE)
}

/// [`run_probe_with`] with the drain grace passed in too, for tests.
fn run_probe_bounded(
    binary: &std::ffi::OsStr,
    root: &std::path::Path,
    args: &[&str],
    timeout: std::time::Duration,
    grace: std::time::Duration,
) -> Result<String, ProbeError> {
    let mut cmd = std::process::Command::new(binary);
    cmd.args(args);
    cmd.env("ROCM_CLI_CONFIG_DIR", root.join("config"));
    cmd.env("ROCM_CLI_DATA_DIR", root.join("data"));
    cmd.env("ROCM_CLI_CACHE_DIR", root.join("cache"));
    let command = std::iter::once(binary.to_string_lossy().into_owned())
        .chain(args.iter().map(|a| (*a).to_owned()))
        .collect::<Vec<_>>()
        .join(" ");
    probe_command(&command, cmd, timeout, grace)
}

/// Run `command` under the probe deadline and return its stdout, or why there
/// is none.
///
/// [`output_within`] then [`classify_finished`], naming `label` in the error.
/// For a step that runs something other than `rocm`, such as a runtime's
/// interpreter, where a hang would otherwise stall the lane.
pub fn probe_command(
    label: &str,
    command: std::process::Command,
    timeout: std::time::Duration,
    grace: std::time::Duration,
) -> Result<String, ProbeError> {
    classify_finished(
        label,
        output_within(command, timeout, grace),
        timeout,
        grace,
    )
}

/// How often [`output_within`] checks whether the child has exited.
const PROBE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// How long [`output_within`] waits, after the child exited or was killed, for
/// its output pipes to close. Only a process it started that inherited a pipe
/// and outlives it can hold one open past this.
pub const PROBE_DRAIN_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

/// A pipe being read on its own thread into a buffer the caller can read at any
/// time, so bytes read before a timeout or a stuck drain are not lost.
struct PipeReader {
    bytes: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    done: std::sync::mpsc::Receiver<()>,
}

impl PipeReader {
    fn spawn(pipe: Option<impl std::io::Read + Send + 'static>) -> Self {
        let bytes = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (sender, done) = std::sync::mpsc::channel();
        let sink = std::sync::Arc::clone(&bytes);
        std::thread::spawn(move || {
            if let Some(mut pipe) = pipe {
                let mut chunk = [0u8; 8192];
                loop {
                    match pipe.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => sink
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .extend_from_slice(&chunk[..n]),
                    }
                }
            }
            let _ = sender.send(());
        });
        Self { bytes, done }
    }

    /// Wait until the pipe closes or `deadline` passes; whether it closed.
    fn wait_closed(&self, deadline: std::time::Instant) -> bool {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        self.done.recv_timeout(left).is_ok()
    }

    /// What has been read so far.
    fn snapshot(&self) -> Vec<u8> {
        self.bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// `command.output()`, bounded by `timeout`: a child still running then is
/// killed and reaped. Either way the output pipes get `grace` to close, and
/// whatever was read by then is kept.
///
/// std-only, polling `try_wait`, so it behaves the same on Linux and Windows,
/// with each output pipe read on its own thread so a chatty child cannot block
/// on a full pipe. It repeats the spawn, poll, kill and reap steps of
/// `device_memory::bounded_stdout`; a change to the kill or drain behaviour of
/// one should look at the other. It differs in three ways:
///
/// - it keeps stderr and the exit status, which the probe reports;
/// - it drains after a kill too, where `bounded_stdout` gives up at once,
///   because the stderr written before the deadline is the only evidence of
///   why `rocm examine` hung;
/// - the grace is the caller's to choose, where `bounded_stdout` always waits
///   2 s. The capability probes pass `PROBE_DRAIN_GRACE` (5 s), because each
///   of them runs once per suite (`probe_host_capability`, cached by
///   `host_capability`, and the version probe in `collect_versions`, whose
///   `rocm examine` repeats the capability probe's), so a generous wait for a
///   loaded runner to hand over the bytes costs little. The callers that run
///   per serve step or per teardown pass 1 s.
///
/// Only the direct child is killed: a process it started that inherited a pipe
/// can keep that pipe open past the grace. The reader thread for that pipe is
/// then left detached until the pipe closes, and the bytes it had read are
/// used as they are. A leaked thread per stuck probe is cheap for a harness
/// that exits when the run ends, and it is bounded by how often a probe sticks
/// rather than by how often one runs: a healthy tool closes its pipes at once
/// and leaks nothing, so the callers that run per step do not multiply it.
///
/// Public because `serve_log::probe_text` runs the `ss`/`fuser` holder probes
/// through it: those need the stderr (`fuser -v` prints there) and the exit
/// status that `device_memory::bounded_stdout` discards. `host_state` runs `ps`
/// through it as well, on every serve step and on the teardown of every scenario
/// that launched a service; it is bounded by the probe deadline and answers in
/// milliseconds, so the grace is only spent when the tool is stuck.
pub fn output_within(
    mut command: std::process::Command,
    timeout: std::time::Duration,
    grace: std::time::Duration,
) -> std::io::Result<Finished> {
    use std::process::Stdio;

    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = PipeReader::spawn(child.stdout.take());
    let stderr = PipeReader::spawn(child.stderr.take());

    // `None` only for a deadline too far off to represent: wait without one.
    let deadline = std::time::Instant::now().checked_add(timeout);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if deadline.is_none_or(|deadline| std::time::Instant::now() < deadline) => {
                std::thread::sleep(PROBE_POLL_INTERVAL);
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(Finished::WaitFailed(error));
            }
        }
    };
    let drained_by = std::time::Instant::now() + grace;
    let stdout_closed = stdout.wait_closed(drained_by);
    // Waited for so the tail is complete when it can be, but not required.
    let _ = stderr.wait_closed(drained_by);
    Ok(match status {
        None => Finished::TimedOut {
            stderr: stderr.snapshot(),
        },
        Some(status) => Finished::Exited {
            output: std::process::Output {
                status,
                stdout: stdout.snapshot(),
                stderr: stderr.snapshot(),
            },
            stdout_drained: stdout_closed,
        },
    })
}

/// One line naming the probe facts that decide GPU usability, for a lane whose
/// declared GPU the probe did not find.
///
/// Reads the visibility masks from the environment the way
/// `host_has_usable_gpu` does; [`probe_facts_summary_with_mask`] is the pure
/// form.
#[must_use]
pub fn probe_facts_summary(cap: &HostCapability) -> String {
    let hip = std::env::var_os("HIP_VISIBLE_DEVICES");
    let rocr = std::env::var_os("ROCR_VISIBLE_DEVICES");
    probe_facts_summary_with_mask(cap, hip.as_deref(), rocr.as_deref())
}

/// Pure form of [`probe_facts_summary`]. Names the mask that is in force by the
/// same precedence as `selected_visibility_mask`: HIP wins when set, even
/// empty.
#[must_use]
pub fn probe_facts_summary_with_mask(
    cap: &HostCapability,
    hip: Option<&std::ffi::OsStr>,
    rocr: Option<&std::ffi::OsStr>,
) -> String {
    let mask = match (hip, rocr) {
        (Some(v), _) => format!("HIP_VISIBLE_DEVICES={:?}", v.to_string_lossy()),
        (None, Some(v)) => format!("ROCR_VISIBLE_DEVICES={:?}", v.to_string_lossy()),
        (None, None) => "no visibility mask".to_owned(),
    };
    let driver_status = if cap.driver_status.is_empty() {
        "<none>"
    } else {
        cap.driver_status.as_str()
    };
    format!(
        "detected_gfx_target={}, wsl={}, driver_status={driver_status}, {mask}",
        cap.gfx_target.as_deref().unwrap_or("<none>"),
        cap.is_wsl,
    )
}

/// The `examine` fields the capability probe reads.
struct ExamineFacts {
    os_family: String,
    is_wsl: bool,
    gfx_target: Option<String>,
    /// `driver_status:` — the CLI's own verdict on whether the runtime can
    /// reach the device. Only consulted on WSL (see [`host_has_usable_gpu`]).
    driver_status: String,
}

/// `driver_status` value meaning ROCm's WSL passthrough path is complete.
///
/// The CLI sets this only when `/dev/dxg`, dxcore and `librocdxg.so` are
/// present and the loader can find the library (an ldconfig entry, or a
/// directory on `LD_LIBRARY_PATH`); the other WSL states (`wsl_rocdxg_missing`,
/// `wsl_gpu_plumbing_missing`) mean the runtime cannot reach the GPU.
const WSL_DRIVER_READY: &str = "wsl_rocdxg_ready";

/// Extract the probe's facts from the human `rocm examine` text (format string
/// in rocm-core `ExamineSummary`): lines like `  os: linux`,
/// `  detected_gfx_target: gfx942`, `  wsl: false`, `  driver_status: ...`. A
/// missing/placeholder (`<unknown>`, empty, `none`) gfx target yields `None`
/// (→ treated as no GPU). Tolerant: an unrecognized dump degrades to a
/// mock-like host.
fn parse_examine_text(text: &str) -> ExamineFacts {
    let mut os_family = "other".to_owned();
    let mut is_wsl = false;
    let mut gfx_target = None;
    let mut driver_status = String::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("os:") {
            os_family = v.trim().to_ascii_lowercase();
        } else if let Some(v) = line.strip_prefix("detected_gfx_target:") {
            let v = v.trim();
            if !v.is_empty() && v != "<unknown>" && v != "none" {
                gfx_target = Some(v.to_owned());
            }
        } else if let Some(v) = line.strip_prefix("wsl:") {
            is_wsl = matches!(v.trim(), "true" | "yes" | "1");
        } else if let Some(v) = line.strip_prefix("driver_status:") {
            driver_status = v.trim().to_owned();
        }
    }
    ExamineFacts {
        os_family,
        is_wsl,
        gfx_target,
        driver_status,
    }
}

/// Whether `@requires-gpu` scenarios can actually run on this host.
///
/// A detected gfx target is enough on a native host. It is NOT enough under
/// WSL: the target is reported from the Windows-side driver even when ROCm has
/// no path to the device, so a distro missing `librocdxg.so` advertises
/// `gfx1151` while `rocm serve` refuses with "no usable AMD GPU". Taking the
/// target at face value there runs every GPU scenario against a host that
/// cannot serve one — they fail on their premise rather than resolving to
/// not-applicable, which is exactly what the capability probe exists to avoid.
fn host_has_usable_gpu(gfx_target: Option<&str>, is_wsl: bool, driver_status: &str) -> bool {
    let hip = std::env::var_os("HIP_VISIBLE_DEVICES");
    let rocr = std::env::var_os("ROCR_VISIBLE_DEVICES");
    host_has_usable_gpu_with_mask(
        gfx_target,
        is_wsl,
        driver_status,
        selected_visibility_mask(hip.as_deref(), rocr.as_deref()),
    )
}

/// Whether [`OOM_FAULT_INJECTION_ENV`] says the binary under test carries the
/// `e2e-oom-fault-injection` hook.
///
/// The hook is a compile-time feature the harness cannot probe for, so this
/// trusts the signal `xtask e2e` sets — and only when it built the binary itself.
/// A prebuilt `ROCM_CLI_BINARY` (the shipping release build) leaves it unset, so
/// those lanes skip `@requires-oom-fault-injection` rather than running a
/// scenario the binary cannot satisfy.
///
/// Factored out and tested directly, like every other non-trivial capability
/// field, because the compared *value* is the second half of a
/// two-independently-maintained-literals coupling: `xtask/src/e2e.rs` sets `"1"`,
/// this reads `"1"`, and changing one side alone (`"1"` → `"true"`) would turn
/// the tag into a permanent skip on every lane with nothing red anywhere — the
/// exact failure mode `OOM_FAULT_INJECTION_ENV`'s own doc comment warns about for
/// the variable's *name*. Only the exact string `1` counts: an unset variable, an
/// empty one, `0` and `true` all mean "no hook", so an operator who exports the
/// variable loosely does not fake coverage.
pub(crate) fn oom_fault_injection_from_env(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

/// Match the product's visibility-mask precedence: HIP wins when present,
/// including an explicitly empty value; ROCR is the fallback.
fn selected_visibility_mask<'a>(
    hip: Option<&'a std::ffi::OsStr>,
    rocr: Option<&'a std::ffi::OsStr>,
) -> Option<&'a std::ffi::OsStr> {
    hip.or(rocr)
}

/// Pure form of [`host_has_usable_gpu`] for contract tests.
///
/// The harness knows whether a gfx target exists, but not the product's complete
/// device topology. As in `rocm_core::has_usable_amd_gpu`, only an authoritative
/// empty mask proves zero usable devices; nonempty/opaque masks stay eligible and
/// let the product perform ordinal/UUID validation at launch time.
fn host_has_usable_gpu_with_mask(
    gfx_target: Option<&str>,
    is_wsl: bool,
    driver_status: &str,
    visibility_mask: Option<&std::ffi::OsStr>,
) -> bool {
    gfx_target.is_some()
        && (!is_wsl || driver_status == WSL_DRIVER_READY)
        && visibility_mask.is_none_or(|mask| !mask.is_empty())
}

/// How many AMD GPUs the kernel exposes to this job, independent of any
/// visibility mask. `None` when the count could not be determined.
///
/// This is the file's second deliberate re-implementation (see the module
/// header). Off WSL it mirrors the product's
/// `combine_amd_gpu_counts(linux_kfd_gpu_node_count(), linux_drm_amdgpu_card_count())`
/// in rocm-core. On WSL the product answers from the `/dev/dxg` passthrough
/// instead (one device when it is ready, none otherwise), while this probe
/// finds no KFD topology and no amdgpu DRM card and counts 0. The two differ
/// there, but neither exceeds one, so `@requires-multi-gpu` skips either way.
/// It is re-implemented because no `rocm` command reports that count (see the
/// module header) and the suite is black-box — it cannot ask the crate.
///
/// It must answer the same "how many devices does the kernel EXPOSE"
/// question the product's `--gpu` validation is built on, which is why it
/// reads sysfs rather than counting `amd-smi list`. `amd-smi list` is a
/// different answer: it is a best-effort subprocess the product only falls
/// back to, it is absent on hosts that serve fine without it, and it can
/// disagree with KFD+DRM (see `combine_amd_gpu_counts`). Gating on it would
/// skip these scenarios wherever amd-smi is not installed.
///
/// The figure is the KFD GPU-node set whenever KFD reports one, so on a shared
/// host it is the GPUs this job can reach, not the cards on the PCI bus. Where
/// KFD reports none or cannot be read it is the DRM card count, which on a
/// shared host can describe the whole host. The combine rule and the KFD
/// reader ([`kfd_gpu_node_count_in`]) are unit-tested below; the DRM reader is
/// not (it needs a real host).
#[cfg(target_os = "linux")]
fn probe_amd_gpu_count() -> Option<usize> {
    combine_amd_gpu_counts(kfd_gpu_node_count(), drm_amdgpu_card_count())
}

/// Off Linux the product's own probe returns `None` too, so the count is
/// unknown and every `@requires-multi-gpu` scenario resolves to skip.
#[cfg(not(target_os = "linux"))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
fn probe_amd_gpu_count() -> Option<usize> {
    None
}

/// KFD-topology and DRM-card counts combined into one "GPUs exposed" figure,
/// mirroring `rocm_core::combine_amd_gpu_counts`: KFD is compute-authoritative
/// whenever it sees a GPU, DRM is the zero-KFD fallback (a hedge for a host
/// whose KFD lists no GPU node, not a description of known hardware), and DRM
/// never *raises* a nonzero KFD count. `None` only when neither surface could
/// be read.
#[cfg(any(target_os = "linux", test))]
fn combine_amd_gpu_counts(kfd: Option<usize>, drm: Option<usize>) -> Option<usize> {
    match kfd {
        Some(k) if k > 0 => Some(k),
        Some(_) => Some(drm.unwrap_or(0)),
        None => drm,
    }
}

/// Count AMD GPU nodes in the KFD topology: the GPUs the kernel exposes to
/// this job, which on a shared host can be fewer than the cards on its PCI
/// bus. `Some(0)` is an authoritative "no GPU"; `None` means `/dev/kfd` exists
/// but its topology could not be read.
#[cfg(target_os = "linux")]
fn kfd_gpu_node_count() -> Option<usize> {
    kfd_gpu_node_count_in(
        std::path::Path::new("/sys/class/kfd/kfd/topology/nodes"),
        std::path::Path::new("/dev/kfd"),
    )
}

/// [`kfd_gpu_node_count`] against a caller-supplied nodes directory and
/// device path, so unit tests can plant a topology. Mirrors the product's
/// `linux_kfd_gpu_node_count_in` in rocm-core, which also takes the nodes
/// directory; the device path is a parameter here too so both unreadable
/// branches are testable.
#[cfg(any(target_os = "linux", test))]
fn kfd_gpu_node_count_in(
    nodes_dir: &std::path::Path,
    kfd_device: &std::path::Path,
) -> Option<usize> {
    match std::fs::read_dir(nodes_dir) {
        Ok(entries) => Some(
            entries
                .flatten()
                .filter(|entry| {
                    // CPU nodes report a `gfx_target_version` of 0; GPUs don't.
                    kfd_node_gfx_target_version(&entry.path()).is_some_and(|value| {
                        value
                            .trim()
                            .parse::<u64>()
                            .is_ok_and(|version| version != 0)
                    })
                })
                .count(),
        ),
        Err(_) if kfd_device.exists() => None,
        Err(_) => Some(0),
    }
}

/// A KFD topology node's `gfx_target_version`, or `None` when the node does
/// not state one. The kernel exposes it as a `gfx_target_version N` line in
/// the node's `properties` file, not as a standalone file; the standalone file
/// is only a fallback. Mirrors the product's `kfd_node_gfx_target_version` in
/// rocm-core, which is private to that crate.
#[cfg(any(target_os = "linux", test))]
fn kfd_node_gfx_target_version(node_dir: &std::path::Path) -> Option<String> {
    let from_properties = std::fs::read_to_string(node_dir.join("properties"))
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                let mut parts = line.split_whitespace();
                if parts.next()? != "gfx_target_version" {
                    return None;
                }
                parts.next().map(str::to_owned)
            })
        });
    if from_properties.is_some() {
        return from_properties;
    }
    std::fs::read_to_string(node_dir.join("gfx_target_version"))
        .ok()
        .map(|value| value.trim().to_owned())
}

/// Count AMD primary DRM cards under `/sys/class/drm` (`card0`, `card1`, …),
/// skipping connector sub-nodes like `card0-DP-1`. `None` when the class dir
/// itself could not be read.
#[cfg(target_os = "linux")]
fn drm_amdgpu_card_count() -> Option<usize> {
    let entries = std::fs::read_dir(std::path::Path::new("/sys/class/drm")).ok()?;
    Some(
        entries
            .flatten()
            .filter(|entry| {
                let card = entry.path();
                let Some(name) = card.file_name().and_then(|value| value.to_str()) else {
                    return false;
                };
                name.starts_with("card")
                    && !name.contains('-')
                    && is_amdgpu_device(&card.join("device"))
            })
            .count(),
    )
}

/// Whether a DRM card's device dir belongs to AMD: PCI vendor `0x1002`, else a
/// `DRIVER=amdgpu` uevent. Mirrors `rocm_core::is_amdgpu_device`.
#[cfg(target_os = "linux")]
fn is_amdgpu_device(device_dir: &std::path::Path) -> bool {
    if let Ok(vendor) = std::fs::read_to_string(device_dir.join("vendor"))
        && vendor.trim().eq_ignore_ascii_case("0x1002")
    {
        return true;
    }
    std::fs::read_to_string(device_dir.join("uevent"))
        .is_ok_and(|uevent| uevent.lines().any(|line| line.trim() == "DRIVER=amdgpu"))
}

/// Parse engine names from `rocm engines list`. Engine rows are the lines whose
/// first non-space token is a known engine name (optionally prefixed by the `*`
/// default marker), before the indented `adapter:`/`runtime:` detail lines.
fn parse_engines_list(text: &str) -> Vec<String> {
    let mut engines = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start_matches(['*', ' ']);
        if trimmed.is_empty() {
            continue;
        }
        let first = trimmed.split_whitespace().next().unwrap_or("");
        if matches!(first, "lemonade" | "vllm" | "aim") && !engines.iter().any(|e| e == first) {
            engines.push(first.to_owned());
        }
    }
    engines
}

/// Stable platform identity from hardware and host environment. WSL is a
/// distinct platform even without a GPU, so its report never collides with the
/// ordinary hosted mock column. Otherwise no AMD GPU → "mock"; GPU hosts use a
/// coarse slug from the gfx family (data-center → "mi300x"; Strix gfx115x →
/// "strix-halo"), falling back to the normalized family. The OS is appended for
/// families that ship on more than one OS (Strix Halo runs both Ubuntu and
/// Windows on the same gfx1151), so those become distinct grid columns rather
/// than colliding into one.
fn derive_platform_slug(
    has_amd_gpu: bool,
    gfx_target: Option<&str>,
    os_family: &str,
    is_wsl: bool,
) -> String {
    if is_wsl {
        return match gfx_target {
            Some(t) => format!("{}-wsl", platform_hardware_slug(t)),
            None => "wsl".to_owned(),
        };
    }
    if !has_amd_gpu {
        return "mock".to_owned();
    }
    match gfx_target {
        Some(t) => {
            let hardware = platform_hardware_slug(t);
            if hardware == "strix-halo" {
                // Same silicon on Ubuntu and Windows — disambiguate by OS.
                format!("{hardware}-{}", os_normalized(os_family))
            } else {
                hardware
            }
        }
        None => "mock".to_owned(),
    }
}

fn platform_hardware_slug(gfx_target: &str) -> String {
    let family = normalize_family(gfx_target);
    // Two distinct data-center parts normalize to a `-dcgpu` family, so match the
    // family rather than the suffix: a suffix test reports gfx950 hardware as
    // `mi300x`, which would file its results in the MI300X column of the report
    // grid instead of its own.
    if family == "gfx950-dcgpu" {
        "mi350p".to_owned()
    } else if family.ends_with("-dcgpu") {
        "mi300x".to_owned()
    } else if family.starts_with("gfx115") {
        "strix-halo".to_owned()
    } else {
        family
    }
}

/// Short OS token for a platform slug: "windows" / "linux" / else the raw value.
fn os_normalized(os_family: &str) -> String {
    let o = os_family.trim().to_ascii_lowercase();
    if o.contains("windows") {
        "windows".to_owned()
    } else if o.contains("linux") {
        "linux".to_owned()
    } else {
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_wheel_runtime_key_ignores_markers_and_legacy_entries() {
        let inventory = "registered ROCm runtimes\n  active_runtime_key: <unset>\n  installed:\n    release-wheel-gfx94x-dcgpu-7-13-0 runtime_id=therock-release:gfx94X-dcgpu\n  * release-wheel-multi-arch-7-14-0-0123456789abcdef runtime_id=therock-release:gfx94X-dcgpu\n";
        assert_eq!(
            canonical_wheel_runtime_key(inventory),
            Some("release-wheel-multi-arch-7-14-0-0123456789abcdef"),
            "the `* ` active marker is a separate field and must not be taken for the key"
        );
    }

    #[test]
    fn canonical_wheel_runtime_key_returns_none_without_canonical_entry() {
        assert_eq!(
            canonical_wheel_runtime_key(
                "  release-wheel-gfx94x-dcgpu-7-13-0 runtime_id=therock-release:gfx94X-dcgpu"
            ),
            None
        );
    }

    // Drift guard (decision #1): these pin the re-implemented rule to the
    // product's known behaviour. When task #16 lands a product probe field,
    // this same table becomes the consistency check (harness rule == probe).

    fn target(engine: &str) -> (&'static str, &'static str) {
        let t = serve_target(engine);
        (t.engine, t.model)
    }

    #[test]
    fn each_recognised_engine_serves_its_own_model() {
        assert_eq!(target("vllm"), ("vllm", "Qwen/Qwen3.5-0.8B"));
        assert_eq!(target("lemonade"), ("lemonade", "Qwen3-0.6B-GGUF"));
    }

    #[test]
    #[should_panic(expected = "no GPU serve target for engine \"aim\"")]
    fn an_engine_without_a_serve_target_is_refused_not_served_as_vllm() {
        serve_target("aim");
    }

    #[test]
    #[should_panic(expected = "no GPU serve target for engine \"vlm\"")]
    fn a_misspelt_engine_is_refused_not_served_as_vllm() {
        serve_target("vlm");
    }

    #[test]
    fn a_pin_resolves_ahead_of_the_host_default_before_it_reaches_serve_target() {
        // The precedence is `ScenarioDecl::effective_engine`'s; this ties it to
        // the target a precondition serves, on the case a `-n` selection
        // reaches: a vLLM scenario on a host whose default is lemonade.
        let host = HostCapability {
            os_family: "linux".to_owned(),
            is_wsl: false,
            gfx_target: Some("gfx1151".to_owned()),
            has_amd_gpu: true,
            amd_gpu_count: Some(1),
            available_engines: vec!["lemonade".to_owned()],
            effective_serve_engine: "lemonade".to_owned(),
            platform_slug: "strix-halo".to_owned(),
            oom_fault_injection: false,
            case_sensitive_fs: true,
            dir_permissions_bind: true,
            driver_status: String::new(),
            probe_error: None,
            engine_not_applicable: None,
        };
        let pinned = crate::expectation::ScenarioDecl::from_tags(&["requires-engine:vllm"]);
        let unpinned = crate::expectation::ScenarioDecl::from_tags::<&str>(&[]);
        assert_eq!(
            target(pinned.effective_engine(&host)),
            ("vllm", "Qwen/Qwen3.5-0.8B")
        );
        assert_eq!(
            target(unpinned.effective_engine(&host)),
            ("lemonade", "Qwen3-0.6B-GGUF")
        );
    }

    #[test]
    fn the_ready_substring_is_part_of_the_served_model_name() {
        // The endpoint reports the served model by a name that contains it.
        for engine in ["vllm", "lemonade"] {
            let t = serve_target(engine);
            assert!(t.model.contains(t.ready_substr), "{engine}: {t:?}");
        }
    }

    #[test]
    fn mi300x_dcgpu_prefers_vllm() {
        assert_eq!(effective_serve_engine(Some("gfx942"), "linux"), "vllm");
        assert_eq!(
            effective_serve_engine(Some("gfx94X-dcgpu"), "linux"),
            "vllm"
        );
        assert_eq!(effective_serve_engine(Some("gfx950"), "linux"), "vllm");
    }

    #[test]
    fn legacy_dcgpu_set_prefers_vllm() {
        for t in ["gfx906", "gfx908", "gfx90a"] {
            assert_eq!(effective_serve_engine(Some(t), "linux"), "vllm", "{t}");
        }
    }

    #[test]
    fn strix_halo_defaults_to_lemonade() {
        // gfx1151 is NOT a vLLM-preferred family → default engine (lemonade),
        // on Linux AND Windows.
        assert_eq!(effective_serve_engine(Some("gfx1151"), "linux"), "lemonade");
        assert_eq!(
            effective_serve_engine(Some("gfx1151"), "windows"),
            "lemonade"
        );
    }

    #[test]
    fn native_windows_never_prefers_vllm() {
        // Even a data-center family cannot use vLLM on native Windows.
        assert_eq!(
            effective_serve_engine(Some("gfx942"), "windows"),
            "lemonade"
        );
    }

    #[test]
    fn no_gpu_defaults_to_lemonade() {
        assert_eq!(effective_serve_engine(None, "other"), "lemonade");
    }

    #[test]
    fn background_model_uses_the_mock_where_no_real_serve_can_run() {
        let mut cap = HostCapability {
            os_family: "linux".to_owned(),
            is_wsl: false,
            gfx_target: Some("gfx942".to_owned()),
            has_amd_gpu: true,
            amd_gpu_count: Some(1),
            available_engines: vec!["vllm".to_owned()],
            effective_serve_engine: "vllm".to_owned(),
            platform_slug: "mi300x".to_owned(),
            oom_fault_injection: false,
            case_sensitive_fs: true,
            dir_permissions_bind: true,
            driver_status: String::new(),
            probe_error: None,
            engine_not_applicable: None,
        };
        assert!(!cap.backs_background_model_with_mock());
        cap.engine_not_applicable = Some("vllm publishes no build".to_owned());
        assert!(cap.backs_background_model_with_mock());
        cap.engine_not_applicable = None;
        cap.has_amd_gpu = false;
        assert!(cap.backs_background_model_with_mock());
    }

    #[test]
    fn engine_available_respects_platform() {
        let strix = HostCapability {
            os_family: "windows".to_owned(),
            is_wsl: false,
            gfx_target: Some("gfx1151".to_owned()),
            has_amd_gpu: true,
            amd_gpu_count: Some(1),
            available_engines: vec!["lemonade".to_owned(), "vllm".to_owned()],
            effective_serve_engine: "lemonade".to_owned(),
            platform_slug: "strix-halo".to_owned(),
            oom_fault_injection: false,
            case_sensitive_fs: false,
            dir_permissions_bind: true,
            driver_status: String::new(),
            probe_error: None,
            engine_not_applicable: None,
        };
        assert!(strix.engine_available("lemonade"));
        // vLLM adapter is "built-in" but cannot start on Windows / non-dcgpu.
        assert!(!strix.engine_available("vllm"));

        let mi300x = HostCapability {
            os_family: "linux".to_owned(),
            is_wsl: false,
            gfx_target: Some("gfx942".to_owned()),
            has_amd_gpu: true,
            amd_gpu_count: Some(8),
            available_engines: vec!["lemonade".to_owned(), "vllm".to_owned()],
            effective_serve_engine: "vllm".to_owned(),
            platform_slug: "mi300x".to_owned(),
            oom_fault_injection: false,
            case_sensitive_fs: true,
            dir_permissions_bind: true,
            driver_status: String::new(),
            probe_error: None,
            engine_not_applicable: None,
        };
        assert!(mi300x.engine_available("vllm"));
        assert!(mi300x.engine_available("lemonade"));
    }

    #[test]
    fn parses_examine_text_gpu_host() {
        // Human `rocm examine` dump (subset of the real format).
        let text = "\
rocm examine
  os: linux
  arch: x86_64
  detected_gfx_target: gfx942
  detected_therock_family: gfx94X-dcgpu
  wsl: false
  driver_status: ok
";
        let facts = parse_examine_text(text);
        assert_eq!(facts.os_family, "linux");
        assert!(!facts.is_wsl);
        assert_eq!(facts.gfx_target.as_deref(), Some("gfx942"));
        assert_eq!(facts.driver_status, "ok");
    }

    #[test]
    fn parses_examine_text_mock_host() {
        // No GPU: detected_gfx_target is the <unknown> placeholder.
        let text = "\
rocm examine
  os: other
  detected_gfx_target: <unknown>
  wsl: false
";
        let facts = parse_examine_text(text);
        assert_eq!(facts.os_family, "other");
        assert_eq!(facts.gfx_target, None);
    }

    /// A WSL distro advertises the Windows-side gfx target whether or not ROCm
    /// can reach it, so the driver verdict is what decides. Without this, every
    /// `@requires-gpu` scenario runs on a host where `serve` cannot start and
    /// fails on its premise instead of resolving to not-applicable.
    #[test]
    fn wsl_gpu_requires_a_ready_rocdxg_path() {
        // Real values from the self-hosted WSL runner before librocdxg was
        // installed: /dev/dxg present, the ROCm passthrough library missing.
        assert!(!host_has_usable_gpu_with_mask(
            Some("gfx1151"),
            true,
            "wsl_rocdxg_missing",
            None
        ));
        assert!(!host_has_usable_gpu_with_mask(
            Some("gfx1151"),
            true,
            "wsl_gpu_plumbing_missing",
            None
        ));
        // Complete passthrough: the GPU is usable and the scenarios must run.
        assert!(host_has_usable_gpu_with_mask(
            Some("gfx1151"),
            true,
            WSL_DRIVER_READY,
            None
        ));
        // A native host is unaffected by the driver verdict.
        assert!(host_has_usable_gpu_with_mask(
            Some("gfx942"),
            false,
            "amdgpu_available",
            None
        ));
        assert!(host_has_usable_gpu_with_mask(
            Some("gfx942"),
            false,
            "",
            None
        ));
        // No gfx target is still no GPU, WSL or not.
        assert!(!host_has_usable_gpu_with_mask(
            None,
            true,
            WSL_DRIVER_READY,
            None
        ));
        assert!(!host_has_usable_gpu_with_mask(
            None,
            false,
            "amdgpu_available",
            None
        ));
    }

    #[test]
    fn gpu_capability_honors_the_product_visibility_mask_precedence() {
        use std::ffi::OsStr;

        let empty = OsStr::new("");
        let device_zero = OsStr::new("0");
        assert_eq!(
            selected_visibility_mask(Some(empty), Some(device_zero)),
            Some(empty),
            "HIP_VISIBLE_DEVICES must take precedence even when explicitly empty"
        );
        assert_eq!(
            selected_visibility_mask(None, Some(empty)),
            Some(empty),
            "ROCR_VISIBLE_DEVICES applies when HIP_VISIBLE_DEVICES is unset"
        );

        assert!(!host_has_usable_gpu_with_mask(
            Some("gfx1151"),
            true,
            WSL_DRIVER_READY,
            Some(empty)
        ));
        assert!(!host_has_usable_gpu_with_mask(
            Some("gfx942"),
            false,
            "amdgpu_available",
            Some(empty)
        ));
        assert!(host_has_usable_gpu_with_mask(
            Some("gfx1151"),
            true,
            WSL_DRIVER_READY,
            Some(device_zero)
        ));
    }

    /// Drift guard for the re-implemented device count (see
    /// [`probe_amd_gpu_count`]). `@requires-multi-gpu` reads "more than one
    /// device exposed to this job", so the rule that turns two sysfs surfaces
    /// into that number has to match `rocm_core::combine_amd_gpu_counts`
    /// exactly — the same table it is pinned by there.
    #[test]
    fn amd_gpu_count_combines_kfd_and_drm_like_the_product() {
        // KFD is compute-authoritative whenever it sees a GPU; DRM must never
        // raise it (a display-only AMD card would otherwise invent a device and
        // make a single-GPU host look multi-GPU).
        assert_eq!(combine_amd_gpu_counts(Some(1), Some(2)), Some(1));
        assert_eq!(combine_amd_gpu_counts(Some(2), Some(8)), Some(2));
        // KFD above DRM (a partitioned Instinct): KFD still wins.
        assert_eq!(combine_amd_gpu_counts(Some(3), Some(1)), Some(3));
        assert_eq!(combine_amd_gpu_counts(Some(8), Some(8)), Some(8));
        // Zero KFD GPU nodes: the DRM fallback answers instead.
        assert_eq!(combine_amd_gpu_counts(Some(0), Some(1)), Some(1));
        assert_eq!(combine_amd_gpu_counts(Some(0), Some(0)), Some(0));
        // Zero KFD GPU nodes and an unreadable DRM class: still an
        // authoritative zero, not unknown. A host with no KFD topology and no
        // `/dev/kfd`, as on WSL, reaches this when `/sys/class/drm` is absent.
        assert_eq!(combine_amd_gpu_counts(Some(0), None), Some(0));
        // KFD unreadable: DRM answers, else the count is unknown.
        assert_eq!(combine_amd_gpu_counts(None, Some(2)), Some(2));
        assert_eq!(combine_amd_gpu_counts(None, None), None);
        assert_eq!(combine_amd_gpu_counts(Some(2), None), Some(2));
    }

    /// Plant a KFD topology node directory holding `files` (name, contents).
    fn plant_kfd_node(nodes: &std::path::Path, name: &str, files: &[(&str, &str)]) {
        let node = nodes.join(name);
        std::fs::create_dir_all(&node).expect("create node dir");
        for (file, contents) in files {
            std::fs::write(node.join(file), contents).expect("write node file");
        }
    }

    /// The real kernel layout: `gfx_target_version` is a line inside the
    /// node's `properties` file, with no standalone file beside it. A count
    /// that reads only the standalone file returns 0 on every real KFD host,
    /// which drops `@requires-multi-gpu` back onto the DRM card count.
    #[test]
    fn kfd_gpu_node_count_reads_gfx_target_version_from_properties() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[("properties", "cpu_cores_count 16\ngfx_target_version 0\n")],
        );
        plant_kfd_node(
            &nodes,
            "1",
            &[(
                "properties",
                "simd_count 128\ngfx_target_version 90402\ndrm_render_minor 128\n",
            )],
        );
        plant_kfd_node(&nodes, "2", &[("properties", "gfx_target_version 90402\n")]);
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(2));
    }

    /// The key must match exactly. A `properties` line whose key only starts
    /// with `gfx_target_version` is a different property, so its nonzero value
    /// must not make a CPU node count as a GPU. Mirrors the product's
    /// `kfd_property_value_reads_only_its_own_key`.
    ///
    /// `gfx_target_version_override` is synthetic, not a key a kernel is known
    /// to write, so a real host may never produce this input. It is pinned
    /// anyway because a prefix-match regression would then be invisible on
    /// real hosts until the kernel adds such a key, and would miscount from
    /// that point.
    #[test]
    fn kfd_gpu_node_count_matches_the_key_exactly() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[(
                "properties",
                "gfx_target_version_override 90402\ngfx_target_version 0\n",
            )],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(0));
    }

    /// Older layouts with a standalone `gfx_target_version` file still count,
    /// as the product's `kfd_node_gfx_target_version` falls back to it.
    #[test]
    fn kfd_gpu_node_count_falls_back_to_the_standalone_file() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(&nodes, "0", &[("gfx_target_version", "0\n")]);
        plant_kfd_node(&nodes, "1", &[("gfx_target_version", "110501\n")]);
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(1));
    }

    /// A CPU node (value 0) and a node whose `properties` cannot be read are
    /// not GPUs; neither may raise the count.
    #[test]
    fn kfd_gpu_node_count_skips_cpu_and_unreadable_nodes() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(&nodes, "0", &[("properties", "gfx_target_version 0\n")]);
        // `properties` is a directory here, so reading it as a file fails.
        std::fs::create_dir_all(nodes.join("1").join("properties")).expect("create dir");
        plant_kfd_node(
            &nodes,
            "2",
            &[("properties", "gfx_target_version 110501\n")],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(1));
    }

    /// A value that is not a number is not a GPU, whichever file states it:
    /// the product's `kfd_gfx_target_version_is_gpu` parses before comparing.
    #[test]
    fn kfd_gpu_node_count_skips_a_non_numeric_gfx_target_version() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[("properties", "gfx_target_version gfx1151\n")],
        );
        plant_kfd_node(&nodes, "1", &[("gfx_target_version", "unknown\n")]);
        plant_kfd_node(
            &nodes,
            "2",
            &[("properties", "gfx_target_version 110501\n")],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(1));
    }

    /// A `properties` file that does not state the key falls through to the
    /// standalone file beside it, as the product's reader does.
    #[test]
    fn kfd_gpu_node_count_falls_back_when_properties_lacks_the_key() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[
                ("properties", "simd_count 128\ndrm_render_minor 128\n"),
                ("gfx_target_version", "110501\n"),
            ],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(1));
    }

    /// Where both files state a value and they disagree, `properties` wins:
    /// a CPU node there is not turned into a GPU by a stray standalone file.
    #[test]
    fn kfd_gpu_node_count_prefers_properties_when_the_sources_disagree() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[
                ("properties", "gfx_target_version 0\n"),
                ("gfx_target_version", "110501\n"),
            ],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(0));
    }

    /// A non-numeric value in `properties` still counts as the node stating
    /// one, so it is not overridden by a numeric standalone file beside it:
    /// the product's `kfd_node_gfx_target_version` falls back only when
    /// `properties` states no value at all, and its caller then refuses the
    /// non-numeric value.
    #[test]
    fn kfd_gpu_node_count_does_not_fall_back_past_a_non_numeric_properties_value() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let nodes = tmp.path().join("nodes");
        plant_kfd_node(
            &nodes,
            "0",
            &[
                ("properties", "gfx_target_version gfx1151\n"),
                ("gfx_target_version", "110501\n"),
            ],
        );
        let absent_device = tmp.path().join("no-kfd");
        assert_eq!(kfd_gpu_node_count_in(&nodes, &absent_device), Some(0));
    }

    /// No topology directory: an authoritative "no GPU" when `/dev/kfd` is
    /// absent, unknown when the device exists but its topology is unreadable.
    #[test]
    fn kfd_gpu_node_count_without_a_topology_directory() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let missing = tmp.path().join("nodes");
        let device = tmp.path().join("kfd");
        assert_eq!(kfd_gpu_node_count_in(&missing, &device), Some(0));
        std::fs::write(&device, "").expect("plant device stand-in");
        assert_eq!(kfd_gpu_node_count_in(&missing, &device), None);
    }

    #[test]
    fn parses_engines_list() {
        let text = "\
Local model engines
  Built-in engines are included with rocm-cli.
* lemonade   default embedded Lemonade server with ROCm llama.cpp backend
    adapter: built-in
    runtime: not found
  vllm       Linux/WSL ROCm GPU serving engine through external vLLM
    adapter: built-in
    runtime: not found
  protocol: 0.1.0
";
        assert_eq!(parse_engines_list(text), vec!["lemonade", "vllm"]);
    }

    #[test]
    fn platform_slug_derivation() {
        assert_eq!(derive_platform_slug(false, None, "other", false), "mock");
        // gfx950 normalizes to a `-dcgpu` family like gfx94x does, but it is a
        // different part with its own lane and report column — it must not be
        // slugged as mi300x.
        //
        // Cover every form that reaches `platform_hardware_slug`, not just the
        // bare target the probe happens to emit today: the family label takes
        // `normalize_family`'s early `-dcgpu` return, while the suffixed form
        // depends on its `starts_with` — an `==` "tidy-up" there would silently
        // send a real gfx950 host back into the `mi300x` column.
        for (gfx_target, expected) in [
            ("gfx950", "mi350p"),
            ("gfx950-dcgpu", "mi350p"),
            ("gfx950:sramecc+:xnack-", "mi350p"),
            ("gfx942", "mi300x"),
            ("gfx94X-dcgpu", "mi300x"),
            // The consumer/workstation RDNA parts slug as themselves, and the
            // rad3 (R9700) and W7900 lanes both depend on that: their report
            // artifacts are keyed off the bare family in
            // `xtask::e2e_report::label_for_root_report`.
            //
            // Pinned because the fallthrough is the absence of a rule, which no
            // other assertion here would notice losing. `rocm_core`'s
            // similarly-named `normalize_therock_family` DOES fold these into
            // `gfx110X-all`/`gfx120X-all` for wheel selection; aligning the two
            // would send both lanes' artifacts to `e2e-unknown-report` with
            // every test still green.
            ("gfx1100", "gfx1100"),
            ("gfx1201", "gfx1201"),
        ] {
            assert_eq!(
                derive_platform_slug(true, Some(gfx_target), "linux", false),
                expected,
                "gfx target `{gfx_target}` must slug as `{expected}`"
            );
        }
        // Strix Halo: same gfx1151 silicon on both OSes → distinct slugs so the
        // report grid gets a column per platform, not a collision.
        assert_eq!(
            derive_platform_slug(true, Some("gfx1151"), "linux", false),
            "strix-halo-linux"
        );
        assert_eq!(
            derive_platform_slug(true, Some("gfx1151"), "windows", false),
            "strix-halo-windows"
        );
        // Hosted WSL has no GPU but must not collide with the ordinary mock
        // column. A future WSL GPU lane also remains distinct from native Linux.
        assert_eq!(derive_platform_slug(false, None, "linux", true), "wsl");
        assert_eq!(
            derive_platform_slug(true, Some("gfx1151"), "linux", true),
            "strix-halo-wsl"
        );
    }

    fn write_manifest(runtimes_dir: &std::path::Path, key: &str, version: &str) {
        write_manifest_with_channel(runtimes_dir, key, version, "release");
    }

    fn write_manifest_with_channel(
        runtimes_dir: &std::path::Path,
        key: &str,
        version: &str,
        channel: &str,
    ) {
        let registry = runtimes_dir.join("registry");
        std::fs::create_dir_all(&registry).expect("create registry");
        let install_root = runtimes_dir.join("wheel").join(key);
        std::fs::create_dir_all(&install_root).expect("create install root");
        std::fs::write(
            registry.join(format!("{key}.json")),
            serde_json::json!({
                "runtime_key": key,
                "version": version,
                "install_root": install_root,
                "channel": channel,
            })
            .to_string(),
        )
        .expect("write manifest");
    }

    /// The report must name the ROCm version the run actually served on. The
    /// pre-warm keeps a newer runtime beside the old one, so picking whichever
    /// manifest `read_dir` yielded first could attribute a run to the version it
    /// did NOT use — and read as fact.
    #[test]
    fn reports_the_active_runtimes_version_when_several_are_installed() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let dir = tmp.path();
        write_manifest(dir, "release-wheel-gfx94x-dcgpu-7-13-0", "7.13.0");
        write_manifest_with_channel(dir, "release-wheel-multi-arch-7-14-0", "7.14.0", "nightly");
        std::fs::write(
            dir.join("active.json"),
            r#"{"runtime_key": "release-wheel-multi-arch-7-14-0"}"#,
        )
        .expect("write marker");

        let runtime = active_runtime_install_root(dir).expect("a runtime is named");
        assert_eq!(runtime.version, "7.14.0");
        assert_eq!(runtime.channel.as_deref(), Some("nightly"));
        assert_eq!(
            runtime.root,
            dir.join("wheel").join("release-wheel-multi-arch-7-14-0")
        );
    }

    /// The matrix names the exact target and package source the run served on,
    /// read from the runtime's own record. A record that predates either field
    /// reports none: absent reads as unknown, a guess reads as fact.
    #[test]
    fn reports_the_active_runtimes_target_and_source_from_its_record() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let dir = tmp.path();
        let key = "nightly-wheel-multi-arch-7-14-0a20260601-0123456789abcdef";
        let registry = dir.join("registry");
        std::fs::create_dir_all(&registry).expect("create registry");
        let install_root = dir.join("wheel").join(key);
        std::fs::create_dir_all(&install_root).expect("create install root");
        std::fs::write(
            registry.join(format!("{key}.json")),
            serde_json::json!({
                "runtime_key": key,
                "version": "7.14.0a20260601",
                "install_root": install_root,
                "channel": "nightly",
                "index_url": "https://rocm.nightlies.amd.com/whl-multi-arch",
                "source_layout_generation": "multi-arch-v2",
                "wheel_composition": {
                    "source_layout_generation": "multi-arch-v2",
                    "package_specs": [],
                    "rocm_sdk_target": "gfx1100"
                },
            })
            .to_string(),
        )
        .expect("write manifest");

        let runtime = active_runtime_install_root(dir).expect("one runtime");
        assert_eq!(runtime.gfx_target.as_deref(), Some("gfx1100"));
        assert_eq!(
            runtime.source.as_deref(),
            Some("https://rocm.nightlies.amd.com/whl-multi-arch (multi-arch-v2)")
        );

        let legacy_dir = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        write_manifest(
            legacy_dir.path(),
            "release-wheel-gfx94x-dcgpu-7-13-0",
            "7.13.0",
        );
        let legacy = active_runtime_install_root(legacy_dir.path()).expect("one runtime");
        assert_eq!(legacy.gfx_target, None);
        assert_eq!(legacy.source, None);
    }

    /// A runtime installed with a family label records no `rocm_sdk_target`; the
    /// target is the `device-<target>` extra in its package specs, as the CLI's
    /// `wheel_composition_device_target` reads it.
    #[test]
    fn gfx_target_falls_back_to_the_device_extra_in_package_specs() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let dir = tmp.path();
        let key = "release-wheel-gfx110x-all-7-14-0";
        let registry = dir.join("registry");
        std::fs::create_dir_all(&registry).expect("create registry");
        let install_root = dir.join("wheel").join(key);
        std::fs::create_dir_all(&install_root).expect("create install root");
        std::fs::write(
            registry.join(format!("{key}.json")),
            serde_json::json!({
                "runtime_key": key,
                "version": "7.14.0",
                "install_root": install_root,
                "wheel_composition": {
                    "package_specs": ["rocm[libraries,device-gfx1100]==7.14.0"],
                },
            })
            .to_string(),
        )
        .expect("write manifest");

        let runtime = active_runtime_install_root(dir).expect("one runtime");
        assert_eq!(runtime.gfx_target.as_deref(), Some("gfx1100"));
    }

    /// A manifest older than the top-level `source_layout_generation` carries it
    /// on its wheel composition; the source still names the generation, as the
    /// CLI's `manifest_source_layout` does.
    #[test]
    fn source_generation_falls_back_to_the_wheel_composition() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let dir = tmp.path();
        let key = "release-wheel-multi-arch-7-14-0";
        let registry = dir.join("registry");
        std::fs::create_dir_all(&registry).expect("create registry");
        let install_root = dir.join("wheel").join(key);
        std::fs::create_dir_all(&install_root).expect("create install root");
        std::fs::write(
            registry.join(format!("{key}.json")),
            serde_json::json!({
                "runtime_key": key,
                "version": "7.14.0",
                "install_root": install_root,
                "index_url": "https://example.test/whl",
                "wheel_composition": { "source_layout_generation": "multi-arch-v2" },
            })
            .to_string(),
        )
        .expect("write manifest");

        let runtime = active_runtime_install_root(dir).expect("one runtime");
        assert_eq!(
            runtime.source.as_deref(),
            Some("https://example.test/whl (multi-arch-v2)")
        );
    }

    /// Several runtimes and no marker: report nothing rather than guess. An
    /// absent version reads as unknown; a wrong one reads as fact.
    #[test]
    fn reports_no_version_when_the_tree_names_no_runtime() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let dir = tmp.path();
        write_manifest(dir, "release-wheel-gfx94x-dcgpu-7-13-0", "7.13.0");
        write_manifest(dir, "release-wheel-multi-arch-7-14-0", "7.14.0");

        assert!(active_runtime_install_root(dir).is_none());
    }

    /// The answer the scenarios rely on wherever they normally run: a Linux temp
    /// dir keeps case twins apart. Native Windows temp dirs fold case, so this
    /// has no premise there.
    #[test]
    #[cfg_attr(
        not(target_os = "linux"),
        ignore = "needs a case-sensitive temp dir, which only Linux provides by default"
    )]
    fn case_probe_reports_a_case_sensitive_temp_dir() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        assert!(probe_case_sensitive_fs(tmp.path()));
        // Both twins were written as separate files, which is the exact premise
        // the gated scenario needs.
        let entries = std::fs::read_dir(tmp.path().join("case-probe"))
            .expect("probe dir")
            .count();
        assert_eq!(entries, 2);
    }

    /// A probe that cannot write has not shown the premise holds, so the gate
    /// must skip rather than let the scenario fail on a fixture it never had.
    #[test]
    fn case_probe_answers_false_when_it_cannot_write() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let not_a_dir = tmp.path().join("plain-file");
        std::fs::write(&not_a_dir, "").expect("write file");
        assert!(!probe_case_sensitive_fs(&not_a_dir));
    }

    /// The value half of the `@requires-oom-fault-injection` contract.
    ///
    /// `expectation.rs`'s `requires_oom_fault_injection_runs_only_when_the_hook_is_built_in`
    /// builds `HostCapability { oom_fault_injection: .. }` by hand and so never
    /// reaches this comparison; without this test, editing the literal on one
    /// side of the producer/consumer pair would make the scenarios tagged
    /// `@requires-oom-fault-injection` a permanent skip with nothing red. The
    /// `"1"` asserted here is the same literal `xtask::e2e`'s `command.env(OOM_FAULT_INJECTION_ENV, "1")` writes, pinned
    /// by `release_build_resolves_and_exports_both_cli_binaries` on that side.
    #[test]
    fn only_the_exact_value_the_producer_writes_arms_the_hook() {
        use std::ffi::OsStr;
        assert!(oom_fault_injection_from_env(Some(OsStr::new("1"))));
        // Everything else means "no hook". `"true"` and `"0"` in particular: a
        // one-sided edit to either literal must turn the tag off loudly here,
        // not silently on every lane.
        assert!(!oom_fault_injection_from_env(None));
        assert!(!oom_fault_injection_from_env(Some(OsStr::new(""))));
        assert!(!oom_fault_injection_from_env(Some(OsStr::new("0"))));
        assert!(!oom_fault_injection_from_env(Some(OsStr::new("true"))));
        assert!(!oom_fault_injection_from_env(Some(OsStr::new(" 1"))));
    }

    /// A probe that cannot even make its directory has not shown the premise
    /// holds, so the gate must skip rather than let the scenario fail.
    #[test]
    fn permission_probe_answers_false_when_it_cannot_write() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let not_a_dir = tmp.path().join("plain-file");
        std::fs::write(&not_a_dir, "").expect("write file");
        assert!(!probe_dir_permissions_bind(&not_a_dir));
    }

    /// The probe's directory is read-only while it probes; it must be given
    /// back, or the temp root it lives in could not be removed.
    #[cfg(unix)]
    #[test]
    fn permission_probe_leaves_its_directory_removable() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        probe_dir_permissions_bind(tmp.path());
        let mode = std::fs::metadata(tmp.path().join("permission-probe"))
            .expect("probe dir")
            .permissions()
            .mode();
        assert_eq!(mode & 0o200, 0o200, "owner write bit was not restored");
    }

    /// The answer the gated scenario relies on: where the suite runs as an
    /// ordinary user, a read-only directory refuses new files. Skipped as root,
    /// for whom the probe is rightly `false`.
    #[cfg(unix)]
    #[test]
    fn permission_probe_agrees_with_a_direct_check() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        let direct = tmp.path().join("direct");
        std::fs::create_dir(&direct).expect("create dir");
        std::fs::set_permissions(&direct, std::fs::Permissions::from_mode(0o555))
            .expect("make read-only");
        let refused = std::fs::File::create(direct.join("file")).is_err();
        std::fs::set_permissions(&direct, std::fs::Permissions::from_mode(0o755)).expect("restore");
        assert_eq!(probe_dir_permissions_bind(tmp.path()), refused);
    }

    /// An exit status that reports failure with code 1, built the way each
    /// platform encodes it, so the non-zero-exit row runs on both CI gates.
    fn failed_status() -> std::process::ExitStatus {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            // A wait status: the exit code sits in the second byte.
            std::process::ExitStatus::from_raw(1 << 8)
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(1)
        }
    }

    fn succeeded_status() -> std::process::ExitStatus {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(0)
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::ExitStatusExt;
            std::process::ExitStatus::from_raw(0)
        }
    }

    fn output(
        status: std::process::ExitStatus,
        stdout: &str,
        stderr: &str,
    ) -> std::process::Output {
        std::process::Output {
            status,
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
        }
    }

    /// The regression: a probe that exits non-zero is an error even when it
    /// printed something, rather than stdout parsed as a GPU-less host.
    #[test]
    fn a_probe_that_exits_non_zero_is_an_error_with_its_stderr_tail() {
        let result = classify_probe_output(
            "rocm examine",
            Ok(output(
                failed_status(),
                "rocm examine\n  os: linux\n",
                "warning: early\nError: could not read the host\n",
            )),
        );
        let Err(error @ ProbeError::Exit { .. }) = result else {
            panic!("a non-zero exit must be ProbeError::Exit, got {result:?}");
        };
        assert_eq!(
            error.to_string(),
            format!(
                "`rocm examine` exited with {}\n--- stderr (last lines) ---\n\
                 warning: early\nError: could not read the host",
                failed_status()
            )
        );
    }

    #[test]
    fn the_stderr_tail_keeps_only_the_last_lines() {
        let stderr = (1..=30)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let Err(ProbeError::Exit { stderr_tail, .. }) =
            classify_probe_output("rocm examine", Ok(output(failed_status(), "", &stderr)))
        else {
            panic!("a non-zero exit must be ProbeError::Exit");
        };
        let expected: Vec<String> = (11..=30).map(|i| format!("line {i}")).collect();
        assert_eq!(stderr_tail, expected.join("\n"));
    }

    #[test]
    fn a_probe_that_exits_zero_with_output_returns_its_stdout() {
        let stdout = "rocm examine\n  os: linux\n  detected_gfx_target: gfx1151\n";
        assert_eq!(
            classify_probe_output("rocm examine", Ok(output(succeeded_status(), stdout, "")))
                .expect("exit 0 with output is a reading"),
            stdout
        );
    }

    #[test]
    fn a_probe_that_exits_zero_with_no_output_is_an_error() {
        for stdout in ["", "  \n\n"] {
            let result =
                classify_probe_output("rocm examine", Ok(output(succeeded_status(), stdout, "")));
            let Err(error @ ProbeError::EmptyOutput { .. }) = result else {
                panic!("empty stdout {stdout:?} must be ProbeError::EmptyOutput, got {result:?}");
            };
            assert_eq!(
                error.to_string(),
                "`rocm examine` exited 0 but produced no output on stdout"
            );
        }
    }

    #[test]
    fn a_probe_whose_binary_does_not_exist_is_a_spawn_error_naming_it() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let missing = tmp.path().join("no-such-rocm");
        let result = run_probe_with(
            missing.as_os_str(),
            tmp.path(),
            &["examine"],
            DEFAULT_PROBE_TIMEOUT,
        );
        let Err(error @ ProbeError::Spawn { .. }) = result else {
            panic!("a missing binary must be ProbeError::Spawn, got {result:?}");
        };
        let ProbeError::Spawn { command, source } = &error else {
            unreachable!()
        };
        assert_eq!(command, &format!("{} examine", missing.display()));
        assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(
            error.to_string(),
            format!(
                "could not start `{} examine`: {source}. Set ROCM_CLI_BINARY to the rocm binary \
                 under test, or run the suite through `cargo xtask e2e`, which builds it and \
                 sets ROCM_CLI_BINARY",
                missing.display()
            )
        );
    }

    const GPU_EXAMINE: &str = "rocm examine\n  os: linux\n  detected_gfx_target: gfx1151\n  wsl: false\n  driver_status: ok\n";

    /// A failed probe records why, and leaves the struct at the no-GPU values
    /// so no caller panics.
    #[test]
    fn a_failed_examine_records_the_error_and_falls_back_to_no_gpu() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let cap = capability_from_probes(
            Err(ProbeError::EmptyOutput {
                command: "rocm examine".to_owned(),
            }),
            Ok("lemonade\n".to_owned()),
            tmp.path(),
        );
        assert_eq!(
            cap.probe_error.as_deref(),
            Some("`rocm examine` exited 0 but produced no output on stdout")
        );
        assert!(!cap.has_amd_gpu);
        assert_eq!(cap.gfx_target, None);
        assert_eq!(cap.platform_slug, "mock");
    }

    /// The `engines list fails, examine OK` row: the GPU facts were read, but
    /// the probe still failed, so the run must not proceed on them.
    #[test]
    fn a_failed_engines_list_is_recorded_even_when_examine_succeeded() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let cap = capability_from_probes(
            Ok(GPU_EXAMINE.to_owned()),
            Err(ProbeError::Exit {
                command: "rocm engines list".to_owned(),
                status: failed_status(),
                stderr_tail: "boom".to_owned(),
            }),
            tmp.path(),
        );
        assert_eq!(
            cap.probe_error,
            Some(format!(
                "`rocm engines list` exited with {}\n--- stderr (last lines) ---\nboom",
                failed_status()
            ))
        );
        assert!(cap.available_engines.is_empty());
    }

    #[test]
    fn the_first_failure_is_the_one_recorded() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let cap = capability_from_probes(
            Err(ProbeError::EmptyOutput {
                command: "rocm examine".to_owned(),
            }),
            Err(ProbeError::EmptyOutput {
                command: "rocm engines list".to_owned(),
            }),
            tmp.path(),
        );
        assert_eq!(
            cap.probe_error.as_deref(),
            Some("`rocm examine` exited 0 but produced no output on stdout")
        );
    }

    #[test]
    fn successful_probes_record_no_error_and_keep_the_driver_status() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let cap = capability_from_probes(
            Ok(GPU_EXAMINE.to_owned()),
            Ok("lemonade\nvllm\n".to_owned()),
            tmp.path(),
        );
        assert_eq!(cap.probe_error, None);
        assert_eq!(cap.gfx_target.as_deref(), Some("gfx1151"));
        assert_eq!(cap.driver_status, "ok");
        // `probe_error` is left out of platform.json when there is none.
        let json = serde_json::to_value(&cap).expect("serializes");
        assert!(json.get("probe_error").is_none(), "{json}");
    }

    #[test]
    fn the_probe_facts_summary_names_the_mask_in_force() {
        let cap = HostCapability {
            os_family: "linux".to_owned(),
            is_wsl: true,
            gfx_target: Some("gfx1151".to_owned()),
            has_amd_gpu: false,
            amd_gpu_count: Some(0),
            available_engines: vec![],
            effective_serve_engine: "lemonade".to_owned(),
            platform_slug: "mock".to_owned(),
            oom_fault_injection: false,
            case_sensitive_fs: true,
            dir_permissions_bind: true,
            driver_status: "wsl_rocdxg_missing".to_owned(),
            probe_error: None,
            engine_not_applicable: None,
        };
        let base = "detected_gfx_target=gfx1151, wsl=true, driver_status=wsl_rocdxg_missing";
        assert_eq!(
            probe_facts_summary_with_mask(&cap, None, None),
            format!("{base}, no visibility mask")
        );
        assert_eq!(
            probe_facts_summary_with_mask(
                &cap,
                Some(std::ffi::OsStr::new("")),
                Some(std::ffi::OsStr::new("0"))
            ),
            format!("{base}, HIP_VISIBLE_DEVICES=\"\"")
        );
        assert_eq!(
            probe_facts_summary_with_mask(&cap, None, Some(std::ffi::OsStr::new("1"))),
            format!("{base}, ROCR_VISIBLE_DEVICES=\"1\"")
        );
        let none = HostCapability {
            gfx_target: None,
            is_wsl: false,
            driver_status: String::new(),
            ..cap
        };
        assert_eq!(
            probe_facts_summary_with_mask(&none, None, None),
            "detected_gfx_target=<none>, wsl=false, driver_status=<none>, no visibility mask"
        );
    }

    /// A shell command line, run as `(binary, args)` on each CI gate.
    fn shell_line(line: &str) -> (std::ffi::OsString, Vec<String>) {
        #[cfg(unix)]
        {
            ("sh".into(), vec!["-c".to_owned(), line.to_owned()])
        }
        #[cfg(windows)]
        {
            ("cmd".into(), vec!["/C".to_owned(), line.to_owned()])
        }
    }

    fn arg_refs(args: &[String]) -> Vec<&str> {
        args.iter().map(String::as_str).collect()
    }

    /// Prints `done` after about two seconds.
    fn two_second_command() -> (std::ffi::OsString, Vec<String>) {
        #[cfg(unix)]
        {
            shell_line("sleep 2; echo done")
        }
        #[cfg(windows)]
        {
            shell_line("ping -n 3 127.0.0.1 >nul & echo done")
        }
    }

    /// The env lookup `run_probe` would get, with only the given variables set.
    fn env_of(
        vars: Vec<(&'static str, std::ffi::OsString)>,
    ) -> impl Fn(&str) -> Option<std::ffi::OsString> {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.clone())
        }
    }

    /// `E2E_PROBE_TIMEOUT_SECS` reaches the probe through the same lookup
    /// `run_probe` uses (no process-wide variable), and the Timeout message's
    /// advice holds: the same command that timed out at 1 second completes when
    /// the variable allows it longer.
    #[test]
    fn the_probe_timeout_variable_sets_the_deadline_and_raising_it_clears_the_timeout() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let (binary, args) = two_second_command();
        let command = format!("{} {}", binary.to_string_lossy(), args.join(" "));

        let short = run_probe_using(
            tmp.path(),
            &arg_refs(&args),
            env_of(vec![
                ("ROCM_CLI_BINARY", binary.clone()),
                (PROBE_TIMEOUT_ENV, "1".into()),
            ]),
        );
        let Err(error @ ProbeError::Timeout { .. }) = short else {
            panic!("a 1 s deadline on a 2 s command must time out, got {short:?}");
        };
        let ProbeError::Timeout { after, .. } = &error else {
            unreachable!()
        };
        assert_eq!(*after, std::time::Duration::from_secs(1));
        assert_eq!(
            error.to_string(),
            format!(
                "`{command}` was still running after 1s, so it was killed; set \
                 E2E_PROBE_TIMEOUT_SECS to allow it longer\n--- stderr (last lines): (empty) ---"
            )
        );

        // Following that advice clears the condition.
        let longer = run_probe_using(
            tmp.path(),
            &arg_refs(&args),
            env_of(vec![
                ("ROCM_CLI_BINARY", binary),
                (PROBE_TIMEOUT_ENV, "5".into()),
            ]),
        )
        .expect("with 5 s allowed, the 2 s command completes");
        assert_eq!(longer.trim(), "done");
    }

    /// The regression: a probe that never finishes must become an error at its
    /// deadline, carrying what it had written to stderr, and be killed AND
    /// reaped. A zombie still answers `kill -0`, so a failing `kill -0` shows
    /// the child was reaped, not merely signalled.
    #[cfg(unix)]
    #[test]
    fn a_probe_still_running_at_its_deadline_is_killed_reaped_and_keeps_its_stderr() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let pid_file = tmp.path().join("pid");
        let script = format!(
            "echo $$ > '{}'; echo early-err >&2; exec sleep 30",
            pid_file.display()
        );
        let started = std::time::Instant::now();
        let result = run_probe_bounded(
            std::ffi::OsStr::new("sh"),
            tmp.path(),
            &["-c", &script],
            std::time::Duration::from_secs(3),
            std::time::Duration::from_secs(2),
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "returned after {:?}: it waited for the child instead of killing it",
            started.elapsed()
        );
        let Err(ProbeError::Timeout { stderr_tail, .. }) = &result else {
            panic!("a probe past its deadline must be ProbeError::Timeout, got {result:?}");
        };
        assert_eq!(stderr_tail, "early-err");
        // The shell creates the file and then writes the pid; give a loaded
        // runner a moment to finish the write rather than read it half-done.
        let mut pid = String::new();
        for _ in 0..100 {
            pid = std::fs::read_to_string(&pid_file).unwrap_or_default();
            if !pid.trim().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            !pid.trim().is_empty(),
            "the child wrote its pid before the deadline"
        );
        let still_there = std::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .stderr(std::process::Stdio::null())
            .status()
            .expect("kill runs")
            .success();
        assert!(
            !still_there,
            "child {} was left running or unreaped",
            pid.trim()
        );
    }

    /// Windows half of the test above: the deadline and the stderr kept from
    /// before it. `cmd` is killed but the `ping` it started holds the pipe, so
    /// the bytes reach the caller only through the shared buffer. The reaping
    /// check needs `kill -0` and runs on Unix only.
    #[cfg(windows)]
    #[test]
    fn a_probe_still_running_at_its_deadline_is_reported_with_its_stderr() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let (binary, args) = shell_line("echo early-err 1>&2 & ping -n 10 127.0.0.1 >nul");
        let started = std::time::Instant::now();
        let result = run_probe_bounded(
            &binary,
            tmp.path(),
            &arg_refs(&args),
            std::time::Duration::from_secs(1),
            std::time::Duration::from_secs(1),
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        let Err(ProbeError::Timeout { stderr_tail, .. }) = &result else {
            panic!("a probe past its deadline must be ProbeError::Timeout, got {result:?}");
        };
        assert_eq!(stderr_tail.trim(), "early-err");
    }

    /// Stderr written after the kill still reaches the caller: the drain runs
    /// after a timeout too. A grandchild holding only stderr (its stdout goes
    /// to `/dev/null`) writes `late` half a second after the 1 s deadline
    /// killed its parent. Stdout is closed by then, so only the wait on stderr
    /// can collect it; the 10 s grace leaves time for that.
    #[cfg(unix)]
    #[test]
    fn stderr_written_after_the_kill_is_drained_into_the_timeout() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let result = run_probe_bounded(
            std::ffi::OsStr::new("sh"),
            tmp.path(),
            &[
                "-c",
                "(sleep 1.5; echo late >&2) >/dev/null & exec sleep 30",
            ],
            std::time::Duration::from_secs(1),
            std::time::Duration::from_secs(10),
        );
        let Err(ProbeError::Timeout { stderr_tail, .. }) = &result else {
            panic!("a probe past its deadline must be ProbeError::Timeout, got {result:?}");
        };
        assert_eq!(stderr_tail, "late");
    }

    /// A child that reads stdin gets EOF at once rather than blocking until the
    /// deadline: `output_within` replaces whatever stdin the command carried
    /// with an empty one. The command is handed a pipe whose write end this
    /// test holds open, so only that replacement lets the read finish (the
    /// same arrangement as `a_child_that_reads_stdin_is_given_an_empty_one` in
    /// rocm-core's `process/bounded.rs`).
    ///
    /// Like that sibling, it catches a missing stdin setting but does not pin
    /// `null` against `inherit`: an `inherit` mutant passes whenever the test
    /// process's own stdin is already at EOF.
    #[test]
    fn a_probe_that_reads_stdin_is_given_an_empty_one() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        #[cfg(unix)]
        let mut command = {
            let mut command = std::process::Command::new("sh");
            command.args(["-c", "read line || echo stdin-eof"]);
            command
        };
        #[cfg(windows)]
        let mut command = {
            // `set /p` leaves the variable as it was when its read hits EOF.
            let script = tmp.path().join("stdin.bat");
            std::fs::write(
                &script,
                "@echo off\r\nset \"LINE=stdin-eof\"\r\nset /p LINE=\r\necho %LINE%\r\n",
            )
            .expect("write script");
            let mut command = std::process::Command::new("cmd");
            command.arg("/C").arg(&script);
            command
        };
        let (stdin_reader, stdin_writer) = std::io::pipe().expect("stdin pipe");
        command.stdin(stdin_reader);

        let started = std::time::Instant::now();
        let finished = output_within(
            command,
            std::time::Duration::from_secs(5),
            std::time::Duration::from_secs(2),
        )
        .expect("spawns");
        let elapsed = started.elapsed();
        // Dropped only now: closing the write end earlier would give the child
        // EOF whatever stdin `output_within` set.
        drop(stdin_writer);
        drop(tmp);

        let Finished::Exited { output, .. } = finished else {
            panic!("a child given an empty stdin must exit, not time out: {finished:?}");
        };
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "stdin-eof");
        assert!(
            elapsed < std::time::Duration::from_secs(3),
            "the read must hit EOF at once, but took {elapsed:?}"
        );
    }

    /// A probe that exited 0 while a process it started still holds its
    /// stdout is reported as such, not as "produced no output". Unix only: it
    /// needs a background process that inherits the pipe, which `sh` gives
    /// reliably; the classification itself is tested on both gates below.
    #[cfg(unix)]
    #[test]
    fn a_probe_whose_output_stays_open_is_reported_as_that_not_as_no_output() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let result = run_probe_bounded(
            std::ffi::OsStr::new("sh"),
            tmp.path(),
            &["-c", "echo real-output; echo warn >&2; sleep 3 &"],
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(300),
        );
        let Err(error @ ProbeError::OutputNotClosed { .. }) = &result else {
            panic!("an output left open must be ProbeError::OutputNotClosed, got {result:?}");
        };
        assert_eq!(
            error.to_string(),
            "`sh -c echo real-output; echo warn >&2; sleep 3 &` exited 0, but its stdout was \
             still open 300ms later (a process it started may be holding it), so what it \
             printed cannot be read in full\n--- stderr (last lines) ---\nwarn"
        );
    }

    /// Only stdout carries the reading: a process that keeps just stderr open
    /// does not fail the probe. Unix only, like the test above.
    #[cfg(unix)]
    #[test]
    fn a_probe_whose_stderr_alone_stays_open_still_returns_its_stdout() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let result = run_probe_bounded(
            std::ffi::OsStr::new("sh"),
            tmp.path(),
            &["-c", "echo real-output; sleep 3 >/dev/null &"],
            std::time::Duration::from_secs(10),
            std::time::Duration::from_millis(300),
        );
        assert_eq!(
            result.expect("stdout closed, so a reading").trim(),
            "real-output"
        );
    }

    #[test]
    fn an_undrained_exit_is_classified_by_its_status() {
        let grace = std::time::Duration::from_secs(5);
        let undrained = |status| {
            Ok(Finished::Exited {
                output: output(status, "partial", "err"),
                stdout_drained: false,
            })
        };
        let ok = classify_finished("rocm examine", undrained(succeeded_status()), grace, grace);
        assert!(
            matches!(&ok, Err(ProbeError::OutputNotClosed { stderr_tail, .. }) if stderr_tail == "err"),
            "{ok:?}"
        );
        // A non-zero exit is reported as one, with what stderr had by then.
        let failed = classify_finished("rocm examine", undrained(failed_status()), grace, grace);
        assert!(
            matches!(&failed, Err(ProbeError::Exit { stderr_tail, .. }) if stderr_tail == "err"),
            "{failed:?}"
        );
        // A drained exit is classified as before.
        let drained = classify_finished(
            "rocm examine",
            Ok(Finished::Exited {
                output: output(succeeded_status(), "rocm examine\n", "partial err"),
                stdout_drained: true,
            }),
            grace,
            grace,
        );
        // Stdout closed but stderr may not have: the reading is used.
        assert_eq!(drained.expect("a reading"), "rocm examine\n");
        let wait_failed = classify_finished(
            "rocm examine",
            Ok(Finished::WaitFailed(std::io::Error::other("no child"))),
            grace,
            grace,
        );
        let Err(error @ ProbeError::Wait { .. }) = &wait_failed else {
            panic!("a failed wait must be ProbeError::Wait, got {wait_failed:?}");
        };
        assert_eq!(
            error.to_string(),
            "`rocm examine` was started, but waiting for it to exit failed: no child"
        );
        let timed_out = classify_finished(
            "rocm examine",
            Ok(Finished::TimedOut {
                stderr: b"a\nb\n".to_vec(),
            }),
            grace,
            grace,
        );
        assert!(
            matches!(&timed_out, Err(ProbeError::Timeout { stderr_tail, after, .. })
                if stderr_tail == "a\nb" && *after == grace),
            "{timed_out:?}"
        );
    }

    #[test]
    fn a_probe_that_finishes_in_time_returns_its_stdout() {
        let tmp = tempfile::TempDir::with_prefix("rocm-e2e-probe-test-").expect("temp dir");
        let (binary, args) = shell_line("echo probe-ok");
        let stdout = run_probe_with(&binary, tmp.path(), &arg_refs(&args), DEFAULT_PROBE_TIMEOUT)
            .expect("a quick command is a reading");
        assert_eq!(stdout.trim(), "probe-ok");
        // A deadline too far off to add to the current time must not panic.
        let stdout = run_probe_with(
            &binary,
            tmp.path(),
            &arg_refs(&args),
            std::time::Duration::MAX,
        )
        .expect("an unbounded deadline still reads");
        assert_eq!(stdout.trim(), "probe-ok");
    }

    #[test]
    fn the_probe_deadline_reads_whole_positive_seconds_else_the_default() {
        assert_eq!(probe_timeout_from_env(None), DEFAULT_PROBE_TIMEOUT);
        assert_eq!(DEFAULT_PROBE_TIMEOUT.as_secs(), 120);
        for value in ["5", " 5 ", "5\n"] {
            assert_eq!(
                probe_timeout_from_env(Some(std::ffi::OsStr::new(value))),
                std::time::Duration::from_secs(5),
                "{value:?}"
            );
        }
        // No upper bound: a huge value is honoured, and `output_within`'s
        // `checked_add` keeps it from overflowing (see the `Duration::MAX` run
        // in `a_probe_that_finishes_in_time_returns_its_stdout`).
        for secs in [86_401, u64::MAX] {
            assert_eq!(
                probe_timeout_from_env(Some(std::ffi::OsStr::new(&secs.to_string()))),
                std::time::Duration::from_secs(secs)
            );
        }
        for value in ["", "0", "-3", "1.5", "soon", "18446744073709551616"] {
            assert_eq!(
                probe_timeout_from_env(Some(std::ffi::OsStr::new(value))),
                DEFAULT_PROBE_TIMEOUT,
                "{value:?}"
            );
        }
    }

    #[test]
    fn the_prewarms_engine_marker_is_read_as_the_reason() {
        let tmp = tempfile::TempDir::with_prefix("capability-").expect("temp dir");
        assert_eq!(engine_not_applicable_reason(Some(tmp.path())), None);
        assert_eq!(engine_not_applicable_reason(None), None);

        let marker = tmp.path().join(ENGINE_NOT_APPLICABLE_MARKER);
        std::fs::write(&marker, "  \n").expect("write marker");
        assert_eq!(
            engine_not_applicable_reason(Some(tmp.path())),
            None,
            "an empty file records no reason"
        );

        std::fs::write(&marker, "vllm has no build for this SDK\n").expect("write marker");
        assert_eq!(
            engine_not_applicable_reason(Some(tmp.path())).as_deref(),
            Some("vllm has no build for this SDK")
        );
    }
}
