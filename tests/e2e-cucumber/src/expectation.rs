// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Per-(scenario × host) expectation resolution.
//!
//! Replaces the old global `@expected-failure` / `E2E_EXPECT_FAILURES` model.
//! Each scenario resolves — from its tags + the host [`capability`](crate::capability)
//! probe + the `expectations.toml` xfail matrix — to exactly one of:
//! expected-pass, expected-fail (xfail), or not-applicable (skip).
//!
//! Skip is for "this behaviour can't exist here" (a required engine can't start
//! on this host); xfail is for a declared known bug that reproduces here.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::capability::{HostCapability, docker_available};

/// Tag prefixes in their normalized bare form. cucumber-rs currently supplies
/// scenario tags with a leading `@`; [`ScenarioDecl::from_tags`] accepts either
/// shape so direct unit fixtures and runtime parser output cannot drift.
const ID_PREFIX: &str = "id:";
const REQUIRES_ENGINE_PREFIX: &str = "requires-engine:";
const REQUIRES_OS_PREFIX: &str = "requires-os:";
const REQUIRES_DOCKER_TAG: &str = "requires-docker";
const REQUIRES_GPU_TAG: &str = "requires-gpu";
const REQUIRES_REAL_GPU_TAG: &str = "requires-real-gpu";
const REQUIRES_GFX_TARGET_TAG: &str = "requires-gfx-target";
const REQUIRES_NO_GPU_TAG: &str = "requires-no-gpu";
const REQUIRES_BARE_METAL_TAG: &str = "requires-bare-metal";
const REQUIRES_WSL_TAG: &str = "requires-wsl";
const REQUIRES_OOM_FAULT_INJECTION_TAG: &str = "requires-oom-fault-injection";
const REQUIRES_CASE_SENSITIVE_FS_TAG: &str = "requires-case-sensitive-fs";
const REQUIRES_DIR_PERMISSIONS_TAG: &str = "requires-dir-permissions";
const SERVE_TIMEOUT_PREFIX: &str = "serve-timeout:";
const NIGHTLY_TAG: &str = "nightly";
const LIFECYCLE_TAG: &str = "lifecycle";
const MERGE_QUEUE_TAG: &str = "merge-queue";

// `@serial` deliberately has no entry here, and `from_tags` below silently
// ignores it like any other unrecognized tag: it isn't an expectation-
// resolution concern, it's a cucumber-rs *runner* concern, consumed directly
// by its default `Runner::Basic::which_scenario` (unmodified by this crate) to
// force a scenario to run without any concurrent sibling. A feature file's
// `@serial` tag works whether or not it's listed here.

/// The resolved expectation for one scenario on one host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expectation {
    /// Must pass; a failure is a real regression.
    ExpectPass,
    /// Declared known bug that reproduces on this host; failing is the expected
    /// outcome. A deterministic pass is a stale XPASS; a `flaky` expectation
    /// tolerates either result while the intermittent bug remains open.
    ExpectXfail {
        bug: String,
        reason: String,
        flaky: bool,
    },
    /// Not applicable on this host (e.g. required engine can't start); skipped.
    Skip { reason: String },
}

/// Which hardware a run exercises — the `E2E_HARDWARE` switch.
///
/// `simulated` (the default) is the per-PR shape: a scenario that needs a GPU
/// describes the host it wants itself, by planting a simulated one, and steps
/// that would otherwise reach the runner's GPU (a real serve, a real SDK
/// install) take their GPU-less path, so a GPU box runs what a GitHub-hosted
/// runner runs. The hardware probes a simulated machine does not replace are
/// listed under "Simulated and real GPU hardware" in
/// `tests/e2e-cucumber/README.md`. Scenarios whose premise cannot be simulated
/// — a model generating tokens on a device, a runtime really installed for it —
/// are tagged `@requires-real-gpu` and only run when a lane on real hardware
/// opts in with `E2E_HARDWARE=real`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HardwareMode {
    #[default]
    Simulated,
    Real,
}

impl HardwareMode {
    /// The environment variable a lane sets to choose the mode.
    pub const ENV: &'static str = "E2E_HARDWARE";

    /// Parse the variable's value; unset or empty means simulated.
    ///
    /// Anything else is an error rather than a fallback: a lane that misspells
    /// `real` would otherwise skip every real-GPU scenario and still go green.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("" | "simulated") => Ok(Self::Simulated),
            Some("real") => Ok(Self::Real),
            Some(other) => Err(format!(
                "{}={other:?} is not a hardware mode; use `simulated` or `real`",
                Self::ENV
            )),
        }
    }

    /// The mode this process runs in, read from [`HardwareMode::ENV`].
    ///
    /// # Panics
    ///
    /// On a value [`HardwareMode::parse`] rejects, including one that is not
    /// valid Unicode: a lane must never fall back to a mode it did not ask for.
    #[must_use]
    pub fn from_env() -> Self {
        let value = std::env::var_os(Self::ENV).map(|value| {
            value.into_string().unwrap_or_else(|raw| {
                panic!(
                    "{}={} is not a hardware mode; use `simulated` or `real`",
                    Self::ENV,
                    raw.display()
                )
            })
        });
        Self::parse(value.as_deref()).unwrap_or_else(|err| panic!("{err}"))
    }

    /// Stable lowercase name, as accepted by [`HardwareMode::parse`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simulated => "simulated",
            Self::Real => "real",
        }
    }
}

/// Whether `a model is served in the background` is backed by the mock server
/// rather than a real `rocm serve`.
///
/// It is in any run that is not on real hardware, and in a real one where
/// [`HostCapability::backs_background_model_with_mock`] holds (no usable GPU,
/// or the lane's engine not applicable). The step (`setup_background_model` in
/// tests/e2e/serving_steps.rs) and
/// [`Expectations::applicable_entries`] both ask this, so the xfail rows a
/// mock-backed scenario exempts are exactly the ones whose engine never runs.
#[must_use]
pub const fn background_model_is_mock(cap: &HostCapability, hardware: HardwareMode) -> bool {
    matches!(hardware, HardwareMode::Simulated) || cap.backs_background_model_with_mock()
}

/// Facts extracted from a scenario's tags.
#[derive(Debug, Clone)]
pub struct ScenarioDecl {
    pub id: Option<String>,
    pub requires_gpu: bool,
    /// `@requires-real-gpu`: the scenario needs a physical AMD GPU, not a
    /// simulated host — it serves a model on it, installs a runtime for it,
    /// inspects the real machine, or checks the simulation against the real
    /// kernel. Implies `@requires-gpu`, and additionally skips unless the
    /// run opted into real hardware with `E2E_HARDWARE=real` (see
    /// [`HardwareMode`]).
    pub requires_real_gpu: bool,
    /// `@requires-gfx-target`: the scenario needs a detected chip name but does
    /// not access the GPU. This permits resolver dry-runs on WSL before GPU
    /// passthrough is ready without weakening `@requires-gpu` serve scenarios.
    pub requires_gfx_target: bool,
    /// `@requires-no-gpu`: the scenario's premise is a host with NO usable AMD GPU
    /// (e.g. a GPU-required serve must fail fast). Skipped on any host that has a
    /// GPU — the inverse of `requires_gpu`. This is how the no-GPU fail-fast path
    /// gets live coverage: it runs on the GitHub-hosted mock job.
    pub requires_no_gpu: bool,
    /// `@requires-bare-metal`: the scenario's premise is a host running the
    /// in-tree amdgpu driver, so it does not hold under WSL2 — which uses
    /// `/dev/dxg` and the Windows host driver instead.
    ///
    /// Two things stop short there. `rocm diagnose` skips its *bare-metal*
    /// catalog *by design* rather than emitting Linux diagnoses that cannot
    /// apply, so a scenario needing one of those bare-metal matches has no
    /// premise. (Keyword-only checks explicitly registered for WSL — e.g. the
    /// vLLM startup-OOM entry — do run there; those belong under
    /// `@requires-os:linux`, not this tag.) And `examine`'s probe returns as
    /// soon as it recognises WSL2, before most of its steps run, so a scenario
    /// asserting anything those steps populate has none either.
    ///
    /// This is a SKIP and not an xfail row: the diagnose half is deliberate and
    /// separately unit-tested, and recording it as a known bug would tell every
    /// later reader the opposite. (How much the probe gives up on WSL2 is a
    /// separate question, and a separate ticket.)
    ///
    /// `@requires-os:linux` cannot express this — WSL2 reports an os_family of
    /// `linux`, so it matches.
    pub requires_bare_metal: bool,
    /// `@requires-wsl`: the exact inverse — the scenario's premise IS a WSL2
    /// host, so it is skipped on native Linux, native Windows and everything
    /// else. Same reason `@requires-os:linux` cannot stand in for it.
    pub requires_wsl: bool,
    /// `@requires-oom-fault-injection`: the scenario drives the test-only
    /// `e2e-oom-fault-injection` hook (armed by `ROCM_E2E_SIMULATE_OOM_LAUNCH`)
    /// to fabricate a GPU-less launch in one of the modes that hook offers — see
    /// `e2e_simulate_oom_launch` in `apps/rocm/src/service_launch/readiness.rs`
    /// for the set, which grows — so it can only run against a binary compiled
    /// with that feature. `xtask e2e` builds it in when it builds the
    /// binary itself (the GitHub-hosted mock lane), but the self-hosted lanes
    /// test a prebuilt shipping release binary that has the hook compiled out —
    /// there the real GPU-required serve pre-flight would run instead. Skipped
    /// when [`HostCapability::oom_fault_injection`] is false so those lanes do
    /// not report the missing hook as a regression.
    pub requires_oom_fault_injection: bool,
    /// `@requires-case-sensitive-fs`: the scenario's premise is two files whose
    /// names differ only in letter case (e.g. two runtime registry entries), so
    /// it is skipped where the scenarios' temp root folds case and the second
    /// write would land on the first file.
    ///
    /// `@requires-os:linux` cannot express this either: the isolated roots
    /// follow `$TMPDIR`, which on Linux — WSL2 included — can sit on a casefolded
    /// directory or a mounted Windows drive. The answer comes from the capability
    /// probe's `case_sensitive_fs`, measured on that same temp root.
    pub requires_case_sensitive_fs: bool,
    /// `@requires-dir-permissions`: the scenario's premise is a directory that
    /// refuses new files once its write bits are cleared, so it is skipped for a
    /// user those bits do not bind — root, which is what the self-hosted WSL2
    /// guest runs the suite as.
    ///
    /// `@requires-os:linux` cannot express this: root on Linux is still
    /// `linux`. The answer comes from the capability probe's
    /// `dir_permissions_bind`, measured under the same temp root.
    pub requires_dir_permissions: bool,
    /// Engine the scenario pins via `@requires-engine:<e>` (if any).
    pub requires_engine: Option<String>,
    /// OS the scenario requires via `@requires-os:<os>` (e.g. "linux"), if any —
    /// for scenarios whose premise is OS-specific (e.g. adopting a `/opt/rocm`
    /// install only exists on Linux). Runs everywhere when absent.
    pub requires_os: Option<String>,
    /// Serve-readiness timeout (seconds) declared via `@serve-timeout:<secs>`, for
    /// a *passing* scenario that legitimately needs longer than the default — e.g.
    /// a large model whose cold load exceeds the 600s default. Distinct from the
    /// xfail `serve_timeout_secs` in expectations.toml (which shortens a known-bug
    /// serve to fail fast); this lengthens a genuinely-slow expected-pass serve.
    pub serve_timeout_secs: Option<u64>,
    /// `@requires-docker`: the scenario's premise is a second machine, stood up
    /// as a container. `rocm remote` drives a real SSH connection to a real
    /// host, and no amount of local stubbing produces one — so the successful
    /// serve/status/attach/stop paths can only be exercised where a container
    /// runtime exists. Skipped elsewhere rather than silently uncovered.
    pub requires_docker: bool,
    /// `@nightly`: an expensive scenario (e.g. a large-model serve) that is skipped
    /// on ordinary per-PR / on-demand runs to keep them fast, and only runs when
    /// the nightly workflow opts in via `E2E_INCLUDE_NIGHTLY`.
    pub nightly: bool,
    /// `@lifecycle`: an expensive, OS-mutating release-lifecycle scenario
    /// (packaging, real installer, install/uninstall) that is skipped by default
    /// so the fast E2E suite stays fast, and only runs when the caller opts in via
    /// `E2E_INCLUDE_LIFECYCLE`. Runs explicitly in heavy CI and on demand.
    pub lifecycle: bool,
    /// `@merge-queue`: a heavy real-GPU serve that is redundant with a cheaper
    /// per-engine canary on the fast path, so it is skipped on ordinary per-PR /
    /// on-demand runs and only runs in the merge queue, which opts in via
    /// `E2E_MERGE_QUEUE`. Keeps the PR feedback loop short while still exercising
    /// the heavy serves before a change lands. Only the Windows Strix and WSL2
    /// lanes run in the merge queue; the Linux GPU lanes (the gfx942 queue lane,
    /// Strix Ubuntu) do not.
    pub merge_queue: bool,
}

impl ScenarioDecl {
    /// Whether the scenario needs a usable AMD GPU on this host:
    /// `@requires-gpu`, or `@requires-real-gpu`, which implies it. `resolve`
    /// asks this rather than reading `requires_gpu` alone, so a declaration
    /// built by hand with only `requires_real_gpu` set still skips on a host
    /// without a GPU instead of running there.
    #[must_use]
    pub const fn needs_gpu(&self) -> bool {
        self.requires_gpu || self.requires_real_gpu
    }

    /// Parse a scenario's declaration from its gherkin tags, accepting the
    /// leading `@` shape cucumber-rs supplies at runtime and bare unit fixtures.
    pub fn from_tags<S: AsRef<str>>(tags: &[S]) -> Self {
        let mut id = None;
        let mut requires_docker = false;
        let mut requires_gpu = false;
        let mut requires_real_gpu = false;
        let mut requires_gfx_target = false;
        let mut requires_no_gpu = false;
        let mut requires_bare_metal = false;
        let mut requires_wsl = false;
        let mut requires_oom_fault_injection = false;
        let mut requires_case_sensitive_fs = false;
        let mut requires_dir_permissions = false;
        let mut requires_engine = None;
        let mut requires_os = None;
        let mut serve_timeout_secs = None;
        let mut nightly = false;
        let mut lifecycle = false;
        let mut merge_queue = false;
        for tag in tags {
            let tag = tag
                .as_ref()
                .strip_prefix('@')
                .unwrap_or_else(|| tag.as_ref());
            if let Some(rest) = tag.strip_prefix(ID_PREFIX) {
                id = Some(rest.to_owned());
            } else if let Some(rest) = tag.strip_prefix(REQUIRES_ENGINE_PREFIX) {
                requires_engine = Some(rest.to_owned());
            } else if let Some(rest) = tag.strip_prefix(REQUIRES_OS_PREFIX) {
                requires_os = Some(rest.to_ascii_lowercase());
            } else if let Some(rest) = tag.strip_prefix(SERVE_TIMEOUT_PREFIX) {
                serve_timeout_secs = rest.parse::<u64>().ok();
            } else if tag == REQUIRES_DOCKER_TAG {
                requires_docker = true;
            } else if tag == REQUIRES_GPU_TAG {
                requires_gpu = true;
            } else if tag == REQUIRES_REAL_GPU_TAG {
                // Implies `@requires-gpu`, so every gate that applies to a GPU
                // scenario (usable device, startable engine) applies here too.
                requires_gpu = true;
                requires_real_gpu = true;
            } else if tag == REQUIRES_GFX_TARGET_TAG {
                requires_gfx_target = true;
            } else if tag == REQUIRES_NO_GPU_TAG {
                requires_no_gpu = true;
            } else if tag == REQUIRES_BARE_METAL_TAG {
                requires_bare_metal = true;
            } else if tag == REQUIRES_WSL_TAG {
                requires_wsl = true;
            } else if tag == REQUIRES_OOM_FAULT_INJECTION_TAG {
                requires_oom_fault_injection = true;
            } else if tag == REQUIRES_CASE_SENSITIVE_FS_TAG {
                requires_case_sensitive_fs = true;
            } else if tag == REQUIRES_DIR_PERMISSIONS_TAG {
                requires_dir_permissions = true;
            } else if tag == NIGHTLY_TAG {
                nightly = true;
            } else if tag == LIFECYCLE_TAG {
                lifecycle = true;
            } else if tag == MERGE_QUEUE_TAG {
                merge_queue = true;
            }
        }
        Self {
            id,
            requires_gpu,
            requires_real_gpu,
            requires_gfx_target,
            requires_no_gpu,
            requires_bare_metal,
            requires_wsl,
            requires_oom_fault_injection,
            requires_case_sensitive_fs,
            requires_dir_permissions,
            requires_engine,
            requires_os,
            serve_timeout_secs,
            requires_docker,
            nightly,
            lifecycle,
            merge_queue,
        }
    }

    /// Whether the scenario starts a model server, as opposed to only needing a
    /// GPU: one that pins an engine does, and an unpinned one does when its id
    /// says it serves, benchmarks or chats. By id because nothing else on a
    /// declaration says so; a GPU scenario outside those groups (examine,
    /// runtime, diagnose, ...) needs no serving engine and still runs.
    pub fn starts_a_model_server(&self) -> bool {
        self.requires_engine.is_some()
            || self.id.as_deref().is_some_and(|id| {
                ["serve-", "bench-", "chat-"]
                    .iter()
                    .any(|prefix| id.starts_with(prefix))
            })
    }

    /// The engine this scenario effectively serves with: an explicit
    /// `@requires-engine` pin, else the host's default serve engine. Mirrors the
    /// product precedence (explicit `--engine` first).
    pub fn effective_engine<'a>(&'a self, cap: &'a HostCapability) -> &'a str {
        self.requires_engine
            .as_deref()
            .unwrap_or(&cap.effective_serve_engine)
    }
}

/// One xfail condition: all present keys must match (AND).
///
/// `deny_unknown_fields`: every field is an optional `#[serde(default)]`, and
/// `matches` returns `true` when they are all `None` (an empty condition matches
/// unconditionally). Without this, a typo'd key (e.g. `engine` for
/// `effective_engine`) would parse to an all-`None` condition = an always-xfail
/// that silently masks real regressions on every platform. Reject unknown keys.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    #[serde(default)]
    pub effective_engine: Option<String>,
    #[serde(default)]
    pub os: Option<String>,
    #[serde(default)]
    pub therock_family: Option<String>,
    #[serde(default)]
    pub has_amd_gpu: Option<bool>,
    #[serde(default)]
    pub is_wsl: Option<bool>,
    /// The run's [`HardwareMode`]. A scenario that reaches the runner's GPU only
    /// in a `real` run — chat-06 and chat-07 serve a real model there and talk to
    /// the mock server otherwise — can only hit a real-serve bug in that mode, so
    /// its row says `hardware = "real"` and a simulated run on the same GPU box
    /// expects it to pass.
    #[serde(default)]
    pub hardware: Option<HardwareMode>,
}

impl Condition {
    /// Does this condition hold for the given host + resolved engine?
    fn matches(
        &self,
        cap: &HostCapability,
        effective_engine: &str,
        hardware: HardwareMode,
    ) -> bool {
        if let Some(mode) = self.hardware
            && mode != hardware
        {
            return false;
        }
        if let Some(e) = &self.effective_engine
            && !e.eq_ignore_ascii_case(effective_engine)
        {
            return false;
        }
        if let Some(os) = &self.os
            && !os.eq_ignore_ascii_case(&cap.os_family)
        {
            return false;
        }
        if let Some(fam) = &self.therock_family {
            let host_fam = cap.gfx_target.as_deref().unwrap_or("");
            if !glob_match(fam, host_fam) {
                return false;
            }
        }
        if let Some(has_gpu) = self.has_amd_gpu
            && has_gpu != cap.has_amd_gpu
        {
            return false;
        }
        if let Some(w) = self.is_wsl
            && w != cap.is_wsl
        {
            return false;
        }
        true
    }
}

/// One xfail matrix entry: a condition plus its bug/reason metadata.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XfailEntry {
    pub when: Condition,
    pub bug: String,
    pub reason: String,
    #[serde(default)]
    pub serve_timeout_secs: Option<u64>,
    /// Non-deterministic known bug: an XPASS is expected and non-fatal.
    #[serde(default)]
    pub flaky: bool,
}

/// The parsed `expectations.toml`: scenario-id → list of xfail conditions (OR).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct Expectations {
    by_id: BTreeMap<String, Vec<XfailEntry>>,
}

impl Expectations {
    /// Parse from TOML text. The file is a table of `id → [conditions]`.
    pub fn parse(toml_text: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(toml_text)
    }

    /// Entries declared for a scenario id (empty if none).
    pub fn entries_for(&self, id: &str) -> &[XfailEntry] {
        self.by_id.get(id).map_or(&[], Vec::as_slice)
    }

    /// Every scenario id this file declares a condition for.
    pub fn declared_ids(&self) -> impl Iterator<Item = &str> {
        self.by_id.keys().map(String::as_str)
    }

    /// The shortest `serve_timeout_secs` among the conditions matching this host
    /// for a scenario ([`Self::applicable_entries`]), if any. A known bug that
    /// manifests as a serve which never becomes ready should fail fast rather
    /// than burn the full cold-start window — so the harness applies this per
    /// scenario instead of the global default.
    pub fn serve_timeout_for(
        &self,
        decl: &ScenarioDecl,
        cap: &HostCapability,
        hardware: HardwareMode,
    ) -> Option<u64> {
        self.applicable_entries(decl, cap, hardware)
            .filter_map(|e| e.serve_timeout_secs)
            .min()
    }

    /// The serve-readiness window a scenario runs with on this host, as the
    /// harness's `before` hook hands it to the serve steps
    /// (`E2eWorld::serve_timeout_override`, read by `serve_and_wait`): the
    /// shortest matching xfail `serve_timeout_secs` wins, else the
    /// `@serve-timeout:<secs>` tag. A row means the serve is a known bug on this
    /// host, so it must fail fast even when the scenario carries a long tag for
    /// the hosts where it passes; the tag only lengthens an expected-pass serve.
    /// `None` for a scenario with no `@id:` tag or with neither, which keeps the
    /// step default.
    pub fn serve_timeout_override(
        &self,
        decl: &ScenarioDecl,
        cap: &HostCapability,
        hardware: HardwareMode,
    ) -> Option<u64> {
        decl.id.as_deref()?;
        self.serve_timeout_for(decl, cap, hardware)
            .or(decl.serve_timeout_secs)
    }

    /// Whether any row applies to this scenario on this host
    /// ([`Self::applicable_entries`]) — the scenario is a known bug here and
    /// failing is its expected outcome.
    ///
    /// This is the same test [`resolve`] applies in its xfail step, exposed on
    /// its own so a step can ask "is this run expected to fail?" without
    /// re-deriving applicability. Steps use it to spend effort where it changes
    /// a result: a serve backing an expect-pass scenario is worth relaunching
    /// after a stall, one backing a known bug is not.
    pub fn is_xfail(
        &self,
        decl: &ScenarioDecl,
        cap: &HostCapability,
        hardware: HardwareMode,
    ) -> bool {
        self.applicable_entries(decl, cap, hardware)
            .next()
            .is_some()
    }

    /// The xfail rows that apply to this scenario on this host, in file order:
    /// the rows declared for its `@id:` whose condition matches `cap`, the
    /// scenario's effective engine and the run's hardware mode, minus the rows a mock-backed scenario
    /// exempts.
    ///
    /// Where [`background_model_is_mock`] holds, a scenario that starts a model
    /// server without `requires-gpu` is served by a mock instead of the real
    /// engine (see `setup_background_model` in tests/e2e/serving_steps.rs), so a bug keyed on the real engine cannot
    /// manifest: the row would only turn into a stale XPASS. Only rows keyed on
    /// the engine (`effective_engine`) are dropped; a row on the host (`os`,
    /// `therock_family`, ...) still applies, and so does every row of a
    /// `requires-gpu` scenario or of one that starts no server.
    ///
    /// This is the one place that decides which rows apply. [`resolve`]'s xfail
    /// step, [`Self::is_xfail`] and [`Self::serve_timeout_for`] all read the
    /// matrix through it, so the outcome the scenario is expected to have, the
    /// retry budget its steps spend and the readiness window they wait cannot
    /// disagree about whether a row is in force. Empty for a scenario with no
    /// `@id:` tag.
    pub fn applicable_entries<'a>(
        &'a self,
        decl: &'a ScenarioDecl,
        cap: &'a HostCapability,
        hardware: HardwareMode,
    ) -> impl Iterator<Item = &'a XfailEntry> + 'a {
        let engine = decl.effective_engine(cap);
        let mock_backed = !decl.requires_gpu
            && decl.starts_a_model_server()
            && background_model_is_mock(cap, hardware);
        decl.id
            .as_deref()
            .into_iter()
            .flat_map(move |id| self.entries_for(id))
            .filter(move |e| !(mock_backed && e.when.effective_engine.is_some()))
            .filter(move |e| e.when.matches(cap, engine, hardware))
    }
}

/// Serializable outcome label for a resolved scenario (for `platform.json`).
impl Expectation {
    pub const fn label(&self) -> &'static str {
        match self {
            Self::ExpectPass => "pass",
            Self::ExpectXfail { .. } => "xfail",
            Self::Skip { .. } => "skip",
        }
    }
}

/// One scenario's resolution on this host, recorded for `platform.json`.
///
/// Lets the central report reconcile expected-vs-actual by id — including
/// scenarios that were skipped, which never appear in cucumber's `report.json`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ResolvedScenario {
    pub id: String,
    /// The `Feature:` this scenario belongs to. Recorded here because a SKIPPED
    /// scenario never reaches `report.json`, so the report has no other way to
    /// place it under its feature in the grouped grid.
    ///
    /// No `#[serde(default)]` here: this struct only derives `Serialize`, so a
    /// deserialization attribute would be dead. Backward compatibility for
    /// artifacts written before these fields existed lives entirely on the
    /// consuming side — `ManifestExpectation` in the `e2e-report` crate.
    pub feature: String,
    /// The scenario's own name (`<key>-<NN> - <description>`). Carries the
    /// per-feature index the report sorts rows by, and gives skipped scenarios a
    /// human label they'd otherwise lack.
    pub scenario: String,
    pub effective_engine: String,
    /// "pass" | "xfail" | "skip".
    pub expected: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bug: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flaky: bool,
}

impl ResolvedScenario {
    pub fn new(
        id: &str,
        feature: &str,
        scenario: &str,
        effective_engine: &str,
        expectation: &Expectation,
    ) -> Self {
        let (bug, reason, flaky) = match expectation {
            Expectation::ExpectXfail { bug, reason, flaky } => {
                (Some(bug.clone()), Some(reason.clone()), *flaky)
            }
            Expectation::Skip { reason } => (None, Some(reason.clone()), false),
            Expectation::ExpectPass => (None, None, false),
        };
        Self {
            id: id.to_owned(),
            feature: feature.to_owned(),
            scenario: scenario.to_owned(),
            effective_engine: effective_engine.to_owned(),
            expected: expectation.label().to_owned(),
            bug,
            reason,
            flaky,
        }
    }
}

/// The `platform.json` sidecar: probed capability + every scenario's resolution.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PlatformManifest<'a> {
    pub platform_slug: &'a str,
    pub capability: &'a HostCapability,
    /// Component versions (OS/ROCm/vLLM/lemonade) for the report heading.
    pub versions: crate::capability::PlatformVersions,
    /// Why the post-run lane check failed the run
    /// (`lane_verdict::post_run_verdict`), so the consolidated report shows the
    /// lane as failed even when every scenario it resolved was a skip. Left out
    /// when the check passed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lane_failure: Option<String>,
    pub expectations: Vec<ResolvedScenario>,
}

/// Which opt-in scenario sets a run includes.
///
/// A struct rather than a row of bools: they are all the same type, so a
/// mis-ordered argument silently changes which set runs and the compiler cannot
/// help. Naming them at the call site is what makes that visible.
///
/// Every field defaults to `false`, because each one guards a set that is
/// expensive, slow, or needs something the host may not have. A run opts in;
/// nothing opts in on its behalf.
///
/// - `nightly` — set by the nightly workflow (via `E2E_INCLUDE_NIGHTLY`).
///   Ordinary per-PR and on-demand runs leave it false so expensive `@nightly`
///   scenarios stay out of the fast path.
/// - `lifecycle` — set (via `E2E_INCLUDE_LIFECYCLE`) only when the caller opts
///   into the expensive, OS-mutating release-lifecycle scenarios. The default
///   fast suite keeps them out.
/// - `docker` — set (via `E2E_INCLUDE_DOCKER`) by the GitHub-hosted lane, for
///   `@requires-docker` scenarios that stand a second machine up in a container.
///   Necessary but not sufficient: `docker_available` must also answer, since
///   a self-hosted GPU runner has a daemon but no route to the package mirror
///   the fixture image builds from.
/// - `merge_queue` — set only in the merge queue (via `E2E_MERGE_QUEUE`). Per-PR
///   runs leave it false so heavy `@merge-queue` serves stay off the PR path (a
///   cheaper per-engine canary covers them) and run once before the change lands.
/// - `hardware` — [`HardwareMode::Real`] only on a lane running on a GPU host
///   that opted in (via `E2E_HARDWARE=real`); otherwise `@requires-real-gpu`
///   scenarios are skipped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Included {
    pub nightly: bool,
    pub lifecycle: bool,
    pub docker: bool,
    pub merge_queue: bool,
    pub hardware: HardwareMode,
}

/// Resolve a scenario's expectation on this host.
///
/// 1. Not-applicable → `Skip`: a `@nightly` scenario when nightly isn't included,
///    a `@merge-queue` scenario outside the merge queue, a `@requires-docker`
///    scenario without a usable container runtime, a `@requires-real-gpu`
///    scenario outside `E2E_HARDWARE=real`, a `@requires-gpu` scenario on
///    a host with no AMD GPU, a `@requires-bare-metal` scenario on WSL2, a
///    `@requires-os:<os>` scenario on a different OS, a
///    `@requires-case-sensitive-fs` scenario whose temp root folds letter case,
///    a scenario whose effective engine can't start, or a vLLM-serving scenario
///    on a lane whose pre-warm recorded that vLLM has no build for its SDK
///    ([`HostCapability::engine_not_applicable`]).
/// 2. First `expectations.toml` row that applies ([`Expectations::applicable_entries`])
///    → `ExpectXfail`.
/// 3. Otherwise → `ExpectPass`.
///
/// Which opt-in sets are in play is carried by [`Included`], which documents
/// what each one gates and who sets it.
pub fn resolve(
    decl: &ScenarioDecl,
    cap: &HostCapability,
    matrix: &Expectations,
    included: Included,
) -> Expectation {
    let Included {
        nightly: include_nightly,
        lifecycle: include_lifecycle,
        docker: include_docker,
        merge_queue: include_merge_queue,
        hardware,
    } = included;
    // (1) Applicability / skip.
    if decl.nightly && !include_nightly {
        return Expectation::Skip {
            reason: "nightly-only scenario; set E2E_INCLUDE_NIGHTLY to run".to_owned(),
        };
    }
    if decl.lifecycle && !include_lifecycle {
        return Expectation::Skip {
            reason: "lifecycle-only scenario; set E2E_INCLUDE_LIFECYCLE=1 to run".to_owned(),
        };
    }
    if decl.merge_queue && !include_merge_queue {
        return Expectation::Skip {
            reason: "merge-queue-only scenario; set E2E_MERGE_QUEUE to run".to_owned(),
        };
    }
    if decl.requires_docker && !(include_docker && docker_available()) {
        return Expectation::Skip {
            reason: "needs a second machine in a container; set E2E_INCLUDE_DOCKER=1 on a \
                     runner that can build the fixture image"
                .to_owned(),
        };
    }
    if decl.requires_real_gpu && hardware != HardwareMode::Real {
        return Expectation::Skip {
            reason: format!(
                "needs real GPU hardware; set {}=real on a GPU host to run",
                HardwareMode::ENV
            ),
        };
    }
    if decl.needs_gpu() && !cap.has_amd_gpu {
        return Expectation::Skip {
            reason: "requires an AMD GPU; none detected on this host".to_owned(),
        };
    }
    if decl.requires_gfx_target && cap.gfx_target.is_none() {
        return Expectation::Skip {
            reason: "requires a detected AMD GFX target; none detected on this host".to_owned(),
        };
    }
    if decl.requires_no_gpu && cap.has_amd_gpu {
        return Expectation::Skip {
            reason: "requires a host with no AMD GPU; this host has one".to_owned(),
        };
    }
    if decl.requires_bare_metal && cap.is_wsl {
        return Expectation::Skip {
            reason: "requires a bare-metal host; this one is WSL2".to_owned(),
        };
    }
    if decl.requires_wsl && !cap.is_wsl {
        return Expectation::Skip {
            reason: "requires WSL; this host is not running under WSL".to_owned(),
        };
    }
    if decl.requires_oom_fault_injection && !cap.oom_fault_injection {
        return Expectation::Skip {
            reason: "requires the e2e-oom-fault-injection build; this binary has \
                     the hook compiled out"
                .to_owned(),
        };
    }
    // Checked before the filesystem premise: on native Windows both fail, and
    // the OS is the coarser, more useful reason to report.
    if let Some(os) = &decl.requires_os
        && !os.eq_ignore_ascii_case(&cap.os_family)
    {
        return Expectation::Skip {
            reason: format!("requires os '{os}'; this host is '{}'", cap.os_family),
        };
    }
    if decl.requires_case_sensitive_fs && !cap.case_sensitive_fs {
        return Expectation::Skip {
            reason: "requires a case-sensitive filesystem; the temp root ($TMPDIR) here folds \
                     letter case"
                .to_owned(),
        };
    }
    if decl.requires_dir_permissions && !cap.dir_permissions_bind {
        return Expectation::Skip {
            reason: "requires directory permissions that bind the user running the suite; a \
                     read-only directory still takes new files here (root?)"
                .to_owned(),
        };
    }
    let engine = decl.effective_engine(cap);
    // The pre-warm could not put the engine in the shared runtime for a reason
    // that is no failure of the lane (see `xtask e2e-prewarm`): the scenarios
    // that need it are not applicable here, not red.
    if decl.needs_gpu()
        && decl.starts_a_model_server()
        && engine.eq_ignore_ascii_case("vllm")
        && let Some(reason) = &cap.engine_not_applicable
    {
        return Expectation::Skip {
            reason: format!("engine '{engine}' is not applicable on this lane: {reason}"),
        };
    }
    // A scenario that pins or defaults to a real engine and would actually serve
    // needs that engine to be startable here. We treat any GPU scenario with a
    // resolved engine as engine-gated; non-GPU scenarios never gate on engine.
    if decl.needs_gpu() && !cap.engine_available(engine) {
        return Expectation::Skip {
            reason: format!(
                "engine '{engine}' cannot start on this host ({})",
                cap.platform_slug
            ),
        };
    }

    // (2) xfail override: the first row that applies, which is the one
    // `Expectations::is_xfail` and `serve_timeout_for` also see.
    if let Some(entry) = matrix.applicable_entries(decl, cap, hardware).next() {
        return Expectation::ExpectXfail {
            bug: entry.bug.clone(),
            reason: entry.reason.clone(),
            flaky: entry.flaky,
        };
    }

    // (3) default.
    Expectation::ExpectPass
}

/// Whether a scenario runs in an `E2E_ONLY_LIFECYCLE=1` lane.
///
/// True for a scenario that is itself `@lifecycle`, or whose `@id` is one of
/// `extra_ids` — scenarios a caller has explicitly opted into this lane
/// without tagging them `@lifecycle` (which would also pull them out of
/// `nightly.yml` and `e2e-selfhosted.yml`, neither of which restricts to the
/// lifecycle set).
pub fn lifecycle_lane_includes(decl: &ScenarioDecl, extra_ids: &[String]) -> bool {
    decl.lifecycle
        || decl
            .id
            .as_deref()
            .is_some_and(|id| extra_ids.iter().any(|e| e == id))
}

/// `extra_ids` entries that match no scenario's `@id` in `known_ids`.
///
/// `lifecycle_lane_includes` folds an unmatched id in silently — a renamed or
/// typo'd `@id:` tag would otherwise drop a scenario out of the lane with CI
/// staying green. The caller should treat a non-empty result as fatal.
pub fn unmatched_also_run_ids<'a>(extra_ids: &'a [String], known_ids: &[String]) -> Vec<&'a str> {
    extra_ids
        .iter()
        .filter(|id| !known_ids.contains(*id))
        .map(String::as_str)
        .collect()
}

/// Tiny glob: `*` matches any run of chars. Used only for `therock_family`.
fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern = pattern.to_ascii_lowercase();
    let text = text.to_ascii_lowercase();
    if !pattern.contains('*') {
        return pattern == text;
    }
    let mut pos = 0usize;
    let parts: Vec<&str> = pattern.split('*').collect();
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        match text[pos..].find(part) {
            Some(idx) => {
                // First part must anchor at the start unless the pattern led with '*'.
                if i == 0 && idx != 0 {
                    return false;
                }
                pos += idx + part.len();
            }
            None => return false,
        }
    }
    // Last part must anchor at the end unless the pattern trailed with '*'.
    if let Some(last) = parts.last()
        && !last.is_empty()
        && !text.ends_with(last)
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(platform: &str) -> HostCapability {
        match platform {
            "mi300x" => HostCapability {
                os_family: "linux".into(),
                is_wsl: false,
                gfx_target: Some("gfx942".into()),
                has_amd_gpu: true,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "vllm".into(),
                platform_slug: "mi300x".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            "strix-ubuntu" => HostCapability {
                os_family: "linux".into(),
                is_wsl: false,
                gfx_target: Some("gfx1151".into()),
                has_amd_gpu: true,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "strix-halo".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            // Modelled on the queue's w7900-dual lane (discrete RDNA3 on
            // bare-metal Linux, lemonade the default engine), from the
            // `platform.json` its 2026-11-20 run wrote. The GPU count it reports
            // has differed between runs (1 there, 4 the day before); no test
            // here depends on it.
            "w7900" => HostCapability {
                os_family: "linux".into(),
                is_wsl: false,
                gfx_target: Some("gfx1100".into()),
                has_amd_gpu: true,
                available_engines: vec!["lemonade".into(), "vllm".into(), "aim".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "gfx1100".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: false,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            "strix-windows" => HostCapability {
                os_family: "windows".into(),
                is_wsl: false,
                gfx_target: Some("gfx1151".into()),
                has_amd_gpu: true,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "strix-halo".into(),
                oom_fault_injection: false,
                case_sensitive_fs: false,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            // A WSL2 dev box with the ROCm passthrough in place: `os_family` is
            // `linux` and a GPU is usable, so nothing but `is_wsl` distinguishes
            // it from bare metal. That is precisely why `@requires-os:linux`
            // cannot stand in for `@requires-bare-metal`.
            "wsl2" => HostCapability {
                os_family: "linux".into(),
                is_wsl: true,
                gfx_target: Some("gfx1151".into()),
                has_amd_gpu: true,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "strix-halo-wsl".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: "wsl_rocdxg_ready".into(),
                probe_error: None,
                engine_not_applicable: None,
            },
            // The same box without the passthrough: the gfx target is reported
            // by the Windows-side driver but ROCm cannot reach it, so the probe
            // resolves no usable GPU (see `capability::host_has_usable_gpu`).
            "wsl" => HostCapability {
                os_family: "linux".into(),
                is_wsl: true,
                gfx_target: None,
                has_amd_gpu: false,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "wsl".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            // The hosted WSL runner before the ROCm passthrough is complete:
            // Windows still reports the gfx target, but the CLI cannot use it.
            "wsl-no-passthrough" => HostCapability {
                os_family: "linux".into(),
                is_wsl: true,
                gfx_target: Some("gfx1151".into()),
                has_amd_gpu: false,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "strix-halo-wsl".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
            _ => HostCapability {
                os_family: "other".into(),
                is_wsl: false,
                gfx_target: None,
                has_amd_gpu: false,
                available_engines: vec!["lemonade".into(), "vllm".into()],
                effective_serve_engine: "lemonade".into(),
                platform_slug: "mock".into(),
                oom_fault_injection: false,
                case_sensitive_fs: true,
                dir_permissions_bind: true,
                driver_status: String::new(),
                probe_error: None,
                engine_not_applicable: None,
            },
        }
    }

    /// The ROCMAI-898 rows for these scenarios were deleted because the Linux
    /// Lemonade lanes have passed them since #1150; the ROCMAI-898 comment in
    /// expectations.toml says which runs and how they were counted. Each
    /// scenario is resolved from its REAL tag line on the Linux Lemonade GPU
    /// hosts the tests model (Strix Halo Ubuntu, a WSL2 guest with a usable
    /// GPU, W7900), and on MI300X for the pinned ones, so a row matching any of
    /// them again, under any ticket and on any of those hosts, fails here; so
    /// does one that xfails them on the Windows Strix host or a GPU-less mock
    /// host (`os_family` other or linux), for the scenarios that run there.
    /// The pin is asserted rather than read, so a feature file that drops it
    /// fails here too instead of quietly taking MI300X out of the check.
    #[test]
    fn lemonade_linux_serve_scenarios_expect_pass_after_rocmai_898() {
        let matrix = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        // The lanes these scenarios serve on run on real hardware.
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        // These tests count `wsl2` as the WSL2 guest with a usable GPU; pin
        // that, so the fixture cannot drift into another host unnoticed.
        let wsl2 = cap("wsl2");
        assert!(wsl2.is_wsl && wsl2.os_family == "linux" && wsl2.has_amd_gpu);
        // The CI mock lane is a GPU-less Linux runner; `cap("mock")` reports
        // `os_family: other`, so model the Linux one from it as well.
        let linux_mock = HostCapability {
            os_family: "linux".into(),
            ..cap("mock")
        };
        let serving = include_str!("../features/model_serving.feature");
        let dash = include_str!("../features/dash.feature");
        let chat = include_str!("../features/chat.feature");
        let bench = include_str!("../features/bench.feature");
        // (feature file, id, whether it pins Lemonade and so serves with it on
        // the vLLM-default MI300X as well)
        let scenarios = [
            (serving, "serve-lemonade-inference", true),
            (serving, "serve-stop-leaves-no-background-helper", true),
            (dash, "dash-lemonade-managed-inference-journey", true),
            (serving, "serve-anthropic-messages-inference", false),
            (serving, "serve-anthropic-messages-tool-use", false),
            (serving, "serve-anthropic-messages-streaming", false),
            (chat, "chat-tool-definitions-accepted", false),
            (chat, "chat-end-to-end-local-model", false),
            (bench, "bench-load-real-serve", false),
        ];
        for (feature, id, pinned) in scenarios {
            let tags = feature_tags(feature, id);
            assert_eq!(
                tags.contains(&"@requires-engine:lemonade"),
                pinned,
                "{id}: the `@requires-engine:lemonade` pin is not what this test expects",
            );
            let scenario = ScenarioDecl::from_tags(&tags);
            let mut hosts = vec!["strix-ubuntu", "wsl2", "w7900"];
            if pinned {
                hosts.push("mi300x");
            }
            for host in hosts {
                assert_eq!(
                    resolve(&scenario, &cap(host), &matrix, real),
                    Expectation::ExpectPass,
                    "{id} on {host}",
                );
                assert_eq!(
                    matrix.serve_timeout_override(&scenario, &cap(host), HardwareMode::Real),
                    None,
                    "{id} on {host} still gets a known-bug serve wait",
                );
            }
            // On the Windows Strix host and the two GPU-less mock hosts
            // (`os_family` other and linux) a scenario that runs must be an
            // expected pass. For one that skips there, this checks only that
            // its tag still skips it; a row for it on that host would never be
            // consulted.
            let gpu_tags: &[&str] = &["@requires-gpu", "@requires-real-gpu"];
            for (host, capability, skipped_by) in [
                (
                    "strix-windows",
                    cap("strix-windows"),
                    &["@requires-os:linux"][..],
                ),
                ("mock", cap("mock"), gpu_tags),
                ("linux mock", linux_mock.clone(), gpu_tags),
            ] {
                let resolved = resolve(&scenario, &capability, &matrix, real);
                if skipped_by.iter().any(|tag| tags.contains(tag)) {
                    assert!(
                        matches!(resolved, Expectation::Skip { .. }),
                        "{id} on {host}: {resolved:?}",
                    );
                } else {
                    assert_eq!(resolved, Expectation::ExpectPass, "{id} on {host}");
                }
            }
        }
    }

    /// chat-06 serves a real model only in an `E2E_HARDWARE=real` run; in the
    /// default simulated mode it talks to the mock server and passes on any
    /// host. Its vLLM row must follow the mode, or a simulated run on a GPU box
    /// reads that pass as a stale XPASS and fails the run.
    #[test]
    fn chat_rows_xfail_only_in_a_real_hardware_run() {
        let matrix = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        let (id, host) = ("chat-tool-definitions-accepted", "mi300x");
        let scenario = decl(&[&format!("id:{id}")]);
        assert!(
            matches!(
                resolve(&scenario, &cap(host), &matrix, real),
                Expectation::ExpectXfail { .. }
            ),
            "{id} on {host} in a real run"
        );
        assert_eq!(
            resolve(&scenario, &cap(host), &matrix, Included::default()),
            Expectation::ExpectPass,
            "{id} on {host} in a simulated run",
        );
        assert!(!matrix.is_xfail(&scenario, &cap(host), HardwareMode::Simulated));
        assert_eq!(
            matrix.serve_timeout_for(&scenario, &cap(host), HardwareMode::Simulated),
            None,
            "{id} on {host}: no fail-fast serve window for a serve that does not happen",
        );
        assert_eq!(
            matrix.serve_timeout_override(&scenario, &cap(host), HardwareMode::Simulated),
            None,
            "{id} on {host}: the before hook's override follows the mode too",
        );
        assert_eq!(
            matrix.serve_timeout_override(&scenario, &cap(host), HardwareMode::Real),
            Some(90),
            "{id} on {host} in a real run",
        );
        // The vLLM row also needs a usable GPU: a real run on a vLLM host
        // without one never serves for real, so chat-06 passes there.
        let vllm_without_gpu = HostCapability {
            has_amd_gpu: false,
            ..cap("mi300x")
        };
        assert_eq!(
            resolve(&scenario, &vllm_without_gpu, &matrix, real),
            Expectation::ExpectPass,
            "chat-06 on a vLLM host with no usable GPU in a real run",
        );
    }

    /// A row keyed only on the engine, with no `hardware` key, is still passed
    /// over for a background-model scenario in a simulated run on a GPU host:
    /// `setup_background_model` backs it with the mock there
    /// ([`background_model_is_mock`]), so the real engine the row names never
    /// runs. In a real run on the same host the row applies.
    #[test]
    fn an_engine_row_is_passed_over_where_a_simulated_run_mocks_the_background_model() {
        let matrix = Expectations::parse(
            r#"
[["chat-end-to-end-local-model"]]
when = { effective_engine = "vllm" }
bug = "B"
reason = "r"
"#,
        )
        .unwrap();
        let scenario = decl(&["id:chat-end-to-end-local-model"]);
        let mi300x = cap("mi300x");
        assert!(mi300x.has_amd_gpu && !mi300x.backs_background_model_with_mock());
        assert!(!matrix.is_xfail(&scenario, &mi300x, HardwareMode::Simulated));
        assert!(matrix.is_xfail(&scenario, &mi300x, HardwareMode::Real));
    }

    #[test]
    fn a_condition_rejects_an_unknown_hardware_mode() {
        let err = Expectations::parse(
            r#"
[["x"]]
when = { hardware = "Real" }
bug = "B"
reason = "r"
"#,
        )
        .unwrap_err();
        // The message embeds the source line, so ask for serde's own words.
        assert!(err.to_string().contains("unknown variant"), "{err}");
    }

    /// What is left of ROCMAI-898's rows, and the two re-attributed to
    /// ROCMAI-1023, still xfail on every Linux Lemonade GPU host the tests model
    /// and not on Windows:
    /// the merge-queue serves that no Linux lane runs, and the Anthropic
    /// endpoint listing that ROCMAI-1023 tracks. Resolved from the real tag
    /// lines, inside the merge queue so the `@merge-queue` ones are not skipped.
    #[test]
    fn remaining_lemonade_linux_rows_stay_flaky_xfails_off_windows() {
        let matrix = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        // These tests count `wsl2` as the WSL2 guest with a usable GPU; pin
        // that, so the fixture cannot drift into another host unnoticed.
        let wsl2 = cap("wsl2");
        assert!(wsl2.is_wsl && wsl2.os_family == "linux" && wsl2.has_amd_gpu);
        let serving = include_str!("../features/model_serving.feature");
        let in_the_merge_queue = Included {
            merge_queue: true,
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        let rows = [
            (
                "serve-default-engine-working-endpoint",
                "ROCMAI-898",
                Some(90),
            ),
            ("serve-default-engine-inference", "ROCMAI-898", Some(90)),
            ("serve-readiness-contract", "ROCMAI-898", Some(90)),
            ("serve-anthropic-endpoint-advertised", "ROCMAI-1023", None),
            ("serve-anthropic-endpoint-readiness", "ROCMAI-1023", None),
        ];
        for (id, ticket, wait) in rows {
            let scenario = ScenarioDecl::from_tags(&feature_tags(serving, id));
            // Every Linux Lemonade GPU host the tests model, so a row narrowed
            // until it misses one of them (say `is_wsl = false`) fails here.
            for host in ["strix-ubuntu", "wsl2", "w7900"] {
                assert!(
                    matches!(
                        resolve(&scenario, &cap(host), &matrix, in_the_merge_queue),
                        Expectation::ExpectXfail { bug, flaky: true, .. } if bug == ticket
                    ),
                    "{id} on {host}"
                );
                assert_eq!(
                    matrix.serve_timeout_override(&scenario, &cap(host), HardwareMode::Real),
                    wait,
                    "{id} on {host}",
                );
            }
            // The rows are Linux-only: the Windows lane that serves these with
            // lemonade runs them as expected passes.
            assert_eq!(
                resolve(
                    &scenario,
                    &cap("strix-windows"),
                    &matrix,
                    in_the_merge_queue
                ),
                Expectation::ExpectPass,
                "{id} on strix-windows",
            );
        }
    }

    /// A row that carries `therock_family` and `has_amd_gpu` describes a real
    /// GPU serve, so a Linux host without a usable GPU, where the same scenario
    /// runs against MockServer, must stay expect-pass. `cap("mock")` cannot
    /// prove that: its `os_family` is `other`, so the `os = "linux"` condition
    /// excludes it before either GPU guard is consulted. These hosts are Linux,
    /// so each guard is the only thing standing between them and an xfail. The
    /// two partial hosts isolate the guards from each other: a matcher that
    /// ignored `has_amd_gpu` fails the host that reports only a gfx target, and
    /// one that ignored `therock_family` fails the host that reports only a GPU.
    #[test]
    fn real_gpu_rows_do_not_xfail_linux_hosts_without_a_usable_gpu() {
        let matrix = Expectations::parse(
            r#"
[["chat-end-to-end-local-model"]]
when = { effective_engine = "lemonade", os = "linux", therock_family = "gfx*", has_amd_gpu = true }
bug = "ROCMAI-898"
reason = "Applies only when the scenario uses a real Lemonade GPU serve."
"#,
        )
        .unwrap();
        let linux_lemonade = cap("strix-ubuntu");
        // A real-hardware run, so only the GPU and target guards decide.
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        let hosts = [
            (
                "linux, no GPU, no gfx target",
                HostCapability {
                    gfx_target: None,
                    has_amd_gpu: false,
                    ..linux_lemonade.clone()
                },
            ),
            (
                "linux, gfx target reported but no usable GPU",
                HostCapability {
                    has_amd_gpu: false,
                    ..linux_lemonade.clone()
                },
            ),
            (
                "linux, usable GPU but no gfx target reported",
                HostCapability {
                    gfx_target: None,
                    ..linux_lemonade.clone()
                },
            ),
        ];
        let scenario = decl(&["id:chat-end-to-end-local-model"]);
        for (label, host) in &hosts {
            assert_eq!(
                resolve(&scenario, host, &matrix, real),
                Expectation::ExpectPass,
                "{label}",
            );
        }
        // The full real-GPU host is the one the row is for.
        assert!(
            matches!(
                resolve(&scenario, &linux_lemonade, &matrix, Included::default()),
                Expectation::ExpectXfail { bug, .. } if bug == "ROCMAI-898"
            ),
            "a real GPU host",
        );
    }

    fn decl(tags: &[&str]) -> ScenarioDecl {
        ScenarioDecl::from_tags(tags)
    }

    fn eai7333_matrix() -> Expectations {
        Expectations::parse(
            r#"
[["serve-default-engine-inference"]]
when = { effective_engine = "vllm" }
bug = "EAI-7333"
reason = "vLLM readiness gap"
serve_timeout_secs = 90
"#,
        )
        .unwrap()
    }

    #[test]
    fn tags_parse_without_at_prefix() {
        let d = decl(&[
            "id:serve-vllm-inference",
            "requires-gpu",
            "requires-engine:vllm",
        ]);
        assert_eq!(d.id.as_deref(), Some("serve-vllm-inference"));
        assert!(d.requires_gpu);
        assert_eq!(d.requires_engine.as_deref(), Some("vllm"));
        assert_eq!(d.serve_timeout_secs, None);
    }

    #[test]
    fn tags_parse_with_runtime_at_prefix() {
        let d = decl(&[
            "@id:lifecycle-linux-install",
            "@requires-os:linux",
            "@lifecycle",
        ]);
        assert_eq!(d.id.as_deref(), Some("lifecycle-linux-install"));
        assert_eq!(d.requires_os.as_deref(), Some("linux"));
        assert!(d.lifecycle);
    }

    #[test]
    fn bare_metal_tag_parses_in_both_shapes() {
        assert!(decl(&["id:x", "requires-bare-metal"]).requires_bare_metal);
        assert!(decl(&["@id:x", "@requires-bare-metal"]).requires_bare_metal);
        // Absent by default, so no existing scenario changes meaning.
        assert!(!decl(&["id:x", "requires-gpu"]).requires_bare_metal);
    }

    #[test]
    fn detected_target_requirement_does_not_require_gpu_passthrough() {
        let matrix = Expectations::default();
        let scenario = decl(&["id:resolver-preview", "requires-gfx-target"]);

        assert_eq!(
            resolve(
                &scenario,
                &cap("wsl-no-passthrough"),
                &matrix,
                Included::default(),
            ),
            Expectation::ExpectPass
        );
        assert!(matches!(
            resolve(&scenario, &cap("mock"), &matrix, Included::default()),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn serve_timeout_tag_parses_seconds() {
        let d = decl(&["id:serve-large-model-inference", "serve-timeout:2400"]);
        assert_eq!(d.serve_timeout_secs, Some(2400));
        // A malformed value is ignored rather than panicking.
        let bad = decl(&["id:x", "serve-timeout:soon"]);
        assert_eq!(bad.serve_timeout_secs, None);
    }

    #[test]
    fn nightly_scenario_skips_unless_included() {
        let m = Expectations::default();
        // A @nightly GPU scenario on an applicable host: skipped when nightly is
        // NOT included (the per-PR fast path), runs when it is.
        let d = decl(&["id:big", "requires-gpu", "nightly"]);
        assert!(d.nightly);
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        assert_eq!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: true,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // The nightly gate is cheapest-first: a @nightly scenario that ALSO can't
        // run here (no GPU) still skips regardless of the include flag.
        assert!(matches!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: true,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn lifecycle_scenario_skips_unless_included() {
        let m = Expectations::default();
        // A @lifecycle scenario is skipped on the default fast path and runs only
        // when the caller opts in via E2E_INCLUDE_LIFECYCLE.
        let d = decl(&[
            "id:lifecycle-linux-install",
            "requires-os:linux",
            "lifecycle",
        ]);
        assert!(d.lifecycle);
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        assert_eq!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: true,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // Even when included, an inapplicable OS still skips (os gate is checked).
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-windows"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: true,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn lifecycle_lane_includes_lifecycle_scenarios_regardless_of_extra_ids() {
        let d = decl(&["id:lifecycle-linux-install", "lifecycle"]);
        assert!(lifecycle_lane_includes(&d, &[]));
        assert!(lifecycle_lane_includes(&d, &["some-other-id".to_owned()]));
    }

    #[test]
    fn lifecycle_lane_includes_a_non_lifecycle_scenario_named_in_extra_ids() {
        let d = decl(&["id:comfyui-uv-install-failure-names-log"]);
        assert!(!d.lifecycle);
        assert!(lifecycle_lane_includes(
            &d,
            &["comfyui-uv-install-failure-names-log".to_owned()]
        ));
    }

    #[test]
    fn lifecycle_lane_excludes_a_non_lifecycle_scenario_not_named_in_extra_ids() {
        let d = decl(&["id:comfyui-uv-install-failure-names-log"]);
        assert!(!lifecycle_lane_includes(&d, &["some-other-id".to_owned()]));
        assert!(!lifecycle_lane_includes(&d, &[]));
    }

    #[test]
    fn lifecycle_lane_excludes_a_scenario_with_no_id_even_with_extra_ids_set() {
        let d = decl(&[]);
        assert!(d.id.is_none());
        assert!(!lifecycle_lane_includes(
            &d,
            &["comfyui-uv-install-failure-names-log".to_owned()]
        ));
    }

    #[test]
    fn unmatched_also_run_ids_is_empty_when_every_extra_id_matches_a_known_id() {
        let known = vec!["comfyui-01".to_owned(), "comfyui-02".to_owned()];
        let extra = vec!["comfyui-01".to_owned()];
        assert!(unmatched_also_run_ids(&extra, &known).is_empty());
    }

    #[test]
    fn unmatched_also_run_ids_names_an_extra_id_no_scenario_carries() {
        let known = vec!["comfyui-01".to_owned()];
        let extra = vec!["comfyui-01".to_owned(), "comfyui-02-renamed".to_owned()];
        assert_eq!(
            unmatched_also_run_ids(&extra, &known),
            vec!["comfyui-02-renamed"]
        );
    }

    #[test]
    fn unmatched_also_run_ids_is_empty_when_extra_ids_is_empty() {
        let known = vec!["comfyui-01".to_owned()];
        assert!(unmatched_also_run_ids(&[], &known).is_empty());
    }

    /// The tag line directly above `Scenario: <prefix>` in `model_serving.feature`.
    fn model_serving_tags(prefix: &str) -> Vec<String> {
        let feature = include_str!("../features/model_serving.feature");
        let lines: Vec<&str> = feature.lines().collect();
        let at = lines
            .iter()
            .position(|l| l.trim_start().starts_with(&format!("Scenario: {prefix}")))
            .unwrap_or_else(|| panic!("no `Scenario: {prefix}` in model_serving.feature"));
        lines[at - 1]
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn aim_serve_scenarios_stay_off_the_per_pr_lanes() {
        // serve-26/27/63 pull the AIM image and a 9B checkpoint on a cold runner and
        // may each wait out a 1200s readiness cap. Run on every PR on the Strix
        // Ubuntu pool (before that lane left the PR path) they pushed the job
        // (~25 min otherwise) into its 45 min cap on every run. They must
        // resolve to Skip unless the nightly opt-in is set, and must still be
        // reachable (not Skip for the nightly reason) when it is.
        let m = Expectations::default();
        for prefix in ["serve-26 -", "serve-27 -", "serve-63 -"] {
            let d = ScenarioDecl::from_tags(&model_serving_tags(prefix));
            assert_eq!(d.requires_engine.as_deref(), Some("aim"), "{prefix}");
            assert!(d.nightly, "{prefix} must be @nightly");
            match resolve(&d, &cap("strix-ubuntu"), &m, Included::default()) {
                Expectation::Skip { reason } => {
                    assert!(reason.contains("E2E_INCLUDE_NIGHTLY"), "{prefix}: {reason}");
                }
                other => panic!("{prefix} must skip per-PR, got {other:?}"),
            }
            // Opted in: the nightly gate must not fire. What remains is the engine
            // requirement, which `engine_available("aim")` decides from the host's
            // engine list, its GFX family and whether Docker answers. Pin both
            // sides of it: a host that lists aim runs the scenario exactly when
            // Docker is reachable, and one that does not list aim skips on the
            // engine, never on the nightly opt-in.
            // Real hardware too: they serve on the device, and every lane
            // that runs them sets E2E_HARDWARE=real.
            let opted_in = Included {
                nightly: true,
                hardware: HardwareMode::Real,
                ..Included::default()
            };
            let mut with_aim = cap("strix-ubuntu");
            with_aim.available_engines.push("aim".to_owned());
            match resolve(&d, &with_aim, &m, opted_in) {
                Expectation::ExpectPass => assert!(
                    docker_available(),
                    "{prefix} ran although Docker is unreachable"
                ),
                Expectation::Skip { reason } => {
                    assert!(
                        !docker_available(),
                        "{prefix} skipped with the opt-in set, aim listed and Docker                          reachable: {reason}"
                    );
                    assert!(
                        reason.contains("engine 'aim' cannot start"),
                        "{prefix}: wrong skip reason with the opt-in set: {reason}"
                    );
                }
                other @ Expectation::ExpectXfail { .. } => {
                    panic!("{prefix}: unexpected outcome when opted in: {other:?}")
                }
            }
            match resolve(&d, &cap("strix-ubuntu"), &m, opted_in) {
                Expectation::Skip { reason } => assert!(
                    reason.contains("engine 'aim' cannot start"),
                    "{prefix}: {reason}"
                ),
                other => {
                    panic!("{prefix}: host without aim must skip on the engine, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn docker_scenario_skips_unless_included() {
        // A container-backed scenario is opt-in, not merely "docker is here".
        // A runner can have a working daemon and still be unable to build the
        // fixture image — the self-hosted GPU boxes have exactly that shape, and
        // failing there on an image they could never build told us nothing.
        let d = ScenarioDecl {
            requires_docker: true,
            ..decl(&["@id:x"])
        };
        let m = Expectations::default();
        assert!(matches!(
            resolve(&d, &cap("mi300x"), &m, Included::default()),
            Expectation::Skip { .. }
        ));
        // And it is not opted in by any of the other sets.
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: true,
                    lifecycle: true,
                    merge_queue: true,
                    docker: false,
                    hardware: HardwareMode::Simulated,
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn merge_queue_scenario_skips_unless_included() {
        let m = Expectations::default();
        // A @merge-queue GPU serve on an applicable host: skipped on the per-PR
        // fast path (a cheaper canary covers it), runs in the merge queue.
        let d = decl(&[
            "id:serve-default-engine-inference",
            "requires-gpu",
            "merge-queue",
        ]);
        assert!(d.merge_queue);
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        assert_eq!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: true,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // Independent of the nightly axis: a merge-queue scenario is not opted in
        // by E2E_INCLUDE_NIGHTLY.
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: true,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        // Cheapest-first: still skips where it can't run at all (no GPU).
        assert!(matches!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: true,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn effective_engine_prefers_explicit_pin() {
        let d = decl(&["id:x", "requires-gpu", "requires-engine:vllm"]);
        // Even on a lemonade-default host, an explicit vllm pin wins.
        assert_eq!(d.effective_engine(&cap("strix-windows")), "vllm");
        let d2 = decl(&["id:y", "requires-gpu"]);
        // No pin → host default.
        assert_eq!(d2.effective_engine(&cap("mi300x")), "vllm");
        assert_eq!(d2.effective_engine(&cap("strix-windows")), "lemonade");
    }

    // The core regression test for the run #543 XPASS: default-engine EAI-7333
    // scenarios must xfail on vLLM hosts but expect-pass on lemonade hosts.
    #[test]
    fn eai7333_default_engine_xfails_only_on_vllm() {
        let m = eai7333_matrix();
        let d = decl(&["id:serve-default-engine-inference", "requires-gpu"]);

        // MI300X: default engine vLLM → xfail.
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectXfail { .. }
        ));
        // Strix Ubuntu: gfx1151 → lemonade default → NOT vLLM → expect-pass.
        assert_eq!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // Strix Windows: lemonade default → expect-pass (this is the XPASS fix).
        assert_eq!(
            resolve(
                &d,
                &cap("strix-windows"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn requires_gpu_skips_on_mock() {
        let m = eai7333_matrix();
        let d = decl(&["id:serve-default-engine-inference", "requires-gpu"]);
        assert!(matches!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    /// The tag line of a scenario in a real `.feature` file, by `@id:` slug.
    /// Tags share one line with the id in this suite, which is what makes the
    /// lookup exact rather than a guess about declaration order.
    fn feature_tags(feature_text: &'static str, id: &str) -> Vec<&'static str> {
        feature_text
            .lines()
            .map(str::trim)
            .find(|line| {
                line.starts_with('@')
                    && line
                        .split_whitespace()
                        .any(|tag| tag == format!("@id:{id}").as_str())
            })
            .unwrap_or_else(|| panic!("no tag line for @id:{id}"))
            .split_whitespace()
            .collect()
    }

    /// The scenario body of a real `.feature` file, by `@id:` slug: the lines
    /// after its tag line, up to the next tag line.
    fn feature_body(feature_text: &'static str, id: &str) -> String {
        let mut lines = feature_text.lines().map(str::trim);
        lines
            .by_ref()
            .find(|line| {
                line.starts_with('@')
                    && line
                        .split_whitespace()
                        .any(|tag| tag == format!("@id:{id}").as_str())
            })
            .unwrap_or_else(|| panic!("no tag line for @id:{id}"));
        // The scenario's own lines end where the next one's comment or tags
        // begin, so its neighbour's commentary is never read as its steps.
        lines
            .take_while(|line| !line.starts_with('@') && !line.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// serve-19's single-GPU case: the same masked ordinal refused on a machine
    /// with one GPU. Read from the real feature file, so a second GPU added to it
    /// fails here instead of quietly turning it into a copy of serve-19.
    #[test]
    fn the_single_gpu_masked_index_scenario_plants_one_gpu() {
        let feature = include_str!("../features/model_serving.feature");
        let id = "serve-masked-gpu-index-rejected-on-one-gpu";
        let body = feature_body(feature, id);
        assert!(
            body.contains("Given a machine with an AMD Instinct GPU\n"),
            "{id} must describe a one-GPU machine:\n{body}"
        );
        assert!(
            body.contains("pinned to a GPU hidden by the visibility mask"),
            "{id} must serve with serve-19's mask:\n{body}"
        );
    }

    /// serve-20's premise is a host with MORE THAN ONE GPU: on one GPU its mask
    /// names a device that is not there and the refusal stops following from the
    /// mask (see the scenario's comment). It plants a simulated two-GPU machine,
    /// so the premise holds on every Linux lane. Read from the REAL feature file,
    /// so dropping the second simulated GPU fails here rather than quietly
    /// reinstating that single-GPU failure. Its sibling serve-19 is held the same
    /// way; serve-19's single-GPU case is serve-76, held to one GPU above.
    #[test]
    fn the_rocr_reindexed_scenarios_plant_their_own_second_gpu() {
        let feature = include_str!("../features/model_serving.feature");
        let m = Expectations::default();
        for id in [
            "serve-rocr-reindexed-gpu-index-rejected",
            "serve-masked-gpu-index-rejected",
        ] {
            assert!(
                feature_body(feature, id).contains("Given a machine with two AMD Instinct GPUs"),
                "{id} must describe a two-GPU machine"
            );
            let decl = ScenarioDecl::from_tags(&feature_tags(feature, id));
            assert!(
                !decl.requires_gpu,
                "{id} brings its own GPUs, so it must not wait for a lane that has them"
            );
            for host in ["strix-ubuntu", "mi300x", "wsl2"] {
                assert_eq!(
                    resolve(&decl, &cap(host), &m, Included::default()),
                    Expectation::ExpectPass,
                    "{id} must run on {host}"
                );
            }
        }
    }

    #[test]
    fn requires_no_gpu_runs_only_on_hosts_without_a_gpu() {
        let m = Expectations::default();
        let d = decl(&["id:serve-no-gpu-fails-fast-on-this-host", "requires-no-gpu"]);
        // The mock host has no AMD GPU → the no-GPU premise applies → runs.
        assert_eq!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // Every GPU host skips it — the premise can't hold there.
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn requires_bare_metal_skips_on_wsl_and_runs_everywhere_else() {
        let m = Expectations::default();
        let d = decl(&["id:diagnose-matches-known-symptom", "requires-bare-metal"]);
        for wsl in ["wsl2", "wsl"] {
            assert!(matches!(
                resolve(
                    &d,
                    &cap(wsl),
                    &m,
                    Included {
                        nightly: false,
                        lifecycle: false,
                        docker: false,
                        merge_queue: false,
                        ..Included::default()
                    }
                ),
                Expectation::Skip { .. }
            ));
        }
        // Bare-metal hosts of every shape still run it — including the mock lane,
        // which is where these scenarios earn their keep as a required check.
        for host in ["mock", "mi300x", "strix-ubuntu", "strix-windows"] {
            assert_eq!(
                resolve(
                    &d,
                    &cap(host),
                    &m,
                    Included {
                        nightly: false,
                        lifecycle: false,
                        docker: false,
                        merge_queue: false,
                        ..Included::default()
                    }
                ),
                Expectation::ExpectPass,
                "{host} is bare metal and must still run the scenario"
            );
        }
    }

    #[test]
    fn combining_requires_os_and_requires_bare_metal_narrows_to_native_linux() {
        // The tag set a premise like diagnose-08's needs on the real host: Linux
        // (the assertion reads back a shell rc file) that is ALSO not WSL (the
        // only auto-applicable fix reaching the consent gate does not apply
        // there). diagnose-08 itself now plants a simulated bare-metal machine
        // instead, but other diagnose, driver-install and examine scenarios still
        // carry the pair. Neither tag says that alone, so the pair has to compose — and a
        // `-n` filtered local run bypasses this resolution entirely, which makes
        // it worth pinning here rather than trusting a hand-run of the suite.
        let m = Expectations::default();
        let d = decl(&[
            "id:diagnose-fix-requires-agreement-before-changing-anything",
            "requires-os:linux",
            "requires-bare-metal",
        ]);
        for wsl in ["wsl", "wsl2"] {
            assert!(
                matches!(
                    resolve(&d, &cap(wsl), &m, Included::default()),
                    Expectation::Skip { .. }
                ),
                "{wsl} is linux but not bare metal, so the scenario has no premise"
            );
        }
        assert!(matches!(
            resolve(&d, &cap("strix-windows"), &m, Included::default()),
            Expectation::Skip { .. }
        ));
        // `mock` is deliberately absent: the fixture models it as os_family
        // "other", so it cannot stand for the real mock lane here.
        for host in ["mi300x", "strix-ubuntu"] {
            assert_eq!(
                resolve(&d, &cap(host), &m, Included::default()),
                Expectation::ExpectPass,
                "{host} is native Linux and must still run the scenario"
            );
        }
    }

    /// The exact inverse of the tag above: proving both directions keeps the
    /// pair from silently collapsing into one predicate.
    #[test]
    fn requires_wsl_runs_only_on_wsl_hosts() {
        let m = Expectations::default();
        let d = decl(&[
            "id:diagnose-real-wsl-never-reports-bare-metal-causes",
            "requires-wsl",
        ]);
        assert!(d.requires_wsl);
        for wsl in ["wsl", "wsl2"] {
            assert_eq!(
                resolve(
                    &d,
                    &cap(wsl),
                    &m,
                    Included {
                        nightly: false,
                        lifecycle: false,
                        docker: false,
                        merge_queue: false,
                        ..Included::default()
                    }
                ),
                Expectation::ExpectPass
            );
        }
        for platform in ["mock", "mi300x", "strix-ubuntu", "strix-windows"] {
            assert!(matches!(
                resolve(
                    &d,
                    &cap(platform),
                    &m,
                    Included {
                        nightly: false,
                        lifecycle: false,
                        docker: false,
                        merge_queue: false,
                        ..Included::default()
                    }
                ),
                Expectation::Skip { .. }
            ));
        }
    }

    /// The fault-injection gate keys on the *binary's* build, not the host, so
    /// the same mock lane runs it or skips it depending only on whether the hook
    /// was compiled in. Proving both directions keeps a feature-less prebuilt
    /// binary (the self-hosted lanes) from reporting the missing hook as a bug.
    #[test]
    fn requires_oom_fault_injection_runs_only_when_the_hook_is_built_in() {
        let m = Expectations::default();
        let d = decl(&[
            "id:serve-oom-launch-memory-guidance",
            "requires-oom-fault-injection",
        ]);
        assert!(d.requires_oom_fault_injection);

        // Binary built without the feature (default fixtures) — skip.
        let without_hook = cap("mock");
        assert!(!without_hook.oom_fault_injection);
        assert!(matches!(
            resolve(
                &d,
                &without_hook,
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    hardware: HardwareMode::Simulated,
                }
            ),
            Expectation::Skip { .. }
        ));

        // Same host, but the binary carries the hook — run.
        let mut with_hook = cap("mock");
        with_hook.oom_fault_injection = true;
        assert_eq!(
            resolve(
                &d,
                &with_hook,
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    hardware: HardwareMode::Simulated,
                }
            ),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn case_sensitive_fs_tag_parses_in_both_shapes() {
        assert!(decl(&["id:x", "requires-case-sensitive-fs"]).requires_case_sensitive_fs);
        assert!(decl(&["@id:x", "@requires-case-sensitive-fs"]).requires_case_sensitive_fs);
        // Absent by default, so no existing scenario changes meaning.
        assert!(!decl(&["id:x", "requires-os:linux"]).requires_case_sensitive_fs);
    }

    #[test]
    fn requires_case_sensitive_fs_skips_where_the_temp_root_folds_case() {
        let m = Expectations::default();
        let none = Included::default();
        let d = decl(&[
            "id:runtime-lifecycle-case-twin-selector-refused",
            "requires-case-sensitive-fs",
        ]);
        for platform in ["mock", "mi300x", "strix-ubuntu", "wsl2"] {
            assert_eq!(
                resolve(&d, &cap(platform), &m, none),
                Expectation::ExpectPass,
                "{platform} keeps case twins apart, so the scenario runs"
            );
        }
        // The case the gate exists for: a Linux host — WSL2 here — whose
        // `$TMPDIR` sits on a case-folding mount. `os_family` is still `linux`,
        // so `@requires-os:linux` alone would have let the scenario run.
        let folded = HostCapability {
            case_sensitive_fs: false,
            dir_permissions_bind: true,
            engine_not_applicable: None,
            ..cap("wsl2")
        };
        let both = decl(&[
            "id:runtime-lifecycle-case-twin-selector-refused",
            "requires-os:linux",
            "requires-case-sensitive-fs",
        ]);
        for scenario in [&d, &both] {
            match resolve(scenario, &folded, &m, none) {
                Expectation::Skip { reason } => assert!(
                    reason.contains("case-sensitive filesystem"),
                    "the skip must name the missing premise: {reason}"
                ),
                other => panic!("a case-folding temp root must skip, got {other:?}"),
            }
        }
        // Without the tag the same host still runs it: the probe answer only
        // matters to scenarios that declare the premise.
        assert_eq!(
            resolve(&decl(&["id:x", "requires-os:linux"]), &folded, &m, none),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn dir_permissions_tag_parses_in_both_shapes() {
        assert!(decl(&["id:x", "requires-dir-permissions"]).requires_dir_permissions);
        assert!(decl(&["@id:x", "@requires-dir-permissions"]).requires_dir_permissions);
        // Absent by default, so no existing scenario changes meaning.
        assert!(!decl(&["id:x", "requires-os:linux"]).requires_dir_permissions);
    }

    #[test]
    fn requires_dir_permissions_skips_for_a_user_the_permission_bits_do_not_bind() {
        let m = Expectations::default();
        let none = Included::default();
        let d = decl(&[
            "id:automations-torn-audit-tail-repaired-when-log-cannot-be-replaced",
            "requires-os:linux",
            "requires-dir-permissions",
        ]);
        assert_eq!(
            resolve(&d, &cap("mi300x"), &m, none),
            Expectation::ExpectPass,
            "an ordinary user's read-only directory refuses new files, so the scenario runs"
        );
        // The case the gate exists for: the WSL2 guest runs the suite as root,
        // so `os_family` is `linux` and `@requires-os:linux` alone would let the
        // scenario run and pass without testing anything.
        let as_root = HostCapability {
            dir_permissions_bind: false,
            engine_not_applicable: None,
            ..cap("wsl2")
        };
        match resolve(&d, &as_root, &m, none) {
            Expectation::Skip { reason } => assert!(
                reason.contains("directory permissions"),
                "the skip must name the missing premise: {reason}"
            ),
            other => panic!("a user the permission bits do not bind must skip, got {other:?}"),
        }
        // Without the tag the same host still runs it: the probe answer only
        // matters to scenarios that declare the premise.
        assert_eq!(
            resolve(&decl(&["id:x", "requires-os:linux"]), &as_root, &m, none),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn os_reason_wins_over_case_folding_reason_on_a_non_matching_os() {
        // Native Windows fails both premises of the case-twin scenario; the grid
        // must report the OS, the coarser reason, rather than the filesystem.
        let m = Expectations::default();
        let d = decl(&[
            "id:runtime-lifecycle-case-twin-selector-refused",
            "requires-os:linux",
            "requires-case-sensitive-fs",
        ]);
        let host = cap("strix-windows");
        assert!(!host.case_sensitive_fs, "fixture must fail both premises");
        match resolve(&d, &host, &m, Included::default()) {
            Expectation::Skip { reason } => assert!(
                reason.contains("requires os 'linux'"),
                "the OS reason must win: {reason}"
            ),
            other => panic!("native Windows must skip, got {other:?}"),
        }
    }

    #[test]
    fn os_reason_wins_over_dir_permissions_reason_on_a_non_matching_os() {
        // The same ordering as the case-folding twin above, for the tag the
        // torn-audit-tail scenario carries next to `@requires-os:linux`.
        let m = Expectations::default();
        let d = decl(&[
            "id:automations-torn-audit-tail-repaired-when-log-cannot-be-replaced",
            "requires-os:linux",
            "requires-dir-permissions",
        ]);
        assert!(
            d.requires_dir_permissions && d.requires_os.is_some(),
            "both premise tags must parse, or the ordering below proves nothing"
        );
        let host = HostCapability {
            dir_permissions_bind: false,
            engine_not_applicable: None,
            ..cap("strix-windows")
        };
        assert_ne!(host.os_family, "linux", "fixture must fail the OS premise");
        assert!(
            !host.dir_permissions_bind,
            "fixture must fail both premises"
        );
        match resolve(&d, &host, &m, Included::default()) {
            Expectation::Skip { reason } => assert!(
                reason.contains("requires os 'linux'"),
                "the OS reason must win: {reason}"
            ),
            other => panic!("native Windows must skip, got {other:?}"),
        }
    }

    #[test]
    fn case_folding_skip_is_not_recorded_as_a_known_bug() {
        // A host that cannot hold the premise is not-applicable, not a defect, so
        // an xfail row for the same id must not turn the skip into an xfail.
        let m = Expectations::parse(
            r#"
[["runtime-lifecycle-case-twin-selector-refused"]]
when = {}
bug = "EAI-0000"
reason = "unrelated open bug"
"#,
        )
        .unwrap();
        let d = decl(&[
            "id:runtime-lifecycle-case-twin-selector-refused",
            "requires-case-sensitive-fs",
        ]);
        let folded = HostCapability {
            case_sensitive_fs: false,
            dir_permissions_bind: true,
            engine_not_applicable: None,
            ..cap("strix-ubuntu")
        };
        assert!(matches!(
            resolve(&d, &folded, &m, Included::default()),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn requires_os_linux_does_not_stand_in_for_requires_bare_metal() {
        // The reason the tag has to exist: WSL2 reports os_family "linux", so an
        // `@requires-os:linux` scenario runs there. If this ever starts skipping,
        // the two tags have collapsed into one and the new one is redundant.
        let m = Expectations::default();
        let d = decl(&["id:some-linux-scenario", "requires-os:linux"]);
        assert_eq!(
            resolve(
                &d,
                &cap("wsl2"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn bare_metal_skip_is_not_recorded_as_a_known_bug() {
        // WSL2 out-of-scope is deliberate product behaviour, so it must resolve to
        // Skip even when the scenario also carries an xfail row — otherwise the
        // report would call a designed-in limitation a defect.
        let m = Expectations::parse(
            r#"
[["diagnose-matches-known-symptom"]]
when = {}
bug = "EAI-0000"
reason = "unrelated open bug"
"#,
        )
        .unwrap();
        let d = decl(&["id:diagnose-matches-known-symptom", "requires-bare-metal"]);
        assert!(matches!(
            resolve(
                &d,
                &cap("wsl2"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn vllm_pinned_scenario_skips_where_vllm_cannot_start() {
        let m = Expectations::default();
        // The feature-qualified `serve-vllm-inference` scenario pins vLLM.
        let d = decl(&[
            "id:serve-vllm-inference",
            "requires-gpu",
            "requires-engine:vllm",
        ]);
        // MI300X: vLLM available → not skipped (expect-pass here, no matrix entry).
        assert_eq!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        // Strix Windows: vLLM can't start → skip (N/A).
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-windows"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn requires_os_skips_on_other_os() {
        let m = Expectations::default();
        // Linux-only scenario (e.g. adopt /opt/rocm): runs on Linux hosts, skips
        // on Windows.
        let d = decl(&["id:runtime-adopt-preexisting-rejected", "requires-os:linux"]);
        // Runs on a Linux GPU host; skips where os_family != linux (windows, and
        // the "other" fixture host).
        assert_eq!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-windows"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
        assert!(matches!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::Skip { .. }
        ));
    }

    /// What the lane-verdict notes say about `@requires-gpu` scenarios (see
    /// `lane_verdict::preflight_verdict`): `has_amd_gpu` alone decides their
    /// skip, other gates aside. `resolve` takes no lane declaration, so
    /// `E2E_EXPECT_GPU` does not enter into it.
    #[test]
    fn requires_gpu_runs_where_the_probe_found_a_gpu_and_skips_where_it_did_not() {
        let m = Expectations::default();
        let d = decl(&["id:gpu-premise", "requires-gpu"]);
        let included = Included {
            nightly: false,
            lifecycle: false,
            docker: false,
            merge_queue: false,
            hardware: HardwareMode::Simulated,
        };
        let with_gpu = cap("strix-ubuntu");
        assert!(with_gpu.has_amd_gpu);
        assert_eq!(
            resolve(&d, &with_gpu, &m, included),
            Expectation::ExpectPass
        );
        let without_gpu = HostCapability {
            has_amd_gpu: false,
            ..with_gpu
        };
        assert!(matches!(
            resolve(&d, &without_gpu, &m, included),
            Expectation::Skip { .. }
        ));
    }

    #[test]
    fn non_gpu_scenario_always_runs() {
        let m = Expectations::default();
        let d = decl(&["id:examine-version"]);
        assert_eq!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
        assert_eq!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn unconditional_xfail_applies_everywhere() {
        let m = Expectations::parse(
            r#"
[["serve-short-name-expansion"]]
when = {}
bug = "EAI-7219"
reason = "short-name not surfaced"
"#,
        )
        .unwrap();
        let d = decl(&["id:serve-short-name-expansion"]);
        // No requires-gpu → runs everywhere, always xfail.
        assert!(matches!(
            resolve(
                &d,
                &cap("mock"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectXfail { .. }
        ));
        assert!(matches!(
            resolve(
                &d,
                &cap("mi300x"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectXfail { .. }
        ));
    }

    #[test]
    fn os_condition_matches() {
        let m = Expectations::parse(
            r#"
[["serve-lemonade-inference"]]
when = { effective_engine = "lemonade", os = "linux" }
bug = "EAI-7052"
reason = "lemonade vulkan fallback"
"#,
        )
        .unwrap();
        let d = decl(&[
            "id:serve-lemonade-inference",
            "requires-gpu",
            "requires-engine:lemonade",
        ]);
        // Strix Ubuntu (linux, lemonade) → xfail.
        assert!(matches!(
            resolve(
                &d,
                &cap("strix-ubuntu"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectXfail { .. }
        ));
        // Strix Windows (windows, lemonade) → os mismatch → expect-pass.
        assert_eq!(
            resolve(
                &d,
                &cap("strix-windows"),
                &m,
                Included {
                    nightly: false,
                    lifecycle: false,
                    docker: false,
                    merge_queue: false,
                    ..Included::default()
                }
            ),
            Expectation::ExpectPass
        );
    }

    #[test]
    fn serve_timeout_applies_only_when_condition_matches() {
        let m = Expectations::parse(
            r#"
[["serve-default-engine-inference"]]
when = { effective_engine = "vllm" }
bug = "EAI-7333"
reason = "vLLM readiness gap"
serve_timeout_secs = 90
"#,
        )
        .unwrap();
        // MI300X: effective engine vllm → override applies (fail fast).
        assert_eq!(
            m.serve_timeout_for(
                &decl(&["id:serve-default-engine-inference"]),
                &cap("mi300x"),
                HardwareMode::Real
            ),
            Some(90)
        );
        // Strix Windows: lemonade default → condition doesn't match → no override
        // (full window; the scenario is expected to pass there).
        assert_eq!(
            m.serve_timeout_for(
                &decl(&["id:serve-default-engine-inference"]),
                &cap("strix-windows"),
                HardwareMode::Real
            ),
            None
        );
        // Unknown id → no override.
        assert_eq!(
            m.serve_timeout_for(&decl(&["id:nope"]), &cap("mi300x"), HardwareMode::Real),
            None
        );
    }

    #[test]
    fn is_xfail_follows_the_matching_condition() {
        let m = Expectations::parse(
            r#"
[["serve-default-engine-inference"]]
when = { effective_engine = "vllm" }
bug = "EAI-7333"
reason = "vLLM readiness gap"
"#,
        )
        .unwrap();
        let d = decl(&["id:serve-default-engine-inference"]);
        assert!(m.is_xfail(&d, &cap("mi300x"), HardwareMode::Real));
        // A condition that doesn't match this host leaves the scenario expect-pass.
        assert!(!m.is_xfail(&d, &cap("strix-windows"), HardwareMode::Real));
        // No entry at all → expect-pass.
        assert!(!m.is_xfail(&decl(&["id:nope"]), &cap("mi300x"), HardwareMode::Real));
        // No `@id:` tag, nothing to look up.
        assert!(!m.is_xfail(&decl(&[]), &cap("mi300x"), HardwareMode::Real));
    }

    #[test]
    fn gpu_bug_condition_does_not_match_an_unusable_wsl_gpu() {
        let m = Expectations::parse(
            r#"
[["chat-end-to-end-local-model"]]
when = { effective_engine = "lemonade", os = "linux", therock_family = "gfx*", has_amd_gpu = true }
bug = "EAI-7423"
reason = "Applies only when the scenario uses a real Lemonade GPU serve."
flaky = true
"#,
        )
        .unwrap();

        let d = decl(&["id:chat-end-to-end-local-model"]);
        assert!(m.is_xfail(&d, &cap("strix-ubuntu"), HardwareMode::Real));
        // The condition itself, not the mock exemption `applicable_entries`
        // also applies on a host with no GPU: its `has_amd_gpu = true` key is
        // what fails to match here.
        let row = &m.entries_for("chat-end-to-end-local-model")[0];
        assert!(
            row.when
                .matches(&cap("strix-ubuntu"), "lemonade", HardwareMode::Real)
        );
        assert!(
            !row.when
                .matches(&cap("wsl-no-passthrough"), "lemonade", HardwareMode::Real)
        );
        assert!(!m.is_xfail(&d, &cap("wsl-no-passthrough"), HardwareMode::Real));
    }

    /// EAI-7998's row (`examine --json` reporting `has_amd_gpu: false` on a WSL2
    /// host whose own summary names a gfx target) is resolved by taking the
    /// field from that same target on WSL, not by this test, which only guards
    /// against a silent regression. A WSL host with a reported target and one
    /// without both go through the scenario now, so re-adding the row has to be
    /// a deliberate decision.
    #[test]
    fn gpu_report_agreement_has_no_xfail_on_wsl() {
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        for host in ["wsl-no-passthrough", "wsl"] {
            assert!(
                !m.is_xfail(
                    &decl(&["id:examine-both-forms-agree-on-gpu"]),
                    &cap(host),
                    HardwareMode::Real
                ),
                "examine-08 must run, not xfail, on the {host} host"
            );
        }
    }

    /// EAI-8031's row (Windows lane cold-downloading its HF checkpoint every
    /// scenario, racing serve readiness) is resolved by wiring `HF_HOME` into
    /// the Windows lane the same way every Linux lane already has it — not by
    /// this test, which only guards against a silent regression. Deleting the
    /// row's own scoping tests alongside the row left nothing to fail if
    /// someone re-added it without re-diagnosing the underlying cause; this
    /// makes reintroducing it a deliberate decision instead of a copy-paste.
    #[test]
    fn hf_checkpoint_serve_has_no_xfail_on_windows_gpu_hosts() {
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        assert!(!m.is_xfail(
            &decl(&["id:serve-hf-checkpoint-inference"]),
            &cap("strix-windows"),
            HardwareMode::Real
        ));
    }

    /// The two rows for the Windows Lemonade backend problems (written while 11.5.1
    /// was pinned, kept until a nightly shows them stale) apply to native
    /// Windows with lemonade and to nothing else: not to Linux hosts (including one whose
    /// default engine is vLLM, where the engine named is what decides), and they are not
    /// `flaky` (an XPASS means the cause is gone and the row is stale). Only serve-06's
    /// row sets `serve_timeout_secs`, so the known-bad Windows serve stops waiting out the
    /// scenario's 2400s tag.
    #[test]
    fn lemonade_alignment_rows_apply_only_to_native_windows_with_lemonade() {
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        for id in [
            "runtime-lemonade-backend-alignment-reported",
            "serve-large-model-inference",
        ] {
            let tag = format!("id:{id}");
            let lemonade = decl(&[&tag, "requires-gpu", "requires-engine:lemonade"]);
            assert!(
                m.is_xfail(&lemonade, &cap("strix-windows"), HardwareMode::Real),
                "{id}"
            );
            for linux in ["strix-ubuntu", "mi300x", "wsl2"] {
                assert!(
                    !m.is_xfail(&lemonade, &cap(linux), HardwareMode::Real),
                    "{id} on {linux}"
                );
            }
            // Same Windows host, other engine: the row is about lemonade.
            let vllm = decl(&[&tag, "requires-gpu", "requires-engine:vllm"]);
            assert!(
                !m.is_xfail(&vllm, &cap("strix-windows"), HardwareMode::Real),
                "{id} vllm"
            );
            let entries = m.entries_for(id);
            assert_eq!(entries.len(), 1, "{id}");
            assert!(!entries[0].flaky, "{id} is deterministic");
        }
        assert_eq!(
            m.entries_for("runtime-lemonade-backend-alignment-reported")[0].serve_timeout_secs,
            None
        );
        // serve-06's row shortens the wait on the failing host and nowhere else: the
        // harness hands the row's window on native Windows, and still the 2400s the
        // feature file asks for on a host where the scenario is expected to pass.
        let tags = feature_tags(
            include_str!("../features/model_serving.feature"),
            "serve-large-model-inference",
        );
        let decl = ScenarioDecl::from_tags(&tags);
        assert_eq!(
            m.serve_timeout_override(&decl, &cap("strix-windows"), HardwareMode::Real),
            Some(600)
        );
        assert_eq!(
            m.serve_timeout_override(&decl, &cap("strix-ubuntu"), HardwareMode::Real),
            Some(2400)
        );
    }

    /// runtime-33's row (ROCMAI-1318) is for the Linux Lemonade lanes only: the
    /// scenario passes on both Strix Halo Windows lanes, which stay strict, and
    /// a host whose engine is not lemonade is not covered. Deterministic, so not
    /// `flaky`: an XPASS means the cause is gone and the row is stale.
    #[test]
    fn runtime_33_is_expected_to_fail_on_linux_lemonade_hosts_and_nowhere_else() {
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        let id = "runtime-lemonade-backend-alignment-failure-remembered";
        let tag = format!("id:{id}");
        let lemonade = decl(&[&tag, "requires-gpu", "requires-engine:lemonade"]);
        let vllm = decl(&[&tag, "requires-gpu", "requires-engine:vllm"]);
        assert!(m.is_xfail(&lemonade, &cap("strix-ubuntu"), HardwareMode::Real));
        assert!(!m.is_xfail(&lemonade, &cap("strix-windows"), HardwareMode::Real));
        assert!(!m.is_xfail(&vllm, &cap("strix-ubuntu"), HardwareMode::Real));
        let entries = m.entries_for(id);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].bug, "ROCMAI-1318");
        assert!(!entries[0].flaky);
    }

    #[test]
    fn serve_timeout_override_prefers_the_row_and_needs_an_id() {
        let m = Expectations::parse(
            r#"
[["serve-stop-leaves-no-background-helper"]]
when = { effective_engine = "lemonade", os = "linux" }
bug = "ROCMAI-898"
reason = "Lemonade managed serve never exposes the model."
serve_timeout_secs = 90
flaky = true
"#,
        )
        .unwrap();
        // The row says 90s on this host; a `@serve-timeout` tag must not lengthen a
        // known-bug serve back to the full window.
        let tagged = decl(&[
            "id:serve-stop-leaves-no-background-helper",
            "requires-engine:lemonade",
            "serve-timeout:2400",
        ]);
        assert_eq!(
            m.serve_timeout_override(&tagged, &cap("strix-ubuntu"), HardwareMode::Real),
            Some(90)
        );
        // The engine pin decides which engine the row is matched against, so a
        // host whose default is vLLM (MI300X) still gets the lemonade row's wait.
        assert_eq!(
            m.serve_timeout_override(&tagged, &cap("mi300x"), HardwareMode::Real),
            Some(90)
        );
        // Where no row matches the host, the tag is what lengthens the wait.
        assert_eq!(
            m.serve_timeout_override(&tagged, &cap("strix-windows"), HardwareMode::Real),
            Some(2400)
        );
        // No `@id:` tag, nothing to look up: the step default stays.
        let anonymous = decl(&["requires-engine:lemonade"]);
        assert_eq!(
            m.serve_timeout_override(&anonymous, &cap("strix-ubuntu"), HardwareMode::Real),
            None
        );
    }

    /// The id each scenario in `text` resolves to, read the way `scenarios_of`
    /// in `tests/feature_naming.rs` reads them and `ScenarioDecl::from_tags`
    /// resolves them at runtime: tag lines only, so an `@id:` inside a `#`
    /// comment cannot vouch for a row, and the last `@id:` above a `Scenario:`
    /// wins, so a shadowed id names no scenario and cannot hide an orphan row.
    fn resolved_scenario_ids(text: &str) -> std::collections::BTreeSet<String> {
        let mut ids = std::collections::BTreeSet::new();
        let mut pending_id = None;
        for line in text.lines().map(str::trim) {
            if line.starts_with('@') {
                for id in line
                    .split_whitespace()
                    .filter_map(|tag| tag.strip_prefix("@id:"))
                {
                    pending_id = Some(id.to_owned());
                }
            } else if line.starts_with("Scenario:") || line.starts_with("Scenario Outline:") {
                ids.extend(pending_id.take());
            }
        }
        ids
    }

    #[test]
    fn a_commented_out_id_does_not_declare_a_scenario() {
        let ids = resolved_scenario_ids(
            "  # @id:ghost
  @requires-os:linux @id:real
  Scenario: x
",
        );
        assert!(ids.contains("real"), "{ids:?}");
        assert!(!ids.contains("ghost"), "{ids:?}");
    }

    #[test]
    fn a_shadowed_id_does_not_declare_a_scenario() {
        // Two `@id:` tags on one scenario resolve to the last, as in
        // `ScenarioDecl::from_tags`; the first names nothing at runtime.
        let ids = resolved_scenario_ids(
            "  @id:shadowed
  @id:winner
  Scenario: x
",
        );
        assert!(ids.contains("winner"), "{ids:?}");
        assert!(!ids.contains("shadowed"), "{ids:?}");
        // An id with no `Scenario:` under it is not a scenario's either.
        let ids = resolved_scenario_ids(
            "  @id:dangling
",
        );
        assert!(ids.is_empty(), "{ids:?}");
    }

    /// Every `.feature` file the suite runs.
    ///
    /// `features/` is flat, as `scenarios_of` in `tests/feature_naming.rs` also
    /// assumes. This refuses to run, rather than quietly cover less, if that
    /// stops being true: a subdirectory would vanish from every check below.
    fn feature_files() -> Vec<std::path::PathBuf> {
        feature_files_in(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("features"))
    }

    /// The scan itself, split out so the refusals can be driven against a
    /// temporary tree; against the real `features/` they fire only if someone
    /// breaks the repository. `feature_files_in` in `tests/feature_naming.rs` and
    /// `scan_dir` in `tests/escape_steps.rs` are its twins and must keep the same
    /// shape: a `.feature` file with no stem has
    /// no extension, so the `Path::extension` test below and a `.feature` suffix
    /// test would disagree about it.
    fn feature_files_in(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir).expect("no features directory") {
            let path = entry.expect("unreadable features directory entry").path();
            assert!(
                !path.is_dir(),
                "features/ has grown a subdirectory ({}), which this scan does not descend \
                 into: make it recursive, here and in tests/feature_naming.rs and \
                 tests/escape_steps.rs, before moving any .feature file into one",
                path.display()
            );
            if path.extension().is_some_and(|ext| ext == "feature") {
                paths.push(path);
            }
        }
        assert!(
            !paths.is_empty(),
            "found no .feature files in {}",
            dir.display()
        );
        paths
    }

    #[test]
    fn the_feature_scan_takes_the_flat_files_it_finds() {
        let dir = tempfile::tempdir().expect("no temp dir");
        std::fs::write(dir.path().join("a.feature"), "Feature: a\n").unwrap();
        std::fs::write(dir.path().join("notes.md"), "ignored\n").unwrap();
        // No extension, so neither this scan nor its twin takes it.
        std::fs::write(dir.path().join(".feature"), "not a feature file\n").unwrap();
        let found = feature_files_in(dir.path());
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].ends_with("a.feature"), "{found:?}");
    }

    #[test]
    #[should_panic(expected = "found no .feature files")]
    fn the_feature_scan_refuses_a_directory_with_no_feature_files() {
        // A non-`.feature` file on purpose: what is refused is an empty result,
        // not only an empty directory.
        let dir = tempfile::tempdir().expect("no temp dir");
        std::fs::write(dir.path().join("notes.md"), "ignored\n").unwrap();
        let _ = feature_files_in(dir.path());
    }

    #[test]
    #[should_panic(expected = "has grown a subdirectory")]
    fn the_feature_scan_refuses_a_subdirectory_rather_than_skipping_it() {
        let dir = tempfile::tempdir().expect("no temp dir");
        std::fs::write(dir.path().join("a.feature"), "Feature: a\n").unwrap();
        std::fs::create_dir(dir.path().join("nested")).unwrap();
        let _ = feature_files_in(dir.path());
    }

    /// A row whose scenario was renamed or deleted never matches anything, so it
    /// can neither xfail nor go stale: it sits there stating a bug nothing
    /// measures. Resolution is keyed from the scenario to this file, never the
    /// other way, so nothing at runtime notices; this does.
    #[test]
    fn every_expectation_row_names_a_scenario_that_exists() {
        let mut scenario_ids = std::collections::BTreeSet::new();
        for path in feature_files() {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("could not read {}: {e}", path.display()));
            scenario_ids.extend(resolved_scenario_ids(&text));
        }
        assert!(
            !scenario_ids.is_empty(),
            "read no `@id:` tags at all, so this check would pass vacuously"
        );
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        let declared: Vec<&str> = m.declared_ids().collect();
        assert!(
            !declared.is_empty(),
            "expectations.toml declared no rows at all, so this check would pass vacuously"
        );
        let orphans: Vec<&str> = declared
            .iter()
            .copied()
            .filter(|id| !scenario_ids.contains(*id))
            .collect();
        assert!(
            orphans.is_empty(),
            "expectations.toml declares rows for scenarios that no longer exist: {orphans:?}\n\
             Delete the row, or fix the id if the scenario was renamed."
        );
    }

    /// What one feature file claims about expected failures.
    struct FailureClaims {
        /// Scenario ids introduced by a comment block saying "Expected to FAIL".
        ids: Vec<String>,
        /// 1-indexed lines whose claim reached no scenario id.
        unbound: Vec<usize>,
    }

    /// Scan one feature file for "Expected to FAIL" claims.
    ///
    /// A scenario is written comment block, tag line(s), `Scenario:`, and the
    /// block is contiguous with the tags it introduces, so a blank line ends a
    /// claim's reach: a file header, or a note in a previous scenario's body,
    /// describes something other than whatever comes next.
    ///
    /// A claim that reaches no id is reported, not dropped. Dropping it is how a
    /// scenario would leave this check's coverage unnoticed: one blank line
    /// between the comment and its tag line is enough.
    ///
    /// Line-shaped, not a Gherkin parse, and narrower than it looks: it reads
    /// the phrase only on `#` comment lines (the same phrase on any other line
    /// is not inspected), and treats `Scenario:`/`Scenario Outline:` as the only
    /// block terminators, so a claim in a `Background:` block with no blank line
    /// before the next scenario's tags binds to that scenario. What it
    /// guarantees is that a `#` claim followed by a blank line, or by no
    /// scenario id, is reported as unbound.
    fn claimed_failure_ids(text: &str) -> FailureClaims {
        let (mut ids, mut unbound) = (Vec::new(), Vec::new());
        let (mut claim_lines, mut pending_ids): (Vec<usize>, Vec<String>) =
            (Vec::new(), Vec::new());
        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                // Clearing `pending_ids` as well means a blank line between a
                // tag line and its `Scenario:` drops the ids, and the claim
                // above them is then reported as unbound.
                unbound.append(&mut claim_lines);
                pending_ids.clear();
            } else if line.starts_with('#') {
                if line.contains("Expected to FAIL") {
                    claim_lines.push(index + 1);
                }
            } else if line.starts_with('@') {
                pending_ids.extend(
                    line.split_whitespace()
                        .filter_map(|tag| tag.strip_prefix("@id:"))
                        .map(str::to_owned),
                );
            } else if line.starts_with("Scenario:") || line.starts_with("Scenario Outline:") {
                if !claim_lines.is_empty() {
                    if pending_ids.is_empty() {
                        unbound.append(&mut claim_lines);
                    } else {
                        ids.extend(pending_ids.iter().cloned());
                    }
                }
                claim_lines.clear();
                pending_ids.clear();
            }
        }
        unbound.append(&mut claim_lines);
        FailureClaims { ids, unbound }
    }

    #[test]
    fn a_contiguous_comment_block_binds_to_its_scenario() {
        let claims = claimed_failure_ids(
            "Feature: f\n\
             \n\
             \x20 # Expected to FAIL. The thing is broken.\n\
             \x20 @id:thing-is-broken\n\
             \x20 Scenario: f-01 - The thing works\n\
             \x20   Given a thing\n",
        );
        assert_eq!(claims.ids, ["thing-is-broken"]);
        assert!(claims.unbound.is_empty(), "{:?}", claims.unbound);
    }

    #[test]
    fn a_file_header_mentioning_the_phrase_condemns_no_scenario() {
        let claims = claimed_failure_ids(
            "# Historical note: f-01 was once Expected to FAIL.\n\
             \n\
             Feature: f\n\
             \n\
             \x20 @id:thing-works\n\
             \x20 Scenario: f-01 - The thing works\n",
        );
        assert!(claims.ids.is_empty(), "{:?}", claims.ids);
        assert_eq!(claims.unbound, [1]);
    }

    #[test]
    fn a_comment_a_blank_line_from_its_tag_is_reported_not_dropped() {
        let claims = claimed_failure_ids(
            "Feature: f\n\
             \n\
             \x20 # Expected to FAIL. The thing is broken.\n\
             \n\
             \x20 @id:thing-is-broken\n\
             \x20 Scenario: f-01 - The thing works\n",
        );
        assert!(claims.ids.is_empty(), "{:?}", claims.ids);
        assert_eq!(claims.unbound, [3]);
    }

    #[test]
    fn a_claim_does_not_inherit_a_stale_id_from_across_a_blank_line() {
        // Pins the `pending_ids.clear()` half of the blank-line arm: without it
        // `stale-id` would still be pending when the claim below is bound, and
        // the claim would be attributed to a scenario it says nothing about.
        let claims = claimed_failure_ids(
            "Feature: f\n\
             \n\
             \x20 @id:stale-id\n\
             \n\
             \x20 # Expected to FAIL. The thing is broken.\n\
             \x20 Scenario: f-01 - The thing works\n",
        );
        assert!(claims.ids.is_empty(), "{:?}", claims.ids);
        assert_eq!(claims.unbound, [5]);
    }

    #[test]
    fn a_claim_dangling_at_end_of_file_is_reported_not_dropped() {
        // The flush after the loop, which the other cases never reach.
        let claims = claimed_failure_ids(
            "Feature: f\n\
             \n\
             \x20 # Expected to FAIL. The thing is broken.\n\
             \x20 @id:thing-is-broken\n",
        );
        assert!(claims.ids.is_empty(), "{:?}", claims.ids);
        assert_eq!(claims.unbound, [3]);
    }

    /// The inverse orphan: a scenario whose comment still says "Expected to
    /// FAIL" after its row was deleted.
    ///
    /// `expectations.toml` owns that state, but the feature files restate it in
    /// prose, and prose does not move when a row does. When a bug is fixed the
    /// harness flips correctly and silently, leaving a comment that tells the
    /// next reader the opposite of what the suite now enforces.
    #[test]
    fn every_expected_to_fail_comment_still_has_a_row() {
        let mut claimed = Vec::new();
        let mut unbound = Vec::new();
        for path in feature_files() {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("could not read {}: {e}", path.display()));
            let scan = claimed_failure_ids(&text);
            claimed.extend(scan.ids);
            unbound.extend(
                scan.unbound
                    .into_iter()
                    .map(|number| format!("{}:{number}", path.display())),
            );
        }
        // A claim that reaches no scenario id means that scenario is outside
        // this check's coverage; naming the comment's own file and line sends
        // the reader to it rather than to whatever scenario follows.
        assert!(
            unbound.is_empty(),
            "these lines say 'Expected to FAIL' but bind to no scenario id, so the scenario they \
             describe is not covered by this check: {unbound:?}\n\
             A claim reaches only the tag line directly beneath it, with no blank line in \
             between. Move the comment against its tag line, or reword it if it is not a claim \
             about a specific scenario."
        );
        // `claimed` is not asserted non-empty: a suite with no open known-bug
        // comment is healthy, so an empty set is legitimate. What keeps the scan
        // itself honest is the `claimed_failure_ids` tests above.
        let m = Expectations::parse(include_str!("../expectations.toml")).unwrap();
        let declared: std::collections::BTreeSet<&str> = m.declared_ids().collect();
        let lying: Vec<&String> = claimed
            .iter()
            .filter(|id| !declared.contains(id.as_str()))
            .collect();
        assert!(
            lying.is_empty(),
            "these scenarios still say 'Expected to FAIL' but have no expectations row, so the \
             comment asserts the opposite of what the suite enforces: {lying:?}\n\
             Delete the comment along with the row: the bug it described is fixed, and the \
             scenario now guards the fix."
        );
    }

    #[test]
    fn glob_matches_family() {
        assert!(glob_match("gfx94*", "gfx942"));
        assert!(glob_match("*dcgpu", "gfx94X-dcgpu"));
        assert!(!glob_match("gfx94*", "gfx1151"));
        assert!(glob_match("gfx1151", "gfx1151"));
    }

    #[test]
    fn hardware_mode_defaults_to_simulated_and_rejects_typos() {
        assert_eq!(HardwareMode::parse(None), Ok(HardwareMode::Simulated));
        assert_eq!(HardwareMode::parse(Some("")), Ok(HardwareMode::Simulated));
        assert_eq!(
            HardwareMode::parse(Some("simulated")),
            Ok(HardwareMode::Simulated)
        );
        assert_eq!(HardwareMode::parse(Some("real")), Ok(HardwareMode::Real));
        // A misspelt `real` must not quietly fall back to simulated, which would
        // skip every real-GPU scenario on that lane and still report green.
        let err = HardwareMode::parse(Some("Real ")).unwrap_err();
        assert!(err.contains("E2E_HARDWARE"), "{err}");
        assert!(HardwareMode::parse(Some("gpu")).is_err());
    }

    #[test]
    fn requires_real_gpu_implies_requires_gpu() {
        let d = decl(&["@id:x", "@requires-real-gpu"]);
        assert!(d.requires_real_gpu);
        assert!(d.requires_gpu);
        assert!(!decl(&["id:x", "requires-gpu"]).requires_real_gpu);
    }

    #[test]
    fn requires_real_gpu_runs_only_on_real_hardware_with_a_gpu() {
        let m = Expectations::default();
        let d = decl(&["id:x", "requires-real-gpu"]);
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };

        // Simulated (the default) skips it even on a GPU host, naming the switch.
        match resolve(&d, &cap("mi300x"), &m, Included::default()) {
            Expectation::Skip { reason } => {
                assert!(reason.contains("E2E_HARDWARE=real"), "{reason}");
            }
            other => panic!("expected skip, got {other:?}"),
        }
        // Real hardware with a GPU runs it.
        assert_eq!(
            resolve(&d, &cap("mi300x"), &m, real),
            Expectation::ExpectPass
        );
        // Real mode does not conjure a GPU: the ordinary GPU gate still applies.
        match resolve(&d, &cap("mock"), &m, real) {
            Expectation::Skip { reason } => {
                assert!(reason.contains("requires an AMD GPU"), "{reason}");
            }
            other => panic!("expected skip, got {other:?}"),
        }
    }

    /// The GPU gate holds the implication itself, not only `from_tags`: a
    /// declaration whose `requires_gpu` was left false still skips on a host
    /// without a GPU, even with real hardware opted into.
    #[test]
    fn requires_real_gpu_alone_still_needs_a_gpu_on_the_host() {
        let m = Expectations::default();
        let mut d = decl(&["id:x", "requires-real-gpu"]);
        d.requires_gpu = false;
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        match resolve(&d, &cap("mock"), &m, real) {
            Expectation::Skip { reason } => {
                assert!(reason.contains("requires an AMD GPU"), "{reason}");
            }
            other => panic!("expected skip, got {other:?}"),
        }
    }

    /// The switch only gates `@requires-real-gpu`: an ordinary scenario, and a
    /// `@requires-gpu` one, resolve the same in either mode.
    #[test]
    fn hardware_mode_leaves_other_scenarios_alone() {
        let m = Expectations::default();
        let real = Included {
            hardware: HardwareMode::Real,
            ..Included::default()
        };
        for tags in [&["id:plain"][..], &["id:gpu", "requires-gpu"][..]] {
            let d = decl(tags);
            for host in ["mock", "mi300x"] {
                assert_eq!(
                    resolve(&d, &cap(host), &m, Included::default()),
                    resolve(&d, &cap(host), &m, real),
                    "{tags:?} on {host}"
                );
            }
        }
    }

    /// The pre-warm recorded that vLLM cannot be installed into the runtime
    /// (the unpinned nightly SDK has no vLLM wheels yet): the scenarios that
    /// would serve with vLLM are not applicable, and nothing else changes.
    #[test]
    fn an_engine_the_prewarm_could_not_install_makes_its_scenarios_not_applicable() {
        let m = eai7333_matrix();
        let included = Included {
            nightly: false,
            lifecycle: false,
            docker: false,
            merge_queue: false,
            hardware: HardwareMode::Simulated,
        };
        let mut mi300x = cap("mi300x");
        let vllm_serve = decl(&["id:serve-default-engine-inference", "requires-gpu"]);
        let not_serving = decl(&["id:runtime-x"]);
        // A GPU scenario that only needs the GPU is not a vLLM scenario.
        let gpu_only = decl(&["id:examine-detects-gpu", "requires-gpu"]);
        // What does start one: a vLLM pin whatever the id says, and the id
        // groups that serve, benchmark or chat on the host's default engine.
        let pinned = decl(&[
            "id:runtime-torch-alignment-opt-out",
            "requires-gpu",
            "requires-engine:vllm",
        ]);
        let bench = decl(&["id:bench-vllm-throughput", "requires-gpu"]);
        let chat = decl(&["id:chat-reply", "requires-gpu"]);
        assert!(!matches!(
            resolve(&vllm_serve, &mi300x, &m, included),
            Expectation::Skip { .. }
        ));

        mi300x.engine_not_applicable = Some("vllm has no build for this SDK".to_owned());

        let Expectation::Skip { reason } = resolve(&vllm_serve, &mi300x, &m, included) else {
            panic!("a vLLM scenario must be skipped");
        };
        assert!(
            reason.contains("vllm has no build for this SDK"),
            "{reason}"
        );
        assert_eq!(
            resolve(&gpu_only, &mi300x, &m, included),
            Expectation::ExpectPass,
            "a GPU scenario that starts no server still runs"
        );
        for starts_a_server in [&pinned, &bench, &chat] {
            assert!(
                matches!(
                    resolve(starts_a_server, &mi300x, &m, included),
                    Expectation::Skip { .. }
                ),
                "{:?} starts a vLLM server and must be skipped",
                starts_a_server.id
            );
        }
        // A scenario that does not serve with vLLM is untouched, on the same host.
        assert_eq!(
            resolve(&not_serving, &mi300x, &m, included),
            Expectation::ExpectPass
        );
        let lemonade = decl(&[
            "id:serve-lemonade-x",
            "requires-gpu",
            "requires-engine:lemonade",
        ]);
        assert_eq!(
            resolve(&lemonade, &mi300x, &m, included),
            Expectation::ExpectPass
        );
    }

    /// The not-applicable skip is for scenarios that serve with a real vLLM,
    /// which is what `requires-gpu` says. The feature files also hold `serve-`,
    /// `bench-` and `chat-` scenarios without it, which run against a mock
    /// server; an engine the pre-warm could not install must not skip those.
    #[test]
    fn an_engine_the_prewarm_could_not_install_leaves_mock_scenarios_alone() {
        let m = eai7333_matrix();
        let included = Included {
            nightly: false,
            lifecycle: false,
            docker: false,
            merge_queue: false,
            hardware: HardwareMode::Simulated,
        };
        let mut mi300x = cap("mi300x");
        mi300x.engine_not_applicable = Some("vllm has no build for this SDK".to_owned());

        // Their ids put them in the groups that start a model server, and the
        // host defaults to vLLM: only the missing `requires-gpu` keeps them out.
        for id in [
            "id:serve-short-name-expansion",
            "id:bench-load-reports-throughput",
            "id:chat-served-model-discoverable",
        ] {
            let mock = decl(&[id]);
            assert!(!mock.requires_gpu);
            assert!(mock.starts_a_model_server(), "{id} must look like a server");
            assert!(mock.effective_engine(&mi300x).eq_ignore_ascii_case("vllm"));
            assert_eq!(
                resolve(&mock, &mi300x, &m, included),
                Expectation::ExpectPass,
                "{id} runs against a mock and is not made not-applicable by the engine"
            );
            // The same scenario with `requires-gpu` is the one that is skipped.
            let real = decl(&[id, "requires-gpu"]);
            assert!(
                matches!(
                    resolve(&real, &mi300x, &m, included),
                    Expectation::Skip { .. }
                ),
                "{id} with requires-gpu serves with the real engine and must be skipped"
            );
        }
    }

    /// chat-06 has a vLLM-keyed expected-failure row. Where the mock backs the
    /// scenario the real engine never runs, so the row must not apply (it would
    /// be a stale XPASS); with a real engine the row still applies. Each clause
    /// of the guard in `resolve` has a case that fails if it is dropped.
    #[test]
    fn engine_keyed_xfail_row_is_ignored_where_the_mock_backs_the_scenario() {
        let m = Expectations::parse(
            r#"
[["chat-tool-definitions-accepted"]]
when = { effective_engine = "vllm" }
bug = "EAI-7223"
reason = "tool definitions rejected"
serve_timeout_secs = 30

[["chat-host-keyed"]]
when = { os = "linux" }
bug = "EAI-1"
reason = "a bug on this host, whatever the engine"
serve_timeout_secs = 30

[["examine-engine-keyed"]]
when = { effective_engine = "vllm" }
bug = "EAI-2"
reason = "a row on a scenario that starts no server"
serve_timeout_secs = 30

[["serve-real-lemonade"]]
when = { effective_engine = "lemonade" }
bug = "EAI-3"
reason = "a real serve with the engine the lane still has"
serve_timeout_secs = 30
"#,
        )
        .unwrap();
        let included = Included {
            nightly: false,
            lifecycle: false,
            docker: false,
            merge_queue: false,
            // Real hardware, so the mock backs the background model only where
            // the host itself calls for it; a simulated run always mocks it
            // (`an_engine_row_is_passed_over_where_a_simulated_run_mocks_the_background_model`).
            hardware: HardwareMode::Real,
        };
        let engine_keyed = decl(&["id:chat-tool-definitions-accepted"]);
        let host_keyed = decl(&["id:chat-host-keyed"]);
        let no_server = decl(&["id:examine-engine-keyed"]);
        assert!(!no_server.starts_a_model_server());
        let real_serve = decl(&[
            "id:serve-real-lemonade",
            "requires-gpu",
            "requires-engine:lemonade",
        ]);
        // Whether `resolve` expects the scenario to fail, with the two other
        // readers of the same rows held to the same answer: `is_xfail` (the
        // retry budget the steps spend) and `serve_timeout_for` (the readiness
        // window; every row above sets one, so a row in force shows as `Some`).
        let is_xfail = |d: &ScenarioDecl, c: &HostCapability| {
            let resolved = matches!(resolve(d, c, &m, included), Expectation::ExpectXfail { .. });
            assert_eq!(
                m.is_xfail(d, c, included.hardware),
                resolved,
                "is_xfail vs resolve for {:?}",
                d.id
            );
            assert_eq!(
                m.serve_timeout_for(d, c, included.hardware),
                resolved.then_some(30),
                "serve_timeout_for vs resolve for {:?}",
                d.id
            );
            resolved
        };

        // A real engine: every row applies.
        let mut mi300x = cap("mi300x");
        assert!(is_xfail(&engine_keyed, &mi300x));
        assert!(is_xfail(&host_keyed, &mi300x));
        assert!(is_xfail(&no_server, &mi300x));
        assert!(is_xfail(&real_serve, &mi300x));

        // The pre-warm recorded vLLM as not applicable: the mock backs the
        // scenario, and only the row keyed on the engine goes.
        mi300x.engine_not_applicable = Some("vllm has no build for this SDK".to_owned());
        assert!(mi300x.backs_background_model_with_mock());
        assert_eq!(
            resolve(&engine_keyed, &mi300x, &m, included),
            Expectation::ExpectPass
        );
        // The other two readers of the row agree: the steps give the scenario
        // the expect-pass retry budget and the full readiness window.
        assert!(!m.is_xfail(&engine_keyed, &mi300x, HardwareMode::Real));
        assert_eq!(
            m.serve_timeout_for(&engine_keyed, &mi300x, HardwareMode::Real),
            None
        );
        assert!(!is_xfail(&engine_keyed, &mi300x));
        // Not engine-keyed: `entry.when.effective_engine.is_some()`.
        assert!(is_xfail(&host_keyed, &mi300x));
        // Starts no server: `decl.starts_a_model_server()`.
        assert!(is_xfail(&no_server, &mi300x));
        // `requires-gpu` serves with the real engine: `!decl.requires_gpu`.
        assert!(is_xfail(&real_serve, &mi300x));

        // No usable GPU, though the gfx target says vLLM (an empty visibility
        // mask, a WSL driver that is not ready): the mock backs it too, with
        // `engine_not_applicable` unset, which is why the guard asks
        // `backs_background_model_with_mock` and not the field.
        let mut no_gpu = cap("mi300x");
        no_gpu.has_amd_gpu = false;
        assert!(no_gpu.engine_not_applicable.is_none());
        assert!(no_gpu.backs_background_model_with_mock());
        assert_eq!(
            resolve(&engine_keyed, &no_gpu, &m, included),
            Expectation::ExpectPass
        );
        assert!(!is_xfail(&engine_keyed, &no_gpu));
        assert!(is_xfail(&host_keyed, &no_gpu));
    }
}
