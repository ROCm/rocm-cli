// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Sidecar schema and parsing: the `platform.json` manifest (host capability,
//! component versions, per-scenario expectations), the `commands.jsonl` record
//! of `rocm` invocations and the `queue-hardware.json` record of the worker that
//! took a pull request's queue lane, all read from beside a platform's
//! `report.json`.

use std::path::Path;

use serde::Deserialize;

/// One recorded `rocm` invocation from a platform's `commands.jsonl` sidecar.
#[derive(Deserialize)]
pub(crate) struct CommandRecord {
    pub(crate) scenario: Option<String>,
    pub(crate) subcommand: String,
    /// Full command as executed (e.g. "rocm serve Qwen/... --engine vllm").
    /// Falls back to `subcommand` for older artifacts that predate this field.
    #[serde(default)]
    pub(crate) command: Option<String>,
    #[serde(default)]
    pub(crate) engine: Option<String>,
    /// True when `engine` was the CLI's own default choice (no `--engine` flag),
    /// so the report can show it as "<engine> (default)".
    #[serde(default)]
    pub(crate) engine_is_default: bool,
}

/// Read a platform's `commands.jsonl` (sibling of `report.json`). Missing file =
/// no records (older artifacts, or a platform that recorded none).
pub(super) fn parse_commands(json_path: &Path) -> Vec<CommandRecord> {
    let path = json_path.with_file_name("commands.jsonl");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// The `platform.json` sidecar written by the harness: the probed host
/// capability plus every scenario's resolved expectation (including skips, which
/// never appear in `report.json`). This is the source of truth for a platform's
/// identity and for the expected-vs-actual reconciliation.
#[derive(Deserialize)]
pub(super) struct PlatformManifest {
    #[serde(default)]
    pub(super) platform_slug: String,
    #[serde(default)]
    pub(super) capability: Option<ManifestCapability>,
    /// Component versions (OS/ROCm/vLLM/lemonade); absent in older artifacts.
    #[serde(default)]
    pub(super) versions: PlatformVersions,
    /// Why the harness's post-run lane check failed the run (for example "0
    /// scenarios executed"); absent when it passed, and in older artifacts.
    #[serde(default)]
    pub(super) lane_failure: Option<String>,
    /// Every command of the `rocm` binary under test, each as the `rocm <words>`
    /// form `commands.jsonl` signatures take, read from that binary's own help by
    /// the harness. The denominator of the command coverage, whatever the run
    /// did or did not invoke; absent in older artifacts.
    #[serde(default)]
    pub(super) command_surface: Vec<String>,
    #[serde(default)]
    pub(super) expectations: Vec<ManifestExpectation>,
}

#[derive(Deserialize)]
pub(super) struct ManifestCapability {
    #[serde(default)]
    pub(super) effective_serve_engine: String,
}

/// Per-platform component versions, mirrored from the harness `platform.json`.
/// All optional — a source not present on a platform is simply omitted.
#[derive(Deserialize, Default, Clone)]
pub(super) struct PlatformVersions {
    #[serde(default)]
    pub(super) os: Option<String>,
    #[serde(default)]
    pub(super) rocm: Option<String>,
    #[serde(default)]
    pub(super) vllm: Option<String>,
    #[serde(default)]
    pub(super) lemonade: Option<String>,
    /// Release channel ("release" | "nightly") the platform's active runtime was
    /// installed under. `None` on artifacts predating the field, or when no
    /// managed runtime was active — those render as a single unlabelled column.
    #[serde(default)]
    pub(super) channel: Option<String>,
    /// Exact GFX target the active runtime was installed for. `None` on
    /// artifacts predating the field or for a runtime that records none.
    #[serde(default)]
    pub(super) gfx_target: Option<String>,
    /// Package source the active runtime was installed from: index URL plus
    /// source layout generation, as the runtime's own record has it.
    #[serde(default)]
    pub(super) source: Option<String>,
}

/// Join the present parts with " · ", skipping absent ones.
fn join_parts<const N: usize>(parts: [Option<String>; N]) -> String {
    parts.into_iter().flatten().collect::<Vec<_>>().join(" · ")
}

impl PlatformVersions {
    /// "GFX gfx1100 · source <url> (<generation>)" for the summary-matrix
    /// Platform cell, skipping what is unknown. Empty when neither is known.
    pub(super) fn provenance(&self) -> String {
        join_parts([
            self.gfx_target.as_deref().map(|v| format!("GFX {v}")),
            self.source.as_deref().map(|v| format!("source {v}")),
        ])
    }

    /// Rendered "os X · ROCm Y · vLLM Z · lemonade W" line for a column heading,
    /// skipping absent components. Empty when nothing is known.
    pub(super) fn summary(&self) -> String {
        join_parts([
            self.os.as_deref().map(|v| format!("OS {v}")),
            self.rocm.as_deref().map(|v| format!("ROCm {v}")),
            self.vllm.as_deref().map(|v| format!("vLLM {v}")),
            self.lemonade.as_deref().map(|v| format!("lemonade {v}")),
        ])
    }

    /// The software-stack versions (ROCm/vLLM/lemonade, WITHOUT the OS — that goes
    /// in its own cell), for the summary-matrix Platform cell. Empty when none are
    /// known (e.g. mock, which has no installed runtime).
    pub(super) fn platform_stack(&self) -> String {
        join_parts([
            self.rocm.as_deref().map(|v| format!("ROCm {v}")),
            self.vllm.as_deref().map(|v| format!("vLLM {v}")),
            self.lemonade.as_deref().map(|v| format!("lemonade {v}")),
        ])
    }
}

/// One scenario's resolved expectation, keyed by its stable `@id`.
#[derive(Deserialize, Clone)]
pub(super) struct ManifestExpectation {
    pub(super) id: String,
    /// The `Feature:` this scenario belongs to. Absent in artifacts predating
    /// the grouped grid — see [`feature_of`](super::feature_of) for the fallback.
    #[serde(default)]
    pub(super) feature: String,
    /// The scenario's own name (`<key>-<NN> - <description>`), carrying the
    /// per-feature index rows are sorted by. Absent in older artifacts.
    #[serde(default)]
    pub(super) scenario: String,
    #[serde(default)]
    pub(super) effective_engine: String,
    /// "pass" | "xfail" | "skip".
    pub(super) expected: String,
    #[serde(default)]
    pub(super) bug: Option<String>,
    #[serde(default)]
    pub(super) reason: Option<String>,
    /// Non-deterministic known bug: an XPASS is expected and non-fatal.
    #[serde(default)]
    pub(super) flaky: bool,
}

/// What the queue recorded of the worker that took a pull request's lane
/// (`queue-hardware.json`, beside `report.json`): the GPU model, an id of
/// the worker (up to 8 hex digits of a hash of its name, which is not published) and the host driver
/// and ROCm versions from its labels. Every field is optional and is kept only if
/// it is a plain value, since the report prints them: the queue's files are not
/// trusted to hold nothing else.
#[derive(Deserialize)]
pub(super) struct QueueHardware {
    #[serde(default, deserialize_with = "null_as_empty")]
    model: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    worker: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    driver_version: String,
    #[serde(default, deserialize_with = "null_as_empty")]
    rocm_version: String,
}

/// A field the queue wrote as `null` reads as absent, as the gate's `// empty`
/// reads it, so one missing version does not cost the record its model.
fn null_as_empty<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

/// `value` if it is 1 to `max` characters of the allowed kind, else empty.
fn plain(value: &str, max: usize, allowed: impl Fn(char) -> bool) -> String {
    if (1..=max).contains(&value.len()) && value.chars().all(allowed) {
        value.to_owned()
    } else {
        String::new()
    }
}

impl QueueHardware {
    /// The GPU model, as a lane name (`mi350x`): lowercase letters, digits and
    /// hyphens, not starting or ending with a hyphen (the rule the gate's shell
    /// copies apply: `^[a-z0-9]([a-z0-9-]{0,18}[a-z0-9])?$`); `None` when absent
    /// or anything else.
    pub(super) fn model(&self) -> Option<String> {
        let model = plain(&self.model, 20, |c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'
        });
        (!model.is_empty() && !model.starts_with('-') && !model.ends_with('-')).then_some(model)
    }

    /// "queue worker 1a2b3c4d · host driver 6.14.14 · host ROCm 7.1.0" for
    /// the summary-matrix Platform cell, skipping what is not there. Empty when
    /// nothing is.
    pub(super) fn line(&self) -> String {
        // A version is numbers: it starts with a digit and holds no word of more
        // than 3 letters, which is where a name could be.
        let version = |v: &str| {
            let longest_word = v
                .split(|c: char| !c.is_ascii_alphabetic())
                .map(str::len)
                .max()
                .unwrap_or(0);
            if longest_word > 3 || !v.starts_with(|c: char| c.is_ascii_digit()) {
                return String::new();
            }
            plain(v, 64, |c| {
                c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '~' | ':' | '-')
            })
        };
        let worker = plain(&self.worker, 8, |c| c.is_ascii_hexdigit());
        let parts = [
            (!worker.is_empty()).then(|| format!("queue worker {worker}")),
            Some(version(&self.driver_version))
                .filter(|v| !v.is_empty())
                .map(|v| format!("host driver {v}")),
            Some(version(&self.rocm_version))
                .filter(|v| !v.is_empty())
                .map(|v| format!("host ROCm {v}")),
        ];
        join_parts(parts)
    }
}

/// Read a platform's `queue-hardware.json` (sibling of `report.json`). Missing or
/// unreadable = `None`: only a pull request's queue lane has one.
///
/// The consolidated report reads a `queue-hardware.json` beside any lane's
/// report, and another lane's results are written by the pull request's code
/// too, so a pull request could relabel that lane's row. The label sets the
/// row's platform and OS (`PlatformReport::load`), so it also moves the row in
/// the summary matrix and its column in the Command coverage table. No
/// pass/fail gate reads it, except that release readiness reads the
/// `(queue, advisory)` marker (`ADVISORY_QUEUE_MARKER`) of the platform cell
/// (`total_e2e_failures` in `xtask`'s `release_readiness.rs`), which a record
/// replaces (`pr_queue_platform` gives the label without it): a forged record
/// on an advisory lane drops the marker and counts that lane's failures as
/// blocking (fail-safe). The nightly's import of the queue's lanes copies only
/// `report.json`, `platform.json` and `commands.jsonl` (`REPORT_FILES` in
/// `xtask`'s `e2e_queue_import.rs`), so an imported lane has no record beside its
/// report and this path is not reached from it.
pub(super) fn parse_queue_hardware(json_path: &Path) -> Option<QueueHardware> {
    let path = json_path.with_file_name("queue-hardware.json");
    let text = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Read a platform's `platform.json` (sibling of `report.json`). Missing =
/// `None` (older artifacts predating the expectation system).
pub(super) fn parse_platform_manifest(json_path: &Path) -> Option<PlatformManifest> {
    let path = json_path.with_file_name("platform.json");
    let text = std::fs::read_to_string(&path).ok()?;
    serde_json::from_str(&text).ok()
}
