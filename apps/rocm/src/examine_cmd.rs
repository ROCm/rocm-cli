// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm examine`: the command handler (`examine`), which prints the human
//! report through `examine_report_text.rs`'s
//! `examine_human_report_with_examination` (the host probed once, as `--json`
//! does, so both documents come from one inspection), or with
//! `--json` the `ExamineJson` document built here — the `Examination`
//! verbatim plus an `ExamineJsonSummary` of what the CLI knows but the probe
//! cannot (`ExamineJson`, `ExamineJsonSummary`).
//!
//! The handler was relocated from `main.rs` (see `docs/architecture.md`) and
//! has since gained the host category: `ExamineJsonSummary::new` states it under
//! `summary`, and `examine` prints the notice after the human report. `examine`
//! is `pub(crate)`: `dispatch()` calls it
//! through the re-import `use crate::examine_cmd::examine;`. The two document
//! types have no user outside this module and stay private. No test calls
//! `examine` itself; the tests below build the document through
//! `ExamineJsonSummary::new`, the one place `summary.host_category` is set.

use anyhow::Result;
use rocm_core::{AppPaths, ExamineSummary, RocmCliConfig};

use crate::examine_report_text::examine_human_report_with_examination;
use crate::runtimes_cmd::{current_runtime_manifest, setup_runtime_paths};
use crate::therock;

/// The `--json` document.
///
/// `Examination` stays at the top level, verbatim: its field names deliberately
/// mirror `examine.py`'s dataclass so the JSON contract is identical, and moving
/// them would break every consumer written against it.
///
/// Everything the CLI knows but the probe cannot is added under `summary`. The
/// probe runs before any config is read, so it has no idea which engine this
/// host will serve on, whether an existing ROCm install was found, or where the
/// CLI keeps its files — all of which the human report prints. A tool reading
/// `--json` used to have to scrape that text to find out.
#[derive(serde::Serialize)]
struct ExamineJson<'a> {
    #[serde(flatten)]
    examination: &'a rocm_core::Examination,
    summary: ExamineJsonSummary<'a>,
}

/// The human report's own view, plus the few facts it derives from config while
/// rendering rather than storing on the summary.
#[derive(serde::Serialize)]
struct ExamineJsonSummary<'a> {
    #[serde(flatten)]
    host: &'a ExamineSummary,
    /// What kind of machine this is for using ROCm, the same value
    /// `rocm diagnose --json` states at its top level; `null` on a platform
    /// that is neither Linux, Windows nor WSL2. Here and not on the examination
    /// because `Examination`'s top-level fields mirror `examine.py` and are
    /// frozen (`examination_top_level_keys_match_examine_py_contract`).
    host_category: Option<rocm_core::HostCategory>,
    /// What the user configured — `None` means unset, exactly as the text form's
    /// `<platform default>` does. Distinct from `effective_default_engine`.
    configured_default_engine: Option<&'a str>,
    /// What `serve` will actually pick: the configured engine if there is one,
    /// else the host default. Mirrors `select_serve_engine`.
    effective_default_engine: &'a str,
    active_runtime_id: Option<&'a str>,
    active_runtime_key: Option<&'a str>,
    previous_runtime_key: Option<&'a str>,
    /// Where the active runtime lives, completing the `id`/`key`/`root` triple.
    /// Not derivable from the key: `install_root` is its own field on the
    /// manifest, and `install sdk --prefix`, `runtimes adopt` and `runtimes
    /// import` all set it freely.
    active_runtime_root: Option<String>,
    /// The folder setup was configured for, straight from config. Distinct from
    /// `active_runtime_root`, not a fallback for it: setup's folder can be a
    /// stale or removed install while a different runtime is active. Reachable
    /// without the registry, which is what makes it worth carrying — see
    /// `recover_setup_runtime_registration`, the write `--json` will not do.
    setup_runtime_root: Option<String>,
    /// The text form's sibling fact, derived from `setup_runtime_root` rather
    /// than stored, so it cannot drift from where the pip cache actually goes.
    setup_runtime_pip_cache_dir: Option<String>,
}

/// The three paths `--json` reports about the runtimes, resolved by the caller
/// from the registry and the config.
struct RuntimeRoots {
    active_runtime_root: Option<String>,
    setup_runtime_root: Option<String>,
    setup_runtime_pip_cache_dir: Option<String>,
}

impl<'a> ExamineJsonSummary<'a> {
    fn new(
        examination: &rocm_core::Examination,
        host: &'a ExamineSummary,
        config: &'a RocmCliConfig,
        roots: RuntimeRoots,
    ) -> Self {
        let configured_default_engine = config.default_engine.as_deref();
        Self {
            configured_default_engine,
            effective_default_engine: configured_default_engine.unwrap_or(&host.default_engine),
            active_runtime_id: config.default_runtime_id.as_deref(),
            active_runtime_key: config.active_runtime_key.as_deref(),
            previous_runtime_key: config.previous_runtime_key.as_deref(),
            active_runtime_root: roots.active_runtime_root,
            setup_runtime_root: roots.setup_runtime_root,
            setup_runtime_pip_cache_dir: roots.setup_runtime_pip_cache_dir,
            host_category: rocm_core::HostCategory::of_examination(examination),
            host,
        }
    }
}

pub(crate) fn examine(json: bool, framework: rocm_core::FrameworkProbe) -> Result<()> {
    // `rocm examine` is the general system inspector: the exit code reports
    // whether it RAN, not what it found. Any finding (no GPU, WSL, degraded) is
    // surfaced in the output and the `--json` `status` field, and the command
    // exits 0; a genuine inability to examine propagates as an error via `?`.
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    if json {
        // Prefer the active runtime's interpreter: in the managed configuration
        // torch lives only in its site-packages, so probing PATH would report
        // `unknown` for a host that has one.
        let interpreter = rocm_core::active_managed_framework_interpreter(&paths, &config);
        // `probe_with_summary` rather than `examine_human_report`, whose recovery
        // step writes: asking a machine a question should not change it, and
        // `--json` is the form tooling calls in a loop. It gathers the summary
        // from the examination it probes, so the kernel release is read once for
        // both documents and the two fields cannot disagree.
        let (mut examination, host) =
            rocm_core::Examination::probe_with_summary(framework, interpreter.as_ref())?;
        // The human report's "AMD GPU detected" line reads this same
        // `detected_gfx_target`; WSL skips the probes that would set
        // `has_amd_gpu`, so take it from here rather than leave the two forms
        // to disagree on a healthy host.
        examination.adopt_wsl_host_gpu(host.detected_gfx_target.is_some());
        // Same resolution the human report uses, minus the recovery write above:
        // an unreadable registry leaves the root `null` rather than failing the
        // inspection, which is the weaker answer but still an answer.
        let manifests = therock::load_runtime_manifests(&paths).unwrap_or_default();
        let active_runtime_root = current_runtime_manifest(&config, &manifests)
            .map(|manifest| manifest.install_root.display().to_string());
        let (setup_runtime_root, setup_runtime_pip_cache_dir) = setup_runtime_paths(&config)
            .map(|(root, cache)| (root.display().to_string(), cache.display().to_string()))
            .unzip();
        let document = ExamineJson {
            examination: &examination,
            summary: ExamineJsonSummary::new(
                &examination,
                &host,
                &config,
                RuntimeRoots {
                    active_runtime_root,
                    setup_runtime_root,
                    setup_runtime_pip_cache_dir,
                },
            ),
        };
        println!("{}", serde_json::to_string_pretty(&document)?);
        return Ok(());
    }
    let (text, examination) = examine_human_report_with_examination(&paths, &config)?;
    print!("{text}");
    // The platform guidance a human gets (the verdict is also in the `status`
    // field for `--json` consumers), and the notice for a GPU the CLI cannot
    // place: one source, which `rocm diagnose` prints too.
    if let Some(notice) = rocm_core::HostCategory::notice_of_examination(&examination) {
        println!("\n{notice}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver_plan::tests::test_examine;
    use rocm_core::examine::Gpu;

    fn document_for(examination: &rocm_core::Examination) -> serde_json::Value {
        let host = test_examine("linux", false);
        let config = RocmCliConfig::default();
        let document = ExamineJson {
            examination,
            summary: ExamineJsonSummary::new(
                examination,
                &host,
                &config,
                RuntimeRoots {
                    active_runtime_root: None,
                    setup_runtime_root: None,
                    setup_runtime_pip_cache_dir: None,
                },
            ),
        };
        serde_json::to_value(&document).expect("the document serializes")
    }

    fn linux_with(gfx_targets: &[&str]) -> rocm_core::Examination {
        rocm_core::Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: !gfx_targets.is_empty(),
            gpus: gfx_targets
                .iter()
                .map(|gfx| Gpu {
                    name: "GPU".to_owned(),
                    gfx_target: (*gfx).to_owned(),
                    pci_id: "0000:03:00.0".to_owned(),
                    is_apu: None,
                    is_amd: true,
                    pci_device_id: None,
                })
                .collect(),
            ..rocm_core::Examination::default()
        }
    }

    #[test]
    fn the_category_is_stated_under_summary_for_each_kind_of_host() {
        let mut wsl = linux_with(&["gfx1100"]);
        wsl.is_wsl = true;
        let mut container = linux_with(&["gfx1100"]);
        container.in_container = true;
        container.container_kind = "docker".to_owned();
        container.kfd = Some(rocm_core::examine::Device {
            path: "/dev/kfd".to_owned(),
            exists: false,
            ..rocm_core::examine::Device::default()
        });
        // A render node alone missing is not an established limit (fix-10 scores
        // it below its match threshold), so the GPU keeps its hardware category.
        let mut render_only = linux_with(&["gfx1100"]);
        render_only.in_container = true;
        render_only.container_kind = "docker".to_owned();
        render_only.kfd = Some(rocm_core::examine::Device {
            path: "/dev/kfd".to_owned(),
            exists: true,
            ..rocm_core::examine::Device::default()
        });
        let cases = [
            (render_only, "supported"),
            (linux_with(&["gfx1100"]), "supported"),
            (linux_with(&["gfx90c"]), "unsupported-hardware"),
            (linux_with(&["gfx9999"]), "unrecognized-device"),
            (linux_with(&[]), "no-gpu"),
            (wsl, "platform-limited"),
            (container, "platform-limited"),
        ];
        for (examination, expected) in cases {
            let value = document_for(&examination);
            assert_eq!(
                value["summary"]["host_category"], expected,
                "{:?}",
                examination.gpus
            );
            assert_eq!(
                value.get("host_category"),
                None,
                "the category is not a top-level key: that set mirrors examine.py and is frozen"
            );
        }
    }

    #[test]
    fn an_unsupported_platform_states_a_null_category() {
        let mut examination = linux_with(&["gfx1100"]);
        examination.os_family = "darwin".to_owned();
        let value = document_for(&examination);
        assert_eq!(
            value["summary"].get("host_category"),
            Some(&serde_json::Value::Null),
            "the key is present and null, not absent"
        );
    }
}
