// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The catalog: which check runs on which platform family, in what order, and how
//! the family is resolved from an [`Examination`].
//!
//! This is the only module that names every checker: the platform children
//! (`engine`, `host`, `linux`, `windows`, `wsl`) do not import each other.

use super::engine::{
    check_16_vllm_oom, check_17_torch_dlpack_cuda_variant, check_18_comgr_conflict,
    check_19_shm_too_small, check_23_vllm_extension_load, check_24_vllm_gpu_memory_fault,
};
use super::host::{
    check_1_arch_not_in_wheel, check_2_hsa_override_unneeded, check_6_path_missing,
    check_8_wheel_rocm_mismatch, check_9_igpu_dgpu_collision, check_20_gpu_unsupported_by_rocm,
    check_26_mixed_vendor_gpus,
};
use super::linux::{
    check_3_rocm_kernel_unsupported, check_4_render_group, check_5_amdgpu_blacklisted,
    check_7_stale_repos, check_10_container_devices, check_11_iommu_hang,
    check_12_repo_native_broken, check_25_apu_unified_memory,
};
use super::windows::{
    check_13_hip_sdk_missing, check_14_adrenalin_too_old, check_15_msvc_redist,
    check_21_msvc_redist_outdated, check_22_display_driver_old,
};
use super::wsl::{
    check_wsl_1_gpu_not_exposed, check_wsl_2_dxcore_missing, check_wsl_3_rocdxg_missing,
    check_wsl_4_rocdxg_not_linked, check_wsl_5_distro_too_old, check_wsl_6_host_driver_too_old,
    check_wsl_7_wsl1,
};
use super::{Diagnosis, MIN_SCORE_FOR_MATCH, SymptomEngine};
use crate::examine::Examination;

// ---------------------------------------------------------------------------
// Per-misconfiguration checkers (1:1 with diagnose.py)
//
// A new checker goes in the child module for the platform it applies to, at the
// END of that module's checkers, and its `CHECKERS` entry goes at the END of the
// table below: ties between equal scores keep catalog order, so an entry
// inserted earlier would change which finding ranks first. Its entry also
// names a `Precedence`: `GPU_PATH` only when the finding means the process has
// no working path to the GPU at all, `OTHER` otherwise. A checker that runs
// on more than one platform goes in `host.rs` (host configuration) or
// `engine.rs` (engine runtime) instead. Inserting one between an existing
// function and the doc comment above it silently rebinds that comment to the new
// item: Rust joins a run of `///` lines with no blank line between them, so the
// old rationale ends up documenting the new constant and the old function is
// left with none. That compiles, and clippy, rustfmt and every test pass.
// ---------------------------------------------------------------------------

/// How a checker reads its input.
#[derive(Clone, Copy)]
enum Check {
    /// The examination and the symptom text: every entry but the
    /// engine-specific ones.
    Text(fn(&Examination, &str) -> Diagnosis),
    /// Also the engine the user said the symptom came from, for an entry that
    /// otherwise has to find the engine's name in the text. The first field is
    /// the engine the entry reads; [`reads_engine_here`] answers from it.
    WithEngine(
        SymptomEngine,
        fn(&Examination, &str, Option<SymptomEngine>) -> Diagnosis,
    ),
}

impl Check {
    fn run(self, e: &Examination, symptom: &str, engine: Option<SymptomEngine>) -> Diagnosis {
        match self {
            Self::Text(check) => check(e, symptom),
            Self::WithEngine(_, check) => check(e, symptom, engine),
        }
    }
}

/// Whether any entry that runs on `e`'s platform reads `engine`: whether naming
/// it with `rocm diagnose --engine` can change anything there.
///
/// Read from the same table, and filtered on the same platform family, as
/// [`run_all_checks`], so the text report's line about the named engine is
/// computed from the decision that ran rather than from a list of operating
/// systems kept beside it. False on a platform the catalog does not cover at
/// all, where nothing runs.
pub(super) fn reads_engine_here(e: &Examination, engine: SymptomEngine) -> bool {
    let family = platform_family(e);
    CHECKERS.iter().any(|(check, applicable, _)| {
        applicable.contains(&family)
            && matches!(check, Check::WithEngine(read, _) if *read == engine)
    })
}

/// Where a finding ranks among the others that cleared the match threshold.
///
/// Declared once per catalog entry, in [`CHECKERS`], so where an entry ranks is
/// a decision written beside it rather than an accident of how its score
/// happens to compare with another entry's. Ordered: a smaller value ranks
/// first. [`run_all_checks`] sorts on this, then on score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Precedence {
    /// The process has no working path to the GPU: no device node, no kernel
    /// or host driver serving it, no permission to open it, or (on WSL2) no
    /// runtime bridge from ROCm to the host driver. Until that is fixed no
    /// other finding can be tested, so it ranks ahead of every finding about
    /// what runs on top of the GPU, such as a small `/dev/shm` or an engine's
    /// out-of-memory error, whatever their scores.
    GpuPath,
    /// Everything else, ranked by score.
    Other,
}

/// [`Precedence::GpuPath`], as a [`CHECKERS`] row names it.
const GPU_PATH: Precedence = Precedence::GpuPath;
/// [`Precedence::Other`], as a [`CHECKERS`] row names it.
const OTHER: Precedence = Precedence::Other;

/// A checker, the OS families it applies to, and where its finding ranks.
type Checker = (Check, &'static [&'static str], Precedence);

// The `wsl` entries below run on less evidence than on bare metal: WSL collects
// no GPU topology (`gpus` is empty, because the probes that fill it read KFD and
// DRM), so the parts of those checks that compare a detected gfx target against a
// wheel's arch list cannot contribute. They still fire on the evidence WSL does
// have -- environment, ROCm install, symptom keywords -- which is strictly better
// than the previous behaviour of not running at all.
//
// The degradation is one-directional and must stay that way: less evidence means
// a check may miss a real fault, never that it invents one. Pinned by
// `the_shared_checks_under_report_on_wsl_rather_than_over_report`.
const CHECKERS: &[Checker] = &[
    (
        Check::Text(check_1_arch_not_in_wheel),
        &["linux", "windows", "wsl"],
        OTHER,
    ),
    (
        Check::Text(check_2_hsa_override_unneeded),
        &["linux", "windows", "wsl"],
        OTHER,
    ),
    (
        Check::Text(check_3_rocm_kernel_unsupported),
        &["linux"],
        GPU_PATH,
    ),
    (Check::Text(check_4_render_group), &["linux"], GPU_PATH),
    (
        Check::Text(check_5_amdgpu_blacklisted),
        &["linux"],
        GPU_PATH,
    ),
    (
        Check::Text(check_6_path_missing),
        &["linux", "windows", "wsl"],
        OTHER,
    ),
    (Check::Text(check_7_stale_repos), &["linux"], OTHER),
    (
        Check::Text(check_8_wheel_rocm_mismatch),
        &["linux", "windows", "wsl"],
        OTHER,
    ),
    // Not "wsl": WSL2 exposes no per-device topology to collide over.
    (
        Check::Text(check_9_igpu_dgpu_collision),
        &["linux", "windows"],
        OTHER,
    ),
    (
        Check::Text(check_10_container_devices),
        &["linux"],
        GPU_PATH,
    ),
    (Check::Text(check_11_iommu_hang), &["linux"], OTHER),
    (Check::Text(check_12_repo_native_broken), &["linux"], OTHER),
    (Check::Text(check_13_hip_sdk_missing), &["windows"], OTHER),
    (
        Check::Text(check_14_adrenalin_too_old),
        &["windows"],
        GPU_PATH,
    ),
    (Check::Text(check_15_msvc_redist), &["windows"], OTHER),
    (
        Check::WithEngine(SymptomEngine::Vllm, check_16_vllm_oom),
        &["linux", "wsl"],
        OTHER,
    ),
    // Linux and WSL2: `libtorch_cuda.so` is an ELF name, and the vLLM engine is
    // gated off native Windows but runs on WSL2. The engine's startup-failure
    // hint fires on both, so the entry it points at must be reachable on both.
    // 17 rather than 16 because the vLLM out-of-memory entry above already
    // holds 16; the number is a stable handle, so the two do not get to share
    // one.
    (
        Check::Text(check_17_torch_dlpack_cuda_variant),
        &["linux", "wsl"],
        OTHER,
    ),
    (Check::Text(check_wsl_1_gpu_not_exposed), WSL_ONLY, GPU_PATH),
    (Check::Text(check_wsl_2_dxcore_missing), WSL_ONLY, GPU_PATH),
    (Check::Text(check_wsl_3_rocdxg_missing), WSL_ONLY, GPU_PATH),
    (
        Check::Text(check_wsl_4_rocdxg_not_linked),
        WSL_ONLY,
        GPU_PATH,
    ),
    (Check::Text(check_wsl_5_distro_too_old), WSL_ONLY, OTHER),
    (
        Check::Text(check_wsl_6_host_driver_too_old),
        WSL_ONLY,
        GPU_PATH,
    ),
    (Check::Text(check_wsl_7_wsl1), WSL_ONLY, GPU_PATH),
    // Both families, opting in explicitly as the platform split requires. Which
    // copy of a library the loader picks is not a question about the amdgpu
    // module or the Windows host driver -- a wheel copy and a system copy
    // collide on WSL2 exactly as they do on bare metal. Windows is deferred
    // until this has proved the approach.
    (
        Check::Text(check_18_comgr_conflict),
        &["linux", "wsl"],
        OTHER,
    ),
    // Both families, for the same reason. The shortage has nothing to do with
    // `amdgpu` or `/dev/kfd` -- it is the size of a tmpfs. WSL2 normally gives
    // it half the VM's memory, but a container inside the distro, a VM given
    // little memory or a remount can still leave it short, so leaving this
    // tagged `linux` alone would silence a real shortage there.
    (
        Check::Text(check_19_shm_too_small),
        &["linux", "wsl"],
        OTHER,
    ),
    // Not "wsl": WSL2 reports no GPU topology (`gpus` is empty), so this check
    // has nothing to read there and would never fire.
    (
        Check::Text(check_20_gpu_unsupported_by_rocm),
        &["linux", "windows"],
        OTHER,
    ),
    // Windows only: the runtime is read from the Windows System32 folder. A WSL
    // distro is examined as a distro, so it has no such runtime to read.
    (
        Check::Text(check_21_msvc_redist_outdated),
        &["windows"],
        OTHER,
    ),
    // Windows only: the driver date comes from the Windows display adapter.
    // WSL2 reads the host driver through its own entries.
    (
        Check::Text(check_22_display_driver_old),
        &["windows"],
        OTHER,
    ),
    // Linux and WSL2, like the other vLLM entries: the engine runs on both and
    // its startup-failure hint points here on both.
    (
        Check::Text(check_23_vllm_extension_load),
        &["linux", "wsl"],
        OTHER,
    ),
    // Linux and WSL2, like the other vLLM entries. The fault was reported on
    // WSL2, and a unified-memory APU on bare Linux sizes the same reservation.
    (
        Check::WithEngine(SymptomEngine::Vllm, check_24_vllm_gpu_memory_fault),
        &["linux", "wsl"],
        OTHER,
    ),
    // Linux only: `amdgpu.gttsize` and `ttm.pages_limit` are amdgpu/TTM kernel
    // module parameters read off `/proc/cmdline`. Windows has no equivalent --
    // the WDDM shared budget is the driver's own policy and is not set from a
    // boot command line -- and a WSL distro reaches the GPU through `/dev/dxg`
    // and the Windows host driver, so its own kernel command line does not
    // govern the aperture either.
    //
    // `OTHER`, not `GPU_PATH`: an aperture that is too small is a finding about
    // what the GPU can be asked to hold, not about whether the process can
    // reach it at all. The GPU is working here, so this must not outrank a
    // finding that says it is unreachable.
    (Check::Text(check_25_apu_unified_memory), &["linux"], OTHER),
    // Not "wsl": `Examination::probe_with_interpreter` returns before the GPU
    // probes on WSL2, so `gpus` is empty and there is no AMD GPU to find.
    (
        Check::Text(check_26_mixed_vendor_gpus),
        &["linux", "windows"],
        OTHER,
    ),
];

const WSL_ONLY: &[&str] = &["wsl"];

/// The platform family a catalog entry is selected by.
///
/// This is deliberately NOT `Examination::os_family`. WSL2 reports an `os_family`
/// of `linux` and must keep doing so — `install`, `serve` and the engine crates
/// branch on it — but it is a different platform for diagnosis: it reaches the
/// GPU through `/dev/dxg` and the Windows host driver, with no `amdgpu` module
/// and no `/dev/kfd`.
///
/// Resolving the family here rather than in each check is what makes the split
/// safe. Every bare-metal entry is tagged `linux` only, so it stops applying on
/// WSL automatically; an entry that genuinely applies to both opts in by naming
/// `wsl` as well. That preserves the property the old wholesale WSL short-circuit
/// bought — no `fix-4-render-group` on a healthy WSL box — without also
/// suppressing the checks that were always valid there.
pub(super) const fn platform_family(e: &Examination) -> &str {
    if e.is_wsl {
        return "wsl";
    }
    if e.os_family.is_empty() {
        return "linux";
    }
    e.os_family.as_str()
}

/// Run every applicable checker, drop zero-score results, and rank the rest.
///
/// The findings that cleared [`MIN_SCORE_FOR_MATCH`] come first, ordered by
/// their entry's [`Precedence`] and then by score descending; the ones below it
/// follow, by score descending. The sort is stable, so ties keep catalog
/// order.
///
/// Precedence counts only at or above the threshold. Several entries open with
/// a base score for a situation that is merely potentially relevant (being in a
/// container, missing a group), and below the threshold nothing was
/// established, so a weak [`Precedence::GpuPath`] signal must not climb over a
/// finding that was. Every entry below the threshold scores less than every
/// entry above it, so ranking them by score alone keeps them after all the
/// matches.
pub(super) fn run_all_checks(
    e: &Examination,
    symptom: &str,
    engine: Option<SymptomEngine>,
) -> Vec<Diagnosis> {
    let family = platform_family(e);
    let mut results: Vec<(Precedence, Diagnosis)> = CHECKERS
        .iter()
        .filter(|(_, applicable, _)| applicable.contains(&family))
        .map(|(check, _, precedence)| (*precedence, check.run(e, symptom, engine)))
        .filter(|(_, d)| d.score > 0)
        .collect();
    results.sort_by_key(|(precedence, d)| rank_key(*precedence, d.score));
    results.into_iter().map(|(_, d)| d).collect()
}

/// The key [`run_all_checks`] sorts on: precedence for a finding at or above
/// [`MIN_SCORE_FOR_MATCH`] and none below it, then score descending.
const fn rank_key(precedence: Precedence, score: i32) -> (Precedence, std::cmp::Reverse<i32>) {
    let precedence = if score >= MIN_SCORE_FOR_MATCH {
        precedence
    } else {
        Precedence::Other
    };
    (precedence, std::cmp::Reverse(score))
}

/// Whether any catalog entry at all applies to this platform.
fn catalog_covers(e: &Examination) -> bool {
    let family = platform_family(e);
    CHECKERS
        .iter()
        .any(|(_, applicable, _)| applicable.contains(&family))
}

/// Fill each finding's applicability from the catalog, for the operating system
/// of the machine that was examined.
///
/// One place, deliberately. Every checker used to state `auto_applicable` by
/// hand, which meant the catalog's answer existed twice in two modules with
/// nothing comparing them — and they had already drifted: `fix-9-igpu-dgpu` was
/// auto-applicable in the catalog and, in the Linux arm of its own checker,
/// not. Deriving it here makes that disagreement unrepresentable rather than
/// something a test has to go looking for.
///
/// Keyed on the examined machine's platform *family*, not the running host and
/// not `os_family`. WSL reports an `os_family` of `linux` but is its own family
/// for catalog purposes, so reading `os_family` here would look up every WSL
/// recipe under the wrong platform and silently report them all as print-only.
pub(super) fn take_applicability_from_the_catalog(
    matched: &mut [Diagnosis],
    platform_family: &str,
) {
    for diagnosis in matched.iter_mut() {
        let Some(fix) = diagnosis.fix.as_mut() else {
            continue;
        };
        // An entry the catalog does not list for this OS keeps the default:
        // the CLI will not act on it here, which is exactly what the OS gate in
        // `fix::apply` would tell the user.
        if fix.unavailable_here {
            // `rocm fix` refuses this one on this host (exit 3), so the catalog's
            // `Auto` would promise a run that never happens.
            fix.class = crate::fix::FixClass::DiagnoseOnly;
            fix.auto_applicable = false;
            fix.needs = None;
            continue;
        }
        let class = crate::fix::class_on(&fix.fix_id, platform_family).unwrap_or_default();
        fix.class = class;
        fix.auto_applicable = class.applies_itself();
        fix.needs = crate::fix::needs_on(&fix.fix_id, platform_family).map(ToOwned::to_owned);
    }
}

/// Say so when the catalog has no entries for the running platform.
///
/// Returning `None` here means the platform is covered, not that it is healthy.
pub(super) fn uncovered_platform_message(e: &Examination) -> Option<String> {
    if catalog_covers(e) {
        return None;
    }
    Some(format!(
        "rocm diagnose covers Linux, Windows and WSL2. This host reports '{}', which the \
         catalog has no entries for, so nothing was checked -- this is not a clean bill of \
         health. Run `rocm examine --json` and report the platform upstream.",
        e.os_family
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnose::engine::VLLM_OOM_CANONICAL_SYMPTOM;
    use crate::diagnose::host::MIXED_VENDOR_FIX_ID;
    use crate::diagnose::test_support::{
        NON_ASCII_PASTE, every_engine, host_of_family, igpu_dgpu_host, linux_base,
        mixed_vendor_host, windows_driver_exam, wsl_base,
    };
    use crate::diagnose::windows::DISPLAY_DRIVER_OLD_SCORE;
    use crate::diagnose::{
        HIGH_CONFIDENCE, MIN_SCORE_FOR_MATCH, diagnose, diagnose_with_engine, render_report_json,
        render_report_text,
    };
    use crate::examine::Gpu;

    /// A pasted HIP-loading error still opens fix-13 when no AMD GPU was
    /// detected at all — deliberately, and this is the test that says so.
    ///
    /// `symptom_names_hip_loading` is the one of `needs_hip`'s three disjuncts
    /// not gated on `e.has_amd_gpu`, and the asymmetry is the point. The other
    /// two read a *probe* ("PyTorch here is a HIP build"), which is only
    /// meaningful beside a GPU. This one reads a *fact the user supplied*: a
    /// process on this machine tried to load HIP and failed. A GPU probe
    /// answering "nothing detected" is itself one of the things a broken HIP
    /// install causes, so letting it veto the user's own error would silence
    /// the entry on the hosts most likely to need it — a headless box whose
    /// driver did not load, or a WSL guest where the probe sees no card.
    /// Installing the HIP SDK is the right next step either way; if there
    /// genuinely is no AMD GPU, fix-13 ranks beside the other causes rather
    /// than suppressing them.
    #[test]
    fn fix_13_still_answers_a_pasted_hip_error_when_no_amd_gpu_was_detected() {
        let no_gpu = Examination {
            os_family: "windows".to_owned(),
            // The probe found nothing: no `has_amd_gpu`, no `gpus` entries.
            ..Examination::default()
        };
        let finding = check_13_hip_sdk_missing(&no_gpu, "amdhip64.dll was not found");
        assert_eq!(
            finding.score, 85,
            "the same score as the host with a detected GPU: the pasted error is the \
             evidence, and an absent-GPU probe does not weaken it: {finding:?}"
        );
        assert!(
            finding
                .evidence
                .iter()
                .any(|ev| ev.contains("No HIP SDK install found")),
            "and the SDK's absence is still named as the thing to put right: {finding:?}"
        );
        // Nothing here is an unsupported-GPU host, so the entry that outranks
        // fix-13 on the ticket's laptop must stay silent rather than firing on
        // a machine whose hardware was never identified.
        assert_eq!(
            check_20_gpu_unsupported_by_rocm(&no_gpu, "").score,
            0,
            "an undetected GPU is not a confirmed-unsupported one"
        );
    }

    /// Every diagnosis must agree with the fix catalog about whether the CLI
    /// can apply the fix itself.
    ///
    /// An agent following the rocm-doctor skill reads `fix.class` from
    /// `diagnose --json` (`auto_applicable` is derived from it) to decide whether
    /// `rocm fix` carries the fix out or merely prints the plan, while
    /// `fix::apply` dispatches on `RECIPES`. `take_applicability_from_the_catalog`
    /// derives `fix.class` and `fix.auto_applicable` from the catalog's class,
    /// which is what keeps them in step. This test asserts only the
    /// `auto_applicable` half, against the catalog's `applies_itself()` (true for
    /// `auto` alone), so a diagnosis that bypassed the derivation would advertise
    /// a fix as one the CLI can run and then refuse, or the reverse, and fail here.
    ///
    /// Both OS families are exercised because the checkers build their `Fix`
    /// per-OS and only one branch is taken per run, so a Linux-only test would
    /// leave the Windows branch free to drift unobserved.
    #[test]
    fn every_diagnosis_agrees_with_the_fix_catalog_on_auto_applicability() {
        for os in ["linux", "windows"] {
            let mut e = Examination {
                os_family: os.to_owned(),
                ..Examination::default()
            };
            // Trip several checkers at once so this covers more of the catalog
            // than a single fix.
            e.in_render_group = Some(false);
            e.in_video_group = Some(false);
            e.has_apu = true;
            e.has_discrete_amd = true;
            e.gpus = vec![
                Gpu {
                    gfx_target: "gfx1103".to_owned(),
                    is_amd: true,
                    is_apu: Some(true),
                    ..Gpu::default()
                },
                Gpu {
                    gfx_target: "gfx1100".to_owned(),
                    is_amd: true,
                    is_apu: Some(false),
                    ..Gpu::default()
                },
            ];

            let report = diagnose(&e, "torch crashes with a segfault");
            assert!(
                !report.matched.is_empty(),
                "{os}: expected at least one diagnosis to compare against the catalog"
            );
            for d in &report.matched {
                let fix = d
                    .fix
                    .as_ref()
                    .unwrap_or_else(|| panic!("{os}/{}: matched with no fix", d.id));
                let catalog = crate::fix::class_on(&fix.fix_id, os)
                    .unwrap_or_else(|| {
                        panic!("{os}/{}: emitted a fix-id not in the catalog", fix.fix_id)
                    })
                    .applies_itself();
                assert_eq!(
                    fix.auto_applicable, catalog,
                    "{os}/{}: diagnose reports auto_applicable={}, but the fix catalog \
                     (what `rocm fix` actually does) says {catalog}",
                    fix.fix_id, fix.auto_applicable
                );
            }
        }
    }

    /// The engine a `Check::WithEngine` entry declares is the engine it reads.
    ///
    /// `reads_engine_here` answers the text report's "changed nothing" line
    /// from that declaration alone, so a declaration that disagreed with the
    /// checker would make the line lie. For every such entry, on every
    /// platform family it applies to, and for every engine variant: a paste
    /// that only the declared engine can claim (a torch out-of-memory error and
    /// a GPU memory fault, neither naming an engine) must change the entry's
    /// verdict when exactly the declared engine is named, and must not change it
    /// for any other. Each entry reads one of the two lines.
    #[test]
    fn every_engine_reading_entry_reads_the_engine_it_declares() {
        const NEEDS_THE_ENGINE: &str = "torch.OutOfMemoryError: HIP out of memory. Tried to \
             allocate 2.00 GiB\n:0:rocdevice.cpp:3000: HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION";
        let mut checked = 0;
        for (check, applicable, _) in CHECKERS {
            let Check::WithEngine(declared, _) = check else {
                continue;
            };
            for family in *applicable {
                let host = host_of_family(family);
                let unnamed = check.run(&host, NEEDS_THE_ENGINE, None);
                for engine in every_engine() {
                    let named = check.run(&host, NEEDS_THE_ENGINE, Some(engine));
                    let changed =
                        (named.score, &named.evidence) != (unnamed.score, &unnamed.evidence);
                    assert_eq!(
                        changed,
                        engine == *declared,
                        "{} on {family}: declares {declared:?}, but naming {engine:?} {} its \
                         verdict ({} -> {})",
                        unnamed.id,
                        if changed { "changed" } else { "did not change" },
                        unnamed.score,
                        named.score
                    );
                    checked += 1;
                }
            }
        }
        assert!(
            checked > 0,
            "no Check::WithEngine entry was checked, so a mis-declared engine would go unseen"
        );
    }

    /// ROCMAI-543: every string `rocm diagnose` can put on a redirectable
    /// stream has to be plain ASCII, or a Windows console on the OEM code page
    /// (437) renders UTF-8 punctuation as mojibake like `ΓÇö`.
    ///
    /// Driven off `CHECKERS` rather than off a list of individual messages.
    /// The catalog *is* the registry of everything this command can say, so a
    /// check added later is covered the day it lands and no single sentence
    /// needs a pinned copy here -- a test that restates the constant it checks
    /// protects very little. Both surfaces are asserted because both are
    /// redirectable: the rendered text report, and the `--json` payload as the
    /// CLI prints it ([`render_report_json`]).
    ///
    /// Two of this fix's conversions sit on branches a default `Examination`
    /// never reaches -- the dGPU/APU pairing in `check_9_igpu_dgpu_collision`
    /// and `check_16_vllm_oom`'s "does not fit" wording -- so the corpus lights
    /// them deliberately and the coverage guard at the end fails if it stops.
    ///
    /// The `--engine` rows paste text this crate did not write: an accented
    /// path, a box-drawing character and an emoji. `provenance.symptom` repeats
    /// it verbatim, so the JSON is ASCII only because the CLI escapes it, and
    /// the text report is ASCII only because nothing in it echoes the paste.
    ///
    /// Two rows read torch from a project environment (`--python`,
    /// ROCMAI-915): one at ASCII paths, so the wording only that source reaches
    /// is held to the strict checks below, and one whose interpreter and HIP
    /// library sit under an accented folder, as an accented user name puts
    /// them. The report opens with both and `fix-8-wheel-rocm` cites the
    /// library. The accented row's findings hold the real path, so their
    /// own JSON is not ASCII; what is printed is, the text escaped where it is
    /// rendered and the JSON on the wire, which still decodes to the path. On
    /// every other row the host values that reach the text (paths such as
    /// ROCM_PATH) are ASCII and the paste reaches none of it, so an escape
    /// there would be catalog or report wording that is not ASCII, and the
    /// text must hold none.
    #[test]
    fn every_message_the_diagnose_catalog_can_emit_is_ascii() {
        let no_engine = None;
        let vllm = Some(SymptomEngine::Vllm);
        let windows = Examination {
            os_family: "windows".to_owned(),
            ..Examination::default()
        };
        let accented_project_env = Examination {
            framework: "pytorch".to_owned(),
            framework_version: "2.9.0+cpu".to_owned(),
            framework_source: crate::InterpreterOrigin::PythonFlag
                .framework_source()
                .to_owned(),
            framework_hip_library: "/home/jos\u{e9}/venv/lib/libamdhip64.so.7".to_owned(),
            has_amd_gpu: true,
            gpus: vec![Gpu {
                gfx_target: "gfx1100".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..linux_base()
        };
        let ascii_project_env = Examination {
            framework_hip_library: "/home/jose/venv/lib/libamdhip64.so.7".to_owned(),
            ..accented_project_env.clone()
        };
        let project_interpreter = |library: &str| crate::FrameworkInterpreter {
            python: library.replace("lib/libamdhip64.so.7", "bin/python").into(),
            library_paths: Vec::new(),
            origin: crate::InterpreterOrigin::PythonFlag,
        };
        let corpus: Vec<(&str, Examination, &str, Option<SymptomEngine>)> = vec![
            ("linux, no symptom", linux_base(), "", no_engine),
            ("wsl, no symptom", wsl_base(), "", no_engine),
            (
                "linux apu+dgpu, crash",
                igpu_dgpu_host("linux"),
                "torch crashes with a segfault",
                no_engine,
            ),
            (
                "windows apu+dgpu, crash",
                igpu_dgpu_host("windows"),
                "torch crashes with a segfault",
                no_engine,
            ),
            (
                "linux amd+nvidia, CUDA list read by HIP",
                mixed_vendor_host("linux", &[("CUDA_VISIBLE_DEVICES", "1")]),
                "",
                no_engine,
            ),
            (
                "linux amd+nvidia, HIP and CUDA lists differ",
                mixed_vendor_host(
                    "linux",
                    &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "1")],
                ),
                "",
                no_engine,
            ),
            (
                "windows amd+nvidia, CUDA list read by HIP",
                mixed_vendor_host("windows", &[("CUDA_VISIBLE_DEVICES", "1")]),
                "",
                no_engine,
            ),
            (
                "linux vllm oom",
                linux_base(),
                VLLM_OOM_CANONICAL_SYMPTOM,
                no_engine,
            ),
            (
                "wsl vllm oom",
                wsl_base(),
                VLLM_OOM_CANONICAL_SYMPTOM,
                no_engine,
            ),
            (
                "linux, non-ASCII paste, --engine",
                linux_base(),
                NON_ASCII_PASTE,
                vllm,
            ),
            (
                "wsl, non-ASCII paste, --engine",
                wsl_base(),
                NON_ASCII_PASTE,
                vllm,
            ),
            (
                "windows, non-ASCII paste, --engine",
                windows,
                NON_ASCII_PASTE,
                vllm,
            ),
            (
                "linux, project environment at an ASCII path",
                ascii_project_env,
                "",
                no_engine,
            ),
            (
                "linux, project environment at a non-ASCII path",
                accented_project_env,
                "",
                no_engine,
            ),
        ];

        let mut everything_seen = String::new();
        for (label, examination, symptom, engine) in &corpus {
            let hip_library_is_ascii = examination.framework_hip_library.is_ascii();
            // Every catalog entry, not only the ones that scored high enough to
            // be reported on this host: a message is still shipped text when the
            // host it describes is not the one under test.
            for (check, _, _) in CHECKERS {
                let diagnosis = check.run(examination, symptom, *engine);
                let json = serde_json::to_string(&diagnosis).expect("a Diagnosis serializes");
                assert!(
                    json.is_ascii()
                        || (!hip_library_is_ascii && diagnosis.id == "fix-8-wheel-rocm"),
                    "{label}: diagnosis `{}` carries non-ASCII text, which renders as \
                     mojibake on a Windows console using the OEM code page (ROCMAI-543): {json}",
                    diagnosis.id
                );
                everything_seen.push_str(&json);
            }

            let mut report = diagnose_with_engine(examination, symptom, *engine);
            report.python_environment = crate::diagnose::PythonEnvironment::from_examination(
                &project_interpreter(&examination.framework_hip_library),
                examination,
            )
            .filter(|_| {
                examination.framework_source
                    == crate::InterpreterOrigin::PythonFlag.framework_source()
            });
            let text = render_report_text(&report, report.matched.len());
            assert!(
                text.is_ascii(),
                "{label}: `rocm diagnose` text output must be ASCII-only (ROCMAI-543):\n{text}"
            );
            assert!(
                !hip_library_is_ascii || !text.contains("\\u{"),
                "{label}: report or catalog wording is not ASCII, and was escaped:\n{text}"
            );
            let json = render_report_json(&report).expect("the report renders");
            assert!(
                json.is_ascii(),
                "{label}: `rocm diagnose --json` output must be ASCII-only (ROCMAI-543): {json}"
            );
            if !hip_library_is_ascii {
                let library = &examination.framework_hip_library;
                let parsed: serde_json::Value =
                    serde_json::from_str(&json).expect("the --json is valid JSON");
                let evidence_cites_it = parsed["matched"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .flat_map(|d| d["evidence"].as_array().into_iter().flatten())
                    .any(|ev| ev.as_str().is_some_and(|ev| ev.contains(library.as_str())));
                assert!(
                    evidence_cites_it,
                    "{label}: --json must decode to the library path as read: {json}"
                );
            }
            everything_seen.push_str(&text);
        }
        assert!(
            everything_seen.contains("Engine: vllm (named with --engine; no entry"),
            "the corpus no longer reaches the --engine rows, so the escaping is unguarded"
        );

        // An invariant test that quietly stops reaching the branches it was
        // written for passes for the wrong reason. These markers sit beside the
        // converted punctuation without containing it, so they stay true
        // whichever way the dash goes and only fail if the corpus rots.
        assert!(
            everything_seen.contains("Discrete GPU(s):"),
            "the corpus no longer reaches check_9's dGPU/APU branch, so its wording is unguarded"
        );
        assert!(
            everything_seen.contains("reservation will not help"),
            "the corpus no longer reaches check_16's does-not-fit wording, so it is unguarded"
        );
        assert!(
            everything_seen.contains("Python environment: /home/jos\\u{e9}/venv/bin/python")
                && everything_seen.contains("Python environment: /home/jose/venv/bin/python")
                && everything_seen
                    .contains("torch loads the HIP runtime library /home/jos\\u{e9}/venv/lib"),
            "the corpus no longer reaches a project environment's header and library \
             evidence, so the paths they echo are unguarded"
        );
        for marker in [
            "reads it as its own list of AMD GPUs",
            "are both set and differ",
        ] {
            assert!(
                everything_seen.contains(marker),
                "the corpus no longer reaches check_26's {marker:?} branch, so it is unguarded"
            );
        }
    }

    /// A docker container on WSL2 started without `/dev/dxg`, with the
    /// container default of 64 MiB of `/dev/shm`: the host ROCMAI-785 was
    /// reported on.
    fn docker_on_wsl_without_the_gpu() -> Examination {
        let mut e = wsl_base();
        e.wsl.as_mut().expect("wsl facts").dxg_device = false;
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        e.shm_total_bytes = Some(64 * 1024 * 1024);
        e
    }

    /// The ids of `report.matched`, in report order, with their scores.
    fn ranking(report: &crate::diagnose::DiagnoseReport) -> Vec<(&str, i32)> {
        report
            .matched
            .iter()
            .map(|d| (d.id.as_str(), d.score))
            .collect()
    }

    /// ROCMAI-785: without `/dev/dxg` nothing in the container can reach the
    /// GPU, so that finding ranks first even though the shared-memory one
    /// scores higher, and the closing line names it.
    #[test]
    fn in_a_docker_container_on_wsl_without_a_gpu_the_missing_device_ranks_first() {
        let report = diagnose(&docker_on_wsl_without_the_gpu(), "");
        let ranked = ranking(&report);
        assert_eq!(
            ranked.first().map(|(id, _)| *id),
            Some("fix-wsl-1-gpu-not-exposed"),
            "{ranked:?}"
        );
        let missing_gpu = report.matched[0].score;
        let shm = report
            .matched
            .iter()
            .find(|d| d.id == "fix-19-shm-too-small")
            .expect("the 64 MiB /dev/shm is still reported");
        assert!(
            shm.score > missing_gpu,
            "the fixture must keep the shared-memory finding the higher score, or this \
             test no longer shows the order is decided by more than score: {ranked:?}"
        );

        let text = render_report_text(&report, 20);
        assert!(
            text.starts_with("#1 (fix-wsl-1-gpu-not-exposed)"),
            "the text lists the same order:\n{text}"
        );
        assert!(
            text.contains(
                "When you are ready, run `rocm fix fix-wsl-1-gpu-not-exposed` (the top-ranked cause)"
            ),
            "the closing line names the cause ranked first:\n{text}"
        );
        assert!(
            !text.contains("rocm fix fix-19-shm-too-small` (the"),
            "and not the shared-memory finding:\n{text}"
        );
    }

    /// The same host with a vLLM out-of-memory error pasted. That entry clears
    /// HIGH_CONFIDENCE and the missing device does not, and the closing line
    /// still follows the ranking instead of jumping to the HIGH row below it.
    #[test]
    fn a_high_confidence_workload_finding_does_not_take_the_closing_line_from_a_missing_gpu() {
        let report = diagnose(&docker_on_wsl_without_the_gpu(), VLLM_OOM_CANONICAL_SYMPTOM);
        let ranked = ranking(&report);
        assert_eq!(
            report.matched[0].id, "fix-wsl-1-gpu-not-exposed",
            "{ranked:?}"
        );
        assert!(
            report
                .matched
                .iter()
                .any(|d| d.id == "fix-16-vllm-oom" && d.score >= HIGH_CONFIDENCE),
            "the fixture must keep the out-of-memory finding at HIGH_CONFIDENCE: {ranked:?}"
        );
        assert!(report.matched[0].score < HIGH_CONFIDENCE, "{ranked:?}");

        let text = render_report_text(&report, 20);
        assert!(
            !text.contains("Next step: run `rocm fix fix-16-vllm-oom`"),
            "{text}"
        );
        assert!(
            text.contains("The top-ranked cause is below the HIGH_CONFIDENCE threshold."),
            "{text}"
        );
        assert!(
            text.contains("run `rocm fix fix-wsl-1-gpu-not-exposed` (the top-ranked cause)"),
            "{text}"
        );
    }

    /// Precedence counts only once a finding clears the match threshold. A
    /// container that can see `/dev/kfd` but no render node scores
    /// `fix-10-container` at 45, below it, and that weak signal stays under the
    /// established shared-memory finding.
    #[test]
    fn a_weak_gpu_path_signal_does_not_climb_over_an_established_finding() {
        let mut e = linux_base();
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        e.kfd = Some(crate::examine::Device {
            path: "/dev/kfd".to_owned(),
            exists: true,
            user_can_write: Some(true),
            ..crate::examine::Device::default()
        });
        e.shm_total_bytes = Some(64 * 1024 * 1024);
        let report = diagnose(&e, "");
        let ranked = ranking(&report);
        assert_eq!(
            ranked,
            [("fix-19-shm-too-small", 70), ("fix-10-container", 45)],
            "{ranked:?}"
        );
        let text = render_report_text(&report, 20);
        assert!(
            text.contains("run `rocm fix fix-19-shm-too-small` (the top-ranked cause)"),
            "{text}"
        );
    }

    /// The threshold itself counts as established: a [`Precedence::GpuPath`]
    /// finding scoring exactly [`MIN_SCORE_FOR_MATCH`] keeps its precedence,
    /// and one point less loses it. Several entries open at exactly that base
    /// score, so `>` in place of `>=` would silently demote them.
    #[test]
    fn precedence_applies_from_the_match_threshold_and_not_below_it() {
        assert!(
            rank_key(Precedence::GpuPath, MIN_SCORE_FOR_MATCH)
                < rank_key(Precedence::Other, MIN_SCORE_FOR_MATCH + 40)
        );
        assert!(
            rank_key(Precedence::GpuPath, MIN_SCORE_FOR_MATCH - 1)
                > rank_key(Precedence::Other, MIN_SCORE_FOR_MATCH)
        );
    }

    /// On bare-metal Linux a container started without `/dev/kfd` already
    /// outranked the shared-memory finding on score; it still ranks first, and
    /// at HIGH_CONFIDENCE the closing line is the plain next step.
    #[test]
    fn a_linux_container_without_dev_kfd_still_ranks_first() {
        let mut e = linux_base();
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        e.kfd = Some(crate::examine::Device {
            path: "/dev/kfd".to_owned(),
            exists: false,
            ..crate::examine::Device::default()
        });
        e.shm_total_bytes = Some(64 * 1024 * 1024);
        let report = diagnose(&e, "");
        let ranked = ranking(&report);
        assert_eq!(report.matched[0].id, "fix-10-container", "{ranked:?}");
        assert!(ranked.iter().any(|(id, _)| *id == "fix-19-shm-too-small"));
        let text = render_report_text(&report, 20);
        assert!(
            text.contains("Next step: run `rocm fix fix-10-container`."),
            "{text}"
        );
    }

    #[test]
    fn wsl2_never_runs_the_bare_metal_catalog() {
        // The property the old wholesale WSL short-circuit bought, kept after
        // WSL became a real platform in the catalog. Every signal below WOULD
        // fire a bare-metal check; none of them mean anything on WSL2, where
        // there is no amdgpu module, no /dev/kfd and no render group.
        let mut e = wsl_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        e.amdgpu_loaded = Some(false);
        e.rocm_version = "6.4.1".to_owned();
        e.amdgpu_blacklisted_in = vec!["/etc/modprobe.d/blacklist.conf".to_owned()];
        e.rocm_repos_seen = vec![
            "repo.radeon.com/rocm/6.2".to_owned(),
            "repo.radeon.com/rocm/6.4".to_owned(),
        ];
        let report = diagnose(&e, "unable to open /dev/kfd permission denied");
        for bare_metal in [
            "fix-3-rocm-kernel",
            "fix-4-render-group",
            "fix-5-amdgpu-load",
            "fix-7-stale-repos",
            "fix-10-container",
            "fix-11-iommu",
            "fix-12-installer",
        ] {
            assert!(
                !report.matched.iter().any(|d| d.id == bare_metal),
                "{bare_metal} must not fire on WSL2"
            );
        }
    }

    #[test]
    fn wsl_checks_never_fire_on_bare_metal() {
        // The converse guard. A bare-metal host has no WSL facts at all, and the
        // WSL checks read those facts as false -- so without the family gate they
        // would report a missing /dev/dxg on every ordinary Linux box.
        let mut e = linux_base();
        e.in_render_group = Some(false);
        let report = diagnose(&e, "no ROCm-capable device is detected");
        assert!(
            !report.matched.iter().any(|d| d.id.starts_with("fix-wsl-")),
            "no WSL entry may fire on bare metal: {:?}",
            report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_shared_checks_under_report_on_wsl_rather_than_over_report() {
        // WSL does not collect GPU topology: `gpus` stays empty because the
        // probes that fill it read KFD and DRM, which do not exist there. The
        // cross-platform checks enabled on WSL read those fields, so they run on
        // less evidence here than on bare metal.
        //
        // That degradation has to be one-directional. Missing topology must mean
        // a check cannot reach its threshold on structure alone -- never that it
        // invents a fault. This pins the direction: on a healthy host with a
        // framework installed, no shared check may fire at all.
        let mut e = wsl_base();
        e.framework = "pytorch".to_owned();
        e.framework_version = "2.6.0".to_owned();
        e.framework_rocm_version = "hip=6.4.43482".to_owned();
        e.rocm_version = "6.4.1".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned(), "gfx1151".to_owned()];
        e.rocm_path = "/opt/rocm".to_owned();
        e.env
            .insert("PATH".to_owned(), "/opt/rocm/bin:/usr/bin".to_owned());
        assert!(e.gpus.is_empty(), "WSL collects no GPU topology");

        let report = diagnose(&e, "");
        assert!(
            report.matched.is_empty(),
            "no shared check may fire without topology: {:?}",
            report
                .matched
                .iter()
                .map(|d| (&d.id, d.score))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_platform_with_no_catalog_entries_says_nothing_was_checked() {
        // Previously only WSL set this. An unsupported OS fell through to an
        // empty catalog and reported "no known misconfiguration", which reads as
        // a clean bill of health when in truth nothing ran.
        let mut e = linux_base();
        e.os_family = "other".to_owned();
        let report = diagnose(&e, "anything at all");
        let reason = report
            .out_of_scope
            .as_deref()
            .expect("an uncovered platform must say so");
        assert!(reason.contains("other"), "must name the platform: {reason}");
        assert!(
            reason.contains("not a clean bill of health"),
            "must not be mistaken for a pass: {reason}"
        );
        assert!(report.matched.is_empty());
        assert!(!report.has_match());
    }

    #[test]
    fn an_out_of_scope_report_never_carries_matched_entries() {
        // The serialized JSON contract on `out_of_scope`: when it is set the
        // catalog did not run, so `matched` cannot hold anything -- not even a
        // weak sub-threshold signal. One direction only: a covered platform with
        // nothing wrong also has an empty `matched`, with `out_of_scope` unset.
        // Nothing else in the tree pins the pair, which is how the field's own
        // doc comment came to claim the opposite. Two independent mechanisms
        // uphold it today -- `diagnose` clears `matched` when `out_of_scope` is
        // set, and `run_all_checks` filters on the same platform family
        // `catalog_covers` consults -- so this fails once both are gone, which
        // is exactly the "a checker somehow ran on an uncovered host" shape the
        // JSON contract must not develop.
        let mut uncovered = linux_base();
        uncovered.os_family = "other".to_owned();
        let mut windows = linux_base();
        windows.os_family = "windows".to_owned();
        for e in [linux_base(), wsl_base(), windows, uncovered] {
            // A symptom that scores for at least one entry where the catalog
            // applies, so "matched is empty" is a real consequence of the
            // platform being uncovered rather than of a silent symptom.
            let report = diagnose(&e, VLLM_OOM_CANONICAL_SYMPTOM);
            assert!(
                report.out_of_scope.is_none() || report.matched.is_empty(),
                "out_of_scope set with matched entries on {}: {:?}",
                e.os_family,
                report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
            );
            assert!(
                report.out_of_scope.is_none() || !report.has_match(),
                "out_of_scope set alongside has_match on {}",
                e.os_family
            );
        }
    }

    #[test]
    fn non_wsl_still_diagnoses_normally() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        let report = diagnose(&e, "");
        assert!(report.out_of_scope.is_none());
        assert_eq!(report.matched[0].id, "fix-4-render-group");
    }

    #[test]
    fn windows_only_checks_skipped_on_linux() {
        let e = linux_base();
        let report = diagnose(&e, "vcruntime140.dll is missing");
        // fix-15 is windows-only; must not appear on a linux exam.
        assert!(report.matched.iter().all(|d| d.id != "fix-15-msvc-redist"));
    }

    #[test]
    fn every_checker_platform_is_covered_by_its_recipe() {
        // `render_report_text` ends a matched diagnosis with `apply with: rocm
        // fix {id}`, and `fix::apply` then gates that id on the recipe's
        // `applies_on` against the *running* OS. So any platform family a
        // checker is registered for but its recipe omits is a platform where the
        // tool names a command and then refuses to run it -- which is exactly
        // what `fix-16-vllm-oom` did on WSL2, where the checker opts into `wsl`
        // and the recipe was LINUX_ONLY.
        //
        // Only one direction is an error. A recipe may legitimately apply more
        // widely than its checker answers (a user can reach `rocm fix <id>`
        // directly, without a diagnosis), so this asserts containment rather
        // than equality.
        //
        // No exemptions, including for the informational `info-20` entry: it is
        // a `DIAGNOSE-ONLY` member of the same catalog, so `rocm fix` answers
        // for it on both platforms its checker is registered for, and the
        // `apply with:` line diagnose prints for it is live like every other.
        for (check, families, _) in CHECKERS {
            let id = check.run(&Examination::default(), "", None).id;
            let applies_on = crate::fix::recipe_applies_on(&id).unwrap_or_else(|| {
                panic!(
                    "checker id `{id}` has no recipe in the fix catalog, so the \
                     `apply with: rocm fix {id}` line diagnose prints is dead"
                )
            });
            for family in *families {
                assert!(
                    applies_on.contains(family),
                    "`{id}` is diagnosed on `{family}` but its recipe only applies on \
                     {applies_on:?}; `rocm fix {id}` would print the plan and then exit 3 there"
                );
            }
        }
    }

    /// The entries `diagnosis_remediation_matches_the_fix_catalog_for_shared_fix_ids`
    /// holds to one plan: their diagnosis prints the catalog's command lines,
    /// verify line and notes verbatim.
    const SAME_PLAN_IDS: &[&str] = &[
        "fix-16-vllm-oom",
        "fix-15-msvc-redist",
        "fix-21-msvc-redist-outdated",
        "info-20-gpu-no-rocm-support",
        "fix-13-hip-sdk-missing",
        "fix-14-adrenalin-too-old",
        crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID,
        "fix-23-vllm-extension-load",
        "fix-24-vllm-gpu-memory-fault",
        MIXED_VENDOR_FIX_ID,
    ];

    /// The entries whose plan depends on the host, so their diagnosis cannot
    /// print the catalog's lines verbatim, each with why and the test that
    /// holds `rocm diagnose` and `rocm fix` to one plan for it. Reviewed: an
    /// entry joins only with such a test.
    const HOST_DEPENDENT_PLANS: &[(&str, &str)] = &[
        (
            "fix-2-unset-override",
            "the diagnosis prints the lines for its own OS; the Windows clear line is the \
             catalog's, the runner reads both env scopes first, and \
             `the_override_fix_verify_matches_the_catalog_copy` holds the Linux verify line",
        ),
        (
            "fix-4-render-group",
            "the groups are the host's; both sides resolve them with `render_group_targets`, \
             held by `the_render_group_plan_diagnose_prints_is_the_one_fix_runs`",
        ),
        (
            "fix-6-path",
            "the bin directory is the host's install; the Linux line is `path_export_line`, \
             held by `the_path_fix_plan_diagnose_prints_is_the_one_fix_appends`, and the \
             Windows line is the paste twin of `path_export_windows`",
        ),
        (
            "fix-9-igpu-dgpu",
            "the device index is the user's; the diagnosis prints the catalog's lines for its \
             OS with the index as a placeholder, held by \
             `the_igpu_plan_diagnose_prints_is_the_catalogs`",
        ),
    ];

    /// Every entry `rocm fix` carries out somewhere is one whose diagnosis is
    /// held to the catalog: either verbatim (`SAME_PLAN_IDS`) or through the
    /// test its `HOST_DEPENDENT_PLANS` row names. A new acting entry fails
    /// here until it is put on one of the two lists.
    #[test]
    fn every_entry_rocm_fix_carries_out_is_held_to_one_plan() {
        for id in crate::fix::acting_fix_ids() {
            assert!(
                SAME_PLAN_IDS.contains(&id)
                    || HOST_DEPENDENT_PLANS.iter().any(|(listed, _)| *listed == id),
                "`{id}` acts on the machine, so the plan `rocm diagnose` prints for it has \
                 to be held to the one `rocm fix` runs: add it to SAME_PLAN_IDS, or to \
                 HOST_DEPENDENT_PLANS with the test that holds it"
            );
        }
        for (id, _) in HOST_DEPENDENT_PLANS {
            assert!(
                crate::fix::acting_fix_ids().contains(id),
                "`{id}` no longer acts on the machine; take it off HOST_DEPENDENT_PLANS"
            );
        }
    }

    #[test]
    fn diagnosis_remediation_matches_the_fix_catalog_for_shared_fix_ids() {
        // fix-13, fix-14, fix-15, fix-16, fix-21, info-20, fix-22, fix-23, fix-24 and fix-26 live in two places: the `rocm fix`
        // catalog (crate::fix::RECIPES) and the Fix these checks embed in a
        // Diagnosis. The prose *framing* legitimately differs by surface (a
        // catalog rationale vs a diagnosis summary), but the actionable
        // remediation must not silently diverge -- the verify command, the
        // notes, and the executable command lines have to agree. This is the
        // guard that they do; it caught a two-vs-three-space `verify` and a
        // reworded note.
        //
        // info-20 is the same dual-representation shape even though it has
        // nothing to run: its notes are the whole of its remedy (that
        // HSA_OVERRIDE_GFX_VERSION is not a workaround, and that `rocm serve`
        // already picks Vulkan), so the two copies drifting would leave one
        // surface giving advice the other contradicts. Its empty `commands` and
        // `verify` have to stay agreed on too, since a command appearing on one
        // side only is how a DIAGNOSE-ONLY entry silently stops being one.
        let vllm_oom = check_16_vllm_oom(
            &Examination {
                os_family: "linux".to_owned(),
                ..Examination::default()
            },
            VLLM_OOM_CANONICAL_SYMPTOM,
            None,
        );
        let msvc = check_15_msvc_redist(
            &Examination {
                os_family: "windows".to_owned(),
                msvc_redist_present: Some(false),
                ..Examination::default()
            },
            "ImportError: DLL load failed: vcruntime140_1.dll not found",
        );
        let msvc_outdated = check_21_msvc_redist_outdated(
            &Examination {
                os_family: "windows".to_owned(),
                msvc_redist_version: "14.29.30133.0".to_owned(),
                ..Examination::default()
            },
            "",
        );
        let unsupported_gpu = check_20_gpu_unsupported_by_rocm(
            &Examination {
                gpus: vec![Gpu {
                    gfx_target: "gfx90c".to_owned(),
                    is_amd: true,
                    ..Gpu::default()
                }],
                ..Examination::default()
            },
            "",
        );
        // fix-13 and fix-14 print a Windows verify that the Windows-only tests
        // in `fix/catalog.rs` run from the catalog copy, so this copy has to match it.
        let hip_sdk_missing = check_13_hip_sdk_missing(
            &Examination {
                os_family: "windows".to_owned(),
                ..Examination::default()
            },
            "ImportError: DLL load failed: amdhip64_6.dll was not found",
        );
        let adrenalin_old = check_14_adrenalin_too_old(
            &Examination {
                os_family: "windows".to_owned(),
                hip_sdk_path: r"C:\Program Files\AMD\ROCm\6.4".to_owned(),
                hipinfo_present: true,
                hipinfo_status: "error".to_owned(),
                ..Examination::default()
            },
            "driver too old",
        );
        // fix-22 is advice only: it scores below the match threshold on purpose,
        // yet a user meets both of its copies, so it is held to the same guard.
        let display_driver_old =
            check_22_display_driver_old(&windows_driver_exam("30.0.13014.8", "2021-08-04"), "");
        let extension_load = check_23_vllm_extension_load(
            &Examination {
                os_family: "linux".to_owned(),
                ..Examination::default()
            },
            crate::diagnose::VLLM_EXTENSION_LOAD_CANONICAL_SYMPTOM,
        );
        let gpu_memory_fault = check_24_vllm_gpu_memory_fault(
            &Examination {
                os_family: "linux".to_owned(),
                ..Examination::default()
            },
            "vllm: HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION",
            None,
        );
        let mixed_vendor = check_26_mixed_vendor_gpus(
            &mixed_vendor_host("linux", &[("CUDA_VISIBLE_DEVICES", "1")]),
            "",
        );
        let diagnoses = [
            vllm_oom,
            msvc,
            msvc_outdated,
            unsupported_gpu,
            hip_sdk_missing,
            adrenalin_old,
            display_driver_old,
            extension_load,
            gpu_memory_fault,
            mixed_vendor,
        ];
        assert_eq!(
            diagnoses.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(),
            SAME_PLAN_IDS,
            "SAME_PLAN_IDS names the entries this test compares"
        );
        for diag in diagnoses {
            if diag.id == crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID {
                assert_eq!(diag.score, DISPLAY_DRIVER_OLD_SCORE);
            } else if diag.id == MIXED_VENDOR_FIX_ID {
                // Advice too on host state alone: below the threshold.
                assert!(
                    0 < diag.score && diag.score < MIN_SCORE_FOR_MATCH,
                    "fix-26 on host state alone is advice, got {}",
                    diag.score
                );
            } else {
                assert!(
                    diag.score >= MIN_SCORE_FOR_MATCH,
                    "test setup must yield a real match for {}",
                    diag.id
                );
            }
            let fix = diag.fix.expect("a matched diagnosis must carry a Fix");
            let (verify, notes, run_commands) =
                crate::fix::recipe_verify_notes_and_run_commands(&fix.fix_id)
                    .expect("a shared fix_id must exist in the recipe catalog");
            assert_eq!(fix.verify, verify, "verify diverged for {}", fix.fix_id);
            assert_eq!(
                fix.notes,
                notes.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
                "notes diverged for {}",
                fix.fix_id
            );
            let emitted_run = fix
                .commands
                .iter()
                .map(String::as_str)
                .filter(|line| !line.trim_start().starts_with('#'))
                .collect::<Vec<_>>();
            assert_eq!(
                emitted_run, run_commands,
                "executable command lines diverged for {}",
                fix.fix_id
            );
        }
    }

    /// The `Fix` that each checker builds for itself is shown to users of
    /// Windows PowerShell 5.1 as well as cmd, just like the `rocm fix` catalog.
    /// This runs every checker that answers on Windows and applies the same
    /// rule as the catalog test in `fix/catalog.rs` (`fails_in_windows_powershell`), so a
    /// hand-built verify string or command that breaks one of the rule's known
    /// constructs fails here. A construct the rule does not list passes.
    ///
    /// Like that test it pins the text only. Nothing here runs a command in a
    /// shell. The Windows-only tests named on `fails_in_windows_powershell` in
    /// `fix/catalog.rs` run the fix-2, fix-13, fix-14, fix-15, fix-21 and fix-22 lines,
    /// and `the_igpu_verify_reads_the_variable_the_change_persisted` runs
    /// fix-9's, all on Windows.
    #[test]
    fn windows_diagnosis_remediation_passes_the_powershell_text_rule() {
        // Host state that wakes the checkers which answer from the machine and
        // not from the symptom: an override set, a HIP SDK with no `hipInfo`,
        // an APU beside a discrete GPU, an NVIDIA GPU beside them with a CUDA
        // device list set, and a runtime that is missing.
        let e = Examination {
            os_family: "windows".to_owned(),
            msvc_redist_present: Some(false),
            hip_sdk_path: r"C:\Program Files\AMD\ROCm\6.4".to_owned(),
            hipinfo_present: false,
            has_apu: true,
            has_discrete_amd: true,
            has_nvidia_gpu: true,
            gpus: igpu_dgpu_host("windows")
                .gpus
                .into_iter()
                .chain(
                    mixed_vendor_host("windows", &[])
                        .gpus
                        .into_iter()
                        .filter(|g| !g.is_amd),
                )
                .collect(),
            env: [
                ("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned()),
                ("PATH".to_owned(), r"C:\Windows".to_owned()),
                ("CUDA_VISIBLE_DEVICES".to_owned(), "1".to_owned()),
            ]
            .into_iter()
            .collect(),
            ..Examination::default()
        };
        // Wide enough to wake the keyword-driven checkers, so the test sees
        // the Fix they build rather than an empty answer. fix-13 only scores
        // when the paste names HIP failing to load, hence `was not found`.
        let symptom = "hipErrorNoBinaryForGpu HSA_STATUS_ERROR_INVALID_ISA invalid device function \
                       HSA_OVERRIDE_GFX_VERSION vcruntime140_1.dll amdhip64_6.dll was not found \
                       hipblas.dll driver too old";
        let mut seen: Vec<String> = Vec::new();
        for (check, families, _) in CHECKERS {
            if !families.contains(&"windows") {
                continue;
            }
            let Some(fix) = check.run(&e, symptom, None).fix else {
                continue;
            };
            let printed = fix
                .commands
                .iter()
                .map(String::as_str)
                .filter(|c| !c.trim_start().starts_with('#'))
                .chain(std::iter::once(fix.verify.as_str()));
            for line in printed {
                if let Some(why) = crate::fix::fails_in_windows_powershell(line) {
                    panic!("{}: `{line}` uses {why}", fix.fix_id);
                }
            }
            seen.push(fix.fix_id);
        }
        // Guard the test itself: it must have looked at the Windows checkers.
        for expected in [
            "fix-2-unset-override",
            "fix-6-path",
            "fix-9-igpu-dgpu",
            "fix-13-hip-sdk-missing",
            "fix-14-adrenalin-too-old",
            "fix-15-msvc-redist",
            MIXED_VENDOR_FIX_ID,
        ] {
            assert!(
                seen.iter().any(|id| id == expected),
                "the sweep never saw {expected}; it saw {seen:?}"
            );
        }
    }
}
