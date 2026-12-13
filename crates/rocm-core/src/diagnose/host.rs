// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The checks on the host's configuration that run on more than one platform:
//! wheel architecture, the HSA override, `PATH`, the wheel's ROCm against the
//! system's, an integrated GPU beside a discrete one, GPUs ROCm does not
//! support, and an AMD GPU beside an NVIDIA one.

use super::scoring::{
    KEYWORDS_INVALID_ISA, KEYWORDS_LIB_MISMATCH, KEYWORDS_PAGE_FAULT, KEYWORDS_PATH_MISSING,
    amd_gfx_targets, amd_gpu_count, device_mask_is_set, device_mask_names, empty_device_mask,
    finalize, framework_loads_system_rocm, keyword_score, serving_gfx_targets, symptom_matches,
    zero,
};
use super::{Diagnosis, Fix};
use crate::InterpreterOrigin;
use crate::examine::Examination;
use crate::gfx_target::normalize_therock_family;
use regex::Regex;

pub(super) fn check_1_arch_not_in_wheel(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_INVALID_ISA);
    score += kw_score;
    evidence.extend(kw_ev);

    let framework_arch = &e.framework_arch_list;
    let gfx_targets = serving_gfx_targets(e);
    let mut missing: Vec<String> = Vec::new();
    if !framework_arch.is_empty() && !gfx_targets.is_empty() {
        missing = gfx_targets
            .iter()
            .filter(|t| !framework_arch.contains(t))
            .cloned()
            .collect();
        let left_out: Vec<String> = amd_gfx_targets(e)
            .into_iter()
            .filter(|t| !gfx_targets.contains(t) && !framework_arch.contains(t))
            .collect();
        if !left_out.is_empty() {
            evidence.push(format!(
                "integrated GPU target(s) {left_out:?} not judged: a discrete AMD GPU is beside it and no {} is set, which is the pairing fix-9-igpu-dgpu advises hiding the integrated GPU on",
                device_mask_names(e, "or")
            ));
        }
        if missing.is_empty() {
            score -= 30;
            evidence.push(format!(
                "framework arch list {framework_arch:?} already includes GPU target(s) {gfx_targets:?}"
            ));
        } else {
            score += 55;
            evidence.push(format!(
                "GPU gfx target(s) {missing:?} not in framework arch list {framework_arch:?}"
            ));
        }
    }

    if matches!(e.framework.as_str(), "pytorch" | "llama-cpp")
        && framework_arch.is_empty()
        && !gfx_targets.is_empty()
    {
        evidence.push(
            "Framework arch list unknown -- cannot confirm without `python -c 'import torch; print(torch.cuda.get_arch_list())'`."
                .to_owned(),
        );
    }

    // The build covers every GPU judged, and the one it lacks is the integrated
    // GPU fix-9-igpu-dgpu advises hiding. An ISA error then comes from that
    // GPU, and hiding it is the remedy, which fix-9 gives and credits the
    // paste to (`set_aside_targets_the_paste_points_at`); this cause would only
    // rank a "nothing to reinstall" plan beside it.
    if score <= 0 || !set_aside_targets_the_paste_points_at(e, symptom).is_empty() {
        return zero("fix-1-arch", "GPU gfx not in framework arch list");
    }
    let remedy = if gfx_targets.is_empty() {
        Remedy1::Unknown
    } else if framework_arch.is_empty() {
        Remedy1::missing(e, &gfx_targets)
    } else if missing.is_empty() {
        Remedy1::Covered
    } else {
        Remedy1::missing(e, &missing)
    };
    let plan = plan_1_arch(e, &remedy);
    let fix = Fix {
        summary: plan.summary.to_owned(),
        commands: plan.commands,
        fix_id: "fix-1-arch".to_owned(),
        // `rocm examine` reads the active managed runtime's torch
        // (`probe_pytorch_in_runtime` in examine/framework.rs): the one torch
        // came from, and the one a `rocm install sdk` line, which only a
        // managed runtime's torch is given to run, would make.
        verify: if e.framework_source == "managed-runtime" && e.framework != "llama-cpp" {
            crate::fix::ARCH_SDK_VERIFY
        } else {
            crate::fix::ARCH_TORCH_VERIFY
        }
        .to_owned(),
        notes: plan.notes,
        ..Fix::default()
    };
    finalize(
        "fix-1-arch",
        "GPU gfx target not in framework's build arch list",
        score,
        evidence,
        fix,
    )
}

/// The integrated GPU targets an ISA error in `symptom` is taken to be about:
/// [`set_aside_targets_lacking`], unless `symptom` names the gfx target of a
/// GPU [`serving_gfx_targets`] keeps and none of those integrated targets. A
/// paste naming only a served target (a TensileLibrary file for it) is that
/// GPU's error, and hiding the integrated one does not answer it. One naming a
/// set-aside target is that GPU's, even beside a served one: rocBLAS follows
/// its failure with the list of library files it has, which names the
/// discrete GPU's. Where this is not empty, fix-1 steps back and fix-9 takes
/// the ISA error as its own.
fn set_aside_targets_the_paste_points_at(e: &Examination, symptom: &str) -> Vec<String> {
    let set_aside = set_aside_targets_lacking(e);
    if set_aside.is_empty() {
        return set_aside;
    }
    let named: Vec<String> = Regex::new(r"gfx[0-9a-f]{3,4}")
        .map(|re| {
            re.find_iter(&symptom.to_lowercase())
                .map(|m| m.as_str().to_owned())
                .collect()
        })
        .unwrap_or_default();
    let names = |targets: &[String]| {
        targets
            .iter()
            .any(|t| named.iter().any(|n| t.eq_ignore_ascii_case(n)))
    };
    if names(&serving_gfx_targets(e)) && !names(&set_aside) {
        Vec::new()
    } else {
        set_aside
    }
}

/// The integrated GPU targets the framework build lacks, on a host where it
/// covers every GPU [`serving_gfx_targets`] keeps: the integrated GPUs set
/// aside on the pairing fix-9-igpu-dgpu advises hiding them on. Empty when the
/// arch list is unknown, when a served GPU is missing too, or when none was set
/// aside.
fn set_aside_targets_lacking(e: &Examination) -> Vec<String> {
    let arch = &e.framework_arch_list;
    let served = serving_gfx_targets(e);
    if arch.is_empty() || served.is_empty() || !served.iter().all(|t| arch.contains(t)) {
        return Vec::new();
    }
    let mut lacking: Vec<String> = Vec::new();
    for target in amd_gfx_targets(e) {
        if !served.contains(&target) && !arch.contains(&target) && !lacking.contains(&target) {
            lacking.push(target);
        }
    }
    lacking
}

/// What `fix-1-arch` knows about the GPU targets it judged, which decides its
/// remedy.
enum Remedy1<'a> {
    /// No GPU target is known.
    Unknown,
    /// The known arch list covers every target judged.
    Covered,
    /// The targets the remedy is for: the ones the arch list lacks, or every
    /// target judged when the list is unknown.
    Missing(&'a [String]),
    /// The same, on a host with more than one AMD GPU target and a device mask
    /// set ([`device_mask_is_set`]): torch runs on whichever GPU the mask leaves
    /// visible, which cannot be read here, so no install is keyed on it.
    MissingBehindMask(&'a [String]),
}

impl<'a> Remedy1<'a> {
    fn missing(e: &Examination, targets: &'a [String]) -> Self {
        let mut distinct = amd_gfx_targets(e);
        distinct.sort();
        distinct.dedup();
        if device_mask_is_set(e) && distinct.len() > 1 {
            Self::MissingBehindMask(targets)
        } else {
            Self::Missing(targets)
        }
    }
}

/// The note on a plan that differs from the catalog recipe: `rocm diagnose`
/// prints `apply with: rocm fix fix-1-arch` beside every cause, and that recipe
/// is the general one, a `pip` reinstall checked with `python`.
const GENERAL_RECIPE_NOTE: &str = "`rocm fix fix-1-arch` prints the general recipe for this cause; on this host the plan above applies instead.";

/// `fix-1-arch`'s summary, commands and notes, built together so that what the
/// summary and notes say matches the lines printed. Alternatives (the managed
/// runtime beside a `pip` reinstall, a llama.cpp rebuild) are comments.
struct Plan1 {
    summary: &'static str,
    commands: Vec<String>,
    notes: Vec<String>,
}

/// The GPU targets a remedy is for, sorted by what can be installed for them,
/// each named once.
#[derive(Default)]
struct Targets1<'a> {
    /// A TheRock family is known: `rocm install sdk --family` takes it.
    installable: Vec<&'a str>,
    /// rocm-cli has no ROCm build for it (`gfx_target_has_no_rocm_build`).
    no_build: Vec<&'a str>,
    /// Neither: no family is known, so only a wheel index can cover it.
    no_family: Vec<&'a str>,
}

impl<'a> Targets1<'a> {
    fn of(targets: &'a [String]) -> Self {
        let mut sorted = Self::default();
        for target in targets {
            let list = if crate::gfx_target::gfx_target_has_no_rocm_build(target) {
                &mut sorted.no_build
            } else if crate::gfx_target::normalize_therock_family(target).is_some() {
                &mut sorted.installable
            } else {
                &mut sorted.no_family
            };
            if !list.contains(&target.as_str()) {
                list.push(target);
            }
        }
        sorted
    }

    /// The targets a build could add: the installable ones, then those with no
    /// family, each in the order found.
    fn buildable(&self) -> Vec<&'a str> {
        self.installable
            .iter()
            .chain(&self.no_family)
            .copied()
            .collect()
    }

    /// One comment line per target with no ROCm build.
    fn no_build_lines(&self) -> Vec<String> {
        self.no_build
            .iter()
            .map(|t| {
                format!(
                    "# {t}: rocm-cli installs no ROCm build for this GPU, so no install adds it."
                )
            })
            .collect()
    }
}

/// The `rocm install sdk` line for `target`, the catalog's
/// `rocm install sdk --family <gfx_target>` with the target filled in.
fn sdk_install_line(target: &str) -> String {
    format!("rocm install sdk --family {target}")
}

fn plan_1_arch(e: &Examination, remedy: &Remedy1<'_>) -> Plan1 {
    let targets = match remedy {
        Remedy1::Missing(t) | Remedy1::MissingBehindMask(t) => Targets1::of(t),
        Remedy1::Unknown | Remedy1::Covered => Targets1::default(),
    };
    // A mask set to nothing leaves no GPU for any install or rebuild to serve.
    if let Some(empty) = empty_device_mask(e)
        && matches!(remedy, Remedy1::Missing(_) | Remedy1::MissingBehindMask(_))
    {
        return empty_mask_plan(empty);
    }
    if e.framework == "llama-cpp" {
        return llama_cpp_plan(remedy, &targets);
    }
    let mut plan = match remedy {
        Remedy1::Unknown => pip_plan(e, Vec::new()),
        Remedy1::Covered => Plan1 {
            summary: "No reinstall: the framework's build already includes the gfx target of the GPU it runs on.",
            commands: vec![
                "# The framework's arch list already includes the GPU it runs on, so no reinstall adds kernels for it."
                    .to_owned(),
            ],
            notes: vec![GENERAL_RECIPE_NOTE.to_owned()],
        },
        Remedy1::Missing(_) => missing_plan(e, &targets),
        Remedy1::MissingBehindMask(_) => masked_plan(e, &targets, !e.framework_arch_list.is_empty()),
    };
    // Where no build adds kernels for any target, a rebuild would not either.
    let no_build_only = targets.buildable().is_empty() && !targets.no_build.is_empty();
    if !matches!(remedy, Remedy1::Covered) && !no_build_only {
        // Behind a mask the GPU to build for is not known, as for an install.
        let unknown = Targets1::default();
        let rebuild_targets = if matches!(remedy, Remedy1::MissingBehindMask(_)) {
            &unknown
        } else {
            &targets
        };
        plan.commands
            .push("# llama.cpp: rebuild with AMDGPU_TARGETS set to this GPU's gfx.".to_owned());
        plan.commands
            .push(format!("# {}", llama_cpp_rebuild_line(rebuild_targets)));
    }
    plan
}

/// The plan for targets the build lacks, where the GPU torch runs on is known.
///
/// Where the torch judged is a managed runtime's, importable or not (that
/// runtime is rocm-cli's own to replace), each target with a TheRock
/// family gets its own `rocm install sdk --family <gfx>`, a line to run on a
/// host with one GPU target and a comment on one with more (see `runnable`): ROCm 10 installs one
/// exact target's device payload, so a line per target is the only way every
/// GPU is named, and each install becomes the active runtime, so the lines are
/// alternatives. The command installs no runtime for a target the index
/// publishes no payload for (`AggregateDeviceTarget::resolve` in the TheRock
/// wheel resolver), which a comment after the lines says too.
///
/// Any other torch -- one on `PATH`, one in a venv not activated here that the
/// `PATH` probe could not import, or one whose source is not known -- is fixed
/// only by reinstalling it where it is, so
/// the `pip` reinstall leads and the managed runtime is named as an
/// alternative that leaves it as it is: run as advice, it would make a second
/// torch that `rocm examine` then reads, and the verify line would pass while
/// the one that failed still lacks the GPU.
fn missing_plan(e: &Examination, targets: &Targets1<'_>) -> Plan1 {
    let no_build = targets.no_build_lines();
    if targets.installable.is_empty() {
        if targets.no_family.is_empty() {
            return Plan1 {
                summary: "No ROCm build exists for this GPU's gfx target, so no reinstall adds kernels for it.",
                commands: no_build,
                notes: vec![GENERAL_RECIPE_NOTE.to_owned()],
            };
        }
        return pip_plan(e, no_build);
    }
    let alternatives = targets.installable.len() > 1;
    if e.framework_source != "managed-runtime" {
        let mut plan = pip_plan(e, no_build);
        plan.commands.push(
            if alternatives {
                "# Or PyTorch built for the GPU in a managed runtime, which leaves the environment above as it is (one line per GPU; run the one for the GPU you use):"
            } else {
                "# Or PyTorch built for the GPU in a managed runtime, which leaves the environment above as it is:"
            }
            .to_owned(),
        );
        plan.commands.extend(
            targets
                .installable
                .iter()
                .map(|t| format!("#   {}", sdk_install_line(t))),
        );
        plan.notes
            .push(crate::fix::ARCH_SDK_INSTALL_NOTE.to_owned());
        return plan;
    }
    // `rocm install sdk` installs for the GPU it detects on the host
    // (`detect_host_gfx_target`, which the TheRock wheel resolver pins), not
    // for the target `--family` names. With one GPU target those agree; with
    // more, the line could install for another GPU or be refused, so it is a
    // comment that says so.
    let mut host_targets = amd_gfx_targets(e);
    host_targets.sort();
    host_targets.dedup();
    let runnable = host_targets.len() <= 1;
    let mut commands = no_build;
    commands.push(
        "# Recommended: PyTorch built for the GPU, from TheRock's wheels, in a managed runtime."
            .to_owned(),
    );
    if !runnable {
        commands.push(
            "# `rocm install sdk` installs for the GPU it detects, which on a host with more than one GPU may not be the one named; check which with `rocm examine` first:"
                .to_owned(),
        );
    }
    if alternatives {
        commands.push(
            "# One line per GPU: run the one for the GPU you use; each install becomes the active runtime."
                .to_owned(),
        );
    }
    commands.extend(targets.installable.iter().map(|t| {
        if runnable {
            sdk_install_line(t)
        } else {
            format!("#   {}", sdk_install_line(t))
        }
    }));
    commands.push("# If ROCm publishes no build for that GPU, it installs no runtime.".to_owned());
    let mut served = serving_gfx_targets(e);
    served.sort();
    served.dedup();
    let judged = targets.installable.len() + targets.no_build.len() + targets.no_family.len();
    if served.len() > judged {
        commands.push(
            "# The install replaces the active runtime with one built for that GPU alone, so a GPU the current build covers loses its kernels."
                .to_owned(),
        );
    }
    for target in &targets.no_family {
        commands.push(format!(
            "# {target}: no TheRock family is known for this GPU; a PyTorch ROCm nightly may cover it."
        ));
    }
    Plan1 {
        summary: "Install PyTorch built for this GPU's gfx target. Use HSA_OVERRIDE_GFX_VERSION ONLY as a temporary workaround when no native build exists.",
        commands,
        notes: vec![
            crate::fix::ARCH_SDK_INSTALL_NOTE.to_owned(),
            GENERAL_RECIPE_NOTE.to_owned(),
        ],
    }
}

/// The plan on a host with more than one distinct AMD GPU target and a device
/// mask set: every line is a comment, since the GPU torch runs on is not
/// known. Where the arch list was not read (`arch_known` false), the targets
/// are every GPU's, not ones the build is known to lack, and the lines say so.
///
/// It carries `project_env_notes` like `missing_plan`, since its comment lines
/// point at the `pip` reinstall of a torch the user may have read from `--python`.
fn masked_plan(e: &Examination, targets: &Targets1<'_>, arch_known: bool) -> Plan1 {
    let mut commands = vec![format!(
        "# {} picks the GPU torch runs on, and which one is not read here.",
        device_mask_names(e, "or")
    )];
    let buildable = targets.buildable();
    if !buildable.is_empty() {
        commands.push(if arch_known {
            format!(
                "# The build lacks {}. If the visible GPU is one of them, reinstall torch for it:",
                buildable.join(", ")
            )
        } else {
            format!(
                "# The build's arch list was not read. If it lacks the visible GPU's target (one of {}), reinstall torch for it:",
                buildable.join(", ")
            )
        });
        // A torch of the user's own is reinstalled where it is, as in
        // `missing_plan`; a managed runtime's is replaced.
        let managed = e.framework_source == "managed-runtime";
        if !managed || !targets.no_family.is_empty() {
            commands.push(
                "#   where it is, from a PyTorch ROCm nightly that covers it (the pip lines `rocm fix fix-1-arch` prints)"
                    .to_owned(),
            );
        }
        if !targets.installable.is_empty() {
            commands.push(if managed {
                "#   rocm install sdk --family <its gfx target>".to_owned()
            } else {
                "#   or in a managed runtime, which leaves that torch as it is: rocm install sdk --family <its gfx target>".to_owned()
            });
        }
    }
    commands.extend(targets.no_build_lines());
    let mut notes = vec![GENERAL_RECIPE_NOTE.to_owned()];
    if !targets.installable.is_empty() {
        notes.push(crate::fix::ARCH_SDK_INSTALL_NOTE.to_owned());
    }
    notes.extend(project_env_notes(e));
    Plan1 {
        summary: if arch_known {
            "The framework's build lacks the gfx target of a GPU on this host, and a device mask decides which GPU it runs on: reinstall only if the visible GPU is one it lacks."
        } else {
            "A device mask decides which GPU the framework runs on, and its build's arch list was not read: reinstall only if the build lacks the visible GPU's target."
        },
        commands,
        notes,
    }
}

/// The plan where `empty`, a device mask set to nothing, hides every GPU.
fn empty_mask_plan(empty: &str) -> Plan1 {
    Plan1 {
        summary: "A device mask set to nothing hides every GPU from the runtime: set it to the GPU the framework should use, or unset it, before judging the build.",
        commands: vec![format!(
            "# {empty} is set to nothing, which hides every GPU: set it to the GPU the framework should use, or unset it."
        )],
        notes: vec![GENERAL_RECIPE_NOTE.to_owned()],
    }
}

/// The `pip` reinstall from the generic nightly index, after `first`.
///
/// Where the arch-list evidence came from a managed runtime's torch, which a
/// bare `pip` resolving against the `PATH` interpreter would not touch, the
/// note says so. The pointer to the general recipe goes with that case alone: for
/// a torch read from `--python` this plan *is* the general recipe, `fix-1-arch`,
/// whose notes carry the same caution (`RUN_AS_INTERPRETER_NOTE` in
/// `fix/catalog.rs`, beside this plan's `project_env_notes`).
fn pip_plan(e: &Examination, first: Vec<String>) -> Plan1 {
    let mut commands = first;
    commands.extend([
        "# Recommended: a PyTorch ROCm nightly, which often carries kernels a".to_owned(),
        "# release has not shipped yet. Pick the nightly for the ROCm X.Y release".to_owned(),
        "# you have, not an older one.".to_owned(),
        "pip uninstall -y torch torchvision torchaudio".to_owned(),
        "pip install --pre torch torchvision torchaudio \\\n  --index-url https://download.pytorch.org/whl/nightly/rocm7.14".to_owned(),
    ]);
    let mut notes = vec![
        "TheRock (rocm/TheRock) ships nightly per-gfx wheels and is the preferred fallback when the official pytorch wheel index does not yet cover your gfx target.".to_owned(),
    ];
    if e.framework_source == "managed-runtime" {
        notes.push(GENERAL_RECIPE_NOTE.to_owned());
        notes.push(
            "This host's torch was read from the active managed runtime, not from `PATH`. Run the commands above against that runtime's own interpreter -- `rocm examine --json` names it under framework_notes -- or a bare `pip` will change a different environment and leave this unfixed."
                .to_owned(),
        );
    }
    notes.extend(project_env_notes(e));
    Plan1 {
        summary: "Reinstall the framework from a wheel index that includes this GPU's gfx target. Use HSA_OVERRIDE_GFX_VERSION ONLY as a temporary workaround when no native wheel exists.",
        commands,
        notes,
    }
}

/// The llama.cpp rebuild, never a PyTorch install.
fn llama_cpp_plan(remedy: &Remedy1<'_>, targets: &Targets1<'_>) -> Plan1 {
    if matches!(remedy, Remedy1::Covered) {
        return Plan1 {
            summary: "No rebuild: llama.cpp's build already includes the gfx target of the GPU it runs on.",
            commands: Vec::new(),
            notes: vec![GENERAL_RECIPE_NOTE.to_owned()],
        };
    }
    let mut commands = targets.no_build_lines();
    let summary = if targets.buildable().is_empty() && !targets.no_build.is_empty() {
        "No ROCm build exists for this GPU's gfx target, so no rebuild adds kernels for it."
    } else {
        // Behind a mask the GPU to build for is not known.
        let unknown = Targets1::default();
        let rebuild_targets = if matches!(remedy, Remedy1::MissingBehindMask(_)) {
            &unknown
        } else {
            targets
        };
        commands.push("# llama.cpp: rebuild with AMDGPU_TARGETS set to this GPU's gfx.".to_owned());
        commands.push(format!("# {}", llama_cpp_rebuild_line(rebuild_targets)));
        commands.push("# cmake --build build -j".to_owned());
        "Rebuild llama.cpp with AMDGPU_TARGETS set to this GPU's gfx target."
    };
    // The catalog recipe leads with a PyTorch reinstall, which no llama.cpp
    // plan is.
    Plan1 {
        summary,
        commands,
        notes: vec![GENERAL_RECIPE_NOTE.to_owned()],
    }
}

/// The llama.cpp configure line for the targets a build could add, quoted so
/// that the `;` between two targets reaches cmake rather than ending the
/// command.
fn llama_cpp_rebuild_line(targets: &Targets1<'_>) -> String {
    let buildable = targets.buildable();
    let gfx = if buildable.is_empty() {
        "<gfx_target>".to_owned()
    } else {
        buildable.join(";")
    };
    format!("cmake -B build -DGGML_HIP=ON \"-DAMDGPU_TARGETS={gfx}\"")
}

/// The evidence may describe a project environment's torch (`--python`),
/// which a bare `pip` or `python` in the commands and the
/// verify line does not reach unless that environment is the one on `PATH`.
/// Empty for any other source.
fn project_env_notes(e: &Examination) -> Vec<String> {
    let named_by = match InterpreterOrigin::from_framework_source(&e.framework_source) {
        Some(InterpreterOrigin::PythonFlag) => "the interpreter --python named",
        Some(InterpreterOrigin::ManagedRuntime) | None => return Vec::new(),
    };
    vec![format!(
        "This torch was read from {named_by}. Run every `pip` and `python` line of this fix, its verify line included, as that interpreter (`<interpreter> -m pip ...`), or a bare `pip` can change a different environment and leave this unfixed."
    )]
}

pub(super) fn check_2_hsa_override_unneeded(e: &Examination, symptom: &str) -> Diagnosis {
    let override_val = e
        .env
        .get("HSA_OVERRIDE_GFX_VERSION")
        .cloned()
        .unwrap_or_default();
    if override_val.is_empty() {
        return zero(
            "fix-2-unset-override",
            "HSA_OVERRIDE_GFX_VERSION set unnecessarily",
        );
    }
    let mut score = 30;
    let mut evidence = vec![format!(
        "HSA_OVERRIDE_GFX_VERSION={override_val} is set in the current shell"
    )];

    let (pf_score, pf_ev) = keyword_score(symptom, KEYWORDS_PAGE_FAULT);
    score += pf_score;
    evidence.extend(pf_ev);
    if e.dmesg_amdgpu_tail
        .iter()
        .any(|l| l.to_lowercase().contains("page fault"))
    {
        score += 20;
        evidence.push("kernel ring shows amdgpu page faults".to_owned());
    }

    let framework_arch = &e.framework_arch_list;
    // Every target, not only `serving_gfx_targets`: the override reaches every
    // GPU the runtime sees, so beside an integrated GPU the build lacks it is
    // that GPU the override serves, and calling it unneeded would be wrong.
    let gfx_targets = amd_gfx_targets(e);
    if !framework_arch.is_empty()
        && !gfx_targets.is_empty()
        && gfx_targets.iter().all(|t| framework_arch.contains(t))
    {
        score += 25;
        evidence.push(format!(
            "every detected GPU target ({gfx_targets:?}) is in the framework arch list ({framework_arch:?}); the override is hiding the native gfx."
        ));
    }

    let fix = if e.os_family == "windows" {
        Fix {
            summary: "Clear HSA_OVERRIDE_GFX_VERSION (Windows) and use the native HIP SDK / wheel.".to_owned(),
            commands: vec![
                "# Inspect the User and Machine env scopes:".to_owned(),
                "[Environment]::GetEnvironmentVariable('HSA_OVERRIDE_GFX_VERSION','User')".to_owned(),
                "[Environment]::GetEnvironmentVariable('HSA_OVERRIDE_GFX_VERSION','Machine')".to_owned(),
                "# Clear from the User scope (does NOT affect already-open shells):".to_owned(),
                "[Environment]::SetEnvironmentVariable('HSA_OVERRIDE_GFX_VERSION',$null,'User')".to_owned(),
                "# Or remove via System Properties -> Environment Variables.".to_owned(),
            ],
            fix_id: "fix-2-unset-override".to_owned(),
            verify: "powershell -NoProfile -Command \"[Environment]::GetEnvironmentVariable('HSA_OVERRIDE_GFX_VERSION','User')\"".to_owned(),
            ..Fix::default()
        }
    } else {
        Fix {
            summary: "Unset HSA_OVERRIDE_GFX_VERSION and use the native wheel.".to_owned(),
            commands: vec![
                "unset HSA_OVERRIDE_GFX_VERSION".to_owned(),
                "# Also remove it from ~/.bashrc / ~/.zshrc / ~/.profile if persisted.".to_owned(),
            ],
            fix_id: "fix-2-unset-override".to_owned(),
            // The `rocm fix` catalog's Linux line (needs no Python, which a
            // stock Ubuntu lacks), then the check that clearing the override
            // did not break the GPU. The catalog lines are shared with Windows
            // and cannot assume torch; this arm only builds for a bash host,
            // so it can run a second command after the first. `python3`, not
            // `python`: whatever interpreter has torch, a stock `python3`, a
            // virtual environment and a conda environment all provide it.
            verify: "echo \"${HSA_OVERRIDE_GFX_VERSION:-OK_UNSET}\"; python3 -c \"import torch; print(torch.cuda.is_available())\"".to_owned(),
            ..Fix::default()
        }
    };
    finalize(
        "fix-2-unset-override",
        "HSA_OVERRIDE_GFX_VERSION set on a GPU that has a native wheel",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_6_path_missing(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let env_path = e.env.get("PATH").cloned().unwrap_or_default();
    let windows = e.os_family == "windows";
    let bin_dir;

    if windows {
        let sdk_path = &e.hip_sdk_path;
        bin_dir = if sdk_path.is_empty() {
            r"C:\Program Files\AMD\ROCm\<version>\bin".to_owned()
        } else {
            format!("{sdk_path}\\bin")
        };
        if !sdk_path.is_empty() && !e.hipinfo_present {
            score += 50;
            evidence.push(format!(
                "{sdk_path} exists but hipInfo.exe wasn't found in its bin directory"
            ));
        }
        if !sdk_path.is_empty()
            && !env_path.is_empty()
            && !env_path.to_lowercase().contains(&bin_dir.to_lowercase())
        {
            score += 20;
            evidence.push(format!("{bin_dir} is not in PATH"));
        }
    } else {
        let rocm_path = &e.rocm_path;
        bin_dir = if rocm_path.is_empty() {
            "/opt/rocm/bin".to_owned()
        } else {
            format!("{rocm_path}/bin")
        };
        if !rocm_path.is_empty() && !e.rocminfo_present {
            score += 50;
            evidence.push(format!("{rocm_path} exists but `rocminfo` is not on PATH"));
        }
        if !rocm_path.is_empty() && !env_path.is_empty() && !env_path.contains(&bin_dir) {
            score += 20;
            evidence.push(format!("{bin_dir} is not in $PATH"));
        }
    }

    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_PATH_MISSING);
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero("fix-6-path", "ROCm not on PATH");
    }
    let fix = if windows {
        // The command printed here is the manual-paste twin of the write
        // `crate::fix::runners::path_export_windows` performs, and is built the same
        // way: read the *User* scope, put `bin_dir` first, write the User
        // scope back. `setx PATH "%PATH%;{bin_dir}"` -- what this used to
        // advertise -- is not an equivalent: setx truncates the value at 1024
        // characters while still exiting 0, and `%PATH%` expands to the
        // combined user+system PATH, so pasting it would fold every system
        // entry into the user's own PATH. The escape is the same one the real
        // write uses, so an apostrophe in `bin_dir` cannot end the PowerShell
        // string literal early in the printed copy either.
        let escaped_bin_dir = crate::quoting::ps_single_quote_escape(&bin_dir);
        Fix {
            summary: format!("Add {bin_dir} to your User PATH and reopen the shell."),
            commands: vec![
                format!(
                    "[Environment]::SetEnvironmentVariable('PATH', '{escaped_bin_dir};' + [Environment]::GetEnvironmentVariable('PATH', 'User'), 'User')"
                ),
                "# Or: System Properties -> Environment Variables -> Path -> Edit -> New."
                    .to_owned(),
                "# A PATH change only affects NEW shells; close and reopen this terminal afterwards."
                    .to_owned(),
            ],
            fix_id: "fix-6-path".to_owned(),
            verify: format!(
                "powershell -NoProfile -Command \"& '{escaped_bin_dir}\\hipInfo.exe' | Select-Object -First 5\""
            ),
            ..Fix::default()
        }
    } else {
        Fix {
            summary: format!("Add {bin_dir} to PATH for this shell and persist in your shell rc."),
            // The line `rocm fix` appends, from the one function that builds
            // it (`path_export_line` in `fix/catalog.rs`).
            commands: vec![
                crate::fix::path_export_line(&bin_dir),
                format!(
                    "echo '{}' >> ~/.bashrc",
                    crate::fix::path_export_line(&bin_dir)
                ),
                "# Under zsh use ~/.zshrc; `rocm fix fix-6-path` picks the file for you."
                    .to_owned(),
            ],
            fix_id: "fix-6-path".to_owned(),
            // The `rocm fix` catalog's Linux line. `rocminfo` lives in the bin
            // directory this fix puts on PATH, so it printing the GPU shows
            // both that PATH is fixed and that the GPU is visible. It does
            // not chain `hipcc --version`: a runtime-only install has no
            // `hipcc`, and the chain would fail there with PATH fixed.
            verify: "rocminfo | head -n 5".to_owned(),
            ..Fix::default()
        }
    };
    finalize(
        "fix-6-path",
        "ROCm/HIP binaries not on PATH after install",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_8_wheel_rocm_mismatch(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let windows = e.os_family == "windows";
    let fw_rocm = &e.framework_rocm_version;
    let sys_rocm = if windows {
        &e.hip_sdk_version
    } else {
        &e.rocm_version
    };

    // Only a ROCm build has a HIP release to compare: `release_line` would
    // read a CUDA build's `cuda=12.1` as release 12.1.
    let fw_release = fw_rocm.strip_prefix("hip=").and_then(release_line);
    let sys_release = release_line(sys_rocm);
    // Only meaningful when the framework resolves its HIP from the system: a
    // torch that loads its own from its Python packages (`_rocm_sdk_core`, or a
    // wheel's `torch/lib`) is free to differ from the system's on a completely
    // healthy host, and "reinstall torch" would be wrong there.
    if let (Some(fw), Some(sys)) = (&fw_release, &sys_release)
        && fw != sys
        && framework_loads_system_rocm(e)
    {
        score += 50;
        let runtime = if windows { "HIP SDK" } else { "ROCm" };
        evidence.push(format!(
            "Framework links HIP {fw} but system {runtime} is {sys}"
        ));
    }
    // A torch with no ROCm build at all, in a project environment the user
    // pointed the diagnosis at: a CPU-only wheel (alone, or driven through
    // DirectML) or a CUDA one. Replacing it with a ROCm build is the fix. Only
    // for that environment: the user asked about its torch, where the `python`
    // on PATH may hold a CPU torch for any reason. Only beside an AMD GPU whose
    // detected gfx target has a TheRock build family (`normalize_therock_family`):
    // an undetected or dropped target (gfx803, gfx90c) has no ROCm torch to
    // install. And with no NVIDIA GPU that a CUDA or CPU torch may be meant for.
    let project_env = InterpreterOrigin::from_framework_source(&e.framework_source)
        .is_some_and(InterpreterOrigin::is_project_environment);
    //
    // A device mask picks the GPU torch runs on, which cannot be read here (as
    // for `Remedy1::MissingBehindMask`): behind one, with more than one target,
    // every target must have a build, so the check holds whichever GPU the mask
    // leaves visible; a mask set to nothing hides every GPU.
    let mut targets = amd_gfx_targets(e);
    targets.sort();
    targets.dedup();
    let has_rocm_build = |gfx: &String| normalize_therock_family(gfx).is_some();
    let rocm_target_detected = if empty_device_mask(e).is_some() {
        false
    } else if device_mask_is_set(e) && targets.len() > 1 {
        targets.iter().all(has_rocm_build)
    } else {
        targets.iter().any(has_rocm_build)
    };
    let no_rocm_build = e.framework == "pytorch"
        && !fw_rocm.starts_with("hip=")
        && project_env
        && e.has_amd_gpu
        && rocm_target_detected
        && !e.has_nvidia_gpu;
    if no_rocm_build {
        score += 50;
        let version = &e.framework_version;
        evidence.push(if let Some(cuda) = fw_rocm.strip_prefix("cuda=") {
            format!("torch {version} is a CUDA {cuda} build, not a ROCm build: it cannot use this AMD GPU")
        } else if e.framework_directml {
            format!("torch {version} is a CPU-only build with torch-directml beside it: it runs on DirectML, not ROCm")
        } else {
            format!("torch {version} is a CPU-only build: it runs on the CPU and never uses this AMD GPU")
        });
    }
    if score > 0 && !e.framework_hip_library.is_empty() {
        evidence.push(format!(
            "torch loads the HIP runtime library {}",
            e.framework_hip_library
        ));
    }

    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_LIB_MISMATCH);
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero("fix-8-wheel-rocm", FIX_8_TITLE);
    }
    let fix = if windows {
        Fix {
            summary: if no_rocm_build {
                "Replace this torch with a ROCm build of torch: TheRock publishes Windows ROCm wheels, each for a HIP SDK X.Y release."
            } else {
                "Reinstall the framework from a wheel index for the HIP SDK X.Y release you have installed (or install the HIP SDK X.Y release the wheel needs)."
            }
            .to_owned(),
            commands: vec![
                "pip uninstall -y torch torchvision torchaudio".to_owned(),
                "# TheRock publishes Windows ROCm wheels per HIP SDK release:".to_owned(),
                "#   https://github.com/ROCm/TheRock".to_owned(),
                "# Match the wheel index to the HIP SDK X.Y release you have on disk.".to_owned(),
                "python -c \"import torch; print(torch.__version__, torch.version.hip)\"".to_owned(),
            ],
            fix_id: "fix-8-wheel-rocm".to_owned(),
            verify: "python -c \"import torch; print(torch.cuda.is_available(), torch.version.hip)\"".to_owned(),
            notes: project_env_notes(e),
            ..Fix::default()
        }
    } else {
        Fix {
            summary: if no_rocm_build {
                "Replace this torch with a ROCm build of torch, from the wheel index for the system ROCm X.Y release (or the newest index, if this host has no system ROCm)."
            } else {
                "Reinstall the framework from the wheel index that matches the system ROCm X.Y release (or upgrade the system ROCm to match the wheel)."
            }
            .to_owned(),
            commands: vec![
                "pip uninstall -y torch torchvision torchaudio".to_owned(),
                "# Install the index for the ROCm X.Y release `rocm examine` reports:".to_owned(),
                "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.14".to_owned(),
                "# ROCm 10 has no released PyTorch index yet; it is on the nightly channel:".to_owned(),
                "pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/rocm10.0".to_owned(),
                "# Then re-check:".to_owned(),
                "python -c \"import torch; print(torch.__version__, torch.version.hip)\"".to_owned(),
            ],
            fix_id: "fix-8-wheel-rocm".to_owned(),
            verify: "python -c \"import torch; print(torch.cuda.is_available(), torch.version.hip)\"".to_owned(),
            notes: project_env_notes(e),
            ..Fix::default()
        }
    };
    finalize("fix-8-wheel-rocm", FIX_8_TITLE, score, evidence, fix)
}

/// Every way check_8 raises this fix: a ROCm build for another release, a torch
/// with no ROCm build at all, or the symptom's keywords alone.
const FIX_8_TITLE: &str = "Framework wheel not built for the system's ROCm X.Y release";

/// Extract the `X.Y` release line from a version-ish string: `6.4` from
/// `hip=6.4.43482` or `6.4.1`.
///
/// `check_8` compares this, not the bare major, on purpose: ROCm PyTorch wheels
/// are built and indexed per `X.Y` (`whl/rocm6.4`), so a torch built for 6.3
/// beside a system 6.4 is a mismatch even though both are ROCm 6. The patch
/// level is dropped because the wheel index does not carry it.
///
/// Returns `None` when the string has no minor, e.g. a framework that reports
/// only `hip=7`. `check_8` then skips the version comparison and scores on the
/// symptom alone, as it did before this function was renamed from
/// `major_version`; the regex is unchanged.
///
/// Unlike `report.rs`'s `major_minor`, which reads only a leading all-digit
/// `X[.Y]` and keeps a bare major, this takes the first `X.Y` anywhere in the
/// string and returns `None` when there is no minor.
fn release_line(s: &str) -> Option<String> {
    let re = Regex::new(r"(\d+)\.(\d+)").ok()?;
    let caps = re.captures(s)?;
    Some(format!("{}.{}", &caps[1], &caps[2]))
}

/// The part of the evidence line fix-9 adds, when no device mask is set, that
/// does not vary with the platform.
///
/// fix-9 builds the line from this constant, so a test that asserts a
/// diagnosis lacks it (the e2e scenarios for a set visibility variable) cannot
/// drift from the wording and pass vacuously.
pub const IGPU_BOTH_GPUS_VISIBLE_EVIDENCE: &str = "runtime sees BOTH GPUs";

pub(super) fn check_9_igpu_dgpu_collision(e: &Examination, symptom: &str) -> Diagnosis {
    if !(e.has_apu && e.has_discrete_amd) {
        return zero("fix-9-igpu-dgpu", "iGPU+dGPU collision");
    }
    let mut score = 40;
    let mut evidence = vec!["machine has both an AMD APU and an AMD discrete GPU".to_owned()];
    if !device_mask_is_set(e) {
        score += 25;
        evidence.push(format!(
            "no {} is set; {IGPU_BOTH_GPUS_VISIBLE_EVIDENCE}",
            device_mask_names(e, "or")
        ));
    }
    // On a host whose framework build covers the discrete GPU and lacks only
    // the integrated one, an ISA error is the integrated GPU's, and hiding it
    // is the remedy: fix-1-arch steps back there, and the paste counts here.
    let set_aside = set_aside_targets_the_paste_points_at(e, symptom);
    if !set_aside.is_empty() {
        let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_INVALID_ISA);
        if kw_score > 0 {
            score += kw_score;
            evidence.extend(kw_ev);
            evidence.push(format!(
                "the framework build covers the discrete GPU but not integrated GPU target(s) {set_aside:?}, so the pasted error points at the integrated GPU"
            ));
        }
    }
    if symptom_matches(symptom, r"(crash|segfault|signal 11)") {
        score += 15;
        evidence.push("user mentions a crash / segfault".to_owned());
    }

    let gfx_targets = amd_gfx_targets(e);
    // Name the discrete GPU explicitly instead of guessing by gfx number: on
    // RDNA3 the integrated APU (gfx1103 / gfx115x) can outrank its discrete
    // neighbor (gfx1100/1101/1102), so "the higher-numbered target is the dGPU"
    // is actively wrong for exactly the APU+dGPU pairing this check fires on.
    let discrete_targets: Vec<String> = e
        .gpus
        .iter()
        .filter(|g| g.is_amd && g.is_apu == Some(false) && !g.gfx_target.is_empty())
        .map(|g| g.gfx_target.clone())
        .collect();
    let apu_targets: Vec<String> = e
        .gpus
        .iter()
        .filter(|g| g.is_amd && g.is_apu == Some(true) && !g.gfx_target.is_empty())
        .map(|g| g.gfx_target.clone())
        .collect();
    let note = if discrete_targets.is_empty() {
        format!(
            "Detected gfx targets: {gfx_targets:?}. Pin HIP_VISIBLE_DEVICES to the discrete GPU so the integrated APU is hidden."
        )
    } else {
        format!(
            "Detected gfx targets: {gfx_targets:?}. Discrete GPU(s): {discrete_targets:?}; integrated APU(s): {apu_targets:?}. Pin HIP_VISIBLE_DEVICES to the discrete GPU - do not assume the higher-numbered gfx target is the dGPU (on RDNA3 the APU can be higher)."
        )
    };
    // The catalog classes this NEEDS-ARG, which is what the marker now says:
    // without --device-index both the Linux and Windows runners only print the
    // query that finds the index and change nothing. The note used to end
    // "despite being marked AUTO", which was true of the old flat flag and is
    // exactly the overstatement this change removes.
    let note = format!(
        "{note} Without --device-index, `rocm fix` only prints this query and makes no change."
    );
    // The query, the change and the verify line are the catalog's own
    // (`IGPU_*` in `fix/catalog.rs`), which the runner prints too. The index is
    // a placeholder: which device is the discrete GPU is the user's to read off
    // the query, and `rocm fix` needs it as `--device-index`.
    let (summary, query_comment, query, pin) = if e.os_family == "windows" {
        (
            "Pin the HIP runtime to the discrete GPU with HIP_VISIBLE_DEVICES so the iGPU is hidden.",
            "# Confirm which index is the dGPU (hipInfo.exe output order):",
            crate::fix::IGPU_QUERY_WINDOWS,
            crate::fix::IGPU_PIN_WINDOWS,
        )
    } else {
        (
            "Pin the runtime to the discrete GPU with HIP_VISIBLE_DEVICES so the iGPU is hidden.",
            "# Confirm which index is the dGPU (`rocminfo` output order):",
            crate::fix::IGPU_QUERY_LINUX,
            crate::fix::IGPU_PIN_LINUX,
        )
    };
    let fix = Fix {
        summary: summary.to_owned(),
        commands: vec![
            query_comment.to_owned(),
            query.to_owned(),
            "# Then pin the runtime to it, with its index in place of <dGPU-index>".to_owned(),
            "# (`rocm fix fix-9-igpu-dgpu --device-index N` persists it for you):".to_owned(),
            pin.to_owned(),
            "# The change only reaches NEW shells; open one before the verify line.".to_owned(),
        ],
        fix_id: "fix-9-igpu-dgpu".to_owned(),
        verify: crate::fix::IGPU_VERIFY.to_owned(),
        notes: vec![note],
        ..Fix::default()
    };
    finalize(
        "fix-9-igpu-dgpu",
        "iGPU enumerated alongside dGPU and destabilising the runtime",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_20_gpu_unsupported_by_rocm(e: &Examination, _symptom: &str) -> Diagnosis {
    const ID: &str = "info-20-gpu-no-rocm-support";
    const TITLE: &str = "GPU has no ROCm/HIP support (Vulkan backend still works)";

    // "This host has no ROCm/HIP support" is a claim about the whole machine,
    // so one unsupported GPU is not enough to make it: an APU+dGPU laptop with
    // a gfx90c iGPU next to a supported discrete card does have ROCm support,
    // via the dGPU. Firing there would top-rank "GPU has no ROCm/HIP support"
    // ahead of `fix-9-igpu-dgpu` (40, below MIN_SCORE_FOR_MATCH) -- which is
    // the entry that actually addresses that pairing -- and tell a user with
    // working hardware the opposite of the truth. That is the same misleading
    // top-ranked diagnosis this ticket exists to remove, on another host shape.
    //
    // An AMD GPU whose gfx target is empty is *undetected*, not supported, and
    // it blocks the claim too: we cannot say the host has no ROCm support while
    // a card we failed to identify is sitting in it.
    //
    // "Unsupported" is `host_gpu::gfx_target_has_no_rocm_build`, not a second
    // list of target names here. That predicate is the one the install path
    // already refuses on, it is token-normalised (so `gfx90c:xnack-` and
    // uppercase answer the same), and it is deliberately narrower than
    // `normalize_therock_family` returning `None` -- which also answers `None`
    // for a target this catalog simply does not recognise yet. Conflating
    // "confirmed unsupported" with "unrecognised" would turn a detection gap
    // into a false claim about the hardware; keeping a bare copy of the target
    // names here would let the two drift into disagreeing about the same card.
    let targets = amd_gfx_targets(e);
    let all_unsupported = !targets.is_empty()
        && targets.len() == amd_gpu_count(e)
        && targets
            .iter()
            .all(|gfx| crate::host_gpu::gfx_target_has_no_rocm_build(gfx));
    if !all_unsupported {
        return zero(ID, TITLE);
    }
    let gfx = targets.join(", ");

    // A real `Fix`, classed `DIAGNOSE-ONLY` in the catalog, rather than
    // `fix: None`. The class exists to say "detected, explained, no remedy",
    // and routing through it keeps one promise true across every surface:
    // `rocm diagnose` prints `apply with: rocm fix <id>` for every cause,
    // README and `--help` say `rocm fix` takes that id, and `rocm fix
    // info-20-gpu-no-rocm-support` answers -- by naming the problem and exiting
    // 0 without touching the machine. A `None` here would have made the printed
    // command a lie for this one id and left `--json` consumers a null to learn
    // about.
    let fix = Fix {
        // Deliberately a claim about the GPU and not about what `rocm serve`
        // will do. "`rocm serve` already picks a Vulkan engine on this host" was
        // neither: `default_engine_for_host` answers lemonade here, but a
        // configured default outranks it, and whether Lemonade then lands on
        // Vulkan is its own runtime choice over
        // `LLAMACPP_BACKEND_PRIORITY ["rocm","vulkan"]`. A note promising an
        // outcome this catalog does not decide would be false for anyone who
        // had set an engine. The wording below matches `therock`'s refusal for
        // the same hardware, which is the other place a user meets this fact.
        summary: "No ROCm/HIP runtime build exists for this architecture, so there is nothing to install or configure. Vulkan-based engines do not use ROCm and work on it; Lemonade, the default engine here, is one.".to_owned(),
        fix_id: ID.to_owned(),
        notes: vec![
            "HSA_OVERRIDE_GFX_VERSION is NOT a workaround here: it makes the runtime load kernels built for another architecture, which faults at runtime rather than adding support.".to_owned(),
            "To use this GPU for inference, serve with a Vulkan-capable engine. If you have set a default engine that needs ROCm, that one will not work here; `rocm serve --engine lemonade` does not need it.".to_owned(),
        ],
        ..Fix::default()
    };

    finalize(
        ID,
        TITLE,
        60,
        vec![format!(
            "Detected GPU architecture {gfx} has no ROCm/HIP runtime build. \
             Vulkan-based engines (the default Lemonade backend) still work on it."
        )],
        fix,
    )
}

/// fix-26's id. Named here because [`super::report`] decides when it is advice.
pub(super) const MIXED_VENDOR_FIX_ID: &str = "fix-26-mixed-vendor-gpus";

/// fix-26's score as advice: below [`super::MIN_SCORE_FOR_MATCH`] on purpose,
/// because on its own the host state says what HIP reads, not that it caused
/// the failure.
pub(super) const MIXED_VENDOR_ADVICE_SCORE: i32 = 30;

/// fix-26's score when the pasted error is the failure its host state
/// produces whatever the machine has: vLLM's refusal of differing lists, or no
/// device under an empty CUDA list.
pub(super) const MIXED_VENDOR_CAUSE_SCORE: i32 = 75;

/// vLLM's refusal when `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` differ
/// (`_sync_hip_cuda_env_vars` in its `vllm/platforms/rocm.py`), lowercased.
const VLLM_VISIBILITY_CONFLICT_PATTERN: &str = r"inconsistent gpu visibility env vars";

/// What a ROCm program prints when HIP sees no GPU, lowercased.
const NO_HIP_DEVICE_PATTERN: &str =
    r"(hiperrornodevice|no hip gpus are available|no rocm-capable device)";

/// A CUDA device list reaching ROCm programs on a machine with an AMD GPU and
/// an NVIDIA GPU.
///
/// HIP reads `CUDA_VISIBLE_DEVICES` as well as its own variable: it takes
/// `HIP_VISIBLE_DEVICES` whenever that is set and `CUDA_VISIBLE_DEVICES`
/// otherwise (the device-list choice in the ROCm runtime's `rocclr`, in
/// `device/rocm/rocdevice.cpp` on Linux and `device/pal/paldevice.cpp` on
/// Windows). A set but empty variable counts as set and selects no GPU: rocclr's
/// flag loader (`utils/flags.cpp`) stores it as a space, which no device list
/// accepts. A list written for the NVIDIA GPU therefore also picks the AMD
/// GPUs. vLLM on ROCm refuses to start when the two variables are both
/// non-empty and different (`_sync_hip_cuda_env_vars` in its
/// `vllm/platforms/rocm.py`, which reads an empty value as unset); `rocm serve`
/// sets `HIP_VISIBLE_DEVICES` for its vLLM engine (`apply_gpu_visibility` in
/// `rocm-engine-protocol`), so an inherited CUDA list meets that check there
/// even when the shell sets no HIP list.
///
/// Advice unless the pasted error confirms it. Which AMD GPUs a non-empty list
/// leaves HIP depends on how rocclr parses it on each platform and on GPUs this
/// examination cannot count the way HIP does, so the entry states what HIP
/// reads and predicts nothing; [`super::report`]'s `is_advice_only` keeps it
/// from standing in for the upstream route. It is a cause only where the paste
/// is the failure the setting produces on any machine: vLLM's refusal while a
/// non-empty CUDA list is set on Linux, or a no-device error under an empty
/// CUDA list. With `HIP_VISIBLE_DEVICES` set, HIP ignores the CUDA list, so
/// only the vLLM conflict is left, and vLLM does not run on native Windows.
pub(super) fn check_26_mixed_vendor_gpus(e: &Examination, symptom: &str) -> Diagnosis {
    const TITLE: &str =
        "A CUDA device list reaches ROCm programs on a machine with AMD and NVIDIA GPUs";

    if !(e.has_nvidia_gpu && amd_gpu_count(e) > 0) {
        return zero(MIXED_VENDOR_FIX_ID, TITLE);
    }
    let Some(cuda) = e.env.get("CUDA_VISIBLE_DEVICES") else {
        return zero(MIXED_VENDOR_FIX_ID, TITLE);
    };
    let windows = e.os_family == "windows";
    let (finding, confirmed_by) = match e.env.get("HIP_VISIBLE_DEVICES") {
        // HIP reads its own variable. An empty one hides every AMD GPU whatever
        // the CUDA list says, which is not this entry's to report, and vLLM
        // reads an empty value as unset, so only two non-empty, different lists
        // conflict.
        Some(hip) => {
            if hip.is_empty() || cuda.is_empty() || hip == cuda || windows {
                return zero(MIXED_VENDOR_FIX_ID, TITLE);
            }
            (
                format!(
                    "HIP_VISIBLE_DEVICES={hip} and CUDA_VISIBLE_DEVICES={cuda} are both set and \
                     differ: HIP reads only HIP_VISIBLE_DEVICES, and vLLM refuses to start when \
                     the two are non-empty and differ"
                ),
                VLLM_VISIBILITY_CONFLICT_PATTERN,
            )
        }
        None if cuda.is_empty() => (
            "CUDA_VISIBLE_DEVICES is set but empty and HIP_VISIBLE_DEVICES is unset, so HIP \
             reads the empty list and sees no AMD GPU"
                .to_owned(),
            NO_HIP_DEVICE_PATTERN,
        ),
        None => (
            format!(
                "CUDA_VISIBLE_DEVICES={cuda} is set and HIP_VISIBLE_DEVICES is unset, so HIP \
                 reads it as its own list of AMD GPUs; an index HIP does not have, or an NVIDIA \
                 GPU UUID, first in the list hides every AMD GPU"
            ),
            // Whether this list leaves HIP a GPU depends on the count HIP sees,
            // so no no-device paste confirms it. vLLM's refusal does on Linux:
            // something set HIP_VISIBLE_DEVICES for the process that refused,
            // as `rocm serve` does for its vLLM engine.
            if windows {
                ""
            } else {
                VLLM_VISIBILITY_CONFLICT_PATTERN
            },
        ),
    };
    let mut evidence = vec![
        "machine has both an AMD GPU and an NVIDIA GPU".to_owned(),
        finding,
    ];
    let score = if !confirmed_by.is_empty() && symptom_matches(symptom, confirmed_by) {
        evidence.push("the pasted error is the failure this setting produces".to_owned());
        MIXED_VENDOR_CAUSE_SCORE
    } else {
        MIXED_VENDOR_ADVICE_SCORE
    };

    // The catalog's plan, as the `fix-26` recipe in `fix/catalog.rs` prints
    // it; `SAME_PLAN_IDS` holds the two copies' command lines and notes
    // together, and `the_mixed_vendor_plan_matches_the_catalog_line_for_line`
    // the comment lines too.
    let fix = Fix {
        summary: "Keep CUDA_VISIBLE_DEVICES out of the environment ROCm programs start with: HIP reads it whenever HIP_VISIBLE_DEVICES is unset, and vLLM refuses to start when the two are non-empty and differ.".to_owned(),
        commands: vec![
            "# Linux, in the shell you start ROCm programs from:".to_owned(),
            "unset CUDA_VISIBLE_DEVICES".to_owned(),
            "# Windows PowerShell, in the window you start ROCm programs from:".to_owned(),
            "Remove-Item Env:CUDA_VISIBLE_DEVICES".to_owned(),
        ],
        fix_id: MIXED_VENDOR_FIX_ID.to_owned(),
        verify: "rocm diagnose".to_owned(),
        notes: vec![
            "If a shell profile or the user environment sets CUDA_VISIBLE_DEVICES, remove it there and set it on the NVIDIA programs' own command lines instead, so ROCm programs never inherit it.".to_owned(),
            "To choose among AMD GPUs, set HIP_VISIBLE_DEVICES. HIP numbers only the AMD GPUs, from 0, in the order rocminfo (Linux) or hipInfo (Windows) lists them; rocminfo also lists CPU agents, which HIP does not count.".to_owned(),
            "Run the verify line in a shell that no longer has CUDA_VISIBLE_DEVICES: there rocm diagnose stops listing this entry.".to_owned(),
        ],
        ..Fix::default()
    };
    finalize(MIXED_VENDOR_FIX_ID, TITLE, score, evidence, fix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnose::test_support::{igpu_dgpu_host, linux_base, mixed_vendor_host, wsl_base};
    #[cfg(unix)]
    use crate::diagnose::test_support::{run_in_sh, stub_bin_dir};
    use crate::diagnose::{
        DiagnoseReport, HIGH_CONFIDENCE, MIN_SCORE_FOR_MATCH, Route, diagnose, render_report_text,
    };
    use crate::examine::Gpu;
    use crate::fix::{OLDEST_ROCM_MAJOR_THE_CLI_INSTALLS, torch_rocm_indexes_named_in};
    use crate::rocm_install::discover_rocm_installs_in;

    /// A host whose framework HIP release differs from its system ROCm: torch on
    /// HIP 7.14, a system ROCm 6.4 beside it.
    fn hip_release_differs_from_system_rocm(framework_source: &str) -> Examination {
        Examination {
            framework: "pytorch".to_owned(),
            framework_rocm_version: "hip=7.14.60850".to_owned(),
            framework_source: framework_source.to_owned(),
            rocm_version: "6.4.1".to_owned(),
            ..linux_base()
        }
    }

    /// A remedy has to be able to resolve the mismatch that produced it.
    ///
    /// `check_8` fires when the framework's HIP `X.Y` release differs from the
    /// system ROCm's, and tells the user to pick the wheel index matching their
    /// system. If every index it names is older than any ROCm this CLI installs,
    /// there is nothing to pick: following the instruction installs a torch for
    /// a ROCm release older than any this CLI installs, so its `X.Y` cannot match
    /// the system's, and this same check fires again on the result. A remedy that
    /// re-creates its own precondition is worse than none, because the user has
    /// spent a reinstall to arrive back where they started.
    #[test]
    fn the_wheel_mismatch_remedy_can_resolve_the_mismatch_it_reports() {
        let machine = Examination {
            framework: "pytorch".to_owned(),
            framework_rocm_version: "hip=6.4.43482".to_owned(),
            framework_source: "path".to_owned(),
            rocm_version: "7.14.60850".to_owned(),
            ..linux_base()
        };

        let hit = check_8_wheel_rocm_mismatch(&machine, "");
        // Non-vacuity: without the finding there is no remedy to judge, and the
        // assertions below would pass against a check that never fires.
        let fix = hit
            .fix
            .as_ref()
            .expect("a HIP 6 torch against a ROCm 7 system is the mismatch this check exists for");

        let named = torch_rocm_indexes_named_in(fix.commands.iter().map(String::as_str));
        assert!(
            !named.is_empty(),
            "the remedy names no wheel index at all, so \"pick the one that matches\" points at \
             nothing: {:?}",
            fix.commands
        );
        // Every index, not merely one of them. "At least one is current" would
        // pass with a stale line sitting beside a good one, and the user picking
        // between them has no way to tell which is which -- that is the same
        // position this defect put them in to begin with.
        let stale: Vec<_> = named
            .iter()
            .filter(|(major, _)| *major < OLDEST_ROCM_MAJOR_THE_CLI_INSTALLS)
            .collect();
        assert!(
            stale.is_empty(),
            "this remedy offers an index older than ROCm {OLDEST_ROCM_MAJOR_THE_CLI_INSTALLS}, \
             which this CLI installs. A user who picks that line installs a torch for a major \
             they do not have, and this same check fires again on the result: {stale:?}"
        );
    }

    #[test]
    fn a_managed_runtimes_hip_is_not_measured_against_the_system_rocm() {
        // A managed runtime's torch loads HIP from a sibling `_rocm_sdk_core`
        // package inside the runtime, never from the system install, so the two
        // releases are free to differ on a perfectly healthy host. Before
        // `examine` probed the runtime this could not fire, because the field it
        // reads was always empty; now that it is populated, the comparison has
        // to be told when it is meaningless -- or fixing the probe would hand
        // every such host a spurious "reinstall torch".
        let managed = diagnose(&hip_release_differs_from_system_rocm("managed-runtime"), "");
        assert!(
            !managed.matched.iter().any(|d| d.id == "fix-8-wheel-rocm"),
            "a managed runtime must not be told to reinstall torch: {:?}",
            managed
                .matched
                .iter()
                .map(|d| (&d.id, d.score))
                .collect::<Vec<_>>()
        );

        // The same host, same versions, with torch coming from the ambient
        // interpreter: there the comparison is exactly right, and the checker
        // must keep its full strength.
        let ambient = diagnose(&hip_release_differs_from_system_rocm("path"), "");
        let finding = ambient
            .matched
            .iter()
            .find(|d| d.id == "fix-8-wheel-rocm")
            .expect("an ambient torch built against a different ROCm release is a real mismatch");
        assert!(
            finding.score >= MIN_SCORE_FOR_MATCH,
            "the version evidence alone has to establish it: {}",
            finding.score
        );
    }

    /// `check_8` compares the `X.Y` release line, because that is how ROCm
    /// PyTorch wheels are indexed (`whl/rocm6.4`). Its title once said "ROCm
    /// major" over this same comparison, so this pins both the comparison and
    /// that neither title names the major again.
    #[test]
    fn the_wheel_mismatch_compares_the_x_y_release_and_says_so() {
        let host = |framework_rocm_version: &str| Examination {
            framework: "pytorch".to_owned(),
            framework_rocm_version: framework_rocm_version.to_owned(),
            framework_source: "path".to_owned(),
            rocm_version: "6.4.1".to_owned(),
            ..linux_base()
        };

        // Same major, different minor: a mismatch.
        let minor = check_8_wheel_rocm_mismatch(&host("hip=6.3.42131"), "");
        assert_eq!(
            minor.evidence,
            vec!["Framework links HIP 6.3 but system ROCm is 6.4".to_owned()],
            "a 6.3 torch beside a 6.4 system is built for another wheel index"
        );
        assert!(minor.score >= MIN_SCORE_FOR_MATCH, "{}", minor.score);

        // Same X.Y, different patch: the same wheel index, so no mismatch.
        let patch = check_8_wheel_rocm_mismatch(&host("hip=6.4.43482"), "");
        assert_eq!(patch.score, 0, "{:?}", patch.evidence);

        // No minor to compare: the comparison is skipped, not read as a mismatch.
        let no_minor = check_8_wheel_rocm_mismatch(&host("hip=7"), "");
        assert_eq!(no_minor.score, 0, "{:?}", no_minor.evidence);

        let catalog_title = crate::fix::catalog_manifest()
            .entries
            .into_iter()
            .find(|entry| entry.id == "fix-8-wheel-rocm")
            .map(|entry| entry.title)
            .expect("fix-8-wheel-rocm is in the recipe catalog");
        for title in [minor.title.as_str(), catalog_title.as_str()] {
            assert!(
                title.contains("X.Y") && !title.contains("major"),
                "the title must name what is compared: {title}"
            );
        }
    }

    /// The symptom diagnose-67 uses raises fix-8 from its keywords alone, on
    /// every platform family the check is registered for, whatever the host's
    /// own ROCm: `libamdhip64.so` scores 50 and the loader failure 25, and the
    /// version comparison can only add to that. This is what lets the scenario
    /// run untagged on every lane.
    #[test]
    fn a_library_load_error_alone_raises_the_wheel_mismatch_on_every_family() {
        let symptom = "libamdhip64.so.6: cannot open shared object file";
        let windows = Examination {
            os_family: "windows".to_owned(),
            ..Examination::default()
        };
        for host in [linux_base(), windows, wsl_base()] {
            let report = diagnose(&host, symptom);
            let finding = report
                .matched
                .iter()
                .find(|d| d.id == "fix-8-wheel-rocm")
                .unwrap_or_else(|| panic!("no fix-8 on {}: {report:?}", host.os_family));
            assert!(
                finding.score >= MIN_SCORE_FOR_MATCH,
                "{}: {}",
                host.os_family,
                finding.score
            );
        }
    }

    #[test]
    fn check_20_is_silent_without_a_confirmed_unsupported_gpu() {
        assert_eq!(
            check_20_gpu_unsupported_by_rocm(&Examination::default(), "").score,
            0,
            "a host with no GPUs at all must not match"
        );

        let supported = Examination {
            gpus: vec![Gpu {
                gfx_target: "gfx1100".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..Examination::default()
        };
        assert_eq!(
            check_20_gpu_unsupported_by_rocm(&supported, "").score,
            0,
            "a gfx target ROCm supports must not match: {:?}",
            check_20_gpu_unsupported_by_rocm(&supported, "")
        );
    }

    #[test]
    fn check_20_is_silent_when_a_supported_gpu_sits_beside_the_unsupported_one() {
        // An APU+dGPU laptop: a gfx90c iGPU next to a supported discrete card.
        // This host *does* have ROCm support, through the dGPU, so the
        // whole-machine claim must not be made -- and in particular must not
        // out-rank `fix-9-igpu-dgpu`, which is the entry for this pairing.
        let apu_plus_dgpu = Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: true,
            has_apu: true,
            has_discrete_amd: true,
            gpus: vec![
                Gpu {
                    name: "AMD Radeon Vega 7".to_owned(),
                    gfx_target: "gfx90c".to_owned(),
                    is_amd: true,
                    is_apu: Some(true),
                    ..Gpu::default()
                },
                Gpu {
                    name: "AMD Radeon RX 7900 XTX".to_owned(),
                    gfx_target: "gfx1100".to_owned(),
                    is_amd: true,
                    is_apu: Some(false),
                    ..Gpu::default()
                },
            ],
            env: std::collections::BTreeMap::from([(
                "HIP_VISIBLE_DEVICES".to_owned(),
                "1".to_owned(),
            )]),
            ..Examination::default()
        };
        assert_eq!(
            check_20_gpu_unsupported_by_rocm(&apu_plus_dgpu, "").score,
            0,
            "a supported dGPU beside the unsupported iGPU means the host is not \
             without ROCm support: {:?}",
            check_20_gpu_unsupported_by_rocm(&apu_plus_dgpu, "")
        );

        let report = diagnose(&apu_plus_dgpu, "");
        assert!(
            !report
                .matched
                .iter()
                .any(|d| d.id == "info-20-gpu-no-rocm-support"),
            "and it must not reach the report at all, where its flat 60 would \
             rank above fix-9-igpu-dgpu's 40: {:?}",
            report
                .matched
                .iter()
                .map(|d| (&d.id, d.score))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn check_20_is_silent_while_another_amd_gpu_is_still_unidentified() {
        // An AMD GPU with an empty gfx target is undetected, not supported.
        // Claiming the host has no ROCm support while a card we could not
        // identify is in it would turn a detection gap into a false claim --
        // the same trap `host_gpu::gfx_target_has_no_rocm_build`'s doc comment
        // avoids.
        let e = Examination {
            has_amd_gpu: true,
            gpus: vec![
                Gpu {
                    gfx_target: "gfx90c".to_owned(),
                    is_amd: true,
                    ..Gpu::default()
                },
                Gpu {
                    name: "AMD unknown device".to_owned(),
                    gfx_target: String::new(),
                    is_amd: true,
                    ..Gpu::default()
                },
            ],
            ..Examination::default()
        };
        assert_eq!(
            check_20_gpu_unsupported_by_rocm(&e, "").score,
            0,
            "an unidentified AMD GPU blocks the whole-machine claim: {:?}",
            check_20_gpu_unsupported_by_rocm(&e, "")
        );
    }

    #[test]
    fn check_20_names_the_detected_architecture_and_carries_no_commands() {
        let e = Examination {
            gpus: vec![Gpu {
                gfx_target: "gfx90c".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..Examination::default()
        };
        let finding = check_20_gpu_unsupported_by_rocm(&e, "");
        assert!(
            finding.score >= MIN_SCORE_FOR_MATCH,
            "a confirmed-unsupported GPU is a real finding: {finding:?}"
        );
        let fix = finding
            .fix
            .as_ref()
            .expect("the catalog entry is carried even though it has no remedy");
        assert_eq!(
            fix.fix_id, "info-20-gpu-no-rocm-support",
            "the embedded fix-id has to be the catalog id `rocm fix` resolves: {finding:?}"
        );
        assert!(
            fix.commands.is_empty() && fix.verify.is_empty(),
            "there is nothing to run and nothing to verify: {finding:?}"
        );
        assert!(
            finding.evidence.iter().any(|ev| ev.contains("gfx90c")),
            "the evidence must name the architecture: {finding:?}"
        );
    }

    #[test]
    fn rendering_keeps_the_apply_with_line_for_a_cause_with_nothing_to_run() {
        let report = DiagnoseReport {
            matched: vec![check_20_gpu_unsupported_by_rocm(
                &Examination {
                    gpus: vec![Gpu {
                        gfx_target: "gfx90c".to_owned(),
                        is_amd: true,
                        ..Gpu::default()
                    }],
                    ..Examination::default()
                },
                "",
            )],
            has_match: true,
            min_score_for_match: MIN_SCORE_FOR_MATCH,
            high_confidence_threshold: HIGH_CONFIDENCE,
            route_when_no_match: Route {
                target: "github".to_owned(),
                url: "https://example.invalid".to_owned(),
            },
            out_of_scope: None,
            model: None,
            provenance: None,
            python_environment: None,
        };
        let out = render_report_text(&report, 5);
        assert!(
            out.contains("apply with: rocm fix info-20-gpu-no-rocm-support"),
            "the id the report prints has to be one `rocm fix` accepts:\n{out}"
        );
        assert!(
            out.contains("gfx90c"),
            "the evidence must still render:\n{out}"
        );
        // Not rendered from the checker's own `class` -- `check_20` returns the
        // `Fix::default()` PRINT-ONLY until `take_applicability_from_the_catalog`
        // fills it from the catalog, which is what the full `diagnose()` path does and
        // what `fix_13_does_not_fire_on_a_lemonade_vulkan_host_with_no_hip_evidence`
        // asserts. This one pins the lines that do not depend on it.
        assert!(
            !out.contains("   $ "),
            "a cause with no commands must not print an empty command block:\n{out}"
        );
        assert!(
            !out.contains("verify after fix:"),
            "and nothing to verify means no verify line:\n{out}"
        );
    }

    #[test]
    fn arch_not_in_wheel_strong_signal() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let report = diagnose(&e, "HSA_STATUS_ERROR_INVALID_ISA");
        let top = &report.matched[0];
        assert_eq!(top.id, "fix-1-arch");
        // 50 (keyword) + 55 (missing arch), clamped to 100.
        assert_eq!(top.score, 100);
    }

    #[test]
    fn path_missing_names_the_versioned_rocm_root() {
        // A box whose only ROCm is a versioned root used to report an empty
        // rocm_path, so both structural signals here scored zero and the fix
        // could only fire on symptom keywords -- and then named /opt/rocm/bin,
        // which does not exist on that machine.
        //
        // Drive the real resolver rather than hand-setting rocm_path, so this
        // fails if versioned discovery regresses and not just if the check does.
        let root = std::env::temp_dir().join(format!(
            "rocm-core-diagnose-versioned-{}-{}",
            std::process::id(),
            crate::unix_time_millis()
        ));
        let opt = root.join("opt");
        let install = opt.join("rocm-6.4.1");
        std::fs::create_dir_all(install.join("bin")).expect("plant a fake versioned install");
        std::fs::write(install.join("bin").join("rocminfo"), "").expect("plant the install marker");

        let discovered = discover_rocm_installs_in(std::slice::from_ref(&opt), None);
        let found = discovered
            .first()
            .expect("the resolver must find a versioned-only install");

        let mut e = linux_base();
        e.rocm_path = found.path.to_string_lossy().into_owned();
        e.rocminfo_present = false;
        e.env.insert("PATH".to_owned(), "/usr/bin:/bin".to_owned());

        let report = diagnose(&e, "");
        let top = &report.matched[0];

        assert_eq!(top.id, "fix-6-path");
        assert_eq!(top.score, 70, "50 (rocminfo absent) + 20 (bin not on PATH)");
        let fix = top.fix.as_ref().expect("fix-6 carries a fix");
        assert!(
            fix.summary.contains("rocm-6.4.1/bin"),
            "guidance must name the versioned root the resolver found: {}",
            fix.summary
        );
        assert!(
            !fix.summary.contains("/opt/rocm/bin"),
            "guidance must not name the conventional root that is absent here: {}",
            fix.summary
        );

        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn igpu_dgpu_collision_fires_for_rdna3_apu_plus_discrete() {
        // End-to-end guard for EAI-7412: a gfx1103 (Phoenix APU) + gfx1100
        // (Navi 31 dGPU) box must now trigger the iGPU+dGPU collision fix,
        // which was silently suppressed while gfx1100 was misclassified as an
        // APU. The note must name the discrete target rather than telling the
        // user the higher-numbered gfx target is the dGPU (false here).
        let mut e = linux_base();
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
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-9-igpu-dgpu")
            .expect("iGPU+dGPU collision should be diagnosed");
        let note = hit.fix.as_ref().unwrap().notes.join(" ");
        assert!(note.contains("gfx1100"), "note must name the dGPU: {note}");
        assert!(
            !note.contains("usually the higher-numbered"),
            "note must not repeat the old wrong gfx-number heuristic: {note}"
        );
        assert!(
            note.contains("Without --device-index") && !note.contains("marked AUTO"),
            "note must warn that fix-9 is a no-op without --device-index: {note}"
        );
    }

    /// The `note:` lines `render_report_text` prints for one diagnosis, in
    /// order, with the `   note: ` prefix stripped.
    fn rendered_notes(report: &DiagnoseReport, id: &str) -> Vec<String> {
        let text = render_report_text(report, report.matched.len());
        let lines: Vec<&str> = text.lines().collect();
        let id_line = lines
            .iter()
            .position(|l| l.trim_start() == format!("id: {id}"))
            .unwrap_or_else(|| panic!("{id} should appear in the rendered report:\n{text}"));
        lines[id_line..]
            .iter()
            .take_while(|l| !l.trim_start().starts_with("apply with:"))
            .filter_map(|l| l.trim_start().strip_prefix("note: "))
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn fix_9_states_the_device_index_caveat_exactly_once() {
        // `render_report_text` prints every note on its own line, so two notes
        // that both say "--device-index is required for the auto-apply to do
        // anything" reach the user as two bullets saying the same thing. The
        // caveat is worth stating -- once. Checked on the rendered lines rather
        // than on `Fix::notes`, because the duplicate is only a defect at the
        // point where it is printed, and checked on both OS branches, which
        // build their `Fix` separately and have drifted apart before.
        for os_family in ["linux", "windows"] {
            let report = diagnose(&igpu_dgpu_host(os_family), "torch crashes with a segfault");
            let notes = rendered_notes(&report, "fix-9-igpu-dgpu");
            let caveats: Vec<&String> = notes
                .iter()
                .filter(|n| n.contains("--device-index"))
                .collect();
            assert_eq!(
                caveats.len(),
                1,
                "{os_family}: the --device-index caveat must be stated once, not {}; notes: {notes:#?}",
                caveats.len()
            );
            let mut seen = std::collections::BTreeSet::new();
            for note in &notes {
                assert!(
                    seen.insert(note.clone()),
                    "{os_family}: fix-9 prints the same note twice: {note}"
                );
            }
        }
    }

    #[test]
    fn fix_9_igpu_dgpu_waits_for_an_argument_rather_than_claiming_it_will_act() {
        // This pinned `auto_applicable: true` until the catalog gained a class.
        // The claim was wrong: asked plainly, both arms of
        // `run_hip_visible_devices` print the query that identifies the discrete
        // GPU and return without touching the machine, so a user -- and an agent
        // reading the same output -- was told a change was coming that never
        // came, and given exit 0 to confirm it. The entry is NEEDS-ARG: it acts
        // only once `--device-index` names a target.
        //
        // Kept pinned for the original reason, with the expectation corrected.
        // It still flips the `Fix` field `rocm diagnose --json` serialises and
        // the `flags:` line `render_report_text` prints, so a regression back to
        // an unconditional auto claim fails here rather than needing someone to
        // eyeball the output.
        let mut e = linux_base();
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
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-9-igpu-dgpu")
            .expect("iGPU+dGPU collision should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        assert!(
            !fix.auto_applicable,
            "fix-9-igpu-dgpu does nothing until it is told which device to pin, so the report \
             must not say the CLI will carry it out"
        );
        assert_eq!(
            fix.class,
            crate::fix::FixClass::NeedsArgument,
            "the report's class has to be the catalog's class for this entry on Linux"
        );

        let text = render_report_text(&report, report.matched.len());
        let lines: Vec<&str> = text.lines().collect();
        let id_line = lines
            .iter()
            .position(|l| l.trim_start() == "id: fix-9-igpu-dgpu")
            .expect("fix-9-igpu-dgpu should appear in the rendered report");
        let flags_line = lines[id_line..]
            .iter()
            .find(|l| l.trim_start().starts_with("flags:"))
            .expect("fix-9-igpu-dgpu should have a flags: line");
        // Exact match, not `contains`: fix-9 carries only the class flag, and
        // the whole point of the class is that "will not run it" has more than
        // one reason. A `contains` check would pass against the print-only
        // wording, which would send the user off to run the steps by hand when
        // the CLI will in fact do it for them once given the argument. The
        // argument is named rather than described, which is why this text comes
        // from the catalog and not from a literal here.
        assert_eq!(
            flags_line.trim_start(),
            "flags: needs --device-index before `rocm fix` will run it",
            "rendered flags: line for fix-9-igpu-dgpu: {flags_line}"
        );
    }

    #[test]
    fn arch_covered_is_negative_and_filtered() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = vec!["gfx1151".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        // No symptom: -30 from covered arch => score <= 0 => not reported.
        let report = diagnose(&e, "");
        assert!(report.matched.iter().all(|d| d.id != "fix-1-arch"));
    }

    #[test]
    fn an_installed_rocm_is_not_reported_as_missing_from_path_on_wsl() {
        // `rocminfo_present` is set by the bare-metal GPU probe, which WSL skips.
        // Left at its default it read as "rocminfo is not on PATH", so fix-6 --
        // enabled on WSL because PATH problems are real there -- scored 50 on
        // every WSL host that had ROCm installed.
        let mut e = wsl_base();
        e.rocm_path = "/opt/rocm".to_owned();
        e.rocminfo_present = true;
        e.env
            .insert("PATH".to_owned(), "/opt/rocm/bin:/usr/bin:/bin".to_owned());
        let report = diagnose(&e, "");
        assert!(
            !report.matched.iter().any(|d| d.id == "fix-6-path"),
            "ROCm is installed and on PATH here: {:?}",
            report.matched
        );
    }

    #[test]
    fn an_environment_override_is_still_diagnosed_on_wsl() {
        // The gain from the family split: HSA_OVERRIDE_GFX_VERSION has nothing to
        // do with the kernel module, so it was always a valid question on WSL --
        // but the old wholesale skip meant it went unanswered there.
        let mut e = wsl_base();
        e.env
            .insert("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned());
        let report = diagnose(&e, "memory access fault page fault");
        assert!(
            report
                .matched
                .iter()
                .any(|d| d.id == "fix-2-unset-override"),
            "matched: {:?}",
            report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
        );
    }

    /// The lines of `commands` a shell runs: comments dropped.
    fn executable(commands: &[String]) -> Vec<&str> {
        commands
            .iter()
            .map(String::as_str)
            .filter(|c| !c.trim_start().starts_with('#'))
            .collect()
    }

    /// The lines of the catalog's fix-9 recipe under its `# <os> ...` heading,
    /// comments dropped.
    fn catalog_igpu_lines(os: &str) -> Vec<&'static str> {
        let (_, _, run) = crate::fix::recipe_verify_notes_and_run_commands("fix-9-igpu-dgpu")
            .expect("fix-9-igpu-dgpu is in the recipe catalog");
        // Two lines per OS, Linux first, as the recipe lists them.
        let start = if os == "windows" { 2 } else { 0 };
        run[start..start + 2].to_vec()
    }

    /// fix-9's plan is one plan: the query and the change `rocm diagnose`
    /// prints on each OS are the catalog recipe's lines for that OS, and the
    /// verify line is the catalog's. The runner prints the same query and
    /// writes the same change with the index filled in (both read the
    /// `IGPU_*` constants in `fix/catalog.rs`; its tests pin the filled-in
    /// lines). The diagnosis used to print `HIP_VISIBLE_DEVICES=1`, an index
    /// it cannot know.
    #[test]
    fn the_igpu_plan_diagnose_prints_is_the_catalogs() {
        let (catalog_verify, _, _) =
            crate::fix::recipe_verify_notes_and_run_commands("fix-9-igpu-dgpu")
                .expect("fix-9-igpu-dgpu is in the recipe catalog");
        for os in ["linux", "windows"] {
            let fix = check_9_igpu_dgpu_collision(&igpu_dgpu_host(os), "")
                .fix
                .expect("an APU beside a discrete GPU gets a fix");
            assert_eq!(executable(&fix.commands), catalog_igpu_lines(os), "{os}");
            assert_eq!(fix.verify, catalog_verify, "{os}");
            assert!(
                fix.commands
                    .iter()
                    .all(|c| !c.contains("HIP_VISIBLE_DEVICES=1")
                        && !c.contains("HIP_VISIBLE_DEVICES 1")),
                "{os}: no index is known before the user reads one off the query: {:?}",
                fix.commands
            );
        }
    }

    /// Runs fix-9's verify line in cmd and in Windows PowerShell with a
    /// stand-in `torch` module first on `PYTHONPATH`, whose
    /// `cuda.device_count()` returns what `HIP_VISIBLE_DEVICES` holds. The
    /// line reads the value the change persisted: with the variable set to `1`
    /// for the child, as a new shell after the change would have it, the line
    /// prints `1` and the device name, in both shells. Python is on PATH on the
    /// Windows CI hosts. Only compiled on Windows.
    #[cfg(windows)]
    #[test]
    fn the_igpu_verify_reads_the_variable_the_change_persisted() {
        let verify = check_9_igpu_dgpu_collision(&igpu_dgpu_host("windows"), "")
            .fix
            .expect("an APU beside a discrete GPU on Windows gets a fix")
            .verify;
        let dir = std::env::temp_dir().join(format!("rocm igpu torch {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the stand-in module directory is created");
        std::fs::write(
            dir.join("torch.py"),
            "import os\n\nclass cuda:\n    @staticmethod\n    def device_count():\n        \
             return os.environ.get('HIP_VISIBLE_DEVICES', 'UNSET')\n\n    \
             @staticmethod\n    def get_device_name(index):\n        return 'dGPU'\n",
        )
        .expect("the stand-in torch is written");
        let python_path = dir.to_string_lossy().into_owned();
        let runs = crate::fix::run_typed_in_cmd_and_powershell(
            &verify,
            &[
                ("HIP_VISIBLE_DEVICES", Some("1")),
                ("PYTHONPATH", Some(python_path.as_str())),
            ],
        );
        let _ = std::fs::remove_dir_all(&dir);
        for run in runs {
            let crate::fix::ShellRun {
                shell,
                success,
                status,
                stdout,
                stderr,
            } = run;
            assert!(success, "{shell}: {status}\n{stdout}\n{stderr}");
            assert!(
                stderr.trim().is_empty(),
                "{shell} wrote to stderr: {stderr}"
            );
            assert_eq!(stdout.trim(), "1 dGPU", "{shell}, stderr: {stderr}");
        }
    }

    /// fix-6's Linux plan is the line `rocm fix fix-6-path` appends to the
    /// shell rc file: the diagnosis prints `path_export_line` (in
    /// `fix/catalog.rs`), which the runner appends, for the install the
    /// examination found, and for the conventional `/opt/rocm` its `echo` line
    /// is the catalog recipe's. The diagnosis used to print the line unquoted,
    /// which the runner never wrote.
    #[test]
    fn the_path_fix_plan_diagnose_prints_is_the_one_fix_appends() {
        let (_, _, catalog_run) = crate::fix::recipe_verify_notes_and_run_commands("fix-6-path")
            .expect("fix-6-path is in the recipe catalog");
        for (rocm_path, bin_dir) in [
            ("/opt/rocm", "/opt/rocm/bin"),
            ("/opt/rocm-6.4.1", "/opt/rocm-6.4.1/bin"),
        ] {
            let fix = check_6_path_missing(
                &Examination {
                    os_family: "linux".to_owned(),
                    rocm_path: rocm_path.to_owned(),
                    ..Examination::default()
                },
                "rocminfo: command not found",
            )
            .fix
            .expect("check 6 builds a Fix for its own symptom");
            let export = crate::fix::path_export_line(bin_dir);
            assert_eq!(
                executable(&fix.commands),
                [export.clone(), format!("echo '{export}' >> ~/.bashrc")],
                "{rocm_path}"
            );
            if rocm_path == "/opt/rocm" {
                assert_eq!(executable(&fix.commands)[1], catalog_run[0]);
            }
        }
    }

    /// fix-6's verify line lives in the `rocm fix` catalog and in the Fix that
    /// `check_6_path_missing` builds. The shared-id guard in `catalog.rs`
    /// (`diagnosis_remediation_matches_the_fix_catalog_for_shared_fix_ids`)
    /// covers fix-13, fix-14, fix-15 and fix-16; this one keeps fix-6's two copies from drifting.
    ///
    /// The Windows arm of the checker is not compared with the catalog on
    /// purpose. It names the SDK's own `hipInfo.exe` in a PowerShell command,
    /// which the single catalog line cannot do, so it is checked for being a
    /// PowerShell command instead. Its text is also covered by the Windows sweep in
    /// `catalog.rs` (`windows_diagnosis_remediation_passes_the_powershell_text_rule`).
    #[test]
    fn the_path_fix_verify_matches_the_catalog_copy() {
        let (verify, _, _) = crate::fix::recipe_verify_notes_and_run_commands("fix-6-path")
            .expect("fix-6-path is in the recipe catalog");
        // A ROCm install whose bin directory has no `rocminfo` or `hipInfo`.
        let host = |os_family: &str| Examination {
            os_family: os_family.to_owned(),
            rocm_path: "/opt/rocm".to_owned(),
            hip_sdk_path: r"C:\Program Files\AMD\ROCm\6.4".to_owned(),
            ..Examination::default()
        };
        let linux = check_6_path_missing(&host("linux"), "hipcc: command not found")
            .fix
            .expect("check 6 builds a Fix for its own symptom");
        // The Linux arm runs the catalog's Linux line and nothing else. The
        // line shared with Windows (`hipcc --version`) is not chained on: a
        // runtime-only install has no `hipcc`, and the catalog note says that
        // line fails there even with PATH fixed.
        let catalog_linux = crate::fix::recipe_linux_verify("fix-6-path")
            .expect("fix-6-path has a Linux verify line in the recipe catalog");
        assert_eq!(
            linux.verify, catalog_linux,
            "the verify line for fix-6-path diverged between `diagnose` and `rocm fix`"
        );
        assert!(
            !linux.verify.contains("hipcc") && !linux.verify.contains(verify),
            "the Linux verify must pass on a runtime-only install, which has no hipcc: {}",
            linux.verify
        );
        let windows = check_6_path_missing(&host("windows"), "hipcc: command not found")
            .fix
            .expect("check 6 builds a Fix for its own symptom");
        assert!(
            windows
                .verify
                .starts_with("powershell -NoProfile -Command "),
            "the Windows verify line must run in PowerShell: {}",
            windows.verify
        );
    }

    /// A folder with an apostrophe in it, such as `C:\Users\O'Neil\ROCm\bin`,
    /// must not end a PowerShell string literal early in either printed
    /// fix-6 line: the PATH write or the verify.
    #[test]
    fn the_windows_path_fix_doubles_an_apostrophe_in_the_sdk_folder() {
        let e = Examination {
            os_family: "windows".to_owned(),
            hip_sdk_path: r"C:\Users\O'Neil\ROCm".to_owned(),
            hipinfo_present: false,
            ..Examination::default()
        };
        let fix = check_6_path_missing(&e, "hipInfo.exe not found")
            .fix
            .expect("check 6 builds a Fix for its own symptom");
        let write = fix
            .commands
            .iter()
            .find(|c| c.contains("SetEnvironmentVariable"))
            .expect("the PATH write is printed");
        assert!(
            write.contains(r"'C:\Users\O''Neil\ROCm\bin;'"),
            "the apostrophe must be doubled: {write}"
        );
        assert!(
            fix.verify
                .contains(r"& 'C:\Users\O''Neil\ROCm\bin\hipInfo.exe'"),
            "the apostrophe must be doubled: {}",
            fix.verify
        );
    }

    /// fix-2's Linux verify line is in the `rocm fix` catalog (`Verify (Linux,
    /// WSL)`) and in the Linux arm of `check_2_hsa_override_unneeded`, which
    /// runs it and then the GPU check the catalog line cannot carry (it is
    /// shared with Windows and cannot assume torch). Neither may need `python`:
    /// a stock Ubuntu has `python3` only. The Windows arm names the User scope
    /// in a PowerShell command and is covered by the Windows sweep in `catalog.rs`
    /// (`windows_diagnosis_remediation_passes_the_powershell_text_rule`).
    #[test]
    fn the_override_fix_verify_matches_the_catalog_copy() {
        let catalog_linux = crate::fix::recipe_linux_verify("fix-2-unset-override")
            .expect("fix-2-unset-override has a Linux verify line in the recipe catalog");
        let e = Examination {
            os_family: "linux".to_owned(),
            env: std::iter::once(("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned()))
                .collect(),
            ..Examination::default()
        };
        let linux = check_2_hsa_override_unneeded(&e, "")
            .fix
            .expect("check 2 builds a Fix when the override is set");
        assert_eq!(
            linux.verify,
            format!(
                "{catalog_linux}; python3 -c \"import torch; print(torch.cuda.is_available())\""
            ),
            "the verify line for fix-2-unset-override diverged between `diagnose` and `rocm fix`"
        );
        // A stock Ubuntu has `python3` and no `python`.
        assert!(
            !linux.verify.split_whitespace().any(|word| word == "python"),
            "{}",
            linux.verify
        );
        // Clearing the override must leave the GPU usable; the printed line is
        // what tells the user whether it did.
        assert!(
            linux.verify.contains("torch.cuda.is_available()"),
            "{}",
            linux.verify
        );
    }

    /// The fix-6 line `rocm diagnose` prints on Linux, run on a runtime-only
    /// install: `rocminfo` is on PATH once the fix has worked, and there is no
    /// `hipcc`. The line must succeed and show the GPU. The old line, with
    /// `&& hipcc --version` chained on, fails on the same PATH, which is what
    /// the catalog note says about the plain verify line.
    #[cfg(unix)]
    #[test]
    fn the_path_fix_verify_passes_on_a_runtime_only_linux_install() {
        let real_head = ["/usr/bin/head", "/bin/head"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
            .expect("head is installed");
        let bin = stub_bin_dir(&[
            (
                "rocminfo",
                "for n in 1 2 3 4 5 6 7 8; do echo \"agent $n\"; done",
            ),
            ("head", &format!("exec {real_head} \"$@\"")),
        ]);
        let fix = check_6_path_missing(
            &Examination {
                os_family: "linux".to_owned(),
                rocm_path: "/opt/rocm".to_owned(),
                ..Examination::default()
            },
            "rocminfo: command not found",
        )
        .fix
        .expect("check 6 builds a Fix for its own symptom");
        let (ok, stdout, stderr) = run_in_sh(&fix.verify, bin.path(), &[]);
        assert!(ok, "{}: {stdout}\n{stderr}", fix.verify);
        assert_eq!(
            stdout.lines().collect::<Vec<_>>(),
            ["agent 1", "agent 2", "agent 3", "agent 4", "agent 5"]
        );
        // The control: the chain this arm used to print fails on this PATH.
        let (old_ok, _, old_err) =
            run_in_sh("rocminfo | head -n 5 && hipcc --version", bin.path(), &[]);
        assert!(!old_ok && old_err.contains("hipcc"), "{old_err}");
    }

    /// The fix-2 line `rocm diagnose` prints on Linux, run on a system that has
    /// `python3` and no `python`, with the override set and with it cleared. It
    /// must print the override's value (or OK_UNSET) and then the torch check,
    /// and exit 0. The line this arm used to print, which called `python`,
    /// fails on the same PATH.
    #[cfg(unix)]
    #[test]
    fn the_override_fix_verify_runs_where_only_python3_exists() {
        let bin = stub_bin_dir(&[("python3", "echo True")]);
        let fix = check_2_hsa_override_unneeded(
            &Examination {
                os_family: "linux".to_owned(),
                env: std::iter::once(("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned()))
                    .collect(),
                ..Examination::default()
            },
            "",
        )
        .fix
        .expect("check 2 builds a Fix when the override is set");
        for (env, shown) in [
            (&[("HSA_OVERRIDE_GFX_VERSION", "11.0.0")][..], "11.0.0"),
            (&[][..], "OK_UNSET"),
        ] {
            let (ok, stdout, stderr) = run_in_sh(&fix.verify, bin.path(), env);
            assert!(ok, "{}: {stdout}\n{stderr}", fix.verify);
            assert_eq!(
                stdout.lines().collect::<Vec<_>>(),
                [shown, "True"],
                "{stderr}"
            );
        }
        // The control: calling `python` on this PATH is what the reviewer saw.
        let (old_ok, _, old_err) = run_in_sh("python -c 'print(1)'", bin.path(), &[]);
        assert!(!old_ok && old_err.contains("python"), "{old_err}");
    }

    /// A machine with an AMD GPU whose torch was read from the project
    /// environment `--python` named.
    fn project_env_host(framework_rocm_version: &str) -> Examination {
        Examination {
            framework: "pytorch".to_owned(),
            framework_version: "2.9.0+cpu".to_owned(),
            framework_rocm_version: framework_rocm_version.to_owned(),
            framework_source: "python-flag".to_owned(),
            rocm_version: "7.14.60850".to_owned(),
            has_amd_gpu: true,
            gpus: vec![Gpu {
                gfx_target: "gfx1100".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..linux_base()
        }
    }

    /// The community reports behind this: an app such as ComfyUI runs its own
    /// Python with a CPU-only torch, on a machine whose GPU then sits idle.
    /// Nothing in the version comparison sees it, because a CPU build has no
    /// HIP release to compare.
    #[test]
    fn a_cpu_only_torch_beside_an_amd_gpu_is_a_wheel_mismatch() {
        let finding = check_8_wheel_rocm_mismatch(&project_env_host(""), "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        assert_eq!(
            finding.evidence,
            vec![
                "torch 2.9.0+cpu is a CPU-only build: it runs on the CPU and never uses this AMD GPU"
                    .to_owned()
            ]
        );
        // The reinstall lines run as whatever `pip` is on PATH, which is not
        // the environment the user named; the note is what says so.
        let notes = &finding.fix.as_ref().expect("a fix").notes;
        assert!(
            notes
                .iter()
                .any(|n| n.contains("the interpreter --python named")
                    && n.contains("<interpreter> -m pip")),
            "{notes:?}"
        );
    }

    #[test]
    fn a_directml_torch_is_named_as_directml() {
        let host = Examination {
            framework_directml: true,
            ..project_env_host("")
        };
        let finding = check_8_wheel_rocm_mismatch(&host, "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        assert!(
            finding.evidence[0].contains("with torch-directml beside it: it runs on DirectML"),
            "{:?}",
            finding.evidence
        );
    }

    /// A CUDA build has a version that looks like a release, and was once
    /// compared as one: "Framework links HIP 12.1".
    #[test]
    fn a_cuda_torch_is_not_read_as_a_hip_release() {
        let finding = check_8_wheel_rocm_mismatch(&project_env_host("cuda=12.1"), "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        assert_eq!(
            finding.evidence,
            vec![
                "torch 2.9.0+cpu is a CUDA 12.1 build, not a ROCm build: it cannot use this AMD GPU"
                    .to_owned()
            ]
        );
    }

    /// A CPU or CUDA torch is reported only where the user asked about that
    /// environment and ROCm is what it should be using: not for the `python`
    /// on PATH or a managed runtime, not without an AMD GPU ROCm has a build
    /// for, and not beside an NVIDIA GPU that torch may be meant for.
    #[test]
    fn a_cpu_only_torch_is_reported_only_for_a_named_environment_beside_a_rocm_gpu() {
        let no_gpu = Examination {
            has_amd_gpu: false,
            ..project_env_host("")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&no_gpu, "").score, 0);
        for source in ["managed-runtime", "path"] {
            let other = Examination {
                framework_source: source.to_owned(),
                ..project_env_host("")
            };
            assert_eq!(check_8_wheel_rocm_mismatch(&other, "").score, 0, "{source}");
        }
        let nvidia = Examination {
            has_nvidia_gpu: true,
            ..project_env_host("cuda=12.1")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&nvidia, "").score, 0);
        let only_unsupported = Examination {
            gpus: vec![Gpu {
                gfx_target: "gfx90c".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..project_env_host("")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&only_unsupported, "").score, 0);
        let dropped = Examination {
            gpus: vec![Gpu {
                gfx_target: "gfx803".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }],
            ..project_env_host("")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&dropped, "").score, 0);
        // A GPU whose target was not detected is not taken as supported.
        let undetected = Examination {
            gpus: vec![Gpu {
                is_amd: true,
                ..Gpu::default()
            }],
            ..project_env_host("")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&undetected, "").score, 0);
        // The control: the same CPU torch beside a GPU ROCm builds for.
        assert!(
            check_8_wheel_rocm_mismatch(&project_env_host(""), "").score >= MIN_SCORE_FOR_MATCH
        );
        // And a ROCm build on the same machine, at the system's release, is fine.
        assert_eq!(
            check_8_wheel_rocm_mismatch(&project_env_host("hip=7.14.60850"), "").score,
            0
        );
    }

    /// A device mask picks the GPU torch runs on, and which one cannot be read
    /// here: the CPU-only-torch cause is not raised when the mask may leave a GPU
    /// that has no ROCm build, nor when it hides every GPU (the same care the
    /// arch fix takes before it keys an install on a target).
    #[test]
    fn a_cpu_only_torch_behind_a_device_mask_needs_a_rocm_build_for_every_gpu() {
        let amd = |gfx: &str| Gpu {
            gfx_target: gfx.to_owned(),
            is_amd: true,
            ..Gpu::default()
        };
        let masked = |gpus: Vec<Gpu>, mask: &str| {
            let mut host = Examination {
                gpus,
                ..project_env_host("")
            };
            host.env
                .insert("HIP_VISIBLE_DEVICES".to_owned(), mask.to_owned());
            host
        };
        let score = |host: &Examination| check_8_wheel_rocm_mismatch(host, "").score;
        // The mask may leave the gfx90c, which has no ROCm torch to install.
        assert_eq!(
            score(&masked(vec![amd("gfx1100"), amd("gfx90c")], "1")),
            0,
            "one of two GPUs has no build"
        );
        // Whichever GPU is left, a ROCm build exists for it.
        assert!(
            score(&masked(vec![amd("gfx1100"), amd("gfx1201")], "1")) >= MIN_SCORE_FOR_MATCH,
            "both GPUs have a build"
        );
        // A mask on one GPU names no other, and the same two GPUs unmasked still
        // have the one with a build to move to.
        assert!(score(&masked(vec![amd("gfx1100")], "0")) >= MIN_SCORE_FOR_MATCH);
        let unmasked = Examination {
            gpus: vec![amd("gfx1100"), amd("gfx90c")],
            ..project_env_host("")
        };
        assert!(score(&unmasked) >= MIN_SCORE_FOR_MATCH);
        // A mask set to nothing hides every GPU: none is left to use.
        assert_eq!(score(&masked(vec![amd("gfx1100")], "")), 0);
    }

    /// A project environment's torch built against a system ROCm 6.4 install
    /// still on disk beside the ROCm 7.14 the system reports, as a
    /// distribution's or a source-built torch links it: a second ROCm release
    /// loaded under the user's app. The release check the `PATH` interpreter
    /// gets runs on it, and the evidence names the library torch loaded.
    #[test]
    fn a_project_envs_torch_for_another_release_names_the_library_it_loads() {
        let host = Examination {
            framework_version: "2.7.1".to_owned(),
            framework_hip_library: "/opt/rocm-6.4.0/lib/libamdhip64.so.6.4.43482".to_owned(),
            ..project_env_host("hip=6.4.43482")
        };
        let finding = check_8_wheel_rocm_mismatch(&host, "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        assert_eq!(
            finding.evidence,
            vec![
                "Framework links HIP 6.4 but system ROCm is 7.14".to_owned(),
                "torch loads the HIP runtime library /opt/rocm-6.4.0/lib/libamdhip64.so.6.4.43482"
                    .to_owned(),
            ]
        );
        let notes = &finding.fix.as_ref().expect("a fix").notes;
        assert!(
            notes
                .iter()
                .any(|n| n.contains("the interpreter --python named")),
            "{notes:?}"
        );
    }

    /// A TheRock torch pip-installed into a project environment loads HIP from
    /// its own `_rocm_sdk_core` package, as a managed runtime's does, and a
    /// PyTorch ROCm wheel from its own `torch/lib`: either way its release is
    /// free to differ from the system's.
    #[test]
    fn a_torch_loading_its_own_hip_is_not_compared_with_the_system() {
        for library in [
            "/home/u/app/venv/lib/python3.12/site-packages/torch/lib/libamdhip64.so",
            "/usr/lib/python3/dist-packages/torch/lib/libamdhip64.so",
            "C:\\app\\python_embeded\\Lib\\site-packages\\torch\\lib\\amdhip64_7.dll",
        ] {
            let own = Examination {
                framework_hip_library: library.to_owned(),
                ..project_env_host("hip=7.13.60740")
            };
            assert_eq!(check_8_wheel_rocm_mismatch(&own, "").score, 0, "{library}");
        }
        let host = Examination {
            framework_hip_library:
                "/home/u/app/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7"
                    .to_owned(),
            ..project_env_host("hip=7.13.60740")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&host, "").score, 0);
        // The control: the same versions loading the system's HIP are compared.
        let system = Examination {
            framework_hip_library: "/opt/rocm/lib/libamdhip64.so.7".to_owned(),
            ..host
        };
        assert!(check_8_wheel_rocm_mismatch(&system, "").score >= MIN_SCORE_FOR_MATCH);
    }

    /// `fix-1-arch`'s reinstall lines have the same blind spot as fix-8's: the
    /// evidence can come from a project environment a bare `pip` does not
    /// reach.
    #[test]
    fn the_arch_fix_says_which_interpreter_to_reinstall_with() {
        assert!(
            pip_plan(&project_env_host("hip=7.14.60850"), Vec::new())
                .notes
                .iter()
                .any(|n| n.contains("the interpreter --python named")),
        );
        assert!(
            !pip_plan(
                &Examination {
                    framework_source: "path".to_owned(),
                    ..project_env_host("hip=7.14.60850")
                },
                Vec::new()
            )
            .notes
            .iter()
            .any(|n| n.contains("-m pip")),
        );
    }

    /// A torch with no ROCm build is told to be replaced, never to match a
    /// system ROCm or HIP SDK release the host may not have; a ROCm torch for
    /// another release keeps the release advice.
    #[test]
    fn the_fix_summary_follows_which_case_fired() {
        for os_family in ["linux", "windows"] {
            let host = |framework_rocm_version: &str| Examination {
                os_family: os_family.to_owned(),
                hip_sdk_version: "7.14.60850".to_owned(),
                ..project_env_host(framework_rocm_version)
            };
            let cpu = check_8_wheel_rocm_mismatch(&host(""), "");
            let summary = &cpu.fix.as_ref().expect("a fix").summary;
            assert!(
                summary.starts_with("Replace this torch with a ROCm build of torch"),
                "{os_family}: {summary}"
            );
            let release = check_8_wheel_rocm_mismatch(&host("hip=6.4.43482"), "");
            let summary = &release.fix.as_ref().expect("a fix").summary;
            assert!(
                summary.starts_with("Reinstall the framework"),
                "{os_family}: {summary}"
            );
        }
    }

    /// A wheel arch list shaped like an upstream PyTorch ROCm build: it covers
    /// the discrete RDNA3 cards and no integrated GPU.
    fn upstream_like_arch_list() -> Vec<String> {
        [
            "gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx1030", "gfx1100", "gfx1101",
            "gfx1102",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    /// An APU (gfx1103) + discrete GPU (gfx1100) desktop running a torch whose
    /// arch list is `arch_list`.
    fn igpu_dgpu_host_with_torch(arch_list: Vec<String>) -> Examination {
        let mut e = igpu_dgpu_host("linux");
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = arch_list;
        e
    }

    #[test]
    fn arch_check_does_not_fire_on_an_uncovered_igpu_beside_a_covered_dgpu() {
        // The integrated gfx1103 is the GPU fix-9 advises hiding, so a wheel
        // that leaves it out is not a fault. Judging it used to score +55 with
        // nothing pasted and rank "reinstall torch" first on a host whose torch
        // covers the discrete card.
        let e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        let hit = check_1_arch_not_in_wheel(&e, "");
        assert!(hit.score <= 0, "fix-1 fired with no symptom: {hit:?}");
        let report = diagnose(&e, "");
        assert!(
            report.matched.iter().all(|d| d.id != "fix-1-arch"),
            "{:?}",
            report.matched
        );
    }

    #[test]
    fn arch_check_names_the_integrated_target_it_left_out() {
        // The discrete gfx1100 is missing as well, so the cause fires, and says
        // why the integrated gfx1103 is not among the targets it names.
        let e = igpu_dgpu_host_with_torch(vec!["gfx900".to_owned()]);
        let hit = check_1_arch_not_in_wheel(&e, "");
        assert_eq!(hit.score, 55, "{hit:?}");
        assert!(
            hit.evidence
                .iter()
                .any(|l| l.contains("\"gfx1103\"") && l.contains("not judged")),
            "{:?}",
            hit.evidence
        );
    }

    #[test]
    fn arch_check_still_fires_when_the_discrete_gpu_is_the_missing_target() {
        let e = igpu_dgpu_host_with_torch(vec!["gfx1103".to_owned()]);
        let hit = check_1_arch_not_in_wheel(&e, "");
        assert_eq!(hit.score, 55, "{hit:?}");
        assert!(
            hit.evidence
                .iter()
                .any(|l| l.starts_with("GPU gfx target(s) [\"gfx1100\"] not in")),
            "{:?}",
            hit.evidence
        );
    }

    #[test]
    fn arch_check_judges_every_target_when_the_discrete_target_is_unknown() {
        // Nothing to judge in the integrated GPU's place, so it is not dropped.
        let mut e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        e.gpus[1].gfx_target.clear();
        let hit = check_1_arch_not_in_wheel(&e, "");
        assert_eq!(hit.score, 55, "{hit:?}");
    }

    #[test]
    fn arch_fix_notes_follow_the_commands_they_describe() {
        // The managed-runtime note tells a user to run `pip` against that
        // runtime's interpreter; it only belongs beside `pip` lines.
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.notes
                .iter()
                .any(|n| n.contains("`rocm install sdk` installs into a new managed runtime")),
            "{:?}",
            fix.notes
        );
        assert!(
            fix.notes.iter().all(|n| !n.contains("bare `pip`")),
            "{:?}",
            fix.notes
        );

        e.gpus.clear();
        let fix = check_1_arch_not_in_wheel(&e, "hipErrorNoBinaryForGpu")
            .fix
            .expect("fix-1 fires on the keyword");
        assert!(
            fix.notes.iter().any(|n| n.contains("bare `pip`")),
            "{:?}",
            fix.notes
        );
        assert!(
            fix.notes.iter().all(|n| !n.contains("rocm install sdk")),
            "{:?}",
            fix.notes
        );
    }

    #[test]
    fn arch_fix_falls_back_to_the_nightly_index_when_no_family_is_known() {
        // Keyword-only hit on a host with no identified GPU: nothing says which
        // family to install for.
        let fix = check_1_arch_not_in_wheel(&linux_base(), "hipErrorNoBinaryForGpu")
            .fix
            .expect("fix-1 fires on the keyword");
        assert!(
            fix.commands
                .iter()
                .any(|c| c.contains("download.pytorch.org/whl/nightly/rocm")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands.iter().all(|c| !c.contains("rocm install sdk")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn arch_fix_without_an_arch_list_installs_for_the_served_gpu() {
        // The error text alone scored it, so the remedy is for the GPU torch
        // runs on: the discrete card, not the integrated one beside it.
        let mut e = igpu_dgpu_host("linux");
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        let fix = check_1_arch_not_in_wheel(&e, "hipErrorInvalidKernelFile")
            .fix
            .expect("fix-1 fires on the keyword");
        // Named for the discrete GPU, and a comment: with two GPU targets
        // `rocm install sdk` may detect the other one.
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(
            fix.commands
                .iter()
                .any(|c| c == "#   rocm install sdk --family gfx1100"),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands.iter().all(|c| !c.contains("gfx1103")),
            "{:?}",
            fix.commands
        );
    }

    /// The executable lines of a fix, comment lines dropped.
    fn run_lines(fix: &Fix) -> Vec<&str> {
        fix.commands
            .iter()
            .map(String::as_str)
            .filter(|c| !c.starts_with('#'))
            .collect()
    }

    #[test]
    fn arch_check_judges_the_integrated_gpu_once_a_device_mask_is_set() {
        // With a mask set the user has chosen a GPU, and which one cannot be
        // read off the index, so an arch fault on the integrated GPU must
        // still be found. The HIP runtime honours CUDA_VISIBLE_DEVICES too, so
        // it counts. (A mask set to nothing has its own test.)
        for (var, value) in [
            ("HIP_VISIBLE_DEVICES", "0"),
            ("ROCR_VISIBLE_DEVICES", "0"),
            ("CUDA_VISIBLE_DEVICES", "1"),
        ] {
            let mut e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
            e.env.insert(var.to_owned(), value.to_owned());
            let hit = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA");
            assert_eq!(hit.score, 100, "{var}={value:?}: {hit:?}");
            assert!(
                hit.evidence
                    .iter()
                    .any(|l| l.starts_with("GPU gfx target(s) [\"gfx1103\"] not in")),
                "{var}={value:?}: {:?}",
                hit.evidence
            );
            // The mask's value is not read, so the GPU torch runs on is not
            // known, and no install is keyed on the integrated GPU: following
            // one would leave a discrete GPU the user chose without kernels.
            // The summary, verify line and notes say the same.
            let fix = hit.fix.expect("fix-1 fires");
            assert!(run_lines(&fix).is_empty(), "{var}: {:?}", fix.commands);
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c.contains("The build lacks gfx1103. If the visible GPU")),
                "{var}: {:?}",
                fix.commands
            );
            assert!(
                fix.summary.contains("a device mask decides which GPU"),
                "{}",
                fix.summary
            );
            // The visible GPU is not known, so neither is the one to rebuild
            // llama.cpp for.
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c.ends_with("\"-DAMDGPU_TARGETS=<gfx_target>\"")),
                "{var}: {:?}",
                fix.commands
            );
            // A torch that is not a managed runtime's is reinstalled where it
            // is; the managed runtime is the alternative.
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c.starts_with("#   where it is, from a PyTorch ROCm nightly")),
                "{var}: {:?}",
                fix.commands
            );
            assert!(
                fix.commands.iter().any(|c| c
                    .starts_with("#   or in a managed runtime, which leaves that torch as it is")),
                "{var}: {:?}",
                fix.commands
            );
            assert_eq!(fix.verify, crate::fix::ARCH_TORCH_VERIFY);
            assert_eq!(
                fix.notes,
                [GENERAL_RECIPE_NOTE, crate::fix::ARCH_SDK_INSTALL_NOTE]
            );
        }
    }

    /// The rule that a torch carrying its own HIP is not compared applies to
    /// the `python` on PATH as well: a PyTorch ROCm wheel there loads the copy
    /// in its `torch/lib`, whatever release the system has.
    #[test]
    fn a_path_torch_carrying_its_own_hip_is_not_compared_either() {
        let own = Examination {
            framework_source: "path".to_owned(),
            framework_hip_library:
                "/home/u/.local/lib/python3.12/site-packages/torch/lib/libamdhip64.so".to_owned(),
            ..hip_release_differs_from_system_rocm("path")
        };
        assert_eq!(check_8_wheel_rocm_mismatch(&own, "").score, 0);
        let system = Examination {
            framework_hip_library: "/opt/rocm-7.14.0/lib/libamdhip64.so.7".to_owned(),
            ..own
        };
        assert!(check_8_wheel_rocm_mismatch(&system, "").score >= MIN_SCORE_FOR_MATCH);
    }

    #[test]
    fn a_mask_set_to_nothing_is_named_as_hiding_every_gpu() {
        // An empty mask counts as set, as the runtime reads it, but it leaves no
        // GPU visible, so there is no "visible GPU" to reinstall for.
        let mut e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), String::new());
        let hit = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA");
        assert_eq!(hit.score, 100, "{hit:?}");
        let fix = hit.fix.expect("fix-1 fires");
        assert_eq!(
            fix.commands,
            [
                "# HIP_VISIBLE_DEVICES is set to nothing, which hides every GPU: set it to the GPU the framework should use, or unset it."
            ]
        );
        assert!(fix.summary.contains("hides every GPU"), "{}", fix.summary);
    }

    #[test]
    fn a_mask_set_to_nothing_stops_any_install_or_rebuild() {
        // One GPU and a managed runtime: without the mask this is a runnable
        // install. llama.cpp on the desktop: without it, a rebuild.
        let mut one = linux_base();
        one.framework = "pytorch".to_owned();
        one.framework_source = "managed-runtime".to_owned();
        one.framework_arch_list = vec!["gfx1100".to_owned()];
        one.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let mut llama = igpu_dgpu_host("linux");
        llama.framework = "llama-cpp".to_owned();
        for mut e in [one, llama] {
            e.env
                .insert("HIP_VISIBLE_DEVICES".to_owned(), String::new());
            let fix = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA")
                .fix
                .expect("fix-1 fires");
            assert_eq!(
                fix.commands,
                [
                    "# HIP_VISIBLE_DEVICES is set to nothing, which hides every GPU: set it to the GPU the framework should use, or unset it."
                ],
                "{}",
                e.framework
            );
        }
    }

    #[test]
    fn an_empty_cuda_mask_beside_a_hip_one_hides_nothing() {
        // HIP reads CUDA_VISIBLE_DEVICES only where HIP_VISIBLE_DEVICES is
        // unset, so GPU 1 stays visible here.
        let mut e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        e.env
            .insert("CUDA_VISIBLE_DEVICES".to_owned(), String::new());
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.commands.iter().all(|c| !c.contains("hides every GPU")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn an_empty_mask_is_left_unresolved_on_native_windows() {
        // Nothing verifies what Windows HIP does with an empty value, so it is
        // neither a mask nor said to hide every GPU there.
        let mut e = igpu_dgpu_host("windows");
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), String::new());
        assert_eq!(check_9_igpu_dgpu_collision(&e, "").score, 65);
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = vec!["gfx900".to_owned()];
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.commands.iter().all(|c| !c.contains("hides every GPU")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn a_device_mask_silences_the_unpinned_evidence_of_fix_9() {
        for (var, value) in [("CUDA_VISIBLE_DEVICES", "1"), ("HIP_VISIBLE_DEVICES", "")] {
            let mut e = igpu_dgpu_host("linux");
            e.env.insert(var.to_owned(), value.to_owned());
            let hit = check_9_igpu_dgpu_collision(&e, "");
            assert_eq!(hit.score, 40, "{var}={value:?}: {hit:?}");
        }
    }

    #[test]
    fn a_masked_host_offers_no_install_for_a_gpu_with_no_rocm_build() {
        let mut e = igpu_dgpu_host_with_torch(vec!["gfx1030".to_owned()]);
        e.gpus[0].gfx_target = "gfx90c".to_owned();
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.commands
                .iter()
                .any(|c| c.contains("The build lacks gfx1100. If the visible GPU")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.starts_with("# gfx90c: rocm-cli installs no ROCm build")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn a_masked_host_diagnosed_through_python_carries_the_project_env_note() {
        let mut e = igpu_dgpu_host_with_torch(vec!["gfx1030".to_owned()]);
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        e.framework_source = "python-flag".to_owned();
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.notes
                .iter()
                .any(|n| n.contains("the interpreter --python named")),
            "{:?}",
            fix.notes
        );
    }

    #[test]
    fn an_integrated_gpu_the_build_covers_is_not_reported_as_left_out() {
        let mut arch = upstream_like_arch_list();
        arch.push("gfx1103".to_owned());
        let e = igpu_dgpu_host_with_torch(arch);
        let hit = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA");
        assert!(
            hit.evidence.iter().all(|l| !l.contains("not judged")),
            "{:?}",
            hit.evidence
        );
    }

    #[test]
    fn arch_fix_installs_for_the_missing_gpu_and_verifies_the_managed_runtime() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert_eq!(run_lines(&fix), ["rocm install sdk --family gfx1151"]);
        // The install leaves the `PATH` interpreter alone, so the verify line
        // must read the managed runtime the install made.
        assert_eq!(fix.verify, "rocm examine --json");
        assert!(
            fix.commands.iter().all(|c| !c.contains("One line per GPU")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn arch_fix_reinstalls_a_torch_of_the_users_own_where_it_is() {
        // A venv, conda or ComfyUI torch is fixed only by reinstalling it there:
        // `rocm install sdk` makes a separate runtime and the verify line would
        // then read that one, passing while this torch still lacks the GPU. A
        // torch the probe could not import (a venv not activated) is the same,
        // and so is one whose source is not known at all.
        for (framework, source) in [("pytorch", "path"), ("", "path"), ("", "")] {
            let mut e = linux_base();
            e.framework = framework.to_owned();
            e.framework_source = source.to_owned();
            e.framework_arch_list = if framework.is_empty() {
                Vec::new()
            } else {
                vec!["gfx1100".to_owned()]
            };
            e.gpus = vec![Gpu {
                gfx_target: "gfx1151".to_owned(),
                is_amd: true,
                ..Gpu::default()
            }];
            let fix = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA")
                .fix
                .expect("fix-1 fires");
            let run = run_lines(&fix);
            assert_eq!(
                run[0], "pip uninstall -y torch torchvision torchaudio",
                "{source:?}: {run:?}"
            );
            assert!(
                run.iter().all(|c| !c.contains("rocm install sdk")),
                "{run:?}"
            );
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c == "#   rocm install sdk --family gfx1151"),
                "{:?}",
                fix.commands
            );
            assert_eq!(fix.verify, crate::fix::ARCH_TORCH_VERIFY);
            assert!(
                fix.notes
                    .contains(&crate::fix::ARCH_SDK_INSTALL_NOTE.to_owned()),
                "{:?}",
                fix.notes
            );
        }
    }

    #[test]
    fn a_masked_host_with_an_unread_arch_list_claims_nothing_about_the_build() {
        // Nothing read the build, so no GPU is said to be missing from it.
        let mut e = igpu_dgpu_host("linux");
        e.framework = "pytorch".to_owned();
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        let fix = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA")
            .fix
            .expect("fix-1 fires on the keyword");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(
            fix.commands.iter().all(|c| !c.contains("The build lacks")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.starts_with("# The build's arch list was not read.")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.summary.contains("arch list was not read"),
            "{}",
            fix.summary
        );
    }

    #[test]
    fn a_paste_naming_the_discrete_gpu_is_not_put_on_the_integrated_one() {
        // The TensileLibrary file named is the discrete GPU's, so hiding the
        // integrated GPU cannot answer it, and fix-9 does not take it.
        let e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        let paste = "Cannot read /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1100.dat: \
                     No such file or directory";
        assert!(check_1_arch_not_in_wheel(&e, paste).score > 0);
        let fix_9 = check_9_igpu_dgpu_collision(&e, paste);
        assert_eq!(fix_9.score, 65, "{fix_9:?}");
    }

    #[test]
    fn an_install_for_one_of_two_gpus_says_it_replaces_the_active_runtime() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = ["gfx1100", "gfx1201"]
            .map(|gfx| Gpu {
                gfx_target: gfx.to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            })
            .to_vec();
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(
            fix.commands
                .iter()
                .any(|c| c == "#   rocm install sdk --family gfx1201"),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.contains("a GPU the current build covers loses its kernels")),
            "{:?}",
            fix.commands
        );
        // With one GPU, nothing is lost.
        e.gpus.truncate(1);
        e.gpus[0].gfx_target = "gfx1201".to_owned();
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.commands
                .iter()
                .all(|c| !c.contains("loses its kernels")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn a_device_mask_on_two_discrete_gpus_offers_no_install_to_run() {
        // Which GPU the mask leaves visible is not read on any host with more
        // than one GPU, not only beside an integrated one.
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = ["gfx1100", "gfx1201"]
            .map(|gfx| Gpu {
                gfx_target: gfx.to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            })
            .to_vec();
        e.env
            .insert("HIP_VISIBLE_DEVICES".to_owned(), "0".to_owned());
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
    }

    #[test]
    fn rocr_visible_devices_is_no_mask_on_native_windows() {
        // Windows HIP has no ROCr layer.
        let mut e = igpu_dgpu_host("windows");
        e.env
            .insert("ROCR_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        assert_eq!(check_9_igpu_dgpu_collision(&e, "").score, 65);
        let mut e = igpu_dgpu_host("linux");
        e.env
            .insert("ROCR_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        assert_eq!(check_9_igpu_dgpu_collision(&e, "").score, 40);
    }

    #[test]
    fn arch_fix_names_a_target_with_no_family_beside_an_installable_one() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx942".to_owned()];
        e.gpus = ["gfx1100", "gfx803"]
            .map(|gfx| Gpu {
                gfx_target: gfx.to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            })
            .to_vec();
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            fix.commands
                .iter()
                .any(|c| c == "#   rocm install sdk --family gfx1100"),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.starts_with("# gfx803: no TheRock family is known")),
            "{:?}",
            fix.commands
        );

        // With no installable target the nightly index is what is left.
        e.gpus.truncate(0);
        e.gpus.push(Gpu {
            gfx_target: "gfx803".to_owned(),
            is_amd: true,
            ..Gpu::default()
        });
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(
            run_lines(&fix)
                .iter()
                .any(|c| c.contains("download.pytorch.org/whl/nightly/rocm")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn arch_fix_names_one_install_per_missing_target_as_alternatives() {
        // ROCm 10 installs one exact target's payload, so gfx1100 and gfx1101
        // need a line each even though they share a family.
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.framework_arch_list = vec!["gfx942".to_owned()];
        e.gpus = ["gfx1100", "gfx1101", "gfx1201", "gfx1100"]
            .map(|gfx| Gpu {
                gfx_target: gfx.to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            })
            .to_vec();
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        // Comments, as `rocm install sdk` installs for the GPU it detects.
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        let named: Vec<&str> = fix
            .commands
            .iter()
            .filter_map(|c| c.strip_prefix("#   rocm install sdk --family "))
            .collect();
        assert_eq!(named, ["gfx1100", "gfx1101", "gfx1201"]);
        assert!(
            fix.commands
                .iter()
                .any(|c| c.contains("installs for the GPU it detects")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands.iter().any(|c| c.contains("One line per GPU")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn arch_fix_offers_no_install_for_a_gpu_with_no_rocm_build() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx90c".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix = check_1_arch_not_in_wheel(&e, "").fix.expect("fix-1 fires");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(
            fix.summary.starts_with("No ROCm build exists"),
            "{}",
            fix.summary
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.starts_with("# gfx90c: rocm-cli installs no ROCm build")),
            "{:?}",
            fix.commands
        );
        // No rebuild adds kernels either, and `rocm fix`'s general recipe is
        // named as not applying.
        assert!(
            fix.commands.iter().all(|c| !c.contains("AMDGPU_TARGETS")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.notes.contains(&GENERAL_RECIPE_NOTE.to_owned()),
            "{:?}",
            fix.notes
        );
    }

    #[test]
    fn a_missing_tensile_library_alone_names_the_arch_cause() {
        // Each failure form of the pattern on its own, a Windows path with a
        // space in it included.
        for paste in [
            "rocBLAS error: Cannot read /opt/rocm/lib/rocblas/library/TensileLibrary.dat: \
             Illegal seek for GPU arch : gfx1036",
            "could not load TensileLibrary_lazy_gfx1103.dat",
            "TensileLibrary_lazy_gfx1030.dat: No such file or directory",
            "TensileLibrary_lazy_gfx1151.dat not found",
            "TensileLibrary_lazy_gfx1151.dat (No such file or directory)",
            "TensileLibrary_lazy_gfx1151.dat - No such file or directory\r",
            // Only the read-of-a-path form matches these: no failure words
            // follow the file name.
            "could not load /opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1103.dat",
            "rocBLAS error: Cannot read \"C:\\Program Files\\AMD\\ROCm\\6.2\\bin\\rocblas\\library\\TensileLibrary.dat\"",
            "rocBLAS error: Cannot read C:\\Program Files\\AMD\\ROCm\\6.2\\bin\\/rocblas/library/\
             TensileLibrary.dat: Illegal seek for GPU arch : gfx1036",
        ] {
            let hit = check_1_arch_not_in_wheel(&linux_base(), paste);
            assert!(hit.score >= MIN_SCORE_FOR_MATCH, "{paste:?}: {hit:?}");
            assert!(
                hit.evidence
                    .contains(&"error names a missing TensileLibrary kernel file".to_owned()),
                "{paste:?}: {hit:?}"
            );
        }
    }

    #[test]
    fn a_tensile_library_that_loaded_is_not_a_missing_kernel_file() {
        for paste in [
            "rocBLAS info: loaded /opt/rocm/lib/rocblas/library/TensileLibrary_gfx1100.dat",
            "TensileLibrary_gfx1100.dat loaded; model file not found",
            "could not open model.gguf; using TensileLibrary_gfx1100.dat",
            "could not find a solution in TensileLibrary_gfx1100 for this GEMM size",
            "Cannot read config.json. Loaded TensileLibrary_gfx1100.dat",
            "could not open /models/m.gguf; loaded TensileLibrary_gfx1100.dat",
            "Cannot read /etc/app.conf and loaded /opt/rocm/lib/rocblas/library/TensileLibrary_gfx1100.dat",
            "could not open model.gguf and loaded TensileLibrary_gfx1100.dat",
        ] {
            let hit = check_1_arch_not_in_wheel(&linux_base(), paste);
            assert_eq!(hit.score, 0, "{paste:?}: {hit:?}");
        }
    }

    #[test]
    fn an_invalid_kernel_image_error_raises_the_arch_cause() {
        // Each scores on its own, below the match bar as `hipErrorNoBinaryForGpu`
        // does, so host evidence or a second signal decides the match.
        for (paste, label) in [
            (
                "RuntimeError: HIP error: hipErrorInvalidKernelFile",
                "error mentions hipErrorInvalidKernelFile ('invalid kernel file')",
            ),
            (
                "RuntimeError: HIP error: invalid kernel file",
                "error mentions hipErrorInvalidKernelFile ('invalid kernel file')",
            ),
            (
                "hipModuleLoad returned hipErrorInvalidKernelFile (invalid kernel file)",
                "error mentions hipErrorInvalidKernelFile ('invalid kernel file')",
            ),
            (
                "RuntimeError: HIP error: device kernel image is invalid",
                "error mentions 'device kernel image is invalid'",
            ),
        ] {
            let hit = check_1_arch_not_in_wheel(&linux_base(), paste);
            assert!(hit.score > 0, "{paste:?}: {hit:?}");
            assert!(hit.score < MIN_SCORE_FOR_MATCH, "{paste:?}: {hit:?}");
            assert_eq!(hit.evidence, [label], "{paste:?}");
        }
    }

    #[test]
    fn override_check_does_not_call_the_override_unneeded_beside_an_uncovered_igpu() {
        // The override reaches every GPU, and beside a covered discrete card
        // the one it serves is the integrated GPU the build lacks.
        for pin in [None, Some("0")] {
            let mut e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
            e.env
                .insert("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned());
            if let Some(pin) = pin {
                e.env
                    .insert("HIP_VISIBLE_DEVICES".to_owned(), pin.to_owned());
            }
            let hit = check_2_hsa_override_unneeded(&e, "");
            assert_eq!(hit.score, 30, "{pin:?}: {hit:?}");
        }
    }

    #[test]
    fn arch_fix_reinstalls_nothing_when_the_build_covers_the_gpu() {
        // A keyword hit on a host whose torch covers its GPU: no reinstall,
        // pip or SDK, adds kernels the build already has.
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_arch_list = vec!["gfx1100".to_owned()];
        e.gpus = vec![Gpu {
            gfx_target: "gfx1100".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix =
            check_1_arch_not_in_wheel(&e, "hipErrorNoBinaryForGpu HSA_STATUS_ERROR_INVALID_ISA")
                .fix
                .expect("fix-1 fires on the keywords");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(fix.summary.starts_with("No reinstall"), "{}", fix.summary);
        assert!(
            fix.notes.contains(&GENERAL_RECIPE_NOTE.to_owned()),
            "{:?}",
            fix.notes
        );
        assert!(
            fix.commands.iter().all(|c| !c.contains("fix-9-igpu-dgpu")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn an_isa_error_beside_a_set_aside_igpu_ranks_fix_9_not_fix_1() {
        // The build covers the discrete GPU and lacks only the integrated one
        // fix-9 advises hiding, so an ISA error is that GPU's, and hiding it is
        // the remedy.
        let e = igpu_dgpu_host_with_torch(upstream_like_arch_list());
        for paste in [
            "hipErrorNoBinaryForGpu HSA_STATUS_ERROR_INVALID_ISA",
            "HSA_STATUS_ERROR_INVALID_ISA TensileLibrary_lazy_gfx1103.dat: No such file",
            // rocBLAS follows its failure with the files it has, which name the
            // discrete GPU's target.
            "rocBLAS error: Cannot read /opt/rocm/lib/rocblas/library/TensileLibrary.dat: \
             Illegal seek for GPU arch : gfx1103\n\
             List of available TensileLibrary Files :\n\
             \"/opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1100.dat\"",
        ] {
            assert_eq!(check_1_arch_not_in_wheel(&e, paste).score, 0, "{paste:?}");
            let report = diagnose(&e, paste);
            assert_eq!(
                report.matched.first().map(|d| d.id.as_str()),
                Some("fix-9-igpu-dgpu"),
                "{paste:?}: {:?}",
                report.matched
            );
            assert!(
                report.matched.iter().all(|d| d.id != "fix-1-arch"),
                "{paste:?}: {:?}",
                report.matched
            );
            assert!(
                report.matched[0].symptom_matched,
                "{paste:?}: {:?}",
                report.matched[0]
            );
        }
        // With nothing pasted fix-9 scores as it always has.
        assert_eq!(check_9_igpu_dgpu_collision(&e, "").score, 65);
    }

    #[test]
    fn arch_fix_for_llama_cpp_rebuilds_it_for_the_gpu_and_installs_no_torch() {
        let mut e = linux_base();
        e.framework = "llama-cpp".to_owned();
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix =
            check_1_arch_not_in_wheel(&e, "hipErrorNoBinaryForGpu HSA_STATUS_ERROR_INVALID_ISA")
                .fix
                .expect("fix-1 fires on the keywords");
        assert!(run_lines(&fix).is_empty(), "{:?}", fix.commands);
        assert!(
            fix.commands
                .iter()
                .any(|c| c.ends_with("\"-DAMDGPU_TARGETS=gfx1151\"")),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.summary.starts_with("Rebuild llama.cpp"),
            "{}",
            fix.summary
        );
        // `rocm fix fix-1-arch` prints a PyTorch reinstall, which this is not.
        assert!(
            fix.notes.contains(&GENERAL_RECIPE_NOTE.to_owned()),
            "{:?}",
            fix.notes
        );
        assert_ne!(fix.verify, crate::fix::ARCH_SDK_VERIFY);
        // The Auto probe falls through to llama.cpp when a managed runtime's
        // torch does not import, leaving the runtime as the source.
        e.framework_source = "managed-runtime".to_owned();
        let fix =
            check_1_arch_not_in_wheel(&e, "hipErrorNoBinaryForGpu HSA_STATUS_ERROR_INVALID_ISA")
                .fix
                .expect("fix-1 fires on the keywords");
        assert_ne!(fix.verify, crate::fix::ARCH_SDK_VERIFY);
    }

    #[test]
    fn the_llama_cpp_rebuild_line_names_each_buildable_target_once_and_quoted() {
        // Unquoted, sh and PowerShell end the command at the `;`.
        let mut e = linux_base();
        e.framework = "llama-cpp".to_owned();
        e.gpus = ["gfx1100", "gfx90c", "gfx1101", "gfx1100"]
            .map(|gfx| Gpu {
                gfx_target: gfx.to_owned(),
                is_amd: true,
                ..Gpu::default()
            })
            .to_vec();
        let fix = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA")
            .fix
            .expect("fix-1 fires on the keyword");
        assert!(
            fix.commands.iter().any(
                |c| c == "# cmake -B build -DGGML_HIP=ON \"-DAMDGPU_TARGETS=gfx1100;gfx1101\""
            ),
            "{:?}",
            fix.commands
        );
        assert!(
            fix.commands
                .iter()
                .any(|c| c.starts_with("# gfx90c: rocm-cli installs no ROCm build")),
            "{:?}",
            fix.commands
        );
    }

    #[test]
    fn the_sdk_route_matches_the_catalog_copy_of_fix_1() {
        // `rocm diagnose` prints `apply with: rocm fix fix-1-arch`, which shows
        // the catalog's copy: it names the same install, with a placeholder
        // for the target, and the same note on what that install changes.
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_source = "managed-runtime".to_owned();
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            ..Gpu::default()
        }];
        let fix = check_1_arch_not_in_wheel(&e, "HSA_STATUS_ERROR_INVALID_ISA")
            .fix
            .expect("fix-1 fires");
        let catalog = crate::fix::recipe_commands("fix-1-arch").expect("fix-1 is in the catalog");
        let catalog_installs: Vec<String> = catalog
            .iter()
            .filter_map(|c| {
                c.trim_start_matches(['#', ' '])
                    .strip_prefix("rocm install sdk ")
            })
            .map(|rest| {
                format!(
                    "rocm install sdk {}",
                    rest.replace("<gfx_target>", "gfx1151")
                )
            })
            .collect();
        assert_eq!(catalog_installs, run_lines(&fix));
        let (_, catalog_notes, _) = crate::fix::recipe_verify_notes_and_run_commands("fix-1-arch")
            .expect("fix-1 is in the catalog");
        assert!(catalog_notes.contains(&crate::fix::ARCH_SDK_INSTALL_NOTE));
        // The llama.cpp configure line too, as diagnose prints it with no target
        // known.
        let unknown = check_1_arch_not_in_wheel(&linux_base(), "HSA_STATUS_ERROR_INVALID_ISA")
            .fix
            .expect("fix-1 fires on the keyword");
        let cmake = unknown
            .commands
            .iter()
            .find(|c| c.contains("cmake -B build"))
            .expect("a configure line");
        assert!(catalog.contains(&cmake.as_str()), "{cmake}");
        assert!(
            fix.notes
                .contains(&crate::fix::ARCH_SDK_INSTALL_NOTE.to_owned())
        );
    }

    /// Environment variables a test row sets, as `(name, value)` pairs.
    type Vars<'a> = &'a [(&'a str, &'a str)];

    /// Every state of the variables fix-26 reads, on both platforms it runs on,
    /// with no symptom: whether it is listed, and the evidence line that says
    /// why. A set but empty variable is set (rocclr's `utils/flags.cpp`).
    #[test]
    fn the_mixed_vendor_entry_follows_the_variables_hip_and_vllm_read() {
        const ADVICE: i32 = MIXED_VENDOR_ADVICE_SCORE;
        // (variables, Linux score, Windows score, a phrase the evidence must carry)
        let rows: &[(Vars, i32, i32, &str)] = &[
            (&[], 0, 0, ""),
            // HIP reads the CUDA list, whatever it leaves.
            (
                &[("CUDA_VISIBLE_DEVICES", "0")],
                ADVICE,
                ADVICE,
                "CUDA_VISIBLE_DEVICES=0 is set and HIP_VISIBLE_DEVICES is unset",
            ),
            // An empty list leaves HIP no GPU on any machine; other lists are
            // read, not judged, since rocclr strips quotes and parses each
            // platform differently.
            (
                &[("CUDA_VISIBLE_DEVICES", "")],
                ADVICE,
                ADVICE,
                "set but empty",
            ),
            (
                &[("CUDA_VISIBLE_DEVICES", "-1")],
                ADVICE,
                ADVICE,
                "an index HIP does not have",
            ),
            (
                &[("CUDA_VISIBLE_DEVICES", "\"0\"")],
                ADVICE,
                ADVICE,
                "an index HIP does not have",
            ),
            // A UUID may name an AMD GPU, so it is only read, not judged.
            (
                &[("CUDA_VISIBLE_DEVICES", "GPU-8f3a1c2e")],
                ADVICE,
                ADVICE,
                "an index HIP does not have, or an NVIDIA GPU UUID",
            ),
            // HIP_VISIBLE_DEVICES set, even empty: HIP ignores the CUDA list.
            // vLLM refuses to start only when two non-empty lists differ, and
            // does not run on native Windows.
            (&[("HIP_VISIBLE_DEVICES", "0")], 0, 0, ""),
            (
                &[("HIP_VISIBLE_DEVICES", ""), ("CUDA_VISIBLE_DEVICES", "1")],
                0,
                0,
                "",
            ),
            (
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "")],
                0,
                0,
                "",
            ),
            (
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "0")],
                0,
                0,
                "",
            ),
            (
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "1")],
                ADVICE,
                0,
                "are both set and differ",
            ),
        ];
        for (env, linux, windows, phrase) in rows {
            for (os, score) in [("linux", *linux), ("windows", *windows)] {
                let d = check_26_mixed_vendor_gpus(&mixed_vendor_host(os, env), "");
                assert_eq!(d.id, MIXED_VENDOR_FIX_ID);
                assert_eq!(d.score, score, "{os} {env:?}: {:?}", d.evidence);
                if score == 0 {
                    assert!(
                        d.fix.is_none(),
                        "{os} {env:?}: a zero entry carries no plan"
                    );
                    continue;
                }
                assert!(
                    d.evidence.iter().any(|line| line.contains(phrase)),
                    "{os} {env:?}: no evidence line says {phrase:?}: {:?}",
                    d.evidence
                );
                let fix = d.fix.expect("a listed entry carries a plan");
                assert!(
                    fix.commands
                        .iter()
                        .any(|c| c == "unset CUDA_VISIBLE_DEVICES")
                        && fix
                            .commands
                            .iter()
                            .any(|c| c == "Remove-Item Env:CUDA_VISIBLE_DEVICES"),
                    "{os} {env:?}: the plan must take the list away on both platforms: {:?}",
                    fix.commands
                );
            }
        }
        const {
            assert!(
                0 < ADVICE && ADVICE < MIN_SCORE_FOR_MATCH,
                "fix-26 on host state alone is advice, never a match"
            );
        }
    }

    /// The pasted error turns the entry into a cause only where the host state
    /// produces that error on any machine: vLLM's refusal while a non-empty CUDA
    /// list is set on Linux, and no device under an empty CUDA list. A
    /// non-empty list's outcome depends on how many GPUs HIP sees and how rocclr
    /// parses it, so a no-device paste leaves it advice.
    #[test]
    fn the_mixed_vendor_entry_is_a_cause_only_where_the_paste_confirms_it() {
        let vllm = "ValueError: Inconsistent GPU visibility env vars: \
                    HIP_VISIBLE_DEVICES='0' vs CUDA_VISIBLE_DEVICES='1'.";
        let no_device = "RuntimeError: No HIP GPUs are available";
        let rows: &[(&str, Vars, &str, i32)] = &[
            (
                "linux",
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "1")],
                vllm,
                MIXED_VENDOR_CAUSE_SCORE,
            ),
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "")],
                no_device,
                MIXED_VENDOR_CAUSE_SCORE,
            ),
            (
                "windows",
                &[("CUDA_VISIBLE_DEVICES", "")],
                no_device,
                MIXED_VENDOR_CAUSE_SCORE,
            ),
            // `rocm serve` sets HIP_VISIBLE_DEVICES for its vLLM engine, so the
            // refusal comes with only a CUDA list in the user's shell.
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "1")],
                vllm,
                MIXED_VENDOR_CAUSE_SCORE,
            ),
            // The wrong error for the state, a list whose outcome needs the
            // count or the parser, or vLLM on native Windows.
            (
                "linux",
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "1")],
                no_device,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "")],
                vllm,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "1")],
                no_device,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "-1")],
                no_device,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
            (
                "linux",
                &[("CUDA_VISIBLE_DEVICES", "\"0\"")],
                no_device,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
            (
                "windows",
                &[("CUDA_VISIBLE_DEVICES", "1")],
                vllm,
                MIXED_VENDOR_ADVICE_SCORE,
            ),
        ];
        for (os, env, symptom, score) in rows {
            let d = check_26_mixed_vendor_gpus(&mixed_vendor_host(os, env), symptom);
            assert_eq!(
                d.score, *score,
                "{os} {env:?} {symptom:?}: {:?}",
                d.evidence
            );
        }
        // Through `diagnose`: the confirmed entry is a match and the text
        // report names it as the cause.
        let report = diagnose(
            &mixed_vendor_host(
                "linux",
                &[("HIP_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "1")],
            ),
            vllm,
        );
        assert!(report.has_match);
        let text = render_report_text(&report, 5);
        assert!(
            !text.contains("no known misconfiguration matched"),
            "{text}"
        );
        assert!(text.contains(MIXED_VENDOR_FIX_ID), "{text}");
    }

    /// Both vendors have to be there: one alone has nothing to confuse. The
    /// variables are ones that list the entry on a machine with both.
    #[test]
    fn the_mixed_vendor_entry_needs_an_amd_and_an_nvidia_gpu() {
        let cuda = [("CUDA_VISIBLE_DEVICES", "1")];
        assert_eq!(
            check_26_mixed_vendor_gpus(&mixed_vendor_host("linux", &cuda), "").score,
            MIXED_VENDOR_ADVICE_SCORE,
            "fixture: both vendors list the entry"
        );
        let mut amd_only = mixed_vendor_host("linux", &cuda);
        amd_only.has_nvidia_gpu = false;
        amd_only.gpus.retain(|g| g.is_amd);
        let mut nvidia_only = mixed_vendor_host("linux", &cuda);
        nvidia_only.has_amd_gpu = false;
        nvidia_only.has_discrete_amd = false;
        nvidia_only.gpus.retain(|g| !g.is_amd);
        for (what, e) in [("AMD only", amd_only), ("NVIDIA only", nvidia_only)] {
            assert_eq!(check_26_mixed_vendor_gpus(&e, "").score, 0, "{what}");
        }
    }

    /// Advice, not a cause: on a machine where it is the only entry and the
    /// paste does not confirm it, the text report still says nothing matched
    /// and routes upstream, and never calls it the top-ranked cause.
    #[test]
    fn the_mixed_vendor_entry_is_advice_and_keeps_the_upstream_route() {
        for os in ["linux", "windows"] {
            let report = diagnose(
                &mixed_vendor_host(os, &[("CUDA_VISIBLE_DEVICES", "1")]),
                "my app crashed with error 0xdeadbeef",
            );
            assert!(
                report.matched.iter().any(|d| d.id == MIXED_VENDOR_FIX_ID),
                "{os}: listed"
            );
            assert!(!report.has_match, "{os}: advice never sets has_match");
            let text = render_report_text(&report, 5);
            assert!(
                text.contains("no known misconfiguration matched"),
                "{os}: {text}"
            );
            assert!(
                !text.contains(&format!(
                    "run `rocm fix {MIXED_VENDOR_FIX_ID}` (the top-ranked"
                )),
                "{os}: {text}"
            );
        }
    }

    /// What the plan's note promises, held against `diagnose` itself: with the
    /// list gone from the environment, the entry is no longer listed. And
    /// WSL2, which lists no GPUs, never runs it.
    #[test]
    fn diagnose_stops_listing_the_mixed_vendor_entry_once_the_list_is_unset() {
        let listed = |e: &Examination| {
            diagnose(e, "")
                .matched
                .iter()
                .any(|d| d.id == MIXED_VENDOR_FIX_ID)
        };
        for os in ["linux", "windows"] {
            let masked = mixed_vendor_host(os, &[("CUDA_VISIBLE_DEVICES", "1")]);
            let report = diagnose(&masked, "");
            let fix = report
                .matched
                .iter()
                .find(|d| d.id == MIXED_VENDOR_FIX_ID)
                .and_then(|d| d.fix.as_ref())
                .expect("listed with its plan");
            assert!(
                fix.notes
                    .iter()
                    .any(|n| n.contains("stops listing this entry")),
                "{:?}",
                fix.notes
            );
            assert!(
                !listed(&mixed_vendor_host(os, &[])),
                "{os}: the note says unsetting removes it"
            );
        }
        let mut wsl = wsl_base();
        wsl.has_nvidia_gpu = true;
        wsl.gpus = mixed_vendor_host("linux", &[]).gpus;
        wsl.env
            .insert("CUDA_VISIBLE_DEVICES".to_owned(), "1".to_owned());
        assert!(!listed(&wsl), "the catalog does not run fix-26 on WSL2");
    }

    /// fix-9 counts any of the variables that narrow what HIP sees, set even to
    /// nothing, rather than saying the runtime sees both GPUs.
    #[test]
    fn the_igpu_entry_counts_every_variable_that_narrows_what_hip_sees() {
        let unpinned = check_9_igpu_dgpu_collision(&igpu_dgpu_host("linux"), "");
        assert!(
            unpinned
                .evidence
                .iter()
                .any(|l| l.contains(IGPU_BOTH_GPUS_VISIBLE_EVIDENCE)),
            "{:?}",
            unpinned.evidence
        );
        for (name, value) in [
            ("CUDA_VISIBLE_DEVICES", "1"),
            ("CUDA_VISIBLE_DEVICES", ""),
            ("HIP_VISIBLE_DEVICES", ""),
            ("ROCR_VISIBLE_DEVICES", ""),
            ("HIP_VISIBLE_DEVICES", "1"),
        ] {
            let mut e = igpu_dgpu_host("linux");
            e.env.insert(name.to_owned(), value.to_owned());
            let narrowed = check_9_igpu_dgpu_collision(&e, "");
            assert_eq!(
                narrowed.score,
                unpinned.score - 25,
                "{name}={value:?}: {:?}",
                narrowed.evidence
            );
            assert!(
                !narrowed
                    .evidence
                    .iter()
                    .any(|l| l.contains(IGPU_BOTH_GPUS_VISIBLE_EVIDENCE)),
                "{name}={value:?}: {:?}",
                narrowed.evidence
            );
        }
        // Native Windows HIP has no ROCr layer, so ROCR_VISIBLE_DEVICES narrows
        // nothing there.
        let windows_unpinned = check_9_igpu_dgpu_collision(&igpu_dgpu_host("windows"), "");
        let mut rocr = igpu_dgpu_host("windows");
        rocr.env
            .insert("ROCR_VISIBLE_DEVICES".to_owned(), "0".to_owned());
        assert_eq!(
            check_9_igpu_dgpu_collision(&rocr, "").score,
            windows_unpinned.score
        );
    }

    /// fix-26's plan, comment lines included, is the catalog's line for line:
    /// `SAME_PLAN_IDS` compares only the lines that run.
    #[test]
    fn the_mixed_vendor_plan_matches_the_catalog_line_for_line() {
        let d = check_26_mixed_vendor_gpus(
            &mixed_vendor_host("linux", &[("CUDA_VISIBLE_DEVICES", "1")]),
            "",
        );
        let fix = d.fix.expect("listed with its plan");
        let commands: Vec<&str> = fix.commands.iter().map(String::as_str).collect();
        crate::fix::assert_plan_matches_the_catalog_copy(&fix.fix_id, &commands);
    }
}
