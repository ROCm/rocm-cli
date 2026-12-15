// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The catalog's data and the scoring that reads it.
//!
//! Every keyword table is a list of `(regex, weight, label)` rows matched against
//! the lowercased symptom text, and [`keyword_score`] turns a table into a score
//! plus the evidence labels behind it. The tables are shared by checks on
//! different platforms, which is why they sit together here instead of beside
//! each check. The helpers at the end read an [`Examination`] or build the
//! [`Diagnosis`] a check returns.

use super::{Diagnosis, Fix};
use crate::examine::Examination;
use regex::Regex;

/// Whether `rocm_install_method` indicates a package-manager-driven install,
/// covering both the marker-file-based `"repo-native"` value and the
/// dpkg/rpm-query fallback's `"apt"`/`"dnf"` (see `probe_rocm_install` in
/// `examine/rocm_install_probe.rs`): a host without one of `REPO_NATIVE_INSTALL_MARKERS` present
/// but whose package manager confirms `rocm-hip-runtime` is installed is
/// still repo-native-managed, just detected a different way.
///
/// `"amdgpu-install"` is kept as a legacy alias of `"repo-native"`: an older
/// `rocm remote doctor` client can still send the retired value for a while
/// after this rename, and dropping it here would silently lose fix-12
/// evidence for that machine rather than just serving a stale label.
fn is_repo_native_installed(method: &str) -> bool {
    matches!(method, "repo-native" | "amdgpu-install" | "apt" | "dnf")
}

/// What puts the AMD driver repository in play for fix-12, whoever packaged the
/// SDK. An install by AMD's package flow does. So does a repository seen beside an
/// SDK the distribution packaged: that install method says nothing about the
/// driver, the repository does.
pub(super) fn driver_repository_evidence(e: &Examination) -> Option<&'static str> {
    if is_repo_native_installed(&e.rocm_install_method) {
        Some("ROCm was installed via the repo-native package-manager flow")
    } else if e.rocm_install_method == crate::distro_sdk::DISTRO_PACKAGE_METHOD
        && !e.rocm_repos_seen.is_empty()
    {
        Some("An AMD driver repository is configured on this host")
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Symptom keyword tables: (regex, weight, evidence-label). Patterns are
// lowercase and matched against the lowercased symptom.
// ---------------------------------------------------------------------------

type KeywordTable = &'static [(&'static str, i32, &'static str)];

pub(super) const KEYWORDS_INVALID_ISA: KeywordTable = &[
    (
        "hiperrornobinaryforgpu",
        45,
        "error mentions hipErrorNoBinaryForGpu",
    ),
    (
        "hsa_status_error_invalid_isa",
        50,
        "error mentions HSA_STATUS_ERROR_INVALID_ISA",
    ),
    (
        "invalid device function",
        40,
        "error mentions 'invalid device function'",
    ),
    (
        "no kernel image is available",
        35,
        "error mentions 'no kernel image is available'",
    ),
    (
        r"gfx\d{3,4}.* not (?:in|on) .*arch",
        35,
        "error names a missing gfx in arch list",
    ),
    // The error's name and its message are one signal, so they are one entry:
    // a line printing both counts once.
    (
        "hiperrorinvalidkernelfile|invalid kernel file",
        45,
        "error mentions hipErrorInvalidKernelFile ('invalid kernel file')",
    ),
    (
        "device kernel image is invalid",
        35,
        "error mentions 'device kernel image is invalid'",
    ),
    // rocBLAS and hipBLASLt load their kernels from one TensileLibrary file per
    // gfx target, so a build that does not cover the GPU fails on that file.
    // Weighted to match on its own, as `HSA_STATUS_ERROR_INVALID_ISA` is: it
    // names the per-target library that is absent. The read or load must be of
    // the file itself -- its bare name, a path with no space that runs to it,
    // or a quoted path, which may hold one -- or the failure words must follow
    // its name directly, so a line that names a library that loaded beside
    // some other failure does not count. "could not find" is left out:
    // rocBLAS says it of a GEMM size the library has no solution for.
    (
        r#"(?:cannot read|could not (?:load|open)) (?:"(?:[a-z]:\\|/)[^\n"]*?|(?:[a-z]:\\|/)\S*?)?tensilelibrary|tensilelibrary\S*[:\s(-]+(?:no such file|not found|illegal seek)"#,
        50,
        "error names a missing TensileLibrary kernel file",
    ),
];

pub(super) const KEYWORDS_KFD_PERMISSION: KeywordTable = &[
    (
        "unable to open /dev/kfd",
        50,
        "error mentions /dev/kfd open failure",
    ),
    (
        r"/dev/kfd.*permission denied",
        45,
        "error mentions /dev/kfd permission denied",
    ),
    (
        "hsa_status_error_out_of_resources",
        25,
        "HSA out-of-resources (often perms)",
    ),
    ("failed to open kfd", 35, "error mentions kfd open failure"),
];

pub(super) const KEYWORDS_MODULE_NOT_LOADED: KeywordTable = &[
    (
        "rock module is not loaded",
        50,
        "rocminfo says ROCk module is NOT loaded",
    ),
    ("no devices? found", 20, "vague 'no devices found'"),
    ("hsa_status_error", 10, "HSA error (broad)"),
];

/// What a shared-memory shortage leaves in the error text.
///
/// Weak on purpose, and none of them reaches the match threshold alone. The
/// defining property of this failure is that the crash **does not** name shared
/// memory — a bus error in a data-loader worker, or a write failure against a
/// temporary file. An entry that needed the right words would never fire for the
/// user who needs it, so the machine state has to carry the finding and these
/// only raise it.
pub(super) const KEYWORDS_SHM_TOO_SMALL: KeywordTable = &[
    (r"/dev/shm", 40, "error mentions /dev/shm"),
    ("shared memory", 35, "error mentions shared memory"),
    (
        "bus error",
        25,
        "bus error -- what a data-loader worker reports when the allowance runs out",
    ),
    (
        "dataloader worker.*killed",
        25,
        "a data-loader worker was killed",
    ),
    ("no space left on device", 20, "the device reported full"),
];

/// What a shadowed code object manager leaves in the error text.
///
/// Every one of these is a *weak* signal on its own — a failed device-code
/// compilation has many causes, and this entry is established by the state of
/// the machine rather than by the words. The keywords only raise an already
/// structural finding; none of them reaches the match threshold alone.
pub(super) const KEYWORDS_COMGR_CONFLICT: KeywordTable = &[
    (r"libamd_comgr", 40, "error mentions libamd_comgr"),
    ("comgr", 30, "error mentions comgr"),
    (
        "code object",
        25,
        "error mentions a code object (what comgr produces)",
    ),
    (
        "hiperrornobinaryforgpu",
        25,
        "HIP found no binary for the GPU",
    ),
    ("device code", 15, "error mentions device code (broad)"),
];

pub(super) const KEYWORDS_PATH_MISSING: KeywordTable = &[
    ("rocminfo: command not found", 50, "rocminfo not on PATH"),
    ("command not found.*hipcc", 40, "hipcc not on PATH"),
    ("/opt/rocm/bin", 15, "user mentions /opt/rocm/bin"),
];

pub(super) const KEYWORDS_LIB_MISMATCH: KeywordTable = &[
    (r"libamdhip64\.so", 50, "error mentions libamdhip64.so"),
    ("libhsa-runtime", 45, "error mentions libhsa-runtime"),
    ("libhipblas", 40, "error mentions libhipblas"),
    (
        r"amdhip64_\d+\.dll",
        50,
        "error mentions amdhip64_X.dll (Windows)",
    ),
    (r"hipblas\.dll", 40, "error mentions hipblas.dll (Windows)"),
    ("cannot open shared object file", 25, "ldopen failure"),
    ("dll load failed", 25, "Windows DLL load failure"),
    ("version `?glibc", 5, "tangential glibc version error"),
];

pub(super) const KEYWORDS_HIP_SDK_MISSING: KeywordTable = &[
    ("amdhip64.*not found", 50, "error names amdhip64 missing"),
    ("could not find hip", 40, "error mentions HIP not found"),
    ("hip_path.*not set", 35, "user mentions HIP_PATH unset"),
    (
        "hipinfo.*not recognized",
        45,
        "Windows says hipInfo is not a command",
    ),
];

pub(super) const KEYWORDS_MSVC_REDIST: KeywordTable = &[
    (
        r"vcruntime140(?:_1)?\.dll",
        50,
        "error mentions vcruntime140 / vcruntime140_1",
    ),
    (
        r"api-ms-win-crt-.*\.dll",
        35,
        "error mentions api-ms-win-crt-* DLL",
    ),
    (
        "the (program|application) can't start because",
        25,
        "Windows missing-DLL dialog text",
    ),
    (r"msvcp140\.dll", 30, "error mentions msvcp140.dll"),
];

/// Symptom text for [`check_21_msvc_redist_outdated`](super::windows::check_21_msvc_redist_outdated).
///
/// An access violation is generic: any native crash prints one. So the code
/// alone stays under [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) (25), the DLL name alone does too
/// (30), and the two together (55) reach "likely". A crash report that names
/// `msvcp140` as the faulting module is specific (55 alone), and with the
/// exception code it reaches high confidence (80). This table is scored with
/// overlap collapsing, so the faulting-module line and the DLL name inside it
/// are one signal, not two.
pub(super) const KEYWORDS_MSVC_REDIST_OUTDATED: KeywordTable = &[
    (
        r"faulting module (?:name|path)?\s*:?\s*(?:[^\s,]*[\\/])?msvcp140",
        55,
        "crash report names msvcp140 as the faulting module",
    ),
    (
        r"0xc0000005|-1073741819|3221225477|access violation",
        25,
        "access violation exit or exception code",
    ),
    (r"msvcp140\.dll", 30, "error mentions msvcp140.dll"),
];

pub(super) const KEYWORDS_REPO_BROKEN: KeywordTable = &[
    (r"404.*repo\.radeon\.com", 50, "404 against repo.radeon.com"),
    (
        "release file (is )?not (yet )?valid",
        30,
        "apt 'release file not valid'",
    ),
    (
        "the following packages have unmet dependencies",
        25,
        "apt unmet dependencies",
    ),
    (
        "unable to locate package rocm",
        35,
        "apt cannot find ROCm package",
    ),
];

pub(super) const KEYWORDS_CONTAINER: KeywordTable = &[
    (
        "hsa_status_error.*permission",
        20,
        "HSA permission error (often container)",
    ),
    (r"/dev/dri.*permission", 30, "/dev/dri permission failure"),
    ("failed to open device", 25, "device open failure"),
];

pub(super) const KEYWORDS_IOMMU_HANG: KeywordTable = &[
    ("hang", 20, "user mentions 'hang'"),
    ("deadlock", 20, "user mentions deadlock"),
    ("timed out waiting", 25, "ring/queue timeout"),
    ("iommu", 30, "user mentions iommu"),
];

/// What an exhausted unified-memory pool leaves in a paste, for
/// [`check_25_apu_unified_memory`](super::linux::check_25_apu_unified_memory).
///
/// The amdkfd driver's own line (`crate::examine::SVM_MAPPING_FAILED`) is the
/// third entry, behind the two parameter names, and it clears
/// [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) alone because nothing
/// else in the kernel prints it: it comes from one `pr_info` in
/// `drivers/gpu/drm/amd/amdkfd/kfd_svm.c`'s `svm_range_new`, on the one path
/// where a host-memory reservation was refused.
///
/// `crate::examine::SVM_RESIDENT_LIMIT_EXCEEDED` is the *second half of that
/// same `pr_info`*, which a user quoting an error often pastes on its own. It
/// scores 45 rather than 50 because it is the weaker way to name the same
/// line: the first half says what failed, while this half says only what the
/// failure was measured against, and the words are ordinary enough English to
/// turn up in a user's own prose about a host that ran out of room. One notch
/// under [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) is exactly what
/// that buys -- the half-quote cannot reach a verdict by itself and must be
/// joined by something else, a parameter name at 20 or the structural score,
/// while the first half still carries the entry alone. It anchors either way
/// (`apu_unified_memory_anchor_pattern`), because both halves name the same
/// refused reservation; `the_anchor_gate_admits_the_refusal_and_refuses_the_collision`
/// pins that.
///
/// The `already allocated by svm` entry is a different line from a different
/// file, which is why it scores lower rather than sharing that reasoning: it
/// is `pr_err` in `kfd_ioctl_alloc_memory_of_gpu`, in
/// `drivers/gpu/drm/amd/amdkfd/kfd_chardev.c`, and it reports an address
/// collision between a buffer the application registered and an existing SVM
/// range. That is a different fault from running out of host memory, and it is
/// not always one the aperture parameters explain, so it is weighted as
/// corroboration rather than as proof.
///
/// The rest stay below the threshold on their own. A bare `ttm.pages_limit` or
/// `amdgpu.gttsize` only says the user is talking about the parameters, which
/// is as true of someone who has just set them correctly, and "out of memory"
/// belongs to every allocator on the machine -- the vLLM entry already scores
/// that shape, and this one must not claim it.
///
/// Ordered so the two entries that may only be scored behind a failure anchor
/// come FIRST, because [`apu_unified_memory_keywords`] draws its line by
/// index. That grouping, not weight order, is what the slice boundary means.
pub(super) const KEYWORDS_APU_UNIFIED_MEMORY: KeywordTable = &[
    // 20, not 25, and the pair of them is the reason. `keyword_score` keeps the
    // top **two** weights and sums them, so two entries at 25 total exactly
    // `MIN_SCORE_FOR_MATCH`. These two name only the parameters -- not a
    // failure -- and both appear in the output of `cat /proc/cmdline`, which
    // this entry's own plan tells the user to capture first. A healthy host
    // whose owner pasted that would have matched and been handed the
    // GRUB-editing plan.
    //
    // Lowering them to 20 was not enough on its own, which is why they are
    // also behind [`apu_unified_memory_keywords`]'s anchor. The 40 they sum to
    // is only "safely below threshold" when the structural score is 0, and the
    // commonest real host state -- an integrated GPU with neither parameter
    // set -- scores 15 before the table is consulted at all, so 15 + 40 = 55
    // cleared `MIN_SCORE_FOR_MATCH` and handed an untouched machine the
    // GRUB-editing plan. Behind the anchor they cannot create a verdict at
    // all, only add to one (50 + 20 = 70). Pinned by
    // `a_cmdline_paste_alone_cannot_reach_the_threshold_by_summing` and
    // `the_parameter_names_are_withheld_without_a_failure_anchor`; the same
    // defect, and the same fix, as `KEYWORDS_VLLM_EXTENSION_LOAD` below.
    (
        r"(?:amd)?ttm\.pages_limit",
        20,
        "user mentions the ttm.pages_limit kernel parameter",
    ),
    (
        r"amdgpu\.gttsize",
        20,
        "user mentions the amdgpu.gttsize kernel parameter",
    ),
    // All three SVM phrases are the probe's own constants rather than copies of
    // them. Each is plain lower-case text with no regex metacharacter in it, so
    // each drops straight into a pattern slot -- and a correction to the
    // kernel's wording in `examine/host_env.rs` now moves the detector and this
    // table together, instead of leaving this one matching the old spelling
    // with nothing to say so.
    (
        crate::examine::SVM_MAPPING_FAILED,
        50,
        "error names the kernel's 'SVM mapping failed' line",
    ),
    (
        crate::examine::SVM_RESIDENT_LIMIT_EXCEEDED,
        45,
        "error names the kernel's resident system memory limit",
    ),
    (
        crate::examine::SVM_ALREADY_ALLOCATED,
        30,
        "error says a host buffer is already covered by an SVM range",
    ),
];

/// The part of [`KEYWORDS_APU_UNIFIED_MEMORY`] that may be scored against
/// `symptom` text which names no failure of its own (`anchored == false`).
///
/// The two withheld entries name only the kernel parameters. They say the
/// user is talking about the aperture, never that anything went wrong with
/// it, so they are corroboration for a verdict reached elsewhere and must
/// never be the thing that reaches one. Withholding them rather than lowering
/// them again is what makes that true of *every* structural score instead of
/// only of zero.
///
/// The collision line stays scoreable unanchored on purpose: it is a real
/// amdkfd complaint, and at 30 it is below
/// [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) on its own, so it
/// surfaces as the sub-threshold corroboration it is rather than vanishing --
/// the same answer `svm_evidence` gives the identical line in the kernel log.
pub(super) fn apu_unified_memory_keywords(anchored: bool) -> KeywordTable {
    if anchored {
        KEYWORDS_APU_UNIFIED_MEMORY
    } else {
        &KEYWORDS_APU_UNIFIED_MEMORY[2..]
    }
}

pub(super) const KEYWORDS_DPKG_BROKEN: KeywordTable = &[
    ("half[- ]configured", 50, "dpkg 'half-configured'"),
    ("dkms .*failed", 45, "DKMS build failure"),
    ("dpkg: error", 25, "generic dpkg error"),
    (
        "sub-process /usr/bin/dpkg returned",
        25,
        "apt mentions dpkg failure",
    ),
];

pub(super) const KEYWORDS_PAGE_FAULT: KeywordTable = &[
    ("page fault", 40, "user mentions page fault"),
    ("vm_fault", 35, "kernel vm_fault"),
    ("hw_fault", 30, "amdgpu HW fault"),
    ("out_of_registers", 30, "compiler OUT_OF_REGISTERS"),
];

// vLLM's startup OOM. The distinctive signature is a torch/HIP allocation
// failure while the engine is reserving KV-cache VRAM; a bare "out of memory"
// on its own is deliberately sub-threshold so this only claims the failure mode
// when the vLLM/HIP shape of the error is present.
//
// None of these tokens are vLLM-specific on their own: `torch.OutOfMemoryError:
// CUDA out of memory` is the identical shape any ROCm PyTorch job emits (ROCm's
// PyTorch build reports the CUDA-compat name), so this table alone cannot tell
// vLLM's OOM apart from an arbitrary training script hitting the same
// allocator error. `check_16_vllm_oom` therefore scores *only* the lines
// carrying `VLLM_ANCHOR_PATTERN` (see `vllm_anchored_lines`), never the whole
// pasted log: an OOM on an unanchored line contributes nothing at all. The one
// exception is a symptom the user says came from vLLM (`rocm diagnose --engine
// vllm`), where every non-blank line is vLLM's by their account and scores.
//
// Weighting splits the *allocator message* from the *exception class name*:
//   - The HIP allocator's own messages (`HIP out of memory`, the
//     `hipErrorOutOfMemory` status) and the CUDA-compat message ROCm's PyTorch
//     prints clear `MIN_SCORE_FOR_MATCH` on their own — with the required
//     anchor already establishing this is vLLM's line, one of those messages is
//     a genuine OOM signal.
//   - The bare exception *class* (`torch.OutOfMemoryError`, with or without the
//     `.cuda.` module path) and a bare `out of memory` stay sub-threshold: any
//     PyTorch job emits the class name, so it must corroborate rather than
//     carry the verdict alone (`torch_oom_class_alone_is_not_a_vllm_match`).
// This table alone is scored through `keyword_score_collapsing_overlaps`, which
// de-duplicates overlapping spans, so `HIP out of memory` counts once (as the
// 50-point message), not also as the nested 25-point `out of memory` — one
// phrase yields one evidence bullet. Every other table keeps the catalog's
// default "each entry is an independent signal" scoring.
pub(super) const KEYWORDS_VLLM_OOM: KeywordTable = &[
    (
        "hip out of memory",
        50,
        "error mentions 'HIP out of memory'",
    ),
    (
        // ROCm's HIP runtime OOM status code, e.g. `RuntimeError:
        // hipErrorOutOfMemory`. `\boutofmemory\b` does not match inside it (no
        // word boundary after `hipError`), so it needs its own entry.
        r"hiperroroutofmemory",
        50,
        "error mentions hipErrorOutOfMemory",
    ),
    (
        r"cuda out of memory",
        50,
        "error mentions 'CUDA out of memory' (ROCm reports the CUDA-compat name)",
    ),
    (
        // The exception class name, under either `torch.OutOfMemoryError` or the
        // `.cuda.` module path ROCm's PyTorch reports it under. Sub-threshold
        // alone: it is the class every PyTorch OOM raises, not vLLM's signature.
        r"torch\.(?:cuda\.)?outofmemoryerror",
        45,
        "error mentions torch.OutOfMemoryError",
    ),
    (
        r"tried to allocate .*(?:gib|mib)",
        30,
        "error names an allocation it could not satisfy",
    ),
    (
        r"\boutofmemory\b",
        30,
        "error mentions standalone OutOfMemory",
    ),
    ("out of memory", 25, "error mentions 'out of memory'"),
    (
        r"gpu[-_]memory[-_]utilization",
        20,
        "log mentions gpu_memory_utilization (vLLM VRAM reservation)",
    ),
];

/// The vLLM engine-startup import failure: `torch-c-dlpack-ext` picks its CUDA
/// prebuilt on a ROCm build of torch, and `ctypes.CDLL` aborts the import.
///
/// `libtorch_cuda.so` alone is worth exactly [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH), on
/// purpose. It is the one token in that traceback that cannot mean anything
/// else — a ROCm build of torch ships `libtorch_hip.so` and never that file —
/// and a user who pastes only the `OSError` line still has to clear the bar, or
/// the entry loses to the sub-threshold noise it exists to outrank. Everything
/// less specific stays below it: `torch_c_dlpack_ext` on its own says the
/// extension is in the picture, not that it chose the wrong variant.
pub(super) const KEYWORDS_TORCH_DLPACK_CUDA_VARIANT: KeywordTable = &[
    (
        r"libtorch_cuda\.so",
        50,
        "error names libtorch_cuda.so, which a ROCm build of torch does not ship",
    ),
    (
        "torch_c_dlpack_ext",
        45,
        "error names the torch_c_dlpack_ext extension",
    ),
    (
        "_optional_torch_c_dlpack",
        35,
        "error names tvm_ffi's _optional_torch_c_dlpack shim",
    ),
];

/// A vLLM compiled extension that failed to load, met later as an op missing
/// from `torch.ops` (ROCMAI-1058).
///
/// vLLM imports some of its extensions inside a `try` that only logs a warning,
/// so the process carries on and dies at the first call to an op that extension
/// registers: `AttributeError: '_OpNamespace' '_C' object has no attribute
/// '<op>'`. That line is worth exactly [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH)
/// on its own — but **only behind an anchor**, which is why it is the first
/// entry and why [`vllm_extension_load_keywords`] exists. The namespace pattern
/// takes vLLM's own op libraries (`_C`, `_rocm_C`, `_moe_C`, `_C_cache_ops`) and
/// not torch's (`_c10d_functional`), so an op missing from torch itself is not
/// read as this — but `_C` is the ordinary name for a compiled extension right
/// across the PyTorch ecosystem (torchvision, xformers, bitsandbytes, apex,
/// detectron2, mmcv all ship one and all raise this exact `AttributeError`
/// shape), so the namespace alone says "some extension", not "vLLM's".
///
/// The other entries are the cause as the loader states it, from the warning
/// vLLM logs or from importing the extension by hand. A glibc version error is
/// below the threshold on its own, because any binary can print one; it counts
/// together with the vLLM extension it names.
/// Ordered so the entries that may only be scored behind a vLLM anchor come
/// FIRST, because [`vllm_extension_load_keywords`] draws its line by index.
/// That grouping, not weight order, is what the slice boundary means — the two
/// leading entries are the ones whose text names nothing a reader could tie to
/// vLLM, so they must never be scored against an unanchored paste.
pub(super) const KEYWORDS_VLLM_EXTENSION_LOAD: KeywordTable = &[
    (
        r"_opnamespace'?\s+'?_(?:\w+_)?c(?:_\w+)?'?\s+object has no attribute",
        50,
        "an op a vLLM compiled extension registers is missing from torch.ops",
    ),
    // Anchor-only despite being well under the threshold on its own: paired
    // with the generic glibc entry below it summed to 60 against a threshold of
    // 50, so an unanchored paste reached a verdict with no vLLM text in it.
    (
        "get_cuda_view_from_cpu_tensor",
        30,
        "error names an op registered by vllm._C_stable_libtorch",
    ),
    (
        r"failed to import from vllm\._\w+",
        45,
        "vLLM logged that one of its compiled extensions failed to import",
    ),
    (
        r"vllm/_\w+\.abi3\.so",
        40,
        "error names a vLLM compiled extension module",
    ),
    (
        r"glibc_2\.\d+'? not found",
        30,
        "the host's glibc is older than the one the extension was built against",
    ),
];

/// A GPU memory fault while vLLM initialises its KV cache, as reported for
/// the ~98 GiB cache fill on a unified-memory APU under WSL2 (ROCm/rocm-cli
/// issue 1132).
///
/// The signature is a cluster, not one line: the HSA runtime reports
/// `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, the stall watchdog says
/// `possible device memory fault`, and torch surfaces `illegal memory access`
/// from `create_kv_cache_views`. The aperture violation clears
/// [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) on its own; the other
/// three are sub-threshold alone (any CUDA/HIP program can print
/// `illegal memory access`) and count together, because [`keyword_score`] sums
/// the top two.
///
/// Apart from `create_kv_cache_views`, none of these tokens names vLLM, so
/// `check_24_vllm_gpu_memory_fault` scores nothing unless the paste identifies
/// vLLM (`VLLM_GPU_MEMORY_FAULT_ANCHOR_PATTERN`, which includes that function)
/// or the user named vLLM with `rocm diagnose --engine`.
pub(super) const KEYWORDS_VLLM_GPU_MEMORY_FAULT: KeywordTable = &[
    (
        "memory_aperture_violation",
        50,
        "the HSA runtime reported MEMORY_APERTURE_VIOLATION",
    ),
    (
        "possible device memory fault",
        40,
        "the GPU stall watchdog reported a possible device memory fault",
    ),
    (
        "illegal memory access",
        30,
        "error mentions an illegal memory access",
    ),
    (
        "create_kv_cache_views",
        30,
        "error comes from vLLM's KV-cache initialisation (create_kv_cache_views)",
    ),
];

/// The part of [`KEYWORDS_VLLM_EXTENSION_LOAD`] that may be scored against
/// `symptom` text which carries no vLLM-identifying token (`anchored == false`).
///
/// The first **two** entries are withheld: the `_OpNamespace` namespace shape
/// and `get_cuda_view_from_cpu_tensor`. Neither names anything a reader could
/// tie to vLLM, which is what the slice boundary means — see the grouping note
/// on [`KEYWORDS_VLLM_EXTENSION_LOAD`].
///
/// Withholding the `_OpNamespace` entry alone is necessary but **not
/// sufficient**, and an earlier version of this comment wrongly claimed it was.
/// It is the only entry that clears
/// [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) by itself, but
/// [`keyword_score`] sums the top **two** weights, so two individually
/// sub-threshold entries can clear the threshold together — which is exactly
/// what `get_cuda_view_from_cpu_tensor` (30) and the generic
/// `GLIBC_2.NN' not found` (30) did, for 60 against a threshold of 50, with no
/// vLLM token anywhere. The op name is vLLM's own, so it is now matched by
/// `VLLM_EXTENSION_ANCHOR_PATTERN` and withheld here rather than left to pair
/// with a generic one. The property this split relies on is therefore about
/// the *sum*, not about any single entry.
///
/// Dropping no more than those two is what keeps the weak signals —
/// notably a bare `GLIBC_2.NN' not found`, which must stay *present and
/// sub-threshold* rather than vanish (`a_glibc_error_alone_stays_below_the_match_threshold`).
///
/// A whole-table gate returning nothing was tried and is wrong for that reason.
/// `the_only_unanchored_keyword_is_the_one_this_withholds` and
/// `an_unanchored_paste_cannot_reach_the_threshold_by_summing` pin both halves,
/// so a new entry cannot quietly reopen the hole.
pub(super) fn vllm_extension_load_keywords(anchored: bool) -> KeywordTable {
    if anchored {
        KEYWORDS_VLLM_EXTENSION_LOAD
    } else {
        &KEYWORDS_VLLM_EXTENSION_LOAD[2..]
    }
}

/// Score the strongest (top-2) keyword matches in `table` against `symptom`.
///
/// Every entry that matches counts as an independent signal. This is the
/// behaviour every table in the catalog except [`KEYWORDS_VLLM_OOM`] is tuned
/// for -- see [`keyword_score_collapsing_overlaps`] for why that one differs and
/// why the difference must not be generalized.
pub(super) fn keyword_score(symptom: &str, table: KeywordTable) -> (i32, Vec<String>) {
    keyword_score_impl(symptom, table, false)
}

/// Like [`keyword_score`], but collapses matches whose spans overlap to the
/// strongest one, so a single phrase cannot masquerade as two independent
/// signals (e.g. `HIP out of memory` must not also count the `out of memory`
/// nested inside it).
///
/// This is **deliberately not** applied to the rest of the catalog. Several
/// older tables pair a greedy `.*` pattern with a second, genuinely independent
/// keyword, and the greedy span swallows it: `api-ms-win-crt-.*\.dll` runs to
/// the last `.dll` on the line and covers an independent `msvcp140.dll`,
/// `dkms .*failed` covers an independent `dpkg: error`, and so on. Since
/// collapsing can only lower a score, applying it there would push real
/// diagnoses below [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH) and make them vanish
/// (`overlap_dedup_does_not_demote_other_catalog_keyword_tables` pins this).
/// [`KEYWORDS_VLLM_OOM`] is safe because its overlaps are true nestings of
/// literal phrases, not artifacts of a greedy wildcard.
pub(super) fn keyword_score_collapsing_overlaps(
    symptom: &str,
    table: KeywordTable,
) -> (i32, Vec<String>) {
    keyword_score_impl(symptom, table, true)
}

fn keyword_score_impl(
    symptom: &str,
    table: KeywordTable,
    collapse_overlaps: bool,
) -> (i32, Vec<String>) {
    if symptom.is_empty() {
        return (0, Vec::new());
    }
    let sym = symptom.to_lowercase();
    let mut hits: Vec<(i32, &'static str, usize, usize)> = Vec::new();
    for (pattern, weight, label) in table {
        if let Ok(re) = Regex::new(pattern)
            && let Some(m) = re.find(&sym)
        {
            hits.push((*weight, label, m.start(), m.end()));
        }
    }
    if hits.is_empty() {
        return (0, Vec::new());
    }
    // Mirror diagnose.py's `hits.sort(reverse=True)`: weight desc, then label desc.
    hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(a.1)));
    // Keep the strongest hit for any overlapping span: the same substring must
    // not contribute two evidence bullets (nor two weights toward the score).
    let mut kept: Vec<(i32, &'static str, usize, usize)> = Vec::new();
    for hit in hits {
        let overlaps = collapse_overlaps && kept.iter().any(|k| hit.2 < k.3 && k.2 < hit.3);
        if !overlaps {
            kept.push(hit);
        }
    }
    kept.truncate(2);
    let score = kept.iter().map(|(w, ..)| *w).sum();
    let labels = kept.iter().map(|(_, l, ..)| (*l).to_owned()).collect();
    (score, labels)
}

/// Whether `symptom` (lowercased) matches `pattern`.
pub(super) fn symptom_matches(symptom: &str, pattern: &str) -> bool {
    !symptom.is_empty() && Regex::new(pattern).is_ok_and(|re| re.is_match(&symptom.to_lowercase()))
}

// ---------------------------------------------------------------------------
// Examination accessors
// ---------------------------------------------------------------------------

pub(super) fn amd_gfx_targets(e: &Examination) -> Vec<String> {
    e.gpus
        .iter()
        .filter(|g| g.is_amd && !g.gfx_target.is_empty())
        .map(|g| g.gfx_target.clone())
        .collect()
}

/// Whether the examined torch may resolve its HIP from the system install, so a
/// comparison against the system's ROCm or HIP SDK means something.
///
/// Not for a managed runtime's torch, which loads HIP from a sibling
/// `_rocm_sdk_core` package inside the runtime, nor for any torch whose loaded
/// HIP library the probe found inside a Python environment's packages: a
/// TheRock torch pip-installed into a project environment does the same, and a
/// PyTorch ROCm wheel carries its own copy in its `torch/lib`. Where the probe
/// found no library (a platform it cannot look on, or a torch that had not
/// loaded one) the torch is still assumed to use the system's, as before the
/// probe looked. Shared by `check_8_wheel_rocm_mismatch` and
/// `check_13_hip_sdk_missing`, which ask the same question of the two systems'
/// installs.
pub(super) fn framework_loads_system_rocm(e: &Examination) -> bool {
    e.framework_source != crate::InterpreterOrigin::ManagedRuntime.framework_source()
        && !hip_library_is_in_python_packages(&e.framework_hip_library)
}

/// Whether a loaded HIP library path lies inside a Python environment's packages.
///
/// That is under `site-packages`, `dist-packages` or TheRock's
/// `_rocm_sdk_core`, in either path style and any letter case. Public so the
/// e2e oracle for `check_13_hip_sdk_missing` reads the same rule.
#[must_use]
pub fn hip_library_is_in_python_packages(library: &str) -> bool {
    let library = library.replace('\\', "/").to_ascii_lowercase();
    ["/site-packages/", "/dist-packages/", "/_rocm_sdk_core/"]
        .iter()
        .any(|segment| library.contains(segment))
}

/// The device-mask variables that count on `e`'s OS: every one of
/// [`DEVICE_VISIBILITY_VARIABLES`](crate::DEVICE_VISIBILITY_VARIABLES) but
/// `ROCR_VISIBLE_DEVICES` on native Windows, where HIP has no ROCr layer (see
/// `windows_gpu_listing_from` in `host_gpu/gpu_visibility.rs`).
pub(super) fn device_mask_variables(e: &Examination) -> Vec<&'static str> {
    crate::DEVICE_VISIBILITY_VARIABLES
        .into_iter()
        .filter(|name| !(e.os_family == "windows" && *name == "ROCR_VISIBLE_DEVICES"))
        .collect()
}

/// Whether any of [`device_mask_variables`] is set. Set to nothing counts on
/// Linux and WSL, where it hides every GPU; on native Windows an empty value is
/// one `windows_gpu_listing_from` leaves unresolved, as nothing verifies what
/// Windows HIP does with it, so it does not count. The value is not read:
/// which GPU an index names is not known here. Read by `fix-9-igpu-dgpu`, which
/// advises setting one, by [`serving_gfx_targets`], which stops guessing which
/// GPU is used once one is, and by fix-1's remedy, which keys no install on a
/// GPU a mask may hide.
pub(super) fn device_mask_is_set(e: &Examination) -> bool {
    device_mask_variables(e).into_iter().any(|name| {
        e.env
            .get(name)
            .is_some_and(|v| !v.is_empty() || e.os_family != "windows")
    })
}

/// The device-mask variable set to nothing, where that hides every GPU (not on
/// native Windows; see [`device_mask_is_set`]).
pub(super) fn empty_device_mask(e: &Examination) -> Option<&'static str> {
    if e.os_family == "windows" {
        return None;
    }
    // HIP reads CUDA_VISIBLE_DEVICES only where HIP_VISIBLE_DEVICES is unset,
    // so an empty CUDA one beside a HIP one hides nothing.
    let hip_set = e.env.contains_key("HIP_VISIBLE_DEVICES");
    device_mask_variables(e)
        .into_iter()
        .filter(|name| !(hip_set && *name == "CUDA_VISIBLE_DEVICES"))
        .find(|name| e.env.get(*name).is_some_and(String::is_empty))
}

/// The device-mask variables [`device_mask_is_set`] reads on `e`'s OS, joined
/// with `joiner` for a sentence (`"HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES or
/// CUDA_VISIBLE_DEVICES"`).
pub(super) fn device_mask_names(e: &Examination, joiner: &str) -> String {
    let names = device_mask_variables(e);
    match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} {joiner} {last}", rest.join(", ")),
        _ => names.join(""),
    }
}

/// The gfx targets a framework on this host is meant to run on: every AMD
/// target, less the integrated GPUs when a discrete AMD GPU with a known target
/// sits beside them and no device mask ([`device_mask_is_set`]) is set. That is
/// the pairing `fix-9-igpu-dgpu` advises hiding the integrated GPU on, so a
/// framework build that leaves it out is not a fault. Once a mask is set the
/// user has chosen, and which GPU it leaves visible cannot be read here, so
/// every target is judged; a host whose discrete target is unknown keeps every
/// target too, because there is nothing to judge in its place.
pub(super) fn serving_gfx_targets(e: &Examination) -> Vec<String> {
    let drop_integrated = !device_mask_is_set(e)
        && e.gpus
            .iter()
            .any(|g| g.is_amd && g.is_apu == Some(false) && !g.gfx_target.is_empty());
    e.gpus
        .iter()
        .filter(|g| g.is_amd && !g.gfx_target.is_empty())
        .filter(|g| !(drop_integrated && g.is_apu == Some(true)))
        .map(|g| g.gfx_target.clone())
        .collect()
}

pub(super) fn amd_gpu_count(e: &Examination) -> usize {
    e.gpus.iter().filter(|g| g.is_amd).count()
}

pub(super) fn zero(id: &str, title: &str) -> Diagnosis {
    Diagnosis {
        id: id.to_owned(),
        title: title.to_owned(),
        ..Diagnosis::default()
    }
}

pub(super) fn finalize(
    id: &str,
    title: &str,
    score: i32,
    evidence: Vec<String>,
    fix: Fix,
) -> Diagnosis {
    Diagnosis {
        id: id.to_owned(),
        title: title.to_owned(),
        score: score.min(100),
        evidence,
        fix: Some(fix),
        // Not a checker's call: `diagnose` sets it by comparing against a run
        // with no symptom.
        symptom_matched: false,
    }
}

pub(super) const KEYWORDS_WSL_NO_DEVICE: KeywordTable = &[
    (
        "no rocm-capable device",
        40,
        "error mentions no ROCm-capable device",
    ),
    (
        "no hip-capable device",
        40,
        "error mentions no HIP-capable device",
    ),
    (r"/dev/dxg", 45, "error mentions /dev/dxg"),
    (
        "hsa_status_error_out_of_resources",
        25,
        "error mentions HSA_STATUS_ERROR_OUT_OF_RESOURCES",
    ),
    (
        "no amd gpus? (?:were )?(?:found|detected)",
        35,
        "error mentions no AMD GPU found",
    ),
];

pub(super) const KEYWORDS_WSL_LOADER: KeywordTable = &[
    (r"librocdxg\.so", 50, "error names librocdxg.so"),
    (r"libdxcore\.so", 50, "error names libdxcore.so"),
    (
        "cannot open shared object file",
        30,
        "error mentions a shared object that could not be opened",
    ),
    (
        "error while loading shared libraries",
        35,
        "error mentions a shared library load failure",
    ),
];

#[cfg(test)]
mod tests {
    #[test]
    fn is_repo_native_installed_still_accepts_the_retired_amdgpu_install_value() {
        // An older `rocm remote doctor` client can report the pre-rename
        // value for a while after this PR; it must still count as
        // repo-native-managed, not silently fall through to "not a
        // package-manager install" and lose fix-12 evidence.
        assert!(is_repo_native_installed("amdgpu-install"));
        assert!(is_repo_native_installed("repo-native"));
        assert!(!is_repo_native_installed("runfile-or-tarball"));
        assert!(!is_repo_native_installed(""));
    }

    use super::*;
    use crate::diagnose::{HIGH_CONFIDENCE, MIN_SCORE_FOR_MATCH};

    /// The two entries the unanchored slice withholds are the two that name
    /// only a kernel parameter.
    ///
    /// `apu_unified_memory_keywords` cuts the table at index 2, so which
    /// entries are withheld is a property of their *position*. Nothing else
    /// says so: reordering the table for readability, or inserting a new
    /// entry at the top, would silently let a bare `amdgpu.gttsize` in a paste
    /// score again, or withhold a real failure phrase instead.
    ///
    /// The patterns are literals here rather than read back out of the table,
    /// because an assertion built from the thing it is pinning holds for every
    /// ordering of it.
    #[test]
    fn the_apu_slice_withholds_exactly_the_two_parameter_name_patterns() {
        let withheld: Vec<&str> = KEYWORDS_APU_UNIFIED_MEMORY
            .iter()
            .take(2)
            .map(|(pattern, _, _)| *pattern)
            .collect();
        assert_eq!(
            withheld,
            vec![r"(?:amd)?ttm\.pages_limit", r"amdgpu\.gttsize"],
            "the first two entries are the ones withheld from an unanchored \
             paste, so they must be the two that name a parameter and nothing \
             more"
        );

        let unanchored = apu_unified_memory_keywords(false);
        assert_eq!(unanchored.len() + 2, KEYWORDS_APU_UNIFIED_MEMORY.len());
        assert!(
            !unanchored
                .iter()
                .any(|(pattern, _, _)| withheld.contains(pattern)),
            "neither parameter name may survive into the unanchored slice: \
             {unanchored:?}"
        );
    }

    /// The SVM patterns are the probe's constants, not copies that can drift.
    ///
    /// The table and the kernel-log detector have to agree about the kernel's
    /// wording; if they stop agreeing, a pasted error and the host's own log
    /// reach different verdicts about the same machine.
    ///
    /// What this does *not* check, and cannot: that the wording itself is
    /// right. Both sides read the same constant now, so a correction to it
    /// moves them together and the assertion holds for every value of it. What
    /// it does catch is a row being dropped from the table, which is the one
    /// way the two can still come apart.
    #[test]
    fn the_apu_table_scores_the_same_svm_phrases_the_probe_detects() {
        let patterns: Vec<&str> = KEYWORDS_APU_UNIFIED_MEMORY
            .iter()
            .map(|(pattern, _, _)| *pattern)
            .collect();
        for phrase in [
            crate::examine::SVM_MAPPING_FAILED,
            crate::examine::SVM_ALREADY_ALLOCATED,
        ] {
            assert!(
                patterns.contains(&phrase),
                "the probe detects {phrase:?} but the paste table does not score it: {patterns:?}"
            );
        }
    }

    #[test]
    fn the_only_unanchored_keyword_is_the_one_this_withholds() {
        // `vllm_extension_load_keywords(false)` drops exactly the first entry.
        // That is only safe while every *remaining* entry is self-identifying:
        // it either spells `vllm` in its own pattern, or is worth less than the
        // match threshold on its own and so cannot carry a verdict. A new entry
        // that is neither would clear the threshold against text that never
        // mentions vLLM — the hole this split closes — so it has to fail here
        // and be placed ahead of the boundary instead.
        let withheld = vllm_extension_load_keywords(true);
        let unanchored = vllm_extension_load_keywords(false);
        assert_eq!(
            unanchored.len() + 2,
            withheld.len(),
            "exactly two entries are withheld without an anchor"
        );
        assert!(
            withheld[0].2.contains("missing from torch.ops"),
            "the withheld entry must be the `_OpNamespace` one: {:?}",
            withheld[0]
        );
        assert!(
            withheld[0].1 >= MIN_SCORE_FOR_MATCH,
            "the withheld entry is the one that clears the threshold alone"
        );
        for (pattern, weight, label) in unanchored {
            assert!(
                pattern.contains("vllm") || *weight < MIN_SCORE_FOR_MATCH,
                "`{label}` is scored with no vLLM anchor, names no vLLM token of \
                 its own, and clears {MIN_SCORE_FOR_MATCH} by itself"
            );
        }
    }

    #[test]
    fn an_unanchored_paste_cannot_reach_the_threshold_by_summing() {
        // The sibling test above checks each unanchored entry *in isolation*,
        // which is not the property that matters: `keyword_score` keeps the top
        // TWO hits and sums them. Two entries worth 30 each, neither naming
        // vLLM, cleared the 50-point threshold together — 60 points for a paste
        // with nothing vLLM-specific in it. Checking entries one at a time could
        // never see that.
        //
        // So this asserts the sum. Of the unanchored entries that do not spell
        // `vllm` in their own pattern, the two heaviest must not reach the
        // threshold together, because those two are exactly what a paste with no
        // vLLM token can collect.
        let mut generic: Vec<i32> = vllm_extension_load_keywords(false)
            .iter()
            .filter(|(pattern, ..)| !pattern.contains("vllm"))
            .map(|(_, weight, _)| *weight)
            .collect();
        generic.sort_unstable_by(|a, b| b.cmp(a));
        let top_two: i32 = generic.iter().take(2).sum();
        assert!(
            top_two < MIN_SCORE_FOR_MATCH,
            "the two heaviest unanchored entries that name no vLLM token sum to \
             {top_two}, which reaches {MIN_SCORE_FOR_MATCH}: a paste with no vLLM \
             text would be diagnosed as a vLLM extension-load failure. Move one of \
             them behind `VLLM_EXTENSION_ANCHOR_PATTERN` instead. Weights: {generic:?}"
        );
    }

    /// `apu_unified_memory_keywords(false)` withholds exactly the two entries
    /// that name a kernel parameter and no failure.
    ///
    /// The slice boundary is an index, so a later entry inserted in the wrong
    /// place, or the table reordered back to weight order, silently either
    /// scores a parameter name against an unanchored paste -- the defect the
    /// anchor exists for -- or withholds a real failure line and makes the
    /// entry stop firing. Neither shows up in any other test.
    #[test]
    fn the_parameter_names_are_withheld_without_a_failure_anchor() {
        let all = apu_unified_memory_keywords(true);
        let unanchored = apu_unified_memory_keywords(false);
        assert_eq!(
            unanchored.len() + 2,
            all.len(),
            "exactly two entries are withheld without a failure anchor"
        );
        for (_, weight, label) in &all[..2] {
            assert!(
                label.contains("kernel parameter"),
                "the withheld entries are the two that name a parameter rather than a \
                 failure: `{label}`"
            );
            assert!(
                *weight < MIN_SCORE_FOR_MATCH,
                "`{label}` is withheld because it is corroboration, so it must not be worth \
                 a verdict on its own either"
            );
        }
        for (_, _, label) in unanchored {
            assert!(
                !label.contains("kernel parameter"),
                "`{label}` names a kernel parameter and no failure, so it must sit ahead of \
                 the boundary and be withheld without an anchor"
            );
        }
    }

    #[test]
    fn overlap_dedup_does_not_demote_other_catalog_keyword_tables() {
        // The vLLM-OOM table needs overlapping spans collapsed ("out of memory"
        // nested inside "HIP out of memory"). Other tables must NOT get that
        // treatment: several of them pair a greedy `.*` pattern with a second,
        // genuinely independent keyword, and the greedy span swallows the
        // independent one. Collapsing there silently loses real diagnoses,
        // because a keyword score can only fall.
        //
        // Each case below pins the score these tables produced before the
        // de-duplication was introduced.

        // `api-ms-win-crt-.*\.dll` (35) runs to the *last* `.dll` on the line,
        // covering the independent `msvcp140.dll` (30). Two distinct missing
        // DLLs, two signals -- 65 clears MIN_SCORE_FOR_MATCH, 35 does not.
        let (score, ev) = keyword_score(
            "api-ms-win-crt-runtime-l1-1-0.dll missing and msvcp140.dll not found",
            KEYWORDS_MSVC_REDIST,
        );
        assert_eq!(
            score, 65,
            "two distinct missing DLLs are two signals: {ev:?}"
        );
        assert!(score >= MIN_SCORE_FOR_MATCH);

        // `dkms .*failed` (45) spans the whole line, covering `dpkg: error` (25).
        let (score, ev) = keyword_score(
            "dkms status: dpkg: error processing amdgpu-dkms, build failed",
            KEYWORDS_DPKG_BROKEN,
        );
        assert_eq!(
            score, 70,
            "a DKMS failure and a dpkg error are two signals: {ev:?}"
        );
        assert!(score >= MIN_SCORE_FOR_MATCH);

        // `amdhip64.*not found` (50) spans past `could not find hip` (40):
        // 90 is HIGH confidence, 50 is only a bare match.
        let (score, ev) = keyword_score(
            "amdhip64.dll: could not find hip runtime, not found",
            KEYWORDS_HIP_SDK_MISSING,
        );
        assert_eq!(score, 90, "both HIP-SDK signals must count: {ev:?}");
        assert!(score >= HIGH_CONFIDENCE);

        // `404.*repo\.radeon\.com` (50) runs to the *last* repo.radeon.com on
        // the line, covering `unable to locate package rocm` (35).
        let (score, ev) = keyword_score(
            "e: failed to fetch https://repo.radeon.com/rocm/apt/jammy/release 404 not found, \
             unable to locate package rocm, retrying https://repo.radeon.com/rocm/apt",
            KEYWORDS_REPO_BROKEN,
        );
        assert_eq!(score, 85, "both apt-repo signals must count: {ev:?}");
        assert!(score >= HIGH_CONFIDENCE);
    }

    #[test]
    fn outdated_runtime_symptom_keywords_score_honestly() {
        let score =
            |text: &str| keyword_score_collapsing_overlaps(text, KEYWORDS_MSVC_REDIST_OUTDATED).0;
        // A bare access violation code is generic and stays below the threshold,
        // whichever way it is spelled.
        for bare in [
            "0xC0000005",
            "exit code -1073741819",
            "exit code 3221225477",
        ] {
            assert!(score(bare) > 0, "{bare} must be recognised");
            assert!(score(bare) < MIN_SCORE_FOR_MATCH, "{bare} alone is generic");
        }
        // So does the DLL name alone.
        assert!(score("msvcp140.dll") < MIN_SCORE_FOR_MATCH);
        // The two together are a likely match.
        let pair = score("crashed with 0xC0000005 in msvcp140.dll");
        assert!(
            (MIN_SCORE_FOR_MATCH..HIGH_CONFIDENCE).contains(&pair),
            "{pair}"
        );
        // A faulting-module line is specific on its own, whatever the case, and
        // with the exception code it is high confidence.
        for line in [
            "Faulting module name: MSVCP140.dll",
            "FAULTING MODULE NAME: msvcp140.dll, version: 14.29.30133.0",
            r"Faulting module path: C:\Windows\System32\MSVCP140.dll",
        ] {
            let s = score(line);
            assert!(s >= MIN_SCORE_FOR_MATCH, "{line}: {s}");
            assert!(s < HIGH_CONFIDENCE, "{line}: {s}");
            assert!(score(&format!("{line} Exception code: 0xc0000005")) >= HIGH_CONFIDENCE);
        }
        // Another module faulting is not this failure.
        assert!(
            score("Faulting module name: ucrtbase.dll, Exception code: 0xc0000005")
                < MIN_SCORE_FOR_MATCH
        );
    }

    #[test]
    fn keyword_score_takes_top_two() {
        // INVALID_ISA: two hits (50 + 40) -> 90, not the sum of all.
        let (score, labels) = keyword_score(
            "HSA_STATUS_ERROR_INVALID_ISA and invalid device function and no kernel image is available",
            KEYWORDS_INVALID_ISA,
        );
        assert_eq!(score, 90);
        assert_eq!(labels.len(), 2);
    }
}
