// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Host environment probes: the OS and distro, the CPU, the tracked environment
//! variables, the shared-memory filesystem, the container check and the kernel log.

use super::Examination;
use super::library_copies::libraries_on_ld_path;
use crate::command_capture::CommandCapture;
use crate::host_gpu::{
    CpuFacts, read_linux_cpu_facts, run_windows_system_query, windows_cpu_facts_with,
};
use crate::probe_exec::{MEDIUM, SHORT, ended_phrase, read_host_text, run};
use crate::process::truncate_to_chars;
use crate::{runtime_is_linux, runtime_is_windows};

/// Environment variables that commonly steer (or break) ROCm/HIP runtime
/// behavior. Captured verbatim into `Examination::env`.
/// Cap on captured `PATH` / `LD_LIBRARY_PATH` length, to keep the Examination
/// JSON bounded. Generous on purpose: the stored value is read by the catalog
/// (e.g. the `fix-6-path` PATH check), so the cut must sit well past any
/// realistic ROCm/HIP bin entry to avoid false "not on PATH" diagnoses.
const ENV_VALUE_MAX_CHARS: usize = 16_000;

const TRACKED_ENV_VARS: &[&str] = &[
    "HSA_OVERRIDE_GFX_VERSION",
    // Legacy ROCm releases need this to find the GPU through DXG under WSL.
    "HSA_ENABLE_DXG_DETECTION",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "ROCM_PATH",
    "ROCM_HOME",
    "HIP_PATH",
    "HIP_PLATFORM",
    "PYTORCH_ROCM_ARCH",
    "HCC_AMDGPU_TARGET",
    "AMDGPU_TARGETS",
    "LD_LIBRARY_PATH",
    "PATH",
];

/// The Windows version line `cmd /C ver` prints, with `program` and its limit as
/// parameters so a test can run a stand-in on any host (`probe_os` reaches this
/// only where `runtime_is_windows()` holds, which is fixed at compile time).
///
/// A run that timed out leaves the version empty ([`os_version_from`] says why).
fn windows_os_version_with(
    e: &mut Examination,
    program: &str,
    timeout: std::time::Duration,
) -> String {
    windows_os_version_from(e, &run(program, &["/C", "ver"], timeout), timeout)
}

/// [`windows_os_version_with`] on a finished run, so a test on any host can hand
/// it an ending of its choosing.
fn windows_os_version_from(
    e: &mut Examination,
    capture: &CommandCapture,
    timeout: std::time::Duration,
) -> String {
    os_version_from(e, "cmd", "Windows version", capture, timeout)
}

/// The kernel build line `uname -v` prints, with `program` and its limit as
/// parameters so a test can run a stand-in. It fills `os_version` as `cmd /C ver`
/// does on Windows, so it ends the same ways: [`os_version_from`] is the one rule.
fn linux_os_version_with(
    e: &mut Examination,
    program: &str,
    timeout: std::time::Duration,
) -> String {
    let capture = run(program, &["-v"], timeout);
    os_version_from(e, "uname", "kernel build version", &capture, timeout)
}

/// What `os_version` makes of a finished run of `program` that printed `what`.
///
/// A run that ended without an answer (a timeout, a failed wait or a signal)
/// leaves the version empty, which reads as "not collected", rather than keep the
/// half a line that arrived; the note says so, in the words of `ended_phrase`. It is a note
/// and not a `probe_failures` entry because the version is informational, and an
/// entry would grade the whole examination `degraded` for it. A run that exited
/// `0` with output still arriving keeps its line and adds a note.
///
/// Unlike the `hipInfo.exe` and PowerShell reads, which use their output only
/// from a run that exited `0`, this keeps what `program` printed after any ending
/// that did answer, a non-zero exit included: both reads did so before the timeout
/// was told apart, and the tests pin it. A signal ends a run without an answer
/// here as it does for `id` and the package query (`ended_without_an_answer`); it
/// is a Unix ending, so the Windows read reaches it only through a status that has
/// neither a code nor a signal number.
fn os_version_from(
    e: &mut Examination,
    program: &str,
    what: &str,
    capture: &CommandCapture,
    timeout: std::time::Duration,
) -> String {
    if capture.outcome.ended_without_an_answer() {
        e.notes.push(format!(
            "{}; the {what} was not read",
            ended_phrase(program, capture.outcome, timeout)
        ));
        return String::new();
    }
    if let Some(why) = capture.incomplete_output_note() {
        e.notes.push(format!(
            "{program} output may be incomplete ({why}); the {what} may be cut short"
        ));
    }
    capture.stdout.trim().to_owned()
}

pub(super) fn probe_os(e: &mut Examination) {
    // The OS *version*, mirroring examine.py's `platform.version()`. This used
    // to hold `std::env::consts::OS`, which is the OS *name* and so merely
    // repeated `os_family`, telling a reader of the report nothing.
    //
    // Left empty on platforms the CLI does not support rather than guessed at:
    // an empty field reads as "not collected", while a wrong one would be
    // reasoned over by the diagnosis catalog.
    e.os_version = if runtime_is_linux() {
        linux_os_version_with(e, "uname", SHORT)
    } else if runtime_is_windows() {
        windows_os_version_with(e, "cmd", SHORT)
    } else {
        String::new()
    };
    if runtime_is_linux() {
        e.os_family = "linux".to_owned();
        // The summary's read, so `kernel:` and `kernel_release` come from one
        // `uname -r`. A failed read is empty here, with no `probe_failures`
        // entry, as before: a host without a usable `uname` is not a degraded one.
        e.kernel_release = crate::host_gpu::detect_kernel_version().unwrap_or_default();
        e.kernel_cmdline = read_host_text("/proc/cmdline").trim().to_owned();
        record_distro(
            e,
            &crate::hardware_root::read_os_release(crate::hardware_root::host_path_for_str),
        );
        if let Some(param) = parse_iommu_param(&e.kernel_cmdline) {
            e.iommu_kernel_param = param;
        }
        e.amdgpu_gttsize_mib = parse_gttsize_mib(&e.kernel_cmdline);
        e.ttm_pages_limit = parse_ttm_pages_limit(&e.kernel_cmdline);
        // Read here rather than in the GPU probes: the figure is the host's
        // usable RAM -- `MemTotal`, already net of the integrated GPU's BIOS
        // carve-out, not the RAM on the board -- so it is a property of the
        // host rather than of any device, and the unified-memory entry in the
        // catalog sizes its advice against it. `/proc/meminfo` is a re-rooted
        // read like `/proc/cmdline` above, so a simulated host root supplies
        // both.
        e.system_ram_gib = crate::host_gpu::detect_system_ram_gib();
        // One shared answer. This used to be its own predicate, and it differed
        // from the install summary's — so `rocm examine` and `rocm examine
        // --json` could disagree about the platform they were describing.
        e.is_wsl = crate::is_wsl_host();
    } else if runtime_is_windows() {
        e.os_family = "windows".to_owned();
    } else {
        e.os_family = "other".to_owned();
    }
}

/// Fill the distro fields from `read`, through the same parser the driver
/// plan uses, so the two report the same distro.
///
/// An unreadable line leaves both fields empty and says why in
/// `probe_failures`, naming the file actually read and the line — an empty
/// distro with no explanation would read as "nothing to report" rather than
/// "something to fix". A missing file reads as empty text, which is not a
/// failure; a file that exists but could not be read is, and is reported as
/// itself rather than as an unreadable line it never reached.
fn record_distro(e: &mut Examination, read: &crate::hardware_root::OsRelease) {
    if let crate::hardware_root::OsRelease::Unreadable { path, error } = read {
        e.probe_failures.push(format!(
            "{}; the distro is not reported.",
            crate::hardware_root::unreadable_prefix(path, error)
        ));
        return;
    }
    match crate::os_release::parse(read.text()) {
        Ok(mut fields) => {
            e.distro_id = fields.remove("ID").unwrap_or_default();
            e.distro_id_like = fields.remove("ID_LIKE").unwrap_or_default();
            e.distro_version = fields.remove("VERSION_ID").unwrap_or_default();
        }
        Err(unreadable) => e.probe_failures.push(format!(
            "{} {unreadable}; the distro is not reported.",
            read.path()
        )),
    }
}

/// Extract the value of `iommu=<value>` from a kernel cmdline string.
pub(super) fn parse_iommu_param(cmdline: &str) -> Option<String> {
    cmdline.split_whitespace().find_map(|token| {
        token
            .strip_prefix("iommu=")
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    })
}

/// What a `<key>=<value>` kernel parameter on `cmdline` resolves to, for the
/// keys in `keys`, under two separate tie-breaks because the two collisions are
/// different things.
///
/// **The same key written twice: the last occurrence wins, which is the
/// kernel's own rule rather than a choice made here.** `parse_args` in
/// `kernel/params.c` walks the command line token by token and calls
/// `parse_one` on every one of them, which invokes that parameter's own setter
/// each time; the standard setters (`STANDARD_PARAM_DEF(int, ...)` and
/// `(ulong, ...)`) are a bare `kstrto*` straight into the parameter's storage,
/// so a later token overwrites an earlier one. A value the setter *rejects*
/// leaves the earlier one standing, because `kstrtoint` and friends only write
/// on success -- which is why `accept` answering `None` skips the token rather
/// than clearing what is already held. An accumulated, untidied GRUB
/// configuration is how a host ends up with
/// `amdgpu.gttsize=100 ... amdgpu.gttsize=200`, and keeping the first would
/// size the advice against a figure the kernel itself overrode.
///
/// **Two different keys: the first spelling on the command line wins.** That
/// one *is* a choice this function cannot make correctly from a string, and
/// [`parse_ttm_pages_limit`] -- the only caller with more than one key -- is
/// where it is argued and pinned.
///
/// `accept` is the grammar of the kernel setter for the parameter in question,
/// so each caller decides what counts as an assignment. Decimal only: these are
/// `int`/`ulong` parameters the kernel parses with `kstrtoint`/`kstrtoul`,
/// which accept `0x`-prefixed and octal forms as well, but nothing in the wild
/// writes them that way and accepting a form this crate cannot round-trip into
/// advice would be worse than reporting the parameter as unset.
fn resolve_kernel_param<T>(
    cmdline: &str,
    keys: &[&str],
    accept: impl Fn(&str) -> Option<T>,
) -> Option<T> {
    let mut winning_key: Option<&str> = None;
    let mut value = None;
    for token in cmdline.split_whitespace() {
        let Some((key, raw)) = keys.iter().find_map(|key| {
            token
                .strip_prefix(&format!("{key}="))
                .map(|raw| (*key, raw))
        }) else {
            continue;
        };
        if winning_key.is_some_and(|winner| winner != key) {
            continue;
        }
        if let Some(parsed) = accept(raw) {
            winning_key = Some(key);
            value = Some(parsed);
        }
    }
    value
}

/// `amdgpu.gttsize=<MiB>`: the cap the amdgpu driver puts on the GTT aperture,
/// in **MiB**.
///
/// **A negative value is the kernel's own spelling for "no cap", and reading it
/// as unset is deliberate rather than the generic unparseable case above.**
/// Unlike `ttm.pages_limit`, which is genuinely `ulong`, this one is signed:
/// `int amdgpu_gtt_size = -1; /* auto */` with
/// `module_param_named(gttsize, amdgpu_gtt_size, int, 0600)` in
/// `drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c`, described as
/// `Size of the GTT userspace domain in megabytes (-1 = auto)`. So a host that
/// writes `amdgpu.gttsize=-1` to make the default explicit has asked for
/// exactly what a host that writes nothing gets, and every conclusion this
/// crate draws from the parameter -- the aperture size, the consistency check
/// against `ttm.pages_limit`, and the advice -- is the same on both. Returning
/// `None` is therefore the right answer and not a parse failure in disguise;
/// `an_explicit_auto_gttsize_reads_the_same_as_an_unset_one` pins it, and the
/// evidence text the check prints for that case says the host *caps* nothing
/// rather than that it *sets* nothing, which stays true of both.
///
/// So the token is read as `i64` and only then rejected for being negative,
/// rather than left to fall out of an unsigned parse failure. The two agree on
/// a command line carrying the parameter once, and disagree on one carrying it
/// twice: `kstrtoint` *accepts* `-1`, so `amdgpu.gttsize=4096
/// amdgpu.gttsize=-1` is a host that went back to auto, and an unsigned parse
/// would skip the second token as unreadable and report the 4096 the kernel
/// had already discarded.
pub(super) fn parse_gttsize_mib(cmdline: &str) -> Option<u64> {
    resolve_kernel_param(cmdline, &["amdgpu.gttsize"], |raw| raw.parse::<i64>().ok())
        .and_then(|mib| u64::try_from(mib).ok())
}

/// `ttm.pages_limit=<pages>`: the cap TTM puts on the pages it will hand out,
/// in **4 KiB pages**.
///
/// Two spellings, because the module that owns the parameter depends on how the
/// driver was installed: the in-tree driver's TTM is `ttm`, while the
/// out-of-tree `amdgpu-dkms` packages ship their own copy as `amdttm`. A host
/// that set the parameter under the name its own driver uses must not read as
/// not having set it at all.
///
/// **Both spellings at once: the first spelling on the command line wins.**
/// That is plausible after moving between an in-tree driver and `amdgpu-dkms`
/// without tidying GRUB, and the spelling that wins is not necessarily the one
/// in effect -- only the TTM module actually loaded reads its own name, and this
/// function is handed a string with no way to know which that is. The tie-break
/// is therefore stated rather than discovered: first in command-line order, and
/// pinned by `the_first_ttm_spelling_on_the_command_line_wins` so a refactor
/// cannot quietly reverse it. Resolving it properly would mean reading
/// `/proc/modules` or `/sys/module`, which is a different probe; until then the
/// one note this entry already prints -- set the name your own driver uses,
/// the other has no effect -- is also the advice for this case.
///
/// **A repeat of one spelling is a different question and is not this
/// tie-break.** `ttm` and `amdttm` are two parameters of two modules and only
/// one of them is loaded, so neither reading is more correct and the choice is
/// ours; `ttm.pages_limit` twice is one parameter assigned twice, which the
/// kernel resolves to the later value. [`resolve_kernel_param`] does both, and
/// `a_repeated_kernel_parameter_resolves_to_its_last_value` pins the second.
pub(super) fn parse_ttm_pages_limit(cmdline: &str) -> Option<u64> {
    resolve_kernel_param(cmdline, &["ttm.pages_limit", "amdttm.pages_limit"], |raw| {
        raw.parse::<u64>().ok()
    })
}

/// Fill the CPU fields from the shared reader's answer. A CPU that could not be
/// read leaves the model empty and the vendor `unknown`, which is how the JSON
/// has always said "not collected".
pub(crate) fn record_cpu(e: &mut Examination, facts: CpuFacts) {
    e.cpu_model = facts.model.unwrap_or_default();
    e.cpu_vendor = facts.vendor;
}

/// The CPU on Linux, from `/proc/cpuinfo` through the reader the host summary
/// uses. A cpuinfo with no CPU in it is not a probe failure.
pub(super) fn probe_cpu_linux(e: &mut Examination) {
    record_cpu(e, read_linux_cpu_facts());
}

/// The CPU on Windows, from the CPU row of the system inventory through the
/// reader the host summary uses.
pub(super) fn probe_cpu_windows(e: &mut Examination) {
    probe_cpu_windows_with(e, run_windows_system_query);
}

/// [`probe_cpu_windows`] with the query injected, so a test on any host drives
/// the examination's whole Windows read, the failure entry included. `query` is
/// handed the inventory's script and time limit; see `windows_cpu_facts_with`.
/// [`probe_cpu_windows`] passes the real PowerShell runner, which is the one
/// argument no test on a Linux host can reach.
pub(crate) fn probe_cpu_windows_with(
    e: &mut Examination,
    query: impl FnOnce(&str, std::time::Duration) -> Option<String>,
) {
    record_cpu_windows(e, windows_cpu_facts_with(query));
}

/// The `probe_failures` entry for a Windows read that found no CPU. It names the
/// query that ran, the system inventory's CPU and RAM script, and fires whether
/// that query failed, timed out, printed nothing or printed no CPU row.
pub(crate) const WINDOWS_CPU_NOT_FOUND: &str =
    "The Windows system inventory query (CPU and RAM) reported no CPU; cannot identify CPU.";

/// [`record_cpu`], and a failure entry when no CPU could be read: on Windows the
/// CPU comes from a query that can fail or time out, and an empty model alone
/// would not say so. Crate-visible so a test on any host can feed it the answer
/// of an injected query.
pub(crate) fn record_cpu_windows(e: &mut Examination, facts: CpuFacts) {
    if facts.model.is_none() {
        e.probe_failures.push(WINDOWS_CPU_NOT_FOUND.to_owned());
    }
    record_cpu(e, facts);
}

pub(super) fn probe_env(e: &mut Examination) {
    for key in TRACKED_ENV_VARS {
        let Ok(value) = std::env::var(key) else {
            continue;
        };
        let value = if matches!(*key, "PATH" | "LD_LIBRARY_PATH") {
            truncate_to_chars(value, ENV_VALUE_MAX_CHARS)
        } else {
            value
        };
        e.env.insert((*key).to_owned(), value);
    }
    let ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    let hit = libraries_on_ld_path(&ld, "libamdhip64").into_iter().next();
    if let Some(hit) = hit {
        e.hip_libs_on_ld_path = Some(true);
        e.notes
            .push(format!("libamdhip64 visible via LD_LIBRARY_PATH: {hit}"));
    } else {
        e.hip_libs_on_ld_path = if ld.is_empty() { None } else { Some(false) };
    }
}

/// The shared-memory filesystem a serving workload uses.
const SHM_PATH: &str = "/dev/shm";

/// Measure `/dev/shm`.
///
/// A direct `statvfs` rather than the shared disk-space helper, and that is not
/// an oversight in the helper. `sysinfo` omits tmpfs, and `disk_space` guards
/// against the consequence by comparing device ids -- so asking it about
/// `/dev/shm` correctly returns "unknown" instead of confidently reporting the
/// root filesystem's free space. The guard is right; this needs the number it
/// declines to guess at.
pub(super) fn probe_shared_memory(e: &mut Examination) {
    probe_shared_memory_at(e, SHM_PATH);
}

/// The body of [`probe_shared_memory`], with the path as a parameter so the
/// unmeasurable branch is reachable from a test. A hard-coded `/dev/shm` cannot
/// be made to fail on a host that has one.
fn probe_shared_memory_at(e: &mut Examination, path: &str) {
    let Some((total, available)) = filesystem_size(path) else {
        // Recorded, not swallowed. The fields stay `None`, which the catalog
        // reads as "not measured" rather than "no shortage" -- but without a
        // trace here, an examination that could not measure is byte-identical
        // to one that measured a healthy machine, and nothing tells a reader
        // which they are looking at. `probe_failures` is the documented channel
        // for exactly this (see `Examination::probe`), and a non-empty one also
        // degrades `status` from `ok`, which is the signal a caller branches on.
        e.probe_failures.push(format!(
            "could not query {path}; shared-memory allowance unknown"
        ));
        return;
    };
    e.shm_total_bytes = Some(total);
    e.shm_available_bytes = Some(available);
}

/// Total and available bytes for the filesystem mounted at `path`.
///
/// `None` when the path does not exist or the call fails, which callers must
/// keep distinct from zero: a machine that could not be measured is not a
/// machine with no space.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)] // statvfs FFI; the same pattern as the Win32 calls in process.rs
fn filesystem_size(path: &str) -> Option<(u64, u64)> {
    let c_path = std::ffi::CString::new(path).ok()?;
    // SAFETY: `c_path` is a valid NUL-terminated C string that outlives the
    // call, and `stats` is a correctly sized, writable `statvfs` this thread
    // owns. The call only reads the path and writes the struct.
    let stats = unsafe {
        let mut stats = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
        if libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr()) != 0 {
            return None;
        }
        stats.assume_init()
    };
    // `f_frsize` is the fragment size the block counts are expressed in.
    // `checked_mul` rather than a plain product: these are values the kernel
    // hands back, and a probe has no business panicking on a surprising one.
    let block = stats.f_frsize;
    Some((
        block.checked_mul(stats.f_blocks)?,
        block.checked_mul(stats.f_bavail)?,
    ))
}

#[cfg(not(target_os = "linux"))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
fn filesystem_size(_path: &str) -> Option<(u64, u64)> {
    None
}

pub(super) fn probe_container(e: &mut Examination) {
    for (marker, kind) in [("/.dockerenv", "docker"), ("/run/.containerenv", "podman")] {
        if crate::host_path(marker).exists() {
            e.in_container = true;
            e.container_kind = kind.to_owned();
            return;
        }
    }
    let cg = read_host_text("/proc/1/cgroup");
    if !cg.is_empty()
        && ["docker", "containerd", "lxc", "kubepods", "podman"]
            .iter()
            .any(|x| cg.contains(x))
    {
        e.in_container = true;
        if e.container_kind.is_empty() {
            e.container_kind = "container".to_owned();
        }
    }
}

/// How many lines of the kernel log [`probe_dmesg_amdgpu`] asks `journalctl`
/// for.
///
/// Published because a reader of a finding has to know how far back the
/// evidence goes: an amdgpu failure older than this window is simply not in
/// `dmesg_amdgpu_tail`, and a check that said "no such failure" without saying
/// where it looked would be reporting the window as the machine's history.
/// `check_25_apu_unified_memory` in `diagnose/linux.rs` states both figures in
/// its evidence from these constants.
pub(crate) const DMESG_LINES_SCANNED: usize = 400;

/// How many matching lines [`probe_dmesg_amdgpu`] keeps in total, the newest
/// ones.
///
/// [`amdgpu_log_hits`] splits this budget across two buckets rather than
/// applying it to one list. A GPU reset or a firmware load prints `ring` and
/// `psp` lines by the dozen, and against a single newest-wins list that burst
/// would push an older `SVM mapping failed` out of the window -- so the one
/// check that reads those lines would report "no SVM failure in the recent
/// kernel log" on a machine whose log still held one.
pub(crate) const DMESG_HITS_KEPT: usize = 15;

/// The kernel log line the amdkfd driver leaves when an SVM range could not be
/// reserved, lower-cased for matching.
///
/// `pr_info("SVM mapping failed, exceeds resident system memory limit\n")` in
/// `drivers/gpu/drm/amd/amdkfd/kfd_svm.c`'s `svm_range_new` (v6.12, line 339),
/// reached when `amdgpu_amdkfd_reserve_mem_limit` refuses the registration. The
/// line is carried through to the user by `check_25_apu_unified_memory`, so the
/// probe's keyword list and the check's detector read the same constant.
pub(crate) const SVM_MAPPING_FAILED: &str = "svm mapping failed";

/// The rest of that same `pr_info`'s text, lower-cased for matching.
///
/// One kernel line, two constants here, because the two halves are not matched
/// in the same places. [`SVM_MAPPING_FAILED`] is what [`svm_log_kind`]
/// classifies a whole *log line* by; a user pasting an error into
/// `rocm diagnose` often quotes only this half, so the paste-scoring table
/// `KEYWORDS_APU_UNIFIED_MEMORY` in `diagnose/scoring.rs` and the anchor
/// pattern that gates it both need it on its own.
///
/// Named rather than typed out at each of those sites for the reason its two
/// siblings are: a correction to the kernel's wording has to move the probe,
/// the paste table and the anchor together. While this half was a bare literal
/// in both of those places, nothing in the suite would have caught a correction
/// that reached only one of them.
///
/// Not a [`svm_log_kind`] input: a log line carrying this phrase carries
/// [`SVM_MAPPING_FAILED`] as well, so matching on this one too would buy the
/// classifier nothing and give it a second way to disagree with itself.
pub(crate) const SVM_RESIDENT_LIMIT_EXCEEDED: &str = "exceeds resident system memory limit";

/// The companion line, emitted when a host buffer the application asked the GPU
/// to use is already covered by an SVM range.
///
/// A different file and a louder level than [`SVM_MAPPING_FAILED`], which is
/// worth keeping straight because the two are easily assumed to share a site:
/// this one is `pr_err` in `kfd_ioctl_alloc_memory_of_gpu`, in
/// `drivers/gpu/drm/amd/amdkfd/kfd_chardev.c` (v6.12, lines 1065 and 1078),
/// under `#if IS_ENABLED(CONFIG_HSA_AMD_SVM)`. It has two spellings there --
/// `"Address: 0x%llx already allocated by SVM\n"` when the requested virtual
/// address is already in an SVM range, and
/// `"User Buffer Address: 0x%llx already allocated by SVM\n"` for the userptr
/// case -- and the common tail below matches both.
pub(crate) const SVM_ALREADY_ALLOCATED: &str = "already allocated by svm";

/// Which of the two amdkfd SVM lines a kernel-log line is, if either.
///
/// The two are kept apart rather than collapsed into one "SVM failure",
/// because they are different faults with different fixes -- see the variants
/// and the constants they name. `check_25_apu_unified_memory` scores and words
/// them separately, mirroring the split the paste table
/// `KEYWORDS_APU_UNIFIED_MEMORY` in `diagnose/scoring.rs` already makes for
/// the same two strings typed by a user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SvmLogKind {
    /// [`SVM_MAPPING_FAILED`]: a host-memory reservation refused against the
    /// kernel's own ceiling. The fault this entry is about.
    MappingFailed,
    /// [`SVM_ALREADY_ALLOCATED`]: an address collision between a buffer the
    /// application registered and an existing SVM range. Not a shortage of
    /// host memory, so the aperture parameters do not necessarily explain it.
    AlreadyAllocated,
}

/// Which amdkfd SVM line `line` is, matched case-insensitively, or `None`.
///
/// Classifies one line. Which kind wins when a *log* holds both is the
/// reader's decision, not this function's: `svm_evidence` in `diagnose/linux.rs`
/// scans for [`SvmLogKind::MappingFailed`] across the whole window before
/// settling for a collision, because the collision line can be a downstream
/// symptom of a pool that is already full but never the other way round, and
/// whichever the kernel printed first says nothing about that.
pub(crate) fn svm_log_kind(line: &str) -> Option<SvmLogKind> {
    let lower = line.to_lowercase();
    if lower.contains(SVM_MAPPING_FAILED) {
        Some(SvmLogKind::MappingFailed)
    } else if lower.contains(SVM_ALREADY_ALLOCATED) {
        Some(SvmLogKind::AlreadyAllocated)
    } else {
        None
    }
}

/// Whether `line` is one of the amdkfd SVM lines the unified-memory check
/// reads, matched case-insensitively.
///
/// One predicate, shared by [`amdgpu_log_hits`] -- which gives these lines a
/// bucket of their own so unrelated amdgpu chatter cannot evict them -- and by
/// `check_25_apu_unified_memory`, which reads them back out of
/// `dmesg_amdgpu_tail`. Were the two to drift apart, the probe would be
/// reserving space for lines the check does not recognise while dropping the
/// ones it does, and the reserved bucket would protect nothing.
///
/// Both kinds keep their reserved share of the window. The collision line is
/// not dropped from the bucket merely because it scores less: it is still
/// evidence the check prints, and a line that is evicted cannot be read back
/// at all, which would be a worse answer than a correctly weighted one.
/// Defined in terms of [`svm_log_kind`] so the bucket and the reader can only
/// ever recognise the same set of lines.
pub(crate) fn is_svm_log_line(line: &str) -> bool {
    svm_log_kind(line).is_some()
}

/// The phrases that make an amdgpu kernel-log line worth keeping, matched
/// against the lower-cased line.
const INTERESTING_DMESG_PHRASES: &[&str] = &[
    "page fault",
    "ras controller",
    "vm_fault",
    "amdgpu_device_init",
    "out_of_registers",
    "ring",
    "gpu reset",
    "psp",
    "hw_fault",
    SVM_MAPPING_FAILED,
    SVM_ALREADY_ALLOCATED,
];

/// The amdgpu lines of `text` worth keeping, newest last, at most
/// [`DMESG_HITS_KEPT`] of them.
///
/// Split out of [`probe_dmesg_amdgpu`] so the selection can be tested against
/// real kernel-log lines without a kernel log.
///
/// The line filter stays `amdgpu`/`amdkfd` rather than widening to `kfd` or
/// `svm`. The amdkfd sources are compiled into the amdgpu module and include
/// `amdgpu.h`, which does `#define pr_fmt(fmt) "amdgpu: " fmt`, so every
/// `pr_*` line those files emit -- `SVM mapping failed, ...` included -- is
/// prefixed `amdgpu:` and already passes. Widening to a bare `svm` would admit
/// the unrelated AMD-V lines a host prints at boot (`kvm_amd`'s `SVM` messages
/// name the virtualisation extension, not shared virtual memory), which is the
/// flooding this filter exists to prevent.
///
/// The budget is split rather than shared. [`is_svm_log_line`] matches get
/// first call on it, and only what they leave goes to the rest, so an SVM
/// failure cannot be evicted by `ring` or `psp` chatter that happens to be
/// newer -- the eviction that would make the unified-memory check say the
/// recent log holds no failure when it does. The total is still capped at
/// [`DMESG_HITS_KEPT`], and the survivors are returned in the order the kernel
/// printed them rather than grouped by bucket, so timestamps still read
/// forwards.
///
/// **The split is between SVM and everything else, not between the two SVM
/// kinds, and that limit is deliberate rather than overlooked.** Both kinds
/// share the one bucket newest-first, so more than [`DMESG_HITS_KEPT`]
/// `SVM_ALREADY_ALLOCATED` collisions inside the same
/// [`DMESG_LINES_SCANNED`]-line window would evict an older
/// `SVM_MAPPING_FAILED` before `check_25_apu_unified_memory` could read it, and
/// that check would report the weaker of the two states. The lines are siblings
/// from one subsystem rather than unrelated chatter, so a flood of one with the
/// other still in the window means both were printed within 400 lines of each
/// other and the host is in trouble either way -- which is why this is recorded
/// here rather than paid for with a third budget that would, in every other
/// log, hold a slot empty against lines that never come.
fn amdgpu_log_hits(text: &str) -> Vec<String> {
    // Position in the log, the line, and which bucket it belongs to.
    let mut hits: Vec<(usize, String, bool)> = Vec::new();
    for line in text.lines() {
        if !line.contains("amdgpu") && !line.contains("amdkfd") {
            continue;
        }
        let lower = line.to_lowercase();
        if INTERESTING_DMESG_PHRASES
            .iter()
            .any(|phrase| lower.contains(phrase))
        {
            let kept: String = line.trim().chars().take(300).collect();
            // `lower` is already lower-cased, but `is_svm_log_line` is the
            // predicate the reader uses and must stay the single definition.
            let is_svm = is_svm_log_line(&kept);
            hits.push((hits.len(), kept, is_svm));
        }
    }

    let svm_total = hits.iter().filter(|(_, _, is_svm)| *is_svm).count();
    let mut svm_budget = svm_total.min(DMESG_HITS_KEPT);
    let mut other_budget = DMESG_HITS_KEPT - svm_budget;

    // Newest first, so that what a full bucket drops is its oldest.
    let mut selected: Vec<(usize, String)> = Vec::new();
    for (index, line, is_svm) in hits.into_iter().rev() {
        let budget = if is_svm {
            &mut svm_budget
        } else {
            &mut other_budget
        };
        if *budget == 0 {
            continue;
        }
        *budget -= 1;
        selected.push((index, line));
    }
    selected.sort_by_key(|(index, _)| *index);
    selected.into_iter().map(|(_, line)| line).collect()
}

/// Whether a `journalctl` that exited 0 actually handed over any log line.
///
/// `journalctl -k` exits **0** with `-- No entries --` on stdout when there is
/// no system journal to read -- a host that logs only to `dmesg`, or an
/// unprivileged user who can open nothing but their own journal. Treating a
/// zero exit as an answer therefore reports an empty window as a clean one and
/// never asks `dmesg`, which is the reader that would have answered.
///
/// journald writes its own notices as `-- ... --` on their own line (`-- No
/// entries --`, `-- Boot ... --`). A kernel log line always carries a
/// timestamp and a facility, so it never takes that shape, and discarding the
/// notices costs nothing even when real lines sit beside them.
fn journalctl_answered(out: &str) -> bool {
    out.lines()
        .map(str::trim)
        .any(|line| !line.is_empty() && (!line.starts_with("--") || !line.ends_with("--")))
}

/// What a check is told when neither reader would open the kernel log.
///
/// Named rather than formatted, so the one check that reasons about the kernel
/// log can say the same thing; see [`probe_dmesg_amdgpu`] for why the
/// distinction is worth recording at all.
///
/// The advice names both ways in, because `sudo` answers only one of them. An
/// unprivileged user on a `kernel.dmesg_restrict=1` host gains the read by
/// raising privilege; a process inside a container is commonly **already**
/// root and still refused, because Docker drops `CAP_SYSLOG` and the image has
/// no `journalctl`. Telling that second user to re-run with `sudo` sends them
/// after a permission they already hold.
pub(crate) const KERNEL_LOG_UNREADABLE: &str = "Neither `journalctl -k` nor `dmesg` could read the kernel log, so the recent \
     kernel log was not scanned. On a host that is the kernel.dmesg_restrict=1 \
     default of Debian/Ubuntu/Fedora, re-running with sudo gets the read. In a \
     container it does not: the kernel log belongs to the host and the \
     container is refused it even as root, so run `dmesg` on the host instead.";

/// Fill `dmesg_amdgpu_tail` from the recent kernel log, and say so when the log
/// could not be read at all.
///
/// Saying so is the point. `kernel.dmesg_restrict=1` is the default on Debian,
/// Ubuntu and Fedora, so an unprivileged `dmesg` being refused is the ordinary
/// case rather than an exotic one -- and without the flag a host whose log
/// nobody could open produces exactly the same empty `dmesg_amdgpu_tail` as a
/// host whose log was read and held nothing. `check_25_apu_unified_memory`
/// then told both of them that the recent log shows no SVM failure, which is a
/// claim about a window the first host never scanned.
///
/// So the three outcomes are kept apart rather than collapsed into "empty": a
/// reader answered and the log held matches, a reader answered and it held none,
/// and no reader answered. The third sets
/// [`Examination::kernel_log_unreadable`](crate::examine::Examination) and
/// **not** a `probe_failures` entry, which would make `status` `degraded`.
/// This probe runs on every Linux host and only the APU unified-memory check
/// reads what it found, so an entry would re-grade a discrete-GPU host and
/// every default container with a GPU over a fact neither of them uses.
///
/// That matches the rest of the file rather than departing from it: `uname -r`
/// and the unified-memory cmdline parameters deliberately record no entry
/// either, because a host that cannot answer them is not degraded. The test is
/// whether a reader would otherwise be told something untrue -- here one would
/// be, which is why the fact is recorded at all, just not where it changes a
/// verdict nothing else consults.
pub(super) fn probe_dmesg_amdgpu(e: &mut Examination) {
    let lines = DMESG_LINES_SCANNED.to_string();
    let journalctl = run("journalctl", &["-k", "--no-pager", "-n", &lines], MEDIUM);
    record_kernel_log(e, (journalctl.succeeded(), journalctl.stdout), || {
        let dmesg = run("dmesg", &[], SHORT);
        (dmesg.succeeded(), dmesg.stdout)
    });
}

/// [`probe_dmesg_amdgpu`] with the two readers' answers supplied, so the
/// decision between the three outcomes can be driven on any host.
///
/// Split out for the reason `probe_cpu_windows_with` is: the behaviour worth
/// pinning is which answer each pair of endings produces, and reaching it
/// through the real commands would mean planting a fake `journalctl` and a fake
/// `dmesg` on `PATH` for a decision that is pure. `dmesg` is taken as a closure
/// so it still does not run when `journalctl` already answered.
///
/// Each answer is the `(succeeded, stdout)` pair of a [`run`], with its stderr
/// dropped: nothing here reads it. `succeeded` is whether the run exited `0`.
fn record_kernel_log(
    e: &mut Examination,
    journalctl: (bool, String),
    dmesg: impl FnOnce() -> (bool, String),
) {
    let (succeeded, out) = journalctl;
    if succeeded && journalctl_answered(&out) {
        e.dmesg_amdgpu_tail = amdgpu_log_hits(&out);
        return;
    }
    // `journalctl` is absent on a host with no systemd journal, is refused a
    // restricted read, and exits 0 saying `-- No entries --` when there is no
    // journal to read; in all three `dmesg` is the second opinion. Its exit
    // status is what separates "could not read" from "read, and empty": a
    // permission-denied `dmesg` exits non-zero, where a host that booted
    // quietly exits 0 with nothing to show.
    let (succeeded, out) = dmesg();
    if !succeeded {
        // Its own field, not a `probe_failures` entry: this probe runs on every
        // Linux host and only the APU unified-memory check reads it, so a
        // failure here must not re-grade an unrelated host to `degraded`. See
        // `Examination::kernel_log_unreadable`.
        e.kernel_log_unreadable = true;
        return;
    }
    // Trimmed to the same window `journalctl -k -n 400` was asked for. `dmesg`
    // has no portable "last N lines" option, so the bound is applied here
    // instead of in the argument list -- but applied it must be, because the
    // check that reads this prints the window as a figure ("the last 400
    // lines") and `dmesg` is the path a `kernel.dmesg_restrict=1` host with
    // sudo actually takes. Unbounded, that sentence was a claim about a window
    // nobody had chosen, inaccurate in either direction depending on how long
    // the host had been up.
    e.dmesg_amdgpu_tail = amdgpu_log_hits(&last_lines(&out, DMESG_LINES_SCANNED));
}

/// The last `n` lines of `text`, as `journalctl -n` would have returned them.
///
/// Kept whole rather than streamed: the kernel ring buffer is bounded by the
/// kernel at a megabyte or so, and [`run`] has already read all of it into a
/// `String` by the time this is reached.
fn last_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rocm diagnose` reads the device masks from what this probe captured,
    /// so a mask variable it does not track could never count.
    #[test]
    fn every_device_mask_variable_is_captured() {
        for name in crate::DEVICE_VISIBILITY_VARIABLES {
            assert!(TRACKED_ENV_VARS.contains(&name), "{name}");
        }
    }

    /// A Linux host with an AMD GPU, so `compute_status` turns on the probe
    /// failures alone.
    fn linux_host_with_a_gpu() -> Examination {
        Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: true,
            ..Examination::default()
        }
    }

    /// The two unified-memory parameters are lifted out of the cmdline the way
    /// `iommu=` is, in the units the kernel documents for each, and both
    /// spellings of the TTM one are read.
    #[test]
    fn the_unified_memory_kernel_parameters_are_read_in_their_own_units() {
        let cmdline = "BOOT_IMAGE=/vmlinuz root=UUID=1234 amdgpu.gttsize=98304 \
                       ttm.pages_limit=25165824 quiet splash";
        assert_eq!(parse_gttsize_mib(cmdline), Some(98_304));
        assert_eq!(parse_ttm_pages_limit(cmdline), Some(25_165_824));

        // The out-of-tree `amdgpu-dkms` driver ships TTM as `amdttm`, and a
        // host that set it under that name has set it.
        assert_eq!(
            parse_ttm_pages_limit("amdttm.pages_limit=16777216"),
            Some(16_777_216)
        );

        // Nothing set, a value that is not a number, and a bare key with no
        // value all read as absent rather than as zero: zero is a real
        // (catastrophic) setting and must not be invented.
        for absent in [
            "quiet splash",
            "amdgpu.gttsize=huge ttm.pages_limit=",
            "amdgpu.gttsize ttm.pages_limit",
        ] {
            assert_eq!(parse_gttsize_mib(absent), None, "{absent:?}");
            assert_eq!(parse_ttm_pages_limit(absent), None, "{absent:?}");
        }
        // A parameter that merely ends with the key's name is a different
        // parameter.
        assert_eq!(parse_gttsize_mib("notamdgpu.gttsize=4096"), None);
    }

    /// `amdgpu.gttsize=-1` is the kernel's own "auto" and must read as no cap.
    ///
    /// `amdgpu.gttsize` is the one signed parameter of the two (`int`, default
    /// `-1`; see `parse_gttsize_mib`), so a host making the default explicit
    /// writes a token the unsigned parse rejects. `None` is the right answer
    /// and this pins it against the two wrong ones a well-meaning fix would
    /// reach for.
    ///
    /// The expectations are literals rather than anything derived from the
    /// parser, so the test still discriminates if the parser changes: a widening
    /// to `i64 as u64` would hand back `18446744073709551615` for `-1`, and a
    /// sign-stripping `trim_start_matches('-')` would hand back `1` -- a
    /// one-MiB aperture, which the check would report as a catastrophic cap on
    /// a host that set nothing at all.
    #[test]
    fn an_explicit_auto_gttsize_reads_the_same_as_an_unset_one() {
        for auto in [
            "BOOT_IMAGE=/vmlinuz amdgpu.gttsize=-1 quiet",
            "amdgpu.gttsize=-1",
            "amdgpu.gttsize=-4096",
        ] {
            assert_eq!(parse_gttsize_mib(auto), None, "{auto:?}");
        }
        // And the sign is the whole of the difference: the same digits without
        // it are a real cap.
        assert_eq!(parse_gttsize_mib("amdgpu.gttsize=4096"), Some(4096));
    }

    /// The kernel-log read has three outcomes, and only the unreadable one
    /// raises the flag.
    ///
    /// The pair that matters is the last two: both leave `dmesg_amdgpu_tail`
    /// empty, and `kernel_log_unreadable` is the only thing that tells a
    /// reader whether the window was scanned. Without it,
    /// `check_25_apu_unified_memory` tells a host with
    /// `kernel.dmesg_restrict=1` -- the Debian/Ubuntu/Fedora default for an
    /// unprivileged user -- that its recent log holds no SVM failure.
    ///
    /// Also pinned: `dmesg` is not run at all when `journalctl` answered, so a
    /// working host does not pay for a second subprocess.
    #[test]
    fn only_a_kernel_log_that_could_not_be_read_raises_the_flag() {
        let svm = "amdgpu: SVM mapping failed, exceeds resident system memory limit";

        // journalctl answered: its text is used and dmesg never runs.
        let mut read = linux_host_with_a_gpu();
        let mut dmesg_ran = false;
        record_kernel_log(&mut read, (true, format!("{svm}\n")), || {
            dmesg_ran = true;
            (true, String::new())
        });
        assert!(!dmesg_ran, "journalctl answered; dmesg must not be asked");
        assert_eq!(read.dmesg_amdgpu_tail, vec![svm.to_owned()]);
        assert!(!read.kernel_log_unreadable);
        assert!(read.probe_failures.is_empty(), "{:?}", read.probe_failures);

        // journalctl silent, dmesg answered with an empty log: read, and clean.
        let mut clean = linux_host_with_a_gpu();
        record_kernel_log(&mut clean, (false, String::new()), || (true, String::new()));
        assert!(clean.dmesg_amdgpu_tail.is_empty());
        assert!(
            !clean.kernel_log_unreadable,
            "a log that was read and held nothing was read"
        );
        assert!(
            clean.probe_failures.is_empty(),
            "a log that was read and held nothing is a healthy host, not a degraded one: {:?}",
            clean.probe_failures
        );

        // Neither would answer: the same empty tail, and the flag that says so.
        let mut restricted = linux_host_with_a_gpu();
        record_kernel_log(&mut restricted, (false, String::new()), || {
            (false, String::new())
        });
        assert!(restricted.dmesg_amdgpu_tail.is_empty());
        assert!(
            restricted.kernel_log_unreadable,
            "an unreadable kernel log must say so, or it reads as a clean one"
        );
    }

    /// A log nobody could read must not re-grade the host to `degraded`.
    ///
    /// `probe_dmesg_amdgpu` runs on every Linux host, discrete GPUs and
    /// containers included, while only `check_25_apu_unified_memory` reads
    /// what it found. `compute_status` turns *any* `probe_failures` entry into
    /// `degraded`, so recording the unreadable log there re-graded hosts this
    /// check does not speak for -- including, measurably, a default Docker
    /// container with a GPU, which is refused the kernel log even as root
    /// because `CAP_SYSLOG` is dropped and no `journalctl` is installed.
    ///
    /// `docs/host-probing.md` declined a `probe_failures` entry for `uname` on
    /// exactly this reasoning. The status literal is spelled out rather than
    /// taken from `compute_status`, so this cannot pass by agreeing with
    /// whatever the code now returns.
    #[test]
    fn an_unreadable_kernel_log_does_not_degrade_the_host() {
        let mut host = linux_host_with_a_gpu();
        assert_eq!(host.compute_status(), "ok", "baseline");

        record_kernel_log(&mut host, (false, String::new()), || (false, String::new()));

        assert!(host.kernel_log_unreadable);
        assert!(
            host.probe_failures.is_empty(),
            "the unreadable log must not become a probe failure: {:?}",
            host.probe_failures
        );
        assert_eq!(
            host.compute_status(),
            "ok",
            "a host whose kernel log is restricted is not a degraded host"
        );
    }

    /// The advice must work for the container, which is already root.
    ///
    /// Raising privilege is the fix on a `kernel.dmesg_restrict=1` host and is
    /// no fix at all inside a container, where the process commonly already
    /// runs as root and is refused anyway. Telling that user to re-run with
    /// `sudo` sends them after a permission they hold, so the text has to name
    /// both ways in. The phrases are literals: built from the constant, this
    /// would pass for any wording of it, including one that only says `sudo`.
    #[test]
    fn the_unreadable_log_advice_covers_the_container_as_well_as_sudo() {
        assert!(
            KERNEL_LOG_UNREADABLE.contains("sudo"),
            "{KERNEL_LOG_UNREADABLE}"
        );
        assert!(
            KERNEL_LOG_UNREADABLE.contains("container"),
            "the container case is the one sudo cannot answer: {KERNEL_LOG_UNREADABLE}"
        );
        assert!(
            KERNEL_LOG_UNREADABLE.contains("run `dmesg` on the host"),
            "and it must say what to do there instead: {KERNEL_LOG_UNREADABLE}"
        );
    }

    /// The `dmesg` fallback reads the same window `journalctl` was asked for.
    ///
    /// `journalctl -k -n 400` is bounded by its own argument; `dmesg` has no
    /// portable equivalent and was read whole. The check that consumes this
    /// prints the window as a figure -- "the last 400 lines" -- so on the
    /// `dmesg` path that sentence described a window nobody had chosen. It is
    /// the common path, not an exotic one: `kernel.dmesg_restrict=1` is the
    /// Debian/Ubuntu/Fedora default, so a sudo run lands here.
    ///
    /// Driven past the bound in both directions, and with the amdgpu lines laid
    /// out so that a missing bound shows up as a *different* answer rather than
    /// a larger one: the old line sits before the cut, the recent one after.
    #[test]
    fn the_dmesg_fallback_scans_the_same_window_journalctl_was_asked_for() {
        let old = "amdgpu: SVM mapping failed, exceeds resident system memory limit (old boot)";
        let recent = "amdgpu: amdgpu_device_init completed";

        // 600 lines: the amdgpu line at the top is 599 lines back, well outside
        // the 400-line window, and the one at the bottom is inside it.
        let mut filler: Vec<String> = Vec::new();
        filler.push(old.to_owned());
        for n in 0..598 {
            filler.push(format!(
                "[{n}.0] kvm_amd: SVM: LBR virtualization supported"
            ));
        }
        filler.push(recent.to_owned());
        let log = filler.join("\n");
        assert_eq!(log.lines().count(), 600);

        let mut host = linux_host_with_a_gpu();
        record_kernel_log(&mut host, (false, String::new()), || (true, log));
        assert_eq!(
            host.dmesg_amdgpu_tail,
            vec![recent.to_owned()],
            "only the last {DMESG_LINES_SCANNED} lines are the window, so the line 599 back is \
             outside it"
        );
        assert!(!host.kernel_log_unreadable);

        // And a log shorter than the window is not truncated, nor padded.
        let mut short = linux_host_with_a_gpu();
        record_kernel_log(&mut short, (false, String::new()), || {
            (true, format!("{old}\n{recent}\n"))
        });
        assert_eq!(
            short.dmesg_amdgpu_tail,
            vec![old.to_owned(), recent.to_owned()],
            "a log inside the window keeps every line of it"
        );
    }

    /// `journalctl` exiting 0 with no log in it is not an answer.
    ///
    /// On a host with no system journal -- or an unprivileged user who can
    /// open only their own -- `journalctl -k` exits **0** and prints
    /// `-- No entries --`. Taking the zero exit as an answer skipped `dmesg`,
    /// the reader that would have answered, and reported a window that was
    /// never read as a window that was read and found clean.
    #[test]
    fn journalctl_reporting_no_entries_falls_through_to_dmesg() {
        let svm = "amdgpu: SVM mapping failed, exceeds resident system memory limit";

        // dmesg has the log journalctl could not show.
        let mut host = linux_host_with_a_gpu();
        let mut dmesg_ran = false;
        record_kernel_log(&mut host, (true, "-- No entries --\n".to_owned()), || {
            dmesg_ran = true;
            (true, format!("{svm}\n"))
        });
        assert!(
            dmesg_ran,
            "a journalctl with no entries must not end the read"
        );
        assert_eq!(host.dmesg_amdgpu_tail, vec![svm.to_owned()]);
        assert!(!host.kernel_log_unreadable);

        // And when dmesg is refused too, that is the unreadable case -- not a
        // clean one, which is what the old zero-exit shortcut reported.
        let mut refused = linux_host_with_a_gpu();
        record_kernel_log(
            &mut refused,
            (true, "-- No entries --\n".to_owned()),
            || (false, String::new()),
        );
        assert!(
            refused.kernel_log_unreadable,
            "no journal and no dmesg means nothing was scanned"
        );

        // A real line sitting beside journald's own notice is still an answer.
        let mut mixed = linux_host_with_a_gpu();
        let mut asked = false;
        record_kernel_log(
            &mut mixed,
            (true, format!("-- Boot 0d9 --\n{svm}\n")),
            || {
                asked = true;
                (true, String::new())
            },
        );
        assert!(!asked, "journalctl answered; dmesg must not be asked");
        assert_eq!(mixed.dmesg_amdgpu_tail, vec![svm.to_owned()]);
    }

    /// A `journalctl` that did not succeed is not an answer, whatever it printed.
    ///
    /// The success flag is what separates a refused read from a read, so a
    /// failing `journalctl` that still wrote a line (a partial read before the
    /// failure) must leave the decision to `dmesg` rather than be taken as the log.
    #[test]
    fn a_journalctl_that_failed_is_not_an_answer_whatever_it_printed() {
        let svm = "amdgpu: SVM mapping failed, exceeds resident system memory limit";

        let mut host = linux_host_with_a_gpu();
        let mut asked = false;
        record_kernel_log(&mut host, (false, format!("{svm}\n")), || {
            asked = true;
            (true, String::new())
        });

        assert!(asked, "a failed journalctl must fall through to dmesg");
        assert!(
            host.dmesg_amdgpu_tail.is_empty(),
            "{:?}",
            host.dmesg_amdgpu_tail
        );
        assert!(!host.kernel_log_unreadable);
    }

    /// A parameter written twice resolves to its **last** value, as the kernel
    /// resolves it.
    ///
    /// `parse_args` (`kernel/params.c`) calls the parameter's own setter on
    /// every matching token, and the standard setters write straight through to
    /// its storage, so the later assignment is the one in force. The untidied
    /// GRUB configuration the two-spellings tie-break below already allows for
    /// is how one command line ends up carrying the same key twice, and keeping
    /// the first would size `check_25_apu_unified_memory`'s advice against a
    /// figure the kernel itself discarded -- no error, just a wrong number.
    ///
    /// Every expectation is a literal, and the later value is the *smaller* one
    /// wherever two compete, so neither a first-wins nor a largest-wins reading
    /// can pass.
    #[test]
    fn a_repeated_kernel_parameter_resolves_to_its_last_value() {
        assert_eq!(
            parse_gttsize_mib("ro amdgpu.gttsize=65536 quiet amdgpu.gttsize=8192"),
            Some(8192),
            "the later gttsize is the one the kernel kept"
        );
        assert_eq!(
            parse_ttm_pages_limit("amdttm.pages_limit=2097152 amdttm.pages_limit=524288"),
            Some(524_288),
            "the later pages_limit is the one the kernel kept"
        );
        // Three, so a reading that merely swapped first for second fails too.
        assert_eq!(
            parse_ttm_pages_limit("ttm.pages_limit=16 ttm.pages_limit=8 ttm.pages_limit=4"),
            Some(4),
            "the last of three, not the second"
        );

        // `-1` is a value `kstrtoint` *accepts*, so a later one puts the
        // aperture back to auto. An unsigned parse would skip it as unreadable
        // and report a cap the kernel had already discarded.
        assert_eq!(
            parse_gttsize_mib("amdgpu.gttsize=4096 amdgpu.gttsize=-1"),
            None,
            "a later explicit auto wins over an earlier cap"
        );
        // A later token the setter *rejects* leaves the earlier value standing:
        // `kstrtoul` writes nothing when it fails.
        assert_eq!(
            parse_ttm_pages_limit("ttm.pages_limit=1048576 ttm.pages_limit=huge"),
            Some(1_048_576),
            "an unreadable later token clears nothing"
        );

        // The two tie-breaks are independent, and this pins both at once: the
        // winning spelling is still the first one even though the other is
        // written last, and within the winner the later value still wins.
        // Reading this command line purely last-token-first would answer
        // 2097152, and purely first-token-first would answer 1048576.
        assert_eq!(
            parse_ttm_pages_limit(
                "ttm.pages_limit=1048576 ttm.pages_limit=262144 amdttm.pages_limit=2097152"
            ),
            Some(262_144),
            "the first spelling wins, and its own last value wins within it"
        );
    }

    /// With both TTM spellings on one command line, the first spelling wins.
    ///
    /// A real state after moving between an in-tree driver and `amdgpu-dkms`
    /// without tidying GRUB. Which module is actually loaded decides which
    /// parameter is in effect, and this function is handed a string that cannot
    /// say -- so the behaviour is *chosen* rather than left to fall out of the
    /// iteration order, and pinned here in both orders so a refactor that
    /// reversed it would fail rather than silently change which figure the
    /// advice is sized against.
    ///
    /// Distinct literals in each position, so a reversal cannot pass: were the
    /// two values equal, every ordering would agree.
    #[test]
    fn the_first_ttm_spelling_on_the_command_line_wins() {
        assert_eq!(
            parse_ttm_pages_limit("ro ttm.pages_limit=1048576 amdttm.pages_limit=2097152 quiet"),
            Some(1_048_576),
            "ttm first: ttm's value"
        );
        assert_eq!(
            parse_ttm_pages_limit("ro amdttm.pages_limit=2097152 ttm.pages_limit=1048576 quiet"),
            Some(2_097_152),
            "amdttm first: amdttm's value"
        );
    }

    /// The amdkfd SVM failure reaches `dmesg_amdgpu_tail`, as the real kernel
    /// prints it, while the AMD-V boot lines that also say "SVM" do not.
    #[test]
    fn an_svm_mapping_failure_is_kept_and_the_virtualisation_lines_are_not() {
        // Verbatim shapes: `kvm_amd`'s are what an AMD host prints at boot, and
        // the amdgpu one carries the `amdgpu: ` prefix `amdgpu.h`'s `pr_fmt`
        // puts on every `pr_*` line the amdkfd sources emit.
        let log = "\
[    3.100000] kvm_amd: SVM: Virtual VMLOAD VMSAVE supported
[    3.100001] kvm_amd: SVM: LBR virtualization supported
[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit
[ 1234.567891] amdgpu: User Buffer Address: 0x7a117c0dc000 already allocated by SVM
[ 1234.600000] systemd[1]: Started something unrelated.
";
        let hits = amdgpu_log_hits(log);
        assert_eq!(
            hits,
            vec![
                "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                    .to_owned(),
                "[ 1234.567891] amdgpu: User Buffer Address: 0x7a117c0dc000 already allocated by SVM"
                    .to_owned(),
            ],
            "the kfd SVM lines must be kept and the kvm_amd ones dropped"
        );
    }

    /// Only the newest [`DMESG_HITS_KEPT`] lines survive, which is why the
    /// finding that reads them has to say the window is recent rather than
    /// claiming the machine never failed.
    #[test]
    fn the_kept_tail_is_bounded_and_keeps_the_newest_lines() {
        use std::fmt::Write as _;
        let mut log = String::new();
        for n in 0..DMESG_HITS_KEPT + 5 {
            let _ = writeln!(
                log,
                "[{n}.0] amdgpu: SVM mapping failed, exceeds resident system memory limit #{n}"
            );
        }
        let hits = amdgpu_log_hits(&log);
        assert_eq!(hits.len(), DMESG_HITS_KEPT);
        assert!(
            hits[0].ends_with("#5"),
            "the oldest five must have been dropped, not the newest: {:?}",
            hits[0]
        );
    }

    /// An SVM failure survives a later burst of unrelated amdgpu chatter.
    ///
    /// A GPU reset or a firmware load prints `ring` and `psp` lines by the
    /// dozen. Against one newest-wins list those would evict an older
    /// `SVM mapping failed`, and `check_25_apu_unified_memory` would then tell
    /// a user whose kernel log holds a real failure that the recent log holds
    /// none -- the one answer this evidence must never give wrongly. The
    /// reserved bucket in [`amdgpu_log_hits`] is what prevents it.
    #[test]
    fn an_svm_failure_survives_a_later_flood_of_unrelated_amdgpu_lines() {
        use std::fmt::Write as _;

        // Oldest line in the log, and the only one that matters.
        let svm = "[ 100.0] amdgpu: SVM mapping failed, exceeds resident system memory limit";
        let mut log = format!("{svm}\n");
        // Comfortably more than the whole budget, all of them newer, all of
        // them matching `INTERESTING_DMESG_PHRASES` for a different reason.
        let flood = DMESG_HITS_KEPT + 5;
        for n in 0..flood {
            let _ = writeln!(log, "[ 2{n:02}.0] amdgpu: ring gfx_0.0.0 test failed #{n}");
            let _ = writeln!(log, "[ 3{n:02}.0] amdgpu: psp command failed #{n}");
        }

        let hits = amdgpu_log_hits(&log);
        assert!(
            hits.len() <= DMESG_HITS_KEPT,
            "the reserved bucket must not raise the overall cap: {}",
            hits.len()
        );
        assert!(
            hits.iter().any(|line| line == svm),
            "the SVM line must outrank {flood} newer ring/psp lines, or a real failure goes \
             unseen: {hits:#?}"
        );
        // It is the only SVM line, so it keeps exactly one slot and the rest of
        // the window is still spent on the newest of everything else.
        assert_eq!(
            hits.len(),
            DMESG_HITS_KEPT,
            "the remaining budget must still be filled: {hits:#?}"
        );
        assert_eq!(
            hits[0], svm,
            "chronological order must survive the split, oldest first: {hits:#?}"
        );
        assert!(
            hits.last().is_some_and(|line| line.contains("psp")),
            "the newest unrelated line must still be kept: {hits:#?}"
        );
        // And the predicate the check reads with agrees with the bucket that
        // saved the line.
        assert!(is_svm_log_line(svm));
        assert!(!is_svm_log_line(
            "[ 200.0] amdgpu: ring gfx_0.0.0 test failed #0"
        ));
    }

    /// The message and the state it describes, asserted together: an
    /// unreadable os-release names its line in `probe_failures`, leaves the
    /// distro unreported, and makes the examination `degraded` — and a readable
    /// one reports the distro with no failure recorded and stays `ok`.
    #[test]
    fn an_unreadable_os_release_names_its_line_instead_of_a_distro() {
        let mut e = linux_host_with_a_gpu();
        record_distro(
            &mut e,
            &crate::hardware_root::OsRelease::found(
                "ID=ubuntu\nVERSION_ID=\"24.04\"\nexport ID=debian\n",
            ),
        );
        assert_eq!(
            e.probe_failures,
            vec![
                "/etc/os-release line 3 is not a plain assignment: \"export ID=debian\"; \
                 the distro is not reported."
                    .to_owned()
            ]
        );
        assert_eq!((e.distro_id.as_str(), e.distro_version.as_str()), ("", ""));
        assert_eq!(e.compute_status(), "degraded");

        let mut e = linux_host_with_a_gpu();
        record_distro(
            &mut e,
            &crate::hardware_root::OsRelease::found("ID='ubuntu'\nVERSION_ID='24.04' # LTS\n"),
        );
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
        assert_eq!(
            (e.distro_id.as_str(), e.distro_version.as_str()),
            ("ubuntu", "24.04")
        );
        assert_eq!(e.compute_status(), "ok");

        // No file at all is not a failure: there is nothing to fix.
        let mut e = Examination::default();
        record_distro(&mut e, &crate::hardware_root::OsRelease::Absent);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    /// `ID_LIKE` is parsed into `distro_id_like` for
    /// `repo_pkg_family`/`openmpi::resolve_package_manager`'s fallback
    /// matching, same as `ID`/`VERSION_ID`, and round-trips through JSON the
    /// same way so `rocm remote doctor` gets it from a deserialized remote
    /// `examine --json` output too.
    #[test]
    fn id_like_is_parsed_into_distro_id_like() {
        let mut e = linux_host_with_a_gpu();
        record_distro(
            &mut e,
            &crate::hardware_root::OsRelease::found(
                "ID=amzn\nID_LIKE=\"fedora\"\nVERSION_ID=\"2023\"\n",
            ),
        );
        assert_eq!(e.distro_id_like, "fedora");
    }

    /// A file that exists but could not be read is reported as itself — not
    /// folded into an empty, unreported distro the way `Absent` is, and not
    /// pointing at the wrong candidate when the fallback was the one that
    /// failed.
    #[test]
    fn an_unreadable_file_names_itself_instead_of_a_distro() {
        let mut e = linux_host_with_a_gpu();
        record_distro(
            &mut e,
            &crate::hardware_root::OsRelease::Unreadable {
                path: "/usr/lib/os-release",
                error: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"),
            },
        );
        assert_eq!(
            e.probe_failures,
            vec![
                "/usr/lib/os-release could not be read: denied; the distro is not reported."
                    .to_owned()
            ]
        );
        assert_eq!((e.distro_id.as_str(), e.distro_version.as_str()), ("", ""));
        assert_eq!(e.compute_status(), "degraded");
    }

    /// The same malformed line as
    /// [`an_unreadable_os_release_names_its_line_instead_of_a_distro`], but
    /// read through the fallback path: `probe_failures` must name
    /// `/usr/lib/os-release`, not `/etc/os-release`. That test only exercises
    /// [`crate::hardware_root::OsRelease::found`], which hardcodes
    /// `/etc/os-release`, so a regression that hardcoded the path back into
    /// `record_distro`'s message would still pass it.
    #[test]
    fn a_fallback_reads_malformed_line_names_the_fallback_path_in_probe_failures() {
        let mut e = linux_host_with_a_gpu();
        record_distro(
            &mut e,
            &crate::hardware_root::OsRelease::Found {
                path: "/usr/lib/os-release",
                text: "ID=ubuntu\nVERSION_ID=\"24.04\"\nexport ID=debian\n".to_owned(),
            },
        );
        assert_eq!(
            e.probe_failures,
            vec![
                "/usr/lib/os-release line 3 is not a plain assignment: \"export ID=debian\"; \
                 the distro is not reported."
                    .to_owned()
            ]
        );
        assert_eq!((e.distro_id.as_str(), e.distro_version.as_str()), ("", ""));
        assert_eq!(e.compute_status(), "degraded");
    }

    #[test]
    fn an_unmeasurable_shared_memory_allowance_leaves_a_trace() {
        // The distinction the fields exist to preserve, tested at the layer that
        // can erase it. The catalog already refuses to report a shortage it
        // could not measure; this is the other half. Without a record here, an
        // examination that failed to measure is indistinguishable from one that
        // measured a healthy machine, and a reader cannot tell which.
        // A machine the CLI supports and has found a GPU on, so `compute_status`
        // reaches the probe-failure branch instead of short-circuiting on a
        // platform or hardware verdict first.
        let mut e = Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: true,
            ..Examination::default()
        };
        probe_shared_memory_at(&mut e, "/nonexistent-shm-for-this-test");

        assert_eq!(
            e.shm_total_bytes, None,
            "an unreadable path must not invent a measurement"
        );
        assert!(
            e.probe_failures.iter().any(|f| f.contains("shared-memory")),
            "the failure has to be recorded, not swallowed: {:?}",
            e.probe_failures
        );
        // `probe_failures` is what degrades the overall verdict, so the trace is
        // load-bearing rather than decorative.
        assert_eq!(
            e.compute_status(),
            "degraded",
            "a probe that could not run must not leave the machine looking clean"
        );
    }

    #[test]
    fn iommu_param_parsed_from_cmdline() {
        assert_eq!(
            parse_iommu_param("BOOT_IMAGE=/vmlinuz iommu=pt amd_iommu=on quiet"),
            Some("pt".to_owned())
        );
        assert_eq!(parse_iommu_param("BOOT_IMAGE=/vmlinuz quiet"), None);
    }

    #[test]
    fn os_version_carries_a_version_not_the_os_name() {
        // This field used to hold `std::env::consts::OS`, so it repeated
        // `os_family` and told a reader of the report nothing.
        let mut e = Examination::default();
        probe_os(&mut e);

        // Holds on every platform: a real version on the supported ones, and
        // empty on the rest -- neither of which is the OS name.
        assert_ne!(
            e.os_version,
            std::env::consts::OS,
            "os_version must not merely repeat the OS name"
        );

        if runtime_is_linux() || runtime_is_windows() {
            assert!(
                !e.os_version.is_empty(),
                "a supported host must report an OS version"
            );
            assert_ne!(e.os_version, e.os_family);
        } else {
            // Blank by choice on a host the CLI does not support, rather than
            // a guess the diagnosis catalog would then reason over.
            assert!(
                e.os_version.is_empty(),
                "unsupported hosts report no version, got {:?}",
                e.os_version
            );
        }
    }

    /// Both `/etc/os-release` reads `rocm examine` makes — the distro fields
    /// and the distro name — answer from a simulated host root, and through the
    /// shared parser: a planted file naming a distro no runner has reads as
    /// that distro, as `sh` reads it. A read that bypassed the root would
    /// report the runner's distro. One that bypassed the parser would read the
    /// file as the old per-reader parsers did: the distro fields with their
    /// single quotes kept, and the name from the first of two `PRETTY_NAME`s
    /// rather than the last, which is the one `sh` assigns.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn os_release_reads_follow_the_simulated_host_root() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-os-release-root-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(root.join("etc")).expect("create planted /etc");
        std::fs::write(
            root.join("etc/os-release"),
            "ID='planted'\nVERSION_ID='0.1'\nPRETTY_NAME='Stale 0.0'\nPRETTY_NAME='Planted 0.1'\n",
        )
        .expect("write planted os-release");

        let (examined, name) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let mut examined = Examination::default();
            probe_os(&mut examined);
            (examined, crate::host_gpu::detect_distro_name())
        };
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(
            (
                examined.distro_id.as_str(),
                examined.distro_version.as_str()
            ),
            ("planted", "0.1")
        );
        assert_eq!(name.as_deref(), Some("Planted 0.1"));
    }

    /// `os-release(5)` falls back to `/usr/lib/os-release` when `/etc/os-release`
    /// is absent. Both `rocm examine` reads must still answer from a host that
    /// ships only the fallback path — a probe that stopped after the first
    /// candidate would read as an unknown distro instead.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn os_release_reads_fall_back_to_usr_lib_when_etc_is_absent() {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-os-release-fallback-root-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(root.join("usr/lib")).expect("create planted /usr/lib");
        std::fs::write(
            root.join("usr/lib/os-release"),
            "ID='fallback'\nVERSION_ID='1.2'\nPRETTY_NAME='Fallback 1.2'\n",
        )
        .expect("write planted os-release");

        let (examined, name) = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            let mut examined = Examination::default();
            probe_os(&mut examined);
            (examined, crate::host_gpu::detect_distro_name())
        };
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(
            (
                examined.distro_id.as_str(),
                examined.distro_version.as_str()
            ),
            ("fallback", "1.2")
        );
        assert_eq!(name.as_deref(), Some("Fallback 1.2"));
    }

    /// Plant `files` (path under the root, body) in a fresh directory and run
    /// `read` with it as the simulated host root.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    fn with_planted_host_root<T>(files: &[(&str, &str)], read: impl FnOnce() -> T) -> T {
        use crate::hardware_root::TEST_HOST_ROOT_ENV;
        use crate::test_env::RestoredEnvVar;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-cpu-root-{}",
            crate::test_support::unique_suffix()
        ));
        for (relative, body) in files {
            let path = root.join(relative.trim_start_matches('/'));
            std::fs::create_dir_all(path.parent().expect("planted path has a parent"))
                .expect("create planted directory");
            std::fs::write(path, body).expect("write planted file");
        }
        let result = {
            let _guard = crate::hardware_root::HOST_ROOT_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _root = RestoredEnvVar::set(TEST_HOST_ROOT_ENV, &root);
            read()
        };
        std::fs::remove_dir_all(&root).ok();
        result
    }

    /// CPU-model pair of docs/host-probing.md, native Linux. Both reads take
    /// `/proc/cpuinfo` from the simulated host root, so a planted CPU no runner
    /// has is what each reports, and both report the model with its whitespace
    /// collapsed (the examination used to keep the runs of spaces).
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn cpu_reads_follow_the_simulated_host_root() {
        let (summary, examined) = with_planted_host_root(
            &[(
                "proc/cpuinfo",
                "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: Planted  CPU 9000   Processor\n",
            )],
            || {
                let mut examined = Examination::default();
                probe_cpu_linux(&mut examined);
                (crate::host_gpu::detect_cpu_model(), examined)
            },
        );
        assert_eq!(summary.as_deref(), Some("Planted CPU 9000 Processor"));
        assert_eq!(examined.cpu_model, "Planted CPU 9000 Processor");
        assert_eq!(examined.cpu_vendor, "amd");
    }

    /// The three fields the APU unified-memory check reads are wired onto the
    /// examination by `probe_os`, from a simulated host root.
    ///
    /// The parsers below are driven directly by their own unit tests, and the
    /// catalog entry is driven from a hand-built `Examination` -- so between
    /// them sat three one-line assignments that nothing executed. A field left
    /// unassigned, or filled from the wrong parser, reads as "the host sets
    /// neither parameter", which is a state the check has an answer for: it
    /// would score and advise rather than fail. The os-release and CPU-model
    /// probes beside this one are covered end to end for the same reason.
    ///
    /// All three come off the re-rooted `/proc`, so planted values no runner
    /// has are what must come back: the runner's own `/proc/cmdline` carries
    /// neither parameter, and its `MemTotal` is not this one.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn the_apu_memory_parameters_are_wired_onto_the_examination_by_probe_os() {
        let examined = with_planted_host_root(
            &[
                (
                    "proc/cmdline",
                    "BOOT_IMAGE=/vmlinuz root=/dev/sda1 amdgpu.gttsize=4321 \
                     ttm.pages_limit=1234567\n",
                ),
                // 134217728 kB is exactly 128 GiB, so the assertion is a
                // literal rather than the parser's own arithmetic repeated.
                (
                    "proc/meminfo",
                    "MemTotal:       134217728 kB\nMemFree:              1 kB\n",
                ),
            ],
            || {
                let mut examined = Examination::default();
                probe_os(&mut examined);
                examined
            },
        );

        assert_eq!(examined.amdgpu_gttsize_mib, Some(4321));
        assert_eq!(examined.ttm_pages_limit, Some(1_234_567));
        assert_eq!(examined.system_ram_gib, Some(128.0));
    }

    /// CPU-model pair, WSL: the summary and the examination read the CPU
    /// through one reader, as they do on native Linux. The WSL branch of
    /// `probe_with_interpreter` used to return before `probe_cpu_linux`, so
    /// `cpu_model` was empty and `cpu_vendor` `unknown` on every WSL host while
    /// the summary showed the CPU. Each row plants a `/dev/dxg`, so the host
    /// reads as WSL, and a `/proc/cpuinfo` (or none), and states what the
    /// summary and both examination fields must give. Rows 1 and 2 (a vendor
    /// line, only a `Hardware` line) are the ones that prove the WSL branch
    /// reaches the reader: they fail without the call. Row 3 (no file) holds
    /// with or without it, since the reader's answer for no file equals the
    /// examination's defaults; it only guards against the call adding a
    /// `probe_failures` entry for a missing file. The reader's own cases are
    /// pinned for native Linux by `cpu_reads_follow_the_simulated_host_root`
    /// and `os_facts.rs`.
    #[cfg(all(feature = "e2e-test-hooks", target_os = "linux"))]
    #[test]
    fn on_wsl_the_examination_reads_the_same_cpu_as_the_summary() {
        let cases: [(&str, Option<&str>, Option<&str>, &str); 3] = [
            (
                "a vendor line and a model name",
                Some(
                    "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: Planted  WSL   CPU\n",
                ),
                Some("Planted WSL CPU"),
                "amd",
            ),
            (
                "only a Hardware line",
                Some("processor\t: 0\nBogoMIPS\t: 38.40\nHardware\t: BCM2835\n"),
                Some("BCM2835"),
                "unknown",
            ),
            ("no cpuinfo at all", None, None, "unknown"),
        ];
        for (name, cpuinfo, model, vendor) in cases {
            let mut files = vec![("dev/dxg", "")];
            files.extend(cpuinfo.map(|body| ("proc/cpuinfo", body)));
            let (summary, examined) = with_planted_host_root(&files, || {
                (
                    crate::host_gpu::detect_cpu_model(),
                    Examination::probe(crate::examine::FrameworkProbe::Skip),
                )
            });
            assert!(examined.is_wsl, "{name}: the planted /dev/dxg reads as WSL");
            assert_eq!(summary.as_deref(), model, "{name}: summary");
            assert_eq!(examined.cpu_model, model.unwrap_or(""), "{name}: cpu_model");
            assert_eq!(examined.cpu_vendor, vendor, "{name}: cpu_vendor");
            assert!(
                !examined
                    .probe_failures
                    .iter()
                    .any(|failure| failure.to_lowercase().contains("cpu")),
                "{name}: an unreadable CPU is not a probe failure on Linux: {:?}",
                examined.probe_failures
            );
        }
    }

    /// `probe_cpu_windows` runs the system inventory's query and nothing else:
    /// off Windows there is no PowerShell for the real runner, so the read finds
    /// no CPU and the entry says which query that was, and the injected-query
    /// form given a CPU row fills the fields the same way. Replacing the runner
    /// `probe_cpu_windows` passes, or the failure entry, fails this test. On
    /// Windows the runner is live, so it is skipped there.
    #[cfg(not(windows))]
    #[test]
    fn probe_cpu_windows_runs_the_inventory_query_and_reports_no_cpu_without_one() {
        let mut examined = Examination::default();
        probe_cpu_windows(&mut examined);
        assert_eq!(
            (examined.cpu_model.as_str(), examined.cpu_vendor.as_str()),
            ("", "unknown")
        );
        assert_eq!(examined.probe_failures, [WINDOWS_CPU_NOT_FOUND]);

        let mut with_cpu = Examination::default();
        probe_cpu_windows_with(&mut with_cpu, |_, _| {
            Some("CPU\tIntel(R) Core(TM) i5-12400\nRAM\t17179869184\n".to_owned())
        });
        assert_eq!(
            (with_cpu.cpu_model.as_str(), with_cpu.cpu_vendor.as_str()),
            ("Intel(R) Core(TM) i5-12400", "intel")
        );
        assert!(with_cpu.probe_failures.is_empty());
    }

    // The kernel-release read, the second pair of `docs/host-probing.md`
    // ("Kernel version"). It used to be two readers: `detect_kernel_version` in
    // the summary stack (1.5 s, strict UTF-8, `None` on any failure or non-zero
    // exit) and `probe_os` here (5 s, lossy, exit code ignored, empty on
    // failure). `probe_os` now calls `detect_kernel_version`, so these tests pin
    // the one reader's behaviour through both entry points: a release is read
    // as printed, a non-zero exit, output that is not UTF-8, a silent `uname`
    // and one that never answers read as nothing, an answer within the 5 s
    // limit is read, and a failed read leaves no `probe_failures` entry. Each
    // case plants a fake `uname` first on `PATH` and asks both entry points in
    // a child copy of this test binary, because the lookup of `uname` follows
    // the process's own `PATH`, which a test thread cannot change without
    // disturbing every other test. The child's entry point,
    // [`kernel_pair_child_reports_both_answers`], does nothing in a normal run.
    // Linux only, because `probe_os` reads `uname -r` only when
    // `runtime_is_linux()`, and the fake is a shell script; other Unix hosts are
    // not supported platforms.

    #[cfg(target_os = "linux")]
    mod kernel_pair {
        use super::*;
        use std::process::Command;
        use std::time::Instant;

        const CHILD_ENV: &str = "ROCM_CORE_TEST_KERNEL_PAIR";
        const ANSWER_PREFIX: &str = "kernel-pair-answers:";

        /// What each stack read for `uname -r`.
        #[derive(Debug, PartialEq, Eq)]
        struct Pair {
            /// `detect_kernel_version`, the summary's `kernel`.
            summary: Option<String>,
            /// `probe_os`'s `kernel_release`.
            examination: String,
        }

        fn pair(summary: Option<&str>, examination: &str) -> Pair {
            Pair {
                summary: summary.map(str::to_owned),
                examination: examination.to_owned(),
            }
        }

        /// The child's side of [`ask`]: print both answers as JSON.
        #[test]
        fn kernel_pair_child_reports_both_answers() {
            let Some(mode) = std::env::var_os(CHILD_ENV) else {
                return;
            };
            if mode == "inspect" {
                // One inspection through the entry point `rocm examine --json` uses.
                let (e, summary) =
                    Examination::probe_with_summary(crate::FrameworkProbe::Skip, None)
                        .expect("probe and gather");
                let answers = serde_json::json!({
                    "summary": summary.kernel,
                    "examination": e.kernel_release,
                    "probe_failures": e.probe_failures,
                });
                println!("{ANSWER_PREFIX}{answers}");
                return;
            }
            let mut e = Examination::default();
            probe_os(&mut e);
            let answers = serde_json::json!({
                "summary": crate::host_gpu::detect_kernel_version(),
                "examination": e.kernel_release,
                "probe_failures": e.probe_failures,
            });
            println!("{ANSWER_PREFIX}{answers}");
        }

        /// Plant a `uname` whose `-r` output is `body` (a shell fragment) and ask
        /// both stacks. `uname -v` answers a fixed string, so `probe_os` has
        /// nothing else to wait for.
        fn ask(body: &str) -> Pair {
            let (json, _release_reads) = run_child(body, "pair");
            // A failed read is empty, not a failure: `probe_os` records no
            // `probe_failures` entry at all in any case (whatever its wording
            // would be), so a host with a missing or broken `uname` does not read
            // as degraded. The fake host's os-release reads cleanly, so the list
            // is empty rather than compared with a baseline.
            assert_eq!(json["probe_failures"], serde_json::json!([]), "{json}");
            Pair {
                summary: json["summary"].as_str().map(str::to_owned),
                examination: json["examination"]
                    .as_str()
                    .expect("the examination answer is a string")
                    .to_owned(),
            }
        }

        /// Run the child in `mode` against a fake `uname` whose `-r` output is
        /// `body`, and return its answers and how many times `-r` was asked.
        /// `uname -v` answers a fixed string, so `probe_os` has nothing else to
        /// wait for.
        fn run_child(body: &str, mode: &str) -> (serde_json::Value, usize) {
            let scratch = tempfile::tempdir().expect("scratch directory");
            let bin = scratch.path().join("bin");
            std::fs::create_dir_all(&bin).expect("create the fake bin directory");
            let calls = scratch.path().join("release-reads");
            crate::fake_executable::write_fake_executable(
                &bin.join("uname"),
                format!(
                    "#!/bin/sh\nif [ \"$1\" = -v ]; then echo '#1 SMP fake'; exit 0; fi\necho x >> '{}'\n{body}\n",
                    calls.display()
                ),
            )
            .expect("plant the fake uname");
            let this_test = module_path!()
                .split_once("::")
                .expect("module path has a crate prefix")
                .1;
            let output = Command::new(std::env::current_exe().expect("path of the test binary"))
                .args([
                    "--exact",
                    &format!("{this_test}::kernel_pair_child_reports_both_answers"),
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ENV, mode)
                // The fake first; the system directories so `sleep` and `printf`
                // resolve inside it.
                .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
                .output()
                .expect("start the test binary again");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let line = stdout
                .lines()
                .find_map(|line| line.split_once(ANSWER_PREFIX).map(|(_, json)| json))
                .unwrap_or_else(|| {
                    panic!(
                        "the child printed no answers (status {}):\n{stdout}\n{}",
                        output.status,
                        String::from_utf8_lossy(&output.stderr)
                    )
                });
            let json: serde_json::Value = serde_json::from_str(line).expect("answers are JSON");
            let reads = std::fs::read_to_string(&calls).map_or(0, |log| log.lines().count());
            (json, reads)
        }

        /// One inspection reads the release once, for the examination and the
        /// summary together, so the two fields agree and a hung `uname` costs
        /// one timeout. The reads are counted by the fake `uname` itself, so a
        /// second read shows even when both return the same string. A failed
        /// read is shared too: both are empty and it is still one read.
        #[test]
        fn one_inspection_reads_the_kernel_release_once() {
            let (json, reads) = run_child("echo 6.8.0-fake", "inspect");
            assert_eq!(json["summary"], "6.8.0-fake", "{json}");
            assert_eq!(json["examination"], "6.8.0-fake", "{json}");
            assert_eq!(reads, 1, "{json}");

            let (json, reads) = run_child("echo 6.8.0-partial; exit 3", "inspect");
            assert_eq!(json["summary"], serde_json::Value::Null, "{json}");
            assert_eq!(json["examination"], "", "{json}");
            assert_eq!(reads, 1, "{json}");
        }

        #[test]
        fn both_read_the_release_a_working_uname_prints() {
            assert_eq!(
                ask("echo 6.8.0-fake"),
                pair(Some("6.8.0-fake"), "6.8.0-fake")
            );
        }

        /// A WSL 1 and a WSL 2 style release are read as printed by both, so
        /// `is_wsl1_kernel` (which reads `kernel_release`) sees what the summary
        /// shows. The consumer's answer is pinned in `wsl.rs`.
        #[test]
        fn both_read_wsl_style_releases_as_printed() {
            for release in [
                "4.4.0-19041-Microsoft",
                "5.15.167.4-microsoft-standard-WSL2",
            ] {
                assert_eq!(
                    ask(&format!("echo {release}")),
                    pair(Some(release), release),
                    "{release}"
                );
            }
        }

        /// A `uname` that prints a release and exits non-zero is dropped by
        /// both. The examination used to keep the release.
        #[test]
        fn a_non_zero_exit_with_output_is_dropped_by_both() {
            assert_eq!(ask("echo 6.8.0-partial; exit 3"), pair(None, ""));
        }

        /// Both read a successful but silent `uname` as nothing: `None` in the
        /// summary (shown as `<unknown>`), empty in the examination, with no
        /// `probe_failures` entry in either case.
        #[test]
        fn a_silent_uname_reads_as_nothing_in_both() {
            assert_eq!(ask("exit 0"), pair(None, ""));
        }

        /// Output that is not UTF-8 is dropped by both. The examination used to
        /// keep it with the bad byte replaced.
        #[test]
        fn output_that_is_not_utf8_is_dropped_by_both() {
            assert_eq!(ask("printf '6.8.0-\\377\\n'"), pair(None, ""));
        }

        /// A `uname` that answers after 2 s is read by both: the one timeout is
        /// the longer of the two old ones, 5 s. The summary used to give up at
        /// 1.5 s, so 2 s is past that old limit and leaves 3 s of margin to the
        /// new one on a loaded runner.
        #[test]
        fn an_answer_after_two_seconds_is_read_by_both() {
            let started = Instant::now();
            assert_eq!(
                ask("sleep 2; echo 6.8.0-slow"),
                pair(Some("6.8.0-slow"), "6.8.0-slow")
            );
            assert!(started.elapsed() >= std::time::Duration::from_secs(2));
        }

        /// A `uname` that never answers is read as nothing by both, each after
        /// the one timeout. `exec` leaves no grandchild holding the pipe.
        ///
        /// The stand-in would exit successfully with nothing after 30 s, which is
        /// also what a read with no timeout would turn into `None`, so the
        /// answers alone cannot tell a timeout from no timeout. The elapsed time
        /// can: the child reads twice in a row, each bounded by the 5 s limit, so
        /// it takes about 10 s, and at least 9 s shows the stand-in really hung.
        /// With the limit raised past the stand-in's 30 s it takes 60 s and the
        /// upper bound fails.
        #[test]
        fn a_uname_that_never_answers_reads_as_nothing_in_both_within_the_timeout() {
            let started = Instant::now();
            assert_eq!(ask("exec sleep 30"), pair(None, ""));
            let elapsed = started.elapsed();
            assert!(
                elapsed >= std::time::Duration::from_secs(9),
                "two reads of a hung uname returned after {elapsed:?}"
            );
            assert!(
                elapsed < std::time::Duration::from_secs(25),
                "the reads outlived the timeout: {elapsed:?}"
            );
        }
    }
}

/// What the Windows version read makes of each way `cmd /C ver` can end, run
/// through the real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod windows_os_version_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(1);
    const VER: &str = "Microsoft Windows [Version 10.0.19045.5555]";

    /// The version the read gave and the examination it wrote its notes into.
    fn version(ending: &Ending) -> (String, Examination) {
        let (_dir, program) = plant_stand_in(ending, VER);
        let mut e = Examination::default();
        let version = windows_os_version_with(&mut e, &program, LIMIT);
        (version, e)
    }

    #[test]
    fn a_cmd_that_is_not_there_leaves_the_version_empty_and_says_nothing() {
        let (version, e) = version(&Ending::Missing);
        assert_eq!(version, "");
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn a_cmd_that_exits_zero_gives_the_version_line() {
        let (version, e) = version(&Ending::PrintsThenExits(0));
        assert_eq!(version, VER);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_cmd_that_exits_non_zero_still_gives_what_it_printed() {
        let (version, e) = version(&Ending::PrintsThenExits(3));
        assert_eq!(version, VER);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_cmd_killed_by_a_signal_leaves_the_version_empty_and_says_so_in_a_note() {
        let (version, e) = version(&Ending::Killed);
        assert_eq!(version, "");
        assert_eq!(
            e.notes,
            ["cmd was killed by a signal; the Windows version was not read"]
        );
    }

    #[test]
    fn a_cmd_that_times_out_leaves_the_version_empty_and_says_so_in_a_note() {
        let (version, e) = version(&Ending::PrintsThenHangs);
        assert_eq!(
            version, "",
            "half a version line is not a version: it would be reasoned over"
        );
        assert_eq!(
            e.notes,
            ["cmd timed out after 1 s; the Windows version was not read"]
        );
        assert!(
            e.probe_failures.is_empty(),
            "an unread version is not a failure: {:?}",
            e.probe_failures
        );
    }

    #[test]
    fn a_cmd_that_exits_zero_with_a_writer_left_behind_gives_the_line_with_a_note() {
        let (version, e) = version(&Ending::PrintsThenExitsLeavingAWriter);
        assert_eq!(version, VER);
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("cmd output may be incomplete")
                && e.notes[0].contains("still arriving"),
            "{:?}",
            e.notes
        );
    }
}

/// What the Windows version read makes of each ending of `cmd /C ver`, on a
/// hand-built run, so the Windows CI job runs the matrix too: the sibling module
/// above needs a shell script and runs on Unix only.
#[cfg(test)]
mod windows_os_version_ending_tests {
    use super::*;
    use crate::command_capture::CommandOutcome;
    use crate::test_support::scripted_capture;
    use std::io::ErrorKind;
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(1);
    const VER: &str = "Microsoft Windows [Version 10.0.19045.5555]";

    /// The version the read gave for a run that ended as `outcome` having printed
    /// `stdout`, and the examination it wrote its notes into.
    fn version(
        outcome: CommandOutcome,
        stdout: &str,
        detail: Option<&str>,
    ) -> (String, Examination) {
        let mut e = Examination::default();
        let version = windows_os_version_from(
            &mut e,
            &scripted_capture(&["probe"], outcome, stdout, "", detail),
            LIMIT,
        );
        (version, e)
    }

    #[test]
    fn a_cmd_that_could_not_be_started_leaves_the_version_empty_and_says_nothing() {
        for outcome in [
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            let (version, e) = version(outcome, "", None);
            assert_eq!(version, "", "{outcome:?}");
            assert!(e.notes.is_empty(), "{outcome:?}: {:?}", e.notes);
            assert!(e.probe_failures.is_empty(), "{outcome:?}");
        }
    }

    #[test]
    fn a_cmd_that_exits_gives_what_it_printed_without_a_note() {
        for outcome in [CommandOutcome::Exited(0), CommandOutcome::Exited(3)] {
            let (version, e) = version(outcome, VER, None);
            assert_eq!(version, VER, "{outcome:?}");
            assert!(e.notes.is_empty(), "{outcome:?}: {:?}", e.notes);
        }
    }

    #[test]
    fn a_cmd_that_ends_without_an_answer_leaves_the_version_empty_and_says_which_way_in_a_note() {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "cmd timed out after 1 s"),
            (CommandOutcome::WaitFailed, "cmd could not be waited for"),
            (
                CommandOutcome::Signaled(Some(9)),
                "cmd was killed by a signal",
            ),
        ] {
            // Half a line had arrived, which is not a version.
            let (version, e) = version(outcome, "Microsoft Windows [Vers", None);
            assert_eq!(version, "", "{outcome:?}");
            assert_eq!(
                e.notes,
                [format!("{words}; the Windows version was not read")],
                "{outcome:?}"
            );
            assert!(e.probe_failures.is_empty(), "{outcome:?}");
        }
    }

    #[test]
    fn a_cmd_that_exits_zero_with_output_still_arriving_gives_the_line_with_a_note() {
        let (version, e) = version(
            CommandOutcome::Exited(0),
            VER,
            Some("output was still arriving when the wait ended"),
        );
        assert_eq!(version, VER);
        assert_eq!(
            e.notes,
            [
                "cmd output may be incomplete (output was still arriving when the wait ended); the Windows version may be cut short"
            ]
        );
    }
}

/// What the Linux version read makes of each ending of `uname -v`, run through
/// the real executor against a stand-in program.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod linux_os_version_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(1);
    const BUILD: &str = "#1 SMP PREEMPT_DYNAMIC Thu Jun 18 21:54:43 UTC 2026";

    /// The version the read gave and the examination it wrote its notes into.
    fn version(ending: &Ending) -> (String, Examination) {
        let (_dir, program) = plant_stand_in(ending, BUILD);
        let mut e = Examination::default();
        let version = linux_os_version_with(&mut e, &program, LIMIT);
        (version, e)
    }

    #[test]
    fn a_uname_that_is_not_there_leaves_the_version_empty_and_says_nothing() {
        let (version, e) = version(&Ending::Missing);
        assert_eq!(version, "");
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn a_uname_that_exits_zero_gives_the_line() {
        let (version, e) = version(&Ending::PrintsThenExits(0));
        assert_eq!(version, BUILD);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_uname_that_exits_non_zero_still_gives_what_it_printed() {
        let (version, e) = version(&Ending::PrintsThenExits(3));
        assert_eq!(version, BUILD);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_uname_killed_by_a_signal_leaves_the_version_empty_and_says_so_in_a_note() {
        let (version, e) = version(&Ending::Killed);
        assert_eq!(version, "");
        assert_eq!(
            e.notes,
            ["uname was killed by a signal; the kernel build version was not read"]
        );
    }

    /// Half a line is not a version: it would be reasoned over. The read is
    /// `os_version`'s, as the Windows one is, and says so as a note.
    #[test]
    fn a_uname_that_times_out_leaves_the_version_empty_and_says_so_in_a_note() {
        let (version, e) = version(&Ending::PrintsThenHangs);
        assert_eq!(version, "");
        assert_eq!(
            e.notes,
            ["uname timed out after 1 s; the kernel build version was not read"]
        );
        assert!(
            e.probe_failures.is_empty(),
            "an unread version is not a failure: {:?}",
            e.probe_failures
        );
    }

    #[test]
    fn a_uname_that_exits_zero_with_a_writer_left_behind_gives_the_line_with_a_note() {
        let (version, e) = version(&Ending::PrintsThenExitsLeavingAWriter);
        assert_eq!(version, BUILD);
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("uname output may be incomplete (")
                && e.notes[0].contains("still arriving")
                && e.notes[0].ends_with("); the kernel build version may be cut short"),
            "{:?}",
            e.notes
        );
    }
}
