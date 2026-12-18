// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! GPU/host hardware detection.
//!
//! `ExamineSummary`'s `HostGpuSummary`/`DriverSummary`/`WslSummary` aggregation
//! and the driver-summary and gfx-target fallback chains that feed it. The
//! gfx-target and TheRock-family tables those chains consult live in
//! [`crate::gfx_target`], and this module re-exports the public ones so their
//! `crate::host_gpu::` paths keep resolving. `interactive_terminal` lives in
//! [`crate::confirm`] and is re-exported here too, so the
//! `crate::host_gpu::interactive_terminal` path keeps resolving.
//!
//! The probes live in child modules: `capture` (optional-command capture),
//! `os_facts` (kernel, distro, CPU and RAM), `linux` (sysfs, KFD and DRM),
//! `gpu_visibility` (which GPUs this process may use), `unified_memory` (the
//! pool an APU's engine allocates a model from, which is neither its VRAM
//! carve-out nor installed RAM), `vulkan` (whether a model can run through
//! Vulkan on this host: ICD manifests, the Windows Khronos registry and
//! `vulkaninfo`, classified into `VulkanStatus`), `windows_inventory` (the
//! Windows display-adapter inventory), `wsl` (WSL detection and the Windows host
//! driver as seen from the guest), `render` (the `rocm examine` text of an
//! `ExamineSummary`), `readiness` (whether the host can serve a model, decided
//! once for the report's closing command, `--json` and `--check`), `diagnostics`
//! (the GPU detection diagnostics text) and `engine_default` (the default serve
//! engine).
//!
//! The `examine` child modules and `fix.rs` still reach several items here
//! through `lib.rs`'s flat `crate::` re-export paths rather than
//! `crate::host_gpu::` — a deliberate transitional step from the mechanical
//! extraction, not an oversight.

pub use crate::confirm::interactive_terminal;
pub use crate::gfx_target::{
    extract_first_gfx_token, gfx_target_from_pnp_device_id, gfx_target_has_no_rocm_build,
    known_therock_families, normalize_therock_family,
};
#[cfg(target_os = "linux")]
use crate::gfx_target::{parse_windows_display_gfx_target, parse_windows_display_name};
use crate::{
    AppPaths, LegacyRocmSummary, detect_legacy_rocm_summary, detect_managed_therock_family,
    host_path, runtime_is_linux, runtime_is_windows, runtime_os_name,
};
use anyhow::Result;
pub use os_facts::detect_system_ram_gib;
pub(crate) use os_facts::{
    CpuFacts, detect_cpu_model, detect_distro_name, detect_kernel_version, read_linux_cpu_facts,
    windows_cpu_facts_with,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
pub(crate) use windows_inventory::run_windows_system_query;

mod capture;
mod diagnostics;
mod engine_default;
mod gpu_visibility;
pub(crate) mod linux;
mod os_facts;
mod readiness;
mod render;
mod unified_memory;
mod vulkan;
mod windows_inventory;
mod wsl;

pub use diagnostics::detect_host_gpu_diagnostics;
pub use engine_default::{
    default_engine_for_host, default_engine_for_platform,
    preferred_serve_engine_for_host_gpu_summary,
};

pub use gpu_visibility::{
    DEVICE_VISIBILITY_VARIABLES, WindowsGpuListing, has_usable_amd_gpu, usable_amd_gpu_indices,
    windows_amd_gpu_listing,
};
use linux::detect_linux_amdgpu_driver_version;
#[cfg(target_os = "linux")]
use linux::detect_linux_primary_gpu_name;
pub(crate) use linux::detect_linux_sysfs_gfx_target;
pub use linux::is_amdgpu_device;
pub(crate) use linux::pci_bus_device_function;
#[cfg(any(target_os = "linux", test))]
pub(crate) use linux::{KfdGpuNode, kfd_gpu_nodes_in};
pub use readiness::{NOT_READY_EXIT_CODE, Readiness, SetupStage};
pub use unified_memory::detect_host_unified_memory_gib;
pub use vulkan::{
    VulkanDevice, VulkanEvidence, VulkanStatus, VulkanSupport, amd_icd_driver_label,
    classify_vulkan_support, detect_vulkan_support, icd_driver_label, icd_is_gpu_driver,
    parse_vulkaninfo_summary, parse_windows_vulkan_icd_listing, windows_icds_from_capture,
};
pub(crate) use windows_inventory::{
    AdapterVendor, VideoControllerAdapter, WindowsVideoRead, detect_windows_amd_driver_info,
};
use windows_inventory::{
    WindowsExamineInventory, detect_windows_amd_display_driver,
    detect_windows_display_gfx_target_with_inventory, detect_windows_examine_inventory,
    detect_windows_examine_inventory_with_driver_facts,
};
#[cfg(test)]
use windows_inventory::{
    parse_windows_examine_inventory, parse_windows_video_controller_inventory,
};
#[cfg(target_os = "linux")]
use wsl::detect_wsl_windows_display_probe_text;
pub use wsl::ldconfig_cache;
#[cfg(test)]
use wsl::local_windows_host_driver_probe;
pub use wsl::{
    WSL_GPU_PLUMBING_MISSING, WSL_ROCDXG_MISSING, WSL_ROCDXG_READY, WslHostDriverProbe, is_wsl_host,
};
pub(crate) use wsl::{
    detect_local_windows_host_driver, detect_wsl_host_driver, detect_wsl_summary, is_wsl1_kernel,
    ldconfig_lists_librocdxg,
};
use wsl::{detect_wsl_windows_display_gfx_target_fast, wsl_driver_summary};

pub fn detect_host_gfx_target() -> Option<String> {
    let paths = AppPaths::discover().ok();
    detect_host_gpu_summary_fast(paths.as_ref()).gfx_target
}

fn detect_examine_gfx_target_fast(
    windows_inventory: Option<&WindowsExamineInventory>,
) -> Option<String> {
    if runtime_is_windows() {
        return detect_windows_display_gfx_target_with_inventory(windows_inventory);
    }

    if runtime_is_linux() {
        return detect_linux_sysfs_gfx_target().or_else(detect_wsl_windows_display_gfx_target_fast);
    }

    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExamineSummary {
    pub os: String,
    pub arch: String,
    pub kernel: Option<String>,
    pub distro: Option<String>,
    pub cpu: Option<String>,
    pub system_ram_gib: Option<f64>,
    /// Whether *this* `rocm` process was given a terminal — not a property of
    /// the machine, unlike every other field here.
    ///
    /// False whenever stdout is captured, which includes the dashboard running
    /// `rocm examine` as a child process. That is why the same machine reports
    /// `true` from a shell and `false` from the dashboard: both are correct.
    /// See [`interactive_terminal`] for what it gates.
    pub interactive_terminal: bool,
    pub default_engine: String,
    pub detected_gfx_target: Option<String>,
    #[serde(default)]
    pub compatible_therock_family: Option<String>,
    #[serde(default)]
    pub detected_therock_family: Option<String>,
    /// What the Vulkan probe found, when it could run.
    ///
    /// `#[serde(default)]` is load-bearing in the *reverse* direction: `rocm
    /// remote doctor` deserializes summaries produced by other hosts, which may
    /// be running a build from before this field existed. `None` means "not
    /// probed", which [`ExamineSummary::vulkan_status`] maps to
    /// [`VulkanStatus::Unknown`] — never to "no Vulkan".
    #[serde(default)]
    pub vulkan: Option<VulkanSupport>,
    pub driver: DriverSummary,
    pub legacy_rocm: LegacyRocmSummary,
    #[serde(default)]
    pub wsl: Option<WslSummary>,
    pub managed_runtime_count: usize,
    pub managed_service_count: usize,
    /// Managed runtimes' own `librocdxg.so.1` that the runtime's HSA runtime does
    /// not load on this WSL host, because it opens `librocdxg.so` and the wheel
    /// ships no such file (or the file is a dangling link), so it takes the host's
    /// copy instead. Empty off WSL and when every runtime's copy is reachable. See
    /// [`crate::runtime_rocdxg`]. Absent from output written before the field
    /// existed, hence the default.
    #[serde(default)]
    pub unlinked_runtime_librocdxg: Vec<PathBuf>,
    pub model_cache_entries: usize,
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriverSummary {
    pub policy: String,
    pub status: String,
    pub detail: Option<String>,
    /// The Windows AMD display driver's version and date, when both the OS is
    /// Windows and a version was read. `None` everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub windows: Option<crate::windows_driver::WindowsDriverInfo>,
}

/// The [`DriverSummary::status`] word for a Linux host whose `amdgpu` kernel
/// module is present.
const AMDGPU_AVAILABLE: &str = "amdgpu_available";

impl DriverSummary {
    /// Whether this status says the GPU driver is usable as it stands: the
    /// `amdgpu` module on Linux, the ROCDXG path on WSL, the AMD display driver
    /// on Windows.
    ///
    /// Any other word reads as not ready, including a status a later change
    /// adds: the failure that costs least is showing a detail line that was not
    /// needed, not hiding the one that was. The concise `rocm examine` report
    /// uses this to decide whether to print [`Self::detail`].
    #[must_use]
    pub fn is_ready(&self) -> bool {
        matches!(
            self.status.as_str(),
            AMDGPU_AVAILABLE | WSL_ROCDXG_READY | AMD_DISPLAY_DRIVER_DETECTED
        )
    }

    /// The status in words a reader needs no WSL knowledge for, for the
    /// `Driver:` line of the text reports. The three WSL statuses get their own
    /// wording; any other status, including one a later change adds, prints as
    /// itself with its underscores read as spaces, so it still shows.
    ///
    /// The status word itself, which `--json` and the full report's
    /// `driver_status` key carry, is not changed: those are the stable form.
    ///
    /// The WSL wordings state how far the distro's GPU setup goes and nothing
    /// about whether a GPU was found. The status is derived from the distro's
    /// files (`wsl_driver_summary`) and the target can come from the Windows host,
    /// so the `Driver:` line can sit under either `AMD GPU detected` or `AMD GPU
    /// not detected yet`, and a wording about the GPU itself could contradict the
    /// line above it. The `wsl_gpu_plumbing_missing` wording says "device or
    /// library" and does not name `/dev/dxg`, because that status is reported
    /// when either `/dev/dxg` or the dxcore library is missing (see
    /// `wsl_driver_summary`); the detail line under the `Driver:` line lists
    /// which.
    #[must_use]
    pub fn plain_label(&self) -> String {
        match self.status.as_str() {
            WSL_GPU_PLUMBING_MISSING => {
                "WSL GPU setup incomplete: GPU device or library missing".to_owned()
            }
            WSL_ROCDXG_MISSING => {
                "WSL GPU setup incomplete: ROCm GPU library (librocdxg) missing or not usable"
                    .to_owned()
            }
            WSL_ROCDXG_READY => "WSL GPU setup complete".to_owned(),
            other => other.replace('_', " "),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WslSummary {
    pub is_wsl: bool,
    pub dxg_device: bool,
    pub dxcore: bool,
    pub librocdxg: bool,
    pub rocdxg_dids: bool,
    pub ldconfig_librocdxg: bool,
    /// `librocdxg.so` is in a directory on `LD_LIBRARY_PATH`, which the loader
    /// searches before the linker cache. Absent from output written before the
    /// field existed, hence the default.
    #[serde(default)]
    pub librocdxg_on_ld_library_path: bool,
    /// `librocdxg.so` is in the same `lib` directory as a `libhsa-runtime64`,
    /// which finds it through its own `$ORIGIN` search path with no cache entry and
    /// no `LD_LIBRARY_PATH`. Absent from output written before the field
    /// existed, hence the default.
    #[serde(default)]
    pub librocdxg_beside_runtime: bool,
    pub rocminfo: bool,
    pub cargo: bool,
    pub detail: Option<String>,
}

impl WslSummary {
    /// `librocdxg.so` exists under a ROCm install or in a directory on
    /// `LD_LIBRARY_PATH`. The variable is the only source for a library that sits
    /// outside every ROCm root, such as a source build in a home directory.
    #[must_use]
    pub const fn librocdxg_present(&self) -> bool {
        self.librocdxg || self.librocdxg_on_ld_library_path
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HostGpuSummary {
    pub name: Option<String>,
    pub gfx_target: Option<String>,
    pub therock_family: Option<String>,
}

/// The kernel the summary reports: the examination's, when the caller has one and
/// this is Linux (the examination reads it there, and an empty one is a failed
/// read); otherwise whatever `read` gives. `read` is not called in the first case.
fn summary_kernel(
    examined: Option<&str>,
    linux: bool,
    read: impl FnOnce() -> Option<String>,
) -> Option<String> {
    match examined {
        Some(kernel) if linux => Some(kernel)
            .filter(|kernel| !kernel.is_empty())
            .map(str::to_owned),
        _ => read(),
    }
}

impl ExamineSummary {
    /// The full host summary, including the Windows display driver version and
    /// date. Everything that prints the summary, or serializes it for a client
    /// (`rocm examine`, the MCP and bridge snapshots), wants this one.
    pub fn gather() -> Result<Self> {
        Self::gather_scoped(
            true,
            None,
            &WindowsVideoRead::new(),
            detect_windows_examine_inventory_with_driver_facts,
        )
    }

    /// [`gather`](Self::gather) for the examination of this same host, which
    /// [`Examination::probe_with_summary`](crate::Examination::probe_with_summary)
    /// has just made (`rocm examine --json` builds both documents in one run).
    /// Crate-private so that no caller can pass an examination of another host,
    /// such as one deserialised from a report: its kernel release would be
    /// reported as this host's.
    ///
    /// On Linux the kernel release is the examination's `kernel_release`, a failed
    /// read included, instead of a second `uname -r`. One inspection then reads the
    /// release once, so `summary.kernel` and `kernel_release` cannot disagree on a
    /// transient failure, and a hung `uname` costs one timeout rather than two.
    /// Everywhere else (the examination does not read the kernel on Windows) the
    /// summary reads it itself, as [`gather`](Self::gather) does.
    ///
    /// On Windows the examination's GPU list and this summary's adapter
    /// inventory both need the video controller's answer. `video` is the read
    /// the examination was probed with, so that query runs once and the summary
    /// takes the examination's answer, a failed one included.
    pub(crate) fn gather_after(
        examination: &crate::Examination,
        video: &WindowsVideoRead,
    ) -> Result<Self> {
        Self::gather_scoped(
            true,
            Some(&examination.kernel_release),
            video,
            detect_windows_examine_inventory_with_driver_facts,
        )
    }

    /// The host summary without the probes that spawn a process purely to
    /// describe the host, for a caller that reads none of their fields: the
    /// Windows driver version and date, and the Vulkan probe.
    ///
    /// On an AMD Windows host that skips the PowerShell video-controller query
    /// `gather` adds for the driver facts, and on every platform it skips the
    /// `vulkaninfo` (or Windows registry) read behind [`vulkan`](Self::vulkan),
    /// which is left `None` — "not probed", which
    /// [`vulkan_status`](Self::vulkan_status) maps to [`VulkanStatus::Unknown`]
    /// and never to "no Vulkan". The GPU target, CPU, RAM and every other field
    /// are the same.
    pub fn gather_without_driver_facts() -> Result<Self> {
        Self::gather_scoped(
            false,
            None,
            &WindowsVideoRead::new(),
            detect_windows_examine_inventory_with_driver_facts,
        )
    }

    /// `host_probes` buys the fields that cost a spawned process to describe
    /// the host — the Windows driver facts and the Vulkan probe. It is not a
    /// detail of either one: a caller that wants neither must pay for neither,
    /// which is what [`gather_without_driver_facts`](Self::gather_without_driver_facts)
    /// is for.
    ///
    /// `with_driver_facts` builds the Windows inventory a `host_probes` summary
    /// reads, and is handed `video`; it is an argument so that a test on any host
    /// can see which read the summary gave it.
    fn gather_scoped(
        host_probes: bool,
        examined_kernel: Option<&str>,
        video: &WindowsVideoRead,
        with_driver_facts: impl FnOnce(&WindowsVideoRead) -> Option<WindowsExamineInventory>,
    ) -> Result<Self> {
        let paths = AppPaths::discover()?;
        let windows_inventory = if host_probes {
            with_driver_facts(video)
        } else {
            detect_windows_examine_inventory()
        };
        let wsl = detect_wsl_summary();
        let unlinked_runtime_librocdxg =
            crate::runtime_rocdxg::unlinked_managed_runtime_copies(wsl.is_some(), &paths);
        let detected_gfx_target = detect_examine_gfx_target_fast(windows_inventory.as_ref());
        let compatible_therock_family = detected_gfx_target
            .as_deref()
            .and_then(normalize_therock_family);
        let detected_therock_family = detect_managed_therock_family(&paths);
        // Report the engine this GPU actually serves on, not the platform
        // constant. `compatible_therock_family` is the right input: it is
        // normalised from the real GPU, whereas `detected_therock_family`
        // describes the installed managed runtime and is absent before one
        // exists — which would silently downgrade the answer to the constant on
        // a fresh machine.
        let host_gpu = HostGpuSummary {
            name: None,
            gfx_target: detected_gfx_target.clone(),
            therock_family: compatible_therock_family.clone(),
        };
        Ok(Self {
            os: runtime_os_name().to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            kernel: summary_kernel(examined_kernel, runtime_is_linux(), detect_kernel_version),
            distro: detect_distro_name(),
            cpu: detect_cpu_model_with_windows_inventory(windows_inventory.as_ref()),
            system_ram_gib: detect_system_ram_gib_with_windows_inventory(
                windows_inventory.as_ref(),
            ),
            interactive_terminal: interactive_terminal(),
            default_engine: default_engine_for_host(&host_gpu).to_owned(),
            detected_gfx_target,
            compatible_therock_family,
            detected_therock_family,
            vulkan: host_probes.then(detect_vulkan_support),
            driver: detect_driver_summary_with_windows_inventory(
                windows_inventory.as_ref(),
                wsl.as_ref(),
            ),
            legacy_rocm: detect_legacy_rocm_summary(),
            wsl,
            managed_runtime_count: count_json_files(
                &paths.data_dir.join("runtimes").join("registry"),
            ),
            managed_service_count: count_json_files(&paths.services_dir()),
            unlinked_runtime_librocdxg,
            model_cache_entries: count_dir_entries(&paths.data_dir.join("models")),
            config_dir: paths.config_dir,
            data_dir: paths.data_dir,
            cache_dir: paths.cache_dir,
        })
    }
}

fn detect_cpu_model_with_windows_inventory(
    windows_inventory: Option<&WindowsExamineInventory>,
) -> Option<String> {
    summary_cpu(runtime_is_windows(), windows_inventory, detect_cpu_model)
}

/// The summary's CPU. On Windows it is the inventory's CPU row, which is the one
/// query the examination's reader runs too; with no inventory there is no CPU,
/// because the inventory run already asked for it and asking again is the same
/// query. Elsewhere it is `read`, the Linux reader.
fn summary_cpu(
    windows: bool,
    windows_inventory: Option<&WindowsExamineInventory>,
    read: impl FnOnce() -> Option<String>,
) -> Option<String> {
    if windows {
        os_facts::cpu_facts_from_windows_inventory(windows_inventory).model
    } else {
        read()
    }
}

fn detect_system_ram_gib_with_windows_inventory(
    windows_inventory: Option<&WindowsExamineInventory>,
) -> Option<f64> {
    if runtime_is_windows()
        && let Some(inventory) = windows_inventory
    {
        return inventory.system_ram_gib;
    }

    detect_system_ram_gib()
}

fn detect_driver_summary_with_windows_inventory(
    windows_inventory: Option<&WindowsExamineInventory>,
    wsl: Option<&WslSummary>,
) -> DriverSummary {
    if runtime_is_windows() {
        return windows_driver_summary_from_inventory(
            windows_inventory,
            detect_windows_amd_display_driver,
        );
    }

    if let Some(wsl) = wsl {
        return wsl_driver_summary(wsl);
    }

    detect_driver_summary()
}

/// The Windows driver summary for an inventory: the detail line and the driver
/// version and date, both from the same adapter.
///
/// Pure apart from `fallback_detail`, which runs only when there is no
/// inventory at all. The runtime check stays at the one production call site;
/// everything it feeds is decided here, so tests cover it on every platform.
fn windows_driver_summary_from_inventory(
    windows_inventory: Option<&WindowsExamineInventory>,
    fallback_detail: impl FnOnce() -> Option<String>,
) -> DriverSummary {
    let detail = windows_inventory
        .and_then(WindowsExamineInventory::amd_display_driver_detail)
        .or_else(|| {
            if windows_inventory.is_none() {
                fallback_detail()
            } else {
                None
            }
        });
    let info = windows_inventory.and_then(WindowsExamineInventory::amd_display_driver_info);
    windows_driver_summary(detail, info)
}

fn detect_driver_summary() -> DriverSummary {
    if runtime_is_windows() {
        let detail = detect_windows_amd_display_driver();
        return windows_driver_summary(detail, None);
    }

    if runtime_is_linux() {
        let module_detected = host_path("/sys/module/amdgpu").exists();
        return DriverSummary {
            policy: "linux_official_amd_dkms_wrapper".to_owned(),
            status: if module_detected {
                AMDGPU_AVAILABLE.to_owned()
            } else {
                "not_detected".to_owned()
            },
            detail: if host_path("/dev/kfd").exists() {
                Some("/dev/kfd is present".to_owned())
            } else if module_detected {
                Some("amdgpu module metadata is present".to_owned())
            } else {
                None
            },
            windows: None,
        };
    }

    DriverSummary {
        policy: "inspection_only".to_owned(),
        status: "unsupported_platform".to_owned(),
        detail: None,
        windows: None,
    }
}

/// The GPU driver version for this machine.
///
/// Sourced however the current platform exposes it: the amdgpu kernel module
/// on Linux, the AMD display driver on Windows, or -- inside WSL -- the
/// Windows host's display driver, since that's the driver a WSL guest's GPU
/// workloads actually depend on, not its own (driver-less) amdgpu module.
pub fn detect_gpu_driver_version() -> Option<String> {
    if is_wsl_host() {
        return match detect_wsl_host_driver() {
            WslHostDriverProbe::Version(version) => Some(version),
            WslHostDriverProbe::Unreachable | WslHostDriverProbe::NoAmdDisplay => None,
        };
    }
    if runtime_is_windows() {
        return detect_windows_amd_display_driver();
    }
    if runtime_is_linux() {
        return detect_linux_amdgpu_driver_version();
    }
    None
}

/// The [`DriverSummary::status`] word for a Windows host whose AMD display
/// driver was read.
///
/// Written once because it is also a *fact about the Vulkan driver*: on Windows
/// the display driver installs the Vulkan ICD, so `render.rs` cross-checks this
/// word before advising an unconfirmed-Vulkan host to install one. Only
/// [`windows_driver_summary`] produces it, which is what makes matching on it a
/// Windows-only test.
pub(super) const AMD_DISPLAY_DRIVER_DETECTED: &str = "amd_display_driver_detected";

fn windows_driver_summary(
    detail: Option<String>,
    windows: Option<crate::windows_driver::WindowsDriverInfo>,
) -> DriverSummary {
    DriverSummary {
        policy: "windows_validate_only".to_owned(),
        status: if detail.is_some() {
            AMD_DISPLAY_DRIVER_DETECTED.to_owned()
        } else {
            "not_detected".to_owned()
        },
        detail,
        windows,
    }
}

fn count_json_files(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| entry.path().extension().and_then(|value| value.to_str()) == Some("json"))
        .count()
}

fn count_dir_entries(dir: &Path) -> usize {
    fs::read_dir(dir).map_or(0, |entries| entries.flatten().count())
}

pub fn detect_host_gpu_summary(paths: Option<&AppPaths>) -> HostGpuSummary {
    detect_host_gpu_summary_fast(paths)
}

/// The GPU name an engine may record at launch for a service pinned to
/// `gpu_indices`, for the `device:` row `rocm serve` and `rocm services list`
/// print (ROCMAI-550).
///
/// `None` whenever the name cannot be attributed to the *pinned* device, which
/// is most of what this function is for. Every name probe on this host —
/// [`detect_host_gpu_summary`] on Linux, the Windows display inventory — answers
/// for the host's primary/preferred adapter, not for an ordinal. On a multi-GPU
/// host that would print `gpu 1 (<name of GPU 0>)`: a row that looks specific
/// and is wrong, which is worse than the bare `gpu 1` it replaced. So the name
/// is reported only when the host has exactly **one** AMD GPU, where "the
/// primary one" and "the pinned one" cannot differ.
///
/// The three built-in engines all call this instead of probing themselves, so
/// the rule lives in one place and `engines/aim` (which records no ordinal at
/// all) is held to it as well.
///
/// Why not map the ordinal to a device properly: the ordinals in `gpu_indices`
/// are HIP ordinals *after* the visibility mask
/// ([`usable_amd_gpu_indices`]), so ordinal 0 under `ROCR_VISIBLE_DEVICES=1`
/// is the host's second card. Attributing a name would mean enumerating
/// devices in HIP order and re-applying that mask, and neither KFD topology
/// nodes nor DRM cards carry a marketing name — so it is a real probe to build
/// and one no lane here can verify (none of the CI hosts has two AMD GPUs).
/// Until that exists, a mask in effect is treated exactly like a second GPU:
/// no name.
#[must_use]
pub fn pinned_gpu_name(gpu_indices: &[u32]) -> Option<String> {
    // One Windows display-inventory read per call, shared by the two questions
    // that need it. Both the count and the name come from the same `pnputil` /
    // CIM query, and asking twice meant two PowerShell/WMI probes on the serve
    // launch path. The read is eager rather than lazy only on the platform that
    // uses it: off Windows nothing is probed here at all, and on Windows the
    // count already needed it before any of the decisions below could run.
    //
    // The cost, stated rather than implied: this
    // deduplicates *within* a call and is **not** cached across calls. Each
    // engine's `write_running_state` calls it, and that runs more than once per
    // launch (`starting`, then `running`), so a Windows launch pays that many
    // PowerShell/CIM probes. It is on the launch path only — no request path
    // reaches it — which is why the cost is accepted rather than cached: a
    // cache would have to be invalidated on GPU hotplug to stay correct, and no
    // caller is hot enough to earn that. Unverified on Windows; nothing
    // available to this change can build the MSVC target.
    let windows_inventory = runtime_is_windows()
        .then(detect_windows_examine_inventory)
        .flatten();
    gpu_name_for_single_gpu_host(
        gpu_indices,
        amd_gpu_count_for_naming(windows_inventory.as_ref()),
        gpu_visibility_mask_in_effect(),
        || host_primary_gpu_name(windows_inventory.as_ref()),
    )
}

/// The decision [`pinned_gpu_name`] makes, with the host probes lifted out.
///
/// Split out because every input here is a host fact a unit test cannot plant
/// (a second GPU, a Windows display inventory), while the rule itself — "a name
/// only when nothing else on this host could be the one that was pinned" — is
/// the whole point and is exactly what a regression would silently undo.
fn gpu_name_for_single_gpu_host<F>(
    gpu_indices: &[u32],
    present_amd_gpus: Option<usize>,
    mask_in_effect: bool,
    name: F,
) -> Option<String>
where
    F: FnOnce() -> Option<String>,
{
    // A pinned ordinal other than 0 cannot be the only GPU on the host, so it
    // is already outside what the probes can attribute. Checked separately from
    // the count so a disagreement between the two (a `--gpu 1` that got past
    // validation on a host now reporting one GPU) also declines to name.
    if gpu_indices.iter().any(|&index| index != 0) {
        return None;
    }
    if mask_in_effect || present_amd_gpus != Some(1) {
        return None;
    }
    name()
}

/// How many AMD GPUs this host presents, for [`pinned_gpu_name`]'s
/// "could this name belong to another card?" test. `None` when it cannot be
/// established, which declines the name rather than guessing.
///
/// `windows_inventory` is the display listing the caller already read, or
/// `None` off Windows (and when the listing failed); see [`pinned_gpu_name`]
/// for why it is passed in rather than read here.
fn amd_gpu_count_for_naming(windows_inventory: Option<&WindowsExamineInventory>) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        if !runtime_is_windows() {
            // WSL2 exposes no per-device topology; the ROCm-over-dxg path
            // reaches a single device, which is what `usable_amd_gpu_indices`
            // reports there too.
            if is_wsl_host() {
                return Some(1);
            }
            return gpu_visibility::combine_amd_gpu_counts(
                linux::linux_kfd_gpu_node_count(),
                linux::linux_drm_amdgpu_card_count(),
            );
        }
    }
    windows_inventory.map(WindowsExamineInventory::amd_display_count)
}

/// The host's primary/preferred AMD GPU name — correct only on a host with one
/// AMD GPU, which is why [`pinned_gpu_name`] is the only caller.
fn host_primary_gpu_name(windows_inventory: Option<&WindowsExamineInventory>) -> Option<String> {
    if runtime_is_windows() {
        return windows_inventory.and_then(WindowsExamineInventory::amd_display_name);
    }
    detect_host_gpu_summary(None).name
}

/// Whether a GPU visibility mask is narrowing what the engine can see, so a
/// HIP ordinal no longer indexes the host's own device order.
///
/// Read by [`pinned_gpu_name`] and by `rocm serve`'s APU memory default: both
/// answer from a host-wide fact (the primary adapter's name, the lowest-numbered
/// KFD node's gfx target) that a mask can make describe a GPU the launch does not
/// use, so both decline while one is set.
#[cfg(target_os = "linux")]
#[must_use]
pub fn gpu_visibility_mask_in_effect() -> bool {
    gpu_visibility::visibility_mask_in_effect()
}

/// Platform stub: the mask readers are Linux-only (see
/// [`visibility_mask_from_env`]), so nothing here can observe a mask. A mask
/// reader for another platform must extend this rather than leave it `false`.
#[cfg(not(target_os = "linux"))]
#[must_use]
pub const fn gpu_visibility_mask_in_effect() -> bool {
    false
}

#[cfg(windows)]
fn detect_host_gpu_summary_fast(_paths: Option<&AppPaths>) -> HostGpuSummary {
    let windows_inventory = detect_windows_examine_inventory();
    let gfx_target = detect_windows_display_gfx_target_with_inventory(windows_inventory.as_ref());
    let therock_family = gfx_target.as_deref().and_then(normalize_therock_family);
    let name = windows_inventory
        .as_ref()
        .and_then(WindowsExamineInventory::amd_display_name);
    HostGpuSummary {
        name,
        gfx_target,
        therock_family,
    }
}

#[cfg(target_os = "linux")]
fn detect_host_gpu_summary_fast(_paths: Option<&AppPaths>) -> HostGpuSummary {
    if runtime_is_windows() {
        let windows_inventory = detect_windows_examine_inventory();
        let gfx_target =
            detect_windows_display_gfx_target_with_inventory(windows_inventory.as_ref());
        let therock_family = gfx_target.as_deref().and_then(normalize_therock_family);
        let name = windows_inventory
            .as_ref()
            .and_then(WindowsExamineInventory::amd_display_name);
        return HostGpuSummary {
            name,
            gfx_target,
            therock_family,
        };
    }

    let linux_gfx_target = detect_linux_sysfs_gfx_target();
    let linux_name = detect_linux_primary_gpu_name();
    let wsl_display_probe = if linux_gfx_target.is_none() || linux_name.is_none() {
        detect_wsl_windows_display_probe_text()
    } else {
        None
    };
    let gfx_target = linux_gfx_target.or_else(|| {
        wsl_display_probe
            .as_deref()
            .and_then(parse_windows_display_gfx_target)
    });
    let therock_family = gfx_target.as_deref().and_then(normalize_therock_family);
    let name = linux_name.or_else(|| {
        wsl_display_probe
            .as_deref()
            .and_then(parse_windows_display_name)
    });
    HostGpuSummary {
        name,
        gfx_target,
        therock_family,
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn detect_host_gpu_summary_fast(_paths: Option<&AppPaths>) -> HostGpuSummary {
    HostGpuSummary::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::temp_app_paths;
    use std::path::PathBuf;
    use windows_inventory::WindowsInventorySources;

    /// Which driver statuses the concise `rocm examine` report treats as ready,
    /// so it hides the detail line only for a driver that needs no attention.
    /// The three ready words are the ones the three platform producers emit;
    /// everything else, including a word no producer emits yet, is not ready.
    #[test]
    fn only_the_statuses_that_mean_a_usable_driver_read_as_ready() {
        let driver = |status: &str| DriverSummary {
            policy: "test".to_owned(),
            status: status.to_owned(),
            detail: None,
            windows: None,
        };
        for ready in [
            AMDGPU_AVAILABLE,
            WSL_ROCDXG_READY,
            AMD_DISPLAY_DRIVER_DETECTED,
        ] {
            assert!(driver(ready).is_ready(), "{ready} is a usable driver");
        }
        for not_ready in [
            "not_detected",
            "unsupported_platform",
            WSL_ROCDXG_MISSING,
            WSL_GPU_PLUMBING_MISSING,
            "a_status_added_later",
        ] {
            assert!(!driver(not_ready).is_ready(), "{not_ready} needs attention");
        }
    }

    /// The `Driver:` line says what the status means for each of the three WSL
    /// statuses, never the status word. The label matches on the constants the
    /// producer emits, so a rename of one keeps the two together; a fourth
    /// status the producer gains would print through the fallback until it gets
    /// a wording of its own, which is the behaviour the next test pins.
    #[test]
    fn the_wsl_driver_statuses_read_in_plain_words() {
        let driver = |status: &str| DriverSummary {
            policy: "wsl_rocdxg".to_owned(),
            status: status.to_owned(),
            detail: None,
            windows: None,
        };
        assert_eq!(
            driver(WSL_GPU_PLUMBING_MISSING).plain_label(),
            "WSL GPU setup incomplete: GPU device or library missing"
        );
        assert_eq!(
            driver(WSL_ROCDXG_MISSING).plain_label(),
            "WSL GPU setup incomplete: ROCm GPU library (librocdxg) missing or not usable"
        );
        assert_eq!(
            driver(WSL_ROCDXG_READY).plain_label(),
            "WSL GPU setup complete"
        );
        for status in [
            WSL_GPU_PLUMBING_MISSING,
            WSL_ROCDXG_MISSING,
            WSL_ROCDXG_READY,
        ] {
            assert!(
                !driver(status).plain_label().contains("plumbing")
                    && !driver(status).plain_label().contains('_'),
                "{status} still reads as jargon"
            );
        }
    }

    /// Every status that is not a WSL one keeps its old reading, and a status no
    /// producer emits yet still prints rather than disappearing.
    #[test]
    fn other_driver_statuses_keep_their_underscore_reading() {
        let driver = |status: &str| DriverSummary {
            policy: "test".to_owned(),
            status: status.to_owned(),
            detail: None,
            windows: None,
        };
        for (status, label) in [
            (AMDGPU_AVAILABLE, "amdgpu available"),
            (AMD_DISPLAY_DRIVER_DETECTED, "amd display driver detected"),
            ("not_detected", "not detected"),
            ("a_status_added_later", "a status added later"),
        ] {
            assert_eq!(driver(status).plain_label(), label);
        }
    }

    /// The producer emits the constants the label matches on for the two states
    /// of the WSL driver path that are not ready (no device or dxcore, and both
    /// present with the library missing); the ready one is derived by the
    /// `on_wsl` fixture in `host_gpu/render.rs`, which asserts the status the
    /// producer gives for a complete chain.
    #[test]
    fn the_wsl_driver_producer_emits_the_statuses_the_label_names() {
        let wsl = |dxg_device: bool, dxcore: bool| WslSummary {
            is_wsl: true,
            dxg_device,
            dxcore,
            librocdxg: false,
            rocdxg_dids: false,
            ldconfig_librocdxg: false,
            librocdxg_on_ld_library_path: false,
            librocdxg_beside_runtime: false,
            rocminfo: false,
            cargo: false,
            detail: None,
        };
        assert_eq!(
            wsl::wsl_driver_summary(&wsl(false, false)).status,
            WSL_GPU_PLUMBING_MISSING
        );
        assert_eq!(
            wsl::wsl_driver_summary(&wsl(true, false)).status,
            WSL_GPU_PLUMBING_MISSING
        );
        assert_eq!(
            wsl::wsl_driver_summary(&wsl(true, true)).status,
            WSL_ROCDXG_MISSING
        );
    }

    /// The summary's CPU on Windows is the inventory's CPU row and nothing else:
    /// with an inventory that has no such row, or with no inventory at all, it
    /// is no CPU, and the Linux reader is never asked. Before, an absent
    /// inventory sent the summary to a CPU query of its own. Off Windows the
    /// Linux reader answers and the inventory is not looked at.
    #[test]
    fn the_summary_cpu_comes_from_the_windows_inventory_or_not_at_all() {
        let never = || -> Option<String> { panic!("the Linux reader runs only off Windows") };
        let with_cpu = parse_windows_examine_inventory("CPU\tAMD EPYC 7763\nRAM\t17179869184\n");
        let without_cpu = parse_windows_examine_inventory("RAM\t17179869184\n");
        assert_eq!(
            summary_cpu(true, Some(&with_cpu), never).as_deref(),
            Some("AMD EPYC 7763")
        );
        assert_eq!(summary_cpu(true, Some(&without_cpu), never), None);
        assert_eq!(summary_cpu(true, None, never), None);
        assert_eq!(
            summary_cpu(false, Some(&with_cpu), || Some("from cpuinfo".to_owned())).as_deref(),
            Some("from cpuinfo")
        );
    }

    #[test]
    fn windows_examine_gfx_detection_uses_the_display_inventory() {
        if !cfg!(windows) {
            return;
        }
        let inventory = parse_windows_examine_inventory(
            "GPU\tAMD Radeon RX 9070 XT\t32.0.23033.1002\tPCI\\VEN_1002&DEV_7550",
        );

        assert_eq!(
            detect_windows_display_gfx_target_with_inventory(Some(&inventory)),
            Some("gfx1201".to_owned())
        );
    }

    #[test]
    fn counts_json_files_and_model_cache_entries_for_examine() -> Result<()> {
        let (root, paths) = temp_app_paths("examine-counts");
        let registry = paths.data_dir.join("runtimes").join("registry");
        let models = paths.data_dir.join("models");
        fs::create_dir_all(&registry)?;
        fs::create_dir_all(&models)?;
        fs::write(registry.join("runtime-a.json"), "{}")?;
        fs::write(registry.join("runtime-b.json"), "{}")?;
        fs::write(registry.join("notes.txt"), "skip")?;
        fs::create_dir_all(models.join("hf"))?;
        fs::write(models.join("local.bin"), "model")?;

        assert_eq!(count_json_files(&registry), 2);
        assert_eq!(count_dir_entries(&models), 2);
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// `rocm remote doctor` and the daemon read an `ExamineSummary` another build
    /// wrote; one from before `unlinked_runtime_librocdxg` existed must still load.
    #[test]
    fn a_summary_written_before_the_runtime_librocdxg_field_still_loads() {
        let mut value = serde_json::to_value(windows_summary_with_driver(None)).expect("serialise");
        let removed = value
            .as_object_mut()
            .expect("an object")
            .remove("unlinked_runtime_librocdxg");
        assert!(removed.is_some(), "the field is serialised today");

        let loaded: ExamineSummary = serde_json::from_value(value).expect("old summary loads");
        assert!(loaded.unlinked_runtime_librocdxg.is_empty());
    }

    pub(super) fn windows_summary_with_driver(
        info: Option<crate::windows_driver::WindowsDriverInfo>,
    ) -> ExamineSummary {
        ExamineSummary {
            os: "windows".to_owned(),
            arch: "x86_64".to_owned(),
            kernel: None,
            distro: None,
            cpu: None,
            system_ram_gib: None,
            interactive_terminal: false,
            default_engine: "lemonade".to_owned(),
            detected_gfx_target: None,
            compatible_therock_family: None,
            detected_therock_family: None,
            vulkan: None,
            driver: windows_driver_summary(
                Some("AMD Radeon(TM) Graphics driver 30.0.13014.8".to_owned()),
                info,
            ),
            legacy_rocm: LegacyRocmSummary {
                status: "not_detected".to_owned(),
                paths: Vec::new(),
                detail: None,
                version: None,
                distro_sdk: None,
            },
            wsl: None,
            managed_runtime_count: 0,
            managed_service_count: 0,
            unlinked_runtime_librocdxg: Vec::new(),
            model_cache_entries: 0,
            config_dir: PathBuf::from("config"),
            data_dir: PathBuf::from("data"),
            cache_dir: PathBuf::from("cache"),
        }
    }

    // --- the one probe result behind examine, install driver and diagnose ---

    const IGPU_OLD: &str =
        "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\t2021-08-04\n";
    pub(super) const DGPU_CURRENT: &str =
        "GPU\tAMD Radeon RX 6600\t32.0.23033.1002\tPCI\\VEN_1002&DEV_73E0\t2026-05-02\n";

    /// Counts the queries an inventory run starts, and answers each with canned
    /// text. `pnputil` answers like the real one: adapters, no driver facts.
    #[derive(Default)]
    pub(super) struct CountingSources {
        pub(super) pnputil: Option<&'static str>,
        pub(super) video: Option<&'static str>,
        pub(super) pnp_entity: Option<&'static str>,
        pub(super) system: Option<&'static str>,
        pub(super) calls: Vec<&'static str>,
    }

    impl CountingSources {
        fn answer(text: Option<&'static str>) -> Option<WindowsExamineInventory> {
            text.map(parse_windows_examine_inventory)
        }
    }

    impl WindowsInventorySources for CountingSources {
        fn pnputil(&mut self) -> Option<WindowsExamineInventory> {
            self.calls.push("pnputil");
            Self::answer(self.pnputil)
        }
        fn video_controller(&mut self) -> Option<WindowsExamineInventory> {
            self.calls.push("video");
            self.video.map(parse_windows_video_controller_inventory)
        }
        fn pnp_entity(&mut self) -> Option<WindowsExamineInventory> {
            self.calls.push("pnp_entity");
            Self::answer(self.pnp_entity)
        }
        fn system(&mut self) -> Option<WindowsExamineInventory> {
            self.calls.push("system");
            Self::answer(self.system)
        }
    }

    pub(super) const PNPUTIL_ONLY: &str = "GPU\tAMD Radeon RX 6600\t\tPCI\\VEN_1002&DEV_73E0\n";

    pub(super) fn pnputil_host() -> CountingSources {
        CountingSources {
            pnputil: Some(PNPUTIL_ONLY),
            video: Some(DGPU_CURRENT),
            system: Some("CPU\tAMD Ryzen 5 5600\nRAM\t17179869184\n"),
            ..CountingSources::default()
        }
    }

    /// `gather_without_driver_facts` is `gather` minus the fields that cost a
    /// spawned process: the GPU target a caller reads is the same, and it never
    /// carries a driver record the full summary lacks. That it starts no
    /// PowerShell query for them is the
    /// `the_startup_paths_do_not_start_the_driver_fact_query` test, which counts
    /// the sources the same scope runs.
    #[test]
    fn the_summary_without_driver_facts_keeps_the_gpu_target() {
        let full = ExamineSummary::gather().expect("full summary");
        let lean = ExamineSummary::gather_without_driver_facts().expect("lean summary");
        assert_eq!(lean.os, full.os);
        assert_eq!(lean.detected_gfx_target, full.detected_gfx_target);
        assert_eq!(
            lean.compatible_therock_family,
            full.compatible_therock_family
        );
        assert!(
            lean.driver.windows.is_none() || lean.driver.windows == full.driver.windows,
            "{:?} vs {:?}",
            lean.driver.windows,
            full.driver.windows
        );
    }

    /// The summary builds its Windows inventory through the read it is given, not
    /// one of its own: the examination's read, handed over by
    /// `Examination::probe_with_summary`, is the one the inventory has to ask
    /// through for the two stacks to share a query. Off Windows the inventory
    /// itself is empty, so what is held here is the argument `gather_scoped`
    /// hands on. The lean scope asks for no driver facts and builds no
    /// inventory through it.
    #[test]
    fn the_summary_asks_for_its_inventory_through_the_read_it_is_given() {
        let read = WindowsVideoRead::new();
        let mut seen = None;
        ExamineSummary::gather_scoped(true, None, &read, |given| {
            seen = Some(std::ptr::eq(given, &raw const read));
            None
        })
        .expect("summary");
        assert_eq!(seen, Some(true));

        let mut lean_asked = false;
        ExamineSummary::gather_scoped(false, None, &read, |_| {
            lean_asked = true;
            None
        })
        .expect("lean summary");
        assert!(!lean_asked);
    }

    /// The lean scope must not run the Vulkan probe. This is the assertion, not
    /// a timing measurement: the probe spawns `vulkaninfo` on Linux and starts
    /// PowerShell on Windows, and the whole point of this scope is that a caller
    /// reading only the GPU target does not pay for a process it will not read.
    ///
    /// Restoring `vulkan: Some(detect_vulkan_support())` in `gather_scoped`
    /// fails this. `None` is not a loss of information: it is the "not probed"
    /// value the field documents, which `vulkan_status` reports as `Unknown`
    /// rather than as an absence of Vulkan.
    #[test]
    fn the_summary_without_driver_facts_does_not_probe_vulkan() {
        let lean = ExamineSummary::gather_without_driver_facts().expect("lean summary");
        assert_eq!(
            lean.vulkan, None,
            "the lean scope probed Vulkan; it must stay out of the cheap paths"
        );
        assert_eq!(
            lean.vulkan_status(),
            VulkanStatus::Unknown,
            "an unprobed host must read as Unknown, never as having no Vulkan"
        );
    }

    /// The runtime check stays at the call site; what it feeds is decided here,
    /// so it is covered on every platform. Replacing the driver info with `None`
    /// in this function fails this test.
    #[test]
    fn the_windows_summary_carries_the_driver_from_the_inventory() {
        let inventory = parse_windows_examine_inventory(IGPU_OLD);
        let summary = windows_driver_summary_from_inventory(Some(&inventory), || {
            panic!("an inventory was given, so the fallback must not run")
        });
        let info = summary.windows.expect("the driver reaches the summary");
        assert_eq!(info.version, "30.0.13014.8");
        assert!(matches!(
            info.age(),
            crate::windows_driver::DriverAge::Predates(_)
        ));
        assert_eq!(summary.status, "amd_display_driver_detected");

        // No inventory: the fallback detail is used and there is no version.
        let none = windows_driver_summary_from_inventory(None, || {
            Some("AMD Radeon(TM) Graphics driver".to_owned())
        });
        assert_eq!(none.windows, None);
        assert_eq!(none.status, "amd_display_driver_detected");
    }

    /// An integrated GPU with an old driver and a supported discrete GPU with a
    /// recent one: `preferred_amd_display` picks the discrete card, and the
    /// examine text, the install text and the diagnose result all report it.
    #[test]
    fn examine_install_and_diagnose_read_the_same_adapter_on_a_two_adapter_host() {
        // The iGPU is listed first, which is where a first-match query stops.
        let inventory = parse_windows_examine_inventory(&format!("{IGPU_OLD}{DGPU_CURRENT}"));
        let summary = windows_driver_summary_from_inventory(Some(&inventory), || None);
        let info = summary.windows.expect("a driver");
        assert_eq!(info.version, "32.0.23033.1002", "the discrete GPU's driver");

        // examine
        let examine_text = windows_summary_with_driver(Some(info.clone())).render_text();
        assert!(
            examine_text.contains("  driver_date: 2026-05-02\n"),
            "{examine_text}"
        );
        assert!(!examine_text.contains(crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID));

        // install driver
        let install = crate::windows_driver::install_driver_summary(Some(&info));
        assert!(install.contains("outdated: no"), "{install}");

        // diagnose, fed the same probe result
        let mut exam = crate::examine::Examination {
            os_family: "windows".to_owned(),
            ..crate::examine::Examination::default()
        };
        exam.set_windows_driver(inventory.amd_display_driver_info().as_ref());
        assert_eq!(exam.adrenalin_version, "32.0.23033.1002");
        assert_eq!(exam.adrenalin_date, "2026-05-02");
        let report = crate::run_diagnose(&exam, "");
        assert!(
            report
                .matched
                .iter()
                .all(|d| d.id != crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID),
            "the old iGPU driver must not be raised when the discrete GPU is chosen"
        );
    }

    /// Windows loads the Microsoft Basic Display Adapter when no AMD driver is
    /// installed. It keeps the AMD vendor id, and its placeholder 2006 date is
    /// after the year-2000 guard. Inputs are recalled from how Windows reports
    /// it, not observed on a Windows machine.
    #[test]
    fn the_microsoft_basic_display_adapter_is_not_an_old_amd_driver() {
        for text in [
            "GPU\tMicrosoft Basic Display Adapter\t10.0.26100.1\tPCI\\VEN_1002&DEV_73E0\t2006-06-21\n",
            // Named like an AMD adapter, with the operating system's version.
            "GPU\tAMD Radeon RX 6600\t10.0.19041.3636\tPCI\\VEN_1002&DEV_73E0\t2006-06-21\n",
            // The name alone, with a version that does not look like the OS's.
            "GPU\tMicrosoft Basic Display Adapter\t1.0.0.0\tPCI\\VEN_1002&DEV_73E0\t2006-06-21\n",
        ] {
            let inventory = parse_windows_examine_inventory(text);
            assert!(inventory.preferred_amd_display().is_some(), "{text}");
            assert_eq!(inventory.amd_display_driver_info(), None, "{text}");
            // The WSL and local host-driver probes read the same exclusion, so
            // a fallback driver is "no AMD display", not an installed version.
            assert_eq!(
                local_windows_host_driver_probe(Some(inventory.clone())),
                WslHostDriverProbe::NoAmdDisplay,
                "{text}"
            );
            let summary = windows_driver_summary_from_inventory(Some(&inventory), || None);
            assert_eq!(summary.windows, None, "{text}");
            // The legacy status and detail agree: no AMD driver is detected.
            assert_eq!(summary.status, "not_detected", "{text}");
            assert_eq!(summary.detail, None, "{text}");
            let rendered = windows_summary_with_driver(summary.windows).render_text();
            assert!(!rendered.contains("driver_age:"), "{rendered}");
            assert!(!rendered.contains(crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID));
        }
    }

    #[test]
    fn a_second_gpu_on_the_host_withholds_the_name() {
        let mut probed = false;
        let name = gpu_name_for_single_gpu_host(&[1], Some(2), false, || {
            probed = true;
            Some("AMD Instinct MI300X".to_owned())
        });
        assert_eq!(name, None);
        assert!(
            !probed,
            "a name that cannot be attributed must not be probed"
        );

        // Ordinal 0 on that same host is no safer: the probe answers for the
        // host's primary adapter, which the mask/enumeration order need not
        // agree with.
        assert_eq!(
            gpu_name_for_single_gpu_host(&[0], Some(2), false, || Some("AMD".to_owned())),
            None
        );
    }

    /// The ordinal guard on its own, with the host count agreeing there is one
    /// GPU — the disagreement its doc comment names (a `--gpu 1` that got past
    /// validation on a host now reporting a single card).
    ///
    /// Every other case here supplies a count that already declines, so
    /// deleting the ordinal branch left the whole suite green. This is the
    /// only call that reaches it.
    #[test]
    fn a_pinned_ordinal_the_host_count_contradicts_withholds_the_name() {
        let mut probed = false;
        let name = gpu_name_for_single_gpu_host(&[1], Some(1), false, || {
            probed = true;
            Some("AMD Instinct MI300X".to_owned())
        });
        assert_eq!(name, None);
        assert!(
            !probed,
            "an ordinal the host's own count contradicts must not be probed"
        );
    }

    #[test]
    fn a_single_unmasked_gpu_is_named() {
        for indices in [&[][..], &[0][..]] {
            assert_eq!(
                gpu_name_for_single_gpu_host(indices, Some(1), false, || Some(
                    "AMD Radeon Graphics".to_owned()
                )),
                Some("AMD Radeon Graphics".to_owned())
            );
        }
    }

    #[test]
    fn a_visibility_mask_withholds_the_name() {
        assert_eq!(
            gpu_name_for_single_gpu_host(&[0], Some(1), true, || Some("AMD".to_owned())),
            None
        );
    }

    #[test]
    fn an_unknown_gpu_count_withholds_the_name() {
        assert_eq!(
            gpu_name_for_single_gpu_host(&[0], None, false, || Some("AMD".to_owned())),
            None
        );
        // And a host with no AMD GPU at all has nothing to name.
        assert_eq!(
            gpu_name_for_single_gpu_host(&[], Some(0), false, || Some("AMD".to_owned())),
            None
        );
    }

    /// The summary takes the examination's kernel release on Linux without a
    /// second read, and an empty one is a failed read, not a release. Off Linux,
    /// or with no examination, it reads for itself. The reads are counted, so a
    /// second `uname -r` shows up as a count of 1.
    #[test]
    fn the_summary_reads_the_kernel_only_when_the_examination_did_not() {
        for (examined, linux, reads, expected) in [
            (Some("6.8.0-fake"), true, 0, Some("6.8.0-fake")),
            (Some(""), true, 0, None),
            (Some("6.8.0-fake"), false, 1, Some("read")),
            (None, true, 1, Some("read")),
            (None, false, 1, Some("read")),
        ] {
            let count = std::cell::Cell::new(0);
            let kernel = summary_kernel(examined, linux, || {
                count.set(count.get() + 1);
                Some("read".to_owned())
            });
            assert_eq!(
                (kernel.as_deref(), count.get()),
                (expected, reads),
                "{examined:?} on linux={linux}"
            );
        }
    }
}
