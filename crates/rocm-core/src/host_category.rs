// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The one host-state category `rocm examine` and `rocm diagnose` share.
//!
//! Both commands describe the same machine, and until now each did it in its
//! own vocabulary: `Examination::status` (an environment verdict), the support
//! level in [`crate::gfx_target`] (a hardware claim, rendered but never
//! serialized) and `DiagnoseReport::out_of_scope` (a platform gap). This module
//! derives one coarse answer from those facts without replacing any of them:
//! [`HostCategory`], computed by [`HostCategory::classify`] from a
//! [`HostCategoryInput`], which [`HostCategoryInput::from_examination`] builds
//! from an `Examination`, the one place the facts are read.
//!
//! The gfx tables stay in [`crate::gfx_target`]; this module only asks them
//! ([`normalize_therock_family`], [`gfx_target_has_no_rocm_build`]).
//!
//! Also here, because both the classifier and the `fix-10-container` diagnosis
//! read it: [`container_device_gaps`], the one statement of which GPU device
//! nodes a container is missing.

use serde::{Deserialize, Serialize};

use crate::examine::Gpu;
use crate::examine::{Device, Examination, WSL_PLATFORM_NOTE};
use crate::gfx_target::{
    gfx_target_from_amd_marketing_name, gfx_target_from_amd_pci_device_id,
    gfx_target_has_no_rocm_build, normalize_therock_family,
};

/// Where a user checks whether a GPU is on AMD's supported list.
///
/// The page `info-20-gpu-no-rocm-support` already names as its `doc_url`
/// (`fix/catalog.rs`); `the_compatibility_link_is_the_one_the_catalog_gives_the_unsupported_gpu_finding`
/// ties the two together so they cannot drift.
pub const HOST_COMPATIBILITY_URL: &str = "https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html";

/// The `docker run` flags that hand the AMD devices to a container, as the
/// `fix-10-container` diagnosis prints them (`check_10_container_devices` in
/// `diagnose/linux.rs`; `the_container_notice_advises_the_flags_fix_10_prints_for_the_same_container`
/// keeps the two in step).
const FLAG_KFD: &str = "--device=/dev/kfd";
const FLAG_DRI: &str = "--device=/dev/dri";
const FLAG_RENDER_GROUP: &str = "--group-add render";
#[cfg(test)]
const CONTAINER_DEVICE_FLAGS: [&str; 3] = [FLAG_KFD, FLAG_DRI, FLAG_RENDER_GROUP];

/// What kind of machine this is, for the purposes of "can ROCm be used here".
///
/// Coarse on purpose: the finer hardware claim (Vulkan-only, Vulkan
/// unconfirmed, no backend) stays in the support level the `rocm_support` line
/// renders, and the environment verdict stays in `Examination::status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HostCategory {
    /// WSL2, or a container that cannot see the GPU device nodes. The
    /// environment is what limits ROCm here, not the hardware.
    PlatformLimited,
    /// No AMD GPU was found.
    NoGpu,
    /// An AMD GPU is present, but this CLI cannot place it: its gfx target was
    /// not reported, or is in neither the supported families nor the
    /// known-unsupported list. A gap in what the CLI knows, not a verdict on
    /// the card.
    UnrecognizedDevice,
    /// Every AMD GPU is a target known to have no ROCm build.
    UnsupportedHardware,
    /// An AMD GPU in a supported family is present.
    Supported,
}

impl HostCategory {
    /// The value `--json` carries and the notice header prints.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlatformLimited => "platform-limited",
            Self::NoGpu => "no-gpu",
            Self::UnrecognizedDevice => "unrecognized-device",
            Self::UnsupportedHardware => "unsupported-hardware",
            Self::Supported => "supported",
        }
    }

    /// The category of the host an examination describes: what `rocm diagnose`
    /// and `rocm examine --json` both state, computed here so they cannot
    /// classify one examination two ways.
    pub fn of_examination(e: &Examination) -> Option<Self> {
        Self::classify(&HostCategoryInput::from_examination(e))
    }

    /// The notice for the host an examination describes, or `None` when its
    /// category has none to give: the one source both `rocm examine` and
    /// `rocm diagnose` print from.
    pub fn notice_of_examination(e: &Examination) -> Option<String> {
        let input = HostCategoryInput::from_examination(e);
        Self::classify(&input)?.notice(&input)
    }

    /// The category of the host `input` describes.
    ///
    /// Precedence: WSL (platform-limited), then an unsupported platform
    /// (`None`), then a container missing `/dev/kfd` (platform-limited), then no
    /// GPU, then supported if any GPU is, then unrecognized if any is, and
    /// otherwise unsupported hardware. On WSL the category is platform-limited
    /// whatever the Windows-side GPU is; the hardware detail stays in the
    /// `rocm_support` line. `None` when the platform is neither Linux, Windows nor WSL2: those
    /// are out of scope, and a made-up category would read as a verdict.
    ///
    /// The per-GPU rule is host-wide, as in `check_20_gpu_unsupported_by_rocm`:
    /// one supported GPU is enough for the host to have ROCm support, so an
    /// odd integrated GPU beside a supported discrete card does not turn a
    /// working machine into an unrecognized one.
    pub fn classify(input: &HostCategoryInput) -> Option<Self> {
        if input.is_wsl {
            return Some(Self::PlatformLimited);
        }
        if !input.os_supported {
            return None;
        }
        if input.container_kind.is_some()
            && input
                .container_device_gaps
                .iter()
                .any(|gap| gap.hides_gpu())
        {
            return Some(Self::PlatformLimited);
        }
        if input.amd_gpus.is_empty() {
            return Some(Self::NoGpu);
        }
        if input.amd_gpus.iter().any(AmdGpuFacts::is_supported) {
            return Some(Self::Supported);
        }
        if input.amd_gpus.iter().any(AmdGpuFacts::is_unrecognized) {
            return Some(Self::UnrecognizedDevice);
        }
        Some(Self::UnsupportedHardware)
    }

    /// The dedicated notice for the two categories that need explaining, plain
    /// ASCII with a `Host category:` header; `None` for the others, which say
    /// everything in the report itself.
    pub fn notice(self, input: &HostCategoryInput) -> Option<String> {
        match self {
            Self::PlatformLimited => Some(platform_limited_notice(input)),
            Self::UnrecognizedDevice => Some(unrecognized_device_notice(input)),
            Self::NoGpu | Self::UnsupportedHardware | Self::Supported => None,
        }
    }
}

impl std::fmt::Display for HostCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What one AMD GPU's identity is known to be.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AmdGpuFacts {
    /// `None` when no gfx target was reported for the device.
    pub gfx_target: Option<String>,
    /// The `vendor:device` id (`1002:7fff`), when the probe read one.
    pub pci_device_id: Option<String>,
}

impl AmdGpuFacts {
    fn is_supported(&self) -> bool {
        self.gfx_target
            .as_deref()
            .is_some_and(|gfx| normalize_therock_family(gfx).is_some())
    }

    fn is_known_unsupported(&self) -> bool {
        self.gfx_target
            .as_deref()
            .is_some_and(gfx_target_has_no_rocm_build)
    }

    fn is_unrecognized(&self) -> bool {
        !self.is_supported() && !self.is_known_unsupported()
    }
}

/// The facts [`HostCategory::classify`] reads. Built only by
/// [`HostCategoryInput::from_examination`]; the fields are public so a test can
/// state a host without probing one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostCategoryInput {
    pub is_wsl: bool,
    /// Linux, Windows or WSL2: a platform the diagnose catalog has entries for
    /// (`diagnose::platform_is_covered`), the rule behind `out_of_scope`. False
    /// for any other platform.
    pub os_supported: bool,
    /// The container's kind (`docker`, `podman`, or `container` when only the
    /// cgroup said so); `None` outside a container.
    pub container_kind: Option<String>,
    /// What [`container_device_gaps`] found missing or unusable. Read together
    /// with `container_kind`: only the gaps that hide the GPU make the
    /// environment the limit, and the notice names the ones found.
    pub container_device_gaps: Vec<ContainerDeviceGap>,
    /// The WSL version (`1` or `2`) the examination read, when it ran the WSL
    /// probe; `None` off WSL.
    pub wsl_version: Option<u8>,
    /// Every AMD GPU the probe found.
    pub amd_gpus: Vec<AmdGpuFacts>,
}

impl HostCategoryInput {
    /// The input for an `Examination`, which both `rocm diagnose` and
    /// `rocm examine` hold: every fact is read from it.
    ///
    /// An examination that says an AMD GPU is present but lists none (the
    /// device is known, the list was not populated) contributes one device with
    /// no identity, so it classifies as unrecognized rather than as no GPU.
    pub fn from_examination(e: &Examination) -> Self {
        let mut amd_gpus: Vec<AmdGpuFacts> = e
            .gpus
            .iter()
            .filter(|gpu| gpu.is_amd)
            .map(|gpu| AmdGpuFacts {
                gfx_target: resolved_gfx_target(gpu),
                pci_device_id: gpu.pci_device_id.clone(),
            })
            .collect();
        if amd_gpus.is_empty() && e.has_amd_gpu {
            amd_gpus.push(AmdGpuFacts::default());
        }
        Self {
            is_wsl: e.is_wsl,
            os_supported: crate::diagnose::platform_is_covered(e),
            container_kind: e.in_container.then(|| {
                if e.container_kind.is_empty() {
                    "container".to_owned()
                } else {
                    e.container_kind.clone()
                }
            }),
            container_device_gaps: container_device_gaps(e.kfd.as_ref(), &e.render_devices),
            wsl_version: e.wsl.as_ref().map(|wsl| wsl.version),
            amd_gpus,
        }
    }
}

/// The gfx target the CLI can give an examined GPU: the one the examination
/// recorded, else what the PCI-id table and then the marketing-name table say.
///
/// The same two tables, in the same order, that `rocm examine`'s summary reads
/// for the GPU it reports (`host_gpu/diagnostics.rs`), so a card whose target the
/// summary prints is not called unrecognised here because the examination's own
/// probe, with no HIP SDK or no KFD node to ask, left `gfx_target` empty.
fn resolved_gfx_target(gpu: &Gpu) -> Option<String> {
    if !gpu.gfx_target.is_empty() {
        return Some(gpu.gfx_target.clone());
    }
    let by_pci_id = gpu
        .pci_device_id
        .as_deref()
        .and_then(|id| id.split_once(':'))
        .filter(|(vendor, _)| vendor.eq_ignore_ascii_case("1002"))
        .and_then(|(_, device)| gfx_target_from_amd_pci_device_id(device));
    by_pci_id
        .or_else(|| gfx_target_from_amd_marketing_name(&gpu.name))
        .map(str::to_owned)
}

/// A GPU device node a container can be missing, or cannot use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerDeviceGap {
    /// `/dev/kfd` is absent.
    KfdMissing,
    /// `/dev/kfd` is there but the user cannot write it.
    KfdNotWritable,
    /// No `/dev/dri/renderD*` node is visible.
    NoRenderDevices,
}

impl ContainerDeviceGap {
    /// Whether the gap makes the environment the limit: only a missing
    /// `/dev/kfd`, the node ROCm opens.
    ///
    /// Not a missing render node: `check_10_container_devices` (in
    /// `diagnose/linux.rs`) scores that gap at 20 over its base of 25, below
    /// `MIN_SCORE_FOR_MATCH`, so the report beside the category calls it a weak
    /// signal and does not rank it first. A missing `/dev/kfd` clears the
    /// threshold on its own (40 over the base). Not an unwritable node either,
    /// which is a permissions problem for `rocm diagnose` to explain.
    /// `a_container_is_limited_exactly_where_fix_10_is_established` holds the
    /// category to that threshold.
    const fn hides_gpu(self) -> bool {
        matches!(self, Self::KfdMissing)
    }
}

/// Which GPU device nodes are missing or unusable, in the order the
/// `fix-10-container` evidence lists them.
///
/// A `None` kfd contributes nothing: the probe always populates it, so that is
/// a hand-built examination, which the script this mirrors also reads as "not
/// missing".
pub(crate) fn container_device_gaps(
    kfd: Option<&Device>,
    render_devices: &[Device],
) -> Vec<ContainerDeviceGap> {
    let mut gaps = Vec::new();
    if let Some(kfd) = kfd {
        if !kfd.exists {
            gaps.push(ContainerDeviceGap::KfdMissing);
        } else if kfd.user_can_write == Some(false) {
            gaps.push(ContainerDeviceGap::KfdNotWritable);
        }
    }
    if render_devices.is_empty() {
        gaps.push(ContainerDeviceGap::NoRenderDevices);
    }
    gaps
}

/// The conversion `fix-wsl-7-wsl1` prints, which the WSL 1 notice gives too
/// (`a_wsl1_host_is_not_told_it_reaches_the_gpu_through_dxg` keeps them equal).
const WSL1_CONVERSION: &str = "wsl --set-version <distro> 2";

fn platform_limited_notice(input: &HostCategoryInput) -> String {
    let header = format!("Host category: {}", HostCategory::PlatformLimited);
    if input.is_wsl {
        // WSL 1 has no GPU path at all (`fix-wsl-7-wsl1` in `diagnose/wsl.rs`),
        // which the WSL 2 note, about reaching it through `/dev/dxg`, would
        // contradict.
        if input.wsl_version == Some(1) {
            return format!(
                "{header}\n\
                 Detected WSL 1. WSL 1 exposes no GPU device at all, so ROCm cannot use a GPU from this distro. \
                 Convert it to WSL 2 from Windows PowerShell: `{WSL1_CONVERSION}`."
            );
        }
        return format!("{header}\n{WSL_PLATFORM_NOTE}");
    }
    let kind = input.container_kind.as_deref().unwrap_or("container");
    // Only what was found missing, and only the flags that put it back. The
    // notice is printed for a hidden `/dev/kfd`, so it is always named.
    let render_missing = input
        .container_device_gaps
        .contains(&ContainerDeviceGap::NoRenderDevices);
    let (missing, flags) = if render_missing {
        (
            "/dev/kfd or any /dev/dri/renderD* node",
            format!("{FLAG_KFD} {FLAG_DRI} {FLAG_RENDER_GROUP}"),
        )
    } else {
        ("/dev/kfd", format!("{FLAG_KFD} {FLAG_RENDER_GROUP}"))
    };
    format!(
        "{header}\n\
         This {kind} cannot see {missing}, so ROCm cannot use a GPU from here.\n\
         If the host has an AMD GPU, the container is the limit: start it with {flags}."
    )
}

fn unrecognized_device_notice(input: &HostCategoryInput) -> String {
    let mut lines = vec![
        format!("Host category: {}", HostCategory::UnrecognizedDevice),
        "An AMD GPU was found, but this CLI could not place it, so it cannot say whether ROCm supports it.".to_owned(),
    ];
    for gpu in input.amd_gpus.iter().filter(|gpu| gpu.is_unrecognized()) {
        // Two different reasons, said apart: a target the tables have no entry
        // for, and a card no target could be read for at all. Only the first is
        // a card this CLI does not know.
        let gfx = gpu.gfx_target.as_deref().map_or_else(
            || "could not be read".to_owned(),
            |target| format!("{target} (not in this CLI's tables)"),
        );
        let pci = gpu.pci_device_id.as_deref().unwrap_or("not read");
        lines.push(format!("  device: gfx target {gfx}, PCI id {pci}"));
    }
    lines.push(format!(
        "Check the GPU against AMD's system requirements: {HOST_COMPATIBILITY_URL}"
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examine::Gpu;

    fn gpu(gfx: &str) -> Gpu {
        Gpu {
            name: "GPU".to_owned(),
            gfx_target: gfx.to_owned(),
            pci_id: "0000:03:00.0".to_owned(),
            is_apu: None,
            is_amd: true,
            pci_device_id: None,
        }
    }

    fn linux_host(gfx_targets: &[&str]) -> Examination {
        let gpus: Vec<Gpu> = gfx_targets.iter().map(|gfx| gpu(gfx)).collect();
        Examination {
            os_family: "linux".to_owned(),
            has_amd_gpu: !gpus.is_empty(),
            gpus,
            ..Examination::default()
        }
    }

    fn device(exists: bool, can_write: Option<bool>) -> Device {
        Device {
            path: "/dev/kfd".to_owned(),
            exists,
            user_can_write: can_write,
            ..Device::default()
        }
    }

    fn category_of(e: &Examination) -> Option<HostCategory> {
        HostCategory::classify(&HostCategoryInput::from_examination(e))
    }

    /// An examination inside a container, with or without the GPU nodes.
    fn container_host(gfx_targets: &[&str], nodes_visible: bool) -> Examination {
        let mut e = linux_host(gfx_targets);
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        e.kfd = Some(device(nodes_visible, Some(true)));
        e.render_devices = if nodes_visible {
            vec![device(true, Some(true))]
        } else {
            Vec::new()
        };
        e
    }

    #[test]
    fn a_supported_gpu_is_supported() {
        assert_eq!(
            category_of(&linux_host(&["gfx1100"])),
            Some(HostCategory::Supported)
        );
    }

    #[test]
    fn a_gpu_with_no_rocm_build_is_unsupported_hardware() {
        assert_eq!(
            category_of(&linux_host(&["gfx90c"])),
            Some(HostCategory::UnsupportedHardware)
        );
        assert_eq!(
            category_of(&linux_host(&["GFX90C:xnack-"])),
            Some(HostCategory::UnsupportedHardware),
            "the same token-normalised predicate the install refusal uses"
        );
    }

    #[test]
    fn a_target_no_table_knows_is_an_unrecognized_device() {
        assert_eq!(
            category_of(&linux_host(&["gfx9999"])),
            Some(HostCategory::UnrecognizedDevice)
        );
    }

    #[test]
    fn a_gpu_with_no_reported_target_is_an_unrecognized_device_not_no_gpu() {
        assert_eq!(
            category_of(&linux_host(&[""])),
            Some(HostCategory::UnrecognizedDevice)
        );
        let mut listed_nowhere = linux_host(&[]);
        listed_nowhere.has_amd_gpu = true;
        assert_eq!(
            category_of(&listed_nowhere),
            Some(HostCategory::UnrecognizedDevice),
            "an examination that says a GPU is present but lists none is still not 'no GPU'"
        );
    }

    #[test]
    fn a_host_with_no_amd_gpu_is_no_gpu() {
        assert_eq!(category_of(&linux_host(&[])), Some(HostCategory::NoGpu));
    }

    #[test]
    fn a_gpu_that_is_not_amd_does_not_count() {
        let mut e = linux_host(&[]);
        e.gpus.push(Gpu {
            name: "Other".to_owned(),
            gfx_target: "gfx1100".to_owned(),
            pci_id: "0000:01:00.0".to_owned(),
            is_apu: None,
            is_amd: false,
            pci_device_id: None,
        });
        e.has_nvidia_gpu = true;
        assert_eq!(category_of(&e), Some(HostCategory::NoGpu));
    }

    #[test]
    fn wsl_is_platform_limited_whatever_the_gpu_is() {
        for targets in [&["gfx1100"][..], &["gfx90c"], &["gfx9999"], &[]] {
            let mut e = linux_host(targets);
            e.is_wsl = true;
            assert_eq!(
                category_of(&e),
                Some(HostCategory::PlatformLimited),
                "targets {targets:?}"
            );
        }
        let mut windows_side_gpu_only = linux_host(&[]);
        windows_side_gpu_only.is_wsl = true;
        windows_side_gpu_only.has_amd_gpu = true;
        assert_eq!(
            category_of(&windows_side_gpu_only),
            Some(HostCategory::PlatformLimited),
            "the WSL shape: has_amd_gpu with an empty device list"
        );
    }

    #[test]
    fn a_container_that_cannot_see_the_gpu_nodes_is_platform_limited() {
        assert_eq!(
            category_of(&container_host(&[], false)),
            Some(HostCategory::PlatformLimited)
        );
        assert_eq!(
            category_of(&container_host(&["gfx1100"], false)),
            Some(HostCategory::PlatformLimited),
            "the limit wins over a GPU the container can list but not reach"
        );
    }

    #[test]
    fn a_container_that_reaches_a_supported_gpu_keeps_its_hardware_category() {
        assert_eq!(
            category_of(&container_host(&["gfx1100"], true)),
            Some(HostCategory::Supported)
        );
        assert_eq!(
            category_of(&container_host(&["gfx90c"], true)),
            Some(HostCategory::UnsupportedHardware)
        );
    }

    #[test]
    fn a_container_that_cannot_write_kfd_is_not_platform_limited() {
        let mut e = container_host(&["gfx1100"], true);
        e.kfd = Some(device(true, Some(false)));
        assert_eq!(
            category_of(&e),
            Some(HostCategory::Supported),
            "a permissions problem is a finding for rocm diagnose, not a platform limit"
        );
    }

    #[test]
    fn a_container_on_wsl_is_platform_limited_by_wsl() {
        let mut e = container_host(&["gfx1100"], true);
        e.is_wsl = true;
        let input = HostCategoryInput::from_examination(&e);
        let category = HostCategory::classify(&input).expect("category");
        assert_eq!(category, HostCategory::PlatformLimited);
        let notice = category.notice(&input).expect("notice");
        assert!(notice.contains(WSL_PLATFORM_NOTE), "{notice}");
        assert!(!notice.contains("This docker"), "{notice}");
    }

    #[test]
    fn a_platform_other_than_linux_windows_or_wsl_has_no_category() {
        let mut e = linux_host(&["gfx1100"]);
        e.os_family = "darwin".to_owned();
        assert_eq!(category_of(&e), None);
        e.os_family = "unknown".to_owned();
        assert_eq!(category_of(&e), None);
    }

    #[test]
    fn windows_is_classified_by_its_gpus() {
        let mut e = linux_host(&["gfx1100"]);
        e.os_family = "windows".to_owned();
        assert_eq!(category_of(&e), Some(HostCategory::Supported));
    }

    #[test]
    fn one_supported_gpu_makes_the_host_supported() {
        assert_eq!(
            category_of(&linux_host(&["gfx90c", "gfx1100"])),
            Some(HostCategory::Supported)
        );
        assert_eq!(
            category_of(&linux_host(&["gfx9999", "gfx1100"])),
            Some(HostCategory::Supported)
        );
    }

    #[test]
    fn without_a_supported_gpu_an_unrecognized_one_outranks_an_unsupported_one() {
        assert_eq!(
            category_of(&linux_host(&["gfx90c", "gfx9999"])),
            Some(HostCategory::UnrecognizedDevice)
        );
        assert_eq!(
            category_of(&linux_host(&["gfx90c", "gfx90c"])),
            Some(HostCategory::UnsupportedHardware)
        );
    }

    #[test]
    fn a_degraded_probe_still_has_a_category() {
        let mut e = linux_host(&["gfx1100"]);
        e.probe_failures.push("lspci failed".to_owned());
        assert_eq!(category_of(&e), Some(HostCategory::Supported));
    }

    #[test]
    fn the_category_serializes_as_kebab_case_and_round_trips() {
        for (category, text) in [
            (HostCategory::PlatformLimited, "platform-limited"),
            (HostCategory::NoGpu, "no-gpu"),
            (HostCategory::UnrecognizedDevice, "unrecognized-device"),
            (HostCategory::UnsupportedHardware, "unsupported-hardware"),
            (HostCategory::Supported, "supported"),
        ] {
            let json = serde_json::to_string(&category).expect("serialize");
            assert_eq!(json, format!("\"{text}\""));
            assert_eq!(category.as_str(), text);
            assert_eq!(category.to_string(), text);
            let back: HostCategory = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, category);
        }
    }

    fn input_with(gpus: Vec<AmdGpuFacts>) -> HostCategoryInput {
        HostCategoryInput {
            os_supported: true,
            amd_gpus: gpus,
            ..HostCategoryInput::default()
        }
    }

    #[test]
    fn only_platform_limited_and_unrecognized_get_a_notice() {
        let supported = input_with(vec![AmdGpuFacts {
            gfx_target: Some("gfx1100".to_owned()),
            pci_device_id: None,
        }]);
        for category in [
            HostCategory::NoGpu,
            HostCategory::UnsupportedHardware,
            HostCategory::Supported,
        ] {
            assert_eq!(category.notice(&supported), None, "{category}");
        }
        assert!(HostCategory::PlatformLimited.notice(&supported).is_some());
        assert!(
            HostCategory::UnrecognizedDevice
                .notice(&supported)
                .is_some()
        );
    }

    #[test]
    fn the_notice_for_an_examined_host_shows_the_device_id_the_probe_read() {
        let mut e = linux_host(&["gfx9999"]);
        e.gpus[0].pci_device_id = Some("1002:7fff".to_owned());
        let input = HostCategoryInput::from_examination(&e);
        let category = HostCategory::classify(&input).expect("category");
        assert_eq!(category, HostCategory::UnrecognizedDevice);
        let notice = category.notice(&input).expect("notice");
        assert!(
            notice.contains(
                "device: gfx target gfx9999 (not in this CLI's tables), PCI id 1002:7fff"
            ),
            "{notice}"
        );
    }

    /// The examination's own probe leaves `gfx_target` empty where it had nothing
    /// to ask (no HIP SDK, no KFD node), so the category reads the same PCI-id and
    /// marketing-name tables `rocm examine`'s summary does.
    #[test]
    fn a_gpu_with_no_recorded_target_is_placed_by_the_tables_the_summary_reads() {
        let placed = |name: &str, pci_device_id: Option<&str>| {
            let mut e = linux_host(&[""]);
            e.gpus[0].name = name.to_owned();
            e.gpus[0].pci_device_id = pci_device_id.map(str::to_owned);
            HostCategory::of_examination(&e)
        };
        assert_eq!(
            placed("GPU", Some("1002:1636")),
            Some(HostCategory::UnsupportedHardware),
            "the PCI-id table: Renoir is gfx90c, which has no ROCm build"
        );
        assert_eq!(
            placed("AMD Radeon RX 7900 XTX", Some("1002:744c")),
            Some(HostCategory::Supported),
            "the marketing-name table, when the id has no entry"
        );
        assert_eq!(
            placed("AMD Radeon RX 7900 XTX", None),
            Some(HostCategory::Supported),
            "the name alone"
        );
        assert_eq!(
            placed("GPU", Some("10de:1636")),
            Some(HostCategory::UnrecognizedDevice),
            "an id from another vendor is not looked up in AMD's table"
        );
        assert_eq!(
            placed("GPU", Some("1002:7fff")),
            Some(HostCategory::UnrecognizedDevice),
            "an id and a name in no table leave the card unplaced"
        );
    }

    #[test]
    fn a_card_no_target_could_be_read_for_is_not_said_to_be_unknown_to_the_cli() {
        let input = input_with(vec![AmdGpuFacts {
            gfx_target: None,
            pci_device_id: None,
        }]);
        let notice = HostCategory::UnrecognizedDevice
            .notice(&input)
            .expect("notice");
        assert!(
            notice.contains("device: gfx target could not be read, PCI id not read"),
            "{notice}"
        );
        assert!(!notice.contains("not in this CLI's tables"), "{notice}");
        assert!(!notice.contains("does not recognise"), "{notice}");
    }

    #[test]
    fn the_unrecognized_notice_names_the_device_and_where_to_check() {
        let input = input_with(vec![
            AmdGpuFacts {
                gfx_target: Some("gfx9999".to_owned()),
                pci_device_id: Some("1002:7fff".to_owned()),
            },
            AmdGpuFacts {
                gfx_target: None,
                pci_device_id: None,
            },
            AmdGpuFacts {
                gfx_target: Some("gfx90c".to_owned()),
                pci_device_id: Some("1002:1638".to_owned()),
            },
        ]);
        let notice = HostCategory::UnrecognizedDevice
            .notice(&input)
            .expect("notice");
        assert!(
            notice.starts_with("Host category: unrecognized-device\n"),
            "{notice}"
        );
        assert!(
            notice.contains(
                "device: gfx target gfx9999 (not in this CLI's tables), PCI id 1002:7fff"
            ),
            "{notice}"
        );
        assert!(
            notice.contains("device: gfx target could not be read, PCI id not read"),
            "{notice}"
        );
        assert!(
            !notice.contains("1002:1638"),
            "a device with a known verdict is not listed as unrecognised: {notice}"
        );
        assert!(notice.contains(HOST_COMPATIBILITY_URL), "{notice}");
    }

    #[test]
    fn the_container_notice_names_the_container_as_the_limit() {
        let input = HostCategoryInput::from_examination(&container_host(&[], false));
        let notice = HostCategory::PlatformLimited
            .notice(&input)
            .expect("notice");
        assert!(
            notice.starts_with("Host category: platform-limited\n"),
            "{notice}"
        );
        assert!(
            notice.contains(
                "This docker cannot see /dev/kfd or any /dev/dri/renderD* node, so ROCm cannot use a GPU from here."
            ),
            "{notice}"
        );
        assert!(
            notice.contains("the container is the limit: start it with --device=/dev/kfd"),
            "the remediation the notice prints is part of what it says: {notice}"
        );
    }

    #[test]
    fn the_wsl_notice_is_the_one_wsl_note() {
        let mut e = linux_host(&[]);
        e.is_wsl = true;
        let input = HostCategoryInput::from_examination(&e);
        let notice = HostCategory::PlatformLimited
            .notice(&input)
            .expect("notice");
        assert_eq!(
            notice,
            format!("Host category: platform-limited\n{WSL_PLATFORM_NOTE}")
        );
    }

    #[test]
    fn every_notice_is_plain_ascii() {
        let mut wsl = linux_host(&[]);
        wsl.is_wsl = true;
        let unknown = input_with(vec![AmdGpuFacts::default()]);
        for (category, input) in [
            (
                HostCategory::PlatformLimited,
                HostCategoryInput::from_examination(&wsl),
            ),
            (
                HostCategory::PlatformLimited,
                HostCategoryInput::from_examination(&container_host(&[], false)),
            ),
            (HostCategory::UnrecognizedDevice, unknown),
        ] {
            let notice = category.notice(&input).expect("notice");
            assert!(notice.is_ascii(), "{notice}");
        }
    }

    #[test]
    fn the_compatibility_link_is_the_one_the_catalog_gives_the_unsupported_gpu_finding() {
        let manifest = crate::fix::catalog_manifest();
        let entry = manifest
            .entries
            .iter()
            .find(|entry| entry.id == "info-20-gpu-no-rocm-support")
            .expect("the unsupported-GPU finding is in the catalog");
        assert_eq!(entry.doc_url.as_deref(), Some(HOST_COMPATIBILITY_URL));
    }

    #[test]
    fn device_gaps_are_reported_in_evidence_order() {
        let present = device(true, Some(true));
        let missing = device(false, None);
        let read_only = device(true, Some(false));
        assert_eq!(
            container_device_gaps(Some(&present), std::slice::from_ref(&present)),
            []
        );
        assert_eq!(
            container_device_gaps(Some(&missing), &[]),
            [
                ContainerDeviceGap::KfdMissing,
                ContainerDeviceGap::NoRenderDevices
            ]
        );
        assert_eq!(
            container_device_gaps(Some(&read_only), std::slice::from_ref(&present)),
            [ContainerDeviceGap::KfdNotWritable]
        );
        assert_eq!(
            container_device_gaps(None, &[present]),
            [],
            "an examination with no kfd entry reports no kfd gap"
        );
        assert_eq!(
            container_device_gaps(None, &[]),
            [ContainerDeviceGap::NoRenderDevices]
        );
    }

    #[test]
    fn only_a_missing_node_hides_the_gpu() {
        let present = device(true, Some(true));
        let read_only = device(true, Some(false));
        let missing = device(false, None);
        let hides = |kfd: &Device, render: &[Device]| {
            container_device_gaps(Some(kfd), render)
                .into_iter()
                .any(ContainerDeviceGap::hides_gpu)
        };
        assert!(!hides(&present, std::slice::from_ref(&present)));
        assert!(!hides(&read_only, std::slice::from_ref(&present)));
        assert!(hides(&missing, std::slice::from_ref(&present)));
        assert!(
            !hides(&present, &[]),
            "a missing render node alone is the weak signal fix-10 scores below its threshold"
        );
    }

    /// A container with exactly the given GPU nodes: `/dev/kfd` present or not,
    /// and one render node or none.
    fn container_with_nodes(kfd_present: bool, render_node: bool) -> Examination {
        let mut e = linux_host(&["gfx1100"]);
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        e.kfd = Some(device(kfd_present, Some(true)));
        e.render_devices = if render_node {
            vec![device(true, Some(true))]
        } else {
            Vec::new()
        };
        e
    }

    fn notice_text(e: &Examination) -> String {
        HostCategory::notice_of_examination(e).expect("the host has a notice")
    }

    /// `diagnose`'s own judgement of the same container: whether `fix-10-container`
    /// clears the match threshold. The category must not call a container limited
    /// where the report beside it calls the device path merely weak, or the report
    /// opens by asserting what its own findings do not establish.
    #[test]
    fn a_container_is_limited_exactly_where_fix_10_is_established() {
        use crate::diagnose::{MIN_SCORE_FOR_MATCH, diagnose};
        for (kfd_present, render_node) in
            [(true, true), (true, false), (false, true), (false, false)]
        {
            let e = container_with_nodes(kfd_present, render_node);
            let established = diagnose(&e, "")
                .matched
                .iter()
                .any(|d| d.id == "fix-10-container" && d.score >= MIN_SCORE_FOR_MATCH);
            assert_eq!(
                category_of(&e) == Some(HostCategory::PlatformLimited),
                established,
                "kfd present: {kfd_present}, render node: {render_node}"
            );
        }
    }

    #[test]
    fn a_container_with_the_kfd_node_and_no_render_node_keeps_its_hardware_category() {
        let e = container_with_nodes(true, false);
        assert_eq!(category_of(&e), Some(HostCategory::Supported));
        assert_eq!(HostCategory::notice_of_examination(&e), None);
    }

    #[test]
    fn the_container_notice_names_and_advises_only_what_is_missing() {
        let kfd_only = notice_text(&container_with_nodes(false, true));
        assert!(kfd_only.contains("/dev/kfd"), "{kfd_only}");
        assert!(!kfd_only.contains("renderD"), "{kfd_only}");
        assert!(kfd_only.contains("--device=/dev/kfd"), "{kfd_only}");
        assert!(!kfd_only.contains("--device=/dev/dri"), "{kfd_only}");

        let both = notice_text(&container_with_nodes(false, false));
        assert!(both.contains("/dev/kfd"), "{both}");
        assert!(both.contains("renderD"), "{both}");
        assert!(both.contains("--device=/dev/kfd"), "{both}");
        assert!(both.contains("--device=/dev/dri"), "{both}");
    }

    /// The flags a container notice advises are the ones `fix-10-container`
    /// prints for the same container, each of them, from the rendered notice.
    #[test]
    fn the_container_notice_advises_the_flags_fix_10_prints_for_the_same_container() {
        let e = container_with_nodes(false, false);
        let notice = notice_text(&e);
        let fix_10 = crate::diagnose::diagnose(&e, "")
            .matched
            .into_iter()
            .find(|d| d.id == "fix-10-container")
            .and_then(|d| d.fix)
            .expect("fix-10 offers a fix")
            .commands
            .join("\n");
        for flag in CONTAINER_DEVICE_FLAGS {
            assert!(
                notice.contains(flag),
                "the notice does not advise {flag}:\n{notice}"
            );
            assert!(fix_10.contains(flag), "fix-10 does not print {flag}");
        }
    }

    /// WSL 1 has no GPU path at all, which is what `fix-wsl-7-wsl1` says; the
    /// notice must not say the GPU is reached through `/dev/dxg`.
    #[test]
    fn a_wsl1_host_is_not_told_it_reaches_the_gpu_through_dxg() {
        let mut e = linux_host(&["gfx1100"]);
        e.is_wsl = true;
        e.wsl = Some(crate::examine::WslFacts {
            version: 1,
            ..crate::examine::WslFacts::default()
        });
        assert_eq!(category_of(&e), Some(HostCategory::PlatformLimited));
        let notice = notice_text(&e);
        assert!(notice.contains("WSL 1"), "{notice}");
        assert!(!notice.contains("Detected WSL2"), "{notice}");
        assert!(!notice.contains("/dev/dxg"), "{notice}");
        let fix_wsl_7 = crate::diagnose::diagnose(&e, "")
            .matched
            .into_iter()
            .find(|d| d.id == "fix-wsl-7-wsl1")
            .and_then(|d| d.fix)
            .expect("fix-wsl-7 offers the conversion")
            .commands
            .join("\n");
        assert!(
            fix_wsl_7.contains("wsl --set-version <distro> 2")
                && notice.contains("wsl --set-version <distro> 2"),
            "the notice and fix-wsl-7 give the same conversion:\n{notice}\n{fix_wsl_7}"
        );
    }

    #[test]
    fn a_wsl2_host_gets_the_wsl2_note_and_a_host_that_stated_no_version_does_too() {
        for version in [2, 0] {
            let mut e = linux_host(&[]);
            e.is_wsl = true;
            e.wsl = Some(crate::examine::WslFacts {
                version,
                ..crate::examine::WslFacts::default()
            });
            assert_eq!(
                notice_text(&e),
                format!("Host category: platform-limited\n{WSL_PLATFORM_NOTE}"),
                "version {version}"
            );
        }
    }
}
