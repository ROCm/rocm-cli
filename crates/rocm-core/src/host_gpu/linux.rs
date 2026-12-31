// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Linux sysfs, KFD and DRM probes: the KFD topology, the DRM ip-discovery gfx target,
//! the amdgpu device and driver-version reads, and the primary-GPU name.

#[cfg(any(target_os = "linux", test))]
use crate::gfx_target::{gfx_target_from_gc_version, parse_linux_kfd_gfx_target};
#[cfg(target_os = "linux")]
use crate::runtime_is_linux;
use crate::{host_path, probe_exec};
use std::fs;
use std::path::Path;

#[cfg(target_os = "linux")]
pub(super) fn detect_linux_primary_gpu_name() -> Option<String> {
    if !runtime_is_linux() {
        return None;
    }

    let entries = fs::read_dir(host_path("/sys/class/drm")).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device_dir = entry.path().join("device");
        if !is_amdgpu_device(&device_dir) {
            continue;
        }
        for file_name in ["product_name", "product", "model"] {
            let Some(value) = fs::read_to_string(device_dir.join(file_name)).ok() else {
                continue;
            };
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
pub(super) const fn detect_linux_primary_gpu_name() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn detect_linux_sysfs_gfx_target() -> Option<String> {
    if !runtime_is_linux() {
        return None;
    }

    detect_linux_kfd_gfx_target().or_else(detect_linux_drm_ip_discovery_gfx_target)
}

#[cfg(not(target_os = "linux"))]
pub(crate) const fn detect_linux_sysfs_gfx_target() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
pub(crate) fn detect_linux_kfd_gfx_target() -> Option<String> {
    detect_kfd_gfx_target_in(&host_path("/sys/class/kfd/kfd/topology/nodes"))
}

/// One GPU as the kernel's KFD topology describes it.
///
/// This is the *kernel's* answer to "which GPUs exist here", which is a
/// different question from the one the PCI bus answers. In a container the bus
/// still carries every card the host has, while KFD carries only the devices
/// passed through — so this is what `examine` must count, and the PCI scan is
/// only good for naming what it finds here.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KfdGpuNode {
    /// The node's PCI address as `lspci -D` spells it (`0000:11:00.0`), or
    /// empty when the node does not state a usable one.
    pub(crate) pci_id: String,
    /// The node's own gfx target (`gfx942`), or empty when unparseable.
    ///
    /// Per-node, so it can be attributed to a particular device: an APU+dGPU
    /// host reports two different targets and each belongs to exactly one card.
    pub(crate) gfx_target: String,
}

/// Every GPU the KFD topology describes, in node order, read from a
/// caller-supplied nodes directory. `None` when the topology could not be read
/// at all, which callers must treat as "cannot say" rather than as "no GPUs".
///
/// Same planted-directory seam and cfg gating as [`detect_kfd_gfx_target_in`].
/// The `/sys` path lives in the probe that calls this
/// (`examine::linux_gpus::probe_gpus_kernel_membership_in`), so that probe's own wiring is
/// drivable from a test too rather than only the reconcile it hands off to.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn kfd_gpu_nodes_in(nodes_dir: &Path) -> Option<Vec<KfdGpuNode>> {
    let mut nodes: Vec<((u64, String), KfdGpuNode)> = fs::read_dir(nodes_dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let version = kfd_node_gfx_target_version(&path)?;
            if !kfd_gfx_target_version_is_gpu(version.trim()) {
                return None;
            }
            let properties = fs::read_to_string(path.join("properties")).unwrap_or_default();
            Some((
                natural_node_order(&entry.file_name().to_string_lossy()),
                KfdGpuNode {
                    pci_id: kfd_node_pci_id(&properties).unwrap_or_default(),
                    gfx_target: parse_linux_kfd_gfx_target(version.trim()).unwrap_or_default(),
                },
            ))
        })
        .collect();
    // `read_dir` order is filesystem-defined, so sort on the node number for the
    // same reason `detect_kfd_gfx_target_in` does: node 0 is HIP ordinal 0.
    nodes.sort_by(|(left, _), (right, _)| left.cmp(right));
    Some(nodes.into_iter().map(|(_, node)| node).collect())
}

/// The PCI address a KFD topology node reports, spelled as `lspci -D` spells it.
///
/// KFD states the address as two decimal properties. `domain` is the PCI domain;
/// `location_id` is the kernel's `pci_dev_id()`, i.e. `(bus << 8) | devfn`, with
/// `devfn` packing the device number in bits 3..8 and the function in bits 0..3.
/// So `location_id 4352` (`0x1100`) in domain 0 is `0000:11:00.0`.
///
/// Verified against an 8-GPU MI300X host: nodes 2..9 report `location_id` 4352,
/// 12032, 17920, 23808, 35584, 43520, 49664 and 55808, which decode to exactly
/// the eight addresses `lspci -D` lists for its accelerators (EAI-8449).
///
/// `None` when the property is absent, zero, or wider than 16 bits (which
/// `pci_dev_id()` cannot produce; see [`pci_bus_device_function`]). Zero is
/// refused rather than
/// decoded: `0000:00:00.0` is the host bridge, so emitting it would be a
/// wrong-but-plausible address that could match an unrelated PCI entry.
#[cfg(any(target_os = "linux", test))]
fn kfd_node_pci_id(properties: &str) -> Option<String> {
    let location = kfd_property_value(properties, "location_id")?
        .parse::<u32>()
        .ok()?;
    let domain = kfd_property_value(properties, "domain")
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(0);
    let bdf = pci_bus_device_function(location)?;
    Some(format!("{domain:04x}:{bdf}"))
}

/// The `bus:device.function` part of a PCI address, spelled as `lspci` spells
/// it, from the kernel's `pci_dev_id()` encoding: `(bus << 8) | devfn`, with
/// `devfn` packing the device number in bits 3..8 and the function in bits
/// 0..3. So `4352` (`0x1100`) is `11:00.0`.
///
/// Two readings carry an address in this encoding, and both decode through
/// here so they cannot disagree about a card: the KFD topology's `location_id`
/// (`kfd_node_pci_id`, which adds the `domain` property in front) and
/// `rocminfo`'s per-agent `BDFID`, which has no domain at all
/// (`examine::linux_gpus`, which matches each `rocminfo` agent onto the GPU
/// with this address).
///
/// `None` for zero, for the reason `kfd_node_pci_id` gives: `00:00.0` is the
/// host bridge, and `rocminfo` prints `BDFID: 0` for its CPU agents, so a zero
/// is "no address" rather than an address that could match an unrelated entry.
/// `None` above `0xffff` too, which the encoding cannot produce.
pub(crate) fn pci_bus_device_function(dev_id: u32) -> Option<String> {
    // Above 16 bits is no `pci_dev_id()`: decoding only the low 16 would turn
    // it into an address that could belong to another card.
    if dev_id == 0 || dev_id > 0xffff {
        return None;
    }
    let bus = (dev_id >> 8) & 0xff;
    let device = (dev_id >> 3) & 0x1f;
    let function = dev_id & 0x7;
    Some(format!("{bus:02x}:{device:02x}.{function}"))
}

/// The KFD-topology read, against a caller-supplied nodes directory.
///
/// Split out so it can be driven against a planted directory: the hosts where
/// this matters most (an Instinct box with no `lspci`) are exactly the ones a
/// test cannot run on. Same seam as `discover_rocm_installs_in`.
///
/// Gated the same way as `parse_linux_kfd_gfx_target`, which it calls: present
/// on Linux and under `cfg(test)` everywhere, so the tests run on every platform
/// without the function existing in a Windows release build that can never use
/// it. (`target_os` alone would have left the tests Linux-only; `test` alone
/// would not compile on Windows CI, which is how this was found.)
#[cfg(any(target_os = "linux", test))]
fn detect_kfd_gfx_target_in(nodes_dir: &Path) -> Option<String> {
    let mut targets: Vec<(String, String)> = fs::read_dir(nodes_dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let value = kfd_node_gfx_target_version(&entry.path())?;
            let token = parse_linux_kfd_gfx_target(value.trim())?;
            Some((entry.file_name().to_string_lossy().into_owned(), token))
        })
        .collect();
    // `read_dir` order is filesystem-defined, so a multi-node box could report a
    // different GPU run to run. Node directories are numbered (`0`, `1`, ... on
    // a real KFD; `node0`, `node1`, ... in planted fixtures), so sorting on the
    // trailing number makes the answer stable and picks the lowest-numbered
    // node, which is the one HIP ordinal 0 refers to.
    targets.sort_by_key(|(name, _)| natural_node_order(name));
    targets.into_iter().next().map(|(_, token)| token)
}

/// Sort key for a KFD node directory name: its trailing number when it has one,
/// so `node9` precedes `node10` rather than following it lexicographically.
#[cfg(any(target_os = "linux", test))]
fn natural_node_order(name: &str) -> (u64, String) {
    let digits: String = name
        .chars()
        .skip_while(|ch| !ch.is_ascii_digit())
        .take_while(char::is_ascii_digit)
        .collect();
    (
        digits.parse::<u64>().unwrap_or(u64::MAX),
        name.to_ascii_lowercase(),
    )
}

/// Count AMD (`amdgpu`) primary DRM cards under `/sys/class/drm` (`card0`,
/// `card1`, …), skipping connector sub-nodes like `card0-DP-1`. `None` when the
/// DRM class dir can't be read; `Some(0)` when it is readable with no AMD card.
#[cfg(target_os = "linux")]
pub(super) fn linux_drm_amdgpu_card_count() -> Option<usize> {
    linux_drm_amdgpu_card_count_in(&host_path("/sys/class/drm"))
}

/// The DRM card count, against a caller-supplied `/sys/class/drm`.
///
/// Split out for the same reason as `linux_kfd_gpu_node_count_in`: this half of
/// the serve pre-flight's "is there a GPU here" answer is what carries a host
/// whose KFD reports no compute node — the gfx90c APUs
/// `unsupported_host_gpu_message` sends to Lemonade among them — and no CI lane
/// has that hardware. Planting the directory is the only way the composed
/// answer can be asserted at all; see
/// `a_gfx90c_host_the_kernel_gives_no_compute_node_still_has_a_usable_gpu`.
#[cfg(any(target_os = "linux", test))]
pub(super) fn linux_drm_amdgpu_card_count_in(class_dir: &Path) -> Option<usize> {
    let entries = fs::read_dir(class_dir).ok()?;
    let count = entries
        .flatten()
        .filter(|entry| {
            let card_path = entry.path();
            let Some(name) = card_path.file_name().and_then(|value| value.to_str()) else {
                return false;
            };
            name.starts_with("card")
                && !name.contains('-')
                && is_amdgpu_device(&card_path.join("device"))
        })
        .count();
    Some(count)
}

/// The amdgpu GTT aperture cap, in bytes, for the one AMD DRM card this host
/// has. `None` when there is no such figure to read.
///
/// `mem_info_gtt_total` is the kernel's own ceiling on how much system memory
/// the amdgpu allocator may hand out as GPU-addressable GTT. That is the pool an
/// engine serves a model from on an APU, where `mem_info_vram_total` reports only
/// the fixed BIOS carve-out. It is a *measurement*, not the "half of installed
/// RAM" rule of thumb that happens to be the driver's default: `amdgpu.gttsize`
/// and the BIOS both move it, and the point of reading the file is that whatever
/// moved it is already accounted for.
///
/// Reads through [`host_path`], so the E2E suite can plant one.
#[cfg(target_os = "linux")]
pub(super) fn linux_drm_amdgpu_gtt_total_bytes() -> Option<u64> {
    linux_drm_amdgpu_gtt_total_bytes_in(&host_path("/sys/class/drm"))
}

/// [`linux_drm_amdgpu_gtt_total_bytes`] against a caller-supplied DRM class
/// directory, so it can be driven from a planted tree rather than only on a
/// machine that has the file. Same seam as [`linux_kfd_gpu_node_count_in`].
///
/// Enumerates primary `card<N>` nodes the same way
/// [`linux_drm_amdgpu_card_count`] does (connector sub-nodes like `card0-DP-1`
/// skipped, [`is_amdgpu_device`] deciding what is an AMD card) and answers only
/// when **exactly one** AMD card is found. More than one card is ambiguous: this
/// figure is attributed to a particular device by the caller, and the GTT
/// aperture is per-device, so handing back one card's figure for a host that has
/// two would name the wrong pool. Zero AMD cards is `None`, the same "nothing to
/// report" the caller gets from an unreadable file.
#[cfg(any(target_os = "linux", test))]
fn linux_drm_amdgpu_gtt_total_bytes_in(drm_dir: &Path) -> Option<u64> {
    let mut found: Option<u64> = None;
    let mut cards = 0usize;
    for entry in fs::read_dir(drm_dir).ok()?.flatten() {
        let card_path = entry.path();
        let Some(name) = card_path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let device_dir = card_path.join("device");
        if !is_amdgpu_device(&device_dir) {
            continue;
        }
        cards += 1;
        if let Some(bytes) = read_sysfs_u64(&device_dir.join("mem_info_gtt_total")) {
            found = Some(bytes);
        }
    }
    // A single AMD card only: see the doc comment.
    if cards == 1 { found } else { None }
}

/// A sysfs file whose whole contents are one unsigned integer. `None` when the
/// file is absent, unreadable, or holds something else -- which is the
/// "unparseable" half of what keeps
/// [`crate::model_readiness::AcceleratorMemory::UnifiedMemoryUnreadable`] alive.
#[cfg(any(target_os = "linux", test))]
fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Count AMD GPU nodes in the KFD topology. `Some(0)` is an authoritative "no
/// GPU" (topology readable with no GPU node, or no KFD device at all); `None`
/// means the topology could not be read even though `/dev/kfd` exists, so
/// availability is unknown and must not be treated as zero.
#[cfg(target_os = "linux")]
pub(crate) fn linux_kfd_gpu_node_count() -> Option<usize> {
    linux_kfd_gpu_node_count_in(&host_path("/sys/class/kfd/kfd/topology/nodes"))
}

/// The KFD GPU-node count, against a caller-supplied nodes directory.
///
/// Split out for the same reason as [`detect_kfd_gfx_target_in`]: the hosts
/// where this matters are the ones a test cannot run on. Only the readable
/// branch is driven by tests -- the unreadable branches key off the real
/// `/dev/kfd`, which a planted directory cannot stand in for.
#[cfg(any(target_os = "linux", test))]
pub(super) fn linux_kfd_gpu_node_count_in(nodes_dir: &Path) -> Option<usize> {
    match fs::read_dir(nodes_dir) {
        Ok(entries) => Some(
            entries
                .flatten()
                .filter(|entry| kfd_node_is_gpu(&entry.path()))
                .count(),
        ),
        Err(_) if host_path("/dev/kfd").exists() => None,
        Err(_) => Some(0),
    }
}

/// A KFD topology node is a GPU (not the CPU node) when its
/// `gfx_target_version` is a nonzero value; CPU nodes report `0`.
#[cfg(any(target_os = "linux", test))]
fn kfd_node_is_gpu(node_dir: &Path) -> bool {
    kfd_node_gfx_target_version(node_dir)
        .is_some_and(|value| kfd_gfx_target_version_is_gpu(value.trim()))
}

/// A KFD topology node's `gfx_target_version`, or `None` when the node does not
/// state one.
///
/// The kernel exposes it as a **line inside the node's `properties` file**
/// (`gfx_target_version 90402`), not as a standalone file. Reading only the
/// standalone path found nothing on every real KFD host, so target detection
/// silently fell through to the DRM ip-discovery route, which decodes a GC IP
/// version and is wrong-but-plausible on the GC 9.4.x line: an MI300X reported
/// `gfx943` where KFD plainly said `90402` (gfx942). Hosts whose ip-discovery
/// route also came up empty got `<unknown>` instead.
///
/// The standalone file is still read as a fallback, so any layout that does
/// expose it keeps working.
#[cfg(any(target_os = "linux", test))]
fn kfd_node_gfx_target_version(node_dir: &Path) -> Option<String> {
    let from_properties = fs::read_to_string(node_dir.join("properties"))
        .ok()
        .and_then(|text| kfd_property_value(&text, "gfx_target_version"));
    if from_properties.is_some() {
        return from_properties;
    }
    fs::read_to_string(node_dir.join("gfx_target_version"))
        .ok()
        .map(|value| value.trim().to_owned())
}

/// The value of one `key value` line in a KFD `properties` body.
#[cfg(any(target_os = "linux", test))]
fn kfd_property_value(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        if parts.next()? != key {
            return None;
        }
        parts.next().map(str::to_owned)
    })
}

#[cfg(any(target_os = "linux", test))]
fn kfd_gfx_target_version_is_gpu(value: &str) -> bool {
    value
        .trim()
        .parse::<u64>()
        .is_ok_and(|version| version != 0)
}

#[cfg(target_os = "linux")]
fn detect_linux_drm_ip_discovery_gfx_target() -> Option<String> {
    detect_linux_drm_ip_discovery_gfx_target_in(&host_path("/sys/class/drm"))
}

/// The DRM ip-discovery target read, against a caller-supplied `/sys/class/drm`.
///
/// Split out for the same reason as [`linux_drm_amdgpu_card_count_in`], and
/// against the *same* directory on purpose: on a host whose KFD exposes no
/// compute node this is the only route left that can name a target, so it is
/// what puts a GPU in front of `unsupported_host_gpu_message` — and it walks
/// `card*/device` under `is_amdgpu_device`, exactly the cards that count then
/// hands to the serve pre-flight. Pointing one planted tree at both is what
/// makes "the host that gets the Lemonade advice is a host serve accepts"
/// assertable rather than argued.
#[cfg(any(target_os = "linux", test))]
pub(super) fn detect_linux_drm_ip_discovery_gfx_target_in(class_dir: &Path) -> Option<String> {
    let entries = fs::read_dir(class_dir).ok()?;
    for entry in entries.flatten() {
        let card_path = entry.path();
        let Some(card_name) = card_path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !card_name.starts_with("card") || card_name.contains('-') {
            continue;
        }
        let device_dir = card_path.join("device");
        if !is_amdgpu_device(&device_dir) {
            continue;
        }
        let gc_root = device_dir.join("ip_discovery");
        let token = detect_ip_discovery_gc_target(&gc_root);
        if token.is_some() {
            return token;
        }
    }
    None
}

/// Whether a DRM `device` directory belongs to an AMD GPU: the PCI `vendor` id
/// (`0x1002`), or, when that is unreadable, an `amdgpu` `uevent` `DRIVER=` line.
///
/// Both signals are needed. A vendor-only test under-counts on hosts where
/// `vendor` is absent or unreadable, and the callers are counting *cards* — the
/// KFD/DRM count authority here and the `rocm` CLI's sysfs fallback probe — so
/// an under-count silently narrows the multi-card ordinal guard.
///
/// `pub` and not `#[cfg(target_os = "linux")]` precisely so there is one copy:
/// the CLI's fallback probe used to carry its own, with a doc comment asserting
/// the two were "the same two-signal test" and nothing holding them to it. It
/// reads files, so there is nothing platform-specific to gate, and gating it
/// would put it out of reach of a dependent crate's `cfg(test)` build.
#[must_use]
pub fn is_amdgpu_device(device_dir: &Path) -> bool {
    if let Ok(vendor) = fs::read_to_string(device_dir.join("vendor"))
        && vendor.trim().eq_ignore_ascii_case("0x1002")
    {
        return true;
    }
    if let Ok(uevent) = fs::read_to_string(device_dir.join("uevent")) {
        return uevent.lines().any(|line| line.trim() == "DRIVER=amdgpu");
    }
    false
}

#[cfg(any(target_os = "linux", test))]
fn detect_ip_discovery_gc_target(ip_discovery_dir: &Path) -> Option<String> {
    let die_entries = fs::read_dir(ip_discovery_dir.join("die")).ok()?;
    for die in die_entries.flatten() {
        let Some(gc_entries) = fs::read_dir(die.path().join("GC")).ok() else {
            continue;
        };
        for gc in gc_entries.flatten() {
            let block = gc.path();
            let Some(major) = fs::read_to_string(block.join("major"))
                .ok()
                .and_then(|value| value.trim().parse::<u32>().ok())
            else {
                continue;
            };
            let Some(minor) = fs::read_to_string(block.join("minor"))
                .ok()
                .and_then(|value| value.trim().parse::<u32>().ok())
            else {
                continue;
            };
            let Some(revision) = fs::read_to_string(block.join("revision"))
                .ok()
                .and_then(|value| value.trim().parse::<u32>().ok())
            else {
                continue;
            };
            if let Some(token) = gfx_target_from_gc_version(major, minor, revision) {
                return Some(token);
            }
        }
    }
    None
}

/// The amdgpu kernel module's version on Linux, if it reports one.
///
/// Prefers the sysfs attribute (a plain file read, no subprocess) that DKMS
/// builds of amdgpu expose. Falls back to `modinfo`, which is the only source
/// for the in-tree kernel module -- it doesn't populate
/// `/sys/module/amdgpu/version` at all.
pub(super) fn detect_linux_amdgpu_driver_version() -> Option<String> {
    if let Ok(text) = fs::read_to_string(host_path("/sys/module/amdgpu/version")) {
        let version = text.trim();
        if !version.is_empty() {
            return Some(version.to_owned());
        }
    }
    amdgpu_version_from_modinfo("modinfo", probe_exec::SHORT)
}

/// The `version:` line `modinfo amdgpu` prints, with the program and its limit
/// passed in so a test runs a stand-in program and a limit it can wait out.
fn amdgpu_version_from_modinfo(program: &str, timeout: std::time::Duration) -> Option<String> {
    let capture = probe_exec::run(program, &["amdgpu"], timeout);
    if !capture.succeeded() {
        return None;
    }
    capture
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("version:"))
        .map(str::trim)
        .filter(|version| !version.is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx_target::normalize_therock_family;
    use crate::test_support::{TestRoot, temp_app_paths};
    use anyhow::Result;

    #[test]
    fn linux_ip_discovery_gc_fixture_maps_to_gfx_target() -> Result<()> {
        let (root, _paths) = temp_app_paths("linux-ip-discovery");
        let gc = root
            .join("ip_discovery")
            .join("die")
            .join("0")
            .join("GC")
            .join("0");
        fs::create_dir_all(&gc)?;
        fs::write(gc.join("major"), "11")?;
        fs::write(gc.join("minor"), "0")?;
        fs::write(gc.join("revision"), "3")?;

        assert_eq!(
            detect_ip_discovery_gc_target(&root.join("ip_discovery")),
            Some("gfx1103".to_owned())
        );

        // KNOWN WRONG, and pinned so the gap stays visible: on the GC 9.4.x line
        // the GC IP version is not the LLVM target. Aldebaran (MI200/MI250)
        // reports GC 9.4.2 here but is gfx90a, so this path yields MI300's target
        // instead and resolves to the wrong TheRock family — the right wheel for
        // this host is `gfx90a`. Pre-existing: the decimal encoding produced
        // `gfx942` for 9/4/2 too, so the hex fix neither caused nor closes it.
        // Fixing it needs a GC-IP-version → target table for GC 9.4.x
        // (9.4.0/9.4.1/9.4.3 are gfx906/gfx908/gfx942), not a different encoding.
        fs::write(gc.join("major"), "9")?;
        fs::write(gc.join("minor"), "4")?;
        fs::write(gc.join("revision"), "2")?;
        let aldebaran = detect_ip_discovery_gc_target(&root.join("ip_discovery"));
        assert_eq!(aldebaran, Some("gfx942".to_owned()));
        assert_eq!(
            normalize_therock_family(&aldebaran.expect("target")),
            Some("gfx94X-dcgpu".to_owned())
        );

        fs::remove_dir_all(root).ok();
        Ok(())
    }

    #[test]
    fn linux_amdgpu_device_fixture_accepts_vendor_or_uevent_driver() -> Result<()> {
        let (root, _paths) = temp_app_paths("linux-amdgpu-device");
        let vendor = root.join("vendor");
        fs::create_dir_all(&root)?;
        fs::write(&vendor, "0x1002\n")?;
        assert!(is_amdgpu_device(&root));
        fs::remove_file(&vendor)?;
        fs::write(root.join("uevent"), "DRIVER=amdgpu\n")?;
        assert!(is_amdgpu_device(&root));
        fs::write(root.join("uevent"), "DRIVER=i915\n")?;
        assert!(!is_amdgpu_device(&root));
        fs::remove_dir_all(root).ok();
        Ok(())
    }

    /// Plant one DRM card under `drm_dir`, with whatever of the two memory
    /// counters the caller names.
    fn plant_drm_card(
        drm_dir: &Path,
        name: &str,
        vendor: &str,
        gtt_total: Option<&str>,
        vram_total: Option<&str>,
    ) -> Result<()> {
        let device = drm_dir.join(name).join("device");
        fs::create_dir_all(&device)?;
        fs::write(device.join("vendor"), format!("{vendor}\n"))?;
        if let Some(gtt) = gtt_total {
            fs::write(device.join("mem_info_gtt_total"), format!("{gtt}\n"))?;
        }
        if let Some(vram) = vram_total {
            fs::write(device.join("mem_info_vram_total"), format!("{vram}\n"))?;
        }
        Ok(())
    }

    /// The whole point of the file: on an APU the VRAM counter beside it is the
    /// BIOS carve-out and the GTT counter is the pool the engine allocates
    /// from. They are read from the same directory and must not be confused,
    /// so both are planted and only one is expected back.
    #[test]
    fn the_gtt_aperture_is_read_and_not_the_vram_carve_out() -> Result<()> {
        let (root, _) = temp_app_paths("drm-gtt-aperture");
        let drm = root.join("drm");
        // A Strix-Halo-shaped reading: a ~4 GiB carve-out beside a 60 GiB
        // aperture.
        let gtt = 64_424_509_440_u64; // 60 GiB
        plant_drm_card(
            &drm,
            "card0",
            "0x1002",
            Some(&gtt.to_string()),
            Some("4294967296"),
        )?;
        // A connector sub-node must not be mistaken for a second card — and it
        // is planted as a *complete* AMD device, with its own vendor id and a
        // different GTT figure, so the `!name.contains('-')` filter is the only
        // thing excluding it. Planted empty (as this was), `is_amdgpu_device`
        // rejected it on the missing vendor id and the test stayed green with
        // that filter deleted, proving nothing about the connector rule.
        plant_drm_card(
            &drm,
            "card0-DP-1",
            "0x1002",
            Some("1073741824"),
            Some("4294967296"),
        )?;

        let found = linux_drm_amdgpu_gtt_total_bytes_in(&drm);
        fs::remove_dir_all(&root).ok();
        assert_eq!(found, Some(gtt));
        Ok(())
    }

    /// Absent, unparseable, non-AMD and absent-directory all read as "no figure
    /// to report" -- which is what keeps `UnifiedMemoryUnreadable` alive rather
    /// than letting a failed read become a number.
    #[test]
    fn an_unreadable_gtt_aperture_reports_nothing_rather_than_a_number() -> Result<()> {
        let (root, _) = temp_app_paths("drm-gtt-unreadable");

        // An AMD card with no `mem_info_gtt_total` (an older kernel).
        let absent = root.join("absent");
        plant_drm_card(&absent, "card0", "0x1002", None, Some("4294967296"))?;
        assert_eq!(linux_drm_amdgpu_gtt_total_bytes_in(&absent), None);

        // A file holding something that is not a count.
        let garbage = root.join("garbage");
        plant_drm_card(&garbage, "card0", "0x1002", Some("not-a-number"), None)?;
        assert_eq!(linux_drm_amdgpu_gtt_total_bytes_in(&garbage), None);

        // A card that is not AMD's: `i915` exposes no such file, and even if a
        // directory carried one it is not an AMD part's aperture.
        let intel = root.join("intel");
        plant_drm_card(&intel, "card0", "0x8086", Some("64424509440"), None)?;
        assert_eq!(linux_drm_amdgpu_gtt_total_bytes_in(&intel), None);

        // No DRM class directory at all.
        assert_eq!(
            linux_drm_amdgpu_gtt_total_bytes_in(&root.join("nowhere")),
            None
        );

        fs::remove_dir_all(&root).ok();
        Ok(())
    }

    /// Two AMD cards: the aperture is per-device and the caller attributes the
    /// answer to one GPU, so handing back whichever card `read_dir` happened to
    /// reach last would name the wrong pool. Answer only when there is one card
    /// to mean.
    #[test]
    fn two_amd_cards_leave_the_gtt_aperture_unattributable() -> Result<()> {
        let (root, _) = temp_app_paths("drm-gtt-two-cards");
        let drm = root.join("drm");
        plant_drm_card(&drm, "card0", "0x1002", Some("64424509440"), None)?;
        plant_drm_card(&drm, "card1", "0x1002", Some("8589934592"), None)?;

        let found = linux_drm_amdgpu_gtt_total_bytes_in(&drm);
        fs::remove_dir_all(&root).ok();
        assert_eq!(found, None);
        Ok(())
    }

    #[test]
    fn kfd_topology_names_the_gpu_when_no_tooling_is_installed() -> Result<()> {
        // Covers the standalone-file fallback; see
        // `kfd_topology_reads_the_target_from_the_properties_file` for the
        // layout a real KFD host has. `Examination` enumerates GPUs by shelling out to
        // lspci and rocminfo; where neither is reachable it reported no AMD GPU
        // on a machine that has one, while the human report -- which reads this
        // topology instead -- named the target correctly. Planted here because
        // the hosts where it matters are the ones a test cannot run on.
        let (root, _) = temp_app_paths("kfd-topology");
        let nodes = root.join("nodes");
        fs::create_dir_all(nodes.join("node0"))?;
        fs::write(nodes.join("node0").join("gfx_target_version"), "90402\n")?;

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(found.as_deref(), Some("gfx942"));
        Ok(())
    }

    #[test]
    fn kfd_topology_answer_does_not_depend_on_directory_order() -> Result<()> {
        // `read_dir` order is filesystem-defined, so a multi-node box could name
        // a different GPU run to run. node9 must not beat node10 lexically
        // either -- the lowest-numbered node is the one HIP ordinal 0 means.
        let (root, _) = temp_app_paths("kfd-topology-order");
        let nodes = root.join("nodes");
        for (node, version) in [("node10", "110100"), ("node9", "90402"), ("node0", "90400")] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(nodes.join(node).join("gfx_target_version"), version)?;
        }

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(found.as_deref(), Some("gfx940"));
        Ok(())
    }

    #[test]
    fn kfd_topology_skips_nodes_that_name_no_target() -> Result<()> {
        // A CPU node carries a zero version. Reporting `gfx0` off the first
        // directory encountered would be worse than reporting nothing.
        let (root, _) = temp_app_paths("kfd-topology-cpu-node");
        let nodes = root.join("nodes");
        fs::create_dir_all(nodes.join("node0"))?;
        fs::write(nodes.join("node0").join("gfx_target_version"), "0\n")?;
        fs::create_dir_all(nodes.join("node1"))?;
        fs::write(nodes.join("node1").join("gfx_target_version"), "110000\n")?;

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(found.as_deref(), Some("gfx1100"));
        Ok(())
    }

    #[test]
    fn kfd_topology_reads_the_target_from_the_properties_file() -> Result<()> {
        // The layout every real KFD host actually has: the value is a line in
        // the node's `properties`, and there is no standalone file. Reading only
        // the standalone path found nothing here, so an MI300X fell through to
        // ip-discovery and was reported as `gfx943` while KFD said `90402`.
        // Node directories are bare integers on real hardware, not `nodeN`.
        let (root, _) = temp_app_paths("kfd-topology-properties");
        let nodes = root.join("nodes");
        // Trimmed from a live MI300X; ordering and neighbours are as found.
        for (node, properties) in [
            (
                "0",
                "cpu_cores_count 56\nsimd_count 0\ngfx_target_version 0\n",
            ),
            (
                "5",
                "cpu_cores_count 0\nsimd_count 1216\nmax_waves_per_simd 8\ngfx_target_version 90402\n",
            ),
        ] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(nodes.join(node).join("properties"), properties)?;
        }

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(found.as_deref(), Some("gfx942"));
        Ok(())
    }

    #[test]
    fn kfd_gpu_node_count_reads_properties_and_skips_cpu_nodes() -> Result<()> {
        // The count used the same phantom standalone file, so it saw zero GPUs
        // on every real host and let the DRM card count stand in for it. Two
        // CPU nodes and two GPU nodes, shaped like a live Instinct topology.
        let (root, _) = temp_app_paths("kfd-node-count-properties");
        let nodes = root.join("nodes");
        for (node, properties) in [
            ("0", "cpu_cores_count 56\ngfx_target_version 0\n"),
            ("1", "cpu_cores_count 56\ngfx_target_version 0\n"),
            ("5", "simd_count 1216\ngfx_target_version 90402\n"),
            ("6", "simd_count 1216\ngfx_target_version 90402\n"),
        ] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(nodes.join(node).join("properties"), properties)?;
        }

        let count = linux_kfd_gpu_node_count_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(count, Some(2));
        Ok(())
    }

    #[test]
    fn kfd_nodes_carry_a_decoded_pci_address_and_their_own_target() -> Result<()> {
        // The first three GPU nodes of a real 8-GPU MI300X host, verbatim from
        // its `location_id` values, behind the two CPU nodes it also reports.
        // `lspci -D` lists those cards at 0000:11:00.0, 0000:2f:00.0 and
        // 0000:46:00.0, so the decode is checked against the machine rather
        // than against itself.
        let (root, _) = temp_app_paths("kfd-nodes-pci");
        let nodes = root.join("nodes");
        for node in ["0", "1"] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(
                nodes.join(node).join("properties"),
                "cpu_cores_count 56\nsimd_count 0\ngfx_target_version 0\nlocation_id 0\ndomain 0\n",
            )?;
        }
        for (node, location) in [("2", 4352), ("3", 12032), ("4", 17920)] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(
                nodes.join(node).join("properties"),
                format!(
                    "cpu_cores_count 0\nsimd_count 1216\ngfx_target_version 90402\n\
                     location_id {location}\ndomain 0\n"
                ),
            )?;
        }
        let read = kfd_gpu_nodes_in(&nodes);
        fs::remove_dir_all(&root).ok();

        let expected: Vec<KfdGpuNode> = ["0000:11:00.0", "0000:2f:00.0", "0000:46:00.0"]
            .into_iter()
            .map(|pci_id| KfdGpuNode {
                pci_id: pci_id.to_owned(),
                gfx_target: "gfx942".to_owned(),
            })
            .collect();
        // The CPU nodes are excluded, and node order is preserved so entry 0 is
        // the device HIP calls ordinal 0.
        assert_eq!(read, Some(expected));
        Ok(())
    }

    #[test]
    fn kfd_nodes_keep_their_targets_apart_and_refuse_an_unusable_address() -> Result<()> {
        // An APU + a discrete card. Each node states its own target, which is
        // the whole point of reading them per-node: a single host-wide answer
        // would stamp the APU's gfx1103 onto the discrete card.
        //
        // The dGPU node here also reports `location_id 0`. That decodes to
        // 0000:00:00.0 -- the host bridge -- so it must come back empty rather
        // than as an address that could match an unrelated PCI entry.
        let (root, _) = temp_app_paths("kfd-nodes-mixed");
        let nodes = root.join("nodes");
        fs::create_dir_all(nodes.join("0"))?;
        fs::write(
            nodes.join("0").join("properties"),
            "cpu_cores_count 16\ngfx_target_version 0\nlocation_id 0\ndomain 0\n",
        )?;
        fs::create_dir_all(nodes.join("1"))?;
        fs::write(
            nodes.join("1").join("properties"),
            "simd_count 256\ngfx_target_version 110003\nlocation_id 25600\ndomain 0\n",
        )?;
        fs::create_dir_all(nodes.join("2"))?;
        fs::write(
            nodes.join("2").join("properties"),
            "simd_count 768\ngfx_target_version 110000\nlocation_id 0\ndomain 0\n",
        )?;
        let read = kfd_gpu_nodes_in(&nodes);
        // The host-wide answer is still the APU, which is why it must not be
        // attributed to the discrete card.
        let lowest = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(
            read,
            Some(vec![
                KfdGpuNode {
                    pci_id: "0000:64:00.0".to_owned(),
                    gfx_target: "gfx1103".to_owned(),
                },
                KfdGpuNode {
                    pci_id: String::new(),
                    gfx_target: "gfx1100".to_owned(),
                },
            ])
        );
        assert_eq!(lowest.as_deref(), Some("gfx1103"));
        Ok(())
    }

    #[test]
    fn a_kfd_node_decodes_a_nonzero_function_and_domain() {
        // devfn packs the device in bits 3..8 and the function in bits 0..3, and
        // the domain is a separate property -- so neither is assumed to be zero.
        // 0x8ffa = bus 0x8f, device 0x1f, function 2.
        assert_eq!(
            kfd_node_pci_id("location_id 36858\ndomain 5\n").as_deref(),
            Some("0005:8f:1f.2")
        );
        // A node that states no location at all cannot be placed on the bus.
        assert_eq!(kfd_node_pci_id("gfx_target_version 90402\n"), None);
    }

    #[test]
    fn a_dev_id_decodes_every_function_bit_and_refuses_zero_and_wider_values() {
        // The decode both the KFD topology and `rocminfo`'s `BDFID` go through,
        // pinned to literal addresses: a test that only compares the two sides
        // stays green when the shared decode is wrong on both. Functions 5 and
        // 7 use the function's high bit, which a two-bit mask would drop.
        assert_eq!(pci_bus_device_function(0x1c7).as_deref(), Some("01:18.7"));
        assert_eq!(pci_bus_device_function(0x305).as_deref(), Some("03:00.5"));
        assert_eq!(pci_bus_device_function(49_920).as_deref(), Some("c3:00.0"));
        assert_eq!(pci_bus_device_function(0xfffe).as_deref(), Some("ff:1f.6"));
        assert_eq!(pci_bus_device_function(0), None);
        // Past 16 bits is not this encoding; its low 16 bits (0x0300, a real
        // card's address) must not be read as one.
        assert_eq!(pci_bus_device_function(0x1_0300), None);
        assert_eq!(pci_bus_device_function(0xffff).as_deref(), Some("ff:1f.7"));
    }

    #[test]
    fn kfd_properties_win_over_a_standalone_file() -> Result<()> {
        // Both present: `properties` is what the kernel maintains, so it decides.
        let (root, _) = temp_app_paths("kfd-topology-properties-precedence");
        let nodes = root.join("nodes");
        fs::create_dir_all(nodes.join("0"))?;
        fs::write(
            nodes.join("0").join("properties"),
            "gfx_target_version 90402\n",
        )?;
        fs::write(nodes.join("0").join("gfx_target_version"), "110000\n")?;

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        assert_eq!(found.as_deref(), Some("gfx942"));
        Ok(())
    }

    #[test]
    fn kfd_topology_bare_integer_node_order_is_numeric_not_lexical() -> Result<()> {
        // Real KFD node directories are bare integers, and the only ordering that
        // separates numeric from lexical sorting is a multi-digit one: `10` must
        // not come before `2`. The other topology tests use single digits, which
        // sort the same either way, so this is the case that pins the behaviour.
        let (root, _) = temp_app_paths("kfd-topology-bare-integer-order");
        let nodes = root.join("nodes");
        for (node, version) in [("10", "110100\n"), ("2", "90402\n")] {
            fs::create_dir_all(nodes.join(node))?;
            fs::write(
                nodes.join(node).join("properties"),
                format!("gfx_target_version {version}"),
            )?;
        }

        let found = detect_kfd_gfx_target_in(&nodes);
        fs::remove_dir_all(&root).ok();

        // Node 2 is the lowest-numbered GPU node, so it is the one HIP ordinal 0
        // refers to.
        assert_eq!(found.as_deref(), Some("gfx942"));
        Ok(())
    }

    #[test]
    fn kfd_property_value_reads_only_its_own_key() {
        let body = "simd_count 1216\ngfx_target_version 90402\nnum_gws 64\n";
        assert_eq!(
            kfd_property_value(body, "gfx_target_version").as_deref(),
            Some("90402")
        );
        assert_eq!(
            kfd_property_value(body, "simd_count").as_deref(),
            Some("1216")
        );
        // A key that only appears as a prefix of another must not match, and an
        // absent key yields nothing rather than an empty string.
        assert_eq!(kfd_property_value(body, "gfx_target"), None);
        assert_eq!(kfd_property_value(body, "vram_size"), None);
    }

    #[test]
    fn absent_kfd_topology_names_nothing_rather_than_guessing() {
        let root = TestRoot::new("rocm-core-kfd-absent-nodes");
        let missing = root.join("nodes");
        assert_eq!(detect_kfd_gfx_target_in(&missing), None);
    }

    #[test]
    fn kfd_gfx_target_version_distinguishes_gpu_from_cpu_nodes() {
        // CPU topology nodes report a zero gfx target version; GPU nodes report a
        // nonzero one.
        assert!(!kfd_gfx_target_version_is_gpu("0"));
        assert!(!kfd_gfx_target_version_is_gpu(""));
        assert!(!kfd_gfx_target_version_is_gpu("not-a-number"));
        assert!(kfd_gfx_target_version_is_gpu("90402"));
        assert!(kfd_gfx_target_version_is_gpu("110000"));
    }
}

/// What the `modinfo amdgpu` read makes of each way its program can end, run
/// through the real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod modinfo_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in as plant};
    use std::time::Duration;

    const LISTING: &str = "filename: /lib/modules/6.8.0/updates/dkms/amdgpu.ko\nversion: 6.8.5\nlicense: GPL and additional rights";
    const LIMIT: Duration = Duration::from_secs(1);

    fn read(ending: &Ending, text: &str) -> Option<String> {
        let (_dir, program) = plant(ending, text);
        amdgpu_version_from_modinfo(&program, LIMIT)
    }

    #[test]
    fn a_modinfo_that_is_not_installed_reads_as_no_version() {
        assert_eq!(read(&Ending::Missing, ""), None);
    }

    #[test]
    fn a_modinfo_that_exits_non_zero_reads_as_no_version() {
        assert_eq!(read(&Ending::PrintsThenExits(1), LISTING), None);
    }

    #[test]
    fn a_modinfo_that_times_out_reads_as_no_version_even_after_printing_one() {
        assert_eq!(read(&Ending::PrintsThenHangs, LISTING), None);
    }

    #[test]
    fn a_modinfo_killed_by_a_signal_reads_as_no_version() {
        assert_eq!(read(&Ending::Killed, LISTING), None);
    }

    #[test]
    fn a_modinfo_that_exits_zero_gives_its_version_line() {
        assert_eq!(
            read(&Ending::PrintsThenExits(0), LISTING).as_deref(),
            Some("6.8.5")
        );
    }

    #[test]
    fn a_modinfo_that_exits_zero_with_a_writer_left_behind_gives_the_version_that_arrived() {
        assert_eq!(
            read(&Ending::PrintsThenExitsLeavingAWriter, LISTING).as_deref(),
            Some("6.8.5")
        );
    }

    #[test]
    fn an_in_tree_module_that_prints_no_version_line_reads_as_no_version() {
        let listing = "filename: /lib/modules/6.8.0/kernel/drivers/gpu/drm/amd/amdgpu/amdgpu.ko\nlicense: GPL and additional rights";
        assert_eq!(read(&Ending::PrintsThenExits(0), listing), None);
    }
}
