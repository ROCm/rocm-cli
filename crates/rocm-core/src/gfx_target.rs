// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! gfx-target identification and TheRock package-family tables.

use crate::host_gpu::HostGpuSummary;

pub fn extract_first_gfx_token(text: &str) -> Option<String> {
    text.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '-' || ch == '_'))
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .find_map(|token| {
            let normalized = token.to_ascii_lowercase();
            if normalized.starts_with("gfx") {
                Some(normalized)
            } else {
                None
            }
        })
}

/// Whether `gfx` is a GPU target that is known to have no ROCm build.
///
/// This is the case when the CLI recognizes the target but no TheRock package
/// family covers it, so `normalize_therock_family` returns `None` for it on
/// purpose rather than because the target is unknown.
///
/// Today that is gfx90c, the Vega iGPU in Renoir / Lucienne / Cezanne / Barcelo
/// APUs, and gfx902 / gfx909, the Vega iGPUs in Raven Ridge / Picasso APUs
/// (ROCm/rocm-cli#519). Callers use it to say "detected, but not supported by
/// ROCm" instead of treating the GPU as undetected or suggesting a package
/// family for it.
///
/// The `normalize_therock_family` half of that sentence is a real conjunct, not
/// a restatement: were a future `gfx90` catch-all reintroduced below these
/// targets' exclusion arms there and one of the arms dropped, the dropped
/// target would resolve to the data-center `gfx90X-dcgpu` family again and this
/// predicate — conjoined with that result rather than carrying its own copy of
/// the three target names — would answer `false` right along with it. Naming
/// the targets on their own would instead leave the two halves free to
/// disagree — the install path would keep refusing the target through this
/// predicate while `normalize_therock_family` quietly resolved
/// `gfx90X-dcgpu` for it, and the refusal would be certifying a mapping that
/// no longer existed. Tests that drive the refusal are only evidence about the
/// mapping because of this.
pub fn gfx_target_has_no_rocm_build(gfx: &str) -> bool {
    extract_first_gfx_token(gfx).is_some_and(|target| {
        target.starts_with("gfx90c") || target.starts_with("gfx902") || target.starts_with("gfx909")
    }) && normalize_therock_family(gfx).is_none()
}

pub fn normalize_therock_family(value: &str) -> Option<String> {
    let normalized = value.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return None;
    }

    let target = extract_first_gfx_token(&normalized).unwrap_or(normalized);
    match target.as_str() {
        "gfx101x-dgpu" => Some("gfx101X-dgpu".to_owned()),
        "gfx103x-dgpu" => Some("gfx103X-dgpu".to_owned()),
        "gfx110x-all" => Some("gfx110X-all".to_owned()),
        "gfx120x-all" => Some("gfx120X-all".to_owned()),
        "gfx90x-dgpu" => Some("gfx90X-dgpu".to_owned()),
        "gfx90x-dcgpu" => Some("gfx90X-dcgpu".to_owned()),
        "gfx94x-dcgpu" => Some("gfx94X-dcgpu".to_owned()),
        "gfx950-dcgpu" => Some("gfx950-dcgpu".to_owned()),
        value if value.starts_with("gfx101") => Some("gfx101X-dgpu".to_owned()),
        value if value.starts_with("gfx103") => Some("gfx103X-dgpu".to_owned()),
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" => Some("gfx110X-all".to_owned()),
        value if value.starts_with("gfx1150") => Some("gfx1150".to_owned()),
        value if value.starts_with("gfx1151") => Some("gfx1151".to_owned()),
        value if value.starts_with("gfx1152") => Some("gfx1152".to_owned()),
        value if value.starts_with("gfx1153") => Some("gfx1153".to_owned()),
        "gfx1200" | "gfx1201" => Some("gfx120X-all".to_owned()),
        value if value.starts_with("gfx125") => Some("gfx125X-dcgpu".to_owned()),
        value if value.starts_with("gfx900") => Some("gfx900".to_owned()),
        value if value.starts_with("gfx906") => Some("gfx906".to_owned()),
        value if value.starts_with("gfx908") => Some("gfx908".to_owned()),
        value if value.starts_with("gfx90a") => Some("gfx90a".to_owned()),
        value if value.starts_with("gfx950") => Some("gfx950-dcgpu".to_owned()),
        value
            if value.starts_with("gfx942")
                || value.starts_with("gfx94")
                || value.starts_with("gfx9-4") =>
        {
            Some("gfx94X-dcgpu".to_owned())
        }
        // gfx90c is the Vega iGPU in Renoir / Lucienne / Cezanne / Barcelo
        // APUs. TheRock publishes no build for it, so it must not resolve to
        // the data-center `gfx90X-dcgpu` family.
        value if value.starts_with("gfx90c") => None,
        // gfx902 (Raven Ridge) and gfx909 (Picasso) are APUs too. TheRock
        // publishes no build for them either, so -- like gfx90c above -- they
        // must not resolve to the data-center `gfx90X-dcgpu` family. See
        // ROCm/rocm-cli#519.
        value if value.starts_with("gfx902") => None,
        value if value.starts_with("gfx909") => None,
        _ => None,
    }
}

/// The TheRock package families the CLI recognizes.
///
/// This is the full set of values [`normalize_therock_family`] can produce. Used
/// to tell the user which `--family` values are valid when GPU auto-detection
/// cannot resolve an installable runtime. Whether a given family currently has
/// published wheels depends on the channel and release; recognition here does
/// not guarantee availability.
///
/// Kept in sync with [`normalize_therock_family`] by
/// `known_therock_families_all_round_trip` — every entry must normalize back to
/// itself.
pub const fn known_therock_families() -> &'static [&'static str] {
    &[
        "gfx90X-dgpu",
        "gfx90X-dcgpu",
        "gfx900",
        "gfx906",
        "gfx908",
        "gfx90a",
        "gfx94X-dcgpu",
        "gfx950-dcgpu",
        "gfx101X-dgpu",
        "gfx103X-dgpu",
        "gfx110X-all",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx120X-all",
        "gfx125X-dcgpu",
    ]
}

/// How strongly a Windows display adapter answers "which GPU is this host's",
/// best first. Ordered, so the pickers take the minimum.
///
/// A recognized discrete card outranks an integrated one, whatever order
/// Windows lists them in: an iGPU listed ahead of the discrete card must not
/// hide it. Within a tier, a PCI device id outranks a marketing name, because
/// it names the ASIC rather than the brand. A target with no ROCm build at all
/// (gfx90c) ranks last, so it is reported only when nothing else is recognized.
/// An adapter neither table recognizes gets no rank, so a discrete card the
/// tables do not name still loses to a recognized iGPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum WindowsDisplayRank {
    DiscreteById,
    DiscreteByName,
    IntegratedById,
    IntegratedByName,
    NoRocmBuild,
}

/// The rank and gfx target of one `Win32_VideoController` row, or `None` when
/// neither its PNP id nor its name is recognized.
///
/// The id is asked first and the name only when the id is not in the table.
/// Every Windows adapter choice ranks with this: `preferred_amd_display` in
/// `host_gpu/windows_inventory.rs` for the native inventory, and
/// [`best_windows_display_line`] for the probe text the WSL guest reads. Each
/// takes the name and the target from the one adapter it picked.
pub(crate) fn windows_display_candidate(
    name: &str,
    pnp_id: &str,
) -> Option<(WindowsDisplayRank, &'static str)> {
    let (target, from_id) = match gfx_target_from_pnp_device_id(pnp_id) {
        Some(target) => (target, true),
        None => (gfx_target_from_amd_marketing_name(name)?, false),
    };
    let rank = if gfx_target_has_no_rocm_build(target) {
        WindowsDisplayRank::NoRocmBuild
    } else {
        match (crate::examine::gfx_is_apu_family(target), from_id) {
            (false, true) => WindowsDisplayRank::DiscreteById,
            (false, false) => WindowsDisplayRank::DiscreteByName,
            (true, true) => WindowsDisplayRank::IntegratedById,
            (true, false) => WindowsDisplayRank::IntegratedByName,
        }
    };
    Some((rank, target))
}

/// The highest-ranked row of `name\tPNP id` probe text, as its trimmed name and
/// its gfx target, or `None` when no row is recognized.
fn best_windows_display_line(text: &str) -> Option<(&str, &'static str)> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| {
            // Split before trimming: a row with an empty name starts with the
            // tab, and trimming first would read its PNP id as the name.
            let (name, pnp_id) = line.split_once('\t').unwrap_or((line, ""));
            let name = name.trim();
            windows_display_candidate(name, pnp_id.trim())
                .map(|(rank, target)| (rank, name, target))
        })
        // `min_by_key` returns the first of equal minima, so between two
        // adapters of the same rank the one listed first still wins.
        .min_by_key(|(rank, _, _)| *rank)
        .map(|(_, name, target)| (name, target))
}

pub(crate) fn parse_windows_display_gfx_target(text: &str) -> Option<String> {
    best_windows_display_line(text).map(|(_, target)| target.to_owned())
}

/// The name of the adapter [`parse_windows_display_gfx_target`] picks, so the
/// two describe one GPU: `None` when that adapter has no name, rather than
/// another adapter's. The first named row only when no row is recognized.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_windows_display_name(text: &str) -> Option<String> {
    match best_windows_display_line(text) {
        Some((name, _)) => Some(name).filter(|name| !name.is_empty()),
        None => text.lines().find_map(|line| {
            let (name, _) = line.split_once('\t').unwrap_or((line, ""));
            let name = name.trim();
            (!name.is_empty()).then_some(name)
        }),
    }
    .map(str::to_owned)
}

/// The gfx target for a Windows PNP device id such as
/// `PCI\VEN_1002&DEV_1636&SUBSYS_...`, or `None` when the id is not an AMD
/// device or its PCI device id is not in the table.
///
/// Every Windows adapter choice asks the table through this, via
/// [`windows_display_candidate`]. It is public so `examine`'s Windows GPU probe
/// can answer from the same table rather than from marketing-name matching
/// alone: `Win32_VideoController` hands that probe the PNP id in the same
/// query that gives it the name, and without this it dropped the id on the
/// floor and left `gfx_target` empty for every part whose Windows name the
/// name table cannot resolve -- among them every gfx90c Vega iGPU, named only
/// "AMD Radeon(TM) Graphics" there, so a Renoir/Cezanne laptop reported no
/// architecture at all unless a HIP SDK was installed to ask `hipInfo`.
///
/// Returns the first match only. Which GPU of several a caller is asking about
/// is the caller's question; this answers for one device id.
#[must_use]
pub fn gfx_target_from_pnp_device_id(pnp_id: &str) -> Option<&'static str> {
    amd_pci_device_id_from_pnp_id(pnp_id)
        .as_deref()
        .and_then(gfx_target_from_amd_pci_device_id)
}

pub(crate) fn amd_pci_device_id_from_pnp_id(pnp_id: &str) -> Option<String> {
    let upper = pnp_id.to_ascii_uppercase();
    if !upper.contains("VEN_1002") {
        return None;
    }
    let start = upper.find("DEV_")? + "DEV_".len();
    let device_id = upper[start..]
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .take(4)
        .collect::<String>();
    if device_id.len() == 4 {
        Some(device_id.to_ascii_lowercase())
    } else {
        None
    }
}

pub(crate) fn gfx_target_from_amd_pci_device_id(device_id: &str) -> Option<&'static str> {
    match device_id.to_ascii_lowercase().as_str() {
        // Navi 21 / 22 / 23 / 24: Radeon RX 6000 desktop and mobile ASICs.
        "73a0" | "73a1" | "73a2" | "73a3" | "73a5" | "73a8" | "73a9" | "73ab" | "73ac" | "73ad"
        | "73ae" | "73af" => Some("gfx1030"),
        "73c0" | "73c1" | "73c3" => Some("gfx1031"),
        "73e0" | "73e1" | "73e2" | "73e3" | "73e8" | "73e9" | "73ea" | "73eb" | "73ec" | "73ed"
        | "73ef" => Some("gfx1032"),
        "7420" | "7421" | "7422" | "7423" | "7424" | "743f" => Some("gfx1034"),
        // Vega-based APUs (Renoir / Lucienne / Cezanne / Barcelo): all gfx90c.
        // Radeon Vega 6/7/8 iGPUs in Ryzen 4000/5000/7020 mobile and desktop parts.
        //
        // All four are the `/* Renoir */` block of the upstream kernel's
        // `drivers/gpu/drm/amd/amdgpu/amdgpu_drv.c`, where they share
        // `CHIP_RENOIR | AMD_IS_APU`. coreboot's `pci_ids.h` and OpenBSD's
        // `amdgpu_devlist.h` carry the identical four. Per ID:
        //   1636  Renoir    (CPU family 17h model 60h)
        //   164c  Lucienne  (CPU family 17h model 68h)
        //   1638  Cezanne   (CPU family 19h model 51h)
        //   15e7  Barcelo   (CPU family 19h model 51h)
        // Note 164c, not 164d: 164d is Yellow Carp / Rembrandt, a different
        // ASIC, and is mapped to gfx1035 below.
        "1636" | "1638" | "164c" | "15e7" => Some("gfx90c"),
        // RDNA2 APUs.
        "163f" => Some("gfx1033"),
        "164d" | "1681" => Some("gfx1035"),
        // 164e Raphael (Ryzen 7000 desktop) and 13c0 Granite Ridge (Ryzen 9000
        // desktop) carry the same two-CU RDNA2 iGPU. The PCI ID Repository
        // names 13c0 "Granite Ridge [Radeon 610M]", and ROCm reports that
        // device as gfx1036.
        "164e" | "13c0" => Some("gfx1036"),
        // RDNA3 APUs.
        "15bf" | "164f" | "1900" | "1901" => Some("gfx1103"),
        // RDNA3.5 APUs with public PCI IDs that map cleanly to one gfx target.
        // The PCI ID Repository names 150e Strix Point (Radeon 880M / 890M), and
        // LLVM's AMDGPUUsage lists the 890M as gfx1150. 1902 (Krackan2) is left
        // out on purpose: it ships as both the 820M (gfx1153) and the 840M
        // (gfx1152).
        "150e" => Some("gfx1150"),
        "1114" => Some("gfx1152"),
        // Navi 48: Radeon RX 9070 / 9070 XT / 9070 GRE.
        "7550" => Some("gfx1201"),
        _ => None,
    }
}

/// The gfx target an AMD marketing name or `lspci` codename names, or `None`
/// when no entry in [`AMD_MARKETING_GFX_TARGETS`] matches.
///
/// This is the crate's one name-to-target table: the install-side display
/// probes and `examine`'s GPU probes both answer from it, so a name resolves to
/// the same target whichever command reads it.
pub(crate) fn gfx_target_from_amd_marketing_name(name: &str) -> Option<&'static str> {
    let normalized = normalize_marketing_name_for_match(name);
    for entry in AMD_MARKETING_GFX_TARGETS {
        if marketing_name_contains(&normalized, entry.pattern) {
            return Some(entry.gfx_target);
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AmdMarketingGfxTarget {
    pub(crate) pattern: &'static str,
    pub(crate) gfx_target: &'static str,
}

pub(crate) const AMD_MARKETING_GFX_TARGETS: &[AmdMarketingGfxTarget] = &[
    // RDNA4 discrete.
    AmdMarketingGfxTarget {
        pattern: "ai pro r9700",
        gfx_target: "gfx1201",
    },
    AmdMarketingGfxTarget {
        pattern: "ai pro r9600",
        gfx_target: "gfx1201",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 9070",
        gfx_target: "gfx1201",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 9060",
        gfx_target: "gfx1200",
    },
    // RDNA3 discrete.
    AmdMarketingGfxTarget {
        pattern: "pro w7900",
        gfx_target: "gfx1100",
    },
    AmdMarketingGfxTarget {
        pattern: "pro w7800",
        gfx_target: "gfx1100",
    },
    AmdMarketingGfxTarget {
        pattern: "pro w7700",
        gfx_target: "gfx1101",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 7900",
        gfx_target: "gfx1100",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 7800",
        gfx_target: "gfx1101",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 7700",
        gfx_target: "gfx1101",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 7600",
        gfx_target: "gfx1102",
    },
    // RDNA2 discrete. Mobile names that share number prefixes are listed before desktop.
    AmdMarketingGfxTarget {
        pattern: "pro w6800",
        gfx_target: "gfx1030",
    },
    AmdMarketingGfxTarget {
        pattern: "pro w6600",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "pro v620",
        gfx_target: "gfx1030",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6850m",
        gfx_target: "gfx1031",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6800m",
        gfx_target: "gfx1031",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6700m",
        gfx_target: "gfx1031",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6700s",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6650m",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6600m",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6600s",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6500m",
        gfx_target: "gfx1034",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6400m",
        gfx_target: "gfx1034",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6300m",
        gfx_target: "gfx1034",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6950",
        gfx_target: "gfx1030",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6900",
        gfx_target: "gfx1030",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6800",
        gfx_target: "gfx1030",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6750",
        gfx_target: "gfx1031",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6700",
        gfx_target: "gfx1031",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6650",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6600",
        gfx_target: "gfx1032",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6500",
        gfx_target: "gfx1034",
    },
    AmdMarketingGfxTarget {
        pattern: "rx 6400",
        gfx_target: "gfx1034",
    },
    // RDNA3.5 / Strix Halo APUs.
    AmdMarketingGfxTarget {
        pattern: "8060s",
        gfx_target: "gfx1151",
    },
    AmdMarketingGfxTarget {
        pattern: "8050s",
        gfx_target: "gfx1151",
    },
    AmdMarketingGfxTarget {
        pattern: "8040s",
        gfx_target: "gfx1151",
    },
    // The codename and the product line, as `lspci` and `rocminfo` print them.
    // There is no "8045S": the three Strix Halo SKU names are 8060S, 8050S and
    // 8040S (the Ryzen AI Max PRO 380's), so this table never carried one.
    AmdMarketingGfxTarget {
        pattern: "strix halo",
        gfx_target: "gfx1151",
    },
    AmdMarketingGfxTarget {
        pattern: "ryzen ai max",
        gfx_target: "gfx1151",
    },
    // RDNA3.5 APUs.
    AmdMarketingGfxTarget {
        pattern: "890m",
        gfx_target: "gfx1150",
    },
    AmdMarketingGfxTarget {
        pattern: "880m",
        gfx_target: "gfx1150",
    },
    AmdMarketingGfxTarget {
        pattern: "strix point",
        gfx_target: "gfx1150",
    },
    AmdMarketingGfxTarget {
        pattern: "860m",
        gfx_target: "gfx1152",
    },
    AmdMarketingGfxTarget {
        pattern: "840m",
        gfx_target: "gfx1152",
    },
    // Krackan Point is gfx1152, as its device id (`1114`) and the 860M/840M it
    // sells as both say. gfx1150 and gfx1152 are separate TheRock families, so
    // calling it gfx1150 selects the wrong runtime build.
    AmdMarketingGfxTarget {
        pattern: "krackan",
        gfx_target: "gfx1152",
    },
    AmdMarketingGfxTarget {
        pattern: "820m",
        gfx_target: "gfx1153",
    },
    // RDNA3 APUs.
    AmdMarketingGfxTarget {
        pattern: "780m",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "760m",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "740m",
        gfx_target: "gfx1103",
    },
    // `lspci` prints the Phoenix codename with a die number (`Phoenix1`,
    // `Phoenix3`), which is a different token from `phoenix`.
    AmdMarketingGfxTarget {
        pattern: "phoenix",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "phoenix1",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "phoenix2",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "phoenix3",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "phoenix4",
        gfx_target: "gfx1103",
    },
    AmdMarketingGfxTarget {
        pattern: "hawk point",
        gfx_target: "gfx1103",
    },
    // RDNA2 APUs.
    AmdMarketingGfxTarget {
        pattern: "680m",
        gfx_target: "gfx1035",
    },
    AmdMarketingGfxTarget {
        pattern: "660m",
        gfx_target: "gfx1035",
    },
    AmdMarketingGfxTarget {
        pattern: "rembrandt",
        gfx_target: "gfx1035",
    },
    // Mendocino (Ryzen 7020 series) sells as a Radeon 610M too, which the row
    // below answers as gfx1036; only the codename tells the two apart, so it is
    // listed ahead of that row for `lspci`'s sake; the first matching row wins
    // (`gfx_target_from_amd_marketing_name`), and the test
    // `a_name_carrying_both_mendocino_and_610m_reads_as_mendocino` pins the
    // order. A Windows Mendocino, named only "Radeon(TM) 610M", still reads as
    // gfx1036 by name.
    AmdMarketingGfxTarget {
        pattern: "mendocino",
        gfx_target: "gfx1037",
    },
    AmdMarketingGfxTarget {
        pattern: "610m",
        gfx_target: "gfx1036",
    },
    AmdMarketingGfxTarget {
        pattern: "raphael",
        gfx_target: "gfx1036",
    },
    // Granite Ridge (Ryzen 9000 desktop) carries Raphael's two-CU iGPU.
    AmdMarketingGfxTarget {
        pattern: "granite ridge",
        gfx_target: "gfx1036",
    },
    AmdMarketingGfxTarget {
        pattern: "steam deck",
        gfx_target: "gfx1033",
    },
    AmdMarketingGfxTarget {
        pattern: "van gogh",
        gfx_target: "gfx1033",
    },
    // `lspci` spells it as one word, and the Steam Deck's own display name is
    // the part number rather than any Radeon model.
    AmdMarketingGfxTarget {
        pattern: "vangogh",
        gfx_target: "gfx1033",
    },
    AmdMarketingGfxTarget {
        pattern: "custom gpu 0405",
        gfx_target: "gfx1033",
    },
    // Vega iGPUs in Ryzen 4000/5000/7030 parts. They sell as a bare "AMD
    // Radeon Graphics", so the codename `lspci` prints is the only name that
    // identifies them. gfx90c has no ROCm build (`gfx_target_has_no_rocm_build`),
    // which is why the install-side probes rank a name answering it below every
    // other recognised adapter.
    AmdMarketingGfxTarget {
        pattern: "renoir",
        gfx_target: "gfx90c",
    },
    AmdMarketingGfxTarget {
        pattern: "cezanne",
        gfx_target: "gfx90c",
    },
    AmdMarketingGfxTarget {
        pattern: "lucienne",
        gfx_target: "gfx90c",
    },
    AmdMarketingGfxTarget {
        pattern: "barcelo",
        gfx_target: "gfx90c",
    },
];

/// Lowercases `value`, drops the trademark, registered and copyright marks a
/// vendor string carries (`Ryzen(TM) AI Max`, `Radeon(R)`), and turns every
/// other non-alphanumeric run into one space, so a pattern's words match
/// however the name is decorated. Without the mark removal, `(TM)` would leave
/// a `tm` token between `ryzen` and `ai max`, and a multi-word pattern would
/// not match. A mark written as the symbol itself is already a separator.
fn normalize_marketing_name_for_match(value: &str) -> String {
    value
        .to_ascii_lowercase()
        .replace("(tm)", " ")
        .replace("(r)", " ")
        .replace("(c)", " ")
        .chars()
        .map(|ch| match ch {
            'a'..='z' | '0'..='9' => ch,
            _ => ' ',
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn marketing_name_contains(normalized_name: &str, pattern: &str) -> bool {
    normalized_name
        .split_whitespace()
        .collect::<Vec<_>>()
        .windows(pattern.split_whitespace().count())
        .any(|window| window.join(" ") == pattern)
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_linux_kfd_gfx_target(value: &str) -> Option<String> {
    if let Some(token) = extract_first_gfx_token(value) {
        return Some(token);
    }
    let digits = value.trim();
    if digits.is_empty() || !digits.chars().all(|ch| ch.is_ascii_digit()) {
        return None;
    }
    match digits.len() {
        3 | 4 => Some(format!("gfx{digits}")),
        // A 5/6-digit value is KFD's *packed* version (major·10000 + minor·100 +
        // step), not a target name, so there is no `gfx{digits}` fallback here.
        // Fabricating one from a version that failed to decode fed
        // `gfx90010`-shaped tokens into `normalize_therock_family`, where the
        // loose `gfx90` arm mapped them to a plausible-looking but wrong family.
        // Yielding `None` instead lets detection try the next KFD node and then
        // `ip_discovery`, and otherwise report the target as unknown — which is
        // recoverable with `--family`, where a wrong family silently installs
        // the wrong runtime wheel.
        5 | 6 => {
            let raw: u32 = digits.parse().ok()?;
            let major = raw / 10_000;
            let minor = (raw / 100) % 100;
            let revision = raw % 100;
            gfx_target_from_gc_version(major, minor, revision)
        }
        _ => None,
    }
}

#[cfg(any(target_os = "linux", test))]
/// Render gfx target *components* as an LLVM target token.
///
/// The token is `gfx` + major in decimal + minor and revision as **single hex
/// digits** — the `a` in `gfx90a` is revision `10`. Concatenating the components
/// as decimal agrees with hex only while every component is below 10, so it
/// silently produced `gfx9010` for gfx90a hardware (MI210/MI250), which then
/// normalized to the wrong TheRock family.
///
/// **The caller owns whether its numbers are target components at all.** KFD's
/// `gfx_target_version` packs exactly this triple, so decoding it and calling
/// here is sound. A GC (Graphics Core) IP version is a *different* quantity that
/// merely coincides with the target on many parts: it does not on the GC 9.4.x
/// line, where GC 9.4.0/9.4.1/9.4.2/9.4.3 are gfx906/gfx908/gfx90a/gfx942. So
/// [`detect_ip_discovery_gc_target`] can still yield a wrong-but-plausible token
/// for those parts — pre-existing, unchanged by the hex encoding, and not
/// something this function can detect, since the components it receives are
/// well-formed either way.
///
/// A minor or revision that cannot be a single hex digit does not describe any
/// gfx target, so it yields `None` rather than a fabricated token: the caller
/// tries the next detection source and otherwise reports the target as unknown,
/// which is recoverable with `--family`, where a fabricated one silently
/// installs the wrong runtime wheel. `major` is only checked for zero — it is
/// printed in decimal and has no single-digit bound (`gfx1030`, `gfx1250`), so
/// an implausible major still concatenates into a token.
pub(crate) fn gfx_target_from_gc_version(major: u32, minor: u32, revision: u32) -> Option<String> {
    if major == 0 || minor > 0xf || revision > 0xf {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{revision:x}"))
}

/// How well this host's GPU is supported, for messages that tell the user what
/// they can actually do rather than just reporting raw detection fields.
///
/// `Unknown` deliberately covers both "nothing detected" and "a gfx target we
/// don't recognize" rather than being called `Unsupported` — see the doc
/// comment on [`gfx_target_has_no_rocm_build`] for why conflating "confirmed
/// no ROCm build" with "unrecognized" would turn a detection gap into a false
/// claim about the hardware. Only that predicate's conjunction with
/// [`normalize_therock_family`] establishes the "confirmed" half; an
/// unrecognized target satisfies neither conjunct, so it is a gap in what this
/// catalog knows rather than a fact about the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuSupportLevel {
    /// A TheRock package family covers this GPU: full ROCm/HIP support.
    RocmHip,
    /// Recognized, confirmed to have no ROCm/HIP build, and a Vulkan GPU driver
    /// was **found on this host**, so Vulkan-based engines (the default Lemonade
    /// backend) run on it.
    ///
    /// One exception, and it is deliberate: [`VulkanStatus::Unknown`] — a
    /// platform the probe cannot read at all, or a summary from before the probe
    /// existed — also lands here, keeping the benefit of the doubt it had before
    /// any probe existed rather than withholding the only path such a host has.
    /// So this level means "a driver was found, **or** nobody could look"; it is
    /// `render.rs` that tells the two apart in what the user reads, and it only
    /// names a driver when one was actually found.
    ///
    /// The second half of that sentence must be evidence, never inference.
    /// Deriving it from the gfx table alone — reading "no ROCm build" as
    /// "Vulkan then", on a machine nobody has looked at — sends a host with no
    /// Vulkan driver, or with only a software rasteriser, to a backend that
    /// cannot start: every surface that renders this level tells the user to go
    /// and serve a model on it.
    VulkanOnly,
    /// Recognized, confirmed to have no ROCm/HIP build, and the Vulkan probe
    /// could not reach an answer — nothing was found, and at least one of its
    /// two sources never answered. Either one can be the source that went
    /// unread: `vulkaninfo` missing or failing, or (on Windows, where the
    /// registry read is its own PowerShell call) the driver listing.
    ///
    /// Deliberately NOT folded into [`Self::NoGpuBackend`]. That level renders
    /// as a confirmed fact and is serialized for JSON consumers, and this state
    /// has not earned it: on Windows the Khronos `Drivers` key is legacy and
    /// `vulkaninfo` is rarely on PATH, so a working Adrenalin laptop — the
    /// machine shape ROCMAI-550 was reported from — lands here routinely.
    /// Telling it there is no GPU backend is a worse answer than the
    /// unconditional Vulkan claim this level exists to replace.
    ///
    /// Nor is it [`Self::VulkanOnly`], which promises a backend that may not be
    /// there. It is its own answer: say what was looked for, that nothing was
    /// found, and how to settle it.
    VulkanUnconfirmed,
    /// Recognized, confirmed to have no ROCm/HIP build, **and** no Vulkan GPU
    /// driver was found: this host has no GPU path at all.
    ///
    /// Deliberately not folded into [`Self::Unknown`]. Both halves here are
    /// confirmed — the catalog establishes the missing ROCm build, and the
    /// Vulkan probe looked and found nothing — whereas `Unknown` means the CLI
    /// could not establish either. Collapsing them would commit, in the other
    /// direction, the exact conflation this enum's `Unknown` exists to prevent:
    /// a fact about the machine would be reported as a gap in what this build
    /// knows, and the user would be sent to probe a question already answered.
    NoGpuBackend,
    /// No GPU detected yet, or a gfx target this catalog doesn't recognize.
    Unknown,
}

/// The claim every *unprobed* [`GpuSupportLevel::VulkanOnly`] surface makes,
/// written once.
///
/// `rocm install sdk`'s two refusals (`unsupported_host_gpu_message` /
/// `unsupported_requested_target_message` in `apps/rocm/src/therock/family.rs`)
/// tell the user the same two things about a Vulkan-only GPU: ROCm will not run
/// on it, and Vulkan will. They are two different sentences around it — each
/// adds its own subject and its own next step, because what they may promise
/// differs — but the claim itself is shared, so it lives here next to the
/// classifier that decides when it is true rather than being retyped at each
/// site.
///
/// **This constant is the claim, not the decision to make it.** Who may say it
/// is settled by whether the speaker has a host to grade it against, and the
/// three surfaces differ:
///
/// - `unsupported_requested_target_message` says it unconditionally, and that
///   is correct: it is about a target the *user named*, which may not be the
///   GPU in this machine, so no probe of this host bears on it. It classifies
///   with [`VulkanStatus::Unknown`] for the same reason.
/// - `unsupported_host_gpu_message` is about the GPU that was *detected here*,
///   so it classifies with this host's real [`VulkanStatus`] and interpolates
///   this constant only at [`GpuSupportLevel::VulkanOnly`]. At
///   `VulkanUnconfirmed` it says [`VULKAN_UNCONFIRMED_CLAIM`] instead, and at
///   `NoGpuBackend` it says neither. Saying it unconditionally there put `rocm
///   install sdk` and `rocm examine` in flat contradiction about the same
///   machine in the same session.
/// - `rocm examine`'s `rocm_support` line does not interpolate it at all. It
///   grades the second half of the claim finer than three tiers — an
///   enumerated device is *named*, so the reader can check it rather than take
///   it — and the unconditional "can still be used" is exactly the promise this
///   work exists to stop making. See `rocm_support_line` in
///   `host_gpu/render.rs`.
///
/// Deliberately just the claim, with no leading subject and no trailing
/// punctuation: a caller supplies both. Changing the wording here changes every
/// site that makes it, which is the point.
pub const VULKAN_ONLY_SUPPORT_CLAIM: &str =
    "not supported by ROCm; the Vulkan backend can still be used";

/// What every [`GpuSupportLevel::VulkanUnconfirmed`] surface says about the
/// host, written once.
///
/// Two surfaces render this level — `rocm examine`'s `rocm_support` line
/// (`rocm_support_line` in `host_gpu/render.rs`) and the lemonade engine note
/// (`lemonade_engine_note` in `apps/rocm/src/examine_report_text.rs`) — and
/// they appear in the *same* `rocm examine` report, a few lines apart. Sharing the claim is what
/// stops one of them denying a driver while the other says the question is
/// open.
///
/// It states a gap in the probe, never a fact about the machine. On Windows the
/// ICD lookup reads only the legacy Khronos `Drivers` key and `vulkaninfo` is
/// rarely on PATH, so a working Adrenalin laptop lands in this level routinely;
/// anything stronger than "could not be determined" is false on that host.
pub const VULKAN_UNCONFIRMED_CLAIM: &str =
    "whether a Vulkan driver is present could not be determined here";

/// The next step for a host at [`GpuSupportLevel::VulkanUnconfirmed`] when
/// nothing is known about its display driver.
///
/// `vulkaninfo` comes first and the install is conditional on what it reports,
/// because this level means the probe did not settle the question — not that a
/// driver is missing. `vulkan_unconfirmed_next_step` in `host_gpu/render.rs`
/// routes the hosts whose driver *was* found to
/// [`VULKAN_UNCONFIRMED_NEXT_STEP_WITH_DISPLAY_DRIVER`], so what reaches this
/// constant is the unsettled remainder, where a driver may or may not be
/// installed. Leading with an unconditional "install a Vulkan driver" would
/// assert an absence nothing established. AGENTS.md §3 asks that a named
/// command be able to clear the condition it is printed for, and `vulkaninfo`
/// can — it is what turns an unconfirmed host into a known one, whichever way
/// the answer falls.
///
/// Deliberately not "install `vulkaninfo`": on a driverless Linux host the tool
/// is typically already installed, prints "Found no drivers!" and exits 1,
/// which is one of the shapes that lands in this level.
pub const VULKAN_UNCONFIRMED_NEXT_STEP: &str = "run `vulkaninfo` yourself to see what it reports, and install a Vulkan driver (Mesa RADV on \
     Linux, the AMD display driver on Windows) if it finds none";

/// The next step for a Windows host at [`GpuSupportLevel::VulkanUnconfirmed`]
/// whose AMD display driver the summary already found.
///
/// The Windows AMD display driver *is* the Vulkan driver on that platform —
/// Adrenalin installs the ICD — so `driver_status: amd_display_driver_detected`
/// contradicts the install advice in [`VULKAN_UNCONFIRMED_NEXT_STEP`]. Only
/// `vulkaninfo` is left to settle whether that driver exposes a device here.
///
/// The cross-check is Windows-only on purpose. Linux's `driver_status` reports
/// the `amdgpu` kernel module, which says nothing about whether a userspace
/// Vulkan ICD such as Mesa RADV is installed, so suppressing the install advice
/// there would withhold the one step that can help.
// "The Driver line above" is true because `examine_summary_lines` in
// `apps/rocm/src/examine_report_text.rs` opens both report forms with it, and
// `the_driver_line_comes_before_the_support_sentence_in_both_reports` there holds the order.
pub const VULKAN_UNCONFIRMED_NEXT_STEP_WITH_DISPLAY_DRIVER: &str = "the AMD display driver is installed (see the Driver line above), so there is nothing to install \
     here - run `vulkaninfo` yourself to see whether it reports a device";

/// Classify a GPU target's support level.
///
/// Reads the two facts `ExamineSummary` and `resolve_family` already compute —
/// the detected gfx target and whichever TheRock family (if any) covers it —
/// plus what the Vulkan probe found.
///
/// Not only for a *host*: `resolve_family` also asks this of a target the user
/// named with `--family` or `ROCM_CLI_THEROCK_FAMILY`, to decide whether to
/// refuse it. The first two arguments are facts about a GPU target, not about
/// this machine, so that is the same question. What differs is what the caller
/// may then say — a requested target establishes nothing about the hardware
/// here, which is why the two install refusals end differently, and why they
/// pass [`VulkanStatus::Unknown`] rather than probing this host for a verdict
/// about another one.
///
/// `vulkan` only ever decides between [`GpuSupportLevel::VulkanOnly`],
/// [`GpuSupportLevel::VulkanUnconfirmed`] and [`GpuSupportLevel::NoGpuBackend`],
/// and is consulted only once the catalog has
/// confirmed there is no ROCm build. A host with a covering family is `RocmHip`
/// whatever Vulkan reports, and an unrecognized target stays `Unknown`: finding
/// a Vulkan driver says nothing about whether ROCm would also work there, so it
/// must not be allowed to turn a detection gap into a support claim.
///
/// [`VulkanStatus::Unknown`] — the platform could not be probed at all — keeps
/// `VulkanOnly`: withholding the one path such a host has, on the strength of a
/// probe that never ran, is a worse answer than the unconditional assumption it
/// replaces.
pub fn gpu_support_level(
    detected_gfx_target: Option<&str>,
    compatible_therock_family: Option<&str>,
    vulkan: crate::host_gpu::VulkanStatus,
) -> GpuSupportLevel {
    match (detected_gfx_target, compatible_therock_family) {
        (_, Some(_)) => GpuSupportLevel::RocmHip,
        (Some(gfx), None) if gfx_target_has_no_rocm_build(gfx) => {
            // `Unknown` only — a platform the probe cannot look at, which keeps
            // the benefit of the doubt. `Inconclusive` is a host that WAS
            // looked at and showed nothing, and must not be promised Vulkan: it
            // is the common no-driver shape, since most such hosts have no
            // `vulkaninfo` either. The wording it gets is hedged rather than a
            // confirmed absence — see `render.rs`.
            //
            // Every variant is spelled out, with no `_` and no guard. A guard
            // reads well but does not count toward exhaustiveness, so the arms
            // would have to end in a wildcard — and a wildcard here silently
            // routes any future `VulkanStatus` to `NoGpuBackend`, which renders
            // as a confirmed fact. Listing every variant makes a new one a
            // compile error instead, the same discipline `render.rs` uses.
            match vulkan {
                // A device answered, or a driver is installed and nothing
                // contradicted it.
                crate::host_gpu::VulkanStatus::Available
                | crate::host_gpu::VulkanStatus::DriverPresentDevicesUnverified => {
                    GpuSupportLevel::VulkanOnly
                }
                // A platform the probe cannot look at keeps the benefit of the
                // doubt, as it did before any probe existed.
                crate::host_gpu::VulkanStatus::Unknown => GpuSupportLevel::VulkanOnly,
                // Looked at, and nothing either way. Not a confirmed absence —
                // see `VulkanUnconfirmed`.
                crate::host_gpu::VulkanStatus::Inconclusive => GpuSupportLevel::VulkanUnconfirmed,
                // The only status that has earned a confirmed absence.
                crate::host_gpu::VulkanStatus::Absent => GpuSupportLevel::NoGpuBackend,
            }
        }
        _ => GpuSupportLevel::Unknown,
    }
}

/// [`gpu_support_level`] for a [`HostGpuSummary`] the caller already probed.
///
/// The two fields are read here, once, rather than at each call site: they are
/// positional arguments of the same type on [`gpu_support_level`], so a call
/// site that transposed them would classify a Vulkan-only host as `RocmHip`
/// and still compile. `rocm engines` and the codex-bridge `engines` tool both
/// derive the level from this struct, so both go through this.
///
/// `vulkan` is passed in rather than probed here so this stays a pure function
/// of what the caller already holds: the probe runs a subprocess and reads the
/// filesystem, and burying that in a helper this cheap would make every caller
/// pay for it without saying so.
#[must_use]
pub fn gpu_support_level_for_host_gpu(
    host_gpu: &HostGpuSummary,
    vulkan: crate::host_gpu::VulkanStatus,
) -> GpuSupportLevel {
    gpu_support_level(
        host_gpu.gfx_target.as_deref(),
        host_gpu.therock_family.as_deref(),
        vulkan,
    )
}

/// [`gpu_support_level`] for an [`ExamineSummary`], the other shape a caller
/// already holds.
///
/// Same reason as [`gpu_support_level_for_host_gpu`], for the other struct.
/// That helper cannot serve these callers -- it takes a `HostGpuSummary`, and
/// `rocm examine`'s report and the codex-bridge snapshot both hold an
/// `ExamineSummary` instead -- so without this they read the two positional
/// `Option<&str>` arguments themselves, which is exactly the transposition the
/// first helper exists to rule out. The field names differ between the two
/// structs (`detected_gfx_target`/`compatible_therock_family` here,
/// `gfx_target`/`therock_family` there), which is what makes getting the order
/// right at a call site a matter of attention rather than of the compiler.
#[must_use]
pub fn gpu_support_level_for_examine(examine: &crate::host_gpu::ExamineSummary) -> GpuSupportLevel {
    gpu_support_level(
        examine.detected_gfx_target.as_deref(),
        examine.compatible_therock_family.as_deref(),
        examine.vulkan_status(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_gpu::VulkanStatus;

    #[test]
    fn normalize_therock_family_maps_gfx1101_to_gfx110x_all() {
        assert_eq!(
            normalize_therock_family("gfx1101"),
            Some("gfx110X-all".to_owned())
        );
    }

    #[test]
    fn normalize_therock_family_maps_gfx1103_to_gfx110x_all() {
        assert_eq!(
            normalize_therock_family("gfx1103"),
            Some("gfx110X-all".to_owned())
        );
    }

    #[test]
    fn normalize_therock_family_maps_gfx1201_to_gfx120x_all() {
        assert_eq!(
            normalize_therock_family("gfx1201"),
            Some("gfx120X-all".to_owned())
        );
    }

    #[test]
    fn normalize_therock_family_accepts_canonical_family_labels() {
        assert_eq!(
            normalize_therock_family("gfx120X-all"),
            Some("gfx120X-all".to_owned())
        );
        assert_eq!(
            normalize_therock_family("gfx110X-all"),
            Some("gfx110X-all".to_owned())
        );
        assert_eq!(
            normalize_therock_family("gfx94X-dcgpu"),
            Some("gfx94X-dcgpu".to_owned())
        );
    }

    /// ROCm 10's next layout publishes a `gfx125X-dcgpu` family; the raw
    /// `gfx1250` arch a host reports has to land on it.
    #[test]
    fn normalize_therock_family_maps_gfx1250_to_gfx125x_dcgpu() {
        assert_eq!(
            normalize_therock_family("gfx1250"),
            Some("gfx125X-dcgpu".to_owned())
        );
    }

    /// gfx90c (Renoir / Lucienne / Cezanne / Barcelo Vega iGPUs) has no TheRock
    /// build. It used to fall into the loose `gfx90` arm and come back as the
    /// data-center family `gfx90X-dcgpu`, which `rocm install sdk` then offered.
    #[test]
    fn normalize_therock_family_has_no_family_for_gfx90c() {
        assert_eq!(normalize_therock_family("gfx90c"), None);
        assert_eq!(normalize_therock_family("GFX90C"), None);
        // A feature-suffixed spelling, as KFD / rocminfo can report it.
        assert_eq!(normalize_therock_family("gfx90c:xnack-"), None);
        // The neighbouring Vega parts keep their families.
        assert_eq!(
            normalize_therock_family("gfx900"),
            Some("gfx900".to_owned())
        );
        assert_eq!(
            normalize_therock_family("gfx906"),
            Some("gfx906".to_owned())
        );
        assert_eq!(
            normalize_therock_family("gfx90a"),
            Some("gfx90a".to_owned())
        );
    }

    /// gfx902 (Raven Ridge) and gfx909 (Picasso) have no TheRock build either.
    /// They used to fall into the loose `gfx90` arm and come back as the
    /// data-center family `gfx90X-dcgpu`, which `rocm install sdk` then offered
    /// and `preferred_serve_engine_for_therock_family` then preferred vLLM for.
    /// ROCm/rocm-cli#519.
    #[test]
    fn normalize_therock_family_has_no_family_for_raven_ridge_and_picasso() {
        assert_eq!(normalize_therock_family("gfx902"), None);
        assert_eq!(normalize_therock_family("GFX902"), None);
        assert_eq!(normalize_therock_family("gfx909"), None);
        assert_eq!(normalize_therock_family("GFX909"), None);
        // A feature-suffixed spelling, as KFD / rocminfo can report it.
        assert_eq!(normalize_therock_family("gfx902:xnack-"), None);
        assert_eq!(normalize_therock_family("gfx909:xnack-"), None);
        // The canonical data-center family label itself must still round-trip.
        assert_eq!(
            normalize_therock_family("gfx90X-dcgpu"),
            Some("gfx90X-dcgpu".to_owned())
        );
    }

    /// The shared claim is user-visible text on both `rocm install sdk`
    /// refusals, so its wording is pinned here rather than only asserted as
    /// "whatever the constant says".
    ///
    /// Both refusals interpolate [`VULKAN_ONLY_SUPPORT_CLAIM`] — one
    /// unconditionally, one only at [`GpuSupportLevel::VulkanOnly`] — which is
    /// what stops them drifting. But it also means a careless edit to the
    /// constant silently rewords both at once, and their own tests would still
    /// pass because they assert containment of the same constant. This test is
    /// the one place that has to be changed deliberately.
    #[test]
    fn the_vulkan_only_claim_is_pinned_word_for_word() {
        assert_eq!(
            VULKAN_ONLY_SUPPORT_CLAIM,
            "not supported by ROCm; the Vulkan backend can still be used"
        );
    }

    /// A vendor mark between a pattern's words does not stop the match: the
    /// `(TM)` in AMD's own `Ryzen(TM) AI Max` spelling would otherwise leave a
    /// `tm` token inside `ryzen ai max`.
    #[test]
    fn a_trademark_mark_between_a_patterns_words_does_not_stop_the_match() {
        for name in [
            "AMD Ryzen(TM) AI Max+ 395 w/ Radeon(TM) Graphics",
            "AMD Ryzen(R) AI Max PRO 390",
            "AMD Ryzen(tm) AI Max 385",
            "AMD Ryzen(C) AI Max 385",
        ] {
            assert_eq!(
                gfx_target_from_amd_marketing_name(name),
                Some("gfx1151"),
                "{name}"
            );
        }
        assert_eq!(
            gfx_target_from_amd_marketing_name("AMD Radeon(TM) Graphics"),
            None,
            "dropping the mark must not make the generic iGPU name resolve"
        );
    }

    /// A name carrying both the codename and the `610M` marketing name matches
    /// both rows, and the table answers a bare `610M` as gfx1036, so only the
    /// row order makes such a name read as gfx1037. Swapping the two rows fails
    /// this test.
    #[test]
    fn a_name_carrying_both_mendocino_and_610m_reads_as_mendocino() {
        for name in [
            "Mendocino [Radeon 610M]",
            "[AMD/ATI] Mendocino [Radeon 610M]",
            "AMD Radeon(TM) 610M Mendocino",
        ] {
            assert_eq!(
                gfx_target_from_amd_marketing_name(name),
                Some("gfx1037"),
                "{name}"
            );
        }
        assert_eq!(
            gfx_target_from_amd_marketing_name("AMD Radeon(TM) 610M"),
            Some("gfx1036"),
            "a 610M with no codename keeps its own row"
        );
    }

    // Mutants of the two functions, measured on Linux with
    // `cargo test -p rocm-core -p rocm --all-targets --no-fail-fast` and then
    // `cargo xtask e2e -- -n "runtime-19"`. Re-run them rather than trusting
    // this list if either function changes, and confirm the mutated file really
    // differs first: a mutant that fails to apply looks like one that survived.
    //
    // 1. Delete the gfx90c arm from `normalize_therock_family`: `runtime-19`
    //    goes red (the dry run resolves `gfx90X-dcgpu`), as do about 30
    //    rocm-core tests, among them this test and
    //    `normalize_therock_family_has_no_family_for_gfx90c`, and
    //    the `therock::` tests `gfx90c_resolves_to_no_family_instead_of_the_datacenter_one`
    //    and `requesting_gfx90c_by_name_fails_instead_of_installing_another_family`.
    //    `no_rocm_build_implies_no_therock_family` holds vacuously here.
    // 2. Reduce the predicate to `normalize_therock_family(gfx).is_none()`:
    //    `runtime-19` stays green; this test catches it, among others.
    // 3. Reduce the predicate to a bare `starts_with("gfx90c")` and delete the
    //    mapping arm: `runtime-19` stays green through the regression it exists
    //    to catch. `no_rocm_build_implies_no_therock_family` fires against this
    //    one, with `normalize_therock_family_has_no_family_for_gfx90c` and the
    //    `host_gpu::render` gfx90c tests.
    //
    // The detected-host door (a real Ryzen 4000/5000 laptop) has no end-to-end
    // scenario: on Linux `detect_host_gfx_target` reads the KFD topology through
    // `host_path`, which a simulated host root can plant but no scenario does,
    // and the Windows WMI read has no override. So a green `runtime-19` (the
    // `--family` door) is no evidence about host detection.
    #[test]
    fn gfx_target_has_no_rocm_build_names_only_gfx90c() {
        assert!(gfx_target_has_no_rocm_build("gfx90c"));
        assert!(gfx_target_has_no_rocm_build("GFX90C"));
        assert!(gfx_target_has_no_rocm_build("gfx90c:xnack-"));
        assert!(!gfx_target_has_no_rocm_build("gfx90a"));
        assert!(!gfx_target_has_no_rocm_build("gfx906"));
        assert!(!gfx_target_has_no_rocm_build("gfx1103"));
        assert!(!gfx_target_has_no_rocm_build(""));
    }

    /// gfx902 (Raven Ridge) and gfx909 (Picasso) earn the same predicate as
    /// gfx90c, by the same construction — see this test's own sibling above and
    /// the mutant list above it, which applies identically here. ROCm/rocm-cli#519.
    #[test]
    fn gfx_target_has_no_rocm_build_also_names_raven_ridge_and_picasso() {
        assert!(gfx_target_has_no_rocm_build("gfx902"));
        assert!(gfx_target_has_no_rocm_build("GFX902"));
        assert!(gfx_target_has_no_rocm_build("gfx902:xnack-"));
        assert!(gfx_target_has_no_rocm_build("gfx909"));
        assert!(gfx_target_has_no_rocm_build("GFX909"));
        assert!(gfx_target_has_no_rocm_build("gfx909:xnack-"));
        assert!(!gfx_target_has_no_rocm_build("gfx90a"));
        assert!(!gfx_target_has_no_rocm_build("gfx906"));
        assert!(!gfx_target_has_no_rocm_build("gfx1103"));
        assert!(!gfx_target_has_no_rocm_build(""));
    }

    /// The predicate must agree with `normalize_therock_family`, not merely
    /// happen to.
    ///
    /// "Has no ROCm build" and "normalizes to no family" are two statements
    /// about the same fact, written in two places. Today they cannot drift,
    /// because the predicate is conjoined with the mapping rather than carrying
    /// its own copy of the target name. Were that conjunct dropped, they could:
    /// the install path would refuse a target the resolver happily maps, and —
    /// worse for the test suite — every test that drives the refusal through
    /// `--family gfx90c` would keep passing after the gfx90c arm in
    /// `normalize_therock_family` was deleted, because the refusal would
    /// short-circuit before the mapping was ever consulted. That is the
    /// counterfactual, not a description of the current code; drop both and
    /// `runtime-19` goes green through the regression it exists to catch, which
    /// is the one mutant this test fires against. Measured — see the mutant
    /// list above `gfx_target_has_no_rocm_build_names_only_gfx90c`.
    ///
    /// Note this is an implication, so it holds vacuously when the predicate
    /// answers `false`: it pins the two together but is not on its own the
    /// evidence that gfx90c has no family. `normalize_therock_family_has_no_family_for_gfx90c`
    /// is.
    #[test]
    fn no_rocm_build_implies_no_therock_family() {
        for target in [
            "gfx90c",
            "gfx90c:xnack-",
            "gfx902",
            "gfx902:xnack-",
            "gfx909",
            "gfx909:xnack-",
            "gfx900",
            "gfx906",
            "gfx908",
            "gfx90a",
            "gfx1030",
            "gfx1103",
            "gfx1201",
        ] {
            if gfx_target_has_no_rocm_build(target) {
                assert_eq!(
                    normalize_therock_family(target),
                    None,
                    "`{target}` is reported as having no ROCm build, so it must \
                     not normalize to a package family"
                );
            }
        }
    }

    #[test]
    fn windows_display_parser_prefers_a_supported_gpu_over_a_vega_igpu() {
        // Ryzen 4000/5000 laptop with a discrete card: the iGPU is listed first
        // and has a mapped PCI ID, but it must not hide the discrete GPU.
        let text = "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_1636\n\
                    AMD Radeon RX 6600\tPCI\\VEN_1002&DEV_73E0";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx1032".to_owned())
        );
        // The name fallback also outranks the unsupported iGPU.
        let text = "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_1636\n\
                    AMD Radeon RX 6800M\tPCI\\VEN_1002&DEV_9999";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx1031".to_owned())
        );
        // Alone, the iGPU is still reported as gfx90c.
        let text = "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_1636";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx90c".to_owned())
        );
    }

    /// A supported iGPU ranks below a discrete card too, not only gfx90c, and
    /// on either source of the discrete card's target: its device id, or its
    /// name when the id is not in the table (Navi 31's `744C` is not).
    #[test]
    fn windows_display_parser_prefers_a_discrete_gpu_over_a_supported_igpu() {
        for (text, expected) in [
            // Ryzen 9000 desktop: Granite Ridge iGPU listed ahead of an RX 9070 XT.
            (
                "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_13C0\n\
                 AMD Radeon RX 9070 XT\tPCI\\VEN_1002&DEV_7550",
                "gfx1201",
            ),
            // Ryzen 7000 desktop: Raphael iGPU ahead of an RX 7900 XTX.
            (
                "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_164E\n\
                 AMD Radeon RX 7900 XTX\tPCI\\VEN_1002&DEV_744C",
                "gfx1100",
            ),
            // Both known by name only: a Phoenix iGPU ahead of an RX 7900 XTX.
            (
                "AMD Radeon 780M Graphics\t\n\
                 AMD Radeon RX 7900 XTX\t",
                "gfx1100",
            ),
            // Two discrete cards: the device id outranks a name listed first.
            (
                "AMD Radeon RX 6800M\tPCI\\VEN_1002&DEV_9999\n\
                 AMD Radeon RX 6600\tPCI\\VEN_1002&DEV_73E0",
                "gfx1032",
            ),
        ] {
            assert_eq!(
                parse_windows_display_gfx_target(text).as_deref(),
                Some(expected),
                "{text}"
            );
        }
    }

    #[test]
    fn known_therock_families_all_round_trip() {
        for family in known_therock_families() {
            assert_eq!(
                normalize_therock_family(family).as_deref(),
                Some(*family),
                "known family `{family}` must normalize back to itself"
            );
        }
    }

    #[test]
    fn known_therock_families_is_not_empty() {
        assert!(!known_therock_families().is_empty());
    }

    #[test]
    fn windows_display_parser_maps_rx_9070_xt_device_id_to_gfx1201() {
        let text = "ASPEED Graphics Family(WDDM)\tPCI\\VEN_1A03&DEV_2000\nAMD Radeon RX 9070 XT\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C&REV_C0";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx1201".to_owned())
        );
    }

    #[test]
    fn windows_display_parser_maps_known_amd_pci_ids() {
        for (device_id, expected) in [
            ("73A0", "gfx1030"),
            ("73C0", "gfx1031"),
            ("73E0", "gfx1032"),
            ("163F", "gfx1033"),
            ("743F", "gfx1034"),
            ("1681", "gfx1035"),
            ("164E", "gfx1036"),
            ("13C0", "gfx1036"),
            ("15BF", "gfx1103"),
            ("164F", "gfx1103"),
            ("1900", "gfx1103"),
            ("150E", "gfx1150"),
            ("1114", "gfx1152"),
            // Vega APUs: Renoir, Cezanne, Lucienne, Barcelo.
            ("1636", "gfx90c"),
            ("1638", "gfx90c"),
            ("164C", "gfx90c"),
            ("15E7", "gfx90c"),
        ] {
            assert_eq!(
                parse_windows_display_gfx_target(&format!(
                    "AMD Display Adapter\tPCI\\VEN_1002&DEV_{device_id}"
                )),
                Some(expected.to_owned()),
                "{device_id}"
            );
        }
    }

    #[test]
    fn windows_display_parser_falls_back_to_name_when_pci_id_is_uncertain() {
        assert_eq!(
            parse_windows_display_gfx_target("AMD Radeon 820M\tPCI\\VEN_1002&DEV_1902"),
            Some("gfx1153".to_owned())
        );
    }

    /// The WSL guest reads the host's GPU name and gfx target from the same
    /// probe text; both must describe the adapter the ranking picked, not the
    /// one Windows happened to list first.
    #[test]
    fn windows_display_name_parser_names_the_adapter_the_target_comes_from() {
        let text = "AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_13C0&SUBSYS_88771043\n\
                    AMD Radeon RX 9070 XT\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C";
        assert_eq!(
            parse_windows_display_gfx_target(text).as_deref(),
            Some("gfx1201")
        );
        assert_eq!(
            parse_windows_display_name(text).as_deref(),
            Some("AMD Radeon RX 9070 XT")
        );
        // Nothing recognized: the first named adapter, as before.
        assert_eq!(
            parse_windows_display_name("ASPEED Graphics Family(WDDM)\tPCI\\VEN_1A03&DEV_2000"),
            Some("ASPEED Graphics Family(WDDM)".to_owned())
        );
    }

    /// A row with an empty name still starts with its tab; its PNP id must be
    /// read as the id, not as a name. The name reported with that target is
    /// unknown, never the other adapter's.
    #[test]
    fn windows_display_parser_reads_the_id_of_a_row_with_no_name() {
        let text = "\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C\n\
                    AMD Radeon(TM) Graphics\tPCI\\VEN_1002&DEV_13C0";
        assert_eq!(
            parse_windows_display_gfx_target(text).as_deref(),
            Some("gfx1201")
        );
        assert_eq!(parse_windows_display_name(text), None);
    }

    /// Between two adapters of the same rank, the one Windows lists first wins,
    /// in both orders.
    #[test]
    fn windows_display_parser_breaks_a_tie_by_listing_order() {
        let rx_9070_xt = "AMD Radeon RX 9070 XT\tPCI\\VEN_1002&DEV_7550";
        let rx_6600 = "AMD Radeon RX 6600\tPCI\\VEN_1002&DEV_73E0";
        for (text, target, name) in [
            (
                format!("{rx_9070_xt}\n{rx_6600}"),
                "gfx1201",
                "AMD Radeon RX 9070 XT",
            ),
            (
                format!("{rx_6600}\n{rx_9070_xt}"),
                "gfx1032",
                "AMD Radeon RX 6600",
            ),
        ] {
            assert_eq!(
                parse_windows_display_gfx_target(&text).as_deref(),
                Some(target),
                "{text}"
            );
            assert_eq!(
                parse_windows_display_name(&text).as_deref(),
                Some(name),
                "{text}"
            );
        }
    }

    #[test]
    fn windows_display_name_parser_skips_a_blank_line() {
        assert_eq!(
            parse_windows_display_name("\nAMD Radeon RX 9070 XT\tPCI\\VEN_1002&DEV_7550\n"),
            Some("AMD Radeon RX 9070 XT".to_owned())
        );
    }

    #[test]
    fn windows_display_parser_maps_known_marketing_names() {
        for (name, expected) in [
            ("AMD Radeon RX 9070 XT\t", "gfx1201"),
            ("AMD Radeon RX 9060 XT\t", "gfx1200"),
            ("AMD Radeon RX 7900 XTX\t", "gfx1100"),
            ("AMD Radeon RX 7800 XT\t", "gfx1101"),
            ("AMD Radeon RX 7600\t", "gfx1102"),
            ("AMD Radeon RX 6800 XT\t", "gfx1030"),
            ("AMD Radeon RX 6800M\t", "gfx1031"),
            ("AMD Radeon RX 6700 XT\t", "gfx1031"),
            ("AMD Radeon RX 6600\t", "gfx1032"),
            ("AMD Radeon RX 6500 XT\t", "gfx1034"),
            ("AMD Radeon 680M\t", "gfx1035"),
            ("AMD Radeon 660M\t", "gfx1035"),
            ("AMD Radeon 610M\t", "gfx1036"),
            ("AMD Radeon 780M\t", "gfx1103"),
            ("AMD Radeon 760M\t", "gfx1103"),
            ("AMD Radeon 740M\t", "gfx1103"),
            ("AMD Radeon 8060S\t", "gfx1151"),
            ("AMD Radeon 890M\t", "gfx1150"),
            ("AMD Radeon 860M\t", "gfx1152"),
            ("AMD Radeon 820M\t", "gfx1153"),
            ("Steam Deck\t", "gfx1033"),
        ] {
            assert_eq!(
                parse_windows_display_gfx_target(name),
                Some(expected.to_owned()),
                "{name}"
            );
        }
    }

    /// The public wrapper `examine`'s Windows GPU probe reads, over the four
    /// Vega iGPU device ids that matter to `info-20-gpu-no-rocm-support`.
    ///
    /// This is the only source of a gfx target for those parts on a Windows
    /// host with no HIP SDK: Windows names these iGPUs only "AMD Radeon(TM)
    /// Graphics", which no row of the name table resolves, and
    /// `hipInfo` is in the SDK that is not installed. Without it the ticket's
    /// 4700U laptop reported an empty target, and the check that exists for it
    /// could not fire on the machine it was written for.
    #[test]
    fn the_pnp_wrapper_answers_for_the_vega_igpus_with_no_rocm_build() {
        for (pnp, expected) in [
            ("PCI\\VEN_1002&DEV_1636&SUBSYS_08A71028&REV_C1", "gfx90c"),
            ("PCI\\VEN_1002&DEV_164C&SUBSYS_380D103C&REV_C1", "gfx90c"),
            ("PCI\\VEN_1002&DEV_1638&SUBSYS_0A2E1025&REV_C1", "gfx90c"),
            ("PCI\\VEN_1002&DEV_15E7&SUBSYS_8A431043&REV_C1", "gfx90c"),
            // A supported part through the same door, so this is not read as
            // "the wrapper returns gfx90c".
            ("PCI\\VEN_1002&DEV_7550&SUBSYS_2435148C", "gfx1201"),
        ] {
            assert_eq!(gfx_target_from_pnp_device_id(pnp), Some(expected), "{pnp}");
            assert_eq!(
                gfx_target_has_no_rocm_build(expected),
                expected == "gfx90c",
                "{pnp}: and the unsupported predicate has to agree about it"
            );
        }
        assert_eq!(
            gfx_target_from_pnp_device_id("PCI\\VEN_10DE&DEV_2504"),
            None,
            "an NVIDIA device id is not an AMD gfx target"
        );
        assert_eq!(
            gfx_target_from_pnp_device_id("PCI\\VEN_1002&DEV_FFFF"),
            None,
            "an AMD device id the table does not carry is unknown, not guessed"
        );
    }

    #[test]
    fn amd_pci_device_id_parser_requires_amd_vendor() {
        assert_eq!(
            amd_pci_device_id_from_pnp_id("PCI\\VEN_1002&DEV_7550&SUBSYS_2435148C"),
            Some("7550".to_owned())
        );
        assert_eq!(
            amd_pci_device_id_from_pnp_id("PCI\\VEN_1A03&DEV_2000"),
            None
        );
    }

    #[test]
    fn gc_version_converts_to_gfx_target() {
        assert_eq!(
            gfx_target_from_gc_version(11, 0, 1),
            Some("gfx1101".to_owned())
        );
        assert_eq!(
            gfx_target_from_gc_version(11, 0, 3),
            Some("gfx1103".to_owned())
        );
        // Two digits of major stay decimal.
        assert_eq!(
            gfx_target_from_gc_version(12, 5, 0),
            Some("gfx1250".to_owned())
        );
    }

    #[test]
    fn gc_version_encodes_components_above_nine_as_hex_digits() {
        // GC 9.0.10 is gfx90a (MI210/MI250), not "gfx9010": minor and revision
        // are single hex digits. Decimal concatenation agreed with hex only
        // while every component stayed below 10.
        assert_eq!(
            gfx_target_from_gc_version(9, 0, 10),
            Some("gfx90a".to_owned())
        );
        assert_eq!(
            gfx_target_from_gc_version(9, 4, 12),
            Some("gfx94c".to_owned())
        );

        // A component that is not a single hex digit describes no gfx target,
        // so detection falls through rather than acting on a fabricated one.
        assert_eq!(gfx_target_from_gc_version(12, 16, 0), None);
        assert_eq!(gfx_target_from_gc_version(12, 0, 16), None);
        assert_eq!(gfx_target_from_gc_version(0, 0, 1), None);
    }

    #[test]
    fn gfx90a_gc_version_normalizes_to_its_own_therock_family() {
        // The point of the fix, end to end: "gfx9010" missed every specific arm
        // of `normalize_therock_family` and fell through to the loose `gfx90`
        // one, yielding "gfx90X-dcgpu" — the wrong runtime wheel, and outside
        // `VLLM_PREFERRED_THEROCK_FAMILIES`, so engine selection changed too.
        let target = gfx_target_from_gc_version(9, 0, 10).expect("gfx90a target");
        assert_eq!(normalize_therock_family(&target), Some("gfx90a".to_owned()));
    }

    #[test]
    fn linux_kfd_gfx_target_parser_accepts_numeric_and_direct_tokens() {
        assert_eq!(
            parse_linux_kfd_gfx_target("110003"),
            Some("gfx1103".to_owned())
        );
        assert_eq!(
            parse_linux_kfd_gfx_target("120001"),
            Some("gfx1201".to_owned())
        );
        assert_eq!(
            parse_linux_kfd_gfx_target("gfx1103"),
            Some("gfx1103".to_owned())
        );
        // KFD packs gfx90a as 9·10000 + 0·100 + 10.
        assert_eq!(
            parse_linux_kfd_gfx_target("90010"),
            Some("gfx90a".to_owned())
        );
        // A packed version whose components are not single hex digits is not a
        // target; it must not be passed through as `gfx{digits}`, which used to
        // normalize to a plausible-looking but wrong family.
        assert_eq!(parse_linux_kfd_gfx_target("121600"), None);
        assert_eq!(parse_linux_kfd_gfx_target("not-a-target"), None);
    }

    #[test]
    fn gpu_support_level_for_host_gpu_reads_a_covered_summary_as_rocm_hip() {
        let host_gpu = HostGpuSummary {
            name: Some("AMD Instinct MI300X".to_owned()),
            gfx_target: Some("gfx942".to_owned()),
            therock_family: Some("gfx94X-dcgpu".to_owned()),
        };
        assert_eq!(
            gpu_support_level_for_host_gpu(&host_gpu, VulkanStatus::Available),
            GpuSupportLevel::RocmHip
        );
    }

    #[test]
    fn gpu_support_level_for_host_gpu_reads_a_vulkan_only_summary_as_vulkan_only() {
        let host_gpu = HostGpuSummary {
            name: Some("AMD Radeon Graphics".to_owned()),
            gfx_target: Some("gfx90c".to_owned()),
            therock_family: None,
        };
        assert_eq!(
            gpu_support_level_for_host_gpu(&host_gpu, VulkanStatus::Available),
            GpuSupportLevel::VulkanOnly
        );
    }

    #[test]
    fn gpu_support_level_for_host_gpu_reads_an_undetected_summary_as_unknown() {
        assert_eq!(
            gpu_support_level_for_host_gpu(&HostGpuSummary::default(), VulkanStatus::Available),
            GpuSupportLevel::Unknown
        );
    }

    /// A covering TheRock family is the whole answer, which is why that arm
    /// ignores `detected_gfx_target`: the family is itself a statement that a
    /// ROCm build exists for the target, and no gfx value can contradict it.
    ///
    /// The `None`/`Some(_)` case below is pinned as a property of the function,
    /// **not** because production reaches it. No call site can: the two
    /// struct-reading wrappers take both fields from one probed record, and
    /// `target_is_vulkan_only` (`apps/rocm/src/therock/family.rs`) passes
    /// `Some(value)` for a target the user named. So the arm could be narrowed
    /// to `(Some(_), Some(_))` and nothing outside this test would notice.
    ///
    /// It is left wide deliberately — the answer genuinely does not depend on
    /// the first argument — and this case is what stops a later narrowing being
    /// mistaken for a no-op. An earlier version of this comment claimed
    /// `resolve_family` depends on the wide arm; it does not, and that was
    /// wrong.
    #[test]
    fn gpu_support_level_is_rocm_hip_when_a_family_covers_it() {
        assert_eq!(
            gpu_support_level(Some("gfx90a"), Some("gfx90a"), VulkanStatus::Available),
            GpuSupportLevel::RocmHip
        );
        // A covering family wins outright: a host whose Vulkan probe found
        // nothing still has ROCm, and must not be downgraded for it.
        assert_eq!(
            gpu_support_level(Some("gfx90a"), Some("gfx90a"), VulkanStatus::Absent),
            GpuSupportLevel::RocmHip
        );
        assert_eq!(
            gpu_support_level(None, Some("gfx90a"), VulkanStatus::Absent),
            GpuSupportLevel::RocmHip
        );
        // Even for a target this file's own table says has no ROCm build: the
        // family the caller resolved is a statement about ROCm support, and a
        // detected target cannot outvote it.
        assert_eq!(
            gpu_support_level(Some("gfx90c"), Some("gfx90a"), VulkanStatus::Absent),
            GpuSupportLevel::RocmHip
        );
    }

    #[test]
    fn gpu_support_level_is_unknown_without_detection_or_for_an_unrecognized_target() {
        assert_eq!(
            gpu_support_level(None, None, VulkanStatus::Available),
            GpuSupportLevel::Unknown
        );
        // Finding a Vulkan driver says nothing about whether ROCm would work on
        // an unrecognized target, so it must not promote a detection gap into a
        // support claim.
        assert_eq!(
            gpu_support_level(
                Some("gfx_totally_unrecognized"),
                None,
                VulkanStatus::Available
            ),
            GpuSupportLevel::Unknown
        );
    }

    #[test]
    fn gpu_support_level_is_vulkan_only_for_gfx90c_with_a_vulkan_driver() {
        assert_eq!(
            gpu_support_level(Some("gfx90c"), None, VulkanStatus::Available),
            GpuSupportLevel::VulkanOnly
        );
        // An installed driver that enumerated no device is still worth routing
        // to; the level says "Vulkan", and `examine`'s own line carries how sure
        // the probe was.
        assert_eq!(
            gpu_support_level(
                Some("gfx90c"),
                None,
                VulkanStatus::DriverPresentDevicesUnverified
            ),
            GpuSupportLevel::VulkanOnly
        );
    }

    /// The common no-driver host: no ICD, no device, and no `vulkaninfo` to
    /// ask. It must not be promised a Vulkan path — that is the symptom this
    /// change exists to remove, and it is the usual shape, since a host with no
    /// driver generally has no `vulkaninfo` either.
    ///
    /// `Unknown` (a platform the probe cannot look at) keeps the benefit of the
    /// doubt; `Inconclusive` has been looked at and showed nothing.
    #[test]
    fn a_probed_host_with_no_evidence_is_not_promised_vulkan() {
        assert_eq!(
            gpu_support_level(
                Some("gfx90c"),
                None,
                crate::host_gpu::VulkanStatus::Inconclusive
            ),
            GpuSupportLevel::VulkanUnconfirmed,
            "a host probed with no answer must be told neither that Vulkan runs nor \
             that it is absent — a Windows box with a working Adrenalin driver lands \
             here, since the legacy Khronos key and a missing `vulkaninfo` leave no \
             evidence to find"
        );
        assert_eq!(
            gpu_support_level(Some("gfx90c"), None, crate::host_gpu::VulkanStatus::Unknown),
            GpuSupportLevel::VulkanOnly,
            "a platform that cannot be probed keeps the benefit of the doubt"
        );
    }

    #[test]
    fn gpu_support_level_reports_no_gpu_backend_when_the_vulkan_probe_found_none() {
        assert_eq!(
            gpu_support_level(Some("gfx90c"), None, VulkanStatus::Absent),
            GpuSupportLevel::NoGpuBackend,
            "a confirmed-absent Vulkan driver must not read as a usable Vulkan path"
        );
    }

    /// A platform the probe cannot read is not a platform without Vulkan.
    /// Withholding the only path such a host has, on the strength of a probe
    /// that never ran, would be a worse answer than the assumption this change
    /// replaces.
    #[test]
    fn gpu_support_level_keeps_vulkan_when_the_probe_could_not_run() {
        assert_eq!(
            gpu_support_level(Some("gfx90c"), None, VulkanStatus::Unknown),
            GpuSupportLevel::VulkanOnly
        );
    }
}
