// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The checks that apply on Linux only: the kernel and the amdgpu module, device
//! node access, the package repositories and the repo-native install, the
//! GTT/TTM aperture an integrated GPU is given and the amdkfd SVM failures the
//! kernel log reports against it, and the helpers that pick which package
//! manager's commands to print.

use super::scoring::{
    KEYWORDS_CONTAINER, KEYWORDS_DPKG_BROKEN, KEYWORDS_IOMMU_HANG, KEYWORDS_KFD_PERMISSION,
    KEYWORDS_MODULE_NOT_LOADED, KEYWORDS_REPO_BROKEN, amd_gpu_count, apu_unified_memory_keywords,
    finalize, keyword_score, symptom_matches, zero,
};
use super::{Diagnosis, Fix};
use crate::examine::Examination;

/// The phrase `check_3_rocm_kernel_unsupported` puts in its evidence when
/// `amdgpu_loaded` is `Some(false)` and ROCm is installed.
const AMDGPU_KERNEL_MODULE_NOT_LOADED: &str = "the amdgpu kernel module is not loaded";
/// The evidence line `check_5_amdgpu_blacklisted` adds when `amdgpu_loaded` is
/// `Some(false)`.
const AMDGPU_MODULE_NOT_LOADED: &str = "amdgpu module is not loaded";
/// The start of the evidence line `check_5_amdgpu_blacklisted` adds when Secure
/// Boot is enabled and `amdgpu_loaded` is `Some(false)`.
const SECURE_BOOT_BLOCKED_AMDGPU: &str = "Secure Boot is enabled and amdgpu didn't load";

/// One phrase per evidence line that only `amdgpu_loaded == Some(false)` produces.
///
/// The checks build their lines from these same constants, so a test that asserts
/// a diagnosis cites none of them (the e2e scenario for a built-in `amdgpu`)
/// cannot drift from the wording and pass vacuously.
pub const AMDGPU_MISSING_EVIDENCE: [&str; 3] = [
    AMDGPU_KERNEL_MODULE_NOT_LOADED,
    AMDGPU_MODULE_NOT_LOADED,
    SECURE_BOOT_BLOCKED_AMDGPU,
];

pub(super) fn check_3_rocm_kernel_unsupported(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let kernel = &e.kernel_release;
    let distro = &e.distro_id;
    let distro_v = &e.distro_version;
    let rocm_version = &e.rocm_version;

    if !rocm_version.is_empty() && e.amdgpu_loaded == Some(false) {
        score += 30;
        evidence.push(format!(
            "ROCm {rocm_version} is installed but {AMDGPU_KERNEL_MODULE_NOT_LOADED}; this is typical when DKMS failed against an unsupported kernel."
        ));
    }

    let (_kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_DPKG_BROKEN);
    if kw_ev.iter().any(|l| l.to_lowercase().contains("dkms")) {
        score += 30;
        evidence.extend(kw_ev);
    }

    if score <= 0 {
        return zero("fix-3-rocm-kernel", "ROCm/distro/kernel triple unsupported");
    }
    let mut commands = vec![
        format!("# Current: kernel={kernel} distro={distro} {distro_v} rocm={rocm_version}"),
        "# Compare to the live AMD matrix:".to_owned(),
        "#   https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html".to_owned(),
    ];
    if dkms_driver_plan_is_supported(e) {
        commands.push("# If your kernel is above the supported range, install the HWE".to_owned());
        commands.push(
            "# kernel that matches ROCm, then rerun `rocm install driver --dkms --yes`.".to_owned(),
        );
    } else {
        commands.push(format!(
            "# `rocm install driver --dkms` plans nothing on {distro} {distro_v}: it isn't one of the AMD-documented distros/versions above, so rerunning it won't fix this."
        ));
    }
    let fix = Fix {
        summary: "Cross-check your kernel/distro against the live AMD compatibility matrix before reinstalling.".to_owned(),
        commands,
        fix_id: "fix-3-rocm-kernel".to_owned(),
        needs_reboot: true,
        // Check rocminfo's own exit code: piping through `head` would report
        // the pipeline's last stage and mask a missing/failing `rocminfo`.
        verify: "lsmod | grep amdgpu && rocminfo >/dev/null 2>&1".to_owned(),
        ..Fix::default()
    };
    finalize(
        "fix-3-rocm-kernel",
        "ROCm version + distro/kernel form an unsupported triple",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_4_render_group(e: &Examination, symptom: &str) -> Diagnosis {
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_KFD_PERMISSION);
    // The user can already open the device, so group membership is not what
    // stands between them and the GPU. Only a pasted error that names a
    // permission failure on the device keeps the entry: then the examination
    // and the error disagree, and the error is the stronger evidence.
    if kw_score == 0
        && e.kfd
            .as_ref()
            .is_some_and(|kfd| kfd.exists && kfd.user_can_write == Some(true))
    {
        return zero("fix-4-render-group", "User missing render/video group");
    }
    let mut score = 0;
    let mut evidence = Vec::new();
    if e.in_render_group == Some(false) {
        score += 35;
        evidence.push("user is NOT in the 'render' group".to_owned());
    }
    if e.in_video_group == Some(false) {
        score += 10;
        evidence.push("user is NOT in the 'video' group".to_owned());
    }
    if let Some(kfd) = &e.kfd
        && kfd.exists
        && kfd.user_can_write == Some(false)
    {
        score += 25;
        evidence.push(format!(
            "/dev/kfd exists (mode {}, group {}) but the current user can't write to it",
            kfd.mode, kfd.owner_group
        ));
    }
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero("fix-4-render-group", "User missing render/video group");
    }
    let owner_group = e.kfd.as_ref().map_or("", |k| k.owner_group.as_str());
    let mut fix = render_group_plan(owner_group, e.groups_on_host.as_deref());
    fix.fix_id = "fix-4-render-group".to_owned();
    // With no group to name there is nothing to run, no re-login to wait for
    // and nothing to verify: the flags line then says `rocm fix` changes
    // nothing (it exits 3 with the reason), not that it can run the command.
    if !fix.unavailable_here {
        fix.needs_sudo = true;
        fix.needs_relogin = true;
        fix.verify = crate::fix::RENDER_GROUP_VERIFY.to_owned();
        fix.notes = vec![
            "Group membership only takes effect after a full re-login (or reboot). `newgrp <group>` gives the current shell access but not other terminals or services.".to_owned(),
        ];
    }
    finalize(
        "fix-4-render-group",
        "User not in render/video group (or /dev/kfd owned by the other group)",
        score,
        evidence,
        fix,
    )
}

/// The summary and the command of fix-4's plan, from the group that owns
/// `/dev/kfd` and the groups the host's database names (`None` when it was
/// not read).
///
/// The groups come from `crate::fix::render_group_targets` and the arguments
/// from `crate::fix::usermod_args`, which `rocm fix` builds its own `usermod`
/// from, so the line printed here is the one the fix runs (held by
/// `the_render_group_plan_diagnose_prints_is_the_one_fix_runs`). When no
/// group can be named the plan carries no command, only the reason: a
/// `usermod` naming a group the host does not have fails, and `stat` prints
/// `UNKNOWN` for a group it cannot name.
fn render_group_plan(owner_group: &str, groups_on_host: Option<&[String]>) -> Fix {
    let targets = crate::fix::render_group_targets(owner_group, |group| {
        groups_on_host.is_some_and(|known| known.iter().any(|g| g == group))
    });
    if targets.is_empty() {
        let reason = crate::fix::no_target_reason(
            owner_group,
            crate::fix::PlanReader::Examination {
                database_read: groups_on_host.is_some(),
            },
        );
        return Fix {
            summary: format!(
                "No group to add the current user to: {reason}. Give the user access to /dev/kfd another way, or create the group, then re-run `rocm diagnose`."
            ),
            commands: vec![
                format!("# {reason}."),
                "# Check with: ls -l /dev/kfd; getent group render video".to_owned(),
            ],
            // Only when the host's groups were read: with `None` the diagnosis
            // cannot tell, and `rocm fix` reads them live and may well run.
            unavailable_here: groups_on_host.is_some(),
            ..Fix::default()
        };
    }
    let groups = targets.join(",");
    let named = targets
        .iter()
        .map(|g| format!("'{g}'"))
        .collect::<Vec<_>>()
        .join(" and ");
    Fix {
        summary: format!("Add the current user to {named} and log out/in."),
        commands: vec![format!(
            "sudo usermod {}",
            crate::fix::usermod_args(&groups, "\"$USER\"").join(" ")
        )],
        ..Fix::default()
    }
}

pub(super) fn check_5_amdgpu_blacklisted(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let blacklisted = &e.amdgpu_blacklisted_in;
    if !blacklisted.is_empty() {
        score += 55;
        evidence.push(format!("amdgpu is blacklisted in: {blacklisted:?}"));
    }
    if e.amdgpu_loaded == Some(false) {
        score += 35;
        evidence.push(AMDGPU_MODULE_NOT_LOADED.to_owned());
    }
    if e.rocminfo_status == "not-loaded" {
        score += 25;
        evidence.push("rocminfo says 'ROCk module is NOT loaded'".to_owned());
    }
    if e.secure_boot == "enabled" && e.amdgpu_loaded == Some(false) {
        score += 10;
        evidence.push(format!("{SECURE_BOOT_BLOCKED_AMDGPU} -- DKMS modules are often blocked until you sign them or disable Secure Boot."));
    }
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_MODULE_NOT_LOADED);
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero("fix-5-amdgpu-load", "amdgpu not loaded");
    }
    let mut commands = Vec::new();
    if !blacklisted.is_empty() {
        for f in blacklisted {
            commands.push(format!(
                "# Inspect & remove the blacklist line: sudo $EDITOR {f}"
            ));
        }
        commands.push("sudo update-initramfs -u   # Debian/Ubuntu".to_owned());
        commands.push("sudo dracut -f             # Fedora/RHEL".to_owned());
    }
    commands.push("sudo modprobe amdgpu".to_owned());
    if e.secure_boot == "enabled" {
        commands.push("# Secure Boot is on; if amdgpu still won't load, the DKMS module isn't signed. Sign it (mokutil) or disable Secure Boot.".to_owned());
    }
    let fix = Fix {
        summary: "Remove amdgpu from any modprobe blacklist and load it.".to_owned(),
        commands,
        needs_sudo: true,
        // Catalog-aligned, not state-derived: fix/catalog.rs's FixRecipe for this fix-id sets
        // needs_reboot unconditionally. On this no-blacklist path the plan is just
        // `modprobe amdgpu` (or that plus a Secure Boot signing note, whose own
        // remedy can require a reboot) -- diagnose conforms to the catalog rather
        // than the reverse (see fix/catalog.rs's assert_needs_reboot_matches_the_catalog) so
        // `rocm diagnose` and `rocm fix` never disagree; over-warning is limited to
        // the plain no-Secure-Boot sub-case, judged cheaper than the drift it replaces.
        needs_reboot: true,
        fix_id: "fix-5-amdgpu-load".to_owned(),
        verify: "lsmod | grep amdgpu && rocminfo | head -n 5".to_owned(),
        ..Fix::default()
    };
    finalize(
        "fix-5-amdgpu-load",
        "amdgpu kernel module not loaded (or blacklisted)",
        score,
        evidence,
        fix,
    )
}

/// The package manager's own "re-resolve the repo metadata" command for
/// `family`, without a `sudo` prefix. Shared by `check_7_stale_repos` and
/// `check_12_repo_native_broken` so a future per-family tweak (e.g. adding
/// `--non-interactive` to one of these) only has one copy to update instead
/// of drifting across the two checks.
fn refresh_command_for_family(family: &str) -> Option<&'static str> {
    match family {
        "apt" => Some("apt update"),
        // `dnf clean all` only deletes the local cache and always exits 0; it
        // can't fail even when a repo file is malformed or unreachable, which
        // is exactly what `verify` needs to catch. `dnf makecache` re-fetches
        // and parses the metadata, so it fails loudly in that case, matching
        // `apt update` and `zypper refresh` below.
        "dnf" => Some("dnf makecache"),
        "zypper" => Some("zypper refresh"),
        _ => None,
    }
}

pub(super) fn check_7_stale_repos(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let repos = &e.rocm_repos_seen;
    if repos.len() >= 2 {
        score += 40;
        evidence.push(format!(
            "{} ROCm/AMDGPU repo files present: {repos:?}",
            repos.len()
        ));
    }
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_REPO_BROKEN);
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero("fix-7-stale-repos", "Stale ROCm repos");
    }
    let family = repo_pkg_family(e);
    let mut commands = Vec::new();
    match family {
        "apt" => commands
            .push("ls /etc/apt/sources.list.d/ | grep -iE 'rocm|amdgpu|radeon' || true".to_owned()),
        "dnf" => {
            commands
                .push("ls /etc/yum.repos.d/ | grep -iE 'rocm|amdgpu|radeon' || true".to_owned());
        }
        "zypper" => commands
            .push("ls /etc/zypp/repos.d/ | grep -iE 'rocm|amdgpu|radeon' || true".to_owned()),
        _ => {}
    }
    for r in repos {
        commands.push(format!(
            "# sudo mv {r} {r}.bak     # quarantine, do not delete yet"
        ));
    }
    if let Some(cmd) = refresh_command_for_family(family) {
        commands.push(format!("sudo {cmd}"));
    }
    commands.push(
        "# If the package manager now resolves, reinstall the driver only (review the plan, then approve):"
            .to_owned(),
    );
    if dkms_driver_plan_is_supported(e) {
        commands.push("#   rocm install driver --dkms   # review the plan".to_owned());
        commands
            .push("#   rocm install driver --dkms --yes   # reinstalls the driver only".to_owned());
    } else {
        commands.push(format!(
            "#   `rocm install driver --dkms` plans nothing on {} {}: it isn't one of the AMD-documented distros/versions; see https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html",
            e.distro_id, e.distro_version
        ));
    }
    let verify = match refresh_command_for_family(family) {
        // `set -o pipefail` so the exit status reflects `{cmd}` itself, not
        // `tail` (which exits 0 regardless) -- otherwise a copy-pasted
        // failure of this command silently reads as success.
        Some(cmd) => format!("bash -c 'set -o pipefail; sudo {cmd} 2>&1 | tail -n 20'"),
        // No package manager to refresh on this host, so the only real
        // post-condition the suggested (commented-out) `mv ... .bak`
        // commands above leave behind is that the flagged repo files are
        // gone from their original paths -- unlike
        // `rocm examine --json | grep -q '"rocm_install_method"'`, which is
        // present in every `examine --json` output regardless of host state
        // and so can never fail. When no repo files were actually flagged
        // (the symptom text alone triggered this fix), there is nothing to
        // assert about a `mv` command that never ran, so fall back to a
        // real, still-falsifiable check: no ROCm/AMDGPU repo file exists
        // under any of the three families' repo directories.
        None if repos.is_empty() => {
            "! ls /etc/apt/sources.list.d/ /etc/yum.repos.d/ /etc/zypp/repos.d/ 2>/dev/null \
             | grep -iE 'rocm|amdgpu|radeon'"
                .to_owned()
        }
        None => repos
            .iter()
            .map(|r| format!("! test -e '{r}'"))
            .collect::<Vec<_>>()
            .join(" && "),
    };
    let fix = Fix {
        summary: "Quarantine duplicate ROCm/AMDGPU repo files and resolve the package manager before re-running any installer.".to_owned(),
        commands,
        needs_sudo: true,
        fix_id: "fix-7-stale-repos".to_owned(),
        verify,
        ..Fix::default()
    };
    finalize(
        "fix-7-stale-repos",
        "Stale or conflicting APT/DNF/zypper repos from prior installer runs",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_10_container_devices(e: &Examination, symptom: &str) -> Diagnosis {
    if !e.in_container {
        return zero("fix-10-container", "Container missing devices");
    }
    let kind = if e.container_kind.is_empty() {
        "container".to_owned()
    } else {
        e.container_kind.clone()
    };
    let mut score = 25;
    let mut evidence = vec![format!("running inside a {kind}")];
    // Mirror diagnose.py: a null kfd contributes 0 (the script reads
    // `kfd.get("exists") is False`, which is not True for a missing key). The
    // probe always populates kfd, so this only matters for hand-built exams.
    if let Some(kfd) = &e.kfd {
        if !kfd.exists {
            score += 40;
            evidence.push("/dev/kfd is not present in the container".to_owned());
        } else if kfd.user_can_write == Some(false) {
            score += 30;
            evidence.push("/dev/kfd is present but not writable by the container user".to_owned());
        }
    }
    if e.render_devices.is_empty() {
        score += 20;
        evidence.push("no /dev/dri/renderD* visible in the container".to_owned());
    }
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_CONTAINER);
    score += kw_score;
    evidence.extend(kw_ev);

    let fix = Fix {
        summary: "Re-launch the container with the AMD devices and the render group passed through.".to_owned(),
        commands: vec![
            "# Docker / Podman flags AMD-recommends:".to_owned(),
            "docker run --rm -it \\".to_owned(),
            "  --device=/dev/kfd \\".to_owned(),
            "  --device=/dev/dri \\".to_owned(),
            "  --group-add render \\".to_owned(),
            "  --security-opt seccomp=unconfined \\".to_owned(),
            "  --shm-size=8g \\".to_owned(),
            "  rocm/pytorch:latest".to_owned(),
            "# Rootless podman: also pass `--userns=keep-id` and ensure the".to_owned(),
            "# host user is in the render group; podman maps it through.".to_owned(),
        ],
        fix_id: "fix-10-container".to_owned(),
        verify: "rocminfo | head -n 5".to_owned(),
        notes: vec!["Use rocm/pytorch or rocm/dev-ubuntu-22.04 as a known-good image. Mixing host ROCm + container ROCm versions is a separate footgun.".to_owned()],
        ..Fix::default()
    };
    finalize(
        "fix-10-container",
        "Container can't see /dev/kfd or /dev/dri/renderD*",
        score,
        evidence,
        fix,
    )
}

pub(super) fn check_11_iommu_hang(e: &Examination, symptom: &str) -> Diagnosis {
    if amd_gpu_count(e) < 2 {
        return zero("fix-11-iommu", "Multi-GPU IOMMU hang");
    }
    let mut score = 0;
    let mut evidence = vec![format!("{} AMD GPUs detected", amd_gpu_count(e))];
    let iommu = &e.iommu_kernel_param;
    if !iommu.is_empty() && iommu != "pt" {
        score += 25;
        evidence.push(format!("kernel cmdline has iommu={iommu} (not 'pt')"));
    }
    if iommu.is_empty() {
        score += 10;
        evidence.push("no iommu= flag on kernel cmdline (default may be 'on')".to_owned());
    }
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_IOMMU_HANG);
    score += kw_score;
    evidence.extend(kw_ev);

    if score < 25 {
        return zero("fix-11-iommu", "Multi-GPU IOMMU hang");
    }
    let fix = Fix {
        summary: "Add `iommu=pt` to the kernel command line so DMA goes through pass-through mode. This requires editing GRUB and rebooting.".to_owned(),
        commands: vec![
            "# Inspect the current cmdline:".to_owned(),
            "cat /proc/cmdline".to_owned(),
            "# Edit /etc/default/grub and add iommu=pt to GRUB_CMDLINE_LINUX_DEFAULT:".to_owned(),
            "sudo $EDITOR /etc/default/grub".to_owned(),
            "sudo update-grub                # Debian/Ubuntu".to_owned(),
            "sudo grub2-mkconfig -o /boot/grub2/grub.cfg   # Fedora/RHEL".to_owned(),
            "# Reboot for the change to take effect, then retry the multi-GPU job.".to_owned(),
        ],
        needs_sudo: true,
        needs_reboot: true,
        fix_id: "fix-11-iommu".to_owned(),
        verify: "cat /proc/cmdline | grep -o 'iommu=\\w*'".to_owned(),
        ..Fix::default()
    };
    finalize(
        "fix-11-iommu",
        "Multi-GPU hang on systems with IOMMU enabled",
        score,
        evidence,
        fix,
    )
}

/// Best-effort package-manager family for this host: prefer the family
/// implied by the repo dir the marker files live under, since that's the
/// config these commands act on, and fall back to the same `ID_LIKE`-aware
/// resolver `openmpi` uses only when no repo file was found -- restricted to
/// apt/dnf/zypper, the only families this check has remediation for: a
/// pacman host (which `openmpi`'s resolver can return, for its own,
/// unrelated library installers) falls back to `"unknown"`, rather than the
/// remediation commands mismatching a real "pacman" answer.
fn repo_pkg_family(e: &Examination) -> &'static str {
    if e.rocm_repos_seen.iter().any(|r| r.contains("/etc/apt/")) {
        return "apt";
    }
    if e.rocm_repos_seen
        .iter()
        .any(|r| r.contains("/etc/yum.repos.d/"))
    {
        return "dnf";
    }
    if e.rocm_repos_seen.iter().any(|r| r.contains("/etc/zypp/")) {
        return "zypper";
    }
    // The two `match family` sites below only implement apt/dnf/zypper
    // remediation (this check has no pacman-based repo-native ROCm install to
    // recover, unlike `openmpi`'s library installers); their `_` arms already
    // treat any unhandled string, including a literal `"pacman"`, as "no
    // package-manager-specific command" -- so collapsing pacman to
    // `"unknown"` here doesn't change that match's behavior. It's kept so the
    // family string this function returns always matches what its callers
    // actually handle, rather than leaking a fourth value they merely happen
    // to no-op on today.
    crate::openmpi::resolve_package_manager(
        &e.distro_id.to_ascii_lowercase(),
        &e.distro_id_like.to_ascii_lowercase(),
    )
    .filter(|pm| {
        matches!(
            pm,
            crate::openmpi::PackageManager::Apt
                | crate::openmpi::PackageManager::Dnf
                | crate::openmpi::PackageManager::Zypper
        )
    })
    .map_or("unknown", crate::openmpi::PackageManager::as_str)
}

/// Whether `rocm_install_method` indicates a package-manager-driven install,
/// covering both the marker-file-based `"repo-native"` value and the
/// dpkg/rpm-query fallback's `"apt"`/`"dnf"` (see `probe_rocm_install` in
/// `examine/rocm_install_probe.rs`): a host without one of `REPO_NATIVE_INSTALL_MARKERS` present
/// but whose package manager confirms `rocm-hip-runtime` is installed is
/// still repo-native-managed, just detected a different way. A distribution-only
/// SDK is `"distro-package"`, never matched, whatever repo marker is present.
///
/// `"amdgpu-install"` is kept as a legacy alias of `"repo-native"`: an older
/// `rocm remote doctor` client can still send the retired value for a while
/// after this rename, and dropping it here would silently lose fix-12
/// evidence for that machine rather than just serving a stale label.
fn is_repo_native_installed(method: &str) -> bool {
    matches!(method, "repo-native" | "amdgpu-install" | "apt" | "dnf")
}

/// Whether `rocm install driver --dkms` plans any commands for this host.
///
/// Mirrors the full `(os_id, version_id)` / `ID_LIKE`-derivative
/// matrix in `apps/rocm/src/driver_plan.rs::build_driver_install_plan_at`
/// (`rocm-core` can't call that plan builder directly: `apps/rocm` depends
/// on `rocm-core`, not the reverse).
pub fn dkms_driver_plan_is_supported(e: &Examination) -> bool {
    let os_id = e.distro_id.to_ascii_lowercase();
    let version_id = e.distro_version.as_str();
    match (os_id.as_str(), version_id) {
        ("ubuntu", "22.04" | "24.04" | "26.04") => true,
        ("debian", "12" | "13") => true,
        ("rhel", "10.1" | "10.0" | "9.7" | "9.6" | "9.4" | "8.10") => true,
        ("ol", "10.1" | "9.7" | "8.10") => true,
        ("rocky", "9.4" | "9.6" | "9.7") => true,
        ("sles" | "sle", "15.7") => true,
        _ => {
            let likes: Vec<String> = e
                .distro_id_like
                .split_whitespace()
                .map(str::to_ascii_lowercase)
                .collect();
            let mentions = |family: &str| likes.iter().any(|like| like == family);
            (mentions("ubuntu") && matches!(version_id, "22.04" | "24.04" | "26.04"))
                || (mentions("debian") && matches!(version_id, "12" | "13"))
                || (mentions("rhel")
                    && !matches!(os_id.as_str(), "ol" | "oracle")
                    && matches!(version_id, "10.1" | "10.0" | "9.7" | "9.6" | "9.4" | "8.10"))
        }
    }
}

pub(super) fn check_12_repo_native_broken(e: &Examination, symptom: &str) -> Diagnosis {
    let mut score = 0;
    let mut evidence = Vec::new();
    let method = &e.rocm_install_method;
    if is_repo_native_installed(method) {
        evidence.push("ROCm was installed via the repo-native package-manager flow".to_owned());
    }
    let (kw_score, kw_ev) = keyword_score(symptom, KEYWORDS_DPKG_BROKEN);
    score += kw_score;
    evidence.extend(kw_ev);
    if is_repo_native_installed(method) && kw_score > 0 {
        score += 20;
    }

    if score <= 0 {
        return zero("fix-12-installer", "repo-native install broken state");
    }
    let family = repo_pkg_family(e);
    // Purging `amdgpu-dkms` is only the first half of purge-then-reinstall:
    // where rocm-cli plans no reinstall (undocumented distro) it would strip
    // the driver with nothing to put back, so that step is withheld there.
    let reinstall_planned = dkms_driver_plan_is_supported(e);
    let mut commands = vec!["# Clear the half-configured package/DKMS state first.".to_owned()];
    match family {
        "apt" => {
            commands.push("sudo dpkg --configure -a".to_owned());
            commands.push("sudo apt-get install -f".to_owned());
            if reinstall_planned {
                commands.push("sudo apt-get purge -y amdgpu-dkms".to_owned());
            }
        }
        "dnf" if reinstall_planned => commands.push("sudo dnf remove -y amdgpu-dkms".to_owned()),
        "zypper" if reinstall_planned => {
            commands.push("sudo zypper remove -y amdgpu-dkms".to_owned());
        }
        _ => {}
    }
    commands.push(
        "# Quarantine (do not delete) the repo files, then let the package manager".to_owned(),
    );
    commands.push("# forget the broken state before reinstalling.".to_owned());
    if e.rocm_repos_seen.is_empty() {
        // No repo file was actually seen on this host, so show an example
        // matching the detected package family rather than always the apt
        // path -- a dnf/zypper host has no `/etc/apt/` at all.
        let example = match family {
            "dnf" => "/etc/yum.repos.d/amdgpu.repo",
            "zypper" => "/etc/zypp/repos.d/amdgpu.repo",
            _ => "/etc/apt/sources.list.d/amdgpu.list",
        };
        commands.push(format!(
            "# sudo mv {example} {example}.bak     # or the equivalent for your package manager"
        ));
    } else {
        for r in &e.rocm_repos_seen {
            commands.push(format!(
                "# sudo mv {r} {r}.bak     # quarantine, do not delete yet"
            ));
        }
    }
    if let Some(cmd) = refresh_command_for_family(family) {
        commands.push(format!("sudo {cmd}"));
    }
    let summary = if dkms_driver_plan_is_supported(e) {
        commands.push("# Reinstall via rocm-cli's repo-native flow:".to_owned());
        commands.push("rocm install driver --dkms --yes".to_owned());
        "Clear the half-configured package/DKMS state, quarantine the repo-native install's repo files, THEN reinstall via `rocm install driver --dkms --yes`.".to_owned()
    } else {
        commands.push(
            "# rocm-cli has no automated DKMS driver plan for this distro; reinstall the"
                .to_owned(),
        );
        commands.push("# driver manually per AMD's install docs:".to_owned());
        commands.push("#   https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html".to_owned());
        format!(
            "Clear the half-configured package/DKMS state and quarantine the repo-native install's repo files; rocm-cli has no automated DKMS driver plan for {} {}, so reinstall the driver manually per AMD's docs.",
            e.distro_id, e.distro_version
        )
    };

    // Query the package manager's own records, not `rocm examine`'s
    // self-reported `rocm_install_method` marker: that marker is set from
    // repo-marker-file presence before dpkg/rpm is consulted (see
    // `probe_rocm_install`), so a repo file left behind by a failed
    // `install --dkms` keeps the marker true even though the package
    // never actually installed. (Except where the only SDK is the
    // distribution's package: the probe then labels it `distro-package`.)
    //
    // Must check the *targeted* package's installed status, not just that
    // some `rocm`/`amdgpu` name appears anywhere: a bare `grep -qE
    // 'rocm|amdgpu'` also matches unrelated stock packages (e.g.
    // `libdrm-amdgpu1`), and matches a healthy `rocm-*` package sitting
    // next to the broken `amdgpu-dkms` this fix targets. So query
    // `amdgpu-dkms` specifically, via dpkg's full `Status` field
    // (`install ok installed`, not a `^ii` substring) or `rpm -q`. Also
    // confirm DKMS itself reports the module built, and check
    // `rocminfo`'s own exit code directly -- piping through `head` would
    // report the pipeline's last stage, masking a missing/failing
    // `rocminfo`.
    //
    let verify = if dkms_driver_plan_is_supported(e) {
        "(dpkg-query -W -f='${Status}' amdgpu-dkms 2>/dev/null | grep -q 'install ok installed' \
         || rpm -q amdgpu-dkms >/dev/null 2>&1) \
         && dkms status amdgpu 2>/dev/null | grep -q installed \
         && rocminfo >/dev/null 2>&1"
            .to_owned()
    } else {
        // No AMD-documented package/DKMS name to check on an undocumented
        // distro -- the manual reinstall above is on the user, not rocm-cli,
        // so the only thing this fix itself can still assert is that the
        // GPU stack actually works afterward.
        "rocminfo >/dev/null 2>&1".to_owned()
    };
    let fix = Fix {
        summary,
        commands,
        needs_sudo: true,
        needs_reboot: true,
        fix_id: "fix-12-installer".to_owned(),
        verify,
        notes: vec!["If the purge/remove step warns it will take unrelated packages with it, stop and resolve those by hand before continuing.".to_owned()],
        ..Fix::default()
    };
    finalize(
        "fix-12-installer",
        "Repo-native install left a broken state (repo regression / partial DKMS)",
        score,
        evidence,
        fix,
    )
}

/// The stable handle for the unified-memory entry, shared with its recipe in
/// [`crate::fix`].
pub const APU_UNIFIED_MEMORY_FIX_ID: &str = "fix-25-apu-unified-memory";

/// What a paste has to name before the two bare parameter-name keywords in
/// [`KEYWORDS_APU_UNIFIED_MEMORY`](super::scoring::KEYWORDS_APU_UNIFIED_MEMORY)
/// are scored at all.
///
/// Only the two lines that are a refused reservation. `already allocated by
/// svm` is deliberately absent: the entry's own reasoning, in
/// [`SVM_ALREADY_ALLOCATED_LOG_SCORE`] and in the keyword table, is that an
/// address collision is a different fault and corroboration rather than
/// proof. Letting it anchor the parameter names would hand it 30 + 20 = 50 and
/// make it proof after all, through a phrase that names no failure -- the same
/// verdict `svm_evidence` refuses the identical line in the kernel log.
///
/// Built from the probe's own constants rather than typed out, so a correction
/// to the kernel's wording moves the detector, the paste table and this gate
/// together -- a property held by the code below, which no test can pin, since
/// a hand-typed copy is the same text until the kernel's wording changes. Both
/// are plain lower-case text with no regex metacharacter, so each drops into an
/// alternation branch; that and the gate behaviour are held by
/// `the_anchor_gate_admits_the_refusal_and_refuses_the_collision`.
fn apu_unified_memory_anchor_pattern() -> String {
    format!(
        "{}|{}",
        crate::examine::SVM_MAPPING_FAILED,
        crate::examine::SVM_RESIDENT_LIMIT_EXCEEDED,
    )
}

/// 4 KiB pages per MiB.
///
/// The two kernel parameters this check reads are in different units:
/// `amdgpu.gttsize` counts MiB and `ttm.pages_limit` counts 4 KiB pages. A
/// consistent pair therefore satisfies
/// `pages_limit >= gttsize_mib * TTM_PAGES_PER_MIB`; a smaller `pages_limit`
/// caps the aperture at `pages_limit / TTM_PAGES_PER_MIB` MiB however large
/// `gttsize` is, which is the misconfiguration this entry exists to name.
const TTM_PAGES_PER_MIB: u64 = 256;

/// The share of usable RAM the recommended `amdgpu.gttsize` takes.
///
/// Three quarters, and both halves of the reason have to hold.
///
/// It has to stay under the kernel's own ceiling on host memory the KFD will
/// hand out. `amdgpu_amdkfd_gpuvm_init_mem_limits` in
/// `drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c` sets `max_system_mem_limit`
/// to `RAM - RAM/64 - 1.5 GiB` on every host this share is ever applied to, and
/// a reservation refused against that limit is what prints the
/// `SVM mapping failed` line this check reads. (The driver has a second branch
/// for very small hosts -- see [`kernel_host_memory_ceiling_gib`] -- but it is
/// reached only below about 3.05 GiB of RAM, far under the floor this share is
/// gated by, so the simple form is the one that governs here.) Three quarters is
/// below `RAM - RAM/64 - 1.5 GiB` whenever RAM is at least 6.4 GiB, which is why
/// [`MIN_RAM_GIB_FOR_RECOMMENDATION`] exists and sits above that break-even.
/// `the_recommended_pair_stays_under_the_kernels_own_memory_limit` holds that
/// arithmetic.
///
/// The `RAM` in that formula is `si_meminfo`'s `totalram`, which is what
/// `/proc/meminfo` prints as `MemTotal` and what
/// [`Examination::system_ram_gib`](crate::examine::Examination::system_ram_gib)
/// carries. The share is therefore taken from the same quantity the kernel
/// measures its own limit against, rather than from the RAM on the board.
///
/// The quarter it leaves is the operating system's: the page cache the weights
/// are read through, the host-side copy the loader makes, and everything else
/// running. A larger share is a defensible choice on a box that does nothing
/// else, which is why this entry prints the figure instead of applying it.
const RECOMMENDED_GTT_SHARE_OF_RAM: f64 = 0.75;

/// The least usable RAM, in GiB, this entry will size a pair against.
///
/// Below this it recommends nothing at all, because three quarters would be
/// advice that cannot work. The kernel's ceiling is `RAM - RAM/64 - 1.5 GiB`,
/// which three quarters of RAM only clears from about 6.4 GiB upwards; on a
/// 4 GiB board the ceiling is roughly 2.4 GiB while three quarters is 3 GiB, so
/// the "fix" would name an aperture above the limit whose refusal prints the
/// very `SVM mapping failed` line that brought the user here.
///
/// The break-even is exactly 6.4 GiB (`0.75 R = R - R/64 - 1.5`), and the floor
/// is 8, so the two reasons for refusing differ and should not be conflated.
/// Below 6.4 the refusal is forced: the share is arithmetically above the
/// ceiling. Between 6.4 and 8 it is a judgement -- the headroom there is a
/// fraction of a GiB, against a ceiling the kernel recomputes from whatever the
/// carve-out and everything else running leave, so a figure that close would be
/// advice to reboot into the same failure. Eight is also the first round number
/// clear of the break-even, and no APU worth tuning an aperture on ships with
/// less.
///
/// The floor is on usable RAM, so a board with 8 GiB installed and a carve-out
/// already taken off it can fall below the line -- correctly, since the
/// carve-out really has left less to hand out.
/// `a_host_too_small_to_tune_is_told_so_rather_than_given_a_figure` drives
/// both bands.
const MIN_RAM_GIB_FOR_RECOMMENDATION: f64 = 8.0;

/// The usable RAM, in GiB, at which three quarters exactly meets the kernel's
/// own `RAM - RAM/64 - 1.5 GiB` ceiling.
///
/// Derived rather than written down, so it cannot drift from
/// [`RECOMMENDED_GTT_SHARE_OF_RAM`]: solving
/// `share * R = R - R/64 - KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB` for `R` gives
/// `1.5 / (1 - 1/64 - 0.75)`, which is 6.4 at the current share.
///
/// This is the line the two reasons for recommending nothing fall either side
/// of, and the summary says which one applies. Below it the refusal is forced
/// arithmetic; between it and [`MIN_RAM_GIB_FOR_RECOMMENDATION`] a figure
/// would fit but only by a fraction of a GiB, so declining is a margin
/// judgement. Stating the forced reason across the whole band would be false
/// of the upper part of it.
///
/// The subtraction branch is the right one to solve against, and only
/// coincidentally so: at 6.4 GiB the kernel really is on it
/// ([`kernel_host_memory_ceiling_gib`] halves only below about 3.05 GiB), and
/// the halving branch lies wholly below this line anyway -- half of
/// `RAM - RAM/64` is `0.492 * RAM`, which never reaches the three-quarter
/// share. So the break-even is where this says it is however small the host.
const RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING: f64 = KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB
    / (1.0 - KERNEL_MEM_LIMIT_RAM_FRACTION_RESERVED - RECOMMENDED_GTT_SHARE_OF_RAM);

/// The fixed part of the kernel's host-memory ceiling, in GiB.
///
/// `AMDGPU_RESERVE_MEM_LIMIT` in `amdgpu_amdkfd_gpuvm.c`, which is
/// `3UL << 29`: 1.5 GiB. See [`kernel_host_memory_ceiling_gib`] for the two
/// branches it takes part in -- it is **not** simply subtracted on every host.
const KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB: f64 = 1.5;

/// The RAM-proportional part of that same ceiling: the `mem >> 6` term.
const KERNEL_MEM_LIMIT_RAM_FRACTION_RESERVED: f64 = 1.0 / 64.0;

/// The host memory the kernel will hand out to the KFD, in GiB, on a host with
/// `ram_gib` of usable RAM.
///
/// `amdgpu_amdkfd_gpuvm_init_mem_limits` is **two-branched**, and modelling only
/// the second branch is a bug this function exists to have fixed:
///
/// ```c
/// kfd_mem_limit.max_system_mem_limit = mem - (mem >> 6);
/// if (kfd_mem_limit.max_system_mem_limit < 2 * AMDGPU_RESERVE_MEM_LIMIT)
///         kfd_mem_limit.max_system_mem_limit >>= 1;
/// else
///         kfd_mem_limit.max_system_mem_limit -= AMDGPU_RESERVE_MEM_LIMIT;
/// ```
///
/// So the fixed 1.5 GiB reserve is only taken off once `RAM - RAM/64` has
/// reached 3 GiB -- about 3.05 GiB of RAM. Below that the kernel halves instead,
/// because subtracting a flat 1.5 GiB from a small host would leave almost
/// nothing. A flat `RAM - RAM/64 - 1.5` understated the ceiling by roughly half
/// exactly there: a 2 GiB board was told 0.5 GiB where the kernel in fact allows
/// about 1.0, in a sentence that cites the kernel function by name.
///
/// This changes no verdict. The halving band lies entirely below
/// [`RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING`] either way -- half of
/// `RAM - RAM/64` is `0.492 * RAM`, still under the three-quarter share -- so
/// which of the two refusal reasons applies is unaffected. What it changes is
/// the GiB figure the refusal prints, which is the only thing a user can check.
fn kernel_host_memory_ceiling_gib(ram_gib: f64) -> f64 {
    // `RAM - RAM/64`, written as a fused multiply-add because clippy's
    // `suboptimal_flops` asks for one.
    let after_fraction = ram_gib.mul_add(-KERNEL_MEM_LIMIT_RAM_FRACTION_RESERVED, ram_gib);
    if after_fraction < 2.0 * KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB {
        after_fraction / 2.0
    } else {
        after_fraction - KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB
    }
}

/// How [`kernel_host_memory_ceiling_gib`] arrived at its figure on this host,
/// as a phrase the refusal sentence can name the rule by.
///
/// The sentence quotes the arithmetic so a user can check the GiB figure
/// against their own `free -g`. Quoting the subtraction branch on a host the
/// kernel halves for would make the quoted rule and the quoted figure
/// disagree with each other, which is worse than quoting neither.
fn kernel_ceiling_rule(ram_gib: f64) -> &'static str {
    if ram_gib.mul_add(-KERNEL_MEM_LIMIT_RAM_FRACTION_RESERVED, ram_gib)
        < 2.0 * KERNEL_MEM_LIMIT_FIXED_RESERVE_GIB
    {
        "half of (RAM - RAM/64), which the kernel uses when RAM - RAM/64 is under 3 GiB"
    } else {
        "RAM - RAM/64 - 1.5 GiB"
    }
}

/// The pair to recommend on a host with `ram_gib` of usable memory, as
/// `(gttsize_mib, pages_limit)`.
///
/// Consistent by construction: the page limit is derived from the MiB figure
/// through [`TTM_PAGES_PER_MIB`], so the advice can never reproduce the
/// inconsistency it is given to fix. `None` when the figure is not a usable
/// measurement, or when the host has too little memory for the share to be
/// safe advice -- see [`MIN_RAM_GIB_FOR_RECOMMENDATION`]. Returning `None`
/// rather than a clamped figure is deliberate: the honest answer on such a host
/// is that no aperture setting will help, not a smaller one that still might
/// not.
fn recommended_limits(ram_gib: f64) -> Option<(u64, u64)> {
    // `is_finite` carries NaN and both infinities, so the comparison only has
    // to decide the ordinary case. A negative or zero reading is below the
    // floor and so is rejected by the same test.
    if !ram_gib.is_finite() || ram_gib < MIN_RAM_GIB_FOR_RECOMMENDATION {
        return None;
    }
    // Whole GiB, rounded down, so the printed command line is one a user can
    // read back against `free -g`.
    let gib = (ram_gib * RECOMMENDED_GTT_SHARE_OF_RAM).floor() as u64;
    let mib = gib.checked_mul(1024)?;
    let pages = mib.checked_mul(TTM_PAGES_PER_MIB)?;
    (mib > 0).then_some((mib, pages))
}

/// Why no aperture is recommended for a host with `ram_gib` of usable RAM,
/// as a sentence without its full stop.
///
/// Two reasons, not one, because
/// [`MIN_RAM_GIB_FOR_RECOMMENDATION`] sits above
/// [`RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING`] and the gap between them is
/// deliberate -- the constants' own doc comments say so. Below the break-even
/// the refusal is forced: three quarters of this host's RAM really is more
/// than the kernel will hand out, and naming a figure would be naming one the
/// kernel refuses. Between the break-even and the floor it would fit, by a
/// fraction of a GiB, against a ceiling the kernel recomputes from whatever is
/// left after the carve-out and everything else running -- so declining is a
/// margin judgement and is stated as one. A 7 GiB host told the forced-
/// arithmetic reason is simply being told something untrue about itself: its
/// ceiling is 5.39 GiB and the share would be 5.
///
/// Only called with a reading that is finite and strictly positive and below
/// [`MIN_RAM_GIB_FOR_RECOMMENDATION`]; the caller has already decided there is
/// nothing to recommend, and `check_25_apu_unified_memory`'s match arm enforces
/// the positivity this relies on rather than merely assuming it. It has to:
/// `Examination` is deserialized as well as probed, so a `system_ram_gib` of
/// `0.0` reaches this check from a replayed or hand-written document even on a
/// host whose own `/proc/meminfo` could never produce one -- and this function
/// would then quote a kernel ceiling derived from no memory at all. No figure
/// is named for it: the one that would appear depends on which ceiling model is
/// in force, and goes stale when that moves.
fn no_recommendation_reason(ram_gib: f64) -> String {
    let kernel_ceiling_gib = kernel_host_memory_ceiling_gib(ram_gib);
    let rule = kernel_ceiling_rule(ram_gib);
    let share_gib = ram_gib * RECOMMENDED_GTT_SHARE_OF_RAM;
    if ram_gib < RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING {
        format!(
            "The kernel caps the host memory it will hand out at about {rule}, \
             which on this host is about {kernel_ceiling_gib:.1} GiB, while the three-quarter \
             share this entry would otherwise name comes to {share_gib:.1} GiB. There is no \
             arithmetic here that works: any aperture worth setting would sit above that cap and \
             be refused anyway -- that refusal being the SVM failure this entry reports"
        )
    } else {
        format!(
            "The kernel caps the host memory it will hand out at about {rule}, \
             which on this host is about {kernel_ceiling_gib:.1} GiB. The share this entry would \
             name, {share_gib:.1} GiB, does fit under that -- but only by \
             {:.1} GiB, and the kernel recomputes the cap from whatever the BIOS carve-out and \
             everything else running leave. That is why no figure is offered below \
             {MIN_RAM_GIB_FOR_RECOMMENDATION:.0} GiB even where the arithmetic permits one: a \
             margin that thin is advice to reboot into the same failure",
            kernel_ceiling_gib - share_gib,
        )
    }
}

/// What an `SVM mapping failed` line in the kernel log is worth.
///
/// Alone enough to clear [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH),
/// for the reason the paste table `KEYWORDS_APU_UNIFIED_MEMORY` gives the same
/// phrase the same 50: nothing else in the kernel prints it, and the one path
/// that does is a host-memory reservation refused against the ceiling this
/// entry is about.
const SVM_MAPPING_FAILED_LOG_SCORE: i32 = 50;

/// What an `already allocated by SVM` line in the kernel log is worth.
///
/// Deliberately below [`SVM_MAPPING_FAILED_LOG_SCORE`], and below
/// [`MIN_SCORE_FOR_MATCH`](super::MIN_SCORE_FOR_MATCH), matching the 30 the
/// paste table gives the identical phrase when a user types it. The line is a
/// `pr_err` from `kfd_ioctl_alloc_memory_of_gpu` reporting an address
/// collision between a registered buffer and an existing SVM range -- a
/// different fault from running out of host memory, and not one the aperture
/// parameters necessarily explain. It is corroboration, so on its own it must
/// not carry the entry to a verdict; something else about this host has to
/// agree first.
///
/// The alternative was to stop keying on the line here at all. That was
/// rejected because the line is real evidence on an APU and the probe already
/// reserves it a place in the kept window: dropping it would mean reading a
/// log that holds a genuine amdkfd complaint and reporting nothing. Scoring it
/// correctly keeps the evidence and removes the false verdict.
const SVM_ALREADY_ALLOCATED_LOG_SCORE: i32 = 30;

/// The recent kernel log's verdict on SVM, as a score and an evidence line.
///
/// The two amdkfd SVM lines are told apart rather than summed into one "SVM
/// failure": they come from different files at different levels and mean
/// different things, so they get different weights and different wording. The
/// causal sentence -- "a reservation was refused against this host's memory
/// ceiling" -- is true only of `SVM mapping failed` and is said only there.
///
/// Every answer is stated, and none of them is "this machine has never failed".
/// The probe reads the last [`DMESG_LINES_SCANNED`](crate::examine::DMESG_LINES_SCANNED)
/// lines of the kernel log and keeps at most
/// [`DMESG_HITS_KEPT`](crate::examine::DMESG_HITS_KEPT) amdgpu matches out of
/// them, so a failure from an earlier run is simply not in the evidence this
/// check can see. Saying so is the difference between "it did not happen" and
/// "it is not in the window that was read".
///
/// The third answer is that there was no window: `probe_dmesg_amdgpu` sets
/// `Examination::kernel_log_unreadable` when neither reader would answer, and a
/// host whose log nobody could open must not be told what a scan of it found.
/// That one scores nothing, like the clean log, and differs only in what it
/// says -- which is the point, because the claim being corrected is a claim
/// about what was looked at. The flag is read rather than `probe_failures`
/// searched, so that recording it never re-grades `status` on the hosts this
/// check does not speak for.
fn svm_evidence(e: &Examination) -> (i32, String) {
    // The same classifier the probe reserves a bucket of the window for, so a
    // line kept because it is an SVM line is a line this reader recognises --
    // and is sorted into the same two kinds the probe knows about, rather than
    // re-matched here against a second copy of the phrases.
    //
    // Kind first, position second. A log holding both must report the refusal:
    // a collision can be a downstream symptom of a pool that is already full,
    // never the other way round, so going by position alone would sometimes
    // drop a real cause to corroboration. Within one kind the **newest** line
    // is quoted -- the window is oldest-to-newest, so each match overwrites the
    // last -- because the sentence invites the reader to go and find this line
    // in their own log, and the run they just made is the one they mean.
    let kinds = e
        .dmesg_amdgpu_tail
        .iter()
        .filter_map(|line| crate::examine::svm_log_kind(line).map(|kind| (kind, line)));
    let mut collision = None;
    let mut hit = None;
    for (kind, line) in kinds {
        match kind {
            crate::examine::SvmLogKind::MappingFailed => hit = Some((kind, line)),
            crate::examine::SvmLogKind::AlreadyAllocated => collision = Some((kind, line)),
        }
    }
    match hit.or(collision) {
        Some((crate::examine::SvmLogKind::MappingFailed, line)) => (
            SVM_MAPPING_FAILED_LOG_SCORE,
            format!(
                "the kernel log reports an SVM mapping failure, so a reservation was refused \
                 against this host's memory ceiling: {line}. That ceiling is worked out from the \
                 RAM the kernel reports as usable rather than from amdgpu.gttsize, so this line \
                 does not on its own show that the aperture parameters caused it: a model loaded \
                 by mmap, another process holding KFD memory, or an oversized BIOS carve-out are \
                 refused the same way"
            ),
        ),
        Some((crate::examine::SvmLogKind::AlreadyAllocated, line)) => (
            SVM_ALREADY_ALLOCATED_LOG_SCORE,
            format!(
                "the kernel log reports an address collision with an existing SVM range, not a \
                 refused reservation: {line}. This is a different fault from running out of host \
                 memory -- the driver found the address the application asked to register already \
                 covered by an SVM range -- so it does not show that the aperture is too small, \
                 and it is weighted here as corroboration rather than as a cause. A full pool can \
                 produce it indirectly, which is why it is reported at all; look for an \
                 `SVM mapping failed` line as well before treating the aperture as the problem"
            ),
        ),
        // Nothing matched. Which of the two reasons for that it was decides the
        // sentence: a log that was read and held no failure is evidence, while a
        // log that could not be read at all is the absence of evidence. Both
        // score nothing, so this changes no verdict -- it changes what the user
        // is told was looked at, which is the whole of this entry's claim about
        // absence. `kernel.dmesg_restrict=1` is the Debian/Ubuntu/Fedora
        // default, so the unreadable case is the common one for an unprivileged
        // run, not an edge.
        None if e.kernel_log_unreadable => (
            0,
            format!(
                "the recent kernel log could not be read, so whether this machine has reported an \
                 SVM mapping failure is not known: {}",
                crate::examine::KERNEL_LOG_UNREADABLE
            ),
        ),
        None => (
            0,
            format!(
                "no SVM mapping failure in the recent kernel log (the last {} lines, of which at \
                 most {} amdgpu matches are kept), so an older one would not be seen here",
                crate::examine::DMESG_LINES_SCANNED,
                crate::examine::DMESG_HITS_KEPT,
            ),
        ),
    }
}

pub(super) fn check_25_apu_unified_memory(e: &Examination, symptom: &str) -> Diagnosis {
    const TITLE: &str = "Unified memory GTT/TTM limits on an integrated GPU";

    let gttsize = e.amdgpu_gttsize_mib;
    let pages_limit = e.ttm_pages_limit;
    // Every conclusion this entry reaches is about the pool an integrated GPU
    // shares with the operating system, and its plan rewrites the two kernel
    // parameters that size that pool. A discrete card allocates from its own
    // VRAM, so the same parameters on such a host -- set for a different
    // machine, or left on the cmdline after the APU they were meant for -- say
    // nothing about it, and an SVM reservation that failed there failed for
    // another reason.
    //
    // Gated once, for the whole entry, rather than per arm: only the
    // `(None, None)` arm below used to ask, so a discrete host that merely
    // carried `amdgpu.gttsize` or `ttm.pages_limit` scored and was handed a
    // full integrated-GPU plan. `a_discrete_host_carrying_the_parameters_is_not_given_an_apu_plan`
    // drives each of the other three arms on such a host.
    if !e.has_apu {
        return zero(APU_UNIFIED_MEMORY_FIX_ID, TITLE);
    }

    let mut score = 0;
    let mut evidence = Vec::new();

    let (svm_score, svm_line) = svm_evidence(e);
    score += svm_score;
    evidence.push(svm_line);

    // `has_apu` and `has_discrete_amd` are independent scans, not a choice
    // between two kinds of host: a machine can pair an integrated GPU with a
    // discrete card and set both, as `examine/linux_gpus.rs`'s own doc comment
    // warns. Everything this entry reads is host-wide -- the two kernel
    // parameters come off `/proc/cmdline`, and `dmesg_amdgpu_tail` is a grep of
    // the kernel log with no device attributed to any line -- so on such a host
    // the evidence cannot say which GPU the complaint came from.
    //
    // Said rather than suppressed. Gating the entry off entirely on
    // `has_discrete_amd` would silence it on every mixed machine, including the
    // ones where the APU's aperture really is the problem; and the remedy would
    // still have been the right one, because `amdgpu.gttsize` and
    // `ttm.pages_limit` are module parameters that size one host-wide pool
    // rather than per-device settings. What is genuinely unsafe is letting the
    // report *read* as a verdict about the integrated GPU when the host has
    // another AMD GPU that could have produced the same line, so the ambiguity
    // is disclosed where the user reads the evidence.
    if e.has_discrete_amd {
        evidence.push(
            "this machine has a discrete AMD GPU as well as an integrated one, and nothing read \
             here is attributed to a device: the two kernel parameters are host-wide, and the \
             kernel log is matched by text. So a failure above may have come from the discrete \
             card, which allocates from its own VRAM and is not sized by these parameters -- \
             check which GPU the workload was running on before acting on this"
                .to_owned(),
        );
    }

    match (gttsize, pages_limit) {
        (Some(mib), Some(pages)) => {
            let needed = mib.saturating_mul(TTM_PAGES_PER_MIB);
            if pages < needed {
                score += 50;
                evidence.push(format!(
                    "amdgpu.gttsize={mib} (MiB) asks for {needed} pages of 4 KiB, but \
                     ttm.pages_limit={pages} allows only {} MiB: the page limit is the one that \
                     decides, so the aperture is capped at {} MiB whatever gttsize says",
                    pages / TTM_PAGES_PER_MIB,
                    pages / TTM_PAGES_PER_MIB,
                ));
            } else {
                // Scores nothing, and says why rather than leaving the silence
                // to be read as approval.
                //
                // This arm compares the two parameters against each other and
                // nothing else. A consistent pair that is simply too small --
                // `gttsize=2048` with a page limit that covers it, on a host
                // with 128 GiB -- is a real cause of a model failing to load,
                // and this check does not detect it. Scoring it would mean
                // picking a threshold below which an aperture is "too small",
                // and there is no honest one: a deliberately conservative
                // aperture on a shared machine looks identical to a mistaken
                // one, so the entry would fire on correctly configured hosts
                // whose owners chose the figure. What it can do is say which
                // question it answered, so a user who reads "they agree" does
                // not take it for "the size is right".
                //
                // The size is not unexamined elsewhere: when something did
                // fail -- an SVM line in the log, or the user's own symptom --
                // this entry scores on that and prints the pair it would
                // recommend for this host's memory, which is where a too-small
                // aperture becomes visible as a comparison.
                evidence.push(format!(
                    "amdgpu.gttsize={mib} (MiB) and ttm.pages_limit={pages} agree: the page limit \
                     covers the aperture. This compares the two parameters with each other only, \
                     and does not judge whether {} GiB is enough for the model being loaded -- a \
                     consistent pair that is simply too small is not something this check reports",
                    mib / 1024,
                ));
            }
        }
        (Some(mib), None) => {
            score += 25;
            // Whichever of the two figures is smaller governs, as the
            // `(Some, Some)` arm above states outright. So "TTM's default
            // decides instead" is only true when that default is below the
            // aperture asked for: a conservative `gttsize` under half of RAM
            // governs itself, and naming TTM there would send the user to
            // change the wrong thing. Stated as the bound it is.
            evidence.push(format!(
                "amdgpu.gttsize={mib} (MiB) is set but ttm.pages_limit is not, so TTM's default \
                 of about half of the RAM the kernel reports as usable applies as well, and the \
                 smaller of the two is what the aperture ends up being"
            ));
        }
        (None, Some(pages)) => {
            score += 25;
            evidence.push(format!(
                "ttm.pages_limit={pages} is set but amdgpu.gttsize is not, so the aperture is \
                 whatever amdgpu defaults to and the page limit allows at most {} MiB",
                pages / TTM_PAGES_PER_MIB,
            ));
        }
        // No `if e.has_apu` guard: the entry returned above unless this host
        // has one.
        (None, None) => {
            score += 15;
            evidence.push(
                "this machine has an integrated GPU and caps its aperture with neither \
                 amdgpu.gttsize nor ttm.pages_limit, so the memory it may be given is whatever \
                 the driver defaults and the BIOS carve-out leave it"
                    .to_owned(),
            );
        }
    }

    // Both figures come from `/proc/cmdline`: the boot-time request. Neither
    // drifts after boot, and an earlier version of this comment was wrong to
    // say the page limit could. Both are consumed once at init --
    // `amdgpu_ttm_init` sizes the aperture, and
    // `amdgpu_amdkfd_gpuvm_init_mem_limits` copies
    // `max_ttm_mem_limit = ttm_tt_pages_limit() << PAGE_SHIFT`. The sysfs file
    // is mode 0644, but its only live reader is `ttm_tt_populate`'s loop, a
    // soft swap-out threshold that `break`s when `ttm_global_swapout` finds
    // nothing to swap. A write there moves neither number, so a cmdline pair
    // cannot have been "corrected" or "narrowed" live. The refusal this entry
    // reports never touches that cap anyway: `svm_range_new` reserves
    // `USERPTR`, for which `amdgpu_amdkfd_reserve_mem_limit` sets only
    // `system_mem_needed` against the RAM-derived `max_system_mem_limit`.
    //
    // What the reading does miss is a parameter set as a module option in
    // `/etc/modprobe.d/`: in force from module load, never on `/proc/cmdline`.
    // That is exactly the host the `(None, None)` and single-parameter arms
    // above call "not set", so the caveat is unconditional -- the arm reporting
    // nothing set is the one that most needs it. Both sysfs spellings are named
    // because the module has two, as the cmdline parameter does: in-tree `ttm`
    // and out-of-tree `amdttm`, confirmed on a gfx942 host. Reading sysfs as
    // the primary source would give the value in force whichever way it was set
    // -- the better source, not a hazard -- but needs a second reading carried
    // for both parameters; until then this says which reading it is.
    evidence.push(
        "these figures are read from /proc/cmdline, the command line this kernel booted with: \
         either parameter can instead be set as a module option in /etc/modprobe.d/ (options \
         ttm pages_limit=..., options amdgpu gttsize=...), in force from module load and never \
         shown there, so one reported here as not set may still be in force -- \
         /sys/module/ttm/parameters/pages_limit (or /sys/module/amdttm/parameters/ with the \
         out-of-tree driver) and /sys/module/amdgpu/parameters/gttsize show what is in force"
            .to_owned(),
    );

    // The two bare parameter-name keywords are scored only once the paste has
    // named a refused reservation; see `apu_unified_memory_anchor_pattern`.
    // Dropping them from 25 to 20 covered only the consistent-pair host, whose
    // structural score is 0. Every other host carries a non-zero one into this
    // line -- 15 for an untouched APU, 25 for a single parameter -- and 40
    // points of parameter names took each of those over the threshold on a
    // machine with nothing wrong. The gate selects a subset of the table
    // rather than refusing to score, so the weaker failure lines still surface
    // as the sub-threshold evidence they are.
    let anchored = symptom_matches(symptom, &apu_unified_memory_anchor_pattern());
    let (kw_score, kw_ev) = keyword_score(symptom, apu_unified_memory_keywords(anchored));
    score += kw_score;
    evidence.extend(kw_ev);

    if score <= 0 {
        return zero(APU_UNIFIED_MEMORY_FIX_ID, TITLE);
    }

    let recommended = e.system_ram_gib.and_then(recommended_limits);

    // Three outcomes, not two. A host whose RAM is readable but too small for
    // the share to be safe advice must not be handed the "could not be read"
    // text, which would be false, nor a figure above the kernel's own ceiling.
    //
    // The third outcome edits nothing, so it owns its whole plan rather than
    // sharing the GRUB tail: a plan that says no aperture is worth setting and
    // then walks the user through setting one, asking for sudo and a reboot on
    // the way, would contradict its own summary.
    let (summary, commands, edits_grub) = match (recommended, e.system_ram_gib) {
        // Guarded on `is_finite` **and** on being strictly positive: a reading
        // that is not a measurement is not "a host too small to tune", and
        // printing `NaN GiB of usable RAM` would be worse than the unknown-RAM
        // plan below, which is what such a reading honestly deserves. Zero and
        // negative belong there for the same reason and were missed: they are
        // not measurements either, and `no_recommendation_reason` ran on them
        // and quoted a kernel host-memory cap derived from no memory at all.
        // No figure is named for it: see `no_recommendation_reason`.
        // `detect_system_ram_gib` now refuses to report one, as its own Windows
        // branch always has, but `Examination` is deserialized as well as
        // probed -- a replayed or hand-written document still reaches here --
        // so the guard is applied at both ends rather than at the probe only.
        //
        // Bounded above as well, and for the same reason the lower bound
        // exists. `recommended_limits` returns `None` for two different
        // reasons: the host is below the floor, or its `checked_mul` chain
        // overflowed because the reading was astronomical (an `f64` large
        // enough that the `as u64` cast saturates). `None` cannot tell them
        // apart, so without this bound an absurd reading reached
        // `no_recommendation_reason`, whose own doc says it is called only
        // below the floor, and the user was told their enormous machine is too
        // small -- the mirror image of the negative-RAM defect above, missed
        // when that one was fixed. Matching the documented precondition
        // exactly sends it to the unknown-RAM plan instead, which is what a
        // reading that is not a measurement deserves.
        (None, Some(ram_gib))
            if ram_gib.is_finite() && ram_gib > 0.0 && ram_gib < MIN_RAM_GIB_FOR_RECOMMENDATION =>
        {
            (
                format!(
                    // One decimal, not none. `{:.0}` rounds, so a board with 8 GiB
                    // fitted that reports 7.6 GiB usable after the firmware
                    // carve-out was told it "reports only 8 GiB" -- a figure that
                    // is both wrong and, read against the 8 GiB floor named in the
                    // same breath, self-contradictory.
                    "This host reports only {ram_gib:.1} GiB of usable RAM, and no amdgpu.gttsize is \
                 recommended for it. {}. Raising the aperture is \
                 therefore not the fix here: run a smaller or more heavily quantised model, or \
                 use a machine with more memory. The figure above is what the kernel reports as \
                 usable, which is already net of the BIOS carve-out, so lowering the carve-out \
                 in firmware gives some of it back.",
                    // Which of the two reasons applies is a property of the host,
                    // not of the floor: the forced-arithmetic reason is only true
                    // below the break-even, and claiming it across the whole band
                    // under the floor misstates why a 7 GiB host is declined.
                    no_recommendation_reason(ram_gib),
                ),
                vec![
                    "# Inspect the current cmdline:".to_owned(),
                    "cat /proc/cmdline".to_owned(),
                    "# Confirm the memory this host actually has to hand out:".to_owned(),
                    "free -g".to_owned(),
                    "# No amdgpu.gttsize or ttm.pages_limit figure is recommended on this"
                        .to_owned(),
                    "# host, so there is nothing to edit here. See the summary.".to_owned(),
                ],
                false,
            )
        }
        (recommended, _) => {
            let mut commands = vec![
                "# Inspect the current cmdline:".to_owned(),
                "cat /proc/cmdline".to_owned(),
                "# Edit /etc/default/grub and put BOTH parameters on".to_owned(),
                "# GRUB_CMDLINE_LINUX_DEFAULT; ttm.pages_limit counts 4 KiB pages, so it"
                    .to_owned(),
                format!(
                    "# must be at least {TTM_PAGES_PER_MIB} x the MiB figure in amdgpu.gttsize:"
                ),
            ];
            let summary = if let Some((mib, pages)) = recommended {
                commands.push(format!(
                    "#   amdgpu.gttsize={mib} ttm.pages_limit={pages}   # {} GiB",
                    mib / 1024
                ));
                format!(
                    "Give the integrated GPU a {} GiB aperture by setting amdgpu.gttsize={mib} \
                     together with ttm.pages_limit={pages}. Leave the BIOS carve-out alone \
                     unless the notes below say otherwise. This means editing GRUB and \
                     rebooting.",
                    mib / 1024
                )
            } else {
                commands.push("#   amdgpu.gttsize=<MiB> ttm.pages_limit=<MiB x 256>".to_owned());
                commands.push(
                    "# Usable RAM could not be read here, so size the pair yourself:".to_owned(),
                );
                commands.push("free -g".to_owned());
                "Set amdgpu.gttsize and ttm.pages_limit as a consistent pair sized to the RAM \
                 the kernel reports as usable (MemTotal, which is already net of the BIOS \
                 carve-out). Leave the carve-out alone unless the notes below say otherwise. \
                 This means editing GRUB and rebooting."
                    .to_owned()
            };
            commands.extend([
                "sudo $EDITOR /etc/default/grub".to_owned(),
                "sudo update-grub                # Debian/Ubuntu".to_owned(),
                "sudo grub2-mkconfig -o /boot/grub2/grub.cfg   # Fedora/RHEL".to_owned(),
                "# Reboot for the change to take effect, then retry the model load.".to_owned(),
            ]);
            (summary, commands, true)
        }
    };

    // `verify` and `notes` belong to the GRUB edit as much as `needs_sudo`
    // does, so the branch that makes no edit does not inherit them. Built once
    // below the match, the no-edit plan said "there is nothing to edit here"
    // and then carried "the GTT aperture the commands above set ... is the
    // figure to raise" (there is no such figure), "if the failure persists
    // after this change" (no change was made), and a verify step grepping
    // `/proc/cmdline` for exactly the two parameters it had just told the user
    // not to set. fix-4 is the precedent for an empty `verify` on a plan with
    // nothing to check.
    let (verify, notes) = if edits_grub {
        (
            // Reads the parameters back off the live command line rather than
            // reporting that the editor exited: the only thing that proves the
            // change took is the kernel having been booted with it.
            //
            // Two greps joined by `&&`, not one `grep -o` with `\|`: the
            // alternation exits 0 when EITHER parameter is present, so a user
            // whose GRUB edit landed only one of them -- a typo, or a distro
            // dropping a token -- was shown a check that passed. The plan
            // tells them to set both, and `(Some, None)` / `(None, Some)` are
            // conditions this very entry reports, so the verify has to mean
            // both. `&&` is this project's convention for a multi-condition
            // verify (`RENDER_GROUP_VERIFY`, fix-12).
            //
            // One constant, not a second copy: `fix-25` is print-only, so the
            // automated "the two plans agree" gate skips it, and a fix applied
            // to one copy only would pass the whole suite.
            crate::fix::APU_UNIFIED_MEMORY_VERIFY.to_owned(),
            // One list, not a second copy. These three notes carry no figure
            // sized to this host, so there is no reason for the catalog recipe
            // and this plan to word them differently -- and while they were two
            // literals, nothing in the suite would have caught a correction
            // that reached only one of them. See `APU_UNIFIED_MEMORY_NOTES`.
            crate::fix::APU_UNIFIED_MEMORY_NOTES
                .iter()
                .map(|note| (*note).to_owned())
                .collect(),
        )
    } else {
        (
            // Nothing was changed, so there is nothing to read back. An empty
            // `verify` is rendered as absent rather than as a blank step.
            String::new(),
            vec![
                "The BIOS carve-out is a firmware setting, not a command: in the UEFI setup look \
                 for UMA Frame Buffer Size, Dedicated Graphics Memory or GART size. It is taken \
                 from the operating system's RAM for as long as the machine is on, and the \
                 host-memory ceiling an SVM reservation is checked against is worked out from the \
                 RAM that is left. On a host with this little memory that makes it the one \
                 setting worth touching: lowering it to the smallest value the board will boot \
                 and drive the display with, commonly 512 MiB, returns the difference to the \
                 ceiling. The carve-out is what the GPU reports as its own VRAM."
                    .to_owned(),
                "An SVM mapping failure in the kernel log is a reservation refused against the \
                 host-memory ceiling, which the kernel works out from MemTotal -- the RAM it \
                 reports as usable, already net of the BIOS carve-out -- and not from the RAM \
                 installed on the board. No aperture figure moves that ceiling, which is why none \
                 is offered here; what is left to look at is what else draws on host memory: a \
                 model loaded by mmap, another process still holding KFD memory, or a BIOS \
                 carve-out large enough to shrink the RAM the ceiling is derived from."
                    .to_owned(),
            ],
        )
    };

    let fix = Fix {
        summary,
        commands,
        // Both are properties of the GRUB edit, so neither is claimed by the
        // plan that makes no edit.
        needs_sudo: edits_grub,
        needs_reboot: edits_grub,
        fix_id: APU_UNIFIED_MEMORY_FIX_ID.to_owned(),
        verify,
        notes,
        ..Fix::default()
    };
    finalize(APU_UNIFIED_MEMORY_FIX_ID, TITLE, score, evidence, fix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnose::test_support::linux_base;
    #[cfg(unix)]
    use crate::diagnose::test_support::{run_in_sh, stub_bin_dir};
    use crate::diagnose::{HIGH_CONFIDENCE, MIN_SCORE_FOR_MATCH, diagnose, render_report_text};
    use crate::examine::{Device, Gpu};

    #[test]
    fn every_amdgpu_missing_phrase_is_in_the_evidence_the_checks_produce() {
        let mut e = linux_base();
        e.rocm_version = "7.1.0".to_owned();
        e.amdgpu_loaded = Some(false);
        e.secure_boot = "enabled".to_owned();
        let lines: Vec<String> = [
            check_3_rocm_kernel_unsupported(&e, ""),
            check_5_amdgpu_blacklisted(&e, ""),
        ]
        .into_iter()
        .flat_map(|d| d.evidence)
        .collect();
        for phrase in AMDGPU_MISSING_EVIDENCE {
            assert!(
                lines.iter().any(|l| l.contains(phrase)),
                "no evidence line contains {phrase:?}: {lines:#?}"
            );
        }
    }

    #[test]
    fn built_in_amdgpu_produces_none_of_the_amdgpu_missing_phrases() {
        let mut e = linux_base();
        e.rocm_version = "7.1.0".to_owned();
        e.amdgpu_loaded = Some(true);
        e.secure_boot = "enabled".to_owned();
        for d in [
            check_3_rocm_kernel_unsupported(&e, ""),
            check_5_amdgpu_blacklisted(&e, ""),
        ] {
            for line in &d.evidence {
                assert!(
                    !AMDGPU_MISSING_EVIDENCE.iter().any(|p| line.contains(p)),
                    "{line}"
                );
            }
        }
    }

    #[test]
    fn render_group_missing_is_diagnosed() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        let report = diagnose(&e, "");
        let top = &report.matched[0];
        assert_eq!(top.id, "fix-4-render-group");
        assert_eq!(top.score, 45); // 35 render + 10 video
        assert!(top.fix.as_ref().unwrap().auto_applicable);
    }

    #[test]
    fn render_group_with_symptom_is_high_confidence() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        let report = diagnose(&e, "RuntimeError: unable to open /dev/kfd");
        let top = &report.matched[0];
        assert_eq!(top.id, "fix-4-render-group");
        assert!(top.score >= HIGH_CONFIDENCE, "score was {}", top.score);
        assert!(report.has_match());
    }

    #[test]
    fn kfd_not_writable_adds_score() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.kfd = Some(Device {
            path: "/dev/kfd".to_owned(),
            exists: true,
            mode: "crw-rw----".to_owned(),
            owner_group: "render".to_owned(),
            user_can_write: Some(false),
            ..Device::default()
        });
        let report = diagnose(&e, "");
        let top = &report.matched[0];
        assert_eq!(top.id, "fix-4-render-group");
        assert_eq!(top.score, 60); // 35 render + 25 kfd
    }

    /// fix-4's verify line is printed by `rocm diagnose` (from this check's
    /// `Fix`) and by `rocm fix fix-4-render-group` (from the recipe). The two
    /// copies drifted once, with only this one listing `/dev/kfd`. Both now read
    /// `crate::fix::RENDER_GROUP_VERIFY`, and this keeps either side from going
    /// back to a literal of its own. The check builds its verify line without
    /// looking at the host, so one host that fires it is enough.
    #[test]
    fn the_render_group_fix_verify_matches_the_catalog_copy() {
        let (catalog_verify, _, _) =
            crate::fix::recipe_verify_notes_and_run_commands("fix-4-render-group")
                .expect("fix-4-render-group is in the recipe catalog");
        let not_in_render = Examination {
            in_render_group: Some(false),
            ..linux_base()
        };
        let fix = check_4_render_group(&not_in_render, "")
            .fix
            .expect("check 4 builds a Fix when the user is not in render");
        assert_eq!(
            fix.verify, catalog_verify,
            "the verify line for fix-4-render-group diverged between `diagnose` and `rocm fix`"
        );
        // The owning group is in the line, as it is in the command the check
        // tells the user to run; `ls -l` prints it for the user to read.
        // `the_render_group_verify_accepts_the_group_that_owns_kfd` runs it.
        assert!(
            catalog_verify.contains("stat -c %G /dev/kfd")
                && catalog_verify.contains("ls -l /dev/kfd"),
            "{catalog_verify}"
        );
    }

    /// fix-4's verify line, run in `/bin/sh` with stand-ins for `groups`,
    /// `stat`, `ls` and `rocminfo`. The check tells the user to join the group
    /// that owns `/dev/kfd`, which need not be `render`, so a member of that
    /// group alone must pass, and a user in none of the groups must fail,
    /// including when `stat` fails or names no group (`UNKNOWN`).
    #[cfg(unix)]
    #[test]
    fn the_render_group_verify_accepts_the_group_that_owns_kfd() {
        fn real(tool: &str) -> String {
            ["/usr/bin", "/bin"]
                .iter()
                .map(|dir| format!("{dir}/{tool}"))
                .find(|path| std::path::Path::new(path).exists())
                .unwrap_or_else(|| panic!("{tool} is installed"))
        }
        let passes = |groups: &str, owner: Option<&str>| {
            let groups = format!("echo '{groups}'");
            let stat = owner.map_or_else(
                || "echo 'stat: cannot stat' >&2; exit 1".to_owned(),
                |owner| format!("echo '{owner}'"),
            );
            let tr = format!("exec {} \"$@\"", real("tr"));
            let grep = format!("exec {} \"$@\"", real("grep"));
            let head = format!("exec {} \"$@\"", real("head"));
            let bin = stub_bin_dir(&[
                ("groups", groups.as_str()),
                ("stat", stat.as_str()),
                ("ls", "echo 'crw-rw---- 1 root kfd 235, 0 /dev/kfd'"),
                ("rocminfo", "echo agent"),
                ("tr", tr.as_str()),
                ("grep", grep.as_str()),
                ("head", head.as_str()),
            ]);
            let (ok, _, _) = run_in_sh(crate::fix::RENDER_GROUP_VERIFY, bin.path(), &[]);
            ok
        };
        assert!(
            passes("user kfd", Some("kfd")),
            "a member of the group that owns /dev/kfd must pass"
        );
        assert!(passes("user render", Some("kfd")), "render still counts");
        assert!(
            !passes("user", Some("kfd")),
            "a user in none of them must fail"
        );
        assert!(
            !passes("user", Some("UNKNOWN")),
            "an owner with no name must not let a user in none of them pass"
        );
        assert!(
            !passes("user", None),
            "a failing stat leaves an empty alternative that must match nothing"
        );
    }

    #[test]
    fn unknown_kfd_group_falls_back_to_render() {
        // `stat -c %G /dev/kfd` prints "UNKNOWN" when the GID has no group
        // name. That value must not leak into the remediation command, which
        // would otherwise suggest `usermod -a -G UNKNOWN,video` -- a group that
        // does not exist. Fall back to the render group instead, and only when
        // the host has one: with no `render` either, there is no group to name
        // and the plan carries no command at all. Exercise both casings so the
        // case-insensitive guard cannot silently regress to an exact-match
        // check while this test stays green.
        let host_has = |groups: &[&str]| Some(groups.iter().map(|g| (*g).to_owned()).collect());
        for sentinel in ["UNKNOWN", "unknown"] {
            let mut e = linux_base();
            e.in_render_group = Some(false);
            e.kfd = Some(Device {
                path: "/dev/kfd".to_owned(),
                exists: true,
                mode: "crw-rw----".to_owned(),
                owner_group: sentinel.to_owned(),
                user_can_write: Some(false),
                ..Device::default()
            });
            e.groups_on_host = host_has(&["render", "video"]);
            let report = diagnose(&e, "");
            let top = &report.matched[0];
            assert_eq!(top.id, "fix-4-render-group");
            let fix = top.fix.as_ref().expect("fix-4 carries a fix");
            assert_eq!(
                fix.commands,
                vec!["sudo usermod -a -G render,video \"$USER\"".to_owned()],
                "{sentinel} group must fall back to render, not leak into the command"
            );
            assert!(
                !fix.summary.to_uppercase().contains("UNKNOWN"),
                "summary must not name the bogus {sentinel} group:\n{}",
                fix.summary
            );

            // The ROCMAI-296 open point: a container whose group database has
            // no `render` group.
            e.groups_on_host = host_has(&["video"]);
            let report = diagnose(&e, "");
            let fix = report.matched[0].fix.as_ref().expect("fix-4 carries a fix");
            assert!(
                fix.commands.iter().all(|c| c.starts_with('#')),
                "{sentinel} with no render group: nothing may be offered to run: {:?}",
                fix.commands
            );
            assert!(
                fix.summary
                    .starts_with("No group to add the current user to:"),
                "{}",
                fix.summary
            );
            // The flags line must not promise a run: `rocm fix fix-4-render-group`
            // exits 3 with the reason here and changes nothing (held by
            // `render_group_with_no_group_to_name_changes_nothing_and_says_why` in fix/runners.rs).
            assert_eq!(fix.class, crate::fix::FixClass::DiagnoseOnly, "{fix:?}");
            assert!(!fix.auto_applicable, "{fix:?}");
            assert!(
                !fix.needs_sudo && !fix.needs_relogin && fix.verify.is_empty(),
                "{fix:?}"
            );
            let text = crate::diagnose::render_report_text(&report, 5);
            assert!(
                !text.contains("rocm fix can run it") && text.contains("will NOT change anything"),
                "{text}"
            );
        }
    }

    /// The examination did not read the host's groups (an older remote CLI):
    /// the diagnosis cannot say no group exists, so it prints the reason and
    /// no command but does not claim `rocm fix` changes nothing -- `rocm fix`
    /// reads the groups live and may run.
    #[test]
    fn unread_host_groups_print_no_command_but_leave_the_fix_runnable() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.groups_on_host = None;
        let report = diagnose(&e, "");
        let fix = report.matched[0].fix.as_ref().expect("fix-4 carries a fix");
        assert_eq!(report.matched[0].id, "fix-4-render-group");
        assert!(fix.commands.iter().all(|c| c.starts_with('#')), "{fix:?}");
        assert!(!fix.unavailable_here && fix.auto_applicable, "{fix:?}");
    }

    /// A `/dev/kfd` node the user can write to, owned by a group the user is
    /// not in.
    fn writable_kfd_host() -> Examination {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        e.kfd = Some(Device {
            path: "/dev/kfd".to_owned(),
            exists: true,
            mode: "crw-rw-rw-".to_owned(),
            owner_user: "root".to_owned(),
            owner_group: "render".to_owned(),
            user_can_read: Some(true),
            user_can_write: Some(true),
        });
        e.groups_on_host = Some(vec!["render".to_owned(), "video".to_owned()]);
        e
    }

    /// ROCMAI-400: the user can already write `/dev/kfd`, so joining a group
    /// is not what stands between them and the GPU, whatever groups they are
    /// in. The entry is not offered at all, nor any `usermod`.
    #[test]
    fn a_writable_kfd_does_not_raise_the_render_group_fix() {
        let e = writable_kfd_host();
        let d = check_4_render_group(&e, "");
        assert_eq!(d.score, 0, "{:?}", d.evidence);
        let report = diagnose(&e, "");
        assert!(
            !report.matched.iter().any(|d| d.id == "fix-4-render-group"),
            "{:?}",
            report
                .matched
                .iter()
                .map(|d| (&d.id, d.score))
                .collect::<Vec<_>>()
        );
        // The device has to be the reason: the same host with a device the
        // user cannot write still raises it.
        let mut locked = writable_kfd_host();
        if let Some(kfd) = locked.kfd.as_mut() {
            kfd.mode = "crw-rw----".to_owned();
            kfd.user_can_write = Some(false);
        }
        assert_eq!(check_4_render_group(&locked, "").score, 70);
    }

    /// The exception to the rule above: an error the user pasted that names a
    /// permission failure on the device. The examination and the error then
    /// disagree, and the entry stays, scored as before.
    #[test]
    fn a_kfd_permission_symptom_still_raises_it_on_a_writable_device() {
        let e = writable_kfd_host();
        let symptom = "RuntimeError: unable to open /dev/kfd";
        let d = check_4_render_group(&e, symptom);
        let (kw_score, _) = keyword_score(symptom, KEYWORDS_KFD_PERMISSION);
        assert!(
            kw_score > 0,
            "the symptom has to name a kfd permission failure"
        );
        assert_eq!(d.score, (35 + 10 + kw_score).min(100));
        let fix = d.fix.expect("fix-4 carries a fix");
        assert_eq!(fix.commands, ["sudo usermod -a -G render,video \"$USER\""]);
    }

    #[test]
    fn fix_11_iommu_rendered_flags_line_is_exact() {
        // Companion to
        // `fix_9_igpu_dgpu_waits_for_an_argument_rather_than_claiming_it_will_act`:
        // that test only pins a fix-id with a single class flag and no
        // sudo/reboot/relogin flags set, which an exact-match assertion can't
        // distinguish from a render path that drops the comma-joining or
        // misorders multiple flags. fix-11-iommu carries sudo+reboot+manual, so
        // this pins the full comma-joined, reworded `flags:` line through the
        // real render call site.
        let mut e = linux_base();
        e.iommu_kernel_param = "on".to_owned();
        e.gpus = vec![
            Gpu {
                is_amd: true,
                ..Gpu::default()
            },
            Gpu {
                is_amd: true,
                ..Gpu::default()
            },
        ];
        let report = diagnose(&e, "");
        let text = render_report_text(&report, report.matched.len());
        let lines: Vec<&str> = text.lines().collect();
        let id_line = lines
            .iter()
            .position(|l| l.trim_start() == "id: fix-11-iommu")
            .expect("fix-11-iommu should appear in the rendered report");
        let flags_line = lines[id_line..]
            .iter()
            .find(|l| l.trim_start().starts_with("flags:"))
            .expect("fix-11-iommu should have a flags: line");
        assert_eq!(
            flags_line.trim_start(),
            "flags: requires sudo, requires reboot, manual only (`rocm fix` will NOT run it automatically)",
            "rendered flags: line for fix-11-iommu: {flags_line}"
        );
    }

    fn assert_fix_5_needs_reboot(e: &Examination) {
        let report = diagnose(e, "");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-5-amdgpu-load")
            .expect("amdgpu-not-loaded should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        crate::fix::assert_needs_reboot_matches_the_catalog("fix-5-amdgpu-load", fix.needs_reboot);

        let text = render_report_text(&report, report.matched.len());
        let lines: Vec<&str> = text.lines().collect();
        let id_line = lines
            .iter()
            .position(|l| l.trim_start() == "id: fix-5-amdgpu-load")
            .expect("fix-5-amdgpu-load should appear in the rendered report");
        let flags_line = lines[id_line..]
            .iter()
            .find(|l| l.trim_start().starts_with("flags:"))
            .expect("fix-5-amdgpu-load should have a flags: line");
        assert_eq!(
            flags_line.trim_start(),
            "flags: requires sudo, requires reboot, manual only (`rocm fix` will NOT run it automatically)",
            "rendered flags: line for fix-5-amdgpu-load: {flags_line}"
        );
    }

    #[test]
    fn fix_5_amdgpu_load_needs_reboot_matches_catalog_when_blacklisted() {
        let mut e = linux_base();
        e.amdgpu_loaded = Some(false);
        e.amdgpu_blacklisted_in = vec!["/etc/modprobe.d/blacklist.conf".to_owned()];
        assert_fix_5_needs_reboot(&e);
    }

    #[test]
    fn fix_5_amdgpu_load_needs_reboot_matches_catalog_when_not_blacklisted() {
        // `check_5_amdgpu_blacklisted` used to compute `needs_reboot` as
        // `!blacklisted.is_empty()`, so this case (module simply not loaded,
        // no blacklist entry involved) used to report `false` here while the
        // `fix-5-amdgpu-load` FixRecipe catalog said `true` unconditionally --
        // the drift issue #418 fixed. Pin the now-unconditional `true` so a
        // regression back to the conditional fails here rather than only
        // being visible by eyeballing `rocm diagnose` vs `rocm fix` output.
        let mut e = linux_base();
        e.amdgpu_loaded = Some(false);
        assert!(e.amdgpu_blacklisted_in.is_empty());
        assert_fix_5_needs_reboot(&e);
    }

    #[test]
    fn a_healthy_container_reports_no_match_despite_a_nonempty_list() {
        // The case `has_match` exists for. `check_10_container_devices` opens at
        // 25 for merely being in a container, before it has looked at anything,
        // and this fixture adds the 20 for no visible render device (a probe
        // that found nothing, not a device that is missing) -- 45, short of the
        // threshold and still in `matched`. A caller reading "is `matched`
        // empty?" as "did anything match?" would propose re-launching a
        // container over what is only a thin probe, and would never route the
        // user upstream.
        let mut e = linux_base();
        e.in_container = true;
        e.container_kind = "docker".to_owned();
        let report = diagnose(&e, "");

        assert!(
            !report.matched.is_empty(),
            "fixture must produce an entry for this test to mean anything"
        );
        assert!(
            report.matched.iter().all(|d| d.score < MIN_SCORE_FOR_MATCH),
            "fixture must stay below the threshold; got {:?}",
            report
                .matched
                .iter()
                .map(|d| (&d.id, d.score))
                .collect::<Vec<_>>()
        );
        assert!(
            !report.has_match,
            "a list of sub-threshold entries is not a match"
        );
    }

    #[test]
    fn iommu_requires_two_gpus_and_min_score() {
        // Single GPU: never fires.
        let mut e = linux_base();
        e.gpus = vec![Gpu {
            is_amd: true,
            ..Gpu::default()
        }];
        e.iommu_kernel_param = "on".to_owned();
        assert!(
            diagnose(&e, "hang")
                .matched
                .iter()
                .all(|d| d.id != "fix-11-iommu")
        );
        // Two GPUs + iommu=on (25) clears the per-rule >=25 gate.
        e.gpus = vec![
            Gpu {
                is_amd: true,
                ..Gpu::default()
            },
            Gpu {
                is_amd: true,
                ..Gpu::default()
            },
        ];
        let report = diagnose(&e, "");
        assert!(report.matched.iter().any(|d| d.id == "fix-11-iommu"));
    }

    #[test]
    fn a_distribution_sdk_beside_an_amd_repository_is_not_diagnosed_as_a_repo_native_install() {
        let mut e = linux_base();
        e.rocm_version = "7.1.0".to_owned();
        e.rocm_repos_seen = vec!["/etc/apt/sources.list.d/amdgpu.list".to_owned()];
        let symptom = "dkms build failed";

        e.rocm_install_method = "distro-package".to_owned();
        let distro = check_12_repo_native_broken(&e, symptom);
        assert!(
            !distro.evidence.iter().any(|l| l.contains("repo-native")),
            "{:?}",
            distro.evidence
        );

        // The same host labelled as AMD's package flow does score it higher.
        e.rocm_install_method = "repo-native".to_owned();
        let repo_native = check_12_repo_native_broken(&e, symptom);
        assert!(repo_native.score > distro.score);
    }

    #[test]
    fn repo_pkg_family_prefers_seen_repos_over_distro_id() {
        let mut e = linux_base();
        e.distro_id = "sles".to_owned();
        e.rocm_repos_seen = vec!["/etc/apt/sources.list.d/amdgpu.list".to_owned()];
        assert_eq!(repo_pkg_family(&e), "apt");
    }

    #[test]
    fn repo_pkg_family_detects_dnf_and_zypper_from_seen_repos() {
        let mut e = linux_base();
        e.rocm_repos_seen = vec!["/etc/yum.repos.d/amdgpu.repo".to_owned()];
        assert_eq!(repo_pkg_family(&e), "dnf");

        e.rocm_repos_seen = vec!["/etc/zypp/repos.d/amdgpu.repo".to_owned()];
        assert_eq!(repo_pkg_family(&e), "zypper");
    }

    #[test]
    fn repo_pkg_family_falls_back_to_distro_id_when_no_repo_seen() {
        let mut e = linux_base();
        e.distro_id = "sles".to_owned();
        assert_eq!(repo_pkg_family(&e), "zypper");

        e.distro_id = "rocky".to_owned();
        assert_eq!(repo_pkg_family(&e), "dnf");

        e.distro_id = "ubuntu".to_owned();
        assert_eq!(repo_pkg_family(&e), "apt");
    }

    #[test]
    fn repo_pkg_family_fallback_is_id_like_aware() {
        // Amazon Linux has no ROCm repo file in this scenario and isn't in
        // the old hardcoded list; it must not default to "apt".
        let mut e = linux_base();
        e.distro_id = "amzn".to_owned();
        assert_eq!(repo_pkg_family(&e), "dnf");

        // A RHEL rebuild with an unrecognized ID must still resolve via
        // ID_LIKE, same as openmpi's resolver.
        let mut e = linux_base();
        e.distro_id = "some-rhel-rebuild".to_owned();
        e.distro_id_like = "rhel fedora".to_owned();
        assert_eq!(repo_pkg_family(&e), "dnf");
    }

    #[test]
    fn repo_pkg_family_degrades_to_unknown_on_pacman_hosts() {
        // openmpi's resolver can answer "pacman" (it has its own, unrelated
        // library installers for Arch et al.), but this check has no pacman
        // remediation -- it must not surface "pacman" verbatim, nor coerce to
        // "apt" (which would make check_12 print apt/dpkg commands on an Arch
        // host); both `match family` arms in check_12 treat "unknown" as "no
        // package-manager-specific command".
        let mut e = linux_base();
        e.distro_id = "arch".to_owned();
        assert_eq!(repo_pkg_family(&e), "unknown");
    }

    #[test]
    fn kernel_unsupported_on_an_undocumented_distro_does_not_suggest_a_dkms_rerun() {
        let mut e = linux_base();
        e.distro_id = "fedora".to_owned();
        e.distro_version = "40".to_owned();
        e.rocm_version = "7.0.0".to_owned();
        e.amdgpu_loaded = Some(false);
        let report = diagnose(&e, "kernel/rocm mismatch");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-3-rocm-kernel")
            .expect("unsupported kernel triple should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            commands.contains("plans nothing on fedora 40"),
            "an undocumented distro must be told the dkms command plans nothing, not rerun it: {commands}"
        );
        assert!(
            !commands.contains("rerun `rocm install driver --dkms --yes`"),
            "an undocumented distro must not be told to rerun a command that plans nothing: {commands}"
        );
    }

    #[test]
    fn stale_repos_on_an_undocumented_dnf_distro_does_not_suggest_a_dkms_reinstall() {
        let mut e = linux_base();
        e.distro_id = "fedora".to_owned();
        e.distro_version = "40".to_owned();
        e.rocm_repos_seen = vec![
            "/etc/yum.repos.d/amdgpu.repo".to_owned(),
            "/etc/yum.repos.d/rocm.repo".to_owned(),
        ];
        let report = diagnose(&e, "stale repo conflict");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-7-stale-repos")
            .expect("duplicate repo files should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            commands.contains("plans nothing on fedora 40"),
            "an undocumented dnf distro must be told the dkms command plans nothing: {commands}"
        );
        assert!(
            !commands.contains("rocm install driver --dkms --yes")
                && !commands.contains("rocm install driver --dkms   # review the plan"),
            "an undocumented distro must not be offered a DKMS reinstall that plans nothing: {commands}"
        );
    }

    #[test]
    fn repo_native_broken_on_an_undocumented_distro_tells_the_user_to_reinstall_manually() {
        let mut e = linux_base();
        e.distro_id = "fedora".to_owned();
        e.distro_version = "40".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        e.rocm_repos_seen = vec!["/etc/yum.repos.d/amdgpu.repo".to_owned()];
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        let commands = fix.commands.join("\n");
        assert!(
            commands.contains("no automated DKMS driver plan for this distro")
                && commands.contains("system-requirements.html"),
            "an undocumented distro must be sent to AMD's manual install docs: {commands}"
        );
        assert!(
            !commands.contains("rocm install driver --dkms --yes"),
            "an undocumented distro must not be offered a DKMS reinstall that plans nothing: {commands}"
        );
        assert_eq!(
            fix.verify, "rocminfo >/dev/null 2>&1",
            "with no AMD-documented package/DKMS name to check, verify must fall back to \
             confirming the GPU stack works, not assert an unknowable package state: {}",
            fix.verify
        );
    }

    #[test]
    fn stale_repos_on_a_sles_host_gets_zypper_commands_not_apt() {
        // A SLES host whose repo files now live under /etc/zypp/repos.d/ (the
        // new zypp scan this diff adds) must not be told to run apt/dpkg
        // commands: `check_7` must branch on `repo_pkg_family` the same way
        // `check_12` already does.
        let mut e = linux_base();
        e.distro_id = "sles".to_owned();
        e.rocm_repos_seen = vec![
            "/etc/zypp/repos.d/amdgpu.repo".to_owned(),
            "/etc/zypp/repos.d/rocm.repo".to_owned(),
        ];
        let report = diagnose(&e, "stale repo conflict");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-7-stale-repos")
            .expect("duplicate repo files should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        let commands = fix.commands.join("\n");
        assert!(
            commands.contains("/etc/zypp/repos.d/") && commands.contains("sudo zypper refresh"),
            "a SLES host must get zypper remediation: {commands}"
        );
        assert!(
            !commands.contains("apt") && !commands.contains("dpkg"),
            "a SLES host must not be told to run apt/dpkg commands: {commands}"
        );
        assert!(
            fix.verify.contains("sudo zypper refresh"),
            "a SLES host's verify step must also use zypper, not apt: {}",
            fix.verify
        );
    }

    #[test]
    fn stale_repos_on_a_dnf_host_gets_dnf_commands_not_apt() {
        // Same drift guard as the SLES/zypper test above, for the dnf family.
        let mut e = linux_base();
        e.distro_id = "rocky".to_owned();
        e.rocm_repos_seen = vec![
            "/etc/yum.repos.d/amdgpu.repo".to_owned(),
            "/etc/yum.repos.d/rocm.repo".to_owned(),
        ];
        let report = diagnose(&e, "stale repo conflict");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-7-stale-repos")
            .expect("duplicate repo files should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        let commands = fix.commands.join("\n");
        assert!(
            commands.contains("/etc/yum.repos.d/") && commands.contains("sudo dnf makecache"),
            "a dnf host must get dnf remediation: {commands}"
        );
        assert!(
            !commands.contains("apt") && !commands.contains("dpkg") && !commands.contains("zypper"),
            "a dnf host must not be told to run apt/dpkg/zypper commands: {commands}"
        );
        assert!(
            fix.verify.contains("sudo dnf makecache"),
            "a dnf host's verify step must also use dnf, not apt: {}",
            fix.verify
        );
    }

    #[test]
    fn stale_repos_emits_no_package_manager_commands_on_pacman_hosts() {
        let mut e = linux_base();
        e.distro_id = "arch".to_owned();
        e.rocm_repos_seen = vec!["/some/rocm.repo".to_owned(), "/some/amdgpu.repo".to_owned()];
        let report = diagnose(&e, "stale repo conflict");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-7-stale-repos")
            .expect("duplicate repo files should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        let commands: Vec<&str> = fix
            .commands
            .iter()
            .map(String::as_str)
            .filter(|c| !c.trim_start().starts_with('#'))
            .collect();
        assert!(
            commands.iter().all(|c| !c.contains("apt")
                && !c.contains("dpkg")
                && !c.contains("dnf")
                && !c.contains("zypper")),
            "must not print a foreign package manager's commands on an unresolved/pacman host: {commands:?}"
        );
        assert!(
            !fix.verify.contains("apt")
                && !fix.verify.contains("dnf")
                && !fix.verify.contains("zypper"),
            "verify step must not assume a foreign package manager on a pacman host: {}",
            fix.verify
        );
        // Not just "no foreign package manager" -- the verify must be a real,
        // falsifiable post-condition. `rocm examine --json | grep -q
        // '"rocm_install_method"'` is present in every `examine --json` output
        // regardless of host state, so it would pass this assertion too while
        // never actually being able to fail. Pin it to the one thing the
        // suggested (commented) `mv {r} {r}.bak` commands actually change: the
        // flagged repo files no longer existing at their original paths.
        for r in &e.rocm_repos_seen {
            assert!(
                fix.verify.contains(r),
                "verify must check each flagged repo file is gone, not a tautology: {}",
                fix.verify
            );
        }
    }

    #[test]
    fn stale_repos_verify_is_not_empty_when_symptom_alone_triggers_on_an_unresolved_host() {
        // Same unresolved/pacman family as the test above, but this time no
        // repo files were ever recorded -- only the symptom text scores the
        // fix. `repos.iter().join(" && ")` over an empty `repos` produces an
        // empty string, which would make `verify` a blank, always-passing
        // check instead of the real repo-marker check below.
        let mut e = linux_base();
        e.distro_id = "arch".to_owned();
        let report = diagnose(&e, "404 against repo.radeon.com");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-7-stale-repos")
            .expect("symptom-only match should still diagnose fix-7");
        let fix = hit.fix.as_ref().unwrap();
        assert!(
            !fix.verify.trim().is_empty(),
            "verify must not be blank when no repo files were flagged"
        );
        assert!(
            fix.verify.contains("rocm|amdgpu|radeon"),
            "verify must fall back to a real, falsifiable repo-marker check: {}",
            fix.verify
        );
    }

    #[test]
    fn repo_native_broken_emits_no_package_manager_commands_on_pacman_hosts() {
        let mut e = linux_base();
        e.distro_id = "arch".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        // Only real (non-comment) commands are package-manager-specific here;
        // the commented-out quarantine example always names the apt path as a
        // generic illustration ("or the yum/zypp equivalent"), unrelated to
        // `family` and out of scope for this check.
        let commands: Vec<&str> = hit
            .fix
            .as_ref()
            .unwrap()
            .commands
            .iter()
            .map(String::as_str)
            .filter(|c| !c.trim_start().starts_with('#'))
            .collect();
        assert!(
            commands.iter().all(|c| !c.contains("apt")
                && !c.contains("dpkg")
                && !c.contains("dnf")
                && !c.contains("zypper")),
            "must not print a foreign package manager's commands on an unresolved/pacman host: {commands:?}"
        );
    }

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

    #[test]
    fn repo_native_broken_verify_requires_dpkg_status_not_just_name_presence() {
        // `method == "apt"` here is the exact pre-fix state `is_repo_native_installed`
        // treats as already repo-native-installed (see its doc comment): the dpkg/rpm
        // query fallback found an amdgpu/rocm package by name, with no distinction
        // between a healthy install and a half-configured one. If `verify` only
        // re-ran that same bare name grep, it would already be true here, before any
        // of this fix's remediation commands run.
        let mut e = linux_base();
        e.distro_id = "ubuntu".to_owned();
        e.distro_version = "22.04".to_owned();
        e.rocm_install_method = "apt".to_owned();
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let verify = &hit.fix.as_ref().unwrap().verify;
        assert!(
            verify.contains("grep -q 'install ok installed'"),
            "verify must check dpkg's full installed-status field, not just that the \
             package name appears anywhere -- a bare name grep also matches unrelated \
             stock packages (e.g. libdrm-amdgpu1) and a healthy rocm-* package sitting \
             next to the broken amdgpu-dkms this fix targets: {verify}"
        );
        assert!(
            verify.contains("dpkg-query -W -f='${Status}' amdgpu-dkms"),
            "verify must query dpkg's status for amdgpu-dkms by name, not merely contain \
             the right-shaped status-field query against some other package -- pinning \
             the package name closes the gap where the targeted name could be swapped \
             for an unrelated one and this test would still pass: {verify}"
        );
        assert!(
            verify.contains("dkms status amdgpu"),
            "verify must also confirm dkms reports the module actually built: {verify}"
        );
        assert!(
            !verify.contains("| head"),
            "verify must not pipe rocminfo through head, which would report head's exit \
             code instead of rocminfo's: {verify}"
        );
    }

    #[test]
    fn repo_native_broken_fires_and_clears_state_before_reinstall() {
        let mut e = linux_base();
        e.distro_id = "ubuntu".to_owned();
        e.distro_version = "22.04".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        e.rocm_repos_seen = vec!["/etc/apt/sources.list.d/amdgpu.list".to_owned()];
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let fix = hit.fix.as_ref().unwrap();
        let commands = fix.commands.join("\n");
        assert!(
            commands.contains("dpkg --configure -a"),
            "must clear the half-configured dpkg state before reinstalling: {commands}"
        );
        assert!(
            commands.contains("purge -y amdgpu-dkms"),
            "must purge the broken driver package: {commands}"
        );
        assert!(
            commands.contains("# sudo mv /etc/apt/sources.list.d/amdgpu.list"),
            "repo quarantine command must be commented out, not ready-to-run: {commands}"
        );
        assert!(
            commands.contains("rocm install driver --dkms --yes"),
            "reinstall command must actually install (bare 'rocm install driver' is a non-mutating preflight no-op): {commands}"
        );
        assert!(
            fix.verify.contains("dpkg") && fix.verify.contains("rpm"),
            "verify must query real dpkg/rpm package state, not the self-reported \
             rocm_install_method marker (set from repo-file presence before the \
             package actually installs): {}",
            fix.verify
        );
        assert!(
            hit.evidence
                .iter()
                .any(|l| l.contains("installed via the repo-native package-manager flow")),
            "positive control: the repo-native evidence line must appear when the method really is repo-native: {:?}",
            hit.evidence
        );
    }

    #[test]
    fn repo_native_broken_on_a_dnf_host_gets_dnf_commands_not_apt() {
        let mut e = linux_base();
        e.distro_id = "rocky".to_owned();
        e.distro_version = "9.6".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        e.rocm_repos_seen = vec!["/etc/yum.repos.d/amdgpu.repo".to_owned()];
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            commands.contains("sudo dnf remove -y amdgpu-dkms")
                && commands.contains("sudo dnf makecache"),
            "a dnf host must get dnf remediation: {commands}"
        );
        assert!(
            !commands.contains("apt") && !commands.contains("dpkg") && !commands.contains("zypper"),
            "a dnf host must not be told to run apt/dpkg/zypper commands: {commands}"
        );
    }

    #[test]
    fn repo_native_broken_on_a_zypper_host_gets_zypper_commands_not_apt() {
        let mut e = linux_base();
        e.distro_id = "sles".to_owned();
        e.distro_version = "15.7".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        e.rocm_repos_seen = vec!["/etc/zypp/repos.d/amdgpu.repo".to_owned()];
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            commands.contains("sudo zypper remove -y amdgpu-dkms")
                && commands.contains("sudo zypper refresh"),
            "a zypper host must get zypper remediation: {commands}"
        );
        assert!(
            !commands.contains("apt") && !commands.contains("dpkg") && !commands.contains("dnf"),
            "a zypper host must not be told to run apt/dpkg/dnf commands: {commands}"
        );
    }

    #[test]
    fn repo_native_broken_quarantine_example_matches_the_family_when_no_repo_was_seen() {
        // With no repo file recorded (`rocm_repos_seen` empty), the quarantine
        // line falls back to an example path -- it must match the host's own
        // package family, not always show the apt path on a dnf/zypper host
        // that has no `/etc/apt/` at all.
        let mut e = linux_base();
        e.distro_id = "sles".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        e.rocm_repos_seen = Vec::new();
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            commands.contains("/etc/zypp/repos.d/amdgpu.repo"),
            "a zypper host's fallback quarantine example must show a zypp path: {commands}"
        );
        assert!(
            !commands.contains("/etc/apt/"),
            "a zypper host must not show an apt path as its quarantine example: {commands}"
        );
    }

    #[test]
    fn repo_native_broken_does_not_claim_repo_native_evidence_for_other_install_methods() {
        // Regression test: an empty symptom would short-circuit keyword_score to
        // 0 before the install-method gate is ever reached, making this pass
        // vacuously regardless of whether the gate works. Pass a real dpkg
        // symptom instead, matching the positive-control test above, so fix-12
        // still fires (kw_score alone clears MIN_SCORE_FOR_MATCH) but must not
        // claim repo-native evidence for a non-repo-native install.
        let mut e = linux_base();
        e.rocm_install_method = "runfile-or-tarball".to_owned();
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("dpkg keyword evidence alone should still surface fix-12");
        assert!(
            !hit.evidence
                .iter()
                .any(|l| l.contains("installed via the repo-native package-manager flow")),
            "must not claim repo-native evidence for a non-repo-native install: {:?}",
            hit.evidence
        );
    }

    #[test]
    fn repo_native_broken_claims_repo_native_evidence_for_dpkg_rpm_fallback_methods() {
        // probe_rocm_install (examine/rocm_install_probe.rs) falls back to the literal "apt"/"dnf"
        // when dpkg/rpm confirms the package is installed but no marker file
        // was found. Those hosts are still repo-native-managed, so the evidence
        // line must fire for them too, not just the marker-file-detected
        // literal "repo-native" case covered above. The +20 score bonus that
        // fires alongside it is asserted separately, in
        // `repo_native_broken_score_bonus_actually_raises_confidence`.
        for method in ["apt", "dnf"] {
            let mut e = linux_base();
            e.rocm_install_method = method.to_owned();
            let report = diagnose(
                &e,
                "dpkg: error processing package amdgpu-dkms (half-configured)",
            );
            let hit = report
                .matched
                .iter()
                .find(|d| d.id == "fix-12-installer")
                .expect("dpkg keyword evidence alone should still surface fix-12");
            assert!(
                hit.evidence
                    .iter()
                    .any(|l| l.contains("installed via the repo-native package-manager flow")),
                "method {method:?} is a repo-native fallback and must claim repo-native evidence: {:?}",
                hit.evidence
            );
        }
    }

    #[test]
    fn repo_native_broken_score_bonus_actually_raises_confidence() {
        // The two tests above only assert the evidence *line*, which fires
        // from the same `is_repo_native_installed(method)` check that gates
        // the `+20` bonus a few lines later -- so they'd stay green even if
        // the bonus itself were deleted. Diagnose the same dpkg symptom on a
        // repo-native host and a runfile-or-tarball host and assert the
        // former's score is exactly 20 higher.
        let symptom = "dpkg: error processing package amdgpu-dkms (half-configured)";
        let score_for = |method: &str| {
            let mut e = linux_base();
            e.rocm_install_method = method.to_owned();
            diagnose(&e, symptom)
                .matched
                .iter()
                .find(|d| d.id == "fix-12-installer")
                .expect("dpkg keyword evidence alone should still surface fix-12")
                .score
        };
        assert_eq!(
            score_for("apt"),
            score_for("runfile-or-tarball") + 20,
            "the +20 repo-native score bonus must actually raise the computed score, \
             not just the evidence text"
        );
    }

    #[test]
    fn repo_native_broken_fires_on_dpkg_symptom_regardless_of_install_method() {
        // The keyword score alone (half-configured + generic dpkg error = 75)
        // clears MIN_SCORE_FOR_MATCH without the +20 repo-native bonus, so
        // fix-12 still fires even when rocm_install_method isn't
        // "repo-native" -- the method only adds confidence, it doesn't gate
        // whether the check fires at all. See the sibling test above for the
        // repo-native-evidence-line assertion this used to also make.
        let mut e = linux_base();
        e.rocm_install_method = "runfile-or-tarball".to_owned();
        let report = diagnose(
            &e,
            "dpkg: error processing package amdgpu-dkms (half-configured)",
        );
        assert!(
            report.matched.iter().any(|d| d.id == "fix-12-installer"),
            "dpkg keyword evidence alone should still surface fix-12"
        );
    }

    #[test]
    fn dkms_driver_plan_support_matrix_covers_every_arm() {
        // (distro_id, distro_version, distro_id_like, supported). Kept in step
        // with `build_driver_install_plan_at` by
        // `driver_plan_support_matches_rocm_core_diagnose` in
        // `apps/rocm/src/driver_plan.rs`.
        let table = [
            ("ubuntu", "22.04", "debian", true),
            ("ubuntu", "24.04", "debian", true),
            ("ubuntu", "26.04", "debian", true),
            ("debian", "12", "", true),
            ("debian", "13", "", true),
            ("rhel", "9.7", "fedora", true),
            ("rhel", "10.0", "fedora", true),
            ("ol", "9.7", "fedora", true),
            ("rocky", "9.6", "rhel centos fedora", true),
            ("sles", "15.7", "suse", true),
            ("sle", "15.7", "suse", true),
            ("almalinux", "9.6", "rhel centos fedora", true),
            ("pop", "24.04", "ubuntu debian", true),
            ("ol", "9.7", "rhel fedora", true),
            ("ol", "9.5", "rhel fedora", false),
            // OL's own ID_LIKE row must not inherit the `rhel` family's
            // versions: OL 9.6 is not in the documented OL list.
            ("ol", "9.6", "rhel fedora", false),
            ("fedora", "41", "", false),
            ("opensuse-leap", "15.7", "suse opensuse", false),
            ("linuxmint", "22", "ubuntu debian", false),
        ];
        for (id, version, like, expected) in table {
            let mut e = linux_base();
            e.distro_id = id.to_owned();
            e.distro_version = version.to_owned();
            e.distro_id_like = like.to_owned();
            assert_eq!(
                dkms_driver_plan_is_supported(&e),
                expected,
                "{id} {version} (ID_LIKE={like})"
            );
        }
    }

    #[test]
    fn repo_native_broken_on_an_undocumented_distro_does_not_purge_the_driver() {
        let mut e = linux_base();
        e.distro_id = "fedora".to_owned();
        e.distro_version = "41".to_owned();
        e.rocm_install_method = "repo-native".to_owned();
        let report = diagnose(&e, "dpkg: error processing package amdgpu-dkms");
        let hit = report
            .matched
            .iter()
            .find(|d| d.id == "fix-12-installer")
            .expect("repo-native broken state should be diagnosed");
        let commands = hit.fix.as_ref().unwrap().commands.join("\n");
        assert!(
            !commands.contains("amdgpu-dkms") && !commands.contains("rocm install driver"),
            "no purge without a planned reinstall: {commands}"
        );
    }

    fn fix_commands(e: &Examination, symptom: &str, id: &str) -> String {
        diagnose(e, symptom)
            .matched
            .iter()
            .find(|d| d.id == id)
            .unwrap_or_else(|| panic!("{id} should be diagnosed"))
            .fix
            .as_ref()
            .unwrap()
            .commands
            .join("\n")
    }

    #[test]
    fn fix_12_purges_the_driver_only_where_a_reinstall_is_planned() {
        // (id, version, id_like, repo seen, purge command, expect purge)
        let cases = [
            (
                "ubuntu",
                "24.04",
                "debian",
                "/etc/apt/sources.list.d/amdgpu.list",
                "sudo apt-get purge -y amdgpu-dkms",
                true,
            ),
            (
                "linuxmint",
                "22",
                "ubuntu debian",
                "/etc/apt/sources.list.d/amdgpu.list",
                "sudo apt-get purge -y amdgpu-dkms",
                false,
            ),
            (
                "rhel",
                "9.7",
                "fedora",
                "/etc/yum.repos.d/amdgpu.repo",
                "sudo dnf remove -y amdgpu-dkms",
                true,
            ),
            (
                "fedora",
                "41",
                "",
                "/etc/yum.repos.d/amdgpu.repo",
                "sudo dnf remove -y amdgpu-dkms",
                false,
            ),
            (
                "sles",
                "15.7",
                "suse",
                "/etc/zypp/repos.d/amdgpu.repo",
                "sudo zypper remove -y amdgpu-dkms",
                true,
            ),
            (
                "opensuse-leap",
                "15.7",
                "suse opensuse",
                "/etc/zypp/repos.d/amdgpu.repo",
                "sudo zypper remove -y amdgpu-dkms",
                false,
            ),
        ];
        for (id, version, like, repo, purge, expect) in cases {
            let mut e = linux_base();
            e.distro_id = id.to_owned();
            e.distro_version = version.to_owned();
            e.distro_id_like = like.to_owned();
            e.rocm_install_method = "repo-native".to_owned();
            e.rocm_repos_seen = vec![repo.to_owned()];
            let commands = fix_commands(
                &e,
                "dpkg: error processing package amdgpu-dkms",
                "fix-12-installer",
            );
            assert_eq!(
                commands.contains(purge),
                expect,
                "{id} {version}: {commands}"
            );
        }
    }

    #[test]
    fn supported_distro_fix_3_and_fix_7_name_the_dkms_reinstall() {
        let mut e = linux_base();
        e.distro_id = "ubuntu".to_owned();
        e.distro_version = "24.04".to_owned();
        e.rocm_version = "7.0.0".to_owned();
        e.amdgpu_loaded = Some(false);
        e.rocm_repos_seen = vec![
            "/etc/apt/sources.list.d/amdgpu.list".to_owned(),
            "/etc/apt/sources.list.d/rocm.list".to_owned(),
        ];
        let fix3 = fix_commands(&e, "kernel/rocm mismatch", "fix-3-rocm-kernel");
        assert!(fix3.contains("rocm install driver --dkms --yes"), "{fix3}");
        let fix7 = fix_commands(&e, "stale repo conflict", "fix-7-stale-repos");
        assert!(fix7.contains("rocm install driver --dkms --yes"), "{fix7}");
    }

    #[test]
    fn kernel_unsupported_does_not_offer_the_sdk_install_or_a_maskable_verify() {
        let mut e = linux_base();
        e.distro_id = "ubuntu".to_owned();
        e.distro_version = "24.04".to_owned();
        e.rocm_version = "7.0.0".to_owned();
        e.amdgpu_loaded = Some(false);
        let report = diagnose(&e, "kernel/rocm mismatch");
        let fix = report
            .matched
            .iter()
            .find(|d| d.id == "fix-3-rocm-kernel")
            .and_then(|d| d.fix.as_ref())
            .expect("unsupported kernel triple should be diagnosed");
        assert!(!fix.commands.join("\n").contains("rocm install sdk"));
        assert!(!fix.verify.contains("| head"), "{}", fix.verify);
    }

    // ── fix-25: unified memory GTT/TTM limits ──────────────────────

    /// A Strix Halo-class APU with 128 GiB of RAM and nothing set.
    fn apu_host() -> Examination {
        let mut e = linux_base();
        e.has_apu = true;
        e.system_ram_gib = Some(128.0);
        e.gpus = vec![Gpu {
            gfx_target: "gfx1151".to_owned(),
            is_amd: true,
            is_apu: Some(true),
            ..Gpu::default()
        }];
        e
    }

    /// The headline finding: the pair is set, and the page limit is the one
    /// that decides.
    ///
    /// Asserted against the arithmetic rather than against a repeated literal:
    /// 98304 MiB needs 25165824 pages, and 8388608 pages is only 32768 MiB.
    /// The evidence has to name that capped figure, because "the parameters
    /// are set" is exactly what the user already believes.
    #[test]
    fn an_inconsistent_gttsize_and_pages_limit_pair_is_named_as_the_cap() {
        let mut e = apu_host();
        e.amdgpu_gttsize_mib = Some(98_304);
        e.ttm_pages_limit = Some(8_388_608);
        let finding = check_25_apu_unified_memory(&e, "");
        assert!(
            finding.score >= MIN_SCORE_FOR_MATCH,
            "an inconsistent pair must match on host state alone: {finding:?}"
        );
        let evidence = finding.evidence.join("\n");
        assert!(
            evidence.contains("capped at 32768 MiB"),
            "the evidence must name the ceiling the page limit really imposes: {evidence}"
        );
        assert!(
            evidence.contains("ttm.pages_limit=8388608")
                && evidence.contains("amdgpu.gttsize=98304"),
            "both parameters must be quoted as set: {evidence}"
        );

        // The same host with a pair that agrees is not told anything is wrong.
        let mut consistent = apu_host();
        consistent.amdgpu_gttsize_mib = Some(98_304);
        consistent.ttm_pages_limit = Some(98_304 * TTM_PAGES_PER_MIB);
        let ok = check_25_apu_unified_memory(&consistent, "");
        assert_eq!(
            ok.score, 0,
            "a consistent pair with a clean log is not a finding: {ok:?}"
        );
    }

    /// The recommendation is sized from usable RAM, and the two numbers it
    /// prints are consistent with each other by construction.
    #[test]
    fn the_recommended_pair_is_sized_to_usable_ram_and_is_self_consistent() {
        let mut e = apu_host();
        e.amdgpu_gttsize_mib = Some(98_304);
        e.ttm_pages_limit = Some(8_388_608);
        let fix = check_25_apu_unified_memory(&e, "")
            .fix
            .expect("a matched finding carries a fix");
        // Three quarters of 128 GiB is 96 GiB = 98304 MiB = 25165824 pages.
        assert!(
            fix.commands
                .iter()
                .any(|c| c.contains("amdgpu.gttsize=98304 ttm.pages_limit=25165824")),
            "the plan must print the sized pair: {:?}",
            fix.commands
        );
        assert!(fix.needs_sudo && fix.needs_reboot, "{fix:?}");
        // The carve-out is firmware, so it is advice and not a command line.
        assert!(
            fix.notes
                .iter()
                .any(|n| n.contains("UMA Frame Buffer Size")),
            "the BIOS carve-out belongs in the notes: {:?}",
            fix.notes
        );
        assert!(
            !fix.commands
                .iter()
                .any(|c| c.to_lowercase().contains("bios")),
            "nothing about the carve-out may look like a command to run: {:?}",
            fix.commands
        );
        // The verify step has to read the parameter back off the booted
        // kernel, not report that an editor exited.
        assert!(
            fix.verify.contains("/proc/cmdline") && fix.verify.contains("gttsize"),
            "verify must re-read the parameter: {}",
            fix.verify
        );

        // A host whose RAM could not be read is told to size the pair itself
        // rather than given a figure derived from nothing.
        let mut unknown_ram = e;
        unknown_ram.system_ram_gib = None;
        let fix = check_25_apu_unified_memory(&unknown_ram, "")
            .fix
            .expect("a matched finding carries a fix");
        assert!(
            fix.commands.iter().any(|c| c.trim() == "free -g"),
            "with no RAM figure the plan must show how to read it: {:?}",
            fix.commands
        );
        assert!(
            !fix.commands.iter().any(|c| c.contains("gttsize=98304")),
            "no figure may be invented when RAM is unknown: {:?}",
            fix.commands
        );
    }

    /// The recommendation must never be the thing that trips the kernel limit
    /// whose refusal prints `SVM mapping failed`.
    ///
    /// `amdgpu_amdkfd_gpuvm_init_mem_limits` caps host memory the KFD hands out
    /// at `RAM - RAM/64 - 1.5 GiB` on every size here (its halving branch is
    /// reached only below about 3.05 GiB, far under this entry's floor); this is
    /// the arithmetic that [`RECOMMENDED_GTT_SHARE_OF_RAM`]'s doc comment
    /// claims, run over the RAM sizes an APU actually ships with.
    #[test]
    fn the_recommended_pair_stays_under_the_kernels_own_memory_limit() {
        for ram_gib in [8.0, 16.0, 32.0, 64.0, 96.0, 128.0, 256.0] {
            let (mib, pages) = recommended_limits(ram_gib).expect("a usable RAM figure");
            let kernel_limit_gib = ram_gib - ram_gib / 64.0 - 1.5;
            assert!(
                (mib / 1024) as f64 <= kernel_limit_gib,
                "{ram_gib} GiB: recommending {} GiB exceeds the kernel's own \
                 {kernel_limit_gib} GiB limit",
                mib / 1024
            );
            assert_eq!(
                pages,
                mib * TTM_PAGES_PER_MIB,
                "{ram_gib} GiB: the recommended pair must be consistent with itself"
            );
        }
        // Figures that are not a measurement yield no recommendation at all.
        for bad in [0.0, -1.0, f64::NAN, 0.5] {
            assert_eq!(recommended_limits(bad), None, "{bad}");
        }
    }

    /// The no-recommendation summary has to state the RAM it actually read,
    /// and the reason that actually applies to this host.
    ///
    /// Two defects this pins. `{:.0}` rounded, so a board with 8 GiB fitted
    /// reporting 7.6 GiB usable was told it "reports only 8 GiB" -- wrong, and
    /// in flat contradiction with the 8 GiB floor named two sentences later.
    /// And the forced-arithmetic reason was stated for the whole band below
    /// the floor, while [`MIN_RAM_GIB_FOR_RECOMMENDATION`]'s own doc comment
    /// says it holds only below
    /// [`RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING`]; at 7 GiB the ceiling is
    /// 5.39 GiB and the share 5.25, so the share does fit and the refusal is a
    /// margin judgement, not arithmetic.
    #[test]
    fn the_no_recommendation_summary_prints_the_ram_read_and_the_reason_that_applies() {
        // The phrase each band owns, which the other band must not use.
        const FORCED: &str = "There is no arithmetic here that works";
        const MARGIN: &str = "does fit under that";

        fn summary_for(ram_gib: f64) -> String {
            let mut e = apu_host();
            e.system_ram_gib = Some(ram_gib);
            e.dmesg_amdgpu_tail = vec![
                "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                    .to_owned(),
            ];
            let finding = check_25_apu_unified_memory(&e, "");
            assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
            finding
                .fix
                .expect("a matched finding carries a fix")
                .summary
        }

        // Below the break-even: forced, and the figures it quotes are this
        // host's own.
        for ram_gib in [2.0, 4.0, 6.0] {
            let summary = summary_for(ram_gib);
            assert!(
                summary.contains(&format!("only {ram_gib:.1} GiB of usable RAM")),
                "{ram_gib}: the summary must state the figure that was read: {summary}"
            );
            assert!(
                summary.contains(FORCED) && !summary.contains(MARGIN),
                "{ram_gib} GiB is below the break-even, so the refusal is forced arithmetic and \
                 must be stated as such: {summary}"
            );
        }

        // Between the break-even and the floor: a judgement, and it must not
        // claim the arithmetic forbids what the arithmetic allows.
        for ram_gib in [6.5, 7.0, 7.6, 7.9] {
            let summary = summary_for(ram_gib);
            assert!(
                summary.contains(&format!("only {ram_gib:.1} GiB of usable RAM")),
                "{ram_gib}: the summary must state the figure that was read: {summary}"
            );
            assert!(
                summary.contains(MARGIN) && !summary.contains(FORCED),
                "{ram_gib} GiB clears the break-even, so declining it is a margin judgement and \
                 saying the arithmetic forbids it would be false: {summary}"
            );
        }

        // The rounding defect, stated as itself: 7.6 is not 8, and the floor
        // named in the same summary is 8.
        let summary = summary_for(7.6);
        assert!(
            !summary.contains("only 8 GiB of usable RAM"),
            "a 7.6 GiB reading must not be rounded up into the floor it sits below: {summary}"
        );

        // And the band split is driven off the derived break-even rather than
        // a literal, so the two constants cannot silently diverge.
        assert!(
            (RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING - 6.4).abs() < 1e-9,
            "0.75 R = R - R/64 - 1.5 solves to 6.4: {RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING}"
        );
        const {
            assert!(
                RAM_GIB_WHERE_SHARE_MEETS_KERNEL_CEILING < MIN_RAM_GIB_FOR_RECOMMENDATION,
                "the margin band only exists because the floor sits above the break-even"
            );
        }
    }

    /// The printed ceiling must be the kernel's, on both of the kernel's
    /// branches -- including the one a small APU is actually on.
    ///
    /// `amdgpu_amdkfd_gpuvm_init_mem_limits` halves `RAM - RAM/64` rather than
    /// subtracting the 1.5 GiB reserve whenever subtracting it would leave
    /// under 3 GiB. The check modelled only the subtraction, so a 2 GiB board
    /// was told its kernel caps host memory at 0.5 GiB when the kernel in fact
    /// allows about 1.0 -- in a sentence citing that kernel function by name.
    ///
    /// The expectations here are **literals worked out by hand from the C**,
    /// not re-derived from the Rust: a test that recomputes the formula under
    /// test passes for every formula.
    ///   2 GiB:  2 - 2/64 = 1.96875, under 3, so halved -> 0.984375 -> "1.0"
    ///   3 GiB:  3 - 3/64 = 2.953125, under 3, so halved -> 1.4765625 -> "1.5"
    ///   4 GiB:  4 - 4/64 = 3.9375, over 3, so less 1.5  -> 2.4375 -> "2.4"
    ///   7 GiB:  7 - 7/64 = 6.890625, over 3, so less 1.5 -> 5.390625 -> "5.4"
    #[test]
    fn the_printed_kernel_ceiling_takes_the_branch_the_kernel_takes() {
        for (ram_gib, expected_gib) in [
            (2.0_f64, 0.984_375_f64),
            (3.0, 1.476_562_5),
            (4.0, 2.437_5),
            (7.0, 5.390_625),
        ] {
            assert!(
                (kernel_host_memory_ceiling_gib(ram_gib) - expected_gib).abs() < 1e-9,
                "{ram_gib} GiB: the kernel allows {expected_gib} GiB, not {}",
                kernel_host_memory_ceiling_gib(ram_gib)
            );
        }

        // The crossover is a property of the driver, not of this host list:
        // `RAM - RAM/64 >= 3` is `RAM >= 3.047619...`, so these two sit either
        // side of it and must come out on different branches.
        assert!(
            (kernel_host_memory_ceiling_gib(3.04) - 1.496_25).abs() < 1e-9,
            "just under the crossover the kernel halves"
        );
        assert!(
            (kernel_host_memory_ceiling_gib(3.06) - 1.512_187_5).abs() < 1e-9,
            "just over it the kernel subtracts the 1.5 GiB reserve"
        );

        // And the user-facing sentence prints that figure, with the rule it
        // came from, rather than quoting a rule the kernel did not use.
        let mut e = apu_host();
        e.system_ram_gib = Some(2.0);
        e.dmesg_amdgpu_tail = vec![
            "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                .to_owned(),
        ];
        let summary = check_25_apu_unified_memory(&e, "")
            .fix
            .expect("a matched finding carries a fix")
            .summary;
        assert!(
            summary.contains("about 1.0 GiB"),
            "a 2 GiB host's kernel ceiling is 1.0 GiB, not 0.5: {summary}"
        );
        assert!(
            !summary.contains("about 0.5 GiB"),
            "the flat RAM - RAM/64 - 1.5 figure must not be printed on the halving branch: \
             {summary}"
        );
        assert!(
            summary.contains("half of (RAM - RAM/64)"),
            "the quoted rule has to be the branch the figure came from, and has to bracket \
             the subtraction: the kernel computes (RAM - RAM/64)/2, not RAM/2 - RAM/64: \
             {summary}"
        );
        assert!(
            !summary.contains("at about RAM - RAM/64 - 1.5 GiB"),
            "quoting the subtraction rule beside a halved figure makes the two disagree: \
             {summary}"
        );
    }

    /// A RAM reading of zero is not a reading, and must not be arithmetic'd
    /// into a negative kernel ceiling.
    ///
    /// `detect_system_ram_gib`'s Linux branch parsed `MemTotal:` with no
    /// `> 0.0` guard -- unlike its own Windows sibling, `bytes_text_to_gib` --
    /// and the check's match arm admitted anything `is_finite`. A zero
    /// therefore reached `no_recommendation_reason`, whose own doc comment
    /// claimed it was only ever called with a positive reading, and the user
    /// was told the kernel caps host memory "at about -1.5 GiB".
    ///
    /// The honest destination is the unknown-RAM plan, which tells them to
    /// size the pair themselves off `free -g`.
    #[test]
    fn a_non_positive_ram_reading_gets_the_unknown_ram_plan_not_a_negative_ceiling() {
        for ram_gib in [0.0_f64, -1.0, -4096.0] {
            let mut e = apu_host();
            e.system_ram_gib = Some(ram_gib);
            e.dmesg_amdgpu_tail = vec![
                "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                    .to_owned(),
            ];
            let fix = check_25_apu_unified_memory(&e, "")
                .fix
                .expect("a matched finding carries a fix");

            assert!(
                !fix.summary.contains("-0.") && !fix.summary.contains("-1."),
                "{ram_gib}: no negative GiB figure may be printed: {}",
                fix.summary
            );
            assert!(
                !fix.summary.contains("of usable RAM"),
                "{ram_gib}: a non-reading must not be quoted back as the RAM that was read: {}",
                fix.summary
            );
            assert!(
                fix.summary
                    .contains("sized to the RAM the kernel reports as usable"),
                "{ram_gib}: the honest plan is the unknown-RAM one: {}",
                fix.summary
            );
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c.contains("Usable RAM could not be read here")),
                "{ram_gib}: and its commands say so: {:?}",
                fix.commands
            );
        }
    }

    /// A RAM reading too large to size is not a reading either, and must not
    /// be answered with "this host is too small".
    ///
    /// The mirror image of the zero/negative defect above, and missed when
    /// that one was fixed. `recommended_limits` answers `None` for two
    /// unrelated reasons -- below the floor, or a `checked_mul` that overflowed
    /// because `(ram_gib * share).floor() as u64` saturated -- and the match
    /// arm could not tell them apart, so an absurd reading was handed to
    /// `no_recommendation_reason`, whose own doc says it is called only below
    /// the floor. The user of a machine reporting more memory than exists was
    /// told it has too little.
    ///
    /// The destination is the same unknown-RAM plan: a figure that cannot be
    /// arithmetic'd is not a measurement, whichever end it fails at.
    #[test]
    fn a_ram_reading_too_large_to_size_gets_the_unknown_ram_plan_not_the_too_small_one() {
        for ram_gib in [f64::MAX, 1.0e18, 1.0e30] {
            assert_eq!(
                recommended_limits(ram_gib),
                None,
                "{ram_gib} GiB overflows the sizing arithmetic, so there is no pair"
            );

            let mut e = apu_host();
            e.system_ram_gib = Some(ram_gib);
            e.dmesg_amdgpu_tail = vec![
                "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                    .to_owned(),
            ];
            let fix = check_25_apu_unified_memory(&e, "")
                .fix
                .expect("a matched finding carries a fix");

            assert!(
                !fix.summary.contains("of usable RAM"),
                "{ram_gib}: a reading the arithmetic cannot use must not be quoted back as the \
                 RAM that was read: {}",
                fix.summary
            );
            assert!(
                !fix.summary
                    .contains("no amdgpu.gttsize is recommended for it"),
                "{ram_gib}: this host is not too small, so it must not be told it is: {}",
                fix.summary
            );
            assert!(
                fix.summary
                    .contains("sized to the RAM the kernel reports as usable"),
                "{ram_gib}: the honest plan is the unknown-RAM one: {}",
                fix.summary
            );
            assert!(
                fix.commands
                    .iter()
                    .any(|c| c.contains("Usable RAM could not be read here")),
                "{ram_gib}: and its commands say so: {:?}",
                fix.commands
            );
        }
    }

    /// The evidence says which reading the two parameters are, and names the
    /// gap that reading actually has.
    ///
    /// `/proc/cmdline` is the boot-time request, and for both parameters it is
    /// also the value in force: `amdgpu.gttsize` sizes the aperture at probe,
    /// and `amdgpu_amdkfd_gpuvm_init_mem_limits` snapshots `ttm.pages_limit`
    /// once. What the command line really misses is a parameter set as a module
    /// option in `/etc/modprobe.d/`, which is in force from module load and
    /// never appears there. That is true of every host, including -- most
    /// importantly -- the one this entry reports as setting neither parameter,
    /// so the caveat is unconditional and every arm is checked for it here.
    #[test]
    fn the_evidence_names_the_module_option_gap_on_every_arm() {
        const MODPROBE_DIR: &str = "/etc/modprobe.d/";
        const CMDLINE: &str = "/proc/cmdline";

        let mut inconsistent = apu_host();
        inconsistent.amdgpu_gttsize_mib = Some(98_304);
        inconsistent.ttm_pages_limit = Some(8_388_608);

        let mut pages_only = apu_host();
        pages_only.ttm_pages_limit = Some(8_388_608);

        let mut gttsize_only = apu_host();
        gttsize_only.amdgpu_gttsize_mib = Some(98_304);

        for (what, host) in [
            ("a disagreeing pair", inconsistent),
            ("the page limit alone", pages_only),
            ("gttsize alone", gttsize_only),
            // The arm that reports neither parameter capping: a modprobe.d option is
            // invisible here, so this is the host the caveat matters most on,
            // and it is the arm an earlier gate left without one.
            ("neither parameter", apu_host()),
        ] {
            let evidence = check_25_apu_unified_memory(&host, "").evidence.join("\n");
            assert!(
                evidence.contains(CMDLINE) && evidence.contains(MODPROBE_DIR),
                "{what}: the reading has to be labelled as the boot command line and the \
                 module-option gap named: {evidence}"
            );
        }
    }

    /// The evidence does not tell users a sysfs write can move the ceiling.
    ///
    /// It cannot. `ttm_tt_populate` is the only live reader of
    /// `ttm.pages_limit` and treats it as a soft swap-out threshold -- its loop
    /// breaks when `ttm_global_swapout` finds nothing to swap and the populate
    /// proceeds -- while the GTT aperture and KFD's `max_ttm_mem_limit` are
    /// both fixed at init. This entry claimed the opposite for several rounds,
    /// so the retraction is pinned here rather than left to the comment above
    /// the evidence line.
    #[test]
    fn the_evidence_does_not_claim_a_live_sysfs_override() {
        let mut host = apu_host();
        host.amdgpu_gttsize_mib = Some(98_304);
        host.ttm_pages_limit = Some(8_388_608);
        let evidence = check_25_apu_unified_memory(&host, "").evidence.join("\n");
        for wrong in [
            "set live",
            "corrected",
            "narrowed live",
            "after boot",
            "changes the ceiling",
        ] {
            assert!(
                !evidence.contains(wrong),
                "the live-override claim was retracted as wrong against upstream TTM and KFD, \
                 so {wrong:?} must not come back: {evidence}"
            );
        }
    }

    /// The two amdkfd SVM lines are different faults, and the log detector
    /// has to tell them apart the way the paste table already does.
    ///
    /// `already allocated by SVM` is `pr_err` in `kfd_ioctl_alloc_memory_of_gpu`
    /// reporting an address collision; `SVM mapping failed` is `pr_info` in
    /// `svm_range_new` reporting a refused reservation. Scored as one, an APU
    /// whose log held only the collision line reached a verdict on its own and
    /// was told a reservation had been refused against its memory ceiling --
    /// a cause it had no evidence for.
    #[test]
    fn a_collision_line_in_the_log_corroborates_but_does_not_convict() {
        const COLLISION: &str =
            "[ 1234.567890] amdgpu: Address: 0x7f0000000000 already allocated by SVM";
        const REFUSAL: &str =
            "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit";

        // The collision line alone, on a host with nothing else wrong beyond
        // having set neither parameter (15). 30 + 15 is under the threshold.
        let mut e = apu_host();
        e.dmesg_amdgpu_tail = vec![COLLISION.to_owned()];
        let collision_only = check_25_apu_unified_memory(&e, "");
        assert!(
            collision_only.score < MIN_SCORE_FOR_MATCH,
            "an address collision is corroboration, not a verdict: {collision_only:?}"
        );
        let evidence = collision_only.evidence.join("\n");
        assert!(
            evidence.contains(COLLISION) && evidence.contains("address collision"),
            "the line is still evidence and must still be quoted and named: {evidence}"
        );
        assert!(
            !evidence.contains("a reservation was refused"),
            "nothing here shows a reservation was refused against the memory ceiling: {evidence}"
        );

        // The refusal line on the identical host does convict, and says why.
        e.dmesg_amdgpu_tail = vec![REFUSAL.to_owned()];
        let refusal = check_25_apu_unified_memory(&e, "");
        assert!(
            refusal.score >= MIN_SCORE_FOR_MATCH,
            "the driver's own refusal is a cause: {refusal:?}"
        );
        assert!(
            refusal.score > collision_only.score,
            "the refusal must outweigh the collision, not merely match it: {} vs {}",
            refusal.score,
            collision_only.score
        );
        assert!(
            refusal
                .evidence
                .join("\n")
                .contains("a reservation was refused"),
            "the causal sentence belongs to this line only: {:?}",
            refusal.evidence
        );

        // A log holding both reports the stronger one rather than whichever
        // the probe happened to keep first.
        e.dmesg_amdgpu_tail = vec![COLLISION.to_owned(), REFUSAL.to_owned()];
        let both = check_25_apu_unified_memory(&e, "");
        assert_eq!(
            both.score, refusal.score,
            "with both lines present the refusal governs: {both:?}"
        );
    }

    /// Below [`MIN_RAM_GIB_FOR_RECOMMENDATION`] there is no pair to recommend,
    /// and the plan says so instead of inventing one.
    ///
    /// Three quarters of a small machine is above the kernel's own ceiling, so
    /// the figure the old code produced was not merely generous but unusable:
    /// a 4 GiB host was told to ask for a 3 GiB aperture when
    /// `RAM - RAM/64 - 1.5 GiB` leaves it about 2.4 GiB, so the reboot would
    /// have bought the user the same `SVM mapping failed` they came in with.
    #[test]
    fn a_host_too_small_to_tune_is_told_so_rather_than_given_a_figure() {
        // Solving 0.75 * R = R - R/64 - 1.5 gives R = 6.4 exactly, so the
        // rejections split into two kinds and the test keeps them apart rather
        // than claiming one reason for both.
        const BREAK_EVEN_GIB: f64 = 6.4;

        // Below the break-even the floor is forced: three quarters really is
        // more than the kernel will hand out, so any figure here would be
        // refused by the very limit the user came in about.
        for ram_gib in [2.0, 4.0, 6.0] {
            assert_eq!(
                recommended_limits(ram_gib),
                None,
                "{ram_gib} GiB is below the floor and must yield no pair"
            );
            // The driver's ceiling, taken from the shared model rather than
            // from a flat copy of one of its two branches: at 2 GiB the kernel
            // halves instead of subtracting, and a second copy here would have
            // asserted the band claim against a formula the kernel does not
            // use on that host.
            let kernel_limit_gib = kernel_host_memory_ceiling_gib(ram_gib);
            assert!(
                ram_gib * RECOMMENDED_GTT_SHARE_OF_RAM > kernel_limit_gib,
                "{ram_gib} GiB: below the break-even the share must genuinely exceed the \
                 kernel's {kernel_limit_gib} GiB ceiling"
            );
        }

        // Between the break-even and the floor the arithmetic would allow a
        // figure, and the floor declines anyway. That is a judgement, not a
        // derivation, so it is asserted as one: the headroom here is a fraction
        // of a GiB against a ceiling the kernel recomputes from whatever RAM
        // the carve-out and the rest of the system leave, and a recommendation
        // that close to the limit would be advice to reboot into the same
        // failure. Pinned so that moving the floor has to be deliberate.
        for ram_gib in [BREAK_EVEN_GIB, 7.0, 7.9] {
            assert_eq!(
                recommended_limits(ram_gib),
                None,
                "{ram_gib} GiB is below the floor and must yield no pair"
            );
            let kernel_limit_gib = kernel_host_memory_ceiling_gib(ram_gib);
            let share_gib = ram_gib * RECOMMENDED_GTT_SHARE_OF_RAM;
            let headroom = kernel_limit_gib - share_gib;
            assert!(
                (0.0..1.0).contains(&headroom),
                "{ram_gib} GiB: this band is rejected as margin, so the arithmetic must in fact \
                 permit it but only barely -- headroom was {headroom} GiB"
            );
        }

        // And it is a floor, not a ban: the first supported size still works.
        assert!(recommended_limits(MIN_RAM_GIB_FOR_RECOMMENDATION).is_some());

        // The entry still fires on such a host -- the SVM failure is real --
        // but the plan it carries must not name an aperture.
        let mut e = apu_host();
        e.system_ram_gib = Some(4.0);
        e.dmesg_amdgpu_tail = vec![
            "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                .to_owned(),
        ];
        let finding = check_25_apu_unified_memory(&e, "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        let fix = finding.fix.expect("a matched finding carries a fix");

        assert!(
            !fix.commands.iter().any(|c| c.contains("gttsize=3072"))
                && !fix
                    .commands
                    .iter()
                    .any(|c| c.contains("ttm.pages_limit=786432")),
            "three quarters of 4 GiB is above this host's own ceiling and must not be \
             recommended: {:?}",
            fix.commands
        );
        // Nor may it be passed off as "RAM could not be read": it was read, and
        // the answer was small.
        assert!(
            !fix.commands.iter().any(|c| c.contains("could not be read")),
            "the RAM was read here, so the unknown-RAM plan must not be used: {:?}",
            fix.commands
        );
        assert!(
            fix.summary.contains("4.0 GiB of usable RAM")
                && fix.summary.contains("no amdgpu.gttsize is recommended"),
            "the plan has to say why it recommends nothing: {}",
            fix.summary
        );
        // A plan that edits nothing must not ask for the things an edit needs,
        // nor walk the user through making one.
        assert!(
            !fix.needs_sudo && !fix.needs_reboot,
            "nothing is being changed, so neither sudo nor a reboot is required: {fix:?}"
        );
        assert!(
            !fix.commands
                .iter()
                .any(|c| c.contains("update-grub") || c.contains("$EDITOR")),
            "the summary says there is nothing to edit, so the commands must not edit: {:?}",
            fix.commands
        );
    }

    /// The plan that edits nothing carries no verify step and no note that
    /// describes an edit.
    ///
    /// `notes` and `verify` used to be built once below the three-way match,
    /// for all three outcomes alike, so the branch whose own commands say
    /// "there is nothing to edit here" went on to describe the edit: a note
    /// reading "the GTT aperture the commands above set ... is the figure to
    /// raise for a larger model", when the commands above set no figure; a
    /// note reading "if the failure persists after this change", when no
    /// change was made; and a verify step grepping `/proc/cmdline` for exactly
    /// the two parameters the plan had just told the user not to set.
    ///
    /// The edit-GRUB branch is driven in the same test, because the property
    /// is a difference between the two and asserting it on one side only would
    /// pass on a plan that carried nothing anywhere.
    #[test]
    fn the_no_edit_plan_carries_no_verify_and_no_note_about_an_edit() {
        // Phrases that are true only of a plan that changes something. Written
        // out rather than derived from the notes under test: a check that
        // pulled its needles out of the same strings it inspects passes
        // whatever those strings say.
        const DESCRIBES_AN_EDIT: &[&str] = &[
            "the commands above set",
            "persists after this change",
            "the figure to raise for a larger model",
        ];

        fn plan_for(ram_gib: f64) -> Fix {
            let mut e = apu_host();
            e.system_ram_gib = Some(ram_gib);
            e.dmesg_amdgpu_tail = vec![
                "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                    .to_owned(),
            ];
            let finding = check_25_apu_unified_memory(&e, "");
            assert!(
                finding.score >= MIN_SCORE_FOR_MATCH,
                "{ram_gib}: {finding:?}"
            );
            finding.fix.expect("a matched finding carries a fix")
        }

        // 4 GiB: below the floor, so no figure is offered and nothing is
        // edited.
        let no_edit = plan_for(4.0);
        assert!(
            no_edit.verify.is_empty(),
            "nothing was changed, so there is nothing to read back: {}",
            no_edit.verify
        );
        for note in &no_edit.notes {
            for phrase in DESCRIBES_AN_EDIT {
                assert!(
                    !note.contains(phrase),
                    "the no-edit plan's notes describe an edit it did not make (`{phrase}`): \
                     {note}"
                );
            }
        }
        // It is not left with nothing to say, though: the carve-out is the one
        // lever such a host still has, and the summary points at it.
        assert!(
            no_edit
                .notes
                .iter()
                .any(|n| n.contains("UMA Frame Buffer Size")),
            "the carve-out is still the advice worth giving here: {:?}",
            no_edit.notes
        );

        // 128 GiB: a figure is offered, GRUB is edited, and both the verify
        // step and the edit-describing notes belong.
        let edits = plan_for(128.0);
        assert_eq!(
            edits.verify,
            crate::fix::APU_UNIFIED_MEMORY_VERIFY,
            "the editing plan has to tell the user how to check the edit took"
        );
        assert!(
            edits
                .notes
                .iter()
                .any(|n| n.contains("the figure to raise for a larger model")),
            "the editing plan keeps the note about the figure it set: {:?}",
            edits.notes
        );
    }

    /// fix-25's verify line must mean BOTH parameters, run in `/bin/sh`
    /// against a planted command line.
    ///
    /// It was one `grep -o` with a `\|` alternation, which exits 0 when
    /// **either** parameter is present. A user whose GRUB edit landed only
    /// `amdgpu.gttsize` -- a typo, a distro dropping the other token -- ran
    /// the plan's own check after rebooting and was shown a clean result, with
    /// nothing distinguishing the one line it printed from the two they were
    /// told to expect. "Only one of the pair is set" is a fault this very
    /// entry reports in its `(Some, None)` and `(None, Some)` arms.
    ///
    /// Run rather than read: the defect is the exit status of a shell
    /// pipeline, which an assertion about the string could only restate.
    /// `/proc/cmdline` is substituted for a temporary file so the line under
    /// test is otherwise the shipped one, character for character.
    #[cfg(unix)]
    #[test]
    fn the_apu_verify_line_passes_only_when_both_parameters_are_set() {
        fn exits_zero(cmdline: &str) -> (bool, String) {
            let dir = tempfile::tempdir().expect("a temporary directory");
            let planted = dir.path().join("cmdline");
            std::fs::write(&planted, format!("{cmdline}\n")).expect("the cmdline is planted");
            let line = crate::fix::APU_UNIFIED_MEMORY_VERIFY
                .replace("/proc/cmdline", &planted.display().to_string());
            let out = std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg(&line)
                .output()
                .expect("/bin/sh runs");
            (
                out.status.success(),
                String::from_utf8_lossy(&out.stdout).into_owned(),
            )
        }

        let (ok, printed) = exits_zero(
            "BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1p2 ro amdgpu.gttsize=24576 \
             ttm.pages_limit=6291456",
        );
        assert!(ok, "both parameters set must pass: {printed}");
        assert!(
            printed.contains("amdgpu.gttsize=24576") && printed.contains("ttm.pages_limit=6291456"),
            "the check prints the figures for the user to read back: {printed}"
        );

        // The out-of-tree amdgpu-dkms spelling is the same pass.
        let (ok, printed) =
            exits_zero("BOOT_IMAGE=/vmlinuz amdgpu.gttsize=24576 amdttm.pages_limit=6291456");
        assert!(ok, "amdttm.pages_limit is the same parameter: {printed}");

        // Either one alone is the case that used to pass and must not.
        let (ok, printed) = exits_zero("BOOT_IMAGE=/vmlinuz root=/dev/sda1 amdgpu.gttsize=24576");
        assert!(
            !ok,
            "only amdgpu.gttsize took, so the check must fail rather than report success: \
             {printed}"
        );
        let (ok, printed) =
            exits_zero("BOOT_IMAGE=/vmlinuz root=/dev/sda1 ttm.pages_limit=6291456");
        assert!(!ok, "only ttm.pages_limit took: {printed}");
        let (ok, _) = exits_zero("BOOT_IMAGE=/vmlinuz root=/dev/sda1 quiet splash");
        assert!(!ok, "neither parameter set must fail");
    }

    /// The diagnose-side plan and the `rocm fix` recipe check the same thing.
    ///
    /// `fix-25` is print-only, so `acting_fix_ids()` does not see it and the
    /// automated "two copies must agree" gate never looks at it; its
    /// `commands` legitimately differ by host RAM, so it is correctly absent
    /// from `SAME_PLAN_IDS` too. `verify` is the one part of the plan that is
    /// host-independent, and without this a fix applied to one copy only would
    /// pass the whole suite.
    #[test]
    fn the_apu_unified_memory_verify_matches_the_catalog_copy() {
        let (catalog_verify, _, _) =
            crate::fix::recipe_verify_notes_and_run_commands(APU_UNIFIED_MEMORY_FIX_ID)
                .expect("fix-25-apu-unified-memory is in the recipe catalog");
        let mut e = apu_host();
        e.amdgpu_gttsize_mib = Some(98_304);
        e.ttm_pages_limit = Some(8_388_608);
        let fix = check_25_apu_unified_memory(&e, "")
            .fix
            .expect("an inconsistent pair builds a Fix");
        assert_eq!(
            fix.verify, catalog_verify,
            "the verify line for fix-25-apu-unified-memory diverged between `diagnose` and \
             `rocm fix`"
        );
    }

    /// A paste that names only the two parameters cannot diagnose an
    /// untouched machine, whatever its structural score.
    ///
    /// The sibling `a_cmdline_paste_alone_cannot_reach_the_threshold_by_summing`
    /// drives the one host where the structural score is 0 -- a consistent
    /// pair -- so lowering the two parameter-name weights from 25 to 20 was
    /// enough to make it pass while leaving every other host exposed. An
    /// integrated GPU with neither parameter set is the commonest real state
    /// and scores 15 before the keyword table is consulted, so the same paste
    /// reached 15 + 20 + 20 = 55 there and handed a healthy machine the
    /// GRUB-editing, reboot-requiring plan.
    #[test]
    fn an_untuned_apu_given_only_the_parameter_names_is_not_diagnosed() {
        // Neither parameter set, nothing in the log: the `(None, None)` arm
        // and nothing else.
        let untuned = apu_host();
        // Exactly what a user researching the problem pastes: the entry's own
        // advice, or a forum post, naming both parameters and no failure.
        let names_only = "I read that I should set amdgpu.gttsize and ttm.pages_limit -- \
                          is that right for this box?";
        let finding = check_25_apu_unified_memory(&untuned, names_only);
        // The literal is the `(None, None)` arm's own weight, written out
        // rather than read back from the arm, so that moving either the arm or
        // the keyword weights has to fail here instead of staying in sync with
        // itself.
        assert_eq!(
            finding.score, 15,
            "the parameter names must add nothing to a paste that reports no failure: {finding:?}"
        );
        assert!(
            finding.score < MIN_SCORE_FOR_MATCH,
            "an untouched machine whose owner typed the parameter names must not be diagnosed: \
             {finding:?}"
        );

        // The single-parameter arms carry 25, so they were over the line too.
        let mut one_set = apu_host();
        one_set.amdgpu_gttsize_mib = Some(24_576);
        assert!(
            check_25_apu_unified_memory(&one_set, names_only).score < MIN_SCORE_FOR_MATCH,
            "25 + 40 cleared the threshold on a host whose paste reports no failure either"
        );

        // And the anchor opens: the same paste beside a real refusal still
        // counts the parameter names, so the fix withholds rather than deletes
        // them. One failure phrase, not two -- `keyword_score` keeps the top
        // two hits, so a paste naming both refusal lines would fill both slots
        // itself and prove nothing about the parameter names.
        let with_failure = format!("{names_only}\namdgpu: SVM mapping failed");
        let matched = check_25_apu_unified_memory(&untuned, &with_failure);
        assert!(
            matched.score >= MIN_SCORE_FOR_MATCH,
            "a real refusal still matches: {matched:?}"
        );
        assert!(
            matched
                .evidence
                .iter()
                .any(|line| line.contains("kernel parameter")),
            "behind the anchor the parameter names are still scored as corroboration: {:?}",
            matched.evidence
        );

        // The collision line is not an anchor. It is corroboration in the
        // keyword table and in `svm_evidence` alike, so letting it admit 20
        // more points would make it proof after all.
        let collision = format!("{names_only}\namdgpu: Address: 0x7f00 already allocated by SVM");
        assert!(
            check_25_apu_unified_memory(&untuned, &collision).score < MIN_SCORE_FOR_MATCH,
            "an address collision plus the parameter names is not a refused reservation"
        );
    }

    /// A consistent pair that is simply too small scores nothing, and the
    /// entry says which question it answered rather than letting "they agree"
    /// be read as "the size is right".
    ///
    /// See the `(Some, Some)` arm for why this is stated rather than scored:
    /// there is no honest threshold separating a deliberately conservative
    /// aperture from a mistaken one, so scoring it would fire on correctly
    /// configured hosts.
    #[test]
    fn a_consistent_but_small_pair_scores_nothing_and_the_entry_says_so() {
        // 2 GiB of aperture on a 128 GiB machine, and the page limit covers it
        // exactly. Nothing here is inconsistent, so nothing is reported.
        let mut e = apu_host();
        e.amdgpu_gttsize_mib = Some(2048);
        e.ttm_pages_limit = Some(2048 * TTM_PAGES_PER_MIB);
        let quiet = check_25_apu_unified_memory(&e, "");
        assert_eq!(
            quiet.score, 0,
            "a self-consistent pair must not fire on its own: {quiet:?}"
        );

        // When something else does bring the entry up, the evidence has to
        // carry the limit in its own words rather than imply approval.
        e.dmesg_amdgpu_tail = vec![
            "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                .to_owned(),
        ];
        let finding = check_25_apu_unified_memory(&e, "");
        assert!(finding.score >= MIN_SCORE_FOR_MATCH, "{finding:?}");
        let agreed = finding
            .evidence
            .iter()
            .find(|line| line.contains("the page limit covers the aperture"))
            .unwrap_or_else(|| panic!("the consistent-pair line is missing: {finding:?}"));
        assert!(
            agreed.contains("does not judge whether 2 GiB is enough"),
            "the line must name the size it declined to judge: {agreed}"
        );
        assert!(
            agreed.contains("not something this check reports"),
            "the line must say a too-small consistent pair is out of scope: {agreed}"
        );
    }

    /// The SVM failure reaches the report, and its absence is reported as
    /// "not in the window that was read" rather than as "it never happened".
    #[test]
    fn an_svm_mapping_failure_is_reported_and_its_absence_is_qualified() {
        let mut e = apu_host();
        e.dmesg_amdgpu_tail = vec![
            "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit"
                .to_owned(),
        ];
        let finding = check_25_apu_unified_memory(&e, "");
        assert!(
            finding.score >= MIN_SCORE_FOR_MATCH,
            "the kernel's own SVM failure is enough on its own: {finding:?}"
        );
        assert!(
            finding
                .evidence
                .iter()
                .any(|line| line.contains("SVM mapping failed, exceeds resident system memory")),
            "the matched kernel line must be quoted: {:?}",
            finding.evidence
        );

        // This line alone clears the match threshold, so it alone can carry a
        // plan that rewrites the aperture -- while the ceiling the reservation
        // was refused against is derived from the RAM the kernel reports as
        // usable, not from
        // `amdgpu.gttsize`. The evidence therefore has to say that the
        // connection is not shown, and name the other things that are refused
        // the same way, or the report asserts a cause it cannot support.
        let svm = finding
            .evidence
            .iter()
            .find(|line| line.contains("SVM mapping failure"))
            .expect("the SVM verdict is always stated");
        assert!(
            svm.contains("does not on its own show"),
            "the attribution to the aperture parameters must be qualified: {svm}"
        );
        for other in ["mmap", "holding KFD memory", "BIOS carve-out"] {
            assert!(
                svm.contains(other),
                "the other causes that are refused the same way must be named ({other}): {svm}"
            );
        }
        let notes = &finding.fix.as_ref().expect("a fix").notes;
        assert!(
            notes
                .iter()
                .any(|note| note.contains("Raising the aperture does not move that ceiling")),
            "the plan must say what to look at when it does not clear the failure: {notes:?}"
        );

        // Without it, the finding says where it looked and does not claim the
        // machine never failed.
        let mut clean = apu_host();
        clean.amdgpu_gttsize_mib = Some(98_304);
        clean.ttm_pages_limit = Some(8_388_608);
        let qualified = check_25_apu_unified_memory(&clean, "");
        let window = qualified
            .evidence
            .iter()
            .find(|line| line.contains("SVM mapping failure"))
            .expect("the log verdict is always stated");
        assert!(
            window.contains("recent kernel log")
                && window.contains(&crate::examine::DMESG_LINES_SCANNED.to_string())
                && window.contains("would not be seen here"),
            "the absence has to be bounded by the window that was read: {window}"
        );
    }

    /// With more than one hit of the same kind in the window, the **newest**
    /// line is the one quoted.
    ///
    /// `dmesg_amdgpu_tail` is oldest-to-newest, and the evidence sentence asks
    /// the reader to go and find this line in their own log: a host that has
    /// been failing for days would otherwise be shown a timestamp from the
    /// start of the window rather than from the run that brought them here.
    ///
    /// Each line carries its own timestamp literal, and the kinds are planted
    /// in both orders, so neither "first match" nor "last line of the window"
    /// can pass by accident: for `MappingFailed` the newest is not the last
    /// line in the vector, and for `AlreadyAllocated` it is not the first.
    #[test]
    fn the_newest_line_of_the_reported_kind_is_the_one_quoted() {
        let old_fail = "[ 100.000001] amdgpu: SVM mapping failed, exceeds resident system \
                        memory limit";
        let new_fail = "[ 900.000009] amdgpu: SVM mapping failed, exceeds resident system \
                        memory limit";
        let old_busy = "[ 200.000002] amdgpu: Address: 0x7f00 already allocated by SVM";
        let new_busy = "[ 800.000008] amdgpu: Address: 0x7f88 already allocated by SVM";

        // Two refusals and a collision after them: the refusal still wins on
        // kind, and the newest refusal is the one quoted.
        let mut failing = apu_host();
        failing.dmesg_amdgpu_tail = vec![
            old_fail.to_owned(),
            new_fail.to_owned(),
            new_busy.to_owned(),
        ];
        let quoted = check_25_apu_unified_memory(&failing, "")
            .evidence
            .iter()
            .find(|line| line.contains("SVM mapping failure"))
            .expect("the log verdict is always stated")
            .clone();
        assert!(
            quoted.contains("900.000009") && !quoted.contains("100.000001"),
            "the newest refusal must be the one quoted: {quoted}"
        );

        // Collisions only: the newest of those, which is not the first match.
        let mut colliding = apu_host();
        colliding.amdgpu_gttsize_mib = Some(98_304);
        colliding.ttm_pages_limit = Some(8_388_608);
        colliding.dmesg_amdgpu_tail = vec![old_busy.to_owned(), new_busy.to_owned()];
        let quoted = check_25_apu_unified_memory(&colliding, "")
            .evidence
            .iter()
            .find(|line| line.contains("already allocated by SVM"))
            .expect("the collision verdict is stated when there is one")
            .clone();
        assert!(
            quoted.contains("800.000008") && !quoted.contains("200.000002"),
            "the newest collision must be the one quoted: {quoted}"
        );
    }

    /// A host with no integrated GPU, neither parameter set and a clean log is
    /// not given unified-memory advice at all, and this entry never fires off
    /// bare-metal Linux.
    #[test]
    fn an_ordinary_discrete_linux_host_is_told_nothing_about_unified_memory() {
        let mut e = linux_base();
        e.has_discrete_amd = true;
        e.system_ram_gib = Some(64.0);
        assert_eq!(check_25_apu_unified_memory(&e, "").score, 0);

        let report = diagnose(&e, "");
        assert!(
            report
                .matched
                .iter()
                .all(|d| d.id != crate::diagnose::APU_UNIFIED_MEMORY_FIX_ID),
            "{:?}",
            report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
        );

        // The same facts on WSL2 reach no unified-memory entry either: the
        // distro's own kernel command line does not govern a /dev/dxg GPU.
        let mut wsl = crate::diagnose::test_support::wsl_base();
        wsl.has_apu = true;
        wsl.amdgpu_gttsize_mib = Some(98_304);
        wsl.ttm_pages_limit = Some(8_388_608);
        let report = diagnose(&wsl, "");
        assert!(
            report
                .matched
                .iter()
                .all(|d| d.id != crate::diagnose::APU_UNIFIED_MEMORY_FIX_ID),
            "{:?}",
            report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
        );
    }

    /// A paste that only names the two parameters is not a fault report.
    ///
    /// `keyword_score` keeps the top two weights and sums them, so two entries
    /// at 25 reach `MIN_SCORE_FOR_MATCH` exactly. Both of these match the
    /// output of `cat /proc/cmdline` -- the first command this entry's own plan
    /// tells the user to run -- so a healthy machine whose owner pasted it
    /// matched and was handed the GRUB-editing remediation. The same defect
    /// `KEYWORDS_VLLM_EXTENSION_LOAD` was fixed for, and the same test shape.
    ///
    /// This drives the one host where the structural score is 0, so lowering
    /// the weights to 20 was enough to make it pass. It was not enough for any
    /// other host, which is why the two entries now also sit behind
    /// `apu_unified_memory_anchor_pattern` and why
    /// `an_untuned_apu_given_only_the_parameter_names_is_not_diagnosed` exists
    /// beside this one.
    #[test]
    fn a_cmdline_paste_alone_cannot_reach_the_threshold_by_summing() {
        let mut healthy = apu_host();
        // Consistent pair and a clean log: the structural arms contribute 0, so
        // whatever is left is the keyword table on its own.
        healthy.amdgpu_gttsize_mib = Some(98_304);
        healthy.ttm_pages_limit = Some(25_165_824);
        let cmdline = "BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1p2 ro quiet splash \
                       amdgpu.gttsize=98304 ttm.pages_limit=25165824";
        let finding = check_25_apu_unified_memory(&healthy, cmdline);
        assert!(
            finding.score < MIN_SCORE_FOR_MATCH,
            "a cmdline paste from a healthy machine must not reach a verdict: {finding:?}"
        );
        // Beside something that names an actual failure it still carries.
        let with_failure = format!(
            "{cmdline}\namdgpu: SVM mapping failed, exceeds resident \
             system memory limit"
        );
        assert!(
            check_25_apu_unified_memory(&healthy, &with_failure).score >= MIN_SCORE_FOR_MATCH,
            "the parameters must still add to a real failure report"
        );
    }

    /// The anchor admits the kernel's refusal, refuses the address collision,
    /// and carries nothing a regex would reinterpret.
    ///
    /// **It does not pin that the pattern is built from `examine`'s constants,
    /// and the earlier name said it did.** `pattern.contains(...)` is equally
    /// true of a hand-typed copy of the same words, so swapping the constants
    /// back for literals leaves this green -- confirmed by mutation. There is
    /// no assertion that would catch it either: a test can only compare text
    /// with text, and the two are the same text until the kernel's wording
    /// changes. The single-definition property is held by the code reading
    /// `crate::examine`'s constants directly, which review can see and a test
    /// cannot.
    ///
    /// What is pinned here is behaviour. The resident-limit refusal anchors
    /// the bare parameter names and the collision phrase does not, driven
    /// through the public entry point; and both phrases are plain lower-case
    /// text. That last check is not incidental: the pattern is compiled by
    /// `symptom_matches`, so a phrase that acquired a `(` or a `*` would either
    /// stop meaning what it says or fail to compile at all, and
    /// `Regex::new(...).is_ok_and(...)` swallows the second silently.
    #[test]
    fn the_anchor_gate_admits_the_refusal_and_refuses_the_collision() {
        let pattern = apu_unified_memory_anchor_pattern();
        assert!(
            pattern.contains(crate::examine::SVM_MAPPING_FAILED)
                && pattern.contains(crate::examine::SVM_RESIDENT_LIMIT_EXCEEDED),
            "the anchor must quote both halves of the kernel's line: {pattern}"
        );
        assert!(
            !pattern.contains(crate::examine::SVM_ALREADY_ALLOCATED),
            "an address collision must not anchor the bare parameter names: {pattern}"
        );
        for phrase in [
            crate::examine::SVM_MAPPING_FAILED,
            crate::examine::SVM_RESIDENT_LIMIT_EXCEEDED,
        ] {
            assert!(
                phrase
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c == ' ' || c == ','),
                "the phrase goes straight into a regex and must carry no metacharacter and no \
                 upper case: {phrase}"
            );
        }
        // And it is a real gate, driven through the public entry point: the
        // resident-limit half alone anchors, the collision phrase alone does
        // not.
        let mut healthy = apu_host();
        healthy.amdgpu_gttsize_mib = Some(98_304);
        healthy.ttm_pages_limit = Some(25_165_824);
        let parameters = "amdgpu.gttsize=98304 ttm.pages_limit=25165824";
        assert!(
            check_25_apu_unified_memory(
                &healthy,
                &format!("{parameters} exceeds resident system memory limit"),
            )
            .score
                >= MIN_SCORE_FOR_MATCH,
            "the resident-limit half must anchor on its own"
        );
        assert!(
            check_25_apu_unified_memory(
                &healthy,
                &format!("{parameters} already allocated by svm")
            )
            .score
                < MIN_SCORE_FOR_MATCH,
            "a collision must not anchor the bare parameter names"
        );
    }

    /// Each single-parameter arm, on the host it exists for.
    ///
    /// Both were driven only by the discrete-host test, which exists to prove
    /// they score 0 there -- so neither arm's score or wording was pinned on an
    /// APU. Driving `(Some, None)` with a `gttsize` below half of usable RAM
    /// is what shows the message had to change: TTM's default does not "decide
    /// instead" there, because the smaller of the two figures governs and that
    /// is `gttsize` itself.
    #[test]
    fn each_single_parameter_arm_is_pinned_on_the_apu_it_is_for() {
        // 128 GiB usable RAM, so TTM's default is about 64 GiB; this asks for 32.
        let mut gttsize_only = apu_host();
        gttsize_only.amdgpu_gttsize_mib = Some(32_768);
        let finding = check_25_apu_unified_memory(&gttsize_only, "");
        assert_eq!(finding.score, 25, "{finding:?}");
        let evidence = finding
            .evidence
            .iter()
            .find(|line| line.contains("amdgpu.gttsize=32768"))
            .expect("the arm states what it found");
        assert!(
            evidence.contains("the smaller of the two is what the aperture ends up being"),
            "a gttsize under half of RAM governs itself, so TTM must not be named as deciding: \
             {evidence}"
        );

        let mut pages_only = apu_host();
        pages_only.ttm_pages_limit = Some(8_388_608);
        let finding = check_25_apu_unified_memory(&pages_only, "");
        assert_eq!(finding.score, 25, "{finding:?}");
        assert!(
            finding
                .evidence
                .iter()
                .any(|line| line.contains("allows at most 32768 MiB")),
            "the arm has to convert the page limit it found: {:?}",
            finding.evidence
        );
    }

    /// The parameters on a machine with no integrated GPU say nothing about it.
    ///
    /// A discrete card allocates from its own VRAM, so `amdgpu.gttsize` and
    /// `ttm.pages_limit` left on such a host's cmdline -- copied from another
    /// machine, or outliving the APU they were set for -- are not a fault of
    /// its, and an SVM reservation that failed there failed for another reason.
    /// The sibling above only exercises the host that set *neither*, which the
    /// early return covered on its own; this drives each of the other three
    /// `(gttsize, pages_limit)` arms, which scored on any host and handed a
    /// discrete machine a plan to resize an aperture it does not use.
    #[test]
    fn a_discrete_host_carrying_the_parameters_is_not_given_an_apu_plan() {
        let discrete = |gttsize, pages_limit| {
            let mut e = linux_base();
            e.has_discrete_amd = true;
            e.has_apu = false;
            e.system_ram_gib = Some(64.0);
            e.amdgpu_gttsize_mib = gttsize;
            e.ttm_pages_limit = pages_limit;
            // The log an APU would be scored 50 for -- the refusal, which is
            // `SVM_MAPPING_FAILED_LOG_SCORE`, not the 30 the address-collision
            // line is worth. The gate has to hold against the strongest log
            // signal there is, so the stronger of the two phrases is the one
            // worth planting here.
            e.dmesg_amdgpu_tail =
                vec!["amdgpu: SVM mapping failed, exceeds resident system memory limit".to_owned()];
            e
        };
        // Inconsistent pair, gttsize alone, pages_limit alone: every arm that
        // used to score without asking whose GPU it was.
        for (gttsize, pages_limit) in [
            (Some(98_304), Some(1_048_576)),
            (Some(98_304), None),
            (None, Some(1_048_576)),
        ] {
            let e = discrete(gttsize, pages_limit);
            let diagnosis = check_25_apu_unified_memory(&e, "");
            assert_eq!(
                diagnosis.score, 0,
                "{gttsize:?}/{pages_limit:?}: {diagnosis:?}"
            );
            let report = diagnose(&e, "");
            assert!(
                report
                    .matched
                    .iter()
                    .all(|d| d.id != crate::diagnose::APU_UNIFIED_MEMORY_FIX_ID),
                "{gttsize:?}/{pages_limit:?}: {:?}",
                report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
            );
        }
        // The same inconsistent pair on an APU is the fault this entry exists
        // for, so the gate above is scoping and not a blanket silence.
        let mut apu = discrete(Some(98_304), Some(1_048_576));
        apu.has_apu = true;
        apu.has_discrete_amd = false;
        assert!(
            check_25_apu_unified_memory(&apu, "").score > 0,
            "the gate must not silence the host this entry is for"
        );
    }

    /// An APU that has set neither parameter is advised, but only advised: the
    /// entry stays below the match threshold on that alone, because a default
    /// aperture is a tuning opportunity, not a fault.
    #[test]
    fn an_untuned_apu_is_advised_without_being_told_it_is_broken() {
        let finding = check_25_apu_unified_memory(&apu_host(), "");
        assert!(
            finding.score > 0 && finding.score < MIN_SCORE_FOR_MATCH,
            "an untuned APU is advice, not a diagnosis: {finding:?}"
        );
        // The user's own paste of the kernel line is what turns it into one.
        let matched = check_25_apu_unified_memory(
            &apu_host(),
            "amdgpu: SVM mapping failed, exceeds resident system memory limit",
        );
        assert!(
            matched.score >= MIN_SCORE_FOR_MATCH,
            "the pasted kernel line must carry it over the threshold: {matched:?}"
        );
    }

    /// A kernel log nobody could read must not be reported as a kernel log that
    /// was read and held no failure.
    ///
    /// `kernel.dmesg_restrict=1` is the Debian/Ubuntu/Fedora default, so an
    /// unprivileged run meets this constantly: both readers refuse, the probe
    /// sets `kernel_log_unreadable`, and `dmesg_amdgpu_tail` is empty --
    /// exactly as it is on a healthy host whose log was read. That flag is the
    /// only thing that tells them apart.
    ///
    /// The literals are the point. Both sentences are spelled out here rather
    /// than built from the constants they come from, because a test that
    /// formats its expectation out of the thing it is pinning passes for every
    /// wording of it, including one that quietly goes back to claiming the
    /// window was scanned.
    #[test]
    fn an_unreadable_kernel_log_is_not_reported_as_a_log_with_no_failure() {
        let scanned = check_25_apu_unified_memory(&apu_host(), "");
        let scanned_evidence = scanned.evidence.join("\n");
        assert!(
            scanned_evidence.contains("no SVM mapping failure in the recent kernel log"),
            "a log that was read and held nothing says so: {scanned_evidence}"
        );

        let mut restricted = apu_host();
        restricted.kernel_log_unreadable = true;
        let unread = check_25_apu_unified_memory(&restricted, "");
        let unread_evidence = unread.evidence.join("\n");
        assert!(
            unread_evidence.contains("the recent kernel log could not be read"),
            "an unreadable log must say so: {unread_evidence}"
        );
        assert!(
            unread_evidence.contains("kernel.dmesg_restrict=1"),
            "and must name the usual reason, so the user can act on it: {unread_evidence}"
        );
        assert!(
            unread_evidence.contains("container"),
            "a container is refused the log even as root, so sudo alone is wrong advice there: \
             {unread_evidence}"
        );
        assert!(
            !unread_evidence.contains("no SVM mapping failure in the recent kernel log"),
            "it must not ALSO claim the window was scanned: {unread_evidence}"
        );
        // Evidence only: an unread log is the absence of evidence, so it must
        // not move the verdict in either direction.
        assert_eq!(
            unread.score, scanned.score,
            "an unreadable log scores the same as a clean one; only the wording differs"
        );
    }

    /// A machine that pairs an integrated GPU with a discrete AMD card is told
    /// that nothing read here is attributed to a device.
    ///
    /// `has_apu` and `has_discrete_amd` are independent scans, so both are true
    /// on such a host; the cmdline parameters are host-wide and the kernel log
    /// is matched by text, so the same `SVM mapping failed` line could have come
    /// from the discrete card. The entry still runs -- suppressing it would
    /// silence the machines where the APU's aperture really is the problem --
    /// but it must disclose that it cannot tell the two apart.
    #[test]
    fn a_host_with_both_an_apu_and_a_discrete_card_is_told_the_evidence_is_not_per_device() {
        let mut mixed = apu_host();
        mixed.has_discrete_amd = true;
        mixed.gpus.push(Gpu {
            gfx_target: "gfx1100".to_owned(),
            is_amd: true,
            is_apu: Some(false),
            ..Gpu::default()
        });
        mixed.dmesg_amdgpu_tail =
            vec!["amdgpu: SVM mapping failed, exceeds resident system memory limit".to_owned()];
        let finding = check_25_apu_unified_memory(&mixed, "");
        let evidence = finding.evidence.join("\n");
        assert!(
            evidence.contains("discrete AMD GPU as well as an integrated one"),
            "a mixed host must be told the evidence is not per-device: {evidence}"
        );
        assert!(
            evidence.contains("may have come from the discrete card"),
            "and what that means for this finding: {evidence}"
        );

        // The disclosure is for mixed hosts only: an APU-only host has nothing
        // to disambiguate and must not be handed a caveat about a card it does
        // not have.
        let alone = check_25_apu_unified_memory(&apu_host(), "");
        assert!(
            !alone
                .evidence
                .join("\n")
                .contains("discrete AMD GPU as well"),
            "an APU-only host gets no discrete-card caveat: {:?}",
            alone.evidence
        );
    }

    /// The three host-independent notes are one list, read by both the plan this
    /// module builds and the `rocm fix` recipe.
    ///
    /// Not an `assert_eq!` between two literals: the two call sites now read the
    /// same constant, so the equality is structural. What this pins is that they
    /// still do -- that neither side has been re-inlined, which is the only way
    /// they could drift again.
    #[test]
    fn the_apu_unified_memory_notes_are_shared_with_the_catalog_copy() {
        let mut e = apu_host();
        e.amdgpu_gttsize_mib = Some(98_304);
        e.ttm_pages_limit = Some(8_388_608);
        let fix = check_25_apu_unified_memory(&e, "")
            .fix
            .expect("an inconsistent pair produces a plan");
        assert_eq!(
            fix.notes,
            crate::fix::APU_UNIFIED_MEMORY_NOTES
                .iter()
                .map(|note| (*note).to_owned())
                .collect::<Vec<_>>(),
            "the GRUB plan's notes must be the shared list, not a second copy"
        );
        let catalog = crate::fix::recipe_verify_notes_and_run_commands(APU_UNIFIED_MEMORY_FIX_ID)
            .expect("fix-25-apu-unified-memory is in the recipe catalog");
        assert_eq!(
            catalog.1,
            crate::fix::APU_UNIFIED_MEMORY_NOTES,
            "the catalog recipe reads the same list as the diagnose-side plan"
        );
    }
}
