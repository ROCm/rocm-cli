// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The native Windows probes: the GPU query, the HIP SDK, the Adrenalin driver and
//! the MSVC redistributable.

use super::linux_gpus::{apu_verdict_from_target, classify_amd_marketing_name, gfx_is_apu_family};
use super::{Examination, Gpu};
use crate::command_capture::CommandCapture;
use crate::host_gpu::{AdapterVendor, VideoControllerAdapter, WindowsVideoRead};
use crate::probe_exec::{MEDIUM, ended_phrase, reported_rc, run};
use std::path::Path;
use std::time::Duration;

/// The `probe_failures` entry for a Windows read that could not list the GPUs:
/// the query failed, timed out or could not start. A query that answered with no
/// adapter is not a failure and leaves no entry.
const WINDOWS_GPUS_NOT_LISTED: &str = "Win32_VideoController query failed; cannot enumerate GPUs.";

/// The GPU list, from the video controller's answer held in `video`: the read
/// the host summary's adapter inventory takes too when
/// `Examination::probe_with_summary` made both, so those two share one query.
pub(super) fn probe_gpus_windows(e: &mut Examination, video: &WindowsVideoRead) {
    probe_gpus_windows_from(e, video.adapters().as_deref());
}

/// [`probe_gpus_windows`] for an answer already in hand. `None` is a controller
/// that could not be asked, which is a `probe_failures` entry; an empty list is
/// one that answered with no adapter, which is not.
fn probe_gpus_windows_from(e: &mut Examination, adapters: Option<&[VideoControllerAdapter]>) {
    let Some(adapters) = adapters else {
        e.probe_failures.push(WINDOWS_GPUS_NOT_LISTED.to_owned());
        return;
    };
    for adapter in adapters {
        let name = adapter.name.clone();
        let pnp = adapter.pnp_device_id.clone();
        if adapter.vendor == AdapterVendor::Nvidia {
            e.has_nvidia_gpu = true;
            e.gpus.push(Gpu {
                name,
                pci_id: pnp,
                is_amd: false,
                is_apu: Some(false),
                ..Gpu::default()
            });
            continue;
        }
        // The PNP id first, the marketing name only as a fallback -- tried in
        // that order, not computed eagerly and discarded, since the name match
        // is wasted work whenever the id resolves.
        //
        // `Win32_VideoController` hands us `PCI\VEN_1002&DEV_1636&...` in the
        // same row as the name, and the PCI-id table in the `gfx_target` module
        // answers for parts whose Windows name resolves nothing -- every gfx90c
        // Vega iGPU (Renoir / Lucienne / Cezanne / Barcelo) among them, which
        // Windows names only "AMD Radeon(TM) Graphics" (the name table knows
        // those codenames, but this string carries none). This probe used to drop
        // the id and ask the name alone, so a Renoir / Lucienne / Cezanne /
        // Barcelo laptop reported an empty `gfx_target` unless a HIP SDK was
        // installed for `hipInfo` to fill it in: exactly the host that has no
        // HIP SDK to ask. A device id is also the stronger answer where both
        // have one, being the ASIC rather than the brand.
        let (gfx_target, is_apu) = match crate::host_gpu::gfx_target_from_pnp_device_id(&pnp) {
            // `gfx_is_apu_family` knows the answer whenever the id resolved a
            // target; the name table is only consulted when the id did not.
            Some(target) => (target.to_owned(), gfx_is_apu_family(target)),
            None => classify_amd_marketing_name(&name),
        };
        e.gpus.push(Gpu {
            name,
            gfx_target,
            pci_id: pnp,
            is_apu: Some(is_apu),
            is_amd: true,
        });
    }
}

pub(super) fn probe_hip_sdk_windows(e: &mut Examination) {
    // `$HIP_PATH` still wins: it names the SDK specifically, where the resolver
    // answers the broader "which ROCm installs are on this machine".
    let mut root = std::env::var("HIP_PATH").unwrap_or_default();
    if root.is_empty() || !Path::new(&root).is_dir() {
        // Was a hand-rolled scan of one directory with `versions.sort()`, so
        // `6.2` outranked `6.10` and any directory whose name looked plausible
        // counted as an install. The shared resolver orders by numeric
        // component, searches the same roots as everything else, honours
        // `$ROCM_PATH`, and requires an install marker before believing a
        // directory.
        root = crate::discover_rocm_installs()
            .into_iter()
            .next()
            .map(|install| install.path.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    if root.is_empty() || !Path::new(&root).is_dir() {
        return;
    }
    e.hip_sdk_path = root.clone();
    // Prefer what the install says about itself; the directory name is only a
    // fallback for a `$HIP_PATH` pointing somewhere unversioned.
    e.hip_sdk_version = crate::rocm_install_version(Path::new(&root)).unwrap_or_else(|| {
        Path::new(&root)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    });

    let hipinfo = Path::new(&root).join("bin").join("hipInfo.exe");
    probe_hipinfo_with(e, &hipinfo, HIPINFO_TIMEOUT);
}

/// How long `hipInfo.exe` gets to answer.
const HIPINFO_TIMEOUT: Duration = Duration::from_secs(15);

/// Run `hipinfo` when it is a file, and record how it went in `hipinfo_status`.
/// The program and its limit are parameters so a test can run a stand-in and wait
/// out a short limit.
fn probe_hipinfo_with(e: &mut Examination, hipinfo: &Path, timeout: Duration) {
    if hipinfo.is_file() {
        e.hipinfo_present = true;
        let capture = run(&hipinfo.to_string_lossy(), &[], timeout);
        apply_hipinfo_capture(e, &capture, timeout);
    } else {
        e.hipinfo_present = false;
        e.hipinfo_status = "missing".to_owned();
    }
}

/// Fold one finished `hipInfo.exe` run into the examination, split from the
/// process launch so a test can hand it an ending the real executor cannot be made
/// to produce on demand.
fn apply_hipinfo_capture(e: &mut Examination, capture: &CommandCapture, timeout: Duration) {
    if capture.succeeded() {
        e.hipinfo_status = "ok".to_owned();
        // The architectures it did list are used; the shortfall is a note and not
        // a failure, because an entry would grade the whole examination `degraded`
        // on a host whose list was in fact complete.
        if let Some(why) = capture.incomplete_output_note() {
            e.notes.push(format!(
                "hipInfo.exe output may be incomplete ({why}); a GPU architecture may be missing from its list"
            ));
        }
        fill_unidentified_gpus_from_hipinfo(&mut e.gpus, &capture.stdout);
    } else if capture.outcome.ran_out_of_time() {
        // Its own status and a failure: `error rc=124` named an exit code the run
        // never had, and the run gave no architecture to use.
        e.hipinfo_status = "timed-out".to_owned();
        e.probe_failures.push(format!(
            "{}; GPU architectures not read from it",
            ended_phrase("hipInfo.exe", capture.outcome, timeout)
        ));
    } else {
        e.hipinfo_status = format!("error rc={}", reported_rc(capture.outcome));
    }
}

/// Fill in the `gfx_target` of AMD GPUs the Windows probes could not identify,
/// from `hipInfo`'s `gcnArchName:` lines.
///
/// `hipInfo` prints one block per *visible* device and gives no stable handle
/// tying a block to a `Win32_VideoController` row, so the pairing is positional:
/// the Nth unidentified AMD GPU gets the Nth architecture line. That is the only
/// correspondence available, and it is a fallback — the PCI device id and the
/// marketing name both answer first, and better.
///
/// Positional pairing has to account for the GPUs that were already answered
/// for, which is the subtlety this function exists to hold. `hipInfo` still
/// prints a block for a card the PCI-id table resolved, but that card is no
/// longer an empty slot, so a naive "first empty slot" walk hands *its*
/// architecture to the next card along. The concrete case: a Radeon 680M
/// (resolved to `gfx1035` from its device id) beside a discrete RX 5700 XT,
/// whose name and device id are in neither table. `hipInfo` prints gfx1035 then
/// gfx1010; the first line finds the 5700 XT as the only empty slot and makes it
/// a `gfx1035` APU.
/// That inverts both `has_apu` and `has_discrete_amd`, which gate
/// `fix-9-igpu-dgpu`, and the second line is then dropped — the discrete card
/// ends up described as the integrated one.
///
/// So an architecture already held by an identified GPU is consumed rather than
/// assigned: one line per holder, by count, not by presence. Counting matters —
/// two identical cards print the same name twice, and dropping every repeat
/// would leave the second one unidentified forever.
pub(super) fn fill_unidentified_gpus_from_hipinfo(gpus: &mut [Gpu], hipinfo_stdout: &str) {
    // What the earlier, better probes already answered. Each of these has a
    // `gcnArchName` block of its own coming, which belongs to it.
    let mut already_identified: Vec<String> = gpus
        .iter()
        .filter(|g| g.is_amd && !g.gfx_target.is_empty())
        .map(|g| g.gfx_target.to_ascii_lowercase())
        .collect();

    for line in hipinfo_stdout.lines() {
        let Some(rest) = line.trim().strip_prefix("gcnArchName:") else {
            continue;
        };
        let Some(gfx) = crate::extract_first_gfx_token(rest) else {
            continue;
        };
        // A known limitation: only a block whose target an identified row
        // already holds is consumed. A row whose target is a wrong name-table
        // guess does not claim its block -- a Windows Mendocino named only
        // "Radeon(TM) 610M" reads gfx1036 by name while `hipInfo` prints
        // gfx1037 -- so that block goes to the next unidentified AMD row. It
        // takes an iGPU guessed wrong beside a card nothing identifies. Device-
        // id rows for such parts (Mendocino's `1506`, ROCm/rocm-cli#507) would
        // remove the guess.
        if let Some(position) = already_identified.iter().position(|held| *held == gfx) {
            already_identified.swap_remove(position);
            continue;
        }
        let Some(gpu) = gpus
            .iter_mut()
            .find(|g| g.is_amd && g.gfx_target.is_empty())
        else {
            continue;
        };
        // A row reaches here only with an empty target, so this is the
        // "fills an empty row target" case of the rule table at
        // `apu_verdict_from_target`, the same one the KFD membership pass
        // applies. The rule is stated there, not here.
        gpu.is_apu = apu_verdict_from_target(gpu.is_apu, &gfx);
        gpu.gfx_target = gfx;
    }
}

/// Fill the driver fields from the same inventory and adapter choice that
/// `rocm diagnose` and `rocm install driver` use, so the three commands read one
/// fact.
pub(super) fn probe_adrenalin_windows(e: &mut Examination) {
    e.set_windows_driver(crate::host_gpu::detect_windows_amd_driver_info().as_ref());
}

pub(super) fn probe_msvc_redist_windows(e: &mut Examination) {
    let mut search_dirs: Vec<String> = Vec::new();
    if let Ok(path) = std::env::var("PATH") {
        search_dirs.extend(path.split(';').map(str::to_owned));
    }
    for dir in [r"C:\Windows\System32", r"C:\Windows\SysWOW64"] {
        search_dirs.push(dir.to_owned());
    }
    let present = search_dirs.iter().any(|dir| {
        !dir.is_empty()
            && (Path::new(dir).join("vcruntime140.dll").is_file()
                || Path::new(dir).join("vcruntime140_1.dll").is_file())
    });
    e.msvc_redist_present = Some(present);

    // Presence says nothing about age. Read the version of the copies in
    // System32 only: a copy bundled with another app (Python, for example) can
    // be found on PATH and says nothing about the one Windows loads for
    // programs that do not ship their own.
    let script = "foreach ($n in 'msvcp140.dll','vcruntime140.dll') { $f = Join-Path $env:SystemRoot ('System32\\' + $n); if (Test-Path -LiteralPath $f) { (Get-Item -LiteralPath $f).VersionInfo.FileVersion } }";
    probe_msvc_redist_version_with(e, "powershell", script, MEDIUM);
}

/// Read the System32 runtime versions through `program` (PowerShell) and record
/// the oldest in `msvc_redist_version`. The program and its limit are parameters
/// so a test can run a stand-in and wait out a short limit.
fn probe_msvc_redist_version_with(
    e: &mut Examination,
    program: &str,
    script: &str,
    timeout: Duration,
) {
    apply_msvc_version_capture(
        e,
        &run(program, &["-NoProfile", "-Command", script], timeout),
        timeout,
    );
}

/// [`probe_msvc_redist_version_with`] on a finished run, so a test on any host can
/// hand it an ending of its choosing.
fn apply_msvc_version_capture(e: &mut Examination, capture: &CommandCapture, timeout: Duration) {
    if capture.succeeded() {
        if let Some(why) = capture.incomplete_output_note() {
            e.notes.push(format!(
                "PowerShell output may be incomplete ({why}); the oldest runtime version may not have been read"
            ));
        }
        e.msvc_redist_version = oldest_runtime_version(&capture.stdout);
    } else if capture.outcome.ran_out_of_time() {
        // A note and not a `probe_failures` entry: the version is one fact the
        // examination reads as unknown when it is empty, and an entry would grade
        // the whole examination `degraded` for it.
        e.notes.push(format!(
            "{}; the runtime version was not read",
            ended_phrase("PowerShell", capture.outcome, timeout)
        ));
    }
}

/// Parse `14.29.30133.0` into `[14, 29, 30133, 0]`.
///
/// `None` unless every dot-separated part is a plain number, and unless there
/// are at least two parts. A caller must treat `None` as "unknown", never as
/// "old".
pub(crate) fn parse_dotted_version(text: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = text
        .trim()
        .split('.')
        .map(|part| {
            // Digits only: `parse` alone would also accept a leading `+`.
            if part.bytes().all(|b| b.is_ascii_digit()) {
                part.parse::<u32>().ok()
            } else {
                None
            }
        })
        .collect();
    parts.filter(|p| p.len() >= 2)
}

/// The oldest parseable version among the lines of `output`, as written, or an
/// empty string when no line parses.
///
/// `FileVersion` is normally `14.29.30133.0`, but some builds append text after
/// it, so only the first word of a line is read.
fn oldest_runtime_version(output: &str) -> String {
    output
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter_map(|word| parse_dotted_version(word).map(|v| (v, word)))
        .min_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, word)| word.to_owned())
        .unwrap_or_default()
}

/// The vendor the video-controller script prints for an adapter: AMD when its
/// PCI id or name says so, else NVIDIA when they say that, and none (the adapter
/// is not printed) for any other. The script's tests on the name and the PCI id,
/// in its order of precedence; the script also tests `AdapterCompatibility`,
/// which the rows these tests build do not carry.
#[cfg(test)]
fn script_vendor(name: &str, pnp: &str) -> Option<&'static str> {
    let (lname, pnp) = (name.to_lowercase(), pnp.to_uppercase());
    if pnp.contains("VEN_1002")
        || ["amd", "radeon", "instinct"]
            .iter()
            .any(|word| lname.contains(word))
    {
        Some("AMD")
    } else if pnp.contains("VEN_10DE") || lname.contains("nvidia") {
        Some("NVIDIA")
    } else {
        None
    }
}

/// Rows written `name<TAB>driver<TAB>PNP id`, one per line, as the lines the
/// video-controller script prints for them: `GPU`, those three fields, an empty
/// driver date and the vendor.
#[cfg(test)]
fn script_output(rows: &str) -> String {
    rows.lines()
        .filter_map(|row| {
            let fields: Vec<&str> = row.split('\t').collect();
            script_vendor(fields[0], fields[2]).map(|vendor| {
                format!(
                    "GPU\t{}\t{}\t{}\t\t{vendor}",
                    fields[0], fields[1], fields[2]
                )
            })
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The GPU list the examination builds from a video controller that answered
/// with `rows`, written as [`script_output`] takes them. Kept under the name the
/// text-reading function had, for the tests and property tests that feed the
/// probe rows.
#[cfg(test)]
pub(super) fn parse_gpus_windows_output(rows: &str, e: &mut Examination) {
    probe_gpus_windows(
        e,
        &WindowsVideoRead::answered_with(Some(&script_output(rows))),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examine::linux_gpus::summarise_gpu_categories;

    #[test]
    fn dotted_versions_parse_only_when_every_part_is_a_number() {
        assert_eq!(
            parse_dotted_version("14.29.30133.0"),
            Some(vec![14, 29, 30133, 0])
        );
        assert_eq!(parse_dotted_version(" 14.40 "), Some(vec![14, 40]));
        for bad in [
            "",
            "14",
            "x",
            "14.x",
            "14..1",
            "14.+1",
            "-1.2",
            "14.29 beta",
            "14.99999999999",
        ] {
            assert_eq!(parse_dotted_version(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_oldest_runtime_version_is_recorded() {
        // Two files, the older one wins.
        assert_eq!(
            oldest_runtime_version("14.51.36231.0\r\n14.29.30133.0\r\n"),
            "14.29.30133.0"
        );
        assert_eq!(
            oldest_runtime_version("14.29.30133.0\n14.51.36231.0\n"),
            "14.29.30133.0"
        );
        // Compared as numbers, not text.
        assert_eq!(oldest_runtime_version("14.100.1.0\n14.9.1.0\n"), "14.9.1.0");
        // Text after the version is ignored; a line that does not parse is skipped.
        assert_eq!(
            oldest_runtime_version("14.44.35211.0 built by: vcwrkspc\nnot a version\n"),
            "14.44.35211.0"
        );
        // Nothing readable is "unknown", never a guess.
        assert_eq!(oldest_runtime_version(""), "");
        assert_eq!(oldest_runtime_version("error\n\n"), "");
    }

    #[test]
    fn windows_gpu_probe_classifies_a_vega_igpu_through_the_pci_table_not_the_name() {
        // ROCMAI-546: the real host this ticket was filed against. Windows
        // reports Renoir/Cezanne's Vega iGPU under the generic marketing name
        // "AMD Radeon(TM) Graphics", which `classify_amd_marketing_name` does
        // not resolve (the generic name names no part) -- so
        // without the PCI-id lookup this host's `gfx_target` stays empty and
        // `info-20-gpu-no-rocm-support` can never fire on it.
        let out = "AMD Radeon(TM) Graphics\t31.0.21004.7\tPCI\\VEN_1002&DEV_1636&SUBSYS_12341002&REV_C8\\4&1a2b3c4d&0&0008";
        let mut e = Examination::default();
        parse_gpus_windows_output(out, &mut e);
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        let gpu = &e.gpus[0];
        assert_eq!(gpu.gfx_target, "gfx90c", "{gpu:?}");
        assert!(gpu.is_amd);
        assert_eq!(gpu.is_apu, Some(true), "gfx90c is an APU family: {gpu:?}");
    }

    #[test]
    fn windows_gpu_probe_records_an_nvidia_card_beside_an_amd_one() {
        // `fix-26-mixed-vendor-gpus` reads both: the NVIDIA card through
        // `has_nvidia_gpu`, the AMD one as an AMD entry in `gpus`.
        let out = "NVIDIA GeForce RTX 3090\t32.0.15.6094\tPCI\\VEN_10DE&DEV_2204&SUBSYS_38811462&REV_A1\\4&2283f625&0&0019\n\
                   AMD Radeon RX 9070 XT\t32.0.21013.1000\tPCI\\VEN_1002&DEV_7550&SUBSYS_24161002&REV_C0\\6&3a1b7c2&0&00000019";
        let mut e = Examination::default();
        parse_gpus_windows_output(out, &mut e);
        assert!(e.has_nvidia_gpu, "{:?}", e.gpus);
        assert_eq!(
            e.gpus.iter().filter(|g| g.is_amd).count(),
            1,
            "{:?}",
            e.gpus
        );
        assert_eq!(
            e.gpus.iter().filter(|g| !g.is_amd).count(),
            1,
            "{:?}",
            e.gpus
        );
    }

    #[test]
    fn windows_gpu_probe_does_not_misclassify_a_rembrandt_apu_as_discrete() {
        // Regression: the PNP-id path resolves gfx1035 for a Rembrandt/
        // Barcelo-R laptop (PNP id 164d), but `gfx_is_apu_family` used to have
        // no gfx103x arm at all, so a real iGPU reported `is_apu: Some(false)`
        // -- the opposite of what the marketing-name path ("AMD Radeon 680M")
        // would have said. That silently suppressed
        // `fix-9-igpu-dgpu` detection on exactly the iGPU+dGPU host shape this
        // PR is otherwise improving detection for.
        let out = "AMD Radeon 680M\t31.0.21012.9\tPCI\\VEN_1002&DEV_164D&SUBSYS_14F11002&REV_C8\\3&11583659&0&08";
        let mut e = Examination::default();
        parse_gpus_windows_output(out, &mut e);
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        let gpu = &e.gpus[0];
        assert_eq!(gpu.gfx_target, "gfx1035", "{gpu:?}");
        assert_eq!(
            gpu.is_apu,
            Some(true),
            "a Rembrandt/Barcelo-R iGPU must not report as discrete: {gpu:?}"
        );
    }

    #[test]
    fn windows_gpu_probe_prefers_the_pci_id_match_when_one_exists() {
        // A name `classify_amd_marketing_name` already recognizes must not be
        // asked at all when the PNP id already resolved a target -- the name
        // match is wasted work in that case, and if it ever disagreed with the
        // id, the id must still win (it names the ASIC, not the brand).
        //
        // The two inputs are made to DISAGREE on purpose, and that disagreement
        // is the whole point: PNP id `73a0` is Navi 21 (gfx1030, discrete),
        // while the name "AMD Radeon(TM) 8060S Graphics" is one the shared
        // marketing-name table resolves, as gfx1151 and an APU. No
        // such part ships -- which is exactly why it is the input. A pair the
        // two paths agree about passes with the PNP lookup deleted, silently
        // re-testing the marketing fallback that `marketing_name_maps_strix_halo`
        // already covers for this same string; only a pair that cannot both be
        // right pins *precedence* rather than *agreement*. Both halves of the
        // answer are asserted because the two paths disagree about `is_apu` as
        // well as about the target.
        let out = "AMD Radeon(TM) 8060S Graphics\t32.0.12033.1030\tPCI\\VEN_1002&DEV_73A0&SUBSYS_00000000&REV_C1\\3&11583659&0&08";
        let mut e = Examination::default();
        parse_gpus_windows_output(out, &mut e);
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        let gpu = &e.gpus[0];
        assert_eq!(
            gpu.gfx_target, "gfx1030",
            "the PNP id names the ASIC and has to win over the brand name: {gpu:?}"
        );
        assert_eq!(
            gpu.is_apu,
            Some(false),
            "`is_apu` has to follow the id's target too, not the name's: {gpu:?}"
        );
    }

    /// The consequence the misclassification actually had, asserted where it
    /// lands rather than one step upstream of it.
    ///
    /// `fix-9-igpu-dgpu` is gated on `has_apu && has_discrete_amd`
    /// (`check_9_igpu_dgpu_collision`), and both are derived from `is_apu` by
    /// `summarise_gpu_categories`. A Rembrandt iGPU reported as discrete does
    /// not merely carry a wrong field: it turns the gate off on the one host
    /// shape the check exists for. Both rows resolve by device id here, so
    /// nothing in this test rests on the marketing-name table.
    #[test]
    fn a_rembrandt_laptop_with_a_discrete_card_opens_the_igpu_dgpu_gate() {
        let out = "AMD Radeon 680M\t31.0.21012.9\tPCI\\VEN_1002&DEV_164D&SUBSYS_14F11002&REV_C8\n\
                   AMD Radeon RX 6600M\t31.0.21012.9\tPCI\\VEN_1002&DEV_73E0&SUBSYS_14F11002&REV_C7";
        let mut e = Examination::default();
        parse_gpus_windows_output(out, &mut e);
        assert_eq!(e.gpus.len(), 2, "{:?}", e.gpus);
        assert_eq!(e.gpus[0].is_apu, Some(true), "{:?}", e.gpus[0]);
        assert_eq!(e.gpus[1].is_apu, Some(false), "{:?}", e.gpus[1]);
        summarise_gpu_categories(&mut e);
        assert!(
            e.has_apu && e.has_discrete_amd,
            "both gate fix-9-igpu-dgpu: has_apu={}, has_discrete_amd={}",
            e.has_apu,
            e.has_discrete_amd
        );
    }

    /// A Ryzen 9000 desktop with an RX 9070 XT, the host shape in which HIP
    /// crashes on enumeration while the iGPU is enabled. Windows names the
    /// Granite Ridge iGPU only "AMD Radeon(TM) Graphics", which no name rule
    /// recognizes, so without its device id in the PCI table it came out as a
    /// discrete GPU with no target: `has_apu` stayed false and
    /// `fix-9-igpu-dgpu`, the one finding that tells this user to hide the
    /// iGPU, never fired.
    #[test]
    fn a_granite_ridge_desktop_with_an_rx_9070_xt_raises_the_igpu_dgpu_finding() {
        let out = "AMD Radeon(TM) Graphics\t32.0.21045.16010\tPCI\\VEN_1002&DEV_13C0&SUBSYS_88771043&REV_C1\\4&2b6ef5ee&0&0041\n\
                   AMD Radeon RX 9070 XT\t32.0.21045.16010\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C&REV_C0\\4&1a2b3c4d&0&0008";
        let mut e = Examination {
            os_family: "windows".to_owned(),
            ..Examination::default()
        };
        parse_gpus_windows_output(out, &mut e);
        assert_eq!(e.gpus.len(), 2, "{:?}", e.gpus);
        assert_eq!(e.gpus[0].gfx_target, "gfx1036", "{:?}", e.gpus[0]);
        assert_eq!(e.gpus[0].is_apu, Some(true), "{:?}", e.gpus[0]);
        assert_eq!(e.gpus[1].gfx_target, "gfx1201", "{:?}", e.gpus[1]);
        assert_eq!(e.gpus[1].is_apu, Some(false), "{:?}", e.gpus[1]);
        summarise_gpu_categories(&mut e);
        let report = crate::run_diagnose(&e, "");
        assert!(
            report.matched.iter().any(|d| d.id == "fix-9-igpu-dgpu"),
            "{:?}",
            report.matched.iter().map(|d| &d.id).collect::<Vec<_>>()
        );
    }

    /// The `hipInfo` fallback must not hand an identified GPU's architecture to
    /// the card next to it.
    ///
    /// Same failure as `a_rembrandt_laptop_with_a_discrete_card_opens_the_igpu_dgpu_gate`
    /// and the same gate underneath it, reached by the other door. The pairing
    /// is positional, and the PCI-id lookup now fills some slots before
    /// `hipInfo` is asked — but `hipInfo` still prints a block for every device,
    /// including the filled ones. Walking to the "first empty slot" therefore
    /// gives the *iGPU's* architecture to the first card the tables could not
    /// identify.
    ///
    /// Concretely: a Radeon 680M resolved to gfx1035 from its device id, beside
    /// an RX 5700 XT the probe left unidentified. `hipInfo` prints gfx1035 then
    /// gfx1010. Unguarded, the 5700 XT becomes a gfx1035 APU, `has_discrete_amd`
    /// goes false, `has_apu` is the only flag left, and `fix-9-igpu-dgpu` is
    /// suppressed on the one host shape it exists for.
    #[test]
    fn hipinfo_does_not_give_an_identified_gpus_architecture_to_its_neighbour() {
        let mut gpus = vec![
            Gpu {
                name: "AMD Radeon(TM) Graphics".to_owned(),
                gfx_target: "gfx1035".to_owned(),
                is_amd: true,
                is_apu: Some(true),
                ..Gpu::default()
            },
            // Unidentified on arrival: neither table knows this card (pinned
            // below), so the probe resolved no target for it and it carries
            // the "not an APU" default.
            Gpu {
                name: "AMD Radeon RX 5700 XT".to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            },
        ];
        assert_eq!(
            crate::gfx_target::gfx_target_from_amd_marketing_name(&gpus[1].name),
            None,
            "the second row must be a card the name table cannot identify"
        );
        fill_unidentified_gpus_from_hipinfo(
            &mut gpus,
            "--------------------------------------------------------------------------------\n\
             device#                           0\n\
             Name:                             AMD Radeon(TM) Graphics\n\
             gcnArchName:                      gfx1035\n\
             device#                           1\n\
             Name:                             AMD Radeon RX 5700 XT\n\
             gcnArchName:                      gfx1010\n",
        );
        assert_eq!(
            gpus[0].gfx_target, "gfx1035",
            "the identified iGPU keeps what the device id said: {:?}",
            gpus[0]
        );
        assert_eq!(
            gpus[1].gfx_target, "gfx1010",
            "the discrete card must get its OWN architecture line, not the one \
             already spoken for by the iGPU: {:?}",
            gpus[1]
        );
        assert_eq!(
            gpus[1].is_apu,
            Some(false),
            "and must not be relabelled integrated, which is what turns \
             has_discrete_amd off: {:?}",
            gpus[1]
        );

        let mut e = Examination {
            gpus,
            ..Examination::default()
        };
        summarise_gpu_categories(&mut e);
        assert!(
            e.has_apu && e.has_discrete_amd,
            "both gate fix-9-igpu-dgpu: has_apu={}, has_discrete_amd={}",
            e.has_apu,
            e.has_discrete_amd
        );
    }

    /// Consuming by count and not by presence: two identical cards print the
    /// same architecture twice, and only one of them was identified.
    ///
    /// The cheap form of the guard above — "skip any line whose architecture
    /// some GPU already holds" — leaves the second card unidentified forever on
    /// this machine, which is the regression the guard must not introduce.
    #[test]
    fn hipinfo_still_identifies_a_second_card_of_the_same_architecture() {
        let mut gpus = vec![
            Gpu {
                gfx_target: "gfx1100".to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            },
            Gpu {
                is_amd: true,
                ..Gpu::default()
            },
        ];
        fill_unidentified_gpus_from_hipinfo(
            &mut gpus,
            "gcnArchName:  gfx1100\ngcnArchName:  gfx1100\n",
        );
        assert_eq!(
            gpus[1].gfx_target, "gfx1100",
            "one line is consumed by the GPU that already holds that target; the \
             other still belongs to the card nothing has identified: {:?}",
            gpus[1]
        );
    }

    /// One display adapter as the video controller reports it.
    struct Adapter {
        name: &'static str,
        pnp: &'static str,
    }

    const RX_9070_XT: Adapter = Adapter {
        name: "AMD Radeon RX 9070 XT",
        pnp: "PCI\\VEN_1002&DEV_7550&SUBSYS_24161002&REV_C0\\6&3a1b7c2&0&00000019",
    };

    const RTX_3090: Adapter = Adapter {
        name: "NVIDIA GeForce RTX 3090",
        pnp: "PCI\\VEN_10DE&DEV_2204&SUBSYS_38811462&REV_A1\\4&2283f625&0&0019",
    };

    /// How the video controller can answer the question "which GPUs are there".
    enum Answer<'a> {
        /// It answered, listing these adapters (possibly none).
        Adapters(&'a [&'a Adapter]),
        /// It did not answer: the query failed, timed out or could not start.
        /// How each of those becomes "no answer" is held where the query's
        /// output is read, by `optional_stdout_tests` in `host_gpu/capture.rs`.
        NoAnswer,
    }

    /// The examination's GPU probe, fed `answer` the way the real query would
    /// give it. The tests that use it assert what the probe has to keep if the
    /// answer ever comes from another source; only this helper knows where it
    /// comes from.
    fn examine_gpus(answer: &Answer<'_>) -> Examination {
        let mut e = Examination {
            os_family: "windows".to_owned(),
            ..Examination::default()
        };
        let read = match answer {
            Answer::Adapters(adapters) => {
                let rows = adapters
                    .iter()
                    .map(|a| format!("{}\t32.0.21013.1000\t{}", a.name, a.pnp))
                    .collect::<Vec<_>>()
                    .join("\n");
                WindowsVideoRead::answered_with(Some(&script_output(&rows)))
            }
            Answer::NoAnswer => WindowsVideoRead::answered_with(None),
        };
        probe_gpus_windows(&mut e, &read);
        e
    }

    #[test]
    fn one_amd_adapter_is_listed_with_its_target() {
        let e = examine_gpus(&Answer::Adapters(&[&RX_9070_XT]));
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        assert_eq!(e.gpus[0].name, RX_9070_XT.name);
        assert_eq!(e.gpus[0].pci_id, RX_9070_XT.pnp);
        assert_eq!(e.gpus[0].gfx_target, "gfx1201");
        assert!(e.gpus[0].is_amd);
        assert!(!e.has_nvidia_gpu);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn an_amd_and_an_nvidia_adapter_are_both_listed_in_the_order_given() {
        let e = examine_gpus(&Answer::Adapters(&[&RTX_3090, &RX_9070_XT]));
        let listed: Vec<(&str, bool)> =
            e.gpus.iter().map(|g| (g.name.as_str(), g.is_amd)).collect();
        assert_eq!(
            listed,
            [(RTX_3090.name, false), (RX_9070_XT.name, true)],
            "{:?}",
            e.gpus
        );
        assert_eq!(e.gpus[0].pci_id, RTX_3090.pnp);
        assert!(e.gpus[0].gfx_target.is_empty(), "{:?}", e.gpus[0]);
        assert!(e.has_nvidia_gpu);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn an_nvidia_only_host_lists_its_card_and_no_amd_gpu() {
        let mut e = examine_gpus(&Answer::Adapters(&[&RTX_3090]));
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        assert!(!e.gpus[0].is_amd);
        assert!(e.has_nvidia_gpu);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
        summarise_gpu_categories(&mut e);
        assert!(!e.has_amd_gpu, "an NVIDIA card is not an AMD GPU");
    }

    #[test]
    fn no_adapter_is_not_a_failure() {
        let e = examine_gpus(&Answer::Adapters(&[]));
        assert!(e.gpus.is_empty(), "{:?}", e.gpus);
        assert!(!e.has_nvidia_gpu);
        assert!(
            e.probe_failures.is_empty(),
            "a query that answered 'no adapter' is not a failed one: {:?}",
            e.probe_failures
        );
    }

    /// A query that could not be asked is "could not ask": an empty list with a
    /// `probe_failures` entry, which is the one place the two meanings of an empty
    /// `gpus` are told apart. (`compute_status` tests `has_amd_gpu` before
    /// `probe_failures`, so on a host with no AMD GPU listed the entry records
    /// that the list could not be read and does not move `status`.)
    #[test]
    fn a_query_that_does_not_answer_is_a_failure_and_lists_nothing() {
        let e = examine_gpus(&Answer::NoAnswer);
        assert!(e.gpus.is_empty(), "{:?}", e.gpus);
        assert!(!e.has_nvidia_gpu);
        assert_eq!(e.probe_failures, [WINDOWS_GPUS_NOT_LISTED]);
    }

    /// The query's script decides the vendor, and the probe takes its word: an
    /// adapter it prints as AMD is listed as AMD whatever its name says. The
    /// script prints it that way for an adapter whose manufacturer field alone
    /// says AMD, which the examination's own query used to drop because its name
    /// and PCI id carried no AMD token.
    #[test]
    fn an_adapter_the_script_calls_amd_is_listed_as_amd_whatever_its_name() {
        let line = "GPU\tGeneric Display Adapter\t1.0\tROOT\\DISPLAY\\0001\t\tAMD";
        let mut e = Examination::default();
        probe_gpus_windows(&mut e, &WindowsVideoRead::answered_with(Some(line)));
        assert_eq!(e.gpus.len(), 1, "{:?}", e.gpus);
        assert!(e.gpus[0].is_amd, "{:?}", e.gpus[0]);
        assert!(!e.has_nvidia_gpu);
    }

    /// A vendor the script does not print is not listed and is not a failure: the
    /// controller answered, and this adapter is not one the document lists.
    #[test]
    fn an_adapter_of_an_unknown_vendor_is_not_listed() {
        let line = "GPU\tIntel(R) UHD Graphics\t1.0\tPCI\\VEN_8086&DEV_9A49\t\tINTEL";
        let mut e = Examination::default();
        probe_gpus_windows(&mut e, &WindowsVideoRead::answered_with(Some(line)));
        assert!(e.gpus.is_empty(), "{:?}", e.gpus);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }
}

/// What the `hipInfo.exe` and PowerShell reads make of each way their program can
/// end, run through the real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod fact_probe_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in};

    const LIMIT: Duration = Duration::from_secs(1);
    const HIPINFO_TEXT: &str = "device#0\n  gcnArchName: gfx1100";
    const RUNTIME_VERSION: &str = "14.29.30133.0";

    fn hipinfo(ending: &Ending) -> Examination {
        let (_dir, program) = plant_stand_in(ending, HIPINFO_TEXT);
        let mut e = Examination::default();
        probe_hipinfo_with(&mut e, Path::new(&program), LIMIT);
        e
    }

    fn msvc_version(ending: &Ending) -> Examination {
        let (_dir, program) = plant_stand_in(ending, RUNTIME_VERSION);
        let mut e = Examination::default();
        probe_msvc_redist_version_with(&mut e, &program, "", LIMIT);
        e
    }

    #[test]
    fn hipinfo_that_is_not_there_reads_as_missing() {
        let e = hipinfo(&Ending::Missing);
        assert!(!e.hipinfo_present);
        assert_eq!(e.hipinfo_status, "missing");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn hipinfo_that_exits_non_zero_reports_its_code() {
        let e = hipinfo(&Ending::PrintsThenExits(3));
        assert!(e.hipinfo_present);
        assert_eq!(e.hipinfo_status, "error rc=3");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn hipinfo_that_exits_zero_reads_as_ok() {
        let e = hipinfo(&Ending::PrintsThenExits(0));
        assert_eq!(e.hipinfo_status, "ok");
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn hipinfo_that_exits_zero_with_a_writer_left_behind_is_ok_with_a_note() {
        let e = hipinfo(&Ending::PrintsThenExitsLeavingAWriter);
        assert_eq!(e.hipinfo_status, "ok");
        assert!(
            e.probe_failures.is_empty(),
            "a list that may be short is not a failure: {:?}",
            e.probe_failures
        );
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("hipInfo.exe output may be incomplete")
                && e.notes[0].contains("still arriving"),
            "{:?}",
            e.notes
        );
    }

    #[test]
    fn hipinfo_killed_by_a_signal_reads_as_an_error_not_as_a_timeout() {
        let e = hipinfo(&Ending::Killed);
        assert_eq!(e.hipinfo_status, "error rc=-1");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn hipinfo_that_times_out_says_so_in_its_status_and_as_a_failure() {
        let e = hipinfo(&Ending::PrintsThenHangs);
        assert_eq!(e.hipinfo_status, "timed-out");
        assert_eq!(
            e.probe_failures,
            ["hipInfo.exe timed out after 1 s; GPU architectures not read from it"]
        );
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn hipinfo_whose_wait_failed_reads_as_a_timeout_not_as_error_rc_124() {
        let (_dir, program) = plant_stand_in(&Ending::PrintsThenExits(0), HIPINFO_TEXT);
        let mut e = Examination::default();
        // The executor cannot be made to fail a wait on demand, so the outcome is
        // the one `ran_out_of_time` counts with a timeout, set on a real capture.
        let mut capture = run(&program, &[], LIMIT);
        capture.outcome = crate::command_capture::CommandOutcome::WaitFailed;
        apply_hipinfo_capture(&mut e, &capture, LIMIT);
        assert_eq!(e.hipinfo_status, "timed-out");
        assert_eq!(
            e.probe_failures,
            ["hipInfo.exe could not be waited for; GPU architectures not read from it"]
        );
    }

    #[test]
    fn runtime_version_from_a_powershell_that_is_not_there_stays_unset() {
        let e = msvc_version(&Ending::Missing);
        assert_eq!(e.msvc_redist_version, "");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn runtime_version_from_a_powershell_that_exits_non_zero_stays_unset() {
        let e = msvc_version(&Ending::PrintsThenExits(3));
        assert_eq!(e.msvc_redist_version, "");
    }

    #[test]
    fn runtime_version_from_a_powershell_that_exits_zero_is_read() {
        let e = msvc_version(&Ending::PrintsThenExits(0));
        assert_eq!(e.msvc_redist_version, RUNTIME_VERSION);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn runtime_version_with_a_writer_left_behind_is_read_with_a_note() {
        let e = msvc_version(&Ending::PrintsThenExitsLeavingAWriter);
        assert_eq!(e.msvc_redist_version, RUNTIME_VERSION);
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("PowerShell output may be incomplete")
                && e.notes[0].contains("still arriving"),
            "{:?}",
            e.notes
        );
    }

    #[test]
    fn runtime_version_from_a_powershell_killed_by_a_signal_stays_unset() {
        let e = msvc_version(&Ending::Killed);
        assert_eq!(e.msvc_redist_version, "");
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn runtime_version_from_a_powershell_that_times_out_stays_unset_and_says_so_in_a_note() {
        let e = msvc_version(&Ending::PrintsThenHangs);
        assert_eq!(e.msvc_redist_version, "");
        assert_eq!(
            e.notes,
            ["PowerShell timed out after 1 s; the runtime version was not read"]
        );
        assert!(
            e.probe_failures.is_empty(),
            "an unread version is not a failure: {:?}",
            e.probe_failures
        );
    }
}

/// What the `hipInfo.exe` and PowerShell reads make of each ending, on a
/// hand-built run, so the Windows CI job runs the matrix too: the sibling module
/// above needs a shell script and runs on Unix only.
#[cfg(test)]
mod fact_probe_ending_tests {
    use super::*;
    use crate::command_capture::CommandOutcome;
    use crate::test_support::scripted_capture;
    use std::io::ErrorKind;

    const LIMIT: Duration = Duration::from_secs(1);
    const RUNTIME_VERSION: &str = "14.29.30133.0";

    /// The examination after one run, holding one AMD GPU the earlier probes could
    /// not identify and that the run's listing, when it is used, names `gfx1100`.
    fn hipinfo(outcome: CommandOutcome, detail: Option<&str>) -> Examination {
        let mut e = Examination {
            gpus: vec![Gpu {
                name: "AMD Radeon (unnamed)".to_owned(),
                is_amd: true,
                is_apu: Some(false),
                ..Gpu::default()
            }],
            ..Examination::default()
        };
        apply_hipinfo_capture(
            &mut e,
            &scripted_capture(
                &["probe"],
                outcome,
                "device#0\n  gcnArchName: gfx1100",
                "",
                detail,
            ),
            LIMIT,
        );
        e
    }

    fn msvc_version(outcome: CommandOutcome, detail: Option<&str>) -> Examination {
        let mut e = Examination::default();
        apply_msvc_version_capture(
            &mut e,
            &scripted_capture(&["probe"], outcome, RUNTIME_VERSION, "", detail),
            LIMIT,
        );
        e
    }

    #[test]
    fn hipinfo_reads_each_ending_as_its_own_status() {
        let denied = ErrorKind::PermissionDenied;
        for (outcome, status) in [
            (CommandOutcome::Exited(0), "ok"),
            (CommandOutcome::Exited(3), "error rc=3"),
            (CommandOutcome::Signaled(Some(9)), "error rc=-1"),
            (CommandOutcome::SpawnFailed(denied), "error rc=127"),
            (CommandOutcome::TimedOut, "timed-out"),
            (CommandOutcome::WaitFailed, "timed-out"),
        ] {
            assert_eq!(hipinfo(outcome, None).hipinfo_status, status, "{outcome:?}");
        }
    }

    #[test]
    fn hipinfo_that_runs_out_of_time_is_a_failure_that_says_which_way() {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "hipInfo.exe timed out after 1 s"),
            (
                CommandOutcome::WaitFailed,
                "hipInfo.exe could not be waited for",
            ),
        ] {
            assert_eq!(
                hipinfo(outcome, None).probe_failures,
                [format!("{words}; GPU architectures not read from it")],
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn hipinfo_that_did_not_run_out_of_time_adds_no_failure() {
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
        ] {
            let e = hipinfo(outcome, None);
            assert!(e.probe_failures.is_empty(), "{outcome:?}");
        }
    }

    #[test]
    fn hipinfo_names_the_unidentified_gpu_from_a_run_that_exited_zero_whole_or_short() {
        for detail in [None, Some("output still arriving")] {
            let e = hipinfo(CommandOutcome::Exited(0), detail);
            assert_eq!(e.gpus[0].gfx_target, "gfx1100", "{detail:?}");
        }
    }

    #[test]
    fn hipinfo_leaves_the_gpu_unidentified_when_the_run_did_not_exit_zero() {
        for outcome in [
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
        ] {
            let e = hipinfo(outcome, None);
            assert_eq!(e.gpus[0].gfx_target, "", "{outcome:?}");
        }
    }

    #[test]
    fn hipinfo_that_exits_zero_with_output_still_arriving_is_ok_with_a_note() {
        let e = hipinfo(CommandOutcome::Exited(0), Some("output still arriving"));
        assert_eq!(e.hipinfo_status, "ok");
        assert_eq!(
            e.notes,
            [
                "hipInfo.exe output may be incomplete (output still arriving); a GPU architecture may be missing from its list"
            ]
        );
    }

    #[test]
    fn runtime_version_is_read_only_from_a_run_that_exited_zero() {
        assert_eq!(
            msvc_version(CommandOutcome::Exited(0), None).msvc_redist_version,
            RUNTIME_VERSION
        );
        for outcome in [
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
            CommandOutcome::TimedOut,
            CommandOutcome::WaitFailed,
        ] {
            let e = msvc_version(outcome, None);
            assert_eq!(e.msvc_redist_version, "", "{outcome:?}");
            assert!(e.probe_failures.is_empty(), "{outcome:?}");
        }
    }

    #[test]
    fn runtime_version_that_ran_out_of_time_says_which_way_in_a_note() {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "PowerShell timed out after 1 s"),
            (
                CommandOutcome::WaitFailed,
                "PowerShell could not be waited for",
            ),
        ] {
            assert_eq!(
                msvc_version(outcome, None).notes,
                [format!("{words}; the runtime version was not read")],
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn runtime_version_that_ended_otherwise_adds_no_note() {
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
            CommandOutcome::NotFound,
        ] {
            let e = msvc_version(outcome, None);
            assert!(e.notes.is_empty(), "{outcome:?}: {:?}", e.notes);
        }
    }

    #[test]
    fn runtime_version_with_output_still_arriving_is_read_with_a_note() {
        let e = msvc_version(CommandOutcome::Exited(0), Some("output still arriving"));
        assert_eq!(e.msvc_redist_version, RUNTIME_VERSION);
        assert_eq!(
            e.notes,
            [
                "PowerShell output may be incomplete (output still arriving); the oldest runtime version may not have been read"
            ]
        );
    }
}
