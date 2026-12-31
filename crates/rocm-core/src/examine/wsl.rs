// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The WSL probe: the guest-side WSL2 facts, and the remote probe that reads the
//! same facts from a named WSL distribution when `rocm examine` runs on the Windows
//! host.

use super::{Examination, WSL_MIN_UBUNTU, WSL_PLATFORM_NOTE, WslFacts};
use crate::command_capture::{CommandCapture, CommandOutcome};
use crate::probe_exec::{MEDIUM, ended_phrase, run, run_utf16le, which};
use std::collections::BTreeMap;
use std::time::Duration;

/// Collect the WSL-specific facts the WSL half of the catalog reasons over.
///
/// Reuses [`crate::detect_wsl_summary`] for the plumbing it already probes rather
/// than restating those paths, and adds the facts no existing caller needed: the
/// WSL major version, whether the distro release clears the supported floor, and
/// the Windows host driver version.
pub(super) fn probe_wsl(e: &mut Examination) {
    let summary = crate::detect_wsl_summary();
    let (host_reachable, host_driver_version) = host_driver_fields(crate::detect_wsl_host_driver());
    let rocminfo = which("rocminfo");
    let sight = rocminfo.then(probe_rocminfo_sight);
    e.wsl = Some(WslFacts {
        version: if crate::is_wsl1_kernel(&e.kernel_release) {
            1
        } else {
            2
        },
        dxg_device: summary.as_ref().is_some_and(|s| s.dxg_device),
        dxcore: summary.as_ref().is_some_and(|s| s.dxcore),
        wsl_lib_dir: crate::host_path("/usr/lib/wsl/lib").is_dir(),
        librocdxg: summary.as_ref().is_some_and(|s| s.librocdxg),
        rocdxg_dids: summary.as_ref().is_some_and(|s| s.rocdxg_dids),
        // `None` when ldconfig itself could not be run, which the summary's
        // bool cannot express -- recover it from the same source the summary used.
        ldconfig_librocdxg: crate::ldconfig_lists_librocdxg(),
        librocdxg_on_ld_library_path: summary
            .as_ref()
            .is_some_and(|s| s.librocdxg_on_ld_library_path),
        librocdxg_beside_runtime: summary.as_ref().is_some_and(|s| s.librocdxg_beside_runtime),
        rocminfo,
        rocm_sees_gpu: sight.as_ref().and_then(|sight| sight.sees_gpu),
        distro_supported: distro_clears_wsl_floor(&e.distro_id, &e.distro_version),
        host_driver_version,
        host_reachable,
        locally_probed: true,
    });
    sync_wsl_facts_and_record_sight(e, sight);
    e.notes.push(WSL_PLATFORM_NOTE.to_owned());
}

/// Mirror the WSL facts onto the shared fields, then record what the `rocminfo`
/// run could not say.
///
/// One function so the order is held in one place: [`RocminfoSight::record_in`]
/// overrides the status [`sync_shared_fields_from_wsl`] writes, and run first it
/// would be overwritten with `unknown`.
fn sync_wsl_facts_and_record_sight(e: &mut Examination, sight: Option<RocminfoSight>) {
    sync_shared_fields_from_wsl(e);
    if let Some(sight) = sight {
        sight.record_in(e);
    }
}

/// Flatten a host-driver probe into the two [`WslFacts`] fields that carry it.
///
/// One place, so the in-guest and host-side probes cannot drift on the point
/// that matters: `None` means the question went unanswered, and `Some("")` means
/// it was answered with "no AMD adapter". Only the second is evidence.
fn host_driver_fields(probe: crate::WslHostDriverProbe) -> (bool, Option<String>) {
    match probe {
        crate::WslHostDriverProbe::Unreachable => (false, None),
        crate::WslHostDriverProbe::NoAmdDisplay => (true, Some(String::new())),
        crate::WslHostDriverProbe::Version(version) => (true, Some(version)),
    }
}

/// Collect the WSL facts from *outside* the distro, over `wsl.exe`.
///
/// Emits `key=value` lines rather than JSON so the guest side needs nothing but
/// a POSIX shell. The Python preflight this replaces injected a Python program
/// and so required `python3` in the distro — on a machine being checked precisely
/// because it is not set up yet.
///
/// `librocdxg` is globbed across `/opt/rocm*` for the same reason the in-guest
/// probe resolves it across installs: a versioned root must not read as missing.
///
/// The distro's `id`/`version` fields fall back from `/etc/os-release` to
/// `/usr/lib/os-release` per `os-release(5)`, matching every other reader in
/// this crate — this is the one that runs inside the distro over `wsl.exe`
/// rather than through [`crate::host_path`], so it needs its own copy of the
/// fallback rather than sharing `hardware_root::read_os_release`.
///
/// `rocminfo` is the one command here that can hang, and a hang would end as the
/// limit of the whole `wsl.exe -d` run ([`WSL_INSPECT_TIMEOUT`]), which discards
/// every other line. Where the distribution has a `timeout` command it runs under
/// 15 s of its own, well inside that run's limit with room for a distribution that
/// starts slowly, and `rocmgfx` says whether it finished: `1` or `0` when it did,
/// `timeout:<seconds>` when it did not, which [`examination_from_remote_answer`]
/// reads as a run that ran out of time. The verdict is the line printed by a shell
/// that `timeout` runs, around the `rocminfo | grep` pipeline inside it, and
/// `timeout`'s own exit status is never read: `rocminfo`'s status does not reach
/// `timeout` (the shell's status is that of the line it prints), so a verdict
/// that is missing is the only sign of a run that did not finish. That shell's pipeline
/// sends `grep`'s output to `/dev/null`, so when `timeout` signals only the shell
/// and leaves a `rocminfo` and its `grep` running, neither holds the capture open
/// and the wait ends with the shell. No verdict printed means `rocminfo` did not
/// finish, or `timeout` could not run the shell. A distribution without a `timeout`
/// command runs `rocminfo` with no limit, as the script always did; the rows of
/// both are pinned in `remote_script_tests.rs`.
const WSL_REMOTE_PROBE: &str = r#"
echo "kernel=$(uname -r 2>/dev/null)"
if [ -e /dev/dxg ]; then echo dxg=1; else echo dxg=0; fi
if [ -e /usr/lib/wsl/lib/libdxcore.so ]; then echo dxcore=1; else echo dxcore=0; fi
if [ -d /usr/lib/wsl/lib ]; then echo wsllib=1; else echo wsllib=0; fi
if ls /opt/rocm*/lib/librocdxg.so >/dev/null 2>&1 \
  || ls /usr/local/rocm*/lib/librocdxg.so >/dev/null 2>&1; then echo librocdxg=1; else echo librocdxg=0; fi
if ls /opt/rocm*/share/rocdxg/dids.conf >/dev/null 2>&1 \
  || ls /usr/local/rocm*/share/rocdxg/dids.conf >/dev/null 2>&1; then echo dids=1; else echo dids=0; fi
beside=0
for d in /opt/rocm*/lib /usr/local/rocm*/lib; do
  if [ -e "$d/librocdxg.so" ] \
    && { [ -e "$d/libhsa-runtime64.so.1" ] || [ -e "$d/libhsa-runtime64.so" ]; }; then beside=1; break; fi
done
echo librocdxg_beside_runtime=$beside
for ldc in ldconfig /sbin/ldconfig /usr/sbin/ldconfig; do
  if cache=$(command -v "$ldc" >/dev/null 2>&1 && "$ldc" -p 2>/dev/null); then
    case "$cache" in *librocdxg.so*) echo ldconfig=1 ;; *) echo ldconfig=0 ;; esac
    break
  fi
done
if command -v rocminfo >/dev/null 2>&1; then
  echo rocminfo=1
  if command -v timeout >/dev/null 2>&1; then
    rocminfo_limit=15
    rocmgfx=$(timeout "$rocminfo_limit" sh -c 'if rocminfo 2>/dev/null | grep -qi gfx >/dev/null; then echo 1; else echo 0; fi' 2>/dev/null)
    case "$rocmgfx" in
      0|1) echo "rocmgfx=$rocmgfx" ;;
      *) echo "rocmgfx=timeout:$rocminfo_limit" ;;
    esac
  elif rocminfo 2>/dev/null | grep -qi gfx; then echo rocmgfx=1; else echo rocmgfx=0; fi
else
  echo rocminfo=0
fi
try_os_release() {
  if [ -e "$1" ]; then . "$1" 2>/dev/null
  elif [ -e "$2" ]; then . "$2" 2>/dev/null
  fi
}
try_os_release /etc/os-release /usr/lib/os-release
echo "id=${ID}"
echo "version=${VERSION_ID}"
"#;

/// The `try_os_release` shell function embedded in [`WSL_REMOTE_PROBE`]: sources
/// `$1`, falling back to `$2` per `os-release(5)` when `$1` does not exist — an
/// existence check (`[ -e ... ]`), not a readability one, so a permission-denied
/// primary is not silently replaced by a possibly stale fallback.
///
/// Duplicated as its own constant, with the paths left as parameters, so the
/// test below can run this exact function body against temp-directory paths
/// instead of the real `/etc`; [`try_os_release_fn_is_embedded_in_the_wsl_remote_probe`]
/// guards against the two drifting apart.
#[cfg(test)]
const TRY_OS_RELEASE_FN: &str = "try_os_release() {\n  if [ -e \"$1\" ]; then . \"$1\" 2>/dev/null\n  elif [ -e \"$2\" ]; then . \"$2\" 2>/dev/null\n  fi\n}";

/// Parse `wsl.exe -l -q` into distribution names.
///
/// `-q` prints one bare name per line, so the whole line is the name. It is NOT
/// split on whitespace: `wsl --import "My Distro"` is legal, and truncating that
/// to `My` would both fail to match what the user asked for and hand a wrong
/// name to `wsl.exe -d`.
///
/// The header and `*` handling below is for tolerance only — `-q` emits neither,
/// but a caller passing `-l -v` should not silently get its header row back as a
/// distribution.
#[must_use]
pub fn parse_wsl_distro_list(text: &str) -> Vec<String> {
    text.replace('\u{0}', "")
        .lines()
        .filter_map(|raw| {
            let line = raw.trim();
            if line.is_empty() || line.to_uppercase().starts_with("NAME") {
                return None;
            }
            let line = line.strip_prefix('*').map_or(line, str::trim);
            (!line.is_empty()).then(|| line.to_owned())
        })
        .collect()
}

fn parse_remote_flag(fields: &BTreeMap<String, String>, key: &str) -> bool {
    fields.get(key).is_some_and(|value| value == "1")
}

/// A remote flag that can also report that the question went unanswered.
fn parse_remote_tristate(fields: &BTreeMap<String, String>, key: &str) -> Option<bool> {
    match fields.get(key).map(String::as_str) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// Inspect a WSL distribution from the Windows host.
///
/// Returns an [`Examination`] the ordinary catalog can be run against, so the
/// host-side check and the in-distro one share a single set of rules. Nothing
/// needs to be installed in the target distro.
///
/// # Errors
///
/// When `wsl.exe` is unavailable, no distribution matches, or the probe cannot
/// be run inside the selected distribution.
pub fn probe_wsl_distro_from_host(distro: Option<&str>) -> Result<Examination, String> {
    probe_wsl_distro_with(distro, "wsl.exe", MEDIUM, WSL_INSPECT_TIMEOUT)
}

/// The name the refusals and notes give `wsl.exe`, whatever path it was run by.
const WSL_EXE: &str = "wsl.exe";

/// How long the remote probe gets inside the selected distribution.
const WSL_INSPECT_TIMEOUT: Duration = Duration::from_secs(30);

/// [`probe_wsl_distro_from_host`] with the program and the two limits passed in,
/// so a test runs a stand-in program and limits it can wait out.
fn probe_wsl_distro_with(
    distro: Option<&str>,
    program: &str,
    list_timeout: Duration,
    inspect_timeout: Duration,
) -> Result<Examination, String> {
    if !which(program) {
        return Err(
            "wsl.exe was not found; inspecting a distribution this way only works from the Windows host"
                .to_owned(),
        );
    }
    // `-q` prints names only. `-l -v` adds a header row that is localised, and a
    // header the parser fails to recognise is not skipped -- it is taken for a
    // distribution name.
    let (listing, listed) = run_utf16le(program, &["-l", "-q"], list_timeout);
    let (selected, list_note) =
        choose_distro_from_listing(distro, &listing, &listed, list_timeout)?;

    let capture = run(
        program,
        &["-d", &selected, "--exec", "/bin/sh", "-c", WSL_REMOTE_PROBE],
        inspect_timeout,
    );
    examination_from_remote_answer(
        distro,
        &selected,
        list_note.as_deref(),
        &capture,
        inspect_timeout,
        || host_driver_fields(crate::detect_local_windows_host_driver()),
    )
}

/// Fold a finished `wsl.exe -l -q` run into the distribution to inspect and, where
/// the listing may be short, the note about it.
///
/// A list cut short can lack the distribution asked for, or the other one that
/// makes the only one listed not the only one installed, so the shortfall goes
/// into the refusal and, where a distribution was chosen for the user, beside
/// the facts.
fn choose_distro_from_listing(
    distro: Option<&str>,
    listing: &CommandCapture,
    listed: &str,
    timeout: Duration,
) -> Result<(String, Option<String>), String> {
    if !listing.succeeded() {
        return Err(if listing.outcome.ran_out_of_time() {
            format!(
                "could not list WSL distributions; {}",
                ended_phrase(WSL_EXE, listing.outcome, timeout)
            )
        } else {
            "could not list WSL distributions".to_owned()
        });
    }
    let list_note = listing.incomplete_output_note();
    let distros = parse_wsl_distro_list(listed);
    let selected = select_wsl_distro(distro, &distros).map_err(|why| match list_note {
        Some(note) => format!("{why}; the WSL distribution list may be incomplete ({note})"),
        None => why,
    })?;
    Ok((selected, list_note.map(str::to_owned)))
}

/// Fold a finished `wsl.exe -d <distro> --exec /bin/sh -c <probe>` run into the
/// examination, or into the refusal when it did not exit `0`.
///
/// `host_driver` is asked only once the answer is accepted, because it queries
/// the Windows host and a refused run has no use for the result.
fn examination_from_remote_answer(
    distro: Option<&str>,
    selected: &str,
    list_note: Option<&str>,
    capture: &CommandCapture,
    inspect_timeout: Duration,
    host_driver: impl FnOnce() -> (bool, Option<String>),
) -> Result<Examination, String> {
    if !capture.succeeded() {
        // A run that hit its limit does not say the distribution is stopped: it may
        // have started slowly, or a command in the script may not have finished
        // (`WSL_REMOTE_PROBE` bounds `rocminfo` only where the distribution has a
        // `timeout` command, and runs nothing else under a limit), so the refusal
        // says only that the probe did not finish in time.
        return Err(if capture.outcome.ran_out_of_time() {
            format!(
                "could not inspect '{selected}'; {}, so the probe inside the distribution did not finish",
                ended_phrase(WSL_EXE, capture.outcome, inspect_timeout)
            )
        } else {
            format!(
                "could not inspect '{selected}'; the distribution may be stopped or unreachable"
            )
        });
    }
    let fields: BTreeMap<String, String> = capture
        .stdout
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();
    let (host_reachable, host_driver_version) = host_driver();

    let mut e = Examination {
        os_family: "linux".to_owned(),
        is_wsl: true,
        kernel_release: fields.get("kernel").cloned().unwrap_or_default(),
        distro_id: fields.get("id").cloned().unwrap_or_default(),
        distro_version: fields.get("version").cloned().unwrap_or_default(),
        ..Examination::default()
    };
    if let Some(note) = list_note.filter(|_| distro.is_none()) {
        e.notes.push(format!(
            "the WSL distribution list may be incomplete ({note}); '{selected}' may not be the only distribution installed"
        ));
    }
    if let Some(why) = capture.incomplete_output_note() {
        e.notes.push(format!(
            "the answer from '{selected}' may be incomplete ({why}); a fact missing from it reads as absent or unknown"
        ));
    }
    let rocminfo = parse_remote_flag(&fields, "rocminfo");
    e.wsl = Some(WslFacts {
        version: if crate::is_wsl1_kernel(&e.kernel_release) {
            1
        } else {
            2
        },
        dxg_device: parse_remote_flag(&fields, "dxg"),
        dxcore: parse_remote_flag(&fields, "dxcore"),
        wsl_lib_dir: parse_remote_flag(&fields, "wsllib"),
        librocdxg: parse_remote_flag(&fields, "librocdxg"),
        rocdxg_dids: parse_remote_flag(&fields, "dids"),
        ldconfig_librocdxg: parse_remote_tristate(&fields, "ldconfig"),
        // The remote script runs in a non-login shell with none of the user's
        // environment, so there is no `LD_LIBRARY_PATH` to ask about.
        librocdxg_on_ld_library_path: false,
        // Files, not environment, so the remote script can answer this one.
        librocdxg_beside_runtime: parse_remote_flag(&fields, "librocdxg_beside_runtime"),
        rocminfo,
        // `None` when the answer ended before the `rocmgfx` line: a missing line is
        // not "rocminfo listed no GPU", which `check_wsl_6_host_driver_too_old`
        // reads as evidence of an old Windows driver.
        rocm_sees_gpu: rocminfo
            .then(|| parse_remote_tristate(&fields, "rocmgfx"))
            .flatten(),
        distro_supported: distro_clears_wsl_floor(&e.distro_id, &e.distro_version),
        // Running on the host, the driver is a local question rather than one
        // that has to cross the interop boundary. It can still go unanswered —
        // the inventory query can fail — and that must stay distinguishable from
        // "the host has no AMD adapter", which is a finding.
        host_driver_version,
        host_reachable,
        locally_probed: false,
    });
    // A `rocminfo` the script cut off is recorded as the host-side one is, after the
    // shared fields are mirrored (see `sync_wsl_facts_and_record_sight`).
    let sight = rocminfo
        .then(|| remote_rocminfo_limit(&fields))
        .flatten()
        .map(|limit| RocminfoSight::ran_out_of_time(CommandOutcome::TimedOut, limit));
    sync_wsl_facts_and_record_sight(&mut e, sight);
    e.status = "wsl".to_owned();
    Ok(e)
}

/// The limit a `rocminfo` run inside the distribution ran out of, from the
/// `rocmgfx=timeout:<seconds>` line [`WSL_REMOTE_PROBE`] prints for one that did not
/// finish. `None` for any other line, one that is not a whole number of seconds
/// included: an answer this cannot read is left as the unanswered question it is,
/// and is not given a limit it did not state.
fn remote_rocminfo_limit(fields: &BTreeMap<String, String>) -> Option<Duration> {
    let seconds = fields.get("rocmgfx")?.strip_prefix("timeout:")?;
    // Digits only: `parse` would also accept a leading `+`.
    if !seconds.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    seconds.parse().ok().map(Duration::from_secs)
}

/// Choose which WSL distribution to inspect, given the requested name (if
/// any) and the list of installed ones.
///
/// Pulled out of [`probe_wsl_distro_from_host`] so this refusal logic -- one
/// of the few genuinely host-independent, blocking checks in the WSL host
/// path -- can be exercised without `wsl.exe`, which the rest of that
/// function requires and which this crate's e2e coverage otherwise never
/// touches on a non-Windows test runner.
fn select_wsl_distro(distro: Option<&str>, distros: &[String]) -> Result<String, String> {
    match distro {
        Some(name) => {
            if !distros.iter().any(|d| d.eq_ignore_ascii_case(name)) {
                return Err(format!(
                    "no WSL distribution named '{name}'; found: {}",
                    distros.join(", ")
                ));
            }
            Ok(name.to_owned())
        }
        None => match distros {
            [] => Err("no WSL distributions were found".to_owned()),
            [only] => Ok(only.clone()),
            many => Err(format!(
                "several WSL distributions are installed; name one with --distro: {}",
                many.join(", ")
            )),
        },
    }
}

/// Whether `rocminfo` enumerates a GPU agent.
///
/// Only the yes/no answer is taken. Parsing the agents into `gpus` is the job of
/// the bare-metal probe, which stays skipped here — this exists so the WSL
/// catalog can tell "the plumbing is complete but no device is reachable" from
/// "the plumbing is incomplete", which is the difference between blaming the
/// Windows host driver and blaming the distro.
fn probe_rocminfo_sight() -> RocminfoSight {
    probe_rocminfo_sight_with("rocminfo", MEDIUM)
}

/// What one `rocminfo` run said about whether the runtime sees a GPU.
struct RocminfoSight {
    /// `None` when the run cannot answer the question: it ran out of its limit, or
    /// its list may be short and shows no GPU. Absence from a list that was cut off
    /// is not evidence that no GPU is there, and the checks that blame the host
    /// driver read only `Some(false)` (`check_wsl_6_host_driver_too_old` in
    /// `diagnose/wsl.rs`).
    sees_gpu: Option<bool>,
    /// The `probe_failures` entry of a run that ran out of its limit. Its presence
    /// makes `rocminfo_status` read `timed-out`, as it does on native Linux.
    timed_out: Option<String>,
    /// Why a run that exited `0` may have lost output.
    short_note: Option<String>,
}

impl RocminfoSight {
    /// A run that ran out of its limit, worded for how it ended. Shared by the run
    /// on this host and the one inside a distribution inspected over `wsl.exe`, so
    /// the two cannot word the same hang differently.
    fn ran_out_of_time(outcome: CommandOutcome, timeout: Duration) -> Self {
        Self {
            sees_gpu: None,
            timed_out: Some(format!(
                "{}; GPU visibility not determined",
                ended_phrase("rocminfo", outcome, timeout)
            )),
            short_note: None,
        }
    }

    /// Record what the run could not say in the examination: the status and the
    /// failure of a run that was cut off, and the note of a short one. Called after
    /// [`sync_shared_fields_from_wsl`], whose status it overrides, by
    /// [`sync_wsl_facts_and_record_sight`].
    fn record_in(self, e: &mut Examination) {
        if let Some(failure) = self.timed_out {
            e.rocminfo_status = "timed-out".to_owned();
            e.probe_failures.push(failure);
        }
        if let Some(note) = self.short_note {
            e.notes.push(note);
        }
    }
}

/// [`probe_rocminfo_sight`] with the program and its limit passed in, so a test
/// runs a stand-in program and a limit it can wait out.
fn probe_rocminfo_sight_with(program: &str, timeout: Duration) -> RocminfoSight {
    rocminfo_sight_from(&run(program, &[], timeout), timeout)
}

/// [`probe_rocminfo_sight_with`] on a finished run, so a test on any host can hand
/// it an ending of its choosing.
fn rocminfo_sight_from(capture: &CommandCapture, timeout: Duration) -> RocminfoSight {
    if capture.outcome.ran_out_of_time() {
        return RocminfoSight::ran_out_of_time(capture.outcome, timeout);
    }
    if !capture.succeeded() {
        return RocminfoSight {
            sees_gpu: Some(false),
            timed_out: None,
            short_note: None,
        };
    }
    let lists_a_gpu = capture.stdout.to_lowercase().contains("gfx");
    let short_note = capture.incomplete_output_note().map(|why| {
        format!(
            "rocminfo output may be incomplete ({why}); a GPU agent may be missing from the list"
        )
    });
    RocminfoSight {
        sees_gpu: if lists_a_gpu {
            Some(true)
        } else if short_note.is_some() {
            None
        } else {
            Some(false)
        },
        timed_out: None,
        short_note,
    }
}

/// Mirror the WSL facts onto the shared fields the cross-platform checks read.
///
/// Those checks (PATH, the wheel/ROCm pairing) are valid on WSL and enabled
/// there, but they read fields the bare-metal GPU probe populates — and that
/// probe is skipped here. Left at their defaults they do not read as "unknown",
/// they read as "absent": `rocminfo_present: false` made the PATH check score 50
/// on every WSL host that had ROCm installed.
fn sync_shared_fields_from_wsl(e: &mut Examination) {
    let Some(wsl) = e.wsl.as_ref() else {
        return;
    };
    e.rocminfo_present = wsl.rocminfo;
    e.rocminfo_status = match (wsl.rocminfo, wsl.rocm_sees_gpu) {
        (false, _) => "missing".to_owned(),
        (true, Some(true)) => "ok".to_owned(),
        (true, Some(false)) => "no-agents".to_owned(),
        (true, None) => "unknown".to_owned(),
    };
}

/// Whether the distro release clears the WSL floor in [`WSL_MIN_UBUNTU`].
///
/// `None` means the release could not be read as a `major.minor` pair. That is
/// deliberately not "supported": an unparseable release is not evidence of a good
/// one, and reporting a perfect host on a release nobody could identify is how a
/// user ends up chasing a GPU fault that is really a glibc floor.
///
/// Only Ubuntu carries a floor today, because that is the only distro the WSL
/// path documents. Anything else returns `None` rather than a false verdict.
pub(super) fn distro_clears_wsl_floor(distro_id: &str, distro_version: &str) -> Option<bool> {
    if !distro_id.eq_ignore_ascii_case("ubuntu") {
        return None;
    }
    let (major, minor) = distro_version.split_once('.')?;
    let major: u32 = major.parse().ok()?;
    let minor: u32 = minor.parse().ok()?;
    Some((major, minor) >= WSL_MIN_UBUNTU)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe_exec::decode_utf16le;

    /// Ported from the Python preflight this replaced, whose `wsl.exe` parser
    /// was covered by a self-test that CI ran on both lanes. That coverage has to
    /// land here, or deleting the script quietly drops it.
    #[test]
    fn the_distro_list_survives_the_markers_wsl_puts_around_it() {
        // `-l -q` prints one bare name per line, which is what the probe asks
        // for.
        assert_eq!(
            parse_wsl_distro_list("Ubuntu\nDebian\n"),
            vec!["Ubuntu", "Debian"]
        );
        assert_eq!(
            parse_wsl_distro_list("Ubuntu-24.04\n"),
            vec!["Ubuntu-24.04"]
        );

        // A name may contain spaces: `wsl --import "My Distro"` is legal.
        // Splitting on whitespace truncated it to "My", which then neither
        // matched what the user asked for nor named a real distribution when
        // handed back to `wsl.exe -d`.
        assert_eq!(
            parse_wsl_distro_list("My Distro\nUbuntu\n"),
            vec!["My Distro", "Ubuntu"]
        );

        // The NUL padding of the raw UTF-16 output must not become part of a
        // name, and blank lines are not distributions.
        assert_eq!(
            parse_wsl_distro_list("\0U\0b\0u\0n\0t\0u\0\n\0"),
            vec!["Ubuntu"]
        );
        assert!(parse_wsl_distro_list("").is_empty());
        assert!(parse_wsl_distro_list("\n\n  \n").is_empty());

        // Tolerance only: `-q` emits no header, but a `-l -v` header must never
        // come back as a distribution named "NAME".
        assert!(parse_wsl_distro_list("  NAME   STATE   VERSION\n").is_empty());
    }

    #[test]
    fn a_host_that_could_not_be_queried_is_unknown_not_driverless() {
        use crate::WslHostDriverProbe;

        // The distinction the catalog acts on. An earlier version flattened this
        // to `Option<String>` and defaulted the `None`, so "could not ask the
        // host" arrived as `Some("")` -- which reads as "the host has no AMD
        // adapter" and reported a missing driver on a machine never looked at.
        assert_eq!(
            host_driver_fields(WslHostDriverProbe::Unreachable),
            (false, None),
            "unreachable must stay unknown"
        );
        assert_eq!(
            host_driver_fields(WslHostDriverProbe::NoAmdDisplay),
            (true, Some(String::new())),
            "answered with no adapter is evidence, and is not the same thing"
        );
        assert_eq!(
            host_driver_fields(WslHostDriverProbe::Version("32.0.1".to_owned())),
            (true, Some("32.0.1".to_owned()))
        );
    }

    #[test]
    fn a_named_distro_that_does_not_exist_is_refused() {
        // This is the blocking refusal `probe_wsl_distro_from_host` returns
        // to the caller of `rocm diagnose --distro <name>` -- a plain error,
        // not a `continue-on-error` note the e2e suite can shrug off. It sat
        // behind `wsl.exe` and was untested outside a real Windows+WSL host,
        // which is not a lane this crate's unit tests run on.
        let distros = vec!["Ubuntu".to_owned(), "Debian".to_owned()];
        let err = select_wsl_distro(Some("Fedora"), &distros).expect_err("must be refused");
        assert!(err.contains("Fedora"), "names the distro asked for: {err}");
        assert!(err.contains("Ubuntu"), "lists what does exist: {err}");
        assert!(err.contains("Debian"), "lists what does exist: {err}");
    }

    #[test]
    fn a_named_distro_that_exists_is_selected_case_insensitively() {
        // Matched case-insensitively against the installed list, but the name
        // handed to `wsl.exe -d` afterwards is what the caller typed, not the
        // list's original casing -- pre-existing behavior, preserved as-is by
        // this extraction.
        let distros = vec!["Ubuntu-24.04".to_owned()];
        assert_eq!(
            select_wsl_distro(Some("ubuntu-24.04"), &distros).expect("must be selected"),
            "ubuntu-24.04"
        );
    }

    #[test]
    fn no_distro_named_falls_back_to_the_lone_one_or_refuses_ambiguity() {
        assert_eq!(
            select_wsl_distro(None, &["Ubuntu".to_owned()]).expect("the only one"),
            "Ubuntu"
        );
        assert!(select_wsl_distro(None, &[]).is_err(), "nothing installed");
        let many = vec!["Ubuntu".to_owned(), "Debian".to_owned()];
        let err = select_wsl_distro(None, &many).expect_err("ambiguous without --distro");
        assert!(
            err.contains("--distro"),
            "tells the user how to resolve it: {err}"
        );
    }

    #[test]
    fn sync_shared_fields_from_wsl_copies_the_actual_rocminfo_values() {
        // The fields the cross-platform PATH and wheel/ROCm checks read.
        // Asserting only that they are *set* would still pass if the sync
        // copied the wrong value or a hardcoded default -- assert the actual
        // values reached from each distinct `WslFacts` fixture instead.
        let mut missing = Examination {
            wsl: Some(WslFacts {
                rocminfo: false,
                rocm_sees_gpu: None,
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_shared_fields_from_wsl(&mut missing);
        assert!(!missing.rocminfo_present);
        assert_eq!(missing.rocminfo_status, "missing");

        let mut healthy = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: Some(true),
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_shared_fields_from_wsl(&mut healthy);
        assert!(healthy.rocminfo_present);
        assert_eq!(healthy.rocminfo_status, "ok");

        let mut no_agents = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: Some(false),
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_shared_fields_from_wsl(&mut no_agents);
        assert!(no_agents.rocminfo_present);
        assert_eq!(no_agents.rocminfo_status, "no-agents");

        let mut unasked = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: None,
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_shared_fields_from_wsl(&mut unasked);
        assert!(unasked.rocminfo_present);
        assert_eq!(unasked.rocminfo_status, "unknown");
    }

    #[test]
    fn probe_wsl_leaves_rocminfo_status_synced_not_at_its_uninitialized_default() {
        // `probe_wsl` never sets `rocminfo_status` itself -- only
        // `sync_shared_fields_from_wsl`, called at its very end, does. If that
        // call were ever removed, this field would stay at
        // `Examination::default()`'s empty string on every host, WSL or not,
        // regardless of whether rocminfo happens to be installed here -- so
        // this holds without depending on real host state, unlike a test that
        // compared against the actual probed rocminfo presence.
        let mut e = Examination::default();
        probe_wsl(&mut e);
        assert_ne!(
            e.rocminfo_status, "",
            "sync_shared_fields_from_wsl must have run and set a real status"
        );
    }

    /// The consumer of `kernel_release` for the WSL facts. The kernel read is a
    /// pair of the host-probing note ("Kernel version"); this pins what
    /// `probe_wsl` makes of each string the two reads can hand it, including
    /// the empty string a failed read leaves: a WSL 1 style release is version
    /// 1, a WSL 2 style one and an empty one are version 2.
    #[test]
    fn probe_wsl_reads_the_wsl_version_from_the_kernel_release() {
        for (release, version) in [
            ("4.4.0-19041-Microsoft", 1),
            ("5.15.167.4-microsoft-standard-WSL2", 2),
            ("4.19.104-microsoft-standard", 2),
            ("", 2),
        ] {
            let mut e = Examination {
                kernel_release: release.to_owned(),
                ..Examination::default()
            };
            probe_wsl(&mut e);
            assert_eq!(
                e.wsl.as_ref().map(|wsl| wsl.version),
                Some(version),
                "{release:?}"
            );
        }
    }

    #[test]
    fn the_distro_list_decodes_as_utf16_whatever_script_it_is_in() {
        fn utf16le(text: &str, bom: bool) -> Vec<u8> {
            let mut bytes = if bom { vec![0xFF, 0xFE] } else { Vec::new() };
            for unit in text.encode_utf16() {
                bytes.extend_from_slice(&unit.to_le_bytes());
            }
            bytes
        }

        assert_eq!(decode_utf16le(&utf16le("Ubuntu\n", true)), "Ubuntu\n");
        assert_eq!(decode_utf16le(&utf16le("Ubuntu\n", false)), "Ubuntu\n");
        assert_eq!(decode_utf16le(b""), "");

        // The reason this is decoded by declaration rather than sniffed: in a
        // Latin or Cyrillic script every UTF-16LE byte is below 0x80, so the
        // bytes are *valid UTF-8* and decode without error into mojibake. Read
        // as UTF-8 these names come back as "#\u{4}1\u{4}..." rather than
        // failing, so no validity or NUL-density test could catch them.
        for name in [
            "Ubuntu-24.04\nÉtat\n",
            "Ubuntu\nУбунту\n",
            "Ubuntu\n日本語\n",
        ] {
            assert_eq!(decode_utf16le(&utf16le(name, true)), name);
            assert_eq!(decode_utf16le(&utf16le(name, false)), name);
        }

        // A non-ASCII name must survive all the way through the parser.
        assert_eq!(
            parse_wsl_distro_list(&decode_utf16le(&utf16le("Ubuntu\nУбунту\n", true))),
            vec!["Ubuntu", "Убунту"]
        );

        // An odd trailing byte is dropped rather than panicking.
        let mut truncated = utf16le("Ubuntu", false);
        truncated.push(0x00);
        assert_eq!(decode_utf16le(&truncated), "Ubuntu");
    }

    /// Ported from the same Python preflight, which owned this rule until the
    /// catalog took it over. Its version was well covered and its tests went with
    /// it, so the coverage has to live here or the floor becomes an untested
    /// constant.
    #[test]
    fn the_distro_floor_fails_closed_on_anything_it_cannot_read() {
        for supported in ["24.04", "24.10", "25.04", "26.04", "28.04"] {
            assert_eq!(
                distro_clears_wsl_floor("ubuntu", supported),
                Some(true),
                "ubuntu {supported} clears the floor"
            );
        }
        // 22.04 ships glibc 2.35, below the 2.38 / GLIBCXX_3.4.32 floor the
        // engines are linked against, so it cannot run them at all.
        assert_eq!(distro_clears_wsl_floor("ubuntu", "22.04"), Some(false));
        assert_eq!(distro_clears_wsl_floor("ubuntu", "20.04"), Some(false));

        // Unreadable is `None`, never `Some(true)`. Reporting a release nobody
        // could parse as supported is how a user ends up chasing a GPU fault
        // that is really a glibc floor -- but claiming it is too old would send
        // them to reinstall a perfectly good distro, so neither answer is safe.
        for unreadable in ["24.04.1", "unknown", "", "24", "24.x", "..", "24.04.1.2"] {
            assert_eq!(
                distro_clears_wsl_floor("ubuntu", unreadable),
                None,
                "{unreadable:?} cannot be read as a release"
            );
        }

        // Only Ubuntu carries a documented floor. Anything else abstains rather
        // than applying Ubuntu's numbering to a distro that does not share it --
        // Debian 12 is not "below 24.04".
        for other in ["debian", "fedora", "arch", ""] {
            assert_eq!(distro_clears_wsl_floor(other, "12.0"), None, "{other}");
        }
        assert_eq!(distro_clears_wsl_floor("UBUNTU", "24.04"), Some(true));
    }

    /// Guards [`TRY_OS_RELEASE_FN`] against drifting from the copy embedded in
    /// [`WSL_REMOTE_PROBE`]: the test below exercises the standalone constant,
    /// so if a future edit touches one and not the other, this catches it
    /// rather than the test silently proving the wrong logic.
    #[test]
    fn try_os_release_fn_is_embedded_in_the_wsl_remote_probe() {
        assert!(
            WSL_REMOTE_PROBE.contains(TRY_OS_RELEASE_FN),
            "WSL_REMOTE_PROBE's os-release handling has drifted from the tested function"
        );
    }

    /// The WSL remote probe's `try_os_release` shell function, run for real
    /// under `/bin/sh` against temp-directory paths rather than the real
    /// `/etc`: it sources the first path that exists, falling back to the
    /// second only when the first is absent, matching `os-release(5)` and the
    /// Rust-side `hardware_root::read_os_release`.
    #[cfg(target_os = "linux")]
    #[test]
    fn try_os_release_sources_the_fallback_only_when_the_primary_is_absent() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let primary = dir.path().join("primary");
        let fallback = dir.path().join("fallback");
        std::fs::write(&fallback, "ID=fallback\n").expect("write fallback");

        let script = format!("{TRY_OS_RELEASE_FN}\ntry_os_release \"$1\" \"$2\"\necho \"id=$ID\"");
        let run = || {
            std::process::Command::new("sh")
                .arg("-c")
                .arg(&script)
                .arg("sh")
                .arg(&primary)
                .arg(&fallback)
                .output()
                .expect("run sh")
        };

        let before = run();
        assert_eq!(
            String::from_utf8_lossy(&before.stdout).trim(),
            "id=fallback",
            "stderr: {}",
            String::from_utf8_lossy(&before.stderr)
        );

        std::fs::write(&primary, "ID=primary\n").expect("write primary");
        let after = run();
        assert_eq!(
            String::from_utf8_lossy(&after.stdout).trim(),
            "id=primary",
            "stderr: {}",
            String::from_utf8_lossy(&after.stderr)
        );
    }

    /// `[ -e "$1" ]` is an existence check, not a readability one: a primary
    /// that exists but cannot be sourced (here, a directory in its place, the
    /// same portable non-readable fixture the Rust-side test above uses)
    /// must not fall through to the `elif` and source the fallback — that
    /// would silently read a file that may not describe this host, matching
    /// `hardware_root::read_os_release`'s own non-absence rule.
    ///
    /// This is deliberately a directory, not a permission-denied file: CI
    /// commonly runs as root, where a `chmod 000` file is still readable, so
    /// a mode-000 fixture would pass or fail depending on who runs it. A
    /// directory fails to source for a different, root-safe reason ("is a
    /// directory"), which is enough to prove this one claim — existence is
    /// not readability — but is **not** the same failure mode as a genuinely
    /// unreadable primary. Under `/bin/sh` (`dash` on Debian/Ubuntu),
    /// sourcing a *permission-denied* file is a fatal shell-level error that
    /// aborts the whole embedded script immediately, not just this function —
    /// a materially different outcome than "`$ID` stays unset" and one this
    /// test does not exercise. That abort-on-unreadable-primary behavior
    /// predates the `/usr/lib/os-release` fallback this module adds; fixing
    /// it is out of scope here (tracked as a possible follow-up, not a
    /// blocker for the fallback itself).
    #[cfg(target_os = "linux")]
    #[test]
    fn try_os_release_does_not_source_the_fallback_when_the_primary_is_not_sourceable() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let primary = dir.path().join("primary");
        let fallback = dir.path().join("fallback");
        std::fs::create_dir(&primary).expect("create primary as a directory");
        std::fs::write(&fallback, "ID=fallback\n").expect("write fallback");

        let script = format!("{TRY_OS_RELEASE_FN}\ntry_os_release \"$1\" \"$2\"\necho \"id=$ID\"");
        let output = std::process::Command::new("sh")
            .arg("-c")
            .arg(&script)
            .arg("sh")
            .arg(&primary)
            .arg(&fallback)
            .output()
            .expect("run sh");

        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "id=",
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// The `beside` loop of [`WSL_REMOTE_PROBE`], with its two root globs pointed
    /// at `roots`, run under `/bin/sh`: a typo in the loop or in the key the
    /// parser reads would otherwise make `--distro` quietly report `false`.
    #[cfg(target_os = "linux")]
    fn run_beside_probe(roots: &str) -> String {
        let start = WSL_REMOTE_PROBE
            .find("beside=0")
            .expect("probe has the beside loop");
        let end_marker = "echo librocdxg_beside_runtime=$beside";
        let end = WSL_REMOTE_PROBE
            .find(end_marker)
            .expect("probe emits the beside key")
            + end_marker.len();
        let script =
            WSL_REMOTE_PROBE[start..end].replace("/opt/rocm*/lib /usr/local/rocm*/lib", roots);
        assert!(script.contains(roots), "the root globs moved: {script}");
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(&script)
            .output()
            .expect("run sh");
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_remote_probe_reports_a_library_beside_the_runtime_under_the_key_the_parser_reads() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let lib = dir.path().join("rocm-7/lib");
        std::fs::create_dir_all(&lib).expect("create lib dir");
        let roots = lib.to_str().expect("utf-8 temp path");
        std::fs::write(lib.join("librocdxg.so"), "").expect("plant librocdxg.so");

        // The library alone, with no runtime beside it, does not count.
        let alone = run_beside_probe(roots);
        assert_eq!(alone, "librocdxg_beside_runtime=0");

        for runtime in ["libhsa-runtime64.so.1", "libhsa-runtime64.so"] {
            std::fs::write(lib.join(runtime), "").expect("plant runtime");
            let out = run_beside_probe(roots);
            assert_eq!(out, "librocdxg_beside_runtime=1", "with {runtime}");
            // The parser reads exactly the key the probe printed.
            let fields: BTreeMap<String, String> = out
                .lines()
                .filter_map(|l| l.split_once('='))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect();
            assert!(parse_remote_flag(&fields, "librocdxg_beside_runtime"));
            std::fs::remove_file(lib.join(runtime)).expect("remove runtime");
        }
    }
}

/// What the WSL reads make of each way their program can end, run through the
/// real executor against stand-in programs.
#[cfg(test)]
// Stand-in programs are shell scripts: a Unix test.
#[cfg(unix)]
mod fact_probe_outcome_tests {
    use super::*;
    use crate::test_support::{Ending, plant_stand_in};

    const LIMIT: Duration = Duration::from_secs(1);
    // Longer than `LIMIT`, so a call that swaps the two limits names the wrong one.
    const INSPECT_LIMIT: Duration = Duration::from_secs(2);
    const ROCMINFO_TEXT: &str = "Name: gfx1100";
    const REMOTE_ANSWER: &str = "kernel=5.15.153.1-microsoft-standard-WSL2\ndxg=1\ndxcore=1\nwsllib=1\nlibrocdxg=1\ndids=1\nlibrocdxg_beside_runtime=1\nldconfig=1\nrocminfo=1\nrocmgfx=1\nid=ubuntu\nversion=24.04\n";

    /// How one run of the stand-in `wsl.exe` ends after printing its answer.
    #[derive(Clone, Copy)]
    enum Reply {
        Whole,
        NonZero,
        Hangs,
        WriterLeftBehind,
    }

    pub(super) fn printf_of(bytes: &[u8]) -> String {
        use std::fmt::Write as _;
        let escaped = bytes.iter().fold(String::new(), |mut out, b| {
            write!(out, "\\{b:03o}").expect("write to a String");
            out
        });
        format!("printf '{escaped}'")
    }

    pub(super) fn utf16le(text: &str) -> Vec<u8> {
        text.encode_utf16().flat_map(u16::to_le_bytes).collect()
    }

    fn ending_of(reply: Reply, answer: &[u8]) -> String {
        let print = printf_of(answer);
        match reply {
            Reply::Whole => format!("{print}\nexit 0"),
            Reply::NonZero => format!("{print}\nexit 3"),
            Reply::Hangs => format!("{print}\nexec sleep 30"),
            Reply::WriterLeftBehind => format!("{print}\n(sleep 2; printf late) &\nexit 0"),
        }
    }

    /// A `wsl.exe` that answers `-l -q` as `list` says and `-d` as `inspect` says.
    fn plant_wsl(list: Reply, inspect: Reply) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("wsl-stand-in");
        let script = format!(
            "#!/bin/sh\ncase \"$1\" in\n-l)\n{}\n;;\n-d)\n{}\n;;\nesac\n",
            ending_of(list, &utf16le("Ubuntu\r\n")),
            ending_of(inspect, REMOTE_ANSWER.as_bytes()),
        );
        crate::fake_executable::write_fake_executable(&path, script).expect("plant stand-in");
        let program = path.display().to_string();
        (dir, program)
    }

    fn inspect(list: Reply, inspect: Reply) -> Result<Examination, String> {
        let (_dir, program) = plant_wsl(list, inspect);
        probe_wsl_distro_with(None, &program, LIMIT, INSPECT_LIMIT)
    }

    fn inspect_named(list: Reply, inspect: Reply, name: &str) -> Result<Examination, String> {
        let (_dir, program) = plant_wsl(list, inspect);
        probe_wsl_distro_with(Some(name), &program, LIMIT, INSPECT_LIMIT)
    }

    fn sight(ending: &Ending, text: &str) -> RocminfoSight {
        let (_dir, program) = plant_stand_in(ending, text);
        probe_rocminfo_sight_with(&program, LIMIT)
    }

    #[test]
    fn a_wsl_that_is_not_there_is_refused_by_name() {
        let refused = probe_wsl_distro_with(None, "/nonexistent/wsl-stand-in", LIMIT, LIMIT);
        assert!(
            refused.is_err_and(|why| why.starts_with("wsl.exe was not found")),
            "a missing wsl.exe is refused first"
        );
    }

    #[test]
    fn a_whole_listing_and_a_whole_answer_give_the_examination() {
        let e = inspect(Reply::Whole, Reply::Whole).expect("examination");
        assert_eq!(e.distro_id, "ubuntu");
        assert_eq!(e.wsl.as_ref().map(|w| w.rocm_sees_gpu), Some(Some(true)));
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_listing_that_exits_non_zero_cannot_list_the_distributions() {
        let refused = inspect(Reply::NonZero, Reply::Whole).expect_err("refused");
        assert_eq!(refused, "could not list WSL distributions");
    }

    #[test]
    fn a_listing_that_times_out_says_so() {
        let refused = inspect(Reply::Hangs, Reply::Whole).expect_err("refused");
        assert_eq!(
            refused,
            "could not list WSL distributions; wsl.exe timed out after 1 s"
        );
    }

    #[test]
    fn a_listing_with_a_writer_left_behind_is_used_and_the_choice_is_noted() {
        let e = inspect(Reply::WriterLeftBehind, Reply::Whole).expect("examination");
        assert_eq!(e.distro_id, "ubuntu");
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("the WSL distribution list may be incomplete")
                && e.notes[0].contains("still arriving")
                && e.notes[0].contains("'Ubuntu' may not be the only distribution"),
            "{:?}",
            e.notes
        );
    }

    #[test]
    fn a_short_listing_is_not_noted_when_the_user_named_the_distribution_it_holds() {
        let e =
            inspect_named(Reply::WriterLeftBehind, Reply::Whole, "Ubuntu").expect("examination");
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_short_listing_that_lacks_the_named_distribution_says_it_may_be_incomplete() {
        let refused =
            inspect_named(Reply::WriterLeftBehind, Reply::Whole, "Debian").expect_err("refused");
        assert!(
            refused.starts_with("no WSL distribution named 'Debian'; found: Ubuntu; ")
                && refused.contains("the WSL distribution list may be incomplete")
                && refused.contains("still arriving"),
            "{refused}"
        );
    }

    #[test]
    fn a_whole_listing_that_lacks_the_named_distribution_is_refused_as_before() {
        let refused = inspect_named(Reply::Whole, Reply::Whole, "Debian").expect_err("refused");
        assert_eq!(refused, "no WSL distribution named 'Debian'; found: Ubuntu");
    }

    #[test]
    fn an_answer_that_exits_non_zero_reads_as_a_distribution_that_may_be_stopped() {
        let refused = inspect(Reply::Whole, Reply::NonZero).expect_err("refused");
        assert_eq!(
            refused,
            "could not inspect 'Ubuntu'; the distribution may be stopped or unreachable"
        );
    }

    #[test]
    fn an_answer_that_times_out_says_the_probe_did_not_finish_and_not_that_the_distribution_is_stopped()
     {
        let refused = inspect(Reply::Whole, Reply::Hangs).expect_err("refused");
        assert_eq!(
            refused,
            "could not inspect 'Ubuntu'; wsl.exe timed out after 2 s, so the probe inside the distribution did not finish"
        );
        assert!(!refused.contains("stopped"), "{refused}");
    }

    #[test]
    fn an_answer_with_a_writer_left_behind_is_used_with_a_note() {
        let e = inspect(Reply::Whole, Reply::WriterLeftBehind).expect("examination");
        assert_eq!(e.distro_id, "ubuntu");
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("the answer from 'Ubuntu' may be incomplete")
                && e.notes[0].contains("still arriving"),
            "{:?}",
            e.notes
        );
    }

    #[test]
    fn rocminfo_that_is_not_there_sees_no_gpu_and_says_nothing() {
        let s = sight(&Ending::Missing, ROCMINFO_TEXT);
        assert_eq!(s.sees_gpu, Some(false));
        assert!(s.timed_out.is_none() && s.short_note.is_none());
    }

    #[test]
    fn rocminfo_that_lists_a_gpu_and_exits_zero_sees_one() {
        let s = sight(&Ending::PrintsThenExits(0), ROCMINFO_TEXT);
        assert_eq!(s.sees_gpu, Some(true));
        assert!(s.timed_out.is_none() && s.short_note.is_none());
    }

    #[test]
    fn rocminfo_that_lists_no_gpu_and_exits_zero_sees_no_gpu() {
        let s = sight(&Ending::PrintsThenExits(0), "no agents");
        assert_eq!(s.sees_gpu, Some(false));
        assert!(s.short_note.is_none());
    }

    #[test]
    fn rocminfo_that_exits_non_zero_sees_no_gpu() {
        let s = sight(&Ending::PrintsThenExits(3), ROCMINFO_TEXT);
        assert_eq!(s.sees_gpu, Some(false));
        assert!(s.timed_out.is_none());
    }

    #[test]
    fn rocminfo_that_times_out_leaves_the_question_unanswered_and_says_so() {
        // After listing a GPU, so a reading that only looked at the text would
        // answer yes, and one that only looked at the ending would answer no.
        let s = sight(&Ending::PrintsThenHangs, ROCMINFO_TEXT);
        assert_eq!(
            s.sees_gpu, None,
            "a hang is not evidence that no GPU is there"
        );
        assert_eq!(
            s.timed_out.as_deref(),
            Some("rocminfo timed out after 1 s; GPU visibility not determined")
        );
    }

    #[test]
    fn rocminfo_with_a_writer_left_behind_sees_the_gpu_it_listed_with_a_note() {
        let s = sight(&Ending::PrintsThenExitsLeavingAWriter, ROCMINFO_TEXT);
        assert_eq!(s.sees_gpu, Some(true));
        assert!(s.timed_out.is_none());
        let note = s.short_note.expect("a note");
        assert!(
            note.starts_with("rocminfo output may be incomplete")
                && note.contains("still arriving"),
            "{note}"
        );
    }

    #[test]
    fn a_short_rocminfo_that_lists_no_gpu_leaves_the_question_unanswered() {
        let s = sight(&Ending::PrintsThenExitsLeavingAWriter, "no agents");
        assert_eq!(
            s.sees_gpu, None,
            "a list that may be short cannot show that a GPU is absent"
        );
        assert!(s.short_note.is_some());
    }

    #[test]
    fn a_timed_out_rocminfo_reads_as_timed_out_and_not_as_unknown_or_no_agents() {
        let mut e = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: None,
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_shared_fields_from_wsl(&mut e);
        assert_eq!(e.rocminfo_status, "unknown");
        sync_wsl_facts_and_record_sight(
            &mut e,
            Some(sight(&Ending::PrintsThenHangs, ROCMINFO_TEXT)),
        );
        assert_eq!(e.rocminfo_status, "timed-out");
        assert_eq!(
            e.probe_failures,
            ["rocminfo timed out after 1 s; GPU visibility not determined"]
        );
    }

    #[test]
    fn a_rocminfo_that_answered_leaves_the_synced_status_and_adds_no_failure() {
        let mut e = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: Some(true),
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_wsl_facts_and_record_sight(
            &mut e,
            Some(sight(&Ending::PrintsThenExits(0), ROCMINFO_TEXT)),
        );
        assert_eq!(e.rocminfo_status, "ok");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }

    #[test]
    fn rocminfo_killed_by_a_signal_sees_no_gpu_and_says_nothing() {
        let s = sight(&Ending::Killed, ROCMINFO_TEXT);
        assert_eq!(s.sees_gpu, Some(false));
        assert!(s.timed_out.is_none() && s.short_note.is_none());
    }
}

/// What the `rocminfo` read makes of each ending, and how its answer reaches the
/// examination, on a hand-built run, so the Windows CI job runs the matrix too:
/// the sibling module above needs a shell script and runs on Unix only.
#[cfg(test)]
mod rocminfo_ending_tests {
    use super::*;
    use crate::command_capture::CommandOutcome;
    use crate::test_support::scripted_capture;
    use std::io::ErrorKind;

    const LIMIT: Duration = Duration::from_secs(1);
    const AGENTS: &str = "Name: gfx1100";

    fn sight(outcome: CommandOutcome, stdout: &str, detail: Option<&str>) -> RocminfoSight {
        rocminfo_sight_from(
            &scripted_capture(&["probe"], outcome, stdout, "", detail),
            LIMIT,
        )
    }

    #[test]
    fn a_run_that_ran_out_of_time_leaves_the_question_open_and_says_which_way() {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "rocminfo timed out after 1 s"),
            (
                CommandOutcome::WaitFailed,
                "rocminfo could not be waited for",
            ),
        ] {
            // A GPU listed before the cut-off, so a reading of the text alone
            // would say yes.
            let s = sight(outcome, AGENTS, None);
            assert_eq!(s.sees_gpu, None, "{outcome:?}");
            assert_eq!(
                s.timed_out,
                Some(format!("{words}; GPU visibility not determined")),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_run_that_ended_without_answering_sees_no_gpu_and_says_nothing() {
        for outcome in [
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(11)),
        ] {
            let s = sight(outcome, "", None);
            assert_eq!(s.sees_gpu, Some(false), "{outcome:?}");
            assert!(
                s.timed_out.is_none() && s.short_note.is_none(),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_run_that_exited_zero_answers_by_what_it_listed() {
        assert_eq!(
            sight(CommandOutcome::Exited(0), AGENTS, None).sees_gpu,
            Some(true)
        );
        assert_eq!(
            sight(CommandOutcome::Exited(0), "no agents", None).sees_gpu,
            Some(false)
        );
    }

    #[test]
    fn a_run_that_exited_zero_with_output_still_arriving_cannot_show_a_gpu_absent() {
        let why = Some("output still arriving");
        let listed = sight(CommandOutcome::Exited(0), AGENTS, why);
        assert_eq!(listed.sees_gpu, Some(true));
        let unlisted = sight(CommandOutcome::Exited(0), "no agents", why);
        assert_eq!(unlisted.sees_gpu, None);
        assert_eq!(
            unlisted.short_note.as_deref(),
            Some(
                "rocminfo output may be incomplete (output still arriving); a GPU agent may be missing from the list"
            )
        );
    }

    #[test]
    fn a_cut_off_run_reads_as_timed_out_after_the_facts_are_synced() {
        // The call `probe_wsl` makes: the status the sync writes for an unanswered
        // question is `unknown`, and the sight must come after it.
        let mut e = Examination {
            wsl: Some(WslFacts {
                rocminfo: true,
                rocm_sees_gpu: None,
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_wsl_facts_and_record_sight(&mut e, Some(sight(CommandOutcome::TimedOut, "", None)));
        assert_eq!(e.rocminfo_status, "timed-out");
        assert_eq!(
            e.probe_failures,
            ["rocminfo timed out after 1 s; GPU visibility not determined"]
        );
    }

    #[test]
    fn a_host_with_no_rocminfo_run_leaves_the_synced_status_alone() {
        let mut e = Examination {
            wsl: Some(WslFacts {
                rocminfo: false,
                ..WslFacts::default()
            }),
            ..Examination::default()
        };
        sync_wsl_facts_and_record_sight(&mut e, None);
        assert_eq!(e.rocminfo_status, "missing");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }
}

/// What the two `wsl.exe` reads make of each ending, on hand-built runs, so the
/// Windows CI job runs them: `wsl.exe` exists only on a Windows host, and the
/// stand-in tests above need a shell script and run on Unix only.
#[cfg(test)]
mod wsl_exe_ending_tests {
    use super::*;
    use crate::command_capture::CommandOutcome;
    use crate::test_support::scripted_capture;
    use std::cell::Cell;
    use std::io::ErrorKind;

    const LIST_LIMIT: Duration = Duration::from_secs(1);
    const INSPECT_LIMIT: Duration = Duration::from_secs(2);
    const ANSWER: &str = "kernel=5.15.153.1-microsoft-standard-WSL2\ndxg=1\ndxcore=1\nwsllib=1\nlibrocdxg=1\ndids=1\nlibrocdxg_beside_runtime=1\nldconfig=1\nrocminfo=1\nrocmgfx=1\nid=ubuntu\nversion=24.04\n";
    const STILL_ARRIVING: &str = "output still arriving";

    fn listing(
        distro: Option<&str>,
        outcome: CommandOutcome,
        detail: Option<&str>,
    ) -> Result<(String, Option<String>), String> {
        let listed = if distro.is_some() {
            "Ubuntu\r\nDebian\r\n"
        } else {
            "Ubuntu\r\n"
        };
        let capture = scripted_capture(&["wsl.exe"], outcome, "", "", detail);
        choose_distro_from_listing(distro, &capture, listed, LIST_LIMIT)
    }

    /// The examination after one `-d` run, and how often the host driver was asked.
    fn inspection(
        outcome: CommandOutcome,
        answer: &str,
        detail: Option<&str>,
    ) -> (Result<Examination, String>, usize) {
        let asked = Cell::new(0);
        let result = examination_from_remote_answer(
            None,
            "Ubuntu",
            None,
            &scripted_capture(&["wsl.exe"], outcome, answer, "", detail),
            INSPECT_LIMIT,
            || {
                asked.set(asked.get() + 1);
                (true, Some("31.0.101".to_owned()))
            },
        );
        (result, asked.get())
    }

    #[test]
    fn a_listing_that_ran_out_of_time_is_refused_with_the_limit_it_had() {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "wsl.exe timed out after 1 s"),
            (
                CommandOutcome::WaitFailed,
                "wsl.exe could not be waited for",
            ),
        ] {
            assert_eq!(
                listing(None, outcome, None),
                Err(format!("could not list WSL distributions; {words}")),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_listing_that_ended_any_other_way_is_refused_without_a_reason() {
        for outcome in [
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
        ] {
            assert_eq!(
                listing(None, outcome, None),
                Err("could not list WSL distributions".to_owned()),
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_whole_listing_gives_the_first_distribution_and_no_note() {
        assert_eq!(
            listing(None, CommandOutcome::Exited(0), None),
            Ok(("Ubuntu".to_owned(), None))
        );
    }

    #[test]
    fn a_listing_with_output_still_arriving_is_used_and_carries_its_note() {
        assert_eq!(
            listing(None, CommandOutcome::Exited(0), Some(STILL_ARRIVING)),
            Ok(("Ubuntu".to_owned(), Some(STILL_ARRIVING.to_owned())))
        );
    }

    #[test]
    fn a_short_listing_that_lacks_the_named_distribution_says_it_may_be_incomplete() {
        let refused = listing(
            Some("Fedora"),
            CommandOutcome::Exited(0),
            Some(STILL_ARRIVING),
        )
        .expect_err("refused");
        assert_eq!(
            refused,
            format!(
                "no WSL distribution named 'Fedora'; found: Ubuntu, Debian; the WSL distribution list may be incomplete ({STILL_ARRIVING})"
            )
        );
    }

    #[test]
    fn an_answer_that_ran_out_of_time_says_the_probe_did_not_finish_and_not_that_the_distribution_is_stopped()
     {
        for (outcome, words) in [
            (CommandOutcome::TimedOut, "wsl.exe timed out after 2 s"),
            (
                CommandOutcome::WaitFailed,
                "wsl.exe could not be waited for",
            ),
        ] {
            let (refused, asked) = inspection(outcome, ANSWER, None);
            assert_eq!(
                refused.expect_err("refused"),
                format!(
                    "could not inspect 'Ubuntu'; {words}, so the probe inside the distribution did not finish"
                ),
                "{outcome:?}"
            );
            assert_eq!(asked, 0, "{outcome:?}: a refused run does not ask the host");
        }
    }

    #[test]
    fn an_answer_that_ended_any_other_way_reads_as_a_distribution_that_may_be_stopped() {
        for outcome in [
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(ErrorKind::PermissionDenied),
            CommandOutcome::Exited(3),
            CommandOutcome::Signaled(Some(9)),
        ] {
            let (refused, asked) = inspection(outcome, ANSWER, None);
            assert_eq!(
                refused.expect_err("refused"),
                "could not inspect 'Ubuntu'; the distribution may be stopped or unreachable",
                "{outcome:?}"
            );
            assert_eq!(asked, 0, "{outcome:?}");
        }
    }

    #[test]
    fn a_whole_answer_gives_the_examination_and_asks_the_host_once() {
        let (result, asked) = inspection(CommandOutcome::Exited(0), ANSWER, None);
        let e = result.expect("examination");
        assert_eq!(e.distro_id, "ubuntu");
        assert_eq!(e.wsl.as_ref().map(|w| w.rocm_sees_gpu), Some(Some(true)));
        assert!(e.notes.is_empty(), "{:?}", e.notes);
        assert_eq!(asked, 1);
    }

    #[test]
    fn an_answer_cut_short_before_the_gpu_line_leaves_gpu_visibility_open() {
        // `rocminfo=1` arrived and `rocmgfx=` did not: reading the missing line as
        // 0 would make `check_wsl_6_host_driver_too_old` blame the Windows driver.
        let cut = "kernel=5.15.153.1-microsoft-standard-WSL2\nrocminfo=1\n";
        let (result, _) = inspection(CommandOutcome::Exited(0), cut, Some(STILL_ARRIVING));
        let e = result.expect("examination");
        let wsl = e.wsl.expect("wsl facts");
        assert!(wsl.rocminfo);
        assert_eq!(wsl.rocm_sees_gpu, None);
        assert_eq!(e.notes.len(), 1, "{:?}", e.notes);
        assert!(
            e.notes[0].starts_with("the answer from 'Ubuntu' may be incomplete")
                && e.notes[0].ends_with("a fact missing from it reads as absent or unknown"),
            "{:?}",
            e.notes
        );
    }

    #[test]
    fn a_whole_answer_reads_what_rocminfo_listed() {
        for (line, sees) in [("rocmgfx=1", Some(true)), ("rocmgfx=0", Some(false))] {
            let answer = format!("rocminfo=1\n{line}\n");
            let (result, _) = inspection(CommandOutcome::Exited(0), &answer, None);
            let wsl = result.expect("examination").wsl.expect("wsl facts");
            assert_eq!(wsl.rocm_sees_gpu, sees, "{line}");
        }
        let (result, _) = inspection(CommandOutcome::Exited(0), "rocminfo=0\nrocmgfx=0\n", None);
        let wsl = result.expect("examination").wsl.expect("wsl facts");
        assert_eq!(wsl.rocm_sees_gpu, None, "no rocminfo asks no question");
    }

    #[test]
    fn a_rocminfo_the_script_cut_off_leaves_gpu_visibility_open_and_says_why() {
        // The line `WSL_REMOTE_PROBE` prints for a `rocminfo` that ran out of its
        // limit, beside the facts the rest of the script printed.
        let answer = ANSWER.replace("rocmgfx=1", "rocmgfx=timeout:15");
        let (result, _) = inspection(CommandOutcome::Exited(0), &answer, None);
        let e = result.expect("examination");
        let wsl = e.wsl.as_ref().expect("wsl facts");
        assert!(wsl.rocminfo);
        assert_eq!(
            wsl.rocm_sees_gpu, None,
            "a hang is not evidence that no GPU is there"
        );
        assert_eq!(e.rocminfo_status, "timed-out");
        assert_eq!(
            e.probe_failures,
            ["rocminfo timed out after 15 s; GPU visibility not determined"]
        );
        // The same words the run on this host gives a `rocminfo` that hung.
        let host_side = rocminfo_sight_from(
            &scripted_capture(&["rocminfo"], CommandOutcome::TimedOut, "", "", None),
            Duration::from_secs(15),
        );
        assert_eq!(
            e.probe_failures.first().map(String::as_str),
            host_side.timed_out.as_deref()
        );
        // And the facts beside it are kept.
        assert_eq!(e.distro_id, "ubuntu");
        assert_eq!(e.distro_version, "24.04");
        assert!(wsl.dxg_device && wsl.librocdxg);
        assert!(e.notes.is_empty(), "{:?}", e.notes);
    }

    #[test]
    fn a_cut_off_line_that_cannot_be_read_is_an_unanswered_question_and_not_a_timeout() {
        // No limit stated, so none is invented: the status stays `unknown` and
        // there is no failure to quote.
        for line in [
            "rocmgfx=timeout",
            "rocmgfx=timeout:",
            "rocmgfx=timeout:soon",
            "rocmgfx=timeout:-1",
            "rocmgfx=timeout:+15",
            "rocmgfx=maybe",
        ] {
            let answer = format!("rocminfo=1\n{line}\n");
            let (result, _) = inspection(CommandOutcome::Exited(0), &answer, None);
            let e = result.expect("examination");
            assert_eq!(e.wsl.as_ref().expect("wsl facts").rocm_sees_gpu, None);
            assert_eq!(e.rocminfo_status, "unknown", "{line}");
            assert!(
                e.probe_failures.is_empty(),
                "{line}: {:?}",
                e.probe_failures
            );
        }
    }

    #[test]
    fn a_cut_off_line_without_a_rocminfo_to_cut_off_changes_nothing() {
        let (result, _) = inspection(
            CommandOutcome::Exited(0),
            "rocminfo=0\nrocmgfx=timeout:15\n",
            None,
        );
        let e = result.expect("examination");
        assert_eq!(e.rocminfo_status, "missing");
        assert!(e.probe_failures.is_empty(), "{:?}", e.probe_failures);
    }
}

/// [`WSL_REMOTE_PROBE`] run for real against stand-in programs.
#[cfg(test)]
#[cfg(target_os = "linux")]
mod remote_script_tests;
