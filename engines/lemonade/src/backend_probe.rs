// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Test-running the llama.cpp backend before anything is served with it.
//!
//! The install already checks that the backend's libraries *resolve*
//! ([`crate::backend_alignment::rocm_backend_resolves`]): `ldd` on Linux, a DLL
//! search on Windows. Neither runs the program. A backend whose libraries all
//! resolve can still die the instant it starts — the packaged Vulkan
//! `llama-server` of Lemonade 11.5.1 did exactly that on Windows, with
//! `0xC0000005`, against a Visual C++ runtime older than the build needed. That
//! showed up only as a readiness wait running out two minutes later, with no
//! exit code anywhere (ROCMAI-545).
//!
//! So the backend is actually run, twice and briefly, before it is trusted:
//! `--version`, which a working `llama-server` answers in milliseconds, and
//! `--list-devices`, which also answers the second question worth asking — that
//! the backend can see a GPU at all. A llama.cpp server with no GPU device
//! happily serves on the CPU, however many layers it was told to offload, and
//! the GPU-required policy (AGENTS.md §6) does not allow that; so no device
//! listed is a refusal here rather than a silent downgrade later.
//!
//! What is deliberately *not* here: why it crashed. That needs the host's
//! Visual C++ runtime version, which `rocm doctor` owns. This module's job is
//! to notice within seconds, name the binary and the exit code, and hand over
//! to the catalog entry that explains the rest.

use anyhow::{Result, bail};
use std::ffi::OsString;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Command as ProcessCommand, Stdio};
use std::time::{Duration, Instant};

use crate::process::{
    QUOTED_CHILD_OUTPUT_LINE_CHARS, apply_environment_vars, describe_exit_status,
    hide_child_console_window,
};

/// The opt-out, for a host where the test run is wrong about a backend that
/// does work. Mirrors the backend alignment's own opt-out
/// ([`crate::LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV`]) and the host-library
/// check's ([`crate::host_libraries::LEMONADE_HOST_LIBRARY_CHECK_DISABLED_ENV`]):
/// a gate with no exit turns one false positive into a host that cannot serve
/// at all. Presence is the signal, as it is for both of those -- any value,
/// the empty string included, turns the run off, so a user who exports the
/// three together gets the same answer from each.
///
/// This crate's own name is published; `crates/rocm-core/src/fix/catalog.rs`'s
/// `fix-27-llamacpp-backend-crash` entry spells the same string out again as a
/// literal, since the lower-layer crate cannot depend on this one to read it
/// -- keep the two in sync by hand if this ever changes.
pub(crate) const BACKEND_TEST_RUN_DISABLED_ENV: &str = "ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN";

/// How long one run may take before it counts as stuck.
///
/// Both runs print and exit; neither loads a model, opens a socket or touches
/// the network. Ten seconds is far beyond what either needs even on a cold
/// filesystem, and short enough that a hang is reported in the same breath as a
/// crash rather than after the readiness wait this exists to pre-empt.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// How often a running probe is looked at. The runs finish in milliseconds, so
/// this decides the cost of a *successful* probe far more than the timeout does.
const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// How much of a probe's output is read back. It is a version banner or a short
/// device list; a backend that printed more than this has already told us what
/// we needed in its first lines.
const MAX_PROBE_OUTPUT_BYTES: u64 = 16 * 1024;

/// How many of the output's last lines are quoted in a failure.
const QUOTED_OUTPUT_LINES: usize = 6;

/// The run that answers "does this program start at all".
const VERSION_ARGS: &[&str] = &["--version"];

/// The run that answers "and can it see a GPU". llama.cpp lists only devices of
/// GPU type here, one per line under an `Available devices:` heading.
const DEVICE_ARGS: &[&str] = &["--list-devices"];

/// How one run of the backend binary ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProbeRun {
    /// It exited successfully, with this output (stdout and stderr together).
    Ok(String),
    /// It exited with a failure status.
    Failed {
        /// The status as [`describe_exit_status`] names it, exit code in hex
        /// included.
        status: String,
        output: String,
    },
    /// It was still running after `after` and was stopped.
    TimedOut { output: String, after: Duration },
    /// It could not be started: the binary is not there, is not executable, or
    /// is not a program this machine can run. That is the backend's problem
    /// like any other way of not running.
    Unstartable(String),
    /// The probe could not be carried out -- not because of the backend, but
    /// because something this function needs did not work: nowhere to capture
    /// output, a capture that could not be shared with the child, a child that
    /// could not be asked how it was doing. A full or read-only `TMPDIR` is the
    /// case to picture. Nothing was learned about the backend either way, so
    /// this is kept apart from every variant above, which are all observations
    /// of it (see [`check_unavailable_message`]).
    CheckUnavailable(String),
}

/// Marks a failure as the probe's own rather than the backend's, so a caller
/// recording the outcome does not write down a backend as unusable on the
/// strength of a temporary file that could not be made.
///
/// Carried as the cause of the error rather than as its text, in the shape
/// [`crate::router_serve::is_router_load_failure`] uses for the same job.
#[derive(Debug)]
pub(crate) struct BackendCheckUnavailable;

impl std::fmt::Display for BackendCheckUnavailable {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("the backend test run could not be carried out")
    }
}

impl std::error::Error for BackendCheckUnavailable {}

/// Whether `error` is a failure of the test run itself rather than of the
/// backend it was testing.
pub(crate) fn is_check_unavailable(error: &anyhow::Error) -> bool {
    error.downcast_ref::<BackendCheckUnavailable>().is_some()
}

/// What a completed test run found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BackendTestRun {
    /// The GPU devices the backend listed, as it named them (`Vulkan0`,
    /// `ROCm0`). Empty only when the test run was skipped.
    pub(crate) devices: Vec<String>,
    /// Whether the opt-out turned the run off, so a caller recording the result
    /// does not report a verification that never happened.
    pub(crate) skipped: bool,
}

impl BackendTestRun {
    /// How the engine state file records this run (`backend_test_run.status`).
    pub(crate) const fn status(&self) -> &'static str {
        if self.skipped { "skipped" } else { "ok" }
    }
}

/// Whether the opt-out is present in the environment, whatever it is set to.
fn backend_test_run_disabled() -> bool {
    opt_out_is_set(std::env::var_os(BACKEND_TEST_RUN_DISABLED_ENV).as_deref())
}

/// Whether `value`, as the environment holds it, turns the test run off.
///
/// Split from the read so a test runs the rule without planting a variable in
/// the process: this one is read by production code that several other tests
/// drive, so a test that set it for the length of a call would fail whichever
/// of those happened to run beside it.
const fn opt_out_is_set(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some()
}

/// Run `binary` briefly and report whether the `backend_name` backend can be
/// served with: it starts, and it lists a GPU device.
///
/// `env_vars` is the Lemonade process environment the real server would be
/// started with, so the probe resolves the same libraries the serve would.
pub(crate) fn verify_backend_runs(
    backend_name: &str,
    binary: &Path,
    env_vars: &[(&'static str, OsString)],
) -> Result<BackendTestRun> {
    verify_backend_runs_with(backend_name, binary, &mut |args| {
        run_probe(binary, args, env_vars)
    })
}

/// [`verify_backend_runs`] with the runs injected.
///
/// Every outcome this reports is one a real backend produces on a host nobody
/// has: a Windows access violation, a hang, a build that sees no GPU. Driving
/// the decision through a closure is what makes each of them a test that runs
/// on every lane, rather than a branch only the reported bug ever reached.
pub(crate) fn verify_backend_runs_with(
    backend_name: &str,
    binary: &Path,
    run: &mut dyn FnMut(&[&str]) -> ProbeRun,
) -> Result<BackendTestRun> {
    verify_backend_runs_unless_disabled(backend_test_run_disabled(), backend_name, binary, run)
}

/// [`verify_backend_runs_with`] with the opt-out's answer supplied, so the
/// branch that turns the whole check off is a test rather than a thing only a
/// planted environment variable reaches (see [`opt_out_is_set`]).
fn verify_backend_runs_unless_disabled(
    disabled: bool,
    backend_name: &str,
    binary: &Path,
    run: &mut dyn FnMut(&[&str]) -> ProbeRun,
) -> Result<BackendTestRun> {
    if disabled {
        eprintln!(
            "Skipping the Lemonade {backend_name} backend test run: \
             {BACKEND_TEST_RUN_DISABLED_ENV} is set."
        );
        return Ok(BackendTestRun {
            devices: Vec::new(),
            skipped: true,
        });
    }
    let version = run(VERSION_ARGS);
    refuse_if_unusable(backend_name, binary, VERSION_ARGS, &version)?;
    let listing = run(DEVICE_ARGS);
    refuse_if_unusable(backend_name, binary, DEVICE_ARGS, &listing)?;
    let ProbeRun::Ok(listing) = listing else {
        // `refuse_if_unusable` returns for every variant but `Ok`, so this is
        // unreachable; it is written as a refusal rather than an `unwrap` so a
        // variant added later fails the serve rather than panicking it.
        bail!(wont_run_message(
            backend_name,
            binary,
            DEVICE_ARGS,
            "it was started and did not answer"
        ));
    };
    let devices = parse_listed_gpu_devices(&listing);
    if devices.is_empty() {
        bail!(no_gpu_device_message(backend_name, binary, &listing));
    }
    eprintln!(
        "Lemonade {backend_name} backend test run passed: {} ({}).",
        binary.display(),
        devices.join(", ")
    );
    Ok(BackendTestRun {
        devices,
        skipped: false,
    })
}

/// Stop the caller when `run` says the backend cannot be served with, naming
/// whichever failure it is.
///
/// Two kinds of refusal come out of here, and they are not the same claim. A
/// backend that failed, hung or would not start did not run, and every one of
/// those is the crash entry's business, which is why they share its fix id and
/// its wording. A probe that could not be carried out says nothing about the
/// backend at all, and gets a message that says so and no fix id.
fn refuse_if_unusable(
    backend_name: &str,
    binary: &Path,
    args: &[&str],
    run: &ProbeRun,
) -> Result<()> {
    let failure = match run {
        ProbeRun::Ok(_) => return Ok(()),
        ProbeRun::Failed { status, output } => {
            format!(
                "it was started and ended with {status}{}",
                quoted_output(output)
            )
        }
        ProbeRun::TimedOut { output, after } => format!(
            "it was started and did not answer within {} seconds, so it was stopped{}",
            after.as_secs(),
            quoted_output(output)
        ),
        // Not "was started and ..." like the two above: `spawn` itself failed,
        // so nothing ever ran. Saying it was started would contradict the rest
        // of the sentence.
        ProbeRun::Unstartable(error) => format!("it could not be started at all: {error}"),
        ProbeRun::CheckUnavailable(error) => {
            return Err(anyhow::Error::new(BackendCheckUnavailable)
                .context(check_unavailable_message(backend_name, binary, args, error)));
        }
    };
    bail!(wont_run_message(backend_name, binary, args, &failure))
}

/// The failure for a backend that would not run. It names the backend, the
/// binary, the exact command, the exit code and the catalog entry that explains
/// the usual causes -- in that order, because the first three are what makes the
/// last one worth following.
///
/// `failure` carries its own "it was started and ..." where that is true, rather
/// than this template asserting it for every caller: the spawn-failure case
/// never started anything, and a fixed prefix here made the sentence contradict
/// itself ("was started and it could not be started").
fn wont_run_message(backend_name: &str, binary: &Path, args: &[&str], failure: &str) -> String {
    format!(
        "Lemonade's {backend_name} llama.cpp backend will not run: `{} {}` -- \
         {failure}\nThe backend is installed, and its libraries resolve, but the program itself \
         does not run, so serving with it would fail minutes later with nothing to show for \
         it.\napply with: rocm fix {}",
        binary.display(),
        args.join(" "),
        rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID
    )
}

/// The refusal for a test run that could not be carried out.
///
/// No fix id, and no claim that the backend will not run: it was never run.
/// The crash entry's remedies -- reinstall the backend, update the Visual C++
/// runtime -- answer a question this failure never got to ask, and a `TMPDIR`
/// that is full or read-only is not repaired by either. So this names the
/// condition, says plainly that nothing was learned about the backend, and
/// offers the opt-out for a host where the check cannot be made to work.
fn check_unavailable_message(
    backend_name: &str,
    binary: &Path,
    args: &[&str],
    failure: &str,
) -> String {
    format!(
        "Lemonade's {backend_name} llama.cpp backend could not be test-run: {failure} (running \
         `{} {}`)\nThis is the check failing, not the backend: nothing was learned about whether \
         the backend works. Clear the condition above and try again, or set {} to serve without \
         the check.",
        binary.display(),
        args.join(" "),
        BACKEND_TEST_RUN_DISABLED_ENV
    )
}

/// The refusal for a backend that runs but sees no GPU.
///
/// No fix id: nothing about the backend is broken, and the catalog entry for a
/// backend that will not run would be the wrong answer. What is wrong is below
/// it -- the driver, the Vulkan loader, or a GPU this build has no support for
/// -- which is what `rocm examine` and `rocm diagnose` are for.
fn no_gpu_device_message(backend_name: &str, binary: &Path, listing: &str) -> String {
    format!(
        "Lemonade's {backend_name} llama.cpp backend started but listed no GPU device \
         (`{} --list-devices`).{}\nServing with it would run the model on the CPU, which this \
         CLI does not do silently: check the GPU with `rocm examine`, then `rocm diagnose` for \
         what to do about it.",
        binary.display(),
        quoted_output(listing)
    )
}

/// `output`'s last lines, indented, or nothing at all when it printed nothing.
///
/// The output is a child process's, so it is untrusted: a backend is free to
/// print escape sequences that move the cursor or hide what follows, and this
/// text goes straight to a terminal. Each line is therefore reduced to its last
/// non-blank `\r`-delimited frame, stripped of whole escape sequences by
/// [`rocm_core::strip_terminal_control_sequences`] and capped -- the same
/// treatment `direct_llama::quoted_log_tail` gives a server log for the same
/// reason. Credential redaction stays where that function leaves it too, at the
/// surface that shows a log (`redact_log_line` in
/// `apps/rocm/src/serve_progress.rs`): these two runs are `--version` and
/// `--list-devices` banners printed before any model or key is in play.
fn quoted_output(output: &str) -> String {
    let lines: Vec<String> = output
        .lines()
        .map(|line| {
            let frame = line
                .rsplit('\r')
                .find(|part| !part.trim().is_empty())
                .unwrap_or(line);
            rocm_core::strip_terminal_control_sequences(frame)
                .trim_end()
                .chars()
                .take(QUOTED_CHILD_OUTPUT_LINE_CHARS)
                .collect::<String>()
        })
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    let tail = lines
        .iter()
        .rev()
        .take(QUOTED_OUTPUT_LINES)
        .rev()
        .map(|line| format!("  {line}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(" It printed:\n{tail}")
}

/// The GPU devices named in `--list-devices` output, in the order llama.cpp
/// listed them.
///
/// llama.cpp prints `Available devices:` and then one indented
/// `  <name>: <description> (<total> MiB, <free> MiB free)` line per device of
/// GPU type -- `Vulkan0`, `ROCm0`, `CUDA0`. The heading is matched rather than
/// assumed to be the first line: the ROCm build prints its own `ggml_cuda_init`
/// chatter before it, and the Vulkan one prints loader warnings.
///
/// A `CPU`-named device is not counted. The flag is documented as listing GPU
/// devices only, so this should never fire -- but "should never" is how the CPU
/// fallback this refusal exists to prevent would get through, and the cost of
/// excluding it is one comparison.
///
/// The output is the same untrusted child process's as [`quoted_output`]
/// renders, so it gets the same treatment before anything in it is compared
/// literally: stripped of escape sequences via
/// [`rocm_core::strip_terminal_control_sequences`] line by line. Without it, a
/// backend whose output inherits a `FORCE_COLOR`/`CLICOLOR_FORCE` from the
/// parent environment can wrap the heading or a device line in ANSI codes that
/// break `ends_with("Available devices:")` or the `name:rest` split below --
/// which reads as "started but listed no GPU device" and refuses a backend
/// whose GPU is actually fine.
pub(crate) fn parse_listed_gpu_devices(output: &str) -> Vec<String> {
    let mut devices = Vec::new();
    let mut in_listing = false;
    for raw_line in output.lines() {
        let line = rocm_core::strip_terminal_control_sequences(raw_line);
        if line.trim_end().ends_with("Available devices:") {
            in_listing = true;
            continue;
        }
        if !in_listing {
            continue;
        }
        // The listing is the run of indented lines after the heading; the first
        // line that is not one ends it, so later output cannot be read as a
        // device.
        if !line.starts_with(char::is_whitespace) || line.trim().is_empty() {
            break;
        }
        let Some((name, _)) = line.trim().split_once(':') else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() || name.eq_ignore_ascii_case("CPU") {
            continue;
        }
        devices.push(name.to_owned());
    }
    devices
}

/// Start `binary` with `args`, wait up to [`PROBE_TIMEOUT`] for it, and report
/// how it ended with whatever it printed.
///
/// Output goes to a temporary file both streams are opened on, rather than to
/// pipes: a probe that is being timed cannot also be draining two pipes without
/// a reader thread each, and a child that fills a pipe nobody is reading blocks
/// forever -- which would turn the timeout this function exists for into the
/// hang it is meant to catch.
fn run_probe(binary: &Path, args: &[&str], env_vars: &[(&'static str, OsString)]) -> ProbeRun {
    run_probe_within(binary, args, env_vars, PROBE_TIMEOUT)
}

/// [`run_probe`] with the deadline supplied by the caller, so a test drives the
/// timeout in milliseconds rather than waiting out [`PROBE_TIMEOUT`].
///
/// Production has exactly one caller and it passes [`PROBE_TIMEOUT`]; the
/// parameter exists because the alternative is a branch that only a real
/// hanging backend reaches, and so one no lane ever runs.
fn run_probe_within(
    binary: &Path,
    args: &[&str],
    env_vars: &[(&'static str, OsString)],
    timeout: Duration,
) -> ProbeRun {
    let sink = match tempfile::tempfile() {
        Ok(file) => file,
        Err(error) => {
            return ProbeRun::CheckUnavailable(format!(
                "there was nowhere to capture its output: {error}"
            ));
        }
    };
    let (Ok(out), Ok(err)) = (sink.try_clone(), sink.try_clone()) else {
        return ProbeRun::CheckUnavailable(
            "the output capture could not be shared with it".to_owned(),
        );
    };
    let mut command = ProcessCommand::new(binary);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    apply_environment_vars(&mut command, env_vars);
    hide_child_console_window(&mut command);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => return ProbeRun::Unstartable(error.to_string()),
    };
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let output = captured_output(&sink);
                return if status.success() {
                    ProbeRun::Ok(output)
                } else {
                    ProbeRun::Failed {
                        status: describe_exit_status(&status),
                        output,
                    }
                };
            }
            Ok(None) => {}
            // The child started and cannot be asked about. Stop it, since
            // nothing else will, and report the watching as the thing that
            // failed: an exit was never observed, and neither was a hang.
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return ProbeRun::CheckUnavailable(format!("it could not be watched: {error}"));
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return ProbeRun::TimedOut {
                output: captured_output(&sink),
                after: timeout,
            };
        }
        std::thread::sleep(PROBE_POLL_INTERVAL);
    }
}

/// What the probe wrote, from the *end* of the capture file, capped at
/// [`MAX_PROBE_OUTPUT_BYTES`]. A capture that cannot be read back is empty
/// output, not a failure: the exit status is the finding, and the text only
/// explains it.
///
/// From the tail, not the head: `--list-devices`' own heading and device
/// lines are the last thing a backend prints, after whatever loader or driver
/// chatter came first, and a build verbose enough to push that preamble past
/// the cap must not cost the listing itself -- that would read as "no GPU
/// device" for a backend that is actually fine.
fn captured_output(sink: &std::fs::File) -> String {
    // `&File` is itself `Read + Seek`, so the capture is read back without
    // taking the handle the child is still writing through.
    let mut reader = sink;
    let Ok(len) = reader.seek(SeekFrom::End(0)) else {
        return String::new();
    };
    let start = len.saturating_sub(MAX_PROBE_OUTPUT_BYTES);
    if reader.seek(SeekFrom::Start(start)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    if reader.read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn binary() -> PathBuf {
        PathBuf::from("/opt/lemonade/bin/llamacpp/vulkan/llama-server")
    }

    /// One Vulkan device, as llama.cpp b9747 prints it after the loader
    /// warnings the Vulkan build emits before the heading.
    const VULKAN_LISTING: &str = "\
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon(TM) Graphics (AMD proprietary driver) | uma: 1
Available devices:
  Vulkan0: AMD Radeon(TM) Graphics (16384 MiB, 15360 MiB free)
";

    /// What the Vulkan build prints on a host where the loader finds no driver:
    /// the heading, and nothing under it.
    const EMPTY_LISTING: &str = "\
ggml_vulkan: No Vulkan devices found.
Available devices:
";

    #[test]
    fn a_listed_gpu_device_is_read_with_its_name() {
        assert_eq!(parse_listed_gpu_devices(VULKAN_LISTING), vec!["Vulkan0"]);
    }

    #[test]
    fn several_devices_keep_the_order_the_backend_listed_them_in() {
        let listing = "\
Available devices:
  ROCm0: AMD Instinct MI300X (196592 MiB, 196000 MiB free)
  ROCm1: AMD Instinct MI300X (196592 MiB, 196000 MiB free)
";
        assert_eq!(parse_listed_gpu_devices(listing), vec!["ROCm0", "ROCm1"]);
    }

    #[test]
    fn a_heading_with_nothing_under_it_lists_no_device() {
        assert!(parse_listed_gpu_devices(EMPTY_LISTING).is_empty());
    }

    #[test]
    fn output_with_no_heading_at_all_lists_no_device() {
        // An older build that does not know the flag prints usage instead. It
        // must not be read as a device list, whatever words are in it.
        let usage = "error: unknown argument: --list-devices\nusage: llama-server [options]\n";
        assert!(parse_listed_gpu_devices(usage).is_empty());
    }

    #[test]
    fn a_cpu_device_is_not_a_gpu_device() {
        let listing = "Available devices:\n  CPU: AMD Ryzen 7 4700U (16384 MiB, 8000 MiB free)\n";
        assert!(
            parse_listed_gpu_devices(listing).is_empty(),
            "a CPU device must never satisfy the GPU-required policy"
        );
    }

    /// The reported bug: a backend whose output inherits `FORCE_COLOR` (or
    /// similar) from the parent environment wraps the heading and device line
    /// in ANSI SGR codes. A literal `ends_with("Available devices:")` match
    /// on that raw line actually ends with the colour-reset escape, so the
    /// listing would never be recognised at all without stripping first --
    /// which fails closed into the exact false "no GPU device" refusal B1
    /// describes, worse than the crash this probe exists to catch.
    #[test]
    fn a_colour_wrapped_heading_and_device_line_are_still_recognised() {
        let listing = "\
\u{1b}[32mAvailable devices:\u{1b}[0m
  \u{1b}[1mVulkan0\u{1b}[0m: AMD Radeon(TM) Graphics (16384 MiB, 15360 MiB free)
";
        assert_eq!(parse_listed_gpu_devices(listing), vec!["Vulkan0"]);
    }

    #[test]
    fn lines_after_the_listing_are_not_read_as_devices() {
        let listing = "\
Available devices:
  Vulkan0: AMD Radeon(TM) Graphics (16384 MiB, 15360 MiB free)

note: something: else
";
        assert_eq!(parse_listed_gpu_devices(listing), vec!["Vulkan0"]);
    }

    /// The reported bug, in the terms the engine sees it: the first run dies
    /// with a Windows access violation. The failure has to name the backend,
    /// the binary, the exit code in hex and the fix id -- without any of those
    /// the user is back to the two-minute timeout this replaces.
    #[test]
    fn a_backend_that_crashes_on_its_first_run_fails_with_the_exit_code_and_the_fix_id() {
        let mut runs: Vec<String> = Vec::new();
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |args| {
            runs.push(args.join(" "));
            ProbeRun::Failed {
                status: "exit code -1073741819 (0xC0000005)".to_owned(),
                output: "ggml_vulkan: Found 1 Vulkan devices:".to_owned(),
            }
        })
        .expect_err("a backend that crashes must not be accepted");
        let rendered = format!("{error:#}");

        assert_eq!(
            runs,
            vec!["--version"],
            "the device listing must not be attempted once the backend is known not to run"
        );
        assert!(rendered.contains("vulkan"), "{rendered}");
        assert!(rendered.contains("llama-server --version"), "{rendered}");
        assert!(rendered.contains("0xC0000005"), "{rendered}");
        assert!(rendered.contains("-1073741819"), "{rendered}");
        assert!(
            rendered.contains(&format!(
                "apply with: rocm fix {}",
                rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID
            )),
            "{rendered}"
        );
    }

    /// The id in the message is the catalog's own constant, not a literal that
    /// can drift from it. The catalog's half of this pairing
    /// (`the_backend_crash_id_is_in_the_catalog_and_answers_where_the_engine_runs`)
    /// holds that the id resolves and applies here.
    #[test]
    fn the_fix_id_in_the_message_is_the_one_the_catalog_publishes() {
        assert_eq!(
            rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID,
            "fix-27-llamacpp-backend-crash"
        );
    }

    #[test]
    fn a_backend_that_hangs_is_stopped_and_reported_rather_than_waited_out() {
        let error = verify_backend_runs_with("rocm", &binary(), &mut |_| ProbeRun::TimedOut {
            output: String::new(),
            after: PROBE_TIMEOUT,
        })
        .expect_err("a backend that never answers must not be accepted");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("did not answer within 10 seconds"),
            "{rendered}"
        );
        assert!(
            rendered.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "{rendered}"
        );
    }

    #[test]
    fn a_backend_that_cannot_be_started_at_all_is_reported_the_same_way() {
        let error = verify_backend_runs_with("rocm", &binary(), &mut |_| {
            ProbeRun::Unstartable("No such file or directory (os error 2)".to_owned())
        })
        .expect_err("a backend that cannot be started must not be accepted");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("No such file or directory"), "{rendered}");
        assert!(
            rendered.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "{rendered}"
        );
    }

    /// A backend that starts but crashes only once it enumerates devices is the
    /// same failure to the user, and is reported as one: the second run's
    /// command is the one named.
    #[test]
    fn a_crash_in_the_device_listing_names_that_command() {
        let mut call = 0;
        let error = verify_backend_runs_with("rocm", &binary(), &mut |_| {
            call += 1;
            if call == 1 {
                ProbeRun::Ok("version: 9747".to_owned())
            } else {
                ProbeRun::Failed {
                    status: "signal: 11 (SIGSEGV)".to_owned(),
                    output: String::new(),
                }
            }
        })
        .expect_err("a backend that crashes enumerating devices must not be accepted");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("llama-server --list-devices"),
            "{rendered}"
        );
        assert!(rendered.contains("SIGSEGV"), "{rendered}");
    }

    /// The acceptance criterion the GPU-required policy turns on: a backend
    /// that runs perfectly well and sees no GPU is refused, not served.
    #[test]
    fn a_backend_that_lists_no_gpu_device_is_refused_rather_than_served_on_the_cpu() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |args| {
            ProbeRun::Ok(if args == VERSION_ARGS {
                "version: 9747".to_owned()
            } else {
                EMPTY_LISTING.to_owned()
            })
        })
        .expect_err("serving on the CPU is not an option this CLI takes silently");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("listed no GPU device"), "{rendered}");
        assert!(rendered.contains("run the model on the CPU"), "{rendered}");
        assert!(rendered.contains("rocm examine"), "{rendered}");
        assert!(
            !rendered.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "a backend that runs is not the crash entry's problem: {rendered}"
        );
    }

    /// The condition the fix id names is exactly the one that clears when the
    /// backend is replaced by one that works: the same probe, the same binary,
    /// and nothing else changed.
    #[test]
    fn replacing_the_crashing_backend_clears_the_condition_the_fix_id_names() {
        let crashing = verify_backend_runs_with("vulkan", &binary(), &mut |_| ProbeRun::Failed {
            status: "exit code -1073741819 (0xC0000005)".to_owned(),
            output: String::new(),
        });
        assert!(
            format!(
                "{:#}",
                crashing.expect_err("the crashing backend is refused")
            )
            .contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID)
        );

        let repaired = verify_backend_runs_with("vulkan", &binary(), &mut |args| {
            ProbeRun::Ok(if args == VERSION_ARGS {
                "version: 9747".to_owned()
            } else {
                VULKAN_LISTING.to_owned()
            })
        })
        .expect("a backend that runs and sees a GPU is accepted");
        assert_eq!(repaired.devices, vec!["Vulkan0"]);
        assert!(!repaired.skipped);
        assert_eq!(repaired.status(), "ok");
    }

    /// A real child, so the spawn, the capture and the status reading are
    /// exercised rather than only the decision above. Unix-only because it
    /// needs a program that exits non-zero and prints, which `sh` is.
    #[cfg(unix)]
    #[test]
    fn a_real_child_that_exits_non_zero_is_captured_with_its_status() {
        let run = run_probe(
            Path::new("/bin/sh"),
            &["-c", "echo crashing output >&2; exit 3"],
            &[],
        );
        match run {
            ProbeRun::Failed { status, output } => {
                assert!(status.contains("exit code 3"), "{status}");
                assert!(status.contains("0x00000003"), "{status}");
                assert!(output.contains("crashing output"), "{output}");
            }
            other => panic!("expected a failed run, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_real_child_that_succeeds_is_reported_with_what_it_printed() {
        let run = run_probe(Path::new("/bin/sh"), &["-c", "echo version: 9747"], &[]);
        assert_eq!(run, ProbeRun::Ok("version: 9747\n".to_owned()));
    }

    /// A build verbose enough to print more than [`MAX_PROBE_OUTPUT_BYTES`] of
    /// loader chatter before its device listing must not lose the listing: the
    /// capture keeps the *tail* of the output, where `--list-devices`'s own
    /// heading and device lines always land, not the head.
    #[cfg(unix)]
    #[test]
    fn a_heading_far_past_the_cap_is_still_captured_from_the_tail() {
        let run = run_probe(
            Path::new("/bin/sh"),
            &[
                "-c",
                "head -c 20000 /dev/zero | tr '\\0' 'x'; echo; \
                 echo 'Available devices:'; \
                 echo '  ROCm0: Test GPU (16384 MiB, 16384 MiB free)'",
            ],
            &[],
        );
        let ProbeRun::Ok(output) = run else {
            panic!("expected a successful run, got {run:?}");
        };
        assert_eq!(
            parse_listed_gpu_devices(&output),
            vec!["ROCm0".to_owned()],
            "a heading more than {MAX_PROBE_OUTPUT_BYTES} bytes into the output \
             must still be read: {output:?}"
        );
    }

    #[test]
    fn a_binary_that_is_not_there_is_unstartable_rather_than_a_panic() {
        let run = run_probe(Path::new("/nonexistent/llama-server"), &["--version"], &[]);
        assert!(matches!(run, ProbeRun::Unstartable(_)), "{run:?}");
    }

    /// The timeout, against a real child that never ends. This is the branch
    /// the whole capture-to-a-file arrangement exists for -- a backend that
    /// hangs instead of crashing -- and until this ran, deleting it broke
    /// nothing: every other test of a hang handed the decision a `TimedOut`
    /// that no `run_probe` had produced.
    ///
    /// The child has to be killed, not merely abandoned: a `kill` that did not
    /// land would leave the following `wait` blocking on a `sleep 30`, so the
    /// elapsed time is the assertion that it died.
    #[cfg(unix)]
    #[test]
    fn a_real_child_that_never_ends_is_stopped_at_the_deadline_and_reported() {
        let started = Instant::now();
        let run = run_probe_within(
            Path::new("/bin/sh"),
            &["-c", "echo still here; sleep 30"],
            &[],
            Duration::from_millis(300),
        );
        let elapsed = started.elapsed();

        match &run {
            ProbeRun::TimedOut { output, after } => {
                assert_eq!(*after, Duration::from_millis(300));
                assert!(
                    output.contains("still here"),
                    "what it printed before it hung is part of the finding: {output}"
                );
            }
            other => panic!("expected a timed-out run, got {other:?}"),
        }
        assert!(
            elapsed < Duration::from_secs(10),
            "the probe did not stop and reap the child it timed out on: took {elapsed:?}"
        );
    }

    /// And the timeout a user is told about is the one that actually elapsed,
    /// rather than a constant the message names regardless.
    #[cfg(unix)]
    #[test]
    fn the_hang_the_user_is_told_about_is_the_one_that_was_waited_out() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| {
            run_probe_within(
                Path::new("/bin/sh"),
                &["-c", "sleep 30"],
                &[],
                Duration::from_secs(1),
            )
        })
        .expect_err("a backend that never answers must not be accepted");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("did not answer within 1 seconds"),
            "{rendered}"
        );
    }

    /// The probe's own failures are not the backend's. A `TMPDIR` that is full
    /// or read-only stops the check before the backend is ever started, and
    /// reporting that as "this backend will not run" sends the user to
    /// reinstall a backend that was never asked a question -- with a fix whose
    /// remedies (fetch the backend again, update the Visual C++ runtime) cannot
    /// touch the condition that actually stopped it.
    #[test]
    fn a_check_that_could_not_be_carried_out_does_not_call_the_backend_broken() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| {
            ProbeRun::CheckUnavailable(
                "there was nowhere to capture its output: No space left on device (os error 28)"
                    .to_owned(),
            )
        })
        .expect_err("a check that could not run cannot clear the backend either");
        let rendered = format!("{error:#}");

        assert!(
            is_check_unavailable(&error),
            "the caller has to be able to tell this from a broken backend: {rendered}"
        );
        assert!(rendered.contains("could not be test-run"), "{rendered}");
        assert!(rendered.contains("No space left on device"), "{rendered}");
        assert!(
            rendered.contains(BACKEND_TEST_RUN_DISABLED_ENV),
            "a check that cannot be made to work needs its way out named: {rendered}"
        );
        assert!(
            !rendered.contains("will not run"),
            "the backend was never run, so nothing may claim it will not: {rendered}"
        );
        assert!(
            !rendered.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "the crashing-backend entry cannot explain a failure of the check: {rendered}"
        );
    }

    /// A backend that *was* run and failed still is the crash entry's business,
    /// so the distinction above is a distinction and not a blanket removal.
    #[test]
    fn a_backend_that_was_run_and_failed_still_carries_the_fix_id() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| {
            ProbeRun::Unstartable("Exec format error (os error 8)".to_owned())
        })
        .expect_err("a backend that cannot be started is refused");
        assert!(!is_check_unavailable(&error));
        assert!(
            format!("{error:#}").contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "{error:#}"
        );
    }

    /// A backend that could not be spawned never started, so the refusal must
    /// not say it did. The sentence used to read "was started and it could not
    /// be started", which contradicts itself and invites the reader to trust
    /// neither half.
    #[test]
    fn a_backend_that_never_started_is_not_described_as_having_started() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| {
            ProbeRun::Unstartable("Exec format error (os error 8)".to_owned())
        })
        .expect_err("a backend that cannot be started is refused");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("could not be started at all"),
            "{rendered}"
        );
        assert!(
            !rendered.contains("was started and"),
            "nothing was started, so the refusal may not say so: {rendered}"
        );
    }

    /// And a backend that did start says so, so the clause above is a
    /// distinction rather than its blanket removal.
    #[test]
    fn a_backend_that_started_and_then_died_is_described_as_having_started() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| ProbeRun::Failed {
            status: "exit code 134 (0x00000086)".to_owned(),
            output: String::new(),
        })
        .expect_err("a crashing backend is refused");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("was started and ended with"),
            "{rendered}"
        );
    }

    /// The quoted output is a child process's and so untrusted. An escape
    /// sequence in it reaches a terminal verbatim without this, where it can
    /// move the cursor over the rest of the refusal -- the fix id included --
    /// or hide it. The visible text is kept; only the sequences go.
    #[test]
    fn an_escape_sequence_in_the_backends_output_does_not_reach_the_refusal() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| ProbeRun::Failed {
            status: "exit code 134 (0x00000086)".to_owned(),
            output: "\u{1b}[2Jggml_vulkan: no device\u{1b}[31m found\n".to_owned(),
        })
        .expect_err("a crashing backend is refused");
        let rendered = format!("{error:#}");
        assert!(
            !rendered.contains('\u{1b}'),
            "an escape reached the terminal: {rendered:?}"
        );
        assert!(
            rendered.contains("ggml_vulkan: no device found"),
            "what it printed is still the point: {rendered}"
        );
    }

    /// A progress bar redraws one line with `\r`, so the whole line is quoted
    /// as one unreadable run without this. Only the last frame is of interest.
    #[test]
    fn only_the_last_frame_of_a_redrawn_line_is_quoted() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| ProbeRun::Failed {
            status: "exit code 134 (0x00000086)".to_owned(),
            output: "loading 10%\rloading 90%\rloading done\n".to_owned(),
        })
        .expect_err("a crashing backend is refused");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("loading done"), "{rendered}");
        assert!(
            !rendered.contains("loading 10%"),
            "an overwritten frame was quoted as if it were still on screen: {rendered}"
        );
    }

    /// And one line cannot be long enough to push the rest of the refusal --
    /// the binary, the exit code, the fix id -- out of a reader's view.
    #[test]
    fn one_very_long_output_line_cannot_bury_the_rest_of_the_refusal() {
        let error = verify_backend_runs_with("vulkan", &binary(), &mut |_| ProbeRun::Failed {
            status: "exit code 134 (0x00000086)".to_owned(),
            output: format!("{}\n", "x".repeat(QUOTED_CHILD_OUTPUT_LINE_CHARS * 4)),
        })
        .expect_err("a crashing backend is refused");
        let rendered = format!("{error:#}");
        let longest = rendered.lines().map(|line| line.chars().count()).max();
        assert!(
            longest.is_some_and(|longest| longest <= QUOTED_CHILD_OUTPUT_LINE_CHARS + 2),
            "a quoted line was not capped: longest {longest:?}"
        );
        assert!(
            rendered.contains(rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID),
            "{rendered}"
        );
    }

    /// The two places that quote a child's output back to a user -- this
    /// module's refusal and `direct_llama`'s readiness failure -- cap a line at
    /// one width, because a user meets both and a line that is safe in one is
    /// safe in the other. The width is written out here rather than taken from
    /// [`QUOTED_CHILD_OUTPUT_LINE_CHARS`]: a test that reads the constant agrees
    /// with whatever it is set to and so pins nothing.
    #[test]
    fn the_two_quoted_failures_cap_a_line_at_the_same_width() {
        const WIDTH: usize = 300;
        let long = "x".repeat(WIDTH * 3);
        let dir = crate::test_support::scratch_dir("probe-cap");
        let log_path = dir.path().join("serve.log");
        std::fs::write(&log_path, format!("{long}\n")).unwrap();

        let from_log = crate::direct_llama::quoted_log_tail(Some(&log_path));
        let from_probe = quoted_output(&format!("{long}\n"));
        // Only the quoted line itself is measured: each helper writes a header
        // of its own around it (the log's path, " It printed:"), and those are
        // not what is capped.
        let longest = |text: &str| {
            text.lines()
                .filter(|line| line.trim_start().starts_with('x'))
                .map(|line| line.trim().chars().count())
                .max()
                .unwrap_or_default()
        };
        assert_eq!(
            longest(&from_log),
            WIDTH,
            "the readiness failure capped a line somewhere other than {WIDTH}: {from_log:?}"
        );
        assert_eq!(
            longest(&from_probe),
            WIDTH,
            "the test run's refusal capped a line somewhere other than {WIDTH}: {from_probe:?}"
        );
    }

    /// Presence is the signal, as it is for the two sibling opt-outs this one
    /// is documented as matching. `VAR=` is the spelling that told them apart
    /// while this one asked for a non-empty value: it disabled the siblings and
    /// not this.
    #[test]
    fn the_opt_out_is_presence_only_like_its_siblings() {
        use std::ffi::OsStr;
        assert!(!opt_out_is_set(None), "unset leaves the check on");
        assert!(
            opt_out_is_set(Some(OsStr::new(""))),
            "an empty value is still the variable being set"
        );
        assert!(opt_out_is_set(Some(OsStr::new("1"))));
        assert!(
            opt_out_is_set(Some(OsStr::new("0"))),
            "the value is not read, so `0` does not mean `on`"
        );
    }

    /// The opt-out's outcome. Nothing exercised `skipped` before this, so the
    /// branch that turns the whole check off -- and the `BackendTestRun` that
    /// records a verification as not having happened -- could have been deleted
    /// or inverted without a test noticing.
    ///
    /// The stand-in crashes, so a backend that was run could not produce this
    /// result: the only way to `Ok` here is not to have run it.
    #[test]
    fn the_opt_out_turns_the_check_off_rather_than_passing_it() {
        let mut runs = 0;
        let run = verify_backend_runs_unless_disabled(true, "vulkan", &binary(), &mut |_| {
            runs += 1;
            ProbeRun::Failed {
                status: "exit code 134 (0x00000086)".to_owned(),
                output: String::new(),
            }
        })
        .expect("the opt-out must not fail the serve");

        assert_eq!(runs, 0, "the backend was run despite the opt-out");
        assert!(run.skipped);
        assert_eq!(
            run.status(),
            "skipped",
            "a run that did not happen must not be recorded as one that passed"
        );
        assert!(
            run.devices.is_empty(),
            "nothing enumerated any device, so none may be claimed"
        );
    }

    /// And the same backend, with the opt-out off, is refused -- so the seam
    /// above is the opt-out and not a second way of passing.
    #[test]
    fn without_the_opt_out_the_same_backend_is_refused() {
        let error = verify_backend_runs_unless_disabled(false, "vulkan", &binary(), &mut |_| {
            ProbeRun::Failed {
                status: "exit code 134 (0x00000086)".to_owned(),
                output: String::new(),
            }
        })
        .expect_err("with the check on, a crashing backend cannot serve");
        assert!(format!("{error:#}").contains("will not run"), "{error:#}");
    }
}
