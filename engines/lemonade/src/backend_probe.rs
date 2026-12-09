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

use crate::process::{apply_environment_vars, describe_exit_status, hide_child_console_window};

/// The opt-out, for a host where the test run is wrong about a backend that
/// does work. Mirrors the backend alignment's own opt-out
/// ([`crate::LEMONADE_BACKEND_ALIGNMENT_DISABLED_ENV`]) and the host-library
/// check's ([`crate::host_libraries::LEMONADE_HOST_LIBRARY_CHECK_DISABLED_ENV`]):
/// a gate with no exit turns one false positive into a host that cannot serve
/// at all. Presence is the signal, as it is for both of those -- any value,
/// the empty string included, turns the run off, so a user who exports the
/// three together gets the same answer from each.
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
    /// It was still running at the timeout and was stopped.
    TimedOut { output: String },
    /// It could not be started, or could not be watched once started.
    Unstartable(String),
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
    std::env::var_os(BACKEND_TEST_RUN_DISABLED_ENV).is_some()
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
    if backend_test_run_disabled() {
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
    if let Some(failure) = unusable_reason(&version) {
        bail!(wont_run_message(
            backend_name,
            binary,
            VERSION_ARGS,
            &failure
        ));
    }
    let listing = run(DEVICE_ARGS);
    let ProbeRun::Ok(listing) = listing else {
        let failure = unusable_reason(&listing).unwrap_or_else(|| "it did not answer".to_owned());
        bail!(wont_run_message(
            backend_name,
            binary,
            DEVICE_ARGS,
            &failure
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

/// Why `run` means the backend cannot be served with, or `None` when it ran.
///
/// Every non-success is one reason in the user's terms: the program did not
/// run. What separates them is only the detail line, which is why they share a
/// fix id.
fn unusable_reason(run: &ProbeRun) -> Option<String> {
    match run {
        ProbeRun::Ok(_) => None,
        ProbeRun::Failed { status, output } => {
            Some(format!("it ended with {status}{}", quoted_output(output)))
        }
        ProbeRun::TimedOut { output } => Some(format!(
            "it did not answer within {} seconds and was stopped{}",
            PROBE_TIMEOUT.as_secs(),
            quoted_output(output)
        )),
        ProbeRun::Unstartable(error) => Some(format!("it could not be started: {error}")),
    }
}

/// The failure for a backend that would not run. It names the backend, the
/// binary, the exact command, the exit code and the catalog entry that explains
/// the usual causes -- in that order, because the first three are what makes the
/// last one worth following.
fn wont_run_message(backend_name: &str, binary: &Path, args: &[&str], failure: &str) -> String {
    format!(
        "Lemonade's {backend_name} llama.cpp backend will not run: `{} {}` was started and \
         {failure}\nThe backend is installed, and its libraries resolve, but the program itself \
         does not start, so serving with it would fail minutes later with nothing to show for \
         it.\napply with: rocm fix {}",
        binary.display(),
        args.join(" "),
        rocm_core::LLAMACPP_BACKEND_CRASH_FIX_ID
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
fn quoted_output(output: &str) -> String {
    let lines: Vec<&str> = output
        .lines()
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
        .map(|line| format!("  {}", line.trim_end()))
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
pub(crate) fn parse_listed_gpu_devices(output: &str) -> Vec<String> {
    let mut devices = Vec::new();
    let mut in_listing = false;
    for line in output.lines() {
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
    let sink = match tempfile::tempfile() {
        Ok(file) => file,
        Err(error) => return ProbeRun::Unstartable(format!("no place to capture output: {error}")),
    };
    let (Ok(out), Ok(err)) = (sink.try_clone(), sink.try_clone()) else {
        return ProbeRun::Unstartable("the output capture could not be shared".to_owned());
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
    let deadline = Instant::now() + PROBE_TIMEOUT;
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
            // The child is running and cannot be asked about. Stop it like any
            // other probe that will not answer, rather than reporting an exit
            // that was never observed.
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return ProbeRun::Unstartable(format!("it could not be watched: {error}"));
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return ProbeRun::TimedOut {
                output: captured_output(&sink),
            };
        }
        std::thread::sleep(PROBE_POLL_INTERVAL);
    }
}

/// What the probe wrote, from the start of the capture file, capped at
/// [`MAX_PROBE_OUTPUT_BYTES`]. A capture that cannot be read back is empty
/// output, not a failure: the exit status is the finding, and the text only
/// explains it.
fn captured_output(sink: &std::fs::File) -> String {
    // `&File` is itself `Read + Seek`, so the capture is read back without
    // taking the handle the child is still writing through.
    let mut reader = sink;
    if reader.seek(SeekFrom::Start(0)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    if reader
        .take(MAX_PROBE_OUTPUT_BYTES)
        .read_to_end(&mut bytes)
        .is_err()
    {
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
            "fix-25-llamacpp-backend-crash"
        );
    }

    #[test]
    fn a_backend_that_hangs_is_stopped_and_reported_rather_than_waited_out() {
        let error = verify_backend_runs_with("rocm", &binary(), &mut |_| ProbeRun::TimedOut {
            output: String::new(),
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

    #[test]
    fn a_binary_that_is_not_there_is_unstartable_rather_than_a_panic() {
        let run = run_probe(Path::new("/nonexistent/llama-server"), &["--version"], &[]);
        assert!(matches!(run, ProbeRun::Unstartable(_)), "{run:?}");
    }
}
