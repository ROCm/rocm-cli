// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The framework probes: PyTorch (through the active runtime, a project
//! environment the user named, or `PATH`) and llama.cpp.
//! A probe run that timed out or whose output may be short is noted as such.

use super::{Examination, FrameworkProbe};
use crate::command_capture::{CommandCapture, CommandOutcome};
use crate::probe_exec::{reported_rc, run, run_with_env, which};
use crate::{FrameworkInterpreter, InterpreterOrigin, RUNTIME_LIBRARY_PATH_ENV};
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

const PYTORCH_PROBE: &str = concat!(
    "import json,sys\n",
    "out={'ok':False}\n",
    "try:\n",
    "  import torch\n",
    "  out['ok']=True\n",
    "  out['version']=torch.__version__\n",
    "  out['hip']=getattr(torch.version,'hip',None)\n",
    "  out['cuda']=getattr(torch.version,'cuda',None)\n",
    // A torch that raises here has still said what it is, and may have
    // loaded the HIP library it would use: the error is kept beside what is
    // read below, not in place of it.
    "  try: out['is_available']=bool(torch.cuda.is_available())\n",
    "  except Exception as ex: out['error']=type(ex).__name__+': '+str(ex)\n",
    "  try: out['device_count']=int(torch.cuda.device_count())\n",
    "  except Exception: out['device_count']=0\n",
    "  try: out['arch_list']=list(torch.cuda.get_arch_list())\n",
    "  except Exception: out['arch_list']=[]\n",
    "  try:\n",
    "    import importlib.util\n",
    "    out['directml']=importlib.util.find_spec('torch_directml') is not None\n",
    "  except Exception: out['directml']=False\n",
    // Read last, after `is_available()` has initialised the HIP runtime: the
    // library torch loaded, from this process's own memory map on Linux and
    // its module list on Windows.
    "  hl=None\n",
    "  try:\n",
    "    with open('/proc/self/maps') as f:\n",
    "      for line in f:\n",
    "        p=line.split(None,5)\n",
    "        if len(p)==6 and 'libamdhip64' in p[5]:\n",
    // A library replaced on disk after it was mapped carries the kernel's
    // own " (deleted)" after its path.
    "          hl=p[5].strip()\n",
    "          if hl.endswith(' (deleted)'): hl=hl[:-10]\n",
    "          break\n",
    "  except Exception: pass\n",
    "  if hl is None and sys.platform=='win32':\n",
    "    try:\n",
    "      import ctypes,os\n",
    "      from ctypes import wintypes as w\n",
    // By absolute path, as every DLL this CLI loads.
    "      sd=os.path.join(os.environ.get('SystemRoot','C:/Windows'),'System32')\n",
    "      k=ctypes.WinDLL(os.path.join(sd,'kernel32.dll')); ps=ctypes.WinDLL(os.path.join(sd,'psapi.dll'))\n",
    "      k.GetCurrentProcess.restype=w.HANDLE\n",
    "      ps.EnumProcessModules.argtypes=[w.HANDLE,ctypes.POINTER(w.HMODULE),w.DWORD,ctypes.POINTER(w.DWORD)]\n",
    "      k.GetModuleFileNameW.argtypes=[w.HMODULE,w.LPWSTR,w.DWORD]\n",
    "      mods=(w.HMODULE*4096)(); n=w.DWORD()\n",
    "      if ps.EnumProcessModules(k.GetCurrentProcess(),mods,ctypes.sizeof(mods),ctypes.byref(n)):\n",
    "        buf=ctypes.create_unicode_buffer(32768)\n",
    "        for m in mods[:min(4096,n.value//ctypes.sizeof(w.HMODULE))]:\n",
    "          if k.GetModuleFileNameW(m,buf,32768) and 'amdhip64' in buf.value.lower():\n",
    "            hl=buf.value; break\n",
    "    except Exception: pass\n",
    "  out['hip_library']=hl\n",
    "except Exception as ex:\n",
    "  out['error']=type(ex).__name__+': '+str(ex)\n",
    "sys.stdout.write(json.dumps(out))\n",
);

pub(super) fn probe_framework(
    e: &mut Examination,
    framework: FrameworkProbe,
    interpreter: Option<&FrameworkInterpreter>,
) {
    match framework {
        FrameworkProbe::Skip => e.framework = "skipped".to_owned(),
        FrameworkProbe::PyTorch => probe_pytorch(e, interpreter),
        FrameworkProbe::LlamaCpp => probe_llama_cpp(e),
        FrameworkProbe::Auto => {
            // A managed runtime brings its own interpreter, so the ambient PATH
            // no longer decides whether torch is worth asking about.
            if interpreter.is_some() || which("python") || which("python3") {
                probe_pytorch(e, interpreter);
                // An environment named with `--python` is the answer, torch or
                // not: a llama.cpp on PATH would replace it with a framework
                // from somewhere else.
                if e.framework == "pytorch"
                    || interpreter.is_some_and(|i| i.origin == InterpreterOrigin::PythonFlag)
                {
                    return;
                }
            }
            probe_llama_cpp(e);
        }
    }
}

fn probe_pytorch(e: &mut Examination, interpreter: Option<&FrameworkInterpreter>) {
    match interpreter {
        Some(interpreter) if interpreter.origin == InterpreterOrigin::ManagedRuntime => {
            probe_pytorch_in_runtime(e, interpreter);
        }
        Some(interpreter) => probe_pytorch_in_project_env(e, interpreter),
        None => probe_pytorch_on_path(e),
    }
}

/// Probe the torch of a Python environment the user named with `rocm diagnose
/// --python`.
///
/// Like the runtime probe, it never falls back to the `PATH` interpreter: the
/// user asked about this environment, and an answer about another one would be
/// reported under its name. Its loader path is left as the user's own, since a
/// project environment is started by the user's shell, not by this CLI.
fn probe_pytorch_in_project_env(e: &mut Examination, interpreter: &FrameworkInterpreter) {
    e.framework_source = interpreter.origin.framework_source().to_owned();
    e.framework_notes.push(format!(
        "Probed torch with the interpreter of --python: {}",
        interpreter.python.display()
    ));
    let capture = run(
        &interpreter.python.display().to_string(),
        &["-c", PYTORCH_PROBE],
        Duration::from_secs(20),
    );
    record_pytorch_probe(e, &capture);
}

/// Probe the torch the engines will actually load.
///
/// Deliberately does not fall back to the `PATH` interpreter when the runtime's
/// torch fails to import. Falling back would double the timeout budget and
/// produce an examination whose fields describe one interpreter while its notes
/// describe another — and a broken active runtime *is* the host's real answer,
/// because that is the torch `rocm serve` will run.
fn probe_pytorch_in_runtime(e: &mut Examination, interpreter: &FrameworkInterpreter) {
    e.framework_source = interpreter.origin.framework_source().to_owned();
    e.framework_notes.push(format!(
        "Probed torch with the active managed runtime's interpreter: {}",
        interpreter.python.display()
    ));
    let library_paths = crate::managed_runtime::runtime_loader_path_entries_read_only(
        &interpreter.python,
        &interpreter.library_paths,
    );
    // The note's claim that a launch or install writes the link is proven by the
    // tests of those paths, which live in their own crates:
    // `a_launch_carries_the_amd_smi_link_even_when_no_mpi_shim_is_due` (vLLM
    // launch), `runtime_environment_carries_the_amd_smi_link_dir` (ComfyUI launch)
    // and `the_device_probe_runs_with_the_amd_smi_link_on_its_loader_path` (the
    // install device probe). That the note stays away while the link is in place,
    // and that the probe never writes it, is
    // `the_framework_probe_picks_up_an_existing_amd_smi_link_and_never_writes_one`.
    // The note also shows while a leftover stub or `libnuma` link keeps the
    // directory off the probe's loader path, since a launch clears those too. That
    // clearing is `a_stale_numa_link_is_cleared_by_a_launch_and_held_back_by_a_diagnostic`
    // (rocm-core's shared helper, which the ComfyUI launch and the install probe
    // reach through `ensure_amd_smi_compat`) and, for the vLLM launch's own call,
    // `apply_therock_env_actually_runs_the_compat_shim_step`.
    if crate::managed_runtime::amd_smi_link_missing(&interpreter.python, &interpreter.library_paths)
    {
        e.framework_notes.push(
            "The runtime ships libamd_smi.so.<n> without the bare libamd_smi.so name and has no usable \
             amd-smi link yet: a launch or install writes it, and clears any leftover shim beside it \
             that would hide a host library. Until then torch can report 0 devices (seen beside a \
             host ROCm install)."
                .to_owned(),
        );
    }
    let env = runtime_library_path_env(e, &library_paths);
    let capture = run_with_env(
        &interpreter.python.display().to_string(),
        &["-c", PYTORCH_PROBE],
        &env,
        Duration::from_secs(20),
    );
    record_pytorch_probe(e, &capture);
}

/// Compose the loader path a runtime's torch needs, runtime entries ahead of
/// whatever the host already has, so the runtime's own ROCm wins.
///
/// A failure to compose it is recorded rather than swallowed: the import that
/// follows would die on a missing ROCm library and read as a broken runtime,
/// which is the misdiagnosis this whole path exists to avoid.
fn runtime_library_path_env(
    e: &mut Examination,
    library_paths: &[PathBuf],
) -> Vec<(String, OsString)> {
    if library_paths.is_empty() {
        return Vec::new();
    }
    let mut entries = library_paths.to_vec();
    if let Some(existing) = std::env::var_os(RUNTIME_LIBRARY_PATH_ENV) {
        // `runtime_path_list_split`, not `std::env::split_paths`: on Windows it
        // trims, drops empty entries and host-normalises each one, on top of the
        // same quoting rules `split_paths` applies. The sibling composition in
        // `probe_runtime_devices` (`apps/rocm/src/therock/probe.rs`, a different crate)
        // already uses it, and the two building the same variable differently is
        // how they drift.
        //
        // The quoting is what keeps the `join_paths` below on its `Ok` arm: this
        // variable is `PATH` on Windows, a quoted entry anywhere in the inherited
        // one is legal, and a splitter that left the `"` in place would fail the
        // join and cost the interpreter every library path rather than one.
        entries.extend(crate::runtime_path_list_split(&existing));
    }
    match std::env::join_paths(entries) {
        Ok(joined) => vec![(RUNTIME_LIBRARY_PATH_ENV.to_owned(), joined)],
        Err(err) => {
            e.framework_notes.push(format!(
                "Could not compose {RUNTIME_LIBRARY_PATH_ENV} for the runtime's interpreter ({err}); \
                 its torch may fail to load the runtime's ROCm libraries."
            ));
            Vec::new()
        }
    }
}

fn probe_pytorch_on_path(e: &mut Examination) {
    // On Windows `which` also accepts any `PATHEXT` spelling (`python.PY`, `.PS1`),
    // while the probe starts the bare name through `Command`, which only starts an
    // `.exe`: the same caveat as in `probe_llama_cpp`.
    let py = if which("python") {
        "python"
    } else if which("python3") {
        "python3"
    } else {
        e.framework_notes
            .push("No python interpreter found to probe torch.".to_owned());
        return;
    };
    e.framework_source = "path".to_owned();
    let mut capture = run(py, &["-c", PYTORCH_PROBE], Duration::from_secs(20));
    if (!capture.succeeded() || capture.stdout.trim().is_empty())
        && py == "python"
        && which("python3")
    {
        let retry = run("python3", &["-c", PYTORCH_PROBE], Duration::from_secs(20));
        if !retry.stdout.trim().is_empty() {
            capture = retry;
        }
    }
    record_pytorch_probe(e, &capture);
}

/// The note for a torch probe that printed nothing: what the run's ending says
/// about the interpreter, or else what its origin says about the advice to give.
///
/// A program that could not be started and a timeout are facts about the
/// interpreter, not about torch, and the venv advice of the last arm is actively
/// wrong for a managed runtime — its interpreter is the one that was asked. A
/// failure to wait reads as a timeout here, as it always has, and an interpreter
/// that itself exits `127` or `124` (a shim whose target is missing, `timeout`)
/// still reads as one that could not be started or timed out, because the notes
/// were once chosen from an exit code those numbers stood for.
fn empty_probe_note(outcome: CommandOutcome, framework_source: &str) -> &'static str {
    match outcome {
        CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) | CommandOutcome::Exited(127) => {
            "The torch probe interpreter could not be started."
        }
        CommandOutcome::TimedOut | CommandOutcome::WaitFailed | CommandOutcome::Exited(124) => {
            "The torch probe timed out."
        }
        _ if framework_source == "managed-runtime" => {
            "The active managed runtime's interpreter returned nothing for the torch probe."
        }
        // The user named this interpreter, so "activate the venv" would send them
        // to a different one.
        _ if framework_source != "path" => {
            "The named interpreter returned nothing for the torch probe; check that it is a Python interpreter."
        }
        _ => {
            "Could not import torch; if PyTorch is in a venv, activate it and re-run inside that venv."
        }
    }
}

/// The note for a run that printed something but may have printed less than it
/// would have: one that was cut off at its deadline, or one that exited `0` while
/// a descendant was still writing or a pipe failed to read
/// ([`CommandCapture::incomplete_output_note`]). `None` for a run whose output
/// is whole, and for one that failed on its own: that one is described by what it
/// printed.
fn cut_short_note(label: &str, capture: &CommandCapture) -> Option<String> {
    if capture.outcome.ran_out_of_time() {
        return Some(format!("{label} timed out; its output may be incomplete."));
    }
    capture
        .incomplete_output_note()
        .map(|why| format!("{label} output may be incomplete ({why})."))
}

fn record_pytorch_probe(e: &mut Examination, capture: &CommandCapture) {
    let out = capture.stdout.as_str();
    let err = capture.stderr.as_str();
    if out.trim().is_empty() {
        e.framework_notes
            .push(empty_probe_note(capture.outcome, &e.framework_source).to_owned());
        if let Some(last) = err.trim().lines().last() {
            let snippet: String = last.chars().take(200).collect();
            e.framework_notes.push(format!("python stderr: {snippet}"));
        }
        return;
    }
    // Said before the answer is read: whatever torch is described below, the
    // reader should know the probe did not finish cleanly.
    let cut_short = cut_short_note("The torch probe", capture);
    if let Some(note) = &cut_short {
        e.framework_notes.push(note.clone());
    }
    let Ok(data) = serde_json::from_str::<serde_json::Value>(out.trim()) else {
        // A probe that was cut off mid-answer returned half a document, not a
        // different kind of text: the note above already says what happened.
        if cut_short.is_none() {
            let snippet: String = out.chars().take(200).collect();
            e.framework_notes
                .push(format!("torch probe returned non-JSON: {snippet}"));
        }
        return;
    };
    // `ok` is set as soon as `import torch` returns, so an `error` beside it
    // with no version is a `torch` that imported and could not say what it is,
    // such as a leftover folder with no package in it: not a torch to describe.
    // One that gave its version and then failed further on (a raising
    // `is_available()`) is still described.
    let no_version = data
        .get("version")
        .and_then(serde_json::Value::as_str)
        .is_none_or(str::is_empty);
    if data.get("ok").and_then(serde_json::Value::as_bool) != Some(true)
        || (no_version && data.get("error").is_some_and(|err| !err.is_null()))
    {
        let err = data
            .get("error")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        e.framework_notes
            .push(format!("torch import failed: {err}"));
        return;
    }
    e.framework = "pytorch".to_owned();
    e.framework_version = data
        .get("version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(err) = data.get("error").and_then(serde_json::Value::as_str) {
        // The first line, as long as the other notes carrying interpreter
        // output: a HIP error goes on with advice over several more.
        let snippet: String = err.lines().next().unwrap_or("").chars().take(200).collect();
        e.framework_notes.push(format!(
            "torch {} imported, then failed: {snippet}",
            e.framework_version
        ));
    }
    let hip = data.get("hip").and_then(serde_json::Value::as_str);
    let cuda = data.get("cuda").and_then(serde_json::Value::as_str);
    e.framework_directml = data.get("directml").and_then(serde_json::Value::as_bool) == Some(true);
    if let Some(hip) = hip.filter(|h| !h.is_empty()) {
        e.framework_rocm_version = format!("hip={hip}");
    } else if let Some(cuda) = cuda.filter(|c| !c.is_empty()) {
        e.framework_rocm_version = format!("cuda={cuda}");
        e.framework_notes.push(
            "This torch wheel is a CUDA build, not a ROCm build. Reinstall from the ROCm wheel index."
                .to_owned(),
        );
    } else {
        // Neither runtime: a CPU-only wheel (`+cpu`, or the default PyPI wheel
        // on Windows), which is also what a DirectML setup runs torch as.
        // The fact only: whether it is a problem depends on the host, which
        // `check_8_wheel_rocm_mismatch` weighs.
        e.framework_notes.push(if e.framework_directml {
            "This torch is a CPU-only build (no HIP or CUDA), with torch-directml beside it."
                .to_owned()
        } else {
            "This torch is a CPU-only build (no HIP or CUDA).".to_owned()
        });
    }
    if let Some(library) = data
        .get("hip_library")
        .and_then(serde_json::Value::as_str)
        .filter(|l| !l.is_empty())
    {
        e.framework_hip_library = library.to_owned();
        e.framework_notes
            .push(format!("torch loaded the HIP runtime library {library}"));
    }
    if let Some(arch) = data.get("arch_list").and_then(serde_json::Value::as_array) {
        e.framework_arch_list = arch
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
    }
    if data
        .get("is_available")
        .and_then(serde_json::Value::as_bool)
        == Some(false)
    {
        e.framework_notes.push(
            "torch.cuda.is_available() returned False -- runtime can't see a GPU.".to_owned(),
        );
    }
}

fn probe_llama_cpp(e: &mut Examination) {
    // `which` follows `PATHEXT` on Windows, so a name can read as found through an
    // extension this probe cannot run (`llama-cli.PS1`): the probe starts the bare
    // name through `Command`, which only starts an `.exe`. The report can then
    // name a binary it cannot start; the later run fails and says so.
    let binary = ["llama-cli", "llama-server", "main"]
        .into_iter()
        .find(|name| which(name));
    let Some(binary) = binary else {
        e.framework_notes
            .push("No llama.cpp binary (llama-cli/llama-server/main) on PATH.".to_owned());
        return;
    };
    let capture = run(binary, &["--version"], Duration::from_secs(10));
    record_llama_cpp_probe(e, binary, &capture);
}

fn record_llama_cpp_probe(e: &mut Examination, binary: &str, capture: &CommandCapture) {
    let body = format!("{}{}", capture.stdout, capture.stderr);
    if !capture.succeeded() && body.is_empty() {
        e.framework_notes
            .push(if capture.outcome.ran_out_of_time() {
                format!("{binary} --version timed out")
            } else {
                format!(
                    "{binary} --version exited rc={}",
                    reported_rc(capture.outcome)
                )
            });
        return;
    }
    // Set only now that this probe is the one answering. Setting it on finding
    // the binary would, on the `Auto` fall-through from a failed runtime probe,
    // relabel the runtime's answer as the ambient one.
    e.framework_source = "path".to_owned();
    e.framework = "llama-cpp".to_owned();
    e.framework_version = body.trim().lines().next().map_or_else(
        || "unknown".to_owned(),
        |line| line.chars().take(200).collect(),
    );
    if let Some(note) = cut_short_note(&format!("{binary} --version"), capture) {
        e.framework_notes.push(note);
    }
    if body.contains("HIP") || body.contains("ROCm") || body.contains("hipBLAS") {
        e.framework_rocm_version = "GGML_HIP=ON".to_owned();
    } else {
        e.framework_notes.push(
            "llama.cpp binary doesn't advertise HIP/ROCm support; was it built with `cmake -DGGML_HIP=ON -DAMDGPU_TARGETS=<gfx>`?"
                .to_owned(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialises the tests that read or replace the process-global
    /// `RUNTIME_LIBRARY_PATH_ENV` while they run. Env is shared by every test
    /// thread, so a test that sets it and one that composes a child env from it
    /// can otherwise see each other's value mid-test.
    #[cfg(unix)]
    static PROCESS_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Replaces a process-global environment variable for as long as it lives,
    /// putting the previous value back on drop.
    ///
    /// A scope guard rather than straight-line save/restore because the restore
    /// has to survive a panic: an assertion firing between the two halves skips
    /// the restore, and the mutated variable then leaks into every later test in
    /// this binary. The lock above only serialises those tests -- it does not
    /// undo the write, and recovering from its poison hands the next test the
    /// leaked value.
    #[cfg(unix)]
    struct EnvVarGuard {
        key: &'static str,
        previous: Option<std::ffi::OsString>,
    }

    #[cfg(unix)]
    impl EnvVarGuard {
        #[allow(unsafe_code)] // std::env::set_var is unsafe in edition 2024
        fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
            let previous = std::env::var_os(key);
            unsafe {
                std::env::set_var(key, value);
            }
            Self { key, previous }
        }
    }

    #[cfg(unix)]
    impl Drop for EnvVarGuard {
        #[allow(unsafe_code)] // std::env::set_var/remove_var are unsafe in edition 2024
        fn drop(&mut self) {
            unsafe {
                match self.previous.take() {
                    Some(value) => std::env::set_var(self.key, value),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    #[test]
    fn asking_to_skip_the_frameworks_is_recorded_as_skipped() {
        // Host-independent on purpose: every other variant depends on what is
        // installed, so this is the one the CLI flag can be pinned against
        // anywhere. "skipped" is a distinct answer from "unknown" -- the latter
        // means the probe ran and found nothing.
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::Skip, None);
        assert_eq!(e.framework, "skipped");
    }

    #[test]
    fn a_skipped_framework_probe_runs_no_interpreter() {
        // The reason to offer `skip` at all: the other variants start Python to
        // read the framework's ROCm build. Nothing else on the Examination may
        // move, or "skip" would be quietly doing work.
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::Skip, None);
        assert!(e.framework_version.is_empty());
        assert!(e.framework_rocm_version.is_empty());
        assert!(e.framework_arch_list.is_empty());
        assert!(e.framework_notes.is_empty());
    }

    /// What a healthy ROCm torch answers the probe, shared by the fakes below so
    /// a change to the probe's contract lands in one place.
    #[cfg(unix)]
    const RUNTIME_TORCH_OK_JSON: &str = r#"{"ok":true,"version":"2.11.0+rocm7.14.1","hip":"7.14.60850","cuda":null,"is_available":true,"device_count":1,"arch_list":["gfx942"]}"#;

    /// A stand-in for a managed runtime's interpreter.
    ///
    /// It answers like a ROCm torch **only** when the runtime's library
    /// directory reached it on the loader path, which is what the real thing
    /// does: a TheRock runtime's torch resolves HIP from a sibling
    /// `_rocm_sdk_core` package, so without those directories the import dies on
    /// `libroctx64.so.4`. Keying the fake on that means a probe that forgets the
    /// library paths fails the test instead of quietly reporting a broken
    /// runtime.
    #[cfg(unix)]
    fn plant_fake_runtime_interpreter(label: &str) -> (std::path::PathBuf, FrameworkInterpreter) {
        use crate::fake_executable::write_fake_executable;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-{label}-{}",
            crate::test_support::unique_suffix()
        ));
        let libs = root.join("lib");
        std::fs::create_dir_all(&libs).expect("plant the runtime library dir");
        let python = root.join("python");
        write_fake_executable(&python,
            format!(
                "#!/bin/sh\n\
                 case \"${env}\" in\n\
                 *{marker}*) printf '%s' '{ok}' ;;\n\
                 *) printf '%s' '{broken}' ;;\n\
                 esac\n",
                env = RUNTIME_LIBRARY_PATH_ENV,
                marker = libs.display(),
                ok = RUNTIME_TORCH_OK_JSON,
                broken = r#"{"ok":false,"error":"ImportError: libroctx64.so.4: cannot open shared object file"}"#,
            ),
        )
        .expect("plant the fake interpreter");

        let interpreter = FrameworkInterpreter {
            python,
            library_paths: vec![libs],
            origin: InterpreterOrigin::ManagedRuntime,
        };
        (root, interpreter)
    }

    #[cfg(unix)]
    #[test]
    fn plant_fake_runtime_interpreter_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| {
            plant_fake_runtime_interpreter("same-label").0
        });
    }

    /// The torch probe runs with the amd-smi link's directory on its loader path
    /// where an install or launch already made it, and never writes one: an
    /// examination must not change the environment it reports on.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_framework_probe_picks_up_an_existing_amd_smi_link_and_never_writes_one() {
        use crate::fake_executable::write_fake_executable;

        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-amd-smi-{}",
            crate::test_support::unique_suffix()
        ));
        let sdk_lib = root.join("sdk").join("lib");
        let bin = root.join("env").join("bin");
        let compat = root.join("env").join(crate::RUNTIME_COMPAT_DIR_NAME);
        std::fs::create_dir_all(&sdk_lib).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(sdk_lib.join("libamd_smi.so.26"), b"sdk").unwrap();
        let python = bin.join("python");
        write_fake_executable(
            &python,
            format!(
                "#!/bin/sh\n\
                 case \"${env}\" in\n\
                 *{compat_name}*) printf '%s' '{ok}' ;;\n\
                 *) printf '%s' '{broken}' ;;\n\
                 esac\n",
                env = RUNTIME_LIBRARY_PATH_ENV,
                compat_name = crate::RUNTIME_COMPAT_DIR_NAME,
                ok = RUNTIME_TORCH_OK_JSON,
                broken = r#"{"ok":false,"error":"no amd-smi link on the loader path"}"#,
            ),
        )
        .unwrap();
        let interpreter = FrameworkInterpreter {
            python,
            library_paths: vec![sdk_lib.clone()],
            origin: InterpreterOrigin::ManagedRuntime,
        };

        let mut without = Examination::default();
        probe_framework(&mut without, FrameworkProbe::PyTorch, Some(&interpreter));
        let written = compat.exists();

        std::fs::create_dir_all(&compat).unwrap();
        std::os::unix::fs::symlink(
            sdk_lib.join("libamd_smi.so.26"),
            compat.join("libamd_smi.so"),
        )
        .unwrap();
        let mut with = Examination::default();
        probe_framework(&mut with, FrameworkProbe::PyTorch, Some(&interpreter));

        // A leftover `libnuma.so.1` link beside the right link holds the directory
        // back (the probe runs without it on its loader path, so the torch import
        // still fails), and the note says a launch or install clears it.
        std::os::unix::fs::symlink("/does/not/exist", compat.join("libnuma.so.1")).unwrap();
        let mut held = Examination::default();
        probe_framework(&mut held, FrameworkProbe::PyTorch, Some(&interpreter));
        let numa_still_there = compat.join("libnuma.so.1").symlink_metadata().is_ok();
        std::fs::remove_dir_all(&root).ok();

        assert!(!written, "the probe wrote the shim directory");
        // Without the link the fake interpreter fails with its one specific
        // message, so the test goes red only for the missing link directory.
        assert!(
            without
                .framework_notes
                .iter()
                .any(|note| note == "torch import failed: no amd-smi link on the loader path"),
            "{:?}",
            without.framework_notes
        );
        assert_eq!(without.framework_version, "");
        // A runtime that needs the link and has none says so, since a launch that
        // could not write it is silent; with the link there is nothing to say.
        let link_note = |e: &Examination| {
            e.framework_notes
                .iter()
                .any(|note| note.contains("has no usable amd-smi link yet"))
        };
        assert!(link_note(&without), "{:?}", without.framework_notes);
        assert!(!link_note(&with), "{:?}", with.framework_notes);
        assert!(numa_still_there, "the probe removed the leftover link");
        assert_eq!(held.framework_version, "", "{:?}", held.framework_notes);
        assert!(
            held.framework_notes
                .iter()
                .any(|note| note.contains("clears any leftover shim beside it")),
            "{:?}",
            held.framework_notes
        );
        assert_eq!(with.framework_version, "2.11.0+rocm7.14.1");
    }

    #[test]
    #[cfg(unix)]
    fn the_framework_probe_reads_the_active_runtimes_torch() {
        // The bug this pins: torch lives only inside the managed runtime, so a
        // probe that resolves its interpreter from PATH reports `unknown` for a
        // host that has a working one.
        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (root, interpreter) = plant_fake_runtime_interpreter("runtime-torch");
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "pytorch");
        assert_eq!(e.framework_version, "2.11.0+rocm7.14.1");
        assert_eq!(e.framework_rocm_version, "hip=7.14.60850");
        assert_eq!(e.framework_arch_list, vec!["gfx942".to_owned()]);
        assert_eq!(e.framework_source, "managed-runtime");
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note.contains("active managed runtime's interpreter")),
            "the shift away from PATH must be self-describing: {:?}",
            e.framework_notes
        );
    }

    #[test]
    #[cfg(unix)]
    fn a_runtime_without_its_library_path_reports_the_import_failure() {
        // Withholding the library paths turns "no torch" into "torch import
        // failed", which reads as a broken runtime -- a worse answer than the
        // silence it replaced. This pins how that case is REPORTED; the
        // composition itself is pinned by
        // `the_framework_probe_reads_the_active_runtimes_torch`, whose fake
        // interpreter only answers when the loader path actually reached it.
        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (root, mut interpreter) = plant_fake_runtime_interpreter("runtime-no-libs");
        interpreter.library_paths.clear();
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "unknown");
        assert_eq!(e.framework_source, "managed-runtime");
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note.contains("libroctx64.so.4")),
            "expected the loader failure to be reported: {:?}",
            e.framework_notes
        );
    }

    /// A stand-in interpreter that records the loader path it was handed.
    ///
    /// `plant_fake_runtime_interpreter` only judges whether the runtime's own
    /// directory arrived, which cannot see what became of the entries the host
    /// already had. This one writes the whole variable out, so a test can assert
    /// on both halves of the merge and on their ORDER -- which is what decides
    /// whose ROCm the runtime's torch loads.
    #[cfg(unix)]
    fn plant_loader_path_recording_interpreter(
        label: &str,
    ) -> (std::path::PathBuf, std::path::PathBuf, FrameworkInterpreter) {
        use crate::fake_executable::write_fake_executable;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-{label}-{}",
            crate::test_support::unique_suffix()
        ));
        let libs = root.join("lib");
        std::fs::create_dir_all(&libs).expect("plant the runtime library dir");
        let recorded = root.join("loader-path");
        let python = root.join("python");
        write_fake_executable(
            &python,
            format!(
                "#!/bin/sh\n\
                 printf '%s' \"${env}\" > '{recorded}'\n\
                 printf '%s' '{ok}'\n",
                env = RUNTIME_LIBRARY_PATH_ENV,
                recorded = recorded.display(),
                ok = RUNTIME_TORCH_OK_JSON,
            ),
        )
        .expect("plant the recording interpreter");

        let interpreter = FrameworkInterpreter {
            python,
            library_paths: vec![libs],
            origin: InterpreterOrigin::ManagedRuntime,
        };
        (root, recorded, interpreter)
    }

    #[cfg(unix)]
    #[test]
    fn plant_loader_path_recording_interpreter_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| {
            plant_loader_path_recording_interpreter("same-label").0
        });
    }

    #[test]
    #[cfg(unix)]
    fn the_runtime_loader_path_keeps_the_entries_the_host_already_had() {
        // The merge branch neither sibling reaches: one clears `library_paths`
        // and returns before the merge, the other never sets the variable, so on
        // a host that leaves it unset `if let Some(existing)` is skipped and the
        // extend below it never runs.
        //
        // What it guards is that PREPENDING the runtime's directories does not
        // DISCARD the inherited ones. A runtime's torch still resolves its C++
        // runtime and other system libraries from the host, so dropping them
        // would fail the import and report a healthy runtime broken -- the same
        // misdiagnosis `runtime_library_path_env` exists to avoid, reached by a
        // different route.
        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (root, recorded, interpreter) =
            plant_loader_path_recording_interpreter("runtime-loader-merge");
        // Under `root` so teardown takes it too, and named so it cannot appear
        // as a substring of the runtime's own `lib` entry.
        let inherited = root.join("host-lib");

        // Dropped before `_guard`, so the variable is restored while this test
        // still holds the lock, and restored at all if an assertion below panics.
        let _env = EnvVarGuard::set(RUNTIME_LIBRARY_PATH_ENV, &inherited);
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));

        let seen = std::fs::read_to_string(&recorded)
            .expect("the recording interpreter must have written its loader path");
        let runtime_lib = interpreter.library_paths[0].display().to_string();
        let inherited = inherited.display().to_string();
        std::fs::remove_dir_all(&root).ok();

        let runtime_at = seen.find(&runtime_lib);
        let inherited_at = seen.find(&inherited);
        assert!(
            runtime_at.is_some(),
            "the runtime's own library directory must reach the child: {seen:?}"
        );
        assert!(
            inherited_at.is_some(),
            "the inherited entry must survive the merge, or the runtime's torch \
             loses the system libraries it still loads: {seen:?}"
        );
        assert!(
            runtime_at < inherited_at,
            "the runtime's ROCm must win over the host's, so its entries lead: {seen:?}"
        );
    }

    /// A stand-in for a project environment's interpreter that runs the real
    /// `python3` with `site` (a directory of fake modules) on its import path.
    #[cfg(target_os = "linux")]
    fn project_interpreter_running_python3_with(site: &std::path::Path) -> FrameworkInterpreter {
        use crate::fake_executable::write_fake_executable;

        let python = site.join("python");
        write_fake_executable(
            &python,
            format!(
                "#!/bin/sh\nPYTHONPATH='{}' exec python3 \"$@\"\n",
                site.display()
            ),
        )
        .expect("plant the wrapper interpreter");
        FrameworkInterpreter {
            python,
            library_paths: Vec::new(),
            origin: InterpreterOrigin::PythonFlag,
        }
    }

    /// The probe script itself, run by a real Python against a fake `torch`
    /// that loads a shared library named `libamdhip64.so.6` and has
    /// `torch_directml` beside it: what the probe reads from the process is
    /// what was loaded, by path.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_probe_reports_the_hip_library_torch_loaded_and_directml_beside_it() {
        assert!(
            which("python3"),
            "this test runs the probe script with the real python3"
        );
        let site = std::env::temp_dir().join(format!(
            "rocm-core-examine-project-env-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(site.join("torch")).unwrap();
        std::fs::create_dir_all(site.join("torch_directml")).unwrap();
        std::fs::write(site.join("torch_directml").join("__init__.py"), "").unwrap();
        // Any real shared object will do as the library to load: this test
        // process's own C library, under the HIP runtime's name.
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let libc = maps
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
            .find(|path| path.contains("/libc.so") || path.contains("/libc-"))
            .expect("this test process maps a C library");
        let hip = site.join("libamdhip64.so.6");
        std::fs::copy(libc, &hip).unwrap();
        std::fs::write(
            site.join("torch").join("__init__.py"),
            format!(
                "import ctypes\n\
                 ctypes.CDLL('{}')\n\
                 __version__ = '2.7.1+rocm6.4'\n\
                 class version:\n    hip = '6.4.43482'\n    cuda = None\n\
                 class cuda:\n    \
                   @staticmethod\n    def is_available(): return True\n    \
                   @staticmethod\n    def device_count(): return 1\n    \
                   @staticmethod\n    def get_arch_list(): return ['gfx1100']\n",
                hip.display()
            ),
        )
        .unwrap();
        let interpreter = project_interpreter_running_python3_with(&site);

        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::Auto, Some(&interpreter));
        std::fs::remove_dir_all(&site).ok();

        assert_eq!(e.framework, "pytorch", "{:?}", e.framework_notes);
        assert_eq!(e.framework_source, "python-flag");
        assert_eq!(e.framework_rocm_version, "hip=6.4.43482");
        assert_eq!(e.framework_hip_library, hip.display().to_string());
        assert!(e.framework_directml);
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note.contains("interpreter of --python")),
            "{:?}",
            e.framework_notes
        );
    }

    /// The probe's Windows branch, run by a real Python on a lane that is not
    /// Windows: the fake `torch` claims `sys.platform == 'win32'` and swaps
    /// `ctypes.WinDLL` for a stand-in whose process module list holds the HIP
    /// runtime's DLL. This reads the branch's logic (the module walk, the name
    /// match, the result), not the Win32 calls themselves, which only a Windows
    /// lane with a real torch exercises.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_probe_reads_the_hip_library_from_the_windows_module_list() {
        assert!(
            which("python3"),
            "this test runs the probe script with the real python3"
        );
        let site = std::env::temp_dir().join(format!(
            "rocm-core-examine-win-modules-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(site.join("torch")).unwrap();
        std::fs::write(
            site.join("torch").join("__init__.py"),
            r"import sys, ctypes
from ctypes import wintypes
sys.platform = 'win32'
__version__ = '2.7.1+rocm7.1'
class version:
    hip = '7.1.0'
    cuda = None
class cuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def device_count(): return 1
    @staticmethod
    def get_arch_list(): return ['gfx1151']

NAMES = {
    1: 'C:\\Windows\\System32\\kernel32.dll',
    2: 'C:\\Program Files\\AMD\\ROCm\\7.1\\bin\\amdhip64_7.dll',
}

class Fn:
    def __init__(self, f):
        self.f = f
        self.argtypes = None
        self.restype = None
    def __call__(self, *a):
        return self.f(*a)

def enum_modules(handle, mods, size, ref):
    mods[0] = 1
    mods[1] = 2
    ref._obj.value = 2 * ctypes.sizeof(wintypes.HMODULE)
    return 1

def module_name(module, buf, size):
    buf.value = NAMES[module]
    return len(buf.value)

class Dll:
    def __init__(self, path):
        self.GetCurrentProcess = Fn(lambda: 1)
        self.GetModuleFileNameW = Fn(module_name)
        self.EnumProcessModules = Fn(enum_modules)

ctypes.WinDLL = Dll
",
        )
        .unwrap();
        let interpreter = project_interpreter_running_python3_with(&site);

        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::Auto, Some(&interpreter));
        std::fs::remove_dir_all(&site).ok();

        assert_eq!(e.framework, "pytorch", "{:?}", e.framework_notes);
        assert_eq!(
            e.framework_hip_library,
            "C:\\Program Files\\AMD\\ROCm\\7.1\\bin\\amdhip64_7.dll"
        );
    }

    /// A CPU-only torch has neither a HIP nor a CUDA version, and says so
    /// rather than leaving the build blank.
    #[test]
    #[cfg(unix)]
    fn a_cpu_only_torch_in_a_named_environment_is_recorded_as_cpu_only() {
        use crate::fake_executable::write_fake_executable;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-cpu-torch-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let python = root.join("python");
        write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"ok\":true,\"version\":\"2.9.0+cpu\",\"hip\":null,\"cuda\":null,\"is_available\":false,\"device_count\":0,\"arch_list\":[],\"directml\":false,\"hip_library\":null}'\n",
        )
        .unwrap();
        let interpreter = FrameworkInterpreter {
            python,
            library_paths: Vec::new(),
            origin: InterpreterOrigin::PythonFlag,
        };
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "pytorch");
        assert_eq!(e.framework_source, "python-flag");
        assert_eq!(e.framework_rocm_version, "");
        assert_eq!(e.framework_hip_library, "");
        assert!(!e.framework_directml);
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note == "This torch is a CPU-only build (no HIP or CUDA)."),
            "{:?}",
            e.framework_notes
        );
    }

    /// The user named this interpreter, so an empty answer is reported as its
    /// own, never as "activate your venv" -- and no other interpreter is asked.
    #[test]
    #[cfg(unix)]
    fn a_named_interpreter_that_answers_nothing_is_reported_as_itself() {
        use crate::fake_executable::write_fake_executable;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-silent-python-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let python = root.join("python");
        write_fake_executable(&python, "#!/bin/sh\nexit 1\n").unwrap();
        let interpreter = FrameworkInterpreter {
            python,
            library_paths: Vec::new(),
            origin: InterpreterOrigin::PythonFlag,
        };
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "unknown");
        assert_eq!(e.framework_source, "python-flag");
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note.starts_with("The named interpreter returned nothing")),
            "{:?}",
            e.framework_notes
        );
        assert!(
            !e.framework_notes
                .iter()
                .any(|note| note.contains("activate it")),
            "{:?}",
            e.framework_notes
        );
    }

    /// A stand-in interpreter that prints `reply` for the torch probe.
    #[cfg(unix)]
    fn plant_replying_interpreter(
        label: &str,
        reply: &str,
        origin: InterpreterOrigin,
    ) -> (std::path::PathBuf, FrameworkInterpreter) {
        use crate::fake_executable::write_fake_executable;

        let root = std::env::temp_dir().join(format!(
            "rocm-core-examine-{label}-{}",
            crate::test_support::unique_suffix()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let python = root.join("python");
        write_fake_executable(&python, format!("#!/bin/sh\nprintf '%s' '{reply}'\n")).unwrap();
        let interpreter = FrameworkInterpreter {
            python,
            library_paths: Vec::new(),
            origin,
        };
        (root, interpreter)
    }

    /// `ok` is set as soon as `import torch` returns, so a `torch` that imports
    /// and then cannot answer (a leftover folder with no package in it) comes
    /// back with `ok` and an `error`: that is no torch to describe, least of
    /// all as a CPU-only build.
    #[test]
    #[cfg(unix)]
    fn a_torch_that_imports_and_then_fails_is_not_described() {
        let (root, interpreter) = plant_replying_interpreter(
            "torch-namespace",
            r#"{"ok":true,"error":"AttributeError: module 'torch' has no attribute '__version__'"}"#,
            InterpreterOrigin::PythonFlag,
        );
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "unknown");
        assert!(
            e.framework_notes
                .iter()
                .any(|note| note.starts_with("torch import failed: AttributeError")),
            "{:?}",
            e.framework_notes
        );
        assert!(
            !e.framework_notes
                .iter()
                .any(|note| note.contains("CPU-only")),
            "{:?}",
            e.framework_notes
        );
    }

    /// A named environment is the answer, torch or not: the llama.cpp probe,
    /// which leaves either a framework or a note of its own, does not run.
    #[test]
    #[cfg(unix)]
    fn a_named_environment_without_torch_is_not_replaced_by_llama_cpp() {
        let (root, interpreter) = plant_replying_interpreter(
            "named-no-torch",
            r#"{"ok":false,"error":"ModuleNotFoundError: No module named 'torch'"}"#,
            InterpreterOrigin::PythonFlag,
        );
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::Auto, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "unknown");
        assert_eq!(e.framework_source, "python-flag");
        assert!(
            !e.framework_notes
                .iter()
                .any(|note| note.contains("llama.cpp")),
            "{:?}",
            e.framework_notes
        );
    }

    /// A torch that gave its version and then failed further on, such as a
    /// raising `is_available()`, is still described: only one that could not
    /// say what it is goes unread.
    #[test]
    #[cfg(unix)]
    fn a_torch_that_answers_its_version_and_then_fails_is_still_described() {
        let (root, interpreter) = plant_replying_interpreter(
            "torch-raising",
            r#"{"ok":true,"version":"2.7.1+rocm6.4","hip":"6.4.43482","cuda":null,"error":"RuntimeError: HIP error: invalid device ordinal"}"#,
            InterpreterOrigin::PythonFlag,
        );
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(&root).ok();

        assert_eq!(e.framework, "pytorch");
        assert_eq!(e.framework_rocm_version, "hip=6.4.43482");
        assert!(
            e.framework_notes.iter().any(|note| note
                == "torch 2.7.1+rocm6.4 imported, then failed: RuntimeError: HIP error: invalid device ordinal"),
            "{:?}",
            e.framework_notes
        );
    }

    /// A HIP library replaced on disk after torch mapped it shows in the
    /// memory map as `<path> (deleted)`: the report names the path alone.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_probe_names_a_deleted_hip_library_by_its_path_alone() {
        assert!(
            which("python3"),
            "this test runs the probe script with the real python3"
        );
        let site = std::env::temp_dir()
            .join(format!(
                "rocm-core-examine-deleted-lib-{}",
                crate::test_support::unique_suffix()
            ))
            .join("site-packages");
        std::fs::create_dir_all(site.join("torch").join("lib")).unwrap();
        let hip = site.join("torch").join("lib").join("libamdhip64.so");
        std::fs::write(&hip, [0_u8; 4096]).unwrap();
        std::fs::write(
            site.join("torch").join("__init__.py"),
            "import mmap, os\n\
             __version__ = '2.7.1+rocm6.4'\n\
             class version:\n    hip = '6.4.43482'\n    cuda = None\n\
             class cuda:\n    held = []\n    @staticmethod\n    def is_available():\n        \
             path = os.path.join(os.path.dirname(__file__), 'lib', 'libamdhip64.so')\n        \
             f = open(path, 'rb')\n        \
             cuda.held.append(mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ))\n        \
             os.unlink(path)\n        \
             return True\n",
        )
        .unwrap();
        let interpreter = project_interpreter_running_python3_with(&site);

        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(site.parent().unwrap()).ok();

        assert_eq!(e.framework_hip_library, hip.display().to_string());
    }

    /// The probe script itself, run by a real Python against a stand-in
    /// `torch` whose `is_available()` maps a `libamdhip64` from inside its own
    /// package and then raises: the HIP library is still read, so check 8 sees
    /// a torch that brings its own HIP rather than one assumed to load the
    /// system's, and the error is kept.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_probe_reads_the_hip_library_of_a_torch_whose_is_available_raises() {
        assert!(
            which("python3"),
            "this test runs the probe script with the real python3"
        );
        let site = std::env::temp_dir()
            .join(format!(
                "rocm-core-examine-raising-torch-{}",
                crate::test_support::unique_suffix()
            ))
            .join("site-packages");
        std::fs::create_dir_all(site.join("torch").join("lib")).unwrap();
        let hip = site.join("torch").join("lib").join("libamdhip64.so");
        std::fs::write(&hip, [0_u8; 4096]).unwrap();
        // Maps the library the way loading it would, then fails as a HIP
        // runtime that cannot reach the GPU does.
        std::fs::write(
            site.join("torch").join("__init__.py"),
            "import mmap, os\n\
             __version__ = '2.7.1+rocm6.4'\n\
             class version:\n    hip = '6.4.43482'\n    cuda = None\n\
             class cuda:\n    held = []\n    @staticmethod\n    def is_available():\n        \
             f = open(os.path.join(os.path.dirname(__file__), 'lib', 'libamdhip64.so'), 'rb')\n        \
             cuda.held.append(mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ))\n        \
             raise RuntimeError('HIP error: invalid device ordinal')\n",
        )
        .unwrap();
        let interpreter = project_interpreter_running_python3_with(&site);

        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));
        std::fs::remove_dir_all(site.parent().unwrap()).ok();

        assert_eq!(e.framework, "pytorch", "{:?}", e.framework_notes);
        assert_eq!(e.framework_hip_library, hip.display().to_string());
        assert!(crate::hip_library_is_in_python_packages(
            &e.framework_hip_library
        ));
        assert!(
            e.framework_notes.iter().any(|note| note
                .ends_with("then failed: RuntimeError: HIP error: invalid device ordinal")),
            "{:?}",
            e.framework_notes
        );
    }
}

/// The one scripted `CommandCapture` the probe test modules below build theirs
/// from, so a change to how a capture is assembled is made once.
#[cfg(test)]
mod probe_fixtures {
    use super::{CommandCapture, CommandOutcome};

    pub(super) fn capture(
        argv: &[&str],
        outcome: CommandOutcome,
        stdout: &str,
        stderr: &str,
        detail: Option<&str>,
    ) -> CommandCapture {
        CommandCapture::from_run(
            argv.iter().map(|arg| (*arg).to_owned()).collect(),
            outcome,
            None,
            stdout.as_bytes().to_vec(),
            stderr.as_bytes().to_vec(),
            detail.map(str::to_owned),
        )
    }
}

/// The notes a torch probe or a llama.cpp version probe that printed nothing
/// gets, driven over scripted captures so every way a run can end is reachable
/// on every host (a real wait failure cannot be provoked, and the Windows job
/// has no Linux interpreter to start).
#[cfg(test)]
mod empty_probe_note_tests {
    use super::{
        CommandCapture, CommandOutcome, empty_probe_note, probe_fixtures, record_llama_cpp_probe,
        record_pytorch_probe,
    };
    use crate::examine::Examination;

    const NOT_STARTED: &str = "The torch probe interpreter could not be started.";
    const TIMED_OUT: &str = "The torch probe timed out.";
    const RUNTIME: &str =
        "The active managed runtime's interpreter returned nothing for the torch probe.";
    const NAMED: &str = "The named interpreter returned nothing for the torch probe; check that it is a Python interpreter.";
    const PATH: &str =
        "Could not import torch; if PyTorch is in a venv, activate it and re-run inside that venv.";

    fn capture(outcome: CommandOutcome, stderr: &str) -> CommandCapture {
        probe_fixtures::capture(&["python"], outcome, "", stderr, None)
    }

    #[test]
    fn a_probe_that_could_not_run_says_so_whatever_the_interpreter_came_from() {
        let not_started = [
            CommandOutcome::NotFound,
            CommandOutcome::SpawnFailed(std::io::ErrorKind::PermissionDenied),
            // A shim whose target is missing exits 127 itself; it has always read
            // as an interpreter that could not be started.
            CommandOutcome::Exited(127),
        ];
        let timed_out = [
            CommandOutcome::TimedOut,
            // A failure to wait is its own outcome but reads as a timeout here.
            CommandOutcome::WaitFailed,
            CommandOutcome::Exited(124),
        ];
        for source in ["managed-runtime", "path", "python-arg"] {
            for outcome in not_started {
                assert_eq!(
                    empty_probe_note(outcome, source),
                    NOT_STARTED,
                    "{outcome:?}"
                );
            }
            for outcome in timed_out {
                assert_eq!(empty_probe_note(outcome, source), TIMED_OUT, "{outcome:?}");
            }
        }
        assert_ne!(CommandOutcome::WaitFailed, CommandOutcome::TimedOut);
    }

    #[test]
    fn a_probe_that_ran_and_printed_nothing_is_described_by_where_its_interpreter_came_from() {
        for outcome in [
            CommandOutcome::Exited(0),
            CommandOutcome::Exited(1),
            CommandOutcome::Signaled(Some(9)),
        ] {
            assert_eq!(empty_probe_note(outcome, "managed-runtime"), RUNTIME);
            assert_eq!(empty_probe_note(outcome, "python-arg"), NAMED);
            assert_eq!(empty_probe_note(outcome, "path"), PATH);
        }
    }

    #[test]
    fn a_wait_failure_and_a_timeout_leave_the_same_notes_on_the_examination() {
        let notes = |outcome| {
            let mut e = Examination {
                framework_source: "managed-runtime".to_owned(),
                ..Examination::default()
            };
            record_pytorch_probe(&mut e, &capture(outcome, "boom\nlast words\n"));
            e.framework_notes
        };

        let timed_out = notes(CommandOutcome::TimedOut);
        assert_eq!(
            timed_out,
            vec![TIMED_OUT.to_owned(), "python stderr: last words".to_owned()]
        );
        assert_eq!(notes(CommandOutcome::WaitFailed), timed_out);
    }

    fn llama_capture(outcome: CommandOutcome, stdout: &str) -> CommandCapture {
        probe_fixtures::capture(&["llama-cli", "--version"], outcome, stdout, "", None)
    }

    #[test]
    fn a_llama_cpp_version_run_that_failed_and_printed_nothing_reports_its_rc_and_claims_nothing() {
        // A run that ran out of time is not here: it never had an rc, and it has
        // its own note (`a_llama_cpp_version_run_that_timed_out_and_printed_nothing_says_so`).
        for (outcome, rc) in [
            (CommandOutcome::Exited(2), 2),
            (CommandOutcome::Signaled(Some(9)), -1),
            (CommandOutcome::NotFound, 127),
            (
                CommandOutcome::SpawnFailed(std::io::ErrorKind::PermissionDenied),
                127,
            ),
        ] {
            let untouched = Examination::default();
            let mut e = Examination::default();
            record_llama_cpp_probe(&mut e, "llama-cli", &llama_capture(outcome, ""));
            assert_eq!(
                e.framework_notes,
                vec![format!("llama-cli --version exited rc={rc}")],
                "{outcome:?}"
            );
            assert_eq!(e.framework, untouched.framework, "{outcome:?}");
            assert_eq!(
                e.framework_source, untouched.framework_source,
                "{outcome:?}"
            );
        }
    }

    #[test]
    fn a_llama_cpp_version_run_that_failed_but_printed_something_still_answers() {
        let mut e = Examination::default();
        record_llama_cpp_probe(
            &mut e,
            "llama-cli",
            &llama_capture(CommandOutcome::Exited(1), "version: 4000 (HIP)\n"),
        );
        assert_eq!(e.framework, "llama-cpp");
        assert_eq!(e.framework_source, "path");
        assert_eq!(e.framework_version, "version: 4000 (HIP)");
        assert_eq!(e.framework_rocm_version, "GGML_HIP=ON");
        assert!(e.framework_notes.is_empty(), "{:?}", e.framework_notes);
    }
}

/// What the torch and llama.cpp probes make of a run that was cut short: one that
/// timed out after printing something, and one that exited `0` with output a
/// descendant was still writing. Scripted captures reach every host and every
/// ending, as in `empty_probe_note_tests`; the last test runs a real stand-in
/// interpreter through the real executor.
#[cfg(test)]
mod cut_short_probe_tests {
    use super::{
        CommandCapture, CommandOutcome, probe_fixtures, record_llama_cpp_probe,
        record_pytorch_probe,
    };
    use crate::examine::Examination;

    const WHOLE_JSON: &str =
        r#"{"ok": true, "version": "2.5.0", "hip": "6.4.0", "arch_list": ["gfx1100"]}"#;
    const STILL_ARRIVING: &str = "output was still arriving when the drain grace ended";

    fn capture(outcome: CommandOutcome, stdout: &str, detail: Option<&str>) -> CommandCapture {
        probe_fixtures::capture(&["probe"], outcome, stdout, "", detail)
    }

    fn torch(capture: &CommandCapture) -> Examination {
        let mut e = Examination {
            framework_source: "path".to_owned(),
            ..Examination::default()
        };
        record_pytorch_probe(&mut e, capture);
        e
    }

    fn llama(capture: &CommandCapture) -> Examination {
        let mut e = Examination::default();
        record_llama_cpp_probe(&mut e, "llama-cli", capture);
        e
    }

    const TORCH_TIMED_OUT: &str = "The torch probe timed out; its output may be incomplete.";

    #[test]
    fn a_torch_probe_that_timed_out_after_a_partial_answer_says_so_and_not_non_json() {
        for outcome in [CommandOutcome::TimedOut, CommandOutcome::WaitFailed] {
            let e = torch(&capture(outcome, r#"{"ok": tr"#, None));
            assert_eq!(e.framework_notes, [TORCH_TIMED_OUT], "{outcome:?}");
            assert_eq!(e.framework, "unknown", "{outcome:?}");
        }
    }

    #[test]
    fn a_torch_probe_that_timed_out_after_a_whole_answer_is_described_with_the_note() {
        let e = torch(&capture(CommandOutcome::TimedOut, WHOLE_JSON, None));
        assert_eq!(e.framework, "pytorch");
        assert_eq!(e.framework_version, "2.5.0");
        assert!(
            e.framework_notes.iter().any(|n| n == TORCH_TIMED_OUT),
            "{:?}",
            e.framework_notes
        );
    }

    #[test]
    fn a_torch_probe_that_exited_zero_with_output_still_arriving_notes_the_shortfall() {
        let whole = torch(&capture(
            CommandOutcome::Exited(0),
            WHOLE_JSON,
            Some(STILL_ARRIVING),
        ));
        assert_eq!(whole.framework, "pytorch");
        assert_eq!(
            whole.framework_notes,
            [format!(
                "The torch probe output may be incomplete ({STILL_ARRIVING})."
            )]
        );

        let partial = torch(&capture(
            CommandOutcome::Exited(0),
            r#"{"ok": tr"#,
            Some(STILL_ARRIVING),
        ));
        assert_eq!(partial.framework_notes, whole.framework_notes);
    }

    #[test]
    fn a_torch_probe_that_exited_zero_with_a_whole_answer_has_no_note() {
        let e = torch(&capture(CommandOutcome::Exited(0), WHOLE_JSON, None));
        assert_eq!(e.framework, "pytorch");
        assert!(e.framework_notes.is_empty(), "{:?}", e.framework_notes);
    }

    #[test]
    fn a_torch_probe_that_exited_non_zero_with_unreadable_output_is_still_non_json() {
        // Only a run cut short is excused from the non-JSON note: one that
        // failed on its own printed text, and the text is the finding.
        let e = torch(&capture(CommandOutcome::Exited(1), "Traceback", None));
        assert_eq!(
            e.framework_notes,
            ["torch probe returned non-JSON: Traceback"]
        );
    }

    #[test]
    fn a_llama_cpp_version_run_that_timed_out_and_printed_nothing_says_so() {
        for outcome in [CommandOutcome::TimedOut, CommandOutcome::WaitFailed] {
            let e = llama(&capture(outcome, "", None));
            assert_eq!(
                e.framework_notes,
                ["llama-cli --version timed out"],
                "{outcome:?}"
            );
            assert_eq!(e.framework, "unknown", "{outcome:?}");
        }
    }

    #[test]
    fn a_llama_cpp_version_run_that_timed_out_after_printing_answers_with_a_note() {
        let e = llama(&capture(
            CommandOutcome::TimedOut,
            "version: 4000 (HIP)\n",
            None,
        ));
        assert_eq!(e.framework, "llama-cpp");
        assert_eq!(e.framework_version, "version: 4000 (HIP)");
        assert_eq!(
            e.framework_notes,
            ["llama-cli --version timed out; its output may be incomplete."]
        );
    }

    #[test]
    fn a_llama_cpp_version_run_that_exited_zero_with_output_still_arriving_notes_the_shortfall() {
        let e = llama(&capture(
            CommandOutcome::Exited(0),
            "version: 4000 (HIP)\n",
            Some(STILL_ARRIVING),
        ));
        assert_eq!(e.framework, "llama-cpp");
        assert_eq!(
            e.framework_notes,
            [format!(
                "llama-cli --version output may be incomplete ({STILL_ARRIVING})."
            )]
        );
    }

    #[test]
    fn a_llama_cpp_version_run_that_exited_zero_whole_has_no_note() {
        let e = llama(&capture(
            CommandOutcome::Exited(0),
            "version: 4000 (HIP)\n",
            None,
        ));
        assert!(e.framework_notes.is_empty(), "{:?}", e.framework_notes);
    }

    #[test]
    #[cfg(unix)]
    fn an_interpreter_that_exits_zero_and_leaves_a_writer_is_described_and_the_note_says_so() {
        use super::{FrameworkInterpreter, FrameworkProbe, InterpreterOrigin, probe_framework};
        use crate::fake_executable::write_fake_executable;

        let dir = tempfile::tempdir().expect("temp dir");
        let python = dir.path().join("python");
        write_fake_executable(
            &python,
            format!("#!/bin/sh\nprintf '%s' '{WHOLE_JSON}'\n(sleep 2; echo late) &\nexit 0\n"),
        )
        .expect("plant interpreter");
        let interpreter = FrameworkInterpreter {
            python,
            library_paths: Vec::new(),
            origin: InterpreterOrigin::PythonFlag,
        };
        let mut e = Examination::default();
        probe_framework(&mut e, FrameworkProbe::PyTorch, Some(&interpreter));

        assert_eq!(e.framework, "pytorch");
        assert!(
            e.framework_notes
                .iter()
                .any(|n| n.starts_with("The torch probe output may be incomplete")),
            "{:?}",
            e.framework_notes
        );
    }
}
