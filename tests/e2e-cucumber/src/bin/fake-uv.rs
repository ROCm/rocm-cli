// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! A stand-in for `uv`, for the scenarios that must run it deterministically and offline
//! (the ComfyUI dependency install, the managed Python).
//!
//! `rocm comfyui install` shells out to `uv` to resolve ComfyUI's Python
//! dependencies. A scenario that has to be deterministic and offline plants
//! this instead and controls its outcome through two env vars:
//!
//! `FAKE_UV_STDOUT` — a line to print to stdout before exiting (unset: none).
//! `FAKE_UV_EXIT_CODE` — the exit code to return (unset: `0`).
//! `FAKE_UV_LOG` — a file to append one line per invocation to, holding the
//! arguments it was given (unset: nothing is written). A scenario that must
//! show `uv` was never run asserts the file does not exist.
//!
//! `FAKE_UV_DRAIN_STDIN` — when set, read standard input to its end before
//! answering (unset: stdin is left alone). The CLI writes the requirements to
//! `uv pip compile -` on stdin before it reads anything back, so a stand-in that
//! answers and exits without reading can make that write fail on a closed pipe,
//! depending on timing. Unset by default because a scenario that never pipes
//! anything in may leave stdin attached to something that never ends.
//!
//! `FAKE_UV_INSTALLS_PYTHON` — when set, `uv python install <version>` lays an
//! interpreter folder down the way the real one does, under the directory the
//! variable `fake_uv_python::INSTALL_DIR_ENV` names (`UV_PYTHON_INSTALL_DIR`)
//! holds when that is set and under `<home>/.local/share/uv/python` (uv's own
//! default on Linux) when it is not, so a scenario can tell where the CLI had it go.
//! Unset: no folder is made.
//!
//! `FAKE_UV_VENV_PYTHON` — a file to copy in as the new environment's
//! interpreter (`<env>/bin/python`) when called as `uv venv`, `<env>` being its
//! last argument that is not a flag (unset: `uv venv` creates nothing). The
//! wheel SDK install checks that interpreter exists before it runs
//! `uv pip install`. Linux layout only: the scenarios that set it are
//! Linux-only.
//!
//! `FAKE_UV_PIP_INSTALL_STDERR` and `FAKE_UV_PIP_INSTALL_EXIT_CODE` — text to
//! write to stderr and the exit code to return, for `uv pip install` alone
//! (unset: none, and the `FAKE_UV_EXIT_CODE` rule). They let the install's
//! earlier `uv venv` succeed while its package install fails, as a full disk
//! would make it.
//!
//! A Rust binary rather than a shell script so the scenarios run on Windows
//! too.

use e2e_cucumber::fake_uv_python::{INSTALL_DIR_ENV, default_install_dir, interpreter_path};

fn main() {
    if std::env::var_os("FAKE_UV_DRAIN_STDIN").is_some() {
        use std::io::Read as _;
        let mut sink = Vec::new();
        let _ = std::io::stdin().read_to_end(&mut sink);
    }
    if let Some(log) = std::env::var_os("FAKE_UV_LOG").map(std::path::PathBuf::from) {
        use std::io::Write as _;
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
            .unwrap_or_else(|e| panic!("failed to open FAKE_UV_LOG {}: {e}", log.display()));
        writeln!(file, "{}", args.join(" "))
            .unwrap_or_else(|e| panic!("failed to write FAKE_UV_LOG {}: {e}", log.display()));
    }
    if std::env::var_os("FAKE_UV_INSTALLS_PYTHON").is_some() {
        install_python();
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let (Some("venv"), Some(env_root), Some(python)) = (
        args.first().map(String::as_str),
        args.iter().skip(1).rfind(|arg| !arg.starts_with('-')),
        std::env::var_os("FAKE_UV_VENV_PYTHON"),
    ) {
        let bin = std::path::Path::new(env_root).join("bin");
        std::fs::create_dir_all(&bin)
            .unwrap_or_else(|e| panic!("failed to create {}: {e}", bin.display()));
        std::fs::copy(&python, bin.join("python"))
            .unwrap_or_else(|e| panic!("failed to plant the environment's python: {e}"));
    }
    if args.first().map(String::as_str) == Some("pip")
        && args.get(1).map(String::as_str) == Some("install")
    {
        if let Ok(text) = std::env::var("FAKE_UV_PIP_INSTALL_STDERR") {
            eprintln!("{text}");
        }
        if let Ok(value) = std::env::var("FAKE_UV_PIP_INSTALL_EXIT_CODE") {
            std::process::exit(value.parse().unwrap_or_else(|e| {
                panic!("FAKE_UV_PIP_INSTALL_EXIT_CODE={value:?} is not a valid exit code: {e}")
            }));
        }
    }
    if let Ok(line) = std::env::var("FAKE_UV_STDOUT") {
        println!("{line}");
    }
    let code: i32 = match std::env::var("FAKE_UV_EXIT_CODE") {
        Ok(value) => value.parse().unwrap_or_else(|e| {
            panic!("FAKE_UV_EXIT_CODE={value:?} is not a valid exit code: {e}")
        }),
        Err(_) => 0,
    };
    std::process::exit(code);
}

/// Do what `uv python install <version>` does on disk: put the interpreter folder
/// [`interpreter_path`] names under the install directory. Any other command is left alone.
fn install_python() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, subcommand, version, ..] = args.as_slice() else {
        return;
    };
    if command != "python" || subcommand != "install" {
        return;
    }
    let dir = std::env::var_os(INSTALL_DIR_ENV).map_or_else(
        || {
            let home = std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .unwrap_or_else(|| panic!("fake-uv: neither {INSTALL_DIR_ENV} nor HOME is set"));
            default_install_dir(std::path::Path::new(&home))
        },
        std::path::PathBuf::from,
    );
    let interpreter = interpreter_path(&dir, version);
    let bin = interpreter
        .parent()
        .unwrap_or_else(|| panic!("fake-uv: {} has no parent", interpreter.display()));
    std::fs::create_dir_all(bin)
        .unwrap_or_else(|e| panic!("fake-uv: failed to create {}: {e}", bin.display()));
    std::fs::write(&interpreter, "not a real interpreter\n")
        .unwrap_or_else(|e| panic!("fake-uv: failed to write the interpreter: {e}"));
}
