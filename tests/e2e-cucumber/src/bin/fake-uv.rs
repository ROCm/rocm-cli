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
//! `FAKE_UV_COMPILE_DOWNLOADS_PYTHON` — when set, `uv pip compile --python-version <v>`
//! lays an interpreter folder down the way the real one does when it finds no
//! interpreter for that version: it downloads one, unless `UV_PYTHON_DOWNLOADS` is
//! `never`. It does not look for an interpreter first: it always lays one down, so a
//! scenario sets it only on a host that has none. Where the folder goes is the same as
//! for `FAKE_UV_INSTALLS_PYTHON`.
//! Unset: a compile makes no folder.
//!
//! `FAKE_UV_UNTRUSTED_CERTIFICATE` — when set, `uv python install`, `uv pip
//! install` and `uv pip compile`, the commands that reach the network, print the
//! chain a real `uv` prints behind a proxy that re-signs HTTPS
//! (`invalid peer certificate: UnknownIssuer`) and exit 1, unless the environment
//! gives `uv` a way to trust that proxy: a non-empty `SSL_CERT_FILE`, or a true
//! `UV_SYSTEM_CERTS` or `UV_NATIVE_TLS`, as real `uv` accepts. The files and
//! stores those name are not read. Every other command behaves as without it.
//!
//! `FAKE_UV_EXIT_DELAY_MS` — milliseconds to wait after writing its output and before
//! exiting, so a scenario can look at a terminal while `uv` is still running (unset:
//! exit at once).
//!
//! A Rust binary rather than a shell script so the scenarios run on Windows
//! too.

use e2e_cucumber::fake_uv_python::{
    DOWNLOADS_ENV, INSTALL_DIR_ENV, default_install_dir, interpreter_path,
};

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
    if reaches_untrusted_certificate() {
        eprintln!(
            "error: Failed to fetch: `https://pypi.org/simple/rocm/`\n  \
             Caused by: error sending request for url (https://pypi.org/simple/rocm/)\n  \
             Caused by: client error (Connect)\n  \
             Caused by: invalid peer certificate: UnknownIssuer"
        );
        exit_after_delay(1);
    }
    if std::env::var_os("FAKE_UV_INSTALLS_PYTHON").is_some() {
        install_python();
    }
    if std::env::var_os("FAKE_UV_COMPILE_DOWNLOADS_PYTHON").is_some() {
        download_python_for_compile();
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
    exit_after_delay(code);
}

/// Exit with `code` once `FAKE_UV_EXIT_DELAY_MS` has passed.
fn exit_after_delay(code: i32) -> ! {
    if let Ok(value) = std::env::var("FAKE_UV_EXIT_DELAY_MS") {
        let millis: u64 = value.parse().unwrap_or_else(|e| {
            panic!("FAKE_UV_EXIT_DELAY_MS={value:?} is not a number of milliseconds: {e}")
        });
        std::thread::sleep(std::time::Duration::from_millis(millis));
    }
    std::process::exit(code);
}

/// Whether this run is one a real `uv` would fail on an untrusted certificate: the
/// scenario asked for it, the command makes a network request, and nothing in the
/// environment tells `uv` which certificates to trust.
fn reaches_untrusted_certificate() -> bool {
    let set = |name: &str| std::env::var(name).is_ok_and(|value| !value.is_empty());
    let truthy = |name: &str| {
        std::env::var(name)
            .is_ok_and(|value| ["true", "1", "yes"].contains(&value.to_lowercase().as_str()))
    };
    if !set("FAKE_UV_UNTRUSTED_CERTIFICATE")
        || set("SSL_CERT_FILE")
        || truthy("UV_SYSTEM_CERTS")
        || truthy("UV_NATIVE_TLS")
    {
        return false;
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    matches!(
        args.iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice(),
        ["python", "install", ..] | ["pip", "install" | "compile", ..]
    )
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
    lay_down_interpreter(version);
}

/// What `uv pip compile --python-version <v>` does when no interpreter for `<v>` is
/// installed: download one, unless it was told not to. Any other command is left alone.
fn download_python_for_compile() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, subcommand, ..] = args.as_slice() else {
        return;
    };
    if command != "pip" || subcommand != "compile" {
        return;
    }
    if std::env::var(DOWNLOADS_ENV).is_ok_and(|value| value == "never") {
        return;
    }
    let Some(version) = args
        .iter()
        .position(|arg| arg == "--python-version")
        .and_then(|index| args.get(index + 1))
    else {
        return;
    };
    lay_down_interpreter(version);
}

/// Put the interpreter folder [`interpreter_path`] names for `version` under the
/// install directory, as an installed or downloaded interpreter would be.
fn lay_down_interpreter(version: &str) {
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
