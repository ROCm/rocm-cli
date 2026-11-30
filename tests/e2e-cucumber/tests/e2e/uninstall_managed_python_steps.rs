// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for the `uninstall.feature` scenario about the Python interpreter ROCm
//! CLI has `uv` install (`uninstall-28`).
//!
//! Black-box against the real binary. A real `rocm install sdk` runs on a host
//! with no Python, against a `fake-uv` that lays an interpreter folder down where
//! the CLI tells it to, and the scenario then reads where that folder is. The
//! install stops at the next step, since the stand-in cannot supply a usable
//! interpreter. The uninstalls reuse the isolated environment of
//! [`uninstall_steps`](super::uninstall_steps), so the scenario's data folder is
//! inside its own home and nothing outside the scenario root is touched.

use std::path::{Path, PathBuf};

use cucumber::{given, then, when};

use crate::E2eWorld;
use crate::e2e::therock_steps::{CURRENT_ROCM_VERSION, RAW_ARCH, UV_INVOCATION_LOG};
use crate::e2e::uninstall_steps::{
    data_dir, home, output, root, run_command_in, run_uninstall, stderr,
};

/// The file `fake-uv` leaves in the interpreter folder it makes. The folder's own
/// name carries the Python version, so the scenario finds it by this.
const INTERPRETER_FILE: &str = "python";

/// Every interpreter `fake-uv` put under `folder`, however deep.
fn interpreters_under(folder: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![folder.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path
                .file_name()
                .is_some_and(|name| name == INTERPRETER_FILE)
                && path
                    .parent()
                    .and_then(Path::parent)
                    .and_then(Path::file_name)
                    .is_some_and(|name| name.to_string_lossy().starts_with("cpython-"))
            {
                found.push(path);
            }
        }
    }
    found
}

/// Where `uv` puts an interpreter when the CLI does not say, inside the
/// scenario's home. See `fake-uv`'s `install_python`.
fn uv_default_python_dir(world: &E2eWorld) -> PathBuf {
    home(world)
        .join(".local")
        .join("share")
        .join("uv")
        .join("python")
}

#[given("the recording uv puts an interpreter where the CLI tells it to")]
async fn recording_uv_installs_python(world: &mut E2eWorld) {
    // The empty-`PATH` host Given points the cache at a folder beside the scenario's
    // home, which an uninstall refuses as another user's home folder. Drop it so
    // every run here uses the cache folder `uninstall_steps` gives it inside home.
    world
        .command_env
        .retain(|(key, _)| *key != "ROCM_CLI_CACHE_DIR");
    world
        .command_env
        .push(("FAKE_UV_INSTALLS_PYTHON", "1".into()));
}

#[when("the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release")]
async fn install_wheel_sdk_on_a_host_without_python(world: &mut E2eWorld) {
    // Not `--dry-run`: the preview prepares no Python, which is what the install
    // scenarios in runtime_setup.feature pin.
    run_command_in(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            RAW_ARCH,
            "--version",
            CURRENT_ROCM_VERSION,
            "--yes",
        ],
        None,
    );
}

#[when("the user uninstalls keeping the data folder")]
async fn uninstall_keeping_data(world: &mut E2eWorld) {
    run_uninstall(world, &["--yes", "--keep-data"]);
}

#[then("uv was asked to install a managed Python")]
async fn uv_was_asked_to_install_python(world: &mut E2eWorld) {
    let log = std::fs::read_to_string(root(world).join(UV_INVOCATION_LOG)).unwrap_or_default();
    assert!(
        log.lines().any(|line| line.starts_with("python install ")),
        "the install never asked uv to install a Python, so there is nothing to place:\nuv log:\n{log}\nstdout:\n{}\nstderr:\n{}",
        output(world),
        stderr(world)
    );
}

#[then("the interpreter uv installed is inside the data folder and not in uv's own default folder")]
async fn interpreter_is_inside_the_data_folder(world: &mut E2eWorld) {
    let inside = interpreters_under(&data_dir(world));
    assert!(
        inside.len() == 1,
        "expected one interpreter under the data folder {}, found {inside:?}\nstdout:\n{}\nstderr:\n{}",
        data_dir(world).display(),
        output(world),
        stderr(world)
    );
    let default = interpreters_under(&uv_default_python_dir(world));
    assert!(
        default.is_empty(),
        "the interpreter went to uv's own default folder instead: {default:?}"
    );
}

#[then("the interpreter uv installed is still there")]
async fn interpreter_is_still_there(world: &mut E2eWorld) {
    let data = data_dir(world);
    assert!(
        interpreters_under(&data).len() == 1,
        "--keep-data did not keep the interpreter under {}:\n{}",
        data.display(),
        output(world)
    );
}

#[then("the interpreter uv installed is gone")]
async fn interpreter_is_gone(world: &mut E2eWorld) {
    let data = data_dir(world);
    let left = interpreters_under(&data);
    assert!(
        left.is_empty(),
        "the uninstall left the interpreter behind: {left:?}\n{}",
        output(world)
    );
}
