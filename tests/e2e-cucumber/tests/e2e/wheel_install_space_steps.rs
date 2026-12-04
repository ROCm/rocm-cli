// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `sdk_install_disk_space.feature`: what a wheel `rocm install sdk`
//! tells the user about free space, before `uv` runs and when the disk fills up
//! while it does (ROCMAI-686).
//!
//! Black-box and offline. The install resolves against the canonical release pip
//! index fixture `therock_steps.rs` serves; the interpreter is `fake-python`
//! (named through `ROCM_CLI_PYTHON`, reporting the `cp312` wheel tag the layout
//! needs), and `uv` is `fake-uv` (named through `ROCM_CLI_UV_BINARY`), which
//! plants that interpreter as the new environment's Python and then fails
//! `uv pip install` the way each scenario asks. Nothing is downloaded and no
//! runtime is ever installed. The low-space warning reads its free space from
//! the `rocm/e2e-test-hooks` override `ROCM_E2E_WHEEL_INSTALL_FREE_SPACE_BYTES`
//! in `apps/rocm/src/therock/process.rs`, so no real drive is filled, and the
//! GPU from the same build's simulated host root (`ROCM_CLI_TEST_HOST_ROOT`).
//!
//! Linux only: on Windows the install's Python probes run a script file, which
//! `fake-python` does not answer, and `fake-uv` plants the Linux venv layout.

use std::path::{Path, PathBuf};

use cucumber::{given, then, when};

use super::therock_steps::{CURRENT_ROCM_VERSION, UV_INVOCATION_LOG};
use crate::E2eWorld;

/// Free space the low-space scenario reports: 1 GiB, below the wheel install's
/// 8 GiB floor (`WHEEL_INSTALL_FLOOR_BYTES` in `crates/rocm-core/src/disk_space.rs`).
const LOW_FREE_SPACE_BYTES: &str = "1073741824";
/// Free space the quiet scenario reports: 1 TiB, far above the floor, so the
/// result does not depend on the drive running the suite.
const AMPLE_FREE_SPACE_BYTES: &str = "1099511627776";
/// What a real `uv` prints when a write hits a full Linux disk.
const UV_ENOSPC_STDERR: &str = "error: Failed to install: torch-2.9.1-cp312-cp312-linux_x86_64.whl\n  Caused by: failed to write to file `torch/lib/libtorch_hip.so`: No space left on device (os error 28)";
/// A `uv` failure that has nothing to do with disk space.
const UV_OTHER_STDERR: &str =
    "error: Failed to fetch: `https://example.invalid/torch.whl`\n  Caused by: connection reset";

fn root(world: &E2eWorld) -> &Path {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
}

fn runtimes_dir(world: &E2eWorld) -> PathBuf {
    root(world).join("data").join("runtimes")
}

/// The runtime's folder, read off the install's own `Creating Python environment
/// at <path>.` line: the exact path a message about it has to name, rather than
/// a parent folder that would also match a prefix check.
fn announced_install_root(world: &E2eWorld) -> String {
    let output = combined_output(world);
    let root = output
        .lines()
        .find_map(|line| {
            line.strip_prefix("Creating Python environment at ")
                .and_then(|rest| rest.strip_suffix('.'))
        })
        .unwrap_or_else(|| panic!("no environment-creation line:\n{output}"))
        .to_owned();
    let wheel_dir = runtimes_dir(world).join("wheel");
    assert!(
        Path::new(&root).parent() == Some(wheel_dir.as_path()),
        "the install root {root} is not a runtime folder under {}:\n{output}",
        wheel_dir.display()
    );
    root
}

fn stderr(world: &E2eWorld) -> &str {
    world
        .cli_stderr
        .as_deref()
        .expect("no CLI stderr captured - did the When step run?")
}

fn combined_output(world: &E2eWorld) -> String {
    format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    )
}

/// The `uv` invocations the stand-in logged, one per line.
fn uv_runs(world: &E2eWorld) -> Vec<String> {
    std::fs::read_to_string(root(world).join(UV_INVOCATION_LOG))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

#[given("a host whose Python and uv can carry a wheel SDK install up to the package download")]
async fn host_with_stand_in_python_and_uv(world: &mut E2eWorld) {
    let scenario_root = root(world).to_path_buf();
    // The install refuses unless the host's GPU is the requested target, so the
    // GPU comes from a simulated host root whose KFD topology reports one gfx1200
    // (`gfx_target_version` 120000) rather than from the machine running the suite.
    let host_root = scenario_root.join("host-root");
    let gpu_node = host_root.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&gpu_node).expect("failed to create the planted KFD node");
    std::fs::write(
        gpu_node.join("properties"),
        "simd_count 64\ngfx_target_version 120000\n",
    )
    .expect("failed to plant the KFD node properties");
    let python = scenario_root.join("stand-in-python").join("python3");
    crate::install_fixture_binary("fake-python", &python);
    let uv = scenario_root
        .join("stand-in-uv")
        .join(e2e_cucumber::fixture_binary::fixture_target_name("uv"));
    crate::install_fixture_binary("fake-uv", &uv);
    world.command_env.extend([
        ("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()),
        ("ROCM_CLI_PYTHON", python.clone().into_os_string()),
        ("FAKE_PYTHON_WHEEL_TAG", "cp312".into()),
        ("ROCM_CLI_UV_BINARY", uv.into_os_string()),
        // uv's cache inside the scenario, so it is on the runtime's mount and
        // the warning and the full-disk error have one target, not the shared
        // cache the harness may name on another drive.
        (
            "ROCM_CLI_UV_CACHE_DIR",
            scenario_root.join("uv-cache").into_os_string(),
        ),
        ("FAKE_UV_VENV_PYTHON", python.into_os_string()),
        (
            "FAKE_UV_LOG",
            scenario_root.join(UV_INVOCATION_LOG).into_os_string(),
        ),
    ]);
}

#[given("the drive for the SDK install has less free space than the wheel install's floor")]
async fn install_drive_below_floor(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_WHEEL_INSTALL_FREE_SPACE_BYTES",
        LOW_FREE_SPACE_BYTES.into(),
    ));
}

#[given("the drive for the SDK install has plenty of free space")]
async fn install_drive_ample(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_WHEEL_INSTALL_FREE_SPACE_BYTES",
        AMPLE_FREE_SPACE_BYTES.into(),
    ));
}

#[given("the package download fails for a reason other than disk space")]
async fn package_download_fails_otherwise(world: &mut E2eWorld) {
    world.command_env.extend([
        ("FAKE_UV_PIP_INSTALL_STDERR", UV_OTHER_STDERR.into()),
        ("FAKE_UV_PIP_INSTALL_EXIT_CODE", "2".into()),
    ]);
}

#[given("the disk fills up while the packages are installed")]
async fn disk_fills_during_install(world: &mut E2eWorld) {
    world.command_env.extend([
        ("FAKE_UV_PIP_INSTALL_STDERR", UV_ENOSPC_STDERR.into()),
        ("FAKE_UV_PIP_INSTALL_EXIT_CODE", "2".into()),
    ]);
}

#[when("the user installs a wheel SDK for arch gfx1200")]
async fn user_installs_wheel_sdk(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--format",
            "wheel",
            "--family",
            "gfx1200",
            "--version",
            CURRENT_ROCM_VERSION,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The install reached `uv pip install` once: the warning did not stop it, and
/// the failure the scenario injected is the one that ended it.
fn assert_install_ran_uv_pip_install(world: &E2eWorld) {
    let output = combined_output(world);
    let runs = uv_runs(world);
    assert!(
        runs.iter().any(|run| run.starts_with("venv ")),
        "the install never created its environment with uv, so it stopped before \
         the step under test (uv runs: {runs:?}):\n{output}"
    );
    assert_eq!(
        runs.iter()
            .filter(|run| run.starts_with("pip install "))
            .count(),
        1,
        "the install should run `uv pip install` exactly once (uv runs: {runs:?}):\n{output}"
    );
}

#[then(
    "the user is warned that the drive may be too small, naming the runtime's folder and both sizes"
)]
async fn assert_low_space_warning(world: &mut E2eWorld) {
    let output = combined_output(world);
    // Without the hook the install sees the real drive, which usually has room.
    let warnings: Vec<&str> = output
        .lines()
        .filter(|line| line.starts_with("Warning: only "))
        .collect();
    assert!(
        warnings.len() <= 1,
        "uv's cache is on the runtime's mount, so one warning is expected:\n{output}"
    );
    let warning = warnings.first().copied().unwrap_or_else(|| {
        panic!(
            "no low-space warning; if the drive running the suite has room, the binary \
                 under test was probably built without the `rocm/e2e-test-hooks` feature, \
                 which `cargo xtask e2e` enables:\n{output}"
        )
    });
    let root = announced_install_root(world);
    for needle in [
        format!("only 1.0 GiB is free on the filesystem holding {root} (the runtime's folder)"),
        "below the 8.0 GiB this install checks for".to_owned(),
        "not a measurement".to_owned(),
        "The install will continue".to_owned(),
    ] {
        assert!(
            warning.contains(needle.as_str()),
            "the warning does not contain {needle:?}:\n{warning}"
        );
    }
    // Shown before the environment is created, so before anything is written.
    let warned_at = output.find(warning).expect("warning is in the output");
    let creating_at = output
        .find("Creating Python environment at ")
        .unwrap_or_else(|| panic!("no environment-creation line:\n{output}"));
    assert!(
        warned_at < creating_at,
        "the warning came after the environment was created:\n{output}"
    );
}

#[then("the install still goes on to download the packages")]
async fn assert_install_went_on(world: &mut E2eWorld) {
    assert_install_ran_uv_pip_install(world);
}

#[then("the user is not warned about free space")]
async fn assert_no_low_space_warning(world: &mut E2eWorld) {
    let output = combined_output(world);
    assert!(
        !output.contains("Warning: only "),
        "a drive with plenty of room was warned about:\n{output}"
    );
}

#[then("the install fails with uv's exit status and not as a full disk")]
async fn assert_other_failure_keeps_exit_status(world: &mut E2eWorld) {
    assert_install_ran_uv_pip_install(world);
    let output = combined_output(world);
    assert_ne!(world.cli_rc, Some(0), "the install succeeded:\n{output}");
    let err = stderr(world);
    assert!(
        err.contains("uv exited with status"),
        "the failure does not report uv's exit status:\n{err}"
    );
    assert!(
        !err.contains("ran out of disk space"),
        "a failure that is not a full disk was reported as one:\n{err}"
    );
}

#[then("the install fails saying the disk ran out of space in the runtime's folder")]
async fn assert_full_disk_error(world: &mut E2eWorld) {
    assert_install_ran_uv_pip_install(world);
    let output = combined_output(world);
    assert_ne!(world.cli_rc, Some(0), "the install succeeded:\n{output}");
    let err = stderr(world);
    let error = err
        .split_once("Error: ")
        .map(|(_, error)| error)
        .unwrap_or_else(|| panic!("no `Error:` in stderr:\n{err}"));
    let root = announced_install_root(world);
    for needle in [
        "install TheRock SDK, torch stack, and resolved dependencies failed",
        "Free up space on that filesystem",
    ] {
        assert!(
            error.contains(needle),
            "the error does not contain {needle:?}:\n{error}"
        );
    }
    // The runtime's folder, followed by its free space or, when that is unknown,
    // by the full stop: a message naming a parent folder matches neither.
    assert!(
        error.contains(&format!("ran out of disk space while writing to {root} ("))
            || error.contains(&format!("ran out of disk space while writing to {root}.")),
        "the error does not name the runtime's folder {root}:\n{error}"
    );
    assert!(
        !error.contains("uv exited with status"),
        "the full disk is still reported as a bare uv exit status:\n{error}"
    );
}

#[then("uv's own messages are shown")]
async fn assert_uv_stderr_echoed(world: &mut E2eWorld) {
    let err = stderr(world);
    assert!(
        err.contains("No space left on device (os error 28)"),
        "uv's captured stderr was not echoed:\n{err}"
    );
}

#[then("no SDK runtime is registered")]
async fn assert_no_runtime_registered(world: &mut E2eWorld) {
    // `runtime_registry_dir` in `apps/rocm/src/runtime_registry.rs`.
    let manifests = runtimes_dir(world).join("registry");
    let registered: Vec<_> = std::fs::read_dir(&manifests)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .collect()
        })
        .unwrap_or_default();
    assert!(
        registered.is_empty(),
        "a failed install registered runtimes: {registered:?}\n{}",
        combined_output(world)
    );
}
