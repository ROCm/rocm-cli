// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `lemonade_installs.feature`: what the user is told about the
//! Lemonade copies ROCm CLI puts on disk (ROCMAI-825).
//!
//! Black-box throughout. The two Lemonade trees and the install record are
//! planted as plain files in the layout the engine writes, so no scenario
//! downloads anything; the refusal scenario reaches the engine's free-space
//! check through the `rocm/e2e-test-hooks` override instead of a full drive,
//! and the host-library refusal through the same build's library override.
//!
//! Also the steps of `runtime_setup.feature`'s runtime-33: a Lemonade backend
//! that could not be aligned to the active ROCm version is not tried again by
//! the next install. That one is not planted: it runs real installs on a GPU
//! lane, and only the ROCm version the alignment targets, and the engine's
//! release lookup that would otherwise skip it, come from an `e2e-test-hooks`
//! override.
//!
//! And the steps of lemonade-installs-14 to -20, what `rocm serve` shows and does
//! while Lemonade's backend installs, and the key its request carries (ROCMAI-788).
//! A stand-in `lemond` (`e2e_cucumber::fake_lemond_install`) plays a scripted event
//! stream, and the same build's hooks send the install to it, shorten the notice
//! period and the wait for a silent server, and end the process just after the
//! install finishes.

use std::path::PathBuf;
use std::time::Duration;

use cucumber::{given, then, when};
use e2e_cucumber::fake_lemond_install::{FakeLemond, Step, complete, failure, progress};

use crate::E2eWorld;

/// Registry key of the planted runtime. Production-shaped (slug, no `:`), so it
/// is also a valid registry file name on Windows.
const RUNTIME_KEY: &str = "release-tarball-gfx1151";
/// Payload planted in each tree, chosen so the two render as distinct sizes.
const DATA_FOLDER_TREE_BYTES: usize = 3 * 1024 * 1024;
const RUNTIME_TREE_BYTES: usize = 5 * 1024 * 1024;
/// Free space the refusal scenarios report for the install drive: 1 MiB, below
/// what any Lemonade install needs (its archive and extracted files), so the
/// engine refuses before fetching anything. Room for that but not for the
/// multi-gigabyte ROCm backend only warns, and is unit-tested.
const NEARLY_FULL_BYTES: &str = "1048576";

fn data_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
}

/// Where Lemonade installs when no ROCm runtime is active.
fn data_folder_tree(world: &E2eWorld) -> PathBuf {
    data_dir(world).join("engines").join("lemonade")
}

/// Where `rocm engines install lemonade` writes in this scenario: under the
/// planted runtime when exactly one runtime is registered (the engine takes the
/// sole ready runtime as its install root when none is active or default, see
/// `env_root_for_self_managed_engine` in `apps/rocm/src/engine_install_env.rs`),
/// and in the data folder's own tree when none is.
///
/// Asserting that "nothing was downloaded" against the data folder's tree while a
/// runtime is registered checks a directory the install never touches, so a
/// download into the runtime's tree would pass. The target is also read back from
/// the notice the install prints ([`assert_notice_names_target`]), so a rule that
/// drifted from the engine's fails there instead of silently checking the wrong
/// folder.
fn install_target(world: &E2eWorld) -> PathBuf {
    let registered = std::fs::read_dir(data_dir(world).join("runtimes").join("registry"))
        .map_or(0, |entries| entries.flatten().count());
    if registered == 1 {
        runtime_tree(world)
    } else {
        data_folder_tree(world)
    }
}

/// The install notice's first line names the folder the install writes into
/// (`Installing Lemonade <version> into <folder>`); it has to be the one
/// [`install_target`] says, or the assertions that follow look in the wrong place.
fn assert_notice_names_target(world: &E2eWorld, target: &std::path::Path, output: &str) {
    let expected = format!(" into {}", target.display());
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("Installing Lemonade ") && line.ends_with(&expected)),
        "the install notice does not name `{}` as where it writes, so the check that \
         nothing was downloaded there would look in the wrong folder (runtime tree: `{}`, \
         data folder tree: `{}`):\n{output}",
        target.display(),
        runtime_tree(world).display(),
        data_folder_tree(world).display()
    );
}

fn runtime_install_root(world: &E2eWorld) -> PathBuf {
    data_dir(world)
        .join("runtimes")
        .join("tarball")
        .join(RUNTIME_KEY)
}

/// Where Lemonade installs while the planted runtime is active.
fn runtime_tree(world: &E2eWorld) -> PathBuf {
    runtime_install_root(world).join("engines").join("lemonade")
}

/// Lemonade's install record, in the engine's own location.
fn install_record(world: &E2eWorld) -> PathBuf {
    data_folder_tree(world)
        .join("manifests")
        .join("runtime.json")
}

const fn lemond_name() -> &'static str {
    if cfg!(windows) {
        "lemond.exe"
    } else {
        "lemond"
    }
}

/// An extracted tree: the server binary plus a llama.cpp backend payload.
fn plant_lemonade_tree(tree: &std::path::Path, payload_bytes: usize) {
    let runtime_dir = tree.join("runtime");
    let backend = runtime_dir.join("bin").join("llamacpp").join("rocm-stable");
    std::fs::create_dir_all(&backend).expect("failed to create backend dir");
    std::fs::write(runtime_dir.join(lemond_name()), b"").expect("failed to write lemond");
    std::fs::write(backend.join("payload.bin"), vec![0_u8; payload_bytes])
        .expect("failed to write backend payload");
}

fn stdout(world: &E2eWorld) -> &str {
    world
        .cli_output
        .as_deref()
        .expect("no CLI output captured - did the When step run?")
}

fn combined_output(world: &E2eWorld) -> String {
    format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    )
}

#[given("the drive for a new Lemonade install cannot hold even Lemonade itself")]
async fn install_drive_nearly_full(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_LEMONADE_FREE_SPACE_BYTES",
        NEARLY_FULL_BYTES.into(),
    ));
}

#[when("the user installs the Lemonade engine")]
async fn user_installs_lemonade(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["engines", "install", "lemonade", "--yes"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user reinstalls the Lemonade engine")]
async fn user_reinstalls_lemonade(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &["engines", "install", "lemonade", "--reinstall", "--yes"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the Lemonade install is refused before anything is downloaded")]
async fn assert_lemonade_install_refused(world: &mut E2eWorld) {
    let output = combined_output(world);
    // Without the hook the engine sees the real drive and starts a real
    // multi-gigabyte install. Name that cause rather than a baffling mismatch.
    assert!(
        output.contains("Installing Lemonade"),
        "no install notice: the binary under test was probably built without the \
         `rocm/e2e-test-hooks` feature, which `cargo xtask e2e` enables:\n{output}"
    );
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the install must fail when the drive cannot hold it:\n{output}"
    );
    // The claim "Nothing was downloaded" is checked against the disk, in the
    // folder the install announces it writes into: no archive cache and no
    // extracted runtime.
    let tree = install_target(world);
    assert_notice_names_target(world, &tree, &output);
    assert!(
        !tree.join("downloads").exists(),
        "an archive was downloaded despite the refusal:\n{output}"
    );
    assert!(
        !tree.join("runtime").exists(),
        "a runtime was extracted despite the refusal:\n{output}"
    );
    assert!(
        !install_record(world).exists(),
        "a refused install must not record Lemonade as installed:\n{output}"
    );
}

/// An Ubuntu 20.04-like host, as the probe reads one: glibc 2.31, and no
/// `libssl.so.3` in the loader cache because it has only OpenSSL 1.1. Reported
/// through the `rocm/e2e-test-hooks` override, so the refusal is reached on a
/// host whose real glibc and OpenSSL are new.
const OLD_HOST_GLIBC: &str = "2.31";
const OLD_HOST_OPENSSL: &str = "missing";

#[given("this host's glibc is older than the pinned Lemonade server needs and it has no OpenSSL 3")]
async fn host_libraries_too_old(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_E2E_LEMONADE_HOST_GLIBC", OLD_HOST_GLIBC.into()));
    world
        .command_env
        .push(("ROCM_E2E_LEMONADE_HOST_OPENSSL", OLD_HOST_OPENSSL.into()));
}

/// The refusal names, for each library, the version needed and what the host
/// has (a version, or no `libssl.so.3`), says nothing was downloaded, and that
/// is true on disk.
#[then("the Lemonade install is refused for the host's libraries before anything is downloaded")]
async fn assert_lemonade_install_refused_for_host_libraries(world: &mut E2eWorld) {
    let output = combined_output(world);
    // Without the hook the engine sees this host's real libraries and starts a
    // real install. Name that cause rather than a baffling mismatch.
    assert!(
        output.contains("this host's libraries are too old for the Lemonade "),
        "no host-library refusal: the binary under test was probably built without \
         the `rocm/e2e-test-hooks` feature, which `cargo xtask e2e` enables:\n{output}"
    );
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the install must fail on a host too old for the pinned Lemonade server:\n{output}"
    );
    for expected in [
        format!("or newer (this host's libc.so.6 provides up to GLIBC_{OLD_HOST_GLIBC})"),
        "or newer (this host's loader cache has no libssl.so.3)".to_owned(),
        "it needs glibc ".to_owned(),
        "Nothing was downloaded.".to_owned(),
    ] {
        assert!(
            output.contains(&expected),
            "missing `{expected}`:\n{output}"
        );
    }
    // This refusal comes before the install notice is printed, and no runtime is
    // planted in this scenario, so the install's target is the data folder's tree.
    let tree = data_folder_tree(world);
    assert!(
        !tree.join("downloads").exists(),
        "an archive was downloaded despite the refusal:\n{output}"
    );
    assert!(
        !tree.join("runtime").exists(),
        "a runtime was extracted despite the refusal:\n{output}"
    );
    assert!(
        !install_record(world).exists(),
        "a refused install must not record Lemonade as installed:\n{output}"
    );
}

#[given("the user has turned off the Lemonade host-library check")]
async fn host_library_check_turned_off(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK", "1".into()));
}

/// The warning names the shortfall and the variable that let the install past
/// it; the next Then shows the install really went on (to the space check).
#[then("the user is warned that the host's libraries are too old and the install went ahead")]
async fn assert_host_library_warning(world: &mut E2eWorld) {
    let output = combined_output(world);
    assert!(
        output.contains("warning: this host's libraries are too old for the Lemonade "),
        "no host-library warning: the binary under test was probably built without \
         the `rocm/e2e-test-hooks` feature, which `cargo xtask e2e` enables:\n{output}"
    );
    for expected in [
        format!("or newer (this host's libc.so.6 provides up to GLIBC_{OLD_HOST_GLIBC})"),
        "going ahead because ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK is set.".to_owned(),
    ] {
        assert!(
            output.contains(&expected),
            "missing `{expected}`:\n{output}"
        );
    }
    assert!(
        !output.contains("to skip this check."),
        "the install was refused for the host's libraries despite the opt-out:\n{output}"
    );
}

/// The Lemonade version this build pins, read black-box from the refusal the
/// old-host hooks produce on an empty data folder (lemonade-installs-07 shows
/// that run changes nothing): "... too old for the Lemonade <version> server".
///
/// A run consumes the scenario's environment, so the old-host hooks the Given
/// before this one set are put back for the When.
fn pinned_lemonade_version(world: &mut E2eWorld) -> String {
    let scenario_env = world.command_env.clone();
    let (stdout, stderr, _) =
        crate::run_rocm_with_scenario_env(world, &["engines", "install", "lemonade", "--yes"]);
    world.command_env = scenario_env;
    let output = format!("{stdout}\n{stderr}");
    output
        .split("too old for the Lemonade ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| {
            panic!(
                "no host-library refusal to read the pinned version from; the binary under \
                 test was probably built without the `rocm/e2e-test-hooks` feature:\n{output}"
            )
        })
        .to_owned()
}

/// What the planted tree holds, file by file, so the Then can show it was left
/// exactly as it was.
pub(crate) fn tree_files(root: &std::path::Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("failed to list the planted tree") {
            let path = entry.expect("failed to read a tree entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("failed to read a tree file");
                files.push((path, bytes));
            }
        }
    }
    files.sort();
    files
}

#[given("the pinned Lemonade is already installed in the data folder")]
async fn plant_pinned_lemonade_install(world: &mut E2eWorld) {
    let version = pinned_lemonade_version(world);
    let tree = data_folder_tree(world);
    plant_lemonade_tree(&tree, DATA_FOLDER_TREE_BYTES);
    // The marker `prepare_embeddable` writes after a complete extraction.
    std::fs::write(tree.join("runtime").join("runtime-version.txt"), &version)
        .expect("failed to write the runtime version marker");
    world.planted_tree_snapshot = Some(tree_files(&tree));
}

/// Grows the planted tree past the refusal threshold (`MIN_INSTALL_BYTES` plus
/// its margin, about 48 MiB), so a
/// reinstall that counted the old tree's space as free would pass it with the
/// 1 MiB the drive reports. The new tree is extracted beside the old one, so
/// that space is not free for the extraction: the reinstall must be refused.
#[given("the installed Lemonade is larger than the free space an install needs")]
async fn grow_planted_lemonade_install(world: &mut E2eWorld) {
    let tree = data_folder_tree(world);
    let backend = tree
        .join("runtime")
        .join("bin")
        .join("llamacpp")
        .join("rocm-stable");
    std::fs::write(backend.join("payload.bin"), vec![0_u8; 64 * 1024 * 1024])
        .expect("failed to grow the backend payload");
    world.planted_tree_snapshot = Some(tree_files(&tree));
}

#[then("the Lemonade reinstall is refused and the installed copy is left as it is")]
async fn assert_reinstall_refused_and_installed_copy_kept(world: &mut E2eWorld) {
    let output = combined_output(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the reinstall must fail when the drive cannot hold the new copy beside the old:\n{output}"
    );
    assert!(
        output.contains("Installing Lemonade"),
        "no install notice: the binary under test was probably built without the \
         `rocm/e2e-test-hooks` feature, which `cargo xtask e2e` enables:\n{output}"
    );
    assert!(
        output.contains("not enough free disk space to install Lemonade:"),
        "missing the space refusal:\n{output}"
    );
    let tree = data_folder_tree(world);
    let before = world
        .planted_tree_snapshot
        .as_ref()
        .expect("no planted tree snapshot - did the Given run?");
    assert!(
        &tree_files(&tree) == before,
        "the installed tree changed despite the refusal:\n{output}"
    );
    assert!(
        !tree.join("runtime.staging").exists() && !tree.join("runtime.previous").exists(),
        "a refused reinstall left scratch folders beside the runtime:\n{output}"
    );
}

#[then(
    "the Lemonade install is refused for the host's libraries and the installed copy is left as it is"
)]
async fn assert_refused_and_installed_copy_kept(world: &mut E2eWorld) {
    let output = combined_output(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "the install must fail on a host too old for the pinned Lemonade server:\n{output}"
    );
    let tree = data_folder_tree(world);
    let runtime_dir = tree.join("runtime");
    let expected = format!(
        "already installed in {} stays as it is",
        runtime_dir.display()
    );
    for expected in [
        format!("or newer (this host's libc.so.6 provides up to GLIBC_{OLD_HOST_GLIBC})"),
        "Nothing was changed: the Lemonade ".to_owned(),
        expected,
    ] {
        assert!(
            output.contains(&expected),
            "missing `{expected}`:\n{output}"
        );
    }
    assert!(
        !output.contains("Nothing was downloaded."),
        "the refusal describes a download the re-run would never have made:\n{output}"
    );
    // "Nothing was changed" is checked against the disk.
    let before = world
        .planted_tree_snapshot
        .as_ref()
        .expect("no planted tree snapshot - did the Given run?");
    assert!(
        &tree_files(&tree) == before,
        "the installed tree changed despite the refusal:\n{output}"
    );
}

#[then("the user is told what the Lemonade install needs and where it would go")]
async fn assert_lemonade_install_notice(world: &mut E2eWorld) {
    let output = combined_output(world);
    let tree = data_folder_tree(world);
    for expected in [
        format!("into {}", tree.display()),
        "a download of up to about".to_owned(),
        "of disk space (1.0 MiB free on that drive)".to_owned(),
        "not enough free disk space to install Lemonade:".to_owned(),
        "Nothing was downloaded.".to_owned(),
    ] {
        assert!(
            output.contains(&expected),
            "missing `{expected}`:\n{output}"
        );
    }
}

/// Register the planted runtime: a removable install ROCm CLI made itself
/// (registry entry plus the in-tree copy `runtimes uninstall` checks before
/// deleting the folder), or, with `read_only`, an external one that uninstall
/// only unregisters.
fn plant_runtime(world: &E2eWorld, read_only: bool) {
    plant_runtime_as(world, read_only, "tarball");
}

/// [`plant_runtime`] with the registry entry's `format` given: a wheel install
/// is recorded as `wheel`, not `tarball`.
fn plant_runtime_as(world: &E2eWorld, read_only: bool, format: &str) {
    let install_root = runtime_install_root(world);
    std::fs::create_dir_all(&install_root).expect("failed to create runtime root");
    std::fs::write(install_root.join("payload.txt"), "payload")
        .expect("failed to write runtime payload");
    let manifest = serde_json::to_string_pretty(&serde_json::json!({
        "runtime_key": RUNTIME_KEY,
        "runtime_id": "therock-release:gfx1151",
        "channel": "release",
        "format": format,
        "family": "gfx1151",
        "family_source": "manual",
        "version": "1.0.0",
        "install_root": install_root,
        "selected_artifact_url": if format == "tarball" {
            format!("https://example.invalid/{RUNTIME_KEY}.tar.gz")
        } else {
            "https://example.invalid/rocm".to_owned()
        },
        "read_only": read_only,
        "installed_at_unix_ms": 1_700_000_000_000u64,
    }))
    .expect("failed to serialize runtime manifest");
    let registry = data_dir(world).join("runtimes").join("registry");
    std::fs::create_dir_all(&registry).expect("failed to create registry");
    std::fs::write(registry.join(format!("{RUNTIME_KEY}.json")), &manifest)
        .expect("failed to write registry entry");
    if !read_only {
        std::fs::write(install_root.join(".rocm-cli-runtime.json"), &manifest)
            .expect("failed to write in-tree manifest");
    }
}

/// Write Lemonade's install record naming `runtime_dir`, whether or not
/// anything is there.
fn record_install_at(world: &E2eWorld, runtime_dir: &std::path::Path) {
    let record = install_record(world);
    std::fs::create_dir_all(record.parent().expect("record has a parent"))
        .expect("failed to create record dir");
    std::fs::write(
        &record,
        serde_json::to_string_pretty(&serde_json::json!({
            "env_id": "lemonade-embeddable-e2e",
            "version": "e2e",
            "runtime_dir": runtime_dir,
            "lemond": runtime_dir.join(lemond_name()),
            "lemonade": runtime_dir.join("lemonade"),
            "backend_recipe": "llamacpp",
            "backend_name": "rocm",
            "installed_at_unix_ms": 0,
        }))
        .expect("failed to serialize install record"),
    )
    .expect("failed to write install record");
}

/// The version the planted SDK records, as an SDK's own version file does.
const SDK_VERSION: &str = "10.1.0";

/// Plant a managed ROCm SDK whose HIP runtime is `hip_library` (a path under the
/// SDK root), with the registry entry of a wheel install.
fn plant_wheel_sdk(world: &E2eWorld, hip_library: &std::path::Path, version_file: bool) {
    // Recorded as `wheel`, as the install of a wheel-layout SDK is.
    plant_runtime_as(world, false, "wheel");
    let root = runtime_install_root(world);
    let hip_library = root.join(hip_library);
    std::fs::create_dir_all(hip_library.parent().expect("the library has a folder"))
        .expect("failed to create the SDK's library folder");
    std::fs::write(&hip_library, b"hip").expect("failed to write the HIP library");
    if version_file {
        std::fs::create_dir_all(root.join(".info")).expect("failed to create .info");
        std::fs::write(
            root.join(".info").join("version"),
            format!("{SDK_VERSION}\n"),
        )
        .expect("failed to write the SDK's version");
    }
    // The registry entry of a wheel install that imports. A wheel runtime is
    // taken as active only when its interpreter exists and its probe recorded
    // that the SDK imports and resolved the HIP and hipBLAS libraries
    // (`validate_wheel_runtime_manifest` and `validate_rocm_sdk_runtime_probe`
    // in `apps/rocm/src/runtime_registry.rs`); the engine reads the SDK's root
    // from the same probe. The interpreter is never run, so a stub file will do.
    let python = root.join("python-stub");
    std::fs::write(&python, b"").expect("failed to write the interpreter stub");
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).expect("failed to create the SDK's bin");
    let hipblas = hip_library
        .parent()
        .expect("the library has a folder")
        .join("hipblas-stub");
    std::fs::write(&hipblas, b"hipblas").expect("failed to write the hipBLAS stub");
    let registry_entry = data_dir(world)
        .join("runtimes")
        .join("registry")
        .join(format!("{RUNTIME_KEY}.json"));
    let mut entry: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&registry_entry).expect("failed to read the registry entry"),
    )
    .expect("failed to parse the registry entry");
    entry["python_executable"] = serde_json::json!(python);
    entry["rocm_sdk"] = serde_json::json!({
        "import_ok": true,
        "rocm_sdk_version": SDK_VERSION,
        "root_path": root,
        "bin_path": bin,
        "resolved_libraries": [
            { "shortname": "amdhip64", "paths": [hip_library] },
            { "shortname": "hipblas", "paths": [hipblas] },
        ],
        "library_paths": [hip_library.parent().expect("the library has a folder")],
    });
    std::fs::write(
        &registry_entry,
        serde_json::to_string_pretty(&entry).expect("failed to serialize the registry entry"),
    )
    .expect("failed to write the registry entry");
}

/// A managed ROCm SDK in the layout a Linux wheel install has: the HIP runtime
/// under its versioned name only, so Lemonade's probe (which looks for
/// `libamdhip64.so`) does not accept it as it is.
fn plant_linux_wheel_sdk(world: &E2eWorld, version_file: bool) {
    plant_wheel_sdk(
        world,
        &std::path::Path::new("lib").join("libamdhip64.so.7"),
        version_file,
    );
}

#[given("a ROCm SDK is active that has the Linux wheel layout and a version file")]
async fn plant_active_sdk_with_version(world: &mut E2eWorld) {
    plant_linux_wheel_sdk(world, true);
}

#[given("a ROCm SDK is active that has the Linux wheel layout and no version file")]
async fn plant_active_sdk_without_version(world: &mut E2eWorld) {
    plant_linux_wheel_sdk(world, false);
}

/// A managed ROCm SDK in the layout a Windows wheel install has: `bin\amdhip64_7.dll`,
/// a name Lemonade's Windows probe accepts as it is.
#[given("a ROCm SDK is active that has the Windows wheel layout and a version file")]
async fn plant_active_windows_sdk_with_version(world: &mut E2eWorld) {
    plant_wheel_sdk(
        world,
        &std::path::Path::new("bin").join("amdhip64_7.dll"),
        true,
    );
}

/// The roots staged for Lemonade: the folders under `<data>/engines/lemonade/sdk-root`.
fn staged_roots(world: &E2eWorld) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(data_folder_tree(world).join("sdk-root")) else {
        return Vec::new();
    };
    entries.flatten().map(|entry| entry.path()).collect()
}

#[then("the user is told the active ROCm SDK is offered to Lemonade as its ROCm runtime")]
async fn assert_sdk_offered_notice(world: &mut E2eWorld) {
    let output = combined_output(world);
    let expected =
        format!("The active ROCm SDK ({SDK_VERSION}) is offered to Lemonade as its ROCm runtime.");
    assert!(
        output.contains(&expected),
        "missing `{expected}` (without the `rocm/e2e-test-hooks` build the install \
         is a real one):\n{output}"
    );
}

#[then("the root staged for that SDK links to the SDK's HIP library and carries its version")]
async fn assert_staged_root(world: &mut E2eWorld) {
    let roots = staged_roots(world);
    assert_eq!(roots.len(), 1, "one staged root expected: {roots:?}");
    let root = &roots[0];
    // The two things Lemonade's probe and version check read, nothing else.
    assert_eq!(
        std::fs::read_link(root.join("lib").join("libamdhip64.so"))
            .expect("lib/libamdhip64.so is not a link"),
        runtime_install_root(world)
            .join("lib")
            .join("libamdhip64.so.7")
    );
    assert!(
        root.join("lib").join("libamdhip64.so").exists(),
        "the link must resolve to the SDK's library"
    );
    assert_eq!(
        std::fs::read_to_string(root.join(".info").join("version"))
            .expect("the staged root has no version file"),
        format!("{SDK_VERSION}\n")
    );
}

#[then("no root is staged for that SDK")]
async fn assert_no_root_staged(world: &mut E2eWorld) {
    assert!(
        staged_roots(world).is_empty(),
        "a root was staged for an SDK Lemonade accepts as it is: {:?}",
        staged_roots(world)
    );
}

#[then("the user is not told an ROCm SDK is offered to Lemonade and no root is staged")]
async fn assert_sdk_not_offered(world: &mut E2eWorld) {
    let output = combined_output(world);
    assert!(
        output.contains("Installing Lemonade"),
        "no install notice (see the other scenarios' note on the \
         `rocm/e2e-test-hooks` build):\n{output}"
    );
    assert!(
        !output.contains("is offered to Lemonade"),
        "the SDK is claimed as offered though no root was staged for it:\n{output}"
    );
    assert!(
        staged_roots(world).is_empty(),
        "a root was staged for an SDK with no readable version: {:?}",
        staged_roots(world)
    );
}

#[given("Lemonade was installed in the data folder and again inside a ROCm install")]
async fn plant_two_lemonade_installs(world: &mut E2eWorld) {
    plant_runtime(world, false);
    // `rocm engines install lemonade` before any runtime, then `rocm serve`
    // with the runtime active: one tree each, the record naming the second.
    plant_lemonade_tree(&data_folder_tree(world), DATA_FOLDER_TREE_BYTES);
    plant_lemonade_tree(&runtime_tree(world), RUNTIME_TREE_BYTES);
    record_install_at(world, &runtime_tree(world).join("runtime"));
}

#[given("the ROCm install that held Lemonade is gone and only the data folder's copy is left")]
async fn plant_surviving_data_folder_copy(world: &mut E2eWorld) {
    // The record still names the removed runtime's folder, as it does after a
    // runtime was uninstalled by a build that left the record behind.
    plant_lemonade_tree(&data_folder_tree(world), DATA_FOLDER_TREE_BYTES);
    record_install_at(world, &runtime_tree(world).join("runtime"));
}

#[given("a read-only ROCm install holds a Lemonade copy")]
async fn plant_lemonade_in_read_only_runtime(world: &mut E2eWorld) {
    plant_runtime(world, true);
    plant_lemonade_tree(&runtime_tree(world), RUNTIME_TREE_BYTES);
    record_install_at(world, &runtime_tree(world).join("runtime"));
}

/// The report row for the Lemonade tree at `tree`, and the lines under it.
fn lemonade_row<'a>(report: &'a str, tree: &std::path::Path) -> Vec<&'a str> {
    let lines: Vec<&str> = report.lines().collect();
    let path = format!("({})", tree.display());
    let at = lines
        .iter()
        .position(|line| line.trim_start().starts_with("- lemonade (") && line.ends_with(&path))
        .unwrap_or_else(|| panic!("no Lemonade row for {}:\n{report}", tree.display()));
    lines[at..]
        .iter()
        .take_while(|line| {
            *line == &lines[at]
                || line.trim_start().starts_with("status:")
                || line.trim_start().starts_with("note:")
        })
        .copied()
        .collect()
}

#[then("the report lists both Lemonade installs with their sizes")]
async fn assert_both_lemonade_rows(world: &mut E2eWorld) {
    let report = stdout(world).to_owned();
    let data_row = lemonade_row(&report, &data_folder_tree(world));
    assert!(
        data_row[0].contains("- lemonade (data folder): 3.0 MiB"),
        "the data folder's copy must be listed with its size:\n{report}"
    );
    let runtime_row = lemonade_row(&report, &runtime_tree(world));
    assert!(
        runtime_row[0].contains(&format!(
            "- lemonade (inside ROCm install {RUNTIME_KEY}): 5.0 MiB"
        )),
        "the runtime's copy must be listed with its size:\n{report}"
    );
    assert!(
        runtime_row
            .iter()
            .any(|line| line.trim() == "status: in use"),
        "the copy the record points at is the one in use:\n{report}"
    );
}

#[then("the report flags the data folder's Lemonade install as unused")]
async fn assert_data_folder_copy_unused(world: &mut E2eWorld) {
    let report = stdout(world).to_owned();
    let data_row = lemonade_row(&report, &data_folder_tree(world));
    assert!(
        data_row
            .iter()
            .any(|line| line.trim()
                == "status: not used right now; Lemonade runs from another install"),
        "the data folder's copy must be flagged unused:\n{report}"
    );
    assert!(
        data_row
            .iter()
            .any(|line| line.trim_start().starts_with("note: reclaimable")),
        "an unused copy must say its space can be reclaimed:\n{report}"
    );
    // Reporting only: the tree is still on disk after the report.
    assert!(data_folder_tree(world).join("runtime").exists());
}

#[then("the report does not call the surviving Lemonade copy unused or reclaimable")]
async fn assert_survivor_not_called_reclaimable(world: &mut E2eWorld) {
    let report = stdout(world).to_owned();
    let row = lemonade_row(&report, &data_folder_tree(world));
    assert!(
        row.iter().any(|line| line.trim()
            == "status: not known to be used; the install record names a folder with no install"),
        "a record naming a folder with no install leaves no copy known to be in use:\n{report}"
    );
    assert!(
        row.iter()
            .all(|line| !line.contains("reclaimable") || line.contains("not marked reclaimable")),
        "the only working copy must not be offered for deletion:\n{report}"
    );
    assert!(
        data_folder_tree(world).join("runtime").exists(),
        "reporting must not delete anything"
    );
}

#[then("the report does not say that copy is removed with its ROCm install")]
async fn assert_read_only_copy_not_removed_with_runtime(world: &mut E2eWorld) {
    let report = stdout(world).to_owned();
    let row = lemonade_row(&report, &runtime_tree(world));
    assert!(
        row.iter().all(|line| !line.contains("removed with it")),
        "uninstalling an external ROCm install only unregisters it:\n{report}"
    );
    assert!(
        row.iter()
            .any(|line| line
                .contains("does not delete that install's folder (external or imported)")),
        "the row must say why the copy outlives an uninstall:\n{report}"
    );
}

#[then("that Lemonade copy is still on disk")]
async fn assert_lemonade_copy_still_on_disk(world: &mut E2eWorld) {
    assert!(
        runtime_tree(world).join("runtime").exists(),
        "uninstalling an external ROCm install must leave its Lemonade copy"
    );
}

#[when("the user uninstalls the ROCm install holding Lemonade")]
async fn user_uninstalls_runtime_holding_lemonade(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["runtimes", "uninstall", RUNTIME_KEY, "--yes"]);
    world.cli_output = Some(stdout);
}

#[then("the CLI says Lemonade's install was removed with that ROCm install")]
async fn assert_lemonade_removed_with_runtime(world: &mut E2eWorld) {
    let output = stdout(world).to_owned();
    let runtime_dir = runtime_tree(world).join("runtime");
    assert!(
        output.contains(&format!(
            "its install at {} is inside this runtime folder and would be removed with it",
            runtime_dir.display()
        )),
        "the plan must warn that Lemonade goes with the runtime:\n{output}"
    );
    assert!(
        output.contains(&format!(
            "its install at {} was inside this runtime and was removed with it",
            runtime_dir.display()
        )),
        "the result must say Lemonade was removed with the runtime:\n{output}"
    );
    assert!(
        !runtime_install_root(world).exists(),
        "the runtime folder, Lemonade tree included, must be gone:\n{output}"
    );
}

#[then("Lemonade is no longer recorded as installed")]
async fn assert_lemonade_record_cleared(world: &mut E2eWorld) {
    assert!(
        !install_record(world).exists(),
        "the record still names a deleted tree"
    );
    // The CLI's own view agrees: the remaining copy is no longer called unused
    // (that needs a record pointing elsewhere), and the deleted one is not listed.
    let report = crate::run_rocm_ok(world, &["storage", "report"]);
    let data_row = lemonade_row(&report, &data_folder_tree(world));
    assert!(
        data_row
            .iter()
            .any(|line| line.trim() == "status: not recorded as installed"),
        "with no record, the remaining copy is not recorded as installed:\n{report}"
    );
    assert!(
        !report.contains(&runtime_tree(world).display().to_string()),
        "the removed copy must not be listed any more:\n{report}"
    );
}

/// A ROCm version Lemonade publishes no backend build for, so every alignment
/// tier fails the same way on every lane. It reaches the engine through the
/// `rocm/e2e-test-hooks` override of the version the alignment targets, rather
/// than a planted runtime record, because the runtime tree this scenario installs
/// into is shared with every other scenario on the runner. The same override
/// stops the engine's release lookup (`llamacpp_builds_unless_hooked` in
/// `backend_alignment.rs`) from reporting that no build ships the version: with
/// that answer the alignment is skipped before any tier runs, and the Given's
/// reinstall has no failure to leave behind.
const UNPUBLISHED_ROCM_VERSION: &str = "7.99.0";

/// The override applies to one command only (`run_rocm_with_scenario_env`
/// consumes it). So the step that is about to run `rocm` either sets it itself
/// or relies on an immediately preceding step having set it, and a step that
/// runs `rocm` and is followed by another such step re-arms it after its own
/// run: the reinstall Given does, for the shared `When the user installs the
/// Lemonade engine`.
fn target_unpublished_rocm_version(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_E2E_LEMONADE_ALIGNMENT_TARGET_VERSION",
        UNPUBLISHED_ROCM_VERSION.into(),
    ));
}

const ALIGNMENT_FAILED_LINE: &str = "could not align Lemonade's ROCm backend to";

#[given("the active ROCm version is one Lemonade publishes no backend build for")]
async fn active_rocm_version_has_no_lemonade_build(world: &mut E2eWorld) {
    target_unpublished_rocm_version(world);
}

/// `--reinstall` deletes and re-extracts the runtime tree, so this attempt starts
/// from Lemonade's packaged pin with no record of an earlier failure, whatever an
/// earlier run on this runner left. That `--reinstall` removes a record is not
/// shown here (there is none to remove on a fresh runner); it is
/// `reinstall_removes_the_record_of_a_failed_alignment` in the engine's
/// `install.rs`.
///
/// Also checks the failure left the two things the next install depends on: the
/// record in the runtime tree, and the pin the revert restored, which it keeps
/// for the Then to compare against.
#[given("reinstalling Lemonade has already failed to align its backend to that version")]
async fn lemonade_reinstall_failed_alignment(world: &mut E2eWorld) {
    let args = ["engines", "install", "lemonade", "--reinstall"];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    assert!(
        rc == 0,
        "{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    // Absent when the binary lacks `rocm/e2e-test-hooks` (the real SDK version is
    // targeted instead), or on a host where Lemonade selects its Vulkan backend
    // and the alignment is never attempted.
    assert!(
        stderr.contains(&format!(
            "{ALIGNMENT_FAILED_LINE} {UNPUBLISHED_ROCM_VERSION}"
        )),
        "the reinstall did not try and fail to align the backend to \
         {UNPUBLISHED_ROCM_VERSION}; was `rocm` built with `rocm/e2e-test-hooks`, and does \
         Lemonade select its ROCm backend here?\n{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    let runtime_dir = install_env_path(&stdout);
    assert!(
        runtime_dir.join(ALIGNMENT_FAILURE_RECORD).is_file(),
        "the failed alignment was not recorded in {}:\n{}",
        runtime_dir.display(),
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    let pin = pinned_rocm_version(&runtime_dir).unwrap_or_else(|error| panic!("{error}"));
    assert_ne!(
        pin, UNPUBLISHED_ROCM_VERSION,
        "the failed alignment left its target pinned instead of reverting it"
    );
    world.lemonade_pin_after_failed_alignment = Some(pin);
    target_unpublished_rocm_version(world);
}

/// The record a failed alignment leaves in the Lemonade runtime tree. The
/// engine's own name for it, repeated here because this crate is black-box;
/// `the_record_file_name_matches_the_one_the_e2e_steps_hard_code` in the engine's
/// `alignment_record.rs` reads this definition and fails on every lane if it
/// stops matching the engine constant, so keep it on one line as written.
const ALIGNMENT_FAILURE_RECORD: &str = ".rocm-cli-alignment-failed.json";

/// The runtime tree an `engines install` reports as its `env_path:`, if it does.
fn find_env_path(stdout: &str) -> Option<PathBuf> {
    stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("env_path: "))
        .map(PathBuf::from)
}

/// [`find_env_path`] for a step that cannot go on without it.
fn install_env_path(stdout: &str) -> PathBuf {
    find_env_path(stdout).unwrap_or_else(|| panic!("no env_path in install output:\n{stdout}"))
}

/// `therock.version` in the runtime tree's `resources/backend_versions.json`.
fn pinned_rocm_version(runtime_dir: &std::path::Path) -> Result<String, String> {
    let pin_file = runtime_dir.join("resources/backend_versions.json");
    let bytes = std::fs::read(&pin_file)
        .map_err(|error| format!("failed to read {}: {error}", pin_file.display()))?;
    let pins: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("failed to parse {}: {error}", pin_file.display()))?;
    pins["therock"]["version"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("no therock.version in {}:\n{pins}", pin_file.display()))
}

#[then("the install reuses Lemonade's pinned backend without trying the alignment again")]
async fn assert_pinned_backend_reused(world: &mut E2eWorld) {
    let Err(failure) = check_pinned_backend_reused(world) else {
        return;
    };
    // Why the backend was not reused is not in the install output (ROCMAI-1318),
    // so the failure carries what Lemonade and the runtime tree say about it.
    let evidence = match world.lemonade_runtime_dir.clone() {
        Some(runtime_dir) => {
            let evidence = e2e_cucumber::lemonade_runtime_evidence::collect(&runtime_dir).await;
            let archived = e2e_cucumber::lemonade_runtime_evidence::archive(
                &evidence,
                &crate::results_path(),
                world.current_scenario.as_deref().unwrap_or("scenario"),
            );
            format!("{evidence}\n{archived}")
        }
        None => "<no Lemonade runtime evidence: the install output names no env_path>".to_owned(),
    };
    panic!("{failure}\n\n{evidence}");
}

/// No alignment tier ran and nothing was force-reinstalled: the install reused
/// the backend already in place, the pin is exactly the one the failed alignment
/// reverted to, and the record that skipped the alignment is still there.
/// `Err` carries what did not hold.
fn check_pinned_backend_reused(world: &mut E2eWorld) -> Result<(), String> {
    let output = combined_output(world);
    // Before anything can fail, so the evidence can still be taken.
    world.lemonade_runtime_dir = find_env_path(stdout(world));
    if world.cli_rc != Some(0) {
        return Err(format!("the install failed:\n{output}"));
    }
    for attempt in [
        ALIGNMENT_FAILED_LINE,
        "could not install its pinned llama.cpp build",
        "Aligned Lemonade's ROCm backend",
        "Installing Lemonade llamacpp:",
    ] {
        if output.contains(attempt) {
            return Err(format!(
                "the install tried the alignment or reinstalled the backend again \
                 (`{attempt}`):\n{output}"
            ));
        }
    }
    if !output.contains("Using installed Lemonade llamacpp:rocm backend.") {
        return Err(format!(
            "the install did not reuse the installed ROCm backend:\n{output}"
        ));
    }
    let Some(runtime_dir) = world.lemonade_runtime_dir.clone() else {
        return Err(format!("no env_path in install output:\n{output}"));
    };
    let expected_pin = world
        .lemonade_pin_after_failed_alignment
        .as_deref()
        .expect("no pin captured after the failed alignment - did the Given run?");
    let pin = pinned_rocm_version(&runtime_dir)?;
    if pin != expected_pin {
        return Err(format!(
            "the install changed the pin the failed alignment had reverted to \
             (`{expected_pin}` -> `{pin}`):\n{output}"
        ));
    }
    if !runtime_dir.join(ALIGNMENT_FAILURE_RECORD).is_file() {
        return Err(format!(
            "the record that skipped the alignment is gone:\n{output}"
        ));
    }
    Ok(())
}

/// Pins the advice only; this scenario does not run the `--reinstall` it names.
/// That `--reinstall` removes the record is
/// `reinstall_removes_the_record_of_a_failed_alignment` in the engine's
/// `install.rs`, and that the alignment then runs is
/// `with_no_record_the_alignment_runs_as_before` in its `backend_alignment.rs`.
#[then("the user is told the alignment failed and how to try it again")]
async fn assert_alignment_retry_advice(world: &mut E2eWorld) {
    let output = combined_output(world);
    for expected in [
        format!("could not be aligned to ROCm {UNPUBLISHED_ROCM_VERSION}"),
        "Run `rocm engines install lemonade --reinstall` to try again now".to_owned(),
        "hours from now or later tries it again.".to_owned(),
    ] {
        assert!(
            output.contains(&expected),
            "expected `{expected}` in the install output:\n{output}"
        );
    }
}

// ── Backend install progress (ROCMAI-788) ──────────────────────────

/// The label every progress line of the scripted backend install starts with.
const BACKEND_INSTALL_LABEL: &str = "Installing Lemonade llamacpp:rocm backend";
/// What the scripted install prints once it has finished. The hook then waits two
/// notice periods and ends serving, rather than fetching an engine onto the test
/// host; the wait is what lets a notice that came too late be seen.
const SCRIPTED_INSTALL_FINISHED: &str = "scripted Lemonade backend install finished";
/// The silence the user is allowed, shortened for the harness (the real limit is
/// held by a unit test in `rocm-core`).
const HEARTBEAT_PERIOD_MS: &str = "1000";
/// How long a silent Lemonade is waited on, shortened for the harness.
const STALL_LIMIT_MS: &str = "2000";
const MIB: u64 = 1024 * 1024;

/// Point the backend install at a stand-in Lemonade that plays `attempts`, one
/// per install request.
///
/// The two variables the install takes its key from are removed, so what the
/// runner's own environment holds neither decides which key the request carries
/// nor refuses it; a scenario that wants a key sets it after this (removals are
/// applied before `command_env`).
fn script_backend_install(world: &mut E2eWorld, attempts: Vec<Vec<Step>>) {
    world
        .command_env_remove
        .extend(["ROCM_SERVE_API_KEY_FILE", "LEMONADE_API_KEY"]);
    let fake = FakeLemond::start(attempts);
    world.command_env.push((
        "ROCM_E2E_LEMONADE_BACKEND_INSTALL_ENDPOINT",
        fake.base_url().into(),
    ));
    world.command_env.push((
        "ROCM_E2E_LEMONADE_PROGRESS_PERIOD_MS",
        HEARTBEAT_PERIOD_MS.into(),
    ));
    world.fake_lemond = Some(fake);
}

fn serve_stderr(world: &E2eWorld) -> &str {
    world.cli_stderr.as_deref().unwrap_or("")
}

/// The progress lines of the backend install, in the order they were printed: the
/// label and a colon, which neither the "still running" heartbeat nor the line that
/// announces the install carries.
fn install_progress_lines(world: &E2eWorld) -> Vec<&str> {
    let prefix = format!("{BACKEND_INSTALL_LABEL}:");
    serve_stderr(world)
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .collect()
}

/// The seconds in a trailing `(<n>s elapsed)` or `, <n>s elapsed`.
fn elapsed_seconds(line: &str) -> Option<u64> {
    let before = line
        .strip_suffix(" elapsed)")
        .or_else(|| line.strip_suffix(" elapsed"))?;
    let digits = before
        .rsplit(|c: char| !c.is_ascii_digit() && c != 's')
        .next()?;
    digits.strip_suffix('s')?.parse().ok()
}

#[given("Lemonade's backend install downloads two files and does not know the size of the second")]
async fn lemonade_backend_downloads_two_files(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![vec![
            progress("llama.zip", 1, 2, MIB, 4 * MIB),
            Step::Wait(Duration::from_millis(700)),
            progress("llama.zip", 1, 2, 4 * MIB, 4 * MIB),
            progress("rocm.zip", 2, 2, 2 * MIB, 0),
            Step::Wait(Duration::from_millis(100)),
            complete(),
        ]],
    );
}

#[then(
    "the user sees the first file, which of the two it is, and how much of it has arrived with its percentage"
)]
async fn assert_first_file_progress(world: &mut E2eWorld) {
    let lines = install_progress_lines(world);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("[1/2] llama.zip 1.0 MiB / 4.0 MiB (25%)")),
        "expected the first file's progress with its percentage:\n{}",
        serve_stderr(world)
    );
}

#[then("the user sees the second file and how much of it has arrived, with no percentage")]
async fn assert_second_file_progress_has_no_percentage(world: &mut E2eWorld) {
    let lines = install_progress_lines(world);
    let second = lines
        .iter()
        .find(|line| line.contains("[2/2] rocm.zip 2.0 MiB"))
        .unwrap_or_else(|| {
            panic!(
                "expected the second file's progress:\n{}",
                serve_stderr(world)
            )
        });
    assert!(
        !second.contains('%'),
        "a file whose size is not known must not show a percentage: {second}"
    );
}

#[given("Lemonade's backend install goes quiet for several seconds after its first progress")]
async fn lemonade_backend_goes_quiet(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![vec![
            progress("llama.zip", 1, 2, MIB, 0),
            Step::Wait(Duration::from_millis(4500)),
            complete(),
        ]],
    );
}

#[then(
    "the user is told again and again that the backend install is still running, and for how long"
)]
async fn assert_quiet_install_keeps_talking(world: &mut E2eWorld) {
    let notices: Vec<&str> = serve_stderr(world)
        .lines()
        .filter(|line| line.starts_with(&format!("{BACKEND_INSTALL_LABEL} still running")))
        .collect();
    assert!(
        notices.len() >= 2,
        "an install quiet for several periods must be reported more than once:\n{}",
        serve_stderr(world)
    );
    assert!(
        notices.len() <= 6,
        "notices must follow the quiet period, not run away:\n{}",
        serve_stderr(world)
    );
    let elapsed: Vec<u64> = notices
        .iter()
        .map(|line| {
            assert!(
                line.contains("still running, 1.0 MiB so far ("),
                "a notice names how much had arrived: {line}"
            );
            elapsed_seconds(line).unwrap_or_else(|| panic!("a notice says how long: {line}"))
        })
        .collect();
    assert!(
        elapsed.windows(2).all(|pair| pair[0] < pair[1]),
        "each notice reports a longer time than the one before: {elapsed:?}"
    );
}

/// Serving a model on Lemonade against the scripted install. Waited for off the
/// executor the suite is polled on, because the install takes seconds by design.
#[when("the user serves a model and Lemonade installs its backend")]
async fn user_serves_while_lemonade_installs_its_backend(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(
        world,
        &[
            "serve",
            "Qwen3-0.6B-GGUF",
            "--engine",
            "lemonade",
            "--managed",
        ],
    )
    .await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the backend install completes")]
async fn assert_backend_install_completed(world: &mut E2eWorld) {
    let stderr = serve_stderr(world);
    assert!(
        stderr.contains(SCRIPTED_INSTALL_FINISHED),
        "the scripted install never finished:\n{stderr}"
    );
    assert!(
        !stderr.contains("failed again"),
        "the install ended in its recovery advice instead of finishing:\n{stderr}"
    );
}

#[then("no such notice comes after the install has finished")]
async fn assert_no_notice_after_install_finished(world: &mut E2eWorld) {
    let stderr = serve_stderr(world);
    let lines: Vec<&str> = stderr.lines().collect();
    let finished = lines
        .iter()
        .position(|line| line.contains(SCRIPTED_INSTALL_FINISHED))
        .unwrap_or_else(|| panic!("the scripted install never finished:\n{stderr}"));
    assert!(
        lines[finished..]
            .iter()
            .all(|line| !line.contains("still running")),
        "a notice came after the install finished:\n{stderr}"
    );
}

#[given("Lemonade's backend install fails once with a reason and then succeeds")]
async fn lemonade_backend_fails_once(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![
            vec![
                progress("llama.zip", 1, 2, 100, 0),
                Step::Wait(Duration::from_millis(1500)),
                failure("disk full"),
            ],
            vec![progress("llama.zip", 1, 2, 100, 0), complete()],
        ],
    );
}

#[then("the user is told the reason Lemonade gave for the failure")]
async fn assert_failure_reason_shown(world: &mut E2eWorld) {
    assert!(
        serve_stderr(world)
            .lines()
            .any(|line| line.contains("retrying once") && line.contains("disk full")),
        "the retry announcement must carry Lemonade's reason:\n{}",
        serve_stderr(world)
    );
}

#[then("Lemonade was asked to install the backend twice")]
async fn assert_two_install_requests(world: &mut E2eWorld) {
    let requests = world
        .fake_lemond
        .as_ref()
        .expect("the stand-in Lemonade was started")
        .requests();
    assert_eq!(requests.len(), 2, "install requests: {requests:?}");
    assert!(
        requests.iter().all(|request| request["backend"] == "rocm"),
        "install requests: {requests:?}"
    );
}

#[then("the second attempt's progress starts from its own beginning")]
async fn assert_retry_progress_starts_over(world: &mut E2eWorld) {
    let firsts: Vec<&str> = install_progress_lines(world)
        .into_iter()
        .filter(|line| line.contains("[1/2] llama.zip 100 B"))
        .collect();
    assert_eq!(
        firsts.len(),
        2,
        "each attempt reports its first file once:\n{}",
        serve_stderr(world)
    );
    assert_eq!(
        elapsed_seconds(firsts[1]),
        Some(0),
        "the second attempt must count its time from its own start: {}",
        firsts[1]
    );
}

#[given("Lemonade's backend install stops sending anything after it starts")]
async fn lemonade_backend_stops_sending(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![vec![progress("llama.zip", 1, 2, 100, 0), Step::Hold]],
    );
    world
        .command_env
        .push(("ROCM_E2E_LEMONADE_INSTALL_STALL_MS", STALL_LIMIT_MS.into()));
}

/// The text `NOT_RETRIED_STREAM_LOST` in `engines/lemonade/src/backend_install.rs`
/// ends an install whose stream failed before it finished with; a test there ties it
/// to this file.
const NOT_RETRIED_STREAM_LOST_TEXT: &str = "Lemonade's install request failed before it finished, and a second request could overlap an install Lemonade is still running, so the request was not repeated";
/// The text `NOT_RETRIED_AFTER_COMPLETE` in the same file ends an install that failed
/// after Lemonade said it was complete with, tied to this file the same way.
const NOT_RETRIED_AFTER_COMPLETE_TEXT: &str =
    "the install failed after Lemonade said it was complete, so the request was not repeated";

/// A stalled stream may leave Lemonade still running the install, so a second
/// request, which could run beside it, is not sent: one request, and serving ends
/// with what Lemonade did not send.
#[then(
    "serving stops with an error saying Lemonade sent nothing and does not ask it to install again"
)]
async fn assert_stalled_install_is_given_up_on(world: &mut E2eWorld) {
    let stderr = serve_stderr(world);
    assert_ne!(world.cli_rc, Some(0), "serving must not succeed:\n{stderr}");
    assert!(
        stderr.contains("Lemonade sent nothing for 2s while installing")
            && stderr.contains(NOT_RETRIED_STREAM_LOST_TEXT),
        "expected the stalled install to be named, with the note that it was not repeated:\n{stderr}"
    );
    assert!(
        !stderr.contains("retrying once"),
        "a stalled install must not be retried:\n{stderr}"
    );
    let requests = world
        .fake_lemond
        .as_ref()
        .expect("the stand-in Lemonade was started")
        .requests();
    assert_eq!(requests.len(), 1, "install requests: {requests:?}");
}

#[given("Lemonade's backend install says it completed and then reports a failure")]
async fn lemonade_backend_fails_after_complete(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![vec![
            progress("llama.zip", 1, 2, 100, 0),
            complete(),
            failure("disk full"),
        ]],
    );
}

/// What the failure after `complete` ends serving with: Lemonade's reason and no
/// second request, which would find the runtime in place and answer `complete`
/// (`NotRetried` in `engines/lemonade/src/backend_install.rs`).
#[then("serving stops with the reason Lemonade gave and does not ask it to install again")]
async fn assert_failure_after_complete_is_final(world: &mut E2eWorld) {
    let stderr = serve_stderr(world);
    assert!(
        stderr.contains(NOT_RETRIED_AFTER_COMPLETE_TEXT) && stderr.contains("disk full"),
        "expected Lemonade's reason with the note that the request was not repeated:\n{stderr}"
    );
    assert!(
        !stderr.contains("retrying once"),
        "a failure after `complete` must not be retried:\n{stderr}"
    );
    let requests = world
        .fake_lemond
        .as_ref()
        .expect("the stand-in Lemonade was started")
        .requests();
    assert_eq!(requests.len(), 1, "install requests: {requests:?}");
}

#[then("the backend install does not complete")]
async fn assert_backend_install_did_not_complete(world: &mut E2eWorld) {
    // The scripted hook ends serving with an error whether or not the install
    // worked (`install_response` in `engines/lemonade/src/lib.rs` ends with a `bail!`
    // after it prints the marker), so the exit code says nothing; the marker, which
    // it prints only after a successful install, does.
    assert!(
        !serve_stderr(world).contains(SCRIPTED_INSTALL_FINISHED),
        "the install was reported finished although Lemonade failed it:\n{}",
        serve_stderr(world)
    );
}

#[given("Lemonade's backend install succeeds")]
async fn lemonade_backend_install_succeeds(world: &mut E2eWorld) {
    script_backend_install(
        world,
        vec![vec![progress("llama.zip", 1, 2, 100, 0), complete()]],
    );
}

const ENVIRONMENT_API_KEY: &str = "key-from-the-environment";

#[given("the user's environment holds a Lemonade API key")]
async fn environment_holds_lemonade_api_key(world: &mut E2eWorld) {
    world
        .command_env
        .push(("LEMONADE_API_KEY", ENVIRONMENT_API_KEY.into()));
}

/// The stand-in enforces no key, so this is what shows the install client
/// presents the variable its `lemond` would have required.
#[then("Lemonade was asked to install the backend with that key")]
async fn assert_install_presented_environment_key(world: &mut E2eWorld) {
    let authorizations = world
        .fake_lemond
        .as_ref()
        .expect("the stand-in Lemonade was started")
        .authorizations();
    assert_eq!(
        authorizations,
        vec![Some(format!("Bearer {ENVIRONMENT_API_KEY}"))],
        "the install request must carry the key from the environment:\n{}",
        serve_stderr(world)
    );
}

/// A key with a character the HTTP client refuses to send, and that a user could
/// have typed.
const UNSENDABLE_API_KEY: &str = "pässword";

#[given(
    "the user's environment holds a Lemonade API key with a character an HTTP header cannot carry"
)]
async fn environment_holds_unsendable_lemonade_api_key(world: &mut E2eWorld) {
    world
        .command_env
        .push(("LEMONADE_API_KEY", UNSENDABLE_API_KEY.into()));
}

/// Refused once and without the key in what is printed: the retry would only
/// repeat it, and the client's own error for it carries the header line.
#[then("serving stops saying the Lemonade API key cannot be sent")]
async fn assert_unsendable_key_is_refused(world: &mut E2eWorld) {
    let stderr = serve_stderr(world);
    assert!(
        stderr.contains("LEMONADE_API_KEY holds a character that cannot be sent in an HTTP header")
            && stderr.contains("use a key made only of visible ASCII characters"),
        "expected the refusal to name the variable and what to do:\n{stderr}"
    );
    assert!(
        !stderr.contains("retrying once"),
        "a key that cannot be sent must not be retried:\n{stderr}"
    );
    assert!(
        !stderr.contains(UNSENDABLE_API_KEY),
        "the key must not be printed:\n{stderr}"
    );
}

#[then("Lemonade was not asked to install the backend")]
async fn assert_lemonade_was_not_asked_to_install(world: &mut E2eWorld) {
    let requests = world
        .fake_lemond
        .as_ref()
        .expect("the stand-in Lemonade was started")
        .requests();
    assert!(requests.is_empty(), "install requests: {requests:?}");
}
