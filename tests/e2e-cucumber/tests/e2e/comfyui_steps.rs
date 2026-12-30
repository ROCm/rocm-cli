// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `comfyui.feature`.
//!
//! `comfyui-01` and `comfyui-02` drive a dependency install against an entirely
//! planted runtime: a `wheel` manifest with a satisfying `rocm_sdk` probe, a
//! pre-existing source checkout (so the CLI never attempts the real network
//! download of ComfyUI's source archive) and a `fake-python` stand-in
//! (`src/bin/fake-python.rs`) that answers both the pre-install torch-stack
//! version probe and the post-install GPU check. `comfyui-01` covers what
//! happens when the `uv` dependency install that follows all of that fails;
//! `comfyui-02` covers a `uv` install that succeeds, which runs on into the
//! post-install GPU check that `fake-python` also answers.
//!
//! `comfyui-03` covers runtime *selection* rather than the install that follows
//! it: `rocm comfyui install` refuses when more than one managed ROCm runtime is
//! ready and none is activated, rather than guessing which one to install into.
//! Those steps plant two ready wheel runtimes on disk (readiness is filesystem
//! and manifest state, so no GPU is needed) and assert the refusal is actionable
//! in `rocm comfyui install`'s command output (`--runtime-id`,
//! `rocm runtimes activate`, and the `/runtimes` pointer). The text is CLI-only
//! today — not for want of a TUI error path: `/comfyui install` is
//! approval-gated, and a non-zero `rocm` exit is *captured* into an
//! `isError: true` envelope rather than raised, so the seam yields
//! `RocmToolOutcome::Result` (never the `Error` arm that prints a message
//! verbatim) and `summarize_json_value` collapses the envelope to
//! `content: [1 items]`. Both links in that chain are pinned:
//! `seam_execute_approved_captures_a_failing_command_as_a_result`
//! (`apps/rocm/src/dash_seam.rs`) replays a real refusing `rocm` subprocess
//! through the seam and asserts the `Result`/`isError: true` envelope, and
//! `approved_command_failure_stays_a_collapsed_envelope`
//! (`crates/rocm-dash-tui/src/app/tool_approval.rs`) asserts that envelope is collapsed
//! out of the chat.
//!
//! `comfyui-15` to `comfyui-19` cover the other half of that selection: with
//! nothing chosen, the install recovers the runtime `rocm setup` created before
//! it counts the ready ones, as `rocm serve` does, so a runtime the registry
//! lost is found. They plant a ready runtime and the setup folder that names it,
//! but no registry entry. `comfyui-15` previews the install with `--dry-run`,
//! which prints the `--runtime-id` of the runtime it chose and writes nothing,
//! so the registry still has no entry afterwards; `comfyui-16` runs the install
//! against an existing checkout and finds the entry written back; `comfyui-17`
//! runs the command the preview printed, from the state the preview left, and
//! finds the same entry written back. `comfyui-18` runs that command with a
//! registry that cannot be written and finds the failure to restore the entry
//! reported. `comfyui-19` plants a setup folder whose runtime is no longer
//! usable next to one ready registered runtime and finds the preview using the
//! registered one without registering the unusable one.
//!
//! `comfyui-04` covers the source-archive download spinner under a real PTY,
//! mirroring `download_progress_pty.feature`'s tarball scenario but for
//! `download_and_extract_source`'s in-process `GzDecoder`/`tar` unpack, which
//! has no separate extraction phase (unlike TheRock's subprocess `tar -xf`, it
//! never renders its own "Extracting…" frame — only the download spinner
//! line matters here). It plants a ready wheel runtime, points
//! `ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE` at a paced loopback server,
//! and gives the fixture's `requirements.txt` only torch-stack entries so
//! `install()`'s dependency filter empties out and skips the `uv` block
//! entirely — this scenario is about the download spinner, not the
//! dependency install already covered above.
//!
//! `comfyui-05` to `comfyui-13` cover `--reinstall` over a used install: one
//! file of the user's in every entry of `source/` a reinstall keeps, plus
//! release code. The new release comes from the same loopback server
//! (unpaced), at a path that 404s for the failed-download case. Each `Then`
//! that checks a printed claim about what was kept also checks the files.
//! `comfyui-08` plants a running stand-in in the saved state, with a port
//! held open so it reads as running, and runs the `rocm comfyui stop` the
//! refusal names before reinstalling again. `comfyui-12` plants it from the
//! loopback server once the download has started, so only the check just
//! before the swap can see it.
//! `comfyui-11` makes the runtime's GPU check fail after the swap, then pass,
//! and runs the command the failed reinstall names.
//! `comfyui-08` and `comfyui-09` also ask `rocm` for ComfyUI's status in plain
//! words, which is answered without a model.
//!
//! The planted registry manifests are plain JSON matching the CLI's on-disk
//! schema, not typed imports from the product crates. Two scenarios also write
//! files the CLI keeps inside `source/`, by name and format: `comfyui-09` the
//! marker an interrupted reinstall leaves (`.rocm-cli-reinstall-in-progress`),
//! because a kill cannot be timed from outside, and `comfyui-10` the record of
//! what the installed release shipped (`.rocm-cli-release-entries`), which an
//! install made by this CLI would have. `source_swap`'s unit tests interrupt
//! the swap for real at every step.
//!
//! `comfyui-14` is the GPU-only EAI-8051 guard: it installs ComfyUI into a real,
//! isolated managed runtime and asserts the runtime's torch stack is unchanged, no
//! `nvidia-*` distributions appeared beyond the runtime's baseline, and the install
//! really added packages. On a host whose baseline already holds the `nvidia-*` set
//! a CUDA 13 torch wheel declares (gfx942/gfx950, issue #1154), the `nvidia-*` check
//! cannot see that torch arrive; `assert_torch_unchanged`'s exact version comparison
//! is what catches it there. It reuses `comfyui-03`'s argument-less `comfyui
//! install` When step.
//!
//! `comfyui-23` runs the same planted install with a `fake-python` that reports a
//! runtime holding a `triton` other than the one its torch requires (the
//! `FAKE_PYTHON_STACK_VERSIONS` map it is given) and a `fake-uv` that logs its
//! arguments (`FAKE_UV_LOG`), and adds a `triton` requirement to the checkout's. It
//! asserts the constraint file and the override file the CLI wrote, that `uv` was
//! pointed at both and that the install log records the `triton` requirement the
//! override replaced; whether `uv` then resolves is `comfyui-14`'s question, on a
//! real runtime.
//!
//! `comfyui-20` and `comfyui-21` cover a saved record of the ComfyUI
//! rocm-cli started that cannot be parsed: they plant a `running.json` cut
//! off mid-write. `comfyui-20` also plants the layout an install leaves: a
//! manifest under the data dir naming a `source` folder under the runtime,
//! and a run log in the `logs` folder beside that `source` folder, where
//! `start` writes it. `comfyui-22` plants no record at all. All three point
//! the default address `status` and `stop` check at a port the scenario
//! chooses (`ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE`, read only by
//! `e2e-test-hooks` builds): `comfyui-20` at a free one, so `stop` moves the
//! record aside; `comfyui-21` at one it holds open, so `stop` keeps it until
//! the listener is dropped; and `comfyui-22` at one it holds open with no
//! record. `comfyui-21` and `comfyui-22` also run a chat turn with tools on
//! and no assistant model running, which the CLI answers from its own
//! read-only `comfyui status` call, and read its "ROCm CLI summary".
//!
//! `comfyui-26` and `comfyui-27` run `rocm runtimes uninstall` over the used install
//! of `comfyui-05` with the manifest `comfyui-20` plants, after copying the
//! runtime's registry entry into its folder as the proof that rocm-cli made it.
//! `comfyui-26` leaves a record of a ComfyUI that has exited; `comfyui-27` plants
//! a running stand-in as `comfyui-08` does and runs the `rocm comfyui stop` the
//! refusal names.
//!
//! `comfyui-25` plants the same kind of install with a `fake-python` that, set
//! by `FAKE_PYTHON_HANG_GPU_CHECK`, writes its process id and never returns from
//! the GPU check, and gives the check three seconds through
//! `ROCM_CLI_COMFYUI_GPU_CHECK_TIMEOUT_SECS_OVERRIDE` (read only by
//! `e2e-test-hooks` builds), so the five-minute deadline is not waited for. The
//! `start` step runs under its own bound (`GPU_CHECK_HANG_START_WAIT`), so a
//! `rocm` that ignores the deadline fails the scenario instead of holding the
//! lane, and records the stand-in's identity so teardown ends it if `rocm` did
//! not. It asserts the error and its advice, that the stand-in's process was
//! ended, that no record or run log was left and nothing answers on the port,
//! then runs the command the error named. The real GPU run of the same commands
//! is `comfyui-24`, in `comfyui_gpu_steps.rs`.

use e2e_cucumber::command_words as cmd;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use cucumber::{given, then, when};
use e2e_cucumber::fixture_binary::fixture_target_name;
use e2e_cucumber::paced_download::{
    PacedDownloadServer, build_gzip_tarball, deterministic_payload,
};

use crate::E2eWorld;
use crate::e2e::tui_driver::TuiSession;

const RUNTIME_KEY: &str = "e2e-comfyui-runtime";

/// The two runtime keys planted for the ambiguity scenario. Distinct so the
/// assertion that the refusal lists both is meaningful.
const RUNTIME_KEYS: [&str; 2] = [
    "release-wheel-gfx94x-dcgpu-7-13-0",
    "nightly-wheel-gfx94x-dcgpu-7-14-0",
];

fn root(world: &E2eWorld) -> &Path {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
}

fn install_root(world: &E2eWorld) -> PathBuf {
    root(world).join("comfyui-fixture").join("install-root")
}

/// The scenario's isolated `data` dir — where the CLI reads its runtime registry
/// (`ROCM_CLI_DATA_DIR`, set by `isolate_env`).
fn data_dir(world: &E2eWorld) -> PathBuf {
    root(world).join("data")
}

fn write_fixture(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("failed to create fixture directory");
    }
    std::fs::write(path, contents).expect("failed to write fixture file");
}

/// Writes an executable POSIX shell script, standing in for a real binary the
/// CLI shells out to.
///
/// Written via [`rocm_core::fake_executable::write_fake_executable`], not
/// `std::fs::write`: scenarios run concurrently, and a write fd another
/// scenario's spawn inherits makes the CLI's first run of the shim fail with
/// `Text file busy`.
///
/// comfyui-11 is the only remaining caller (its GPU-check failing transition,
/// via `gpu_check_fails`): every other scenario's runtime Python is the
/// Windows-portable `fake-python` `[[bin]]` planted by `install_fake_python`,
/// including comfyui-11's own passing-again half (`gpu_check_passes_again`).
fn write_shim(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("failed to create fixture directory");
    }
    rocm_core::fake_executable::write_fake_executable(path, body)
        .unwrap_or_else(|e| panic!("failed to write fake {}: {e}", path.display()));
}

/// Installs the `fake-uv` stand-in at `path`, configured via env vars it
/// reads (see `src/bin/fake-uv.rs`). Returns the env additions the invoking
/// `rocm` process needs so its own child `uv` process — which inherits
/// `rocm`'s environment — picks them up.
fn install_fake_uv(
    path: &Path,
    exit_code: i32,
    stdout_line: Option<&str>,
) -> Vec<(&'static str, std::ffi::OsString)> {
    crate::install_fixture_binary("fake-uv", path);
    let mut env = vec![("FAKE_UV_EXIT_CODE", exit_code.to_string().into())];
    if let Some(line) = stdout_line {
        env.push(("FAKE_UV_STDOUT", line.into()));
    }
    env
}

/// Installs the `fake-python` stand-in at `path` (see `src/bin/fake-python.rs`).
/// It always answers both of the runtime Python's invocation forms
/// (`probe_torch_stack_versions`'s `-c`, `probe_comfyui`'s script form), so
/// one install serves every scenario regardless of how far `install()` runs.
fn install_fake_python(path: &Path) {
    crate::install_fixture_binary("fake-python", path);
}

// A simplified stand-in for `rocm_core::runtime_rocm_library_filename` rather
// than imported: only the filename's look matters here, since readiness only
// checks `path.is_file()` on whatever the manifest lists (see
// `probe_has_resolved_library` in `apps/rocm/src/runtime_registry.rs`) — never the
// filename itself. Importing the product crate for that would buy nothing,
// so it stays a local stand-in.
fn rocm_library_filename(shortname: &str) -> String {
    if cfg!(windows) {
        format!("{shortname}.dll")
    } else {
        format!("lib{shortname}.so")
    }
}

/// Plant one ready wheel runtime: the on-disk stubs the CLI's readiness check
/// requires (an install root holding its local manifest, a Python executable,
/// and a rocm_sdk bin exposing amdhip64 + hipblas) plus the registry manifest
/// that points at them. The readiness gate validates recorded manifest state and
/// that these paths exist — it never executes anything — so a GPU-less host can
/// present a runtime the CLI accepts as "ready".
///
/// This JSON must stay schema-exact. `therock::load_runtime_manifests` skips
/// registry entries that fail to deserialize *silently* (`if let Ok(manifest)`),
/// so a typo or dropped required field here does not fail the run — it quietly
/// turns "two ready runtimes" into one or zero, and the scenario then fails on a
/// confusing downstream assertion instead of on the fixture. If this step starts
/// failing after an edit here, suspect the manifest shape first.
fn plant_ready_runtime(data: &Path, key: &str) {
    let manifest = plant_ready_runtime_tree(data, key);
    let registry = data.join("runtimes").join("registry");
    std::fs::create_dir_all(&registry)
        .unwrap_or_else(|e| panic!("failed to create {}: {e}", registry.display()));
    std::fs::write(
        registry.join(format!("{key}.json")),
        serde_json::to_vec_pretty(&manifest).expect("manifest serialises"),
    )
    .unwrap_or_else(|e| panic!("failed to write the planted runtime manifest: {e}"));
}

/// A ready runtime that is also the active one, for scenarios outside this
/// module that need the CLI to report a managed runtime in use. It replaces the
/// scenario's `config.json`, so it is for scenarios that wrote none.
pub(crate) fn plant_active_ready_runtime(world: &E2eWorld) {
    plant_ready_runtime(&data_dir(world), RUNTIME_KEY);
    write_fixture(
        &root(world).join("config").join("config.json"),
        &serde_json::to_string_pretty(&serde_json::json!({ "active_runtime_key": RUNTIME_KEY }))
            .expect("config serialises"),
    );
}

/// The on-disk half of [`plant_ready_runtime`]: the install root and what the
/// readiness check needs under it. Returns the manifest JSON that describes it,
/// leaving it to the caller whether the registry gets an entry.
fn plant_ready_runtime_tree(data: &Path, key: &str) -> serde_json::Value {
    let install_root = data.join("runtimes").join("roots").join(key);
    let sdk_root = install_root.join("sdk");
    let sdk_bin = sdk_root.join("bin");
    let python = install_root
        .join("bin")
        .join(fixture_target_name("python3"));
    let amdhip = sdk_bin.join(rocm_library_filename("amdhip64"));
    let hipblas = sdk_bin.join(rocm_library_filename("hipblas"));

    write_fixture(&install_root.join(".rocm-cli-runtime.json"), "{}");
    install_fake_python(&python);
    write_fixture(&amdhip, "stub");
    write_fixture(&hipblas, "stub");

    serde_json::json!({
        "runtime_key": key,
        "runtime_id": key,
        "channel": "release",
        "format": "wheel",
        "family": "gfx94X-dcgpu",
        "family_source": "e2e",
        "version": "7.13.0",
        "install_root": install_root.display().to_string(),
        "selected_artifact_url": "https://example.invalid/e2e.whl",
        "python_executable": python.display().to_string(),
        "rocm_sdk": {
            "import_ok": true,
            "root_path": sdk_root.display().to_string(),
            "bin_path": sdk_bin.display().to_string(),
            "resolved_libraries": [
                {"shortname": "amdhip64", "paths": [amdhip.display().to_string()]},
                {"shortname": "hipblas", "paths": [hipblas.display().to_string()]},
            ],
        },
        "installed_at_unix_ms": 1,
    })
}

/// Combined stdout+stderr of the recorded `rocm` invocation. The refusal is an
/// `anyhow` error printed to stderr, so both streams are searched.
fn refusal_text(world: &E2eWorld) -> String {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    format!("{stdout}\n{stderr}")
}

#[given("a ready ROCm runtime with a ComfyUI checkout pending dependencies")]
async fn ready_install_pending_dependencies(world: &mut E2eWorld) {
    let install_root = install_root(world);

    // `validate_runtime_manifest_for_activation` requires this marker to exist
    // directly inside `install_root` for a non-read-only runtime.
    write_fixture(&install_root.join(".rocm-cli-runtime.json"), "{}");

    // A pre-existing source checkout with a non-torch-stack requirement makes
    // `install()` take the "use existing checkout" branch (no network) and
    // reach the `uv` install step (a requirements file with only
    // torch/torchvision/torchaudio would be filtered down to nothing and skip
    // it entirely).
    let source_dir = install_root.join("apps").join("comfyui").join("source");
    write_fixture(&source_dir.join("requirements.txt"), "numpy==1.26.0\n");

    // `install_fake_python` answers both of the runtime Python's invocation
    // forms, but this scenario only reaches the torch-stack constraint probe
    // (`-c`) before `uv`; the empty JSON it prints is what makes that probe
    // pass cleanly.
    let python = root(world)
        .join("comfyui-fixture")
        .join("python")
        .join(fixture_target_name("rocm-python"));
    install_fake_python(&python);

    // A `rocm_sdk` probe that satisfies `validate_rocm_sdk_runtime_probe`:
    // importable, with an existing root/bin dir and resolved amdhip64/hipblas
    // libraries.
    let sdk_root = install_root.join("rocm_sdk").join("root");
    let sdk_bin = install_root.join("rocm_sdk").join("bin");
    std::fs::create_dir_all(&sdk_root).expect("failed to create fake rocm_sdk root dir");
    std::fs::create_dir_all(&sdk_bin).expect("failed to create fake rocm_sdk bin dir");
    let amdhip64 = sdk_root.join(rocm_library_filename("amdhip64"));
    let hipblas = sdk_root.join(rocm_library_filename("hipblas"));
    write_fixture(&amdhip64, "");
    write_fixture(&hipblas, "");

    let registry = root(world).join("data").join("runtimes").join("registry");
    let manifest = serde_json::to_string_pretty(&serde_json::json!({
        "runtime_key": RUNTIME_KEY,
        "runtime_id": RUNTIME_KEY,
        "channel": "release",
        "format": "wheel",
        "family": "gfx94X-dcgpu",
        "family_source": "e2e",
        "version": "7.14.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/e2e.whl",
        "installed_at_unix_ms": 1u64,
        "python_executable": python,
        "rocm_sdk": {
            "import_ok": true,
            "root_path": sdk_root,
            "bin_path": sdk_bin,
            "resolved_libraries": [
                {"shortname": "amdhip64", "paths": [amdhip64]},
                {"shortname": "hipblas", "paths": [hipblas]},
            ],
        },
    }))
    .expect("failed to serialize runtime manifest");
    write_fixture(&registry.join(format!("{RUNTIME_KEY}.json")), &manifest);
}

#[given("the ComfyUI dependency install with uv fails")]
async fn uv_install_fails(world: &mut E2eWorld) {
    let uv = root(world)
        .join("comfyui-fixture")
        .join("uv-bin")
        .join(fixture_target_name("uv"));
    world.command_env.extend(install_fake_uv(&uv, 7, None));
    world
        .command_env
        .push(("ROCM_CLI_UV_BINARY", uv.into_os_string()));
}

#[given("the ComfyUI dependency install with uv prints progress and succeeds")]
async fn uv_install_prints_progress_and_succeeds(world: &mut E2eWorld) {
    let uv = root(world)
        .join("comfyui-fixture")
        .join("uv-bin")
        .join(fixture_target_name("uv"));
    world
        .command_env
        .extend(install_fake_uv(&uv, 0, Some("Resolved 3 packages")));
    world
        .command_env
        .push(("ROCM_CLI_UV_BINARY", uv.into_os_string()));

    // The success path runs past `uv` into `probe_comfyui`'s post-install GPU
    // check, which shells out to the runtime's Python a second time with two
    // path arguments (a generated probe script, then where to write its JSON
    // result) rather than `-c <script>` like the pre-install torch-stack probe.
    // The fixture Python the `Given` above installed already answers both
    // forms, so nothing more is needed here for `install()` to reach that
    // second call, unlike `comfyui-01`, which fails before reaching it.
}

/// The installed versions `comfyui-23`'s runtime reports for its torch stack. The
/// `triton` is the one vLLM's wheel requires; the torch beside it requires
/// [`TORCH_REQUIRED_TRITON`], which is the mismatch that made the ComfyUI
/// dependency install fail on a runtime with vLLM in it.
const RUNTIME_TORCH: &str = "2.14.0+rocm10.2.0";
const RUNTIME_TORCHVISION: &str = "0.29.2+rocm10.2.0";
const RUNTIME_TORCHAUDIO: &str = "2.11.1+rocm10.2.0";
const RUNTIME_TRITON: &str = "3.8.0+git669b31ac";
const TORCH_REQUIRED_TRITON: &str = "3.9.0+git0a6e13e6.rocm10.2.0";

/// Where the fake `uv` of `comfyui-23` appends the arguments of each call.
fn uv_call_log(world: &E2eWorld) -> PathBuf {
    root(world).join("comfyui-fixture").join("uv-calls.log")
}

#[given("the runtime holds torch 2.14.0 and a triton other than the one torch requires")]
async fn runtime_holds_foreign_triton(world: &mut E2eWorld) {
    assert_ne!(
        RUNTIME_TRITON, TORCH_REQUIRED_TRITON,
        "the scenario needs a triton torch does not require"
    );
    let versions = serde_json::json!({
        "torch": RUNTIME_TORCH,
        "torchvision": RUNTIME_TORCHVISION,
        "torchaudio": RUNTIME_TORCHAUDIO,
        "triton": RUNTIME_TRITON,
    });
    world
        .command_env
        .push(("FAKE_PYTHON_STACK_VERSIONS", versions.to_string().into()));
}

/// The requirement `comfyui-23`'s checkout adds to the one the pending-dependencies
/// Given plants, and the line the install log must then carry.
const TRITON_REQUIREMENT: &str = "triton>=3.0";

#[given("ComfyUI's requirements ask for a triton version")]
async fn comfyui_requirements_ask_for_triton(world: &mut E2eWorld) {
    let requirements = install_root(world)
        .join("apps")
        .join("comfyui")
        .join("source")
        .join("requirements.txt");
    let planted = std::fs::read_to_string(&requirements)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", requirements.display()));
    write_fixture(
        &requirements,
        &format!("{}\n{TRITON_REQUIREMENT}\n", planted.trim_end()),
    );
}

#[given("the ComfyUI dependency install with uv records its arguments and succeeds")]
async fn uv_install_records_arguments_and_succeeds(world: &mut E2eWorld) {
    let uv = root(world)
        .join("comfyui-fixture")
        .join("uv-bin")
        .join(fixture_target_name("uv"));
    world.command_env.extend(install_fake_uv(&uv, 0, None));
    world
        .command_env
        .push(("ROCM_CLI_UV_BINARY", uv.into_os_string()));
    world
        .command_env
        .push(("FAKE_UV_LOG", uv_call_log(world).into_os_string()));
}

#[when("the user installs ComfyUI")]
async fn install_comfyui(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::COMFYUI,
            cmd::comfyui::INSTALL,
            "--runtime-id",
            RUNTIME_KEY,
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI fails and names the install log it wrote")]
async fn cli_names_install_log(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let rc = world.cli_rc.unwrap_or(0);
    assert!(
        rc != 0,
        "expected `rocm comfyui install` to fail, got rc={rc}\nstderr:\n{stderr}"
    );

    let logs_dir = install_root(world)
        .join("apps")
        .join("comfyui")
        .join("logs");
    let entries: Vec<_> = std::fs::read_dir(&logs_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", logs_dir.display()))
        .map(|entry| entry.expect("failed to read log dir entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("install-"))
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("log"))
        })
        .collect();
    assert!(
        entries.len() == 1,
        "expected exactly one install log under {}, found {entries:?}",
        logs_dir.display()
    );
    let log_path = entries[0].display().to_string();

    assert!(
        stderr.contains("install ComfyUI dependencies: uv exited with"),
        "expected the uv-failure message in stderr, got:\n{stderr}"
    );
    assert!(
        stderr.contains(&log_path),
        "expected stderr to name the install log {log_path}, got:\n{stderr}"
    );
}

#[then("the CLI succeeds and shows the install progress")]
async fn cli_succeeds_and_shows_progress(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let rc = world.cli_rc.unwrap_or(-1);
    assert!(
        rc == 0,
        "expected `rocm comfyui install` to succeed, got rc={rc}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    // This is the non-TTY fallback under test: the `AnimatedSpinner` is a
    // no-op off a terminal, so `uv`'s own stdout must be the thing that
    // proves the install wasn't silent for its whole run.
    assert!(
        stdout.contains("Resolved 3 packages"),
        "expected uv's progress output to be streamed through to stdout, got:\n{stdout}"
    );
}

#[then("the CLI succeeds")]
async fn cli_succeeds(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let rc = world.cli_rc.unwrap_or(-1);
    assert!(
        rc == 0,
        "expected the ComfyUI install to succeed, got rc={rc}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// The value following `flag` in the arguments of the one `uv pip install` call.
/// `fake-uv` logs its arguments joined with spaces, so this assumes no argument
/// holds one, which the scenario's own folders do not.
fn uv_flag_value(call: &str, flag: &str) -> Option<String> {
    let mut words = call.split(' ');
    words.find(|word| *word == flag)?;
    words.next().map(str::to_owned)
}

#[then(
    "uv was told to hold the runtime's torch stack and take its installed triton as torch's requirement"
)]
async fn uv_told_to_take_installed_triton(world: &mut E2eWorld) {
    let log = uv_call_log(world);
    let calls = std::fs::read_to_string(&log)
        .unwrap_or_else(|e| panic!("the fake uv logged no call to {}: {e}", log.display()));
    let installs: Vec<&str> = calls
        .lines()
        .filter(|line| line.starts_with("pip install "))
        .collect();
    assert_eq!(
        installs.len(),
        1,
        "expected one `uv pip install` call, got:\n{calls}"
    );

    // What the CLI left on disk for `uv` to read, and that `uv` was pointed at it.
    let read_pin_file = |flag: &str| -> String {
        let path = uv_flag_value(installs[0], flag)
            .unwrap_or_else(|| panic!("`uv pip install` was given no {flag}: {}", installs[0]));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read the {flag} file {path}: {e}"))
    };
    assert_eq!(
        read_pin_file("--constraint"),
        format!(
            "torch=={RUNTIME_TORCH}\ntorchvision=={RUNTIME_TORCHVISION}\ntorchaudio=={RUNTIME_TORCHAUDIO}\n"
        ),
        "the torch stack must stay pinned to what the runtime holds"
    );
    assert_eq!(
        read_pin_file("--override"),
        format!("triton=={RUNTIME_TRITON}\n"),
        "torch's requirement for triton must be replaced by the installed one, never the \
         {TORCH_REQUIRED_TRITON} torch asks for"
    );
}

#[then("the install log records the requirement the override replaced")]
async fn install_log_records_overridden_requirement(world: &mut E2eWorld) {
    let logs_dir = install_root(world)
        .join("apps")
        .join("comfyui")
        .join("logs");
    let logs: Vec<PathBuf> = std::fs::read_dir(&logs_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", logs_dir.display()))
        .map(|entry| entry.expect("failed to read log dir entry").path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("install-"))
        })
        .collect();
    assert_eq!(
        logs.len(),
        1,
        "expected exactly one install log under {}, found {logs:?}",
        logs_dir.display()
    );
    let log = std::fs::read_to_string(&logs[0])
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", logs[0].display()));
    let expected = format!("ComfyUI's requirements name {TRITON_REQUIREMENT};");
    assert!(
        log.contains(&expected),
        "expected the install log to say {expected:?}, got:\n{log}"
    );
}

/// The `folder:` line `install` and `status` both print names this
/// directory, not the runtime root or the bare app root; the fixture
/// plants only `requirements.txt` here (production also has `main.py`).
fn expected_comfyui_folder_line(world: &E2eWorld) -> String {
    let source_dir = install_root(world)
        .join("apps")
        .join("comfyui")
        .join("source");
    format!("  folder: {}\n", source_dir.display())
}

#[then("the install output's folder: line names the ComfyUI source checkout")]
async fn install_folder_line_names_source_checkout(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let expected = expected_comfyui_folder_line(world);
    assert!(
        stdout.contains(&expected),
        "expected install output to contain {expected:?}, got:\n{stdout}"
    );
}

#[when("the user checks ComfyUI status")]
async fn user_checks_comfyui_status(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("status names the same ComfyUI source folder as the install")]
async fn status_names_same_comfyui_source_folder(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let rc = world.cli_rc.unwrap_or(-1);
    let expected = expected_comfyui_folder_line(world);
    assert!(
        rc == 0,
        "expected `rocm comfyui status` to succeed, got rc={rc}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains(&expected),
        "expected status output to contain {expected:?}, got:\n{stdout}"
    );
}

#[given("two ready ROCm runtimes and no active default")]
async fn plant_two_ready_runtimes(world: &mut E2eWorld) {
    // No `active.json` and no `activate` step: with two ready runtimes and no
    // configured default, the CLI must refuse to guess rather than auto-select.
    let data = data_dir(world);
    for key in RUNTIME_KEYS {
        plant_ready_runtime(&data, key);
    }
}

#[when("the user installs ComfyUI without choosing a runtime")]
async fn install_comfyui_without_runtime(world: &mut E2eWorld) {
    // On a real runtime this installs ComfyUI's dependencies and takes minutes;
    // the heartbeat speaks only after eight seconds of silence, so the quick
    // installs against a planted runtime print nothing.
    let _heartbeat = rocm_core::step_progress::StepProgress::start("rocm comfyui install");
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::COMFYUI, cmd::comfyui::INSTALL]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Runs the `install command:` line of the preview in `world.cli_output`, as a
/// user would copy it: every word after `rocm` is an argument. The runtime key
/// planted for these scenarios needs no shell quoting, so splitting on
/// whitespace is the whole parse; the first word is checked so a line in
/// another shape fails here rather than running something else.
#[when("the user runs the install command the preview printed")]
async fn run_the_install_command_the_preview_printed(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let line = stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("install command:"))
        .unwrap_or_else(|| panic!("the preview printed no install command:\n{stdout}"));
    let words: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(
        words.first().copied(),
        Some("rocm"),
        "the printed command should start with `rocm`: {line}"
    );
    assert!(
        words.contains(&"--runtime-id") && !words.contains(&"--dry-run"),
        "the printed command should name its runtime and not preview: {line}"
    );
    let (stdout, stderr, rc) = crate::run_rocm(world, &words[1..]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("ComfyUI install is refused as ambiguous")]
async fn comfyui_install_refused(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected a non-zero refusal, got rc={:?}\n{text}",
        world.cli_rc
    );
    assert!(
        text.contains("Multiple ROCm runtimes are ready"),
        "expected the ambiguity refusal, got:\n{text}"
    );
}

#[then("the refusal offers the /runtimes picker")]
async fn refusal_offers_runtimes_picker(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert!(
        text.contains("/runtimes"),
        "refusal should point to the TUI `/runtimes` picker, got:\n{text}"
    );
}

#[then("the refusal names the --runtime-id flag")]
async fn refusal_names_runtime_id(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert!(
        text.contains("--runtime-id"),
        "refusal should name the `--runtime-id` flag, got:\n{text}"
    );
}

#[then("the refusal names rocm runtimes activate")]
async fn refusal_names_activate(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert!(
        text.contains("rocm runtimes activate"),
        "refusal should name the durable `rocm runtimes activate` remedy, got:\n{text}"
    );
}

#[then("the refusal lists both runtime keys")]
async fn refusal_lists_both_keys(world: &mut E2eWorld) {
    let text = refusal_text(world);
    for key in RUNTIME_KEYS {
        assert!(
            text.contains(key),
            "refusal should list runtime key `{key}`, got:\n{text}"
        );
    }
}

// --- comfyui-15: the install finds the runtime setup created ---

/// The one runtime `comfyui-15` plants. Not in [`RUNTIME_KEYS`], which are the
/// two the ambiguity scenario needs.
const SETUP_RUNTIME_KEY: &str = "e2e-setup-created-runtime";

fn registry_dir(world: &E2eWorld) -> PathBuf {
    data_dir(world).join("runtimes").join("registry")
}

#[given("a ready ROCm runtime that setup created and the registry has forgotten")]
async fn plant_runtime_setup_created_and_registry_forgot(world: &mut E2eWorld) {
    let data = data_dir(world);
    let manifest = plant_ready_runtime_tree(&data, SETUP_RUNTIME_KEY);
    let install_root = data.join("runtimes").join("roots").join(SETUP_RUNTIME_KEY);
    // The install tree's own copy of its manifest is what makes the registry
    // entry recoverable. Without it recovery finds nothing to restore and the
    // scenario would pass or fail for the wrong reason.
    write_fixture(
        &install_root.join(".rocm-cli-runtime.json"),
        &serde_json::to_string_pretty(&manifest).expect("manifest serialises"),
    );
    // Black-box: plain JSON matching the CLI's on-disk config schema. `setup`
    // naming the folder is what lets recovery find the tree; there is no
    // registry entry, and that is the state under test.
    write_fixture(
        &root(world).join("config").join("config.json"),
        &serde_json::to_string_pretty(&serde_json::json!({
            "setup": { "therock_venv": install_root.display().to_string() },
        }))
        .expect("config serialises"),
    );
    assert!(
        !registry_dir(world)
            .join(format!("{SETUP_RUNTIME_KEY}.json"))
            .exists(),
        "the registry must start without the runtime for this scenario to mean anything"
    );
}

#[when("the user previews a ComfyUI install without choosing a runtime")]
async fn preview_comfyui_install_without_runtime(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::COMFYUI, cmd::comfyui::INSTALL, "--dry-run"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the preview selects that runtime")]
async fn preview_selects_setup_runtime(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the preview should succeed, got:\n{text}"
    );
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert!(
        stdout.lines().any(|line| line.contains("install command:")
            && line.contains(&format!("--runtime-id {SETUP_RUNTIME_KEY}"))),
        "the preview should name the runtime setup created in its install command, got:\n{text}"
    );
}

#[then("the runtime registry has an entry for it again")]
async fn registry_has_the_setup_runtime_again(world: &mut E2eWorld) {
    let entry = registry_dir(world).join(format!("{SETUP_RUNTIME_KEY}.json"));
    assert!(
        entry.is_file(),
        "selecting the runtime setup created should have written {} back",
        entry.display()
    );
}

/// A preview promises not to change files, and the registry entry is a file: the
/// runtime it named is not registered by having been previewed.
#[then("the runtime registry still has no entry for it")]
async fn registry_still_lacks_the_setup_runtime(world: &mut E2eWorld) {
    let entry = registry_dir(world).join(format!("{SETUP_RUNTIME_KEY}.json"));
    assert!(
        !entry.exists(),
        "a `--dry-run` preview must not write {}",
        entry.display()
    );
}

#[given("a ComfyUI checkout that needs nothing beyond the runtime's torch stack")]
async fn comfyui_checkout_needing_no_dependencies(world: &mut E2eWorld) {
    let source_dir = data_dir(world)
        .join("runtimes")
        .join("roots")
        .join(SETUP_RUNTIME_KEY)
        .join("apps")
        .join("comfyui")
        .join("source");
    // Every ComfyUI release has a `main.py`. The requirements name only the
    // torch stack the runtime provides, which the install filters out, so it
    // reaches no package index.
    write_fixture(&source_dir.join("main.py"), "");
    write_fixture(
        &source_dir.join("requirements.txt"),
        "torch==2.4.0\ntorchvision==0.19.0\ntorchaudio==2.4.0\n",
    );
}

/// What stands where the registry directory should be for `comfyui-18`. A plain
/// file stops every user, an administrator included, from creating the registry,
/// where a read-only directory would not stop `root`.
const UNWRITABLE_REGISTRY_CONTENTS: &str = "not a directory";

#[given("the runtime registry cannot be written")]
async fn runtime_registry_cannot_be_written(world: &mut E2eWorld) {
    let registry = registry_dir(world);
    assert!(
        !registry.exists(),
        "the registry must not exist yet for this step to mean anything"
    );
    write_fixture(&registry, UNWRITABLE_REGISTRY_CONTENTS);
}

/// The failing install names the entry it could not restore, so the user learns
/// why, and is not told that setup left no runtime: the runtime exists, and the
/// preview just named it.
#[then("the install is refused because the runtime's registry entry could not be restored")]
async fn install_refused_for_the_registry_entry(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert!(
        world.cli_rc.is_some_and(|rc| rc != 0),
        "the install should fail when the registry cannot take the runtime back, got:\n{text}"
    );
    assert!(
        text.contains(&format!(
            "failed to restore setup runtime `{SETUP_RUNTIME_KEY}`"
        )),
        "the failure should name the runtime whose entry could not be restored, got:\n{text}"
    );
    assert!(
        !text.contains("Install ROCm first"),
        "the failure must not tell the user to install ROCm when setup left a runtime, got:\n{text}"
    );
}

#[then("the runtime registry is as it was")]
async fn runtime_registry_is_as_it_was(world: &mut E2eWorld) {
    let registry = registry_dir(world);
    assert_eq!(
        std::fs::read_to_string(&registry).ok().as_deref(),
        Some(UNWRITABLE_REGISTRY_CONTENTS),
        "a failed restore must leave {} as it found it",
        registry.display()
    );
}

#[then("the install uses the runtime setup created")]
async fn install_uses_the_setup_runtime(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the install should succeed, got:\n{text}"
    );
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert!(
        stdout.contains("action: install") && stdout.contains("ROCm runtime: 7.13.0"),
        "the install should report the runtime setup created, got:\n{text}"
    );
}

// --- comfyui-19: an unusable setup runtime beside a ready registered one ---

/// The setup runtime `comfyui-19` plants and breaks. Not [`SETUP_RUNTIME_KEY`],
/// so the two scenarios cannot be mistaken for each other in a failure.
const STALE_SETUP_RUNTIME_KEY: &str = "e2e-stale-setup-runtime";

#[given("a ready ROCm runtime in the registry")]
async fn plant_one_registered_ready_runtime(world: &mut E2eWorld) {
    plant_ready_runtime(&data_dir(world), RUNTIME_KEY);
}

#[given("a setup folder whose runtime is no longer usable")]
async fn plant_setup_folder_with_an_unusable_runtime(world: &mut E2eWorld) {
    let data = data_dir(world);
    let manifest = plant_ready_runtime_tree(&data, STALE_SETUP_RUNTIME_KEY);
    let install_root = data
        .join("runtimes")
        .join("roots")
        .join(STALE_SETUP_RUNTIME_KEY);
    write_fixture(
        &install_root.join(".rocm-cli-runtime.json"),
        &serde_json::to_string_pretty(&manifest).expect("manifest serialises"),
    );
    write_fixture(
        &root(world).join("config").join("config.json"),
        &serde_json::to_string_pretty(&serde_json::json!({
            "setup": { "therock_venv": install_root.display().to_string() },
        }))
        .expect("config serialises"),
    );
    // The interpreter is what the readiness check needs and what goes missing
    // when a setup folder goes stale. Without removing it this runtime would be
    // a second ready one and the scenario would assert the wrong thing.
    let python = manifest["python_executable"]
        .as_str()
        .expect("the planted manifest records an interpreter");
    std::fs::remove_file(python).unwrap_or_else(|e| panic!("failed to remove {python}: {e}"));
}

#[then("the preview selects the registered runtime")]
async fn preview_selects_the_registered_runtime(world: &mut E2eWorld) {
    let text = refusal_text(world);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the preview should succeed, got:\n{text}"
    );
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert!(
        stdout.lines().any(|line| line.contains("install command:")
            && line.contains(&format!("--runtime-id {RUNTIME_KEY}"))),
        "the preview should name the registered runtime in its install command, got:\n{text}"
    );
    // The recovery error names the runtime ("setup runtime `<key>` ... is not
    // usable"); other output can say "not usable" about something else, such as
    // the Python the install prepares.
    assert!(
        !text.contains(STALE_SETUP_RUNTIME_KEY),
        "the unusable setup runtime must not be reported while another runtime is ready, got:\n{text}"
    );
}

#[then("the runtime registry holds only the registered runtime")]
async fn registry_holds_only_the_registered_runtime(world: &mut E2eWorld) {
    let mut names: Vec<String> = std::fs::read_dir(registry_dir(world))
        .unwrap_or_else(|e| panic!("the registry should be readable: {e}"))
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![format!("{RUNTIME_KEY}.json")],
        "the unusable setup runtime must not be written into the registry"
    );
}

/// Pacing knobs for `comfyui-04`'s download server, mirroring
/// `therock_steps.rs`'s `PACED_TARBALL_*` constants: large enough that several
/// chunk boundaries land before the transfer completes, slow enough per chunk
/// that the PTY's poll cadence reliably samples an intermediate frame. Smaller
/// than TheRock's tarball fixture since there is no extraction phase here to
/// also keep observable — only the download needs to take a moment.
const PACED_ARCHIVE_PAYLOAD_BYTES: usize = 8_000_000;
const PACED_ARCHIVE_CHUNK_BYTES: usize = 650_000;
const PACED_ARCHIVE_CHUNK_DELAY: Duration = Duration::from_millis(150);
/// Wait budget for this scenario's PTY assertions, matching
/// `therock_steps.rs`'s file-local `PTY_SCREEN_TIMEOUT` convention.
const PTY_SCREEN_TIMEOUT: Duration = Duration::from_secs(30);

#[given("a paced ComfyUI source archive fixture")]
async fn paced_comfyui_source_archive_fixture(world: &mut E2eWorld) {
    let data = data_dir(world);
    // `probe_comfyui`'s post-install GPU check runs unconditionally in
    // `install()`, regardless of whether the `uv` block ran, so the runtime's
    // stub Python must answer it — `plant_ready_runtime`'s `fake-python`
    // stand-in already does, answering both invocation forms. This scenario's
    // requirements.txt (torch-stack only, below) empties the dependency list
    // and skips the `-c` probe, but the stand-in answers it anyway for parity
    // with the other fixtures.
    plant_ready_runtime(&data, RUNTIME_KEY);

    // Build a real `.tar.gz`: one top-level directory holding a
    // `requirements.txt` naming only the torch stack, so `install()`'s
    // dependency filter empties the spec list and skips `uv` entirely — this
    // scenario is about the download spinner, not the dependency install.
    // Padded with high-entropy filler (`deterministic_payload`) so the paced
    // server has enough incompressible bytes to stream in more than one
    // chunk.
    let build_dir = root(world).join("comfyui-fixture").join("archive-build");
    let source_dir = build_dir.join("ComfyUI-master");
    std::fs::create_dir_all(&source_dir).expect("failed to create ComfyUI source directory");
    // Every ComfyUI release has it; a reinstall refuses an archive without one.
    write_fixture(&source_dir.join("main.py"), "");
    write_fixture(
        &source_dir.join("requirements.txt"),
        "torch==2.4.0\ntorchvision==0.19.0\ntorchaudio==2.4.0\n",
    );
    std::fs::write(
        source_dir.join("payload.bin"),
        deterministic_payload(PACED_ARCHIVE_PAYLOAD_BYTES),
    )
    .expect("failed to write archive filler payload");
    let contents = build_gzip_tarball(&build_dir, "comfyui-source.tar.gz", "ComfyUI-master").await;

    let served = root(world).join("comfyui-fixture").join("archive-serve");
    std::fs::create_dir_all(&served).expect("failed to create the archive fixture serve root");
    world.paced_download_server = Some(PacedDownloadServer::start(
        &served,
        "archive/comfyui-source.tar.gz",
        contents,
        PACED_ARCHIVE_CHUNK_BYTES,
        PACED_ARCHIVE_CHUNK_DELAY,
    ));
    let base = world
        .paced_download_server
        .as_ref()
        .expect("paced download server was just started")
        .base_url();
    world.command_env.push((
        "ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE",
        format!("{base}/archive/comfyui-source.tar.gz").into(),
    ));
    // This planted runtime would otherwise make the install's startup update
    // check run first, ahead of the download this scenario observes: on a slow
    // network the check's package-index requests can each take their full wait,
    // and on the ROCm 10 layout it also runs a `uv` that is installed (it never
    // fetches one), before the install starts, which eats into
    // `PTY_SCREEN_TIMEOUT`.
    disable_startup_update_check(world);
}

#[when("the user installs ComfyUI under a real terminal")]
async fn install_comfyui_under_pty(world: &mut E2eWorld) {
    let mut session = TuiSession::spawn(
        world,
        &[
            cmd::COMFYUI,
            cmd::comfyui::INSTALL,
            "--runtime-id",
            RUNTIME_KEY,
        ],
    )
    .unwrap_or_else(|e| panic!("failed to spawn `rocm comfyui install` under a pty: {e}"));
    // The completion report is only ~10 lines today, safely inside the default
    // 24-row screen — which is all `screen_text` reads, the retained scrollback
    // behind it being visible only through `transcript_text` — but nothing
    // guards against that
    // growing and silently turning `assert_comfyui_spinner_line_cleared`'s
    // negative check into a tautology, the same trap `therock_steps.rs`'s
    // identical check hit once its own (much longer) summary was added. Grow
    // rows now, matching that fix, rather than waiting for it to recur here.
    //
    // As in `therock_steps.rs`: issued right after spawn with no
    // synchronization point, on the assumption that the child's fork/exec
    // and first repaint take longer than this resize call.
    session
        .grow_rows(60)
        .unwrap_or_else(|e| panic!("failed to grow the pty's row count: {e}"));
    world.tui = Some(session);
}

#[then("the terminal shows an intermediate ComfyUI download progress frame")]
async fn assert_intermediate_comfyui_download_progress_frame(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the ComfyUI install");
    session
        .assert_intermediate_download_progress_frame("the ComfyUI install", PTY_SCREEN_TIMEOUT)
        .await;
}

#[then("the ComfyUI install exits cleanly")]
async fn assert_comfyui_install_exits_cleanly(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_mut()
        .expect("no pty session for the ComfyUI install");
    session
        .assert_exits_cleanly("the ComfyUI install", PTY_SCREEN_TIMEOUT)
        .await;
}

#[then("the final terminal screen shows no ComfyUI download spinner line")]
async fn assert_comfyui_spinner_line_cleared(world: &mut E2eWorld) {
    let session = world
        .tui
        .as_ref()
        .expect("no pty session for the ComfyUI install");
    let screen = session.screen_text();
    assert!(
        !screen.contains("Fetching ComfyUI source archive"),
        "download spinner line was not cleared on completion:\n{screen}"
    );
}

/// The user's own content in a used ComfyUI install, relative to `source/`:
/// one file in each entry a reinstall keeps.
const USER_FILES: [(&str, &str); 9] = [
    ("models/checkpoints/my-model.safetensors", "user model"),
    ("user/default/workflows/my-workflow.json", "user workflow"),
    ("output/ComfyUI_00001_.png", "user image"),
    ("input/my-upload.png", "user upload"),
    ("custom_nodes/my-node/__init__.py", "user node"),
    ("datasets/my-set/0001.png", "user dataset"),
    ("extra_model_paths.yaml", "user model paths"),
    // No ComfyUI release ships these; a reinstall leaves them where they are.
    (".git/HEAD", "ref: refs/heads/master"),
    ("styles.csv", "user styles"),
];

/// The kept-entries list the CLI prints, in its order.
const KEPT_LIST: &str =
    "models, user, output, input, custom_nodes, datasets, extra_model_paths.yaml";

/// The entries no release shipped, as the CLI lists them.
const LEFT_IN_PLACE_LIST: &str = ".git, styles.csv";

/// `source/` of the ComfyUI install that belongs to the planted runtime.
fn comfyui_source_dir(world: &E2eWorld) -> PathBuf {
    data_dir(world)
        .join("runtimes")
        .join("roots")
        .join(RUNTIME_KEY)
        .join("apps")
        .join("comfyui")
        .join("source")
}

fn assert_user_files_intact(world: &E2eWorld) {
    let source = comfyui_source_dir(world);
    for (relative, contents) in USER_FILES {
        let path = source.join(relative);
        assert_eq!(
            std::fs::read_to_string(&path).ok().as_deref(),
            Some(contents),
            "the user's {} must survive the reinstall",
            path.display()
        );
    }
}

/// `run_rocm_with_scenario_env` consumes `command_env`; a scenario that runs
/// `rocm` more than once (`comfyui-08`) needs the archive-URL override on
/// every run, or a later run would fetch the real ComfyUI from the network.
fn run_keeping_scenario_env(world: &mut E2eWorld, args: &[&str]) -> (String, String, i32) {
    let saved = world.save_scenario_env();
    let result = crate::run_rocm_with_scenario_env(world, args);
    world.restore_scenario_env(saved);
    result
}

fn run_comfyui_reinstall(world: &mut E2eWorld, extra: &[&str]) {
    let mut args = vec![
        cmd::COMFYUI,
        cmd::comfyui::INSTALL,
        "--runtime-id",
        RUNTIME_KEY,
        "--reinstall",
    ];
    args.extend_from_slice(extra);
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[given("a ComfyUI install holding the user's models, workflows, images and custom nodes")]
async fn used_comfyui_install(world: &mut E2eWorld) {
    let data = data_dir(world);
    plant_ready_runtime(&data, RUNTIME_KEY);
    let source = comfyui_source_dir(world);
    for (relative, contents) in [
        ("main.py", "old release"),
        ("requirements.txt", "torch\n"),
        ("comfy/dropped_upstream.py", "old release"),
    ]
    .into_iter()
    .chain(USER_FILES)
    {
        write_fixture(&source.join(relative), contents);
    }
    disable_startup_update_check(world);
}

/// Keeps the CLI's startup update check from running in this scenario.
///
/// With a runtime installed, a scenario's first `rocm` call otherwise runs the
/// check for the planted runtime: a search for a Python on `PATH` and
/// package-index requests, each of which waits up to 2s on a slow network (on
/// the ROCm 10 layout it also runs a `uv` that is installed, but never fetches
/// one). While it runs
/// it blocks the thread cucumber polls every other scenario from (#661). A
/// scenario that waits for the install's own output under a deadline
/// (`comfyui-04`'s download spinner) would spend part of that deadline inside
/// the check instead. Nothing here is about updates.
///
/// This is `command_env`, so it reaches the two ways these scenarios run `rocm`
/// that apply it: `run_keeping_scenario_env` (through
/// `run_rocm_with_scenario_env` in `tests/e2e.rs`, which reads `command_env`;
/// the wrapper restores it afterwards) and `TuiSession::spawn` in
/// `tests/e2e/tui_driver.rs` (through `spawn_binary_with_env`, which overlays
/// `command_env` onto the child and leaves it in place). It does not reach
/// plain `run_rocm` or `run_rocm_ok`, which ignore `command_env`.
pub(crate) fn disable_startup_update_check(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1".into()));
}

/// Serves a small release archive. Its `requirements.txt` names only the
/// torch stack, so the dependency install is filtered down to nothing and
/// skipped — this scenario is about the swap, not the `uv` step.
async fn serve_comfyui_release(world: &mut E2eWorld, served_path: &str, extra: &[(&str, &str)]) {
    serve_comfyui_release_with(world, served_path, extra, true, || {}).await;
}

/// [`serve_comfyui_release`], without `main.py` unless `ships_main_py`, and
/// running `on_request` when the release is requested, before any of it is
/// sent.
async fn serve_comfyui_release_with(
    world: &mut E2eWorld,
    served_path: &str,
    extra: &[(&str, &str)],
    ships_main_py: bool,
    on_request: impl Fn() + Send + Sync + 'static,
) {
    let build_dir = root(world).join("comfyui-fixture").join("release-build");
    let release = build_dir.join("ComfyUI-master");
    for (relative, contents) in [
        ("main.py", "new release"),
        ("requirements.txt", "torch==2.4.0\n"),
        ("models/checkpoints/put_checkpoints_here", ""),
        ("output/_output_images_will_be_put_here", ""),
        ("custom_nodes/websocket_image_save.py", "new release"),
        ("comfy/added_upstream.py", "new release"),
    ]
    .iter()
    .chain(extra)
    {
        write_fixture(&release.join(relative), contents);
    }
    if !ships_main_py {
        std::fs::remove_file(release.join("main.py")).expect("main.py was just written");
    }
    let contents = build_gzip_tarball(&build_dir, "comfyui-release.tar.gz", "ComfyUI-master").await;
    let served = root(world).join("comfyui-fixture").join("release-serve");
    std::fs::create_dir_all(&served).expect("failed to create the archive fixture serve root");
    world.paced_download_server = Some(PacedDownloadServer::start_with_on_request(
        &served,
        "archive/comfyui-release.tar.gz",
        contents,
        1 << 20,
        Duration::ZERO,
        on_request,
    ));
    let base = world
        .paced_download_server
        .as_ref()
        .expect("archive server was just started")
        .base_url();
    world.command_env.push((
        "ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE",
        format!("{base}/{served_path}").into(),
    ));
}

#[given("a newer ComfyUI release is available to download")]
async fn newer_comfyui_release(world: &mut E2eWorld) {
    serve_comfyui_release(world, "archive/comfyui-release.tar.gz", &[]).await;
}

/// A well-formed archive laid out like a release, but with no `main.py`: not
/// ComfyUI, or a layout this CLI does not know.
#[given("the newer ComfyUI release offered for download has no main.py")]
async fn comfyui_release_without_main_py(world: &mut E2eWorld) {
    serve_comfyui_release_with(world, "archive/comfyui-release.tar.gz", &[], false, || {}).await;
}

#[then("the reinstall fails saying the download is not a ComfyUI release, and does not keep it")]
async fn reinstall_rejects_non_comfyui_download(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected the reinstall to fail\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("is not a ComfyUI release") && stderr.contains("main.py"),
        "the failure must say the download is not a ComfyUI release, got:\n{stderr}"
    );
    // Nothing was changed, so no command is named to finish anything.
    assert!(!stderr.contains("rocm comfyui install"), "{stderr}");
    let app_root = comfyui_source_dir(world)
        .parent()
        .expect("source has a parent")
        .to_path_buf();
    assert!(
        !app_root
            .join("downloads")
            .join("ComfyUI-master.tar.gz")
            .exists(),
        "the rejected download must not be kept for the next attempt"
    );
    assert!(
        !comfyui_source_dir(world)
            .join(".rocm-cli-reinstall-in-progress")
            .exists(),
        "no reinstall was started, so none is left unfinished"
    );
    assert_staging_folder_empty(world);
}

#[given("the ComfyUI release download fails")]
async fn comfyui_release_download_fails(world: &mut E2eWorld) {
    // The server is up but the archive is not at this path: a 404, which the
    // downloader does not retry.
    serve_comfyui_release(world, "archive/missing.tar.gz", &[]).await;
}

#[when("the user reinstalls ComfyUI")]
async fn reinstall_comfyui(world: &mut E2eWorld) {
    run_comfyui_reinstall(world, &[]);
}

#[when("the user previews reinstalling ComfyUI")]
async fn preview_comfyui_reinstall(world: &mut E2eWorld) {
    run_comfyui_reinstall(world, &["--dry-run"]);
}

#[then("the reinstall reports the user's folders as kept and they still hold the user's files")]
async fn reinstall_reports_and_keeps(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "expected the reinstall to succeed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    // The claim and the state it describes, asserted together.
    assert_user_files_intact(world);
    assert!(
        stdout.contains(&format!("  kept: {KEPT_LIST}\n")),
        "the reinstall must name what it kept, got:\n{stdout}"
    );
    assert!(
        stdout.contains(&format!("  left in place: {LEFT_IN_PLACE_LIST}\n")),
        "the reinstall must name what it left alone, got:\n{stdout}"
    );
}

#[then("ComfyUI's code is the newer release")]
async fn comfyui_code_is_newer_release(world: &mut E2eWorld) {
    let source = comfyui_source_dir(world);
    assert_eq!(
        std::fs::read_to_string(source.join("main.py"))
            .ok()
            .as_deref(),
        Some("new release")
    );
    assert!(
        !source.join("comfy/dropped_upstream.py").exists(),
        "code the new release does not ship must be gone"
    );
    assert_staging_folder_empty(world);
}

/// Nothing is left in the staging folder (`<app>/extract`) the release is
/// unpacked into before it is installed.
fn assert_staging_folder_empty(world: &E2eWorld) {
    let extract = comfyui_source_dir(world)
        .parent()
        .expect("source has a parent")
        .join("extract");
    let left: Vec<_> = match std::fs::read_dir(&extract) {
        Ok(entries) => entries
            .map(|entry| entry.expect("dir entry").file_name())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => panic!("failed to read {}: {error}", extract.display()),
    };
    assert!(
        left.is_empty(),
        "the staging folder must be emptied once the release is installed: {left:?}"
    );
}

/// What the release the planted install came from shipped, as rocm-cli
/// records it when it installs one.
const INSTALLED_RELEASE_RECORD: &str = "comfy\nmain.py\nrequirements.txt";

#[given("the user keeps an app folder there that the installed ComfyUI release did not ship")]
async fn user_app_folder(world: &mut E2eWorld) {
    let source = comfyui_source_dir(world);
    write_fixture(&source.join("app/settings.json"), "user app");
    write_fixture(
        &source.join(".rocm-cli-release-entries"),
        INSTALLED_RELEASE_RECORD,
    );
}

#[given("a newer ComfyUI release that ships an app folder is available to download")]
async fn newer_comfyui_release_with_app(world: &mut E2eWorld) {
    serve_comfyui_release(
        world,
        "archive/comfyui-release.tar.gz",
        &[("app/__init__.py", "new release")],
    )
    .await;
}

#[then(
    "the reinstall reports the user's app folder as set aside and it still holds the user's files"
)]
async fn reinstall_reports_set_aside(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let renamed = stdout
        .lines()
        .find_map(|line| line.strip_prefix("  set aside: app (now "))
        .and_then(|rest| rest.strip_suffix(')'))
        .unwrap_or_else(|| panic!("the reinstall must say where the user's app/ went:\n{stdout}"));
    assert!(
        renamed.starts_with("app.rocm-cli-kept-") && !renamed.contains('/'),
        "unexpected set-aside name {renamed:?}"
    );
    // The claim and the state it describes, asserted together.
    let source = comfyui_source_dir(world);
    assert_eq!(
        std::fs::read_to_string(source.join(renamed).join("settings.json"))
            .ok()
            .as_deref(),
        Some("user app"),
        "the folder the reinstall names must hold the user's files"
    );
    assert_eq!(
        std::fs::read_to_string(source.join("app/__init__.py"))
            .ok()
            .as_deref(),
        Some("new release"),
        "the new release's app/ is installed under its own name"
    );
    assert!(
        !source.join("app/settings.json").exists(),
        "the release's app/ must not be mixed with the user's"
    );
}

#[then("the reinstall lists the code it replaced")]
async fn reinstall_lists_replaced(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    // The planted install predates the release record, so the entries named
    // like the new release's code are replaced, and listed.
    assert!(
        stdout.contains("  replaced: comfy, main.py, requirements.txt\n"),
        "the reinstall must list what it replaced, got:\n{stdout}"
    );
    let source = comfyui_source_dir(world);
    assert_eq!(
        std::fs::read_to_string(source.join("requirements.txt"))
            .ok()
            .as_deref(),
        Some("torch==2.4.0\n"),
        "requirements.txt is listed as replaced, so it is the new release's"
    );
    assert!(!source.join("comfy/dropped_upstream.py").exists());
}

#[then("the reinstall fails")]
async fn comfyui_reinstall_fails(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected the reinstall to fail\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("404"),
        "expected the failed download in stderr, got:\n{stderr}"
    );
    // Nothing was changed, so no command is named to finish anything.
    assert!(!stderr.contains("rocm comfyui install"), "{stderr}");
}

#[then("the existing ComfyUI code and the user's files are untouched")]
async fn existing_comfyui_untouched(world: &mut E2eWorld) {
    let source = comfyui_source_dir(world);
    assert_eq!(
        std::fs::read_to_string(source.join("main.py"))
            .ok()
            .as_deref(),
        Some("old release"),
        "the existing ComfyUI code must be left in place"
    );
    assert!(source.join("comfy/dropped_upstream.py").is_file());
    assert_user_files_intact(world);
}

#[then("the preview says the ComfyUI code is replaced and names the kept folders")]
async fn preview_names_replaced_and_kept(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(0), "dry run failed:\n{stdout}");
    let source = comfyui_source_dir(world);
    assert!(
        stdout.contains(&format!(
            "  reinstall: replaces the ComfyUI code in {}\n",
            source.display()
        )),
        "the preview must say what is replaced, got:\n{stdout}"
    );
    assert!(
        stdout.contains(&format!("  keeps: {KEPT_LIST}\n")),
        "the preview must name what is kept, got:\n{stdout}"
    );
    // No reinstall was interrupted here, so the preview claims none was.
    assert!(
        !stdout.contains("interrupted"),
        "the preview must not claim an interrupted reinstall, got:\n{stdout}"
    );
    // Every folder the preview promises to keep exists in this install, so
    // the promise is about real content (the dry run itself changes nothing;
    // `comfyui-05` proves a real reinstall keeps them).
    for name in KEPT_LIST.split(", ") {
        assert!(
            source.join(name).exists(),
            "{name} is named as kept but missing"
        );
    }
}

#[then("the preview's install command includes --reinstall")]
async fn preview_command_includes_reinstall(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let command = stdout
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("install command: "))
        .unwrap_or_else(|| panic!("no install command in the preview:\n{stdout}"));
    assert!(
        command.split_whitespace().any(|arg| arg == "--reinstall"),
        "the previewed command must be the reinstall that was asked for, got: {command}"
    );
}

/// A ComfyUI started with `rocm comfyui start` that has loaded and answers on
/// its port, which rocm-cli reads as running. The port is held open on the
/// World for the rest of the scenario.
#[given("the ComfyUI that rocm-cli started is running from that install and answering on its port")]
async fn comfyui_running_from_install(world: &mut E2eWorld) {
    let port = hold_answering_port(world);
    plant_running_state(world, spawn_stand_in(), port);
    // What the rest of the scenario rests on: rocm-cli reads it as running,
    // not as starting.
    let (stdout, stderr, rc) =
        run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(
        rc, 0,
        "`rocm comfyui status` failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("  status: running\n"),
        "the planted ComfyUI must read as running, got:\n{stdout}"
    );
}

/// A ComfyUI started with `rocm comfyui start` that is still loading: its
/// process is alive but nothing answers on its port yet, which rocm-cli reads
/// as starting.
#[given("a ComfyUI started by rocm-cli is still loading from that install")]
async fn comfyui_loading_from_install(world: &mut E2eWorld) {
    // A port nothing listens on, so the CLI's view rests on the process alone.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("failed to pick a free port")
        .port();
    plant_running_state(world, spawn_stand_in(), port);
}

/// `rocm comfyui start` is run while a reinstall downloads the newer release:
/// the server records the started ComfyUI, answering on its port, when the
/// download begins, which is after the reinstall's first check that nothing
/// runs from the folder. Only on the first request: the reinstall after
/// `stop` reuses the downloaded archive, and should it download again it
/// still must not find ComfyUI started a second time.
#[given(
    "a newer ComfyUI release is available, and ComfyUI is started from that install while it downloads"
)]
async fn comfyui_started_during_download(world: &mut E2eWorld) {
    let port = hold_answering_port(world);
    let path = running_state_path(world);
    let state = running_state_json(world, spawn_stand_in(), port);
    let fired = std::sync::atomic::AtomicBool::new(false);
    serve_comfyui_release_with(
        world,
        "archive/comfyui-release.tar.gz",
        &[],
        true,
        move || {
            if !fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                write_fixture(&path, &state);
            }
        },
    )
    .await;
}

/// Binds a loopback port that answers connections for the rest of the
/// scenario.
fn hold_answering_port(world: &mut E2eWorld) -> u16 {
    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").expect("failed to bind a loopback port");
    let port = listener.local_addr().expect("bound port").port();
    world.comfyui_port_listener = Some(listener);
    port
}

/// Starts a detached long-lived process to stand in for a running ComfyUI.
/// Detached via the shell so that once `rocm comfyui stop` kills it, init
/// reaps it and it does not linger as a zombie the CLI's liveness check would
/// still see. It exits on its own if the scenario fails before stopping it.
fn spawn_stand_in() -> u32 {
    let output = std::process::Command::new("sh")
        .args(["-c", "sleep 120 >/dev/null 2>&1 & echo $!"])
        .output()
        .expect("failed to start the stand-in ComfyUI process");
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("the shell printed the stand-in's pid")
}

/// Where `rocm comfyui start` records the ComfyUI it started.
pub fn running_state_path(world: &E2eWorld) -> PathBuf {
    data_dir(world)
        .join("apps")
        .join("comfyui")
        .join("state")
        .join("running.json")
}

/// The record `rocm comfyui start` saves, for process `pid` serving on
/// `port` from the planted install's `source/`.
fn running_state_json(world: &E2eWorld, pid: u32, port: u16) -> String {
    let source = comfyui_source_dir(world);
    let state = serde_json::json!({
        "app_id": "comfyui",
        "url": format!("http://127.0.0.1:{port}"),
        "host": "127.0.0.1",
        "port": port,
        "pid": pid,
        "source_path": source,
        "python_executable": "python3",
        "log_path": source.parent().expect("source has a parent").join("logs").join("start.log"),
        "started_at_unix_ms": 1u64,
    });
    serde_json::to_string_pretty(&state).expect("state serialises")
}

fn plant_running_state(world: &E2eWorld, pid: u32, port: u16) {
    write_fixture(
        &running_state_path(world),
        &running_state_json(world, pid, port),
    );
}

#[then("the reinstall was refused before it downloaded anything")]
async fn refused_before_download(world: &mut E2eWorld) {
    let downloads = comfyui_source_dir(world)
        .parent()
        .expect("source has a parent")
        .join("downloads");
    let downloaded: Vec<_> = match std::fs::read_dir(&downloads) {
        Ok(entries) => entries
            .map(|entry| entry.expect("dir entry").file_name())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => panic!("failed to read {}: {error}", downloads.display()),
    };
    assert!(
        downloaded.is_empty(),
        "a reinstall refused up front must not download first: {downloaded:?}"
    );
}

#[then("the newer release had downloaded before the reinstall was refused")]
async fn release_downloaded_before_refusal(world: &mut E2eWorld) {
    let app_root = comfyui_source_dir(world)
        .parent()
        .expect("source has a parent")
        .to_path_buf();
    // The CLI keeps the downloaded archive; that it is there shows the
    // refusal came after the download, from the check just before the swap.
    assert!(
        app_root
            .join("downloads")
            .join("ComfyUI-master.tar.gz")
            .is_file(),
        "the reinstall must have downloaded the release before it was refused"
    );
    assert!(
        running_state_path(world).is_file(),
        "ComfyUI was recorded as started while the release downloaded"
    );
    assert_staging_folder_empty(world);
}

#[then("the reinstall is refused and names rocm comfyui stop")]
async fn reinstall_refused_while_running(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected the reinstall to be refused\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("ComfyUI is running from") && stderr.contains("`rocm comfyui stop`"),
        "the refusal must say ComfyUI is running and name `rocm comfyui stop`, got:\n{stderr}"
    );
}

#[when("the user stops ComfyUI")]
async fn stop_comfyui(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STOP]);
    assert_eq!(
        rc, 0,
        "`rocm comfyui stop` failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Leaves the installed folder as a reinstall killed part-way through
/// replacing the code would: the swap's marker present (naming what the user
/// had) and `main.py`, the first thing removed, gone. The swap's own unit test
/// (`interrupted_swap_converges_when_run_again`) interrupts it for real at
/// every step; this plants the end state so the CLI's handling of it can be
/// driven through the binary.
#[given("the reinstall was cut short while replacing ComfyUI's code")]
async fn reinstall_cut_short(world: &mut E2eWorld) {
    let source = comfyui_source_dir(world);
    // What the marker holds: the user's entries that were there before, then
    // the names of the release being installed.
    let marker = KEPT_LIST
        .split(", ")
        .map(str::to_owned)
        .chain(
            INSTALLED_RELEASE_RECORD
                .lines()
                .map(|name| format!("release\t{name}")),
        )
        .collect::<Vec<_>>()
        .join("\n");
    write_fixture(&source.join(".rocm-cli-reinstall-in-progress"), &marker);
    std::fs::remove_file(source.join("main.py")).expect("main.py was installed");
}

#[when("the user starts ComfyUI")]
async fn start_comfyui(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_keeping_scenario_env(
        world,
        &[
            cmd::COMFYUI,
            cmd::comfyui::START,
            "--no-open-browser",
            "--port",
            "1",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

const FINISH_ADVICE: &str = "a reinstall was interrupted; run `rocm comfyui install --runtime-id e2e-comfyui-runtime` to finish it";

#[then("start refuses and names the command that finishes the reinstall")]
async fn start_refuses_mid_swap(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(world.cli_rc, Some(0), "start must refuse:\n{stderr}");
    assert!(
        stderr.contains(FINISH_ADVICE),
        "start must name the command that finishes the reinstall, got:\n{stderr}"
    );
}

/// Runs the command `start` named, taken from its own output rather than
/// restated, so the advice is what gets proven.
#[when("the user runs the command start named")]
async fn run_command_start_named(world: &mut E2eWorld) {
    run_named_command(world);
}

#[when("the user runs the command the reinstall named")]
async fn run_command_reinstall_named(world: &mut E2eWorld) {
    run_named_command(world);
}

/// Runs the first backticked `rocm` command in the last command's stderr.
fn run_named_command(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let command = stderr
        .split('`')
        .nth(1)
        .unwrap_or_else(|| panic!("no backticked command in:\n{stderr}"))
        .to_owned();
    let args: Vec<&str> = command
        .strip_prefix("rocm ")
        .unwrap_or_else(|| panic!("not a rocm command: {command}"))
        .split_whitespace()
        .collect();
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &args);
    assert_eq!(
        rc, 0,
        "`{command}` failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the user's own files are untouched")]
async fn user_files_untouched(world: &mut E2eWorld) {
    assert_user_files_intact(world);
}

#[then("ComfyUI status reports the interrupted reinstall")]
async fn status_reports_interruption(world: &mut E2eWorld) {
    let (stdout, _, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "{stdout}");
    assert!(
        stdout.contains(&format!("  note: {FINISH_ADVICE}\n")),
        "status must report the interrupted reinstall, got:\n{stdout}"
    );
}

#[then("ComfyUI status no longer reports an interrupted reinstall")]
async fn status_clear_of_interruption(world: &mut E2eWorld) {
    let (stdout, _, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "{stdout}");
    assert!(
        !stdout.contains("interrupted"),
        "status still reports the interruption:\n{stdout}"
    );
    assert!(
        !comfyui_source_dir(world)
            .join(".rocm-cli-reinstall-in-progress")
            .exists()
    );
}

/// Asked as one argument, as a user types `rocm "<question>"`; answered
/// without a model, and without changing anything.
const PLAIN_WORDS_STATUS_QUESTION: &str = "what is the comfyui status";

fn plain_words_status_answer(world: &mut E2eWorld) -> String {
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &[PLAIN_WORDS_STATUS_QUESTION]);
    assert_eq!(
        rc, 0,
        "the status question failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.starts_with("ComfyUI status\n") && stdout.contains("\nNothing was changed.\n"),
        "expected the ComfyUI status answer, got:\n{stdout}"
    );
    stdout
}

#[when("the user asks in plain words for ComfyUI's status")]
async fn ask_status_in_plain_words(world: &mut E2eWorld) {
    let answer = plain_words_status_answer(world);
    world.cli_output = Some(answer);
}

#[then("the answer says ComfyUI is installed and starting and does not advise starting it")]
async fn answer_says_starting(world: &mut E2eWorld) {
    let answer = world.cli_output.clone().unwrap_or_default();
    assert!(answer.contains("ComfyUI: installed\n"), "{answer}");
    assert!(answer.contains("Running: starting\n"), "{answer}");
    assert!(
        !answer.contains("comfyui start"),
        "a second ComfyUI must not be advised while one starts:\n{answer}"
    );
    // What "starting" claims: rocm-cli's own view is the same.
    let (status, _, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "{status}");
    assert!(status.contains("  status: starting\n"), "{status}");
}

#[then("the preview says the reinstall is refused until ComfyUI is stopped")]
async fn preview_says_refused_while_running(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(0), "dry run failed:\n{stdout}");
    assert!(
        stdout.lines().any(|line| {
            line.starts_with("  note: ComfyUI is running from ")
                && line.ends_with(
                    "Stop it with `rocm comfyui stop`; a reinstall is refused until then",
                )
        }),
        "the preview must say the reinstall waits for `rocm comfyui stop`, got:\n{stdout}"
    );
    // The scenario's next steps run that reinstall and prove the refusal.
}

#[then("the plain-words status answer names that command instead of start")]
async fn answer_names_finishing_command(world: &mut E2eWorld) {
    let answer = plain_words_status_answer(world);
    assert!(
        answer.contains(&format!("Note: {FINISH_ADVICE}.\n")),
        "the answer must name the command that finishes the reinstall, got:\n{answer}"
    );
    assert!(
        !answer.contains("comfyui start"),
        "`start` refuses here, so it must not be advised:\n{answer}"
    );
}

#[then("the plain-words status answer no longer reports an interrupted reinstall")]
async fn answer_clear_of_interruption(world: &mut E2eWorld) {
    let answer = plain_words_status_answer(world);
    assert!(!answer.contains("interrupted"), "{answer}");
    // Nothing rocm-cli started is running here, but the host may run a
    // ComfyUI of its own on ComfyUI's port; `start` is advised only if not.
    if answer.contains("Running: yes\n") {
        assert!(!answer.contains("comfyui start"), "{answer}");
    } else {
        assert!(answer.contains("Running: no\n"), "{answer}");
        assert!(answer.contains("run `rocm comfyui start`"), "{answer}");
    }
}

/// The note `status`, `stop` and a reinstall print over the unreadable
/// record, up to the parse error that follows the path.
fn unreadable_state_note_prefix(world: &E2eWorld) -> String {
    format!(
        "rocm-cli's record of the ComfyUI it started cannot be parsed ({}: ",
        running_state_path(world).display()
    )
}

/// What the unreadable-record fixture plants: a record cut off mid-write.
const UNREADABLE_RECORD: &str = "{\"app_id\": \"comfy";

/// Where `stop` moves an unreadable record it sets aside.
fn unreadable_record_aside_path(world: &E2eWorld) -> PathBuf {
    running_state_path(world).with_file_name("running.json.unreadable")
}

/// Points the address `status`, the chat's status answer and `stop` check for
/// a ComfyUI rocm-cli has no readable record of at `port`, instead of
/// ComfyUI's default port, which a host may be using itself.
fn check_default_address_on(world: &mut E2eWorld, port: u16) {
    world.command_env.push((
        "ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE",
        port.to_string().into(),
    ));
}

fn default_address_url(world: &E2eWorld) -> String {
    let port = world
        .command_env
        .iter()
        .rev()
        .find(|(key, _)| *key == "ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE")
        .map(|(_, port)| port.to_string_lossy().into_owned())
        .expect("the scenario chose what answers on ComfyUI's default address");
    format!("http://127.0.0.1:{port}")
}

#[given("rocm-cli's saved record of the ComfyUI it started cannot be parsed")]
async fn unreadable_saved_state(world: &mut E2eWorld) {
    write_fixture(&running_state_path(world), UNREADABLE_RECORD);
}

/// What `rocm comfyui install` into a managed runtime leaves for `status`,
/// the chat's status answer and `logs` to read: a manifest under rocm-cli's
/// own app folder naming a `source` folder under the runtime, as a real
/// install does. Nothing here runs it.
#[given("ComfyUI is installed into a ROCm runtime rocm-cli manages")]
async fn comfyui_is_installed(world: &mut E2eWorld) {
    let data = data_dir(world);
    let app = data.join("apps").join("comfyui");
    let source = comfyui_source_dir(world);
    let runtime_root = data.join("runtimes").join("roots").join(RUNTIME_KEY);
    let manifest = serde_json::json!({
        "app_id": "comfyui",
        "runtime_key": RUNTIME_KEY,
        "runtime_id": RUNTIME_KEY,
        "runtime_version": "7.0.0",
        "runtime_root": runtime_root,
        "python_executable": runtime_root.join("bin").join("python3"),
        "source_url": "https://example.invalid/comfyui.tar.gz",
        "source_path": source,
        "requirements_path": source.join("requirements.txt"),
        "pip_cache_dir": null,
        "log_path": comfyui_run_log_path(world).with_file_name("install-e2e.log"),
        "torch_version": null,
        "torch_cuda_available": true,
        "installed_at_unix_ms": 1,
    });
    write_fixture(
        &app.join("manifests").join("current.json"),
        &serde_json::to_string_pretty(&manifest).expect("manifest serializes"),
    );
    disable_startup_update_check(world);
}

// --- comfyui-26 and comfyui-27: uninstalling the runtime that holds ComfyUI ---

/// The folder of the planted runtime, which also holds ComfyUI's `apps/` folder.
fn planted_runtime_root(world: &E2eWorld) -> PathBuf {
    data_dir(world)
        .join("runtimes")
        .join("roots")
        .join(RUNTIME_KEY)
}

/// `runtimes uninstall` only deletes a folder it can show rocm-cli made: the
/// runtime's manifest, copied into it. The planted runtime's copy is a stub, so
/// it is replaced with the registry entry's own manifest, which is what an
/// install writes.
#[given("the ROCm runtime holding that ComfyUI was installed by rocm-cli")]
async fn runtime_installed_by_rocm_cli(world: &mut E2eWorld) {
    let manifest = std::fs::read(registry_dir(world).join(format!("{RUNTIME_KEY}.json")))
        .expect("the planted runtime is registered");
    std::fs::write(
        planted_runtime_root(world).join(".rocm-cli-runtime.json"),
        manifest,
    )
    .expect("failed to write the runtime's in-tree manifest");
}

/// The record `start` saved for a ComfyUI that has since exited: process 0
/// never runs, and nothing answers on the port.
#[given("rocm-cli's saved record is of a ComfyUI that has exited")]
async fn saved_record_of_an_exited_comfyui(world: &mut E2eWorld) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("failed to find a free loopback port")
        .port();
    plant_running_state(world, 0, port);
}

#[when("the user uninstalls the ROCm runtime holding ComfyUI")]
async fn uninstall_runtime_holding_comfyui(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_keeping_scenario_env(
        world,
        &[
            cmd::RUNTIMES,
            cmd::runtimes::UNINSTALL,
            RUNTIME_KEY,
            "--yes",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the uninstall plan named ComfyUI's code and the user's data as removed with the runtime")]
async fn uninstall_plan_names_comfyui(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let source = comfyui_source_dir(world);
    for expected in [
        format!(
            "  comfyui: its install at {} is inside this runtime folder and would be removed with it\n",
            source.display()
        ),
        format!(
            "  comfyui: your ComfyUI data in {} ({KEPT_LIST}) would be removed with it\n",
            source.display()
        ),
    ] {
        assert!(
            stdout.contains(&expected),
            "the plan must say:\n{expected}\ngot:\n{stdout}"
        );
    }
}

#[then("the runtime folder is gone and the uninstall says ComfyUI went with it")]
async fn runtime_folder_gone_and_comfyui_with_it(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let source = comfyui_source_dir(world);
    assert!(
        !planted_runtime_root(world).exists(),
        "the runtime folder must be gone:\n{stdout}"
    );
    assert!(
        !source.exists(),
        "ComfyUI's code and the user's files go with the runtime folder"
    );
    for expected in [
        format!(
            "  comfyui: its install at {} was inside this runtime and was removed with it\n",
            source.display()
        ),
        format!(
            "  comfyui: your ComfyUI data in {} ({KEPT_LIST}) was removed with it\n",
            source.display()
        ),
    ] {
        assert!(
            stdout.contains(&expected),
            "the result must say:\n{expected}\ngot:\n{stdout}"
        );
    }
}

#[then("no record of ComfyUI points at the removed folder")]
async fn no_comfyui_record_points_at_the_removed_folder(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    for record in [
        data_dir(world)
            .join("apps")
            .join("comfyui")
            .join("manifests")
            .join("current.json"),
        running_state_path(world),
    ] {
        assert!(
            !record.exists(),
            "{} still names the removed folder",
            record.display()
        );
    }
    assert!(
        stdout.contains("  comfyui: ComfyUI is no longer recorded as installed\n"),
        "the result must say ComfyUI is no longer recorded as installed, got:\n{stdout}"
    );
    // The CLI's own view agrees.
    let (status, stderr, rc) =
        run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "status failed\nstdout:\n{status}\nstderr:\n{stderr}");
    assert!(
        status.contains("  installed: no\n"),
        "status must say nothing is installed, got:\n{status}"
    );
}

#[then("the uninstall says it removed the saved record of the ComfyUI that had exited")]
async fn uninstall_says_it_removed_the_run_record(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    assert!(
        stdout.contains("  comfyui: the saved record of the ComfyUI it ran was removed\n"),
        "the result must say the run record was removed, got:\n{stdout}"
    );
}

#[then("the uninstall is refused and names rocm comfyui stop")]
async fn uninstall_refused_while_comfyui_runs(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected the uninstall to be refused\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "ComfyUI is running from {}",
            comfyui_source_dir(world).display()
        )) && stderr.contains("`rocm comfyui stop`")
            && stderr.contains("Nothing was changed."),
        "the refusal must say ComfyUI is running, name `rocm comfyui stop` and say nothing changed, got:\n{stderr}"
    );
}

/// The refusal over a run record that cannot be parsed: it names the record,
/// says whether ComfyUI runs is unknown, ends with `next_step`, as `status` and
/// `stop` word it for what answers on the default address, and says nothing was
/// changed.
fn assert_uninstall_refused_over_unreadable_record(world: &E2eWorld, next_step: &str) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(
        world.cli_rc,
        Some(0),
        "expected the uninstall to be refused\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&unreadable_state_note_prefix(world))
            && stderr.contains("so whether that ComfyUI is running is unknown; ")
            && stderr.contains(&format!(
                "; {next_step}, then try again. Nothing was changed."
            )),
        "the refusal must name the unreadable record and end with `{next_step}`, got:\n{stderr}"
    );
}

#[then(
    "the uninstall is refused because it cannot tell whether ComfyUI runs, and says to stop what answers there first"
)]
async fn uninstall_refused_over_unreadable_record_while_something_answers(world: &mut E2eWorld) {
    let next_step = what_answers_next_step(world);
    assert_uninstall_refused_over_unreadable_record(world, &next_step);
}

#[then(
    "the uninstall is refused because it cannot tell whether ComfyUI runs, and names rocm comfyui stop"
)]
async fn uninstall_refused_over_unreadable_record_while_nothing_answers(world: &mut E2eWorld) {
    assert_uninstall_refused_over_unreadable_record(
        world,
        "run `rocm comfyui stop`, which moves the unreadable record aside and stops no process",
    );
}

#[then("the runtime, its ComfyUI and the user's files are untouched")]
async fn runtime_and_comfyui_untouched(world: &mut E2eWorld) {
    assert!(
        registry_dir(world)
            .join(format!("{RUNTIME_KEY}.json"))
            .is_file(),
        "the runtime must still be registered"
    );
    assert!(planted_runtime_root(world).is_dir());
    assert_user_files_intact(world);
    assert!(running_state_path(world).is_file());
}

/// The lines the run log `start` saved holds.
const COMFYUI_RUN_LOG: &str = "Starting server\nTo see the GUI go to: http://127.0.0.1:8188\n";

/// Where `start` writes its log for the managed-runtime install above:
/// beside the runtime's `source` folder, outside rocm-cli's own app folder.
fn comfyui_run_log_path(world: &E2eWorld) -> PathBuf {
    comfyui_source_dir(world)
        .with_file_name("logs")
        .join("start-e2e.log")
}

#[given("a run log saved when rocm-cli started that ComfyUI")]
async fn comfyui_run_log_saved_by_start(world: &mut E2eWorld) {
    write_fixture(&comfyui_run_log_path(world), COMFYUI_RUN_LOG);
}

#[then("the logs show that run log")]
async fn comfyui_logs_show_the_run_log(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let mut expected = format!(
        "Run log\n  saved file: {}\n  latest output:\n",
        comfyui_run_log_path(world).display()
    );
    for line in COMFYUI_RUN_LOG.lines() {
        let _ = writeln!(expected, "    {line}");
    }
    assert!(
        stdout.contains(&expected),
        "expected:\n{expected}\ngot:\n{stdout}"
    );
}

/// A loopback port that was free a moment ago and has nothing bound to it.
#[given("nothing answers on ComfyUI's default address")]
async fn nothing_answers_on_the_default_address(world: &mut E2eWorld) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("failed to find a free loopback port")
        .port();
    check_default_address_on(world, port);
}

#[given("something answers on ComfyUI's default address")]
async fn something_answers_on_the_default_address(world: &mut E2eWorld) {
    let port = hold_answering_port(world);
    check_default_address_on(world, port);
}

#[given("what answered on ComfyUI's default address has stopped")]
async fn what_answered_has_stopped(world: &mut E2eWorld) {
    world.comfyui_port_listener = None;
}

#[then("status says it cannot tell whether the ComfyUI rocm-cli started is running")]
async fn status_says_running_state_unknown(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "`rocm comfyui status` must not fail over an unreadable record\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Running\n  status: unknown\n"), "{stdout}");
    assert!(
        stdout.contains(&format!("  note: {}", unreadable_state_note_prefix(world))),
        "status must name the unreadable record, got:\n{stdout}"
    );
    // The next step it names is the one the scenario runs next.
    assert!(
        stdout.contains(
            "  next step: run `rocm comfyui stop`, which moves the unreadable record aside and stops \
             no process\n"
        ),
        "{stdout}"
    );
    assert!(!stdout.contains("comfyui start"), "{stdout}");
    // Reading the status changed nothing.
    assert!(running_state_path(world).is_file());
}

/// What `status` and `stop` advise over an unreadable record while something
/// answers on the default address. The scenario takes the first way out it
/// names; the second, moving the record aside by hand, is proved by the unit
/// test `stop_over_an_unreadable_record_keeps_it_while_something_answers` in
/// `apps/rocm/src/comfyui/process.rs`.
fn what_answers_next_step(world: &E2eWorld) -> String {
    let url = default_address_url(world);
    format!(
        "stop what answers at {url} yourself, then run `rocm comfyui stop` again; if what \
         answers there is not the ComfyUI rocm-cli started, move {} aside yourself instead",
        running_state_path(world).display()
    )
}

#[then("status says something answers there and advises stopping it before running stop again")]
async fn status_says_something_answers(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let url = default_address_url(world);
    assert_eq!(world.cli_rc, Some(0), "{stdout}");
    assert!(stdout.contains("Running\n  status: unknown\n"), "{stdout}");
    assert!(
        stdout.contains(&format!(
            "  url: {url}\n  note: something answers at {url}, the only address rocm-cli \
             checked; it cannot tell whether that is the ComfyUI it started\n  next step: {}\n",
            what_answers_next_step(world)
        )),
        "{stdout}"
    );
}

#[then("the answer says it cannot tell whether ComfyUI is running and does not advise starting it")]
async fn answer_says_running_state_unknown(world: &mut E2eWorld) {
    let answer = world.cli_output.clone().unwrap_or_default();
    assert!(answer.contains("ComfyUI: installed\n"), "{answer}");
    assert!(answer.contains("Running: unknown\n"), "{answer}");
    assert!(
        answer.contains(&format!("Note: {}", unreadable_state_note_prefix(world))),
        "{answer}"
    );
    assert!(
        answer.contains(
            "Next step: run `rocm comfyui stop`, which moves the unreadable record aside and stops no \
             process.\n"
        ),
        "{answer}"
    );
    assert!(!answer.contains("comfyui start"), "{answer}");
}

/// Runs the command `status`'s next step names, as printed: the words of its
/// first backtick span.
#[when("the user runs the stop that status advised")]
async fn run_the_stop_status_advised(world: &mut E2eWorld) {
    let (status, _, _) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    let line = status
        .lines()
        .find_map(|line| line.trim().strip_prefix("next step:"))
        .unwrap_or_else(|| panic!("status names no next step:\n{status}"));
    let command = line.split('`').nth(1).unwrap_or_default();
    let words: Vec<&str> = command.split_whitespace().collect();
    assert_eq!(
        words.first(),
        Some(&"rocm"),
        "the next step is not a rocm command: {line}"
    );
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &words[1..]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Records what `stop` printed without judging its exit code, which over an
/// unreadable record depends on what answers on the default address; the
/// `Then` steps judge it.
#[when("the user stops ComfyUI while its record cannot be parsed")]
async fn stop_comfyui_over_unreadable_record(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STOP]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("stop says it stopped nothing and set the unreadable record aside")]
async fn stop_set_the_unreadable_record_aside(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let aside = unreadable_record_aside_path(world);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("  status: unknown\n"), "{stdout}");
    assert!(
        stdout.contains(&format!("  note: {}", unreadable_state_note_prefix(world))),
        "{stdout}"
    );
    assert!(
        stdout.contains(&format!("  moved aside to: {}\n", aside.display())),
        "{stdout}"
    );
    // This pins the wording only: the scenario starts no process. That stop
    // ends none over an unreadable record is proved by the unit test
    // `stop_sets_an_unreadable_record_aside_and_stops_no_process` in
    // `apps/rocm/src/comfyui/process.rs`, whose record names the test's own
    // process.
    assert!(
        stdout.contains(&format!(
            "  note: no process was stopped; rocm-cli checked only {}, where nothing answers, \
             so a ComfyUI started on another address is not covered; the moved-aside record is \
             kept at {}\n",
            default_address_url(world),
            unreadable_record_aside_path(world).display()
        )),
        "{stdout}"
    );
    assert!(!stdout.contains("status: stopped"), "{stdout}");
    // What it says it did: the record moved, unchanged, to the place named.
    assert!(!running_state_path(world).exists(), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(&aside).ok().as_deref(),
        Some(UNREADABLE_RECORD)
    );
}

#[then("stop fails, keeps the record and says to stop what answers there first")]
async fn stop_kept_the_unreadable_record(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let url = default_address_url(world);
    assert_ne!(
        world.cli_rc,
        Some(0),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains(&format!(
            "  note: no process was stopped, and the record was left in place\n  next step: {}\n",
            what_answers_next_step(world)
        )),
        "{stdout}"
    );
    assert!(
        stderr.contains(&format!("something answers at {url}")),
        "{stderr}"
    );
    // What it says it did: the record is where it was, and nothing was moved.
    assert_eq!(
        std::fs::read_to_string(running_state_path(world))
            .ok()
            .as_deref(),
        Some(UNREADABLE_RECORD)
    );
    assert!(!unreadable_record_aside_path(world).exists());
}

/// A chat turn with tools on and the local provider, which has no model
/// running here, so the CLI answers from its own read-only `comfyui status`
/// call and prints its deterministic "ROCm CLI summary" of it.
#[when("the user asks the assistant about ComfyUI while no assistant model is running")]
async fn ask_the_assistant_about_comfyui(world: &mut E2eWorld) {
    disable_startup_update_check(world);
    let (stdout, stderr, rc) = run_keeping_scenario_env(
        world,
        &[
            cmd::CHAT,
            "--tools",
            "--provider",
            "local",
            "--prompt",
            "Is ComfyUI running?",
        ],
    );
    assert_eq!(rc, 0, "stdout:\n{stdout}\nstderr:\n{stderr}");
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The lines under the chat's "ROCm CLI summary" heading.
fn assistant_summary(world: &E2eWorld) -> String {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let summary: Vec<&str> = stdout
        .lines()
        .skip_while(|line| *line != "ROCm CLI summary")
        .skip(1)
        .take_while(|line| line.starts_with("  "))
        .collect();
    assert!(!summary.is_empty(), "no ROCm CLI summary in:\n{stdout}");
    summary.join("\n")
}

#[then("the assistant's summary says ComfyUI is running but was not started by rocm-cli")]
async fn assistant_summary_running_outside(world: &mut E2eWorld) {
    let summary = assistant_summary(world);
    assert!(
        summary.contains("  Running: running (not started by rocm-cli)."),
        "{summary}"
    );
    assert!(!summary.contains("not running"), "{summary}");
    // The status the summary was read from names the address the scenario
    // holds open, so the line is about that listener.
    let stdout = world.cli_output.clone().unwrap_or_default();
    let url = default_address_url(world);
    assert!(stdout.contains(&format!("  url: {url}\n")), "{stdout}");
}

#[then("the assistant's summary says it cannot tell whether ComfyUI is running and why")]
async fn assistant_summary_unknown(world: &mut E2eWorld) {
    let summary = assistant_summary(world);
    assert!(summary.contains("  Running: unknown."), "{summary}");
    assert!(
        summary.contains(&format!("  Note: {}", unreadable_state_note_prefix(world))),
        "{summary}"
    );
    assert!(
        summary.contains(&format!("  Next step: {}.", what_answers_next_step(world))),
        "{summary}"
    );
    // Asking changed nothing: the record is still where it was.
    assert_eq!(
        std::fs::read_to_string(running_state_path(world))
            .ok()
            .as_deref(),
        Some(UNREADABLE_RECORD)
    );
}

#[then("ComfyUI status no longer reports an unreadable record")]
async fn status_no_longer_reports_unreadable_record(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "stdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(!stdout.contains("status: unknown"), "{stdout}");
    assert!(!stdout.contains("cannot be parsed"), "{stdout}");
    // `NOT_STARTED_BY_ROCM_CLI_STATUS` in `apps/rocm/src/comfyui.rs`; the
    // `rocm` crate is a binary with no library, so it cannot be imported here.
    assert!(
        stdout.contains("  status: not started by rocm-cli\n"),
        "{stdout}"
    );
}

#[then("the reinstall says it could not tell whether ComfyUI was running")]
async fn reinstall_notes_unreadable_state(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let prefix = format!("Note: {}", unreadable_state_note_prefix(world));
    let suffix = format!(
        "so whether that ComfyUI is running is unknown; it names no process `rocm comfyui stop` \
         could stop, so the reinstall of {} is not refused for it, and a ComfyUI still running \
         from there may have its code replaced under it",
        comfyui_source_dir(world).display()
    );
    assert!(
        stdout
            .lines()
            .any(|line| line.starts_with(&prefix) && line.ends_with(&suffix)),
        "the reinstall must say why it was not refused, got:\n{stdout}"
    );
    // What the note claims: the reinstall was not refused. The scenario's
    // other steps check what it did.
    assert_eq!(world.cli_rc, Some(0), "{stdout}");
}

#[given("the runtime's AMD GPU check fails")]
async fn gpu_check_fails(world: &mut E2eWorld) {
    write_shim(
        &runtime_python(world),
        "#!/bin/sh\n\
         if [ \"$1\" = \"-c\" ]; then\n\
         \tprintf '{}'\n\
         \texit 0\n\
         fi\n\
         cat > \"$2\" <<'JSON'\n\
         {\"torch_version\": \"2.4.0\", \"torch_cuda_available\": false, \"device_count\": 0, \"devices\": []}\n\
         JSON\n",
    );
}

#[given("the runtime's AMD GPU check passes again")]
async fn gpu_check_passes_again(world: &mut E2eWorld) {
    install_fake_python(&runtime_python(world));
}

fn runtime_python(world: &E2eWorld) -> PathBuf {
    data_dir(world)
        .join("runtimes")
        .join("roots")
        .join(RUNTIME_KEY)
        .join("bin")
        .join(fixture_target_name("python3"))
}

#[then("the reinstall fails and names what it replaced and the command that finishes the install")]
async fn reinstall_fails_after_swap(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_ne!(world.cli_rc, Some(0), "the reinstall must fail:\n{stderr}");
    assert!(
        stderr.contains(&format!(
            "the new ComfyUI code is in place (replaced: comfy, main.py, requirements.txt), but \
             the install did not finish; once the cause below is fixed, run `rocm comfyui install \
             --runtime-id {RUNTIME_KEY}` to finish it"
        )),
        "the failure must name what was replaced and how to finish, got:\n{stderr}"
    );
    assert!(stderr.contains("AMD GPU check failed"), "{stderr}");
    // What "replaced" claims: those are the new release's now.
    let source = comfyui_source_dir(world);
    assert_eq!(
        std::fs::read_to_string(source.join("requirements.txt"))
            .ok()
            .as_deref(),
        Some("torch==2.4.0\n")
    );
}

#[then("ComfyUI is installed and its AMD GPU check is ready")]
async fn comfyui_installed_and_ready(world: &mut E2eWorld) {
    let (stdout, _, rc) = run_keeping_scenario_env(world, &[cmd::COMFYUI, cmd::comfyui::STATUS]);
    assert_eq!(rc, 0, "{stdout}");
    assert!(stdout.contains("  installed: yes\n"), "{stdout}");
    assert!(stdout.contains("  AMD GPU check: ready\n"), "{stdout}");
}

// --- comfyui-14: installing ComfyUI must not damage the managed ROCm runtime ---

/// Locate the managed runtime's venv interpreter. `rocm runtimes list` prints an
/// `install_root: <path>` line for each installed runtime; the interpreter is
/// resolved from it by [`find_venv_python`].
///
/// Reads `runtimes list` rather than `examine`: without an active runtime,
/// examine's `Folder:` line can be the saved setup root instead of an
/// `install_root`, and which it prints depends on the branch examine takes.
/// `runtimes list` prints `install_root:` for every installed runtime.
fn sole_runtime_python(world: &E2eWorld) -> PathBuf {
    let listing = crate::run_rocm_ok(world, &[cmd::RUNTIMES, cmd::runtimes::LIST]);
    let roots: Vec<&str> = listing
        .lines()
        .filter_map(|l| l.trim().strip_prefix("install_root:"))
        .map(str::trim)
        .collect();
    assert_eq!(
        roots.len(),
        1,
        "expected exactly one installed runtime in the isolated world, found {}:\n{listing}",
        roots.len()
    );
    let root = roots[0];
    find_venv_python(Path::new(root)).unwrap_or_else(|| {
        panic!("could not locate a venv python under the runtime install_root {root}")
    })
}

/// The runtime's interpreter, expected exactly at `<install_root>/bin/python`
/// (the scenario is native-Linux only): the product creates the venv at `install_root`.
/// No fallback search, so a missing interpreter is reported rather than replaced by
/// an unrelated one.
fn find_venv_python(root: &Path) -> Option<PathBuf> {
    let candidate = root.join("bin").join("python");
    candidate.is_file().then_some(candidate)
}

const TORCH_STACK_PROBE: &str = "import json,sys\n\
     from importlib import metadata\n\
     out={}\n\
     for n in ('torch','torchvision','torchaudio'):\n\
     \x20 try:\n\
     \x20   out[n]=metadata.version(n)\n\
     \x20 except metadata.PackageNotFoundError:\n\
     \x20   out[n]=None\n\
     sys.stdout.write(json.dumps(out))\n";

/// Reads versions through `importlib.metadata` WITHOUT importing torch: importing
/// loads the ROCm/CUDA shared libraries, which need the runtime's own
/// `LD_LIBRARY_PATH`/`ROCM_PATH`, while this runs the interpreter bare.
///
/// Exact versions of the whole torch stack (`torch`, `torchvision`, `torchaudio`),
/// formatted `name=version` (or `name=absent`), one per line. The product pins whichever
/// of the three are installed, so the scenario compares all three: a member that
/// appears later changes the string.
fn torch_stack_versions(python: &Path) -> String {
    let output = std::process::Command::new(python)
        .args(["-c", TORCH_STACK_PROBE])
        .output()
        .unwrap_or_else(|e| panic!("failed to run runtime python {}: {e}", python.display()));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let data: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| {
        panic!("torch stack probe returned non-JSON:\nstdout: {stdout}\nstderr: {stderr}")
    });
    ["torch", "torchvision", "torchaudio"]
        .iter()
        .map(|n| {
            let v = data.get(*n).and_then(serde_json::Value::as_str);
            format!("{n}={}", v.unwrap_or("absent"))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Enumerate installed distributions via `importlib.metadata` and emit their names
/// as a JSON array. Used instead of `pip list` because uv-created managed runtimes
/// have no `pip` module — `python -m pip` there exits non-zero with empty stdout,
/// which a naive reader would misread as "no packages installed" and pass the
/// nvidia check while the runtime is actually corrupted. `importlib.metadata` is in
/// the stdlib, so it is always present; the probe emits `{names}` on success or
/// `{error}` on failure so the caller can fail loudly rather than treat a broken
/// probe as a clean result.
const DISTRIBUTIONS_PROBE: &str = "import json,sys\n\
     out={}\n\
     try:\n\
     \x20 from importlib import metadata\n\
     \x20 out['names']=sorted({(d.metadata['Name'] or '') for d in metadata.distributions()})\n\
     except Exception as ex:\n\
     \x20 out['error']=type(ex).__name__+': '+str(ex)\n\
     sys.stdout.write(json.dumps(out))\n";

/// Every distribution name installed in the interpreter's environment, sorted.
/// Panics if the interpreter cannot be run or the probe reports an error — a probe
/// that cannot enumerate packages must NOT read as an empty environment, which
/// would pass the nvidia check on a runtime it never actually inspected.
fn installed_distributions(python: &Path) -> Vec<String> {
    let output = std::process::Command::new(python)
        .args(["-c", DISTRIBUTIONS_PROBE])
        .output()
        .unwrap_or_else(|e| panic!("failed to run runtime python {}: {e}", python.display()));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let data: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| {
        panic!("distributions probe returned non-JSON:\nstdout: {stdout}\nstderr: {stderr}")
    });
    if let Some(error) = data.get("error").and_then(serde_json::Value::as_str) {
        panic!(
            "could not enumerate installed distributions on {}: {error}",
            python.display()
        );
    }
    let names = data
        .get("names")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("distributions probe returned no 'names' array:\n{stdout}"));
    names
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn nvidia_only(distributions: Vec<String>) -> Vec<String> {
    distributions
        .into_iter()
        .filter(|name| {
            name.to_ascii_lowercase()
                .replace(['_', '.'], "-")
                .starts_with("nvidia-")
        })
        .collect()
}

#[given("a machine with a managed ROCm runtime")]
async fn setup_isolated_runtime(world: &mut E2eWorld) {
    // DELIBERATELY do NOT call `world.use_shared_runtimes()`: this scenario may
    // corrupt the runtime (that is the bug it pins), so it must own a private,
    // throwaway runtime prefix. The runtime lands under the World's per-scenario
    // data dir (only the download caches are shared), so a plain `install sdk` here
    // lands in this scenario's own tree.
    //
    // A multi-gigabyte install the step waits for with nothing to print: the
    // heartbeat tells the nightly log it is still running, after eight seconds
    // of silence and not before, so a quick install prints nothing.
    let _heartbeat = rocm_core::step_progress::StepProgress::start("rocm install sdk --yes");
    crate::run_rocm_ok(world, &[cmd::INSTALL, cmd::install::SDK, "--yes"]);
}

#[given("the runtime has torch")]
async fn assert_baseline_torch_present(world: &mut E2eWorld) {
    let python = sole_runtime_python(world);
    let stack = torch_stack_versions(&python);
    assert!(
        !stack.contains("torch=absent"),
        "baseline runtime has no torch distribution; scenario premise absent \
         ({stack}, python: {})",
        python.display()
    );
    let distributions = installed_distributions(&python);
    // The runtime's own SDK/engine install may already carry `nvidia-*` wheels on some
    // hosts (gfx942/gfx950 lanes show 15 before ComfyUI runs, issue #1154), so the
    // guard measures only what the ComfyUI install adds. The baseline goes to two
    // places because they reach different readers: stderr is the job's live console
    // log (xtask's `e2e` runs the test binary with inherited stdio), while only the
    // results directory is uploaded as the artifact, where
    // `e2e_cucumber::runtime_baseline::record` writes it to `runtime-baseline.log`.
    let baseline_line = e2e_cucumber::runtime_baseline::describe(
        &python,
        distributions.len(),
        &nvidia_only(distributions.clone()),
    );
    eprintln!("{baseline_line}");
    if let Err(error) = e2e_cucumber::runtime_baseline::record(
        &crate::results_path(),
        world.current_scenario.as_deref().unwrap_or("scenario"),
        &baseline_line,
    ) {
        eprintln!("runtime baseline not archived: {error}");
    }
    // Record the exact baseline torch stack so the post-install step can require it to
    // be unchanged (see `assert_torch_unchanged`), and the baseline package set so
    // it can require the install to have actually added something (see
    // `assert_dependencies_installed`).
    world.comfyui_baseline_torch_stack = Some(stack);
    world.comfyui_baseline_distributions = Some(distributions);
}

#[then("the ComfyUI install succeeds")]
async fn assert_install_succeeded(world: &mut E2eWorld) {
    // The premise for every invariant below. `comfyui::install` bails early on
    // several paths (no managed runtime, a runtime that isn't `ready`, a non-wheel
    // format, a failed source download or `uv` acquisition); on any of those the
    // runtime is TRIVIALLY unchanged and the torch/nvidia assertions would pass
    // having exercised nothing. It is also the check that catches a revert of
    // #298: without the torch constraint, the post-install GPU probe in
    // `comfyui::install` bails, so the install exits non-zero and the torch and
    // nvidia steps never run. Do not relax it as "just a premise".
    let rc = world.cli_rc.expect("no ComfyUI install was run");
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(
            &[cmd::COMFYUI, cmd::comfyui::INSTALL],
            rc,
            world.cli_output.as_deref().unwrap_or(""),
            world.cli_stderr.as_deref().unwrap_or(""),
        )
    );
}

#[then("ComfyUI's dependencies were installed into the runtime")]
async fn assert_dependencies_installed(world: &mut E2eWorld) {
    // Closes the last vacuity path a zero exit code leaves open. `comfyui::install`
    // guards the whole `uv` install with `if !packages.is_empty()`
    // (`apps/rocm/src/comfyui/install.rs`), so an empty filtered requirement list skips it
    // and still exits 0 — leaving the runtime untouched and every invariant below
    // passing having installed nothing.
    //
    // Deliberately asserts the package set GREW rather than naming an expected
    // dependency: ComfyUI's requirements drift upstream independently of this
    // contract, so a named package would rot, while "the install put something in
    // the runtime" is exactly the premise the invariants need and cannot go stale.
    let python = sole_runtime_python(world);
    let baseline = world
        .comfyui_baseline_distributions
        .as_ref()
        .expect("no baseline distribution set was captured");
    let after = installed_distributions(&python);
    assert!(
        after.iter().any(|name| !baseline.contains(name)),
        "ComfyUI install added no distributions to the runtime, so it installed \
         nothing and the runtime-preservation checks would pass vacuously \
         ({} distributions before, {} after, python: {})",
        baseline.len(),
        after.len(),
        python.display()
    );
}

#[then("the runtime's torch stack is unchanged")]
async fn assert_torch_unchanged(world: &mut E2eWorld) {
    let python = sole_runtime_python(world);
    let after = torch_stack_versions(&python);
    let baseline = world
        .comfyui_baseline_torch_stack
        .as_deref()
        .expect("no baseline torch stack was captured");
    assert_eq!(
        after,
        baseline,
        "ComfyUI install replaced part of the managed runtime's torch stack \
         (before: [{baseline}], after: [{after}], python: {})",
        python.display()
    );
}

// Compares `nvidia-*` NAMES against the baseline, so it only sees a name the runtime
// did not already have. On a host whose baseline already holds the `nvidia-*` set a
// CUDA 13 torch wheel declares (the 15 names on the gfx942/gfx950 lanes, issue
// #1154), a CUDA torch pulling in those same names adds none, and this assertion
// passes. `assert_torch_unchanged` compares the exact `torch`/`torchvision`/
// `torchaudio` version strings, including the local `+rocm...` label, and is what
// catches that regression there. On a baseline without `nvidia-*` wheels (the
// gfx1100 lane) both checks catch it.
#[then("no nvidia-* packages were added to the runtime")]
async fn assert_no_nvidia_packages(world: &mut E2eWorld) {
    let python = sole_runtime_python(world);
    let baseline = world
        .comfyui_baseline_distributions
        .as_ref()
        .expect("no baseline distribution set was captured");
    let after = installed_distributions(&python);
    let added = nvidia_added(baseline, &after);
    assert!(
        added.is_empty(),
        "ComfyUI install added CUDA nvidia-* distributions to the ROCm runtime: {} \
         (python: {})",
        added.join(", "),
        python.display()
    );
}

/// The `nvidia-*` distributions in `after` that `baseline` did not have.
fn nvidia_added(baseline: &[String], after: &[String]) -> Vec<String> {
    nvidia_only(after.to_vec())
        .into_iter()
        .filter(|name| !baseline.contains(name))
        .collect()
}

// ---- comfyui-25: a GPU check that never finishes ----------------------------

/// How long the harness lets `rocm comfyui start` run in `comfyui-25`: far above
/// the few seconds the product is given for the check and far below the five
/// minutes it has without the test hook, so a `rocm` that ignores the deadline
/// fails the scenario with a message instead of holding the lane.
const GPU_CHECK_HANG_START_WAIT: Duration = Duration::from_secs(90);

/// Where the stand-in Python writes its process id when it is run for the GPU
/// check and never returns.
fn hung_gpu_check_pid_file(world: &E2eWorld) -> PathBuf {
    root(world).join("hung-gpu-check.pid")
}

#[given("the Python ComfyUI runs on never finishes the GPU check")]
async fn python_never_finishes_the_gpu_check(world: &mut E2eWorld) {
    let python = data_dir(world)
        .join("runtimes")
        .join("roots")
        .join(RUNTIME_KEY)
        .join("bin")
        .join(fixture_target_name("python3"));
    install_fake_python(&python);
    write_fixture(
        &comfyui_source_dir(world).join("main.py"),
        "# stand-in for ComfyUI's main.py\n",
    );
    let pid_file = hung_gpu_check_pid_file(world);
    world
        .command_env
        .push(("FAKE_PYTHON_HANG_GPU_CHECK", pid_file.into_os_string()));
}

#[given(expr = "the GPU check is given {int} seconds to finish")]
async fn gpu_check_is_given_seconds(world: &mut E2eWorld, seconds: u32) {
    world.command_env.push((
        "ROCM_CLI_COMFYUI_GPU_CHECK_TIMEOUT_SECS_OVERRIDE",
        seconds.to_string().into(),
    ));
}

#[when("the user starts ComfyUI on a free local port and waits for the command to end")]
async fn start_comfyui_waiting_for_it_to_end(world: &mut E2eWorld) {
    let port = rocm_core::net::free_loopback_port().expect("a free loopback port");
    world.comfyui_gpu_port = Some(port);
    let port_text = port.to_string();
    let args = [
        cmd::COMFYUI,
        cmd::comfyui::START,
        "--no-open-browser",
        "--port",
        port_text.as_str(),
    ];
    let env: Vec<(String, String)> = world
        .command_env
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.to_string_lossy().into_owned()))
        .collect();
    let env: Vec<(&str, &str)> = env
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    let (stdout, stderr, rc) =
        crate::run_rocm_bounded_with_env(world, &args, &env, GPU_CHECK_HANG_START_WAIT);
    // Recorded before anything is asserted, so a failing step still has teardown
    // end the stand-in if `rocm` left it running.
    if let Some(pid) = std::fs::read_to_string(hung_gpu_check_pid_file(world))
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
    {
        world.recorded_descendant = Some(rocm_core::ProcessIdentity::capture(pid));
    }
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then(expr = "start ends with an error saying the GPU check did not finish within {int} seconds")]
async fn start_ends_saying_the_gpu_check_did_not_finish(world: &mut E2eWorld, seconds: u32) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let rc = world.cli_rc.expect("no `rocm comfyui start` was run");
    assert_ne!(
        rc, -1,
        "`rocm comfyui start` did not end by itself:\n{stderr}"
    );
    assert_ne!(
        rc, 0,
        "start must fail:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let expected =
        format!("ComfyUI's AMD GPU check did not finish within {seconds} seconds and was stopped.");
    assert!(
        stderr.contains(&expected),
        "wanted `{expected}` in:\n{stderr}"
    );
    assert!(
        stderr.contains("No CPU mode was used"),
        "the error must say no CPU mode was used:\n{stderr}"
    );
    for fallback in ["falling back", "CPU fallback", "Running on CPU"] {
        assert!(!stderr.contains(fallback), "{stderr}");
    }
    assert!(
        !stdout.contains("status:") && !stdout.contains("URL:"),
        "start must print no result:\n{stdout}"
    );
}

#[then("the Python that was checking the GPU was ended")]
async fn the_hung_python_was_ended(world: &mut E2eWorld) {
    let text = std::fs::read_to_string(hung_gpu_check_pid_file(world)).unwrap_or_default();
    let pid: u32 = text
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("the stand-in Python never wrote its process id: {text:?}"));
    assert_eq!(
        rocm_core::identity_state(&rocm_core::ProcessIdentity::capture(pid)),
        rocm_core::IdentityState::Gone,
        "the Python the GPU check started (pid {pid}) was left running"
    );
}

#[then("rocm-cli saved no record of a started ComfyUI and nothing answers on that port")]
async fn nothing_was_started(world: &mut E2eWorld) {
    assert!(
        !running_state_path(world).exists(),
        "start saved a record of a ComfyUI it did not start at {}",
        running_state_path(world).display()
    );
    // The folder `start` writes its run log to, the one the logs scenario above
    // plants `start-e2e.log` in and `rocm comfyui logs` then shows.
    let logs = comfyui_run_log_path(world)
        .parent()
        .expect("the run log has a folder")
        .to_path_buf();
    let run_logs = e2e_cucumber::comfyui_gpu::run_logs_in(&logs)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", logs.display()));
    assert!(
        run_logs.is_empty(),
        "start began a run log in {}: {run_logs:?}",
        logs.display()
    );
    let port = world
        .comfyui_gpu_port
        .expect("no step started ComfyUI, so there is no port to ask");
    assert!(
        std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_secs(1),
        )
        .is_err(),
        "something answers on port {port}"
    );
}

#[when("the user runs the command the error named")]
async fn run_the_command_the_error_named(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    // Taken from the error itself, so the advice is what gets run.
    let command = stderr
        .split('`')
        .skip(1)
        .step_by(2)
        .find(|text| text.starts_with("rocm "))
        .unwrap_or_else(|| panic!("the error names no `rocm ...` command:\n{stderr}"));
    let args: Vec<&str> = command.split_whitespace().skip(1).collect();
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("that command succeeds and says whether the AMD GPU is detected")]
async fn named_command_says_whether_the_gpu_is_detected(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().unwrap_or_default();
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the command the error named failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    // A result line of `rocm examine`, not any text about a GPU: the error's
    // advice has to be a command that answers the question it raised.
    if let Err(why) = e2e_cucumber::comfyui_gpu::check_examine_result(&stdout) {
        panic!("the command the error named does not say whether an AMD GPU is detected: {why}");
    }
}
