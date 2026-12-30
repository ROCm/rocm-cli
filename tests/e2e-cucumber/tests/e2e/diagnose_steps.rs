// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `diagnose.feature`: `rocm diagnose` matches (a pasted symptom, `--model`,
//! `--distro`) and `rocm fix` listings, previews, printed verify commands and failing fixes.
//!
//! Most steps run the CLI piped. The one that must reach the `[y/N]` prompt of
//! `rocm fix` runs under a pseudo-terminal, since piped stdin is never a terminal.
//! Hardware and distro scenarios plant a simulated host under `host-root` in the
//! isolated directory and point the CLI at it with `ROCM_CLI_TEST_HOST_ROOT`.

use cucumber::{given, then, when};
use e2e_cucumber::command_words as cmd;

use crate::E2eWorld;
use crate::e2e::lifecycle_steps;
use crate::e2e::tui_driver::{TuiSession, default_timeout};
// The note the text report prints under a cause the paste did not contribute
// to (diagnose-63/-64) is read from the library's own constant rather than
// typed again here, so the real binary's output is held to the one string the
// renderer prints from.
use rocm_core::diagnose::{ESCAPED_COMMAND_NOTE, SYMPTOM_DID_NOT_CONTRIBUTE_NOTE};
// fix-9's "sees both GPUs" line, read from the constant the check builds it
// from, so diagnose-107 and diagnose-110 cannot pass on a reworded message.
use rocm_core::diagnose::IGPU_BOTH_GPUS_VISIBLE_EVIDENCE;
use rocm_core::gguf_fit::{DEDICATED_VRAM_OPENING, SHARED_POOL_OPENING};
use rocm_core::gguf_source::MAX_PROBED_QUANTIZATIONS;

/// A symptom string that scores a catalog match on both Linux and Windows. It
/// keys off `check_1_arch_not_in_wheel` (a `LINUX_AND_WINDOWS` checker), which
/// scores 50 on the `HSA_STATUS_ERROR_INVALID_ISA` keyword on most hosts — the
/// covered-arch penalty only applies when a framework arch list is present, so
/// with none installed the match always renders. (On an APU beside a discrete
/// GPU whose torch covers only the discrete one, the integrated-GPU cause takes
/// the paste instead; that is still a match.) (The earlier
/// "/dev/kfd" symptom keyed only off the Linux-only render-group checker and so
/// produced no match on Windows.) The specific fix-id is environment-dependent,
/// so scenarios assert the shape of a match, not the id.
const KNOWN_SYMPTOM: &str = "HSA_STATUS_ERROR_INVALID_ISA";

/// The error text a vLLM engine-startup import failure leaves behind, as a user
/// would paste it. `libtorch_cuda.so` is the token that carries it: a ROCm build
/// of torch ships `libtorch_hip.so` and never that file, so it scores on its own
/// without needing the rest of the traceback.
const ENGINE_IMPORT_SYMPTOM: &str =
    "vllm engine fails to start: OSError: libtorch_cuda.so: cannot open shared object file";

/// The catalog entry [`ENGINE_IMPORT_SYMPTOM`] must reach.
const ENGINE_IMPORT_FIX_ID: &str = "fix-17-torch-dlpack";

/// The line a vLLM engine logs when one of its compiled extensions did not load
/// and the engine then calls an op that extension registers, copied from a real
/// launch (ROCMAI-1058). Pasted as is, apostrophes and process prefix included,
/// because that is what a user copies out of the log.
const EXTENSION_LOAD_SYMPTOM: &str = "(EngineCore pid=629513) ERROR 11-16 11:48:44 \
     [core.py:1374] AttributeError: '_OpNamespace' '_C' object has no attribute \
     'get_cuda_view_from_cpu_tensor'";

/// The catalog entry [`EXTENSION_LOAD_SYMPTOM`] must reach.
const EXTENSION_LOAD_FIX_ID: &str = "fix-23-vllm-extension-load";

/// The lines a vLLM engine writes when it faults on the GPU while filling its KV
/// cache, from the report behind ROCm/rocm-cli issue 1132 with the timestamps
/// dropped: vLLM's identity is on the neighbouring lines, as in a pasted log.
const GPU_MEMORY_FAULT_SYMPTOM: &str = "(EngineCore pid=4242) INFO GPU KV cache size: 916,000 \
     tokens\n(EngineCore pid=4242) WARNING GPU stall detected after 30 s, possible device \
     memory fault\n:0:rocdevice.cpp:3000: HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION in \
     at::native::FillFunctor<signed char>";

/// The same fault from a program that is not vLLM.
const OTHER_PROGRAM_GPU_FAULT_SYMPTOM: &str = ":0:rocdevice.cpp:3000: \
     HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION in at::native::FillFunctor<signed char>";

/// The catalog entry [`GPU_MEMORY_FAULT_SYMPTOM`] must reach.
const GPU_MEMORY_FAULT_FIX_ID: &str = "fix-24-vllm-gpu-memory-fault";

/// The command fix-24 tells the user to run, value included. Typed out rather
/// than read from the CLI so that changing the recommended reservation is a
/// deliberate edit here too (see `check_24_vllm_gpu_memory_fault` in
/// crates/rocm-core/src/diagnose/engine.rs).
const GPU_MEMORY_FAULT_PLAN_COMMAND: &str =
    "rocm serve <model> --engine vllm --gpu-memory-utilization 0.3";

/// A print-only recipe (no runner, applies on linux+windows) whose `--dry-run`
/// is deterministic across environments — used for the preview scenario. Other
/// recipes gate on host state (e.g. `$USER`) and return non-zero even for a
/// dry-run, which would make the assertion host-dependent.
const PREVIEW_FIX_ID: &str = "fix-1-arch";

/// A recipe that would really change the machine, used to prove the CLI asks
/// first. Of the entries the CLI carries out, this is the only one that
/// reaches the confirmation gate on a host with nothing installed:
/// `fix-2-unset-override`
/// never calls it on Linux, `fix-4-render-group` exits early once the user is
/// already in the groups, and `fix-6-path` exits early with "no ROCm install
/// found". This one needs only `--device-index`, which the scenario supplies.
const MUTATING_FIX_ID: &str = "fix-9-igpu-dgpu";

/// The recipe used to prove a failed or timed-out helper command is explained
/// on stderr with exit code 4. `fix-4-render-group` is the only AUTO recipe whose
/// command-failure branch this suite can force deterministically: its helper
/// (`usermod`, run directly as root or via `sudo` otherwise) is resolved off
/// `$PATH`, so a scenario-controlled `$PATH` (see `command_fails_bin_dir`) can
/// stand a fake `usermod`/`sudo` in for it, failing or never finishing, without
/// needing real root or touching real group membership.
pub(crate) const COMMAND_FAILURE_FIX_ID: &str = "fix-4-render-group";

/// The Windows PATH-repair recipe at the center of ROCMAI-449. Its own e2e
/// coverage lives here rather than being folded into [`MUTATING_FIX_ID`]'s
/// scenario: unlike every other fix-recipe mock in this file, there is no
/// precedent for faking the thing under test (`powershell.exe`/`setx.exe`
/// itself), so these scenarios run the real write against the real
/// User-scope PATH on a `@requires-os:windows` lane instead -- see
/// `lifecycle_steps::stage_user_path_for_test` for how that stays restorable.
const PATH_FIX_ID: &str = "fix-6-path";

/// The directory stood in for a HIP SDK install root, inside the scenario's
/// isolated root. `fix-6-path` resolves its bin dir from `$HIP_PATH` (or the
/// newest real ROCm install if unset), so pointing `HIP_PATH` here with a real
/// `bin` subdirectory on disk is enough to reach the PATH read/plan/write
/// logic without a real ROCm install.
fn path_fix_sdk_dir(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-hip-sdk")
}

/// The bin dir `fix-6-path` would prepend to the User PATH, under
/// [`path_fix_sdk_dir`].
fn path_fix_bin_dir(world: &E2eWorld) -> std::path::PathBuf {
    path_fix_sdk_dir(world).join("bin")
}

/// A real pre-existing User PATH value containing an apostrophe, the way
/// `C:\Users\O'Brien\bin` would appear on a host with that username. Not a
/// contrived edge case -- see `ps_single_quote_escape`'s doc comment in
/// `crates/rocm-core/src/quoting.rs` -- and chosen so [`assert_path_fix_prepended_with_apostrophe_intact`]
/// can prove the escaped write script still parses correctly against a real
/// `powershell.exe`, not just the unit test's simulated one.
const PATH_FIX_EXISTING_USER_PATH: &str = r"C:\Users\O'Brien\bin;C:\Windows\System32";

/// Every fix-id in the closed catalog, in the order `rocm fix` lists them.
///
/// A duplicate of the catalog, on purpose: a test that derived this list from
/// the same source it checks could not notice a change to it.
///
/// The catalog is a closed list that external tooling reads and reproduces —
/// the ids, their OS scope, and which four are auto-applicable are all part of
/// the CLI's published contract, not private detail. Changing the catalog
/// changes that contract, and this is the assertion that says so out loud.
/// When it fires, update this list along with whatever documents the catalog;
/// do not relax it.
const CATALOG_FIX_IDS: &[&str] = &[
    "fix-1-arch",
    "fix-2-unset-override",
    "fix-3-rocm-kernel",
    "fix-4-render-group",
    "fix-5-amdgpu-load",
    "fix-6-path",
    "fix-7-stale-repos",
    "fix-8-wheel-rocm",
    "fix-9-igpu-dgpu",
    "fix-10-container",
    "fix-11-iommu",
    "fix-12-installer",
    "fix-13-hip-sdk-missing",
    "fix-14-adrenalin-too-old",
    "fix-15-msvc-redist",
    "fix-16-vllm-oom",
    "fix-17-torch-dlpack",
    "fix-wsl-1-gpu-not-exposed",
    "fix-wsl-2-dxcore-missing",
    "fix-wsl-3-rocdxg-missing",
    "fix-wsl-4-rocdxg-not-linked",
    "fix-wsl-5-distro-too-old",
    "fix-wsl-6-host-driver-too-old",
    "fix-wsl-7-wsl1",
    "fix-18-comgr-conflict",
    "fix-19-shm-too-small",
    "fix-21-msvc-redist-outdated",
    "fix-22-display-driver-old",
    // The catalog's one DIAGNOSE-ONLY entry, carrying an `info-` id because it
    // has no fix to offer. It is in the catalog all the same: `rocm diagnose`
    // prints `apply with: rocm fix info-20-gpu-no-rocm-support` for it, so
    // `rocm fix` has to resolve that id -- by naming the problem and changing
    // nothing. Leaving it out here would let the two published forms drift.
    "info-20-gpu-no-rocm-support",
    "fix-23-vllm-extension-load",
    "fix-24-vllm-gpu-memory-fault",
    "fix-25-apu-unified-memory",
    "fix-26-mixed-vendor-gpus",
    // No checker produces this one: the Lemonade engine's backend test run
    // raises it, with the binary and the exit code in hand. `rocm fix` still
    // has to resolve it, because the engine prints `apply with: rocm fix
    // fix-27-llamacpp-backend-crash` for it (ROCMAI-545).
    "fix-27-llamacpp-backend-crash",
];

/// The fixes the CLI carries out itself **on the host running the suite**.
///
/// Pinned exactly: a mode quietly promoted to AUTO would begin changing
/// machines that callers had been told it only ever advised on.
///
/// Host-dependent because the catalog is. `fix-2-unset-override` persists the
/// change through `setx` on Windows but only reports on Linux, where its runner
/// takes no options and never writes. `fix-9-igpu-dgpu` is on neither list: it
/// acts only once `--device-index` names a target, and is marked NEEDS-ARG.
/// Both used to claim AUTO everywhere, which is the defect this pins.
fn auto_applicable_fix_ids() -> &'static [&'static str] {
    if cfg!(windows) {
        return &["fix-2-unset-override", "fix-6-path"];
    }
    // WSL is its own catalog family, not "Linux with a flag", so `cfg!` cannot
    // answer this -- it is a property of the running host. `fix-4-render-group`
    // is bare-metal only and `fix-2-unset-override` only reports there, which
    // leaves one entry the CLI actually carries out.
    if e2e_cucumber::capability::host_capability().is_wsl {
        return &["fix-6-path"];
    }
    &["fix-4-render-group", "fix-6-path"]
}

/// The one catalog entry whose behaviour splits by platform: it persists the
/// change through `setx` on Windows, while on Linux `run_unset_override_linux`
/// takes no options and only reports where the value is set.
const PLATFORM_SPLIT_FIX_ID: &str = "fix-2-unset-override";

/// What that entry does on the host running the suite. The listing has to agree
/// with the machine in front of it — claiming AUTO on Linux is what told users
/// a change was coming that never came.
const fn platform_split_marker_here() -> &'static str {
    // Windows persists the change; Linux and WSL both run the arm that only
    // reports, so both see PRINT-ONLY.
    if cfg!(windows) { "AUTO" } else { "PRINT-ONLY" }
}

/// The entry the CLI will carry out, but not until it is told which device to
/// pin. Asked plainly it prints the identifying query and stops.
const NEEDS_ARGUMENT_FIX_ID: &str = "fix-9-igpu-dgpu";

/// The argument it is waiting for. Named in the flags line, so a reader is not
/// left to find it in the notes.
const NEEDS_ARGUMENT_FLAG: &str = "--device-index";

/// The marker in a listing row — the contents of its first `[...]` group.
///
/// Read rather than matched against a padded literal, so the assertions do not
/// break when a longer marker widens the column.
fn row_marker(line: &str) -> Option<&str> {
    let open = line.find('[')?;
    let close = line[open..].find(']')? + open;
    Some(line[open + 1..close].trim())
}

/// A WSL distribution name no host will have. Deliberately not a plausible one:
/// the scenario must fail for "this machine does not exist", never because the
/// runner happened to have a distro by that name.
const UNREACHABLE_DISTRO: &str = "rocm-cli-e2e-no-such-distro";

/// The WSL entry whose remedy is entirely on the Windows host, so the CLI can
/// only ever explain it. Applies on WSL, which is what makes the scenario a test
/// of "explained, not attempted" rather than of the wrong-OS refusal.
const WSL_HOST_SIDE_FIX_ID: &str = "fix-wsl-6-host-driver-too-old";

/// Causes that can only exist on bare-metal Linux: they name the amdgpu module,
/// /dev/kfd, the render group, or the distro package manager, none of which
/// govern anything under WSL2.
const BARE_METAL_ONLY_FIX_IDS: &[&str] = &[
    "fix-3-rocm-kernel",
    "fix-4-render-group",
    "fix-5-amdgpu-load",
    "fix-7-stale-repos",
    "fix-10-container",
    "fix-11-iommu",
    "fix-12-installer",
    // The GTT aperture and the TTM page limit are amdgpu/TTM module parameters
    // on the distro's own kernel command line, which governs nothing under
    // WSL2: there the GPU is reached through /dev/dxg and the Windows host
    // driver.
    "fix-25-apu-unified-memory",
];

/// A catalog entry that cannot apply on the host running the suite, whichever
/// host that is. Both are print-only, so the run stops at the OS gate without
/// reaching any recipe that could touch the machine.
const fn fix_id_for_the_other_os() -> &'static str {
    if cfg!(windows) {
        "fix-5-amdgpu-load" // linux-only
    } else {
        "fix-13-hip-sdk-missing" // windows-only
    }
}

/// The entry for a code object manager library belonging to a different
/// installation than the active runtime. Advisory by design: both remedies can
/// break a working Python environment.
const COMGR_CONFLICT_FIX_ID: &str = "fix-18-comgr-conflict";

/// The entry for a `/dev/shm` too small for a serving workload.
const SHM_TOO_SMALL_FIX_ID: &str = "fix-19-shm-too-small";

/// The allowance below which the CLI reports `SHM_TOO_SMALL_FIX_ID` (rocm-core's
/// `SHM_MIN_BYTES`, which the fix notes publish as "below 1 GiB").
const SHM_REPORTED_BELOW_BYTES: u64 = 1024 * 1024 * 1024;

/// Contents planted in the scenario's own shell rc file. The assertion is that
/// this survives the run byte for byte.
const PLANTED_RC: &str = "# planted by the e2e suite; the fix must not touch this\n";

/// The home directory handed to the fix under test, inside the scenario's
/// isolated root. `fix-9` appends to a shell rc file under `$HOME`, and the
/// piped harness otherwise lets the CLI inherit the runner's real one — so
/// without this the scenario would read (and a regression could edit) the
/// dotfiles of whoever is running the suite.
fn fix_home(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fix-home")
}

/// The rc file `fix-9` resolves to under [`fix_home`]. `shell_rc_file` picks
/// `.zshrc` when `$SHELL` names zsh, so the scenario pins `$SHELL` to bash and
/// this stays `.bashrc` regardless of the runner's login shell.
fn fix_rc_file(world: &E2eWorld) -> std::path::PathBuf {
    fix_home(world).join(".bashrc")
}

/// The directory this scenario stands in for `$PATH`, holding the fake
/// `usermod`/`sudo` scripts. Scoped under the scenario's isolated root so it is
/// cleaned up with everything else.
fn command_fails_bin_dir(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin")
}

/// Where the fake `usermod`/`sudo` record each call, one `<name> <args>` line
/// per call. Outside [`command_fails_bin_dir`] so it is not on the CLI's PATH.
pub(crate) fn render_group_helper_log(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin-calls.log")
}

/// The `$USER` the render-group scenarios run the fix as.
pub(crate) const RENDER_GROUP_USER: &str = "e2e-test-user";

/// The line `fix-4-render-group` prints once the user was added. Built from
/// the same user the scenario sets, and absent from every failure path.
fn render_group_success_line() -> String {
    format!("Added {RENDER_GROUP_USER} to render,video.")
}

// ── Given ──────────────────────────────────────────────────────────

#[given("a user who hit a known ROCm failure")]
async fn user_hit_known_failure(world: &mut E2eWorld) {
    world.model_name = Some(KNOWN_SYMPTOM.to_string());
}

#[given("a user who hit a failure the CLI does not recognise")]
async fn user_hit_unknown_failure(world: &mut E2eWorld) {
    world.model_name = Some("xyzzy totally unrelated gibberish".to_string());
}

#[given("a user whose vLLM server ran out of GPU memory")]
async fn user_hit_vllm_oom(world: &mut E2eWorld) {
    world.model_name = Some(
        "vllm: torch.OutOfMemoryError: HIP out of memory. Tried to allocate 7.21 GiB.".to_string(),
    );
}

/// The separator is `ESC E` (`NEL`), deliberately, not `\n` or `\r`. Both of
/// those were already split on by the time this scenario was written; `NEL` is
/// what a `rich`/curses progress UI emits to advance a line, and it is what the
/// two-character allowlist did not cover. The anchor (`vllm`) and the OOM are on
/// different rendered lines, so no part of this paste is a vLLM fault.
#[given(
    "a user who pasted a capture naming vLLM and another engine's OOM on separate rendered lines"
)]
async fn user_pasted_a_capture_with_a_foreign_oom(world: &mut E2eWorld) {
    world.model_name = Some(
        "Downloading shards:  10%\u{1b}Evllm serve starting up\u{1b}E\
         Downloading shards:  90%\u{1b}E\
         llama.cpp: torch.OutOfMemoryError: CUDA out of memory. \
         Tried to allocate 7.21 GiB.\u{1b}E"
            .to_string(),
    );
}

/// A vLLM startup OOM as a user pastes it from the engine log: two lines, and
/// neither names vLLM, which is what made the old prefix necessary. The leading
/// line and the trailing spaces are there so "exactly as pasted" has something
/// to lose: a paste trimmed, split or re-joined would no longer compare equal.
const UNNAMED_VLLM_OOM_PASTE: &str = "INFO Loading model weights took 14.9 GiB\n\
     torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB  ";

#[given("a user who pasted a vLLM out-of-memory error that does not name vLLM")]
async fn user_pasted_unnamed_vllm_oom(world: &mut E2eWorld) {
    world.model_name = Some(UNNAMED_VLLM_OOM_PASTE.to_string());
}

/// The parts of [`PASTE_NAMING_THE_MACHINE`] that belong to the user's own
/// machine. None of them is a catalog word, so none can appear in a report
/// except by being copied from the paste.
const PASTED_MACHINE_DETAILS: [&str; 3] = ["e2e-paste-user", "e2e-paste-host", "e2e-paste-token"];

/// A vLLM startup OOM as pasted from a log that also names the user's home
/// directory, host and a token: the shape of paste that must not reach a
/// report meant for sharing.
const PASTE_NAMING_THE_MACHINE: &str = "torch.OutOfMemoryError: HIP out of memory. \
     Tried to allocate 2.00 GiB\n\
     File \"/home/e2e-paste-user/serve.py\" on e2e-paste-host, HF_TOKEN=e2e-paste-token";

/// A vLLM out-of-memory paste with non-ASCII text in it: an accented path
/// (two UTF-8 bytes), a box-drawing character (three) and an emoji beyond the
/// Basic Multilingual Plane (four, a surrogate pair once escaped).
const NON_ASCII_VLLM_PASTE: &str = "torch.OutOfMemoryError: HIP out of memory. \
     Tried to allocate 2.00 GiB\n\u{2502} File \"/home/jos\u{e9}/caf\u{e9}/serve.py\" \u{1f525}";

/// Where [`NON_ASCII_VLLM_PASTE`] is saved, inside the scenario's own root.
fn non_ascii_paste_file(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("engine-paste.txt")
}

/// Saved with the final line break an editor adds, which `--symptom-file`
/// removes, so the symptom the report records is the paste itself.
#[given("a user whose pasted vLLM error contains non-ASCII text, saved to a file")]
async fn user_saved_non_ascii_vllm_paste(world: &mut E2eWorld) {
    std::fs::write(
        non_ascii_paste_file(world),
        format!("{NON_ASCII_VLLM_PASTE}\n"),
    )
    .expect("failed to save the paste");
    world.model_name = Some(NON_ASCII_VLLM_PASTE.to_string());
}

#[when(
    "the user asks the CLI to diagnose that file in machine-readable form, naming vLLM as the engine"
)]
async fn user_diagnoses_non_ascii_file_naming_vllm(world: &mut E2eWorld) {
    let path = non_ascii_paste_file(world).display().to_string();
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom-file",
            &path,
            "--engine",
            "vllm",
            "--json",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("every byte the CLI printed is ASCII")]
async fn assert_stdout_is_ascii(world: &mut E2eWorld) {
    let stdout = world.cli_output.clone().expect("no diagnose output");
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0:\n{stdout}\n{:?}",
        world.cli_stderr
    );
    let stray: Vec<char> = stdout.chars().filter(|c| !c.is_ascii()).collect();
    assert!(
        stray.is_empty(),
        "--json must be ASCII on the wire, so a Windows console on the OEM code page shows \
         no mojibake; found {stray:?} in:\n{stdout}"
    );
}

#[then("the symptom in the report reads back exactly as the file held it")]
async fn assert_symptom_reads_back_exactly(world: &mut E2eWorld) {
    let pasted = world.model_name.clone().expect("no symptom set");
    let (report, output) = parsed_diagnosis(world);
    assert_eq!(
        report
            .pointer("/provenance/symptom")
            .and_then(serde_json::Value::as_str)
            .map(str::as_bytes),
        Some(pasted.as_bytes()),
        "decoded, the recorded symptom must be the paste byte for byte:\n{output}"
    );
}

/// A plain Python failure with no out-of-memory text in it and nothing to do
/// with vLLM.
#[given("a user who pasted a Python error that has nothing to do with vLLM")]
async fn user_pasted_unrelated_python_error(world: &mut E2eWorld) {
    world.model_name = Some(
        "Traceback (most recent call last):\n  File \"train.py\", line 3, in <module>\n\
         ZeroDivisionError: division by zero"
            .to_string(),
    );
}

#[given("a user who pasted a vLLM error that names their own machine")]
async fn user_pasted_vllm_error_naming_their_machine(world: &mut E2eWorld) {
    world.model_name = Some(PASTE_NAMING_THE_MACHINE.to_string());
}

#[given("a user who hit the vLLM engine-startup import failure")]
async fn user_hit_engine_import_failure(world: &mut E2eWorld) {
    world.model_name = Some(ENGINE_IMPORT_SYMPTOM.to_string());
}

#[given("a user who hit a vLLM compiled-extension load failure")]
async fn user_hit_extension_load_failure(world: &mut E2eWorld) {
    world.model_name = Some(EXTENSION_LOAD_SYMPTOM.to_string());
}

#[given("a user who hit a vLLM GPU memory fault while the KV cache was filled")]
async fn user_hit_gpu_memory_fault(world: &mut E2eWorld) {
    world.model_name = Some(GPU_MEMORY_FAULT_SYMPTOM.to_string());
}

#[given("a user who hit a GPU memory fault in a program that is not vLLM")]
async fn user_hit_other_programs_gpu_fault(world: &mut E2eWorld) {
    world.model_name = Some(OTHER_PROGRAM_GPU_FAULT_SYMPTOM.to_string());
}

#[given("a user who pasted a GPU memory fault that does not name vLLM")]
async fn user_pasted_unnamed_gpu_memory_fault(world: &mut E2eWorld) {
    world.model_name = Some(OTHER_PROGRAM_GPU_FAULT_SYMPTOM.to_string());
}

#[given("a user who has chosen the fix for the engine-startup import failure")]
async fn user_chose_engine_import_fix(world: &mut E2eWorld) {
    world.model_name = Some(ENGINE_IMPORT_FIX_ID.to_string());
}

#[given("a user who has chosen the fix for the missing MSVC runtime")]
async fn user_chose_msvc_runtime_fix(world: &mut E2eWorld) {
    world.model_name = Some("fix-15-msvc-redist".to_string());
}

#[given("a user who has chosen the fix for the GPU override")]
async fn user_chose_override_fix(world: &mut E2eWorld) {
    world.model_name = Some("fix-2-unset-override".to_string());
}

#[given("a user who has chosen the fix for ROCm missing from PATH")]
async fn user_chose_path_fix(world: &mut E2eWorld) {
    world.model_name = Some("fix-6-path".to_string());
}

#[given("a user who has chosen the fix for a missing render group")]
async fn user_chose_render_group_fix(world: &mut E2eWorld) {
    world.model_name = Some(COMMAND_FAILURE_FIX_ID.to_string());
}

#[given("a user who has chosen the fix for a framework wheel built for another ROCm release")]
async fn user_chose_wheel_mismatch_fix(world: &mut E2eWorld) {
    world.model_name = Some("fix-8-wheel-rocm".to_string());
}

#[then(
    "the printed commands and verify line avoid the constructs known to break in Windows PowerShell"
)]
async fn assert_printed_lines_avoid_powershell_hostile_syntax(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let mut lines: Vec<&str> = output
        .lines()
        .filter_map(|line| line.strip_prefix("  $ "))
        .filter(|c| !c.trim_start().starts_with('#'))
        .collect();
    // Every verify line is shown on Windows, the Linux one included (labelled).
    lines.extend(printed_verify_lines(output));
    // The rule lives in this crate because it does not depend on rocm-core. The
    // table in `fixtures/powershell_text_rule_cases.txt` holds it and the
    // rocm-core rule to the same answers.
    for line in lines {
        if let Some(why) = e2e_cucumber::powershell_text_rule::refusal(line) {
            panic!("`{line}` uses {why}");
        }
    }
}

#[then("the printed verify command is a PowerShell command that selects FileVersion")]
async fn assert_verify_is_powershell_selecting_version(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let verify = printed_verify_line(output);
    // Text only. `the_msvc_verify_runs_in_cmd_and_powershell` (rocm-core,
    // Windows only) runs the line.
    assert!(
        verify.starts_with("powershell -NoProfile -Command ") && verify.contains("FileVersion"),
        "expected a PowerShell command that prints FileVersion: {verify}"
    );
}

#[then("the printed Linux verify line shows the GPU without needing a compiler")]
async fn assert_linux_verify_shows_the_gpu(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let linux = output
        .lines()
        .find_map(|line| line.strip_prefix("Verify (Linux, WSL):"))
        .unwrap_or_else(|| panic!("the preview printed no Linux verify line:\n{output}"))
        .trim();
    // `rocminfo` lists the GPU agents. `hipcc` is the compiler a runtime-only
    // Linux install does not have, so a line that runs it fails there even
    // with PATH fixed. Text only: the line is not run here, because a Linux
    // lane without ROCm has no `rocminfo`.
    assert!(
        linux.starts_with("rocminfo") && !linux.contains("hipcc"),
        "the Linux verify line must show the GPU and not need hipcc: {linux}"
    );
    // The line every OS can run stays free of anything only Linux has.
    let shared = printed_verify_line(output);
    assert!(
        !shared.contains("rocminfo"),
        "the Windows verify line must not need rocminfo: {shared}"
    );
}

#[then("the printed Linux verify line reads the override without needing Python")]
async fn assert_linux_verify_reads_the_override_without_python(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let linux = output
        .lines()
        .find_map(|line| line.strip_prefix("Verify (Linux, WSL):"))
        .unwrap_or_else(|| panic!("the preview printed no Linux verify line:\n{output}"))
        .trim();
    // A stock Ubuntu has `python3` and no `python`, so a line that runs either
    // fails there after a correct fix. Text only: the line is run, with an
    // empty PATH, by `the_override_linux_verify_runs_with_nothing_on_path` in
    // rocm-core (Unix hosts).
    assert!(
        linux.contains("HSA_OVERRIDE_GFX_VERSION") && !linux.contains("python"),
        "the Linux verify line must read the override without Python: {linux}"
    );
    // The line every OS can run is the one that needs `python`.
    let shared = printed_verify_line(output);
    assert!(
        shared.starts_with("python -c "),
        "the plain verify line is the python one: {shared}"
    );
}

#[then("the printed notes say a stock Linux install has python3 and not python")]
async fn assert_notes_name_the_python3_case(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    // The claim is about the two verify lines printed above: the plain one runs
    // `python` and fails on a stock Ubuntu, the Linux one does not. The
    // assertion in `assert_linux_verify_reads_the_override_without_python` is
    // what makes the note's statement about the Linux line true.
    assert!(
        output
            .lines()
            .any(|line| line.strip_prefix("Note:").is_some_and(|note| {
                note.contains("python3")
                    && note.contains("`python`")
                    && note.contains("Verify (Linux, WSL)")
            })),
        "no note names the python3 case:\n{output}"
    );
}

#[then("the printed notes say a runtime-only Linux install has no hipcc")]
async fn assert_notes_name_the_runtime_only_case(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    // The claim is about the two verify lines printed above: the one that runs
    // `hipcc` fails on a runtime-only install, the Linux one does not. The
    // assertion in `assert_linux_verify_shows_the_gpu` is what makes the note's
    // statement about the Linux line true.
    assert!(
        output
            .lines()
            .any(|line| line.strip_prefix("Note:").is_some_and(|note| {
                note.contains("runtime-only")
                    && note.contains("hipcc")
                    && note.contains("Verify (Linux, WSL)")
            })),
        "no note names the runtime-only case:\n{output}"
    );
}

#[then("the printed notes say to run its pip lines as the diagnosed environment's interpreter")]
async fn assert_notes_name_the_interpreter_for_pip(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    // The advice is about the printed `pip` lines: a bare `pip` changes the
    // environment on PATH, so the note has to name the `-m pip` form and
    // where the interpreter comes from, `python_environment` in `--json`.
    assert!(
        output
            .lines()
            .any(|line| line.strip_prefix("Note:").is_some_and(|note| {
                note.contains("`<interpreter> -m pip ...`") && note.contains("python_environment")
            })),
        "no note says which interpreter to run the pip lines as:\n{output}"
    );
    assert!(
        output
            .lines()
            .any(|line| line.trim_start().starts_with("$ pip ")),
        "the preview prints no pip line for the note to be about:\n{output}"
    );
}

#[then(
    "the printed verify line checks the user belongs to the group that owns the GPU compute device, and shows that group"
)]
async fn assert_render_group_verify_shows_the_kfd_owner(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let verify = printed_verify_line(output);
    // The cause tells the user to join the group that owns `/dev/kfd`, which
    // need not be `render`, so the check has to accept that group and show
    // it. Text only: the line needs a Linux host to run, and
    // `the_render_group_verify_accepts_the_group_that_owns_kfd` in
    // crates/rocm-core/src/diagnose/linux.rs runs it with stand-in tools. That
    // `rocm diagnose` prints this same line is held by
    // `the_render_group_fix_verify_matches_the_catalog_copy` there; both read
    // one constant.
    assert!(
        verify.starts_with("groups ")
            && verify.contains("stat -c %G /dev/kfd")
            && verify.contains("ls -l /dev/kfd"),
        "the verify line must check the group that owns /dev/kfd and list it: {verify}"
    );
}

#[then("the printed title names the X.Y release, not the major version")]
async fn assert_wheel_mismatch_title_names_the_release(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let title = output
        .lines()
        .find_map(|line| line.strip_prefix("Fix:"))
        .unwrap_or_else(|| panic!("the preview printed no Fix: line:\n{output}"))
        .trim();
    // Text only. The comparison the title describes, `X.Y` and not the bare
    // major, is held by `the_wheel_mismatch_compares_the_x_y_release_and_says_so`
    // in crates/rocm-core/src/diagnose/host.rs.
    assert!(
        title.contains("X.Y") && !title.contains("major"),
        "the title must name the X.Y release it compares: {title}"
    );
}

/// Every `Verify` line the preview printed: the plain one and the Linux one.
fn printed_verify_lines(output: &str) -> Vec<&str> {
    output
        .lines()
        .filter_map(|line| {
            line.strip_prefix("Verify:")
                .or_else(|| line.strip_prefix("Verify (Linux, WSL):"))
        })
        .map(str::trim)
        .collect()
}

fn printed_verify_line(output: &str) -> &str {
    output
        .lines()
        .find_map(|line| line.strip_prefix("Verify:"))
        .map_or_else(
            || panic!("the preview printed no Verify: line:\n{output}"),
            str::trim,
        )
}

#[given("a user who has chosen a known fix")]
async fn user_chose_known_fix(world: &mut E2eWorld) {
    world.model_name = Some(PREVIEW_FIX_ID.to_string());
}

#[given("a user who has chosen a fix that needs sudo and a re-login")]
async fn user_chose_fix_needing_sudo_and_relogin(world: &mut E2eWorld) {
    world.model_name = Some(COMMAND_FAILURE_FIX_ID.to_string());
}

#[given("a user who has chosen the fix for a shadowed compilation library")]
async fn user_chose_comgr_conflict_fix(world: &mut E2eWorld) {
    world.model_name = Some(COMGR_CONFLICT_FIX_ID.to_string());
}

#[given("a user who names a fix the CLI does not offer")]
async fn user_named_unknown_fix(world: &mut E2eWorld) {
    world.model_name = Some("fix-does-not-exist".to_string());
}

#[given("a fix the CLI carries out on one kind of machine and only explains on another")]
async fn user_chose_platform_split_fix(world: &mut E2eWorld) {
    world.model_name = Some(PLATFORM_SPLIT_FIX_ID.to_string());
}

#[given("a user who has chosen a fix that cannot run until it is told what to act on")]
async fn user_chose_fix_needing_an_argument(world: &mut E2eWorld) {
    world.model_name = Some(NEEDS_ARGUMENT_FIX_ID.to_string());
}

#[given("a user who has chosen a fix that would change the machine")]
async fn user_chose_mutating_fix(world: &mut E2eWorld) {
    let rc_file = fix_rc_file(world);
    std::fs::create_dir_all(fix_home(world)).expect("failed to create the scenario's home dir");
    std::fs::write(&rc_file, PLANTED_RC).expect("failed to plant the shell rc file");
    world.model_name = Some(MUTATING_FIX_ID.to_string());
}

#[given("a user who has chosen a fix meant for a different operating system")]
async fn user_chose_fix_for_another_os(world: &mut E2eWorld) {
    world.model_name = Some(fix_id_for_the_other_os().to_string());
}

#[given("a user who has approved a fix whose helper command will fail")]
async fn user_approved_fix_that_will_fail(world: &mut E2eWorld) {
    plant_render_group_helpers(world, "exit 1");
}

#[given("a user who has approved a fix whose helper command never finishes")]
async fn user_approved_fix_that_never_finishes(world: &mut E2eWorld) {
    // `exec`, so the process `rocm` started *is* the sleep: the executor stops
    // only its direct child, and a `sleep` left as the shell's own child would
    // outlive the scenario by ten minutes. The absolute path because the
    // scenario's PATH holds only the stand-ins.
    plant_render_group_helpers(world, "exec /bin/sleep 600");
}

/// Stands fake `usermod`/`sudo` scripts in for the fix's helper on a `$PATH`
/// holding nothing else. Each appends `<name> <args>` to
/// [`render_group_helper_log`] and then runs `tail`, so a scenario can say
/// both what the CLI reported and what it asked the helper to do.
pub(crate) fn plant_render_group_helpers(world: &mut E2eWorld, tail: &str) {
    let bin_dir = command_fails_bin_dir(world);
    std::fs::create_dir_all(&bin_dir).expect("failed to create the scenario's fake PATH dir");
    let log = render_group_helper_log(world);
    let log = log.to_str().expect("the scenario root is UTF-8");
    assert!(
        !log.contains('\''),
        "the helper log path is single-quoted in the stand-in script: {log}"
    );
    // `usermod` only has to exist for the `which` probe; the command actually run
    // -- `usermod` directly if already root, `sudo usermod ...` otherwise -- goes
    // through one of these two scripts either way.
    for name in ["usermod", "sudo"] {
        let script = bin_dir.join(name);
        let body = format!("#!/bin/sh\necho \"{name} $*\" >> '{log}'\n{tail}\n");
        rocm_core::fake_executable::write_fake_executable(&script, body)
            .unwrap_or_else(|e| panic!("failed to write fake {name}: {e}"));
    }
    // The fix reads which groups to add before it runs anything: the group
    // that owns `/dev/kfd` (`stat`) and which groups the host has (`getent`).
    // On this PATH the answers are `render`, and both `render` and `video`, on
    // every runner, GPU or not, so the command asked for is `render,video`.
    for (name, body) in [
        ("stat", "#!/bin/sh\necho 'crw-rw----|root|render'\n"),
        (
            "getent",
            "#!/bin/sh\necho 'render:x:110:'\necho 'video:x:44:'\n",
        ),
    ] {
        rocm_core::fake_executable::write_fake_executable(&bin_dir.join(name), body)
            .unwrap_or_else(|e| panic!("failed to write fake {name}: {e}"));
    }
    // Restricting `$PATH` to only the fakes above also makes the recipe's
    // root-detection deterministic: it shells out to `id -u`, which is not on
    // this PATH, so the spawn itself fails and reads as "not root" regardless of
    // who runs the suite -- the same `sudo usermod` branch runs on every host,
    // CI or developer machine, root or not.
    world.command_env.push(("PATH", bin_dir.into_os_string()));
    world.command_env.push(("USER", RENDER_GROUP_USER.into()));
    world.model_name = Some(COMMAND_FAILURE_FIX_ID.to_string());
}

#[given("a user who has chosen a WSL remedy that belongs on the Windows host")]
async fn user_chose_wsl_host_remedy(world: &mut E2eWorld) {
    world.model_name = Some(WSL_HOST_SIDE_FIX_ID.to_string());
}

#[given("a user who refers to a cause by its position in the diagnosis")]
async fn user_named_diagnosis_position(world: &mut E2eWorld) {
    // Quoted deliberately: unquoted, the shell treats `#1` as a comment and the
    // CLI never sees it. The product behaviour under test is what happens when
    // the argument does arrive.
    world.model_name = Some("#1".to_string());
}

#[given("a Windows host with a HIP SDK install and an apostrophe already on the real User PATH")]
async fn user_on_windows_with_hip_sdk_and_apostrophe_path(world: &mut E2eWorld) {
    let bin_dir = path_fix_bin_dir(world);
    std::fs::create_dir_all(&bin_dir)
        .expect("failed to create the scenario's fake HIP SDK bin dir");
    world
        .command_env
        .push(("HIP_PATH", path_fix_sdk_dir(world).into_os_string()));
    // Captured and restored by `LifecycleState`'s `Drop` (see
    // `stage_user_path_for_test`), the same guarantee the lifecycle Windows
    // scenarios get for the same machine-global state.
    lifecycle_steps::stage_user_path_for_test(world, PATH_FIX_EXISTING_USER_PATH);
    world.model_name = Some(PATH_FIX_ID.to_string());
}

#[given("a Windows host with a HIP SDK install and no way to resolve PowerShell")]
async fn user_on_windows_with_hip_sdk_and_no_powershell(world: &mut E2eWorld) {
    let bin_dir = path_fix_bin_dir(world);
    std::fs::create_dir_all(&bin_dir)
        .expect("failed to create the scenario's fake HIP SDK bin dir");
    world
        .command_env
        .push(("HIP_PATH", path_fix_sdk_dir(world).into_os_string()));
    deny_powershell(world);
    world.model_name = Some(PATH_FIX_ID.to_string());
}

#[given("a Windows host where PowerShell cannot be found")]
async fn windows_host_without_powershell(world: &mut E2eWorld) {
    deny_powershell(world);
}

#[given("a user who has chosen the fix that hides the integrated GPU")]
async fn user_chose_igpu_fix(world: &mut E2eWorld) {
    world.model_name = Some(MUTATING_FIX_ID.to_string());
}

/// Gives the CLI an empty `PATH`, so its own PowerShell reads cannot start.
///
/// It denies PowerShell only. The CLI starts both programs by bare name, and
/// on Windows Rust's `Command` looks for a bare name in the CLI's own
/// directory, then the system directory (System32), then the Windows
/// directory, and only then in the CLI's `PATH` (empty here). `setx.exe` is in
/// System32, so it is still found; `powershell.exe` is in a subdirectory of
/// System32 that only `PATH` reaches, so it is not. What keeps each
/// scenario off the runner's real User environment, should the read guard
/// regress, is the scenario's own: fix-6 (diagnose-39) writes through
/// PowerShell, which cannot start; fix-2 (diagnose-69) would read both scopes
/// as unset and find nothing to clear; fix-9 (diagnose-70) is only previewed.
fn deny_powershell(world: &mut E2eWorld) {
    // An empty child PATH means the CLI's own `Command::new("powershell")`
    // cannot resolve the binary at all -- `powershell.exe` lives under
    // `System32\WindowsPowerShell\v1.0`, which Windows does NOT search
    // unconditionally the way it does System32 itself, so this is a real
    // instance of the "PowerShell missing" cause `ps_env_scope`'s doc comment
    // names, not a faked one. No capture/restore is needed: see above for why
    // none of the three scenarios can write the real User environment.
    world.command_env.push(("PATH", std::ffi::OsString::new()));
}

// ── When ───────────────────────────────────────────────────────────

#[given("a user who asks to diagnose a machine that does not exist")]
async fn user_named_a_missing_machine(world: &mut E2eWorld) {
    world.model_name = Some(UNREACHABLE_DISTRO.to_string());
}

#[when("the user asks the CLI to diagnose that machine")]
async fn user_diagnoses_named_machine(world: &mut E2eWorld) {
    let distro = world.model_name.clone().expect("no machine named");
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--distro", &distro]);
    // The refusal goes to stderr; keep both so the assertions can read whichever
    // stream carried it without caring which.
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to diagnose that symptom")]
async fn user_diagnoses(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    let (stdout, _, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--symptom", &symptom]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to diagnose that symptom in machine-readable form")]
async fn user_diagnoses_json(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    let (stdout, _, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--symptom", &symptom, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

/// Diagnose the scenario's symptom, naming `engine` as where it came from.
/// Keeps stdout, stderr and the exit code apart: a refusal is judged on all
/// three.
fn diagnose_naming_engine(world: &mut E2eWorld, engine: &str) {
    let symptom = world.model_name.clone().expect("no symptom set");
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            &symptom,
            "--engine",
            engine,
            "--json",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to diagnose that symptom, naming vLLM as the engine it came from")]
async fn user_diagnoses_naming_vllm(world: &mut E2eWorld) {
    diagnose_naming_engine(world, "vllm");
}

/// Text mode, twice: with `--engine vllm`, and without it as the baseline the
/// "changed nothing" claim is checked against. `cli_outputs` holds the two
/// stdouts in that order.
#[when(
    "the user asks the CLI to diagnose that symptom as text, naming vLLM as the engine it came from"
)]
async fn user_diagnoses_as_text_naming_vllm(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    let (named, named_stderr, rc) = crate::run_rocm(
        world,
        &[cmd::DIAGNOSE, "--symptom", &symptom, "--engine", "vllm"],
    );
    let (unnamed, _, unnamed_rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--symptom", &symptom]);
    assert_eq!(unnamed_rc, 0, "the baseline diagnosis must run:\n{unnamed}");
    world.cli_outputs = Some(vec![named.clone(), unnamed]);
    world.cli_output = Some(named);
    world.cli_stderr = Some(named_stderr);
    world.cli_rc = Some(rc);
}

/// The text report with `--engine` and the one without it, after checking the
/// named run exited 0.
fn named_and_unnamed_text(world: &E2eWorld) -> (String, String) {
    let outputs = world.cli_outputs.clone().expect("no diagnose outputs");
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query):\n{}",
        outputs[0]
    );
    (outputs[0].clone(), outputs[1].clone())
}

#[then(
    "the report says the symptom was read as vLLM's, and the vLLM out-of-memory cause is reported"
)]
async fn assert_text_says_matched_as_vllm(world: &mut E2eWorld) {
    let (named, unnamed) = named_and_unnamed_text(world);
    assert_eq!(
        named.lines().next(),
        Some(
            "Engine: vllm (named with --engine; the entries that read it took the symptom \
             as vllm's without looking for vllm in it)."
        ),
        "the text report must open by naming the engine it took the symptom as:\n{named}"
    );
    assert!(
        named.contains("fix-16-vllm-oom"),
        "the line says the symptom was read as vLLM's, and this paste is a vLLM OOM, so the vLLM cause must be there:\n{named}"
    );
    assert!(
        !unnamed.contains("fix-16-vllm-oom"),
        "without the flag the unnamed paste must not reach the vLLM cause, or the flag was not \
         what made the difference:\n{unnamed}"
    );
}

/// The line diagnose-79 expects is the one diagnose-76 expects: it says how
/// the symptom was read. What differs is the outcome beside it.
#[then("the report says the symptom was read as vLLM's, and no vLLM cause is reported")]
async fn assert_text_says_read_as_vllm_without_a_match(world: &mut E2eWorld) {
    let (named, _) = named_and_unnamed_text(world);
    assert_eq!(
        named.lines().next(),
        Some(
            "Engine: vllm (named with --engine; the entries that read it took the symptom \
             as vllm's without looking for vllm in it)."
        ),
        "the text report must open by saying how it read the symptom:\n{named}"
    );
    assert!(
        !named.contains("fix-16-vllm-oom"),
        "nothing in this paste is vLLM's, so naming the engine must not produce a vLLM cause:\n{named}"
    );
}

#[then(
    "the report says no entry for vLLM exists on this OS, and the diagnosis is the one without the flag"
)]
async fn assert_text_says_flag_changed_nothing(world: &mut E2eWorld) {
    let (named, unnamed) = named_and_unnamed_text(world);
    let first = named.lines().next().unwrap_or_default();
    assert_eq!(
        first,
        "Engine: vllm (named with --engine; no entry for vllm exists on this OS, so the flag \
         changed nothing).",
        "the text report must say the named engine is read by nothing here:\n{named}"
    );
    let rest = named
        .strip_prefix(first)
        .and_then(|rest| rest.strip_prefix("\n\n"))
        .unwrap_or_else(|| panic!("the engine line must be followed by a blank line:\n{named}"));
    assert_eq!(
        rest, unnamed,
        "the line says the flag changed nothing, so the rest of the report must be the one \
         without it"
    );
}

/// Piped on standard input with the `\n` a shell or editor adds at the end,
/// which `--symptom-file` removes; the paste itself goes in unchanged, so the
/// recorded symptom has to equal it exactly.
#[when("the user pipes it to the diagnosis, naming vLLM as the engine it came from")]
async fn user_pipes_symptom_naming_vllm(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    let (stdout, stderr, rc) = crate::run_rocm_with_stdin(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom-file",
            "-",
            "--engine",
            "vllm",
            "--json",
        ],
        &format!("{symptom}\n"),
        &[],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// `lemonade` because it is an engine `rocm serve --engine` accepts: the
/// refusal is about what the diagnosis tells apart, not about a typo.
#[when(
    "the user asks the CLI to diagnose that symptom, naming an engine the diagnosis does not know"
)]
async fn user_diagnoses_naming_unknown_engine(world: &mut E2eWorld) {
    diagnose_naming_engine(world, "lemonade");
}

#[when("the user asks the CLI which fixes it offers")]
async fn user_lists_fixes(world: &mut E2eWorld) {
    let (stdout, _, rc) = crate::run_rocm(world, &[cmd::FIX]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to apply it without saying what to act on")]
async fn user_applies_fix_without_its_argument(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    // Deliberately no `--device-index`: the branch under test is the one that
    // reports what is still needed instead of acting.
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, &fix_id]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user previews that fix without applying it")]
async fn user_previews_fix(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let (stdout, _, rc) = crate::run_rocm(world, &[cmd::FIX, &fix_id, "--dry-run"]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to apply that fix")]
async fn user_applies_fix(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, &fix_id]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to apply it without agreeing to the change")]
async fn user_applies_fix_without_agreeing(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let home = fix_home(world).display().to_string();
    // No `--yes`, and the harness pipes stdin, so this is the non-interactive
    // case the gate exists for. `--device-index` is what carries `fix-9` past
    // its own "tell me which GPU" branch and up to the gate.
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &[cmd::FIX, &fix_id, "--device-index", "1"],
        &[("HOME", home.as_str()), ("SHELL", "/bin/bash")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

// Not compiled off Unix: the scenario is `@requires-os:linux`, so the lane that
// runs it has this step. The harness pseudo-terminal helper is Unix-only.
#[cfg(unix)]
#[when(
    "the user asks the CLI to apply it from a terminal with its output piped, without agreeing to the change"
)]
async fn user_applies_fix_from_terminal_with_piped_output(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let home = fix_home(world).display().to_string();
    // Same command as `user_applies_fix_without_agreeing`, but its stdin is a
    // terminal: the only thing that differs from diagnose-08 is the one the
    // refusal used to ignore.
    let (stdout, stderr, rc) = crate::run_rocm_with_terminal_stdin(
        world,
        &[cmd::FIX, &fix_id, "--device-index", "1"],
        &[("HOME", home.as_str()), ("SHELL", "/bin/bash")],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to apply the approved fix")]
async fn user_applies_approved_fix(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    // Off the executor: in diagnose-68 the fix waits out its one-minute
    // timeout, which would otherwise stall every concurrent scenario.
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env_off_executor(world, &[cmd::FIX, &fix_id, "--yes"]).await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user previews that fix for the second GPU")]
async fn user_previews_fix_for_second_gpu(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    // `--dry-run` and no `--yes`: even a fix that wrongly went past its read
    // would stop at the preview, and failing that, at the consent gate (stdin
    // is piped), before running `setx` on the runner.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::FIX, &fix_id, "--device-index", "1", "--dry-run"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user is asked interactively to apply it and types no")]
async fn user_declines_fix_interactively(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let home = fix_home(world).display().to_string();
    // `run_rocm`'s piped streams can never reach `confirm()`'s interactive
    // branch: `interactive_terminal()` needs stdin and stdout both to be a
    // terminal and neither is there. A real pseudo-terminal is the only way to
    // reach it, so this step (unlike every other one in this
    // file) drives the CLI through `TuiSession` instead of `run_rocm`.
    //
    // `TuiSession`'s own isolation (`pty_env`) sets HOME to a PTY-only sandbox
    // it owns and never sets SHELL, so without overriding both here the fix
    // would resolve to a different — and possibly nonexistent — rc file than
    // the one the `Given` step planted, the same way the piped sibling
    // (`user_applies_fix_without_agreeing`) overrides them via
    // `run_rocm_with_env`.
    let mut session = TuiSession::spawn_with_env(
        world,
        &[cmd::FIX, &fix_id, "--device-index", "1"],
        &[("HOME", home.as_str()), ("SHELL", "/bin/bash")],
    )
    .unwrap_or_else(|e| panic!("failed to open the fix prompt: {e}"));
    session
        .wait_for_screen("[y/N]:", default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the confirmation prompt never appeared: {e}"));
    session
        .send("n\r")
        .unwrap_or_else(|e| panic!("failed to type the decline: {e}"));
    let rc = session
        .wait_for_exit_code(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("the CLI never exited after declining: {e}"));
    world.cli_output = Some(session.screen_text());
    world.cli_rc = Some(rc);
    world.tui = Some(session);
}

// ── Then ───────────────────────────────────────────────────────────

#[then("the CLI reports a likely cause with a suggested fix")]
async fn assert_reports_cause_and_fix(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let output = world.cli_output.as_ref().expect("no diagnose output");
    // A match renders as a scored `#1 [TIER score=NN/100] <title>` header with
    // an `id:` line and a `plan:` line. Assert the shape, not a specific fix-id
    // (the top match is environment-dependent).
    assert!(
        output.contains("score=") && output.contains("id:"),
        "expected a scored match with an id:\n{output}"
    );
    assert!(
        output.contains("plan:"),
        "expected a suggested fix plan:\n{output}"
    );
}

#[then("every reported cause comes with a command that applies it")]
async fn assert_every_cause_has_a_command(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    // A plan alone is not actionable: the report used to name a `rocm fix`
    // command only when some match cleared the confidence threshold, so a report
    // of low-confidence causes left the user with nothing to run.
    let causes = output.lines().filter(|l| l.contains("score=")).count();
    let commands = output
        .lines()
        .filter(|l| l.trim().starts_with("apply with: rocm fix "))
        .count();
    assert!(causes > 0, "no scored causes to check:\n{output}");
    assert_eq!(
        commands, causes,
        "each of the {causes} causes needs its own apply command:\n{output}"
    );
}

#[then("every reported cause states its remediation flags")]
async fn assert_every_cause_has_flags(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    // `flags:` is the line `render_report_text` builds from
    // `crate::fix::format_flags` -- the same helper `rocm fix <id>`'s `Flags:`
    // line uses, so the same flag values render as the same text from either
    // command. This is the only scenario that exercises that line through the
    // real `rocm diagnose` rendering surface rather than through `rocm fix
    // <id> --dry-run`. Assert the shape (present once per cause, ending in
    // the always-on auto/manual marker) rather than a specific fix-id's exact
    // flags: the top match is environment-dependent, and a shared vocabulary
    // doesn't guarantee diagnose and the fix/catalog.rs catalog agree on the
    // underlying values for a given fix-id -- unit tests in diagnose/linux.rs call
    // fix/catalog.rs's `assert_needs_reboot_matches_the_catalog` to pin per-fix-id
    // values against the catalog for that.
    let causes = output.lines().filter(|l| l.contains("score=")).count();
    assert!(causes > 0, "no scored causes to check:\n{output}");
    let flag_lines: Vec<&str> = output
        .lines()
        .filter(|l| l.trim_start().starts_with("flags:"))
        .collect();
    assert_eq!(
        flag_lines.len(),
        causes,
        "each of the {causes} causes needs its own flags: line:\n{output}"
    );
    for line in &flag_lines {
        assert!(
            line.contains("rocm fix can run it")
                || line.contains("manual only (`rocm fix` will NOT run it automatically)"),
            "expected the auto/manual marker on the flags: line:\n{line}"
        );
    }
}

#[then("the listing explains what those indicators mean")]
async fn assert_markers_explained(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix list output");
    // The markers were printed with no legend, so a reader could not tell
    // whether PRINT-ONLY meant "advisory" or "not implemented yet".
    // Every marker the listing can print has to be explained, or the newer
    // ones land in exactly the position PRINT-ONLY was in.
    for marker in ["AUTO =", "NEEDS-ARG =", "PRINT-ONLY =", "DIAGNOSE-ONLY ="] {
        assert!(
            output.contains(marker),
            "the listing prints markers it never explains; `{marker}` is missing \
             from the legend:\n{output}"
        );
    }
}

#[then("the CLI always points to somewhere the problem can be reported")]
async fn assert_offers_escalation(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let report: serde_json::Value =
        serde_json::from_str(output).expect("diagnose --json did not emit valid JSON");
    // Whatever the symptom, and whatever the host's own state, the report always
    // carries an upstream escalation route so the user is never left with a dead
    // end. We deliberately do NOT assert anything about match count or
    // confidence: `diagnose` probes the REAL environment, and a black-box CI host
    // may have genuine faults (blacklisted amdgpu, user not in render group) that
    // legitimately score high for any symptom. The route is the invariant.
    let url = report
        .get("route_when_no_match")
        .and_then(|r| r.get("url"))
        .and_then(serde_json::Value::as_str)
        .expect("diagnose JSON has no escalation route url");
    assert!(
        url.starts_with("http"),
        "expected an escalation URL, got: {url:?}"
    );
}

#[then("the result is machine-readable and identifies the matched cause")]
async fn assert_json_identifies_match(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let report: serde_json::Value =
        serde_json::from_str(output).expect("diagnose --json did not emit valid JSON");
    // NOT `matched` being non-empty: that list also carries entries scoring too
    // low to act on, so its size does not answer "was a cause established?".
    // `has_match` is the field that does, and it is what a caller must read.
    assert_eq!(
        report.get("has_match").and_then(serde_json::Value::as_bool),
        Some(true),
        "a known symptom must be reported as an established cause:\n{output}"
    );
    let top = report
        .get("matched")
        .and_then(|m| m.as_array())
        .and_then(|m| m.first())
        .expect("a report with a match must name it");
    // A cause the caller cannot act on is not actionable: it needs an id to
    // refer to and a fix-id to hand to `rocm fix`.
    assert!(
        top.get("id").and_then(serde_json::Value::as_str).is_some(),
        "the matched cause must carry an id:\n{output}"
    );
    assert!(
        top.pointer("/fix/fix_id")
            .and_then(serde_json::Value::as_str)
            .is_some(),
        "the matched cause must name the fix that applies it:\n{output}"
    );
}

/// Locate the `fix-16-vllm-oom` diagnosis in a parsed report's `matched` array,
/// panicking with the raw output if it is absent. Shared by the two `Then`
/// steps that assert on the vLLM OOM entry.
fn find_vllm_oom<'a>(report: &'a serde_json::Value, output: &str) -> &'a serde_json::Value {
    find_matched(report, "fix-16-vllm-oom", output)
}

/// The entry of the diagnosis's `matched` list with the given id, panicking with
/// the raw output if it is absent.
fn find_matched<'a>(
    report: &'a serde_json::Value,
    id: &str,
    output: &str,
) -> &'a serde_json::Value {
    report
        .get("matched")
        .and_then(serde_json::Value::as_array)
        .and_then(|matches| {
            matches.iter().find(|diagnosis| {
                diagnosis.get("id").and_then(serde_json::Value::as_str) == Some(id)
            })
        })
        .unwrap_or_else(|| panic!("expected {id} in diagnosis:\n{output}"))
}

#[then("no vLLM startup OOM is reported")]
async fn assert_no_vllm_oom_reported(world: &mut E2eWorld) {
    assert_no_cause_reported(world, "fix-16-vllm-oom", "another engine's OOM");
}

/// Asserts that diagnose exited 0 and that `fix_id` is not among the causes it
/// matched. `what` names the state the scenario feeds in, which must not be
/// reported as that cause. The counterpart of [`assert_established_cause`].
fn assert_no_cause_reported(world: &E2eWorld, fix_id: &str, what: &str) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let (report, output) = parsed_diagnosis(world);
    let matched = report
        .get("matched")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("report must carry a `matched` array:\n{output}"));
    assert!(
        !matched
            .iter()
            .any(|d| d.get("id").and_then(serde_json::Value::as_str) == Some(fix_id)),
        "{what} must not be reported as {fix_id}:\n{output}"
    );
}

#[then("the symptom in the report is exactly what the user pasted")]
async fn assert_report_keeps_the_paste_verbatim(world: &mut E2eWorld) {
    let pasted = world.model_name.clone().expect("no symptom set");
    let (report, output) = parsed_diagnosis(world);
    assert_eq!(
        report
            .pointer("/provenance/symptom")
            .and_then(serde_json::Value::as_str),
        Some(pasted.as_str()),
        "the report must carry the paste byte for byte, with nothing added:\n{output}"
    );
}

#[then("the report says the user named vLLM as the source of the symptom")]
async fn assert_report_names_vllm_as_source(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let (report, output) = parsed_diagnosis(world);
    assert_eq!(
        report
            .pointer("/provenance/engine")
            .and_then(serde_json::Value::as_str),
        Some("vllm"),
        "the report must record the engine the user named:\n{output}"
    );
}

#[then("the CLI refuses the engine, names the ones it accepts, and diagnoses nothing")]
async fn assert_unknown_engine_refused(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    let stdout = world.cli_output.clone().unwrap_or_default();
    // clap's usage-error exit code.
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::USAGE),
        "an unknown engine is a usage error:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("lemonade") && stderr.contains("vllm"),
        "the refusal must name the rejected value and the accepted one:\n{stderr}"
    );
    assert!(
        stdout.trim().is_empty(),
        "nothing may be diagnosed when the engine is refused:\n{stdout}"
    );
}

#[then("the diagnosis identifies the vLLM startup OOM")]
async fn assert_diagnosis_identifies_vllm_oom(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose should exit 0");
    let (report, output) = parsed_diagnosis(world);
    let oom = find_vllm_oom(&report, &output);
    let high_confidence = report
        .get("high_confidence_threshold")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("report must publish its high_confidence_threshold:\n{output}"));
    assert!(
        oom.get("score")
            .and_then(serde_json::Value::as_i64)
            .is_some_and(|score| score >= high_confidence),
        "the distinctive OOM signature should be high-confidence:\n{output}"
    );
    assert_eq!(
        oom.pointer("/fix/auto_applicable")
            .and_then(serde_json::Value::as_bool),
        Some(false),
        "the OOM remedy must remain print-only:\n{output}"
    );
}

/// The other half of the loop: the `apply with: rocm fix <id>` the report prints
/// has to name a command this host will actually act on.
///
/// `rocm diagnose` selects a checker by the platform families the checker
/// registers; `rocm fix` then re-gates the same id on the *recipe's* list
/// against the running OS. WSL2 is its own family on both sides, so a recipe
/// that omits it printed the plan and then exited 3 on a platform its checker
/// deliberately answers for. This asserts the rc, not merely the output: the
/// wrong-OS refusal prints the recipe first, so the text alone cannot tell the
/// two outcomes apart.
#[then("the CLI can act on the fix the diagnosis named")]
async fn assert_named_fix_is_runnable_here(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix_id = find_vllm_oom(&report, &output)
        .pointer("/fix/fix_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("the matched cause must name a fix id:\n{output}"))
        .to_owned();
    assert_fix_is_printable_here(world, &fix_id);
}

#[then("the CLI can act on the fix named for the engine-startup import failure")]
async fn assert_import_failure_fix_is_runnable_here(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix_id = find_matched(&report, ENGINE_IMPORT_FIX_ID, &output)
        .pointer("/fix/fix_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("the matched cause must name a fix id:\n{output}"))
        .to_owned();
    assert_fix_is_printable_here(world, &fix_id);
}

/// Runs `rocm fix <fix_id>` and checks that it prints its advisory plan rather
/// than refusing on this platform, and returns what it printed. Shared by the
/// steps that follow a diagnosis to the fix it named.
fn assert_fix_is_printable_here(world: &mut E2eWorld, fix_id: &str) -> String {
    let (fix_output, fix_stderr, rc) = crate::run_rocm(world, &[cmd::FIX, fix_id]);
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&[cmd::FIX, fix_id], rc, &fix_output, &fix_stderr)
    );
    assert!(
        fix_output.to_lowercase().contains("print-only"),
        "{fix_id} is advisory, so it must say it only printed a plan:\n{fix_output}"
    );
    fix_output
}

#[then("the OOM remedy distinguishes a busy GPU from a model that does not fit")]
async fn assert_oom_remedy_is_conditional(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix = find_vllm_oom(&report, &output)
        .get("fix")
        .unwrap_or_else(|| panic!("expected fix-16-vllm-oom remediation:\n{output}"));
    let rendered = fix.to_string();
    assert!(
        rendered.contains("shared/busy")
            && rendered.contains("does not fit")
            && rendered.contains("--gpu-memory-utilization")
            && rendered.contains("smaller or quantized"),
        "the remedy must retain both conditional branches:\n{output}"
    );
    assert!(
        !rendered.contains("--tensor-parallel-size"),
        "the remedy must not prescribe the non-existent multi-GPU sharding flag:\n{output}"
    );
    assert!(
        !fix.get("verify")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|verify| verify.contains("--gpu-memory-utilization")),
        "verification must not unconditionally prescribe the tenancy workaround:\n{output}"
    );
}

#[then("the CLI reports the engine-startup import failure as an established cause")]
async fn assert_engine_import_failure_established(world: &mut E2eWorld) {
    assert_established_cause(world, ENGINE_IMPORT_FIX_ID, "engine-startup import failure");
}

#[then("the CLI reports the vLLM compiled-extension load failure as an established cause")]
async fn assert_extension_load_failure_established(world: &mut E2eWorld) {
    assert_established_cause(
        world,
        EXTENSION_LOAD_FIX_ID,
        "vLLM compiled-extension load failure",
    );
}

#[then("the CLI reports the vLLM GPU memory fault as an established cause")]
async fn assert_gpu_memory_fault_established(world: &mut E2eWorld) {
    assert_established_cause(world, GPU_MEMORY_FAULT_FIX_ID, "vLLM GPU memory fault");
}

#[then("the CLI can act on the fix named for the vLLM GPU memory fault")]
async fn assert_gpu_memory_fault_fix_is_printable_here(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix = find_matched(&report, GPU_MEMORY_FAULT_FIX_ID, &output)
        .get("fix")
        .unwrap_or_else(|| panic!("the matched cause must carry a fix:\n{output}"));
    let fix_id = fix
        .get("fix_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("the matched cause must name a fix id:\n{output}"))
        .to_owned();
    // The diagnosis says the remedy is a smaller reservation, so the plan it
    // hands over has to be the `rocm serve` command that does that, with the
    // value that makes it small. The literal is deliberate: the CLI carries the
    // plan twice (`check_24_vllm_gpu_memory_fault` in
    // crates/rocm-core/src/diagnose/engine.rs and the fix-24 `FixRecipe` in
    // crates/rocm-core/src/fix/catalog.rs), and a value read back from either
    // copy would pass whatever number both were changed to.
    // In the `commands` array, not anywhere in the fix: the same line also
    // sits in `verify`, and a plan whose actionable list lost it would still
    // contain it there.
    let commands = fix
        .get("commands")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("the fix must carry a `commands` array:\n{output}"));
    assert!(
        commands
            .iter()
            .any(|c| c.as_str() == Some(GPU_MEMORY_FAULT_PLAN_COMMAND)),
        "the diagnosis must hand over `{GPU_MEMORY_FAULT_PLAN_COMMAND}` among its commands:\n{output}"
    );
    // And the plan `rocm fix` then prints, which is the one the user is told to
    // apply with, must carry the same command under `Commands:`, the block
    // `assert_plan_says_which_shell_each_step_runs_in` reads the same way.
    let fix_output = assert_fix_is_printable_here(world, &fix_id);
    assert!(
        printed_commands(&fix_output).contains(&GPU_MEMORY_FAULT_PLAN_COMMAND),
        "`rocm fix {fix_id}` must print `{GPU_MEMORY_FAULT_PLAN_COMMAND}` under `Commands:`:\n{fix_output}"
    );
}

#[then("no vLLM GPU memory fault is reported")]
async fn assert_no_gpu_memory_fault_reported(world: &mut E2eWorld) {
    assert_no_cause_reported(
        world,
        GPU_MEMORY_FAULT_FIX_ID,
        "another program's GPU fault",
    );
}

#[then("the CLI can act on the fix named for the vLLM compiled-extension load failure")]
async fn assert_extension_load_fix_is_runnable_here(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix_id = find_matched(&report, EXTENSION_LOAD_FIX_ID, &output)
        .pointer("/fix/fix_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("the matched cause must name a fix id:\n{output}"))
        .to_owned();
    assert_fix_is_printable_here(world, &fix_id);
}

/// Asserts that diagnose exited 0 and that `fix_id` cleared the threshold the
/// report itself publishes. Shared by the steps for the symptom-driven engine
/// entries.
fn assert_established_cause(world: &E2eWorld, fix_id: &str, what: &str) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let (report, output) = parsed_diagnosis(world);
    // Read the bar out of the document rather than restating 50: the report
    // publishes it so callers need not hardcode it, and a test that hardcodes it
    // is not exercising that.
    let threshold = report
        .get("min_score_for_match")
        .and_then(serde_json::Value::as_i64)
        .expect("diagnose JSON must publish its match threshold");
    let score = report
        .get("matched")
        .and_then(|m| m.as_array())
        .expect("diagnose JSON has no 'matched' array")
        .iter()
        .find(|d| d.get("id").and_then(serde_json::Value::as_str) == Some(fix_id))
        .and_then(|d| d.get("score"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("the catalog did not recognise the {what}:\n{output}"));
    // Below the bar the entry is presented among the sub-threshold noise it was
    // added to outrank, which is the state the report was in before it existed.
    assert!(
        score >= threshold,
        "{fix_id} scored {score}, under the report's own threshold \
         of {threshold}, so it is not an established cause:\n{output}"
    );
}

/// The command lines of the `Commands:` block of a printed plan.
///
/// The rendered block is a `Commands:` header followed by one `  $ <line>` per
/// entry; `map_while` stops at the first line that is not one of those, which is
/// the `Flags:` row underneath, so a line under `Verify:` is never returned.
fn printed_commands(output: &str) -> Vec<&str> {
    output
        .lines()
        .skip_while(|line| !line.starts_with("Commands:"))
        .skip(1)
        .map_while(|line| line.strip_prefix("  $ "))
        .collect()
}

#[then("the printed plan says which shell each step runs in")]
async fn assert_plan_says_which_shell_each_step_runs_in(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    let commands = printed_commands(output);
    assert!(
        !commands.is_empty(),
        "the preview printed no command block at all:\n{output}"
    );
    let position = |needle: &str| {
        commands
            .iter()
            .position(|c| c.trim() == needle)
            .unwrap_or_else(|| panic!("the printed plan no longer runs `{needle}`:\n{output}"))
    };
    let open = position("rocm engines shell vllm");
    let leave = position("exit");
    let act = position("rocm engines install vllm --reinstall");
    // Ordered: the subshell is opened, then left, and only then is the engine
    // reinstalled -- that step replaces the environment the subshell stands in.
    assert!(
        open < leave && leave < act,
        "the plan must open the subshell, leave it, and only then reinstall:\n{output}"
    );
    let is_comment = |c: &&str| c.trim_start().starts_with('#');
    // And labelled, not merely ordered: with every line carrying the same `$`
    // prefix, a reader has nothing else to tell the two contexts apart.
    assert!(
        commands[open..leave]
            .iter()
            .any(|c| is_comment(c) && c.contains("INSIDE")),
        "the plan must say the probes run INSIDE the subshell:\n{output}"
    );
    assert!(
        commands[leave..act]
            .iter()
            .any(|c| is_comment(c) && c.contains("YOUR OWN shell")),
        "the plan must say the reinstall runs back in the user's own shell:\n{output}"
    );
}

/// Hold the report to its own arithmetic: `has_match` is true exactly when some
/// cause cleared the threshold the report itself declares. Returns the ids that
/// cleared it.
///
/// This is the assertion that survives on any host. Pinning a specific verdict
/// would make the scenario a test of the runner's health — a CI box with a
/// genuine fault of its own (a blacklisted amdgpu, a user outside the render
/// group) produces real causes whatever symptom was passed. Self-consistency
/// holds regardless, and it is exactly the property that was broken: the
/// verdict used to be unavailable, so callers inferred it from the list length.
fn assert_verdict_follows_scores<'a>(report: &'a serde_json::Value, output: &str) -> Vec<&'a str> {
    let has_match = report
        .get("has_match")
        .and_then(serde_json::Value::as_bool)
        .expect("diagnose JSON must state whether a cause was established");
    // Read the threshold from the document rather than restating 50 here: the
    // report publishes it so callers do not have to hardcode it, and a test
    // that hardcodes it is not exercising that.
    let threshold = report
        .get("min_score_for_match")
        .and_then(serde_json::Value::as_i64)
        .expect("diagnose JSON must publish its match threshold");
    let cleared: Vec<&str> = report
        .get("matched")
        .and_then(|m| m.as_array())
        .expect("diagnose JSON has no 'matched' array")
        .iter()
        .filter(|d| {
            d.get("score")
                .and_then(serde_json::Value::as_i64)
                .is_some_and(|s| s >= threshold)
        })
        .filter_map(|d| d.get("id").and_then(serde_json::Value::as_str))
        .collect();
    assert_eq!(
        has_match,
        !cleared.is_empty(),
        "the verdict must follow the scores (threshold {threshold}); \
         cleared={cleared:?}\n{output}"
    );
    cleared
}

fn parsed_diagnosis(world: &E2eWorld) -> (serde_json::Value, String) {
    let output = world
        .cli_output
        .as_ref()
        .expect("no diagnose output")
        .clone();
    let report = serde_json::from_str(&output).expect("diagnose --json did not emit valid JSON");
    (report, output)
}

#[then("the result states that no cause was established")]
async fn assert_json_states_no_match(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let (report, output) = parsed_diagnosis(world);
    let cleared = assert_verdict_follows_scores(&report, &output);
    if !cleared.is_empty() {
        // This host has a real fault of its own, so the premise is gone. The
        // consistency check above still ran, which is what this scenario is for.
        return;
    }
    assert!(
        !report
            .get("has_match")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true),
        "an unrecognised symptom on a host with no real fault must not report \
         an established cause:\n{output}"
    );
}

#[then("the result says whether this platform is covered")]
async fn assert_json_states_platform_scope(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    // NOT "the key is present": `out_of_scope` is an Option with no
    // skip_serializing_if, so serde emits it either way and its mere presence
    // proves nothing. Cross-check the verdict against the one the host report
    // gives for the same machine — the same trick `examine-both-forms-agree-on-gpu`
    // uses. The two are computed by different code paths off the same probe, so
    // this is a cross-check rather than a tautology.
    //
    // This used to read `status == "wsl"` as "uncovered". WSL2 has its own
    // catalog entries now, so the two questions came apart: the platforms with no
    // entries are the ones that are neither Linux, Windows, nor WSL.
    let (examine, _, rc) = crate::run_rocm(world, &[cmd::EXAMINE, "--json"]);
    assert_eq!(rc, 0, "examine should exit 0 (it is an inspector)");
    let host: serde_json::Value =
        serde_json::from_str(&examine).expect("examine --json did not emit valid JSON");
    let host_says_uncovered = host
        .get("status")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|status| status == "unsupported-os");
    let diagnosis_says_uncovered = report.get("out_of_scope").is_some_and(|v| !v.is_null());
    assert_eq!(
        diagnosis_says_uncovered, host_says_uncovered,
        "the diagnosis and the host report disagree about whether this platform \
         is covered (diagnosis={diagnosis_says_uncovered}, host={host_says_uncovered})\
         \n{output}\n{examine}"
    );
}

#[then("no reported cause is one that only exists on bare-metal Linux")]
async fn assert_no_bare_metal_cause(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let matched = report
        .get("matched")
        .and_then(|m| m.as_array())
        .expect("diagnose JSON has no 'matched' array");
    for entry in matched {
        let id = entry
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        assert!(
            !BARE_METAL_ONLY_FIX_IDS.contains(&id),
            "{id} names something WSL2 does not have (amdgpu module, /dev/kfd, \
             render group), so reporting it here would send the user after a \
             fault that cannot exist on this platform:\n{output}"
        );
    }
}

#[then("the CLI refuses and explains that it could not reach that machine")]
async fn assert_unreachable_machine_refused(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    let rc = world.cli_rc.expect("no exit code recorded");
    assert_ne!(
        rc, 0,
        "asking about an unreachable machine must fail:\n{output}"
    );
    // Not `contains("wsl")`: that matches essentially any message this code path
    // can emit, so it would pass on a refusal that never said what went wrong.
    // The refusal has to name the machine the user asked about, or say that
    // reaching another machine is not possible from here at all.
    let lowered = output.to_lowercase();
    assert!(
        lowered.contains(&UNREACHABLE_DISTRO.to_lowercase())
            || lowered.contains("wsl.exe was not found"),
        "the refusal must name the machine it could not reach, or say why no \
         machine could be reached:\n{output}"
    );
}

#[then("no diagnosis of this machine is reported")]
async fn assert_no_local_diagnosis_substituted(world: &mut E2eWorld) {
    // The failure this guards is a silent substitution: reporting on the local
    // machine when the user asked about another one. A diagnosis is recognisable
    // by its `id:` line and its `apply with:` call to action, so neither may be
    // present.
    let output = world.cli_output.clone().unwrap_or_default();
    for marker in ["id: fix-", "apply with:"] {
        assert!(
            !output.contains(marker),
            "a request about another machine must not be answered with this \
             one's diagnosis (found {marker:?}):\n{output}"
        );
    }
}

#[then("the result says this platform is covered")]
async fn assert_platform_is_covered(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let out_of_scope = report.get("out_of_scope");
    assert!(
        out_of_scope.is_none_or(serde_json::Value::is_null),
        "this platform has catalog entries, so it must not be reported as \
         uncovered:\n{output}"
    );
}

#[then("the CLI explains the remedy instead of carrying it out")]
async fn assert_remedy_explained_not_applied(world: &mut E2eWorld) {
    let fix_id = world
        .model_name
        .clone()
        .expect("scenario did not choose a fix");
    let (output, _, rc) = crate::run_rocm(world, &[cmd::FIX, &fix_id]);
    // 0, not the 3 a wrong-OS refusal gives: this fix does apply here. It is
    // print-only because the change belongs to the Windows host, and the two
    // outcomes must stay distinguishable to a caller.
    assert_eq!(
        rc, 0,
        "{fix_id} applies on this host and is print-only, so it must succeed \
         without acting:\n{output}"
    );
    let lowered = output.to_lowercase();
    assert!(
        lowered.contains("print-only"),
        "the CLI must say it only printed a plan:\n{output}"
    );
}

/// This machine's `/dev/shm` size and its total memory, in bytes, measured with
/// `df` and `/proc/meminfo` rather than through the CLI under test, so a step
/// comparing the two is not the CLI agreeing with itself.
fn measured_shm_and_memory() -> (u64, u64) {
    let df = std::process::Command::new("df")
        .args(["-B1", "--output=size", "/dev/shm"])
        .output()
        .expect("could not run df to measure /dev/shm");
    let df_out = String::from_utf8_lossy(&df.stdout);
    assert!(df.status.success(), "df /dev/shm failed:\n{df_out}");
    let shm = df_out
        .lines()
        .filter_map(|line| line.trim().parse::<u64>().ok())
        .next_back()
        .unwrap_or_else(|| panic!("df printed no size for /dev/shm:\n{df_out}"));
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("could not read /proc/meminfo");
    let memory_kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|rest| {
            rest.trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<u64>()
                .ok()
        })
        .unwrap_or_else(|| panic!("/proc/meminfo has no MemTotal line:\n{meminfo}"));
    (shm, memory_kib * 1024)
}

/// Whether `shm` is the kernel's tmpfs default for a machine with `memory`:
/// half of it, give or take page rounding. The band is wide on purpose; what it
/// tells apart is "half the memory" from "a fixed small default".
fn is_half_of(shm: u64, memory: u64) -> bool {
    let tenths = shm.saturating_mul(10) / memory.max(1);
    (4..=5).contains(&tenths)
}

/// Bytes as a one-decimal GiB figure for an assertion message.
fn gib_figure(bytes: u64) -> String {
    format!("{:.1} GiB", gib(bytes))
}

#[given("a WSL machine whose shared memory is the usual half of its memory")]
async fn wsl_machine_with_usual_shm(world: &mut E2eWorld) {
    let (shm, memory) = measured_shm_and_memory();
    // The premise, checked rather than assumed. A lane whose VM was given about
    // 2 GB or less in .wslconfig (/dev/shm is half of MemTotal, and the kernel
    // keeps part of the VM's memory, so that falls under 1 GiB), or whose
    // /dev/shm was remounted, is not the
    // machine this scenario is about, and has to say so with the figures
    // rather than fail later on a finding that is correct for it.
    assert!(
        is_half_of(shm, memory) && shm >= SHM_REPORTED_BELOW_BYTES,
        "this WSL machine's /dev/shm is {} ({shm} bytes) on {} of memory; the \
         scenario needs WSL2's usual allowance of half the memory, at least {}. \
         Give the VM more memory in .wslconfig or undo the /dev/shm remount.",
        gib_figure(shm),
        gib_figure(memory),
        gib_figure(SHM_REPORTED_BELOW_BYTES)
    );
    world.shm_allowance_before = Some(shm);
}

#[then("the shared memory allowance is not reported as too small")]
async fn assert_shm_not_reported_short(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose is a query and must exit 0:\nstderr:\n{stderr}"
    );
    let (report, output) = parsed_diagnosis(world);
    let matched = report
        .get("matched")
        .and_then(|m| m.as_array())
        .expect("diagnose JSON has no 'matched' array");
    let reported = matched.iter().any(|entry| {
        entry.get("id").and_then(serde_json::Value::as_str) == Some(SHM_TOO_SMALL_FIX_ID)
    });
    let shm = world.shm_allowance_before.unwrap_or_default();
    assert!(
        !reported,
        "/dev/shm here is {} ({shm} bytes), above the {} the CLI reports below, so \
         {SHM_TOO_SMALL_FIX_ID} must not be reported:\n{output}",
        gib_figure(shm),
        gib_figure(SHM_REPORTED_BELOW_BYTES)
    );
}

#[when("the user asks the CLI to apply the fix for a shared memory allowance that is too small")]
async fn user_applies_shm_fix(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, SHM_TOO_SMALL_FIX_ID]);
    world.model_name = Some(SHM_TOO_SMALL_FIX_ID.to_string());
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("this machine's shared memory allowance is what it was")]
async fn assert_shm_unchanged(world: &mut E2eWorld) {
    let before = world
        .shm_allowance_before
        .expect("no Given measured /dev/shm");
    let (after, _) = measured_shm_and_memory();
    assert_eq!(
        after,
        before,
        "a fix that only explains itself must leave /dev/shm as it was: {} before, \
         {} after",
        gib_figure(before),
        gib_figure(after)
    );
}

/// The sentence of fix-19's rationale that says what WSL2 gives `/dev/shm`.
/// A pin, duplicated as `FIX_19_WSL2_SENTENCE` in the unit test
/// `on_wsl2_the_shm_finding_follows_the_measured_allowance_not_a_container_default`
/// (crates/rocm-core/src/diagnose/engine.rs); change both together.
const FIX_19_WSL2_SENTENCE: &str = "WSL2 normally gives /dev/shm half the VM's memory, but it \
    can still be short there inside a container, in a VM given little memory, or after a \
    remount.";

#[then("the reason the fix gives says WSL2 normally gives half the VM's memory")]
async fn assert_shm_fix_reason_states_the_wsl2_rule(world: &mut E2eWorld) {
    let output = world.cli_output.clone().expect("no fix output");
    let rationale = output
        .lines()
        .find_map(|line| line.strip_prefix("Rationale:").map(str::trim))
        .unwrap_or_else(|| panic!("the fix printed no Rationale: line:\n{output}"));
    // A wording pin: it proves what the printed reason says, not that it is
    // true. The reason's only statement about WSL2 has to be the pinned
    // sentence -- it contains `FIX_19_WSL2_SENTENCE`, and mentions WSL nowhere
    // else. What shows the sentence true: "half the VM's memory" is measured on
    // this machine by the scenario's Given, "a WSL machine whose shared memory
    // is the usual half of its memory" (df against /proc/meminfo); "can still
    // be short" is shown by the unit test named on `FIX_19_WSL2_SENTENCE` (its
    // 0.5 GiB assertion) and by rocm-core's
    // `a_tiny_shared_memory_allowance_is_reported_before_the_workload_runs`.
    // Rewording the rationale means updating `FIX_19_WSL2_SENTENCE` here and in
    // that unit test, which holds the catalog text the same way.
    assert!(
        rationale.contains(FIX_19_WSL2_SENTENCE),
        "the reason's only statement about WSL2 has to be the pinned one, half the \
         VM's memory:\n{FIX_19_WSL2_SENTENCE}\n\n{rationale}"
    );
    assert_eq!(
        rationale.to_lowercase().matches("wsl").count(),
        FIX_19_WSL2_SENTENCE.to_lowercase().matches("wsl").count(),
        "the reason's only statement about WSL2 has to be the pinned one, half the \
         VM's memory; it mentions WSL elsewhere too:\n{rationale}"
    );
}

#[then("a platform that is not covered is given no diagnosis")]
async fn assert_uncovered_platform_gets_no_diagnosis(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let Some(reason) = report
        .get("out_of_scope")
        .and_then(serde_json::Value::as_str)
    else {
        return; // covered platform — held to its own half by the next step
    };
    assert!(
        !reason.trim().is_empty(),
        "an out-of-scope verdict must say why:\n{output}"
    );
    // The whole point of routing out is to avoid emitting bare-metal findings
    // that cannot apply. A verdict with findings attached would be worse than
    // no verdict: the caller would act on them.
    let matched = report
        .get("matched")
        .and_then(|m| m.as_array())
        .expect("diagnose JSON has no 'matched' array");
    assert!(
        matched.is_empty(),
        "an out-of-scope platform must be given no findings:\n{output}"
    );
    assert_eq!(
        report.get("has_match").and_then(serde_json::Value::as_bool),
        Some(false),
        "an out-of-scope platform cannot have an established cause:\n{output}"
    );
}

#[then("a platform that is covered gets a verdict that follows the evidence")]
async fn assert_covered_platform_verdict_is_consistent(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    if report.get("out_of_scope").is_some_and(|v| !v.is_null()) {
        return; // uncovered platform — held to its own half by the previous step
    }
    // The covered branch used to return without asserting anything, which left
    // this scenario proving nothing at all on every lane CI actually runs (there
    // is no WSL2 runner). This is the half that holds everywhere.
    assert_verdict_follows_scores(&report, &output);
}

#[then("the CLI declines because the fix does not apply to this machine")]
async fn assert_inapplicable_fix_declined(world: &mut E2eWorld) {
    // 3 is its own outcome: not a usage error (2), not a failed attempt (4),
    // not a refusal by the user (5). A caller that cannot tell them apart
    // reports a broken machine when the truth is "wrong operating system".
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::NOT_APPLICABLE),
        "a fix that does not apply here should exit 3, distinct from 2/4/5"
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert!(
        stderr.contains("This fix only applies on:"),
        "the refusal must say which platforms the fix is for, on stderr:\n{stderr}"
    );
    let stdout = world.cli_output.as_deref().unwrap_or("");
    assert!(
        !stdout.contains("This fix only applies on:"),
        "the platform refusal must not also be on stdout:\n{stdout}"
    );
}

#[then("every fix the catalog documents is listed")]
async fn assert_catalog_complete(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix list output");
    let missing: Vec<_> = CATALOG_FIX_IDS
        .iter()
        .filter(|id| !output.contains(**id))
        .collect();
    assert!(
        missing.is_empty(),
        "the listing is missing {missing:?}. If the catalog gained or lost a \
         failure mode, update CATALOG_FIX_IDS here and whatever else documents \
         the catalog — do not loosen this assertion:\n{output}"
    );
}

#[then("only the fixes the CLI can carry out itself are marked as such")]
async fn assert_auto_set_is_exact(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix list output");
    let marked_auto: Vec<&str> = output
        .lines()
        .filter(|line| row_marker(line) == Some("AUTO"))
        .filter_map(|line| CATALOG_FIX_IDS.iter().copied().find(|id| line.contains(id)))
        .collect();
    // Exact, not "at least": a mode quietly promoted to AUTO would start
    // changing machines that callers were told it only ever advised.
    assert_eq!(
        marked_auto,
        auto_applicable_fix_ids(),
        "the set of fixes the CLI applies itself has changed:\n{output}"
    );
}

#[then("that fix is shown as what it does on this machine")]
async fn assert_platform_split_fix_is_listed_for_this_machine(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix list output");
    let fix_id = world.model_name.clone().expect("no fix id set");
    let row = output
        .lines()
        .find(|line| line.contains(&fix_id))
        .unwrap_or_else(|| panic!("the listing has no row for {fix_id}:\n{output}"));
    assert_eq!(
        row_marker(row),
        Some(platform_split_marker_here()),
        "{fix_id} is listed as something other than what it does on this machine. \
         The catalog is authoritative: if its behaviour here changed, change the \
         catalog and this expectation together — do not loosen the assertion.\n{row}"
    );
}

#[then("the CLI names what it still needs and reports no change")]
async fn assert_missing_argument_is_named(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix output");
    // Exit 0, not an error code: nothing went wrong and nothing was attempted.
    // A nonzero code would read as a failed fix rather than an unanswered
    // question.
    assert_eq!(
        world.cli_rc,
        Some(0),
        "reporting what it still needs is not a failure:\n{output}"
    );
    // The flags line specifically, not the output as a whole. The recipe's
    // notes mention the argument either way, so a whole-output search passes
    // even when the entry is marked as one the CLI applies outright -- which is
    // exactly the defect, and an earlier version of this assertion missed it.
    let flags = output
        .lines()
        .find(|line| line.starts_with("Flags:"))
        .unwrap_or_else(|| {
            panic!(
                "no flags line, so nothing told the user the CLI is waiting on \
                 `{NEEDS_ARGUMENT_FLAG}` rather than acting:\n{output}"
            )
        });
    assert!(
        flags.contains(NEEDS_ARGUMENT_FLAG),
        "the flags line does not name `{NEEDS_ARGUMENT_FLAG}`, so the user is told \
         only that the fix is unavailable, not what would make it available:\n{flags}"
    );
    // The whole defect was a report of a change that never happened, so the
    // absence of that claim is the assertion -- but it has to name text the
    // product can actually produce. This asserted the absence of "Applied",
    // which appears nowhere in the CLI, so it held against every possible
    // regression. `fix-9`'s Linux arm announces a real change by naming the
    // file it appended to; the Windows arm by naming the value it persisted.
    // Only text the CLI prints *after* acting. The catalog's own plan includes
    // `setx HIP_VISIBLE_DEVICES <dGPU-index>`, which this path legitimately
    // shows, so the placeholder command is not evidence of a change; the
    // announcements below are printed only once a write has happened.
    for claim in [
        "Appended to ",
        "setx only takes effect in NEW shells",
        "Plan: persist HIP_VISIBLE_DEVICES",
    ] {
        assert!(
            !output.contains(claim),
            "the CLI was not told what to act on, so it must not report having acted \
             ({claim:?}):\n{output}"
        );
    }
}

#[then("the CLI lists the fixes it can apply")]
async fn assert_lists_fixes(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "fix listing should exit 0");
    let output = world.cli_output.as_ref().expect("no fix list output");
    assert!(
        output.contains("Available fix-ids"),
        "expected the fix-id listing header:\n{output}"
    );
    assert!(
        output.contains("fix-"),
        "expected at least one fix-id row:\n{output}"
    );
}

#[then("each fix indicates whether the CLI can apply it automatically")]
async fn assert_fix_auto_flag(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix list output");
    // Every row is tagged AUTO (the CLI can run it) or PRINT-ONLY (advisory).
    assert!(
        output.contains("AUTO") || output.contains("PRINT-ONLY"),
        "expected AUTO/PRINT-ONLY applicability markers:\n{output}"
    );
}

#[then("the CLI describes what the fix would change")]
async fn assert_describes_change(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "a dry-run of a print-only fix should exit 0"
    );
    let output = world.cli_output.as_ref().expect("no fix preview output");
    assert!(
        output.contains("Fix:") && output.contains(PREVIEW_FIX_ID),
        "expected a plan describing {PREVIEW_FIX_ID}:\n{output}"
    );
}

#[then("the preview states plainly that this fix is manual only")]
async fn assert_preview_states_manual_only(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    assert!(
        output.contains("Flags:      manual only (`rocm fix` will NOT run it automatically)"),
        "expected a bare manual-only Flags: line for {PREVIEW_FIX_ID}, with no \
         sudo/reboot/re-login flags ahead of it:\n{output}"
    );
}

// Exercises COMMAND_FAILURE_FIX_ID (fix-4-render-group: needs_sudo +
// needs_relogin + auto_applicable), the only catalog entry that combines sudo,
// re-login, and AUTO in one recipe -- so it is the one place that can prove
// `format_flags` renders more than one optional flag, and the auto-applicable
// line, from a real `rocm fix <id> --dry-run` invocation. Deliberately checked
// as one line, not three separate `contains`, so a regression that reordered
// the flags (e.g. put re-login before sudo) would also be caught.
#[then("the preview states that the fix requires sudo and a re-login")]
async fn assert_preview_states_sudo_and_relogin(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    assert!(
        output.contains("Flags:      requires sudo, requires re-login,"),
        "expected sudo and re-login flags, in that order, for \
         {COMMAND_FAILURE_FIX_ID}:\n{output}"
    );
}

#[then("the preview states that the CLI can run it automatically")]
async fn assert_preview_states_auto_applicable(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix preview output");
    assert!(
        output.contains("rocm fix can run it"),
        "expected the auto-applicable flag text for {COMMAND_FAILURE_FIX_ID}:\n{output}"
    );
}

#[then("nothing on the machine is changed")]
async fn assert_no_mutation(world: &mut E2eWorld) {
    // A dry-run must not write MANAGED STATE. It may still create incidental
    // dirs (e.g. `data/logs/` from logging init), which are not a mutation of
    // anything the user cares about — so assert on the managed-state artifacts
    // specifically: installed runtimes, registered services, and saved config.
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path();
    for managed in [
        root.join("data").join("runtimes"),
        root.join("data").join("services"),
        root.join("config"),
    ] {
        let touched = managed.read_dir().is_ok_and(|mut d| d.next().is_some());
        assert!(
            !touched,
            "dry-run wrote managed state at {}",
            managed.display()
        );
    }
}

#[then("the CLI refuses and explains that the fix is not recognised")]
async fn assert_unknown_fix_refused(world: &mut E2eWorld) {
    // Unknown fix-id is a usage error, not a query: it must exit non-zero (2).
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::UNKNOWN_ID),
        "unknown fix-id should exit 2 (unknown id)"
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert!(
        stderr.contains("Unknown fix-id"),
        "expected an 'Unknown fix-id' message on stderr:\n{stderr}"
    );
}

#[then("the CLI refuses and explains that a position is not a fix-id")]
async fn assert_position_argument_corrected(world: &mut E2eWorld) {
    // Same exit code as any unknown id — this is clearer wording on an existing
    // refusal, not a new outcome a script could come to depend on.
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::UNKNOWN_ID),
        "a position argument should exit 2 like any unknown id"
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert!(
        stderr.contains("position"),
        "the refusal must say the argument was read as a position, on stderr:\n{stderr}"
    );
    // And it must point at what to use instead, or the correction is useless.
    assert!(
        stderr.contains("id:"),
        "the refusal must name the identifier to use instead, on stderr:\n{stderr}"
    );
}

#[then("the CLI refuses and explains that it needs agreement")]
async fn assert_refuses_without_agreement(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    // The refusal has to say *why* and how to proceed. A bare non-zero exit
    // reads as a broken fix rather than a deliberate stop.
    assert!(
        stderr.contains("--yes"),
        "the refusal must name what to pass to proceed, on stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("refusing to apply"),
        "the refusal must say it did not apply the fix, on stderr:\n{stderr}"
    );
    let stdout = world.cli_output.as_deref().unwrap_or("");
    assert!(
        !stdout.contains("refusing to apply"),
        "the agreement refusal must not also be on stdout:\n{stdout}"
    );
    // Distinct from the unknown-id refusal (2), so a script can tell "you did
    // not agree" apart from "no such fix".
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::DECLINED),
        "declining to apply is its own outcome, not an error:\n{stderr}"
    );
}

#[then("the CLI declines on the terminal and explains that it needs agreement")]
async fn assert_interactive_decline_reported(world: &mut E2eWorld) {
    // Same outcome as the non-interactive refusal (diagnose-08): declining is
    // its own outcome, not an error.
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::DECLINED),
        "declining an interactive prompt is its own outcome, not an error"
    );
    let screen = world.cli_output.as_deref().unwrap_or("");
    assert!(
        screen.contains("Not confirmed; refusing to apply."),
        "the terminal must show the same decline message the non-interactive \
         path reports, on screen:\n{screen}"
    );
}

#[then("the CLI did not ask for confirmation")]
async fn assert_no_confirmation_was_asked(world: &mut E2eWorld) {
    // The question is written to stdout, which in a piped run is what is captured.
    let stdout = world.cli_output.as_deref().unwrap_or("");
    assert!(
        !stdout.contains("[y/N]"),
        "a run whose output is piped must not print a question nobody can see:\n{stdout}"
    );
}

#[then("the file the fix would have changed is untouched")]
async fn assert_rc_file_untouched(world: &mut E2eWorld) {
    let rc_file = fix_rc_file(world);
    let output = world.cli_output.as_ref().expect("no fix output");
    // The fix names its target before asking. If it ever stops naming this file
    // the scenario would be reading back a file the CLI never intended to edit,
    // and would pass without proving anything.
    assert!(
        output.contains(&rc_file.display().to_string()),
        "the fix must name {} as what it would change:\n{output}",
        rc_file.display()
    );
    let after = std::fs::read_to_string(&rc_file).expect("the planted rc file should still exist");
    assert_eq!(
        after,
        PLANTED_RC,
        "declining the fix must leave {} byte-for-byte unchanged",
        rc_file.display()
    );
}

#[then("the CLI reports the command failure on stderr with exit code 4")]
async fn assert_command_failure_reported_on_stderr(world: &mut E2eWorld) {
    // 4 is its own outcome: a command that ran and failed, distinct from 3
    // (does not apply here) and 5 (user declined).
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::FAILED),
        "a fix whose helper command fails should exit 4"
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert!(
        stderr.contains("usermod exited 1; group membership NOT changed."),
        "the command-failure explanation must be on stderr:\n{stderr}"
    );
    let stdout = world.cli_output.as_deref().unwrap_or("");
    assert!(
        !stdout.contains("group membership NOT changed"),
        "the command-failure explanation must not also be on stdout:\n{stdout}"
    );
    // "NOT changed" is a claim about state: it holds only for a change that
    // was asked for, refused, and not then reported as made.
    assert!(
        !stdout.contains(&render_group_success_line()),
        "a failed helper must not be followed by the success line:\n{stdout}"
    );
    assert_render_group_helper_was_asked(world);
}

#[then(
    "the CLI reports on stderr, with exit code 4, that the helper was stopped after a minute, how to check the change and which fix to re-run"
)]
async fn assert_command_timeout_reported_on_stderr(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::FAILED),
        "a helper stopped at the deadline is a failed attempt, exit 4:\n{stdout}\n{stderr}"
    );
    // Not run as root (see `plant_render_group_helpers`), so the command is
    // `sudo usermod`; the bound is the fix's own one-minute RUN_TIMEOUT.
    let expected = format!(
        "sudo usermod timed out after 60s and was stopped; group membership may or may not have \
         changed. Check with `id -nG {RENDER_GROUP_USER}`, then re-run \
         `rocm fix {COMMAND_FAILURE_FIX_ID}` if it did not."
    );
    assert!(
        stderr.lines().any(|line| line == expected),
        "expected the timeout line on stderr:\n  {expected}\ngot:\n{stderr}"
    );
    assert!(
        !stdout.contains("timed out"),
        "the timeout explanation must not also be on stdout:\n{stdout}"
    );
}

#[then("the CLI claims neither that the change was made nor that nothing changed")]
async fn assert_no_claim_about_the_unfinished_change(world: &mut E2eWorld) {
    let combined = format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    // The CLI stopped `sudo`, not `usermod`, so either claim could be false.
    assert!(
        !combined.contains("NOT changed"),
        "a stopped helper may have made the change; the CLI must not say it did not:\n{combined}"
    );
    assert!(
        !combined.contains(&render_group_success_line()),
        "a stopped helper may not have made the change; the CLI must not say it did:\n{combined}"
    );
}

#[then("the helper was asked to add the user to the render and video groups")]
async fn assert_render_group_helper_asked(world: &mut E2eWorld) {
    assert_render_group_helper_was_asked(world);
}

/// The stand-in's log shows the CLI asked to add [`RENDER_GROUP_USER`] to the
/// render and video groups, via `sudo` or directly.
fn assert_render_group_helper_was_asked(world: &E2eWorld) {
    let log_path = render_group_helper_log(world);
    let log = std::fs::read_to_string(&log_path).unwrap_or_else(|e| {
        panic!(
            "the helper stand-in was never run ({}: {e}), so the reported outcome is about a \
             command that did not happen",
            log_path.display()
        )
    });
    let asked = format!("usermod -a -G render,video {RENDER_GROUP_USER}");
    assert!(
        log.lines()
            .any(|line| line == format!("sudo {asked}") || line == asked),
        "expected the helper to be asked `{asked}`; it recorded:\n{log}"
    );
}

#[then("the CLI used PowerShell's SetEnvironmentVariable, not setx, to update the User PATH")]
async fn assert_path_fix_used_set_environment_variable(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix output");
    assert_eq!(
        world.cli_rc,
        Some(0),
        "expected the real PATH write to succeed:\n{output}"
    );
    // Scoped to the write, not to the whole command output. `rocm fix <id>`
    // prints the catalog recipe first, and `fix-6-path`'s notes name
    // `setx PATH "%PATH%;..."` in order to warn a Windows user off it -- so a
    // whole-output `!contains("setx ")` reports on the documentation rather
    // than on what the CLI did, and fails on a correct run. Taking the region
    // between the plan line and the post-write confirmation asserts both
    // halves where they mean something: the write went through PowerShell,
    // and nothing in the write went through `setx`. Obtaining the region at
    // all is what pins the plan line and the confirmation wording cb9f748d
    // introduced.
    let write_region = e2e_cucumber::user_path_write_region(output).unwrap_or_else(|| {
        panic!(
            "expected the plan/write region cb9f748d introduced -- a `Plan: prepend ...` line \
             through a `This only takes effect in NEW shells` confirmation:\n{output}"
        )
    });
    assert!(
        write_region.contains("[Environment]::SetEnvironmentVariable("),
        "expected the PowerShell plan/write line cb9f748d introduced, not setx:\n{write_region}"
    );
    assert!(
        !write_region.contains("setx "),
        "setx must not appear in the plan or the write now that it goes through PowerShell:\n{write_region}"
    );
}

#[then("the HIP SDK bin dir is prepended on the real User PATH, apostrophe intact")]
async fn assert_path_fix_prepended_with_apostrophe_intact(world: &mut E2eWorld) {
    let bin_dir = path_fix_bin_dir(world).to_string_lossy().into_owned();
    let new_user_path = lifecycle_steps::read_user_path_for_test();
    assert!(
        new_user_path.starts_with(&bin_dir),
        "expected {bin_dir} prepended (not appended) to the real User PATH: {new_user_path:?}"
    );
    assert!(
        new_user_path.contains("O'Brien"),
        "the pre-existing apostrophe-containing path entry must survive the write \
         unmangled -- a failure here means the write script's quoting broke \
         mid-statement against a real powershell.exe, not just the unit test's \
         simulated one:\n{new_user_path:?}"
    );
}

#[then("the CLI aborts the PATH fix with exit code 4 and changes nothing")]
async fn assert_path_fix_aborts_on_unreadable_path(world: &mut E2eWorld) {
    // Exit 4 -- the same code as a write failure -- rather than a failed read
    // being silently treated as an empty PATH (ROCMAI-449).
    assert_read_failure_stops_the_fix(
        world,
        "PATH",
        &["Plan: prepend", "This only takes effect in NEW shells"],
    );
}

#[then(
    "the CLI stops with exit code 4, saying it could not read the saved override and that nothing was changed"
)]
async fn assert_override_fix_aborts_on_unreadable_scope(world: &mut E2eWorld) {
    assert_read_failure_stops_the_fix(
        world,
        "HSA_OVERRIDE_GFX_VERSION",
        &["Cleared from User scope"],
    );
}

#[then("the CLI does not report the override as already gone")]
async fn assert_override_not_reported_gone(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    for claim in ["No persistent HSA_OVERRIDE_GFX_VERSION", "You're done"] {
        assert!(
            !stdout.contains(claim),
            "a value that could not be read must not be reported as absent ({claim:?}):\n{stdout}"
        );
    }
}

#[then(
    "the CLI stops with exit code 4, saying it could not read the saved device setting and that nothing was changed"
)]
async fn assert_igpu_fix_aborts_on_unreadable_scope(world: &mut E2eWorld) {
    // Nothing after the read is listed here: this is a dry run, so the lines a
    // fix that went on would print are the preview, which the next step checks.
    assert_read_failure_stops_the_fix(world, "HIP_VISIBLE_DEVICES", &[]);
}

#[then("the fix's catalog entry is printed, but not the device setting it would save")]
async fn assert_no_device_setting_plan(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    // `rocm fix` prints the catalog entry before the runner reads anything,
    // so a stopped dry run still shows it; the docs say exactly that. The
    // `Fix:` line is the one `print_recipe` opens the entry with.
    let fix_id = world.model_name.as_deref().expect("no fix id set");
    assert!(
        stdout
            .lines()
            .any(|line| line.starts_with("Fix:") && line.contains(fix_id)),
        "the catalog entry for {fix_id} must still be printed on stdout:\n{stdout}"
    );
    // The runner's own preview, whatever its heading says: the concrete
    // `setx` for the index the When step passed and the dry-run marker. The
    // catalog entry's `Commands:` lists `setx HIP_VISIBLE_DEVICES <dGPU-index>`,
    // a template, so only the concrete index is forbidden.
    for line in [
        "Plan: persist HIP_VISIBLE_DEVICES",
        "already sets HIP_VISIBLE_DEVICES",
        "setx HIP_VISIBLE_DEVICES 1",
        "(dry-run; not executed)",
    ] {
        assert!(
            !stdout.contains(line),
            "a failed read must stop the fix before it plans or judges a write ({line:?}):\n{stdout}"
        );
    }
}

/// A Windows fix whose User-scope read of `var` could not complete exits 4
/// with the one line that says so and that nothing was changed, and prints
/// none of `after`, the lines only a fix that went on would print.
fn assert_read_failure_stops_the_fix(world: &E2eWorld, var: &str, after: &[&str]) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::FAILED),
        "a read that did not complete must stop the fix with exit 4:\n{stdout}\n{stderr}"
    );
    // How PowerShell failed to start is the host's to say (not found, or a
    // spawn error), so the middle of the line is not pinned.
    let start = format!("Could not read the current User {var}: PowerShell ");
    let end = "; nothing was changed.";
    assert!(
        stderr
            .lines()
            .any(|line| line.starts_with(&start) && line.ends_with(end)),
        "expected a stderr line `{start}...{end}`:\n{stderr}"
    );
    let combined = format!("{stdout}\n{stderr}");
    for line in after {
        assert!(
            !combined.contains(line),
            "a failed read must stop the fix before {line:?}:\n{combined}"
        );
    }
}

// ── `rocm diagnose --model` ────────────────────────────────────────

/// The largest curated recipe. Its 905 GiB minimum is above any single machine
/// the suite runs on, which is what makes the "will not run" half of
/// diagnose-21 hold on every lane rather than only on the small ones.
const OVERSIZED_MODEL_REF: &str = "glm5";

/// The smallest curated recipe (2 GiB minimum). Any machine that measured
/// dedicated GPU memory can serve it, so the "ready" half of diagnose-22 holds
/// on every discrete-GPU lane rather than only the Instinct one. An APU lane
/// reaches that half too, on the `degraded` branch it allows: its measured
/// figure is the shared pool read by `rocm_core::detect_host_unified_memory_gib`
/// (`amd-smi`'s own reading there is the BIOS carve-out, not the pool the
/// engine allocates from), and a ceiling on memory shared with the operating
/// system can never promise `ready`. Only an APU whose pool could not be read
/// at all lands in the "could not measure" half, alongside hosts with no GPU
/// and hosts with no telemetry whatsoever.
const SMALLEST_MODEL_REF: &str = "qwen-smoke";

/// A recipe index path that cannot exist, used to make the catalog source
/// genuinely unreachable rather than merely empty. Under the scenario's isolated
/// root so it is impossible for a runner to have planted one there.
fn unreachable_index_path(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("no-such-recipe-index.json")
}

/// A model-weight cache the scenario owns and that starts out absent, so
/// "nothing was fetched" is a question about a directory the runner cannot have
/// pre-populated. The shared `HF_HOME` the harness normally sets could not
/// answer it: it is deliberately shared across scenarios and already holds
/// weights.
fn scenario_weights_dir(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("weights-must-stay-empty")
}

/// Read the `model` section of a `rocm diagnose --model ... --json` report.
fn model_section(world: &E2eWorld) -> serde_json::Value {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let report: serde_json::Value =
        serde_json::from_str(output).expect("diagnose --json did not emit valid JSON");
    report
        .get("model")
        .cloned()
        .filter(|value| !value.is_null())
        .unwrap_or_else(|| panic!("diagnose --model emitted no model section:\n{output}"))
}

fn model_field<'a>(model: &'a serde_json::Value, field: &str) -> &'a serde_json::Value {
    model
        .get(field)
        .unwrap_or_else(|| panic!("the model section has no `{field}`: {model:#}"))
}

fn model_verdict(model: &serde_json::Value) -> &str {
    model_field(model, "verdict")
        .as_str()
        .expect("verdict is not a string")
}

/// Whether this host measured its own GPU memory. Everything downstream of it
/// differs per lane, so it is read back from the report rather than assumed.
fn measured_gpu_gib(model: &serde_json::Value) -> Option<f64> {
    model_field(model, "available_gpu_memory_gib").as_f64()
}

#[given("a user asking about a model no single machine could serve")]
async fn user_asks_about_an_oversized_model(world: &mut E2eWorld) {
    world.model_name = Some(OVERSIZED_MODEL_REF.to_string());
    let weights = scenario_weights_dir(world);
    world
        .command_env
        .push(("HF_HOME", weights.into_os_string()));
}

#[given("a user asking about the smallest curated model")]
async fn user_asks_about_the_smallest_model(world: &mut E2eWorld) {
    world.model_name = Some(SMALLEST_MODEL_REF.to_string());
}

#[given("a machine that cannot reach the model recipe catalog")]
async fn machine_cannot_reach_the_catalog(world: &mut E2eWorld) {
    // The public key path is supplied too. Without it the CLI fails earlier, on
    // the missing key rather than the missing index, and the scenario would be
    // asserting about a different unreachable thing than the one it names.
    let index = unreachable_index_path(world);
    let key = index.with_extension("pem");
    world
        .command_env
        .push(("ROCM_CLI_MODEL_RECIPE_INDEX_PATH", index.into_os_string()));
    world.command_env.push((
        "ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH",
        key.into_os_string(),
    ));
    world.model_name = Some(SMALLEST_MODEL_REF.to_string());
}

#[when("the user asks the CLI whether that model would run, in machine-readable form")]
async fn user_asks_whether_a_model_would_run(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model named");
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--model", &model, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("a tool asks the CLI for its catalog in machine-readable form")]
async fn tool_reads_catalog(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the model is never reported as ready")]
async fn assert_model_is_never_ready(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let model = model_section(world);
    assert_ne!(
        model_verdict(&model),
        "ready",
        "the `{OVERSIZED_MODEL_REF}` recipe needs more memory than any single machine here has, \
         so no lane may call it ready: {model:#}"
    );
}

#[then("a machine that measured its GPU is told the model will not run, and what would")]
async fn assert_measured_machine_is_blocked_with_alternatives(world: &mut E2eWorld) {
    let model = model_section(world);
    let Some(available) = measured_gpu_gib(&model) else {
        return;
    };
    assert_eq!(
        model_verdict(&model),
        "blocked",
        "this machine measured {available} GiB against a 905 GiB recipe, so the answer is a \
         refusal and not anything softer: {model:#}"
    );
    let alternatives = model_field(&model, "alternatives")
        .as_array()
        .expect("alternatives is not an array")
        .clone();
    assert!(
        !alternatives.is_empty(),
        "a refusal with nothing offered instead leaves the user where they started: {model:#}"
    );
    // The point of naming an alternative is that it runs HERE. One that does not
    // fit either is worse than silence: it costs the user a second download to
    // find out.
    for alternative in &alternatives {
        let required = alternative
            .get("required_gpu_memory_gib")
            .and_then(serde_json::Value::as_f64);
        assert!(
            required.is_none_or(|required| required <= available),
            "`{}` was offered as what would run instead, but it needs {required:?} GiB and this \
             machine measured {available} GiB: {model:#}",
            alternative
                .get("model_ref")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<unnamed>")
        );
    }
}

#[then(
    "a machine that could not measure its GPU is told why, rather than that the model is incompatible"
)]
async fn assert_unmeasured_machine_is_told_why(world: &mut E2eWorld) {
    let model = model_section(world);
    if measured_gpu_gib(&model).is_some() {
        return;
    }
    // Four different machines land here and none of them deserves the same
    // answer. One has no GPU at all, which is a fact and a refusal the CLI can
    // stand behind. Another has an engine this platform's gate rules out
    // before memory is even considered -- the gate runs first because a model
    // that fits in memory still will not run on an engine with no adapter
    // here, and reporting a memory verdict instead would be true and useless.
    // A third has a GPU whose memory it could not read at all, which is a gap
    // in what the CLI can see and must not be dressed up as a verdict about
    // the model. The fourth is an APU whose shared pool could not be read on
    // this particular host (an older kernel with no `mem_info_gtt_total`, a
    // container with no DRM device passed through): `amd-smi` telemetry
    // exists, but it names the BIOS carve-out rather than the pool the engine
    // allocates from, and running it again would answer identically forever --
    // so that gap earns its own reason, distinct from the no-telemetry-at-all
    // case, and no dead-end remediation. An APU whose pool IS readable never
    // reaches this step: it reports a figure, and diagnose-81 covers it.
    // None of the four may be reported as "this model is too big for you".
    let evidence = model_field(&model, "evidence").to_string();
    match model_verdict(&model) {
        "blocked" => {
            // Two causes reach `blocked` with nothing measured: the engine
            // platform gate, and no GPU being visible at all. They must not
            // be told apart by sniffing the same evidence text a collapse
            // would corrupt -- `fix.summary` is written by two independent
            // call sites in `assess_model_for_host`, so a future bug that
            // makes one cause's evidence drift into the other's still gets
            // caught here instead of passing silently.
            let fix_summary = model_field(&model, "fix")
                .get("summary")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            match fix_summary {
                "serve this model from a platform that has the engine" => {
                    let engine = model_field(&model, "engine").as_str().unwrap_or_default();
                    assert!(
                        evidence.contains(&format!("{engine} has no adapter")),
                        "the engine-platform refusal has to name the engine this host ruled \
                         out, or the user cannot tell which one to avoid: {model:#}"
                    );
                    assert!(
                        evidence.contains("WSL or Linux"),
                        "the engine-platform refusal has to offer the other-platform remedy, \
                         or the user has nothing to act on: {model:#}"
                    );
                }
                "make a GPU visible to ROCm, then ask again" => {
                    assert!(
                        evidence.contains("no GPU is visible to ROCm"),
                        "the GPU-visibility refusal has to name the absent GPU, or the user \
                         reads this as a fact about the model: {model:#}"
                    );
                    assert!(
                        model_field(&model, "fix")
                            .get("commands")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(|commands| commands
                                .iter()
                                .any(|command| command.as_str() == Some("rocm diagnose"))),
                        "a host with no GPU at all has a real next step (`rocm diagnose`); \
                         losing it would strand the user: {model:#}"
                    );
                }
                other => panic!(
                    "a machine that measured nothing reached a blocked verdict behind a fix \
                     summary (`{other}`) this scenario does not know how to tell apart: \
                     {model:#}"
                ),
            }
            assert!(
                model_field(&model, "available_gpu_memory_gib").is_null(),
                "a machine that measured nothing must not report a figure it compared against: \
                 {model:#}"
            );
        }
        "undetermined" => match model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default()
        {
            "accelerator_memory_unknown" => {
                assert!(
                    evidence.contains("could not be read"),
                    "the no-telemetry-at-all reason has to say the memory could not be read, or \
                     the user reads it as a fact about the model: {model:#}"
                );
                assert!(
                    !model_field(&model, "fix").is_null(),
                    "a host with no telemetry at all has a real next step (`amd-smi metric \
                     --json`); collapsing this into the APU case would drop it: {model:#}"
                );
            }
            "unified_memory_unreadable" => {
                assert!(
                    evidence.contains("shares with the operating system"),
                    "the APU reason has to say the pool is shared with the operating system, \
                     or the user reads it as a fact about the model: {model:#}"
                );
                assert!(
                    model_field(&model, "fix").is_null(),
                    "nothing this host can run makes its pool readable -- `amd-smi` already ran \
                     and named the carve-out, and would answer identically forever; offering a \
                     command would be a dead end: {model:#}"
                );
            }
            other => panic!(
                "a machine that could not measure its GPU reported an undetermined reason \
                 `{other}` this scenario does not know about: {model:#}"
            ),
        },
        other => panic!(
            "a machine that could not measure its GPU reported `{other}`, which claims more than \
             it knows: {model:#}"
        ),
    }
}

#[then("the human-readable answer names what would run instead")]
async fn assert_human_answer_names_alternatives(world: &mut E2eWorld) {
    let model = model_section(world);
    if measured_gpu_gib(&model).is_none() {
        return;
    }
    let expected = model_field(&model, "alternatives")
        .as_array()
        .and_then(|alternatives| alternatives.first().cloned())
        .and_then(|alternative| {
            alternative
                .get("model_ref")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .expect("the machine-readable answer offered no alternative to look for");
    // The same question again without `--json`: the structured answer being
    // right is no use if the report the user actually reads does not carry it.
    let (stdout, _, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--model", OVERSIZED_MODEL_REF]);
    assert_eq!(rc, 0, "diagnose should exit 0 (it is a query)");
    assert!(
        stdout.contains(&expected),
        "the human-readable report never names `{expected}` as what would run instead:\n{stdout}"
    );
}

#[then("no model weights were fetched")]
async fn assert_no_weights_were_fetched(world: &mut E2eWorld) {
    // Two places a fetch would land: the model-weight cache the scenario pointed
    // the CLI at, and rocm-cli's own artifact cache under the isolated data dir.
    // Neither exists before the run, so their continued absence is not something
    // the runner could have arranged in advance.
    let weights = scenario_weights_dir(world);
    assert!(
        !weights.exists(),
        "asking whether a model would run created {} -- the answer is supposed to cost no \
         download",
        weights.display()
    );
    let artifacts = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("data")
        .join("models")
        .join("artifacts");
    assert!(
        !artifacts.exists(),
        "asking whether a model would run populated the artifact cache at {}",
        artifacts.display()
    );
}

#[then("a machine with enough measured GPU memory is told the model is ready")]
async fn assert_fitting_model_is_ready(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let model = model_section(world);
    let Some(available) = measured_gpu_gib(&model) else {
        return;
    };
    let required = model_field(&model, "required_gpu_memory_gib")
        .as_f64()
        .unwrap_or(0.0);
    if available < required {
        return;
    }
    // `degraded` is allowed alongside `ready` for two reasons, and both are
    // properties of the lane rather than of the model: a machine whose system
    // RAM is below the recipe's recommendation still runs it, and an APU's
    // measured figure is a ceiling on memory shared with the operating system,
    // which never promises `ready` (ROCMAI-912). Calling either a failure would
    // make this scenario a test of the runner's hardware.
    assert!(
        matches!(model_verdict(&model), "ready" | "degraded"),
        "this machine measured {available} GiB against a {required} GiB recipe, so the model runs \
         here: {model:#}"
    );
}

#[then("the answer names the engine that would serve it")]
async fn assert_answer_names_the_engine(world: &mut E2eWorld) {
    let model = model_section(world);
    // Named whatever the verdict, as long as a recipe was read: which engine
    // would serve a model does not depend on whether it fits, and withholding it
    // on a refusal is what would leave the user unable to check an alternative.
    if model_field(&model, "canonical_model_id").is_null() {
        return;
    }
    let engine = model_field(&model, "engine")
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        !engine.is_empty(),
        "the answer names no engine, so the user cannot tell what `rocm serve` would start: \
         {model:#}"
    );
}

#[then("the CLI reports that it could not determine the answer")]
async fn assert_catalog_failure_is_undetermined(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let model = model_section(world);
    assert_eq!(
        model_verdict(&model),
        "undetermined",
        "a catalog that could not be read says nothing about the model, so no verdict about the \
         model may be reported: {model:#}"
    );
}

#[then("the reason given is the unreachable catalog, not the model")]
async fn assert_reason_is_the_catalog(world: &mut E2eWorld) {
    let model = model_section(world);
    assert_eq!(
        model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default(),
        "catalog_unreachable",
        "the reason must name the source, not the model: {model:#}"
    );
    let index = unreachable_index_path(world);
    let file_name = index
        .file_name()
        .expect("index path has no file name")
        .to_string_lossy()
        .into_owned();
    let evidence = model_field(&model, "evidence").to_string();
    assert!(
        evidence.contains(&file_name),
        "the evidence never names the source that could not be read ({}): {evidence}",
        index.display()
    );
}

#[then("nothing is claimed about whether the model fits this machine")]
async fn assert_nothing_claimed_about_fit(world: &mut E2eWorld) {
    let model = model_section(world);
    // The recipe was never read, so its requirement is not known. Reporting one
    // anyway -- even a plausible one -- is how an unreachable source turns into
    // a confident statement about the model.
    for field in ["required_gpu_memory_gib", "canonical_model_id"] {
        assert!(
            model_field(&model, field).is_null(),
            "`{field}` was reported for a model whose recipe was never read: {model:#}"
        );
    }
}

/// A ref shaped like a real model name but planted nowhere in the built-in
/// catalog. Deliberately not a nonsense string: the point of the scenario is
/// that a well-formed ref outside the curated set is still undetermined, not
/// that a malformed one is.
const UNCURATED_MODEL_REF: &str = "e2e-fixtures/not-a-curated-model";

#[given("a user asking about a model the curated catalog does not carry")]
async fn user_asks_about_an_uncurated_model(world: &mut E2eWorld) {
    world.model_name = Some(UNCURATED_MODEL_REF.to_string());
}

#[then("the reason given is that the model is not curated, not that it does not fit")]
async fn assert_reason_is_not_curated(world: &mut E2eWorld) {
    let model = model_section(world);
    assert_eq!(
        model_verdict(&model),
        "undetermined",
        "a model the catalog never carried is not a refusal, and must not be scored as one: \
         {model:#}"
    );
    assert_eq!(
        model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default(),
        "model_not_curated",
        "the reason must name the missing metadata, or the user reads it as a fact about \
         whether the model fits: {model:#}"
    );
}

pub(crate) fn workspace_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("e2e-cucumber must live under <workspace>/tests")
        .to_path_buf()
}

pub(crate) fn xtask_command() -> std::process::Command {
    if let Some(binary) = std::env::var_os("ROCM_XTASK_BINARY") {
        std::process::Command::new(binary)
    } else {
        let mut command = std::process::Command::new(
            std::env::var_os("CARGO").unwrap_or_else(|| std::ffi::OsString::from("cargo")),
        );
        command.arg("xtask");
        command
    }
}

/// Write `document` as a signed recipe index under the scenario's own root and
/// point the CLI's three index environment variables at it.
///
/// Signing is not optional: a configured index that fails verification is read
/// as an unreachable catalog, and every scenario below would then be asserting
/// about that instead of about its recipes. `stem` names the files so two
/// fixtures in one scenario cannot overwrite each other.
fn sign_recipe_index_and_point_cli(world: &mut E2eWorld, stem: &str, document: &serde_json::Value) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let index = root.join(format!("{stem}-recipes.json"));
    let signature = root.join(format!("{stem}-recipes.json.sig"));
    let public_key = root.join(format!("{stem}-recipe-public.pem"));
    let private_key = root.join(format!("{stem}-recipe-private.pem"));

    std::fs::write(
        &index,
        serde_json::to_vec_pretty(document).expect("failed to serialize recipe fixture"),
    )
    .expect("failed to write recipe fixture");

    let keygen = xtask_command()
        .args(["keygen", "--private-out"])
        .arg(&private_key)
        .arg("--public-out")
        .arg(&public_key)
        .current_dir(workspace_root())
        .status()
        .expect("failed to run xtask keygen");
    assert!(keygen.success(), "xtask keygen failed");
    let sign = xtask_command()
        .args(["sign", "--private-key"])
        .arg(&private_key)
        .arg("--in")
        .arg(&index)
        .arg("--out")
        .arg(&signature)
        .current_dir(workspace_root())
        .status()
        .expect("failed to run xtask sign");
    assert!(sign.success(), "xtask sign failed");

    world
        .command_env
        .push(("ROCM_CLI_MODEL_RECIPE_INDEX_PATH", index.into_os_string()));
    world.command_env.push((
        "ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH",
        signature.into_os_string(),
    ));
    world.command_env.push((
        "ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH",
        public_key.into_os_string(),
    ));
}

/// A ref that exists only in the synthetic catalog [`user_asks_about_a_ram_degraded_model`]
/// signs and points the CLI at.
const DEGRADED_MODEL_REF: &str = "e2e-fixtures/ram-degraded";

/// A recipe that needs almost no GPU memory -- so it clears the fit check on
/// any lane that measured a GPU at all -- but recommends more system RAM than
/// any real test host has, so the RAM softening is the only thing left that
/// can fire. Built fresh per scenario (mirrors the signed-catalog pattern in
/// `artifact_steps.rs`) because no built-in recipe can produce this
/// combination: every built-in recipe's RAM recommendation scales with its
/// GPU requirement, and `detect_system_ram_gib` has no env-var override to
/// fake the other side of the comparison.
#[given("a user asking about a model that recommends far more system RAM than this host has")]
async fn user_asks_about_a_ram_degraded_model(world: &mut E2eWorld) {
    let document = serde_json::json!({
        "schema_version": 1,
        "source": "e2e-ram-degraded",
        "recipes": [{
            "canonical_model_id": DEGRADED_MODEL_REF,
            "aliases": [],
            "task": "chat",
            "source": "signed_recipe_index",
            "revision": "main",
            "loader": "transformers",
            "trust_remote_code": false,
            "dtype": "float16",
            "device_policy": "gpu_required",
            "min_gpu_mem_gb": 1,
            "recommended_system_ram_gb": 999_999,
            "artifacts": [],
            "engine_recipes": [],
            "manual_alternatives": [],
            "featured": false,
            "chat_template_mode": "auto",
            // `lemonade`, not `vllm`: this scenario carries no platform tag and
            // runs on every lane, including native Windows, where vLLM has no
            // adapter and would be ruled out before the RAM softening this
            // scenario exists to exercise ever runs -- turning the expected
            // `degraded` into `blocked` on exactly the lane that also measures
            // a GPU. `lemonade` is not ruled out on any lane this suite runs.
            "preferred_engines": ["lemonade"],
            "warnings": []
        }]
    });
    sign_recipe_index_and_point_cli(world, "degraded", &document);
    world.model_name = Some(DEGRADED_MODEL_REF.to_string());
}

#[then("a machine with enough measured GPU memory to run it is told the model is degraded")]
async fn assert_ram_short_machine_is_degraded(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let model = model_section(world);
    let Some(_available) = measured_gpu_gib(&model) else {
        // No GPU measurement means this lane cannot clear the fit check at
        // all, so it lands on the "no GPU visible" or "memory unknown" halves
        // that the reused unmeasured-machine step already covers -- not on
        // degraded.
        return;
    };
    assert_eq!(
        model_verdict(&model),
        "degraded",
        "this recipe needs 1 GiB of GPU memory (which any measuring lane clears) and recommends \
         999999 GiB of system RAM (which no real host has), so the RAM softening is the only \
         path left, and blocked or ready are both wrong here: {model:#}"
    );
}

// ── `--model` with `--distro` ──────────────────────────────────────

#[given("a user who asks --model together with --distro")]
async fn user_asks_model_with_distro(world: &mut E2eWorld) {
    world.model_name = Some(SMALLEST_MODEL_REF.to_string());
}

#[when("the user asks the CLI to diagnose with both flags")]
async fn user_diagnoses_with_model_and_distro(world: &mut E2eWorld) {
    let model_ref = world.model_name.clone().expect("no model ref set");
    // No distro name given: the refusal must fire on the flag itself, before
    // any probe that would need one to exist runs at all -- so this holds on
    // a lane with no WSL and no `wsl.exe`, not only on a WSL host.
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &[cmd::DIAGNOSE, "--model", &model_ref, "--distro"]);
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI what a report would carry")]
async fn user_asks_what_a_report_would_carry(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--report"]);
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[then("the CLI refuses and says --model answers for this machine, not the one --distro names")]
async fn assert_model_with_distro_refused(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    let rc = world.cli_rc.expect("no exit code recorded");
    assert_ne!(
        rc, 0,
        "--model together with --distro must be refused, not answered:\n{output}"
    );
    assert!(
        output.contains("--model answers for the machine running this command")
            && output.contains("--distro points the examination at a different one"),
        "the refusal must say --model answers for this machine and --distro names another \
         one, not some other failure (e.g. wsl.exe missing, which would mean the refusal fired \
         too late -- after a probe attempt rather than on the flag itself):\n{output}"
    );
    // The refusal must fire before any probe, so it must not also carry a
    // probe failure (e.g. "wsl.exe was not found") -- that would mean the two
    // flags together produced the right exit code for the wrong reason.
    assert!(
        !output.to_lowercase().contains("wsl.exe"),
        "the refusal must preempt the distro probe entirely, not race it:\n{output}"
    );
}

#[then("no model verdict is reported")]
async fn assert_no_model_verdict_on_refusal(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    let model_ref = world.model_name.clone().expect("no model ref set");
    // Not a bare `contains("rocm diagnose --model ")`: the refusal's own
    // remediation text names that command (with a literal `<model>`
    // placeholder) as what to run instead, so that substring appears in a
    // correct refusal too. A real verdict line always follows the command
    // with the actual ref and a colon (`render_model_readiness_text`'s
    // leading line); the placeholder never does.
    let verdict_marker = format!("rocm diagnose --model {model_ref}:");
    assert!(
        !output.contains(&verdict_marker),
        "a refused request must not also report a model verdict for the wrong machine:\n{output}"
    );
}

#[when("the user asks the CLI what a report would carry in machine-readable form")]
async fn user_asks_what_a_report_would_carry_json(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--report", "--json"]);
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

/// Text mode, not `--json`: it prints the report and the mail link that
/// `--send` would offer, so both surfaces a paste could leak into are read.
/// No `--send`, so nothing is opened or sent.
#[when(
    "the user asks the CLI what a report would carry, naming vLLM as the engine the error came from"
)]
async fn user_asks_for_a_report_naming_vllm(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    // With the scenario's environment, so a simulated machine planted by a
    // Given step is the one examined.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            &symptom,
            "--engine",
            "vllm",
            "--report",
        ],
    );
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[then("nothing the user pasted appears in what the CLI printed")]
async fn assert_paste_absent_from_report(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    // A refusal is fixed text that never quotes the paste, so sweeping one
    // proves nothing. The scenario plants a machine whose report is prepared;
    // require that report (`cli_version` is a field only a `Report` carries,
    // see `answer_names_nothing_identifying`) before sweeping it.
    assert!(
        out.contains("a report would carry") && out.contains("cli_version"),
        "no report was prepared, so there is nothing to check the paste against; the \
         simulated released GPU should have produced one:\n{out}"
    );
    for detail in PASTED_MACHINE_DETAILS {
        assert!(
            !out.contains(detail),
            "{detail:?} from the user's paste reached what a report would carry:\n{out}"
        );
    }
    assert!(
        !out.contains("provenance"),
        "the diagnosis's provenance reached what a report would carry:\n{out}"
    );
}

#[then("the CLI either shows the whole report or says why it will not prepare one")]
async fn report_is_shown_or_refused(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let shown = out.contains("a report would carry");
    let refused = out.contains("no report was prepared") || out.contains("No report was prepared");
    assert!(
        shown || refused,
        "asking for a report produced neither a report nor a stated refusal, which leaves a \
         user unable to tell what would be published:\n{out}"
    );
    assert_eq!(
        world.cli_rc,
        Some(0),
        "a refusal is this command working, not failing, so both branches exit 0:\n{out}"
    );
}

#[then("the CLI states that nothing has been sent")]
async fn nothing_has_been_sent(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    // Only the prepared-report branch makes the promise; a refusal prepared
    // nothing to send, so requiring the sentence there would assert about a
    // report that does not exist.
    if out.contains("a report would carry") {
        assert!(
            out.contains("Nothing has been sent"),
            "the report was shown without saying it stayed here, which is the one thing a user \
             needs to know before reading it:\n{out}"
        );
    }
}

#[then("the answer names no user, no host, and no file path")]
async fn answer_names_nothing_identifying(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    // A refusal envelope (`{"schema","refused","explanation"}`) trivially
    // contains none of the markers swept below, so on a lane whose hardware is
    // not on the allowlist -- the common case, since most lanes have no AMD
    // GPU at all -- every sweep would pass without a report ever having
    // existed to sweep. Branch on the outcome, the same way the sibling step
    // `nothing_has_been_sent` already does.
    //
    // `cli_version` is the discriminator, not `architecture`: the
    // `ArchitectureUnreadable` refusal's own explanation text ("No AMD GPU
    // *architecture* could be read here...") contains the word "architecture",
    // so keying off that field name would make this same vacuous pass survive
    // under a different guise on exactly the refusal this sandbox reaches.
    // `cli_version` is a field `Report` carries and no refusal explanation
    // does.
    if out.contains("cli_version") {
        assert!(
            out.contains("architecture"),
            "a genuine report is missing the architecture field it is supposed to carry:\n{out}"
        );
    } else {
        assert!(
            out.contains("no report was prepared")
                || out.contains("No report was prepared")
                || out.contains("\"refused\""),
            "the output is neither a genuine report nor a stated refusal, so this assertion \
             would otherwise pass without a report ever existing to check:\n{out}"
        );
        return;
    }
    assert_names_no_user_host_or_path(&out);
}

/// The sweep behind the claim that a report names no user, host, or file path.
///
/// Shared by the step that checks the report and the step that checks the
/// sentence the CLI prints about it, so the sentence is held to the same proof.
fn assert_names_no_user_host_or_path(out: &str) {
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_default();
    if !user.is_empty() && user.len() > 2 {
        assert!(
            !out.contains(&user),
            "the user name reached what a report would publish:\n{out}"
        );
    }
    let host = hostname_of_this_machine();
    if !host.is_empty() && host.len() > 2 {
        assert!(
            !out.contains(&host),
            "the host name reached what a report would publish:\n{out}"
        );
    }
    for path_marker in ["/opt/rocm", "/home/", "C:\\", "/usr/"] {
        assert!(
            !out.contains(path_marker),
            "a file path ({path_marker}) reached what a report would publish:\n{out}"
        );
    }
}

/// The mailbox `--send` offers to prefill, mirrored from
/// `rocm_core::report_delivery::DESTINATION`. Kept as a literal rather than a
/// dependency on `rocm-core`: this crate only runs the built binary, it does
/// not link the library behind it.
const REPORT_DESTINATION: &str = "ROCmCLI@amd.com";

#[when("the user asks the CLI for a way to send a report, without asking to see the report first")]
async fn user_asks_to_send_without_report(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--send"]);
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[then("the CLI refuses and explains that the report must be requested too")]
async fn assert_send_without_report_refused(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::USAGE),
        "asking for a way to send a report without asking to see it first is an argument \
         mistake, caught before anything is examined, so it exits the way any other bad \
         argument combination does:\n{out}"
    );
    assert!(
        out.contains("--report"),
        "the refusal does not name the flag the user needed to add first:\n{out}"
    );
}

/// Forces the headless branch deterministically: no display of any kind, no
/// SSH-forwarded display, and no override asking for a browser regardless.
/// Linux-only in effect, because the CLI under test only reads these on
/// Linux — but the scenario that uses this is the one tagged
/// `@requires-os:linux`, not this helper, so nothing here needs to branch on
/// host.
#[when("the user asks the CLI for a way to send a report, with no desktop available to open it on")]
async fn user_asks_to_send_on_a_headless_machine(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &[cmd::DIAGNOSE, "--report", "--send"],
        &[
            ("DISPLAY", ""),
            ("WAYLAND_DISPLAY", ""),
            ("SSH_CONNECTION", ""),
            ("SSH_CLIENT", ""),
            ("SSH_TTY", ""),
            ("ROCM_NO_BROWSER", ""),
        ],
    );
    world.cli_output = Some(format!("{stdout}\n{stderr}"));
    world.cli_rc = Some(rc);
}

#[then("the CLI prints the address to mail and a link, and starts nothing")]
async fn assert_send_headless_prints_address_and_link(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    // Same discriminator as `answer_names_nothing_identifying`: a refusal
    // envelope has no `cli_version` field, so branch on its presence rather
    // than asserting a shape that only a genuine report has.
    if out.contains("cli_version") {
        assert!(
            out.contains(REPORT_DESTINATION),
            "a headless machine was not given the address to mail by hand:\n{out}"
        );
        assert!(
            out.contains("mailto:"),
            "a headless machine was not given a link, only the sentence around it:\n{out}"
        );
        assert!(
            !out.contains("was opened"),
            "a mail client was reported opened on a machine with no desktop to open it on:\n{out}"
        );
    } else {
        assert!(
            out.contains("no report was prepared")
                || out.contains("No report was prepared")
                || out.contains("\"refused\""),
            "the output is neither a genuine report nor a stated refusal, so this assertion \
             would otherwise pass without a report ever existing to check:\n{out}"
        );
    }
}

#[then(
    "the CLI says the mail carries the user's own address, and the report names no user, host, or file path"
)]
async fn assert_sender_notice_is_given_and_true(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let notice = "it goes from your own mail account and carries your address";
    // Same discriminator as above. A refusal offers no mail, so it has nothing
    // to say about one.
    if out.contains("cli_version") {
        assert!(
            out.contains(notice),
            "a mail was offered without telling the user it carries their address:\n{out}"
        );
        assert!(
            out.contains("The report itself names no user, host, or file path."),
            "the notice no longer states what the report leaves out:\n{out}"
        );
        // The second sentence is a claim about this output. Prove it here,
        // against the same run, rather than trusting the wording. The notice
        // line itself is left out of the sweep: it names the words "user",
        // "host" and "path", and a lane whose `$USER` or host name is one of
        // them (`USER=user` is common in containers) would fail on the
        // sentence instead of on the report.
        let without_notice: String = out
            .lines()
            .filter(|line| !line.contains(notice))
            .collect::<Vec<_>>()
            .join("\n");
        assert_names_no_user_host_or_path(&without_notice);
    } else {
        assert!(
            !out.contains(notice),
            "a refusal offers no mail, yet the user was told about one:\n{out}"
        );
    }
}

/// This machine's host name, or empty when it cannot be read.
///
/// Read here rather than from the CLI: the assertion is that the name never
/// appears in a report, so taking it from the thing under test would compare
/// the report against itself.
fn hostname_of_this_machine() -> String {
    std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .unwrap_or_default()
}

#[then("the CLI explains that it will not make the change itself")]
async fn assert_fix_is_advisory(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix output");
    assert_eq!(
        world.cli_rc,
        Some(0),
        "printing advice is not a failure:\n{output}"
    );
    assert!(
        output.contains("print-only") || output.contains("will NOT run it"),
        "the user has to be told the CLI is not going to do this for them:\n{output}"
    );
}

#[then("the CLI offers both options without ranking them")]
async fn assert_both_options_unranked(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no fix output");
    // Both remedies have to be present. Offering one is a recommendation by
    // omission, and the wrong one breaks a working environment.
    //
    // Keyed on the option markers rather than on words like "remove", which also
    // occur in the surrounding prose -- an assertion that matched those would
    // still pass with one of the two options deleted, which is exactly the
    // regression it exists to catch.
    for option in ["(a)", "(b)"] {
        assert!(
            output.contains(option),
            "only one way out was offered; option `{option}` is missing, which makes \
             the other a recommendation by omission:\n{output}"
        );
    }
    assert!(
        output.contains("Neither option is recommended"),
        "the CLI has to say it is not choosing between them -- which is right \
         depends on which stack the user means to keep:\n{output}"
    );
}

#[when("the user asks the CLI to apply that fix in machine-readable form")]
async fn user_applies_fix_as_json(world: &mut E2eWorld) {
    let fix_id = world.model_name.clone().expect("no fix id set");
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, &fix_id, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the catalog names every entry and what the CLI does with each")]
async fn assert_catalog_is_complete(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "reading the catalog is a query");
    let output = world.cli_output.as_ref().expect("no catalog output");
    let catalog: serde_json::Value = serde_json::from_str(output)
        .unwrap_or_else(|e| panic!("the catalog is not machine-readable ({e}):\n{output}"));

    // Against the same pinned list the human listing is held to, so the two
    // forms cannot come to describe different catalogs.
    let ids: Vec<&str> = catalog["entries"]
        .as_array()
        .unwrap_or_else(|| panic!("no entries in the catalog:\n{catalog:#}"))
        .iter()
        .filter_map(|e| e["id"].as_str())
        .collect();
    assert_eq!(
        ids, CATALOG_FIX_IDS,
        "the published catalog and the documented one disagree"
    );

    // Per platform, not per entry: an entry can be applied on one platform and
    // only explained on another, and a reader that could not see that would be
    // told the wrong thing on one of them.
    for entry in catalog["entries"].as_array().expect("entries") {
        let platforms = entry["platforms"]
            .as_array()
            .unwrap_or_else(|| panic!("{} names no platforms:\n{entry:#}", entry["id"]));
        assert!(
            !platforms.is_empty(),
            "{} applies nowhere, which cannot be right:\n{entry:#}",
            entry["id"]
        );
        for platform in platforms {
            assert!(
                platform["os"].is_string() && platform["class"].is_string(),
                "{} does not say what it does on a platform it applies to:\n{platform:#}",
                entry["id"]
            );
        }
    }
    assert!(
        catalog["contract_version"].is_number(),
        "a reader cannot tell whether it understands this catalog:\n{catalog:#}"
    );
}

#[then("it gives the meaning of every exit code the CLI can return")]
async fn assert_exit_codes_published(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no catalog output");
    let catalog: serde_json::Value = serde_json::from_str(output).expect("catalog parses");
    let codes = catalog["exit_codes"]
        .as_object()
        .unwrap_or_else(|| panic!("the catalog publishes no exit codes:\n{catalog:#}"));
    // Naming them is the point: a caller that receives a 3 and cannot look it up
    // is back to guessing, which is what the prose it replaces forced it to do.
    for name in [
        "ok",
        "internal",
        "unknown_id",
        "not_applicable",
        "failed",
        "declined",
    ] {
        assert!(
            codes.contains_key(name),
            "the published exit codes are missing `{name}`:\n{catalog:#}"
        );
    }
    // A name without a meaning leaves the caller guessing just the same, so
    // every published code needs a description that says something.
    for name in codes.keys() {
        let description = catalog["exit_code_descriptions"][name]
            .as_str()
            .unwrap_or_default();
        assert!(
            !description.trim().is_empty(),
            "exit code `{name}` is published without a description:\n{catalog:#}"
        );
    }
}

/// The catalog `rocm fix --json` printed earlier in the scenario. The steps
/// that run the CLI again after it keep their output local, so it stays here.
fn published_catalog(world: &E2eWorld) -> serde_json::Value {
    let output = world.cli_output.as_ref().expect("no catalog was read");
    serde_json::from_str(output).expect("catalog parses")
}

/// The code the catalog publishes for `name`, and its description.
fn published_exit_code(catalog: &serde_json::Value, name: &str) -> (i32, String) {
    let code = catalog["exit_codes"][name]
        .as_i64()
        .unwrap_or_else(|| panic!("no exit code published for `{name}`:\n{catalog:#}"));
    let description = catalog["exit_code_descriptions"][name]
        .as_str()
        .unwrap_or_else(|| panic!("no description published for `{name}`:\n{catalog:#}"))
        .to_owned();
    (
        i32::try_from(code).expect("an exit code fits i32"),
        description,
    )
}

/// Whether some line of `stderr` starts with `prefix`. The description promises
/// a line, not the start of stderr: a one-time `rocm:` notice printed at startup
/// can come before either refusal.
fn has_line_starting_with(stderr: &str, prefix: &str) -> bool {
    stderr.lines().any(|line| line.starts_with(prefix))
}

#[then("asking for a fix it does not offer exits with the code the catalog describes for that")]
async fn assert_unknown_fix_exits_as_published(world: &mut E2eWorld) {
    let catalog = published_catalog(world);
    let (code, description) = published_exit_code(&catalog, "unknown_id");
    let (_stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, "fix-does-not-exist"]);
    assert_eq!(
        rc, code,
        "an unknown fix-id must exit with the code the catalog publishes for it; stderr:\n{stderr}"
    );
    // The description names the message that sets this refusal apart; the
    // refusal has to actually print it, or the advice sends a caller looking
    // for a line that never comes.
    let marker = "Unknown fix-id:";
    assert!(
        description.contains(marker) && has_line_starting_with(&stderr, marker),
        "the description must name `{marker}`, and a stderr line must start with it.\n\
         description: {description}\nstderr:\n{stderr}"
    );
}

#[then(
    "a malformed command line exits with that same code, as the catalog warns, and is told apart by its message"
)]
async fn assert_usage_error_shares_the_unknown_id_code(world: &mut E2eWorld) {
    let catalog = published_catalog(world);
    let (code, description) = published_exit_code(&catalog, "unknown_id");
    assert!(
        description.contains("malformed command line") && description.contains("`error:`"),
        "the catalog must warn that a usage error exits {code} too, and say how to spot it:\n\
         {description}"
    );
    let (_stdout, stderr, rc) = crate::run_rocm(world, &[cmd::FIX, "--no-such-option"]);
    assert_eq!(
        rc, code,
        "a malformed `rocm fix` command line must exit {code}, as the catalog warns; stderr:\n{stderr}"
    );
    // A line for the `error:`, the whole of stderr for the absence: the
    // unknown-id message must appear nowhere in a usage error.
    assert!(
        has_line_starting_with(&stderr, "error:") && !stderr.contains("Unknown fix-id:"),
        "a usage error must be distinguishable by its message, as the catalog says:\n{stderr}"
    );
}

#[then("the CLI refuses and explains that the two cannot be combined")]
async fn assert_json_with_fix_id_refused(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_ref().expect("no stderr");
    assert_eq!(
        world.cli_rc,
        Some(1),
        "a request with no answer must exit 1, as README.md documents"
    );
    assert!(
        stderr.contains("--json"),
        "the refusal has to name what was wrong with the request:\n{stderr}"
    );
    // Nothing may be emitted that a caller could mistake for the catalog.
    let stdout = world.cli_output.as_ref().map_or("", String::as_str);
    assert!(
        serde_json::from_str::<serde_json::Value>(stdout).is_err(),
        "a refused request still produced machine-readable output:\n{stdout}"
    );
}

// ── A GPU ROCm has no build for ────────────────────────────────────

#[given("a machine whose only GPU is one ROCm has no build for")]
async fn machine_with_an_unsupported_gpu(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // One GPU node in the kernel topology, reporting gfx_target_version 90012.
    // That decodes to gfx90c -- the Vega iGPU in Renoir / Lucienne / Cezanne /
    // Barcelo, and the one architecture the catalog says has no ROCm build.
    // `cpu_cores_count 0` with a nonzero `simd_count` is what makes the node a
    // GPU rather than a CPU node.
    let node = root.join("host-root/sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 56\ngfx_target_version 90012\n",
    )
    .expect("failed to write planted KFD node properties");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.join("host-root").into()));
    // An `lspci` that lists an empty bus, ahead of any real one, so the PCI
    // probe succeeds on every runner without describing the runner's cards --
    // a second, supported GPU would make the whole-machine claim false and the
    // cause would correctly not fire.
    let bin = root.join("unsupported-gpu-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    rocm_core::fake_executable::write_fake_executable(&bin.join("lspci"), "#!/bin/sh\nexit 0\n")
        .expect("failed to write the fake lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[when("the user asks the CLI to diagnose that machine's state")]
async fn user_diagnoses_planted_machine(world: &mut E2eWorld) {
    // No `--symptom`: the finding is about the hardware, and the user on this
    // host has no error to paste -- Vulkan inference works. `--top 20` so the
    // assertions below read the whole ranking rather than the default five.
    // Where the cause ranks is a separate question from whether it is reported
    // at all, and the runner's own state can add causes above it.
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--top", "20"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

// ── A GPU the program cannot reach ranks first (ROCMAI-785) ────────

/// The id of the finding that means a WSL distro or container has no
/// `/dev/dxg`, so nothing in it can reach the GPU.
const GPU_NOT_EXPOSED_FIX_ID: &str = "fix-wsl-1-gpu-not-exposed";

/// The id of the vLLM out-of-memory finding.
const VLLM_OOM_FIX_ID: &str = "fix-16-vllm-oom";

/// The planted host root of diagnose-90.
fn container_on_wsl_host_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("wsl-container-host-root")
}

#[given("a container on a WSL machine that was started without the GPU")]
async fn container_on_wsl_without_the_gpu(world: &mut E2eWorld) {
    // A WSL2 kernel string is what makes the probe read the host as WSL even on
    // a bare-metal runner (`is_wsl_host` in rocm-core trusts it on its own), and
    // `/.dockerenv` is the docker marker. No `/dev/dxg` is planted: that absence
    // is the machine under test. Both are read through the host root
    // (`hardware_root.rs` lists them), so a WSL lane's real `/dev/dxg` is hidden
    // too.
    let host = container_on_wsl_host_root(world);
    std::fs::create_dir_all(host.join("proc")).expect("failed to create planted /proc");
    std::fs::write(
        host.join("proc/version"),
        "Linux version 6.6.87.2-microsoft-standard-WSL2 (root@builder) #1 SMP\n",
    )
    .expect("failed to write planted /proc/version");
    std::fs::write(host.join(".dockerenv"), "").expect("failed to plant /.dockerenv");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[when("the user asks the CLI to diagnose that symptom on that machine")]
async fn user_diagnoses_symptom_on_planted_machine(world: &mut E2eWorld) {
    let symptom = world.model_name.clone().expect("no symptom set");
    // `--top 20` so the whole ranking is read, not the default five.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::DIAGNOSE, "--symptom", &symptom, "--top", "20"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Each ranked row of a text report, in order, as `(id, score)`, read from its
/// `#N (<id>) [<TIER> score=<n>/100]` header line.
fn ranked_rows(output: &str) -> Vec<(String, i32)> {
    output
        .lines()
        .filter(|line| line.starts_with('#'))
        .filter_map(|line| {
            let id = line.split_once(" (")?.1.split_once(')')?.0;
            let score = line.split_once("score=")?.1.split_once('/')?.0;
            Some((id.to_owned(), score.parse().ok()?))
        })
        .collect()
}

#[then(
    "the cause ranked first is that the GPU is not exposed to the container, above the out-of-memory finding that scores higher"
)]
async fn assert_unreachable_gpu_ranks_first(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "{output}");
    let rows = ranked_rows(output);
    assert_eq!(
        rows.first().map(|(id, _)| id.as_str()),
        Some(GPU_NOT_EXPOSED_FIX_ID),
        "{rows:?}\n{output}"
    );
    // The container branch of the finding, not the Windows-driver one: this
    // machine's host driver was never the problem.
    assert!(
        output
            .contains("this is a container, and containers only see /dev/dxg when it is passed in"),
        "the finding must say the container was started without the device:\n{output}"
    );
    // The premise: the out-of-memory finding is listed below it with the
    // higher score, so the order is not the score order.
    let first_score = rows[0].1;
    let oom = rows
        .iter()
        .find(|(id, _)| id == VLLM_OOM_FIX_ID)
        .unwrap_or_else(|| {
            panic!("the pasted out-of-memory error must still be listed:\n{output}")
        });
    assert!(
        oom.1 > first_score,
        "the out-of-memory finding must score higher than the cause ranked above it, or \
         this scenario no longer shows the ranking puts the GPU first: {rows:?}"
    );
}

#[then("the closing advice names that cause, and the CLI accepts the fix it names on that machine")]
async fn assert_closing_advice_names_the_unreachable_gpu(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let closing = format!("run `rocm fix {GPU_NOT_EXPOSED_FIX_ID}` (the top-ranked cause)");
    assert!(output.contains(&closing), "{output}");
    assert!(
        !output.contains(&format!("Next step: run `rocm fix {VLLM_OOM_FIX_ID}`")),
        "the out-of-memory finding scores HIGH but is not the next step:\n{output}"
    );
    // The named command, run on the same planted machine: `rocm fix` decides
    // whether a WSL entry applies by reading `/dev/dxg` and `/proc/version`
    // through the host root, so off it a bare-metal lane would refuse the id
    // for a reason unrelated to the advice.
    let host = container_on_wsl_host_root(world);
    let (fix_stdout, fix_stderr, rc) = crate::run_rocm_with_env(
        world,
        &[cmd::FIX, GPU_NOT_EXPOSED_FIX_ID],
        &[("ROCM_CLI_TEST_HOST_ROOT", host.to_string_lossy().as_ref())],
    );
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(
            &[cmd::FIX, GPU_NOT_EXPOSED_FIX_ID],
            rc,
            &fix_stdout,
            &fix_stderr
        )
    );
    assert!(
        fix_stdout.contains("--device=/dev/dxg"),
        "the fix the advice names must print how to pass the device in:\n{fix_stdout}"
    );
}

// ── Stale repo advice on a simulated Ubuntu host ───────────────────

#[given("an Ubuntu 24.04 machine with two stale ROCm repo files")]
async fn ubuntu_with_stale_repos(world: &mut E2eWorld) {
    let host = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(host.join("etc/apt/sources.list.d"))
        .expect("failed to create planted apt directory");
    std::fs::write(
        host.join("etc/os-release"),
        "ID=ubuntu\nVERSION_ID=\"24.04\"\nVERSION_CODENAME=noble\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n",
    )
    .expect("failed to write planted os-release");
    for name in ["amdgpu.list", "rocm.list"] {
        std::fs::write(
            host.join("etc/apt/sources.list.d").join(name),
            "# planted\n",
        )
        .expect("failed to plant a repo file");
    }
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[when("the user diagnoses that machine with a stale repo symptom")]
async fn user_diagnoses_stale_repo_symptom(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            "stale repo conflict",
            "--top",
            "20",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the stale repo cause names both planted repo files and the driver reinstall command")]
async fn assert_stale_repo_advice(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let cause: Vec<&str> = output
        .lines()
        .skip_while(|line| !line.contains("(fix-7-stale-repos)"))
        .take_while(|line| !line.trim().is_empty())
        .collect();
    let text = cause.join("\n");
    assert!(
        !text.is_empty(),
        "no stale repo cause was reported:\n{output}"
    );
    // The logical paths a user would move, not the scenario's temp host root.
    for file in ["amdgpu.list", "rocm.list"] {
        assert!(
            text.contains(&format!("/etc/apt/sources.list.d/{file}")),
            "{file} must be named by its real path:\n{text}"
        );
    }
    assert!(
        text.contains("rocm install driver --dkms --yes"),
        "Ubuntu 24.04 has a driver plan, so the advice must name it:\n{text}"
    );
}

#[then("the advised driver reinstall command accepts the flags it is advised with")]
async fn assert_advised_driver_command_exists(world: &mut E2eWorld) {
    let (stdout, _stderr, rc) =
        crate::run_rocm(world, &[cmd::INSTALL, cmd::install::DRIVER, "--help"]);
    assert_eq!(rc, 0, "`rocm install driver --help` must exist:\n{stdout}");
    for flag in ["--dkms", "--yes"] {
        assert!(
            stdout.contains(flag),
            "{flag} is advised but not accepted:\n{stdout}"
        );
    }
}

// ── The render-group cause on a simulated device ───────────────────

/// The groups the simulated host's group database has.
const SIMULATED_HOST_GROUPS: &[&str] = &["render", "video"];

/// Plants a `/dev/kfd` under the scenario's host root, and stand-ins ahead of
/// the real tools on `PATH`: `stat` answers every node with `mode` and the
/// group `owner`; `id` puts [`RENDER_GROUP_USER`] in the `users` group only and
/// says it is not root; `getent group` knows [`SIMULATED_HOST_GROUPS`] and
/// exits 2 for any other group, as `getent` does; `sudo` and `usermod` record
/// their arguments in [`render_group_helper_log`] and fail, so nothing could
/// change even if a step ran one.
fn plant_simulated_kfd_host(world: &mut E2eWorld, mode: &str, owner: &str) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("dev")).expect("failed to create the planted /dev");
    std::fs::write(host.join("dev/kfd"), b"").expect("failed to plant /dev/kfd");
    let bin = root.join("kfd-host-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    let log = render_group_helper_log(world);
    let log = log.to_str().expect("the scenario root is UTF-8");
    assert!(
        !log.contains('\''),
        "the helper log path is single-quoted in the stand-in script: {log}"
    );
    let known = SIMULATED_HOST_GROUPS.join(" ");
    let scripts = [
        ("stat", format!("#!/bin/sh\necho '{mode}|root|{owner}'\n")),
        (
            "id",
            "#!/bin/sh\ncase \"$1\" in -u) echo 1000 ;; *) echo users ;; esac\n".to_owned(),
        ),
        (
            "getent",
            format!(
                "#!/bin/sh\nshift\nrc=0\nfor g in \"$@\"; do\n  case ' {known} ' in\n    *\" $g \"*) echo \"$g:x:1000:\" ;;\n    *) rc=2 ;;\n  esac\ndone\nexit $rc\n"
            ),
        ),
        (
            "sudo",
            format!("#!/bin/sh\necho \"sudo $*\" >> '{log}'\nexit 1\n"),
        ),
        (
            "usermod",
            format!("#!/bin/sh\necho \"usermod $*\" >> '{log}'\nexit 1\n"),
        ),
    ];
    for (name, body) in scripts {
        rocm_core::fake_executable::write_fake_executable(&bin.join(name), body)
            .unwrap_or_else(|e| panic!("failed to write fake {name}: {e}"));
    }
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
    world.command_env.push(("USER", RENDER_GROUP_USER.into()));
    world
        .command_env
        .push(("LOGNAME", RENDER_GROUP_USER.into()));
}

#[given(
    "a machine whose GPU compute device every user can read and write, with the user in no GPU group"
)]
async fn machine_with_a_writable_kfd(world: &mut E2eWorld) {
    plant_simulated_kfd_host(world, "crw-rw-rw-", "render");
}

#[given("a machine whose GPU compute device belongs to the video group, which the user is not in")]
async fn machine_with_a_video_owned_kfd(world: &mut E2eWorld) {
    plant_simulated_kfd_host(world, "crw-rw----", "video");
}

#[when("the user asks the CLI to diagnose the machine, in machine-readable form")]
async fn user_diagnoses_simulated_machine_json(world: &mut E2eWorld) {
    // Each run consumes the scenario's environment, and both have to see the
    // simulated machine: the inspection is what the Then step checks the
    // premise against.
    let env = world.save_scenario_env();
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--json", "--top", "20"]);
    world.restore_scenario_env(env);
    let (examined, _, _) = crate::run_rocm_with_scenario_env(world, &[cmd::EXAMINE, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_outputs = Some(vec![examined]);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user compares the diagnosis with a preview of the fix it names")]
async fn user_compares_diagnosis_with_fix_preview(world: &mut E2eWorld) {
    // Each run consumes the scenario's environment; both are about the
    // simulated machine.
    let env = world.save_scenario_env();
    let (diagnosis, _, _) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--top", "20"]);
    world.restore_scenario_env(env);
    let (preview, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::FIX, COMMAND_FAILURE_FIX_ID, "--dry-run"]);
    world.cli_outputs = Some(vec![diagnosis, preview]);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("adding the user to a GPU group is not offered as a cause")]
async fn assert_render_group_not_offered(world: &mut E2eWorld) {
    // The premise, from the CLI's own inspection: the device is writable and
    // the user is in no GPU group, which is the state that used to raise it.
    let examined = world
        .cli_outputs
        .as_ref()
        .and_then(|outputs| outputs.first())
        .expect("no inspection output");
    let examined: serde_json::Value = serde_json::from_str(examined)
        .unwrap_or_else(|e| panic!("`rocm examine --json` is not JSON ({e}):\n{examined}"));
    assert_eq!(
        examined["kfd"]["user_can_write"],
        serde_json::Value::Bool(true),
        "the premise: the inspection must see the planted device as writable:\n{examined:#}"
    );
    assert_eq!(
        examined["in_render_group"],
        serde_json::Value::Bool(false),
        "the premise: the user must be in no GPU group:\n{examined:#}"
    );
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let report: serde_json::Value = serde_json::from_str(output)
        .unwrap_or_else(|e| panic!("`rocm diagnose --json` is not JSON ({e}):\n{output}"));
    let ids: Vec<&str> = report["matched"]
        .as_array()
        .expect("the report lists its matches")
        .iter()
        .filter_map(|d| d["id"].as_str())
        .collect();
    assert!(
        !ids.contains(&COMMAND_FAILURE_FIX_ID),
        "a writable device was still diagnosed as a group-membership problem: {ids:?}"
    );
}

#[then("both propose adding the user to the device's own group, once, in the same command")]
async fn assert_diagnosis_and_fix_propose_the_same_groups(world: &mut E2eWorld) {
    let [diagnosis, preview] = world
        .cli_outputs
        .as_deref()
        .expect("no diagnosis and preview output")
    else {
        panic!("expected the diagnosis and the preview");
    };
    let block = cause_block(diagnosis, COMMAND_FAILURE_FIX_ID);
    assert!(
        !block.is_empty(),
        "the render-group cause was not diagnosed on a device the user cannot open:\n{diagnosis}"
    );
    let proposed: Vec<&str> = block
        .iter()
        .filter_map(|line| line.trim_start().strip_prefix("$ "))
        .filter(|line| line.contains("usermod"))
        .collect();
    let will_run: Vec<&str> = preview
        .lines()
        .filter_map(|line| line.strip_prefix("Will run: "))
        .collect();
    // The device's own group, named once: `video`, not `video,video`, and not
    // the `render,video` the fix used to hard-code.
    assert_eq!(
        proposed,
        ["sudo usermod -a -G video \"$USER\""],
        "the diagnosis's command:\n{}",
        block.join("\n")
    );
    assert_eq!(
        will_run,
        [format!("sudo usermod -a -G video {RENDER_GROUP_USER}")],
        "the preview's command (exit {:?}, stderr {:?}):\n{preview}",
        world.cli_rc,
        world.cli_stderr
    );
    assert!(
        !render_group_helper_log(world).exists(),
        "a preview ran a helper: {:?}",
        std::fs::read_to_string(render_group_helper_log(world))
    );
}

// ── The verify line `rocm diagnose` prints on Linux ────────────────

/// The reported cause block for `fix_id`: the `#N (id)` header line and
/// everything under it up to the blank line that ends it.
fn cause_block<'a>(output: &'a str, fix_id: &str) -> Vec<&'a str> {
    let marker = format!("({fix_id})");
    output
        .lines()
        .skip_while(|line| !line.contains(&marker))
        .take_while(|line| !line.trim().is_empty())
        .collect()
}

/// The text after `verify after fix:` in the cause block for `fix_id`.
fn diagnose_verify_line(output: &str, fix_id: &str) -> String {
    let block = cause_block(output, fix_id);
    assert!(
        !block.is_empty(),
        "no `{fix_id}` cause was reported:
{output}"
    );
    block
        .iter()
        .find_map(|line| line.trim().strip_prefix("verify after fix:"))
        .unwrap_or_else(|| {
            panic!(
                "`{fix_id}` printed no verify line:
{}",
                block.join(
                    "
"
                )
            )
        })
        .trim()
        .to_owned()
}

#[when("the user diagnoses this machine with a ROCm runtime library load failure")]
async fn user_diagnoses_runtime_library_load_failure(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            "libamdhip64.so.6: cannot open shared object file",
            "--top",
            "20",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the wheel mismatch cause and its plan name the X.Y release, not the major version")]
async fn assert_wheel_mismatch_cause_names_the_release(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    // The symptom alone raises this cause on every OS it is scoped to, whatever
    // the host's own ROCm, so every lane sees the block. Text only: the
    // comparison it describes is held by
    // `the_wheel_mismatch_compares_the_x_y_release_and_says_so` in
    // crates/rocm-core/src/diagnose/host.rs.
    let block = cause_block(output, "fix-8-wheel-rocm");
    assert!(
        !block.is_empty(),
        "no `fix-8-wheel-rocm` cause was reported:\n{output}"
    );
    // Only the title and the plan: they are what describe the comparison, and
    // another line of the block may say "major" about something else.
    let header = block[0];
    assert!(
        header.contains("X.Y release") && !header.contains("major"),
        "the cause's title must name the X.Y release: {header}"
    );
    let plan = block
        .iter()
        .find_map(|line| line.trim().strip_prefix("plan:"))
        .unwrap_or_else(|| panic!("the cause printed no plan:\n{}", block.join("\n")));
    assert!(
        plan.contains("X.Y release") && !plan.contains("major"),
        "the plan must name the X.Y release: {plan}"
    );
}

#[given("a Linux machine whose shell has a GPU override set")]
async fn linux_machine_with_a_gpu_override(world: &mut E2eWorld) {
    // `rocm diagnose` reads the override from the environment it examines,
    // which is the CLI child's, so setting it there is the whole setup.
    world
        .command_env
        .push(("HSA_OVERRIDE_GFX_VERSION", "11.0.0".into()));
}

#[when("the user diagnoses that machine with a page fault symptom")]
async fn user_diagnoses_page_fault_symptom(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[cmd::DIAGNOSE, "--symptom", "page fault", "--top", "20"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then(
    "the override cause prints a verify line that reads the override and checks torch with python3"
)]
async fn assert_diagnose_override_verify_uses_python3(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let verify = diagnose_verify_line(output, "fix-2-unset-override");
    // A stock Ubuntu has `python3` and no `python`, so a printed line that runs
    // `python` fails there after a correct fix. Text only: the line is run by
    // `the_override_fix_verify_runs_where_only_python3_exists` in rocm-core
    // (Unix hosts), and this machine may have no torch.
    assert_eq!(
        verify,
        "echo \"${HSA_OVERRIDE_GFX_VERSION:-OK_UNSET}\"; python3 -c \"import torch; print(torch.cuda.is_available())\"",
        "the printed verify line changed"
    );
    assert!(
        !verify.split_whitespace().any(|word| word == "python"),
        "the verify line must not run bare `python`: {verify}"
    );
}

#[given("a simulated Linux machine with ROCm missing from PATH")]
async fn simulated_linux_machine_without_rocm_on_path(world: &mut E2eWorld) {
    // Planted host root, as in diagnose-40/42, so the runner's own ROCm state
    // is not what is described. The symptom below is what makes the cause fire.
    let host = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(host.join("etc")).expect("failed to create planted etc");
    std::fs::write(
        host.join("etc/os-release"),
        "ID=ubuntu
VERSION_ID=\"24.04\"
VERSION_CODENAME=noble
PRETTY_NAME=\"Ubuntu 24.04 LTS\"
",
    )
    .expect("failed to write planted os-release");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[when("the user diagnoses that machine with a rocminfo not found symptom")]
async fn user_diagnoses_rocminfo_not_found(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            "rocminfo: command not found",
            "--top",
            "20",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The ROCm install diagnose-118 plants under [`NON_ASCII_FOLDER`].
fn non_ascii_rocm_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join(NON_ASCII_FOLDER)
        .join("rocm")
}

#[given("the ROCm install it names is in a folder with a non-ASCII name")]
async fn rocm_install_in_a_non_ascii_folder(world: &mut E2eWorld) {
    // An install root as discovery recognises one, named by ROCM_PATH, which
    // outranks any install the runner has. Its `bin` is not on PATH.
    let root = non_ascii_rocm_root(world);
    std::fs::create_dir_all(root.join(".info")).expect("failed to create the ROCm root");
    std::fs::write(root.join(".info/version"), "7.14.0\n")
        .expect("failed to write the ROCm version");
    world.command_env.push(("ROCM_PATH", root.into_os_string()));
}

#[when("the user diagnoses that machine with a rocminfo not found symptom, as text and as JSON")]
async fn user_diagnoses_rocminfo_not_found_text_and_json(world: &mut E2eWorld) {
    let env = world.save_scenario_env();
    let args = [
        cmd::DIAGNOSE,
        "--symptom",
        "rocminfo: command not found",
        "--top",
        "20",
    ];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
    // The same command with `--json`, as the report's note says to run.
    world.restore_scenario_env(env);
    let mut json_args = args.to_vec();
    json_args.push("--json");
    let (json, json_stderr, json_rc) = crate::run_rocm_with_scenario_env(world, &json_args);
    assert_eq!(json_rc, 0, "{json_stderr}");
    world.cli_other_output = Some(json);
}

#[then(
    "the PATH cause prints its commands naming that folder escaped and commented out, and prints only ASCII"
)]
async fn assert_path_cause_commands_commented_out(world: &mut E2eWorld) {
    assert_printed_ascii(world);
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let block = cause_block(output, "fix-6-path").join("\n");
    let escaped_bin = non_ascii_rocm_root(world)
        .join("bin")
        .display()
        .to_string()
        .replace(NON_ASCII_FOLDER, NON_ASCII_FOLDER_ESCAPED);
    assert!(
        block.contains(&format!("     $ # export PATH=\"{escaped_bin}:$PATH\"\n"))
            && block.contains(&format!("     $ {ESCAPED_COMMAND_NOTE}")),
        "the export line must be commented out, with the note under the commands:\n{block}"
    );
    assert!(
        !block
            .lines()
            .any(|line| line.contains(NON_ASCII_FOLDER_ESCAPED)
                && line
                    .trim_start()
                    .strip_prefix("$ ")
                    .is_some_and(|rest| !rest.starts_with('#'))),
        "no runnable line may name the escaped folder:\n{block}"
    );
}

#[then("the JSON from the same diagnosis holds those commands with the folder's real name")]
async fn assert_path_cause_json_holds_the_real_commands(world: &mut E2eWorld) {
    let json = world
        .cli_other_output
        .as_ref()
        .expect("no diagnose --json output");
    let report: serde_json::Value = serde_json::from_str(json).expect("--json is JSON");
    let fix = &report["matched"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|d| d["id"] == "fix-6-path")
        .unwrap_or_else(|| panic!("no fix-6-path in --json:\n{json}"))["fix"];
    assert!(json.is_ascii(), "--json must be ASCII on the wire:\n{json}");
    let bin = non_ascii_rocm_root(world).join("bin").display().to_string();
    let export = format!("export PATH=\"{bin}:$PATH\"");
    let commands: Vec<&str> = fix["commands"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .collect();
    // The export line itself, and the line that saves it to the shell's rc.
    assert_eq!(commands.first(), Some(&export.as_str()), "{fix}");
    assert!(
        commands
            .iter()
            .any(|c| c.starts_with("echo ") && c.contains(&export)),
        "{fix}"
    );
}

#[then("the PATH cause prints a verify line that shows the GPU with rocminfo alone")]
async fn assert_diagnose_path_verify_is_rocminfo_alone(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let verify = diagnose_verify_line(output, "fix-6-path");
    // `hipcc` is the compiler a runtime-only install does not have, so a line
    // that chains it fails there with PATH fixed. Text only: running `rocminfo`
    // needs ROCm on the lane.
    assert_eq!(
        verify, "rocminfo | head -n 5",
        "the printed verify line changed"
    );
    assert!(
        !verify.contains("hipcc"),
        "the verify line must not need hipcc: {verify}"
    );
}

// ── Windows display driver advice ──────────────────────────────────

#[when("the user diagnoses this machine in machine-readable form, with no symptom")]
async fn user_diagnoses_without_symptom(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &[cmd::DIAGNOSE, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The reported cause block for `info-20-gpu-no-rocm-support`: the `#N (id)`
/// header line and everything under it up to the blank line that ends it.
fn unsupported_gpu_cause(output: &str) -> Vec<&str> {
    output
        .lines()
        .skip_while(|line| !line.contains("(info-20-gpu-no-rocm-support)"))
        .take_while(|line| !line.trim().is_empty())
        .collect()
}

#[then("the diagnosis names the architecture and says Vulkan still works")]
async fn assert_unsupported_gpu_named(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm diagnose` always exits 0");
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let cause = unsupported_gpu_cause(output);
    assert!(
        !cause.is_empty(),
        "the planted gfx90c host must be told why ROCm will not work on it:\n{output}"
    );
    let text = cause.join("\n");
    assert!(
        text.contains("gfx90c"),
        "naming the architecture is the acceptance criterion; a bare \"unsupported\" \
         leaves the user unable to check it:\n{text}"
    );
    assert!(
        text.contains("Vulkan"),
        "and the usable path has to be named, or the report reads as \"this machine \
         cannot do inference\":\n{text}"
    );
}

#[then("that cause offers no fix to apply, and says so")]
async fn assert_unsupported_gpu_has_no_fix(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let text = unsupported_gpu_cause(output).join("\n");
    assert!(
        text.contains("no reliable fix"),
        "the flags line has to say there is nothing to apply, or `apply with:` below it \
         reads as a repair:\n{text}"
    );
    // The `apply with:` line is still printed, and still works: the id is a
    // DIAGNOSE-ONLY catalog entry, so `rocm fix` answers for it by naming the
    // problem and changing nothing. Dropping the line for this one id would
    // have made README and `--help` false for it.
    assert!(
        text.contains("apply with: rocm fix info-20-gpu-no-rocm-support"),
        "every cause carries the command that acts on it, this one included:\n{text}"
    );
    // Run against the SAME simulated host the diagnosis was made on, not the
    // runner's own machine. `run_rocm_with_scenario_env` in the When step
    // consumes `world.command_env` by design, so the host root is re-applied
    // here explicitly rather than by reaching into a drained field.
    //
    // This is not cosmetic. `rocm fix` gates on `fix::current_os`, which
    // resolves WSL by probing `/dev/dxg` and `/proc/version` *through* the host
    // root. On a WSL2 runner -- which `@requires-os:linux` selects, because WSL2
    // reports an `os_family` of `linux` -- the unrooted command is read as os
    // `wsl`, which this entry deliberately does not apply on, and it exits 3 for
    // a reason that has nothing to do with the behaviour under test.
    let host_root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    let (fix_stdout, _, rc) = crate::run_rocm_with_env(
        world,
        &[cmd::FIX, "info-20-gpu-no-rocm-support", "--yes"],
        &[(
            "ROCM_CLI_TEST_HOST_ROOT",
            host_root.to_string_lossy().as_ref(),
        )],
    );
    assert_eq!(
        rc, 0,
        "the id the report told the user to run must be one `rocm fix` accepts:\n{fix_stdout}"
    );
    // Exit 0 alone is also what a PRINT-ONLY routing produces, and that one
    // hands the user commands to run. What the report promised is that there is
    // nothing to apply, so the promise is what gets asserted -- AGENTS.md §3.
    assert!(
        fix_stdout.contains("no reliable fix, so this command changes nothing"),
        "a DIAGNOSE-ONLY id has to say it changed nothing; exit 0 on its own would \
         equally describe a print-only fix handing over steps to carry out:\n{fix_stdout}"
    );
    assert!(
        !fix_stdout.contains("Copy the commands above"),
        "and it must not route through the print-only path, which asks for steps to be \
         run that this entry does not have:\n{fix_stdout}"
    );
}

#[then("no cause tells this user to install the HIP SDK")]
async fn assert_no_hip_sdk_advice(world: &mut E2eWorld) {
    // DELIBERATELY WEAKER THAN ITS NAME SUGGESTS, and a reader should know
    // which half of the change it covers.
    //
    // `check_13_hip_sdk_missing` opens with `if e.os_family != "windows" {
    // return zero(..) }`, which predates this change. On a Linux lane that
    // early return alone makes this assertion hold, so it would still pass with
    // `check_20` deleted. What it is worth is the general form: a guard that
    // nothing *else* ever starts proposing an SDK install on a Vulkan-only
    // host, and that the Windows gate above is not removed without a
    // replacement. It is not proof of the Windows regression.
    //
    // That regression has no end-to-end coverage, and cannot have any today.
    // The host-simulation seam (`rocm_core::hardware_root`, via
    // `ROCM_CLI_TEST_HOST_ROOT`) re-roots Linux sysfs/procfs/device paths only;
    // the Windows GPU probe shells out to `Win32_VideoController` and has no
    // seam, so a Windows-shaped gfx90c host cannot be planted at all. The
    // Windows lane that runs per PR is restricted to `@lifecycle` scenarios by
    // `E2E_ONLY_LIFECYCLE=1`, and the self-hosted Windows lanes run on real
    // Strix Halo (gfx1151, supported), where `check_20` correctly stays silent.
    // The stated substitute is the unit test
    // `fix_13_does_not_fire_on_a_lemonade_vulkan_host_with_no_hip_evidence` in
    // `rocm-core::diagnose`, which drives the whole `diagnose()` pipeline on
    // the ticket's exact Windows/gfx90c host shape. The gate on a supported
    // Windows GPU (the Strix Halo shape of ROCMAI-830) does run end to end, as
    // `diagnose-48` on the Windows GPU lane.
    let output = world.cli_output.as_ref().expect("no diagnose output");
    assert!(
        !output.contains("fix-13-hip-sdk-missing"),
        "a host whose only engine is Vulkan has nothing to gain from a HIP SDK:\n{output}"
    );
}

#[then(
    "the diagnosis offers the old display driver advice only when the inspection reports an old driver"
)]
async fn assert_old_driver_advice_follows_the_inspection(world: &mut E2eWorld) {
    const FIX_ID: &str = "fix-22-display-driver-old";
    let diagnosis: serde_json::Value =
        serde_json::from_str(world.cli_output.as_ref().expect("no diagnosis"))
            .expect("`diagnose --json` did not emit valid JSON");
    let (examine_json, _, _) = crate::run_rocm(world, &[cmd::EXAMINE, "--json"]);
    let examine: serde_json::Value =
        serde_json::from_str(&examine_json).expect("`examine --json` did not emit valid JSON");
    // Required, as `examine-29` requires it: a CLI without the driver record
    // must fail here, not read as "no old driver".
    let record = super::examine_steps::windows_driver_record(&examine).unwrap_or_else(|| {
        panic!("the machine-readable inspection carries no Windows driver record:\n{examine:#}")
    });
    let old =
        record.get("age").and_then(serde_json::Value::as_str) == Some("predates_first_hip_sdk");
    let row = diagnosis["matched"]
        .as_array()
        .expect("matched is a list")
        .iter()
        .find(|entry| entry["id"] == FIX_ID);
    assert_eq!(
        row.is_some(),
        old,
        "advice present: {}, driver old: {old}\n{diagnosis:#}",
        row.is_some()
    );
    // Advice, never an established cause.
    if let Some(row) = row {
        let score = row["score"]
            .as_i64()
            .unwrap_or_else(|| panic!("the advice row has no numeric score:\n{row:#}"));
        let threshold = diagnosis["min_score_for_match"]
            .as_i64()
            .unwrap_or_else(|| panic!("the diagnosis has no numeric threshold:\n{diagnosis:#}"));
        assert!(score < threshold, "{row:#}");
    }
}

#[then(
    "the diagnosis lists the HIP SDK cause only when the inspection finds something that needs it"
)]
async fn assert_hip_sdk_advice_follows_the_inspection(world: &mut E2eWorld) {
    const FIX_ID: &str = "fix-13-hip-sdk-missing";
    let diagnosis: serde_json::Value =
        serde_json::from_str(world.cli_output.as_ref().expect("no diagnosis"))
            .expect("`diagnose --json` did not emit valid JSON");
    let (examine_json, _, _) = crate::run_rocm(world, &[cmd::EXAMINE, "--json"]);
    let examine: serde_json::Value =
        serde_json::from_str(&examine_json).expect("`examine --json` did not emit valid JSON");
    let field = |name: &str| {
        examine
            .get(name)
            .unwrap_or_else(|| panic!("the inspection carries no `{name}`:\n{examine:#}"))
    };
    let text = |name: &str| field(name).as_str().unwrap_or_default().to_owned();
    // Something on this host that calls into the system HIP SDK, read from the
    // inspection the same way `check_13_hip_sdk_missing` reads it with no
    // symptom: a managed runtime's HIP build brings its own HIP runtime, and
    // Lemonade's bundled llama.cpp is not on PATH as a HIP build.
    // `framework_loads_system_rocm` in rocm-core's `diagnose/scoring.rs` also
    // excludes a torch whose loaded HIP library sits in a Python environment's
    // packages, by the same `hip_library_is_in_python_packages`.
    let has_amd_gpu = field("has_amd_gpu").as_bool() == Some(true);
    let framework = text("framework");
    let ambient_hip_torch = framework == "pytorch"
        && text("framework_rocm_version").starts_with("hip=")
        && text("framework_source") != "managed-runtime"
        && !rocm_core::hip_library_is_in_python_packages(&text("framework_hip_library"));
    let hip_llama_cpp = framework == "llama-cpp" && text("framework_rocm_version") == "GGML_HIP=ON";
    let ambient_hip_torch = has_amd_gpu && ambient_hip_torch;
    let hip_llama_cpp = has_amd_gpu && hip_llama_cpp;
    let needs_hip = ambient_hip_torch || hip_llama_cpp;
    let sdk_unusable =
        text("hip_sdk_path").is_empty() || field("hipinfo_present").as_bool() != Some(true);
    // ROCMAI-837 considers the ambient-torch +25 listing beside a healthy SDK
    // wrong. This oracle copies that rule on purpose, so whoever changes the
    // +25 bonus in `check_13_hip_sdk_missing` must update this copy too.
    // Mirrors the scoring in `check_13_hip_sdk_missing`, not only its
    // headline: inside the `needs_hip` gate an unusable SDK scores 35 or 30,
    // and an ambient HIP-built torch adds a further 25 that does not look at
    // the SDK at all. `run_all_checks` keeps any score above zero in
    // `matched`, so a host with ambient HIP torch and a healthy SDK still
    // lists the entry (weakly, 25).
    let expected = needs_hip && (sdk_unusable || ambient_hip_torch);
    let present = diagnosis["matched"]
        .as_array()
        .expect("matched is a list")
        .iter()
        .any(|entry| entry["id"] == FIX_ID);
    assert_eq!(
        present,
        expected,
        "{FIX_ID} present: {present}; inspection: framework {framework:?} (source {:?}, \
         rocm {:?}), HIP SDK {:?}, hipInfo {}\n{diagnosis:#}",
        text("framework_source"),
        text("framework_rocm_version"),
        text("hip_sdk_path"),
        field("hipinfo_present"),
    );
}

const TINY_GGUF_LAYERS: u64 = 2;
const TINY_GGUF_KV_HEADS: u64 = 1;
const TINY_GGUF_HEAD_WIDTH: u64 = 64;
const TINY_GGUF_WEIGHT_BYTES: u64 = 1024 * 1024;
const TINY_GGUF_REQUESTED_CONTEXT: u64 = 2048;

/// A minimal, valid GGUF v3 file: the metadata an estimate reads, one tensor
/// record, and a zeroed weight region of [`TINY_GGUF_WEIGHT_BYTES`].
fn tiny_gguf_bytes() -> Vec<u8> {
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    fn entry_u32(out: &mut Vec<u8>, key: &str, value: u32) {
        string(out, key);
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    let mut metadata = Vec::new();
    string(&mut metadata, "general.architecture");
    metadata.extend_from_slice(&8_u32.to_le_bytes());
    string(&mut metadata, "e2e");
    entry_u32(&mut metadata, "e2e.block_count", TINY_GGUF_LAYERS as u32);
    entry_u32(&mut metadata, "e2e.embedding_length", 128);
    entry_u32(&mut metadata, "e2e.feed_forward_length", 256);
    entry_u32(&mut metadata, "e2e.attention.head_count", 2);
    entry_u32(
        &mut metadata,
        "e2e.attention.head_count_kv",
        TINY_GGUF_KV_HEADS as u32,
    );
    entry_u32(&mut metadata, "e2e.context_length", 8192);

    let mut tensor = Vec::new();
    string(&mut tensor, "w");
    tensor.extend_from_slice(&1_u32.to_le_bytes());
    tensor.extend_from_slice(&1024_u64.to_le_bytes());
    tensor.extend_from_slice(&0_u32.to_le_bytes());
    tensor.extend_from_slice(&0_u64.to_le_bytes());

    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3_u32.to_le_bytes());
    file.extend_from_slice(&1_u64.to_le_bytes());
    file.extend_from_slice(&7_u64.to_le_bytes());
    file.extend_from_slice(&metadata);
    file.extend_from_slice(&tensor);
    // Tensor data starts at the next multiple of the default 32-byte alignment.
    file.resize(file.len().div_ceil(32) * 32, 0);
    file.resize(file.len() + TINY_GGUF_WEIGHT_BYTES as usize, 0);
    file
}

#[given("a user asking about a small GGUF file on this machine")]
async fn user_asks_about_a_small_gguf(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    let path = root.join("tiny-e2e-model.gguf");
    std::fs::write(&path, tiny_gguf_bytes()).expect("write the GGUF fixture");
    world.model_name = Some(path.to_string_lossy().into_owned());
}

#[when(
    "the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in machine-readable form"
)]
async fn user_asks_whether_a_gguf_would_run_json(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model named");
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--model",
            &model,
            "--context-size",
            "2048",
            "--kv-cache-type",
            "q8_0",
            "--json",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when(
    "the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in human-readable form"
)]
async fn user_asks_whether_a_gguf_would_run_text(world: &mut E2eWorld) {
    let model = world.model_name.clone().expect("no model named");
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--model",
            &model,
            "--context-size",
            "2048",
            "--kv-cache-type",
            "q8_0",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn estimate_section(model: &serde_json::Value) -> &serde_json::Value {
    model
        .get("estimate")
        .filter(|value| value.is_object())
        .unwrap_or_else(|| panic!("the model section carries no estimate: {model:#}"))
}

#[then("the answer is an estimate under its own outcome, and the verdict stays undetermined")]
async fn assert_gguf_answer_is_an_estimate(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    assert_eq!(
        model_verdict(&model),
        "undetermined",
        "an estimate from a header is not a recipe's verdict: {model:#}"
    );
    assert_eq!(
        model_field(&model, "undetermined_reason").as_str(),
        Some("model_not_curated"),
        "{model:#}"
    );
    let estimate = estimate_section(&model);
    assert_eq!(estimate["context_size"], TINY_GGUF_REQUESTED_CONTEXT);
    assert_eq!(estimate["context_size_defaulted"], false);
    assert_eq!(estimate["kv_cache_type"], "q8_0");
    assert_eq!(estimate["architecture"], "e2e");
    assert_eq!(estimate["layers"], TINY_GGUF_LAYERS);
}

#[then("the estimate sizes the file's weights and its KV cache at that context")]
async fn assert_gguf_estimate_sizes_weights_and_cache(world: &mut E2eWorld) {
    let model = model_section(world);
    let estimate = estimate_section(&model);
    let gib = f64::from(1024 * 1024 * 1024_u32);
    let weights = estimate["weights_gib"]
        .as_f64()
        .unwrap_or_else(|| panic!("no weights figure: {estimate:#}"));
    assert!(
        (weights - TINY_GGUF_WEIGHT_BYTES as f64 / gib).abs() < 1e-9,
        "the weights are the file's size after its header: {estimate:#}"
    );
    // layers x kv heads x (key + value width) x tokens x 34/32 bytes (q8_0).
    let kv_bytes = (TINY_GGUF_LAYERS * TINY_GGUF_KV_HEADS * 2 * TINY_GGUF_HEAD_WIDTH) as f64
        * TINY_GGUF_REQUESTED_CONTEXT as f64
        * 34.0
        / 32.0;
    let kv = estimate["kv_cache_gib"]
        .as_f64()
        .unwrap_or_else(|| panic!("no KV cache figure: {estimate:#}"));
    assert!(
        (kv - kv_bytes / gib).abs() < 1e-9,
        "expected {} GiB of KV cache: {estimate:#}",
        kv_bytes / gib
    );
}

#[then(
    "a machine that measured its GPU is told whether the estimate fits, and one that could not is told why"
)]
async fn assert_gguf_estimate_compares_only_a_measured_gpu(world: &mut E2eWorld) {
    let model = model_section(world);
    let estimate = estimate_section(&model);
    let outcome = estimate["outcome"].as_str().unwrap_or_default();
    if estimate["available_gib"].is_number() {
        // The outcome the reported figures imply: the verdict is decided on the
        // parts as shown (each rounded up to a whole MiB) against the card's
        // memory, so the same arithmetic over the JSON says which answer is
        // owed on this lane, and a predicate turned the wrong way fails here.
        const MIB: f64 = 1024.0 * 1024.0;
        let shown_mib: f64 = [
            "weights_bytes",
            "kv_cache_bytes",
            "compute_buffer_bytes",
            "runtime_reserve_bytes",
        ]
        .iter()
        .map(|field| {
            let bytes = estimate[field]
                .as_u64()
                .unwrap_or_else(|| panic!("no {field}: {estimate:#}"));
            (bytes as f64 / MIB).ceil()
        })
        .sum();
        let available_mib = estimate["available_gib"].as_f64().unwrap_or_default() * 1024.0;
        let expected = if shown_mib <= available_mib {
            "fits"
        } else {
            "does_not_fit"
        };
        assert_eq!(
            outcome, expected,
            "{shown_mib} MiB needed against {available_mib} MiB: {estimate:#}"
        );
        if outcome == "fits" {
            assert!(
                estimate["max_context"].as_u64().unwrap_or(0) >= TINY_GGUF_REQUESTED_CONTEXT,
                "fits at 2048 tokens but reports a smaller ceiling: {estimate:#}"
            );
        }
    } else {
        assert_eq!(outcome, "cannot_estimate", "{estimate:#}");
        let reason = estimate["cannot_estimate_reason"]
            .as_str()
            .unwrap_or_default();
        assert!(
            matches!(
                reason,
                "no_gpu" | "accelerator_memory_unknown" | "unified_memory_unreadable"
            ),
            "no memory was measured, so the reason must say so: {estimate:#}"
        );
        assert!(
            estimate["total_gib"].is_number(),
            "what the file needs is still worth reporting: {estimate:#}"
        );
    }
}

#[then(
    "the report is labelled an estimate, or undetermined with the figures, and is never ready or blocked"
)]
async fn assert_gguf_text_report_is_labelled(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let output = world.cli_output.clone().expect("no diagnose output");
    let model = world.model_name.clone().expect("no model named");
    let header = output
        .lines()
        .find(|line| line.starts_with(&format!("rocm diagnose --model {model}: ")))
        .unwrap_or_else(|| panic!("no model header in:\n{output}"));
    for verdict in ["READY", "BLOCKED", "DEGRADED"] {
        assert!(
            !header.ends_with(verdict) && !header.contains(&format!(": {verdict}")),
            "an estimate was reported with the verdict word {verdict}: {header}"
        );
    }
    // Which label is owed depends on whether this host's memory was compared,
    // and the report says which: a compared estimate names the pool it was
    // compared with, and names it differently for a card with dedicated VRAM
    // and for an integrated GPU that allocates from shared system memory
    // (`evidence_lines` in `gguf_fit.rs`). A compared estimate must be labelled
    // ESTIMATED with the outcome its own figures imply, and one that was not,
    // UNDETERMINED -- so the label is checked on whichever lane runs this, not
    // only accepted. A GPU-less hosted runner takes the second branch; a lane
    // that measures dedicated VRAM (an Instinct lane of the shared GPU queue) or a shared
    // pool (the Linux Strix Halo lanes, and the planted APU of diagnose-87 on any
    // Linux lane, which only ever reaches the "fits" label) takes the first.
    //
    // The line is printed whenever a figure was measured, so it stands for "the
    // estimate was compared" only for a model the estimator can size. The
    // fixture is a dense one; an estimate that is `CannotEstimate` despite a
    // measured figure would be labelled UNDETERMINED and fail the label owed
    // below, which is the right failure for this fixture. The openings are the
    // ones `evidence_lines` is built from.
    let offered_marker = [DEDICATED_VRAM_OPENING, SHARED_POOL_OPENING]
        .into_iter()
        .find(|marker| output.contains(marker));
    if let Some(offered_marker) = offered_marker {
        // The label owed follows from the two figures the report prints: the
        // total it needs ("= about N MiB") and the pool's ("has M MiB").
        let number_after = |marker: &str| -> u64 {
            let at = output
                .find(marker)
                .unwrap_or_else(|| panic!("no `{marker}` in:\n{output}"))
                + marker.len();
            output[at..]
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .and_then(|digits| digits.parse().ok())
                .unwrap_or_else(|| panic!("no figure after `{marker}` in:\n{output}"))
        };
        let needed = number_after("= about ");
        let offered = number_after(offered_marker);
        let label = if needed <= offered {
            ": ESTIMATED: fits at 2048 tokens"
        } else {
            ": ESTIMATED: does not fit at 2048 tokens"
        };
        assert!(
            header.contains(label),
            "{needed} MiB needed against {offered} MiB, so `{label}` is owed: {header}"
        );
    } else {
        assert!(
            header.ends_with(": UNDETERMINED"),
            "nothing was compared, so the answer is undetermined: {header}"
        );
    }
    assert!(
        output.contains("KV cache (q8_0)"),
        "the figures the estimate rests on were not shown:\n{output}"
    );
}

/// Start a stand-in Hugging Face endpoint on a loopback port and point the CLI at
/// it. It counts every connection. A repository listing request
/// (`/api/models/...`) is answered with `listing` when one is given; a file
/// request (`.../resolve/main/...`) is answered, when `serve_files` is set, with
/// the bytes of [`tiny_gguf_bytes`] over the range asked for, padded with zeros
/// past the end of the fixture so a file the listing declared larger reads as
/// that size; every other request, and a listing when none is given, gets an
/// empty 404. It stops when the World lets go of its handle, so a scenario
/// leaves no thread behind.
fn start_stand_in_hub(world: &mut E2eWorld, listing: Option<String>, serve_files: bool) {
    use std::io::{Read as _, Write as _};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind the stand-in hub");
    listener
        .set_nonblocking(true)
        .expect("make the stand-in hub non-blocking");
    let port = listener.local_addr().expect("hub address").port();
    let requests = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&requests);
    let fixture = serve_files.then(tiny_gguf_bytes);
    std::thread::spawn(move || {
        while Arc::strong_count(&seen) > 1 {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    seen.fetch_add(1, Ordering::SeqCst);
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                    // The request line and its headers are all that is needed,
                    // and they arrive before any body.
                    let mut buf = [0_u8; 2048];
                    let read = stream.read(&mut buf).unwrap_or(0);
                    let request = String::from_utf8_lossy(&buf[..read]);
                    let path = request.split_whitespace().nth(1).unwrap_or("");
                    let is_listing = path.starts_with("/api/models/");
                    let range = request.lines().find_map(|line| {
                        line.strip_prefix("Range: bytes=")
                            .or_else(|| line.strip_prefix("range: bytes="))
                            .and_then(|value| value.trim().split_once('-'))
                            .and_then(|(start, end)| {
                                Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
                            })
                    });
                    if let (Some(bytes), Some((start, end))) = (fixture.as_ref(), range)
                        && path.contains("/resolve/main/")
                    {
                        let body: Vec<u8> = (start..=end)
                            .map(|at| bytes.get(at).copied().unwrap_or(0))
                            .collect();
                        let _ = write!(
                            stream,
                            // `*` for the total: the fixture is served for
                            // every file the listing declares, at whatever size
                            // it declared, so the server does not know it.
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/*\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(&body);
                        continue;
                    }
                    let response = match listing.as_deref() {
                        Some(body) if is_listing => format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        ),
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_owned(),
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        }
    });
    world.hub_requests = Some(requests);
    world
        .command_env
        .push(("HF_ENDPOINT", format!("http://127.0.0.1:{port}").into()));
}

#[given("a Hugging Face endpoint that records every request made to it")]
async fn a_hub_endpoint_that_counts_requests(world: &mut E2eWorld) {
    start_stand_in_hub(world, None, false);
}

/// A repository holding one model and its multimodal projector, as llama.cpp
/// vision models ship. Sizes are given so no `HEAD` request is needed.
const MODEL_AND_PROJECTOR_LISTING: &str = r#"{"siblings":[{"rfilename":"e2e-model-Q4_K_M.gguf","size":1048576},{"rfilename":"mmproj-e2e-model-f16.gguf","size":1048576}]}"#;

#[given("a Hugging Face repository that holds a model and its multimodal projector")]
async fn a_hub_repository_with_a_model_and_a_projector(world: &mut E2eWorld) {
    start_stand_in_hub(world, Some(MODEL_AND_PROJECTOR_LISTING.to_owned()), false);
}

#[when("the user asks the CLI whether the projector file would run, naming it exactly")]
async fn user_asks_about_the_projector_file(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--model",
            "e2e-owner/e2e-repo:mmproj-e2e-model-f16.gguf",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI says the file is a multimodal projector and names the model file instead")]
async fn assert_the_cli_named_the_projector_and_the_model(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let output = world.cli_output.clone().unwrap_or_default();
    assert!(
        output.contains(
            "`mmproj-e2e-model-f16.gguf` is a multimodal projector (mmproj), not a language model"
        ),
        "{output}"
    );
    assert!(output.contains("e2e-model-Q4_K_M.gguf"), "{output}");
    assert!(!output.contains("no GGUF file matching"), "{output}");
    // Nothing points the user back at the file it refused.
    assert!(
        !output.contains("rocm serve e2e-owner/e2e-repo:mmproj"),
        "the refused projector was offered as a serve command:\n{output}"
    );
    // The one model in the repository is offered by its exact name.
    assert!(
        output.contains(
            "verify after fix: rocm diagnose --model e2e-owner/e2e-repo:e2e-model-Q4_K_M.gguf"
        ),
        "{output}"
    );
    assert!(!output.contains("header could not be read"), "{output}");
}

#[then("the endpoint was asked only for the repository's file list")]
async fn assert_only_the_listing_was_requested(world: &mut E2eWorld) {
    let seen = world
        .hub_requests
        .as_ref()
        .expect("no stand-in hub")
        .load(std::sync::atomic::Ordering::SeqCst);
    // One listing request; the projector was refused before any header read.
    assert_eq!(seen, 1, "the hub was asked {seen} time(s)");
}

const HUB_MODEL_REF: &str = "e2e-owner/e2e-repo:Q4_K_M";

async fn run_hub_model_question(world: &mut E2eWorld, report: bool) {
    // The environment the Given recorded is consumed by one run; keep it for the next.
    let env = world.save_scenario_env();
    let mut args = vec![cmd::DIAGNOSE, "--model", HUB_MODEL_REF, "--json"];
    if report {
        args.insert(1, "--report");
    }
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    world.restore_scenario_env(env);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user asks the CLI to prepare a problem report that names a model on that endpoint")]
async fn user_prepares_a_report_naming_a_hub_model(world: &mut E2eWorld) {
    run_hub_model_question(world, true).await;
}

#[when("the user asks the CLI the same model question without preparing a report")]
async fn user_asks_the_hub_model_question_without_a_report(world: &mut E2eWorld) {
    run_hub_model_question(world, false).await;
}

#[then("no request reached the endpoint")]
async fn assert_no_request_reached_the_hub(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    // A moment for a request that was sent to be counted before the check.
    std::thread::sleep(std::time::Duration::from_millis(300));
    let seen = world
        .hub_requests
        .as_ref()
        .expect("no stand-in hub")
        .load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(seen, 0, "a prepared report reached the hub {seen} time(s)");
}

#[then("the CLI says the model was ignored rather than assessed")]
async fn assert_the_report_said_it_ignored_the_model(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert!(
        stderr.contains("--model was ignored") && stderr.contains("nothing about the model"),
        "stderr was: {stderr}"
    );
}

#[then("the CLI does not say the model was ignored")]
async fn assert_the_cli_did_not_say_it_ignored_the_model(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert!(!stderr.contains("was ignored"), "stderr was: {stderr}");
}

#[then("the endpoint was asked about the model")]
async fn assert_the_hub_was_asked_about_the_model(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let seen = world
        .hub_requests
        .as_ref()
        .expect("no stand-in hub")
        .load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        seen > 0,
        "the same question without --report never reached the endpoint, so the check above \
         proved nothing"
    );
}

fn run_model_question(world: &mut E2eWorld, args: &[&str]) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn evidence_text(model: &serde_json::Value) -> String {
    model_field(model, "evidence")
        .as_array()
        .map(|lines| {
            lines
                .iter()
                .filter_map(serde_json::Value::as_str)
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

#[when("the user asks the CLI for a context size or a KV cache type without naming a model")]
async fn user_asks_for_context_options_without_a_model(world: &mut E2eWorld) {
    let mut outcomes = Vec::new();
    for option in [["--context-size", "8192"], ["--kv-cache-type", "q8_0"]] {
        let (_, stderr, rc) =
            crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, option[0], option[1]]);
        outcomes.push(format!("{}\t{rc}\t{stderr}", option[0]));
    }
    world.cli_output = Some(outcomes.join("\n\u{0}\n"));
}

#[then("the CLI refuses each as a usage error that names --model")]
async fn assert_context_options_refused_without_a_model(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    let outcomes: Vec<&str> = output.split("\n\u{0}\n").collect();
    assert_eq!(outcomes.len(), 2, "{output}");
    for outcome in outcomes {
        let mut parts = outcome.splitn(3, '\t');
        let (option, rc, stderr) = (
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
        );
        // clap's usage-error exit code.
        assert_eq!(
            rc, "2",
            "{option} was not refused as a usage error: {stderr}"
        );
        assert!(
            stderr.contains("--model"),
            "{option}: the refusal does not name what is missing: {stderr}"
        );
    }
}

#[when(
    "the user asks the CLI whether the smallest curated model would run at 8192 tokens, in machine-readable form"
)]
async fn user_asks_about_a_curated_model_with_a_context_size(world: &mut E2eWorld) {
    run_model_question(
        world,
        &[
            cmd::DIAGNOSE,
            "--model",
            SMALLEST_MODEL_REF,
            "--context-size",
            "8192",
            "--json",
        ],
    );
}

#[then(
    "the answer says the context options do not apply to a curated recipe, and carries no estimate"
)]
async fn assert_curated_model_says_context_options_do_not_apply(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let evidence = evidence_text(&model);
    assert!(
        evidence.contains("do not apply to a curated recipe"),
        "the option was accepted and nothing said it was not applied: {model:#}"
    );
    assert!(
        model.get("estimate").is_none_or(serde_json::Value::is_null),
        "a curated model was estimated from a header it has none of: {model:#}"
    );
}

fn missing_gguf_path(world: &E2eWorld) -> String {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("no-such-model.gguf")
        .to_string_lossy()
        .into_owned()
}

#[when(
    "the user asks the CLI whether a GGUF file that does not exist would run, in machine-readable form"
)]
async fn user_asks_about_a_missing_gguf(world: &mut E2eWorld) {
    let path = missing_gguf_path(world);
    assert!(
        !std::path::Path::new(&path).exists(),
        "{path} must not exist"
    );
    run_model_question(world, &[cmd::DIAGNOSE, "--model", &path, "--json"]);
}

#[then("the answer says the file could not be opened and offers no upstream route")]
async fn assert_missing_gguf_could_not_be_opened(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let path = missing_gguf_path(world);
    let evidence = evidence_text(&model);
    assert!(
        evidence.contains(&format!("could not open {path}")),
        "the answer does not say which file could not be opened: {model:#}"
    );
    assert_eq!(
        estimate_section(&model)["cannot_estimate_reason"],
        "header_unreadable",
        "{model:#}"
    );
    assert!(
        model.get("route").is_none_or(serde_json::Value::is_null),
        "a path that does not exist was routed to the upstream tracker: {model:#}"
    );
}

#[then("the plan is to ask again about that path")]
async fn assert_missing_gguf_plan_is_to_check_the_path(world: &mut E2eWorld) {
    let model = model_section(world);
    let path = missing_gguf_path(world);
    let fix = model_field(&model, "fix");
    // The command names the path as given, quoted when the platform's shell
    // would split or expand it (the scenario's temp directory decides which).
    let verify = fix["verify"].as_str().unwrap_or("");
    let bare = format!("rocm diagnose --model {path}");
    let quoted = format!("rocm diagnose --model '{path}'");
    // Either form asks again with `rocm diagnose`; serving a file that is not
    // there would only repeat the error.
    assert!(verify == bare || verify == quoted, "{model:#}");
}

#[when(
    "the user asks the CLI about a repository with no quantization at 8192 tokens, in machine-readable form"
)]
async fn user_asks_about_a_bare_repository_with_a_context_size(world: &mut E2eWorld) {
    run_model_question(
        world,
        &[
            cmd::DIAGNOSE,
            "--model",
            UNCURATED_MODEL_REF,
            "--context-size",
            "8192",
            "--json",
        ],
    );
}

/// The three quantizations the repository fixtures publish, and the size the
/// listing declares for each. The fixture GGUF is about a megabyte, so a
/// declared size is the window one header read fetches.
///
/// Declared **largest first, deliberately**, so that the order the hub serves
/// and the order the answer must print disagree. Against a fixture already in
/// size order, a scenario asserting "smallest first" passes whether or not
/// anything sorts.
const REPOSITORY_QUANTIZATIONS: [(&str, u64); 3] = [
    ("e2e-model-Q8_0.gguf", 1_600_000),
    ("e2e-model-Q2_K.gguf", 1_200_000),
    ("e2e-model-Q4_K_M.gguf", 1_400_000),
];

/// A repository listing of `(file, size)` pairs, as the hub returns it.
fn repository_listing(files: &[(&str, u64)]) -> String {
    let siblings: Vec<String> = files
        .iter()
        .map(|(name, size)| format!(r#"{{"rfilename":"{name}","size":{size}}}"#))
        .collect();
    format!(r#"{{"siblings":[{}]}}"#, siblings.join(","))
}

/// The per-quantization rows of the answer, in the order the CLI put them.
fn quantization_rows(model: &serde_json::Value) -> Vec<serde_json::Value> {
    model_field(model, "quantizations")
        .get("quantizations")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("the answer carries no per-quantization rows: {model:#}"))
        .clone()
}

fn row_label(row: &serde_json::Value) -> String {
    row.get("quantization")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| row["file"].as_str().unwrap_or_default())
        .to_owned()
}

/// How long the request count is given to reach the figure expected of it.
/// Generous, because it is only ever waited out when the count is wrong: a run
/// that makes the right requests leaves this loop as soon as the last of them
/// is counted.
const HUB_COUNT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// How long the count then has to stay there. A request the CLI should not have
/// made is already on the listener's backlog by the time it exits, so this is a
/// margin for the accept loop to get to it, not a wait for anything to happen.
const HUB_COUNT_SETTLE: std::time::Duration = std::time::Duration::from_millis(300);

/// Assert the stand-in hub accepted exactly `expected` connections, and no more.
///
/// The CLI has exited by the time a `Then` step runs, so every request it made
/// has been sent; the stand-in hub's accept loop may still be a moment behind
/// in counting them. Polled rather than slept on: a fixed pause is a guess at
/// how slow the runner is, and a loaded runner that needed a moment longer
/// failed the assertion with a count that was merely not in yet. This waits
/// only as long as the count is still short, up to [`HUB_COUNT_TIMEOUT`], and
/// says so plainly when it never gets there.
///
/// Reaching the figure is not enough on its own -- a count on its way past the
/// figure passes through it -- so the count also has to hold still for
/// [`HUB_COUNT_SETTLE`] afterwards. `why` says what the figure means, and is
/// printed whichever way the check fails.
fn assert_hub_connections(world: &E2eWorld, expected: usize, why: &str) {
    let counter = world.hub_requests.as_ref().expect("no stand-in hub");
    let seen = || counter.load(std::sync::atomic::Ordering::SeqCst);
    let deadline = std::time::Instant::now() + HUB_COUNT_TIMEOUT;
    while seen() < expected && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        seen(),
        expected,
        "the stand-in hub was asked {} time(s) within {HUB_COUNT_TIMEOUT:?}, not {expected}: \
         {why}",
        seen()
    );
    std::thread::sleep(HUB_COUNT_SETTLE);
    assert_eq!(
        seen(),
        expected,
        "the stand-in hub was asked again after it had been asked {expected} time(s): {why}"
    );
}

#[given("a Hugging Face repository publishing three quantizations and a multimodal projector")]
async fn a_hub_repository_with_three_quantizations(world: &mut E2eWorld) {
    let mut files: Vec<(&str, u64)> = REPOSITORY_QUANTIZATIONS.to_vec();
    files.push(("mmproj-e2e-model-f16.gguf", 1_100_000));
    start_stand_in_hub(world, Some(repository_listing(&files)), true);
}

#[given("a Hugging Face repository publishing fifteen quantizations")]
async fn a_hub_repository_with_fifteen_quantizations(world: &mut E2eWorld) {
    let names: Vec<String> = (0..REPOSITORY_QUANTIZATION_COUNT)
        .map(|index| format!("e2e-model-Q{index:02}_K.gguf"))
        .collect();
    let files: Vec<(&str, u64)> = names
        .iter()
        .enumerate()
        .map(|(index, name)| (name.as_str(), 1_200_000 + index as u64 * 1000))
        .collect();
    start_stand_in_hub(world, Some(repository_listing(&files)), true);
}

/// More than the CLI reads in one command, so the cap is exercised.
const REPOSITORY_QUANTIZATION_COUNT: usize = 15;

#[given("a Hugging Face repository that holds only a multimodal projector")]
async fn a_hub_repository_with_only_a_projector(world: &mut E2eWorld) {
    start_stand_in_hub(
        world,
        Some(repository_listing(&[(
            "mmproj-e2e-model-f16.gguf",
            1_100_000,
        )])),
        true,
    );
}

/// A repository with nothing a GGUF reader would look at: the files an
/// ordinary Hugging Face model repository carries.
///
/// `serve_files` is `false` because nothing here may be fetched, and a hub that
/// cannot serve a file body is the strongest way to say so -- if the CLI ever
/// did ask for one, the scenario fails rather than quietly passing on a
/// connection count the assertion also checks.
#[given("a Hugging Face repository that publishes no GGUF file at all")]
async fn a_hub_repository_with_no_gguf_file(world: &mut E2eWorld) {
    start_stand_in_hub(
        world,
        Some(repository_listing(&[
            ("README.md", 4_096),
            ("config.json", 1_024),
            ("tokenizer.json", 2_200_000),
            ("model.safetensors", 4_000_000_000),
        ])),
        false,
    );
}

#[when("the user asks the CLI whether that repository would run, in machine-readable form")]
async fn user_asks_about_a_bare_repository(world: &mut E2eWorld) {
    run_model_question(
        world,
        &[cmd::DIAGNOSE, "--model", UNCURATED_MODEL_REF, "--json"],
    );
}

#[when("the user asks the CLI whether that repository would run, and reads the report")]
async fn user_asks_about_a_bare_repository_and_reads_it(world: &mut E2eWorld) {
    run_model_question(world, &[cmd::DIAGNOSE, "--model", UNCURATED_MODEL_REF]);
}

/// A machine whose GPU memory is a figure, so a repository answer compares
/// rather than only reporting what each quantization needs.
///
/// The discrete card [`machine_with_a_discrete_card_and_an_aperture`] plants,
/// named here for the only thing this scenario asks of it. Without a planted
/// GPU the hosted runner measures nothing, every row of the table is "not
/// compared", and the heading and the plan this scenario is about are never
/// reached.
#[given("a machine whose only GPU is a discrete card with memory of its own")]
async fn machine_with_a_discrete_card_that_measures(world: &mut E2eWorld) {
    plant_single_gpu_with_memory(
        world,
        GFX1100_TARGET_VERSION,
        Some(8 * 1024 * 1024 * 1024),
        Some(APERTURE_BYTES),
    );
}

/// A single integrated GPU whose shared pool is readable, so the repository
/// answer compares against a pool rather than against dedicated VRAM.
///
/// The same gfx1151 host diagnose-81 plants, with its aperture readable for the
/// reason that scenario needs it: an APU whose pool cannot be read reaches
/// "not compared" instead, and the disclosure this scenario is about is never
/// rendered. One card only -- a second AMD card sends the examination down the
/// ordinal-ambiguity guard and the pool is withheld.
#[given("a machine whose only GPU is integrated and shares system memory")]
async fn machine_with_an_integrated_gpu_that_measures(world: &mut E2eWorld) {
    plant_single_gpu_with_memory(
        world,
        GFX1151_TARGET_VERSION,
        Some(CARVE_OUT_BYTES),
        Some(APERTURE_BYTES),
    );
}

#[then(
    "the repository answer says the pool is shared with the operating system, not dedicated VRAM"
)]
async fn assert_the_repository_answer_discloses_the_shared_pool(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let output = world.cli_output.clone().unwrap_or_default();
    // The premise: a row actually reached a verdict. Without one the answer is
    // "not compared", there is no figure to disclose, and the assertions below
    // would be checking the wrong branch.
    assert!(
        output.contains("fits: about") || output.contains("does not fit: about"),
        "premise: a quantization has to have been compared with the pool:\n{output}"
    );
    assert!(
        output.contains("integrated GPU"),
        "the figure behind those verdicts has to be named as an integrated GPU's:\n{output}"
    );
    assert!(
        output.contains("shares with the operating system"),
        "and has to be disclosed as shared with the OS, as the single-file answer \
         discloses it:\n{output}"
    );
    assert!(
        !output.contains("dedicated VRAM"),
        "an APU's pool is the one thing this answer must not call it:\n{output}"
    );
}

#[then("the heading counts the quantizations that were compared, not every row of the table")]
async fn assert_the_heading_counts_what_was_compared(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let output = world.cli_output.clone().unwrap_or_default();
    let heading = output
        .lines()
        .find(|line| line.starts_with(&format!("rocm diagnose --model {UNCURATED_MODEL_REF}: ")))
        .unwrap_or_else(|| panic!("no model header in:\n{output}"))
        .to_owned();
    // The premise the assertion rests on: the repository publishes more
    // quantizations than one command reads, so a heading counting rows and a
    // heading counting comparisons cannot both say the same number. Asserted
    // as the rows actually printed, not as the fixture's own constant.
    let rows = output
        .lines()
        .filter(|line| line.starts_with("     Q") && line.contains("_K"))
        .count();
    assert_eq!(
        rows, REPOSITORY_QUANTIZATION_COUNT,
        "every quantization has to get a row, read or not:\n{output}"
    );
    assert!(
        heading.ends_with(&format!(
            "ESTIMATED: {MAX_PROBED_QUANTIZATIONS} of {MAX_PROBED_QUANTIZATIONS} quantizations \
             fit at 4096 tokens (calibrated on one MI300X, not a tested minimum)"
        )),
        "the denominator has to be what was compared, not the {rows} rows listed: {heading}"
    );
}

#[then("the plan offers the largest quantization it read that fits, and says that is what it is")]
async fn assert_the_plan_narrows_to_what_was_read(world: &mut E2eWorld) {
    let output = world.cli_output.clone().unwrap_or_default();
    // The largest the cap let it read, which is not the largest the repository
    // publishes -- which is exactly why the wording may not promise a maximum.
    let largest_read = format!("Q{:02}_K", MAX_PROBED_QUANTIZATIONS - 1);
    // The model answer's own plan, not the diagnosis's: the causes ranked above
    // it carry `plan:` lines of their own, and the first one in the report
    // belongs to whichever cause ranked first on this host.
    let (_, model_report) = output
        .split_once(&format!("rocm diagnose --model {UNCURATED_MODEL_REF}: "))
        .unwrap_or_else(|| panic!("no model header in:\n{output}"));
    let plan = model_report
        .lines()
        .find(|line| line.starts_with("   plan: "))
        .unwrap_or_else(|| panic!("no plan under the model answer in:\n{output}"))
        .to_owned();
    assert!(
        plan.contains(&format!(
            "{largest_read} is the largest of those read that fits"
        )),
        "a plan over a repository with unread rows may not claim a maximum over them: {plan}"
    );
    assert!(
        output.contains(&format!(
            "   verify after fix: rocm diagnose --model {UNCURATED_MODEL_REF}:{largest_read}"
        )),
        "the plan has to name the command that produces the breakdown:\n{output}"
    );
}

#[then(
    "every quantization is answered in its own right, smallest first, and the projector is not among them"
)]
async fn assert_every_quantization_is_answered(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let rows = quantization_rows(&model);
    let files: Vec<String> = rows
        .iter()
        .map(|row| row["file"].as_str().unwrap_or_default().to_owned())
        .collect();
    // Sorted here rather than taken in declaration order: the fixture is
    // declared largest first on purpose, so this is what makes the assertion
    // name an order the hub did not serve.
    let mut by_size = REPOSITORY_QUANTIZATIONS;
    by_size.sort_by_key(|(_, size)| *size);
    let expected: Vec<String> = by_size.iter().map(|(name, _)| (*name).to_owned()).collect();
    assert_eq!(
        files, expected,
        "smallest first, projector excluded: {model:#}"
    );
    assert_eq!(
        rows.iter().map(row_label).collect::<Vec<String>>(),
        ["Q2_K", "Q4_K_M", "Q8_0"],
        "each row is named by its own quantization: {model:#}"
    );
    // Each row is sized from its own file's declared length. Deliberately a
    // weaker claim than "a header was read per file": the hub serves the same
    // fixture for every range request, so all three headers are identical and
    // each row's weights are its own listed size less that one shared data
    // offset -- three different figures would come out even if one header had
    // been fetched and reused. The request count asserted by
    // `assert_the_hub_was_asked_once_per_quantization` is what proves the
    // per-file read; this proves the sizes behind it were not shared.
    let weights: Vec<u64> = rows
        .iter()
        .map(|row| {
            row["weights_bytes"]
                .as_u64()
                .unwrap_or_else(|| panic!("a row carries no weights: {row:#}"))
        })
        .collect();
    assert!(
        weights[0] < weights[1] && weights[1] < weights[2],
        "every quantization was sized from one shared header: {weights:?}"
    );
}

#[then("the endpoint was asked for the file list and one header per quantization")]
async fn assert_the_hub_was_asked_once_per_quantization(world: &mut E2eWorld) {
    assert_hub_connections(
        world,
        1 + REPOSITORY_QUANTIZATIONS.len(),
        "one listing request and one header read per quantization, and nothing for the projector",
    );
}

#[then("the quantizations past the cap are reported as not estimated, with the reason")]
async fn assert_the_quantizations_past_the_cap_say_why(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let rows = quantization_rows(&model);
    assert_eq!(
        rows.len(),
        REPOSITORY_QUANTIZATION_COUNT,
        "every quantization gets a row, read or not: {model:#}"
    );
    let unread: Vec<&serde_json::Value> = rows
        .iter()
        .filter(|row| row["answer"] == "not_estimated")
        .collect();
    assert_eq!(
        unread.len(),
        REPOSITORY_QUANTIZATION_COUNT - MAX_PROBED_QUANTIZATIONS,
        "{model:#}"
    );
    for row in unread {
        assert_eq!(row["reason"], "too_many_quantizations", "{row:#}");
        assert!(
            row["detail"]
                .as_str()
                .is_some_and(|detail| detail.contains("ask about this one by name")),
            "a row that was not read has to say what to do about it: {row:#}"
        );
    }
    let evidence = evidence_text(&model);
    assert!(
        evidence.contains("not read because this command stopped first, for the reason on its row"),
        "an incomplete answer must not read as a complete one: {model:#}"
    );
    // These rows are past the cap, so the remedy genuinely works on them and
    // has to be offered. The same sentence is withheld from a row the hub
    // refused, where naming it repeats the refusal -- asserted apart from this
    // one in `gguf_repo_fit.rs`, which can plant that outcome directly.
    assert!(
        evidence.contains("reads and sizes it on its own"),
        "a row the cap skipped is sized by naming it, and must be told so: {model:#}"
    );
}

#[then("the endpoint was asked for no more headers than the cap allows")]
async fn assert_the_hub_was_asked_no_more_than_the_cap(world: &mut E2eWorld) {
    assert_hub_connections(
        world,
        1 + MAX_PROBED_QUANTIZATIONS,
        "the cap has to stop the requests, not only the wording",
    );
}

#[then("the CLI says the repository holds no language model, and no header was read")]
async fn assert_a_projector_only_repository_has_nothing_to_size(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let evidence = evidence_text(&model);
    assert!(
        evidence.contains(&format!(
            "every GGUF file in `{UNCURATED_MODEL_REF}` is a multimodal projector (mmproj), not \
             a language model, so there is nothing to size"
        )),
        "{model:#}"
    );
    assert!(
        quantization_rows(&model).is_empty(),
        "a projector was offered as a quantization: {model:#}"
    );
    assert_hub_connections(
        world,
        1,
        "only the file list may be asked for when there is no language model to size",
    );
}

#[then("the CLI says the repository holds no GGUF file, and no header was read")]
async fn assert_a_repository_with_no_gguf_has_nothing_to_size(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    let evidence = evidence_text(&model);
    assert!(
        evidence.contains(&format!(
            "`{UNCURATED_MODEL_REF}` holds no GGUF file, so there is nothing to size"
        )),
        "{model:#}"
    );
    // The sibling branch's sentence, asserted absent: the two arms differ by
    // one predicate, and a report that named projectors here would send the
    // reader looking for a language-model build of files that are not GGUF at
    // all.
    assert!(
        !evidence.contains("multimodal projector (mmproj)"),
        "there is no projector in this repository, so it may not be named: {model:#}"
    );
    assert!(
        quantization_rows(&model).is_empty(),
        "a non-GGUF file was offered as a quantization: {model:#}"
    );
    assert_hub_connections(
        world,
        1,
        "only the file list may be asked for when the repository holds no GGUF",
    );
}

#[then("every quantization was sized at 8192 tokens")]
async fn assert_every_quantization_was_sized_at_the_context_asked_for(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let model = model_section(world);
    assert_eq!(
        model_field(&model, "quantizations")["context_size"],
        8192,
        "{model:#}"
    );
    let rows = quantization_rows(&model);
    assert_eq!(rows.len(), REPOSITORY_QUANTIZATIONS.len(), "{model:#}");
    for row in &rows {
        assert_eq!(
            row["context_size"], 8192,
            "a row was sized for another context: {row:#}"
        );
    }
    assert!(
        model.get("estimate").is_none_or(serde_json::Value::is_null),
        "a repository was estimated as if it were one file: {model:#}"
    );
}

#[when("the user asks the CLI about a quantization the repository does not hold")]
async fn user_asks_about_a_missing_quantization(world: &mut E2eWorld) {
    run_model_question(
        world,
        &[cmd::DIAGNOSE, "--model", "e2e-owner/e2e-repo:Q8_0"],
    );
}

#[then("the CLI says nothing matches and lists the model and the projector, marked as a projector")]
async fn assert_missing_quantization_lists_every_gguf(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "{:?}", world.cli_stderr);
    let output = world.cli_output.clone().unwrap_or_default();
    assert!(
        output.contains(
            "no GGUF file matching `Q8_0` in the repository (it has: e2e-model-Q4_K_M.gguf, \
             mmproj-e2e-model-f16.gguf (multimodal projector))"
        ),
        "{output}"
    );
}

// ── The CLI version a problem report names ─────────────────────────

#[given("a simulated Linux machine whose only GPU is a released one")]
async fn simulated_machine_with_a_released_gpu(world: &mut E2eWorld) {
    // Planted as in diagnose-40, but with gfx_target_version 110000 (gfx1100),
    // which is on the compatibility matrix, so `--report` prepares a report on
    // every Linux lane instead of refusing on the runner's own hardware.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("etc")).expect("failed to create planted etc");
    std::fs::write(
        host.join("etc/os-release"),
        "ID=ubuntu\nVERSION_ID=\"24.04\"\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n",
    )
    .expect("failed to write planted os-release");
    let node = host.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 96\ngfx_target_version 110000\n",
    )
    .expect("failed to write planted KFD node properties");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
    // An empty PCI bus, so a runner's real card cannot join the planted one.
    let bin = root.join("released-gpu-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    rocm_core::fake_executable::write_fake_executable(&bin.join("lspci"), "#!/bin/sh\nexit 0\n")
        .expect("failed to write the fake lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[when("the user asks the CLI what that machine's report would carry in machine-readable form")]
async fn user_asks_for_the_simulated_machines_report(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--report", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the report names the CLI version that `rocm version` leads with")]
async fn report_names_the_rocm_version_leading_version(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(0), "{out}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|err| {
        panic!("the planted released GPU did not produce a JSON report ({err}):\n{out}\n{stderr}")
    });
    let reported = report["cli_version"]
        .as_str()
        .unwrap_or_else(|| panic!("the report has no cli_version:\n{report:#}"));

    let (version_out, version_err, version_rc) = crate::run_rocm(world, &[cmd::VERSION]);
    assert_eq!(version_rc, 0, "{version_out}\n{version_err}");
    let first_line = version_out.lines().next().unwrap_or_default().trim();
    let (leading, reference) = first_line
        .strip_prefix("rocm-cli ")
        .and_then(|rest| rest.split_once(" ("))
        .and_then(|(version, rest)| {
            rest.split_once(", commit ")
                .and_then(|(labelled_ref, _hash)| labelled_ref.split_once(' '))
                .map(|(_kind, reference)| (version, reference))
        })
        .unwrap_or_else(|| {
            panic!("expected 'rocm-cli <version> (<kind> <ref>, commit <hash>)': {first_line}")
        });
    assert_eq!(
        reported, leading,
        "the report's cli_version is not the version `rocm version` leads with \
         ({first_line}):\n{report:#}"
    );
    // Agreement alone would also hold if both surfaces regressed to the same
    // wrong value (the frozen workspace version, say), so the version is also
    // checked against the one the ref calls for, worked out independently.
    assert_ne!(
        reference, "unknown",
        "version ref did not resolve: {first_line}"
    );
    assert_eq!(
        reported,
        super::examine_steps::expected_leading_version(reference),
        "the report's cli_version does not follow from the ref ({first_line})"
    );
}

// ── The architecture remedy names the GPU's own target (diagnose-100) ──

#[given(
    "a simulated Linux machine whose only GPU is a Strix Halo, with no PyTorch the CLI can import"
)]
async fn simulated_machine_with_a_strix_halo(world: &mut E2eWorld) {
    // A KFD node as diagnose-58 plants one, with gfx_target_version 110501
    // (gfx1151), and no os-release.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    let node = host.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 80\ngfx_target_version 110501\n",
    )
    .expect("failed to write planted KFD node properties");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
    // An empty PCI bus, so a runner's real card cannot join the planted one;
    // a Python with no torch, so a runner's own torch cannot decide whether
    // the planted target counts as missing; and llama.cpp binaries that answer
    // nothing, so a runner's own llama.cpp is not taken for the framework.
    let bin = root.join("strix-halo-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    rocm_core::fake_executable::write_fake_executable(&bin.join("lspci"), "#!/bin/sh\nexit 0\n")
        .expect("failed to write the fake lspci");
    for silent in ["python", "python3", "llama-cli", "llama-server", "main"] {
        rocm_core::fake_executable::write_fake_executable(&bin.join(silent), "#!/bin/sh\nexit 1\n")
            .unwrap_or_else(|e| panic!("failed to write the fake {silent}: {e}"));
    }
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[given(
    "a simulated Linux machine whose only GPU is a Strix Halo, with a managed runtime whose PyTorch lacks it"
)]
async fn simulated_strix_halo_with_a_managed_runtime(world: &mut E2eWorld) {
    plant_strix_halo_managed_runtime(world).await;
    // A registered runtime makes the CLI check for its update at start-up,
    // which would reach the network. This scenario is about the diagnosis, and
    // diagnose-138 is the one about that check.
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1".into()));
}

#[given(
    "a simulated Linux machine whose only GPU is a Strix Halo, with a managed runtime and no Python it can use"
)]
async fn simulated_strix_halo_with_a_managed_runtime_and_no_usable_python(world: &mut E2eWorld) {
    plant_strix_halo_managed_runtime(world).await;
    // The registered runtime makes the CLI check for its update at start-up,
    // and that check looks for a Python on PATH. Only the stand-ins that exit
    // at once are left there, so a runner's own Python cannot be the one the
    // check finds, and with no managed Python to fall back on the check ends
    // there, without reaching the network. The check runs at most every 12
    // hours and keeps its record in the cache, which a CI runner may share
    // between scenarios; this one gets a cache of its own, so the check is due
    // and its record is this scenario's to read.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    world.command_env.retain(|(key, _)| *key != "PATH");
    world
        .command_env
        .push(("PATH", root.join("strix-halo-bin").into_os_string()));
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP", "1".into()));
    world.command_env.push((
        "ROCM_CLI_CACHE_DIR",
        startup_check_cache_dir(&root).into_os_string(),
    ));
}

/// The cache folder diagnose-138 gives the CLI, so that no record of an earlier
/// startup update check is in it.
fn startup_check_cache_dir(root: &std::path::Path) -> std::path::PathBuf {
    root.join("startup-check-cache")
}

#[when("the user diagnoses this machine in machine-readable form with the startup update check on")]
async fn user_diagnoses_with_the_startup_update_check_on(world: &mut E2eWorld) {
    // Through the scenario env, which `run_rocm` ignores: the PATH, the managed
    // Python setting and the cache folder planted above are what make the
    // check say it found no Python.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the startup update check ran and found no Python it could use")]
async fn startup_update_check_found_no_python(world: &mut E2eWorld) {
    // Without this the scenario could pass over a run in which the check never
    // started, which proves nothing about what the check prints.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let record = startup_check_cache_dir(&root)
        .join("therock")
        .join("startup-update-check.json");
    let text = std::fs::read_to_string(&record).unwrap_or_else(|error| {
        panic!(
            "the startup update check left no record at {}: {error}",
            record.display()
        )
    });
    let record: serde_json::Value =
        serde_json::from_str(&text).expect("the check's record is JSON");
    assert_eq!(
        record["status"], "error",
        "with no usable Python the check ends in an error record:\n{record:#}"
    );
    // Any resolution or network failure also gives an error record, so name the
    // cause: the lookup for a Python is what must have failed.
    let message = record["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("Python"),
        "the error record should come from the Python lookup:\n{record:#}"
    );
}

async fn plant_strix_halo_managed_runtime(world: &mut E2eWorld) {
    simulated_machine_with_a_strix_halo(world).await;
    // A runtime record as `rocm install sdk` writes one, whose interpreter is a
    // stand-in answering the torch probe with an arch list without gfx1151.
    // `rocm diagnose` reads the active managed runtime's torch first, so this
    // one is the torch judged.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let install_root = root.join("managed-runtime");
    let python = install_root.join("bin").join("python");
    std::fs::create_dir_all(install_root.join("bin")).expect("failed to create the runtime dir");
    let probe = r#"{"ok":true,"version":"2.9.0","hip":"7.1","cuda":null,"arch_list":["gfx1100"],"is_available":true}"#;
    rocm_core::fake_executable::write_fake_executable(
        &python,
        format!("#!/bin/sh\nprintf '%s\\n' '{probe}'\n"),
    )
    .expect("failed to write the runtime's python");
    let key = "therock-e2e-diagnose-runtime";
    let manifest = serde_json::json!({
        "runtime_key": key,
        "runtime_id": key,
        "channel": "release",
        "format": "wheel",
        "family": "gfx110X-all",
        "therock_family": "gfx110X-all",
        "family_source": "e2e",
        "version": "7.14.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/e2e.whl",
        "installed_at_unix_ms": 1u64,
        "python_executable": python,
        // The runtime lookup takes only a TheRock record whose `rocm_sdk`
        // imported (`managed_therock_environment_records`).
        "rocm_sdk": {
            "import_ok": true,
            "root_path": install_root.join("rocm_sdk"),
            "bin_path": install_root.join("bin"),
            "resolved_libraries": [],
        },
    });
    let registry = root.join("data").join("runtimes").join("registry");
    std::fs::create_dir_all(&registry).expect("failed to create the runtime registry");
    std::fs::write(
        registry.join(format!("{key}.json")),
        serde_json::to_string_pretty(&manifest).expect("a manifest serializes"),
    )
    .expect("failed to write the runtime record");
}

#[then("the architecture cause tells the user to install the SDK for that GPU's own target")]
async fn assert_arch_remedy_installs_for_the_planted_target(world: &mut E2eWorld) {
    let fix = arch_cause_fix(world);
    assert_eq!(
        fix_run_lines(&fix),
        ["rocm install sdk --family gfx1151"],
        "the remedy must install for the planted GPU's own target and nothing else:\n{fix:#}"
    );
    assert_eq!(
        fix["verify"], "rocm examine --json",
        "the verify line must read the managed runtime the install makes:\n{fix:#}"
    );
}

#[then("the advised SDK install command accepts the flag it is advised with")]
async fn assert_run_sdk_install_command_exists(world: &mut E2eWorld) {
    let fix = arch_cause_fix(world);
    let line = fix_run_lines(&fix)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no command to check:\n{fix:#}"));
    let mut args: Vec<&str> = line.split_whitespace().skip(1).collect();
    args.push("--help");
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert_eq!(rc, 0, "`{line} --help` must parse:\n{stdout}\n{stderr}");
}

#[when("the user diagnoses that machine with an error saying the GPU code does not match the GPU")]
async fn user_diagnoses_planted_machine_with_isa_error(world: &mut E2eWorld) {
    // A runner's own device mask would decide the remedy, so none is passed.
    let unset: Vec<&str> = DEVICE_MASKS.to_vec();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_unsetting(
        world,
        &[
            cmd::DIAGNOSE,
            "--top",
            "50",
            "--json",
            "--symptom",
            KNOWN_SYMPTOM,
        ],
        &unset,
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The architecture cause's fix in the JSON report of the last run.
fn arch_cause_fix(world: &E2eWorld) -> serde_json::Value {
    let stdout = world.cli_output.as_deref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "diagnose failed:\n{stdout}");
    let report: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("diagnose --json is not JSON ({e}):\n{stdout}"));
    report["matched"]
        .as_array()
        .and_then(|m| m.iter().find(|d| d["id"] == PASTE_FIX_ID))
        .unwrap_or_else(|| panic!("{PASTE_FIX_ID} was not listed:\n{report:#}"))["fix"]
        .clone()
}

/// The command lines of `fix`, comment lines dropped.
fn fix_run_lines(fix: &serde_json::Value) -> Vec<String> {
    fix["commands"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix has no commands array:\n{fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|c| !c.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// The `rocm install sdk` lines `fix` names, as comments, with the comment
/// markers taken off.
fn named_sdk_installs(fix: &serde_json::Value) -> Vec<String> {
    fix["commands"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix has no commands array:\n{fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter_map(|c| c.strip_prefix('#'))
        .map(str::trim)
        .filter(|c| c.starts_with("rocm install sdk "))
        .map(str::to_owned)
        .collect()
}

#[then(
    "the architecture cause names the SDK install for that GPU's own target beside a reinstall of torch"
)]
async fn assert_arch_remedy_names_the_planted_target(world: &mut E2eWorld) {
    let fix = arch_cause_fix(world);
    assert_eq!(
        named_sdk_installs(&fix),
        ["rocm install sdk --family gfx1151"],
        "the remedy must name the install for the planted GPU's own target and no other:\n{fix:#}"
    );
    assert_eq!(
        fix_run_lines(&fix).first().map(String::as_str),
        Some("pip uninstall -y torch torchvision torchaudio"),
        "the reinstall of the torch that failed leads:\n{fix:#}"
    );
}

#[then("the named SDK install command accepts the flag it is named with")]
async fn assert_advised_sdk_install_command_exists(world: &mut E2eWorld) {
    // The named line itself, with `--help` added: clap parses every flag and
    // value before it answers `--help`, so an unknown flag fails here with a
    // usage error instead of passing on help text that merely mentions it.
    let fix = arch_cause_fix(world);
    let line = named_sdk_installs(&fix)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no command to check:\n{fix:#}"));
    let mut args: Vec<&str> = line.split_whitespace().skip(1).collect();
    args.push("--help");
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert_eq!(rc, 0, "`{line} --help` must parse:\n{stdout}\n{stderr}");
}

// ── The architecture cause on an APU plus discrete GPU desktop (diagnose-101 to -105) ──

/// The device masks the HIP runtime reads, as `rocm diagnose` lists them. A
/// GPU runner may carry one, which would decide the answer these scenarios
/// assert, so each run sets or clears every one.
const DEVICE_MASKS: [&str; 3] = rocm_core::DEVICE_VISIBILITY_VARIABLES;

#[given(
    "a simulated desktop with an integrated and a discrete AMD GPU whose PyTorch covers only the discrete one"
)]
async fn simulated_apu_and_dgpu_desktop_with_torch_for_the_dgpu(world: &mut E2eWorld) {
    // The kernel topology lists a gfx1103 at 0000:0c:00.0 and a gfx1100 at
    // 0000:03:00.0, and the `rocminfo` stand-in reports the first as an APU
    // (`Memory Properties: APU`) and the second as discrete, which is how the
    // integrated/discrete verdict reaches each. The `python` stand-in answers
    // the torch probe with an arch list naming gfx1100 alone.
    crate::e2e::examine_steps::plant_native_gpus_and_runtime(
        world,
        &[],
        &[(0x0c00, 110_003), (0x0300, 110_000)],
        "",
        &[
            ("gfx1103", "AMD Radeon 780M", Some(0x0c00), "APU"),
            ("gfx1100", "AMD Radeon RX 7900 XTX", Some(0x0300), ""),
        ],
    );
    let probe = r#"{"ok":true,"version":"2.9.0","hip":"7.1","cuda":null,"arch_list":["gfx1100"],"is_available":true}"#;
    let python = format!("#!/bin/sh\nprintf '%s\\n' '{probe}'\n");
    crate::e2e::examine_steps::put_fake_executables_on_path(
        world,
        &[("python", &python), ("python3", &python)],
    );
}

/// Run `rocm diagnose --json` with no paste, with `mask` set when given and
/// every other device mask cleared.
fn diagnose_planted_desktop(world: &mut E2eWorld, mask: Option<(&'static str, &str)>) {
    if let Some((name, value)) = mask {
        world.command_env.push((name, value.into()));
    }
    let unset: Vec<&str> = DEVICE_MASKS
        .into_iter()
        .filter(|name| mask.is_none_or(|(set, _)| set != *name))
        .collect();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_unsetting(
        world,
        &[cmd::DIAGNOSE, "--top", "50", "--json"],
        &unset,
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user diagnoses that desktop with no GPU hidden from the runtime")]
async fn user_diagnoses_desktop_without_a_mask(world: &mut E2eWorld) {
    diagnose_planted_desktop(world, None);
}

#[when("the user diagnoses that desktop with a device mask set")]
async fn user_diagnoses_desktop_with_a_mask(world: &mut E2eWorld) {
    diagnose_planted_desktop(world, Some(("HIP_VISIBLE_DEVICES", "1")));
}

#[when("the user diagnoses that desktop with rocBLAS's error for the integrated GPU pasted")]
async fn user_diagnoses_desktop_with_a_rocblas_paste(world: &mut E2eWorld) {
    // rocBLAS's own shape: the failure names the integrated GPU's target, and
    // the list of files it has names the discrete GPU's.
    let paste = "rocBLAS error: Cannot read /opt/rocm/lib/rocblas/library/TensileLibrary.dat: \
                 Illegal seek for GPU arch : gfx1103\n\
                 List of available TensileLibrary Files :\n\
                 \"/opt/rocm/lib/rocblas/library/TensileLibrary_lazy_gfx1100.dat\"";
    let unset: Vec<&str> = DEVICE_MASKS.to_vec();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_unsetting(
        world,
        &[cmd::DIAGNOSE, "--top", "50", "--json", "--symptom", paste],
        &unset,
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the paste is credited to the integrated-GPU cause, not the architecture cause")]
async fn assert_paste_goes_to_the_igpu_cause(world: &mut E2eWorld) {
    let matched = matched_causes(world);
    let ids: Vec<&str> = matched.iter().filter_map(|d| d["id"].as_str()).collect();
    assert!(
        !ids.contains(&PASTE_FIX_ID),
        "{PASTE_FIX_ID} took the integrated GPU's error: {ids:?}"
    );
    let cause = matched
        .iter()
        .find(|d| d["id"] == "fix-9-igpu-dgpu")
        .unwrap_or_else(|| panic!("fix-9-igpu-dgpu was not matched: {matched:#?}"));
    assert_eq!(
        cause["symptom_matched"], true,
        "the paste must be credited to the integrated-GPU cause: {cause:#}"
    );
}

#[when("the user diagnoses that desktop with the GPU picked through CUDA_VISIBLE_DEVICES")]
async fn user_diagnoses_desktop_with_a_cuda_mask(world: &mut E2eWorld) {
    diagnose_planted_desktop(world, Some(("CUDA_VISIBLE_DEVICES", "1")));
}

#[then("the integrated-GPU cause does not claim the runtime sees both GPUs")]
async fn assert_igpu_cause_does_not_claim_both_gpus(world: &mut E2eWorld) {
    let matched = matched_causes(world);
    let cause = matched
        .iter()
        .find(|d| d["id"] == "fix-9-igpu-dgpu")
        .unwrap_or_else(|| panic!("fix-9-igpu-dgpu was not matched: {matched:#?}"));
    // The claim itself is absent, and so is its weight: 40 is the pairing
    // alone, 65 the pairing plus the claim.
    let evidence = cause["evidence"].to_string();
    assert!(
        !evidence.contains("sees BOTH GPUs") && cause["score"] == 40,
        "the HIP runtime honours CUDA_VISIBLE_DEVICES, so the integrated GPU may already be hidden: {cause:#}"
    );
}

/// The `matched` causes of the last JSON report.
fn matched_causes(world: &E2eWorld) -> Vec<serde_json::Value> {
    let stdout = world.cli_output.as_deref().expect("no diagnose output");
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose failed:\n{stdout}\n{}",
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    let report: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("diagnose --json is not JSON ({e}):\n{stdout}"));
    report["matched"].as_array().cloned().unwrap_or_default()
}

#[then("the architecture cause is not reported, and the integrated-GPU cause is")]
async fn assert_arch_cause_steps_back_for_the_igpu(world: &mut E2eWorld) {
    let matched = matched_causes(world);
    let ids: Vec<&str> = matched.iter().filter_map(|d| d["id"].as_str()).collect();
    assert!(
        !ids.contains(&PASTE_FIX_ID),
        "{PASTE_FIX_ID} fired although torch covers the discrete GPU: {ids:?}"
    );
    assert!(
        ids.contains(&"fix-9-igpu-dgpu"),
        "the integrated-GPU cause should be reported: {ids:?}"
    );
}

#[then("the architecture cause names the integrated GPU's target and gives no command to run")]
async fn assert_masked_arch_cause_is_comment_only(world: &mut E2eWorld) {
    let matched = matched_causes(world);
    let cause = matched
        .iter()
        .find(|d| d["id"] == PASTE_FIX_ID)
        .unwrap_or_else(|| panic!("{PASTE_FIX_ID} was not matched: {matched:#?}"));
    let evidence = cause["evidence"].to_string();
    assert!(
        evidence.contains(r#"GPU gfx target(s) [\"gfx1103\"] not in"#),
        "the evidence must name the integrated target: {cause:#}"
    );
    let fix = &cause["fix"];
    assert_eq!(
        fix_run_lines(fix),
        Vec::<String>::new(),
        "with a mask set, which GPU torch runs on is not known, so nothing is to be run: {fix:#}"
    );
}

// ── Which causes the pasted error contributed to (diagnose-62/-63/-64, -98/-99) ─

/// The entry an unneeded GPU override in the environment raises. It reads the
/// environment and a page-fault paste, never an ISA error.
const ENV_MISCONFIG_FIX_ID: &str = "fix-2-unset-override";

/// The entry [`KNOWN_SYMPTOM`] scores. Host state alone raises it only where
/// the examined torch lacks one of the GPUs it judges; where torch covers it,
/// `check_1_arch_not_in_wheel` subtracts 30, which every paste these scenarios
/// use outweighs, so the paste is credited with it on every lane but one kind:
/// an APU beside a discrete AMD GPU, no device mask, and a torch covering only
/// the discrete GPU, where the cause steps back for `fix-9-igpu-dgpu` (the unit
/// test `an_isa_error_beside_a_set_aside_igpu_ranks_fix_9_not_fix_1`). No CI
/// lane is known to be one.
const PASTE_FIX_ID: &str = "fix-1-arch";

#[given("a machine with a known misconfiguration in its environment")]
async fn machine_with_env_misconfiguration(world: &mut E2eWorld) {
    // `rocm diagnose` examines its own environment, so setting the override on
    // the CLI child is the whole setup, on every platform the entry covers.
    world
        .command_env
        .push(("HSA_OVERRIDE_GFX_VERSION", "11.0.0".into()));
}

#[given("a pasted error that describes a different failure")]
async fn pasted_error_for_a_different_failure(world: &mut E2eWorld) {
    world.model_name = Some(KNOWN_SYMPTOM.to_owned());
}

#[given("a pasted error saying the GPU's kernel file is invalid")]
async fn pasted_invalid_kernel_file_error(world: &mut E2eWorld) {
    world.model_name = Some("RuntimeError: HIP error: invalid kernel file".to_owned());
}

#[given("a pasted error saying the math library has no kernel file for the GPU")]
async fn pasted_missing_tensile_library_error(world: &mut E2eWorld) {
    world.model_name = Some(
        "rocBLAS error: Cannot read /opt/rocm/lib/rocblas/library/TensileLibrary.dat: \
         No such file or directory for GPU arch : gfx1036"
            .to_owned(),
    );
}

/// Run `rocm diagnose` with `paste` as the symptom, or with no `--symptom` at
/// all when it is `None`.
fn run_diagnose(world: &mut E2eWorld, paste: Option<&str>, json: bool) {
    let mut args = vec![cmd::DIAGNOSE, "--top", "50"];
    if let Some(paste) = paste {
        args.extend(["--symptom", paste]);
    }
    if json {
        args.push("--json");
    }
    // The planted host holds for the whole scenario, and diagnose-64 asks
    // twice, but running a command consumes the scenario environment. Put it
    // back so the second run examines the same host as the first.
    let host_env = world.save_scenario_env();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    world.restore_scenario_env(host_env);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn diagnose_with_paste(world: &mut E2eWorld, json: bool) {
    let paste = world.model_name.clone().expect("no paste set");
    run_diagnose(world, Some(&paste), json);
}

#[when("the user asks for a diagnosis with that paste, in machine-readable form")]
async fn user_diagnoses_paste_json(world: &mut E2eWorld) {
    diagnose_with_paste(world, true);
}

#[when("the user asks for a diagnosis with that paste")]
async fn user_diagnoses_paste_text(world: &mut E2eWorld) {
    diagnose_with_paste(world, false);
}

#[when("the user asks for a diagnosis without pasting an error, in machine-readable form")]
async fn user_diagnoses_without_paste_json(world: &mut E2eWorld) {
    run_diagnose(world, None, true);
}

#[when("the user asks for a diagnosis without pasting an error")]
async fn user_diagnoses_without_paste_text(world: &mut E2eWorld) {
    run_diagnose(world, None, false);
}

/// The listed causes of the JSON report, each as `(id, symptom_matched)`,
/// failing the step when the run failed or any entry lacks a boolean field.
fn symptom_matched_by_id(world: &E2eWorld) -> Vec<(String, bool)> {
    let stdout = world.cli_output.as_deref().expect("no diagnose output");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose failed:\n{stdout}\n{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("diagnose --json is not JSON ({e}):\n{stdout}"));
    let matched = report["matched"]
        .as_array()
        .unwrap_or_else(|| panic!("no `matched` list:\n{report:#}"));
    matched
        .iter()
        .map(|d| {
            let flag = d["symptom_matched"].as_bool().unwrap_or_else(|| {
                panic!("every listed cause says whether the paste contributed to it:\n{d:#}")
            });
            (d["id"].as_str().unwrap_or_default().to_owned(), flag)
        })
        .collect()
}

/// `symptom_matched` of the entry `id`, failing the step when it is not listed.
fn symptom_matched_of(world: &E2eWorld, id: &str) -> bool {
    let listed = symptom_matched_by_id(world);
    listed
        .iter()
        .find(|(listed_id, _)| listed_id == id)
        .map_or_else(
            || panic!("{id} was not listed: {listed:?}"),
            |(_, flag)| *flag,
        )
}

#[then("the paste is reported as not contributing to the misconfiguration on the machine")]
async fn assert_paste_did_not_contribute_to_env_misconfig(world: &mut E2eWorld) {
    assert!(
        !symptom_matched_of(world, ENV_MISCONFIG_FIX_ID),
        "{ENV_MISCONFIG_FIX_ID} comes from the environment alone, so the paste must not \
         be credited with it"
    );
}

#[then("the paste is reported as contributing to the cause it describes")]
async fn assert_paste_contributed_to_its_cause(world: &mut E2eWorld) {
    assert!(
        symptom_matched_of(world, PASTE_FIX_ID),
        "{PASTE_FIX_ID} is scored from the paste, so the paste must be credited with it"
    );
}

#[then("every listed cause is reported as not contributed to by a paste")]
async fn assert_no_cause_credited_without_a_paste(world: &mut E2eWorld) {
    let listed = symptom_matched_by_id(world);
    assert!(
        listed.iter().any(|(id, _)| id == ENV_MISCONFIG_FIX_ID),
        "the planted misconfiguration must be listed, or this asserts nothing: {listed:?}"
    );
    assert!(
        listed.iter().all(|(_, flag)| !flag),
        "nothing was pasted, so no cause may be credited to a paste: {listed:?}"
    );
}

#[then("the misconfiguration on the machine is marked as found from the host alone")]
async fn assert_env_misconfig_marked(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "diagnose failed:\n{output}");
    let block = cause_block(output, ENV_MISCONFIG_FIX_ID);
    assert!(
        !block.is_empty(),
        "{ENV_MISCONFIG_FIX_ID} was not reported:\n{output}"
    );
    assert!(
        block
            .iter()
            .any(|line| line.trim() == SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
        "the cause the paste did not contribute to must say so:\n{output}"
    );
}

#[then("the cause the pasted error describes carries no such mark")]
async fn assert_paste_cause_unmarked(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no diagnose output");
    let block = cause_block(output, PASTE_FIX_ID);
    assert!(
        !block.is_empty(),
        "{PASTE_FIX_ID} was not reported:\n{output}"
    );
    assert!(
        !block
            .iter()
            .any(|line| line.contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE)),
        "the cause the paste contributed to must not be marked as found without it:\n{output}"
    );
}

#[then("no listed cause is marked as found from the host alone")]
async fn assert_no_cause_marked_without_a_paste(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "diagnose failed:\n{output}");
    assert!(
        !cause_block(output, ENV_MISCONFIG_FIX_ID).is_empty(),
        "the planted misconfiguration must be reported, or this asserts nothing:\n{output}"
    );
    assert!(
        !output.contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
        "with nothing pasted the mark would sit on every cause and say nothing:\n{output}"
    );
}

// ── Diagnosing before anything has failed (diagnose-89) ────────────

#[when("the user asks how to diagnose this machine")]
async fn user_asks_for_diagnose_help(world: &mut E2eWorld) {
    world.cli_output = Some(crate::run_rocm_ok(world, &[cmd::DIAGNOSE, "--help"]));
}

#[then(
    "the help says the machine can be diagnosed before anything has failed, and that only a fix changes it"
)]
async fn assert_diagnose_help_runs_before_a_failure(world: &mut E2eWorld) {
    let help = world.cli_output.as_deref().expect("no diagnose help");
    // Compared with every run of whitespace made one space: clap wraps the
    // help at the terminal width (100 columns when no stream is a terminal
    // and `COLUMNS` is unset), mid-sentence.
    let flowed = help.split_whitespace().collect::<Vec<_>>().join(" ");
    // The wording of `Command::Diagnose`'s doc comment in apps/rocm/src/cli.rs.
    // What it promises is held to the command by the two Thens after the
    // diagnosis below, not by these strings.
    for claim in [
        "Nothing has to have failed first",
        "with no `--symptom` it examines the machine as it is",
        "A diagnosis applies no fix and installs nothing; `rocm fix` is the step that changes the machine.",
    ] {
        assert!(
            flowed.contains(claim),
            "`rocm diagnose --help` must say `{claim}`:\n{help}"
        );
    }
}

/// The CLI's settings and data folders of this scenario, where a saved setting
/// or an installed runtime would land. The cache folder is not one of them: CI
/// shares it between concurrent scenarios (`cache_dir_for` in `e2e.rs`), so
/// another scenario's download would read as a change made here. Nor is the
/// CLI's own log, `AppPaths::client_log_dir`: `logging::init` in
/// apps/rocm/src/logging.rs opens the day's log file on every command but
/// `uninstall`, so a run crossing midnight would create one whatever it did.
fn cli_settings_and_installs(world: &E2eWorld) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path();
    let log_dir = root.join("data").join("logs");
    [cmd::CONFIG, cmd::config::DATA]
        .into_iter()
        .map(|folder| root.join(folder))
        .filter(|folder| folder.is_dir())
        .flat_map(|folder| crate::e2e::lemonade_install_steps::tree_files(&folder))
        .filter(|(path, _)| !path.starts_with(&log_dir))
        .collect()
}

#[when("the user diagnoses the machine without describing a failure")]
async fn user_diagnoses_before_a_failure(world: &mut E2eWorld) {
    world.planted_tree_snapshot = Some(cli_settings_and_installs(world));
    run_diagnose(world, None, false);
}

#[then("the misconfiguration on the machine is reported, with a fix to apply")]
async fn assert_env_misconfig_reported_with_a_fix(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no diagnose output");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose failed:\n{output}\n{stderr}"
    );
    let block = cause_block(output, ENV_MISCONFIG_FIX_ID);
    assert!(
        !block.is_empty(),
        "with nothing pasted, the misconfiguration on the machine must still be reported:\n{output}"
    );
    let apply = format!("apply with: rocm fix {ENV_MISCONFIG_FIX_ID}");
    assert!(
        block.iter().any(|line| line.trim() == apply),
        "the reported cause must name the `rocm fix` command that applies it:\n{output}"
    );
}

#[then("the CLI's own settings and installs are left as they were")]
async fn assert_cli_settings_and_installs_unchanged(world: &mut E2eWorld) {
    let before = world
        .planted_tree_snapshot
        .clone()
        .expect("no snapshot - did the diagnosis step run?");
    let after = cli_settings_and_installs(world);
    let paths = |files: &[(std::path::PathBuf, Vec<u8>)]| {
        files
            .iter()
            .map(|(path, _)| path.clone())
            .collect::<Vec<_>>()
    };
    assert!(
        after == before,
        "a diagnosis changed the CLI's settings or data folders.\nbefore: {:?}\nafter: {:?}",
        paths(&before),
        paths(&after)
    );
}

// ── An integrated GPU's shared memory pool (ROCMAI-912) ────────────

/// `gfx_target_version` for gfx1151 (Strix Halo), in the kernel's decimal
/// encoding: major 11, minor 5, step 1.
pub(crate) const GFX1151_TARGET_VERSION: u32 = 110_501;

/// `gfx_target_version` for gfx1100 (Radeon RX 7900 / PRO W7900), a discrete
/// part that `gfx_is_apu_family` does not match.
const GFX1100_TARGET_VERSION: u32 = 110_000;

/// A 4.5 GiB BIOS carve-out, in bytes: what every adapter query reports as an
/// APU's memory, and what a fit check must NOT be reached against.
///
/// Deliberately **not** a whole number of GiB. `rocm_core::human_format::format_gib`
/// renders a whole figure with no decimal at all (its test
/// `a_whole_number_of_gib_drops_its_decimal_only_where_asked` pins
/// `format_gib(8.0, ..) == "8 GiB"`), so a 4 GiB carve-out reaches the report
/// as the bare string `"4 GiB"` -- which any recipe minimum of 4 GiB produces
/// too. An assertion that the carve-out is absent could then not tell the two
/// apart. `"4.5 GiB"` can only have come from this fixture. See
/// [`carve_out_as_rendered`].
pub(crate) const CARVE_OUT_BYTES: u64 = 4 * 1024 * 1024 * 1024 + 512 * 1024 * 1024;

/// A 60 GiB aperture, in bytes: a Strix-Halo-shaped `mem_info_gtt_total`. Far
/// enough from the carve-out that a verdict reached against the wrong one is
/// unmistakable in the report.
const APERTURE_BYTES: u64 = 60 * 1024 * 1024 * 1024;

/// A second AMD card's `mem_info_gtt_total`, in bytes. Different from
/// [`APERTURE_BYTES`] so that a reader which picked one card over the other --
/// whichever `read_dir` reached last -- names a figure the report can be
/// checked for, rather than the same number either way.
const SECOND_CARD_APERTURE_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Plant a single-GPU machine under the simulated host root
/// (`ROCM_CLI_TEST_HOST_ROOT`, honoured only by `e2e-test-hooks` builds), as
/// one KFD compute node plus one amdgpu DRM card.
///
/// The DRM card is what carries the memory counters, and planting it is what
/// makes the scenario describe the same machine on every lane: with no
/// `/dev/kfd` under the root, the `amd-smi` pre-flight declines, so the CLI
/// falls back to these sysfs counters instead of the runner's real telemetry.
/// `mem_info_vram_used` is planted beside every VRAM total, because the fallback
/// drops a card whose occupancy it cannot read rather than guessing it is empty.
///
/// `gtt_total` is `None` for the host whose aperture is unreadable, and
/// `vram_total_bytes` is `None` for the host that reports no VRAM telemetry at
/// all -- the Linux spelling of a Windows APU with no ROCm build, where
/// `amd-smi` is not installed and nothing else says how much memory the GPU has.
pub(crate) fn plant_single_gpu_with_memory(
    world: &mut E2eWorld,
    gfx_target_version: u32,
    vram_total_bytes: Option<u64>,
    gtt_total_bytes: Option<u64>,
) {
    let host = simulated_host_root(world);

    // `cpu_cores_count 0` with a nonzero `simd_count` is what makes the node a
    // GPU rather than a CPU node.
    let node = host.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create the planted KFD node");
    std::fs::write(
        node.join("properties"),
        format!("cpu_cores_count 0\nsimd_count 256\ngfx_target_version {gfx_target_version}\n"),
    )
    .expect("failed to write the planted KFD node properties");

    plant_amd_drm_card(world, "card0", vram_total_bytes, gtt_total_bytes);

    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));

    // An `lspci` listing an empty bus, ahead of any real one, so the PCI probe
    // succeeds on every runner without describing the runner's own cards -- the
    // same reason `machine_with_an_unsupported_gpu` plants one.
    let bin = shared_pool_bin_dir(world);
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    rocm_core::fake_executable::write_fake_executable(&bin.join("lspci"), "#!/bin/sh\nexit 0\n")
        .expect("failed to write the fake lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

/// The simulated host root this cluster's fixtures plant under, derived rather
/// than carried on the World so every helper here agrees on it.
fn simulated_host_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root")
}

/// The PATH directory this cluster's fake executables live in. One directory,
/// prepended once by [`plant_single_gpu_with_memory`]: a second `PATH` entry on
/// `command_env` would replace the first rather than extend it.
fn shared_pool_bin_dir(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("shared-pool-bin")
}

/// Plant one amdgpu DRM card under the simulated host root.
///
/// `mem_info_vram_used` is planted beside every VRAM total, because the sysfs
/// fallback drops a card whose occupancy it cannot read rather than guessing it
/// is empty -- so a card given a total but no use would read as no card at all,
/// which is not a shape any scenario here means. `gtt_total` is `None` for the
/// host whose aperture is unreadable, and `vram_total_bytes` is `None` for the
/// card that reports no VRAM counters at all.
fn plant_amd_drm_card(
    world: &E2eWorld,
    card: &str,
    vram_total_bytes: Option<u64>,
    gtt_total_bytes: Option<u64>,
) {
    let device = simulated_host_root(world).join(format!("sys/class/drm/{card}/device"));
    std::fs::create_dir_all(&device).expect("failed to create the planted DRM card");
    // The AMD PCI vendor id, which is what marks this as an amdgpu card.
    std::fs::write(device.join("vendor"), "0x1002\n").expect("failed to plant the vendor id");
    if let Some(vram_total) = vram_total_bytes {
        std::fs::write(
            device.join("mem_info_vram_total"),
            format!("{vram_total}\n"),
        )
        .expect("failed to plant the VRAM total");
        std::fs::write(device.join("mem_info_vram_used"), "0\n")
            .expect("failed to plant the VRAM use");
    }
    if let Some(gtt) = gtt_total_bytes {
        std::fs::write(device.join("mem_info_gtt_total"), format!("{gtt}\n"))
            .expect("failed to plant the GTT aperture");
    }
}

/// Bytes as the GiB figure the report carries.
fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// A planted byte count exactly as an evidence line would spell it.
///
/// The report floors a measured figure and leaves the decimal off a whole
/// number, which is `rocm_core::human_format::format_gib` with
/// `GibRounding::Floor`. Deriving the string from the fixture is the point: the
/// guard in [`assert_unreadable_shared_pool_claims_no_figure`] used to carry a
/// hand-typed `"offers 4.0 GiB"`, a form `format_gib` never produces for a
/// whole-GiB figure, so it matched nothing and could not fail however wrong the
/// report got.
fn as_rendered(bytes: u64) -> String {
    rocm_core::human_format::format_gib(gib(bytes), rocm_core::human_format::GibRounding::Floor)
}

/// The carve-out as the report would spell it.
///
/// [`CARVE_OUT_BYTES`] is deliberately not a whole number of GiB, and the
/// `assert` keeps it that way: a bare `"4 GiB"` is also what a recipe minimum
/// of 4 GiB renders as, and an assertion that the carve-out is absent could not
/// tell the two apart.
fn carve_out_as_rendered() -> String {
    assert!(
        gib(CARVE_OUT_BYTES).fract().abs() > f64::EPSILON,
        "CARVE_OUT_BYTES must not be a whole number of GiB, or the figure below is ambiguous \
         against a recipe minimum of the same size; see its doc comment"
    );
    as_rendered(CARVE_OUT_BYTES)
}

#[given("a machine whose only GPU shares system memory, with the pool it may use readable")]
async fn machine_with_a_readable_shared_pool(world: &mut E2eWorld) {
    plant_the_shared_pool_apu(world);
}

#[given("a machine whose only GPU shares system memory, with the pool it may use unreadable")]
async fn machine_with_an_unreadable_shared_pool(world: &mut E2eWorld) {
    // Same machine, minus `mem_info_gtt_total`: the shape an older kernel or a
    // container with no DRM device passed through presents.
    plant_single_gpu_with_memory(world, GFX1151_TARGET_VERSION, Some(CARVE_OUT_BYTES), None);
}

#[given("a machine whose only GPU shares system memory and reports no memory telemetry")]
async fn machine_with_a_shared_pool_and_no_memory_telemetry(world: &mut E2eWorld) {
    // The same APU and the same readable pool as
    // `machine_with_a_readable_shared_pool`, with every VRAM counter taken
    // away and no `amd-smi` planted either, so nothing on this host reports how
    // much memory the GPU has. That is the Windows shape -- `amd-smi` ships
    // inside the ROCm SDK, and an integrated GPU with no ROCm build has no SDK
    // -- spelled on Linux, where the sysfs counters are the only other source.
    //
    // The pool the GPU shares is readable without any of that (it is a
    // different counter), and the kernel topology still names the part, which
    // is what says the pool is this GPU's to allocate from.
    plant_single_gpu_with_memory(world, GFX1151_TARGET_VERSION, None, Some(APERTURE_BYTES));
}

#[given("a machine whose integrated GPU shares system memory beside a second AMD card")]
async fn machine_with_two_amd_cards(world: &mut E2eWorld) {
    // The APU, exactly as diagnose-81 plants it: its aperture IS readable, so
    // a verdict of 60 GiB is what this host would get on its own. That is the
    // premise -- the scenario is about what the second card takes away.
    plant_single_gpu_with_memory(
        world,
        GFX1151_TARGET_VERSION,
        Some(CARVE_OUT_BYTES),
        Some(APERTURE_BYTES),
    );
    // The second AMD card, with an aperture of its own. A different figure from
    // the first on purpose: either card's number appearing in the report would
    // name a pool, and the whole point is that neither may be attributed to the
    // device the verdict answers for.
    plant_amd_drm_card(
        world,
        "card1",
        Some(8 * 1024 * 1024 * 1024),
        Some(SECOND_CARD_APERTURE_BYTES),
    );
    // And `amd-smi` answering for one GPU, which is what makes this host reach
    // the APU branch at all.
    //
    // Not decoration. The sysfs VRAM fallback the other three scenarios rely on
    // withholds every row once it finds a second AMD card (its own, older
    // ordinal-ambiguity guard, `read_drm_vram_usage`), so a two-card host with
    // no `amd-smi` never gets as far as asking which pool it allocates from --
    // it is classified as "GPU memory unmeasured" and the aperture rule has
    // nothing to say. The hosts where this rule is the one that decides are the
    // ones where `amd-smi` enumerates a single compute device while sysfs shows
    // two AMD cards: an APU beside a display adapter ROCm does not enumerate.
    // That is the machine planted here.
    plant_amd_smi_reporting_one_gpu(world, CARVE_OUT_BYTES);
}

/// A KFD compute node for a discrete card (gfx1100) beside the APU
/// [`plant_single_gpu_with_memory`] planted as node `1`: the second usable GPU.
fn plant_second_kfd_gpu(world: &E2eWorld) {
    let node = simulated_host_root(world).join("sys/class/kfd/kfd/topology/nodes/2");
    std::fs::create_dir_all(&node).expect("failed to create the planted second KFD node");
    std::fs::write(
        node.join("properties"),
        format!("cpu_cores_count 0\nsimd_count 96\ngfx_target_version {GFX1100_TARGET_VERSION}\n"),
    )
    .expect("failed to write the planted second KFD node properties");
}

/// The APU every scenario of this cluster plants, with the pool it may use
/// readable.
fn plant_the_shared_pool_apu(world: &mut E2eWorld) {
    plant_single_gpu_with_memory(
        world,
        GFX1151_TARGET_VERSION,
        Some(CARVE_OUT_BYTES),
        Some(APERTURE_BYTES),
    );
}

#[given(
    "a machine whose only GPU shares system memory, and whose GPU visibility mask names a GPU by UUID"
)]
async fn machine_whose_gpu_mask_names_a_uuid(world: &mut E2eWorld) {
    // Any visibility mask is declined (the host's gfx target is read without it,
    // so one GPU after the mask is not necessarily the one the target names), and
    // one naming a GPU by UUID is also one the ordinal-only usable-GPU probe
    // cannot interpret (`rocm_core::usable_amd_gpu_indices` answers "unknown").
    // The host has a single GPU, so this is the APU-only host that pays for the
    // rule, as the module comment above serve-80 says.
    plant_the_shared_pool_apu(world);
    world.command_env.push((
        "HIP_VISIBLE_DEVICES",
        "GPU-0123456789abcdef0123456789abcdef".into(),
    ));
}

#[given("a machine whose integrated GPU shares system memory, beside a second GPU it can use")]
async fn machine_with_a_second_usable_gpu(world: &mut E2eWorld) {
    // The APU of `plant_the_shared_pool_apu` and a discrete card in the KFD
    // topology. The host's single gfx target names a part, and with two usable
    // GPUs nothing says it is the one the server will use.
    plant_the_shared_pool_apu(world);
    plant_second_kfd_gpu(world);
}

#[given(
    "a machine whose integrated GPU shares system memory, beside a second GPU, with a visibility mask keeping only the integrated one"
)]
async fn machine_with_a_mask_keeping_only_the_apu(world: &mut E2eWorld) {
    // The same two GPUs, with `HIP_VISIBLE_DEVICES` leaving the APU (ordinal 0,
    // the first KFD node) as the only one this launch can use, which is the one
    // way a user pins a launch to the APU on such a host.
    plant_the_shared_pool_apu(world);
    plant_second_kfd_gpu(world);
    world.command_env.push(("HIP_VISIBLE_DEVICES", "0".into()));
}

#[given(
    "a machine whose integrated GPU shares system memory, beside a second GPU, with a visibility mask keeping only the second one"
)]
async fn machine_with_a_mask_keeping_only_the_second_gpu(world: &mut E2eWorld) {
    // The same two GPUs, with `HIP_VISIBLE_DEVICES` leaving the discrete card
    // (ordinal 1, the second KFD node) as the only usable GPU. The host-wide gfx
    // target still names the APU, which is the mismatch a one-GPU count cannot see.
    plant_the_shared_pool_apu(world);
    plant_second_kfd_gpu(world);
    world.command_env.push(("HIP_VISIBLE_DEVICES", "1".into()));
}

/// Put an `amd-smi` on PATH that reports exactly one GPU of `total_vram_bytes`,
/// and let the pre-flight launch it.
///
/// `rocm-core` refuses to spawn `amd-smi` at all unless its KFD device node
/// opens (it can block unkillably against a wedged one), and the simulated host
/// root cannot provide that node -- the pre-flight deliberately keeps the real
/// `/dev/kfd`'s veto. `ROCM_E2E_KFD_DEVICE` is the seam that moves it, honoured
/// only by `e2e-test-hooks` builds; `examine.feature` uses the same one. Here it
/// is pointed at an ordinary planted file, which opens.
///
/// The stub answers `metric` and fails anything else, so the examination's own
/// probes see what they see today on these hosts (no usable `amd-smi`) and only
/// the VRAM reading changes.
///
/// `HOME` is redirected too, and that is not incidental.
/// `resolve_amd_smi_binary` looks in `$HOME/.rocm/runtimes/registry` *before*
/// `PATH`, because the binary ships inside the managed SDK wheel and is not on
/// `PATH` on a real install. The harness isolates `ROCM_CLI_DATA_DIR` but
/// deliberately not `HOME`, so on any lane with a managed ROCm SDK installed --
/// which is every self-hosted GPU lane -- the runner's own `amd-smi` would
/// answer here and the scenario would describe that machine instead of the
/// planted one. Pointing `HOME` at this scenario's own empty root is what keeps
/// the stub the only `amd-smi` in reach, and so keeps this scenario the same
/// scenario on every lane.
fn plant_amd_smi_reporting_one_gpu(world: &mut E2eWorld, total_vram_bytes: u64) {
    let total_mb = total_vram_bytes / (1024 * 1024);
    let payload = format!(
        r#"{{"gpu_data":[{{"gpu":0,"mem_usage":{{"used_vram":{{"value":0}},"total_vram":{{"value":{total_mb}}}}}}}]}}"#
    );
    let script = format!(
        "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = metric ]; then\n    printf '%s' \
         '{payload}'\n    exit 0\n  fi\ndone\nexit 1\n"
    );
    install_amd_smi(world, &script);
}

/// Install `script` as the one `amd-smi` in reach of the launched CLI, and let
/// the KFD pre-flight launch it. [`plant_amd_smi_reporting_one_gpu`] documents
/// why each of the two seams below is needed.
fn install_amd_smi(world: &mut E2eWorld, script: &str) {
    rocm_core::fake_executable::write_fake_executable(
        &shared_pool_bin_dir(world).join("amd-smi"),
        script,
    )
    .expect("failed to write the fake amd-smi");

    let host = simulated_host_root(world);
    let device = host.join("kfd-device-stand-in");
    // Planted twice, on purpose. `kfd_readable` requires the device to open
    // both as written AND re-rooted under `ROCM_CLI_TEST_HOST_ROOT`: a
    // simulated root may make the gate decline, never make it allow, which is
    // what stops a test hook from launching `amd-smi` on a machine with no GPU.
    // Both seams are in play in this scenario, so both copies have to exist --
    // with only the first, the gate declines, `amd-smi` is never spawned, and
    // the host reads as "GPU memory unmeasured". That is a verdict this
    // scenario's `Then` would otherwise have accepted while exercising nothing,
    // and it is what the `undetermined_reason` assertion in
    // `assert_no_cards_aperture_is_attributed` exists to catch.
    let rerooted = host.join(
        device
            .strip_prefix("/")
            .expect("the isolated root is an absolute path"),
    );
    std::fs::create_dir_all(
        rerooted
            .parent()
            .expect("the re-rooted device path has a parent"),
    )
    .expect("failed to create the re-rooted KFD device directory");
    for copy in [&device, &rerooted] {
        std::fs::write(copy, b"").expect("failed to plant the KFD device stand-in");
    }
    world
        .command_env
        .push(("ROCM_E2E_KFD_DEVICE", device.into_os_string()));

    let home = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("shared-pool-home");
    std::fs::create_dir_all(&home).expect("failed to create the scenario's home directory");
    world.command_env.push(("HOME", home.into_os_string()));
}

#[given("a machine whose only GPU is a discrete card that also reports a system-memory aperture")]
async fn machine_with_a_discrete_card_and_an_aperture(world: &mut E2eWorld) {
    // 8 GiB of real VRAM beside the same 60 GiB aperture the APU above has.
    // The driver reports `mem_info_gtt_total` for a discrete card too; the
    // point is that it must not reach the verdict.
    plant_single_gpu_with_memory(
        world,
        GFX1100_TARGET_VERSION,
        Some(8 * 1024 * 1024 * 1024),
        Some(APERTURE_BYTES),
    );
}

#[then("the memory the answer was reached against is the shared pool, not the carve-out")]
async fn assert_the_verdict_used_the_shared_pool(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    let measured = measured_gpu_gib(&model).unwrap_or_else(|| {
        panic!(
            "an APU whose aperture is readable must report a measured figure, not nothing: \
             {model:#}"
        )
    });
    assert!(
        (measured - gib(APERTURE_BYTES)).abs() < 0.01,
        "the verdict must be reached against the {} GiB aperture; {} GiB is the {} GiB \
         carve-out or something else entirely: {model:#}",
        gib(APERTURE_BYTES),
        measured,
        gib(CARVE_OUT_BYTES)
    );
}

#[then("the memory the answer was reached against is the pool the GPU shares")]
async fn assert_the_verdict_used_the_shared_pool_without_telemetry(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    // The answer this replaced, asserted as absent by name: a host whose only
    // remedy was "run `amd-smi` again" on a machine that has no `amd-smi` at
    // all. A bare check that some figure is present would still pass if the
    // report carried both.
    assert_eq!(
        model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default(),
        "",
        "the pool is readable without any VRAM telemetry, so this is a measurement -- answering \
         that the memory could not be read sends the user to run telemetry this host does not \
         ship: {model:#}"
    );
    let measured = measured_gpu_gib(&model).unwrap_or_else(|| {
        panic!("a readable pool must reach the answer as a figure, not as nothing: {model:#}")
    });
    assert!(
        (measured - gib(APERTURE_BYTES)).abs() < 0.01,
        "the verdict must be reached against the {} GiB this GPU shares with the operating \
         system; {measured} GiB came from somewhere else: {model:#}",
        gib(APERTURE_BYTES)
    );
}

#[then("the model is reported as degraded, because the pool is shared rather than set aside")]
async fn assert_shared_pool_is_degraded_with_its_reason(world: &mut E2eWorld) {
    let model = model_section(world);
    assert_eq!(
        model_verdict(&model),
        "degraded",
        "a ceiling on memory shared with the operating system is not an allocation, so it \
         cannot promise READY -- and the model clears it, so it is not BLOCKED either: {model:#}"
    );
    // The verdict word alone would also be produced by the system-RAM
    // softening, which has nothing to do with the shared pool, so the reason is
    // asserted too (AGENTS.md section 3: the message and the state together).
    let evidence = model_field(&model, "evidence")
        .as_array()
        .expect("evidence is not an array")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        evidence.contains("shares with the operating system"),
        "the report has to say why it will not call this ready, or `degraded` reads as a \
         property of the model: {evidence}"
    );
}

#[then(
    "the reason given is that the shared pool could not be read, and no memory figure is claimed"
)]
async fn assert_unreadable_shared_pool_claims_no_figure(world: &mut E2eWorld) {
    let model = model_section(world);
    assert_eq!(
        model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default(),
        "unified_memory_unreadable",
        "this host is an APU whose pool could not be read -- not a host with no telemetry at \
         all, whose remedy is to run `amd-smi` again: {model:#}"
    );
    assert_eq!(
        measured_gpu_gib(&model),
        None,
        "nothing measured the pool, so no figure may be claimed for it -- installed system RAM \
         least of all, which over-estimates in the one direction that produces a wrong \
         \"it fits\": {model:#}"
    );
    let evidence = model_field(&model, "evidence")
        .as_array()
        .expect("evidence is not an array")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    // Anchor first. The guard below says a string is absent, which an empty
    // evidence list -- or a report whose shape changed out from under this
    // step -- would also satisfy. This is the sentence the
    // `UnifiedMemoryUnreadable` branch really emits; the branch does not use
    // the "...and this host offers {}" template the old guard was written
    // against at all.
    let said_so = "the figure for that pool could not be read here";
    assert!(
        evidence.iter().any(|line| line.contains(said_so)),
        "the report must say the pool could not be read, in its own words, or everything below \
         is asserted against a report that said something else entirely: {model:#}"
    );
    // And the carve-out must not have been smuggled in as the answer either --
    // in any line, spelled the way the report would spell it.
    let carve_out = carve_out_as_rendered();
    assert!(
        !evidence.iter().any(|line| line.contains(&carve_out)),
        "the BIOS carve-out ({carve_out}) is not this host's pool and must not be reported as \
         one: {model:#}"
    );
}

#[then("neither card's aperture is offered as the pool the model would use")]
async fn assert_no_cards_aperture_is_attributed(world: &mut E2eWorld) {
    let model = model_section(world);
    // Non-vacuity, and the load-bearing assertion of the scenario. "Could not
    // determine" alone would ALSO be the answer if the stub `amd-smi` had never
    // run: the host would then have no VRAM rows at all and be classified
    // `accelerator_memory_unknown` ("run `amd-smi` again"), which has nothing to
    // do with the aperture. `unified_memory_unreadable` is only reachable
    // through the APU branch -- the single compute device WAS seen, the host IS
    // an APU, and the one thing missing is a pool that could be attributed to
    // it. That is this rule and no other.
    assert_eq!(
        model_field(&model, "undetermined_reason")
            .as_str()
            .unwrap_or_default(),
        "unified_memory_unreadable",
        "the answer has to be withheld for want of an attributable pool, not for want of \
         telemetry: a reason of `accelerator_memory_unknown` means the fixture's `amd-smi` never \
         answered and this scenario exercised the VRAM fallback's guard instead of the \
         aperture's: {model:#}"
    );
    let evidence = model_field(&model, "evidence")
        .as_array()
        .expect("evidence is not an array")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for (whose, bytes) in [
        ("the integrated GPU's", APERTURE_BYTES),
        ("the second card's", SECOND_CARD_APERTURE_BYTES),
    ] {
        let figure = as_rendered(bytes);
        assert!(
            !evidence.iter().any(|line| line.contains(&figure)),
            "{whose} aperture ({figure}) reached the report. The aperture is per device and the \
             verdict answers for one of them, so on a host showing two AMD cards there is no way \
             to tell from here which figure belongs to the part the engine would use -- handing \
             back either one names a pool the model may never see: {model:#}"
        );
    }
    // The premise the two assertions above rest on: diagnose-81 plants the same
    // APU with the same readable 60 GiB aperture and DOES get a figure, so what
    // is withheld here is withheld because of the second card and not because
    // the fixture simply has nothing to report.
    assert_eq!(
        measured_gpu_gib(&model),
        None,
        "no figure may be claimed at all, not merely a different one: {model:#}"
    );
}

#[then("the memory the answer was reached against is the card's own VRAM alone")]
async fn assert_a_discrete_card_is_judged_on_its_vram(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    let measured = measured_gpu_gib(&model)
        .unwrap_or_else(|| panic!("a discrete card's VRAM is measured: {model:#}"));
    assert!(
        (measured - 8.0).abs() < 0.01,
        "a discrete card is judged on its 8 GiB of VRAM: 68 GiB would mean the aperture was \
         added to it (and every model would then fit), {} GiB that it replaced it: {model:#}",
        gib(APERTURE_BYTES)
    );
    assert_eq!(
        model_verdict(&model),
        "ready",
        "8 GiB of dedicated VRAM clears this recipe, and a dedicated card is not a shared \
         pool, so it stays READY: {model:#}"
    );
}

/// A ref that exists only in the catalog [`catalog_with_a_cpu_only_copy`] signs:
/// the smallest curated recipe with its device policy changed to `cpu_only` and
/// its GPU minimum removed.
const CPU_ONLY_MODEL_REF: &str = "e2e-fixtures/cpu-only-probe";

#[given(
    "a recipe catalog offering the smallest curated model CPU-only beside a copy that needs the GPU"
)]
async fn catalog_with_a_cpu_only_copy(world: &mut E2eWorld) {
    // Planted rather than looked up: every one of the 49 shipped recipes is
    // `gpu_required` or `gpu_preferred`, so `cpu_only` -- a device policy the
    // index schema validates and accepts (`validate_model_device_policy`) --
    // cannot be reached through the built-in catalog at all. A signed index is
    // the only way the CLI loads any other one.
    let gpu_required = rocm_core::resolve_builtin_model_recipe(SMALLEST_MODEL_REF)
        .expect("the smallest curated recipe");
    // The premise the GPU half of this scenario rests on, pinned where it is
    // read rather than assumed: this copy has to be a recipe the shared-pool
    // softening is allowed to speak about, which means needing the GPU *and*
    // declaring a minimum the pool was actually weighed against.
    assert!(
        gpu_required.device_policy != "cpu_only" && gpu_required.min_gpu_mem_gb.is_some(),
        "the curated recipe this scenario copies must need the GPU and declare a minimum, or \
         the second half asserts a softening that was never licensed: {gpu_required:?}"
    );
    let mut cpu_only = gpu_required.clone();
    cpu_only.canonical_model_id = CPU_ONLY_MODEL_REF.to_owned();
    // Cleared so the two copies do not collide on a shared alias, which the
    // index's own uniqueness check would reject outright.
    cpu_only.aliases.clear();
    cpu_only.device_policy = "cpu_only".to_owned();
    cpu_only.min_gpu_mem_gb = None;
    // Cleared so the system-RAM softening -- a different rule, with a different
    // remediation -- cannot be what moves this verdict off `ready`.
    cpu_only.recommended_system_ram_gb = None;
    // Cleared because they name curated refs this trimmed index does not carry,
    // so leaving them would only put unresolvable suggestions in the report.
    cpu_only.manual_alternatives.clear();

    let document = serde_json::json!({
        "schema_version": 1,
        "source": "e2e-cpu-only-on-a-shared-pool",
        "recipes": [gpu_required, cpu_only],
    });
    sign_recipe_index_and_point_cli(world, "cpu-only", &document);
}

/// Ask `rocm` a question on the scenario's planted machine, and leave that
/// machine planted for the next question.
///
/// Not a convenience. `scenario_command` **takes** `command_env` rather than
/// borrowing it, so everything a `Given` planted reaches exactly one child
/// process: a scenario that asks two questions of the *same* host gets the
/// planted machine for the first and the runner's own for the second. That is
/// not a failure a reader would recognise as one, it is a silent change of
/// subject. Before this helper existed, the second half of diagnose-85
/// answered about whatever GPU the runner itself has, out of the built-in
/// catalog, while reading as though it answered about the planted APU and the
/// planted recipe — and on a runner with a large dedicated card that is a
/// different verdict, reported as if it were the planted host's. Restoring the
/// environment is what keeps both halves of the scenario about one machine.
fn ask_again_on_the_same_planted_machine(
    world: &mut E2eWorld,
    args: &[&str],
) -> (String, String, i32) {
    let planted = world.save_scenario_env();
    let result = crate::run_rocm_with_scenario_env(world, args);
    world.restore_scenario_env(planted);
    result
}

#[when("the user asks the CLI whether the CPU-only recipe would run, in machine-readable form")]
async fn user_asks_whether_the_cpu_only_recipe_would_run(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = ask_again_on_the_same_planted_machine(
        world,
        &[cmd::DIAGNOSE, "--model", CPU_ONLY_MODEL_REF, "--json"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when(
    "the user asks the CLI whether the copy that needs the GPU would run, in machine-readable form"
)]
async fn user_asks_whether_the_gpu_copy_would_run(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = ask_again_on_the_same_planted_machine(
        world,
        &[cmd::DIAGNOSE, "--model", SMALLEST_MODEL_REF, "--json"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the model is reported ready, with no GPU evidence and nothing to remediate")]
async fn assert_cpu_only_recipe_is_untouched_by_the_pool(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    assert_eq!(
        model_verdict(&model),
        "ready",
        "a recipe that never allocates from the accelerator cannot be made worse by what that \
         accelerator's pool is shared with: {model:#}"
    );
    let evidence = model_field(&model, "evidence")
        .as_array()
        .expect("evidence is not an array")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    // Anchor. The guard below says a sentence is absent, which a report whose
    // shape changed -- or whose model section stopped being this recipe at all
    // -- would satisfy just as well.
    assert!(
        evidence.iter().any(
            |line| line.contains("declares no GPU memory minimum") && line.contains("cpu_only")
        ),
        "this has to be the CPU-only recipe's own report, or everything below is asserted \
         against some other model's: {model:#}"
    );
    // And against the planted machine, not the runner's. The host's memory is
    // reported whatever the device policy, so the aperture appearing here is
    // what says the shared-pool branch had something to fire on and declined
    // -- without it, a lane (or a leaked fixture) with no shared pool at all
    // would satisfy every assertion below while exercising nothing.
    let measured = measured_gpu_gib(&model)
        .unwrap_or_else(|| panic!("the planted APU's pool is readable: {model:#}"));
    assert!(
        (measured - gib(APERTURE_BYTES)).abs() < 0.01,
        "this answer has to be about the planted {} GiB shared pool; {measured} GiB is some \
         other machine's memory: {model:#}",
        gib(APERTURE_BYTES)
    );
    assert!(
        !evidence
            .iter()
            .any(|line| line.contains("shares with the operating system")),
        "the report volunteered GPU evidence for a recipe whose engine allocates from system \
         memory: {model:#}"
    );
    assert!(
        model_field(&model, "fix").is_null(),
        "nothing here is broken, so there is nothing to remediate -- least of all closing \
         programs to free memory for a device this model does not use: {model:#}"
    );
}

#[then("the estimate is compared against the shared pool's ceiling, and says the pool is shared")]
async fn assert_gguf_estimate_names_its_pool_as_shared(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let model = model_section(world);
    let estimate = estimate_section(&model);
    // Non-vacuity first, and the reason this is asserted rather than the note
    // alone: a planted host that reached `cannot_estimate` carries no
    // `available_gib` at all, and a scenario that only looked for the absence
    // of a wrong word would pass against that while exercising nothing. The
    // aperture being the figure compared against is what says the shared-pool
    // branch is the one that ran.
    let available = estimate["available_gib"].as_f64().unwrap_or_else(|| {
        panic!(
            "this APU's pool is readable, so the estimate has a figure to compare against; \
             `cannot_estimate` here means the fixture never reached the shared-pool branch: \
             {estimate:#}"
        )
    });
    assert!(
        (available - gib(APERTURE_BYTES)).abs() < 0.01,
        "the estimate must be compared against the {} GiB pool the engine allocates from; {} \
         GiB is the {} GiB carve-out or something else entirely: {estimate:#}",
        gib(APERTURE_BYTES),
        available,
        gib(CARVE_OUT_BYTES)
    );
    assert_eq!(
        estimate["available_is_shared_pool"],
        serde_json::Value::Bool(true),
        "the figure above is a shared ceiling, and the flag is what lets a reader tell it from \
         dedicated VRAM without re-deriving it: {estimate:#}"
    );
    let notes = estimate["notes"]
        .as_array()
        .unwrap_or_else(|| panic!("the estimate carries no notes: {estimate:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    // The flag is machine-readable; this is the only place a person reading the
    // figures is told which kind of number sits beside them. Both are asserted
    // because a renderer that dropped the note would still set the flag.
    assert!(
        notes
            .iter()
            .any(|note| note.contains(
                "the ceiling on a pool this integrated GPU shares with the operating system"
            ) && note.contains("how much is free depends on what else is running")),
        "a bare \"fits\" against a shared ceiling reads as \"this much memory is waiting for \
         it\", and nothing here measured how much of the pool is free, so the estimate has to \
         say so: {notes:#?}"
    );
}

#[then(
    "the text report compares the estimate with the shared pool's ceiling and says the pool is shared"
)]
async fn assert_gguf_text_report_names_its_pool_as_shared(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let output = world.cli_output.clone().expect("no diagnose output");
    // Non-vacuity, as for the machine-readable half: a host that fell back to
    // `cannot_estimate` prints no pool sentence at all, and the label step that
    // runs beside this would then be vacuously satisfied by UNDETERMINED.
    let pool = SHARED_POOL_OPENING;
    let at = output.find(pool).unwrap_or_else(|| {
        panic!(
            "this APU's pool is readable, so the report must name the shared pool it compared \
             against; the fixture never reached the shared-pool branch:\n{output}"
        )
    }) + pool.len();
    let offered: f64 = output[at..]
        .split_whitespace()
        .next()
        .and_then(|mib| mib.parse().ok())
        .unwrap_or_else(|| panic!("no figure after `{pool}` in:\n{output}"));
    let expected_mib = gib(APERTURE_BYTES) * 1024.0;
    assert!(
        (offered - expected_mib).abs() < 1.0,
        "the report must compare against the {expected_mib} MiB pool; {offered} MiB is the \
         carve-out or something else entirely:\n{output}"
    );
    assert!(
        !output.contains(DEDICATED_VRAM_OPENING),
        "a shared pool was described as dedicated VRAM:\n{output}"
    );
    assert!(
        output.contains("a ceiling it shares with the operating system"),
        "a bare \"fits\" against a shared ceiling reads as free memory, so the report has to \
         say the pool is shared:\n{output}"
    );
}

// ── An APU's GTT/TTM limits and the kernel's SVM failures (ROCMAI-912) ──

/// Usable RAM for the unified-memory fixtures, in kB as `/proc/meminfo` spells
/// it: 128 GiB, a Strix Halo configuration.
///
/// `MemTotal`, so this is what the kernel reports as usable rather than the RAM
/// on the board -- the carve-out has already come off it. Comfortably above the
/// floor below which the entry recommends no pair at all, which is the point:
/// these scenarios exercise the branch that does size a pair.
const UNIFIED_MEMORY_RAM_KB: u64 = 128 * 1024 * 1024;

/// Usable RAM for the host that is below the floor the entry will size an
/// aperture for.
///
/// 7 GiB, written as a literal rather than derived from the floor constant:
/// a value computed from the thing it is pinning would sit below the floor for
/// every value of that floor, and so could not fail.
const SMALL_APU_RAM_KB: u64 = 7 * 1024 * 1024;

/// `amdgpu.gttsize` as the fixtures set it, in MiB: 96 GiB.
///
/// Equal to three quarters of [`UNIFIED_MEMORY_RAM_KB`] on purpose, so the
/// aperture the host asked for is already the one the CLI would recommend and
/// the finding is unambiguously about the *page limit*, not about the aperture
/// being greedy.
const UNIFIED_MEMORY_GTTSIZE_MIB: u64 = 96 * 1024;

/// 4 KiB pages per MiB, the conversion the whole finding turns on. Restated
/// here rather than imported: `rocm-core`'s copy is private to the catalog, and
/// a test that computed its expectation with the same constant the code uses
/// could not notice that constant being wrong.
const PAGES_PER_MIB: u64 = 256;

/// The page limit a host must set for [`UNIFIED_MEMORY_GTTSIZE_MIB`] to mean
/// anything.
const UNIFIED_MEMORY_CONSISTENT_PAGES: u64 = UNIFIED_MEMORY_GTTSIZE_MIB * PAGES_PER_MIB;

/// The misconfigured page limit: 32 GiB worth of 4 KiB pages, a third of what
/// the aperture asks for. This is the number that really decides, which is the
/// whole point of the finding.
const UNIFIED_MEMORY_CAPPED_PAGES: u64 = 32 * 1024 * PAGES_PER_MIB;

/// A kernel log with nothing about SVM in it, but with an amdgpu line so the
/// probe's `journalctl` branch is taken rather than falling through to `dmesg`.
///
/// The `kvm_amd` lines are not filler: an AMD host really does print them at
/// boot, they contain the letters `SVM`, and they are about the virtualisation
/// extension rather than shared virtual memory. They are here to hold the
/// *line filter* in `examine/host_env.rs`, which keeps a kernel-log line only
/// when it says `amdgpu` or `amdkfd`. Widened to a bare `svm`, that filter
/// would admit these two, and a healthy host would carry boot noise in
/// `dmesg_amdgpu_tail` -- which `rocm examine --json` prints and a problem
/// report carries.
///
/// It would *not* change this scenario's verdict: the SVM phrase list matches
/// neither line, so the detector still reports no failure and the scenario
/// still passes under that mutation. These lines hold the filter against a
/// reader, not against the suite.
const KERNEL_LOG_WITHOUT_SVM_FAILURE: &str = "\
[    3.100000] kvm_amd: SVM: Virtual VMLOAD VMSAVE supported
[    3.100001] kvm_amd: SVM: LBR virtualization supported
[    4.200000] amdgpu: amdgpu_device_init completed";

/// The line the amdkfd driver prints when a host-memory reservation is refused
/// (`pr_info` in `drivers/gpu/drm/amd/amdkfd/kfd_svm.c`'s `svm_range_new`),
/// with the `amdgpu: ` prefix `amdgpu.h`'s `pr_fmt` puts on it.
///
/// Not to be confused with the `already allocated by SVM` line the same driver
/// can print: that one is `pr_err` in `kfd_chardev.c`'s
/// `kfd_ioctl_alloc_memory_of_gpu` and reports an address collision, not an
/// exhausted memory ceiling.
const KERNEL_SVM_FAILURE_LINE: &str =
    "[ 1234.567890] amdgpu: SVM mapping failed, exceeds resident system memory limit";

/// A kernel log carrying that failure, among the same boot noise.
fn kernel_log_with_svm_failure() -> String {
    format!("{KERNEL_LOG_WITHOUT_SVM_FAILURE}\n{KERNEL_SVM_FAILURE_LINE}")
}

/// Plant a Strix-Halo-shaped APU whose kernel command line and kernel log are
/// the scenario's own.
///
/// Built on [`plant_single_gpu_with_memory`], which supplies the KFD node and
/// the DRM card that make `has_apu` true and pushes the one `PATH` entry this
/// cluster may push (a second would replace it, not extend it). Everything
/// added here goes under that same simulated root and that same `PATH`
/// directory: `/proc/cmdline` and `/proc/meminfo` are re-rooted reads, while
/// the kernel log is not a file at all -- the probe runs `journalctl`, so the
/// only way to decide what it says is to put a `journalctl` of our own ahead of
/// the host's.
fn plant_unified_memory_apu(world: &mut E2eWorld, cmdline: &str, kernel_log: &str) {
    plant_unified_memory_apu_with_ram(world, cmdline, kernel_log, UNIFIED_MEMORY_RAM_KB);
}

/// [`plant_unified_memory_apu`] with the planted `MemTotal` chosen by the
/// caller, for the scenarios that turn on how much RAM the host has.
fn plant_unified_memory_apu_with_ram(
    world: &mut E2eWorld,
    cmdline: &str,
    kernel_log: &str,
    ram_kb: u64,
) {
    plant_single_gpu_with_memory(
        world,
        GFX1151_TARGET_VERSION,
        Some(CARVE_OUT_BYTES),
        Some(APERTURE_BYTES),
    );

    let proc_dir = simulated_host_root(world).join("proc");
    std::fs::create_dir_all(&proc_dir).expect("failed to create the planted /proc");
    std::fs::write(proc_dir.join("cmdline"), format!("{cmdline}\n"))
        .expect("failed to plant /proc/cmdline");
    std::fs::write(
        proc_dir.join("meminfo"),
        format!("MemTotal:       {ram_kb} kB\nMemFree:          524288 kB\n"),
    )
    .expect("failed to plant /proc/meminfo");

    plant_fake_journalctl(world, kernel_log);
}

/// Add a second GPU carrying a *discrete* target, so `has_discrete_amd` becomes
/// true beside the integrated node the APU fixture already planted.
///
/// **A KFD node on its own is not enough, which is the trap here.**
/// `has_discrete_amd` is `gpus.any(is_amd && is_apu == Some(false))`, and a
/// kernel-only entry -- a topology node the PCI scan could not match -- takes
/// its verdict from [`apu_verdict_from_target`], which never concludes
/// *discrete* from a target: a target outside the APU family leaves the verdict
/// as it was, which for a kernel-only entry is `None`. That is deliberate in
/// the production code (gfx902 / gfx909 are APUs and are not on the family
/// list), so `Some(false)` can only come from a row that actually says so.
/// A node alone therefore yields `is_apu == None` and leaves
/// `has_discrete_amd` false -- the entry fires, the disclosure does not, and
/// the scenario fails having planted a host that looks right.
///
/// So the card is planted the way a real mixed host presents one: an `lspci`
/// row, which sets `is_apu: Some(false)` from the marketing name, plus a
/// `location_id` on the node so the membership pass matches the two by PCI
/// address rather than dropping the row as unexposed. The node keeps the
/// discrete target, which is what the membership pass then stamps on the
/// matched row.
///
/// No DRM card and no `amd-smi` are planted deliberately: this entry reads the
/// two kernel parameters, usable RAM and the two topology flags, never a memory
/// figure, so a second *card* under `/sys/class/drm` would only trip the sysfs
/// VRAM fallback's ordinal-ambiguity guard without changing what this check
/// sees. The integrated node carries no `location_id` and so stays a
/// kernel-only entry, keeping `has_apu` exactly as the other scenarios have it.
fn plant_second_discrete_kfd_node(world: &E2eWorld) {
    const DISCRETE_TARGET_VERSION: u32 = 110_000;
    // `pci_dev_id()`: `(bus << 8) | devfn`, so 4352 (0x1100) in domain 0 is
    // `0000:11:00.0` -- the address the `lspci` row below is given.
    const DISCRETE_LOCATION_ID: u32 = 4352;
    const DISCRETE_PCI_ID: &str = "0000:11:00.0";

    let node = simulated_host_root(world).join("sys/class/kfd/kfd/topology/nodes/2");
    std::fs::create_dir_all(&node).expect("failed to create the planted discrete KFD node");
    std::fs::write(
        node.join("properties"),
        format!(
            "cpu_cores_count 0\nsimd_count 256\ngfx_target_version {DISCRETE_TARGET_VERSION}\n\
             domain 0\nlocation_id {DISCRETE_LOCATION_ID}\n"
        ),
    )
    .expect("failed to write the planted discrete KFD node properties");

    // Replaces the empty-bus `lspci` planted by `plant_single_gpu_with_memory`,
    // which still has to succeed and still has to describe no card but this
    // one -- the runner's own GPUs must not reach the report. Navi 31 is named
    // rather than a bare "Device" row because the APU verdict comes off the
    // name: `classify_amd_marketing_name` matches no APU keyword here and
    // returns `(no target, false)`, which is the `Some(false)` this needs.
    rocm_core::fake_executable::write_fake_executable(
        &shared_pool_bin_dir(world).join("lspci"),
        format!(
            "#!/bin/sh\ncat <<'ROCM_E2E_EOF'\n{DISCRETE_PCI_ID} VGA compatible controller \
             [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX] \
             [1002:744c]\nROCM_E2E_EOF\n"
        ),
    )
    .expect("failed to write the fake lspci carrying the discrete card");
}

/// Put a `journalctl` that prints `kernel_log` ahead of the host's own, in the
/// `PATH` directory [`plant_single_gpu_with_memory`] already prepended.
fn plant_fake_journalctl(world: &E2eWorld, kernel_log: &str) {
    let journalctl = shared_pool_bin_dir(world).join("journalctl");
    rocm_core::fake_executable::write_fake_executable(
        &journalctl,
        format!("#!/bin/sh\ncat <<'ROCM_E2E_EOF'\n{kernel_log}\nROCM_E2E_EOF\n"),
    )
    .expect("failed to write the fake journalctl");
}

/// Make *both* kernel-log readers refuse, the way a `kernel.dmesg_restrict=1`
/// host refuses an unprivileged run.
///
/// The probe asks `journalctl -k` first and falls back to `dmesg`, and it is
/// the fallback's **exit status** that separates "read, and empty" from "could
/// not be read at all". A fake that exits 0 printing nothing would therefore
/// plant the clean case and the scenario would be asserting the wrong
/// sentence, so both exit 1 and say why on stderr, as the real commands do.
///
/// Written after [`plant_unified_memory_apu`], which plants a *working*
/// `journalctl` in this same directory: this overwrites it. The order is not
/// incidental and reversing it silently restores the readable log.
///
/// Not an exotic host. `kernel.dmesg_restrict=1` is the Debian, Ubuntu and
/// Fedora default and a container is refused the read even as root, so this is
/// the ordinary outcome for an unprivileged `rocm diagnose` -- and it was the
/// one outcome of the three whose own sentence had no scenario behind it.
fn plant_an_unreadable_kernel_log(world: &E2eWorld) {
    for (command, message) in [
        (
            "journalctl",
            "No journal files were opened due to insufficient permissions.",
        ),
        (
            "dmesg",
            "dmesg: read kernel buffer failed: Operation not permitted",
        ),
    ] {
        rocm_core::fake_executable::write_fake_executable(
            &shared_pool_bin_dir(world).join(command),
            format!("#!/bin/sh\necho '{message}' >&2\nexit 1\n"),
        )
        .unwrap_or_else(|e| panic!("failed to write the refusing fake {command}: {e}"));
    }
}

/// Put the planted machine's environment back on the World for a *second* run.
///
/// `run_rocm_with_scenario_env` takes `command_env` rather than borrowing it, so
/// a scenario that runs the CLI twice gets the real host on the second run
/// unless it re-states the fixture. That is not a detail worth discovering from
/// a mysterious result: without this, the second run of diagnose-128 described
/// the runner instead of the planted APU. diagnose-128 is the only scenario
/// that runs the CLI twice against one planted machine, and so the only caller
/// here.
fn restate_planted_machine_env(world: &mut E2eWorld) {
    world.command_env.push((
        "ROCM_CLI_TEST_HOST_ROOT",
        simulated_host_root(world).into_os_string(),
    ));
    let path = std::env::join_paths(std::iter::once(shared_pool_bin_dir(world)).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

/// The kernel command line for a host that set both parameters, with the page
/// limit given as `pages`.
fn unified_memory_cmdline(pages: u64) -> String {
    format!(
        "BOOT_IMAGE=/boot/vmlinuz root=UUID=00000000-0000-0000-0000-000000000000 ro \
         amdgpu.gttsize={UNIFIED_MEMORY_GTTSIZE_MIB} ttm.pages_limit={pages} quiet splash"
    )
}

/// The `fix-25-apu-unified-memory` entry of the JSON report, or a panic naming
/// what was reported instead.
fn unified_memory_finding(world: &E2eWorld) -> serde_json::Value {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let output = world.cli_output.clone().expect("no diagnose output");
    let report: serde_json::Value = serde_json::from_str(&output)
        .unwrap_or_else(|e| panic!("diagnose did not print JSON ({e}):\n{output}"));
    report["matched"]
        .as_array()
        .unwrap_or_else(|| panic!("the report carries no matched array:\n{output}"))
        .iter()
        .find(|entry| entry["id"] == "fix-25-apu-unified-memory")
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "no unified-memory cause was reported; the report listed {:?}:\n{output}",
                report["matched"]
                    .as_array()
                    .map(|rows| rows.iter().map(|r| r["id"].clone()).collect::<Vec<_>>())
            )
        })
}

/// Every evidence line of a finding, joined.
fn finding_evidence(finding: &serde_json::Value) -> String {
    finding["evidence"]
        .as_array()
        .unwrap_or_else(|| panic!("the finding carries no evidence: {finding:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>()
        .join("\n")
}

/// The `fix.summary` of a finding, or a panic naming the finding that had none.
///
/// Beside [`finding_evidence`] because the two are routinely confused and the
/// confusion is silent: `evidence` is what was *read* on this host, `summary`
/// is what the user is *told to do*, and an assertion aimed at the wrong one
/// simply never matches. Panicking rather than defaulting to `""` is what makes
/// that visible -- an empty default turns a missing summary into whichever
/// `contains` assertion happens to run first.
fn finding_summary(finding: &serde_json::Value) -> String {
    finding["fix"]["summary"]
        .as_str()
        .unwrap_or_else(|| panic!("the finding carries no fix summary: {finding:#}"))
        .to_owned()
}

#[given("an integrated-GPU machine whose GTT aperture and TTM page limit disagree with each other")]
async fn apu_with_inconsistent_memory_limits(world: &mut E2eWorld) {
    plant_unified_memory_apu(
        world,
        &unified_memory_cmdline(UNIFIED_MEMORY_CAPPED_PAGES),
        KERNEL_LOG_WITHOUT_SVM_FAILURE,
    );
}

#[given("an integrated-GPU machine whose GTT aperture and TTM page limit agree")]
async fn apu_with_consistent_memory_limits(world: &mut E2eWorld) {
    plant_unified_memory_apu(
        world,
        &unified_memory_cmdline(UNIFIED_MEMORY_CONSISTENT_PAGES),
        KERNEL_LOG_WITHOUT_SVM_FAILURE,
    );
}

/// The RAM floor, which no other scenario reaches: the planted host elsewhere
/// has 128 GiB.
///
/// 7 GiB is chosen rather than a token small number. It sits in the upper of
/// the two bands below the 8 GiB floor -- above the break-even where three
/// quarters of RAM would still fit under the kernel's ceiling -- so the entry
/// has a figure it *could* name and declines anyway. A host below the
/// break-even is declined by arithmetic and would pass this scenario without
/// the floor existing at all.
///
/// Neither parameter is set, which is the state a small APU is actually in.
#[given("an integrated-GPU machine with too little RAM to be given an aperture")]
async fn apu_with_too_little_ram(world: &mut E2eWorld) {
    plant_unified_memory_apu_with_ram(
        world,
        "BOOT_IMAGE=/boot/vmlinuz root=UUID=00000000-0000-0000-0000-000000000000 ro quiet splash",
        KERNEL_LOG_WITHOUT_SVM_FAILURE,
        SMALL_APU_RAM_KB,
    );
}

/// The same inconsistent pair as diagnose-126, on a host that also carries a
/// discrete AMD card.
///
/// The pair is what makes the entry fire, so the scenario is about the one
/// thing that differs: the two kernel parameters are host-wide and the kernel
/// log is matched by text, so neither can say which GPU a complaint came from,
/// and the report has to disclose that rather than attribute it to the APU.
#[given("an integrated-GPU machine that also carries a discrete AMD card")]
async fn apu_beside_a_discrete_card(world: &mut E2eWorld) {
    plant_unified_memory_apu(
        world,
        &unified_memory_cmdline(UNIFIED_MEMORY_CAPPED_PAGES),
        KERNEL_LOG_WITHOUT_SVM_FAILURE,
    );
    plant_second_discrete_kfd_node(world);
}

#[given("an integrated-GPU machine whose kernel log reports an SVM mapping failure")]
async fn apu_whose_kernel_log_reports_an_svm_failure(world: &mut E2eWorld) {
    // The parameters agree, so the only thing left to carry the finding is the
    // kernel's own line -- without that, this scenario would pass on the
    // inconsistency instead and prove nothing about SVM.
    plant_unified_memory_apu(
        world,
        &unified_memory_cmdline(UNIFIED_MEMORY_CONSISTENT_PAGES),
        &kernel_log_with_svm_failure(),
    );
}

#[given("an integrated-GPU machine whose kernel log cannot be read at all")]
async fn apu_whose_kernel_log_cannot_be_read(world: &mut E2eWorld) {
    // The page limit disagrees with the aperture, so the entry fires on the
    // parameters and there is a finding to read the log verdict off. With the
    // limits agreeing and no log to read, there would correctly be nothing to
    // report at all and the scenario would assert on an absent finding.
    plant_unified_memory_apu(
        world,
        &unified_memory_cmdline(UNIFIED_MEMORY_CAPPED_PAGES),
        KERNEL_LOG_WITHOUT_SVM_FAILURE,
    );
    // Overwrites the readable `journalctl` the line above planted. See
    // `plant_an_unreadable_kernel_log` on why the order matters.
    plant_an_unreadable_kernel_log(world);
}

#[when("the user asks the CLI to diagnose that machine's memory limits, in machine-readable form")]
async fn user_diagnoses_unified_memory(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

// ── A device group the machine cannot name ─────────────────────────

/// The remedy a device-permission failure is diagnosed with.
const DEVICE_PERMISSION_FIX_ID: &str = "fix-4-render-group";

/// A symptom that makes the device-permission cause score on any bare-metal
/// Linux host, so the diagnosis never depends on what is wrong with the runner.
const DEVICE_PERMISSION_SYMPTOM: &str = "unable to open /dev/kfd";

/// The group `stat` prints for an owning id with no entry in the group database,
/// which is the state a container inherits when the device's group exists on the
/// host but not inside it.
#[cfg(unix)]
const UNNAMEABLE_GROUP: &str = "UNKNOWN";

/// The group database the scenario's machine has: the only groups the stand-in
/// `getent` knows, and so the only ones the diagnosis may name. Fixed rather than
/// read from the runner's `/etc/group`, which the scenario's simulated host root
/// does not replace and a lane without a `render` group would otherwise change.
const PLANTED_GROUPS: [(&str, u32); 2] = [("render", 110), ("video", 44)];

/// The text of a stand-in `getent` for `getent group <names>`: print the
/// [`PLANTED_GROUPS`] entries among the names and exit `0` when every name was
/// found, `2` otherwise, as `getent(1)` does. It answers nothing else.
#[cfg(unix)]
fn stand_in_getent_script() -> String {
    use std::fmt::Write as _;

    let mut script =
        String::from("#!/bin/sh\nrc=0\nshift\nfor name in \"$@\"; do\n  case \"$name\" in\n");
    for (name, gid) in PLANTED_GROUPS {
        let _ = writeln!(script, "    {name}) echo '{name}:x:{gid}:' ;;");
    }
    script.push_str("    *) rc=2 ;;\n  esac\ndone\nexit $rc\n");
    script
}

/// Plant a host whose `/dev/kfd` belongs to [`UNNAMEABLE_GROUP`].
///
/// The device is a plain file under the scenario's simulated host root, and a
/// stand-in `stat` answers for that one path, so the premise holds on any Linux
/// lane, GPU or not, and WSL2 included. A stand-in `getent` answers the group
/// lookups from [`PLANTED_GROUPS`], because the diagnosis asks the group database
/// through `PATH` and not through the host root. Every `rocm` call that follows carries
/// the host root through `command_env`; the one made here to prove the premise
/// carries it explicitly.
#[cfg(unix)]
fn plant_device_in_unnameable_group(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    let device = host.join("dev").join("kfd");
    std::fs::create_dir_all(device.parent().expect("the device has a parent"))
        .expect("failed to create the planted /dev");
    std::fs::write(&device, "").expect("failed to plant the device node");

    let real_stat = ["/usr/bin/stat", "/bin/stat"]
        .into_iter()
        .map(std::path::Path::new)
        .find(|candidate| candidate.is_file())
        .expect("no real `stat` binary to hand other calls to");
    let bin = root.join("stat-stand-in");
    std::fs::create_dir_all(&bin).expect("failed to create the stand-in directory");
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("stat"),
        e2e_cucumber::stand_in_stat::stand_in_stat_script(
            &device,
            "crw-rw----",
            "root",
            UNNAMEABLE_GROUP,
            real_stat,
        ),
    )
    .expect("failed to plant the stand-in stat");
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("getent"),
        stand_in_getent_script(),
    )
    .expect("failed to plant the stand-in getent");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");

    // Prove the premise through the CLI's own inspection before relying on it:
    // a stand-in that is not reached, or a binary that ignores the host root,
    // would otherwise let the scenario pass on the runner's real device.
    let host_str = host.to_str().expect("the host root is not UTF-8");
    let path_str = path.to_str().expect("PATH is not UTF-8");
    let (report, _, _) = crate::run_rocm_with_env(
        world,
        &[cmd::EXAMINE, "--json"],
        &[("ROCM_CLI_TEST_HOST_ROOT", host_str), ("PATH", path_str)],
    );
    let json: serde_json::Value = serde_json::from_str(&report)
        .unwrap_or_else(|e| panic!("`examine --json` did not emit valid JSON ({e}):\n{report}"));
    let stated = json
        .get("kfd")
        .and_then(|device| device.get("owner_group"))
        .and_then(serde_json::Value::as_str);
    assert_eq!(
        stated,
        Some(UNNAMEABLE_GROUP),
        "the inspection does not report /dev/kfd as owned by group {UNNAMEABLE_GROUP:?}, so the \
         planted premise did not take:\n{report}"
    );
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
    world.command_env.push(("PATH", path));
}

#[cfg(not(unix))]
fn plant_device_in_unnameable_group(_world: &mut E2eWorld) {
    unreachable!("the stand-in stat is only reached by @requires-os:linux scenarios");
}

#[given("a machine whose GPU device belongs to a group the machine cannot name")]
async fn machine_with_gpu_device_in_unnameable_group(world: &mut E2eWorld) {
    plant_device_in_unnameable_group(world);
}

#[when("the user diagnoses a device-permission failure on that machine")]
async fn user_diagnoses_device_permission_failure(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            cmd::DIAGNOSE,
            "--symptom",
            DEVICE_PERMISSION_SYMPTOM,
            "--top",
            "20",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI declines to name an aperture and says the machine is too small")]
async fn assert_no_aperture_is_offered_below_the_floor(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    // The refusal is the *plan*, so it is read off `fix.summary` and not off
    // `evidence`. The two are different fields with different jobs: `evidence`
    // says what was read on this host -- the parameters, the RAM, the kernel
    // log -- while the summary is what the user is told to do about it, and
    // "no figure is recommended, here is why" is advice rather than a reading.
    // Asserting it on `evidence` passed no matter what the entry recommended.
    let summary = finding_summary(&finding);
    // One decimal, and the literal the user sees. `{:.0}` would round a 7.6 GiB
    // host to "8" next to the 8 GiB floor named in the same sentence.
    assert!(
        summary.contains("reports only 7.0 GiB of usable RAM"),
        "the refusal has to name the figure it is refusing on, to one decimal: {summary}"
    );
    assert!(
        summary.contains("no amdgpu.gttsize is recommended"),
        "and has to say plainly that no figure is offered: {summary}"
    );
    // The upper band's reason. A host this size could fit the three-quarter
    // share under the kernel's ceiling, so telling it the arithmetic forbids
    // one would be untrue -- the margin is why it is declined.
    assert!(
        summary.contains("does fit under that") && summary.contains("only by"),
        "a 7 GiB host is declined on margin, not on arithmetic that cannot work: {summary}"
    );
    let fix = &finding["fix"];
    let commands = fix["commands"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix carries no commands: {fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    assert!(
        !commands.iter().any(|line| line.contains("amdgpu.gttsize=")),
        "a plan that declines to size an aperture must not print one to set: {commands:?}"
    );
    assert_eq!(
        fix["needs_reboot"],
        serde_json::Value::Bool(false),
        "nothing is being changed, so nothing needs a reboot: {fix:#}"
    );
}

#[then("the report says the discrete card may be the one that is complaining")]
async fn assert_discrete_card_ambiguity_is_disclosed(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    assert!(
        evidence.contains("may have come from the discrete card"),
        "the parameters are host-wide and the log is matched by text, so the report must not \
         pin the complaint on the integrated GPU: {evidence}"
    );
}

/// The negative half of the disclosure, which nothing asserted end to end.
///
/// `assert_discrete_card_ambiguity_is_disclosed` only shows the sentence
/// appears when a discrete card is planted; a mutation that emitted it on every
/// host survived every scenario in the suite, because no scenario asked for its
/// absence. This is the scenario that can: diagnose-126's host is the same one
/// in every respect except the second card.
#[then("the report does not blame a discrete card the machine does not have")]
async fn assert_no_discrete_card_ambiguity_is_disclosed(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    assert!(
        !evidence.contains("may have come from the discrete card"),
        "this machine carries one GPU, so there is no other card the complaint could belong to \
         and no ambiguity to disclose: {evidence}"
    );
}

#[then("the report says the kernel log could not be read, rather than that it was clean")]
async fn assert_unreadable_kernel_log_is_disclosed(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    let verdict = evidence
        .lines()
        .find(|line| line.contains("SVM mapping failure"))
        .unwrap_or_else(|| panic!("the log verdict is always stated: {evidence}"));
    assert!(
        verdict.contains("could not be read"),
        "neither reader answered, so the report must say the window was never scanned: {verdict}"
    );
    // The claim being corrected, named as itself: a host whose log nobody could
    // open used to be handed the clean-log sentence, which is a statement about
    // a window that was never read.
    assert!(
        !verdict.contains("would not be seen here"),
        "the clean-log sentence asserts a scan that did not happen: {verdict}"
    );
    assert!(
        !verdict.contains("the last 400 lines"),
        "no window was read, so none may be quoted: {verdict}"
    );
    // And it says what to do about it, for both of the two ways in -- sudo
    // answers the restricted host and does not answer the container.
    assert!(
        verdict.contains("sudo") && verdict.contains("container"),
        "the advice has to cover the case sudo cannot answer: {verdict}"
    );
    // The finding is still the parameters' finding: an unreadable log scores
    // nothing, so it must neither create a verdict nor destroy one.
    let capped_mib = UNIFIED_MEMORY_CAPPED_PAGES / PAGES_PER_MIB;
    assert!(
        evidence.contains(&format!("capped at {capped_mib} MiB")),
        "an unreadable log must not cost the host the finding it does have: {evidence}"
    );
}

#[then("the CLI names the page limit as the ceiling that really applies")]
async fn assert_page_limit_named_as_the_real_ceiling(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    let capped_mib = UNIFIED_MEMORY_CAPPED_PAGES / PAGES_PER_MIB;
    assert!(
        evidence.contains(&format!("capped at {capped_mib} MiB")),
        "the aperture the host asked for is {UNIFIED_MEMORY_GTTSIZE_MIB} MiB and the page limit \
         allows {capped_mib} MiB; the evidence has to name the smaller one, because \"both \
         parameters are set\" is what the user already believes: {evidence}"
    );
    assert!(
        evidence.contains(&format!("ttm.pages_limit={UNIFIED_MEMORY_CAPPED_PAGES}"))
            && evidence.contains(&format!("amdgpu.gttsize={UNIFIED_MEMORY_GTTSIZE_MIB}")),
        "both parameters have to be quoted back as the machine has them: {evidence}"
    );
}

#[then("the CLI offers a consistent pair sized to usable RAM, needing sudo and a reboot")]
async fn assert_sized_pair_is_offered(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let fix = &finding["fix"];
    let commands = fix["commands"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix carries no commands: {fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    // Three quarters of the planted 128 GiB, and a page limit derived from it,
    // so the pair the CLI prints cannot itself be inconsistent.
    assert!(
        commands.contains(&format!(
            "amdgpu.gttsize={UNIFIED_MEMORY_GTTSIZE_MIB} ttm.pages_limit={UNIFIED_MEMORY_CONSISTENT_PAGES}"
        )),
        "the plan must offer a pair sized to the machine's {} GiB of RAM: {commands}",
        UNIFIED_MEMORY_RAM_KB / 1024 / 1024
    );
    assert_eq!(fix["needs_sudo"], serde_json::Value::Bool(true), "{fix:#}");
    assert_eq!(
        fix["needs_reboot"],
        serde_json::Value::Bool(true),
        "{fix:#}"
    );
    // A reboot is the only thing that makes the change real, so the check has
    // to read the parameter back off the booted kernel rather than assert that
    // an editor exited.
    let verify = fix["verify"].as_str().unwrap_or_default();
    assert!(
        verify.contains("/proc/cmdline") && verify.contains("gttsize"),
        "the verify step has to re-read the parameter after the reboot: {verify}"
    );
}

#[then("the BIOS carve-out is given as advice rather than as a command to run")]
async fn assert_bios_carve_out_is_advice(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let fix = &finding["fix"];
    let notes = fix["notes"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix carries no notes: {fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        notes.contains("UMA Frame Buffer Size"),
        "the carve-out is a firmware setting, so the advice has to name what to look for in the \
         UEFI setup: {notes}"
    );
    let commands = fix["commands"]
        .as_array()
        .unwrap_or_else(|| panic!("the fix carries no commands: {fix:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    assert!(
        !commands
            .iter()
            .any(|line| line.to_lowercase().contains("bios")
                || line.to_lowercase().contains("carve-out")),
        "nobody can run a firmware setting, so it must not appear among the commands: \
         {commands:?}"
    );
}

#[then("no unified-memory cause is reported for that machine")]
async fn assert_no_unified_memory_cause(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "diagnose is a query and exits 0");
    let output = world.cli_output.clone().expect("no diagnose output");
    let report: serde_json::Value = serde_json::from_str(&output)
        .unwrap_or_else(|e| panic!("diagnose did not print JSON ({e}):\n{output}"));
    let matched = report["matched"]
        .as_array()
        .unwrap_or_else(|| panic!("the report carries no matched array:\n{output}"));
    assert!(
        matched
            .iter()
            .all(|entry| entry["id"] != "fix-25-apu-unified-memory"),
        "a machine whose two limits agree, with nothing in its kernel log, is correctly \
         configured and must not be told otherwise:\n{output}"
    );
}

#[then("the CLI reports the kernel's own SVM mapping failure as the cause")]
async fn assert_svm_failure_is_reported(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    assert!(
        evidence.contains("SVM mapping failed, exceeds resident system memory limit"),
        "the kernel line itself is the evidence, so it has to be quoted: {evidence}"
    );
    assert!(
        finding["score"].as_i64().unwrap_or_default() >= 50,
        "the driver's own refusal is a cause, not a hint: {finding:#}"
    );
}

#[when("that machine's kernel log no longer carries the failure, and the CLI is asked again")]
async fn user_diagnoses_the_same_machine_with_the_failure_gone(world: &mut E2eWorld) {
    // The same machine, so the two answers are compared on one host rather than
    // across lanes.
    plant_fake_journalctl(world, KERNEL_LOG_WITHOUT_SVM_FAILURE);
    // And a page limit that disagrees, so there is still a finding to read the
    // log verdict off: with the limits agreeing and the failure gone there is
    // correctly nothing to report at all.
    std::fs::write(
        simulated_host_root(world).join("proc/cmdline"),
        format!("{}\n", unified_memory_cmdline(UNIFIED_MEMORY_CAPPED_PAGES)),
    )
    .expect("failed to rewrite the planted /proc/cmdline");
    restate_planted_machine_env(world);

    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the report says only that the recent log was read, not that the machine never failed")]
async fn assert_absent_svm_failure_is_qualified(world: &mut E2eWorld) {
    let finding = unified_memory_finding(world);
    let evidence = finding_evidence(&finding);
    assert!(
        !evidence.contains("SVM mapping failed, exceeds resident"),
        "the failure was removed from the log, so nothing may still quote it: {evidence}"
    );
    let verdict = evidence
        .lines()
        .find(|line| line.contains("SVM mapping failure"))
        .unwrap_or_else(|| panic!("the log verdict is always stated: {evidence}"));
    assert!(
        verdict.contains("recent kernel log") && verdict.contains("would not be seen here"),
        "\"no SVM failures\" and \"none in the window that was read\" are different answers, and \
         only the second one is true: {verdict}"
    );
}

#[then("every group named in the remedy exists on the machine")]
async fn assert_named_groups_exist(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let cause = cause_block(output, DEVICE_PERMISSION_FIX_ID).join("\n");
    assert!(
        !cause.is_empty(),
        "the symptom did not produce the `{DEVICE_PERMISSION_FIX_ID}` cause:\n{output}"
    );
    let command = e2e_cucumber::usermod_groups::usermod_line(&cause)
        .unwrap_or_else(|| panic!("the diagnosis proposed no group command:\n{cause}"));
    let proposed = e2e_cucumber::usermod_groups::groups_in_usermod_command(command);
    // An empty either side makes the check below vacuous: no proposed groups
    // means nothing is tested, and no known groups means everything is reported
    // unknown. Both are harness read failures, not a verdict on the product.
    assert!(
        !proposed.is_empty(),
        "no group names could be read out of the proposed command, so nothing was checked:\n  \
         {command}"
    );
    let known: Vec<&str> = PLANTED_GROUPS.iter().map(|(name, _)| *name).collect();
    let unknown: Vec<&String> = proposed
        .iter()
        .filter(|group| !known.contains(&group.as_str()))
        .collect();
    // A command naming a group that does not exist cannot work, and gives the
    // user no way to see why.
    assert!(
        unknown.is_empty(),
        "the remedy tells the user to join {unknown:?}, which the planted group database \
         ({known:?}) does not hold:\n  {command}"
    );
}

// ── An AMD GPU beside an NVIDIA one (diagnose-106 to diagnose-110) ─────

/// The catalog entry for a CUDA device list reaching ROCm programs on a
/// machine with an AMD and an NVIDIA GPU.
const MIXED_VENDOR_FIX_ID: &str = "fix-26-mixed-vendor-gpus";

/// The CUDA device list these scenarios set.
const MIXED_VENDOR_CUDA_LIST: &str = "1";

/// The GPU-visibility variables the simulated machine's `rocm` runs start
/// without, so the runner's own values cannot leak in. Each scenario then sets
/// the ones it is about.
const GPU_VISIBILITY_VARIABLES: [&str; 3] = [
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
];

/// Plants the simulated machine and sets `vars` for its `rocm` runs.
///
/// An `lspci` that lists an NVIDIA card and a discrete AMD card, and with
/// `apu` an AMD APU too, goes ahead of any real one on PATH, and an empty host
/// root stands in for `/sys`, so no KFD node of the runner's is read and a WSL2
/// runner is examined as Linux. `rocminfo` is not replaced, so a runner with an
/// AMD GPU can add it, which changes nothing these scenarios read.
fn plant_mixed_vendor_machine(world: &mut E2eWorld, apu: bool, vars: &[(&'static str, &str)]) {
    let root = simulated_host_root(world);
    std::fs::create_dir_all(&root).expect("failed to create the planted host root");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.clone().into()));
    let bin = root.with_file_name("mixed-vendor-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    let apu_line = if apu {
        "echo '0000:c5:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Phoenix1 [Radeon 780M] [1002:15bf] (rev c1)'\n"
    } else {
        ""
    };
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("lspci"),
        format!(
            "#!/bin/sh\n\
             echo '0000:01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3090] [10de:2204] (rev a1)'\n\
             echo '0000:03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070 XT] [1002:7550] (rev c0)'\n\
             {apu_line}"
        ),
    )
    .expect("failed to write the fake lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
    for (name, value) in vars {
        world.command_env.push((*name, (*value).into()));
    }
}

#[given("a machine with an AMD GPU and an NVIDIA GPU, with a CUDA device list set and no HIP one")]
async fn mixed_vendor_machine_with_cuda_list(world: &mut E2eWorld) {
    plant_mixed_vendor_machine(
        world,
        false,
        &[("CUDA_VISIBLE_DEVICES", MIXED_VENDOR_CUDA_LIST)],
    );
}

#[given(
    "a machine with an AMD APU, an AMD discrete GPU and an NVIDIA GPU, with a CUDA device list set and no HIP one"
)]
async fn mixed_vendor_machine_with_apu_and_cuda_list(world: &mut E2eWorld) {
    plant_mixed_vendor_machine(
        world,
        true,
        &[("CUDA_VISIBLE_DEVICES", MIXED_VENDOR_CUDA_LIST)],
    );
}

#[given(
    "a machine with an AMD GPU and an NVIDIA GPU, with CUDA_VISIBLE_DEVICES set empty and no HIP one"
)]
async fn mixed_vendor_machine_with_empty_cuda_list(world: &mut E2eWorld) {
    plant_mixed_vendor_machine(world, false, &[("CUDA_VISIBLE_DEVICES", "")]);
}

#[given(
    "a machine with an AMD APU, an AMD discrete GPU and an NVIDIA GPU, with HIP_VISIBLE_DEVICES set empty"
)]
async fn mixed_vendor_machine_with_apu_and_empty_hip_list(world: &mut E2eWorld) {
    plant_mixed_vendor_machine(world, true, &[("HIP_VISIBLE_DEVICES", "")]);
}

#[when("the user asks the CLI to diagnose that simulated machine, in machine-readable form")]
async fn user_diagnoses_mixed_vendor_machine_json(world: &mut E2eWorld) {
    diagnose_mixed_vendor_machine(world, None).await;
}

#[when(
    expr = "the user pastes {string} into a diagnosis of that simulated machine, in machine-readable form"
)]
async fn user_pastes_into_mixed_vendor_diagnosis(world: &mut E2eWorld, symptom: String) {
    diagnose_mixed_vendor_machine(world, Some(&symptom)).await;
    // Kept, as `user_diagnoses_json`'s symptom is, for a later text run.
    world.model_name = Some(symptom);
}

/// Diagnoses the planted machine, with `symptom` when given, and keeps the
/// inspection for the premise checks.
async fn diagnose_mixed_vendor_machine(world: &mut E2eWorld, symptom: Option<&str>) {
    let mut args = vec![cmd::DIAGNOSE, "--json", "--top", "20"];
    let flag = symptom.map(|text| format!("--symptom={text}"));
    if let Some(flag) = &flag {
        args.push(flag);
    }
    let (stdout, stderr, rc) = run_on_the_planted_machine(world, &args, &[]).await;
    let (examined, _, _) = run_on_the_planted_machine(world, &[cmd::EXAMINE, "--json"], &[]).await;
    world.cli_output = Some(stdout);
    world.cli_outputs = Some(vec![examined]);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Runs `rocm` on the planted machine, without the variables named in `drop`.
///
/// Not `run_rocm_with_scenario_env`, which can set a variable but not remove
/// one: the run starts without every GPU-visibility variable and then gets the
/// planted ones. The planted environment is read, not drained, so a later step
/// can run on the same machine.
///
/// Waited for on a blocking thread, as `run_rocm_with_scenario_env_off_executor`
/// is: `rocm diagnose` and `rocm examine` probe the host for seconds each, and a
/// synchronous wait on the one executor the suite is polled on starves the
/// dashboard scenarios running beside these, whose steps then time out unpolled.
async fn run_on_the_planted_machine(
    world: &mut E2eWorld,
    args: &[&str],
    drop: &[&str],
) -> (String, String, i32) {
    let binary = crate::rocm_binary();
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(args);
    world.isolate_cmd(&mut cmd);
    for name in GPU_VISIBILITY_VARIABLES {
        cmd.env_remove(name);
    }
    for (name, value) in &world.command_env {
        if !drop.contains(name) {
            cmd.env(name, value);
        }
    }
    let output = tokio::task::spawn_blocking(move || cmd.output())
        .await
        .unwrap_or_else(|e| panic!("the thread running {binary} failed: {e}"))
        .unwrap_or_else(|e| panic!("failed to run {binary}: {e}"));
    crate::scenario_command_result(world, args, &output)
}

/// The inspection taken beside the diagnosis, as JSON.
fn mixed_vendor_inspection(world: &E2eWorld) -> (serde_json::Value, String) {
    let examined = world
        .cli_outputs
        .as_ref()
        .and_then(|outputs| outputs.first())
        .expect("the When step keeps the inspection")
        .clone();
    let e = serde_json::from_str(&examined)
        .unwrap_or_else(|err| panic!("`rocm examine --json` is not JSON ({err}):\n{examined}"));
    (e, examined)
}

/// Asserts that the inspection taken beside the diagnosis saw the planted
/// machine: an NVIDIA GPU, an AMD GPU, and `cuda` as the CUDA device list.
/// Without it, a scenario expecting no entry would also pass on a machine the
/// stand-in `lspci` never reached.
fn assert_examined_as_mixed_vendor(world: &E2eWorld, cuda: &str) {
    assert_examined_cards(world);
    let (e, examined) = mixed_vendor_inspection(world);
    assert_eq!(
        e.pointer("/env/CUDA_VISIBLE_DEVICES")
            .and_then(serde_json::Value::as_str),
        Some(cuda),
        "the inspection must read the CUDA device list the scenario set:\n{examined}"
    );
}

/// Asserts that the inspection saw the stand-in `lspci`'s NVIDIA and AMD cards.
fn assert_examined_cards(world: &E2eWorld) {
    let (e, examined) = mixed_vendor_inspection(world);
    assert_eq!(
        e.get("has_nvidia_gpu"),
        Some(&serde_json::Value::Bool(true)),
        "the stand-in lspci's NVIDIA card was not seen:\n{examined}"
    );
    assert!(
        e.get("gpus")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|gpus| gpus
                .iter()
                .any(|g| g.get("is_amd") == Some(&serde_json::Value::Bool(true)))),
        "the stand-in lspci's AMD card was not seen:\n{examined}"
    );
}

#[then("the CLI lists the CUDA device list reaching HIP as advice, not as a cause")]
async fn assert_mixed_vendor_advice_listed(world: &mut E2eWorld) {
    assert_examined_as_mixed_vendor(world, MIXED_VENDOR_CUDA_LIST);
    assert_eq!(
        world.cli_rc,
        Some(0),
        "diagnose should exit 0 (it is a query)"
    );
    let (report, output) = parsed_diagnosis(world);
    let threshold = report
        .get("min_score_for_match")
        .and_then(serde_json::Value::as_i64)
        .expect("diagnose JSON must publish its match threshold");
    let entry = find_matched(&report, MIXED_VENDOR_FIX_ID, &output);
    let score = entry
        .get("score")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_else(|| panic!("the entry must carry a score:\n{output}"));
    // Advice: with no error pasted, it says what HIP reads and never claims to
    // have found the cause, so it stays below the threshold the report
    // publishes.
    assert!(
        0 < score && score < threshold,
        "{MIXED_VENDOR_FIX_ID} is advice and must score below {threshold}, got {score}:\n{output}"
    );
    let evidence = entry
        .get("evidence")
        .map(ToString::to_string)
        .unwrap_or_default();
    // The value the scenario set, named back: the user has to see which
    // variable and which list the CLI read, or the advice cannot be checked.
    assert!(
        evidence.contains(&format!("CUDA_VISIBLE_DEVICES={MIXED_VENDOR_CUDA_LIST}")),
        "the evidence must name the CUDA list that reaches HIP:\n{output}"
    );
}

#[then(expr = "the CLI reports the CUDA device list {string} as the established cause")]
async fn assert_mixed_vendor_cause_established(world: &mut E2eWorld, cuda: String) {
    assert_examined_as_mixed_vendor(world, &cuda);
    assert_established_cause(
        world,
        MIXED_VENDOR_FIX_ID,
        "CUDA device list confirmed by the pasted error",
    );
    let (report, output) = parsed_diagnosis(world);
    assert_eq!(
        report.get("has_match"),
        Some(&serde_json::Value::Bool(true)),
        "a confirmed cause sets has_match:\n{output}"
    );
    let evidence = find_matched(&report, MIXED_VENDOR_FIX_ID, &output)
        .get("evidence")
        .map(ToString::to_string)
        .expect("the cause must carry its evidence");
    // The list the scenario planted, named back, or the empty one described.
    let named = if cuda.is_empty() {
        "CUDA_VISIBLE_DEVICES is set but empty".to_owned()
    } else {
        format!("CUDA_VISIBLE_DEVICES={cuda}")
    };
    assert!(
        evidence.contains(&named),
        "the cause's evidence must say `{named}`:\n{output}"
    );
}

#[then("the text report names its fix as the next step")]
async fn assert_mixed_vendor_text_names_the_fix(world: &mut E2eWorld) {
    let symptom = world
        .model_name
        .clone()
        .expect("the When step keeps the pasted symptom");
    let flag = format!("--symptom={symptom}");
    let (text, stderr, rc) =
        run_on_the_planted_machine(world, &[cmd::DIAGNOSE, "--top", "20", &flag], &[]).await;
    assert_eq!(rc, 0, "diagnose should exit 0 (it is a query):\n{stderr}");
    assert!(
        text.contains(&format!("Next step: run `rocm fix {MIXED_VENDOR_FIX_ID}`")),
        "a confirmed cause at high confidence must be the next step:\n{text}"
    );
}

#[then("once CUDA_VISIBLE_DEVICES is unset the entry is no longer listed")]
async fn assert_mixed_vendor_gone_once_unset(world: &mut E2eWorld) {
    // What the plan's last note promises, on the same planted machine.
    let (stdout, stderr, rc) = run_on_the_planted_machine(
        world,
        &[cmd::DIAGNOSE, "--json", "--top", "20"],
        &["CUDA_VISIBLE_DEVICES"],
    )
    .await;
    assert_eq!(rc, 0, "diagnose should exit 0 (it is a query):\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|err| panic!("`rocm diagnose --json` is not JSON ({err}):\n{stdout}"));
    let listed = report
        .get("matched")
        .and_then(serde_json::Value::as_array)
        .expect("the report carries a `matched` array")
        .iter()
        .any(|d| d.get("id").and_then(serde_json::Value::as_str) == Some(MIXED_VENDOR_FIX_ID));
    assert!(
        !listed,
        "with CUDA_VISIBLE_DEVICES unset, {MIXED_VENDOR_FIX_ID} must not be listed:\n{stdout}"
    );
}

#[then("the fix named for it prints a plan that takes the list away from ROCm programs")]
async fn assert_mixed_vendor_fix_unsets_the_list(world: &mut E2eWorld) {
    let (report, output) = parsed_diagnosis(world);
    let fix_id = find_matched(&report, MIXED_VENDOR_FIX_ID, &output)
        .pointer("/fix/fix_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("the listed entry must name a fix id:\n{output}"))
        .to_owned();
    // Against the same simulated host: on a WSL2 runner an unrooted `rocm fix`
    // reads the host as WSL2, where this entry does not apply (diagnose-40 says
    // the same of its own entry), so `assert_fix_is_printable_here` cannot be
    // used as it stands.
    let (fix_output, fix_stderr, rc) =
        run_on_the_planted_machine(world, &[cmd::FIX, &fix_id], &[]).await;
    assert_eq!(
        rc,
        0,
        "{}",
        e2e_cucumber::cli_failure_report(&[cmd::FIX, &fix_id], rc, &fix_output, &fix_stderr)
    );
    assert!(
        fix_output.to_lowercase().contains("print-only"),
        "{fix_id} only prints its plan, and must say so:\n{fix_output}"
    );
    let commands = printed_commands(&fix_output);
    for line in [
        "unset CUDA_VISIBLE_DEVICES",
        "Remove-Item Env:CUDA_VISIBLE_DEVICES",
    ] {
        assert!(
            commands.contains(&line),
            "`rocm fix {fix_id}` must print `{line}` under `Commands:`:\n{fix_output}"
        );
    }
}

#[then("the integrated-GPU entry does not say the runtime sees both AMD GPUs")]
async fn assert_igpu_entry_counts_the_cuda_list(world: &mut E2eWorld) {
    assert_examined_cards(world);
    let (e, examined) = mixed_vendor_inspection(world);
    assert!(
        GPU_VISIBILITY_VARIABLES
            .iter()
            .any(|name| e.pointer(&format!("/env/{name}")).is_some()),
        "the inspection must read the visibility variable the scenario set:\n{examined}"
    );
    assert_eq!(
        e.get("has_apu"),
        Some(&serde_json::Value::Bool(true)),
        "the stand-in lspci's APU was not seen:\n{examined}"
    );
    let (report, output) = parsed_diagnosis(world);
    let evidence = find_matched(&report, "fix-9-igpu-dgpu", &output)
        .get("evidence")
        .map(ToString::to_string)
        .unwrap_or_default();
    // A visibility variable HIP reads, even an empty one, narrows what it
    // sees, so it does not see both AMD GPUs.
    assert!(
        !evidence.contains(IGPU_BOTH_GPUS_VISIBLE_EVIDENCE),
        "with a visibility variable set, fix-9 must not say the runtime sees both GPUs:\n{output}"
    );
}

// ── A project's own Python environment (ROCMAI-915) ────────────────

/// The folder of the project environment a scenario plants, under the isolated
/// root, unless a step planted it elsewhere.
fn project_python_env(world: &E2eWorld) -> std::path::PathBuf {
    if let Some(env) = &world.project_python_env {
        return env.clone();
    }
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        // A space, as in a user's "My Projects" folder: a command naming this
        // path must quote it.
        .join("my project")
        .join(".venv")
}

#[given("a machine with an AMD GPU planted in its kernel topology")]
async fn machine_with_a_planted_amd_gpu(world: &mut E2eWorld) {
    plant_amd_gpu_in_kernel_topology(world, false);
}

#[given(
    "a machine with an AMD GPU planted in its kernel topology and an NVIDIA GPU on its PCI bus"
)]
async fn machine_with_a_planted_amd_gpu_and_an_nvidia_card(world: &mut E2eWorld) {
    plant_amd_gpu_in_kernel_topology(world, true);
}

#[given(
    "a second AMD GPU that ROCm has no build for planted beside it, with the HIP device list set to pick one"
)]
async fn a_second_amd_gpu_with_no_rocm_build_behind_a_device_list(world: &mut E2eWorld) {
    // gfx90c (`gfx_target_version` 90012), which has no ROCm torch to install,
    // beside the gfx1100 of the machine planted before this step.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let node = root.join("host-root/sys/class/kfd/kfd/topology/nodes/2");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 56\ngfx_target_version 90012\n",
    )
    .expect("failed to write planted KFD node properties");
    world.command_env.push(("HIP_VISIBLE_DEVICES", "1".into()));
}

fn plant_amd_gpu_in_kernel_topology(world: &mut E2eWorld, nvidia: bool) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // One GPU node in the kernel topology, gfx1100 (`gfx_target_version
    // 110000`), so the examination sees an AMD GPU on every runner: the CPU
    // torch is only a finding beside one.
    let node = root.join("host-root/sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 96\ngfx_target_version 110000\n",
    )
    .expect("failed to write planted KFD node properties");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.join("host-root").into()));
    // A PCI bus ahead of any real one, so the runner's own cards stay out of the
    // examination: empty, or with one NVIDIA card (the AMD one is read from the
    // kernel topology above).
    let bin = root.join("project-env-gpu-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    let nvidia_card = if nvidia {
        "echo '0000:01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3090] [10de:2204] (rev a1)'\n"
    } else {
        "exit 0\n"
    };
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("lspci"),
        format!("#!/bin/sh\n{nvidia_card}"),
    )
    .expect("failed to write the fake lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[given("a project Python environment whose torch is a CPU-only build")]
async fn project_env_with_a_cpu_only_torch(world: &mut E2eWorld) {
    // A CPU-only wheel has no HIP and no CUDA version and loads no HIP library.
    plant_project_interpreter_answering(
        world,
        r#"{"ok":true,"version":"2.9.0+cpu","hip":null,"cuda":null,"is_available":false,"device_count":0,"arch_list":[],"directml":false,"hip_library":null}"#,
    );
}

#[given(
    "a project Python environment whose torch is a CPU-only build, kept in the CLI's own data folder"
)]
async fn project_env_in_the_data_folder(world: &mut E2eWorld) {
    // Where the CLI keeps its own managed environments.
    world.project_python_env = Some(world.app_paths().data_dir.join("venv"));
    project_env_with_a_cpu_only_torch(world).await;
}

#[given(
    "a project Python environment whose torch is a CPU-only build, kept under the engine environments' root"
)]
async fn project_env_under_the_engine_environments_root(world: &mut E2eWorld) {
    // A root outside the data folder, so only the variable that names it makes
    // the environment the CLI's.
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("engine-envs");
    world.project_python_env = Some(root.join("vllm").join("venv"));
    world
        .command_env
        .push((rocm_core::ENGINE_ENVS_ROOT_ENV, root.into_os_string()));
    project_env_with_a_cpu_only_torch(world).await;
}

#[given("a project Python environment whose torch is a CUDA build")]
async fn project_env_with_a_cuda_torch(world: &mut E2eWorld) {
    plant_project_interpreter_answering(
        world,
        r#"{"ok":true,"version":"2.9.0+cu126","hip":null,"cuda":"12.6","is_available":false,"device_count":0,"arch_list":[],"directml":false,"hip_library":null}"#,
    );
}

#[given(
    "a project Python environment whose torch is a CPU-only build with torch-directml beside it"
)]
async fn project_env_with_a_directml_torch(world: &mut E2eWorld) {
    plant_project_interpreter_answering(
        world,
        r#"{"ok":true,"version":"2.4.1","hip":null,"cuda":null,"is_available":false,"device_count":0,"arch_list":[],"directml":true,"hip_library":null}"#,
    );
}

/// A stand-in interpreter that answers the CLI's torch probe with `answer`. It
/// sits where a venv keeps its interpreter, so `--python` is given the folder.
fn plant_project_interpreter_answering(world: &mut E2eWorld, answer: &str) {
    let python = rocm_core::runtime_python_executable_in_env(&project_python_env(world));
    std::fs::create_dir_all(python.parent().expect("a bin dir"))
        .expect("failed to create the project environment");
    assert!(!answer.contains('\''), "the answer is single-quoted below");
    rocm_core::fake_executable::write_fake_executable(
        &python,
        format!("#!/bin/sh\nprintf '%s' '{answer}'\n"),
    )
    .expect("failed to write the project interpreter");
}

#[given(
    "a project Python environment in a folder with a non-ASCII name, whose torch is a CPU-only build"
)]
async fn project_env_in_a_non_ascii_folder(world: &mut E2eWorld) {
    // An accented user or project name, as a home folder on Windows often has.
    world.project_python_env = Some(
        world
            .isolated_root
            .as_ref()
            .expect("no isolated root")
            .path()
            .join(NON_ASCII_FOLDER)
            .join(".venv"),
    );
    project_env_with_a_cpu_only_torch(world).await;
}

/// The non-ASCII folder diagnose-116 to diagnose-118 plant their environment
/// or ROCm install in, and how `rocm diagnose` spells it in ASCII. The space
/// makes a command that leaves the folder unquoted split it in two.
const NON_ASCII_FOLDER: &str = "my proj\u{e9}t";
const NON_ASCII_FOLDER_ESCAPED: &str = "my proj\\u{e9}t";

/// What a run of `rocm diagnose` printed, both streams, must be ASCII
/// (ROCMAI-543).
fn assert_printed_ascii(world: &E2eWorld) {
    let stdout = world.cli_output.as_ref().expect("no diagnose output");
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    assert_eq!(world.cli_rc, Some(0), "{stdout}\n{stderr}");
    assert!(stdout.is_ascii(), "stdout is not ASCII:\n{stdout}");
    assert!(stderr.is_ascii(), "stderr is not ASCII:\n{stderr}");
}

#[then(
    "the report names that environment's interpreter with the non-ASCII letter escaped, and prints only ASCII"
)]
async fn assert_non_ascii_env_reported_in_ascii(world: &mut E2eWorld) {
    assert_printed_ascii(world);
    let stdout = world.cli_output.as_ref().expect("no diagnose output");
    let python = rocm_core::runtime_python_executable_in_env(&project_python_env(world))
        .display()
        .to_string()
        .replace(NON_ASCII_FOLDER, NON_ASCII_FOLDER_ESCAPED);
    assert!(
        stdout.starts_with(&format!("Python environment: {python} (from --python)\n")),
        "{stdout}"
    );
}

#[then(
    "the CLI names the command that diagnoses the activated environment through VIRTUAL_ENV, and prints only ASCII"
)]
async fn assert_non_ascii_env_hint_names_the_variable(world: &mut E2eWorld) {
    assert_printed_ascii(world);
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    let command = stderr
        .lines()
        .find(|line| line.contains("rocm diagnose --python"))
        .and_then(|line| line.split('`').nth(1))
        .unwrap_or_else(|| panic!("no `rocm diagnose --python` command on stderr:\n{stderr}"));
    assert_eq!(
        shlex::split(command),
        Some(
            ["rocm", cmd::DIAGNOSE, "--python", "$VIRTUAL_ENV"]
                .map(str::to_owned)
                .to_vec()
        ),
        "{stderr}"
    );
    // Pasted into the shell the environment is activated in, the argument
    // expands to the environment's folder, which diagnose-116 shows `--python`
    // reads. A single-quoted `'$VIRTUAL_ENV'` splits the same way above and
    // would not expand.
    let argument = command
        .strip_prefix("rocm diagnose --python ")
        .unwrap_or_else(|| panic!("the command names something else: {command}"));
    let env = project_python_env(world);
    let expanded = std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("printf '%s' {argument}"))
        .env("VIRTUAL_ENV", &env)
        .output()
        .expect("failed to run sh");
    assert_eq!(
        std::ffi::OsStr::new(&String::from_utf8_lossy(&expanded.stdout).into_owned()),
        env.as_os_str(),
        "{command}"
    );
    assert!(stderr.contains(NON_ASCII_FOLDER_ESCAPED), "{stderr}");
}

#[when("the user diagnoses this machine for that Python environment")]
async fn user_diagnoses_project_python_env(world: &mut E2eWorld) {
    let env = project_python_env(world).display().to_string();
    // `--top 30` so the cause is read wherever the planted machine's other
    // findings rank it.
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--python", &env, "--top", "30"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[given("the user has activated that Python environment")]
async fn user_activated_project_python_env(world: &mut E2eWorld) {
    // What `source <env>/bin/activate` exports for the CLI to read: the
    // environment's folder, and its interpreters first on PATH, ahead of any
    // PATH an earlier step set.
    let env = project_python_env(world);
    let bin = rocm_core::runtime_python_executable_in_env(&env)
        .parent()
        .expect("a bin dir")
        .to_path_buf();
    let earlier = world
        .command_env
        .iter()
        .rposition(|(key, _)| *key == "PATH")
        .map(|at| world.command_env.remove(at).1)
        .or_else(|| std::env::var_os("PATH"))
        .unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&earlier)))
        .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
    world
        .command_env
        .push(("VIRTUAL_ENV", env.into_os_string()));
}

#[when("the user diagnoses this machine for a Python environment that does not exist")]
async fn user_diagnoses_missing_python_env(world: &mut E2eWorld) {
    let missing = project_python_env(world).display().to_string();
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--python", &missing]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the CLI refuses, naming the path where it found no Python interpreter")]
async fn assert_missing_python_env_refused(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    assert_ne!(world.cli_rc, Some(0), "{stderr}");
    let missing = project_python_env(world).display().to_string();
    assert!(
        stderr.contains("--python: no Python interpreter at") && stderr.contains(&missing),
        "{stderr}"
    );
    // Nothing was diagnosed in its place.
    let stdout = world.cli_output.as_ref().expect("no diagnose output");
    assert!(stdout.trim().is_empty(), "{stdout}");
}

#[when(regex = r"^the user names a Python environment together with (--distro|--report)$")]
async fn user_names_python_env_with(world: &mut E2eWorld, other: String) {
    let missing = project_python_env(world).display().to_string();
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &[cmd::DIAGNOSE, "--python", &missing, &other]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then(
    regex = r"^the CLI refuses it as a usage error naming --python and (--distro|--report), before the path is looked at$"
)]
async fn assert_python_env_refused_with(world: &mut E2eWorld, other: String) {
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    // clap's usage-error exit code, not a refusal from reading the path.
    assert_eq!(world.cli_rc, Some(rocm_core::exit_code::USAGE), "{stderr}");
    assert!(
        stderr.contains("cannot be used with")
            && stderr.contains("--python")
            && stderr.contains(&other),
        "{stderr}"
    );
    assert!(
        !stderr.contains("no Python interpreter at"),
        "the path was looked at before the conflict was refused: {stderr}"
    );
    let stdout = world.cli_output.as_ref().expect("no diagnose output");
    assert!(stdout.trim().is_empty(), "{stdout}");
}

#[then(
    "the report opens with that environment's interpreter, named by --python, and its CPU-only torch"
)]
async fn assert_report_opens_with_the_project_env(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "{output}\n{:?}", world.cli_stderr);
    let python = rocm_core::runtime_python_executable_in_env(&project_python_env(world));
    let expected = format!(
        "Python environment: {} (from --python)\n  torch: 2.9.0+cpu -- a CPU-only build\n  \
         HIP runtime library loaded: none found\n",
        python.display()
    );
    assert!(output.starts_with(&expected), "{output}");
}

#[then("the report does not describe the activated environment as a project environment")]
async fn assert_report_ignores_the_activated_env(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "{output}\n{:?}", world.cli_stderr);
    assert!(!output.starts_with("Python environment:"), "{output}");
    // The check kept for a project environment's torch does not fire, though
    // the PATH probe read this CPU-only one beside the planted AMD GPU.
    assert!(
        !output.contains("is a CPU-only build: it runs on the CPU"),
        "{output}"
    );
}

#[then("the CLI does not suggest diagnosing the activated environment with --python")]
async fn assert_no_activated_env_hint(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    // The diagnosis ran to its report, so the missing note is not a run that
    // stopped before it would have printed one.
    let stdout = world.cli_output.as_ref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "{stdout}\n{stderr}");
    assert!(!stdout.trim().is_empty(), "no report on stdout:\n{stderr}");
    assert!(!stderr.contains("rocm diagnose --python"), "{stderr}");
}

#[then("the CLI names the command that diagnoses the activated environment, ready to paste")]
async fn assert_activated_env_hint(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_ref().expect("no diagnose stderr");
    let env = project_python_env(world).display().to_string();
    let command = stderr
        .lines()
        .find(|line| line.contains("rocm diagnose --python"))
        .and_then(|line| line.split('`').nth(1))
        .unwrap_or_else(|| panic!("no `rocm diagnose --python` command on stderr:\n{stderr}"));
    assert_eq!(
        shlex::split(command),
        Some(
            ["rocm", cmd::DIAGNOSE, "--python", env.as_str()]
                .map(str::to_owned)
                .to_vec()
        ),
        "{stderr}"
    );
}

#[then(
    "the wheel mismatch cause names the CPU-only torch and says to reinstall with the interpreter --python named"
)]
async fn assert_wheel_cause_names_the_cpu_torch(world: &mut E2eWorld) {
    assert_wheel_cause_names(
        world,
        "torch 2.9.0+cpu is a CPU-only build: it runs on the CPU and never uses this AMD GPU",
    );
}

#[then(
    "the wheel mismatch cause names the CUDA torch and says to reinstall with the interpreter --python named"
)]
async fn assert_wheel_cause_names_the_cuda_torch(world: &mut E2eWorld) {
    assert_wheel_cause_names(
        world,
        "torch 2.9.0+cu126 is a CUDA 12.6 build, not a ROCm build: it cannot use this AMD GPU",
    );
}

#[then(
    "the wheel mismatch cause names the DirectML torch and says to reinstall with the interpreter --python named"
)]
async fn assert_wheel_cause_names_the_directml_torch(world: &mut E2eWorld) {
    assert_wheel_cause_names(
        world,
        "torch 2.4.1 is a CPU-only build with torch-directml beside it: it runs on DirectML, not ROCm",
    );
}

#[then("the wheel mismatch cause is not reported")]
async fn assert_no_wheel_cause(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    assert_eq!(world.cli_rc, Some(0), "{output}\n{:?}", world.cli_stderr);
    // The probe was read: the report opens with the environment's torch.
    assert!(
        output.starts_with("Python environment:") && output.contains("  torch: 2.9.0+"),
        "{output}"
    );
    assert!(
        cause_block(output, "fix-8-wheel-rocm").is_empty(),
        "a torch with no ROCm build was reported as a wheel mismatch:\n{output}"
    );
}

fn assert_wheel_cause_names(world: &E2eWorld, evidence: &str) {
    let output = world.cli_output.as_ref().expect("no diagnose output");
    let block = cause_block(output, "fix-8-wheel-rocm");
    assert!(
        !block.is_empty(),
        "no `fix-8-wheel-rocm` cause was reported:\n{output}"
    );
    let text = block.join("\n");
    assert!(text.contains(evidence), "{text}");
    assert!(
        text.contains("the interpreter --python named") && text.contains("<interpreter> -m pip"),
        "{text}"
    );
    // Established on the examination alone: no symptom was given.
    assert!(!block[0].contains("WEAK"), "{text}");
}

// ── A ROCm Core SDK installed from the distribution's packages ─────

#[then("the report says a ROCm release is installed without naming it, rather than none")]
async fn assert_report_says_sdk_present_but_unknown(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(0), "{out}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|err| {
        panic!("the planted GPU did not produce a JSON report ({err}):\n{out}\n{stderr}")
    });
    assert_eq!(
        report["rocm"].as_str(),
        Some("unknown"),
        "an installed SDK of unreadable version is `unknown`, not `none`:\n{report:#}"
    );
}

#[then("the report names the distribution's ROCm release and does not say none")]
async fn assert_report_names_the_distribution_sdk_release(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(world.cli_rc, Some(0), "{out}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|err| {
        panic!("the planted GPU did not produce a JSON report ({err}):\n{out}\n{stderr}")
    });
    let version = world
        .in_box_sdk_version
        .as_deref()
        .expect("no distribution SDK was planted");
    // The report carries the release as major.minor.
    let release = version.split('.').take(2).collect::<Vec<_>>().join(".");
    assert_eq!(
        report["rocm"].as_str(),
        Some(release.as_str()),
        "the report must name the installed SDK's release, not `none`:\n{report:#}"
    );
}

// ── `--distro` with a `rocminfo` that never finishes ───────────────

/// The name the planted distribution is listed under and asked for by.
const PLANTED_DISTRO: &str = "Ubuntu";

/// `"Ubuntu\r\n"` in UTF-16LE, as `wsl.exe -l -q` prints it, as octal escapes for
/// `printf`.
const PLANTED_DISTRO_LISTING: &str =
    r"\125\000\142\000\165\000\156\000\164\000\165\000\015\000\012\000";

#[given("a WSL distribution below the supported release whose rocminfo never finishes")]
async fn wsl_distribution_below_the_floor_whose_rocminfo_never_finishes(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // The distribution's filesystem, as far as the probe script reads it: the
    // WSL plumbing present, and a release below the floor, which the script reads
    // after it has run `rocminfo`.
    let distro = root.join("distro-root");
    for dir in ["dev", "usr/lib/wsl/lib", "opt/rocm/lib", "etc"] {
        std::fs::create_dir_all(distro.join(dir)).expect("failed to create the distribution root");
    }
    for file in [
        "dev/dxg",
        "usr/lib/wsl/lib/libdxcore.so",
        "opt/rocm/lib/librocdxg.so",
    ] {
        std::fs::write(distro.join(file), "").expect("failed to plant a distribution file");
    }
    std::fs::write(
        distro.join("etc/os-release"),
        "ID=ubuntu\nVERSION_ID=\"22.04\"\n",
    )
    .expect("failed to plant the release file");
    // `exec` makes the sleep the process that is waited for, so killing it leaves
    // nothing behind holding the script's output open; it is named by path for the
    // reason `examine-122`'s stand-in is.
    let distro_bin = root.join("distro-bin");
    std::fs::create_dir_all(&distro_bin).expect("failed to create the distribution's bin");
    rocm_core::fake_executable::write_fake_executable(
        &distro_bin.join("rocminfo"),
        "#!/bin/sh\nexec /bin/sleep 120\n",
    )
    .expect("failed to plant the hanging rocminfo");
    // `wsl.exe -l -q` lists the distribution; `wsl.exe -d NAME --exec /bin/sh -c
    // SCRIPT` runs SCRIPT for real, with the absolute paths it reads moved under the
    // distribution root and the planted `rocminfo` first on the PATH it sees.
    let wsl_bin = root.join("wsl-bin");
    std::fs::create_dir_all(&wsl_bin).expect("failed to create the wsl.exe directory");
    let wsl = format!(
        "#!/bin/sh\ncase \"$1\" in\n-l) printf '{PLANTED_DISTRO_LISTING}' ;;\n-d)\n  script=$(printf '%s' \"$6\" | sed -E 's#(^|[ \"=])/(dev|usr|opt|etc)/#\\1{root}/\\2/#g')\n  PATH='{bin}':\"$PATH\" exec /bin/sh -c \"$script\" ;;\nesac\n",
        root = distro.display(),
        bin = distro_bin.display(),
    );
    rocm_core::fake_executable::write_fake_executable(&wsl_bin.join("wsl.exe"), wsl)
        .expect("failed to plant wsl.exe");
    // The planted `wsl.exe` first, then the runner's own PATH untouched: the
    // script's `timeout`, `uname` and `grep` are the runner's.
    let path = std::env::join_paths(std::iter::once(wsl_bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.retain(|(key, _)| *key != "PATH");
    world.command_env.push(("PATH", path));
}

#[when("the user diagnoses that distribution in machine-readable form")]
async fn user_diagnoses_the_planted_distribution_json(world: &mut E2eWorld) {
    // Off the executor: the run waits out the script's own limit for `rocminfo`,
    // and a wait on the thread the whole suite is polled on would stall the
    // scenarios running beside it.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(
        world,
        &[cmd::DIAGNOSE, "--distro", PLANTED_DISTRO, "--json"],
    )
    .await;
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the diagnosis completes and does not refuse the inspection")]
async fn assert_the_planted_distribution_was_diagnosed(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the diagnosis of a distribution whose rocminfo never finishes must complete:\n{out}\n{stderr}"
    );
    assert!(
        !stderr.contains("could not inspect") && !out.contains("could not inspect"),
        "the inspection was refused instead of cutting off only rocminfo:\n{out}\n{stderr}"
    );
    serde_json::from_str::<serde_json::Value>(&out).unwrap_or_else(|err| {
        panic!("the diagnosis is not a JSON report ({err}):\n{out}\n{stderr}")
    });
}

#[then("the diagnosis reports the distribution's release as below the supported floor")]
async fn assert_the_planted_distribution_release_was_read(world: &mut E2eWorld) {
    let out = world.cli_output.clone().expect("no CLI output");
    let report: serde_json::Value = serde_json::from_str(&out)
        .unwrap_or_else(|err| panic!("the diagnosis is not a JSON report ({err}):\n{out}"));
    // The release is a line the script prints after it has run `rocminfo`, so
    // reading it shows the rest of the script was kept, not only that a report
    // came back.
    let kept = report["matched"]
        .as_array()
        .expect("the report has no `matched` list")
        .iter()
        .filter(|finding| finding["id"] == "fix-wsl-5-distro-too-old")
        .flat_map(|finding| finding["evidence"].as_array().into_iter().flatten())
        .filter_map(serde_json::Value::as_str)
        .any(|line| line.contains("ubuntu 22.04"));
    assert!(
        kept,
        "the distribution's release, read after the hung rocminfo, must reach the diagnosis:\n{report:#}"
    );
}
