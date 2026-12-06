// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared test-only fixtures for `rocm`'s module test suites.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;
use rocm_core::{AppPaths, AutomationRuntimeState};

use crate::runtimes_cmd::{runtime_manifest_path, runtime_registry_dir};
use crate::therock;

pub(crate) use rocm_core::test_scratch::TestRoot;

/// Serializes the `therock` tests (those in `therock.rs` and its child modules)
/// that replace process-global environment variables while they run: `PATH`, the
/// `ROCM_CLI_THEROCK_*` and managed-Python variables, and the Windows temp-dir
/// variables. Because env is shared across all test threads, any `therock` test
/// that spawns a bare-name binary (e.g. `tar`) via `PATH` lookup must also hold
/// this lock, or it can fail with ENOENT while another test has temporarily
/// narrowed `PATH`. The storage tests take it too while they point
/// `UV_CACHE_DIR` and `HF_HOME` at empty directories.
///
/// It stays one static for those tests: two locks guarding the same variables
/// there would let the tests that hold them race each other. It is not the only
/// env lock in this crate: `ScopedTestEnv` in `main.rs` serializes the tests
/// that use it, and `engine_ipc.rs` has a private production static,
/// `BUILTIN_ENGINE_ENV_LOCK`, that `with_scoped_builtin_engine_env` takes in
/// production code. Neither is ordered against this lock, so a test that
/// depends on one of those groups' variables is not protected from the
/// `therock` tests by it.
pub(crate) static PROCESS_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A name suffix no other call in this test process returns.
///
/// The pid separates processes and the timestamp keeps names readable across
/// runs, but neither separates two tests in one process: `cargo test` runs
/// them on parallel threads, and two that start in the same millisecond with
/// the same label got the same name. The counter is per-process and
/// monotonic, so no two calls here can agree.
pub(crate) fn unique_suffix() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        rocm_core::unix_time_millis(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

// The case-count rule for property tests that set their own count, shared with
// `rocm-core`, its integration tests and the Lemonade engine rather than copied.
#[path = "../../../crates/rocm-core/tests/common/proptest_cases.rs"]
mod proptest_cases;
pub(crate) use proptest_cases::proptest_cases;
// Only the Unix-only uninstall properties read their own knob.
#[cfg(unix)]
pub(crate) use proptest_cases::case_count_from_env;

/// Split `bytes` at the given (unsorted, possibly duplicated) offsets, each
/// taken modulo `bytes.len() + 1`.
pub(crate) fn split_at_offsets<'a>(bytes: &'a [u8], offsets: &[usize]) -> Vec<&'a [u8]> {
    let mut cuts: Vec<usize> = offsets.iter().map(|o| o % (bytes.len() + 1)).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces = Vec::new();
    let mut start = 0;
    for cut in cuts {
        pieces.push(&bytes[start..cut]);
        start = cut;
    }
    pieces.push(&bytes[start..]);
    pieces
}

/// Call `make_root` from many threads at once, remove what it made, and
/// assert no two calls returned the same root.
///
/// Concurrent rather than sequential, because that is how tests call these
/// helpers: a run of calls made one after another can let the clock tick
/// between them and pass by luck, while threads released together all read the
/// same millisecond, so a root keyed on pid and time alone repeats.
pub(crate) fn assert_each_call_gets_its_own_root<R: AsRef<std::path::Path> + Send>(
    make_root: impl Fn() -> R + Sync,
) {
    const CALLERS: usize = 16;
    let start = std::sync::Barrier::new(CALLERS);
    let roots: Vec<R> = std::thread::scope(|scope| {
        let callers: Vec<_> = (0..CALLERS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    make_root()
                })
            })
            .collect();
        callers
            .into_iter()
            .map(|caller| caller.join().expect("a caller panicked"))
            .collect()
    });
    let distinct = roots
        .iter()
        .map(AsRef::as_ref)
        .collect::<std::collections::HashSet<_>>()
        .len();
    for root in &roots {
        let _ = std::fs::remove_dir_all(root);
    }
    assert_eq!(
        distinct, CALLERS,
        "two calls with one label must not share a root"
    );
}

/// Write a fake `release-pip` runtime install (manifest, registry entry, and
/// the on-disk layout `InstalledRuntimeManifest` expects) under `paths`, for
/// tests across the runtime/SDK-install test suites that need a usable
/// runtime fixture without a real ROCm SDK install.
pub(crate) fn write_test_pip_runtime(
    paths: &AppPaths,
    runtime_key: &str,
    runtime_id: &str,
    version: &str,
    installed_at_unix_ms: u128,
) -> Result<therock::InstalledRuntimeManifest> {
    let install_root = paths
        .data_dir
        .join("runtimes")
        .join("wheel")
        .join(runtime_key);
    let scripts_dir = install_root.join(if cfg!(windows) { "Scripts" } else { "bin" });
    let python_executable = scripts_dir.join(if cfg!(windows) {
        "python.exe"
    } else {
        "python"
    });
    let sdk_root = install_root.join("_rocm_sdk_devel");
    let sdk_bin = sdk_root.join("bin");
    fs::create_dir_all(&scripts_dir)?;
    fs::create_dir_all(&sdk_bin)?;
    let amdhip = sdk_bin.join(if cfg!(windows) {
        "amdhip64_7.dll"
    } else {
        "libamdhip64.so"
    });
    let hipblas = sdk_bin.join(if cfg!(windows) {
        "hipblas.dll"
    } else {
        "libhipblas.so"
    });
    fs::write(&python_executable, "python")?;
    fs::write(&amdhip, "amdhip")?;
    fs::write(&hipblas, "hipblas")?;

    let manifest = therock::InstalledRuntimeManifest {
        runtime_key: runtime_key.to_owned(),
        runtime_id: runtime_id.to_owned(),
        channel: "release".to_owned(),
        format: "wheel".to_owned(),
        family: "gfx120X-all".to_owned(),
        family_source: "test".to_owned(),
        version: version.to_owned(),
        install_root: install_root.clone(),
        selected_artifact_url: "https://example.invalid/therock".to_owned(),
        source_layout_generation: None,
        index_url: Some("https://example.invalid/therock".to_owned()),
        tarball_file_name: None,
        python_launcher: Some("python".to_owned()),
        python_executable: Some(python_executable.display().to_string()),
        pip_cache_dir: Some(paths.cache_dir.join("uv").join("therock")),
        rocm_sdk: Some(therock::RocmSdkPythonProbe {
            import_ok: true,
            root_path: Some(sdk_root.clone()),
            bin_path: Some(sdk_bin.clone()),
            runtime_roots: vec![sdk_root],
            bin_paths: vec![sdk_bin.clone()],
            library_paths: vec![sdk_bin],
            resolved_libraries: vec![
                therock::RocmSdkLibraryProbe {
                    shortname: "amdhip64".to_owned(),
                    paths: vec![amdhip],
                },
                therock::RocmSdkLibraryProbe {
                    shortname: "hipblas".to_owned(),
                    paths: vec![hipblas],
                },
            ],
            ..therock::RocmSdkPythonProbe::default()
        }),
        sdk_torch: None,
        wheel_composition: None,
        read_only: false,
        imported_from: None,
        devel: true,
        installed_at_unix_ms,
    };
    fs::create_dir_all(runtime_registry_dir(paths))?;
    fs::write(
        runtime_manifest_path(paths, runtime_key),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::write(
        install_root.join(".rocm-cli-runtime.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// A `rocm serve` argv the serve safety policy refuses, with the refusal each
/// surface reports for it.
///
/// Two surfaces enforce the policy on a model-proposed `serve`: the chat tool
/// policy (`tool_policy::validate_chat_rocm_command_safety`) and the
/// provider-assisted planner (`freeform_planner::validate_provider_planner_tool_call`).
/// Both suites run this one table, so a rule missing from either surface fails
/// that surface's tests, and the same argv cannot be refused by one for a
/// different reason than the other without the table saying so.
pub(crate) struct ServeSafetyCase {
    /// The rule the argv breaks.
    pub(crate) rule: &'static str,
    pub(crate) args: &'static [&'static str],
    /// The full message the chat tool policy refuses it with.
    pub(crate) chat_error: &'static str,
    /// The full message the planner refuses it with.
    pub(crate) planner_error: &'static str,
}

/// Every refusal the serve safety policy has, each rule reached by more than one
/// spelling of its trigger. A case breaks exactly one rule, so the message names
/// the rule that fired and nothing else could have.
pub(crate) const SERVE_SAFETY_REFUSALS: &[ServeSafetyCase] = &[
    ServeSafetyCase {
        rule: "public bind",
        args: &[
            "serve",
            "qwen",
            "--engine",
            "vllm",
            "--allow-public-bind",
            "--managed",
        ],
        chat_error: "local assistant cannot request public network binding",
        planner_error: "provider planner cannot request public network binding",
    },
    ServeSafetyCase {
        rule: "public bind",
        args: &["serve", "qwen", "--managed", "--allow-public-bind"],
        chat_error: "local assistant cannot request public network binding",
        planner_error: "provider planner cannot request public network binding",
    },
    ServeSafetyCase {
        rule: "cpu device",
        args: &[
            "serve",
            "qwen",
            "--engine",
            "vllm",
            "--device",
            "cpu",
            "--managed",
        ],
        chat_error: "local assistant cannot request CPU execution; ROCm GPU execution is required",
        planner_error: "provider planner cannot request CPU execution; ROCm GPU execution is required",
    },
    ServeSafetyCase {
        rule: "cpu device",
        args: &["serve", "qwen", "--device=cpu", "--managed"],
        chat_error: "local assistant cannot request CPU execution; ROCm GPU execution is required",
        planner_error: "provider planner cannot request CPU execution; ROCm GPU execution is required",
    },
    ServeSafetyCase {
        rule: "cpu device",
        args: &["serve", "qwen", "--device", "cpu_only", "--managed"],
        chat_error: "local assistant cannot request CPU execution; ROCm GPU execution is required",
        planner_error: "provider planner cannot request CPU execution; ROCm GPU execution is required",
    },
    ServeSafetyCase {
        rule: "non-loopback host",
        args: &["serve", "qwen", "--host", "0.0.0.0", "--managed"],
        chat_error: "local assistant cannot request non-local host `0.0.0.0`",
        planner_error: "provider planner cannot request non-local host `0.0.0.0`",
    },
    ServeSafetyCase {
        rule: "non-loopback host",
        args: &["serve", "qwen", "--host=example.test", "--managed"],
        chat_error: "local assistant cannot request non-local host `example.test`",
        planner_error: "provider planner cannot request non-local host `example.test`",
    },
    ServeSafetyCase {
        // Classified public on purpose: only the three exact loopback spellings
        // pass (see `is_public_bind_host`).
        rule: "non-loopback host",
        args: &["serve", "qwen", "--host", "LOCALHOST", "--managed"],
        chat_error: "local assistant cannot request non-local host `LOCALHOST`",
        planner_error: "provider planner cannot request non-local host `LOCALHOST`",
    },
    ServeSafetyCase {
        rule: "managed required",
        args: &["serve", "qwen", "--engine", "vllm"],
        chat_error: "local assistant must request managed serving with --managed",
        planner_error: "provider planner must request managed serving with --managed",
    },
    ServeSafetyCase {
        rule: "managed required",
        args: &["serve", "qwen", "--engine", "vllm", "--foreground"],
        chat_error: "local assistant must request managed serving with --managed",
        planner_error: "provider planner must request managed serving with --managed",
    },
];

/// `--foreground` next to `--managed`: the safety check refuses the pair, but
/// clap does too (the flags conflict), so the planner never reaches its safety
/// check with it and only the chat check is what refuses it first.
pub(crate) const SERVE_FOREGROUND_AND_MANAGED: &[&str] =
    &["serve", "qwen", "--managed", "--foreground"];

/// `rocm serve` argvs the serve safety policy lets through on both surfaces, and
/// that also parse as a `rocm` command, so the planner reaches its safety check
/// with them. A host other than `127.0.0.1` carries an explicit `--port`, which
/// the chat policy requires there (see [`SERVE_PORT_RULE_CHAT_ONLY`]).
pub(crate) const SERVE_SAFETY_ACCEPTED: &[&[&str]] = &[
    &["serve", "qwen", "--managed"],
    &[
        "serve",
        "qwen",
        "--engine",
        "vllm",
        "--device",
        "gpu_required",
        "--managed",
    ],
    &["serve", "qwen", "--device=gpu_required", "--managed"],
    &["serve", "qwen", "--host", "127.0.0.1", "--managed"],
    &[
        "serve",
        "qwen",
        "--host=localhost",
        "--port",
        "8000",
        "--managed",
    ],
    &["serve", "qwen", "--host", "::1", "--port=8000", "--managed"],
];

/// `rocm serve` argvs the planner lets through but the chat policy refuses: a
/// loopback host other than `127.0.0.1` without an explicit `--port`. The chat
/// policy applies `rocm serve`'s own port rule so that an approval card is never
/// offered for a command the CLI then refuses; the planner's check has no port
/// rule. Each entry is the argv and the full message the chat policy refuses it
/// with.
pub(crate) const SERVE_PORT_RULE_CHAT_ONLY: &[(&[&str], &str)] = &[
    (
        &["serve", "qwen", "--host=localhost", "--managed"],
        "`rocm serve --host localhost` needs an explicit `--port <1-65535>`. Automatic port selection is supported only on the default host 127.0.0.1, where ROCm can prove a port is free before launching; on any other address the engine owns the bind.",
    ),
    (
        &["serve", "qwen", "--host", "::1", "--managed"],
        "`rocm serve --host ::1` needs an explicit `--port <1-65535>`. Automatic port selection is supported only on the default host 127.0.0.1, where ROCm can prove a port is free before launching; on any other address the engine owns the bind.",
    ),
];

/// `args` as the owned argv both surfaces take.
pub(crate) fn owned_argv(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| (*arg).to_owned()).collect()
}

/// Build an `AutomationRuntimeState` for the background-helper tests (the
/// no-double-spawn guard in `background_helper.rs` and the autostart tests in
/// `service_launch/helper_autostart.rs`).
pub(crate) fn runtime_state(running: bool, daemon_pid: u32) -> AutomationRuntimeState {
    AutomationRuntimeState {
        running,
        automations_enabled: true,
        daemon_pid,
        daemon_start_ticks: None,
        started_at_unix_ms: 1,
        last_tick_unix_ms: 1,
        local_webhook_endpoint: None,
        active_watchers: Vec::new(),
    }
}

/// Put the on-disk facts in one of the four combinations: whether a watcher
/// is enabled, and whether the helper is running (this process stands in for
/// a live daemon).
pub(crate) fn set_helper_facts(paths: &AppPaths, watcher_enabled: bool, helper_running: bool) {
    let mut config = rocm_core::RocmCliConfig::default();
    config.watcher_config_mut("server-recover").enabled = watcher_enabled;
    config.save(paths).expect("save config");
    runtime_state(helper_running, std::process::id())
        .write(paths)
        .expect("write runtime state");
}

/// Leave `paths` as `rocm setup` followed by a lost registry entry would: a ready
/// wheel runtime whose install tree holds its own `.rocm-cli-runtime.json` and
/// that `config.json` names as the setup folder, but that the runtime registry
/// has no entry for. Only `recover_setup_runtime_registration` can make it
/// visible again, so a selection that finds it has run that recovery.
pub(crate) fn write_test_setup_runtime_missing_from_registry(
    paths: &AppPaths,
    runtime_key: &str,
) -> Result<therock::InstalledRuntimeManifest> {
    let manifest = write_test_pip_runtime(
        paths,
        runtime_key,
        "therock-release:gfx120X-all",
        "7.13.0",
        20,
    )?;
    fs::remove_file(runtime_manifest_path(paths, runtime_key))?;
    let mut config = rocm_core::RocmCliConfig::default();
    config.setup.therock_venv = Some(manifest.install_root.clone());
    config.save(paths)?;
    Ok(manifest)
}

/// Make the runtime registry impossible to write for any user, an administrator
/// included: a plain file stands where its directory should be, so listing the
/// registry finds nothing and creating it fails. A read-only directory would
/// not do, because it does not stop `root`, which is who the e2e suite can run as.
/// Returns the path of that file, so a test can show it was left as it was.
pub(crate) fn make_runtime_registry_unwritable(paths: &AppPaths) -> Result<PathBuf> {
    let registry = runtime_registry_dir(paths);
    let _ = fs::remove_dir_all(&registry);
    if let Some(parent) = registry.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&registry, "not a directory")?;
    Ok(registry)
}

/// File names in the runtime registry directory, sorted; empty when the
/// directory does not exist. Lets a test assert that a selection did, or did
/// not, write a registry entry.
pub(crate) fn runtime_registry_entry_names(paths: &AppPaths) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(runtime_registry_dir(paths))
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

mod tests {
    use super::*;

    #[test]
    fn unique_suffix_never_repeats_within_a_process() {
        let suffixes: std::collections::HashSet<String> =
            (0..64).map(|_| unique_suffix()).collect();
        assert_eq!(suffixes.len(), 64, "two calls must never share a suffix");
    }
}

/// Plant an extracted Lemonade tree under `tree_root` the way an install leaves
/// one: the server binary and `payload_bytes` of backend files. Black-box on
/// purpose (plain files, not the engine's own writer), so a test reads it the
/// way the CLI reads a real install.
pub(crate) fn plant_lemonade_tree(tree_root: &std::path::Path, payload_bytes: usize) -> Result<()> {
    let runtime_dir = tree_root.join("runtime");
    let backend = runtime_dir.join("bin").join("llamacpp").join("rocm-stable");
    fs::create_dir_all(&backend)?;
    let lemond = if rocm_core::runtime_is_windows() {
        "lemond.exe"
    } else {
        "lemond"
    };
    fs::write(runtime_dir.join(lemond), b"lemond")?;
    fs::write(backend.join("payload.bin"), vec![0_u8; payload_bytes])?;
    Ok(())
}

/// Write Lemonade's install record pointing at `tree_root`'s runtime, in the
/// schema the engine writes (`<data>/engines/lemonade/manifests/runtime.json`).
pub(crate) fn record_lemonade_install(paths: &AppPaths, tree_root: &std::path::Path) -> Result<()> {
    let runtime_dir = tree_root.join("runtime");
    let record = paths.engine_manifests_dir("lemonade").join("runtime.json");
    fs::create_dir_all(record.parent().expect("record has a parent"))?;
    fs::write(
        &record,
        serde_json::to_vec_pretty(&serde_json::json!({
            "env_id": "lemonade-embeddable-test",
            "version": "test",
            "runtime_dir": runtime_dir,
            "lemond": runtime_dir.join("lemond"),
            "lemonade": runtime_dir.join("lemonade"),
            "backend_recipe": "llamacpp",
            "backend_name": "rocm",
            "installed_at_unix_ms": 0,
        }))?,
    )?;
    Ok(())
}

/// A [`std::process::Command`] for a coreutils binary, by absolute path.
///
/// Some tests narrow `PATH` for the whole process while they run, and a test that
/// spawns a bare name such as `sleep` at that moment fails with `ENOENT`. The
/// stand-in processes the uninstall tests spawn have no reason to depend on
/// `PATH`, so they take the standard location instead of racing it.
#[cfg(unix)]
pub(crate) fn bare_command(name: &str) -> std::process::Command {
    for dir in ["/usr/bin", "/bin"] {
        let candidate = std::path::Path::new(dir).join(name);
        if candidate.is_file() {
            return std::process::Command::new(candidate);
        }
    }
    std::process::Command::new(name)
}

#[cfg(unix)]
pub(crate) fn assert_stopped_within_grace(child: &mut std::process::Child, message: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let exited = loop {
        match child.try_wait().expect("poll the stand-in") {
            Some(_) => break true,
            None if std::time::Instant::now() >= deadline => break false,
            None => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    };
    if !exited {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert!(exited, "{message}");
}

#[cfg(unix)]
pub(crate) fn managed_record_for_pid(
    paths: &AppPaths,
    pid: u32,
    start_ticks: Option<u64>,
) -> rocm_core::ManagedServiceRecord {
    managed_record_named(paths, "svc-managed-stop", pid, start_ticks)
}

#[cfg(unix)]
pub(crate) fn managed_record_named(
    paths: &AppPaths,
    service_id: &str,
    pid: u32,
    start_ticks: Option<u64>,
) -> rocm_core::ManagedServiceRecord {
    let mut record = rocm_core::ManagedServiceRecord::new(
        paths,
        service_id,
        "vllm",
        "m",
        "m",
        "127.0.0.1",
        0,
        "managed",
        pid,
        None,
        None,
        None,
    );
    record.engine_pid = Some(pid);
    record.supervisor_pid = pid;
    record.supervisor_start_ticks = start_ticks;
    record
}
