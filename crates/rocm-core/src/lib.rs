// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The library every first-party app and engine crate shares: host probing and diagnosis,
//! managed runtimes and service records, and the process, file, download and quoting primitives.
//!
//! Private modules are reached through re-exports in this file, so callers use
//! `rocm_core::` paths.
//! This file itself holds the small primitives that several modules or crates use and no module's
//! domain owns: the torch-alignment opt-out, the vLLM out-of-memory advice wording, the test work
//! directory name, `command_failure_detail`, `sanitize_component`, `unix_time_millis` and
//! `require_nonempty`.

use anyhow::{Result, bail};
use std::time::{SystemTime, UNIX_EPOCH};

/// The text of [`VLLM_SHARED_MEMORY_DEFAULT_CAVEAT`], as a macro so the static
/// `fix-16` recipe rationale (`fix/catalog.rs`) can `concat!` the same literal
/// into its own text: a `const` cannot be spliced into one, and a sentence typed
/// twice drifts. Defined here, ahead of the modules that use it, because
/// `macro_rules!` is textually scoped. The `0.3` is tied to
/// [`VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION`] by
/// `the_caveat_names_the_fraction_rocm_serve_applies`.
macro_rules! shared_memory_default_caveat {
    () => {
        "On a GPU that shares system memory (an APU), `rocm serve` already reserves 0.3 unless \
         you chose a value, so there the ~90% above does not apply: lower the reservation \
         below 0.3, or free memory that other applications hold."
    };
}

pub mod amd_smi;
pub mod anthropic_endpoint;
#[cfg(all(test, unix))]
mod archive_props;
pub mod atomic_write;
pub mod automation;
pub mod binary_paths;
pub mod browser;
pub mod codex_bridge;
pub mod command_capture;
pub mod config;
pub mod confirm;
pub mod crypto;
pub mod diagnose;
pub mod disk_space;
mod distro_sdk;
mod download;
pub mod endpoint_key;
mod endpoint_readiness;
pub mod examine;
pub mod fake_executable;
pub mod fix;
mod gfx_target;
pub mod gguf;
pub mod gguf_fit;
pub mod gguf_repo_fit;
pub mod gguf_source;
pub mod hardware_root;
pub mod host_gpu;
pub mod http_proxy;
mod jsonl_store;
pub mod log_tail;
pub mod managed_child;
pub mod managed_runtime;
pub mod model_catalog;
pub mod model_readiness;
pub mod net;
pub mod openmpi;
pub mod os_release;
pub mod owner_only_file;
mod package_plan;
pub mod paths;
pub mod placeholder;
mod probe_exec;
pub mod proc_lifecycle;
pub mod process;
pub mod quoting;
pub mod recovery_hint;
pub mod report;
pub mod report_delivery;
pub mod report_rollup;
pub mod report_trend;
mod rocm_capture;
pub mod rocm_install;
pub mod runtime;
pub mod runtime_rocdxg;
pub mod service_identity;
pub mod service_record;
mod sigpipe;
pub mod step_progress;
pub mod terminal;
pub mod user_path;

#[cfg(any(test, feature = "test-support"))]
pub mod directory_link;
#[cfg(any(test, feature = "test-support"))]
pub mod foreign_temp_probe;
pub mod tensorizer_override;
#[cfg(test)]
mod test_env;
#[cfg(any(test, feature = "test-support"))]
pub mod test_scratch;
#[cfg(test)]
mod test_support;
pub mod uv;
pub mod vllm_fatal;
pub mod vllm_oom;
pub mod windows_driver;
pub use amd_smi::{amd_smi_json, device_readable_bounded, resolve_amd_smi_binary};
pub use anthropic_endpoint::{
    ANTHROPIC_ENDPOINT_MODE_STATE_KEY, ANTHROPIC_ENDPOINT_URL_STATE_KEY, AnthropicEndpointMode,
    anthropic_endpoint_ready, publish_anthropic_endpoint, wait_for_published_anthropic_endpoint,
};
pub use automation::{
    AuditEventRecord, AutomationEventRecord, AutomationProposalRecord, AutomationRuntimeState,
    AutomationTriggerEvent, EVENT_LOG_ROTATE_BYTES, EVENT_LOG_ROTATED_GENERATIONS,
    REVIEWED_PROPOSALS_RETAINED, WatcherRuntimeSnapshot, append_audit_event,
    append_automation_event, append_automation_proposal, find_automation_proposal,
    generate_proposal_id, load_automation_proposals, load_recent_audit_events,
    load_recent_automation_events, load_recent_automation_proposals,
    update_automation_proposal_status,
};
pub use binary_paths::{
    daemon_binary_path, engine_binary_path, sibling_binary_path, sibling_binary_path_from,
};
pub use codex_bridge::{CodexBridgeEngine, CodexBridgeGpuSnapshot, CodexBridgeSnapshot};
pub use command_capture::{CommandCapture, CommandOutcome, command_capture_text};
pub use config::{
    AutomationsConfig, BuiltinWatcherSpec, CONFIG_LOCK_TIMEOUT, ConfigLock, DashboardConfig,
    DashboardDaemonConfig, DashboardTuiConfig, EngineUserConfig, ManagedToolConfig,
    PERMISSIONS_MODE_ASK, PERMISSIONS_MODE_FULL_ACCESS, PermissionsConfig, ProviderUserConfig,
    RocmCliConfig, SetupConfig, TELEMETRY_MODE_LOCAL, TELEMETRY_MODE_OFF, TelemetryConfig,
    WatcherMode, WatcherUserConfig, builtin_watcher, builtin_watchers,
};
pub use confirm::{
    interactive_terminal, require_yes_or_interactive, require_yes_or_interactive_with,
};
pub use crypto::{
    generate_rsa_signing_keypair, sign_rsa_pkcs1_sha256_signature,
    verify_rsa_pkcs1_sha256_signature,
};
pub use diagnose::{
    DiagnoseReport, Diagnosis, Fix, PythonEnvironment, Route, SymptomEngine, SymptomProvenance,
    VLLM_EXTENSION_LOAD_CANONICAL_SYMPTOM, VLLM_IMPORT_CANONICAL_SYMPTOM,
    VLLM_OOM_CANONICAL_SYMPTOM, ascii_for_display, diagnose as run_diagnose,
    diagnose_with_engine as run_diagnose_with_engine, hip_library_is_in_python_packages,
    render_report_json as render_diagnose_json, render_report_text as render_diagnose_text,
    vllm_extension_load_symptom_is_diagnosable, vllm_import_symptom_is_diagnosable,
    vllm_oom_symptom_is_diagnosable,
};
pub use disk_space::{
    SpaceCheck, available_space_for_path, check_space_for_path, ensure_space_for,
    estimated_extracted_size, format_bytes, insufficient_space_message, map_write_error,
    mount_for_path, on_same_mount, warn_if_low_space, with_margin,
};
pub use distro_sdk::DistroSdk;
pub use download::{
    Backoff, DOWNLOAD_CHUNK_BYTES, DOWNLOAD_MAX_ATTEMPTS, DownloadOutcome, DownloadRequest,
    download_file_streaming, download_file_streaming_with_progress, download_file_to_path,
    download_file_to_path_with_progress,
};
pub use endpoint_key::{
    ServiceStart, endpoint_api_key_has_forbidden_chars, ensure_public_service_has_endpoint_key,
    generate_endpoint_api_key, is_public_bind_host,
};
pub use endpoint_readiness::{
    EndpointReadiness, EndpointReadinessOutcome, INFERENCE_PROBE_TIMEOUT,
    JSON_STATE_LOCK_FILE_NAME, JsonStateFileRefused, JsonStateRefusal, SERVE_SILENT_LOAD_LIMIT,
    SERVE_STARTUP_DEADLINE, engine_state_inference_verified, json_state_lock_path,
    managed_service_endpoint_model_ready, managed_service_endpoint_readiness,
    merge_json_state_file, openai_chat_completion_probe, openai_chat_completion_status,
    openai_models_endpoint_has_model, write_json_state_file,
};
pub use examine::{
    Examination, FrameworkProbe, WSL_PLATFORM_NOTE, gfx_is_apu_family, probe_wsl_distro_from_host,
};
pub use fix::{
    CATALOG_CONTRACT_VERSION, CatalogManifest, DRY_RUN_NOTICE, FixOptions, FixPreview,
    LLAMACPP_BACKEND_CRASH_FIX_ID, ManifestEntry, ManifestPlatform, NON_INTERACTIVE_REFUSAL,
    apply as apply_fix, catalog_manifest, catalog_manifest_json, exit as fix_exit, fix_plan_text,
    fix_preview_text, list_recipes as list_fix_recipes,
};
pub use gfx_target::{
    GpuSupportLevel, VULKAN_ONLY_SUPPORT_CLAIM, VULKAN_UNCONFIRMED_CLAIM,
    VULKAN_UNCONFIRMED_NEXT_STEP, VULKAN_UNCONFIRMED_NEXT_STEP_WITH_DISPLAY_DRIVER,
    gpu_support_level, gpu_support_level_for_examine, gpu_support_level_for_host_gpu,
};
pub use gfx_target::{
    extract_first_gfx_token, gfx_target_has_no_rocm_build, known_therock_families,
    normalize_therock_family,
};
pub use hardware_root::host_path;
pub use host_gpu::ldconfig_cache;
pub use host_gpu::{
    DEVICE_VISIBILITY_VARIABLES, DriverSummary, ExamineSummary, HostGpuSummary,
    NOT_READY_EXIT_CODE, Readiness, SetupStage, VulkanDevice, VulkanEvidence, VulkanStatus,
    VulkanSupport, WSL_GPU_PLUMBING_MISSING, WSL_ROCDXG_MISSING, WSL_ROCDXG_READY,
    WindowsGpuListing, WslHostDriverProbe, WslSummary, default_engine_for_host,
    default_engine_for_platform, detect_gpu_driver_version, detect_host_gfx_target,
    detect_host_gpu_diagnostics, detect_host_gpu_summary, detect_host_unified_memory_gib,
    detect_system_ram_gib, detect_vulkan_support, gpu_visibility_mask_in_effect,
    has_usable_amd_gpu, is_amdgpu_device, is_wsl_host, pinned_gpu_name,
    preferred_serve_engine_for_host_gpu_summary, usable_amd_gpu_indices, windows_amd_gpu_listing,
};
#[cfg(any(target_os = "linux", test))]
use host_gpu::{KfdGpuNode, kfd_gpu_nodes_in};
use host_gpu::{
    detect_linux_sysfs_gfx_target, detect_local_windows_host_driver, detect_wsl_host_driver,
    detect_wsl_summary, is_wsl1_kernel, ldconfig_lists_librocdxg,
};
pub use jsonl_store::jsonl_lock_path;
pub use log_tail::{
    LOG_VIEW_MAX_TAIL_READ, LogDecode, LogTail, newest_line_exceeds_bound_notice,
    service_log_tool_summary, strip_ansi_sequences, tail_lines, tail_lines_decoded,
    tail_log_decoded,
};
pub use managed_child::ManagedChildLiveness;
pub use managed_runtime::{
    FrameworkInterpreter, InterpreterOrigin, ManagedRuntimeEnvironment, RUNTIME_COMPAT_DIR_NAME,
    active_managed_framework_interpreter, active_managed_therock_channel,
    active_managed_therock_environment, active_managed_therock_version, amd_smi_link_missing,
    detect_managed_therock_family, ensure_amd_smi_compat, newest_install_first_key,
    prepend_runtime_paths, remove_stale_numa_shim, runtime_loader_path_entries,
    runtime_loader_path_entries_read_only,
};
use managed_runtime::{collect_sdk_library_paths, managed_therock_sdk_probe_candidates};
pub use model_catalog::{
    GfxSupport, MODEL_RECIPE_STALE_AFTER_MS, ModelArtifactCacheStatus, ModelCatalogPlatform,
    ModelRecipeArtifactRecord, ModelRecipeArtifactSourcePolicyRecord, ModelRecipeEndpointRecord,
    ModelRecipeEngineRecord, ModelRecipeIndexDocument, ModelRecipeRecord, ModelRecipeRegistry,
    ModelRecipeRegistrySource, ModelRecipeUnsupportedCombinationRecord,
    builtin_model_recipe_registry, builtin_model_recipes, engine_recipe_gfx_support,
    load_model_recipe_index, load_model_recipe_registry, load_signed_model_recipe_index,
    model_artifact_cache_marker_path, model_artifact_cache_status, model_catalog_platforms,
    model_recipe_featured, model_recipe_index_signature_path, model_recipe_staleness_warning,
    model_recipe_target_platform_label, model_recipe_targets_platform, normalize_model_ref,
    platform_matches_gfx_family, resolve_builtin_model_recipe, resolve_model_recipe,
    resolve_model_recipe_artifact, verify_model_recipe_index_signature,
};
pub use net::{
    AUTO_SERVE_PORT_SPAN, DEFAULT_LOCAL_HOST, DEFAULT_LOCAL_PORT, HttpResponseParts,
    SERVE_PORT_RANGE_ENV, connect_tcp_stream, format_host_for_url, format_host_port,
    format_http_base_url, http_get_text, http_get_text_with_auth, http_get_with_auth,
    http_post_json_with_auth, parse_http_endpoint, read_http_response_bounded,
    read_http_response_bounded_bytes, write_all_tcp_stream,
};
pub use paths::{
    APP_PATH_SOURCES_ENV, AppPathSource, AppPathSources, AppPaths, CACHE_DIR_ENV, CONFIG_DIR_ENV,
    DATA_DIR_ENV, ENGINE_ENVS_ROOT_ENV, ForwardedAppPathSources, PinnedAppPathSource,
    engine_plugin_dirs,
};
pub use probe_exec::which_in;
pub use proc_lifecycle::{
    IdentityState, KillScope, MANAGED_STOP_GRACE, ProcessIdentity, RecordedPidOutcome,
    RecordedPidStop, TerminationOutcome, identity_state, process_start_ticks,
    terminate_recorded_pid, terminate_recorded_pid_within, terminate_recorded_service_pids,
    terminate_verified,
};
#[cfg(windows)]
pub use process::{
    DetachedSpawn, spawn_detached_no_inherit, spawn_detached_no_inherit_watching_startup,
    spawn_detached_with_log_watching_startup, spawn_hidden_console_no_inherit,
    spawn_hidden_console_with_log, wait_for_process_exit,
};
pub use process::{
    FileLock, LINGERING_SOCKET_WAIT, LoopbackPortLease, MANAGED_LAUNCH_LOCK_TIMEOUT, ProcessProbe,
    detach_command_session, is_canonical_loopback_host, launch_port_argument, lease_loopback_port,
    lease_loopback_port_or_bind_error, probe_process, process_is_running, terminate_process,
    terminate_process_tree, wait_for_lingering_socket, windows_system_tool,
};
pub use quoting::{posix_shell_quote, powershell_quote};
pub use report::{
    APPROVED_ARCHITECTURES, APPROVED_ARCHITECTURES_SOURCE, GROUP_AXES, REPORT_SCHEMA_VERSION,
    ReadOutcome, Refusal as ReportRefusal, Report, is_rocm_supported, prepare_report, read_report,
    refusal_envelope,
};
pub use report_rollup::{Group as ReportGroup, Rollup as ReportRollup};
pub use report_trend::{
    RiseRule as ReportRiseRule, RuleProblem as ReportRuleProblem, TrendView as ReportTrendView,
    Week as ReportWeek,
};
pub use rocm_capture::{run_program_capture_with_env, run_rocm_capture_with_env};
pub use rocm_install::{LegacyRocmSummary, detect_legacy_rocm_summary};
use rocm_install::{RocmInstall, discover_rocm_installs, rocm_install_version};
use runtime::env_path_override;
pub use runtime::{
    ProtectedLocation, ROCM_CLI_ROOT_MARKER, RUNTIME_LIBRARY_PATH_ENV, RuntimeHost,
    RuntimePlatform, UninstallRootVerdict, canonicalize_for_compare, create_marked_root,
    current_executable_path, default_cache_dir, default_config_dir, default_data_dir,
    default_interactive_shell_program, install_root_has_payload, managed_logs_dir,
    managed_pip_cache_dir, managed_runtime_cache_dir, managed_runtime_data_root, managed_tools_dir,
    managed_uv_cache_dir, mark_root, normalize_runtime_path_for_host,
    normalize_runtime_path_for_storage, normalize_runtime_path_text_for_host,
    normalize_runtime_path_text_for_platform, normalize_runtime_path_text_for_storage,
    platform_binary_name, prepend_runtime_path, resolve_path_through_symlinks,
    runtime_directory_label, runtime_drive_root_for_key, runtime_drive_roots, runtime_exe_suffix,
    runtime_home_dir, runtime_is_linux, runtime_is_windows, runtime_os_name,
    runtime_path_for_child, runtime_path_for_windows_child, runtime_path_is_same_or_inside,
    runtime_path_list_join, runtime_path_list_split, runtime_path_sort_key,
    runtime_path_text_is_absolute_for_host, runtime_path_text_is_absolute_for_platform,
    runtime_paths_equivalent, runtime_protected_location, runtime_protected_location_for_home,
    runtime_python_activation_hint, runtime_python_activation_script, runtime_python_bin_dir_name,
    runtime_python_env_bin_dir, runtime_python_env_root_for_executable,
    runtime_python_executable_in_env, runtime_python_executable_name,
    runtime_rocm_library_filename, shell_command_for_host, uninstall_root_verdict,
    uninstall_root_verdict_on, uninstall_system_roots, uninstall_system_roots_on, user_runtime_dir,
    windows_system_drive,
};
pub use service_identity::{ServiceId, generate_service_id};
pub use service_record::{
    BACKEND_ROCM_VERSION_STATE_KEY, INFERENCE_PROBE_ATTEMPTED_STATE_KEY,
    INFERENCE_PROBE_RETRY_INTERVAL, INFERENCE_VERIFIED_STATE_KEY, ManagedServiceNotFound,
    ManagedServiceRecord, SERVICE_RECORD_KEYS_OMITTED_WHEN_UNKNOWN,
    engine_stop_decides_confirmation,
};
pub use sigpipe::with_sigpipe_ignored;
pub use tensorizer_override::{
    TENSORIZER_PYTHON314_FIX, tensorizer_override_requirement, vllm_tensorizer_override_installed,
};
pub use terminal::{quotable_in_single_quotes, strip_terminal_control_sequences};
pub use uv::{
    DEFAULT_UV_TIMEOUT_SECS, DEFAULT_UV_VERSION, DependencyViolation, UV_CACHE_DIR_ENV,
    UV_CACHE_DIR_OVERRIDE_ENV, UvCacheSource, ViolationSubject, check_dependencies,
    ensure_uv_binary, find_uv_binary, split_local_version, uv_binary_name, uv_cache_source,
    uv_command_env, uv_http_timeout_secs, uv_pip_check_args, uv_pip_freeze_args,
    uv_pip_install_base, uv_venv_args, violation_subject, violations_requiring,
};
pub use vllm_fatal::{
    FatalStartupFinding, VLLM_FATAL_STARTUP_DETECTED_PREFIX, vllm_fatal_startup_finding,
    vllm_fatal_startup_line,
};
pub use vllm_oom::{
    VLLM_OOM_DETECTED_PREFIX, VLLM_OOM_DIAGNOSE_COMMAND, vllm_oom_diagnose_symptom,
    vllm_oom_display_line,
};

/// E2E-only switch that makes `rocm serve`'s managed engine die during startup.
///
/// Honoured only by a `rocm` binary built with the `e2e-test-hooks` feature; a
/// release build has no code that reads it. Defined here, rather than in the
/// binary that reads it, because the E2E suite sets it from another crate: one
/// constant both sides name cannot drift the way two copies of the string could.
pub const MANAGED_ENGINE_STARTUP_FAILURE_TEST_ENV: &str = "ROCM_E2E_MANAGED_ENGINE_STARTUP_FAILURE";

/// Names the directory tests make their scratch roots in, in place of the
/// system temp dir.
///
/// Read by the tests' `test_scratch::TestRoot` and set by `cargo xtask
/// pre-push-check test`, which points it at a fresh directory and fails when
/// the tests leave anything in it. Defined here, outside the `test-support`
/// gate, so the two sides name one constant and parse it with one function,
/// [`test_work_dir_from`]. xtask reaches `rocm-core` through a normal dependency, and
/// enabling `test-support` on one would, by Cargo's feature unification, compile the test
/// support into `rocm` and `rocmd` in any build that includes xtask; the feature is
/// enabled only from `[dev-dependencies]` entries (see `crates/rocm-core/Cargo.toml`).
pub const TEST_WORK_DIR_ENV: &str = "ROCM_TEST_WORK_DIR";

/// The directory test scratch roots go in, for a value of
/// [`TEST_WORK_DIR_ENV`]: that value when it is set and not empty, the system
/// temp dir otherwise.
///
/// # Errors
///
/// When the directory, given or the system temp dir, would put test fixtures
/// where they misbehave: a relative one, which each test binary would resolve
/// against its own crate's directory (inside the checkout), and one inside a
/// location [`runtime_protected_location`] protects
/// (`/var/tmp`, say), where the tests of `rocm storage` prune and `rocm
/// runtimes uninstall` refuse their own fixtures.
pub fn test_work_dir_from(value: Option<std::ffi::OsString>) -> Result<std::path::PathBuf> {
    let given = value.filter(|value| !value.is_empty());
    let source = if given.is_some() {
        TEST_WORK_DIR_ENV
    } else if cfg!(windows) {
        "the system temp dir (TMP or TEMP)"
    } else {
        "the system temp dir (TMPDIR)"
    };
    let dir = given.map_or_else(std::env::temp_dir, std::path::PathBuf::from);
    if dir.is_relative() {
        bail!(
            "{source} must be an absolute path, not {}: each test binary runs in its own \
             crate's directory, so a relative one names a different folder, inside the \
             checkout, for each crate",
            dir.display()
        );
    }
    if let Some(location) = runtime_protected_location(&dir.join("rocm-test-root")) {
        bail!(
            "tests cannot make their scratch directories in {} ({source}), which is {}: the \
             tests of `rocm storage` prune and `rocm runtimes uninstall` refuse fixtures there; \
             set {TEST_WORK_DIR_ENV} to a directory outside system locations",
            dir.display(),
            location.describe()
        );
    }
    Ok(dir)
}

/// The variable that opts a machine out of rocm-cli choosing its runtime's torch.
pub const TORCH_ALIGNMENT_DISABLED_ENV: &str = "ROCM_CLI_DISABLE_TORCH_ALIGNMENT";

/// Whether the user has opted out of rocm-cli choosing this runtime's torch.
///
/// Presence is the signal, so any value — including the empty string — disables the
/// alignment; that keeps `ROCM_CLI_DISABLE_TORCH_ALIGNMENT=` from reading as "off"
/// to one side and "on" to the other.
///
/// The CLI and the vLLM engine both consult this: the engine cannot call into the
/// binary that owns the alignment, and a duplicated read is a contract that drifts.
/// If the two ever disagreed, a runtime the CLI deliberately left alone would be
/// rewritten by the engine on the very next `rocm engines install vllm` — the fight
/// the opt-out exists to end.
///
/// This suppresses the correction, not the diagnosis. The runtime is still asked
/// what it can do, the dependency check still runs, and a runtime that opens no
/// device or cannot run a kernel on one is still reported as such.
pub fn torch_alignment_disabled() -> bool {
    std::env::var_os(TORCH_ALIGNMENT_DISABLED_ENV).is_some()
}

/// The packages the SDK installs together with torch, in one transaction.
///
/// Under [`torch_alignment_disabled`] these are all treated as the user's: the SDK
/// overwrites the lot, and vLLM pins an exact build of each, so sparing only torch
/// leaves the others as defects whose repair reinstalls the engine's torch over the
/// one the opt-out keeps. The CLI's dependency check and the engine's repair
/// assessment both read this list, so they agree on which packages are spared. They
/// still gate it differently: the engine spares them whenever the opt-out is set, the
/// CLI only when the install settled on a torch divergence.
pub const SDK_TORCH_STACK_PACKAGES: &[&str] = &["torch", "torchvision", "torchaudio", "triton"];

pub fn require_nonempty(value: &str, field_name: &str) -> Result<()> {
    if value.trim().is_empty() {
        bail!("{field_name} must not be empty");
    }
    Ok(())
}

/// Picks the best available detail string from a failed subprocess's
/// captured output: stderr if non-blank after trimming, else stdout, else a
/// literal "no output"; the result is trimmed.
pub fn command_failure_detail(output: &std::process::Output) -> String {
    command_failure_detail_or_else(output, || "no output".to_owned())
}

/// The stderr-then-stdout precedence behind [`command_failure_detail`], with the
/// both-blank fallback left to the caller.
///
/// Exists so the precedence rule lives in exactly one place. [`amd_smi_json`]
/// needs the same ordering but a different last resort — `exit status <code>`
/// rather than `no output`, because a silent amd-smi's exit code is the only
/// diagnostic left — and inlining the two `is_empty` checks there to get it put
/// the same rule in two places. `fallback` is a closure because formatting an
/// `ExitStatus` is wasted work on the overwhelmingly common non-blank path.
///
/// `pub(crate)`, not `pub`: the only caller outside this module is
/// [`amd_smi_json`], also in this crate. External callers that want the
/// precedence rule want [`command_failure_detail`], which is the public pair of
/// this and carries the fallback they would otherwise have to supply.
pub(crate) fn command_failure_detail_or_else(
    output: &std::process::Output,
    fallback: impl FnOnce() -> String,
) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    if !stderr.is_empty() {
        return stderr;
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !stdout.is_empty() {
        return stdout;
    }
    fallback()
}

/// The `--gpu-memory-utilization` workaround for a shared/busy GPU, for a launch
/// that ran with vLLM's own default reservation.
///
/// Shared so these surfaces never drift into different wording for the same fix:
/// the `rocm` CLI's pre-launch low-VRAM note, which prints it as it is; the vLLM
/// engine adapter and the CLI's post-failure summary, which know what the launch
/// was given and ask [`VllmMemoryReservation::oom_hint`] (this text is its
/// [`VllmMemoryReservation::VllmDefault`] case); and the `fix-16-vllm-oom`
/// diagnosis summary, which cannot know (`rocm diagnose` reads a pasted error)
/// and appends [`VLLM_SHARED_MEMORY_DEFAULT_CAVEAT`] through
/// [`vllm_oom_hint_without_launch_context`]. The pre-launch warning in
/// `serve_cmd.rs` (and its copy in `collect_serve_notes`) runs before any launch
/// exists, so it prints this flat hint; it is withheld on a single-GPU APU host
/// (`vram_capacity_is_meaningful`), the host where the default applies. The
/// `rocm fix fix-16-vllm-oom` catalog rationale is deliberately NOT this text —
/// it frames the same fault for a different reader — but its worked value is
/// pinned to this one (see below). vLLM reserves a fixed fraction of each
/// GPU's *total* VRAM by default (~0.9), independent of the model size or how
/// much is currently free, so on a shared or busy card that reservation
/// collides with memory already in use and the engine OOMs even a tiny model.
///
/// The worked example must stay the value the `fix-16-vllm-oom` recipe and the
/// docs hand the user (`0.5`). A smaller budget such as `0.1` sits below the
/// weights of most models people actually serve, so it trades one startup
/// failure for another. Pinned by
/// `the_utilization_hint_example_matches_the_recipe_command`.
///
/// The stated bound must be the one `rocm serve` actually accepts:
/// `parse_gpu_memory_utilization` rejects `<= 0` and accepts `1`, so the domain
/// is `(0, 1]` and the older `<0-1>` wording wrongly advertised `0`. Pinned by
/// `the_utilization_hint_states_the_bound_the_parser_accepts`, because this
/// wording has already been reverted once by a merge that resolved the line from
/// a pre-fix tree.
pub const VLLM_GPU_MEMORY_UTILIZATION_HINT: &str = "vLLM reserves ~90% of the GPU's total VRAM by default; on a shared or busy GPU this can \
     collide with memory already in use. Lower the reservation with `--gpu-memory-utilization \
     <fraction greater than 0 and at most 1>` (e.g. 0.5 for a small model), or target a less-busy \
     GPU with `--gpu <index>`.";

/// The share of device memory `rocm serve` asks vLLM to reserve on a GPU that
/// draws on system memory, when the user and the recipe have both left it unset.
///
/// 0.3 is the one value reported to avoid the startup fault (a ~98 GiB KV cache
/// on a Strix Halo under WSL2 crashed the engine; 0.3 served, ROCm/rocm-cli#1132).
/// It is a workaround for that fault, not a tuned figure: the trigger is not
/// proven to be the size, and no other fraction was measured. Here rather than
/// beside the serve recipe transform that applies it because the out-of-memory
/// advice below and the static `fix-16`/`fix-24` recipe text name the same value,
/// and a number printed in three places is one that drifts.
pub const VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION: f64 = 0.3;

/// What a vLLM launch asked for as its memory reservation, which decides what
/// advice on an out-of-memory failure is true.
///
/// [`VLLM_GPU_MEMORY_UTILIZATION_HINT`] says vLLM reserves ~90% by default and to
/// lower it. That is false advice for a launch that already carries a reservation:
/// the default is not what it ran with, and on a GPU that shares system memory it
/// would point the user at a value (`0.5`) above the one `rocm serve` applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VllmMemoryReservation {
    /// No `--gpu-memory-utilization` reached the engine, so vLLM used its own
    /// default (~90%).
    VllmDefault,
    /// The launch carried this fraction, whoever chose it (the user's flag or a
    /// catalog recipe's own value).
    Chosen(f64),
    /// `rocm serve` applied this fraction itself because the GPU shares system
    /// memory and nothing else chose one.
    SharedMemoryDefault(f64),
}

impl VllmMemoryReservation {
    /// The reservation `flags` (a recipe's `required_flags`, or the argv of a
    /// launched engine) carry: [`Self::Chosen`] for the last
    /// `--gpu-memory-utilization <value>` or `--gpu-memory-utilization=<value>`
    /// whose value is a number, [`Self::VllmDefault`] when there is none. Never
    /// [`Self::SharedMemoryDefault`], which a list of flags cannot tell from a
    /// value somebody chose. A surface that only has the flags, such as the vLLM
    /// engine reading its own argv, therefore cannot say `rocm-cli` applied the
    /// fraction, and its advice (the [`Self::Chosen`] wording) states only that
    /// the launch ran with it. Only a caller that applied the default itself
    /// (`rocm serve`, from its launch report) can build the variant that says so.
    #[must_use]
    pub fn from_launch_flags<S: AsRef<str>>(flags: &[S]) -> Self {
        const FLAG: &str = "--gpu-memory-utilization";
        let mut found = None;
        let mut iter = flags.iter().map(AsRef::as_ref);
        while let Some(flag) = iter.next() {
            let value = if flag == FLAG {
                iter.next()
            } else {
                flag.strip_prefix(FLAG)
                    .and_then(|rest| rest.strip_prefix('='))
            };
            if let Some(value) = value.and_then(|value| value.trim().parse::<f64>().ok()) {
                found = Some(value);
            }
        }
        found.map_or(Self::VllmDefault, Self::Chosen)
    }

    /// The remediation sentence for an out-of-memory failure of a launch that ran
    /// with this reservation: [`VLLM_GPU_MEMORY_UTILIZATION_HINT`] verbatim for
    /// [`Self::VllmDefault`], so every surface that prints it unconditionally
    /// today keeps its wording, and a sentence about the fraction the launch
    /// actually had otherwise: [`Self::Chosen`] states the fact without saying who
    /// chose it, [`Self::SharedMemoryDefault`] says `rocm-cli` did. Neither variant with a fraction repeats the "~90%
    /// by default" claim, which is not what that launch ran with.
    #[must_use]
    pub fn oom_hint(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::VllmDefault => std::borrow::Cow::Borrowed(VLLM_GPU_MEMORY_UTILIZATION_HINT),
            Self::Chosen(value) => std::borrow::Cow::Owned(format!(
                "This launch ran vLLM with a {value} reservation \
                 (`--gpu-memory-utilization {value}`). If it still ran out, lower the reservation \
                 further with `--gpu-memory-utilization <fraction greater than 0 and below \
                 {value}>`, free GPU memory that other processes hold, or target a less-busy GPU \
                 with `--gpu <index>`."
            )),
            Self::SharedMemoryDefault(value) => std::borrow::Cow::Owned(format!(
                "rocm-cli already limited vLLM to {value} of this GPU's memory \
                 (`--gpu-memory-utilization {value}`) because the GPU shares system memory, so \
                 vLLM's own ~90% default is not what ran out. Lower the reservation further with \
                 `--gpu-memory-utilization <fraction greater than 0 and below {value}>`, or free \
                 memory that other applications hold."
            )),
        }
    }
}

/// The out-of-memory advice for a surface that cannot tell what the failed launch
/// reserved.
///
/// `rocm diagnose` and `rocm fix` read a pasted error, not a launch.
/// [`VLLM_GPU_MEMORY_UTILIZATION_HINT`] followed by the one fact that changes it on
/// the hosts where `rocm serve` chooses a reservation itself.
#[must_use]
pub fn vllm_oom_hint_without_launch_context() -> String {
    format!("{VLLM_GPU_MEMORY_UTILIZATION_HINT} {VLLM_SHARED_MEMORY_DEFAULT_CAVEAT}")
}

/// The sentence [`vllm_oom_hint_without_launch_context`] adds.
///
/// Built from the `shared_memory_default_caveat!` literal, which `fix-16`'s
/// rationale in `fix/catalog.rs` splices in too (`the_fix_16_rationale_carries_the_shared_caveat`
/// holds them together); the `fix-24` text repeats only its figure, which
/// `the_static_recipes_name_the_fraction_rocm_serve_applies` ties to
/// [`VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION`].
pub const VLLM_SHARED_MEMORY_DEFAULT_CAVEAT: &str = shared_memory_default_caveat!();

pub fn sanitize_component(value: &str) -> String {
    value
        .chars()
        .map(|ch| match ch {
            'a'..='z' | 'A'..='Z' | '0'..='9' => ch.to_ascii_lowercase(),
            _ => '-',
        })
        .collect()
}

pub fn unix_time_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_exit_status() -> std::process::ExitStatus {
        std::process::ExitStatus::default()
    }

    fn test_process_output(stdout: &str, stderr: &str) -> std::process::Output {
        std::process::Output {
            status: test_exit_status(),
            stdout: stdout.as_bytes().to_vec(),
            stderr: stderr.as_bytes().to_vec(),
        }
    }

    #[test]
    fn a_launch_is_read_for_the_reservation_it_carries() {
        use VllmMemoryReservation::{Chosen, VllmDefault};
        assert_eq!(
            VllmMemoryReservation::from_launch_flags::<&str>(&[]),
            VllmDefault
        );
        assert_eq!(
            VllmMemoryReservation::from_launch_flags(&["--enable-auto-tool-choice"]),
            VllmDefault
        );
        assert_eq!(
            VllmMemoryReservation::from_launch_flags(&["--gpu-memory-utilization", "0.3"]),
            Chosen(0.3)
        );
        assert_eq!(
            VllmMemoryReservation::from_launch_flags(&["--gpu-memory-utilization=0.7"]),
            Chosen(0.7)
        );
        // The last one wins, as vLLM's argument parser has it.
        assert_eq!(
            VllmMemoryReservation::from_launch_flags(&[
                "--gpu-memory-utilization",
                "0.8",
                "--gpu-memory-utilization=0.4",
            ]),
            Chosen(0.4)
        );
        // A value that is not a number is no reservation to name.
        assert_eq!(
            VllmMemoryReservation::from_launch_flags(&["--gpu-memory-utilization", "lots"]),
            VllmDefault
        );
    }

    #[test]
    fn the_default_reservation_keeps_the_shared_hint_verbatim() {
        assert_eq!(
            VllmMemoryReservation::VllmDefault.oom_hint(),
            VLLM_GPU_MEMORY_UTILIZATION_HINT
        );
    }

    #[test]
    fn a_launch_that_carried_a_reservation_is_not_told_about_the_default_it_did_not_run_with() {
        for (reservation, value) in [
            (VllmMemoryReservation::Chosen(0.6), 0.6),
            (
                VllmMemoryReservation::SharedMemoryDefault(
                    VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION,
                ),
                VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION,
            ),
        ] {
            let hint = reservation.oom_hint();
            assert!(
                !hint.contains("reserves ~90%") && !hint.contains("e.g. 0.5"),
                "a launch that reserved {value} was told about vLLM's default:\n{hint}"
            );
            assert!(
                hint.contains(&format!("--gpu-memory-utilization {value}"))
                    && hint.contains(&format!("below {value}")),
                "the advice must name the fraction the launch had and point below it:\n{hint}"
            );
        }
    }

    #[test]
    fn only_the_shared_memory_default_says_rocm_cli_applied_it() {
        let applied = VllmMemoryReservation::SharedMemoryDefault(0.3).oom_hint();
        assert!(
            applied.contains("rocm-cli already limited vLLM"),
            "{applied}"
        );
        let chosen = VllmMemoryReservation::Chosen(0.3).oom_hint();
        assert!(!chosen.contains("rocm-cli already"), "{chosen}");
    }

    #[test]
    fn the_caveat_names_the_fraction_rocm_serve_applies() {
        assert!(
            VLLM_SHARED_MEMORY_DEFAULT_CAVEAT
                .contains(&format!("{VLLM_SHARED_MEMORY_GPU_MEMORY_UTILIZATION}")),
            "{VLLM_SHARED_MEMORY_DEFAULT_CAVEAT}"
        );
        let hint = vllm_oom_hint_without_launch_context();
        assert!(
            hint.starts_with(VLLM_GPU_MEMORY_UTILIZATION_HINT)
                && hint.ends_with(VLLM_SHARED_MEMORY_DEFAULT_CAVEAT),
            "{hint}"
        );
    }

    #[test]
    fn command_failure_detail_prefers_nonempty_stderr() {
        let output = test_process_output("  stdout text\n", "  stderr text\n");
        assert_eq!(command_failure_detail(&output), "stderr text");
    }

    #[test]
    fn command_failure_detail_falls_back_to_stdout_when_stderr_is_whitespace_only() {
        let output = test_process_output("  stdout text\n", "   \n\t  ");
        assert_eq!(command_failure_detail(&output), "stdout text");
    }

    #[test]
    fn command_failure_detail_reports_no_output_when_both_are_empty_or_whitespace() {
        let output = test_process_output("  \n", "   ");
        assert_eq!(command_failure_detail(&output), "no output");
    }
}
