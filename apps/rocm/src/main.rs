// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Crate root of the `rocm` binary: `main` and `run`, `dispatch()` over the clap
//! `Command` tree, and the handlers for `version` and bare `rocm`.
//!
//! It also holds the clap command builders and freeform-invocation routing: a first
//! word that names a top-level command in the clap tree (hidden ones and aliases
//! included) or `help` is a command, and anything else is prose for the freeform
//! planner (`is_structured_verb`, `treat_as_natural_language`).
//!
//! Every module is a private `mod` declared here. Domain modules such as `comfyui`
//! are reached by qualified path; the `use crate::x::{...}` block below re-imports
//! the handlers and helpers reached unqualified, from `dispatch()` and, through
//! `crate::`, from other modules. The few items several modules share stay at the
//! crate root: `engine_inventory` (the table of built-in engine ids),
//! `status_for_readiness`, `device_policy_name` and `ROLLBACK_RECOVERY_HINT`.

#[cfg(test)]
mod advised_commands;
/// Shared archive generator and filesystem oracle for the extraction property
/// tests in `comfyui` and `therock`.
#[cfg(all(test, unix))]
#[path = "../../../crates/rocm-core/src/archive_props.rs"]
mod archive_props;
mod automations;
mod background_helper;
mod bootstrap;
mod bridge_snapshot;
mod chat;
mod chat_cmd;
mod chat_host_facts;
mod cli;
mod cli_args;
mod cli_audit;
mod cli_progress;
mod cli_report;
mod comfyui;
mod config_cmd;
mod dash;
mod dash_daemon;
mod dash_seam;
mod diagnose_model;
#[cfg(test)]
mod skill_flag_mentions;
// Unix-only: its generators plant symlinks with `std::os::unix::fs::symlink`.
#[cfg(test)]
#[cfg(unix)]
mod deletion_properties;
mod diagnose_cmd;
mod disk_usage;
mod driver_install;
mod driver_plan;
mod endpoint_keys;
mod engine_install_env;
mod engine_ipc;
mod engine_runtime_select;
mod engines_cmd;
mod examine_cmd;
mod examine_report_text;
mod freeform_answer;
mod freeform_execution;
mod freeform_planner;
mod gpu_policy;
mod install_cmd;
mod logging;
mod managed_service_status;
mod model_catalog_text;
mod model_fit;
mod prompt_text;
mod provider_keys;
mod providers;
mod python_install;
mod remote;
mod remove_with_fallback;
mod rocm_argv;
mod runtime_adopt;
mod runtime_advisory;
mod runtime_install_finalize;
mod runtime_registry;
mod runtime_services;
mod runtime_uninstall;
mod runtimes_cmd;
mod serve_aim;
mod serve_cmd;
mod serve_device_probe;
mod serve_engine_select;
mod serve_port;
mod serve_progress;
mod serve_recipe;
mod serve_summary;
mod service_control;
mod service_hints;
mod service_launch;
mod service_log_follow;
mod service_records;
mod services_cmd;
mod services_text;
mod setup_cmd;
mod shell_quote;
mod storage;
mod symptom_input;
mod system_packages;
#[cfg(test)]
mod test_support;
mod therock;
mod tool_policy;
mod uninstall;
mod uninstall_plan;
mod update_cmd;

// Per-command handlers mechanically relocated into modules — fns, plus the
// types (e.g. `ServeArgs`, driver-plan types) that moved with their cluster.
// Dispatch call sites stay byte-identical via these re-imports (upstream-sync
// mergeability); several helpers are re-imported for reasons other than
// dispatch: `prepare_freeform_execution`/`render_freeform_execution_header`
// because `execute_freeform_next_action` (itself only called from
// `run_freeform`, outside `dispatch()`) calls them. The engine runtime and
// env-root helpers (`engine_manages_own_runtime`,
// `runtime_manifest_for_selector` and the rest) are no longer re-imported at
// the crate root: they live in `engine_install_env.rs`, and each caller imports
// them from there. Several root-level chat/examine helpers call into
// `runtimes_cmd` directly; `current_runtime_manifest` stays re-imported here
// for other root-level commands outside `dispatch()` that call it directly.
// `select_runtime_manifest` is no longer needed here:
// `single_ready_runtime_key`/`resolve_runtime_selector_to_exact_key` moved out
// to `engine_runtime_select.rs`, reaching it via that
// module's own grouped `use crate::runtimes_cmd::{...}` import instead.
// `update_cmd.rs`'s `apply_runtime_update`/`append_update_activate_summary`
// call into `runtimes_cmd` directly too, via their own imports rather than
// this re-export. `env_root_for_service`, `attach_background_stdio`,
// `detach_background_command`, `managed_engine_startup_failure_detail`, and
// `managed_service_process_command` are no longer needed here either: their
// only caller outside `dispatch()`, `restart_internal_managed_service`, moved
// out to `services_text.rs` and has since moved on to `service_control.rs`,
// which reaches them via its own imports instead.
// `record_cli_audit_event`, `cli_lifecycle_log_path` and `sanitize_log_value`
// (from `cli_audit.rs`) are re-imported so other modules keep reaching them as
// `crate::<name>`.
// `therock_install_version_selector` (from `install_cmd.rs`) is re-imported for
// the same reason: `chat/mcp_bridge.rs` reaches it as
// `crate::therock_install_version_selector`.
// `build_codex_bridge_gpu_snapshot` and `builtin_codex_bridge_engine_inventory`
// (from `bridge_snapshot.rs`) are re-imported only so `chat/mcp_bridge.rs` keeps
// reaching them as `crate::<name>`; `build_codex_bridge_snapshot` is called from
// `dispatch()` as well.
// The clap command tree and its value enums (from `cli.rs`) are re-imported so
// every module keeps reaching them as `crate::Command`, `crate::Provider` and so
// on; `main.rs` itself matches on `Command` in `dispatch()`.
use crate::automations::{automations, render_daemon_text};
use crate::bridge_snapshot::{
    build_codex_bridge_gpu_snapshot, build_codex_bridge_snapshot,
    builtin_codex_bridge_engine_inventory,
};
use crate::chat_cmd::run_chat_command;
use crate::cli::{
    AutomationsCommand, BenchCommand, Cli, Command, ConfigCommand, DevicePolicyArg, EnginesCommand,
    InstallFormat, InstallTarget, Provider, RuntimesCommand, SandboxToolArg, ServicesCommand,
    SetupCommand, StorageCommand,
};
// Reached only as `super::SUPPORTED_ENGINES` from `advised_commands.rs`'s test,
// so a non-test build does not carry it.
#[cfg(test)]
use crate::cli::SUPPORTED_ENGINES;
use crate::cli_audit::{cli_lifecycle_log_path, record_cli_audit_event, sanitize_log_value};
use crate::config_cmd::{config, render_config_text};
use crate::diagnose_cmd::{diagnose, fix};
use crate::engine_ipc::{run_builtin_engine_serve_http, run_builtin_engine_stdio};
use crate::engine_runtime_select::{daemon_run_argv, parse_engine_recipe_json_arg};
use crate::engines_cmd::engines;
use crate::examine_cmd::examine;
// `append_examine_runtime_state` has no caller in `main.rs` itself — it is
// re-imported only so `runtimes_cmd.rs`'s own test module can keep reaching it
// unqualified as `crate::append_examine_runtime_state`, its pre-extraction
// call-site form; gated to `#[cfg(test)]` so a non-test build doesn't carry an
// otherwise-unused import.
#[cfg(test)]
use crate::examine_report_text::append_examine_runtime_state;
use crate::examine_report_text::{
    render_engine_inventory_text_with_paths, render_examine_text, render_examine_text_with_paths,
    render_launch_summary,
};
use crate::freeform_answer::render_freeform_read_only_answer;
use crate::freeform_execution::{prepare_freeform_execution, render_freeform_execution_header};
use crate::gpu_policy::parse_gpu_indices_arg;
use crate::install_cmd::{install, therock_install_version_selector};
use crate::model_catalog_text::{
    format_bytes, render_model_registry_text_with_context_and_host,
    render_model_registry_verbose_text_with_context_and_host,
};
use crate::model_fit::{
    PlatformRuleOut, engine_ruled_out_by_platform, engine_ruled_out_by_platform_with,
};
use crate::runtimes_cmd::{current_runtime_manifest, runtimes};
use crate::serve_cmd::{ServeArgs, serve};
use crate::service_control::run_internal_sandbox_tool;
use crate::service_log_follow::follow_service_logs;
// Reached only as `super::service_action_approved` from
// `advised_commands.rs`'s test, so a non-test build does not carry it.
#[cfg(test)]
use crate::services_cmd::service_action_approved;
use crate::services_cmd::services;
use crate::services_text::{
    render_internal_status_text, render_logs_browser_text, render_logs_text,
    render_service_logs_text,
};
use crate::setup_cmd::{render_setup_status_text, setup};
use crate::uninstall::uninstall;
use crate::uninstall_plan::UninstallOptions;
use crate::update_cmd::update;

use anyhow::{Context, Result, bail};
use clap::{CommandFactory, FromArgMatches, Parser};
use rocm_core::{
    AppPaths, EndpointReadiness, RocmCliConfig, interactive_terminal, uv_cache_source,
};
use rocm_engine_protocol::DevicePolicy;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
#[cfg(test)]
use std::sync::Mutex;

/// Restore the default SIGPIPE disposition on Unix.
///
/// Rust installs `SIG_IGN` for SIGPIPE at startup, so a downstream reader
/// closing the pipe early (e.g. `rocm fix … --dry-run | head`) turns the next
/// `println!` into a panic (`failed printing to stdout: Broken pipe`, exit 101)
/// instead of the conventional quiet exit. Resetting to `SIG_DFL` makes the
/// process terminate on SIGPIPE like every other Unix CLI. Socket writes are
/// unaffected: std uses `MSG_NOSIGNAL`, so the serve/daemon paths still see a
/// normal `BrokenPipe` error rather than a signal.
#[cfg(unix)]
#[allow(unsafe_code)] // libc FFI
fn reset_sigpipe() {
    // SAFETY: installing the default handler for a signal is always safe.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
fn reset_sigpipe() {}

/// Marker error carrying a command's chosen exit code back through `main()`'s
/// ordinary return path (`rocm fix`'s codes, the declined status other
/// commands end a "no" with, see [`declined`], and `rocm examine --check`'s
/// not-ready code), instead of calling `std::process::exit` mid-stack
/// and skipping the `_log_guard` destructor held in `run()`.
///
/// `exit_code_for` recovers the code via `downcast_ref`, which searches the
/// whole error chain — wrapping the `fix()` call with `.context(...)` is
/// fine. What does break it is discarding this error instead of chaining it,
/// e.g. `.map_err(|e| anyhow!("fix failed: {e}"))`, which loses the
/// underlying type and silently falls through to the generic "Error: ..."
/// branch instead of the carried exit code.
#[derive(Debug)]
struct FixExitCode(i32);

impl std::fmt::Display for FixExitCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exited with code {}", self.0)
    }
}

impl std::error::Error for FixExitCode {}

/// What a command ends with when its `[y/N]` question was answered no: the
/// shared declined status, with nothing more printed on stderr. The caller has
/// already said what was not done (`uninstall cancelled`); a second line saying
/// the same as an error would repeat it. Returned through `exit_code_for`, so
/// it must stay in the error chain like any [`FixExitCode`].
fn declined() -> anyhow::Error {
    FixExitCode(rocm_core::confirm::DECLINED_EXIT_CODE).into()
}

/// Marker error carrying a clap usage/parse error's exit code back through
/// `main()`'s ordinary return path, for the same reason [`FixExitCode`]
/// exists: `clap::Error::exit()` calls `std::process::exit` mid-stack, which
/// would skip the `_log_guard` destructor held in `run()`. The error is
/// printed at the point it's constructed (clap knows which stream and
/// formatting a given error kind wants); this type only carries the exit
/// code onward.
#[derive(Debug)]
struct ClapExitCode(i32);

impl std::fmt::Display for ClapExitCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "clap exited with code {}", self.0)
    }
}

impl std::error::Error for ClapExitCode {}

/// Print a clap usage/parse error on the stream and in the format clap itself
/// chooses, then carry its exit code onward as a [`ClapExitCode`] instead of
/// calling `err.exit()`, which would `std::process::exit` mid-stack and skip
/// the `_log_guard` destructor.
fn clap_exit_code(err: clap::Error) -> anyhow::Error {
    let code = err.exit_code();
    let _ = err.print();
    ClapExitCode(code).into()
}

fn main() -> ExitCode {
    exit_code_for(run())
}

/// Maps `run()`'s result to a process exit code, unwrapping a `FixExitCode`
/// or `ClapExitCode` to its carried code and otherwise reproducing the
/// standard `Result<(), anyhow::Error>` `Termination` behavior (print the
/// error to stderr, exit 1).
fn exit_code_for(result: Result<()>) -> ExitCode {
    exit_code_reporting_to(result, &mut io::stderr())
}

/// [`exit_code_for`] with the error report written to `stderr`, so a test can
/// read what the user would see.
fn exit_code_reporting_to(result: Result<()>, stderr: &mut dyn Write) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if let Some(FixExitCode(code)) = e.downcast_ref::<FixExitCode>() {
                ExitCode::from(*code as u8)
            } else if let Some(ClapExitCode(code)) = e.downcast_ref::<ClapExitCode>() {
                ExitCode::from(*code as u8)
            } else {
                // Match the standard `Result<(), E>` `Termination` behavior exactly:
                // ignore a failed write here rather than `eprintln!`, which panics.
                // A caller with a closed stderr pipe must still see exit code 1, not
                // a panic that replaces it.
                let _ = writeln!(stderr, "{}", render_error_for_terminal(&e));
                ExitCode::FAILURE
            }
        }
    }
}

/// The `Error: …` report `exit_code_for` prints, in the standard `{:?}` form,
/// with terminal escape sequences and other display-altering characters
/// removed: an error can quote text this process did not write — a model's
/// tool name or argument, a provider's error body — and stderr is a terminal
/// too.
///
/// Sanitized as a whole rather than cause by cause: the standard report puts
/// each cause on its own line, and a string sequence left open ends at its
/// line, so an open sequence in one message cannot reach the next cause or the
/// `Caused by:` heading. Rebuilding the report from sanitized causes would have
/// to reproduce anyhow's layout and would drop its backtrace.
fn render_error_for_terminal(error: &anyhow::Error) -> String {
    rocm_core::terminal::sanitize_terminal_text(&format!("Error: {error:?}"))
}

fn run() -> Result<()> {
    reset_sigpipe();

    // Held for the whole process lifetime: dropping it flushes and stops the
    // non-blocking file writer, so an early drop would silently truncate the
    // log. A failed/missing `AppPaths::discover()` degrades to no logging
    // rather than a startup failure.
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let _log_guard = logging::is_enabled_for(&raw_args)
        .then(AppPaths::discover)
        .and_then(Result::ok)
        .and_then(|paths| logging::init(&paths));

    maybe_migrate_legacy_dashboard_config();
    maybe_notice_legacy_uv_cache();

    if raw_args.is_empty() {
        return launch_default();
    }

    let freeform_invocation = parse_freeform_invocation(&raw_args);
    if should_treat_as_freeform(&freeform_invocation) {
        // Inputs that look like a botched command invocation (a mistyped
        // subcommand, optionally followed by flags such as `--help`) are routed
        // to clap so it can surface a friendly "did you mean"/usage error and
        // exit, instead of dumping a request plan from the natural-language
        // planner.
        if let Some(err) = command_invocation_error(&freeform_invocation.request_args) {
            return Err(clap_exit_code(err));
        }
        return run_freeform(
            freeform_invocation.request_args.join(" "),
            freeform_invocation.approve,
        );
    }
    if freeform_invocation.approve {
        bail!(
            "global --yes is only supported for natural-language plans; run structured commands directly and use their approval flag when they define one"
        );
    }

    dispatch(parse_cli()?)
}

/// Build the root `rocm` command with its top-level subcommands ordered
/// alphabetically in `--help` output (EAI-7362), and `-V`/`--version` reporting
/// the same traceable string as `rocm version` (see [`cli_version_string`]).
///
/// clap assigns each subcommand an incrementing display order in declaration
/// order and renders the command list sorted by `(display_order, name)`.
/// Resetting every subcommand to the same display order collapses that first
/// sort key, so the visible list falls back to alphabetical name order.
///
/// The value used is clap's own default display order (999, i.e.
/// `Command::get_display_order`'s `unwrap_or`). clap appends its implicit `help`
/// subcommand *after* this runs and leaves it at that default, so matching the
/// default here lets `help` sort into its alphabetical position instead of being
/// pinned last. The regression test guards this if clap's default ever changes.
///
/// `display_name` only changes what `-V`/`--version` prints ahead of the
/// version string — verified against `--help`'s `Usage:` line and `completions`
/// output, both of which are generated from `Cli::command()` directly and so
/// bypass this override.
fn cli_command() -> clap::Command {
    Cli::command()
        .mut_subcommands(|sc| sc.display_order(999usize))
        .version(cli_version_string())
        .display_name("rocm-cli")
}

/// Parse process arguments through [`cli_command`] so `rocm --help` and
/// `rocm help` list subcommands alphabetically and `rocm -V`/`--version` print
/// the traceable version string. Mirrors the derived `Cli::parse()`, which
/// builds from `Cli::command()` directly and therefore cannot pick up either
/// override.
///
/// Returns a [`ClapExitCode`]-carrying error instead of calling
/// `clap::Error::exit()` directly, so `run()`'s caller can unwrap the code
/// after `_log_guard` has dropped rather than mid-stack. This covers both
/// places clap can fail here: `try_get_matches()` for an ordinary argv parse
/// error (a bad flag, `--help`, a missing required argument — the common
/// case), and `from_arg_matches()` for the derive step below it.
fn parse_cli() -> Result<Cli> {
    let matches = cli_command().try_get_matches().map_err(clap_exit_code)?;
    Cli::from_arg_matches(&matches).map_err(clap_exit_code)
}

/// What every version-reporting surface (`-V`/`--version`, `rocm version`, and
/// the MCP in-process handler) prints. `format_cli_version` in `build-support/version.rs`
/// computes this once from the ref and commit hash it already resolves and
/// exports it as `ROCM_CLI_VERSION`, so these surfaces cannot disagree.
///
/// A release tag `vX.Y.Z` is shown as `X.Y.Z (tag vX.Y.Z, commit <hash>)`. A branch,
/// including `main`, is shown as `0.0.0-dev (branch <ref>, commit <hash>)`, and a nightly as
/// `X.(Y+1).0-nightly.<date> (branch <ref>, commit <hash>)`. Only an
/// unresolved ref falls back to the workspace package version, which is not
/// bumped per release (see the module docs in `build-support/version.rs`).
fn cli_version_string() -> String {
    env!("ROCM_CLI_VERSION").to_owned()
}

/// The leading version of [`cli_version_string`], without the parenthetical
/// ref and hash. For one-token fields such as `rocm update`'s `cli: installed=`
/// and a problem report's `cli_version`. `build-support/version.rs` exports it beside the full
/// string, from the same function, so nothing here parses that string.
fn cli_version_number() -> String {
    env!("ROCM_CLI_VERSION_NUMBER").to_owned()
}

/// `rocm version`: the traceable build string, plus the ROCm SDK and GPU
/// driver this machine would actually use -- unlike `-V`/`--version` and the
/// MCP fast path, which stay a single terse line for scripts and in-process
/// callers.
///
/// "The ROCm SDK" prefers the active managed TheRock runtime (what `rocm`
/// itself runs engines against), falling back to a detected but unmanaged (or
/// distribution-installed) system ROCm install -- the same precedence `rocm`'s freeform "ROCm status"
/// answer already uses, just without its other, heavier probing.
fn version() -> Result<()> {
    println!("rocm-cli {}", cli_version_string());

    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let manifests = therock::load_runtime_manifests(&paths).unwrap_or_default();
    let managed = current_runtime_manifest(&config, &manifests).map(|manifest| {
        format!(
            "{} ({})",
            therock::runtime_version_display(&manifest.version),
            manifest.install_root.display()
        )
    });
    // The same detection `rocm examine` reports, so the two cannot disagree.
    println!(
        "{}",
        sdk_version_line(managed, rocm_core::detect_legacy_rocm_summary)
    );

    match rocm_core::detect_gpu_driver_version() {
        Some(version) => println!("GPU driver: {version}"),
        None => println!("GPU driver: not detected"),
    }

    Ok(())
}

/// The `ROCm SDK:` line of `rocm version`: the managed runtime where there is
/// one, otherwise what the machine's own detection found, which is an install by
/// path, the distribution's package, or both.
fn sdk_version_line(
    managed: Option<String>,
    detect_legacy: impl FnOnce() -> rocm_core::LegacyRocmSummary,
) -> String {
    if let Some(managed) = managed {
        return format!("ROCm SDK: {managed}");
    }
    let legacy = detect_legacy();
    // An install found by path is reported whether or not its version could be
    // read: the path is what was found, and the version is only what it says.
    legacy
        .describe_existing(
            |path, version| match version {
                Some(version) => format!("{version} (unmanaged install at {})", path.display()),
                None => format!("unmanaged install at {} (version unknown)", path.display()),
            },
            |sdk| {
                sdk.version.as_deref().map_or_else(
                    || "installed from the distribution (version unknown)".to_owned(),
                    |version| format!("{version} (installed from the distribution)"),
                )
            },
        )
        .map_or_else(
            || "ROCm SDK: not detected".to_owned(),
            |found| format!("ROCm SDK: {found}"),
        )
}

/// Legacy `uv` cache location, used before the cache was colocated with the managed
/// data directory. Kept relative so the check works on every platform's home dir.
const LEGACY_UV_CACHE_RELATIVE: [&str; 2] = [".cache", "uv"];

/// One-shot notice that a pre-colocation `uv` cache is still occupying space at the
/// default `uv` location. Nothing is migrated or deleted: the cache is
/// content-addressed and may be shared with unrelated `uv` projects on the machine, so
/// removing it is the user's call. Silent when the managed cache does not exist yet
/// (nothing has moved) or when an override is in effect.
fn maybe_notice_legacy_uv_cache() {
    let Ok(paths) = AppPaths::discover() else {
        return;
    };
    let cache = uv_cache_source(&paths);
    if cache.is_override() {
        return;
    }
    // Only worth mentioning once the managed cache is actually in use; otherwise the
    // legacy directory is simply the cache still being used by other tools.
    if !cache.path().is_dir() {
        return;
    }
    let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
    else {
        return;
    };
    let legacy = LEGACY_UV_CACHE_RELATIVE
        .iter()
        .fold(home, |dir, part| dir.join(part));
    if !legacy.is_dir() {
        return;
    }
    // One-shot: a standing reminder on every invocation would be noise, and the user may
    // reasonably decide to keep the legacy cache for other uv projects.
    let marker = paths.data_dir.join(".legacy-uv-cache-notice");
    if marker.exists() {
        return;
    }
    eprintln!(
        "rocm: the uv cache now lives at {}; the previous cache at {} is no longer used by rocm-cli and can be removed if no other uv project needs it",
        cache.path().display(),
        legacy.display()
    );
    let _ = fs::write(&marker, b"");
}

/// One-shot, best-effort migration of a legacy rocm-dash `config.toml` into the
/// unified `config.json`. Prints a notice when a migration runs;
/// never fails startup if the legacy file is malformed.
fn maybe_migrate_legacy_dashboard_config() {
    let Ok(paths) = AppPaths::discover() else {
        return;
    };
    match RocmCliConfig::migrate_legacy_dashboard_toml(&paths) {
        Ok(Some(legacy)) => {
            eprintln!(
                "rocm: migrated legacy dashboard config from {} into {} (the original TOML was left untouched)",
                legacy.display(),
                paths.config_path().display()
            );
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("rocm: skipped legacy dashboard config migration: {err:#}");
        }
    }
}

fn launch_default() -> Result<()> {
    refresh_startup_update_check_quietly();
    if interactive_terminal() {
        // Bare `rocm` opens the minimal launcher front door; "Open full
        // dashboard" / `d` escalates into the unified dash, "Chat" reaches the
        // Chat tab. `rocm dash` / `rocm chat` bypass the launcher. The legacy
        // TUI assistant has been retired.
        return dash::run_launcher(false);
    }

    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    print!("{}", render_launch_summary(&paths, &config));
    Ok(())
}

fn run_freeform(request: String, approve: bool) -> Result<()> {
    refresh_startup_update_check_quietly();
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let plan = freeform_planner::build_freeform_plan_with_context(&request, &paths, &config);
    if !approve
        && let Some(answer) = render_freeform_read_only_answer(&request, &plan, &paths, &config)?
    {
        print!("{answer}");
        return Ok(());
    }
    print!(
        "{}",
        freeform_planner::render_structured_request_plan(&plan, &paths)
    );
    if approve {
        execute_freeform_next_action(plan)?;
    }
    Ok(())
}

/// Returns clap's own error when a freeform request looks like a botched
/// command invocation rather than natural language, so the caller can surface
/// clap's "did you mean"/usage message and exit instead of feeding it to the
/// planner. clap's error is surfaced when it carries a subcommand suggestion (a
/// near-miss typo such as `instal` or `automatios list`) or when the request
/// includes flag-style arguments (such as `doctorgdfg --help`). Genuine prose,
/// which yields neither, is left to the planner.
fn command_invocation_error(request_args: &[String]) -> Option<clap::Error> {
    if request_args.is_empty() {
        return None;
    }
    // A real subcommand token never contains whitespace, so a single quoted
    // prose argument (such as `"is rocm installed?"`) is natural language, not a
    // mistyped subcommand. clap can still propose a near-miss suggestion for
    // such a string (`is rocm installed?` -> `install`), so guard against it
    // here and leave the request for the planner.
    if request_args[0].split_whitespace().count() > 1 {
        return None;
    }
    let argv = std::iter::once("rocm".to_owned()).chain(request_args.iter().cloned());
    let err = Cli::try_parse_from(argv).err()?;
    if err.kind() != clap::error::ErrorKind::InvalidSubcommand {
        return None;
    }
    let has_suggestion = err
        .get(clap::error::ContextKind::SuggestedSubcommand)
        .is_some();
    let has_flag = request_args.iter().any(|arg| arg.starts_with('-'));
    (has_suggestion || has_flag).then_some(err)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FreeformInvocation {
    approve: bool,
    request_args: Vec<String>,
}

fn parse_freeform_invocation(raw_args: &[String]) -> FreeformInvocation {
    if raw_args.first().is_some_and(|arg| arg == "--yes") {
        return FreeformInvocation {
            approve: true,
            request_args: raw_args[1..].to_vec(),
        };
    }

    FreeformInvocation {
        approve: false,
        request_args: raw_args.to_vec(),
    }
}

fn should_treat_as_freeform(invocation: &FreeformInvocation) -> bool {
    if invocation
        .request_args
        .first()
        .is_some_and(|arg| arg.starts_with('-'))
    {
        return false;
    }
    treat_as_natural_language(&invocation.request_args)
}

/// Takes the `StructuredRequestPlan` the caller already built (and already
/// rendered to the operator) and dispatches its next action — never rebuilds
/// it. A second, independent build here could call out to a configured cloud
/// `planner_provider` a second time; since that call is not guaranteed
/// deterministic, the plan the operator saw and the plan actually dispatched
/// could silently diverge. Reusing the one `plan` the caller already has
/// closes that gap.
fn execute_freeform_next_action(plan: freeform_planner::StructuredRequestPlan) -> Result<()> {
    let execution = prepare_freeform_execution(plan)?;
    print!("{}", render_freeform_execution_header(&execution));

    let mut argv = vec!["rocm".to_owned()];
    argv.extend(execution.action.args);
    let cli = Cli::try_parse_from(argv)?;
    dispatch(cli)
}

/// Sampling controls a caller can pass through to the underlying chat request.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ChatInferenceParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
}

fn dispatch(cli: Cli) -> Result<()> {
    // `storage` is excluded alongside the other self-referential commands: it
    // reports and reclaims disk, and the startup update check writes its own
    // record to the cache and asks the network (and on the ROCm 10 layout can
    // fetch `uv`), which a disk report should not.
    if !matches!(
        cli.command,
        Some(
            Command::Update { .. }
                | Command::Bootstrap { .. }
                | Command::Completions { .. }
                | Command::Storage { .. }
        )
    ) {
        refresh_startup_update_check_quietly();
    }

    match cli.command {
        Some(Command::Examine {
            json,
            check,
            verbose,
            framework,
        }) => examine(json, check, verbose, framework.into()),
        Some(Command::Diagnose {
            symptom,
            symptom_file,
            engine,
            top,
            json,
            distro,
            python,
            model,
            context_size,
            kv_cache_type,
            report,
            send,
        }) => {
            let symptom = symptom_input::resolve(symptom, symptom_file.as_deref())
                .map_err(|error| clap_exit_code(symptom_input::usage_error(&error)))?;
            let model = model.map(|model_ref| {
                diagnose_model::ModelQuery::new(model_ref, context_size, kv_cache_type)
            });
            let symptom = symptom.map(|text| diagnose_cmd::SymptomQuery {
                text,
                engine: engine.map(Into::into),
            });
            diagnose(symptom, top, json, distro, python, model, report, send)
        }
        // Keep this error chained rather than discarding it into a fresh
        // `anyhow!(...)` (e.g. via a `.map_err` that restringifies it) -- see
        // `FixExitCode`'s doc comment for why that would silently break its
        // exit-code-carrying downcast. `.context(...)` is fine.
        Some(Command::Fix {
            fix_id,
            yes,
            dry_run,
            device_index,
            json,
        }) => fix(fix_id, yes, dry_run, device_index, json),
        Some(Command::Version) => version(),
        Some(Command::Setup { command }) => setup(command),
        Some(Command::EngineServeHttp {
            engine,
            service_id,
            model_ref,
            host,
            port,
            device_policy,
            gpu,
            runtime_id,
            env_id,
            state_path,
            log_path,
            engine_recipe_json,
        }) => run_builtin_engine_serve_http(
            &engine,
            service_id,
            model_ref,
            host,
            port,
            &device_policy,
            parse_gpu_indices_arg(gpu.as_deref())?,
            runtime_id,
            env_id,
            state_path,
            log_path,
            parse_engine_recipe_json_arg(engine_recipe_json)?,
        ),
        Some(Command::EngineStdio { engine }) => run_builtin_engine_stdio(&engine),
        Some(Command::InternalStatus) => {
            let paths = AppPaths::discover()?;
            print!("{}", render_internal_status_text(&paths)?);
            Ok(())
        }
        Some(Command::InternalBridgeSnapshot { pretty }) => {
            let paths = AppPaths::discover()?;
            let snapshot = build_codex_bridge_snapshot(&paths)?;
            if pretty {
                println!("{}", serde_json::to_string_pretty(&snapshot)?);
            } else {
                println!("{}", serde_json::to_string(&snapshot)?);
            }
            Ok(())
        }
        Some(Command::InternalSandboxRun {
            tool,
            service_id,
            allow_native_fallback,
        }) => {
            let paths = AppPaths::discover()?;
            let value = run_internal_sandbox_tool(&paths, tool, service_id, allow_native_fallback)?;
            println!("{}", serde_json::to_string_pretty(&value)?);
            Ok(())
        }
        Some(Command::McpCall {
            name,
            arguments_json,
            arguments_file,
            allow_mutation,
        }) => {
            let paths = AppPaths::discover()?;
            let arguments_json = match arguments_file {
                Some(path) => fs::read_to_string(&path)
                    .with_context(|| format!("failed to read {}", path.display()))?,
                None => arguments_json.unwrap_or_else(|| "{}".to_owned()),
            };
            let arguments = serde_json::from_str(arguments_json.trim_start_matches('\u{feff}'))
                .with_context(|| format!("failed to parse arguments JSON for `{name}`"))?;
            let arguments = chat::mcp_call_cli_arguments(&name, arguments)?;
            let value = chat::run_internal_mcp_call(&paths, &name, arguments, allow_mutation)?;
            println!("{}", serde_json::to_string(&value)?);
            Ok(())
        }
        Some(Command::Chat {
            provider,
            model,
            prompt,
            temperature,
            top_p,
            max_tokens,
            tools,
            chat_mock,
        }) => run_chat_command(
            provider,
            model,
            prompt,
            temperature,
            top_p,
            max_tokens,
            tools,
            chat_mock,
        ),
        Some(Command::Bootstrap { command }) => bootstrap::run(command),
        Some(Command::Install { target }) => install(target),
        Some(Command::Update {
            apply,
            runtime,
            activate,
            dry_run,
            yes: _,
            json,
            timeout_secs,
        }) => update(apply, runtime, activate, dry_run, json, timeout_secs),
        Some(Command::Runtimes { command }) => runtimes(command),
        Some(Command::Storage { command }) => storage::storage(command),
        Some(Command::Engines { command }) => engines(command),
        Some(Command::Model { verbose }) => {
            let paths = AppPaths::discover()?;
            // Measure the host once and hand both renderers the same figures.
            // These were hardcoded `None`, which left every fit verdict reading
            // "unknown" and the recommendations unable to narrow to what this
            // machine can run -- a 2 TB-RAM host was told its RAM telemetry was
            // unavailable.
            let facts = model_fit::host_model_listing_facts();
            let rendered = if verbose {
                render_model_registry_verbose_text_with_context_and_host(
                    Some(&paths),
                    facts.gpu,
                    facts.host_ram_gib,
                )
            } else {
                render_model_registry_text_with_context_and_host(
                    Some(&paths),
                    facts.gpu,
                    facts.host_ram_gib,
                )
            };
            print!("{rendered}");
            Ok(())
        }
        Some(Command::Serve {
            model,
            engine,
            device,
            gpu,
            runtime_id,
            env_id,
            host,
            port,
            foreground,
            managed,
            wait,
            verbose,
            no_smoke_test,
            allow_public_bind,
            require_api_key,
            tool_call_parser,
            gpu_memory_utilization,
            temperature,
            top_p,
            max_tokens,
            api_key,
            engine_env,
        }) => serve(ServeArgs {
            model,
            engine,
            device,
            gpu,
            runtime_id,
            env_id,
            host,
            port,
            foreground,
            managed,
            wait,
            verbose,
            no_smoke_test,
            allow_public_bind,
            require_api_key,
            tool_call_parser,
            gpu_memory_utilization,
            temperature,
            top_p,
            max_tokens,
            api_key,
            engine_env,
        }),
        Some(Command::Comfyui { command }) => comfyui::run(command),
        Some(Command::Services { command }) => services(command),
        Some(Command::Remote { command }) => remote::run(command),
        Some(Command::Automations { command }) => automations(command),
        Some(Command::Config { command }) => config(command),
        Some(Command::Logs {
            service,
            follow,
            search,
            query,
        }) => {
            let paths = AppPaths::discover()?;
            if service.is_some() && (!search.is_empty() || !query.is_empty()) {
                bail!(
                    "`rocm logs` accepts either --service <service-id> or a search query, not both"
                );
            }
            if !search.is_empty() && !query.is_empty() {
                bail!(
                    "`rocm logs` accepts either --search <query> or a positional query, not both"
                );
            }
            if let Some(service_id) = service {
                if follow {
                    follow_service_logs(&paths, &service_id)?;
                } else {
                    print!("{}", render_service_logs_text(&paths, &service_id)?);
                }
            } else {
                let query = if search.is_empty() {
                    (!query.is_empty()).then(|| query.join(" "))
                } else {
                    Some(search.join(" "))
                };
                match query.as_deref() {
                    Some(query) => print!("{}", render_logs_browser_text(&paths, Some(query))),
                    None => print!("{}", render_logs_text(&paths)),
                }
            }
            Ok(())
        }
        Some(Command::Daemon { status }) => {
            if status {
                let paths = AppPaths::discover()?;
                let config = RocmCliConfig::load(&paths)?;
                print!("{}", render_daemon_text(&paths, &config));
                Ok(())
            } else {
                rocmd::run_from_args(daemon_run_argv())
            }
        }
        Some(Command::Dash {
            replay,
            demo,
            chat_mock,
        }) => dash::run(replay, demo, chat_mock, false),
        Some(Command::Bench { command }) => match command {
            BenchCommand::Load {
                endpoint,
                model,
                concurrency,
                isl,
                osl,
                requests,
                out,
                auto_ramp,
            } => dash::run_bench(dash::BenchLoadArgs {
                endpoint,
                model,
                concurrency,
                isl,
                osl,
                requests,
                out,
                auto_ramp,
            }),
        },
        Some(Command::Uninstall {
            yes,
            dry_run,
            keep_binaries,
            keep_config,
            keep_data,
            keep_cache,
            force_dev_binaries,
            force,
        }) => {
            let options = UninstallOptions {
                yes,
                dry_run,
                keep_binaries,
                keep_config,
                keep_data,
                keep_cache,
                force_dev_binaries,
            };
            uninstall::reject_force(force.is_some(), &options)?;
            uninstall(options)
        }
        Some(Command::Completions { shell }) => {
            let mut cmd = completion_command();
            clap_complete::generate(shell, &mut cmd, "rocm", &mut std::io::stdout());
            Ok(())
        }
        None => launch_default(),
    }
}

/// Build the command tree handed to `clap_complete` for shell completions.
///
/// clap_complete's AOT generators do not filter `hide = true` subcommands the
/// way `--help` does, so generating directly from `Cli::command()` would leak
/// internal verbs (e.g. `__engine-stdio`, `mcp-call`) into the completion
/// scripts. clap 4.x has no API to remove a subcommand from an existing
/// `Command`, so we rebuild the root from the derived definition while dropping
/// every hidden subcommand. The same holds for `hide = true` arguments (the
/// bash generator offers a hidden `--chat-mock`), so those are dropped too. This
/// keeps the generated completions in sync with what `--help` shows, at every
/// nesting level.
fn completion_command() -> clap::Command {
    without_hidden_subcommands(Cli::command())
}

/// Return a copy of `cmd` whose (recursive) subcommand set excludes every
/// `hide = true` subcommand, preserving the command's own settings, args, and
/// visible subcommands intact.
///
/// clap exposes no API to remove a subcommand from a `Command`
/// (`get_subcommands_mut` cannot remove, `mut_subcommands` is map-only, and
/// `subcommands`/`subcommand` only append). So we rebuild the command without
/// subcommands and re-attach only the visible ones, each filtered recursively.
fn without_hidden_subcommands(cmd: clap::Command) -> clap::Command {
    let visible: Vec<clap::Command> = cmd
        .get_subcommands()
        .filter(|sc| !sc.is_hide_set())
        .cloned()
        .map(without_hidden_subcommands)
        .collect();
    strip_subcommands(cmd).subcommands(visible)
}

/// Rebuild a `Command` without any subcommands, preserving the fields that
/// matter for completion generation (name, metadata, visible args, key
/// settings).
fn strip_subcommands(cmd: clap::Command) -> clap::Command {
    let mut bare = clap::Command::new(cmd.get_name().to_owned());
    if let Some(about) = cmd.get_about() {
        bare = bare.about(about.clone());
    }
    if let Some(long_about) = cmd.get_long_about() {
        bare = bare.long_about(long_about.clone());
    }
    if let Some(version) = cmd.get_version() {
        bare = bare.version(version.to_owned());
    }
    if let Some(long_version) = cmd.get_long_version() {
        bare = bare.long_version(long_version.to_owned());
    }
    if let Some(display_name) = cmd.get_display_name() {
        bare = bare.display_name(display_name.to_owned());
    }
    for alias in cmd.get_visible_aliases() {
        bare = bare.visible_alias(alias.to_owned());
    }
    for arg in cmd.get_arguments().filter(|arg| !arg.is_hide_set()) {
        bare = bare.arg(arg.clone());
    }
    if cmd.is_subcommand_required_set() {
        bare = bare.subcommand_required(true);
    }
    if cmd.is_arg_required_else_help_set() {
        bare = bare.arg_required_else_help(true);
    }
    bare
}

fn refresh_startup_update_check_quietly() {
    let Ok(paths) = AppPaths::discover() else {
        return;
    };
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let _ =
        therock::maybe_refresh_startup_update_check(&paths, config.active_runtime_key.as_deref());
}

/// What the user asked to do with an engine the platform gate may rule out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GatedEngineAction {
    Serve,
    Install,
}

/// Refuse `serve`, `engines install` and `engines shell` (which installs the
/// engine itself when its environment is missing) up front when the platform gate rules
/// the engine out on this host.
///
/// Takes the same decision `rocm engines list` reports as
/// `runtime: unsupported_native_windows`, and runs before runtime resolution,
/// so a native-Windows vLLM request gets the platform reason rather than an
/// unrelated "no active ROCm runtime" error, a network fetch, or a launched
/// service that dies with no output.
fn ensure_engine_allowed_on_platform(engine: &str, action: GatedEngineAction) -> Result<()> {
    refuse_if_ruled_out(engine_ruled_out_by_platform(engine), action)
}

/// The part of [`ensure_engine_allowed_on_platform`] that needs no Docker probe:
/// treats the daemon as reachable, so only the OS gate can refuse. `serve` runs
/// it first and the full gate after its own AIM pre-flight, so a request that
/// pre-flight refuses never reaches `docker info`.
fn ensure_engine_allowed_on_os(engine: &str, action: GatedEngineAction) -> Result<()> {
    refuse_if_ruled_out(engine_ruled_out_by_platform_with(engine, || true), action)
}

/// [`ensure_engine_allowed_on_platform`] with the platform decision passed in,
/// so the refusing branch is testable on any host.
fn refuse_if_ruled_out(ruled_out: PlatformRuleOut, action: GatedEngineAction) -> Result<()> {
    match platform_refusal(ruled_out, action) {
        Some(refusal) => bail!("{refusal}"),
        None => Ok(()),
    }
}

/// The refusal message for an engine, given why the platform gate already
/// ruled it out.
///
/// `ruled_out` is passed in rather than re-derived, as in
/// [`unsupported_here_for`], so both branches are unit-testable on any host.
/// Only native-Windows vLLM is refused here. The AIM conditions are left to
/// the AIM adapter, which checks Docker and GPU passthrough itself when it
/// launches; refusing them up front would be a separate behavior change.
fn platform_refusal(ruled_out: PlatformRuleOut, action: GatedEngineAction) -> Option<String> {
    match ruled_out {
        PlatformRuleOut::NativeWindowsVllm => Some(match action {
            GatedEngineAction::Serve => "vLLM is not supported on native Windows; serve it from \
                 WSL or Linux, or use the Lemonade engine (`--engine lemonade`)"
                .to_owned(),
            GatedEngineAction::Install => "vLLM is not supported on native Windows; install it \
                 from WSL or Linux, or use the Lemonade engine (`rocm engines install lemonade`)"
                .to_owned(),
        }),
        PlatformRuleOut::Allowed
        | PlatformRuleOut::NativeWindowsAim
        | PlatformRuleOut::AimDockerUnavailable => None,
    }
}

/// Shown after any activation (direct `runtimes activate`, `update --apply
/// --activate`, or an `install sdk` that switches the active runtime) that
/// recorded a previous runtime, so every path that reaches this state gives
/// the same advice — see `RuntimesCommand::Activate` in `runtimes()`,
/// `append_update_activate_summary`, and `render_sdk_install_success` for the
/// call sites.
const ROLLBACK_RECOVERY_HINT: &str = "  next step: if this causes problems, run `rocm runtimes rollback` \
to return to the runtime you just left (only one step back is remembered)";

pub(crate) const fn engine_inventory() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "lemonade",
            "default embedded Lemonade server with ROCm llama.cpp backend",
        ),
        (
            "vllm",
            "Linux/WSL ROCm GPU serving engine through external vLLM",
        ),
        (
            "aim",
            "AMD Inference Microservices (AIM) pre-built Docker serving containers",
        ),
    ]
}

const fn provider_name(provider: Provider) -> &'static str {
    match provider {
        Provider::Local => "local",
        Provider::Anthropic => "anthropic",
        Provider::Openai => "openai",
    }
}

/// The record status matching how far the endpoint got.
///
/// `Listing` maps to `running`, not `starting`: the engine is up and loading
/// normally, and `rocmd` restarts a service left in `starting` past its stale
/// window, which would kill a slow-loading model mid-load.
const fn status_for_readiness(readiness: EndpointReadiness) -> &'static str {
    match readiness {
        EndpointReadiness::Serving => "ready",
        EndpointReadiness::Listing => "running",
        EndpointReadiness::Unreachable => "starting",
    }
}

const fn device_policy_name(policy: &DevicePolicy) -> &'static str {
    match policy {
        DevicePolicy::GpuRequired => "gpu_required",
        DevicePolicy::GpuPreferred => "gpu_preferred",
        DevicePolicy::CpuOnly => "cpu_only",
    }
}

fn treat_as_natural_language(args: &[String]) -> bool {
    let Some(first) = args.first() else {
        return false;
    };
    !first.starts_with('-') && !is_structured_verb(first)
}

/// Whether `word` names a top-level `rocm` command: a subcommand of the real
/// clap tree, hidden ones and aliases included, or `help`. Read from the tree
/// so a verb added to [`Command`] is structured without being listed anywhere
/// else. `help` is the one name not in the tree: clap adds it when it builds
/// the command, after the tree this reads (the doc on `cli_command` says so).
fn is_structured_verb(word: &str) -> bool {
    word == "help"
        || Cli::command().get_subcommands().any(|subcommand| {
            subcommand.get_name() == word || subcommand.get_all_aliases().any(|alias| alias == word)
        })
}

#[cfg(test)]
pub(crate) mod tests {
    /// The dashboard's review and the CLI give the same sender notice, word for
    /// word. The dashboard shows it above the report before Approve; the CLI
    /// prints it under the report, before the mail link. `rocm-dash-tui`
    /// cannot depend on `rocm-core`, so it restates the text; this crate links
    /// both and holds them together.
    #[test]
    fn the_dashboard_approval_and_the_cli_give_the_same_sender_notice() {
        assert_eq!(
            rocm_dash_tui::ui::examine_manager::REPORT_SENDER_NOTICE,
            rocm_core::report_delivery::SENDER_NOTICE
        );
    }

    fn legacy_summary(
        paths: &[&str],
        version: Option<&str>,
        distro: Option<rocm_core::DistroSdk>,
    ) -> rocm_core::LegacyRocmSummary {
        rocm_core::LegacyRocmSummary {
            status: String::new(),
            paths: paths.iter().map(std::path::PathBuf::from).collect(),
            detail: None,
            version: version.map(str::to_owned),
            distro_sdk: distro,
        }
    }

    fn distro_sdk(version: Option<&str>) -> Option<rocm_core::DistroSdk> {
        Some(rocm_core::DistroSdk {
            package_manager: "dpkg".to_owned(),
            package: "librocm-core1".to_owned(),
            version: version.map(str::to_owned),
        })
    }

    /// `rocm version` and `rocm examine` read one detection, so a host whose only
    /// SDK is the distribution's package is not reported as having none.
    #[test]
    fn the_version_line_names_a_distribution_sdk() {
        let line = super::sdk_version_line(None, || {
            legacy_summary(&[], Some("7.1.0"), distro_sdk(Some("7.1.0")))
        });
        assert_eq!(line, "ROCm SDK: 7.1.0 (installed from the distribution)");

        let line = super::sdk_version_line(None, || legacy_summary(&[], None, distro_sdk(None)));
        assert_eq!(
            line,
            "ROCm SDK: installed from the distribution (version unknown)"
        );
    }

    #[test]
    fn the_version_line_keeps_the_other_sources() {
        assert_eq!(
            super::sdk_version_line(None, || legacy_summary(&[], None, None)),
            "ROCm SDK: not detected"
        );
        assert_eq!(
            super::sdk_version_line(None, || legacy_summary(
                &["/opt/rocm-7.2.0"],
                Some("7.2.0"),
                None
            )),
            "ROCm SDK: 7.2.0 (unmanaged install at /opt/rocm-7.2.0)"
        );
        assert_eq!(
            super::sdk_version_line(None, || legacy_summary(
                &["/opt/rocm-7.2.0"],
                Some("7.2.0"),
                distro_sdk(Some("7.1.0"))
            )),
            "ROCm SDK: 7.2.0 (unmanaged install at /opt/rocm-7.2.0); 7.1.0 (installed from the distribution)"
        );
        // A path install whose version cannot be read is still reported, alone and
        // beside a distribution package.
        assert_eq!(
            super::sdk_version_line(None, || legacy_summary(&["/opt/rocm"], None, None)),
            "ROCm SDK: unmanaged install at /opt/rocm (version unknown)"
        );
        assert_eq!(
            super::sdk_version_line(None, || legacy_summary(
                &["/opt/rocm"],
                None,
                distro_sdk(Some("7.1.0"))
            )),
            "ROCm SDK: unmanaged install at /opt/rocm (version unknown); 7.1.0 (installed from the distribution)"
        );
        // A managed runtime wins and the host is not even probed.
        assert_eq!(
            super::sdk_version_line(Some("0.9 (/m)".to_owned()), || unreachable!()),
            "ROCm SDK: 0.9 (/m)"
        );
    }

    use std::process::ExitCode;

    /// `Ok(())` must map to a clean exit so `rocm`'s successful commands don't
    /// regress to a nonzero code.
    #[test]
    fn exit_code_for_ok_is_success() {
        assert_eq!(super::exit_code_for(Ok(())), ExitCode::SUCCESS);
    }

    /// `fix()`'s marker error must carry its exact code through, since that
    /// code (2/3/4/5) is part of `rocm fix`'s documented contract.
    #[test]
    fn exit_code_for_fix_exit_code_carries_the_code() {
        let err = anyhow::Error::new(super::FixExitCode(3));
        assert_eq!(super::exit_code_for(Err(err)), ExitCode::from(3));
    }

    /// `ClapExitCode` exists so a usage/parse error can reach `main()` through
    /// the ordinary return path (letting `_log_guard` drop) instead of
    /// `clap::Error::exit()` calling `std::process::exit` mid-stack. Guard the
    /// downcast the same way `exit_code_for_fix_exit_code_carries_the_code`
    /// guards `FixExitCode`'s.
    #[test]
    fn exit_code_for_clap_exit_code_carries_the_code() {
        let err = anyhow::Error::new(super::ClapExitCode(2));
        assert_eq!(super::exit_code_for(Err(err)), ExitCode::from(2));
    }

    /// `run()`'s mistyped-subcommand branch and `parse_cli()` both route a
    /// real `clap::Error` through the production `clap_exit_code` helper
    /// (not a hand-built `ClapExitCode`), so this calls that same helper on a
    /// real parse failure to exercise the actual
    /// `clap parse failure -> clap_exit_code -> ClapExitCode -> exit_code_for`
    /// chain end to end. Reverting `clap_exit_code` to call `err.exit()`
    /// directly, or dropping its use from either call site, breaks this.
    #[test]
    fn clap_error_exit_code_survives_the_clap_exit_code_round_trip() {
        let err = command_invocation_error(&["instal".to_owned()])
            .expect("`instal` should read as a mistyped subcommand");
        let expected_code = err.exit_code();
        let result: Result<()> = Err(super::clap_exit_code(err));
        assert_eq!(
            super::exit_code_for(result),
            ExitCode::from(expected_code as u8)
        );
    }

    /// `parse_cli()` itself reads `std::env::args_os()` (via
    /// `Command::try_get_matches()`), which a unit test cannot redirect, so
    /// this exercises the same `cli_command()` builder with an explicit argv
    /// instead: an unrecognised flag is the common case `parse_cli()` was
    /// still routing through `err.exit()` before it switched from
    /// `get_matches()` to `try_get_matches()`.
    #[test]
    fn cli_command_rejects_unknown_flag_through_clap_exit_code() {
        let err = super::cli_command()
            .try_get_matches_from(["rocm", "--this-flag-does-not-exist"])
            .expect_err("an unknown flag must be a parse error");
        let expected_code = err.exit_code();
        let result: Result<()> = Err(super::clap_exit_code(err));
        assert_eq!(
            super::exit_code_for(result),
            ExitCode::from(expected_code as u8)
        );
    }

    /// The catalog manifest tells a caller that exit 2 is shared between an
    /// unknown fix-id and a malformed command line. That claim is about clap,
    /// which only this crate links, so it is proved here: a bad `rocm fix`
    /// command line really exits with the code published for `unknown_id`,
    /// through the same `clap_exit_code -> exit_code_for` chain `main` uses,
    /// and the refusal has a line starting with the `error:` the description
    /// tells a caller to look for (not `Usage:`, which a missing value does not
    /// print). The
    /// description's own wording is pinned in
    /// `rocm-core` (`the_unknown_id_description_names_the_usage_error_it_shares_a_code_with`).
    #[test]
    fn a_usage_error_exits_with_the_code_published_for_an_unknown_fix_id() {
        let manifest = rocm_core::catalog_manifest();
        let published = manifest.exit_codes["unknown_id"];
        for argv in [
            &["rocm", "fix", "--no-such-option"][..],
            &["rocm", "fix", "fix-9-igpu-dgpu", "--device-index"][..],
            &[
                "rocm",
                "fix",
                "fix-9-igpu-dgpu",
                "--device-index",
                "not-a-number",
            ][..],
        ] {
            let err = super::cli_command()
                .try_get_matches_from(argv)
                .expect_err("a malformed command line must be a parse error");
            let rendered = err.render().to_string();
            assert!(
                rendered.lines().any(|line| line.starts_with("error:"))
                    && !rendered.contains(rocm_core::fix_exit::UNKNOWN_ID_PREFIX),
                "{argv:?}: the description promises `error:` and no unknown-id message:\n{rendered}"
            );
            let result: Result<()> = Err(super::clap_exit_code(err));
            assert_eq!(
                super::exit_code_for(result),
                ExitCode::from(published as u8),
                "{argv:?}: a usage error must exit with the code the manifest names for it"
            );
        }
        assert!(
            manifest.exit_code_descriptions["unknown_id"].contains("malformed command line"),
            "the published description must warn that a usage error exits {published} too"
        );
    }

    /// A negative device index exits with one of two published codes, and the
    /// catalog says which by how it is written: `--device-index=-1` reaches the
    /// fix, which refuses it as `not_applicable`; `--device-index -1` never gets
    /// past the parser, which reads `-1` as an unknown option, a usage error that
    /// exits with the `unknown_id` code. Both go through the real parser and
    /// the same exit path `main` uses, the first through `dispatch` as well.
    /// Under `--dry-run`, so a lost guard in the runner would only preview.
    ///
    /// "Reaches the fix" holds on Windows and Linux, where fix-9 applies. On
    /// WSL it does not apply, so `apply` returns 3 from the platform gate before
    /// the runner, and the `=-1` half cannot notice a lost runner guard there;
    /// `a_negative_device_index_is_not_applicable_and_nothing_runs` in
    /// `rocm-core`'s `fix/runners.rs` holds the guard on every host.
    #[test]
    fn a_negative_device_index_reaches_the_fix_only_when_written_with_equals() {
        let manifest = rocm_core::catalog_manifest();
        let not_applicable = manifest.exit_codes["not_applicable"];
        let unknown_id = manifest.exit_codes["unknown_id"];

        let cli = super::Cli::try_parse_from([
            "rocm",
            "fix",
            "fix-9-igpu-dgpu",
            "--device-index=-1",
            "--dry-run",
        ])
        .expect("`--device-index=-1` must parse: the fix, not the parser, refuses it");
        assert!(
            matches!(
                cli.command,
                Some(super::Command::Fix {
                    device_index: Some(-1),
                    ..
                })
            ),
            "the parsed value must be -1"
        );
        let mut env = ScopedTestEnv::new();
        env.set("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1");
        let result = super::dispatch(cli);
        drop(env);
        assert_eq!(
            super::exit_code_for(result),
            ExitCode::from(not_applicable as u8),
            "`--device-index=-1` must exit with the code published as not_applicable"
        );

        let err = super::cli_command()
            .try_get_matches_from([
                "rocm",
                "fix",
                "fix-9-igpu-dgpu",
                "--device-index",
                "-1",
                "--dry-run",
            ])
            .expect_err("`--device-index -1` must be a usage error");
        let rendered = err.render().to_string();
        assert!(
            rendered.lines().any(|line| line.starts_with("error:"))
                && !rendered.contains(rocm_core::fix_exit::UNKNOWN_ID_PREFIX),
            "`--device-index -1` must be refused as a usage error:\n{rendered}"
        );
        let result: Result<()> = Err(super::clap_exit_code(err));
        assert_eq!(
            super::exit_code_for(result),
            ExitCode::from(unknown_id as u8),
            "`--device-index -1` must exit with the code published as unknown_id"
        );

        for (name, spelling) in [
            ("not_applicable", "`--device-index=-1`"),
            ("unknown_id", "`--device-index -1`"),
        ] {
            assert!(
                manifest.exit_code_descriptions[name].contains(spelling),
                "the {name} description must name {spelling}"
            );
        }
    }

    /// Any other error must still fail with exit 1, matching what
    /// `Result<(), anyhow::Error>`'s `Termination` impl already does today for
    /// every subcommand other than `fix`.
    #[test]
    fn exit_code_for_generic_error_is_failure() {
        let err = anyhow::anyhow!("boom");
        assert_eq!(super::exit_code_for(Err(err)), ExitCode::FAILURE);
    }

    /// `report` without the `Stack backtrace:` section anyhow appends when
    /// `RUST_BACKTRACE` or `RUST_LIB_BACKTRACE` is set, so the tests below
    /// compare the same text whether or not it is.
    fn without_backtrace(report: &str) -> &str {
        report
            .split_once("\n\nStack backtrace")
            .map_or(report, |(head, _)| head)
    }

    /// The report as `main` writes it to stderr: an OSC left open in the
    /// outermost context costs the rest of that line, never the `Caused by:`
    /// heading or the causes printed after it.
    #[test]
    fn an_error_report_on_stderr_carries_no_escape_and_loses_no_line() {
        let error = anyhow::anyhow!("provider said `x`")
            .context("chat request \u{9b}2Kfailed")
            .context("rocm chat could not answer\u{1b}]0;never closed");
        let mut stderr = Vec::new();
        assert_eq!(
            super::exit_code_reporting_to(Err(error), &mut stderr),
            ExitCode::FAILURE
        );
        let stderr = String::from_utf8(stderr).expect("utf-8");
        assert!(stderr.ends_with('\n'), "{stderr:?}");
        assert_eq!(
            without_backtrace(stderr.trim_end_matches('\n')),
            "Error: rocm chat could not answer\n\nCaused by:\n    0: chat request failed\n    1: provider said `x`"
        );
    }

    /// An error can quote a model's or a provider's text, and it is printed to
    /// a terminal: the escape sequences go, the text around them stays, and
    /// the `Caused by:` layout of the standard report survives.
    #[test]
    fn an_error_quoting_untrusted_text_is_printed_without_its_escapes() {
        let error = anyhow::anyhow!("provider said `x\u{1b}[2K\u{1b}]0;title\u{7}y\u{9b}1A`")
            .context("chat request failed");
        assert_eq!(
            without_backtrace(&super::render_error_for_terminal(&error)),
            "Error: chat request failed\n\nCaused by:\n    provider said `xy`"
        );
    }

    /// Exercises the real `dispatch -> fix -> FixExitCode -> exit_code_for`
    /// chain end to end, not just `exit_code_for` in isolation. Guards against
    /// a future change at the `Command::Fix` dispatch arm (e.g. discarding the
    /// error into a fresh `anyhow!(...)`) silently breaking the downcast and
    /// falling through to the generic exit 1.
    #[test]
    fn dispatch_carries_fixs_exit_code_through_to_exit_code_for() {
        // Skip the startup update check: it's a side effect unrelated to what
        // this test verifies, and could otherwise touch the network. Goes
        // through `ScopedTestEnv` so it's serialized against every other test
        // that touches process env and restored on drop even on panic.
        let mut env = ScopedTestEnv::new();
        env.set("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1");
        let cli = super::Cli {
            command: Some(super::Command::Fix {
                fix_id: Some("fix-does-not-exist".to_owned()),
                yes: true,
                dry_run: false,
                device_index: None,
                json: false,
            }),
        };
        let result = super::dispatch(cli);
        drop(env);
        assert_eq!(super::exit_code_for(result), ExitCode::from(2));
    }

    use super::*;

    // From `cli_args`, its definition, rather than through `cli`'s re-export:
    // the subcommand that names it now lives in `cli/subcommands.rs`, so `cli`
    // itself no longer reaches the type.
    use crate::cli_args::PermissionsModeArg;
    use clap::ValueEnum;
    use rocm_core::{ManagedServiceRecord, PERMISSIONS_MODE_ASK, PERMISSIONS_MODE_FULL_ACCESS};

    use crate::runtime_install_finalize::tests::finish_sdk_install_with;
    use crate::services_text::load_managed_service;

    /// Serializes and isolates tests that read or mutate process-global env vars.
    ///
    /// `std::env::set_var`/`remove_var` are `unsafe` in edition 2024 because
    /// concurrent env mutation races with any concurrent `env::var` read anywhere
    /// in the process, and `cargo test` runs these functions multi-threaded in one
    /// binary. A unique variable name does not make a mutation safe — the hazard is
    /// the mutation racing a read, not a name collision. Every test that touches
    /// env therefore holds this one process-wide lock, and each mutation is saved
    /// and restored on drop so it cannot leak into another test.
    pub(crate) struct ScopedTestEnv {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(String, Option<String>)>,
    }

    impl ScopedTestEnv {
        pub(crate) fn new() -> Self {
            static LOCK: Mutex<()> = Mutex::new(());
            let lock = LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self {
                _lock: lock,
                saved: Vec::new(),
            }
        }

        /// Clear the AMD driver-version override for the duration of the test, so
        /// a value exported in the developer's or runner's shell cannot leak into
        /// a plan and make its resolved `repo_version_expr` disagree with the
        /// assertion.
        pub(crate) fn with_amd_overrides_cleared() -> Self {
            let mut env = Self::new();
            env.clear("ROCM_CLI_AMDGPU_DRIVER_VERSION");
            env.clear("ROCM_CLI_AMDGPU_VERSION");
            env.clear("ROCM_CLI_AMDGPU_PACKAGE_RELEASE");
            env
        }

        fn save(&mut self, key: &str) {
            if !self.saved.iter().any(|(saved_key, _)| saved_key == key) {
                self.saved.push((key.to_owned(), std::env::var(key).ok()));
            }
        }

        #[allow(unsafe_code)] // std::env::set_var is unsafe in edition 2024
        pub(crate) fn set(&mut self, key: &str, value: &str) {
            self.save(key);
            unsafe {
                std::env::set_var(key, value);
            }
        }

        #[allow(unsafe_code)] // std::env::remove_var is unsafe in edition 2024
        pub(crate) fn clear(&mut self, key: &str) {
            self.save(key);
            unsafe {
                std::env::remove_var(key);
            }
        }
    }

    impl Drop for ScopedTestEnv {
        #[allow(unsafe_code)] // std::env::set_var/remove_var are unsafe in edition 2024
        fn drop(&mut self) {
            for (key, previous) in self.saved.iter().rev() {
                unsafe {
                    match previous {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    // The previous `daemon_run_argv_targets_rocmd_run_with_automations` unit test
    // only re-asserted the literals `daemon_run_argv()` returns, so it tested
    // nothing real. The intended real behavior — that this argv actually drives
    // `rocmd` into its `run --automations-enabled` foreground loop — is proven
    // end-to-end by the `daemon_runs_real_foreground_loop` integration test in
    // tests/daemon_run.rs. A non-tautological unit test would require parsing the
    // argv through `rocmd::Cli`/`rocmd::Command`, but those clap structs are
    // crate-private in rocmd and exposing them (plus their private field types
    // like `SandboxToolArg`) is more than a trivial visibility change, so the
    // tautological unit test is removed in favor of the integration coverage.

    #[test]
    fn update_apply_approval_never_credits_the_inert_yes_flag() {
        // Pins `SdkInstallApprovalSource::UpdateApply`: the update path is
        // preapproved, but it must never print a line crediting `--yes`.
        //
        // `rocm update` now *does* take a `--yes` flag, added for consistency
        // with the other mutating commands, and the deliberate decision the
        // flag's arrival called for has been made: the behaviour does not
        // change. That flag is inert by its own doc comment — applying never
        // prompts — and the dispatch above discards it (`yes: _`), so it grants
        // nothing. Crediting it would claim an approval the user never gave,
        // and on `rocm install sdk` `--yes` additionally approves running
        // `sudo`, so the claim would be doubly wrong.
        //
        // This replaces an assertion that `rocm update --help` contained no
        // `--yes` at all: a proxy for the invariant that only held while the
        // flag was absent. Pin the invariant itself so this still fails if the
        // update path is ever made to credit the flag.
        for activates in [true, false] {
            let line = therock::preapproved_install_line(
                therock::SdkInstallApprovalSource::UpdateApply { activates },
                "upgrade from installed 7.13.0 (release-wheel-gfx120X-all)",
                "7.14.0",
            );
            assert!(
                !line.contains("--yes"),
                "`rocm update --apply` (activates={activates}) credited --yes, \
                 but that flag grants it nothing: {line}"
            );
            assert!(
                line.starts_with("Requested by `rocm update --apply"),
                "the update path must name itself as the approval source: {line}"
            );
        }
    }

    #[test]
    fn completions_generate_for_every_shell() {
        use clap_complete::Shell;
        // The hidden, internal-only verbs that `--help` omits and that must
        // therefore never appear in any generated completion script. These are
        // matched as substrings of the generated text, so the hidden `status`
        // verb is intentionally excluded here: it would collide with the
        // visible `comfyui status` / `setup status` subcommands. The hidden
        // `status` verb is covered by name equality in
        // `completion_command_excludes_hidden_subcommands` instead.
        let hidden = [
            "__engine-serve-http",
            "__engine-stdio",
            "mcp-call",
            "sandbox-run",
            "bridge-snapshot",
            "bootstrap",
        ];
        for &shell in Shell::value_variants() {
            let mut cmd = completion_command();
            let mut buf: Vec<u8> = Vec::new();
            clap_complete::generate(shell, &mut cmd, "rocm", &mut buf);
            assert!(!buf.is_empty(), "no completion output for {shell:?}");
            let output = String::from_utf8(buf).expect("completion output is valid UTF-8");
            for verb in hidden {
                assert!(
                    !output.contains(verb),
                    "hidden subcommand `{verb}` leaked into {shell:?} completions"
                );
            }
            // A known visible subcommand must still be present.
            assert!(
                output.contains("examine"),
                "visible subcommand `examine` missing from {shell:?} completions"
            );
        }
    }

    #[test]
    fn completion_command_excludes_hidden_subcommands() {
        let names: Vec<String> = completion_command()
            .get_subcommands()
            .map(|sc| sc.get_name().to_owned())
            .collect();
        // Visible subcommands are preserved.
        assert!(
            names.iter().any(|n| n == "examine"),
            "filtered command tree dropped a visible subcommand; got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "completions"),
            "filtered command tree dropped `completions`; got {names:?}"
        );
        // Hidden subcommands are excluded.
        for hidden in [
            "__engine-serve-http",
            "__engine-stdio",
            "mcp-call",
            "sandbox-run",
            "bridge-snapshot",
            "bootstrap",
            "status",
        ] {
            assert!(
                !names.iter().any(|n| n == hidden),
                "filtered command tree still exposes hidden subcommand `{hidden}`; got {names:?}"
            );
        }
        // The full derived command (used for runtime dispatch) keeps them.
        let full_names: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|sc| sc.get_name().to_owned())
            .collect();
        assert!(
            full_names.iter().any(|n| n == "__engine-stdio"),
            "runtime command tree must retain hidden verbs for dispatch; got {full_names:?}"
        );
    }

    #[test]
    fn completion_command_excludes_hidden_arguments() {
        use clap_complete::Shell;
        let mut completion = completion_command();
        let has_arg = |command: &clap::Command, subcommand: &str, arg: &str| {
            command
                .find_subcommand(subcommand)
                .unwrap_or_else(|| panic!("no `{subcommand}` subcommand"))
                .get_arguments()
                .any(|candidate| candidate.get_id() == arg)
        };
        // Visible arguments are preserved.
        assert!(has_arg(&completion, "dash", "demo"));
        assert!(has_arg(&completion, "uninstall", "force_dev_binaries"));
        // Hidden arguments are excluded.
        for (subcommand, arg) in [
            ("chat", "chat_mock"),
            ("dash", "chat_mock"),
            ("uninstall", "force"),
        ] {
            assert!(
                !has_arg(&completion, subcommand, arg),
                "the completion tree still exposes hidden `{arg}` on `{subcommand}`"
            );
        }
        // The full derived command (used for runtime dispatch) keeps them, so
        // a hidden option is still accepted.
        let full = Cli::command();
        assert!(has_arg(&full, "dash", "chat_mock"));
        assert!(has_arg(&full, "uninstall", "force"));
        // And the generated script does not offer the flag.
        let mut script = Vec::new();
        clap_complete::generate(Shell::Bash, &mut completion, "rocm", &mut script);
        let script = String::from_utf8(script).expect("completion output is valid UTF-8");
        assert!(
            !script.contains("--chat-mock"),
            "the bash completions must not offer --chat-mock"
        );
    }

    #[test]
    fn completions_command_is_structured_not_freeform() {
        use clap_complete::Shell;
        for &shell in Shell::value_variants() {
            let shell_arg = shell.to_string();
            let invocation =
                parse_freeform_invocation(&["completions".to_owned(), shell_arg.clone()]);
            assert!(
                !should_treat_as_freeform(&invocation),
                "`completions {shell_arg}` must dispatch as a structured command, not freeform"
            );
            // It must also parse cleanly through the structured clap parser.
            let cli = Cli::try_parse_from(["rocm", "completions", &shell_arg])
                .expect("completions <shell> should parse via Cli");
            assert!(matches!(cli.command, Some(Command::Completions { .. })));
        }
    }

    #[test]
    fn completions_rejects_unknown_shell() {
        // An unrecognized shell must be a hard parse error (non-zero exit in
        // `main`), not silently treated as natural language or accepted.
        let invocation =
            parse_freeform_invocation(&["completions".to_owned(), "notashell".to_owned()]);
        assert!(
            !should_treat_as_freeform(&invocation),
            "`completions notashell` must stay on the structured path so clap reports the error"
        );
        let parsed = Cli::try_parse_from(["rocm", "completions", "notashell"]);
        assert!(
            parsed.is_err(),
            "an unknown shell must fail to parse rather than being accepted"
        );
    }

    pub(crate) fn test_app_paths() -> AppPaths {
        AppPaths {
            config_dir: PathBuf::from("C:/Users/test/.rocm"),
            data_dir: PathBuf::from("D:/rocm-data"),
            cache_dir: PathBuf::from("D:/rocm-data/cache"),
        }
    }

    #[test]
    fn freeform_invocation_supports_leading_yes_for_natural_language_only() {
        let invocation = parse_freeform_invocation(&[
            "--yes".to_owned(),
            "please".to_owned(),
            "serve".to_owned(),
            "qwen3.5".to_owned(),
            "with".to_owned(),
            "vllm".to_owned(),
        ]);

        assert!(invocation.approve);
        assert!(should_treat_as_freeform(&invocation));
        assert_eq!(
            invocation.request_args,
            vec![
                "please".to_owned(),
                "serve".to_owned(),
                "qwen3.5".to_owned(),
                "with".to_owned(),
                "vllm".to_owned(),
            ]
        );

        let structured = parse_freeform_invocation(&[
            "--yes".to_owned(),
            "install".to_owned(),
            "sdk".to_owned(),
            "--dry-run".to_owned(),
        ]);
        assert!(structured.approve);
        assert!(!treat_as_natural_language(&structured.request_args));
        assert!(!should_treat_as_freeform(&structured));
    }

    #[test]
    fn freeform_invocation_rejects_unquoted_structured_command_names_after_yes() {
        let invalid_install = parse_freeform_invocation(&[
            "--yes".to_owned(),
            "install".to_owned(),
            "sdk".to_owned(),
            "--bad-flag".to_owned(),
        ]);
        let invalid_serve = parse_freeform_invocation(&[
            "--yes".to_owned(),
            "serve".to_owned(),
            "qwen3.5".to_owned(),
            "with".to_owned(),
            "vllm".to_owned(),
        ]);

        assert!(!should_treat_as_freeform(&invalid_install));
        assert!(!should_treat_as_freeform(&invalid_serve));
    }

    #[test]
    fn freeform_invocation_rejects_flag_shaped_yes_request() {
        let help = parse_freeform_invocation(&["--yes".to_owned(), "--help".to_owned()]);
        let bad_flag = parse_freeform_invocation(&["--yes".to_owned(), "--bad-flag".to_owned()]);

        assert!(!should_treat_as_freeform(&help));
        assert!(!should_treat_as_freeform(&bad_flag));
    }

    #[test]
    fn close_subcommand_typo_yields_clap_suggestion() {
        let err = command_invocation_error(&["instal".to_owned()])
            .expect("a close typo should surface a clap subcommand suggestion");
        let message = err.to_string();
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert!(message.contains("install"));
    }

    #[test]
    fn mistyped_command_with_flags_yields_clap_error() {
        // `doctorgdfg --help` is a botched command invocation, not prose, so it
        // should surface clap's usage error rather than a planner request plan.
        let err = command_invocation_error(&["doctorgdfg".to_owned(), "--help".to_owned()])
            .expect("a command-like token followed by a flag should yield a clap error");
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert!(err.to_string().contains("doctorgdfg"));
    }

    #[test]
    fn mistyped_command_with_trailing_argument_yields_suggestion() {
        // A near-miss subcommand followed by a normal (non-flag) argument should
        // still surface clap's suggestion instead of falling to the planner.
        let err = command_invocation_error(&["automatios".to_owned(), "list".to_owned()])
            .expect("a near-miss subcommand with a trailing arg should yield a clap suggestion");
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert!(err.to_string().contains("automations"));
    }

    #[test]
    fn natural_language_request_has_no_subcommand_suggestion() {
        // Multi-word prose requests stay with the planner.
        assert!(command_invocation_error(&["please".to_owned(), "install".to_owned()]).is_none());
        // A single token with no near match is left for the planner too.
        assert!(command_invocation_error(&["zzzzzzzz".to_owned()]).is_none());
        // Prose that happens to be a single quoted argument is not command-like.
        assert!(command_invocation_error(&["please install rocm".to_owned()]).is_none());
        // A single quoted prose request that clap can fuzzily match to a
        // subcommand (`is rocm installed?` -> `install`) must still reach the
        // planner rather than exiting with clap's suggestion.
        assert!(command_invocation_error(&["is rocm installed?".to_owned()]).is_none());
        assert!(command_invocation_error(&["how do i setup comfyui".to_owned()]).is_none());
    }

    #[test]
    fn config_set_permissions_sets_mode() {
        // The SetPermissions handler logic: set permissions.mode, save, reload.
        let (root, paths) = test_paths("config-permissions");
        let mut config = RocmCliConfig::load(&paths).expect("load default config");
        assert_eq!(config.permissions.mode_label(), PERMISSIONS_MODE_ASK);
        // Mirror the SetPermissions handler mutation.
        config.permissions.mode = PermissionsModeArg::FullAccess.as_str().to_owned();
        config.save(&paths).expect("save config");
        let reloaded = RocmCliConfig::load(&paths).expect("reload config");
        assert_eq!(
            reloaded.permissions.mode_label(),
            PERMISSIONS_MODE_FULL_ACCESS
        );
        assert!(reloaded.permissions.full_access_enabled());
        // And back to ask.
        let mut config = reloaded;
        config.permissions.mode = PermissionsModeArg::Ask.as_str().to_owned();
        config.save(&paths).expect("save config");
        let reloaded = RocmCliConfig::load(&paths).expect("reload config");
        assert_eq!(reloaded.permissions.mode_label(), PERMISSIONS_MODE_ASK);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn service_records_tolerate_unknown_fields_but_not_missing_required_ones() -> Result<()> {
        // A remote may run a different CLI version than the machine driving it.
        // Newer fields it emits must not break an older parser, or a version skew
        // turns every remote command into a parse error; a genuinely absent
        // required field must still fail, and name itself when it does.
        // Built from a real record rather than hand-written JSON, so the fixture
        // cannot drift out of step with the struct and quietly stop testing the
        // thing it claims to.
        let (root, paths) = test_paths("services-json-contract");
        paths.ensure()?;
        let record = ManagedServiceRecord::new(
            &paths,
            "svc-a",
            "vllm",
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            11440,
            "managed",
            4242,
            None,
            None,
            None,
        );
        let mut value = serde_json::to_value(&record)?;
        let _ = fs::remove_dir_all(root);
        let fields = value
            .as_object_mut()
            .expect("a service record serializes as a JSON object");

        fields.insert(
            "a_field_from_a_newer_release".to_owned(),
            serde_json::Value::Bool(true),
        );
        let parsed: ManagedServiceRecord = serde_json::from_value(value.clone())
            .context("a newer remote's extra fields must not break an older parser")?;
        assert_eq!(parsed.service_id, "svc-a");
        assert_eq!(parsed.port, 11440);

        value
            .as_object_mut()
            .expect("still an object")
            .remove("port")
            .expect("port was present before removal");
        let error = serde_json::from_value::<ManagedServiceRecord>(value)
            .expect_err("a missing required field must be rejected, not defaulted")
            .to_string();
        assert!(
            error.contains("port"),
            "the error should name the missing field, got: {error}"
        );
        Ok(())
    }

    /// Plant a managed-service record plus every artifact it owns: the log and
    /// endpoint key beside the manifest in `services_dir`, and the engine state
    /// file under `<data>/engines/<engine>/state/`.
    pub(crate) fn plant_service_record(
        paths: &AppPaths,
        service_id: &str,
        status: &str,
        supervisor_pid: u32,
    ) -> Result<ManagedServiceRecord> {
        let record =
            plant_service_record_without_its_key(paths, service_id, status, supervisor_pid)?;
        endpoint_keys::store_endpoint_api_key(paths, service_id, "test-key")?;
        Ok(record)
    }

    /// Everything [`plant_service_record`] writes *except* the owner-only endpoint
    /// key: the manifest, the log, and the engine state file.
    ///
    /// Split out for the launch-lock test below, which writes the key itself —
    /// as `serve` does, before the record — and then has to publish the record
    /// without touching the key again. Planting the key a second time there
    /// would re-create whatever `prune` had already deleted, turning that test's
    /// key assertions into assertions about this helper: they would hold whether
    /// or not the sweep had swept.
    pub(crate) fn plant_service_record_without_its_key(
        paths: &AppPaths,
        service_id: &str,
        status: &str,
        supervisor_pid: u32,
    ) -> Result<ManagedServiceRecord> {
        plant_service_record_on_runtime(
            paths,
            service_id,
            "vllm",
            status,
            supervisor_pid,
            None,
            None,
        )
    }

    /// [`plant_service_record_without_its_key`] with the three fields the runtime-activation
    /// tests need to vary: the engine (self-managed engines are never stale),
    /// the recorded runtime key, and the environment pin.
    pub(crate) fn plant_service_record_on_runtime(
        paths: &AppPaths,
        service_id: &str,
        engine: &str,
        status: &str,
        supervisor_pid: u32,
        runtime_id: Option<&str>,
        env_id: Option<&str>,
    ) -> Result<ManagedServiceRecord> {
        let mut record = ManagedServiceRecord::new(
            paths,
            service_id,
            engine,
            "qwen",
            "Qwen/Qwen3.5",
            "127.0.0.1",
            9,
            "managed",
            supervisor_pid,
            runtime_id.map(ToOwned::to_owned),
            env_id.map(ToOwned::to_owned),
            Some("gpu_required".to_owned()),
        );
        status.clone_into(&mut record.status);
        record.write()?;
        fs::write(&record.log_path, "engine output\n")?;
        fs::create_dir_all(
            record
                .engine_state_path
                .parent()
                .context("engine state path has a parent")?,
        )?;
        // Mirror the planted status: `refresh_from_engine_state` adopts whatever
        // this file says, so a mismatched value would silently demote the record
        // before the code under test ever sees it.
        fs::write(
            &record.engine_state_path,
            serde_json::to_vec(&serde_json::json!({ "status": status }))?,
        )?;
        Ok(record)
    }

    #[test]
    fn services_is_structured_not_freeform() {
        let invocation = parse_freeform_invocation(&["services".to_owned()]);
        assert!(!should_treat_as_freeform(&invocation));
        Cli::try_parse_from(["rocm", "services"]).expect("services should be a real command");
        Cli::try_parse_from(["rocm", "services", "list"])
            .expect("services list should be a real command");
        Cli::try_parse_from(["rocm", "services", "logs", "svc-qwen"])
            .expect("services logs should be a real command");
        Cli::try_parse_from(["rocm", "services", "stop", "svc-qwen", "--yes"])
            .expect("services stop should accept --yes");
        Cli::try_parse_from(["rocm", "services", "restart", "svc-qwen", "--yes"])
            .expect("services restart should accept --yes");
    }

    /// Every top-level command name in the clap tree, hidden ones and aliases
    /// included, dispatches as a structured command and never as a prose
    /// request. The names are read from the tree, so a command added to
    /// [`Command`] is covered without an edit here. It checks the commands
    /// the tree has at the moment it runs, so reverting `is_structured_verb`
    /// to a hand-written list holding the same names leaves it green; what
    /// it adds over the hand-written guard test is the forward property,
    /// that a command added later fails here until it routes as structured.
    #[test]
    fn every_top_level_command_is_structured_not_freeform() {
        let cli = Cli::command();
        let mut checked = 0_usize;
        for subcommand in cli.get_subcommands() {
            for name in std::iter::once(subcommand.get_name()).chain(subcommand.get_all_aliases()) {
                assert!(
                    !treat_as_natural_language(&[name.to_owned()]),
                    "`{name}` is a top-level command but would be treated as a natural-language request"
                );
                checked += 1;
            }
        }
        // The aliases are part of what is walked: `comfy` and `models` are
        // aliases of `comfyui` and `model`, so there are more names than commands.
        assert!(
            checked > cli.get_subcommands().count(),
            "no alias was walked, so the alias lookup is untested"
        );
        assert!(
            !treat_as_natural_language(&["help".to_owned()]),
            "`help` is added by clap when it builds the command, after the tree is read"
        );
        assert!(
            treat_as_natural_language(&["please".to_owned(), "serve".to_owned()]),
            "a prose request must still go to the natural-language planner"
        );
    }

    #[test]
    fn remote_is_structured_not_freeform() {
        // `rocm remote …` reads like a plain-English request, so if `remote` were
        // not a command of the clap tree (`is_structured_verb` reads it from
        // there) the natural-language planner would swallow it and the real
        // command would become unreachable. This pins that for `remote`, with a
        // real invocation of it.
        let invocation = parse_freeform_invocation(&[
            "remote".to_owned(),
            "targets".to_owned(),
            "--tag".to_owned(),
            "gpu".to_owned(),
        ]);
        assert!(!treat_as_natural_language(&invocation.request_args));
        assert!(!should_treat_as_freeform(&invocation));

        Cli::try_parse_from(["rocm", "remote", "targets"])
            .expect("remote targets should be a real command");
        Cli::try_parse_from(["rocm", "remote", "targets", "--tag", "gpu"])
            .expect("remote targets should accept a tag filter");
        // The group has no useful default action, so a bare `rocm remote` must
        // show help rather than silently doing something.
        Cli::try_parse_from(["rocm", "remote"])
            .expect_err("bare `rocm remote` should require a subcommand");
    }

    /// These nested forms and aliases parse as real commands. Which top-level
    /// names route as structured is held by
    /// `every_top_level_command_is_structured_not_freeform`, which reads them from
    /// the tree.
    #[test]
    fn nested_cli_forms_parse() {
        Cli::try_parse_from(["rocm", "setup"]).expect("setup should parse");
        Cli::try_parse_from(["rocm", "bootstrap"]).expect("bootstrap setup should parse");
        Cli::try_parse_from(["rocm", "setup", "status"]).expect("setup status should parse");
        Cli::try_parse_from(["rocm", "setup", "reset"]).expect("setup reset should parse");
        Cli::try_parse_from(["rocm", "models"]).expect("models alias should parse");
        Cli::try_parse_from(["rocm", "comfyui", "status"]).expect("comfyui status should parse");
        Cli::try_parse_from(["rocm", "comfyui", "logs", "--lines", "3"])
            .expect("comfyui logs should parse");
        Cli::try_parse_from(["rocm", "comfyui", "stop"]).expect("comfyui stop should parse");
        Cli::try_parse_from(["rocm", "comfy", "logs"]).expect("comfy alias should parse");
    }

    /// The two runtimes every activation/reconciliation test switches between.
    pub(crate) const OLD_RUNTIME_KEY: &str = "release-pip-gfx120x-all-7-12-0";
    pub(crate) const NEW_RUNTIME_KEY: &str = "release-pip-gfx120x-all-7-13-0";

    #[test]
    fn runtime_activation_restart_services_requires_yes() {
        // The caller passes the runtime the user actually typed, so the hint is
        // copy-pasteable. A literal `<runtime_key>` here would assert a string
        // the CLI never prints.
        let error = runtime_services::ensure_service_restart_approved(
            true,
            false,
            &format!("activate {NEW_RUNTIME_KEY}"),
        )
        .expect_err("restarting local servers must not happen without --yes")
        .to_string();

        assert!(
            error.contains("requires --yes"),
            "the refusal must name the missing approval:\n{error}"
        );
        assert!(
            error.contains(&format!(
                "rocm runtimes activate {NEW_RUNTIME_KEY} --restart-services --yes"
            )),
            "this path never prompts, so the refusal must spell out the command \
             that does work, with the runtime the user asked for:\n{error}"
        );

        assert!(
            runtime_services::ensure_service_restart_approved(
                true,
                true,
                &format!("activate {NEW_RUNTIME_KEY}")
            )
            .is_ok(),
            "--yes is the approval this path accepts"
        );
        assert!(
            runtime_services::ensure_service_restart_approved(false, false, "rollback").is_ok(),
            "a rollback that restarts nothing needs no approval"
        );
        // The hint is built per command, so the one error it can make is naming
        // the other one — and `rocm runtimes activate ... --restart-services
        // --yes` told to a user who just ran `rollback` would switch the runtime
        // rather than restore it.
        let rollback_error =
            runtime_services::ensure_service_restart_approved(true, false, "rollback")
                .expect_err("rollback restarts local servers too, so it needs --yes as well")
                .to_string();
        assert!(
            rollback_error.contains("Try: rocm runtimes rollback --restart-services --yes"),
            "the rollback refusal must name rollback, not activate:\n{rollback_error}"
        );
    }

    #[test]
    fn pinning_a_service_record_to_a_runtime_drops_its_env_pin() -> Result<()> {
        let (root, paths) = test_paths("service-runtime-pin");
        paths.ensure()?;
        plant_service_record_on_runtime(
            &paths,
            "svc-pinned",
            "vllm",
            "starting",
            std::process::id(),
            Some(OLD_RUNTIME_KEY),
            Some("custom-env"),
        )?;

        let previous =
            runtime_services::pin_service_record_to_runtime(&paths, "svc-pinned", NEW_RUNTIME_KEY)?;
        let repinned = load_managed_service(&paths, "svc-pinned")?;
        assert_eq!(
            previous,
            runtime_services::ServiceRuntimePin {
                runtime_id: Some(OLD_RUNTIME_KEY.to_owned()),
                env_id: Some("custom-env".to_owned()),
            }
        );

        runtime_services::restore_service_record_pin(&paths, "svc-pinned", previous)?;
        let restored = load_managed_service(&paths, "svc-pinned")?;
        let _ = fs::remove_dir_all(&root);

        assert_eq!(repinned.runtime_id.as_deref(), Some(NEW_RUNTIME_KEY));
        assert_eq!(
            repinned.env_id, None,
            "`builtin_engine_serve_http_args` leaves `--runtime-id` out of the \
             child's argv whenever `env_id` is set, so a record that kept its \
             env pin would be restarted onto a runtime nobody chose while \
             claiming the new key"
        );
        assert_eq!(restored.runtime_id.as_deref(), Some(OLD_RUNTIME_KEY));
        assert_eq!(restored.env_id.as_deref(), Some("custom-env"));
        Ok(())
    }

    #[test]
    fn a_failed_restart_is_counted_by_whether_the_server_is_still_up() -> Result<()> {
        let (root, paths) = test_paths("service-restart-failure-counting");
        paths.ensure()?;
        // Refused BEFORE the stop, so this server is still serving from the
        // runtime the activation switched away from when the attempt returns.
        let mut still_up = plant_service_record_on_runtime(
            &paths,
            "svc-public",
            "vllm",
            "starting",
            std::process::id(),
            Some(OLD_RUNTIME_KEY),
            None,
        )?;
        still_up.host = "0.0.0.0".to_owned();
        still_up.write()?;
        endpoint_keys::clear_endpoint_api_key(&paths, "svc-public");
        // Refused AFTER the stop, so this one really is down.
        let mut taken_down = plant_service_record_on_runtime(
            &paths,
            "svc-cpu-policy",
            "vllm",
            "starting",
            std::process::id(),
            Some(OLD_RUNTIME_KEY),
            None,
        )?;
        taken_down.device_policy = Some("cpu_only".to_owned());
        taken_down.write()?;
        let stale_entry = |service_id: &str| runtime_services::RuntimeServiceEntry {
            service_id: service_id.to_owned(),
            engine: "vllm".to_owned(),
            recorded_runtime: Some(OLD_RUNTIME_KEY.to_owned()),
        };
        let mut services = runtime_services::RuntimeServiceReconciliation {
            stale: vec![stale_entry("svc-public"), stale_entry("svc-cpu-policy")],
            ..runtime_services::RuntimeServiceReconciliation::default()
        };

        runtime_services::restart_stale_runtime_services(&paths, NEW_RUNTIME_KEY, &mut services);
        let rendered =
            runtime_services::render_runtime_service_reconciliation(&services, NEW_RUNTIME_KEY);
        let exit_error = format!(
            "{:#}",
            runtime_services::bail_on_failed_service_restarts(&services)
                .expect_err("a failed restart must make the command exit non-zero")
        );
        let _ = fs::remove_dir_all(&root);

        assert_eq!(services.failed.len(), 2, "{services:?}");
        assert!(
            services.restarted.is_empty(),
            "a server that never came back up on the new runtime must not be \
             counted as restarted; `services_restarted` is what the report \
             offers as the good news: {services:?}"
        );
        assert_eq!(
            services.stale,
            vec![stale_entry("svc-public")],
            "a restart refused before the stop leaves the server serving from \
             the runtime it recorded, so dropping it under-reports a live \
             server on the previous runtime exactly the way counting a moved \
             one over-reported it; the server the attempt took down is not \
             serving from anything and must not be listed: {services:?}"
        );
        assert!(
            rendered.contains("services_on_previous_runtime: 1")
                && rendered.contains(&format!(
                    "- svc-public engine=vllm recorded_runtime={OLD_RUNTIME_KEY}"
                )),
            "the count and the line beneath it both describe what is actually \
             still serving:\n{rendered}"
        );
        assert!(
            rendered.contains("services_restart_failed: 2"),
            "every failure is reported, whichever side of the stop it fell \
             on:\n{rendered}"
        );
        assert!(
            !rendered.contains("--restart-services --yes` to move them"),
            "advising a flag the user just passed is advice that cannot help:\n{rendered}"
        );
        assert!(
            exit_error.contains("stopped by the attempt and are no longer serving: svc-cpu-policy"),
            "the server the attempt took down has to be named as down:\n{exit_error}"
        );
        assert!(
            exit_error.contains("still serving from the runtime they recorded")
                && exit_error.contains("svc-public"),
            "telling this user the server is down sends them away from a live \
             server on the runtime they just switched off:\n{exit_error}"
        );
        Ok(())
    }

    #[test]
    fn a_failed_restart_with_nothing_left_serving_is_reported_as_stopped() {
        // No entry survives in `stale`, i.e. the failure left no server read
        // back as live. That input — not a failed restart in general — is what
        // makes "stopped by the attempt" the right thing to say here.
        let services = runtime_services::RuntimeServiceReconciliation {
            failed: vec![runtime_services::FailedServiceRestart {
                service_id: "svc-a".to_owned(),
                error: "boom".to_owned(),
            }],
            ..runtime_services::RuntimeServiceReconciliation::default()
        };

        let error = runtime_services::bail_on_failed_service_restarts(&services)
            .expect_err("a failed restart must make the command exit non-zero")
            .to_string();

        assert!(error.contains("svc-a"), "{error}");
        assert!(
            error.contains("stopped by the attempt"),
            "nothing was read back as still serving, so this failure is one the \
             attempt left down — a report that says it keeps serving sends the \
             user away from an outage:\n{error}"
        );
        assert!(
            !error.contains("still serving"),
            "the still-serving clause describes servers read back as live; \
             naming one when none was read back would count the same failure \
             twice and point the user at a server that is not there:\n{error}"
        );
        assert!(
            error.contains("rocm services restart svc-a --yes")
                || error.contains("rocm services restart <id> --yes"),
            "the error must name the command that brings it back:\n{error}"
        );
    }

    // A respawn is "serving" only when the restart saw an inference request
    // succeed, which is the one way it leaves the record at `ready`. The other
    // statuses it can return — the endpoint lists the model, or nothing answered
    // within the wait — are a server that was moved and not yet confirmed, and
    // neither is rolled back: the record keeps naming the runtime it was moved to.
    // Mutation: matching `running` or `starting` as well as `ready` in
    // `restart_service_onto_runtime_with` makes the outcomes list differ.
    #[test]
    fn a_restart_counts_as_serving_only_when_the_respawned_server_is_ready() -> Result<()> {
        let (root, paths) = test_paths("service-restart-outcome");
        paths.ensure()?;
        let mut outcomes = Vec::new();
        let mut recorded_runtimes = Vec::new();
        for (service_id, status) in [
            ("svc-ready", "ready"),
            ("svc-running", "running"),
            ("svc-starting", "starting"),
        ] {
            plant_service_record_on_runtime(
                &paths,
                service_id,
                "vllm",
                "starting",
                std::process::id(),
                Some(OLD_RUNTIME_KEY),
                None,
            )?;
            outcomes.push(runtime_services::restart_service_onto_runtime_with(
                &paths,
                service_id,
                NEW_RUNTIME_KEY,
                |restart_paths, id, _pin| {
                    let mut record = load_managed_service(restart_paths, id)?;
                    status.clone_into(&mut record.status);
                    Ok(record)
                },
            )?);
            recorded_runtimes.push(load_managed_service(&paths, service_id)?.runtime_id);
        }
        let _ = fs::remove_dir_all(&root);

        assert_eq!(
            outcomes,
            vec![
                runtime_services::ServiceRestartOutcome::Serving,
                runtime_services::ServiceRestartOutcome::NotConfirmed {
                    status: "running".to_owned()
                },
                runtime_services::ServiceRestartOutcome::NotConfirmed {
                    status: "starting".to_owned()
                },
            ]
        );
        assert!(
            recorded_runtimes
                .iter()
                .all(|runtime| runtime.as_deref() == Some(NEW_RUNTIME_KEY)),
            "a respawned server stays recorded on the runtime it was moved to, \
             confirmed or not: {recorded_runtimes:?}"
        );
        Ok(())
    }

    #[test]
    fn install_sdk_survives_an_engine_install_failure() -> Result<()> {
        let (_root, paths) = test_paths("install-sdk-engine-failure");

        // The complement, and the reason the catch exists at all: the SDK is installed
        // and usable, only a separately retryable step is missing. Failing here would
        // throw away a multi-gigabyte install over an unreachable engine index.
        let (result, _) = finish_sdk_install_with(
            &paths,
            Err(anyhow::anyhow!(
                "failed to reach the engine index: dns error"
            )),
        );
        assert!(
            result.is_ok(),
            "an engine install failure must not discard a good SDK install: {:?}",
            result.err()
        );

        let actions: Vec<String> = rocm_core::load_recent_audit_events(&paths, 10)?
            .into_iter()
            .map(|event| event.action)
            .collect();
        assert!(actions.iter().any(|action| action == "install_sdk"));
        assert!(
            actions.iter().any(|action| action == "engine_auto_install"),
            "the engine failure must still be recorded: {actions:?}"
        );
        Ok(())
    }

    pub(crate) fn test_runtime_manifest_for_update(
        runtime_key: &str,
        runtime_id: &str,
        family: &str,
        version: &str,
    ) -> therock::InstalledRuntimeManifest {
        therock::InstalledRuntimeManifest {
            runtime_key: runtime_key.to_owned(),
            runtime_id: runtime_id.to_owned(),
            channel: "release".to_owned(),
            format: "wheel".to_owned(),
            family: family.to_owned(),
            family_source: "test".to_owned(),
            version: version.to_owned(),
            install_root: PathBuf::from("runtime-root"),
            selected_artifact_url: "https://example.invalid/therock".to_owned(),
            source_layout_generation: None,
            index_url: Some("https://example.invalid/therock".to_owned()),
            tarball_file_name: None,
            python_launcher: Some("python".to_owned()),
            python_executable: Some("python".to_owned()),
            pip_cache_dir: None,
            rocm_sdk: None,
            sdk_torch: None,
            wheel_composition: None,
            read_only: false,
            imported_from: None,
            devel: true,
            installed_at_unix_ms: 1,
        }
    }

    /// How `classify_service_runtime_state` sorts a record against the runtime
    /// being activated when the manifest list is complete: a server already on
    /// that runtime matches, the same record is stale once a different runtime
    /// is activated, a family id shared by two installs is reported rather than
    /// guessed, one that resolves to a single install matches that install, and
    /// a record naming no runtime is unknown.
    ///
    /// It does not isolate the exact-key fast path: `runtime_manifest_for_selector`
    /// resolves an exact key too, so every exact-key assertion here still holds
    /// without that arm. `a_record_naming_the_active_runtime_matches_without_any_manifest_to_resolve_it`
    /// covers it.
    #[test]
    fn classifying_a_service_against_the_runtime_it_already_runs_on() {
        let (root, paths) = test_paths("classify-service-runtime-state");
        paths.ensure().unwrap();
        let manifests = vec![
            test_runtime_manifest_for_update(
                OLD_RUNTIME_KEY,
                "therock-release:gfx120X-all",
                "gfx120X-all",
                "7.12.0",
            ),
            test_runtime_manifest_for_update(
                NEW_RUNTIME_KEY,
                "therock-release:gfx120X-all",
                "gfx120X-all",
                "7.13.0",
            ),
        ];
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-classify",
            "vllm",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            9,
            "managed",
            1,
            None,
            None,
            None,
        );

        record.runtime_id = Some(OLD_RUNTIME_KEY.to_owned());
        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &manifests, OLD_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Matches,
            "a server already on the runtime being activated is not left behind"
        );
        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &manifests, NEW_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Stale {
                recorded: OLD_RUNTIME_KEY.to_owned()
            },
            "activating past it makes the same record stale"
        );

        // A family id both installed versions share resolves to neither, so it
        // stays Stale rather than silently matching one of them.
        record.runtime_id = Some("therock-release:gfx120X-all".to_owned());
        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &manifests, OLD_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Stale {
                recorded: "therock-release:gfx120X-all".to_owned()
            },
            "an ambiguous family id is reported rather than assumed correct"
        );

        // The family-resolution arm itself, which the ambiguous case above does
        // not reach: one install carrying the family id resolves to it, and a
        // server already on the runtime being activated must not be reported as
        // left behind — `--restart-services` would otherwise stop and respawn it
        // for nothing.
        let one_install_of_the_family = vec![test_runtime_manifest_for_update(
            NEW_RUNTIME_KEY,
            "therock-release:gfx120X-all",
            "gfx120X-all",
            "7.13.0",
        )];
        assert_eq!(
            runtime_services::classify_service_runtime_state(
                &record,
                &one_install_of_the_family,
                NEW_RUNTIME_KEY
            ),
            runtime_services::ServiceRuntimeState::Matches,
            "an unambiguous family id resolves to the install that carries it"
        );
        assert_eq!(
            runtime_services::classify_service_runtime_state(
                &record,
                &one_install_of_the_family,
                OLD_RUNTIME_KEY
            ),
            runtime_services::ServiceRuntimeState::Stale {
                recorded: "therock-release:gfx120X-all".to_owned()
            },
            "resolving is not excusing: the same family id is stale against a \
             runtime it does not resolve to"
        );

        record.runtime_id = None;
        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &manifests, OLD_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Unknown,
            "a record naming no runtime says nothing about which one it loaded"
        );

        let _ = fs::remove_dir_all(root);
    }

    // The exact-key arm of `classify_service_runtime_state` answers from the
    // record alone, so it still holds for a caller whose manifest list does not
    // contain the key. With the full list the arm cannot be told apart from the
    // resolution below it, because that resolves an exact key too; an empty list
    // is where it is the only thing that can say `Matches`.
    // Mutation: deleting the `Some(recorded) if recorded == runtime_key` arm
    // makes the `Matches` assertion fail, since nothing is left to resolve the
    // key.
    #[test]
    fn a_record_naming_the_active_runtime_matches_without_any_manifest_to_resolve_it() {
        let (_root, paths) = test_paths("classify-service-runtime-state-no-manifests");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-classify-empty",
            "vllm",
            "model-ref",
            "canonical/model",
            "127.0.0.1",
            9,
            "managed",
            1,
            Some(NEW_RUNTIME_KEY.to_owned()),
            None,
            None,
        );

        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &[], NEW_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Matches,
            "a record that names the runtime being activated needs no manifest to say so"
        );

        record.runtime_id = Some(OLD_RUNTIME_KEY.to_owned());
        assert_eq!(
            runtime_services::classify_service_runtime_state(&record, &[], NEW_RUNTIME_KEY),
            runtime_services::ServiceRuntimeState::Stale {
                recorded: OLD_RUNTIME_KEY.to_owned()
            },
            "a different recorded runtime is stale however short the manifest list is"
        );
    }

    pub(crate) fn test_paths(name: &str) -> (crate::test_support::TestRoot, AppPaths) {
        let root = crate::test_support::TestRoot::new(&format!("rocm-cli-main-test-{name}"));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        (root, paths)
    }

    #[test]
    fn test_paths_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| test_paths("same-label").0);
    }

    // ---- Phase 9: reroute dispatch (bare `rocm` + interactive `rocm chat`) ----
    //
    // The interactive branches require a real TTY (`interactive_terminal()`),
    // which is unavailable in CI, and the dash visuals are trust-prior. These
    // tests instead PROVE the dispatch TARGET changed: the two interactive
    // handlers now call `dash::run_chat` and no longer call `tui::run`. We read
    // this source file at test time and assert on the handler bodies.
    fn main_rs_source() -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("main.rs");
        fs::read_to_string(path).expect("read apps/rocm/src/main.rs")
    }

    /// Extract the body of `fn launch_default()` (brace-balanced).
    fn launch_default_body(src: &str) -> String {
        slice_braced_block(src, "fn launch_default() -> Result<()> {")
    }

    /// Return the brace-balanced block that follows `opener` (which must end in
    /// `{`), including the contents but excluding the trailing brace's tail.
    pub(crate) fn slice_braced_block(src: &str, opener: &str) -> String {
        let start = src.find(opener).unwrap_or_else(|| {
            panic!("opener not found: {opener}");
        });
        let brace_start = start + opener.len() - 1; // index of the `{`
        let bytes = src.as_bytes();
        let mut depth = 0usize;
        let mut end = brace_start;
        for (i, &b) in bytes.iter().enumerate().skip(brace_start) {
            match b {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        src[brace_start..end].to_string()
    }

    /// Strip `//` line comments so assertions key on real code, not the prose
    /// comments that still mention `tui::run` for documentation.
    pub(crate) fn strip_line_comments(block: &str) -> String {
        block
            .lines()
            .map(|line| match line.find("//") {
                Some(idx) => &line[..idx],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn dash_run_chat_is_the_bare_and_chat_dispatch_target() {
        // Symbol exists with the expected signature (bare `rocm` / `rocm chat`
        // interactive target). Coercing to the fn pointer fails to compile if
        // the entrypoint is removed or its signature drifts; casting the pointer
        // to an address gives the binding a real effect (no underscore-bind).
        let target: fn(bool, ChatInferenceParams, bool) -> Result<()> = dash::run_chat;
        assert_ne!(target as usize, 0);
    }

    #[test]
    fn launch_default_routes_to_dash_run_chat_not_tui() {
        let src = main_rs_source();
        let body = strip_line_comments(&launch_default_body(&src));
        assert!(
            body.contains("dash::run_launcher(false)"),
            "bare `rocm` interactive branch must route to the launcher; body:\n{body}"
        );
        assert!(
            !body.contains("tui::run"),
            "launch_default must NOT call tui::run after the reroute; body:\n{body}"
        );
    }

    /// Native-Windows vLLM is refused for both serve and install, and each
    /// refusal names the way out for that action. Wording only: that the
    /// refusal fires before anything is launched or installed is proven by the
    /// binary-level tests in `tests/vllm_native_windows_gate.rs` and the
    /// `serve-vllm-refused-on-native-windows` /
    /// `serve-vllm-install-refused-on-native-windows` scenarios.
    #[test]
    fn platform_refusal_names_wsl_linux_and_lemonade_for_native_windows_vllm() {
        let serve = platform_refusal(PlatformRuleOut::NativeWindowsVllm, GatedEngineAction::Serve)
            .expect("native-Windows vLLM serve is refused");
        let install = platform_refusal(
            PlatformRuleOut::NativeWindowsVllm,
            GatedEngineAction::Install,
        )
        .expect("native-Windows vLLM install is refused");
        for message in [&serve, &install] {
            assert!(
                message.contains("vLLM is not supported on native Windows")
                    && message.contains("WSL or Linux")
                    && message.contains("Lemonade"),
                "{message:?}"
            );
        }
        assert!(serve.contains("`--engine lemonade`"), "{serve:?}");
        assert!(
            install.contains("`rocm engines install lemonade`"),
            "{install:?}"
        );
    }

    /// Only native-Windows vLLM is refused up front; an allowed engine, and
    /// the AIM conditions left to its own adapter, pass through.
    #[test]
    fn platform_refusal_is_none_unless_native_windows_vllm() {
        for ruled_out in [
            PlatformRuleOut::Allowed,
            PlatformRuleOut::NativeWindowsAim,
            PlatformRuleOut::AimDockerUnavailable,
        ] {
            for action in [GatedEngineAction::Serve, GatedEngineAction::Install] {
                assert_eq!(platform_refusal(ruled_out, action), None, "{ruled_out:?}");
            }
        }
    }

    /// The refusing branch of the gate, with an injected decision so it is
    /// exercised on Linux CI too (the host-decision test below is vacuous there
    /// for vLLM): native-Windows vLLM becomes an error carrying the action's
    /// message, and everything else passes.
    #[test]
    fn refuse_if_ruled_out_errors_with_the_refusal_on_any_host() {
        for action in [GatedEngineAction::Serve, GatedEngineAction::Install] {
            let error = refuse_if_ruled_out(PlatformRuleOut::NativeWindowsVllm, action)
                .expect_err("native-Windows vLLM must be refused");
            assert_eq!(
                error.to_string(),
                platform_refusal(PlatformRuleOut::NativeWindowsVllm, action)
                    .expect("native-Windows vLLM has a refusal")
            );
            assert!(refuse_if_ruled_out(PlatformRuleOut::Allowed, action).is_ok());
        }
    }

    /// The gate takes the host's own decision: vLLM is refused on native
    /// Windows and allowed everywhere else, and Lemonade is never refused.
    #[test]
    fn ensure_engine_allowed_on_platform_follows_the_host_decision() {
        for action in [GatedEngineAction::Serve, GatedEngineAction::Install] {
            assert_eq!(
                ensure_engine_allowed_on_platform("vllm", action).is_err(),
                rocm_core::runtime_is_windows()
            );
            assert_eq!(
                ensure_engine_allowed_on_platform("VLLM", action).is_err(),
                rocm_core::runtime_is_windows()
            );
            assert!(ensure_engine_allowed_on_platform("lemonade", action).is_ok());
        }
    }
}
