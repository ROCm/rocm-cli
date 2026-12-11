// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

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
// Unix-only: its generators plant symlinks with `std::os::unix::fs::symlink`.
#[cfg(test)]
#[cfg(unix)]
mod deletion_properties;
mod diagnose_cmd;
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
mod uninstall_gate;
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
// Reached only as `super::run_approved_service_action` from
// `advised_commands.rs`'s test, so a non-test build does not carry it.
#[cfg(test)]
use crate::services_cmd::run_approved_service_action;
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

/// Marker error carrying `rocm fix`'s exit code back through `main()`'s
/// ordinary return path, instead of calling `std::process::exit` mid-stack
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
        write!(f, "fix exited with code {}", self.0)
    }
}

impl std::error::Error for FixExitCode {}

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
/// the MCP in-process handler) prints. `format_cli_version` in `build.rs`
/// computes this once from the ref and commit hash it already resolves and
/// exports it as `ROCM_CLI_VERSION`, so these surfaces cannot disagree.
///
/// A release tag `vX.Y.Z` is shown as `X.Y.Z (vX.Y.Z, <hash>)`. A branch,
/// including `main`, is shown as `0.0.0-dev (<ref>, <hash>)`. Only an
/// unresolved ref falls back to the workspace package version, which is not
/// bumped per release (see the module docs in `build.rs`).
fn cli_version_string() -> String {
    env!("ROCM_CLI_VERSION").to_owned()
}

/// The leading version of [`cli_version_string`], without the parenthetical
/// ref and hash. For one-token fields such as `rocm update`'s `cli: installed=`
/// and a problem report's `cli_version`. `build.rs` exports it beside the full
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
/// itself runs engines against), falling back to a detected but unmanaged
/// system ROCm install -- the same precedence `rocm`'s freeform "ROCm status"
/// answer already uses, just without its other, heavier probing.
fn version() -> Result<()> {
    println!("rocm-cli {}", cli_version_string());

    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let manifests = therock::load_runtime_manifests(&paths).unwrap_or_default();
    match current_runtime_manifest(&config, &manifests) {
        Some(manifest) => println!(
            "ROCm SDK: {} ({})",
            therock::runtime_version_display(&manifest.version),
            manifest.install_root.display()
        ),
        None => match rocm_core::detect_legacy_rocm_sdk() {
            Some((version, path)) => {
                println!(
                    "ROCm SDK: {version} (unmanaged install at {})",
                    path.display()
                );
            }
            None => println!("ROCm SDK: not detected"),
        },
    }

    match rocm_core::detect_gpu_driver_version() {
        Some(version) => println!("GPU driver: {version}"),
        None => println!("GPU driver: not detected"),
    }

    Ok(())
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
    // reports and reclaims disk, and the startup update check can provision a
    // managed Python, which downloads instead of freeing.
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
        Some(Command::Examine { json, framework }) => examine(json, framework.into()),
        Some(Command::Diagnose {
            symptom,
            symptom_file,
            engine,
            top,
            json,
            distro,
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
            diagnose(symptom, top, json, distro, model, report, send)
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

/// Whether `host` resolves to any address at all.
///
/// Split out from [`loopback_tcp_port_is_reachable`], which answers `false` both
/// for "resolved, nothing listening" and for "did not resolve". Those mean
/// opposite things to the uninstall gate, and only the caller that has to
/// distinguish them pays for the second lookup.
fn host_port_resolves(host: &str, port: u16) -> bool {
    use std::net::ToSocketAddrs as _;
    (host, port)
        .to_socket_addrs()
        .is_ok_and(|mut addresses| addresses.next().is_some())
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
    #[cfg(unix)]
    use crate::service_control::stop_internal_managed_service_confirmed_with;
    use crate::test_support::runtime_state;
    #[cfg(unix)]
    use crate::test_support::{
        assert_stopped_within_grace, managed_record_for_pid, managed_record_named,
    };
    use crate::uninstall_gate::*;
    #[cfg(unix)]
    use crate::uninstall_plan::build_uninstall_plan;
    use crate::uninstall_plan::{UninstallPlan, UninstallPlanEntry, plan_removes_recovery_tooling};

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

    // Linux-only, not merely unix: these rely on `process_start_ticks` (Some on
    // Linux, None elsewhere) and zombie-state detection in `terminate_verified`.
    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_stops_live_managed_service_and_reports_it() {
        // EAI-8014: a live managed server must be stopped before uninstall
        // removes the tooling that stops it, and reported so the operator knows.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-stops-live");
        let real = rocm_core::process_start_ticks(pid).expect("start-ticks");
        let mut record = managed_record_for_pid(&paths, pid, Some(real));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(report.failed.is_empty(), "nothing should fail: {report:?}");
        assert_eq!(report.stopped, vec![record.service_id]);
        let mut child = child;
        assert_stopped_within_grace(
            &mut child,
            "the managed server must be stopped before uninstall proceeds",
        );
        assert!(
            !rocm_core::process_is_running(pid),
            "the managed server must be stopped before uninstall proceeds"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_skips_already_dead_managed_service() {
        // A service whose process already crashed is not live; it must neither be
        // counted as stopped by us nor fail the abort gate that keeps the tooling.
        //
        // A live service shares the directory so the assertion cannot be
        // satisfied by a gate that simply does nothing: the dead one must be
        // skipped WHILE the live one is stopped.
        let mut dead = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn");
        let dead_pid = dead.id();
        let _ = dead.kill();
        let _ = dead.wait();
        assert!(
            !rocm_core::process_is_running(dead_pid),
            "the process must be gone before the record is loaded"
        );
        let (root, paths) = test_paths("uninstall-skips-dead");
        let mut crashed = managed_record_for_pid(&paths, dead_pid, None);
        crashed.status = "ready".to_owned();
        crashed.write().expect("write service record");

        let live = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn live managed server");
        let live_pid = live.id();
        let mut running = managed_record_for_pid(&paths, live_pid, None);
        running.service_id = "svc-managed-live".to_owned();
        running.manifest_path = paths.service_manifest_path(&running.service_id);
        running.supervisor_start_ticks = rocm_core::process_start_ticks(live_pid);
        running.status = "ready".to_owned();
        running.write().expect("write live service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.failed.is_empty(),
            "a crashed service must not abort uninstall: {report:?}"
        );
        assert_eq!(
            report.stopped,
            vec!["svc-managed-live".to_owned()],
            "only the live service is stopped and reported: {report:?}"
        );
        let mut live = live;
        assert_stopped_within_grace(&mut live, "the live service must really have been stopped");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_stops_a_live_background_helper() {
        // This pins that the daemon stop still happens at all — the
        // feature-removal guard. It does NOT pin identity verification: an
        // unrecorded start-time also classifies as `Matches`, so this passes
        // against the pre-fix `ProcessIdentity::new(pid, None)` too. The
        // verification itself is pinned by
        // `uninstall_never_kills_a_daemon_pid_that_was_recycled` and
        // `uninstall_never_kills_a_daemon_pid_from_a_state_file_that_predates_start_ticks`,
        // both of which fail if the identity check is dropped.
        //
        // Why the daemon goes first: it restarts a managed service whose
        // endpoint stops answering, which is exactly the state the stop pass
        // creates before writing the record back.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn daemon stand-in");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-stops-verified-daemon");
        let mut state = runtime_state(true, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        assert!(
            state.daemon_start_ticks.is_some(),
            "the recorded identity is the point of this test"
        );
        state.write(&paths).expect("write runtime state");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(report.failed.is_empty(), "nothing should fail: {report:?}");
        assert_eq!(
            report.stopped,
            Vec::<String>::new(),
            "the helper is not a service: {report:?}"
        );
        assert!(
            report.helper_stopped,
            "a verified daemon is stopped and reported: {report:?}"
        );
        let mut child = child;
        assert_stopped_within_grace(
            &mut child,
            "the background helper must be stopped before uninstall proceeds",
        );
        assert!(
            !rocm_core::process_is_running(pid),
            "the background helper must be stopped before uninstall proceeds"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_never_kills_a_daemon_pid_from_a_state_file_that_predates_start_ticks() {
        // The ordinary upgrade path: `runtime-state.json` written by a pre-upgrade
        // `rocmd` carries no `daemon_start_ticks`. `identity_state` calls that
        // `Matches` (its legacy best-effort arm), so signalling on that verdict
        // would force-kill a whole tree at a pid nothing has verified. On a
        // platform that CAN read start-times, an unrecorded one means the record
        // is stale, not that the pid is ours.
        let stranger = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn unrelated process");
        let pid = stranger.id();
        let (root, paths) = test_paths("uninstall-daemon-legacy-record");
        let state = runtime_state(true, pid);
        assert!(
            state.daemon_start_ticks.is_none(),
            "this test is about the unrecorded-identity path"
        );
        state.write(&paths).expect("write runtime state");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let mut stranger = stranger;
        assert!(
            stranger
                .try_wait()
                .expect("poll the unrelated process")
                .is_none(),
            "an unverifiable pid must never be signalled: uninstall killed an unrelated process"
        );
        assert!(
            report.stopped.is_empty() && !report.helper_stopped,
            "nothing was confirmed stopped: {report:?}"
        );
        assert!(
            report.failed.iter().any(|failure| failure.remedy
                == StopFailureRemedy::ConfirmTheDaemonPid
                && failure.service_id.contains(&pid.to_string())),
            "an unverifiable helper must abort the uninstall and name its pid: {report:?}"
        );
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn uninstall_refuses_when_the_daemon_runtime_state_cannot_be_read() {
        // `load` returns `Err` for a corrupt or unreadable state file and
        // `Ok(None)` only when there is none. Discarding that `Err` would skip the
        // daemon stop silently and remove the tooling while a live `rocmd` can
        // still respawn what the service pass just stopped. Reachable in practice:
        // the file is rewritten on every tick.
        let (root, paths) = test_paths("uninstall-daemon-state-corrupt");
        paths.ensure().expect("create the app directories");
        fs::write(paths.automation_state_path(), b"{ not json")
            .expect("seed a corrupt runtime state");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.remedy == StopFailureRemedy::RepairTheDaemonState),
            "an unreadable runtime state must abort the uninstall: {report:?}"
        );
        let error = uninstall_removal_gate(&report)
            .expect_err("the gate must refuse to remove anything")
            .to_string();
        // The abort has to be followable. No pid was ever parsed out of this
        // file, so "kill that pid" would be a dead end — uninstall has no
        // `--force`, and repairing or deleting the named file is the only way
        // out.
        let state_path = paths.automation_state_path();
        assert!(
            error.contains(&state_path.display().to_string()),
            "the abort must name the file to repair or delete: {error}"
        );
        assert!(
            error.contains("repair or delete"),
            "the abort must say what to do with it: {error}"
        );
        assert!(
            !error.contains("kill that pid"),
            "no pid was ever read from this file, so that advice cannot be followed: {error}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_never_kills_a_daemon_pid_that_was_recycled() {
        // `runtime-state.json` survives a crash, OOM-kill or reboot with
        // `running` still true, so the recorded pid can belong to a stranger by
        // the time uninstall runs. Killing on a bare pid would make uninstall
        // destroy something the user never installed — with `KillScope::Tree`
        // and `force`, an unrelated process AND all its children.
        //
        // The stand-in plays the recycled process: a real live pid recorded with
        // a start-time that is not its own. It must come through untouched.
        let stranger = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn unrelated process");
        let pid = stranger.id();
        let real = rocm_core::process_start_ticks(pid).expect("start-ticks");
        let (root, paths) = test_paths("uninstall-recycled-daemon-pid");
        let mut state = runtime_state(true, pid);
        // The daemon that recorded this pid started at a different time; this pid
        // has since been reissued to `stranger`.
        state.daemon_start_ticks = Some(real.wrapping_add(1));
        state.write(&paths).expect("write runtime state");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        // `try_wait` on our own child, not `process_is_running`: a killed but
        // unreaped child is a zombie, which a pid probe still calls running.
        let mut stranger = stranger;
        assert!(
            stranger
                .try_wait()
                .expect("poll the unrelated process")
                .is_none(),
            "a recycled pid must never be signalled: uninstall killed an unrelated process"
        );
        assert!(
            !report.helper_stopped,
            "a recycled pid is not a helper this pass stopped: {report:?}"
        );
        assert!(
            report.stopped.is_empty(),
            "nothing of ours was running, so nothing was stopped: {report:?}"
        );
        assert!(
            report.failed.is_empty(),
            "a recycled pid means the daemon is already gone, not that it is stuck: {report:?}"
        );
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn uninstall_refuses_when_a_service_record_cannot_be_parsed() {
        // `load_managed_services` skips a manifest it cannot parse, which is
        // right for listing and wrong here: the unreadable record may describe a
        // live, GPU-holding server, so uninstall must not proceed blind to it.
        let (root, paths) = test_paths("uninstall-corrupt-record");
        let services_dir = paths.services_dir();
        fs::create_dir_all(&services_dir).expect("create services dir");
        fs::write(services_dir.join("svc-corrupt.json"), b"{ not json")
            .expect("write corrupt service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failed: Vec<&str> = report
            .failed
            .iter()
            .map(|failure| failure.service_id.as_str())
            .collect();
        let corrupt = services_dir.join("svc-corrupt.json");
        assert_eq!(
            failed,
            vec![corrupt.display().to_string().as_str()],
            "an unparseable record must fail the gate: {report:?}"
        );
        let error = uninstall_removal_gate(&report)
            .expect_err("an unparseable record must abort uninstall")
            .to_string();
        // The abort has to be escapable. `rocm services stop` loads the same
        // file and fails the same way, so prescribing it here would make every
        // retry abort identically — a permanent block with no way out. The only
        // remedy is on disk, so the message must name the file and say so.
        assert!(
            error.contains(&corrupt.display().to_string()),
            "names the file to act on: {error}"
        );
        assert!(
            error.contains("repair or delete the file"),
            "states the remedy that can actually clear it: {error}"
        );
        assert!(
            !error.contains("rocm services stop"),
            "must not prescribe a command that fails on the same unparseable file: {error}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn uninstall_removal_gate_aborts_when_a_service_cannot_be_stopped() {
        // The core safety guarantee: a service that could not be confirmed stopped
        // aborts uninstall (Err, so the removal loop never runs — nothing removed),
        // and the message names the offending service and points at the recovery
        // path. Guards against a regression that would delete the tooling while a
        // GPU-holding endpoint keeps serving (EAI-8014).
        let report = ManagedServiceStopReport {
            stopped: vec!["svc-stopped".to_owned()],
            failed: vec![FailedManagedServiceStop {
                service_id: "svc-stuck".to_owned(),
                reason: "still \"ready\" after the stop attempt".to_owned(),
                remedy: StopFailureRemedy::StopTheService,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let error = uninstall_removal_gate(&report)
            .expect_err("a non-empty `failed` must abort uninstall")
            .to_string();
        assert!(
            error.contains("svc-stuck"),
            "names the stuck service: {error}"
        );
        assert!(
            error.contains("still \"ready\" after the stop attempt"),
            "says why the stop could not be confirmed: {error}"
        );
        assert!(
            error.contains("rocm services stop"),
            "points at the recovery path: {error}"
        );
        assert!(
            error.contains("No files were removed"),
            "states nothing was deleted: {error}"
        );
    }

    #[test]
    fn uninstall_abort_says_which_services_it_already_stopped() {
        // The stop pass is not atomic: services stopped before the failing one
        // stay stopped and have lost their endpoint keys. An abort that only
        // said "No files were removed" would read as "nothing happened".
        let report = ManagedServiceStopReport {
            stopped: vec!["svc-public".to_owned()],
            relaunch: vec![format!(
                "svc-public: `{}`",
                rocm_core::relaunch_command_for("<model>", "", "0.0.0.0", 8000, true)
            )],
            failed: vec![FailedManagedServiceStop {
                service_id: "svc-stuck".to_owned(),
                reason: "still \"ready\" after the stop attempt".to_owned(),
                remedy: StopFailureRemedy::StopTheService,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
        };
        let error = uninstall_removal_gate(&report)
            .expect_err("a non-empty `failed` must abort uninstall")
            .to_string();
        assert!(
            error.contains("svc-public"),
            "names what it already stopped: {error}"
        );
        assert!(
            error.contains("--allow-public-bind"),
            "says how a public service comes back after losing its key: {error}"
        );
    }

    #[test]
    fn every_failure_class_carries_its_own_recovery_advice() {
        // This gate refuses to remove anything while a stop is unconfirmed, so
        // the advice it prints is the operator's only way out; a class that
        // reaches the abort with no advice turns the refusal into a dead end.
        // `StopFailureRemedy::advice` and `advice_rank` are exhaustive matches,
        // so a new variant cannot compile without being given text and a
        // place in the order — but the compiler cannot check that the text is
        // the *right* text, or that the three id-carrying classes still name
        // their ids. That is what this asserts, across every class at once.
        // Listed in REVERSE `advice_rank` order, and that is load-bearing
        // rather than arbitrary. Listing them in rank order makes insertion
        // order and rank order coincide, so the ordering assertion below holds
        // whether or not the code sorts at all — deleting the sort left the
        // whole suite green. Reversed, the assertion can only pass because
        // `advice_rank` put them back.
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![
                FailedManagedServiceStop {
                    service_id: "svc-corrupt.json".to_owned(),
                    reason: "does not parse".to_owned(),
                    remedy: StopFailureRemedy::RepairTheRecord,
                },
                FailedManagedServiceStop {
                    service_id: "runtime.json".to_owned(),
                    reason: "does not parse".to_owned(),
                    remedy: StopFailureRemedy::RepairTheDaemonState,
                },
                FailedManagedServiceStop {
                    service_id: "rocmd (pid 4321)".to_owned(),
                    reason: "identity unverified".to_owned(),
                    remedy: StopFailureRemedy::StopTheDaemon,
                },
                FailedManagedServiceStop {
                    service_id: "svc-orphaned".to_owned(),
                    reason: "endpoint still answers".to_owned(),
                    remedy: StopFailureRemedy::StopWhatHoldsThePort,
                },
                FailedManagedServiceStop {
                    service_id: "svc-wedged".to_owned(),
                    reason: "still ready".to_owned(),
                    remedy: StopFailureRemedy::StopTheService,
                },
                FailedManagedServiceStop {
                    service_id: "svc-oldport".to_owned(),
                    reason: "an authenticated server answers".to_owned(),
                    remedy: StopFailureRemedy::RemoveTheStoppedRecord,
                },
                FailedManagedServiceStop {
                    service_id: "svc-tickless".to_owned(),
                    reason: "no start time".to_owned(),
                    remedy: StopFailureRemedy::ConfirmTheServicePid,
                },
                FailedManagedServiceStop {
                    service_id: "rocmd (pid 4321; state file /x/runtime-state.json)".to_owned(),
                    reason: "identity unverified".to_owned(),
                    remedy: StopFailureRemedy::ConfirmTheDaemonPid,
                },
            ],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };

        let error = uninstall_removal_gate(&report)
            .expect_err("a non-empty `failed` must abort uninstall")
            .to_string();

        // One distinctive phrase per class, none of them supplied by this test.
        for expected in [
            "rocm services stop <id> --yes",
            "Find what holds that port",
            "restarts managed services on its own",
            "cannot tell whether the helper is running",
            "No `rocm` command can act on an unparseable record",
            "rocm services remove <id> --yes",
            "No start time was recorded for a live pid",
            "delete the runtime state file named there",
        ] {
            assert!(
                error.contains(expected),
                "every failure class must carry its own remedy; missing {expected:?} in: {error}"
            );
        }
        // Most actionable first, hand-repair last: a dead-end-avoidance
        // ordering, not cosmetics.
        let position = |needle: &str| error.find(needle).expect("asserted present above");
        // The whole `advice_rank` chain, one phrase per class: moving any one
        // class out of its place breaks a neighbouring comparison.
        let in_rank_order = [
            "rocm services stop <id> --yes",
            "Find what holds that port",
            "rocm services remove <id> --yes",
            "No start time was recorded for a live pid",
            "restarts managed services on its own",
            "delete the runtime state file named there",
            "cannot tell whether the helper is running",
            "No `rocm` command can act on an unparseable record",
        ];
        for pair in in_rank_order.windows(2) {
            assert!(
                position(pair[0]) < position(pair[1]),
                "remedies must stay ordered most-actionable-first ({:?} before {:?}): {error}",
                pair[0],
                pair[1]
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn uninstall_refuses_while_a_recorded_endpoint_still_accepts_connections() {
        // The Windows grandchild case, modelled faithfully: the recorded
        // processes really do die, so the stop reports "stopped" — but an engine
        // child that outlived them still holds the port and the GPU. Only the
        // port probe can catch that; PID bookkeeping alone says success.
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("bind the surviving engine's socket");
        let port = listener.local_addr().expect("socket address").port();
        // The recorded supervisor: alive now, so the record stays live through
        // the liveness refresh, and killable, so the stop confirms.
        let supervisor = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the recorded supervisor");
        let supervisor_pid = supervisor.id();
        let (root, paths) = test_paths("uninstall-endpoint-still-serving");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-orphaned-engine",
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            port,
            "managed",
            supervisor_pid,
            None,
            None,
            None,
        );
        record.supervisor_start_ticks = rocm_core::process_start_ticks(supervisor_pid);
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let mut supervisor = supervisor;
        assert_stopped_within_grace(
            &mut supervisor,
            "the recorded process must really have been stopped, so only the port probe \
             can catch the survivor",
        );
        assert!(
            !rocm_core::process_is_running(supervisor_pid),
            "the recorded process must really have been stopped, so only the \
             port probe can catch the survivor"
        );
        let failed: Vec<&str> = report
            .failed
            .iter()
            .map(|failure| failure.service_id.as_str())
            .collect();
        assert_eq!(
            failed,
            vec!["svc-orphaned-engine"],
            "a reachable endpoint must fail the gate: {report:?}"
        );
        assert!(
            !report.stopped.iter().any(|id| id == "svc-orphaned-engine"),
            "a service that is still serving must not also be counted stopped: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "uninstall must not remove the tooling while something still serves"
        );
        drop(listener);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stale_record_whose_old_port_was_reused_does_not_block_uninstall() {
        // Nothing prunes a stopped record automatically, so an old one stays on
        // disk until the operator runs `rocm services remove <id> --yes`. If the gate judged
        // those records by their recorded port, any unrelated process that later
        // bound it would fail uninstall deterministically, with no override and
        // no recovery — `rocm services stop` cannot help an already-stopped
        // record, so every retry would fail identically.
        //
        // Unlike its neighbours this one does NOT fail if the port probe is
        // deleted, and that is deliberate rather than an oversight: it guards
        // the opposite direction. The others pin that a live server blocks; this
        // pins that a *stranger* does not, so it fails against a naive "any
        // listener blocks" gate — the over-strict implementation the rest of
        // this file's pressure pushes toward — and passes against no gate at
        // all. It is a false-positive guard, so read it as one.
        let listener = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("bind an unrelated process on a recycled port");
        let port = listener.local_addr().expect("socket address").port();
        let (root, paths) = test_paths("uninstall-stale-record-recycled-port");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-long-stopped",
            "vllm",
            "m",
            "m",
            "127.0.0.1",
            port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.failed.is_empty(),
            "a stale record must not be judged by whoever holds its old port now: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_ok(),
            "uninstall must not be permanently blocked by a recycled port"
        );
        drop(listener);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stopped_record_still_serving_its_own_model_blocks_uninstall() {
        // The retry the abort message asks for must not be the hole. A stop
        // persists `status = "stopped"` BEFORE the gate probes the port, so the
        // record that failed run 1 reads as not-live on run 2 — and if the gate
        // only probed what it had just tried to stop, run 2 would sail through
        // and remove the tooling while the survivor kept serving and holding the
        // GPU. That is EAI-8014 reached by following the gate's own
        // instructions, so the evidence has to survive the retry: an endpoint
        // serving this record's own model blocks, whoever it belongs to.
        let endpoint = ServingEndpoint::serving("amd/orphaned-model");
        let port = endpoint.port;

        let (root, paths) = test_paths("uninstall-stopped-record-still-serving");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-orphaned-engine",
            "vllm",
            "amd/orphaned-model",
            "amd/orphaned-model",
            "127.0.0.1",
            port,
            "managed",
            0,
            None,
            None,
            None,
        );
        // Exactly the state run 1 leaves behind: supervisor killed, record
        // written as stopped, engine grandchild still on the port.
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-orphaned-engine")
            .unwrap_or_else(|| panic!("a still-serving engine must fail the gate: {report:?}"));
        assert_eq!(
            failure.remedy,
            StopFailureRemedy::StopWhatHoldsThePort,
            "the recorded processes are gone, so `rocm services stop` is not the remedy"
        );
        // This record was already marked stopped before the run, so this pass
        // never attempted a stop on it. The reason must not say the endpoint
        // survived one — that describes something that did not happen, on the
        // one output its operator has to reason from. Collapsing the two arms
        // back into the old single sentence fails here.
        assert!(
            failure
                .reason
                .contains("is recorded stopped, but something there is still serving"),
            "a record nothing was attempted on must not be reported as surviving a stop: {}",
            failure.reason
        );
        assert!(
            !failure.reason.contains("after the stop"),
            "no stop ran for this record, so the reason must not claim one did: {}",
            failure.reason
        );
        let error = uninstall_removal_gate(&report)
            .expect_err("a still-serving engine must abort uninstall")
            .to_string();
        assert!(
            error.contains("outlived its supervisor"),
            "says why `rocm services stop` will not help: {error}"
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_wildcard_bound_engine_is_identified_instead_of_waved_through() {
        // `probe_host` normalizes a wildcard bind to loopback for the
        // reachability check, but the identity probe used to be handed the raw
        // record, whose `endpoint_url` still spells the wildcard. That address
        // does not resolve, so the probe errored and took the fail-open branch:
        // uninstall removed the tooling while a wildcard-bound engine was still
        // serving — the exact outcome this gate exists to prevent.
        //
        // `*` is one of the spellings `probe_host` documents a record can carry,
        // and unlike `0.0.0.0` it fails to resolve on every platform, so this
        // pins the behaviour rather than a host quirk.
        let endpoint = ServingEndpoint::serving("amd/wildcard-model");
        let (root, paths) = test_paths("uninstall-wildcard-bound-engine");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-wildcard-engine",
            "vllm",
            "amd/wildcard-model",
            "amd/wildcard-model",
            "*",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-wildcard-engine")
            .unwrap_or_else(|| {
                panic!("a wildcard-bound engine still serving must fail the gate: {report:?}")
            });
        assert_eq!(
            failure.remedy,
            StopFailureRemedy::StopWhatHoldsThePort,
            "its recorded processes are gone, so the port holder is the remedy"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the gate must refuse to remove anything"
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn an_ipv6_only_wildcard_engine_is_not_waved_through() {
        // The IPv6 half of the wildcard case. `::` with `IPV6_V6ONLY` — the
        // default on Windows, and what `TcpListener::bind("::1", 0)` gives here
        // — answers on `::1` and refuses `127.0.0.1`. Probing IPv4 alone reads
        // that live, port-holding engine as gone and removes the tooling anyway,
        // which is EAI-8014 reached through the address family.
        // The v4 half of the same port is held by a listener that names no
        // models, so no concurrent test can bind it and answer for the engine.
        let Some((endpoint, v4_holder)) = ServingEndpoint::bind_loopback_pair("amd/v6-model", "")
        else {
            // No IPv6 on this host: the thing under test cannot be staged. Say
            // so on stderr rather than returning green and silent — a skip that
            // looks identical to a pass is how a lane stops covering something
            // without anyone noticing. `every_wildcard_bind_spelling_is_probed_\
            // on_both_loopback_families` still pins both families here, with no
            // socket required.
            eprintln!(
                "SKIPPED an_ipv6_only_wildcard_engine_is_not_waved_through: no IPv6 loopback \
                 on this host"
            );
            return;
        };
        let (root, paths) = test_paths("uninstall-ipv6-wildcard-engine");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-v6-engine",
            "vllm",
            "amd/v6-model",
            "amd/v6-model",
            // Recorded as the wildcard it was launched on, which is all the
            // record ever says — not which family the listener chose.
            "::",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-v6-engine")
            .unwrap_or_else(|| {
                panic!("an IPv6-only engine still serving must fail the gate: {report:?}")
            });
        assert_eq!(
            failure.remedy,
            StopFailureRemedy::StopWhatHoldsThePort,
            "its recorded processes are gone, so the port holder is the remedy"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the gate must refuse to remove anything"
        );
        drop(endpoint);
        drop(v4_holder);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stranger_on_one_loopback_family_does_not_hide_the_record_serving_on_the_other() {
        // `probe_records_for_survivors` used to identity-probe only the FIRST
        // loopback family that accepted a connection. Here `127.0.0.1` answers
        // first with another model (proceed), while the record's own model still
        // serves on `::1`: a first-hit probe waved the removal through.
        let Some((v6_engine, v4_stranger)) =
            ServingEndpoint::bind_loopback_pair("amd/dual-model", "amd/someone-elses-model")
        else {
            eprintln!(
                "SKIPPED a_stranger_on_one_loopback_family_does_not_hide_the_record_serving_on_\
                 the_other: no IPv6 loopback on this host"
            );
            return;
        };
        let (root, paths) = test_paths("uninstall-dual-family");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-dual",
            "vllm",
            "amd/dual-model",
            "amd/dual-model",
            "::",
            v6_engine.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.service_id == "svc-dual"
                    && failure.remedy == StopFailureRemedy::StopWhatHoldsThePort),
            "the record's own model still serving on ::1 must block: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the gate must refuse to remove anything"
        );
        drop(v6_engine);
        drop(v4_stranger);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn every_identity_answer_maps_to_exactly_one_gate_outcome() {
        // The five arms, asserted directly. Reached through the stop loop each
        // one needs a server that answers a particular way plus a reading of
        // stderr, which is why two of them were previously pinned by nothing:
        // mutating either "proceed" arm into a block, or a block into a proceed,
        // left the whole suite green while changing what a destructive command
        // does to a live endpoint.
        use rocm_core::EndpointIdentity::{ListsNoModels, ServesExpectedModel, ServesOtherModels};

        assert_eq!(
            stopped_record_verdict(Some(ServesExpectedModel), false),
            StoppedRecordVerdict::BlockServingOurModel,
            "an engine serving this record's own model outlived its supervisor"
        );
        // Only this one is allowed to be silent: naming models and not naming
        // ours is the single answer that is real evidence of a stranger.
        assert_eq!(
            stopped_record_verdict(Some(ServesOtherModels), false),
            StoppedRecordVerdict::ProceedUnrelated,
            "a listener naming other models is somebody else on a recycled port"
        );
        // Blocking here would turn any JSON listener that lists nothing into an
        // unescapable abort; proceeding silently would remove the tooling from
        // under an engine that is merely still loading. Hence a third outcome.
        assert_eq!(
            stopped_record_verdict(Some(ListsNoModels), false),
            StoppedRecordVerdict::ProceedListingNothing,
            "an empty listing is not evidence of a stranger, and not silent"
        );
        assert_eq!(
            stopped_record_verdict(None, true),
            StoppedRecordVerdict::BlockAuthRefused,
            "a refusal is a live server stating it guards the path"
        );
        assert_eq!(
            stopped_record_verdict(None, false),
            StoppedRecordVerdict::ProceedUnidentified,
            "no usable answer is the documented fail-open"
        );

        assert!(stopped_record_verdict(Some(ServesExpectedModel), false).blocks());
        assert!(stopped_record_verdict(None, true).blocks());
        assert!(!stopped_record_verdict(Some(ServesOtherModels), false).blocks());
        assert!(!stopped_record_verdict(Some(ListsNoModels), false).blocks());
        assert!(!stopped_record_verdict(None, false).blocks());
    }

    #[test]
    fn an_endpoint_listing_nothing_does_not_block_uninstall() {
        // The end-to-end half of the `ListsNoModels` arm: it must not abort.
        // Blocking would make any listener that answers `/v1/models` with an
        // empty list — including something unrelated on a recycled port — an
        // abort with no override, which is the dead end this gate must not
        // create. Sensitive to exactly one mutation: turning that arm into a
        // block.
        //
        // What keeps this a tradeoff rather than a silent removal is the
        // warning, a value on the report that this test asserts below. The
        // verdict mapping is pinned separately, so emptying the warning body or
        // flipping the verdict each turn a test red.
        let endpoint = ServingEndpoint::listing_nothing();
        let (root, paths) = test_paths("uninstall-endpoint-listing-nothing");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-empty-listing",
            "vllm",
            "amd/loading-model",
            "amd/loading-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.failed.is_empty(),
            "an empty model list must not abort uninstall: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_ok(),
            "the gate must let the removal proceed"
        );
        // The disclosure, not just the decision. Proceeding here is only
        // defensible because the operator is told the port was never proven
        // free, so emptying that message is as much a regression as flipping
        // the verdict — and until the warnings became values on the report,
        // nothing could say so.
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("empty model list")
                    && warning.contains("svc-empty-listing")),
            "proceeding past an empty listing must disclose itself: {:?}",
            report.warnings
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_record_whose_host_no_longer_resolves_says_so_before_proceeding() {
        // The third fail-open, and the one that used to pass in silence. A
        // refused connect and an unresolvable name both come back `false` from
        // `loopback_tcp_port_is_reachable`, but they are opposite evidence: the
        // first says the port is free, the second says the question was never
        // asked. Proceeding on the second is still the right call — a record
        // written on another machine must not brick uninstall — but it has to
        // be disclosed, and `.invalid` is reserved by RFC 2606 precisely so it
        // never resolves anywhere.
        let (root, paths) = test_paths("uninstall-host-unresolvable");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-foreign-host",
            "vllm",
            "amd/our-model",
            "amd/our-model",
            "no-such-host.invalid",
            8123,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.failed.is_empty(),
            "an unresolvable host must not abort uninstall: {report:?}"
        );
        assert!(
            report
                .warnings
                .iter()
                .any(|warning| warning.contains("does not resolve here")
                    && warning.contains("svc-foreign-host")),
            "skipping a record whose host does not resolve must disclose itself: {:?}",
            report.warnings
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_listener_naming_another_model_does_not_block_uninstall() {
        // The end-to-end half of the `ServesOtherModels` arm, and the only test
        // that drives it through the real call site rather than through the
        // pure helper. A listener that names its models and does not name ours
        // is the one answer that is positive evidence of a stranger on a
        // recycled port, so it must proceed — blocking here would let any
        // unrelated OpenAI-shaped server on a reused port wedge uninstall with
        // no override. Sensitive to exactly one mutation: turning that arm into
        // a block.
        let endpoint = ServingEndpoint::serving("amd/somebody-elses-model");
        let (root, paths) = test_paths("uninstall-endpoint-other-model");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-recycled-port",
            "vllm",
            "amd/our-model",
            "amd/our-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.failed.is_empty(),
            "a listener naming only other models must not abort uninstall: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_ok(),
            "the gate must let the removal proceed"
        );
        // The one proceed-arm that is allowed to be silent, and the assertion
        // that keeps it distinguishable from the two that are not: a listener
        // that named its models and did not name ours is positive evidence of a
        // stranger, so there is nothing to disclose.
        assert!(
            report.warnings.is_empty(),
            "a named stranger is evidence, not a fail-open, so it warns about nothing: {:?}",
            report.warnings
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stopped_record_whose_engine_lists_its_served_name_still_blocks_uninstall() {
        // An AIM service records its Docker image reference as the canonical id
        // and the container lists a different, served name. Comparing the
        // listing against the image reference reads the survivor as a stranger
        // and lets uninstall proceed over a server that is still holding the GPU.
        let endpoint = ServingEndpoint::serving("amd/served-name");
        let (root, paths) = test_paths("uninstall-served-name-survivor");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-aim-survivor",
            "aim",
            "registry.example/aim/some-image:1",
            "registry.example/aim/some-image:1",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.served_model_id = Some("amd/served-name".to_owned());
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failed: Vec<&str> = report
            .failed
            .iter()
            .map(|failure| failure.service_id.as_str())
            .collect();
        assert_eq!(
            failed,
            ["svc-aim-survivor"],
            "a listener naming this service's served model must block: {report:?}"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the gate must refuse the removal"
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn an_authenticated_survivor_blocks_the_retry_instead_of_failing_open() {
        // The retry run is where a public service loses its own evidence:
        // stopping the recorded processes clears the stored endpoint key, so run
        // 2 probes the still-serving endpoint with no credentials and is
        // answered 401. `managed_service_endpoint_model_ready` turns any non-200
        // into `Err`, which used to take the fail-open branch — deleting the
        // tooling while a publicly reachable, GPU-holding server kept answering.
        //
        // A refusal is not a failure to reach: it is a live HTTP server saying
        // it guards this path, and that has to block.
        let endpoint = ServingEndpoint::serving_with_authorization("amd/guarded-model");
        let (root, paths) = test_paths("uninstall-authenticated-survivor");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-guarded-engine",
            "vllm",
            "amd/guarded-model",
            "amd/guarded-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        // Exactly run 2's state: recorded stopped, and no key on disk for it.
        record.status = "stopped".to_owned();
        record.write().expect("write service record");
        assert!(
            endpoint_keys::endpoint_api_key(&paths, "svc-guarded-engine").is_none(),
            "the retry has no credentials left — that is the whole scenario"
        );

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-guarded-engine")
            .unwrap_or_else(|| {
                panic!(
                    "an authenticated survivor must fail the gate, not be waved through: {report:?}"
                )
            });
        assert_eq!(
            failure.remedy,
            StopFailureRemedy::RemoveTheStoppedRecord,
            "an authenticated answer on an old record's port is cleared by removing the record"
        );
        assert!(
            failure.reason.contains("authenticated server answers"),
            "the abort has to say an authenticated server answers there: {}",
            failure.reason
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the gate must refuse to remove anything"
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux with its siblings: nothing here is Linux-specific (loopback HTTP and an injected stop), but no Windows lane has run it yet.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_forbidden_answer_on_a_stopped_records_port_blocks_like_an_unauthorized_one() {
        // A server that answers 403 is as much a live, guarded HTTP server as one
        // that answers 401; narrowing the refusal check to 401 alone would wave
        // it through as an unrelated listener.
        let endpoint =
            ServingEndpoint::bind_refusing_with("amd/guarded-model", "127.0.0.1", true, 403)
                .expect("bind the forbidding engine");
        let (root, paths) = test_paths("uninstall-forbidden-survivor");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-forbidden-engine",
            "vllm",
            "amd/guarded-model",
            "amd/guarded-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-forbidden-engine")
            .unwrap_or_else(|| panic!("a 403 survivor must fail the gate: {report:?}"));
        assert_eq!(failure.remedy, StopFailureRemedy::RemoveTheStoppedRecord);
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux with its siblings: nothing here is Linux-specific (loopback HTTP and an injected stop), but no Windows lane has run it yet.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_stored_endpoint_key_reaches_the_identity_probe() {
        // A keyed server answers 401 without its key and lists its model with it.
        // The record's key, when one is still stored, has to be what the probe
        // sends: passing no key reads the server as a stranger-or-refusal, and
        // here that changes the outcome from "serving our model" to "auth refused".
        let endpoint = ServingEndpoint::serving_with_authorization("amd/keyed-model");
        let (root, paths) = test_paths("uninstall-stored-key-probe");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-keyed-engine",
            "vllm",
            "amd/keyed-model",
            "amd/keyed-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");
        endpoint_keys::store_endpoint_api_key(&paths, "svc-keyed-engine", "sekret")
            .expect("store the endpoint key");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        let failure = report
            .failed
            .iter()
            .find(|failure| failure.service_id == "svc-keyed-engine")
            .unwrap_or_else(|| panic!("a keyed survivor must fail the gate: {report:?}"));
        assert_eq!(
            failure.remedy,
            StopFailureRemedy::StopWhatHoldsThePort,
            "with its key the probe sees the record's own model, not a refusal: {report:?}"
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn only_json_files_in_the_services_dir_are_service_manifests() {
        // The directory also holds non-record files (editor backups, logs); a
        // non-.json file that does not parse must not read as a corrupt record.
        let (root, paths) = test_paths("uninstall-non-json-manifest");
        fs::create_dir_all(paths.services_dir()).expect("create services dir");
        fs::write(paths.services_dir().join("svc-x.txt"), b"{ not json").expect("seed");
        fs::write(paths.services_dir().join("svc-y.json.bak"), b"{ not json").expect("seed");
        assert!(
            unreadable_service_manifests(&paths)
                .expect("scan")
                .is_empty()
        );
        fs::write(paths.services_dir().join("svc-z.json"), b"{ not json").expect("seed");
        assert_eq!(
            unreadable_service_manifests(&paths).expect("scan"),
            vec![paths.services_dir().join("svc-z.json")]
        );
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux: drives a real spawned stand-in verified through its start time and zombie-state detection.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_doomed_run_stops_nothing_on_its_way_to_the_abort() {
        // Stopping is not free and not undoable: each confirmed stop drops that
        // service's endpoint key, and a publicly bound service has to be served
        // again with an explicit flag to get one back. Once the gate is certain
        // to abort — nothing removed, tooling intact — every stop performed
        // first is pure cost for a removal that will not happen.
        //
        // The daemon failure used here is the unreadable-state one, which this
        // file already documents at length as the reason to leave the helper
        // alone. That same reasoning has to cover the services: it made no sense
        // to spare the daemon and then stop everything else for no gain.
        let server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn managed server");
        let pid = server.id();
        let (root, paths) = test_paths("uninstall-doomed-run-stops-nothing");
        paths.ensure().expect("create the app directories");
        fs::write(paths.automation_state_path(), b"{ not json")
            .expect("seed a corrupt runtime state");
        let real = rocm_core::process_start_ticks(pid).expect("start-ticks");
        let mut record = managed_record_for_pid(&paths, pid, Some(real));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.stopped.is_empty(),
            "a run that is already going to abort must stop nothing: {report:?}"
        );
        let mut server = server;
        assert!(
            server.try_wait().expect("poll the server").is_none(),
            "the managed server must be left running by a run that aborts anyway"
        );
        assert!(
            uninstall_removal_gate(&report).is_err(),
            "the unreadable runtime state must still abort the uninstall"
        );
        let _ = server.kill();
        let _ = server.wait();
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux with its siblings: nothing here is Linux-specific (loopback HTTP and an injected stop), but no Windows lane has run it yet.
    #[cfg(target_os = "linux")]
    #[test]
    fn serving_the_same_model_again_after_a_stop_does_not_doom_the_uninstall() {
        // serve M -> stop -> serve M: record A "stopped", record B "ready", same
        // host:port, and B's own server answers there. A must not block the run;
        // B gets stopped (by the injected stop) and only then is A judged.
        let endpoint = std::sync::Mutex::new(Some(ServingEndpoint::serving("amd/reused-model")));
        let port = endpoint.lock().unwrap().as_ref().unwrap().port;
        let (root, paths) = test_paths("uninstall-reused-port");
        let make = |id: &str, status: &str| {
            let mut record = ManagedServiceRecord::new(
                &paths,
                id,
                "vllm",
                "amd/reused-model",
                "amd/reused-model",
                "127.0.0.1",
                port,
                "managed",
                0,
                None,
                None,
                None,
            );
            record.status = status.to_owned();
            record.write().expect("write record");
        };
        make("svc-a", "stopped");
        make("svc-b", "ready");
        let calls = std::sync::Mutex::new(Vec::<String>::new());

        let report = stop_managed_services_with(&paths, |_, id| {
            calls.lock().unwrap().push(id.to_owned());
            // Stopping B is what frees the port.
            drop(endpoint.lock().unwrap().take());
            Ok(serde_json::json!({ "status": "stopped" }))
        })
        .expect("the pass succeeds");

        assert_eq!(*calls.lock().unwrap(), vec!["svc-b".to_owned()]);
        assert!(
            !report.failed.iter().any(|f| f.service_id == "svc-a"),
            "the stopped record shares the live record's port and must not doom the run first: {report:?}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn the_plan_read_error_warning_only_promises_a_refusal_where_the_stop_pass_runs() {
        use std::os::unix::fs::PermissionsExt;

        let (root, paths) = test_paths("uninstall-plan-read-error");
        paths.ensure().expect("create the app directories");
        // A services directory that exists but cannot be listed makes the read fail.
        fs::create_dir_all(paths.services_dir()).expect("create services dir");
        fs::set_permissions(paths.services_dir(), fs::Permissions::from_mode(0o000))
            .expect("make the services dir unreadable");
        if fs::read_dir(paths.services_dir()).is_ok() {
            // Running as root: permissions do not bind, so this cannot stage a failure.
            fs::set_permissions(paths.services_dir(), fs::Permissions::from_mode(0o755)).ok();
            let _ = fs::remove_dir_all(root);
            eprintln!("SKIPPED the_plan_read_error_warning: permissions do not bind this user");
            return;
        }

        let full = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                force_dev_binaries: true,
                ..UninstallOptions::default()
            },
        )
        .expect("plan");
        let kept = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                keep_binaries: true,
                keep_config: true,
                keep_data: true,
                ..UninstallOptions::default()
            },
        )
        .expect("plan");
        let find = |plan: &UninstallPlan| {
            plan.warnings
                .iter()
                .find(|w| w.contains("could not read the managed service records"))
                .cloned()
                .unwrap_or_default()
        };
        assert!(
            find(&full).contains("will refuse to remove anything"),
            "{}",
            find(&full)
        );
        assert!(
            find(&kept).contains("keeps the tooling") && !find(&kept).contains("will refuse"),
            "{}",
            find(&kept)
        );
        // And the behaviour the warning promises: the real command, against the
        // same unreadable directory, errors out and removes nothing.
        let marker = paths.config_dir.join("keep-me");
        fs::create_dir_all(&paths.config_dir).expect("config dir");
        fs::write(&marker, b"x").expect("seed a planned file");
        // `keep_binaries` keeps this off the real executable-discovery path: with
        // the dev-binary override a regression here would delete the shared build
        // output. The services dir lives under the data dir, so it still refuses.
        let outcome = crate::uninstall::uninstall_with_paths(
            &paths,
            &UninstallOptions {
                yes: true,
                keep_binaries: true,
                ..UninstallOptions::default()
            },
        );
        assert!(
            outcome.is_err(),
            "an unreadable services dir must abort uninstall"
        );
        assert!(marker.exists(), "an aborted uninstall must remove nothing");
        fs::set_permissions(paths.services_dir(), fs::Permissions::from_mode(0o755)).ok();
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux with its siblings: nothing here is Linux-specific (loopback HTTP and an injected stop), but no Windows lane has run it yet.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_stopped_record_spelled_with_a_wildcard_host_still_waits_for_its_live_partner() {
        // Same shape as the port-reuse case, but the stopped record says
        // `0.0.0.0` and the live one `127.0.0.1`: both name the one listener.
        let endpoint = std::sync::Mutex::new(Some(ServingEndpoint::serving("amd/reused-model")));
        let port = endpoint.lock().unwrap().as_ref().unwrap().port;
        let (root, paths) = test_paths("uninstall-reused-port-wildcard");
        let make = |id: &str, host: &str, status: &str| {
            let mut record = ManagedServiceRecord::new(
                &paths,
                id,
                "vllm",
                "amd/reused-model",
                "amd/reused-model",
                host,
                port,
                "managed",
                0,
                None,
                None,
                None,
            );
            record.status = status.to_owned();
            record.write().expect("write record");
        };
        make("svc-a", "0.0.0.0", "stopped");
        make("svc-b", "127.0.0.1", "ready");
        let report = stop_managed_services_with(&paths, |_, _| {
            drop(endpoint.lock().unwrap().take());
            Ok(serde_json::json!({ "status": "stopped" }))
        })
        .expect("the pass succeeds");
        // Only the stopped record is judged here, as in the sibling test above.
        // The live record's own post-stop probe asks whether the freed port is
        // quiet, and a concurrent test binding an ephemeral port can answer it,
        // which says nothing about the host spelling this test pins.
        assert!(
            !report.failed.iter().any(|f| f.service_id == "svc-a"),
            "a differently spelled host for the same listener must not doom the run: {report:?}"
        );
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux: drives a real spawned stand-in verified through its start time and zombie-state detection.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_deferred_stopped_record_is_judged_once_its_live_partner_has_stopped() {
        // The stopped record shares `::1` with the live one, so it waits for the
        // live stop. The live record's own probe looks at `::1` and finds
        // nothing, so it is confirmed stopped; but the stopped record's wildcard
        // host also answers on IPv4 loopback, where a survivor still serves its
        // model. Only the post-stop judgement of the deferred record can see it,
        // so dropping that judgement lets the removal through.
        let endpoint = ServingEndpoint::serving("amd/reused-model");
        let port = endpoint.port;
        let (root, paths) = test_paths("uninstall-deferred-survivor");
        // The live record is held live by a real process, not by an answering
        // endpoint: nothing answers on `::1`, and a record whose process is gone
        // and whose endpoint is silent is demoted to stopped on load.
        let supervisor = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn the live record's supervisor"),
        );
        let supervisor_pid = supervisor.0.id();
        let make = |id: &str, host: &str, status: &str, pid: u32| {
            let mut record = ManagedServiceRecord::new(
                &paths,
                id,
                "vllm",
                "amd/reused-model",
                "amd/reused-model",
                host,
                port,
                "managed",
                pid,
                None,
                None,
                None,
            );
            if pid != 0 {
                record.supervisor_start_ticks = rocm_core::process_start_ticks(pid);
            }
            record.status = status.to_owned();
            record.write().expect("write record");
        };
        make("svc-a", "::", "stopped", 0);
        make("svc-b", "::1", "ready", supervisor_pid);

        let report = stop_managed_services_with(&paths, |_, _| {
            Ok(serde_json::json!({ "status": "stopped" }))
        })
        .expect("the pass succeeds");

        let ids: Vec<&str> = report
            .failed
            .iter()
            .map(|f| f.service_id.as_str())
            .collect();
        assert_eq!(ids, vec!["svc-a"], "{report:?}");
        assert_eq!(
            report.failed[0].remedy,
            StopFailureRemedy::StopWhatHoldsThePort
        );
        assert_eq!(report.stopped, vec!["svc-b".to_owned()], "{report:?}");
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_stop_that_a_survivor_outlives_says_the_key_is_gone_and_it_is() {
        // A keyed service is stopped for real (the production stop, which drops
        // its endpoint key), then something still answers with its model, so the
        // run aborts. The abort must say the key was dropped, and the key must
        // actually be gone: the message and the state asserted together.
        let endpoint = ServingEndpoint::serving("amd/keyed-model");
        let (root, paths) = test_paths("uninstall-keyed-survivor");
        let mut server = crate::test_support::bare_command("sleep")
            .arg("60")
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("spawn the managed server stand-in");
        let pid = server.id();
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-keyed",
            "vllm",
            "amd/keyed-model",
            "amd/keyed-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            pid,
            None,
            None,
            None,
        );
        record.engine_pid = Some(pid);
        record.supervisor_start_ticks = rocm_core::process_start_ticks(pid);
        record.status = "ready".to_owned();
        record.write().expect("write record");
        endpoint_keys::store_endpoint_api_key(&paths, "svc-keyed", "live-secret")
            .expect("store the key");
        assert!(endpoint_keys::endpoint_api_key(&paths, "svc-keyed").is_some());

        let report = stop_managed_services_before_uninstall(&paths).expect("the pass runs");
        let message = format!(
            "{:#}",
            uninstall_removal_gate(&report).expect_err("the survivor aborts the run")
        );
        assert!(
            message.contains("the stop already dropped this service's endpoint key"),
            "{message}"
        );
        assert_eq!(
            endpoint_keys::endpoint_api_key(&paths, "svc-keyed"),
            None,
            "the message claims the key was dropped: {message}"
        );
        assert_stopped_within_grace(
            &mut server,
            "the stop that dropped the key must also have stopped the process",
        );
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    // Gated to Linux with its siblings: nothing here is Linux-specific (loopback HTTP and an injected stop), but no Windows lane has run it yet.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_live_partner_is_not_named_twice_through_its_stopped_twin() {
        // Same port, one record stopped and one live. When the live one's stop
        // fails, its own failure explains the listener there; the stopped twin
        // must not add a second, wrong "the port holder" failure.
        let endpoint = ServingEndpoint::serving("amd/reused-model");
        let (root, paths) = test_paths("uninstall-failed-partner");
        let make = |id: &str, status: &str| {
            let mut record = ManagedServiceRecord::new(
                &paths,
                id,
                "vllm",
                "amd/reused-model",
                "amd/reused-model",
                "127.0.0.1",
                endpoint.port,
                "managed",
                0,
                None,
                None,
                None,
            );
            record.status = status.to_owned();
            record.write().expect("write record");
        };
        make("svc-a", "stopped");
        make("svc-b", "ready");

        let report = stop_managed_services_with(&paths, |_, _| anyhow::bail!("stop blew up"))
            .expect("the pass succeeds");

        let ids: Vec<&str> = report
            .failed
            .iter()
            .map(|f| f.service_id.as_str())
            .collect();
        assert_eq!(ids, vec!["svc-b"], "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheService);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn the_daemon_stop_skips_pid_zero_and_its_own_pid() {
        for pid in [0, std::process::id()] {
            let (root, paths) = test_paths("uninstall-daemon-self-pid");
            let mut state = runtime_state(true, pid);
            state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
            state.write(&paths).expect("write runtime state");
            let mut report = ManagedServiceStopReport::default();
            stop_background_helper_with(&paths, &mut report, |_, _| {
                panic!("pid {pid} must never be signalled")
            });
            assert!(
                report.failed.is_empty() && !report.helper_stopped,
                "{report:?}"
            );
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn localhost_and_loopback_name_one_listener_but_other_hosts_do_not() {
        assert!(hosts_name_one_listener("localhost", "127.0.0.1"));
        assert!(hosts_name_one_listener("127.0.0.1", "127.0.0.1"));
        // `localhost` resolves to `::1` on many hosts (typically Windows), so it
        // can name a listener on either family.
        assert!(hosts_name_one_listener("localhost", "::1"));
        assert!(hosts_name_one_listener("::1", "localhost"));
        assert!(!hosts_name_one_listener("127.0.0.1", "::1"));
        assert!(!hosts_name_one_listener("10.0.0.5", "127.0.0.1"));
        assert!(!hosts_name_one_listener("localhost", "10.0.0.5"));
    }

    #[test]
    fn a_helper_only_stop_prints_a_success_line() {
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: Vec::new(),
            warnings: Vec::new(),
            helper_stopped: true,
            ..ManagedServiceStopReport::default()
        };
        assert_eq!(
            uninstall_removal_gate(&report).unwrap().as_deref(),
            Some("stopped the background helper (rocmd)")
        );
    }

    #[test]
    fn the_stopped_service_advice_names_a_serve_command_that_restores_a_public_bind() {
        let report = ManagedServiceStopReport {
            stopped: vec!["svc-a".to_owned()],
            relaunch: vec![format!(
                "svc-a: `{}`",
                rocm_core::relaunch_command_for("<model>", "", "0.0.0.0", 8000, true)
            )],
            failed: vec![FailedManagedServiceStop {
                service_id: "svc-b".to_owned(),
                reason: "r".to_owned(),
                remedy: StopFailureRemedy::StopTheService,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert!(
            message.contains(&format!(
                "svc-a: `{}`",
                rocm_core::relaunch_command_for("<model>", "", "0.0.0.0", 8000, true)
            )) && message.contains("--allow-public-bind"),
            "the stopped public service gets the command that restores its bind: {message}"
        );
        // The same builder the two refusals use: a keyed service gets
        // `--require-api-key`, and the key itself is optional.
        assert!(message.contains("--require-api-key"), "{message}");
        assert!(
            message.contains(rocm_core::RELAUNCH_KEY_CHOICE),
            "{message}"
        );
    }

    // Gated to Linux with its siblings: loopback HTTP plus an injected stop.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_abort_advice_for_a_stopped_service_carries_its_own_model_engine_and_port() {
        // The production stop pass builds `report.relaunch` from the stopped
        // record; a failure recorded afterwards (a later service that would not
        // stop) is what turns the pass into an abort that prints it.
        let endpoint = std::sync::Mutex::new(Some(ServingEndpoint::serving("amd/org-model-7b")));
        let port = endpoint.lock().unwrap().as_ref().unwrap().port;
        let (root, paths) = test_paths("uninstall-relaunch-advice");
        let make = |id: &str, host: &str, port: u16| {
            let mut record = ManagedServiceRecord::new(
                &paths,
                id,
                "vllm",
                "amd/org-model-7b",
                "amd/org-model-7b",
                host,
                port,
                "managed",
                0,
                None,
                None,
                None,
            );
            record.status = "ready".to_owned();
            record.requires_api_key = true;
            record.write().expect("write record");
        };
        make("svc-ok", "0.0.0.0", port);

        let mut report = stop_managed_services_with(&paths, |_, _| {
            drop(endpoint.lock().unwrap().take());
            Ok(serde_json::json!({ "status": "stopped" }))
        })
        .expect("the pass succeeds");
        report.failed.push(FailedManagedServiceStop {
            service_id: "svc-later".to_owned(),
            reason: "r".to_owned(),
            remedy: StopFailureRemedy::StopTheService,
        });

        let expected = format!(
            "svc-ok: `rocm serve amd/org-model-7b --host 0.0.0.0 --port {port} \
             --allow-public-bind --require-api-key --engine vllm`"
        );
        assert_eq!(report.relaunch, vec![expected.clone()], "{report:?}");
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert!(message.contains(&expected), "{message}");
        assert!(
            !message.contains("<model>") && !message.contains("<port>"),
            "the advice must be runnable as printed: {message}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_survivor_behind_an_already_stopped_record_dooms_the_run_before_anything_is_stopped() {
        // The retry the abort message asks for: last run's survivor reads as an
        // already-stopped record whose endpoint still serves its own model. That
        // verdict needs nothing this pass stops, so it must land before the live
        // server is touched.
        let endpoint = ServingEndpoint::serving("amd/survivor-model");
        let mut server = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn managed server"),
        );
        let pid = server.0.id();
        let mut daemon = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn a verified daemon stand-in"),
        );
        let daemon_pid = daemon.0.id();
        let (root, paths) = test_paths("uninstall-doomed-by-stopped-record");
        let mut survivor = ManagedServiceRecord::new(
            &paths,
            "svc-survivor",
            "vllm",
            "amd/survivor-model",
            "amd/survivor-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        survivor.status = "stopped".to_owned();
        survivor.write().expect("write survivor record");
        let mut state = runtime_state(true, daemon_pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(daemon_pid);
        assert!(state.daemon_start_ticks.is_some(), "a verified daemon");
        state.write(&paths).expect("write runtime state");
        let mut live = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        live.status = "ready".to_owned();
        live.write().expect("write live record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.stopped.is_empty(),
            "nothing may be stopped: {report:?}"
        );
        assert!(
            server.0.try_wait().expect("poll the server").is_none(),
            "the live server must be left running by a run that aborts anyway"
        );
        assert!(
            daemon.0.try_wait().expect("poll the daemon").is_none() && !report.helper_stopped,
            "a verified daemon must not be force-killed by a run that aborts anyway: {report:?}"
        );
        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.service_id == "svc-survivor"),
            "{report:?}"
        );
        assert!(uninstall_removal_gate(&report).is_err());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_stopped_helper_is_reported_apart_from_services_and_worded_as_a_helper() {
        let failed_after = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![FailedManagedServiceStop {
                service_id: "svc".to_owned(),
                reason: "still ready".to_owned(),
                remedy: StopFailureRemedy::StopTheService,
            }],
            warnings: Vec::new(),
            helper_stopped: true,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&failed_after).unwrap_err());
        assert!(
            message.contains("background helper (rocmd) was stopped"),
            "{message}"
        );
        assert!(
            !message.contains("endpoint keys"),
            "the helper has no endpoint key, and no services were stopped: {message}"
        );

        let ok = ManagedServiceStopReport {
            stopped: vec!["a".to_owned()],
            failed: Vec::new(),
            warnings: Vec::new(),
            helper_stopped: true,
            ..ManagedServiceStopReport::default()
        };
        assert_eq!(
            uninstall_removal_gate(&ok).unwrap().as_deref(),
            Some(
                "stopped 1 managed service(s) before removal; stopped the background helper (rocmd)"
            )
        );
    }

    #[test]
    fn an_endpoint_that_answers_without_a_usable_listing_discloses_the_fail_open() {
        // `ProceedUnidentified`: the port still accepts connections, the record is
        // already stopped, and uninstall proceeds. The warning is the only thing
        // that makes that a disclosed tradeoff.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (root, paths) = test_paths("uninstall-unidentified-listener");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-wedged",
            "vllm",
            "amd/m",
            "amd/m",
            "127.0.0.1",
            port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(report.failed.is_empty(), "{report:?}");
        assert!(
            report.warnings.iter().any(
                |w| w.contains("did not answer the identity probe") && w.contains("svc-wedged")
            ),
            "{report:?}"
        );
        drop(listener);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unparseable_manifest_aborts_before_any_service_is_stopped() {
        // Same shape as the daemon case and worse: a manifest that cannot be
        // parsed may itself describe a live, GPU-holding server, so collecting
        // it last meant every other service was already down — and its key
        // already dropped — before the run turned out to be doomed.
        //
        // The daemon is staged live and fully verifiable here on purpose. It is
        // the one thing the gate would otherwise still destroy on a doomed run:
        // the manifest scan only reads, so putting the force-kill ahead of it
        // terminates a healthy `rocmd` for an uninstall that removes nothing.
        let server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn managed server");
        let pid = server.id();
        let daemon = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn background helper");
        let daemon_pid = daemon.id();
        let (root, paths) = test_paths("uninstall-bad-manifest-ordering");
        paths.ensure().expect("create the app directories");
        let mut state = runtime_state(true, daemon_pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(daemon_pid);
        state.write(&paths).expect("write runtime state");
        let real = rocm_core::process_start_ticks(pid).expect("start-ticks");
        let mut record = managed_record_for_pid(&paths, pid, Some(real));
        record.status = "ready".to_owned();
        record.write().expect("write service record");
        fs::write(paths.services_dir().join("svc-corrupt.json"), b"{ not json")
            .expect("seed an unparseable manifest");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        assert!(
            report.stopped.is_empty(),
            "an unparseable manifest must abort before anything is stopped: {report:?}"
        );
        let mut server = server;
        let mut daemon = daemon;
        assert!(
            server.try_wait().expect("poll the server").is_none(),
            "the healthy service must be untouched when the run aborts on another record"
        );
        assert!(
            daemon.try_wait().expect("poll the helper").is_none(),
            "a live, verifiable rocmd must not be force-killed for a run that removes nothing"
        );
        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.remedy == StopFailureRemedy::RepairTheRecord),
            "the unparseable manifest must be the recorded failure: {report:?}"
        );
        let _ = server.kill();
        let _ = server.wait();
        let _ = daemon.kill();
        let _ = daemon.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_record_without_a_start_time_is_a_legacy_record_where_start_times_are_readable() {
        // The readable-start-time half of the predicate's contract (Linux, Windows), and no more than that.
        //
        // What actually prevents the conflation this predicate exists for —
        // answering "can this platform report a start-time?" by reading the PID
        // under inspection, which cannot tell "no `/proc` on this OS" from "that
        // read just failed" — is the signature: `record_predates_start_ticks`
        // takes no PID, so passing one is a compile error. It is prevented by
        // construction, not caught by an assertion, and no assertion here should
        // claim otherwise.
        //
        // The guard's end-to-end behaviour is pinned separately, by
        // `uninstall_never_kills_a_daemon_pid_from_a_state_file_that_predates_\
        // start_ticks`, which stages a live unrelated process against a legacy
        // record and fails if the guard is removed.
        assert!(
            record_predates_start_ticks(None),
            "where start-times are readable, a record carrying none predates the field"
        );
        assert!(
            !record_predates_start_ticks(Some(1)),
            "a record that carries a start-time is never a pre-upgrade record"
        );
    }

    // `sleep` as a stand-in for the process that inherited the pid.
    #[cfg(unix)]
    #[test]
    fn uninstall_never_signals_a_daemon_pid_recorded_as_already_stopped() {
        // `running: false` is written by exactly one place — rocmd's clean
        // shutdown, on its way out. (A daemon started without
        // `--automations-enabled` returns before its first state write, so it
        // never persists a false flag while alive.) The pid in such a record
        // therefore belongs to a process that has already exited, and anything
        // live under that number today inherited it.
        //
        // Windows is where this is the only defence: `process_start_ticks` is
        // unset there for a record written before the upgrade, so the identity check falls back to its legacy
        // `Matches` verdict and the force tree-kill lands on a stranger. That
        // shape cannot be staged on Linux — identity genuinely works here — so
        // this stages the same *decision*: a live pid that the identity check
        // will confirm, which must still be left alone because the record says
        // the daemon is stopped.
        let mut stranger = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn unrelated process");
        let pid = stranger.id();
        let (root, paths) = test_paths("uninstall-daemon-recorded-stopped");
        let mut state = runtime_state(false, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        state.write(&paths).expect("write runtime state");

        let report =
            stop_managed_services_before_uninstall(&paths).expect("stop pass should succeed");

        // `try_wait`, not `process_is_running`: a signalled child we have not
        // reaped is a zombie, and a zombie still reads as running — so the
        // liveness check would pass over the very kill this test exists to
        // catch. An exit status here means it was signalled.
        assert!(
            stranger.try_wait().expect("poll the stranger").is_none(),
            "a pid recorded as already stopped must never be signalled: uninstall killed an \
             unrelated process"
        );
        assert!(
            report.stopped.is_empty(),
            "the daemon was already stopped, so nothing was stopped here: {report:?}"
        );
        assert!(
            report.failed.is_empty(),
            "an already-stopped daemon is not an obstacle to uninstall: {report:?}"
        );
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn every_wildcard_bind_spelling_is_probed_on_both_loopback_families() {
        // A wildcard probed literally is not portable and would read as "nothing
        // is serving" — the gate's failure-open direction, so it matters.
        //
        // Both families, not one: a wildcard record does not say which protocol
        // the listener bound, and the two loopbacks are not interchangeable. A
        // `::` bind with the usual `IPV6_V6ONLY=1` — the default on Windows —
        // answers on `::1` and refuses `127.0.0.1`, so probing IPv4 alone reads
        // a live engine as gone and waves the removal through.
        for wildcard in [
            "0.0.0.0",
            "::",
            "[::]",
            "0:0:0:0:0:0:0:0",
            "*",
            "",
            "  0.0.0.0  ",
        ] {
            assert_eq!(
                probe_hosts(wildcard),
                vec!["127.0.0.1".to_owned(), "::1".to_owned()],
                "wildcard {wildcard:?} must be probed on both loopback families"
            );
        }
        for literal in ["127.0.0.1", "192.168.1.10", "example.internal"] {
            assert_eq!(
                probe_hosts(literal),
                vec![literal.to_owned()],
                "a concrete host must be probed as recorded, and only there"
            );
        }
        // A concrete host still has to come back in a form that resolves.
        // `(host, port).to_socket_addrs()` rejects a bracketed literal and
        // anything padded, and the caller reads a resolution failure as "nothing
        // is serving" — so handing the raw spelling through would delete the
        // recovery tooling while the endpoint is live.
        for (recorded, probed) in [
            ("[::1]", "::1"),
            ("  127.0.0.1  ", "127.0.0.1"),
            ("[FE80::1]", "fe80::1"),
        ] {
            assert_eq!(
                probe_hosts(recorded),
                vec![probed.to_owned()],
                "a concrete host must be probed in a resolvable form"
            );
        }
        // Every probed form, wildcard expansions included, has to resolve:
        // `(host, port).to_socket_addrs()` rejects a bracketed literal and
        // anything padded, and the caller reads a resolution failure as "nothing
        // is serving" — so handing a raw spelling through would delete the
        // recovery tooling while the endpoint is live.
        for recorded in ["[::1]", "  127.0.0.1  ", "[FE80::1]", "::", "0.0.0.0", "*"] {
            for probed in probe_hosts(recorded) {
                assert!(
                    std::net::ToSocketAddrs::to_socket_addrs(&(probed.as_str(), 1u16)).is_ok(),
                    "the probed form {probed:?} of {recorded:?} must resolve"
                );
            }
        }
    }

    #[test]
    fn only_an_uninstall_that_removes_the_recovery_tooling_stops_servers() {
        // `--keep-binaries --keep-data` removes the cache alone: `rocm services
        // stop` and every service record survive, so there is nothing to protect
        // by force-stopping live servers.
        let (root, paths) = test_paths("uninstall-recovery-tooling-scope");
        let cache_only = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "cache",
                path: paths.cache_dir.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        assert!(
            !plan_removes_recovery_tooling(&cache_only, &paths),
            "a cache-only uninstall keeps the tooling that stops servers"
        );

        let with_binaries = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "binary",
                path: PathBuf::from("/usr/local/bin/rocm"),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        assert!(
            plan_removes_recovery_tooling(&with_binaries, &paths),
            "removing the binaries takes away `rocm services stop`"
        );

        let with_data = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "data",
                path: paths.data_dir.clone(),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        assert!(
            plan_removes_recovery_tooling(&with_data, &paths),
            "removing the data dir takes away the service records"
        );

        // The other direction: an entry INSIDE the services directory removes
        // service records without being (or containing) the data dir itself.
        let inside_services = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "data",
                path: paths.services_dir().join("svc-a.json"),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        assert!(
            plan_removes_recovery_tooling(&inside_services, &paths),
            "removing a service record takes away what stops its server"
        );
        let elsewhere = UninstallPlan {
            actions: vec![UninstallPlanEntry {
                kind: "cache",
                path: paths.data_dir.join("unrelated").join("file"),
                planned: crate::uninstall_plan::PlannedAs::Unchecked,
            }],
            ..UninstallPlan::default()
        };
        assert!(
            !plan_removes_recovery_tooling(&elsewhere, &paths),
            "a path beside the services directory leaves it alone"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_plan_does_not_promise_a_stop_for_a_live_record_the_gate_refuses() {
        // A live record whose pid has no recorded start time is refused, not
        // stopped. The plan is the last thing read before confirming, so it
        // must say that — and the claim is only worth anything next to the
        // outcome it describes, so both come from the one run.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-plan-tickless");
        paths.ensure().expect("create marked roots");
        let mut record = managed_record_for_pid(&paths, pid, None);
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                force_dev_binaries: true,
                ..UninstallOptions::default()
            },
        )
        .expect("build the plan");
        let refusal = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("will refuse to remove anything"))
            .expect("the plan says the run will refuse");
        assert!(
            refusal.contains("no start time was recorded")
                && refusal.contains("will stop nothing")
                && refusal.contains("svc-managed-stop"),
            "the plan must say the stop will be refused and for which record: {refusal}"
        );
        let count = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("managed service record(s) under"))
            .expect("the plan counts the managed services");
        assert!(
            count.contains("none of them will be stopped")
                && !count.contains("will be stopped before removal"),
            "the plan must not promise the stop the gate refuses: {count}"
        );

        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("the record the plan said would be refused must not be stopped")
        })
        .expect("stop pass");
        assert_eq!(
            report.failed.len(),
            1,
            "the gate refuses exactly what the plan said it would: {report:?}"
        );
        assert_eq!(
            report.failed[0].remedy,
            StopFailureRemedy::ConfirmTheServicePid
        );
        assert!(child.try_wait().expect("poll").is_none(), "left alive");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unparseable_record_beside_a_live_one_makes_the_plan_refuse_and_the_stop_pass_stop_nothing()
     {
        // A live, verifiable server plus a manifest that does not parse. The plan
        // used to count the live record and say "will be stopped before removal"
        // while the stop pass refused on the manifest before touching anything.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-plan-bad-manifest");
        paths.ensure().expect("create marked roots");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");
        let bad = paths.services_dir().join("bad.json");
        fs::write(&bad, b"{").expect("plant an unparseable manifest");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let refusal = plan_warning_containing(&plan, "will refuse to remove anything")
            .expect("the plan says the run will refuse");
        assert!(
            refusal.contains(&bad.display().to_string()) && refusal.contains("will stop nothing"),
            "{refusal}"
        );
        let count = plan_warning_containing(&plan, "managed service record(s) under")
            .expect("the plan counts the managed services");
        assert!(
            count.contains("none of them will be stopped")
                && !count.contains("will be stopped before removal"),
            "{count}"
        );

        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("the run the plan said would refuse must stop nothing")
        })
        .expect("stop pass");
        assert!(report.stopped.is_empty(), "{report:?}");
        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::RepairTheRecord);
        assert!(child.try_wait().expect("poll").is_none(), "left alive");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_verifiable_record_beside_a_tickless_one_is_not_stopped_and_the_plan_says_so() {
        // The refusal returns before any stop, so "the others will be stopped"
        // was never true. Two live servers, one without a start time: neither is
        // stopped, and the plan says so for both.
        let mut ticked = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a verifiable server");
        let mut tickless = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a tickless server");
        let (root, paths) = test_paths("uninstall-plan-partial-refusal");
        paths.ensure().expect("create marked roots");
        let mut good = managed_record_named(
            &paths,
            "svc-good",
            ticked.id(),
            rocm_core::process_start_ticks(ticked.id()),
        );
        good.status = "ready".to_owned();
        good.write().expect("write the verifiable record");
        let mut bad = managed_record_named(&paths, "svc-bad", tickless.id(), None);
        bad.status = "ready".to_owned();
        bad.write().expect("write the tickless record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let refusal = plan_warning_containing(&plan, "will refuse to remove anything")
            .expect("the plan says the run will refuse");
        assert!(
            refusal.contains("svc-bad") && !refusal.contains("svc-good"),
            "{refusal}"
        );
        let count = plan_warning_containing(&plan, "managed service record(s) under")
            .expect("the plan counts the managed services");
        assert!(
            count.contains("2 of 2")
                && count.contains("none of them will be stopped")
                && !count.contains("the others will be stopped"),
            "{count}"
        );

        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("a refused run must not stop the verifiable record either")
        })
        .expect("stop pass");
        assert!(report.stopped.is_empty(), "{report:?}");
        assert!(ticked.try_wait().expect("poll").is_none(), "left alive");
        for child in [&mut ticked, &mut tickless] {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_dead_tickless_pid_beside_a_live_verifiable_one_does_not_make_the_run_refuse() {
        // `unprovable_live_pids` filters on liveness: a recorded pid that is gone
        // cannot be a reused one that gets killed. Dropping the filter would turn
        // every record with a stale engine pid into a refusal. The plan says the
        // server will be stopped, and the stop pass really does.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the live supervisor");
        let pid = child.id();
        let mut gone = crate::test_support::bare_command("true")
            .spawn()
            .expect("spawn a short-lived process");
        let dead_pid = gone.id();
        gone.wait().expect("reap it");
        let (root, paths) = test_paths("uninstall-dead-tickless-engine");
        paths.ensure().expect("create marked roots");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.engine_pid = Some(dead_pid);
        record.engine_start_ticks = None;
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        assert!(
            plan_warning_containing(&plan, "will refuse to remove anything").is_none(),
            "{:?}",
            plan.warnings
        );
        let count = plan_warning_containing(&plan, "managed service record(s) under")
            .expect("the plan counts the managed services");
        assert!(count.contains("will be stopped before removal"), "{count}");

        let report = stop_managed_services_with(&paths, |_, _| {
            Ok(serde_json::json!({ "status": "stopped" }))
        })
        .expect("stop pass");
        assert!(report.failed.is_empty(), "{report:?}");
        assert_eq!(report.stopped, vec!["svc-managed-stop".to_owned()]);
        let mut child = child;
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_record_whose_engine_is_still_alive_is_stopped_not_waved_through() {
        // `refresh_from_engine_state` adopts `failed` while the engine process is
        // still up, and the liveness refresh does not look at pids for a non-live
        // status. The status alone read as "nothing to stop", and the tooling was
        // removed under a process that may still hold the GPU.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the engine");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-failed-record-live-engine");
        paths.ensure().expect("create marked roots");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "failed".to_owned();
        record.write().expect("write service record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let count = plan_warning_containing(&plan, "managed service record(s) under")
            .expect("the plan counts the managed services");
        assert!(
            count.contains("1 of 1") && count.contains("will be stopped before removal"),
            "{count}"
        );

        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert_eq!(
            report.stopped,
            vec!["svc-managed-stop".to_owned()],
            "{report:?}"
        );
        let mut child = child;
        assert_stopped_within_grace(
            &mut child,
            "the failed record's live engine must be stopped",
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_stopped_record_with_a_reused_live_pid_is_left_to_the_port_probe() {
        // The narrower half of the same predicate: a record that reads `stopped`
        // is written only once its processes are confirmed gone, so a live pid
        // under it is a reused number. Refusing on it would block every uninstall
        // that finds an old, tickless record.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn an unrelated process");
        let (root, paths) = test_paths("uninstall-stopped-record-reused-pid");
        let mut record = managed_record_for_pid(&paths, child.id(), None);
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("a stopped record is not stopped again")
        })
        .expect("stop pass");
        assert!(report.failed.is_empty(), "{report:?}");
        assert!(child.try_wait().expect("poll").is_none(), "left alone");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_stop_that_does_not_confirm_is_a_failure_whatever_the_status_says() {
        // The decision is the confirmed flag. A supervisor's clean-exit write
        // leaves the record reading `stopped` while a grandchild is still alive;
        // the status string then says "stopped" for a stop that confirmed nothing.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-unconfirmed-stop");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report = stop_managed_services_confirmed_with(&paths, |_, _| {
            Ok((serde_json::json!({ "status": "stopped" }), false))
        })
        .expect("stop pass");
        assert!(report.stopped.is_empty(), "{report:?}");
        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheService);
        assert!(
            report.failed[0].reason.contains("could not confirm"),
            "{}",
            report.failed[0].reason
        );

        // And the converse: a confirmed stop counts whatever the report's status
        // string says, because the flag is what the stop actually established.
        let report =
            stop_managed_services_confirmed_with(&paths, |_, _| Ok((serde_json::json!({}), true)))
                .expect("stop pass");
        assert_eq!(
            report.stopped,
            vec!["svc-managed-stop".to_owned()],
            "{report:?}"
        );
        assert!(report.failed.is_empty(), "{report:?}");
        let mut child = child;
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_live_service_whose_processes_survive_the_real_stop_aborts_the_uninstall() {
        // End to end through the real stop plumbing: the record is loaded and
        // rewritten by `stop_internal_managed_service_confirmed_with`, the confirmed
        // verdict is computed from what termination reported, and only the final
        // signalling is replaced by one that leaves the process alive (as a
        // SIGKILL-resistant child would). No hand-built report is involved.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-real-stop-survivor");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report = stop_managed_services_confirmed_with(&paths, |paths, id| {
            crate::service_control::stop_internal_managed_service_confirmed_with(paths, id, |_| {
                vec![rocm_core::RecordedPidStop {
                    pid,
                    role: "supervisor_and_engine",
                    outcome: rocm_core::RecordedPidOutcome::Terminated(
                        rocm_core::TerminationOutcome::TimedOut,
                    ),
                }]
            })
        })
        .expect("stop pass");

        assert!(report.stopped.is_empty(), "{report:?}");
        assert_eq!(report.failed.len(), 1, "{report:?}");
        let error = uninstall_removal_gate(&report).expect_err("a survivor must abort");
        assert!(
            format!("{error:#}").contains("svc-managed-stop"),
            "{error:#}"
        );
        let on_disk = load_managed_service(&paths, "svc-managed-stop").expect("record kept");
        assert!(
            on_disk.stop_requested_unix_ms.is_some() && on_disk.status != "stopped",
            "an unconfirmed stop must not be recorded as stopped: {on_disk:?}"
        );
        let mut child = child;
        assert!(child.try_wait().expect("poll").is_none(), "still alive");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_stop_that_finds_the_record_already_stopped_still_reports_it_unconfirmed() {
        // The premise of the test above, on the real stop: a record that reads
        // `stopped` keeps that status through a stop whose termination did not
        // confirm. Only the flag distinguishes it from a confirmed stop.
        let (root, paths) = test_paths("uninstall-stop-keeps-status");
        let mut record = managed_record_for_pid(&paths, std::process::id(), None);
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let (report, confirmed) =
            stop_internal_managed_service_confirmed_with(&paths, "svc-managed-stop", |_| {
                vec![rocm_core::RecordedPidStop {
                    pid: std::process::id(),
                    role: "supervisor_and_engine",
                    outcome: rocm_core::RecordedPidOutcome::Terminated(
                        rocm_core::TerminationOutcome::Unverified,
                    ),
                }]
            })
            .expect("stop");
        assert_eq!(report["status"], "stopped");
        assert!(
            !confirmed,
            "an unconfirmed termination is not a confirmed stop"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unreadable_helper_state_makes_the_plan_refuse_and_the_stop_pass_say_which_file() {
        let (root, paths) = test_paths("uninstall-plan-helper-state-unreadable");
        paths.ensure().expect("create marked roots");
        let state_file = paths.automation_state_path();
        fs::create_dir_all(state_file.parent().expect("a parent")).expect("create the dir");
        fs::write(&state_file, b"{ not json").expect("plant an unparseable state file");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let refusal = plan_warning_containing(&plan, "will refuse to remove anything")
            .expect("the plan says the run will refuse");
        assert!(
            refusal.contains(&state_file.display().to_string())
                && refusal.contains("could not be read"),
            "{refusal}"
        );
        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(
            report.failed[0].remedy,
            StopFailureRemedy::RepairTheDaemonState
        );

        // A run that keeps the tooling does not check, and says so.
        let cache_only = UninstallOptions {
            yes: true,
            keep_binaries: true,
            keep_config: true,
            keep_data: true,
            ..UninstallOptions::default()
        };
        let plan = build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &cache_only)
            .expect("build the cache plan");
        assert!(
            plan_warning_containing(&plan, "will refuse to remove anything").is_none(),
            "{:?}",
            plan.warnings
        );
        let note = plan_warning_containing(&plan, "background helper")
            .expect("the cache-only plan names the unreadable state");
        assert!(note.contains("does not check it"), "{note}");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_recycled_helper_pid_is_neither_planned_nor_stopped() {
        // The recorded pid is alive but its start time does not match: that is a
        // reused number, so there is nothing of ours to stop. The plan must not
        // say "will be stopped", and the stop pass must leave the process alone.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn an unrelated process");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-helper-recycled");
        let mut state = runtime_state(true, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid).map(|t| t.wrapping_add(1));
        state.write(&paths).expect("write runtime state");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        assert!(
            plan_warning_containing(&plan, "background helper").is_none(),
            "{:?}",
            plan.warnings
        );
        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert!(
            !report.helper_stopped && report.failed.is_empty(),
            "{report:?}"
        );
        assert!(child.try_wait().expect("poll").is_none(), "left alone");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_helper_recorded_as_not_running_is_neither_planned_nor_stopped() {
        // `running: false` is the clean-shutdown write: the pid in the file names
        // a process that already exited, and whatever is alive under it now is
        // someone else's — even when its start time happens to match.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn an unrelated process");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-helper-not-running");
        let mut state = runtime_state(false, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        state.write(&paths).expect("write runtime state");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        assert!(
            plan_warning_containing(&plan, "background helper").is_none(),
            "{:?}",
            plan.warnings
        );
        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert!(
            !report.helper_stopped && report.failed.is_empty(),
            "{report:?}"
        );
        assert!(child.try_wait().expect("poll").is_none(), "left alone");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_helper_is_stopped_with_the_whole_tree_scope() {
        // The production stop hands the termination `HELPER_KILL_SCOPE`; a
        // single-process kill would leave the helper's engine children holding
        // the GPU. The injected termination sees the scope the real one would.
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-helper-scope");
        let mut state = runtime_state(true, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        state.write(&paths).expect("write runtime state");

        let mut seen = None;
        let mut report = ManagedServiceStopReport::default();
        stop_background_helper_with(&paths, &mut report, |_, scope| {
            seen = Some(scope);
            rocm_core::TerminationOutcome::Graceful
        });
        assert_eq!(seen, Some(rocm_core::KillScope::Tree));
        assert_eq!(seen, Some(HELPER_KILL_SCOPE));
        assert!(report.helper_stopped, "{report:?}");
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_verified_helper_is_left_running_by_a_run_that_refuses_on_a_tickless_service() {
        // The plan is the last thing read before confirming. With a verified live
        // helper and a service whose live pid has no recorded start time, the run
        // refuses before stopping anything, so the helper must not be described as
        // about to be stopped, and the stop pass must leave it alone: no helper
        // termination, no per-service stop.
        let mut helper = None;
        let (root, paths) = test_paths("uninstall-helper-with-refusing-service");
        helper.replace(plant_verified_helper(&paths));
        let mut server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live managed server");
        let mut record = managed_record_for_pid(&paths, server.id(), None);
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let note = plan_warning_containing(&plan, "background helper (rocmd")
            .expect("the plan names the live helper");
        assert!(
            note.contains("left running") && !note.contains("will be stopped"),
            "the helper line must not promise a stop on a run that refuses: {note}"
        );
        assert!(
            plan_warning_containing(&plan, "will refuse to remove anything").is_some(),
            "{:?}",
            plan.warnings
        );

        let stops = std::sync::atomic::AtomicUsize::new(0);
        let terminations = std::sync::atomic::AtomicUsize::new(0);
        let report = stop_managed_services_with_helper_stop(
            &paths,
            |_, _| {
                stops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok((serde_json::json!({ "status": "stopped" }), true))
            },
            |_, _| {
                terminations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                rocm_core::TerminationOutcome::Graceful
            },
        )
        .expect("stop pass");
        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.remedy == StopFailureRemedy::ConfirmTheServicePid),
            "the run refuses exactly as the plan said: {report:?}"
        );
        assert_eq!(stops.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(terminations.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(!report.helper_stopped, "{report:?}");
        let mut helper = helper.take().expect("helper");
        assert!(helper.try_wait().expect("poll").is_none(), "left running");
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = server.kill();
        let _ = server.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_verified_helper_is_left_running_by_a_run_whose_service_records_cannot_be_read() {
        // A `*.json` entry that is a directory cannot be read, as root or not, so
        // the plan's own read of the records fails and the stop pass errors. The
        // helper line must say the same thing the abort does: left running.
        let (root, paths) = test_paths("uninstall-helper-with-unreadable-records");
        let mut helper = plant_verified_helper(&paths);
        fs::create_dir_all(paths.services_dir().join("boom.json"))
            .expect("plant an unreadable entry");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        assert!(
            plan_warning_containing(&plan, "could not read the managed service records")
                .is_some_and(|line| line.contains("will refuse to remove anything")),
            "{:?}",
            plan.warnings
        );
        let note = plan_warning_containing(&plan, "background helper (rocmd")
            .expect("the plan names the live helper");
        assert!(
            note.contains("left running") && !note.contains("will be stopped"),
            "the helper line must not promise a stop on a run that aborts: {note}"
        );

        let terminations = std::sync::atomic::AtomicUsize::new(0);
        let outcome = stop_managed_services_with_helper_stop(
            &paths,
            |_, _| panic!("no service may be stopped"),
            |_, _| {
                terminations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                rocm_core::TerminationOutcome::Graceful
            },
        );
        assert!(outcome.is_err(), "the unreadable records abort the pass");
        assert_eq!(terminations.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(helper.try_wait().expect("poll").is_none(), "left running");
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_verified_helper_is_stopped_by_a_run_that_proceeds_and_the_plan_says_so() {
        let (root, paths) = test_paths("uninstall-helper-proceeds");
        let mut helper = plant_verified_helper(&paths);
        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let note = plan_warning_containing(&plan, "background helper (rocmd")
            .expect("the plan names the live helper");
        assert!(note.contains("will be stopped before removal"), "{note}");
        let terminations = std::sync::atomic::AtomicUsize::new(0);
        let report = stop_managed_services_with_helper_stop(
            &paths,
            |_, _| panic!("no services"),
            |_, _| {
                terminations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                rocm_core::TerminationOutcome::Graceful
            },
        )
        .expect("stop pass");
        assert_eq!(terminations.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(
            report.helper_stopped && report.failed.is_empty(),
            "{report:?}"
        );
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn an_unverifiable_helper_is_named_by_a_plan_that_also_cannot_read_the_records() {
        // The records-read error aborts the run before the helper is looked at, so
        // the pre-flight refusal line is absent; the helper line must still name the
        // unverifiable helper and promise a refusal, never a stop.
        let (root, paths) = test_paths("uninstall-unverifiable-helper-and-unreadable");
        let mut helper = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let mut state = runtime_state(true, helper.id());
        state.daemon_start_ticks = None;
        state.write(&paths).expect("write runtime state");
        fs::create_dir_all(paths.services_dir().join("boom.json"))
            .expect("plant an unreadable entry");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &full_plan_options(),
        )
        .expect("build the plan");
        let line = plan
            .warnings
            .iter()
            .find(|line| line.contains("rocmd") && line.contains("identity could not be verified"))
            .unwrap_or_else(|| panic!("the helper is named: {:?}", plan.warnings));
        assert!(
            line.contains("will refuse to remove anything") && !line.contains("will be stopped"),
            "{line}"
        );
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_helper_that_cannot_be_confirmed_stopped_stops_no_service_after_it() {
        // The helper is stopped first so it cannot respawn what the services pass
        // stops; if that stop does not confirm, no service may be stopped, since
        // each stop drops that service's endpoint key for good.
        let (root, paths) = test_paths("uninstall-helper-timeout-stops-no-service");
        let mut helper = plant_verified_helper(&paths);
        let mut server = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live managed server");
        let ticks = rocm_core::process_start_ticks(server.id());
        let mut record = managed_record_for_pid(&paths, server.id(), ticks);
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let stops = std::sync::atomic::AtomicUsize::new(0);
        let report = stop_managed_services_with_helper_stop(
            &paths,
            |_, _| {
                stops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok((serde_json::json!({ "status": "stopped" }), true))
            },
            |_, _| rocm_core::TerminationOutcome::TimedOut,
        )
        .expect("stop pass");
        assert!(
            report
                .failed
                .iter()
                .any(|failure| failure.remedy == StopFailureRemedy::StopTheDaemon),
            "{report:?}"
        );
        assert_eq!(
            stops.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "no service may be stopped once the helper stop failed: {report:?}"
        );
        assert!(report.stopped.is_empty(), "{report:?}");
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = server.kill();
        let _ = server.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_resolvable_host_with_nothing_listening_is_not_a_fail_open() {
        // `host_port_resolves` separates "nothing is listening" (the normal,
        // silent case) from "the name does not resolve" (evidence of nothing,
        // disclosed). A host that resolves must not draw the disclosure.
        let (root, paths) = test_paths("uninstall-resolvable-dead-endpoint");
        let mut record = managed_record_for_pid(&paths, std::process::id(), None);
        record.status = "stopped".to_owned();
        record.host = "127.0.0.1".to_owned();
        record.port = 0;
        record.write().expect("write service record");

        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("a stopped record is not stopped again")
        })
        .expect("stop pass");
        assert!(report.failed.is_empty(), "{report:?}");
        assert!(
            report.warnings.is_empty(),
            "a refused connect is evidence the port is free, not a fail-open: {:?}",
            report.warnings
        );
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn following_the_tickless_pid_advice_lets_the_retry_proceed() {
        // The advice for a live pid with no start time: stop it yourself, or
        // delete the record if it is not your server. Either has to clear the
        // refusal.
        let mut stopped_by_hand = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a tickless server");
        let (root, paths) = test_paths("uninstall-advice-tickless-stop");
        let mut record = managed_record_for_pid(&paths, stopped_by_hand.id(), None);
        record.status = "ready".to_owned();
        record.write().expect("write service record");
        let first =
            stop_managed_services_with(&paths, |_, _| panic!("must not stop")).expect("first pass");
        assert_eq!(first.failed.len(), 1, "{first:?}");

        stopped_by_hand.kill().expect("`kill <pid>`");
        stopped_by_hand.wait().expect("reap it");
        let second = stop_managed_services_with(&paths, |_, _| panic!("nothing left to stop"))
            .expect("retry after killing the pid");
        assert!(second.failed.is_empty(), "{second:?}");
        let _ = fs::remove_dir_all(root);

        // Or: it was not our server, so delete the record file by hand.
        let mut stranger = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn an unrelated process");
        let (root, paths) = test_paths("uninstall-advice-tickless-delete");
        let mut record = managed_record_for_pid(&paths, stranger.id(), None);
        record.status = "ready".to_owned();
        record.write().expect("write service record");
        let first =
            stop_managed_services_with(&paths, |_, _| panic!("must not stop")).expect("first pass");
        assert_eq!(first.failed.len(), 1, "{first:?}");
        fs::remove_file(paths.services_dir().join("svc-managed-stop.json"))
            .expect("delete the record file");
        let second = stop_managed_services_with(&paths, |_, _| panic!("no record left"))
            .expect("retry after deleting the record");
        assert!(second.failed.is_empty(), "{second:?}");
        assert!(stranger.try_wait().expect("poll").is_none(), "left alone");
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn following_the_daemon_pid_advice_lets_the_retry_proceed() {
        // The advice for a helper that cannot be proven to be rocmd: stop it if
        // it is rocmd, or delete the runtime state file if it is something else.
        let mut helper = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let (root, paths) = test_paths("uninstall-advice-daemon-stop");
        runtime_state(true, helper.id())
            .write(&paths)
            .expect("write runtime state");
        let first = stop_managed_services_before_uninstall(&paths).expect("first pass");
        assert_eq!(first.failed.len(), 1, "{first:?}");
        assert_eq!(
            first.failed[0].remedy,
            StopFailureRemedy::ConfirmTheDaemonPid
        );

        helper.kill().expect("`kill <pid>`");
        helper.wait().expect("reap it");
        let second = stop_managed_services_before_uninstall(&paths).expect("retry after the kill");
        assert!(second.failed.is_empty(), "{second:?}");
        let _ = fs::remove_dir_all(root);

        let mut stranger = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn an unrelated process");
        let (root, paths) = test_paths("uninstall-advice-daemon-delete");
        runtime_state(true, stranger.id())
            .write(&paths)
            .expect("write runtime state");
        let first = stop_managed_services_before_uninstall(&paths).expect("first pass");
        assert_eq!(first.failed.len(), 1, "{first:?}");
        fs::remove_file(paths.automation_state_path()).expect("delete the state file");
        let second = stop_managed_services_before_uninstall(&paths)
            .expect("retry after deleting the state file");
        assert!(
            second.failed.is_empty() && !second.helper_stopped,
            "{second:?}"
        );
        assert!(stranger.try_wait().expect("poll").is_none(), "left alone");
        let _ = stranger.kill();
        let _ = stranger.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn the_abort_names_what_the_run_already_stopped_and_the_helper_it_signalled() {
        let report = ManagedServiceStopReport {
            stopped: vec!["svc-down".to_owned()],
            relaunch: vec![format!(
                "svc-down: `{}`",
                rocm_core::relaunch_command_for("<model>", "", "0.0.0.0", 8000, true)
            )],
            failed: vec![
                FailedManagedServiceStop {
                    service_id: "svc-stuck".to_owned(),
                    reason: "still \"ready\"".to_owned(),
                    remedy: StopFailureRemedy::StopTheService,
                },
                FailedManagedServiceStop {
                    service_id: "rocmd (pid 7)".to_owned(),
                    reason: "not confirmed".to_owned(),
                    remedy: StopFailureRemedy::StopTheDaemon,
                },
            ],
            warnings: Vec::new(),
            helper_stopped: false,
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert!(
            message.contains("stopped during this run and stay stopped: svc-down"),
            "{message}"
        );
        assert!(!message.contains("before the failure"), "{message}");
        assert!(
            message.contains("signalled but not confirmed gone"),
            "{message}"
        );
        assert!(message.contains("--require-api-key"), "{message}");
        assert!(message.contains("--allow-public-bind"), "{message}");
        assert!(message.contains("ROCM_SERVE_API_KEY"), "{message}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_plan_reports_a_live_helper_even_when_no_service_record_exists() {
        // A live `rocmd` is force-stopped whether or not any service record
        // exists, so the plan cannot stay silent just because there are none.
        let helper = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let pid = helper.id();
        let (root, paths) = test_paths("uninstall-plan-helper-only");
        let mut state = runtime_state(true, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        state.write(&paths).expect("write runtime state");
        let full = UninstallOptions {
            yes: true,
            force_dev_binaries: true,
            ..UninstallOptions::default()
        };
        let cache_only = UninstallOptions {
            yes: true,
            keep_binaries: true,
            keep_config: true,
            keep_data: true,
            ..UninstallOptions::default()
        };

        let plan = build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &full)
            .expect("build the full plan");
        let note = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("background helper"))
            .expect("the plan names the live helper");
        assert!(
            note.contains(&format!("pid {pid}")) && note.contains("will be stopped"),
            "{note}"
        );
        let cache_plan =
            build_uninstall_plan(&paths, &rocm_core::AppPathSources::default(), &cache_only)
                .expect("build the cache plan");
        let cache_note = cache_plan
            .warnings
            .iter()
            .find(|warning| warning.contains("background helper"))
            .expect("the cache-only plan names the live helper");
        assert!(
            cache_note.contains("left running") && !cache_note.contains("will be stopped"),
            "{cache_note}"
        );

        // The outcome the full plan promised.
        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert!(report.helper_stopped, "{report:?}");
        let mut helper = helper;
        assert_stopped_within_grace(&mut helper, "the helper the plan named must be stopped");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_plan_says_an_unverifiable_helper_will_block_the_uninstall() {
        // A helper whose state file carries no start time cannot be proven to be
        // rocmd, so the gate refuses rather than kill it; the plan says so.
        let helper = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let pid = helper.id();
        let (root, paths) = test_paths("uninstall-plan-helper-unverifiable");
        runtime_state(true, pid)
            .write(&paths)
            .expect("write runtime state");
        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                force_dev_binaries: true,
                ..UninstallOptions::default()
            },
        )
        .expect("build the plan");
        let note = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("will refuse to remove anything"))
            .expect("the plan names the unverifiable helper");
        assert!(
            note.contains("could not be verified") && note.contains(&format!("pid {pid}")),
            "{note}"
        );
        let report = stop_managed_services_before_uninstall(&paths).expect("stop pass");
        assert!(
            report
                .failed
                .iter()
                .any(|f| f.remedy == StopFailureRemedy::ConfirmTheDaemonPid),
            "the gate refuses exactly what the plan said it would: {report:?}"
        );
        let mut helper = helper;
        let _ = helper.kill();
        let _ = helper.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn removing_the_stopped_record_as_advised_lets_the_retry_proceed() {
        // The advice for an authenticated stranger on a stopped record's old
        // port is `rocm services remove <id> --yes`. Following it has to clear
        // the refusal; advice that left the next run aborting would be a dead
        // end. The record is removed the way that command does, by deleting its
        // manifest, and the same pass is run again.
        let endpoint = ServingEndpoint::serving_with_authorization("amd/guarded-model");
        let (root, paths) = test_paths("uninstall-advice-then-proceed");
        let mut record = ManagedServiceRecord::new(
            &paths,
            "svc-stranger-port",
            "vllm",
            "amd/guarded-model",
            "amd/guarded-model",
            "127.0.0.1",
            endpoint.port,
            "managed",
            0,
            None,
            None,
            None,
        );
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let first = stop_managed_services_before_uninstall(&paths).expect("first pass");
        assert!(
            first
                .failed
                .iter()
                .any(|f| f.remedy == StopFailureRemedy::RemoveTheStoppedRecord),
            "{first:?}"
        );

        crate::service_records::remove_managed_service_record(&paths, "svc-stranger-port", true)
            .expect("the advised command must succeed");

        let second = stop_managed_services_before_uninstall(&paths).expect("second pass");
        assert!(
            second.failed.is_empty(),
            "once the record is removed the retry must proceed: {second:?}"
        );
        assert!(uninstall_removal_gate(&second).is_ok());
        drop(endpoint);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_plan_warning_only_promises_a_stop_the_uninstall_will_perform() {
        // The plan is printed and confirmed BEFORE the stop pass decides whether
        // to run, so a warning that promises a stop on a run that keeps the
        // tooling would have the operator confirm work that never happens.
        // Asserting the predicate alone (above) cannot catch that drift; this
        // pins the operator-visible text to the same condition.
        let child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn a live managed server");
        let pid = child.id();
        let (root, paths) = test_paths("uninstall-warning-matches-behaviour");
        paths.ensure().expect("create marked roots");
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let full = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                force_dev_binaries: true,
                ..UninstallOptions::default()
            },
        )
        .expect("build the full plan");
        let full_warning = full
            .warnings
            .iter()
            .find(|warning| warning.contains("managed service record"))
            .expect("the plan warns about managed services");
        assert!(
            full_warning.contains("will be stopped before removal"),
            "a removal that takes the tooling away must promise the stop: {full_warning}"
        );

        let cache_only = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                keep_binaries: true,
                keep_config: true,
                keep_data: true,
                ..UninstallOptions::default()
            },
        )
        .expect("build the cache-only plan");
        let cache_warning = cache_only
            .warnings
            .iter()
            .find(|warning| warning.contains("managed service record"))
            .expect("the plan warns about managed services");
        assert!(
            cache_warning.contains("left running"),
            "a removal that keeps the tooling must not promise a stop: {cache_warning}"
        );
        assert!(
            !cache_warning.contains("will be stopped before removal"),
            "a removal that keeps the tooling must not promise a stop: {cache_warning}"
        );

        let mut child = child;
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn the_plan_warning_for_only_stopped_records_promises_no_stop() {
        let (root, paths) = test_paths("uninstall-warning-stopped-records");
        let mut record = managed_record_for_pid(&paths, u32::MAX - 1, None);
        record.status = "stopped".to_owned();
        record.write().expect("write service record");

        let plan = build_uninstall_plan(
            &paths,
            &rocm_core::AppPathSources::default(),
            &UninstallOptions {
                yes: true,
                force_dev_binaries: true,
                ..UninstallOptions::default()
            },
        )
        .expect("build the plan");
        let warning = plan
            .warnings
            .iter()
            .find(|warning| warning.contains("managed service record"))
            .expect("the plan warns about managed services");
        assert!(
            warning.contains("none is recorded as running"),
            "records that are not live must be described as such: {warning}"
        );
        assert!(
            !warning.contains("will be stopped"),
            "no stop is promised when nothing is live: {warning}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn uninstall_removal_gate_reports_count_when_all_stopped() {
        let report = ManagedServiceStopReport {
            stopped: vec!["a".to_owned(), "b".to_owned()],
            failed: Vec::new(),
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let line = uninstall_removal_gate(&report).expect("all stopped must proceed");
        assert_eq!(
            line.as_deref(),
            Some("stopped 2 managed service(s) before removal")
        );
    }

    #[test]
    fn uninstall_removal_gate_is_silent_with_nothing_to_stop() {
        let report = ManagedServiceStopReport::default();
        assert!(
            uninstall_removal_gate(&report)
                .expect("no services must proceed")
                .is_none(),
            "no managed services means no line to print"
        );
    }

    /// A fake OpenAI `/v1/models` endpoint on loopback that shuts itself down.
    ///
    /// `drop`ping a bare `JoinHandle` only detaches it: the thread stays parked
    /// in `accept()` holding an ephemeral port for the life of the test binary,
    /// and a failing assertion panics before any manual cleanup line. Owning the
    /// shutdown in `Drop` means the port is released even when the test fails,
    /// which is when it matters.
    struct ServingEndpoint {
        bind_host: &'static str,
        port: u16,
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl ServingEndpoint {
        /// Serve `model_id` from `/v1/models` on IPv4 loopback until dropped.
        fn serving(model_id: &str) -> Self {
            Self::bind(model_id, "127.0.0.1", false).expect("bind the surviving engine on IPv4")
        }

        /// Serve `model_id` only to a request carrying an `Authorization` header,
        /// answering 401 otherwise — a public service as the retry run meets it.
        fn serving_with_authorization(model_id: &str) -> Self {
            Self::bind(model_id, "127.0.0.1", true).expect("bind the authenticated engine")
        }

        /// Answer `/v1/models` with an empty list — an engine that is up and
        /// holding the port but has not populated its models, or is mid-unload.
        fn listing_nothing() -> Self {
            Self::bind("", "127.0.0.1", false).expect("bind the empty-listing engine")
        }

        /// Serve `model_id` on `bind_host`, or `None` when the host's address
        /// family is unavailable (IPv6 is absent in some containers, and a test
        /// that needs it has to skip rather than fail).
        fn bind(model_id: &str, bind_host: &'static str, require_auth: bool) -> Option<Self> {
            Self::bind_refusing_with(model_id, bind_host, require_auth, 401)
        }

        /// As [`Self::bind`], answering `refusal_status` to a request the
        /// authorization requirement rejects (401 and 403 are both "guarded").
        fn bind_refusing_with(
            model_id: &str,
            bind_host: &'static str,
            require_auth: bool,
            refusal_status: u16,
        ) -> Option<Self> {
            Self::bind_at(model_id, bind_host, 0, require_auth, refusal_status)
        }

        /// Both loopback families on ONE port: `v6_model` on `::1` and
        /// `v4_model` on `127.0.0.1`, so a test about a wildcard record owns
        /// both halves and no concurrent test can grab the v4 side of its port.
        /// `None` when this host has no IPv6 loopback.
        fn bind_loopback_pair(v6_model: &str, v4_model: &str) -> Option<(Self, Self)> {
            for _ in 0..50 {
                let v4 = Self::bind(v4_model, "127.0.0.1", false)?;
                if let Some(v6) = Self::bind_at(v6_model, "::1", v4.port, false, 401) {
                    return Some((v6, v4));
                }
                // The port was free on v4 but taken on v6: try another.
            }
            None
        }

        fn bind_at(
            model_id: &str,
            bind_host: &'static str,
            port: u16,
            require_auth: bool,
            refusal_status: u16,
        ) -> Option<Self> {
            use std::sync::atomic::Ordering;

            let listener = std::net::TcpListener::bind((bind_host, port)).ok()?;
            let port = listener.local_addr().ok()?.port();
            let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stopping = std::sync::Arc::clone(&shutdown);
            // An empty `model_id` means "list nothing at all", not "list a model
            // whose id is the empty string" — the two are different answers and
            // only the first is the engine-still-loading case.
            let body = if model_id.is_empty() {
                r#"{"data":[]}"#.to_owned()
            } else {
                format!(r#"{{"data":[{{"id":"{model_id}"}}]}}"#)
            };
            let thread = std::thread::spawn(move || {
                use std::io::{Read, Write};
                while let Ok((mut stream, _)) = listener.accept() {
                    if stopping.load(Ordering::SeqCst) {
                        break;
                    }
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(2)))
                        .ok();
                    let mut buffer = [0_u8; 1024];
                    let Ok(read) = stream.read(&mut buffer) else {
                        continue;
                    };
                    let authorized = !require_auth
                        || String::from_utf8_lossy(&buffer[..read])
                            .to_ascii_lowercase()
                            .contains("authorization: bearer ");
                    if authorized {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                    } else {
                        let _ = write!(
                            stream,
                            "HTTP/1.1 {refusal_status} Refused\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                        );
                    }
                }
            });
            Some(Self {
                bind_host,
                port,
                shutdown,
                thread: Some(thread),
            })
        }
    }

    impl Drop for ServingEndpoint {
        fn drop(&mut self) {
            self.shutdown
                .store(true, std::sync::atomic::Ordering::SeqCst);
            // Unblock the parked `accept()` so the thread observes the flag.
            let _ = std::net::TcpStream::connect((self.bind_host, self.port));
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn full_plan_options() -> UninstallOptions {
        UninstallOptions {
            yes: true,
            force_dev_binaries: true,
            ..UninstallOptions::default()
        }
    }

    #[cfg(target_os = "linux")]
    fn plan_warning_containing(plan: &UninstallPlan, needle: &str) -> Option<String> {
        plan.warnings
            .iter()
            .find(|warning| warning.contains(needle))
            .cloned()
    }

    /// A live helper whose identity verifies: the one state in which the plan's
    /// helper line can promise a stop.
    #[cfg(target_os = "linux")]
    fn plant_verified_helper(paths: &AppPaths) -> std::process::Child {
        let helper = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn the helper stand-in");
        let mut state = runtime_state(true, helper.id());
        state.daemon_start_ticks = rocm_core::process_start_ticks(helper.id());
        state.write(paths).expect("write runtime state");
        helper
    }

    #[test]
    fn every_daemon_identity_reading_maps_to_exactly_one_gate_outcome() {
        use rocm_core::IdentityState::{Gone, Indeterminate, Matches, Recycled};
        // `Indeterminate` must abort: folding it into the proceed arm would
        // delete the tooling while a live `rocmd` keeps respawning services.
        assert_eq!(
            daemon_identity_outcome(Gone, false),
            DaemonIdentityOutcome::NothingOfOurs
        );
        assert_eq!(
            daemon_identity_outcome(Recycled, false),
            DaemonIdentityOutcome::NothingOfOurs
        );
        assert_eq!(
            daemon_identity_outcome(Indeterminate, false),
            DaemonIdentityOutcome::Unverifiable
        );
        assert_eq!(
            daemon_identity_outcome(Indeterminate, true),
            DaemonIdentityOutcome::Unverifiable
        );
        assert_eq!(
            daemon_identity_outcome(Matches, true),
            DaemonIdentityOutcome::Unverifiable
        );
        assert_eq!(
            daemon_identity_outcome(Matches, false),
            DaemonIdentityOutcome::Stop
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_per_service_stop_aborts_with_the_service_advice() {
        let (root, paths) = test_paths("uninstall-stop-errs");
        let mut child = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn a live managed server"),
        );
        let pid = child.0.id();
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report = stop_managed_services_with(&paths, |_, _| anyhow::bail!("stop blew up"))
            .expect("the pass itself succeeds");

        assert_eq!(
            report.failed.len(),
            1,
            "the Err must be recorded as a failure"
        );
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheService);
        assert!(report.failed[0].reason.contains("stop blew up"));
        assert!(report.stopped.is_empty());
        let error = uninstall_removal_gate(&report).expect_err("the gate must abort");
        assert!(format!("{error:#}").contains("rocm services stop <id> --yes"));
        child.0.kill().ok();
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn a_stop_result_without_a_status_is_not_a_confirmed_stop() {
        // A missing `status` has to read as "unknown", never as "stopped": the
        // stop result is the only evidence this gate has that the stop happened.
        let (root, paths) = test_paths("uninstall-stop-no-status");
        let child = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn a live managed server"),
        );
        let pid = child.0.id();
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report = stop_managed_services_with(&paths, |_, _| Ok(serde_json::json!({})))
            .expect("the pass itself succeeds");

        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheService);
        assert!(report.failed[0].reason.contains("unknown"), "{report:?}");
        assert!(report.stopped.is_empty(), "{report:?}");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn a_stop_that_returns_ok_but_not_stopped_is_a_failure() {
        let (root, paths) = test_paths("uninstall-stop-ok-not-stopped");
        let child = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn a live managed server"),
        );
        let pid = child.0.id();
        let mut record = managed_record_for_pid(&paths, pid, rocm_core::process_start_ticks(pid));
        record.status = "ready".to_owned();
        record.write().expect("write service record");

        let report =
            stop_managed_services_with(&paths, |_, _| Ok(serde_json::json!({ "status": "ready" })))
                .expect("the pass itself succeeds");

        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheService);
        assert!(report.stopped.is_empty(), "{report:?}");
        assert!(uninstall_removal_gate(&report).is_err());
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_daemon_stop_that_is_not_confirmed_aborts_and_a_confirmed_one_is_recorded() {
        let (root, paths) = test_paths("uninstall-daemon-stop-outcome");
        let child = KillOnDrop(
            crate::test_support::bare_command("sleep")
                .arg("60")
                .spawn()
                .expect("spawn a live daemon stand-in"),
        );
        let pid = child.0.id();
        let mut state = runtime_state(true, pid);
        state.daemon_start_ticks = rocm_core::process_start_ticks(pid);
        assert!(state.daemon_start_ticks.is_some());
        state.write(&paths).expect("write runtime state");

        let mut report = ManagedServiceStopReport::default();
        stop_background_helper_with(&paths, &mut report, |_, _| {
            rocm_core::TerminationOutcome::TimedOut
        });
        assert!(report.stopped.is_empty(), "{report:?}");
        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(report.failed[0].remedy, StopFailureRemedy::StopTheDaemon);
        assert!(uninstall_removal_gate(&report).is_err());

        let mut report = ManagedServiceStopReport::default();
        stop_background_helper_with(&paths, &mut report, |_, _| {
            rocm_core::TerminationOutcome::Unverified
        });
        assert_eq!(report.failed.len(), 1, "{report:?}");
        assert_eq!(
            report.failed[0].remedy,
            StopFailureRemedy::ConfirmTheDaemonPid
        );

        let mut report = ManagedServiceStopReport::default();
        stop_background_helper_with(&paths, &mut report, |_, _| {
            rocm_core::TerminationOutcome::Graceful
        });
        assert!(report.failed.is_empty(), "{report:?}");
        assert!(
            report.helper_stopped && report.stopped.is_empty(),
            "{report:?}"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn two_failures_of_one_class_get_that_classes_advice_once_and_name_both_ids() {
        let failure = |id: &str| FailedManagedServiceStop {
            service_id: id.to_owned(),
            reason: "still ready".to_owned(),
            remedy: StopFailureRemedy::StopTheService,
        };
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![failure("svc-a"), failure("svc-b")],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert_eq!(
            message.matches("rocm services stop <id> --yes").count(),
            1,
            "one class, one piece of advice: {message}"
        );
        assert!(
            message.contains("svc-a") && message.contains("svc-b"),
            "{message}"
        );
        assert!(message.ends_with("No files were removed."), "{message}");
    }

    #[test]
    fn interleaved_failure_classes_print_each_advice_once() {
        let failure = |id: &str, remedy| FailedManagedServiceStop {
            service_id: id.to_owned(),
            reason: "r".to_owned(),
            remedy,
        };
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![
                failure("svc-a", StopFailureRemedy::StopWhatHoldsThePort),
                failure("svc-b", StopFailureRemedy::RemoveTheStoppedRecord),
                failure("svc-c", StopFailureRemedy::StopWhatHoldsThePort),
            ],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert_eq!(
            message.matches("Find what holds that port").count(),
            1,
            "{message}"
        );
    }

    #[test]
    fn each_advice_names_only_the_ids_of_its_own_failure_class() {
        // Advice that names every failed id sends the operator to hunt a port
        // holder for a service whose real problem is a stale record, so the ids
        // are asserted under the sentence that carries them, not just somewhere.
        let failure = |id: &str, remedy| FailedManagedServiceStop {
            service_id: id.to_owned(),
            reason: "r".to_owned(),
            remedy,
        };
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![
                failure("svc-port", StopFailureRemedy::StopWhatHoldsThePort),
                failure("svc-old", StopFailureRemedy::RemoveTheStoppedRecord),
                failure("svc-pid", StopFailureRemedy::ConfirmTheServicePid),
                failure("svc-port-two", StopFailureRemedy::StopWhatHoldsThePort),
            ],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert!(
            message.contains("Every process recorded for svc-port, svc-port-two is gone"),
            "{message}"
        );
        assert!(
            message.contains("if it is, stop it first: svc-old."),
            "{message}"
        );
        assert!(message.contains("it was left alone: svc-pid."), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_live_record_without_start_ticks_is_refused_not_killed() {
        let mut child = crate::test_support::bare_command("sleep")
            .arg("60")
            .spawn()
            .expect("spawn child");
        let child_pid = child.id();
        let (root, paths) = test_paths("tickless-live-record");
        let record = managed_record_for_pid(&paths, child_pid, None);
        fs::create_dir_all(paths.services_dir()).unwrap();
        fs::write(
            paths.services_dir().join("svc-managed-stop.json"),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        let report = stop_managed_services_with(&paths, |_, _| {
            panic!("a tick-less live record must not be stopped")
        })
        .unwrap();
        let alive = child.try_wait().unwrap().is_none();
        child.kill().ok();
        child.wait().ok();
        fs::remove_dir_all(root).ok();
        assert!(alive);
        assert_eq!(report.failed.len(), 1);
        assert_eq!(
            report.failed[0].remedy,
            StopFailureRemedy::ConfirmTheServicePid
        );
        // The advice tells the operator to "check what those pids are", so the
        // refusal has to show them.
        assert!(
            report.failed[0].reason.contains(&child_pid.to_string()),
            "the refusal must name the pid it left alone: {report:?}"
        );
    }

    #[test]
    fn the_tickless_pid_advice_text_names_the_id_and_both_platforms_kill_commands() {
        let report = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![FailedManagedServiceStop {
                service_id: "svc-tickless".to_owned(),
                reason: "r".to_owned(),
                remedy: StopFailureRemedy::ConfirmTheServicePid,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
        assert!(
            message.contains("it was left alone: svc-tickless."),
            "{message}"
        );
        assert!(message.contains("kill <pid>"), "{message}");
        assert!(message.contains("Stop-Process -Id <pid>"), "{message}");
        assert!(!message.contains("services remove"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_vllm_shaped_record_with_a_distinct_engine_pid_carries_engine_ticks() {
        let (root, paths) = test_paths("vllm-engine-ticks");
        let mut record = managed_record_for_pid(&paths, std::process::id(), Some(7));
        record.engine_pid = None;
        fs::create_dir_all(&root).unwrap();
        record.status = "running".to_owned();
        record.engine_state_path = root.join("engine-state.json");
        fs::write(
            &record.engine_state_path,
            serde_json::json!({"status": "running", "pid": 4242, "server_pid": 4242, "start_ticks": 99}).to_string(),
        )
        .unwrap();
        record.refresh_from_engine_state().unwrap();
        fs::remove_dir_all(root).ok();
        assert_eq!(record.engine_pid, Some(4242));
        assert_eq!(record.engine_start_ticks, Some(99));
    }

    #[test]
    fn the_endpoint_sentence_follows_the_failure_class() {
        let sentence = "may still be serving";
        for (remedy, expected) in [
            (StopFailureRemedy::StopTheService, true),
            (StopFailureRemedy::StopWhatHoldsThePort, true),
            (StopFailureRemedy::RemoveTheStoppedRecord, false),
            (StopFailureRemedy::StopTheDaemon, false),
            (StopFailureRemedy::ConfirmTheServicePid, false),
            (StopFailureRemedy::ConfirmTheDaemonPid, false),
            (StopFailureRemedy::RepairTheDaemonState, false),
            (StopFailureRemedy::RepairTheRecord, false),
        ] {
            let report = ManagedServiceStopReport {
                stopped: Vec::new(),
                failed: vec![FailedManagedServiceStop {
                    service_id: "x".to_owned(),
                    reason: "r".to_owned(),
                    remedy,
                }],
                warnings: Vec::new(),
                helper_stopped: false,
                ..ManagedServiceStopReport::default()
            };
            let message = format!("{:#}", uninstall_removal_gate(&report).unwrap_err());
            assert_eq!(
                message.contains(sentence),
                expected,
                "{remedy:?}: {message}"
            );
        }
    }

    #[test]
    fn the_abort_only_claims_endpoints_may_serve_when_a_service_failed() {
        let repair_only = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![FailedManagedServiceStop {
                service_id: "/x/broken.json".to_owned(),
                reason: "service record could not be parsed".to_owned(),
                remedy: StopFailureRemedy::RepairTheRecord,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&repair_only).unwrap_err());
        assert!(!message.contains("may still be serving"), "{message}");

        let service = ManagedServiceStopReport {
            stopped: Vec::new(),
            failed: vec![FailedManagedServiceStop {
                service_id: "svc".to_owned(),
                reason: "still ready".to_owned(),
                remedy: StopFailureRemedy::StopTheService,
            }],
            warnings: Vec::new(),
            helper_stopped: false,
            ..ManagedServiceStopReport::default()
        };
        let message = format!("{:#}", uninstall_removal_gate(&service).unwrap_err());
        assert!(message.contains("may still be serving"), "{message}");
    }

    #[cfg(unix)]
    struct KillOnDrop(std::process::Child);

    #[cfg(unix)]
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}
