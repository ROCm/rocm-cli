// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `rocm comfyui`: the dispatch function `run`, which audits each action, and the
//! types, paths and files that the install, process and runtime code share.
//!
//! `install`, `process`, `runtime_env` and `source_swap` hold the install, the process
//! control, the runtime choice and the reinstall's code swap. This module keeps:
//!
//! - the manifest and the saved run state, both written atomically. The state is read
//!   only through `read_saved_state`, whose `SavedRunState` tells an absent, a saved and
//!   an unparseable state apart, while a failed read is an error.
//! - the check of ComfyUI's default address (`DefaultAddressCheck`) that `status`, the
//!   chat's status answer and `stop` share.
//! - the `status`, `logs` and models-path text.
//! - the GPU check (`probe_comfyui`) and `capture_configured_command`, the one helper
//!   every command this module captures runs through. It stops a command at a deadline
//!   chosen per kind of command and reports one that did not finish as an error. The
//!   `uv` runs of the install do not go through it.

use crate::cli::ComfyuiCommand;
use crate::cli_audit::record_cli_audit_event;
use crate::therock;
use anyhow::{Context, Result, bail};
use process::{comfyui_run_state_cli_label, endpoint_is_reachable, evaluate_running_state};
use rocm_core::{
    AppPaths, CommandCapture, CommandOutcome, RocmCliConfig, format_http_base_url,
    runtime_is_windows, runtime_path_for_windows_child, unix_time_millis,
};
use runtime_env::apply_runtime_environment;
use serde::{Deserialize, Serialize};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::time::{Duration, SystemTime};

mod install;
mod process;
mod runtime_env;
mod source_swap;

pub(crate) use install::install;
use process::StopReport;
pub(crate) use process::{start, stop};

const APP_ID: &str = "comfyui";
const APP_NAME: &str = "ComfyUI";
const COMFYUI_SOURCE_ARCHIVE_URL: &str =
    "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz";
const COMFYUI_SOURCE_ARCHIVE_NAME: &str = "ComfyUI-master.tar.gz";
const COMFYUI_DEFAULT_HOST: &str = "127.0.0.1";
const COMFYUI_DEFAULT_PORT: u16 = 8188;

/// The `status:` value `rocm comfyui status` prints for a ComfyUI answering on
/// the default address with no record of rocm-cli starting it. The chat's
/// tool summary matches the same constant, so the two cannot drift apart.
pub(crate) const RUNNING_OUTSIDE_ROCM_CLI_STATUS: &str = "running outside rocm-cli";

/// The `status:` value `rocm comfyui status` prints when rocm-cli has no
/// record of starting a ComfyUI and nothing answers on the default address.
pub(crate) const NOT_STARTED_BY_ROCM_CLI_STATUS: &str = "not started by rocm-cli";

/// The ComfyUI source archive URL, overridable only in `e2e-test-hooks`
/// builds so a fixture server can exercise the real download path.
#[cfg(feature = "e2e-test-hooks")]
fn comfyui_source_archive_url() -> String {
    std::env::var("ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE")
        .unwrap_or_else(|_| COMFYUI_SOURCE_ARCHIVE_URL.to_owned())
}
#[cfg(not(feature = "e2e-test-hooks"))]
fn comfyui_source_archive_url() -> String {
    COMFYUI_SOURCE_ARCHIVE_URL.to_owned()
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ComfyUiInstallOptions {
    pub runtime_id: Option<String>,
    pub reinstall: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ComfyUiStartOptions {
    pub host: String,
    pub port: u16,
    pub no_open_browser: bool,
}

pub(crate) fn run(command: Option<ComfyuiCommand>) -> Result<()> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    match command.unwrap_or(ComfyuiCommand::Status) {
        ComfyuiCommand::Status => {
            print!("{}", render_status(&paths, &config)?);
            record_cli_audit_event(
                &paths,
                "app",
                "comfyui_status",
                "info",
                "rendered ComfyUI status",
                None,
            );
            Ok(())
        }
        ComfyuiCommand::ModelsPath => {
            print!("{}", render_models_path(&paths)?);
            record_cli_audit_event(
                &paths,
                "app",
                "comfyui_models_path",
                "info",
                "rendered ComfyUI models path",
                None,
            );
            Ok(())
        }
        ComfyuiCommand::Logs { lines } => {
            print!("{}", render_logs(&paths, lines)?);
            record_cli_audit_event(
                &paths,
                "app",
                "comfyui_logs",
                "info",
                "rendered ComfyUI logs",
                None,
            );
            Ok(())
        }
        ComfyuiCommand::Install {
            runtime_id,
            reinstall,
            dry_run,
            yes: _,
        } => {
            match install(
                &paths,
                &config,
                ComfyUiInstallOptions {
                    runtime_id: runtime_id.clone(),
                    reinstall,
                    dry_run,
                },
            ) {
                Ok(text) => {
                    print!("{text}");
                    record_cli_audit_event(
                        &paths,
                        "app",
                        if dry_run {
                            "comfyui_install_dry_run"
                        } else {
                            "comfyui_install"
                        },
                        "info",
                        format!(
                            "ComfyUI install completed runtime={} reinstall={} dry_run={}",
                            runtime_id.as_deref().unwrap_or("<selected>"),
                            reinstall,
                            dry_run
                        ),
                        None,
                    );
                    Ok(())
                }
                Err(error) => {
                    record_cli_audit_event(
                        &paths,
                        "app",
                        if dry_run {
                            "comfyui_install_dry_run"
                        } else {
                            "comfyui_install"
                        },
                        "error",
                        format!(
                            "ComfyUI install failed runtime={} reinstall={} dry_run={}: {error}",
                            runtime_id.as_deref().unwrap_or("<selected>"),
                            reinstall,
                            dry_run
                        ),
                        None,
                    );
                    Err(error)
                }
            }
        }
        ComfyuiCommand::Start {
            host,
            port,
            no_open_browser,
            yes: _,
        } => match start(
            &paths,
            ComfyUiStartOptions {
                host,
                port,
                no_open_browser,
            },
        ) {
            Ok(text) => {
                print!("{text}");
                record_cli_audit_event(
                    &paths,
                    "app",
                    "comfyui_start",
                    "info",
                    "ComfyUI start requested",
                    None,
                );
                Ok(())
            }
            Err(error) => {
                record_cli_audit_event(
                    &paths,
                    "app",
                    "comfyui_start",
                    "error",
                    format!("ComfyUI start failed: {error}"),
                    None,
                );
                Err(error)
            }
        },
        ComfyuiCommand::Stop { yes: _ } => {
            report_stop(&paths, stop(&paths), &mut io::stdout().lock())
        }
    }
}

/// Prints what `stop` reports and records its audit event. A stop that did
/// not reach "stopped" is printed in full and then returned as an error, so
/// the command exits non-zero after saying why.
fn report_stop(
    paths: &AppPaths,
    outcome: Result<StopReport>,
    out: &mut dyn io::Write,
) -> Result<()> {
    let report = match outcome {
        Ok(report) => report,
        Err(error) => {
            record_cli_audit_event(
                paths,
                "app",
                "comfyui_stop",
                "error",
                format!("ComfyUI stop failed: {error}"),
                None,
            );
            return Err(error);
        }
    };
    // The stop has happened whether or not its report reaches the reader (a
    // closed pipe, say), so it is audited first.
    match &report.failure {
        Some(failure) => record_cli_audit_event(
            paths,
            "app",
            "comfyui_stop",
            "error",
            format!("ComfyUI stop did not stop it: {failure}"),
            None,
        ),
        None => record_cli_audit_event(
            paths,
            "app",
            "comfyui_stop",
            "info",
            "ComfyUI stop requested",
            None,
        ),
    }
    out.write_all(report.text.as_bytes())?;
    out.flush()?;
    if let Some(failure) = report.failure {
        bail!("{failure}");
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ComfyUiManifest {
    app_id: String,
    runtime_key: String,
    runtime_id: String,
    runtime_version: String,
    runtime_root: PathBuf,
    python_executable: PathBuf,
    source_url: String,
    source_path: PathBuf,
    requirements_path: PathBuf,
    pip_cache_dir: Option<PathBuf>,
    log_path: PathBuf,
    torch_version: Option<String>,
    torch_cuda_available: bool,
    installed_at_unix_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ComfyUiState {
    app_id: String,
    url: String,
    host: String,
    port: u16,
    pid: u32,
    source_path: PathBuf,
    python_executable: PathBuf,
    log_path: PathBuf,
    started_at_unix_ms: u128,
}

#[derive(Debug, Clone, Deserialize)]
struct ComfyUiProbe {
    torch_version: Option<String>,
    torch_cuda_available: bool,
    device_count: i64,
    devices: Vec<String>,
}

#[derive(Debug, Clone)]
struct SelectedRuntime {
    manifest: therock::InstalledRuntimeManifest,
    python: PathBuf,
}

#[derive(Debug, Clone, Default)]
struct ComfyUiRuntimeEnvironment {
    venv_root: Option<PathBuf>,
    rocm_root: Option<PathBuf>,
    path_entries: Vec<PathBuf>,
    library_entries: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum ComfyUiRunState {
    Running,
    Starting,
    Stopped,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ComfyUiRunReport {
    state: ComfyUiRunState,
    process_running: bool,
    endpoint_reachable: bool,
}

pub(crate) const fn default_host() -> &'static str {
    COMFYUI_DEFAULT_HOST
}

pub(crate) const fn default_port() -> u16 {
    COMFYUI_DEFAULT_PORT
}

/// The facts the chat's ComfyUI status answer is built from, read the way
/// [`render_status`] reads them rather than scraped from its text.
struct StatusSummary {
    installed: bool,
    /// The URL of a ComfyUI that answers, whether or not rocm-cli started it.
    running_url: Option<String>,
    starting: bool,
    /// What `status` and `start` say about a reinstall that stopped part-way.
    interrupted_reinstall: Option<String>,
    /// The note about a saved record of the ComfyUI rocm-cli started that
    /// cannot be parsed; whether that ComfyUI runs is then unknown.
    unreadable_state: Option<String>,
    /// The step that clears that record, worded for what answers on the
    /// default address.
    unreadable_next_step: Option<String>,
}

fn status_summary(
    paths: &AppPaths,
    check_default_address: impl Fn() -> DefaultAddressCheck,
) -> Result<StatusSummary> {
    let manifest = load_manifest(paths)?;
    let interrupted_reinstall = manifest
        .as_ref()
        .filter(|manifest| source_swap::swap_interrupted(&manifest.source_path))
        .map(|manifest| interrupted_reinstall_advice(&manifest.runtime_key));
    let mut unreadable_state = None;
    let mut unreadable_step = None;
    let (running_url, starting) = match read_saved_state(paths)? {
        SavedRunState::Saved(state) => match evaluate_running_state(&state).state {
            ComfyUiRunState::Running => (Some(state.url), false),
            ComfyUiRunState::Starting => (None, true),
            ComfyUiRunState::Stopped => (None, false),
        },
        SavedRunState::Absent => (check_default_address().answering_url(), false),
        SavedRunState::Unreadable(unreadable) => {
            unreadable_state = Some(unreadable.note());
            let answering = check_default_address().answering_url();
            unreadable_step = Some(unreadable_next_step(&unreadable.path, answering.as_deref()));
            (answering, false)
        }
    };
    Ok(StatusSummary {
        installed: manifest.is_some(),
        running_url,
        starting,
        interrupted_reinstall,
        unreadable_state,
        unreadable_next_step: unreadable_step,
    })
}

/// The chat's answer to "what is ComfyUI's status". It advises `start` only
/// when nothing is running or starting, rocm-cli's record of what it started
/// can be parsed, and `start` would not refuse; it passes on the
/// interrupted-reinstall and unreadable-record notes, which name the command
/// to run instead.
pub(crate) fn render_chat_status_answer(paths: &AppPaths) -> Result<String> {
    render_chat_status_answer_with(paths, check_default_address)
}

/// [`render_chat_status_answer`] with the check of ComfyUI's default address
/// passed in, so tests decide what answers there.
fn render_chat_status_answer_with(
    paths: &AppPaths,
    check_default_address: impl Fn() -> DefaultAddressCheck,
) -> Result<String> {
    let summary = status_summary(paths, check_default_address)?;
    let mut output = String::new();
    writeln!(output, "ComfyUI status")?;
    writeln!(output)?;
    if summary.installed {
        writeln!(output, "ComfyUI: installed")?;
    } else {
        writeln!(output, "ComfyUI: not installed yet")?;
    }
    if summary.unreadable_state.is_some() {
        writeln!(output, "Running: unknown")?;
        if let Some(url) = &summary.running_url {
            writeln!(output, "Note: {}.", something_answers_note(url))?;
        }
    } else if let Some(url) = &summary.running_url {
        writeln!(output, "Running: yes")?;
        writeln!(output, "URL: {url}")?;
    } else if summary.starting {
        writeln!(output, "Running: starting")?;
    } else {
        writeln!(output, "Running: no")?;
    }
    if let Some(note) = &summary.interrupted_reinstall {
        writeln!(output, "Note: {note}.")?;
    }
    if let Some(note) = &summary.unreadable_state {
        writeln!(output, "Note: {note}.")?;
        if let Some(step) = &summary.unreadable_next_step {
            writeln!(output, "Next step: {step}.")?;
        }
    }
    if !summary.installed {
        writeln!(
            output,
            "To install it, ask `can you setup ComfyUI for me` or run `rocm comfyui install`."
        )?;
    } else if summary.running_url.is_none()
        && !summary.starting
        && summary.interrupted_reinstall.is_none()
        && summary.unreadable_state.is_none()
    {
        writeln!(
            output,
            "To open it, ask `can you start ComfyUI` or run `rocm comfyui start`."
        )?;
    }
    writeln!(output)?;
    writeln!(output, "Nothing was changed.")?;
    Ok(output)
}

pub(crate) fn render_status(paths: &AppPaths, config: &RocmCliConfig) -> Result<String> {
    render_status_with(paths, config, check_default_address)
}

/// [`render_status`] with the check of ComfyUI's default address passed in,
/// so tests decide what answers there.
fn render_status_with(
    paths: &AppPaths,
    config: &RocmCliConfig,
    check_default_address: impl Fn() -> DefaultAddressCheck,
) -> Result<String> {
    let mut output = String::new();
    writeln!(output, "{APP_NAME}")?;
    writeln!(output)?;

    let mut interrupted = false;
    if let Some(manifest) = load_manifest(paths)? {
        writeln!(output, "  installed: yes")?;
        writeln!(
            output,
            "  ROCm runtime: {}",
            therock::runtime_version_display(&manifest.runtime_version)
        )?;
        writeln!(output, "  folder: {}", manifest.source_path.display())?;
        writeln!(
            output,
            "  models path: {}",
            models_folder_for_manifest(&manifest).display()
        )?;
        writeln!(
            output,
            "  AMD GPU check: {}",
            if manifest.torch_cuda_available {
                "ready"
            } else {
                "failed"
            }
        )?;
        if source_swap::swap_interrupted(&manifest.source_path) {
            interrupted = true;
            writeln!(
                output,
                "  note: {}",
                interrupted_reinstall_advice(&manifest.runtime_key)
            )?;
        }
    } else {
        writeln!(output, "  installed: no")?;
        writeln!(output, "  next step: rocm comfyui install")?;
    }

    writeln!(output)?;
    writeln!(output, "Running")?;
    match read_saved_state(paths)? {
        SavedRunState::Saved(state) => {
            let run_report = evaluate_running_state(&state);
            writeln!(
                output,
                "  status: {}",
                comfyui_run_state_cli_label(run_report.state)
            )?;
            writeln!(output, "  url: {}", state.url)?;
            match run_report.state {
                ComfyUiRunState::Running => {}
                ComfyUiRunState::Starting => {
                    writeln!(output, "  note: starting")?;
                }
                // `start` refuses an interrupted reinstall; the note above
                // names the command to run first.
                ComfyUiRunState::Stopped if !interrupted => {
                    writeln!(output, "  next step: rocm comfyui start")?;
                }
                ComfyUiRunState::Stopped => {}
            }
        }
        SavedRunState::Unreadable(unreadable) => {
            writeln!(output, "  status: unknown")?;
            writeln!(output, "  note: {}", unreadable.note())?;
            let answering = check_default_address().answering_url();
            if let Some(url) = &answering {
                writeln!(output, "  url: {url}")?;
                writeln!(output, "  note: {}", something_answers_note(url))?;
            }
            writeln!(
                output,
                "  next step: {}",
                unreadable_next_step(&unreadable.path, answering.as_deref())
            )?;
        }
        SavedRunState::Absent => {
            if let Some(url) = check_default_address().answering_url() {
                writeln!(output, "  status: {RUNNING_OUTSIDE_ROCM_CLI_STATUS}")?;
                writeln!(output, "  url: {url}")?;
                writeln!(
                    output,
                    "  note: ROCm CLI did not start this ComfyUI process"
                )?;
            } else {
                writeln!(output, "  status: {NOT_STARTED_BY_ROCM_CLI_STATUS}")?;
            }
        }
    }

    let runtimes = therock::load_runtime_manifests(paths)?;
    if runtimes.is_empty() {
        writeln!(output)?;
        writeln!(output, "ROCm")?;
        writeln!(
            output,
            "  Install ROCm first: run `rocm` and pick \"Set up this system\"."
        )?;
    } else if let Some(active) = config.active_runtime_key.as_deref() {
        writeln!(output)?;
        writeln!(output, "Default ROCm runtime")?;
        writeln!(output, "  {active}")?;
    }

    Ok(output)
}

pub(crate) fn render_logs(paths: &AppPaths, line_limit: usize) -> Result<String> {
    render_logs_with_options(paths, line_limit, true)
}

pub(crate) fn models_folder(paths: &AppPaths) -> Result<Option<PathBuf>> {
    Ok(load_manifest(paths)?.map(|manifest| models_folder_for_manifest(&manifest)))
}

pub(crate) fn render_models_path(paths: &AppPaths) -> Result<String> {
    let Some(path) = models_folder(paths)? else {
        bail!("ComfyUI is not installed yet. Run `rocm comfyui install` first.");
    };
    Ok(format!("{}\n", path.display()))
}

/// What answers on ComfyUI's default address, the one address `status`, the
/// chat's status answer and `stop` check for a ComfyUI rocm-cli has no
/// readable record of. A bare TCP connect, so anything listening there counts.
#[derive(Debug, Clone, Eq, PartialEq)]
struct DefaultAddressCheck {
    url: String,
    answers: bool,
}

impl DefaultAddressCheck {
    fn answering_url(self) -> Option<String> {
        self.answers.then_some(self.url)
    }
}

fn check_default_address() -> DefaultAddressCheck {
    check_default_address_on(default_address_port())
}

/// The real check, on `port` of ComfyUI's default host.
fn check_default_address_on(port: u16) -> DefaultAddressCheck {
    DefaultAddressCheck {
        url: format_http_base_url(COMFYUI_DEFAULT_HOST, port),
        answers: endpoint_is_reachable(COMFYUI_DEFAULT_HOST, port),
    }
}

#[cfg(any(test, feature = "e2e-test-hooks"))]
const DEFAULT_ADDRESS_PORT_OVERRIDE: &str = "ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE";

/// The port an override value names: the default when it is unset, an error
/// when it is set to anything that is not a port (empty, garbage, or not
/// Unicode).
#[cfg(any(test, feature = "e2e-test-hooks"))]
fn parse_default_address_port_override(
    value: Option<&std::ffi::OsStr>,
) -> std::result::Result<u16, String> {
    let Some(value) = value else {
        return Ok(COMFYUI_DEFAULT_PORT);
    };
    let text = value.to_str().ok_or_else(|| {
        format!(
            "{DEFAULT_ADDRESS_PORT_OVERRIDE}={} is not a port: not Unicode",
            value.display()
        )
    })?;
    text.parse()
        .map_err(|error| format!("{DEFAULT_ADDRESS_PORT_OVERRIDE}={text:?} is not a port: {error}"))
}

/// The port of that default address, overridable only in `e2e-test-hooks`
/// builds so a scenario decides whether anything answers there. A value that
/// is set but is not a port is a broken fixture, so it panics rather than
/// probing the host's real ComfyUI port.
#[cfg(feature = "e2e-test-hooks")]
fn default_address_port() -> u16 {
    parse_default_address_port_override(std::env::var_os(DEFAULT_ADDRESS_PORT_OVERRIDE).as_deref())
        .unwrap_or_else(|error| panic!("{error}"))
}
#[cfg(not(feature = "e2e-test-hooks"))]
const fn default_address_port() -> u16 {
    COMFYUI_DEFAULT_PORT
}

fn render_logs_with_options(
    paths: &AppPaths,
    line_limit: usize,
    show_file_locations: bool,
) -> Result<String> {
    let limit = line_limit.clamp(1, 400);
    let logs = recent_log_paths(paths)?;
    let mut output = String::new();
    writeln!(output, "{APP_NAME} logs")?;
    writeln!(output)?;
    if logs.is_empty() {
        writeln!(output, "No ComfyUI logs yet.")?;
        writeln!(output)?;
        writeln!(output, "Start with: rocm comfyui install")?;
        return Ok(output);
    }

    for (index, path) in logs.iter().take(4).enumerate() {
        if index > 0 {
            writeln!(output)?;
        }
        writeln!(output, "{}", comfyui_log_title(path))?;
        if show_file_locations {
            writeln!(output, "  saved file: {}", path.display())?;
        }
        let tail = read_log_tail(path, limit)
            .with_context(|| format!("failed to read {}", path.display()))?;
        if tail.newest_line_exceeds_the_read_bound() {
            // The file has content; saying it is empty would be false.
            writeln!(
                output,
                "  No output shown: {}.",
                rocm_core::newest_line_exceeds_bound_notice()
            )?;
        } else if tail.lines.is_empty() {
            writeln!(output, "  The saved log is empty.")?;
        } else {
            writeln!(output, "  latest output:")?;
            for line in tail.lines {
                writeln!(output, "    {line}")?;
            }
        }
    }
    Ok(output)
}

/// What `start` and `status` say about a reinstall that stopped part-way. The
/// command names the runtime the install belongs to, so it finishes that
/// install rather than one in whichever runtime is the default now; an install
/// started there finds the swap's marker and completes it.
fn interrupted_reinstall_advice(runtime_key: &str) -> String {
    format!(
        "a reinstall was interrupted; run `{}` to finish it",
        finishing_install_command(runtime_key)
    )
}

/// What a failure after the swap says: the new code is in place, what it
/// changed (`changes`, already rendered with its leading space, or empty), and
/// the install that finishes it.
fn unfinished_install_advice(changes: &str, runtime_key: &str) -> String {
    format!(
        "the new ComfyUI code is in place{changes}, but the install did not finish; once the \
         cause below is fixed, run `{}` to finish it",
        finishing_install_command(runtime_key)
    )
}

/// The `rocm comfyui install` line both pieces of advice above tell the user
/// to run. The key is quoted like every other value in a line the CLI offers
/// to be copied (see [`crate::shell_quote`]), so the line names exactly the
/// argv that finishes the install.
fn finishing_install_command(runtime_key: &str) -> String {
    format!(
        "rocm comfyui install --runtime-id {}",
        crate::shell_quote::shell_quote(runtime_key)
    )
}

fn app_root(paths: &AppPaths) -> PathBuf {
    paths.data_dir.join("apps").join(APP_ID)
}

#[cfg(test)]
fn source_path(paths: &AppPaths) -> PathBuf {
    source_path_from_app_root(&app_root(paths))
}

fn runtime_app_root(runtime: &therock::InstalledRuntimeManifest) -> PathBuf {
    runtime.install_root.join("apps").join(APP_ID)
}

fn source_path_from_app_root(app_root: &Path) -> PathBuf {
    app_root.join("source")
}

fn models_folder_for_source(source_path: &Path) -> PathBuf {
    source_path.join("models")
}

fn models_folder_for_manifest(manifest: &ComfyUiManifest) -> PathBuf {
    models_folder_for_source(&manifest.source_path)
}

fn manifest_path(paths: &AppPaths) -> PathBuf {
    app_root(paths).join("manifests").join("current.json")
}

fn state_path(paths: &AppPaths) -> PathBuf {
    app_root(paths).join("state").join("running.json")
}

fn install_log_path_from_app_root(app_root: &Path) -> PathBuf {
    app_root
        .join("logs")
        .join(format!("install-{}.log", unix_time_millis()))
}

fn start_log_path_for_manifest(manifest: &ComfyUiManifest) -> PathBuf {
    start_logs_folder_for_manifest(manifest).join(format!("start-{}.log", unix_time_millis()))
}

/// Where `start` and `install` write their logs for this install: beside its
/// `source` folder, which is under the runtime it was installed into.
fn start_logs_folder_for_manifest(manifest: &ComfyUiManifest) -> PathBuf {
    manifest
        .source_path
        .parent()
        .map_or_else(
            || manifest.runtime_root.join("apps").join(APP_ID),
            Path::to_path_buf,
        )
        .join("logs")
}

fn recent_log_paths(paths: &AppPaths) -> Result<Vec<PathBuf>> {
    let mut paths_seen = Vec::<PathBuf>::new();
    let mut logs_folders = vec![app_root(paths).join("logs")];
    if let Some(manifest) = load_manifest(paths)? {
        let start_logs = start_logs_folder_for_manifest(&manifest);
        if !logs_folders.contains(&start_logs) {
            logs_folders.push(start_logs);
        }
        push_log_path(&mut paths_seen, manifest.log_path);
    }
    // A record that cannot be parsed names no log; the start logs are still
    // found by scanning the `logs` folder beside the install's `source`
    // folder under the runtime, where `start` and `install` write. The
    // `apps/comfyui/logs` folder under the data dir is scanned too. One that
    // cannot be read at all (a directory at its path, say) is an error, as it
    // is for `status` and `stop`.
    if let SavedRunState::Saved(state) = read_saved_state(paths)? {
        push_log_path(&mut paths_seen, state.log_path);
    }
    for logs_root in &logs_folders {
        if logs_root.is_dir() {
            for entry in fs::read_dir(logs_root)
                .with_context(|| format!("failed to read {}", logs_root.display()))?
            {
                let path = entry?.path();
                push_log_path(&mut paths_seen, path);
            }
        }
    }
    paths_seen.retain(|path| path.is_file());
    paths_seen.sort_by(|left, right| {
        log_modified_time(right)
            .cmp(&log_modified_time(left))
            .then_with(|| right.cmp(left))
    });
    Ok(paths_seen)
}

fn push_log_path(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.iter().any(|seen| seen == &path) {
        paths.push(path);
    }
}

fn log_modified_time(path: &Path) -> SystemTime {
    path.metadata()
        .and_then(|metadata| metadata.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn comfyui_log_title(path: &Path) -> &'static str {
    let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
        return "Saved log";
    };
    if name.starts_with("install-") {
        "Install log"
    } else if name.starts_with("start-") {
        "Run log"
    } else {
        "Saved log"
    }
}

/// The last `limit` lines of a saved log, read through the shared bounded tail
/// routine. A ComfyUI log may have been redirected by a Windows shell as
/// UTF-16 and carries the colour codes of the Python process, so it is
/// decoded the console way: UTF-16 detected, ANSI sequences stripped.
fn read_log_tail(path: &Path, limit: usize) -> Result<rocm_core::LogTail> {
    rocm_core::tail_log_decoded(
        path,
        limit,
        rocm_core::LOG_VIEW_MAX_TAIL_READ,
        rocm_core::LogDecode::CONSOLE,
    )
}

fn load_manifest(paths: &AppPaths) -> Result<Option<ComfyUiManifest>> {
    let path = manifest_path(paths);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map(Some)
        .with_context(|| format!("failed to parse {}", path.display()))
}

/// Reuse whatever URL the manifest already on disk recorded, rather than the
/// current `comfyui_source_archive_url()` — that folder was produced by
/// *some* prior install, which may have run under a different
/// source-archive override than this one. Falls back to the current URL if
/// there's no prior manifest that can be read (e.g. it was deleted out from
/// under an otherwise-intact source folder, or is unreadable/unparseable) —
/// this path must not abort on a broken manifest, since it's otherwise the
/// one command that recovers from one.
fn reused_source_url(paths: &AppPaths) -> String {
    load_manifest(paths)
        .ok()
        .flatten()
        .map_or_else(comfyui_source_archive_url, |manifest| manifest.source_url)
}

fn save_manifest(paths: &AppPaths, manifest: &ComfyUiManifest) -> Result<()> {
    let path = manifest_path(paths);
    let bytes =
        serde_json::to_vec_pretty(manifest).context("failed to serialize ComfyUI manifest")?;
    rocm_core::atomic_write::write_file_atomically(&path, &bytes)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// What rocm-cli's saved record of the ComfyUI it started holds. `start`
/// writes it; `stop` removes a record it can parse and moves one it cannot
/// aside (see [`unreadable_state_aside_path`]). Every reader goes through
/// [`read_saved_state`], so an unreadable record reads the same everywhere.
#[derive(Debug)]
enum SavedRunState {
    /// No record: rocm-cli has not started a ComfyUI, or `stop` cleared it.
    Absent,
    Saved(ComfyUiState),
    /// A record is there but cannot be parsed, so which process rocm-cli
    /// started is unknown.
    Unreadable(UnreadableRunState),
}

#[derive(Debug)]
struct UnreadableRunState {
    path: PathBuf,
    cause: String,
}

impl UnreadableRunState {
    /// The one wording of an unreadable record: `status`, the chat's status
    /// answer, `stop` and a reinstall's warning all print this.
    fn note(&self) -> String {
        format!(
            "rocm-cli's record of the ComfyUI it started cannot be parsed ({}: {}), so whether \
             that ComfyUI is running is unknown",
            self.path.display(),
            self.cause
        )
    }
}

/// What a check of the default address found, worded once for `status`, the
/// chat's status answer and `stop`.
fn something_answers_note(url: &str) -> String {
    format!(
        "something answers at {url}, the only address rocm-cli checked; it cannot tell whether \
         that is the ComfyUI it started"
    )
}

/// What `status` and the chat's status answer advise over an unreadable
/// record, given what answers on the default address; `stop` refuses with the
/// second form. `process`'s `stop_sets_an_unreadable_record_aside_and_stops_no_process`
/// and `stop_over_an_unreadable_record_keeps_it_while_something_answers` prove
/// both.
fn unreadable_next_step(record: &Path, answering: Option<&str>) -> String {
    match answering {
        None => "run `rocm comfyui stop`, which moves the unreadable record aside and stops no \
                 process"
            .to_owned(),
        Some(url) => format!(
            "stop what answers at {url} yourself, then run `rocm comfyui stop` again; if what \
             answers there is not the ComfyUI rocm-cli started, move {} aside yourself instead",
            record.display()
        ),
    }
}

/// Where `stop` moves an unreadable record, replacing one moved there before.
fn unreadable_state_aside_path(paths: &AppPaths) -> PathBuf {
    state_path(paths).with_file_name("running.json.unreadable")
}

/// Reads the record. Only a record that cannot be parsed (an empty or cut-off
/// file, say) is [`SavedRunState::Unreadable`]; a read that fails for another
/// reason (permission denied, a sharing violation) is an error, because the
/// record may be intact.
///
/// There is no existence check first: a missing record is the read's own
/// `NotFound`, so a directory at the path, a dangling link or a `state`
/// folder that cannot be listed are errors rather than "no record".
fn read_saved_state(paths: &AppPaths) -> Result<SavedRunState> {
    let path = state_path(paths);
    let read = fs::read(&path).map_err(|error| {
        // A link whose target is gone reads as `NotFound`, but a record was
        // put there; it is not "no record".
        if error.kind() == io::ErrorKind::NotFound && fs::symlink_metadata(&path).is_ok() {
            io::Error::other(format!("{error} (it is a link whose target is missing)"))
        } else {
            error
        }
    });
    classify_saved_state(path, read)
}

fn classify_saved_state(path: PathBuf, read: io::Result<Vec<u8>>) -> Result<SavedRunState> {
    let bytes = match read {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(SavedRunState::Absent);
        }
        Err(error) => {
            return Err(error).with_context(|| format!("failed to read {}", path.display()));
        }
    };
    Ok(match serde_json::from_slice(&bytes) {
        Ok(state) => SavedRunState::Saved(state),
        Err(error) => SavedRunState::Unreadable(UnreadableRunState {
            path,
            cause: error.to_string(),
        }),
    })
}

/// Writes the record through a temporary file renamed over it, so a write
/// that is cut short leaves the previous record or none, never a truncated
/// one.
fn save_state(paths: &AppPaths, state: &ComfyUiState) -> Result<()> {
    let path = state_path(paths);
    let bytes = serde_json::to_vec_pretty(state).context("failed to serialize ComfyUI state")?;
    rocm_core::atomic_write::write_file_atomically(&path, &bytes)
        .with_context(|| format!("failed to write {}", path.display()))
}

/// How long the AMD GPU check may run: it starts the runtime's Python, imports
/// PyTorch and lists the AMD GPUs. The torch probe of `rocm examine` allows 20 s
/// (`examine/framework.rs`) and the end-to-end lanes allow a managed runtime's
/// interpreter two minutes for a cold import (`E2E_PROBE_TIMEOUT_SECS`); five
/// minutes is more than twice that, because a timeout on a slow but healthy
/// first import would stop a working ComfyUI from starting.
const GPU_CHECK_TIMEOUT: Duration = Duration::from_mins(5);

/// How long the read of the runtime's torch versions may run: a metadata read
/// with no native import, so a minute is generous.
const TORCH_STACK_PROBE_TIMEOUT: Duration = Duration::from_mins(1);

/// How long the Windows launcher may run: it starts PowerShell, which starts
/// ComfyUI hidden and writes its process id.
const LAUNCHER_TIMEOUT: Duration = Duration::from_mins(1);

/// How long one `tasklist` listing may run, asked once per read of the state.
const PROCESS_LISTING_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(any(test, feature = "e2e-test-hooks"))]
const GPU_CHECK_TIMEOUT_OVERRIDE: &str = "ROCM_CLI_COMFYUI_GPU_CHECK_TIMEOUT_SECS_OVERRIDE";

/// The deadline an override value names, in whole seconds: [`GPU_CHECK_TIMEOUT`]
/// when it is unset, an error when it is set to anything but a number of seconds
/// of at least one (empty, garbage, zero, or not Unicode).
#[cfg(any(test, feature = "e2e-test-hooks"))]
fn parse_gpu_check_timeout_override(
    value: Option<&std::ffi::OsStr>,
) -> std::result::Result<Duration, String> {
    let Some(value) = value else {
        return Ok(GPU_CHECK_TIMEOUT);
    };
    let text = value.to_str().ok_or_else(|| {
        format!(
            "{GPU_CHECK_TIMEOUT_OVERRIDE}={} is not a number of seconds: not Unicode",
            value.display()
        )
    })?;
    match text.parse::<u64>() {
        Ok(seconds) if seconds >= 1 => Ok(Duration::from_secs(seconds)),
        _ => Err(format!(
            "{GPU_CHECK_TIMEOUT_OVERRIDE}={text:?} is not a number of seconds of at least 1"
        )),
    }
}

/// The deadline of the AMD GPU check, overridable only in `e2e-test-hooks`
/// builds so a scenario need not wait minutes for a check that never returns. A
/// value that is set but is not a number of seconds is a broken fixture, so it
/// panics rather than running with the real deadline.
#[cfg(feature = "e2e-test-hooks")]
fn gpu_check_timeout() -> Duration {
    parse_gpu_check_timeout_override(std::env::var_os(GPU_CHECK_TIMEOUT_OVERRIDE).as_deref())
        .unwrap_or_else(|error| panic!("{error}"))
}
#[cfg(not(feature = "e2e-test-hooks"))]
const fn gpu_check_timeout() -> Duration {
    GPU_CHECK_TIMEOUT
}

/// A command that was still running at its deadline and was stopped.
#[derive(Debug)]
struct CommandTimedOut {
    label: String,
    timeout: Duration,
}

impl std::fmt::Display for CommandTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: did not finish within {} seconds and was stopped",
            self.label,
            self.timeout.as_secs()
        )
    }
}

impl std::error::Error for CommandTimedOut {}

/// What the user is told when the AMD GPU check does not finish. The deadline in
/// it is the one the check ran with. It never says a CPU was used, and the
/// command it names is the one that shows whether the GPU is detected.
fn gpu_check_timed_out(python: &Path, timeout: Duration) -> String {
    format!(
        "ComfyUI's AMD GPU check did not finish within {} seconds and was stopped. It runs {} to \
         import PyTorch and list the AMD GPUs. No CPU mode was used. Run `rocm examine` to see \
         whether the AMD GPU is detected, then run this command again.",
        timeout.as_secs(),
        python.display()
    )
}

fn probe_comfyui(
    python: &Path,
    source_path: &Path,
    runtime_env: Option<&ComfyUiRuntimeEnvironment>,
) -> Result<ComfyUiProbe> {
    probe_comfyui_within(python, source_path, runtime_env, gpu_check_timeout())
}

/// [`probe_comfyui`] with the deadline passed in, so tests choose it. A check
/// that does not finish by then is an error, never a probe that reports no GPU.
fn probe_comfyui_within(
    python: &Path,
    source_path: &Path,
    runtime_env: Option<&ComfyUiRuntimeEnvironment>,
    timeout: Duration,
) -> Result<ComfyUiProbe> {
    let probe_dir = create_temp_dir_under(source_path, "probe")?;
    let probe_path = probe_dir.join("probe.py");
    let result_path = probe_dir.join("result.json");
    let source_literal = serde_json::to_string(&child_path_string(source_path))?;
    let script = format!(
        r#"
import json, sys
sys.path.insert(0, {source_literal})
import torch
result = {{
    "torch_version": getattr(torch, "__version__", None),
    "torch_cuda_available": bool(torch.cuda.is_available()),
    "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
}}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(result, handle)
"#
    );
    fs::write(&probe_path, script)
        .with_context(|| format!("failed to write {}", probe_path.display()))?;
    let mut command = Command::new(python);
    command
        .arg(child_path_string(&probe_path))
        .arg(child_path_string(&result_path));
    if let Some(runtime_env) = runtime_env {
        apply_runtime_environment(&mut command, runtime_env)?;
    }
    let output = match capture_configured_command(
        command,
        &format!("run ComfyUI GPU check with {}", python.display()),
        timeout,
    ) {
        Ok(output) => output,
        Err(error) => {
            let _ = fs::remove_dir_all(&probe_dir);
            return Err(match error.downcast_ref::<CommandTimedOut>() {
                Some(timed_out) => anyhow::anyhow!(gpu_check_timed_out(python, timed_out.timeout)),
                None => error,
            });
        }
    };
    let result_text = fs::read_to_string(&result_path).unwrap_or_default();
    let parsed_result = serde_json::from_str::<ComfyUiProbe>(result_text.trim());
    if !output.status.success() {
        if let Ok(probe) = parsed_result {
            let _ = fs::remove_dir_all(&probe_dir);
            return Ok(probe);
        }
        let _ = fs::remove_dir_all(&probe_dir);
        bail!(
            "ComfyUI GPU check failed with status {}.\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout).trim(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let probe = match parsed_result {
        Ok(probe) => probe,
        Err(error) => {
            let _ = fs::remove_dir_all(&probe_dir);
            return Err(error).context("failed to parse ComfyUI GPU check output");
        }
    };
    let _ = fs::remove_dir_all(&probe_dir);
    Ok(probe)
}

struct CapturedCommandOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Runs `command` to the end with both streams captured, stopping it at
/// `timeout`. Every command this module captures the output of goes through here,
/// so the deadline is one change in one place: a command still running at it is an
/// error ([`CommandTimedOut`]), never an output that reads like success. The `uv`
/// runs of the install, which stream to the install log, the detached start of the
/// ComfyUI process on Linux and the `kill` and `taskkill` calls that end it do not.
///
/// The shared executor stops the child it started and nothing else: a process
/// that child had started in turn is not ended. A `tasklist` listing and the GPU
/// check start none; on Windows a virtual environment's `python.exe` can be a
/// launcher that runs the real interpreter as a child, which a timeout would not
/// reach.
///
/// A command that exited keeps what it wrote, but the capture's `detail` on that
/// branch, which says a descendant was still writing when the executor's drain
/// grace ended, is not surfaced here: the same gap `run_with_timeout` has, listed
/// in `docs/host-probing.md` as "Late descendant output". The GPU check is not
/// affected, since `probe_comfyui_within` reads its answer from a result file
/// rather than from this output.
fn capture_configured_command(
    command: Command,
    context_label: &str,
    timeout: Duration,
) -> Result<CapturedCommandOutput> {
    let capture = rocm_core::process::run_bounded(command, timeout, context_label);
    captured_output_of(capture, context_label, timeout)
}

/// What a finished [`CommandCapture`] means for the caller: the output of a
/// command that ran to its end, or an error that says which way it did not.
/// Split from [`capture_configured_command`] so a test can hand it any outcome.
fn captured_output_of(
    capture: CommandCapture,
    context_label: &str,
    timeout: Duration,
) -> Result<CapturedCommandOutput> {
    match capture.outcome {
        CommandOutcome::TimedOut => Err(CommandTimedOut {
            label: context_label.to_owned(),
            timeout,
        }
        .into()),
        CommandOutcome::NotFound | CommandOutcome::SpawnFailed(_) => {
            Err(anyhow::anyhow!(capture.detail.unwrap_or_default())
                .context(format!("{context_label}: failed to start command")))
        }
        // The command did start: the executor could not poll or reap it.
        CommandOutcome::WaitFailed => Err(anyhow::anyhow!(capture.detail.unwrap_or_default())
            .context(format!("{context_label}: could not wait for the command"))),
        CommandOutcome::Exited(_) | CommandOutcome::Signaled(_) => {
            let status = capture
                .status
                .with_context(|| format!("{context_label}: the command left no exit status"))?;
            Ok(CapturedCommandOutput {
                status,
                stdout: capture.stdout_raw,
                stderr: capture.stderr_raw,
            })
        }
    }
}

fn create_temp_dir_under(root: &Path, label: &str) -> Result<PathBuf> {
    fs::create_dir_all(root).with_context(|| format!("failed to create {}", root.display()))?;
    for attempt in 0..1000 {
        let path = root.join(format!(
            "rocm-comfyui-{label}-{}-{}-{attempt}",
            std::process::id(),
            unix_time_millis()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(error).with_context(|| format!("failed to create {}", path.display()));
            }
        }
    }
    bail!("failed to allocate a temporary command capture directory")
}

/// Quotes `value` for log text only, using Rust's own `{value:?}`
/// Debug-format escaping; the real args passed to `Command::args` alongside
/// this are unquoted. Deliberately kept separate from `rocm_core::quoting`
/// (ROCMAI-727); see that module's doc comment for why.
fn quote_log_arg(value: &str) -> String {
    if value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || "-_./:=\\".contains(ch))
    {
        value.to_owned()
    } else {
        format!("{value:?}")
    }
}

fn child_path_string(path: &Path) -> String {
    if runtime_is_windows() {
        runtime_path_for_windows_child(path)
    } else {
        path.display().to_string()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::process::ensure_source_is_startable;
    use super::*;
    #[cfg(unix)]
    use crate::chat;
    use rocm_core::{runtime_python_executable_in_env, runtime_rocm_library_filename};
    use std::net::TcpListener;
    use std::process::Stdio;

    pub(super) fn unused_local_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    #[test]
    fn status_without_install_is_plain() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-status");
        let config = RocmCliConfig::default();
        let rendered = render_status(&paths, &config)?;
        assert!(rendered.contains("installed: no"));
        assert!(rendered.contains("next step: rocm comfyui install"));
        Ok(())
    }

    #[test]
    fn status_labels_managed_rocm_as_runtime_not_install() -> Result<()> {
        // `render_status` shares the ROCm noun with `select_runtime`'s errors.
        // With a ComfyUI install and an active runtime present it must render
        // "ROCm runtime:" and "Default ROCm runtime", never the stale
        // "ROCm install" labels the rename left behind.
        let (_root, paths) = test_paths("comfyui-status-runtime-label");
        let runtime = ready_runtime_manifest(&paths, "release-wheel-gfx94x-dcgpu-7-13-0")?;
        write_runtime_manifest(&paths, &runtime)?;
        // Built from `runtime_app_root`, the same helper `install()` uses, rather
        // than the test-only `source_path(&paths)` (which hangs off a different,
        // data-dir-rooted `app_root`): this way the planted manifest's
        // `source_path` is the layout a real install actually produces, so this
        // test can show status's `folder:` line agrees with install's.
        let managed_source_path = source_path_from_app_root(&runtime_app_root(&runtime));
        save_manifest(
            &paths,
            &ComfyUiManifest {
                app_id: APP_ID.to_owned(),
                runtime_key: runtime.runtime_key.clone(),
                runtime_id: runtime.runtime_id.clone(),
                runtime_version: runtime.version.clone(),
                runtime_root: runtime.install_root.clone(),
                python_executable: paths.data_dir.join("runtimes").join("python.exe"),
                source_url: comfyui_source_archive_url(),
                source_path: managed_source_path.clone(),
                requirements_path: managed_source_path.join("requirements.txt"),
                pip_cache_dir: None,
                log_path: app_root(&paths).join("logs").join("install-100.log"),
                torch_version: Some("2.10.0".to_owned()),
                torch_cuda_available: true,
                installed_at_unix_ms: 100,
            },
        )?;
        let config = RocmCliConfig {
            active_runtime_key: Some(runtime.runtime_key),
            ..Default::default()
        };

        let rendered = render_status(&paths, &config)?;

        assert!(
            rendered.contains("ROCm runtime:"),
            "status should label the managed ROCm as `ROCm runtime:`, got: {rendered}"
        );
        assert!(
            rendered.contains("Default ROCm runtime"),
            "status should title the active default `Default ROCm runtime`, got: {rendered}"
        );
        assert!(
            !rendered.contains("ROCm install"),
            "status must not reintroduce the `ROCm install` label, got: {rendered}"
        );
        assert!(
            rendered.contains(&format!("  folder: {}\n", managed_source_path.display())),
            "status `folder:` should report the ComfyUI source checkout, not the runtime root, got: {rendered}"
        );
        assert!(
            !rendered.contains(&format!("  folder: {}\n", runtime.install_root.display())),
            "status `folder:` must not report the bare runtime root, got: {rendered}"
        );
        Ok(())
    }

    fn test_manifest_with_source_url(paths: &AppPaths, source_url: &str) -> ComfyUiManifest {
        ComfyUiManifest {
            app_id: APP_ID.to_owned(),
            runtime_key: "test-runtime".to_owned(),
            runtime_id: "test-runtime-id".to_owned(),
            runtime_version: "1.0.0".to_owned(),
            runtime_root: paths.data_dir.join("runtimes").join("test-runtime"),
            python_executable: paths.data_dir.join("runtimes").join("python.exe"),
            source_url: source_url.to_owned(),
            source_path: source_path(paths),
            requirements_path: source_path(paths).join("requirements.txt"),
            pip_cache_dir: None,
            log_path: app_root(paths).join("logs").join("install-100.log"),
            torch_version: None,
            torch_cuda_available: false,
            installed_at_unix_ms: 100,
        }
    }

    #[test]
    fn reused_source_url_falls_back_to_current_url_when_no_manifest_on_disk() {
        let (_root, paths) = test_paths("comfyui-reused-url-no-manifest");

        let url = reused_source_url(&paths);

        assert_eq!(url, comfyui_source_archive_url());
    }

    #[test]
    fn reused_source_url_returns_recorded_url_from_valid_manifest() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-reused-url-valid-manifest");
        let recorded_url = "https://example.invalid/prior-comfyui-source.tar.gz";
        save_manifest(&paths, &test_manifest_with_source_url(&paths, recorded_url))?;

        let url = reused_source_url(&paths);

        assert_eq!(url, recorded_url);
        Ok(())
    }

    #[test]
    fn reused_source_url_falls_back_to_current_url_on_unparseable_manifest() -> Result<()> {
        // Mutation-sensitive: fails the instant `reused_source_url` reverts
        // from `.ok().flatten()` to propagating `load_manifest`'s error,
        // which is the exact regression this PR shipped and then fixed.
        let (_root, paths) = test_paths("comfyui-reused-url-corrupt-manifest");
        let path = manifest_path(&paths);
        fs::create_dir_all(path.parent().expect("manifest path has a parent"))?;
        fs::write(&path, b"not valid json")?;

        let url = reused_source_url(&paths);

        assert_eq!(url, comfyui_source_archive_url());
        Ok(())
    }

    #[test]
    fn logs_render_inline_latest_output() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-logs");
        let logs = app_root(&paths).join("logs");
        fs::create_dir_all(&logs)?;
        let install_log = logs.join("install-100.log");
        let run_log = logs.join("start-200.log");
        fs::write(&install_log, "install 1\ninstall 2\ninstall 3\n")?;
        fs::write(&run_log, "run 1\nrun 2\nrun 3\n")?;
        save_manifest(
            &paths,
            &ComfyUiManifest {
                app_id: APP_ID.to_owned(),
                runtime_key: "therock-release:gfx120X-all".to_owned(),
                runtime_id: "therock-release".to_owned(),
                runtime_version: "7.13.0a20260511".to_owned(),
                runtime_root: paths.data_dir.join("runtimes").join("runtime"),
                python_executable: paths.data_dir.join("runtimes").join("python.exe"),
                source_url: comfyui_source_archive_url(),
                source_path: source_path(&paths),
                requirements_path: source_path(&paths).join("requirements.txt"),
                pip_cache_dir: None,
                log_path: install_log.clone(),
                torch_version: Some("2.10.0".to_owned()),
                torch_cuda_available: true,
                installed_at_unix_ms: 100,
            },
        )?;
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: "http://127.0.0.1:8188".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 8188,
                pid: 42,
                source_path: source_path(&paths),
                python_executable: paths.data_dir.join("runtimes").join("python.exe"),
                log_path: run_log.clone(),
                started_at_unix_ms: 200,
            },
        )?;

        let rendered = render_logs(&paths, 2)?;

        assert!(rendered.contains("ComfyUI logs"));
        assert!(rendered.contains("Install log"));
        assert!(rendered.contains("Run log"));
        assert!(rendered.contains("saved file:"));
        assert!(rendered.contains(&install_log.display().to_string()));
        assert!(rendered.contains(&run_log.display().to_string()));
        assert!(rendered.contains("install 2"));
        assert!(rendered.contains("install 3"));
        assert!(!rendered.contains("install 1"));
        assert!(rendered.contains("run 2"));
        assert!(rendered.contains("run 3"));
        Ok(())
    }

    #[test]
    fn log_tail_decodes_utf16_and_strips_ansi() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-log-cleanup");
        let log = app_root(&paths).join("logs").join("start-utf16.log");
        fs::create_dir_all(log.parent().context("test log has no parent")?)?;
        let text = "\u{feff}\u{1b}[32m[INFO]\u{1b}[0m Device: AMD Radeon RX 9070 XT\n";
        let mut bytes = Vec::new();
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        fs::write(&log, bytes)?;

        let lines = read_tail_lines(&log, 5)?;

        assert_eq!(lines, vec!["[INFO] Device: AMD Radeon RX 9070 XT"]);
        Ok(())
    }

    /// The lines of [`read_log_tail`], for the tests that compare lines.
    fn read_tail_lines(path: &Path, limit: usize) -> Result<Vec<String>> {
        Ok(read_log_tail(path, limit)?.lines)
    }

    /// A log holding `bytes`, in a root the caller holds while it reads it.
    fn tail_fixture(name: &str, bytes: &[u8]) -> Result<(crate::test_support::TestRoot, PathBuf)> {
        let (root, paths) = test_paths(name);
        let dir = app_root(&paths).join("logs");
        fs::create_dir_all(&dir)?;
        let path = dir.join("start-fixture.log");
        fs::write(&path, bytes)?;
        Ok((root, path))
    }

    fn utf16_le(text: &str, bom: bool) -> Vec<u8> {
        let mut bytes = if bom { vec![0xff, 0xfe] } else { Vec::new() };
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        bytes
    }

    /// 5 MiB: a marked first line, 5120 lines of 1 KiB, a marked last line.
    fn large_log_with_head_marker() -> Vec<u8> {
        let mut bytes = b"HEAD-MARKER\n".to_vec();
        let filler = format!("{}\n", "x".repeat(1023));
        for _ in 0..5120 {
            bytes.extend_from_slice(filler.as_bytes());
        }
        bytes.extend_from_slice(b"TAIL-MARKER\n");
        bytes
    }

    /// What `render_logs` prints for a lone saved log with these bytes, and
    /// the log's size on disk, so a message is asserted with the state it
    /// describes.
    fn render_lone_log(name: &str, bytes: &[u8]) -> Result<(String, u64)> {
        let (_root, paths) = test_paths(name);
        let logs = app_root(&paths).join("logs");
        fs::create_dir_all(&logs)?;
        let log = logs.join("start-fixture.log");
        fs::write(&log, bytes)?;
        let size = fs::metadata(&log)?.len();
        Ok((render_logs(&paths, 5)?, size))
    }

    #[test]
    fn logs_say_a_log_is_empty_only_when_it_is_and_name_the_bound_when_it_is_not() -> Result<()> {
        let bound = rocm_core::LOG_VIEW_MAX_TAIL_READ;
        assert_eq!(
            bound,
            4 * 1024 * 1024,
            "the notice below names this many MiB"
        );
        let notice = "No output shown: the newest line is longer than the 4 MiB a log view reads.";
        let over_the_bound = usize::try_from(bound)? + 1024;

        // An empty file: the log really is empty, and says so.
        let (rendered, size) = render_lone_log("comfyui-logs-empty", b"")?;
        assert_eq!(size, 0);
        assert!(rendered.contains("The saved log is empty."), "{rendered}");
        assert!(!rendered.contains(notice), "{rendered}");

        // One line longer than the bound, with and without a final newline,
        // and as sixteen-bit text: the file has content, so it is not empty,
        // and the notice names the bound.
        let one_line = "x".repeat(over_the_bound).into_bytes();
        let mut with_newline = one_line.clone();
        with_newline.push(b'\n');
        let wide = utf16_le(&"y".repeat(over_the_bound / 2 + 1), true);
        for (name, bytes) in [
            ("comfyui-logs-long-line", one_line),
            ("comfyui-logs-long-line-newline", with_newline),
            ("comfyui-logs-long-line-wide", wide),
        ] {
            let (rendered, size) = render_lone_log(name, &bytes)?;
            assert!(size > bound, "{name}: the log is bigger than the bound");
            assert!(rendered.contains(notice), "{name}: {rendered}");
            assert!(!rendered.contains("is empty"), "{name}: {rendered}");
            assert!(!rendered.contains("latest output:"), "{name}: {rendered}");
        }

        // A big log whose newest lines are short is shown, not described.
        let (rendered, size) = render_lone_log("comfyui-logs-big", &large_log_with_head_marker())?;
        assert!(size > bound);
        assert!(rendered.contains("TAIL-MARKER"), "{rendered}");
        assert!(!rendered.contains(notice), "{rendered}");
        Ok(())
    }

    #[test]
    fn read_tail_lines_a_large_file_is_read_through_a_bounded_window() -> Result<()> {
        // A line far outside the tail window is not returned however large the
        // limit: the log is not read whole.
        let (_log_root, log) = tail_fixture("comfyui-tail-large", &large_log_with_head_marker())?;

        let lines = read_tail_lines(&log, 10_000)?;

        assert!(!lines.iter().any(|line| line == "HEAD-MARKER"));
        assert_eq!(lines.last().map(String::as_str), Some("TAIL-MARKER"));
        assert!(lines.len() < 5122, "got {} lines", lines.len());
        assert!(lines.len() > 3500, "the window holds about 4 MiB of lines");
        Ok(())
    }

    #[test]
    fn read_tail_lines_a_large_sixteen_bit_log_is_read_through_a_bounded_window() -> Result<()> {
        // The window of a UTF-16 log must start on a character boundary or
        // every following character decodes as garbage.
        let mut text = String::from("HEAD-MARKER\r\n");
        let filler = format!("\u{1b}[33m{}\u{1b}[0m\r\n", "y".repeat(1000));
        for _ in 0..3000 {
            text.push_str(&filler);
        }
        text.push_str("TAIL-MARKER\r\n");
        let (_log_root, log) = tail_fixture("comfyui-tail-large-utf16", &utf16_le(&text, true))?;
        assert!(fs::metadata(&log)?.len() > 6_000_000);

        let lines = read_tail_lines(&log, 10_000)?;

        assert!(!lines.iter().any(|line| line == "HEAD-MARKER"));
        assert_eq!(lines.last().map(String::as_str), Some("TAIL-MARKER"));
        let whole = "y".repeat(1000);
        for line in &lines[..lines.len() - 1] {
            assert_eq!(line, &whole, "a partial leading fragment was kept");
        }
        Ok(())
    }

    #[test]
    fn read_tail_lines_decodes_a_bomless_utf16_log_and_strips_ansi() -> Result<()> {
        let text = "\u{1b}[32m[INFO]\u{1b}[0m one\r\n\u{1b}[1;31mtwo\u{1b}[0m\r\n";
        let (_log_root, log) = tail_fixture("comfyui-tail-utf16-nobom", &utf16_le(text, false))?;

        let lines = read_tail_lines(&log, 5)?;

        assert_eq!(lines, vec!["[INFO] one", "two"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_strips_ansi_from_an_eight_bit_log() -> Result<()> {
        let (_log_root, log) =
            tail_fixture("comfyui-tail-ansi-utf8", b"\x1b[32mgreen\x1b[0m done\n")?;

        assert_eq!(read_tail_lines(&log, 5)?, vec!["green done"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_decodes_invalid_eight_bit_text_lossily() -> Result<()> {
        let (_log_root, log) = tail_fixture("comfyui-tail-invalid", b"ok\nbad\xffbyte\nlast\n")?;

        assert_eq!(
            read_tail_lines(&log, 5)?,
            vec!["ok", "bad\u{FFFD}byte", "last"]
        );
        Ok(())
    }

    #[test]
    fn read_tail_lines_missing_file_is_a_not_found_error_naming_the_path() {
        let (_root, paths) = test_paths("comfyui-tail-missing");
        let missing = app_root(&paths).join("logs").join("absent.log");

        let error = read_tail_lines(&missing, 5).expect_err("a missing log must not read");

        assert_eq!(
            error.to_string(),
            format!("failed to open {}", missing.display())
        );
        let io_error = error
            .downcast_ref::<io::Error>()
            .expect("the io error is kept as the cause");
        assert_eq!(io_error.kind(), io::ErrorKind::NotFound);
        // A limit of 0 returns before the file is looked at.
        assert!(
            read_tail_lines(&missing, 0)
                .expect("limit 0 never opens the file")
                .is_empty()
        );
    }

    #[test]
    fn read_tail_lines_limit_zero_returns_nothing_for_an_existing_log() -> Result<()> {
        let (_log_root, log) = tail_fixture("comfyui-tail-zero", b"a\nb\n")?;

        assert!(read_tail_lines(&log, 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn read_tail_lines_returns_every_line_when_fewer_than_the_limit() -> Result<()> {
        let (_log_root, log) = tail_fixture("comfyui-tail-few", b"a\nb\n")?;

        assert_eq!(read_tail_lines(&log, 50)?, vec!["a", "b"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_keeps_a_final_line_without_a_trailing_newline() -> Result<()> {
        let (_log_root, log) = tail_fixture("comfyui-tail-no-newline", b"a\nb\nc")?;

        assert_eq!(read_tail_lines(&log, 2)?, vec!["b", "c"]);
        Ok(())
    }

    #[test]
    fn read_tail_lines_strips_crlf_line_endings() -> Result<()> {
        let (_log_root, log) = tail_fixture("comfyui-tail-crlf", b"a\r\nb\r\n")?;

        assert_eq!(read_tail_lines(&log, 5)?, vec!["a", "b"]);
        Ok(())
    }

    #[test]
    fn status_reports_stopped_when_saved_comfyui_pid_is_gone() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-stale-state");
        let logs = app_root(&paths).join("logs");
        fs::create_dir_all(&logs)?;
        let port = unused_local_port()?;
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: format!("http://127.0.0.1:{port}"),
                host: "127.0.0.1".to_owned(),
                port,
                pid: 0,
                source_path: source_path(&paths),
                python_executable: paths.data_dir.join("runtimes").join("python.exe"),
                log_path: logs.join("start-200.log"),
                started_at_unix_ms: 200,
            },
        )?;

        let rendered = render_status(&paths, &RocmCliConfig::default())?;

        assert!(rendered.contains("status: stopped"));
        assert!(rendered.contains("next step: rocm comfyui start"));
        assert!(!rendered.contains("status: starting or running"));
        // The summary the assistant prints is read from this status text.
        let summary = crate::chat::deterministic_comfyui_tool_summary(&rendered)
            .context("a status summary")?;
        assert!(
            summary.contains("  Running: not running (stopped)."),
            "{summary}"
        );
        Ok(())
    }

    /// Truncated (cut off mid-write) and empty: the two shapes of a record
    /// left by an older rocm-cli, which wrote it in place, or by something
    /// else writing to it; `save_state` now replaces it atomically.
    pub(super) const UNREADABLE_RECORDS: [&str; 2] = ["{\"app_id\": \"comfy", ""];

    /// The default address as a check finds it with nothing listening there.
    pub(super) fn quiet_default_address() -> DefaultAddressCheck {
        DefaultAddressCheck {
            url: "http://127.0.0.1:8188".to_owned(),
            answers: false,
        }
    }

    /// The default address as a check finds it with something listening.
    pub(super) fn answering_default_address() -> DefaultAddressCheck {
        DefaultAddressCheck {
            answers: true,
            ..quiet_default_address()
        }
    }

    /// Plants `text` where `start` saves its record of the ComfyUI it started.
    pub(super) fn plant_unreadable_record(paths: &AppPaths, text: &str) -> Result<PathBuf> {
        let path = state_path(paths);
        fs::create_dir_all(path.parent().context("state path has no parent")?)?;
        fs::write(&path, text)?;
        Ok(path)
    }

    /// The names in `path`'s directory other than `keep`: a staging file a
    /// replacement left behind would show up here.
    #[cfg(unix)]
    fn other_entries(path: &Path, keep: &str) -> Result<Vec<String>> {
        Ok(fs::read_dir(path.parent().context("no parent")?)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != keep)
            .collect())
    }

    /// `start` writes the record a `status`, `stop` or reinstall later reads;
    /// a write cut short in place would leave the truncated record these
    /// commands must then cope with. Swapping `write_file_atomically` for a
    /// bare `fs::write` keeps the bytes right and loses that, so the test reads
    /// the inode, which is why it is Unix-only; `rocm-core`'s atomic-write
    /// tests cover the publish itself on Windows.
    #[cfg(unix)]
    #[test]
    fn saving_the_run_record_replaces_the_file_rather_than_rewriting_it_in_place() -> Result<()> {
        use std::os::unix::fs::MetadataExt;

        let (_root, paths) = test_paths("comfyui-state-atomic");
        let path = plant_unreadable_record(&paths, UNREADABLE_RECORDS[0])?;
        let before_ino = fs::metadata(&path)?.ino();
        let state = ComfyUiState {
            app_id: APP_ID.to_owned(),
            url: "http://127.0.0.1:8188".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 8188,
            pid: 42,
            source_path: source_path(&paths),
            python_executable: paths.data_dir.join("python"),
            log_path: paths.data_dir.join("start.log"),
            started_at_unix_ms: 1,
        };

        let saved = save_state(&paths, &state).and_then(|()| {
            Ok((
                fs::metadata(&path)?.ino(),
                read_saved_state(&paths)?,
                other_entries(&path, "running.json")?,
            ))
        });
        let (after_ino, saved, leftovers) = saved?;

        assert_ne!(
            before_ino, after_ino,
            "the record must be published as a new file, not rewritten in place"
        );
        assert!(
            matches!(saved, SavedRunState::Saved(ref saved) if saved.pid == 42),
            "{saved:?}"
        );
        assert!(
            leftovers.is_empty(),
            "no staging file is left: {leftovers:?}"
        );
        Ok(())
    }

    /// The manifest gets the same atomic replacement as the run record: a cut
    /// short in-place write would leave `status` and `start` unable to parse
    /// it. Unix-only for the same reason as the run-record test above.
    #[cfg(unix)]
    #[test]
    fn saving_the_manifest_replaces_the_file_rather_than_rewriting_it_in_place() -> Result<()> {
        use std::os::unix::fs::MetadataExt;

        let (_root, paths) = test_paths("comfyui-manifest-atomic");
        let path = manifest_path(&paths);
        fs::create_dir_all(path.parent().context("manifest path has no parent")?)?;
        fs::write(&path, "{\"app_id\": \"comfy")?;
        let before_ino = fs::metadata(&path)?.ino();
        let manifest = test_manifest_with_source_url(&paths, "https://example.test/comfy.tar.gz");

        let saved = save_manifest(&paths, &manifest).and_then(|()| {
            Ok((
                fs::metadata(&path)?.ino(),
                load_manifest(&paths)?,
                other_entries(&path, "current.json")?,
            ))
        });
        let (after_ino, loaded, leftovers) = saved?;

        assert_ne!(
            before_ino, after_ino,
            "the manifest must be published as a new file, not rewritten in place"
        );
        assert_eq!(
            loaded.map(|manifest| manifest.source_url).as_deref(),
            Some("https://example.test/comfy.tar.gz")
        );
        assert!(
            leftovers.is_empty(),
            "no staging file is left: {leftovers:?}"
        );
        Ok(())
    }

    /// Only a record that cannot be parsed is unreadable. One whose read
    /// fails for another reason may be intact, so it is an error rather than
    /// something `stop` would set aside; one that vanished before the read is
    /// absent.
    #[test]
    fn only_a_record_that_cannot_be_parsed_counts_as_unreadable() -> Result<()> {
        let path = PathBuf::from("state").join("running.json");
        for text in UNREADABLE_RECORDS {
            let classified = classify_saved_state(path.clone(), Ok(text.as_bytes().to_vec()))?;
            assert!(
                matches!(classified, SavedRunState::Unreadable(ref unreadable) if unreadable.path == path),
                "{text:?}: {classified:?}"
            );
        }
        for kind in [
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::Other,
            io::ErrorKind::InvalidData,
        ] {
            let error = classify_saved_state(path.clone(), Err(io::Error::from(kind)))
                .expect_err("a failed read is an error");
            assert!(
                format!("{error:#}").starts_with(&format!("failed to read {}", path.display())),
                "{error:#}"
            );
        }
        let vanished = classify_saved_state(path, Err(io::Error::from(io::ErrorKind::NotFound)))?;
        assert!(matches!(vanished, SavedRunState::Absent), "{vanished:?}");
        Ok(())
    }

    /// Something other than a file where the record belongs is not "no
    /// record": `status` and `stop` fail naming the path rather than report
    /// nothing started. A directory fails the read even as `root` (Linux
    /// reports "is a directory"; Windows refuses to open a directory as a
    /// file with "access denied"), so this runs everywhere.
    #[test]
    fn something_other_than_a_file_at_the_record_is_an_error_not_no_record() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-record-is-a-directory");
        let path = state_path(&paths);
        fs::create_dir_all(path.join("inside"))?;

        let read = read_saved_state(&paths);
        let status = render_status_with(&paths, &RocmCliConfig::default(), quiet_default_address);
        let stop = process::stop_with(&paths, quiet_default_address);

        let expected = format!("failed to read {}", path.display());
        let read = read.expect_err("a directory is not a record");
        assert!(format!("{read:#}").starts_with(&expected), "{read:#}");
        let status = status.expect_err("status must not report no record");
        assert!(format!("{status:#}").starts_with(&expected), "{status:#}");
        let stop = stop.expect_err("stop must not report nothing running");
        assert!(format!("{stop:#}").starts_with(&expected), "{stop:#}");
        Ok(())
    }

    /// A link at the record whose target is gone is an error too, though the
    /// read itself says `NotFound`.
    #[cfg(unix)]
    #[test]
    fn a_dangling_link_at_the_record_is_an_error_not_no_record() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-record-dangling-link");
        let path = state_path(&paths);
        fs::create_dir_all(path.parent().context("no parent")?)?;
        std::os::unix::fs::symlink(path.with_file_name("gone.json"), &path)?;

        let read = read_saved_state(&paths);

        let error = read.expect_err("a dangling link is not \"no record\"");
        assert!(
            format!("{error:#}").starts_with(&format!("failed to read {}", path.display())),
            "{error:#}"
        );
        Ok(())
    }

    /// With a record that can be parsed, `logs` shows the log it names and
    /// also an earlier start log beside the install's `source` folder, which
    /// nothing else names.
    #[test]
    fn logs_with_a_saved_record_also_show_an_older_start_log_in_the_runtime_folder() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-logs-runtime-folder-saved");
        let runtime_app = paths
            .data_dir
            .join("runtimes")
            .join("rt")
            .join("apps")
            .join(APP_ID);
        let mut manifest = test_manifest_with_source_url(&paths, &comfyui_source_archive_url());
        manifest.source_path = source_path_from_app_root(&runtime_app);
        save_manifest(&paths, &manifest)?;
        let logs = runtime_app.join("logs");
        fs::create_dir_all(&logs)?;
        let older = logs.join("start-100.log");
        let current = logs.join("start-200.log");
        fs::write(&older, "older run\n")?;
        fs::write(&current, "current run\n")?;
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: "http://127.0.0.1:8188".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 8188,
                pid: 0,
                source_path: manifest.source_path,
                python_executable: paths.data_dir.join("python"),
                log_path: current.clone(),
                started_at_unix_ms: 200,
            },
        )?;

        let rendered = render_logs(&paths, 10);

        let rendered = rendered?;
        for (log, line) in [(&current, "current run"), (&older, "older run")] {
            assert!(
                rendered.contains(&format!(
                    "  saved file: {}\n  latest output:\n    {line}\n",
                    log.display()
                )),
                "{rendered}"
            );
        }
        Ok(())
    }

    /// `start` writes its logs beside the install's `source` folder under the
    /// runtime. With the record unparseable nothing names that log, so `logs`
    /// finds it through the manifest's folder.
    #[test]
    fn logs_over_an_unreadable_record_show_a_start_log_in_the_runtime_folder() -> Result<()> {
        for (index, text) in UNREADABLE_RECORDS.iter().enumerate() {
            let (_root, paths) = test_paths(&format!("comfyui-logs-runtime-folder-{index}"));
            let runtime_app = paths
                .data_dir
                .join("runtimes")
                .join("roots")
                .join("rt")
                .join("apps")
                .join(APP_ID);
            let mut manifest = test_manifest_with_source_url(&paths, &comfyui_source_archive_url());
            manifest.source_path = source_path_from_app_root(&runtime_app);
            save_manifest(&paths, &manifest)?;
            let start_log = start_log_path_for_manifest(&manifest);
            fs::create_dir_all(start_log.parent().context("start log has no parent")?)?;
            fs::write(&start_log, "run 1\nrun 2\n")?;
            plant_unreadable_record(&paths, text)?;

            let rendered = render_logs(&paths, 10);

            let rendered = rendered?;
            assert!(
                start_log.starts_with(&runtime_app),
                "{}",
                start_log.display()
            );
            assert!(
                rendered.contains(&format!(
                    "Run log\n  saved file: {}\n  latest output:\n    run 1\n    run 2\n",
                    start_log.display()
                )),
                "{rendered}"
            );
        }
        Ok(())
    }

    /// `logs` over something that cannot be read at all where the record
    /// belongs fails naming it, as `status` and `stop` do, rather than
    /// showing the logs as if there were no record.
    #[test]
    fn logs_over_a_record_that_cannot_be_read_fails_naming_it() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-logs-record-is-a-directory");
        let logs = app_root(&paths).join("logs");
        fs::create_dir_all(&logs)?;
        fs::write(logs.join("start-200.log"), "run 1\n")?;
        let path = state_path(&paths);
        fs::create_dir_all(path.join("inside"))?;

        let rendered = render_logs(&paths, 10);

        let error = rendered.expect_err("a directory is not a record");
        assert!(
            format!("{error:#}").starts_with(&format!("failed to read {}", path.display())),
            "{error:#}"
        );
        Ok(())
    }

    /// The real default-address check: a port something listens on answers,
    /// with its URL; the same port once freed does not. A test running in
    /// parallel can bind the port the moment it is freed, so the freed half
    /// is tried on a fresh port a few times and must hold on at least one; a
    /// check that always answers fails every attempt.
    #[test]
    fn the_default_address_check_finds_a_listener_and_only_a_listener() -> Result<()> {
        let mut freed_was_quiet = false;
        for _ in 0..5 {
            let listener = TcpListener::bind((COMFYUI_DEFAULT_HOST, 0))?;
            let port = listener.local_addr()?.port();
            let url = format!("http://127.0.0.1:{port}");

            let listening = check_default_address_on(port);
            drop(listener);
            let freed = check_default_address_on(port);

            assert_eq!(
                listening,
                DefaultAddressCheck {
                    url: url.clone(),
                    answers: true
                }
            );
            assert_eq!(freed.url, url);
            if !freed.answers {
                freed_was_quiet = true;
                break;
            }
        }
        assert!(
            freed_was_quiet,
            "a freed port must not answer on at least one of five tries"
        );
        Ok(())
    }

    /// The port override: unset means ComfyUI's default port, a port is
    /// used as given, and anything else set (empty, garbage, not Unicode) is
    /// an error naming the variable, so a broken fixture never probes the
    /// host's real port.
    #[test]
    fn the_default_address_port_override_is_a_port_or_an_error() {
        use std::ffi::OsStr;

        assert_eq!(parse_default_address_port_override(None), Ok(8188));
        assert_eq!(
            parse_default_address_port_override(Some(OsStr::new("9123"))),
            Ok(9123)
        );
        for bad in ["", "8l88", "70000", " 9123"] {
            let error = parse_default_address_port_override(Some(OsStr::new(bad))).expect_err(bad);
            assert!(
                error.starts_with(&format!(
                    "ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE={bad:?} is not a port: "
                )),
                "{error}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let error = parse_default_address_port_override(Some(OsStr::from_bytes(b"91\xff23")))
                .expect_err("not Unicode");
            assert!(error.ends_with("is not a port: not Unicode"), "{error}");
        }
    }

    /// A stop that failed outright is audited as a failure and returned;
    /// nothing is written, since there is no report to print.
    #[test]
    fn a_stop_that_failed_is_audited_and_returned_without_a_report() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-report-stop-error");
        let mut out = Vec::new();

        let outcome = report_stop(&paths, Err(anyhow::anyhow!("boom")), &mut out);
        let audit = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();

        let error = outcome.expect_err("the stop's error is returned");
        assert_eq!(format!("{error:#}"), "boom");
        assert!(out.is_empty(), "{}", String::from_utf8_lossy(&out));
        assert!(
            audit.contains("\"level\":\"error\"") && audit.contains("ComfyUI stop failed: boom"),
            "{audit}"
        );
        Ok(())
    }

    /// The audit event is recorded before the report is written, so a reader
    /// that has gone away (`rocm comfyui stop | head`) does not lose it.
    #[test]
    fn a_stop_is_audited_even_when_its_report_cannot_be_written() -> Result<()> {
        struct ClosedPipe;
        impl io::Write for ClosedPipe {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let (_root, paths) = test_paths("comfyui-report-stop-closed-pipe");

        let outcome = report_stop(
            &paths,
            Ok(StopReport {
                text: "ComfyUI\n  status: stopped\n".to_owned(),
                failure: None,
            }),
            &mut ClosedPipe,
        );
        let audit = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();

        assert!(outcome.is_err(), "the failed write is still reported");
        assert!(audit.contains("ComfyUI stop requested"), "{audit}");
        Ok(())
    }

    /// Over a truncated or empty record `status` still succeeds, says it
    /// cannot tell, names the file and advises the step that clears it, which
    /// depends on whether anything answers on the default address. Both steps
    /// are proved by `process`'s
    /// `stop_sets_an_unreadable_record_aside_and_stops_no_process` and
    /// `stop_over_an_unreadable_record_keeps_it_while_something_answers`.
    #[test]
    fn status_over_an_unreadable_record_reports_unknown_and_names_the_file() -> Result<()> {
        for (index, text) in UNREADABLE_RECORDS.iter().enumerate() {
            for answering in [false, true] {
                let (_root, paths) =
                    test_paths(&format!("comfyui-status-unreadable-{index}-{answering}"));
                let path = plant_unreadable_record(&paths, text)?;
                let check = if answering {
                    answering_default_address
                } else {
                    quiet_default_address
                };

                let rendered = render_status_with(&paths, &RocmCliConfig::default(), check);

                let rendered = rendered?;
                assert!(
                    rendered.contains("Running\n  status: unknown\n"),
                    "{rendered}"
                );
                assert!(
                    rendered.contains(&format!(
                        "  note: rocm-cli's record of the ComfyUI it started cannot be parsed \
                         ({}: EOF while parsing",
                        path.display()
                    )),
                    "{rendered}"
                );
                if answering {
                    assert!(
                        rendered.contains(&format!(
                            "  url: http://127.0.0.1:8188\n  note: something answers at \
                             http://127.0.0.1:8188, the only address rocm-cli checked; it cannot \
                             tell whether that is the ComfyUI it started\n  next step: stop what \
                             answers at http://127.0.0.1:8188 yourself, then run `rocm comfyui \
                             stop` again; if what answers there is not the ComfyUI rocm-cli \
                             started, move {} aside yourself instead\n",
                            path.display()
                        )),
                        "{rendered}"
                    );
                } else {
                    assert!(
                        rendered.contains(
                            "  next step: run `rocm comfyui stop`, which moves the unreadable record \
                             aside and stops no process\n"
                        ),
                        "{rendered}"
                    );
                    assert!(!rendered.contains("answers at"), "{rendered}");
                }
                assert!(!rendered.contains("comfyui start"), "{rendered}");
            }
        }
        Ok(())
    }

    /// The chat's status answer, and the summary of a `status` tool call, say
    /// the running state is unknown, pass on why and the step that clears it,
    /// and do not advise `start`, which could launch a second ComfyUI. With
    /// something answering on the default address the answer says so, and
    /// does not call it running.
    #[test]
    fn chat_status_answer_over_an_unreadable_record_says_unknown_and_does_not_advise_start()
    -> Result<()> {
        for (index, text) in UNREADABLE_RECORDS.iter().enumerate() {
            for answering in [false, true] {
                let (_root, paths) =
                    test_paths(&format!("comfyui-chat-unreadable-{index}-{answering}"));
                // Installed, so the answer would otherwise advise `start`.
                save_manifest(
                    &paths,
                    &test_manifest_with_source_url(&paths, &comfyui_source_archive_url()),
                )?;
                let path = plant_unreadable_record(&paths, text)?;
                let check = if answering {
                    answering_default_address
                } else {
                    quiet_default_address
                };

                let answer = render_chat_status_answer_with(&paths, check);
                let status = render_status_with(&paths, &RocmCliConfig::default(), check);
                let (answer, status) = (answer?, status?);

                assert!(answer.contains("ComfyUI: installed\n"), "{answer}");
                assert!(answer.contains("Running: unknown\n"), "{answer}");
                let note_prefix = format!(
                    "Note: rocm-cli's record of the ComfyUI it started cannot be parsed ({}: ",
                    path.display()
                );
                assert!(answer.contains(&note_prefix), "{answer}");
                let next_step = if answering {
                    assert!(
                        answer.contains(
                            "Note: something answers at http://127.0.0.1:8188, the only address \
                             rocm-cli checked; it cannot tell whether that is the ComfyUI it \
                             started.\n"
                        ),
                        "{answer}"
                    );
                    format!(
                        "stop what answers at http://127.0.0.1:8188 yourself, then run `rocm \
                         comfyui stop` again; if what answers there is not the ComfyUI rocm-cli \
                         started, move {} aside yourself instead",
                        path.display()
                    )
                } else {
                    assert!(!answer.contains("answers at"), "{answer}");
                    "run `rocm comfyui stop`, which moves the unreadable record aside and stops no \
                     process"
                        .to_owned()
                };
                assert!(
                    answer.contains(&format!("Next step: {next_step}.\n")),
                    "{answer}"
                );
                assert!(!answer.contains("comfyui start"), "{answer}");
                assert!(!answer.contains("Running: no"), "{answer}");
                assert!(!answer.contains("Running: yes"), "{answer}");

                let summary = crate::chat::deterministic_comfyui_tool_summary(&status)
                    .context("a status summary")?;
                assert!(summary.contains("  Running: unknown."), "{summary}");
                assert!(summary.contains(&format!("  {note_prefix}")), "{summary}");
                assert!(
                    summary.contains(&format!("  Next step: {next_step}.")),
                    "{summary}"
                );
                assert!(!summary.contains("not running"), "{summary}");
            }
        }
        Ok(())
    }

    /// With no record, `status` and the chat's status answer report what the
    /// default-address check finds: something answering there is a ComfyUI
    /// running outside rocm-cli, and `start` is not advised; nothing
    /// answering is not running, and `start` is advised.
    #[test]
    fn with_no_record_status_and_the_chat_answer_report_what_answers_on_the_default_address()
    -> Result<()> {
        for answering in [true, false] {
            let (_root, paths) = test_paths(&format!("comfyui-no-record-{answering}"));
            // Installed, so `start` is advised when nothing answers.
            save_manifest(
                &paths,
                &test_manifest_with_source_url(&paths, &comfyui_source_archive_url()),
            )?;
            let check = if answering {
                answering_default_address
            } else {
                quiet_default_address
            };

            let answer = render_chat_status_answer_with(&paths, check);
            let status = render_status_with(&paths, &RocmCliConfig::default(), check);
            let (answer, status) = (answer?, status?);

            if answering {
                assert!(
                    answer.contains("Running: yes\nURL: http://127.0.0.1:8188\n"),
                    "{answer}"
                );
                assert!(!answer.contains("comfyui start"), "{answer}");
                // The summary the assistant prints is read from this very
                // status text, so the wording is tied end to end.
                let summary = crate::chat::deterministic_comfyui_tool_summary(&status)
                    .context("a status summary")?;
                assert!(
                    summary.contains("  Running: running (not started by rocm-cli)."),
                    "{summary}"
                );
                assert!(
                    status.contains(&format!(
                        "Running\n  status: {RUNNING_OUTSIDE_ROCM_CLI_STATUS}\n  url: \
                         http://127.0.0.1:8188\n  note: ROCm CLI did not start this ComfyUI \
                         process\n"
                    )),
                    "{status}"
                );
            } else {
                assert!(answer.contains("Running: no\n"), "{answer}");
                assert!(answer.contains("run `rocm comfyui start`"), "{answer}");
                assert!(
                    status.contains(&format!(
                        "Running\n  status: {NOT_STARTED_BY_ROCM_CLI_STATUS}\n"
                    )),
                    "{status}"
                );
                let summary = crate::chat::deterministic_comfyui_tool_summary(&status)
                    .context("a status summary")?;
                assert!(
                    summary.contains("  Running: not running (not started by rocm-cli)."),
                    "{summary}"
                );
            }
            assert!(!answer.contains("unknown"), "{answer}");
        }
        Ok(())
    }

    /// An unreadable record names no log, and `logs` still shows the run log
    /// under the app's `logs` folder rather than failing on the record.
    #[test]
    fn logs_over_an_unreadable_record_still_show_the_saved_log() -> Result<()> {
        for (index, text) in UNREADABLE_RECORDS.iter().enumerate() {
            let (_root, paths) = test_paths(&format!("comfyui-logs-unreadable-{index}"));
            let logs = app_root(&paths).join("logs");
            fs::create_dir_all(&logs)?;
            let run_log = logs.join("start-200.log");
            fs::write(&run_log, "run 1\nrun 2\n")?;
            plant_unreadable_record(&paths, text)?;

            let rendered = render_logs(&paths, 10);

            let rendered = rendered?;
            assert!(
                rendered.contains(&format!(
                    "Run log\n  saved file: {}\n  latest output:\n    run 1\n    run 2\n",
                    run_log.display()
                )),
                "{rendered}"
            );
        }
        Ok(())
    }

    /// `rocm comfyui stop` prints its report either way. One that did not
    /// reach "stopped" is then an error, so the command exits non-zero, and
    /// is audited as one; one that did is audited as a request.
    #[test]
    fn a_stop_that_did_not_stop_prints_its_report_then_fails() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-report-stop");
        let mut failed_out = Vec::new();
        let failed = report_stop(
            &paths,
            Ok(StopReport {
                text: "ComfyUI\n  status: unknown\n".to_owned(),
                failure: Some("something still answers".to_owned()),
            }),
            &mut failed_out,
        );
        let failed_audit = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();
        let mut stopped_out = Vec::new();
        let stopped = report_stop(
            &paths,
            Ok(StopReport {
                text: "ComfyUI\n  status: stopped\n".to_owned(),
                failure: None,
            }),
            &mut stopped_out,
        );
        let audit = fs::read_to_string(paths.audit_events_path()).unwrap_or_default();

        let error = failed.expect_err("a stop that did not stop must fail");
        assert_eq!(format!("{error:#}"), "something still answers");
        assert_eq!(
            String::from_utf8(failed_out)?,
            "ComfyUI\n  status: unknown\n"
        );
        assert!(
            failed_audit.contains("\"level\":\"error\"")
                && failed_audit.contains("something still answers"),
            "{failed_audit}"
        );
        stopped?;
        assert_eq!(
            String::from_utf8(stopped_out)?,
            "ComfyUI\n  status: stopped\n"
        );
        assert!(
            audit.contains("\"level\":\"info\"") && audit.contains("ComfyUI stop requested"),
            "{audit}"
        );
        Ok(())
    }

    pub(super) fn ready_runtime_manifest(
        paths: &AppPaths,
        runtime_key: &str,
    ) -> Result<therock::InstalledRuntimeManifest> {
        let runtime_root = paths.data_dir.join("runtime-root").join(runtime_key);
        let python = runtime_python_executable_in_env(&runtime_root);
        let python_bin = python
            .parent()
            .context("runtime Python path has no parent")?
            .to_path_buf();
        let sdk_root = runtime_root.join("sdk");
        let sdk_bin = sdk_root.join("bin");
        fs::create_dir_all(&python_bin)?;
        fs::create_dir_all(&sdk_bin)?;
        fs::write(runtime_root.join(".rocm-cli-runtime.json"), "{}")?;
        fs::write(&python, "python")?;
        let amdhip = sdk_bin.join(runtime_rocm_library_filename("amdhip64"));
        let hipblas = sdk_bin.join(runtime_rocm_library_filename("hipblas"));
        fs::write(&amdhip, "amdhip")?;
        fs::write(&hipblas, "hipblas")?;

        Ok(therock::InstalledRuntimeManifest {
            runtime_key: runtime_key.to_owned(),
            runtime_id: "therock-release:gfx120X-all".to_owned(),
            channel: "release".to_owned(),
            format: "wheel".to_owned(),
            family: "gfx120X-all".to_owned(),
            family_source: "test".to_owned(),
            version: "7.13.0a20260511".to_owned(),
            install_root: runtime_root,
            selected_artifact_url: "https://example.invalid/simple".to_owned(),
            source_layout_generation: None,
            index_url: None,
            tarball_file_name: None,
            python_launcher: None,
            python_executable: Some(python.display().to_string()),
            pip_cache_dir: None,
            rocm_sdk: Some(therock::RocmSdkPythonProbe {
                import_ok: true,
                root_path: Some(sdk_root),
                bin_path: Some(sdk_bin),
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
            installed_at_unix_ms: 100,
        })
    }

    pub(super) fn write_runtime_manifest(
        paths: &AppPaths,
        manifest: &therock::InstalledRuntimeManifest,
    ) -> Result<()> {
        let registry_dir = paths.data_dir.join("runtimes").join("registry");
        fs::create_dir_all(&registry_dir)?;
        fs::write(
            registry_dir.join(format!("{}.json", manifest.runtime_key)),
            serde_json::to_vec_pretty(manifest)?,
        )?;
        Ok(())
    }

    pub(super) fn test_paths(name: &str) -> (crate::test_support::TestRoot, AppPaths) {
        let root = crate::test_support::TestRoot::new(&format!("rocm-cli-{name}"));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        (root, paths)
    }

    /// User content an existing ComfyUI folder holds, keyed by path relative to
    /// `source/`. Every kept top-level entry appears at least once, so dropping
    /// any of them from the preserved list turns a reinstall test red.
    const USER_FILES: [(&str, &str); 10] = [
        ("models/checkpoints/my-model.safetensors", "user model"),
        ("user/default/workflows/my-workflow.json", "user workflow"),
        ("output/ComfyUI_00001_.png", "user image"),
        ("input/my-upload.png", "user upload"),
        ("custom_nodes/my-node/__init__.py", "user node"),
        ("datasets/my-set/0001.png", "user dataset"),
        ("extra_model_paths.yaml", "user model paths"),
        // The user's copy of a file the new release also ships wins.
        ("custom_nodes/websocket_image_save.py", "old sample node"),
        // No release ships these: left in place.
        ("styles.csv", "user styles"),
        ("temp/scratch.png", "scratch"),
    ];

    /// A ComfyUI install that has been used: release code plus user content.
    fn plant_used_comfyui_source(source: &Path) -> Result<()> {
        for (relative, contents) in [
            ("main.py", "old main"),
            ("requirements.txt", "torch\n"),
            ("comfy/removed_upstream.py", "old code"),
        ]
        .into_iter()
        .chain(USER_FILES)
        {
            let path = source.join(relative);
            fs::create_dir_all(path.parent().context("fixture path has no parent")?)?;
            fs::write(&path, contents)?;
        }
        Ok(())
    }

    pub(super) fn assert_user_files_intact(source: &Path) {
        for (relative, contents) in USER_FILES {
            let path = source.join(relative);
            assert_eq!(
                fs::read_to_string(&path).ok().as_deref(),
                Some(contents),
                "a reinstall must keep {}",
                path.display()
            );
        }
    }

    /// Writes the archive `download_and_extract_source` would otherwise
    /// download, so a reinstall runs offline. Its top-level folder mirrors
    /// GitHub's `ComfyUI-master/`. Only the unix-only install tests use it.
    #[cfg(unix)]
    pub(super) fn plant_cached_source_archive(
        app_root: &Path,
        files: &[(&str, &str)],
    ) -> Result<()> {
        let archive_path = app_root.join("downloads").join(COMFYUI_SOURCE_ARCHIVE_NAME);
        fs::create_dir_all(
            archive_path
                .parent()
                .context("archive path has no parent")?,
        )?;
        let encoder = flate2::write::GzEncoder::new(
            fs::File::create(&archive_path)?,
            flate2::Compression::fast(),
        );
        let mut builder = tar::Builder::new(encoder);
        for (relative, contents) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(contents.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(
                &mut header,
                format!("ComfyUI-master/{relative}"),
                contents.as_bytes(),
            )?;
        }
        builder.into_inner()?.finish()?;
        Ok(())
    }

    /// Hold the returned root for as long as the paths are used.
    pub(super) fn reinstall_fixture(
        name: &str,
    ) -> Result<(
        crate::test_support::TestRoot,
        AppPaths,
        RocmCliConfig,
        PathBuf,
    )> {
        let (root, paths) = test_paths(name);
        let runtime = ready_runtime_manifest(&paths, "reinstall-runtime")?;
        write_runtime_manifest(&paths, &runtime)?;
        let config = RocmCliConfig {
            active_runtime_key: Some(runtime.runtime_key.clone()),
            ..Default::default()
        };
        let app_root = runtime_app_root(&runtime);
        plant_used_comfyui_source(&source_path_from_app_root(&app_root))?;
        Ok((root, paths, config, app_root))
    }

    pub(super) fn reinstall_options(dry_run: bool) -> ComfyUiInstallOptions {
        ComfyUiInstallOptions {
            runtime_id: None,
            reinstall: true,
            dry_run,
        }
    }

    /// A cached release archive and a runtime Python that passes the GPU
    /// check, so `install` runs to completion offline.
    #[cfg(unix)]
    pub(super) fn plant_installable_release(paths: &AppPaths, app_root: &Path) -> Result<()> {
        plant_cached_source_archive(
            app_root,
            &[
                ("main.py", "new main"),
                ("requirements.txt", "torch\n"),
                ("comfy/added_upstream.py", "new code"),
            ],
        )?;
        let runtime = ready_runtime_manifest(paths, "reinstall-runtime")?;
        let python = PathBuf::from(runtime.python_executable.context("runtime has no Python")?);
        rocm_core::fake_executable::write_fake_executable(
            &python,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": true, \"device_count\": 1, \"devices\": [\"Fake GPU\"]}' > \"$2\"\n",
        )?;
        Ok(())
    }

    /// `start` refuses a folder whose reinstall was interrupted, and `status`
    /// says so. The command both name is then run exactly as printed and
    /// clears it: the marker is gone and `start`'s checks pass.
    #[cfg(unix)]
    #[test]
    fn start_refuses_an_interrupted_reinstall_until_install_finishes_it() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-start-mid-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        install(&paths, &config, reinstall_options(false))?;
        // As an interrupted reinstall leaves it.
        fs::write(source.join(source_swap::SWAP_MARKER), "models\n")?;
        fs::remove_file(source.join("main.py"))?;
        let advice = "a reinstall was interrupted; run `rocm comfyui install --runtime-id reinstall-runtime` to finish it";

        let refused = start(
            &paths,
            ComfyUiStartOptions {
                host: "127.0.0.1".to_owned(),
                port: unused_local_port()?,
                no_open_browser: true,
            },
        )
        .expect_err("start must refuse a half-replaced folder");
        assert!(format!("{refused:#}").contains(advice), "{refused:#}");
        let status = render_status(&paths, &config)?;
        assert!(status.contains(&format!("  note: {advice}\n")), "{status}");

        // `rocm comfyui install --runtime-id reinstall-runtime`, as printed.
        install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: Some("reinstall-runtime".to_owned()),
                reinstall: false,
                dry_run: false,
            },
        )?;

        assert!(!source.join(source_swap::SWAP_MARKER).exists());
        let manifest = load_manifest(&paths)?.context("manifest")?;
        ensure_source_is_startable(&manifest)?;
        assert!(!render_status(&paths, &config)?.contains("interrupted"));
        assert_user_files_intact(&source);
        Ok(())
    }

    /// A long-lived process standing in for a running ComfyUI.
    pub(super) fn spawn_stand_in_process() -> Result<std::process::Child> {
        let mut command = if cfg!(windows) {
            let mut command = Command::new("ping");
            command.args(["-n", "60", "127.0.0.1"]);
            command
        } else {
            let mut command = Command::new("sleep");
            command.arg("60");
            command
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("failed to spawn a stand-in process")
    }

    /// The chat's status answer passes on the interrupted-reinstall note and
    /// does not advise `start`, which would refuse; `status` drops its
    /// `start` next step too. Once the named install finishes the swap, both
    /// advise `start` again.
    #[cfg(unix)]
    #[test]
    fn chat_status_answer_names_the_install_that_finishes_an_interrupted_reinstall() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-chat-status-mid-swap")?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        install(&paths, &config, reinstall_options(false))?;
        // A saved state for a ComfyUI that has exited: status reports it
        // stopped.
        let mut exited = spawn_stand_in_process()?;
        let dead_pid = exited.id();
        exited.kill()?;
        exited.wait()?;
        let port = unused_local_port()?;
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: format!("http://127.0.0.1:{port}"),
                host: "127.0.0.1".to_owned(),
                port,
                pid: dead_pid,
                source_path: source.clone(),
                python_executable: paths.data_dir.join("python"),
                log_path: paths.data_dir.join("start.log"),
                started_at_unix_ms: 1,
            },
        )?;
        // As an interrupted reinstall leaves it.
        fs::write(source.join(source_swap::SWAP_MARKER), "models\n")?;
        fs::remove_file(source.join("main.py"))?;
        let advice = "a reinstall was interrupted; run `rocm comfyui install --runtime-id reinstall-runtime` to finish it";

        let answer = render_chat_status_answer(&paths)?;
        assert!(answer.contains("Running: no\n"), "{answer}");
        assert!(answer.contains(&format!("Note: {advice}.\n")), "{answer}");
        assert!(!answer.contains("comfyui start"), "{answer}");
        let status = render_status(&paths, &config)?;
        assert!(!status.contains("comfyui start"), "{status}");
        // The summary the assistant answers with after a status tool call
        // passes the note on too.
        // Another tool's output ahead of it in the same text keeps its notes.
        let summary = chat::deterministic_comfyui_tool_summary(&format!(
            "Engines\n  note: another tool's note\n\n{status}"
        ))
        .context("a status summary")?;
        assert!(summary.contains(&format!("  Note: {advice}.")), "{summary}");
        assert!(!summary.contains("another tool"), "{summary}");
        // What the note claims: start refuses until that install runs.
        let manifest = load_manifest(&paths)?.context("manifest")?;
        assert!(ensure_source_is_startable(&manifest).is_err());

        install(
            &paths,
            &config,
            ComfyUiInstallOptions {
                runtime_id: Some("reinstall-runtime".to_owned()),
                reinstall: false,
                dry_run: false,
            },
        )?;

        let answer = render_chat_status_answer(&paths)?;
        assert!(!answer.contains("interrupted"), "{answer}");
        assert!(answer.contains("run `rocm comfyui start`"), "{answer}");
        let summary = chat::deterministic_comfyui_tool_summary(&render_status(&paths, &config)?)
            .context("a status summary")?;
        assert!(!summary.contains("Note:"), "{summary}");
        assert!(render_status(&paths, &config)?.contains("next step: rocm comfyui start"));
        ensure_source_is_startable(&load_manifest(&paths)?.context("manifest")?)?;
        Ok(())
    }

    /// An installed ComfyUI with a saved state for the given process and
    /// port, as `start` leaves it. Hold the returned root for as long as the
    /// paths are used.
    #[cfg(unix)]
    fn installed_with_state(
        name: &str,
        pid: u32,
        port: u16,
    ) -> Result<(crate::test_support::TestRoot, AppPaths, String)> {
        let (root, paths, config, app_root) = reinstall_fixture(name)?;
        let source = source_path_from_app_root(&app_root);
        plant_installable_release(&paths, &app_root)?;
        install(&paths, &config, reinstall_options(false))?;
        let url = format_http_base_url("127.0.0.1", port);
        save_state(
            &paths,
            &ComfyUiState {
                app_id: APP_ID.to_owned(),
                url: url.clone(),
                host: "127.0.0.1".to_owned(),
                port,
                pid,
                source_path: source,
                python_executable: paths.data_dir.join("python"),
                log_path: paths.data_dir.join("start.log"),
                started_at_unix_ms: 1,
            },
        )?;
        Ok((root, paths, url))
    }

    /// A ComfyUI that answers on its port is reported running, with its URL,
    /// and `start` is not advised.
    #[cfg(unix)]
    #[test]
    fn chat_status_answer_reports_a_running_comfyui_with_its_url() -> Result<()> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let (_root, paths, url) =
            installed_with_state("comfyui-chat-status-running", std::process::id(), port)?;

        let answer = render_chat_status_answer(&paths)?;

        assert!(
            answer.contains(&format!("Running: yes\nURL: {url}\n")),
            "{answer}"
        );
        assert!(!answer.contains("comfyui start"), "{answer}");
        // What the answer claims: the URL answers.
        assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_ok());
        drop(listener);
        Ok(())
    }

    /// A ComfyUI whose process is up but whose port does not answer yet is
    /// reported starting, and `start`, which would launch a second one, is
    /// not advised.
    #[cfg(unix)]
    #[test]
    fn chat_status_answer_reports_a_starting_comfyui() -> Result<()> {
        let mut child = spawn_stand_in_process()?;
        let port = unused_local_port()?;
        let result = installed_with_state("comfyui-chat-status-starting", child.id(), port)
            .and_then(|(root, paths, _)| {
                let status = render_status(&paths, &RocmCliConfig::default())?;
                Ok((render_chat_status_answer(&paths)?, status, root))
            });
        let _ = child.kill();
        let _ = child.wait();

        let (answer, status, _root) = result?;
        assert!(answer.contains("Running: starting\n"), "{answer}");
        // `status` says `note: starting` under `Running`; the tool summary
        // sums that up as its running state, not as a note.
        assert!(status.contains("  note: starting\n"), "{status}");
        let summary =
            chat::deterministic_comfyui_tool_summary(&status).context("a status summary")?;
        assert!(summary.contains("  Running: starting."), "{summary}");
        assert!(!summary.contains("Note:"), "{summary}");
        assert!(!answer.contains("URL:"), "{answer}");
        assert!(!answer.contains("comfyui start"), "{answer}");
        Ok(())
    }

    /// Both pieces of advice name an install to run as printed, so the line
    /// must split back to exactly that argv whatever the runtime key holds.
    /// The key is read back by stripping the fixed text around it rather than
    /// splitting on the backticks, which a hostile key may itself contain.
    /// Mutation: interpolating the key bare in `finishing_install_command`
    /// fails this for both.
    #[test]
    fn finishing_advice_names_the_install_as_its_argv() {
        use proptest::prelude::*;
        use proptest::test_runner::{Config, TestRunner};

        let mut runner = TestRunner::new(Config {
            cases: 256,
            ..Config::default()
        });
        runner
            .run(&crate::shell_quote::hostile::arg(), |runtime_key| {
                let expected = ["rocm", "comfyui", "install", "--runtime-id", &runtime_key]
                    .map(str::to_owned)
                    .to_vec();
                for (message, prefix, suffix) in [
                    (
                        interrupted_reinstall_advice(&runtime_key),
                        "a reinstall was interrupted; run `",
                        "` to finish it",
                    ),
                    (
                        unfinished_install_advice(" (replaced: comfy)", &runtime_key),
                        "the new ComfyUI code is in place (replaced: comfy), but the install \
                         did not finish; once the cause below is fixed, run `",
                        "` to finish it",
                    ),
                ] {
                    let command = message
                        .strip_prefix(prefix)
                        .and_then(|rest| rest.strip_suffix(suffix))
                        .unwrap_or_else(|| panic!("unexpected advice: {message}"));
                    prop_assert_eq!(shlex::split(command), Some(expected.clone()), "{}", message);
                }
                Ok(())
            })
            .unwrap();
    }

    /// What a bounded check did, as the test sees it from outside: how it ended
    /// and how long that took. The check runs on its own thread so one that is not
    /// bounded fails the test at `limit` instead of holding the whole run.
    #[cfg(unix)]
    fn run_within_watchdog<T: Send + 'static>(
        limit: std::time::Duration,
        run: impl FnOnce() -> T + Send + 'static,
    ) -> Option<(T, std::time::Duration)> {
        let (sender, receiver) = std::sync::mpsc::channel();
        let started = std::time::Instant::now();
        std::thread::spawn(move || {
            let _ = sender.send(run());
        });
        receiver
            .recv_timeout(limit)
            .ok()
            .map(|done| (done, started.elapsed()))
    }

    /// A Python that records its process id and never returns, the way an
    /// `import torch` that hangs on the GPU does. It is the process, not a shell
    /// around one: the script `exec`s the sleep, so ending the child ends it.
    #[cfg(unix)]
    fn plant_python_that_never_returns(root: &Path) -> Result<(PathBuf, PathBuf)> {
        let pid_file = root.join("hung-python.pid");
        let python = root.join("python3");
        rocm_core::fake_executable::write_fake_executable(
            &python,
            format!(
                "#!/bin/sh\necho $$ > '{}'\nexec sleep 600\n",
                pid_file.display()
            ),
        )?;
        Ok((python, pid_file))
    }

    #[cfg(unix)]
    fn process_is_alive(pid: &str) -> bool {
        Command::new("kill")
            .arg("-0")
            .arg(pid.trim())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }

    /// The reproduction of the hang: a Python that never returns held the check,
    /// and so `start` and `install`, with no limit at all. Now the check ends at
    /// its deadline with an error that says so, ends the Python it started, and
    /// leaves no probe folder behind.
    #[cfg(unix)]
    #[test]
    fn a_gpu_check_that_never_returns_is_an_error_at_its_deadline() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-gpu-check-hang");
        let root = paths.data_dir.join("hung-check");
        fs::create_dir_all(&root)?;
        let (python, pid_file) = plant_python_that_never_returns(&root)?;
        let source = root.join("source");
        fs::create_dir_all(&source)?;

        // The liveness probe has to be able to say "alive" before its "not alive"
        // below means anything (a host with no `kill` would answer "not alive").
        assert!(
            process_is_alive(&std::process::id().to_string()),
            "the liveness probe cannot see this very process"
        );

        let timeout = std::time::Duration::from_secs(1);
        let checked_python = python.clone();
        let checked_source = source.clone();
        let result = run_within_watchdog(std::time::Duration::from_secs(30), move || {
            probe_comfyui_within(&checked_python, &checked_source, None, timeout)
        });
        // Whatever happens, do not leave the stand-in sleeping for ten minutes.
        let pid = fs::read_to_string(&pid_file).unwrap_or_default();
        let alive_after = process_is_alive(&pid);
        if alive_after {
            let _ = Command::new("kill").arg(pid.trim()).status();
        }

        let (probed, took) = result.context("the GPU check was still running after 30 s")?;
        eprintln!("a GPU check that never returned ended after {took:?} at a 1 s deadline");
        let error = probed.expect_err("a check that never returned must be an error");
        let text = format!("{error:#}");
        assert!(
            text.contains("did not finish within 1 seconds and was stopped"),
            "{text}"
        );
        assert!(text.contains("No CPU mode was used"), "{text}");
        assert!(text.contains("`rocm examine`"), "{text}");
        assert!(text.contains(&python.display().to_string()), "{text}");
        for fallback in ["falling back", "CPU fallback", "Running on CPU"] {
            assert!(!text.contains(fallback), "{text}");
        }
        assert!(
            took < std::time::Duration::from_secs(15),
            "the check took {took:?} to end at a 1 s deadline"
        );
        assert!(
            !pid.trim().is_empty() && !alive_after,
            "the Python the check started (pid {:?}) was left running",
            pid.trim()
        );
        let leftovers: Vec<_> = fs::read_dir(&source)?
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.file_name())
            .collect();
        assert!(leftovers.is_empty(), "the probe left {leftovers:?} behind");
        Ok(())
    }

    #[test]
    fn the_message_for_a_check_that_did_not_finish_names_its_own_deadline() {
        let text = gpu_check_timed_out(
            Path::new("/runtime/bin/python3"),
            std::time::Duration::from_mins(5),
        );
        assert!(text.contains("within 300 seconds"), "{text}");
        assert!(text.contains("/runtime/bin/python3"), "{text}");
        assert!(text.contains("No CPU mode was used"), "{text}");
        assert!(text.contains("`rocm examine`"), "{text}");
    }

    #[test]
    fn every_deadline_is_bounded_and_the_gpu_check_has_the_most_room() {
        for deadline in [
            GPU_CHECK_TIMEOUT,
            TORCH_STACK_PROBE_TIMEOUT,
            LAUNCHER_TIMEOUT,
            PROCESS_LISTING_TIMEOUT,
        ] {
            assert!(!deadline.is_zero() && deadline <= std::time::Duration::from_mins(10));
        }
        // It imports torch: a deadline below the two minutes the end-to-end lanes
        // give a cold import would time out healthy hosts.
        assert!(GPU_CHECK_TIMEOUT >= std::time::Duration::from_mins(2));
        assert!(GPU_CHECK_TIMEOUT > TORCH_STACK_PROBE_TIMEOUT);
        assert!(GPU_CHECK_TIMEOUT > PROCESS_LISTING_TIMEOUT);
    }

    #[cfg(unix)]
    #[test]
    fn a_command_still_running_at_its_deadline_is_a_timeout_error_not_an_output() -> Result<()> {
        let mut command = Command::new("sleep");
        command.arg("600");
        let (result, took) = run_within_watchdog(std::time::Duration::from_secs(30), move || {
            capture_configured_command(command, "wait for sleep", std::time::Duration::from_secs(1))
        })
        .context("the command was still running after 30 s")?;
        let error = result
            .err()
            .context("a command past its deadline must fail")?;
        let timed_out = error
            .downcast_ref::<CommandTimedOut>()
            .context("the error must be recognisable as a timeout")?;
        assert_eq!(
            timed_out.to_string(),
            "wait for sleep: did not finish within 1 seconds and was stopped"
        );
        assert!(took < std::time::Duration::from_secs(15), "{took:?}");
        Ok(())
    }

    fn capture_ending_as(outcome: CommandOutcome, detail: &str) -> CommandCapture {
        CommandCapture {
            argv: vec!["python".to_owned()],
            exit_status: 1,
            stdout: String::new(),
            stderr: String::new(),
            stdout_raw: Vec::new(),
            stderr_raw: Vec::new(),
            outcome,
            status: None,
            detail: Some(detail.to_owned()),
        }
    }

    #[test]
    fn a_command_the_executor_could_not_wait_for_is_not_called_one_that_failed_to_start() {
        let error = captured_output_of(
            capture_ending_as(CommandOutcome::WaitFailed, "the wait failed"),
            "run the check",
            Duration::from_secs(5),
        )
        .err()
        .expect("a command that could not be waited for must fail");
        let text = format!("{error:#}");
        assert!(
            text.starts_with("run the check: could not wait for the command"),
            "{text}"
        );
        assert!(text.contains("the wait failed"), "{text}");
        assert!(!text.contains("failed to start command"), "{text}");

        let error = captured_output_of(
            capture_ending_as(CommandOutcome::NotFound, "no such file"),
            "run the check",
            Duration::from_secs(5),
        )
        .err()
        .expect("a missing program must fail");
        let text = format!("{error:#}");
        assert!(
            text.starts_with("run the check: failed to start command"),
            "{text}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_command_that_cannot_start_keeps_the_message_it_always_had() {
        let error = capture_configured_command(
            Command::new("/nonexistent/rocm-cli-comfyui-python"),
            "run the check",
            std::time::Duration::from_secs(5),
        )
        .err()
        .expect("a missing program must fail");
        assert!(error.downcast_ref::<CommandTimedOut>().is_none());
        let text = format!("{error:#}");
        assert!(
            text.starts_with("run the check: failed to start command"),
            "{text}"
        );
    }

    #[cfg(unix)]
    fn plant_python(root: &Path, body: &str) -> Result<PathBuf> {
        let python = root.join("python3");
        rocm_core::fake_executable::write_fake_executable(&python, body)?;
        Ok(python)
    }

    /// Every way the check can end in time is what it was before the deadline: a
    /// result file read as the probe, a non-zero exit that still left a result,
    /// and one that left none, which names the status and both streams.
    #[cfg(unix)]
    #[test]
    fn a_gpu_check_that_ends_in_time_reports_what_it_always_reported() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-gpu-check-in-time");
        let root = paths.data_dir.join("in-time");
        fs::create_dir_all(&root)?;
        let source = root.join("source");
        fs::create_dir_all(&source)?;
        let timeout = std::time::Duration::from_mins(1);
        let json = r#"{"torch_version": "2.4.0", "torch_cuda_available": true, "device_count": 1, "devices": ["Fake GPU"]}"#;

        let python = plant_python(
            &root,
            &format!("#!/bin/sh\nprintf '%s' '{json}' > \"$2\"\n"),
        )?;
        let probe = probe_comfyui_within(&python, &source, None, timeout)?;
        assert!(probe.torch_cuda_available);
        assert_eq!(probe.devices, ["Fake GPU"]);

        let python = plant_python(
            &root,
            &format!("#!/bin/sh\nprintf '%s' '{json}' > \"$2\"\nexit 3\n"),
        )?;
        let probe = probe_comfyui_within(&python, &source, None, timeout)?;
        assert_eq!(probe.device_count, 1);

        let python = plant_python(
            &root,
            "#!/bin/sh\necho 'out line'\necho 'err line' >&2\nexit 3\n",
        )?;
        let error = probe_comfyui_within(&python, &source, None, timeout)
            .expect_err("a failed check with no result must be an error");
        let text = format!("{error:#}");
        assert!(
            text.contains("ComfyUI GPU check failed with status"),
            "{text}"
        );
        assert!(text.contains("stdout: out line"), "{text}");
        assert!(text.contains("stderr: err line"), "{text}");
        let leftovers: Vec<_> = fs::read_dir(&source)?.collect();
        assert!(leftovers.is_empty(), "the probe left files behind");
        Ok(())
    }

    /// The streams are pipes now, drained while the check runs: a check that
    /// writes far more than a pipe holds must still finish, not stall into its
    /// own deadline.
    #[cfg(unix)]
    #[test]
    fn a_gpu_check_that_writes_a_lot_is_not_held_by_its_own_output() -> Result<()> {
        let (_root, paths) = test_paths("comfyui-gpu-check-noisy");
        let root = paths.data_dir.join("noisy");
        fs::create_dir_all(&root)?;
        let source = root.join("source");
        fs::create_dir_all(&source)?;
        let json = r#"{"torch_version": "2.4.0", "torch_cuda_available": true, "device_count": 1, "devices": ["Fake GPU"]}"#;
        let python = plant_python(
            &root,
            &format!(
                "#!/bin/sh\nhead -c 2097152 /dev/zero | tr '\\0' x\nhead -c 2097152 /dev/zero | tr '\\0' y >&2\nprintf '%s' '{json}' > \"$2\"\n"
            ),
        )?;
        let (probe, took) = run_within_watchdog(std::time::Duration::from_mins(1), move || {
            probe_comfyui_within(&python, &source, None, std::time::Duration::from_secs(30))
        })
        .context("a noisy check did not finish")?;
        assert!(probe?.torch_cuda_available);
        assert!(took < std::time::Duration::from_secs(25), "{took:?}");
        Ok(())
    }

    #[test]
    fn the_gpu_check_deadline_override_is_whole_seconds_or_an_error() {
        use std::ffi::OsStr;
        assert_eq!(
            parse_gpu_check_timeout_override(None),
            Ok(GPU_CHECK_TIMEOUT)
        );
        assert_eq!(
            parse_gpu_check_timeout_override(Some(OsStr::new("3"))),
            Ok(Duration::from_secs(3))
        );
        for bad in ["", "0", "-1", "1.5", "soon", " 3"] {
            let error = parse_gpu_check_timeout_override(Some(OsStr::new(bad))).unwrap_err();
            assert!(
                error.contains(GPU_CHECK_TIMEOUT_OVERRIDE),
                "{bad:?}: {error}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_gpu_check_deadline_override_that_is_not_unicode_is_an_error() {
        use std::os::unix::ffi::OsStrExt;
        let error = parse_gpu_check_timeout_override(Some(std::ffi::OsStr::from_bytes(b"\xff")))
            .unwrap_err();
        assert!(error.contains("not Unicode"), "{error}");
    }

    /// A GPU check that finishes and reports no GPU stops `start` before
    /// anything is launched, and says no CPU mode was used. This is the
    /// check's other way to refuse, beside one that never returns.
    #[cfg(unix)]
    #[test]
    fn start_refuses_when_the_gpu_check_reports_no_gpu_and_starts_nothing() -> Result<()> {
        let (_root, paths, config, app_root) = reinstall_fixture("comfyui-start-no-gpu")?;
        plant_installable_release(&paths, &app_root)?;
        install(&paths, &config, reinstall_options(false))?;
        let manifest = load_manifest(&paths)?.context("manifest")?;
        // From now on the runtime's Python says torch sees no GPU.
        rocm_core::fake_executable::write_fake_executable(
            &manifest.python_executable,
            "#!/bin/sh\nprintf '%s' '{\"torch_version\": \"2.4.0\", \"torch_cuda_available\": false, \"device_count\": 0, \"devices\": []}' > \"$2\"\n",
        )?;

        let refused = start(
            &paths,
            ComfyUiStartOptions {
                host: "127.0.0.1".to_owned(),
                port: unused_local_port()?,
                no_open_browser: true,
            },
        )
        .expect_err("start must refuse when the GPU check reports no GPU");

        assert_eq!(
            format!("{refused:#}"),
            "ComfyUI cannot start because the AMD GPU check failed. No CPU mode was used."
        );
        assert!(!state_path(&paths).exists(), "start saved a run record");
        let logs = start_logs_folder_for_manifest(&manifest);
        let run_logs: Vec<_> = match fs::read_dir(&logs) {
            Ok(entries) => entries
                .filter_map(std::result::Result::ok)
                .map(|entry| entry.file_name())
                .filter(|name| name.to_string_lossy().starts_with("start-"))
                .collect(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error).context("the start logs folder could not be read"),
        };
        assert!(run_logs.is_empty(), "start began a run log: {run_logs:?}");
        Ok(())
    }

    /// The end-to-end harness looks for the run log `start` writes in the `logs`
    /// folder beside the install's `source` folder, as `start-<number>.log`
    /// (`comfyui_run_log_path` in `comfyui_steps.rs` and `run_logs_in` in
    /// `comfyui_gpu.rs`). This holds the product to that rule, so a change to
    /// where the log goes fails here and not only in a scenario that looks in
    /// the wrong place.
    #[test]
    fn the_run_log_is_a_start_log_in_the_logs_folder_beside_the_source_folder() {
        let (_root, paths) = test_paths("comfyui-run-log-folder");
        let manifest = test_manifest_with_source_url(&paths, "https://example.invalid/c.tar.gz");
        let logs = manifest
            .source_path
            .parent()
            .expect("the source folder has a parent")
            .join("logs");
        assert_eq!(start_logs_folder_for_manifest(&manifest), logs);
        let log = start_log_path_for_manifest(&manifest);
        assert_eq!(log.parent(), Some(logs.as_path()));
        let name = log.file_name().expect("a file name").to_string_lossy();
        assert!(
            name.starts_with("start-")
                && Path::new(name.as_ref())
                    .extension()
                    .is_some_and(|extension| extension == "log"),
            "{name}"
        );
    }
}
