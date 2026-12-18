// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Running `lemond` for the Lemonade engine: spawn, the environment it and Lemonade's CLI run
//! with, readiness and health polling, and the background relaunch of `serve-http`.
//!
//! `LemonadeProcessEnvironment` and `lemonade_process_environment_vars` are also what the
//! backend test run's probe environment is built from and resolved into (see
//! `record_backend_test_run` in the crate root). On Linux every `lemond` spawn refuses a host
//! older than the pinned build needs; `hide_child_console_window` keeps a child's console
//! window from opening on Windows.

use anyhow::{Context, Result, bail};
use rocm_core::{
    AppPaths, ManagedRuntimeEnvironment, RocmCliConfig, active_managed_therock_environment,
    format_http_base_url, http_get_text_with_auth, prepend_runtime_paths, runtime_is_linux,
    runtime_is_windows,
};
use rocm_engine_protocol::EngineRecipeHint;
use serde_json::Value;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::time::Duration;

use crate::ServeHttpRequest;
use crate::device_policy::device_policy_name;
use crate::install::LemonadeInstallManifest;
use crate::runtime_dir::{ParentRuntimeEnvironment, child_runtime_dir_var};
use crate::sdk_root::SdkOfferStatus;
use crate::state::{MAX_TAIL_READ, parse_http_endpoint, resolve_lemonade_model_ref};

const STARTUP_FAILURE_LOG_TAIL_LINES: usize = 80;

/// The variable `lemond` reads its API key from, and Lemonade's own CLI presents.
/// `lemonade_process_environment_vars` sets it and the backend install client
/// reads it, so both name it through this.
pub(crate) const LEMONADE_API_KEY_ENV: &str = "LEMONADE_API_KEY";

/// Longest line, in characters, of a child process's output quoted back to a
/// user in a failure.
///
/// Two failures quote untrusted child output: the readiness failure in
/// [`crate::direct_llama`], which quotes a server log's tail, and the backend
/// test run's refusal in [`crate::backend_probe`], which quotes what
/// `llama-server` printed. Both cap a line for the same reason -- a single line
/// whose length the child chose must not push the rest of the message (the
/// binary, the exit code, the fix to apply) off the screen -- so this is one
/// value rather than two that happen to agree.
/// `the_two_quoted_failures_cap_a_line_at_the_same_width` in
/// [`crate::backend_probe`] holds both quoting helpers to it.
pub(crate) const QUOTED_CHILD_OUTPUT_LINE_CHARS: usize = 300;

/// Environment variables to set on a child: a name and a value.
#[cfg(any(windows, test))]
type EnvironmentVars = Vec<(&'static str, OsString)>;

#[derive(Debug, Clone, Default)]
pub(crate) struct LemonadeProcessEnvironment {
    /// What `ROCM_PATH` is set to: the managed SDK's root, or a root staged for it
    /// (see [`crate::sdk_root`]).
    rocm_root: Option<PathBuf>,
    /// What offering the managed SDK came to: offered when `rocm_root` is a root
    /// Lemonade's own probe accepts, so it can reuse the SDK instead of
    /// downloading a ROCm runtime of its own; failed, with the reason, when the
    /// root could not be staged (`rocm_root` is then the SDK's own root). The
    /// install notice reports it.
    pub(crate) sdk_offer: SdkOfferStatus,
    pub(crate) path_entries: Vec<PathBuf>,
    pub(crate) library_entries: Vec<PathBuf>,
    pub(crate) gpu_indices: Vec<u32>,
}

fn windows_child_path(path: &Path) -> String {
    let raw = path.display().to_string();
    let normalized = raw.replace('\\', "/");
    let bytes = normalized.as_bytes();
    if bytes.len() >= 3 && bytes[0] == b'/' && bytes[1].is_ascii_alphabetic() && bytes[2] == b'/' {
        let drive = (bytes[1] as char).to_ascii_uppercase();
        let rest = normalized[3..].replace('/', "\\");
        return format!("{drive}:\\{rest}");
    }
    if bytes.len() == 2 && bytes[0] == b'/' && bytes[1].is_ascii_alphabetic() {
        let drive = (bytes[1] as char).to_ascii_uppercase();
        return format!("{drive}:\\");
    }
    raw
}

pub(crate) fn spawn_lemond(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
) -> Result<LemondChild> {
    spawn_lemond_with_parent(
        manifest,
        host,
        port,
        log_path,
        process_env,
        &ParentRuntimeEnvironment::current(),
        LogMode::Fresh,
    )
}

/// How a spawned `lemond` treats the service log it is given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LogMode {
    /// Start the log over: this is the serve's own server.
    Fresh,
    /// Keep what is there and append: a helper `lemond` (the one that pulls a
    /// model) shares the log of a server that already wrote the reason it is needed.
    Append,
}

/// `spawn_lemond` with the parent runtime environment supplied by the caller, so
/// tests need not read or create anything under the real user dirs. Every
/// spawn goes through here, so the host-library refusal below covers the
/// router serve and the helper `lemond` too.
pub(crate) fn spawn_lemond_with_parent(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
    log_mode: LogMode,
) -> Result<LemondChild> {
    #[cfg(target_os = "linux")]
    return spawn_lemond_on(
        &crate::host_libraries::probe_host_libraries(),
        crate::host_libraries::host_library_check_disabled(),
        manifest,
        host,
        port,
        log_path,
        process_env,
        parent,
        log_mode,
    );
    #[cfg(not(target_os = "linux"))]
    spawn_lemond_unchecked(
        manifest,
        host,
        port,
        log_path,
        process_env,
        parent,
        log_mode,
    )
}

/// [`spawn_lemond_with_parent`] on Linux, with the host's libraries and the
/// opt-out given so a test can drive the refusal on a host whose libraries are
/// new.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn spawn_lemond_on(
    host_libraries: &crate::host_libraries::HostLibraries,
    check_disabled: bool,
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
    log_mode: LogMode,
) -> Result<LemondChild> {
    refuse_lemond_on_too_old_host(manifest, host_libraries, check_disabled)?;
    spawn_lemond_unchecked(
        manifest,
        host,
        port,
        log_path,
        process_env,
        parent,
        log_mode,
    )
}

/// Refuse to start the pinned Linux `lemond` on a host whose glibc or OpenSSL
/// is older than it needs (see [`crate::host_libraries`]), rather than let it
/// exit with a loader error that reads as a readiness timeout.
///
/// Applies only to a tree of the pinned version: the recorded needs belong to
/// that archive, and a tree left by an older pin is replaced by the next
/// install, which runs the same check before downloading.
#[cfg(target_os = "linux")]
fn refuse_lemond_on_too_old_host(
    manifest: &LemonadeInstallManifest,
    host_libraries: &crate::host_libraries::HostLibraries,
    check_disabled: bool,
) -> Result<()> {
    if manifest.version != rocm_deps::LEMONADE_VERSION {
        return Ok(());
    }
    crate::host_libraries::refuse_if_host_too_old(
        &manifest.version,
        &crate::install::LINUX_LEMOND_NEEDS,
        host_libraries,
        "Lemonade was not started.",
        check_disabled,
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_lemond_unchecked(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
    log_mode: LogMode,
) -> Result<LemondChild> {
    #[cfg(windows)]
    if let Some(log_path) = log_path {
        let (args, vars) = windows_logged_start(manifest, host, port, process_env, parent)?;
        return spawn_lemond_logged(&manifest.lemond, &args, &vars, log_path);
    }

    let mut command = ProcessCommand::new(&manifest.lemond);
    command
        .arg(child_process_path(&manifest.runtime_dir))
        .arg("--host")
        .arg(host)
        .arg("--port")
        .arg(port.to_string())
        .stdin(Stdio::null());
    let vars = lemonade_process_environment_vars(process_env, parent)?;
    apply_environment_vars(&mut command, &vars);
    if let Some(log_path) = log_path {
        if let Some(log_dir) = log_path.parent() {
            fs::create_dir_all(log_dir)?;
        }
        let log = open_service_log(log_path, log_mode)?;
        command.stdout(Stdio::from(log.try_clone()?));
        command.stderr(Stdio::from(log));
    } else {
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    hide_child_console_window(&mut command);
    command
        .spawn()
        .with_context(|| format!("failed to start {}", manifest.lemond.display()))
        .map(LemondChild::Child)
}

/// The variables that name the managed SDK to `lemond`: the root, and the
/// directories put on `PATH` in front of the parent's.
#[cfg(any(windows, test))]
const SDK_VARS: [&str; 2] = ["ROCM_PATH", "PATH"];

/// `vars` without the ones that name the managed SDK ([`SDK_VARS`]).
///
/// A Windows `lemond` start that logs its output is given the rest of the
/// Lemonade environment, `HIP_VISIBLE_DEVICES` (GPU pinning) and
/// `LEMONADE_API_KEY` (how it is told to require a key), which it was given none
/// of before. It is not given the SDK. With `ROCM_PATH` set, `lemond` 2026.44.1
/// took the SDK as its ROCm runtime ("Explicitly-selected system ROCm") and
/// refused to load any model from the runtime directory the managed install
/// uses: "ROCm cannot run from this cache directory ... is 155 characters, but
/// this ROCm install needs it to be 117 or fewer". The Windows end-to-end job
/// for this change failed on that, and the same job without it, where `lemond`
/// started with the parent's environment, loaded the model. The start therefore
/// stays as it was for the SDK until that limit is understood; the start without
/// a log still applies the whole environment.
#[cfg(any(windows, test))]
fn without_sdk_vars(vars: EnvironmentVars) -> EnvironmentVars {
    vars.into_iter()
        .filter(|(name, _)| !SDK_VARS.contains(name))
        .collect()
}

/// The arguments and the environment a Windows `lemond` start that logs its
/// output runs with: the Lemonade environment the other start applies, less the
/// variables that name the managed SDK ([`without_sdk_vars`] says why).
#[cfg(any(windows, test))]
fn windows_logged_start(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<(Vec<String>, EnvironmentVars)> {
    let args = vec![
        child_process_path(&manifest.runtime_dir),
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
    ];
    let vars = without_sdk_vars(lemonade_process_environment_vars(process_env, parent)?);
    Ok((args, vars))
}

/// The variables in the form the Windows spawn helpers take them: a name and a
/// value that is a path only in being an `OsStr`. The helper builds the
/// child's environment block from the parent's plus these, replacing a variable
/// of the same name whatever its case.
///
/// The helper's parameter is `&Path` because it was written for path-valued
/// variables, and it writes each value with `Path::display()`, which is lossy
/// for text that is not valid Unicode. That does not matter for what reaches it
/// from here: `HIP_VISIBLE_DEVICES` is digits and commas, and `LEMONADE_API_KEY`
/// comes from `rocm_engine_protocol::resolve_endpoint_api_key`, a `String`, so
/// it is valid Unicode and prints unchanged. A value read from the environment
/// as an `OsString` (the `PATH` the SDK adds to, withheld on this start by
/// [`without_sdk_vars`]) could lose an unpaired surrogate, which is why this
/// conversion is not given one.
#[cfg(any(windows, test))]
fn windows_env_overrides<'a>(
    vars: &'a [(&'static str, OsString)],
) -> Vec<(&'static str, &'a Path)> {
    vars.iter()
        .map(|(name, value)| (*name, Path::new(value)))
        .collect()
}

/// Start `program` on Windows with its output going to `log_path` and `vars`
/// in its environment.
#[cfg(windows)]
fn spawn_lemond_logged(
    program: &Path,
    args: &[String],
    vars: &[(&'static str, OsString)],
    log_path: &Path,
) -> Result<LemondChild> {
    let pid = rocm_core::spawn_hidden_console_with_log(
        program,
        args,
        &windows_env_overrides(vars),
        log_path,
    )
    .with_context(|| format!("failed to start {}", program.display()))?;
    // Captured here, while the process is still the one that was just started,
    // so a later look can tell it from whatever may hold its PID by then. A
    // start-time that cannot be read (the child died in between) leaves the
    // identity unverifiable and the state reads best-effort, exactly as
    // `rocm_core::identity_state` documents for a record without one.
    Ok(LemondChild::Pid(rocm_core::ProcessIdentity::capture(pid)))
}

/// Open the service log in append mode, starting it over first for
/// [`LogMode::Fresh`]. The child writes
/// through this handle while this process appends its own lines (for example the
/// non-ROCm backend notice) through another; without `O_APPEND` the child's next
/// write would land at its own offset, on top of what was appended.
fn open_service_log(log_path: &Path, log_mode: LogMode) -> Result<fs::File> {
    if log_mode == LogMode::Fresh {
        fs::File::create(log_path)
            .with_context(|| format!("failed to create {}", log_path.display()))?;
    }
    fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(log_path)
        .with_context(|| format!("failed to open {}", log_path.display()))
}

/// What a readiness wait can see of the server process it is waiting on.
///
/// Shared by both waits -- the `lemonade status` poll here and the `/v1/models`
/// poll in [`crate::direct_llama`] -- because the question is the same one and
/// the answer has to read the same way in both failures: both report an exited
/// server's log tail through [`quoted_startup_log_tail`], so the untrusted
/// child log is sanitized identically whichever wait caught the failure.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ServerProcess {
    Running,
    /// The process ended; holds its status as [`describe_exit_status`] names it.
    Exited(String),
}

/// How an exited child is named in a failure: the exit code in decimal and in
/// hexadecimal, or the signal that killed it.
///
/// Hex is there because the Windows status codes that name a crash are
/// published that way and are unrecognisable otherwise: a user who searches
/// `0xC0000005` finds an access violation, and one who searches `-1073741819`
/// finds nothing (ROCMAI-545). The decimal stays because that is what the
/// shell, the service record and every other tool reports.
///
/// A signal has no exit code, and `ExitStatus`'s own text already names it
/// (`signal: 11 (SIGSEGV)`), so that is used unchanged.
pub(crate) fn describe_exit_status(status: &std::process::ExitStatus) -> String {
    status
        .code()
        .map_or_else(|| status.to_string(), describe_exit_code)
}

/// [`describe_exit_status`] for a code read without an `ExitStatus`, which is
/// how Windows reports the exit of a process this one did not fork.
pub(crate) fn describe_exit_code(code: i32) -> String {
    format!("exit code {code} (0x{:08X})", code.cast_unsigned())
}

/// How an exited `lemond` is named where its exit code cannot be read back.
///
/// Windows frees a process's record once it has exited and the last handle to
/// it is closed, and `spawn_windows_no_inherit` closes the one `CreateProcessW`
/// returned as soon as the spawn is done -- deliberately, because a detached
/// child outlives this process. So the exit *code* of a [`LemondChild::Pid`] is
/// gone by the time anything asks, and what remains is the fact of the exit,
/// which is what the readiness wait needs: it ends the wait at once instead of
/// sitting out two minutes against a server that is not there (ROCMAI-545). The
/// code, where a start-up crash produces one, is in the service log the failure
/// quotes.
#[cfg(any(windows, test))]
const DETACHED_EXIT_UNREADABLE: &str =
    "exit status unavailable: Windows released the process record";

/// [`DETACHED_EXIT_UNREADABLE`] for a PID that is live but provably belongs to
/// a different process than the one that was spawned.
#[cfg(any(windows, test))]
const DETACHED_EXIT_RECYCLED: &str =
    "exit status unavailable: the process id now names an unrelated process";

/// What a readiness wait should make of the identity verdict for a `lemond`
/// this process holds nothing but a PID for.
///
/// Split out of the Windows arm of [`LemondChild::state`] so the decision runs
/// on every lane, as [`rocm_core::classify_open_failure`]'s own split does: the
/// three answers below are each a real Windows state (a process gone, a PID
/// taken over, a process this account may not open) and none of them can be
/// staged on the lane the engine's tests run on.
///
/// Only [`rocm_core::IdentityState::Indeterminate`] keeps the old conservatism:
/// a process that could neither be confirmed nor refuted is left to the
/// readiness probe and the timeout, because reporting an exit nobody observed
/// would end a serve that is merely slow. The other three are observations:
/// `Gone` is the kernel saying the PID has no live process, and `Recycled` is
/// it saying the live one is not ours -- which means ours exited, since a PID
/// is not handed on while its process lives.
#[cfg(any(windows, test))]
fn detached_server_state(identity: rocm_core::IdentityState) -> ServerProcess {
    match identity {
        rocm_core::IdentityState::Matches | rocm_core::IdentityState::Indeterminate => {
            ServerProcess::Running
        }
        rocm_core::IdentityState::Gone => {
            ServerProcess::Exited(DETACHED_EXIT_UNREADABLE.to_owned())
        }
        rocm_core::IdentityState::Recycled => {
            ServerProcess::Exited(DETACHED_EXIT_RECYCLED.to_owned())
        }
    }
}

pub(crate) enum LemondChild {
    Child(std::process::Child),
    /// A Windows `lemond` started through `spawn_hidden_console_with_log`,
    /// which hands back a bare PID rather than a `Child`.
    ///
    /// The whole identity rather than the PID: no handle to the process is held
    /// (see [`DETACHED_EXIT_UNREADABLE`]), so the PID on its own stops meaning
    /// this process the moment it exits, and Windows recycles PIDs. The
    /// start-time captured at the spawn is what still tells the two apart
    /// afterwards, and it is the same identity `crate::state::terminate_pid`
    /// documents a bare PID as lacking.
    #[cfg(windows)]
    Pid(rocm_core::ProcessIdentity),
}

impl LemondChild {
    pub(crate) fn id(&self) -> u32 {
        match self {
            Self::Child(child) => child.id(),
            #[cfg(windows)]
            Self::Pid(identity) => identity.pid,
        }
    }

    /// Whether this child is still running, for a readiness wait that must not
    /// sit out its whole timeout against a server that is already gone.
    ///
    /// Bounded on both arms: `try_wait` does not block, and the Windows arm
    /// asks the identity rather than waiting on the PID. Nothing here may call
    /// [`rocm_core::wait_for_process_exit`] -- that opens the PID and waits with
    /// no timeout, so against a PID an unrelated process has taken over it
    /// would block the readiness poll forever on a stranger.
    pub(crate) fn state(&mut self) -> ServerProcess {
        match self {
            Self::Child(child) => match child.try_wait() {
                Ok(Some(status)) => ServerProcess::Exited(describe_exit_status(&status)),
                Ok(None) | Err(_) => ServerProcess::Running,
            },
            #[cfg(windows)]
            Self::Pid(identity) => detached_server_state(rocm_core::identity_state(identity)),
        }
    }

    pub(crate) fn wait(&mut self) -> Result<LemondExitStatus> {
        match self {
            Self::Child(child) => {
                let status = child.wait().context("failed waiting for Lemonade server")?;
                Ok(LemondExitStatus {
                    success: status.success(),
                    description: describe_exit_status(&status),
                })
            }
            // The identity is checked before the wait, and for the same reason
            // the readiness poll never waits at all: `wait_for_process_exit`
            // opens the PID and waits with `INFINITE`, so a PID that has been
            // handed on would hold this until that unrelated process ended. A
            // process already confirmed gone is not waited on either -- there is
            // nothing left to wait for, and its code went with its record.
            //
            // The window this leaves open, stated rather than implied: the
            // check and the open are two syscalls, and `wait_for_process_exit`
            // opens the bare PID without re-reading the start time. A server
            // that exits between them, on a Windows that then hands its PID to
            // something else, is waited on as that stranger and reports its exit
            // code. It is not closed here because closing it needs a handle held
            // from the spawn, which this arm exists precisely because it does not
            // have (`spawn_hidden_console_with_log` returns a PID). The exposure
            // is two back-to-back syscalls rather than the process's whole
            // lifetime, which is what it was before, and it is confined to this
            // one-shot `wait()`: `state()` above re-asks the identity every poll
            // and so corrects itself.
            #[cfg(windows)]
            Self::Pid(identity) => match rocm_core::identity_state(identity) {
                rocm_core::IdentityState::Matches | rocm_core::IdentityState::Indeterminate => {
                    let code = rocm_core::wait_for_process_exit(identity.pid)?;
                    Ok(LemondExitStatus {
                        success: code == 0,
                        description: describe_exit_code(code.cast_signed()),
                    })
                }
                gone => Ok(LemondExitStatus {
                    success: false,
                    description: match detached_server_state(gone) {
                        ServerProcess::Exited(status) => status,
                        // Unreachable: `gone` here is `Gone` or `Recycled`
                        // only -- the arm above takes `Matches` and
                        // `Indeterminate` -- and `detached_server_state` maps
                        // both of those to `Exited`. Exhaustiveness forces the
                        // arm to exist; it is not a case that can occur, and
                        // the fallback below is only so this stays total
                        // without a panic in a stop path.
                        ServerProcess::Running => DETACHED_EXIT_UNREADABLE.to_owned(),
                    },
                }),
            },
        }
    }
}

pub(crate) struct LemondExitStatus {
    success: bool,
    description: String,
}

impl LemondExitStatus {
    #[cfg(test)]
    pub(crate) fn for_test(success: bool, description: &str) -> Self {
        Self {
            success,
            description: description.to_owned(),
        }
    }

    pub(crate) const fn success(&self) -> bool {
        self.success
    }
}

impl std::fmt::Display for LemondExitStatus {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.description)
    }
}

#[cfg(windows)]
pub(crate) fn hide_child_console_window(command: &mut ProcessCommand) {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub(crate) const fn hide_child_console_window(_command: &mut ProcessCommand) {}

fn child_process_path(path: &Path) -> String {
    if runtime_is_windows() {
        windows_child_path(path)
    } else {
        path.display().to_string()
    }
}

pub(crate) fn lemonade_process_environment() -> Result<LemonadeProcessEnvironment> {
    let paths = AppPaths::discover()?;
    let config = RocmCliConfig::load(&paths).unwrap_or_default();
    let Some(env) = active_managed_therock_environment(&paths, &config)? else {
        return Ok(LemonadeProcessEnvironment::default());
    };
    Ok(process_environment_for(
        &crate::install::lemonade_root(&paths, None),
        env,
        runtime_is_windows(),
    ))
}

/// The Lemonade process environment for the active managed runtime `env`,
/// offering its SDK to Lemonade as the ROCm runtime to use ([`crate::sdk_root`]).
///
/// A root that cannot be staged is not an error: `ROCM_PATH` is then the SDK's own
/// root, which is what it was before the SDK was offered, and the reason is kept in
/// `sdk_offer` for the install notice. Printing it here would repeat it for
/// every environment built, and would claim a download in places (a server start)
/// where none follows.
fn process_environment_for(
    lemonade_root: &Path,
    env: ManagedRuntimeEnvironment,
    windows: bool,
) -> LemonadeProcessEnvironment {
    let (rocm_root, sdk_offer) = match env.rocm_root {
        None => (None, SdkOfferStatus::NotOffered),
        Some(sdk_root) => {
            match crate::sdk_root::offer_sdk(
                lemonade_root,
                &sdk_root,
                &env.library_entries,
                windows,
            ) {
                Ok(offer) => (
                    Some(offer.rocm_root),
                    offer
                        .offered
                        .map_or(SdkOfferStatus::NotOffered, SdkOfferStatus::Offered),
                ),
                Err(error) => (Some(sdk_root), SdkOfferStatus::Failed(format!("{error:#}"))),
            }
        }
    };
    LemonadeProcessEnvironment {
        rocm_root,
        sdk_offer,
        path_entries: env.path_entries,
        library_entries: env.library_entries,
        gpu_indices: Vec::new(),
    }
}

/// Apply the Lemonade process environment to `command`, with the parent runtime
/// environment supplied by the caller so a test can confine what is read and created.
pub(crate) fn apply_lemonade_process_environment_with_parent(
    command: &mut ProcessCommand,
    env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<()> {
    let vars = lemonade_process_environment_vars(env, parent)?;
    apply_environment_vars(command, &vars);
    Ok(())
}

/// Apply an already-resolved variable set. Callers that spawn repeatedly (the
/// readiness poll) resolve once and reuse, so preparing the runtime directory
/// does not repeat its syscalls on every attempt.
pub(crate) fn apply_environment_vars(
    command: &mut ProcessCommand,
    vars: &[(&'static str, OsString)],
) {
    for (key, value) in vars {
        command.env(key, value);
    }
}

pub(crate) fn lemonade_process_environment_vars(
    env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<Vec<(&'static str, OsString)>> {
    let mut vars = Vec::new();
    if let Some(rocm_root) = env.rocm_root.as_ref() {
        vars.push(("ROCM_PATH", rocm_root.as_os_str().to_owned()));
    }
    if let Some(runtime_dir) = child_runtime_dir_var(parent)? {
        vars.push(runtime_dir);
    }
    let mut path_entries = env.path_entries.clone();
    if runtime_is_windows() {
        path_entries.extend(env.library_entries.iter().cloned());
    }
    if let Some(path) = prepend_runtime_paths(&path_entries, std::env::var_os("PATH"))? {
        vars.push(("PATH", path));
    }
    if runtime_is_linux()
        && let Some(ld_library_path) =
            prepend_runtime_paths(&env.library_entries, std::env::var_os("LD_LIBRARY_PATH"))?
    {
        vars.push(("LD_LIBRARY_PATH", ld_library_path));
    }
    if let Some(csv) = rocm_engine_protocol::gpu_indices_to_csv(&env.gpu_indices) {
        vars.push(("HIP_VISIBLE_DEVICES", OsString::from(csv)));
    }
    // When `rocm serve` protects a public endpoint, the key arrives via
    // `ROCM_SERVE_API_KEY[_FILE]`. Lemonade's server gates /api,/v0,/v1 on
    // `LEMONADE_API_KEY`, and its own CLI clients (used here for the readiness
    // `status` probe) auto-present the same env var — so translating it once here
    // both secures the server and keeps our readiness checks authenticated.
    if let Some(api_key) = rocm_engine_protocol::resolve_endpoint_api_key() {
        vars.push((LEMONADE_API_KEY_ENV, OsString::from(api_key)));
    }
    Ok(vars)
}

pub(crate) fn wait_for_lemonade_cli_status(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    timeout: Duration,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    server: &mut dyn FnMut() -> ServerProcess,
) -> Result<()> {
    wait_for_lemonade_cli_status_with_parent(
        manifest,
        host,
        port,
        timeout,
        log_path,
        process_env,
        &ParentRuntimeEnvironment::current(),
        server,
    )
}

/// `wait_for_lemonade_cli_status` with the parent runtime environment supplied by
/// the caller, so tests need not read or create anything under the real user dirs.
///
/// `server` reports whether the `lemond` this is waiting on is still running.
/// Without it the wait had no way to tell a server that is still starting from
/// one that died at the first instruction, and sat out its whole timeout
/// either way -- two minutes for the serve path, with the exit code nowhere in
/// the failure (ROCMAI-545). A server that is gone ends the wait at once, with
/// its status and the log it left.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_for_lemonade_cli_status_with_parent(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    timeout: Duration,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
    server: &mut dyn FnMut() -> ServerProcess,
) -> Result<()> {
    let start = std::time::Instant::now();
    let mut last_status = None;
    // Resolved once: the poll runs twice a second, and resolving also prepares
    // the child's runtime directory on disk.
    let env_vars = lemonade_process_environment_vars(process_env, parent)?;
    while start.elapsed() < timeout {
        let mut command = ProcessCommand::new(&manifest.lemonade);
        command
            .arg("--host")
            .arg(host)
            .arg("--port")
            .arg(port.to_string())
            .arg("status")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        apply_environment_vars(&mut command, &env_vars);
        hide_child_console_window(&mut command);
        match command.status() {
            Ok(status) if status.success() => return Ok(()),
            Ok(status) => last_status = Some(status.to_string()),
            Err(error) => last_status = Some(error.to_string()),
        }
        // Asked after the probe, not before it: a server that answered on its
        // way out has still become ready, and the probe above is what decides
        // that. Only once it has not answered does the server's own state get
        // to end the wait.
        if let ServerProcess::Exited(status) = server() {
            bail!(
                "Lemonade server did not become ready: the server exited ({status}) before it \
                 answered (last readiness check: {}); {}",
                last_status.unwrap_or_else(|| "not checked".to_owned()),
                quoted_startup_log_tail(log_path, STARTUP_FAILURE_LOG_TAIL_LINES)
            );
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    let startup_log_summary = quoted_startup_log_tail(log_path, STARTUP_FAILURE_LOG_TAIL_LINES);
    bail!(
        "Lemonade server did not become ready: {}; {}",
        last_status.unwrap_or_else(|| "not checked".to_owned()),
        startup_log_summary
    )
}

pub(crate) fn summarize_startup_log_tail(log_path: Option<&Path>, limit: usize) -> String {
    let Some(log_path) = log_path else {
        return "no Lemonade startup log path was configured".to_owned();
    };
    if !log_path.is_file() {
        return format!("Lemonade startup log not found at {}", log_path.display());
    }
    match rocm_core::tail_lines(log_path, limit, MAX_TAIL_READ) {
        Ok(lines) if lines.is_empty() => {
            format!("Lemonade startup log {} is empty", log_path.display())
        }
        Ok(lines) => format!(
            "Lemonade startup log tail ({}):\n{}",
            log_path.display(),
            lines.join("\n")
        ),
        Err(error) => format!(
            "failed to read Lemonade startup log {}: {error}",
            log_path.display()
        ),
    }
}

/// [`summarize_startup_log_tail`], sanitized for a failure message exactly as
/// [`backend_probe`](crate::backend_probe)'s `quoted_output` sanitizes a probe
/// run's output, and for the same reason: the log is the child's own and
/// therefore untrusted (a server prints model-file metadata, and a progress
/// bar, at load). Each line is reduced to its last non-blank `\r`-delimited
/// frame, stripped of whole terminal escape sequences via
/// [`rocm_core::strip_terminal_control_sequences`], and capped at
/// [`QUOTED_CHILD_OUTPUT_LINE_CHARS`].
///
/// Both of this crate's readiness waits read a startup log this way -- this
/// one, for the `lemonade status` poll, and
/// [`crate::direct_llama::quoted_log_tail`], for the `/v1/models` poll, which
/// calls this with its own line limit rather than re-implementing the
/// sanitizing.
pub(crate) fn quoted_startup_log_tail(log_path: Option<&Path>, limit: usize) -> String {
    summarize_startup_log_tail(log_path, limit)
        .lines()
        .map(|line| {
            let frame = line
                .rsplit('\r')
                .find(|part| !part.trim().is_empty())
                .unwrap_or(line);
            rocm_core::strip_terminal_control_sequences(frame)
                .chars()
                .take(QUOTED_CHILD_OUTPUT_LINE_CHARS)
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn lemonade_pull_args(host: &str, port: u16, checkpoint_ref: &str) -> Vec<String> {
    vec![
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "pull".to_owned(),
        checkpoint_ref.to_owned(),
    ]
}

/// Download a canonical Hugging Face checkpoint (`owner/repo:variant`) through Lemonade
/// so its GGUF lands in the HF hub cache. Runs non-interactively, so a `:variant` is
/// required — a bare `owner/repo` triggers Lemonade's interactive variant menu, which
/// cannot be answered here.
/// The parent runtime environment is supplied by the caller (production passes
/// `ParentRuntimeEnvironment::current()`), so tests need not read or create anything
/// under the real user dirs.
pub(crate) fn run_lemonade_pull_with_parent(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    checkpoint_ref: &str,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<()> {
    let mut command = ProcessCommand::new(&manifest.lemonade);
    command
        .args(lemonade_pull_args(host, port, checkpoint_ref))
        .stdin(Stdio::null());
    if let Some(log_path) = log_path {
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("failed to open {}", log_path.display()))?;
        command.stdout(Stdio::from(log.try_clone()?));
        command.stderr(Stdio::from(log));
    } else {
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    let vars = lemonade_process_environment_vars(process_env, parent)?;
    apply_environment_vars(&mut command, &vars);
    hide_child_console_window(&mut command);
    let status = command
        .status()
        .with_context(|| format!("failed to run {}", manifest.lemonade.display()))?;
    if !status.success() {
        bail!("Lemonade pull of `{checkpoint_ref}` failed with status {status}");
    }
    Ok(())
}

/// Load a model through the Lemonade CLI. The parent runtime environment is supplied
/// by the caller (production passes `ParentRuntimeEnvironment::current()`), so tests
/// need not read or create anything under the real user dirs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_lemonade_model_load_with_parent(
    manifest: &LemonadeInstallManifest,
    host: &str,
    port: u16,
    model_ref: &str,
    backend: &str,
    engine_recipe: Option<&EngineRecipeHint>,
    log_path: Option<&Path>,
    process_env: &LemonadeProcessEnvironment,
    parent: &ParentRuntimeEnvironment,
) -> Result<()> {
    let mut command = ProcessCommand::new(&manifest.lemonade);
    command
        .args(lemonade_model_load_args(
            host,
            port,
            model_ref,
            backend,
            engine_recipe,
        ))
        .stdin(Stdio::null());
    if let Some(log_path) = log_path {
        let log = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .with_context(|| format!("failed to open {}", log_path.display()))?;
        command.stdout(Stdio::from(log.try_clone()?));
        command.stderr(Stdio::from(log));
    } else {
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    }
    let vars = lemonade_process_environment_vars(process_env, parent)?;
    apply_environment_vars(&mut command, &vars);
    hide_child_console_window(&mut command);
    let status = command
        .status()
        .with_context(|| format!("failed to run {}", manifest.lemonade.display()))?;
    if !status.success() {
        bail!("Lemonade model load failed with status {status}");
    }
    Ok(())
}

/// Whether `/v1/models` advertises `model_ref` as ready to serve on GPU. A stock
/// `llama-server` (direct-serve) entry has no `recipe_options` and is accepted by name,
/// since the direct-serve path only runs GPU backends. A Lemonade-router entry carries
/// `recipe_options`, so its `llamacpp_backend` must match — this keeps a merely
/// registered-but-unloaded model (empty `recipe_options`) from reading as ready.
pub(crate) fn models_payload_has_ready_model(
    value: &Value,
    model_ref: &str,
    backend: &str,
) -> bool {
    value
        .get("data")
        .or_else(|| value.get("models"))
        .and_then(Value::as_array)
        .is_some_and(|models| {
            models.iter().any(|model| {
                let name_matches = ["id", "model", "name"]
                    .into_iter()
                    .filter_map(|field| model.get(field).and_then(Value::as_str))
                    .any(|loaded| model_names_match(loaded, model_ref));
                name_matches && model_reports_ready_backend(model, backend)
            })
        })
}

/// A `/v1/models` entry is servable on GPU when it carries no `recipe_options` (a stock
/// `llama-server` direct-serve entry — GPU-only by construction) or its reported
/// `llamacpp_backend` matches the expected backend.
fn model_reports_ready_backend(model: &Value, backend: &str) -> bool {
    match model.get("recipe_options") {
        None => true,
        Some(options) => options
            .get("llamacpp_backend")
            .and_then(Value::as_str)
            .is_some_and(|loaded| lemonade_backend_matches(loaded, backend)),
    }
}

pub(crate) fn lemonade_model_load_args(
    host: &str,
    port: u16,
    model_ref: &str,
    backend: &str,
    engine_recipe: Option<&EngineRecipeHint>,
) -> Vec<String> {
    let mut args = vec![
        "--host".to_owned(),
        host.to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "load".to_owned(),
        model_ref.to_owned(),
        "--llamacpp".to_owned(),
        backend.to_owned(),
        "--save-options".to_owned(),
    ];
    if let Some(engine_recipe) = engine_recipe {
        let (context_size, llamacpp_flags) = split_context_size_flag(&engine_recipe.required_flags);
        if let Some(context_size) = context_size {
            args.extend(["--ctx-size".to_owned(), context_size]);
        }
        if !llamacpp_flags.is_empty() {
            args.extend(["--llamacpp-args".to_owned(), llamacpp_flags.join(" ")]);
        }
    }
    args
}

/// Separate a recipe's `--ctx-size N` from the rest of its flags.
///
/// Lemonade owns the context size: `lemonade load` has its own `--ctx-size`,
/// and without it the router auto-tunes the value (it resolved to 4096 on a
/// Vega iGPU for a 4B model, less than the assistant's own prompt). A
/// `--ctx-size` inside `--llamacpp-args` would be a second, conflicting
/// source, so the recipe's value goes to the option Lemonade reads and only
/// the remaining flags are passed through to llama-server. The `--ctx-size=N`
/// spelling is accepted too.
///
/// Only a value that parses as a count is taken, in either spelling. A
/// `--ctx-size` that names anything else is left in place for llama-server to
/// reject rather than guessed at: last in the list with nothing after it,
/// `--ctx-size=` with nothing or nonsense after the `=`, or followed by a token
/// that is not a number. The last is why the next token is inspected and not
/// merely counted — swallowing it would send Lemonade `--ctx-size --temperature`
/// and hand llama-server the orphaned `0.5`. The test is that the token parses
/// as a count, not that it lacks a leading `--`: llama-server's short flags
/// (`-ngl`, `-fa`, `-b`, `-np`) carry a single dash and would otherwise be
/// swallowed by the same mistake in a different spelling. The two spellings are
/// held to the same test deliberately — a `--ctx-size=-1` taken as a value would
/// reach `lemonade load` as one *and* leave
/// [`crate::context_size::recipe_pins_context`] true, so the host sizing would
/// stand down for a window the recipe never actually named. Everything left in
/// place leaves that predicate false, so the sizing still runs.
///
/// `-c`, llama-server's short spelling, is not recognized in either form; no
/// catalog recipe uses it, and validating flag spellings at catalog-load time is
/// the place to close that rather than a second spelling here.
pub(crate) fn split_context_size_flag(flags: &[String]) -> (Option<String>, Vec<&str>) {
    let mut context_size = None;
    let mut rest = Vec::with_capacity(flags.len());
    let mut iter = flags.iter().map(String::as_str).peekable();
    while let Some(flag) = iter.next() {
        if let Some(value) = flag.strip_prefix("--ctx-size=") {
            if value.parse::<u64>().is_ok() {
                context_size = Some(value.to_owned());
            } else {
                rest.push(flag);
            }
        } else if flag == "--ctx-size"
            && iter.peek().is_some_and(|next| next.parse::<u64>().is_ok())
        {
            context_size = iter.next().map(str::to_owned);
        } else {
            rest.push(flag);
        }
    }
    (context_size, rest)
}

fn query_health_json(host: &str, port: u16) -> Result<Value> {
    let endpoint = format_http_base_url(host, port);
    let endpoint_api_key = rocm_engine_protocol::resolve_endpoint_api_key();
    let body = http_get_text_with_auth(
        &endpoint,
        "/v1/health",
        endpoint_api_key.as_deref(),
        Duration::from_secs(3),
    )
    .with_context(|| format!("failed to query Lemonade health at {endpoint}/v1/health"))?;
    serde_json::from_str(&body).context("failed to parse Lemonade health JSON")
}

pub(crate) fn query_loaded_model_endpoint(
    endpoint_url: &str,
    model_ref: &str,
    backend: &str,
) -> Result<bool> {
    let (host, port) = parse_http_endpoint(endpoint_url)
        .with_context(|| format!("unsupported endpoint URL `{endpoint_url}`"))?;
    // Lemonade's router reports readiness via `/v1/health` (`all_models_loaded`). The
    // direct-serve path runs a stock `llama-server` that has no such field, and instead
    // advertises the model in `/v1/models`; fall back to that (name + backend) so both
    // serving modes are recognized as ready.
    if let Ok(health) = query_health_json(&host, port)
        && health_has_loaded_model(&health, model_ref, backend)
    {
        return Ok(true);
    }
    let endpoint = format_http_base_url(&host, port);
    let endpoint_api_key = rocm_engine_protocol::resolve_endpoint_api_key();
    let body = http_get_text_with_auth(
        &endpoint,
        "/v1/models",
        endpoint_api_key.as_deref(),
        Duration::from_secs(3),
    )
    .with_context(|| format!("failed to query Lemonade models at {endpoint}/v1/models"))?;
    let models =
        serde_json::from_str::<Value>(&body).context("failed to parse Lemonade /v1/models JSON")?;
    Ok(models_payload_has_ready_model(&models, model_ref, backend))
}

/// Post-load smoke test: the freshly loaded model must actually complete a chat
/// request. Deliberately stricter than the readiness probe — only a `200` counts,
/// so a refusal (wrong model name, unsupported request) fails the serve instead
/// of being reported as a working service.
pub(crate) fn query_chat_smoke_endpoint(host: &str, port: u16, model_ref: &str) -> Result<bool> {
    let status = rocm_core::openai_chat_completion_status(
        &format_http_base_url(host, port),
        model_ref,
        rocm_engine_protocol::resolve_endpoint_api_key().as_deref(),
        rocm_core::INFERENCE_PROBE_TIMEOUT,
    )?;
    Ok(status == 200)
}

fn health_has_loaded_model(health: &Value, model_ref: &str, backend: &str) -> bool {
    let model_ref = model_ref.trim();
    if model_ref.is_empty() {
        return false;
    }
    health
        .get("all_models_loaded")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|model| {
            let name_matches = ["model_name", "id", "name"]
                .into_iter()
                .filter_map(|field| model.get(field).and_then(Value::as_str))
                .any(|loaded| model_names_match(loaded, model_ref));
            let backend_matches = model
                .get("recipe_options")
                .and_then(|options| options.get("llamacpp_backend"))
                .and_then(Value::as_str)
                .is_some_and(|loaded| lemonade_backend_matches(loaded, backend));
            name_matches && backend_matches
        })
}

pub(crate) fn model_names_match(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
        || resolve_lemonade_model_ref(left).eq_ignore_ascii_case(&resolve_lemonade_model_ref(right))
}

fn lemonade_backend_matches(value: &str, backend: &str) -> bool {
    value
        .trim()
        .to_ascii_lowercase()
        .starts_with(&backend.to_ascii_lowercase())
}

pub(crate) fn serve_http_command_args(request: &ServeHttpRequest) -> Result<Vec<String>> {
    let mut args = vec![
        "serve-http".to_owned(),
        request.service_id.clone(),
        request.model_ref.clone(),
        "--host".to_owned(),
        request.host.clone(),
        "--port".to_owned(),
        request.port.to_string(),
        "--device-policy".to_owned(),
        device_policy_name(&request.device_policy).to_owned(),
        "--state-path".to_owned(),
        request.state_path.display().to_string(),
    ];
    if let Some(runtime_id) = request.runtime_id.as_deref() {
        args.extend(["--runtime-id".to_owned(), runtime_id.to_owned()]);
    }
    if let Some(env_id) = request.env_id.as_deref() {
        args.extend(["--env-id".to_owned(), env_id.to_owned()]);
    }
    if let Some(log_path) = request.log_path.as_ref() {
        args.extend(["--log-path".to_owned(), log_path.display().to_string()]);
    }
    if let Some(csv) = rocm_engine_protocol::gpu_indices_to_csv(&request.gpu_indices) {
        args.extend(["--gpu".to_owned(), csv]);
    }
    if let Some(engine_recipe) = request.engine_recipe.as_ref() {
        args.extend([
            "--engine-recipe-json".to_owned(),
            serde_json::to_string(engine_recipe)
                .context("failed to serialize the engine recipe for serve-http")?,
        ]);
    }
    Ok(args)
}

#[cfg(windows)]
pub(crate) fn spawn_serve_http_background(
    current_exe: &Path,
    serve_args: &[String],
) -> Result<u32> {
    rocm_core::spawn_detached_no_inherit(current_exe, serve_args, &[])
        .context("failed to launch Lemonade serve-http background process")
}

#[cfg(not(windows))]
pub(crate) fn spawn_serve_http_background(
    current_exe: &Path,
    serve_args: &[String],
) -> Result<u32> {
    let child = ProcessCommand::new(current_exe)
        .args(serve_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to launch Lemonade serve-http background process")?;
    Ok(child.id())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_MODEL;
    // Used by the Linux-only staging test, so unused (and denied) on other hosts.
    #[cfg(target_os = "linux")]
    use crate::sdk_root::OfferedSdk;
    use rocm_engine_protocol::DevicePolicy;
    use serde_json::json;

    fn test_manifest() -> LemonadeInstallManifest {
        LemonadeInstallManifest {
            env_id: "lemonade-embeddable-test".to_owned(),
            version: "test".to_owned(),
            runtime_dir: PathBuf::from("rt"),
            lemond: PathBuf::from("rt").join("lemond"),
            lemonade: PathBuf::from("rt").join("lemonade"),
            backend_recipe: "llamacpp".to_owned(),
            backend_name: "rocm".to_owned(),
            installed_at_unix_ms: 0,
        }
    }

    /// A `lemond` stand-in that records it was started, in a fresh directory.
    #[cfg(target_os = "linux")]
    fn marker_lemond(version: &str) -> (tempfile::TempDir, LemonadeInstallManifest, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("started");
        let lemond = dir.path().join("lemond");
        fs::write(
            &lemond,
            format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&lemond, fs::Permissions::from_mode(0o755)).unwrap();
        let manifest = LemonadeInstallManifest {
            version: version.to_owned(),
            runtime_dir: dir.path().to_path_buf(),
            lemond,
            ..test_manifest()
        };
        (dir, manifest, marker)
    }

    /// Start the stand-in through `spawn_lemond`'s Linux path, with the host's
    /// libraries given rather than probed.
    ///
    /// A script written a moment ago can fail to exec with `ETXTBSY` when
    /// another test thread forks while the write handle is still open; that,
    /// and only that, is retried.
    #[cfg(target_os = "linux")]
    fn start_on(
        manifest: &LemonadeInstallManifest,
        host_libraries: &crate::host_libraries::HostLibraries,
        check_disabled: bool,
    ) -> Result<()> {
        let mut attempts = 0;
        let parent_root = tempfile::tempdir().unwrap();
        let mut child = loop {
            match spawn_lemond_on(
                host_libraries,
                check_disabled,
                manifest,
                "127.0.0.1",
                1,
                None,
                &LemonadeProcessEnvironment::default(),
                &ParentRuntimeEnvironment::rooted_at(parent_root.path()),
                LogMode::Fresh,
            ) {
                Err(error)
                    if attempts < 50
                        && error.chain().any(|cause| {
                            cause
                                .downcast_ref::<std::io::Error>()
                                .and_then(std::io::Error::raw_os_error)
                                == Some(libc::ETXTBSY)
                        }) =>
                {
                    attempts += 1;
                    std::thread::sleep(Duration::from_millis(10));
                }
                result => break result?,
            }
        };
        child.wait()?;
        Ok(())
    }

    /// Host libraries as a test writes them: a version, or `missing` for a
    /// library the loader cache does not list.
    #[cfg(target_os = "linux")]
    fn libraries(glibc: &str, openssl: &str) -> crate::host_libraries::HostLibraries {
        use crate::host_libraries::{HostLibrary, LibVersion};
        let library = |text: &str| match text {
            "missing" => HostLibrary::Missing,
            text => HostLibrary::Version(LibVersion::parse(text).unwrap()),
        };
        crate::host_libraries::HostLibraries {
            glibc: library(glibc),
            openssl: library(openssl),
        }
    }

    /// On a host older than the pinned `lemond` needs (Ubuntu 20.04: glibc 2.31
    /// and OpenSSL 1.1 only), the refusal names what each short library needs
    /// and what the host has, says `lemond` was not started, and it really was
    /// not: the stand-in never ran.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_pinned_lemond_is_not_started_on_a_host_with_too_old_libraries() {
        let (_dir, manifest, marker) = marker_lemond(rocm_deps::LEMONADE_VERSION);
        let error = start_on(&manifest, &libraries("2.31", "missing"), false)
            .expect_err("a host older than the pinned lemond needs is refused")
            .to_string();
        let needs = &crate::install::LINUX_LEMOND_NEEDS;
        for expected in [
            format!(
                "glibc {} or newer (this host's libc.so.6 provides up to GLIBC_2.31)",
                needs.glibc
            ),
            format!(
                "OpenSSL {} or newer (this host's loader cache has no libssl.so.3)",
                needs.openssl
            ),
            format!("the Lemonade {} server", rocm_deps::LEMONADE_VERSION),
        ] {
            assert!(error.contains(&expected), "missing `{expected}`: {error}");
        }
        assert!(
            error.contains("Lemonade was not started. If this host provides"),
            "{error}"
        );
        assert!(!marker.exists(), "lemond ran despite the refusal");
    }

    /// The other rows: a host that meets the needs starts `lemond`, and so does
    /// a tree of another version, whose needs this pin does not record.
    #[cfg(target_os = "linux")]
    #[test]
    fn lemond_starts_on_a_new_enough_host_and_for_a_tree_of_another_version() {
        let needs = &crate::install::LINUX_LEMOND_NEEDS;
        let (_dir, manifest, marker) = marker_lemond(rocm_deps::LEMONADE_VERSION);
        start_on(&manifest, &libraries(needs.glibc, needs.openssl), false).unwrap();
        assert!(
            marker.exists(),
            "lemond did not start on a host meeting its needs"
        );

        let (_dir, manifest, marker) = marker_lemond("0.0.1");
        start_on(&manifest, &libraries("2.31", "missing"), false).unwrap();
        assert!(
            marker.exists(),
            "a tree of another version was refused by this pin's needs"
        );
    }

    /// With `ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK` set, the pinned
    /// `lemond` starts on a host the check would refuse, as the refusal's own
    /// advice promises.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_disabled_check_starts_the_pinned_lemond_on_a_host_it_would_refuse() {
        let (_dir, manifest, marker) = marker_lemond(rocm_deps::LEMONADE_VERSION);
        start_on(&manifest, &libraries("2.31", "missing"), true).unwrap();
        assert!(
            marker.exists(),
            "the disabled check still kept lemond from starting"
        );
    }

    /// The Windows spawn helper takes the variables as a separate argument, and
    /// the start that logs `lemond`'s output was passing it none. This is the
    /// conversion of the variable set into that argument: every variable, with
    /// its value, in order. Which variables the start passes is covered by
    /// `the_logged_windows_start_withholds_only_the_sdk_variables` (the filter)
    /// and `a_logged_windows_start_is_given_the_pinning_and_not_the_sdk` (the
    /// arguments and variables it builds, Linux), and the spawn by the
    /// Windows-only `a_logged_lemond_start_on_windows_receives_the_pinning_and_not_the_sdk`.
    /// The one line that hands the first to the second, in
    /// `spawn_lemond_unchecked`, compiles only on Windows and has no test of its own;
    /// the Lemonade serve scenarios on a Windows lane (`serve-07` and others) are
    /// what exercise serving with that environment.
    #[test]
    fn every_variable_becomes_a_windows_override_with_its_value() {
        let vars = vec![
            ("ROCM_PATH", OsString::from(r"C:\sdk\_rocm_sdk_core")),
            ("PATH", OsString::from(r"C:\sdk\bin;C:\Windows")),
            ("LEMONADE_API_KEY", OsString::from("secret")),
        ];
        let overrides = windows_env_overrides(&vars);
        assert_eq!(
            overrides,
            [
                ("ROCM_PATH", Path::new(r"C:\sdk\_rocm_sdk_core")),
                ("PATH", Path::new(r"C:\sdk\bin;C:\Windows")),
                ("LEMONADE_API_KEY", Path::new("secret")),
            ]
        );
        assert!(windows_env_overrides(&[]).is_empty());
    }

    /// The real Windows spawn, with the real helper: a child started with a log
    /// sees the variables it was given and not the ones withheld. The variables
    /// are the ones `windows_logged_start` builds, which is what
    /// `spawn_lemond_unchecked` passes. Runs on the Windows CI job, the only
    /// place this code is compiled.
    #[cfg(windows)]
    #[test]
    fn a_logged_lemond_start_on_windows_receives_the_pinning_and_not_the_sdk() {
        let dir = crate::test_support::scratch_dir("lemond-logged-env");
        let script = dir.join("emit.bat");
        // A .bat run through cmd with one path argument, as rocm-core's own
        // Windows log test does: `CreateProcessW` cannot run a .bat directly.
        fs::write(
            &script,
            "@echo off\r\necho hip=%HIP_VISIBLE_DEVICES%\r\necho rocm_path=%ROCM_PATH%\r\necho path=%PATH%\r\n",
        )
        .unwrap();
        let log = dir.join("lemond.log");
        let sdk_bin = dir.join("sdk-bin");
        fs::create_dir_all(&sdk_bin).unwrap();
        let env = LemonadeProcessEnvironment {
            rocm_root: Some(PathBuf::from(r"C:\sdk\_rocm_sdk_core")),
            path_entries: vec![sdk_bin.clone()],
            gpu_indices: vec![1],
            ..LemonadeProcessEnvironment::default()
        };
        let (_, vars) = windows_logged_start(
            &test_manifest(),
            "127.0.0.1",
            8000,
            &env,
            &ParentRuntimeEnvironment::current(),
        )
        .unwrap();
        let comspec = std::env::var_os("COMSPEC")
            .unwrap_or_else(|| OsString::from(r"C:\Windows\System32\cmd.exe"));
        let mut child = spawn_lemond_logged(
            Path::new(&comspec),
            &["/c".to_owned(), script.to_string_lossy().into_owned()],
            &vars,
            &log,
        )
        .unwrap();
        let status = child.wait().unwrap();
        let output = fs::read_to_string(&log).unwrap();
        fs::remove_dir_all(&dir).ok();
        assert!(status.success(), "{status}: {output}");
        assert!(
            output.contains("hip=1"),
            "the GPU pinning did not reach the child:\n{output}"
        );
        // The parent's own `ROCM_PATH` and `PATH` may be set, so what is asserted
        // is that the SDK this start was built with is in neither.
        assert!(
            !output.contains(r"C:\sdk\_rocm_sdk_core"),
            "ROCM_PATH reached the child:\n{output}"
        );
        assert!(
            !output
                .to_lowercase()
                .contains(&sdk_bin.display().to_string().to_lowercase()),
            "the SDK's directory reached the child's PATH:\n{output}"
        );
    }

    /// The variables that name the managed SDK are dropped and every other one is
    /// kept, in order: the pinning and the key are what the start gains by being
    /// given an environment at all.
    #[test]
    fn the_logged_windows_start_withholds_only_the_sdk_variables() {
        let vars: EnvironmentVars = vec![
            ("ROCM_PATH", OsString::from(r"C:\sdk\_rocm_sdk_core")),
            ("PATH", OsString::from(r"C:\sdk\bin;C:\Windows")),
            ("HIP_VISIBLE_DEVICES", OsString::from("0,1")),
            ("LEMONADE_API_KEY", OsString::from("secret")),
        ];
        assert_eq!(
            without_sdk_vars(vars),
            vec![
                ("HIP_VISIBLE_DEVICES", OsString::from("0,1")),
                ("LEMONADE_API_KEY", OsString::from("secret")),
            ]
        );
    }

    /// The Windows start that logs `lemond`'s output is given the arguments of
    /// the server and the Lemonade environment less the managed SDK: the GPU
    /// pinning, and neither `ROCM_PATH` nor the SDK's `PATH` entries (see
    /// [`without_sdk_vars`] for why). Runs where a confined parent environment
    /// exists (Linux); the Windows-only spawn test builds the same variables on
    /// its own gate.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_logged_windows_start_is_given_the_pinning_and_not_the_sdk() {
        let dir = crate::test_support::scratch_dir("windows-logged-start");
        let sdk_bin = dir.join("bin");
        fs::create_dir_all(&sdk_bin).unwrap();
        let env = LemonadeProcessEnvironment {
            rocm_root: Some(dir.join("_rocm_sdk_core")),
            path_entries: vec![sdk_bin],
            gpu_indices: vec![1],
            ..LemonadeProcessEnvironment::default()
        };
        let parent = ParentRuntimeEnvironment::rooted_at(&dir);
        let (args, vars) =
            windows_logged_start(&test_manifest(), "127.0.0.1", 8123, &env, &parent).unwrap();
        fs::remove_dir_all(&dir).ok();

        assert_eq!(args, ["rt", "--host", "127.0.0.1", "--port", "8123"]);
        let var = |name: &str| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string_lossy().into_owned())
        };
        assert_eq!(var("ROCM_PATH"), None, "{vars:?}");
        assert_eq!(var("PATH"), None, "{vars:?}");
        assert_eq!(var("HIP_VISIBLE_DEVICES").as_deref(), Some("1"));
    }

    #[cfg(unix)]
    fn managed_environment(
        rocm_root: &Path,
        library_entries: Vec<PathBuf>,
    ) -> ManagedRuntimeEnvironment {
        ManagedRuntimeEnvironment {
            rocm_root: Some(rocm_root.to_path_buf()),
            path_entries: vec![rocm_root.join("bin")],
            library_entries,
        }
    }

    /// With a Linux wheel-layout SDK active, `ROCM_PATH` is the root staged for
    /// it, and that is what Lemonade is told: the environment variables carry
    /// the staged root, the loader path still carries the SDK's libraries, and
    /// the SDK is recorded as offered.
    #[cfg(target_os = "linux")]
    #[test]
    fn rocm_path_is_the_root_staged_for_the_active_sdk() {
        let dir = crate::test_support::scratch_dir("process-env-staged");
        let sdk = dir.join("_rocm_sdk_core");
        fs::create_dir_all(sdk.join("lib")).unwrap();
        fs::create_dir_all(sdk.join(".info")).unwrap();
        fs::write(sdk.join("lib").join("libamdhip64.so.7"), b"hip").unwrap();
        fs::write(sdk.join(".info").join("version"), "10.1.0\n").unwrap();
        let lemonade_root = dir.join("lemonade");

        let env = process_environment_for(
            &lemonade_root,
            managed_environment(&sdk, vec![sdk.join("lib")]),
            false,
        );
        let staged = env.rocm_root.clone().expect("a ROCm root is set");
        assert!(
            staged.starts_with(lemonade_root.join("sdk-root")),
            "{staged:?}"
        );
        assert_eq!(
            env.sdk_offer,
            SdkOfferStatus::Offered(OfferedSdk {
                version: Some("10.1.0".to_owned())
            })
        );

        let parent = ParentRuntimeEnvironment::rooted_at(&dir);
        let vars = lemonade_process_environment_vars(&env, &parent).unwrap();
        let var = |name: &str| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.clone())
        };
        assert_eq!(var("ROCM_PATH"), Some(staged.into_os_string()));
        let loader_path =
            var("LD_LIBRARY_PATH").expect("the SDK's libraries are on the loader path");
        assert!(
            loader_path
                .to_string_lossy()
                .starts_with(&*sdk.join("lib").to_string_lossy()),
            "{loader_path:?}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// A root that cannot be staged falls back to the SDK's own, which is what
    /// `ROCM_PATH` was before the SDK was offered, and the SDK is not recorded
    /// as offered: the install notice must not claim a reuse that will not
    /// happen.
    #[cfg(unix)]
    #[test]
    fn a_root_that_cannot_be_staged_leaves_rocm_path_at_the_sdk() {
        let dir = crate::test_support::scratch_dir("process-env-unstaged");
        let sdk = dir.join("_rocm_sdk_core");
        fs::create_dir_all(sdk.join("lib")).unwrap();
        fs::write(sdk.join("lib").join("libamdhip64.so.7"), b"hip").unwrap();
        // The folder that would hold the staged root is a file.
        let lemonade_root = dir.join("lemonade");
        fs::write(&lemonade_root, b"not a folder").unwrap();
        fs::create_dir_all(sdk.join(".info")).unwrap();
        fs::write(sdk.join(".info").join("version"), "10.1.0\n").unwrap();

        let env = process_environment_for(&lemonade_root, managed_environment(&sdk, vec![]), false);
        assert_eq!(env.rocm_root, Some(sdk));
        // The reason is kept for the install notice, which prints it (see
        // `the_notice_says_when_the_active_sdk_could_not_be_offered` in
        // `footprint.rs`); nothing is printed here, where it would repeat for
        // every environment built.
        assert!(
            matches!(&env.sdk_offer, SdkOfferStatus::Failed(reason) if !reason.is_empty()),
            "{:?}",
            env.sdk_offer
        );
        fs::remove_dir_all(&dir).ok();
    }

    /// No managed runtime means no `ROCM_PATH` and nothing offered.
    #[test]
    fn no_managed_runtime_offers_nothing() {
        let env = process_environment_for(
            Path::new("unused"),
            ManagedRuntimeEnvironment::default(),
            false,
        );
        assert_eq!(env.rocm_root, None);
        assert_eq!(env.sdk_offer, SdkOfferStatus::NotOffered);
    }

    /// An SDK Lemonade would not accept, and for which nothing can be staged, is
    /// neither offered nor reported as a failure: `ROCM_PATH` stays at the SDK's
    /// own root and the install notice says nothing about it (the silent
    /// outcomes documented on `offer_sdk`).
    #[test]
    fn an_sdk_lemonade_does_not_accept_leaves_the_notice_silent() {
        let dir = crate::test_support::scratch_dir("process-env-silent");
        let sdk = dir.join("_rocm_sdk_core");
        fs::create_dir_all(sdk.join("bin")).unwrap();
        fs::create_dir_all(sdk.join(".info")).unwrap();
        fs::write(sdk.join("bin").join("amdhip64_backup.dll"), b"hip").unwrap();
        fs::write(sdk.join(".info").join("version"), "10.1.0\n").unwrap();

        let env = process_environment_for(
            &dir.join("lemonade"),
            ManagedRuntimeEnvironment {
                rocm_root: Some(sdk.clone()),
                ..ManagedRuntimeEnvironment::default()
            },
            true,
        );
        assert_eq!(env.rocm_root, Some(sdk));
        assert_eq!(env.sdk_offer, SdkOfferStatus::NotOffered);
        fs::remove_dir_all(&dir).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn serving_gpu_model_load_process_error_is_returned() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let executable = dir.join("lemonade");
        let args_path = dir.join("args.txt");
        rocm_core::fake_executable::write_fake_executable(&executable, "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$(dirname \"$0\")/args.txt\"\nprintf 'GPU backend initialization failed\\n' >&2\nexit 23\n").unwrap();
        let manifest = LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: "test".to_owned(),
            runtime_dir: dir.join("runtime"),
            lemond: dir.join("lemond"),
            lemonade: executable,
            backend_recipe: crate::LLAMACPP_RECIPE.to_owned(),
            backend_name: "vulkan".to_owned(),
            installed_at_unix_ms: 0,
        };
        let log = dir.join("load.log");
        let parent = ParentRuntimeEnvironment::rooted_at(dir);
        let error = run_lemonade_model_load_with_parent(
            &manifest,
            "127.0.0.1",
            11435,
            "Qwen3-0.6B-GGUF",
            "vulkan",
            None,
            Some(&log),
            &LemonadeProcessEnvironment::default(),
            &parent,
        )
        .unwrap_err();
        assert!(error.to_string().contains("Lemonade model load failed"));
        assert!(error.to_string().contains("23"));
        assert!(
            fs::read_to_string(log)
                .unwrap()
                .contains("GPU backend initialization failed")
        );
        let args = fs::read_to_string(args_path).unwrap();
        assert!(args.contains("load\nQwen3-0.6B-GGUF\n--llamacpp\nvulkan\n"));
        assert!(!args.contains("cpu"));
    }

    #[cfg(target_os = "linux")]
    fn fake_pull_manifest(dir: &Path, exit_code: i32) -> LemonadeInstallManifest {
        let executable = dir.join("lemonade");
        rocm_core::fake_executable::write_fake_executable(
            &executable,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$(dirname \"$0\")/args.txt\"\nprintf 'pull output line\\n'\nprintf 'pull failure detail\\n' >&2\nexit {exit_code}\n"
            ),
        )
        .unwrap();
        LemonadeInstallManifest {
            env_id: "test".to_owned(),
            version: "test".to_owned(),
            runtime_dir: dir.join("runtime"),
            lemond: dir.join("lemond"),
            lemonade: executable,
            backend_recipe: crate::LLAMACPP_RECIPE.to_owned(),
            backend_name: "vulkan".to_owned(),
            installed_at_unix_ms: 0,
        }
    }

    /// The child's handle and a second appender share one log: a line appended
    /// after the child's first write must survive the child's next write.
    #[test]
    fn a_line_appended_beside_the_childs_log_handle_survives_its_next_write() {
        use std::io::Write as _;
        let dir = crate::test_support::scratch_dir("service-log-append");
        let log_path = dir.join("serve.log");
        let mut child_handle = open_service_log(&log_path, LogMode::Fresh).unwrap();
        child_handle.write_all(b"child line one\n").unwrap();
        let notice =
            crate::device_policy::announce_non_rocm_backend("vulkan", Some(&log_path)).unwrap();
        child_handle.write_all(b"child line two\n").unwrap();
        // The whole file, not a substring: without append the child's second write
        // lands on top of the start of the notice and a `contains` on its tail
        // would still match.
        let log = fs::read_to_string(&log_path).unwrap();
        assert_eq!(
            log,
            format!("child line one\n{notice}\nchild line two\n"),
            "{log}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    /// A helper `lemond` appends to the log of the server whose failure made it
    /// necessary; only the serve's own server starts the log over.
    #[test]
    fn a_helper_server_keeps_the_log_it_is_given() {
        use std::io::Write as _;
        let dir = crate::test_support::scratch_dir("service-log-modes");
        let log_path = dir.join("serve.log");
        fs::write(
            &log_path,
            "router failed to load the model
",
        )
        .unwrap();
        let mut helper = open_service_log(&log_path, LogMode::Append).unwrap();
        helper
            .write_all(
                b"helper line
",
            )
            .unwrap();
        assert_eq!(
            fs::read_to_string(&log_path).unwrap(),
            "router failed to load the model
helper line
"
        );
        drop(open_service_log(&log_path, LogMode::Fresh).unwrap());
        assert_eq!(fs::read_to_string(&log_path).unwrap(), "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pull_runs_exact_checkpoint_argv() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_pull_manifest(dir, 0);
        let log = dir.join("pull.log");
        run_lemonade_pull_with_parent(
            &manifest,
            "127.0.0.1",
            11436,
            "owner/repo:Q4_0",
            Some(&log),
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("args.txt")).unwrap(),
            "--host\n127.0.0.1\n--port\n11436\npull\nowner/repo:Q4_0\n"
        );
        assert!(
            fs::read_to_string(log)
                .unwrap()
                .contains("pull output line")
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pull_failure_is_returned_with_checkpoint_status_and_logged_output() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path();
        let manifest = fake_pull_manifest(dir, 7);
        let log = dir.join("pull.log");
        let error = run_lemonade_pull_with_parent(
            &manifest,
            "127.0.0.1",
            11436,
            "owner/repo:Q4_0",
            Some(&log),
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("owner/repo:Q4_0"), "{error}");
        assert!(error.contains('7'), "{error}");
        // The process output is streamed to the log rather than embedded in the error.
        assert!(
            fs::read_to_string(log)
                .unwrap()
                .contains("pull failure detail")
        );
    }

    #[test]
    fn models_ready_accepts_direct_serve_and_gates_router_backend() {
        // Direct-serve (stock llama-server): no `recipe_options` → ready by name.
        let direct = json!({"data": [{"id": "LiquidAI/LFM2.5-230M-GGUF:Q4_0"}]});
        assert!(models_payload_has_ready_model(
            &direct,
            "LiquidAI/LFM2.5-230M-GGUF:Q4_0",
            "vulkan"
        ));
        // Router entry loaded on the matching backend → ready.
        let loaded = json!({"data": [{
            "id": "Qwen3-0.6B-GGUF",
            "recipe_options": {"llamacpp_backend": "vulkan"}
        }]});
        assert!(models_payload_has_ready_model(
            &loaded,
            "Qwen3-0.6B-GGUF",
            "vulkan"
        ));
        // Registered but not loaded (empty `recipe_options`) → not ready.
        let registered = json!({"data": [{
            "id": "Qwen3-0.6B-GGUF",
            "recipe_options": {}
        }]});
        assert!(!models_payload_has_ready_model(
            &registered,
            "Qwen3-0.6B-GGUF",
            "vulkan"
        ));
    }

    #[test]
    fn lemonade_pull_builds_checkpoint_command() {
        assert_eq!(
            lemonade_pull_args("127.0.0.1", 11435, "LiquidAI/LFM2.5-230M-GGUF:Q4_0"),
            vec![
                "--host",
                "127.0.0.1",
                "--port",
                "11435",
                "pull",
                "LiquidAI/LFM2.5-230M-GGUF:Q4_0",
            ]
        );
    }

    #[test]
    fn windows_child_path_maps_ape_drive_paths() {
        assert_eq!(
            windows_child_path(Path::new("/D/path/to/rocm-cli/file.zip")),
            r"D:\path\to\rocm-cli\file.zip"
        );
        assert_eq!(windows_child_path(Path::new("/c")), r"C:\");
    }

    #[test]
    fn lemonade_model_load_uses_selected_backend() {
        let args = lemonade_model_load_args("127.0.0.1", 11435, DEFAULT_MODEL, "vulkan", None);
        assert_eq!(
            args,
            vec![
                "--host",
                "127.0.0.1",
                "--port",
                "11435",
                "load",
                DEFAULT_MODEL,
                "--llamacpp",
                "vulkan",
                "--save-options",
            ]
        );
    }

    #[test]
    fn lemonade_model_load_forwards_llamacpp_recipe_flags() {
        let recipe = EngineRecipeHint {
            required_flags: vec![
                "--temperature".to_owned(),
                "0.5".to_owned(),
                "--top-p".to_owned(),
                "0.25".to_owned(),
                "--n-predict".to_owned(),
                "128".to_owned(),
            ],
            ..EngineRecipeHint::default()
        };
        let args =
            lemonade_model_load_args("127.0.0.1", 11435, DEFAULT_MODEL, "vulkan", Some(&recipe));
        assert_eq!(
            args[args.len() - 2..],
            [
                "--llamacpp-args",
                "--temperature 0.5 --top-p 0.25 --n-predict 128"
            ]
        );
    }

    #[test]
    fn lemonade_model_load_routes_recipe_context_size_to_its_own_option() {
        let recipe = EngineRecipeHint {
            required_flags: vec![
                "--temperature".to_owned(),
                "0.5".to_owned(),
                "--ctx-size".to_owned(),
                "8192".to_owned(),
            ],
            ..EngineRecipeHint::default()
        };
        let args =
            lemonade_model_load_args("127.0.0.1", 11435, DEFAULT_MODEL, "vulkan", Some(&recipe));
        assert_eq!(
            args[args.len() - 4..],
            ["--ctx-size", "8192", "--llamacpp-args", "--temperature 0.5"]
        );
        assert!(
            !args.iter().any(|arg| arg.contains("--ctx-size 8192")),
            "the context size must not also reach llama-server: {args:?}"
        );

        let only_ctx = EngineRecipeHint {
            required_flags: vec!["--ctx-size=4096".to_owned()],
            ..EngineRecipeHint::default()
        };
        let args =
            lemonade_model_load_args("127.0.0.1", 11435, DEFAULT_MODEL, "vulkan", Some(&only_ctx));
        assert_eq!(args[args.len() - 2..], ["--ctx-size", "4096"]);
        assert!(!args.contains(&"--llamacpp-args".to_owned()));
    }

    #[test]
    fn split_context_size_flag_leaves_a_valueless_flag_for_llama_server() {
        let owned = |list: &[&str]| {
            list.iter()
                .map(|flag| (*flag).to_owned())
                .collect::<Vec<String>>()
        };

        // Last in the list, with nothing after it.
        let flags = owned(&["--ctx-size"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, None);
        assert_eq!(rest, ["--ctx-size"]);

        // Followed by another flag rather than a number. Counting the next token
        // instead of looking at it would send Lemonade `--ctx-size --temperature`
        // and hand llama-server the orphaned `0.5`.
        let flags = owned(&["--ctx-size", "--temperature", "0.5"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, None);
        assert_eq!(rest, ["--ctx-size", "--temperature", "0.5"]);

        // Followed by a *single*-dash llama-server flag. Excluding only `--`
        // would consume `-ngl` as the window and orphan its `999`, which is the
        // `--temperature` bug above wearing llama-server's short spelling.
        let flags = owned(&["--ctx-size", "-ngl", "999"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, None);
        assert_eq!(rest, ["--ctx-size", "-ngl", "999"]);

        // A negative number is not a count either, and llama-server owns the
        // refusal.
        let flags = owned(&["--ctx-size", "-1"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, None);
        assert_eq!(rest, ["--ctx-size", "-1"]);

        // `--ctx-size=` names no value, and must not become `--ctx-size ""`.
        let flags = owned(&["--ctx-size="]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, None);
        assert_eq!(rest, ["--ctx-size="]);

        // The `=` spelling is held to the same test as the bare one. Taking
        // these would both forward nonsense to `lemonade load` and leave
        // `recipe_pins_context` true, standing the host sizing down for a window
        // the recipe never named.
        for flag in ["--ctx-size=abc", "--ctx-size=-1", "--ctx-size=8192x"] {
            let flags = owned(&[flag]);
            let (context_size, rest) = split_context_size_flag(&flags);
            assert_eq!(context_size, None, "{flag}");
            assert_eq!(rest, [flag], "{flag}");
        }

        // A real value is still taken, in either spelling, and does not reach
        // llama-server a second time.
        let flags = owned(&["--ctx-size", "8192"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, Some("8192".to_owned()));
        assert!(rest.is_empty(), "{rest:?}");

        let flags = owned(&["--temperature", "0.5", "--ctx-size=8192"]);
        let (context_size, rest) = split_context_size_flag(&flags);
        assert_eq!(context_size, Some("8192".to_owned()));
        assert_eq!(rest, ["--temperature", "0.5"]);
    }

    /// The valueless spellings must not reach `lemonade load` as a `--ctx-size`
    /// with a flag or an empty string after it.
    ///
    /// The last case carries a *usable* window alongside other flags, so the
    /// whole test turns on the split actually happening: pass everything through
    /// untouched — which is what this function did before the split existed, and
    /// what satisfies the three valueless cases on its own — and that case fails.
    #[test]
    fn a_valueless_context_size_is_passed_through_to_llama_server_untouched() {
        // A real value is extracted instead of passed through, so "do nothing"
        // is not an answer that satisfies this test.
        let pinned = EngineRecipeHint {
            required_flags: vec![
                "--temperature".to_owned(),
                "0.5".to_owned(),
                "--ctx-size".to_owned(),
                "8192".to_owned(),
            ],
            ..EngineRecipeHint::default()
        };
        let args =
            lemonade_model_load_args("127.0.0.1", 11435, DEFAULT_MODEL, "vulkan", Some(&pinned));
        assert_eq!(
            args[args.len() - 5..],
            [
                "--save-options".to_owned(),
                "--ctx-size".to_owned(),
                "8192".to_owned(),
                "--llamacpp-args".to_owned(),
                "--temperature 0.5".to_owned()
            ],
            "{args:?}"
        );

        for flags in [
            vec!["--ctx-size".to_owned()],
            vec![
                "--ctx-size".to_owned(),
                "--temperature".to_owned(),
                "0.5".to_owned(),
            ],
            vec!["--ctx-size=".to_owned()],
        ] {
            let recipe = EngineRecipeHint {
                required_flags: flags.clone(),
                ..EngineRecipeHint::default()
            };
            let args = lemonade_model_load_args(
                "127.0.0.1",
                11435,
                DEFAULT_MODEL,
                "vulkan",
                Some(&recipe),
            );
            // The whole recipe is passed through to llama-server and nothing is
            // inserted between `--save-options` and it, so Lemonade is given no
            // `--ctx-size` of its own. (Looking for the string alone would not
            // say this: the pass-through *value* is `--ctx-size ...` here.)
            assert_eq!(
                args[args.len() - 3..],
                [
                    "--save-options".to_owned(),
                    "--llamacpp-args".to_owned(),
                    flags.join(" ")
                ],
                "{flags:?}"
            );
        }
    }

    #[test]
    fn health_parser_requires_loaded_requested_model() {
        let unloaded = json!({
            "status": "ok",
            "model_loaded": null,
            "all_models_loaded": []
        });
        assert!(!health_has_loaded_model(&unloaded, DEFAULT_MODEL, "vulkan"));

        let loaded = json!({
            "status": "ok",
            "model_loaded": DEFAULT_MODEL,
            "all_models_loaded": [{
                "model_name": DEFAULT_MODEL,
                "recipe": "llamacpp",
                "recipe_options": {
                    "llamacpp_backend": "vulkan"
                }
            }]
        });
        assert!(health_has_loaded_model(&loaded, "lemonade-qwen", "vulkan"));
        assert!(!health_has_loaded_model(&loaded, "lemonade-qwen", "rocm"));
    }

    #[test]
    fn serve_http_args_preserve_runtime_selection() {
        let request = ServeHttpRequest {
            service_id: "svc".to_owned(),
            model_ref: DEFAULT_MODEL.to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 11435,
            device_policy: DevicePolicy::GpuRequired,
            gpu_indices: Vec::new(),
            runtime_id: Some("runtime".to_owned()),
            env_id: Some("env".to_owned()),
            state_path: PathBuf::from("state.json"),
            log_path: Some(PathBuf::from("service.log")),
            engine_recipe: None,
        };
        let args = serve_http_command_args(&request).expect("the request serializes");
        assert!(args.contains(&"--runtime-id".to_owned()));
        assert!(args.contains(&"runtime".to_owned()));
        assert!(args.contains(&"--env-id".to_owned()));
        assert!(args.contains(&"env".to_owned()));
        assert!(!args.iter().any(|arg| arg == "cpu"));
    }

    /// The exit code reaches a reader in both bases. The decimal is what every
    /// other tool reports; the hex is what makes a Windows crash code
    /// recognisable -- `0xC0000005` is an access violation, and the decimal
    /// `-1073741819` names nothing (ROCMAI-545).
    #[test]
    fn an_exit_code_is_named_in_decimal_and_in_hexadecimal() {
        assert_eq!(describe_exit_code(1), "exit code 1 (0x00000001)");
        assert_eq!(describe_exit_code(134), "exit code 134 (0x00000086)");
        assert_eq!(
            describe_exit_code(-1_073_741_819),
            "exit code -1073741819 (0xC0000005)",
            "the Windows access violation the reported crash died of"
        );
        assert_eq!(
            describe_exit_code(-1_073_741_515),
            "exit code -1073741515 (0xC0000135)",
            "and the DLL-not-found status it is most often confused with"
        );
    }

    /// The exception the docs carve out of the sentence above: a child a signal
    /// killed -- which is how a native crash usually ends on Linux, and so how
    /// the backend test run meets one here -- has no exit code at all, in
    /// either base. What a reader gets instead is the signal, so the refusal
    /// still says what happened. Driven through a real killed child rather
    /// than a constructed status, because only the kernel can make one.
    #[cfg(unix)]
    #[test]
    fn a_child_a_signal_killed_is_named_by_that_signal_and_by_no_exit_code() {
        let status = ProcessCommand::new("sh")
            .args(["-c", "kill -SEGV $$"])
            .status()
            .expect("sh runs");
        assert!(status.code().is_none(), "the child was not signalled");
        let described = describe_exit_status(&status);
        assert!(
            described.contains("SIGSEGV") || described.contains("signal: 11"),
            "the signal was not named: {described}"
        );
        assert!(
            !described.contains("0x") && !described.contains("exit code"),
            "an exit code was claimed for a child that has none: {described}"
        );
    }

    /// A `lemonade` that never reports ready, so only the server's own state
    /// can end the wait.
    #[cfg(target_os = "linux")]
    fn never_ready_runtime(dir: &Path) -> LemonadeInstallManifest {
        crate::test_http::fake_runtime::write_executable(
            &dir.join("lemonade"),
            "#!/bin/sh\nexit 1\n",
        );
        let mut manifest = test_manifest();
        manifest.lemonade = dir.join("lemonade");
        manifest
    }

    /// The gap this closed: the wait polled `lemonade status` and nothing else,
    /// so a `lemond` that died at its first instruction was waited out in full
    /// -- and the failure said only that the server "did not become ready",
    /// with the exit code nowhere (ROCMAI-545). A server reported gone now ends
    /// the wait on the next pass, with its status and the log it left.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_server_that_exited_ends_the_readiness_wait_at_once_with_its_status() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = never_ready_runtime(dir.path());
        let log_path = dir.path().join("lemond.log");
        std::fs::write(&log_path, "lemond: loading\nlemond: unhandled exception\n").unwrap();

        let started = std::time::Instant::now();
        let error = wait_for_lemonade_cli_status_with_parent(
            &manifest,
            "127.0.0.1",
            1,
            // Long enough that waiting it out would be unmistakable.
            Duration::from_mins(2),
            Some(&log_path),
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir.path()),
            &mut || ServerProcess::Exited(describe_exit_code(134)),
        )
        .unwrap_err()
        .to_string();

        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the wait sat out its timeout against a server that was already gone"
        );
        assert!(error.contains("the server exited"), "{error}");
        assert!(error.contains("exit code 134 (0x00000086)"), "{error}");
        assert!(error.contains("unhandled exception"), "{error}");
    }

    /// The other side of it: a server that is still running is still waited
    /// for, and the timeout failure is the one it always was. Without this, a
    /// probe that reported every server as exited would pass the test above.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_server_that_is_still_running_is_waited_for_until_the_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = never_ready_runtime(dir.path());

        let error = wait_for_lemonade_cli_status_with_parent(
            &manifest,
            "127.0.0.1",
            1,
            Duration::from_millis(700),
            None,
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir.path()),
            &mut || ServerProcess::Running,
        )
        .unwrap_err()
        .to_string();

        assert!(
            !error.contains("the server exited"),
            "a running server must not be reported as gone: {error}"
        );
        assert!(error.contains("did not become ready"), "{error}");
    }

    /// The log tail this wait's early-exit `bail!` shows is the child's own and
    /// therefore untrusted, exactly like the `/v1/models` wait's is
    /// (`direct_llama::quoted_log_tail`, which this sanitizing now lives
    /// alongside as `quoted_startup_log_tail`): whole escape sequences and an
    /// earlier `\r`-redrawn progress frame must not reach the failure message.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_exited_servers_log_tail_is_sanitized_before_it_reaches_the_failure() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = never_ready_runtime(dir.path());
        let log_path = dir.path().join("lemond.log");
        std::fs::write(
            &log_path,
            "\x1b[2Jevil\x1b]0;title\x07\nDownloading: 10%\rDownloading: 100%\x1b[0m\n",
        )
        .unwrap();

        let error = wait_for_lemonade_cli_status_with_parent(
            &manifest,
            "127.0.0.1",
            1,
            Duration::from_mins(2),
            Some(&log_path),
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir.path()),
            &mut || ServerProcess::Exited(describe_exit_code(134)),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("evil"), "{error}");
        assert!(error.contains("Downloading: 100%"), "{error}");
        assert!(
            !error.contains("Downloading: 10%"),
            "{error}: an earlier \\r-redrawn frame leaked into the failure"
        );
        assert!(
            !error.contains('\u{1b}'),
            "{error}: a raw escape byte reached the failure message"
        );
    }

    /// The other `bail!` site -- the pre-existing timeout, reached when the
    /// server never reports itself exited -- gets the same sanitizing. Without
    /// it this wait's doc comment's claim that both waits "read the same way in
    /// both failures" is false for this branch too, not only the early exit
    /// above.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_timeout_bail_sanitizes_its_log_tail_too() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = never_ready_runtime(dir.path());
        let log_path = dir.path().join("lemond.log");
        std::fs::write(&log_path, "\x1b[2Jevil\x1b]0;title\x07\n").unwrap();

        let error = wait_for_lemonade_cli_status_with_parent(
            &manifest,
            "127.0.0.1",
            1,
            Duration::from_millis(700),
            Some(&log_path),
            &LemonadeProcessEnvironment::default(),
            &ParentRuntimeEnvironment::rooted_at(dir.path()),
            &mut || ServerProcess::Running,
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("evil"), "{error}");
        assert!(
            !error.contains('\u{1b}'),
            "{error}: a raw escape byte reached the failure message"
        );
    }

    /// A child this process spawned and reaped reads as exited, with the code
    /// it exited on -- the half of the wait that `ServerProcess` values alone
    /// cannot show.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_child_that_has_exited_reads_as_exited_with_its_code() {
        let child = ProcessCommand::new("sh")
            .args(["-c", "exit 7"])
            .stdin(Stdio::null())
            .spawn()
            .unwrap();
        let mut lemond = LemondChild::Child(child);
        // `try_wait` reaps on the first look that finds it gone, so poll until
        // it does rather than racing the exit.
        for _ in 0..500 {
            if let ServerProcess::Exited(status) = lemond.state() {
                assert_eq!(status, "exit code 7 (0x00000007)");
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("the child never read as exited");
    }

    /// And one that is still running does not, however long it is asked.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_child_that_is_still_running_does_not_read_as_exited() {
        let child = ProcessCommand::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .spawn()
            .unwrap();
        let mut lemond = LemondChild::Child(child);
        let state = lemond.state();
        let _ = crate::state::terminate_pid(lemond.id(), true);
        let _ = lemond.wait();
        assert_eq!(state, ServerProcess::Running);
    }

    /// The other half of the wait, for the Windows `lemond` this process holds
    /// nothing but a PID for. Each verdict is a state no lane can stage, so the
    /// decision is tested on the verdict rather than on a live process -- the
    /// split `rocm_core`'s own `classify_open_failure` uses for the same reason.
    ///
    /// What this pins is that the two "the recorded process is not there"
    /// verdicts both end the wait. Before the identity was captured, this arm
    /// held a bare PID and no handle: a `lemond` that had exited read as
    /// *running*, because Windows frees the process record once the last handle
    /// closes, so the PID could not be opened and the exit code could not be
    /// read -- and a PID that had since been handed to another process read as
    /// running too, because something was there. Either way the serve waited out
    /// its whole timeout against a server that was already gone (ROCMAI-545).
    #[test]
    fn a_detached_server_the_kernel_says_is_not_there_ends_the_wait() {
        assert_eq!(
            detached_server_state(rocm_core::IdentityState::Gone),
            ServerProcess::Exited(DETACHED_EXIT_UNREADABLE.to_owned()),
            "a PID with no live process behind it is an exit, not a slow start"
        );
        assert_eq!(
            detached_server_state(rocm_core::IdentityState::Recycled),
            ServerProcess::Exited(DETACHED_EXIT_RECYCLED.to_owned()),
            "a PID another process now holds means ours exited: a PID is not \
             handed on while its process lives"
        );
    }

    /// And the two that are not observations of an exit leave the wait alone.
    /// Without this, a decision that answered `Exited` for everything would
    /// pass the test above and end every serve at its first poll.
    #[test]
    fn a_detached_server_that_is_not_confirmed_gone_is_still_waited_for() {
        assert_eq!(
            detached_server_state(rocm_core::IdentityState::Matches),
            ServerProcess::Running
        );
        assert_eq!(
            detached_server_state(rocm_core::IdentityState::Indeterminate),
            ServerProcess::Running,
            "a process that could not be looked at was not observed to exit"
        );
    }

    /// The same three answers against real Windows processes, which only the
    /// Windows lane can run. It is what holds the wiring the test above cannot
    /// see: that `state()` asks the identity at all, and that the identity it
    /// was given is the one it asks about.
    #[cfg(windows)]
    #[test]
    fn a_real_detached_server_is_read_through_its_identity_not_its_pid() {
        // Running: this process, whose identity is captured from itself and so
        // matches by construction.
        let mut live = LemondChild::Pid(rocm_core::ProcessIdentity::capture(std::process::id()));
        assert_eq!(live.state(), ServerProcess::Running);

        // A reused PID: the same live process under a start time that is not
        // its own. Nothing but the identity separates this from the case above,
        // so a `state()` that looked only at whether the PID is live would call
        // it running and never notice the server it was waiting on had gone.
        let mut impostor =
            LemondChild::Pid(rocm_core::ProcessIdentity::new(std::process::id(), Some(1)));
        assert_eq!(
            impostor.state(),
            ServerProcess::Exited(DETACHED_EXIT_RECYCLED.to_owned())
        );

        // Exited: a real child, captured while it was running and then stopped.
        // The `Child` is kept alive so its handle still is, which is the one
        // case where Windows can still answer about a process that has exited.
        let mut child = ProcessCommand::new("cmd")
            .args(["/C", "ping", "-n", "30", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("start a child to watch");
        let mut stopped = LemondChild::Pid(rocm_core::ProcessIdentity::capture(child.id()));
        assert_eq!(
            stopped.state(),
            ServerProcess::Running,
            "the child was still running when its identity was captured"
        );
        child.kill().expect("stop the child");
        child.wait().expect("reap the child");
        assert!(
            matches!(stopped.state(), ServerProcess::Exited(_)),
            "a child that has been stopped must read as exited"
        );
    }
}
