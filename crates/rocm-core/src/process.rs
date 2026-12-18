// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Process-spawn, -run and -terminate primitives.
//!
//! Hidden-console/detached spawn and exit-wait on Windows, process/process-tree
//! termination on both platforms, and the exclusive `FileLock` used to
//! serialize check-then-act sequences over shared on-disk state across
//! processes — e.g. the daemon autostart path, the managed-launch GPU claim,
//! a `uv` install, and each JSONL store's append/rewrite.
//!
//! The bounded subprocess executor — [`run_with_timeout`], which runs a command
//! to completion with both streams captured and a real time bound, and
//! [`run_bounded`], the same executor returning a typed capture — lives in the
//! private `bounded` submodule and is re-exported from here.
//!
//! [`ProcessProbe`] and [`probe_process`] tell a PID that is gone from one that
//! cannot be queried (`may_be_running` is the answer for a decision that must not
//! take an unqueryable process for gone); [`windows_system_tool`] resolves a
//! Windows tool from the system directory; [`wait_for_lingering_socket`] waits out
//! a port that cannot be bound although nothing listens on it.

use crate::DEFAULT_LOCAL_HOST;
use anyhow::{Context, Result, bail};
#[cfg(windows)]
use std::collections::BTreeMap;
#[cfg(windows)]
use std::ffi::{OsStr, OsString};
use std::fs;
use std::net::TcpListener;
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    CREATE_NEW_CONSOLE, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
    CreateProcessW, DETACHED_PROCESS, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess, INFINITE,
    OpenProcess, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROCESS_INFORMATION,
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE,
    STARTF_USESHOWWINDOW, STARTF_USESTDHANDLES, STARTUPINFOEXW, STARTUPINFOW, TerminateProcess,
    WaitForSingleObject,
};

mod bounded;
pub(crate) use bounded::{MAX_QUOTED_OUTPUT_CHARS, truncate_to_chars};
pub use bounded::{run_bounded, run_with_timeout};

/// Outcome of a detached Windows spawn that was briefly watched for an early exit.
///
/// The observation runs while the process handle returned by `CreateProcessW` is
/// still open, so a reported exit code is always the exit code of the process that
/// was just spawned. Re-opening the process by PID after the fact could not offer
/// that guarantee — Windows recycles PIDs, so by then the PID may name an
/// unrelated process.
#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetachedSpawn {
    /// PID of the spawned process.
    pub pid: u32,
    /// `Some(code)` if the process exited at any point within the observation
    /// window — known as soon as it exits, since the wait returns then rather
    /// than at the end of the window — and `None` if it was still running when
    /// the window ran out. `None` is also reported if the wait failed or the
    /// exit code could not be read, which degrades to the unwatched behaviour
    /// rather than inventing a failure.
    pub early_exit_code: Option<u32>,
}

#[cfg(windows)]
pub fn spawn_detached_no_inherit(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
) -> Result<u32> {
    spawn_windows_no_inherit(
        program,
        args,
        env_overrides,
        DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        false,
        None,
        None,
    )
    .map(|spawn| spawn.pid)
}

/// As [`spawn_detached_no_inherit`], but watches the new process for up to
/// `settle` before returning, so the caller can tell "started" apart from
/// "started and died immediately".
///
/// Creation flags and handle inheritance are identical to
/// [`spawn_detached_no_inherit`]: the child stays fully detached and outlives this
/// process. The wait is bounded and delays the caller by at most `settle` — less
/// when the child exits sooner; it is not a join.
///
/// This exists because the detached spawn primitives hand back a bare PID rather
/// than a `std::process::Child`, so a caller has no equivalent of `try_wait()` to
/// notice a child that failed during startup.
#[cfg(windows)]
pub fn spawn_detached_no_inherit_watching_startup(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
    settle: Duration,
) -> Result<DetachedSpawn> {
    spawn_windows_no_inherit(
        program,
        args,
        env_overrides,
        DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        false,
        None,
        Some(settle),
    )
}

#[cfg(windows)]
pub fn spawn_hidden_console_no_inherit(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
) -> Result<u32> {
    spawn_windows_no_inherit(
        program,
        args,
        env_overrides,
        CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT,
        true,
        None,
        None,
    )
    .map(|spawn| spawn.pid)
}

/// Detached background spawn whose stdout/stderr land in `log_path`.
///
/// The managed-engine spawn (ROCMAI-541). Identical in creation flags to
/// [`spawn_detached_no_inherit`] — no console, own process group, outlives this
/// process — and differs only in attaching the child's output to the service
/// log, which is what [`spawn_detached_no_inherit`] loses. Deliberately NOT
/// [`spawn_hidden_console_with_log`]: that one creates a console
/// (`CREATE_NEW_CONSOLE`) and so pays for a `conhost` per engine, which a
/// detached background service has no use for.
///
/// Handing `CreateProcessW` std handles forces `bInheritHandles`, which would
/// otherwise give the child every inheritable handle this process holds. The
/// two log handles are confined to themselves with an explicit
/// [`InheritedHandleList`]; a detached engine that outlives `rocm serve` must
/// not keep its caller's pipes open.
#[cfg(windows)]
pub fn spawn_detached_with_log_watching_startup(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
    log_path: &Path,
    settle: Duration,
) -> Result<DetachedSpawn> {
    spawn_windows_with_log(
        program,
        args,
        env_overrides,
        DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        false,
        log_path,
        Some(settle),
    )
}

#[cfg(windows)]
pub fn spawn_hidden_console_with_log(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
    log_path: &Path,
) -> Result<u32> {
    spawn_windows_with_log(
        program,
        args,
        env_overrides,
        CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT,
        true,
        log_path,
        None,
    )
    .map(|spawn| spawn.pid)
}

/// Duplicate `log_path` into inheritable stdout/stderr handles and spawn with
/// them, closing this process's copies whether or not the spawn succeeded.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn spawn_windows_with_log(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
    creation_flags: u32,
    hide_window: bool,
    log_path: &Path,
    settle: Option<Duration>,
) -> Result<DetachedSpawn> {
    use std::os::windows::io::AsRawHandle;
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{
        CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let log_file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .with_context(|| format!("failed to open {}", log_path.display()))?;
    let current_process = unsafe { GetCurrentProcess() };
    let source = log_file.as_raw_handle() as HANDLE;
    let mut stdout_handle: HANDLE = null_mut();
    let mut stderr_handle: HANDLE = null_mut();
    unsafe {
        if DuplicateHandle(
            current_process,
            source,
            current_process,
            &raw mut stdout_handle,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        ) == 0
        {
            bail!(
                "failed to duplicate stdout log handle for {}: {}",
                log_path.display(),
                std::io::Error::last_os_error()
            );
        }
        if DuplicateHandle(
            current_process,
            source,
            current_process,
            &raw mut stderr_handle,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        ) == 0
        {
            CloseHandle(stdout_handle);
            bail!(
                "failed to duplicate stderr log handle for {}: {}",
                log_path.display(),
                std::io::Error::last_os_error()
            );
        }
    }
    let result = spawn_windows_no_inherit(
        program,
        args,
        env_overrides,
        creation_flags,
        hide_window,
        Some((stdout_handle, stderr_handle)),
        settle,
    );
    unsafe {
        CloseHandle(stdout_handle);
        CloseHandle(stderr_handle);
    }
    result
}

#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
pub fn wait_for_process_exit(pid: u32) -> Result<u32> {
    use windows_sys::Win32::Foundation::CloseHandle;

    let handle = unsafe {
        OpenProcess(
            PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            pid,
        )
    };
    if handle.is_null() {
        bail!(
            "failed to open process {pid} for wait: {}",
            std::io::Error::last_os_error()
        );
    }
    unsafe {
        WaitForSingleObject(handle, INFINITE);
        let mut exit_code = 0;
        if GetExitCodeProcess(handle, &raw mut exit_code) == 0 {
            CloseHandle(handle);
            bail!(
                "failed to read process {pid} exit code: {}",
                std::io::Error::last_os_error()
            );
        }
        CloseHandle(handle);
        Ok(exit_code)
    }
}

/// Request termination of `pid`: `SIGTERM` on Unix, `TerminateProcess` on Windows.
///
/// It neither waits for the process to exit nor escalates, so on Unix a process
/// that ignores `SIGTERM` keeps running, and a `wait` on it afterwards can block
/// forever. To stop a process and know it is gone, use
/// [`crate::terminate_verified`].
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
pub fn terminate_process(pid: u32) -> Result<()> {
    use windows_sys::Win32::Foundation::CloseHandle;

    let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
    if handle.is_null() {
        bail!(
            "failed to open process {pid} for termination: {}",
            std::io::Error::last_os_error()
        );
    }
    let terminated = unsafe { TerminateProcess(handle, 1) };
    unsafe {
        CloseHandle(handle);
    }
    if terminated == 0 {
        bail!(
            "failed to terminate process {pid}: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// Request termination of `pid`: `SIGTERM` on Unix, `TerminateProcess` on Windows.
///
/// It neither waits for the process to exit nor escalates, so on Unix a process
/// that ignores `SIGTERM` keeps running, and a `wait` on it afterwards can block
/// forever. To stop a process and know it is gone, use
/// [`crate::terminate_verified`].
#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
pub fn terminate_process(pid: u32) -> Result<()> {
    let status = unsafe { libc::kill(pid.cast_signed(), libc::SIGTERM) };
    if status == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
            .with_context(|| format!("failed to terminate process {pid}"))
    }
}

/// Terminate `pid` together with every transitive child process.
///
/// Long-running engines such as vLLM spawn helper subprocesses (for example the
/// `EngineCore` worker that holds the GPU allocation). Signalling only the
/// launcher PID leaves those workers reparented to init, where they keep the
/// model resident and the device memory pinned. Walking the descendant tree and
/// signalling each process avoids that leak.
///
/// Like [`terminate_process`], this only sends the request: it does not wait
/// for the processes to exit and does not escalate to `SIGKILL`. Use
/// [`crate::terminate_verified`] with [`crate::KillScope::Tree`] to stop a tree
/// and know it is gone.
#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
pub fn terminate_process_tree(pid: u32) -> Result<()> {
    let mut last_error: Option<(u32, std::io::Error)> = None;
    for target in collect_process_tree(pid) {
        let status = unsafe { libc::kill(target.cast_signed(), libc::SIGTERM) };
        if status != 0 {
            let error = std::io::Error::last_os_error();
            // A process that already exited (ESRCH) is not a failure here.
            if error.raw_os_error() != Some(libc::ESRCH) {
                last_error = Some((target, error));
            }
        }
    }
    if let Some((target, error)) = last_error {
        return Err(error).with_context(|| format!("failed to terminate process {target}"));
    }
    Ok(())
}

/// Send `signal` to `pid`, optionally extending to its transitive children.
///
/// Delivery to a process that has already exited (`ESRCH`) counts as success:
/// the goal — that process no longer running — is already met. Returns `false`
/// only when a signal could not be delivered for another reason (for example
/// `EPERM`). Used by the verified-termination logic in [`proc_lifecycle`](crate::proc_lifecycle).
#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
pub(crate) fn signal_process_scope(pid: u32, signal: i32, include_tree: bool) -> bool {
    let targets = if include_tree {
        collect_process_tree(pid)
    } else {
        vec![pid]
    };
    let mut delivered = true;
    for target in targets {
        let status = unsafe { libc::kill(target.cast_signed(), signal) };
        if status != 0 && std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
            delivered = false;
        }
    }
    delivered
}

/// Snapshot `root` plus its transitive descendants as a flat PID list.
///
/// Used by [`proc_lifecycle`](crate::proc_lifecycle) to bind a tree termination to the exact processes
/// present when the stop began. On platforms without `/proc` only `root` is
/// returned.
#[cfg(not(windows))]
pub(crate) fn process_tree_pids(root: u32) -> Vec<u32> {
    collect_process_tree(root)
}

#[cfg(windows)]
pub(crate) fn process_tree_pids(root: u32) -> Vec<u32> {
    vec![root]
}

/// Collect `root` plus all of its transitive descendants by reading `/proc`.
///
/// On platforms without `/proc` (for example macOS) only `root` is returned, so
/// callers degrade to single-process termination rather than failing.
#[cfg(not(windows))]
fn collect_process_tree(root: u32) -> Vec<u32> {
    let mut children: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            if let Some(ppid) = read_parent_pid(pid) {
                children.entry(ppid).or_default().push(pid);
            }
        }
    }

    walk_process_tree(root, &children)
}

/// Walk `root` plus its transitive descendants over an already-built
/// parent→children table.
///
/// `root` comes first, every other PID comes after its parent, and no PID is
/// listed twice, so a cycle in the table ends the walk instead of looping it.
///
/// Split out of [`collect_process_tree`] so the traversal — the part that
/// decides which PIDs get signalled — can be exercised against a synthetic
/// table (cycles, self-parents, shared parents) without touching `/proc`.
#[cfg(not(windows))]
fn walk_process_tree(root: u32, children: &std::collections::HashMap<u32, Vec<u32>>) -> Vec<u32> {
    let mut order = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(pid) = stack.pop() {
        if !seen.insert(pid) {
            continue;
        }
        order.push(pid);
        if let Some(kids) = children.get(&pid) {
            stack.extend(kids.iter().copied());
        }
    }
    order
}

/// Read the parent PID of `pid` from `/proc/<pid>/stat`.
///
/// The `comm` field can contain spaces and parentheses, so the parent PID is
/// parsed from the text after the final `)`.
#[cfg(not(windows))]
fn read_parent_pid(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = stat.get(stat.rfind(')')? + 1..)?;
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse::<u32>().ok()
}

/// Terminate `pid` together with every transitive child process.
///
/// The Windows implementation falls back to terminating the single process; the
/// engines that rely on descendant cleanup are Unix-only. It does not wait for
/// the process to exit; see [`crate::terminate_verified`].
#[cfg(windows)]
pub fn terminate_process_tree(pid: u32) -> Result<()> {
    terminate_process(pid)
}

/// What one look at a PID could establish.
///
/// [`process_is_running`] answers a plain yes or no, so a process that is alive
/// but cannot be queried reads the same as one that is gone. A stop that is about
/// to report a process as exited must not make that mistake, so this keeps the
/// third answer apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessProbe {
    /// The PID names a process that has not exited.
    Running,
    /// The PID names no process, or one that has exited.
    Gone,
    /// The PID could not be queried, so it can be neither confirmed running nor
    /// confirmed gone. On Windows that includes a live process the caller may not
    /// open (`ERROR_ACCESS_DENIED`).
    ///
    /// The cost of reading this as "may be running" is that a stopped service's
    /// recorded PID, taken since by a process the caller cannot open, keeps its
    /// record live: the record never reconciles to `stopped`, `services remove`
    /// and `prune` refuse it, and a stop reports it unverified. That is the safe
    /// direction (the alternative deletes the key and record under a process that
    /// may be serving), and there is no better evidence to be had: the creation
    /// time that would tell the two processes apart is read with the same access
    /// right, so a process that cannot be opened has no readable token to
    /// compare. `rocm services remove <id> --force --yes` clears such a record
    /// (see `docs/manual-testing.md`, "A record that stays unverified"); it
    /// applies only when no recorded process is confirmed running, one could not
    /// be queried, and a stop was requested.
    Unqueryable,
}

impl ProcessProbe {
    /// Whether the process may still be running: everything but a confirmed
    /// exit. The answer for a decision that must not treat a process it could
    /// not look at as gone, such as dropping a service's endpoint key, marking
    /// its record stopped or deleting it.
    #[must_use]
    pub const fn may_be_running(self) -> bool {
        !matches!(self, Self::Gone)
    }
}

/// Windows `ERROR_INVALID_PARAMETER`: what `OpenProcess` sets for a PID that
/// names no process.
#[cfg(any(windows, test))]
const ERROR_INVALID_PARAMETER: i32 = 87;

/// Windows `STILL_ACTIVE`: the exit code `GetExitCodeProcess` reports for a
/// process that has not exited.
#[cfg(any(windows, test))]
const STILL_ACTIVE: u32 = 259;

/// What `GetExitCodeProcess` on a handle that opened says about the process:
/// still active is running, any other exit code is gone, and a failed query is
/// neither. Split out of the FFI, with the open-failure mapping above, so a test
/// runs the whole decision on every host.
#[cfg(any(windows, test))]
pub(crate) const fn classify_exit_query(queried: bool, exit_code: u32) -> ProcessProbe {
    match (queried, exit_code) {
        (false, _) => ProcessProbe::Unqueryable,
        (true, STILL_ACTIVE) => ProcessProbe::Running,
        (true, _) => ProcessProbe::Gone,
    }
}

/// What a failed `OpenProcess` says about the PID, from its `GetLastError` code.
///
/// Only the code for "no such process" counts as gone. `ERROR_ACCESS_DENIED`
/// (5), which a live process the caller may not open sets, and any other or
/// missing code are [`ProcessProbe::Unqueryable`]: a failure to look is not an
/// exit. Split out of the FFI so a test runs it on every host.
#[cfg(any(windows, test))]
pub(crate) const fn classify_open_failure(code: Option<i32>) -> ProcessProbe {
    match code {
        Some(ERROR_INVALID_PARAMETER) => ProcessProbe::Gone,
        _ => ProcessProbe::Unqueryable,
    }
}

/// The path of a Windows system tool in the system directory (`System32`).
///
/// The directory comes from `GetSystemDirectoryW`, not from the environment, so
/// neither a directory earlier on `PATH` nor a `SystemRoot` the caller controls
/// can stand in for it; the bare name when the directory cannot be read (and off
/// Windows). `name` includes the extension (`taskkill.exe`).
#[must_use]
pub fn windows_system_tool(name: &str) -> PathBuf {
    system_tool_path(windows_system_directory(), name)
}

/// [`windows_system_tool`] for a given system directory, so a test builds the
/// path on every host.
fn system_tool_path(system_dir: Option<PathBuf>, name: &str) -> PathBuf {
    match system_dir.filter(|dir| !dir.as_os_str().is_empty()) {
        Some(dir) => dir.join(name),
        None => PathBuf::from(name),
    }
}

/// The Windows system directory, read with `GetSystemDirectoryW`.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn windows_system_directory() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    const MAX_PATH: u32 = 260;
    let mut buffer = [0_u16; MAX_PATH as usize];
    // SAFETY: `buffer` is a live local valid for `MAX_PATH` wide characters, and
    // that is the size passed, so the call cannot write past it.
    let length = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), MAX_PATH) } as usize;
    // Zero is a failure; a length that does not fit means the path was too long
    // for the buffer, which is not a directory to trust either.
    (length > 0 && length < buffer.len())
        .then(|| PathBuf::from(std::ffi::OsString::from_wide(&buffer[..length])))
}

#[cfg(not(windows))]
#[allow(clippy::missing_const_for_fn)] // keeps the signature of the Windows arm
fn windows_system_directory() -> Option<PathBuf> {
    None
}

/// E2E hook: `ROCM_E2E_UNQUERYABLE_PIDS`, a comma-separated list of PIDs, makes
/// [`probe_process`] answer [`ProcessProbe::Unqueryable`] for each of them.
///
/// A live process this account may not open cannot be staged from outside the
/// binary, and without it the stop, the liveness refresh and `services remove`
/// have no live coverage for that case off Windows. Compiled only into the
/// `e2e-test-hooks` build; production builds never read the variable.
#[cfg(feature = "e2e-test-hooks")]
fn scripted_probe(pid: u32) -> Option<ProcessProbe> {
    let listed = std::env::var("ROCM_E2E_UNQUERYABLE_PIDS").ok()?;
    listed
        .split(',')
        .filter_map(|entry| entry.trim().parse::<u32>().ok())
        .any(|listed| listed == pid)
        .then_some(ProcessProbe::Unqueryable)
}

/// Look at `pid`, keeping a process that cannot be queried apart from one that
/// is gone. See [`ProcessProbe`].
#[cfg(windows)]
#[must_use]
#[allow(unsafe_code)] // Win32 FFI
pub fn probe_process(pid: u32) -> ProcessProbe {
    use windows_sys::Win32::Foundation::CloseHandle;

    #[cfg(feature = "e2e-test-hooks")]
    if let Some(scripted) = scripted_probe(pid) {
        return scripted;
    }
    if pid == 0 {
        return ProcessProbe::Gone;
    }
    // SAFETY: `OpenProcess` takes only plain values and returns a handle or null.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return classify_open_failure(std::io::Error::last_os_error().raw_os_error());
    }
    let mut exit_code = 0;
    // SAFETY: `handle` is the non-null handle opened above, still open, and
    // `exit_code` is a live local that is valid for this one call to write to.
    let queried = unsafe { GetExitCodeProcess(handle, &raw mut exit_code) != 0 };
    // SAFETY: `handle` is the handle opened above, closed here exactly once and
    // not used afterwards.
    unsafe {
        CloseHandle(handle);
    }
    classify_exit_query(queried, exit_code)
}

/// Look at `pid`. `kill(pid, 0)` already tells a live process the caller may
/// not signal (`EPERM`, which counts as running) from one that is gone, so there
/// is no third answer to keep apart here.
#[cfg(not(windows))]
#[must_use]
pub fn probe_process(pid: u32) -> ProcessProbe {
    #[cfg(feature = "e2e-test-hooks")]
    if let Some(scripted) = scripted_probe(pid) {
        return scripted;
    }
    if process_is_running(pid) {
        ProcessProbe::Running
    } else {
        ProcessProbe::Gone
    }
}

/// Whether `pid` names a running process.
///
/// On Windows a live process this one may not open reads as not running here; a
/// decision that must not take it for gone (dropping a key, marking a record
/// stopped, deleting it) asks [`probe_process`] instead and keeps
/// [`ProcessProbe::Unqueryable`] apart.
#[cfg(windows)]
pub fn process_is_running(pid: u32) -> bool {
    probe_process(pid) == ProcessProbe::Running
}

#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
pub fn process_is_running(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    let status = unsafe { libc::kill(pid, 0) };
    if status == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// An advisory, cross-process exclusive lock backed by a lock file.
///
/// Wraps the standard-library file lock (`std::fs::File::lock`), so the exclusion
/// holds between *separate `rocm` processes*, not just threads: each caller opens
/// the same lock-file path and only one can hold the lock at a time. It exists to
/// serialize check-then-act sequences over shared on-disk state — e.g. the
/// daemon autostart decision, the managed-serve GPU select-then-claim, a
/// `uv` install, and each JSONL store's append-or-repair and read-modify-write
/// (see `jsonl_lock_path` in `jsonl_store.rs`) — so two concurrent invocations
/// cannot both pass the same check, or interleave a write with another's.
///
/// The lock is released when the guard is dropped, and by the OS if the process
/// exits while holding it (so a crashed holder never wedges the next caller).
#[derive(Debug)]
pub struct FileLock {
    file: fs::File,
    path: PathBuf,
}

impl FileLock {
    /// Acquire an exclusive lock on `path`, creating the lock file and any
    /// missing parent directories first. Blocks until the lock is available.
    ///
    /// The lock file itself carries no data; it is a rendezvous point, so an
    /// existing file is reused (never truncated) and its contents are ignored.
    pub fn acquire(path: impl Into<PathBuf>) -> Result<Self> {
        let (file, path) = Self::open(path.into())?;
        file.lock()
            .with_context(|| format!("failed to acquire lock {}", path.display()))?;
        Ok(Self { file, path })
    }

    /// As [`acquire`](Self::acquire), but never blocks: `Ok(None)` means another
    /// holder has the lock right now. For callers that must not park a thread
    /// (an async loop) and retry on their own schedule.
    pub fn try_acquire(path: impl Into<PathBuf>) -> Result<Option<Self>> {
        let (file, path) = Self::open(path.into())?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { file, path })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(error)) => {
                Err(error).with_context(|| format!("failed to try-acquire lock {}", path.display()))
            }
        }
    }

    fn open(path: PathBuf) -> Result<(fs::File, PathBuf)> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create lock directory {}", parent.display()))?;
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("failed to open lock file {}", path.display()))?;
        Ok((file, path))
    }

    /// The lock file backing this guard.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Like [`Self::acquire`], but fails with an actionable error instead of
    /// blocking forever once `timeout` has elapsed.
    ///
    /// Used where an indefinite wait would be a worse failure mode than a
    /// clear timeout message — e.g. `rocmd`'s automatic recovery, which must
    /// not hang forever behind a `rocm serve` launch holding the same lock, and
    /// `rocm services restart`, which has already stopped the service when it
    /// waits here.
    /// A `rocm serve` launch itself uses the unbounded [`Self::acquire`]: its
    /// own worst-case hold time (the already-running probe inside the launch
    /// transaction) can exceed [`MANAGED_LAUNCH_LOCK_TIMEOUT`], so bounding it
    /// would trade a real, slow-but-working launch for a spurious failure.
    ///
    /// # Errors
    /// Fails when the lock file cannot be created/locked, or when another
    /// holder keeps it for the whole timeout.
    pub fn acquire_bounded(path: impl Into<PathBuf>, timeout: Duration) -> Result<Self> {
        let path = path.into();
        match Self::try_acquire_within(&path, timeout)? {
            Some(lock) => Ok(lock),
            None => bail!(
                "timed out after {timeout:?} waiting for the lock at {path}; another \
                 `rocm serve` launch or `rocmd` recovery is mid-transaction. Retry in a \
                 moment, and check `rocm services` for a stuck launch.",
                path = path.display()
            ),
        }
    }

    /// Like [`Self::acquire_bounded`], but `Ok(None)` once `timeout` has
    /// elapsed with another holder still in place, so the caller words the
    /// timeout for its own lock.
    ///
    /// # Errors
    /// Fails when the lock file cannot be created or locked.
    pub fn try_acquire_within(path: impl Into<PathBuf>, timeout: Duration) -> Result<Option<Self>> {
        let (file, path) = Self::open(path.into())?;
        let deadline = Instant::now() + timeout;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Some(Self { file, path })),
                Err(std::fs::TryLockError::WouldBlock) => {}
                Err(std::fs::TryLockError::Error(error)) => {
                    return Err(anyhow::Error::new(error)
                        .context(format!("failed to lock {}", path.display())));
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            thread::sleep(FILE_LOCK_BOUNDED_POLL.min(deadline - now));
        }
    }
}

/// Polling interval used while waiting on [`FileLock::acquire_bounded`] and
/// [`FileLock::try_acquire_within`].
const FILE_LOCK_BOUNDED_POLL: Duration = Duration::from_millis(25);

/// Total time `rocmd`'s automatic recovery waits for the launch lock.
///
/// Bounds contention on [`crate::paths::AppPaths::managed_launch_lock_path`] during the
/// port-allocation window, failing with an actionable error instead of hanging. Only
/// `rocmd`'s recovery/restart path and `rocm services restart` (whose stop has
/// already happened by then) are bounded this way; a `rocm serve` launch holds the
/// same lock with the unbounded [`FileLock::acquire`] (see its doc comment on
/// [`FileLock::acquire_bounded`] for why).
pub const MANAGED_LAUNCH_LOCK_TIMEOUT: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// Managed-service port leasing.
//
// Both `rocm serve` and `rocmd` recovery contend for the same local TCP ports
// and the same service records, so the primitives that arbitrate them live here
// rather than in either binary. The transaction itself is serialized by the
// existing [`crate::paths::AppPaths::managed_launch_lock_path`] / [`FileLock`] — see
// [`FileLock::acquire_bounded`] for the bounded variant this contention uses.
// ---------------------------------------------------------------------------

/// True only for the exact canonical default loopback host.
///
/// Proactive OS collision detection (leasing a real socket before launch) is
/// claimed only for this one host. `localhost`, `::1`, `0.0.0.0`, and other
/// IPv4 addresses are "custom hosts": they require an explicit port and keep the
/// existing engine-owned bind/error behavior, because an IPv4-loopback probe
/// would not prove anything about the address the engine will actually bind.
#[must_use]
pub fn is_canonical_loopback_host(host: &str) -> bool {
    host.trim() == DEFAULT_LOCAL_HOST
}

/// Validate the optional `port` argument of a `launch_server` tool call.
///
/// `None` and JSON `null` mean "not supplied" (automatic selection). Anything
/// else must be an integer in 1-65535: a malformed value must not be read as
/// "not supplied" and silently fall through to automatic port selection.
/// Shared by the chat assistant and the MCP server so the two cannot drift.
///
/// # Errors
/// Returns the reason, to be prefixed with the caller's own argument name.
pub fn launch_port_argument(
    value: Option<&serde_json::Value>,
) -> Result<Option<u16>, &'static str> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let port = value.as_u64().ok_or("must be an integer")?;
    match u16::try_from(port) {
        Ok(port) if port != 0 => Ok(Some(port)),
        _ => Err("must be between 1 and 65535"),
    }
}

/// A real, held `127.0.0.1:<port>` listener proving the port is bindable now.
///
/// The lease is the collision check: it is acquired before any manifest, log, or
/// child process exists, and [`LoopbackPortLease::release`] drops the socket
/// immediately before the engine child is spawned so the child can bind it. The
/// window between release and the child's bind is unavoidable without engine
/// socket-passing; it is far narrower than the previous "bind and hope" launch.
#[derive(Debug)]
pub struct LoopbackPortLease {
    port: u16,
    listener: Option<TcpListener>,
}

impl LoopbackPortLease {
    #[must_use]
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// True while this lease still holds the socket open.
    ///
    /// No production caller needs this: `release` is the only thing that ever
    /// changes it, and callers already know whether they called `release`. It
    /// stays `pub` because downstream crates' tests assert on it directly
    /// (e.g. `apps/rocm`'s `serve_port` tests), where `#[cfg(test)]` here
    /// would not apply.
    #[must_use]
    pub const fn is_held(&self) -> bool {
        self.listener.is_some()
    }

    /// Close the socket and hand the port to the caller. Call this immediately
    /// before spawning the process that will bind it.
    pub fn release(mut self) -> u16 {
        self.listener = None;
        self.port
    }

    /// A lease over a port this process never probed, for custom hosts where the
    /// engine, not the CLI, owns bind success or failure.
    #[must_use]
    pub const fn engine_owned(port: u16) -> Self {
        Self {
            port,
            listener: None,
        }
    }
}

/// Try to take an exclusive IPv4-loopback lease on `port`.
///
/// Errors are returned verbatim so callers can distinguish "occupied"
/// ([`std::io::ErrorKind::AddrInUse`], the only condition that should advance an
/// automatic scan) from a privileged or unavailable address, which must fail
/// immediately rather than silently choosing a different port.
pub fn lease_loopback_port(port: u16) -> std::io::Result<LoopbackPortLease> {
    let listener = TcpListener::bind(std::net::SocketAddrV4::new(
        std::net::Ipv4Addr::LOCALHOST,
        port,
    ))?;
    Ok(LoopbackPortLease {
        port,
        listener: Some(listener),
    })
}

/// [`lease_loopback_port`], but mapped to an `anyhow::Error`.
///
/// Only uses `in_use_message` for a genuine collision
/// ([`std::io::ErrorKind::AddrInUse`]). Any other bind failure (permission
/// denied, address unavailable, ...) gets its own generic message instead —
/// mislabelling those as "in use" sends the user to stop a service that
/// isn't the actual problem. Mirrors `rocm serve`'s own
/// `explicit_bind_error`; shared by the CLI's restart re-check and
/// `rocmd`'s recovery re-check so neither duplicates (or drifts from) that
/// distinction.
pub fn lease_loopback_port_or_bind_error(
    port: u16,
    in_use_message: impl std::fmt::Display,
) -> anyhow::Result<LoopbackPortLease> {
    lease_loopback_port(port).map_err(|error| bind_error(port, &error, in_use_message))
}

/// How long [`wait_for_lingering_socket`] waits: one Linux `TIME-WAIT` period
/// (60 seconds) with a margin.
///
/// The e2e harness waits for the same state longer, 90 seconds in
/// `wait_for_port_usable_killing` (`tests/e2e-cucumber/tests/e2e/serving_steps.rs`).
pub const LINGERING_SOCKET_WAIT: Duration = Duration::from_secs(75);

/// How often a wait for a lingering socket tries the bind again.
const LINGERING_SOCKET_POLL: Duration = Duration::from_secs(1);

/// How long one probe connection to the port may take before it counts as not
/// accepted. A loopback connect to a port with nothing on it is refused at once,
/// so this is only reached when a listener's accept queue is full or the
/// connection is dropped; such a listener reads as not accepting.
const LOOPBACK_PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// Whether anything accepts a TCP connection on `127.0.0.1:<port>`.
fn loopback_port_accepts(port: u16) -> bool {
    std::net::TcpStream::connect_timeout(
        &std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port)),
        LOOPBACK_PROBE_TIMEOUT,
    )
    .is_ok()
}

/// Wait, up to `wait`, for a port that cannot be bound although nothing listens
/// on it.
///
/// A server that closed a connection first leaves a socket on its port in
/// `TIME-WAIT` for about a minute (Linux). When that server's listening socket
/// did not set `SO_REUSEADDR` the socket inherits that, and then no process holds
/// the port, a connect to it is refused, and a bind fails with `AddrInUse` even
/// with `SO_REUSEADDR` set on the new socket. The comment on
/// `wait_for_port_usable_killing` in the e2e harness
/// (`tests/e2e-cucumber/tests/e2e/serving_steps.rs`) records this state as seen
/// with a Lemonade server. A server that does set the option never leaves it, and
/// there this returns at once.
///
/// It returns as soon as `try_bind` succeeds, something accepts connections on the
/// port, `try_bind` fails for any other reason, or `wait` has run out. It never
/// fails: the caller binds the port itself next and reports what it finds, with
/// its own message. `on_wait` is called once, with the port and `wait`, when the
/// first retry starts, so the caller can say why it is not returning yet.
///
/// `wait` bounds when the next attempt may start, not when the last one ends: the
/// deadline is checked between attempts, so a `try_bind` that takes time runs past
/// it by at most its own duration. The restart's attempt waits for the launch
/// lock, up to `restart_launch_lock_timeout` in `apps/rocm/src/service_control.rs`
/// (`bind_probe_under_launch_lock`), so a restart can take that much longer than
/// `wait`.
///
/// The state this waits out is Linux's. It retries only on `AddrInUse`, so any
/// other bind failure ends the wait at once, as
/// `a_bind_failure_that_is_not_a_collision_is_not_waited_for` pins: on Windows
/// that includes the `PermissionDenied` a reserved or excluded port gives (see
/// the automatic port scan in `apps/rocm/src/serve_port.rs`), which a restart
/// refuses as it did before this wait. Whether a socket lingering on Windows is
/// reported as `AddrInUse` has not been checked; where it is not, the wait ends
/// at once and the restart refuses as before.
///
/// `try_bind` makes one attempt to bind the port and drops the socket again, and
/// reports `AddrInUse` for the collision this waits out. The caller supplies it
/// because a bind here takes the port for a moment, and a caller that must not
/// take it from a launch in flight makes the attempt under that launch's lock; the
/// wait itself sleeps between attempts, so a lock taken inside `try_bind` is not
/// held while it does.
pub fn wait_for_lingering_socket(
    port: u16,
    wait: Duration,
    mut on_wait: impl FnMut(u16, Duration),
    mut try_bind: impl FnMut() -> std::io::Result<()>,
) {
    let deadline = Instant::now() + wait;
    let mut announced = false;
    wait_until_bindable(&mut try_bind, &|| loopback_port_accepts(port), &mut || {
        if Instant::now() >= deadline {
            return false;
        }
        if !announced {
            announced = true;
            on_wait(port, wait);
        }
        std::thread::sleep(LINGERING_SOCKET_POLL);
        true
    });
}

/// The decision half of [`wait_for_lingering_socket`], with the bind, the connect
/// probe and the wait supplied so each branch is tested without a real socket or a
/// real minute. `keep_waiting` sleeps and returns whether the budget allows
/// another try.
fn wait_until_bindable(
    bind: &mut dyn FnMut() -> std::io::Result<()>,
    accepts: &dyn Fn() -> bool,
    keep_waiting: &mut dyn FnMut() -> bool,
) {
    loop {
        match bind() {
            Err(error)
                if error.kind() == std::io::ErrorKind::AddrInUse
                    && !accepts()
                    && keep_waiting() => {}
            _ => return,
        }
    }
}

/// Pure error-mapping half of [`lease_loopback_port_or_bind_error`], split out
/// so the `AddrInUse`-vs-other-error distinction is tested against a
/// synthetic `io::Error` rather than needing a real bind failure (a
/// privileged port, an unavailable address) that is not reliably
/// reproducible in CI.
fn bind_error(
    port: u16,
    error: &std::io::Error,
    in_use_message: impl std::fmt::Display,
) -> anyhow::Error {
    if error.kind() == std::io::ErrorKind::AddrInUse {
        anyhow::anyhow!("{in_use_message}")
    } else {
        anyhow::anyhow!("failed to reserve port {port}: {error}")
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        // Best-effort: an unlock failure only means the OS releases it slightly
        // later (at the latest when the file handle closes), never a lost lock.
        let _ = self.file.unlock();
    }
}

#[cfg(unix)]
#[allow(unsafe_code)] // libc FFI (pre_exec/setsid)
pub fn detach_command_session(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
}

#[cfg(not(unix))]
// Platform stub. The `cfg` sibling calls non-const code, so making only this
// arm `const` would give the two platforms different signatures and push
// `missing_const_for_fn` onto every caller in turn.
#[allow(clippy::missing_const_for_fn)]
pub fn detach_command_session(_command: &mut Command) {}

#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn spawn_windows_no_inherit(
    program: &Path,
    args: &[String],
    env_overrides: &[(&str, &Path)],
    creation_flags: u32,
    hide_window: bool,
    std_handles: Option<(
        windows_sys::Win32::Foundation::HANDLE,
        windows_sys::Win32::Foundation::HANDLE,
    )>,
    settle: Option<Duration>,
) -> Result<DetachedSpawn> {
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::CloseHandle;

    let mut command_line = windows_command_line(program.as_os_str(), args);
    let application_name = nul_terminated_wide(program.as_os_str());
    let mut environment = windows_environment_block(env_overrides);
    let mut startup_info = STARTUPINFOW {
        cb: std::mem::size_of::<STARTUPINFOW>() as u32,
        ..Default::default()
    };
    if hide_window {
        const SW_HIDE: u16 = 0;
        startup_info.dwFlags |= STARTF_USESHOWWINDOW;
        startup_info.wShowWindow = SW_HIDE;
    }
    if let Some((stdout_handle, stderr_handle)) = std_handles {
        startup_info.dwFlags |= STARTF_USESTDHANDLES;
        startup_info.hStdInput = null_mut();
        startup_info.hStdOutput = stdout_handle;
        startup_info.hStdError = stderr_handle;
    }
    // `bInheritHandles` is all-or-nothing, so the two log handles cannot be
    // passed without an explicit list naming them: the child would otherwise
    // inherit every inheritable handle this process holds. See
    // `InheritedHandleList`.
    let mut inherited = std_handles
        .map(|handles| InheritedHandleList::for_handles(&<[_; 2]>::from(handles)))
        .transpose()?;
    let mut startup_info_ex = STARTUPINFOEXW {
        StartupInfo: startup_info,
        lpAttributeList: inherited
            .as_mut()
            .map_or_else(null_mut, InheritedHandleList::as_ptr),
    };
    startup_info_ex.StartupInfo.cb = if inherited.is_some() {
        std::mem::size_of::<STARTUPINFOEXW>() as u32
    } else {
        std::mem::size_of::<STARTUPINFOW>() as u32
    };
    let creation_flags = if inherited.is_some() {
        creation_flags | EXTENDED_STARTUPINFO_PRESENT
    } else {
        creation_flags
    };
    let mut process_info = PROCESS_INFORMATION::default();
    let created = unsafe {
        CreateProcessW(
            application_name.as_ptr(),
            command_line.as_mut_ptr(),
            null(),
            null(),
            i32::from(std_handles.is_some()),
            creation_flags,
            environment.as_mut_ptr().cast(),
            null(),
            (&raw const startup_info_ex).cast::<STARTUPINFOW>(),
            &raw mut process_info,
        )
    };
    drop(inherited);
    if created == 0 {
        bail!(
            "failed to launch detached process {}: {}",
            program.display(),
            std::io::Error::last_os_error()
        );
    }
    // Observe the child *before* the handle is closed. Waiting on this handle is
    // race-free; re-opening the process later by PID would not be, since Windows
    // recycles PIDs and the PID could by then belong to something else.
    let early_exit_code =
        settle.and_then(|settle| unsafe { observe_early_exit(process_info.hProcess, settle) });
    unsafe {
        CloseHandle(process_info.hThread);
        CloseHandle(process_info.hProcess);
    }
    Ok(DetachedSpawn {
        pid: process_info.dwProcessId,
        early_exit_code,
    })
}

/// The `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` that confines a spawn's inheritance
/// to the handles it was actually given.
///
/// `CreateProcessW` takes one `bInheritHandles` flag for the whole process, so
/// handing it std handles otherwise lets the child inherit *every* inheritable
/// handle this process holds. For a detached child that outlives us that is not
/// merely untidy: `rocm serve` is itself usually spawned with its stdout on a
/// pipe, and that handle arrives here inheritable, so the engine would hold the
/// write end open after `rocm serve` returned and whoever was reading that pipe
/// would never see EOF. ROCMAI-541's Windows e2e lane hung for the full 45-minute
/// job timeout on exactly that, in `serve-02`.
///
/// The list must outlive the `CreateProcessW` call and is freed on drop. Every
/// handle in it must be inheritable and distinct; the two the caller passes are
/// separate `DuplicateHandle` results, so they are.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
struct InheritedHandleList {
    buffer: Vec<u8>,
    handles: Vec<windows_sys::Win32::Foundation::HANDLE>,
}

#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
impl InheritedHandleList {
    fn for_handles(handles: &[windows_sys::Win32::Foundation::HANDLE]) -> Result<Self> {
        use std::ptr::{null, null_mut};
        use windows_sys::Win32::System::Threading::{
            InitializeProcThreadAttributeList, UpdateProcThreadAttribute,
        };

        let mut size: usize = 0;
        // The sizing call is *expected* to fail with ERROR_INSUFFICIENT_BUFFER;
        // `size` is the output that matters.
        unsafe { InitializeProcThreadAttributeList(null_mut(), 1, 0, &raw mut size) };
        if size == 0 {
            bail!(
                "failed to size the inherited-handle list: {}",
                std::io::Error::last_os_error()
            );
        }
        // Held as a plain buffer until the initialize call succeeds, so the
        // `Drop` that calls `DeleteProcThreadAttributeList` only ever exists
        // for a list that really was initialized.
        let mut buffer = vec![0u8; size];
        let attributes = buffer.as_mut_ptr().cast();
        if unsafe { InitializeProcThreadAttributeList(attributes, 1, 0, &raw mut size) } == 0 {
            bail!(
                "failed to initialize the inherited-handle list: {}",
                std::io::Error::last_os_error()
            );
        }
        let mut list = Self {
            buffer,
            handles: handles.to_vec(),
        };
        let handle_bytes = std::mem::size_of_val(list.handles.as_slice());
        let handle_ptr = list.handles.as_ptr().cast();
        if unsafe {
            UpdateProcThreadAttribute(
                list.as_ptr(),
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                handle_ptr,
                handle_bytes,
                null_mut(),
                null(),
            )
        } == 0
        {
            // `list`'s own drop frees what was just initialized.
            bail!(
                "failed to set the inherited-handle list: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(list)
    }

    const fn as_ptr(
        &mut self,
    ) -> windows_sys::Win32::System::Threading::LPPROC_THREAD_ATTRIBUTE_LIST {
        self.buffer.as_mut_ptr().cast()
    }
}

#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
impl Drop for InheritedHandleList {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Threading::DeleteProcThreadAttributeList;

        unsafe { DeleteProcThreadAttributeList(self.as_ptr()) };
    }
}

/// Wait up to `settle` for `process` to exit, reporting its exit code if it did.
///
/// Returns `None` both when the process is still running and when the wait or
/// the exit-code read failed, so a failed query degrades to "assume it is alive"
/// rather than reporting a startup failure that may not have happened
/// (`observe_early_exit_reads_a_failed_wait_or_query_as_still_running` drives
/// both failures).
///
/// # Safety
///
/// `process` must not be closed for the duration of the call, and this function
/// does not close it. Any other value is memory-safe: a handle that is not
/// waitable fails the wait, and a process handle without a query right fails
/// the exit-code read, both of which return `None`. The only caller passes the
/// `hProcess` that `CreateProcessW` just returned, which carries full access
/// (`PROCESS_ALL_ACCESS`), so the rights the two calls need are always present:
/// `SYNCHRONIZE` for `WaitForSingleObject`, and `PROCESS_QUERY_LIMITED_INFORMATION`
/// (or the broader `PROCESS_QUERY_INFORMATION`) for `GetExitCodeProcess`.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
unsafe fn observe_early_exit(
    process: windows_sys::Win32::Foundation::HANDLE,
    settle: Duration,
) -> Option<u32> {
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;

    if unsafe { WaitForSingleObject(process, wait_timeout_millis(settle)) } != WAIT_OBJECT_0 {
        return None;
    }
    let mut exit_code: u32 = 0;
    if unsafe { GetExitCodeProcess(process, &raw mut exit_code) } == 0 {
        return None;
    }
    Some(exit_code)
}

/// Clamp a wait budget to the `u32` milliseconds `WaitForSingleObject` takes,
/// never yielding `INFINITE`.
///
/// `INFINITE` is `u32::MAX`, so a saturating conversion of a long duration would
/// silently turn a bounded startup check into one that blocks until the child
/// exits. Cap one millisecond below it instead.
#[cfg(any(windows, test))]
fn wait_timeout_millis(budget: Duration) -> u32 {
    const LONGEST_FINITE_WAIT_MS: u128 = (u32::MAX - 1) as u128;
    budget.as_millis().min(LONGEST_FINITE_WAIT_MS) as u32
}

#[cfg(windows)]
fn nul_terminated_wide(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn windows_command_line(program: &OsStr, args: &[String]) -> Vec<u16> {
    let mut command = quote_windows_arg(&program.to_string_lossy());
    for arg in args {
        command.push(' ');
        command.push_str(&quote_windows_arg(arg));
    }
    OsStr::new(&command)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

#[cfg(windows)]
fn quote_windows_arg(arg: &str) -> String {
    if !arg.is_empty()
        && !arg
            .chars()
            .any(|ch| matches!(ch, ' ' | '\t' | '\n' | '\r' | '"'))
    {
        return arg.to_owned();
    }
    let mut quoted = String::from("\"");
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                quoted.extend(std::iter::repeat_n('\\', backslashes * 2 + 1));
                quoted.push('"');
                backslashes = 0;
            }
            _ => {
                quoted.extend(std::iter::repeat_n('\\', backslashes));
                backslashes = 0;
                quoted.push(ch);
            }
        }
    }
    quoted.extend(std::iter::repeat_n('\\', backslashes * 2));
    quoted.push('"');
    quoted
}

#[cfg(windows)]
fn windows_environment_block(env_overrides: &[(&str, &Path)]) -> Vec<u16> {
    let mut env = BTreeMap::<String, OsString>::new();
    for (key, value) in std::env::vars_os() {
        let key_string = key.to_string_lossy().to_string();
        env.insert(
            key_string.to_ascii_uppercase(),
            OsString::from(format!("{}={}", key_string, value.to_string_lossy())),
        );
    }
    for (key, value) in env_overrides {
        env.insert(
            key.to_ascii_uppercase(),
            OsString::from(format!("{}={}", key, value.display())),
        );
    }
    let mut block = Vec::new();
    for entry in env.values() {
        block.extend(entry.encode_wide());
        block.push(0);
    }
    block.push(0);
    block
}

/// Property tests for [`walk_process_tree`]; a child module so it can reach
/// the walk while it stays private.
#[cfg(all(test, not(windows)))]
#[path = "process_tree_properties.rs"]
mod tree_properties;

#[cfg(test)]
mod tests {
    use super::*;

    /// ROCMAI-541, and the only check that runs on the platform the bug was
    /// reported on: a detached child's stdout AND stderr must both reach the
    /// log file the caller named.
    ///
    /// `spawn_detached_no_inherit` attaches neither, which is what lost a
    /// failing `__engine-serve-http`'s reason on Windows. Nothing else in the
    /// suite covers that: the liveness test is Unix-only, and the
    /// scripted-engine e2e scenarios run on the Linux no-GPU lane, where the
    /// Unix `attach_background_stdio` branch does the attaching and this code
    /// never executes.
    ///
    /// stderr matters more than stdout here — an engine's final error chain is
    /// printed there — so both streams are asserted, not just the easy one.
    #[cfg(windows)]
    #[test]
    fn a_detached_child_writes_both_streams_into_the_log() {
        const OUT_MARKER: &str = "rocmai541-stdout-reached-the-log";
        const ERR_MARKER: &str = "rocmai541-stderr-reached-the-log";

        // Plain pid, no thread id: `ThreadId`'s Debug form is `ThreadId(2)`, and
        // `quote_windows_arg` only quotes an argument containing whitespace or a
        // quote — so a path carrying cmd's own metacharacters reaches it bare and
        // `(` ends the token early. Only this test uses this name, so the pid
        // alone keeps it unique.
        let dir =
            std::env::temp_dir().join(format!("rocm-core-detached-log-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create the fixture dir");

        // A .bat rather than `cmd /c "echo a & echo b 1>&2"`: `CreateProcessW`
        // cannot run a .bat directly, but handing cmd a single path argument
        // sidesteps cmd's quoting rules entirely, which an inline compound
        // command would otherwise have to survive.
        let script = dir.join("emit.bat");
        fs::write(
            &script,
            format!("@echo off\r\necho {OUT_MARKER}\r\necho {ERR_MARKER} 1>&2\r\n"),
        )
        .expect("write the fixture script");
        let log_path = dir.join("service.log");

        let comspec = std::env::var_os("COMSPEC")
            .unwrap_or_else(|| OsString::from(r"C:\Windows\System32\cmd.exe"));
        // Zero settle: this test is about the log attachment, not the startup
        // watch, and a child that is meant to exit immediately must not be
        // reported as having died inside the window.
        let pid = spawn_detached_with_log_watching_startup(
            Path::new(&comspec),
            &["/c".to_owned(), script.to_string_lossy().into_owned()],
            &[],
            &log_path,
            std::time::Duration::from_millis(0),
        )
        .expect("spawn the detached child")
        .pid;

        let exit_code = wait_for_process_exit(pid).expect("wait for the detached child");
        let log = fs::read(&log_path).map_or_else(
            |error| panic!("failed to read {}: {error}", log_path.display()),
            |bytes| String::from_utf8_lossy(&bytes).into_owned(),
        );
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(exit_code, 0, "fixture child failed; log was:\n{log}");
        assert!(
            log.contains(OUT_MARKER),
            "the child's stdout never reached the log:\n{log}"
        );
        assert!(
            log.contains(ERR_MARKER),
            "the child's stderr never reached the log, which is the half that \
             carries an engine's error chain:\n{log}"
        );
    }
    use crate::test_support::TestRoot;
    use std::process::Stdio;

    /// A system tool is started from the system directory, never by a bare name
    /// that `PATH` could resolve to something else; with no directory it falls
    /// back to the bare name.
    #[test]
    fn a_system_tool_is_resolved_under_the_system_directory() {
        let dir = PathBuf::from("C:\\Windows").join("System32");
        let path = system_tool_path(Some(dir.clone()), "taskkill.exe");
        assert_eq!(path, dir.join("taskkill.exe"));
        assert!(path.ends_with(Path::new("System32").join("taskkill.exe")));
        assert!(!path.parent().unwrap().as_os_str().is_empty());

        assert_eq!(
            system_tool_path(None, "tasklist.exe"),
            PathBuf::from("tasklist.exe")
        );
        assert_eq!(
            system_tool_path(Some(PathBuf::new()), "tasklist.exe"),
            PathBuf::from("tasklist.exe"),
            "an empty directory is no directory"
        );
    }

    /// A failed `OpenProcess` is a gone process only for the code that means
    /// "no such process". Access denied, which a live process the caller may not
    /// open sets, and any code that is not known are not an exit.
    #[test]
    fn a_failed_open_is_gone_only_for_no_such_process() {
        const ERROR_ACCESS_DENIED: i32 = 5;
        assert_eq!(classify_open_failure(Some(87)), ProcessProbe::Gone);
        assert_eq!(
            classify_open_failure(Some(ERROR_ACCESS_DENIED)),
            ProcessProbe::Unqueryable
        );
        // The codes around the two that matter, and no code at all.
        for code in [Some(0), Some(6), Some(31), Some(299), Some(-1), None] {
            assert_eq!(
                classify_open_failure(code),
                ProcessProbe::Unqueryable,
                "{code:?}"
            );
        }
    }

    /// An opened handle's exit code: still active is running, any other code is
    /// gone, and a failed query (whatever the code it left behind) is neither.
    #[test]
    fn an_exit_code_query_is_running_gone_or_unqueryable() {
        assert_eq!(classify_exit_query(true, 259), ProcessProbe::Running);
        assert_eq!(classify_exit_query(true, 0), ProcessProbe::Gone);
        assert_eq!(classify_exit_query(true, 1), ProcessProbe::Gone);
        assert_eq!(classify_exit_query(false, 0), ProcessProbe::Unqueryable);
        assert_eq!(classify_exit_query(false, 259), ProcessProbe::Unqueryable);
    }

    /// Off Windows, a PID that is running (including one the caller may not
    /// signal) probes as running and an absent one as gone, matching
    /// [`process_is_running`].
    #[cfg(not(windows))]
    #[test]
    fn the_probe_agrees_with_process_is_running_off_windows() {
        let own = std::process::id();
        assert_eq!(probe_process(own), ProcessProbe::Running);
        assert_eq!(probe_process(0), ProcessProbe::Gone);
        assert_eq!(probe_process(999_999_998), ProcessProbe::Gone);
    }

    const LOCK_CHILD_PATH_ENV: &str = "ROCM_CORE_TEST_LOCK_PATH";
    const LOCK_CHILD_READY_ENV: &str = "ROCM_CORE_TEST_LOCK_READY";
    const HANDOFF_PORT_ENV: &str = "ROCM_CORE_TEST_HANDOFF_PORT";

    fn lock_test_dir(label: &str) -> TestRoot {
        TestRoot::new(label)
    }

    /// Re-run this test binary, executing exactly one `#[ignore]`d helper test in
    /// a genuinely separate process. Cross-process locking and socket handoff
    /// cannot be proven inside one process.
    fn spawn_helper_test(name: &str, envs: &[(&str, String)]) -> std::process::Child {
        let exe = std::env::current_exe().expect("test binary path");
        let mut command = Command::new(exe);
        command
            .arg(name)
            .arg("--exact")
            .arg("--ignored")
            .arg("--test-threads")
            .arg("1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (key, value) in envs {
            command.env(key, value);
        }
        command.spawn().expect("spawn helper test process")
    }

    #[test]
    fn canonical_loopback_host_is_only_the_exact_default_address() {
        assert!(is_canonical_loopback_host(DEFAULT_LOCAL_HOST));
        assert!(is_canonical_loopback_host("  127.0.0.1  "));
        // Everything else is a "custom host": explicit port, engine-owned bind.
        for host in [
            "localhost",
            "::1",
            "0.0.0.0",
            "127.0.0.2",
            "192.168.1.4",
            "",
        ] {
            assert!(
                !is_canonical_loopback_host(host),
                "{host} must not be treated as the canonical loopback host"
            );
        }
    }

    #[test]
    fn bounded_file_lock_excludes_independent_handles_and_fails_closed_on_timeout() {
        let root = lock_test_dir("core-bounded-lock-exclusive");
        let path = root.join("launch.lock");
        let held = FileLock::acquire_bounded(&path, Duration::from_secs(5)).expect("first holder");
        assert_eq!(held.path(), path.as_path());

        // A second, independent file handle must contend on the OS lock rather
        // than sail through, and must give up with an actionable error.
        let started = Instant::now();
        let error = FileLock::acquire_bounded(&path, Duration::from_millis(200))
            .expect_err("a held lock must not be acquired twice");
        assert!(
            started.elapsed() >= Duration::from_millis(200),
            "waiter returned before its deadline"
        );
        let message = format!("{error:#}");
        assert!(message.contains("timed out"), "{message}");

        drop(held);
        FileLock::acquire_bounded(&path, Duration::from_secs(5))
            .expect("lock is free once the guard is dropped");
    }

    #[test]
    #[ignore = "spawned as a child process by bounded_file_lock_is_released_when_the_holder_process_exits"]
    fn bounded_file_lock_child_holder() {
        let Ok(path) = std::env::var(LOCK_CHILD_PATH_ENV) else {
            return;
        };
        let ready = std::env::var(LOCK_CHILD_READY_ENV).expect("ready-file path");
        let guard = FileLock::acquire_bounded(Path::new(&path), Duration::from_secs(10))
            .expect("child acquires the shared lock");
        fs::write(&ready, "held").expect("signal that the child holds the lock");
        thread::sleep(Duration::from_millis(300));
        // Leak the guard so the lock is released by process exit alone — that is
        // the property a crashed launcher depends on.
        std::mem::forget(guard);
    }

    #[test]
    fn bounded_file_lock_is_released_when_the_holder_process_exits() {
        let dir = lock_test_dir("core-bounded-lock-crossproc");
        let path = dir.join("launch.lock");
        let ready = dir.join("child-ready");
        let mut child = spawn_helper_test(
            "process::tests::bounded_file_lock_child_holder",
            &[
                (LOCK_CHILD_PATH_ENV, path.display().to_string()),
                (LOCK_CHILD_READY_ENV, ready.display().to_string()),
            ],
        );

        let deadline = Instant::now() + Duration::from_mins(1);
        while !ready.exists() {
            assert!(
                Instant::now() < deadline,
                "child never reported holding the lock"
            );
            thread::sleep(Duration::from_millis(25));
        }

        let busy = FileLock::acquire_bounded(&path, Duration::from_millis(50))
            .expect_err("the lock must be exclusive across processes");
        assert!(format!("{busy:#}").contains("timed out"));

        let status = child.wait().expect("child holder exits");
        assert!(status.success(), "child holder failed: {status}");
        FileLock::acquire_bounded(&path, Duration::from_secs(10))
            .expect("the OS releases the lock when the holding process exits");
    }

    #[test]
    fn loopback_lease_blocks_a_second_bind_until_released() {
        let ephemeral = TcpListener::bind(("127.0.0.1", 0)).expect("ephemeral bind");
        let port = ephemeral.local_addr().expect("local addr").port();
        drop(ephemeral);

        let lease = lease_loopback_port(port).expect("free port leases");
        assert_eq!(lease.port(), port);
        assert!(lease.is_held());
        let conflict = lease_loopback_port(port).expect_err("a held port must not lease twice");
        assert_eq!(conflict.kind(), std::io::ErrorKind::AddrInUse);

        assert_eq!(lease.release(), port);
        lease_loopback_port(port).expect("the port is bindable again after release");
    }

    fn in_use() -> std::io::Result<()> {
        Err(std::io::Error::from(std::io::ErrorKind::AddrInUse))
    }

    #[test]
    fn a_port_nothing_listens_on_is_waited_for_until_it_can_be_bound() {
        let mut attempts = 0;
        let mut waits = 0;
        wait_until_bindable(
            &mut || {
                attempts += 1;
                if attempts < 3 { in_use() } else { Ok(()) }
            },
            &|| false,
            &mut || {
                waits += 1;
                true
            },
        );
        assert_eq!((attempts, waits), (3, 2));
    }

    #[test]
    fn a_port_something_accepts_connections_on_is_not_waited_for() {
        let mut waits = 0;
        wait_until_bindable(&mut in_use, &|| true, &mut || {
            waits += 1;
            true
        });
        assert_eq!(waits, 0, "a held port must not cost the caller a wait");
    }

    #[test]
    fn the_wait_ends_when_its_budget_is_spent() {
        let mut attempts = 0;
        let mut budget = 2;
        wait_until_bindable(
            &mut || {
                attempts += 1;
                in_use()
            },
            &|| false,
            &mut || {
                budget -= 1;
                budget >= 0
            },
        );
        assert_eq!(attempts, 3, "one bind per wait granted, plus the first");
    }

    #[test]
    fn a_bind_failure_that_is_not_a_collision_is_not_waited_for() {
        let mut waits = 0;
        wait_until_bindable(
            &mut || Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
            &|| false,
            &mut || {
                waits += 1;
                true
            },
        );
        assert_eq!(waits, 0);
    }

    #[test]
    fn the_probe_sees_a_listener_and_a_closed_port_differently() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        assert!(loopback_port_accepts(port), "a listening port accepts");
        drop(listener);
        // A port number just released can be taken by a test running in parallel
        // before it is probed, so look for one that is closed when it is probed.
        let refused = (0..50).any(|_| {
            let closed = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
            let port = closed.local_addr().expect("addr").port();
            drop(closed);
            !loopback_port_accepts(port)
        });
        assert!(refused, "a closed port refuses");
    }

    #[test]
    fn a_free_port_returns_at_once_without_announcing() {
        let ephemeral = TcpListener::bind(("127.0.0.1", 0)).expect("ephemeral bind");
        let port = ephemeral.local_addr().expect("local addr").port();
        drop(ephemeral);
        wait_for_lingering_socket(
            port,
            Duration::from_secs(30),
            |_, _| panic!("a free port is not waited for"),
            || lease_loopback_port(port).map(drop),
        );
    }

    #[test]
    fn a_port_a_live_listener_holds_returns_at_once() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let started = Instant::now();
        wait_for_lingering_socket(
            port,
            Duration::from_secs(30),
            |_, _| panic!("a held port is not waited for"),
            || lease_loopback_port(port).map(drop),
        );
        assert!(started.elapsed() < Duration::from_secs(10));
        drop(listener);
    }

    /// A port that stays unbindable with nothing listening on it, made by a
    /// listener that does not set `SO_REUSEADDR` closing a connection first (what
    /// `std`'s listener cannot do: it always sets the option). `None` where there
    /// is no python3 to make one.
    #[cfg(target_os = "linux")]
    fn lingering_port() -> Option<u16> {
        const SCRIPT: &str = "import socket,time\n\
            s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen()\n\
            p=s.getsockname()[1]\n\
            c=socket.create_connection(('127.0.0.1',p)); a,_=s.accept()\n\
            a.close(); time.sleep(0.2); c.close(); s.close()\n\
            print(p)\n";
        let output = std::process::Command::new("python3")
            .args(["-I", "-c", SCRIPT])
            .output()
            .ok()?;
        String::from_utf8(output.stdout).ok()?.trim().parse().ok()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_lingering_socket_is_waited_for_until_the_budget_is_spent() {
        let Some(port) = lingering_port() else {
            eprintln!("skipped: python3 could not make a lingering socket here");
            return;
        };
        let refused = lease_loopback_port(port).expect_err("the lingering socket blocks the bind");
        assert_eq!(refused.kind(), std::io::ErrorKind::AddrInUse);
        assert!(!loopback_port_accepts(port), "nothing listens on it");

        let mut announced = Vec::new();
        let started = Instant::now();
        let mut attempts = 0;
        wait_for_lingering_socket(
            port,
            Duration::from_secs(2),
            |p, wait| announced.push((p, wait)),
            || {
                attempts += 1;
                lease_loopback_port(port).map(drop)
            },
        );
        assert!(attempts >= 2, "the wait retried the bind: {attempts}");
        assert_eq!(announced, [(port, Duration::from_secs(2))]);
        assert!(
            started.elapsed() >= Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        assert!(
            lease_loopback_port(port).is_err(),
            "TIME-WAIT lasts a minute, far past this wait"
        );
    }

    #[test]
    fn bind_error_labels_only_a_genuine_collision_as_in_use() {
        let in_use = bind_error(
            9000,
            &std::io::Error::from(std::io::ErrorKind::AddrInUse),
            "its port is in use",
        );
        assert_eq!(in_use.to_string(), "its port is in use");

        let other = bind_error(
            9000,
            &std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            "its port is in use",
        );
        assert_ne!(other.to_string(), "its port is in use");
        assert!(other.to_string().contains("9000"));
    }

    #[test]
    fn engine_owned_lease_holds_no_socket() {
        // Custom hosts get a port carrier, never a loopback probe.
        let lease = LoopbackPortLease::engine_owned(8000);
        assert_eq!(lease.port(), 8000);
        assert!(!lease.is_held());
    }

    #[test]
    #[ignore = "spawned as a child process by released_loopback_lease_is_immediately_bindable_by_another_process"]
    fn loopback_handoff_child() {
        let Ok(port) = std::env::var(HANDOFF_PORT_ENV) else {
            return;
        };
        let port: u16 = port.parse().expect("handoff port");
        let lease = lease_loopback_port(port).expect("child binds the released port");
        assert_eq!(lease.port(), port);
    }

    #[test]
    fn released_loopback_lease_is_immediately_bindable_by_another_process() {
        let ephemeral = TcpListener::bind(("127.0.0.1", 0)).expect("ephemeral bind");
        let port = ephemeral.local_addr().expect("local addr").port();
        drop(ephemeral);
        let lease = lease_loopback_port(port).expect("parent leases the port");
        assert_eq!(lease.release(), port);

        let status = spawn_helper_test(
            "process::tests::loopback_handoff_child",
            &[(HANDOFF_PORT_ENV, port.to_string())],
        )
        .wait()
        .expect("handoff child exits");
        assert!(
            status.success(),
            "a separate process must bind the port immediately after the lease is released"
        );
    }

    #[test]
    fn wait_timeout_millis_keeps_the_startup_wait_bounded() {
        assert_eq!(wait_timeout_millis(Duration::from_millis(200)), 200);
        assert_eq!(wait_timeout_millis(Duration::ZERO), 0);
        // Sub-millisecond budgets truncate to a poll rather than rounding up.
        assert_eq!(wait_timeout_millis(Duration::from_micros(900)), 0);
        // A budget past the `u32` millisecond range must never land on
        // `INFINITE` (`u32::MAX`), which would block until the child exits.
        let huge = wait_timeout_millis(Duration::from_secs(u64::from(u32::MAX)));
        assert_eq!(huge, u32::MAX - 1);
        assert_ne!(huge, u32::MAX);
    }

    /// Watching a detached spawn must surface a child that died during startup.
    /// Only meaningful on Windows: the detached spawn primitives return a bare
    /// PID there, so this wait is the only chance to notice the exit.
    ///
    /// It also pins what `DetachedSpawn::early_exit_code` documents: the exit is
    /// reported when it happens, not when the window runs out. The window is far
    /// longer than `cmd /C exit` takes, so a wait that sat it out fails the
    /// elapsed-time check rather than passing slowly.
    #[cfg(windows)]
    #[test]
    fn watched_detached_spawn_reports_a_child_that_exits_immediately() {
        let window = Duration::from_secs(30);
        let started = std::time::Instant::now();
        // Each token is a separate argument so the assembled command line needs no
        // quoting, keeping `cmd.exe`'s quote-stripping rules out of the test.
        let spawn = spawn_detached_no_inherit_watching_startup(
            &test_system32_tool("cmd.exe"),
            &["/C".to_owned(), "exit".to_owned(), "7".to_owned()],
            &[],
            window,
        )
        .expect("spawn should succeed");
        let elapsed = started.elapsed();
        assert_eq!(spawn.early_exit_code, Some(7));
        assert_ne!(spawn.pid, 0);
        assert!(
            elapsed < window / 2,
            "the exit must be reported as soon as the child exits, not at the end of \
             the {window:?} window (took {elapsed:?})"
        );
    }

    /// The converse: a child that is still running must not be reported as a
    /// startup failure, or every successful launch would be rejected.
    #[cfg(windows)]
    #[test]
    fn watched_detached_spawn_does_not_report_a_child_that_keeps_running() {
        // `ping` against localhost is the dependency-free Windows sleep, and ~9s
        // outlasts the 200 ms observation window by well over an order of
        // magnitude. Spawned directly rather than through `cmd /C` so the
        // returned PID is the process the test has to clean up: on Windows
        // `terminate_process_tree` is plain `terminate_process`, so an
        // intermediate shell would leave `ping` orphaned.
        let spawn = spawn_detached_no_inherit_watching_startup(
            &test_system32_tool("ping.exe"),
            &["-n".to_owned(), "10".to_owned(), "127.0.0.1".to_owned()],
            &[],
            Duration::from_millis(200),
        )
        .expect("spawn should succeed");
        // Clean up before asserting, so a failing assertion cannot leak the child.
        let early_exit_code = spawn.early_exit_code;
        let was_running = process_is_running(spawn.pid);
        let _ = terminate_process(spawn.pid);
        assert_eq!(early_exit_code, None);
        assert!(was_running);
    }

    /// The third outcome: a wait or exit-code read that fails is reported as
    /// "still running" (`None`), never as an exit. Neither failure can be forced
    /// on the full-access handle `CreateProcessW` returns, so each is driven with
    /// a handle that makes that one call fail.
    #[cfg(windows)]
    #[test]
    #[allow(unsafe_code)] // Win32 FFI: drives `observe_early_exit` with handles it must survive
    fn observe_early_exit_reads_a_failed_wait_or_query_as_still_running() {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE};

        // The wait fails: a null handle is not a waitable object, so
        // `WaitForSingleObject` returns `WAIT_FAILED`.
        let wait_failed =
            unsafe { observe_early_exit(std::ptr::null_mut(), Duration::from_millis(50)) };
        assert_eq!(wait_failed, None);

        // The read fails: a process that has exited, opened with `SYNCHRONIZE`
        // only. The wait sees it signalled, and `GetExitCodeProcess`, which
        // needs a query right, is denied. `exited` is kept until the end so
        // its own handle keeps the process object, and so its pid, alive.
        let mut exited = std::process::Command::new(test_system32_tool("cmd.exe"))
            .args(["/C", "exit", "7"])
            .spawn()
            .expect("spawn should succeed");
        exited.wait().expect("the child exits");
        let synchronize_only = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, exited.id()) };
        assert!(!synchronize_only.is_null(), "OpenProcess failed");
        let query_failed =
            unsafe { observe_early_exit(synchronize_only, Duration::from_millis(50)) };
        unsafe { CloseHandle(synchronize_only) };
        drop(exited);
        assert_eq!(query_failed, None);
    }

    /// `CreateProcessW` is called with an explicit application name, so it does
    /// no `PATH` search — the program has to be a full path.
    #[cfg(windows)]
    fn test_system32_tool(exe: &str) -> PathBuf {
        PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into()))
            .join("System32")
            .join(exe)
    }

    #[test]
    fn file_lock_creates_missing_parent_dirs_and_lock_file() {
        let dir =
            std::env::temp_dir().join(format!("rocm-core-filelock-create-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let lock_path = dir.join("nested").join("child").join("guard.lock");
        assert!(!lock_path.exists(), "precondition: lock file absent");

        let guard = FileLock::acquire(&lock_path).expect("acquire creates parents");
        assert!(lock_path.is_file(), "lock file is created on acquire");
        assert_eq!(guard.path(), lock_path.as_path());
        drop(guard);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_lock_serializes_concurrent_holders() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir =
            std::env::temp_dir().join(format!("rocm-core-filelock-excl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let lock_path = dir.join("guard.lock");

        // First holder takes the lock and keeps it until we explicitly release it.
        let held = FileLock::acquire(&lock_path).expect("first acquire");

        let (started_tx, started_rx) = mpsc::channel();
        let (acquired_tx, acquired_rx) = mpsc::channel();
        let thread_path = lock_path;
        let handle = std::thread::spawn(move || {
            started_tx.send(()).expect("signal about-to-acquire");
            // Blocks until the main thread drops `held`.
            let _guard = FileLock::acquire(&thread_path).expect("second acquire");
            acquired_tx.send(()).expect("signal acquired");
        });

        // Ensure the contender has reached its acquire call before we assert it
        // is blocked, so the negative check below is about the lock, not
        // scheduling latency.
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("contender started");
        assert!(
            acquired_rx
                .recv_timeout(Duration::from_millis(300))
                .is_err(),
            "second acquire must block while the first lock is still held"
        );

        // Releasing the first lock lets the contender proceed promptly.
        drop(held);
        acquired_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second acquire proceeds once the first lock is released");
        handle.join().expect("contender thread joins");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_lock_distinct_paths_do_not_contend() {
        let dir = std::env::temp_dir().join(format!(
            "rocm-core-filelock-distinct-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        // Two different lock files are independent; holding one must not block the
        // other in the same process.
        let a = FileLock::acquire(dir.join("a.lock")).expect("acquire a");
        let b = FileLock::acquire(dir.join("b.lock")).expect("acquire b");
        drop(a);
        drop(b);

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod launch_port_argument_tests {
    use super::launch_port_argument;
    use serde_json::json;

    #[test]
    fn absent_or_null_means_automatic() {
        assert_eq!(launch_port_argument(None), Ok(None));
        assert_eq!(launch_port_argument(Some(&json!(null))), Ok(None));
    }

    #[test]
    fn accepts_the_full_valid_range() {
        assert_eq!(launch_port_argument(Some(&json!(1))), Ok(Some(1)));
        assert_eq!(launch_port_argument(Some(&json!(65535))), Ok(Some(65535)));
    }

    #[test]
    fn rejects_malformed_values_instead_of_treating_them_as_absent() {
        for value in [
            json!("8000"),
            json!(8000.5),
            json!(-1),
            json!(true),
            json!([8000]),
        ] {
            assert_eq!(
                launch_port_argument(Some(&value)),
                Err("must be an integer"),
                "{value}"
            );
        }
        for value in [json!(0), json!(65536), json!(u64::MAX)] {
            assert_eq!(
                launch_port_argument(Some(&value)),
                Err("must be between 1 and 65535"),
                "{value}"
            );
        }
    }
}
