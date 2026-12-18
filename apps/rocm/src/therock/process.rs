// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Subprocess and progress-output helpers behind TheRock installs: running
//! and capturing child commands (with the Windows temp-file variants),
//! bounded waits, the progress-line output with its `--json` suppression
//! guard, and unpacking the SDK tarball.
//!
//! `run_uv_capturing_stderr` runs a `uv` command with its stderr piped, keeps
//! the tail of it (optionally mirroring it live) so a failure carries its
//! cause, and appends the guidance for an untrusted certificate when that
//! stderr reports one.
//!
//! Depends on the sibling `io` module for scratch directories; nothing in
//! `io` depends on this one.

use super::io::{linux_temp_dir, windows_temp_dir};
use anyhow::{Context, Result, bail};
use rocm_core::step_progress::{ProgressConfig, StepProgress};
use rocm_core::{
    AppPaths, CertificateClient, Utf8Carry, disk_space, runtime_is_windows,
    runtime_path_for_windows_child, uv_command_env, with_sigpipe_ignored,
    with_untrusted_certificate_guidance,
};
use std::cell::Cell;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

thread_local! {
    /// Set while work runs that must not write to stdout ahead of a command's
    /// own output, such as the `--json` rendering and the startup update check.
    /// [`progress_line`] and the managed-Python installer would otherwise add
    /// lines before the JSON document.
    static SUPPRESS_PROGRESS_OUTPUT: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard that silences [`progress_line`] and redirects managed-Python
/// installer output away from stdout for its lifetime, restoring the prior
/// state on drop (so nested callers compose correctly). The flag is per thread:
/// a line written from another thread is not silenced.
pub(super) struct SuppressProgressOutput {
    previous: bool,
}

impl SuppressProgressOutput {
    pub(super) fn new() -> Self {
        let previous = SUPPRESS_PROGRESS_OUTPUT.with(|flag| flag.replace(true));
        Self { previous }
    }
}

impl Drop for SuppressProgressOutput {
    fn drop(&mut self) {
        let previous = self.previous;
        SUPPRESS_PROGRESS_OUTPUT.with(|flag| flag.set(previous));
    }
}

pub(super) fn progress_output_suppressed() -> bool {
    SUPPRESS_PROGRESS_OUTPUT.with(Cell::get)
}

pub(super) fn progress_line(message: impl AsRef<str>) {
    if progress_output_suppressed() {
        return;
    }
    emit_progress_line(message.as_ref());
}

#[cfg(not(test))]
fn emit_progress_line(message: &str) {
    println!("{message}");
    let _ = std::io::stdout().flush();
}

// In tests, write through a thread-local buffer instead of stdout so a test can
// assert on `progress_line`'s actual output (in particular, that a
// `SuppressProgressOutput` guard held around a call really does silence it),
// rather than only on the suppression flag's own bookkeeping.
#[cfg(test)]
thread_local! {
    pub(super) static PROGRESS_LINE_SINK: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn emit_progress_line(message: &str) {
    PROGRESS_LINE_SINK.with(|sink| sink.borrow_mut().push(message.to_owned()));
}

fn capture_command_output(program: &Path, args: &[&str]) -> Result<Output> {
    if runtime_is_windows() {
        return capture_command_output_with_temp_files(program, args);
    }
    Command::new(program)
        .args(args)
        .output()
        .with_context(|| format!("failed to launch {}", program.display()))
}

fn capture_command_output_with_temp_files(program: &Path, args: &[&str]) -> Result<Output> {
    let temp_dir = windows_temp_dir("rocm-cli-command")?;
    let stdout_path = temp_dir.join("stdout.txt");
    let stderr_path = temp_dir.join("stderr.txt");
    let stdout_file = fs::File::create(&stdout_path)
        .with_context(|| format!("failed to create {}", stdout_path.display()))?;
    let stderr_file = fs::File::create(&stderr_path)
        .with_context(|| format!("failed to create {}", stderr_path.display()))?;
    let status = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .status()
        .with_context(|| format!("failed to launch {}", program.display()))?;
    let stdout = fs::read(&stdout_path).unwrap_or_default();
    let stderr = fs::read(&stderr_path).unwrap_or_default();
    let _ = fs::remove_dir_all(&temp_dir);
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// How long a probe that only reads Python metadata or imports pure-Python
/// packages may run (the `rocm_sdk` probe, the torch alignment read and the
/// installed torch stack read): none of them imports torch, so two minutes is
/// the cold-start allowance the end-to-end lanes give a managed runtime's
/// interpreter (`E2E_PROBE_TIMEOUT_SECS`).
pub(super) const PYTHON_METADATA_PROBE_TIMEOUT: Duration = Duration::from_mins(2);

/// How long the runtime device probe may run: it imports torch, lists the GPUs
/// and launches one kernel on a GPU. The same five minutes as ComfyUI's GPU
/// check (`GPU_CHECK_TIMEOUT` in `comfyui.rs`), which also imports torch and
/// lists the GPUs, so a slow but healthy first import does not fail an install.
pub(super) const RUNTIME_DEVICE_PROBE_TIMEOUT: Duration = Duration::from_mins(5);

/// Run a probe script with extra environment set and return its stdout.
///
/// The script goes to a temp file rather than `python -c`, because the loader
/// search path this exists to set must reach the child through its environment,
/// and a file keeps the invocation identical on every platform.
///
/// The probe has `timeout` to finish. One still running at it is stopped and is
/// an error naming `context_text` and the deadline, never an empty answer that
/// a caller could read as "no GPU". The shared executor stops the interpreter it
/// started and nothing else: a process that interpreter started in turn is not
/// ended, which on Windows can include the real interpreter behind a virtual
/// environment's `python.exe` launcher.
///
/// The output is what the interpreter wrote before it exited plus what arrived
/// within the executor's drain grace afterwards, the gap `docs/host-probing.md`
/// lists as "Late descendant output". The probe scripts in `probe.rs` and
/// `kept_torch.rs` start no process of their own, so the interpreter is the only
/// writer and the gap does not reach them; a script that did start one would not
/// be covered by that.
pub(super) fn capture_python_stdout_with_env(
    python_executable: &Path,
    script: &str,
    env: &[(String, String)],
    context_text: &str,
    timeout: Duration,
) -> Result<String> {
    let temp_root = if runtime_is_windows() {
        windows_temp_dir("rocm-cli-python-probe")?
    } else {
        linux_temp_dir("rocm-cli-python-probe")?
    };
    let script_path = temp_root.join("probe.py");
    fs::write(&script_path, script)
        .with_context(|| format!("failed to write {}", script_path.display()))?;

    let mut command = Command::new(python_executable);
    command.arg(&script_path);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = rocm_core::process::run_with_timeout(command, timeout, context_text)
        .with_context(|| format!("failed to run {}", python_executable.display()));
    let _ = fs::remove_dir_all(&temp_root);
    let output = output?;

    if !output.status.success() {
        bail!(
            "{context_text}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    String::from_utf8(output.stdout)
        .with_context(|| format!("{context_text}: failed to decode Python output"))
}

pub(super) fn capture_python_stdout(
    python_executable: &Path,
    script: &str,
    context_text: &str,
) -> Result<String> {
    if !runtime_is_windows() {
        let output = capture_command_output(python_executable, &["-c", script])?;
        if !output.status.success() {
            bail!(
                "{context_text}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        return String::from_utf8(output.stdout)
            .with_context(|| format!("{context_text}: failed to decode Python output"));
    }

    let temp_dir = windows_temp_dir("rocm-cli-python")?;
    let script_path = temp_dir.join("probe.py");
    let wrapper_path = temp_dir.join("wrapper.py");
    let output_path = temp_dir.join("stdout.txt");
    let stderr_path = temp_dir.join("stderr.txt");
    fs::write(&script_path, script)
        .with_context(|| format!("failed to write {}", script_path.display()))?;
    fs::write(
        &wrapper_path,
        r#"import contextlib
import pathlib
import runpy
import sys

out = pathlib.Path(sys.argv[1])
script = pathlib.Path(sys.argv[2])
with out.open("w", encoding="utf-8") as f:
    with contextlib.redirect_stdout(f):
        runpy.run_path(str(script), run_name="__main__")
"#,
    )
    .with_context(|| format!("failed to write {}", wrapper_path.display()))?;
    let stderr_file = fs::File::create(&stderr_path)
        .with_context(|| format!("failed to create {}", stderr_path.display()))?;
    let status = Command::new(python_executable)
        .arg(windows_child_path(&wrapper_path))
        .arg(windows_child_path(&output_path))
        .arg(windows_child_path(&script_path))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr_file))
        .status()
        .with_context(|| format!("failed to launch {}", python_executable.display()))?;
    let text = fs::read_to_string(&output_path).unwrap_or_default();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
    let _ = fs::remove_dir_all(&temp_dir);
    if status.success() {
        Ok(text)
    } else {
        let stderr = stderr.trim().to_owned();
        let detail = if stderr.is_empty() {
            format!("command exited with status {status}")
        } else {
            stderr
        };
        bail!("{context_text}: {detail}")
    }
}

fn windows_child_path(path: &Path) -> String {
    runtime_path_for_windows_child(path)
}

pub(super) fn run_command(program: &Path, args: &[&str], context_text: &str) -> Result<()> {
    if runtime_is_windows() {
        let status = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .with_context(|| format!("failed to launch {}", program.display()))?;
        if status.success() {
            return Ok(());
        }
        bail!("{context_text}: command exited with status {status}");
    }

    let output = capture_command_output(program, args)?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let detail = if !stderr.is_empty() {
        stderr
    } else if !stdout.is_empty() {
        stdout
    } else {
        format!("command exited with status {}", output.status)
    };
    bail!("{context_text}: {detail}")
}

#[allow(dead_code)]
fn run_progress_command(program: &Path, args: &[&str], context_text: &str) -> Result<()> {
    let status = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("failed to launch {}", program.display()))?;
    if status.success() {
        return Ok(());
    }
    bail!("{context_text}: command exited with status {status}");
}

/// Runs `uv` with `env`, discarding its stdout and returning its stderr in the
/// error. Every caller runs `uv`, which is what the certificate guidance in the
/// error assumes.
pub(super) fn run_command_with_env(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    context_text: &str,
) -> Result<()> {
    let mut command = Command::new(program);
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    run_uv_capturing_stderr(
        command,
        Stdio::null(),
        false,
        context_text,
        &format!("failed to launch {}", program.display()),
        |status, detail| {
            if detail.is_empty() {
                format!("{context_text}: command exited with status {status}")
            } else {
                format!("{context_text}: {detail}")
            }
        },
    )
}

pub(super) fn run_uv_progress_command(
    paths: &AppPaths,
    uv: &Path,
    args: &[&str],
    context_text: &str,
) -> Result<()> {
    let mut command = Command::new(uv);
    command.args(args);
    for (key, value) in &uv_command_env(paths) {
        command.env(key, value);
    }
    run_uv_progress(command, Stdio::inherit(), true, context_text)
}

fn run_uv_progress(
    command: Command,
    stdout: Stdio,
    mirror: bool,
    context_text: &str,
) -> Result<()> {
    run_uv_capturing_stderr(
        command,
        stdout,
        mirror,
        &format!("uv ({context_text})"),
        "failed to launch uv",
        |status, detail| {
            if detail.is_empty() {
                format!("{context_text}: uv exited with status {status}")
            } else {
                format!("{context_text}: uv exited with status {status}: {detail}")
            }
        },
    )
}

/// The most of a child's stderr [`run_uv_capturing_stderr`] keeps. The cause of a
/// `uv` failure is its last lines, so the tail is what is kept.
const STDERR_TAIL_BYTES: usize = 64 * 1024;

/// How long the stderr reader gets to finish once a failed child has exited,
/// after which it is abandoned. A grandchild such as a build backend can hold the
/// pipe's write end open, so no end of stream would ever arrive. Long enough
/// for a loaded host to read the last chunk, whose line names the cause.
const STDERR_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// The grace after a `uv` that succeeded: the kept stderr is only read on a
/// failure, so this only lets the last mirrored lines print before the caller's
/// next progress line.
const STDERR_DRAIN_GRACE_ON_SUCCESS: Duration = Duration::from_millis(200);

/// Runs `command` (a `uv` invocation) with stdin closed and `stdout` as given,
/// reading its stderr through a pipe so a failure carries it.
///
/// With `mirror` each chunk is also written to this process's stderr as it
/// arrives; `uv` prints plain lines rather than animated bars once its stderr
/// is not a terminal, and only at the start and end of each download. So a
/// mirrored run also gets a "still running" line under `heartbeat_label` after
/// each stretch of silence, measured by `StepProgress` from its own last line
/// rather than from `uv`'s, and none when `mirror` is false. On a non-zero
/// exit the error is `describe_failure(status, detail)` followed by the
/// guidance for an untrusted certificate when `uv`'s stderr reports one.
/// `detail` is the kept stderr, or empty when the reader finished and had
/// mirrored it, since it was already shown; a mirror that stopped on a failed
/// write, or a reader still running when the grace period ended, leaves it the
/// kept stderr.
///
/// `stdout` must not be `Stdio::piped()`: only stderr is drained, so a piped
/// stdout would fill and block the child.
///
/// This is not `rocm_core::run_bounded` (`process/bounded.rs`) because it needs
/// what that executor lacks: live mirroring of stderr, a caller-chosen stdout,
/// and no overall deadline for an install that may run for many minutes. The
/// reader is abandoned after a grace period, as there. Converging the ad-hoc
/// capture helpers is tracked in #623.
pub(super) fn run_uv_capturing_stderr(
    command: Command,
    stdout: Stdio,
    mirror: bool,
    heartbeat_label: &str,
    launch_context: &str,
    describe_failure: impl FnOnce(ExitStatus, &str) -> String,
) -> Result<()> {
    run_uv_capturing_stderr_with_heartbeat(
        command,
        stdout,
        mirror,
        heartbeat_label,
        launch_context,
        describe_failure,
        ProgressConfig::default(),
        Box::new(std::io::stderr()),
    )
}

/// [`run_uv_capturing_stderr`] with the heartbeat's timing and output given, so a
/// test can make that output stall.
#[allow(clippy::too_many_arguments)]
fn run_uv_capturing_stderr_with_heartbeat(
    mut command: Command,
    stdout: Stdio,
    mirror: bool,
    heartbeat_label: &str,
    launch_context: &str,
    describe_failure: impl FnOnce(ExitStatus, &str) -> String,
    heartbeat_config: ProgressConfig,
    heartbeat_out: Box<dyn Write + Send>,
) -> Result<()> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| launch_context.to_owned())?;
    let stderr = child
        .stderr
        .take()
        .context("child stderr was not captured")?;
    let tail = Arc::new(Mutex::new(Vec::new()));
    let (finished, reader_done) = mpsc::channel();
    let reader_tail = Arc::clone(&tail);
    let mirror_failed = Arc::new(AtomicBool::new(false));
    let reader_mirror_failed = Arc::clone(&mirror_failed);
    let abandoned = Arc::new(AtomicBool::new(false));
    let reader_abandoned = Arc::clone(&abandoned);
    // Abandoning a reader that cannot finish is deliberate: a parked reader holds
    // a stack and no CPU, the trade `rocm_core::process::bounded` makes for its own.
    thread::spawn(move || {
        copy_and_keep_tail(
            stderr,
            mirror.then(std::io::stderr),
            STDERR_TAIL_BYTES,
            &reader_tail,
            &reader_mirror_failed,
            &reader_abandoned,
        );
        let _ = finished.send(());
    });
    let heartbeat = start_heartbeat(mirror, heartbeat_label, heartbeat_config, heartbeat_out);
    let waited = child.wait();
    retire_heartbeat(heartbeat);
    let status = waited.context("failed to wait for uv")?;
    let grace = if status.success() {
        STDERR_DRAIN_GRACE_ON_SUCCESS
    } else {
        STDERR_DRAIN_GRACE
    };
    let reader_finished = reader_done.recv_timeout(grace).is_ok();
    if !reader_finished {
        abandoned.store(true, Ordering::SeqCst);
    }
    if status.success() {
        return Ok(());
    }
    let tail = tail.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let tail = String::from_utf8_lossy(&tail);
    // A reader cut off at the grace period may not have mirrored its last chunk.
    let detail = failure_detail(
        mirror && reader_finished,
        mirror_failed.load(Ordering::SeqCst),
        &tail,
    );
    let message = describe_failure(status, detail);
    bail!(
        "{}",
        with_untrusted_certificate_guidance(message, &tail, CertificateClient::Uv)
    )
}

/// The "still running" heartbeat for a mirrored run; none when the output is not
/// mirrored (`--json`, suppressed progress), which must stay quiet.
fn start_heartbeat(
    mirror: bool,
    label: &str,
    config: ProgressConfig,
    out: Box<dyn Write + Send>,
) -> Option<StepProgress> {
    mirror.then(|| StepProgress::start_with(label, config, out))
}

/// Drops the heartbeat on its own thread, because `StepProgress::drop` joins a
/// thread that may be blocked writing to a stalled stderr, and the caller's
/// bounded drain grace must not wait on that. The stop flag is set on that thread
/// once the lock is free, so a line due at that instant can still print after the
/// caller's next output.
fn retire_heartbeat(heartbeat: Option<StepProgress>) {
    if let Some(heartbeat) = heartbeat {
        thread::spawn(move || drop(heartbeat));
    }
}

/// What a failure message shows of the kept stderr: nothing when it was mirrored
/// in full, since the user already saw it.
fn failure_detail(mirrored: bool, mirror_failed: bool, tail: &str) -> &str {
    if mirrored && !mirror_failed {
        ""
    } else {
        tail.trim()
    }
}

/// Reads `reader` to its end, writing each chunk to `mirror` as it arrives and
/// leaving the last `cap` bytes in `tail` as it goes, so a reader that is
/// abandoned has still published what it read. The mirror gets whole UTF-8
/// characters only, since a Windows console refuses anything else. A failed
/// mirror write stops the mirroring, not the reading, and sets `mirror_failed`:
/// a closed terminal must not cost the failure its cause. Once `abandoned` is
/// set the caller has stopped waiting, so nothing more is mirrored, but the
/// reading goes on to keep the pipe drained. A read error ends the reading, is
/// appended to the tail and sets `mirror_failed`, since the mirror never showed it.
fn copy_and_keep_tail<R: Read, W: Write>(
    mut reader: R,
    mut mirror: Option<W>,
    cap: usize,
    tail: &Mutex<Vec<u8>>,
    mirror_failed: &AtomicBool,
    abandoned: &AtomicBool,
) {
    let write_mirror = |sink: &mut W, bytes: &[u8]| {
        !bytes.is_empty()
            && !abandoned.load(Ordering::SeqCst)
            && with_sigpipe_ignored(|| sink.write_all(bytes).and_then(|()| sink.flush())).is_err()
    };
    let keep = |bytes: &[u8]| {
        let mut kept = tail.lock().unwrap_or_else(PoisonError::into_inner);
        kept.extend_from_slice(bytes);
        let excess = kept.len().saturating_sub(cap);
        kept.drain(..excess);
    };
    let mut carry = Utf8Carry::default();
    let mut chunk = [0_u8; 8192];
    loop {
        let read = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                keep(format!("failed to read uv output: {error}\n").as_bytes());
                mirror_failed.store(true, Ordering::SeqCst);
                break;
            }
        };
        let bytes = &chunk[..read];
        keep(bytes);
        if let Some(sink) = mirror.as_mut()
            && write_mirror(sink, &carry.push(bytes))
        {
            mirror = None;
            mirror_failed.store(true, Ordering::SeqCst);
        }
    }
    if let Some(sink) = mirror.as_mut()
        && write_mirror(sink, &carry.finish())
    {
        mirror_failed.store(true, Ordering::SeqCst);
    }
}

/// Waits for `child` to exit, killing it and failing once `timeout` elapses.
///
/// `None` waits unbounded, matching an explicit user-invoked install with no
/// budget to respect. Reads stdout/stderr on background threads throughout the
/// wait so a slow or silent child can't deadlock the poll on a full pipe.
pub(super) fn wait_with_output_bounded(
    mut child: Child,
    timeout: Option<Duration>,
) -> Result<Output> {
    let Some(timeout) = timeout else {
        return child
            .wait_with_output()
            .context("failed to wait for child process");
    };
    let stdout_reader = child.stdout.take().map(|mut stdout| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stdout.read_to_end(&mut bytes);
            bytes
        })
    });
    let stderr_reader = child.stderr.take().map(|mut stderr| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            bytes
        })
    });
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child
            .try_wait()
            .context("failed to poll child process status")?
        {
            let stdout = stdout_reader
                .map(|reader| reader.join().unwrap_or_default())
                .unwrap_or_default();
            let stderr = stderr_reader
                .map(|reader| reader.join().unwrap_or_default())
                .unwrap_or_default();
            return Ok(Output {
                status,
                stdout,
                stderr,
            });
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            bail!(
                "timed out after {}s waiting for child process",
                timeout.as_secs()
            );
        }
        thread::sleep(Duration::from_millis(20));
    }
}

fn extract_tarball(archive_path: &Path, target_dir: &Path) -> Result<()> {
    run_command(
        Path::new("tar"),
        &[
            "-xf",
            archive_path.to_string_lossy().as_ref(),
            "-C",
            target_dir.to_string_lossy().as_ref(),
        ],
        "extract TheRock tarball artifact",
    )
    .map_err(|error| {
        // The extraction preflight only warns, because the extracted size is an
        // estimate. When that warning turns out to be right, the failure arrives
        // as `tar` stderr rather than an `io::Error`, so it never reaches
        // `map_write_error` — without this the user gets the raw
        // "tar: ...: No space left on device" this feature exists to replace.
        disk_space::subprocess_full_disk_error(&format!("{error:#}"), target_dir).unwrap_or(error)
    })
}

/// Unpack the SDK archive and then delete it.
///
/// Only the extracted tree is used from here on, so keeping the archive would
/// double the disk cost of every installed version. This mirrors the cleanup
/// `ensure_uv_binary` already performs after unpacking its own download.
///
/// Removing the archive is best-effort: the install has already succeeded by
/// this point, so a cleanup failure is non-fatal. The message is returned
/// rather than printed directly, so callers running a progress spinner over
/// this call can drop it first and avoid interleaving spinner frames with
/// the report.
pub(super) fn extract_tarball_and_discard_archive(
    archive_path: &Path,
    target_dir: &Path,
) -> Result<Option<String>> {
    extract_tarball(archive_path, target_dir)?;
    if let Err(error) = fs::remove_file(archive_path) {
        return Ok(Some(format!(
            "Could not remove the downloaded archive {}: {error}",
            archive_path.display()
        )));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::PROCESS_ENV_TEST_LOCK;

    fn test_paths(name: &str) -> (crate::test_support::TestRoot, AppPaths) {
        let root = crate::test_support::TestRoot::new(&format!("rocm-cli-process-test-{name}"));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };
        (root, paths)
    }

    #[test]
    fn suppress_progress_output_contract() {
        // `SUPPRESS_PROGRESS_OUTPUT` is thread-local, so this doesn't race with
        // other tests' threads.
        assert!(!progress_output_suppressed());
        {
            let _outer = SuppressProgressOutput::new();
            assert!(progress_output_suppressed());
            {
                let _inner = SuppressProgressOutput::new();
                assert!(
                    progress_output_suppressed(),
                    "a nested guard must still suppress"
                );
            }
            assert!(
                progress_output_suppressed(),
                "dropping the inner guard must not lift the outer guard's suppression"
            );
        }
        assert!(
            !progress_output_suppressed(),
            "dropping the outer guard must restore the pre-guard state"
        );
    }

    #[test]
    fn progress_line_is_suppressed_while_guard_is_held() {
        // Unlike `suppress_progress_output_contract` (which only checks the
        // flag `SuppressProgressOutput` flips), this asserts on `progress_line`'s
        // actual output via the `#[cfg(test)]` sink, so it fails if the guard
        // is ever wired up but `progress_line` stops consulting it.
        PROGRESS_LINE_SINK.with(|sink| sink.borrow_mut().clear());
        progress_line("before guard");
        {
            let _guard = SuppressProgressOutput::new();
            progress_line("during guard");
        }
        progress_line("after guard");
        let captured = PROGRESS_LINE_SINK.with(|sink| sink.borrow().clone());
        assert_eq!(
            captured,
            vec!["before guard".to_owned(), "after guard".to_owned()]
        );
    }

    /// Takes the lock that serializes tests which replace process-wide
    /// environment variables. The program is started by name, so it is found
    /// through `PATH`, and another test replaces `PATH` for the duration of its
    /// body; a spawn that lands in that window fails with "program not found"
    /// and the test that wanted a sleeping child panics.
    fn lock_process_env_for_spawn() -> std::sync::MutexGuard<'static, ()> {
        PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[cfg(not(windows))]
    fn spawn_test_sleep(seconds: u64) -> std::process::Child {
        let _env = lock_process_env_for_spawn();
        Command::new("sleep")
            .arg(seconds.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sleep")
    }

    // `timeout.exe` refuses to run at all with its stdin redirected (it demands
    // a real console even with `/nobreak`), exiting immediately instead of
    // sleeping — which used to make both tests below pass or fail for the
    // wrong reason. `Start-Sleep` has no such requirement.
    #[cfg(windows)]
    fn spawn_test_sleep(seconds: u64) -> std::process::Child {
        let _env = lock_process_env_for_spawn();
        Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                &format!("Start-Sleep -Seconds {seconds}"),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn Start-Sleep")
    }

    /// The sleeping child is found through `PATH`, so starting it while another
    /// test has replaced `PATH` must wait for that test rather than fail. This
    /// holds the environment lock with `PATH` emptied, starts the child from
    /// another thread, and only then puts `PATH` back: without the lock in
    /// `spawn_test_sleep` the spawn runs at once and panics.
    #[test]
    #[allow(unsafe_code)] // std::env::set_var is unsafe in edition 2024
    fn spawning_the_test_sleep_waits_while_another_test_has_replaced_path() {
        let holder = PROCESS_ENV_TEST_LOCK.lock().unwrap();
        let old_path = std::env::var_os("PATH");
        unsafe {
            std::env::set_var("PATH", "");
        }
        let spawner = std::thread::spawn(|| spawn_test_sleep(30));
        std::thread::sleep(Duration::from_millis(300));
        unsafe {
            match old_path {
                Some(value) => std::env::set_var("PATH", value),
                None => std::env::remove_var("PATH"),
            }
        }
        drop(holder);

        let mut child = spawner
            .join()
            .expect("the spawn must wait for the lock instead of failing while PATH is replaced");
        child.kill().ok();
        child.wait().ok();
    }

    /// A budget-constrained caller (the startup update check) must get its
    /// child back, not blocked past the budget it asked for.
    #[test]
    fn wait_with_output_bounded_kills_a_slow_child_at_the_deadline() {
        let child = spawn_test_sleep(30);
        let started = Instant::now();

        let error = wait_with_output_bounded(child, Some(Duration::from_millis(200)))
            .expect_err("a 30s sleep must not complete inside a 200ms budget");

        assert!(
            started.elapsed() < Duration::from_secs(5),
            "kill was not prompt"
        );
        assert!(error.to_string().contains("timed out"), "{error}");
    }

    /// An unbounded wait (an explicit user-invoked install, not a budgeted
    /// startup check) still returns the child's real output.
    #[test]
    fn wait_with_output_bounded_waits_unbounded_when_no_timeout_is_given() {
        let child = spawn_test_sleep(1);

        let output = wait_with_output_bounded(child, None).expect("child should exit");

        assert!(output.status.success(), "{output:?}");
    }

    /// The downloaded archive is removed once it has been unpacked; keeping it
    /// would double the disk cost of every installed SDK version.
    #[test]
    fn extracting_the_sdk_archive_removes_it() -> Result<()> {
        // Extraction spawns bare-name `tar` via `PATH`; hold the shared env lock so a
        // concurrent test that temporarily narrows `PATH` cannot make it fail to launch.
        let _guard = PROCESS_ENV_TEST_LOCK.lock().unwrap();
        let (root, _paths) = test_paths("discard-archive");
        let cache = root.join("cache");
        let payload_dir = root.join("payload");
        fs::create_dir_all(&cache)?;
        fs::create_dir_all(&payload_dir)?;
        fs::write(payload_dir.join("marker.txt"), b"sdk")?;

        let archive = cache.join("therock-sdk.tar.gz");
        let tar = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&payload_dir)
            .arg("marker.txt")
            .status()?;
        if !tar.success() {
            eprintln!("skipping: tar unavailable on this host");
            let _ = fs::remove_dir_all(&root);
            return Ok(());
        }
        assert!(archive.is_file(), "archive fixture should exist");

        let target = root.join("install");
        fs::create_dir_all(&target)?;
        let cleanup_warning = extract_tarball_and_discard_archive(&archive, &target)?;
        assert!(
            cleanup_warning.is_none(),
            "archive cleanup should succeed: {cleanup_warning:?}"
        );

        assert!(
            target.join("marker.txt").is_file(),
            "the archive contents should have been extracted"
        );
        assert!(
            !archive.exists(),
            "the archive should be removed once unpacked, found {}",
            archive.display()
        );

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    /// If the archive can't be removed after a successful extraction, the
    /// extraction result still succeeds and callers receive a warning message
    /// describing the cleanup failure instead of a raised error.
    #[cfg(unix)]
    #[test]
    fn extracting_the_sdk_archive_reports_cleanup_failure() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        let _guard = PROCESS_ENV_TEST_LOCK.lock().unwrap();
        let (root, _paths) = test_paths("discard-archive-cleanup-failure");
        let cache = root.join("cache");
        let payload_dir = root.join("payload");
        fs::create_dir_all(&cache)?;
        fs::create_dir_all(&payload_dir)?;
        fs::write(payload_dir.join("marker.txt"), b"sdk")?;

        let archive = cache.join("therock-sdk.tar.gz");
        let tar = std::process::Command::new("tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&payload_dir)
            .arg("marker.txt")
            .status()?;
        if !tar.success() {
            eprintln!("skipping: tar unavailable on this host");
            let _ = fs::remove_dir_all(&root);
            return Ok(());
        }

        // Root can unlink a file regardless of its parent directory's write
        // permission bit, so the `chmod 0o555` below would not actually block
        // the removal and `cleanup_warning` would come back `None`, failing
        // the `.expect(...)` below on a mismatched assumption rather than the
        // behavior under test.
        #[allow(unsafe_code)] // libc FFI
        let euid = unsafe { libc::geteuid() };
        if euid == 0 {
            eprintln!("skipping: test requires a non-root user to enforce permissions");
            let _ = fs::remove_dir_all(&root);
            return Ok(());
        }

        let target = root.join("install");
        fs::create_dir_all(&target)?;

        // Removing the archive requires write access to its parent directory;
        // strip that so `fs::remove_file` fails after a successful extraction.
        let cache_perms = fs::metadata(&cache)?.permissions();
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o555))?;
        let result = extract_tarball_and_discard_archive(&archive, &target);
        fs::set_permissions(&cache, cache_perms)?;

        let cleanup_warning = result?;
        assert!(
            target.join("marker.txt").is_file(),
            "the archive contents should still be extracted"
        );
        assert!(
            archive.is_file(),
            "archive removal should have failed, leaving it in place"
        );
        let message = cleanup_warning.expect("a cleanup failure should produce a warning message");
        assert!(
            message.contains("Could not remove the downloaded archive"),
            "{message}"
        );

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    const TLS_LINE: &str = "Caused by: invalid peer certificate: UnknownIssuer\n";

    fn keep_tail(reader: &[u8], cap: usize) -> String {
        let tail = Mutex::new(Vec::new());
        copy_and_keep_tail(
            reader,
            None::<Vec<u8>>,
            cap,
            &tail,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
        );
        String::from_utf8(tail.into_inner().unwrap()).unwrap()
    }

    /// A sink the reader below can look into between reads.
    struct SharedSink<'a>(&'a std::cell::RefCell<Vec<u8>>);

    impl Write for SharedSink<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Hands out one chunk per read and notes how much the mirror held before
    /// each read.
    struct ObservingReader<'a> {
        chunks: Vec<&'static [u8]>,
        mirror: &'a std::cell::RefCell<Vec<u8>>,
        held_before_each_read: Vec<usize>,
    }

    impl Read for ObservingReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.held_before_each_read.push(self.mirror.borrow().len());
            if self.chunks.is_empty() {
                return Ok(0);
            }
            let chunk = self.chunks.remove(0);
            buf[..chunk.len()].copy_from_slice(chunk);
            Ok(chunk.len())
        }
    }

    #[test]
    fn stderr_chunks_are_mirrored_as_they_are_read_not_after_the_stream_ends() {
        let mirror = std::cell::RefCell::new(Vec::new());
        let mut reader = ObservingReader {
            chunks: vec![b"Downloading cpython\n", b"Installed Python\n"],
            mirror: &mirror,
            held_before_each_read: Vec::new(),
        };
        let tail = Mutex::new(Vec::new());
        copy_and_keep_tail(
            &mut reader,
            Some(SharedSink(&mirror)),
            1024,
            &tail,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
        );

        assert_eq!(reader.held_before_each_read, vec![0, 20, 37]);
        assert_eq!(
            String::from_utf8(mirror.into_inner()).unwrap(),
            "Downloading cpython\nInstalled Python\n"
        );
    }

    /// A sink that refuses what is not valid UTF-8, as Rust's stderr does on a
    /// Windows console.
    struct Utf8OnlySink<'a>(&'a std::cell::RefCell<Vec<u8>>);

    impl Write for Utf8OnlySink<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if std::str::from_utf8(bytes).is_err() {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            self.0.borrow_mut().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct FailingSink;

    impl Write for FailingSink {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Hands out the given pieces, one per read.
    struct PieceReader(std::vec::IntoIter<Vec<u8>>);

    impl Read for PieceReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let Some(piece) = self.0.next() else {
                return Ok(0);
            };
            buf[..piece.len()].copy_from_slice(&piece);
            Ok(piece.len())
        }
    }

    fn mirror_pieces(pieces: &[&[u8]]) -> (Vec<u8>, Vec<u8>, bool) {
        let mirror = std::cell::RefCell::new(Vec::new());
        let tail = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        let reader = PieceReader(
            pieces
                .iter()
                .map(|piece| piece.to_vec())
                .collect::<Vec<_>>()
                .into_iter(),
        );
        copy_and_keep_tail(
            reader,
            Some(Utf8OnlySink(&mirror)),
            1024,
            &tail,
            &failed,
            &AtomicBool::new(false),
        );
        (
            mirror.into_inner(),
            tail.into_inner().unwrap(),
            failed.load(Ordering::SeqCst),
        )
    }

    #[test]
    fn a_character_split_across_reads_reaches_a_utf8_only_mirror_whole() {
        let text = "error: certificate \u{2013} untrusted \u{4e2d}\n";
        let bytes = text.as_bytes();
        let first_cut = text.find('\u{2013}').unwrap() + 1;
        let (head, rest) = bytes.split_at(first_cut);
        let (middle, last) = rest.split_at(1);
        let (mirror, tail, failed) = mirror_pieces(&[head, middle, last]);

        assert_eq!(String::from_utf8(mirror).unwrap(), text);
        assert_eq!(tail, bytes, "the tail keeps the raw bytes");
        assert!(!failed);
    }

    #[test]
    fn bytes_that_are_not_text_are_mirrored_as_replacement_characters() {
        let (mirror, tail, failed) = mirror_pieces(&[b"ok \xff done\n", b"cut \xe2\x86"]);

        assert_eq!(
            String::from_utf8(mirror).unwrap(),
            "ok \u{fffd} done\ncut \u{fffd}"
        );
        assert_eq!(tail, b"ok \xff done\ncut \xe2\x86");
        assert!(!failed);
    }

    #[test]
    fn a_failing_mirror_keeps_the_whole_tail_and_is_reported() {
        let tail = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        copy_and_keep_tail(
            &b"first\nsecond\n"[..],
            Some(FailingSink),
            1024,
            &tail,
            &failed,
            &AtomicBool::new(false),
        );

        assert_eq!(tail.into_inner().unwrap(), b"first\nsecond\n");
        assert!(failed.load(Ordering::SeqCst));
    }

    #[test]
    fn an_abandoned_reader_mirrors_nothing_more_but_keeps_draining_into_the_tail() {
        let mirror = std::cell::RefCell::new(Vec::new());
        let tail = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        copy_and_keep_tail(
            &b"late line\n"[..],
            Some(SharedSink(&mirror)),
            1024,
            &tail,
            &failed,
            &AtomicBool::new(true),
        );

        assert!(
            mirror.into_inner().is_empty(),
            "an abandoned reader must not write to the mirror"
        );
        assert_eq!(tail.into_inner().unwrap(), b"late line\n");
        assert!(!failed.load(Ordering::SeqCst));
    }

    /// A sink whose write reports that it started, then blocks until released.
    struct BlockedSink {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl Write for BlockedSink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let _ = self.entered.send(());
            let _ = self.release.recv_timeout(Duration::from_secs(10));
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_chunk_is_published_to_the_tail_while_the_mirror_write_is_blocked() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let sink = BlockedSink {
            entered: entered_tx,
            release: release_rx,
        };
        let tail = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        let abandoned = AtomicBool::new(false);
        let mut published = false;
        let mut write_started = false;
        thread::scope(|scope| {
            scope.spawn(|| {
                copy_and_keep_tail(
                    TLS_LINE.as_bytes(),
                    Some(sink),
                    1024,
                    &tail,
                    &failed,
                    &abandoned,
                );
            });
            write_started = entered_rx.recv_timeout(Duration::from_secs(5)).is_ok();
            let deadline = Instant::now() + Duration::from_secs(1);
            while Instant::now() < deadline && !published {
                published = tail.lock().unwrap().as_slice() == TLS_LINE.as_bytes();
                thread::sleep(Duration::from_millis(5));
            }
            let _ = release_tx.send(());
        });

        assert!(write_started, "the mirror write never started");
        assert!(
            published,
            "the chunk must reach the tail before the mirror write returns"
        );
        assert!(!failed.load(Ordering::SeqCst));
    }

    /// Yields one chunk, then fails.
    struct ErroringReader(bool);

    impl Read for ErroringReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.0 {
                return Err(std::io::Error::other("pipe went away"));
            }
            self.0 = true;
            buf[..6].copy_from_slice(b"first\n");
            Ok(6)
        }
    }

    #[test]
    fn a_read_error_is_appended_to_the_tail_and_makes_the_detail_visible() {
        let tail = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        copy_and_keep_tail(
            ErroringReader(false),
            None::<Vec<u8>>,
            1024,
            &tail,
            &failed,
            &AtomicBool::new(false),
        );

        let kept = String::from_utf8(tail.into_inner().unwrap()).unwrap();
        assert_eq!(kept, "first\nfailed to read uv output: pipe went away\n");
        assert!(
            failed.load(Ordering::SeqCst),
            "a mirrored run must show the kept tail when the read failed"
        );
    }

    #[test]
    fn the_failure_detail_is_empty_only_when_the_mirror_showed_everything() {
        assert_eq!(failure_detail(true, false, " seen \n"), "");
        assert_eq!(failure_detail(true, true, " lost \n"), "lost");
        assert_eq!(failure_detail(false, false, " kept \n"), "kept");
    }

    #[test]
    fn nothing_is_mirrored_without_a_mirror_but_the_tail_is_still_kept() {
        assert_eq!(keep_tail(b"some output\n", 1024), "some output\n");
    }

    #[test]
    fn only_the_last_cap_bytes_are_kept() {
        assert_eq!(keep_tail(b"0123456789", 4), "6789");
        assert_eq!(keep_tail(b"0123", 4), "0123");
    }

    #[test]
    fn a_certificate_failure_after_a_large_prelude_is_still_classified() {
        let mut stream = "Downloading cpython (download)\n"
            .repeat(8 * 1024)
            .into_bytes();
        stream.extend_from_slice(TLS_LINE.as_bytes());
        assert!(stream.len() > STDERR_TAIL_BYTES);

        let kept = keep_tail(&stream, STDERR_TAIL_BYTES);

        assert_eq!(kept.len(), STDERR_TAIL_BYTES);
        assert!(rocm_core::reports_untrusted_certificate(&kept));
    }

    #[test]
    fn a_certificate_line_followed_by_more_than_the_cap_of_other_text_is_dropped() {
        let mut stream = TLS_LINE.as_bytes().to_vec();
        stream.extend_from_slice(&b"unrelated output\n".repeat(STDERR_TAIL_BYTES / 16));

        let kept = keep_tail(&stream, STDERR_TAIL_BYTES);

        assert!(!rocm_core::reports_untrusted_certificate(&kept));
    }

    /// Runs a stand-in `uv` that prints `stderr` and exits 1, through the real helper.
    #[cfg(unix)]
    fn run_failing_uv(label: &str, script_body: &str, mirror: bool) -> String {
        let (root, _paths) = test_paths(label);
        fs::create_dir_all(&root).unwrap();
        let uv = root.join("uv");
        rocm_core::fake_executable::write_fake_executable(
            &uv,
            format!("#!/bin/sh\n{script_body}\nexit 1\n"),
        )
        .unwrap();
        let error = run_uv_capturing_stderr(
            Command::new(&uv),
            Stdio::null(),
            mirror,
            "fake uv",
            "failed to launch fake uv",
            |status, detail| {
                if detail.is_empty() {
                    format!("install step: uv exited with {status}")
                } else {
                    format!("install step: uv exited with {status}: {detail}")
                }
            },
        )
        .expect_err("a uv that exits 1 must fail");
        let _ = fs::remove_dir_all(&root);
        format!("{error:#}")
    }

    /// Runs a stand-in `uv` that prints `stderr` and exits 0, through the real helper.
    #[cfg(unix)]
    fn run_succeeding_uv(label: &str, script_body: &str, mirror: bool) -> Result<()> {
        let (root, _paths) = test_paths(label);
        fs::create_dir_all(&root).unwrap();
        let uv = root.join("uv");
        rocm_core::fake_executable::write_fake_executable(
            &uv,
            format!("#!/bin/sh\n{script_body}\nexit 0\n"),
        )
        .unwrap();
        let result = run_uv_capturing_stderr(
            Command::new(&uv),
            Stdio::null(),
            mirror,
            "fake uv",
            "failed to launch fake uv",
            |status, _| format!("install step: uv exited with {status}"),
        );
        let _ = fs::remove_dir_all(&root);
        result
    }

    #[cfg(unix)]
    #[test]
    fn a_uv_that_exits_zero_succeeds_whatever_it_printed() {
        run_succeeding_uv(
            "uv-success",
            "echo 'Caused by: invalid peer certificate: UnknownIssuer' >&2",
            false,
        )
        .expect("a uv that exits 0 must succeed");
    }

    /// The kept stderr is only read on a failure, so a grandchild holding the
    /// pipe open must not cost a success the failure's grace period.
    #[cfg(unix)]
    #[test]
    fn a_grandchild_holding_stderr_open_does_not_slow_a_success() {
        let started = Instant::now();
        run_succeeding_uv("uv-success-grandchild", GRANDCHILD_SLEEP_SCRIPT, false)
            .expect("a uv that exits 0 must succeed");
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "waited out the failure grace"
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_untrusted_certificate_from_uv_is_followed_by_the_guidance() {
        let message = run_failing_uv(
            "uv-untrusted-certificate",
            "printf '%s\\n' 'error: Failed to fetch' '  Caused by: invalid peer certificate: UnknownIssuer' >&2",
            false,
        );
        assert!(
            message.starts_with("install step: uv exited with"),
            "{message}"
        );
        assert!(message.contains("invalid peer certificate"), "{message}");
        assert!(message.contains("SSL_CERT_FILE"), "{message}");
        assert!(message.contains("UV_SYSTEM_CERTS"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_mirrored_certificate_failure_is_not_repeated_in_the_error_but_has_the_guidance() {
        let message = run_failing_uv(
            "uv-untrusted-certificate-mirrored",
            "printf '%s\\n' 'Caused by: invalid peer certificate: UnknownIssuer' >&2",
            true,
        );
        assert!(!message.contains("invalid peer certificate"), "{message}");
        assert!(message.contains("SSL_CERT_FILE"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_plain_uv_failure_gets_no_certificate_guidance() {
        let message = run_failing_uv("uv-plain-failure", "echo boom >&2", false);
        assert!(message.ends_with(": boom"), "{message}");
        assert!(!message.contains("SSL_CERT_FILE"), "{message}");
    }

    #[cfg(unix)]
    fn run_failing_uv_progress(label: &str, script_body: &str, mirror: bool) -> String {
        let (root, _paths) = test_paths(label);
        fs::create_dir_all(&root).unwrap();
        let uv = root.join("uv");
        rocm_core::fake_executable::write_fake_executable(
            &uv,
            format!("#!/bin/sh\n{script_body}\nexit 1\n"),
        )
        .unwrap();
        let error = run_uv_progress(Command::new(&uv), Stdio::null(), mirror, "install step")
            .expect_err("a uv that exits 1 must fail");
        let _ = fs::remove_dir_all(&root);
        format!("{error:#}")
    }

    #[cfg(unix)]
    #[test]
    fn a_progress_run_whose_stderr_was_not_mirrored_carries_it_in_the_error() {
        let message = run_failing_uv_progress("uv-progress-kept-stderr", "echo boom >&2", false);
        assert!(
            message.starts_with("install step: uv exited with status"),
            "{message}"
        );
        assert!(message.ends_with(": boom"), "{message}");
    }

    #[cfg(unix)]
    #[test]
    fn a_progress_run_whose_stderr_was_mirrored_does_not_repeat_it_in_the_error() {
        let message = run_failing_uv_progress("uv-progress-mirrored-stderr", "echo boom >&2", true);
        assert!(!message.contains("boom"), "{message}");
        assert!(message.starts_with("install step: uv exited with status"));
    }

    /// How long the grandchild below holds stderr open: well past the drain
    /// grace, so waiting for it is told apart from waiting out the grace.
    #[cfg(unix)]
    const GRANDCHILD_SLEEP_SCRIPT: &str = "echo boom >&2\nsleep 10 &";

    /// A grandchild that outlives `uv` and keeps its stderr open must not make
    /// the failure wait for it.
    #[cfg(unix)]
    #[test]
    fn a_grandchild_holding_stderr_open_does_not_hang_the_failure() {
        let started = Instant::now();
        let message = run_failing_uv("uv-grandchild-holds-stderr", GRANDCHILD_SLEEP_SCRIPT, false);
        assert!(
            started.elapsed() < STDERR_DRAIN_GRACE + Duration::from_secs(5),
            "waited for the grandchild"
        );
        assert!(message.ends_with(": boom"), "{message}");
    }

    /// The reader is still blocked when the grace expires, so the mirror may
    /// not have shown everything the kept tail holds: the failure carries it.
    #[cfg(unix)]
    #[test]
    fn a_mirrored_reader_still_blocked_at_the_grace_period_leaves_the_tail_in_the_error() {
        let message = run_failing_uv(
            "uv-grandchild-holds-mirrored-stderr",
            GRANDCHILD_SLEEP_SCRIPT,
            true,
        );
        assert!(message.ends_with(": boom"), "{message}");
    }

    #[test]
    fn a_heartbeat_exists_only_for_a_mirrored_run() {
        let quiet = ProgressConfig {
            heartbeat_period: Duration::from_millis(20),
            min_progress_interval: Duration::from_millis(10),
        };
        assert!(start_heartbeat(false, "uv (step)", quiet, Box::new(std::io::sink())).is_none());

        let out = Arc::new(Mutex::new(Vec::new()));
        let heartbeat = start_heartbeat(
            true,
            "uv (step)",
            quiet,
            Box::new(HeartbeatSink(out.clone())),
        )
        .expect("a mirrored run gets a heartbeat");
        thread::sleep(Duration::from_millis(200));
        drop(heartbeat);
        let written = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        assert!(
            written.starts_with("uv (step) still running ("),
            "{written:?}"
        );
    }

    /// A writer the test can read back after the heartbeat thread owns the other end.
    struct HeartbeatSink(Arc<Mutex<Vec<u8>>>);

    impl Write for HeartbeatSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A heartbeat output that parks its first write until released, like a
    /// terminal paused with Ctrl-S.
    #[cfg(unix)]
    struct StalledSink {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    #[cfg(unix)]
    impl Write for StalledSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let _ = self.entered.send(());
            let _ = self.release.recv_timeout(Duration::from_secs(30));
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Runs a stand-in `uv` that outlives the heartbeat period and exits with
    /// `exit_code`, while the heartbeat's output is stalled, and returns how it
    /// ended if it returned within the deadline.
    #[cfg(unix)]
    fn run_uv_with_stalled_heartbeat(label: &str, exit_code: i32) -> Option<Result<()>> {
        let (root, _paths) = test_paths(label);
        fs::create_dir_all(&root).unwrap();
        let uv = root.join("uv");
        rocm_core::fake_executable::write_fake_executable(
            &uv,
            format!("#!/bin/sh\nsleep 0.3\nexit {exit_code}\n"),
        )
        .unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        thread::spawn(move || {
            let result = run_uv_capturing_stderr_with_heartbeat(
                Command::new(&uv),
                Stdio::null(),
                true,
                "fake uv",
                "failed to launch fake uv",
                |status, _| format!("install step: uv exited with {status}"),
                ProgressConfig {
                    heartbeat_period: Duration::from_millis(20),
                    min_progress_interval: Duration::from_millis(10),
                },
                Box::new(StalledSink {
                    entered: entered_tx,
                    release: release_rx,
                }),
            );
            let _ = result_tx.send(result);
        });
        let stalled = entered_rx.recv_timeout(Duration::from_secs(5));
        let outcome = result_rx.recv_timeout(Duration::from_secs(3));
        drop(release_tx);
        let _ = fs::remove_dir_all(&root);
        assert!(
            stalled.is_ok(),
            "the heartbeat never wrote, so the sink was never stalled"
        );
        outcome.ok()
    }

    /// `StepProgress::drop` joins the heartbeat thread, which holds the lock while
    /// it writes: a write that never returns must not keep the run from returning.
    #[cfg(unix)]
    #[test]
    fn a_stalled_heartbeat_write_does_not_hold_up_a_uv_that_exited_zero() {
        let outcome = run_uv_with_stalled_heartbeat("uv-heartbeat-stalled-success", 0)
            .expect("the run was still waiting on the stalled heartbeat write after 3s");
        outcome.expect("a uv that exits 0 must succeed");
    }

    #[cfg(unix)]
    #[test]
    fn a_stalled_heartbeat_write_does_not_hold_up_a_uv_that_failed() {
        let outcome = run_uv_with_stalled_heartbeat("uv-heartbeat-stalled-failure", 1)
            .expect("the run was still waiting on the stalled heartbeat write after 3s");
        let message = format!("{:#}", outcome.expect_err("a uv that exits 1 must fail"));
        assert!(
            message.contains("install step: uv exited with"),
            "{message}"
        );
    }

    #[test]
    fn windows_child_path_maps_ape_drive_paths() {
        assert_eq!(
            windows_child_path(Path::new("/D/path/to/rocm-cli/file.ps1")),
            r"D:\path\to\rocm-cli\file.ps1"
        );
        assert_eq!(windows_child_path(Path::new("/c")), r"C:\");
    }

    /// The program a probe runs is the planted shell script itself, which hands
    /// over to `sleep` so the process the executor stops is the one that hangs.
    #[cfg(unix)]
    fn plant_probe_python(root: &Path, body: &str) -> std::path::PathBuf {
        let python = root.join("python3");
        rocm_core::fake_executable::write_fake_executable(&python, body)
            .expect("the planted interpreter is written");
        python
    }

    #[cfg(unix)]
    #[test]
    fn a_python_probe_that_never_finishes_is_an_error_naming_the_deadline() {
        let (root, _paths) = test_paths("python-probe-hang");
        let python = plant_probe_python(&root, "#!/bin/sh\nexec sleep 600\n");
        let started = Instant::now();
        let error = capture_python_stdout_with_env(
            &python,
            "print('unused')",
            &[],
            "launch runtime device probe",
            Duration::from_secs(1),
        )
        .expect_err("a probe past its deadline must fail, not return an answer");
        let text = format!("{error:#}");
        assert!(
            text.contains("launch runtime device probe exceeded 1s timeout"),
            "{text}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the probe was waited on far past its deadline: {:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_python_probe_that_finishes_in_time_returns_what_it_printed() {
        let (root, _paths) = test_paths("python-probe-ok");
        let python = plant_probe_python(&root, "#!/bin/sh\necho '{\"ok\": true}'\n");
        let text = capture_python_stdout_with_env(
            &python,
            "print('unused')",
            &[],
            "launch runtime device probe",
            Duration::from_secs(30),
        )
        .expect("a probe that finishes in time returns its output");
        assert_eq!(text.trim(), r#"{"ok": true}"#);
    }
}

/// Property tests for the SDK tarball unpack, judged on the filesystem by
/// `crate::archive_props`. Extraction is the system `tar` resolved from
/// `PATH` (GNU tar on the Linux CI runners), so these pin what that `tar`
/// guarantees through `extract_tarball_and_discard_archive`.
#[cfg(all(test, unix))]
mod archive_properties {
    use super::extract_tarball_and_discard_archive;
    use crate::archive_props::{
        Expect, Modes, entries, note_mode_scope, run_case, run_property, run_round_trip,
        tar_gz_bytes,
    };
    use crate::test_support::PROCESS_ENV_TEST_LOCK;

    /// No escape, and no setuid/setgid or world-writable entry. The modes are
    /// what the system `tar` gives an unprivileged user, so they are not
    /// judged when this runs as root (see `Modes`).
    #[test]
    fn sdk_tarball_unpack_never_writes_outside_the_install_root() {
        // Every generated case below extracts through `extract_tarball_and_
        // discard_archive`, which spawns bare-name `tar` via `PATH`; hold the
        // lock for the whole property run so a concurrent test that narrows
        // `PATH` cannot make any case fail to launch.
        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let expect = Expect {
            modes: Modes::SafeUnlessRoot,
            no_outward_links: false,
        };
        note_mode_scope("therock", expect.modes);
        run_property("therock", 256, entries(), Some(5), |layout, entries| {
            run_case(
                layout,
                "sdk.tar.gz",
                &tar_gz_bytes(entries),
                &[&layout.dest],
                &layout.dest,
                |layout, archive| {
                    extract_tarball_and_discard_archive(archive, &layout.dest).map(|_| ())
                },
            )
            .judge(expect)
        })
        .unwrap();
    }

    /// The other direction: a well-formed tarball is extracted in full, into
    /// the install root it was given. An unpack that wrote somewhere else
    /// entirely escapes the oracle above; this catches it.
    #[test]
    fn sdk_tarball_unpack_extracts_a_benign_tarball_into_the_install_root() {
        // Same bare-name `tar` spawn as above; same reason to hold the lock.
        let _guard = PROCESS_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        run_round_trip("therock-benign", |layout, entries| {
            let archive = layout.base.join("sdk.tar.gz");
            std::fs::write(&archive, tar_gz_bytes(entries))?;
            extract_tarball_and_discard_archive(&archive, &layout.dest)?;
            Ok(layout.dest.join("top"))
        })
        .unwrap();
    }
}
