// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared fixtures for building a throwaway [`AppPaths`] under a per-test
//! [`TestRoot`], and for seeding the automation audit store.
//!
//! The directories themselves come from [`crate::test_scratch`].

pub(crate) use crate::test_scratch::TestRoot;
use crate::{AppPaths, AuditEventRecord, ManagedServiceRecord, unix_time_millis};
use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The volume serial number paired with the 64-bit file index: this
/// platform's file identity, the way an inode is on Unix. Shared by every
/// test that tells a publish-by-rename apart from a rewrite in place.
///
/// Read through `GetFileInformationByHandle` rather than
/// `std::os::windows::fs::MetadataExt`, whose `volume_serial_number` and
/// `file_index` accessors are unstable behind the `windows_by_handle`
/// feature gate and so cannot be called on the pinned stable toolchain.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
pub(crate) fn windows_file_identity(path: &std::path::Path) -> anyhow::Result<(u32, u64)> {
    use anyhow::{Context, bail};
    use std::fs;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let file =
        fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    // All-POD `repr(C)` record, fully overwritten by the call below on
    // success and never read on failure.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let handle = file.as_raw_handle() as HANDLE;
    if unsafe { GetFileInformationByHandle(handle, &raw mut info) } == 0 {
        bail!(
            "failed to read the file identity of {}: {}",
            path.display(),
            std::io::Error::last_os_error()
        );
    }
    Ok((
        info.dwVolumeSerialNumber,
        (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
    ))
}

pub(crate) fn temp_app_paths(name: &str) -> (TestRoot, AppPaths) {
    let root = TestRoot::new(&format!("rocm-core-{name}"));
    let paths = AppPaths {
        config_dir: root.join("config"),
        data_dir: root.join("data"),
        cache_dir: root.join("cache"),
    };
    (root, paths)
}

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
        unix_time_millis(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

pub(crate) fn probe_test_record(port: u16) -> ManagedServiceRecord {
    let root = PathBuf::from("/tmp/rocm-inference-probe-test");
    let paths = AppPaths {
        config_dir: root.join("config"),
        data_dir: root.join("data"),
        cache_dir: root.join("cache"),
    };
    ManagedServiceRecord::new(
        &paths,
        "svc-probe",
        "vllm",
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-0.6B",
        "127.0.0.1",
        port,
        "serve",
        4242,
        None,
        None,
        None,
    )
}

/// Call `make_root` from many threads at once, remove what it made, and
/// assert no two calls returned the same root.
///
/// Concurrent rather than sequential, because that is how tests call these
/// helpers: a run of calls made one after another can let the clock tick
/// between them and pass by luck, while threads released together all read the
/// same millisecond, so a root keyed on pid and time alone repeats.
pub(crate) fn assert_each_call_gets_its_own_root<R: AsRef<Path> + Send>(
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

pub(crate) fn audit_record(tag: &str) -> AuditEventRecord {
    AuditEventRecord {
        at_unix_ms: 1,
        source: "test".to_owned(),
        category: "concurrency".to_owned(),
        actor: "writer".to_owned(),
        level: "info".to_owned(),
        action: "append".to_owned(),
        message: tag.to_owned(),
        watcher_id: None,
        service_id: None,
    }
}

/// Write `contents` as the audit store, creating its directory.
pub(crate) fn seed_audit_store(paths: &AppPaths, contents: &str) -> Result<()> {
    paths.ensure()?;
    fs::write(paths.audit_events_path(), contents)?;
    Ok(())
}

pub(crate) fn audit_line(tag: &str) -> String {
    serde_json::to_string(&audit_record(tag)).expect("serialize audit record")
}

pub(crate) fn audit_messages(records: &[AuditEventRecord]) -> Vec<&str> {
    records.iter().map(|r| r.message.as_str()).collect()
}

// The case-count rule for property tests that set their own count, shared with
// `rocm`, the integration tests and the Lemonade engine rather than copied.
#[path = "../tests/common/proptest_cases.rs"]
mod proptest_cases;
pub(crate) use proptest_cases::proptest_cases;

/// The temp name the retired `write_atomic` picked for `destination` at
/// `millis`: the full file name plus `.tmp-<millis>-<pid>`, with this
/// process's pid. Unlike the names `atomic_write` picks, it was fixed by the
/// clock and the pid alone, so a test can occupy it ahead of time.
pub(crate) fn retired_temp_path(destination: &std::path::Path, millis: u128) -> PathBuf {
    let mut name = destination
        .file_name()
        .expect("a destination has a file name")
        .to_os_string();
    name.push(format!(".tmp-{millis}-{}", std::process::id()));
    destination.with_file_name(name)
}

/// The one scripted `CommandCapture` the probe test modules build theirs from, so a
/// change to how a capture is assembled is made once: a finished run of `argv`
/// that printed `stdout` and `stderr` and ended as `outcome`, built by hand so a
/// test on any host (the Windows CI job included) can hand a probe an ending
/// without starting a program. `detail` is the executor's note that output may be
/// short, which only an exit `0` reports ([`crate::CommandCapture::incomplete_output_note`]).
pub(crate) fn scripted_capture(
    argv: &[&str],
    outcome: crate::command_capture::CommandOutcome,
    stdout: &str,
    stderr: &str,
    detail: Option<&str>,
) -> crate::CommandCapture {
    crate::CommandCapture::from_run(
        argv.iter().map(|arg| (*arg).to_owned()).collect(),
        outcome,
        None,
        stdout.as_bytes().to_vec(),
        stderr.as_bytes().to_vec(),
        detail.map(str::to_owned),
    )
}

/// The ways a stand-in probe program can end, for the tests that run a host
/// probe through the real executor.
#[cfg(unix)]
pub(crate) enum Ending {
    Missing,
    PrintsThenExits(i32),
    PrintsThenHangs,
    PrintsThenExitsLeavingAWriter,
    Killed,
}

/// Plant the stand-in for `ending` that prints `text` first, and return its
/// directory (to keep it alive) and its absolute path.
#[cfg(unix)]
pub(crate) fn plant_stand_in(ending: &Ending, text: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("temp dir");
    let path: PathBuf = dir.path().join("probe");
    let script = match ending {
        Ending::Missing => String::new(),
        Ending::PrintsThenExits(code) => {
            format!("#!/bin/sh\ncat <<'EOT'\n{text}\nEOT\nexit {code}\n")
        }
        Ending::PrintsThenHangs => {
            format!("#!/bin/sh\ncat <<'EOT'\n{text}\nEOT\nexec sleep 30\n")
        }
        Ending::Killed => format!("#!/bin/sh\ncat <<'EOT'\n{text}\nEOT\nkill -9 $$\n"),
        // A descendant that keeps writing after the program exited 0: the
        // executor stops waiting for it once its grace ends.
        Ending::PrintsThenExitsLeavingAWriter => {
            format!("#!/bin/sh\ncat <<'EOT'\n{text}\nEOT\n(sleep 2; echo late) &\nexit 0\n")
        }
    };
    if !matches!(ending, Ending::Missing) {
        crate::fake_executable::write_fake_executable(&path, script).expect("plant stand-in");
    }
    let program = path.display().to_string();
    (dir, program)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_app_paths_gives_each_call_its_own_root_even_for_one_label() {
        assert_each_call_gets_its_own_root(|| temp_app_paths("same-label").0);
    }
}
