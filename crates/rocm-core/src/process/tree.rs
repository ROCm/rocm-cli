// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Reading a process tree and signalling it without trusting a PID twice.
//!
//! A private child of [`process.rs`](super), split out to keep that file under the
//! module size limit and re-exported from there under its original paths. The tree
//! is read as [`process_tree_identities`]: each process's parent PID and start-time
//! come from one read of its `/proc/<pid>/stat`, and a process is signalled only
//! while its start-time still matches the one read with its parent, so a PID that
//! was recycled between two reads is never signalled.

#[cfg(not(windows))]
use super::walk_process_tree;
use crate::proc_lifecycle::ProcessIdentity;
#[cfg(not(windows))]
use std::fs;

/// Send `signal` to `pid`, optionally extending to its transitive children.
///
/// Delivery to a process that has already exited (`ESRCH`) counts as success:
/// the goal — that process no longer running — is already met. Returns `false`
/// only when a signal could not be delivered for another reason (for example
/// `EPERM`). Used by the verified-termination logic in [`proc_lifecycle`](crate::proc_lifecycle).
///
/// With `include_tree` every child is signalled only after its start-time is
/// read again and still matches the one taken with its parent PID
/// ([`signal_verified_tree`]), so a PID that was recycled since is left alone.
#[cfg(not(windows))]
pub(crate) fn signal_process_scope(pid: u32, signal: i32, include_tree: bool) -> bool {
    if include_tree {
        return signal_verified_tree(pid, signal).is_none();
    }
    kill_pid(pid, signal).is_ok()
}

/// `kill(pid, signal)`, where a process that is already gone (`ESRCH`) is not an
/// error: the goal is met.
#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
fn kill_pid(pid: u32, signal: i32) -> std::io::Result<()> {
    let status = unsafe { libc::kill(pid.cast_signed(), signal) };
    if status == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err(error)
    }
}

/// Send `signal` to `root` and to every process under it that is still the one
/// the tree was read from, and return the last delivery that failed for a reason
/// other than the process being gone.
///
/// `root` is named by the caller, who has already verified it, so it is always
/// signalled. A descendant is signalled only when its start-time, read again
/// just before the signal, equals the one read together with its parent PID
/// ([`process_tree_identities`]): a PID that exited and was handed to an
/// unrelated process in between reads differently and is skipped, and one whose
/// start-time was never readable cannot be verified and is skipped too.
#[cfg(not(windows))]
pub(super) fn signal_verified_tree(root: u32, signal: i32) -> Option<(u32, std::io::Error)> {
    signal_members(
        root,
        &process_tree_identities(root),
        crate::proc_lifecycle::process_start_ticks,
        |pid| kill_pid(pid, signal),
    )
}

/// [`signal_verified_tree`] over a given snapshot, with the start-time read and
/// the signal supplied by the caller so a test gives every answer a read can
/// give, a recycled PID included.
#[cfg(not(windows))]
fn signal_members(
    root: u32,
    members: &[ProcessIdentity],
    live_start_ticks: impl Fn(u32) -> Option<u64>,
    mut send: impl FnMut(u32) -> std::io::Result<()>,
) -> Option<(u32, std::io::Error)> {
    let mut last_error = None;
    for member in members {
        let verified = member.pid == root
            || member
                .start_ticks
                .is_some_and(|recorded| live_start_ticks(member.pid) == Some(recorded));
        if !verified {
            continue;
        }
        if let Err(error) = send(member.pid) {
            last_error = Some((member.pid, error));
        }
    }
    last_error
}

/// Snapshot `root` plus its transitive descendants, each bound to the start-time
/// read in the same look as its parent PID.
///
/// Used by [`proc_lifecycle`](crate::proc_lifecycle) to bind a tree termination to the exact processes
/// present when the stop began. The parent PID and the start-time of one
/// process come from one read of its `/proc/<pid>/stat`, so a process whose PID
/// is recycled between two reads can never be filed under the new owner's
/// start-time. On platforms without `/proc` only `root` is returned.
#[cfg(not(windows))]
pub(crate) fn process_tree_identities(root: u32) -> Vec<ProcessIdentity> {
    let mut children: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    let mut starts: std::collections::HashMap<u32, Option<u64>> = std::collections::HashMap::new();
    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            if let Some((ppid, start_ticks)) = read_parent_and_start(pid) {
                children.entry(ppid).or_default().push(pid);
                starts.insert(pid, start_ticks);
            }
        }
    }

    walk_process_tree(root, &children)
        .into_iter()
        .map(|pid| ProcessIdentity::new(pid, starts.get(&pid).copied().flatten()))
        .collect()
}

#[cfg(windows)]
pub(crate) fn process_tree_identities(root: u32) -> Vec<ProcessIdentity> {
    vec![ProcessIdentity::capture(root)]
}

/// Read the parent PID and the start-time of `pid` from one read of
/// `/proc/<pid>/stat`.
#[cfg(not(windows))]
fn read_parent_and_start(pid: u32) -> Option<(u32, Option<u64>)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_parent_and_start(&stat)
}

/// The parent PID (field 4) and the start-time (field 22) in the text of one
/// `/proc/<pid>/stat`, the start-time `None` when it does not parse.
///
/// The `comm` field can contain spaces and parentheses, so both are parsed from
/// the text after the final `)`: there the state is index 0, the parent PID
/// index 1 and the start-time index 19.
#[cfg(not(windows))]
fn parse_parent_and_start(stat: &str) -> Option<(u32, Option<u64>)> {
    let after_comm = stat.get(stat.rfind(')')? + 1..)?;
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    let parent = fields.next()?.parse::<u32>().ok()?;
    let start_ticks = fields.nth(17).and_then(|ticks| ticks.parse::<u64>().ok());
    Some((parent, start_ticks))
}

// Every test here reads `/proc` or signals by PID, so none builds on Windows, and
// the module is left out there rather than compiled with nothing in it.
#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;

    /// The parent PID and the start-time come out of one `/proc/<pid>/stat`, past
    /// a `comm` that holds spaces and a closing parenthesis. The text is built so
    /// that the field after `comm` is the state, the parent PID follows it and the
    /// start-time is the 22nd field of the line.
    #[cfg(not(windows))]
    #[test]
    fn a_stat_line_gives_the_parent_and_the_start_time_together() {
        let stat =
            "1234 (a b) c) S 77 1234 1234 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 987654 5000 400";
        assert_eq!(parse_parent_and_start(stat), Some((77, Some(987_654))));
        let short = "1234 (x) S 77 1234";
        assert_eq!(
            parse_parent_and_start(short),
            Some((77, None)),
            "a start-time that is not there is none, not an error"
        );
        assert_eq!(parse_parent_and_start("1234 x S 77"), None, "no `comm`");
        assert_eq!(
            parse_parent_and_start("1234 (x) S x"),
            None,
            "no parent PID"
        );
    }

    /// A descendant is signalled only while it is still the process the tree was
    /// read from: a PID whose start-time now differs (it exited and was recycled),
    /// or whose start-time was never read, is left alone, and the root, which the
    /// caller verified, is always signalled.
    #[cfg(not(windows))]
    #[test]
    fn a_recycled_or_unverifiable_descendant_is_not_signalled() {
        let members = [
            ProcessIdentity::new(10, Some(1)),
            ProcessIdentity::new(11, Some(5)),
            ProcessIdentity::new(12, Some(7)),
            ProcessIdentity::new(13, None),
            ProcessIdentity::new(14, Some(9)),
        ];
        let live = |pid: u32| match pid {
            11 => Some(5),
            12 => Some(8),
            13 => Some(3),
            _ => None,
        };
        let mut signalled = Vec::new();
        let failed = signal_members(10, &members, live, |pid| {
            signalled.push(pid);
            Ok(())
        });
        assert!(failed.is_none());
        assert_eq!(
            signalled,
            [10, 11],
            "the root and the one descendant whose start-time still matches; 12 was \
             recycled, 13 has no recorded start-time and 14 is gone"
        );
    }

    /// A signal that cannot be delivered is reported with the PID it failed for,
    /// and does not stop the others from being sent.
    #[cfg(not(windows))]
    #[test]
    fn a_failed_delivery_is_reported_and_the_rest_are_still_sent() {
        let members = [
            ProcessIdentity::new(20, Some(1)),
            ProcessIdentity::new(21, Some(2)),
            ProcessIdentity::new(22, Some(3)),
        ];
        let mut signalled = Vec::new();
        let failed = signal_members(
            20,
            &members,
            |pid| Some(u64::from(pid - 19)),
            |pid| {
                signalled.push(pid);
                if pid == 21 {
                    Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(signalled, [20, 21, 22]);
        let (pid, error) = failed.expect("the delivery to 21 failed");
        assert_eq!(pid, 21);
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
    }

    /// A real tree is read with the start-time each process has: the identity
    /// taken with the parent PID is the one a later read of the same process gives.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_real_tree_is_read_with_each_process_start_time() {
        use std::time::{Duration, Instant};

        let mut host = std::process::Command::new("sh")
            .args(["-c", "sleep 60 & sleep 60 & read line"])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("spawn the stand-in host");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut tree = process_tree_identities(host.id());
        while tree.len() < 3 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            tree = process_tree_identities(host.id());
        }
        assert_eq!(tree.len(), 3, "the shell and its two sleeps: {tree:?}");
        assert_eq!(tree[0].pid, host.id(), "the root comes first");
        for member in &tree {
            assert!(
                member.start_ticks.is_some(),
                "a live process has a readable start-time: {member:?}"
            );
            assert_eq!(
                member.start_ticks,
                crate::proc_lifecycle::process_start_ticks(member.pid),
                "{member:?}"
            );
        }
        host.kill().expect("kill the stand-in host");
        host.wait().expect("reap the stand-in host");
        for member in &tree[1..] {
            let _ = kill_pid(member.pid, libc::SIGKILL);
        }
    }
}
