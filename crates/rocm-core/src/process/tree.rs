// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Reading a process tree and signalling it without trusting a PID twice.
//!
//! A private child of [`process.rs`](super), split out to keep that file under the
//! module size limit and re-exported from there under its original paths. The tree
//! is read as [`process_tree_identities`]: each process's parent PID and start-time
//! come from one read of its `/proc/<pid>/stat`, `/proc` is read twice, and a
//! process is part of the tree only when both reads agree on its PID, its parent
//! and its start-time, and its parent is part of the tree. The root has to be the
//! process the caller named, in both reads. A PID that was recycled between two
//! reads, whether it is a descendant, the parent of one, or the root, is
//! therefore never signalled. What is left is the window between the last read and
//! the signal itself, which `kill(2)` by PID cannot close.

use crate::proc_lifecycle::ProcessIdentity;
#[cfg(not(windows))]
use std::collections::{HashMap, HashSet};
#[cfg(not(windows))]
use std::fs;

/// What reading the tree under a named root found.
// Only the Unix read can find a root gone or changed: on Windows the tree is just
// the root, so nothing builds the other two variants there, though the decision on
// them is shared by every platform.
#[cfg_attr(windows, allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TreeRead {
    /// The root and what is under it, the root first, each process bound to the
    /// start-time both reads saw.
    Tree(Vec<ProcessIdentity>),
    /// The same, but a process under the tree moved while it was read twice: it
    /// exited, started, or changed parent (its launcher exited and it was adopted).
    /// What is listed is still verified, but the read did not settle, so it may
    /// not be the whole tree. Callers act on it as they do on [`TreeRead::Tree`];
    /// none reads again.
    Unsettled(Vec<ProcessIdentity>),
    /// The root is not in the reads as a process that can be told from a stranger:
    /// it has exited, or a read did not list it, or neither read gave its
    /// start-time although the caller named one. Only the process's own identity
    /// says which ([`identity_state`](crate::proc_lifecycle::identity_state)), so
    /// the caller asks it before it concludes anything.
    RootUnlisted,
    /// A process holds the root's PID, but it is not the one that was named: two
    /// readable start-times differ, between the two reads or from the one given.
    /// A start-time that could not be read is no evidence either way and does not
    /// land here. Nothing under it belongs to the caller.
    RootChanged,
}

/// Send `signal` to `id`, optionally extending to its transitive children.
///
/// Delivery to a process that has already exited (`ESRCH`) counts as success:
/// the goal — that process no longer running — is already met. Returns `false`
/// only when a signal could not be delivered for another reason (for example
/// `EPERM`, or the PID now naming another process). Used by the
/// verified-termination logic in [`proc_lifecycle`](crate::proc_lifecycle).
///
/// With `include_tree` the tree is read as [`process_tree_identities`] and every
/// child is signalled only after its start-time is read again and still matches
/// the one both reads saw ([`signal_verified_tree`]).
#[cfg(not(windows))]
pub(crate) fn signal_process_scope(id: &ProcessIdentity, signal: i32, include_tree: bool) -> bool {
    if include_tree {
        return signal_verified_tree(id, signal).is_none();
    }
    kill_pid(id.pid, signal).is_ok()
}

/// `kill(pid, signal)`, where a process that is already gone (`ESRCH`) is not an
/// error: the goal is met.
#[cfg(not(windows))]
#[allow(unsafe_code)] // libc FFI
pub(super) fn kill_pid(pid: u32, signal: i32) -> std::io::Result<()> {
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
/// A root that is gone has nothing to signal and is not a failure. A root that
/// another process now holds is: nothing is signalled, and the error says so.
/// Otherwise `root` is signalled, and a descendant only when its start-time, read
/// again just before the signal, equals the one both reads of the tree saw: a PID
/// that exited and was handed to an unrelated process in between reads
/// differently and is skipped, and one whose start-time was never readable cannot
/// be verified and is skipped too.
///
/// A root the reads did not list is signalled alone when its own identity still
/// confirms it ([`signal_unlisted_root`]): a read that failed to list it is no
/// reason to leave a running, confirmed process unsignalled.
#[cfg(not(windows))]
pub(super) fn signal_verified_tree(
    root: &ProcessIdentity,
    signal: i32,
) -> Option<(u32, std::io::Error)> {
    match process_tree_identities(root) {
        TreeRead::Tree(members) | TreeRead::Unsettled(members) => signal_members(
            root.pid,
            &members,
            crate::proc_lifecycle::process_start_ticks,
            |pid| kill_pid(pid, signal),
        ),
        TreeRead::RootUnlisted => {
            signal_unlisted_root(root, crate::proc_lifecycle::identity_state(root), |pid| {
                kill_pid(pid, signal)
            })
        }
        TreeRead::RootChanged => Some((
            root.pid,
            std::io::Error::other(
                "another process now holds this PID; nothing under it was signalled",
            ),
        )),
    }
}

/// What [`signal_verified_tree`] does for a root the reads did not list, given
/// what its own identity says: signal it alone only when it is running and is the
/// named process, count a process that is gone as done, and report anything else
/// as a failure without signalling.
#[cfg(not(windows))]
fn signal_unlisted_root(
    root: &ProcessIdentity,
    state: crate::proc_lifecycle::IdentityState,
    send: impl FnOnce(u32) -> std::io::Result<()>,
) -> Option<(u32, std::io::Error)> {
    use crate::proc_lifecycle::IdentityState;

    match state {
        IdentityState::Gone => None,
        IdentityState::Matches => send(root.pid).err().map(|error| (root.pid, error)),
        IdentityState::Recycled => Some((
            root.pid,
            std::io::Error::other("another process now holds this PID; nothing was signalled"),
        )),
        IdentityState::Indeterminate => Some((
            root.pid,
            std::io::Error::other("this PID could not be confirmed; nothing was signalled"),
        )),
    }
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

/// One process as one read of `/proc` saw it.
#[cfg(not(windows))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Row {
    pid: u32,
    ppid: u32,
    start: Option<u64>,
}

/// Every process `/proc` lists, each with the parent PID and start-time of one
/// read of its stat file.
#[cfg(not(windows))]
fn scan_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    if let Ok(entries) = fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            if let Some((ppid, start)) = read_parent_and_start(pid) {
                rows.push(Row { pid, ppid, start });
            }
        }
    }
    rows
}

/// Snapshot `root` plus its transitive descendants, each bound to the start-time
/// both reads of `/proc` saw.
///
/// Used by [`proc_lifecycle`](crate::proc_lifecycle) to bind a tree termination to the exact processes
/// present when the stop began. On platforms without `/proc` only `root` is
/// returned.
#[cfg(not(windows))]
pub(crate) fn process_tree_identities(root: &ProcessIdentity) -> TreeRead {
    let first = scan_rows();
    let second = scan_rows();
    verified_snapshot(root, &first, &second)
}

#[cfg(windows)]
pub(crate) fn process_tree_identities(root: &ProcessIdentity) -> TreeRead {
    TreeRead::Tree(vec![*root])
}

/// The tree under `root` that two reads of `/proc` agree on.
///
/// A row counts only when the later read has the same row: the same PID with the
/// same parent and start-time. A process that has been replaced between the reads
/// (its PID now names another process) or that moved to another parent has a row
/// that differs, and is left out together with everything the walk can only reach
/// through it. That is what keeps the child of a recycled launcher PID from being
/// filed under the old launcher. The root must be listed in both reads, and the
/// start-times that can be read for it, in either read and from the caller, must
/// all agree: two that differ are [`TreeRead::RootChanged`], and one that could
/// not be read is not evidence of that. When the caller named a start-time and
/// neither read could give one, the root cannot be told from a stranger and is
/// [`TreeRead::RootUnlisted`]. The root is listed with the start-time the reads
/// gave it even when it changed parent between them, so the caller can still tell
/// it from a process that takes its PID.
///
/// The result is [`TreeRead::Unsettled`] when a row that differs between the reads
/// hangs off the tree in either of them: an empty tree read that way is not one
/// that is known to be empty, since a process that was handed to the root as its
/// launcher exited is left out of this read and is found by the next.
#[cfg(not(windows))]
fn verified_snapshot(root: &ProcessIdentity, first: &[Row], second: &[Row]) -> TreeRead {
    let earlier: HashMap<u32, Row> = first.iter().map(|row| (row.pid, *row)).collect();
    let later: HashMap<u32, Row> = second.iter().map(|row| (row.pid, *row)).collect();
    let Some(root_row) = first.iter().find(|row| row.pid == root.pid) else {
        return TreeRead::RootUnlisted;
    };
    let Some(root_later) = later.get(&root.pid) else {
        return TreeRead::RootUnlisted;
    };
    let mut readable = [root_row.start, root_later.start, root.start_ticks]
        .into_iter()
        .flatten();
    let root_start = readable.next();
    if readable.any(|start| Some(start) != root_start) {
        return TreeRead::RootChanged;
    }
    if root.start_ticks.is_some() && root_row.start.or(root_later.start).is_none() {
        return TreeRead::RootUnlisted;
    }

    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut starts: HashMap<u32, Option<u64>> = HashMap::new();
    for row in first.iter().filter(|row| later.get(&row.pid) == Some(*row)) {
        children.entry(row.ppid).or_default().push(row.pid);
        starts.insert(row.pid, row.start);
    }
    let members: Vec<ProcessIdentity> = super::walk_process_tree(root.pid, &children)
        .into_iter()
        .map(|pid| {
            let start = if pid == root.pid {
                root_start
            } else {
                starts.get(&pid).copied().flatten()
            };
            ProcessIdentity::new(pid, start)
        })
        .collect();
    let in_tree: HashSet<u32> = members.iter().map(|member| member.pid).collect();
    let moved_under_the_tree = |rows: &[Row], other: &HashMap<u32, Row>| {
        rows.iter()
            .any(|row| other.get(&row.pid) != Some(row) && in_tree.contains(&row.ppid))
    };
    if moved_under_the_tree(first, &later) || moved_under_the_tree(second, &earlier) {
        TreeRead::Unsettled(members)
    } else {
        TreeRead::Tree(members)
    }
}

/// Read the parent PID and the start-time of `pid` from one read of
/// `/proc/<pid>/stat`.
#[cfg(not(windows))]
fn read_parent_and_start(pid: u32) -> Option<(u32, Option<u64>)> {
    let stat = fs::read(format!("/proc/{pid}/stat")).ok()?;
    parse_parent_and_start(&stat)
}

/// The parent PID (field 4) and the start-time (field 22) in the text of one
/// `/proc/<pid>/stat`, the start-time `None` when it does not parse.
///
/// Both come from the text after `comm`
/// ([`stat_after_comm`](crate::proc_lifecycle::stat_after_comm), which holds the
/// reason the file is read as bytes): there the state is index 0, the parent PID
/// index 1 and the start-time index 19.
#[cfg(not(windows))]
fn parse_parent_and_start(stat: &[u8]) -> Option<(u32, Option<u64>)> {
    let after_comm = crate::proc_lifecycle::stat_after_comm(stat)?;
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
    #[test]
    fn a_stat_line_gives_the_parent_and_the_start_time_together() {
        let stat =
            b"1234 (a b) c) S 77 1234 1234 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 987654 5000 400";
        assert_eq!(parse_parent_and_start(stat), Some((77, Some(987_654))));
        let short = b"1234 (x) S 77 1234";
        assert_eq!(
            parse_parent_and_start(short),
            Some((77, None)),
            "a start-time that is not there is none, not an error"
        );
        assert_eq!(parse_parent_and_start(b"1234 x S 77"), None, "no `comm`");
        assert_eq!(
            parse_parent_and_start(b"1234 (x) S x"),
            None,
            "no parent PID"
        );
    }

    /// A process whose name is not UTF-8 is still in the tree, with its parent
    /// and start-time: the read is of bytes, and a string read would have dropped
    /// its row and, with it, a worker under it.
    #[test]
    fn a_stat_line_with_a_comm_that_is_not_utf8_is_read() {
        let stat = b"1234 (w\xffrker) S 77 1234 1234 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 424242 5000 400";
        assert_eq!(parse_parent_and_start(stat), Some((77, Some(424_242))));
    }

    /// A live process whose name is not UTF-8 is listed in `/proc` with its row
    /// intact, and so is the worker it started: reading the tree finds both.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_worker_under_a_process_with_a_comm_that_is_not_utf8_is_in_the_tree() {
        use std::os::unix::ffi::OsStrExt;

        let Some(sh) = ["/bin/sh", "/usr/bin/sh"]
            .into_iter()
            .map(std::path::Path::new)
            .find(|path| path.exists())
        else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("rocm-tree-comm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch directory");
        let link = dir.join(std::ffi::OsStr::from_bytes(b"s\xffh"));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(sh, &link).expect("link sh under the odd name");
        let mut launcher = std::process::Command::new(&link)
            .args(["-c", "sleep 60 & read line"])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("spawn the launcher");
        let root = ProcessIdentity::capture(launcher.id());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut found = Vec::new();
        while found.len() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
            found = match process_tree_identities(&root) {
                TreeRead::Tree(members) | TreeRead::Unsettled(members) => members,
                other => panic!("the launcher is alive, got {other:?}"),
            };
        }
        let _ = launcher.kill();
        let _ = launcher.wait();
        for member in found.iter().skip(1) {
            let _ = kill_pid(member.pid, libc::SIGKILL);
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(found.len(), 2, "the launcher and its worker: {found:?}");
    }

    /// A descendant is signalled only while it is still the process the tree was
    /// read from: a PID whose start-time now differs (it exited and was recycled),
    /// or whose start-time was never read, is left alone, and the root, which the
    /// caller verified, is always signalled.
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

    const fn row(pid: u32, ppid: u32, start: u64) -> Row {
        Row {
            pid,
            ppid,
            start: Some(start),
        }
    }

    /// A snapshot's members, as `(pid, start)` pairs, or what was found instead.
    fn members_of(read: &TreeRead) -> Vec<(u32, Option<u64>)> {
        match read {
            TreeRead::Tree(members) | TreeRead::Unsettled(members) => members
                .iter()
                .map(|member| (member.pid, member.start_ticks))
                .collect(),
            other => panic!("expected a tree, got {other:?}"),
        }
    }

    /// A launcher that exits between the two reads hands its worker to the root:
    /// the worker's row differs between the reads, so it is left out of this
    /// snapshot, and the read says so instead of reporting a tree with nothing
    /// under the root, which would end the caller's passes with the worker
    /// running.
    #[test]
    fn a_worker_handed_to_the_root_between_the_reads_leaves_the_read_unsettled() {
        let first = [row(10, 1, 100), row(20, 10, 200), row(21, 20, 210)];
        let second = [row(10, 1, 100), row(21, 10, 210)];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &first, &second);
        assert_eq!(
            read,
            TreeRead::Unsettled(vec![ProcessIdentity::new(10, Some(100))]),
            "the worker is not in this read, and the read is not final"
        );
    }

    /// A process that starts under the tree after the first read is in only the
    /// second one, and is likewise a reason to read again.
    #[test]
    fn a_process_started_under_the_tree_between_the_reads_leaves_the_read_unsettled() {
        let first = [row(10, 1, 100)];
        let second = [row(10, 1, 100), row(30, 10, 300)];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &first, &second);
        assert!(matches!(read, TreeRead::Unsettled(_)), "{read:?}");
    }

    /// Churn elsewhere on the machine does not: processes that come and go under
    /// something that is not part of the tree leave the read settled, so a tree
    /// that is empty is found empty on a busy host too.
    #[test]
    fn processes_that_move_outside_the_tree_leave_the_read_settled() {
        let first = [row(10, 1, 100), row(50, 1, 500), row(51, 50, 510)];
        let second = [row(10, 1, 100), row(51, 1, 510), row(60, 50, 600)];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &first, &second);
        assert_eq!(
            read,
            TreeRead::Tree(vec![ProcessIdentity::new(10, Some(100))])
        );
    }

    /// The root keeps the start-time both reads gave it when it changed parent
    /// between them (its own parent exited and it was adopted): a root listed with
    /// no start-time could only be waited on by PID, and a PID can be reused.
    #[test]
    fn a_root_that_changed_parent_between_the_reads_keeps_its_start_time() {
        let first = [row(10, 5, 100), row(11, 10, 110)];
        let second = [row(10, 1, 100), row(11, 10, 110)];
        let read = verified_snapshot(&ProcessIdentity::new(10, None), &first, &second);
        assert_eq!(
            members_of(&read),
            [(10, Some(100)), (11, Some(110))],
            "the root is first, with the start-time both reads gave it"
        );
    }

    /// Two reads that agree give the whole tree, the root first, each process with
    /// the start-time both reads saw; a process that is under nothing the root owns
    /// is not in it.
    #[test]
    fn two_reads_that_agree_give_the_tree_under_the_root() {
        let rows = [
            row(1, 0, 1),
            row(10, 1, 100),
            row(11, 10, 110),
            row(12, 10, 120),
            row(13, 12, 130),
            row(99, 1, 990),
        ];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &rows, &rows);
        let mut found = members_of(&read);
        assert_eq!(found.remove(0), (10, Some(100)), "the root comes first");
        found.sort_unstable();
        assert_eq!(
            found,
            [(11, Some(110)), (12, Some(120)), (13, Some(130))],
            "everything under 10 and nothing else"
        );
    }

    /// The child of a PID that was recycled between the two reads is not filed
    /// under the old owner. The first read saw launcher 20 with a child 21 that
    /// had been started by whatever holds PID 20 by then; the second read finds
    /// PID 20 held by another process, so neither is part of the tree.
    #[test]
    fn a_child_of_a_recycled_parent_pid_is_not_in_the_tree() {
        let first = [row(10, 1, 100), row(20, 10, 200), row(21, 20, 210)];
        let second = [row(10, 1, 100), row(20, 10, 999), row(21, 20, 210)];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &first, &second);
        assert_eq!(
            members_of(&read),
            [(10, Some(100))],
            "20 was replaced between the reads, so it and what hangs off it are out"
        );
    }

    /// A process that moved to another parent between the reads (its old parent
    /// exited and it was adopted) is left out of this snapshot; a later read finds
    /// it under its new parent.
    #[test]
    fn a_process_that_changed_parent_between_the_reads_is_left_out() {
        let first = [row(10, 1, 100), row(20, 10, 200), row(21, 20, 210)];
        let second = [row(10, 1, 100), row(21, 1, 210)];
        let read = verified_snapshot(&ProcessIdentity::new(10, Some(100)), &first, &second);
        assert_eq!(members_of(&read), [(10, Some(100))]);
    }

    /// The root has to be the process that was named, in both reads: one with
    /// another start-time than the caller gave, or one that changed between the
    /// reads, is `RootChanged` and nothing under it is returned; a PID in neither
    /// read is `RootUnlisted`.
    #[test]
    fn a_root_that_is_not_the_named_process_is_rejected() {
        let rows = [row(10, 1, 100), row(11, 10, 110)];
        assert_eq!(
            verified_snapshot(&ProcessIdentity::new(10, Some(555)), &rows, &rows),
            TreeRead::RootChanged,
            "PID 10 holds a process that started at another time than the named one"
        );
        let swapped = [row(10, 1, 101), row(11, 10, 110)];
        assert_eq!(
            verified_snapshot(&ProcessIdentity::new(10, None), &rows, &swapped),
            TreeRead::RootChanged,
            "the root changed between the two reads"
        );
        assert_eq!(
            verified_snapshot(&ProcessIdentity::new(77, Some(1)), &rows, &rows),
            TreeRead::RootUnlisted
        );
        assert_eq!(
            verified_snapshot(
                &ProcessIdentity::new(10, Some(100)),
                &rows,
                &[row(11, 10, 110)]
            ),
            TreeRead::RootUnlisted,
            "the root exited between the reads"
        );
        let unnamed = verified_snapshot(&ProcessIdentity::new(10, None), &rows, &rows);
        assert_eq!(
            members_of(&unnamed),
            [(10, Some(100)), (11, Some(110))],
            "a root named without a start-time is taken as the reads agree on it"
        );
    }

    const fn unreadable(pid: u32, ppid: u32) -> Row {
        Row {
            pid,
            ppid,
            start: None,
        }
    }

    /// A start-time that one read could not give is no evidence that another
    /// process holds the PID: the root that the other read and the caller agree on
    /// is the named process, listed with that start-time, and is signalled. Reading
    /// it as `RootChanged` would end the stop as a successful one with a running
    /// process left alone.
    #[test]
    fn a_root_whose_start_time_was_unreadable_in_one_read_is_still_the_named_process() {
        let named = ProcessIdentity::new(10, Some(100));
        for (first, second) in [
            ([unreadable(10, 1)], [row(10, 1, 100)]),
            ([row(10, 1, 100)], [unreadable(10, 1)]),
        ] {
            let read = verified_snapshot(&named, &first, &second);
            assert_eq!(members_of(&read), [(10, Some(100))], "{first:?} {second:?}");
        }
        let unnamed = ProcessIdentity::new(10, None);
        let read = verified_snapshot(&unnamed, &[unreadable(10, 1)], &[row(10, 1, 100)]);
        assert_eq!(
            members_of(&read),
            [(10, Some(100))],
            "a root named without a start-time takes the one a read gave"
        );
        assert_eq!(
            verified_snapshot(&named, &[unreadable(10, 1)], &[row(10, 1, 555)]),
            TreeRead::RootChanged,
            "a readable start-time that differs from the named one is still a different process"
        );
    }

    /// A root whose start-time neither read could give cannot be told from a
    /// stranger when the caller named one: it is left for the caller to ask the
    /// process itself, not declared changed. A root named without a start-time has
    /// nothing to be told from and is read as it is.
    #[test]
    fn a_root_with_no_readable_start_time_is_unlisted_only_when_one_was_named() {
        let rows = [unreadable(10, 1), unreadable(11, 10)];
        assert_eq!(
            verified_snapshot(&ProcessIdentity::new(10, Some(100)), &rows, &rows),
            TreeRead::RootUnlisted
        );
        let read = verified_snapshot(&ProcessIdentity::new(10, None), &rows, &rows);
        assert_eq!(
            members_of(&read),
            [(10, None), (11, None)],
            "the child is listed with no start-time, which `signal_members` will not trust"
        );
    }

    /// A root that the reads did not list is signalled alone when its own identity
    /// confirms it, and not otherwise: the signal goes to a process that is the
    /// named one, a gone process is done, and a stranger or an unconfirmable one is
    /// a failure with nothing signalled.
    #[test]
    fn an_unlisted_root_is_signalled_only_when_its_identity_matches() {
        use crate::proc_lifecycle::IdentityState;

        let root = ProcessIdentity::new(10, Some(100));
        for (state, signalled, failed) in [
            (IdentityState::Matches, vec![10], false),
            (IdentityState::Gone, vec![], false),
            (IdentityState::Recycled, vec![], true),
            (IdentityState::Indeterminate, vec![], true),
        ] {
            let mut sent = Vec::new();
            let result = signal_unlisted_root(&root, state, |pid| {
                sent.push(pid);
                Ok(())
            });
            assert_eq!(sent, signalled, "{state:?}");
            assert_eq!(result.is_some(), failed, "{state:?}");
        }
        let (pid, error) = signal_unlisted_root(&root, IdentityState::Matches, |_| {
            Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
        })
        .expect("the delivery failed");
        assert_eq!(pid, 10);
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
        let root = ProcessIdentity::capture(host.id());
        let read_members = || match process_tree_identities(&root) {
            TreeRead::Tree(members) | TreeRead::Unsettled(members) => members,
            other => panic!("the stand-in host is alive, got {other:?}"),
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut tree = read_members();
        while tree.len() < 3 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            tree = read_members();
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
