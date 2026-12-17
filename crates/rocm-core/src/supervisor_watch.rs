// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The watch an engine host keeps on the `rocmd supervise` process that started
//! it.
//!
//! `rocmd supervise` runs the engine host (`rocm __engine-serve-http`) as its
//! child and ends the engine's process tree from `Drop` when it leaves early. A
//! supervisor that is killed from outside (`SIGKILL`, the OOM killer) runs no
//! `Drop`, and nothing else reaches the host: it and the engine under it would
//! keep running with no supervisor. So the supervisor hands the host its own
//! identity ([`SUPERVISOR_FLAG`]) and the host polls it. When the supervisor is
//! gone the host ends its own process tree and exits.
//!
//! Only a supervised host is told, and only through its command line, so an
//! engine launched by `rocm serve` directly, which has no supervisor and is meant
//! to outlive the command that started it, is not touched, and no process the
//! host starts inherits a supervisor it is not supervised by.
//!
//! Ending the host races with the host's own work, and four things keep the race
//! from leaving an engine behind or from recording the wrong ending:
//!
//! - A child the host starts goes through [`start_child`]. The watch takes the
//!   same lock before it reads the tree, so a child either has started before the
//!   tree is read, and is in it, or is refused.
//! - A host that is being ended does not exit on its own while the watch is still
//!   working: the adapters leave through [`exit_process`] and [`wait_if_ending`],
//!   which hold back until the watch, which exits the process when it is done.
//! - On Linux the host becomes a child subreaper when it begins to end, so a worker
//!   that an engine's launcher starts while it is being ended, and then leaves
//!   behind by exiting, is handed to the host and not to `init`, and the next read
//!   of the tree finds it.
//! - The caller's `on_lost` ([`LossPhase`]) is called when the loss is found, before
//!   anything is ended, so it can settle what the engine's own state says about a
//!   stop while the engine has not yet written its last state, and again once the
//!   host's own thread has stopped writing: that is when the loss is recorded. A
//!   clean exit the engine makes on `SIGTERM` cannot then leave a `stopped` record
//!   behind, and no record that recovery would restart exists while the engine it
//!   names is still running, except on Windows, where ending the tree ends the
//!   host, so the record is made first and the engine ends right after it (when
//!   the host's exit closes the job, or the fallback kills the tree). What is
//!   recorded, and for whom, is the caller's: it is the engine's record that a
//!   recovery reads.

use crate::proc_lifecycle::{IdentityState, ProcessIdentity, identity_state};
#[cfg(not(windows))]
use crate::proc_lifecycle::{KillScope, terminate_verified};
use std::io::Write;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The hidden `__engine-serve-http` flag the supervisor passes its host, followed
/// by the supervisor's identity as [`encode_supervisor`] writes it.
pub const SUPERVISOR_FLAG: &str = "--supervisor";

/// How often the host looks at its supervisor.
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// How long the watch waits, once the tree is ended, for the host's own thread to
/// stop at [`exit_process`] or [`wait_if_ending`] before it records the loss for
/// the last time. The thread is only writing its engine's last state by then, so
/// the wait ends at once in practice; the bound is for a thread that is blocked on
/// something else.
#[cfg(any(not(windows), test))]
const PARK_WAIT: Duration = Duration::from_secs(3);

/// How long each process the host ends gets to exit after `SIGTERM` before it is
/// killed, and then how long the host waits for that.
#[cfg(not(windows))]
const TERMINATION_GRACE: Duration = Duration::from_secs(2);

/// How many times the host reads its tree and ends what it finds, so a process
/// that was started between one read and the next is found by the next. The tree
/// is empty at the first read that finds nothing.
#[cfg(not(windows))]
const TERMINATION_PASSES: usize = 5;

/// What the host does about its supervisor's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Watch {
    /// The supervisor may still be there: keep running.
    Keep,
    /// The supervisor is gone: end the host's process tree.
    End,
}

/// The host's decision for `state`.
///
/// Only a supervisor that is gone, or whose PID another process now holds, ends
/// the host. [`IdentityState::Indeterminate`] means a failure to look, not an
/// exit (the same reading [`identity_state`] gives a stop), so it keeps the
/// service running: a healthy engine is not worth taking down on a read that
/// failed.
#[must_use]
const fn verdict(state: IdentityState) -> Watch {
    match state {
        IdentityState::Gone | IdentityState::Recycled => Watch::End,
        IdentityState::Matches | IdentityState::Indeterminate => Watch::Keep,
    }
}

/// `identity` as the value of [`SUPERVISOR_FLAG`]: `pid:start_ticks`, or just the
/// PID where no start-time could be read.
#[must_use]
pub fn encode_supervisor(identity: &ProcessIdentity) -> String {
    match identity.start_ticks {
        Some(ticks) => format!("{}:{ticks}", identity.pid),
        None => identity.pid.to_string(),
    }
}

/// The identity [`encode_supervisor`] wrote, or `None` for anything else,
/// including PID 0.
#[must_use]
pub fn parse_supervisor(raw: &str) -> Option<ProcessIdentity> {
    let (pid, ticks) = match raw.split_once(':') {
        Some((pid, ticks)) => (pid, Some(ticks)),
        None => (raw, None),
    };
    let pid: u32 = pid.parse().ok().filter(|pid| *pid != 0)?;
    let start_ticks = match ticks {
        Some(ticks) => Some(ticks.parse().ok()?),
        None => None,
    };
    Some(ProcessIdentity::new(pid, start_ticks))
}

/// Whether the host is being ended. Taken by every child start and by every exit
/// the host makes on its own, so those never interleave with the watch's read of
/// the tree.
static ENDING: Mutex<bool> = Mutex::new(false);

fn ending() -> MutexGuard<'static, bool> {
    // A thread that panicked holding this lock cannot have left it half done: it
    // only ever reads or sets one flag.
    ENDING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Run `spawn`, which starts a child process of the host, unless the host is
/// being ended; then it is refused without running.
///
/// The long-lived children of an engine host (the engine's own process) start
/// through here. While `spawn` runs the watch cannot begin to end the host, so
/// the child either exists when the watch reads the tree or is never started.
/// A host with no supervisor is never ended, and `spawn` runs as it would have.
///
/// The error type is the caller's own (an `std::io::Error` for a plain spawn,
/// `anyhow::Error` for one that has its own context), so a start that goes through
/// a helper keeps what that helper reports.
///
/// # Errors
///
/// Fails with what `spawn` fails with, or, when the host is being ended, with an
/// error saying so.
pub fn start_child<T, E: From<std::io::Error>>(
    spawn: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let ending = ending();
    if *ending {
        return Err(E::from(std::io::Error::other(
            "the engine host is being ended because its supervisor is gone",
        )));
    }
    let started = spawn();
    drop(ending);
    started
}

/// Leave the process with `code`, unless the watch is ending the host, in which
/// case this never returns and the watch exits the process when it has finished.
///
/// The exit happens while the lock is held, so the watch cannot begin to end the
/// host between the check and the exit.
pub fn exit_process(code: i32) -> ! {
    let ending = ending();
    if *ending {
        drop(ending);
        wait_for_the_watch();
    }
    std::process::exit(code)
}

/// Return at once when the host is not being ended; never return when it is, and
/// leave the exit to the watch.
///
/// For the places where the engine's work is over and the host is about to
/// return from `main`: a return would end the process, and with it the watch,
/// while the watch is still ending what the engine left running.
///
/// A host that is not ending is not stopped from ending later: this only
/// settles what is true now, so an engine that has already finished on its own
/// when the supervisor dies is the case it leaves as it was before the watch
/// existed.
pub fn wait_if_ending() {
    let ending = ending();
    if *ending {
        drop(ending);
        wait_for_the_watch();
    }
}

/// Whether the host's own thread has stopped at [`exit_process`] or
/// [`wait_if_ending`] to leave the rest to the watch, with the signal that says so.
static PARKED: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Say, on `pair`, that the host's own thread has stopped writing.
fn mark_parked(pair: &(Mutex<bool>, Condvar)) {
    *pair.0.lock().unwrap_or_else(PoisonError::into_inner) = true;
    pair.1.notify_all();
}

/// Wait on `pair` until [`mark_parked`] has been called or `timeout` has passed.
/// Returns whether it was called.
#[cfg(any(not(windows), test))]
fn await_parked(pair: &(Mutex<bool>, Condvar), timeout: Duration) -> bool {
    let parked = pair.0.lock().unwrap_or_else(PoisonError::into_inner);
    let (parked, _) = pair
        .1
        .wait_timeout_while(parked, timeout, |parked| !*parked)
        .unwrap_or_else(PoisonError::into_inner);
    *parked
}

/// Block this thread for good. The process ends when the watch exits it. The
/// watch is told first, so it records the loss after this thread's last write.
fn wait_for_the_watch() -> ! {
    mark_parked(&PARKED);
    loop {
        std::thread::park();
    }
}

/// When a lost supervisor is recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossPhase {
    /// The watch has found the supervisor gone and has not ended anything yet. The
    /// caller decides here whether the engine's stop was asked for.
    Detected,
    /// The watch has ended the tree and the host's own thread has stopped writing
    /// (or `PARK_WAIT` has passed). A record made here is the last word: nothing
    /// the engine wrote on the way out comes after it. On Windows, where ending the
    /// tree ends the host too, this is called just before the tree is ended.
    Finished,
}

/// Mark the host as ending, once. `false` when it already was.
fn begin_ending() -> bool {
    let mut ending = ending();
    !std::mem::replace(&mut *ending, true)
}

/// Start the watch when `supervisor` names a supervisor.
///
/// `on_lost` is called with that supervisor's identity when the watch has found it
/// gone, once before anything is ended ([`LossPhase::Detected`]) and once after
/// ([`LossPhase::Finished`]), which is when the caller records the loss.
///
/// Does nothing for `None`. A value that does not parse, or a thread that cannot
/// start, leaves the host running unwatched, as it ran before this existed, and
/// says so on stderr (the service log).
pub fn watch_supervisor(
    supervisor: Option<&str>,
    on_lost: impl Fn(&ProcessIdentity, LossPhase) + Send + 'static,
) {
    let Some(raw) = supervisor else {
        return;
    };
    let Some(supervisor) = parse_supervisor(raw) else {
        let _ = writeln!(
            std::io::stderr(),
            "rocm: ignoring {SUPERVISOR_FLAG}: not a supervisor identity"
        );
        return;
    };
    #[cfg(windows)]
    contain_the_host();
    let started = std::thread::Builder::new()
        .name("supervisor-watch".to_owned())
        .spawn(move || {
            watch_with(
                &supervisor,
                identity_state,
                || std::thread::sleep(POLL_INTERVAL),
                || end_host(&supervisor, on_lost),
            );
        });
    if let Err(error) = started {
        let _ = writeln!(
            std::io::stderr(),
            "rocm: could not start the watch on the supervisor: {error}"
        );
    }
}

/// Look at `supervisor` through `state_of` until [`verdict`] says to end, pausing
/// between looks, and then run `end` once. The first look happens before any
/// pause, so a supervisor that died while the host was starting ends it at once.
fn watch_with(
    supervisor: &ProcessIdentity,
    mut state_of: impl FnMut(&ProcessIdentity) -> IdentityState,
    mut pause: impl FnMut(),
    end: impl FnOnce(),
) {
    while verdict(state_of(supervisor)) == Watch::Keep {
        pause();
    }
    end();
}

/// End this process's tree, then the process.
///
/// The host stops starting children and leaving on its own first
/// ([`begin_ending`]), becomes a subreaper where the platform has one, `on_lost`
/// is told the loss was found (while the engine's own state is still there to be
/// read), and then the tree is ended. On Unix everything under this process goes
/// first and this process after, so the engine is already ended when the host
/// leaves; once the host's own thread has stopped, since what it writes on the way
/// out comes before that, the loss is recorded, and the host exits.
///
/// Windows cannot list a process's descendants (see `process_tree_identities`),
/// and ending the tree there ends this process: the host and everything it started
/// share a job that ends with the host ([`contain_the_host`]), or, where that job
/// could not be made, the shared termination takes the whole tree with `taskkill`,
/// this process included. So the loss is recorded first, with nothing to wait for
/// (an engine ended that way writes no last state), and then the tree is ended.
fn end_host(supervisor: &ProcessIdentity, on_lost: impl Fn(&ProcessIdentity, LossPhase)) -> ! {
    if !start_ending() {
        wait_for_the_watch();
    }
    on_lost(supervisor, LossPhase::Detected);
    #[cfg(not(windows))]
    {
        terminate_everything_under(std::process::id(), TERMINATION_GRACE);
        await_parked(&PARKED, PARK_WAIT);
        on_lost(supervisor, LossPhase::Finished);
    }
    #[cfg(windows)]
    {
        on_lost(supervisor, LossPhase::Finished);
        if windows_end(host_is_contained()) == WindowsEnd::KillTheTree {
            let _ = crate::proc_lifecycle::terminate_recorded_pid_within(
                &ProcessIdentity::capture(std::process::id()),
                Duration::from_secs(2),
            );
        }
    }
    std::process::exit(1)
}

/// The steps that come before the tree is ended: where the platform has subreapers
/// the host becomes one, and it stops starting children and leaving on its own
/// ([`begin_ending`]). `false` when the host was already being ended.
///
/// The subreaper comes first, so there is no moment at which the host is ending
/// and a process whose parent exits would still go to `init`. It is the watch's
/// own step, taken by the one call that ends the host.
fn start_ending() -> bool {
    #[cfg(target_os = "linux")]
    become_subreaper();
    begin_ending()
}

/// Make this process the one that orphaned descendants are handed to, instead of
/// `init`, so a process whose parent exits while the tree is being ended stays
/// under the host for the next read of it. Returns whether the kernel agreed.
///
/// Called when the host begins to end and not before, so it changes nothing about
/// a host that is running normally: no process is adopted for the host to leave
/// unreaped while the engine is up.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)] // libc FFI
fn become_subreaper() -> bool {
    // SAFETY: `PR_SET_CHILD_SUBREAPER` takes one integer argument and changes only
    // how the kernel reparents this process's orphaned descendants.
    unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, libc::c_ulong::from(1_u8)) == 0 }
}

/// What ends a Windows host's tree.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowsEnd {
    /// The host and everything it started are in one job that ends with the host:
    /// leaving is enough.
    LeaveWithTheJob,
    /// There is no job: the tree is ended by PID before the host leaves.
    KillTheTree,
}

/// How a Windows host ends its tree, given whether it is in its own job.
#[cfg(any(windows, test))]
const fn windows_end(contained: bool) -> WindowsEnd {
    if contained {
        WindowsEnd::LeaveWithTheJob
    } else {
        WindowsEnd::KillTheTree
    }
}

/// Whether [`contain_the_host`] put this process in its job.
#[cfg(windows)]
static CONTAINED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
fn host_is_contained() -> bool {
    CONTAINED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Put this process in a job that ends every process in it when the job's last
/// handle closes, and keep that handle for the life of the process.
///
/// A process a member of the job starts is a member too, so the engine and its
/// workers, however deep, are in it from the moment they start. The handle is
/// closed by the system when the host exits, however it exits, and that ends the
/// job: no step of ending the tree can fail and leave a worker behind, which a
/// kill by PID (`taskkill`) can. Where the job cannot be made or joined the host
/// says so on stderr and ends its tree by PID as before.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn contain_the_host() {
    match kill_on_close_job().and_then(|job| {
        // SAFETY: `GetCurrentProcess` returns a pseudo-handle for this process
        // and takes no arguments.
        let this = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcess() };
        assign_to_job(&job, this)?;
        Ok(job)
    }) {
        Ok(job) => {
            // Never closed by this process: the end of the process closes it.
            std::mem::forget(job);
            CONTAINED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        Err(error) => {
            let _ = writeln!(
                std::io::stderr(),
                "rocm: could not put the engine host in a job of its own: {error}"
            );
        }
    }
}

/// A new job whose processes all end when its last handle closes.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn kill_on_close_job() -> std::io::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::{
        CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    // SAFETY: both arguments are null, which makes an unnamed job with default
    // security.
    let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if raw.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `raw` is the handle just created, owned by nothing else.
    let job = unsafe { OwnedHandle::from_raw_handle(raw.cast()) };
    // SAFETY: the structure is plain data for which all zeros is the empty value.
    let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `raw` is a live job handle, and `limits` is a live local of exactly
    // the size passed.
    let set = unsafe {
        SetInformationJobObject(
            raw,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            u32::try_from(std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
                .unwrap_or(u32::MAX),
        )
    };
    if set == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(job)
}

/// Make `process` (a handle with the right to be assigned) a member of `job`.
#[cfg(windows)]
#[allow(unsafe_code)] // Win32 FFI
fn assign_to_job(
    job: &std::os::windows::io::OwnedHandle,
    process: windows_sys::Win32::Foundation::HANDLE,
) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;

    // SAFETY: `job` is a live job handle for the whole call, and `process` is a
    // handle the caller holds open.
    if unsafe { AssignProcessToJobObject(job.as_raw_handle().cast(), process) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// End everything under `root`, `root` itself excepted, in passes: read the tree,
/// end what is in it, and read it again until a read finds the tree empty or
/// [`TERMINATION_PASSES`] reads have been made, so a process started after one
/// read is found by the next.
///
/// Each process is ended forced and verified: it is bound to its start-time in
/// the same read that names its parent, and a read counts only where two of them
/// agree (`process_tree_identities`), so a PID recycled meanwhile is never
/// mistaken for one of them. A read that could not settle (a process under the
/// tree moved between its two looks) or that could not list the root is not an
/// empty tree and is read again. Takes `root` rather than reading its own PID so a
/// test can aim it at a tree of its own; the production call passes this
/// process's. Returns how many times it read the tree.
#[cfg(not(windows))]
fn terminate_everything_under(root: u32, grace: Duration) -> usize {
    use crate::process::{TreeRead, process_tree_identities};

    let root = ProcessIdentity::capture(root);
    // A process that has exited and not been reaped is still listed; it is gone,
    // and counting it would keep every pass from finding nothing.
    let alive_under_root = |members: Vec<ProcessIdentity>| {
        members
            .into_iter()
            .filter(|member| {
                member.pid != root.pid && identity_state(member) != IdentityState::Gone
            })
            .collect::<Vec<_>>()
    };
    end_in_passes(
        TERMINATION_PASSES,
        || match process_tree_identities(&root) {
            TreeRead::Tree(members) => (alive_under_root(members), true),
            TreeRead::Unsettled(members) => (alive_under_root(members), false),
            // The root is this process, which is running: no row for it is a read
            // that failed, not a tree with nothing in it.
            TreeRead::RootGone | TreeRead::RootChanged => (Vec::new(), false),
        },
        |member| {
            let _ = terminate_verified(member, KillScope::Tree, grace, true);
        },
    )
}

/// Read the tree with `read`, which returns the processes it found and whether the
/// read is settled, and end each process in it with `end`, again and again, until
/// a settled read finds nothing or `passes` reads have been made. An unsettled
/// read that finds nothing is not the end: what it could not place is found by the
/// next. Returns how many reads it made.
#[cfg(any(not(windows), test))]
fn end_in_passes(
    passes: usize,
    mut read: impl FnMut() -> (Vec<ProcessIdentity>, bool),
    mut end: impl FnMut(&ProcessIdentity),
) -> usize {
    let mut reads = 0;
    while reads < passes {
        let (members, settled) = read();
        reads += 1;
        if members.is_empty() && settled {
            break;
        }
        for member in &members {
            end(member);
        }
    }
    reads
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At least the passes production makes, which is what the late-process test
    /// needs to reach its third read.
    #[cfg(not(windows))]
    const TERMINATION_PASSES_FOR_TEST: usize = TERMINATION_PASSES;
    #[cfg(windows)]
    const TERMINATION_PASSES_FOR_TEST: usize = 5;

    #[test]
    fn a_supervisor_identity_survives_the_command_line() {
        for identity in [
            ProcessIdentity::new(4242, Some(987_654_321)),
            ProcessIdentity::new(4242, None),
        ] {
            assert_eq!(
                parse_supervisor(&encode_supervisor(&identity)),
                Some(identity)
            );
        }
    }

    #[test]
    fn a_value_that_is_not_a_supervisor_identity_parses_to_nothing() {
        for raw in ["", "0", "0:5", "abc", "12:x", "12:3:4", ":5", "-1", "12:"] {
            assert_eq!(parse_supervisor(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn only_a_supervisor_that_is_gone_ends_the_host() {
        assert_eq!(verdict(IdentityState::Gone), Watch::End);
        assert_eq!(verdict(IdentityState::Recycled), Watch::End);
        assert_eq!(verdict(IdentityState::Matches), Watch::Keep);
        assert_eq!(verdict(IdentityState::Indeterminate), Watch::Keep);
    }

    /// Run [`watch_with`] over `states`, returning how many looks it took, how
    /// many pauses, and how often it ended. A watch that asks for more states
    /// than given would panic here, which is how a missed end shows.
    fn run_watch(states: &[IdentityState]) -> (usize, usize, usize) {
        let supervisor = ProcessIdentity::new(4242, Some(1));
        let mut looks = 0;
        let mut pauses = 0;
        let mut ends = 0;
        watch_with(
            &supervisor,
            |_| {
                let state = states[looks];
                looks += 1;
                state
            },
            || pauses += 1,
            || ends += 1,
        );
        (looks, pauses, ends)
    }

    #[test]
    fn a_supervisor_gone_before_the_first_look_ends_the_host_without_waiting() {
        assert_eq!(run_watch(&[IdentityState::Gone]), (1, 0, 1));
    }

    #[test]
    fn a_supervisor_that_goes_later_ends_the_host_once() {
        assert_eq!(
            run_watch(&[
                IdentityState::Matches,
                IdentityState::Matches,
                IdentityState::Gone,
            ]),
            (3, 2, 1)
        );
    }

    #[test]
    fn a_supervisor_that_cannot_be_inspected_does_not_end_the_host() {
        assert_eq!(
            run_watch(&[
                IdentityState::Indeterminate,
                IdentityState::Indeterminate,
                IdentityState::Recycled,
            ]),
            (3, 2, 1),
            "the host ends at the first state that says the supervisor is gone, not before"
        );
    }

    /// The flag the supervisor writes is the flag `rocm` accepts, and the identity
    /// after it is the one the host parses.
    #[test]
    fn the_flag_has_the_form_the_host_command_takes() {
        assert!(SUPERVISOR_FLAG.starts_with("--"));
        assert!(!SUPERVISOR_FLAG.contains('='));
    }

    /// A host with no supervisor named is not watched and not touched, and one
    /// whose value does not parse is left unwatched too: neither reaches `on_lost`.
    #[test]
    fn a_host_with_no_usable_supervisor_is_not_watched() {
        watch_supervisor(None, |_, _| panic!("no supervisor, so nothing was lost"));
        watch_supervisor(Some("not-a-pid"), |_, _| {
            panic!("an unparseable supervisor is not watched")
        });
    }

    /// Windows ends a host's tree by the job when it has one and by PID when it
    /// does not. The decision runs on every host so the choice is tested where
    /// the job itself cannot be made.
    #[test]
    fn a_contained_windows_host_leaves_with_its_job_and_another_ends_its_tree() {
        assert_eq!(windows_end(true), WindowsEnd::LeaveWithTheJob);
        assert_eq!(windows_end(false), WindowsEnd::KillTheTree);
    }

    /// An error type of a caller's own, for the start gate's refusal to arrive in.
    #[derive(Debug)]
    struct OwnError(String);

    impl From<std::io::Error> for OwnError {
        fn from(error: std::io::Error) -> Self {
            Self(error.to_string())
        }
    }

    /// A child start is refused once the host is ending, and not before; and the
    /// lock a running start holds keeps the watch from beginning to end the host
    /// until the start has finished, which is the guarantee that a child either
    /// exists when the tree is read or never starts.
    ///
    /// The flag is process-wide and never cleared, so this is the only test in
    /// this crate that touches it.
    #[test]
    fn a_child_start_is_refused_once_the_host_is_ending_and_not_before() {
        let before = start_child(|| Ok::<_, std::io::Error>(7));
        assert_eq!(
            before.expect("a host that is not ending starts the child"),
            7
        );
        wait_if_ending(); // a host that is not ending does not wait

        let (inside, release) = std::sync::mpsc::channel::<()>();
        let (started, running) = std::sync::mpsc::channel::<()>();
        let starter = std::thread::spawn(move || {
            start_child(|| {
                started.send(()).expect("announce the running start");
                release.recv().expect("wait to be let go");
                Ok::<_, std::io::Error>(())
            })
        });
        running.recv().expect("the start is running");
        let begun = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ender = {
            let begun = std::sync::Arc::clone(&begun);
            std::thread::spawn(move || {
                let first = begin_ending();
                begun.store(true, std::sync::atomic::Ordering::SeqCst);
                first
            })
        };
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !begun.load(std::sync::atomic::Ordering::SeqCst),
            "the watch began to end the host while a child was still being started"
        );
        inside.send(()).expect("let the start finish");
        starter
            .join()
            .expect("the start thread")
            .expect("the child that was already starting finishes");
        assert!(ender.join().expect("the ending thread"), "it was the first");

        let refused = start_child(|| Ok::<_, std::io::Error>(()));
        let error = refused.expect_err("a host that is ending starts no more children");
        assert!(error.to_string().contains("supervisor is gone"), "{error}");

        // A start that reports its own error type (the Windows `lemond` start, which
        // goes through a helper with its own context) is gated the same way, and what
        // it reports is returned as it is: the refusal arrives in that type too.
        let refused = start_child(|| -> Result<(), OwnError> { panic!("a refused start runs") });
        assert!(
            refused
                .expect_err("a refused start of any error type is refused")
                .0
                .contains("supervisor is gone")
        );
        assert!(!begin_ending(), "ending is begun once");

        // A host that is ending does not leave on its own: the engine's work being
        // over would otherwise end the process, and the watch with it, while the
        // watch is still ending what the engine left. The thread stays parked for
        // the rest of the test process.
        let waiting = std::thread::spawn(wait_if_ending);
        std::thread::sleep(Duration::from_millis(200));
        assert!(
            !waiting.is_finished(),
            "a host that is being ended returned from `wait_if_ending` on its own"
        );
    }

    /// Everything under a process is ended and the process itself is left
    /// running. A shell blocked on `read` has two `sleep` children and spawns
    /// nothing more, so the tree stays what it was when it was taken.
    #[cfg(target_os = "linux")]
    #[test]
    fn terminating_everything_under_a_process_leaves_that_process_running() {
        use std::process::{Command, Stdio};

        let mut host = Command::new("sh")
            .args(["-c", "sleep 60 & sleep 60 & read line"])
            .stdin(Stdio::piped())
            .spawn()
            .expect("spawn the stand-in host");
        let root = ProcessIdentity::capture(host.id());
        let under_host = || match crate::process::process_tree_identities(&root) {
            crate::process::TreeRead::Tree(members)
            | crate::process::TreeRead::Unsettled(members) => members
                .into_iter()
                .filter(|member| member.pid != host.id())
                .collect::<Vec<_>>(),
            other => panic!("the stand-in host is alive, got {other:?}"),
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut children = under_host();
        while children.len() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            children = under_host();
        }
        assert_eq!(children.len(), 2, "the stand-in host's two sleeps");

        let reads = terminate_everything_under(host.id(), Duration::from_secs(2));
        assert!(
            (2..=3).contains(&reads),
            "one read to end the two sleeps and one that finds only what has exited \
             and is not yet reaped, which is not counted; a third where the host \
             reaped one of them between the two looks of the second, which leaves \
             that read unsettled: {reads}"
        );

        for child in &children {
            assert_eq!(identity_state(child), IdentityState::Gone, "{child:?}");
        }
        assert!(
            host.try_wait().expect("poll the host").is_none(),
            "the host itself is left to the caller"
        );
        host.kill().expect("kill the stand-in host");
        host.wait().expect("reap the stand-in host");
    }

    /// The watch records a loss after the host's own thread has stopped writing,
    /// and not before: it waits for that thread to say so, for as long as the bound
    /// allows, and goes on without it when the bound passes.
    #[test]
    fn the_watch_waits_for_the_host_thread_to_stop_before_the_last_record() {
        let pair = std::sync::Arc::new((Mutex::new(false), Condvar::new()));

        let started = std::time::Instant::now();
        assert!(
            !await_parked(&pair, Duration::from_millis(150)),
            "nothing stopped, so the wait runs out"
        );
        assert!(started.elapsed() >= Duration::from_millis(150));

        let signaller = {
            let pair = std::sync::Arc::clone(&pair);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(100));
                mark_parked(&pair);
            })
        };
        let started = std::time::Instant::now();
        assert!(
            await_parked(&pair, Duration::from_secs(30)),
            "the host thread stopped, so the wait ends with that"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the wait ended when the host thread stopped, not when the bound passed"
        );
        signaller.join().expect("the signalling thread");
        assert!(
            await_parked(&pair, Duration::ZERO),
            "once stopped it stays stopped"
        );
    }

    /// The host becomes a subreaper, and a worker whose parent exits while the tree
    /// is being ended is found and ended by a later pass: an engine's launcher that
    /// starts a new worker when it is told to stop, and then exits, leaves it to
    /// whoever adopts it, and a worker that ignores `SIGTERM` has to be killed.
    ///
    /// Run in a child copy of the test binary, because becoming a subreaper is a
    /// property of the whole process: the child is the stand-in host, and the
    /// parent test only reports what it found.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_worker_orphaned_while_the_tree_ends_is_ended_too() {
        use std::process::{Command, Stdio};

        const AS_HOST: &str = "ROCM_SUPERVISOR_WATCH_TEST_AS_HOST";
        const NAME: &str =
            "supervisor_watch::tests::a_worker_orphaned_while_the_tree_ends_is_ended_too";
        if std::env::var_os(AS_HOST).is_none() {
            let output = Command::new(std::env::current_exe().expect("the test binary"))
                .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
                .env(AS_HOST, "1")
                .output()
                .expect("run the stand-in host");
            assert!(
                output.status.success(),
                "the stand-in host found a worker left running:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        // The stand-in host: it takes the same first step the watch does when it begins
        // to end, and then ends everything under it.
        assert!(
            start_ending(),
            "the host was already being ended, and this is the one that begins to"
        );
        let late_pid =
            std::env::temp_dir().join(format!("rocm-late-worker-{}", std::process::id()));
        let _ = std::fs::remove_file(&late_pid);
        // The launcher keeps a worker that ignores SIGTERM, and on SIGTERM starts one
        // more worker and exits, which is what a launcher that is told to stop and
        // spawns during shutdown looks like from outside.
        let script = format!(
            "(trap '' TERM; exec sleep 62) & \
             trap '(sleep 63 & echo $! > {pidfile}); exit 0' TERM; \
             while :; do sleep 0.2; done",
            pidfile = late_pid.display()
        );
        let mut launcher = Command::new("sh")
            .args(["-c", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn the stand-in launcher");
        let me = ProcessIdentity::capture(std::process::id());
        let under_me = || match crate::process::process_tree_identities(&me) {
            crate::process::TreeRead::Tree(members)
            | crate::process::TreeRead::Unsettled(members) => members
                .into_iter()
                .filter(|member| member.pid != me.pid)
                .collect::<Vec<_>>(),
            other => panic!("this process is alive, got {other:?}"),
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut before = under_me();
        while before.len() < 3 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
            before = under_me();
        }
        assert!(
            before.len() >= 3,
            "the launcher, its worker and its loop's sleep: {before:?}"
        );

        terminate_everything_under(std::process::id(), Duration::from_secs(1));

        for member in &before {
            assert_eq!(identity_state(member), IdentityState::Gone, "{member:?}");
        }
        let late: u32 = std::fs::read_to_string(&late_pid)
            .expect("the launcher started its late worker when it was told to stop")
            .trim()
            .parse()
            .expect("a PID");
        let late = ProcessIdentity::capture(late);
        let state = identity_state(&late);
        let _ = std::fs::remove_file(&late_pid);
        let _ = launcher.wait();
        assert_eq!(
            state,
            IdentityState::Gone,
            "the worker the launcher started while it was ending was left running"
        );
    }

    /// A process the host starts while its tree is being ended is found by a
    /// later pass: the first read finds one process, the second a process that was
    /// started after the first read, the third nothing, and both are ended. With a
    /// single read the second would be left running.
    #[test]
    fn a_process_started_while_the_tree_is_being_ended_is_found_by_a_later_pass() {
        let first = ProcessIdentity::new(31, Some(1));
        let late = ProcessIdentity::new(32, Some(2));
        let mut reads =
            vec![(vec![first], true), (vec![late], true), (Vec::new(), true)].into_iter();
        let mut ended = Vec::new();
        let taken = end_in_passes(
            TERMINATION_PASSES_FOR_TEST,
            || reads.next().expect("no more reads than the three planned"),
            |member| ended.push(member.pid),
        );
        assert_eq!(ended, [31, 32]);
        assert_eq!(taken, 3, "it stops at the first read that finds nothing");
    }

    /// A read that found nothing because a process moved between its two looks (a
    /// launcher exited and handed its worker to the host) is not the end: the
    /// worker is in the next read. Stopping at the first empty read would leave it
    /// running.
    #[test]
    fn an_empty_read_that_could_not_settle_is_read_again() {
        let worker = ProcessIdentity::new(51, Some(1));
        let mut reads = vec![
            (Vec::new(), false),
            (vec![worker], true),
            (Vec::new(), true),
        ]
        .into_iter();
        let mut ended = Vec::new();
        let taken = end_in_passes(
            TERMINATION_PASSES_FOR_TEST,
            || reads.next().expect("no more reads than the three planned"),
            |member| ended.push(member.pid),
        );
        assert_eq!(ended, [51], "the worker the unsettled read could not place");
        assert_eq!(taken, 3);
    }

    /// A tree that is never settled is still read a bounded number of times.
    #[test]
    fn a_tree_that_never_settles_is_read_a_bounded_number_of_times() {
        let taken = end_in_passes(4, || (Vec::new(), false), |_| {});
        assert_eq!(taken, 4);
    }

    /// A tree that keeps growing is not read for ever: the passes are bounded.
    #[test]
    fn a_tree_that_never_empties_is_read_a_bounded_number_of_times() {
        let mut reads = 0;
        let taken = end_in_passes(
            4,
            || {
                reads += 1;
                (vec![ProcessIdentity::new(40 + reads, Some(1))], true)
            },
            |_| {},
        );
        assert_eq!(taken, 4);
    }

    /// A job that ends its processes when its handle closes ends a process
    /// assigned to it, which is the part of the Windows containment that does not
    /// depend on the host being the one in the job.
    #[cfg(windows)]
    #[test]
    fn closing_the_job_ends_the_process_in_it() {
        use std::os::windows::io::AsRawHandle;
        use std::process::{Command, Stdio};

        let mut child = Command::new("cmd")
            .args(["/C", "ping -n 60 127.0.0.1 > nul"])
            .stdin(Stdio::null())
            .spawn()
            .expect("spawn a process that outlives the test unless it is ended");
        let job = kill_on_close_job().expect("make the job");
        assign_to_job(&job, child.as_raw_handle().cast()).expect("assign the process");
        assert!(
            child.try_wait().expect("poll").is_none(),
            "the process runs while the job is open"
        );
        drop(job);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while child.try_wait().expect("poll").is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            child.try_wait().expect("poll").is_some(),
            "closing the job ends the process in it"
        );
    }
}
