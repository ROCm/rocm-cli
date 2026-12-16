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
//! identity ([`SUPERVISOR_ENV`]) and the host polls it. When the supervisor is
//! gone the host ends its own process tree and exits.
//!
//! Only a supervised host is told, so an engine launched by `rocm serve`
//! directly, which has no supervisor and is meant to outlive the command that
//! started it, is not touched.

use crate::proc_lifecycle::{IdentityState, ProcessIdentity, identity_state};
#[cfg(not(windows))]
use crate::proc_lifecycle::{KillScope, terminate_verified};
use std::io::Write;
use std::time::Duration;

/// The environment variable the supervisor sets on its engine host, holding the
/// supervisor's identity as [`encode_supervisor`] writes it.
pub const SUPERVISOR_ENV: &str = "ROCM_ENGINE_SUPERVISOR";

/// How often the host looks at its supervisor.
const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// How long each process the host ends gets to exit after `SIGTERM` before it is
/// killed, and then how long the host waits for that.
const TERMINATION_GRACE: Duration = Duration::from_secs(2);

/// What the host does about its supervisor's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Watch {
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
pub const fn verdict(state: IdentityState) -> Watch {
    match state {
        IdentityState::Gone | IdentityState::Recycled => Watch::End,
        IdentityState::Matches | IdentityState::Indeterminate => Watch::Keep,
    }
}

/// `identity` as the value of [`SUPERVISOR_ENV`]: `pid:start_ticks`, or just the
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

/// Start the watch when [`SUPERVISOR_ENV`] names a supervisor.
///
/// Does nothing otherwise. A value that does not parse, or a thread that cannot
/// start, leaves the host running unwatched, as it ran before this existed, and
/// says so on stderr (the service log).
pub fn watch_supervisor_from_env() {
    let Some(raw) = std::env::var_os(SUPERVISOR_ENV) else {
        return;
    };
    let Some(supervisor) = raw.to_str().and_then(parse_supervisor) else {
        let _ = writeln!(
            std::io::stderr(),
            "rocm: ignoring {SUPERVISOR_ENV}: not a supervisor identity"
        );
        return;
    };
    let started = std::thread::Builder::new()
        .name("supervisor-watch".to_owned())
        .spawn(move || {
            watch_with(
                &supervisor,
                identity_state,
                || std::thread::sleep(POLL_INTERVAL),
                || end_host(),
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
/// On Unix everything under this process goes first and this process after, so
/// the engine is already ending when the host leaves. Windows cannot list a
/// process's descendants (see `process_tree_pids`), so there the shared
/// termination, which takes the whole tree with `taskkill`, runs on this process
/// and takes it down too.
fn end_host() -> ! {
    #[cfg(not(windows))]
    terminate_descendants_of(std::process::id(), TERMINATION_GRACE);
    #[cfg(windows)]
    {
        let _ = crate::proc_lifecycle::terminate_recorded_pid_within(
            &ProcessIdentity::capture(std::process::id()),
            TERMINATION_GRACE,
        );
    }
    std::process::exit(1)
}

/// Terminate every process under `root`, `root` itself excepted, forced and
/// verified: each is bound to its start-time before any is signalled, so a PID
/// recycled meanwhile is never mistaken for one of them.
///
/// Takes `root` rather than reading its own PID so a test can aim it at a tree
/// of its own; the production call passes this process's.
#[cfg(not(windows))]
fn terminate_descendants_of(root: u32, grace: Duration) {
    let members: Vec<ProcessIdentity> = crate::process::process_tree_pids(root)
        .into_iter()
        .filter(|pid| *pid != root)
        .map(ProcessIdentity::capture)
        .collect();
    for member in &members {
        let _ = terminate_verified(member, KillScope::Tree, grace, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_supervisor_identity_survives_the_environment() {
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

    /// Everything under a process is ended and the process itself is left
    /// running. A shell blocked on `read` has two `sleep` children and spawns
    /// nothing more, so the tree stays what it was when it was taken.
    #[cfg(target_os = "linux")]
    #[test]
    fn terminating_the_descendants_of_a_process_leaves_that_process_running() {
        use std::process::{Command, Stdio};

        let mut host = Command::new("sh")
            .args(["-c", "sleep 60 & sleep 60 & read line"])
            .stdin(Stdio::piped())
            .spawn()
            .expect("spawn the stand-in host");
        let under_host = || {
            crate::process::process_tree_pids(host.id())
                .into_iter()
                .filter(|pid| *pid != host.id())
                .map(ProcessIdentity::capture)
                .collect::<Vec<_>>()
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut children = under_host();
        while children.len() < 2 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            children = under_host();
        }
        assert_eq!(children.len(), 2, "the stand-in host's two sleeps");

        terminate_descendants_of(host.id(), Duration::from_secs(2));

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
}
