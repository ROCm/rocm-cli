// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! What the CLI can tell about the background automation helper (`rocm daemon`):
//! whether it is running, and the note shown to the user about it after a
//! service stop or when planning an uninstall.
//!
//! Spawning the helper (`ensure_background_helper_running` and its autostart lock)
//! is owned by `service_launch/helper_autostart.rs`. This module imports nothing
//! from the service modules, so the note can be read without importing the module
//! that spawns services.

use rocm_core::{AppPaths, AutomationRuntimeState};

/// The "should we spawn?" decision for [`ensure_background_helper_running`],
/// factored out so it is testable hermetically (no spawn side effect). Returns
/// `true` when the file-based runtime state says the daemon is `running` AND its
/// recorded `daemon_pid` is a live process — i.e. a second spawn must be guarded.
/// A missing state file, `running=false`, a dead/zero pid, or an unreadable or
/// corrupt (e.g. torn) state file all return `false`: a read/parse failure here
/// must not turn an already-successful `rocm serve` launch into a returned
/// `Err`, the same way an unreadable config already counts as "no watcher
/// enabled" in [`background_helper_note`].
pub(crate) fn background_helper_already_running(paths: &AppPaths) -> bool {
    AutomationRuntimeState::load(paths)
        .unwrap_or(None)
        .is_some_and(|state| state.running && rocm_core::process_is_running(state.daemon_pid))
}

/// What the user should be told about the background automation helper
/// (`rocm daemon`) after stopping a service or when planning an uninstall.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HelperNote {
    /// The sentence to print.
    pub(crate) text: String,
    /// The helper is running right now.
    pub(crate) running: bool,
    /// An automation watcher is enabled, so the helper stays up on its own.
    pub(crate) outlives: bool,
}

/// The note for one combination of the two facts the helper itself acts on:
/// whether a watcher is enabled
/// ([`rocm_core::RocmCliConfig::automation_daemon_enabled`] gates both the spawn
/// and the helper's exit) and whether it is running. `None` for neither.
fn helper_note_for(enabled: &[&str], running: bool) -> Option<HelperNote> {
    let text = match (enabled.is_empty(), running) {
        (true, false) => return None,
        (true, true) => "the background automation helper (`rocm daemon`) is still running; no automation is enabled, so it exits on its own within a few seconds".to_owned(),
        (false, true) => {
            let disable = enabled
                .iter()
                .map(|id| format!("`rocm automations disable {id}`"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "the background automation helper (`rocm daemon`) keeps running while an automation is enabled ({}); to stop it, run {disable}, after which it exits on its own within a few seconds",
                enabled.join(", ")
            )
        }
        (false, false) => format!(
            "an automation is enabled ({}) but the background automation helper (`rocm daemon`) is not running; `rocm serve` or `rocm automations enable` starts it",
            enabled.join(", ")
        ),
    };
    Some(HelperNote {
        text,
        running,
        outlives: !enabled.is_empty() && running,
    })
}

/// [`helper_note_for`] over the facts on disk. An unreadable config counts as
/// "no watcher enabled".
pub(crate) fn background_helper_note(paths: &AppPaths) -> Option<HelperNote> {
    let config = rocm_core::RocmCliConfig::load(paths).unwrap_or_default();
    let enabled: Vec<&str> = config
        .automations
        .watchers
        .iter()
        .filter(|(_, watcher)| watcher.enabled)
        .map(|(id, _)| id.as_str())
        .collect();
    let running = background_helper_already_running(paths);
    helper_note_for(&enabled, running)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::test_support::{runtime_state, set_helper_facts};
    use crate::tests::test_paths;

    #[test]
    fn background_helper_already_running_true_for_live_pid() {
        // Phase-10 daemon no-double-spawn: a runtime-state.json with running=true
        // and a LIVE daemon_pid (this very test process) means the helper is
        // already up — the "should spawn?" decision must say NO (true ⇒ skip).
        // Hermetic + offline: no spawn, just the file-based liveness check.
        let (root, paths) = test_paths("helper-live-pid");
        runtime_state(true, std::process::id())
            .write(&paths)
            .expect("write runtime state");
        assert!(
            background_helper_already_running(&paths),
            "live recorded pid + running=true ⇒ do not spawn a second daemon"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn background_helper_already_running_false_for_dead_or_missing() {
        // The inverse guard cases — each must report NOT running (false ⇒ spawn):
        // (1) no state file at all, (2) running=true but a dead/zero pid,
        // (3) a live pid but running=false. None must spawn from this decision.
        let (root, paths) = test_paths("helper-dead-or-missing");
        // (1) No state file yet.
        assert!(
            !background_helper_already_running(&paths),
            "no runtime state ⇒ not running"
        );
        // (2) running=true but pid 0 is never a live process.
        runtime_state(true, 0).write(&paths).expect("write state");
        assert!(
            !background_helper_already_running(&paths),
            "running=true + dead pid ⇒ not running (spawn)"
        );
        // (3) live pid but running flag is false.
        runtime_state(false, std::process::id())
            .write(&paths)
            .expect("write state");
        assert!(
            !background_helper_already_running(&paths),
            "running=false ⇒ not running even with a live pid"
        );
        let _ = fs::remove_dir_all(&root);
    }

    /// ROCMAI-1650: a torn or otherwise corrupt runtime-state file must not
    /// turn an already-successful `rocm serve` launch into a returned `Err` —
    /// [`AutomationRuntimeState::load`]'s read/parse error is swallowed here
    /// the same way an unreadable config is swallowed by
    /// [`background_helper_note`], and the decision falls back to "not
    /// running" (safe to spawn) rather than propagating the error.
    #[test]
    fn background_helper_already_running_false_for_corrupt_state_file() {
        let (root, paths) = test_paths("helper-corrupt-state");
        paths.ensure().expect("create app dirs");
        fs::write(paths.automation_state_path(), b"{not valid json")
            .expect("seed a torn/corrupt state file");

        assert!(
            !background_helper_already_running(&paths),
            "a corrupt runtime-state file must read as \"not running\", not an error"
        );
        let _ = fs::remove_dir_all(&root);
    }

    /// ROCMAI-1650: an *unreadable* state file (as opposed to a corrupt one)
    /// must swallow the same way — [`AutomationRuntimeState::load`]'s `fs::read`
    /// I/O-error branch, not just its `serde_json` parse-error branch. Strips
    /// read permission on the state file itself, mirroring the read-only
    /// *directory* technique already used by `automation.rs`'s write-side test.
    ///
    /// Unix only and skipped as root, where a read-only mode is not enforced
    /// and the read would simply succeed.
    #[cfg(unix)]
    #[test]
    fn background_helper_already_running_false_for_unreadable_state_file() {
        use std::os::unix::fs::PermissionsExt;

        if rocm_core::openmpi::running_as_root() {
            return;
        }

        let (root, paths) = test_paths("helper-unreadable-state");
        paths.ensure().expect("create app dirs");
        let state_path = paths.automation_state_path();
        fs::write(&state_path, b"{\"running\":true}").expect("seed a state file");
        fs::set_permissions(&state_path, std::fs::Permissions::from_mode(0o000))
            .expect("strip read permission");

        let result = background_helper_already_running(&paths);

        // Restore read access so the temp directory can be cleaned up.
        fs::set_permissions(&state_path, std::fs::Permissions::from_mode(0o644))
            .expect("restore permissions for cleanup");
        let _ = fs::remove_dir_all(&root);

        assert!(
            !result,
            "an unreadable runtime-state file must read as \"not running\", not an error"
        );
    }

    /// ROCMAI-827: the helper note is derived from both facts, so it cannot
    /// disagree with the state it describes. Each combination: the exact wording,
    /// and the running/outlives flags the uninstall plan acts on.
    #[test]
    fn helper_note_follows_watcher_enabled_and_helper_running() {
        let (root, paths) = test_paths("helper-note-combos");
        paths.ensure().expect("create app dirs");

        set_helper_facts(&paths, false, false);
        let neither = background_helper_note(&paths);
        set_helper_facts(&paths, false, true);
        let idle_running = background_helper_note(&paths).expect("note");
        set_helper_facts(&paths, true, false);
        let enabled_dead = background_helper_note(&paths).expect("note");
        set_helper_facts(&paths, true, true);
        let enabled_running = background_helper_note(&paths).expect("note");
        let _ = fs::remove_dir_all(&root);

        assert_eq!(neither, None);
        assert_eq!(
            idle_running.text,
            "the background automation helper (`rocm daemon`) is still running; no automation is enabled, so it exits on its own within a few seconds"
        );
        assert!(idle_running.running && !idle_running.outlives);
        assert_eq!(
            enabled_dead.text,
            "an automation is enabled (server-recover) but the background automation helper (`rocm daemon`) is not running; `rocm serve` or `rocm automations enable` starts it"
        );
        assert!(!enabled_dead.running && !enabled_dead.outlives);
        assert_eq!(
            enabled_running.text,
            "the background automation helper (`rocm daemon`) keeps running while an automation is enabled (server-recover); to stop it, run `rocm automations disable server-recover`, after which it exits on its own within a few seconds"
        );
        assert!(enabled_running.running && enabled_running.outlives);
    }

    /// The command the note names must exist and accept exactly those arguments,
    /// and its effect (the helper exiting once the last watcher is off) is
    /// `automations-11` in `features/automations.feature` plus the rocmd
    /// `automation_loop_` tests.
    #[test]
    fn the_command_named_by_the_helper_note_parses() {
        use clap::Parser as _;

        let (root, paths) = test_paths("helper-note-command");
        paths.ensure().expect("create app dirs");
        set_helper_facts(&paths, true, true);
        let note = background_helper_note(&paths).expect("a note");
        let _ = fs::remove_dir_all(&root);

        let command = note
            .text
            .split('`')
            .find(|part| part.starts_with("rocm automations disable"))
            .expect("the note names the disable command");
        let argv: Vec<&str> = command.split_whitespace().collect();
        assert!(crate::Cli::try_parse_from(argv).is_ok(), "{command}");
    }
}
