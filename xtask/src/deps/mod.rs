// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask deps`: lock and check the third-party runtimes rocm-cli
//! installs. Binaries are pinned in `runtimes/mise.toml` and locked by mise;
//! the Python stacks are pinned in `runtimes/profiles.toml` and locked here,
//! per OS, with uv. See docs/runtime-dependencies.md.

mod check;
mod diff;
mod lock;
pub(crate) mod mise_lock;
/// The generator `crates/rocm-deps/build.rs` runs, compiled in so `deps check`
/// applies the build's own rules to the lock instead of a second copy of them.
#[path = "../../../crates/rocm-deps/src/pins_gen.rs"]
mod pins_gen;
mod profiles;
mod pylock;
mod verify;

use anyhow::Result;
use clap::Subcommand;

/// The command that re-locks every runtime, run from the repository root; mise
/// only finds the tasks with `--cd runtimes`. The `runtime-locks` CI job runs
/// exactly this, which is what shows it clears a missing or stale lock.
pub(crate) const LOCK_COMMAND: &str = "runtimes/bin/mise run --cd runtimes lock";

#[derive(Subcommand)]
pub(crate) enum DepsCommand {
    /// Compile each Python runtime profile into its per-OS lock with the uv
    /// pinned in `runtimes/mise.toml`. Each lock records the `exclude-newer`
    /// cutoff it was resolved at; without `--upgrade` a re-lock resolves at
    /// that same cutoff, so it reproduces the lock unless an input changed or
    /// AMD published a new build of an AMD-only package, which no cutoff
    /// holds back (AMD's indexes publish no upload times).
    Lock {
        /// Lock only this profile.
        #[arg(long)]
        profile: Option<String>,
        /// Resolve at a new cutoff, the cooldown before now, so packages move
        /// to the newest releases their requirements allow.
        #[arg(long)]
        upgrade: bool,
        /// How many days before now a new cutoff is set (with `--upgrade`, for
        /// a lock that does not exist yet, or for one whose recorded cutoff is
        /// missing or invalid). Defaults to 0. AMD's indexes publish no upload
        /// times, so the AMD-only packages named in the profile policy are
        /// exempt from every cutoff; everything else, including what those
        /// indexes mirror from PyPI, is held back. A value that reaches before
        /// year 0 is refused before anything runs, even when no new cutoff
        /// would be set.
        #[arg(long)]
        cooldown_days: Option<u32>,
    },
    /// Verify, offline, that every runtime lock is complete and consistent.
    Check,
    /// Download every binary `runtimes/mise.lock` records and check its
    /// SHA-256 against the lock (network).
    VerifyDownloads,
    /// Print a Markdown table of versions changed since a git revision.
    Diff {
        /// Revision to compare against.
        #[arg(long, default_value = "HEAD")]
        base: String,
    },
}

pub(crate) fn run(command: DepsCommand) -> Result<()> {
    match command {
        DepsCommand::Lock {
            profile,
            upgrade,
            cooldown_days,
        } => lock::run(&lock::LockOptions {
            profile,
            upgrade,
            cooldown_days,
        }),
        DepsCommand::Check => check::run(),
        DepsCommand::Diff { base } => diff::run(&base),
        DepsCommand::VerifyDownloads => verify::run(),
    }
}

#[cfg(test)]
mod tests {
    use super::LOCK_COMMAND;
    use super::mise_lock::{MISE_CONFIG, MiseConfig};

    /// The `runtime-locks` job tells people to run the command `deps check`
    /// advises. The workflow cannot read the constant. (That the job itself
    /// runs it is pinned by `workflow_contract`.)
    #[test]
    fn the_runtime_locks_job_advises_the_lock_command() {
        let root = crate::paths::workspace_root().unwrap();
        let ci = std::fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap();
        assert!(ci.contains(&format!("or run '{LOCK_COMMAND}'.")));
    }

    /// Each binary pin has one automation that moves it. The `update` task
    /// moves every tool but Lemonade, whose bump also re-reads the host needs
    /// (`cargo xtask bump-pins`); a tool added to `mise.toml` and named by
    /// neither would fall behind with nothing reporting it.
    #[test]
    fn the_update_task_moves_every_tool_but_lemonade() {
        let root = crate::paths::workspace_root().unwrap();
        let text = std::fs::read_to_string(root.join(MISE_CONFIG)).unwrap();
        let upgrade = text
            .lines()
            .find_map(|line| line.trim().split_once(" upgrade --bump"))
            .expect("the update task runs `mise upgrade --bump`")
            .1;
        let mut moved: Vec<&str> = upgrade
            .trim_end_matches(['"', ','])
            .split_whitespace()
            .collect();
        moved.sort_unstable();
        let lemonade = format!("github:{}", rocm_deps::LEMONADE_GITHUB_REPO);
        let mut declared = MiseConfig::parse(&text).unwrap().tools;
        assert!(declared.contains(&lemonade), "{declared:?}");
        declared.retain(|tool| *tool != lemonade);
        declared.sort();
        assert_eq!(moved, declared);
    }

    /// Both bootstrap launchers start the same mise, and the Windows CI step
    /// that runs `mise.cmd` expects that version. Bumping mise means
    /// regenerating both launchers (MANIFEST.md) and this step together.
    #[test]
    fn the_launchers_pin_the_same_mise() {
        let root = crate::paths::workspace_root().unwrap();
        let read = |path: &str| std::fs::read_to_string(root.join(path)).unwrap();
        let between = |text: &str, start: &str, end: &str| -> String {
            let from = text.find(start).unwrap_or_else(|| panic!("no {start:?}")) + start.len();
            text[from..from + text[from..].find(end).unwrap()].to_owned()
        };
        let windows = between(
            &read("runtimes/bin/mise.cmd"),
            "set \"pinned_version=",
            "\"",
        );
        let posix = between(&read("runtimes/bin/mise"), "${MISE_VERSION:-", "}");
        assert_eq!(
            windows, posix,
            "the two launchers pin different mise versions"
        );
        // The POSIX launcher's embedded checksums apply only while its
        // `current_version` is the default; otherwise it falls back to fetching
        // SHASUMS256.txt.
        let posix_text = read("runtimes/bin/mise");
        let current: Vec<&str> = posix_text
            .lines()
            .filter_map(|l| l.trim().strip_prefix("current_version=\"v"))
            .collect();
        assert!(
            !current.is_empty(),
            "the POSIX launcher embeds a current_version"
        );
        for version in current {
            assert_eq!(
                version,
                format!("{posix}\""),
                "current_version drifted from the default"
            );
        }
        assert!(
            read("MANIFEST.md").contains(&format!("install-script --version {windows} ")),
            "MANIFEST.md must record the command for mise {windows}"
        );
        // A whole line, `|| exit /b 1` included: without it a version
        // mismatch would print and still pass the step.
        let check = format!(
            "findstr /b /c:\"{windows} \" \"%RUNNER_TEMP%\\mise-version.txt\" || exit /b 1"
        );
        assert!(
            read(".github/workflows/ci.yml")
                .lines()
                .any(|line| line.trim() == check),
            "the Windows CI step must fail unless mise reports {windows}: `{check}`"
        );
    }

    /// One cooldown for every dependency: the binaries' `minimum_release_age`
    /// and both mise tasks' `--cooldown-days` equal what Dependabot waits
    /// before proposing a Cargo, Actions or pre-commit update.
    #[test]
    fn the_runtime_cooldown_matches_dependabots() {
        let root = crate::paths::workspace_root().unwrap();
        let read = |path: &str| std::fs::read_to_string(root.join(path)).unwrap();
        let dependabot: Vec<String> = read(".github/dependabot.yml")
            .lines()
            .filter_map(|l| {
                l.trim()
                    .strip_prefix("default-days:")
                    .map(|d| d.trim().to_owned())
            })
            .collect();
        assert!(!dependabot.is_empty(), "dependabot.yml sets a cooldown");
        let days = &dependabot[0];
        assert!(dependabot.iter().all(|d| d == days), "{dependabot:?}");
        let mise = read("runtimes/mise.toml");
        assert!(
            mise.lines()
                .any(|l| l.trim() == format!("minimum_release_age = \"{days}d\"")),
            "runtimes/mise.toml must wait {days} days, as Dependabot does"
        );
        let flag = format!("--cooldown-days {days}\"");
        assert_eq!(
            mise.matches(&flag).count(),
            2,
            "both `lock` and `update` must pass `--cooldown-days {days}`"
        );
    }
}
