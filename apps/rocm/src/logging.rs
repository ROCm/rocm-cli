// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Client-side (CLI/TUI process) structured logging.
//!
//! Wires a file-only, non-blocking `tracing` subscriber so the `info!` /
//! `warn!` / `debug!` calls made in the process land in a real log file. CRITICAL:
//! the writer must never touch stdout/stderr — the TUI owns the raw-mode terminal,
//! and a stray write there would corrupt the display.

use std::path::{Component, Path, PathBuf};

use rocm_core::AppPaths;
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::EnvFilter;

use crate::cli::Command;

/// File name prefix for the daily-rotated client log
/// (`~/.rocm/logs/rocm-cli.log.<date>`), sibling to the daemon's
/// `rocmdashd.log` under the same canonical `AppPaths` root.
const LOG_FILE_PREFIX: &str = "rocm-cli.log";

/// Total number of daily log files retained on disk, INCLUDING today's
/// actively-written file; older ones are pruned on startup so a long-lived
/// install never grows the logs directory unbounded. Pruning runs *after* the
/// appender opens today's file (see [`init`]), so this is the true on-disk
/// bound — a week of history.
const MAX_RETAINED_LOGS: usize = 7;

/// Default filter applied when `RUST_LOG` is unset: `info` for our own
/// crates (loud enough to trace a hung chat request), `warn` for everything
/// else (dependency noise stays out of the file).
const DEFAULT_FILTER: &str = "warn,rocm=info,rocm_dash_tui=info,rocm_dash_daemon=info";

/// Whether this invocation opens the client log file at all.
///
/// `rocm uninstall` does not: it inspects and deletes the folders the logger
/// would create, so starting the logger first made a dry run list a `logs`
/// folder it had just made. The decision is made on the parsed command, so a
/// flag in front of the command does not change it. An invocation that did not
/// parse (`command` is `None`: `--help`, `--version`, a usage error, a
/// plain-language request) has no command to read. It logs as it always did,
/// except that `rocm uninstall --help` and a mistyped `rocm uninstall` flag keep
/// skipping the log file, which the first raw argument still tells; a flag
/// ahead of the command would only make those two start the logger. An uninstall
/// reached from `rocm chat` or a freeform request runs under a logger that was
/// already started.
pub fn is_enabled_for(command: Option<&Command>, raw_args: &[String]) -> bool {
    match command {
        Some(command) => !matches!(command, Command::Uninstall { .. }),
        None => raw_args.first().is_none_or(|arg| arg != "uninstall"),
    }
}

/// Initialize the process-wide `tracing` subscriber, writing to a daily-
/// rotated file under `paths.client_log_dir()`.
///
/// Returns the [`WorkerGuard`] the caller must keep alive for the process
/// lifetime — dropping it flushes and stops the non-blocking writer, so
/// letting it fall out of scope early silently truncates the log. Returns
/// `None` if the log directory couldn't be created or a global subscriber is
/// already installed (e.g. a second call in the same process); either case
/// degrades to no logging rather than a startup failure.
pub fn init(paths: &AppPaths) -> Option<WorkerGuard> {
    // Validate the resolved directory before any filesystem write: the base
    // path is derived from `$HOME` / `$ROCM_CLI_DATA_DIR` / config, so it must
    // be confirmed to live inside the `AppPaths` root and be free of `..`
    // traversal before it is handed to the appender or the pruner.
    let log_dir = validated_log_dir(paths)?;

    // Construct the appender first: `rolling::daily` opens today's file eagerly
    // at construction time. Prune AFTER that so today's active file is counted
    // in the retention window — otherwise the effective on-disk bound would be
    // MAX_RETAINED_LOGS + 1 (the pruned set plus the freshly-opened file).
    let file_appender = tracing_appender::rolling::daily(&log_dir, LOG_FILE_PREFIX);
    prune_old_logs(&log_dir);
    let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);

    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_FILTER));

    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(non_blocking)
        .with_ansi(false)
        .with_target(true)
        .finish();

    tracing::subscriber::set_global_default(subscriber)
        .ok()
        .map(|()| guard)
}

/// Resolve, create, and validate the client log directory, breaking the
/// data-flow taint from `$HOME` / `$ROCM_CLI_DATA_DIR` / config into every
/// filesystem operation below.
///
/// The directory is always `<data_dir>/logs`. We create it, then canonicalize
/// both it and the `AppPaths` data-dir root and require the canonical log dir
/// to stay nested under the canonical root — so a symlink or `..` in the
/// resolved environment cannot redirect log writes outside `~/.rocm`. Returns
/// the validated, canonicalized directory (all subsequent fs ops run on this
/// value, not the raw env-derived path), or `None` — in which case [`init`]
/// degrades to no logging rather than writing to an unexpected location.
fn validated_log_dir(paths: &AppPaths) -> Option<PathBuf> {
    let root = paths.data_dir.as_path();
    let log_dir = paths.client_log_dir();
    // Logging is usually what first brings the data folder into being, so it
    // is created here as ROCm CLI's own (marked), and only if this call is
    // what creates it.
    rocm_core::create_marked_root(root).ok()?;
    std::fs::create_dir_all(&log_dir).ok()?;

    let canonical_root = std::fs::canonicalize(root).ok()?;
    let canonical_log_dir = std::fs::canonicalize(&log_dir).ok()?;

    // Reject any parent-dir traversal and require containment under the root.
    // Both conditions are belt-and-suspenders after canonicalization (which
    // already resolves `..` and symlinks) and act as the sanitizing barrier
    // for the tainted base path.
    let has_traversal = canonical_log_dir
        .components()
        .any(|c| matches!(c, Component::ParentDir));
    if has_traversal || !canonical_log_dir.starts_with(&canonical_root) {
        return None;
    }

    Some(canonical_log_dir)
}

/// Remove rotated log files beyond [`MAX_RETAINED_LOGS`], keeping the logs
/// directory bounded for long-lived installs. Best-effort: any I/O error
/// just leaves the file in place for a future run to retry.
///
/// `log_dir` must already have passed [`validated_log_dir`]; the caller only
/// ever passes that validated, canonicalized path.
fn prune_old_logs(log_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(log_dir) else {
        return;
    };
    let mut candidates: Vec<_> = entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(LOG_FILE_PREFIX) && name != LOG_FILE_PREFIX)
        })
        .collect();
    if candidates.len() <= MAX_RETAINED_LOGS {
        return;
    }
    // Daily rotation suffixes sort lexicographically by date, so the oldest
    // files are simply the front of the sorted list.
    candidates.sort_by_key(std::fs::DirEntry::file_name);
    let excess = candidates.len() - MAX_RETAINED_LOGS;
    for entry in candidates.into_iter().take(excess) {
        let _ = std::fs::remove_file(entry.path());
    }
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use super::*;
    use crate::cli::Cli;

    fn temp_paths(name: &str) -> (PathBuf, AppPaths) {
        // Use the OS temp dir (not the repo tree) so tests never litter the
        // working copy. Canonicalize the base first so the fixture paths are
        // derived from a resolved, symlink-free root (matches production's
        // `validated_log_dir` barrier and keeps assertions stable where
        // `$TMPDIR` is itself a symlink). Use `expect` rather than falling back
        // to the raw `temp_dir()` so the env-derived path is never used
        // un-canonicalized. Name-scoped with a per-process unique suffix so
        // parallel test threads and repeated runs never share a root.
        let base = std::fs::canonicalize(std::env::temp_dir())
            .expect("OS temp dir must exist and canonicalize");
        let root = base.join(format!(
            "rocm-cli-logging-test-{name}-{}",
            crate::test_support::unique_suffix()
        ));
        let _ = std::fs::remove_dir_all(&root);
        (
            root.clone(),
            AppPaths {
                config_dir: root.join("config"),
                data_dir: root.join("data"),
                cache_dir: root.join("cache"),
            },
        )
    }

    /// What the logger gate decides for `rocm <args>`: the command the
    /// arguments parse to, or none when they parse to no command.
    fn gate(args: &[&str]) -> bool {
        let cli = Cli::try_parse_from(std::iter::once("rocm").chain(args.iter().copied())).ok();
        let raw_args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
        is_enabled_for(cli.as_ref().and_then(|cli| cli.command.as_ref()), &raw_args)
    }

    #[test]
    fn uninstall_is_the_only_command_that_skips_the_log_file() {
        // The scenario `uninstall-06` proves the behavior (a dry run creates and
        // lists nothing); this pins which invocations that applies to.
        assert!(!gate(&["uninstall"]));
        assert!(!gate(&["uninstall", "--dry-run"]));
        assert!(!gate(&["uninstall", "--yes", "--keep-binaries"]));
        assert!(gate(&[]));
        assert!(gate(&["examine"]));
        // `runtimes uninstall` removes one runtime, not the folders the logger
        // writes to.
        assert!(gate(&["runtimes", "uninstall", "x"]));
        // An invocation that parses to no command logs as it always did: help,
        // version, a usage error, a longer or shortened word, a plain-language
        // request.
        assert!(gate(&["--help"]));
        assert!(gate(&["--version"]));
        assert!(gate(&["uninstall-all"]));
        assert!(gate(&["uninstal"]));
        assert!(gate(&["is rocm installed?"]));
        // The two uninstall invocations that end in clap's own output, `--help`
        // and a mistyped flag, parse to no command but still skip the log file,
        // as they did when the gate read the first argument.
        assert!(!gate(&["uninstall", "--help"]));
        assert!(!gate(&[
            "uninstall",
            "--keep-data",
            "--keep-cache",
            "--forc"
        ]));
        // Every other top-level command that parses on its own logs.
        let mut others = 0;
        for sub in Cli::command().get_subcommands() {
            let name = sub.get_name();
            if name != "uninstall" && Cli::try_parse_from(["rocm", name]).is_ok() {
                assert!(gate(&[name]), "`rocm {name}` should open the log file");
                others += 1;
            }
        }
        assert!(others > 0, "no top-level command parsed on its own");
    }

    /// Logging usually creates the data folder first; when it does, the
    /// folder is marked as ROCm CLI's own. A data folder that was already
    /// there is not marked.
    #[test]
    fn the_data_folder_logging_creates_is_marked_and_an_existing_one_is_not() {
        let (root, fresh) = temp_paths("marks-data-root");
        validated_log_dir(&fresh).expect("log dir");
        let fresh_marked = fresh
            .data_dir
            .join(rocm_core::ROCM_CLI_ROOT_MARKER)
            .is_file();

        let (other_root, existing) = temp_paths("keeps-existing-data-root");
        std::fs::create_dir_all(&existing.data_dir).unwrap();
        validated_log_dir(&existing).expect("log dir");
        let existing_marked = existing
            .data_dir
            .join(rocm_core::ROCM_CLI_ROOT_MARKER)
            .exists();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&other_root);
        assert!(
            fresh_marked,
            "the data folder logging created is not marked"
        );
        assert!(!existing_marked, "an existing data folder was marked");
    }

    #[test]
    fn temp_paths_gives_each_call_its_own_root_even_for_one_label() {
        crate::test_support::assert_each_call_gets_its_own_root(|| temp_paths("same-label").0);
    }

    #[test]
    fn init_creates_log_dir_and_a_log_file() {
        let (root, paths) = temp_paths("init-creates-dir");
        // A global `tracing` subscriber can only be installed once per test
        // binary process, so whether THIS call wins the race is
        // nondeterministic under `cargo test`'s default parallel threads.
        // The rolling file appender opens its current-period file eagerly at
        // construction time, before the (possibly-losing) subscriber install
        // is attempted, so the directory/file assertions below hold either
        // way — only the `Some`/`None` guard outcome depends on the race.
        let guard = init(&paths);
        if guard.is_some() {
            tracing::info!("hello from the test subscriber");
        }
        // Drop the guard to flush the non-blocking writer before inspecting
        // the directory contents.
        drop(guard);

        let log_dir = paths.client_log_dir();
        assert!(log_dir.is_dir());
        let has_log_file = std::fs::read_dir(&log_dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(LOG_FILE_PREFIX))
            });
        assert!(
            has_log_file,
            "expected a rocm-cli.log.* file in {log_dir:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn init_is_idempotent_when_a_global_subscriber_already_exists() {
        let (root, paths) = temp_paths("init-idempotent");
        // A global tracing subscriber can only be installed once per
        // process; whichever test runs first wins. Either outcome here is a
        // successful directory/file setup, and the second `init` call in the
        // same process must not panic.
        let first = init(&paths);
        let second = init(&paths);
        assert!(second.is_none() || first.is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_old_logs_keeps_only_the_most_recent_files() {
        let (root, paths) = temp_paths("prune-old-logs");
        let log_dir = paths.client_log_dir();
        std::fs::create_dir_all(&log_dir).unwrap();
        for day in 0..(MAX_RETAINED_LOGS + 3) {
            std::fs::write(
                log_dir.join(format!("{LOG_FILE_PREFIX}.2026-01-{day:02}")),
                b"log line\n",
            )
            .unwrap();
        }

        prune_old_logs(&log_dir);

        let remaining = std::fs::read_dir(&log_dir).unwrap().count();
        assert_eq!(remaining, MAX_RETAINED_LOGS);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_ordering_bounds_total_including_todays_active_file() {
        // Regression for the off-by-one: `init` opens today's file BEFORE
        // pruning, so pruning must count that active file within the retention
        // window. Pre-seed exactly MAX_RETAINED_LOGS dated files, then mirror
        // `init`'s ordering (open the daily appender, then prune) without
        // installing a global subscriber. The total on disk must stay at
        // MAX_RETAINED_LOGS — not MAX_RETAINED_LOGS + 1.
        let (root, paths) = temp_paths("prune-ordering");
        let log_dir = paths.client_log_dir();
        std::fs::create_dir_all(&log_dir).unwrap();
        for day in 1..=MAX_RETAINED_LOGS {
            std::fs::write(
                log_dir.join(format!("{LOG_FILE_PREFIX}.2020-01-{day:02}")),
                b"old\n",
            )
            .unwrap();
        }

        // Opens today's file eagerly (dated far after the 2020 seeds, so it
        // sorts newest and is never the one pruned).
        let appender = tracing_appender::rolling::daily(&log_dir, LOG_FILE_PREFIX);
        prune_old_logs(&log_dir);
        drop(appender);

        let remaining = std::fs::read_dir(&log_dir).unwrap().count();
        assert_eq!(
            remaining, MAX_RETAINED_LOGS,
            "today's active file must count toward the retention bound"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
