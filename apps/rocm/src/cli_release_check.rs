// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Whether a newer rocm-cli release is published, and the one-time notice that
//! says so.
//!
//! Two surfaces read the same cached record (`<cache>/cli-release-check.json`,
//! a [`CliReleaseCheckRecord`]):
//!
//! - the **startup notice**. [`with_release_notice`] wraps the command `run()`
//!   dispatches to: before the command runs it starts the fetch of the latest
//!   GitHub release on a thread (only when the record is due), and after the
//!   command has returned `Ok` it prints the notice to stderr, so a full-screen
//!   command cannot wipe it. A command that fails, or exits the process itself,
//!   prints no notice. The wait for the fetch is bounded by [`FETCH_TIMEOUT`]
//!   from the moment it started; a fetch still running then is abandoned
//!   unsaved (its own HTTP deadline ends the thread). The record is saved
//!   without flushing it to disk ([`save_record`]), and the notice waits at
//!   most [`SAVE_TIMEOUT`] for the save ([`save_within`]); a flush could stall
//!   for tens of seconds on a busy disk, and the process cannot exit while a
//!   thread is blocked in one. The check is skipped
//!   entirely — no network — unless every gate holds: the command is not one
//!   [`applies_to`] excludes, `ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK` is unset
//!   (the same opt-out as the runtime startup check), stderr is a terminal,
//!   and the running binary is a tagged release ([`release_version_of`]).
//! - **`rocm update`'s `cli:` line** ([`report_line`]). An explicit check, so it
//!   ignores the opt-out and the terminal gate, but it reuses the record and
//!   its interval. It never marks the record notified, so `rocm update`
//!   refreshing the record cannot swallow the startup notice. The line carries
//!   no `status=` token: `rocmd`'s update watcher reads every
//!   `status=update_available` token in that output as a ROCm runtime update.
//!
//! The record is fetched at most once per [`CHECK_INTERVAL_MS`] (a failed fetch
//! is saved too, so an offline machine retries once per interval), and the
//! notice for one newer version is shown at most once per
//! [`NOTICE_INTERVAL_MS`]. A record for another installed version, one that
//! does not parse, or one stamped in the future is treated as due.
//!
//! The update advice names the installer only when this binary looks
//! installer-managed (an installer manifest beside it), adding
//! `ROCM_CLI_INSTALL_DIR` when it is not in the installer's default directory;
//! otherwise only the release notes are named.
//!
//! In `e2e-test-hooks` builds, `ROCM_CLI_RELEASE_CHECK_URL_OVERRIDE` replaces the
//! release API URL and `ROCM_CLI_RELEASE_CHECK_VERSION_OVERRIDE` stands in a
//! release version for the running binary; a value that is not a version makes
//! the binary count as no release, which is how the e2e harness keeps every
//! scenario but `cli_update.feature`'s off the network on a release-tag run.

use std::cmp::Ordering;
use std::fmt::Write as _;
use std::fs;
use std::io::{IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rocm_core::atomic_write::write_cache_file_atomically;
use rocm_core::{AppPaths, unix_time_millis};
use semver::Version;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cli::Command;

/// The release `install.sh` and `install.ps1` download on the default channel.
const RELEASES_LATEST_URL: &str = "https://api.github.com/repos/ROCm/rocm-cli/releases/latest";
const RELEASE_TAG_URL_PREFIX: &str = "https://github.com/ROCm/rocm-cli/releases/tag/";
const CHECK_INTERVAL_MS: u128 = 24 * 60 * 60 * 1_000;
const NOTICE_INTERVAL_MS: u128 = 24 * 60 * 60 * 1_000;
/// Both the HTTP deadline and how long the startup notice waits for the fetch.
const FETCH_TIMEOUT: Duration = Duration::from_secs(2);
/// How long the startup notice waits for its record to be saved before it is
/// printed anyway. The save does not flush, so this is for a write that is
/// slow for another reason; see [`save_within`] for what it cannot bound.
const SAVE_TIMEOUT: Duration = Duration::from_secs(2);
const RECORD_FILE_NAME: &str = "cli-release-check.json";
/// What `install.sh` / `install.ps1` write beside the binaries they install.
const INSTALL_MANIFEST_NAME: &str = ".rocm-cli-manifest";
const INSTALL_DIR_ENV: &str = "ROCM_CLI_INSTALL_DIR";
/// The installer fetch commands, exactly as README.md gives them (held equal by
/// `installer_commands_match_the_readme`).
const INSTALL_SH_FETCH: &str =
    "curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh";
const INSTALL_PS1_FETCH: &str =
    "irm https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.ps1";

/// Fetches the latest release from a URL within a deadline. A plain function
/// pointer, so the startup thread can own it and tests can swap it.
type Fetcher = fn(&str, Duration) -> Result<LatestRelease>;

/// Saves the record. A plain function pointer for the same reason as
/// [`Fetcher`]; tests swap it for a slow or failing one.
type Saver = fn(&Path, &CliReleaseCheckRecord) -> Result<()>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct LatestRelease {
    tag_name: String,
    prerelease: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReleaseStatus {
    /// A newer release than this binary is published.
    Newer,
    /// This binary is the latest release.
    Current,
    /// This binary is newer than the latest release.
    Ahead,
    /// The check failed, or the latest release could not be compared.
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CliReleaseCheckRecord {
    installed_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    latest_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    release_url: Option<String>,
    status: ReleaseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    message: Option<String>,
    checked_at_unix_ms: u128,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    notified_at_unix_ms: Option<u128>,
}

/// Whether the startup notice may run for this command. Exhaustive with no
/// wildcard, so a new command has to be classified here.
///
/// Excluded: `update` (it reports the CLI release itself), `bootstrap`,
/// `completions` (its stdout is sourced by a shell), `uninstall`, and the
/// hidden internal commands other processes drive.
pub(crate) const fn applies_to(command: Option<&Command>) -> bool {
    match command {
        None => true,
        Some(
            Command::Update { .. }
            | Command::Bootstrap { .. }
            | Command::Completions { .. }
            | Command::Uninstall { .. }
            | Command::EngineServeHttp { .. }
            | Command::EngineStdio { .. }
            | Command::InternalStatus
            | Command::InternalBridgeSnapshot { .. }
            | Command::InternalSandboxRun { .. }
            | Command::McpCall { .. },
        ) => false,
        Some(
            Command::Examine { .. }
            | Command::Diagnose { .. }
            | Command::Fix { .. }
            | Command::Version
            | Command::Setup { .. }
            | Command::Chat { .. }
            | Command::Install { .. }
            | Command::Runtimes { .. }
            | Command::Storage { .. }
            | Command::Engines { .. }
            | Command::Model { .. }
            | Command::Serve { .. }
            | Command::Comfyui { .. }
            | Command::Services { .. }
            | Command::Remote { .. }
            | Command::Automations { .. }
            | Command::Config { .. }
            | Command::Logs { .. }
            | Command::Daemon { .. }
            | Command::Dash { .. }
            | Command::Bench { .. },
        ) => true,
    }
}

/// Run `run`, then print the release notice if one is due. `applies` is
/// [`applies_to`] for a parsed command, `true` for bare `rocm` and a freeform
/// request. The notice is printed only when `run` returned `Ok`.
pub(crate) fn with_release_notice(applies: bool, run: impl FnOnce() -> Result<()>) -> Result<()> {
    let check = StartupCheck::start(applies);
    let result = run();
    if result.is_ok()
        && let Some(notice) = check.finish_at(unix_time_millis(), current_update_advice)
    {
        // A closed stderr must not turn a successful command into a panic.
        let _ = std::io::stderr().write_all(notice.as_bytes());
    }
    result
}

/// `rocm update`'s `cli:` line, without indentation. Fetches when the record is
/// due, regardless of the startup opt-out and terminal gate.
pub(crate) fn report_line(paths: &AppPaths) -> String {
    report_line_with(
        &record_path(paths),
        running_release().as_ref(),
        unix_time_millis(),
        fetch_latest_release,
        &release_check_url(),
    )
}

fn report_line_with(
    record_path: &Path,
    running: Option<&Version>,
    now_unix_ms: u128,
    fetcher: Fetcher,
    url: &str,
) -> String {
    let Some(running) = running else {
        return render_report_line(&crate::cli_version_number(), None);
    };
    let installed = running.to_string();
    let previous = load_record(record_path);
    let record = match previous {
        Some(record) if !check_due(Some(&record), &installed, now_unix_ms) => record,
        previous => {
            let record = build_record(
                running,
                previous.as_ref(),
                fetcher(url, FETCH_TIMEOUT),
                now_unix_ms,
            );
            // An unsaved record only means the next run checks again.
            let _ = save_record(record_path, &record);
            record
        }
    };
    render_report_line(&installed, Some(&record))
}

/// The line [`report_line`] gives a build that is not a tagged release, for
/// tests that render `rocm update`'s report without reaching the network.
#[cfg(test)]
pub(crate) fn not_a_release_report_line() -> String {
    render_report_line(&crate::cli_version_number(), None)
}

/// The `cli:` line for a record; `None` means this build is not a release.
fn render_report_line(installed: &str, record: Option<&CliReleaseCheckRecord>) -> String {
    let Some(record) = record else {
        return format!(
            "cli: installed={installed} cli_release=not_a_release reason=this build is not a tagged rocm-cli release, so it is not compared with published releases"
        );
    };
    let latest = record
        .latest_version
        .as_deref()
        .map(|latest| format!(" latest={latest}"))
        .unwrap_or_default();
    let (cli_release, reason) = match record.status {
        ReleaseStatus::Newer => (
            "newer",
            format!(
                "a newer rocm-cli release is published; re-run the rocm-cli installer to update{}",
                record
                    .release_url
                    .as_deref()
                    .map(|url| format!(" (release notes: {url})"))
                    .unwrap_or_default()
            ),
        ),
        ReleaseStatus::Current => (
            "current",
            "this is the latest published rocm-cli release".to_owned(),
        ),
        ReleaseStatus::Ahead => (
            "ahead",
            "this build is newer than the latest published rocm-cli release".to_owned(),
        ),
        ReleaseStatus::Error => (
            "unknown",
            format!(
                "could not check for a newer rocm-cli release: {}",
                crate::sanitize_log_value(record.message.as_deref().unwrap_or("no detail"))
            ),
        ),
    };
    format!("cli: installed={installed}{latest} cli_release={cli_release} reason={reason}")
}

/// The gates the startup notice reads from the environment, gathered in one
/// place so the decision itself ([`StartupGate::open`]) is pure.
#[derive(Debug, Clone, Copy)]
struct StartupGate {
    applies: bool,
    disabled: bool,
    stderr_terminal: bool,
}

impl StartupGate {
    fn from_environment(applies: bool) -> Self {
        Self {
            applies,
            disabled: crate::therock::startup_update_check_disabled(),
            stderr_terminal: std::io::stderr().is_terminal(),
        }
    }

    const fn open(self) -> bool {
        self.applies && !self.disabled && self.stderr_terminal
    }
}

/// A startup check in flight: started before the command, finished after it.
pub(crate) struct StartupCheck {
    pending: Option<Pending>,
}

struct Pending {
    record_path: PathBuf,
    running: Version,
    previous: Option<CliReleaseCheckRecord>,
    started: Instant,
    bound: Duration,
    source: Source,
    saver: Saver,
    save_bound: Duration,
}

enum Source {
    /// The saved record is fresh; nothing is fetched.
    Fresh,
    Fetching(mpsc::Receiver<Result<LatestRelease>>),
}

impl StartupCheck {
    fn start(applies: bool) -> Self {
        let gate = StartupGate::from_environment(applies);
        // Each gate is read before the next, so a closed gate costs no
        // filesystem access either.
        if !gate.open() {
            return Self::inactive();
        }
        let Some(running) = running_release() else {
            return Self::inactive();
        };
        let Ok(paths) = AppPaths::discover() else {
            return Self::inactive();
        };
        Self::begin(
            record_path(&paths),
            running,
            unix_time_millis(),
            fetch_latest_release,
            release_check_url(),
            FETCH_TIMEOUT,
        )
    }

    const fn inactive() -> Self {
        Self { pending: None }
    }

    fn begin(
        record_path: PathBuf,
        running: Version,
        now_unix_ms: u128,
        fetcher: Fetcher,
        url: String,
        bound: Duration,
    ) -> Self {
        let previous = load_record(&record_path);
        let source = if check_due(previous.as_ref(), &running.to_string(), now_unix_ms) {
            let (sender, receiver) = mpsc::channel();
            // Detached on purpose: `fetcher` carries its own HTTP deadline, so
            // the thread ends by itself even when `finish_at` stops waiting.
            let spawned = std::thread::Builder::new()
                .name("cli-release-fetch".to_owned())
                .spawn(move || {
                    let _ = sender.send(fetcher(&url, FETCH_TIMEOUT));
                });
            // No thread, no check: this must never fail the command.
            if spawned.is_err() {
                return Self::inactive();
            }
            Source::Fetching(receiver)
        } else {
            Source::Fresh
        };
        Self {
            pending: Some(Pending {
                record_path,
                running,
                previous,
                started: Instant::now(),
                bound,
                source,
                saver: save_record,
                save_bound: SAVE_TIMEOUT,
            }),
        }
    }

    /// Save records with `saver`, waiting at most `bound` for it.
    #[cfg(test)]
    fn saving_with(mut self, saver: Saver, bound: Duration) -> Self {
        if let Some(pending) = self.pending.as_mut() {
            pending.saver = saver;
            pending.save_bound = bound;
        }
        self
    }

    /// The notice to print, if one is due. Saves the record a fetch produced,
    /// and the notice's timestamp; a fetch not done within the bound is
    /// dropped unsaved.
    ///
    /// The notice is shown unless saving its timestamp *failed*. A save that
    /// fails — an unwritable, read-only or full cache — fails at once, so
    /// withholding the notice then keeps such a cache from repeating it on
    /// every command. A save still running at [`SAVE_TIMEOUT`] has not failed:
    /// the notice is shown and the save is left to finish on its own thread,
    /// so a slow save cannot swallow the notice. The cost is that the process
    /// may exit before that save lands, and the notice is then shown again by
    /// the next command — repeated on a stalled disk, rather than lost.
    fn finish_at(self, now_unix_ms: u128, advice: impl FnOnce() -> UpdateAdvice) -> Option<String> {
        let pending = self.pending?;
        let installed = pending.running.to_string();
        let (mut record, fetched) = match pending.source {
            Source::Fresh => (pending.previous?, false),
            Source::Fetching(receiver) => {
                let remaining = pending.bound.saturating_sub(pending.started.elapsed());
                let result = receiver.recv_timeout(remaining).ok()?;
                (
                    build_record(
                        &pending.running,
                        pending.previous.as_ref(),
                        result,
                        now_unix_ms,
                    ),
                    true,
                )
            }
        };
        if !notice_due(&record, &installed, now_unix_ms) {
            if fetched {
                // An unsaved record only means the next command checks again.
                let _ = save_within(
                    pending.saver,
                    pending.record_path,
                    record,
                    pending.save_bound,
                );
            }
            return None;
        }
        record.notified_at_unix_ms = Some(now_unix_ms);
        let notice = render_notice(&record, &advice())?;
        match save_within(
            pending.saver,
            pending.record_path,
            record,
            pending.save_bound,
        ) {
            SaveOutcome::Failed => None,
            SaveOutcome::Saved | SaveOutcome::StillRunning => Some(notice),
        }
    }
}

/// What became of a save given a bound to finish in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SaveOutcome {
    Saved,
    Failed,
    /// Not done within the bound; it carries on on its own thread until the
    /// process exits.
    StillRunning,
}

/// Run `saver` on a thread of its own and wait at most `bound` for it, so a
/// slow save cannot hold back the notice. A thread that cannot be started
/// counts as a failed save.
///
/// This bounds the wait, not the exit: a thread blocked inside the kernel —
/// in a flush to disk, say — keeps the process from exiting until the call
/// returns, whatever the main thread does. That is why [`save_record`] does
/// not flush, and no other part of the save waits for the disk.
fn save_within(
    saver: Saver,
    path: PathBuf,
    record: CliReleaseCheckRecord,
    bound: Duration,
) -> SaveOutcome {
    let (sender, receiver) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("cli-release-save".to_owned())
        .spawn(move || {
            let _ = sender.send(saver(&path, &record));
        });
    if spawned.is_err() {
        return SaveOutcome::Failed;
    }
    match receiver.recv_timeout(bound) {
        Ok(Ok(())) => SaveOutcome::Saved,
        Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => SaveOutcome::Failed,
        Err(mpsc::RecvTimeoutError::Timeout) => SaveOutcome::StillRunning,
    }
}

/// Whether the saved record has to be refreshed for `installed`.
fn check_due(previous: Option<&CliReleaseCheckRecord>, installed: &str, now_unix_ms: u128) -> bool {
    let Some(previous) = previous else {
        return true;
    };
    previous.installed_version != installed
        || previous.checked_at_unix_ms > now_unix_ms
        || now_unix_ms - previous.checked_at_unix_ms >= CHECK_INTERVAL_MS
}

/// Whether `record` should be announced now.
fn notice_due(record: &CliReleaseCheckRecord, installed: &str, now_unix_ms: u128) -> bool {
    record.status == ReleaseStatus::Newer
        && record.installed_version == installed
        && record.latest_version.is_some()
        && record.notified_at_unix_ms.is_none_or(|notified| {
            notified > now_unix_ms || now_unix_ms - notified >= NOTICE_INTERVAL_MS
        })
}

/// A record from a fetch result. The notice timestamp carries over only from a
/// record for the same installed and latest version, so a newer release is
/// announced afresh.
fn build_record(
    running: &Version,
    previous: Option<&CliReleaseCheckRecord>,
    result: Result<LatestRelease>,
    now_unix_ms: u128,
) -> CliReleaseCheckRecord {
    let installed_version = running.to_string();
    match result.and_then(|latest| classify(running, &latest).map(|c| (latest, c))) {
        Ok((latest, (latest_version, status))) => {
            let latest_version = latest_version.to_string();
            let notified_at_unix_ms = previous
                .filter(|previous| {
                    previous.installed_version == installed_version
                        && previous.latest_version.as_deref() == Some(latest_version.as_str())
                })
                .and_then(|previous| previous.notified_at_unix_ms);
            CliReleaseCheckRecord {
                installed_version,
                latest_version: Some(latest_version),
                release_url: Some(format!("{RELEASE_TAG_URL_PREFIX}{}", latest.tag_name)),
                status,
                message: None,
                checked_at_unix_ms: now_unix_ms,
                notified_at_unix_ms,
            }
        }
        Err(error) => CliReleaseCheckRecord {
            installed_version,
            latest_version: None,
            release_url: None,
            status: ReleaseStatus::Error,
            message: Some(format!("{error:#}")),
            checked_at_unix_ms: now_unix_ms,
            notified_at_unix_ms: None,
        },
    }
}

/// Compare the latest release with the running one. A latest tag that is not
/// `[v]X.Y.Z`, or that is a pre-release, is an error rather than an offer.
fn classify(running: &Version, latest: &LatestRelease) -> Result<(Version, ReleaseStatus)> {
    let tag = latest.tag_name.as_str();
    let version = Version::parse(tag.strip_prefix('v').unwrap_or(tag))
        .with_context(|| format!("latest release tag `{tag}` is not a semantic version"))?;
    if latest.prerelease || !version.pre.is_empty() {
        bail!("latest release tag `{tag}` is a pre-release, which is not offered as an update");
    }
    let status = match version.cmp_precedence(running) {
        Ordering::Greater => ReleaseStatus::Newer,
        Ordering::Equal => ReleaseStatus::Current,
        Ordering::Less => ReleaseStatus::Ahead,
    };
    Ok((version, status))
}

/// The release version of a build, from the leading version and ref `build.rs`
/// exports: a release only when the ref is exactly `v` plus that version, so a
/// `main`/feature build (`0.0.0-dev`) and an unresolved one (ref `unknown`) are
/// not.
fn release_version_of(number: &str, version_ref: &str) -> Option<Version> {
    if version_ref.strip_prefix('v') != Some(number) {
        return None;
    }
    Version::parse(number).ok()
}

#[cfg(feature = "e2e-test-hooks")]
fn running_release() -> Option<Version> {
    match std::env::var("ROCM_CLI_RELEASE_CHECK_VERSION_OVERRIDE") {
        Ok(version) => Version::parse(&version).ok(),
        Err(_) => release_version_of(
            env!("ROCM_CLI_VERSION_NUMBER"),
            env!("ROCM_CLI_VERSION_REF"),
        ),
    }
}
#[cfg(not(feature = "e2e-test-hooks"))]
fn running_release() -> Option<Version> {
    release_version_of(
        env!("ROCM_CLI_VERSION_NUMBER"),
        env!("ROCM_CLI_VERSION_REF"),
    )
}

#[cfg(feature = "e2e-test-hooks")]
fn release_check_url() -> String {
    std::env::var("ROCM_CLI_RELEASE_CHECK_URL_OVERRIDE")
        .unwrap_or_else(|_| RELEASES_LATEST_URL.to_owned())
}
#[cfg(not(feature = "e2e-test-hooks"))]
fn release_check_url() -> String {
    RELEASES_LATEST_URL.to_owned()
}

fn fetch_latest_release(url: &str, timeout: Duration) -> Result<LatestRelease> {
    // `timeout_connect` defaults to 30s and takes precedence over `timeout`
    // for the connect phase, so both are set.
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(timeout)
        .timeout(timeout)
        .build();
    let response = agent
        .get(url)
        .set("User-Agent", "rocm-cli")
        .set("Accept", "application/vnd.github+json")
        .call()
        .with_context(|| format!("failed to query {url}"))?;
    let body: Value = response
        .into_json()
        .with_context(|| format!("failed to parse the response from {url}"))?;
    parse_latest_release(&body).with_context(|| format!("unexpected response from {url}"))
}

fn parse_latest_release(body: &Value) -> Result<LatestRelease> {
    let tag_name = body
        .get("tag_name")
        .and_then(Value::as_str)
        .context("the release has no `tag_name`")?
        .to_owned();
    let prerelease = body
        .get("prerelease")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(LatestRelease {
        tag_name,
        prerelease,
    })
}

fn record_path(paths: &AppPaths) -> PathBuf {
    paths.cache_dir.join(RECORD_FILE_NAME)
}

/// A missing or unparsable record reads as never checked.
fn load_record(path: &Path) -> Option<CliReleaseCheckRecord> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Not flushed to disk ([`write_cache_file_atomically`]): this runs as a
/// command exits, and a flush stalled behind other writeback holds the exit
/// until it returns, however long the notice waits for it. A record lost to
/// a power failure reads as never checked, which only costs a check.
fn save_record(path: &Path, record: &CliReleaseCheckRecord) -> Result<()> {
    write_cache_file_atomically(
        path,
        &serde_json::to_vec_pretty(record).context("failed to serialize the CLI release check")?,
    )
}

/// How the notice tells the user to update.
#[derive(Debug, Clone, PartialEq, Eq)]
enum UpdateAdvice {
    /// Re-run the installer with this command.
    Installer(String),
    /// Not installer-managed: name the release notes only.
    ReleaseNotesOnly,
}

fn current_update_advice() -> UpdateAdvice {
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_deref().and_then(Path::parent);
    let manifest_present = exe_dir.is_some_and(|dir| dir.join(INSTALL_MANIFEST_NAME).is_file());
    update_advice(
        exe_dir,
        rocm_core::runtime_home_dir().as_deref(),
        cfg!(windows),
        manifest_present,
    )
}

fn update_advice(
    exe_dir: Option<&Path>,
    home: Option<&Path>,
    windows: bool,
    manifest_present: bool,
) -> UpdateAdvice {
    let Some(exe_dir) = exe_dir.filter(|_| manifest_present) else {
        return UpdateAdvice::ReleaseNotesOnly;
    };
    let default_dir = home.map(|home| home.join(".local").join("bin"));
    if default_dir.is_some_and(|default_dir| same_dir(exe_dir, &default_dir, windows)) {
        return UpdateAdvice::Installer(installer_command(windows, None));
    }
    let Some(dir) = exe_dir.to_str() else {
        return UpdateAdvice::ReleaseNotesOnly;
    };
    // A directory that would move the cursor when printed cannot be shown
    // faithfully, so it is not offered as a command to paste.
    if crate::shell_quote::has_terminal_control_character(dir) {
        return UpdateAdvice::ReleaseNotesOnly;
    }
    UpdateAdvice::Installer(installer_command(windows, Some(dir)))
}

fn same_dir(left: &Path, right: &Path, windows: bool) -> bool {
    if !windows {
        return left == right;
    }
    let normalize = |path: &Path| {
        path.to_string_lossy()
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_lowercase()
    };
    normalize(left) == normalize(right)
}

/// The installer command for this platform, with `ROCM_CLI_INSTALL_DIR` set
/// when the binary lives outside the installer's default directory.
fn installer_command(windows: bool, install_dir: Option<&str>) -> String {
    match (windows, install_dir) {
        (false, None) => format!("{INSTALL_SH_FETCH} | sh"),
        (false, Some(dir)) => format!(
            "{INSTALL_SH_FETCH} | {INSTALL_DIR_ENV}={} sh",
            crate::shell_quote::shell_quote(dir)
        ),
        (true, None) => format!("{INSTALL_PS1_FETCH} | iex"),
        // A single-quoted PowerShell string is literal; `'` is written twice.
        (true, Some(dir)) => format!(
            "$env:{INSTALL_DIR_ENV} = '{}'; {INSTALL_PS1_FETCH} | iex",
            dir.replace('\'', "''")
        ),
    }
}

/// The notice text, built from the same record [`notice_due`] read.
fn render_notice(record: &CliReleaseCheckRecord, advice: &UpdateAdvice) -> Option<String> {
    let latest = record.latest_version.as_deref()?;
    let mut notice = format!(
        "rocm: rocm-cli {latest} is available; this is {}.\n",
        record.installed_version
    );
    if let UpdateAdvice::Installer(command) = advice {
        let _ = writeln!(notice, "  To update, re-run the installer: {command}");
    }
    if let Some(url) = &record.release_url {
        let _ = writeln!(notice, "  Release notes: {url}");
    }
    Some(notice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::Parser as _;

    const HOUR_MS: u128 = 60 * 60 * 1_000;
    const NOW: u128 = 1_000 * 24 * HOUR_MS;

    fn release(tag: &str) -> Result<LatestRelease> {
        Ok(LatestRelease {
            tag_name: tag.to_owned(),
            prerelease: false,
        })
    }
    fn latest_0_3_0(_: &str, _: Duration) -> Result<LatestRelease> {
        release("v0.3.0")
    }
    fn latest_0_3_1(_: &str, _: Duration) -> Result<LatestRelease> {
        release("v0.3.1")
    }
    fn latest_0_2_1(_: &str, _: Duration) -> Result<LatestRelease> {
        release("v0.2.1")
    }
    fn latest_0_2_0(_: &str, _: Duration) -> Result<LatestRelease> {
        release("v0.2.0")
    }
    fn latest_rc(_: &str, _: Duration) -> Result<LatestRelease> {
        release("v0.4.0-rc.1")
    }
    fn latest_flagged_prerelease(_: &str, _: Duration) -> Result<LatestRelease> {
        Ok(LatestRelease {
            tag_name: "v0.4.0".to_owned(),
            prerelease: true,
        })
    }
    fn latest_not_semver(_: &str, _: Duration) -> Result<LatestRelease> {
        release("nightly")
    }
    fn offline(url: &str, _: Duration) -> Result<LatestRelease> {
        bail!("failed to query {url}: Connection refused")
    }
    fn forbidden(url: &str, _: Duration) -> Result<LatestRelease> {
        bail!("failed to query {url}: status code 403")
    }
    fn slow(_: &str, _: Duration) -> Result<LatestRelease> {
        std::thread::sleep(Duration::from_millis(400));
        release("v0.3.0")
    }

    fn version(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    struct Scratch {
        root: PathBuf,
        path: PathBuf,
    }
    impl Scratch {
        fn new(name: &str) -> Self {
            let (root, paths) = crate::tests::test_paths(&format!("cli-release-{name}"));
            Self {
                path: record_path(&paths),
                root,
            }
        }
        fn record(&self) -> Option<CliReleaseCheckRecord> {
            load_record(&self.path)
        }
        fn save(&self, record: &CliReleaseCheckRecord) {
            save_record(&self.path, record).unwrap();
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// A check whose fetch and save are both given a minute, so a test that
    /// reads the saved record afterwards does not depend on how busy the host
    /// is. The tests of the bounds themselves set short ones.
    fn begin(scratch: &Scratch, running: &str, now: u128, fetcher: Fetcher) -> StartupCheck {
        StartupCheck::begin(
            scratch.path.clone(),
            version(running),
            now,
            fetcher,
            "https://example.invalid/releases/latest".to_owned(),
            Duration::from_mins(1),
        )
        .saving_with(save_record, Duration::from_mins(1))
    }

    fn fetches(check: &StartupCheck) -> bool {
        matches!(
            check.pending.as_ref().map(|pending| &pending.source),
            Some(Source::Fetching(_))
        )
    }

    fn installer() -> UpdateAdvice {
        UpdateAdvice::Installer(installer_command(false, None))
    }

    fn run(scratch: &Scratch, running: &str, now: u128, fetcher: Fetcher) -> Option<String> {
        begin(scratch, running, now, fetcher).finish_at(now, installer)
    }

    fn record(installed: &str, latest: &str, status: ReleaseStatus) -> CliReleaseCheckRecord {
        CliReleaseCheckRecord {
            installed_version: installed.to_owned(),
            latest_version: Some(latest.to_owned()),
            release_url: Some(format!("{RELEASE_TAG_URL_PREFIX}v{latest}")),
            status,
            message: None,
            checked_at_unix_ms: NOW - HOUR_MS,
            notified_at_unix_ms: None,
        }
    }

    // ---- which builds count as a release ----

    #[test]
    fn only_an_exact_release_tag_build_is_a_release() {
        assert_eq!(
            release_version_of("0.2.1", "v0.2.1"),
            Some(version("0.2.1"))
        );
        assert_eq!(
            release_version_of("0.3.0-rc.1", "v0.3.0-rc.1"),
            Some(version("0.3.0-rc.1"))
        );
        // `main` / feature branches report 0.0.0-dev under their branch name.
        assert_eq!(release_version_of("0.0.0-dev", "main"), None);
        // An unresolved ref falls back to the package version, which looks
        // like a release but is not one.
        assert_eq!(release_version_of("0.1.0", "unknown"), None);
        assert_eq!(release_version_of("0.1.0", "v0.2.0"), None);
    }

    #[test]
    fn a_non_release_build_reports_not_a_release_without_fetching() {
        fn must_not_fetch(_: &str, _: Duration) -> Result<LatestRelease> {
            panic!("a non-release build must not fetch")
        }
        let scratch = Scratch::new("not-a-release");
        let line = report_line_with(&scratch.path, None, NOW, must_not_fetch, "unused");
        assert!(
            line.starts_with(&format!(
                "cli: installed={} cli_release=not_a_release ",
                crate::cli_version_number()
            )),
            "{line}"
        );
        assert_eq!(scratch.record(), None, "nothing is saved");
    }

    // ---- startup gates ----

    #[test]
    fn the_startup_gate_needs_an_applicable_command_no_opt_out_and_a_terminal() {
        let open = StartupGate {
            applies: true,
            disabled: false,
            stderr_terminal: true,
        };
        assert!(open.open());
        assert!(
            !StartupGate {
                applies: false,
                ..open
            }
            .open()
        );
        assert!(
            !StartupGate {
                disabled: true,
                ..open
            }
            .open()
        );
        assert!(
            !StartupGate {
                stderr_terminal: false,
                ..open
            }
            .open(),
            "stderr that is not a terminal must not trigger a check"
        );
    }

    #[test]
    fn the_startup_opt_out_is_the_runtime_check_opt_out() {
        let mut env = crate::tests::ScopedTestEnv::new();
        env.set("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1");
        assert!(StartupGate::from_environment(true).disabled);
        env.clear("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK");
        assert!(!StartupGate::from_environment(true).disabled);
    }

    #[test]
    fn a_closed_gate_starts_nothing() {
        // `start` returns before touching the network or the cache when the
        // command is excluded, whatever the terminal and opt-out say.
        let check = StartupCheck::start(false);
        assert!(check.pending.is_none());
        assert_eq!(check.finish_at(NOW, installer), None);
    }

    #[test]
    fn excluded_commands_never_run_the_startup_check() {
        for argv in [
            &["rocm", "update"][..],
            &["rocm", "bootstrap"],
            &["rocm", "completions", "bash"],
            &["rocm", "uninstall"],
            &[
                "rocm",
                "__engine-serve-http",
                "lemonade",
                "svc",
                "model",
                "--state-path",
                "state.json",
            ],
            &["rocm", "__engine-stdio", "lemonade"],
            &["rocm", "status"],
            &["rocm", "bridge-snapshot"],
            &["rocm", "sandbox-run", "list_servers"],
            &["rocm", "mcp-call", "tool"],
        ] {
            let cli = Cli::try_parse_from(argv).unwrap_or_else(|err| panic!("{argv:?}: {err}"));
            assert!(!applies_to(cli.command.as_ref()), "{argv:?}");
        }
    }

    #[test]
    fn ordinary_commands_and_bare_rocm_run_the_startup_check() {
        assert!(applies_to(None));
        for argv in [
            &["rocm", "examine"][..],
            &["rocm", "version"],
            &["rocm", "engines", "list"],
            &["rocm", "storage"],
            &["rocm", "dash"],
        ] {
            let cli = Cli::try_parse_from(argv).unwrap_or_else(|err| panic!("{argv:?}: {err}"));
            assert!(applies_to(cli.command.as_ref()), "{argv:?}");
        }
    }

    // ---- first check: newer, same, older ----

    #[test]
    fn a_first_check_finding_a_newer_release_notices_once_and_saves() {
        let scratch = Scratch::new("first-newer");
        let check = begin(&scratch, "0.2.1", NOW, latest_0_3_0);
        assert!(fetches(&check));
        let notice = check.finish_at(NOW, installer).expect("a notice");
        assert_eq!(
            notice,
            "rocm: rocm-cli 0.3.0 is available; this is 0.2.1.\n  \
             To update, re-run the installer: curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh\n  \
             Release notes: https://github.com/ROCm/rocm-cli/releases/tag/v0.3.0\n"
        );
        let saved = scratch.record().expect("saved");
        assert_eq!(saved.status, ReleaseStatus::Newer);
        assert_eq!(saved.latest_version.as_deref(), Some("0.3.0"));
        assert_eq!(saved.checked_at_unix_ms, NOW);
        assert_eq!(saved.notified_at_unix_ms, Some(NOW));
    }

    #[test]
    fn a_first_check_finding_the_same_release_is_silent_and_saves_current() {
        let scratch = Scratch::new("first-same");
        assert_eq!(run(&scratch, "0.3.0", NOW, latest_0_3_0), None);
        let saved = scratch.record().expect("saved");
        assert_eq!(saved.status, ReleaseStatus::Current);
        assert_eq!(saved.notified_at_unix_ms, None);
    }

    #[test]
    fn a_first_check_finding_an_older_release_is_silent_and_saves_ahead() {
        let scratch = Scratch::new("first-older");
        assert_eq!(run(&scratch, "0.3.0", NOW, latest_0_2_0), None);
        assert_eq!(scratch.record().unwrap().status, ReleaseStatus::Ahead);
    }

    #[test]
    fn a_release_candidate_is_offered_its_final_release_but_not_an_older_one() {
        let scratch = Scratch::new("rc-final");
        assert!(run(&scratch, "0.3.0-rc.1", NOW, latest_0_3_0).is_some());
        let scratch = Scratch::new("rc-older");
        assert_eq!(run(&scratch, "0.3.0-rc.1", NOW, latest_0_2_1), None);
        assert_eq!(scratch.record().unwrap().status, ReleaseStatus::Ahead);
    }

    #[test]
    fn a_latest_release_that_cannot_be_offered_is_saved_as_an_error() {
        for (fetcher, expected) in [
            (latest_rc as Fetcher, "pre-release"),
            (latest_flagged_prerelease, "pre-release"),
            (latest_not_semver, "not a semantic version"),
        ] {
            let scratch = Scratch::new("unofferable");
            assert_eq!(run(&scratch, "0.2.1", NOW, fetcher), None);
            let saved = scratch.record().unwrap();
            assert_eq!(saved.status, ReleaseStatus::Error);
            assert!(
                saved.message.as_deref().unwrap().contains(expected),
                "{saved:?}"
            );
        }
    }

    #[test]
    fn a_response_without_a_tag_name_is_an_error() {
        assert!(parse_latest_release(&serde_json::json!({"name": "x"})).is_err());
        assert_eq!(
            parse_latest_release(&serde_json::json!({"tag_name": "v0.3.0", "prerelease": false}))
                .unwrap(),
            LatestRelease {
                tag_name: "v0.3.0".to_owned(),
                prerelease: false
            }
        );
    }

    // ---- the saved record ----

    #[test]
    fn a_fresh_unnotified_record_notices_once_without_fetching() {
        let scratch = Scratch::new("fresh-unnotified");
        scratch.save(&record("0.2.1", "0.3.0", ReleaseStatus::Newer));
        let check = begin(&scratch, "0.2.1", NOW, latest_0_3_0);
        assert!(!fetches(&check));
        assert!(check.finish_at(NOW, installer).is_some());
        assert_eq!(scratch.record().unwrap().notified_at_unix_ms, Some(NOW));
        // …and the next command, an hour later, prints nothing.
        assert_eq!(run(&scratch, "0.2.1", NOW + HOUR_MS, latest_0_3_0), None);
    }

    #[test]
    fn a_notice_shown_within_the_interval_is_not_repeated() {
        let scratch = Scratch::new("fresh-notified");
        let mut saved = record("0.2.1", "0.3.0", ReleaseStatus::Newer);
        saved.notified_at_unix_ms = Some(NOW - HOUR_MS);
        scratch.save(&saved);
        assert_eq!(run(&scratch, "0.2.1", NOW, latest_0_3_0), None);
        assert_eq!(scratch.record(), Some(saved), "the record is left alone");
        // A day after the last notice it is shown again.
        assert!(run(&scratch, "0.2.1", NOW + NOTICE_INTERVAL_MS, latest_0_3_0).is_some());
    }

    #[test]
    fn a_stale_record_is_fetched_again() {
        let scratch = Scratch::new("stale");
        let mut saved = record("0.2.1", "0.3.0", ReleaseStatus::Newer);
        saved.checked_at_unix_ms = NOW - CHECK_INTERVAL_MS;
        scratch.save(&saved);
        assert!(fetches(&begin(&scratch, "0.2.1", NOW, latest_0_3_0)));
        saved.checked_at_unix_ms = NOW - CHECK_INTERVAL_MS + 1;
        scratch.save(&saved);
        assert!(!fetches(&begin(&scratch, "0.2.1", NOW, latest_0_3_0)));
    }

    #[test]
    fn a_record_for_another_installed_version_is_fetched_again() {
        let scratch = Scratch::new("other-version");
        scratch.save(&record("0.2.0", "0.3.0", ReleaseStatus::Newer));
        let check = begin(&scratch, "0.3.0", NOW, latest_0_3_0);
        assert!(fetches(&check));
        assert_eq!(check.finish_at(NOW, installer), None);
        assert_eq!(scratch.record().unwrap().installed_version, "0.3.0");
    }

    #[test]
    fn a_record_stamped_in_the_future_is_due() {
        let scratch = Scratch::new("future");
        let mut saved = record("0.2.1", "0.3.0", ReleaseStatus::Current);
        saved.checked_at_unix_ms = NOW + HOUR_MS;
        scratch.save(&saved);
        assert!(fetches(&begin(&scratch, "0.2.1", NOW, latest_0_3_0)));
    }

    #[test]
    fn a_corrupt_record_reads_as_never_checked() {
        let scratch = Scratch::new("corrupt");
        fs::create_dir_all(scratch.path.parent().unwrap()).unwrap();
        fs::write(&scratch.path, b"{not json").unwrap();
        let check = begin(&scratch, "0.2.1", NOW, latest_0_3_0);
        assert!(fetches(&check));
        assert!(check.finish_at(NOW, installer).is_some());
        assert_eq!(scratch.record().unwrap().status, ReleaseStatus::Newer);
    }

    #[test]
    fn a_failed_fetch_is_saved_and_not_retried_within_the_interval() {
        for fetcher in [offline as Fetcher, forbidden] {
            let scratch = Scratch::new("failed");
            assert_eq!(run(&scratch, "0.2.1", NOW, fetcher), None);
            let saved = scratch.record().unwrap();
            assert_eq!(saved.status, ReleaseStatus::Error);
            assert_eq!(saved.checked_at_unix_ms, NOW);
            assert!(!fetches(&begin(
                &scratch,
                "0.2.1",
                NOW + HOUR_MS,
                latest_0_3_0
            )));
        }
    }

    #[test]
    fn a_fetch_slower_than_the_bound_prints_and_saves_nothing() {
        let scratch = Scratch::new("slow");
        let check = StartupCheck::begin(
            scratch.path.clone(),
            version("0.2.1"),
            NOW,
            slow,
            "unused".to_owned(),
            Duration::from_millis(50),
        );
        assert_eq!(check.finish_at(NOW, installer), None);
        assert_eq!(scratch.record(), None);
    }

    // ---- saving the record ----

    /// Long enough that a test waiting for it would fail its own timing check.
    const STALL: Duration = Duration::from_secs(20);

    fn stalled_save(_: &Path, _: &CliReleaseCheckRecord) -> Result<()> {
        std::thread::sleep(STALL);
        Ok(())
    }
    fn failing_save(_: &Path, _: &CliReleaseCheckRecord) -> Result<()> {
        bail!("Read-only file system")
    }

    /// Run a check whose saves go through `saver`, bounded at 50ms, and time
    /// `finish_at` alone: the latency the command sees after it has finished.
    fn run_saving_with(
        scratch: &Scratch,
        running: &str,
        fetcher: Fetcher,
        saver: Saver,
    ) -> (Option<String>, Duration) {
        let check =
            begin(scratch, running, NOW, fetcher).saving_with(saver, Duration::from_millis(50));
        let started = Instant::now();
        let notice = check.finish_at(NOW, installer);
        (notice, started.elapsed())
    }

    #[test]
    fn a_stalled_save_neither_holds_the_command_nor_swallows_the_notice() {
        let scratch = Scratch::new("stalled-save");
        let (notice, waited) = run_saving_with(&scratch, "0.2.1", latest_0_3_0, stalled_save);
        assert!(
            notice.is_some(),
            "a save that has not failed must not cost the notice"
        );
        assert!(
            waited < STALL / 2,
            "finish_at waited {waited:?} for a stalled save"
        );
    }

    #[test]
    fn a_stalled_save_of_a_silent_result_does_not_hold_the_command() {
        let scratch = Scratch::new("stalled-save-silent");
        let (notice, waited) = run_saving_with(&scratch, "0.3.0", latest_0_3_0, stalled_save);
        assert_eq!(notice, None);
        assert!(
            waited < STALL / 2,
            "finish_at waited {waited:?} for a stalled save"
        );
    }

    #[test]
    fn a_notice_whose_timestamp_cannot_be_saved_is_not_shown() {
        let scratch = Scratch::new("failing-save");
        let (notice, _) = run_saving_with(&scratch, "0.2.1", latest_0_3_0, failing_save);
        assert_eq!(
            notice, None,
            "an unwritable cache must not nag on every run"
        );
    }

    #[test]
    fn an_unwritable_cache_fails_its_save_within_the_bound() {
        // The real saver against a cache whose folder is a file: the failure
        // comes back at once, so it is told apart from a stalled save and the
        // notice is withheld.
        let scratch = Scratch::new("unwritable-cache");
        let blocker = scratch.root.join("not-a-folder");
        fs::create_dir_all(&scratch.root).unwrap();
        fs::write(&blocker, b"").unwrap();
        let check = StartupCheck::begin(
            blocker.join(RECORD_FILE_NAME),
            version("0.2.1"),
            NOW,
            latest_0_3_0,
            "unused".to_owned(),
            Duration::from_mins(1),
        )
        .saving_with(save_record, Duration::from_mins(1));
        assert_eq!(check.finish_at(NOW, installer), None);
    }

    #[test]
    fn a_newer_release_than_the_one_announced_is_announced_afresh() {
        let scratch = Scratch::new("newer-again");
        let mut saved = record("0.2.1", "0.3.0", ReleaseStatus::Newer);
        saved.checked_at_unix_ms = NOW - CHECK_INTERVAL_MS;
        saved.notified_at_unix_ms = Some(NOW - HOUR_MS);
        scratch.save(&saved);
        let notice = run(&scratch, "0.2.1", NOW, latest_0_3_1).expect("0.3.1 is new");
        assert!(notice.contains("rocm-cli 0.3.1 is available"), "{notice}");
        // The same latest version keeps its notice timestamp across a refresh.
        let mut saved = record("0.2.1", "0.3.0", ReleaseStatus::Newer);
        saved.checked_at_unix_ms = NOW - CHECK_INTERVAL_MS;
        saved.notified_at_unix_ms = Some(NOW - HOUR_MS);
        scratch.save(&saved);
        assert_eq!(run(&scratch, "0.2.1", NOW, latest_0_3_0), None);
    }

    #[test]
    fn rocm_update_refreshing_the_record_does_not_swallow_the_notice() {
        let scratch = Scratch::new("update-refresh");
        let line = report_line_with(
            &scratch.path,
            Some(&version("0.2.1")),
            NOW,
            latest_0_3_0,
            "u",
        );
        assert!(line.contains("cli_release=newer"), "{line}");
        assert_eq!(scratch.record().unwrap().notified_at_unix_ms, None);
        assert!(run(&scratch, "0.2.1", NOW + HOUR_MS, latest_0_3_0).is_some());
    }

    // ---- `rocm update`'s line ----

    #[test]
    fn the_report_line_names_each_outcome_without_a_status_token() {
        let cases = [
            (
                latest_0_3_0 as Fetcher,
                "0.2.1",
                "cli: installed=0.2.1 latest=0.3.0 cli_release=newer reason=",
            ),
            (
                latest_0_3_0,
                "0.3.0",
                "cli: installed=0.3.0 latest=0.3.0 cli_release=current reason=",
            ),
            (
                latest_0_2_0,
                "0.3.0",
                "cli: installed=0.3.0 latest=0.2.0 cli_release=ahead reason=",
            ),
            (
                offline,
                "0.3.0",
                "cli: installed=0.3.0 cli_release=unknown reason=could not check",
            ),
        ];
        let mut lines = vec![render_report_line("0.0.0-dev", None)];
        for (fetcher, running, expected) in cases {
            let scratch = Scratch::new("report");
            let line = report_line_with(&scratch.path, Some(&version(running)), NOW, fetcher, "u");
            assert!(line.starts_with(expected), "{line}");
            lines.push(line);
        }
        // `rocmd`'s update watcher reads these tokens anywhere in the output as
        // a ROCm runtime update (`update_output_reports_update_available`).
        for line in lines {
            assert!(!line.contains('\n'), "{line}");
            for token in line.split_whitespace() {
                assert!(!token.starts_with("status="), "{line}");
                assert_ne!(token, "update_available=true", "{line}");
            }
        }
    }

    #[test]
    fn the_report_line_reuses_a_fresh_record_without_fetching() {
        fn must_not_fetch(_: &str, _: Duration) -> Result<LatestRelease> {
            panic!("a fresh record must not be fetched again")
        }
        let scratch = Scratch::new("report-fresh");
        scratch.save(&record("0.2.1", "0.3.0", ReleaseStatus::Newer));
        let line = report_line_with(
            &scratch.path,
            Some(&version("0.2.1")),
            NOW,
            must_not_fetch,
            "u",
        );
        assert!(line.contains("cli_release=newer"), "{line}");
    }

    // ---- update advice ----

    #[test]
    fn installer_managed_binaries_in_the_default_directory_get_the_plain_installer() {
        let home = Path::new("/home/me");
        assert_eq!(
            update_advice(
                Some(Path::new("/home/me/.local/bin")),
                Some(home),
                false,
                true
            ),
            UpdateAdvice::Installer(format!("{INSTALL_SH_FETCH} | sh"))
        );
        assert_eq!(
            update_advice(
                Some(Path::new(r"C:\Users\Me\.local\bin")),
                Some(Path::new(r"C:\Users\me")),
                true,
                true
            ),
            UpdateAdvice::Installer(format!("{INSTALL_PS1_FETCH} | iex"))
        );
    }

    #[test]
    fn a_custom_install_directory_is_passed_to_the_installer() {
        let home = Path::new("/home/me");
        assert_eq!(
            update_advice(
                Some(Path::new("/opt/rocm cli/bin")),
                Some(home),
                false,
                true
            ),
            UpdateAdvice::Installer(format!(
                "{INSTALL_SH_FETCH} | ROCM_CLI_INSTALL_DIR='/opt/rocm cli/bin' sh"
            ))
        );
        assert_eq!(
            update_advice(
                Some(Path::new(r"D:\tools\it's")),
                Some(Path::new(r"C:\Users\me")),
                true,
                true
            ),
            UpdateAdvice::Installer(format!(
                "$env:ROCM_CLI_INSTALL_DIR = 'D:\\tools\\it''s'; {INSTALL_PS1_FETCH} | iex"
            ))
        );
    }

    #[test]
    fn a_binary_the_installer_did_not_place_gets_the_release_notes_only() {
        let home = Path::new("/home/me");
        let advice = update_advice(
            Some(Path::new("/home/me/.local/bin")),
            Some(home),
            false,
            false,
        );
        assert_eq!(advice, UpdateAdvice::ReleaseNotesOnly);
        let notice =
            render_notice(&record("0.2.1", "0.3.0", ReleaseStatus::Newer), &advice).unwrap();
        assert_eq!(
            notice,
            "rocm: rocm-cli 0.3.0 is available; this is 0.2.1.\n  \
             Release notes: https://github.com/ROCm/rocm-cli/releases/tag/v0.3.0\n"
        );
        // A directory that would drive the terminal is not offered either.
        assert_eq!(
            update_advice(Some(Path::new("/opt/\u{1b}[2Jx")), Some(home), false, true),
            UpdateAdvice::ReleaseNotesOnly
        );
    }

    #[test]
    fn installer_commands_match_the_readme() {
        // Read at run time rather than with `include_str!`: an embedded file
        // counts as binary output to xtask's ASCII contract, and README.md is
        // not ASCII.
        let readme_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("README.md");
        let readme = fs::read_to_string(&readme_path)
            .unwrap_or_else(|err| panic!("reading {}: {err}", readme_path.display()));
        for command in [
            installer_command(false, None),
            installer_command(true, None),
        ] {
            assert!(
                readme.lines().any(|line| line.trim() == command),
                "README.md has no line `{command}`"
            );
        }
    }
}
