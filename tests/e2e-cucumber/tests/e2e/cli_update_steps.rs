// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `cli_update.feature`: the notice of a newer rocm-cli release, and
//! `rocm update`'s `cli:` line. Mock lane.
//!
//! Each Given sets up three things, and every When applies them:
//!
//! - a loopback stand-in for the GitHub "latest release" API that answers
//!   `v0.3.0` and counts its requests ([`CliRelease::requests`]), or a closed
//!   port for the unreachable case. A request count of zero is how a scenario
//!   shows the CLI did not look a release up; the record file under the
//!   scenario's own cache folder is how it shows what the CLI concluded;
//! - the release the binary counts as and where it looks the latest one up,
//!   through the `e2e-test-hooks` build's `ROCM_CLI_RELEASE_CHECK_*_OVERRIDE`
//!   variables on `world.command_env` (overriding the non-version
//!   `E2eWorld::isolate_env` gives every scenario, which makes the binary count
//!   as no release), with a per-scenario
//!   `ROCM_CLI_CACHE_DIR` so a lane's shared cache cannot carry one scenario's
//!   record into another;
//! - an installed copy of the binary under test in the scenario's
//!   `~/.local/bin` (the installer's default folder; `HOME` is the PTY's
//!   isolated one) with the installer's `.rocm-cli-manifest` beside it, so the
//!   notice names the installer as it does for an installed release. The binary
//!   under `target/` has no manifest and would only name the release notes.
//!
//! "In a terminal" is a pseudo-terminal ([`TuiSession`]) running `rocm version`,
//! which needs no GPU and no network. The startup-check opt-out is removed from
//! the environment the child inherits, so a developer's or lane's own setting
//! cannot decide a scenario; cli-update-04 sets it on purpose.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::response::Json;
use axum::routing::get;
use cucumber::{given, then, when};
use e2e_cucumber::http_server::{self, ServerHandle};
use serde_json::Value;

use crate::E2eWorld;
use crate::e2e::tui_driver::{TuiSession, default_timeout};

/// The latest published release the stand-in answers with.
const LATEST_TAG: &str = "v0.3.0";
const LATEST: &str = "0.3.0";
/// The release a user "on an older release" runs.
const OLDER: &str = "0.2.1";
const RELEASE_NOTES_URL: &str = "https://github.com/ROCm/rocm-cli/releases/tag/v0.3.0";
const RELEASE_PATH: &str = "/repos/ROCm/rocm-cli/releases/latest";
const VERSION_OVERRIDE: &str = "ROCM_CLI_RELEASE_CHECK_VERSION_OVERRIDE";
const URL_OVERRIDE: &str = "ROCM_CLI_RELEASE_CHECK_URL_OVERRIDE";
const OPT_OUT: &str = "ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK";
/// Where the CLI keeps the check, under its cache folder.
const RECORD_FILE: &str = "cli-release-check.json";
const MANIFEST_FILE: &str = ".rocm-cli-manifest";
/// What the installer prints to re-run it with its default folder, as README.md
/// gives it (held equal by `installer_commands_match_the_readme` in
/// `apps/rocm/src/cli_release_check.rs`). The scenarios that show the notice are
/// Linux-only, so this is the `install.sh` form.
const INSTALLER_COMMAND: &str =
    "curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh";
/// The default folder `install.sh` installs into, as it spells it. Read from
/// the script so the notice's "re-run the installer" is checked against the
/// folder that command would actually replace.
const INSTALL_SH: &str = include_str!("../../../../install.sh");
const INSTALL_SH_DEFAULT_DIR: &str = "INSTALL_DIR=\"${ROCM_CLI_INSTALL_DIR:-${HOME}/.local/bin}\"";

/// The release a `cli-update` scenario set up; see the module docs.
#[derive(Debug)]
pub struct CliRelease {
    /// `None` for the unreachable source. Held so it keeps answering.
    _server: Option<ServerHandle>,
    requests: Arc<AtomicUsize>,
    /// The installed copy of the binary under test.
    installed: PathBuf,
    /// The `ROCM_CLI_CACHE_DIR` every run in this scenario uses.
    cache_dir: PathBuf,
    /// The source's request count and the saved record when the last When
    /// step began, for the steps about what that command did "again".
    requests_before: usize,
    record_before: Option<Value>,
}

impl CliRelease {
    fn requests(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }

    fn record(&self) -> Option<Value> {
        let text = std::fs::read_to_string(self.cache_dir.join(RECORD_FILE)).ok()?;
        Some(
            serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("the saved release check is not JSON: {e}\n{text}")),
        )
    }
}

const fn release(world: &E2eWorld) -> &CliRelease {
    world
        .cli_release
        .as_ref()
        .expect("no rocm-cli release was set up by a Given step")
}

enum Source {
    Serving,
    Unreachable,
}

fn serve_latest_release(requests: Arc<AtomicUsize>) -> ServerHandle {
    let app = Router::new().route(
        RELEASE_PATH,
        get(move || {
            let requests = Arc::clone(&requests);
            async move {
                requests.fetch_add(1, Ordering::SeqCst);
                Json(serde_json::json!({
                    "tag_name": LATEST_TAG,
                    "prerelease": false,
                    "html_url": RELEASE_NOTES_URL,
                }))
            }
        }),
    );
    http_server::spawn_on_own_thread(app)
}

/// A loopback URL nothing listens on: bound to learn a free port, then closed.
fn unreachable_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
    let port = listener.local_addr().expect("loopback address").port();
    drop(listener);
    format!("http://127.0.0.1:{port}{RELEASE_PATH}")
}

/// The binary under test as a file path: `ROCM_CLI_BINARY` may name it bare,
/// to be found on `PATH`.
fn binary_under_test() -> PathBuf {
    let binary = PathBuf::from(crate::rocm_binary());
    if binary.components().count() > 1 || binary.is_file() {
        return binary;
    }
    let name = format!("{}{}", binary.display(), std::env::consts::EXE_SUFFIX);
    std::env::var_os("PATH")
        .and_then(|path| {
            std::env::split_paths(&path)
                .map(|dir| dir.join(&name))
                .find(|candidate| candidate.is_file())
        })
        .unwrap_or_else(|| panic!("cannot find the binary under test {name:?} on PATH"))
}

/// Install a copy of the binary under test into `bin_dir` the way the installer
/// leaves it: the binary plus a manifest listing it.
fn install_release_copy(bin_dir: &Path) -> PathBuf {
    std::fs::create_dir_all(bin_dir)
        .unwrap_or_else(|e| panic!("failed to create {}: {e}", bin_dir.display()));
    let source = binary_under_test();
    let installed = bin_dir.join(format!("rocm{}", std::env::consts::EXE_SUFFIX));
    // A hard link costs nothing and holds no write fd; a copy is the fallback
    // when the scenario's folder is on another filesystem than the build.
    if std::fs::hard_link(&source, &installed).is_err() {
        let bytes = std::fs::read(&source)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", source.display()));
        rocm_core::fake_executable::write_fake_executable(&installed, bytes).unwrap_or_else(|e| {
            panic!("failed to install {}: {e}", installed.display());
        });
    }
    std::fs::write(
        bin_dir.join(MANIFEST_FILE),
        format!("{}\n", installed.display()),
    )
    .expect("failed to write the installer manifest");
    installed
}

fn set_up_release(world: &mut E2eWorld, running: &str, source: Source) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .to_path_buf();
    let requests = Arc::new(AtomicUsize::new(0));
    let (server, url) = match source {
        Source::Serving => {
            let server = serve_latest_release(Arc::clone(&requests));
            let url = server
                .url()
                .join(RELEASE_PATH.trim_start_matches('/'))
                .expect("release path is a valid URL path")
                .to_string();
            (Some(server), url)
        }
        Source::Unreachable => (None, unreachable_url()),
    };
    let cache_dir = root.join("cli-release-cache");
    std::fs::create_dir_all(&cache_dir).expect("failed to create the scenario's cache dir");
    // `pty_env` points the terminal's `HOME` here.
    let home = root.join("home");
    let installed = install_release_copy(&home.join(".local").join("bin"));
    if cfg!(windows) {
        world
            .command_env
            .push(("USERPROFILE", home.into_os_string()));
    }
    world.command_env.push((VERSION_OVERRIDE, running.into()));
    world.command_env.push((URL_OVERRIDE, url.into()));
    world
        .command_env
        .push(("ROCM_CLI_CACHE_DIR", cache_dir.clone().into_os_string()));
    world.cli_release = Some(CliRelease {
        _server: server,
        requests,
        installed,
        cache_dir,
        requests_before: 0,
        record_before: None,
    });
}

/// Run the installed release under a pseudo-terminal until it exits, keeping
/// the final screen as `cli_output`.
async fn run_in_terminal(world: &mut E2eWorld, args: &[&str]) {
    let release = world
        .cli_release
        .as_mut()
        .expect("no rocm-cli release was set up by a Given step");
    release.requests_before = release.requests();
    release.record_before = release.record();
    let installed = release.installed.clone();
    let mut session =
        TuiSession::spawn_binary_without_inherited(world, &installed, args, &[], &[OPT_OUT])
            .unwrap_or_else(|e| panic!("failed to start `rocm {}`: {e}", args.join(" ")));
    let rc = session
        .wait_for_exit_code(default_timeout())
        .await
        .unwrap_or_else(|e| panic!("`rocm {}` did not finish: {e}", args.join(" ")));
    world.cli_output = Some(session.screen_text());
    world.cli_stderr = None;
    world.cli_rc = Some(rc);
}

/// Run the installed release with its output piped, as a script would, with
/// `extra` set on top of the scenario's environment.
fn run_piped(world: &E2eWorld, args: &[&str], extra: &[(&str, &str)]) -> (String, String, i32) {
    let installed = &release(world).installed;
    let mut cmd = std::process::Command::new(installed);
    cmd.args(args);
    cmd.env_remove(OPT_OUT);
    world.isolate_cmd(&mut cmd);
    for (key, value) in &world.command_env {
        cmd.env(key, value);
    }
    for (key, value) in extra {
        cmd.env(key, value);
    }
    let output = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", installed.display()));
    let rc = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    crate::record_command(world.current_scenario.as_deref(), args, rc, &stdout);
    (
        stdout,
        String::from_utf8_lossy(&output.stderr).to_string(),
        rc,
    )
}

fn lines(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .collect()
}

/// The first line of the notice for this scenario's releases.
fn notice_headline(installed: &str) -> String {
    format!("rocm: rocm-cli {LATEST} is available; this is {installed}.")
}

/// Every line that could only come from the notice, whichever release it names.
fn notice_lines(text: &str) -> Vec<&str> {
    lines(text)
        .into_iter()
        .filter(|line| {
            line.contains("is available; this is")
                || line.contains("re-run the installer")
                || line.trim_start().starts_with("Release notes:")
        })
        .collect()
}

fn successful_output(world: &E2eWorld) -> String {
    let out = world
        .cli_output
        .clone()
        .expect("no command output recorded");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let rc = world.cli_rc.expect("no command rc recorded");
    assert_eq!(
        rc, 0,
        "expected the command to succeed, got rc={rc}:\n{out}\n{stderr}"
    );
    out
}

fn record_field<'a>(record: &'a Value, field: &str) -> Option<&'a str> {
    record.get(field).and_then(Value::as_str)
}

// ---- Given ----

#[given("a rocm-cli release older than the latest published release")]
async fn older_release(world: &mut E2eWorld) {
    set_up_release(world, OLDER, Source::Serving);
}

#[given("a rocm-cli release that matches the latest published release")]
async fn latest_release(world: &mut E2eWorld) {
    set_up_release(world, LATEST, Source::Serving);
}

#[given("a rocm-cli release whose release source cannot be reached")]
async fn unreachable_release_source(world: &mut E2eWorld) {
    set_up_release(world, OLDER, Source::Unreachable);
}

#[given("the user has turned off startup update checks")]
async fn startup_checks_turned_off(world: &mut E2eWorld) {
    world.command_env.push((OPT_OUT, "1".into()));
}

#[given("the user was told about the newer release a moment ago")]
async fn told_a_moment_ago(world: &mut E2eWorld) {
    run_in_terminal(world, &["version"]).await;
    let out = successful_output(world);
    let headline = notice_headline(OLDER);
    assert!(
        lines(&out).contains(&headline.as_str()),
        "the first command was meant to show the notice {headline:?}, got:\n{out}"
    );
    assert_eq!(
        release(world).requests(),
        1,
        "the first command looked the release up once"
    );
}

// ---- When ----

#[when("the user runs a command in a terminal")]
async fn runs_command_in_terminal(world: &mut E2eWorld) {
    run_in_terminal(world, &["version"]).await;
}

#[when("the user runs another command in a terminal")]
async fn runs_another_command_in_terminal(world: &mut E2eWorld) {
    run_in_terminal(world, &["version"]).await;
}

#[when("the user generates shell completions in a terminal")]
async fn generates_completions_in_terminal(world: &mut E2eWorld) {
    run_in_terminal(world, &["completions", "bash"]).await;
}

#[when("a script runs a command and captures its output")]
async fn script_captures_output(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = run_piped(world, &["version"], &[]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

// ---- Then ----

#[then("the user is told which newer release is available and which release they have")]
async fn told_newer_and_current(world: &mut E2eWorld) {
    let out = successful_output(world);
    let screen = lines(&out);
    let headline = notice_headline(OLDER);
    let notice_at = screen
        .iter()
        .position(|line| *line == headline)
        .unwrap_or_else(|| panic!("no notice line {headline:?} on the screen:\n{out}"));
    assert_eq!(
        notice_lines(&out)
            .iter()
            .filter(|line| line.contains("is available"))
            .count(),
        1,
        "the notice is shown once:\n{out}"
    );
    // After the command's own output, which it must not interrupt.
    let version_at = screen
        .iter()
        .position(|line| line.starts_with("rocm-cli "))
        .unwrap_or_else(|| panic!("`rocm version` printed nothing:\n{out}"));
    assert!(
        version_at < notice_at,
        "the notice came before the command's own output:\n{out}"
    );
    // What the notice says is what the CLI looked up and concluded.
    let release = release(world);
    assert_eq!(
        release.requests(),
        1,
        "the latest release was looked up once"
    );
    let record = release
        .record()
        .unwrap_or_else(|| panic!("the check saved no record:\n{out}"));
    assert_eq!(record_field(&record, "status"), Some("newer"), "{record}");
    assert_eq!(
        record_field(&record, "installed_version"),
        Some(OLDER),
        "{record}"
    );
    assert_eq!(
        record_field(&record, "latest_version"),
        Some(LATEST),
        "{record}"
    );
    assert!(
        record.get("notified_at_unix_ms").is_some_and(Value::is_u64),
        "a notice shown must be recorded as shown, or it would repeat: {record}"
    );
}

#[then("the user is told to re-run the installer to update")]
async fn told_to_rerun_installer(world: &mut E2eWorld) {
    let out = successful_output(world);
    let screen = lines(&out);
    let headline = notice_headline(OLDER);
    let notice_at = screen
        .iter()
        .position(|line| *line == headline)
        .unwrap_or_else(|| panic!("no notice line {headline:?} on the screen:\n{out}"));
    let advice = format!("  To update, re-run the installer: {INSTALLER_COMMAND}");
    let notes = format!("  Release notes: {RELEASE_NOTES_URL}");
    assert_eq!(
        screen.get(notice_at + 1..notice_at + 3),
        Some(&[advice.as_str(), notes.as_str()][..]),
        "the notice does not name the installer and the release notes:\n{out}"
    );
    // The command names no install folder, so it must be the one the installer
    // uses by default, and the release that ran must live there.
    assert!(
        INSTALL_SH
            .lines()
            .any(|line| line.trim() == INSTALL_SH_DEFAULT_DIR),
        "install.sh no longer defaults to ~/.local/bin, so re-running it as \
         advised would not replace this release"
    );
    let installed = &release(world).installed;
    let home = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("home");
    assert_eq!(
        installed.parent(),
        Some(home.join(".local").join("bin").as_path()),
        "the release that ran is not in the installer's default folder"
    );
}

#[then("the latest release was looked up")]
async fn latest_release_looked_up(world: &mut E2eWorld) {
    let out = successful_output(world);
    let release = release(world);
    assert_eq!(
        release.requests(),
        1,
        "the latest release was looked up once:\n{out}"
    );
    let record = release
        .record()
        .unwrap_or_else(|| panic!("the check saved no record:\n{out}"));
    assert_eq!(record_field(&record, "status"), Some("current"), "{record}");
    assert_eq!(
        record_field(&record, "latest_version"),
        Some(LATEST),
        "{record}"
    );
}

#[then("no update notice is shown")]
async fn no_notice_shown(world: &mut E2eWorld) {
    let out = successful_output(world);
    assert!(!lines(&out).is_empty(), "the command showed nothing at all");
    let notice = notice_lines(&out);
    assert!(
        notice.is_empty(),
        "an update notice was shown: {notice:?}\n{out}"
    );
}

#[then("no newer release is looked up")]
async fn no_release_looked_up(world: &mut E2eWorld) {
    let release = release(world);
    assert_eq!(release.requests(), 0, "the latest release was looked up");
    assert_eq!(release.record(), None, "a release check was saved");
}

#[then("no newer release is looked up again")]
async fn no_release_looked_up_again(world: &mut E2eWorld) {
    let release = release(world);
    assert_eq!(
        release.requests_before, 1,
        "the earlier command looked it up once"
    );
    assert_eq!(
        release.requests(),
        release.requests_before,
        "the latest release was looked up again"
    );
    assert!(
        release.record_before.is_some(),
        "the earlier check saved no record"
    );
    assert_eq!(
        release.record(),
        release.record_before,
        "the saved check changed although it was recent"
    );
}

#[then("the notice is not repeated")]
async fn notice_not_repeated(world: &mut E2eWorld) {
    let out = successful_output(world);
    assert!(
        lines(&out).iter().any(|line| line.starts_with("rocm-cli ")),
        "`rocm version` printed nothing:\n{out}"
    );
    let notice = notice_lines(&out);
    assert!(
        notice.is_empty(),
        "the notice was shown again: {notice:?}\n{out}"
    );
}

#[then("the output carries no update notice")]
async fn output_carries_no_notice(world: &mut E2eWorld) {
    let out = successful_output(world);
    let stderr = world.cli_stderr.clone().unwrap_or_default();
    assert!(
        lines(&out).iter().any(|line| line.starts_with("rocm-cli ")),
        "`rocm version` printed nothing:\n{out}"
    );
    for (stream, text) in [("stdout", &out), ("stderr", &stderr)] {
        let notice = notice_lines(text);
        assert!(
            notice.is_empty(),
            "{stream} carries an update notice: {notice:?}\n{text}"
        );
    }
}

#[then("the command succeeds with its usual output")]
async fn succeeds_with_usual_output(world: &mut E2eWorld) {
    let out = successful_output(world);
    // The usual output is what the same command prints with the check turned
    // off; it reaches no network then.
    let (usual_stdout, usual_stderr, rc) = run_piped(world, &["version"], &[(OPT_OUT, "1")]);
    assert_eq!(
        rc, 0,
        "the command fails even without the check:\n{usual_stderr}"
    );
    let mut usual = lines(&usual_stdout);
    usual.extend(lines(&usual_stderr));
    let mut shown = lines(&out);
    usual.sort_unstable();
    shown.sort_unstable();
    assert_eq!(
        shown, usual,
        "the terminal did not show exactly the command's usual output:\n{out}"
    );
    // …and the check did run and fail, rather than being skipped.
    let release = release(world);
    let record = release
        .record()
        .unwrap_or_else(|| panic!("the check saved no record, so it never ran:\n{out}"));
    assert_eq!(record_field(&record, "status"), Some("error"), "{record}");
}

#[then("no update notice or error about the check is shown")]
async fn no_notice_or_error(world: &mut E2eWorld) {
    let out = successful_output(world);
    let notice = notice_lines(&out);
    assert!(
        notice.is_empty(),
        "an update notice was shown: {notice:?}\n{out}"
    );
    for needle in [
        "127.0.0.1",
        "rocm-cli release",
        "could not check",
        "failed to query",
        "Error",
    ] {
        assert!(
            !out.contains(needle),
            "the failed check surfaced on the screen ({needle:?}):\n{out}"
        );
    }
}

#[then("the report names the latest rocm-cli release and says this one is older")]
async fn report_names_latest_release(world: &mut E2eWorld) {
    let out = successful_output(world);
    let expected = format!(
        "cli: installed={OLDER} latest={LATEST} cli_release=newer reason=a newer rocm-cli \
         release is published; re-run the rocm-cli installer to update (release notes: \
         {RELEASE_NOTES_URL})"
    );
    let line = out
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("cli:"))
        .unwrap_or_else(|| panic!("no `cli:` line in the update report:\n{out}"));
    assert_eq!(line, expected, "full output:\n{out}");
    let release = release(world);
    assert_eq!(
        release.requests(),
        1,
        "the latest release was looked up once"
    );
    let record = release
        .record()
        .unwrap_or_else(|| panic!("the check saved no record:\n{out}"));
    assert_eq!(record_field(&record, "status"), Some("newer"), "{record}");
    // The report is not the notice: reporting must not mark it shown.
    assert_eq!(record.get("notified_at_unix_ms"), None, "{record}");
}

#[then("the report does not claim a runtime update is available")]
async fn report_claims_no_runtime_update(world: &mut E2eWorld) {
    let out = successful_output(world);
    // `rocmd`'s update watcher reads these tokens anywhere in the report as a
    // ROCm runtime update.
    for token in out.split_whitespace() {
        assert!(
            token != "status=update_available" && token != "update_available=true",
            "the report claims an update is available ({token}):\n{out}"
        );
    }
    assert!(
        out.contains("managed runtimes: none"),
        "the report should say there are no runtimes to update:\n{out}"
    );
}
