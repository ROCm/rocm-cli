// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm install sdk --dry-run` plan, run and read the way the two SDK
//! probes need it: [`crate::nightly_canary`] and [`crate::vllm_route_check`] each
//! resolve an unpinned install for a channel and family and judge the plan it
//! prints. Nothing is installed and no GPU is needed.
//!
//! The plan is `key: value` lines under an unindented `sdk install` header.
//! [`plan_lines`] reads them; the keys the probes read are printed by
//! `render_canonical_provenance` in `apps/rocm/src/therock.rs` and by
//! `write_wheel_plan` in `apps/rocm/src/therock/wheel_plan.rs`, and
//! `the_plan_keys_the_probes_read_are_still_printed` fails when either stops
//! printing one.
//!
//! [`run`] is bounded: a dry run that outlives its deadline is killed, so a
//! resolver that hangs on an index costs one failed probe and not the CI job's own
//! timeout. It reports how the run ended as a [`DryRun`], and leaves what that
//! means to the probe: the canary counts every outcome but a plan as a failure of
//! that family, the vLLM check counts it as a check that could not run.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;

use crate::smoke::{OutputPipe, exit_code_text};

/// How long one dry run may take, as the scripts this replaced allowed.
pub(crate) const DRY_RUN_TIMEOUT: Duration = Duration::from_mins(5);

/// How often a running dry run is polled against its deadline.
const POLL: Duration = Duration::from_millis(20);

/// How many closing lines of a failed run's output a failure names.
const TAIL_LINES: usize = 3;

/// A probe's exit status. The probes tell a finding (1) from a check that could
/// not run (2), and the vLLM workflow turns only the first into a warning, so
/// `main` exits with the status an error of this type carries, without
/// printing it: the probe has already printed what it has to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExitWith(pub(crate) u8);

impl fmt::Display for ExitWith {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exit status {}", self.0)
    }
}

impl std::error::Error for ExitWith {}

/// How one `rocm install sdk --dry-run` ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DryRun {
    /// It exited 0: its standard output, the plan.
    Plan(String),
    /// `rocm` could not be started or waited for: the whole message.
    CannotRun(String),
    /// It did not finish within the deadline and was killed.
    TimedOut(Duration),
    /// It exited non-zero: the exit code (negated signal number when a signal
    /// killed it) and the closing lines of its standard error, or of its
    /// standard output when it wrote none to standard error.
    Failed { code: String, tail: String },
}

impl DryRun {
    /// The plan, or why there is none, prefixed with `label` (the probe's name for
    /// what it resolved, such as a family or `channel/family`).
    pub(crate) fn into_plan(self, label: &str) -> Result<String, String> {
        match self {
            Self::Plan(plan) => Ok(plan),
            Self::CannotRun(message) => Err(format!("{label}: {message}")),
            Self::TimedOut(timeout) => Err(format!(
                "{label}: dry run did not finish in {}s",
                timeout.as_secs()
            )),
            Self::Failed { code, tail } => Err(format!("{label}: dry run failed ({code}): {tail}")),
        }
    }
}

/// Resolve the SDK an unpinned install picks for `channel` and `family`, giving
/// up on it after `timeout`.
///
/// Standard input is closed rather than inherited, so a dry run can never wait for
/// the caller's terminal. A process the dry run started and left behind is not
/// killed (the standard library can only kill the child itself), but a probe does
/// not wait for it past the deadline either.
pub(crate) fn run(rocm: &Path, channel: &str, family: &str, timeout: Duration) -> DryRun {
    let started = Instant::now();
    let spawned = Command::new(rocm)
        .args(["install", "sdk", "--channel", channel, "--family", family])
        .arg("--dry-run")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            return DryRun::CannotRun(format!("cannot run {}: {error}", rocm.display()));
        }
    };
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return DryRun::CannotRun(format!(
            "cannot run {}: it was started without piped output",
            rocm.display()
        ));
    };
    let (stdout, stderr) = (OutputPipe::read(stdout), OutputPipe::read(stderr));

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return DryRun::CannotRun(format!("cannot wait for {}: {error}", rocm.display()));
            }
        }
        if started.elapsed() >= timeout {
            // Best effort: the child may have exited between the poll and here.
            let _ = child.kill();
            let _ = child.wait();
            return DryRun::TimedOut(timeout);
        }
        std::thread::sleep(POLL);
    };
    // The child has exited, but a process it started can still hold the pipes
    // open; wait for them only until the same deadline.
    while !(stdout.closed() && stderr.closed()) {
        if started.elapsed() >= timeout {
            return DryRun::TimedOut(timeout);
        }
        std::thread::sleep(POLL);
    }

    let (stdout, stderr) = (stdout.text(), stderr.text());
    if status.success() {
        return DryRun::Plan(stdout);
    }
    let said = if stderr.is_empty() { &stdout } else { &stderr };
    DryRun::Failed {
        code: exit_code_text(&status),
        tail: failure_tail(said),
    }
}

/// The closing lines of what a failed run said, joined with ` | `. Only the whole
/// text is trimmed: a line keeps its own trailing blanks, as it did under the
/// script's `strip().splitlines()`, so a line a program ended with a blank is named
/// with it on every host.
fn failure_tail(said: &str) -> String {
    let lines: Vec<&str> = said.trim().lines().collect();
    lines[lines.len().saturating_sub(TAIL_LINES)..].join(" | ")
}

/// Every `key: value` line of a plan, in order: an indented lowercase key, a colon,
/// a space and a value with no trailing blanks. Unindented lines (the
/// `sdk install` header) and a key with no value are not plan lines.
pub(crate) fn plan_lines(output: &str) -> Vec<(String, String)> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `plan_lines_reads_indented_key_value_lines_only` compiles it on every test run"
    )]
    static LINE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\s+([a-z_]+): (.*\S)\s*$").expect("static pattern"));
    output
        .lines()
        .filter_map(|line| {
            let caps = LINE.captures(line)?;
            Some((caps[1].to_string(), caps[2].to_string()))
        })
        .collect()
}

/// A plan as a map: when a key is printed more than once, its first line wins.
pub(crate) fn plan_map(output: &str) -> BTreeMap<String, String> {
    let mut plan = BTreeMap::new();
    for (key, value) in plan_lines(output) {
        plan.entry(key).or_insert(value);
    }
    plan
}

/// A stand-in `rocm` for the tests of the probes that run one.
#[cfg(test)]
pub(crate) mod test_support {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};

    /// A stand-in `rocm`: what it writes to each stream, whether it first writes
    /// the arguments it was given to standard output, how long it then sleeps,
    /// the file it creates once it has slept (so a test can tell a run that was
    /// killed from one that was only abandoned) and the status it exits with.
    #[derive(Default)]
    pub(crate) struct Fake<'a> {
        pub(crate) stdout: &'a [&'a str],
        pub(crate) stderr: &'a [&'a str],
        pub(crate) echo_args: bool,
        pub(crate) sleep_secs: u32,
        pub(crate) marker: Option<&'a Path>,
        pub(crate) exit: u8,
    }

    /// The stand-in as a POSIX shell script. Rendered on every host so a test can
    /// read it anywhere, written out only on Unix.
    pub(crate) fn shell_script(fake: &Fake<'_>) -> String {
        let mut script = String::from("#!/bin/sh\n");
        if fake.echo_args {
            script.push_str("echo \"args: $*\"\n");
        }
        for line in fake.stdout {
            let _ = writeln!(script, "echo '{line}'");
        }
        for line in fake.stderr {
            let _ = writeln!(script, "echo '{line}' >&2");
        }
        if fake.sleep_secs > 0 {
            let _ = writeln!(script, "sleep {}", fake.sleep_secs);
        }
        if let Some(marker) = fake.marker {
            let _ = writeln!(script, "touch '{}'", marker.display());
        }
        let _ = writeln!(script, "exit {}", fake.exit);
        script
    }

    /// The stand-in as a Windows batch file. Rendered on every host so a test can
    /// read it anywhere, written out only on Windows.
    ///
    /// `cmd` echoes everything after `echo ` up to the end of the line or the
    /// redirection operator, and a blank before the operator is part of the text:
    /// `echo two 1>&2` writes `two ` and a line break. The redirection therefore
    /// comes first, `>&2 echo two`, and writes exactly `two`.
    pub(crate) fn batch_script(fake: &Fake<'_>) -> String {
        let mut script = String::from("@echo off\r\n");
        if fake.echo_args {
            script.push_str("echo args: %*\r\n");
        }
        for line in fake.stdout {
            script.extend(["echo ", line, "\r\n"]);
        }
        for line in fake.stderr {
            script.extend([">&2 echo ", line, "\r\n"]);
        }
        if fake.sleep_secs > 0 {
            let pings = (fake.sleep_secs + 1).to_string();
            script.extend(["ping -n ", &pings, " 127.0.0.1 >nul\r\n"]);
        }
        if let Some(marker) = fake.marker {
            script.extend(["echo done> \"", &marker.display().to_string(), "\"\r\n"]);
        }
        script.extend(["exit /b ", &fake.exit.to_string(), "\r\n"]);
        script
    }

    /// Write `fake` into `dir` as a script this host can run: a shell script on
    /// Unix and a batch file on Windows.
    pub(crate) fn fake_rocm(dir: &Path, fake: &Fake<'_>) -> PathBuf {
        #[cfg(unix)]
        {
            let path = dir.join("rocm");
            rocm_core::fake_executable::write_fake_executable(&path, shell_script(fake))
                .expect("write the stand-in rocm");
            path
        }
        #[cfg(windows)]
        {
            let path = dir.join("rocm.cmd");
            std::fs::write(&path, batch_script(fake)).expect("write the stand-in rocm");
            path
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use super::test_support::{Fake, batch_script, fake_rocm, shell_script};
    use super::*;

    const SAMPLE_PLAN: &str = "sdk install\n  channel: nightly\n  index_url: https://example.test/whl\n  \
         selected_rocm_version: 10.3.0a20261101\n  mode: dry-run\n";

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    fn dry_run(fake: &Fake<'_>, timeout: Duration) -> DryRun {
        let dir = tempfile::tempdir().expect("scratch directory");
        let rocm = fake_rocm(dir.path(), fake);
        run(&rocm, "nightly", "gfx942", timeout)
    }

    #[test]
    fn plan_lines_reads_indented_key_value_lines_only() {
        assert_eq!(
            plan_lines(SAMPLE_PLAN),
            [
                ("channel", "nightly"),
                ("index_url", "https://example.test/whl"),
                ("selected_rocm_version", "10.3.0a20261101"),
                ("mode", "dry-run"),
            ]
            .map(|(key, value)| (key.to_string(), value.to_string()))
        );
        // Not plan lines: no indentation, an uppercase key, no space after the
        // colon, and a key with nothing after it.
        let not_lines =
            "channel: nightly\n  Channel: nightly\n  channel:nightly\n  channel: \n  channel:";
        assert!(plan_lines(not_lines).is_empty());
        // The value keeps its inner blanks and loses the trailing ones, and a
        // Windows line ending is not part of it.
        assert_eq!(
            plan_lines("  package_specs: a b  c  \r\n"),
            [("package_specs".to_string(), "a b  c".to_string())]
        );
    }

    #[test]
    fn the_first_line_wins_when_a_key_is_printed_twice() {
        let plan = plan_map("  channel: first\n  channel: second\n  mode: dry-run\n");
        assert_eq!(plan.get("channel").map(String::as_str), Some("first"));
        assert_eq!(plan.len(), 2);
    }

    #[test]
    fn a_successful_dry_run_is_its_standard_output_and_gets_the_arguments_asked_for() {
        let outcome = dry_run(
            &Fake {
                stdout: &["  selected_rocm_version: 10.1.0"],
                stderr: &["noise on standard error"],
                echo_args: true,
                ..Fake::default()
            },
            DRY_RUN_TIMEOUT,
        );
        let DryRun::Plan(plan) = outcome else {
            panic!("expected a plan, got {outcome:?}");
        };
        assert!(
            plan.contains("args: install sdk --channel nightly --family gfx942 --dry-run"),
            "{plan}"
        );
        assert!(plan.contains("selected_rocm_version: 10.1.0"), "{plan}");
        assert!(
            !plan.contains("noise"),
            "standard error is not the plan: {plan}"
        );
    }

    #[test]
    fn a_failed_dry_run_names_its_exit_code_and_the_closing_lines_of_standard_error() {
        let outcome = dry_run(
            &Fake {
                stdout: &["on standard output"],
                stderr: &["one", "two", "three", "four"],
                exit: 3,
                ..Fake::default()
            },
            DRY_RUN_TIMEOUT,
        );
        assert_eq!(
            outcome,
            DryRun::Failed {
                code: "3".to_string(),
                tail: "two | three | four".to_string(),
            }
        );
        // With nothing on standard error the standard output is what it said.
        let outcome = dry_run(
            &Fake {
                stdout: &["only", "output"],
                exit: 2,
                ..Fake::default()
            },
            DRY_RUN_TIMEOUT,
        );
        assert_eq!(
            outcome,
            DryRun::Failed {
                code: "2".to_string(),
                tail: "only | output".to_string(),
            }
        );
    }

    /// The script trimmed the whole text and split it into lines, so a line that
    /// ends in a blank is named with it. Its Python gives the same on the same
    /// bytes (`" | ".join(text.strip().splitlines()[-3:])`), whatever host wrote
    /// them: the first case is what a Windows batch file's `echo two 1>&2` writes.
    #[test]
    fn the_closing_lines_keep_their_own_trailing_blanks_whichever_host_wrote_them() {
        assert_eq!(
            failure_tail("one \r\ntwo \r\nthree \r\nfour \r\n"),
            "two  | three  | four"
        );
        assert_eq!(
            failure_tail("one \ntwo \nthree \nfour \n"),
            "two  | three  | four"
        );
        // The same lines without the blank, the Unix stand-in's bytes and the
        // Windows stand-in's once it writes none.
        for said in ["one\ntwo\nthree\nfour\n", "one\r\ntwo\r\nthree\r\nfour\r\n"] {
            assert_eq!(failure_tail(said), "two | three | four", "{said:?}");
        }
        // Only the whole text is trimmed: blanks around it go, the line count
        // and the order stay.
        assert_eq!(failure_tail("\n\n  a\nb\n\n"), "a | b");
        assert_eq!(failure_tail("only\n"), "only");
        assert_eq!(failure_tail(""), "");
    }

    /// The Windows stand-in must write exactly the lines it is given: `cmd`
    /// keeps a blank that stands between `echo text` and a redirection, so a
    /// stderr line written as `echo two 1>&2` is `two ` and no longer matches what
    /// the Unix stand-in writes for it. Rendered on every host, so this holds on a
    /// host that cannot run the batch file.
    #[test]
    fn the_windows_stand_in_writes_exactly_the_lines_it_is_given() {
        let script = batch_script(&Fake {
            stdout: &["  selected_rocm_version: 10.1.0"],
            stderr: &["one", "two"],
            echo_args: true,
            sleep_secs: 1,
            exit: 3,
            ..Fake::default()
        });
        assert!(script.contains(">&2 echo two\r\n"), "{script:?}");
        assert!(
            script.contains("echo   selected_rocm_version: 10.1.0\r\n"),
            "{script:?}"
        );
        for line in script.split("\r\n").filter(|line| line.contains("echo")) {
            assert!(
                !line.contains(" >") && !line.contains(" 1>"),
                "a blank before a redirection is part of what `cmd` echoes: {line:?}"
            );
        }
        assert!(script.ends_with("exit /b 3\r\n"), "{script:?}");
    }

    #[test]
    fn the_unix_stand_in_writes_the_lines_it_is_given_to_the_stream_asked_for() {
        let script = shell_script(&Fake {
            stdout: &["  selected_rocm_version: 10.1.0"],
            stderr: &["two"],
            exit: 3,
            ..Fake::default()
        });
        assert_eq!(
            script,
            "#!/bin/sh\necho '  selected_rocm_version: 10.1.0'\necho 'two' >&2\nexit 3\n"
        );
    }

    #[test]
    fn a_dry_run_that_outlives_its_deadline_is_killed_and_reported() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let marker = dir.path().join("finished");
        let rocm = fake_rocm(
            dir.path(),
            &Fake {
                stdout: &["  selected_rocm_version: 10.1.0"],
                sleep_secs: 2,
                marker: Some(&marker),
                ..Fake::default()
            },
        );
        let outcome = run(&rocm, "nightly", "gfx942", Duration::from_secs(1));
        assert_eq!(outcome, DryRun::TimedOut(Duration::from_secs(1)));
        // Past the moment the stand-in would have finished: a run that was killed
        // never gets to create its marker, one that was only given up on does.
        std::thread::sleep(Duration::from_secs(3));
        assert!(!marker.exists(), "the run was abandoned, not killed");
    }

    #[test]
    fn a_dry_run_that_finishes_inside_its_deadline_is_not_cut_short() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let marker = dir.path().join("finished");
        let rocm = fake_rocm(
            dir.path(),
            &Fake {
                stdout: &["  selected_rocm_version: 10.1.0"],
                sleep_secs: 1,
                marker: Some(&marker),
                ..Fake::default()
            },
        );
        let outcome = run(&rocm, "nightly", "gfx942", Duration::from_mins(1));
        assert!(matches!(outcome, DryRun::Plan(_)), "{outcome:?}");
        assert!(marker.exists(), "the stand-in ran to its end");
    }

    /// A dry run that exits but leaves a process of its own holding its output is
    /// not waited for past the deadline. The leftover process is written as a
    /// shell background job, so this runs on Unix only.
    #[cfg(unix)]
    #[test]
    fn a_process_the_dry_run_left_holding_its_output_is_not_waited_for() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let rocm = dir.path().join("rocm");
        rocm_core::fake_executable::write_fake_executable(
            &rocm,
            "#!/bin/sh\necho '  selected_rocm_version: 10.1.0'\nsleep 6 &\nexit 0\n",
        )
        .expect("write the stand-in rocm");
        let started = Instant::now();
        let outcome = run(&rocm, "nightly", "gfx942", Duration::from_secs(1));
        assert_eq!(outcome, DryRun::TimedOut(Duration::from_secs(1)));
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "the leftover process was waited for: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_rocm_that_cannot_be_started_is_reported_not_a_panic() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let missing = dir.path().join("no-such-rocm");
        let outcome = run(&missing, "release", "gfx950", DRY_RUN_TIMEOUT);
        let DryRun::CannotRun(message) = outcome else {
            panic!("expected CannotRun, got {outcome:?}");
        };
        assert!(
            message.contains("cannot run") && message.contains("no-such-rocm"),
            "{message}"
        );
    }

    #[test]
    fn every_outcome_but_a_plan_becomes_a_labelled_problem() {
        assert_eq!(
            DryRun::Plan("plan".to_string()).into_plan("nightly/gfx942"),
            Ok("plan".to_string())
        );
        assert_eq!(
            DryRun::CannotRun("cannot run rocm: gone".to_string()).into_plan("gfx942"),
            Err("gfx942: cannot run rocm: gone".to_string())
        );
        assert_eq!(
            DryRun::TimedOut(Duration::from_mins(5)).into_plan("gfx942"),
            Err("gfx942: dry run did not finish in 300s".to_string())
        );
        assert_eq!(
            DryRun::Failed {
                code: "3".to_string(),
                tail: "a | b".to_string(),
            }
            .into_plan("gfx942"),
            Err("gfx942: dry run failed (3): a | b".to_string())
        );
    }

    /// The probes read these keys, and the CLI prints them from two functions
    /// in two files: the check holds each key to the line that prints it, so a
    /// renamed key cannot turn every probe into "the plan has no ... line".
    #[test]
    fn the_plan_keys_the_probes_read_are_still_printed() {
        let provenance = fs::read_to_string(repo_root().join("apps/rocm/src/therock.rs"))
            .expect("read the provenance printer");
        for line in [
            r#""  channel: {}""#,
            r#""  canonical_source: {source_url}""#,
            r#""  selected_rocm_version: {version}""#,
            r#""  source_layout_generation: {layout_generation}""#,
        ] {
            assert!(
                provenance.contains(line),
                "apps/rocm/src/therock.rs no longer prints {line}"
            );
        }
        let wheel_plan =
            fs::read_to_string(repo_root().join("apps/rocm/src/therock/wheel_plan.rs"))
                .expect("read the wheel plan printer");
        for line in [r#""  index_url: {}""#, r#""  package_specs: {}""#] {
            assert!(
                wheel_plan.contains(line),
                "apps/rocm/src/therock/wheel_plan.rs no longer prints {line}"
            );
        }
    }
}
