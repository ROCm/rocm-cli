// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! [`WSL_REMOTE_PROBE`] run for real under `/bin/sh`, with stand-in programs as the
//! only things on `PATH`, so what the script prints for each way `rocminfo` can end
//! is pinned without `wsl.exe`. Shell scripts, so Linux tests; the parse side of
//! the same answers is in the modules of `wsl.rs` that run on every host.

use super::fact_probe_outcome_tests::{printf_of, utf16le};
use super::*;
use crate::fake_executable::write_fake_executable;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The host programs the script itself uses, linked into the stand-in distribution
/// so that `PATH` holds nothing else (and so no `timeout` the host has).
const SCRIPT_TOOLS: [&str; 5] = ["sh", "uname", "ls", "grep", "sleep"];

/// A stand-in distribution: one directory that is the whole `PATH`.
struct StandInDistro {
    _dir: tempfile::TempDir,
    bin: PathBuf,
}

fn host_tool(name: &str) -> PathBuf {
    ["/usr/bin", "/bin"]
        .iter()
        .map(|dir| Path::new(dir).join(name))
        .find(|path| path.exists())
        .unwrap_or_else(|| panic!("the host has no {name}"))
}

/// A distribution whose `rocminfo` is `rocminfo` (a shell body, or none), and
/// which has a `timeout` command when `with_timeout` is set.
fn distro(rocminfo: Option<&str>, with_timeout: bool) -> StandInDistro {
    let dir = tempfile::tempdir().expect("temp dir");
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).expect("create bin");
    let mut tools = SCRIPT_TOOLS.to_vec();
    if with_timeout {
        tools.push("timeout");
    }
    for tool in tools {
        std::os::unix::fs::symlink(host_tool(tool), bin.join(tool)).expect("link tool");
    }
    if let Some(body) = rocminfo {
        write_fake_executable(&bin.join("rocminfo"), format!("#!/bin/sh\n{body}\n"))
            .expect("plant rocminfo");
    }
    StandInDistro { _dir: dir, bin }
}

fn probe_command(script: &str, distro: &StandInDistro) -> Command {
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(script)
        .env_clear()
        .env("PATH", &distro.bin);
    command
}

/// What the script printed, as the parser in `examination_from_remote_answer` reads
/// it: the `key=value` lines.
fn answer_of(script: &str, distro: &StandInDistro) -> BTreeMap<String, String> {
    let output = probe_command(script, distro).output().expect("run sh");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect()
}

/// The facts the script prints besides the GPU one, which a `rocminfo` that does
/// not answer must not take with it.
const OTHER_KEYS: [&str; 10] = [
    "kernel",
    "dxg",
    "dxcore",
    "wsllib",
    "librocdxg",
    "dids",
    "librocdxg_beside_runtime",
    "id",
    "version",
    "rocminfo",
];

fn assert_other_facts_kept(answer: &BTreeMap<String, String>, row: &str) {
    for key in OTHER_KEYS {
        assert!(
            answer.contains_key(key),
            "{row}: no {key} line in {answer:?}"
        );
    }
}

/// Every row where `rocminfo` ends of its own accord, with the answer the script
/// gives for it, on a distribution with and without a `timeout` command.
#[test]
fn a_rocminfo_that_ends_is_read_the_same_with_and_without_a_timeout_command() {
    for (row, body, expected) in [
        ("prints a GPU", "echo 'Name: gfx1100'", "1"),
        ("prints none", "echo 'no agents'", "0"),
        (
            "exits non-zero after a GPU",
            "echo 'Name: gfx1100'; exit 3",
            "1",
        ),
        (
            "exits non-zero printing none",
            "echo 'no agents'; exit 1",
            "0",
        ),
        // A pin of behaviour, not a guard of the design: the verdict is the line the
        // inner shell prints, so no exit status of `rocminfo` reaches it, 124 included.
        (
            "exits 124 after a GPU",
            "echo 'Name: gfx1100'; exit 124",
            "1",
        ),
    ] {
        for with_timeout in [false, true] {
            let answer = answer_of(WSL_REMOTE_PROBE, &distro(Some(body), with_timeout));
            let row = format!("{row} (timeout command: {with_timeout})");
            assert_eq!(
                answer.get("rocminfo").map(String::as_str),
                Some("1"),
                "{row}"
            );
            assert_eq!(
                answer.get("rocmgfx").map(String::as_str),
                Some(expected),
                "{row}: {answer:?}"
            );
            assert_other_facts_kept(&answer, &row);
        }
    }
}

#[test]
fn a_missing_rocminfo_prints_no_gpu_line() {
    for with_timeout in [false, true] {
        let answer = answer_of(WSL_REMOTE_PROBE, &distro(None, with_timeout));
        let row = format!("missing (timeout command: {with_timeout})");
        assert_eq!(
            answer.get("rocminfo").map(String::as_str),
            Some("0"),
            "{row}"
        );
        assert!(!answer.contains_key("rocmgfx"), "{row}: {answer:?}");
        assert_other_facts_kept(&answer, &row);
    }
}

/// The script with its `rocminfo` limit set to `seconds`, so a test that hangs
/// `rocminfo` waits out one second and not the limit the script ships with.
fn script_with_limit(seconds: u64) -> String {
    const ASSIGNMENT: &str = "rocminfo_limit=15\n";
    assert!(
        WSL_REMOTE_PROBE.contains(ASSIGNMENT),
        "the limit assignment moved: tests that shorten it would wait out the real one"
    );
    WSL_REMOTE_PROBE.replacen(ASSIGNMENT, &format!("rocminfo_limit={seconds}\n"), 1)
}

/// A hung `rocminfo` on a distribution that has `timeout` costs only its own
/// fact: the script ends after the limit, every other line is there, and the
/// `rocmgfx` line says the question was not answered and which limit it ran out of.
#[test]
fn a_hung_rocminfo_loses_only_its_own_fact() {
    for (row, body) in [
        ("hangs before printing", "exec sleep 30"),
        // After listing a GPU: a hang is not evidence either way, as on the host.
        (
            "hangs after listing a GPU",
            "echo 'Name: gfx1100'; exec sleep 30",
        ),
    ] {
        let started = std::time::Instant::now();
        let answer = answer_of(&script_with_limit(1), &distro(Some(body), true));
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{row}: the script waited for rocminfo, which sleeps 30 s"
        );
        assert_eq!(
            answer.get("rocmgfx").map(String::as_str),
            Some("timeout:1"),
            "{row}: {answer:?}"
        );
        assert_other_facts_kept(&answer, row);
    }
}

/// A `timeout` that signals only the command it started, as a busybox one may (this
/// is not run against busybox): it kills its direct child after the limit and exits
/// `124`, and leaves whatever that child started behind.
const TIMEOUT_THAT_SIGNALS_ONLY_ITS_CHILD: &str = "#!/bin/sh
limit=$1
shift
\"$@\" &
child=$!
(sleep \"$limit\"; kill \"$child\" 2>/dev/null) >/dev/null 2>&1 &
wait \"$child\"
status=$?
[ \"$status\" -ge 128 ] && exit 124
exit \"$status\"
";

/// What the script's shell leaves behind when `timeout` kills only that shell is a
/// `rocminfo` and a `grep`, and neither may hold the answer open: the wait ends with
/// the shell and not with the `rocminfo` that is still sleeping.
#[test]
fn a_timeout_that_leaves_rocminfo_running_does_not_hold_the_answer() {
    // Nothing printed, so the `grep` waits for more and stays alive with it: one that
    // had matched would have exited, and shown nothing of the guard.
    let stand_in = distro(Some("exec sleep 30"), false);
    write_fake_executable(
        &stand_in.bin.join("timeout"),
        TIMEOUT_THAT_SIGNALS_ONLY_ITS_CHILD,
    )
    .expect("plant timeout");
    let started = std::time::Instant::now();
    let answer = answer_of(&script_with_limit(1), &stand_in);
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "the script waited for the rocminfo that timeout left running"
    );
    assert_eq!(
        answer.get("rocmgfx").map(String::as_str),
        Some("timeout:1"),
        "{answer:?}"
    );
    assert_other_facts_kept(&answer, "timeout signals only its child");
}

/// A distribution without `timeout` has nothing to bound `rocminfo` with, so it runs
/// as it always did: a `rocminfo` slower than the limit still answers there, and
/// the same one reads as having run out of time where the distribution has `timeout`.
#[test]
fn a_distribution_without_timeout_runs_rocminfo_with_no_limit() {
    let slow = "sleep 2; echo 'Name: gfx1100'";
    let script = script_with_limit(1);
    let without = answer_of(&script, &distro(Some(slow), false));
    assert_eq!(
        without.get("rocmgfx").map(String::as_str),
        Some("1"),
        "{without:?}"
    );
    let with = answer_of(&script, &distro(Some(slow), true));
    assert_eq!(
        with.get("rocmgfx").map(String::as_str),
        Some("timeout:1"),
        "{with:?}"
    );
}

/// The limit the script ships with has to leave the rest of the 30 s `wsl.exe -d`
/// run its time, so a hung `rocminfo` is cut off with the run still open. The script
/// cannot read [`WSL_INSPECT_TIMEOUT`] and the constant cannot read the script, so
/// this holds the two together.
#[test]
fn the_rocminfo_limit_is_inside_the_inspection_limit() {
    let (_, tail) = WSL_REMOTE_PROBE
        .split_once("rocminfo_limit=")
        .expect("the script sets a limit");
    let seconds: u64 = tail
        .lines()
        .next()
        .and_then(|line| line.parse().ok())
        .expect("the limit is a whole number of seconds");
    assert!(
        Duration::from_secs(seconds) * 2 <= WSL_INSPECT_TIMEOUT,
        "{seconds} s leaves a slow-starting distribution under half of the run"
    );
}

/// What `rocm diagnose --distro` does up to the examination, with a stand-in
/// `wsl.exe` that lists one distribution and runs the script it is given for real
/// (its `rocminfo` limit set to `limit_seconds`), on a stand-in distribution. Not
/// `plant_wsl` of `fact_probe_outcome_tests`, whose `-d` arm prints a canned answer
/// where this one runs the script; the listing helpers are shared with it.
fn inspect_through_stand_in_wsl(
    rocminfo: Option<&str>,
    with_timeout: bool,
    limit_seconds: u64,
) -> Result<Examination, String> {
    // "Ubuntu\r\n" as UTF-16LE, which is what `wsl.exe -l -q` prints.
    let listing = printf_of(&utf16le("Ubuntu\r\n"));
    let stand_in = distro(rocminfo, with_timeout);
    let dir = tempfile::tempdir().expect("temp dir");
    let wsl = dir.path().join("wsl-stand-in");
    // `wsl.exe -d NAME --exec /bin/sh -c SCRIPT`: the script is the sixth argument.
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n-l) {listing} ;;\n-d)\n  script=$(printf '%s' \"$6\" | sed 's/rocminfo_limit=15$/rocminfo_limit={limit_seconds}/')\n  PATH='{}' exec /bin/sh -c \"$script\" ;;\nesac\n",
        stand_in.bin.display()
    );
    write_fake_executable(&wsl, script).expect("plant wsl");
    probe_wsl_distro_with(
        None,
        &wsl.display().to_string(),
        Duration::from_secs(20),
        Duration::from_secs(20),
    )
}

/// The state matrix of what `rocm diagnose --distro` can see, row by row, through
/// the real `probe_wsl_distro_with`, the real script and the real parser. The row
/// that hangs gets a one-second limit; the rows that finish at once get a generous
/// one, so a slow runner cannot read one of them as a hang.
#[test]
fn the_inspection_of_a_distribution_reads_each_way_rocminfo_can_end() {
    const HUNG_FAILURE: &str = "rocminfo timed out after 1 s; GPU visibility not determined";
    const HANG_LIMIT: u64 = 1;
    const GENEROUS_LIMIT: u64 = 10;
    for (row, rocminfo, with_timeout, sees_gpu, status, failures) in [
        ("missing", None, true, None, "missing", vec![]),
        (
            "prints a GPU",
            Some("echo 'Name: gfx1100'"),
            true,
            Some(true),
            "ok",
            vec![],
        ),
        (
            "prints none",
            Some("echo 'no agents'"),
            true,
            Some(false),
            "no-agents",
            vec![],
        ),
        (
            "exits non-zero printing none",
            Some("echo 'no agents'; exit 1"),
            true,
            Some(false),
            "no-agents",
            vec![],
        ),
        (
            "exits 124 itself after a GPU",
            Some("echo 'Name: gfx1100'; exit 124"),
            true,
            Some(true),
            "ok",
            vec![],
        ),
        (
            "hangs",
            Some("exec sleep 30"),
            true,
            None,
            "timed-out",
            vec![HUNG_FAILURE],
        ),
        (
            "no timeout command, prints a GPU",
            Some("echo 'Name: gfx1100'"),
            false,
            Some(true),
            "ok",
            vec![],
        ),
    ] {
        let limit = if failures.is_empty() {
            GENEROUS_LIMIT
        } else {
            HANG_LIMIT
        };
        let e = inspect_through_stand_in_wsl(rocminfo, with_timeout, limit)
            .unwrap_or_else(|why| panic!("{row}: refused: {why}"));
        let wsl = e.wsl.as_ref().expect("wsl facts");
        assert_eq!(wsl.rocm_sees_gpu, sees_gpu, "{row}");
        assert_eq!(e.rocminfo_status, status, "{row}");
        assert_eq!(e.probe_failures, failures, "{row}");
        // The facts beside it are the script's own, whatever `rocminfo` did.
        assert!(!e.kernel_release.is_empty(), "{row}: no kernel line");
        assert_eq!(
            wsl.dxg_device,
            Path::new("/dev/dxg").exists(),
            "{row}: the /dev/dxg line"
        );
    }
}
