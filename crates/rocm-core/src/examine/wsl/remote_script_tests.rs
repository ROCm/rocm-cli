// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! [`WSL_REMOTE_PROBE`] run for real under `/bin/sh`, with stand-in programs as the
//! only things on `PATH`, so what the script prints for each way `rocminfo` can end
//! is pinned without `wsl.exe`. Shell scripts, so Linux tests; the parse side of
//! the same answers is in the modules of `wsl.rs` that run on every host.

use super::*;
use crate::fake_executable::write_fake_executable;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The host programs the script itself uses, linked into the stand-in distribution
/// so that `PATH` holds nothing else (and so no `timeout` the host has).
const SCRIPT_TOOLS: [&str; 6] = ["sh", "uname", "ls", "grep", "cat", "sleep"];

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
        // `timeout` itself exits 124 when it kills a command, so a `rocminfo` that
        // ends with that status of its own must not read as one that was killed.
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

/// Before the change: a `rocminfo` that hangs holds the whole script, so nothing
/// after it is printed and the caller's own limit is what ends the run.
#[test]
fn a_hung_rocminfo_holds_the_whole_script_today() {
    let hung = distro(Some("exec sleep 30"), true);
    let mut child = probe_command(WSL_REMOTE_PROBE, &hung)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start sh");
    std::thread::sleep(Duration::from_secs(2));
    let still_running = child.try_wait().expect("poll sh").is_none();
    child.kill().ok();
    child.wait().ok();
    assert!(
        still_running,
        "the script finished without waiting for rocminfo"
    );
}
