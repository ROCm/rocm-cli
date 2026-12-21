// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The evidence rocm writes at the head of a vLLM service log: the judging half of
//! `serve-96`.
//!
//! On a Linux first launch of a vLLM engine the log starts with lines that begin
//! `rocm: `: the CLI's snapshot of the sockets on the engine's port, one line from
//! the engine adapter on how the installed vLLM binds, and a second snapshot taken
//! last, just before the server starts. The scenario reads the log the service
//! record names; this module holds the rule over its text, so its own `#[test]`s
//! run (the `e2e` target's step functions are not run by `cargo test`).
//!
//! The prefix and the snapshot heading are copies of what `rocm_core::port_sockets`
//! writes, which this library may not depend on outside its tests (see
//! `xtask/src/crate_edges.rs`). The tests below build a head from that module's own
//! output and hold the prefix equal to its constant.

/// What every line rocm writes at the head of the log starts with.
const LINE_PREFIX: &str = "rocm: ";

/// What the first line of a snapshot block starts with.
const SNAPSHOT_HEADING: &str = "rocm: socket snapshot, ";

/// How many lines of the log a failure quotes, each cut to [`QUOTED_LINE_CHARS`].
const QUOTED_LINES: usize = 12;

/// How many characters of a quoted line a failure keeps.
const QUOTED_LINE_CHARS: usize = 200;

/// `Ok` when `log` starts with a socket snapshot and holds exactly two before the
/// first line that is not rocm's own, and why not otherwise.
///
/// The head is the run of lines starting [`LINE_PREFIX`] at the top of the log; a
/// snapshot the server's own output interrupts does not count.
pub fn check_port_evidence_head(log: &str) -> Result<(), String> {
    let head: Vec<&str> = log
        .lines()
        .take_while(|line| line.starts_with(LINE_PREFIX))
        .collect();
    let snapshots = head
        .iter()
        .filter(|line| line.starts_with(SNAPSHOT_HEADING))
        .count();
    if head
        .first()
        .is_some_and(|line| line.starts_with(SNAPSHOT_HEADING))
        && snapshots == 2
    {
        return Ok(());
    }
    let quoted: Vec<String> = log
        .lines()
        .take(QUOTED_LINES)
        .map(|line| line.chars().take(QUOTED_LINE_CHARS).collect())
        .collect();
    Err(format!(
        "the log should start with a block of `{LINE_PREFIX}` lines that begins and holds \
         exactly two `{SNAPSHOT_HEADING}...` snapshots; its head has {} such line(s) and \
         {snapshots} snapshot(s). First lines:\n{}",
        head.len(),
        quoted.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A head built from the producer's own text, the way the adapter writes it.
    fn written_head() -> String {
        let block = |moment: &str| rocm_core::port_sockets::port_snapshot_log_block(11_435, moment);
        format!(
            "{}rocm: vllm 0.1 (/x): create_server_socket in a.py: SO_REUSEADDR set\n{}",
            block("after the port lease was released, before the engine spawns"),
            block("just before the vLLM server starts"),
        )
    }

    #[test]
    fn the_prefix_is_the_one_the_producer_writes() {
        assert_eq!(LINE_PREFIX, rocm_core::port_sockets::LOG_LINE_PREFIX);
    }

    #[test]
    fn a_head_the_producer_wrote_passes_with_the_servers_output_after_it() {
        let log = format!("{}INFO server is up\nINFO more\n", written_head());
        assert_eq!(check_port_evidence_head(&log), Ok(()));
    }

    #[test]
    fn a_log_that_starts_with_the_servers_own_output_fails() {
        let log = format!("INFO server is up\n{}", written_head());
        assert!(check_port_evidence_head(&log).is_err());
        assert!(check_port_evidence_head("").is_err());
    }

    #[test]
    fn one_snapshot_fails() {
        let block = rocm_core::port_sockets::port_snapshot_log_block(11_435, "only moment");
        let log = format!("{block}rocm: a probe line\nINFO server\n");
        let why = check_port_evidence_head(&log).expect_err("one snapshot is not two");
        assert!(why.contains("1 snapshot(s)"), "{why}");
    }

    #[test]
    fn a_snapshot_after_the_servers_output_began_does_not_count() {
        let block = |moment: &str| rocm_core::port_sockets::port_snapshot_log_block(11_435, moment);
        let log = format!("{}INFO server\n{}", block("first"), block("second"));
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn a_head_that_does_not_begin_with_a_snapshot_fails() {
        let block = rocm_core::port_sockets::port_snapshot_log_block(11_435, "a moment");
        let log = format!("rocm: a probe line\n{block}{block}INFO server\n");
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn three_snapshots_fail() {
        let block = rocm_core::port_sockets::port_snapshot_log_block(11_435, "a moment");
        let log = format!("{block}{block}{block}INFO server\n");
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn a_failure_quotes_a_bounded_head_of_the_log() {
        let line = format!("{}\n", "x".repeat(QUOTED_LINE_CHARS * 3));
        let log = line.repeat(QUOTED_LINES * 2);
        let why = check_port_evidence_head(&log).expect_err("no head");
        let (_, quoted) = why.split_once("First lines:\n").expect("lines are quoted");
        assert_eq!(quoted.lines().count(), QUOTED_LINES, "{why}");
        assert!(
            quoted
                .lines()
                .all(|line| line.chars().count() == QUOTED_LINE_CHARS),
            "{why}"
        );
    }
}
