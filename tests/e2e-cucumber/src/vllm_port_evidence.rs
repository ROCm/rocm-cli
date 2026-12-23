// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The evidence rocm writes at the head of a vLLM service log: the judging half of
//! `serve-96`.
//!
//! On a Linux first launch of a vLLM engine the log starts with lines that begin
//! `rocm: `: a line saying what they are, the CLI's snapshot of the sockets on the
//! engine's port, one line from the engine adapter on how the installed vLLM binds,
//! and a second snapshot taken last, just before the server starts. The scenario reads the log the service
//! record names; this module holds the rule over its text, so its own `#[test]`s
//! run (the `e2e` target's step functions are not run by `cargo test`).
//!
//! The prefix, the snapshot heading and the texts of the bind options line are
//! copies of what `rocm_core::port_sockets` and the vLLM adapter write. This
//! library may not depend on either outside its tests (see
//! `xtask/src/crate_edges.rs`), and the adapter's text is in no crate a test here
//! can read. The tests below build the snapshots from `rocm_core`'s own output and
//! hold the prefix equal to its constant; the bind options line is held by the
//! cases below and by the adapter's own tests.

/// What every line rocm writes at the head of the log starts with.
const LINE_PREFIX: &str = "rocm: ";

/// What the first line of the log starts with: the line saying what the `rocm: `
/// lines are and that the engine's own output follows them.
const LEGEND_START: &str =
    "rocm: lines that start with `rocm: ` are written by rocm, not by the engine.";

/// What the first line of a snapshot block starts with.
const SNAPSHOT_HEADING: &str = "rocm: socket snapshot, ";

/// The two options the bind options line reports on.
const OPTION_NAMES: [&str; 2] = ["SO_REUSEADDR", "SO_REUSEPORT"];

/// What the bind options line starts with when the probe could not say.
const PROBE_FAILURES: [&str; 4] = [
    "rocm: the bind options probe ",
    "rocm: no python interpreter is recorded",
    "rocm: vllm is not importable",
    "rocm: no create_server_socket under",
];

/// How many lines of the log a failure quotes, each cut to [`QUOTED_LINE_CHARS`].
const QUOTED_LINES: usize = 12;

/// How many characters of a quoted line a failure keeps.
const QUOTED_LINE_CHARS: usize = 200;

/// What the line between the two snapshots says.
#[derive(Debug, PartialEq, Eq)]
pub enum ProbeLine {
    /// It reports both `SO_REUSEADDR` and `SO_REUSEPORT`.
    Options,
    /// It says the probe could not report them, and why.
    Failed(String),
}

/// What the bind options line says, or why `log` has no such head.
///
/// The head must hold the legend line, then a snapshot, then a bind options line,
/// then a second snapshot, all before the first line that is not rocm's own. The
/// head is the run of lines starting [`LINE_PREFIX`] at the top of the log; a
/// snapshot the server's own output interrupts does not count. A line that names
/// one of the two options and not the other is not the bind options line.
pub fn check_port_evidence_head(log: &str) -> Result<ProbeLine, String> {
    let head: Vec<&str> = log
        .lines()
        .take_while(|line| line.starts_with(LINE_PREFIX))
        .collect();
    let headings: Vec<usize> = head
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with(SNAPSHOT_HEADING))
        .map(|(index, _)| index)
        .collect();
    let legend = head
        .first()
        .is_some_and(|line| line.starts_with(LEGEND_START));
    let probe = match headings.as_slice() {
        [1, second] if legend => second.checked_sub(1).map(|index| head[index]),
        _ => None,
    };
    let verdict = probe.and_then(probe_line);
    verdict.ok_or_else(|| {
        let quoted: Vec<String> = log
            .lines()
            .take(QUOTED_LINES)
            .map(|line| line.chars().take(QUOTED_LINE_CHARS).collect())
            .collect();
        format!(
            "the log should start with a block of `{LINE_PREFIX}` lines: a line starting \
             `{LEGEND_START}` first, then a \
             `{SNAPSHOT_HEADING}...` snapshot, a line saying how vLLM binds \
             (naming {} and {}, or why the probe could not) and a second snapshot; its \
             head has {} such line(s) and {} snapshot(s). First lines:\n{}",
            OPTION_NAMES[0],
            OPTION_NAMES[1],
            head.len(),
            headings.len(),
            quoted.join("\n")
        )
    })
}

/// Which kind of bind options line `line` is, if it is one.
fn probe_line(line: &str) -> Option<ProbeLine> {
    if OPTION_NAMES.iter().all(|name| line.contains(name)) {
        Some(ProbeLine::Options)
    } else if PROBE_FAILURES.iter().any(|start| line.starts_with(start)) {
        Some(ProbeLine::Failed(line.to_owned()))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPTIONS_LINE: &str = "rocm: SO_REUSEADDR set, SO_REUSEPORT not set (read from the source of vllm 0.1, not observed on the running server: create_server_socket in a.py, installed at /x)\n";

    fn block(moment: &str) -> String {
        rocm_core::port_sockets::port_snapshot_log_block(11_435, moment)
    }

    /// The producer's own first line of the log.
    fn legend() -> String {
        format!("{}\n", rocm_core::port_sockets::LOG_HEAD_LEGEND)
    }

    /// A head built from the producer's own legend and snapshots, with `middle`
    /// between the snapshots.
    fn head_with(middle: &str) -> String {
        format!(
            "{}{}{middle}{}",
            legend(),
            block("after the CLI released the port, before the engine spawns"),
            block("just before the vLLM server starts"),
        )
    }

    #[test]
    fn the_prefix_is_the_one_the_producer_writes() {
        assert_eq!(LINE_PREFIX, rocm_core::port_sockets::LOG_LINE_PREFIX);
    }

    #[test]
    fn the_legend_is_the_one_the_producer_writes() {
        assert!(
            rocm_core::port_sockets::LOG_HEAD_LEGEND.starts_with(LEGEND_START),
            "{}",
            rocm_core::port_sockets::LOG_HEAD_LEGEND
        );
    }

    #[test]
    fn a_head_without_the_legend_fails() {
        let without = format!(
            "{}{OPTIONS_LINE}{}INFO server\n",
            block("first"),
            block("second")
        );
        let why = check_port_evidence_head(&without).expect_err("no legend");
        assert!(why.contains(LEGEND_START), "{why}");
        // Another rocm line in its place is not the legend.
        let other = format!("rocm: a note\n{without}");
        assert!(check_port_evidence_head(&other).is_err());
    }

    #[test]
    fn a_head_the_producer_wrote_passes_with_the_servers_output_after_it() {
        let log = format!("{}INFO server is up\nINFO more\n", head_with(OPTIONS_LINE));
        assert_eq!(check_port_evidence_head(&log), Ok(ProbeLine::Options));
    }

    #[test]
    fn a_probe_that_could_not_report_is_told_apart_from_one_that_did() {
        for failure in [
            "rocm: no python interpreter is recorded for this vLLM runtime\n",
            "rocm: the bind options probe printed nothing\n",
            "rocm: the bind options probe exited with code 3: Traceback\n",
            "rocm: the bind options probe was ended by a signal: Killed\n",
            "rocm: the bind options probe did not run: exceeded 10s timeout\n",
            "rocm: vllm is not importable by this interpreter\n",
            "rocm: no create_server_socket under vllm/entrypoints (vllm 0.1 at /x)\n",
        ] {
            assert_eq!(
                check_port_evidence_head(&head_with(failure)),
                Ok(ProbeLine::Failed(failure.trim_end().to_owned())),
                "{failure}"
            );
        }
    }

    #[test]
    fn two_snapshots_with_no_bind_options_line_between_them_fail() {
        let why = check_port_evidence_head(&head_with("")).expect_err("no probe line");
        assert!(why.contains("a line saying how vLLM binds"), "{why}");
        // Some other rocm line between them is not it.
        assert!(check_port_evidence_head(&head_with("rocm: a note\n")).is_err());
    }

    #[test]
    fn a_line_naming_only_one_of_the_options_fails() {
        assert!(
            check_port_evidence_head(&head_with("rocm: SO_REUSEADDR set (vllm 0.1 at /x)\n"))
                .is_err()
        );
        assert!(
            check_port_evidence_head(&head_with("rocm: SO_REUSEPORT not set (vllm 0.1 at /x)\n"))
                .is_err()
        );
    }

    #[test]
    fn the_bind_options_line_must_come_after_the_first_snapshot() {
        let log = format!(
            "{}{OPTIONS_LINE}{}{}INFO server\n",
            legend(),
            block("first"),
            block("second")
        );
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn a_log_that_starts_with_the_servers_own_output_fails() {
        let log = format!("INFO server is up\n{}", head_with(OPTIONS_LINE));
        assert!(check_port_evidence_head(&log).is_err());
        assert!(check_port_evidence_head("").is_err());
    }

    #[test]
    fn one_snapshot_fails() {
        let log = format!(
            "{}{}{OPTIONS_LINE}INFO server\n",
            legend(),
            block("only moment")
        );
        let why = check_port_evidence_head(&log).expect_err("one snapshot is not two");
        assert!(why.contains("1 snapshot(s)"), "{why}");
    }

    #[test]
    fn a_snapshot_after_the_servers_output_began_does_not_count() {
        let log = format!(
            "{}{}{OPTIONS_LINE}INFO server\n{}",
            legend(),
            block("first"),
            block("second")
        );
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn a_head_that_does_not_begin_with_a_snapshot_fails() {
        let log = format!(
            "{}{OPTIONS_LINE}{}{}INFO server\n",
            legend(),
            block("a moment"),
            block("another")
        );
        assert!(check_port_evidence_head(&log).is_err());
    }

    #[test]
    fn three_snapshots_fail() {
        let log = format!(
            "{}{}{OPTIONS_LINE}{}{}INFO server\n",
            legend(),
            block("one"),
            block("two"),
            block("three")
        );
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
