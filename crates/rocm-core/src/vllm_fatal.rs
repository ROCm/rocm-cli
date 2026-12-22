// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The markers of a fatal vLLM startup failure, shared by the engine's readiness
//! wait and the `rocm serve` failure summary.
//!
//! vLLM's API-server process stays alive and silent after its engine core dies,
//! so a readiness wait that only watches the child process finds out at its
//! timeout. The engine log is where the failure is visible at once. Two crates
//! read it and have to agree on what counts as fatal: `rocm-engine-vllm` scans
//! new log bytes on every poll to stop waiting, and `apps/rocm` names the cause
//! in the failure it prints afterwards.

use crate::{terminal, vllm_oom};

/// Lead-in of the sentence the engine's readiness wait fails with when it stops
/// waiting on a fatal log line.
///
/// Shared for the reason [`crate::VLLM_OOM_DETECTED_PREFIX`] is: the engine's bail
/// is written back into the shared log, and the line it quotes would otherwise
/// be found there a second time and read as the engine's own output.
/// [`vllm_oom::is_rocm_authored_log_line`] keys on it.
pub const VLLM_FATAL_STARTUP_DETECTED_PREFIX: &str = "Detected a fatal engine error (";

/// Case-insensitive substrings that mark a log line as a fatal vLLM startup
/// failure: the engine core giving up, or the GPU runtime faulting under it.
///
/// A line here is a reason to stop waiting for readiness, so each entry has to
/// be something a server that is still coming up never prints. The first entry
/// is the generic wrapper ([`ENGINE_CORE_WRAPPER_MARKER`]); the others name a
/// specific cause. `docs/vllm.md`, under "Fatal engine errors during startup",
/// is the one place the user-facing docs list them, and it names this constant.
const FATAL_STARTUP_MARKERS: [&str; 5] = [
    ENGINE_CORE_WRAPPER_MARKER,
    "hsa_status_error_",
    "gpu stall detected",
    "hiperrorillegaladdress",
    "illegal memory access",
];

/// The one marker that is a wrapper rather than a cause: vLLM's engine core
/// logs `EngineCore failed to start.` with `logger.exception`
/// (`vllm/v1/engine/core.py`, `EngineCoreProc.run_engine_core`), so for a fault
/// raised as a Python exception the wrapper line comes first and the traceback
/// that carries the cause (`RuntimeError: HIP error: hipErrorIllegalAddress`)
/// follows it, while a fault the GPU runtime aborts on (`HSA_STATUS_ERROR_`)
/// is printed before the wrapper. [`vllm_fatal_startup_finding`] therefore
/// ranks this marker below every other one rather than by position.
const ENGINE_CORE_WRAPPER_MARKER: &str = "enginecore failed to start";

/// The longest fatal line [`vllm_fatal_startup_line`] returns, in characters.
const MAX_FATAL_LINE_CHARS: usize = 300;

/// The fatal startup line [`vllm_fatal_startup_finding`] chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatalStartupFinding {
    /// The line, printable and bounded.
    pub line: String,
    /// True when the line is only the engine core's generic wrapper, so no
    /// other marker was in the text scanned. A caller that reads a log as it
    /// grows can hold such a finding for one more read: the traceback that names
    /// the cause may not have been written yet.
    pub wrapper_only: bool,
}

/// The fatal startup line of `log_text` and whether it is only the generic
/// wrapper, or `None` when no line marks a fatal startup failure.
///
/// The first line carrying a specific marker wins, wherever the wrapper is: the
/// wrapper says that the engine core failed, not why, so it is named only when
/// nothing else in the text is. Among specific markers the first one wins, as
/// the earliest fault is the root cause of the ones after it. The line is
/// subprocess output that reaches the user's terminal, so it is returned as the
/// [`terminal::rendered_lines`] row that matched (control bytes removed without
/// welding two drawn rows into one) and cut to [`MAX_FATAL_LINE_CHARS`]. Lines
/// rocm-cli wrote into the log itself are skipped, so the bail this crate's
/// readiness wait writes back is never read as a second failure.
#[must_use]
pub fn vllm_fatal_startup_finding(log_text: &str) -> Option<FatalStartupFinding> {
    let mut wrapper = None;
    for row in log_text
        .lines()
        .flat_map(|line| line.split('\r'))
        .filter(|segment| !vllm_oom::is_rocm_authored_log_line(segment))
        .flat_map(terminal::rendered_lines)
    {
        let lower = row.to_ascii_lowercase();
        if !FATAL_STARTUP_MARKERS
            .iter()
            .any(|marker| lower.contains(marker))
        {
            continue;
        }
        if lower.contains(ENGINE_CORE_WRAPPER_MARKER) && !names_a_specific_marker(&lower) {
            wrapper.get_or_insert(row);
        } else {
            return Some(FatalStartupFinding {
                line: bounded(&row),
                wrapper_only: false,
            });
        }
    }
    wrapper.map(|row| FatalStartupFinding {
        line: bounded(&row),
        wrapper_only: true,
    })
}

/// Whether a lowercased row carries a marker other than the generic wrapper.
fn names_a_specific_marker(lower: &str) -> bool {
    FATAL_STARTUP_MARKERS
        .iter()
        .filter(|marker| **marker != ENGINE_CORE_WRAPPER_MARKER)
        .any(|marker| lower.contains(marker))
}

fn bounded(row: &str) -> String {
    let row = row.trim();
    match row.char_indices().nth(MAX_FATAL_LINE_CHARS) {
        Some((end, _)) => format!("{}...", &row[..end]),
        None => row.to_owned(),
    }
}

/// The line of [`vllm_fatal_startup_finding`], for a caller that does not care
/// whether it is only the wrapper.
#[must_use]
pub fn vllm_fatal_startup_line(log_text: &str) -> Option<String> {
    vllm_fatal_startup_finding(log_text).map(|finding| finding.line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_marker_is_found_whatever_its_case() {
        for line in [
            "(EngineCore pid=7) ERROR core.py:1 EngineCore failed to start.",
            "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception",
            "(EngineCore pid=7) GPU stall detected on queue 3",
            "RuntimeError: HIP error: hipErrorIllegalAddress",
            "HIP error: an Illegal Memory Access was encountered",
        ] {
            assert_eq!(vllm_fatal_startup_line(line).as_deref(), Some(line));
        }
    }

    #[test]
    fn a_healthy_startup_log_has_no_fatal_line() {
        let log = "INFO Starting vLLM API server\n\
                   INFO Loading weights: 40%\n\
                   WARNING Using default chat template\n\
                   INFO Application startup complete.\n";
        assert_eq!(vllm_fatal_startup_line(log), None);
        assert_eq!(vllm_fatal_startup_line(""), None);
    }

    #[test]
    fn the_root_cause_wins_over_the_wrapper_that_follows_it() {
        let log = "INFO loading\n\
                   ERROR HSA_STATUS_ERROR_EXCEPTION: hardware exception\n\
                   ERROR EngineCore failed to start.\n";
        assert_eq!(
            vllm_fatal_startup_finding(log),
            Some(FatalStartupFinding {
                line: "ERROR HSA_STATUS_ERROR_EXCEPTION: hardware exception".to_owned(),
                wrapper_only: false,
            })
        );
    }

    #[test]
    fn a_specific_marker_after_the_wrapper_wins_over_it() {
        // `logger.exception("EngineCore failed to start.")` writes the wrapper
        // first and the traceback, whose last line carries the cause, after it.
        let log = "INFO loading\n\
                   (EngineCore pid=7) ERROR core.py:1510 EngineCore failed to start.\n\
                   Traceback (most recent call last):\n\
                   \x20 File \"core.py\", line 1480, in run_engine_core\n\
                   RuntimeError: HIP error: hipErrorIllegalAddress\n";
        assert_eq!(
            vllm_fatal_startup_finding(log),
            Some(FatalStartupFinding {
                line: "RuntimeError: HIP error: hipErrorIllegalAddress".to_owned(),
                wrapper_only: false,
            })
        );
    }

    #[test]
    fn the_wrapper_alone_is_still_a_fatal_line_and_says_it_is_only_the_wrapper() {
        let log = "INFO loading\n\
                   (EngineCore pid=7) ERROR core.py:1510 EngineCore failed to start.\n\
                   Traceback (most recent call last):\n\
                   ValueError: no cause the markers know\n";
        assert_eq!(
            vllm_fatal_startup_finding(log),
            Some(FatalStartupFinding {
                line: "(EngineCore pid=7) ERROR core.py:1510 EngineCore failed to start."
                    .to_owned(),
                wrapper_only: true,
            })
        );
        assert_eq!(
            vllm_fatal_startup_line(log).as_deref(),
            Some("(EngineCore pid=7) ERROR core.py:1510 EngineCore failed to start.")
        );
    }

    #[test]
    fn the_first_of_two_specific_markers_wins() {
        let log = "GPU stall detected on queue 3\n\
                   RuntimeError: HIP error: hipErrorIllegalAddress\n\
                   EngineCore failed to start.\n";
        assert_eq!(
            vllm_fatal_startup_line(log).as_deref(),
            Some("GPU stall detected on queue 3")
        );
    }

    #[test]
    fn a_row_that_names_the_wrapper_and_a_cause_is_a_specific_finding() {
        let log = "EngineCore failed to start: HSA_STATUS_ERROR_EXCEPTION\n";
        assert_eq!(
            vllm_fatal_startup_finding(log),
            Some(FatalStartupFinding {
                line: "EngineCore failed to start: HSA_STATUS_ERROR_EXCEPTION".to_owned(),
                wrapper_only: false,
            })
        );
    }

    #[test]
    fn every_marker_but_the_wrapper_is_specific() {
        // The wrapper is the one entry `names_a_specific_marker` skips, so a
        // marker added to the list without a decision is specific by default.
        assert_eq!(FATAL_STARTUP_MARKERS[0], ENGINE_CORE_WRAPPER_MARKER);
        for marker in &FATAL_STARTUP_MARKERS[1..] {
            let finding = vllm_fatal_startup_finding(marker).expect("the marker is fatal");
            assert!(!finding.wrapper_only, "{marker}");
        }
    }

    #[test]
    fn the_line_is_the_row_the_terminal_drew_not_a_welded_one() {
        let log = "Loading weights: 90%\r\x1b[2KGPU stall detected\n";
        assert_eq!(
            vllm_fatal_startup_line(log).as_deref(),
            Some("GPU stall detected")
        );
    }

    #[test]
    fn terminal_control_bytes_never_reach_the_returned_line() {
        let log = "\x1b[31mEngineCore failed to start\x1b[0m\x07\n";
        let line = vllm_fatal_startup_line(log).expect("the marker is present");
        assert!(!line.chars().any(char::is_control), "{line:?}");
        assert!(line.contains("EngineCore failed to start"));
    }

    #[test]
    fn a_very_long_line_is_cut() {
        let log = format!("EngineCore failed to start {}\n", "x".repeat(5_000));
        let line = vllm_fatal_startup_line(&log).expect("the marker is present");
        assert!(line.chars().count() <= MAX_FATAL_LINE_CHARS + 3, "{line}");
        assert!(line.ends_with("..."));
    }

    #[test]
    fn a_long_multibyte_line_is_cut_by_characters_not_bytes() {
        // Two bytes a character, and the lead-in is odd-length, so a cut at byte
        // `MAX_FATAL_LINE_CHARS` would land inside a character (and a byte-length
        // cut would keep fewer than the limit even where it did not panic).
        let lead = "EngineCore failed to start ";
        let log = format!("{lead}{}\n", "é".repeat(5_000));
        let line = vllm_fatal_startup_line(&log).expect("the marker is present");
        let kept: String = log.chars().take(MAX_FATAL_LINE_CHARS).collect();
        assert_eq!(line, format!("{kept}..."));
        assert_eq!(line.chars().count(), MAX_FATAL_LINE_CHARS + 3);
    }

    #[test]
    fn the_engines_own_bail_is_not_read_back_as_a_second_failure() {
        let bail = format!(
            "{VLLM_FATAL_STARTUP_DETECTED_PREFIX}HSA_STATUS_ERROR_EXCEPTION: hardware exception)."
        );
        assert_eq!(vllm_fatal_startup_line(&bail), None);
    }

    /// The service log starts with lines rocm writes (a socket snapshot, a probe
    /// line). They carry other programs' text, a process name or a path, so one can
    /// hold a failure marker without the engine having failed.
    #[test]
    fn a_line_rocm_wrote_that_names_a_failure_marker_is_not_a_failure() {
        let line = "holder pid=7 comm=GPU stall detected";
        let written = format!("{}{line}\n", crate::port_sockets::LOG_LINE_PREFIX);
        assert_eq!(vllm_fatal_startup_line(&written), None);
        // The same words without the prefix are the engine's, and are found.
        assert_eq!(vllm_fatal_startup_line(line).as_deref(), Some(line));
    }
}
