// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Routing and the text report.
//!
//! [`upstream_route`] is the one place a [`Route`] is built, so every command that
//! has to say "I don't recognise this" sends the user to the same tracker for the
//! same target. [`render_report_text`] renders a [`DiagnoseReport`] for people.
//!
//! Non-ASCII text from the host or the user's paste is escaped, not edited:
//! [`render_report_json`] escapes it on the wire and [`ascii_for_display`] where a line is printed.
//! [`SYMPTOM_DID_NOT_CONTRIBUTE_NOTE`] is exported so the e2e steps read the same wording.

use super::{DiagnoseReport, HIGH_CONFIDENCE, MIN_SCORE_FOR_MATCH, PythonEnvironment, Route};
use crate::examine::Examination;

/// Upstream tracker for a routing target.
///
/// Only the targets [`route_when_no_match`] can actually produce are listed.
/// Arms for lemonade / ollama / lm-studio / amdgpu-install were unreachable —
/// the host probe never reports those frameworks — so they described a
/// capability the CLI does not have. Routing an app that merely appears in the
/// symptom text is the caller's job, not the probe's.
fn upstream_tracker(target: &str) -> &'static str {
    match target {
        "pytorch" => "https://github.com/pytorch/pytorch/issues  (tag with rocm label)",
        "llama-cpp" => "https://github.com/ggml-org/llama.cpp/issues",
        _ => "https://github.com/ROCm/ROCm/issues",
    }
}

/// Where to report something this CLI could not answer.
///
/// The one place a `Route` is built, so every command that has to say "I don't
/// recognise this" sends the user to the same tracker for the same target —
/// `rocm diagnose --model` has the same problem for a model the catalog does not
/// carry as `rocm diagnose` has for a symptom it does not recognise.
#[must_use]
pub fn upstream_route(target: &str) -> Route {
    Route {
        target: target.to_owned(),
        url: upstream_tracker(target).to_owned(),
    }
}

/// Where to send a user when nothing in the catalog matched.
///
/// Keyed off the *host-detected* framework, which `Examination::probe` only
/// ever sets to `pytorch`, `llama-cpp`, `unknown` or `skipped` — so those two
/// named arms plus the ROCm-core default are the whole reachable set.
///
/// Adding a framework to `examine/framework.rs`'s probe means adding its arm here, its
/// tracker in [`upstream_tracker`], and its name to the hand-maintained list in
/// `routing_targets_cover_every_framework_the_probe_reports`. That test reads
/// its own list rather than deriving one from `examine/framework.rs`, so it cannot notice
/// a new framework on its own — all three edits are manual.
pub(super) fn route_when_no_match(e: &Examination) -> Route {
    let target = match e.framework.as_str() {
        "pytorch" => "pytorch",
        "llama-cpp" => "llama-cpp",
        _ => "rocm-core",
    };
    upstream_route(target)
}

/// Whether a catalog entry is advice about the host rather than a candidate
/// cause of the reported symptom.
///
/// Such an entry fires on host evidence whatever the user reported. The text
/// report must not call it "the top-ranked cause" nor let it stand in for the
/// upstream escalation.
///
/// fix-22 is always advice. fix-26 reads the symptom only to confirm itself:
/// below the match threshold it is advice, and once the pasted error confirms
/// it, it is a cause (`check_26_mixed_vendor_gpus`).
fn is_advice_only(d: &super::Diagnosis) -> bool {
    d.id == crate::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID
        || (d.id == super::host::MIXED_VENDOR_FIX_ID && d.score < super::MIN_SCORE_FOR_MATCH)
}

/// The note under a cause the symptom text did not contribute to.
///
/// Printed when the symptom contributed to some other cause in the same
/// report: the text form of [`super::Diagnosis::symptom_matched`] being
/// `false`.
///
/// "The examined host", not "this machine": `rocm remote doctor` renders the
/// same report for a machine it reached over the network.
pub const SYMPTOM_DID_NOT_CONTRIBUTE_NOTE: &str =
    "source: the examined host's state alone; the symptom text did not contribute to it";

/// The `rocm diagnose --json` document: `report` as pretty JSON, ASCII on the
/// wire.
///
/// `serde_json` writes non-ASCII characters raw, as UTF-8, and a Windows
/// console on the OEM code page shows those bytes as mojibake (ROCMAI-543).
/// The catalog's own messages are ASCII, but a report can carry text it did
/// not write: `provenance.symptom` is the user's paste, verbatim, and some
/// evidence lines quote paths and versions read from the examined host. That
/// text must not be edited -- `--engine` exists so the paste is not -- so it is
/// escaped instead: every non-ASCII character becomes `\uXXXX` (a surrogate
/// pair beyond the Basic Multilingual Plane), and any JSON parser reads back
/// the identical string.
///
/// Escaping after serialization is exact: in valid JSON a non-ASCII character
/// can only occur inside a string, and every JSON escape sequence is ASCII, so
/// no character this rewrites is part of one. Pinned by
/// `every_message_the_diagnose_catalog_can_emit_is_ascii` (the wire form) and
/// `a_non_ascii_paste_round_trips_through_the_json_exactly` (the value).
///
/// # Errors
///
/// Whatever `serde_json` returns when `report` does not serialize. A
/// `DiagnoseReport` holds only strings, numbers, booleans and maps with string
/// keys, so none is expected, but the caller decides what a failure means
/// rather than this function panicking.
pub fn render_report_json(report: &DiagnoseReport) -> serde_json::Result<String> {
    serde_json::to_string_pretty(report).map(|pretty| escape_non_ascii(&pretty))
}

/// `json` with every non-ASCII character replaced by its `\uXXXX` escape, in
/// UTF-16 code units.
fn escape_non_ascii(json: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(json.len());
    let mut units = [0_u16; 2];
    for c in json.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            for unit in c.encode_utf16(&mut units) {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

/// `text` spelled in printable ASCII, for a line `rocm diagnose` prints for
/// people that may hold a path or version read from the host.
///
/// Every non-ASCII or control character becomes its Rust escape (`\u{e9}`,
/// `\n`), so the text report and the CLI's stderr keep the ASCII-only rule
/// (ROCMAI-543), and a line break in a path cannot start a line of its own.
/// Printable ASCII, backslashes and quotes included, is kept as it is, so a
/// Windows path reads as itself. Applied where text is printed, never to a
/// value the report holds: `--json` keeps the real value and escapes it on the
/// wire ([`render_report_json`]), so it still decodes to the path.
#[must_use]
pub fn ascii_for_display(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() && !c.is_ascii_control() {
            out.push(c);
        } else {
            out.extend(c.escape_default());
        }
    }
    out
}

/// Whether a fix's command can be printed as it is: plain ASCII with no
/// control character but the line break that continues a command after a
/// `\` (`pip install ... \` on one line, its index on the next).
fn command_prints_as_is(command: &str) -> bool {
    let mut previous = None;
    command.chars().all(|c| {
        let printable =
            c.is_ascii() && (!c.is_ascii_control() || (c == '\n' && previous == Some('\\')));
        previous = Some(c);
        printable
    })
}

/// Said once under a fix's commands when one of them is printed escaped and
/// commented out. Public so the e2e steps match it rather than a copy.
pub const ESCAPED_COMMAND_NOTE: &str = "# ^ a command above is commented out: it holds text \
     outside plain printable ASCII, escaped here, so it is not runnable as printed. The same \
     `rocm diagnose` command with `--json` holds it exactly, once the JSON is decoded.";

/// The lines that open a report about a Python environment the user named:
/// which interpreter was read, its torch build, and the HIP library it loaded.
/// Every field the probe read is passed through [`ascii_for_display`].
fn python_environment_lines(environment: &PythonEnvironment) -> String {
    use std::fmt::Write as _;
    let named_by = match crate::InterpreterOrigin::from_framework_source(&environment.source) {
        Some(crate::InterpreterOrigin::PythonFlag) => "--python".to_owned(),
        _ => ascii_for_display(&environment.source),
    };
    let mut out = format!(
        "Python environment: {} (from {named_by})\n",
        ascii_for_display(&environment.interpreter)
    );
    if environment.torch_version.is_empty() {
        out.push_str("  torch: not read (it did not import, or the interpreter did not answer)\n");
        return out;
    }
    let build = if let Some(hip) = environment.torch_build.strip_prefix("hip=") {
        format!("a ROCm build (HIP {})", ascii_for_display(hip))
    } else if let Some(cuda) = environment.torch_build.strip_prefix("cuda=") {
        format!(
            "a CUDA build (CUDA {}), not a ROCm build",
            ascii_for_display(cuda)
        )
    } else if environment.directml {
        "a CPU-only build, with torch-directml beside it".to_owned()
    } else {
        "a CPU-only build".to_owned()
    };
    let _ = writeln!(
        out,
        "  torch: {} -- {build}",
        ascii_for_display(&environment.torch_version)
    );
    let library = if environment.hip_library.is_empty() {
        "none found".to_owned()
    } else {
        ascii_for_display(&environment.hip_library)
    };
    let _ = writeln!(out, "  HIP runtime library loaded: {library}");
    out
}

/// The line the text report opens with when `--engine` named an engine.
///
/// Computed from `read_here`, which `diagnose_with_engine` takes from the
/// catalog table the checks ran from, so the line cannot claim the engine was
/// taken into account on a platform where no entry read it (native Windows has
/// no vLLM entry today) or the reverse. A report read back from JSON does not
/// know, and says only which engine was named. The JSON report carries no such
/// line: `provenance` already names the engine there.
fn named_engine_line(report: &DiagnoseReport) -> Option<String> {
    let provenance = report.provenance.as_ref()?;
    let engine = provenance.engine.name();
    Some(match provenance.read_here {
        Some(true) => format!(
            "Engine: {engine} (named with --engine; the entries that read it took the symptom \
             as {engine}'s without looking for {engine} in it)."
        ),
        Some(false) => format!(
            "Engine: {engine} (named with --engine; no entry for {engine} exists on this OS, \
             so the flag changed nothing)."
        ),
        None => format!("Engine: {engine} (named with --engine)."),
    })
}

/// Render the human-facing diagnosis view (mirrors `diagnose.py`'s text output).
#[must_use]
pub fn render_report_text(report: &DiagnoseReport, top: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if let Some(environment) = &report.python_environment {
        out.push_str(&python_environment_lines(environment));
        out.push('\n');
    }
    if let Some(line) = named_engine_line(report) {
        out.push_str(&line);
        out.push_str("\n\n");
    }
    if let Some(reason) = &report.out_of_scope {
        out.push_str("rocm diagnose: out of scope for this platform.\n\n");
        out.push_str(&ascii_for_display(reason));
        out.push('\n');
        return out;
    }
    // An advice-only row says something true about the host whatever the user
    // reported, so it is never an answer to the symptom. When it is all there is,
    // the upstream escalation still applies: it is printed first and the advice
    // follows. JSON is unaffected, `matched` and `has_match` stay as built.
    let answers_symptom = report.matched.iter().any(|d| !is_advice_only(d));
    if !answers_symptom {
        let route = &report.route_when_no_match;
        out.push_str("rocm diagnose: no known misconfiguration matched.\n\n");
        out.push_str("This is the explicit 'I don't recognise this failure mode' case. Do not speculate; file the symptom + this examination output upstream:\n");
        let _ = writeln!(out, "  {:>12}: {}", route.target, route.url);
        out.push('\n');
        out.push_str("Include the JSON from `rocm examine --json` in your report.\n");
        if report.matched.is_empty() {
            return out;
        }
        out.push_str(
            "\nAdvice about this host follows. It does not explain the symptom, and nothing in it is applied automatically.\n\n",
        );
    }
    let symptom_matched_any = report.matched.iter().any(|d| d.symptom_matched);
    for (i, d) in report.matched.iter().take(top).enumerate() {
        let tier = if d.score >= HIGH_CONFIDENCE {
            "HIGH"
        } else if d.score >= MIN_SCORE_FOR_MATCH {
            "LIKELY"
        } else {
            "WEAK"
        };
        // The ordinal is a ranking position, not a handle -- naming the fix-id on
        // the same line stops it reading like something `rocm fix` would accept.
        // Users were typing `rocm fix #1` because the two were shown apart, with
        // only the ordinal looking like an identifier.
        let _ = writeln!(
            out,
            "#{} ({}) [{tier} score={}/100] {}",
            i + 1,
            d.id,
            d.score,
            d.title
        );
        let _ = writeln!(out, "   id: {}", d.id);
        // A finding's lines may cite a path or version the probe read: fix-8
        // names the HIP library torch loaded, fix-6 builds its commands from
        // ROCM_PATH. Each is escaped as printed. A command that would need it
        // is printed escaped but commented out, since an escaped path pasted
        // into a shell names a folder that does not exist. The test is on the
        // finished string, so a host value that itself holds a backslash and
        // a line break passes as a continued command.
        for ev in &d.evidence {
            let _ = writeln!(out, "   - {}", ascii_for_display(ev));
        }
        // Said only once the symptom contributed to something in this report:
        // a finding about the host can outrank the one the symptom added to,
        // and the ranking alone reads as if the symptom lay behind it. With no
        // symptom, or one that contributed to nothing, every row would carry it
        // and it would say nothing.
        //
        // `symptom_matched_any` reads the whole report, not only the rows
        // `--top` shows. When the only entry the symptom contributed to is cut
        // off, every row shown carries the note, which is still true of each,
        // and the "Showing N of M" line below says more were found.
        if symptom_matched_any && !d.symptom_matched {
            let _ = writeln!(out, "   {SYMPTOM_DID_NOT_CONTRIBUTE_NOTE}");
        }
        if let Some(fix) = &d.fix {
            let _ = writeln!(out, "   plan: {}", ascii_for_display(&fix.summary));
            let mut commented_out = false;
            for c in &fix.commands {
                if command_prints_as_is(c) {
                    let _ = writeln!(out, "     $ {c}");
                } else if c.trim_start().starts_with('#') {
                    // Already a comment: nothing in it runs.
                    let _ = writeln!(out, "     $ {}", ascii_for_display(c));
                } else {
                    let _ = writeln!(out, "     $ # {}", ascii_for_display(c));
                    commented_out = true;
                }
            }
            if commented_out {
                let _ = writeln!(out, "     $ {ESCAPED_COMMAND_NOTE}");
            }
            let flags = crate::fix::format_flags(
                fix.needs_sudo,
                fix.needs_reboot,
                fix.needs_relogin,
                fix.class,
                fix.needs.as_deref(),
            );
            let _ = writeln!(out, "   flags: {}", flags.join(", "));
            for n in &fix.notes {
                let _ = writeln!(out, "   note: {}", ascii_for_display(n));
            }
            if !fix.verify.is_empty() {
                if command_prints_as_is(&fix.verify) {
                    let _ = writeln!(out, "   verify after fix: {}", fix.verify);
                } else {
                    let _ = writeln!(
                        out,
                        "   verify after fix (escaped, not runnable as printed; the same \
                         command with `--json` holds it exactly): {}",
                        ascii_for_display(&fix.verify)
                    );
                }
            }
        }
        // Every finding carries the command that acts on it. Previously only the
        // summary at the end named one, and only when some match cleared
        // HIGH_CONFIDENCE -- so a report of low-confidence matches showed ids but
        // never said what to run, which is what sent users guessing at the
        // ordinal.
        //
        // Unconditional, including for a `DIAGNOSE-ONLY` cause: `rocm fix` has
        // an answer for every id in the catalog, and for that class the answer
        // is to name the problem and change nothing. The `flags:` line above
        // already said so, so the command is not a promise of a repair.
        let _ = writeln!(out, "   apply with: rocm fix {}", d.id);
        out.push('\n');
    }

    // A truncated list must say so: otherwise the matches shown read as
    // everything the CLI found.
    let shown = report.matched.len().min(top);
    if report.matched.len() > shown {
        let _ = writeln!(
            out,
            "Showing {shown} of {} matches; pass `--top {}` to see the rest.\n",
            report.matched.len(),
            report.matched.len()
        );
    }

    // The closing line names the cause the list above ranks first, so it reads
    // the ranking `run_all_checks` (in `catalog.rs`) built rather than searching
    // `matched` again by score. A search for the first HIGH_CONFIDENCE row named
    // a lower-ranked one whenever a cause with precedence (a GPU the process
    // cannot reach) ranked above a higher-scoring one (ROCMAI-785).
    if let Some(first) = report.matched.iter().find(|d| !is_advice_only(d)) {
        if first.score >= HIGH_CONFIDENCE {
            let _ = writeln!(out, "Next step: run `rocm fix {}`.", first.id);
        } else {
            // Below the threshold the caution still stands, but it is advice
            // about confidence -- not a reason to withhold the command. Ending
            // here was the bug: the user was told to confirm more evidence and
            // given nothing to run once they had.
            out.push_str(
                "The top-ranked cause is below the HIGH_CONFIDENCE threshold. Confirm one more piece of evidence before applying.\n",
            );
            let _ = writeln!(
                out,
                "When you are ready, run `rocm fix {}` (the top-ranked cause), or use the `apply with:` line of whichever cause fits.",
                first.id
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnose::test_support::linux_base;
    use crate::diagnose::{Diagnosis, Fix, diagnose};

    #[test]
    fn rendering_offers_a_command_for_a_diagnose_only_cause_that_ranks_first() {
        // The reason this entry is a `DIAGNOSE-ONLY` catalog member rather than
        // a `fix: None`: the report promises an `apply with:` line for every
        // cause, README and `--help` repeat that promise, and `rocm fix` has to
        // keep it for this id too. What marks it as unfixable is the flags
        // line, not a missing command.
        let report = DiagnoseReport {
            matched: vec![
                Diagnosis {
                    id: "info-20-gpu-no-rocm-support".to_owned(),
                    title: "GPU has no ROCm/HIP support".to_owned(),
                    score: 60,
                    evidence: vec!["gfx90c has no ROCm/HIP runtime build".to_owned()],
                    fix: Some(Fix {
                        fix_id: "info-20-gpu-no-rocm-support".to_owned(),
                        summary: "No ROCm/HIP runtime build exists for this architecture."
                            .to_owned(),
                        class: crate::fix::FixClass::DiagnoseOnly,
                        ..Fix::default()
                    }),
                    ..Diagnosis::default()
                },
                Diagnosis {
                    id: "fix-9-igpu-dgpu".to_owned(),
                    title: "iGPU+dGPU collision".to_owned(),
                    score: 55,
                    evidence: vec!["both an AMD APU and an AMD discrete GPU".to_owned()],
                    fix: Some(Fix {
                        fix_id: "fix-9-igpu-dgpu".to_owned(),
                        summary: "Pin HIP_VISIBLE_DEVICES.".to_owned(),
                        ..Fix::default()
                    }),
                    ..Diagnosis::default()
                },
            ],
            has_match: true,
            min_score_for_match: MIN_SCORE_FOR_MATCH,
            high_confidence_threshold: HIGH_CONFIDENCE,
            route_when_no_match: Route {
                target: "github".to_owned(),
                url: "https://example.invalid".to_owned(),
            },
            out_of_scope: None,
            model: None,
            provenance: None,
            python_environment: None,
        };
        let out = render_report_text(&report, 5);
        assert!(
            out.contains("apply with: rocm fix info-20-gpu-no-rocm-support"),
            "every cause carries the command that acts on it, this one included:\n{out}"
        );
        assert!(
            out.contains("no reliable fix (`rocm fix` will NOT change anything)"),
            "and the flags line is what says the command will not repair anything:\n{out}"
        );
        assert!(
            out.contains("`apply with:` line"),
            "the closing pointer to the runnable causes survives unchanged:\n{out}"
        );
    }

    #[test]
    fn a_low_confidence_report_still_names_a_command_to_run() {
        // The reported case: every match below HIGH_CONFIDENCE. The report used
        // to end at "confirm one more piece of evidence" and never say what to
        // run, so users guessed at the `#1` ordinal.
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        let report = diagnose(&e, "");
        assert!(
            report.matched.iter().all(|d| d.score < HIGH_CONFIDENCE),
            "fixture must stay below the threshold for this test to mean anything"
        );

        let out = render_report_text(&report, 5);
        assert!(
            out.contains("below the HIGH_CONFIDENCE threshold"),
            "the confidence caution must survive:\n{out}"
        );
        assert!(
            out.contains("rocm fix fix-4-render-group"),
            "a below-threshold report must still name a runnable command:\n{out}"
        );
    }

    #[test]
    fn every_reported_cause_carries_its_own_apply_command() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        let report = diagnose(&e, "");
        let out = render_report_text(&report, 5);

        let applies = out.matches("apply with: rocm fix ").count();
        let shown = report.matched.len().min(5);
        assert_eq!(
            applies, shown,
            "each of the {shown} shown causes needs its own command:\n{out}"
        );
        for d in report.matched.iter().take(shown) {
            assert!(
                out.contains(&format!("apply with: rocm fix {}", d.id)),
                "no command for {}:\n{out}",
                d.id
            );
        }
    }

    #[test]
    fn the_ranking_position_is_shown_with_the_id_it_stands_for() {
        // `#1` alone looked like a handle `rocm fix` would take. Pairing it with
        // the id on the same line is what stops that read.
        let mut e = linux_base();
        e.in_render_group = Some(false);
        let report = diagnose(&e, "");
        let out = render_report_text(&report, 5);
        let top = &report.matched[0];
        assert!(
            out.contains(&format!("#1 ({})", top.id)),
            "the ordinal must name the id it refers to:\n{out}"
        );
    }

    #[test]
    fn a_truncated_report_says_it_was_truncated() {
        let mut e = linux_base();
        e.in_render_group = Some(false);
        e.in_video_group = Some(false);
        let report = diagnose(&e, "");
        if report.matched.len() < 2 {
            return; // nothing to truncate on this fixture
        }
        let out = render_report_text(&report, 1);
        assert!(
            out.contains("Showing 1 of"),
            "a truncated list must not read as the complete set:\n{out}"
        );
    }

    /// Routing must stay defined for every framework the probe can report, and
    /// must not claim targets it can never reach.
    ///
    /// The catalog docs previously advertised lemonade / ollama / lm-studio
    /// routing that no probe could ever trigger; this pins the reachable set so
    /// a re-added arm has to come with a probe that reaches it.
    ///
    /// The list below is **hand-maintained**: its first four entries mirror what
    /// `Examination::probe` sets in `examine/framework.rs`, and the rest are names the
    /// probe never returns, kept so a re-added arm for one of them shows up.
    /// Neither half is derived from that code, so adding a fifth framework to
    /// the probe will not fail this test — see the note on
    /// [`route_when_no_match`] for the three places to edit.
    #[test]
    fn routing_targets_cover_every_framework_the_probe_reports() {
        let mut targets = Vec::new();
        // The first four are what `rocm examine` can actually report. The last
        // three never come back from the probe, and are here precisely for
        // that reason: `route_when_no_match` once carried arms for them, and
        // removing those arms is what this test pins. Without these values in
        // the loop, restoring `"lemonade" => "lemonade"` changes nothing the
        // assertion below observes, and the CLI could go back to advertising
        // routing the probe can never reach with every test still green. With
        // them, an unreachable arm grows the target set and fails loudly.
        for framework in [
            "skipped",
            "pytorch",
            "llama-cpp",
            "unknown",
            "lemonade",
            "ollama",
            "lm-studio",
        ] {
            let e = Examination {
                framework: framework.to_owned(),
                ..Examination::default()
            };
            let route = route_when_no_match(&e);
            assert!(
                route.url.starts_with("http"),
                "{framework}: routed to a non-URL {:?}",
                route.url
            );
            targets.push(route.target);
        }
        targets.sort_unstable();
        targets.dedup();
        assert_eq!(
            targets,
            vec!["llama-cpp", "pytorch", "rocm-core"],
            "the reachable routing targets changed; update the docs in \
             skills/rocm-doctor/reference.md (and the amd/skills copy) to match"
        );
    }

    /// The cause block for `id` in rendered `out`: its header line and every
    /// line under it up to the blank line that ends it.
    fn block(out: &str, id: &str) -> String {
        let marker = format!("({id})");
        out.lines()
            .skip_while(|l| !l.contains(&marker))
            .take_while(|l| !l.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The note and the field it renders are asserted together: the text
    /// claims the symptom did not contribute, and the report's own field is
    /// what says so.
    #[test]
    fn a_cause_the_symptom_did_not_contribute_to_says_so_in_the_text() {
        let mut e = linux_base();
        e.env
            .insert("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned());
        let report = diagnose(&e, "hipErrorNoBinaryForGpu: HSA_STATUS_ERROR_INVALID_ISA");
        let out = render_report_text(&report, 20);
        for d in &report.matched {
            let shown = block(&out, &d.id);
            assert!(!shown.is_empty(), "{} was not rendered:\n{out}", d.id);
            assert_eq!(
                shown.contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
                !d.symptom_matched,
                "the note must appear exactly where the symptom did not contribute ({}):\n{out}",
                d.id
            );
        }
        let host = report
            .matched
            .iter()
            .find(|d| d.id == "fix-2-unset-override")
            .expect("the override is listed");
        assert!(!host.symptom_matched);
        assert!(
            block(&out, &host.id).contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
            "{out}"
        );
    }

    #[test]
    fn without_a_symptom_no_cause_carries_the_note() {
        let mut e = linux_base();
        e.env
            .insert("HSA_OVERRIDE_GFX_VERSION".to_owned(), "11.0.0".to_owned());
        let report = diagnose(&e, "");
        assert!(!report.matched.is_empty(), "something must be listed");
        let out = render_report_text(&report, 20);
        assert!(
            !out.contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
            "with nothing pasted the note would sit on every cause and say nothing:\n{out}"
        );
    }

    /// The rule for `--top`: the note is decided per row from the whole
    /// report, so when the only entry the symptom contributed to is cut off,
    /// the row shown still carries it, which is true of that row, and the
    /// truncation line says there is more.
    #[test]
    fn a_contributed_entry_past_top_still_marks_the_rows_shown() {
        let row = |id: &str, score: i32, symptom_matched: bool| Diagnosis {
            id: id.to_owned(),
            title: id.to_owned(),
            score,
            symptom_matched,
            ..Diagnosis::default()
        };
        let report = DiagnoseReport {
            matched: vec![
                row("fix-host-only", 60, false),
                row("fix-from-the-paste", 40, true),
            ],
            has_match: true,
            min_score_for_match: MIN_SCORE_FOR_MATCH,
            high_confidence_threshold: HIGH_CONFIDENCE,
            route_when_no_match: upstream_route("rocm-core"),
            out_of_scope: None,
            model: None,
            provenance: None,
            python_environment: None,
        };
        let out = render_report_text(&report, 1);
        assert!(
            block(&out, "fix-host-only").contains(SYMPTOM_DID_NOT_CONTRIBUTE_NOTE),
            "{out}"
        );
        assert!(!out.contains("(fix-from-the-paste)"), "{out}");
        assert!(out.contains("Showing 1 of 2"), "{out}");
    }

    /// The out-of-scope reason can come from a remote peer's `examine --json`,
    /// so it is printed in ASCII like every other line (ROCMAI-543).
    #[test]
    fn an_out_of_scope_reason_is_printed_in_ascii() {
        let report = DiagnoseReport {
            matched: Vec::new(),
            has_match: false,
            min_score_for_match: MIN_SCORE_FOR_MATCH,
            high_confidence_threshold: HIGH_CONFIDENCE,
            route_when_no_match: upstream_route("rocm-core"),
            out_of_scope: Some("no support for jos\u{e9}'s platform".to_owned()),
            model: None,
            provenance: None,
            python_environment: None,
        };
        let out = render_report_text(&report, 5);
        assert!(out.is_ascii(), "{out}");
        assert!(out.contains("jos"), "{out}");
    }

    #[test]
    fn no_match_routes_upstream() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        let report = diagnose(&e, "");
        assert!(report.matched.is_empty());
        assert!(!report.has_match());
        assert_eq!(report.route_when_no_match.target, "pytorch");
        assert!(report.route_when_no_match.url.contains("pytorch/pytorch"));
    }

    #[test]
    fn no_match_default_route_is_rocm_core() {
        let e = linux_base();
        let report = diagnose(&e, "");
        assert_eq!(report.route_when_no_match.target, "rocm-core");
    }

    /// A diagnosis pointed at a project environment opens with what it read
    /// there, so a user whose app brings its own Python sees which torch the
    /// framework entries describe and which HIP library that torch loaded.
    #[test]
    fn a_report_on_a_named_environment_opens_with_its_torch_and_hip_library() {
        let mut e = linux_base();
        e.framework = "pytorch".to_owned();
        e.framework_version = "2.7.1+rocm6.4".to_owned();
        e.framework_rocm_version = "hip=6.4.43482".to_owned();
        e.framework_source = "python-flag".to_owned();
        e.framework_hip_library = "/opt/rocm-6.4.0/lib/libamdhip64.so.6".to_owned();
        let mut report = diagnose(&e, "");
        report.python_environment = crate::diagnose::PythonEnvironment::from_examination(
            &interpreter(
                "/srv/comfy/venv/bin/python",
                crate::InterpreterOrigin::PythonFlag,
            ),
            &e,
        );
        let out = render_report_text(&report, 5);
        assert!(
            out.starts_with(
                "Python environment: /srv/comfy/venv/bin/python (from --python)\n  \
                 torch: 2.7.1+rocm6.4 -- a ROCm build (HIP 6.4.43482)\n  \
                 HIP runtime library loaded: /opt/rocm-6.4.0/lib/libamdhip64.so.6\n\n"
            ),
            "{out}"
        );
        let json = render_report_json(&report).unwrap();
        assert!(json.contains("\"python_environment\""), "{json}");
        assert!(json.contains("libamdhip64.so.6"), "{json}");
    }

    #[test]
    fn the_environment_lines_say_what_kind_of_torch_it_is() {
        let lines = |torch_version: &str, torch_build: &str, directml: bool| {
            python_environment_lines(&PythonEnvironment {
                interpreter: "/env/bin/python".to_owned(),
                source: "python-flag".to_owned(),
                torch_version: torch_version.to_owned(),
                torch_build: torch_build.to_owned(),
                directml,
                hip_library: String::new(),
            })
        };
        assert_eq!(
            lines("2.9.0+cpu", "", false),
            "Python environment: /env/bin/python (from --python)\n  \
             torch: 2.9.0+cpu -- a CPU-only build\n  HIP runtime library loaded: none found\n"
        );
        assert!(
            lines("2.4.1", "", true).contains("a CPU-only build, with torch-directml beside it")
        );
        assert!(lines("2.5.0+cu121", "cuda=12.1", false).contains("a CUDA build (CUDA 12.1)"));
        assert_eq!(
            lines("", "", false),
            "Python environment: /env/bin/python (from --python)\n  \
             torch: not read (it did not import, or the interpreter did not answer)\n"
        );
    }

    /// The paths in the header come from the host, so an accented folder or a
    /// line break in one is escaped: the text report stays ASCII (ROCMAI-543),
    /// and a path cannot add a line that reads as the report's own.
    #[test]
    fn the_environment_lines_escape_what_the_probe_read() {
        let out = python_environment_lines(&PythonEnvironment {
            interpreter: "/home/jos\u{e9}/venv/bin/python".to_owned(),
            source: "python-flag".to_owned(),
            torch_version: "2.7.1+rocm6.4".to_owned(),
            torch_build: "hip=6.4\u{2014}x".to_owned(),
            directml: false,
            hip_library: "/home/jos\u{e9}/lib\n  torch: 9.9/libamdhip64.so.6".to_owned(),
        });
        assert_eq!(
            out,
            "Python environment: /home/jos\\u{e9}/venv/bin/python (from --python)\n  \
             torch: 2.7.1+rocm6.4 -- a ROCm build (HIP 6.4\\u{2014}x)\n  \
             HIP runtime library loaded: /home/jos\\u{e9}/lib\\n  torch: 9.9/libamdhip64.so.6\n"
        );
        assert_eq!(
            ascii_for_display("C:\\Users\\me \"x\"\t\u{1f525}"),
            "C:\\Users\\me \"x\"\\t\\u{1f525}"
        );
    }

    /// A fix's command can span lines on purpose; escaping what the probe
    /// read into a finding must not flatten it. A command naming a path
    /// outside ASCII (fix-6's `export PATH`, built from ROCM_PATH) cannot be
    /// both ASCII and runnable, so it is printed escaped and commented out: a
    /// shell given the escape would add a folder that does not exist.
    #[test]
    fn a_fix_command_keeps_its_line_break_and_a_finding_escapes_its_path() {
        let mut report = diagnose(&linux_base(), "");
        report.matched = vec![Diagnosis {
            id: "fix-8-wheel-rocm".to_owned(),
            score: 80,
            evidence: vec!["torch loads the HIP runtime library /home/jos\u{e9}/lib\nx".to_owned()],
            fix: Some(Fix {
                commands: vec![
                    "pip install torch \\\n  --index-url https://example.invalid".to_owned(),
                    "export PATH=\"/home/jos\u{e9}/rocm/bin:$PATH\"".to_owned(),
                    "echo 'x' >> /home/jos\u{e9}/.bashrc".to_owned(),
                    "# ROCm sits in /home/jos\u{e9}/rocm".to_owned(),
                ],
                verify: "ls /home/jos\u{e9}/rocm".to_owned(),
                summary: "Add /home/jos\u{e9}/rocm/bin to PATH".to_owned(),
                notes: vec!["ROCm sits in /home/jos\u{e9}/rocm".to_owned()],
                ..Fix::default()
            }),
            ..Diagnosis::default()
        }];
        let out = render_report_text(&report, 5);
        assert!(out.is_ascii(), "{out}");
        assert!(
            out.contains("   - torch loads the HIP runtime library /home/jos\\u{e9}/lib\\nx\n"),
            "{out}"
        );
        assert!(
            out.contains("     $ pip install torch \\\n  --index-url https://example.invalid\n"),
            "{out}"
        );
        assert!(
            out.contains(&format!(
                "     $ # export PATH=\"/home/jos\\u{{e9}}/rocm/bin:$PATH\"\n     \
                 $ # echo 'x' >> /home/jos\\u{{e9}}/.bashrc\n     \
                 $ # ROCm sits in /home/jos\\u{{e9}}/rocm\n     $ {ESCAPED_COMMAND_NOTE}\n"
            )),
            "{out}"
        );
        assert!(
            out.contains("   verify after fix (escaped, not runnable as printed; ")
                && out.contains("): ls /home/jos\\u{e9}/rocm\n"),
            "{out}"
        );
        assert!(
            out.contains("   plan: Add /home/jos\\u{e9}/rocm/bin to PATH\n")
                && out.contains("   note: ROCm sits in /home/jos\\u{e9}/rocm\n"),
            "{out}"
        );
        // `--json`, which the note points at, decodes to the commands as built.
        let json: serde_json::Value =
            serde_json::from_str(&render_report_json(&report).unwrap()).unwrap();
        let fix = &json["matched"][0]["fix"];
        assert_eq!(
            fix["commands"][1].as_str(),
            Some("export PATH=\"/home/jos\u{e9}/rocm/bin:$PATH\"")
        );
        assert_eq!(fix["verify"].as_str(), Some("ls /home/jos\u{e9}/rocm"));
        // A line break that does not continue a command after `\` is a host
        // value's, and would start a line of its own.
        assert!(command_prints_as_is("a \\\n  b"));
        assert!(!command_prints_as_is("export PATH=\"/opt/a\nb/bin:$PATH\""));
        assert!(!command_prints_as_is("ls /opt/a\rb"));
        // No line runs the escaped path.
        assert!(
            !out.lines().any(
                |line| line.contains("jos\\u{e9}") && line.trim_start().starts_with("$ export")
            ),
            "{out}"
        );
    }

    fn interpreter(python: &str, origin: crate::InterpreterOrigin) -> crate::FrameworkInterpreter {
        crate::FrameworkInterpreter {
            python: python.into(),
            library_paths: Vec::new(),
            origin,
        }
    }

    /// Only a torch read from a project environment is described this way: a
    /// report on the managed runtime or the `PATH` interpreter carries none,
    /// and its JSON says so with `null`.
    #[test]
    fn no_environment_is_described_for_the_managed_runtime() {
        let mut e = linux_base();
        e.framework_source = "managed-runtime".to_owned();
        let runtime = interpreter("/rt/bin/python", crate::InterpreterOrigin::ManagedRuntime);
        assert_eq!(
            crate::diagnose::PythonEnvironment::from_examination(&runtime, &e),
            None
        );
        let json: serde_json::Value =
            serde_json::from_str(&render_report_json(&diagnose(&e, "")).unwrap()).unwrap();
        assert_eq!(
            json["python_environment"],
            serde_json::Value::Null,
            "{json}"
        );
    }

    /// A named environment with no torch to read is still reported, as itself.
    #[test]
    fn a_named_environment_without_torch_is_still_described() {
        // The version and build are set on purpose: the probe sets them with
        // the framework name, so only the "is it pytorch" gate in
        // `from_examination` keeps another framework's values out of the
        // environment's torch fields.
        let mut e = linux_base();
        e.framework = "llama-cpp".to_owned();
        e.framework_version = "b4000".to_owned();
        e.framework_rocm_version = "hip=6.4.43482".to_owned();
        // The same for the two fields only the torch probe sets, and only once
        // it has found torch: the examination below is built by hand to hold
        // them without a torch, which the probe never produces, so this pins
        // that `from_examination` does not rely on that.
        e.framework_directml = true;
        e.framework_hip_library = "/env/lib/libamdhip64.so.6".to_owned();
        let environment = crate::diagnose::PythonEnvironment::from_examination(
            &interpreter("/env/bin/python", crate::InterpreterOrigin::PythonFlag),
            &e,
        )
        .expect("a project environment");
        assert_eq!(environment.source, "python-flag");
        assert!(environment.torch_version.is_empty());
        assert!(environment.torch_build.is_empty());
        assert!(!environment.directml);
        assert!(environment.hip_library.is_empty());
    }
}
