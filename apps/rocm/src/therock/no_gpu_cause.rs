// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The finding `rocm diagnose` ranks first, quoted in the refusals `rocm install
//! sdk` makes when no AMD GPU was detected.
//!
//! The refusals quote the answer instead of leaving the user to run `rocm
//! diagnose` and copy it. `rocm diagnose` only reads the machine (it installs
//! nothing and applies no fix), so there is nothing to ask consent for: the
//! install runs the same examination in-process and prints the answer. The text
//! is the same on a terminal, under `--yes`, in CI and for an agent; no prompt is
//! shown, and the refusal and its exit code are the same whether or not a cause
//! is quoted (`resolve_family` in `family.rs` bails either way).
//!
//! [`top_cause`] probes through `diagnose_cmd::probe_this_host`, the function
//! `rocm diagnose` itself calls, and ranks with the same `run_diagnose`, so the
//! quoted cause is the one `#1` of the command's own output.

use rocm_core::DiagnoseReport;

/// What the quoted line starts with. It says what is true of the line by
/// construction, that `rocm diagnose` ranks this first on this host, and stops
/// short of "this is why no GPU was found": the catalog ranks every finding on
/// the host, including ones unrelated to why no GPU is visible, so the line is
/// the command's answer, not a diagnosis of the refusal.
const RANKED_FIRST_PREFIX: &str = "Ranked first by `rocm diagnose`:";

/// The most evidence lines quoted under the cause. The full list is one
/// `rocm diagnose` away, and a refusal is read for its first lines.
const MAX_EVIDENCE_LINES: usize = 2;

/// The first-ranked cause on this machine, rendered for a refusal, or `None`
/// when `rocm diagnose` would not name one.
pub(super) fn top_cause() -> Option<String> {
    let examination = crate::diagnose_cmd::probe_this_host();
    render_top_cause(&rocm_core::run_diagnose(&examination, ""))
}

/// The head of `report.matched`, as text, when it is an established cause.
///
/// `matched` is rarely empty even on a healthy machine, because several checkers
/// open with a nonzero score for a situation that is merely possibly relevant, so
/// the head is quoted only when [`DiagnoseReport::has_match`] says a cause cleared
/// `min_score_for_match`. `rocm diagnose` ranks a cause that cleared it ahead of
/// every one that did not (`run_all_checks` in `diagnose/catalog.rs`), so with a
/// match the head is that cause. Nothing is quoted for a platform the catalog does
/// not cover (`out_of_scope`) or when the head is the Windows driver-age advice,
/// which `rocm diagnose` prints as advice and never as the cause.
fn render_top_cause(report: &DiagnoseReport) -> Option<String> {
    if report.out_of_scope.is_some() || !report.has_match() {
        return None;
    }
    let first = report.matched.first()?;
    if first.score < report.min_score_for_match
        || first.id == rocm_core::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID
    {
        return None;
    }
    let mut text = format!("{RANKED_FIRST_PREFIX} {} ({})", first.title, first.id);
    for evidence in first.evidence.iter().take(MAX_EVIDENCE_LINES) {
        text.push_str("\n  - ");
        text.push_str(evidence);
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::Diagnosis;

    fn diagnosis(id: &str, score: i32, evidence: &[&str]) -> Diagnosis {
        Diagnosis {
            id: id.to_owned(),
            title: format!("title of {id}"),
            score,
            evidence: evidence.iter().map(|e| (*e).to_owned()).collect(),
            ..Diagnosis::default()
        }
    }

    /// A report as the catalog builds it for a host with nothing wrong at all:
    /// `rocm_core::run_diagnose` of an empty examination, with `matched` set.
    fn report_min() -> i32 {
        rocm_core::run_diagnose(&rocm_core::Examination::default(), "").min_score_for_match
    }

    fn report_with(matched: Vec<Diagnosis>) -> DiagnoseReport {
        let mut report = rocm_core::run_diagnose(&rocm_core::Examination::default(), "");
        report.has_match = matched
            .iter()
            .any(|d| d.score >= report.min_score_for_match);
        report.matched = matched;
        report.out_of_scope = None;
        report
    }

    #[test]
    fn quotes_the_first_ranked_cause_with_its_first_evidence_lines() {
        let report = report_with(vec![
            diagnosis("fix-first", 90, &["a", "b", "c"]),
            diagnosis("fix-second", 95, &["z"]),
        ]);
        // The list order is the ranking, not the score: `fix-second` scores
        // higher and is still not the one quoted.
        assert_eq!(
            render_top_cause(&report).as_deref(),
            Some("Ranked first by `rocm diagnose`: title of fix-first (fix-first)\n  - a\n  - b")
        );
    }

    #[test]
    fn quotes_nothing_when_no_cause_cleared_the_threshold() {
        let report = report_with(vec![diagnosis("fix-weak", report_min() - 1, &["x"])]);
        assert_eq!(render_top_cause(&report), None);
        assert_eq!(render_top_cause(&report_with(Vec::new())), None);
    }

    #[test]
    fn quotes_nothing_for_a_platform_the_catalog_does_not_cover() {
        let mut report = report_with(vec![diagnosis("fix-first", 90, &["a"])]);
        report.out_of_scope = Some("no entries here".to_owned());
        assert_eq!(render_top_cause(&report), None);
    }

    #[test]
    fn does_not_present_the_driver_age_advice_as_the_cause() {
        let report = report_with(vec![diagnosis(
            rocm_core::windows_driver::DISPLAY_DRIVER_OLD_FIX_ID,
            90,
            &["a"],
        )]);
        assert_eq!(render_top_cause(&report), None);
    }
}
