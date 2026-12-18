// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! `cargo xtask xfail-hint`: an advisory pull-request note that warns when a
//! pull request claiming to fix a bug leaves a stale known-failure marker behind.
//!
//! The end-to-end suite records per-scenario expected failures ("xfail") in
//! `tests/e2e-cucumber/expectations.toml`, each keyed to a ticket by its `bug`
//! field. When that bug is fixed the row goes stale, but the reconciler only
//! notices if the fix's CI lane happens to exercise the very platform and engine
//! the row is keyed to; otherwise the stale row lurks until an unrelated later PR
//! turns red with a mis-attributed XPASS.
//!
//! This check closes that gap at authoring time: it collects every ticket id the
//! pull request references (title, body, commit messages) and, when one of them
//! still has a live xfail row, prints a markdown note asking the author to remove
//! or narrow it. CI appends the output to the job's step summary.
//!
//! Ticket ids are matched in two shapes so the check keeps working as the project
//! opens to public GitHub issues: a project tracker id (`ABC-123`) and a GitHub
//! issue reference (`#123`), bare or after a closing keyword. A bare `#123`
//! sometimes means "pull request 123" rather than "issue 123", so the check can
//! occasionally nudge on an unrelated number. That is acceptable because the
//! check is advisory: a stray nudge costs a glance, whereas a missed stale marker
//! costs a mis-attributed failure on an unrelated pull request later.
//!
//! Advisory means a pull request's content never fails the command: every
//! outcome the content can produce, including a missing matrix, exits 0. A matrix
//! that cannot be read or parsed is an error, as it is for the e2e harness that
//! reads the same file. Only each row's `bug` field is read, with `toml`, not the e2e
//! crate's matrix parser, so this module takes no dependency on that crate. The
//! matrix path is fixed, never an argument, so a pull request's text cannot steer which file is read. A matrix that moved would
//! silence the hint without a sign; `the_hint_reads_every_bug_row_of_the_real_matrix`
//! fails when the committed file is missing or no longer parses to its rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use regex::Regex;

use crate::paths;

/// Repo-relative path of the expected-failure matrix.
const EXPECTATIONS_PATH: &str = "tests/e2e-cucumber/expectations.toml";

/// Each referenced ticket that still has a live xfail row, with the scenarios
/// those rows belong to (sorted, without repeats).
type StaleHits = BTreeMap<String, Vec<String>>;

/// What one run has to report.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    /// A referenced ticket still has live xfail rows: the markdown note.
    Note(String),
    /// No referenced ticket has a live xfail row.
    NoHits,
    /// There is no matrix to check against, so there is nothing to say.
    NoMatrix,
}

/// Every ticket id referenced in `text`, in both shapes.
fn extract_ticket_refs(text: &str) -> BTreeSet<String> {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `ticket_refs_are_matched_in_both_shapes` compiles it on every test run"
    )]
    static TRACKER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b[A-Z][A-Z0-9]+-\d+\b").expect("static pattern"));
    // `regex` has no look-behind, so the character before `#` is part of the match
    // and the reference is its first group. A `#` after a word character or a
    // slash (a URL path, `abc#1`) is not a reference.
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern; `ticket_refs_are_matched_in_both_shapes` compiles it on every test run"
    )]
    static GITHUB: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:^|[^\w/])(#\d+)\b").expect("static pattern"));

    let mut refs: BTreeSet<String> = TRACKER
        .find_iter(text)
        .map(|found| found.as_str().to_string())
        .collect();
    refs.extend(
        GITHUB
            .captures_iter(text)
            .filter_map(|caps| caps.get(1))
            .map(|found| found.as_str().to_string()),
    );
    refs
}

/// Map each ticket id that has xfail rows to the scenario ids of those rows.
///
/// Takes the contents of `expectations.toml`: a table keyed by scenario id, each
/// value an array of rows, each row optionally carrying a `bug` ticket id. Ids are
/// taken verbatim, with no assumption about the tracker prefix. A key whose value
/// is not an array of tables, and a row without a non-empty string `bug`, name no
/// bug and are skipped.
fn live_xfail_bugs(expectations_toml: &str) -> Result<BTreeMap<String, Vec<String>>> {
    let table: toml::Table =
        toml::from_str(expectations_toml).context("the expectations matrix is not valid TOML")?;
    let mut bugs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (scenario_id, rows) in &table {
        let Some(rows) = rows.as_array() else {
            continue;
        };
        for bug in rows
            .iter()
            .filter_map(|row| row.get("bug")?.as_str())
            .filter(|bug| !bug.is_empty())
        {
            bugs.entry(bug.to_string())
                .or_default()
                .push(scenario_id.clone());
        }
    }
    Ok(bugs)
}

/// The tickets the pull request references that still have live xfail rows.
fn find_stale_hits(
    referenced: &BTreeSet<String>,
    bugs: &BTreeMap<String, Vec<String>>,
) -> StaleHits {
    bugs.iter()
        .filter(|(bug, _)| referenced.contains(*bug))
        .map(|(bug, scenarios)| {
            let unique: BTreeSet<&String> = scenarios.iter().collect();
            (
                bug.clone(),
                unique.into_iter().cloned().collect::<Vec<String>>(),
            )
        })
        .collect()
}

/// The advisory markdown note, naming each stale ticket and its scenarios.
fn format_note(hits: &StaleHits) -> String {
    let mut lines = vec![
        "### Stale expected-failure marker?".to_string(),
        String::new(),
        "This pull request references bug(s) that still have expected-failure (xfail) rows in \
         `tests/e2e-cucumber/expectations.toml`. If this PR fixes the bug, remove or narrow the \
         matching row(s) so a later unrelated PR does not go red with a mis-attributed XPASS:"
            .to_string(),
        String::new(),
    ];
    for (bug, scenarios) in hits {
        let scenarios = scenarios
            .iter()
            .map(|scenario| format!("`{scenario}`"))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("- **{bug}** — scenario(s): {scenarios}"));
    }
    lines.join("\n")
}

/// The stale hits for a pull request's text against the matrix's contents.
fn run_check(expectations_toml: &str, title: &str, body: &str, commits: &str) -> Result<StaleHits> {
    let text = [title, body, commits]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(find_stale_hits(
        &extract_ticket_refs(&text),
        &live_xfail_bugs(expectations_toml)?,
    ))
}

/// Read the matrix and the commit messages and decide what to report. A missing
/// matrix or commits file is not an error: there is nothing to check against, or
/// no commit text to add.
fn outcome_for(
    matrix: &Path,
    title: &str,
    body: &str,
    commits_file: Option<&Path>,
) -> Result<Outcome> {
    let commits = match commits_file.filter(|path| path.exists()) {
        Some(path) => {
            let bytes =
                fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
            String::from_utf8_lossy(&bytes).into_owned()
        }
        None => String::new(),
    };
    if !matrix.exists() {
        return Ok(Outcome::NoMatrix);
    }
    let expectations = fs::read_to_string(matrix)
        .with_context(|| format!("failed to read {}", matrix.display()))?;
    let hits = run_check(&expectations, title, body, &commits)?;
    Ok(if hits.is_empty() {
        Outcome::NoHits
    } else {
        Outcome::Note(format_note(&hits))
    })
}

pub(crate) fn run(title: &str, body: &str, commits_file: Option<&Path>) -> Result<()> {
    let matrix = paths::workspace_root()?.join(EXPECTATIONS_PATH);
    match outcome_for(&matrix, title, body, commits_file)? {
        // stdout is the note, which CI redirects to the step summary; nothing is
        // written there when there is nothing to report, only a trace in the log.
        Outcome::Note(note) => println!("{note}"),
        Outcome::NoHits => eprintln!("xfail hint: no referenced bug has a live xfail row."),
        Outcome::NoMatrix => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    const MATRIX: &str = r##"
[["serve-vllm-inference"]]
when = { effective_engine = "vllm" }
bug = "EAI-7333"
reason = "example"

[["serve-default-engine-inference"]]
when = {}
bug = "#123"
reason = "example"

[["serve-lemonade-inference"]]
when = { effective_engine = "lemonade", os = "linux" }
bug = "ROCMAI-898"
reason = "example"
"##;

    fn check(title: &str, body: &str, commits: &str) -> StaleHits {
        run_check(MATRIX, title, body, commits).expect("the example matrix parses")
    }

    fn hits(entries: &[(&str, &[&str])]) -> StaleHits {
        entries
            .iter()
            .map(|(bug, scenarios)| {
                (
                    (*bug).to_string(),
                    scenarios.iter().map(|s| (*s).to_string()).collect(),
                )
            })
            .collect()
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("xtask crate has a parent directory")
            .to_path_buf()
    }

    fn refs(text: &str) -> Vec<String> {
        extract_ticket_refs(text).into_iter().collect()
    }

    #[test]
    fn a_referenced_bug_with_a_live_xfail_row_is_named_with_its_scenario() {
        let found = check("", "Fixes EAI-7333 in the vllm path.", "");
        assert_eq!(found, hits(&[("EAI-7333", &["serve-vllm-inference"])]));
        let note = format_note(&found);
        assert!(note.contains("EAI-7333") && note.contains("serve-vllm-inference"));
    }

    #[test]
    fn a_closing_keyword_issue_reference_is_named() {
        assert_eq!(
            check("", "Fixes #123", ""),
            hits(&[("#123", &["serve-default-engine-inference"])])
        );
    }

    #[test]
    fn a_bare_issue_reference_is_named_because_recall_beats_precision() {
        assert_eq!(
            check("", "Follow-up to #123, same root cause.", ""),
            hits(&[("#123", &["serve-default-engine-inference"])])
        );
    }

    #[test]
    fn a_referenced_bug_without_an_xfail_row_is_silent() {
        assert!(check("", "Fixes EAI-9999, unrelated area.", "").is_empty());
    }

    #[test]
    fn a_pull_request_referencing_nothing_tracked_is_silent() {
        assert!(check("Refactor logging", "No ticket.", "").is_empty());
    }

    #[test]
    fn a_number_after_a_slash_or_a_word_in_a_url_is_not_an_issue_reference() {
        assert!(check("", "see https://example.test/pulls/#123 for context", "").is_empty());
        assert!(check("", "see https://example.test/page#123 for context", "").is_empty());
    }

    #[test]
    fn references_are_read_from_the_title_the_body_and_the_commit_messages() {
        let expected = hits(&[("EAI-7333", &["serve-vllm-inference"])]);
        assert_eq!(check("Fix EAI-7333", "", ""), expected);
        assert_eq!(check("", "Fix EAI-7333", ""), expected);
        assert_eq!(check("", "", "abc123 Fixes EAI-7333\n"), expected);
    }

    #[test]
    fn the_hint_follows_the_ids_in_the_matrix_and_hard_codes_none() {
        assert_eq!(
            check("", "Refs ROCMAI-898", ""),
            hits(&[("ROCMAI-898", &["serve-lemonade-inference"])])
        );
        assert!(check("", "Refs #897", "").is_empty());
    }

    #[test]
    fn ticket_refs_are_matched_in_both_shapes() {
        // Tracker ids: two or more leading capitals or digits, a dash, digits, and
        // a word boundary on both sides.
        assert_eq!(refs("EAI-7333 and ROCMAI-1"), ["EAI-7333", "ROCMAI-1"]);
        assert!(refs("A-1 xEAI-1 ABC-12x lower-12").is_empty());
        // GitHub references: `#` not after a word character or a slash, then
        // digits and a word boundary.
        assert_eq!(refs("#9 at the start"), ["#9"]);
        assert_eq!(refs("on a later line\n#12"), ["#12"]);
        assert_eq!(refs("(#5) and #1,#2"), ["#1", "#2", "#5"]);
        assert_eq!(refs("##5"), ["#5"]);
        assert_eq!(refs("#6#7"), ["#6"]);
        assert!(refs("x#3 a/#4 #12abc #").is_empty());
    }

    #[test]
    fn the_note_names_each_bug_once_with_its_scenarios_sorted_and_without_repeats() {
        let matrix = r#"
[["scenario-b"]]
bug = "EAI-2"
[["scenario-a"]]
bug = "EAI-2"
[["scenario-a"]]
bug = "EAI-2"
when = { os = "linux" }
[["scenario-c"]]
bug = "EAI-1"
[["scenario-d"]]
bug = ""
[["scenario-e"]]
reason = "no bug key"
"#;
        let found = run_check(matrix, "EAI-1 EAI-2", "", "").expect("the matrix parses");
        assert_eq!(
            found,
            hits(&[
                ("EAI-1", &["scenario-c"]),
                ("EAI-2", &["scenario-a", "scenario-b"])
            ])
        );
        assert_eq!(
            format_note(&found),
            "### Stale expected-failure marker?\n\
             \n\
             This pull request references bug(s) that still have expected-failure (xfail) rows in \
             `tests/e2e-cucumber/expectations.toml`. If this PR fixes the bug, remove or narrow the \
             matching row(s) so a later unrelated PR does not go red with a mis-attributed XPASS:\n\
             \n\
             - **EAI-1** — scenario(s): `scenario-c`\n\
             - **EAI-2** — scenario(s): `scenario-a`, `scenario-b`"
        );
    }

    #[test]
    fn a_matrix_that_is_not_valid_toml_is_an_error_not_silence() {
        let error = run_check("[[unterminated", "EAI-1", "", "").expect_err("invalid TOML");
        assert!(format!("{error:#}").contains("not valid TOML"), "{error:#}");
    }

    #[test]
    fn a_missing_matrix_is_silent_and_a_missing_commits_file_adds_no_text() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let matrix = dir.path().join("expectations.toml");
        let absent_commits = dir.path().join("no-commits.txt");
        assert_eq!(
            outcome_for(&matrix, "EAI-7333", "", Some(&absent_commits)).expect("no error"),
            Outcome::NoMatrix
        );
        fs::write(&matrix, MATRIX).expect("write the matrix");
        assert_eq!(
            outcome_for(&matrix, "no ticket", "", Some(&absent_commits)).expect("no error"),
            Outcome::NoHits
        );
        let commits = dir.path().join("commits.txt");
        fs::write(&commits, "Fixes EAI-7333\n").expect("write the commits");
        let Outcome::Note(note) = outcome_for(&matrix, "", "", Some(&commits)).expect("no error")
        else {
            panic!("a commit message naming a live bug is reported");
        };
        assert!(note.contains("**EAI-7333**"), "{note}");
    }

    #[test]
    fn commit_text_that_is_not_utf8_is_read_lossily_not_refused() {
        let dir = tempfile::tempdir().expect("scratch directory");
        let matrix = dir.path().join("expectations.toml");
        fs::write(&matrix, MATRIX).expect("write the matrix");
        let commits = dir.path().join("commits.txt");
        fs::write(&commits, b"caf\xe9 Fixes EAI-7333\n").expect("write the commits");
        assert!(matches!(
            outcome_for(&matrix, "", "", Some(&commits)).expect("no error"),
            Outcome::Note(_)
        ));
    }

    /// The matrix the hint reads is the e2e crate's `expectations.toml`, whose row
    /// schema that crate owns. This reads the committed file and holds the hint's
    /// reading of it to the rows it carries, so a change of the `bug` field's name
    /// or shape turns this red instead of silencing the hint.
    #[test]
    fn the_hint_reads_every_bug_row_of_the_real_matrix() {
        let path = repo_root().join("tests/e2e-cucumber/expectations.toml");
        assert!(path.ends_with(EXPECTATIONS_PATH));
        let text = fs::read_to_string(&path).expect("the committed matrix exists");
        let rows_naming_a_bug = text
            .lines()
            .filter(|line| line.trim_start().starts_with("bug"))
            .filter(|line| {
                line.split_once('=')
                    .is_some_and(|(key, _)| key.trim() == "bug")
            })
            .count();
        assert!(
            rows_naming_a_bug > 0,
            "the matrix has no `bug` rows to read"
        );
        let bugs = live_xfail_bugs(&text).expect("the committed matrix parses");
        let read: usize = bugs.values().map(Vec::len).sum();
        assert_eq!(
            read, rows_naming_a_bug,
            "the hint read {read} bug rows but the file has {rows_naming_a_bug}"
        );
    }
}
