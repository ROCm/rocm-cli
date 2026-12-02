// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Drift guard for the steps that end on a bare Escape in the `.feature`
//! files: the step after one must be a `Then` from [`WAITING_THENS`].
//!
//! Such a step writes one ESC byte and returns without waiting. crossterm's
//! unix input parser, `parse_event` in `src/event/sys/unix/parse.rs` of the
//! crossterm version in `Cargo.lock` (0.29), holds a lone ESC only while more
//! input is available and then decodes it together with the next byte: ESC ESC
//! becomes a single `KeyCode::Esc`, and ESC `q` becomes Alt+`q`. So a key sent
//! straight after a bare Escape can reach the dashboard in the same read and
//! swallow it. dash-68 sent two Escapes back to back and failed 10 of its
//! first 24 Strix Halo Ubuntu lane runs with the wizard still open.
//!
//! What keeps the next key in a later read is a step that waits for the screen
//! to show the Escape took effect. Being a `Then` does not make a step wait —
//! some read the screen once — and whether a wait proves the Escape landed
//! depends on what it waits for, which no text check can judge. So the steps
//! allowed after an Escape are listed by hand, and adding one is a review
//! decision: its definition must wait for something the Escape changes, not for
//! a marker that is already on screen.
//!
//! The list of steps that end on a bare Escape, [`BARE_ESCAPE_STEPS`], is
//! cross-checked against the step definitions under `tests/e2e/` by a text
//! scan, which catches the common slips and proves nothing beyond them. For
//! each `send("\x1b")` or `send("\u{1b}")` in a step body it looks at the first
//! driver send (`SENDS`) or `.wait_*`/`wait_for_frame(` call after it: no call
//! means the step ends on the Escape and must be listed, and a send first
//! fails the scan. It does not see an ESC written any other way, an ESC and
//! another key in one `send`, or a key sent through a helper function, and it
//! counts any wait as one, even a wait for a marker already on screen. Whether
//! a step's own Escape is safe is review, as `WAITING_THENS` is.
//!
//! This runs in the ordinary `cargo test` set, so the pattern is caught without
//! a lane run, where it would show only as an intermittent failure.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration-test crate: its helpers sit outside `#[test]` fns, and a failure must fail the test"
)]

use std::collections::BTreeSet;
use std::path::Path;

/// Steps whose definition ends by sending a bare ESC without waiting
/// (`press_escape` and `external_lifecycle_keys_do_nothing` in
/// `tests/e2e/dash_steps.rs`). Held to the step sources by
/// `bare_escape_steps_are_the_ones_whose_source_ends_on_a_bare_escape`.
const BARE_ESCAPE_STEPS: &[&str] = &[
    "the user presses Escape",
    "the user attempts to stop and restart the external models",
];

/// `Then` steps whose definition in `tests/e2e/dash_steps.rs` waits on the
/// screen for a marker the Escape before it removes or brings up.
const WAITING_THENS: &[&str] = &[
    "the dashboard menu is closed",
    "the dashboard menu is displayed",
    "the dashboard menu shows Options as the selected action",
    "the launcher front door is displayed",
    "the model list closes and the serve wizard stays open",
    "the serve wizard approval closes and the wizard stays open",
    "the serve wizard is closed",
    "the serve wizard is still open with the host unchanged",
    "the services manager is closed",
    "the Services overlay closes without an approval prompt or job",
    "the warning text is no longer displayed",
];

const STEP_KEYWORDS: &[&str] = &["Given ", "When ", "Then ", "And ", "But ", "* "];

/// Lines that start a scenario, and with it a new dashboard process.
const SCENARIO_KEYWORDS: &[&str] = &[
    "Scenario:",
    "Scenario Outline:",
    "Scenario Template:",
    "Example:",
];

/// The step text after its keyword, or `None` for a line that is not a step.
fn step_text(line: &str) -> Option<&str> {
    STEP_KEYWORDS.iter().find_map(|k| line.strip_prefix(k))
}

type Step<'a> = (usize, &'a str);

/// The runs of steps one feature file executes, one per scenario, each with
/// the steps that run in the same process before it: the feature's
/// `Background` and, inside a `Rule`, that rule's own. Lines inside doc strings
/// are not steps.
fn scenario_runs(text: &str) -> Vec<Vec<Step<'_>>> {
    #[derive(PartialEq)]
    enum Section {
        FeatureBackground,
        RuleBackground,
        Scenario,
        Other,
    }
    let mut feature_background: Vec<Step<'_>> = Vec::new();
    let mut rule_background: Vec<Step<'_>> = Vec::new();
    let mut runs: Vec<Vec<Step<'_>>> = Vec::new();
    let mut into = Section::Other;
    let mut in_rule = false;
    let mut in_doc_string = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.starts_with("\"\"\"") || line.starts_with("```") {
            in_doc_string = !in_doc_string;
            continue;
        }
        if in_doc_string {
            continue;
        }
        if line.starts_with("Rule:") {
            in_rule = true;
            rule_background.clear();
            into = Section::Other;
        } else if line.starts_with("Background:") {
            into = if in_rule {
                Section::RuleBackground
            } else {
                Section::FeatureBackground
            };
        } else if SCENARIO_KEYWORDS.iter().any(|k| line.starts_with(k)) {
            runs.push(
                feature_background
                    .iter()
                    .chain(&rule_background)
                    .copied()
                    .collect(),
            );
            into = Section::Scenario;
        } else if line.starts_with("Examples:") || line.starts_with("Scenarios:") {
            // An outline's table and its description are not steps, even where
            // a description line starts with a step keyword.
            into = Section::Other;
        } else if step_text(line).is_some() {
            let step = (n + 1, line);
            match into {
                Section::FeatureBackground => feature_background.push(step),
                Section::RuleBackground => rule_background.push(step),
                Section::Scenario => runs.last_mut().expect("a scenario was opened").push(step),
                Section::Other => {}
            }
        }
    }
    runs
}

fn is_bare_escape(line: &str) -> bool {
    step_text(line).is_some_and(|s| BARE_ESCAPE_STEPS.contains(&s))
}

/// Each bare-Escape step in `text` whose next step in the same run is not a
/// `Then` in [`WAITING_THENS`], as `(line number, next step)`, deduplicated:
/// a Background step is checked once per scenario it runs before. A bare
/// Escape that ends its run has nothing after it to swallow it.
fn offenders(text: &str) -> Vec<(usize, String)> {
    let mut found = BTreeSet::new();
    for run in scenario_runs(text) {
        for pair in run.windows(2) {
            let ((line, step), (_, next)) = (pair[0], pair[1]);
            let waits = next
                .strip_prefix("Then ")
                .is_some_and(|s| WAITING_THENS.contains(&s));
            if is_bare_escape(step) && !waits {
                found.insert((line, next.to_owned()));
            }
        }
    }
    found.into_iter().collect()
}

/// The text of every step line in `text`, outside doc strings.
fn step_texts(text: &str) -> BTreeSet<&str> {
    scenario_runs(text)
        .into_iter()
        .flatten()
        .filter_map(|(_, line)| step_text(line))
        .collect()
}

/// Scan every `.feature` file directly in `dir`, refusing a subdirectory
/// rather than covering less, as `feature_files_in` in `feature_naming.rs`
/// does. Returns the offenders, and refuses to pass when an entry in either
/// list is used by no step: a reworded step would otherwise drop out of the
/// check, or leave a stale entry nobody reviews.
fn scan_dir(dir: &Path) -> Vec<String> {
    let mut used = BTreeSet::new();
    let mut found = Vec::new();
    let mut files = 0;
    for entry in std::fs::read_dir(dir).expect("features dir") {
        let path = entry.expect("dir entry").path();
        assert!(
            !path.is_dir(),
            "features/ has grown a subdirectory ({}), which this scan does not descend \
             into: make it recursive, here and in tests/feature_naming.rs and \
             src/expectation.rs, before moving any .feature file into one",
            path.display()
        );
        if path.extension().is_none_or(|ext| ext != "feature") {
            continue;
        }
        files += 1;
        let text = std::fs::read_to_string(&path).expect("feature file");
        used.extend(step_texts(&text).into_iter().map(str::to_owned));
        found.extend(
            offenders(&text)
                .into_iter()
                .map(|(line, next)| format!("{}:{line}: followed by {next:?}", path.display())),
        );
    }
    assert!(files > 0, "found no .feature files in {}", dir.display());
    let unused: Vec<&str> = BARE_ESCAPE_STEPS
        .iter()
        .chain(WAITING_THENS)
        .copied()
        .filter(|s| !used.contains(*s))
        .collect();
    assert!(
        unused.is_empty(),
        "no step in {} uses {unused:?}: update BARE_ESCAPE_STEPS or WAITING_THENS",
        dir.display()
    );
    found
}

/// What a step does after the last bare ESC it sends.
#[derive(Debug, PartialEq)]
enum AfterEscape {
    /// Nothing: the step ends on the ESC, so the next step must wait.
    Ends(String),
    /// Sends another key before any wait, so the two can coalesce inside
    /// the step.
    SendsAKey(String),
}

/// The driver calls that send a key. `send_until`, `send_once_and_wait`,
/// `quit_and_wait` and `press_ctrl_c_and_wait` send before they wait, so each
/// counts as a send. Matched on the method name, so a call split across lines
/// still counts.
const SENDS: &[&str] = &[
    ".send(",
    ".send_until(",
    ".send_once_and_wait(",
    ".quit_and_wait(",
    ".press_ctrl_c_and_wait(",
];
/// The calls that wait on the screen.
const WAITS: &[&str] = &[".wait_", "wait_for_frame("];
const BARE_ESCAPES: &[&str] = &[r#"send("\x1b")"#, r#"send("\u{1b}")"#];

/// `line` without its `//` comment, if it has one outside a string literal.
fn without_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    for (i, c) in line.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' if in_string => escaped = true,
            '"' => in_string = !in_string,
            '/' if !in_string && line[i..].starts_with("//") => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Each step definition in `source` whose text shows a driver send straight
/// after a bare ESC, or no send or wait after one, by the first string in its
/// `#[given]`, `#[when]` or `#[then]` attribute. Every bare ESC in a step is
/// judged by the first send or wait after it; comments are dropped first, so a
/// comment naming a send or a wait cannot change the answer. The module doc
/// lists what this text scan does not see.
fn steps_after_a_bare_escape(source: &str) -> Vec<AfterEscape> {
    let source = format!("\n{}", source.replace("\r\n", "\n"));
    let mut found = Vec::new();
    let mut rest = source.as_str();
    while let Some(start) = ["\n#[given(", "\n#[when(", "\n#[then("]
        .iter()
        .filter_map(|marker| rest.find(marker))
        .min()
    {
        let item = &rest[start + 1..];
        let (attribute, after) = item.split_once(")]").expect("an attribute closes");
        let name = attribute
            .split('"')
            .nth(1)
            .expect("a step attribute names its step");
        let body = after.split_once("\n}").map_or(after, |(body, _)| body);
        let code: String = body
            .lines()
            .map(without_comment)
            .collect::<Vec<_>>()
            .join("\n");
        let mut escape_ends: Vec<usize> = BARE_ESCAPES
            .iter()
            .flat_map(|escape| code.match_indices(escape).map(|(at, m)| at + m.len()))
            .collect();
        escape_ends.sort_unstable();
        let mut sends_a_key = false;
        let mut ends_on_escape = false;
        for end in escape_ends {
            let tail = &code[end..];
            let first = |calls: &[&str]| calls.iter().filter_map(|c| tail.find(c)).min();
            match (first(SENDS), first(WAITS)) {
                (None, None) => ends_on_escape = true,
                (Some(send), wait) if wait.is_none_or(|wait| send < wait) => sends_a_key = true,
                _ => {}
            }
        }
        if sends_a_key {
            found.push(AfterEscape::SendsAKey(name.to_owned()));
        } else if ends_on_escape {
            found.push(AfterEscape::Ends(name.to_owned()));
        }
        rest = after;
    }
    found
}

#[test]
fn bare_escape_steps_are_the_ones_whose_source_ends_on_a_bare_escape() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/e2e");
    let mut found = Vec::new();
    let mut sends_a_key = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("step dir") {
        let path = entry.expect("dir entry").path();
        assert!(
            !path.is_dir(),
            "tests/e2e/ has grown a subdirectory ({}), which this scan does not descend into",
            path.display()
        );
        if path.extension().is_some_and(|ext| ext == "rs") {
            for step in
                steps_after_a_bare_escape(&std::fs::read_to_string(&path).expect("step source"))
            {
                match step {
                    AfterEscape::Ends(name) => found.push(name),
                    AfterEscape::SendsAKey(name) => sends_a_key.push(name),
                }
            }
        }
    }
    assert!(
        sends_a_key.is_empty(),
        "these steps send a key straight after a bare ESC, which can arrive in the \
         same read and be decoded with it; wait for the Escape to take effect first: \
         {sends_a_key:?}"
    );
    found.sort();
    let mut listed: Vec<String> = BARE_ESCAPE_STEPS.iter().map(|s| (*s).to_owned()).collect();
    listed.sort();
    assert_eq!(
        found, listed,
        "BARE_ESCAPE_STEPS must list exactly the steps under tests/e2e/ that end on a \
         bare ESC with no wait after it"
    );
}

#[test]
fn the_source_scan_finds_a_trailing_bare_escape_and_nothing_else() {
    let source = r#"
#[when("the user presses Escape")]
async fn press_escape(world: &mut E2eWorld) {
    session(world).send("\x1b").unwrap();
}

#[when(
    "the user closes the overlay"
)]
async fn close_overlay(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\u{1b}").unwrap();
    tui.wait_until_gone("Overlay", default_timeout()).await.unwrap();
}

#[when("the user types and leaves")]
async fn type_and_leave(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("sr").unwrap();
    tui.send("\u{1b}").unwrap(); // not a wait: wait_for_frame(
    // a comment does not wait: tui.wait_until_gone("x")
}

#[when("the user scrolls down")]
async fn scroll_down(world: &mut E2eWorld) {
    session(world).send("\x1b[6~").unwrap();
}

#[when("the user leaves and quits")]
async fn leave_and_quit(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b").unwrap();
    tui.send_until("q", "Quit?", default_timeout()).await.unwrap();
}

#[when("the user leaves, quits and waits")]
async fn leave_quit_and_wait(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b").unwrap();
    tui.send("q").unwrap();
    tui.wait_until_gone("Overlay", default_timeout()).await.unwrap();
    tui.send("\x1b").unwrap();
    tui.wait_until_gone("Menu", default_timeout()).await.unwrap();
}

#[when("the user leaves and quits the dashboard")]
async fn leave_and_quit_dashboard(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\x1b").unwrap();
    tui.quit_and_wait(default_timeout()).await.unwrap();
}

#[when("the user leaves and confirms")]
async fn leave_and_confirm(world: &mut E2eWorld) {
    let tui = session(world);
    tui.send("\u{1b}").unwrap();
    tui
        .send_once_and_wait("y", "Done // not a comment", default_timeout())
        .await
        .unwrap();
}

#[when("the user closes it with a URL on screen")]
async fn close_with_url(world: &mut E2eWorld) {
    let tui = session(world);
    // The `//` inside the string is not a comment, so the wait after it counts.
    tui.send("\x1b").unwrap(); let url = "http://example"; tui.wait_until_gone(url, t).await.unwrap();
}
"#;
    assert_eq!(
        steps_after_a_bare_escape(source),
        [
            AfterEscape::Ends("the user presses Escape".to_owned()),
            AfterEscape::Ends("the user types and leaves".to_owned()),
            AfterEscape::SendsAKey("the user leaves and quits".to_owned()),
            AfterEscape::SendsAKey("the user leaves, quits and waits".to_owned()),
            AfterEscape::SendsAKey("the user leaves and quits the dashboard".to_owned()),
            AfterEscape::SendsAKey("the user leaves and confirms".to_owned()),
        ]
    );
}

#[test]
fn every_bare_escape_is_followed_by_a_then_that_waits() {
    let found = scan_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("features"));
    assert!(
        found.is_empty(),
        "a bare Escape must be followed by a `Then` from WAITING_THENS in \
         tests/escape_steps.rs, or the next key can arrive in the same read and \
         swallow it:\n{}",
        found.join("\n")
    );
}

#[test]
fn a_key_or_a_non_waiting_step_after_a_bare_escape_is_reported() {
    let text = "\
  Scenario: one
    When the user presses Escape
    And the user presses Escape
    Then the serve wizard is closed
    * the user presses Escape
    When the user quits the dashboard
    When the user attempts to stop and restart the external models
    Then the model list marks nothing as unavailable
    When the user presses Escape
    And the serve wizard is closed
";
    assert_eq!(
        offenders(text),
        [
            (2, "And the user presses Escape".to_owned()),
            (5, "When the user quits the dashboard".to_owned()),
            (
                7,
                "Then the model list marks nothing as unavailable".to_owned()
            ),
            (9, "And the serve wizard is closed".to_owned()),
        ]
    );
}

#[test]
fn a_background_escape_is_checked_against_every_scenario_it_runs_before() {
    let text = "\
  Background:
    When the user presses Escape
  Scenario: one
    Then the serve wizard is closed
  Scenario: two
    When the user quits the dashboard
  Rule: a rule
    Background:
      When the user presses Escape
    Scenario: three
      Then the serve wizard is closed
    Scenario: four
      When the user opens the Observe view
  Rule: a rule with no Background of its own
    Scenario: five
      When the user opens the serve wizard
";
    // Scenario three runs both Backgrounds, so the feature's Escape is
    // followed by the rule's. Scenario five runs only the feature's: the first
    // rule's Escape is not carried into the second rule.
    assert_eq!(
        offenders(text),
        [
            (2, "When the user opens the serve wizard".to_owned()),
            (2, "When the user presses Escape".to_owned()),
            (2, "When the user quits the dashboard".to_owned()),
            (9, "When the user opens the Observe view".to_owned()),
        ]
    );
}

#[test]
fn an_outline_is_its_own_scenario_and_its_examples_are_not_steps() {
    let text = "\
  Scenario: one
    When the user presses Escape
  Scenario Outline: two
    When the user opens the Observe view
    When the user presses Escape
    Examples:
    And the user quits the dashboard
      | a |
      | 1 |
";
    assert!(offenders(text).is_empty());
}

#[test]
fn a_bare_escape_followed_by_a_waiting_then_or_nothing_is_accepted() {
    let text = "\
  Scenario: one
    When the user presses Escape
    Then the model list closes and the serve wizard stays open
    When the user presses Escape

  Example: a new run of the binary
    When the user opens the dashboard with demo data
    And the user presses Escape
    \"\"\"
    And the user presses Escape
    When the user quits the dashboard
    \"\"\"
";
    assert!(offenders(text).is_empty());
}

/// A feature file whose steps use every listed entry except `left_out`,
/// which appears only in a comment and in a doc string.
fn feature_using_all_but(left_out: &str) -> String {
    use std::fmt::Write as _;
    let mut text = format!("# When {left_out}\nScenario: one\n");
    for step in BARE_ESCAPE_STEPS.iter().chain(WAITING_THENS) {
        if *step != left_out {
            writeln!(text, "  When {step}").unwrap();
        }
    }
    writeln!(text, "  \"\"\"\n  When {left_out}\n  \"\"\"").unwrap();
    text
}

#[test]
fn a_listed_step_used_only_in_comments_and_doc_strings_is_refused() {
    for left_out in [BARE_ESCAPE_STEPS[1], WAITING_THENS[0]] {
        let dir = tempfile::tempdir().expect("no temp dir");
        std::fs::write(
            dir.path().join("a.feature"),
            feature_using_all_but(left_out),
        )
        .unwrap();
        let message = std::panic::catch_unwind(|| scan_dir(dir.path()))
            .expect_err("a listed step no feature uses must be refused")
            .downcast::<String>()
            .expect("a formatted panic message");
        assert!(
            message.contains(&format!("uses [{left_out:?}]")),
            "expected only {left_out:?} to be reported unused: {message}"
        );
    }
}

#[test]
#[should_panic(expected = "found no .feature files")]
fn a_directory_with_no_feature_files_is_refused() {
    // A file named exactly `.feature` has no extension, so it is not one.
    let dir = tempfile::tempdir().expect("no temp dir");
    std::fs::write(dir.path().join(".feature"), feature_using_all_but("")).unwrap();
    let _ = scan_dir(dir.path());
}

#[test]
#[should_panic(expected = "has grown a subdirectory")]
fn a_subdirectory_of_features_is_refused_rather_than_skipped() {
    let dir = tempfile::tempdir().expect("no temp dir");
    std::fs::write(dir.path().join("a.feature"), feature_using_all_but("")).unwrap();
    std::fs::create_dir(dir.path().join("nested")).unwrap();
    let _ = scan_dir(dir.path());
}
