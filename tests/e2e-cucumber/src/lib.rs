// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Library root for the e2e-cucumber test targets and the binaries under `src/bin`.
//!
//! Declares the helper modules, re-exports `e2e-report` as `report`, and holds small shared
//! helpers such as `cli_failure_report` and `skill_anchors`. Logic lives here, not in the
//! `harness = false` `e2e` test target, so its unit tests run under
//! `cargo test -p e2e-cucumber --lib`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "e2e test-harness library: a fixture that cannot be set up must fail the scenario that uses it"
)]

pub mod binary_path;
pub mod capability;
pub mod chat_request;
pub mod comfyui_gpu;
pub mod dash_screen;
pub mod device_memory;
pub mod expectation;
pub mod fake_lemond_install;
pub mod fake_uv_python;
pub mod fixture_binary;
pub mod harness_diagnostics;
pub mod help_text;
pub mod host_state;
pub mod http_server;
pub mod installed_sdk;
pub mod installer_fixture;
pub mod lane_verdict;
pub mod lemonade_backend;
pub mod lemonade_diagnostics;
pub mod lemonade_protocol;
pub mod lemonade_runtime_evidence;
pub mod loopback_http;
pub mod mock_server;
pub mod model_id;
pub mod model_listing;
pub mod monotonic_clock;
pub mod paced_download;
pub mod palette_rows;
pub mod panic_capture;
pub mod planted_path;
pub mod polled_deadline;
pub mod port_block;
pub mod powershell_text_rule;
pub mod pty_parent_env;
pub mod quit_and_wait;
pub mod reader_failure;
pub mod runtime_baseline;
pub mod runtime_root;
pub mod send_until;
pub mod serve_args;
pub mod serve_log;
pub mod serve_plan;
pub mod shared_runtime;
mod shell_quote;
pub mod stand_in_stat;
pub mod stand_in_uname;
pub mod stray_process;
pub mod tasklist;
pub mod terminal_size;
pub mod torch_alignment_outcome;
pub mod tree_files;
pub mod usermod_groups;
pub mod vllm_server_env;
pub mod vt_transcript;

use std::path::{Path, PathBuf};

/// Whether `id` names a `rocm fix` catalog entry.
///
/// A remediable `fix-`/`fix-wsl-` one, or a `DiagnoseOnly` `info-` one.
/// Shared so a future third prefix (or an `info-` rename) is a one-line
/// change instead of four.
#[must_use]
pub fn is_catalog_id(id: &str) -> bool {
    id.starts_with("fix-") || id.starts_with("info-")
}

/// `text` with every run of whitespace collapsed to one space.
///
/// A phrase in hard-wrapped prose then matches wherever its lines happen to
/// break. The one place the readers of `SKILL.md` prose get their wrap handling
/// from.
#[must_use]
pub fn flatten_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The whole number that follows `phrase` in a markdown document, and the text
/// after that number.
///
/// Both are read from the document with its whitespace collapsed first (see
/// [`flatten_whitespace`]), because the sentences these fixtures sit in are
/// hard-wrapped and the number can land on either side of a line break. `None`
/// when the phrase is absent or is not followed by a digit.
#[must_use]
pub fn number_after_phrase(md: &str, phrase: &str) -> Option<(u64, String)> {
    let flat = flatten_whitespace(md);
    let after = flat.split(phrase).nth(1)?;
    let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    let number = digits.parse().ok()?;
    Some((number, after[digits.len()..].to_owned()))
}

/// The phrases in `skills/rocm-doctor/SKILL.md` that tests read the skill at.
///
/// Each one anchors a fixture sentence: a test finds the phrase and reads a
/// number or a list after it, so rewording the sentence breaks the test. They
/// live here, in one place, so a self-test in `tests/skill_reference.rs` can hold
/// every one in [`ALL`](skill_anchors::ALL) to that file's module doc (which names
/// the test that reads each) and to `SKILL.md`. A new anchor goes into `ALL` too:
/// nothing checks that the list is complete.
pub mod skill_anchors {
    /// "requires `contract_version` N or higher": the catalog contract Phase 0
    /// requires, read by `skill-07` in `tests/e2e/skill_steps.rs`.
    pub const REQUIRED_CONTRACT: &str = "requires `contract_version` ";
    /// "The other N are **print-only**": the print-only count, read with
    /// [`PRINT_ONLY_CLAUSE`] by `free_standing_catalog_counts_match_the_table`.
    pub const PRINT_ONLY_COUNT: &str = "The other ";
    /// What has to follow the number after [`PRINT_ONLY_COUNT`], so the number
    /// is the count of print-only entries and not of something else.
    pub const PRINT_ONLY_CLAUSE: &str = " are **print-only**";
    /// Starts the list of `rocm fix` exit-code names, read by
    /// `exit_code_names_listed_in_the_skill_are_the_manifest_failure_exits`.
    pub const EXIT_CODES: &str = "by its `exit_codes` name";
    /// Starts the list of `fix` fields an agent reads, which ends at
    /// [`FIX_FIELDS_END`], read by
    /// `fix_fields_quoted_in_the_skill_exist_in_the_diagnosis_json`.
    pub const FIX_FIELDS_START: &str = "a `fix` whose ";
    /// Ends the list [`FIX_FIELDS_START`] starts.
    pub const FIX_FIELDS_END: &str = " are the fields";
    /// Starts step 3's list of what each `fix.class` does, read by
    /// `fix_classes_listed_in_the_skill_are_the_ones_the_cli_serializes`.
    pub const FIX_CLASSES: &str = "is the entry's `fix.class`";

    /// Every anchor above.
    pub const ALL: &[&str] = &[
        REQUIRED_CONTRACT,
        PRINT_ONLY_COUNT,
        PRINT_ONLY_CLAUSE,
        EXIT_CODES,
        FIX_FIELDS_START,
        FIX_FIELDS_END,
        FIX_CLASSES,
    ];
}

/// Select the single binary directory consumed by lifecycle packaging.
///
/// `xtask package` accepts one `ROCM_BIN_DIR`, so prebuilt `rocm` and `rocmd`
/// paths must name siblings. Reject a split layout instead of silently taking
/// whichever `rocmd` happens to sit next to `rocm`.
pub fn lifecycle_binary_dir(
    rocm: &Path,
    rocmd: Option<&Path>,
    fallback: &Path,
) -> Result<PathBuf, String> {
    let parent_or_fallback = |path: &Path| {
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map_or_else(|| fallback.to_path_buf(), Path::to_path_buf)
    };
    let rocm_dir = parent_or_fallback(rocm);
    let rocmd = rocmd.ok_or_else(|| {
        "ROCM_CLI_ROCMD_BINARY must be set for lifecycle packaging so the packaged rocmd is explicit"
            .to_owned()
    })?;
    let rocmd_dir = parent_or_fallback(rocmd);
    if rocm_dir != rocmd_dir {
        return Err(format!(
            "lifecycle packaging requires ROCM_CLI_BINARY and ROCM_CLI_ROCMD_BINARY in the same directory; rocm uses {}, rocmd uses {}",
            rocm_dir.display(),
            rocmd_dir.display()
        ));
    }
    Ok(rocm_dir)
}

/// One labelled block of a diagnostic bundle.
///
/// An empty body is marked `(empty)` rather than omitted, because "the CLI said
/// nothing" and "the harness lost the output" are different diagnoses and only
/// an explicit marker tells them apart. Shared by [`cli_failure_report`] and
/// [`serve_log::serve_attempt_report`] so every bundle reads the same way.
pub(crate) fn section(label: &str, body: &str) -> String {
    let body = body.trim_end();
    if body.is_empty() {
        format!("--- {label}: (empty) ---")
    } else {
        format!("--- {label} ---\n{body}")
    }
}

/// Render everything known about a failed `rocm` invocation.
///
/// Both streams are always shown, each labelled and each with an explicit
/// `(empty)` marker. A bare `(empty)` is a finding in itself — it says the CLI
/// died without explaining itself — whereas an omitted section just looks like
/// the harness lost the output.
///
/// Exists because a step that asserts on the exit code while printing only
/// stdout leaves a failed step undiagnosable: the panic reads `rocm serve
/// failed:` followed by nothing at all, which is what EAI-8031 hit on the
/// MI300X lane. The CLI reports its errors on stderr.
///
/// Covers only a NON-ZERO exit. A `--managed` serve that exits 0 and then never
/// serves needs [`serve_log::serve_attempt_report`] instead — same streams, plus
/// the engine log and device state that are the only evidence in that case.
pub fn cli_failure_report(args: &[&str], rc: i32, stdout: &str, stderr: &str) -> String {
    format!(
        "`rocm {}` failed (rc={rc})\n{}\n{}",
        args.join(" "),
        section("stdout", stdout),
        section("stderr", stderr),
    )
}

/// What a failed `rocm services stop` said on stderr, on one line.
///
/// The first unindented line that starts with `Error:` comes first: `main` in
/// `apps/rocm/src/main.rs` (`render_error_for_terminal`) puts that prefix on the
/// report, whose header is `Local server stop not confirmed` for an unconfirmed
/// stop. The match is made before trimming, so an indented `Error:` line is a
/// detail, not the header. The other non-blank lines follow in their original
/// order, and the lines are trimmed and joined with ` | `. Those other lines are the only
/// account of why the stop was not confirmed (which process is still running,
/// that the engine's own stop failed and how, what was kept):
/// `render_unconfirmed_service_stop` in `apps/rocm/src/services_text.rs`
/// renders them. Output with no such line is joined in the order it came. The
/// result is cut to [`STOP_FAILURE_SUMMARY_MAX_CHARS`] characters, keeping the
/// head, so one chatty stop cannot flood the failure it is quoted in. Whatever
/// the stop wrote to stderr before the error (a startup notice, a panicking
/// worker thread) lands ahead of the cause and uses the budget first; anyhow's
/// trailing `Stack backtrace:` section, which follows the report, is what the
/// cut drops.
pub fn stop_failure_summary(stderr: &str) -> String {
    let mut lines: Vec<&str> = stderr
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if let Some(at) = lines.iter().position(|line| line.starts_with("Error:")) {
        lines[..=at].rotate_right(1);
    }
    let trimmed: Vec<&str> = lines.iter().map(|line| line.trim()).collect();
    clip(&trimmed.join(" | "), STOP_FAILURE_SUMMARY_MAX_CHARS)
}

/// The per-service outcomes of a stop, one service per line.
///
/// A newline, not `"; "`: the detail lines a failed stop quotes can contain
/// `"; "` themselves (`render_unconfirmed_service_stop` in
/// `apps/rocm/src/services_text.rs`, the "did not complete; rocm does not keep
/// this warning" wording), so a `"; "` between services would read as part of
/// the previous service's detail. A failed stop's quoted stderr is one line
/// already ([`stop_failure_summary`] joins its lines with ` | `), so the newline
/// is the only line break a quoted stop contributes; the other outcomes
/// interpolate a path or an I/O error, which this does not normalise.
pub fn join_stop_outcomes(outcomes: &[String]) -> String {
    outcomes.join("\n")
}

/// Whether a [`join_stop_outcomes`] status says every service stopped.
///
/// True only for a non-empty status in which every line ends with `: stopped`,
/// the outcome `stop_managed_services` in `tests/e2e-cucumber/tests/e2e.rs`
/// gives a stop that succeeded. Per line, not `contains`: a failed stop quotes
/// raw stderr, and a failed service next to a stopped one would otherwise pass
/// on the stopped one's line. Non-empty, because `"".lines().all(..)` is
/// vacuously true and every outcome `stop_managed_services` returns is a
/// non-empty line, so an empty status is a harness fault, not a clean stop.
pub fn every_service_stopped(status: &str) -> bool {
    !status.is_empty() && status.lines().all(|line| line.ends_with(": stopped"))
}

/// The most characters [`stop_failure_summary`] returns, before its ellipsis.
pub const STOP_FAILURE_SUMMARY_MAX_CHARS: usize = 1500;

/// `text` cut to `max` characters, with an ellipsis when anything was cut.
fn clip(text: &str, max: usize) -> String {
    if text.chars().count() > max {
        format!("{}…", text.chars().take(max).collect::<String>())
    } else {
        text.to_owned()
    }
}

pub fn chat_response_is_successful(response: &serde_json::Value) -> bool {
    response
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|choices| !choices.is_empty())
}

/// Opening anchor of the region of `rocm fix fix-6-path` output that describes
/// the User PATH write: the first line `path_export_windows` prints once it has
/// read the existing User PATH and decided what to write.
const PATH_WRITE_PLAN_PREFIX: &str = "Plan: prepend ";

/// Closing anchor: the confirmation `path_export_windows` prints after the
/// write has succeeded.
const PATH_WRITE_CONFIRMATION: &str = "This only takes effect in NEW shells";

/// The slice of `rocm fix fix-6-path` output that is the PATH *write*.
///
/// That is the `Plan: prepend ...` line, the PowerShell script line printed
/// under it, anything that run relayed, and the confirmation line that
/// follows. `None` when either anchor is missing, which is itself a failure
/// the caller should report.
///
/// Scoped rather than matched against the whole output on purpose.
/// `rocm fix <id>` prints the catalog recipe — rationale, command block,
/// notes — *before* it runs anything, so the whole output legitimately
/// contains prose about the fix as well as the fix's own actions. An
/// assertion that `setx` appears nowhere in all of that answers a question
/// about the documentation, not about what the CLI did: it fails when the
/// catalog merely *mentions* `setx` (including, as `fix-6-path`'s notes now
/// do, to warn a user off it), while still being unable to distinguish the
/// write from any other line. This region is the span in which `setx` would
/// mean the regression the scenario is guarding against, and the only span in
/// which the PowerShell call proves the write went the right way.
#[must_use]
pub fn user_path_write_region(output: &str) -> Option<&str> {
    let plan = output.find(PATH_WRITE_PLAN_PREFIX)?;
    let region = &output[plan..];
    let confirmation = region.find(PATH_WRITE_CONFIRMATION)?;
    let end = region[confirmation..]
        .find('\n')
        .map_or(region.len(), |newline| confirmation + newline);
    Some(&region[..end])
}

// The report generator lives in its own lean crate (only maud + serde) so xtask
// can reuse it without pulling this harness's heavy tree. Re-export it under the
// original path so `e2e_cucumber::report::{generate, evaluate_xfail}` call sites
// keep working.
pub use e2e_report as report;

#[cfg(test)]
mod tests {
    use super::{
        STOP_FAILURE_SUMMARY_MAX_CHARS, chat_response_is_successful, cli_failure_report,
        every_service_stopped, host_state, join_stop_outcomes, lifecycle_binary_dir,
        number_after_phrase, stop_failure_summary, user_path_write_region,
    };
    use std::path::Path;

    #[test]
    fn stop_failure_summary_keeps_the_header_and_the_detail_that_explains_it() {
        // The shape `render_unconfirmed_service_stop` prints: the header, then
        // the lines that say why. The header comes first, ahead of an earlier
        // warning, and none of the detail is dropped.
        let stderr = "warning: something earlier\n\
                      Error: Local server stop not confirmed\n  \
                      service: aim-1\n  \
                      not confirmed: the engine's own stop failed: docker stop timed out\n  \
                      kept: the server record, which still names its processes\n\n";
        assert_eq!(
            stop_failure_summary(stderr),
            "Error: Local server stop not confirmed | warning: something earlier | \
             service: aim-1 | \
             not confirmed: the engine's own stop failed: docker stop timed out | \
             kept: the server record, which still names its processes"
        );
    }

    #[test]
    fn stop_failure_summary_without_an_error_line_joins_what_there_is() {
        let stderr = "warning: something earlier\nthread panicked at main.rs\n  \n";
        assert_eq!(
            stop_failure_summary(stderr),
            "warning: something earlier | thread panicked at main.rs"
        );
        assert_eq!(stop_failure_summary(""), "");
        assert_eq!(
            stop_failure_summary("warning\n  indented detail  \n"),
            "warning | indented detail",
            "each line is trimmed"
        );
    }

    #[test]
    fn stop_failure_summary_is_clipped_so_one_chatty_stop_cannot_flood_a_failure() {
        let long = format!("Error: {}", "x".repeat(5000));
        let summary = stop_failure_summary(&long);
        assert_eq!(
            summary.chars().count(),
            STOP_FAILURE_SUMMARY_MAX_CHARS + 1,
            "clipped to the maximum plus an ellipsis"
        );
        assert!(summary.starts_with("Error: xxx"), "{summary}");
        assert!(summary.ends_with('…'), "{summary}");
        let exact = "y".repeat(STOP_FAILURE_SUMMARY_MAX_CHARS);
        assert_eq!(
            stop_failure_summary(&exact),
            exact,
            "a summary at the limit is not clipped"
        );
    }

    #[test]
    fn join_stop_outcomes_puts_each_service_on_its_own_line() {
        // Two failed stops whose details contain `"; "` themselves, as the
        // production wording does: each service still ends at a line break.
        let first = format!(
            "aim-1: {} (rc=1) {}",
            host_state::STOP_FAILED,
            stop_failure_summary(
                "Error: Local server stop not confirmed\n  \
                 not confirmed: process 7 exited; rocm does not keep this warning\n"
            )
        );
        let second = "aim-2: stopped".to_owned();
        assert_eq!(
            join_stop_outcomes(&[first, second]),
            format!(
                "aim-1: {} (rc=1) Error: Local server stop not confirmed | \
                 not confirmed: process 7 exited; rocm does not keep this warning\n\
                 aim-2: stopped",
                host_state::STOP_FAILED
            )
        );
        assert_eq!(
            join_stop_outcomes(&["aim-1: stopped".to_owned()]),
            "aim-1: stopped"
        );
    }

    #[test]
    fn every_service_stopped_rejects_a_failed_service_next_to_a_stopped_one() {
        let failed = format!(
            "aim-1: {} (rc=1) {}",
            host_state::STOP_FAILED,
            stop_failure_summary(
                "Error: Local server stop not confirmed\n  \
                 not confirmed: the engine's own stop failed: docker stop timed out\n"
            )
        );
        let stopped = "aim-2: stopped".to_owned();
        let status = join_stop_outcomes(&[failed, stopped.clone()]);
        assert!(
            status.contains(": stopped"),
            "the old `contains` check would have passed this: {status}"
        );
        assert!(!every_service_stopped(&status), "{status}");
        // The same two in the other order: the failure is on the last line.
        let failed_last = join_stop_outcomes(&[stopped, status.lines().next().unwrap().to_owned()]);
        assert!(!every_service_stopped(&failed_last), "{failed_last}");
    }

    #[test]
    fn every_service_stopped_accepts_only_a_non_empty_status_of_stopped_lines() {
        assert!(every_service_stopped("aim-1: stopped"));
        assert!(every_service_stopped(&join_stop_outcomes(&[
            "aim-1: stopped".to_owned(),
            "aim-2: stopped".to_owned()
        ])));
        assert!(
            !every_service_stopped(""),
            "an empty status is vacuously all-stopped, and is not a clean stop"
        );
        for status in [
            format!(
                "{}: /x/data/services (No such file or directory)",
                host_state::NO_SERVICE_RECORDS
            ),
            format!("{} in /x/data/services", host_state::NO_SERVICES_RECORDED),
            "not attempted: scenario has no isolated root".to_owned(),
            format!(
                "aim-1: {} (No such file or directory)",
                host_state::STOP_NOT_RUN
            ),
        ] {
            assert!(!every_service_stopped(&status), "{status}");
        }
    }

    #[test]
    fn stop_failure_summary_counts_characters_not_bytes() {
        let exact = "é".repeat(STOP_FAILURE_SUMMARY_MAX_CHARS);
        assert_eq!(
            stop_failure_summary(&exact),
            exact,
            "a multibyte summary at the limit is not clipped"
        );
        let over = "é".repeat(STOP_FAILURE_SUMMARY_MAX_CHARS + 1);
        assert_eq!(
            stop_failure_summary(&over),
            format!("{}…", "é".repeat(STOP_FAILURE_SUMMARY_MAX_CHARS)),
            "one character over is cut to the maximum plus an ellipsis"
        );
    }

    #[test]
    fn stop_failure_summary_moves_only_the_first_unindented_error_line_to_the_front() {
        assert_eq!(
            stop_failure_summary("note\nError: first\nError: second\n"),
            "Error: first | note | Error: second",
            "the first one leads and the second stays where it was"
        );
        assert_eq!(
            stop_failure_summary("a\nb\nError: x\nc\n"),
            "Error: x | a | b | c",
            "every line ahead of the header follows it, in its original order"
        );
        assert_eq!(
            stop_failure_summary("Error: x\nnote\n"),
            "Error: x | note",
            "a header that is already first stays first, with the rest after it"
        );
        assert_eq!(
            stop_failure_summary("Error: only\n"),
            "Error: only",
            "a header that is the only line is returned as it is"
        );
        assert_eq!(
            stop_failure_summary("note\n  Error: relayed under the report\n"),
            "note | Error: relayed under the report",
            "an indented line is a detail, not the header"
        );
        assert_eq!(
            stop_failure_summary("note\nError (stopped early): x\n"),
            "note | Error (stopped early): x",
            "the header is `Error:` and nothing near it"
        );
    }

    /// What `rocm fix fix-6-path --yes` prints *before* it does anything: the
    /// catalog recipe, reproduced here as `print_recipe` lays it out. The
    /// notes deliberately name `setx` — warning a Windows user off the
    /// `setx PATH "%PATH%;..."` one-liner is the point of them — which is
    /// exactly the text a whole-output `setx` ban cannot tell apart from a
    /// regressed write.
    const PATH_FIX_CATALOG_BLOCK: &str = concat!(
        "Fix:        fix-6-path  -- Add the ROCm/HIP bin directory to PATH\n",
        "OS scope:   linux, windows, wsl\n",
        "Rationale:  Windows: the HIP SDK is installed but its bin directory isn't on the User PATH.\n",
        "Commands:\n",
        "  $ # Linux:\n",
        "  $ echo 'export PATH=\"/opt/rocm/bin:$PATH\"' >> ~/.bashrc\n",
        "  $ # Windows (PowerShell):\n",
        "  $ [Environment]::SetEnvironmentVariable('PATH', 'C:\\Program Files\\AMD\\ROCm\\<version>\\bin;' + [Environment]::GetEnvironmentVariable('PATH', 'User'), 'User')\n",
        "Flags:      rocm fix can run it\n",
        "Note:       Windows: the PowerShell line reads and rewrites the User scope only. Do not substitute `setx PATH \"%PATH%;...\"`: setx silently truncates the value at 1024 characters.\n",
        "Note:       Windows: a PATH change only takes effect in NEW shells.\n",
        "Verify:     hipcc --version\n",
        "Verify (Linux, WSL): rocminfo | head -n 5\n",
        "\n",
    );

    /// What `path_export_windows` prints when the write goes the way
    /// `cb9f748d` made it go.
    const PATH_WRITE_THROUGH_POWERSHELL: &str = concat!(
        "Plan: prepend C:\\ROCm\\bin to your User PATH:\n",
        "  [Environment]::SetEnvironmentVariable('PATH', 'C:\\ROCm\\bin;C:\\Windows', 'User')\n",
        "Added C:\\ROCm\\bin to your User PATH. This only takes effect in NEW shells -- close this terminal and reopen it before re-running hipInfo.\n",
    );

    /// The regression the scenario exists to catch: the same plan/confirmation
    /// framing, with the write itself back on `setx`.
    const PATH_WRITE_REGRESSED_TO_SETX: &str = concat!(
        "Plan: prepend C:\\ROCm\\bin to your User PATH:\n",
        "  setx PATH \"%PATH%;C:\\ROCm\\bin\"\n",
        "Added C:\\ROCm\\bin to your User PATH. This only takes effect in NEW shells -- close this terminal and reopen it before re-running hipInfo.\n",
    );

    /// The narrowing this helper exists for. The catalog block above the write
    /// says `setx` twice, on purpose; the write below it does not. A
    /// whole-output `!contains("setx ")` — what diagnose-38 asserted before —
    /// fails on this output even though the CLI did exactly the right thing,
    /// which is what left `main`'s Windows E2E lane permanently red.
    #[test]
    fn number_after_phrase_reads_across_a_hard_wrap() {
        let md = "This skill requires `contract_version`
   12 or higher, and
more.";
        assert_eq!(
            number_after_phrase(md, "requires `contract_version` "),
            Some((12, " or higher, and more.".to_owned()))
        );
        assert_eq!(number_after_phrase(md, "no such phrase"), None);
        assert_eq!(
            number_after_phrase(
                "requires `contract_version` many",
                "requires `contract_version` "
            ),
            None
        );
    }

    #[test]
    fn the_write_region_excludes_the_catalog_prose_that_merely_names_setx() {
        let output = format!("{PATH_FIX_CATALOG_BLOCK}{PATH_WRITE_THROUGH_POWERSHELL}");

        assert!(
            output.contains("setx "),
            "the fixture must reproduce the catalog text the old assertion tripped on"
        );

        let region = user_path_write_region(&output).expect("a successful write has both anchors");

        assert!(
            region.contains("[Environment]::SetEnvironmentVariable("),
            "the write itself must be the PowerShell call:\n{region}"
        );
        assert!(
            !region.contains("setx "),
            "no part of the write mentions setx; only the catalog above it does:\n{region}"
        );
    }

    /// ...and the narrowing must not have narrowed the guard away: the same
    /// output with the write back on `setx` still fails.
    #[test]
    fn the_write_region_still_catches_a_write_that_regressed_to_setx() {
        let output = format!("{PATH_FIX_CATALOG_BLOCK}{PATH_WRITE_REGRESSED_TO_SETX}");

        let region = user_path_write_region(&output).expect("the plan line is still printed");

        assert!(
            region.contains("setx "),
            "a write that went back to setx must land inside the asserted region:\n{region}"
        );
        assert!(
            !region.contains("[Environment]::SetEnvironmentVariable("),
            "the PowerShell call is gone in the regressed output:\n{region}"
        );
    }

    /// A run that printed the catalog and then never reached the write has no
    /// region at all, rather than an empty one that would vacuously satisfy
    /// both halves of the assertion.
    #[test]
    fn there_is_no_write_region_when_the_write_never_ran() {
        assert!(user_path_write_region(PATH_FIX_CATALOG_BLOCK).is_none());
    }

    /// The plan was printed but the write failed or was aborted: no
    /// confirmation, so no region. Half a write must not read as a whole one.
    #[test]
    fn there_is_no_write_region_when_the_write_was_not_confirmed() {
        let output = format!(
            "{PATH_FIX_CATALOG_BLOCK}Plan: prepend C:\\ROCm\\bin to your User PATH:\n  [Environment]::SetEnvironmentVariable('PATH', 'C:\\ROCm\\bin', 'User')\n(dry-run; not executed)\n"
        );

        assert!(user_path_write_region(&output).is_none());
    }

    /// The region stops at the end of the confirmation line, so output printed
    /// after the write is outside it for the same reason the catalog above is.
    #[test]
    fn the_write_region_ends_at_the_confirmation_line() {
        let output = format!(
            "{PATH_WRITE_THROUGH_POWERSHELL}Tip: `setx` is not used for PATH; see the note above.\n"
        );

        let region = user_path_write_region(&output).expect("both anchors are present");

        assert!(region.starts_with("Plan: prepend C:\\ROCm\\bin"));
        assert!(region.ends_with("before re-running hipInfo."), "{region}");
        assert!(!region.contains("setx "), "{region}");
    }

    #[test]
    fn lifecycle_packaging_rejects_rocm_and_rocmd_from_different_directories() {
        let error = lifecycle_binary_dir(
            Path::new("/prebuilt/cli/rocm"),
            Some(Path::new("/prebuilt/daemon/rocmd")),
            Path::new("/workspace/target/release"),
        )
        .expect_err("packaging cannot consume binaries from separate directories");

        assert!(
            error.contains("/prebuilt/cli"),
            "missing rocm directory: {error}"
        );
        assert!(
            error.contains("/prebuilt/daemon"),
            "missing rocmd directory: {error}"
        );
    }

    #[test]
    fn lifecycle_packaging_uses_the_directory_containing_both_configured_binaries() {
        let selected = lifecycle_binary_dir(
            Path::new("/prebuilt/bin/rocm"),
            Some(Path::new("/prebuilt/bin/rocmd")),
            Path::new("/workspace/target/release"),
        )
        .expect("sibling binaries must be accepted");

        assert_eq!(selected, Path::new("/prebuilt/bin"));
    }

    /// The regression this whole helper exists for: a serve that dies with
    /// nothing on stdout must still show the reason, which is on stderr.
    #[test]
    fn failure_report_shows_stderr_when_stdout_is_empty() {
        let report = cli_failure_report(
            &["serve", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--managed"],
            1,
            "",
            "error: no llama-server backend found",
        );
        assert!(
            report.contains("no llama-server backend found"),
            "the reason must survive into the panic message:\n{report}"
        );
        assert!(
            report.contains("rc=1"),
            "exit code must be shown:\n{report}"
        );
        assert!(
            report.contains("serve unsloth/Qwen3-0.6B-GGUF:Q4_0 --managed"),
            "the failing invocation must be identifiable:\n{report}"
        );
    }

    /// An empty stream is labelled rather than omitted: "the CLI said nothing"
    /// and "the harness dropped the output" are different diagnoses.
    #[test]
    fn failure_report_marks_empty_streams_explicitly() {
        let report = cli_failure_report(&["examine"], 2, "", "");
        assert!(report.contains("stdout: (empty)"), "{report}");
        assert!(report.contains("stderr: (empty)"), "{report}");
    }

    #[test]
    fn failure_report_keeps_both_streams_when_both_are_present() {
        let report = cli_failure_report(&["install", "sdk"], 3, "plan line", "boom");
        assert!(report.contains("plan line"), "{report}");
        assert!(report.contains("boom"), "{report}");
    }

    #[test]
    fn chat_success_requires_non_empty_choices_array() {
        assert!(!chat_response_is_successful(&serde_json::json!({})));
        assert!(!chat_response_is_successful(
            &serde_json::json!({"choices": null})
        ));
        assert!(!chat_response_is_successful(
            &serde_json::json!({"choices": {}})
        ));
        assert!(!chat_response_is_successful(
            &serde_json::json!({"choices": []})
        ));
        assert!(chat_response_is_successful(
            &serde_json::json!({"choices": [{}]})
        ));
    }
}
