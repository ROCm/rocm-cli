// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The exit codes `rocm` ends with, named in one place.
//!
//! A command takes its code from here rather than writing a number: `rocm fix`
//! returns them from `apply`, `apps/rocm` turns them into the process status
//! ([`process_status`]), and the catalog manifest publishes the ones `rocm fix`
//! returns ([`MEANINGS`]).
//!
//! Two kinds of exit are not named here. The status a child process ended with,
//! which `rocmd` and the engine wrappers hand on as their own, is not a code of
//! ours. The dashboard's 130 and 143 for SIGINT and SIGTERM are `rocm-dash-tui`'s
//! own constants, because that crate may not depend on `rocm-core`
//! (`xtask/src/crate_edges.rs`).
//!
//! Production code names these constants (`fix.rs` lints for a bare number).
//! A test may instead pin the number it expects as a literal, so that a changed
//! constant does not move production and the test together; the e2e step for a
//! declined confirmation does, and `each_named_exit_code_has_its_value` pins
//! every value.

use std::process::ExitCode;

/// `code` as the process exit status `main` returns.
///
/// Truncated to the low 8 bits, which is all a process can exit with.
#[must_use]
pub fn process_status(code: i32) -> ExitCode {
    ExitCode::from(code as u8)
}

// What each code `rocm fix` publishes means is said in [`MEANINGS`] and only
// there; a second wording here would be a copy that can drift from the one a
// caller reads.

/// The command ran and nothing failed. `ok` in [`MEANINGS`].
pub const OK: i32 = 0;
/// Any error a command reports on stderr. `internal` in [`MEANINGS`].
pub const INTERNAL: i32 = 1;
/// `rocm fix`: no catalog entry has that fix-id. `unknown_id` in [`MEANINGS`].
pub const UNKNOWN_ID: i32 = 2;
/// A command line the argument parser refuses, on every command.
///
/// The code clap itself exits with. It has the value of [`UNKNOWN_ID`], which
/// `rocm fix` publishes with this meaning as well (see [`MEANINGS`]).
pub const USAGE: i32 = 2;
/// `rocm fix`: the entry cannot be used here. `not_applicable` in [`MEANINGS`].
pub const NOT_APPLICABLE: i32 = 3;
/// `rocm fix`: a step of the fix failed. `failed` in [`MEANINGS`].
pub const FAILED: i32 = 4;
/// What a command ends with when a `[y/N]` question was answered no.
///
/// A script can tell "the user declined, nothing the question guarded changed"
/// from success (0) and from a failure (1). `declined` in [`MEANINGS`].
///
/// `rocm fix`, `rocm uninstall`, `rocm runtimes uninstall` and
/// `rocm storage remove-downloads` / `remove-old-installs` end a typed no with
/// it. `rocm services stop` / `restart` and the SDK-overwrite prompt of
/// `rocm install sdk` do not: their decline ends the command successfully. Outside
/// a terminal, `rocm fix` ends a refusal with this code too (its `declined` covers
/// both), while the other prompting commands exit 1 for that refusal.
pub const DECLINED: i32 = 5;
/// `rocm examine --check` on a host that is not ready to serve.
///
/// Distinct from 1 (the examination could not run), 2 (a usage error) and
/// [`DECLINED`], so a script can tell "examined, and not ready" from "could not
/// examine". It has the value of [`NOT_APPLICABLE`], and is not in
/// [`MEANINGS`]: `rocm fix` never returns it, so the catalog does not publish it.
pub const NOT_READY: i32 = 3;

/// How the stderr line refusing an unknown fix-id starts.
///
/// Published inside the [`UNKNOWN_ID`] description, because it is the only
/// way a caller can tell that refusal from a usage error, which exits with
/// the same code (see [`MEANINGS`]).
pub const UNKNOWN_ID_PREFIX: &str = "Unknown fix-id:";

/// One exit code as the manifest publishes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meaning {
    /// The key a reader looks the code up by.
    pub name: &'static str,
    pub code: i32,
    /// What a caller should conclude on receiving the code.
    pub description: &'static str,
}

/// Every code `rocm fix` returns, with its name and what it means.
///
/// The single table both published maps (`exit_codes`,
/// `exit_code_descriptions`) are built from, so a code cannot gain a name
/// without a meaning or move without its description moving with it.
/// `every_exit_constant_is_published_and_nothing_else_is` (in
/// `manifest.rs`) holds this table to the constants above, so a new
/// constant fails until it is described here.
///
/// Each description is a claim about what the CLI did, so the comment above
/// each entry names the tests that prove it (AGENTS.md section 3), and the
/// branches no test drives.
///
/// Exit 2 is shared on purpose and documented rather than split: clap
/// returns 2 for a malformed command line, and giving a usage error a code
/// of its own would change what existing readers of exit 2 receive.
pub const MEANINGS: &[Meaning] = &[
    // Proved in `fix.rs` by
    // `a_problem_with_no_reliable_fix_reports_success_and_does_not_look_portable`
    // (diagnose-only) and `print_only_fix_returns_zero` (printed steps); in
    // `fix/runners.rs` by `granting_consent_appends_the_export_and_returns_0`
    // (applied), `an_rc_file_that_already_pins_a_device_is_left_alone`
    // (nothing to change), `dry_run_returns_0_and_writes_nothing_even_with_consent`
    // (preview) and `windows_path_read_failure_aborts_before_plan_or_write`
    // (a preview that exits 4 instead); listing the catalog by diagnose-34
    // (`@id:diagnose-fix-catalog-is-machine-readable`).
    Meaning {
        name: "ok",
        code: OK,
        description: "Nothing failed: the fix was applied, found nothing to change \
                      (already in place, or a setting it leaves for you to edit), was \
                      previewed with `--dry-run`, or only printed what to do (steps to \
                      run yourself, or the explanation of a diagnose-only entry); or \
                      the catalog was listed. A `--dry-run` preview is not always 0: \
                      it exits 3 or 4 when the fix cannot be planned.",
    },
    // Proved in `fix.rs` by
    // `a_recipe_the_catalog_says_is_applied_with_no_runner_exits_internal`, and
    // for `--json` with a fix-id by diagnose-35
    // (`@id:diagnose-fix-catalog-json-rejects-a-fix-id`).
    Meaning {
        name: "internal",
        code: INTERNAL,
        description: "The CLI is inconsistent with itself (a recipe it says it can carry \
                      out, with nothing to carry it out with); never a fault of the \
                      machine. Exit 1 is also any other error the command reports on \
                      stderr, such as `--json` combined with a fix-id.",
    },
    // Proved by `the_unknown_id_description_names_the_usage_error_it_shares_a_code_with`
    // (`manifest.rs`), `a_usage_error_exits_with_the_code_published_for_an_unknown_fix_id`
    // (`apps/rocm/src/main.rs`) and diagnose-34, which runs the binary.
    Meaning {
        name: "unknown_id",
        code: UNKNOWN_ID,
        description: "No catalog entry has that fix-id; no fix step was run, and a \
                      stderr line starts with `Unknown fix-id:`. Exit 2 is also what \
                      the argument parser returns for a malformed command line (an \
                      unknown option, a missing value, or a value it cannot read, such \
                      as a non-number for `--device-index`, or a negative one written \
                      after a space, `--device-index -1`, which it reads as an \
                      unknown option), before any fix-id is looked up; that refusal \
                      has a stderr line starting with `error:` and never says \
                      `Unknown fix-id:`. Another line, such as a one-time `rocm:` \
                      notice, can come first. The code alone cannot tell the two \
                      apart; the message can.",
    },
    // Proved in `fix.rs` by `the_class_gate_is_reached_only_after_the_platform_gate`
    // and `the_published_exit_codes_are_the_ones_apply_returns` (another
    // platform), and in `fix/runners.rs` by
    // `a_negative_device_index_is_not_applicable_and_nothing_runs` (an argument
    // it cannot use); that only `--device-index=-1` reaches the runner, and
    // `--device-index -1` is a usage error, is pinned through the real parser
    // by `a_negative_device_index_reaches_the_fix_only_when_written_with_equals`
    // in `apps/rocm/src/main.rs`. The missing tool, install and home-directory
    // branches are not driven by a test. A missing home directory returns 3
    // only from the fixes that write a file there (on Linux, fix-6, and fix-9
    // when given `--device-index`; without one fix-9 only prints the query and
    // exits 0 before it looks); fix-2 on Linux only reports, and exits 0
    // without one.
    Meaning {
        name: "not_applicable",
        code: NOT_APPLICABLE,
        description: "The entry exists but cannot be used here: it is for another \
                      platform, the host lacks something the fix cannot do without (a \
                      tool it runs, or `sudo` when not root; an install it points at; \
                      the current user's name; or a home directory to write a file \
                      in), or an argument it was given is one it cannot \
                      use, such as a negative device index written `--device-index=-1`. \
                      Nothing was tried. Written with a space instead, `--device-index -1` \
                      is a usage error and exits 2 (see `unknown_id`).",
    },
    // Proved in `fix/runners.rs` by
    // `a_failed_write_returns_4_rather_than_reporting_success` (a file write);
    // `render_group_child_failure_says_nothing_changed_and_returns_4`,
    // `unset_override_setx_failure_returns_4` and
    // `path_export_write_failure_returns_4` (a command that exits non-zero);
    // `render_group_timeout_says_timed_out_and_how_to_check_not_that_nothing_changed`
    // and `pin_device_setx_timeout_says_timed_out_and_how_to_check` (a
    // command that does not finish); and
    // `windows_path_read_failure_aborts_before_plan_or_write`,
    // `unset_override_user_read_timeout_stops_before_anything_is_reported_or_cleared`,
    // `unset_override_machine_read_failure_stops_before_clearing_the_user_scope`,
    // `pin_device_read_timeout_stops_before_setx`,
    // `unset_override_dry_run_with_a_failed_read_stops_without_a_plan`,
    // `unset_override_dry_run_with_a_failed_machine_read_stops_without_a_plan`
    // and `pin_device_dry_run_with_a_failed_read_stops_without_a_plan` (a
    // failed read, under `--dry-run` too). Those runners take an injected command
    // runner, so no test starts the real program.
    Meaning {
        name: "failed",
        code: FAILED,
        description: "A step of the fix failed: a command it ran exited non-zero or could \
                      not be started, a file it wrote could not be written, or a read of \
                      state it needed before planning did not complete (on Windows, the \
                      current User value that fix-2, fix-6, and fix-9 with a device index \
                      read first, and for fix-2 the Machine value too, even under \
                      `--dry-run`). The change that step was to make was not made. If a \
                      command instead did not finish (it timed out or was stopped), the \
                      change may or may not have been made: stderr says how to check it \
                      and which `rocm fix` to re-run.",
    },
    // Proved in `fix/runners.rs` by `declining_consent_returns_5_and_writes_nothing`,
    // `windows_decline_on_user_scope_returns_5` and
    // `windows_decline_with_machine_scope_also_set_still_returns_5`, and for a
    // stdin that is not a terminal by
    // `non_interactive_shell_refuses_instead_of_proceeding` in `fix/consent.rs`.
    Meaning {
        name: "declined",
        code: DECLINED,
        description: "The fix needed confirmation and did not get it: the user answered \
                      no, or stdin is not a terminal and `--yes` was not given. Nothing \
                      the confirmation guarded was changed.",
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers are the contract scripts read, so each is pinned here as a
    /// literal, beside its name. Changing one changes what every caller of
    /// `rocm` receives, and has to be made in this list on purpose.
    #[test]
    fn each_named_exit_code_has_its_value() {
        assert_eq!(
            [
                ("OK", OK),
                ("INTERNAL", INTERNAL),
                ("UNKNOWN_ID", UNKNOWN_ID),
                ("USAGE", USAGE),
                ("NOT_APPLICABLE", NOT_APPLICABLE),
                ("FAILED", FAILED),
                ("DECLINED", DECLINED),
                ("NOT_READY", NOT_READY),
            ],
            [
                ("OK", 0),
                ("INTERNAL", 1),
                ("UNKNOWN_ID", 2),
                ("USAGE", 2),
                ("NOT_APPLICABLE", 3),
                ("FAILED", 4),
                ("DECLINED", 5),
                ("NOT_READY", 3),
            ]
        );
    }

    /// `rocm fix --json` publishes these six names and numbers and nothing
    /// else: `doctor-catalog.json` and the rocm-doctor skill read them.
    #[test]
    fn the_published_table_names_the_six_codes_of_rocm_fix() {
        let published: Vec<(&str, i32)> = MEANINGS.iter().map(|m| (m.name, m.code)).collect();
        assert_eq!(
            published,
            [
                ("ok", 0),
                ("internal", 1),
                ("unknown_id", 2),
                ("not_applicable", 3),
                ("failed", 4),
                ("declined", 5),
            ]
        );
    }

    #[test]
    fn a_code_becomes_the_process_status_it_names() {
        for code in [OK, INTERNAL, UNKNOWN_ID, NOT_APPLICABLE, FAILED, DECLINED] {
            assert_eq!(process_status(code), ExitCode::from(code as u8));
        }
        assert_eq!(process_status(OK), ExitCode::SUCCESS);
        assert_eq!(process_status(INTERNAL), ExitCode::FAILURE);
    }
}
