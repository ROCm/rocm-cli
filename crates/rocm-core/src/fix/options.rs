// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The knobs and vocabulary of `rocm fix`.
//!
//! [`FixOptions`] carries what the caller asked for (`--yes`, `--dry-run`,
//! `--device-index`), and [`FixClass`] says what running a catalog entry will do
//! to the machine. The codes `apply` returns are in [`crate::exit_code`]. The
//! catalog and its runners live in the sibling modules of `fix.rs`, which
//! re-exports the public names from here.

use serde::{Deserialize, Serialize};

/// Options controlling how a fix is applied.
#[derive(Debug, Clone, Default)]
pub struct FixOptions {
    /// Skip the interactive confirmation (the user already approved the plan).
    pub yes: bool,
    /// Show the plan without changing anything. A Windows fix that reads the
    /// current value first stops with [`crate::exit_code::FAILED`] and no plan
    /// when that read fails.
    pub dry_run: bool,
    /// For `fix-9-igpu-dgpu`: the discrete GPU index to pin.
    pub device_index: Option<i64>,
}

/// What `rocm fix <id>` will do with an entry — the answer to "will running
/// this plainly change my machine?".
///
/// This was a `bool` (`auto_applicable`), and a bool could not say two things
/// the catalog needed to say. `fix-2-unset-override` applies itself on Windows
/// but only reports on Linux, where its runner takes no [`FixOptions`] and
/// never mutates. `fix-9-igpu-dgpu` applies itself only once it is told which
/// device to pin, and merely prints the identifying query otherwise. Both were
/// marked auto-applicable, so both told a user — and an agent — that the CLI
/// was about to act when it was not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FixClass {
    /// `rocm fix <id>` carries it out (asking first, unless `--yes`).
    Auto,
    /// `rocm fix <id>` carries it out only once the argument named in
    /// [`Platform::needs`] is supplied; without it, it reports what to pass and
    /// changes nothing.
    NeedsArgument,
    /// `rocm fix <id>` leaves the machine alone. The fix is real; carrying it
    /// out needs sudo, a reboot, a reinstall or a download.
    ///
    /// This says nothing about whether a runner runs. `fix-2-unset-override`
    /// is print-only on Linux and still reads the live override and scans the
    /// shell rc files to report where it is set — it just never writes.
    #[default]
    PrintOnly,
    /// The problem can be detected and explained, but no reliable fix exists.
    /// `rocm fix <id>` names it and applies nothing.
    ///
    /// Defaulting to [`FixClass::PrintOnly`] rather than this one is
    /// deliberate: a missing class should understate what the CLI will do, and
    /// "there is no fix" is a stronger claim than "here are the steps".
    DiagnoseOnly,
}

impl FixClass {
    /// Every class, in declaration order.
    ///
    /// `pub` only so the rocm-doctor skill's drift guard
    /// (`tests/e2e-cucumber/tests/skill_reference.rs`) can compare the classes
    /// `SKILL.md` lists with the ones the CLI serializes; hidden from the docs
    /// because it is not an API to build on.
    ///
    /// Nothing checks that this list is complete: the exhaustive `match` in
    /// `every_class_serializes_to_its_kebab_case_name_and_back` makes a new
    /// variant name its spelling there, but a variant left out of this list is
    /// left out of every check that iterates it.
    #[doc(hidden)]
    pub const ALL: [Self; 4] = [
        Self::Auto,
        Self::NeedsArgument,
        Self::PrintOnly,
        Self::DiagnoseOnly,
    ];

    /// Whether `rocm fix <id>`, invoked with no extra arguments, will change
    /// the machine. This is the claim the old `auto_applicable` bool was making.
    #[must_use]
    pub const fn applies_itself(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// The marker shown in the catalog listing and in `diagnose` output.
    #[must_use]
    pub const fn marker(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::NeedsArgument => "NEEDS-ARG",
            Self::PrintOnly => "PRINT-ONLY",
            Self::DiagnoseOnly => "DIAGNOSE-ONLY",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FixClass;

    /// The class names `rocm diagnose --json` writes as `fix.class` and `rocm fix
    /// --json` publishes per platform, which the rocm-doctor skill lists for an
    /// agent to act on. `skill_reference.rs` holds the skill's list to
    /// [`FixClass::ALL`] run through serde; this holds serde to these names, so a
    /// changed `rename_all` or a renamed variant fails here and not only in the
    /// skill's guard.
    #[test]
    fn every_class_serializes_to_its_kebab_case_name_and_back() {
        for class in FixClass::ALL {
            // Exhaustive on purpose: a new variant does not compile until it
            // names its spelling here (and, by the comment on `ALL`, joins it).
            let name = match class {
                FixClass::Auto => "auto",
                FixClass::NeedsArgument => "needs-argument",
                FixClass::PrintOnly => "print-only",
                FixClass::DiagnoseOnly => "diagnose-only",
            };
            assert_eq!(
                serde_json::to_value(class).expect("a class serializes"),
                serde_json::json!(name),
                "{class:?}"
            );
            assert_eq!(
                serde_json::from_value::<FixClass>(serde_json::json!(name))
                    .expect("the name deserializes"),
                class
            );
        }
        for (at, class) in FixClass::ALL.iter().enumerate() {
            assert!(
                !FixClass::ALL[at + 1..].contains(class),
                "ALL lists {class:?} twice"
            );
        }
    }
}
