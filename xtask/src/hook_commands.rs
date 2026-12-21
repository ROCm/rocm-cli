// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The hook commands that do not need `rocm-core`, defined once so that the
//! `xtask-hooks` binary (`src/hooks_main.rs`), built without the `full` feature,
//! and `xtask` (`src/main.rs`) share one definition, one flag set and one dispatch.
//! The `rocm-core` that `xtask` links makes its release build expensive, which is
//! why the hooks run these from the binary that does not link it.
//!
//! The modules this one reaches are the `mod` declarations in `hooks_main.rs`.
//! They must not use `rocm-core`, `e2e-report` or any other dependency the `full`
//! feature gates, outside their tests; the hooks binary compiles them without
//! those, so one that did would not build there.

use std::path::PathBuf;

use anyhow::Result;
use clap::Subcommand;

use crate::{duplicate_helpers, lychee, manifest, module_size, powershell, tpn, verify_commits};

#[derive(Subcommand)]
pub(crate) enum HookCommand {
    /// Fail if any source file has more production lines than the limit,
    /// naming each offender with its count. Production lines exclude test-gated
    /// items (inline `#[cfg(test)]` modules and the like) and test-only files.
    /// There is one limit for every file and no way to exempt one; the limit
    /// and the definition are in `xtask/src/module_size.rs`.
    CheckModuleSize,
    /// Fail if, under `apps/`, `crates/` or `engines/`, a free function whose
    /// body spans at least five lines is token-identical to one in another file, or
    /// reuses the name of a public function in `rocm-core` or
    /// `rocm-engine-protocol`, and the group is not listed with a reason in
    /// `duplicate-helpers.toml`; also fail on a listed group that is gone.
    /// Methods, shorter functions, copies inside one file and near-copies are
    /// not seen. The rules are in `xtask/src/duplicate_helpers.rs`.
    CheckDuplicateHelpers,
    /// Regenerate the Cargo dependency table in MANIFEST.md from `cargo metadata`.
    Manifest {
        /// Verify the table is up to date without writing; exit non-zero if it would change.
        #[arg(long)]
        check: bool,
    },
    /// Regenerate THIRD_PARTY_NOTICES.txt from the dependency tree via cargo-about
    /// (using the committed `about.toml` and `about.hbs`).
    Tpn {
        /// Verify the notices file is up to date without writing; exit non-zero if it would change.
        #[arg(long)]
        check: bool,
        /// Warn and pass when cargo-about is missing or not the pinned version, instead of
        /// failing. For the local git hook; conflicts with --check so CI's gate always runs.
        #[arg(long, conflicts_with = "check")]
        if_available: bool,
    },
    /// Check that every local markdown link resolves, with lychee and the committed
    /// `lychee.toml` (the local counterpart of the `docs-links` CI job).
    Lychee {
        /// Warn and pass when lychee is not installed, instead of failing. For the
        /// local git hook; the `docs-links` CI job stays the gate.
        #[arg(long)]
        if_available: bool,
    },
    /// Verify that commits in a range are cryptographically signed and carry a
    /// DCO `Signed-off-by` trailer.
    VerifyCommits {
        /// Base ref for the `<base>..HEAD` range. Defaults to the PR base branch
        /// (`origin/$GITHUB_BASE_REF`) in CI, otherwise whichever of `origin/main`
        /// and `origin/release/*` is closest to `HEAD`.
        #[arg(long)]
        base: Option<String>,
        /// Strict mode: require GitHub to report each signature as "Verified"
        /// (shells out to the `gh` CLI). Mutually exclusive with `--check-config`.
        #[arg(long, conflicts_with = "check_config")]
        require_verified: bool,
        /// Assert only that commit signing is configured locally, without
        /// inspecting any commits. Mutually exclusive with `--base`/`--require-verified`.
        #[arg(long, conflicts_with_all = ["base", "require_verified"])]
        check_config: bool,
    },
    /// Lint PowerShell scripts with PSScriptAnalyzer (parse errors are reported
    /// too, so this also covers syntax).
    PowershellLint {
        /// PowerShell executable to run (e.g. `pwsh` or `powershell`). When set,
        /// it is an error if that shell is missing — CI uses this to assert
        /// coverage under a specific edition. When omitted, `pwsh` then
        /// `powershell` is auto-detected and the check skips cleanly on a
        /// non-Windows host, or if neither the shell nor the PSScriptAnalyzer
        /// module is available.
        #[arg(long)]
        shell: Option<String>,
        /// `.ps1` files to lint. When none are given, all tracked `*.ps1`
        /// (excluding `third_party/`) are checked.
        files: Vec<PathBuf>,
    },
}

pub(crate) fn run(command: HookCommand) -> Result<()> {
    match command {
        HookCommand::CheckModuleSize => module_size::run()?,
        HookCommand::CheckDuplicateHelpers => duplicate_helpers::run()?,
        HookCommand::Manifest { check } => manifest::run(check)?,
        HookCommand::Tpn {
            check,
            if_available,
        } => tpn::run(check, if_available)?,
        HookCommand::Lychee { if_available } => lychee::run(if_available)?,
        HookCommand::VerifyCommits {
            base,
            require_verified,
            check_config,
        } => {
            // `--check-config` is declared `conflicts_with_all = ["base",
            // "require_verified"]`, so clap rejects those combinations before we
            // get here.
            if check_config {
                verify_commits::check_config()?;
            } else {
                verify_commits::run(base, require_verified)?;
            }
        }
        HookCommand::PowershellLint { shell, files } => powershell::run(shell, files)?,
    }
    Ok(())
}

/// The name of each command `HookCommand` defines, read through clap so a command
/// added to the enum is seen by the tests that call this.
#[cfg(test)]
pub(crate) fn command_names() -> Vec<String> {
    HookCommand::augment_subcommands(clap::Command::new("xtask-hooks"))
        .get_subcommands()
        .map(|command| command.get_name().to_owned())
        .collect()
}
