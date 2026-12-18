// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Repository task runner.
//!
//! Provides release-artifact signing, the MANIFEST.md dependency-table
//! generator, third-party-notices generation, commit-trust verification,
//! PowerShell linting, and markdown-link checking. Each command's
//! implementation lives in its own module; this file holds only the CLI
//! definition and dispatch. Run via the workspace alias `cargo xtask <command>`.

mod affected;
mod amd_smi_launch_contract;
mod architecture_doc;
mod ascii_output_contract;
mod catalog;
mod chat_import_contract;
mod coverage;
mod crate_edges;
mod cross_crate_reads;
mod dash_text_edit_contract;
mod demos;
mod deps;
mod duplicate_helpers;
mod e2e;
mod e2e_prewarm;
mod e2e_prewarm_vision;
mod e2e_queue_import;
mod e2e_report;
mod engine_stdio_client_contract;
mod env_mutation_contract;
mod eval_fixtures;
mod gpu_rerun_rate;
mod host_baseline_contract;
mod lychee;
mod manifest;
mod manifest_downloads_contract;
mod module_size;
mod nightly_canary;
mod package;
mod paths;
mod powershell;
mod prepush;
mod prepush_stamp;
mod proptest_regressions_contract;
mod release_readiness;
mod remote_ssh;
mod report_mailbox;
mod report_rollup;
mod rocm_releases;
#[cfg(test)]
mod rust_source;
mod sdk_dry_run;
mod signing;
mod smoke;
mod test_work_dir;
mod testing_guide_size;
mod tpn;
mod verify_commits;
mod verify_dist;
mod verify_dist_archive;
mod verify_dist_trust;
mod verify_pinned_keys;
mod vllm_route_check;
mod wheel;
mod workflow_contract;
mod xfail_hint;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask", about = "rocm-cli repository tasks")]
pub(crate) struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Generate a 2048-bit RSA signing keypair (PKCS#8 private + SPKI public PEM).
    Keygen {
        /// Path to write the PKCS#8 private-key PEM.
        #[arg(long)]
        private_out: PathBuf,
        /// Path to write the SubjectPublicKeyInfo public-key PEM.
        #[arg(long)]
        public_out: PathBuf,
    },
    /// Sign a file with an RSA private key (RSASSA-PKCS#1 v1.5 over SHA-256).
    Sign {
        /// Path to the PKCS#8 private-key PEM.
        #[arg(long)]
        private_key: PathBuf,
        /// File whose contents are signed.
        #[arg(long = "in")]
        input: PathBuf,
        /// Path to write the raw signature bytes.
        #[arg(long = "out")]
        output: PathBuf,
    },
    /// Verify a file's signature against an RSA public key.
    Verify {
        /// Path to the SubjectPublicKeyInfo public-key PEM. When omitted, the key is
        /// read from the `ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` environment variable.
        #[arg(long)]
        public_key: Option<PathBuf>,
        /// File whose signature is checked.
        #[arg(long = "in")]
        input: PathBuf,
        /// Path to the raw signature bytes.
        #[arg(long)]
        signature: PathBuf,
    },
    /// Assert the release/metadata public keys pinned in the installers and
    /// `apps/rocm/src/therock/fetch.rs` match the canonical published keys under
    /// `docs/keys/`, and that any configured CI signing key matches the pinned
    /// current release key. Each slot must be assigned exactly once (install.sh
    /// must also mark it `readonly`), and a slot whose canonical key is not
    /// published yet must be empty.
    VerifyPinnedKeys,
    /// Verify release dist assets before publication: asset names, bundle
    /// contents, `.sha256` sidecars, detached `.sig` signatures (verified, not
    /// just present, when signatures are required) and, optionally, that no stale
    /// publishable file sits in the directory. This is not `release-readiness`,
    /// the nightly summary.
    VerifyDist(verify_dist::Args),
    /// Print the workspace crates affected by a git range (changed crates, the
    /// crates whose tests read a changed file from outside their own
    /// directory, and their transitive dependents) as `cargo`
    /// package-selection flags, so CI can build/test only what a change can
    /// reach instead of `--workspace`.
    ///
    /// Output is `--workspace` (fall back to the full workspace — used whenever a
    /// change can't be confined to specific crates, e.g. `Cargo.lock` or the
    /// toolchain file), or `-p <crate> ...`, or empty (nothing Rust-relevant
    /// changed). Note: selection follows the Cargo dependency graph, so a test
    /// that exercises another crate only indirectly (e.g. via a subprocess) is
    /// not captured — the conservative fallbacks cover the common such triggers.
    Affected {
        /// Base ref for the `<base>...HEAD` (merge-base) range. Defaults to
        /// `origin/main`.
        #[arg(long)]
        base: Option<String>,
    },
    /// Run one cargo step of the pre-push hook over only the crates the push
    /// affects: the changed crates plus their transitive dependents, selected
    /// as `cargo xtask affected` does, from the range prek exports to the hook
    /// (`PRE_COMMIT_FROM_REF`..`PRE_COMMIT_TO_REF`).
    ///
    /// The step runs over the whole workspace whenever the affected crates
    /// cannot be determined, and prints why. It is skipped only when the
    /// selection is known and has nothing for the step to check. CI's Windows
    /// debug job (for any Rust change), the merge queue and `main` check the
    /// whole workspace.
    ///
    /// A step that already passed on this exact tree (same cargo command,
    /// toolchain and environment, clean working tree) is skipped, and a pass is
    /// recorded after a green run; see `xtask/src/prepush_stamp.rs`.
    PrePushCheck {
        /// Which step to run.
        #[arg(value_enum)]
        check: prepush::Check,
        /// Base ref for the `<base>...HEAD` range, instead of the ref prek
        /// provides. Without either it defaults to `origin/main`.
        #[arg(long)]
        base: Option<String>,
        /// Print the scope and the cargo command without running it.
        #[arg(long)]
        dry_run: bool,
        /// Run the step even when this tree already passed it, and record the
        /// new result. `ROCM_PRE_PUSH_RERUN=1` does the same, for the hook.
        #[arg(long)]
        rerun: bool,
    },
    /// Fail if any first-party crate has gained a normal/build dependency
    /// edge outside the allowlist pinned in `xtask/src/crate_edges.rs`.
    /// Dev-dependency edges are exempt (Cargo permits those to cycle).
    CheckCrateEdges,
    /// Fail if any source file has more than 1,500 production lines, naming
    /// each offender with its count. Production lines exclude test-gated items
    /// (inline `#[cfg(test)]` modules and the like) and test-only files. There
    /// is one limit for every file and no way to exempt one; the definition is
    /// in `xtask/src/module_size.rs`.
    CheckModuleSize,
    /// Fail if, under `apps/`, `crates/` or `engines/`, a free function whose
    /// body spans at least five lines is token-identical to one in another file, or
    /// reuses the name of a public function in `rocm-core` or
    /// `rocm-engine-protocol`, and the group is not listed with a reason in
    /// `duplicate-helpers.toml`; also fail on a listed group that is gone.
    /// Methods, shorter functions, copies inside one file and near-copies are
    /// not seen. The rules are in `xtask/src/duplicate_helpers.rs`.
    CheckDuplicateHelpers,
    /// Fail if a production source file (a `.rs` file under `apps/*/src`,
    /// `crates/*/src` or `engines/*/src`), or a `.rs` file under `xtask/src`,
    /// `tests/e2e-cucumber/src` or `tests/e2e-cucumber/tests`, has no entry in
    /// `docs/architecture.md`.
    CheckArchitectureDoc,
    /// Regenerate the published Doctor catalog manifest from the compiled catalog.
    Catalog {
        /// Verify the published manifest is current without writing; exit
        /// non-zero if it would change.
        #[arg(long)]
        check: bool,
    },
    /// Regenerate the recorded `rocm` output the rocm-doctor skill evals replay
    /// from the compiled catalog (skills/rocm-doctor/evals/fixtures/).
    EvalFixtures {
        /// Verify the committed recordings are current without writing; exit
        /// non-zero if any is missing, stale, or unexpected.
        #[arg(long)]
        check: bool,
    },
    /// Verify every workspace crate's line coverage against the per-crate
    /// floors committed in `coverage-floors.toml`.
    ///
    /// Fails naming each crate that dropped below its floor, each crate with no
    /// floor at all (so a new workspace member cannot land outside the gate),
    /// and each floor whose crate no longer reports coverage. Requires
    /// `cargo-llvm-cov`.
    Coverage {
        /// Rewrite `coverage-floors.toml` from the current measurement instead
        /// of checking against it. Use after adding tests to ratchet a floor up.
        #[arg(long)]
        bless: bool,
    },
    /// Lock and check the third-party runtimes rocm-cli installs (binaries
    /// pinned with mise, Python stacks locked per OS with uv).
    Deps {
        #[command(subcommand)]
        command: deps::DepsCommand,
    },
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
    /// Build the demo binaries and render the deterministic CLI and Console GIFs.
    Demos {
        /// Demo names to render. When omitted, renders `cli` and `console`.
        #[arg(value_name = "DEMO")]
        names: Vec<String>,
        /// Use binaries already present in `ROCM_BIN_DIR` or the release target dir.
        #[arg(long)]
        skip_build: bool,
    },
    /// Check the assumptions `rocm remote` makes about ssh, scp and the remote's
    /// service and serve tooling, against a real OpenSSH server in a container.
    /// Needs `docker`, `ssh`, `scp`, `ssh-keygen` and `sh`; no GPU, ROCm or tailnet.
    RemoteSsh,
    /// Package the built release binaries into a distribution archive
    /// (`.tar.gz` on Unix, `.zip` on Windows) with a SHA-256 sidecar and, when a
    /// signing key is configured, a detached signature.
    ///
    /// Replaces the former `scripts/package-{linux,windows}-release` scripts with
    /// one cross-platform command. Signing inputs are read from the environment
    /// for parity with those scripts: `ROCM_CLI_SIGNING_PRIVATE_KEY_PATH` (a PEM
    /// file) or `ROCM_CLI_SIGNING_PRIVATE_KEY_PEM` (an inline PEM); set
    /// `ROCM_CLI_REQUIRE_SIGNATURE=1` to fail unless a signature is produced.
    Package {
        /// Distribution name (the archive stem and top-level bundle directory),
        /// e.g. `rocm-cli-1.2.3-linux-amd64`.
        dist_name: String,
        /// Output directory for the bundle directory and archive. Relative paths
        /// are resolved against the workspace root. Defaults to `dist`.
        #[arg(default_value = "dist")]
        output_dir: PathBuf,
        /// Optional cross-compilation target triple selecting the
        /// `target/<triple>/release` binaries instead of `target/release`.
        #[arg(long)]
        target: Option<String>,
    },
    /// Build the release `rocm` binary and run the cucumber-rs E2E suite.
    ///
    /// The harness resolves every scenario's expectation (pass / xfail / skip)
    /// per host from its tags + a capability probe + `expectations.toml`, so no
    /// tier flag or tag filter is needed — one run covers a whole platform.
    /// Extra arguments after `--` are still forwarded to the cucumber CLI for
    /// ad-hoc local use, e.g. `cargo xtask e2e -- -n serve-inference`.
    E2e {
        /// Arguments forwarded verbatim to the cucumber test binary (name filter
        /// `-n`, `--fail-fast`, etc.). Not used by CI.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Prepare the shared managed runtime the GPU E2E lanes serve against,
    /// refreshing it when the channel index has published a newer version.
    ///
    /// Replaces the lanes' existence-only pre-warm guard, which never reinstalled
    /// and so froze every GPU lane on whatever runtime was installed first. The
    /// tree stays a cache: an install happens only when nothing is present for the
    /// channel, an in-place side-by-side update only when the index is genuinely
    /// ahead, and anything unclear (an unreachable index) reuses what is there.
    /// `--version`/`--build-date` override all of that: a pin is served if already
    /// installed, else freshly installed side-by-side — the index's latest is
    /// never consulted while a pin is set.
    E2ePrewarm {
        /// TheRock package channel the shared runtime should track.
        #[arg(long, default_value = "release")]
        channel: String,
        /// Recent installs to keep per channel, format, GPU family, and
        /// toolchain choice when pruning after an install or update.
        #[arg(long, default_value_t = 2)]
        keep: usize,
        /// Pre-warm root holding `config/`, `data/`, and `cache/`. Its
        /// `data/runtimes` is what the lanes export as `E2E_SHARED_RUNTIMES_DIR`.
        #[arg(long)]
        prewarm_dir: PathBuf,
        /// Pin the pre-warmed SDK to this exact TheRock package version instead
        /// of tracking the channel's latest.
        #[arg(long, conflicts_with_all = ["build_date", "release_label"])]
        version: Option<String>,
        /// Pin the pre-warmed SDK to the TheRock package built on this date.
        #[arg(
            long,
            value_name = "YYYY-MM-DD",
            conflicts_with_all = ["version", "release_label"]
        )]
        build_date: Option<String>,
        /// Pin the pre-warmed SDK to one of the three newest final releases
        /// listed on the release channel's package indexes (see
        /// `rocm_releases`), for the self-hosted sdk_version matrix. `current` tracks the channel's latest, same as
        /// omitting `--version`/`--build-date` entirely. When
        /// `E2E_RELEASE_PINS` holds the JSON `release-pins` printed, `n-1`/`n-2`
        /// use those versions instead of reading the indexes again.
        #[arg(long, conflicts_with_all = ["version", "build_date"])]
        release_label: Option<rocm_releases::ReleaseLabel>,
    },
    /// Print, as one JSON object, the versions `n-1` and `n-2` resolve to on the
    /// release channel's package indexes right now. The E2E workflow's `changes`
    /// job runs it once and hands the result to every sdk_version leg.
    ReleasePins,
    /// Consolidate per-platform E2E `report.json` files (one per CI job/runner)
    /// into a single cross-platform HTML report, and print a summary matrix to
    /// stdout for `$GITHUB_STEP_SUMMARY`.
    E2eReport {
        /// Directory holding the downloaded E2E artifacts. Each immediate subdir
        /// containing a `report.json` is treated as one platform; its name (an
        /// `e2e-*-report` artifact name) becomes the platform label.
        #[arg(long)]
        artifacts_dir: PathBuf,
        /// Path to write the consolidated HTML report.
        #[arg(long)]
        html_out: PathBuf,
    },
    /// Bring a finished run of the shared GPU queue into the nightly's E2E
    /// report: write each lane's reports where `e2e-report` reads them, named
    /// for the lane and for whether the queue blocks on it, and write a status
    /// section for the top of the support matrix. With `--absent`, import
    /// nothing and say why. See docs/nightly-on-the-queue.md.
    E2eQueueImport(e2e_queue_import::Args),
    /// Count received Doctor reports from an export of the report mailbox.
    ///
    /// Reads `.eml` files (one message each) and raw `.json` report bodies,
    /// and prints how many reports describe each problem, at every level of
    /// the group key, with refused and unreadable reports counted apart.
    ///
    /// Also prints the weekly trend, by the week each mail was sent in (only
    /// the week is kept from its `Date`), and names any week in which a known
    /// problem rose sharply against its recent average. The first and the
    /// latest week of the export may be partial: the first is never part of a
    /// baseline, and a rise in the latest is a lower bound. Sends and files
    /// nothing. Counts are reports, not people.
    ReportRollup(report_rollup::Args),
    /// Print the share of merge-queue entries in which a GPU lane was re-run,
    /// against the 5% target, from the GitHub Actions API through `gh`.
    ///
    /// An entry is a `merge_group` run of `ci.yml`; a re-run is a job of
    /// `e2e-selfhosted.yml` named `E2E tests (...)` that ran again on an
    /// attempt above 1 (not skipped, and not a copy GitHub carries over from
    /// an earlier attempt). Also prints how many entries had a GPU lane fail
    /// on its first attempt and how many are still in progress.
    /// Reads and prints only; never a gate, and exits 0 whatever the rate.
    GpuRerunRate(gpu_rerun_rate::Args),
    /// Compute a mechanical GO/NO-GO release-readiness verdict and status
    /// table from the nightly build/E2E results and commits since the last
    /// release tag, plus the categorized facts an LLM narrative step drafts
    /// prose from (the verdict and table never depend on that step).
    ReleaseReadiness {
        /// Baseline tag for `git log <tag>..HEAD` (e.g. the last published
        /// release tag, resolved by the caller via `git describe --tags
        /// --abbrev=0 --match 'v*' --exclude 'v*-*'`).
        #[arg(long)]
        since_tag: String,
        /// Path to the consolidated E2E `support-matrix.md` produced by
        /// `cargo xtask e2e-report` (reused as-is, not regenerated).
        #[arg(long)]
        e2e_report: PathBuf,
        /// The calling workflow's own nightly Linux build job result
        /// (`needs.nightly.result`).
        #[arg(long)]
        nightly_result: String,
        /// The calling workflow's own nightly Windows build job result
        /// (`needs.windows-nightly.result`).
        #[arg(long)]
        windows_result: String,
        /// The calling workflow's `e2e-report-nightly` job result (`needs.e2e-report-nightly.result`).
        /// That job already fails if any E2E lane that ran didn't upload its
        /// `report.json` (preflight failure, timeout, runner loss), which would
        /// otherwise just vanish from the consolidated E2E report's totals,
        /// reading as zero failures. Gating on this job's result covers every
        /// lane, present and future, with no second copy of the lane list. The
        /// lane jobs' own results are not read.
        /// Caveat: a re-run can pass on an earlier attempt's artifact, so this
        /// can miss a lane.
        #[arg(long)]
        e2e_report_job_result: String,
        /// Path to write the structured facts JSON (input to the narrative step).
        #[arg(long)]
        out: PathBuf,
        /// Path to write the mechanical verdict + status table markdown.
        #[arg(long)]
        table_out: PathBuf,
    },
    /// Run the local no-fallback smoke gate: build, then drive the built
    /// `rocm`, `rocmd` and engine binaries against a throwaway state root and
    /// assert their first-run output — chiefly that every GPU-required path
    /// fails loudly rather than falling back to CPU.
    Smoke {
        /// Build profile to build and smoke. `debug` builds the whole workspace
        /// with all targets; `release` builds only the four binaries the gate
        /// runs.
        #[arg(long, value_enum, default_value_t = smoke::Profile::Debug)]
        profile: smoke::Profile,
        /// Smoke binaries that are already built instead of building first.
        #[arg(long)]
        skip_build: bool,
        /// Target directory to build into and to find the binaries in, under its
        /// profile subdirectory. Relative paths resolve against the workspace
        /// root. Defaults to `CARGO_TARGET_DIR`, or `target` under the workspace
        /// root; either way the build is given the same directory explicitly.
        #[arg(long)]
        target_dir: Option<PathBuf>,
    },
    /// Check that an unpinned nightly SDK install still resolves to the current
    /// TheRock nightly stream, by running `rocm install sdk --dry-run` for each
    /// family. Metadata only: nothing is installed and no GPU is needed. Exits 1
    /// when a family does not resolve to the current stream, 2 when the check
    /// could not run.
    NightlyCanary {
        /// The `rocm` binary to probe.
        #[arg(long)]
        rocm: PathBuf,
        /// The resolver source that declares the nightly stream's constants.
        /// Defaults to `apps/rocm/src/therock/source.rs` under the workspace root.
        #[arg(long)]
        source_file: Option<PathBuf>,
        /// A family to probe; repeat for several. Defaults to `gfx1100`,
        /// `gfx1200` and, off Windows, `gfx950`.
        #[arg(long = "family")]
        families: Vec<String>,
        /// How many days old the selected build may be before it is reported.
        #[arg(long, default_value_t = nightly_canary::DEFAULT_MAX_AGE_DAYS)]
        max_age_days: i64,
    },
    /// Check that the vLLM engine has an install route for the ROCm SDK an
    /// unpinned install picks, by running `rocm install sdk --dry-run` for the
    /// release and nightly channels on each Instinct arch and looking the selected
    /// version up in the engine's two build tables. Nothing is installed and no GPU
    /// is needed. Exits 1 when a selected SDK has no route (the workflow reports
    /// that as a warning), 2 when the check could not run.
    VllmRouteCheck {
        /// The `rocm` binary to probe.
        #[arg(long)]
        rocm: PathBuf,
        /// The engine's discovery table. Defaults to
        /// `engines/vllm/src/discover_builds.rs` under the workspace root.
        #[arg(long)]
        discover_file: Option<PathBuf>,
        /// The engine's static pin table. Defaults to
        /// `engines/vllm/src/wheel_builds.rs` under the workspace root.
        #[arg(long)]
        static_file: Option<PathBuf>,
        /// A channel to probe; repeat for several. Defaults to `release` and
        /// `nightly`.
        #[arg(long = "channel")]
        channels: Vec<String>,
        /// A family to probe; repeat for several. Defaults to `gfx942` and
        /// `gfx950`.
        #[arg(long = "family")]
        families: Vec<String>,
    },
    /// Build the `rocm-cli` PyPI wheel from already-built `rocm` and `rocmd`
    /// binaries, or check a built Linux wheel's `manylinux` tag with
    /// `auditwheel`. Never invokes cargo.
    Wheel(wheel::WheelArgs),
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
    /// Print an advisory note when a pull request references a bug that still
    /// has an expected-failure row in `tests/e2e-cucumber/expectations.toml`.
    /// Never fails a pull request over its content; CI appends the output to the
    /// job summary.
    XfailHint {
        /// Pull request title.
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        title: String,
        /// Pull request body.
        #[arg(long, default_value = "", allow_hyphen_values = true)]
        body: String,
        /// File holding the pull request's commit messages. Ignored when the file
        /// does not exist.
        #[arg(long)]
        commits_file: Option<PathBuf>,
    },
}

fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Keygen {
            private_out,
            public_out,
        } => signing::keygen(&private_out, &public_out)?,
        Command::Sign {
            private_key,
            input,
            output,
        } => signing::sign(&private_key, &input, &output)?,
        Command::Verify {
            public_key,
            input,
            signature,
        } => signing::verify(public_key.as_deref(), &input, &signature)?,
        Command::VerifyPinnedKeys => verify_pinned_keys::run()?,
        Command::VerifyDist(args) => verify_dist::run(&args)?,
        Command::Affected { base } => affected::run(base)?,
        command @ Command::PrePushCheck { .. } => run_pre_push_check(command, prepush::run)?,
        Command::CheckCrateEdges => crate_edges::run()?,
        Command::CheckModuleSize => module_size::run()?,
        Command::CheckDuplicateHelpers => duplicate_helpers::run()?,
        Command::CheckArchitectureDoc => architecture_doc::run()?,
        Command::Catalog { check } => catalog::run(check)?,
        Command::EvalFixtures { check } => eval_fixtures::run(check)?,
        Command::Coverage { bless } => coverage::run(bless)?,
        Command::Deps { command } => deps::run(command)?,
        Command::Manifest { check } => manifest::run(check)?,
        Command::Tpn {
            check,
            if_available,
        } => tpn::run(check, if_available)?,
        Command::Lychee { if_available } => lychee::run(if_available)?,
        Command::VerifyCommits {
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
        Command::Demos { names, skip_build } => demos::run(&names, skip_build)?,
        Command::RemoteSsh => remote_ssh::run()?,
        Command::Package {
            dist_name,
            output_dir,
            target,
        } => package::run(&dist_name, &output_dir, target.as_deref())?,
        Command::E2e { args } => e2e::run(&args)?,
        Command::E2ePrewarm {
            channel,
            keep,
            prewarm_dir,
            version,
            build_date,
            release_label,
        } => {
            let resolved_version = match release_label {
                Some(label) => match rocm_releases::pins_from_env()? {
                    Some(pins) => label.pin_from(&pins)?,
                    None => label.pin()?,
                },
                None => version,
            };
            e2e_prewarm::run(
                &channel,
                keep,
                &prewarm_dir,
                resolved_version.as_deref(),
                build_date.as_deref(),
            )?;
        }
        Command::ReleasePins => {
            println!(
                "{}",
                serde_json::to_string(&rocm_releases::resolve_pins()?)?
            );
        }
        Command::E2eReport {
            artifacts_dir,
            html_out,
        } => e2e_report::run(&artifacts_dir, &html_out)?,
        Command::E2eQueueImport(args) => e2e_queue_import::run(&args)?,
        Command::ReportRollup(args) => report_rollup::run(&args)?,
        Command::GpuRerunRate(args) => gpu_rerun_rate::run(&args)?,
        Command::ReleaseReadiness {
            since_tag,
            e2e_report,
            nightly_result,
            windows_result,
            e2e_report_job_result,
            out,
            table_out,
        } => release_readiness::run(
            &since_tag,
            &e2e_report,
            &nightly_result,
            &windows_result,
            &e2e_report_job_result,
            &out,
            &table_out,
        )?,
        Command::Smoke {
            profile,
            skip_build,
            target_dir,
        } => smoke::run(profile, skip_build, target_dir)?,
        Command::NightlyCanary {
            rocm,
            source_file,
            families,
            max_age_days,
        } => nightly_canary::run(&rocm, source_file.as_deref(), &families, max_age_days)?,
        Command::VllmRouteCheck {
            rocm,
            discover_file,
            static_file,
            channels,
            families,
        } => vllm_route_check::run(
            &rocm,
            discover_file.as_deref(),
            static_file.as_deref(),
            &channels,
            &families,
        )?,
        Command::Wheel(args) => wheel::run(&args)?,
        Command::PowershellLint { shell, files } => powershell::run(shell, files)?,
        Command::XfailHint {
            title,
            body,
            commits_file,
        } => xfail_hint::run(&title, &body, commits_file.as_deref())?,
    }
    Ok(())
}

/// The `pre-push-check` arm of [`run`]: hand each argument to `run` as parsed.
/// `run` is a parameter so a test sees exactly what arrives, in particular that
/// `--rerun` is not dropped on the way to the stamp logic.
fn run_pre_push_check(
    command: Command,
    run: impl FnOnce(prepush::Check, Option<String>, bool, bool) -> Result<()>,
) -> Result<()> {
    let Command::PrePushCheck {
        check,
        base,
        dry_run,
        rerun,
    } = command
    else {
        bail!("not a pre-push-check command");
    };
    run(check, base, dry_run, rerun)
}

/// The status a command asked to exit with, when its error is only that: a probe
/// that has already printed its findings returns [`sdk_dry_run::ExitWith`].
fn requested_exit_status(error: &anyhow::Error) -> Option<u8> {
    error
        .downcast_ref::<sdk_dry_run::ExitWith>()
        .map(|exit| exit.0)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if let Some(status) = requested_exit_status(&error) {
                return ExitCode::from(status);
            }
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clap::Parser;

    use super::{Cli, Command};

    fn rerun(args: &[&str]) -> bool {
        let cli = Cli::try_parse_from(args).expect("the arguments parse");
        let Command::PrePushCheck { rerun, .. } = cli.command else {
            panic!("expected pre-push-check");
        };
        rerun
    }

    /// What the dispatch hands to `prepush::run` for these arguments: the real
    /// clap parse, then the `pre-push-check` arm, with `run` recording its input.
    fn handed_to_run(args: &[&str]) -> (String, Option<String>, bool, bool) {
        let cli = Cli::try_parse_from(args).expect("the arguments parse");
        let mut seen = None;
        super::run_pre_push_check(cli.command, |check, base, dry_run, rerun| {
            seen = Some((format!("{check:?}"), base, dry_run, rerun));
            Ok(())
        })
        .expect("the dispatch succeeds");
        seen.expect("the arm calls run")
    }

    #[test]
    fn the_dispatch_hands_every_flag_to_run_unchanged() {
        assert_eq!(
            handed_to_run(&["xtask", "pre-push-check", "test"]),
            ("Test".to_string(), None, false, false)
        );
        assert_eq!(
            handed_to_run(&[
                "xtask",
                "pre-push-check",
                "clippy",
                "--base",
                "origin/main",
                "--dry-run",
                "--rerun",
            ]),
            (
                "Clippy".to_string(),
                Some("origin/main".to_string()),
                true,
                true
            )
        );
        // `--rerun` alone, and `--dry-run` alone, are not mixed up with each other.
        assert!(handed_to_run(&["xtask", "pre-push-check", "test", "--rerun"]).3);
        assert!(!handed_to_run(&["xtask", "pre-push-check", "test", "--rerun"]).2);
        assert!(handed_to_run(&["xtask", "pre-push-check", "test", "--dry-run"]).2);
        assert!(!handed_to_run(&["xtask", "pre-push-check", "test", "--dry-run"]).3);
    }

    #[test]
    fn pre_push_check_takes_rerun_and_defaults_to_off() {
        assert!(rerun(&["xtask", "pre-push-check", "test", "--rerun"]));
        assert!(!rerun(&["xtask", "pre-push-check", "test"]));
    }

    /// The probes' callers tell a finding (1) from a check that could not run
    /// (2); any other error is the ordinary failure `main` prints.
    #[test]
    fn a_probes_exit_status_is_carried_out_of_the_error_and_other_errors_carry_none() {
        for status in [1, 2] {
            let error = anyhow::Error::new(crate::sdk_dry_run::ExitWith(status));
            assert_eq!(super::requested_exit_status(&error), Some(status));
        }
        assert_eq!(
            super::requested_exit_status(&anyhow::anyhow!("an ordinary failure")),
            None
        );
    }

    #[test]
    fn nightly_canary_takes_a_repeatable_family_and_defaults_the_rest() {
        let parsed = |args: &[&str]| {
            let Command::NightlyCanary {
                rocm,
                source_file,
                families,
                max_age_days,
            } = Cli::try_parse_from(args)
                .expect("the arguments parse")
                .command
            else {
                panic!("expected nightly-canary");
            };
            (rocm, source_file, families, max_age_days)
        };
        let (rocm, source_file, families, max_age_days) =
            parsed(&["xtask", "nightly-canary", "--rocm", "target/release/rocm"]);
        assert_eq!(rocm, PathBuf::from("target/release/rocm"));
        assert_eq!((source_file, families.len(), max_age_days), (None, 0, 3));
        let (_, source_file, families, max_age_days) = parsed(&[
            "xtask",
            "nightly-canary",
            "--rocm",
            "rocm",
            "--family",
            "gfx1100",
            "--family",
            "gfx950",
            "--max-age-days",
            "7",
            "--source-file",
            "elsewhere.rs",
        ]);
        assert_eq!(families, ["gfx1100", "gfx950"]);
        assert_eq!(
            (source_file, max_age_days),
            (Some(PathBuf::from("elsewhere.rs")), 7)
        );
        assert!(
            Cli::try_parse_from(["xtask", "nightly-canary"]).is_err(),
            "--rocm is required: there is no binary to probe without it"
        );
    }

    #[test]
    fn vllm_route_check_takes_repeatable_channels_and_families_and_defaults_the_rest() {
        let parsed = |args: &[&str]| {
            let Command::VllmRouteCheck {
                rocm,
                discover_file,
                static_file,
                channels,
                families,
            } = Cli::try_parse_from(args)
                .expect("the arguments parse")
                .command
            else {
                panic!("expected vllm-route-check");
            };
            (rocm, discover_file, static_file, channels, families)
        };
        let (rocm, discover_file, static_file, channels, families) =
            parsed(&["xtask", "vllm-route-check", "--rocm", "target/release/rocm"]);
        assert_eq!(rocm, PathBuf::from("target/release/rocm"));
        assert_eq!(
            (discover_file, static_file, channels.len(), families.len()),
            (None, None, 0, 0)
        );
        let (_, discover_file, static_file, channels, families) = parsed(&[
            "xtask",
            "vllm-route-check",
            "--rocm",
            "rocm",
            "--channel",
            "nightly",
            "--family",
            "gfx942",
            "--family",
            "gfx950",
            "--discover-file",
            "d.rs",
            "--static-file",
            "s.rs",
        ]);
        assert_eq!(channels, ["nightly"]);
        assert_eq!(families, ["gfx942", "gfx950"]);
        assert_eq!(
            (discover_file, static_file),
            (Some(PathBuf::from("d.rs")), Some(PathBuf::from("s.rs")))
        );
        assert!(
            Cli::try_parse_from(["xtask", "vllm-route-check"]).is_err(),
            "--rocm is required: there is no binary to probe without it"
        );
    }

    /// CI passes the pull request's own text as the values, and a body that opens
    /// with a markdown bullet or a title that opens with `-` must be taken as the
    /// value, not read as a flag.
    #[test]
    fn xfail_hint_takes_text_that_starts_with_a_hyphen_as_its_value() {
        let cli = Cli::try_parse_from([
            "xtask",
            "xfail-hint",
            "--title",
            "--not-a-flag",
            "--body",
            "- first bullet",
            "--commits-file",
            "/tmp/commits.txt",
        ])
        .expect("the arguments parse");
        let Command::XfailHint {
            title,
            body,
            commits_file,
        } = cli.command
        else {
            panic!("expected xfail-hint");
        };
        assert_eq!(title, "--not-a-flag");
        assert_eq!(body, "- first bullet");
        assert_eq!(
            commits_file,
            Some(std::path::PathBuf::from("/tmp/commits.txt"))
        );

        let Command::XfailHint {
            title,
            body,
            commits_file,
        } = Cli::try_parse_from(["xtask", "xfail-hint"])
            .expect("every argument is optional")
            .command
        else {
            panic!("expected xfail-hint");
        };
        assert_eq!(
            (title.as_str(), body.as_str(), commits_file),
            ("", "", None)
        );
    }
}
