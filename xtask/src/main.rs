// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Repository task runner.
//!
//! Each command's implementation lives in its own module; this file holds only
//! the CLI definition and dispatch. Run via the workspace alias
//! `cargo xtask <command>`. The hook commands that do not need `rocm-core` are
//! defined in `hook_commands.rs` and flattened into this command tree.

mod affected;
mod amd_smi_launch_contract;
mod ascii_output_contract;
mod bump_pins;
mod catalog;
mod coverage;
mod crate_edges;
mod cross_crate_reads;
mod dash_text_edit_contract;
mod demos;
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
mod hook_commands;
mod host_baseline_contract;
mod lychee;
mod manifest;
mod manifest_downloads_contract;
mod module_import_contract;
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
    /// Assert the public keys pinned in the installers (the release keys) and in
    /// `crates/rocm-core/src/model_catalog.rs` (the model recipe index keys) match
    /// the canonical published keys under `docs/keys/`, and that any configured
    /// CI signing key matches the pinned current or next release key. Each slot
    /// must be assigned exactly once (install.sh must also mark it `readonly`),
    /// and a slot whose canonical key is not published yet must be empty.
    VerifyPinnedKeys,
    /// Verify release dist assets before publication: asset names, bundle
    /// contents, `.sha256` sidecars, detached `.sig` signatures (verified, not
    /// just present, when signatures are required) and, optionally, that no stale
    /// publishable file sits in the directory. This is not `release-readiness`,
    /// the nightly summary.
    VerifyDist(verify_dist::Args),
    /// Keep the pinned Lemonade release current: `check` fails when the pinned
    /// release's archives do not resolve or no longer hash to the recorded
    /// digests, and `propose` rewrites the pin, the archive digests and the
    /// Linux host needs to a newer stable upstream release when there is one.
    BumpPins(bump_pins::Args),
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
    // The hook commands that do not need `rocm-core`: the `HookCommand` enum in
    // `xtask/src/hook_commands.rs` lists them.
    #[command(flatten)]
    Hook(hook_commands::HookCommand),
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
        /// A binary to put in the bundle's `bin/`, without `.exe`. Repeat for
        /// several; `rocm` and `rocmd` when none is given. `verify-dist --binary`
        /// checks a bundle for the same list.
        #[arg(long = "binary", value_name = "NAME", default_values = package::DEFAULT_BINARIES)]
        binaries: Vec<String>,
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
        /// The calling workflow's nightly Linux result: the first
        /// non-success of its build job (`needs.nightly.result`), signing job
        /// and staging job.
        #[arg(long)]
        nightly_result: String,
        /// The calling workflow's nightly Windows result: the first
        /// non-success of its build job (`needs.windows-nightly.result`) and
        /// signing job.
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
        Command::BumpPins(args) => bump_pins::run(&args)?,
        Command::Affected { base } => affected::run(base)?,
        command @ Command::PrePushCheck { .. } => run_pre_push_check(command, prepush::run)?,
        Command::CheckCrateEdges => crate_edges::run()?,
        Command::Hook(command) => hook_commands::run(command)?,
        Command::Catalog { check } => catalog::run(check)?,
        Command::EvalFixtures { check } => eval_fixtures::run(check)?,
        Command::Coverage { bless } => coverage::run(bless)?,
        Command::Demos { names, skip_build } => demos::run(&names, skip_build)?,
        Command::RemoteSsh => remote_ssh::run()?,
        Command::Package {
            dist_name,
            output_dir,
            target,
            binaries,
        } => package::run(&dist_name, &output_dir, target.as_deref(), &binaries)?,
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

    /// `HookCommand` is flattened into `Command`, so each command it defines is
    /// also a command of `xtask` itself, and parses as the `Hook` variant.
    #[test]
    fn every_hook_command_parses_as_the_hook_variant() {
        let names = crate::hook_commands::command_names();
        assert!(
            !names.is_empty(),
            "no commands were read from `HookCommand`"
        );
        for name in names {
            let cli = Cli::try_parse_from(["xtask", name.as_str()])
                .unwrap_or_else(|error| panic!("`xtask {name}` does not parse: {error}"));
            assert!(
                matches!(cli.command, Command::Hook(_)),
                "`xtask {name}` must reach the flattened `Hook` variant"
            );
        }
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
    fn bump_pins_takes_a_mode_and_propose_takes_its_outputs() {
        assert!(matches!(
            Cli::try_parse_from(["xtask", "bump-pins", "check"])
                .expect("check parses")
                .command,
            Command::BumpPins(_)
        ));
        assert!(
            Cli::try_parse_from([
                "xtask",
                "bump-pins",
                "propose",
                "--body-out",
                "body.md",
                "--github-output",
                "out",
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["xtask", "bump-pins"]).is_err(),
            "a mode is required"
        );
    }

    /// `package` bundles `rocm` and `rocmd` unless told otherwise, which is what every
    /// caller that predates `--binary` relies on, and takes the list repeated.
    #[test]
    fn package_bundles_rocm_and_rocmd_unless_binaries_are_named() {
        let binaries = |args: &[&str]| {
            let Command::Package { binaries, .. } = Cli::try_parse_from(args)
                .expect("the arguments parse")
                .command
            else {
                panic!("expected package");
            };
            binaries
        };
        assert_eq!(
            binaries(&["xtask", "package", "rocm-cli-pr-linux-amd64"]),
            ["rocm", "rocmd"]
        );
        assert_eq!(
            binaries(&[
                "xtask",
                "package",
                "rocm-dash-v1-linux-amd64",
                "--binary",
                "rocm-dash",
            ]),
            ["rocm-dash"]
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
