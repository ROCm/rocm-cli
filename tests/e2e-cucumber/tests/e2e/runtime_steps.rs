// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `runtime_setup.feature`.

use cucumber::{given, then, when};

use crate::E2eWorld;
use e2e_cucumber::torch_alignment_outcome::{
    EngineTorchRequirement, engine_import_verdict, is_settled,
};

#[given("a machine with no CLI-managed runtimes")]
async fn setup_no_runtimes(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    assert!(
        stdout.contains("installed: none") || stdout.contains("managed_runtimes: 0"),
        "expected no managed runtimes:\n{stdout}"
    );
}

#[given("a machine with a standard ROCm install")]
async fn setup_standard_rocm(_world: &mut E2eWorld) {}

#[given("a machine whose runtimes folder is a link to somewhere else")]
async fn setup_linked_runtimes_folder(world: &mut E2eWorld) {
    world
        .link_runtimes_within_scenario()
        .expect("failed to link the scenario's runtimes folder");
}

/// The folder the scenario's `data/runtimes` link points at, resolved so it can be
/// compared against a path the CLI resolved.
///
/// The verbatim prefix has to come back off. `canonicalize` returns `\\?\C:\…` on
/// Windows and the CLI records a plain path, so comparing the two raw would fail on
/// the prefix rather than on the folder — and only on the Windows lane, long after
/// this was written. The CLI strips it for the same reason (`rocm-core`'s
/// `strip_verbatim_prefix`); this crate cannot reach that helper, and a dependency
/// on `rocm-core` for six lines of string handling is the worse trade.
fn linked_runtimes_target(world: &E2eWorld) -> std::path::PathBuf {
    let real = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("real-runtimes");
    canonical_without_verbatim(&real)
}

/// `path` canonicalized, minus the verbatim `\\?\` prefix Windows adds (see
/// [`linked_runtimes_target`] for why), or `path` itself if it cannot be.
pub(crate) fn canonical_without_verbatim(path: &std::path::Path) -> std::path::PathBuf {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return std::path::PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) => std::path::PathBuf::from(rest),
        None => resolved.clone(),
    }
}

#[when("the user previews an SDK install")]
async fn user_previews_sdk_install(world: &mut E2eWorld) {
    // `--family` because a host with no AMD GPU has no target to detect, and the
    // preview resolves the install folder before it needs one. `--dry-run` keeps
    // this to a plan: no venv, no multi-GiB download.
    let stdout = crate::run_rocm_ok(
        world,
        &["install", "sdk", "--family", "gfx1100", "--dry-run"],
    );
    world.cli_output = Some(stdout);
}

/// The `  target: <path>` line of the install preview.
fn planned_runtime_folder(world: &E2eWorld) -> String {
    let output = world.cli_output.as_deref().expect("no install preview");
    output
        .lines()
        .find_map(|line| line.trim().strip_prefix("target: "))
        .unwrap_or_else(|| panic!("no planned runtime folder in the preview:\n{output}"))
        .trim()
        .to_owned()
}

#[then("the planned runtime folder is inside the folder the link points at")]
async fn assert_planned_folder_is_the_real_one(world: &mut E2eWorld) {
    let planned = planned_runtime_folder(world);
    let real = linked_runtimes_target(world);
    assert!(
        std::path::Path::new(&planned).starts_with(&real),
        "the install would record {planned}, which is not inside {}",
        real.display()
    );
}

#[then("the planned runtime folder is not expressed through the link")]
async fn assert_planned_folder_avoids_the_link(world: &mut E2eWorld) {
    // The failure this pins: a folder named through the link reads as valid until
    // the link goes, and takes the environment's console-script shebangs with it.
    let planned = planned_runtime_folder(world);
    let link = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("data")
        .join("runtimes");
    assert!(
        !std::path::Path::new(&planned).starts_with(&link),
        "the install would record {planned}, which names the link at {} rather than \
         the folder it points at",
        link.display()
    );
}

#[given("a managed runtime is active")]
async fn setup_active_runtime(world: &mut E2eWorld) {
    // On a no-GPU host this is a no-op: a managed TheRock SDK runtime can only be
    // installed where there's a GPU family to select wheels for (see
    // `runtime-install-active`, @requires-gpu). The only scenarios that reach this
    // step without `@requires-gpu` are the mock-lane chat scenarios, whose serve
    // is backed by MockServer and needs no runtime at all — so skip the install
    // rather than attempt a multi-GiB SDK pull that can't succeed here.
    if !e2e_cucumber::capability::host_capability().has_amd_gpu {
        return;
    }
    // This branches on the GPU, not on `backs_background_model_with_mock`, on
    // purpose: where the mock backs the model only because the engine is not
    // applicable (`engine_not_applicable`), the host has a GPU and the shared
    // tree already holds a runtime. That field is read from the marker
    // `ensure_default_engine` (xtask/src/e2e_prewarm.rs) leaves in
    // `E2E_SHARED_RUNTIMES_DIR`, and the pre-warm reaches it with the runtime
    // installed or reused, so the `install sdk` branch below is not taken.
    // This precondition only needs *a* runtime present — it does not assert a
    // clean slate — so opt into the shared runtimes tree: the first scenario to
    // hit an empty shared tree installs once, and every later scenario finds the
    // runtime already there instead of re-installing a multi-GiB TheRock SDK
    // (the per-scenario install count is what blew the GPU time cap). No-op unless
    // E2E_SHARED_RUNTIMES_DIR is set (CI on a persistent runner).
    world.use_shared_runtimes();
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    if stdout.contains("installed: none") {
        crate::run_rocm_ok(world, &["install", "sdk", "--yes"]);
    } else {
        activate_shared_runtime_if_unset(world, &stdout);
    }
    // Name the runtime rather than leaving the CLI to infer it: the shared tree
    // grows a second runtime whenever the channel index publishes one, and the
    // CLI refuses to auto-select from more than one (see
    // `E2eWorld::activate_shared_runtime`). Without this the step still passes —
    // a runtime IS present — and the serve that follows fails instead.
    world.activate_shared_runtime();
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    assert!(
        !stdout.contains("active_runtime_key: <unset>"),
        "no managed runtime is active:\n{stdout}"
    );
}

#[given("a managed runtime with an inference engine already installed")]
async fn setup_runtime_with_engine(world: &mut E2eWorld) {
    // Share the runtimes tree for the same reason `a managed runtime is active` does:
    // the first scenario to find it empty pays for the multi-GiB SDK pull, the rest
    // reuse it. `install sdk` auto-installs the family's preferred engine, so one
    // install satisfies both halves of this precondition.
    world.use_shared_runtimes();
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    if stdout.contains("installed: none") {
        // `--yes` for the same reason the sibling `a managed runtime is active`
        // passes it: the harness spawns `rocm` with null stdin, so anything the
        // consent gate does not read as an install with no active default
        // refuses rather than prompts. `installed: none` no longer implies that
        // on its own — the gate now keys on the config's active default, and a
        // shared tree can carry one from a scenario that ran earlier — so the
        // flag is load-bearing here, not just defensive.
        crate::run_rocm_ok(world, &["install", "sdk", "--yes"]);
    } else {
        activate_shared_runtime_if_unset(world, &stdout);
    }
    // Same reason as `a managed runtime is active`: pin the runtime explicitly,
    // or the serve that follows refuses to pick one. Not for `assert_engine_ready`
    // below — `engines list` scans every registered manifest and never consults
    // the active key, which is exactly why it cannot stand in for this call.
    world.activate_shared_runtime();
    assert_engine_ready(world);
}

/// Point this scenario at the runtime a pre-warmed shared tree pins when
/// nothing is active yet.
///
/// The pre-warm activates what it installs, but the marker lives in the shared
/// tree while `active_runtime_key` is read per scenario, and a repaired tree
/// holds a superseded runtime beside its replacement. Left unset, the CLI
/// refuses to auto-select from more than one runtime and every serve behind this
/// precondition fails for a reason that names none of this.
///
/// Which runtime is `runtime_key_when_unset`'s call: the one the tree's
/// `active.json` marker pins while the registry still holds it, and only when the
/// tree names none, the newest canonical wheel runtime in `rocm runtimes list`.
/// The marker comes first because `rocm runtimes activate` rewrites the shared
/// `active.json` (for a symlinked scenario that marker is the shared one, see the
/// doc of `E2eWorld::activate_shared_runtime`), so activating the newest installed
/// runtime would move a release `n-2` leg pinned to 7.14.1 onto a newer SDK for
/// every scenario after it (rocm-cli#1131).
fn activate_shared_runtime_if_unset(world: &mut E2eWorld, runtimes: &str) {
    if !runtimes.contains("active_runtime_key: <unset>") {
        return;
    }
    let shared = crate::shared_runtimes_dir();
    let runtime_key =
        e2e_cucumber::shared_runtime::runtime_key_when_unset(shared.as_deref(), runtimes)
            .unwrap_or_else(|| {
                panic!("shared runtime tree has no canonical wheel runtime:\n{runtimes}")
            });
    // Not `run_rocm_ok`: the CLI's line for a runtime it will not activate (its
    // interpreter "missing") does not say what state the runtimes folder was in.
    // The report adds that, and a `runtimes list` taken after the failure.
    let args = ["runtimes", "activate", runtime_key.as_str()];
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert!(
        rc == 0,
        "{}",
        world.activation_failure_report(&runtime_key, rc, &stdout, &stderr)
    );
}

/// Record the torch-alignment opt-out for this scenario's next `rocm` command.
///
/// A behavioural precondition rather than a mechanism the feature file has to
/// name: the When step stays a plain "the user installs the SDK" and consumes
/// this on the way through. The CLI reads presence rather than value, so the
/// value is arbitrary.
#[given("the user has opted out of realigning torch")]
async fn setup_torch_alignment_opt_out(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_TORCH_ALIGNMENT", "1".into()));
}

#[when("the user installs the SDK")]
async fn user_installs_sdk(world: &mut E2eWorld) {
    // Through `run_rocm_with_scenario_env` rather than `run_rocm_ok` so a Given
    // can attach a behavioural fixture to this invocation — the torch-alignment
    // opt-out is one — without the Gherkin naming an environment variable. The
    // exit code is still asserted here, with the same diagnostic bundle
    // `run_rocm_ok` prints: an install that failed leaves every Then behind it
    // reading output that was never produced. `--yes` keeps the install
    // non-interactive-safe: the e2e harness runs with null stdin, so the consent
    // prompt would otherwise refuse rather than proceed.
    let args = ["install", "sdk", "--yes"];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    assert!(
        rc == 0,
        "{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    world.cli_output = Some(stdout);
}

#[when("the user reinstalls the SDK without confirming")]
async fn user_reinstalls_sdk_without_yes(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["install", "sdk"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user reinstalls the SDK with --yes")]
async fn user_reinstalls_sdk_with_yes(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["install", "sdk", "--yes"]);
    world.cli_output = Some(stdout);
}

#[when("the user reinstalls the SDK with --yes and asks for its details")]
async fn user_reinstalls_sdk_with_yes_and_details(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["install", "sdk", "--yes", "--verbose"]);
    world.cli_output = Some(stdout);
}

/// The line a finished install ends with, split into the version and the target
/// it names, and the line after it, which names the next step.
///
/// The claim is checked against the runtime the install registered: the version
/// and target it names are the ones `rocm runtimes list` shows for the runtime
/// that is active. A summary that only had the right shape would pass a runtime
/// that was never activated.
#[then("the install ends by naming what was installed as the active runtime and what to run next")]
async fn assert_install_ends_with_the_summary(world: &mut E2eWorld) {
    let output = world.cli_output.clone().expect("no install output");
    let lines: Vec<&str> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let [.., installed, next] = lines.as_slice() else {
        panic!("the install printed too little to end with a summary:\n{output}");
    };
    let named = installed
        .strip_prefix("Installed ROCm SDK ")
        .and_then(|rest| rest.strip_suffix(" (now the active runtime)."))
        .unwrap_or_else(|| panic!("the install does not end with its summary:\n{output}"));
    let (version, target) = named
        .rsplit_once(" for ")
        .unwrap_or_else(|| panic!("the summary names no target: `{installed}`"));
    assert!(
        next.starts_with("  next step: run `rocm help`"),
        "the install's last line is not the next step:\n{output}"
    );

    let key = active_runtime_key(world)
        .unwrap_or_else(|| panic!("the install said it is active, but none is:\n{output}"));
    let (runtimes, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    let row = runtimes
        .lines()
        .find(|line| line.contains(&format!("{key} runtime_id=")))
        .unwrap_or_else(|| panic!("`runtimes list` has no row for {key}:\n{runtimes}"));
    assert!(
        row.contains(&format!("version={version} ")) && row.contains(&format!("family={target} ")),
        "the summary names `{version}` for `{target}`, which is not what is active:\n{row}"
    );
}

/// What a default install leaves out: the plan and the folders it wrote. These
/// are the lines the install prints, and a default install keeps only its summary
/// and any notice about what it did to the machine.
#[then("the install output leaves out the package plan")]
async fn assert_install_output_leaves_out_the_plan(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    // The plan block opens with this line, so a plan line that is none of the
    // fields below still shows up as the block itself.
    assert!(
        !output.lines().any(|line| line.trim() == "sdk install"),
        "a default install printed the plan block:\n{output}"
    );
    for detail in [
        "canonical_source:",
        "target_family:",
        "device_target:",
        "index_url:",
        "runtime_key:",
        "python_launcher:",
        "python_wheel_tag:",
        "package_specs:",
        "package_policy:",
        "python_executable:",
        "site_packages:",
        "manifest:",
    ] {
        assert!(
            !output.contains(detail),
            "a default install printed `{detail}`:\n{output}"
        );
    }
}

#[then("the install output carries the package plan and the folders it wrote")]
async fn assert_install_output_carries_the_plan(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    for detail in ["package_specs:", "python_executable:", "manifest:"] {
        assert!(
            output.contains(detail),
            "`--verbose` left out `{detail}`:\n{output}"
        );
    }
}

/// TheRock GPU targets this step may ask for, in preference order, each paired
/// with the package family it resolves to. The install reads the newest layout,
/// which picks its device payload by exact arch and refuses a grouped family
/// name, so the request names the arch; the family is what the active runtime's
/// `family=` column is compared against. Real published names, not placeholders:
/// an unknown family is rejected during
/// resolution, which would exit non-zero for a reason that has nothing to do
/// with the consent gate and would still satisfy "the reinstall is refused".
/// Each is published as a `therock-dist-linux-<family>-<version>.tar.gz` in the
/// newest layout's release tarball catalog, for the same reason: an artifact the
/// catalog does not carry fails resolution short of the gate.
const OTHER_FAMILY_CANDIDATES: &[(&str, &str)] = &[
    ("gfx1100", "gfx110X-all"),
    ("gfx1200", "gfx120X-all"),
    ("gfx942", "gfx94X-dcgpu"),
];

#[when("the user installs a different GPU family without confirming")]
async fn user_installs_other_family_without_yes(world: &mut E2eWorld) {
    // Pick a family the active runtime is not, rather than hard-coding one:
    // this lane's GPU decides what the `Given` installed, and naming that same
    // family would silently collapse this scenario into Scenario runtime-11.
    // Matching is against the whole `runtimes list` text, which prints a
    // case-preserving `family=` column — the runtime key alone would not do,
    // since it is lowercase-slugified and would never match `gfx110X-all`.
    let (runtimes, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    let (arch, _) = OTHER_FAMILY_CANDIDATES
        .iter()
        .find(|(_, family)| !runtimes.contains(*family))
        .copied()
        .unwrap_or_else(|| {
            panic!("no candidate family differs from the installed runtimes:\n{runtimes}")
        });
    // `--format tarball`, because the wheel path cannot reach the consent gate
    // with another family's name on a host that has a GPU. The wheel install
    // composes its device payload from the target this host reports, and it
    // validates that target against the resolved family *before* the gate
    // (deliberately: an install that cannot work has to say so rather than first
    // demand a consent flag for it). So `--family gfx110X-all` on a gfx942 host
    // stops at "detected GPU target `gfx942` belongs to family `gfx94X-dcgpu`"
    // and never reaches the displacement this scenario is about. The tarball
    // path resolves the archive for the family it was given and consults no
    // host target at all, so it reaches the same gate — the one call to
    // `active_default_runtime_relation` shared by both formats — with a family
    // the host has genuinely never held. The refusal still costs only the
    // catalog listing: it bails before the multi-GiB archive is fetched.
    let args = ["install", "sdk", "--format", "tarball", "--family", arch];
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user installs the SDK again")]
async fn user_reinstalls_sdk(world: &mut E2eWorld) {
    user_installs_sdk(world).await;
}

#[then("the runtime can still use the GPU")]
async fn assert_runtime_can_still_use_the_gpu(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    // The functional signal rather than a diagnostic string: the device check asks
    // the runtime's own torch how many devices it can open. A runtime left holding
    // a torch that one of the two installers cannot use reports none, and that is
    // the failure this scenario exists to catch.
    assert!(
        output.contains("device_check: usable"),
        "the reinstall left a runtime that cannot open a GPU:\n{output}"
    );
    // A genuine unmet requirement must still fail the scenario. Torch itself is
    // expected to diverge from the engine's exact pin once it is settled on the
    // SDK's build of the same release, and that is reported as a divergence.
    assert!(
        !output.contains("dependency_check: violated"),
        "the reinstall left a genuine requirement unmet:\n{output}"
    );
}

/// The verdict on the `  torch_alignment: <verdict>` line, without the value some
/// verdicts carry after it.
///
/// One line carries the whole outcome, and everything that can settle this
/// question prints through it — the alignment itself, and the retention that
/// stands in for it when a torch has already run a GPU kernel with this SDK — so
/// reading the verdict is what tells the settled states apart from each other and
/// from a skip.
fn torch_alignment_verdict(output: &str) -> &str {
    torch_alignment_lines(output)[0]
        .split_whitespace()
        .next()
        .unwrap_or_default()
}

/// The text after `torch_alignment: ` for every block in the output, reason
/// included. Never empty: an install that printed none never settled the runtime.
fn torch_alignment_lines(output: &str) -> Vec<&str> {
    let lines: Vec<&str> = output
        .lines()
        .filter_map(|line| line.trim().strip_prefix("torch_alignment: "))
        .collect();
    assert!(
        !lines.is_empty(),
        "no torch alignment block, so the runtime was never settled:\n{output}"
    );
    lines
}

/// The vLLM requirement the verdicts are judged against, asked of the runtime only
/// when a `not_applicable` line makes it matter. Every other verdict is decided by
/// its own text, so a probe that cannot run is never reported as an alignment result.
fn engine_requirement_for(lines: &[&str], world: &E2eWorld) -> EngineTorchRequirement {
    if lines.iter().any(|line| line.starts_with("not_applicable")) {
        engine_torch_requirement(world)
    } else {
        EngineTorchRequirement::Declared
    }
}

/// What the active runtime's interpreter printed for `args`.
///
/// The interpreter is the one the active runtime's manifest records, not the one an
/// install's output names: the output names it only under `--verbose`, and a
/// scenario about what an install left behind must not depend on how much that
/// install printed. It runs under the probe deadline (`E2E_PROBE_TIMEOUT_SECS`, 2
/// minutes by default) through `interpreter_output`, so a hung interpreter fails the
/// step with a named reason instead of stalling every later scenario on the GPU
/// lane, which runs one at a time. A probe that prints nothing is an error, so one
/// that only imports prints a marker. The steps that read the one fresh manifest
/// directly use `runtime_python_output`.
fn active_runtime_python_output(
    world: &E2eWorld,
    args: &[&str],
) -> Result<String, e2e_cucumber::capability::ProbeError> {
    let key = active_runtime_key(world).expect("no runtime is active after the install");
    let runtimes_dir = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated state root")
        .path()
        .join("data/runtimes");
    let python = e2e_cucumber::shared_runtime::recorded_interpreter(&runtimes_dir, &key)
        .unwrap_or_else(|why| panic!("the manifest of runtime {key} is {why}"))
        .unwrap_or_else(|| panic!("runtime {key} records no python_executable"));
    e2e_cucumber::installed_sdk::interpreter_output(&python.to_string_lossy(), args)
}

/// Whether the vLLM installed in the active runtime requires torch in its own
/// package metadata.
///
/// Asked of the runtime's interpreter rather than read from the CLI's output, so
/// the answer does not depend on the thing being judged. The ROCm 10.x vLLM wheel
/// declares no torch and the engine install pins and realigns the torch trio
/// itself, which is the case where this is `Absent` and `not_applicable` is the
/// right verdict.
fn engine_torch_requirement(world: &E2eWorld) -> EngineTorchRequirement {
    let requirement = active_runtime_python_output(
        world,
        &[
            "-c",
            "import importlib.metadata as m, re\n\
             names = [re.match(r'[A-Za-z0-9._-]+', r.split(';')[0].strip()) for r in (m.requires('vllm') or [])]\n\
             print(any(n and n.group(0).lower().replace('_', '-') == 'torch' for n in names))",
        ],
    )
    .unwrap_or_else(|error| panic!("asking the runtime for vllm's requirements failed: {error}"));
    if requirement.trim() == "True" {
        EngineTorchRequirement::Declared
    } else {
        EngineTorchRequirement::Absent
    }
}

/// The runtime's interpreter can import torch, torchvision, vLLM and its compiled
/// extensions together.
///
/// Asked only where a `not_applicable` verdict means the alignment compared no pin,
/// so nothing else vouches that the pair torch and torchvision came to rest on can
/// register its operators. `vllm._C` and `vllm._rocm_C` are imported on their own
/// because `import vllm` loads those compiled extensions lazily: a vLLM built
/// against a different torch imports fine and only fails here, on an undefined
/// torch symbol. The CLI installs only ROCm builds, so both are always present.
/// The verdict itself is `engine_import_verdict`.
fn assert_engine_stack_imports(world: &E2eWorld, output: &str) {
    let imported = active_runtime_python_output(
        world,
        &[
            "-c",
            "import torch, torchvision, vllm, vllm._C, vllm._rocm_C; print('imported')",
        ],
    );
    if let Err(cause) = engine_import_verdict(&imported) {
        panic!("the reinstalled runtime cannot import the stack vLLM needs ({cause}):\n{output}");
    }
}

/// The alignment ran, and settled.
///
/// Separate from the device check above because the two can disagree: a runtime
/// whose torch was never touched at all can still open a device, so that check
/// passes whether or not the alignment fired. The `torch_alignment:` block is the
/// only evidence that `settle_engine_install` reached this engine, and the gate in
/// front of it is the part most likely to be widened or narrowed by a later change.
#[then("the torch alignment settled rather than being skipped")]
async fn assert_torch_alignment_settled(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    // Every block, not only the first: a second one that failed would otherwise
    // pass behind a first that settled. `disabled` is unsettled here because it
    // belongs only to the scenario that asked for the opt-out, and seeing it
    // anywhere else means the opt-out was applied to a user who never set it.
    // `not_applicable` is unsettled too, except over an engine that declares no
    // torch requirement.
    let lines = torch_alignment_lines(output);
    let engine = engine_requirement_for(&lines, world);
    for line in &lines {
        assert!(
            is_settled(line, engine),
            "torch alignment reached no settled outcome (`{line}`):\n{output}"
        );
    }
    if lines.iter().any(|line| line.starts_with("not_applicable")) {
        assert_engine_stack_imports(world, output);
    }
    // Asserted on the verdict, not on the divergence lines. Requiring
    // `expected_divergence` whenever `divergence:` appears cannot fail: one render
    // arm emits both, the verdict first. The property worth protecting is the other
    // one — that a torch this tool put here on purpose is never called a defect —
    // and `violated` is the only rendering that would say so. Unconditional because
    // it stays true if a future engine pin and SDK build happen to agree: then there
    // is no divergence to classify, and still no violation to report.
    assert!(
        !output.contains("dependency_check: violated"),
        "the dependency check called a settled runtime a violation:\n{output}"
    );
}

/// The opt-out was honoured, and said so in its own words.
///
/// `realigned` is the one verdict that proves it was ignored, and it is rejected
/// unconditionally — that is this step's falsifiable half. `disabled` cannot be
/// demanded unconditionally alongside it: the CLI only has a rewrite to skip when
/// the runtime's torch is neither of the two builds it settles on, and whether
/// this reinstall leaves such a torch depends on whether the SDK's own torch
/// release is the release the engine pins — a property of the channel index on
/// the day, not of anything the scenario controls. Every other accepted verdict
/// is one where torch was kept as it was, which is what the user asked for.
///
/// `not_applicable` is accepted only over an engine that declares no torch
/// requirement (the ROCm 10.x discover install, where the CLI pins torch itself):
/// there is no alignment to skip, so `disabled` cannot be printed. Any other
/// `not_applicable` is the generic bucket for "nothing to decide", and folding the
/// opt-out into it leaves the user who set the variable unable to tell whether it
/// took effect. In the accepted case the output has to name the variable, which
/// the `torch_kept:` line the next step requires does, so the reader is still told
/// it was honoured. On this route the alignment returns `not_applicable` before it
/// reads the opt-out, so the verdict is the same with or without the variable set
/// and this step does not exercise that gate: the `realigned` rejection above rules
/// out the one failure that matters, and the next step proves the torch was kept.
#[then("the torch alignment reports the opt-out instead of rewriting torch")]
async fn assert_torch_alignment_opted_out(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    let verdict = torch_alignment_verdict(output);
    assert!(
        verdict != "realigned",
        "torch was realigned even though the user opted out:\n{output}"
    );
    // Every settled state except the rewrite, plus the skip the opt-out produces.
    let lines = torch_alignment_lines(output);
    let line = lines[0];
    let kept_torch =
        verdict == "disabled" || is_settled(line, engine_requirement_for(&lines, world));
    assert!(
        kept_torch,
        "the opt-out left torch in a state this tool does not produce (`{line}`):\n{output}"
    );
    if verdict == "disabled" || verdict == "not_applicable" {
        assert!(
            output.contains("ROCM_CLI_DISABLE_TORCH_ALIGNMENT"),
            "the skipped alignment does not name the variable that skipped it:\n{output}"
        );
    }
}

/// The SDK install did not write over the torch the runtime held.
///
/// Two things have to agree, because either alone can be satisfied without the
/// other. The install says what it kept (`torch_kept:`, naming the torch version
/// it found before running `uv`), and the runtime's own interpreter, asked after
/// the install, reports that same version. The message by itself would certify the
/// string, and the version by itself would pass on a runtime whose torch was
/// rewritten to the same build.
#[then("the SDK install leaves the torch the runtime held as it was")]
async fn assert_sdk_install_kept_torch(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    let kept_line = output
        .lines()
        .find(|line| line.trim_start().starts_with("torch_kept: "))
        .unwrap_or_else(|| {
            panic!("the install did not say it kept the runtime's torch:\n{output}")
        });
    let Some((_, after_torch)) = kept_line.split_once(" already holds torch ") else {
        panic!("`torch_kept:` names no torch version: {kept_line}");
    };
    let kept_version = after_torch
        .split([',', ';'])
        .next()
        .unwrap_or_default()
        .trim();
    assert!(
        !kept_version.is_empty(),
        "`torch_kept:` names no torch version: {kept_line}"
    );
    let installed_version = active_runtime_python_output(
        world,
        &[
            "-c",
            "import importlib.metadata as m; print(m.version('torch'))",
        ],
    )
    .unwrap_or_else(|error| panic!("asking the runtime for its torch failed: {error}"))
    .trim()
    .to_owned();
    assert_eq!(
        installed_version, kept_version,
        "the SDK install replaced the torch it said it kept:\n{output}"
    );
}

/// The kept torch is not sold to the user as a runtime to repair.
///
/// Two surfaces print a repair for the same divergence and both have to be quiet
/// about this one: the CLI's own remedy line under a violated dependency check,
/// and the engine's built-in repair, which reports through the install's
/// `warning:` lines. A user who deliberately kept their torch and is then told to
/// reinstall the engine has been handed an instruction that undoes what they
/// asked for.
///
/// The classification underneath is asserted as well rather than only its two
/// symptoms, because a remedy could be dropped from the renderer while the
/// divergence is still recorded as a defect — which is what every other reader of
/// that verdict, including `engines list`, would act on.
#[then("the install does not offer to reinstall the engine over the kept torch")]
async fn assert_no_reinstall_remedy(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    assert!(
        !output.contains("action: rocm engines install vllm --reinstall"),
        "the CLI told the user to reinstall vLLM over the torch they kept:\n{output}"
    );
    assert!(
        !output.contains("vLLM was reinstalled"),
        "the engine's built-in repair replaced the torch the user kept:\n{output}"
    );
    assert!(
        !output.contains("dependency_check: violated"),
        "the torch the user kept was reported as an unmet requirement:\n{output}"
    );
}

/// Opting out of the correction did not opt out of the diagnosis.
///
/// The install exited 0 — the When asserts that — and on a host with a GPU that
/// is only allowed for a runtime that can use it: a runtime that opens no device,
/// or opens one it cannot run a kernel on, fails the install. So the presence of
/// the block and the absence of both bad verdicts together say the health check
/// still ran and still had teeth, without pinning a device count this scenario
/// does not own.
#[then("the runtime's device health is still reported")]
async fn assert_device_health_reported(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    assert!(
        output.contains("device_check:"),
        "the opt-out suppressed the device check as well as the rewrite:\n{output}"
    );
    for unusable in ["device_check: no_devices", "device_check: kernel_failed"] {
        assert!(
            !output.contains(unusable),
            "the install reported `{unusable}` and exited 0 anyway:\n{output}"
        );
    }
}

/// Record the Lemonade backend-alignment opt-out for this scenario's next
/// `rocm` command. Mirrors `setup_torch_alignment_opt_out` above.
#[given("the user has opted out of realigning Lemonade's backend")]
async fn setup_lemonade_backend_alignment_opt_out(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT", "1".into()));
}

/// `--reinstall` re-extracts the packaged embeddable, which resets
/// `backend_versions.json` to its pinned defaults -- so this fires the
/// alignment's Tier 1/Tier 2/revert state machine deterministically every time,
/// even against a shared runtime tree where an earlier scenario already left
/// Lemonade's backend aligned (in which case a plain, non-forcing install would
/// find nothing left to do and print no alignment line at all).
///
/// Goes through `run_rocm_with_scenario_env` (not `run_rocm_ok`) so a Given can
/// attach the alignment opt-out to this invocation, and keeps stderr so a Then
/// can read the opt-out's own explanation of why it skipped.
#[when("the user reinstalls the lemonade engine")]
async fn user_reinstalls_lemonade_engine(world: &mut E2eWorld) {
    let args = ["engines", "install", "lemonade", "--reinstall"];
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &args);
    assert!(
        rc == 0,
        "{}",
        e2e_cucumber::cli_failure_report(&args, rc, &stdout, &stderr)
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
}

/// The pin Lemonade installed against ends up equal to the active SDK, by
/// whichever route this host takes:
///
/// - the active SDK differs from Lemonade's packaged `therock.version`, and the
///   install aligns the pin to it and says so ("Aligned Lemonade's ROCm llama.cpp
///   backend ..."), as on an SDK older than the pin (ROCm 7.14 against
///   Lemonade 2026.47.1's 10.1.0, whose pinned llama.cpp build also ships a 7.14
///   archive);
/// - the active SDK already is the packaged pin (a ROCm 10.1 SDK), so there is
///   nothing to align: no alignment line, no alignment attempt, and the ROCm
///   backend installs as packaged.
///
/// Either way the pin in the installed `backend_versions.json` is read back and
/// compared with the active runtime's own version from `rocm runtimes list`, and
/// the selected backend must be `rocm`: a failed alignment reverts the pin to the
/// packaged value and fails the comparison, and a message without the matching
/// pin fails it too. The unit tests drive the Tier 1/Tier 2/revert state machine
/// against injected steps; this is the only check that `rocm engines install
/// lemonade` reaches a ROCm backend paired with the SDK on real hardware.
#[then("Lemonade's ROCm backend is paired with the active SDK")]
async fn assert_lemonade_backend_paired_with_active_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        output
            .contains("Selected the best supported llama.cpp backend for this GPU: llamacpp:rocm"),
        "expected Lemonade's ROCm llama.cpp backend to be selected:\n{output}"
    );
    let pinned_version = installed_therock_pin(output);
    let active_version = active_runtime_version(world);
    if !is_plain_release_version(&active_version) {
        // A dated (nightly) SDK is left alone by design: no alignment is
        // attempted and the packaged pin stays.
        assert_eq!(
            pinned_version,
            packaged_therock_pin(output),
            "a nightly SDK ({active_version}) must leave Lemonade's packaged pin in place"
        );
        assert!(
            !output.contains("Aligned Lemonade's ROCm")
                && !stderr.contains("Aligned Lemonade's ROCm"),
            "a nightly SDK ({active_version}) was aligned to:\nstdout:\n{output}\nstderr:\n{stderr}"
        );
        return;
    }
    assert_eq!(
        pinned_version, active_version,
        "the installed backend_versions.json does not pin the active ROCm SDK:\nstdout:\n{output}\nstderr:\n{stderr}"
    );
    let packaged_version = packaged_therock_pin(output);
    let reported_aligned = output
        .contains("Aligned Lemonade's ROCm llama.cpp backend to match the installed ROCm SDK");
    if pinned_version == packaged_version {
        // The active SDK is the packaged pin (ROCm 10.1 against Lemonade
        // 2026.47.1), so the comparison above holds whatever the CLI did. The
        // llama.cpp tag paired with that pin is a second signal: an alignment
        // that rewrote the pin would also have moved it.
        assert_eq!(
            installed_backend_pin(output, "llamacpp", "rocm-stable"),
            packaged_backend_pin(output, "llamacpp", "rocm-stable"),
            "the active SDK is the packaged pin, yet the llama.cpp ROCm tag was rewritten:\nstdout:\n{output}\nstderr:\n{stderr}"
        );
        // No alignment is attempted at all then, so none may be reported or
        // logged.
        assert!(
            !reported_aligned
                && !stderr.contains("Aligned Lemonade's ROCm backend to")
                && !stderr.contains("could not align Lemonade's ROCm backend to"),
            "the active SDK is the packaged pin, yet an alignment ran:\nstdout:\n{output}\nstderr:\n{stderr}"
        );
    } else {
        // The pin moved from the packaged {packaged_version} to the active SDK,
        // so an alignment ran, and the install must say so: a CLI that aligns
        // silently fails here.
        assert!(
            reported_aligned,
            "the pin moved from the packaged {packaged_version} to {pinned_version}, but the \
             install did not report the alignment:\nstdout:\n{output}\nstderr:\n{stderr}"
        );
    }
}

/// Whether `version` is a plain `major.minor.patch` release, the only kind
/// Lemonade's backend alignment matches against (a nightly such as
/// `7.14.0a20260601` is left alone).
fn is_plain_release_version(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
}

/// `therock.version` in the `resources/backend_versions.json` of the runtime
/// tree the install reports (`env_path:`).
fn installed_therock_pin(output: &str) -> String {
    installed_backend_pin(output, "therock", "version")
        .unwrap_or_else(|| panic!("no therock.version in the installed backend_versions.json"))
}

/// `<section>.<key>` in the installed `resources/backend_versions.json`, e.g.
/// `llamacpp.rocm-stable`, the llama.cpp tag that goes with the ROCm pin.
fn installed_backend_pin(output: &str, section: &str, key: &str) -> Option<String> {
    let env_path = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("env_path: "))
        .unwrap_or_else(|| panic!("no env_path in install output:\n{output}"));
    let backend_versions_path =
        std::path::Path::new(env_path).join("resources/backend_versions.json");
    let contents = std::fs::read_to_string(&backend_versions_path).unwrap_or_else(|error| {
        panic!(
            "failed to read {}: {error}",
            backend_versions_path.display()
        )
    });
    let parsed: serde_json::Value = serde_json::from_str(&contents).unwrap_or_else(|error| {
        panic!(
            "failed to parse {}: {error}",
            backend_versions_path.display()
        )
    });
    parsed[section][key].as_str().map(str::to_owned)
}

/// The Lemonade install `rocm serve` consults before it serves a GGUF directly:
/// the selected backend and where its `llama-server` lives.
pub(crate) struct SelectedLemonadeBackend {
    manifest: serde_json::Value,
    backend: String,
    runtime_dir: std::path::PathBuf,
}

impl SelectedLemonadeBackend {
    /// Read the manifest the install wrote: the runtime directory and backend are
    /// what the engine's own lookup (`<runtime_dir>/bin/llamacpp/<backend>/`) uses.
    pub(crate) fn read(world: &E2eWorld) -> Self {
        let root = world
            .isolated_root
            .as_ref()
            .expect("scenario has no isolated state root")
            .path();
        let manifest_path = root.join("data/engines/lemonade/manifests/runtime.json");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap_or_else(|error| {
                panic!("failed to read {}: {error}", manifest_path.display())
            }))
            .unwrap_or_else(|error| panic!("failed to parse {}: {error}", manifest_path.display()));
        let field = |name: &str| {
            manifest[name]
                .as_str()
                .unwrap_or_else(|| panic!("no `{name}` in {}: {manifest}", manifest_path.display()))
                .to_owned()
        };
        let (recipe, backend, runtime_dir) = (
            field("backend_recipe"),
            field("backend_name"),
            std::path::PathBuf::from(field("runtime_dir")),
        );
        assert_eq!(
            recipe, "llamacpp",
            "the selected recipe is not llama.cpp, so direct serving has no llama-server to find: {manifest}"
        );
        Self {
            manifest,
            backend,
            runtime_dir,
        }
    }

    /// The backend Lemonade selected (`rocm` or `vulkan`), as the manifest records it.
    pub(crate) fn backend(&self) -> &str {
        &self.backend
    }

    /// The selected backend's `llama-server`, or the directories searched.
    fn server(&self) -> Result<std::path::PathBuf, String> {
        let lookup =
            e2e_cucumber::lemonade_backend::find_llama_server(&self.runtime_dir, &self.backend)
                .unwrap_or_else(|reason| panic!("{reason}: {}", self.manifest));
        lookup.found.ok_or_else(|| {
            format!(
                "no llama-server exists for the selected backend `{}` under {}. Searched (flat, or one build-numbered level down):{}",
                self.backend,
                self.runtime_dir.display(),
                lookup
                    .searched
                    .iter()
                    .fold(String::new(), |mut listing, dir| {
                        use std::fmt::Write as _;
                        let _ = write!(listing, "\n  {}", dir.display());
                        listing
                    })
            )
        })
    }
}

/// A precondition for the reinstall advice: `rocm serve` tells a user whose
/// selected backend has no `llama-server` to run
/// `rocm engines install lemonade --reinstall`. That advice only holds if the
/// command brings the file back, so the scenario first installs Lemonade (the
/// plain install, so the later `--reinstall` is what has to repair it).
#[given("the lemonade engine is installed")]
async fn setup_lemonade_engine_installed(world: &mut E2eWorld) {
    crate::run_rocm_ok(world, &["engines", "install", "lemonade"]);
}

/// Damage the install the way the advice is for: delete the selected backend's
/// `llama-server`. Asserts it was there first and is gone after, so the Then that
/// follows a reinstall can only pass if the reinstall restored it.
#[given("the selected Lemonade backend's llama-server binary has been deleted")]
async fn delete_lemonade_backend_server(world: &mut E2eWorld) {
    let selected = SelectedLemonadeBackend::read(world);
    let binary = selected
        .server()
        .unwrap_or_else(|reason| panic!("nothing to delete after the install: {reason}"));
    std::fs::remove_file(&binary)
        .unwrap_or_else(|error| panic!("failed to delete {}: {error}", binary.display()));
    assert!(
        selected.server().is_err(),
        "a llama-server still exists for `{}` after deleting {}",
        selected.backend,
        binary.display()
    );
}

/// Checks the file the direct serve route looks for exists. In runtime-16 it runs
/// after the file was deleted, so it is the reinstall that put it back; the
/// lookup is [`e2e_cucumber::lemonade_backend::find_llama_server`].
#[then("the selected Lemonade backend's llama-server binary is installed")]
async fn assert_lemonade_backend_server_installed(world: &mut E2eWorld) {
    let selected = SelectedLemonadeBackend::read(world);
    if let Err(searched) = selected.server() {
        panic!("after the reinstall, {searched}");
    }
}

/// The CLI names the variable whenever it is set, so a user can tell it was
/// read -- this alone does not prove alignment was actually skipped.
///
/// The announcement now fires unconditionally as the first thing
/// `prepare_llamacpp_backend_for_active_rocm` does when the variable is set,
/// before any of the not-Linux/no-SDK-version/unreadable-pin/pin-matches
/// skips run, so it can no longer distinguish "the opt-out was honoured"
/// from "the variable was set and alignment ran anyway". That guarantee is
/// proven elsewhere: the crate's own unit tests --
/// `prepare_disabled_early_return_skips_every_lookup_and_installs_unforced`
/// gates the real production early return on every per-PR and merge-queue
/// lane, and `align_honors_the_disabled_flag_without_touching_the_pin_or_the_injected_steps`
/// pins the state machine's own half of the contract -- and the sibling
/// `the packaged pin survives the install` step below (its `Aligned …` /
/// `could not align …` absence checks, run on the gated e2e lane).
#[then("the CLI reports that Lemonade's backend alignment was skipped by the opt-out")]
async fn assert_lemonade_backend_alignment_opted_out(world: &mut E2eWorld) {
    let stderr = world.cli_stderr.as_deref().expect("no install stderr");
    assert!(
        stderr.contains("ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT"),
        "the skipped alignment does not name the variable that skipped it:\n{stderr}"
    );
}

/// The `version=` field on the active runtime's line in `rocm runtimes list`
/// (marked with `*`; see `ACTIVE_RUNTIME_MARKER` in `apps/rocm/src/main.rs`).
///
/// Read independently of Lemonade's own reporting, on purpose: this is the
/// comparator [`assert_lemonade_backend_paired_with_active_sdk`] uses to prove
/// the pin was aligned to it, so it must not come from anything alignment
/// itself could produce (there is no `ROCm SDK:` line in `rocm version` on this
/// branch -- that surface is a different, later change).
fn active_runtime_version(world: &E2eWorld) -> String {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    stdout
        .lines()
        .find(|line| line.trim_start().starts_with('*'))
        .and_then(|line| line.split_once("version="))
        .map_or_else(
            || panic!("no active runtime line with a version= field:\n{stdout}"),
            |(_, rest)| rest.split_whitespace().next().unwrap_or_default(),
        )
        .to_owned()
}

/// The packaged pin was not rewritten.
///
/// Reads `resources/backend_versions.json` inside the runtime tree the install
/// itself reports (`env_path:`) and compares it with the copy inside the
/// Lemonade archive the install verified, rather than inferring the outcome
/// from an absent log line alone. The absent-line checks matter too: the
/// revert path can fail to restore the pin (best-effort, matching its sibling
/// warnings) while still printing no "Aligned ..." line, so absence of that
/// line alone cannot distinguish a
/// failed-restore from an honestly untouched pin -- hence also checking for
/// the revert path's own warnings: "could not align ... falling back" after a
/// restore that worked, and "could not restore ..." after one that failed, so
/// between them one fires whenever a restore was attempted. `--reinstall` (the When's own
/// mechanism) always re-extracts the packaged embeddable first, and the
/// disabled gate returns before any write to `backend_versions.json` at all
/// (see `prepare_llamacpp_backend_for_active_rocm_impl`'s early return, the
/// real production enforcement point), so the llama.cpp tag limb of the same
/// file is provably untouched whenever both checks below hold -- both Tier 2
/// and the revert path's own restore write sit behind that same gate.
#[then("the packaged pin survives the install")]
async fn assert_packaged_pin_survives(world: &mut E2eWorld) {
    let output = world.cli_output.as_deref().expect("no install output");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        !output.contains("Aligned Lemonade's ROCm") && !stderr.contains("Aligned Lemonade's ROCm"),
        "the backend was realigned even though the user opted out:\nstdout:\n{output}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("could not align Lemonade's ROCm backend to"),
        "an alignment attempt ran (and failed) instead of never starting:\n{stderr}"
    );
    assert!(
        !stderr.contains("could not restore Lemonade's default pinned backend version"),
        "a revert ran (and failed to restore the pin) instead of no alignment starting:\n{stderr}"
    );

    let pinned_version = installed_therock_pin(output);
    let packaged_version = packaged_therock_pin(output);
    // Where the active SDK already is the packaged pin (a ROCm 10.1 SDK against
    // Lemonade 2026.47.1) the ROCm version alone cannot tell an untouched pin
    // from one rewritten to the same value, so the llama.cpp tag paired with it
    // is checked too.
    assert_eq!(
        pinned_version, packaged_version,
        "the pin differs from the one the Lemonade archive ships even though the user opted out"
    );
    assert_eq!(
        installed_backend_pin(output, "llamacpp", "rocm-stable"),
        packaged_backend_pin(output, "llamacpp", "rocm-stable"),
        "the llama.cpp ROCm tag differs from the one the Lemonade archive ships even though the user opted out"
    );
}

/// `therock.version` as the Lemonade embeddable archive the install verified
/// ships it, read from the cached archive beside the runtime tree
/// (`<root>/downloads/` next to `<root>/runtime`) with the system `tar`, which
/// reads both the Linux `.tar.gz` and, as bsdtar on Windows, the `.zip`. The
/// archive is the one named by the install's `env_id`
/// (`lemonade-embeddable-<version>`): the downloads directory is never pruned,
/// so a runner that installed an earlier pin still holds that archive too.
fn packaged_therock_pin(output: &str) -> String {
    packaged_backend_pin(output, "therock", "version")
        .unwrap_or_else(|| panic!("no therock.version in the packaged backend_versions.json"))
}

/// `<section>.<key>` as the cached Lemonade archive ships it; see
/// [`packaged_therock_pin`].
fn packaged_backend_pin(output: &str, section: &str, key: &str) -> Option<String> {
    let env_path = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("env_path: "))
        .unwrap_or_else(|| panic!("no env_path in install output:\n{output}"));
    let env_id = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("env_id: "))
        .unwrap_or_else(|| panic!("no env_id in install output:\n{output}"));
    let archive_prefix = format!("{env_id}-");
    let downloads = std::path::Path::new(env_path)
        .parent()
        .unwrap_or_else(|| panic!("env_path {env_path} has no parent"))
        .join("downloads");
    // The archive's top-level directory is its file name without the
    // extension. rocm-cli names the archive itself (`lemonade_archive_name`),
    // always in lower case; the extension is compared ignoring ASCII case, as
    // clippy's `case_sensitive_file_extension_comparisons` asks.
    let archive_stem = |path: &std::path::Path| -> Option<String> {
        let name = path.file_name()?.to_str()?;
        [".tar.gz", ".zip"].iter().find_map(|extension| {
            let split = name.len().checked_sub(extension.len())?;
            let (stem, tail) = (name.get(..split)?, name.get(split..)?);
            (tail.eq_ignore_ascii_case(extension) && stem.starts_with(&archive_prefix))
                .then(|| stem.to_owned())
        })
    };
    let (archive, stem) = std::fs::read_dir(&downloads)
        .unwrap_or_else(|error| panic!("failed to list {}: {error}", downloads.display()))
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find_map(|path| archive_stem(&path).map(|stem| (path, stem)))
        .unwrap_or_else(|| panic!("no cached {env_id} archive in {}", downloads.display()));
    let member = format!("{stem}/resources/backend_versions.json");
    let extracted = std::process::Command::new("tar")
        .arg("-xOf")
        .arg(&archive)
        .arg(&member)
        .output()
        .unwrap_or_else(|error| panic!("failed to run tar on {}: {error}", archive.display()));
    assert!(
        extracted.status.success(),
        "tar could not read {member} from {}: {}",
        archive.display(),
        String::from_utf8_lossy(&extracted.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&extracted.stdout)
        .unwrap_or_else(|error| panic!("failed to parse {member}: {error}"));
    parsed[section][key].as_str().map(str::to_owned)
}

/// The engine inventory reports a usable engine runtime.
///
/// A precondition only. It deliberately has no Then counterpart: `engines list`
/// reports `runtime: ready` even while the engine's pinned dependencies are
/// violated — that false green is the very thing this feature's scenario exists
/// to catch — so asserting it afterwards would pass whether or not the fix
/// works. Teaching that surface to notice a violated pin is tracked separately;
/// until it does, the device check is the falsifiable signal, because it asks
/// the runtime how many GPUs it can actually open rather than whether it looks
/// installed.
fn assert_engine_ready(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["engines", "list"]);
    assert!(
        stdout.contains("runtime: ready"),
        "no engine runtime is ready:\n{stdout}"
    );
}
#[when("the user dry-runs a nightly SDK install for a known family")]
async fn user_dry_runs_nightly_sdk(world: &mut E2eWorld) {
    // An exact arch, not the `gfx120X-all` group: an unpinned install reads the
    // newest layout, which picks its device payload by exact arch and refuses a
    // group.
    let stdout = crate::run_rocm_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "nightly",
            "--family",
            "gfx1200",
            "--dry-run",
        ],
    );
    world.cli_output = Some(stdout);
}

/// The last day the earlier (canonical) nightly stream published a build is
/// 2026-08-22, so a pin before it can only be read from there.
///
/// The pin is 2026-08-19, not the 20th: the stream has no native Windows
/// (`win_amd64`) torch, torchvision or torchaudio wheel for 2026-08-20, only
/// Linux ones, so on a Windows host that pin finds no mutually compatible
/// stack. The 19th has all four packages on both platforms for cp314, the
/// Python this ROCm layout installs.
#[when("the user dry-runs a nightly SDK install pinned to a build from the earlier stream")]
async fn user_dry_runs_earlier_nightly_sdk(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_sdk_plan(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "nightly",
            "--family",
            "gfx1200",
            "--build-date",
            "2026-08-19",
            "--dry-run",
        ],
    );
    world.cli_output = Some(stdout);
}

/// The value of a `  <key>: <value>` line in the stored `install sdk` preview.
///
/// The preview is the whole of what a user can check before committing to a
/// multi-GiB install, so a key that is not there is a failure carrying the
/// output rather than a silent `None`.
fn preview_field<'a>(output: &'a str, key: &str) -> &'a str {
    super::examine_steps::field_value(output, key)
        .unwrap_or_else(|| panic!("the SDK preview has no `{key}` line:\n{output}"))
}

/// The `rocm[...]==<version>` requirement from the preview's `package_specs`
/// line, which is always the first of the four pinned packages.
fn preview_rocm_spec(output: &str) -> &str {
    preview_field(output, "package_specs")
        .split_whitespace()
        .next()
        .unwrap_or_else(|| panic!("the SDK preview plans to install nothing:\n{output}"))
}

/// The extras inside a `rocm[...]==<version>` requirement.
fn requested_rocm_extras(rocm_spec: &str) -> &str {
    rocm_spec
        .split_once('[')
        .and_then(|(_, rest)| rest.split_once(']'))
        .map_or_else(
            || panic!("the SDK preview requests no extras at all: {rocm_spec}"),
            |(extras, _)| extras,
        )
}

#[then("the SDK preview reports canonical nightly provenance")]
async fn assert_canonical_nightly_provenance(world: &mut E2eWorld) {
    assert_nightly_provenance(
        world,
        "https://rocm.nightlies.amd.com/whl-multi-arch",
        "multi-arch-v2",
    );
}

#[then("the SDK preview reports next-layout nightly provenance")]
async fn assert_next_nightly_provenance(world: &mut E2eWorld) {
    assert_nightly_provenance(
        world,
        "https://nightly.repo.amd.com/rocm/whl-next",
        "next-v1",
    );
}

fn assert_nightly_provenance(world: &E2eWorld, aggregate: &str, generation: &str) {
    let output = world.cli_output.as_deref().expect("no SDK preview output");

    assert_eq!(
        preview_field(output, "channel"),
        "nightly",
        "the preview is not previewing the nightly channel:\n{output}"
    );
    // `canonical_source` is the source the CLI declares it will read;
    // `index_url` is the one it actually read. They are separate lines because
    // the resolver is what drifted in rocm-cli#271, and a declaration that
    // disagrees with it is worse than either alone.
    assert_eq!(
        preview_field(output, "canonical_source"),
        aggregate,
        "the preview declares a source other than the expected nightly aggregate:\n{output}"
    );
    assert_eq!(
        preview_field(output, "index_url"),
        aggregate,
        "the nightly install resolved something other than the expected aggregate:\n{output}"
    );
    assert_eq!(
        preview_field(output, "source_layout_generation"),
        generation,
        "the preview read the aggregate as some other layout:\n{output}"
    );
    // A `selected_rocm_version` line is provenance only if it names the version
    // that is about to be installed. On its own the line is present whatever it
    // says, which is why it is asserted against the pin rather than for its own
    // existence.
    let version = preview_field(output, "selected_rocm_version");
    let rocm_spec = preview_rocm_spec(output);
    assert!(
        rocm_spec.ends_with(&format!("=={version}")),
        "the preview reports `selected_rocm_version: {version}` but plans to install \
         `{rocm_spec}`:\n{output}"
    );
}

#[when("the user dry-runs a release SDK install for this host")]
async fn user_dry_runs_release_sdk(world: &mut E2eWorld) {
    // Deliberately no `--family`: the device payload is chosen from the chip the
    // CLI detects, so passing a family would override the thing under test.
    // `--dry-run` keeps it to a plan — no venv, no download.
    let stdout = crate::run_rocm_ok(
        world,
        &["install", "sdk", "--channel", "release", "--dry-run"],
    );
    world.cli_output = Some(stdout);
}

#[when("the user dry-runs a release SDK install pinned to an earlier ROCm 7 release")]
async fn user_dry_runs_earlier_release_sdk(world: &mut E2eWorld) {
    // Same as the unpinned preview above, with the pin the only difference, so
    // the two scenarios differ in exactly the thing that picks the stream.
    let stdout = crate::run_rocm_ok(
        world,
        &[
            "install",
            "sdk",
            "--channel",
            "release",
            "--version",
            "7.14.1",
            "--dry-run",
        ],
    );
    world.cli_output = Some(stdout);
}

#[then("the SDK preview reports canonical release provenance")]
async fn assert_canonical_release_provenance(world: &mut E2eWorld) {
    assert_release_provenance(
        world,
        "https://repo.amd.com/rocm/whl-multi-arch",
        "multi-arch-v2",
    );
}

#[then("the SDK preview reports next-layout release provenance")]
async fn assert_next_release_provenance(world: &mut E2eWorld) {
    assert_release_provenance(
        world,
        "https://stable.repo.amd.com/rocm/whl-next",
        "next-v1",
    );
}

fn assert_release_provenance(world: &E2eWorld, aggregate: &str, generation: &str) {
    let output = world.cli_output.as_deref().expect("no SDK preview output");

    assert_eq!(
        preview_field(output, "channel"),
        "release",
        "the preview is not previewing the release channel:\n{output}"
    );
    // rocm-cli#271 was this URL with `/{family}` glued on the end: a per-family
    // index frozen at 7.13.0 that publishes no device payloads at all. The
    // release channel now reads one flat aggregate, and `index_url` is the line
    // that says so — the URL the resolver chose, not the one it advertises.
    assert_eq!(
        preview_field(output, "canonical_source"),
        aggregate,
        "the preview declares a source other than the expected release aggregate:\n{output}"
    );
    assert_eq!(
        preview_field(output, "index_url"),
        aggregate,
        "the release install resolved something other than the expected aggregate index:\n{output}"
    );
    assert_eq!(
        preview_field(output, "source_layout_generation"),
        generation,
        "the preview read the aggregate as some other layout:\n{output}"
    );
    // The release channel installs stable versions only, and a stable version
    // encodes no build date. Reporting that instead of a date is the honest
    // form; a date here would mean a nightly reached the stable stream.
    assert_eq!(
        preview_field(output, "build_date"),
        "not encoded in stable version",
        "the release preview reported a build date:\n{output}"
    );
    // Asserting a version literal would pin whatever is current today. The
    // falsifiable claim is that the version the provenance block reports is the
    // version the plan pins — a block that reports one and installs another is
    // the failure a user has no way to see.
    let version = preview_field(output, "selected_rocm_version");
    let rocm_spec = preview_rocm_spec(output);
    assert!(
        rocm_spec.ends_with(&format!("=={version}")),
        "the preview reports `selected_rocm_version: {version}` but plans to install \
         `{rocm_spec}`:\n{output}"
    );
}

#[then("the SDK preview requests the device payload for this host's GPU")]
async fn assert_release_device_payload(world: &mut E2eWorld) {
    // Read the chip from the CLI's own detection surface rather than from this
    // harness's host probe. That makes this a claim about two commands agreeing
    // on which GPU is present, instead of a restatement of the plan.
    let examine = crate::run_rocm_ok(world, &["examine", "--verbose"]);
    // `examine` always prints the line, using `<unknown>` when it found nothing,
    // so the placeholder has to be rejected explicitly — otherwise a host that
    // reached here without a detectable GPU fails on the comparison below and
    // reads as a device-selection bug rather than a scenario running where it
    // should not.
    let detected = super::examine_steps::field_value(&examine, "detected_gfx_target")
        .filter(|target| target.starts_with("gfx"))
        .unwrap_or_else(|| panic!("`rocm examine` detected no AMD GPU on this host:\n{examine}"));
    // Some detection paths append feature flags to the target
    // (`gfx90a:sramecc+:xnack-`); the payload is published under the bare chip.
    let detected = detected.split(':').next().unwrap_or(detected);

    let output = world.cli_output.as_deref().expect("no SDK preview output");

    // Without this the next assertion would only say the payload matches
    // whatever family the command line asked for. The scenario passes no
    // `--family`, so anything but `host` means something else resolved it and
    // the match below is no longer about this machine.
    assert_eq!(
        preview_field(output, "target_family_source"),
        "host",
        "the preview did not resolve its target family from the host:\n{output}"
    );

    // The payload is the detected chip verbatim: not the family bucket, not a
    // neighbouring stepping. `undetermined` lands here too, and the reason the
    // CLI gives for it is in the attached output.
    let planned = preview_field(output, "device_target");
    assert_eq!(
        planned, detected,
        "`rocm examine` detected {detected} but the install plans the {planned} device \
         payload:\n{output}"
    );
    assert_eq!(
        requested_rocm_extras(preview_rocm_spec(output)),
        format!("libraries,device-{detected}"),
        "the install does not request exactly this host's device payload:\n{output}"
    );

    // The every-GPU payload was the previous answer whenever a chip could not be
    // named: on an Instinct host it fetched 24 device wheels, roughly 4.3 GiB, to
    // use one of them, and left the post-install probe reporting the first of the
    // 24 as the target family. It is gone from the CLI; this is what keeps it out.
    assert!(
        !output.contains("device-all"),
        "the install plans the every-GPU payload instead of this host's:\n{output}"
    );
}

#[when("the user tries to adopt the existing install")]
async fn user_tries_adopt(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &[
            "runtimes",
            "adopt",
            "--python",
            "/usr/bin/python3",
            "--root",
            "/opt/rocm",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("a runtime is registered")]
async fn assert_runtime_registered(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    assert!(
        !stdout.contains("installed: none"),
        "no runtime registered after install:\n{stdout}"
    );
}

#[then("the runtime is set as active")]
async fn assert_runtime_active(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    let active = stdout
        .lines()
        .find(|l| l.contains("active_runtime_key:"))
        .and_then(|l| l.split(':').nth(1))
        .map_or("", str::trim);
    assert!(
        !active.is_empty() && active != "<unset>",
        "runtime not set as active:\n{stdout}"
    );
}

#[then("the install reports that --yes approved replacing the existing runtime")]
async fn assert_install_reported_yes_approval(world: &mut E2eWorld) {
    // The registered-and-active Thens are true from the `Given` alone, so they
    // cannot tell an approved reinstall from a no-op. This asserts the approved
    // branch was actually taken: with `--yes` the gate resolves to
    // `ProceedApproved(AssumeYes)`, whose only externally visible signal is this
    // line. The `Approved by --yes:` prefix is what discriminates — the
    // fresh-install line ("No active ROCm SDK runtime is configured") does not
    // carry it, so if `--yes` regressed to a refusal, or the install silently
    // took the fresh path, this fails.
    let output = world.cli_output.as_deref().expect("no install output");
    assert!(
        output.contains("Approved by --yes: an existing ROCm SDK is the active default runtime"),
        "reinstall with --yes did not report the approved replacement:\n{output}"
    );
}

#[then("the runtime includes an inference engine")]
async fn assert_runtime_has_stack(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    assert!(
        stdout.contains("torch") || stdout.contains("vllm"),
        "no inference stack found in runtime:\n{stdout}"
    );
}

/// The one runtime manifest a scenario's fresh install left in its isolated
/// state root, with its path.
fn installed_runtime_manifest(world: &E2eWorld) -> (std::path::PathBuf, serde_json::Value) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated state root")
        .path();
    let registry = root.join("data/runtimes/registry");
    let entries = std::fs::read_dir(&registry).unwrap_or_else(|error| {
        panic!(
            "failed to read runtime registry {}: {error}",
            registry.display()
        )
    });
    let manifests = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    assert_eq!(
        manifests.len(),
        1,
        "expected one freshly installed runtime manifest in {}: {manifests:?}",
        registry.display()
    );

    let manifest_path = manifests[0].clone();
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest_path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", manifest_path.display())),
    )
    .unwrap_or_else(|error| panic!("failed to parse {}: {error}", manifest_path.display()));
    (manifest_path, manifest)
}

/// What the runtime's own interpreter printed for `args`. It runs under the
/// probe deadline (`E2E_PROBE_TIMEOUT_SECS`, 2 minutes by default), and a hang,
/// a non-zero exit, no output or a stdout a child still holds open fails the
/// step with what the interpreter said: the GPU lane runs one scenario at a
/// time, so an unbounded wait here would stall every scenario after it.
fn runtime_python_output(manifest: &serde_json::Value, args: &[&str]) -> String {
    let python = manifest
        .get("python_executable")
        .and_then(serde_json::Value::as_str)
        .expect("wheel runtime manifest has no python_executable");
    e2e_cucumber::installed_sdk::interpreter_output(python, args)
        .unwrap_or_else(|error| panic!("{error}"))
}

#[then("the runtime's SDK reports a version and its GPU targets")]
async fn assert_runtime_sdk_reports_version_and_targets(world: &mut E2eWorld) {
    let (_, manifest) = installed_runtime_manifest(world);
    for subcommand in ["version", "targets"] {
        runtime_python_output(&manifest, &["-m", "rocm_sdk", subcommand]);
    }
}

#[then("the runtime's SDK resolves the HIP and hipBLAS libraries to files on disk")]
async fn assert_runtime_sdk_resolves_libraries(world: &mut E2eWorld) {
    use e2e_cucumber::installed_sdk::{
        SDK_LIBRARIES, library_discovery_code, library_discovery_problems,
    };

    let (_, manifest) = installed_runtime_manifest(world);
    let output = runtime_python_output(&manifest, &["-c", &library_discovery_code(&SDK_LIBRARIES)]);
    let problems = library_discovery_problems(&output, &SDK_LIBRARIES);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[then("the runtime's manifest records a working SDK probe and the SDK distributions it installed")]
async fn assert_runtime_manifest_records_sdk_probe(world: &mut E2eWorld) {
    let (manifest_path, manifest) = installed_runtime_manifest(world);
    let problems = e2e_cucumber::installed_sdk::manifest_problems(&manifest);
    assert!(
        problems.is_empty(),
        "{}:\n{}",
        manifest_path.display(),
        problems.join("\n")
    );
}

#[then("the runtime holds torch, torchvision, torchaudio and the SDK distributions")]
async fn assert_runtime_holds_torch_and_sdk_distributions(world: &mut E2eWorld) {
    use e2e_cucumber::installed_sdk::{
        distribution_probe_code, distribution_problems, runtime_distributions,
    };

    let names = runtime_distributions();
    let (_, manifest) = installed_runtime_manifest(world);
    let output = runtime_python_output(&manifest, &["-c", &distribution_probe_code(&names)]);
    let problems = distribution_problems(&output, &names);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[then("the runtime excludes the compiler toolchain")]
async fn assert_runtime_excludes_devel(world: &mut E2eWorld) {
    let (manifest_path, manifest) = installed_runtime_manifest(world);
    let manifest_path = &manifest_path;
    assert_eq!(
        manifest.get("devel").and_then(serde_json::Value::as_bool),
        Some(false),
        "default SDK install recorded the compiler toolchain as present: {manifest}"
    );

    // The specs are the authoritative record — they are what `uv` was handed,
    // and `InstalledRuntimeManifest::includes_devel` reads the answer back out
    // of them. Asserting the `devel` field alone would miss the install args
    // and the manifest disagreeing, which is the drift this guards.
    //
    // `wheel_composition` is legitimately absent on a tarball install and on an
    // adopted runtime, so an unwrap here would report a reachable manifest
    // state as a missing-field crash the moment this step is reused outside a
    // wheel install. Name the precondition instead: the failure a future
    // scenario author needs to read is "this step only applies to wheel
    // installs", not "Option::unwrap on a None value".
    let format = manifest
        .get("format")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("<absent>");
    let specs = manifest
        .get("wheel_composition")
        .and_then(|composition| composition.get("package_specs"))
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| {
            panic!(
                "this step reads the extras a wheel install requested, but runtime {} \
                 (format={format}) records no wheel_composition.package_specs. Tarball \
                 installs and adopted runtimes have none — use this step only on a \
                 wheel-format install.\n{manifest}",
                manifest_path.display()
            )
        });
    let rocm_spec = specs
        .iter()
        .filter_map(serde_json::Value::as_str)
        .find(|spec| spec.starts_with("rocm["))
        .expect("no rocm requirement in the recorded package_specs");
    let extras = rocm_spec
        .strip_prefix("rocm[")
        .and_then(|rest| rest.split_once(']'))
        .map(|(extras, _)| extras)
        .expect("malformed rocm requirement in the recorded package_specs");
    assert!(
        !extras
            .split(',')
            .map(str::trim)
            .any(|extra| extra == "devel"),
        "default SDK install requested the toolchain: {rocm_spec}"
    );

    let output = runtime_python_output(
        &manifest,
        &[
            "-c",
            "import importlib.metadata as m; print('present' if any(d.metadata['Name'].lower() == 'rocm-sdk-devel' for d in m.distributions()) else 'absent')",
        ],
    );
    assert_eq!(
        output.trim(),
        "absent",
        "default SDK install pulled rocm-sdk-devel back transitively"
    );
}

/// The manifest half of this is `the runtime excludes the compiler toolchain`,
/// which reads the recorded specs directly. This is the half a user can see:
/// `rocm examine` is where someone looks when a build cannot find `hipcc`, and
/// a manifest that records the right thing while the diagnostic stays silent
/// about it is indistinguishable, from the outside, from one that does not.
#[then("the inspection reports the active runtime has no compiler toolchain")]
async fn assert_examine_reports_no_toolchain(world: &mut E2eWorld) {
    let examine = crate::run_rocm_ok(world, &["examine", "--verbose"]);
    let reported = super::examine_steps::field_value(&examine, "active_runtime_toolchain")
        .unwrap_or_else(|| {
            panic!("`rocm examine` reported no toolchain state for the active runtime:\n{examine}")
        });
    assert_eq!(
        reported, "excluded",
        "the SDK was installed without --devel, but `rocm examine` reports the active \
         runtime's toolchain as `{reported}`:\n{examine}"
    );
}

#[then("the managed runtime folder path is not recursively nested")]
async fn assert_runtime_path_not_nested(world: &mut E2eWorld) {
    // `rocm examine` prints `active_runtime_root: <install_root>` for the active
    // managed runtime; the judgement lives in the library so unit tests run it.
    let output = world.cli_output.as_ref().expect("no examine output");
    if let Err(reason) = e2e_cucumber::runtime_root::check_runtime_root_not_nested(output) {
        panic!("{reason}\nexamine output:\n{output}");
    }
}

#[when("the user checks for runtime updates")]
async fn user_checks_for_updates(world: &mut E2eWorld) {
    // Plain `rocm update` — the check-only form. Without `--apply` it never
    // mutates the runtime tree, so this is safe to run against the shared runtime
    // the other scenarios serve from.
    world.use_shared_runtimes();
    let (stdout, stderr, rc) = crate::run_rocm(world, &["update"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The runtime key `runtimes list` reports as active, if any.
fn active_runtime_key(world: &E2eWorld) -> Option<String> {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    let key = stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("active_runtime_key:"))?
        .trim();
    (!key.is_empty() && key != "<unset>").then(|| key.to_owned())
}

/// Freshness verdicts `runtime_update_plan` can emit, plus the degraded `error`
/// form used when the index cannot be reached. `xtask e2e-prewarm` routes on
/// exactly these, so a rename here must break this scenario rather than silently
/// turn every pre-warm into a no-op reuse.
const UPDATE_STATUSES: [&str; 5] = [
    "up_to_date",
    "update_available",
    "repair_available",
    "ahead_of_index",
    "error",
];

#[then("the report states the runtime's freshness against the channel index")]
async fn assert_update_reports_freshness(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let rc = world.cli_rc.expect("no command was run");
    assert_eq!(rc, 0, "`rocm update` failed:\n{stdout}");

    // The line `xtask e2e-prewarm` parses: `runtime <key> ... status=<verdict>`.
    // The report carries one such line per installed runtime, newest first, and
    // the shared tree holds more than one — so select the ACTIVE runtime's line
    // rather than whichever came first, or this scenario reports on a runtime the
    // run never used.
    let active = active_runtime_key(world);
    let runtime_lines = || {
        stdout
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("runtime "))
    };
    let line = match active.as_deref() {
        // Something is active: assert on ITS line or not at all. Falling back to
        // the first line here would report on a runtime the run did not use —
        // the misattribution this selection exists to remove — and it would pass
        // while doing it.
        Some(key) => {
            let found = runtime_lines().find(|line| line.split_whitespace().nth(1) == Some(key));
            assert!(
                found.is_some(),
                "runtime `{key}` is active but the update report has no `runtime {key} …` \
                 line:\n{stdout}"
            );
            found
        }
        // Nothing active: the single-runtime case this scenario was written
        // against, where the sole line is unambiguously the right one.
        None => runtime_lines().next(),
    };
    let Some(line) = line else {
        panic!("no `runtime <key> …` line in the update report:\n{stdout}");
    };
    let status = line
        .split_whitespace()
        .find_map(|field| field.strip_prefix("status="));
    let Some(status) = status else {
        panic!("update report line carries no `status=` field:\n{line}");
    };
    assert!(
        UPDATE_STATUSES.contains(&status),
        "unrecognised freshness status `{status}`; `xtask e2e-prewarm` routes on \
         {UPDATE_STATUSES:?} and would silently reuse a stale runtime:\n{line}"
    );
    // The pre-warm selects the line for its own channel, so the field it filters
    // on must be present too — except on the degraded error line, which the
    // renderer emits without one.
    if status != "error" {
        assert!(
            line.split_whitespace()
                .any(|field| field.starts_with("channel=")),
            "update report line carries no `channel=` field, so a per-channel \
             pre-warm cannot attribute it:\n{line}"
        );
    }
}

#[then("the adoption is refused")]
async fn assert_adoption_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command was run");
    assert!(rc != 0, "adopt unexpectedly succeeded");
}

#[then("the error explains which install types can be adopted")]
async fn assert_adopt_error_explains(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let combined = format!("{stdout}{stderr}").to_lowercase();
    assert!(
        combined.contains("therock")
            || combined.contains("rocm_sdk")
            || combined.contains("not supported"),
        "error does not explain TheRock requirement:\n{stdout}\n{stderr}"
    );
}

#[then("the reinstall is refused")]
async fn assert_reinstall_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no command was run");
    assert!(
        rc != 0,
        "install sdk unexpectedly succeeded without consent"
    );
}

#[then("the error explains how to approve the replacement non-interactively")]
async fn assert_reinstall_error_explains_consent(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let combined = format!("{stdout}{stderr}");
    // The narrow flag first, because this message is what a script or CI job
    // reads: it is the whole consent needed here, while `--yes` would also
    // approve a `sudo` system-package install whose password prompt an
    // unattended caller cannot answer.
    let narrow = combined
        .find("--approve-replacing-active-default")
        .unwrap_or_else(|| {
            panic!("error does not name the narrow consent flag:\n{stdout}\n{stderr}")
        });
    let yes = combined
        .find("--yes")
        .unwrap_or_else(|| panic!("error does not still explain --yes:\n{stdout}\n{stderr}"));
    assert!(
        narrow < yes,
        "error recommends --yes ahead of the narrow flag:\n{stdout}\n{stderr}"
    );
}

#[then("the error names the active default runtime it would replace")]
async fn assert_error_names_active_default(world: &mut E2eWorld) {
    // What distinguishes the consent gate from any other non-zero exit that
    // happens to print `--yes` in a usage line: only the gate reports the
    // runtime it is about to displace, and for a family the host has never
    // installed it must report the *active default* rather than claiming no SDK
    // exists. Without this Then, a family the resolver rejected outright would
    // satisfy the scenario.
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let combined = format!("{stdout}{stderr}");
    assert!(
        combined.contains("is the active default runtime"),
        "error does not name the active default runtime it would replace:\n{stdout}\n{stderr}"
    );
    assert!(
        combined.contains("replaces active default"),
        "error does not describe the cross-family displacement:\n{stdout}\n{stderr}"
    );
}

#[when("the user asks for rollback help")]
async fn ask_rollback_help(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["runtimes", "rollback", "--help"]);
    world.cli_output = Some(stdout);
}

#[then("the help states that rollback remembers only one runtime")]
async fn rollback_help_states_limit(world: &mut E2eWorld) {
    // Whitespace collapsed: clap wraps the help at the terminal width, and the
    // sentence can straddle the break.
    let out = world.cli_output.clone().unwrap_or_default();
    let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("rollback remembers only the runtime you just left"),
        "expected `rocm runtimes rollback --help` to state the single-level limit, got:\n{out}"
    );
}

#[when("the user asks for SDK install help")]
async fn ask_install_sdk_help(world: &mut E2eWorld) {
    let stdout = crate::run_rocm_ok(world, &["install", "sdk", "--help"]);
    world.cli_output = Some(stdout);
}

#[then("the help offers a consent flag that does not approve system-package installs")]
async fn install_sdk_help_separates_consents(world: &mut E2eWorld) {
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        out.contains("--approve-replacing-active-default"),
        "expected `rocm install sdk --help` to offer the narrow consent flag, got:\n{out}"
    );
    // The distinction is the point: without it a script author reads the flag as
    // a synonym for `--yes` and reaches for `--yes`, which on a host without
    // passwordless sudo raises a password prompt the script cannot answer.
    let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("does not approve system-package installs"),
        "expected `rocm install sdk --help` to say the narrow flag excludes system-package installs, got:\n{out}"
    );
}

/// `--verbose` is documented, with its one exception. The exception is a claim
/// about behavior: scenario `runtime-install-preview-verbose-prints-the-plan`
/// proves that a preview prints its whole plan with the flag, and the scenarios
/// that preview without it prove the same plan.
#[then(
    "the help offers a flag that adds the install's details and says a preview always shows its plan"
)]
async fn install_sdk_help_offers_verbose(world: &mut E2eWorld) {
    let out = world.cli_output.clone().unwrap_or_default();
    assert!(
        out.contains("--verbose"),
        "expected `rocm install sdk --help` to offer --verbose, got:\n{out}"
    );
    let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("Also print the install's details")
            && flat.contains("`--dry-run` always prints the whole plan"),
        "expected `rocm install sdk --help` to say what --verbose adds and that a preview always shows its plan, got:\n{out}"
    );
}

/// Point the CLI at an interpreter that does not exist, so `install sdk` fails
/// on its very first step.
///
/// A behavioural precondition, not a mechanism the feature file names — the same
/// idiom as the torch-alignment opt-out above. Scenario runtime-15 asserts on the
/// two sections `rocm --yes <request>` prints *before* it dispatches, and on the
/// GPU lanes the request it sends resolves to a real multi-GiB SDK install. This
/// makes `resolve_python_launcher` bail: offline, instantly, writing nothing, and
/// after the header is already on stdout.
#[given("the CLI cannot reach a usable Python")]
async fn setup_unusable_python(world: &mut E2eWorld) {
    let missing = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("no-such-python");
    world
        .command_env
        .push(("ROCM_CLI_PYTHON", missing.into_os_string()));
}

#[when("the user approves a natural-language SDK install with --yes")]
async fn user_approves_freeform_sdk_install(world: &mut E2eWorld) {
    // A prefix inside the scenario's own temp root, so the words that make this a
    // high-confidence `install sdk` plan cannot name a folder outside it even if
    // the Given ever stops stopping the install.
    let prefix = world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("freeform-therock")
        .to_string_lossy()
        .into_owned();
    let request = format!("install the latest TheRock nightly for this GPU into {prefix}");
    // `run_rocm`, not `run_rocm_ok`: the Given guarantees the dispatched install
    // fails, and the exit code is not what this scenario is about.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["--yes", &request]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The `request plan` and `execution` halves of `rocm --yes <request>` output.
///
/// Split rather than searched whole because both sections print a `note:` line
/// and a `tool_call:` line; asserting against the full text would let a match in
/// the wrong section satisfy the wrong claim.
fn freeform_plan_and_execution(world: &E2eWorld) -> (String, String) {
    let out = world.cli_output.clone().unwrap_or_default();
    let (plan, execution) = out
        .split_once("\nexecution\n")
        .unwrap_or_else(|| panic!("no `execution` section in the freeform output:\n{out}"));
    (plan.to_owned(), execution.to_owned())
}

#[then("the request plan shows an install command carrying no replacement consent")]
async fn assert_freeform_plan_is_unapproved(world: &mut E2eWorld) {
    let (plan, _) = freeform_plan_and_execution(world);
    assert!(
        plan.contains("tool_call: rocm install sdk"),
        "expected the request plan to propose an SDK install, got:\n{plan}"
    );
    // The reviewable command a plain `rocm <request>` prints is this same render,
    // so a consent flag reaching it would hand a human a pre-approved command.
    assert!(
        !plan.contains("--approve-replacing-active-default"),
        "the request plan must stay unapproved, got:\n{plan}"
    );
}

#[then("the executed command carries the replacement consent")]
async fn assert_freeform_execution_is_approved(world: &mut E2eWorld) {
    let (_, execution) = freeform_plan_and_execution(world);
    // The `tool_call:` line alone, not the whole section: the disclosure note
    // below it quotes `--yes`, so a section-wide search could not tell a consent
    // flag on the command from a mention of one in prose.
    let executed = execution
        .lines()
        .find_map(|line| line.trim().strip_prefix("tool_call: "))
        .unwrap_or_else(|| panic!("no executed tool_call in:\n{execution}"));
    assert!(
        executed.starts_with("rocm install sdk")
            && executed.contains("--approve-replacing-active-default"),
        "expected the executed command to carry the narrow consent, got `{executed}`"
    );
    // Never `--yes`: this surface spawns with no terminal on which to answer the
    // sudo password prompt a system-package install can raise.
    assert!(
        !executed.split_whitespace().any(|arg| arg == "--yes"),
        "the executed command must not carry `--yes`, got `{executed}`"
    );
}

#[then("the execution section says the consent came from the user's --yes")]
async fn assert_freeform_execution_discloses_consent(world: &mut E2eWorld) {
    let (_, execution) = freeform_plan_and_execution(world);
    assert!(
        execution.contains("was added here from your --yes"),
        "the operator is shown a consent flag the plan above did not carry, with \
         nothing saying where it came from:\n{execution}"
    );
}

/// Ask to install for gfx90c by name, and keep stdout, stderr and the exit code.
///
/// `--dry-run` is deliberate: the refusal has to come from family resolution,
/// before anything is downloaded or written, so the scenario needs no network
/// and leaves nothing behind. All three streams are kept because the claim
/// under test is split across them — the message goes to stderr, while a
/// *resolved* plan (the old behaviour) would go to stdout.
#[when("the user dry-runs an SDK install for the gfx90c Vega iGPU")]
async fn user_dry_runs_unsupported_family(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["install", "sdk", "--family", "gfx90c", "--dry-run"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Everything the previous step captured, as one string to search.
fn unsupported_family_attempt(world: &E2eWorld) -> String {
    format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    )
}

#[then("the install is refused as having no ROCm build for that GPU")]
async fn assert_unsupported_family_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no SDK install attempt was recorded");
    let output = unsupported_family_attempt(world);
    assert!(rc != 0, "the install should have failed:\n{output}");
    assert!(
        output.contains("no ROCm SDK build"),
        "the refusal should say no ROCm SDK build exists:\n{output}"
    );
    assert!(
        output.contains("gfx90c"),
        "the refusal should name the GPU target that was asked for:\n{output}"
    );
}

/// Ask to install for gfx902 (Raven Ridge) by name, and keep stdout, stderr
/// and the exit code. Mirrors `user_dry_runs_unsupported_family` (gfx90c)
/// exactly, with gfx902 standing in for gfx909 too -- see runtime-51's
/// comment in the feature file for why one target covers both.
/// ROCm/rocm-cli#519.
#[when("the user dry-runs an SDK install for the gfx902 Raven Ridge APU")]
async fn user_dry_runs_unsupported_apu_family(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(
        world,
        &["install", "sdk", "--family", "gfx902", "--dry-run"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the install is refused as having no ROCm build for the gfx902 APU")]
async fn assert_unsupported_apu_family_refused(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no SDK install attempt was recorded");
    let output = unsupported_family_attempt(world);
    assert!(rc != 0, "the install should have failed:\n{output}");
    assert!(
        output.contains("no ROCm SDK build"),
        "the refusal should say no ROCm SDK build exists:\n{output}"
    );
    assert!(
        output.contains("gfx902"),
        "the refusal should name the GPU target that was asked for:\n{output}"
    );
}

/// The refusal must not name a package family.
///
/// The weaker of the two halves, and worth keeping for the case the stronger
/// one misses: the generic "unable to resolve a supported family" error lists
/// every recognized family as a `--family` suggestion, and the old mapping
/// printed a plan naming `gfx90X-dcgpu`. Either way a family name reaches the
/// user and invites installing a build for different silicon. Only the
/// dedicated refusal names none.
///
/// A regression in the gfx90c mapping itself is caught by the step above, whose
/// "no ROCm SDK build" cannot appear once `normalize_therock_family` maps the
/// target again — see `gfx_target_has_no_rocm_build`, which is conjoined with
/// that mapping precisely so this scenario cannot pass without it.
#[then("the refusal offers no package family to install instead")]
async fn assert_unsupported_family_offers_nothing(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    for family in rocm_core::known_therock_families() {
        assert!(
            !output.contains(family),
            "the refusal must not offer `{family}` for a GPU with no ROCm build:\n{output}"
        );
    }
}

/// The folder scenario runtime-22 asks for: inside the scenario's own temp
/// root, and with a lone `'` in its name — the shape the old quoter left bare.
fn freeform_prefix_with_quote(world: &E2eWorld) -> String {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("it's-here")
        .to_string_lossy()
        .into_owned()
}

#[when("the user approves a natural-language SDK install into a folder whose name has a quote")]
async fn user_approves_freeform_sdk_install_into_quoted_folder(world: &mut E2eWorld) {
    let prefix = freeform_prefix_with_quote(world);
    let request = format!("install the latest TheRock nightly for this GPU into {prefix}");
    // `run_rocm`, not `run_rocm_ok`: the Given guarantees the dispatched install
    // fails, and the exit code is not what this scenario is about.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["--yes", &request]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Read the section's `rocm install sdk` `tool_call:` line back the way a POSIX
/// shell splits words, and require `--prefix` to be followed by exactly
/// `prefix`. The install line specifically: the request plan lists a read-only
/// `rocm examine` step ahead of it.
fn assert_tool_call_has_prefix_as_one_word(section: &str, which: &str, prefix: &str) {
    let line = section
        .lines()
        .filter_map(|line| line.trim().strip_prefix("tool_call: "))
        .find(|line| line.starts_with("rocm install sdk"))
        .unwrap_or_else(|| panic!("no install `tool_call:` line in the {which}:\n{section}"));
    let words = shlex::split(line)
        .unwrap_or_else(|| panic!("the {which} `tool_call:` line does not parse: `{line}`"));
    let after_prefix = words
        .iter()
        .position(|word| word == "--prefix")
        .and_then(|index| words.get(index + 1))
        .unwrap_or_else(|| {
            panic!("the {which} `tool_call:` line has no `--prefix` value: `{line}`")
        });
    assert_eq!(
        after_prefix, prefix,
        "the {which} `tool_call:` line must name the folder as one argument, got `{line}`"
    );
}

#[then("the request plan names that folder as a single argument")]
async fn assert_freeform_plan_prefix_is_one_word(world: &mut E2eWorld) {
    let (plan, _) = freeform_plan_and_execution(world);
    assert_tool_call_has_prefix_as_one_word(
        &plan,
        "request plan",
        &freeform_prefix_with_quote(world),
    );
}

#[then("the executed command names that folder as a single argument")]
async fn assert_freeform_execution_prefix_is_one_word(world: &mut E2eWorld) {
    let (_, execution) = freeform_plan_and_execution(world);
    assert_tool_call_has_prefix_as_one_word(
        &execution,
        "execution section",
        &freeform_prefix_with_quote(world),
    );
}

/// Where scenario runtime-26 plants its interpreter: inside a folder called `tools`,
/// which is neither `bin` nor `Scripts`, so nothing about its location names an
/// environment.
fn interpreter_outside_a_venv(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("scenario has no isolated root")
        .path()
        .join("not-a-venv")
        .join("tools")
        .join("python")
}

/// A stand-in interpreter that answers the SDK probe with the smallest document the
/// CLI parses. The refusal under test happens after the probe and before anything is
/// read from the environment, so nothing else about the interpreter matters.
///
/// A POSIX shell script, so the scenario is Linux-only (`@requires-os:linux`).
#[given("a Python interpreter that sits outside any environment's bin folder")]
async fn setup_interpreter_outside_a_venv(world: &mut E2eWorld) {
    let python = interpreter_outside_a_venv(world);
    std::fs::create_dir_all(python.parent().expect("interpreter has a folder"))
        .expect("failed to create the interpreter's folder");
    rocm_core::fake_executable::write_fake_executable(
        &python,
        "#!/bin/sh\necho '{\"import_ok\": true}'\n",
    )
    .expect("failed to write the stand-in interpreter");
}

#[when("the user adopts that interpreter without naming an environment folder")]
async fn user_adopts_interpreter_without_root(world: &mut E2eWorld) {
    let python = interpreter_outside_a_venv(world)
        .to_string_lossy()
        .into_owned();
    let (stdout, stderr, rc) = crate::run_rocm(world, &["runtimes", "adopt", "--python", &python]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the refusal asks for the environment folder with --root")]
async fn assert_adopt_refusal_asks_for_root(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_deref().unwrap_or("");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    let combined = format!("{stdout}{stderr}");
    assert!(
        combined.contains("could not infer the Python environment folder")
            && combined.contains("pass --root"),
        "the refusal does not ask for --root:\n{combined}"
    );
}

#[then("no runtime is registered")]
async fn assert_no_runtime_registered(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["runtimes", "list"]);
    assert!(
        stdout.contains("installed: none") || stdout.contains("managed_runtimes: 0"),
        "the refused adoption left a runtime registered:\n{stdout}"
    );
}

/// Having removed every `--family` the user could try, the refusal has to leave
/// somewhere to go — and that somewhere must be true on whatever host runs it.
///
/// This scenario asks for `--family gfx90c`, which is refused by
/// `unsupported_requested_target_message` before any host probe runs, so the
/// runner's own GPU has no bearing on the refusal. That makes this lane the
/// proof that the refusal does not predict a backend: these runners are
/// ROCm-capable, so an earlier draft's "`rocm serve <model>` runs on Lemonade's
/// Vulkan backend" was being asserted green here on exactly the kind of host
/// where it is false. `rocm examine` holds either way, and is the command that
/// reports the real support level this PR added.
#[then("the refusal points at examining what this host supports")]
async fn assert_unsupported_family_points_at_examine(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    assert!(
        output.contains("rocm examine"),
        "the refusal took every package family away, so it must leave the user a \
         next step:\n{output}"
    );
    assert!(
        !output.contains("rocm serve"),
        "this refusal never looked at the host's GPU, so it must not predict \
         which backend serving would use here:\n{output}"
    );
}

#[then("the install is refused because no AMD GPU was detected")]
async fn assert_install_refused_for_missing_gpu(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    assert!(
        world.cli_rc != Some(0),
        "the install should have been refused:\n{output}"
    );
    assert!(
        output.contains("no AMD GPU was detected on this host"),
        "the refusal should say that no GPU was detected:\n{output}"
    );
}

/// The order is the claim: cause, then the command that finds it, then the
/// family list. A message that listed families first would still contain all
/// three strings.
#[then("the refusal names the likely cause and `rocm diagnose` before any package family")]
async fn assert_refusal_orders_cause_before_families(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    let position = |needle: &str| {
        output
            .find(needle)
            .unwrap_or_else(|| panic!("the refusal lacks `{needle}`:\n{output}"))
    };
    let cause = position("Likely cause:");
    let diagnose = position("Run `rocm diagnose` to see what it finds.");
    let families = position("Recognized families:");
    assert!(
        cause < diagnose && diagnose < families,
        "the cause and `rocm diagnose` must come before the family list:\n{output}"
    );
}

#[then("the refusal says no GPU target was detected and points at `rocm diagnose`")]
async fn assert_target_refusal_points_at_diagnose(world: &mut E2eWorld) {
    let err = world.cli_stderr.clone().unwrap_or_default();
    assert!(
        err.contains("no AMD GPU target was detected on this host"),
        "the refusal should give the missing target as its reason:\n{err}"
    );
    assert!(
        err.contains("Run `rocm diagnose` to see what it finds."),
        "the refusal should point at `rocm diagnose`:\n{err}"
    );
}

#[then("the refusal explains the pinned install needs a GPU without suggesting a preview")]
async fn assert_no_gpu_refusal_explains_pinned_install(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    assert!(
        output.contains("that pinned install needs a visible GPU on this host")
            && !output.contains("--dry-run"),
        "the advice should explain why the pinned install cannot be prepared:\n{output}"
    );
}

#[then("running `rocm diagnose` identifies the amdgpu blacklist on that host")]
async fn assert_diagnose_identifies_blacklisted_driver(world: &mut E2eWorld) {
    push_no_gpu_host_root(world);
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["diagnose", "--json"]);
    assert_eq!(rc, 0, "`rocm diagnose --json` failed:\n{stdout}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("invalid diagnose JSON ({e}):\n{stdout}"));
    let minimum = report["min_score_for_match"]
        .as_i64()
        .expect("match threshold");
    let findings = report["matched"].as_array().expect("matched findings");
    assert!(
        findings.iter().any(|finding| {
            finding["id"] == "fix-5-amdgpu-load"
                && finding["score"]
                    .as_i64()
                    .is_some_and(|score| score >= minimum)
                && finding["evidence"].as_array().is_some_and(|lines| {
                    lines.iter().any(|line| {
                        line.as_str()
                            .is_some_and(|text| text.contains("/etc/modprobe.d/no-amdgpu.conf"))
                    })
                })
        }),
        "`rocm diagnose` did not identify the fixture's amdgpu blacklist:\n{stdout}\n{stderr}"
    );
}

// ── The finding `rocm diagnose` ranks first, quoted in a no-GPU refusal ────
//
// ROCMAI-1850. The host is simulated, an empty `ROCM_CLI_TEST_HOST_ROOT`, rather
// than required, so the scenarios run on a runner with a GPU too: the empty root
// has no KFD node and no `/dev/dxg`, which reads as a Linux host with no AMD GPU
// that is not WSL2 whatever machine the suite is on.

/// The simulated host's root, kept under the scenario's isolated root.
fn no_gpu_host_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("no-gpu-host-root")
}

/// Hand the simulated host to the next `rocm` run: `run_rocm_with_scenario_env`
/// consumes the scenario's environment, so every run asks for it again.
fn push_no_gpu_host_root(world: &mut E2eWorld) {
    let root = no_gpu_host_root(world).into_os_string();
    world.command_env.push(("ROCM_CLI_TEST_HOST_ROOT", root));
}

#[given("a simulated Linux host that has no AMD GPU and is not WSL2")]
async fn simulated_host_without_a_gpu(world: &mut E2eWorld) {
    std::fs::create_dir_all(no_gpu_host_root(world)).expect("failed to create the host root");
    push_no_gpu_host_root(world);
}

#[given("a simulated Linux host with amdgpu blacklisted")]
async fn simulated_host_with_amdgpu_blacklisted(world: &mut E2eWorld) {
    simulated_host_without_a_gpu(world).await;
    let modprobe = no_gpu_host_root(world).join("etc/modprobe.d");
    std::fs::create_dir_all(&modprobe).expect("failed to create modprobe.d");
    std::fs::write(modprobe.join("no-amdgpu.conf"), "blacklist amdgpu\n")
        .expect("failed to write the amdgpu blacklist");
}

#[when("the user installs the SDK without naming a package family on that host")]
async fn user_installs_sdk_without_family_on_the_simulated_host(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["install", "sdk", "--dry-run"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The claim is that the quoted finding is the one `rocm diagnose` ranks first,
/// so the expected line is built from `rocm diagnose --json` on the same host,
/// never from a fixed id: the ranking is the catalog's to change. Its place is
/// the other half of the claim, after the pointer to the command and before the
/// family list. The prefix is `RANKED_FIRST_PREFIX` in
/// `apps/rocm/src/therock/no_gpu_cause.rs`.
#[then("the refusal quotes what `rocm diagnose` ranks first on that host")]
async fn assert_refusal_quotes_the_top_finding(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    push_no_gpu_host_root(world);
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["diagnose", "--json", "--top", "1"]);
    assert_eq!(rc, 0, "`rocm diagnose --json` failed:\n{stdout}\n{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("`rocm diagnose --json` is not JSON ({e}):\n{stdout}"));
    // The probe reads the machine the runner is on, and the empty host root does
    // not hide all of it: a lane's own host can leave `rocm diagnose` with only a
    // weak finding. With no established finding the refusal must quote nothing
    // (`render_top_cause` in `apps/rocm/src/therock/no_gpu_cause.rs`), so that
    // host is held to the other half of the claim instead of failing the step.
    if report["has_match"] != true {
        assert!(
            !output.contains("Ranked first by `rocm diagnose`"),
            "`rocm diagnose` established no finding, so the refusal must quote none:\n{output}\n{stdout}"
        );
        return;
    }
    let top = &report["matched"][0];
    let (id, title) = (
        top["id"].as_str().expect("the top finding has an id"),
        top["title"].as_str().expect("the top finding has a title"),
    );
    let mut expected = format!("Ranked first by `rocm diagnose`: {title} ({id})");
    if let Some(evidence) = top["evidence"][0].as_str() {
        use std::fmt::Write as _;
        let _ = write!(expected, "\n  - {evidence}");
    }
    let position = |needle: &str| {
        output
            .find(needle)
            .unwrap_or_else(|| panic!("the refusal lacks `{needle}`:\n{output}"))
    };
    let pointer = position("Run `rocm diagnose` to see what it finds");
    let quoted = position(&expected);
    assert!(
        pointer < quoted,
        "the quoted finding must follow the pointer to `rocm diagnose`:\n{output}"
    );
    if let Some(families) = output.find("Recognized families") {
        assert!(
            quoted < families,
            "the quoted finding must come before the family list:\n{output}"
        );
    }
}

/// A promise that something does not happen, which no happy-path test exercises:
/// the refusal is the whole answer. A piped run is how a script or CI sees it, so
/// this also shows the non-interactive path prints no prompt.
#[then("the refusal asked no question and still failed")]
async fn assert_refusal_asked_no_question(world: &mut E2eWorld) {
    let output = unsupported_family_attempt(world);
    assert!(
        world.cli_rc.is_some_and(|rc| rc != 0),
        "the install should have been refused:\n{output}"
    );
    assert!(
        !output.contains("[y/N]") && !output.contains("[Y/n]"),
        "the refusal should ask nothing:\n{output}"
    );
}
