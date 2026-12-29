// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Steps for `examine.feature`.
//!
//! Many scenarios plant a simulated host under `host-root` (`ROCM_CLI_TEST_HOST_ROOT`)
//! and stub probe tools such as `amd-smi` on `PATH`.

use std::path::PathBuf;

use cucumber::{given, then, when};

use crate::E2eWorld;

/// How many GPU entries the stub `amd-smi` describes.
///
/// Chosen for the size of the resulting JSON, not for realism: it serialises to
/// ~203KiB, comfortably past the ~64KiB pipe buffer whose overflow is the whole
/// premise of `examine-24`. A stub that printed a few hundred bytes would pass
/// against the defect.
const STUB_GPU_COUNT: usize = 1200;

/// The market name every GPU *after* the first carries. Deliberately not what
/// the assertions look for: see [`STUB_FIRST_GPU_MARKET_NAME`].
const STUB_MARKET_NAME: &str = "stub-accelerator";

/// The market name only GPU 0 carries, used by examine-25 and examine-26 to
/// prove the bounded note still quotes the *head* of what the probe printed.
///
/// Shared with the payload rather than written out again in the assertions: a
/// second copy would be free to stop matching the payload, and the check would
/// then pass on a note that kept nothing.
///
/// Unique to the first GPU, and that is what makes the assertion mean "head"
/// rather than merely "non-empty". The quote keeps the leading
/// `MAX_QUOTED_OUTPUT_CHARS` of the text, and GPU 0's object is far shorter
/// than that window. Were this value repeated across all `STUB_GPU_COUNT`
/// objects — as it was until this was measured — a quote that kept the tail,
/// or any middle window, would contain a copy too and satisfy the check just
/// as well, so the test would not distinguish the truncation it pins from one
/// that drops exactly the part a reader needs first.
///
/// "What the probe printed" is stderr when stderr is non-empty and stdout
/// otherwise, per `command_failure_detail` — not stdout unconditionally.
const STUB_FIRST_GPU_MARKET_NAME: &str = "stub-accelerator-gpu0";

/// The `e2e-test-hooks` seam that names the device node `rocm_core`'s `amd-smi`
/// pre-flight opens (EAI-8457).
///
/// Spelled out rather than imported: `rocm_core` exports it only to its own
/// crate, because a `pub` constant would read as an invitation for production
/// code to consult it. The harness has to agree with that string by hand, and
/// the scenario that points it at an absent path is what notices if it drifts:
/// it asserts the decline names *that* path, so a build that ignored the
/// variable would decline naming `/dev/kfd` and fail, rather than passing on a
/// gate that declined for the host's own reasons.
const KFD_DEVICE_SEAM: &str = "ROCM_E2E_KFD_DEVICE";

/// Where the `amd-smi` stub and its payload live inside the isolated root.
///
/// Derived rather than carried on the World so the Given and the When agree on
/// it without a field whose only purpose is this one scenario.
fn stub_bin_dir(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("amd-smi-stub")
}

/// The value of a `  <field>: <value>` line in a `rocm` command's plain output.
///
/// Shared with `runtime_steps`, which reads the same shape out of the `install
/// sdk` preview.
pub(crate) fn field_value<'a>(output: &'a str, field: &str) -> Option<&'a str> {
    output.lines().find_map(|line| {
        let (name, value) = line.trim().split_once(':')?;
        (name == field).then(|| value.trim())
    })
}

#[given("a machine with an AMD GPU")]
async fn setup_gpu_machine(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    assert!(
        field_value(&stdout, "detected_gfx_target").is_some_and(|target| target.starts_with("gfx")),
        "no AMD GPU target detected on this machine:\n{stdout}"
    );
}

#[given("a machine with a ROCm install that was not set up by the CLI")]
async fn setup_unmanaged_rocm(world: &mut E2eWorld) {
    world.plant_unmanaged_rocm();
}

#[given("the CLI is running in WSL")]
async fn setup_wsl_host(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    assert!(
        field_value(&stdout, "wsl").is_some_and(|value| value.eq_ignore_ascii_case("true")),
        "CLI did not detect WSL:\n{stdout}"
    );
}

#[when("the user asks for the version through every CLI surface")]
async fn user_asks_version(world: &mut E2eWorld) {
    world.cli_outputs = Some(
        [
            ["version"].as_slice(),
            ["--version"].as_slice(),
            ["-V"].as_slice(),
        ]
        .into_iter()
        .map(|args| crate::run_rocm(world, args).0)
        .collect(),
    );
}

#[when("the user asks the CLI and the supervisor for their versions")]
async fn user_asks_cli_and_supervisor_version(world: &mut E2eWorld) {
    let cli = crate::run_rocm(world, &["--version"]).0;
    let mut command = std::process::Command::new(crate::rocmd_binary());
    command.arg("--version");
    world.isolate_cmd(&mut command);
    let supervisor = command.output().expect("failed to run rocmd --version");
    assert!(
        supervisor.status.success(),
        "rocmd --version failed: {supervisor:?}"
    );
    world.cli_output = Some(cli);
    world.cli_other_output = Some(String::from_utf8_lossy(&supervisor.stdout).into_owned());
}

#[when("the user lists available engines")]
async fn user_lists_engines(world: &mut E2eWorld) {
    let (stdout, _, _) = crate::run_rocm(world, &["engines", "list"]);
    world.cli_output = Some(stdout);
}

#[when("the user inspects the system in full detail")]
async fn user_inspects_system(world: &mut E2eWorld) {
    // The exit code is recorded because `examine`'s contract is partly about it:
    // it reports whether the inspection ran, not whether it liked what it found.
    let (stdout, _, rc) = crate::run_rocm(world, &["examine", "--verbose"]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

#[when("the user asks for help")]
async fn user_asks_help(world: &mut E2eWorld) {
    // Consumes the terminal width a Given step recorded, if any.
    let (stdout, _, _) = crate::run_rocm_with_scenario_env(world, &["help"]);
    world.cli_output = Some(stdout);
}

#[given(expr = "a terminal {int} columns wide")]
async fn terminal_columns_wide(world: &mut E2eWorld, columns: usize) {
    // `COLUMNS` is what clap reads for the width when the output is a pipe, as it
    // is here; a real terminal reports its own size to the same effect.
    world
        .command_env
        .push(("COLUMNS", columns.to_string().into()));
}

/// The description column and the columns the command list's continuation lines
/// start at, read from the help of the current scenario.
fn command_list_layout(world: &E2eWorld) -> (usize, Vec<usize>, &str) {
    let help = world.cli_output.as_ref().expect("no help output");
    let (column, continuations) = e2e_cucumber::help_text::description_layout(help)
        .unwrap_or_else(|| panic!("the help has no command list:\n{help}"));
    (column, continuations, help)
}

#[then("some command descriptions continue on a second line")]
async fn some_help_descriptions_wrap(world: &mut E2eWorld) {
    // The longest command row is a little over 100 characters, so a terminal narrower
    // than that is sure to need a wrap. Without this the alignment Then would pass on
    // a help text that never wraps anything.
    let (_, continuations, help) = command_list_layout(world);
    assert!(
        !continuations.is_empty(),
        "no command description continued onto a second line:\n{help}"
    );
}

#[then("every continuation line is aligned under the description column")]
async fn help_descriptions_hang_under_the_description_column(world: &mut E2eWorld) {
    let (column, continuations, help) = command_list_layout(world);
    assert!(
        continuations.iter().all(|&indent| indent == column),
        "a description continues at a column other than {column}, where the descriptions \
         start; a continuation at column 0 reads as the start of another command. \
         Continuation columns: {continuations:?}\n{help}"
    );
}

#[then("no command description continues on a second line")]
async fn no_help_description_wraps(world: &mut E2eWorld) {
    let (_, continuations, help) = command_list_layout(world);
    assert!(
        continuations.is_empty(),
        "a description was wrapped although the terminal is wide enough for every row; \
         continuation columns: {continuations:?}\n{help}"
    );
}

#[then(expr = "no line of the help is wider than {int} columns")]
async fn help_fits_the_terminal(world: &mut E2eWorld, columns: usize) {
    let help = world.cli_output.as_ref().expect("no help output");
    let too_wide: Vec<&str> = help
        .lines()
        .filter(|line| line.chars().count() > columns)
        .collect();
    assert!(
        too_wide.is_empty(),
        "help lines wider than a {columns}-column terminal: {too_wide:#?}"
    );
}

#[when("the user previews the driver install plan")]
async fn user_previews_driver_install_plan(world: &mut E2eWorld) {
    // `--dry-run` renders the plan and returns before touching the system, so
    // this is safe to run on any Linux host including the no-GPU mock lane.
    let (stdout, _, rc) = crate::run_rocm(world, &["install", "driver", "--dry-run"]);
    world.cli_output = Some(stdout);
    world.cli_rc = Some(rc);
}

/// The leading version `rocm version` must print for a resolved `reference`,
/// derived here from the ref alone rather than read back from the binary, so a
/// build that reports the wrong version for its ref fails instead of agreeing
/// with itself. Mirrors `release_version` in `build-support/version.rs`: an exact
/// `vX.Y.Z` tag, with an optional non-empty pre-release (`-rc.1`) or build
/// (`+meta`) suffix of ASCII letters, digits, `.`, `-` and `+`, and at most 64
/// characters after the `v` (`RELEASE_TAG_PATTERN` and
/// `RELEASE_VERSION_MAX_LEN` there), is that version without its leading `v`; any other
/// resolved ref (`main`, a feature branch, `vllm`, `v0.2`) is `0.0.0-dev`.
/// The `unknown` ref is not covered: both callers reject it first. A nightly is
/// not modelled either: its version comes from the highest `v*` tag, and only
/// the two "Build release binaries" steps of nightly.yml set
/// `ROCM_CLI_NIGHTLY_DATE`, so no binary this harness builds is a nightly.
pub(crate) fn expected_leading_version(reference: &str) -> &str {
    const NON_RELEASE: &str = "0.0.0-dev";
    let Some(rest) = reference.strip_prefix('v') else {
        return NON_RELEASE;
    };
    if rest.len() > 64 {
        return NON_RELEASE;
    }
    let core = match rest.split_once(['-', '+']) {
        Some((core, suffix))
            if !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+')) =>
        {
            core
        }
        Some(_) => return NON_RELEASE,
        None => rest,
    };
    let components: Vec<&str> = core.split('.').collect();
    let is_release = components.len() == 3
        && components
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()));
    if is_release { rest } else { NON_RELEASE }
}

#[then("matching traceable version strings are returned")]
async fn assert_version_returned(world: &mut E2eWorld) {
    let outputs = world.cli_outputs.as_ref().expect("no commands were run");
    assert_eq!(outputs.len(), 3, "expected all three version surfaces");
    let (version_output, flag_outputs) = outputs.split_first().expect("three version surfaces");
    assert!(
        flag_outputs.windows(2).all(|pair| pair[0] == pair[1]),
        "-V/--version returned different output: {flag_outputs:?}"
    );

    // `rocm version` additionally reports the active ROCm SDK and GPU driver,
    // so only its first line -- the same traceable build string -- has to
    // match `-V`/`--version`.
    let version_first_line = version_output.lines().next().unwrap_or_default();
    assert_eq!(
        version_first_line,
        flag_outputs[0].trim(),
        "`rocm version`'s build line does not match `-V`/`--version`: {outputs:?}"
    );

    let output = version_first_line.trim();
    let parsed = output
        .strip_prefix("rocm-cli ")
        .and_then(|value| value.strip_suffix(')'))
        .and_then(|value| value.split_once(" ("))
        .and_then(|(version, rest)| {
            rest.split_once(", commit ")
                .and_then(|(labelled_ref, hash)| {
                    labelled_ref
                        .split_once(' ')
                        .map(|(kind, reference)| (version, kind, reference, hash))
                })
        });
    let Some((version, kind, reference, hash)) = parsed else {
        panic!("expected 'rocm-cli <version> (<kind> <ref>, commit <hash>)': {output}");
    };
    assert!(!version.is_empty(), "version is empty: {output}");
    assert!(!reference.is_empty(), "version ref is empty: {output}");
    assert_ne!(
        reference, "unknown",
        "version ref did not resolve: {output}"
    );
    assert!(
        !hash.is_empty() && hash.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "version hash is not hexadecimal: {output}"
    );
    assert_eq!(
        version,
        expected_leading_version(reference),
        "the leading version does not follow from the ref: {output}"
    );
    // Each name in the string is labelled with what it is: a release version
    // reads `tag`, any other resolved ref `branch`.
    let expected_kind = if expected_leading_version(reference) == "0.0.0-dev" {
        "branch"
    } else {
        "tag"
    };
    assert_eq!(
        kind, expected_kind,
        "the ref {reference:?} is labelled {kind:?}: {output}"
    );

    // `rocm version`'s own two lines beyond the build string. Both are printed
    // unconditionally (either the detected value or a "not detected"/"unmanaged"
    // variant), so their presence -- not their value, which depends on the host
    // -- is what this surface promises.
    assert!(
        version_output
            .lines()
            .any(|line| line.starts_with("ROCm SDK:")),
        "`rocm version` did not report the ROCm SDK line:\n{version_output}"
    );
    assert!(
        version_output
            .lines()
            .any(|line| line.starts_with("GPU driver:")),
        "`rocm version` did not report the GPU driver line:\n{version_output}"
    );
}

#[then("the supervisor reports the version string the CLI reports")]
async fn assert_supervisor_version_matches_cli(world: &mut E2eWorld) {
    let cli = world.cli_output.as_ref().expect("no CLI version was read");
    let supervisor = world
        .cli_other_output
        .as_ref()
        .expect("no supervisor version was read");
    let cli_version = cli
        .trim()
        .strip_prefix("rocm-cli ")
        .unwrap_or_else(|| panic!("unexpected `rocm --version` output: {cli}"));
    assert_eq!(
        supervisor.trim().strip_prefix("rocmd "),
        Some(cli_version),
        "rocmd --version does not report the CLI's version `{cli_version}`: {supervisor}"
    );
}

#[when("a tool-using client calls the examine tool through the supervisor")]
async fn client_calls_supervisor_examine_tool(world: &mut E2eWorld) {
    let mut command = std::process::Command::new(crate::rocmd_binary());
    command.args(["mcp-call", "examine"]);
    world.isolate_cmd(&mut command);
    let output = command
        .output()
        .expect("failed to run rocmd mcp-call examine");
    world.cli_rc = output.status.code();
    world.cli_output = Some(String::from_utf8_lossy(&output.stdout).into_owned());
    world.cli_other_output = Some(String::from_utf8_lossy(&output.stderr).into_owned());
}

#[then("the supervisor answers with the full report and no error")]
async fn assert_supervisor_examine_tool_answers_with_the_report(world: &mut E2eWorld) {
    let stdout = world.cli_output.as_ref().expect("no tool call was made");
    let stderr = world.cli_other_output.as_deref().unwrap_or_default();
    assert_eq!(
        world.cli_rc,
        Some(0),
        "rocmd mcp-call examine failed:\n{stdout}\n{stderr}"
    );
    let reply: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("the tool reply is not JSON ({error}):\n{stdout}"));
    let text = reply["content"][0]["text"].as_str().unwrap_or_default();
    assert_eq!(
        reply["isError"],
        serde_json::Value::Bool(false),
        "the examine tool reported an error instead of the report:\n{text}"
    );
    // `driver_status` is a line only the full report has, and the key a client
    // reads the driver from, so an answer without it is not the report.
    assert!(
        field_value(text, "driver_status").is_some(),
        "the examine tool's text is not the CLI's full report:\n{text}"
    );
}

#[then("the plan's repo version is a concrete version, not a shell placeholder")]
async fn assert_driver_plan_repo_version_resolved(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let repo_version = field_value(output, "repo_version")
        .unwrap_or_else(|| panic!("no repo_version line in driver install plan:\n{output}"));
    assert!(
        !repo_version.contains("${"),
        "repo_version still shows an unresolved shell placeholder: {repo_version:?}\n{output}"
    );
    // The default, unoverridden value is the literal "latest" (ROCM_CLI_AMDGPU_DRIVER_VERSION
    // is unset on a normal test host) -- not a numeric ROCm version -- so only
    // non-empty and metacharacter-safe are asserted here, matching the same
    // filter build_driver_install_plan_at applies before this value ever reaches
    // a single-quoted shell command.
    assert!(!repo_version.is_empty(), "repo_version is empty:\n{output}");
    assert!(
        repo_version
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
        "repo_version is not a concrete version string: {repo_version:?}\n{output}"
    );
}

#[then("the subcommands are listed in alphabetical order")]
async fn assert_subcommands_alphabetical(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no help output");
    // The name each row of the `Commands:` block starts with, not the first word of
    // a wrapped description line. Exclude the clap-appended `help` subcommand,
    // which is conventionally listed last.
    let names: Vec<String> = e2e_cucumber::help_text::listed_commands(output)
        .into_iter()
        .filter(|name| name != "help")
        .collect();
    assert!(
        names.len() > 1,
        "could not parse subcommands from help output:\n{output}"
    );
    let mut sorted = names.clone();
    sorted.sort();
    assert!(
        names == sorted,
        "subcommands are not in alphabetical order.\nactual: {names:?}\nsorted: {sorted:?}"
    );
}

#[then("the inspection names the engine this host serves on by default")]
async fn assert_host_default_engine_reported(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let Some(reported) = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("default_engine:"))
        .map(str::trim)
    else {
        panic!("no default_engine line in examine output:\n{output}");
    };

    // Independently derived by the harness from the GPU family + OS (see
    // `capability::effective_serve_engine`), NOT read back out of `examine` — so
    // a product that reports a constant fails here rather than agreeing with
    // itself.
    let expected = &e2e_cucumber::capability::host_capability().effective_serve_engine;
    assert_eq!(
        reported, expected,
        "examine reports '{reported}' as the default engine, but this host serves on \
         '{expected}':\n{output}"
    );

    // The same value must appear in the engine inventory block, which is what the
    // `*` primary marker follows — the two used to be able to disagree.
    assert!(
        output
            .lines()
            .any(|line| line.trim() == format!("effective_default_engine: {expected}")),
        "engine_inventory did not report '{expected}' as the effective default:\n{output}"
    );
}

#[then("all supported engines are listed")]
async fn assert_all_engines_listed(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    for engine in ["lemonade", "vllm", "aim"] {
        assert!(
            output.contains(engine),
            "engine '{engine}' not found in:\n{output}"
        );
    }
}

#[then("the engine listing explains the default-engine marker")]
async fn engine_listing_explains_default_marker(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("legend: * = default engine"),
        "expected the default-engine marker legend, got:\n{output}"
    );
}

#[then("the host's default engine is marked in the listing")]
async fn host_default_engine_marked_in_listing(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let expected = &e2e_cucumber::capability::host_capability().effective_serve_engine;
    assert!(
        output.contains(&format!("* {expected}")),
        "expected '{expected}' marked as the default engine, got:\n{output}"
    );
}

#[then("the inspection explains the default-engine marker")]
async fn inspection_explains_default_marker(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("legend: * = default engine"),
        "expected the default-engine marker legend in examine output, got:\n{output}"
    );
}

#[then("the host's default engine is marked in the inspection's engine inventory")]
async fn host_default_engine_marked_in_inspection(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let expected = &e2e_cucumber::capability::host_capability().effective_serve_engine;
    assert!(
        output.contains(&format!("  * {expected} ")),
        "expected '{expected}' marked as the default engine in engine_inventory, got:\n{output}"
    );
}

#[then("the inspection reports Linux as the operating system")]
async fn assert_linux_host(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert_eq!(
        field_value(output, "os"),
        Some("linux"),
        "expected Linux in examine output:\n{output}"
    );
}

#[then("the inspection reports that the host is WSL")]
async fn assert_wsl_host(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert_eq!(
        field_value(output, "wsl"),
        Some("true"),
        "expected WSL in examine output:\n{output}"
    );
}

#[then("the inspection reports which GPU is installed")]
async fn assert_gpu_detected(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("detected_gfx_target:"),
        "no GPU target in examine output:\n{output}"
    );
    let gfx = output
        .lines()
        .find(|l| l.contains("detected_gfx_target:"))
        .and_then(|l| l.split(':').nth(1))
        .map_or("", str::trim);
    assert!(
        gfx.starts_with("gfx"),
        "GPU target does not start with 'gfx': {gfx}"
    );
}

#[then("the inspection reports that the driver is available")]
async fn assert_driver_available(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("amdgpu") || output.contains("driver_status"),
        "driver status not found in examine output:\n{output}"
    );
}

#[then("the inspection reports the install as pre-existing")]
async fn assert_rocm_unmanaged(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert_eq!(
        field_value(output, "legacy_rocm_status"),
        Some("detected_unmanaged"),
        "expected unmanaged ROCm status:\n{output}"
    );
}

/// Both forms of one inspection of the planted machine. The scenario's fixture is
/// handed to one `rocm` run only, so it is handed to the second again: the full
/// detail stays in `cli_output` for the usual steps, the machine-readable form
/// goes in `cli_other_output`.
#[when("the user inspects that machine both in full detail and for scripting")]
async fn user_inspects_planted_machine_both_ways(world: &mut E2eWorld) {
    let env = world.save_scenario_env();
    let dir = world.command_dir.clone();
    let (text, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--verbose"]);
    world.restore_scenario_env(env);
    world.command_dir = dir;
    let (json, _, _) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(text);
    world.cli_other_output = Some(json);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The machine-readable inspection lists the repository files it read under the
/// simulated host root, so this shows the probe saw the planted repository
/// rather than assuming it did.
#[then("the inspection shows it saw AMD's driver repository")]
async fn assert_saw_amd_driver_repository(world: &mut E2eWorld) {
    let output = world
        .cli_other_output
        .as_ref()
        .expect("no machine-readable inspection was run");
    let json: serde_json::Value = serde_json::from_str(output)
        .unwrap_or_else(|e| panic!("`examine --json` did not emit valid JSON ({e}):\n{output}"));
    let seen: Vec<&str> = json
        .get("rocm_repos_seen")
        .and_then(serde_json::Value::as_array)
        .map(|files| files.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    assert!(
        seen.contains(&"/etc/apt/sources.list.d/amdgpu.list"),
        "the planted driver repository was not seen: {seen:?}\n{json:#}"
    );
}

/// The machine-readable inspection's install method for the planted machine: the
/// AMD driver repository was seen, so the method is the repository's, as it was
/// before distribution SDKs were detected, which keeps what `rocm diagnose` does
/// on such a host unchanged.
#[then("the inspection labels the install as AMD's repository install, as it always has")]
async fn assert_install_method_is_repo_native(world: &mut E2eWorld) {
    let output = world
        .cli_other_output
        .as_ref()
        .expect("no machine-readable inspection was run");
    let json: serde_json::Value = serde_json::from_str(output)
        .unwrap_or_else(|e| panic!("`examine --json` did not emit valid JSON ({e}):\n{output}"));
    let method = json
        .get("rocm_install_method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    assert_eq!(
        method, "repo-native",
        "a host with AMD's driver repository keeps its repo-native label:\n{json:#}"
    );
}

#[then("the inspection names that install's version")]
async fn assert_reports_legacy_version(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    // `plant_unmanaged_rocm` writes `.info/version` containing this. The resolver
    // establishes the version already; the report used to name a path but never
    // a version, so a machine with ROCm installed could not tell you which.
    assert!(
        output.contains("legacy_rocm_version: 6.0.0"),
        "the pre-existing install's version must be reported:\n{output}"
    );
}

/// Whether the summary greets the machine with the bare "no installs" line.
fn says_nothing_installed(output: &str) -> bool {
    output
        .lines()
        .any(|line| line.trim() == "No ROCm installs saved yet")
}

#[then("the inspection does not claim nothing is installed")]
async fn assert_does_not_claim_empty(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    // The summary line counted only CLI-managed runtimes, so a machine with ROCm
    // already installed was greeted with a bare "No ROCm installs saved yet".
    assert!(
        !says_nothing_installed(output),
        "an install was detected, so the summary must not say there is none:\n{output}"
    );
}

#[then("the inspection suggests setting up a CLI-managed install")]
async fn assert_suggests_managed_runtime(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("rocm install sdk"),
        "expected guidance to install sdk:\n{output}"
    );
}

// ── A ROCm Core SDK installed from the distribution's packages ─────

/// What one distribution's ROCm Core package looks like to its package manager.
struct InBoxSdk {
    /// `ID` and `VERSION_ID` of the planted `os-release`.
    os_id: &'static str,
    os_version: &'static str,
    /// The package's own version string, as the package manager records it.
    package_version: &'static str,
    /// The ROCm release that version names.
    rocm_version: &'static str,
    /// `dpkg` keeps a text record the CLI reads; `rpm` keeps a database, so its
    /// answer comes from a stand-in `rpm` on `PATH`.
    family: PackageFamily,
}

#[derive(Clone, Copy)]
enum PackageFamily {
    Dpkg,
    Rpm,
}

/// The ROCm Core package each distribution ships, and the version its archive
/// carries: Ubuntu's `librocm-core1` 7.1.0 (26.04), Debian's 7.2.4 (experimental
/// only at the time of writing), Fedora's `rocm-core` 7.1.1 (44) and EPEL 10's
/// 7.2.2, which is how RHEL 10 gets it.
fn in_box_sdk_for(distro: &str) -> InBoxSdk {
    match distro {
        "Ubuntu" => InBoxSdk {
            os_id: "ubuntu",
            os_version: "26.04",
            package_version: "7.1.0-0ubuntu1",
            rocm_version: "7.1.0",
            family: PackageFamily::Dpkg,
        },
        "Debian" => InBoxSdk {
            os_id: "debian",
            os_version: "13",
            package_version: "7.2.4-1~exp1",
            rocm_version: "7.2.4",
            family: PackageFamily::Dpkg,
        },
        "RHEL" => InBoxSdk {
            os_id: "rhel",
            os_version: "10.1",
            package_version: "7.2.2",
            rocm_version: "7.2.2",
            family: PackageFamily::Rpm,
        },
        "Fedora" => InBoxSdk {
            os_id: "fedora",
            os_version: "44",
            package_version: "7.1.1",
            rocm_version: "7.1.1",
            family: PackageFamily::Rpm,
        },
        other => panic!("no simulated in-box SDK for {other}"),
    }
}

/// A `dpkg` status stanza for an installed package.
fn dpkg_stanza(package: &str, version: &str) -> String {
    format!(
        "Package: {package}\nStatus: install ok installed\nPriority: optional\n\
         Section: libs\nArchitecture: amd64\nVersion: {version}\n\
         Description: simulated package\n\n"
    )
}

/// Plant a simulated host root for `os_id`/`os_version` whose package manager has
/// recorded `rocm_core` (a package name and version) as installed, or nothing
/// ROCm at all, and hand the root to the next `rocm` invocation.
///
/// A `lsmod` that names no `amdgpu` module goes first on `PATH` so the driver
/// answer is the same on every runner.
fn plant_package_record(
    world: &mut E2eWorld,
    os_id: &str,
    os_version: &str,
    family: PackageFamily,
    rocm_core: Option<(&str, &str, &str)>,
) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(root.join("etc")).expect("failed to create planted /etc");
    std::fs::write(
        root.join("etc").join("os-release"),
        format!("ID={os_id}\nVERSION_ID=\"{os_version}\"\n"),
    )
    .expect("failed to write planted os-release");
    let mut executables = vec![(
        "lsmod",
        "#!/bin/sh\nprintf 'Module Size Used by\\nsnd 1 0\\n'\n".to_owned(),
    )];
    match family {
        PackageFamily::Dpkg => {
            let dir = root.join("var/lib/dpkg");
            std::fs::create_dir_all(&dir).expect("failed to create planted dpkg dir");
            let mut status = dpkg_stanza("coreutils", "9.4-3ubuntu6");
            if let Some((package, version, _vendor)) = rocm_core {
                status.push_str(&dpkg_stanza(package, version));
            }
            std::fs::write(dir.join("status"), status).expect("failed to write dpkg status");
            // A dpkg host's `rpm`, where the runner has one, is not this host's: the
            // detector asks `rpm` when the dpkg record names no SDK, and a runner
            // with a distribution `rocm-core` would otherwise give this machine one.
            executables.push((
                "rpm",
                "#!/bin/sh\nfor last; do :; done\necho \"package $last is not installed\"\nexit 1\n"
                    .to_owned(),
            ));
        }
        PackageFamily::Rpm => {
            // The query the CLI makes: `rpm -q --qf '%{NAME} %{VERSION} %{VENDOR}\n'
            // <package>`. The stand-in names the vendor only where the format asks for
            // it, as the real `rpm` does.
            let answer = rocm_core.map_or_else(
                || "echo \"package $last is not installed\"; exit 1".to_owned(),
                |(package, version, vendor)| {
                    format!(
                        "if [ \"$last\" = \"{package}\" ]; then\n\
                         case \"$fmt\" in *'%{{VENDOR}}'*) echo \"{package} {version} {vendor}\";; *) echo \"{package} {version}\";; esac\n\
                         exit 0\nfi\n\
                         echo \"package $last is not installed\"; exit 1"
                    )
                },
            );
            executables.push((
                "rpm",
                format!(
                    "#!/bin/sh\nfmt=''; prev=''\nfor last; do\n  \
                     if [ \"$prev\" = \"--qf\" ]; then fmt=\"$last\"; fi\n  prev=\"$last\"\ndone\n{answer}\n"
                ),
            ));
        }
    }
    let executables: Vec<(&str, &str)> = executables
        .iter()
        .map(|(name, script)| (*name, script.as_str()))
        .collect();
    put_fake_executables_on_path(world, &executables);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
}

/// Shared with `diagnose_steps`, which runs the same fixture through
/// `rocm diagnose`.
#[given(
    expr = "a(n) {word} machine with the ROCm Core SDK installed from its distribution packages"
)]
pub(crate) async fn setup_in_box_sdk(world: &mut E2eWorld, distro: String) {
    let sdk = in_box_sdk_for(&distro);
    let package = match sdk.family {
        PackageFamily::Dpkg => "librocm-core1",
        PackageFamily::Rpm => "rocm-core",
    };
    plant_package_record(
        world,
        sdk.os_id,
        sdk.os_version,
        sdk.family,
        // Fedora's own packages, and EPEL's, carry the Fedora Project as vendor.
        Some((package, sdk.package_version, "Fedora Project")),
    );
    world.in_box_sdk_version = Some(sdk.rocm_version.to_owned());
}

/// The distribution's package is installed but its version does not read as a ROCm
/// release.
#[given("an Ubuntu machine with a ROCm Core package whose version cannot be read")]
async fn setup_in_box_sdk_with_unreadable_version(world: &mut E2eWorld) {
    plant_package_record(
        world,
        "ubuntu",
        "26.04",
        PackageFamily::Dpkg,
        Some(("librocm-core1", "unreleased", "Fedora Project")),
    );
}

/// AMD's own `rocm-core` on an rpm host: the package name is the distribution's,
/// the vendor is not.
#[given("a RHEL machine with the ROCm Core package installed from AMD's repository")]
async fn setup_amd_rocm_core_package(world: &mut E2eWorld) {
    let sdk = in_box_sdk_for("RHEL");
    plant_package_record(
        world,
        sdk.os_id,
        sdk.os_version,
        sdk.family,
        Some((
            "rocm-core",
            sdk.package_version,
            "Advanced Micro Devices, Inc.",
        )),
    );
}

/// A driver repository file in the simulated host's `/etc`. It says AMD's driver
/// repository is configured; it does not say whose ROCm Core package is installed.
#[given("the machine has AMD's driver repository configured")]
async fn setup_amd_driver_repository(world: &mut E2eWorld) {
    let dir = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root/etc/apt/sources.list.d");
    std::fs::create_dir_all(&dir).expect("failed to create planted apt dir");
    std::fs::write(
        dir.join("amdgpu.list"),
        "deb [signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/amdgpu/latest/ubuntu noble main\n",
    )
    .expect("failed to write planted amdgpu.list");
}

#[given("the machine also has a ROCm install that was not set up by the CLI")]
async fn setup_path_install_beside_package(world: &mut E2eWorld) {
    world.plant_unmanaged_rocm();
}

#[given("a machine with no ROCm Core SDK installed")]
async fn setup_no_sdk(world: &mut E2eWorld) {
    plant_package_record(world, "ubuntu", "26.04", PackageFamily::Dpkg, None);
}

#[then("the inspection reports the SDK as installed from the distribution")]
async fn assert_reports_distro_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let version = world
        .in_box_sdk_version
        .as_deref()
        .expect("no distribution SDK was planted");
    // The summary line and the report's own field must both say where it came from.
    assert!(
        output.contains(&format!("ROCm {version} installed from the distribution")),
        "the summary must say the SDK is installed from the distribution:\n{output}"
    );
    assert!(
        field_value(output, "distro_rocm").is_some_and(|value| value.starts_with(version)),
        "the report's distro_rocm field must name the SDK:\n{output}"
    );
}

#[then("the inspection shows the SDK's version")]
async fn assert_shows_distro_sdk_version(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let version = world
        .in_box_sdk_version
        .as_deref()
        .expect("no distribution SDK was planted");
    assert_eq!(
        field_value(output, "legacy_rocm_version"),
        Some(version),
        "the SDK's version must be the one in the package record:\n{output}"
    );
}

#[then("the inspection reports no SDK")]
async fn assert_reports_no_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert_eq!(
        field_value(output, "legacy_rocm_status"),
        Some("not_detected"),
        "no SDK is installed:\n{output}"
    );
    assert_eq!(
        field_value(output, "distro_rocm"),
        Some("<none>"),
        "no distribution SDK is installed:\n{output}"
    );
}

#[then("the inspection reports that nothing is installed")]
async fn assert_reports_nothing_installed(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        says_nothing_installed(output),
        "a machine with no SDK must still be told so:\n{output}"
    );
}

/// `rocm version` on the planted machine, with the same fixture the examination
/// scenarios use.
#[when("the user asks that machine for its versions")]
async fn user_asks_planted_machine_for_versions(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["version"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the inspection reports the distribution's SDK without a version")]
async fn assert_reports_unversioned_distro_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("ROCm installed from the distribution"),
        "the summary must say the SDK is installed from the distribution:\n{output}"
    );
    assert!(
        field_value(output, "legacy_rocm_version") == Some("<unknown>"),
        "no version can be named:\n{output}"
    );
}

#[then("the version output names the distribution's SDK and says its version is unknown")]
async fn assert_version_names_unversioned_distro_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert_eq!(
        output.lines().find(|line| line.starts_with("ROCm SDK:")),
        Some("ROCm SDK: installed from the distribution (version unknown)"),
        "`rocm version` must report the unversioned distribution SDK:\n{output}"
    );
}

#[given("a ready managed ROCm runtime is active")]
async fn setup_active_managed_runtime(world: &mut E2eWorld) {
    crate::e2e::comfyui_steps::plant_active_ready_runtime(world);
    // The planted runtime would otherwise make the run look up updates.
    crate::e2e::comfyui_steps::disable_startup_update_check(world);
}

#[when("the user asks in plain words what ROCm is installed")]
async fn user_asks_in_plain_words(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["what ROCm is installed on this machine?"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the answer says the managed runtime is in use and not the distribution's SDK")]
async fn assert_answer_separates_runtime_from_distro_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("ROCm/TheRock: installed and active for ROCm CLI"),
        "the managed runtime must be reported as active:\n{output}"
    );
    assert!(
        output.contains("not the distribution-packaged ROCm SDK on this host"),
        "the answer must separate the managed runtime from the distribution's SDK:\n{output}"
    );
}

#[then("the version output names the SDK and its version as installed from the distribution")]
async fn assert_version_names_distro_sdk(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let version = world
        .in_box_sdk_version
        .as_deref()
        .expect("no distribution SDK was planted");
    assert_eq!(
        output.lines().find(|line| line.starts_with("ROCm SDK:")),
        Some(format!("ROCm SDK: {version} (installed from the distribution)").as_str()),
        "`rocm version` must report the distribution's SDK:\n{output}"
    );
}

#[given("the machine also has a ROCm install whose version cannot be read")]
async fn setup_path_install_with_no_version(world: &mut E2eWorld) {
    world.plant_unmanaged_rocm();
    let root = world.legacy_rocm_path.clone().expect("no install planted");
    // The directory name must carry no `rocm-X.Y` version, or the resolver would
    // read one from it and the install would not be unversioned.
    assert!(
        !root
            .file_name()
            .is_some_and(|name| name.to_string_lossy().contains("rocm-"))
    );
    std::fs::write(root.join(".info").join("version"), "").expect("empty the version marker");
}

#[then("the version output names both the pre-existing install and the distribution's SDK")]
async fn assert_version_names_both(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let version = world
        .in_box_sdk_version
        .as_deref()
        .expect("no distribution SDK was planted");
    let line = output
        .lines()
        .find(|line| line.starts_with("ROCm SDK:"))
        .unwrap_or_default();
    assert!(
        line.starts_with("ROCm SDK: 6.0.0 (unmanaged install at ")
            && line.ends_with(&format!("); {version} (installed from the distribution)")),
        "`rocm version` must name both installs:\n{output}"
    );
}

#[then("the version output names the install and says its version is unknown")]
async fn assert_version_names_unversioned_install(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = output
        .lines()
        .find(|line| line.starts_with("ROCm SDK:"))
        .unwrap_or_default();
    assert!(
        line.starts_with("ROCm SDK: unmanaged install at ") && line.ends_with("(version unknown)"),
        "`rocm version` must name an install whose version is unknown:\n{output}"
    );
}

// ── Machine-readable inspection ────────────────────────────────────

/// The verdict field `examine --json` carries, and the one the harness's own
/// capability probe and the ROCm Doctor skill both read. Asserting the field is
/// present and non-empty — rather than pinning a value — keeps this a contract
/// test: the set of verdicts is host-dependent and grows over time.
const VERDICT_FIELD: &str = "status";

fn parsed_json(world: &E2eWorld) -> serde_json::Value {
    let output = world.cli_output.as_ref().expect("no command was run");
    parse_examine_json(output)
}

/// The JSON `rocm examine --json` printed, for a step that holds the output as a
/// string instead of in `cli_output`.
fn parse_examine_json(output: &str) -> serde_json::Value {
    serde_json::from_str(output)
        .unwrap_or_else(|e| panic!("`examine --json` did not emit valid JSON ({e}):\n{output}"))
}

#[then("the inspection reports a current install-method name")]
async fn assert_install_method_is_current(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let method = json
        .get("rocm_install_method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    // `probe_rocm_install` used to name these "amdgpu-install" and
    // "tarball-or-other"; a whitelist (rather than pinning one value) is what
    // keeps this hermetic across hosts -- which branch actually fires here
    // depends on this machine's real /etc/apt (etc.) ROCm repo markers, not
    // just on the CLI-managed install this scenario plants, so a host that
    // happens to have a real ROCm repo configured (this includes some
    // developer machines and self-hosted GPU runners, not just a clean mock
    // lane) legitimately resolves to "repo-native" instead of
    // "runfile-or-tarball". Either current name passing and either retired
    // name failing is exactly the coverage a revert of the rename needs.
    // "zypper" is excluded: `probe_rocm_install` reports SUSE via its `rpm -q`
    // branch, so it always yields "dnf", never "zypper". "none" is excluded
    // too: this scenario plants an install, so "none" would mean the planted
    // install went undetected, which is the regression this scenario exists
    // to catch, not a value it should tolerate.
    assert!(
        matches!(method, "apt" | "dnf" | "repo-native" | "runfile-or-tarball"),
        "expected a current rocm_install_method name, got {method:?}: {json}"
    );
}

#[when("the user inspects the system both in full detail and for scripting")]
async fn user_inspects_both_ways(world: &mut E2eWorld) {
    let (human, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    let (json, _, rc) = crate::run_rocm(world, &["examine", "--json"]);
    // Both are needed by the comparison step. The human form is a second
    // command's output, so it goes in `cli_other_output`, not the stderr slot.
    world.cli_other_output = Some(human);
    world.cli_output = Some(json);
    world.cli_rc = Some(rc);
}

/// The runtime key config names as active while the registry holds nothing.
const FORGOTTEN_RUNTIME_KEY: &str = "release-tarball-gfx942";

/// Where the `Given` plants that folder, recomputed rather than carried on the
/// World: it is a pure function of the scenario's isolated root, so a field
/// would only be a second place for it to be wrong.
fn planted_setup_runtime_root(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("setup-runtime")
}

#[given("the active runtime is a nightly runtime installed for one exact GPU")]
async fn active_runtime_is_nightly_exact_target(world: &mut E2eWorld) {
    use super::runtime_lifecycle_steps::{
        NIGHTLY_EXACT_TARGET_KEY, plant_nightly_exact_target_runtime,
    };
    plant_nightly_exact_target_runtime(world);
    // Black-box: plain JSON matching the CLI's on-disk config schema; every
    // other field defaults. `examine` reads the active runtime from here.
    let config_dir = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("config");
    std::fs::create_dir_all(&config_dir).expect("failed to create config dir");
    let config = serde_json::json!({ "active_runtime_key": NIGHTLY_EXACT_TARGET_KEY });
    std::fs::write(
        config_dir.join("config.json"),
        serde_json::to_string_pretty(&config).expect("failed to serialize config"),
    )
    .expect("failed to write config");
}

#[then(
    "the runtime state names the channel, package source, source layout and exact GPU target that runtime was installed from"
)]
async fn runtime_state_names_active_provenance(world: &mut E2eWorld) {
    use super::runtime_lifecycle_steps::{
        NIGHTLY_DEVICE_TARGET, NIGHTLY_SOURCE, NIGHTLY_SOURCE_LAYOUT,
    };
    let out = world.cli_output.clone().unwrap_or_default();
    for (field, expected) in [
        ("active_runtime_channel", "nightly"),
        ("active_runtime_source", NIGHTLY_SOURCE),
        (
            "active_runtime_source_layout_generation",
            NIGHTLY_SOURCE_LAYOUT,
        ),
        ("active_runtime_device_target", NIGHTLY_DEVICE_TARGET),
    ] {
        assert_eq!(
            field_value(&out, field),
            Some(expected),
            "examine must report {field} for the active runtime:\n{out}"
        );
    }
}

#[given("setup names a runtime folder the registry has forgotten")]
async fn setup_names_folder_registry_forgot(world: &mut E2eWorld) {
    let root = world.isolated_root.as_ref().expect("no isolated root");
    let install_root = planted_setup_runtime_root(world);
    std::fs::create_dir_all(&install_root).expect("failed to create setup runtime root");
    std::fs::write(install_root.join("payload.txt"), "payload")
        .expect("failed to write runtime payload");
    // The install tree's own copy of its manifest. This is what makes the
    // registry entry recoverable, so planting it is what makes the scenario's
    // ordering load-bearing: run the text form first and
    // `recover_setup_runtime_registration` re-files this into the registry,
    // after which `--json` can resolve `active_runtime_root` without having
    // earned it. Without this file recovery bails and both orders agree.
    let manifest = serde_json::json!({
        "runtime_key": FORGOTTEN_RUNTIME_KEY,
        // `:` is safe in a field value; only the registry filename comes from
        // `runtime_key`.
        "runtime_id": "therock-release:gfx942",
        "channel": "release",
        "format": "tarball",
        "family": "gfx942",
        "family_source": "manual",
        "version": "1.0.0",
        "install_root": install_root,
        "selected_artifact_url": "https://example.invalid/release-tarball-gfx942.tar.gz",
        "installed_at_unix_ms": 1_700_000_000_000u64,
    });
    std::fs::write(
        install_root.join(".rocm-cli-runtime.json"),
        serde_json::to_string_pretty(&manifest).expect("failed to serialize runtime manifest"),
    )
    .expect("failed to write local runtime manifest");
    // Black-box: plain JSON matching the CLI's on-disk config schema, not a
    // typed import from the crates. Every field defaults, so naming these two
    // is enough. The isolated registry starts empty, which IS the state under
    // test.
    let config = serde_json::json!({
        "active_runtime_key": FORGOTTEN_RUNTIME_KEY,
        "setup": { "therock_venv": install_root },
    });
    std::fs::write(
        root.path().join("config").join("config.json"),
        serde_json::to_string_pretty(&config).expect("failed to serialize config"),
    )
    .expect("failed to write config");
}

#[when("the user inspects the system for scripting before reading in full detail")]
async fn user_inspects_for_scripting_first(world: &mut E2eWorld) {
    // The order is the scenario. The `Given` plants an install tree the text
    // form's `recover_setup_runtime_registration` can re-file the registry
    // entry from, so running it first would hand the machine-readable form an
    // `active_runtime_root` it is supposed to have no way to resolve — swap
    // these two lines and the last `Then` fails. The text form still runs,
    // second, so the comparison step can hold the two to each other.
    let (json, _, rc) = crate::run_rocm(world, &["examine", "--json"]);
    let (human, _, _) = crate::run_rocm(world, &["examine", "--verbose"]);
    world.cli_other_output = Some(human);
    world.cli_output = Some(json);
    world.cli_rc = Some(rc);
}

#[when("the user inspects the system in machine-readable form")]
async fn user_inspects_for_scripting(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["examine", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user inspects the system without probing frameworks")]
async fn user_inspects_skipping_frameworks(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Facts the human report states that a tool has at least as much right to.
/// Each entry is the label the text form prints, paired with the field names the
/// machine-readable form could reasonably carry it under — it is free to name
/// things its own way, so the assertion is that *some* field carries the fact,
/// not that the two schemas match key for key.
///
/// Deliberately not the full list of eleven: these are the ones a caller cannot
/// work around. Which GPU was found, which engine this host will serve on,
/// whether an existing ROCm install was detected, and what is provisioned.
const FACTS_A_TOOL_ALSO_NEEDS: &[(&str, &[&str])] = &[
    (
        "detected_gfx_target",
        &["detected_gfx_target", "gfx_target"],
    ),
    ("effective_default_engine", &["effective_default_engine"]),
    ("legacy_rocm_status", &["legacy_rocm_status", "legacy_rocm"]),
    (
        "managed_runtimes",
        &["managed_runtimes", "managed_runtime_count"],
    ),
    ("config_dir", &["config_dir"]),
    // Where the active runtime lives. A caller holding the key cannot compute
    // this: `install sdk --prefix`, `runtimes adopt` and `runtimes import` all
    // set `install_root` freely.
    ("active_runtime_root", &["active_runtime_root"]),
    // Setup's folder, which is a different fact from the active runtime's: it
    // can name a stale or removed install while another runtime is active, and
    // it is readable when the registry is not.
    ("setup_runtime_root", &["setup_runtime_root"]),
    (
        "setup_runtime_pip_cache_dir",
        &["setup_runtime_pip_cache_dir"],
    ),
];

/// Every field name appearing anywhere in the document, at any depth.
///
/// The assertion is that the fact is *reachable*, not that it sits at the root:
/// where the machine-readable form chooses to put something is its business, and
/// pinning a path here would turn a presentation choice into a test failure.
fn field_names(value: &serde_json::Value, into: &mut std::collections::HashSet<String>) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                into.insert(key.clone());
                field_names(child, into);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                field_names(item, into);
            }
        }
        _ => {}
    }
}

/// Whether the human report printed a `<label>:` line with a real value.
/// `<unknown>`, `<none>` and `<unset>` are the text form's own placeholders for
/// "nothing to say", and a fact it does not state cannot be one it withholds.
fn human_states(human: &str, label: &str) -> Option<String> {
    human
        .lines()
        .filter_map(|line| line.trim().strip_prefix(&format!("{label}:")))
        .map(str::trim)
        .find(|value| !value.is_empty() && !value.starts_with('<'))
        .map(str::to_owned)
}

#[then("the framework report names the runtime's interpreter")]
async fn assert_framework_names_the_runtimes_interpreter(world: &mut E2eWorld) {
    let human = world
        .cli_other_output
        .as_ref()
        .expect("the human report was not captured");
    let value = parsed_json(world);
    // Read the runtime from the machine-readable form, which is the one this
    // scenario is about. Asserted rather than branched on: the scenario's
    // `Given` activates one, so its absence is a broken precondition, and
    // silently falling through to the `PATH` case is how this scenario would
    // stop testing anything.
    let Some(root) = value
        .pointer("/summary/active_runtime_root")
        .and_then(serde_json::Value::as_str)
    else {
        panic!("the scenario activates a managed runtime, but `--json` names none:\n{value:#}")
    };
    // Both forms resolve the active manifest the same way, so a disagreement
    // means one of the two paths is looking at a different runtime. What this
    // cannot see: were the registry entry missing, the human run — which goes
    // first — would re-file it before `--json` ever looked. examine-16 plants
    // exactly that state and runs the machine-readable form first, so the
    // divergence stays visible there.
    if let Some(stated) = human_states(human, "active_runtime_root") {
        assert_eq!(
            root, stated,
            "the two forms name different roots for the same active runtime"
        );
    }

    let source = value
        .get("framework_source")
        .and_then(serde_json::Value::as_str)
        .expect("`examine --json` must report which interpreter answered");
    assert_eq!(
        source, "managed-runtime",
        "this host's active runtime is {root}, and its torch -- not the ambient \
         interpreter's -- is the one the engines will load"
    );

    let named_interpreter = value
        .get("framework_notes")
        .and_then(serde_json::Value::as_array)
        .and_then(|notes| {
            notes
                .iter()
                .filter_map(serde_json::Value::as_str)
                .filter_map(|note| note.split_once("active managed runtime's interpreter: "))
                .map(|(_, path)| path.trim().to_owned())
                .find(|path| !path.is_empty())
        })
        .unwrap_or_else(|| {
            panic!(
                "the report must name the interpreter it used (runtime root here is \
                 {root}): {:?}",
                value.get("framework_notes")
            )
        });

    // The containment check is restored where it holds rather than dropped
    // outright. It was right for a runtime this CLI installed -- `install sdk`
    // builds the venv under `install_root`, so an interpreter outside it means
    // the report is describing some OTHER runtime than the active one -- and
    // wrong only for an imported or adopted runtime, which records an
    // interpreter that can sit anywhere. Those are exactly the runtimes the
    // report calls `read-only`, so gating on the mode it already prints keeps
    // the guard and drops the false-fail that made it go away. Absent mode:
    // skip, rather than guess.
    if human_states(human, "active_runtime_mode").as_deref() == Some("managed") {
        assert!(
            std::path::Path::new(&named_interpreter).starts_with(root),
            "a managed runtime keeps its interpreter under its own root, so naming \
             {named_interpreter} instead of something under {root} means the framework \
             report is describing a different runtime than the active one"
        );
    }
}

#[then("the machine-readable form states everything the readable one does")]
async fn assert_json_states_what_human_does(world: &mut E2eWorld) {
    let human = world
        .cli_other_output
        .as_ref()
        .expect("the human report was not captured");
    let value = parsed_json(world);
    let mut present = std::collections::HashSet::new();
    field_names(&value, &mut present);
    let mut withheld = Vec::new();
    for (label, json_fields) in FACTS_A_TOOL_ALSO_NEEDS {
        let Some(stated) = human_states(human, label) else {
            continue;
        };
        if !json_fields.iter().any(|field| present.contains(*field)) {
            withheld.push(format!("  {label} (the human report says {stated:?})"));
        }
    }
    assert!(
        withheld.is_empty(),
        "the machine-readable form withholds what the readable one states:\n{}\n\n\
         A caller reading `--json` cannot learn these without scraping text.",
        withheld.join("\n")
    );
}

#[then("the machine-readable form names the setup runtime folder")]
async fn assert_json_names_setup_runtime_folder(world: &mut E2eWorld) {
    let planted = planted_setup_runtime_root(world).display().to_string();
    let human = world
        .cli_other_output
        .as_ref()
        .expect("the human report was not captured");
    let value = parsed_json(world);
    // The folder itself against what the `Given` planted, which is the
    // correctness half: two forms agreeing on a wrong path would still agree.
    assert_eq!(
        value
            .pointer("/summary/setup_runtime_root")
            .and_then(serde_json::Value::as_str),
        Some(planted.as_str()),
        "config names the setup runtime folder and the text form prints it, so a \
         caller reading `--json` must not have to scrape text for it:\n{value:#}"
    );
    // The pip cache against the TEXT form rather than a path built here.
    // `managed_pip_cache_dir` runs its argument through
    // `normalize_runtime_path_for_host`, which rewrites separators and the drive
    // letter on Windows; re-deriving it in the test would re-implement that and
    // fail on the Windows lane for a product that is behaving. Holding the two
    // forms to each other is also the fact this ticket is about.
    assert_eq!(
        value
            .pointer("/summary/setup_runtime_pip_cache_dir")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        human_states(human, "setup_runtime_pip_cache_dir"),
        "the pip cache is the text form's sibling fact, derived from the same \
         folder, so the two forms must not name different ones:\n{value:#}"
    );
}

#[then("it does not pass that folder off as the active runtime's")]
async fn assert_json_keeps_setup_and_active_apart(world: &mut E2eWorld) {
    let value = parsed_json(world);
    // Without this the scenario would pass on a host where nothing is active at
    // all, which is not the state the two fields have to stay distinct in.
    assert!(
        value
            .pointer("/summary/active_runtime_key")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|key| !key.is_empty()),
        "the planted config names an active runtime key:\n{value:#}"
    );
    // Setup's folder is where setup was pointed, which can be a stale or removed
    // install while a different runtime is active. Answering `active_runtime_root`
    // with it would mislabel, so the unresolvable root stays null.
    assert_eq!(
        value.pointer("/summary/active_runtime_root"),
        Some(&serde_json::Value::Null),
        "no registry entry resolves, so the active runtime has no root to name — \
         reporting setup's folder here would be a different fact under this \
         label:\n{value:#}"
    );
}

#[then("both reports agree on whether this machine has an AMD GPU")]
async fn assert_forms_agree_on_gpu(world: &mut E2eWorld) {
    let human = world
        .cli_other_output
        .as_ref()
        .expect("the human report was not captured");
    let json = parsed_json(world);
    // The human form names the target it found; the machine-readable form
    // carries a boolean. Two renderings of one question — and on a real MI300X
    // they have been observed to answer it differently.
    let human_found_gpu =
        human_states(human, "detected_gfx_target").is_some_and(|t| t.starts_with("gfx"));
    let json_found_gpu = json
        .get("has_amd_gpu")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    assert_eq!(
        json_found_gpu, human_found_gpu,
        "the two forms disagree about whether this machine has an AMD GPU \
         (json has_amd_gpu={json_found_gpu}, human detected a gfx target={human_found_gpu})"
    );
}

#[then("both reports agree on whether this platform is in scope")]
async fn assert_forms_agree_on_platform(world: &mut E2eWorld) {
    let human = world
        .cli_other_output
        .as_ref()
        .expect("the human report was not captured");
    let json = parsed_json(world);
    // The two forms read *different* WSL predicates: the human report goes
    // through the install/driver summary, `--json` through the probe's own. They
    // are supposed to agree, and the harness's capability probe assumes they do
    // — it decides `is_wsl` for the whole expectation matrix by reading the text
    // form. A disagreement would silently resolve every is_wsl-keyed expectation
    // against the wrong host, which is why this is worth pinning.
    let json_says_wsl = json
        .get(VERDICT_FIELD)
        .and_then(serde_json::Value::as_str)
        .is_some_and(|status| status == "wsl");
    let human_says_wsl = human
        .lines()
        .filter_map(|line| line.trim().strip_prefix("wsl:"))
        .any(|value| matches!(value.trim(), "true" | "yes" | "1"));
    assert_eq!(
        json_says_wsl, human_says_wsl,
        "the two forms disagree about WSL (json={json_says_wsl}, human={human_says_wsl});\
         \nhuman report:\n{human}\njson:\n{json:#}"
    );
}

#[then("the inspection completes successfully")]
async fn assert_inspection_succeeded(world: &mut E2eWorld) {
    // The documented contract: the outcome says whether `examine` managed to
    // look, not whether it liked what it found. On the mock lane there is no GPU
    // to find, and that is a finding rather than a failure.
    assert_eq!(
        world.cli_rc,
        Some(0),
        "examine reports what it found; finding nothing is not a failure"
    );
}

#[then("it states a verdict for this machine")]
async fn assert_states_a_verdict(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    // Guards the pairing: exiting 0 while saying nothing would satisfy the step
    // above on its own. The two forms state the verdict differently — the
    // machine-readable one in a `status` field, the human one as the setup-check
    // summary that opens the report — so accept whichever this scenario ran.
    let stated = match serde_json::from_str::<serde_json::Value>(output) {
        Ok(value) => value
            .get(VERDICT_FIELD)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|v| !v.trim().is_empty()),
        Err(_) => {
            output.contains("ROCm setup check")
                && output
                    .lines()
                    .any(|line| line.trim().starts_with("driver_status:"))
        }
    };
    assert!(
        stated,
        "the inspection must state a verdict for this machine:\n{output}"
    );
}

#[then("the inspection reports that it skipped the frameworks")]
async fn assert_frameworks_skipped(world: &mut E2eWorld) {
    let combined = format!(
        "{}{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    assert_eq!(
        world.cli_rc,
        Some(0),
        "asking to skip the framework probe should be accepted:\n{combined}"
    );
    let framework = parsed_json(world)
        .get("framework")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    assert_eq!(
        framework, "skipped",
        "the report must say the frameworks were skipped, not silently probe them anyway"
    );
}

#[then("it still states a verdict for this machine")]
async fn assert_still_states_a_verdict(world: &mut E2eWorld) {
    // Skipping the frameworks must narrow the probe, not hollow out the report.
    assert_states_a_verdict(world).await;
}

/// The `gfx_target_version` of the lowest-numbered KFD GPU node, read straight
/// from sysfs.
///
/// `None` when the topology is unreadable or names no GPU node, which is the
/// normal case off Linux and on hosts whose GPU is visible only through DRM.
/// CPU nodes report `0` and are skipped.
fn lowest_kfd_gpu_node_gfx_target_version() -> Option<u32> {
    let mut lowest: Option<(u64, u32)> = None;
    for entry in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes")
        .ok()?
        .flatten()
    {
        let Ok(properties) = std::fs::read_to_string(entry.path().join("properties")) else {
            continue;
        };
        let version = properties.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next()? != "gfx_target_version" {
                return None;
            }
            parts.next()?.parse::<u32>().ok()
        });
        let Some(version) = version.filter(|value| *value != 0) else {
            continue;
        };
        // Real node directories are bare integers, so order them numerically:
        // node 10 must not sort ahead of node 2.
        let name = entry.file_name().to_string_lossy().into_owned();
        let order = name
            .trim_start_matches(|ch: char| !ch.is_ascii_digit())
            .parse::<u64>()
            .unwrap_or(u64::MAX);
        if lowest.is_none_or(|(seen, _)| order < seen) {
            lowest = Some((order, version));
        }
    }
    lowest.map(|(_, version)| version)
}

/// Cross-check the reported GPU target against KFD's own answer.
///
/// `examine` used to read `gfx_target_version` as a standalone file under each
/// KFD topology node. No kernel exposes it there -- it is a line inside the
/// node's `properties` -- so detection found nothing and fell through to the
/// DRM ip-discovery route, which decodes a GC IP version and is
/// wrong-but-plausible on the GC 9.4.x line: an MI300X whose KFD reports
/// `gfx_target_version 90402` was named `gfx943` instead of `gfx942`. Asserting
/// only that the target starts with `gfx` cannot see that.
///
/// The expectation is derived from `/sys/class/kfd` rather than from the CLI,
/// so this is a cross-check and not a tautology. It re-derives only the
/// unambiguous half of the decode: a revision below 10 renders as its own digit
/// (9.4.2 -> gfx942). Revisions from 10 up use a lettered form (9.0.10 ->
/// gfx90a) whose mapping belongs to the CLI, and copying it here would just
/// restate the code under test, so those hosts keep the looser assertion above.
#[then("the inspection names the GPU target that the kernel reports")]
async fn assert_gpu_target_matches_kfd(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let reported = field_value(output, "detected_gfx_target")
        .expect("no detected_gfx_target in examine output");

    let Some(packed) = lowest_kfd_gpu_node_gfx_target_version() else {
        return;
    };
    let (major, minor, revision) = (packed / 10_000, (packed / 100) % 100, packed % 100);
    if revision >= 10 {
        return;
    }

    let expected = format!("gfx{major}{minor}{revision}");
    assert_eq!(
        reported, expected,
        "examine reported {reported}, but KFD reports gfx_target_version {packed} \
         ({major}.{minor}.{revision} = {expected})\n{output}"
    );
}

/// The `gfx_target_version` of every GPU the KFD topology describes, read
/// straight from sysfs.
///
/// `None` when the topology is unreadable, which is the normal case off Linux.
/// CPU nodes report a `gfx_target_version` of `0` and are skipped, so the length
/// is the kernel's own GPU count and the values say whether those GPUs are all
/// the same part.
fn kfd_gpu_node_versions() -> Option<Vec<u32>> {
    let mut versions = Vec::new();
    for entry in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes")
        .ok()?
        .flatten()
    {
        let Ok(properties) = std::fs::read_to_string(entry.path().join("properties")) else {
            continue;
        };
        let version = properties.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            if parts.next()? != "gfx_target_version" {
                return None;
            }
            parts.next()?.parse::<u32>().ok()
        });
        if let Some(value) = version.filter(|value| *value != 0) {
            versions.push(value);
        }
    }
    Some(versions)
}

/// Whether `lspci` is on PATH, which is what supplies the PCI addresses this
/// step asserts. Without it the CLI's topology fallback is the right answer and
/// there is nothing here to check.
fn host_has_lspci() -> bool {
    std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join("lspci").is_file()))
}

#[then("it lists one AMD GPU per kernel GPU node, each with its PCI address and gfx target")]
async fn assert_gpus_match_kfd_nodes(world: &mut E2eWorld) {
    let Some(versions) = kfd_gpu_node_versions().filter(|versions| !versions.is_empty()) else {
        return;
    };
    if !host_has_lspci() {
        return;
    }
    let expected = versions.len();
    let json = parsed_json(world);
    let gpus = json
        .get("gpus")
        .and_then(serde_json::Value::as_array)
        .expect("`examine --json` did not report a gpus array");
    let amd: Vec<&serde_json::Value> = gpus
        .iter()
        .filter(|gpu| gpu.get("is_amd").and_then(serde_json::Value::as_bool) == Some(true))
        .collect();

    assert_eq!(
        amd.len(),
        expected,
        "the kernel describes {expected} GPU node(s) but the report lists {} AMD GPU(s): {gpus:#?}",
        amd.len()
    );
    for gpu in &amd {
        let pci_id = gpu
            .get("pci_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        assert!(
            !pci_id.is_empty(),
            "an AMD GPU was reported without a PCI address, so it came from the \
             topology fallback rather than the PCI enumeration: {gpu:#?}"
        );
    }

    // The other half of the enumeration: each listed card must also carry the
    // target the kernel attributes to it. `lspci` cannot supply one -- it reads
    // a marketing name, and on an Instinct host `pci.ids` often spells that
    // "Device 74a1" -- so on a box without `rocminfo` the per-node target from
    // the topology is the only thing that can fill `gfx_target`, and that fill
    // is what makes the field non-empty here.
    //
    // Gated on the topology being uniform, on the same premise-failure footing
    // as the guards above: where nodes disagree, which target belongs to which
    // card is a question this step cannot answer from a node count alone, so it
    // says nothing rather than something it has not established. The other
    // premise -- node count equal to the number of AMD entries -- is already
    // guaranteed by the assertion above, which fails first if it does not hold.
    if versions.iter().any(|version| *version != versions[0]) {
        return;
    }
    for gpu in &amd {
        let gfx_target = gpu
            .get("gfx_target")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        assert!(
            !gfx_target.is_empty(),
            "the kernel describes {expected} GPU node(s) all of one target, but an AMD GPU was \
             reported with no gfx_target, so the topology's target never reached the report: \
             {gpu:#?}"
        );
    }
}

#[then("the inspection lists the code object manager libraries it found")]
async fn assert_comgr_copies_reported(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "finding no library is a finding, not a failure"
    );
    let value = parsed_json(world);
    let copies = value
        .get("comgr_paths")
        .unwrap_or_else(|| panic!("the inspection never answered the question:\n{value:#}"));
    let copies = copies
        .as_array()
        .unwrap_or_else(|| panic!("the answer has to be a list of copies:\n{copies:#}"));
    // Each entry has to carry enough to act on. A list of bare paths would not
    // say which install a copy belongs to, which is the whole question.
    for copy in copies {
        for field in ["path", "real_path", "version", "source", "install_root"] {
            assert!(
                copy.get(field).is_some(),
                "a reported copy is missing `{field}`, so a reader cannot tell \
                 where it came from:\n{copy:#}"
            );
        }
    }
}

#[then("it lists the HIP runtime libraries the machine holds the same way")]
async fn assert_hip_copies_reported(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "finding no library is a finding, not a failure"
    );
    let value = parsed_json(world);
    let copies = value
        .get("hip_paths")
        .unwrap_or_else(|| panic!("the inspection never answered the question:\n{value:#}"));
    let copies = copies
        .as_array()
        .unwrap_or_else(|| panic!("the answer has to be a list of copies:\n{copies:#}"));
    // Whether the code object manager belongs to the active runtime is a
    // question about two libraries, not one -- so the HIP side has to carry
    // the same `install_root` attribution the comgr side does, or there is
    // nothing for the conflict check to compare against.
    for copy in copies {
        for field in ["path", "real_path", "version", "source", "install_root"] {
            assert!(
                copy.get(field).is_some(),
                "a reported HIP runtime copy is missing `{field}`, so a reader \
                 cannot tell where it came from:\n{copy:#}"
            );
        }
    }
}

// Sources the loader itself actually consults, mirrored from
// `LOADER_PATH_SOURCES` in `rocm-core`'s `examine/library_copies.rs`: a `rocm-install` or
// `managed-runtime` hit is evidence a copy exists, not evidence anything
// would load it. Shared by the HIP and comgr selection assertions below so
// the two cannot drift apart.
const LOADER_PATH_SOURCES: [&str; 3] = ["active-runtime", "ld-library-path", "loader-cache"];

#[then("it names which HIP runtime copy would load, or says it found none")]
async fn assert_hip_selection_is_stated(world: &mut E2eWorld) {
    let value = parsed_json(world);
    let copies = value["hip_paths"]
        .as_array()
        .expect("hip_paths must be a list")
        .clone();
    let selected = value
        .get("hip_selected")
        .unwrap_or_else(|| panic!("the inspection never said which copy wins:\n{value:#}"));

    if copies.is_empty() {
        assert!(
            selected.is_null(),
            "no copies were found, so none can have been selected:\n{selected:#}"
        );
        // Same reasoning as the comgr assertion below: `hip_paths: []` and
        // `hip_selected: null` also hold by nothing more than `Examination`'s
        // own defaults, so without this the assertion cannot tell "probed,
        // found none" from "never probed".
        let notes = value["notes"].as_array().expect("notes must be a list");
        assert!(
            notes
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|note| note.contains("no libamdhip64 found")),
            "no HIP runtime copies were reported, but the inspection's notes \
             never say the search ran and found none -- so this cannot tell \
             \"probed, found nothing\" from \"never probed\":\n{value:#}"
        );
    } else if selected.is_null() {
        // Copies exist, but none sits on a tier the loader itself consults --
        // every hit is a `rocm-install` or `managed-runtime` copy nothing has
        // put on the library path, in the loader cache, or in front of an
        // active runtime. This is `select_loader_copy` returning `None` on
        // purpose (pinned there for `libamdhip64` directly), not a gap in the
        // step -- without this arm it fell into the branch below and panicked
        // on a state the CLI deliberately produces.
        for copy in &copies {
            let source = copy
                .get("source")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("every copy must name its source:\n{copy:#}"));
            assert!(
                !LOADER_PATH_SOURCES.contains(&source),
                "a copy on a loader-consulted tier ({source}) was found, but none was \
                 selected -- the selection must have missed a real loader-path hit:\n{value:#}"
            );
        }
    } else {
        let path = selected
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("copies were found but none was selected:\n{value:#}"));
        let selected_source = selected
            .get("source")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("the selected copy must name its source:\n{value:#}"));
        assert!(
            LOADER_PATH_SOURCES.contains(&selected_source),
            "the selected copy's source ({selected_source}) is not one the loader actually \
             consults; a rocm-install or managed-runtime hit must never be reported as \
             \"would load\":\n{value:#}"
        );
        assert_eq!(
            Some(path),
            copies[0].get("path").and_then(serde_json::Value::as_str),
            "the selected copy has to be the first in search order; anything else \
             means the list and the verdict disagree about what the loader does"
        );
    }
}

#[then("it names which of them would load, or says it found none")]
async fn assert_comgr_selection_is_stated(world: &mut E2eWorld) {
    let value = parsed_json(world);
    let copies = value["comgr_paths"]
        .as_array()
        .expect("comgr_paths must be a list")
        .clone();
    let selected = value
        .get("comgr_selected")
        .unwrap_or_else(|| panic!("the inspection never said which copy wins:\n{value:#}"));

    // The two have to agree. "Some copies exist but none was selected" would
    // leave a reader unable to tell which one the loader picks, which is the
    // only thing the list is for.
    if copies.is_empty() {
        assert!(
            selected.is_null(),
            "no copies were found, so none can have been selected:\n{selected:#}"
        );
        // `comgr_paths: []` and `comgr_selected: null` are also what an
        // `Examination` defaults to, so on their own they would pass whether
        // the probe ran and found nothing or never ran at all -- exactly the
        // state of every lane where this scenario is the only coverage. The
        // "no libamd_comgr found" note is pushed only by the probe actually
        // running and coming up empty (see `probe_comgr` in examine/library_copies.rs), so
        // requiring it here is what makes this assertion prove the probe ran.
        let notes = value["notes"].as_array().expect("notes must be a list");
        assert!(
            notes
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|note| note.contains("no libamd_comgr found")),
            "no code object manager copies were reported, but the inspection's \
             notes never say the search ran and found none -- so this cannot \
             tell \"probed, found nothing\" from \"never probed\":\n{value:#}"
        );
    } else if selected.is_null() {
        // Copies exist, but none sits on a tier the loader itself consults --
        // every hit is a `rocm-install` or `managed-runtime` copy nothing has
        // put on the library path, in the loader cache, or in front of an
        // active runtime. Reporting `null` here, rather than naming the first
        // entry regardless of its tier, is the whole fix: a leftover
        // `/opt/rocm-*` install or an inactive managed runtime must not be
        // reported as "the library that loads" just because it was found.
        for copy in &copies {
            let source = copy
                .get("source")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("every copy must name its source:\n{copy:#}"));
            assert!(
                !LOADER_PATH_SOURCES.contains(&source),
                "a copy on a loader-consulted tier ({source}) was found, but none was \
                 selected -- the selection must have missed a real loader-path hit:\n{value:#}"
            );
        }
    } else {
        let path = selected
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("the selected copy must name a path:\n{value:#}"));
        let selected_source = selected
            .get("source")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("the selected copy must name its source:\n{value:#}"));
        assert!(
            LOADER_PATH_SOURCES.contains(&selected_source),
            "the selected copy's source ({selected_source}) is not one the loader actually \
             consults; a rocm-install or managed-runtime hit must never be reported as \
             \"would load\":\n{value:#}"
        );
        assert_eq!(
            Some(path),
            copies[0].get("path").and_then(serde_json::Value::as_str),
            "the selected copy has to be the first in search order; anything else \
             means the list and the verdict disagree about what the loader does"
        );
    }
}

#[then("the inspection attributes a code object manager library to that runtime")]
async fn assert_managed_comgr_copy_reported(world: &mut E2eWorld) {
    let value = parsed_json(world);
    let copies = value["comgr_paths"]
        .as_array()
        .expect("comgr_paths must be a list")
        .clone();

    // The precondition installed a managed runtime, so one has to be there.
    // Without this the assertion below is satisfied by a machine holding no
    // copies at all, which is the state that hid this gap in the first place.
    assert!(
        !copies.is_empty(),
        "a managed runtime is installed, so the inspection cannot report zero \
         code object manager libraries:\n{value:#}"
    );

    // `active-runtime`, not `managed-runtime`: the precondition makes this
    // runtime the *active* one, and the search checks the active runtime's own
    // directories first, ahead of the generic managed-runtime scan, so that is
    // the label this copy gets -- the later `managed-runtime` hit for the same
    // resolved file is the dedup's job to drop, not a second, differently
    // labelled copy. Accepting either label is what proves "the CLI's own
    // installed copy was found" without over-specifying which of the two
    // overlapping sources happened to see it first.
    assert!(
        copies.iter().any(|copy| {
            matches!(
                copy.get("source").and_then(|s| s.as_str()),
                Some("managed-runtime" | "active-runtime")
            )
        }),
        "the CLI installed this runtime and its ROCm wheels, so the search has to \
         find the copy it put there. Reported copies:\n{copies:#?}"
    );
}

// ── A release file the runner does not have ────────────────────────

/// Plant `body` as `/etc/os-release` under a simulated host root inside the
/// scenario's isolated tree, and hand that root to the next `rocm` invocation.
///
/// The root holds nothing else, so every other re-rooted probe sees an empty
/// machine; the scenarios here assert only the distribution fields.
fn plant_os_release(world: &mut E2eWorld, body: &str) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(root.join("etc")).expect("failed to create planted /etc");
    std::fs::write(root.join("etc").join("os-release"), body)
        .expect("failed to write planted os-release");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
}

/// Plant `body` as `/usr/lib/os-release` under a simulated host root, with no
/// `/etc/os-release` present — the fallback `os-release(5)` defines, and the
/// one `plant_os_release` above does not exercise.
fn plant_os_release_fallback_only(world: &mut E2eWorld, body: &str) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(root.join("usr/lib")).expect("failed to create planted /usr/lib");
    std::fs::write(root.join("usr/lib").join("os-release"), body)
        .expect("failed to write planted os-release");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
}

#[given("a machine whose release file exists only at /usr/lib/os-release")]
async fn os_release_only_at_usr_lib(world: &mut E2eWorld) {
    plant_os_release_fallback_only(
        world,
        "NAME=\"Ubuntu\"\nID=ubuntu\nVERSION_ID=\"24.04\"\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n",
    );
}

#[given("a machine whose release file quotes every value in single quotes")]
async fn os_release_single_quoted(world: &mut E2eWorld) {
    plant_os_release(
        world,
        "NAME='Red Hat Enterprise Linux'\nID='rhel'\nID_LIKE='fedora'\nVERSION_ID='9.4'\n\
         PRETTY_NAME='Red Hat Enterprise Linux 9.4 (Plow)'\n",
    );
}

#[given("a machine whose release file names one distribution and then another")]
async fn os_release_reassigned(world: &mut E2eWorld) {
    // `sh` keeps the last assignment, so this file describes Rocky Linux 9.5.
    plant_os_release(
        world,
        "ID=debian\nVERSION_ID=\"12\"\nPRETTY_NAME=\"Debian GNU/Linux 12 (bookworm)\"\n\
         ID=rocky\nVERSION_ID=\"9.5\"\nPRETTY_NAME=\"Rocky Linux 9.5 (Blue Onyx)\"\n",
    );
}

#[given("a machine whose release file runs a command on line 3")]
async fn os_release_with_a_command(world: &mut E2eWorld) {
    // To `sh`, line 3 is a command that changes `ID`, so no value after it can
    // be trusted: the file is unreadable rather than "Ubuntu".
    plant_os_release(world, RUNS_A_COMMAND_ON_LINE_3);
}

/// A release file whose line 3 is a command that changes `ID`.
const RUNS_A_COMMAND_ON_LINE_3: &str =
    "ID=ubuntu\nVERSION_ID=\"24.04\"\nexport ID=debian\nPRETTY_NAME=\"Ubuntu 24.04 LTS\"\n";

/// Writes each `(name, script)` as an executable in the isolated root's
/// `fake-bin` and puts that directory first on the scenario's `PATH`.
pub(crate) fn put_fake_executables_on_path(world: &mut E2eWorld, executables: &[(&str, &str)]) {
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    for (name, script) in executables {
        rocm_core::fake_executable::write_fake_executable(&bin.join(name), script)
            .unwrap_or_else(|e| panic!("failed to write the fake {name}: {e}"));
    }
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
}

/// One GPU node in the kernel topology: a gfx1101 with no PCI address, so it
/// matches no `lspci` entry and is listed from the topology alone. Plus an
/// `lspci` that lists an empty bus, ahead of any real one, so the PCI probe
/// succeeds on every runner without describing the runner's cards.
///
/// Used by every scenario that needs a verdict to degrade *from* — without a
/// GPU, the verdict is `no-amd-gpu` whatever the release file says.
fn plant_gpu_fixtures(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let node = root.join("host-root/sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        "cpu_cores_count 0\nsimd_count 120\ngfx_target_version 110001\n",
    )
    .expect("failed to write planted KFD node properties");
    put_fake_executables_on_path(world, &[("lspci", "#!/bin/sh\nexit 0\n")]);
}

/// On top of whatever host root the scenario already planted: one GPU the
/// compatibility matrix lists, so a report is prepared for the machine.
#[given("the machine has a GPU the compatibility matrix lists")]
async fn machine_has_a_released_gpu(world: &mut E2eWorld) {
    plant_gpu_fixtures(world);
}

#[given("a GPU machine whose release file runs a command on line 3")]
async fn gpu_machine_with_unreadable_os_release(world: &mut E2eWorld) {
    plant_os_release(world, RUNS_A_COMMAND_ON_LINE_3);
    plant_gpu_fixtures(world);
}

/// A directory in place of the file is a non-`NotFound` read error that needs
/// no root privilege — unlike a mode-000 file, which CI running as root would
/// read anyway — the same portable fixture the `hardware_root` and WSL-probe
/// unit tests use for "exists but errors".
#[given("a GPU machine whose release file cannot be read")]
async fn gpu_machine_with_unreadable_release_file(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(root.join("etc/os-release"))
        .expect("failed to create planted os-release directory");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
    plant_gpu_fixtures(world);
}

/// A simulated host root, plus a `lsmod` on `PATH` that lists `amdgpu` and no
/// `amdkfd`, so the module list never answers for kfd. `with_kfd` plants the
/// `/dev/kfd` node.
fn plant_machine_without_amdkfd_module(world: &mut E2eWorld, with_kfd: bool) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("dev")).expect("failed to create planted /dev");
    if with_kfd {
        std::fs::write(host.join("dev/kfd"), "").expect("failed to plant /dev/kfd");
    }
    put_fake_executables_on_path(
        world,
        &[(
            "lsmod",
            "#!/bin/sh\nprintf 'Module Size Used by\\namdgpu 1 0\\ndrm 1 1 amdgpu\\n'\n",
        )],
    );
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[given("a machine whose kernel exposes kfd but lists no amdkfd module")]
async fn machine_with_built_in_kfd(world: &mut E2eWorld) {
    plant_machine_without_amdkfd_module(world, true);
}

#[given("a machine whose kernel has no kfd and lists no amdkfd module")]
async fn machine_without_kfd(world: &mut E2eWorld) {
    plant_machine_without_amdkfd_module(world, false);
}

/// A simulated host root with `/dev/kfd`, no `/proc/modules`, and a `lsmod`
/// on `PATH` that fails: no module list can be read at all.
#[given("a machine whose kernel exposes kfd but whose module list cannot be read")]
async fn machine_with_kfd_and_no_module_list(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("dev")).expect("failed to create planted /dev");
    std::fs::write(host.join("dev/kfd"), "").expect("failed to plant /dev/kfd");
    put_fake_executables_on_path(world, &[("lsmod", "#!/bin/sh\nexit 1\n")]);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[then("the inspection reports kfd as loaded")]
async fn assert_kfd_loaded(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(json["amdkfd_loaded"], serde_json::json!(true), "{json:#}");
}

/// A simulated host root whose `/etc/modprobe.d` holds one file with a real
/// `blacklist amdgpu` line and one whose only line is `blacklistamdgpu`, which
/// modprobe does not read as a directive. A `lsmod` that fails and an empty
/// root leave the module list out of it.
#[given("a machine whose modprobe configuration has a real blacklist and a malformed one")]
async fn machine_with_real_and_malformed_amdgpu_blacklists(world: &mut E2eWorld) {
    let host = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    let dir = host.join("etc/modprobe.d");
    std::fs::create_dir_all(&dir).expect("failed to create planted /etc/modprobe.d");
    std::fs::write(dir.join("real.conf"), "blacklist amdgpu\n").expect("failed to plant real.conf");
    std::fs::write(dir.join("malformed.conf"), "blacklistamdgpu\n")
        .expect("failed to plant malformed.conf");
    put_fake_executables_on_path(world, &[("lsmod", "#!/bin/sh\nexit 1\n")]);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

#[then("the inspection reports amdgpu as blacklisted only in the file with the real blacklist")]
async fn assert_only_real_blacklist_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(
        json["amdgpu_blacklisted_in"],
        serde_json::json!(["/etc/modprobe.d/real.conf"]),
        "{json:#}"
    );
}

#[then("the inspection reports kfd as not loaded")]
async fn assert_kfd_not_loaded(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(json["amdkfd_loaded"], serde_json::json!(false), "{json:#}");
}

/// A simulated host root with `/sys/bus/pci/drivers/amdgpu` and a `lsmod` that lists
/// neither `amdgpu` nor `amdkfd`: amdgpu built into the kernel. A ROCm install
/// (`ROCM_PATH`) and a `mokutil` reporting Secure Boot enabled are planted too,
/// so the three `rocm diagnose` evidence lines that read `amdgpu_loaded` have
/// everything else they need to fire.
#[given("a machine whose kernel has amdgpu built in and lists no amdgpu module")]
async fn machine_with_built_in_amdgpu(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("sys/bus/pci/drivers/amdgpu"))
        .expect("failed to plant /sys/bus/pci/drivers/amdgpu");
    world.plant_unmanaged_rocm();
    put_fake_executables_on_path(
        world,
        &[
            (
                "lsmod",
                "#!/bin/sh\nprintf 'Module Size Used by\\ndrm 1 0\\n'\n",
            ),
            ("mokutil", "#!/bin/sh\necho 'SecureBoot enabled'\n"),
        ],
    );
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host.into_os_string()));
}

/// Both commands read the same planted machine, so the scenario environment
/// (the host root and the fake executables on `PATH`) is restored between
/// them: `run_rocm_with_scenario_env` consumes it.
#[when("the user inspects and diagnoses that machine")]
async fn user_inspects_and_diagnoses_planted_machine(world: &mut E2eWorld) {
    let env = world.save_scenario_env();
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
    world.restore_scenario_env(env);
    let (diagnosis, _, diagnose_rc) =
        crate::run_rocm_with_scenario_env(world, &["diagnose", "--json"]);
    assert_eq!(diagnose_rc, 0, "diagnose is a query and exits 0");
    world.cli_outputs = Some(vec![diagnosis]);
}

#[then("the inspection reports amdgpu as loaded")]
async fn assert_amdgpu_loaded(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(json["amdgpu_loaded"], serde_json::json!(true), "{json:#}");
}

#[then("the diagnosis cites no missing amdgpu module, DKMS failure or Secure Boot evidence")]
async fn assert_no_amdgpu_fault_evidence(world: &mut E2eWorld) {
    let diagnosis = &world.cli_outputs.as_ref().expect("no diagnosis was run")[0];
    let report: serde_json::Value = serde_json::from_str(diagnosis)
        .unwrap_or_else(|e| panic!("diagnose --json is not JSON ({e}):\n{diagnosis}"));
    let evidence: Vec<&str> = report["matched"]
        .as_array()
        .unwrap_or_else(|| panic!("diagnose --json has no matched array:\n{report:#}"))
        .iter()
        .flat_map(|m| m["evidence"].as_array().into_iter().flatten())
        .filter_map(serde_json::Value::as_str)
        .collect();
    for line in evidence {
        assert!(
            !rocm_core::diagnose::AMDGPU_MISSING_EVIDENCE
                .iter()
                .any(|p| line.contains(p)),
            "amdgpu was reported missing though the amdgpu PCI driver is registered: {line}"
        );
    }
}

/// The seven AMD GPUs `examine-71` puts on the PCI bus, as `lspci -nn -D`
/// prints them: `(PCI address, gfx target, integrated, lspci line)`.
///
/// Which door answers each row: the RX 7900 XTX its marketing name (its device
/// id is not in the device-id table); the Raphael iGPU its device id alone
/// (planted as the bare `Device` an `lspci` prints when its `pci.ids` predates
/// the part; a current `pci.ids` names `164e` "Raphael", which the name table
/// would also resolve); Krackan Point and Renoir their device
/// ids (`1114`, `1636`), which the scan asks before the name, so their
/// codenames are never consulted here; the Granite Ridge iGPU its device id
/// (`13c0`) too, whatever its name; the Strix Halo iGPU its device id (`1586`)
/// alone as well, planted bare like Raphael's (ROCm/rocm-cli#449: `pci.ids`
/// had no entry for it at the time); and Mendocino its codename alone, its
/// device id (`1506`) being in no table. So the RX 7900 XTX row fails alone if
/// the name door regresses, the Raphael or Strix Halo row if the device-id
/// door does, and the Mendocino row if the codename rows do. The Renoir and
/// Krackan Point codename rows are covered one level down, by
/// `examine_names_a_gpu_by_its_codename_from_the_shared_table`.
const PCI_BUS_GPUS: &[(&str, &str, bool, &str)] = &[
    (
        "0000:03:00.0",
        "gfx1100",
        false,
        "0000:03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M] [1002:744c] (rev c8)",
    ),
    (
        "0000:14:00.0",
        "gfx1036",
        true,
        "0000:14:00.0 Display controller [0380]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Device [1002:164e] (rev c1)",
    ),
    (
        "0000:c5:00.0",
        "gfx1152",
        true,
        "0000:c5:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Krackan Point [Radeon 860M] [1002:1114] (rev c1)",
    ),
    (
        "0000:04:00.0",
        "gfx90c",
        true,
        "0000:04:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Renoir [1002:1636] (rev c6)",
    ),
    (
        "0000:16:00.0",
        "gfx1036",
        true,
        "0000:16:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Granite Ridge [Radeon Graphics] [1002:13c0] (rev c9)",
    ),
    (
        "0000:17:00.0",
        "gfx1151",
        true,
        "0000:17:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Device [1002:1586] (rev c1)",
    ),
    (
        "0000:05:00.0",
        "gfx1037",
        true,
        "0000:05:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Mendocino [1002:1506] (rev c1)",
    ),
];

#[given("a machine whose PCI bus lists a Radeon RX 7900 XTX and six integrated AMD GPUs")]
async fn machine_with_seven_amd_gpus_on_the_bus(world: &mut E2eWorld) {
    plant_pci_bus(world, PCI_BUS_GPUS, &[]);
}

/// The two AMD GPUs `examine-72` puts on the PCI bus, in [`PCI_BUS_GPUS`]'s
/// shape, plus the KFD `gfx_target_version` the kernel topology reports for
/// each. Neither row resolves a target from its PCI line: the Raven Ridge iGPU
/// (`15dd`) is in neither lookup table, and the Navi 33 card (`7480`) is in
/// neither and has no `pci.ids` name. Only the topology names them.
const KERNEL_IDENTIFIED_GPUS: &[(&str, &str, bool, &str)] = &[
    (
        "0000:03:00.0",
        "gfx902",
        true,
        "0000:03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Raven Ridge [Radeon Vega Series / Radeon Vega Mobile Series] [1002:15dd] (rev c4)",
    ),
    (
        "0000:01:00.0",
        "gfx1102",
        false,
        "0000:01:00.0 Display controller [0380]: Advanced Micro Devices, Inc. \
         [AMD/ATI] Device [1002:7480] (rev c7)",
    ),
];

/// `(PCI address, KFD gfx_target_version)` for each [`KERNEL_IDENTIFIED_GPUS`]
/// row: gfx902 packs as 90002, gfx1102 as 110002.
const KERNEL_IDENTIFIED_NODES: &[(&str, u32)] =
    &[("0000:03:00.0", 90002), ("0000:01:00.0", 110_002)];

#[given(
    "a machine with a Raven Ridge integrated GPU and a discrete AMD GPU that only the kernel identifies"
)]
async fn machine_with_kernel_identified_gpus(world: &mut E2eWorld) {
    plant_pci_bus(world, KERNEL_IDENTIFIED_GPUS, KERNEL_IDENTIFIED_NODES);
}

/// The two GPUs `examine-73`'s kernel topology lists, as `(KFD
/// gfx_target_version, gfx target, reported is_apu)`: a Mendocino iGPU and an
/// RX 9070 XT. Neither node states a PCI address, so the report lists both from
/// the topology alone, the way it does in a container with no `pciutils`. The
/// kernel states no packaging, so the target rule decides: gfx1037 is in an APU
/// family, and gfx1201, outside them, makes no claim (`null`).
const KERNEL_ONLY_GPUS: &[(u32, &str, Option<bool>)] =
    &[(100_307, "gfx1037", Some(true)), (120_001, "gfx1201", None)];

#[given(
    "a machine whose only list of GPUs is the kernel's, naming a Mendocino integrated GPU and a Radeon RX 9070 XT"
)]
async fn machine_whose_gpus_only_the_kernel_lists(world: &mut E2eWorld) {
    // An empty address plants a node with no `location_id`, which matches no
    // PCI row.
    let nodes: Vec<(&str, u32)> = KERNEL_ONLY_GPUS
        .iter()
        .map(|(version, _, _)| ("", *version))
        .collect();
    plant_pci_bus(world, &[], &nodes);
}

#[then(
    "the inspection reports the Mendocino GPU as integrated and makes no claim about the RX 9070 XT"
)]
async fn assert_kernel_only_gpus_classified(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let reported: Vec<(Option<&str>, Option<bool>)> = json
        .get("gpus")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no gpus array:\n{json:#}"))
        .iter()
        .filter(|gpu| gpu.get("is_amd").and_then(serde_json::Value::as_bool) == Some(true))
        .map(|gpu| {
            (
                gpu.get("gfx_target").and_then(serde_json::Value::as_str),
                gpu.get("is_apu").and_then(serde_json::Value::as_bool),
            )
        })
        .collect();
    let expected: Vec<(Option<&str>, Option<bool>)> = KERNEL_ONLY_GPUS
        .iter()
        .map(|(_, target, is_apu)| (Some(*target), *is_apu))
        .collect();
    assert_eq!(
        reported, expected,
        "each topology GPU, in node order, with its target and packaging:\n{json:#}"
    );
}

/// Plant a simulated host: a stand-in `lspci` listing `rows`, a stand-in
/// `rocminfo` with no agents, and a simulated host root whose kernel topology
/// holds one GPU node per `nodes` entry (none at all when `nodes` is empty). A
/// node whose address is empty states none, so it matches no PCI row.
fn plant_pci_bus(world: &mut E2eWorld, rows: &[(&str, &str, bool, &str)], nodes: &[(&str, u32)]) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // A simulated host root holding only the planted topology: with no nodes,
    // nothing but the PCI scan names a card; either way no real card on the
    // runner can join the list.
    let host_root = root.join("host-root");
    std::fs::create_dir_all(&host_root).expect("failed to create the simulated host root");
    for (index, (address, version)) in nodes.iter().enumerate() {
        let node = host_root.join(format!("sys/class/kfd/kfd/topology/nodes/{}", index + 1));
        std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
        if address.is_empty() {
            std::fs::write(
                node.join("properties"),
                format!("cpu_cores_count 0\nsimd_count 120\ngfx_target_version {version}\n"),
            )
            .expect("failed to write planted KFD node properties");
            continue;
        }
        // KFD states the address as two decimal properties: `domain`, and
        // `location_id = (bus << 8) | devfn`.
        let mut parts = address.split([':', '.']);
        let (domain, bus, device, function) = (
            u32::from_str_radix(parts.next().expect("domain"), 16).expect("domain"),
            u32::from_str_radix(parts.next().expect("bus"), 16).expect("bus"),
            u32::from_str_radix(parts.next().expect("device"), 16).expect("device"),
            parts
                .next()
                .expect("function")
                .parse::<u32>()
                .expect("function"),
        );
        let location_id = (bus << 8) | (device << 3) | function;
        std::fs::write(
            node.join("properties"),
            format!(
                "cpu_cores_count 0\nsimd_count 120\ngfx_target_version {version}\n\
                 domain {domain}\nlocation_id {location_id}\n"
            ),
        )
        .expect("failed to write planted KFD node properties");
    }
    let listing = rows
        .iter()
        .map(|(_, _, _, line)| *line)
        .collect::<Vec<_>>()
        .join("\n");
    let lspci = format!("#!/bin/sh\ncat <<'LSPCI'\n{listing}\nLSPCI\n");
    // A `rocminfo` that answers and lists no agents, ahead of any real one, so
    // a GPU runner's own agents are not matched onto these rows.
    put_fake_executables_on_path(
        world,
        &[("lspci", &lspci), ("rocminfo", "#!/bin/sh\nexit 0\n")],
    );
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

#[then("the inspection names each GPU's architecture and reports only the RX 7900 XTX as discrete")]
async fn assert_each_gpu_classified(world: &mut E2eWorld) {
    assert_gpus_classified(world, PCI_BUS_GPUS);
}

#[then(
    "the inspection reports the Raven Ridge GPU as an integrated gfx902 and the other card as discrete"
)]
async fn assert_kernel_identified_gpus_classified(world: &mut E2eWorld) {
    assert_gpus_classified(world, KERNEL_IDENTIFIED_GPUS);
}

/// Each planted row is reported once, with its own target and packaging, and
/// no other AMD GPU is reported.
fn assert_gpus_classified(world: &E2eWorld, rows: &[(&str, &str, bool, &str)]) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let gpus = json
        .get("gpus")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no gpus array:\n{json:#}"));
    let amd: Vec<&serde_json::Value> = gpus
        .iter()
        .filter(|gpu| gpu.get("is_amd").and_then(serde_json::Value::as_bool) == Some(true))
        .collect();
    assert_eq!(
        amd.len(),
        rows.len(),
        "one AMD GPU per planted PCI row and no other:\n{json:#}"
    );
    let mut wrong = Vec::new();
    for (address, target, integrated, _) in rows {
        let Some(gpu) = amd
            .iter()
            .find(|gpu| gpu.get("pci_id").and_then(serde_json::Value::as_str) == Some(address))
        else {
            wrong.push(format!("{address}: not reported"));
            continue;
        };
        let reported_target = gpu.get("gfx_target").and_then(serde_json::Value::as_str);
        let reported_integrated = gpu.get("is_apu").and_then(serde_json::Value::as_bool);
        if reported_target != Some(target) || reported_integrated != Some(*integrated) {
            wrong.push(format!(
                "{address}: expected {target}, integrated={integrated}; got \
                 gfx_target={reported_target:?}, is_apu={reported_integrated:?}"
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "GPUs reported with the wrong architecture or packaging:\n{}\n{json:#}",
        wrong.join("\n")
    );
}

#[then("the inspection reports the machine as having both an integrated and a discrete AMD GPU")]
async fn assert_both_gpu_categories(world: &mut E2eWorld) {
    let json = parsed_json(world);
    for field in ["has_amd_gpu", "has_apu", "has_discrete_amd"] {
        assert_eq!(
            json.get(field).and_then(serde_json::Value::as_bool),
            Some(true),
            "{field}:\n{json:#}"
        );
    }
}

#[then("the inspection reports the machine as having an integrated AMD GPU and no discrete one")]
async fn assert_integrated_and_no_discrete(world: &mut E2eWorld) {
    let json = parsed_json(world);
    for (field, expected) in [
        ("has_amd_gpu", true),
        ("has_apu", true),
        ("has_discrete_amd", false),
    ] {
        assert_eq!(
            json.get(field).and_then(serde_json::Value::as_bool),
            Some(expected),
            "{field}:\n{json:#}"
        );
    }
}

#[when("the user inspects that machine in full detail")]
async fn user_inspects_planted_machine_text(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--verbose"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user inspects that machine in machine-readable form")]
async fn user_inspects_planted_machine(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn inspection_str<'a>(json: &'a serde_json::Value, pointer: &str) -> &'a str {
    json.pointer(pointer)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("`examine --json` has no string at {pointer}:\n{json:#}"))
}

/// The `probe_failures` entries that are about the release file.
///
/// Matches either candidate path: every failure message names the file
/// actually read (`/etc/os-release` or, on a fallback-only host,
/// `/usr/lib/os-release`), so a filter that only matched the former would
/// silently drop a release-file failure on a fallback-only host before any
/// assertion below ever saw it.
fn os_release_failures(json: &serde_json::Value) -> Vec<String> {
    json.get("probe_failures")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no probe_failures array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|failure| failure.contains("os-release"))
        .map(str::to_owned)
        .collect()
}

#[then(expr = "the inspection reports the distribution {string} version {string} named {string}")]
async fn assert_reported_distribution(
    world: &mut E2eWorld,
    id: String,
    version: String,
    name: String,
) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(inspection_str(&json, "/distro_id"), id, "{json:#}");
    assert_eq!(
        inspection_str(&json, "/distro_version"),
        version,
        "{json:#}"
    );
    assert_eq!(inspection_str(&json, "/summary/distro"), name, "{json:#}");
}

#[then(expr = "the inspection reports the distribution family {string}")]
async fn assert_reported_distribution_family(world: &mut E2eWorld, like: String) {
    let json = parsed_json(world);
    assert_eq!(inspection_str(&json, "/distro_id_like"), like, "{json:#}");
}

#[then("the inspection reports no trouble reading the release file")]
async fn assert_os_release_read_cleanly(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(os_release_failures(&json), Vec::<String>::new(), "{json:#}");
}

#[then(
    expr = "the inspection's verdict is degraded, and its only failure is line {int} of the release file"
)]
async fn assert_degraded_by_os_release_alone(world: &mut E2eWorld, line: u32) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    // The GPU is what lets the verdict be `degraded` rather than `no-amd-gpu`.
    assert_eq!(
        json.get("has_amd_gpu").and_then(serde_json::Value::as_bool),
        Some(true),
        "the planted GPU was not found:\n{json:#}"
    );
    assert_eq!(
        inspection_str(&json, &format!("/{VERDICT_FIELD}")),
        "degraded",
        "{json:#}"
    );
    let failures: Vec<&str> = json
        .get("probe_failures")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no probe_failures array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert_eq!(
        failures,
        vec![format!(
            "/etc/os-release line {line} is not a plain assignment: \"export ID=debian\"; \
             the distro is not reported."
        )],
        "{json:#}"
    );
}

#[then(
    expr = "the inspection's verdict is degraded, and its only failure says the release file could not be read"
)]
async fn assert_degraded_by_unreadable_os_release(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    // The GPU is what lets the verdict be `degraded` rather than `no-amd-gpu`.
    assert_eq!(
        json.get("has_amd_gpu").and_then(serde_json::Value::as_bool),
        Some(true),
        "the planted GPU was not found:\n{json:#}"
    );
    assert_eq!(
        inspection_str(&json, &format!("/{VERDICT_FIELD}")),
        "degraded",
        "{json:#}"
    );
    let failures = os_release_failures(&json);
    assert_eq!(failures.len(), 1, "{json:#}");
    // Not an exact match on the OS's read-error text (e.g. "Is a directory
    // (os error 21)" on Linux), which this test does not mean to pin.
    assert!(
        failures[0].starts_with("/etc/os-release could not be read: ")
            && failures[0].ends_with("; the distro is not reported."),
        "{json:#}"
    );
}

#[then("the inspection reports no distribution")]
async fn assert_no_distribution(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(inspection_str(&json, "/distro_id"), "", "{json:#}");
    assert_eq!(inspection_str(&json, "/distro_version"), "", "{json:#}");
    // Not the "Ubuntu 24.04 LTS" the file assigns before the command.
    assert!(
        inspection_str(&json, "/summary/distro").starts_with("Linux ("),
        "{json:#}"
    );
}

#[then(
    expr = "the inspection says line {int} of the release file is not a plain assignment, in its failures and in the distribution name"
)]
async fn assert_os_release_line_reported(world: &mut E2eWorld, line: u32) {
    let json = parsed_json(world);
    let reason =
        format!("/etc/os-release line {line} is not a plain assignment: \"export ID=debian\"");
    // `probe_failures` is what a tool reads; the distribution name is what the
    // person reading `rocm examine` sees.
    assert_eq!(
        os_release_failures(&json),
        vec![format!("{reason}; the distro is not reported.")],
        "{json:#}"
    );
    assert_eq!(
        inspection_str(&json, "/summary/distro"),
        format!("Linux ({reason})"),
        "{json:#}"
    );
}

/// Write the stub's ~203KiB `payload.json` and return its path.
///
/// Shared by the three stub scenarios below, which differ only in what the
/// script does after printing it.
fn write_stub_payload(world: &E2eWorld) -> PathBuf {
    let bin_dir = stub_bin_dir(world);
    std::fs::create_dir_all(&bin_dir).expect("failed to create the amd-smi stub directory");

    // The payload is built here rather than in the script so its size is set in
    // Rust, where the constant explaining it lives.
    let gpus: Vec<serde_json::Value> = (0..STUB_GPU_COUNT)
        .map(|index| {
            serde_json::json!({
                "gpu": index,
                "asic": {
                    // Only GPU 0 gets the name the assertions look for, so a
                    // quote that kept the tail instead of the head fails them.
                    "market_name": if index == 0 {
                        STUB_FIRST_GPU_MARKET_NAME
                    } else {
                        STUB_MARKET_NAME
                    },
                    "vendor_id": "0x1002",
                    "device_id": format!("0x{index:04x}"),
                    // amd-smi's real `static -a` output per GPU is far wider
                    // than the handful of fields worth asserting on; this
                    // stands in for that bulk.
                    "padding": "0".repeat(64),
                }
            })
        })
        .collect();
    let payload = bin_dir.join("payload.json");
    std::fs::write(
        &payload,
        serde_json::to_string(&gpus).expect("failed to render the stub amd-smi payload"),
    )
    .expect("failed to write the stub amd-smi payload");
    payload
}

/// Install an executable stub `amd-smi` whose script body is `body`.
///
/// Most callers give a body that answers every probe the snapshot makes
/// (`static` and `monitor`) the same way, because which probe it is does not
/// matter to a test about output size. The exception is the scenario that needs
/// the two probes to differ, which branches on `$1` — the subcommand, and the
/// first argument at both call sites in `gather_gpu_snapshot`.
///
/// Written via [`rocm_core::fake_executable::write_fake_executable`], not
/// `std::fs::write`: these scenarios need only Linux, not a GPU, so they run on
/// the lane that executes up to 64 of them at once, and a plain write leaks a
/// write fd into another thread's child, making the first run of this stub fail
/// intermittently with `ETXTBSY`. See that module's docs for the race.
fn write_amd_smi_stub(world: &E2eWorld, body: &str) {
    let stub = stub_bin_dir(world).join("amd-smi");
    rocm_core::fake_executable::write_fake_executable(&stub, format!("#!/bin/sh\n{body}\n"))
        .expect("failed to write the amd-smi stub");
}

#[given("amd-smi reports more output than a pipe buffer holds")]
async fn stub_amd_smi_with_large_output(world: &mut E2eWorld) {
    let payload = write_stub_payload(world);
    write_amd_smi_stub(world, &format!("exec cat {}", payload.display()));
}

#[given("amd-smi prints more than a pipe buffer holds and then stalls")]
async fn stub_amd_smi_that_stalls_after_printing(world: &mut E2eWorld) {
    let payload = write_stub_payload(world);
    // Print first, then stall: the order is what makes the timeout error quote
    // the payload, which is the thing the bound has to cut down. A stub that
    // only slept would time out with nothing to quote and the note would be
    // short however this is implemented.
    //
    // The sleep only has to outlast the 2s probe budget. It is kept short
    // anyway because killing the stub shell does not reliably kill a `sleep`
    // the shell forked, and an orphan that outlives the scenario by half a
    // minute is a nuisance on a shared runner.
    write_amd_smi_stub(world, &format!("cat {}\nsleep 10", payload.display()));
}

#[given("amd-smi answers the first probe and then stalls on the second")]
async fn stub_amd_smi_that_stalls_only_on_monitor(world: &mut E2eWorld) {
    let payload = write_stub_payload(world);
    // `gather_gpu_snapshot` runs `static` first and returns at the first probe
    // that fails, so a stub that stalls on everything never reaches the
    // `monitor` branch at all. Branching on the subcommand is the only way to
    // get there: `static` answers normally, `monitor` prints and then stalls
    // past the 2s probe budget.
    //
    // Same short sleep as the stall-everything stub above, and for the same
    // reason: killing the stub shell does not reliably kill a `sleep` it
    // forked.
    write_amd_smi_stub(
        world,
        &format!(
            "if [ \"$1\" = monitor ]; then\n  cat {payload}\n  sleep 10\nelse\n  cat {payload}\nfi",
            payload = payload.display()
        ),
    );
}

/// Where the stub records that it ran, so the decline can be asserted as "never
/// spawned" rather than merely "reported unavailable".
fn stub_ran_marker(world: &E2eWorld) -> PathBuf {
    stub_bin_dir(world).join("amd-smi-ran")
}

#[given("the KFD device cannot be opened")]
async fn kfd_device_cannot_be_opened(world: &mut E2eWorld) {
    // A stub that *would* answer perfectly well, and a marker that records it
    // running. The point of the gate is that neither ever happens: a scenario
    // whose stub could not have answered anyway would pass against a gate that
    // had been deleted.
    let payload = write_stub_payload(world);
    let marker = stub_ran_marker(world);
    write_amd_smi_stub(
        world,
        &format!(
            "touch {marker}\nexec cat {payload}",
            marker = marker.display(),
            payload = payload.display()
        ),
    );

    // Inside the isolated root and never created. The decline must name this
    // path, which is what proves the daemon read the seam rather than falling
    // back to `/dev/kfd` -- a host-dependent answer that would make the
    // scenario pass for the wrong reason on a lane with no GPU.
    let absent = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("absent-kfd-device");
    world
        .command_env
        .push((KFD_DEVICE_SEAM, absent.into_os_string()));
}

#[when("the daemon gathers a bridge snapshot")]
async fn daemon_gathers_bridge_snapshot(world: &mut E2eWorld) {
    let rocmd = crate::rocmd_binary();

    let mut command = std::process::Command::new(rocmd);
    command.arg("bridge-snapshot");
    world.isolate_cmd(&mut command);

    // `resolve_amd_smi_binary` looks in two places before `PATH`, and NEITHER is
    // covered by `isolate_env`: `default_data_dir()/runtimes/registry` and the
    // home fallbacks both resolve through `runtime_home_dir()`, which reads the
    // real `$HOME` (`BaseDirs::new()`) rather than `ROCM_CLI_DATA_DIR`. On a host
    // carrying a managed SDK under `~/.rocm`, the real `amd-smi` would therefore
    // win and the stub would never run -- the scenario would fail on the size
    // assertion and blame the pipe-drain defect for an environment problem.
    //
    // So point `HOME` at the isolated root for this invocation only. Scoped here
    // rather than added to `isolate_env`, because other scenarios deliberately
    // inherit the real HOME/XDG environment -- `pty_env` is where the isolated
    // HOME lives, and it documents why it applies to interactive sessions only
    // -- and they would change behaviour if it moved.
    let isolated_home = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_path_buf();
    command.env("HOME", &isolated_home);

    // With both managed-SDK lookups now rooted in an empty isolated tree,
    // `resolve_amd_smi_binary` falls through to the bare `PATH` name below.
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(
        std::iter::once(stub_bin_dir(world)).chain(std::env::split_paths(&inherited)),
    )
    .expect("failed to build the stub PATH");
    command.env("PATH", path);

    // The `/dev/kfd` pre-flight in `rocm_core::amd_smi_json` (EAI-8457) refuses
    // to spawn `amd-smi` at all when the device cannot be opened, and the lane
    // that runs these scenarios per PR has no `/dev/kfd`. Without a seam the
    // stub would never be reached and all three scenarios would assert against
    // a decline instead of the pipe-drain behaviour they are about.
    //
    // `ROCM_CLI_TEST_HOST_ROOT` cannot do this job: the gate deliberately keeps
    // the real node's veto, so a simulated root can only ever make it decline.
    // The `e2e-test-hooks` path seam can, and it moves the gate rather than
    // disabling it -- the daemon still opens the file named here before it
    // spawns anything, which is why a plain readable file is enough to stand in
    // for a healthy device. The companion scenario points the same variable at
    // an absent path to exercise the other branch.
    let kfd_stand_in = isolated_home.join("kfd-stand-in");
    std::fs::write(&kfd_stand_in, b"").expect("failed to plant the stand-in KFD node");
    command.env(KFD_DEVICE_SEAM, &kfd_stand_in);
    // Applied after the default above so a scenario that pushed its own value
    // -- the declined branch does -- wins over it.
    for (key, value) in &world.command_env {
        command.env(key, value);
    }

    let output = command
        .output()
        .expect("failed to run rocmd bridge-snapshot");
    world.cli_output = Some(String::from_utf8_lossy(&output.stdout).into_owned());
    // Kept rather than dropped: when the snapshot comes back degraded the
    // reason is usually here, and a failure that quotes only the JSON leaves
    // the next reader guessing.
    world.cli_stderr = Some(String::from_utf8_lossy(&output.stderr).into_owned());
    world.cli_rc = Some(output.status.code().unwrap_or(-1));
}

#[then("the snapshot reports amd-smi as available and carries every GPU it described")]
async fn assert_telemetry_survived_large_output(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no rocmd exit status recorded");
    let stdout = world.cli_output.as_ref().expect("no rocmd output recorded");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(rc, 0, "rocmd bridge-snapshot failed:\n{stdout}\n{stderr}");

    let snapshot: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("bridge-snapshot did not emit JSON: {error}\n{stderr}"));
    let gpu = &snapshot["gpu"];

    assert_eq!(
        gpu["amd_smi_available"],
        serde_json::Value::Bool(true),
        "amd-smi answered with a valid document, so the only thing that can have made it \
         unavailable is this side failing to read it: note={:?}\n{stderr}",
        gpu["note"]
    );
    // Both probes, because `gather_gpu_snapshot` gives up on the first failure
    // and reports what it already has: a `monitor` probe killed by the very
    // defect this scenario is named for still leaves `amd_smi_available: true`
    // with a full `static_snapshot`, and only the note and the missing
    // `monitor_snapshot` say otherwise. Asserting the first probe alone would
    // let half the symptom through.
    for probe in ["static_snapshot", "monitor_snapshot"] {
        assert_eq!(
            gpu[probe].as_array().map(Vec::len),
            Some(STUB_GPU_COUNT),
            "{probe} must carry every GPU amd-smi described; a short read is the same defect \
             arriving quietly rather than as a timeout. note={:?}\n{stderr}",
            gpu["note"]
        );
    }
    assert_eq!(
        gpu["note"],
        serde_json::Value::Null,
        "a snapshot that read both probes in full has nothing to explain\n{stderr}"
    );
}

/// The ceiling the stalled-probe note must stay under.
///
/// Set against `run_with_timeout`'s 2000-character quote bound plus the error
/// chain around it, and ~52x below the ~203KiB payload the stub prints, so this
/// asks "is it bounded at all" rather than pinning a constant that is a tuning
/// decision.
const MAX_NOTE_CHARS: usize = 4000;

#[then("the snapshot reports amd-smi as unavailable with a bounded note naming the timeout")]
async fn assert_stalled_probe_note_is_bounded(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no rocmd exit status recorded");
    let stdout = world.cli_output.as_ref().expect("no rocmd output recorded");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    // The snapshot is still a successful snapshot: a probe that timed out
    // degrades the GPU section, it does not fail the command.
    assert_eq!(rc, 0, "rocmd bridge-snapshot failed:\n{stdout}\n{stderr}");

    let snapshot: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("bridge-snapshot did not emit JSON: {error}\n{stderr}"));
    let gpu = &snapshot["gpu"];

    assert_eq!(
        gpu["amd_smi_available"],
        serde_json::Value::Bool(false),
        "a probe that never returned cannot have reported a GPU: {gpu}"
    );
    let note = gpu["note"]
        .as_str()
        .unwrap_or_else(|| panic!("a degraded snapshot must explain itself: {gpu}"));

    // What the note claims, asserted where it is claimed. The outer context
    // alone ("failed to launch") named the wrong thing; `{error:#}` is what
    // puts the timeout in front of a reader, and nothing else checks that.
    assert!(
        note.contains("failed to launch amd-smi static"),
        "the note must still say which probe gave up: {note:?}"
    );
    assert!(
        note.contains("exceeded 2s timeout"),
        "the note must name the timeout rather than blaming the launch: {note:?}"
    );

    // And the bound, checked on the same note, because the two pull against
    // each other: dropping the child's output entirely would satisfy the size
    // check while losing the diagnostic, and keeping all of it costs the
    // automation and audit logs the payload's size every 60s. Both sides are
    // asserted, and the quote assertion is what holds up the first half:
    // `truncate_to_chars(output, 0)` is exactly `"...[truncated]"`, so a quote
    // bound of zero would satisfy the marker and the size without keeping a
    // byte of what amd-smi said.
    assert!(
        note.contains(STUB_FIRST_GPU_MARKET_NAME),
        "the note must keep the head of what amd-smi printed, not just say that it was \
         shortened: {note:?}"
    );
    assert!(
        note.contains("...[truncated]"),
        "a shortened note must say so, or a reader takes the head for the whole: {note:?}"
    );
    let length = note.chars().count();
    assert!(
        length <= MAX_NOTE_CHARS,
        "the note must be bounded before it reaches the bridge snapshot and the automation \
         logs, but amd-smi's {STUB_GPU_COUNT}-GPU payload produced {length} characters"
    );
}

#[then("the snapshot says amd-smi was never launched and names the device")]
async fn assert_snapshot_declined_the_launch(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no rocmd exit status recorded");
    let stdout = world.cli_output.as_ref().expect("no rocmd output recorded");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    // A declined probe degrades the GPU section the same way a timed-out one
    // does; it must not fail the command.
    assert_eq!(rc, 0, "rocmd bridge-snapshot failed:\n{stdout}\n{stderr}");

    let snapshot: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("bridge-snapshot did not emit JSON: {error}\n{stderr}"));
    let gpu = &snapshot["gpu"];

    assert_eq!(
        gpu["amd_smi_available"],
        serde_json::Value::Bool(false),
        "a launch that was refused cannot have reported a GPU: {gpu}"
    );
    let note = gpu["note"]
        .as_str()
        .unwrap_or_else(|| panic!("a degraded snapshot must explain itself: {gpu}"));
    assert!(
        note.contains("declined to launch"),
        "the note must say the launch was refused, not blame the binary or a timeout: {note:?}"
    );

    // The device this run was pointed at, not `/dev/kfd`. On a lane with no GPU
    // the gate declines either way, so without this the scenario would pass
    // against a build that ignored the seam entirely -- and would then be
    // asserting the runner's own missing device rather than the gate.
    let expected = world
        .command_env
        .iter()
        .find(|(key, _)| *key == KFD_DEVICE_SEAM)
        .map(|(_, value)| value.to_string_lossy().into_owned())
        .expect("the scenario must have pointed the pre-flight at an absent device");
    assert!(
        note.contains(&expected),
        "the note must name the device the pre-flight actually probed ({expected}): {note:?}"
    );

    // The load-bearing half: the gate's claim is that nothing is spawned, which
    // a note alone does not establish. The stub would have answered this probe
    // perfectly, so the marker's absence is the only evidence that the refusal
    // happened before the launch rather than after a failed one.
    let marker = stub_ran_marker(world);
    assert!(
        !marker.exists(),
        "the pre-flight must refuse before the spawn, but the stub amd-smi ran and left \
         {}",
        marker.display()
    );
}

#[then(
    "the snapshot keeps the first probe's GPUs and explains the second with a bounded note naming the timeout"
)]
async fn assert_partial_snapshot_note_names_the_monitor_timeout(world: &mut E2eWorld) {
    let rc = world.cli_rc.expect("no rocmd exit status recorded");
    let stdout = world.cli_output.as_ref().expect("no rocmd output recorded");
    let stderr = world.cli_stderr.as_deref().unwrap_or("");
    assert_eq!(rc, 0, "rocmd bridge-snapshot failed:\n{stdout}\n{stderr}");

    let snapshot: serde_json::Value = serde_json::from_str(stdout)
        .unwrap_or_else(|error| panic!("bridge-snapshot did not emit JSON: {error}\n{stderr}"));
    let gpu = &snapshot["gpu"];

    // The distinguishing state of this half of `gather_gpu_snapshot`: the
    // `static` probe answered, so amd-smi is available and its snapshot is
    // whole; only `monitor` is missing. Asserting all three together is what
    // makes this the `monitor` branch rather than examine-25's `static` one.
    assert_eq!(
        gpu["amd_smi_available"],
        serde_json::Value::Bool(true),
        "the first probe answered in full, so amd-smi is present: {gpu}"
    );
    assert_eq!(
        gpu["static_snapshot"].as_array().map(Vec::len),
        Some(STUB_GPU_COUNT),
        "a probe that timed out must not cost the probe that succeeded its result: note={:?}",
        gpu["note"]
    );
    assert_eq!(
        gpu["monitor_snapshot"],
        serde_json::Value::Null,
        "the probe that timed out has no result to report: {gpu}"
    );

    let note = gpu["note"]
        .as_str()
        .unwrap_or_else(|| panic!("a degraded snapshot must explain itself: {gpu}"));

    // The `monitor` branch renders `{error:#}` just as the `static` branch
    // does, and nothing else reaches it. Reverting that one line leaves a note
    // that names only the launch, so the timeout assertion below is what pins
    // it.
    assert!(
        note.contains("failed to launch amd-smi monitor"),
        "the note must say which of the two probes gave up: {note:?}"
    );
    assert!(
        note.contains("exceeded 2s timeout"),
        "the note must name the timeout rather than blaming the launch: {note:?}"
    );
    // The same pair as examine-25, for the same reason: the marker and the
    // size are both satisfied by a note that quotes nothing, so the quote is
    // asserted too.
    assert!(
        note.contains(STUB_FIRST_GPU_MARKET_NAME),
        "the note must keep the head of what the monitor probe printed, not just say that it \
         was shortened: {note:?}"
    );
    assert!(
        note.contains("...[truncated]"),
        "a shortened note must say so, or a reader takes the head for the whole: {note:?}"
    );
    let length = note.chars().count();
    assert!(
        length <= MAX_NOTE_CHARS,
        "this note travels to the same automation and audit logs as examine-25's, so it needs \
         the same bound, but amd-smi's {STUB_GPU_COUNT}-GPU payload produced {length} characters"
    );
}

// ── Windows display driver ─────────────────────────────────────────

/// The first day not counted as older: the release of the first HIP SDK for
/// Windows, `FIRST_HIP_SDK_FOR_WINDOWS` in `rocm_core::windows_driver`.
///
/// Repeated here on purpose. The step judges the CLI's verdict against the day
/// the documentation names, so a verdict computed from a drifted constant would
/// not agree with it. Dates are `yyyy-MM-dd`, which order as text.
const FIRST_HIP_SDK_FOR_WINDOWS_DAY: &str = "2023-07-27";

/// The driver record the machine-readable form carries, if it carries one.
pub(crate) fn windows_driver_record(json: &serde_json::Value) -> Option<&serde_json::Value> {
    json.pointer("/summary/driver/windows")
}

/// What the machine-readable form says about the driver's age, worked out from
/// its date and not from the verdict it carries, so the verdict can be held
/// against it.
fn age_expected_from_date(record: &serde_json::Value) -> &'static str {
    match record.get("date").and_then(serde_json::Value::as_str) {
        None => "unknown",
        Some(date) if date < FIRST_HIP_SDK_FOR_WINDOWS_DAY => "predates_first_hip_sdk",
        Some(_) => "not_older",
    }
}

#[then(
    "the inspection reports the display driver's version and date as the machine-readable form does"
)]
async fn assert_examine_reports_driver_version_and_date(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let text = world
        .cli_other_output
        .as_ref()
        .expect("no readable inspection");
    let record = windows_driver_record(&json).unwrap_or_else(|| {
        panic!("the machine-readable form carries no Windows driver record:\n{json:#}")
    });
    let version = record
        .get("version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    assert!(!version.is_empty(), "{record:#}");
    assert_eq!(field_value(text, "driver_version"), Some(version), "{text}");
    // A version with no date would map to "unknown", and the age steps of this
    // scenario, `diagnose-41` and `driver-install-04` would all stay green on
    // it. The probe reads the date from the same device record as the
    // version, so on the lane it must be there.
    let date = record
        .get("date")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    assert!(
        date.len() == 10 && date.as_bytes()[4] == b'-' && date.as_bytes()[7] == b'-',
        "a driver version was read but no yyyy-MM-dd date came with it: {record:#}"
    );
    assert_eq!(field_value(text, "driver_date"), Some(date), "{text}");
}

#[then("the inspection calls the driver old only when its date is before 27 July 2023")]
async fn assert_examine_driver_age_follows_the_date(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let text = world
        .cli_other_output
        .as_ref()
        .expect("no readable inspection");
    let record = windows_driver_record(&json)
        .unwrap_or_else(|| panic!("no Windows driver record in the machine-readable form"));
    let expected = age_expected_from_date(record);
    assert_eq!(
        record.get("age").and_then(serde_json::Value::as_str),
        Some(expected),
        "the machine-readable verdict does not follow the driver date:\n{record:#}"
    );
    let age = field_value(text, "driver_age").unwrap_or_else(|| panic!("no driver_age:\n{text}"));
    let expected_start = match expected {
        "predates_first_hip_sdk" => "older than the first HIP SDK for Windows",
        "not_older" => "not older than the first HIP SDK for Windows",
        _ => "unknown",
    };
    assert!(
        age.starts_with(expected_start),
        "driver_age should start with {expected_start:?} for {record:#}, got: {age}"
    );
    // Whatever the verdict, the text says the minimum is not established. It
    // must never present the date as a compatibility requirement.
    assert!(
        expected == "unknown" || age.contains("not established"),
        "{age}"
    );
}

#[then("the report names the machine's GPU target")]
async fn assert_report_names_a_gpu_target(world: &mut E2eWorld) {
    let text = world
        .cli_other_output
        .as_ref()
        .expect("no readable inspection");
    assert!(
        field_value(text, "detected_gfx_target").is_some_and(|target| target.starts_with("gfx")),
        "the report names no GPU target:\n{text}"
    );
}

#[then("the machine-readable form lists an AMD GPU with that same target")]
async fn assert_listed_gpu_has_the_reported_target(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let text = world
        .cli_other_output
        .as_ref()
        .expect("no readable inspection");
    let reported = field_value(text, "detected_gfx_target")
        .unwrap_or_else(|| panic!("the report names no GPU target:\n{text}"));
    let listed: Vec<&str> = json["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|gpu| gpu["is_amd"].as_bool() == Some(true))
        .filter_map(|gpu| gpu["gfx_target"].as_str())
        .collect();
    assert!(
        listed.contains(&reported),
        "the report names {reported} but the AMD GPUs listed carry {listed:?}:\n{json:#}"
    );
}

// ── ROCDXG reachable through LD_LIBRARY_PATH ───────────────────────

/// Plant a WSL machine under the simulated host root: `/dev/dxg`, DXCore, and
/// `librocdxg.so` under `/opt/rocm`, plus a stand-in `ldconfig` first on PATH
/// whose cache does not list the library. `LD_LIBRARY_PATH` is set explicitly
/// (to `loader_path`, possibly empty) so the runner's own value, which may name
/// a real `/opt/rocm/lib`, cannot decide the scenario.
fn plant_wsl_machine_with_unregistered_rocdxg(world: &mut E2eWorld, loader_path: &str) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host = root.join("host-root");
    std::fs::create_dir_all(host.join("dev")).expect("failed to create planted /dev");
    std::fs::write(host.join("dev/dxg"), "").expect("failed to plant /dev/dxg");
    std::fs::create_dir_all(host.join("usr/lib/wsl/lib"))
        .expect("failed to create planted WSL lib");
    std::fs::write(host.join("usr/lib/wsl/lib/libdxcore.so"), "")
        .expect("failed to plant libdxcore.so");
    std::fs::create_dir_all(host.join("opt/rocm/lib")).expect("failed to create planted ROCm lib");
    std::fs::write(host.join("opt/rocm/lib/librocdxg.so"), "")
        .expect("failed to plant librocdxg.so");
    let bin = root.join("fake-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the fake PATH dir");
    // A readable cache that simply lacks the library: `None` (ldconfig could not
    // run) would be a different case, and one the verdict must not read as "no".
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("ldconfig"),
        "#!/bin/sh\necho '\tlibc.so.6 (libc6,x86-64) => /lib/x86_64-linux-gnu/libc.so.6'\n",
    )
    .expect("failed to write the fake ldconfig");
    push_planted_wsl_machine_env(world, loader_path);
}

/// Hand the planted WSL machine to the next `rocm` invocation. Separate from the
/// planting so a scenario that runs a second command on the same machine can give
/// it the same environment: the scenario env is consumed by each run.
fn push_planted_wsl_machine_env(world: &mut E2eWorld, loader_path: &str) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let path = std::env::join_paths(std::iter::once(root.join("fake-bin")).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .expect("PATH entries cannot hold a separator");
    world.command_env.push(("PATH", path));
    world
        .command_env
        .push(("LD_LIBRARY_PATH", loader_path.into()));
    world.command_env.push((
        "ROCM_CLI_TEST_HOST_ROOT",
        root.join("host-root").into_os_string(),
    ));
}

/// The WSL machine of the ROCDXG-missing scenarios, plus a Windows host that
/// answers the guest's display query with one AMD adapter, so the report has a
/// GPU target while the distro has no usable path to it. The answer is a stand-in
/// `powershell.exe` on the planted `PATH`, which is where the guest looks for the
/// host's PowerShell.
#[given(
    "a WSL machine whose Windows host has an AMD GPU but whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH"
)]
async fn wsl_machine_with_a_host_gpu_and_no_rocdxg(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin");
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("powershell.exe"),
        "#!/bin/sh\ncat <<'ROW'\nGPU\tAMD Radeon RX 9070 XT\t32.0.21013.1000\tPCI\\VEN_1002&DEV_7550&SUBSYS_24161002&REV_C0\\6&3a1b7c2&0&00000019\t2026-05-02\tAMD\nROW\n",
    )
    .expect("failed to write the stand-in powershell.exe");
}

#[given("a WSL machine whose ROCDXG library is on LD_LIBRARY_PATH but not in the linker cache")]
async fn wsl_machine_with_rocdxg_on_the_loader_path(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "/opt/rocm/lib");
}

#[given("a WSL machine whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH")]
async fn wsl_machine_with_rocdxg_nowhere_the_loader_looks(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
}

/// A WSL machine with no GPU device and no dxcore library: the kernel's own
/// build string says WSL2 (`wsl_signals_indicate_wsl` trusts it on its own) and
/// nothing else is planted, so the distro has no path to the GPU at all.
///
/// Unlike its sibling WSL Given steps it leaves `PATH` and `LD_LIBRARY_PATH`
/// alone: `wsl_driver_summary` decides `wsl_gpu_plumbing_missing` from the
/// missing device and dxcore library before it looks at where the ROCDXG library
/// is, so nothing about the loader can change the answer.
#[given("a WSL machine with no GPU device or library")]
async fn wsl_machine_with_no_gpu_device_or_library(world: &mut E2eWorld) {
    let host_root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(host_root.join("proc")).expect("failed to create planted /proc");
    std::fs::write(
        host_root.join("proc/version"),
        "Linux version 6.6.87.2-microsoft-standard-WSL2 (root@build) (gcc) #1 SMP\n",
    )
    .expect("failed to plant /proc/version");
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

#[given(
    "a WSL machine whose ROCDXG library sits beside the ROCm runtime but is in neither the linker cache nor LD_LIBRARY_PATH"
)]
async fn wsl_machine_with_rocdxg_beside_the_runtime(world: &mut E2eWorld) {
    // The same machine as the control above, plus the runtime that opens the
    // library: the only difference between the two scenarios, so the verdict can
    // only turn on it.
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let lib = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root/opt/rocm/lib");
    std::fs::write(lib.join("libhsa-runtime64.so.1"), "")
        .expect("failed to plant libhsa-runtime64.so.1");
}

#[then(expr = "the inspection reports the ROCDXG driver status {string}")]
async fn assert_rocdxg_driver_status(world: &mut E2eWorld, status: String) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(
        inspection_str(&json, "/summary/driver/status"),
        status,
        "{json:#}"
    );
}

fn assert_rocdxg_sources(
    world: &E2eWorld,
    in_cache: bool,
    on_loader_path: bool,
    beside_runtime: bool,
) {
    let json = parsed_json(world);
    let flag = |pointer: &str| {
        json.pointer(pointer)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(|| panic!("`examine --json` has no boolean at {pointer}:\n{json:#}"))
    };
    // The library itself is on disk in every scenario, so the verdict turns on
    // the loader sources alone.
    assert!(flag("/summary/wsl/librocdxg"), "{json:#}");
    assert_eq!(
        flag("/summary/wsl/ldconfig_librocdxg"),
        in_cache,
        "{json:#}"
    );
    assert_eq!(
        flag("/summary/wsl/librocdxg_on_ld_library_path"),
        on_loader_path,
        "{json:#}"
    );
    assert_eq!(
        flag("/summary/wsl/librocdxg_beside_runtime"),
        beside_runtime,
        "{json:#}"
    );
}

#[then(
    "the inspection reports the ROCDXG library as on LD_LIBRARY_PATH and not in the linker cache"
)]
async fn assert_rocdxg_only_on_the_loader_path(world: &mut E2eWorld) {
    assert_rocdxg_sources(world, false, true, false);
}

#[then(
    "the inspection reports the ROCDXG library as in neither the linker cache nor LD_LIBRARY_PATH"
)]
async fn assert_rocdxg_in_neither_source(world: &mut E2eWorld) {
    assert_rocdxg_sources(world, false, false, false);
}

#[then(
    "the inspection reports the ROCDXG library as beside the runtime and in neither the linker cache nor LD_LIBRARY_PATH"
)]
async fn assert_rocdxg_only_beside_the_runtime(world: &mut E2eWorld) {
    assert_rocdxg_sources(world, false, false, true);
}

/// The `driver_detail` line is the CLI's own advice about what is wrong. It is
/// asserted beside the status so that a message naming a registration the
/// workload does not need cannot ride along with a verdict that says ready.
fn rocdxg_driver_detail(world: &E2eWorld) -> String {
    let json = parsed_json(world);
    inspection_str(&json, "/summary/driver/detail").to_owned()
}

#[then(
    "the inspection's driver detail does not send the user to register the library with ldconfig"
)]
async fn assert_rocdxg_detail_asks_for_no_registration(world: &mut E2eWorld) {
    let detail = rocdxg_driver_detail(world);
    assert!(
        !detail.contains("ldconfig"),
        "the library loads through LD_LIBRARY_PATH, so the detail must not name the cache: {detail}"
    );
}

#[then("the inspection's driver detail says the library is missing from the linker cache")]
async fn assert_rocdxg_detail_names_the_cache(world: &mut E2eWorld) {
    let detail = rocdxg_driver_detail(world);
    assert!(
        detail.contains("ldconfig:librocdxg.so"),
        "nothing lets the loader find the library, so the detail must say so: {detail}"
    );
}

// ── Both reports agree whether `rocminfo` is installed ─────────────

/// Plant a stand-in `rocminfo` in `dir`. It prints nothing and succeeds, so the
/// probe finds the tool installed and, having seen no agent in its output, does
/// not claim the GPU works: the scenarios turn on whether it is found, not on
/// what it says.
fn plant_stand_in_rocminfo(dir: &std::path::Path) {
    plant_rocminfo_script(dir, "#!/bin/sh\nexit 0\n");
}

/// Plant a stand-in `rocminfo` in `dir` that runs `script`, a shell script.
fn plant_rocminfo_script(dir: &std::path::Path, script: &str) {
    std::fs::create_dir_all(dir).expect("failed to create the stand-in rocminfo directory");
    rocm_core::fake_executable::write_fake_executable(&dir.join("rocminfo"), script)
        .expect("failed to write the stand-in rocminfo");
}

/// Replace the `PATH` the planted WSL machine gives the next `rocm` run with
/// `entries`, then the machine's `fake-bin` (its stand-in `ldconfig`), then the
/// runner's own entries that hold no `rocminfo`, so a runner with ROCm installed
/// cannot be the reason the tool reads as found. How the runner's entries are
/// resolved and filtered is [`e2e_cucumber::planted_path::planted_path_entries`].
///
/// An entry that is an empty path is how a test writes the empty `PATH` entry
/// the shell reads as the current directory.
fn set_planted_wsl_path(world: &mut E2eWorld, entries: &[PathBuf]) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // The runner's relative entries are resolved from this process's directory
    // before they are checked, because the child may run from another one.
    let path = std::env::join_paths(e2e_cucumber::planted_path::planted_path_entries(
        entries,
        &root.join("fake-bin"),
        &std::env::var_os("PATH").unwrap_or_default(),
        &std::env::current_dir().expect("the harness has a working directory"),
        e2e_cucumber::planted_path::dir_holds_tool,
    ))
    .expect("PATH entries cannot hold a separator");
    world.command_env.retain(|(key, _)| *key != "PATH");
    world.command_env.push(("PATH", path));
}

#[given("a WSL machine whose rocminfo is in a PATH directory")]
async fn wsl_machine_with_rocminfo_on_path(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let tools = root.join("rocminfo-bin");
    plant_stand_in_rocminfo(&tools);
    set_planted_wsl_path(world, &[tools]);
}

#[given("a WSL machine whose rocminfo never answers")]
async fn wsl_machine_whose_rocminfo_never_answers(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let tools = root.join("rocminfo-bin");
    // `exec` makes the sleep the process the CLI started, so the CLI's deadline
    // kills it and no process is left holding the pipes. The sleep is named by
    // path because the planted `PATH` leaves out every runner directory that
    // holds a `rocminfo`, which on the Instinct lane's runner left neither
    // `/usr/bin` nor `/bin` in it. A bare `sleep` is then not found, the stand-in
    // exits 127 at once and the probe reads that as "no GPU seen".
    plant_rocminfo_script(&tools, "#!/bin/sh\nexec /bin/sleep 120\n");
    set_planted_wsl_path(world, &[tools]);
}

/// The machine of `examine-36` and `examine-38`: the only `rocminfo` is in
/// `work`, the directory `rocm` is started from, and `path_entry` is the first
/// entry of its `PATH`. The two scenarios differ in nothing else, so the answer
/// can only turn on whether that entry names the working directory: `.` does,
/// and an empty entry does not (the lookup skips it). That is also what shows
/// `command_dir` reaches the `rocm` child: with `.` the stand-in is found only
/// if `rocm` really runs from `work`.
fn plant_wsl_machine_with_rocminfo_only_in_the_working_directory(
    world: &mut E2eWorld,
    path_entry: PathBuf,
) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let work = root.join("work");
    plant_stand_in_rocminfo(&work);
    set_planted_wsl_path(world, &[path_entry]);
    // A "not installed" answer would also come out if the stand-in could not be
    // reached at all, so show it can: started by bare name from `work` with this
    // PATH, it must run, which only an entry that names `work` (or the empty
    // entry, which `execvp` reads as `work`) makes possible.
    let path = world
        .command_env
        .iter()
        .rev()
        .find_map(|(key, value)| (*key == "PATH").then(|| value.clone()))
        .expect("the planted PATH was just set");
    let reached = std::process::Command::new("rocminfo")
        .env("PATH", path)
        .current_dir(&work)
        .status()
        .expect("the stand-in must resolve through the first PATH entry");
    assert!(reached.success(), "the stand-in rocminfo failed: {reached}");
    world.command_dir = Some(work);
}

#[given(
    "a WSL machine whose only rocminfo is in the directory the command runs from, with an empty entry on PATH"
)]
async fn wsl_machine_with_rocminfo_only_behind_an_empty_path_entry(world: &mut E2eWorld) {
    plant_wsl_machine_with_rocminfo_only_in_the_working_directory(world, PathBuf::new());
}

#[given(
    "a WSL machine whose only rocminfo is in the directory the command runs from, with that directory named on PATH"
)]
async fn wsl_machine_with_rocminfo_only_on_a_path_entry_naming_the_working_directory(
    world: &mut E2eWorld,
) {
    plant_wsl_machine_with_rocminfo_only_in_the_working_directory(world, PathBuf::from("."));
}

/// A directory name that is not valid Unicode: the byte 0xff is never UTF-8.
#[cfg(unix)]
fn directory_name_that_is_not_unicode() -> std::ffi::OsString {
    use std::os::unix::ffi::OsStrExt as _;

    std::ffi::OsStr::from_bytes(b"rocminfo-bin-\xff").to_owned()
}

/// Windows file names are UTF-16 and a lone surrogate would stand in for the
/// byte; the scenario that asks for this name is `@requires-os:linux`, so
/// reaching this is a harness mistake.
#[cfg(not(unix))]
fn directory_name_that_is_not_unicode() -> std::ffi::OsString {
    panic!("a directory name that is not valid Unicode is planted on Linux only")
}

#[given(
    "a WSL machine whose rocminfo sits in a PATH directory with a name that is not valid Unicode"
)]
async fn wsl_machine_with_rocminfo_in_a_directory_that_is_not_unicode(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "");
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let tools = root.join(directory_name_that_is_not_unicode());
    plant_stand_in_rocminfo(&tools);
    set_planted_wsl_path(world, &[tools]);
}

/// Both reports of one `rocm examine --json` run say whether `rocminfo` is
/// installed: `summary.wsl.rocminfo` from the host summary and `wsl.rocminfo`
/// from the examination. Asked together so the pair cannot disagree unseen.
fn rocminfo_answers(world: &E2eWorld) -> (bool, bool) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let answer = |pointer: &str| {
        json.pointer(pointer)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(|| panic!("`examine --json` has no boolean at {pointer}:\n{json:#}"))
    };
    (answer("/summary/wsl/rocminfo"), answer("/wsl/rocminfo"))
}

#[then("both reports say rocminfo is installed")]
async fn assert_rocminfo_installed_in_both_reports(world: &mut E2eWorld) {
    assert_eq!(
        rocminfo_answers(world),
        (true, true),
        "(host summary, examination)"
    );
}

#[then("both reports say rocminfo is not installed")]
async fn assert_rocminfo_not_installed_in_either_report(world: &mut E2eWorld) {
    assert_eq!(
        rocminfo_answers(world),
        (false, false),
        "(host summary, examination)"
    );
}

// ── Both reports read the kernel release from one `uname -r` ───────

/// The release the stand-in `uname` reports, chosen so no real host has it.
const STAND_IN_KERNEL_RELEASE: &str = "6.8.0-stand-in-kernel";

/// Where the stand-in `uname` logs the arguments of every call, one line each,
/// so a scenario can count the reads. Inside the isolated root.
fn stand_in_uname_log(world: &E2eWorld) -> PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("uname-calls.log")
}

/// Plant a `uname` first on the `PATH` of the next `rocm` run. `-r` runs
/// `release_body` (a shell fragment); `-v` answers a fixed string, so the
/// examination's other `uname` read has nothing to wait for. Every call appends
/// its arguments to [`stand_in_uname_log`]. Nothing else on the
/// machine is planted: the stand-in is what `rocm examine` reads on any Linux
/// host, native or WSL, because both stacks run `uname -r` there.
fn plant_stand_in_uname(world: &mut E2eWorld, release_body: &str) {
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("uname-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the stand-in uname directory");
    let log = stand_in_uname_log(world);
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("uname"),
        e2e_cucumber::stand_in_uname::stand_in_uname_script(release_body, &log),
    )
    .expect("failed to write the stand-in uname");
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&inherited)))
        .expect("PATH entries cannot hold a separator");
    world.command_env.retain(|(key, _)| *key != "PATH");
    world.command_env.push(("PATH", path));
}

#[given("a machine whose uname reports a kernel release")]
async fn machine_whose_uname_reports_a_release(world: &mut E2eWorld) {
    plant_stand_in_uname(world, &format!("echo {STAND_IN_KERNEL_RELEASE}"));
}

#[given("a machine whose uname prints a kernel release and then fails")]
async fn machine_whose_uname_prints_a_release_and_fails(world: &mut E2eWorld) {
    plant_stand_in_uname(world, &format!("echo {STAND_IN_KERNEL_RELEASE}; exit 3"));
}

/// The `probe_failures` entries of an `examine --json` document, whatever they
/// say.
fn probe_failures(json: &serde_json::Value) -> Vec<String> {
    json.get("probe_failures")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no probe_failures array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect()
}

/// The `probe_failures` of the same machine with a `uname` that works, for a
/// baseline: entries this machine legitimately has for other reasons are not
/// the kernel read's, and a failure the failing `uname` adds, however worded,
/// is.
fn probe_failures_with_a_working_uname(world: &E2eWorld) -> Vec<String> {
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("uname-baseline-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the baseline uname directory");
    rocm_core::fake_executable::write_fake_executable(
        &bin.join("uname"),
        e2e_cucumber::stand_in_uname::stand_in_uname_script(
            &format!("echo {STAND_IN_KERNEL_RELEASE}"),
            &world
                .isolated_root
                .as_ref()
                .expect("no isolated root")
                .path()
                .join("uname-baseline-calls.log"),
        ),
    )
    .expect("failed to write the baseline uname");
    let inherited = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&inherited)))
        .expect("PATH entries cannot hold a separator");
    let path = path.to_str().expect("PATH is UTF-8").to_owned();
    let (stdout, stderr, rc) = crate::run_rocm_with_env(
        world,
        &["examine", "--framework", "skip", "--json"],
        &[("PATH", path.as_str())],
    );
    assert_eq!(
        rc, 0,
        "the baseline `rocm examine --json` failed:\n{stderr}"
    );
    let json: serde_json::Value =
        serde_json::from_str(&stdout).expect("the baseline run emitted JSON");
    probe_failures(&json)
}

#[then("the summary and the examination report that kernel release")]
async fn assert_both_report_the_kernel_release(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(
        inspection_str(&json, "/summary/kernel"),
        STAND_IN_KERNEL_RELEASE,
        "{json:#}"
    );
    assert_eq!(
        inspection_str(&json, "/kernel_release"),
        STAND_IN_KERNEL_RELEASE,
        "{json:#}"
    );
}

/// One `rocm examine --json` run asks `uname` for the release once, for the
/// examination and the summary together: the stand-in logged a single `-r`. A
/// second read would show as a second line, and it is what lets a transient
/// failure make the two fields disagree.
#[then("that run asked uname for the kernel release once")]
async fn assert_uname_was_asked_for_the_release_once(world: &mut E2eWorld) {
    let log = std::fs::read_to_string(stand_in_uname_log(world))
        .expect("the stand-in uname was never called");
    let release_reads = log.lines().filter(|line| line.trim() == "-r").count();
    assert_eq!(release_reads, 1, "calls of the stand-in uname:\n{log}");
}

#[then(
    "neither the summary nor the examination reports a kernel release, and neither calls it a failure"
)]
async fn assert_neither_reports_a_kernel_release(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert!(
        json.pointer("/summary/kernel")
            .is_some_and(serde_json::Value::is_null),
        "the summary must read no kernel from a uname that failed:\n{json:#}"
    );
    assert_eq!(inspection_str(&json, "/kernel_release"), "", "{json:#}");
    // No `probe_failures` entry beyond what the same machine has with a working
    // `uname`, so a failure worded in any way cannot slip through.
    let baseline = probe_failures_with_a_working_uname(world);
    let new_failures: Vec<String> = probe_failures(&json)
        .into_iter()
        .filter(|failure| !baseline.contains(failure))
        .collect();
    assert_eq!(new_failures, Vec::<String>::new(), "{json:#}");
}

// ── Both reports read the CPU from one reader ──────────────────────

/// The model a planted AMD `/proc/cpuinfo` names, spelled as `/proc/cpuinfo`
/// does, with runs of spaces inside it.
const PLANTED_AMD_CPUINFO: &str = "processor\t: 0\nvendor_id\t: AuthenticAMD\ncpu family\t: 26\nmodel name\t: AMD  Ryzen 9   9950X 16-Core Processor  \nprocessor\t: 1\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD  Ryzen 9   9950X 16-Core Processor  \n";

/// The same model with its whitespace collapsed: what both reports show.
const PLANTED_AMD_CPU_MODEL: &str = "AMD Ryzen 9 9950X 16-Core Processor";

/// An Arm board's cpuinfo: a `Hardware` line, no `model name` and no `vendor_id`.
const PLANTED_HARDWARE_ONLY_CPUINFO: &str =
    "processor\t: 0\nBogoMIPS\t: 38.40\nCPU implementer\t: 0x41\nHardware\t: BCM2835\n";

/// Plant `cpuinfo` as `/proc/cpuinfo` under a simulated host root inside the
/// scenario's isolated tree, with a `/dev/dxg` when `wsl`, and hand that root to
/// the next `rocm` invocation. The root holds nothing else, so the machine reads
/// as WSL only when asked to and every other re-rooted probe sees an empty one.
fn plant_cpuinfo_machine(world: &mut E2eWorld, cpuinfo: &str, wsl: bool) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(root.join("proc")).expect("failed to create planted /proc");
    std::fs::write(root.join("proc").join("cpuinfo"), cpuinfo)
        .expect("failed to write planted cpuinfo");
    if wsl {
        std::fs::create_dir_all(root.join("dev")).expect("failed to create planted /dev");
        std::fs::write(root.join("dev").join("dxg"), "").expect("failed to plant /dev/dxg");
    }
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", root.into_os_string()));
}

#[given(
    "a machine that is not WSL whose cpuinfo names an AMD CPU with repeated spaces in its model"
)]
async fn machine_with_an_amd_cpuinfo(world: &mut E2eWorld) {
    plant_cpuinfo_machine(world, PLANTED_AMD_CPUINFO, false);
}

#[given("a machine that is not WSL whose cpuinfo has a Hardware line and no model name")]
async fn machine_with_a_hardware_only_cpuinfo(world: &mut E2eWorld) {
    plant_cpuinfo_machine(world, PLANTED_HARDWARE_ONLY_CPUINFO, false);
}

#[given("a WSL machine whose cpuinfo names an AMD CPU")]
async fn wsl_machine_with_an_amd_cpuinfo(world: &mut E2eWorld) {
    plant_cpuinfo_machine(world, PLANTED_AMD_CPUINFO, true);
}

/// `summary.cpu`, `cpu_model`, `cpu_vendor` and `is_wsl` of one `rocm examine
/// --json` run.
fn cpu_answers(world: &E2eWorld) -> (Option<String>, String, String, bool) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let summary = json
        .pointer("/summary/cpu")
        .unwrap_or_else(|| panic!("`examine --json` has no summary.cpu:\n{json:#}"))
        .as_str()
        .map(str::to_owned);
    let is_wsl = json
        .pointer("/is_wsl")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or_else(|| panic!("`examine --json` has no boolean is_wsl:\n{json:#}"));
    (
        summary,
        inspection_str(&json, "/cpu_model").to_owned(),
        inspection_str(&json, "/cpu_vendor").to_owned(),
        is_wsl,
    )
}

#[then(
    "the summary and the examination report that CPU model, and the examination reports its vendor as amd"
)]
async fn assert_both_report_the_planted_amd_cpu(world: &mut E2eWorld) {
    assert_eq!(
        cpu_answers(world),
        (
            Some(PLANTED_AMD_CPU_MODEL.to_owned()),
            PLANTED_AMD_CPU_MODEL.to_owned(),
            "amd".to_owned(),
            false
        ),
        "(summary.cpu, cpu_model, cpu_vendor, is_wsl)"
    );
}

#[then(
    "the summary and the examination report that CPU model, and the examination reports its vendor as unknown"
)]
async fn assert_both_report_the_hardware_line_cpu(world: &mut E2eWorld) {
    assert_eq!(
        cpu_answers(world),
        (
            Some("BCM2835".to_owned()),
            "BCM2835".to_owned(),
            "unknown".to_owned(),
            false
        ),
        "(summary.cpu, cpu_model, cpu_vendor, is_wsl)"
    );
}

#[then(
    "on WSL the summary and the examination report that CPU model, and the examination reports its vendor as amd"
)]
async fn assert_both_report_the_planted_amd_cpu_on_wsl(world: &mut E2eWorld) {
    assert_eq!(
        cpu_answers(world),
        (
            Some(PLANTED_AMD_CPU_MODEL.to_owned()),
            PLANTED_AMD_CPU_MODEL.to_owned(),
            "amd".to_owned(),
            true
        ),
        "(summary.cpu, cpu_model, cpu_vendor, is_wsl)"
    );
}

// ── A probe tool that leaves a background process behind ───────────────────

/// How long the stand-in `lspci`'s background process keeps the pipes it
/// inherited open, which is how long a probe that waits for end of output waits.
const LEFTOVER_PROCESS_SECONDS: u64 = 30;

/// An inspection that finishes within this did not wait for that process. Half
/// its life, so a loaded runner has the whole of the other half to be slow in.
const INSPECTION_BUDGET: std::time::Duration = std::time::Duration::from_secs(15);

/// The PCI address and the line the stand-in `lspci` prints for its one GPU. The
/// bus number is one no real machine's first adapter has, so the line cannot be
/// mistaken for a card of the runner's own.
const LEFTOVER_LSPCI_ADDRESS: &str = "0000:fe:00.0";
const LEFTOVER_LSPCI_LINE: &str = "0000:fe:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XTX] [1002:744c] (rev c8)";

/// Plant a simulated native Linux root whose `lspci` is `script`, a shell script,
/// and put its directory first on the `PATH` the CLI runs with.
///
/// Native Linux because the PCI probe is skipped on WSL, so a runner that is a
/// WSL host would otherwise never reach the stand-in.
fn plant_standin_lspci(world: &mut E2eWorld, script: String) {
    plant_os_release(world, "ID=ubuntu\nVERSION_ID=\"24.04\"\n");
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("standin-lspci-bin");
    std::fs::create_dir_all(&bin).expect("failed to create the stand-in lspci's directory");
    rocm_core::fake_executable::write_fake_executable(&bin.join("lspci"), script)
        .expect("failed to write the stand-in lspci");
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(
        &std::env::var_os("PATH").unwrap_or_default(),
    )))
    .expect("PATH entries cannot hold a separator");
    world.command_env.retain(|(key, _)| *key != "PATH");
    world.command_env.push(("PATH", path));
}

#[given(
    "a machine whose lspci prints a GPU and leaves a background process holding its output open"
)]
async fn machine_whose_lspci_leaves_a_background_process(world: &mut E2eWorld) {
    // The `sleep` starts in the background of the script, so it inherits the
    // script's stdout and stderr, the pipes `rocm` reads the listing from, and
    // outlives the script, which exits 0 straight after printing.
    plant_standin_lspci(
        world,
        format!(
            "#!/bin/sh\nprintf '%s\\n' '{LEFTOVER_LSPCI_LINE}'\nsleep {LEFTOVER_PROCESS_SECONDS} &\n"
        ),
    );
}

#[given("a machine whose lspci never answers")]
async fn machine_whose_lspci_never_answers(world: &mut E2eWorld) {
    // `exec` makes the sleep the process the CLI started, so the CLI's deadline
    // kills it and no process is left holding the pipes.
    plant_standin_lspci(world, "#!/bin/sh\nexec sleep 120\n".to_owned());
}

#[when("the user inspects that machine in machine-readable form and the time it takes is measured")]
async fn user_times_an_inspection_of_the_planted_machine(world: &mut E2eWorld) {
    let started = std::time::Instant::now();
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_elapsed = Some(started.elapsed());
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The inspection succeeded and took less than [`INSPECTION_BUDGET`]; `why` says
/// what a longer run would mean.
fn assert_inspection_succeeded_within_budget(world: &E2eWorld, why: &str) {
    assert_inspection_succeeded_within(world, INSPECTION_BUDGET, why);
}

/// [`assert_inspection_succeeded_within_budget`] for a budget of its own.
fn assert_inspection_succeeded_within(world: &E2eWorld, budget: std::time::Duration, why: &str) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let elapsed = world.cli_elapsed.expect("the inspection was not timed");
    assert!(
        elapsed < budget,
        "the inspection took {elapsed:?}, so {why}"
    );
}

#[then("the inspection finishes long before the background process does")]
async fn assert_the_inspection_did_not_wait_for_the_background_process(world: &mut E2eWorld) {
    assert_inspection_succeeded_within_budget(
        world,
        &format!(
            "it waited for the {LEFTOVER_PROCESS_SECONDS}s background process that held \
             `lspci`'s output open"
        ),
    );
}

#[then("the inspection succeeds without waiting for lspci to answer")]
async fn assert_the_inspection_did_not_wait_for_lspci_to_answer(world: &mut E2eWorld) {
    assert_inspection_succeeded_within_budget(
        world,
        "it did not stop `lspci` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

#[then("the inspection reports that lspci timed out and not that it returned non-zero")]
async fn assert_the_inspection_reports_the_lspci_timeout(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let failures: Vec<&str> = json
        .pointer("/probe_failures")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `probe_failures` array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|failure| failure.starts_with("lspci"))
        .collect();
    assert_eq!(
        failures.len(),
        1,
        "the lspci failures: {failures:?}\n{json:#}"
    );
    assert!(
        failures[0].starts_with("lspci timed out after ") && !failures[0].contains("non-zero"),
        "{failures:?}"
    );
}

#[then("the inspection succeeds without waiting for rocminfo to answer")]
async fn assert_the_inspection_did_not_wait_for_rocminfo_to_answer(world: &mut E2eWorld) {
    assert_inspection_succeeded_within_budget(
        world,
        "it did not stop `rocminfo` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

#[then("the inspection reports that rocminfo timed out and does not say that no GPU is visible")]
async fn assert_the_wsl_rocminfo_timeout_is_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(
        json.pointer("/rocminfo_status")
            .and_then(serde_json::Value::as_str),
        Some("timed-out"),
        "{json:#}"
    );
    // `null` is "not determined"; `false` is the report that no GPU is visible,
    // which the WSL diagnosis reads as evidence against the host driver.
    assert!(
        json.pointer("/wsl/rocm_sees_gpu")
            .is_some_and(serde_json::Value::is_null),
        "rocm_sees_gpu must be null after a hang, not false:\n{json:#}"
    );
    let failures: Vec<&str> = json
        .pointer("/probe_failures")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `probe_failures` array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|failure| failure.starts_with("rocminfo"))
        .collect();
    assert_eq!(
        failures.len(),
        1,
        "the rocminfo failures: {failures:?}\n{json:#}"
    );
    assert!(
        failures[0].starts_with("rocminfo timed out after "),
        "{failures:?}"
    );
}

#[then("the inspection lists the GPU that lspci printed")]
async fn assert_the_gpu_lspci_printed_is_listed(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let listed = json
        .pointer("/gpus")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `gpus` array:\n{json:#}"))
        .iter()
        .find(|gpu| {
            gpu.pointer("/pci_id").and_then(serde_json::Value::as_str)
                == Some(LEFTOVER_LSPCI_ADDRESS)
        })
        .unwrap_or_else(|| {
            panic!("the GPU `lspci` printed at {LEFTOVER_LSPCI_ADDRESS} is not listed:\n{json:#}")
        });
    assert_eq!(
        listed
            .pointer("/is_amd")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "{listed:#}"
    );
}

#[then("the inspection notes that the PCI list may be incomplete without reporting a failure")]
async fn assert_the_pci_list_shortfall_is_a_note_and_not_a_failure(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let strings = |key: &str| -> Vec<String> {
        json.get(key)
            .and_then(serde_json::Value::as_array)
            .unwrap_or_else(|| panic!("`examine --json` has no `{key}` array:\n{json:#}"))
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()
    };
    let notes: Vec<String> = strings("notes")
        .into_iter()
        .filter(|note| note.starts_with("lspci output may be incomplete"))
        .collect();
    assert_eq!(notes.len(), 1, "the lspci notes: {notes:?}\n{json:#}");
    let failures: Vec<String> = strings("probe_failures")
        .into_iter()
        .filter(|failure| failure.starts_with("lspci"))
        .collect();
    assert!(
        failures.is_empty(),
        "a complete list was graded a failure: {failures:?}"
    );
}

// ── The package manager's answer about the distribution's ROCm Core package ──

/// An `rpm` that hangs when asked about `rocm-core` and, for any other package,
/// exits 1 silently, printing nothing, like a package manager that does not have
/// that package. Only the `rocm-core` query hangs, so the run does not also wait
/// out the probe's limit for the runtime package query the examination makes.
const RPM_THAT_NEVER_ANSWERS_ABOUT_ROCM_CORE: &str = "#!/bin/sh\n\
    for arg in \"$@\"; do\n\
    if [ \"$arg\" = rocm-core ]; then exec sleep 120; fi\n\
    done\n\
    exit 1\n";

/// An `rpm` that has no ROCm Core package, as `rpm -q` says it: the message on
/// stdout and exit 1.
const RPM_WITHOUT_ROCM_CORE: &str = "#!/bin/sh\nfor arg in \"$@\"; do last=$arg; done\necho \"package $last is not installed\"\nexit 1\n";

/// An inspection whose `rpm` hangs asks it about `rocm-core` twice, once for the
/// examination and once for the summary (`probe_rocm_install` and
/// `detect_legacy_rocm_summary`), each for the probe's 8 s limit, and the two
/// reads ran one after the other: it took 16.1 s when measured. That is well under
/// the stand-in's 120 s sleep, which is what the budget has to tell apart, and over
/// [`INSPECTION_BUDGET`], which is why this one is its own.
const RPM_INSPECTION_BUDGET: std::time::Duration = std::time::Duration::from_mins(1);

/// A Fedora-like simulated host root (so no dpkg record answers first) with one
/// GPU, and `rpm_script` as the `rpm` first on `PATH`.
fn plant_rpm_machine_with_a_gpu(world: &mut E2eWorld, rpm_script: &str) {
    plant_os_release(world, "ID=fedora\nVERSION_ID=\"41\"\n");
    plant_gpu_fixtures(world);
    put_fake_executables_on_path(world, &[("rpm", rpm_script)]);
}

#[given(
    "a Linux machine with an AMD GPU whose rpm never answers when asked about the ROCm Core package"
)]
async fn machine_whose_rpm_never_answers_about_rocm_core(world: &mut E2eWorld) {
    plant_rpm_machine_with_a_gpu(world, RPM_THAT_NEVER_ANSWERS_ABOUT_ROCM_CORE);
}

#[given("a Linux machine with an AMD GPU whose rpm says the ROCm Core package is not installed")]
async fn machine_whose_rpm_has_no_rocm_core(world: &mut E2eWorld) {
    plant_rpm_machine_with_a_gpu(world, RPM_WITHOUT_ROCM_CORE);
}

/// The `probe_failures` or `notes` entries of the report that start with `rpm`.
fn rpm_entries(json: &serde_json::Value, key: &str) -> Vec<String> {
    json.get(key)
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `{key}` array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|entry| entry.starts_with("rpm"))
        .map(str::to_owned)
        .collect()
}

/// `examine-123` only. The inspection waits out the probe's limit twice (about 16 s),
/// and a synchronous wait would stop every other concurrent scenario for that
/// long (see `run_rocm_with_scenario_env_off_executor`), so it waits off the
/// executor; the clock runs across that await. The older scenarios that time an
/// inspection keep the blocking step above, whose budgets assume an uncontended
/// run, and their budget is 15 s where this one's is 60 s.
#[when(
    "the user inspects that machine in machine-readable form, waiting out the package query's limit, and the time it takes is measured"
)]
async fn user_times_an_inspection_that_waits_out_the_package_query_limit(world: &mut E2eWorld) {
    let started = std::time::Instant::now();
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env_off_executor(
        world,
        &["examine", "--framework", "skip", "--json"],
    )
    .await;
    world.cli_elapsed = Some(started.elapsed());
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the inspection succeeds without waiting for rpm to answer")]
async fn assert_the_inspection_did_not_wait_for_rpm_to_answer(world: &mut E2eWorld) {
    assert_inspection_succeeded_within(
        world,
        RPM_INSPECTION_BUDGET,
        "it did not stop `rpm` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

#[then(
    "the inspection reports that the package query timed out and could not check the distribution's ROCm Core package"
)]
async fn assert_the_rpm_timeout_is_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let failures = rpm_entries(&json, "probe_failures");
    assert_eq!(
        failures.len(),
        1,
        "the rpm failures: {failures:?}\n{json:#}"
    );
    assert!(
        failures[0].starts_with("rpm timed out after ")
            && failures[0].ends_with("; the distribution's ROCm Core package could not be checked"),
        "{failures:?}"
    );
}

#[then("the inspection's verdict is degraded")]
async fn assert_the_verdict_is_degraded(world: &mut E2eWorld) {
    let json = parsed_json(world);
    // The GPU is what lets the verdict be `degraded` rather than `no-amd-gpu`.
    assert_eq!(
        json.get("has_amd_gpu").and_then(serde_json::Value::as_bool),
        Some(true),
        "the planted GPU was not found:\n{json:#}"
    );
    assert_eq!(
        inspection_str(&json, &format!("/{VERDICT_FIELD}")),
        "degraded",
        "{json:#}"
    );
}

#[then("the inspection reports no distribution package and says nothing about the package query")]
async fn assert_no_package_and_nothing_said_about_the_query(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(
        json.get("distro_sdk_installed")
            .and_then(serde_json::Value::as_bool),
        Some(false),
        "{json:#}"
    );
    for key in ["probe_failures", "notes"] {
        let entries = rpm_entries(&json, key);
        assert!(
            entries.is_empty(),
            "rpm said something in {key}: {entries:?}"
        );
    }
}

// ── Reads that a hung program used to turn into something untrue ──

/// A program that hangs, whatever it is asked.
const HANGS: &str = "#!/bin/sh\nexec sleep 120\n";

/// A `uname` that prints half a build line and hangs when asked for the version
/// (`-v`), and is the runner's own `uname`, at the absolute path found on its
/// `PATH`, otherwise: the machine's release is read by a separate `uname -r`, which
/// must still be answered.
fn uname_that_stops_half_way_through_the_build_line() -> String {
    let real = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join("uname"))
        .find(|candidate| candidate.is_file())
        .expect("the runner has a `uname` on its PATH");
    e2e_cucumber::stand_in_uname::hung_version_uname_script(&real)
}

/// The timed inspection of the scenarios that hang one probe (`examine-125` to
/// `examine-127`). It waits off the executor, as `examine-123`'s step does, so a
/// 3 to 9 s wait does not stop the scenarios running beside it, and the budgets
/// of their Then steps are [`RPM_INSPECTION_BUDGET`], which a loaded runner has
/// room in. The older scenarios that time an inspection keep the blocking step
/// above, whose 15 s budgets assume an uncontended run. The wait itself is
/// `examine-123`'s step function, called, not copied.
#[when(
    "the user inspects that machine in machine-readable form, without holding up the other scenarios, and the time it takes is measured"
)]
async fn user_times_an_inspection_that_hangs_one_probe(world: &mut E2eWorld) {
    user_times_an_inspection_that_waits_out_the_package_query_limit(world).await;
}
/// A simulated Ubuntu-like host root with one GPU, and each `(name, script)` as
/// a program first on `PATH`.
fn plant_machine_with_a_gpu_and_programs(world: &mut E2eWorld, programs: &[(&str, &str)]) {
    plant_os_release(world, "ID=ubuntu\nVERSION_ID=\"24.04\"\n");
    plant_gpu_fixtures(world);
    put_fake_executables_on_path(world, programs);
}

#[given("a Linux machine with an AMD GPU whose group listing command never answers")]
async fn machine_whose_id_never_answers(world: &mut E2eWorld) {
    plant_machine_with_a_gpu_and_programs(world, &[("id", HANGS)]);
}

#[given(
    "a Linux machine with an AMD GPU whose dpkg never answers when asked about the ROCm runtime package"
)]
async fn machine_whose_dpkg_never_answers(world: &mut E2eWorld) {
    // The `rpm` is stubbed too: the query asks it after `dpkg`, and a runner whose
    // own `rpm` has the package would answer `dnf` and clear the `dpkg` timeout.
    plant_machine_with_a_gpu_and_programs(
        world,
        &[("dpkg", HANGS), ("rpm", RPM_WITHOUT_ROCM_CORE)],
    );
}

#[given(
    "a Linux machine whose uname prints half the kernel build line and never finishes when asked for it"
)]
async fn machine_whose_uname_stops_half_way_through_the_build_line(world: &mut E2eWorld) {
    plant_os_release(world, "ID=ubuntu\nVERSION_ID=\"24.04\"\n");
    let uname = uname_that_stops_half_way_through_the_build_line();
    put_fake_executables_on_path(world, &[("uname", &uname)]);
}

#[then("the inspection succeeds without waiting for the group listing to answer")]
async fn assert_the_inspection_did_not_wait_for_id(world: &mut E2eWorld) {
    assert_inspection_succeeded_within(
        world,
        RPM_INSPECTION_BUDGET,
        "it did not stop `id` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

#[then("the inspection succeeds without waiting for dpkg to answer")]
async fn assert_the_inspection_did_not_wait_for_dpkg(world: &mut E2eWorld) {
    // The same budget as the `rpm` scenarios, for the same reason.
    assert_inspection_succeeded_within(
        world,
        RPM_INSPECTION_BUDGET,
        "it did not stop `dpkg` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

#[then("the inspection succeeds without waiting for uname to finish")]
async fn assert_the_inspection_did_not_wait_for_uname(world: &mut E2eWorld) {
    assert_inspection_succeeded_within(
        world,
        RPM_INSPECTION_BUDGET,
        "it did not stop `uname` at the probe's own limit, which is well inside the stand-in's \
         120s sleep",
    );
}

/// The `notes` or `probe_failures` entries of the report that start with `program`.
fn entries_from(json: &serde_json::Value, key: &str, program: &str) -> Vec<String> {
    json.get(key)
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `{key}` array:\n{json:#}"))
        .iter()
        .filter_map(serde_json::Value::as_str)
        .filter(|entry| entry.starts_with(program))
        .map(str::to_owned)
        .collect()
}

#[then(
    "the inspection says the group lookup timed out and does not say the user is outside the render or video group"
)]
async fn assert_the_group_lookup_timeout_is_said_and_no_group_is_denied(world: &mut E2eWorld) {
    let json = parsed_json(world);
    for field in ["in_render_group", "in_video_group"] {
        assert!(
            json.get(field).is_some_and(serde_json::Value::is_null),
            "`{field}` should be unknown (null), not a claim about the user:\n{json:#}"
        );
    }
    let notes = entries_from(&json, "notes", "id ");
    assert_eq!(notes.len(), 1, "the notes about `id`: {notes:?}\n{json:#}");
    assert_eq!(
        notes[0],
        "id timed out after 3 s; the user's groups were not read, so group membership and access to device nodes the user does not own are not known"
    );
}

#[then(
    "the inspection reports that the package query timed out and could not check whether the ROCm runtime package is installed"
)]
async fn assert_the_dpkg_timeout_is_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let failures = entries_from(&json, "probe_failures", "dpkg");
    assert_eq!(
        failures.len(),
        1,
        "the dpkg failures: {failures:?}\n{json:#}"
    );
    assert!(
        failures[0].starts_with("dpkg timed out after 8 s; whether rocm-hip-runtime is installed")
            && failures[0].ends_with("so the install method may be misreported"),
        "{failures:?}"
    );
}

#[then("the inspection reports no kernel build line and says it was not read")]
async fn assert_no_part_of_the_build_line_is_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    assert_eq!(
        inspection_str(&json, "/os_version"),
        "",
        "half a build line was kept:\n{json:#}"
    );
    let notes = entries_from(&json, "notes", "uname");
    assert_eq!(
        notes,
        ["uname timed out after 5 s; the kernel build version was not read"],
        "{json:#}"
    );
}

// ── Each GPU keeps the runtime's reading of itself, not another GPU's ──

/// The two GPUs `examine-55` plants: `(PCI address, KFD location_id, KFD
/// gfx_target_version, the gfx target that version decodes to)`. The
/// `location_id` doubles as the `BDFID` the stand-in `rocminfo` prints for the
/// second, since both use the kernel's `(bus << 8) | devfn` encoding.
const HIDDEN_GPU: (&str, u32, u32, &str) = ("0000:03:00.0", 768, 110_000, "gfx1100");
const VISIBLE_GPU: (&str, u32, u32, &str) = ("0000:04:00.0", 1024, 110_001, "gfx1101");
const VISIBLE_GPU_MODEL: &str = "AMD Radeon RX 7800 XT";

/// Plant a simulated native Linux machine with one KFD GPU node per
/// `(location_id, gfx_target_version)`, an `lspci` that prints `lspci_lines`
/// (none is an empty bus),
/// and a `rocminfo` that lists one GPU agent per `(gfx, marketing name,
/// BDFID)`.
///
/// Native rather than WSL because the GPU probes are skipped on WSL, so a
/// runner that is a WSL host would otherwise never reach the planted GPUs.
/// The `rocminfo` is in the shape the real tool prints (compare the capture in
/// `crates/rocm-core/tests/fixtures/rocminfo_gfx1151_apu.txt`): a CPU agent
/// with BDFID 0, then the GPU agents, each closed by its `ISA Info:` block,
/// whose ISA entries carry `Name:` lines of their own that are not the agent's
/// name. Each GPU agent prints the given `Memory Properties:` value: `APU` as
/// the capture prints for its integrated GPU, or empty for a discrete one,
/// which rests on the MI300X sample output in AMD's "Using rocminfo" page
/// (<https://rocm.docs.amd.com/projects/rocminfo/en/latest/how-to/use-rocminfo.html>),
/// a documentation sample and not a capture taken for this repository.
///
/// `prelude` is shell run before the listing is printed, and the listing is
/// expanded by the shell, so an agent's fields can depend on the environment
/// the runtime is started in (`examine-56` uses that for
/// `HSA_OVERRIDE_GFX_VERSION`). The listing holds no other `$`, backtick or
/// backslash for the shell to read.
pub(crate) fn plant_native_gpus_and_runtime(
    world: &mut E2eWorld,
    lspci_lines: &[&str],
    kfd_gpus: &[(u32, u32)],
    prelude: &str,
    agents: &[(&str, &str, Option<u32>, &str)],
) {
    use std::fmt::Write as _;
    plant_os_release(world, "ID=ubuntu\nVERSION_ID=\"24.04\"\n");
    let nodes = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root/sys/class/kfd/kfd/topology/nodes");
    let cpu = nodes.join("0");
    std::fs::create_dir_all(&cpu).expect("failed to create the planted CPU node");
    std::fs::write(
        cpu.join("properties"),
        "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\nlocation_id 0\ndomain 0\n",
    )
    .expect("failed to write the planted CPU node properties");
    for (index, (location_id, version)) in kfd_gpus.iter().enumerate() {
        let node = nodes.join((index + 1).to_string());
        std::fs::create_dir_all(&node).expect("failed to create a planted GPU node");
        std::fs::write(
            node.join("properties"),
            format!(
                "cpu_cores_count 0\nsimd_count 96\ngfx_target_version {version}\n\
                 location_id {location_id}\ndomain 0\n"
            ),
        )
        .expect("failed to write a planted GPU node's properties");
    }
    // The listing goes through an unquoted heredoc and the `lspci` lines
    // through single quotes, so nothing interpolated may carry what the shell
    // would read: a `$` (other than the prelude's own variables, which the
    // caller passes in agent fields on purpose), a backtick, a backslash or a
    // single quote.
    let shell_safe = |value: &str| !value.contains(['`', '\\', '\'']);
    for line in lspci_lines {
        assert!(
            shell_safe(line) && !line.contains('$'),
            "a planted lspci line the shell would rewrite: {line:?}"
        );
    }
    for (gfx, marketing, _, memory) in agents {
        assert!(
            shell_safe(memory) && !memory.contains('$'),
            "a planted rocminfo field the shell would rewrite: {memory:?}"
        );
        assert!(
            shell_safe(gfx) && shell_safe(marketing) && !marketing.contains('$'),
            "a planted rocminfo field the shell would rewrite: {gfx:?} {marketing:?}"
        );
    }
    let mut lspci = String::from("#!/bin/sh\n");
    for line in lspci_lines {
        writeln!(lspci, "printf '%s\\n' '{line}'").expect("writing to a String cannot fail");
    }
    let mut rocminfo = format!("#!/bin/sh\n{prelude}\ncat <<AGENTS\n");
    rocminfo.push_str(
        "*******\nAgent 1\n*******\n  \
         Name:                    AMD Ryzen 9 7950X\n  Device Type:             CPU\n  \
         BDFID:                   0\n  ISA Info:\n",
    );
    for (index, (gfx, marketing, bdfid, memory)) in agents.iter().enumerate() {
        // `None` leaves the `BDFID:` line out, as a runtime that does not say
        // which card an agent is.
        let bdfid_line = bdfid
            .map(|bdfid| format!("  BDFID:                   {bdfid}\n"))
            .unwrap_or_default();
        write!(
            rocminfo,
            "*******\nAgent {}\n*******\n  \
             Name:                    {gfx}\n  \
             Uuid:                    GPU-XX\n  \
             Marketing Name:          {marketing}\n  \
             Vendor Name:             AMD\n  \
             Device Type:             GPU\n{bdfid_line}  \
             Memory Properties:       {memory}\n  \
             ISA Info:\n    ISA 1\n      Name:                    amdgcn-amd-amdhsa--{gfx}\n    \
             ISA 2\n      Name:                    amdgcn-amd-amdhsa--gfx11-generic\n",
            index + 2
        )
        .expect("writing to a String cannot fail");
    }
    rocminfo.push_str("AGENTS\n");
    put_fake_executables_on_path(world, &[("lspci", &lspci), ("rocminfo", &rocminfo)]);
}

#[given("a machine with two AMD GPUs of which the ROCm runtime can see only the second")]
async fn machine_whose_runtime_sees_only_the_second_of_two_gpus(world: &mut E2eWorld) {
    let (_, hidden_location, hidden_version, _) = HIDDEN_GPU;
    let (_, visible_location, visible_version, visible_gfx) = VISIBLE_GPU;
    plant_native_gpus_and_runtime(
        world,
        &[],
        &[
            (hidden_location, hidden_version),
            (visible_location, visible_version),
        ],
        "",
        // A discrete card: the real runtime's `Memory Properties:` is empty.
        &[(visible_gfx, VISIBLE_GPU_MODEL, Some(visible_location), "")],
    );
}

/// The `gpus[]` entry `examine --json` lists at `pci_id`.
fn listed_gpu_at(json: &serde_json::Value, pci_id: &str) -> serde_json::Value {
    json.pointer("/gpus")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("`examine --json` has no `gpus` array:\n{json:#}"))
        .iter()
        .find(|gpu| gpu.pointer("/pci_id").and_then(serde_json::Value::as_str) == Some(pci_id))
        .unwrap_or_else(|| panic!("no GPU is listed at {pci_id}:\n{json:#}"))
        .clone()
}

#[then(
    "the second GPU is reported with the model name the runtime gave it, its own architecture and as a discrete GPU"
)]
async fn assert_the_visible_gpu_has_the_runtimes_reading(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let (address, _, _, gfx) = VISIBLE_GPU;
    let gpu = listed_gpu_at(&json, address);
    assert_eq!(
        gpu["name"],
        serde_json::json!(VISIBLE_GPU_MODEL),
        "{json:#}"
    );
    assert_eq!(gpu["gfx_target"], serde_json::json!(gfx), "{json:#}");
    // "As a discrete GPU": the runtime's own reading, an empty
    // `Memory Properties:` line.
    assert_eq!(gpu["is_apu"], serde_json::json!(false), "{json:#}");
}

#[then(
    "the first GPU is reported with its own architecture, no model name and no claim about whether it is integrated"
)]
async fn assert_the_hidden_gpu_keeps_its_own_reading(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let gpus = json["gpus"].as_array().map_or(0, Vec::len);
    assert_eq!(gpus, 2, "one entry per planted GPU:\n{json:#}");
    let (address, _, _, gfx) = HIDDEN_GPU;
    let gpu = listed_gpu_at(&json, address);
    assert_eq!(gpu["gfx_target"], serde_json::json!(gfx), "{json:#}");
    // "No model name" as the report spells it: the kernel-topology
    // placeholder, which the notes explain as an unknown marketing name.
    assert_eq!(
        gpu["name"],
        serde_json::json!(rocm_core::examine::KERNEL_TOPOLOGY_GPU_NAME),
        "{json:#}"
    );
    // "No claim about whether it is integrated": gfx1100 is outside the APU
    // families, which is not proof of a discrete card, and no PCI scan named
    // it -- so `is_apu` is null, not a verdict borrowed from the other card.
    assert_eq!(gpu["is_apu"], serde_json::Value::Null, "{json:#}");
    let notes: Vec<&str> = json["notes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(
        notes
            .iter()
            .any(|note| note.starts_with("1 GPU(s)") && note.contains("marketing name is unknown")),
        "the one unnamed GPU must be explained exactly as one:\n{notes:#?}"
    );
}

// ── A runtime override does not change the architecture reported for a card ──

/// The integrated GPU `examine-56` plants: `(PCI address, KFD location_id,
/// KFD gfx_target_version, its own gfx target)`, a gfx1103 APU. The stand-in
/// `rocminfo` reports it at the same address as [`OVERRIDDEN_GFX`], the ISA an
/// `HSA_OVERRIDE_GFX_VERSION` of 11.0.0 makes the ROCm runtime report.
const OVERRIDDEN_APU: (&str, u32, u32, &str) = ("0000:c4:00.0", 50_176, 110_003, "gfx1103");
const OVERRIDDEN_GFX: &str = "gfx1100";
/// The `HSA_OVERRIDE_GFX_VERSION` value that names [`OVERRIDDEN_GFX`].
const OVERRIDE_VALUE: &str = "11.0.0";
const OVERRIDDEN_APU_MODEL: &str = "AMD Radeon 780M Graphics";

#[given(
    "a machine whose integrated GPU the ROCm runtime is told to report as another architecture"
)]
async fn machine_whose_runtime_reports_an_overridden_architecture(world: &mut E2eWorld) {
    let (_, location, version, native_gfx) = OVERRIDDEN_APU;
    // The stand-in runtime does what ROCr does: with the override set it
    // reports the ISA the override names, and without it the card's own. Its
    // `Memory Properties:` says `APU` either way, because the runtime reads
    // that from the device. When it runs with the override it also leaves a
    // marker, so the Then can show the inspection's own `rocminfo` run saw the
    // variable rather than only that the planted files say so.
    let marker = override_marker(world);
    let marker = marker
        .to_str()
        .expect("the scenario directory is valid UTF-8");
    assert!(
        !marker.contains(['$', '`', '\\', '\'', '"']),
        "a marker path the shell would rewrite: {marker:?}"
    );
    let prelude = format!(
        "if [ \"$HSA_OVERRIDE_GFX_VERSION\" = \"{OVERRIDE_VALUE}\" ]; then GFX={OVERRIDDEN_GFX}; \
         : > \"{marker}\"; else GFX={native_gfx}; fi"
    );
    plant_native_gpus_and_runtime(
        world,
        &[],
        &[(location, version)],
        &prelude,
        &[("${GFX}", OVERRIDDEN_APU_MODEL, Some(location), "APU")],
    );
    world
        .command_env
        .push(("HSA_OVERRIDE_GFX_VERSION", OVERRIDE_VALUE.into()));
}

/// Where the examine-56 stand-in `rocminfo` leaves its marker when it runs
/// with the override set.
fn override_marker(world: &E2eWorld) -> std::path::PathBuf {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("rocminfo-ran-with-the-override")
}

#[then("the integrated GPU is reported with its own architecture and as integrated")]
async fn assert_the_overridden_apu_keeps_its_own_architecture(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    // Only the inspection ran the planted `rocminfo`, so the marker shows the
    // runtime it read was started with the override: without it, the stand-in
    // reports the native target and this step would hold for no reason.
    assert!(
        override_marker(world).exists(),
        "the inspection's rocminfo did not run with HSA_OVERRIDE_GFX_VERSION={OVERRIDE_VALUE}, \
         so nothing here was overridden"
    );
    let json = parsed_json(world);
    let (address, _, _, native_gfx) = OVERRIDDEN_APU;
    let gpu = listed_gpu_at(&json, address);
    assert_eq!(
        gpu["gfx_target"],
        serde_json::json!(native_gfx),
        "the runtime's overridden {OVERRIDDEN_GFX} replaced the card's own target:\n{json:#}"
    );
    assert_eq!(gpu["is_apu"], serde_json::json!(true), "{json:#}");
    assert_eq!(json["has_apu"], serde_json::json!(true), "{json:#}");
    assert_eq!(
        json["has_discrete_amd"],
        serde_json::json!(false),
        "{json:#}"
    );
}

#[then("the integrated GPU is reported with the model name the runtime gave it")]
async fn assert_the_overridden_apu_takes_the_runtimes_name(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let (address, _, _, _) = OVERRIDDEN_APU;
    let gpu = listed_gpu_at(&json, address);
    assert_eq!(
        gpu["name"],
        serde_json::json!(OVERRIDDEN_APU_MODEL),
        "{json:#}"
    );
}

// ── The kernel's architecture wins over one guessed from the model name ──

/// The GPU `examine-57` plants: an `lspci -nn -D` line whose device id the
/// PCI-id table lacks and whose model name the examination's name table reads
/// as gfx1103, an integrated GPU, and a KFD
/// node at the same address (`location_id`, `gfx_target_version`) saying
/// gfx1100, a discrete one. The line is rocm-core's own constant, whose
/// reading through the scan the unit test
/// `the_pci_lines_examine_57_and_58_plant_read_as_their_scenarios_assume`
/// pins, so the scenario cannot pass with the two already agreeing.
const NAME_GUESSED_GPU_ADDRESS: &str = "0000:05:00.0";
const NAME_GUESSED_GPU_LSPCI: &str =
    rocm_core::examine::TEST_FIXTURE_LSPCI_LINE_NAME_TABLE_READS_AS_GFX1103;
const NAME_GUESSED_GPU_NODE: (u32, u32) = (1280, 110_000);
const KERNEL_GFX: &str = "gfx1100";

#[given("a machine whose PCI listing names a GPU model the kernel reports as another architecture")]
async fn machine_whose_pci_name_and_kernel_disagree(world: &mut E2eWorld) {
    plant_native_gpus_and_runtime(
        world,
        &[NAME_GUESSED_GPU_LSPCI],
        &[NAME_GUESSED_GPU_NODE],
        "",
        &[],
    );
}

#[then("the GPU is reported with the architecture the kernel gives it, as a discrete GPU")]
async fn assert_the_kernels_architecture_is_reported(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let gpus = json["gpus"].as_array().map_or(0, Vec::len);
    assert_eq!(gpus, 1, "one entry for the one planted GPU:\n{json:#}");
    let gpu = listed_gpu_at(&json, NAME_GUESSED_GPU_ADDRESS);
    assert_eq!(
        gpu["gfx_target"],
        serde_json::json!(KERNEL_GFX),
        "the architecture guessed from the model name outranked the kernel's:\n{json:#}"
    );
    assert_eq!(gpu["is_apu"], serde_json::json!(false), "{json:#}");
    assert_eq!(json["has_apu"], serde_json::json!(false), "{json:#}");
    assert_eq!(
        json["has_discrete_amd"],
        serde_json::json!(true),
        "{json:#}"
    );
}

// ── The kernel's architecture fills a GPU the PCI listing cannot name ──

/// The GPU `examine-58` plants: an `lspci -nn -D` line with no model name any
/// table knows (`Device 7fff`), and a KFD node at that address
/// (`location_id`, `gfx_target_version`) saying gfx1151, an integrated GPU.
/// The line is rocm-core's own constant, whose empty reading through the scan
/// the same unit test pins.
const UNNAMED_GPU_ADDRESS: &str = "0000:c3:00.0";
const UNNAMED_GPU_LSPCI: &str =
    rocm_core::examine::TEST_FIXTURE_LSPCI_LINE_NAME_TABLE_READS_AS_NOTHING;
const UNNAMED_GPU_NODE: (u32, u32) = (49_920, 110_501);
const UNNAMED_GPU_KERNEL_GFX: &str = "gfx1151";

#[given(
    "a machine whose PCI listing cannot name its GPU and whose kernel reports an integrated architecture for it"
)]
async fn machine_whose_pci_listing_cannot_name_an_integrated_gpu(world: &mut E2eWorld) {
    plant_native_gpus_and_runtime(world, &[UNNAMED_GPU_LSPCI], &[UNNAMED_GPU_NODE], "", &[]);
}

#[then("the unnamed GPU is reported with the kernel's architecture, as an integrated GPU")]
async fn assert_the_unnamed_gpu_takes_the_kernels_architecture(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let gpus = json["gpus"].as_array().map_or(0, Vec::len);
    assert_eq!(gpus, 1, "one entry for the one planted GPU:\n{json:#}");
    let gpu = listed_gpu_at(&json, UNNAMED_GPU_ADDRESS);
    assert_eq!(
        gpu["gfx_target"],
        serde_json::json!(UNNAMED_GPU_KERNEL_GFX),
        "{json:#}"
    );
    assert_eq!(
        gpu["is_apu"],
        serde_json::json!(true),
        "the scan's default `discrete` stood over the kernel's integrated architecture:\n{json:#}"
    );
    assert_eq!(json["has_apu"], serde_json::json!(true), "{json:#}");
    assert_eq!(
        json["has_discrete_amd"],
        serde_json::json!(false),
        "{json:#}"
    );
}

// ── Runtime readings that name no card are reported, not paired by position ──

#[given(
    "a machine with two AMD GPUs whose ROCm runtime lists both without saying which card is which"
)]
async fn machine_whose_runtime_lists_gpus_without_addresses(world: &mut E2eWorld) {
    // The same two cards as examine-55, and a runtime that lists both, in the
    // same order and with matching architectures, but prints no `BDFID:` for
    // either: a position-and-count pairing would take this listing at face
    // value, which is exactly what must not happen.
    let (_, first_location, first_version, first_gfx) = HIDDEN_GPU;
    let (_, second_location, second_version, second_gfx) = VISIBLE_GPU;
    plant_native_gpus_and_runtime(
        world,
        &[],
        &[
            (first_location, first_version),
            (second_location, second_version),
        ],
        "",
        &[
            (first_gfx, UNPLACED_FIRST_MODEL, None, ""),
            (second_gfx, VISIBLE_GPU_MODEL, None, ""),
        ],
    );
}

/// The model name the examine-59 runtime gives its first agent; neither card
/// may end up carrying it or [`VISIBLE_GPU_MODEL`].
const UNPLACED_FIRST_MODEL: &str = "AMD Radeon RX 7900 XTX";

#[then("each GPU is reported with its own architecture and no model name")]
async fn assert_each_gpu_keeps_its_own_reading(world: &mut E2eWorld) {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    let gpus = json["gpus"].as_array().map_or(0, Vec::len);
    assert_eq!(
        gpus, 2,
        "one entry per planted GPU, and none added:\n{json:#}"
    );
    for (address, _, _, gfx) in [HIDDEN_GPU, VISIBLE_GPU] {
        let gpu = listed_gpu_at(&json, address);
        assert_eq!(gpu["gfx_target"], serde_json::json!(gfx), "{json:#}");
        assert_eq!(
            gpu["name"],
            serde_json::json!(rocm_core::examine::KERNEL_TOPOLOGY_GPU_NAME),
            "{address} took a model name the runtime gave an agent that names no card:\n{json:#}"
        );
        assert_eq!(gpu["is_apu"], serde_json::Value::Null, "{json:#}");
    }
}

#[then("the inspection says the runtime's readings could not be matched to a listed GPU")]
async fn assert_the_unplaced_readings_are_reported(world: &mut E2eWorld) {
    let json = parsed_json(world);
    let notes: Vec<&str> = json["notes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .collect();
    let note = notes
        .iter()
        .find(|note| note.contains("could not be matched to a listed GPU"))
        .unwrap_or_else(|| panic!("no note about the unmatched readings:\n{notes:#?}"));
    assert!(
        note.starts_with("2 GPU reading(s) from rocminfo"),
        "the note counts both readings: {note}"
    );
    for gfx in [HIDDEN_GPU.3, VISIBLE_GPU.3] {
        assert!(
            note.contains(&format!("{gfx} (no bus address)")),
            "the note names {gfx} and why: {note}"
        );
    }
}

// ── `rocm serve` on a WSL host whose ROCDXG library the loader cannot find ──

#[when("the user serves a model under the GPU-required default on that machine")]
async fn user_serves_on_the_planted_wsl_machine(world: &mut E2eWorld) {
    // The pre-flight refuses before any engine is prepared, so the model and
    // engine named here are never fetched.
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &[
            "serve",
            "unsloth/Qwen3-0.6B-GGUF:Q4_0",
            "--engine",
            "lemonade",
            "--gpu",
            "auto",
            "--no-smoke-test",
        ],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the refusal points the user at the WSL driver status instead of /dev/kfd")]
async fn assert_wsl_refusal_advice(world: &mut E2eWorld) {
    let output = format!(
        "{}\n{}",
        world.cli_output.as_deref().unwrap_or(""),
        world.cli_stderr.as_deref().unwrap_or("")
    );
    assert!(
        !output.contains("/dev/kfd is present"),
        "WSL has no /dev/kfd, so advice to confirm it cannot clear the condition:\n{output}"
    );
    assert!(
        output.contains("`driver_status` is `wsl_rocdxg_ready`"),
        "the refusal must name the status `rocm examine` reports as ready:\n{output}"
    );
}

#[then(
    "inspecting that machine reports the driver status as missing, which is what the refusal sends the user to check"
)]
async fn assert_inspection_agrees_with_the_refusal(world: &mut E2eWorld) {
    // The refusal says to run `rocm examine --verbose` and compare `driver_status`
    // with the ready value. Run exactly that on the same planted machine: the
    // command must exist, accept those arguments, and show the condition the
    // refusal is about.
    push_planted_wsl_machine_env(world, "");
    let (text, _, text_rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--verbose"]);
    assert_eq!(text_rc, 0, "`rocm examine --verbose` failed:\n{text}");
    assert_eq!(
        field_value(&text, "driver_status"),
        Some("wsl_rocdxg_missing"),
        "{text}"
    );
    // The machine-readable form of the same machine keeps its own check, so the
    // JSON field cannot drift unnoticed while the text form passes. Each run
    // consumes the scenario environment, so it is planted again.
    push_planted_wsl_machine_env(world, "");
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    assert_eq!(
        inspection_str(&json, "/summary/driver/status"),
        "wsl_rocdxg_missing",
        "{json:#}"
    );
}

/// What the planted runtime's own `librocdxg.so.1` holds, so a read through a link
/// shows which file the link points at.
const PLANTED_RUNTIME_ROCDXG: &str = "the runtime's own librocdxg";

/// A planted managed runtime makes every `rocm` start run the startup update
/// check, which looks for a PATH Python and asks the package index. The
/// scenarios that plant one are about the host, not updates, and the check's
/// lookups would make their outcome depend on the runner. Like every scenario env
/// it is consumed by one run, so a step that runs `rocm` again re-plants it.
fn disable_startup_update_check(world: &mut E2eWorld) {
    world
        .command_env
        .push(("ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK", "1".into()));
}

/// Write a managed wheel runtime's manifest into the planted runtime registry:
/// plain JSON in the registry schema, as `rocm install sdk` would have written
/// it, naming `family` and `channel`. `rocm_sdk` adds the import record of a
/// runtime whose libraries a scenario plants; a scenario that only needs the
/// family on disk leaves it out. Disables the startup update check, which a
/// planted runtime would otherwise start.
fn write_planted_runtime_manifest(
    world: &mut E2eWorld,
    runtime_key: &str,
    channel: &str,
    family: &str,
    version: &str,
    rocm_sdk: Option<serde_json::Value>,
) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let registry = root.join("data/runtimes/registry");
    std::fs::create_dir_all(&registry).expect("failed to create the runtime registry");
    let mut manifest = serde_json::json!({
        "runtime_key": runtime_key,
        "runtime_id": format!("therock-{channel}:{family}"),
        "channel": channel,
        "format": "wheel",
        "family": family,
        "family_source": "e2e",
        "version": version,
        "install_root": root.join("wheel-runtime").display().to_string(),
        "selected_artifact_url": "https://example.invalid/e2e.whl",
        "installed_at_unix_ms": 1,
    });
    if let Some(rocm_sdk) = rocm_sdk {
        manifest["rocm_sdk"] = rocm_sdk;
    }
    std::fs::write(
        registry.join(format!("{runtime_key}.json")),
        serde_json::to_vec_pretty(&manifest).expect("manifest serialises"),
    )
    .expect("failed to write the planted runtime manifest");
    disable_startup_update_check(world);
}

/// Plant a managed wheel runtime in the registry, with the library directory its
/// HSA runtime lives in. `with_unversioned` also plants `librocdxg.so` beside the
/// versioned copy, which is the layout where the runtime loads its own copy.
///
/// Black-box: plain JSON in the registry schema, as `rocm install sdk` would
/// have written it, with files standing in for the libraries (an empty file is
/// enough for a check of which names exist).
fn plant_managed_runtime_with_rocdxg(world: &mut E2eWorld, with_unversioned: bool) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let lib = root.join("wheel-runtime/lib");
    std::fs::create_dir_all(&lib).expect("failed to create the planted runtime lib");
    std::fs::write(lib.join("libhsa-runtime64.so.1"), "").expect("failed to plant the runtime");
    std::fs::write(lib.join("librocdxg.so.1"), PLANTED_RUNTIME_ROCDXG)
        .expect("failed to plant librocdxg.so.1");
    if with_unversioned {
        std::fs::write(lib.join("librocdxg.so"), "").expect("failed to plant librocdxg.so");
    }
    let rocm_sdk = serde_json::json!({
        "import_ok": true,
        "root_path": root.join("wheel-runtime").display().to_string(),
        "bin_path": root.join("wheel-runtime/bin").display().to_string(),
        "library_paths": [lib.display().to_string()],
    });
    write_planted_runtime_manifest(
        world,
        "wsl-rocdxg-runtime",
        "nightly",
        "gfx1151",
        "10.3.0a20261113",
        Some(rocm_sdk),
    );
}

#[given("a WSL machine with a managed runtime that ships only a versioned librocdxg")]
async fn wsl_machine_with_runtime_shipping_only_versioned_rocdxg(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "/opt/rocm/lib");
    plant_managed_runtime_with_rocdxg(world, false);
}

#[given("a machine that is not WSL with a managed runtime that ships only a versioned librocdxg")]
async fn native_machine_with_runtime_shipping_only_versioned_rocdxg(world: &mut E2eWorld) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    // A simulated host root with no `/dev/dxg` and no Microsoft kernel string.
    std::fs::create_dir_all(root.join("host-root/proc")).expect("failed to create planted /proc");
    plant_managed_runtime_with_rocdxg(world, false);
    world.command_env.push((
        "ROCM_CLI_TEST_HOST_ROOT",
        root.join("host-root").into_os_string(),
    ));
}

#[given("a WSL machine with a managed runtime whose librocdxg.so is a link to a missing file")]
async fn wsl_machine_with_runtime_holding_a_dangling_rocdxg_link(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "/opt/rocm/lib");
    plant_managed_runtime_with_rocdxg(world, false);
    let lib = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("wheel-runtime/lib");
    // The loader's open() fails on a broken link as on a missing file, so this is
    // as good as no link: the runtime loads the host's librocdxg.
    plant_dangling_link("gone.so.9", &lib.join("librocdxg.so"));
}

/// A link to a file that does not exist. The scenario is `@requires-os:linux`, so
/// the non-Unix arm exists only to keep the harness compiling on Windows.
#[cfg(unix)]
fn plant_dangling_link(target: &str, link: &std::path::Path) {
    std::os::unix::fs::symlink(target, link).expect("failed to plant a dangling link");
}

#[cfg(not(unix))]
fn plant_dangling_link(_target: &str, _link: &std::path::Path) {
    unreachable!("a Linux-only scenario step");
}

#[given("a WSL machine with a managed runtime that has librocdxg.so beside its own copy")]
async fn wsl_machine_with_runtime_holding_unversioned_rocdxg(world: &mut E2eWorld) {
    plant_wsl_machine_with_unregistered_rocdxg(world, "/opt/rocm/lib");
    plant_managed_runtime_with_rocdxg(world, true);
}

fn planted_runtime_librocdxg_copy(world: &E2eWorld) -> String {
    world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("wheel-runtime/lib/librocdxg.so.1")
        .display()
        .to_string()
}

fn unlinked_runtime_librocdxg(world: &E2eWorld) -> Vec<String> {
    assert_eq!(world.cli_rc, Some(0), "`rocm examine --json` failed");
    let json = parsed_json(world);
    json.pointer("/summary/unlinked_runtime_librocdxg")
        .and_then(serde_json::Value::as_array)
        .unwrap_or_else(|| panic!("no unlinked_runtime_librocdxg list:\n{json:#}"))
        .iter()
        .filter_map(|path| path.as_str().map(str::to_owned))
        .collect()
}

#[then("the inspection lists that runtime's librocdxg as one its own runtime does not load")]
async fn assert_runtime_librocdxg_listed(world: &mut E2eWorld) {
    assert_eq!(
        unlinked_runtime_librocdxg(world),
        vec![planted_runtime_librocdxg_copy(world)]
    );
}

#[then("the inspection lists no runtime librocdxg that its own runtime does not load")]
async fn assert_runtime_librocdxg_not_listed(world: &mut E2eWorld) {
    assert_eq!(unlinked_runtime_librocdxg(world), Vec::<String>::new());
}

#[when(
    "the user runs the command the inspection advises for that runtime's librocdxg and inspects again"
)]
async fn user_follows_the_runtime_librocdxg_advice(world: &mut E2eWorld) {
    // The scenario env is consumed by each run; a scenario that inspected before
    // this step needs the machine planted again.
    if world.command_env.is_empty() {
        push_planted_wsl_machine_env(world, "/opt/rocm/lib");
        disable_startup_update_check(world);
    }
    let (text, _, text_rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--verbose"]);
    assert_eq!(text_rc, 0, "`rocm examine` failed:\n{text}");
    let line = text
        .lines()
        .find(|line| line.trim_start().starts_with("wsl_runtime_librocdxg:"))
        .unwrap_or_else(|| panic!("the inspection has no wsl_runtime_librocdxg line:\n{text}"));
    let command = line.rsplit_once("run: ").map_or_else(
        || panic!("the line names no command: {line}"),
        |(_, command)| command.trim(),
    );
    let status = std::process::Command::new("sh")
        .arg("-c")
        .arg(command)
        .status()
        .expect("failed to run the advised command");
    assert!(status.success(), "the advised command failed: {command}");
    // Clearing the finding is not enough: a link to the wrong file would clear it
    // too. The unversioned name must read as the runtime's own copy.
    let link = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("wheel-runtime/lib/librocdxg.so");
    assert_eq!(
        std::fs::read_to_string(&link).expect("librocdxg.so does not resolve"),
        PLANTED_RUNTIME_ROCDXG
    );
    // The scenario env is consumed by each run (`mem::take` in
    // `run_rocm_with_scenario_env`), so the second run needs it planted again.
    push_planted_wsl_machine_env(world, "/opt/rocm/lib");
    disable_startup_update_check(world);
    let (stdout, stderr, rc) =
        crate::run_rocm_with_scenario_env(world, &["examine", "--framework", "skip", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// The `rocm_support` line's value, or `None` when the report has no such line.
fn rocm_support_line(output: &str) -> Option<&str> {
    field_value(output, "rocm_support")
}

/// What `rocm examine` reported as the detected GPU target and the ROCm package
/// family covering it, with the report's `<unknown>` placeholder read back as
/// "absent" so the two can be reasoned about as the CLI's own
/// `gpu_support_level` inputs.
fn detected_gpu_facts(output: &str) -> (Option<&str>, Option<&str>) {
    let field = |name| field_value(output, name).filter(|value| *value != "<unknown>");
    (
        field("detected_gfx_target"),
        field("compatible_therock_family"),
    )
}

/// Whether the report is for a WSL host whose driver path is not ready, read from
/// the report's own `wsl` and `driver_status` fields. On such a host the support
/// sentence sends the user to `rocm diagnose` whatever GPU target the report has,
/// because the target can come from the Windows host while the distro has no
/// usable path to it (`ExamineSummary::rocm_support_sentence` in `rocm-core`).
/// `wsl_rocdxg_ready` is the one status that means the path is ready.
fn wsl_driver_path_not_ready(output: &str) -> bool {
    field_value(output, "wsl") == Some("true")
        && field_value(output, "driver_status").is_some_and(|status| status != "wsl_rocdxg_ready")
}

/// ROCMAI-550: the report answers the support question on every host, including
/// the ones where the honest answer is "this build cannot tell".
#[then("the inspection states this host's ROCm support level")]
async fn assert_examine_states_a_support_level(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = rocm_support_line(output).unwrap_or_else(|| {
        panic!(
            "`rocm examine` printed no `rocm_support` line. Other surfaces send \
             the user here to find out whether this GPU is supported, so there \
             is no host on which the answer may be silence:\n{output}"
        )
    });
    assert!(
        !line.is_empty(),
        "the `rocm_support` line states nothing:\n{output}"
    );
}

/// The cross-check. The claim is judged against the two facts the same report
/// prints, not against a hardcoded expectation, so this says something on every
/// lane: the mock lane detects no GPU and must not be told it has ROCm support;
/// the GPU runners have a covering package family and must not be told their
/// card has no ROCm build.
#[then("the support level agrees with the GPU the inspection detected")]
async fn assert_support_level_agrees_with_detection(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = rocm_support_line(output).expect("no rocm_support line");
    let (detected, family) = detected_gpu_facts(output);

    // A WSL host whose driver path is not ready is told to fix that first, even
    // with a GPU target and a covering package family: the target can come from
    // the Windows host, and no install or serve can use the GPU until the
    // distro's own path to it works. So the line must neither claim full support
    // nor point at an install, and it names the command that clears the path.
    if detected.is_some() && wsl_driver_path_not_ready(output) {
        assert!(
            line.contains("WSL GPU path is not ready") && line.contains("`rocm diagnose`"),
            "a WSL host whose driver path is not ready is sent to `rocm diagnose`: \
             {line}\n{output}"
        );
        assert!(
            !line.contains("full ROCm/HIP support") && !line.contains("rocm install sdk"),
            "no support or install may be promised while the WSL GPU path is not \
             ready: {line}\n{output}"
        );
        return;
    }

    match (detected, family) {
        // A package family covers this GPU: full ROCm/HIP support, and the
        // report must not hedge it into either of the weaker answers.
        (_, Some(_)) => {
            assert!(
                line.contains("full ROCm/HIP support"),
                "a GPU with a covering ROCm package family is supported, and the \
                 support line must say so: {line}\n{output}"
            );
            assert!(
                !line.contains("not supported by ROCm") && !line.starts_with("unknown"),
                "{line}\n{output}"
            );
        }
        // Nothing detected at all. The honest answer is "unknown"; claiming
        // either support or a working Vulkan backend would be inventing
        // hardware.
        (None, None) => {
            assert!(
                line.starts_with("unknown"),
                "no GPU was detected, so neither support nor its absence can be \
                 claimed: {line}\n{output}"
            );
            assert!(
                !line.contains("Vulkan backend can still be used"),
                "no backend may be promised for a GPU that was not found: \
                 {line}\n{output}"
            );
        }
        // Detected, with no family covering it. Both answers are legitimate
        // here and which one is correct depends on the catalog: `gfx90c` is
        // *known* to have no ROCm build (Vulkan-only), anything unrecognised is
        // a gap in what this build knows (unknown). What is never legitimate is
        // claiming ROCm support for a GPU no package family covers.
        (Some(gfx), None) => {
            assert!(
                line.contains(gfx),
                "the support line must name the target it is judging: {line}\n{output}"
            );
            assert!(
                line.contains("not supported by ROCm") || line.contains("unknown"),
                "no ROCm package family covers {gfx}, so the line must report \
                 either a Vulkan-only GPU or an unknown one: {line}\n{output}"
            );
            assert!(
                !line.contains("full ROCm/HIP support"),
                "a GPU with no covering package family must not be reported as \
                 ROCm-supported: {line}\n{output}"
            );
        }
    }
}

/// AGENTS.md wants a line that tells the user what they can do, and a named
/// command that can actually clear the condition it was printed for.
///
/// So the assertion is the *specific* command each tier owes, not "some `rocm`
/// word appears": `contains("rocm ")` is satisfied by `rocm examine` echoing
/// its own name, by a stray `rocm diagnose` on a ROCm-capable host, and by
/// every wrong-tier command there is. Which tier applies is read from the same
/// three fields the renderer classifies on, so this says something different —
/// and falsifiable — on each lane rather than collapsing to one weak check.
///
/// The placeholders those fields fall back to are pinned by
/// `rocm_core`'s `examine_render_spells_its_absent_value_placeholders`, so this
/// cannot silently start reading every host as "nothing detected" if the
/// renderer's wording changes.
#[then("the support level leaves a command that fits this host")]
async fn assert_support_level_advice_fits(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = rocm_support_line(output).expect("no rocm_support line");
    let (detected, family) = detected_gpu_facts(output);
    // `detected_therock_family` is the managed SDK that *is* installed, as
    // opposed to `compatible_therock_family`, which is what this GPU could run.
    let installed_sdk = field_value(output, "detected_therock_family")
        .filter(|value| *value != "<not detected>" && *value != "<unknown>");

    let (expected, forbidden): (&str, &[&str]) = match (detected, family, installed_sdk) {
        // A WSL host whose driver path is not ready: the path comes first, for
        // every tier below, because neither an install nor a serve can use a GPU
        // the distro cannot reach.
        (Some(_), _, _) if wsl_driver_path_not_ready(output) => {
            ("rocm diagnose", &["rocm install sdk", "rocm serve"])
        }
        // ROCm-capable with the managed SDK for THIS GPU's family already in
        // place: installing one clears nothing, so the line must point at
        // serving instead.
        (_, Some(family), Some(installed)) if installed == family => {
            ("rocm serve <model>", &["rocm install sdk"])
        }
        // ROCm-capable with a managed SDK installed, but for another family —
        // a GPU swap, an eGPU, or a second card. The install on disk was never
        // built for this GPU, so the one it needs is still the next step and
        // the line must not offer to serve on what is there.
        (_, Some(_), Some(_)) => ("rocm install sdk --family", &["serve on it"]),
        // ROCm-capable with no managed SDK yet: that install is the next step.
        (_, Some(_), None) => ("rocm install sdk", &[]),
        // A GPU no package family covers. Two different tiers land here and
        // they do NOT owe the same command, which this arm used to miss:
        //
        //  * merely unrecognized — the catalog has no opinion, and it may be a
        //    newer ROCm-capable card, so pinning the Vulkan backend would claim
        //    something nothing established. Plain `rocm serve <model>`, and
        //    `--engine lemonade` is forbidden.
        //  * confirmed to have no ROCm build (gfx90c) — Vulkan is the backend
        //    that can serve it, so the advice names it.
        //
        // Told apart by the line's own level wording, which is what the user
        // reads. Before this split the arm required `--engine lemonade` for
        // both, so a lane with an unrecognized GPU would have failed against
        // *correct* output; no current lane has one, which is the only reason
        // it stayed green.
        (Some(_), None, _) if line.contains("is not in this build's catalog") => (
            "rocm serve <model>",
            &["rocm install sdk", "--engine lemonade"],
        ),
        // The two probed Vulkan tiers land here too, and neither owes `--engine
        // lemonade`: on both, nothing has established a backend that can serve
        // this GPU, so naming an engine would promise a run the evidence does
        // not support. A driver is what clears either condition.
        //
        // Both arms are load-bearing and must stay: the catch-all below demands
        // `--engine lemonade`, which neither tier's text contains, so a host in
        // either tier fails examine-60 the moment one of them is dropped. No CI
        // lane carries a detected, ROCm-unsupported GPU, so that regression is
        // silent here and only shows up on the first such runner.
        //
        // Told apart by each tier's own wording, as the catalog arm above is:
        // `VulkanUnconfirmed` says the probe could not settle it, `NoGpuBackend`
        // says it looked and found nothing. The `VulkanUnconfirmed` guard reads
        // `rocm_core`'s own constant rather than a copy of its text, so the two
        // cannot drift apart when the sentence is reworded.
        //
        // What that tier owes is ``run `vulkaninfo` ``, not "install a Vulkan
        // driver": `rocm_support_line` drops the install advice on a Windows
        // host whose AMD display driver the summary already found, since that
        // driver *is* the Vulkan driver there. `vulkaninfo` is the one step that
        // can clear this condition on every host that reaches it.
        (Some(_), None, _) if line.contains(rocm_core::VULKAN_UNCONFIRMED_CLAIM) => (
            "run `vulkaninfo`",
            &["rocm install sdk", "--engine lemonade"],
        ),
        (Some(_), None, _) if line.contains("no Vulkan GPU driver was found") => {
            ("install one", &["rocm install sdk", "--engine lemonade"])
        }
        (Some(_), None, _) => (
            "rocm serve <model> --engine lemonade",
            &["rocm install sdk"],
        ),
        // Nothing detected: `rocm serve` is refused outright by the
        // no-usable-GPU pre-flight, so naming it would be advice that cannot
        // clear the condition it is printed for.
        (None, None, _) => ("rocm diagnose", &["rocm serve", "rocm install sdk"]),
    };

    assert!(
        line.contains(expected),
        "this host's support tier owes `{expected}`, and the line has to name a \
         command that can actually clear the condition it was printed for: \
         {line}\n{output}"
    );
    for command in forbidden {
        assert!(
            !line.contains(command),
            "`{command}` cannot clear anything on this host: {line}\n{output}"
        );
    }
}

/// A KFD `gfx_target_version` naming gfx90c, the Vega iGPU in Renoir /
/// Lucienne / Cezanne / Barcelo APUs.
///
/// The kernel packs the target as `major * 10000 + minor * 100 + step`, so
/// `9.0.12` is `90012` and decodes to `gfx90c` (step 12 is the hex `c`). This
/// is the one target the CLI recognizes *and* refuses to map to a ROCm package
/// family, so it is what reaches the support level these scenarios are about.
const KFD_GFX90C_TARGET_VERSION: &str = "90012";

/// `vulkaninfo --summary` on a host whose Vega iGPU is driven by Mesa RADV.
const RADV_VULKANINFO_SUMMARY: &str = "\
Devices:
========
GPU0:
\tapiVersion     = 1.3.274
\tvendorID       = 0x1002
\tdeviceID       = 0x1636
\tdeviceType     = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName     = AMD Radeon Graphics (RADV RENOIR)
\tdriverID       = DRIVER_ID_MESA_RADV
\tdriverName     = radv
";

/// `vulkaninfo --summary` on a host with only Mesa's CPU rasteriser: a complete
/// Vulkan implementation, and not a GPU.
const LAVAPIPE_VULKANINFO_SUMMARY: &str = "\
Devices:
========
GPU0:
\tapiVersion     = 1.3.255
\tvendorID       = 0x10005
\tdeviceType     = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName     = llvmpipe (LLVM 15.0.7, 256 bits)
\tdriverName     = llvmpipe
";

/// `vulkaninfo --summary` on a host whose only Vulkan device is a discrete
/// NVIDIA GPU: real hardware, a real GPU path, and not one an AMD stack can
/// use. Deliberately *not* a CPU device, so it takes the non-AMD arm rather
/// than the software-only one.
const NVIDIA_VULKANINFO_SUMMARY: &str = "\
Devices:
========
GPU0:
\tapiVersion     = 1.3.260
\tvendorID       = 0x10de
\tdeviceType     = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName     = NVIDIA GeForce RTX 4070
\tdriverName     = nvidia
";

/// Plant a host whose GPU is identified but has no ROCm package family,
/// carrying the Vulkan state the caller describes.
///
/// `icd_manifest` is the ICD file name the loader would find and
/// `vulkaninfo_summary` what `vulkaninfo --summary` prints; `None` for either
/// means that half of the evidence is absent.
///
/// The `vulkaninfo` stub is planted in **both** directions, because `PATH`
/// still reaches the rest of the machine: a runner with a real `vulkaninfo`
/// installed would otherwise answer for the fixture, and a scenario about a
/// host with no Vulkan driver has to be hermetic about the host and not only
/// about the planted root.
///
/// `None` plants a stub that **succeeds and reports no devices**, not one that
/// fails. That distinction is the whole point of the `enumerated` input to
/// `classify_vulkan_support`: a tool that exits non-zero answered nothing, and
/// must leave the host `Inconclusive`, while one that runs and lists nothing is
/// the genuine "looked and found none" that earns a confirmed `Absent`. The
/// earlier `exit 1` stub pinned exactly the conflation this probe exists to
/// avoid, so examine-62 passed for the wrong reason.
fn plant_unsupported_gpu(
    world: &mut E2eWorld,
    icd_manifest: Option<&str>,
    vulkaninfo_summary: Option<&str>,
) {
    let root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .to_owned();
    let host_root = root.join("host-root");

    let node = host_root.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        format!(
            "cpu_cores_count 0\nsimd_count 56\ngfx_target_version {KFD_GFX90C_TARGET_VERSION}\n"
        ),
    )
    .expect("failed to write planted KFD node properties");

    if let Some(manifest) = icd_manifest {
        let icd_dir = host_root.join("usr/share/vulkan/icd.d");
        std::fs::create_dir_all(&icd_dir).expect("failed to create planted ICD dir");
        std::fs::write(
            icd_dir.join(manifest),
            "{\"file_format_version\":\"1.0.0\",\"ICD\":{\"library_path\":\"libvulkan_fake.so\"}}\n",
        )
        .expect("failed to write planted ICD manifest");
    }

    let vulkaninfo = match vulkaninfo_summary {
        Some(summary) => format!("#!/bin/sh\ncat <<'ROCM_E2E_EOF'\n{summary}ROCM_E2E_EOF\n"),
        // Exit 0 with an empty `Devices:` section: the tool answered, and the
        // answer is "none". See this function's doc comment.
        None => "#!/bin/sh\nprintf 'Devices:\\n=======\\n'\nexit 0\n".to_owned(),
    };
    // `lspci` is the same empty-bus stub the other GPU fixtures plant: the
    // probe must succeed without describing the runner's real cards.
    put_fake_executables_on_path(
        world,
        &[
            ("lspci", "#!/bin/sh\nexit 0\n"),
            ("vulkaninfo", &vulkaninfo),
        ],
    );
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

#[given("a machine whose GPU has no official support but has a working Vulkan driver")]
async fn unsupported_gpu_with_vulkan(world: &mut E2eWorld) {
    plant_unsupported_gpu(
        world,
        Some("radeon_icd.x86_64.json"),
        Some(RADV_VULKANINFO_SUMMARY),
    );
}

#[given("a machine whose GPU has no official support and no Vulkan driver")]
async fn unsupported_gpu_without_vulkan(world: &mut E2eWorld) {
    plant_unsupported_gpu(world, None, None);
}

/// The *common* no-driver shape, and the one examine-62 does not cover: a host
/// with no ICD and no `vulkaninfo` to ask. The probe must then report that it
/// could not confirm, rather than either promising Vulkan or declaring it absent.
///
/// Deleting the planted stub is not enough on its own, and doing only that would
/// contradict `plant_unsupported_gpu`'s own "planted in both directions" reason:
/// that function leaves the runner's `PATH` on the end, so a CI host with a real
/// `vulkaninfo` installed would answer for the fixture and this scenario would
/// describe the runner rather than the planted machine. So `PATH` is narrowed to
/// the fake directory as well. `lspci` stays in it, and the fake executables are
/// `#!/bin/sh` scripts reached by absolute path, so nothing else the probe needs
/// is lost — only the ability to find a `vulkaninfo` anywhere.
#[given("a machine whose GPU has no official support and no way to check Vulkan")]
async fn unsupported_gpu_without_vulkaninfo(world: &mut E2eWorld) {
    plant_unsupported_gpu(world, None, None);
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin");
    std::fs::remove_file(bin.join("vulkaninfo")).expect("failed to remove the planted vulkaninfo");
    // Pushed after `plant_unsupported_gpu`'s own entry: `command_env` is applied
    // in order, so this is the `PATH` the child sees.
    let path =
        std::env::join_paths(std::iter::once(bin)).expect("fake-bin cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[then("the inspection says it could not confirm whether a Vulkan driver is there")]
async fn assert_vulkan_unconfirmed(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = rocm_support_line(output).expect("no rocm_support line");
    // The constant itself, not a copy of its text: this is the same sentence
    // `lemonade_engine_note` renders a few lines further down the same report,
    // and reading it from `rocm_core` is what stops this assertion drifting away
    // from the wording it is meant to pin.
    assert!(
        line.contains(rocm_core::VULKAN_UNCONFIRMED_CLAIM),
        "the support line must say the probe could not settle it, not assert \
         a driver is absent: {line}\n{output}"
    );
    assert!(
        line.contains("run `vulkaninfo`"),
        "and still name the one step that can settle it: {line}\n{output}"
    );
    assert!(
        !line.contains("Vulkan backend") && !line.contains("runs on"),
        "and it must not promise a Vulkan path it never established: {line}\n{output}"
    );
}

#[given("a machine whose GPU has no official support and only a software renderer")]
async fn unsupported_gpu_with_software_renderer(world: &mut E2eWorld) {
    plant_unsupported_gpu(
        world,
        Some("lvp_icd.x86_64.json"),
        Some(LAVAPIPE_VULKANINFO_SUMMARY),
    );
}

/// The `render`-group shape: a real GPU driver manifest the loader would find,
/// and a `vulkaninfo` that enumerates only the CPU rasteriser because this user
/// cannot open the device node.
///
/// Deliberately the *same* enumeration as the step above, with only the
/// manifest changed. The two scenarios are a discrimination rather than two
/// assertions: the device evidence alone cannot tell the hosts apart, so an
/// implementation that reads it before the ICD evidence reports both as a
/// confirmed absence and fails exactly one of the pair.
#[given(
    "a machine whose GPU has no official support and a Vulkan driver masked by a software renderer"
)]
async fn unsupported_gpu_with_masked_vulkan_driver(world: &mut E2eWorld) {
    plant_unsupported_gpu(
        world,
        Some("radeon_icd.x86_64.json"),
        Some(LAVAPIPE_VULKANINFO_SUMMARY),
    );
}

/// examine-66: a GPU ICD beside an enumeration of real, non-AMD hardware.
#[given(
    "a machine whose GPU has no official support and a Vulkan driver that enumerates only non-AMD hardware"
)]
async fn unsupported_gpu_with_non_amd_enumeration(world: &mut E2eWorld) {
    plant_unsupported_gpu(
        world,
        Some("radeon_icd.x86_64.json"),
        Some(NVIDIA_VULKANINFO_SUMMARY),
    );
}

/// examine-67: a GPU ICD, and a `vulkaninfo` that runs, exits 0 and lists
/// nothing. `plant_unsupported_gpu`'s `None` summary is exactly that stub —
/// see its doc comment — so the answer is in hand and empty.
#[given("a machine whose GPU has no official support and a Vulkan driver that enumerates nothing")]
async fn unsupported_gpu_with_empty_enumeration(world: &mut E2eWorld) {
    plant_unsupported_gpu(world, Some("radeon_icd.x86_64.json"), None);
}

/// examine-68: examine-67 with the `vulkaninfo` stub taken away, so nothing
/// ever answered. `PATH` is narrowed to the fake directory for the same reason
/// `unsupported_gpu_without_vulkaninfo` narrows it: otherwise a runner with a
/// real `vulkaninfo` installed answers for the fixture.
#[given("a machine whose GPU has no official support and a Vulkan driver but no way to enumerate")]
async fn unsupported_gpu_with_driver_but_no_vulkaninfo(world: &mut E2eWorld) {
    plant_unsupported_gpu(world, Some("radeon_icd.x86_64.json"), None);
    let bin = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("fake-bin");
    std::fs::remove_file(bin.join("vulkaninfo")).expect("failed to remove the planted vulkaninfo");
    let path =
        std::env::join_paths(std::iter::once(bin)).expect("fake-bin cannot hold a separator");
    world.command_env.push(("PATH", path));
}

#[then("the inspection says none of the enumerated devices is an AMD GPU")]
async fn assert_non_amd_enumeration_named(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("none of the devices it enumerated is an AMD GPU"),
        "the report must say what it actually found -- real hardware that is not AMD -- \
         rather than a missing driver:\n{output}"
    );
    assert!(
        !output.contains("install `vulkaninfo` to confirm"),
        "`vulkaninfo` ran and answered, so the host must not be sent to install it:\n{output}"
    );
}

#[then("the inspection says vulkaninfo ran and listed no device")]
async fn assert_empty_enumeration_named(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("`vulkaninfo` ran and listed no device"),
        "an answered-but-empty enumeration must be reported as such:\n{output}"
    );
    assert!(
        !output.contains("install `vulkaninfo` to confirm"),
        "the tool is already installed and has already answered:\n{output}"
    );
}

#[then("the inspection asks for vulkaninfo to confirm")]
async fn assert_unenumerated_asks_for_vulkaninfo(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("no device was enumerated (install `vulkaninfo` to confirm)"),
        "this is the one arm where the tool really is missing, so the advice is true \
         here and must be given:\n{output}"
    );
}

#[then("the inspection does not say a Vulkan driver is missing")]
async fn assert_vulkan_driver_not_denied(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        !output.contains("no Vulkan GPU driver was found"),
        "a driver this very report lists in `icds` must not be declared missing:\n{output}"
    );
    assert!(
        !output.contains("install one"),
        "nor may the host be sent to install what it already has:\n{output}"
    );
    assert!(
        output.contains("vulkan: driver_present_devices_unverified"),
        "the machine-readable status must say the driver is there and unconfirmed:\n{output}"
    );
}

#[then("the inspection names the installed Vulkan driver it could not confirm")]
async fn assert_masked_vulkan_driver_named(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    let line = rocm_support_line(output).expect("no rocm_support line");
    assert!(
        line.contains("a Vulkan driver is installed"),
        "the support sentence must say what was actually established: {line}\n{output}"
    );
    // The evidence line is where a reader can check that claim: it has to name
    // the driver the manifest implies and the reason nothing was confirmed, or
    // "a driver is installed" is just another unbacked promise.
    assert!(
        output.contains("Mesa RADV is installed"),
        "the evidence line must name the driver the planted manifest implies:\n{output}"
    );
    assert!(
        output.contains("software (CPU) Vulkan device"),
        "and why it could not be confirmed:\n{output}"
    );
    assert!(
        !output.contains("the Vulkan backend can be used"),
        "but an unconfirmed driver is not a confirmed device:\n{output}"
    );
}

#[then("the inspection reports the GPU as unsupported by the official stack")]
async fn assert_gpu_unsupported_by_rocm(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("rocm_support:") && output.contains("not supported by ROCm"),
        "the inspection must say the GPU was identified and has no ROCm build:\n{output}"
    );
}

#[then("the inspection reports that models can still run through Vulkan")]
async fn assert_vulkan_offered(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("the Vulkan backend can be used"),
        "a host with a working Vulkan device must be told so:\n{output}"
    );
    assert!(
        output.contains("vulkan: available"),
        "the machine-readable line must agree with the sentence:\n{output}"
    );
}

#[then("the inspection names the Vulkan driver it found")]
async fn assert_vulkan_driver_named(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    // The driver the planted device reported, not a guess from the ICD file
    // name: naming it is what lets a reader check the claim.
    //
    // Asserted on the `rocm_support` line specifically, not the whole output.
    // The `vulkan:` evidence line also carries the driver name, so a plain
    // `output.contains("radv")` passed even when the support sentence — the
    // half that actually makes the claim — named nothing at all.
    let line = rocm_support_line(output).expect("no rocm_support line");
    assert!(
        line.contains("radv"),
        "the support sentence itself must name the driver, not just the \
         evidence line: {line}\n{output}"
    );
}

#[then("the inspection does not claim models can run through Vulkan")]
async fn assert_vulkan_not_promised(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        !output.contains("the Vulkan backend can be used"),
        "a host with no usable Vulkan GPU must not be promised one:\n{output}"
    );
    assert!(
        !output.contains("Vulkan backend is expected to work"),
        "a host with no usable Vulkan GPU must not be promised one:\n{output}"
    );
}

#[then("the inspection says no Vulkan driver was found")]
async fn assert_no_vulkan_driver_reported(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("no Vulkan GPU driver was found"),
        "the inspection must say why no GPU path is open:\n{output}"
    );
    assert!(
        output.contains("install one"),
        "the advice must be able to clear the condition it is printed for:\n{output}"
    );
}

#[then("the inspection says the only renderer it found runs on the CPU")]
async fn assert_software_renderer_reported(world: &mut E2eWorld) {
    let output = world.cli_output.as_ref().expect("no command was run");
    assert!(
        output.contains("not a GPU path"),
        "a CPU rasteriser must be named as such, not counted as a GPU:\n{output}"
    );
    // The support level must agree, not just the evidence line. Without this the
    // scenario still passed when `gpu_support_level` ignored the probe entirely:
    // the absence of a Vulkan promise was coming from the status wording alone,
    // so nothing here held the classification itself.
    assert!(
        output.contains("no Vulkan GPU driver was found"),
        "a host whose only renderer is the CPU has no GPU backend, and the support \
         line must say so:\n{output}"
    );
}

// ── What the help itself promises ──────────────────────────────────

#[when("the user reads the serve examples the help offers")]
async fn user_reads_serve_examples(world: &mut E2eWorld) {
    // Both example blocks that name a model: the top-level one a new user meets
    // first, and `serve`'s own.
    let (general, _, _) = crate::run_rocm(world, &["help"]);
    let (serve, _, _) = crate::run_rocm(world, &["serve", "--help"]);
    let (listing, _, _) = crate::run_rocm(world, &["model", "--verbose"]);
    world.cli_output = Some(format!("{general}\n{serve}"));
    world.cli_other_output = Some(listing);
}

#[then("every model named there is one the CLI can resolve")]
async fn assert_example_models_resolve(world: &mut E2eWorld) {
    let help = world.cli_output.as_ref().expect("no help output");
    let listing = world.cli_other_output.as_ref().expect("no model listing");
    let examples = e2e_cucumber::help_text::serve_example_models(help);
    assert!(
        !examples.is_empty(),
        "no `rocm serve <model>` example found in the help:\n{help}"
    );
    let known = e2e_cucumber::help_text::known_model_names(listing);
    assert!(
        !known.is_empty(),
        "could not read any model name out of the listing:\n{listing}"
    );
    // Two forms are legitimate, and the README documents both: a name the CLI's
    // own catalog answers to, or an explicit `owner/repo` reference to fetch. The
    // check accepts either, so it says the example must WORK without dictating
    // which model it should be.
    let unresolvable: Vec<&String> = examples
        .iter()
        .filter(|model| {
            !model.contains('/') && !known.iter().any(|name| name.eq_ignore_ascii_case(model))
        })
        .collect();
    assert!(
        unresolvable.is_empty(),
        "the help offers {unresolvable:?} as models to serve, but they are neither a name the \
         model listing knows nor an `owner/repo` reference, so copying the example verbatim \
         cannot work.\nmodel listing knows: {known:?}"
    );
}

#[then("running the CLI with no subcommand is not described as the dashboard command")]
async fn assert_default_command_described_distinctly(world: &mut E2eWorld) {
    let help = world.cli_output.as_ref().expect("no help output");
    // What the help says the dedicated dashboard command does, read from the
    // help rather than hardcoded so the check follows a rewording of it.
    let dash = e2e_cucumber::help_text::command_summary(help, "dash")
        .unwrap_or_else(|| panic!("the help lists no `dash` command:\n{help}"));
    assert!(
        dash.to_ascii_lowercase().contains("dashboard"),
        "expected the help to list a `dash` command that opens the dashboard, but it says \
         {dash:?}:\n{help}"
    );
    // The one sentence describing what the plain command does. Two commands, two
    // different screens: describing the plain one as the dashboard leaves the
    // reader unable to tell them apart, and unaware that it opens something else.
    let sentence = e2e_cucumber::help_text::sentence_containing(help, "with no subcommand")
        .unwrap_or_else(|| {
            panic!("the help does not say what running the CLI with no subcommand does:\n{help}")
        });
    assert!(
        !sentence.to_ascii_lowercase().contains("dashboard"),
        "the help describes running the CLI with no subcommand as opening the dashboard, which \
         is what it also says `dash` does, and the two are different screens:\n  \
         default: {sentence}\n  dash:    {dash}"
    );
}

// The short report `rocm examine` prints by default, and the full one behind
// `--verbose`. The scenarios that need the keys of the full report say "in full
// detail"; these say "checks", which is the default form.

/// A short report is about ten rows; a screen is 24. Held to the screen rather
/// than to the report's current length so that growing it is a decision, and so
/// that the details block coming back fails the scenario.
const ONE_SCREEN_ROWS: usize = 24;

/// The kernel's packing of gfx1100: `11 * 10000 + 0 * 100 + 0`. A target the CLI
/// maps to a ROCm package family, so it reaches the fully supported level that
/// `KFD_GFX90C_TARGET_VERSION` deliberately does not.
const KFD_GFX1100_TARGET_VERSION: &str = "110000";

/// Plant a host with a GPU ROCm supports and a loaded `amdgpu` driver: one KFD
/// node naming the target, the module directory the driver probe looks for, and
/// an empty-bus `lspci` so the probe answers without describing the runner's
/// real cards.
fn plant_supported_gpu_with_driver(world: &mut E2eWorld) {
    plant_gpu_with_driver(world, KFD_GFX1100_TARGET_VERSION);
}

/// [`plant_supported_gpu_with_driver`] for any KFD `gfx_target_version`, so a
/// scenario can plant a target the CLI does not map to a package family.
fn plant_gpu_with_driver(world: &mut E2eWorld, target_version: &str) {
    let host_root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    let node = host_root.join("sys/class/kfd/kfd/topology/nodes/1");
    std::fs::create_dir_all(&node).expect("failed to create planted KFD node");
    std::fs::write(
        node.join("properties"),
        format!("cpu_cores_count 0\nsimd_count 96\ngfx_target_version {target_version}\n"),
    )
    .expect("failed to write planted KFD node properties");
    std::fs::create_dir_all(host_root.join("sys/module/amdgpu"))
        .expect("failed to plant the amdgpu module directory");
    put_fake_executables_on_path(world, &[("lspci", "#!/bin/sh\nexit 0\n")]);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

#[given("a machine with a supported AMD GPU and a working driver")]
async fn supported_gpu_with_a_working_driver(world: &mut E2eWorld) {
    plant_supported_gpu_with_driver(world);
}

/// Plant a managed ROCm SDK for `family` in the runtime registry, as `rocm
/// install sdk` would have written it (plain JSON in the registry schema). The
/// planted GPU's family is `gfx110X-all`; a different one stands for an SDK left
/// over from another card.
fn plant_managed_sdk_for_family(world: &mut E2eWorld, family: &str) {
    write_planted_runtime_manifest(
        world,
        "e2e-next-step-runtime",
        "release",
        family,
        "10.3.0",
        None,
    );
}

#[given(
    "a machine with a supported AMD GPU, a working driver and the ROCm SDK for that GPU installed"
)]
async fn supported_gpu_with_its_sdk_installed(world: &mut E2eWorld) {
    plant_supported_gpu_with_driver(world);
    plant_managed_sdk_for_family(world, "gfx110X-all");
}

#[given(
    "a machine with a supported AMD GPU, a working driver and a ROCm SDK installed for a different GPU"
)]
async fn supported_gpu_with_another_gpus_sdk_installed(world: &mut E2eWorld) {
    plant_supported_gpu_with_driver(world);
    plant_managed_sdk_for_family(world, "gfx1151");
}

/// gfx1300, packed as `13 * 10000 + 0 * 100 + 0`: a target this build's catalog
/// has no package family for and does not mark as Vulkan-only either.
#[given("a machine with an AMD GPU this version does not recognize and a working driver")]
async fn unrecognized_gpu_with_a_working_driver(world: &mut E2eWorld) {
    plant_gpu_with_driver(world, "130000");
}

#[when("the user checks the machine")]
async fn user_checks_the_machine(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["examine"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the short report is printed with a successful exit")]
async fn assert_short_report_exits_successfully(world: &mut E2eWorld) {
    // `examine` reports whether it ran, not what it found, so a machine that
    // is not ready still exits 0; the plain form is the one every user runs.
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the plain report failed:\n{}\n{}",
        short_report(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
}

/// Both runs read the same planted machine, so the scenario environment is
/// restored between them: `run_rocm_with_scenario_env` consumes it. The short
/// report goes in `cli_output`, the full one in `cli_other_output`.
#[when("the user checks the machine and then asks for the full report")]
async fn user_checks_the_machine_then_asks_for_the_full_report(world: &mut E2eWorld) {
    let env = world.save_scenario_env();
    let (short, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["examine"]);
    world.restore_scenario_env(env);
    let (full, _, full_rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--verbose"]);
    assert_eq!(
        full_rc, 0,
        "the full report is a query and exits 0:\n{full}"
    );
    world.cli_output = Some(short);
    world.cli_other_output = Some(full);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user asks for the full report and the machine-readable report together")]
async fn user_asks_for_both_reports_at_once(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["examine", "--verbose", "--json"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

fn short_report(world: &E2eWorld) -> &str {
    world.cli_output.as_deref().expect("no command was run")
}

fn full_report(world: &E2eWorld) -> &str {
    world
        .cli_other_output
        .as_deref()
        .expect("the full report was not requested")
}

#[then("the report fits on one screen")]
async fn assert_report_fits_one_screen(world: &mut E2eWorld) {
    let report = short_report(world);
    assert!(
        report.lines().count() <= ONE_SCREEN_ROWS,
        "{} rows is more than a screen of {ONE_SCREEN_ROWS}:\n{report}",
        report.lines().count()
    );
}

#[then("the report lists no per-field details")]
async fn assert_report_lists_no_details(world: &mut E2eWorld) {
    let report = short_report(world);
    for full_only in ["Details", "runtime_state:", "engine_inventory:", "os:"] {
        assert!(
            !report
                .lines()
                .any(|line| line.trim_start().starts_with(full_only)),
            "`{full_only}` belongs to the full report:\n{report}"
        );
    }
}

#[then("the report says the GPU has full ROCm support")]
async fn assert_report_says_full_rocm_support(world: &mut E2eWorld) {
    let report = short_report(world);
    assert!(
        report.contains("full ROCm/HIP support"),
        "the report does not say ROCm can use the GPU:\n{report}"
    );
}

#[then("the report says the driver is not ready")]
async fn assert_report_says_driver_not_ready(world: &mut E2eWorld) {
    let report = short_report(world);
    let line = report
        .lines()
        .find(|line| line.trim_start().starts_with("Driver:"))
        .unwrap_or_else(|| panic!("the report has no driver line:\n{report}"));
    // The plain-words labels a WSL host with a driver that is not ready prints
    // (`DriverSummary::plain_label`), not the status word itself: the line has to
    // be understandable without knowing what a status word means.
    assert!(
        line.contains("setup incomplete"),
        "the driver line does not say the driver is not ready: {line}\n{report}"
    );
}

/// Pins the wording of the `Driver:` line for the status the scenario's machine
/// produces. `the_wsl_driver_statuses_read_in_plain_words` in `rocm-core` proves
/// the mapping from every WSL status; this proves that the command a user runs
/// prints it, for a machine whose status the Given plants, so a wording that is
/// right in the unit test but never reaches the report still fails here.
#[then(expr = "the driver line says {string}")]
async fn assert_driver_line_says(world: &mut E2eWorld, label: String) {
    let report = short_report(world);
    let line = report
        .lines()
        .find(|line| line.trim_start().starts_with("Driver:"))
        .unwrap_or_else(|| panic!("the report has no driver line:\n{report}"));
    assert_eq!(
        line.trim(),
        format!("Driver: {label}"),
        "the driver line is not the plain-words one:\n{report}"
    );
}

#[then("the report says an AMD GPU was detected")]
async fn assert_report_says_gpu_detected(world: &mut E2eWorld) {
    let report = short_report(world);
    assert!(
        report.lines().any(|line| line.trim() == "AMD GPU detected"),
        "premise: the planted machine has a GPU target:\n{report}"
    );
}

#[then("the report does not send the user to install an SDK or serve a model")]
async fn assert_report_does_not_send_past_diagnose(world: &mut E2eWorld) {
    let report = short_report(world);
    for command in ["rocm install sdk", "rocm serve"] {
        assert!(
            !report.contains(command),
            "the report names `{command}` for a machine whose GPU path is not ready:\n{report}"
        );
    }
}

#[then("the report names no next step")]
async fn assert_report_names_no_next_step(world: &mut E2eWorld) {
    let report = short_report(world);
    assert!(
        !report.contains("Next step:"),
        "the report names a next step where there is no `rocm` command to name:\n{report}"
    );
}

/// The last non-empty line of a report.
fn last_line(report: &str) -> &str {
    report
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or_else(|| panic!("the report is empty"))
}

/// The closing line of a report names `command` as the next step. A command with
/// the `<model>` placeholder also says what goes there and where to find one
/// (`rocm model`), because pasted as printed it is a shell syntax error.
fn assert_ends_on_next_step(report: &str, command: &str) {
    let line = last_line(report);
    let start = format!("Next step: run `{command}`");
    assert!(
        line.starts_with(&start) && line.ends_with('.'),
        "the report does not end on the next step `{command}`:\n{report}"
    );
    if command.contains("<model>") {
        assert!(
            line.contains("`<model>` is a model name") && line.contains("`rocm model`"),
            "the closing line leaves `<model>` unexplained:\n{report}"
        );
    } else {
        assert_eq!(line, format!("{start}."), "{report}");
    }
}

#[then(expr = "the report ends by telling the user to run {string}")]
async fn assert_report_ends_with_next_step(world: &mut E2eWorld, command: String) {
    assert_ends_on_next_step(short_report(world), &command);
}

#[then(expr = "the full report ends by telling the user to run {string}")]
async fn assert_full_report_ends_with_next_step(world: &mut E2eWorld, command: String) {
    assert_ends_on_next_step(full_report(world), &command);
}

#[then("the report says what is missing from the driver, as the full report does")]
async fn assert_report_names_what_the_driver_lacks(world: &mut E2eWorld) {
    let detail = field_value(full_report(world), "driver_detail")
        .filter(|detail| *detail != "<unknown>")
        .expect("the full report gives no driver detail to compare with");
    let report = short_report(world);
    assert!(
        report.contains(detail),
        "the report does not say what is missing ({detail:?}):\n{report}"
    );
}

#[then("the report says the GPU is not supported by ROCm, as the full report does")]
async fn assert_report_says_gpu_unsupported_like_the_full_report(world: &mut E2eWorld) {
    let sentence = rocm_support_line(full_report(world))
        .expect("the full report states no support level to compare with");
    assert!(
        sentence.contains("not supported by ROCm"),
        "premise: the planted GPU is one ROCm does not support: {sentence}"
    );
    let report = short_report(world);
    assert!(
        report.contains(sentence),
        "the report does not make the full report's claim ({sentence:?}):\n{report}"
    );
}

#[then(
    "the full report opens with the lines the short report opens with and goes on to the details"
)]
async fn assert_full_report_extends_the_short_one(world: &mut E2eWorld) {
    let short = short_report(world);
    let full = full_report(world);
    let opening = short.lines().take(4).collect::<Vec<_>>().join("\n");
    assert!(
        full.starts_with(&opening),
        "the full report does not open with the short report's lines:\n{opening}\n---\n{full}"
    );
    for key in [
        "Details",
        "runtime_state:",
        "engine_inventory:",
        "driver_status:",
    ] {
        assert!(
            full.contains(key),
            "the full report is missing `{key}`:\n{full}"
        );
    }
}

/// The command the short report's footer names after `label` (`Full report:`
/// or `machine-readable:`), taken from the report rather than written here, so
/// a rewording that breaks it fails this check.
fn footer_command(report: &str, label: &str) -> Vec<String> {
    let line = report
        .lines()
        .find(|line| line.starts_with("Full report:"))
        .unwrap_or_else(|| panic!("the report says nowhere how to get the full one:\n{report}"));
    let after = line
        .split_once(label)
        .unwrap_or_else(|| panic!("the report's footer does not say `{label}`: {line}"))
        .1;
    let command = after.split('`').nth(1).unwrap_or_else(|| {
        panic!("the command after `{label}` is not set off in backticks: {line}")
    });
    command.split_whitespace().map(str::to_owned).collect()
}

fn full_report_command(report: &str) -> Vec<String> {
    footer_command(report, "Full report:")
}

fn machine_readable_command(report: &str) -> Vec<String> {
    footer_command(report, "machine-readable:")
}

#[then("the report names how to get the full report and the machine-readable one")]
async fn assert_report_names_the_other_forms(world: &mut E2eWorld) {
    let report = short_report(world);
    assert!(
        report.contains("`rocm examine --json`"),
        "the report does not name the machine-readable form:\n{report}"
    );
    assert_eq!(
        full_report_command(report),
        ["rocm", "examine", "--verbose"],
        "the report names a different command for the full report:\n{report}"
    );
}

#[then("asking for the full report the way the report says gives the full report")]
async fn assert_following_the_pointer_gives_the_full_report(world: &mut E2eWorld) {
    let command = full_report_command(short_report(world));
    assert_eq!(
        command.first().map(String::as_str),
        Some("rocm"),
        "{command:?}"
    );
    let args: Vec<&str> = command[1..].iter().map(String::as_str).collect();
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert_eq!(rc, 0, "`{}` failed:\n{stdout}\n{stderr}", command.join(" "));
    assert!(
        stdout.contains("Details") && stdout.contains("engine_inventory:"),
        "`{}` did not print the full report:\n{stdout}",
        command.join(" ")
    );
}

#[then(
    "asking for the machine-readable report the way the report says gives the machine-readable report"
)]
async fn assert_following_the_json_pointer_gives_json(world: &mut E2eWorld) {
    let command = machine_readable_command(short_report(world));
    assert_eq!(
        command.first().map(String::as_str),
        Some("rocm"),
        "{command:?}"
    );
    let args: Vec<&str> = command[1..].iter().map(String::as_str).collect();
    let (stdout, stderr, rc) = crate::run_rocm(world, &args);
    assert_eq!(rc, 0, "`{}` failed:\n{stdout}\n{stderr}", command.join(" "));
    let json: serde_json::Value = serde_json::from_str(&stdout).unwrap_or_else(|error| {
        panic!(
            "`{}` did not print JSON ({error}):\n{stdout}",
            command.join(" ")
        )
    });
    assert!(json.is_object(), "`{}` printed {json}", command.join(" "));
}

#[then("the command is refused and the refusal names both options")]
async fn assert_both_reports_at_once_is_refused(world: &mut E2eWorld) {
    assert_ne!(world.cli_rc, Some(0), "asking for both must not succeed");
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        stderr.contains("--verbose") && stderr.contains("--json"),
        "the refusal does not name both options:\n{stderr}"
    );
}

// `rocm examine --check` and the `readiness` object of `--json`.

/// A host with nothing to find: an empty planted root and an `lspci` that lists
/// no device, so the probes answer without describing the runner's real cards.
#[given("a machine with no AMD GPU")]
async fn machine_with_no_amd_gpu(world: &mut E2eWorld) {
    let host_root = world
        .isolated_root
        .as_ref()
        .expect("no isolated root")
        .path()
        .join("host-root");
    std::fs::create_dir_all(&host_root).expect("failed to create the planted host root");
    put_fake_executables_on_path(world, &[("lspci", "#!/bin/sh\nexit 0\n")]);
    world
        .command_env
        .push(("ROCM_CLI_TEST_HOST_ROOT", host_root.into_os_string()));
}

/// The runtime is registered under the family that covers the planted GPU
/// (`KFD_GFX1100_TARGET_VERSION`, which maps to `gfx110X-all`).
#[given(
    "a machine with a supported AMD GPU, a working driver and a ROCm runtime installed for that GPU"
)]
async fn supported_gpu_with_a_working_driver_and_a_runtime(world: &mut E2eWorld) {
    plant_supported_gpu_with_driver(world);
    super::runtime_lifecycle_steps::plant_runtime(
        world,
        "release-tarball-gfx110X-all",
        "gfx110X-all",
        "7.14.0",
    );
}

#[when("a script checks whether the machine is ready")]
async fn script_checks_readiness(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(world, &["examine", "--check"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[when("the user names a framework without asking for the machine-readable report")]
async fn user_names_a_framework_without_json(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm(world, &["examine", "--framework", "skip"]);
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

#[then("the command is refused and asking for the machine-readable report as well gives it")]
async fn assert_framework_without_json_is_refused(world: &mut E2eWorld) {
    // Exit 2 is the usage-error code of a refused combination of flags, so a
    // refusal is told apart from a run that failed.
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::USAGE),
        "naming a framework alone must be a usage error"
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        stderr.contains("--json"),
        "the refusal does not name the option to add:\n{stderr}"
    );
    let printed = world.cli_output.as_deref().unwrap_or_default();
    assert!(
        printed.trim().is_empty(),
        "a refused command prints no report:\n{printed}"
    );

    // The advice has to clear the refusal: the same command with `--json` added
    // gives the machine-readable report.
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["examine", "--framework", "skip", "--json"]);
    assert_eq!(
        rc, 0,
        "adding --json did not clear the refusal:\n{stdout}\n{stderr}"
    );
    let json = parse_examine_json(&stdout);
    assert!(json.is_object(), "printed {json}");
}

#[then("naming a framework together with the full report is refused too")]
async fn assert_framework_with_the_full_report_is_refused(world: &mut E2eWorld) {
    let (stdout, stderr, rc) =
        crate::run_rocm(world, &["examine", "--verbose", "--framework", "skip"]);
    assert_eq!(
        rc,
        rocm_core::exit_code::USAGE,
        "a framework with the full report must be a usage error:\n{stdout}\n{stderr}"
    );
    assert!(
        stderr.contains("--framework") && stderr.contains("--verbose"),
        "the refusal does not name both options:\n{stderr}"
    );
    assert!(
        stdout.trim().is_empty(),
        "a refused command prints no report:\n{stdout}"
    );
}

#[when("a script checks whether the machine is ready and reads the machine-readable report")]
async fn script_checks_readiness_from_json(world: &mut E2eWorld) {
    let (stdout, stderr, rc) = crate::run_rocm_with_scenario_env(
        world,
        &["examine", "--check", "--json", "--framework", "skip"],
    );
    world.cli_output = Some(stdout);
    world.cli_stderr = Some(stderr);
    world.cli_rc = Some(rc);
}

/// Exit code 3, and no `Error:` line: an examination that could not run exits 1
/// with one, which is the case a script must be able to tell this from.
#[then("the check reports the machine as not ready, distinctly from an error")]
async fn assert_check_reports_not_ready(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(rocm_core::exit_code::NOT_READY),
        "`examine --check` did not report a machine that is not ready with `exit_code::NOT_READY`:\n{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
    let stderr = world.cli_stderr.as_deref().unwrap_or_default();
    assert!(
        !stderr.contains("Error"),
        "the not-ready exit was reported as an error:\n{stderr}"
    );
}

#[then("the check succeeds")]
async fn assert_check_succeeds(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "`examine --check` did not succeed:\n{}\n{}",
        world.cli_output.as_deref().unwrap_or_default(),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
}

/// The `summary.readiness` object of the machine-readable report the last
/// command printed.
fn printed_readiness(world: &E2eWorld) -> serde_json::Value {
    let json: serde_json::Value =
        serde_json::from_str(short_report(world)).unwrap_or_else(|error| {
            panic!(
                "`examine --json` did not print JSON ({error}):\n{}",
                short_report(world)
            )
        });
    json.pointer("/summary/readiness")
        .cloned()
        .unwrap_or_else(|| panic!("`examine --json` has no summary.readiness:\n{json:#}"))
}

#[then("the machine-readable report is printed with a successful exit")]
async fn assert_json_report_exits_successfully(world: &mut E2eWorld) {
    assert_eq!(
        world.cli_rc,
        Some(0),
        "the machine-readable report failed:\n{}\n{}",
        short_report(world),
        world.cli_stderr.as_deref().unwrap_or_default()
    );
}

#[then("the machine-readable report says the machine is ready")]
async fn assert_json_says_ready(world: &mut E2eWorld) {
    let readiness = printed_readiness(world);
    assert_eq!(readiness["ready"], true, "{readiness:#}");
}

#[then("the machine-readable report says the machine is not ready")]
async fn assert_json_says_not_ready(world: &mut E2eWorld) {
    let readiness = printed_readiness(world);
    assert_eq!(readiness["ready"], false, "{readiness:#}");
}

#[then(expr = "the machine-readable report gives the reason {string}")]
async fn assert_json_gives_the_reason(world: &mut E2eWorld, state: String) {
    let readiness = printed_readiness(world);
    assert_eq!(readiness["state"], state.as_str(), "{readiness:#}");
}

#[then(expr = "the machine-readable report names {string} as the next step")]
async fn assert_json_names_the_next_step(world: &mut E2eWorld, command: String) {
    let readiness = printed_readiness(world);
    assert_eq!(readiness["next_step"], command.as_str(), "{readiness:#}");
}
