<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Testing

How to write, run and check a test for a change to this repository. How hooks
and CI gate a change is in [AGENTS.md](../AGENTS.md) section 8, and the checks
done by hand are in [manual-testing.md](manual-testing.md).

The guide is this page and the pages under [testing/](testing/):

- [Writing Rust tests](testing/rust-tests.md): `unwrap` and `expect`, tests
  that touch the environment, scratch directories, fake executables, known-gap
  reproducers.
- [Property tests](testing/property-tests.md): case counts, and carrying saved
  failure cases when a test moves.
- [CI test selection and the pre-push hooks](testing/ci-test-selection.md):
  which crates a pull request and a push test, pass stamps, coverage floors.

Each page is held to 250 lines and 16,000 bytes (about 4k tokens) by
`every_page_of_the_testing_guide_is_within_its_size_limit` in
[testing_guide_size.rs](../xtask/src/testing_guide_size.rs), which fails the
`test` job of a pull request that takes a page over.

## Where a test goes

- **Unit test**, in the `#[cfg(test)] mod tests` of the file it tests (or the
  file that module names with `#[path]`). Most behaviour is pinned here.
- **Property test**, with `proptest`, beside the code it drives, for a rule
  that must hold over many inputs (paths, settings, archives).
- **End-to-end scenario**, a Gherkin scenario in
  [tests/e2e-cucumber/features/](../tests/e2e-cucumber/features/) that drives
  the built `rocm` (and `rocmd`) binary, for behaviour a user of the CLI can
  observe. The [e2e README](../tests/e2e-cucumber/README.md) says how to write,
  name, tag and run one.
- **Contract test** in `xtask`, a source scan for a rule about the code itself
  (see [Checks that fail the build](#checks-that-fail-the-build)).
- **Live check** that needs a GPU, a real runtime or a second machine: a
  script under [scripts/](../scripts/) or [tests/](../tests/), whose header
  says what it checks and how to run it, or a step in
  [manual-testing.md](manual-testing.md).

## Where a feature's description lives

A feature's behaviour is stated once, by its scenarios and tests. This guide
does not describe individual features.

- What a scenario checks is its title and steps; do not restate them in prose.
- Why a scenario is shaped the way it is, a gap it leaves, which lane or host
  runs it, and how to run it alone go in a `#` comment block at the top of its
  `.feature` file, or directly above the scenario.
- The same for unit and property tests goes in a comment beside the tests: the
  test module's comment, or the doc comment of the test.
- What applies to the whole end-to-end harness (its environment variables,
  tags, lanes and verdict) goes in the [e2e README](../tests/e2e-cucumber/README.md).

A change to a feature updates the comments beside its scenarios and tests, not
this guide.

## Running tests

`cargo test` runs every test as a thread in **one process**, which is also what
the `windows-debug` CI job does, so a test that changes process-wide state
races its siblings: see
[Tests that touch the environment](testing/rust-tests.md#tests-that-touch-the-environment).

```bash
cargo test -p rocm --bin rocm <name filter>   # one crate's tests
cargo test --workspace --all-targets --exclude e2e-cucumber
cargo xtask e2e -- -n "<scenario name>"        # end-to-end, see the e2e README
```

`PROPTEST_CASES` raises the case count of a property run; see
[Property tests](testing/property-tests.md). A cargo name filter matches a
substring of the test's path, so after adding or renaming a test run the same
filter with `-- --list` to check it still selects what you meant. Tests of a
seam compiled only into the build `cargo xtask e2e` makes need its feature:
`cargo test -p rocm-core --lib --features e2e-test-hooks`.

Run the cross-platform smoke gate, the no-fallback acceptance surface, with:

```bash
cargo xtask smoke                     # builds first
cargo xtask smoke --skip-build        # the workspace is already built
cargo xtask smoke --profile release   # builds and smokes only the four binaries it runs
```

`--target-dir <dir>` builds into that directory and looks for the binaries
there; without it a configured `CARGO_TARGET_DIR` is honoured, and otherwise
`target`. Each smoked command must finish within three minutes. What the gate
checks is in the module comment of [smoke.rs](../xtask/src/smoke.rs).

Before pushing, `cargo xtask pre-push-check test --dry-run --base origin/main`
shows which crates the pre-push hook would test; see
[CI test selection and the pre-push hooks](testing/ci-test-selection.md).

A green unit or fixture run does not clear a flaky row of a real serving
scenario in `tests/e2e-cucumber/expectations.toml`: removing the row needs the
real scenario passing on suitable hardware. Say in the PR text which GPU checks
could not run, and do not take an installed version or a startup message as
proof that inference works.

## Checks that fail the build

Production code must not call `unwrap` or `expect`; clippy enforces it, and
[Writing Rust tests](testing/rust-tests.md#unwrap-and-expect) says what to
write instead and how test-only code opts out.

No source file may exceed 1,500 production lines, which leave out test-gated
items and test-only files, so the tests a fix needs never count against a file.
`cargo xtask check-module-size` names each file over the limit; there is no
flag, baseline or exemption, and the split rule is in
[architecture.md](architecture.md). Comments outside test-gated items count.

Every production source file, and every `.rs` file of `xtask` and the
end-to-end harness, needs an entry in [architecture.md](architecture.md):
`cargo xtask check-architecture-doc`. The `lychee` link check is the other
direction: it confirms that the links already in a doc resolve.

The tests below scan the tree for a rule about the code. Each file's module
comment says what it sees and what it cannot:

| Rule | Test file | Run it alone |
| --- | --- | --- |
| A test that changes the environment takes a `*_TEST_LOCK` first ([details](testing/rust-tests.md#tests-that-touch-the-environment)) | [env_mutation_contract.rs](../xtask/src/env_mutation_contract.rs) | `cargo test -p xtask a_test_mutating_the_environment_serializes_itself` |
| The freeform planner and its leaf modules never import `chat` | [chat_import_contract.rs](../xtask/src/chat_import_contract.rs) | `cargo test -p xtask chat_import_contract` |
| A dash-TUI text field edits through `apply_char_key`; a new exception is a reviewed `ALLOWED` entry | [dash_text_edit_contract.rs](../xtask/src/dash_text_edit_contract.rs) | `cargo test -p xtask dash_text_edit_contract` |
| `rocm` and `rocmd` reach an engine only through `run_engine_stdio`; no second stdio client | [engine_stdio_client_contract.rs](../xtask/src/engine_stdio_client_contract.rs), tests in [stdio_client.rs](../crates/rocm-engine-protocol/src/stdio_client.rs) | `cargo test -p xtask engine_stdio_client_contract` |
| Every saved proptest case file belongs to a property test that reads it | [proptest_regressions_contract.rs](../xtask/src/proptest_regressions_contract.rs) | `cargo test -p xtask every_proptest_regression_file` |
| Every `rocm`/`rocmd` command the CLI and its docs advise parses | [advised_commands.rs](../apps/rocm/src/advised_commands.rs) | `cargo test -p rocm --bin rocm advised_commands` |
| Each page of this guide stays within its size | [testing_guide_size.rs](../xtask/src/testing_guide_size.rs) | `cargo test -p xtask testing_guide_size` |

When the advised-commands test fails, fix the advice or the CLI; add text to
`NOT_INVOCATIONS` only when it starts with `rocm` but is not advice to run
anything. To list every command it found:

```bash
cargo test -p rocm --bin rocm advised_commands::dump_advised_invocations -- --ignored --nocapture
```

A property that counts how many generated cases reached the input it is about
prints a `reach:` line (`--nocapture` shows it) and fails when the count is
zero, so a generator that stops producing that input fails the run.

Line coverage has a committed floor per crate; see
[Coverage floors](testing/ci-test-selection.md#coverage-floors).

## Sections that moved

This page used to describe each feature's tests. Each old section is below,
with where its text went; most of it restated the scenarios, which now carry it.

- <a id="local-verification"></a><a id="source-file-size"></a><a id="module-map-check"></a>Local Verification, Source file size, Module map check: [Checks that fail the build](#checks-that-fail-the-build)
- <a id="tests-that-touch-the-environment"></a><a id="test-scratch-directories"></a><a id="tests-that-run-a-fake-executable"></a><a id="known-gap-reproducers"></a>Environment, scratch directories, fake executables, known gaps: [testing/rust-tests.md](testing/rust-tests.md)
- <a id="property-tests"></a><a id="property-tests-for-persisted-settings"></a>Property tests: [testing/property-tests.md](testing/property-tests.md)
- <a id="the-freeform-planner-never-imports-chat"></a><a id="dash-tui-text-fields-go-through-apply_char_key"></a><a id="the-engine-stdio-client"></a><a id="advised-commands-must-parse"></a>The contract tests: the table above, and each test file's module comment
- <a id="concurrent-settings-changes"></a>Concurrent settings changes: the lock tests in [config.rs](../crates/rocm-core/src/config.rs) and `config-12` in [config.feature](../tests/e2e-cucumber/features/config.feature)
- <a id="coverage-floors"></a><a id="ci-test-selection"></a><a id="pre-push-hook-scope"></a><a id="pass-stamps"></a>Coverage floors, CI test selection, pre-push hooks: [testing/ci-test-selection.md](testing/ci-test-selection.md)
- <a id="e2e-runs-that-test-nothing-fail"></a>E2E runs that test nothing fail: "Lane verdict" in the [e2e README](../tests/e2e-cucumber/README.md#lane-verdict)
- <a id="remote-control-channel-checks"></a>Remote control-channel checks: the headers of [tests/remote-ssh/](../tests/remote-ssh/) and [remote.feature](../tests/e2e-cucumber/features/remote.feature)
- <a id="lemonade-serving-and-dashboard-regressions"></a><a id="serve-oom-guidance"></a><a id="the-oom-fault-injection-capability"></a><a id="the-serve-reuse-exemption-from-the-no-gpu-refusal"></a><a id="managed-engine-crash-vs-stop-rocmai-541"></a>Serving, OOM, reuse exemption, crash vs. stop: [model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature) and the [e2e README](../tests/e2e-cucumber/README.md#tags-and-per-scenario-expectations)'s tags
- <a id="serve-smoke-test-failure"></a>Serve Smoke Test Failure: the comment above the `serve_smoke_test` tests in [providers.rs](../apps/rocm/src/providers.rs), and `serve-60`
- <a id="therock-sdk-install-test"></a><a id="windows-tool-notes"></a>TheRock SDK Install Test, Windows Tool Notes: [therock_sdk_install_test.py](../scripts/therock_sdk_install_test.py)
- <a id="gpu-targets-with-no-rocm-build"></a><a id="which-mutants-each-test-actually-kills"></a>GPU targets with no ROCm build: the tests in [gfx_target.rs](../crates/rocm-core/src/gfx_target.rs)
- <a id="comfyui-therock-gpu-acceptance"></a>ComfyUI TheRock GPU Acceptance: [comfyui_therock_gpu_test.py](../scripts/comfyui_therock_gpu_test.py)
- <a id="comfyui-reinstall"></a>ComfyUI Reinstall: [comfyui.feature](../tests/e2e-cucumber/features/comfyui.feature)
- <a id="lemonade-managed-serve-failure-evidence"></a>Lemonade managed-serve failure evidence: [lemonade_diagnostics.rs](../tests/e2e-cucumber/src/lemonade_diagnostics.rs)
- <a id="runtime-selection-and-activation"></a>Runtime Selection And Activation: [runtime_lifecycle.feature](../tests/e2e-cucumber/features/runtime_lifecycle.feature)
- <a id="vllm-tensorizer-check"></a>vLLM Tensorizer Check: [vllm_tensorizer.feature](../tests/e2e-cucumber/features/vllm_tensorizer.feature)
- <a id="lemonade-installs-on-disk"></a>Lemonade Installs On Disk: [lemonade_installs.feature](../tests/e2e-cucumber/features/lemonade_installs.feature)
- <a id="uninstall-and-download-removal"></a><a id="removing-old-installs"></a>Uninstall, old installs: [uninstall.feature](../tests/e2e-cucumber/features/uninstall.feature), [deletion_properties.rs](../apps/rocm/src/deletion_properties.rs), [storage_properties.rs](../apps/rocm/src/storage_properties.rs)
- <a id="provider-assisted-planning"></a>Provider-Assisted Planning: the feature files it covered ([chat.feature](../tests/e2e-cucumber/features/chat.feature) and others) and section 10 of [manual-testing.md](manual-testing.md)
- <a id="packaging"></a><a id="install-lifecycle-opt-in-lifecycle-e2e"></a>Packaging, Install lifecycle: [install_lifecycle.feature](../tests/e2e-cucumber/features/install_lifecycle.feature) and the e2e README's "Running tests"
- <a id="the-reported-backend-device-and-support-level"></a>Reported backend device: [examine.feature](../tests/e2e-cucumber/features/examine.feature), [model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)
- <a id="two-dashboards-share-one-telemetry-daemon"></a>Two Dashboards Share One Telemetry Daemon: the tests in [server.rs](../crates/rocm-dash-daemon/src/server.rs)
- <a id="dashboard-letter-shortcuts-with-caps-lock"></a><a id="the-serve-wizard-offers-only-what-this-host-can-serve"></a><a id="dashboard-chat-request-timeout"></a>Dashboard shortcuts, serve wizard, chat timeout: [dash.feature](../tests/e2e-cucumber/features/dash.feature)
- <a id="diagnose-vllm-gpu-memory-fault"></a><a id="diagnose-engine-provenance"></a><a id="windows-runtime-preflight"></a><a id="symptom-from-a-file-or-standard-input"></a><a id="model-fit-preflight"></a><a id="fix-catalog-exit-codes"></a>Diagnose, preflights, symptom input, model fit, fix exit codes: [diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature)
- <a id="wsl-preflight"></a><a id="bare-metal-driver-install"></a>WSL preflight, driver install: [wsl.md](wsl.md) and [driver_install.feature](../tests/e2e-cucumber/features/driver_install.feature)
- <a id="etcos-release"></a><a id="amd-smi-kfd-pre-flight"></a>/etc/os-release, amd-smi KFD pre-flight: [examine.feature](../tests/e2e-cucumber/features/examine.feature), [os_release.rs](../crates/rocm-core/src/os_release.rs) and [amd_smi.rs](../crates/rocm-core/src/amd_smi.rs)
- <a id="doctor-report-preflight"></a><a id="counting-received-reports"></a>Doctor report, counting received reports: section 4a of [manual-testing.md](manual-testing.md) and [report_rollup.rs](../xtask/src/report_rollup.rs)
- <a id="doctor-skill-eval-replays"></a>Doctor Skill Eval Replays: [skill-quality.md](skill-quality.md#eval-replays)
- <a id="offline-vllm-companion-recovery"></a>Offline vLLM Companion Recovery: [vllm_companion.feature](../tests/e2e-cucumber/features/vllm_companion.feature)
- <a id="values-the-dashboard-copies-from-the-cli"></a><a id="the-interactive-chat-notes-a-dropped---provider"></a>Dashboard copies of CLI values, a dropped `--provider`: [architecture.md](architecture.md) "Shared sources and contracts", `chat-32` in [chat.feature](../tests/e2e-cucumber/features/chat.feature)
