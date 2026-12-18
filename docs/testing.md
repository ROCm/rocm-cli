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
- [Property tests](testing/property-tests.md): case counts, carrying saved
  failure cases when a test moves, and reach counts.

Each page is held to 250 lines and 16,000 bytes by
[testing_guide_size.rs](../xtask/src/testing_guide_size.rs).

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
  script whose header says what it checks (the `scripts/*_test.py` files and
  `cargo xtask remote-ssh`), or a step in
  [manual-testing.md](manual-testing.md). Run the ones for the area you
  touched, and say in the PR text which could not run. An installed version
  or a startup message is not proof that inference works.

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
cargo xtask smoke --profile release   # builds and smokes only the binaries the gate runs
```

`--target-dir <dir>` builds into that directory and looks for the binaries
there; without it a configured `CARGO_TARGET_DIR` is honoured, and otherwise
`target`. Each smoked command must finish within three minutes. What the gate
checks is in the module comment of [smoke.rs](../xtask/src/smoke.rs).

Before pushing, `cargo xtask pre-push-check test --dry-run --base origin/main`
shows which crates the pre-push hook would test, without compiling anything.

## How CI chooses what to run

On a pull request CI narrows what it runs to what the change can reach, and
the code and config that do it state the details. Two mechanisms choose:

- **Which jobs run.** The `changes` job sorts the changed files into categories,
  defined once in
  [classify-changes/action.yml](../.github/actions/classify-changes/action.yml)
  and used by [ci.yml](../.github/workflows/ci.yml). A changed file that no
  category and no `inert` list there names turns every category on.
- **Which crates the Rust tests cover.** `cargo xtask affected` selects the
  changed crates, their dependents, and the crates whose tests read a changed
  file from outside their own crate. [affected.rs](../xtask/src/affected.rs) says
  when it falls back to the whole workspace, and
  [cross_crate_reads.rs](../xtask/src/cross_crate_reads.rs) lists the files whose
  readers it adds.

The pre-push hooks use the same crate selection and skip a step that already
passed on the same tree; [prepush.rs](../xtask/src/prepush.rs) says how. A green
hook is an early warning, not the gate.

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

A free function whose body spans five or more lines, copied into another file
or named like a `pub` function in `rocm-core` or `rocm-engine-protocol`, fails
`cargo xtask check-duplicate-helpers` unless
[duplicate-helpers.toml](../duplicate-helpers.toml) lists it with a reason.

These are the source-scan tests a change most often meets (`xtask/src/*_contract.rs`
holds more). Each file's module comment says what it sees and what it cannot:

| Rule | Test file | Run it alone |
| --- | --- | --- |
| A test that changes the environment takes a `*_TEST_LOCK` first ([details](testing/rust-tests.md#tests-that-touch-the-environment)) | [env_mutation_contract.rs](../xtask/src/env_mutation_contract.rs) | `cargo test -p xtask a_test_mutating_the_environment_serializes_itself` |
| No import cycles in the planner and subprocess modules | [module_import_contract.rs](../xtask/src/module_import_contract.rs) | `cargo test -p xtask module_import_contract` |
| A dash-TUI text field edits through `apply_char_key`; a new exception is a reviewed `ALLOWED` entry | [dash_text_edit_contract.rs](../xtask/src/dash_text_edit_contract.rs) | `cargo test -p xtask dash_text_edit_contract` |
| `rocm` and `rocmd` reach an engine only through `run_engine_stdio`; no second stdio client | [engine_stdio_client_contract.rs](../xtask/src/engine_stdio_client_contract.rs), tests in [stdio_client.rs](../crates/rocm-engine-protocol/src/stdio_client.rs) | `cargo test -p xtask engine_stdio_client_contract` |
| Every saved proptest case file belongs to a property test that reads it | [proptest_regressions_contract.rs](../xtask/src/proptest_regressions_contract.rs) | `cargo test -p xtask every_proptest_regression_file` |
| Every `rocm`/`rocmd` command the CLI and its docs advise parses | [advised_commands.rs](../apps/rocm/src/advised_commands.rs) | `cargo test -p rocm --bin rocm advised_commands` |
| Each page of this guide stays within its size | [testing_guide_size.rs](../xtask/src/testing_guide_size.rs) | `cargo test -p xtask testing_guide_size` |

When one of them fails, its failure message says what to change; the
advised-commands one, for example, wants the advice or the CLI fixed rather
than an exemption.

Line coverage has a committed floor per crate, checked by `cargo xtask coverage`;
the module comment of [coverage.rs](../xtask/src/coverage.rs) says what it
measures and how to run it.
