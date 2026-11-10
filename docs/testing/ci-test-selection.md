<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# CI test selection and the pre-push hooks

Which tests a pull request and a push run, and the coverage gate. Part of the [testing guide](../testing.md); [AGENTS.md](../../AGENTS.md) section 8 says how hooks and CI gate a change.

## CI test selection

On pull requests, CI does not test the whole workspace. The `test` job runs
`cargo nextest run` over only the crates a change can reach — the changed crates,
the crates whose tests read a changed file from outside their own directory, plus
their transitive dependents, derived from the workspace dependency graph by:

```bash
cargo xtask affected --base origin/main
```

which prints the cargo package flags to test (`--workspace`, or `-p <crate> …`,
or nothing when no crate is affected). It falls back to `--workspace` for any
change that can't be confined to specific crates (the lockfile, the toolchain
file, the workspace root manifest, `clippy.toml`, CI config, or a doc an xtask test reads —
`MANIFEST.md`, `CONTRIBUTING.md`, `tests/e2e-cucumber/README.md`,
`docs/runtime-dependencies.md`, `docs/testing/runtime-locks.md`,
`docs/engine-plugins.md` and `engines/vllm/src/discover_builds.rs`). A
changed file under a `proptest-regressions`
directory adds `xtask`, which holds the proptest seed guard and which no other
crate depends on. The selection is then widened by the files tests read from outside their crate
(`CROSS_CRATE_READS`, described under [Pre-push hook scope](#pre-push-hook-scope)):
any Rust file adds `xtask`, `docs/` and `skills/` add `rocm` and `xtask`, and `README.md` adds
`rocm`, `rocm-core` and `xtask`, so a pull request that edits only a doc still runs the tests
that read it. On `main` and in the merge queue the full workspace always runs.

Before any of that, the `changes` job decides which jobs run at all. It sorts
the changed files into path categories (`rust`, `heavy`, `lint`, `tpn`, `docs`,
`skills`, and `serve` for the GPU lanes) defined once in the
[classify-changes](../../.github/actions/classify-changes/action.yml) action, which
both [ci.yml](../../.github/workflows/ci.yml) and
[e2e-selfhosted.yml](../../.github/workflows/e2e-selfhosted.yml) use. A job gated on
a category skips when the pull request touches nothing in it. A changed file that
no category names, and that is not in the action's `inert` list (files no gated
job reads, such as `CODE_OF_CONDUCT.md` or the issue templates), turns every
category on and prints a notice naming the file, so a new kind of file runs the
full suite until someone adds it to the categories whose jobs read it. Off pull
requests every category is on. `affected` is a CI optimization
that also narrows the local pre-push hooks (next section).

## Pre-push hook scope

The pre-push hooks `cargo-clippy`, `cargo-clippy-e2e` and `cargo-test` in
[.pre-commit-config.yaml](../../.pre-commit-config.yaml) run through `cargo xtask pre-push-check`
([prepush.rs](../../xtask/src/prepush.rs)), which applies the same selection to the range being
pushed (`PRE_COMMIT_FROM_REF..PRE_COMMIT_TO_REF`, the commits the remote does not have yet;
`origin/main...HEAD` when run by hand). Each step prints the scope it chose:

- `clippy` runs `cargo clippy -p <crate> … --all-targets -- -D warnings` for the affected crates,
  or `--workspace` when the selection is the whole workspace.
- `clippy-e2e` lints the e2e harness target only when `e2e-cucumber` is among the affected crates.
- `test` runs `cargo test -p <crate> … --all-targets` for the affected crates, never including
  `e2e-cucumber` (its scenarios run through `cargo xtask e2e`), or
  `--workspace --all-targets --exclude e2e-cucumber` for the whole workspace.

The directory-based selection cannot see a crate's tests reading a file from outside the crate,
so the selection is widened, in the hook and in CI's `test` job alike: any Rust file also selects
`xtask` (its contract tests scan every source file), `docs/` and `skills/` also select `rocm` and `xtask` (the
advised-commands test reads them and `rocm` compiles in the assistant skill), `README.md` also selects those two
and `rocm-core` (which holds the quantization cap the README prints), `skills/rocm-doctor/` also selects
`e2e-cucumber` (its `skill_reference` test parses the skill's catalog table; CI runs that test in the `test`
job's `cargo nextest` over the selection and in the `windows-debug` job's `cargo test --workspace --all-targets`,
whose steps run when the `heavy` category matches, as every `skills/` change does, while the hook's `test` step
never tests `e2e-cucumber`, so in the hook this entry only adds the two clippy steps),
`apps/rocm/Cargo.toml` also selects `xtask` (its `e2e-test-hooks` contract reads `rocm`'s feature
list), the e2e PowerShell fixture also selects `rocm-core` (its tests `include_str!` it), and the e2e
Lemonade install steps and serving steps also select `rocm-engine-lemonade` (its
`alignment_record` tests `include_str!` them to check that the record's file name and the reinstall
command they hard-code still match the engine's, and its `backend_install` tests check the names of
the scripted-install seam against the same steps), `apps/rocm/src/serve_cmd.rs` also selects
`rocm-engine-lemonade` (its `backend_install` test checks that the variable name the serve waiver
spells still matches the engine's scripted-install seam). The table is `CROSS_CRATE_READS` in
[cross_crate_reads.rs](../../xtask/src/cross_crate_reads.rs), and a unit test scans the workspace for
`include_str!`, `include_bytes!`, manifest-relative reads and `repo_root().join("...")` calls in
code (not in comments or string literals) that leave their crate and fails unless each one is
covered both by the table and by the `rust` category of the `changes` job (so the job that runs
the reader is not skipped), and fails on a path Windows resolves differently (a component ending
in `.` or a space), so a new cross-crate read cannot be added without a decision. A second test
holds every table entry to that `rust` category.
The scan has limits. A path held in a const (`.github/scripts/gpu-preflight.sh`, read through `SHARED_PREFLIGHT`) is not
seen at all; for scripts under `scripts/` and `.github/scripts/`, `scripts_xtask_tests_read_are_in_the_rust_filter`
(xtask) checks every script an xtask source names against the `rust` category (the cross-crate scan also holds the
`.github/scripts/**` glob, through the literal reads of `settle-e2e-lanes.sh`); any other such file's `rust` glob is
pinned only by a per-glob sample test, which checks the glob is there, not that a test reads the file. A read whose path
is written out (an `include_str!` literal, a `CARGO_MANIFEST_DIR` chain ending in literal `.join("...")` segments, or
`repo_root().join("...")` with a literal path) is checked file by file, but a test that derives the repo root in one
place and joins the rest elsewhere is only recorded as reading through the root, not which files it reads, so it needs
its `CROSS_CRATE_READS` entry added by hand.

A step that has nothing to check says so and exits successfully. A step whose affected crates
cannot be determined (the pushed range's base is not available locally, the range lists no
changed files at all, or `cargo metadata` fails) runs over the whole workspace and prints why, so
narrowing never replaces a check with silence. An empty list counts as undeterminable because the
hook only fires for a push that contains a Rust file (or, for the two clippy hooks, `clippy.toml`),
so an empty list means the range is wrong. Pushes that change neither still skip the cargo hooks
through their file filters, as before, including a lockfile-only push.

The hook is an early warning, and CI is not narrowed everywhere. On pull requests the `clippy`
job lints the whole workspace and the `test` job (`Test (affected crates)`) runs only the crates
`cargo xtask affected` selects. The whole workspace's tests run in the `windows-debug` job when
the `changes` job's `heavy` category matches (any Rust file does, as do `skills/`, scripts and
workflow files, but a change only to prose docs such as `README.md` or `docs/*.md`, outside
`docs/keys/`, does not), and in the merge queue
and on `main`, where the Linux `test` job is forced to `--workspace`.

Known limits, unchanged by the narrowing: the steps check the working tree rather than the pushed
commit; under prek 0.4.5 a push of several refs, a tag or a deletion runs no hooks; and `-p`
builds can resolve Cargo features differently from `--workspace` ones.

## The `e2e-test-hooks` steps

The hooks and the `test` job's `cargo nextest run` build with the `e2e-test-hooks`
feature off, so they never compile a hook seam's feature-on side or the tests
behind it. The `clippy` job lints both sides, and the Windows clippy steps only
the feature-off one:

```bash
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked --workspace --all-targets --features rocm/e2e-test-hooks -- -D warnings
```

Two `test` job steps run a crate's whole suite with the feature on, each when the
crate is in the selection or the selection is the whole workspace:

```bash
cargo nextest run --locked -p rocm-core --lib --features e2e-test-hooks
cargo nextest run --locked -p rocm --features rocm/e2e-test-hooks
```

They do not build the tests gated on the feature being off, such as
`a_build_without_the_hook_ignores_the_variable` in
[hardware_root.rs](../../crates/rocm-core/src/hardware_root.rs); the feature-off
runs above do. When a change touches code or tests behind the feature, run these
commands by hand.

`ci_lints_and_tests_every_crate_with_e2e_test_hooks_gated_tests` in
[workflow_contract.rs](../../xtask/src/workflow_contract.rs) fails while a crate
whose library, binary, proc-macro or build-script module tree has test code the
feature changes has no such step with its exact `run:` and `if:` and no
`continue-on-error`, while the `clippy` job lacks either command above, or while
a crate with code behind the feature is missing from `rocm`'s `e2e-test-hooks`
feature list. It does not read a crate's `tests/` directory. A pull request's
`test` job runs it whenever a Rust file or `apps/rocm/Cargo.toml` changes;
run it alone with
`cargo test -p xtask ci_lints_and_tests_every_crate_with_e2e_test_hooks_gated_tests`.

## Pass stamps

A step that already passed on this exact content is skipped. After a step passes (its cargo
command exits 0 and, for `test`, the tests left nothing in their work dir),
[prepush_stamp.rs](../../xtask/src/prepush_stamp.rs) records a stamp, and the next run of the same step
looks for it first. The stamp stands for:

- the step and its exact cargo arguments, so a pass recorded for `-p xtask` never lets a later run
  over `--workspace` skip (the selection is part of the key, not a separate check);
- the git *tree* hash of `HEAD`, not the commit hash, so an amend that only rewords the message, or
  the same content pushed to a second remote, still hits;
- the compiler and cargo identity (`rustc -vV`, `cargo -vV`) and a digest of the `CARGO_*` and
  `RUST*` environment (never the values), minus a short list of per-run variables such as
  `CARGO_TARGET_DIR` and `CARGO_TERM_COLOR`. The environment is read as raw bytes, so a variable
  whose value is not valid Unicode never stops the hook: an unrelated one is ignored and a
  relevant one is hashed as the bytes it is.

The working tree has to be clean for a stamp to be used or written, because cargo checks the working
tree, not the pushed commit: with uncommitted changes the step runs and says why, and an untracked
file counts because it can hide a missing `git add`. The tree is probed again after the step, and
nothing is recorded if cargo changed it (a rewritten `Cargo.lock`, for example). A pass is only
written after cargo succeeded, per step, so a failed `test` does not erase the `clippy` pass that
the retry then skips.

Stamps live in `rocm-cli-prepush-passes` under the git common directory, so every worktree of a
clone shares them, nothing lands in the work tree and `cargo clean` does not erase them. Each write
drops stamps older than seven days and keeps at most 64. A write goes through a scratch file and a
rename, and removes the scratch file itself when the rename fails; a process killed mid-write
leaves its scratch file behind until a later write prunes it, once it is more than an hour old (a
younger one may belong to a concurrent writer). Any error locating, reading or verifying a
stamp means the step runs (git is run for an explicit directory with `GIT_DIR` and the other
repository-selecting variables removed, which git and prek export to a hook run from a linked
worktree); a stamp that does not match its key exactly, is dated in the future or is
unreadable is ignored (the step names it); a failed write is reported and never fails the hook.

The skip message says what a stamp does not cover: user-level cargo configuration, installed
tools, files git ignores (the one thing a clean `git status` cannot see) and flaky tests. Force
a run with `--rerun` or `ROCM_PRE_PUSH_RERUN=1` (the hook has no flags, so use the variable
there), or delete the directory the message names. `SKIP=<hook id>` still skips a hook outright,
and `verify-commits` is a separate hook that checks commit signatures on every push. A skip
proves that this tree passed these checks earlier, not that they ran during this push; for a
fresh run before relying on the result, use `--rerun`. A rerun replaces the recorded pass: it
drops this step's earlier pass before running, so if the rerun fails the next ordinary run runs
the step instead of skipping on the pass it was meant to double-check, and a successful rerun
records a fresh one. Other steps' and other selections' passes are left alone, and `--dry-run`
never touches a stamp.

Preview what a push would check without compiling (a dry run also says when a real run would skip):

```bash
cargo xtask pre-push-check test --dry-run --base origin/main
```

`--base` replaces the range's base; `clippy` and `clippy-e2e` take the same flags. The selection
logic and the stamps are unit-tested in [prepush.rs](../../xtask/src/prepush.rs) and
[prepush_stamp.rs](../../xtask/src/prepush_stamp.rs); as dev tooling, with no change to
what the `rocm` binary does, it has no Gherkin scenario.

## Coverage floors

Every workspace crate (except the `e2e-cucumber` harness) has a committed line-coverage
floor in `coverage-floors.toml`. CI fails when a crate drops more than a small tolerance
below its floor, so deleting a test is a check failure rather than a silent loss.

Check the floors locally. This needs both the instrumentation tooling and the LLVM
tools the toolchain ships separately — CI installs the same two:

```bash
cargo install cargo-llvm-cov
rustup component add llvm-tools-preview
cargo xtask coverage
```

After adding tests, ratchet the floors up to the new measurement:

```bash
cargo xtask coverage --bless
```

`--bless` rewrites `coverage-floors.toml`; commit the result. Lowering a floor is
allowed but deliberate — it shows up as a diff a reviewer has to approve, so say in the
commit why coverage legitimately dropped (a crate shrank, tests moved elsewhere) rather
than re-blessing to make a red check go away.

Adding a workspace crate fails the check until that crate has a floor, so a new crate
cannot land outside the gate. A crate that no test binary compiles at all never shows up
in the coverage report; both the check and `--bless` fail on it by name, and the way out
is tests or an entry in `EXCLUDED` in `xtask/src/coverage.rs` with the reason — there is
no measurement to bless a floor from.

These are `cargo llvm-cov` line percentages, which count `#[cfg(test)]` modules as
covered source. That inflates the numbers and damps the gate — see the module comment in
`xtask/src/coverage.rs` for what the measurement is and is not good for.
