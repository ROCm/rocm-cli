<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Property tests

Part of the [testing guide](../testing.md).

## Case counts

`proptest` properties run with the rest of `cargo test`. One on proptest's
default config runs 256 cases, and `PROPTEST_CASES` changes that for a deeper
local run:

```bash
PROPTEST_CASES=10000 cargo test -p rocm --bin rocm proptests
```

An explicit case count overrides `PROPTEST_CASES`, so a module that sets one
reads the variable back itself: through the `proptest_cases` helper in
[tests/common/proptest_cases.rs](../../crates/rocm-core/tests/common/proptest_cases.rs),
which [rocm's](../../apps/rocm/src/test_support.rs) and
[rocm-core's](../../crates/rocm-core/src/test_support.rs) test support, the
`rocm-core` and `rocm-engine-protocol` integration tests and the Lemonade
engine's unit tests all include by `#[path]`; and through `run_property` in
[archive_props.rs](../../crates/rocm-core/src/archive_props.rs), which keeps its
own copy because three crates include it by `#[path]`. All of
them only ever raise the module's count: a `PROPTEST_CASES` below it is
ignored, because some of these properties catch their target defect in a small
share of cases and would pass with it present on a short run. The uninstall properties read their own
knob instead, `ROCM_DELETION_PROP_CASES` (see `case_count` in
[deletion_properties.rs](../../apps/rocm/src/deletion_properties.rs)); it follows the same rule.

## Saved failure cases

When a property fails, proptest saves the shrunk case as a `cc <hash> # shrinks
to ...` line in a file named after the source file the `proptest!` block is
written in, and replays it before any new case on every later run: a block in
`<crate>/src/<path>.rs` uses `<crate>/proptest-regressions/<path>.txt`, where
`src/` is the nearest ancestor directory holding a `main.rs` or `lib.rs` (it is
`src/` for every crate in this tree). Moving
the test to another file therefore leaves its saved cases behind, and proptest
does not warn: they just stop being replayed. **Carry the saved cases to the
test's new file in the same commit**; what that takes depends on how much moved:

- When every property test of the source file moves, and the new file has no
  regression file yet, `git mv` the regression file to the name the new file
  needs.
- When only some of them move (a split), the tests left behind still read the
  old regression file, and proptest does not record which test a saved case
  belongs to: all the `proptest!` blocks of a file share one. Keep the old file
  where it is and copy the `cc` lines to the new file's regression file. If that
  file already exists, append to it so its own cases stay; do not overwrite it
  and do not `git mv` onto it. A case copied to a test it did not come from is
  only one more input for that test to run.

This is enforced in part by a test, not by an `xtask` subcommand:
`every_proptest_regression_file_belongs_to_a_property_test_that_reads_it` in
`xtask` walks the tree and **fails the build** on a file under any
`proptest-regressions/` directory whose `<crate>/src/<path>.rs` (`src/` being the
directory with `main.rs` or `lib.rs`) is missing or
holds no `proptest!` block in code (a mention in a comment or a string literal
does not count; whitespace or a comment between `proptest` and the `!`, as in
`proptest ! { .. }`, still does), naming the file and the source file it expected. It cannot see
the opposite mistake, a split that `git mv`d the regression file away from tests
that still need it: no file is orphaned then, one is just missing, so read the
diff of a split for it. Two more things it does not check: a crate with a
`src/bin/<x>/main.rs` that has a property test would be reported as an orphan by
mistake, because proptest then keeps its seeds in `src/bin/proptest-regressions/`
(nothing in this tree has one); and a property test under a crate's `tests/`
directory is invisible to it, since proptest cannot find a `main.rs` or `lib.rs`
above such a file and writes the seed next to the test file instead. Run the
check on its own with:

```bash
cargo test -p xtask every_proptest_regression_file_belongs_to_a_property_test_that_reads_it
```

The pull-request affected-crates selection (see [CI test selection](ci-test-selection.md#ci-test-selection))
adds `xtask` when a changed file is under a `proptest-regressions` directory, and
for any changed Rust file (the `*.rs` entry of `CROSS_CRATE_READS`, see
[Pre-push hook scope](ci-test-selection.md#pre-push-hook-scope)), so a property test moved inside
`apps/rocm` alone still runs this check on the pull request, whether or not its
seed moved with it. The same `*.rs` entry runs the other source-scan contracts
in `xtask` for any Rust change; a change confined to non-Rust files of a crate
that `xtask` does not depend on meets them in the Linux `coverage` job, which
runs every crate's tests but `e2e-cucumber`'s whenever the `changes` job's
`rust` category matches (as any file inside a crate does), and in the merge
queue, which runs the whole workspace. To prove a moved seed is read,
append a deliberately unparsable line to it, run the test with `--nocapture`
(`cargo test -p <crate> <test name> -- --nocapture`), look for proptest's
`unparsable line, ignoring` warning naming that path, and remove the line.
The check does not tell a seed that still reproduces from one that no longer
does; it only confirms that something reads the file.

## Reach

Some properties count how many generated cases reached the input they are
about (an unreadable `config.json`, a non-finite tick, non-ASCII text), print
that count on a line whose label contains `reach`, which `--nocapture` shows,
and fail when it is zero or below a floor of their own, so a generator that
stops producing that input fails the run instead of passing without testing
anything.
