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

An explicit count in a module overrides `PROPTEST_CASES`, so such a module reads the
variable back itself and only ever raises its count: see the module doc of
[proptest_cases.rs](../../crates/rocm-core/tests/common/proptest_cases.rs). The
uninstall properties read `ROCM_DELETION_PROP_CASES` instead (`case_count` in
[deletion_properties.rs](../../apps/rocm/src/deletion_properties.rs)).

## Saved failure cases

When a property fails, proptest saves the shrunk case as a `cc <hash> # shrinks
to ...` line in a file named after the source file the `proptest!` block is
written in, and replays it before any new case on every later run: a block in
`<crate>/src/<path>.rs` uses `<crate>/proptest-regressions/<path>.txt`. Moving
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

`every_proptest_regression_file_belongs_to_a_property_test_that_reads_it` in `xtask`
fails the build on a regression file whose source file is missing or holds no
`proptest!` block; the module doc of
[proptest_regressions_contract.rs](../../xtask/src/proptest_regressions_contract.rs)
says what it checks and what it does not. It cannot see a split that `git mv`d the
regression file away from tests that still need it: no file is orphaned then, one is
just missing, so read the diff of a split for it. Run it on its own with:

```bash
cargo test -p xtask every_proptest_regression_file_belongs_to_a_property_test_that_reads_it
```

To prove a moved seed is read,
append a deliberately unparsable line to it, run the test with `--nocapture`
(`cargo test -p <crate> <test name> -- --nocapture`), look for proptest's
`unparsable line, ignoring` warning naming that path, and remove the line.

## Reach

A property that counts how many generated cases reached the input it is about prints
a line labelled `reach` (shown with `--nocapture`) and fails below a floor of its own,
so a generator that stops producing that input fails the run.
