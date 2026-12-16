<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Writing Rust tests

Rules for unit and integration tests in this workspace, part of the [testing guide](../testing.md).

## `unwrap` and `expect`

Production code must not call `unwrap` or `expect`: the workspace
[Cargo.toml](../../Cargo.toml) enables clippy's `unwrap_used` and `expect_used`, and
[clippy.toml](../../clippy.toml) allows both in tests, where a failure should panic.
Where production code relies on an invariant, the form depends on what the invariant
is about:

- Data compiled into the binary, such as the embedded model catalog or a literal regex
  pattern, and a value whose type cannot fail, such as serializing a report whose fields
  all serialize, keep their `expect` where there is no error path to return through.
  Mark it `#[expect(clippy::expect_used, reason = "...")]`, with a reason that names the
  test exercising the call on every run. Inside a function that already returns a
  `Result`, such a call should take `?` instead. Use `expect` rather than `allow`, so clippy
  flags the attribute once the call is gone, and do not hide the panic behind
  `unwrap_or_else(|| panic!(..))`.
- A control-flow invariant (a branch an earlier check rules out, a pipe that was
  requested, a lock another thread may have poisoned) returns an error with `?` or takes
  a fallback, so a later edit that breaks the invariant degrades instead of crashing.

Clippy only treats an item as test code when it carries the literal `#[cfg(test)]` (or
`#[test]`). Under a compound gate such as `#[cfg(all(test, unix))]`, a `#[test]` fn is
still exempt, but a helper outside one is linted as production; where such a helper
unwraps, split the gate into two attributes, `#[cfg(test)]` and then `#[cfg(unix)]`.
Integration-test, example and build-script crates opt out with a crate-level
`#![allow(..., reason = "...")]`. Test-support code that clippy cannot see as test code,
such as a module compiled under `#[cfg(any(test, feature = "test-support"))]` or a file
gated by an inner `#![cfg(all(test, unix))]`, carries the same `allow` on that module or
item where it unwraps. It is `allow` rather than `expect` because that code is expected
to keep unwrapping, at the cost that clippy will not report the attribute if it ever
stops.

## Tests that touch the environment

`std::env::set_var` / `remove_var` change state shared by every thread in the
process. Under a threaded harness two tests touching the same key race, and one
reads the other's value and fails an assertion unrelated to what it tests. This
is enforced by a test, not by an `xtask` subcommand:
`a_test_mutating_the_environment_serializes_itself` in `xtask` scans the whole
tree and **fails the build** on an unguarded mutation inside a `#[test]` or
`#[tokio::test]`. Run it on its own with:

```bash
cargo test -p xtask a_test_mutating_the_environment_serializes_itself
```

Best is not to touch the environment at all — pass the value in through a test
seam, as `newest_rocm_install_dir_in` and `engine_envs_root_from` do. A seam
cannot test the wiring it bypasses, though, so when exercising the real
env-reading path *is* the point, take a process-wide lock for the duration of
the test and restore the previous value before releasing it:

```rust
/// Stands in for the production code under test. It reads `KEY` itself, which
/// is why the test cannot use a seam and has to set a real variable.
fn production_function() -> String {
    std::env::var("KEY").unwrap_or_default()
}

/// Serializes every test in this process that replaces `KEY`.
static SOMETHING_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[allow(unsafe_code)] // std::env::set_var is unsafe in edition 2024
#[test]
fn reads_its_setting_from_the_environment() {
    // Poison is not a failure here: a panicking sibling leaves the value
    // restored or not, and either way this test still wants the lock.
    let _guard = SOMETHING_ENV_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous = std::env::var_os("KEY");
    unsafe { std::env::set_var("KEY", "value") };
    let observed = production_function();
    match &previous {
        Some(value) => unsafe { std::env::set_var("KEY", value) },
        None => unsafe { std::env::remove_var("KEY") },
    }
    assert_eq!(observed, "value");
}
```

The guard accepts `ScopedTestEnv` or **any** static named `*_TEST_LOCK` taken
inside the test body. The suffix is the rule, so a new lock
is recognised the day it is declared rather than when someone remembers to add
it to a list. The exemption is per test function, not per file: one test taking
a lock does not cover its neighbours. "Taken" means acquired: a `*_TEST_LOCK`
counts only with a `.lock(` in the same statement, so `let _x = &SOME_TEST_LOCK;`
names a lock without holding it and does not satisfy the guard.

Two things the shape above gets right, both of which the guard checks only
partly:

- **Take the lock before the mutation.** A lock protects from where it is
  acquired, not retroactively. The guard enforces this ordering.
- **Use the same lock as every other test that touches that key.** Two tests
  replacing one key under two different mutexes race each other while both
  satisfy the guard — it cannot see which key a call names, because the keys
  are string literals it strips before scanning. This one is on you.

Restoring on the next line, as above, leaks the variable if the code under test
panics — and because the lock is taken with `into_inner`, the next test to hold
it reads what the panicking one left behind. `rocm-core`'s `RestoredEnvVar`
(`crates/rocm-core/src/test_env.rs`) moves the restore into `Drop`, where
unwinding runs it; prefer it where one exists. It restores but does not
serialize, so the lock is still yours to take.

Keep the mutation and the lock in the same test body. The scan reports nothing
for any of these known blind spots:

- A `#[test]` that delegates its mutation to a helper — the helper's body is a
  different scope, so the scan cannot see the two together. It matches call
  text, so a wrapper hides the mutation until the wrapper itself is named in the
  scanner's `MUTATIONS` list, as `RestoredEnvVar::set(` is. Add a new restoring
  helper to that list, or it is outside the guard.
- A guard held by the test whose `Drop` mutates the environment — the mutation
  runs in the `Drop` impl, which the scan never enters. List the call that
  builds the guard in `MUTATIONS`, as `UnsetKeyOnExit::arm(` and
  `EnvVarGuard::set(` are, and build it only through that call: constructing
  the type directly leaves no listed text to match, and nothing enforces this.
- A harness attribute that does not end in `test`, such as `#[test_case(..)]` or
  `#[rstest]`. Neither is used in this tree.
- `#[cfg_attr(unix, test)]`, for the same reason: the attribute's path reads as
  `cfg_attr`. Write `#[cfg(unix)]` above `#[test]` instead, which the scan
  arms on.

## Test scratch directories

A test that needs a directory makes it with
[`rocm_core::test_scratch::TestRoot`](../../crates/rocm-core/src/test_scratch.rs), never under the
checkout. The `test_paths` / `temp_app_paths` / `scratch_dir` helpers that used to write under the
checkout return one, as do several that used to leave directories in the system temp dir. Most
module-level scratch still comes from `std::env::temp_dir()` or `tempfile` directly; it is
outside the checkout too, but the check below does not see it.

The root is created in the system temp dir, or in `ROCM_TEST_WORK_DIR` when that is set. That
directory, given or the system temp dir, must be an absolute path outside system locations such
as `/var`, or `TestRoot` panics saying why; with `TMPDIR` under `/var`, set `ROCM_TEST_WORK_DIR`
elsewhere. Many tests run fake executables they write there, so it must also allow exec; with a
`noexec` temp dir, point `ROCM_TEST_WORK_DIR` and `TMPDIR` at one that does. The root is removed
when the value is dropped, so hold it for as long as the test writes under it:
`let (_root, paths) = test_paths("..")`, not `let (_, paths) = ..`, which removes the directory at
once.

A checkout can sit on a filesystem that folds letter case or does not rename atomically (a folder
shared from a macOS host), and tests of case twins and of atomic replacement fail there for
reasons that are not the code's. A test that needs a case-sensitive directory checks with
`test_scratch::dir_is_case_sensitive` and skips, saying so, where it is not.

The pre-push `test` step (`cargo xtask pre-push-check test`) sets `ROCM_TEST_WORK_DIR` to a fresh
directory under your own `ROCM_TEST_WORK_DIR` or the system temp dir, and fails when the tests
pass but leave anything in it, naming what was left. It sees only what tests write there, through
`TestRoot`; see [test_work_dir.rs](../../xtask/src/test_work_dir.rs). The
`every_cross_crate_read_selects_its_reader` test in
[cross_crate_reads.rs](../../xtask/src/cross_crate_reads.rs) rejects a test path built from
`CARGO_MANIFEST_DIR` into `.rocm-work`.

## Tests that run a fake executable

Plant a stand-in `python`, `uv`, `amd-smi`, ... with
`rocm_core::fake_executable::write_fake_executable`, not `std::fs::write`
followed by `set_permissions(0o755)`. On Linux the plain write makes the first
run of the fake fail intermittently with `Text file busy (os error 26)`: while
the write fd is open, a test on another thread can spawn a child, and that child
keeps a copy of the fd until its own `exec` (`O_CLOEXEC` closes it only then).
The kernel refuses to execute a file any process still has open for writing, so
the fake's first run can land in that window. The helper has a short-lived
child write the file instead, so this process never holds a write fd on it. The
same applies to E2E steps: scenarios run concurrently in one process, and the
`rocm` child that runs the shim can be the one refused.

## Known-gap reproducers

Most `#[ignore]` attributes in the tree gate on the environment: a GPU, a live
server, an API key or interactive login, or a test that is unsafe to run
alongside others. The other use is a test that pins a defect which is filed
but not yet fixed. Such a test fails on purpose today, so it is committed
ignored, and its reason starts with `known gap:` and ends with the issue
number:

```rust
#[ignore = "known gap: the ComfyUI unpack keeps world-writable modes from the archive (#522)"]
```

The prefix is a rule, not a convention, because it is the only way to find
these tests. No CI test run passes `--include-ignored` (not the nextest runs,
not the Windows `cargo test` run, not the coverage run), so nothing reports
when a gap closes or a test drifts. The test's doc comment names the issue,
the issue names the test, and the fix un-ignores it. List the open ones with:

```bash
git grep -n 'ignore = "known gap:'
```

Such a test is ignored rather than inverted with `#[should_panic]`. An
inverted test would assert the defect as passing behaviour and go red with an
unrelated-looking message once the fix lands; an ignored one states the
behaviour wanted, so un-ignoring it is the fix's acceptance test.

A gap in user-observable CLI behaviour that an e2e scenario covers is tracked
with an xfail row in `tests/e2e-cucumber/expectations.toml` instead.

Two unit tests in [expectation.rs](../../tests/e2e-cucumber/src/expectation.rs)
keep that file and the feature files agreeing: every row names a scenario that
exists, and every scenario whose comment says "Expected to FAIL" has a row. The
[e2e README](../../tests/e2e-cucumber/README.md) says where such a comment goes.
