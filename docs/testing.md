<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Testing

This page collects developer verification commands. The README stays focused on quick-start usage.

## Local Verification

How hooks and CI gate a change is in [AGENTS.md](../AGENTS.md) section 8.

`cargo test` runs every test as a thread in **one process**, which is
also what the `windows-debug` job of the required `windows-build-and-test` lane
does. See [Tests that touch the environment](#tests-that-touch-the-environment)
before writing a test that sets an environment variable.

Production code must not call `unwrap` or `expect`: the workspace
[Cargo.toml](../Cargo.toml) enables clippy's `unwrap_used` and `expect_used`, and
[clippy.toml](../clippy.toml) allows both in tests, where a failure should panic.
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

### Source file size

No source file may exceed 1,500 production lines. Production lines leave out test-gated
items (inline `#[cfg(test)]` modules and the like) and test-only files, so adding the
tests a fix needs never counts against a file. Check it with:

```bash
cargo xtask check-module-size
```

It exits non-zero and names each offending file with its count. There is one limit for
every file: no flag, baseline or exemption. The `clippy` CI job runs
`cargo xtask check-module-size` and fails when any file is over the limit; `clippy` is a
required check and also runs on merge-queue runs. The failure text names each file and
points at the split rule in [architecture.md](architecture.md). The `cargo-module-size`
pre-commit hook is the local mirror of that step: it runs the same
`cargo xtask check-module-size`, so a commit that stages Rust source while a file is over the
limit is refused, and the output names the file and its count. It only checks and never
rewrites or restages anything. The check measures the working tree, so the hook also
fails when a Rust file under a crate's `src/` is not declared by any `mod`, even an
untracked scratch file; the error says to declare or delete it, where CI only sees the
files that are committed. It runs only for contributors who installed the hooks, so the
CI step stays the authority.
The counting rules are unit-tested in `xtask/src/module_size.rs`, and
[workflow_contract.rs](../xtask/src/workflow_contract.rs) pins that the hook runs the
strict check in `module_size_hook_runs_the_strict_check_at_pre_commit`; the `module_size`
filter below selects both:

```bash
cargo test -p xtask module_size
```

### Module map check

Every production source file, and every `.rs` file of `xtask` and the end-to-end harness, must have an entry in [architecture.md](architecture.md). The
check runs in the `clippy` CI job and in the `architecture-doc` prek hook, and you can run it
on its own:

```bash
cargo xtask check-architecture-doc
```

It fails on a `.rs` file under `apps/*/src`, `crates/*/src` or `engines/*/src`, or under
`xtask/src`, `tests/e2e-cucumber/src` or `tests/e2e-cucumber/tests`, that the doc does not
link, and there is no exemption list; see
[architecture_doc.rs](../xtask/src/architecture_doc.rs). Test-only helpers of a production
crate need no entry; a file in the `xtask` and `tests/e2e-cucumber` trees does, whatever its
name. The
`lychee` check is complementary, not redundant: it confirms that links already in the doc
resolve, and says nothing about a file the doc never mentions.

### Tests that touch the environment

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

### The freeform planner never imports `chat`

`chat.rs` calls the freeform planner, so a planner that imported `chat` back
would be a module cycle. The cycle is broken by three leaf modules
([`prompt_text.rs`](../apps/rocm/src/prompt_text.rs),
[`rocm_argv.rs`](../apps/rocm/src/rocm_argv.rs) and
[`tool_policy.rs`](../apps/rocm/src/tool_policy.rs)) that the planner and `chat`
both call into. `cargo xtask check-crate-edges` compares crates and cannot see
a rule between modules of one crate, so, as with the environment rule above, a
test enforces it rather than an `xtask` subcommand:
`the_freeform_planner_and_its_leaf_modules_never_import_chat` in `xtask`
([`chat_import_contract.rs`](../xtask/src/chat_import_contract.rs)) reads
[`freeform_planner.rs`](../apps/rocm/src/freeform_planner.rs) and those three
files and **fails the build** if any of them reaches `chat` in non-test code,
naming each as `file:line`. Run it on its own with:

```bash
cargo test -p xtask chat_import_contract
```

It flags `crate::chat`, `super::chat` and `self::chat` as a path, `chat` as a
member of a `use crate::{..}` group, and `mod chat`, and a raw identifier
(`r#chat`) counts as `chat`. The one thing it skips is a
`#[cfg(test)] mod name { .. }` block, so a `mod tests` may use `chat`; a
`#[cfg(test)]` on anything else (a `use`, a function, a field, an expression)
skips nothing, and a test that needs `chat` belongs in the test module. A route
that never writes the `crate::chat` path is not seen: an alias
(`use crate as root; root::chat::f()`), a glob (`use crate::*;` then
`chat::f()`) or a `#[path = ".."] mod` that points at `chat.rs`; and
`#[cfg(all(test, ..))]` is read as production code, so it can only cause a false
alarm. It does not flag the
identifiers and prose that merely contain the word, such as
`chat_cli_arg_value`. It reads the four listed files only, not the modules they
import. If one of them moves or is renamed, update `GUARDED` in the test; the
test fails on a path that no longer exists rather than dropping it from the
guard. When the planner needs something that lives in `chat.rs`, move it into
a leaf module and import it from there.

### Dash-TUI text fields go through `apply_char_key`

A dash-TUI form edits its `String` through `apply_char_key` /
`apply_char_key_filtered` in
[`ui/widgets.rs`](../crates/rocm-dash-tui/src/ui/widgets.rs), not through its
own "`Char` appends, `Backspace` pops one char" code. As with the other module
rules above, a test enforces it rather than an `xtask` subcommand:
`the_dash_tui_has_no_hand_rolled_text_edit_outside_the_helper` in `xtask`
([`dash_text_edit_contract.rs`](../xtask/src/dash_text_edit_contract.rs)) scans
the non-test code of every file under `crates/rocm-dash-tui/src/` and fails,
naming each hit as `file:line` with a pointer to the helper. Run it on its own
with:

```bash
cargo test -p xtask dash_text_edit_contract
```

It is per file, not per `match` arm, because the copies the helper replaced were
not all arms (one had its `push` in a `type_char` method the arm called). In a
file other than `ui/widgets.rs` it reports a no-argument `.pop()` when the file
names `KeyCode::Backspace`, and `.push(x)` (also `.push(*x)`,
`.push(x.method())` and `.push(x as char)`, each with or without a trailing
comma) when `x` is a name the file binds as a key character
(`KeyCode::Char(x)`, `KeyCode::Char(mut x)`) or declares as `x: char`, in a file
that names `KeyCode::Char(`. A `#[cfg(test)] mod name { .. }` block is skipped,
so a unit test may drive a buffer by hand; a `#[cfg(test)]` on anything else
skips nothing, and an out-of-line test module (`#[cfg(test)] mod name;`) is a
file of its own, scanned in full.

What it does not see: it matches the shape, not the type, so a `let top =
stack.pop()` in a file that handles `Backspace` is a false alarm, and an
unrelated `out.push(c)` is reported when the same file binds `KeyCode::Char(c)`
elsewhere. A push is read only when its argument is that name alone in one of the
spellings above: `.push((x))`, `.push(char::from(x))`, a `.push(if ..)` of the
name, and a call with a gap before the paren (`.push (x)`, which rustfmt never
writes) are not seen. Only `#[cfg(test)]` exactly is read as a test gate (a
`#[cfg(all(test, ..))]` is scanned, which can only cause a false alarm), and
`use KeyCode::*` or an alias of `KeyCode` defeats the scan. A typed key passed
from one file to a method in another is not followed. Only `.pop()` and
`.push(x)` are matched: `push_str`, `truncate`, `clear`, `.insert(..)`,
`.remove(..)` and `replace_range(..)` are not scanned, partly because a cursor editor (the serve wizard's Host field, `InlineEditor` in
[`serve_wizard.rs`](../crates/rocm-dash-tui/src/ui/serve_wizard.rs)) cannot use
the append-only helper and is a different thing. A `Backspace` arm that never
pops, such as the folder browser's "go to the parent directory", is not a text
edit and is not reported.

The one file with its own `push` and `pop` is the Chat input in
[`app/actions.rs`](../crates/rocm-dash-tui/src/app/actions.rs), whose keys are
mapped to a `KeyAction` by a separately tested table. It is listed in `ALLOWED`
in the test with its reason and the number of offenses it is expected to carry
(its one push and its one pop). The test fails when the file carries a different
number, so a further hand-rolled field added there is caught, as is an entry that
stops being needed, or whose file moves. A new field reuses the helper; a new
exception is a reviewed entry in that list.

Where it runs: the pre-push hook (`cargo xtask pre-push-check`) selects `xtask`
for any Rust change, the `windows-debug` job runs `cargo test --workspace` on
every pull request that changes Rust, and the merge queue and post-merge runs
test the whole workspace. The Linux pull-request lane (`cargo xtask affected`)
selects `xtask` for any Rust change too, because its contract tests scan every
source file (see [CI test selection](#ci-test-selection)), so a pull request that
touches nothing but `crates/rocm-dash-tui` runs this test on Linux as well. The
module-import contract above has the same property.

### Test scratch directories

A test that needs a directory makes it with
[`rocm_core::test_scratch::TestRoot`](../crates/rocm-core/src/test_scratch.rs), never under the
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
`TestRoot`; see [test_work_dir.rs](../xtask/src/test_work_dir.rs). The
`every_cross_crate_read_selects_its_reader` test in
[cross_crate_reads.rs](../xtask/src/cross_crate_reads.rs) rejects a test path built from
`CARGO_MANIFEST_DIR` into `.rocm-work`.

### Tests that run a fake executable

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

### The engine stdio client

`rocm` and `rocmd` run an engine child through one client,
[`stdio_client.rs`](../crates/rocm-engine-protocol/src/stdio_client.rs) in
`rocm-engine-protocol`. Its conversation (the request line, the environment each
option sets, what a failing exit or an unusable answer is reported as, the
SIGPIPE guard) is tested there against `FakeEngine`, a shell-script engine child
from [`fake_engine.rs`](../crates/rocm-engine-protocol/src/fake_engine.rs) that
records its argv, environment and stdin; the pure parts (the command a call
builds, `decode_engine_response`, stderr collection) run on every platform, and
the ones that start the fake are `#[cfg(unix)]`. The `rocm` and `rocmd` callers
each run their own entry point against the same fake and pin only what they
choose: the program and verb, the app paths, and whether stderr is forwarded (see
`apps/rocm/src/engine_ipc.rs` and `apps/rocmd/src/engine_ipc.rs`). These tests
catch behavioural drift: a caller whose own copy of the conversation behaved
differently from the shared client in what they pin (the framing, the
environment, the exit and answer handling, the guards) would fail them. A copy
that behaves the same passes them, so a second guard is on the existence of a
second copy:
[engine_stdio_client_contract.rs](../xtask/src/engine_stdio_client_contract.rs)
is a static text scan over every `.rs` file in the tree (comments stripped) that
fails when a file other than the shared client both pipes a child's stdin and
names an engine request or response envelope, which is what an engine stdio
client is made of. Both are looked for anywhere in the file, not on one line, so
a copy that builds its `Stdio` in one place and passes it to `.stdin(..)` in
another is seen too (a fixture covers it); the price is that a file which pipes
some child's stdin for another reason and also names an envelope type is
reported, and the answer to that is a reviewed allowlist entry. A caller that reaches an engine through `run_engine_stdio`
has neither. Pasting the old rocmd copy back into `apps/rocmd/src/engine_ipc.rs`
fails it by name (and, separately, five of rocmd's pinning tests: the
app-paths, crash, unparseable-answer, nonzero-with-answer and SIGPIPE ones). Like
the other allowlists it is bidirectional, so an exemption cannot outlive its
reason.

```bash
cargo test -p xtask engine_stdio_client_contract
```

It is a source-text scan, not a call-graph analysis: a copy that makes its pipe
by hand, or reaches the envelope types under another name, is outside what it
can see, and it does not check that a caller uses the shared client correctly
(the callers' tests do). It closes the cheap, likely regression of a
spawn-write-read helper pasted back into a binary.

An answer that is not a response envelope is reported as that, and when the
child also exited with a failing status the error says so, because the status is
often why the answer was cut short (a clean exit adds nothing). A failing child
that printed nothing is reported by its status alone. The status is worded from
the exit code (`exited with code N`) or, for a child ended by a signal on Unix,
the signal (`was terminated by signal N`), not from `ExitStatus`'s own text, which
already reads `exit status: N` and would double up (`a_child_ended_by_a_signal_is_reported_by_the_signal`). Both carry the child's
stderr. `an_unparseable_answer_from_a_failing_child_names_the_exit_status` pins
the three cases against the fake, and `engine-ipc-02` below shows the same
message in a `stop_server` report next to what the stop did.

That error also says what is wrong with what the child printed, because "failed
to parse" alone sends the reader to the engine's source: it printed nothing on
stdout, or other output before or after its answer (a log line on the wrong
stream), or JSON that is not an envelope, or something that is not JSON. The
first says only that nothing was printed. The second quotes the other output,
and the last two the start of stdout (one line, bounded, control characters
escaped); those three also state the rule an engine breaks: only its JSON
answer goes to stdout, its logs go to stderr.
Nothing is salvaged from such output. Only a top-level JSON object counts as the
answer, so a pretty-printed answer over many lines is still one answer, and an
envelope inside an array or another object is not mistaken for one.
`an_unreadable_stdout_is_described_by_what_is_wrong_with_it` covers the
classification on every platform, `an_answer_past_the_search_bound_is_not_looked_for`
the bound on how much of stdout the search reads, and
`output_besides_the_answer_on_stdout_is_refused_and_named` runs the same cases
through the fake.

The engine protocol version (see the contract in
[engine-plugins.md](engine-plugins.md#the-stdio-protocol-contract)) is tested on
both sides of the conversation and in the rule itself. The rule is a table in
[`protocol_version.rs`](../crates/rocm-engine-protocol/src/protocol_version.rs)
(`the_caret_rule_from_this_builds_version`, every platform), and
`protocol_properties` adds that the field round-trips in both envelopes, that a
missing version is judged as `0.1.0`, and that the rule is reflexive and
symmetric. The client refuses an answer in an incompatible protocol before it
reads `ok` (`an_answer_in_an_incompatible_protocol_is_refused_whatever_it_says`).
The check before an `install` or `launch` is a state matrix against the fake, each
row asserting the error together with which requests the fake recorded:
`a_compatible_engine_is_checked_and_then_sent_the_request` (same, newer
additive and unversioned capabilities answers: two requests, the capabilities
check first), `a_handshaked_request_is_not_sent_when_the_check_fails`
(incompatible, incompatible refusal, unreadable version, an error answer, a crash
with no answer, empty stdout, contaminated stdout, not JSON: only the
capabilities request ever reached the engine), and
`a_request_without_a_handshake_is_sent_once` (every other method is
sent once, and its answer's version is what is checked). The check's own child
is pinned too: `the_check_runs_on_the_requests_environment_without_its_progress`
reads the environment the fake recorded for each run, and
`the_check_withholds_an_inherited_key_file_as_the_request_does` the command it
builds. On the engine side, `answer_engine_request` in `protocol_version.rs`
judges a request's version before its method
(`a_request_is_judged_by_its_version_before_its_method`), and one shared check,
`engine_contract::assert_engine_holds_protocol_contract` (behind the
`test-support` feature), holds every engine to the same list: an incompatible or
unreadable version refused with `incompatible_protocol` for every method in
`EngineMethod::ALL` on the stdio path and the decoded path, and for an unknown
method on the stdio path, `unknown_method` and `invalid_request` for the other
unusable requests, and this build's version on every answer. Each first-party engine runs it
(`stdio_answers_hold_the_engine_protocol_contract` in its `lib.rs`), and
`every_built_in_engine_holds_the_protocol_contract` in `apps/rocm` runs it over
every built-in engine through `answer_builtin_engine_stdio`, the function
`rocm __engine-stdio` answers with; the verb's own stdin reading is covered by
e2e `engine-ipc-08` to `-12`, which run `rocm __engine-stdio vllm`, for `vllm`
only; of those, `-09` to `-12` fail when the verb bypasses the shared reader.
Each engine's `tests/stdio_binary.rs` runs its built `rocm-engine-<engine>
stdio` binary and checks that a request for another protocol and input that is
not JSON are each answered with an error envelope and exit status 0.
The shared check is itself tested in both directions: an engine that holds the
contract passes it, and one that ignores the version, or reads it only on the
decoded path, fails it. `the_contract_check_fails_an_engine_that_breaks_any_one_rule`
adds six engines that each break one rule (named in its doc comment), and the
check fails each of them; the check's other rules have no such engine. `engine-ipc-03` to `-07` below show the daemon's side and
`engine-ipc-08` to `-12` the engine's.

```bash
cargo test -p rocm-engine-protocol
cargo test -p rocm-engine-lemonade -p rocm-engine-vllm -p rocm-engine-aim --lib protocol_contract
cargo test -p rocm-engine-lemonade -p rocm-engine-vllm -p rocm-engine-aim --test stdio_binary
cargo test -p rocm every_built_in_engine_holds_the_protocol_contract
```

The SIGPIPE tests re-execute the test binary in a fresh process with SIGPIPE at
its default action, which is how `rocm` runs, because the test harness leaves it
ignored and changing it process-wide would race sibling tests. A write that is
not guarded kills that process, and the parent test reports the signal. Two
writes are covered that way: the request to the child's stdin, and the forwarding
of the child's stderr to this process's stderr (a line of progress, and the note
recorded when reading it fails). The forwarding test writes into a real pipe whose
reader is closed, because a mock sink that returns `BrokenPipe` itself never
raises the signal. Each forwarding write is guarded on its own, never the loop
around it, because the reads between lines block for as long as the engine is
quiet and the disposition is process-wide; a third re-executed test,
`forwarding_guards_each_write_and_never_the_reads_between_them`, records the
disposition inside every read and every write and after the loop. `FakeEngine` quotes the response and its scratch directory
for the shell, so a response such as `can't stop`, or a `TMPDIR` containing an
apostrophe, reaches the client intact.

The `forward_stderr` option, which is what shows a user an engine install's
progress, is tested at both ends: the client runs against a private entry point
that takes the sink (`a_childs_stderr_reaches_the_forwarding_sink_when_there_is_one`,
a `Vec`-backed writer), and the public entry point is run in a re-executed test
binary whose own stderr the parent reads
(`forward_stderr_sends_the_childs_stderr_to_this_processs_stderr`: the child's
line is there with the option and absent without it). Replacing the one
`forward_stderr.then(io::stderr)` with `None` turns the second red.

A child that answers and then exits with a failing status is read as having
answered (see the doc comment of `run_engine_stdio`), and its status is not part
of the answer. The daemon asks the client to leave a note on its stderr, which is
its log (`note_failing_exit_after_answer`); the CLI does not, since its stderr is a
terminal. `a_failing_exit_after_an_answer_is_noted_only_when_asked_for` reads the
stderr of a re-executed test binary for both settings. The note is made only
for an answer that parsed (an unreadable answer with a failing exit is reported
by the error, with the status, and is not also logged as used), and it is written
through the same SIGPIPE-guarded, error-ignoring write as the stderr forwarding,
so a closed stderr neither ends a daemon hosted in `rocm` nor panics it
(`the_note_is_made_only_for_an_answer_that_parsed` and
`the_note_to_a_closed_stderr_neither_kills_nor_panics_the_process`, the latter
with stderr a pipe without a reader under SIGPIPE's default action). A failed read of the
answer carries the child's stderr like every other failure
(`a_failed_read_of_the_answer_reports_the_stderr_too`), and a child whose stdin or
stdout pipe is missing is killed and reaped, not left running
(`a_missing_pipe_kills_and_reaps_the_child`, Linux only).

What is forwarded to the terminal is complete UTF-8: stderr is read in chunks
that can end in the middle of a multi-byte character, and Rust's stdio on a
Windows console refuses a write that is not valid UTF-8, an error the best-effort
forwarding discards, so a split character would silently lose output. The
collector carries an incomplete trailing sequence to the next chunk (invalid
bytes become U+FFFD, and a character cut off by the end of the stream is flushed
lossily) while still publishing the raw bytes at once for the error. The logic is
the pure `Utf8Carry`, tested on every platform by
`text_split_across_chunks_is_forwarded_whole_and_valid_at_every_boundary` (every
two-point split of a string with two-, three- and four-byte characters),
`bytes_that_are_not_text_are_replaced_and_a_cut_off_tail_is_flushed` and
`the_collector_forwards_a_split_character_whole_and_keeps_the_raw_bytes` (a source
that hands out one byte at a time).

A child whose answer cannot be read is killed and reaped before the error is
returned, as it is when the request cannot be written, so the long-lived daemon
does not collect a running engine or a zombie per failure.
`a_failed_read_of_the_answer_kills_and_reaps_the_child` (Linux only) runs the
read step on a real child with a reader that fails and checks that the child's
`/proc` entry is gone: a killed child that was never waited on would keep it as a
zombie.

A request that cannot be written (the engine exited, or closed its stdin, before
reading it) is reported with what the engine wrote to stderr, since that is
usually the explanation, after the child has been killed and reaped. The child is
killed whether or not a `try_wait` would show it gone, because its pipe closes
while it is still exiting; the read of its stderr is bounded (a grandchild that
holds the pipe cannot hold the error path). `a_request_to_an_engine_that_exited_reports_what_it_said_on_stderr`
runs the whole client against a fake that exits without reading;
`a_request_that_cannot_be_written_kills_and_reaps_a_child_that_is_still_running`
(Linux only) checks the `/proc` entry of one that is still running, and
`the_stderr_of_a_failed_write_is_not_waited_for_past_the_grace` one whose
grandchild keeps the pipe open. The last two run the step on a real child with an
injected write error, because whether a real write fails before the child has
closed its stdin is a race. The answer of an engine that exits without draining a request larger than a pipe buffer is not read on this path (every engine here reads stdin to the end before answering, so that needs one that breaks the protocol); the module comment in `stdio_client.rs` states the limit. The stderr of a failed
write is collected by a thread that starts before the request is written and is
waited for with one deadline (`StderrCollector::finish`), returning what had
arrived when it passes; `a_collector_stops_waiting_at_its_deadline_and_keeps_collecting`
and `an_expired_deadline_returns_what_is_collected_without_waiting` run that on
every platform. It publishes each chunk as it arrives, not each complete line, so
a diagnostic with no trailing newline that arrived before the deadline is
reported (`the_stderr_of_a_failed_write_is_not_waited_for_past_the_grace` uses
`printf` without a newline for that reason). When the request has failed and the
collector is dropped, the capture is marked abandoned: what it held is released,
and the thread, which must keep draining the pipe so a surviving descendant is not
sent a SIGPIPE, discards and no longer forwards what arrives later, in chunks of
a fixed size, so a long-lived daemon does not grow with every failed request
(`an_abandoned_collector_releases_what_it_held_and_discards_what_arrives_later`,
red without the drop handling).

Starting the collector before the write also means an engine that fills its
stderr pipe before it has drained a request larger than a pipe buffer cannot
deadlock the client (the engine blocked on a full stderr, the client on a full
stdin, nobody reading either).
`an_engine_that_writes_a_lot_of_stderr_before_reading_its_request_does_not_deadlock`
runs that against a fake that writes 300 kB to stderr first and is red when the
collector is started after the write.

One wait is deliberately not bounded and has no test: after the child exits, the
answer is read to the end of its stdout and its stderr collector is joined, so an
engine that leaves a grandchild holding either pipe makes the request wait for
it. The clients this one replaced had the same exposure, and bounding it would
mean reading both pipes on their own threads and choosing what to report when a
deadline passes, which is a timeout policy the engine contract does not have
today. The module comment in `stdio_client.rs` states the limit and its tradeoff.

### Advised commands must parse

`apps/rocm/src/advised_commands.rs` checks the `rocm`/`rocmd` commands that the
CLI and its docs tell a user to run against the real parser. It is a text
scanner: it finds commands by a leading `rocm ` or `rocmd ` word in these
places, and checks only what it finds:

- the `--help` of every visible command: lines that start with a command
  (EXAMPLES rows) and inline backtick spans
- production Rust string literals: backtick spans, literals that start with a
  command, and labelled lines such as `next step: rocm …`. Whole-line `//`
  comments, items gated on `cfg(test)` or `cfg(all(test, …))`, and whole
  files declared only as test modules (following `#[path]`) are skipped; a
  trailing `// …` comment or a `/* … */` block on a line of code is still
  scanned.
- `README.md`, `docs/` and `skills/`: inline backtick spans and fenced
  code-block lines
- the VHS tapes under `docs/tapes/`

Each line is split into the commands of a shell list (at `&&`, `||`, `;` and a
`|` standing between spaces, but not inside quotes, `<…>`, `[…]` or `{…}`), and
every command that runs `rocm` or `rocmd` is checked; commands for other tools
are skipped. A command ends at a shell comment, a redirection, or where
trailing prose starts (` (`, ` —`, ` → `, ` then `). A double space does not
end it, except on an indented EXAMPLES row, where the description column
follows one.

It fills in placeholders such as `<model>` and `{}`, drops one that stands for
options described elsewhere (`<case-appropriate options above>`), tries each
`[--flag]` group and `a|b` alternative (a nested group such as
`[--restart-services [--yes]]` is tried with and without its inner part), then
routes each command the way `rocm` itself does. `rocmd` commands go through
`rocmd`'s own parser, with nothing run.
These fail the test:

- a command that clap rejects
- a command that ends up at the natural-language planner, unless the advice
  itself is a multi-word request: its first request word is a quoted request
  (`rocm "start a local model"`) or a placeholder that names one
  (`rocm --yes <natural language request>`). Only the first word counts, as in
  real routing, and a placeholder filled in with several words does not count,
  so a removed subcommand that took a text argument (`frobnicate <TEXT>`,
  `frobnicate "two words"`) still fails.
- a command that leaves out a required argument or subcommand, when it is a
  line meant to be run as written: a fenced code line, a string literal that
  starts with a command, a labelled `next step:`/`Try:` line, or a help
  EXAMPLES row

Only an inline backtick span in prose (``pass `rocm serve --engine` ``) may name
a command without its values, or a command that marks the gap with `…`.

`every_source_is_scanned` requires each of the four sources to still yield a
named command (the `rocm examine` EXAMPLES row, the dashboard's `rocm update`
literal, README's fenced `rocm install sdk` and inline `rocm examine`, the CLI
tape's `rocm examine`) and a minimum count per source and surface, so a broken
extractor cannot pass silently.

Known gaps of the text scanner. Advice written these ways is not checked, or
not checked as written:

- a Rust raw string (`r#"…"#`) or a string literal that spans lines without a
  trailing `\` is not read as one literal
- a backtick span that wraps across lines in a Rust string is not seen
  (Markdown and `--help` text join wrapped spans; Rust source does not)
- an EXAMPLES row in `--help` that wraps onto a second line is checked only up
  to the wrap (clap is built without `wrap_help`, so this happens only where an
  author breaks the line)
- a `{` or `}` inside a string in a `#[cfg(test)]` item can end the skipped
  item early or late
- templated advice whose verb is a format argument (the `services` hint in
  `service_hints.rs`, whose verb is `{action}`, and the `runtimes` retry line
  in `runtime_services.rs`, whose subcommand is `{command}`) is excluded and
  checked through the functions that build it instead
- advice assembled at run time has no literal to scan: the `Try:` line the two
  `rocm uninstall` refusals end with is built from the flags the user gave
  (`uninstall_command_line` in [uninstall.rs](../apps/rocm/src/uninstall.rs)), so
  `uninstall_refusal_advice_parses_and_clears_the_refusal` and
  `uninstall_force_advice_parses_and_clears_the_refusal` run each refusal for
  every combination of uninstall's flags and check that the line parses, repeats
  the command with `--yes`, and passes the gate. These tests read the line back
  with `try_command` in
  [recovery_hint.rs](../crates/rocm-core/src/recovery_hint.rs)
- separate optional groups are tried one at a time, never together (they can
  be mutually exclusive, as in `rocm dash [--demo] [--replay <file>]`), so a
  command that fails only when flags from two of them are combined is not
  caught

When it fails, fix the advice (or the CLI). Add text to `NOT_INVOCATIONS`, with
a reason, only when the text starts with `rocm` but is not advice to run
anything, such as a log line or an error message that names the command. To see
every command it found and the result for each:

```bash
cargo test -p rocm --bin rocm advised_commands::dump_advised_invocations -- --ignored --nocapture
```

Run the cross-platform smoke test:

```bash
cargo xtask smoke
```

If the workspace is already built:

```bash
cargo xtask smoke --skip-build
```

`--profile release` builds and smokes release binaries; it builds only the four
binaries the gate runs (`rocm`, `rocmd`, `rocm-engine-lemonade` and
`rocm-engine-vllm`), not the whole workspace. `--target-dir <dir>` builds into
that directory and looks for the binaries there; without it, a configured
`CARGO_TARGET_DIR` is honoured, and otherwise `target`. The build is always
given that directory, so a `build.target-dir` in cargo config does not move it.
Before its first check, a run names the binaries' directory and the throwaway
state root it uses. The build's output streams as it runs. Each smoked command
must finish within three minutes; one that does not is killed and the gate
fails naming it, though a process that command started can outlive it.

### Property tests

`proptest` properties run with the rest of `cargo test`. One on proptest's
default config runs 256 cases, and `PROPTEST_CASES` changes that for a deeper
local run:

```bash
PROPTEST_CASES=10000 cargo test -p rocm --bin rocm proptests
```

An explicit case count overrides `PROPTEST_CASES`, so a module that sets one
reads the variable back itself: through the `proptest_cases` helper in
[tests/common/proptest_cases.rs](../crates/rocm-core/tests/common/proptest_cases.rs),
which [rocm's](../apps/rocm/src/test_support.rs) and
[rocm-core's](../crates/rocm-core/src/test_support.rs) test support, the
`rocm-core` and `rocm-engine-protocol` integration tests and the Lemonade
engine's unit tests all include by `#[path]`; and through `run_property` in
[archive_props.rs](../crates/rocm-core/src/archive_props.rs), which keeps its
own copy because three crates include it by `#[path]`. All of
them only ever raise the module's count: a `PROPTEST_CASES` below it is
ignored, because some of these properties catch their target defect in a small
share of cases and would pass with it present on a short run. The uninstall properties read their own
knob instead, `ROCM_DELETION_PROP_CASES`, described under Uninstall And
Download Removal below; it follows the same rule.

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

The pull-request affected-crates selection (see [CI test selection](#ci-test-selection))
adds `xtask` when a changed file is under a `proptest-regressions` directory, and
for any changed Rust file (the `*.rs` entry of `CROSS_CRATE_READS`, see
[Pre-push hook scope](#pre-push-hook-scope)), so a property test moved inside
`apps/rocm` alone still runs this check on the pull request, whether or not its
seed moved with it. The same `*.rs` entry runs the other source-scan contracts
in `xtask` for any Rust change; a change confined to non-Rust files of a crate
that `xtask` does not depend on meets them only in the merge queue, which runs
the whole workspace. To prove a moved seed is read,
append a deliberately unparsable line to it, run the test with `--nocapture`
(`cargo test -p <crate> <test name> -- --nocapture`), look for proptest's
`unparsable line, ignoring` warning naming that path, and remove the line.
The check does not tell a seed that still reproduces from one that no longer
does; it only confirms that something reads the file.

### Property tests for persisted settings

`config.json`, its migration from a legacy rocm-dash `config.toml`, and how
the data directory is found from it have `proptest` properties, beside the
code they drive. They run in the ordinary `cargo test`; to run only them:

```bash
cargo test -p rocm-core --lib config::props -- --nocapture
cargo test -p rocm-core --lib persisted_paths_props -- --nocapture
cargo test -p rocm --bin rocm therock::python::config_props -- --nocapture
```

Each property counts how many generated cases reached the input it is about
(an unreadable `config.json`, a non-finite tick, non-ASCII text, and so on),
prints that as a `reach:` line (`--nocapture` shows it), and fails when the
count is zero, so a generator that stops producing that input fails the run
instead of passing without testing anything. A property that fails prints its
shrunk counterexample.

### Concurrent settings changes

Every command that changes `config.json` loads, changes and saves it under one
lock (`RocmCliConfig::update` and `RocmCliConfig::lock` in
[`config.rs`](../crates/rocm-core/src/config.rs)), so two commands run at once
cannot undo each other's change. The tests of the lock itself sit beside it:

```bash
cargo nextest run -p rocm-core -E 'test(/config::tests::(concurrent_updates|an_update|a_nested_config_lock|a_config_lock_guard|a_killed_holder|a_legacy_migration_keeps|production_code_saves)/)'
```

- `concurrent_updates_from_threads_keep_every_change` and
  `concurrent_updates_from_processes_keep_every_change` run writers side by side
  (threads, then copies of the test binary) and check that every change each
  made is in the file at the end. Run without the lock they lost dozens of
  updates; they cannot prove the absence of a race, only catch one.
- `an_update_waits_for_the_one_in_progress_and_keeps_its_change` is the
  deterministic version: it holds one update between its load and its save and
  checks that a second one does not get through until it is released.
- `an_update_that_cannot_get_the_lock_says_so_and_changes_nothing` checks the
  timeout error together with the file it claims was left alone,
  `an_update_whose_change_fails_saves_nothing` that a change that fails is not
  saved, and `an_update_of_an_unreadable_config_leaves_the_file_alone` that the
  lock does not change the rule that an unreadable `config.json` is never saved
  over.
- `a_killed_holder_releases_the_config_lock` kills a process holding the lock
  and checks the lock is free afterwards, the reason the lock file never needs
  deleting. `a_config_lock_guard_is_not_send` keeps the guard on the thread
  that took it.
- `a_legacy_migration_keeps_a_config_written_while_it_waited` checks the legacy
  migration's second look, under the lock, for a `config.json` written since.
- `production_code_saves_the_config_only_under_its_lock` scans the sources for
  a `.save(paths)`, a `RocmCliConfig::save(` or a direct write to
  `config_path()` outside the lock, the way a new writer would bypass it.
  `RocmCliConfig::save` itself is compiled only for tests and the
  `test-support` feature, so a production build cannot call it at all.

A locked change can still save settings it read before taking the lock, which
no scan sees. The changes whose caller passes in a copy of the settings have
a test that saves a setting to disk, hands the change a stale copy and checks
that both the setting and the change survive: runtime activation and rollback
(`activation_and_rollback_keep_a_setting_saved_after_the_callers_copy` in
[`runtimes_cmd.rs`](../apps/rocm/src/runtimes_cmd.rs)) and runtime uninstall
(`uninstall_keeps_a_setting_saved_after_its_settings_were_read` in
[`runtime_uninstall.rs`](../apps/rocm/src/runtime_uninstall.rs)). Recording an
engine install and `config set-default-runtime` take no settings, only the
paths, so their tests check that a setting already on disk is kept and that
the change is made: `recording_an_engine_install_starts_from_the_settings_on_disk`
in [`engine_install_env.rs`](../apps/rocm/src/engine_install_env.rs) and
`setting_the_default_runtime_keeps_other_settings_and_drops_the_marker` in
[`config_cmd.rs`](../apps/rocm/src/config_cmd.rs). Beside them,
`activation_and_rollback_check_live_servers_before_taking_the_config_lock` keeps
the slow per-server HTTP check out of the lock,
`a_rollback_whose_target_changed_meanwhile_is_refused` that a rollback does not
switch to a target other than the one it checked, and
`uninstall_decides_the_default_from_the_settings_it_changes` that an uninstall
does not apply a decision made before another command activated a runtime.

Scenario `config-12` (`@id:config-concurrent-changes-all-kept`) drives the real
binary: seven loops at once, each alternating two `rocm config` commands (a
setter, a `clear-*`, `set-engine` with each of its flags) and checking before
every change that its previous one is still in the file. Run against binaries
without the lock it failed 3 of 3 runs in WSL and 2 of 6 on native Windows: it
catches the race often, not on every run. The 30-second timeout has no
scenario: it is not configurable, so a scenario would have to hold the lock for
30 seconds of lane time, and
`an_update_that_cannot_get_the_lock_says_so_and_changes_nothing` drives the
same code with a short timeout.

### Known-gap reproducers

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

Two unit tests in [expectation.rs](../tests/e2e-cucumber/src/expectation.rs)
keep that file and the feature files agreeing: every row names a scenario that
exists, and every scenario whose comment says "Expected to FAIL" has a row. The
[e2e README](../tests/e2e-cucumber/README.md) says where such a comment goes.

## Lemonade serving and dashboard regressions

The real GPU scenarios `serve-lemonade-inference` and
`serve-hf-checkpoint-inference` in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)
start Lemonade, request inference, and verify the model identity. The named-model
case uses `Qwen3-0.6B-GGUF`; the checkpoint case uses
`unsloth/Qwen3-0.6B-GGUF:Q4_0`. Both require a usable AMD GPU. Unit tests cover
registered-name catalog resolution, conservative routing of multi-file and
model-specific catalog entries, routing of a registered checkpoint that is not
a plain `owner/repo:variant` (for example, variant `*`) to the router,
quantization matching, and selection of the
runtime's GPU backend when competing backend directories exist. Engine tests also
verify persisted router identity through the health inference request; direct
servers retain the exact requested alias.

`serve-lemonade-complex-registered-inference` covers the pinned catalog's
`Qwen3.5-0.8B-GGUF` entry, which also needs a projector file. It verifies router
state, real inference for that model, and stopping the scenario-owned managed
service on its isolated port. The `@requires-gpu` and
`@requires-engine:lemonade` tags require a usable AMD GPU on a Lemonade lane.
Its `@nightly` tag also requires `E2E_INCLUDE_NIGHTLY=1`, or the self-hosted
workflow's `include_nightly` dispatch input. A runtime channel named `nightly`
does not enable these scenarios by itself.

`serve-lemonade-simple-registered-direct-route` is the Linux counterpart for a
simple registered entry (`Qwen3-0.6B-GGUF`: one checkpoint with a variant, no extra
files). It reads the engine state and asserts that `load_response.method` is
`lemonade-packaged-llama-server` and that the `llama-server` that served belongs to
the backend Lemonade selected (a stale directory of the other backend serving in its
place fails it), so a change of route is caught even when the endpoint still answers. It also runs
inference and stops the scenario-owned service. It needs a usable AMD GPU on a
Lemonade Linux lane (`@requires-gpu`, `@requires-os:linux`,
`@requires-engine:lemonade`). It has no flaky expectations row, so a route
regression fails the lane. The other direct-route serves, `serve-07` and
`serve-08`, have no row either, so they fail the lane too.

The daemon's Lemonade contracts in
[telemetry_contract.rs](../crates/rocm-dash-daemon/tests/telemetry_contract.rs)
hold observation time during singleton-to-multiple-model transitions. The first
multi-model snapshot must clear both the rate and its observation metadata;
natural expiry cannot satisfy that assertion. Independent endpoints must overlap
while each endpoint checks health before fetching stats. Health failures include
endpoint context, and an unavailable external endpoint removes its rows without
a grace period. A never-seen endpoint remains quiet when nothing answers,
which means a refused connection or a timeout (Windows hangs on a closed local
port instead of refusing). A never-seen endpoint that answers with an error
status or a broken body warns.

The dashboard scenarios in
[dash.feature](../tests/e2e-cucumber/features/dash.feature) include:

- `dash-lemonade-external-protocol-discovery`: a Lemonade protocol fixture on an
  isolated non-default port, with multiple loaded models and no managed records.
  The real CLI, embedded daemon, and TUI must discover it, show unknown
  throughput for each model, report installation truthfully, and exclude it from
  Services lifecycle targets. Pressing stop and restart must leave no approval
  prompt and start no job, and the models stay displayed. Twice, after those
  keys and after dashboard quit, one step asserts that no managed record exists
  and that the fixture saw no request other than a `GET` of its health or stats
  route. The fixture is an in-process thread, so the dashboard cannot stop it;
  the request log is what catches a load, unload, or stop sent to the external
  server.
- `dash-lemonade-external-protocol-transitions`: loaded-model changes and endpoint
  unavailability must update the dashboard, rather than retain false serving
  claims. One remaining model shows its throughput, an empty or unreachable
  server shows no models, and a reload restores both.
- `dash-lemonade-managed-inference-journey`: a GPU-gated real Lemonade serve and
  inference followed by dashboard observation. It has no row in
  [expectations.toml](../tests/e2e-cucumber/expectations.toml), so it is an
  expected pass on every Linux Lemonade lane that runs it, and a failure of its
  serve, dashboard, instance detail, or post-quit inference checks fails that
  lane. The model must appear as a full row in Observe, and its instance detail
  must show it READY on the port it was served on. This is real engine
  acceptance; the protocol fixtures do not prove GPU inference or engine
  installation. It does not gate the "Lemonade — managed runtime installed"
  wording.
  Unit tests gate that wording instead:
  `managed_installed_verdict_follows_detect_result` in
  [dash.rs](../apps/rocm/src/dash.rs), and the engine pane glyph and verdict
  tests in [pane.rs](../crates/rocm-dash-tui/src/ui/tabs/pane.rs). No other
  scenario shows the installed state through a real Detect without a serve.
  `dash-lemonade-external-protocol-discovery` and
  `dash-lemonade-external-protocol-transitions` show only the not-installed
  state.

`dash-07` also covers the positive half of the ownership rule. With a live
managed service, the Services overlay lists it with its port, and the stop key
stages an approval prompt that names it. The scenario declines the prompt, so
nothing is stopped.

The isolated dashboard scenarios turn Lemonade discovery off unless a scenario
sets it, so a Lemonade server running on the default port of a self-hosted
runner cannot add rows or warnings. The two external protocol scenarios turn it
on with their own host and port. None of them exercises the unset-key default,
which a unit test in `apps/rocm` covers.

`runtime-lemonade-backend-alignment-reported` tests the advice the direct
serving error gives for a missing `llama-server`, `rocm engines install lemonade
--reinstall`. It installs Lemonade, deletes the selected backend's `llama-server`
(asserting it was there and is gone), reinstalls, and requires the file to be
back. It needs a GPU and a real backend download, and it is tagged
`@requires-os:windows` and `@nightly`, so it runs only on the Windows nightly GPU
lane. The Linux direct route, where the direct serving error mostly fires, is not
exercised by it. Only the selected backend's binary is deleted; a general
damaged-runtime repair is not tested.

`dash-lemonade-external-protocol-transitions` also requires the `last req tok/s`
legend next to the single remaining model's rate. The Instances table and detail
labels are covered by `table_labels_a_last_request_rate_and_only_then` in
[instances.rs](../crates/rocm-dash-tui/src/ui/tabs/instances.rs) and
`detail_names_a_last_request_rate` in
[instance_detail.rs](../crates/rocm-dash-tui/src/ui/instance_detail.rs). That such a rate
is not counted as live throughput is covered by unit tests:
`node_efficiency_leaves_out_a_last_request_rate` in
[efficiency.rs](../crates/rocm-dash-core/src/efficiency.rs),
`home_heroes_leave_out_a_last_request_rate` in
[home.rs](../crates/rocm-dash-tui/src/ui/tabs/home.rs),
`observe_heroes_leave_out_a_last_request_rate` in
[observe.rs](../crates/rocm-dash-tui/src/ui/tabs/observe.rs) and
`instance_tools_carry_the_last_request_flag` in
[snapshot.rs](../crates/rocm-dash-tui/src/agent/snapshot.rs).
The daemon's two IPv6 contract tests in
[telemetry_contract.rs](../crates/rocm-dash-daemon/tests/telemetry_contract.rs) fail
when the machine cannot bind an IPv6 loopback address, since they are the only cover
for the `::` to `::1` mapping; set `ROCM_TEST_NO_IPV6=1` on a machine that has none,
and they report that they did not run.

A direct llama-server serve on a non-ROCm GPU backend logs that Lemonade is
serving on it only after the server is ready. `a_direct_serve_that_never_becomes_ready_does_not_log_that_it_is_serving`
and the `NotReady` case of `direct_server_step_failure_stops_the_child_and_marks_state_failed`
in [direct_llama.rs](../engines/lemonade/src/direct_llama.rs) assert the log and the failed
state together; both are Linux-only unit tests.

A known external Lemonade endpoint that starts answering 401 or 403 on a
scrape-only tick is reported on that tick, not at the next discovery tick
(`lemonade_scrape_only_tick_warns_when_a_known_external_endpoint_requires_credentials`
in [telemetry_contract.rs](../crates/rocm-dash-daemon/tests/telemetry_contract.rs)).

Resolving a split (sharded) GGUF to its first shard, and preferring a complete set
over an older partial download, have no Gherkin scenario. They need a real
multi-shard checkpoint (several GiB) or a staged Lemonade runtime that the harness
cannot fabricate. The unit tests in
[direct_llama.rs](../engines/lemonade/src/direct_llama.rs) cover them
(`parse_gguf_shard`, `first_shard_of_complete_set`, `is_incomplete_shard_set`).

The Linux fallback from a failed Lemonade router load to direct serving has no
Gherkin scenario: forcing the router to reject a model needs a real `lemond`
failure that no safe, deterministic e2e hook produces. Unit tests in
[lib.rs](../engines/lemonade/src/lib.rs) and
[router_serve.rs](../engines/lemonade/src/router_serve.rs) cover it, asserting the
result and the state together: `router_load_failure_falls_back_to_the_selected_gpu_llama_server`
(llama-server arguments, final state, and the logged line naming the backend and
saying it is not ROCm), `only_a_router_load_failure_may_fall_back_and_only_on_linux`,
`fallback_never_serves_through_a_missing_or_cpu_backend`, and
`only_a_load_or_verification_failure_is_eligible_for_direct_fallback`. The
`serve-lemonade-complex-registered-inference` scenario remains the real-hardware
check of the router route.

Unit tests in `rocm-dash-tui` cover the dashboard side of these scenarios. A
Services selection that outlives its row is clamped. A staged approval whose
target disappears is dropped, and the next key is handled as a normal key. The
engine pane shows the check or dot glyph for installed and not-installed
status. The `rocm dash --help` test asserts that Lemonade discovery is scoped to
Linux and WSL.

Run the ordinary applicability-aware suite with `cargo xtask e2e`. For focused
protocol regression development on Linux or WSL:

```bash
cargo xtask e2e -- -n 'External Lemonade protocol'
```

Cucumber name filtering bypasses the harness's custom applicability/expectation
filter. Use it only for scenarios applicable to the local host. Do not force
GPU-gated scenarios through a name filter on a GPU-less machine. Run the real
serving journeys through the normal GPU lane selection.

A green local unit or protocol-fixture run does not clear the existing flaky
Linux serving expectations in
[expectations.toml](../tests/e2e-cucumber/expectations.toml). Removing one requires
verification of that same real serving scenario on suitable hardware. Report
GPU checks that could not run, and do not treat an installed version or a startup
message as proof that inference works.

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

## Remote control-channel checks

`rocm remote` drives `ssh`, `scp`, and the remote machine's own tooling. Its unit
tests use a scripted stand-in, which proves control flow but assumes those tools
behave a certain way. Two scripts check that assumption against a real OpenSSH
server in a container — no GPU, no ROCm, no tailnet, since the remote's `rocm`
and `tailscale` are stand-ins:

```bash
tests/remote-ssh/run.sh       # the tools and their contracts
tests/remote-ssh/run-e2e.sh   # the real binary, end to end
```

`run.sh` covers argument handling, exit-code propagation, delivering a
credential on stdin, file copy, batch-mode refusal, that withdrawing a
published endpoint actually removes it, and the shape Tailscale Funnel takes in
the serve config — including that a port Funnel cannot serve is refused.

`run-e2e.sh` runs the built `rocm` through the whole flow — discover, probe,
serve, publish, reconcile status, re-publish after an out-of-band withdrawal,
tear down, and refuse to publish over a Funnel-exposed port — and needs
`cargo build -p rocm` first. It does not prove the endpoint carries traffic;
that needs a real two-node tailnet.

`remote-17` to `remote-22` cover what happens to a refused session record
without a second machine: they plant the record on disk and check that
`rocm remote status` counts it instead of reporting no sessions, that
`rocm remote stop` names it and leaves it in place, that a record filed
under another session's name is refused, that `rocm remote serve` over a
refused record names it instead of offering `stop`, and that
`rocm remote stop` with a name matching both a usable and a refused record
stops nothing and names both, whether the name is the short target name or the
full peer name. `uninstall-18`
(`features/uninstall.feature`) checks that a dry-run uninstall names a refused
record. All of these run on every lane. The refusals of records and session
directories owned by another user are unit-tested only, because a scenario
cannot create a file another user owns without privileges.

The `rocm remote` cucumber scenarios that need a second machine carry
`@requires-docker` and run only when `E2E_INCLUDE_DOCKER=1`, which the
GitHub-hosted `E2E tests` lane sets. A working daemon alone is not enough — the
self-hosted GPU runners have one but cannot reach the package mirror the fixture
image builds from, so they skip those scenarios. Among them, `remote-16` rewrites
a recorded session so its remote command would also create a marker file on the
container, and asserts that `rocm remote status` refuses the record, says why,
counts it as refused rather than reporting no sessions, and that the marker never
appears; `remote-10` also checks the sessions directory
is left owner-only. To run them locally:

```bash
E2E_INCLUDE_DOCKER=1 cargo xtask e2e
```

On a network that intercepts TLS, point the container's package manager at
plain-HTTP mirrors:

```bash
export ROCM_TEST_APK_REPOS="--repository http://dl-cdn.alpinelinux.org/alpine/v3.20/main \
  --repository http://dl-cdn.alpinelinux.org/alpine/v3.20/community"
```

## E2E runs that test nothing fail

`cargo xtask e2e` fails a run whose result could not mean anything, instead of
reporting it green:

- before any scenario runs, when the capability probe could not read the binary
  under test: `rocm examine` or `rocm engines list` could not be started (check
  `ROCM_CLI_BINARY`), or could not be waited on, exited non-zero, printed
  nothing, was still running after `E2E_PROBE_TIMEOUT_SECS` (whole seconds ≥ 1;
  anything else uses 120), or exited but left its output open. The post-run
  version probe (`collect_versions`) uses the same deadline but fails quietly,
  only blanking the version columns, and does not refuse the run;
- after the run, when no scenario executed, which includes a
  `cargo xtask e2e -- -n <regex>` whose regex matches no scenario name. The
  reason is written into `platform.json`, so `cargo xtask e2e-report` shows that
  lane as FAIL with the reason under "Needs attention: platforms", in both its
  markdown summary and its HTML report.

`E2E_EXPECT_GPU` declares whether the host has a GPU. With `1`, the run also
fails before any scenario if the probe found no usable AMD GPU, and after the
run if no `@requires-gpu` (or `@requires-multi-gpu`) scenario executed. GPU
scenarios the run's own configuration leaves out (`@nightly`, `@merge-queue`,
or anything outside an `E2E_ONLY_LIFECYCLE` selection) still count as resolved
but never as executed, so `E2E_EXPECT_GPU=1` with `E2E_ONLY_LIFECYCLE=1` and no
GPU scenario selected fails by design. With `0`, it only notes that GPU
scenarios are not applicable (and that the declaration is stale if a GPU is
found). Unset, as on a local run, it makes no GPU claim. Every self-hosted CI
lane sets it; see "Lane verdict" in the [E2E README](../tests/e2e-cucumber/README.md)
and the Platforms table in [ci-hardware-testing.md](ci-hardware-testing.md). The
checks are unit-tested in [lane_verdict.rs](../tests/e2e-cucumber/src/lane_verdict.rs)
and, for each way a probe can fail, in
[capability.rs](../tests/e2e-cucumber/src/capability.rs):

```bash
cargo test -p e2e-cucumber --lib lane_verdict
cargo test -p e2e-cucumber --lib capability::tests
cargo test -p xtask every_self_hosted_lane_declares_whether_it_has_a_gpu
```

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
`MANIFEST.md`, `CONTRIBUTING.md`, `docs/ci-hardware-testing.md`,
`tests/e2e-cucumber/README.md`). A changed file under a `proptest-regressions`
directory adds `xtask`, which holds the proptest seed guard and which no other
crate depends on. The selection is then widened by the files tests read from outside their crate
(`CROSS_CRATE_READS`, described under [Pre-push hook scope](#pre-push-hook-scope)):
any Rust file adds `xtask`, `docs/` and `skills/` add `rocm` and `xtask`, and
`README.md` adds `rocm`, `rocm-core` and `xtask` (`rocm-core` holds the
quantization cap the README prints), so a pull request that edits only a doc
still runs the tests that read it. On `main` and in the merge queue the full
workspace always runs.

Before any of that, the `changes` job decides which jobs run at all. It sorts
the changed files into path categories (`rust`, `heavy`, `lint`, `tpn`, `docs`,
`skills`, and `serve` for the GPU lanes) defined once in the
[classify-changes](../.github/actions/classify-changes/action.yml) action, which
both [ci.yml](../.github/workflows/ci.yml) and
[e2e-selfhosted.yml](../.github/workflows/e2e-selfhosted.yml) use. A job gated on
a category skips when the pull request touches nothing in it. A changed file that
no category names, and that is not in the action's `inert` list (files no gated
job reads, such as `CODE_OF_CONDUCT.md` or the issue templates), turns every
category on and prints a notice naming the file, so a new kind of file runs the
full suite until someone adds it to the categories whose jobs read it. Off pull
requests every category is on. `affected` is a CI optimization
that also narrows the local pre-push hooks (next section).

### Pre-push hook scope

The pre-push hooks `cargo-clippy`, `cargo-clippy-e2e` and `cargo-test` in
[.pre-commit-config.yaml](../.pre-commit-config.yaml) run through `cargo xtask pre-push-check`
([prepush.rs](../xtask/src/prepush.rs)), which applies the same selection to the range being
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
`xtask` (its contract tests scan every source file), `docs/` and `skills/` also select
`rocm` and `xtask` (the advised-commands test reads them and `rocm` compiles in the assistant
skill), `README.md` also selects those two and `rocm-core`
(`the_readme_spells_the_probe_cap_as_the_constant_sets_it` holds the README's
quantization-cap figure to `MAX_PROBED_QUANTIZATIONS`),
`skills/rocm-doctor/` also selects `e2e-cucumber` (its `skill_reference` test parses the
skill's catalog table; CI runs that test in the `test` job's `cargo nextest` over the selection
and in the `windows-debug` job's `cargo test --workspace --all-targets`, whose steps run when the
`heavy` category matches, as every `skills/` change does, while the hook's `test`
step never tests `e2e-cucumber`, so in the hook this entry only adds the two clippy steps), and the
e2e PowerShell fixture also selects `rocm-core` (its tests `include_str!` it), and the e2e
Lemonade install steps and serving steps also select `rocm-engine-lemonade` (its
`alignment_record` tests `include_str!` them to check that the record's file name and the reinstall
command they hard-code still match the engine's). The table is `CROSS_CRATE_READS` in
[cross_crate_reads.rs](../xtask/src/cross_crate_reads.rs), and a unit test scans the workspace for
`include_str!`, `include_bytes!`, manifest-relative reads and `repo_root().join("...")` calls in
code (not in comments or string literals) that leave their crate and fails unless each one is
covered both by the table and by the `rust` category of the `changes` job (so the job that runs
the reader is not skipped), and fails on a path Windows resolves differently (a component ending
in `.` or a space), so a new cross-crate read cannot be added without a decision. A second test
holds every table entry to that `rust` category.
The scan has limits. A path held in a const (`.github/scripts/gpu-preflight.sh`, read through
`SHARED_PREFLIGHT`) is not seen at all; the per-glob sample test pins that file's glob and checks
the glob is there, not that a test reads the file (the `.github/scripts/**` glob is also held
by the literal reads of `settle-e2e-lanes.sh`). And a read whose path is
written out (an `include_str!` literal, a `CARGO_MANIFEST_DIR` chain ending in literal
`.join("...")` segments, or `repo_root().join("...")` with a literal path) is checked file by
file, but a test that derives the repo root in one place and joins the rest elsewhere (the result
of xtask's `repo_root()` helper stored and joined later, or joined with a computed path) is only
recorded as reading through the root. For that case the test checks that the crate is a declared reader, not which files
it reads, so a test that starts reading a new kind of file of another crate needs its
`CROSS_CRATE_READS` entry added by hand.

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

### Pass stamps

A step that already passed on this exact content is skipped. After a step passes (its cargo
command exits 0 and, for `test`, the tests left nothing in their work dir),
[prepush_stamp.rs](../xtask/src/prepush_stamp.rs) records a stamp, and the next run of the same step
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
logic and the stamps are unit-tested in [prepush.rs](../xtask/src/prepush.rs) and
[prepush_stamp.rs](../xtask/src/prepush_stamp.rs); as dev tooling, with no change to
what the `rocm` binary does, it has no Gherkin scenario.

The smoke path is the cross-platform local no-fallback acceptance surface. It
uses an isolated config/data/cache root, does not install TheRock wheels, does
not require a managed runtime, and verifies:

- first-run examine and engine inventory state
- telemetry-off config behavior
- GPU-required recipe planning for `tiny-gpt2`
- exact-runtime rejection for `rocm engines install` before any runtime exists
- direct vLLM adapter and `rocm serve` CPU policy rejection
- GPU-required paths fail loudly instead of silently falling back
- no first-run pip cache or runtime registry is created

Build the platform-native release artifact:

```bash
python scripts/build_single_exe_release.py standalone
```

On Windows this writes `.rocm-work/standalone-release/rocm.exe`; on Linux it
writes `.rocm-work/standalone-release/rocm`. The artifact is the rocm-cli binary
itself, not a self-extracting launcher and not a model bundle. Running it with
no arguments opens the normal rocm-cli launcher; choose "Set up this system"
there to run first-time setup (it does not open automatically).

rocm-cli ships native per-OS binaries; there is no cross-OS universal binary.
Build and test the binary natively on each supported target (native Windows,
Ubuntu/Fedora on WSL, and Linux on server/bare-metal):

```bash
cargo build --workspace --release
cargo test --workspace
```

On WSL/Linux, build and run the native Linux binary directly. The examine
output on WSL must include `os: linux` and `wsl: true`, and must not include
`os: windows`.

Use isolated `ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR`, and
`ROCM_CLI_CACHE_DIR` roots for smoke tests, then delete those roots after the
test so the user's real `.rocm` state stays clean.

Focused examine guidance coverage:

```bash
cargo test -p rocm-core examine_render
cargo test -p rocm-core managed_sdk_probe
cargo test -p rocm --bin rocm examine_runtime_state_reports_ambiguous_default_runtime_id
cargo test -p rocm --bin rocm engine_runtime_selection_rejects_ambiguous_default_runtime_id
cargo test -p rocm --bin rocm permissions_
```

Self-hosted GPU CI smoke is intentionally non-mutating. The self-hosted jobs build
the workspace, runs `rocm examine`, then runs `detect` and `capabilities` for
all first-party engine adapters: Lemonade and vLLM.
Live serving acceptance remains separate because it needs engine-specific
runtime installs, model artifacts, and supported upstream GPU targets.

WSL live examine sanity after building with a Linux target directory:

```bash
export CARGO_TARGET_DIR=/home/user/.cache/rocm-cli-target
cargo build --workspace
rocm examine
```

Expected WSL fields when a managed TheRock runtime is registered and ROCDXG is
ready:

- `detected_gfx_target: gfxNNNN` from sysfs, PATH ROCm tools, or the managed
  TheRock SDK tool path recorded in the runtime registry
- `compatible_therock_family: ...`
- `active_runtime_status: ready`, `unset`, `missing_manifest`, or
  `ambiguous_runtime_id`
- if ambiguous, `active_runtime_matches` plus the exact
  `rocm runtimes activate <runtime_key>` action

Ambiguous runtime selectors should also fail before engine install or serve
launches:

```bash
rocm engines install vllm
rocm serve qwen --engine vllm --managed
```

On a host where `default_runtime_id` matches multiple registered runtime keys,
both commands should report the matching runtime keys and ask for
`rocm runtimes activate <runtime_key>` or an explicit runtime key.

Focused TheRock metadata cache coverage:

```bash
cargo test -p rocm --bin rocm metadata_cache
cargo test -p rocm --bin rocm metadata_signature_verification_accepts_generated_key_and_rejects_tamper
cargo test -p rocm --bin rocm http_header_value
rocm install sdk --channel release --format wheel --dry-run
```

## TheRock SDK Install Test

The live SDK acceptance test creates an isolated test root under `target/`, creates a local bootstrap Python venv, runs:

```bash
rocm install sdk --channel release --format wheel --yes
```

`--yes` approves replacing whatever managed runtime is currently the active
default without prompting, which keeps the command non-interactive when the test
root is reused across runs (a root with no active default runtime never
prompts). The gate is not scoped to the family or channel being installed, so
`--yes` is needed on a reused root even when the install targets a family that
root has never held. It matches the invocation in
`scripts/therock_sdk_install_test.py`.

`--yes` is used here because this test also wants the second approval it
carries: installing required system packages with `sudo`. When all you need is
to clear the active-default gate — the usual case for a script or a CI job —
pass the narrower `--approve-replacing-active-default` instead. That is the flag
the refusal message itself recommends, and the only one ROCm CLI's own
terminal-less surfaces pass. Without either flag, the same command on a reused
root prompts when a terminal is attached and fails outright when one is not; the
failure names the flag to add, so read the message before treating it as a
regression. Check both routes by hand after changing the gate:

```bash
rocm install sdk --channel release --format wheel --approve-replacing-active-default
rocm install sdk --channel release --format wheel < /dev/null   # expect the refusal
```

The preview path is unaffected: `--dry-run` returns before the gate is
consulted, so `rocm install sdk --channel release --format wheel --dry-run`
never prompts and never refuses, whatever the active default is.

The preview also prepares no Python. On a host with no usable Python, a real
install downloads a managed `uv`, has it install Python, and saves that Python's
path in the config; `--dry-run` instead prints a `python_note:` line saying so
and does not prepare Python or save a Python path. Scenario `runtime-23` checks
the note against the state it left: a recording `uv` standing in for the download
was never run (that log is the evidence; no network is involved), and there is no
managed-tools folder and no saved config. It also looks for a tool archive in its
own cache folder, but only as a backstop: the stand-in `uv` is returned before a
download could start. The printed `command:` line then shows
`uv venv --python 3.12 ...` (a version, because no interpreter path exists yet),
so it is not copy-pasteable verbatim: `uv` resolves `3.12` itself, and on a host
with a different Python 3.12 it can choose that one rather than the managed one
a real install prepares. That scenario is a canonical-layout preview, pinned to
an earlier ROCm 7 release because an unpinned install now reads the newest layout.

A preview of a ROCm 10 or newer wheel (a `--version` pin of 10 or later, a
nightly built since 2026-08-23, or any install with no pin, which now reads that
layout) is held to the same rule, and never fetches `uv` either. On that layout `uv pip compile`
is the one step that chooses the `torch` and `torchvision` versions within the
series the vLLM discover table pairs for that line (the CLI picks the ROCm
version, the torchaudio pin and that series bound), so the preview runs a `uv`
that is already there (the one `ROCM_CLI_UV_BINARY` names, or the managed copy a
previous install left) and, with none, stops before that step. It then prints
what needs no `uv` (the ROCm version, the torchaudio pin, the requirements `uv`
would be asked about), marks `target`, `runtime_key`, `package_specs`, `command`
and `manifest` as `not resolved by this preview`, and says why in a
`resolution_note:` line and a progress line, in the voice of `python_note:`. It
cannot say whether the published stack installs together either. A real install
and `rocm update` still fetch `uv` as before, and a preview made after either
has run is the complete plan. Scenario `runtime-28` checks the note against the
state it left on a host with no `uv`: no managed-tools folder, no tool archive in
its own cache folder (here the real detector, since no stand-in `uv` is named),
no saved config, and no `torch` or `torchvision` version anywhere in the output.
`runtime-27` is the other polarity: with a `uv` present (the recording stand-in,
which answers `uv pip compile` with the fixture's four pins, drains its stdin
under `FAKE_UV_DRAIN_STDIN`, and logs its arguments under `FAKE_UV_LOG`), the
preview runs it exactly once, for the compile, and prints the resolved plan. The
`therock-next` scenarios that print resolved package specs start from `And a uv
is already installed`, which installs the managed `uv` into the scenario's data
folder the way a real install would have.

The decision is unit-tested on every platform, Windows included
(`the_version_step_is_decided_by_layout_access_and_a_present_uv_alone` in
[uv_access.rs](../apps/rocm/src/therock/resolve/uv_access.rs): the state matrix of
both layouts, a preview or an install, and a `uv` present or not), as are the
plan's whole text and its key order against a resolved plan's
(`the_plan_a_preview_without_uv_prints_is_exactly_this` and
`a_resolved_and_an_unresolved_plan_print_the_same_keys` in
[wheel.rs](../apps/rocm/src/therock/resolve/wheel.rs)). On Unix,
`a_preview_never_acquires_uv_and_a_real_resolution_still_does` there runs the
real resolution against a served index and a stand-in `uv`, counting what each
row looked for, acquired and ran. What no test reaches without the network is the
real download a real install makes when no `uv` is installed, and that the public
entry points a real install and `rocm update` call pass `UvAccess::Acquire`: the
first is a network call, and the second is held only by the types (those entry
points return a resolved plan and refuse the unresolved one) and by the lanes
that install a ROCm 10 runtime for real.

Which source an install reads is covered by the `therock-next` scenarios against
loopback fixtures served through the trust gate (the
`ROCM_CLI_THEROCK_*_BASE` variables, see [release-trust.md](release-trust.md)).
`therock-next-01` is the default (an unpinned release install reads the newest
layout) and `therock-next-16` its other half (a pin to an earlier ROCm 7 release
reads the canonical stream); `therock-next-17` refuses a group family with no
pin and then runs the earlier-release pin the refusal names; `therock-next-18`
and `therock-next-19` are the same two shapes for a tarball install;
`therock-next-20` to `therock-next-22` are the nightly channel: no pin reads the
newest layout at its newest build that has PyTorch wheels, and a build date on
either side of the 2026-08-22/2026-08-23 boundary reads the stream that holds
it; `therock-next-23` is the tarball refusal for a nightly pin before that
boundary, run together with the wheel install it points to.
`therock-next-24` reads a tarball catalog through `HTTP_PROXY`: the catalog is
named by a host that resolves nowhere, so the preview succeeds only by asking the
proxy the fixture server plays (the transfer itself is covered by
`download_goes_through_the_configured_proxy` in
[download.rs](../crates/rocm-core/src/download.rs)). `update-11` holds
that an update installs from the layout its runtime recorded: a runtime of the
earlier release stream recorded with only a family label still updates, instead
of being refused for an exact arch. The live counterparts, which resolve the real indexes and so run on
gated lanes, are `runtime-08` and `runtime-31` (nightly, `@nightly` lane) and
`runtime-09` and `runtime-32` (release, `@requires-gfx-target`: they need a
detected GPU target). The routing rule
itself, `layout_serving`, is a table of every request shape on both channels in
[source.rs](../apps/rocm/src/therock/source.rs), including the boundary dates.
The paced tarball download in `download-progress-01` reads the newest layout's
catalog with an exact arch for the same reason.

The preview does not announce a Python the install would refuse either, and it
prints nothing that predicts what a real install would do on a path that ends in
a refusal. With `ROCM_CLI_MANAGED_PYTHON_VERSION` naming a version that reads as
a wheel tag other than the layout's (`3.13`, `3.13t`, `cpython-3.13` or
`cpython@3.13` for the canonical cp312 layout), and with managed Python disabled
by `ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP`, the preview fails with the
install's own message after stating only what it found (for example that the
`PATH` Python is not usable); the single line saying a real install would
prepare a managed Python appears only for a decision that passed both checks.
Scenarios `runtime-24` (the `3.13` refusal) and `runtime-25` (policy refusal with
an unusable `PATH` Python) check this on the whole output. A version whose tag
cannot be read off its name (`pypy@3.10`, a range) is announced as unchecked: the
note and the progress line say its tag cannot be checked until it is installed.
The scenarios run on Linux. The preview's decision (what a host with no usable
Python is told, which managed version is announced or refused, what the
bootstrap policy does) is unit-tested on every platform, including the Windows
CI job, by `a_dry_run_decides_from_an_injected_environment_on_every_platform`:
it hands `python_for_install` a resolver environment that carries the policy and
finds nothing, so it needs no interpreter. What stays Unix-only is the search
order and the interpreter probes, whose stand-ins are shell scripts as in the
other resolver tests, and no end-to-end run covers the Windows preview, so the
Windows search order (`python`, `python3`, `py` with `PATHEXT`) is not covered
by any test.
`rocm install sdk --python-version` is covered by scenarios `runtime-29` (a ROCm
10 preview plans the requested Python and its wheel tag, and not 3.14) and
`runtime-30` (a version the canonical layout is not published for is refused,
preparing nothing; the ROCm 10 refusal is unit-tested only). The rest is unit-tested in [python.rs](../apps/rocm/src/therock/python.rs):
`python_version_is_a_choice_among_the_layouts_published_pythons` is the matrix of
layout against requested version, and
`a_recorded_wheel_tag_maps_back_to_the_requirement_it_came_from` is what lets an
update keep a runtime's Python. That a ROCm 10 runtime on another Python skips the vLLM
auto-install is `auto_install_skips_vllm_on_an_sdk_moved_off_its_python` in
[runtime_install_finalize.rs](../apps/rocm/src/runtime_install_finalize.rs), and that a ROCm 7 runtime never does (whatever `--python-version` it was given) is `recorded_python_version_is_only_reported_for_a_rocm_10_runtime` in [update.rs](../apps/rocm/src/therock/update.rs); a tarball install refusing the flag is `python_version_is_refused_for_a_tarball_install` in [therock.rs](../apps/rocm/src/therock.rs). A real
install and an update on a non-default Python are not covered by a scenario: they
need a ROCm 10 SDK download.
`a_dry_runs_whole_python_output_follows_one_decision_in_every_state` in
[python.rs](../apps/rocm/src/therock/python.rs) is the state matrix: every
combination of `PATH` Python (usable, unusable, absent), saved Python (usable,
unusable, absent), bootstrap policy (enabled, disabled) and version override
(default, accepted, unreadable, refused tag), each asserting the complete
progress output and that `uv` was not run and no file was written. Beside it are
`a_dry_run_with_no_usable_python_prepares_nothing`,
`a_dry_run_refuses_a_managed_python_version_the_install_would_refuse` and
`a_dry_run_reads_every_spelling_of_a_managed_python_version_the_same_way`. The
preview does still write its package-index cache under the cache folder.
The `update_check` tool and the plain `rocm update` check (no `--apply`) are not
previews in this sense: on a ROCm 10 or newer runtime they resolve with `uv` and
can fetch it. They prepare no Python, though (see `update-09` and `update-10`).

Then it verifies:

- runtime manifest metadata
- localized pip cache inside the selected ROCm runtime folder at
  `<install-root>/pip-cache`, including both generated managed folders and
  explicit `--prefix` folders
- the installer does not pre-create that pip cache during dry-run or setup;
  pip creates it inside the ROCm folder when packages are downloaded
- a single TheRock-index pip install plan for pinned `rocm`, `torch`, and
  `torchvision` requirements with exactly one `device-<detected-gfx-target>`
  extra (`rocm` also requests `libraries`), plus pinned `torchaudio`, and that
  the toolchain is not planned for unless asked (pass the script `--devel` to
  check the opt-in path instead, which adds `devel` to the `rocm` extras)
- on a host with no detectable AMD GPU the preview reports `device_target:
  undetermined` and renders the device extra as a placeholder; a real install
  refuses rather than falling back to every published device payload
- package selection uses the newest exact ROCm build suffix common to the SDK
  package and the PyTorch stack for the current Python/platform wheel tags
- `python -m rocm_sdk version`
- `python -m rocm_sdk targets`
- runtime-only TheRock wheel discovery through
  `rocm_sdk.find_libraries("amdhip64", "hipblas")`
- vLLM adapter discovery of the managed TheRock runtime environment

Run the full live test with auto-detected GPU family:

```bash
python scripts/therock_sdk_install_test.py --root .rocm-work/tests/therock-sdk-install --fresh
```

Run only the resolver/harness path without downloading SDK wheels:

```bash
python scripts/therock_sdk_install_test.py --root .rocm-work/tests/therock-sdk-install --dry-run --check-windows-tools
```

Verify the first-time-setup style explicit folder path without downloading SDK
wheels:

```bash
python scripts/therock_sdk_install_test.py --root .rocm-work/tests/therock-sdk-install --dry-run --prefix .rocm-work/tests/rocm-folder
```

Use a deterministic family only for developer tests that need fixed package
selection:

```bash
python scripts/therock_sdk_install_test.py --root .rocm-work/tests/therock-sdk-install --fresh --family gfx1200
```

### GPU targets with no ROCm build

Some recognized targets have no TheRock package family at all. Today that is
`gfx90c`, the Vega iGPU in Renoir, Lucienne, Cezanne and Barcelo APUs. For these
`rocm install sdk` refuses instead of resolving a family, and `rocm examine`
adds a `rocm_support` line saying the GPU is detected but unsupported.

Two things make this testable without a Ryzen 4000/5000 laptop, and both matter
when changing it:

- `gfx_target_has_no_rocm_build` in
  [gfx_target.rs](../crates/rocm-core/src/gfx_target.rs) is deliberately conjoined
  with `normalize_therock_family` returning `None`. Do not simplify it to a bare
  target-name check. Every test that drives the refusal does so by naming the
  target explicitly, and the conjunct is the only reason any of them is also
  evidence about the mapping: it is what makes the refusal stop firing once the
  mapping comes back. Were the predicate to carry its own copy of the target
  name alone, the refusal would keep firing from that copy and those tests
  would stay green across a reopened catch-all.
  `no_rocm_build_implies_no_therock_family` pins the conjunct.
- detection itself has no override — `detect_host_gfx_target` reads real sysfs
  or WMI — so no lane can fake the host half. The end-to-end coverage is
  `@id:runtime-install-sdk-refuses-unsupported-gpu-target` (`runtime-19` in
  [runtime_setup.feature](../tests/e2e-cucumber/features/runtime_setup.feature)),
  which goes through `--family gfx90c`. It runs on the ordinary E2E lane, with
  no GPU tag. The detected-GPU wording itself is covered at unit level by
  `unsupported_gpu_error_names_the_gpu_and_does_not_suggest_families` in
  [family.rs](../apps/rocm/src/therock/family.rs).

The detected-host door — the one a real Ryzen 4000/5000 laptop opens — has no
end-to-end lane at all, and that gap is stated here rather than papered over.
`runtime-19` opens the `--family` door. Do not read a green `runtime-19` as
coverage of host detection.

#### Which mutants each test actually kills

Measured on Linux with `cargo test -p rocm-core -p rocm --all-targets
--no-fail-fast` followed by `cargo xtask e2e -- -n "runtime-19"`. Re-run them
rather than trusting this list if you change either function, and confirm the
edited file really differs first: a mutant that fails to apply is
indistinguishable from one that survived.

1. **Delete the `gfx90c` arm from `normalize_therock_family`.** `runtime-19`
   goes **red** — the first `Then` fails because the dry run now succeeds,
   resolving `gfx90X-dcgpu`. Also red:
   `gfx_target_has_no_rocm_build_names_only_gfx90c`,
   `normalize_therock_family_has_no_family_for_gfx90c`,
   `examine_render_says_a_gpu_without_a_rocm_family_is_unsupported`,
   `windows_display_parser_prefers_a_supported_gpu_over_a_vega_igpu`,
   `therock::gfx90c_resolves_to_no_family_instead_of_the_datacenter_one` and
   `therock::requesting_gfx90c_by_name_fails_instead_of_installing_another_family`.
   Note `no_rocm_build_implies_no_therock_family` does *not* fail here: the
   predicate answers `false`, so the implication it asserts holds vacuously.
2. **Reduce the predicate to `normalize_therock_family(gfx).is_none()`.**
   `runtime-19` stays **green** — gfx90c still has no family, so the refusal
   still fires. Caught at unit level only, by
   `gfx_target_has_no_rocm_build_names_only_gfx90c` and
   `examine_render_omits_the_support_note_for_supported_or_missing_gpus`, which
   pin that the refusal is about gfx90c and not about every unmapped target.
3. **Reduce the predicate to the bare `starts_with("gfx90c")` check and delete
   the mapping arm.** `runtime-19` stays **green** through exactly the
   regression it exists to catch. This is the drift the conjunct forbids, and
   the only mutant `no_rocm_build_implies_no_therock_family` fires against;
   `normalize_therock_family_has_no_family_for_gfx90c`,
   `examine_render_says_a_gpu_without_a_rocm_family_is_unsupported` and
   `therock::gfx90c_resolves_to_no_family_instead_of_the_datacenter_one` go red
   with it.

Read 1 and 3 together. `runtime-19` is evidence about the mapping, but only
transitively, through the conjunct in the predicate — remove the conjunct and
the scenario stops being evidence about anything but itself. The direct
evidence about the mapping is the unit tests.

## ComfyUI TheRock GPU Acceptance

This opt-in test verifies that rocm-cli can install or reuse its managed
ComfyUI app, start it through the active TheRock ROCm runtime, reach the local
ComfyUI HTTP endpoint, report status/logs, and stop the launched process
without CPU fallback.

Run the offline harness self-test:

```bash
python scripts/comfyui_therock_gpu_test.py --self-test
```

Run the live test after first-time setup has installed and selected a managed
ROCm runtime:

```bash
python scripts/comfyui_therock_gpu_test.py
```

Run the live test with isolated rocm-cli state while reusing only the existing
managed TheRock runtime records:

```bash
python scripts/comfyui_therock_gpu_test.py --temp-state --copy-runtime-state-from %USERPROFILE%\.rocm
```

That command copies `config.json` and `runtimes/` into a temporary
`ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR`, and `ROCM_CLI_CACHE_DIR`, installs
ComfyUI in that temporary app state, then removes the temporary state after it
stops the process it started.

To reuse an already installed ComfyUI app without reinstalling dependencies:

```bash
python scripts/comfyui_therock_gpu_test.py --skip-install
```

To run a real image-generation smoke test, add `--generate-cat`. The harness
places a safetensors checkpoint in ComfyUI's checkpoint folder when needed,
submits a cat text-to-image workflow through the ComfyUI HTTP API, waits for
history completion, downloads the PNG, and rejects CPU-only device reports:

```bash
python scripts/comfyui_therock_gpu_test.py --generate-cat --output-dir .rocm-work/tests/comfyui-cat
```

The live test uses `rocm comfyui install`, `rocm comfyui start`, `rocm comfyui
status`, `rocm comfyui logs`, and `rocm comfyui stop`. It starts ComfyUI with
`--no-open-browser`, waits for `/system_stats`, verifies that
`rocm comfyui status` says `status: running`, and stops the process it started
unless `--keep-running` is set.

Manual non-TUI launch:

```bash
rocm comfyui install
rocm comfyui start
```

`rocm comfyui start` prints the local browser URL, normally
`http://127.0.0.1:8188`. It must also print `AMD GPU check: ready`; if that
check fails, rocm-cli stops instead of launching ComfyUI in CPU mode.

For WSL, run from the WSL filesystem instead of `/mnt`:

```bash
cd /home/$USER/rocm-cli-work/rocm-cli
CARGO_TARGET_DIR=/home/$USER/rocm-cli-work/target-linux cargo build -p rocm
python3 scripts/comfyui_therock_gpu_test.py \
  --rocm /home/$USER/rocm-cli-work/target-linux/debug/rocm \
  --temp-state \
  --copy-runtime-state-from /home/$USER/.rocm \
  --generate-cat
```

## ComfyUI Reinstall

`rocm comfyui install --reinstall` deletes only the top-level entries the
installed ComfyUI release shipped in its `source/` folder (as recorded when it
was installed), keeps the preserved ones (`models/`, `user/`, `output/`,
`input/`, `custom_nodes/`, `datasets/`, `extra_model_paths.yaml`), renames an
entry of the user's that the new release starts shipping (`set aside:`) and
leaves anything else in place. An install from before that record replaces
the entries named like the new release's code and lists them (`replaced:`).
It leaves the install untouched when the new source cannot be obtained or is
not a ComfyUI release, or when ComfyUI is found running just before the swap;
`start` refuses a folder whose swap was interrupted or stopped part-way, and
the command it names finishes it. The swap is unit-tested directly, without a
fake Python. Most of those tests also run on Windows: stopping the swap before
each filesystem change in turn and checking that a re-run converges (with and
without an entry to set aside), unknown entries and `datasets/` left in place,
an unreadable or malformed release record or swap marker, an entry that
cannot be removed, the copy taken when the release cannot be renamed into
place across filesystems, `main.py` removed first and moved in last, a
release without `main.py` refused before an existing install changes, and the
`replaced:` list of an install with no record staying complete when its swap
is interrupted at any step. The symlink tests (symlinked model folders, links
inside them, loops, dangling links, copying links without following them), the
inode/ctime test and a copy that fails part-way are Unix-only; the retry while
another program holds a file and names that differ only in case are
Windows-only:

```bash
cargo test -p rocm --bin rocm comfyui::source_swap
cargo test -p rocm --bin rocm comfyui::install
cargo test -p rocm --bin rocm comfyui::tests
```

The last two filters cover the install-level tests: `reinstall_*`,
`install_after_an_interrupted_reinstall_finishes_it`,
`start_refuses_an_interrupted_reinstall_until_install_finishes_it`,
`a_reinstall_that_*`, `a_reinstall_proceeds_over_an_unreadable_saved_state`,
`a_failure_after_the_swap_names_what_it_replaced`,
`only_an_install_that_put_new_code_in_place_names_the_command_that_finishes_it`,
`swap_changes_summary_names_what_was_replaced_and_set_aside`,
`a_plain_install_is_not_refused_while_comfyui_runs`,
`plain_install_dry_run_previews_no_reinstall`,
`a_refusal_just_before_the_swap_changes_nothing` and `chat_status_answer_*`. The
second filter (`comfyui::install`) holds all of them except
`start_refuses_an_interrupted_reinstall_until_install_finishes_it` and
`chat_status_answer_*`, which span `start`, `status` and `install` and stay under
the third (`comfyui::tests`), with the fixtures both share.
The running guard is tested against a ComfyUI answering on its port
(`running`) and one whose process is up but whose port is not answering yet
(`starting`).

The e2e scenarios `comfyui-05` to `comfyui-13`
([comfyui.feature](../tests/e2e-cucumber/features/comfyui.feature), no GPU;
only `comfyui-08`, `-11` and `-12` stay Linux-only, the rest also run on
Windows) cover the same through the built binary: what is kept, replaced and left
in place (also when the saved run state is unreadable), a failed download, the
dry run, a reinstall refused while ComfyUI runs (which the dry run says
first, and which is refused before anything is downloaded), `start` refusing a half-replaced folder until the command it names is
run, the answer to a plain-words status question
(`rocm "what is the comfyui status"`) while ComfyUI starts and while a
reinstall is unfinished, a folder of the user's set aside when the new release
ships one of the same name, a reinstall that fails after the swap naming
what it replaced and the command that finishes it, a ComfyUI started while
the reinstall downloads, which the check just before the swap refuses, and a
download that is not a ComfyUI release, which is neither installed nor kept:

```bash
cargo xtask e2e -- -n "comfyui-(0[5-9]|1[0-3])"
```

`-n` bypasses the suite's applicability resolver, so the `@requires-os:linux`
gate is not applied: run it only on Linux.

`comfyui-20` and `comfyui-21` cover what `status`, the plain-words status
answer, `logs` and `stop` do when rocm-cli's saved record of the ComfyUI it
started (`apps/comfyui/state/running.json` under the data directory) is
truncated, so it cannot be parsed. `status` and the answer say the running
state is unknown and name the file; `logs` still shows the run log, which
`comfyui-20` plants where `start` writes it: beside the install's `source`
folder under the runtime. With nothing answering on ComfyUI's default address
(`comfyui-20`), `status` advises `rocm comfyui stop`, and that command, run as
printed, moves the record aside to `running.json.unreadable` without stopping
any process, after which `status` no longer reports it. With
something answering there (`comfyui-21`, a listener the scenario holds),
`status` advises stopping it first, and `stop` keeps the record, says only that
address was checked and exits non-zero; once the listener is gone the same
`stop` goes through. `comfyui-21` and `comfyui-22` also ask the assistant about
ComfyUI with no assistant model running, so the chat answers from its own
read-only `comfyui status` call; its "ROCm CLI summary" must say `Running:
unknown` with the reason over the unparseable record, and `Running: running
(not started by rocm-cli)` with no record while something answers there. All
three scenarios point the default address at a port they
choose through `ROCM_CLI_COMFYUI_DEFAULT_ADDRESS_PORT_OVERRIDE`, which only an
`e2e-test-hooks` build reads (see [release-trust.md](release-trust.md)), so a
ComfyUI the host runs itself cannot change the outcome. No GPU is needed. The
unit tests `status_over_an_unreadable_record_*`,
`chat_status_answer_over_an_unreadable_record_*`,
`logs_over_an_unreadable_record_*` (including a start log beside the
install's `source` folder under the runtime),
`logs_with_a_saved_record_also_show_an_older_start_log_in_the_runtime_folder`,
`stop_sets_an_unreadable_record_aside_and_stops_no_process` and
`stop_over_an_unreadable_record_keeps_it_while_something_answers` cover the
same over an empty record too (the last also the record moved aside by hand);
`stop_reports_an_unreadable_record_it_cannot_move_aside` a record `stop` cannot
move; `stop_over_an_unreadable_record_already_moved_says_so_and_succeeds` a
second `stop` racing the first;
`only_a_record_that_cannot_be_parsed_counts_as_unreadable`,
`something_other_than_a_file_at_the_record_is_an_error_not_no_record`, the
Unix-only `a_dangling_link_at_the_record_is_an_error_not_no_record`,
`logs_over_a_record_that_cannot_be_read_fails_naming_it`,
`a_reinstall_stops_on_a_saved_state_it_cannot_read` and
`the_check_before_the_swap_refuses_what_appeared_during_the_download` (which
also refuses a ComfyUI started during the download; comfyui-12 proves the
install runs that check) that a failed read
(permission denied, a directory at the path) is an error rather than an
unreadable record or no record, for `status`, `stop`, `logs` and the reinstall
guard;
`with_no_record_status_and_the_chat_answer_report_what_answers_on_the_default_address`
what `status` and the answer say with no record, whether or not something
answers on the default address;
`the_check_before_the_swap_prints_only_warnings_not_printed_before` that a
record which became unparseable during the download still gets its note;
`the_default_address_check_finds_a_listener_and_only_a_listener` and
`the_default_address_port_override_is_a_port_or_an_error` the real check and
the test-only port override; `a_stop_that_did_not_stop_prints_its_report_then_fails`
the non-zero exit, `a_stop_that_failed_is_audited_and_returned_without_a_report`
a stop that failed outright, and
`a_stop_is_audited_even_when_its_report_cannot_be_written` the audit record;
and the Unix-only
`saving_the_run_record_replaces_the_file_rather_than_rewriting_it_in_place` and
`saving_the_manifest_replaces_the_file_rather_than_rewriting_it_in_place` that
both files are replaced atomically:

```bash
cargo xtask e2e -- -n "comfyui-2[012]"
cargo test -p rocm --bin rocm comfyui
```

`comfyui-15` to `comfyui-19` cover which runtime `rocm comfyui install` uses
when none is chosen: it recovers the runtime `rocm setup` created before
counting the ready ones, as `rocm serve` does, so a runtime whose registry entry
was lost is found. The real run (`comfyui-16`, against an existing checkout that
needs no dependencies) writes the entry back; the `--dry-run` preview
(`comfyui-15`) names the same runtime but writes nothing, because a preview
promises not to change files. The preview prints the install command with that
runtime's `--runtime-id`, and `comfyui-17` runs that command as printed from the
state the preview left: an explicit `--runtime-id`, like an active or default
runtime, finds the runtime setup created when the registry alone cannot answer,
so the command works and writes the entry back. `comfyui-18` runs the same
printed command when the registry cannot take that entry back (a plain file
stands where its directory should be, which also stops `root`; a read-only
directory would not): the preview still succeeds, and the real run fails naming
the runtime whose entry it could not restore, rather than saying "Install ROCm
first", and leaves the registry as it was. The variant with a read-only registry
directory that holds other runtimes is a unit test, because a read-only
directory is writable to `root`. `comfyui-19` covers the other way a setup folder
can matter: when its runtime is no longer usable (its interpreter is gone) and one
ready runtime is registered, the preview uses the registered one and does not
register the unusable one, because an unusable runtime is not a ready runtime and
cannot change the count; its own error is reported only when no registered
runtime is ready, which a unit test covers. All five run with no GPU:

```bash
cargo xtask e2e -- -n "comfyui-1[5-9]"
```

`comfyui-14` is different: it installs ComfyUI into a real, isolated managed
runtime and checks the ROCm torch stack survives and that no `nvidia-*` packages
were added beyond the runtime's own baseline (it logs the baseline to the console
and to `runtime-baseline.log` in the uploaded results directory). Where the baseline
already holds a CUDA torch's `nvidia-*` set, the exact torch-stack version check is
what catches a CUDA torch. It carries `@requires-gpu @nightly @requires-os:linux @requires-bare-metal`
and does a real `install sdk --yes` first (system-package consent, and a sudo
OpenMPI install on vLLM families). Those tags gate it only in a
harness-selected run, which needs the nightly opt-in and a bare-metal Linux AMD
GPU host:

```bash
E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e
```

Do not select it with `-n`/`--name`, or with the `name_filter` input of the
self-hosted CI dispatch (which forwards `--name`): each bypasses every gate
above, so on WSL2, Windows or a machine with no GPU it would still run the real
install.

`serve-26`, `serve-27` and `serve-63` (`features/model_serving.feature`, the
AIM serve and restart canaries and the AIM endpoint-key check) are `@nightly`
for cost: each pulls the AIM image and a 9B
checkpoint on a cold runner and may wait up to 1200s for readiness, which on the
Strix Ubuntu job, back when it ran on pull requests (about 25 minutes without
them, 45 minute cap) used up the whole budget. They still need `@requires-engine:aim`,
i.e. Docker reachable and a Radeon or Strix Halo GPU, so they run only where
`E2E_INCLUDE_NIGHTLY=1` is set on such a host: the nightly Strix Halo lane, or an
`include_nightly` dispatch of `e2e-selfhosted.yml` (whose Strix Ubuntu job then
gets a 125 minute cap). `aim_serve_scenarios_stay_off_the_per_pr_lanes` pins
the tagging and that they stay reachable when the opt-in is set.

All three scenarios skip on a host without Docker; the `e2e-gpu-nightly-strix` job
logs whether Docker is reachable ("Report whether Docker is reachable").
`serve-27` failed to confirm the AIM stop on the Strix Halo pool (rocm-cli#1058)
and passed on the 2026-11-15 and 2026-11-16 nightlies, so it runs expect-pass
there with no row in `expectations.toml`.

### Lemonade managed-serve failure evidence

On a failed serve, the shared serve steps preserve the full service log under
`service-logs/` in the E2E results artifact before stopping the service. The engine
is taken from `--engine X` or `--engine=X`, or else from the printed serve plan; if
neither names one, the report says `engine unknown: backend evidence skipped`. A
value that starts with `--` (as in `serve m --engine --managed`) is another flag, not
an engine, and counts as no engine named.
Lemonade failures also include the installed runtime manifest's version/backend, configured
`backend_versions.json`, candidate GPU `llama-server` paths, SHA-256 fingerprints
and `version.txt`,
and each candidate's `--version` and `--help` output. Candidates are searched
under the `rocm-stable`, `rocm-nightly`, `rocm` and `vulkan` directories of
`bin/llamacpp`, down to three directory levels below each; the cpu backend is not
searched. The search is bounded as a whole, not per directory: it reads at most
128 directories and 2048 directory entries across all four backend directories,
stops as soon as it finds a ninth candidate (it lists the first eight and says the
list is cut; exactly eight is not reported as cut), and stops when the
inventory's time is up, checking the clock at every directory and entry. Siblings are visited in
sorted order, so a search that finishes inside its limits is deterministic.
Symlinks are never followed: only real directories are entered and only a regular
file named `llama-server` counts, so a link cycle ends and a link out of the
backend directory is not read; the report says how many symlinked entries it
declined to follow. The same rule covers every file the report reads: the
manifest, the pins file, `version.txt` and a candidate's fingerprint target are
refused when the last path component is a symlink, and the report says `symlink
not followed` in place of the content. On unix the refusal is made by the open
itself (`O_NOFOLLOW`), so a path swapped for a link after an earlier check is still
refused; on Windows it is a metadata check followed by an open, so a swap between
the two is not caught (read-only evidence, and the swap needs write access to the
backend directory). Only the last component is checked: a link in a parent
directory is followed. When a limit or the clock ends the search early the report
says which, and does not claim an empty result. When nothing is found, the report
lists the searched locations and what `bin/llamacpp` holds (the first 16 names
out of at most 64 entries read, with a count of those omitted), and does not
guess at the cause: an interrupted download, a layout outside the search and a
build that was never installed look the same. The manifest and pin reads, the
search and each candidate's fingerprint run on blocking threads, never on an
async worker, and the search carries its own deadline because a timeout around a
blocking task would only drop its handle.
At most eight candidates
are hashed and probed, with two read-only probes per candidate. Each probe retains
up to 32 KiB of stdout and 32 KiB of stderr; only streams that discard bytes are
marked as truncated. Across sixteen probes this is up to 1 MiB of retained raw
output, plus metadata and formatting (invalid UTF-8 bytes may expand when rendered).
Each probe has a five-second timeout. The inventory has a 20-second budget that
starts when it is entered and covers the manifest and pin reads, the search and
the hashing; the probes have their own 20-second budget, which starts
when the service stop returns; hashing runs off the async executor, rejects files
over 512 MiB, and checks its deadline between 64 KiB reads, so memory stays at
one buffer whatever the size. The cap sits well above a dynamically linked
`llama-server`: the `rocm-stable` build b12109 on the Strix Halo Ubuntu lanes
was fingerprinted under the former 32 MiB cap, so current builds fit with room to
spare. The larger cap is margin for a statically linked multi-target build,
which is an assumption about future builds, not a measured size, and a larger
file is a finding in its own right. A candidate over the size cap gets no fingerprint, and
its entry says so with `sha256 unavailable: executable exceeds 512 MiB hash
limit`; it is still listed and probed. Filesystem
operations and process cleanup are not preemptible, so this is not a hard
wall-clock limit on the entire report.
A candidate or configured build pin is **not proof** of which binary the router
launched; a failed probe is retained as evidence, not treated as an identity.
Probes inherit the harness environment rather than reconstructing the engine's
managed library paths, so a probe loader error alone does not establish why the
serve failed. The report reads files first and executes a backend second. The
manifest, pins, candidate paths, fingerprints and `version.txt` are read once the
serve has exited non-zero or its readiness wait has timed out and the log has
been read and archived, but before the service is stopped, so they describe the state being
diagnosed. The `--version` and `--help` probes run after the stop returns, in the
report's "probes, run after the service stop was attempted" section: llama.cpp
builds commonly initialise a GPU backend even for `--version`, and doing that next
to a still-running router on a shared-memory device could change the state being
diagnosed. A stop that fails or finds no record can leave the router running; the
report's `stop` section says so, and the probes still run. No lane has shown
whether a probe initialises a GPU backend, which is why they are kept off the
router's side of the stop. The order is fixed in one function,
`backend_evidence_around_stop`, whose unit tests make the stop delete the candidate
to show the fingerprint was read before it and the probes came after it. Nothing
before the stop may keep it from running: a serve with no isolated scenario root
has no manifest to look for, so the report says `backend evidence unavailable:
the scenario has no isolated root` (and the stop's own status says it was not
attempted), and a panic while looking the manifest up is caught and reported the
same way, so the stop runs exactly once and the failure report is not lost.

The probe's timeout, kill and reap path is tested on every platform, Windows
included: the unit tests re-run the test binary itself as the child (an ignored
helper test selected by an environment variable), let the probe time out, and
require that the child is gone afterwards. The shell-script `llama-server`
stand-ins used by the other probe tests exist on unix only. Not covered anywhere
is the `kill/reap failed` branch, which needs an operating system that refuses to
kill a child it just started.

Use the evidence to distinguish backend startup, download, and router readiness
failures. The evidence was added for the Strix Halo Ubuntu investigation of
ROCMAI-898, first tracked as
[issue #897](https://github.com/ROCm/rocm-cli/issues/897). Both are closed. #963
fixed one signature (resolving a registered Lemonade model name when it is
served directly on Linux), and #1150 serves simple `chat`-labelled registered
GGUFs directly instead of through Lemonade's router. Before #1150 a serve could
find port 11435 already taken or come up on another port; #1150's own account
names a router serve as the likely occupant, but that has not been observed.
The rows were deleted because of the lane evidence since #1150 (see the
ROCMAI-898 comment in
[expectations.toml](../tests/e2e-cucumber/expectations.toml)). A
backend's ready line does not establish that the router serves the requested
model, and a readiness timeout alone does not establish a shutdown. Diagnostics do not change the CLI's asynchronous
managed-launch contract or imply a backend fix.

Exercise the diagnostics and expectation scoping without a GPU:

```bash
cargo test -p e2e-cucumber --lib lemonade
```

## Runtime Selection And Activation

List registered managed or read-only runtimes and their exact side-by-side keys:

```bash
rocm runtimes list
rocm runtimes list --json
```

`--json` prints the same listing as one JSON document on stdout and nothing
else: unset values are `null` rather than `<unset>`, each runtime carries
`active` and `rollback_target` flags computed from the same values the text's
`*`/`-` markers are drawn from, and the empty-registry next-step hint is
text-only. The rules every `--json` command follows, and which commands have
one, are in [json-output.md](json-output.md). Scenarios
`@id:runtime-lifecycle-list-json-marks-active-and-rollback`
(`runtime-lifecycle-23`) and `@id:runtime-lifecycle-list-json-empty-registry`
(`runtime-lifecycle-24`) parse the whole of stdout as one document, so a stray
line before or after it fails them; `runtime-lifecycle-23` also checks each
runtime's values as planted, lists the same state as text and checks that the
`*`/`-` rows name the runtimes the JSON flags, and `runtime-lifecycle-07` covers
the text markers on their own.
`@id:runtime-lifecycle-list-json-reports-unusable-runtime`
(`runtime-lifecycle-25`) deletes a runtime's folder and reads
`"status": "unusable"` with the reason `install root is missing: <folder>`, and
`@id:runtime-lifecycle-list-json-reports-missing-active-manifest`
(`runtime-lifecycle-26`) deletes the active runtime's registry entry and reads
`active_problem` of kind `missing_manifest_for_key`.
`@id:runtime-lifecycle-list-json-failure-prints-nothing-on-stdout`
(`runtime-lifecycle-30`) covers the failure half of those rules: it replaces a
registry entry with a folder of the same name, so the listing cannot read it
(an entry that reads but does not parse is skipped, not an error), and checks
that `--json` exits 1 with nothing on stdout and a plain-text error on stderr
naming that entry. No scenario checks the
listing's order: scenario 23's two runtimes share one install time, and the
registry is read in filesystem order, which can match key order by chance.
The order is pinned by unit tests:
`runtimes_list_json_has_exactly_the_documented_fields_newest_install_first`
plants five runtimes with one install time in reverse key order beside older
and newer ones, and `registry_sort_is_newest_install_first_then_by_key` tests
the sort on its own.

Which runtimes the listing marks `active` and `rollback_target`, and when it
reports `active_problem`, are in
[json-output.md](json-output.md#which-runtimes-are-marked): the listing asks
the resolver `rocm examine`, `rocm runtimes activate`/`rollback`,
`rocm runtimes uninstall` and `rocm update` use, and the surfaces that still
resolve differently are listed there.
`@id:runtime-lifecycle-list-default-id-in-other-letter-case`
(`runtime-lifecycle-27`) sets the first runtime's id in upper case through
`rocm config set-default-runtime` and checks that the JSON marks that runtime
active with `active_problem` `null`, and that the text marks it `*` with no
`active_status:` line.
`@id:runtime-lifecycle-list-active-key-in-other-letter-case`
(`runtime-lifecycle-28`) edits the config's active runtime key to the first
runtime's key in upper case while the default id still names the second, and
checks that both forms mark the first runtime active with no problem and that
`rocm examine --json` reports the first runtime's folder as
`active_runtime_root`.
`@id:runtime-lifecycle-list-dead-active-key-falls-back-to-default`
(`runtime-lifecycle-29`) edits the key to one no runtime has while the default
id still names the second runtime, and checks that both forms mark the second
runtime active, that the JSON reports `missing_manifest_for_key` and the text
the matching `active_status:` line, and that `rocm examine --json` reports the
second runtime's folder.
The `listing_state_*` unit tests in
[runtimes_cmd.rs](../apps/rocm/src/runtimes_cmd.rs) list a state matrix in
memory, one test per row (no config; an active key exact, in other case, or naming nothing with
the default id resolving one, none or several; no active key with the default
id matching none, one, one in other case, two, or two differing in case; keys
differing only in case; a previous key exact, in other case, given as a runtime
id, with whitespace, naming nothing, ambiguous, or naming one of two case twins
exactly; and a dead key falling back to the rollback target). Each checks the
JSON flags, `active_problem`, the text markers and the `active_status:` line,
and that `active` and `rollback_target` are what `current_runtime_manifest` and
`select_runtime_manifest` resolve. Keys differing only in case are built in
memory, so these tests hold on a case-insensitive filesystem too.
`runtimes_list_json_writes_a_non_utf8_path_lossily` (Unix only) lists a data
folder whose path is not valid UTF-8, and
`runtime_toolchain_text_and_json_words_agree_for_every_variant` holds the
`toolchain` words in the text and the JSON together:

```bash
cargo xtask e2e -- -n "runtime-lifecycle-(07|23|24|25|26|27|28|29|30|31) "
cargo test -p rocm --bin rocm runtimes_list
cargo test -p rocm --bin rocm listing_state
cargo test -p rocm --bin rocm runtime_toolchain_text_and_json_words_agree_for_every_variant
cargo test -p rocm --bin rocm registry_sort_is_newest_install_first_then_by_key
```

Each runtime's row is followed by its `install_root:` and a `provenance:` line
naming the `channel`, the package `source` (the wheel index, or the downloaded
archive for a tarball install), the `source_layout_generation` and the exact
`device_target` its manifest recorded, for example:

```text
      provenance: channel=nightly source=<wheel-index-url> source_layout_generation=next-v1 device_target=gfx1201
```

The values are the ones the manifest recorded: the package index, else the
artifact URL (never the marker an adopted runtime keeps there); the layout
field, else the wheel composition's; the recorded target, else the
`device-<target>` extra in the package specs. For the layout and target this
chooses the same recorded field `rocm update` uses, through the same accessors;
`rocm update` then uses the value as recorded, while the listing trims it and
prints a blank one as `unrecorded`. Each step moves on only when a field is
absent, so a blank field is not skipped in favour of the next one, and a fact
recorded nowhere also prints `unrecorded`. Nothing is guessed from other
facts: a family-wide or tarball install shows `device_target=unrecorded` rather
than a target guessed from its family, and a runtime registered with
`rocm runtimes adopt` shows `source=unrecorded`. The chains, their precedence,
the blank and trimming rules are pinned by
`runtime_list_reads_each_provenance_fact_from_where_it_was_recorded`; blank or
padded values are not what `rocm install sdk` writes, but can come from a
hand-edited manifest or one brought in with `rocm runtimes import`. An adopted
runtime's channel is the one adoption recorded: the channel `--channel` or
`--runtime-id` named, `release` when neither names one. All three paths
(neither flag, `--channel nightly`, and `--runtime-id therock-nightly:<family>`
with no `--channel`) are pinned by
`adopted_runtime_lists_its_channel_and_its_source_as_unrecorded` in
[runtime_adopt.rs](../apps/rocm/src/runtime_adopt.rs). The marker adoption
writes in place of an artifact URL is persisted manifest format. Code in the
crate refers to it only through its constant, so two checks pin the literal
value: `adoption_marker_keeps_its_persisted_value` in
[runtime_registry.rs](../apps/rocm/src/runtime_registry.rs), and
`runtime-lifecycle-22` (below), which plants it in an adopted runtime's
manifest.
`rocm examine` prints the same four facts for the active runtime as
`active_runtime_channel`, `active_runtime_source`,
`active_runtime_source_layout_generation` and `active_runtime_device_target`,
from the same fields. The unit tests
`runtime_list_names_where_each_runtime_came_from` and
`examine_names_the_active_runtime_provenance_the_listing_shows` in
[runtimes_cmd.rs](../apps/rocm/src/runtimes_cmd.rs) pin the values, the
latter for an active nightly runtime and an active adopted one;
`@id:runtime-lifecycle-list-names-runtime-provenance` (`runtime-lifecycle-22`)
checks the listing end to end with a planted nightly runtime, an older one
that recorded neither its layout nor an exact target, and an adopted one whose
manifest holds the adoption marker as earlier releases wrote it, which must
list `source=unrecorded`; and
`@id:examine-reports-where-the-active-runtime-came-from` (`examine-54`) checks
the `examine` lines. Both plant read-only manifests and run on the mock lane:

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'runtime-lifecycle-22 |examine-54 '
```

`rocm runtimes list --json` gives each runtime the same four facts as a
`provenance` object under the same names, with `null` where the text prints
`unrecorded` ([json-output.md](json-output.md)). Both
forms render from one listing, and the JSON takes its names and order from
`RuntimeProvenance::recorded_fields`, the list `RuntimeProvenance::fields`
shows. `runtimes_list_json_names_recorded_provenance_and_null_for_unrecorded`
in [runtimes_cmd.rs](../apps/rocm/src/runtimes_cmd.rs) pins the whole object
for a nightly, an older, an adopted, a tarball, a padded and an all-blank
runtime; `runtimes_list_text_and_json_name_the_same_provenance` checks over the
same runtimes that the text line and the JSON object name the same facts with
the same values; and
`runtimes_list_json_has_exactly_the_documented_fields_newest_install_first`
pins the object's key set.
`@id:runtime-lifecycle-list-json-names-runtime-provenance`
(`runtime-lifecycle-31`) plants the runtimes of `runtime-lifecycle-22`, reads
each one's provenance from the JSON, and compares it with the text listing of
the same state. It sets `ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK`, as the
examine scenarios that plant a runtime do: with wheel runtimes registered, the
startup update check looks for a Python and the network and can print a
progress line on stdout ahead of the document. It runs on the mock lane:

```bash
cargo xtask e2e -- -n 'runtime-lifecycle-31 '
cargo test -p rocm --bin rocm runtimes_list
```

ROCm SDK 10.2.0 on WSL2 copied pageable host memory to the GPU far more slowly than
10.1.0 on the host it was measured on (issue 1143), so
activating it, installing it, or serving with it prints a `warning:` naming the
way back to 10.1.0 ([wsl.md](wsl.md#known-issue-rocm-sdk-1020-loads-models-slowly)).
`@id:runtime-lifecycle-activate-warns-about-slow-sdk-on-wsl`
(`runtime-lifecycle-33`) activates a planted 10.2.0 runtime on a simulated WSL2
host (`/dev/dxg` under `ROCM_CLI_TEST_HOST_ROOT`), expects the warning, then
follows the command the warning names (`rocm runtimes activate` for a registered
10.1.0 runtime), expects the warning gone and the 10.1.0 runtime to be the active
one; the other command it names, `rocm install sdk --version 10.1.0`, is only
checked to parse, because installing needs a download;
`@id:runtime-lifecycle-slow-sdk-warning-is-wsl-only` (`runtime-lifecycle-34`) is the
same activation on a host that is not WSL2 and expects none;
`@id:runtime-lifecycle-rollback-warns-about-slow-sdk-on-wsl` (`runtime-lifecycle-35`)
activates the 10.2.0 runtime and then the 10.1.0 one, runs `rocm runtimes rollback`
on the simulated WSL2 host, expects the warning, and expects the 10.2.0 runtime to
be the active one again;
`@id:runtime-lifecycle-serve-warns-about-slow-sdk-on-wsl` (`runtime-lifecycle-36`)
runs `rocm serve --engine lemonade` on that host with the 10.2.0 runtime active and
the managed engine scripted to die at startup (the mock lane has no GPU), expects
the serve plan on stdout to name the 10.2.0 runtime, and expects the warning on
stderr and not in the plan. The warning is printed before the engine launches, so
the scripted death does not hide it. `rocm update --apply --activate` and
`rocm install sdk` cannot run on the mock lane (they install from a download, which
no scenario here can stand in for, and every update scenario here stops short of a
real `--apply`), so the advisory's text and the versions, hosts and serve engines it
applies to are pinned by
[runtime_advisory.rs](../apps/rocm/src/runtime_advisory.rs)'s unit tests (including
the lookup from a planted manifest and `advise_serve`'s own output for the runtime
the serve resolved), the update's activation step by
`an_update_activation_carries_the_slow_sdk_advisory_on_wsl_only` in
[update_cmd.rs](../apps/rocm/src/update_cmd.rs) (the advisory is asserted together
with the runtime that became active), and the install report by
`a_finalized_slow_sdk_install_report_carries_the_warning_on_wsl` in
[runtime_install_finalize.rs](../apps/rocm/src/runtime_install_finalize.rs).
The warning says only that a Lemonade server started directly is stopped on silence,
because the warning is printed before the serve route is known and the router route
has no such stop;
`the_advisory_scopes_the_silence_stop_to_a_directly_started_server` pins that text.
`runtime-lifecycle-36` is the only test that reaches `serve_cmd.rs`'s call to
`advise_serve`: deleting that call turns it red, whereas the unit tests drive
`advise_serve` itself and would stay green. The scenario resolves the runtime
through the active-runtime marker only:

```bash
cargo xtask e2e -- -n 'runtime-lifecycle-3[3456] '
cargo test -p rocm --bin rocm -- runtime_advisory slow_sdk
```

Activate one validated runtime:

```bash
rocm runtimes activate <runtime_key>
rocm runtimes activate <runtime_key> --restart-services --yes
```

New engine installs and new serve launches use this active runtime by default.
Already-running managed servers do not follow the activation: each one keeps
the runtime recorded in its service record until it is restarted. The
activation report says so from that recorded state rather than as a fixed
note — it prints `services_on_previous_runtime: <n>` with one line per stale
service (`- <service_id> engine=<engine> recorded_runtime=<key>`), and
`services_on_previous_runtime: 0` when nothing is left behind. Live services
whose record names no runtime are counted separately under
`services_with_unrecorded_runtime:`. Only services on an engine that
manages its own runtime (`lemonade`) are never counted as stale; an `env_id`
recorded in a service record is not a pin and does not exempt the service.

`--restart-services` moves those services: it rewrites each service record onto
the newly active runtime and then restarts it. Moving a service also clears any
`env_id` stored in its record; the engine writes its own back on the next
launch. It requires `--yes` and never prompts, the same idiom as
`rocm services restart <id> --yes` and `rocm runtimes uninstall --yes`. Restart
is best effort per service — every failure is named, its record is put back on
the runtime it actually ran on, and the command exits non-zero. After a failure
the service is read back: one that is still live stays counted under
`services_on_previous_runtime`, and one that is not is reported as stopped by
the attempt. The error says which is which. `services_restarted` lists only
servers that answered an inference request after the restart; one that was
respawned but had not answered when the restart stopped waiting (45 seconds) is
listed under `services_restarted_not_yet_serving` instead, and does not fail the
command.

Activating the runtime that is already active changes nothing: the report prints
`changed_from_runtime_key: <unchanged>` and the existing rollback target is kept,
so the activation command in the report's own note can be run safely.

If no runtime is active, pass `--runtime-id` explicitly or activate one first;
the CLI does not fall back to a built-in TheRock selector.

Normal user testing should switch versions by activating the exact runtime key
printed by `rocm runtimes list`. The TUI equivalent is `/runtimes`, then arrow
to an installed ROCm entry and press Enter.

A runtime selector is matched against keys exactly first. If it matches no key
exactly but more than one key ignoring letter case — possible on a
case-sensitive filesystem, where `Foo` and `foo` are separate registry entries —
every command that resolves a runtime selector through the shared resolver
refuses and lists the matching keys instead of picking one. Two exceptions
remain: ComfyUI's installer (`comfyui install --runtime-id`) keeps its own lookup
and still takes the first case-insensitive match, and `config set-default-runtime`
and `config set-engine --runtime-id` store a selector without resolving it. For
`runtimes activate`, `@id:runtime-lifecycle-case-twin-selector-refused` also
checks that nothing became active and that naming one key exactly then works.

Runtimes installed before and after the ROCm 10 layout stay usable side by
side: `@id:runtime-lifecycle-side-by-side-across-packaging-change` lists and
activates a ROCm 7 runtime, a ROCm 10 release runtime and a ROCm 10 nightly
runtime without rewriting their install records,
`@id:runtime-lifecycle-side-by-side-uninstall-keeps-the-others` uninstalls one
and checks the others keep their folders and records, and
`@id:runtime-lifecycle-side-by-side-shared-name-refused` checks that the runtime
id the two release runtimes share is refused with both keys named.
Uninstalling a runtime that is the rollback target clears it as the rollback
target in both the config and the active-runtime marker.

Developer-only previous-runtime regression check:

```bash
rocm runtimes rollback
rocm runtimes rollback --restart-services --yes
```

This command validates the saved previous-runtime marker, but it is not the
primary user-facing way to switch ROCm installs. It reports and restarts
running services exactly as `activate` does.

Import an existing rocm-cli/TheRock runtime manifest in read-only mode:

```bash
rocm runtimes import /path/to/.rocm-cli-runtime.json
```

Adopt an existing TheRock Python environment in read-only mode without writing
into that environment:

```bash
rocm runtimes adopt \
  --python /path/to/venv/bin/python \
  --root /path/to/venv \
  --runtime-id therock-release:gfx120X-all \
  --runtime-key adopted-release-pip-gfx120x-all-7-13-0
```

Neither writes into the folder it registers: the registry entry is the only
file created. The `.rocm-cli-runtime.json` that `rocm install sdk` leaves in an
install root is ROCm CLI's proof that it owns the folder, so an imported or
adopted runtime does not get one, and uninstall and prune never delete such a
folder. A second import or adopt of the same runtime key is refused until
`--replace` is given. `@id:runtime-lifecycle-import-rejects-duplicate-unless-replacing`
(`runtime-lifecycle-06`) checks the import half end to end: the registry entry
exists, the imported folder gains no manifest file, and the duplicate is refused
until `--replace` (the unit tests also check the refused entry is left as it
was). Adopting needs a Python environment to probe and the
recovery of the runtime `rocm setup` created (which restores a missing registry
entry from the manifest already in the setup folder) needs a setup, so neither
has a scenario; the unit tests below assert each path's file set instead, and
`write_runtime_manifest` is the one routine all four paths write through. It writes the registry entry last, after the install-root file, so a write that fails leaves no new entry and an error that says a runtime could not be registered or restored matches the registry; recovery in particular never rewrites the file it restores from, whatever shape that file has.
A source-reading test, `only_the_shared_routine_writes_a_registry_entry`, fails
if production code in the `rocm` app, `rocmd`, `rocm-core` or the engines both
names the registry directory (through the two path helpers, or by spelling the
`runtimes` and `registry` segments) and writes a file, or if a file not on its
reviewed list starts calling the path helpers;
`registry_writer_detector_sees_every_way_of_building_the_path` pins what the
detector sees. It does not catch a writer that is handed the registry path by a
function in another file, a write call that is not in its list of write
primitives, or code outside those source roots.

`--root` may be left out when `--python` sits directly in the environment's `bin`
(or `Scripts`) folder; an interpreter anywhere else is refused until `--root` is
given (scenario `runtime-26`).

Focused unit coverage:

```bash
cargo test -p rocm --bin rocm runtime_activation
cargo test -p rocm --bin rocm runtimes_list
cargo test -p rocm --bin rocm runtime_import
cargo test -p rocm --bin rocm runtime_adopt
cargo test -p rocm --bin rocm runtime_install_writes
cargo test -p rocm --bin rocm setup_recovery
cargo test -p rocm --bin rocm write_runtime_manifest
cargo test -p rocm --bin rocm a_failed_manifest_write
cargo test -p rocm --bin rocm only_the_shared_routine_writes
cargo test -p rocm --bin rocm registry_writer_detector
cargo test -p rocm --bin rocm runtime_key_includes_version_for_side_by_side_installs
cargo test -p rocm --bin rocm engine_plugin
cargo test -p rocm --bin rocm model_registry
cargo test -p rocm --bin rocm render_model_registry_text_reports_host_ram_fit
cargo test -p rocm --bin rocm model_recipe
cargo test -p rocm --bin rocm logs
cargo test -p rocm-core model_recipe
cargo test -p rocm-core staleness_warning
cargo test -p rocm-core load_model_recipe_index
cargo test -p rocm --bin rocm update_report_policy
cargo test -p rocm-engine-vllm stdio_protocol_routes_all_methods_without_side_effects
cargo test -p rocm-engine-vllm
cargo test -p rocm-engine-aim
cargo test -p rocm --bin rocm extra_env
cargo test -p rocmd event_collector
cargo test -p rocmd event_dispatcher
```

## vLLM Tensorizer Check

vLLM's wheel pins a tensorizer release that cannot be imported under Python 3.14,
and `rocm engines install vllm` checks that it imports and upgrades it when it
does not (see [vllm.md](vllm.md)). The `vllm-tensorizer-NN` E2E scenarios
([vllm_tensorizer.feature](../tests/e2e-cucumber/features/vllm_tensorizer.feature);
gated only on `@requires-os:linux`, with no GPU, network or nightly tag, so the
Linux e2e jobs run them) run that command against a planted managed runtime
whose Python cannot import the pinned tensorizer. They check the upgrade
warning, `dependency_check: expected_divergence`, the note's tensorizer release
and the release the runtime ends up holding in the same scenario; that a second
install neither upgrades again nor reinstalls vLLM; that an upgrade which does
not help warns with the `KeyError` shown when this run did not install vLLM and
refuses, saying the install ran, when it did (`--reinstall`); that a coloured traceback and a
`PYTHONPATH` only the server's launch environment provides are judged correctly;
that a missing library, or a non-library exception raised below tensorizer, is
left alone; that an upgrade which cannot be fetched warns when this run did not
install vLLM but fails when it did (a first install or `--reinstall`; a repair takes
the same path); and
that repairing a genuine violation beside the upgraded tensorizer clears it and
upgrades tensorizer again. Unit tests in [install.rs](../engines/vllm/src/install.rs) and
[repair.rs](../engines/vllm/src/repair.rs) cover the classification (with Unix and Windows paths), the probe
command, the probe and upgrade timeouts and the repair decision
(`cargo test -p rocm-engine-vllm -- install::tests repair::tests`, which also
runs the other tests of those two modules; a `tensorizer` name filter would miss
the probe-command, timeout and hung-child tests). The shared rule that decides what
counts as vLLM's own unmet tensorizer pin is tested in `rocm-core`
(`cargo test -p rocm-core tensorizer_override`), and its use in the dependency
check report in
[runtime_install_finalize.rs](../apps/rocm/src/runtime_install_finalize.rs)
(`cargo test -p rocm --bin rocm runtime_install_finalize`).
To run just these locally: `cargo xtask e2e -- -n 'vllm-tensorizer'`. The `-n` form
selects by scenario name and bypasses the harness's own gating, so it needs a Linux
host for these scenarios.
The scenarios are Linux only; the real Python 3.14 import is only exercised by
hand ([manual-testing.md](manual-testing.md#6d-the-tensorizer-upgrade-on-python-314)).

## Lemonade Installs On Disk

`features/lemonade_installs.feature` covers what a user is told about the
Lemonade copies ROCm CLI keeps (ROCMAI-825), all on the mock lane:

- `lemonade-installs-01` and `-02` reach the engine's pre-install free-space
  refusal from `rocm engines install lemonade` and from `rocm serve`, with 1 MiB
  reported free (below what any Lemonade install needs). Room for Lemonade but
  not for the multi-gigabyte ROCm backend only warns, which the unit tests cover
  because a scenario would have to start the download. They use
  `ROCM_E2E_LEMONADE_FREE_SPACE_BYTES`, compiled only into the
  `rocm/e2e-test-hooks` build `cargo xtask e2e` makes, and check against the
  disk that nothing was downloaded. That variable also waives serve's no-GPU
  refusal, as serve-18's failure hook does.
- `lemonade-installs-07` (Linux) reaches the refusal of a host whose glibc
  or OpenSSL falls short of what the pinned `lemond` needs. It reports an
  Ubuntu 20.04-like host through `ROCM_E2E_LEMONADE_HOST_GLIBC=2.31` and
  `ROCM_E2E_LEMONADE_HOST_OPENSSL=missing` (same `rocm/e2e-test-hooks` build):
  glibc 2.31, and no `libssl.so.3` in the loader cache because only OpenSSL 1.1
  is installed. It checks that the message names what each library needs and
  what the host has, and that nothing was downloaded. The probe itself,
  including a planted `ldconfig -p` that lists `libc.so.6` but no
  `libssl.so.3`, and refusing to start `lemond` on such a host are unit-tested
  in [host_libraries.rs](../engines/lemonade/src/host_libraries.rs) and
  [process.rs](../engines/lemonade/src/process.rs). No scenario reaches the
  start-time refusal: `rocm serve` runs the install check first, a Linux serve
  with a packaged `llama-server` never starts `lemond`, and the mock lane has
  no GPU for serve to resolve.
- `lemonade-installs-08` (Linux) sets the same old-host hooks plus
  `ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK=1`, and reports the drive
  nearly full. It checks that the shortfall is printed as a warning naming the
  variable, and that the install went on past the check to the space refusal
  without downloading anything. The opt-out on the `lemond` start is
  unit-tested in [process.rs](../engines/lemonade/src/process.rs).
- `lemonade-installs-09` (Linux) plants a tree of the pinned Lemonade in the
  data folder, reads the pinned version from a first refused run, and re-runs
  the install on the old-host hooks. It checks that the refusal says the
  installed copy stays as it is rather than "Nothing was downloaded.", and that
  every file of the planted tree is unchanged.
- `lemonade-installs-10` and `-11` (Linux) plant a managed SDK with the Linux
  wheel layout (only `libamdhip64.so.7`, as the wheel ships it) and report the
  drive nearly full, so the install stops before downloading. `-10` plants a
  version file: it checks that the install says the active ROCm SDK is offered
  to Lemonade as its ROCm runtime, and that the root staged for it in the data
  folder's `sdk-root` folder links to the SDK's HIP library and carries its
  version (the refusal for space leaves that root behind). `-11` plants no
  version file: it checks that the install does not say the SDK is offered and
  that no root is staged, because Lemonade would take a version-less root for
  any ROCm version. That Lemonade then skips its download is its own decision
  and needs a real backend download, so it is a manual check
  ([manual-testing.md](manual-testing.md)) and unit-tested as a mirror of
  its probe in [sdk_root.rs](../engines/lemonade/src/sdk_root.rs).
- `lemonade-installs-12` (Windows) plants a managed SDK with the Windows wheel
  layout (`bin\amdhip64_7.dll` and a version file) and reports the drive nearly
  full, as `-10` does. It checks that the install says the active ROCm SDK is
  offered to Lemonade and that no root is staged, because Lemonade accepts that
  SDK root as it is. It runs only on the Windows lane; the Linux mock lane skips it.
- `lemonade-installs-13` (Linux) plants a tree of the pinned Lemonade larger than the
  refusal threshold in the data folder, reports a nearly full drive and
  reinstalls. It checks the reinstall is refused (the old copy's space does not
  count while the new one is extracted beside it) and that every file of the
  planted tree is unchanged and no `runtime.staging` or `runtime.previous` was
  left. That a failed extraction keeps the installed runtime is covered by the
  unit tests in [install.rs](../engines/lemonade/src/install.rs), because the
  archive's digest is pinned and no scenario can supply a corrupt one.
- `lemonade-installs-03` plants a data-folder copy and a copy inside a runtime
  and checks `rocm storage report` lists both and flags the unused one.
- `lemonade-installs-04` uninstalls that runtime and checks the install record
  is cleared.
- `lemonade-installs-05` and `-06` cover the two cases the report must not
  overstate: a record naming a folder with no install (the surviving copy is
  not offered for deletion) and a read-only runtime (its copy is not said to be
  removed with it, and uninstall then leaves it). A copy inside a registered
  runtime is never marked reclaimable, because it is reused when that runtime
  becomes active; two registered runtimes are covered by a unit test.

The variables Windows hands a logged `lemond` start are unit-tested in
[process.rs](../engines/lemonade/src/process.rs): which variables are withheld
(`the_logged_windows_start_withholds_only_the_sdk_variables`), the arguments and
variables built (`a_logged_windows_start_is_given_the_pinning_and_not_the_sdk`,
Linux), and the spawn itself, which runs a script and reads the log
(`a_logged_lemond_start_on_windows_receives_the_pinning_and_not_the_sdk`, on the
Windows job). The one line in `spawn_lemond_unchecked` that connects the two
compiles only on Windows and has no test of its own. The Windows end-to-end job
is what exercises serving with the start's environment (`serve-07` and the other
Lemonade serve scenarios there).

Run them alone with `cargo xtask e2e -- -n "lemonade-installs-"`.

The Windows console fix for the backend download's progress is unit-tested
through the real command builder (`backend_install_command` in
[process.rs](../engines/lemonade/src/process.rs)), which receives the console
state and the hide step, so a dropped or unconditional hide turns the test red.
Whether the output actually reaches a real console is a manual check in
[manual-testing.md](manual-testing.md).

## Uninstall And Download Removal

`rocm uninstall` and `rocm storage remove-downloads` both end in the same
removal helper. Their property tests build a real sandbox tree with planted
symlinks (live, dangling, and spelled with a trailing `/` or `/.`), sibling
folders whose names are prefixes of a removed root, and sentinel files outside
it. Each case runs the real plan and removal code, then compares the tree by
`(dev, ino)` against what the review listed:

```bash
cargo test -p rocm --bin rocm deletion_properties
ROCM_DELETION_PROP_CASES=4096 cargo test -p rocm --bin rocm deletion_properties
```

The default is 256 cases; `ROCM_DELETION_PROP_CASES` raises it for a deeper
local run, and a lower value is ignored. They are Unix-only because they plant
symlinks.

The uninstall properties also point roots at the sandbox's own home folder
(directly, relative to the working directory, through `..`, and through a
symlinked parent folder) and plant shared caches inside and outside the
removed roots. They check that a
protected root refuses the whole uninstall and removes nothing, that no file
ROCm CLI did not create is deleted, and that the review says a shared cache
WILL BE DELETED exactly when the removal deletes it.

The protected-location rules live in `rocm-core` and are property-tested
there against oracles restated from each policy, over seeds that include other
users' homes, `/mnt`, `/run`, `/srv`, `/usr/local` and deeper system
descendants, for several homes (including `/`). Runtime folders are refused
inside the runtime system list; `rocm uninstall`'s roots are refused inside its
own list (checked before any home allowance), at shared top-level folders and
mounted drives, and in other users' homes, and need the `.rocm-cli-root`
marker anywhere else outside home:

```bash
cargo test -p rocm-core --lib runtime::tests::delete_guard_properties
cargo test -p rocm --bin rocm uninstall_
cargo test -p rocm --bin rocm shared_cache
```

The `uninstall-NN` E2E scenarios (`features/uninstall.feature`) check the same
behaviour through the built binary, confined to the scenario's own folder,
including a folder that cannot be checked stopping the uninstall before
anything is removed, and a dry run on a machine ROCm CLI never touched
(`uninstall-06`) reporting nothing to remove and creating no folder. At a
terminal (a pseudo-terminal on the Linux lane), a dry run that lists something
ends by saying to run it again without `--dry-run`, and `uninstall-07` does that
and checks the listed folder goes; a run whose stdin or stdout is not a terminal, and an
empty plan even at one, name no next step (`uninstall-08`, `uninstall-09`). A
mistyped `--force` is refused with a pointer to `--yes`, and a near miss of it
is not answered with `--force-dev-binaries` (`uninstall-10`); the help starts
its examples with a dry run (`uninstall-11`). Both refusals end with a `Try:`
line naming the same uninstall with `--yes` (and without `--force`), and
`uninstall-16` (Linux, the `--yes` refusal) and `uninstall-17` (the `--force`
refusal) run that line as printed and check it removes the config folder and
keeps the data folder. The assistant's uninstall preview
ends differently, since it has no command line to offer: it says removal needs approval,
which `lifecycle_read_mutate_split_is_honest` in [tool_policy.rs](../apps/rocm/src/tool_policy.rs) backs.
`uninstall-13` to `uninstall-15` drive the confirmation prompt under a
pseudo-terminal, which is the only way to reach it, and pin the shared `[y/N]`
helper's behaviour for an answer that is neither yes nor no, for ending the input
with Ctrl-D, and for a plain no, each together with the config folder being left
in place. They run on the default mock lane; the helper's other callers (`rocm fix`,
the SDK-overwrite prompt) share it and are covered by its unit tests in
[confirm.rs](../crates/rocm-core/src/confirm.rs).
`uninstall-19` to `uninstall-25` cover the protected-location refusal: the top
of the filesystem as the data folder, refused in a dry run (`uninstall-19`); the
home folder, refused with the home file and config folder left in place, saying
ROCm CLI never removes that folder, and the advised `--keep-data` then
succeeding (`uninstall-20`); shared caches inside the
cache folder named as deleted, then kept by `--keep-cache` and really deleted
without it (`uninstall-21`); a data folder of `.` run from home, refused with
nothing removed (`uninstall-22`); an unmarked folder outside home, refused with
it left in place and without a claim that it is never removed, then, once the
marker the refusal names is created, planned and really removed (`uninstall-23`); the
dashboard's approved-command path naming `setup.therock_venv`, with the home
file and config folder left in place (`uninstall-24`); and a data setting naming
a file through a home-folder link to `/proc`, refused as the system file it
really is with the config folder left in place (`uninstall-25`). `uninstall-28` has a
real `rocm install sdk` on a host with no Python ask a stand-in `uv` for a managed
Python, checks the interpreter lands inside the data folder, and that `--keep-data`
keeps it and a full uninstall removes it (Linux, the mock `e2e` job).
The `uninstall` command does not start the file logger, which would otherwise
create the data folder's `logs` folder before the plan is built:

```bash
cargo xtask e2e -- -n "uninstall-"
```

What each command does without `--yes` when there is no terminal is stated in
its `--yes` help, and
`yes_help_says_what_happens_without_it_outside_a_terminal` keeps those lines in
step with this table. The help is a wording pin; the behavior is proven here:

| Command | Without `--yes`, no terminal | Proven by |
|---|---|---|
| `rocm uninstall` | prints the plan, refuses, exit 1, removes nothing; ends with `Try:` and the same command with `--yes` | `uninstall-04`, `uninstall-16` (Linux) |
| `rocm runtimes uninstall` | prints the plan, refuses, exit 1, removes nothing; no `Try:` line | `runtime-lifecycle-04` |
| `rocm storage remove-downloads`, `remove-old-installs` | as `rocm runtimes uninstall` (no `Try:` line); only when there is something to remove | `storage-01` (Linux, `remove-downloads`); both verbs share the gate unit-tested by `removal_requires_yes_when_there_is_no_terminal_to_prompt` |
| `rocm fix` | prints the plan, refuses, exit 5 (stdin only decides) | `diagnose-08` (Linux, bare metal) |
| `rocm install driver` | never asks; prints the plan, changes nothing, exit 0 | `driver-install-02` (WSL) |
| `rocm engines install` | never asks; a missing package installs only where no password is needed | `system_package_install_action` unit tests |
| `rocm runtimes activate`, `rollback` | never ask; `--restart-services` is refused without `--yes`, and `--yes` is refused without `--restart-services` | `runtime-lifecycle-11`, `-14` (the first), `-17` (the second) |

To check the first row by hand, run the command with no terminal attached. A
regression would delete real settings, so the command points `HOME` at a
scratch folder itself:

```bash
scratch=$(mktemp -d) && mkdir -p "$scratch/.rocm" && touch "$scratch/.rocm/x"   # something to remove
# The ROCM_CLI_*_DIR variables win over HOME, so unset them for this command only.
env -u ROCM_CLI_CONFIG_DIR -u ROCM_CLI_DATA_DIR -u ROCM_CLI_CACHE_DIR HOME="${scratch:?}" \
  rocm uninstall --keep-binaries < /dev/null   # expect the refusal, ending with its Try: line; exit 1
```

## Removing Old Installs

`rocm storage remove-old-installs` picks which install folders to delete from a
set the user never listed, so its retention policy has property tests as well as
examples:

```bash
cargo test -p rocm --bin rocm storage::properties
cargo test -p rocm --bin rocm storage::tests::applying_a_whole_plan_never_removes_the_install_in_use
cargo test -p rocm --bin rocm version_proptests
```

The `storage::properties` filter also runs `generator_reach_report` and the
example test named below, which are not properties. Each property in it runs
2048 cases, and the whole-plan property described further down runs 256. Both
read `PROPTEST_CASES` through `proptest_cases`, so it can raise either count but
never lower it. All but one check the
pure policy: that the install in use, the rollback target, the install the
configured default names, anything the active-runtime marker names, and anything
ROCm CLI does not own are never selected, even at `--keep 0`; that each group
keeps exactly its `--keep` most recent installs that nothing else holds and
removes the rest, so raising `--keep` never removes more; that every install is
either kept or removed, once; and that each kept install is reported with the
first reason that applies. The remaining one passes each selected key through
the real runtime resolver and checks that it resolves back to that same install.
The resolver tries an exact key match first, so generated cases never reach its
case-insensitive fallback; what the check guards is that precedence, which a
resolver trying the case-insensitive match first breaks on the generated keys
that differ only in letter case. That input is also pinned as an example test,
`a_case_twin_pair_resolves_to_the_install_the_policy_cleared`, which does not
depend on the generators reaching it. The tests work
out the expected groups and holds themselves, from the `--keep` help and the
matching rules the policy implements, rather than by calling the policy's
helpers. Keys, channels, formats and families come from small alphabets, some of
them weighted, so keys differing only in letter case, shared runtime ids, tied
install times and retention groups with more candidates than `--keep` are
generated; `generator_reach_report`, a fixed 20,000-sample measurement rather
than a property, prints how often (run it with `-- --nocapture`) and fails if
the generator stops reaching them. Its floors are about four fifths of the
measured counts, so re-measure them after any change to the generators.

`applying_a_whole_plan_never_removes_the_install_in_use` runs 256 cases through
real registry files, install folders and the real removal call, and checks that
the install in use and every other install the plan left out survive, and that
every install the plan named is gone.
The `version_proptests` command runs that whole module; among its
version-ordering properties are the retention ones for order independence and
recency over version.

## Provider-Assisted Planning

The deterministic planner remains the default. Optional LLM/provider ambiguity
resolution is only used after a user configures a planner provider:

```bash
rocm config set-planner-provider local
rocm "serve a model"
```

Only a request the deterministic planner cannot settle reaches the provider:
`serve a model` names no model, so its plan is a placeholder and the provider is
asked, while `start a local model` resolves to the validated default model at
high confidence and never consults the provider (so, under `--yes`, it runs the
`rocm serve` it plans).

For OpenAI or Anthropic, prompt sending must also be enabled and a key must be
available through the OS secure store or session environment:

```bash
rocm config set-planner-provider openai
rocm config enable-provider openai
rocm config set-provider-key openai
```

Provider-assisted output is reduced to a validated `rocm` tool call. It is
shown for review in the TUI, but non-interactive `rocm --yes ...` does not
execute provider-assisted plans automatically.

A request is planned exactly once, so the plan shown to the user is the plan
the provider gave: building a plan can call the provider, whose answers are not
guaranteed to be the same twice, and a second call could describe a different
command than the first. Three E2E scenarios in
[chat.feature](../tests/e2e-cucumber/features/chat.feature) hold this through the
real binary, against a mock chat provider that answers from a script (a
different plan on each call, via `MockServer::start_with_chat_script` in
[mock_server.rs](../tests/e2e-cucumber/src/mock_server.rs); steps in
[planner_steps.rs](../tests/e2e-cucumber/tests/e2e/planner_steps.rs)):

- `chat-10` (`chat-freeform-yes-plans-once`): `rocm --yes "serve a model"`
  asks the planning provider exactly once, prints the provider's plan, and is
  refused (non-zero exit, no `execution` section) rather than running it. This
  is also the scenario for the claim above that `--yes` does not execute
  provider-assisted plans.
- `chat-11` (`chat-assistant-plan-tool-plans-once`): the chat assistant's
  `natural_language_plan` tool asks the planning provider exactly once.
- `chat-12` (`chat-plan-tool-text-matches-action`): the same tool called
  directly through the hidden `rocm mcp-call` entry point asks the provider
  exactly once, and the JSON it returns agrees with itself: the rendered plan
  text (`structuredContent.text`) and the action it reports as what would run
  next (`structuredContent.action`) are both the provider's first answer, with
  the action marked `provider_assisted`.

```bash
cargo xtask e2e -- -n "chat-10"
cargo xtask e2e -- -n "chat-11"
cargo xtask e2e -- -n "chat-12"
```

All three run on the mock lane and need no GPU. The plan shown and the action
that would run can be compared only where both are reported, which is the
`natural_language_plan` tool (`chat-12`). The `--yes` surface refuses a
provider-assisted plan before dispatching it, so it never runs the plan's
command and shows only the plan text; for that surface the reuse of the
rendered plan is covered by the unit tests below.

A `serve` the provider proposes must also pass the four serve safety rules the
chat assistant's `rocm_command` is held to (no CPU device, no public bind, a
loopback host, managed serving), which one shared check in
[tool_policy.rs](../apps/rocm/src/tool_policy.rs) applies to both. Four more
mock-lane scenarios in the same feature file run `rocm "serve a model"` against
a provider whose plan breaks one rule each: `chat-13`
(`chat-planning-assistant-cpu-serve-refused`), `chat-14`
(`chat-planning-assistant-public-bind-serve-refused`), `chat-15`
(`chat-planning-assistant-non-local-host-serve-refused`) and `chat-16`
(`chat-planning-assistant-unmanaged-serve-refused`). Each asks the provider
exactly once, prints the CLI's own plan rather than the provider's, runs
nothing, and says why the provider's plan was not used. The two unit suites
that run one shared table of refused and accepted `serve` argvs are
`chat_refuses_each_unsafe_serve_and_proposes_nothing` and
`planner_refuses_each_unsafe_serve_and_plans_nothing`; deleting a rule from the
shared check fails both.

Focused coverage:

```bash
cargo test -p rocm --bin rocm provider_planner
cargo test -p rocm --bin rocm unsafe_serve
cargo test -p rocm --bin rocm freeform_execution_validation_rejects_provider_assisted_plans
cargo test -p rocm --bin rocm freeform_plan_dedup_prevents_provider_assisted_divergence
cargo test -p rocm --bin rocm freeform_execution_reuses_the_rendered_plan_without_rebuilding
cargo test -p e2e-cucumber --lib chat_script_tests
```

What the chat prints from a model, and what it offers to paste, is covered by
three more mock-lane scenarios in the same feature file (steps in
[chat_steps.rs](../tests/e2e-cucumber/tests/e2e/chat_steps.rs)), and the
error report every command prints by one in
[runtime_lifecycle.feature](../tests/e2e-cucumber/features/runtime_lifecycle.feature)
(steps in
[runtime_lifecycle_steps.rs](../tests/e2e-cucumber/tests/e2e/runtime_lifecycle_steps.rs)):

- `chat-21` (`chat-cli-reply-escapes-stripped`): a reply that conceals part of
  a line with SGR 8, retitles the window and writes the clipboard (OSC 52, and
  an 8-bit OSC) reaches stdout of `rocm chat --prompt` with no control
  character and no sequence payload, and the concealed text printed where it
  was. A title sequence the reply leaves open removes the rest of its own line
  only: the line after it (`Still here.`) is printed.
- `chat-22` (`chat-assistant-value-unsafe-to-paste-refused`): the assistant
  asks `install_sdk` for a folder whose name holds `&`, which `cmd.exe` acts
  on even inside the single quotes the line is rendered in. The CLI exits
  non-zero, asked the assistant once, and prints nothing to stdout; stderr
  holds the refusal, which names the character and says to run
  `rocm install sdk` with the value, and no `advanced manual command:` or
  `tool_call:` line. The user's own `rocm install sdk --dry-run` into that
  folder (therock-next-15's pip index fixture and installed `uv`) is
  accepted and names it as
  one argument. That nothing was installed is checked by the chat-turn unit
  tests in [providers.rs](../apps/rocm/src/providers.rs) listed below, not by
  the scenario.
- `chat-23` (`chat-assistant-plan-unsafe-to-paste-refused`): the assistant
  asks `natural_language_plan` to plan an install into the same kind of
  folder. The plan's `tool_call:` line would carry the folder, so the CLI
  refuses the plan the same way, with the refusal naming the plan for the
  assistant's request, and prints nothing to stdout.
- `runtime-lifecycle-32` (`runtime-lifecycle-error-report-carries-no-escape`):
  the error report every `rocm` command prints goes through the same cleaning.
  `rocm runtimes activate` with a runtime name carrying a window-title and an
  erase-line sequence fails, its report names the runtime with the sequences
  removed and holds no control character, and no runtime is active.

```bash
cargo xtask e2e -- -n "chat-21"
cargo xtask e2e -- -n "chat-22"
cargo xtask e2e -- -n "chat-23"
cargo xtask e2e -- -n "runtime-lifecycle-32"
```

The unit tests behind them: `sanitize_terminal_text`, `hides_or_moves_text`
and `is_display_altering` in [terminal.rs](../crates/rocm-core/src/terminal.rs)
(exact output for every introducer, an unterminated sequence ending at its
line, the glyph-shaper rule and the default-ignorable table's edges), the
paste-unsafe set in [shell_quote.rs](../apps/rocm/src/shell_quote.rs), the
model-only refusals, the serve option and character rules and the plan check
in [tool_policy.rs](../apps/rocm/src/tool_policy.rs) (including that the same
value passes `validate_chat_tool_call`, and that every tool that shows a
command line is checked on it), the model-versus-user split in [turn.rs](../apps/rocm/src/chat/turn.rs)
and [dash_seam.rs](../apps/rocm/src/dash_seam.rs), the chat turn against a
local model in [providers.rs](../apps/rocm/src/providers.rs) (a refused
folder, a refusal after a read-only check, a refused plan), the planner's
check in [freeform_planner.rs](../apps/rocm/src/freeform_planner.rs), the
status screen in [chat.rs](../apps/rocm/src/chat.rs), the error report as
written to stderr in [main.rs](../apps/rocm/src/main.rs), and the dashboard
agent's entry point in
[tools.rs](../crates/rocm-dash-tui/src/agent/tools.rs):

```bash
cargo test -p rocm-core terminal::
cargo test -p rocm --bin rocm shell_quote::
cargo test -p rocm --bin rocm tool_policy::
cargo test -p rocm --bin rocm chat::
cargo test -p rocm --bin rocm dash_seam::
cargo test -p rocm --bin rocm freeform_planner::tests::provider_planner_refuses
cargo test -p rocm --bin rocm providers::tests::a_
cargo test -p rocm --bin rocm tests::an_error
cargo test -p rocm-dash-tui --lib agent::tools
```

A request that does not fit the window the model was served with is explained
rather than relayed. `chat-24`
(`chat-context-overflow-is-explained-in-plain-language`) drives the Chat tab
against a mock endpoint that refuses the way a llama.cpp-backed server does,
with an `exceed_context_size_error` body, and requires the transcript to name
the window and what counts toward it while showing none of the provider's wire
detail. The unit tests beside the message fabricate that body, so nothing
otherwise held the tab to reaching the rewrite against an endpoint that
returns one:

```bash
cargo xtask e2e -- -n "chat-24"
cargo test -p rocm-dash-tui --lib chat_runtime
```

`rocm chat --provider local` without `--model` answers only through the
built-in assistant, so a ready server serving another model is named instead of
reported as missing. `chat-26` (`chat-local-ready-other-server-is-named`),
`chat-27` (`chat-local-no-server-fails`), `chat-28`
(`chat-local-ready-other-server-with-tools`), `chat-29`
(`chat-local-unserved-model-lists-ready-servers`) and `chat-30`
(`chat-local-tools-ignores-a-ready-model`) drive the CLI against a planted
non-assistant server, no server, the same server with `--tools`, a `--model`
nothing serves, and `--tools` with `--model` naming the ready server. Each
requires a non-zero exit with an empty standard
output and the message on stderr (the ready server listed by its `--model`
name with the command that uses it, `--tools` left out of that command with the
reason, or "No local assistant is running yet."). `chat-30` also requires that
the error says `--tools` uses only the built-in assistant and never says
"Without --model". `chat-26`, `chat-28`, `chat-29` and `chat-30` also require
that the served model never received the prompt (its readiness probe is not
the prompt), and `chat-26` then runs the command it was shown, split as a shell
would split it, and requires that the reply prints and the model receives the
prompt, which holds a space and shell metacharacters:

```bash
cargo xtask e2e -- -n "chat-26"
cargo xtask e2e -- -n "chat-27"
cargo xtask e2e -- -n "chat-28"
cargo xtask e2e -- -n "chat-29"
cargo xtask e2e -- -n "chat-30"
cargo test -p rocm --bin rocm chat::turn
```

Log browser smoke:

```bash
rocm logs
rocm logs --search server
rocm logs --service <service-id>
rocm logs --service <service-id> --follow   # Ctrl-C to stop following
```

While a first-time model download is running, `rocm serve <model> --wait` keeps
waiting, with no CLI-side stall limit or deadline (without `--wait`, piped output
stops after 45 seconds and a terminal at a stall or after 30 minutes), until the
server answers or its engine gives up
(vLLM and AIM stop after 5 minutes by default, see `ROCM_CLI_VLLM_READY_TIMEOUT_SECS`
and `ROCM_CLI_AIM_READY_TIMEOUT_SECS`; a vLLM engine that logs a fatal error stops its own wait within a poll of the line, but `--wait` checks that
the server is still running only between its 45-second readiness passes (`wait_past_readiness_budget` in
[`apps/rocm/src/service_launch/readiness.rs`](../apps/rocm/src/service_launch/readiness.rs)), so the failure can reach the user up to about 45 seconds
later; see `serve-72` (the summary), `serve-73` (the `--wait` failure), `serve-74` (the interactive failure) and `serve-75`
(a `--wait` on a server an earlier launch started, which names no cause) for what
the failure says and the unit test `a_fatal_engine_error_ends_the_readiness_wait_at_once` for the engine's timing);
either way an exit fails the command. `--wait` with `--verbose` is refused (`serve-43`); `--foreground` is refused
by the argument parser, covered by a unit test. Run the log follow above from a
second terminal to watch the download.

The no-log first-run path should report `no CLI logs found yet` without
creating the configured `data/logs` directory.

The log views read the end of a log through one bounded routine,
`rocm_core::tail_log_decoded`, and decode invalid text lossily. Scenario `logs-08`
plants an action log with a byte that is not valid text and checks that
`rocm logs --search` still finds every matching line. Scenarios `logs-09` and
`logs-10` (`rocm services logs`) and `logs-11` and `logs-12` (`rocm comfyui logs`)
plant an over-long single line and an empty file and check that only the empty
file is reported as having no output, with the wording checked against the file
on disk. Scenario `logs-15` plants a command log whose only line is that long and
checks that `rocm logs` lists it with a line saying no output could be shown
rather than printing `No logs found yet.`. The routine itself is covered by `cargo test -p rocm-core --lib log_tail`.

The `service_logs` tool (what the assistant and MCP clients call to read a
server's log) answers through `rocm_core::service_log_tool_summary`, so an empty
log (`has no log output yet`) and a log whose newest line is longer than the
4 MiB a log view reads (`none is shown: the newest line is longer than ...`, with
`newest_line_exceeds_read_bound` set in the structured reply) are not both
reported as zero lines read. The structured `lines` is the number of lines
returned and `lines_requested` the number asked for (scenario `logs-16` asks for
50 lines of a three-line log). The CLI's copy of the tool is run by scenarios
`logs-13`, `logs-14` and `logs-16` through `rocm mcp-call service_logs`; the daemon's copy
is covered by `cargo test -p rocmd --lib service_logs`, because the harness
drives only the `rocm` binary.

TUI log pagination focused tests:

```bash
cargo test -p rocm --bin rocm logs_browser
```

After opening `/logs` or `/logs --search <query>` in the TUI, use the arrow-key
menu instead of typing paging subcommands. `Left`/`Right` page the log browser,
`PageUp`/`PageDown` scroll the details, `R` refreshes, and the `Show file
locations` row reveals advanced paths only when needed.

Engine inventory smoke on native Windows:

```powershell
rocm engines list
```

The packaged Linux/WSL-only vLLM adapter should render
`runtime: unsupported_native_windows`, not `runtime: not found`.
`rocm serve <model> --engine vllm` and `rocm engines install vllm` take the
same decision and must exit non-zero with "vLLM is not supported on native
Windows", naming WSL/Linux and the Lemonade engine, before any runtime check,
download, or launch. Focused tests:

```powershell
cargo test -p rocm --test vllm_native_windows_gate
cargo test -p rocm --bin rocm platform_refusal
```

The e2e scenarios `serve-33`/`serve-34`/`serve-35` (`@requires-os:windows`) cover the
same refusal on the required Windows lane.
The vLLM live GPU acceptance script should return a clean skip on native
Windows. It remains a strict GPU-required test on Linux/WSL.

Managed-launch startup-death and record-write focused tests:

```bash
cargo test -p rocm --bin rocm service_launch::spawn::tests::a_child_that_exited_during_the_startup_window
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::an_engine_seen_dead_at_startup_is_never_signalled
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::an_engine_seen_dead_at_startup_is_never_handed
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::abandoning_a_launch_keeps_the_key
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::abandoning_a_launch_over_an_unreadable
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::abandoning_a_launch_does_not_recreate_a_removed_record
cargo test -p rocm --bin rocm service_launch::spawn::tests::a_stop_settled_while_the_engine_spawns
cargo test -p rocm --bin rocm service_launch::spawn::tests::a_publish_refused_by_a_
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::abandoning_a_launch_before_the_spawn
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::the_launch_does_not_own_a_record_a_stop
cargo test -p rocm --bin rocm service_launch::readiness::tests::a_stop_requested_during_the_wait
cargo test -p rocm --bin rocm service_launch::readiness::tests::the_advised_stop_frees_the_model
cargo test -p rocm --bin rocm service_launch::readiness::tests::record_wait_outcome_keeps_what_changed
cargo test -p rocm --bin rocm service_launch::readiness::tests::record_wait_outcome_does_not_recreate
cargo test -p rocm --bin rocm service_launch::spawn::tests::the_publish_applies
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::the_launch_does_not_publish_over
cargo test -p rocm --bin rocm service_launch::launch_transaction::tests::an_engine_seen_dead_before
cargo test -p rocm --bin rocm service_launch::spawn::tests::an_engine_that_dies_at_startup_keeps
cargo test -p rocm --bin rocm service_launch::spawn::tests::a_watched_spawn_seen_dead
cargo test -p rocm --bin rocm service_launch::readiness::tests::an_engine_that_exited_during_the_wait
cargo test -p rocm-core watched_detached_spawn   # Windows only
cargo test -p rocm-core observe_early_exit       # Windows only
```

They pin that an engine seen dead inside the 200 ms startup window fails the
launch naming its own log, on Windows from the exit code read through the
process handle `CreateProcessW` returned (not by re-checking a pid Windows may
already have reused); that cleanup never signals such an engine, since its pid is
free; and that the launch's writes after its claim — the `running` record, the
`stopped` mark of a failed launch, the readiness verdict — go to the record as it
is on disk, so a `rocm services stop` made meanwhile keeps its stop marker and, once
settled, its `stopped`, and a `rocm services remove` is not undone by re-creating the
record. A stop counts from the moment it writes its marker, while the record still
reads live, not only once it has settled: the publish then refuses and the failed
launch terminates the engine the stop never saw, and a failed launch that spawned
nothing leaves the claim to the stop instead of deleting it.
A serve whose server is stopped during its readiness wait fails (non-zero exit) saying
a stop was requested for it while it was starting, instead of reporting a launch, and while
that stop is still running it names `rocm services stop <id> --yes` to run before serving
again, since reuse would otherwise take the service being stopped
(`the_advised_stop_frees_the_model_a_stop_in_flight_still_holds` runs that stop, confirmed,
and checks reuse before and after); one whose
server exited on its own during the wait (a record settled without a stop marker) fails
saying it exited and naming `rocm logs --service <id>`. Each of those writes reads
the record and then writes it, with no lock against a stop, so a stop landing
between the two is still overwritten: the tests pin the narrowed race, not a
closed one. The publish applies only the launch's own fields (engine and
supervisor identities, `running`) over the record on disk, and a failed launch's
cleanup leaves the endpoint key of a record a restart took over, or of one it
cannot read, which it audits. A publish refused by a stop or a removal, and the
cleanup terminating the engine it then names, run on the required Windows lane too
(`a_publish_refused_by_a_*`, with a real child and a tree kill there).
The `watched_detached_spawn_*` tests, and the one that drives the watch's failed wait
and failed exit-code read (`observe_early_exit_*`), run on the required Windows lane.

`serve-69` (`@id:serve-managed-engine-dies-at-startup`) is the black-box half: an
`e2e-test-hooks` build scripts the managed engine's death (the spawned `rocm`
gets an argument it rejects), and the scenario checks that the serve fails naming
the engine's own log, that the record left on disk reads `stopped` and names no
pid, and that serving the same model again reaches the engine launch again. It
carries no host tag, so every lane built with the hooks runs it, including the
self-hosted Windows lane; the required `windows-build-and-test` lane builds
without the hooks and does not. Run it locally with:

```bash
cargo xtask e2e -- -n "serve-69 "
```

Serve resolver focused tests:

```bash
cargo test -p rocm --bin rocm serve_engine_selection
```

These tests verify that explicit/configured engines still win and shared model
recipes only choose a preferred engine when no user/default engine is set.

Interactive `rocm serve` (a terminal, without `--verbose` or `--foreground`)
keeps a status line through download, load, and health until the server can
serve or that wait fails. A download that is still moving is not cut off at
45 seconds, and a failure names `rocm logs --service <service-id>` and
`rocm services stop <service-id> --yes` instead of printing
`Deployment summary (not ready yet)`. The wait fails when the engine fails or
exits, a download percent below 100 stops for 3 minutes (`DOWNLOAD_STALL`; a line at 100% is judged as loading), the endpoint
has not listed the model, with no log, for 5 minutes (`SILENT_UNREACHABLE`, equal to `SILENT_LOAD`), a load line
stops changing for 5 minutes (`SILENT_LOAD`), or after 30 minutes
(`rocm_core::SERVE_STARTUP_DEADLINE`). Engine log lines are masked of
credentials before they are shown (`redact_log_line`). Once the endpoint lists the model,
the one-token inference request is not sent every poll: it backs off from 1
second to `INFERENCE_PROBE_RETRY_INTERVAL` (15 seconds), timed from when the
previous request returned (`InferenceProbeThrottle`, tested under a fake clock
by `inference_probe_backs_off_to_the_retry_interval_after_listing`). `rocmd` does not
restart a live `running` service whose endpoint does not answer, or a live
`starting` one past the stale-start window, while it is younger than that
deadline (a pid whose recorded start time does not match is not live); a
recoverable engine healthcheck is still restarted.
Piped output, or a redirected stderr (`ServeStartupPolicy::for_background_serve`), keeps the 45-second status budget. Like `--wait`, the
interactive wait first prints the service id, `rocm logs --service
<service-id> --follow` and a public bind's key (`announces_wait` in
[start.rs](../apps/rocm/src/service_launch/start.rs)), since it can fail
without printing a summary; `--wait` keeps its own wait, with no CLI-side
stall limit or deadline. A wait that ends because the engine failed or the
process exited settles the record the way a `--wait` does (`stopped`, or the
engine's own `failed`), records an audit event and adds the same memory
guidance (a `--wait` that sees the server exit now records the event too);
when the engine failed but its process is still up, the message names the
stop command. Only a stall or the
deadline leaves the server running for the background helper to supervise.
Scenario `serve-64` in `model_serving.feature` drives it under a PTY. It
needs a live engine, so it is `@requires-gpu` and runs on the GPU lanes only,
and it is `@requires-os:linux` like every other PTY scenario (the harness's
ConPTY path is not a validated contract; see `dash.feature`'s header), so the
native-Windows GPU lane skips it;
it checks the wait line, that the named `rocm logs --service` command runs,
and that the serve exits 0 with the model listed. Scenario `serve-65` is the
failure side on the no-GPU mock lane: with `ROCM_E2E_SIMULATE_STARTUP_EXIT=1`,
an `e2e-oom-fault-injection` build (Linux only) spawns a stand-in engine that
logs one line and exits during startup, in place of the real child. It checks
the non-zero exit and the "server process exited" message, runs the
`rocm logs --service` command the failure names, and checks the record is
`stopped` (`cargo xtask e2e -- -n "serve-65"`). The stall, deadline and
engine-failed branches need a controllable engine, so `decide_serve_startup` and `wait_for_serve_startup` in
[serve_progress.rs](../apps/rocm/src/serve_progress.rs) are the state matrix,
covered by:

```bash
cargo test -p rocm --bin rocm serve_progress
cargo test -p rocmd recovery_leaves_a_live
```

Public-endpoint authentication focused tests:

```bash
cargo test -p rocm --bin rocm resolve_endpoint_auth
cargo test -p rocm --bin rocm endpoint_client_config
cargo test -p rocm --bin rocm api_key_client_config
cargo test -p rocm --bin rocm public_bind_fails_closed
cargo test -p rocm --bin rocm restart_refuses_a_public_service
cargo test -p rocm-core generate_endpoint_api_key
cargo test -p rocm-engine-protocol endpoint_api_key
cargo test -p rocm-core is_public_bind_host
cargo test -p rocm-core endpoint_key
cargo test -p rocm --bin rocm the_command_a_respawn_refusal_names_clears_the_refusal
cargo test -p rocm --bin rocm the_stop_a_refusal_names_is_harmless
cargo test -p rocmd server_recover_passes_
cargo test -p rocmd supervising_a_
cargo test -p rocmd server_recover_refuses_a_keyless_public_service
cargo test -p rocmd apply_endpoint_key_env
```

Collision-safe port selection, focused tests:

```bash
cargo test -p rocm --bin rocm -- serve_port::
cargo test -p rocm --bin rocm automatic_selects_against_real_loopback_listeners
cargo test -p rocm --bin rocm concurrent_auto_transactions_publish_distinct_ports
cargo test -p rocm --bin rocm concurrent_equivalent_transactions_converge_on_one_record
cargo test -p rocmd recovery_waits_for_the_allocation_lock_and_refuses_an_occupied_port
```

Omitting `--port` on the default loopback host scans `11435..=11535` for a
candidate neither reserved by a live managed-service record nor occupied on the
OS ([`serve_port.rs`](../apps/rocm/src/serve_port.rs)), under the same `services/launch.lock` that serializes
every other managed launch and `rocmd` recovery attempt. An explicit `--port`
on a non-default `--host` is still required: automatic selection only probes
`127.0.0.1` and refuses to guess elsewhere.

A loopback bind (`rocm serve <model>`, default `127.0.0.1`) stays
credential-free. A public bind (`--host 0.0.0.0 --port <port> --allow-public-bind`) requires an
API key: pass one with `--api-key` / the `ROCM_SERVE_API_KEY` environment
variable, or let one be generated. The key is handed to the engine via a key
file (never argv), persisted as a per-service file (not the OS keychain, which
is unavailable on headless serving hosts), and printed once as client
configuration — it must never appear in `rocm services`, `rocm logs`, or the
audit log. Only the serving user can read the key file: it is mode 0600 on Unix
and has a protected DACL granting only that user on Windows, and every store
replaces it with a freshly created owner-only file, so permissions loosened in
place do not survive a re-store. Verifying that the running server actually
*rejects* an unauthenticated request requires a live engine. For vLLM that is
the `@nightly` GPU scenario `serve-vllm-key-guards-every-route` (serve-61),
which runs in the nightly runs on Instinct GPUs (see "vLLM endpoint-key
coverage" below). For AIM it is the `@nightly` scenario
`serve-aim-key-guards-every-route` (serve-63; see "AIM endpoint-key coverage"
below), and `rocm serve` with AIM also checks it itself before serving. For
the other engines no test yet asserts that the running server refuses a keyless
request. The unit tests cover key policy, generation, the owner-only key file
(including one whose permissions were loosened before a re-store, and on the
Windows build job the DACL read back from disk), and key-file resolution. The
tests that fail without the repair of a loosened key file are `restoring_a_key_over_a_loosened_file_makes_it_0600_again`
in [`endpoint_keys.rs`](../apps/rocm/src/endpoint_keys.rs), `write_owner_only_file_atomically_tightens_a_loosened_file`
in [`atomic_write.rs`](../crates/rocm-core/src/atomic_write.rs), and on Windows
`write_owner_only_file_atomically_replaces_a_loose_dacl_with_an_owner_only_one`
in [`atomic_write.rs`](../crates/rocm-core/src/atomic_write.rs), which starts from a destination whose DACL grants Everyone. `serve-59` (`@id:serve-endpoint-key-readable-by-owner-only`
in [model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature))
guards fresh-create behaviour only: it checks that a real serve's newly
written key file is mode 0600 on the Linux GPU lanes, which held before this
repair too, so it is a guard against a regression in that path, not evidence
for the repair.

```bash
cargo test -p rocm-core --lib owner_only
cargo test -p rocm --bin rocm endpoint_keys
```

The same requirement holds across respawns, because the invariant belongs to the
recorded *host*, not to the key file: a service recorded on a public host refuses
to respawn once its key is gone, rather than coming back unauthenticated. That
covers `rocm services restart` and `rocmd`'s recovery supervisor, and the refusal
happens before anything is stopped, so it cannot take down a running service.
Both binaries apply the same guard, `rocm-core`'s
`ensure_public_service_has_endpoint_key`, so the refusal reads the same for a
launch, a restart and a daemon respawn bar the action it names and, for a fresh
launch, why the key is missing (nothing stopped, so it is not told a stop
dropped it); the `rocm serve <model> …` command it names keeps the recorded
port (always, since a launch that leaves `--port` out is given one from
`11435..=11535`, which a tailnet or proxy mapping that publishes the service
does not follow), the recorded host unless it is exactly the default one (a
padded or re-cased `127.0.0.1` is a public bind to the guard and to `rocm serve`,
so it is printed, quoted, with `--allow-public-bind`, where leaving it out would
bring the service back on the default host with no key), the public-bind opt-in and `--require-api-key`, so following it does not bring
the service back somewhere else; the guard takes the port the record holds, and
the model stays a placeholder because it does not decide where the endpoint is.
The host is printed shell-quoted (`rocm-core`'s `posix_shell_quote`, as every
other printed command quotes a value), because a host such as `[::1]` is a glob
pattern to bash and zsh and would otherwise relaunch the service on another host
or not at all; a test reads the printed command back through a real `sh` in a
directory with files a glob could match and parses the words with the real
`rocm serve` parser. A restart or respawn is of a recorded
service that may still be running, and `rocm serve` reuses a running service
for the same engine and model and discards the key it generated for that
attempt, so the refusal names `rocm services stop <id> --yes` before the launch
(a fresh launch records nothing and names no stop). The unit tests check each
caller's text
against the guard's and pin the guard's arguments at every call site (`rocm`'s
restart and launch, `rocmd`'s supervisor before its manifest write and at the
spawn, and its recovery watcher), and follow the named command for every start
and host through the real parser, `serve`'s own port and key policy and the key
file it stores, checking that it binds the host the service recorded; for a
recorded service that is still running they follow the stop and then the launch
through the real stop and the real reuse in the spawn, and show that the launch
alone leaves the service keyless (`a_running_service_is_stopped_before_its_relaunch_so_the_advice_clears_the_refusal`).
A stop therefore drops the key only once it has confirmed the engine is gone —
otherwise the CLI would lock itself out of a service that is still running and
still enforcing the key — and the deferred cleanup lands on the liveness refresh
that later observes the process dead. `service-stop-01`
(`features/service_stop.feature`) covers `services stop` succeeding against a
running record on the mock lane and the record being persisted as stopped, and
`service-stop-02` covers the key being dropped once the daemon's `stop_server`
confirms a stop. `service-stop-09` covers a `services restart` of a public server whose key is
gone being refused, naming a `rocm serve` command that `rocm` accepts, with the
running server left running, and `service-stop-10` covers the same restart of a
loopback server that was launched with `--require-api-key`, and `service-stop-11`
covers the stop that refusal names, run as printed on a server that has
already stopped, which is the usual way to the refusal; a restart that goes
ahead remains unit-tested only. Reusing a running service for a
`--require-api-key` request it never had is refused rather than silently
upgraded — `serve-24` (`features/model_serving.feature`, Lemonade GPU lane,
Linux-only since the Windows managed Lemonade spawn can't enforce the key)
covers the local refusal and that its printed stop hint actually clears it;
`remote-15` (`features/remote.feature`, `@requires-docker`) covers the same
refusal on `rocm remote serve`, reusing the fake remote's own deterministic
service id.

`rocm services remove` / `rocm services prune` are the one place a key file is
dropped for a service that was never stopped: the record itself is being
deleted, so keeping its key would strand an owner-only secret belonging to a service
that can no longer be restarted. They also delete any copy of the key a save
killed part-way left beside it (`<id>.endpoint-key.tmp-<pid>-<millis>-<n>`):
`remove` with its record, and `prune` with its record or, when the record is
already gone, as a leftover under the same age rule. That copy is recognised
only by the exact name the shared atomic writer gives it, so another service's
key whose id happens to contain `.tmp-` is never taken for one. Neither will touch a record the liveness
refresh still reads as running, and `prune` re-checks liveness immediately
before each delete — but the check and the delete are not atomic, so that
narrows the race against a concurrent `restart` rather than eliminating it.
`features/service_record_cleanup.feature` covers both commands on the mock lane.
Its scenarios assert mainly on the files left on disk, because the defect they
exist to fix is a file being left behind, which a summary claiming success
cannot reveal; where they read the output it is for what the user must be
told, such as the log path before a removal. `service-cleanup-01` plants an
interrupted-save key copy beside a record and checks `remove` deletes it and
counts it in `files removed:`; `service-cleanup-03` plants one for the record
`prune` removes and checks it goes with that record, and one for a record
already deleted by hand and checks `prune` previews and sweeps it. The unit
test `services_prune_takes_a_pruned_records_staged_endpoint_key` in
[service_records.rs](../apps/rocm/src/service_records.rs) covers the first of
those too, and its neighbours there cover the age rule and what the sweep
leaves alone.

Every command that takes a service id (`services stop`/`restart`/`logs`/`remove`
and `rocm logs --service`) reads the record through one loader,
`ManagedServiceRecord::read_manifest` in
[service_record.rs](../crates/rocm-core/src/service_record.rs), which `rocmd`
shares too. An id with no record fails with one plain line pointing at
`rocm services list --all` and no OS error under it; a record that exists but
cannot be read or parsed keeps its cause. The loader's unit tests cover all
three cases, and `features/service_unknown_id.feature` (`service-unknown-01`
through `-05`, mock lane) runs each command against a missing id, asserting
the exit code and the exact error together, then runs the listing command the
error names to confirm it works and does not list the id.

`prune`'s leftover sweep carries a second, unrelated race: a file with no record
beside it is also what a *launch in progress* looks like, because `rocm serve`
writes the owner-only endpoint key before it writes the record, and `--any-age` leaves
no age rule to hide that window behind. `serve` already holds the shared
managed-launch lock across both writes, so `prune` acquires the same lock before
it reads the directory.

Testing that is awkward, because `FileLock::acquire` blocks and has no `try_`
variant: a test that took the lock and then called `prune` on the same thread
would simply deadlock. Both tests therefore stage the launch from a second
thread and let the code under test block on it.

- `services_prune_waits_for_the_managed_launch_lock_before_sweeping`
  ([`apps/rocm/src/service_records.rs`](../apps/rocm/src/service_records.rs)) holds the lock on the main thread with only the key
  written, runs `prune` on a worker, asserts the worker does *not* report
  completion while the lock is held, then publishes the record and releases.
  Two assertions fail independently if the acquire is removed: that negative
  wait, and the endpoint key still being on disk with its original value. The
  second only works because the record is published with
  `plant_service_record_without_its_key` — the full planter rewrites the key, and
  a rewritten key is present at the end whether or not the sweep deleted it,
  which would leave only the timing assertion doing real work. The negative wait
  in turn cannot pass vacuously: the worker physically cannot report anything
  without first holding a lock the main thread has.
- `service-cleanup-07` does the cross-process half, which the unit test cannot:
  a thread holds the real `launch.lock` with `rocm_core::FileLock` while a
  separate real `rocm services prune --any-age --yes` process runs, and only
  publishes the record after a fixed delay sized to outlast that process's
  startup. A fixed delay against a variable startup fails one-sidedly in the
  unhelpful direction — a slow runner lets the prune arrive after the record is
  already published, where the key survives for a reason unrelated to the lock.
  The scenario's discriminating assertion is the key surviving, and it only
  discriminates while the prune's startup is shorter than the hold. The wall
  clock it also asserts (`the prune blocked until the launch published its
  record`) is a one-sided sanity bound, not a cure for that: `cli_elapsed`
  brackets the whole child process, so a long elapsed time does not establish
  that the prune blocked on the lock. It catches a prune that returned *too
  fast* to have waited; it cannot catch one that was merely slow to start.

Both go red if the `FileLock::acquire` is removed from
`prune_managed_service_records`, and `services_prune_sweeps_engine_state_left_behind_by_a_deleted_record`
still pins that real leftovers are swept at any age, so a fix that simply
stopped sweeping could not pass either.

What neither pins is the lock's *scope*. `prune_managed_service_records` argues
for holding the guard across the apply phase as well as the scan, and both tests
still pass if it is released after the plan is built. That is not an oversight to
fix with another test: the only behaviour the wider span changes needs a service
id to repeat across runs (a backwards clock step), and a test that instead tried
to slip a launch in between the two phases would be racing a microsecond-wide
window and would pass on a timing-lucky run rather than flake. The scope is a
documented conservative choice, not a covered property.

Windows + Lemonade note: the Windows *managed* native-Lemonade server is launched
via `spawn_hidden_console_with_log`, whose env-override API is path-valued only,
so it cannot receive the value-typed `LEMONADE_API_KEY` that Lemonade's server
reads. Rather than launch an unauthenticated public server, `rocm serve` **fails
closed** on that exact combination (public bind + `--engine lemonade` + Windows)
and directs the user to `--engine vllm` or a loopback host. vLLM (Linux and WSL)
and AIM, both via `VLLM_API_KEY` plus the `rocm_cli_vllm_auth` middleware
described below,
direct llama-server serving (via `--api-key-file`),
and Lemonade on non-Windows are all fully supported. Teaching the Windows
detached-spawn primitive to carry a value-typed override (so Windows Lemonade can
serve public with auth) is tracked as a separate follow-up.

Lemonade backend pin restore focused tests (the restore after a kept alignment
pin stops installing; `docs/engine-plugins.md`, section "Lemonade backend
alignment on engine install"):

```bash
cargo test -p rocm-engine-lemonade restore
cargo test -p rocm-engine-lemonade equal_pin
cargo test -p rocm-engine-lemonade failed_retry
```

They assert each warning together with the real state it describes: the pin
file, the ROCm backend directories (including a partial build the first attempt
left), and that a missing or mismatched cached archive triggers no download.
No Gherkin scenario covers the restore: it needs a runtime tree that already
holds a stale pin and a live backend download, which only a gated hardware lane
has. The Windows Strix Halo e2e lane's prewarm step (`rocm engines install
lemonade` against the shared tree) reaches the restore only on a runner whose
shared tree still holds a stale pin; on a healthy runner the install succeeds and
the restore never runs, so a green lane does not show that it works.

Lemonade failed-alignment record focused tests (ROCMAI-437; a failed
alignment is not repeated by the next install for 24 hours; see
[Lemonade backend alignment on engine install](engine-plugins.md#lemonade-backend-alignment-on-engine-install)):

```bash
cargo test -p rocm-engine-lemonade --lib -- alignment_record:: \
  backend_alignment::tests::a_record backend_alignment::tests::an_unreadable_record \
  backend_alignment::tests::with_no_record backend_alignment::tests::a_failed_alignment_is_not_repeated \
  backend_alignment::tests::a_skipped_alignment backend_alignment::tests::the_opt_out_leaves_a_record \
  backend_alignment::tests::a_verified_alignment_removes_the_record \
  backend_alignment::tests::align_revert_restores_the_backend_dir \
  install::tests::reinstall_removes_the_record_of_a_failed_alignment
```

The filters are module-qualified because a bare `record` also matches unrelated
tests of Lemonade's install record and server state.

The tests are in
[alignment_record.rs](../engines/lemonade/src/alignment_record.rs) and
[backend_alignment.rs](../engines/lemonade/src/backend_alignment.rs), one per
state of the record described in the section linked above, and their names say
which: no record (`with_no_record_the_alignment_runs_as_before`), one that
applies (the regression test,
`a_failed_alignment_is_not_repeated_by_the_next_install_within_a_day`: the
second install calls no alignment tier and installs without forcing, and its
notice is asserted with the pin file), one that applies checked before the
backend probe starts `lemond`
(`a_record_that_applies_skips_before_the_backend_probe_runs`), one for another
ROCm version, one for another pin
(`a_record_for_another_pin_does_not_skip_the_alignment`), one from another
Lemonade version
(`a_record_from_another_lemonade_version_does_not_skip_the_alignment`), one a
day old, one an early exit never consults (one table test,
a row per exit, with an unreadable record on disk), an unreadable one past
those exits (removed with a warning on every path: probe error, Vulkan and
ROCm, in `an_unreadable_record_is_removed_with_one_warning_on_every_path`; and,
on the ROCm-probe path only, the probe asserting from inside that the removal
and warning came first, in
`an_unreadable_record_is_removed_and_reported_before_the_backend_probe_runs`), one that cannot be removed either, one that cannot be written, one
a later verified alignment removes, one that cannot be removed after that
alignment, a revert whose install fails writing none (asserted in
`align_revert_restores_the_backend_dir_when_the_fallback_install_fails`), the
opt-out leaving one alone, and a skipped alignment whose install fails
(`a_skipped_alignment_whose_install_fails_reports_the_error_and_claims_nothing`:
its error chain asserted in three rows, `lemond` not starting, a transient
failure and the backend retry's own advice, each with the kept record and no
notice). Removal by `--reinstall` is
`reinstall_removes_the_record_of_a_failed_alignment` in
[install.rs](../engines/lemonade/src/install.rs), and
`the_record_file_name_matches_the_one_the_e2e_steps_hard_code` reads the e2e
steps' copy of the record's file name, so the two cannot drift. The scenario
`runtime-lemonade-backend-alignment-failure-remembered` (runtime-33 in
[runtime_setup.feature](../tests/e2e-cucumber/features/runtime_setup.feature))
runs the two installs for real on the `@nightly @requires-gpu` Lemonade lanes
(not under WSL2); it targets ROCm 7.99.0 through
`ROCM_E2E_LEMONADE_ALIGNMENT_TARGET_VERSION`, compiled only into the
`rocm/e2e-test-hooks` build.

vLLM endpoint-key coverage: `VLLM_API_KEY` on its own makes vLLM check the key
only under a fixed set of path prefixes (`/v1` and a few others), while the
server also answers routes such as `/invocations`, `/tokenize` and `/metrics`.
So a keyed vLLM launch also passes `--middleware
rocm_cli_vllm_auth.RequireEndpointApiKey`, an ASGI middleware compiled into the
binary
([rocm_cli_vllm_auth.py](../crates/rocm-engine-protocol/src/rocm_cli_vllm_auth.py),
shared by both engines that run vLLM through
[endpoint_auth.rs](../crates/rocm-engine-protocol/src/endpoint_auth.rs)), written
under the engine's data directory at launch and put on the server's
`PYTHONPATH`. It
requires the key on every route except `GET`/`HEAD /health` and CORS
preflights, and raises instead of constructing when the key is empty, so a
server that loaded it never answers a request unchecked.

```bash
cargo test -p rocm-engine-protocol endpoint_auth
cargo test -p rocm-engine-vllm endpoint_auth
cargo test -p rocm-engine-vllm vllm_serve_args
```

The `rocm-engine-protocol` `endpoint_auth` tests run the shipped middleware
under `python3` with a standard-library ASGI harness (they fail, rather than
skip, when `python3` is missing on Linux), so the per-route behavior is covered
on every PR without a GPU. The `vllm_server_command` tests assert, on every PR, that a keyed launch
gets the `--middleware` argument, `VLLM_API_KEY`, and the middleware directory
at the front of `PYTHONPATH` ahead of the runtime's own entry, together, and
that an unkeyed launch gets none of them:

```bash
cargo test -p rocm-engine-vllm vllm_server_command
```

What no unit test covers is the call in `spawn_vllm_server` that hands the
resolved endpoint key to `vllm_server_command`: that spawn path probes the host
(OpenMPI, libatomic, libnuma) before it builds the command, so only a real
launch exercises it.

That a real vLLM server loads the middleware and refuses keyless calls is
covered by the `@nightly` GPU scenario `serve-vllm-key-guards-every-route`
([model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)),
which runs in the scheduled nightly runs on Instinct GPUs, where vLLM is the
serving engine: the shared GPU queue's Instinct lanes, MI300X and MI350P among
them ([nightly-on-the-queue.md](nightly-on-the-queue.md)). Those run after merge,
not per PR. It is not tagged `@merge-queue`:
the merge queue runs no lane where vLLM is the engine (the gfx942 queue lane does
not run on `merge_group`), so under that tag it would run nowhere. To run it on a
branch before merge, run it on a gfx942 host with a scenario-name filter, which
bypasses the harness's tag gates (`@nightly` included), so the scenario runs
without `E2E_INCLUDE_NIGHTLY`:

```bash
cargo xtask e2e -- --name '^serve-61 '
```

`e2e-selfhosted.yml` has no dispatch input for a name filter on gfx942: its
`gfx942-queue` platform runs the queue's release-channel suite, and `name_filter`
and `include_nightly` do not reach the queue.

Lemonade backend selection and alignment focused tests (reading the
`llamacpp` rows out of `lemonade backends` when other recipes have indented
rows of their own, and the second alignment attempt choosing the newest
`lemonade-sdk/llama.cpp` release that ships the archive for the active ROCm
version rather than the newest release, and reading Lemonade's
`update_required`/`update_available` backend states, and skipping a warning
line inside the table, even one with a state word in it):

```bash
cargo test -p rocm-engine-lemonade llamacpp_backend::tests::parse
cargo test -p rocm-engine-lemonade llamacpp_backend::tests::another_recipes_backend
cargo test -p rocm-engine-lemonade llamacpp_backend::tests::update_states
cargo test -p rocm-engine-lemonade llamacpp_backend::tests::a_warning
cargo test -p rocm-engine-lemonade llamacpp_backend::tests::a_field_wider
cargo test -p rocm-engine-lemonade backend_alignment::tests::tier2
cargo test -p rocm-engine-lemonade backend_alignment::tests::align_falls_through_to_tier2
cargo test -p rocm-engine-lemonade backend_alignment::tests::align_downloads_nothing
cargo test -p rocm-engine-lemonade backend_alignment::tests::align_goes_straight_to_tier2
cargo test -p rocm-engine-lemonade backend_alignment::tests::release_ships_asset
cargo test -p rocm-engine-lemonade backend_alignment::tests::llamacpp_asset_name
```

They run on fixtures: the `lemonade backends` table Lemonade 2026.44.1 prints,
and a release listing shaped like the real one. The live paths (a real
`lemond`, the GitHub listing, a real backend install) run only on the gated
Lemonade GPU lanes.

AIM endpoint-key coverage: an AIM container bundles vLLM, so the same gap
applies to it. A keyed AIM launch
([endpoint_auth.rs](../engines/aim/src/endpoint_auth.rs)) bind-mounts the
middleware's directory read-only at `/opt/rocm-cli/python`, prepends that to
the container's `PYTHONPATH` (keeping the caller's or the image's value) and
adds `"middleware"` to `AIM_ENGINE_ARGS` (keeping any arguments already there),
all through the container's env file. Since the container's vLLM is not under
rocm-cli's control, `serve_http` then calls `POST /tokenize` without the key
once the container is ready, and stops the container and fails unless that is
refused with `401`.

```bash
cargo test -p rocm-engine-aim endpoint_auth
cargo test -p rocm-engine-aim keyed
cargo test -p rocm-engine-aim run_args_mount
```

These cover the env and mount built for a keyed launch against one without a
key (including an image whose own `PYTHONPATH` and `AIM_ENGINE_ARGS` must
survive), the launch refused when the image's config cannot be read or its
`AIM_ENGINE_ARGS` cannot carry the middleware, and the refusal against a fake
server (`spawn_fake_server`) that does or does not check every route. That a
real AIM image applies `AIM_ENGINE_ARGS` and loads the middleware is covered
only by the `@nightly` scenario `serve-aim-key-guards-every-route`, which has
the same Docker caveat as `serve-26` and `serve-27` above.

Engine recipe adapter contract focused tests:

```bash
cargo test -p rocm-engine-protocol engine_recipe_hint_roundtrips_through_resolve_request
cargo test -p rocm --bin rocm engine_recipe
cargo test -p rocm-engine-lemonade engine_recipe
cargo test -p rocm-engine-vllm engine_recipe
```

These tests verify that signed-index engine-specific recipe metadata is mapped
into the versioned engine protocol hint, and that each first-party adapter
accepts matching hints, rejects mismatched engine ids or contract versions, and
echoes accepted hints from `resolve_model`. First-party launch commands also
apply accepted engine recipe `required_flags`; mismatched hints are rejected
instead of being silently ignored.

Contained update-check automation tests:

```bash
cargo test -p rocmd therock_update_contained_mode_runs_read_only_check_without_queueing
cargo test -p rocmd therock_update_contained_mode_records_update_available_without_applying
cargo test -p rocmd therock_update_contained_mode_uses_restricted_check_updates_tool
cargo test -p rocmd therock_update_notify_if_newer_uses_restricted_notification_contract
cargo test -p rocmd sandbox_check_updates_value_is_read_only_and_preserves_output
cargo test -p rocmd sandbox_check_updates_value_marks_runtime_update_available
cargo test -p rocmd sandbox_driver_plan_value_is_read_only_and_preserves_output
cargo test -p rocmd watcher_policy_maps_modes_to_decisions
```

Manual Windows smoke:

```powershell
rocmd sandbox-run check_updates --allow-native-fallback
rocmd sandbox-run driver_plan --allow-native-fallback
```

The JSON output should include `mutating: false` and the captured
`rocm update` stdout for `check_updates`. Its `status` is `checked` when no
runtime update is reported, `update_available` when the read-only report
contains `status=update_available`, or `error` when the check fails.
Contained `therock-update` consumes the restricted `check_updates` tool result
and records a `notify_if_newer` notification/audit event only for the
`update_available` case, while still leaving proposal history empty.
`driver_plan` should include `status: planned`, `mutating: false`, and captured
`rocm install driver --dkms --dry-run` stdout. Neither tool must apply updates
or execute driver commands.

Restricted sandbox tool API tests:

```bash
cargo test -p rocmd sandbox_tool_cli_values_cover_restricted_plan_api
cargo test -p rocmd sandbox_tool_examine_snapshot_is_read_only
cargo test -p rocmd sandbox_tool_list_servers_returns_records
cargo test -p rocmd sandbox_tool_list_servers_first_run_returns_empty_list
cargo test -p rocmd sandbox_tool_requires_service_id_for_restart
cargo test -p rocmd sandbox_tool_restart_server_reports_missing_service
cargo test -p rocmd sandbox_tool_requires_service_id_for_stop
cargo test -p rocmd sandbox_tool_stop_server_reports_missing_service
cargo test -p rocmd sandbox_tool_stop_server_updates_manifest_and_skips_current_pid
cargo test -p rocmd sandbox_tool_stop_server_reports_an_unconfirmed_stop
cargo test -p rocmd mcp_stop_server_reports_an_unconfirmed_stop_as_an_error
cargo test -p rocmd mcp_stop_server_reports_a_confirmed_stop_as_success
cargo test -p rocmd the_stop_request_is_recorded_before_any_process_is_signalled
cargo test -p rocmd a_stop_keeps_what_another_writer_persisted_while_it_ran
cargo test -p rocmd a_stop_does_not_clear_processes_recorded_while_it_ran
cargo test -p rocmd sandbox_tool_notify_user_is_read_only
cargo test -p rocmd sandbox_runner_native_fallback_records_audit
```

These cover the plan-listed restricted internal tool API: `check_updates`,
`examine_snapshot`, `list_servers`, `restart_server`, `stop_server`,
`prefetch_artifact`, and `notify_user`, plus the plan-derived `driver_plan`
read-only extension. Read-only tools must report `mutating: false`;
`notify_user` must record a local notification audit event; server restart/stop
must require an explicit service id; sandbox-run native fallback or Linux
bubblewrap isolation must still execute only this internal tool API and record
a sandbox audit event. `stop_server` — the sandbox tool and the MCP tool alike —
reports a stop only once every recorded process is confirmed gone: otherwise
the sandbox tool reports `status: stop_unconfirmed`, the MCP tool answers with
`isError: true`, and the manifest keeps its PIDs and any endpoint key. `rocm
services stop --yes` takes the same verdict from its own stop: it prints `Local
server stop not confirmed` on stderr instead of `Local server stopped`, and
exits non-zero. Its lines follow each recorded PID's outcome (`pid_outcomes`,
as in `rocmd`): a `timed_out` process, or one under it, did not exit; an
`unverified` one is not signaled and gets an OS command to check on it. Like
`rocmd`'s MCP answer it names no command to run the stop again, because
`terminate_verified` reports a dead recorded process as `already_gone` without
looking at the tree under it, so a second stop could confirm while a process
under it still runs. When the stop answers unconfirmed, the attached `rocm serve`
Ctrl-C stop prints the same report on stderr, signals nothing further, exits
with an error and records an `error` audit event; when the stop itself fails,
it notes the stop's error on stderr, signals the child the session launched
directly, exits 0, and records whether that signal worked, adding a second
stderr `note:` when it did not (`cargo test -p rocm --bin rocm services_stop_` and
`cargo test -p rocm --bin rocm attached_ctrl_c_`).

`rocm services stop` and `rocmd`'s `stop_server` terminate the processes a
record names through one routine,
[`terminate_recorded_service_pids`](../crates/rocm-core/src/proc_lifecycle.rs),
and wait `MANAGED_STOP_GRACE` for each; neither binary keeps a copy. The
routine is tested in `rocm-core` (`cargo test -p rocm-core proc_lifecycle::`):
the supervisor is visited before the engine, each PID with its own start-time,
a PID recorded under both roles once, and the stopping process's own PID is
reported as `self` in `pid_outcomes` and never signalled, in both commands.
On Windows the verified root is preceded by `taskkill /PID <pid> /T /F`, because
`terminate_verified` cannot walk a process tree there; that step is tested
through injected functions that run on every host (`the_tree_is_killed_before_the_root_is_terminated`
and its neighbours) and, against a real tree, by a Windows-only scenario
(`service-stop-07`, below). The callers' own tests check
that each reaches the routine and reports what it returns
(`cargo test -p rocm --bin rocm service_control::tests::a_stop_` and
`cargo test -p rocmd service::tests::a_stop_`), and each carries a source check
that no private copy of the routine or its constant has come back. Those checks
pin names only: they are a tripwire for a copy returning under the same name, not
coverage of what either stop does. A confirmed
stop also clears the PIDs and start-time tokens it stopped from the record
(`ManagedServiceRecord::clear_recorded_processes`, one call from both
binaries), and an unconfirmed one keeps them; a PID recorded without a token is
signalled on trust alone once the OS has recycled it, so a stale one must not
survive for a second stop to find.
`a_confirmed_stop_clears_the_recorded_processes_so_a_second_stop_signals_nothing`
runs the real routine with the per-PID signal injected, and asserts the
persisted record after the first stop and that a second stop signals nothing;
`an_unconfirmed_stop_keeps_the_recorded_processes_for_the_next_stop` is the
other direction. `service-stop-07`
(`@requires-os:windows`, no GPU) is the live coverage of the Windows tree kill when it is run on a Windows host, which no CI job does:
it records a PowerShell parent that has started a `ping` child, runs `rocm
services stop --yes`, and asserts that both processes are gone together with the
report (`Local server stopped`, `stopped processes: 1`) and the record (stopped,
no process, no stop request, key file gone). The child is the tree kill's own
work: with the `taskkill /T` step removed the stop ends only the recorded
process and the scenario fails on the surviving child. The scenario keeps the
child's own identity (`E2eWorld::recorded_descendant`) and teardown ends it when
it is still that process, so a stop that fails to take it down does not leave
`ping` running for its five minutes behind a dead parent; the decision is
`e2e_cucumber::stray_process::leftover_action`, which a table test covers on
every host (ended only while it is still the recorded process, never once gone,
reused or unconfirmed). `service-stop-01` plants
PID 0 and `service-stop-02` is Linux-only, so neither reaches that step; the
injected unit tests above cover its ordering and verdicts on every host.

The tree kill is behind the same identity gate as the rest of the stop. On
Windows `process_start_ticks` is the process creation time (`GetProcessTimes`, a
`FILETIME`), so a record written by this version refutes a PID that an unrelated
process has taken, and the stop reports `identity_mismatch` without running
`taskkill` on it; only a record written before Windows recorded a token has
nothing to refute: a stop refuses a PID only when a token was recorded and the
live one differs, and `what_a_stop_does_for_each_recorded_and_live_token` pins
that for every case on every host (no token, which is also the shape
`service-stop-07` records; a token that matches; one that differs; one that
cannot be read back), asserting whether the tree kill runs and the verdict the
stop reports together. `a_filetime_is_its_high_word_above_its_low_word` runs the
conversion on every host. `terminate_recorded_pid_refuses_a_pid_whose_recorded_identity_no_longer_matches`
runs the real stop against this test's own PID with a wrong token on Linux and
Windows (a stop that went ahead would end the test process), and
`terminate_recorded_pid_leaves_a_recycled_pid_alone_and_stops_the_verified_one`
repeats it against a bystander on Windows only and then stops that bystander
with its true token. `service-stop-08` is the live version on every OS: it
records a running process under a token no live process has, stops the server,
and asserts that the process is still running and the record names no process.
None of the Windows-only paths has been run on a Windows host for this change,
and I am not claiming a Windows result for this head. What the CI configuration
does and does not run there, read from `.github/workflows/ci.yml`: the
`windows-debug` job (`Windows build and test (debug)`), when Rust files change,
runs clippy, the build, `cargo test --workspace --all-targets` and the harness
self-tests. That test run includes unit tests in `proc_lifecycle.rs` that stop a
real process on Windows: `terminate_recorded_pid_leaves_a_recycled_pid_alone_and_stops_the_verified_one`
and `terminate_recorded_pid_stops_a_process_recorded_without_a_token` are
`#[cfg(windows)]` and start a real `ping` child and stop it through
`terminate_recorded_pid`, which takes the PID hold, reads the creation time,
applies the identity gate (a wrong token leaves the process running; a matching
or absent token stops it) and runs the System32 `taskkill /T /F`. The e2e target
is excluded from `cargo test`, so no scenario runs there: the `service-stop-*`
and `service-unqueryable-*` scenarios do not run on that job.
`service-stop-07` (`@requires-os:windows`) and the Windows half of
`service-stop-08` can run only through the harness on a Windows host, which is a
manual step (see "Windows host check" in [manual-testing.md](manual-testing.md));
on the Linux e2e jobs `-07` is skipped and `-08` runs its Linux half. Not covered
by any CI job: the end-to-end tree kill of a parent with a child (`-07`), the
failure cases that cannot be staged (an `OpenProcess` access-denied process, a
failing or stalled `taskkill`, `taskkill` exiting 128), and the launch-cleanup
branch run against a real Windows child. The failed-launch cleanup terminates its
child through the same routine as a stop (`terminate_recorded_pid_within`, so on
Windows the tree kill runs too), and what it asks of the termination is tested
through an injected function on every host
(`abandoned_launch_asks_the_termination_for_the_spawned_child_with_its_token`:
the child's PID with the token captured at spawn, and nothing at all for a child
with no token where tokens are recorded); that the production wiring reaches the tree
kill is not observable on Linux, where the termination walks the tree itself, so it
rests on the routine's own tests and on review. The unit tests above stop a `ping` that has no child of its own, so they
do not show a descendant being taken down. A stop that cannot
verify a process names `ps -p <pid> -o pid,args` on Linux and `tasklist /FI "PID
eq <pid>"` on Windows (`process_check_command`).
Three further Windows paths of that stop are tested through injected functions
that run on every host; no scenario forces their failure cases. A PID that cannot be
queried (`ProcessProbe::Unqueryable`, which on Windows includes a live process
the stop may not open) is `Indeterminate`, so the stop reports it unverified
instead of already gone (`a_pid_that_cannot_be_queried_is_unverified_not_already_gone`,
`a_stop_of_a_live_process_it_cannot_query_is_not_confirmed`, and
`a_failed_open_is_gone_only_for_no_such_process` for the error codes). The PID is
held open from before the identity read until the stop returns, so the creation
time that was compared is that of the process the kill then reaches
(`the_pid_is_held_before_its_identity_is_read_and_released_after_the_stop`). A PID
that could not be held (the process could not be opened) while its identity still
reads as matching is not signalled either: nothing would reserve it between the
read and `taskkill`, so the stop is `unverified` and neither the tree kill nor the
termination runs
(`a_tree_kill_is_not_run_for_a_pid_that_could_not_be_held_even_when_its_identity_matches`;
a gone, recycled or unreadable PID keeps its own refusal,
`an_unheld_pid_that_is_gone_recycled_or_unverifiable_keeps_its_refusal`, and
where there is no tree-kill step the missing hold changes nothing,
`without_a_tree_kill_step_an_unheld_pid_is_still_terminated`). And a
`taskkill` that failed to start or exited nonzero leaves the stop unconfirmed,
whatever the root's own termination says, because only the root's exit is
watched on Windows. When the root itself was seen to exit (or was already gone)
the outcome is `descendants_unconfirmed`, which says the root is gone and a
process under it may still be running; it is not `timed_out`, which is kept for
a root that outlived its deadline. `rocm services stop` prints it as a `not
confirmed:` line, and `a_stop_with_an_unconfirmed_tree_kill_says_what_happened_and_keeps_the_service`
asserts that line, that no `still running` line is printed, and the record, stop
request and key that are kept. The warning lasts one run, and the line says so: the
next `rocm services stop` finds the root gone and reports the stop confirmed, and
a listing completes the pending stop the same way, neither with new evidence about
the processes under the root (the same test runs that second stop and asserts it);
keeping it durably would need a marker in the record, which is not done
(`a_tree_kill_that_did_not_complete_leaves_the_stop_unconfirmed`,
`only_a_clean_taskkill_exit_is_a_completed_tree_kill_and_128_is_not_found`). A
`taskkill` that exits 128 (process not found) is judged by the root's own re-read:
with the root still there the kill counts as failed
(`a_tree_kill_that_found_no_process_while_the_root_runs_is_a_failed_kill`); with
the root gone it exited by itself, and the outcome is `exited_before_tree_kill`,
not a stop on its own, because `taskkill /T` reaches children only through a live
parent and nothing recorded what was under the root
(`a_tree_kill_that_found_no_process_with_the_root_gone_is_not_a_stop_by_itself`).
Across the record, such a root becomes `already_gone`, and the stop confirmed,
only when another recorded process is confirmed gone (`a_parent_that_exits_alone_is_confirmed_when_the_recorded_engine_is_confirmed_gone`,
`two_roots_that_both_exited_alone_are_a_confirmed_stop`); with nothing else
recorded, or the engine still running or unconfirmed, it stays unconfirmed
(`a_parent_that_exits_alone_with_nothing_else_recorded_is_not_a_confirmed_stop`,
`a_parent_that_exits_alone_stays_unconfirmed_while_the_recorded_engine_is_not_gone`,
`the_stopping_process_does_not_corroborate_a_root_that_exited_alone`). Both
callers fold every row, so the record, PIDs and key are kept unless every
recorded role is confirmed
(`a_root_that_exited_alone_confirms_the_stop_only_when_the_engine_role_does` in
`rocm` and in `rocmd`, `a_lone_root_that_exited_alone_leaves_the_stop_unconfirmed`
in both). A failed tree kill with the root gone stays unconfirmed
(`a_failed_tree_kill_with_the_root_gone_is_still_unconfirmed`). That `taskkill` runs under
a deadline of `MANAGED_STOP_GRACE`: one that stalls is killed and reaped and
counts as a failed tree kill, so it cannot hang `rocm services stop`, `restart`
or the attached Ctrl-C stop
(`a_helper_that_stalls_is_killed_and_reaped_at_its_deadline` runs a long-sleeping
child under a 200 ms deadline on every host and asserts the error, the bounded
elapsed time, the reaped child and the failed verdict; `a_helper_that_exits_in_time_gives_its_exit_code`
and `a_helper_that_cannot_be_started_is_an_error` are its neighbours). The report and the record
a `timed_out` stop leaves are covered by
`an_unconfirmed_stop_keeps_the_recorded_processes_for_the_next_stop`. The
`taskkill` is started from the system directory that `GetSystemDirectoryW`
returns, not by a bare name `PATH` could resolve and not from the `SystemRoot`
environment variable a caller could redirect
(`a_system_tool_is_resolved_under_the_system_directory` builds the path from a
given directory on every host; the Windows call itself is run only by the
Windows job's tests that start `taskkill`; ComfyUI's own `taskkill` and `tasklist` calls use
the same helper). A readable
recorded token that differs outranks a failed query
(`a_readable_token_mismatch_outranks_a_failed_query`), but the creation time and
the query are read with the same access right, so on Windows this only reaches a
process that opens and then fails the exit-code query; a process that cannot be
opened has no readable token, stays unverifiable, and is cleared with
`rocm services remove <id> --force --yes` (see "A record that stays unverified"
in [manual-testing.md](manual-testing.md); the unit tests
`force_removes_a_record_held_by_an_unqueryable_process_and_says_so`,
`a_record_held_by_an_unqueryable_process_is_refused_naming_the_forced_removal`,
`force_is_refused_for_a_running_process_and_without_a_requested_stop` and
`force_on_a_record_that_is_not_running_is_an_ordinary_removal`,
`a_forced_removal_missing_yes_names_the_command_that_completes_it` and
`prune_names_the_forced_removal_for_a_record_held_by_an_unqueryable_process` (prune
lists the record with the command, and running that command clears it) cover it with the
probe injected, and `service-unqueryable-01` and `-02` drive the stop, the
refusal naming `--force`, and the forced removal through the real binary, with
the `e2e-test-hooks` variable `ROCM_E2E_UNQUERYABLE_PIDS` making the listed PIDs
read as unqueryable; `-02` is Linux-only because it starts a real process). On
Windows the happy paths of the PID hold, the creation-time read and the System32
`taskkill` are exercised by the two `#[cfg(windows)]` unit tests named above when
`windows-debug` runs the workspace tests (no result for this head is claimed
here). What no test reaches there is the failure side of the Windows API: the
`OpenProcess` failure codes against a real unopenable process, `taskkill`
exiting 128 or failing or stalling, and a descendant actually being taken down;
none of those has been run on a Windows host. What was moved out of the FFI so
that it is unit-tested on Linux and, as plain `cargo test`, on the Windows unit
job: the open-failure code mapping (`classify_open_failure`), the exit-code query
mapping (`classify_exit_query`), the `taskkill` result and arguments
(`classify_taskkill`, `taskkill_args`), the `System32` path building, the
FILETIME join, and the deadline wait (a real child). The ordering of the hold,
the identity read, the tree kill and the termination is tested through injected
functions.

The same unqueryable-process rule holds wherever a service's liveness decides
something destructive. The deferred key cleanup and the reconciliation to
`stopped` in the liveness refresh (`refresh_managed_service_runtime_liveness`) and
the in-use check behind `rocm services remove` and `prune` read each recorded PID
through `probe_process` and treat anything but a confirmed exit as possibly
running. `a_pending_stop_keeps_its_key_and_marker_while_a_process_cannot_be_queried`
drives the refresh with an unqueryable PID and then a confirmed-gone one,
`an_unverified_stop_keeps_its_key_and_marker_through_a_later_liveness_refresh` runs
an unverified stop and then the refresh over the record it wrote, and
`a_record_is_in_use_unless_every_recorded_process_is_confirmed_gone` covers the
removal guard; each takes the probe as an argument, so they run on every host.
A pending stop of a container-backed engine (`engine_stop_decides_confirmation`,
today `aim`) is never completed that way: its supervisor can be gone while the
container still runs, and only the engine `Stop` decides that stop, so a listing
does not complete it from PID evidence. The key, the marker and the recorded processes stay until a later
`services stop` is confirmed
(`a_pending_stop_of_a_container_engine_is_not_completed_by_a_gone_supervisor`).
The same holds past the cleanup: the refresh does not read such a record as
`stopped` from the supervisor's PID, and `remove` and `prune` count it as in use
(`container_stop_unresolved`), so a listing followed by `remove --yes` or
`prune --yes` deletes neither the record nor the key the container may still be
enforcing (`a_pending_container_stop_survives_refresh_remove_and_prune`, for a
record reading `ready` and one already reading `stopped`; a process engine in the
same state is removed). A record that named no process at all, such as a `starting`
one with a stale marker, has its key and marker cleaned as before but is not read as
`stopped` (`a_stale_stop_marker_on_a_record_naming_no_process_is_cleaned_without_reading_it_stopped`).
When that refresh completes a pending stop (every recorded process confirmed gone) it
also forgets the recorded processes and reads the record as stopped, as a stop that
confirmed the exit itself does, so a later `rocm services stop` visits no PID: a PID
recorded without a token cannot be refuted, and on Windows the tree kill would take
whatever process now holds the number. A process that may still be running stays
named. `a_pending_stop_keeps_its_key_and_marker_while_a_process_cannot_be_queried`
checks both halves (named while unqueryable, forgotten once gone),
`a_completed_pending_stop_reads_stopped_whatever_live_status_it_had` that every live
status, and `failed`, still ends as `stopped` in that one refresh (a `failed` record
cleared but left `failed` would not be covered by `is_covered_by_stop_of`, and the stop
finalizing would report itself unconfirmed), and
`a_stop_completed_by_a_later_listing_leaves_no_pid_for_the_next_stop` runs the real
termination routine over the record the listing wrote and asserts it visits nothing.
Three gaps in the scenario coverage are deliberate. `service-stop-07` records no
token, so the path a record written by this version takes on Windows (a token
recorded, matching, with the tree kill then running) has no scenario; it rests on
`what_a_stop_does_for_each_recorded_and_live_token` and the other injected tests,
and on the `#[cfg(windows)]` unit tests that stop a real process with its true token. And
the `self` row that `rocm` now puts in `pid_outcomes` has no scenario: it appears
only in the JSON answer of the hidden `sandbox-run stop_server` and the sandbox
tool, never in the text of `rocm services stop`, and it names the stopping
process's own PID, which a scenario cannot plant in a record before the process
that will read it exists. `a_stop_reports_its_own_pid_as_self` and
`a_self_row_adds_no_line_to_an_unconfirmed_report` cover the answer and the report.
Third, the `check:` line an unverified stop prints is a diagnostic, not a
remediation: it shows whether the process is still running, and what clears the
condition is that process ending (or, for a record held by a process `rocm`
cannot open, `rocm services remove <id> --force --yes`; for a record still reading
`ready` that nobody has tried to stop, `--force` is refused and names
`rocm services stop <id> --yes` first, which reports the process unverified and
records the request, so the clearing is those two commands, on purpose:
`--force` never removes a record nobody tried to stop, and
`a_ready_record_held_by_an_unqueryable_process_is_cleared_by_stop_then_force`
runs the chain), after which a stop or a
service listing confirms and drops the key. The command is a stock one the host
has, pinned by `the_process_check_command_is_the_one_the_host_has`, and
`service-stop-07` uses the same `tasklist /FI "PID eq <pid>"` filter (in CSV
form, which does not depend on the display language) to see whether a process is
running. A `tasklist` that does not exit successfully is no answer: the scenario
fails instead of reading the missing row as an exit
(`tasklist_reports_running` in `tests/e2e-cucumber/src/tasklist.rs`, a pure read of
the status and output covered by `a_failed_run_is_no_answer_whatever_it_printed` on
every host). No test follows the printed command on a Windows host and reads its
default table output, because that output is localised. What follows once the
process is gone is covered by
`a_pending_stop_keeps_its_key_and_marker_while_a_process_cannot_be_queried`.
`service-stop-06` (Linux) is the same stop of a real recorded process through
`rocm services stop`, checking the persisted state: the process exited and the
record names none. Run the Windows scenario on a Windows host with
`cargo test -p e2e-cucumber --test e2e -- -n "service-stop-07"`
and a prebuilt `ROCM_CLI_BINARY`.

No scenario drives the attached Ctrl-C stop end to end. Attaching needs a real
`rocm serve` launch — an engine and a runtime the mock lane does not have,
which is why the chat scenarios there plant a record behind a mock server
instead — and the GPU lanes, which can launch one, cannot be run from here to
prove such a scenario. `attached_ctrl_c_` covers everything after the stop
answers: the stream each report goes to, the exit, the signal and the audit
event.

In `rocm sandbox-run stop_server`'s answer the authoritative fields are
`output.status` (`stopped` or `stop_unconfirmed`) and `output.result.stopped`.
`output.result.status` is the server record's own status, which can already
read `stopped` (the liveness refresh reconciles a record whose PID it sees
gone) beside `stopped: false`. `rocmd sandbox-tool stop_server` answers with the
same top-level `status` and `result.stopped`, and carries the record under
`result.service`. Both commands exit 0 with `stop_unconfirmed`, leaving the
verdict to the JSON; `rocm services stop` exits 1. The stop
records the request in the manifest before it signals anything, and applies its
result to the manifest as it is once the stop ends, so a write made meanwhile is
kept — and a restart that recorded new processes meanwhile makes the stop
unconfirmed rather than having its PIDs cleared. What the stop's verdict still
covers is decided by `ManagedServiceRecord::is_covered_by_stop_of`: the same
processes, or none recorded because a liveness refresh that saw every process
gone completed this same stop first (the record reads `stopped` and names
nothing). A restart, whether it has recorded new processes or is mid-launch with
none yet (status `starting`), is not covered, and neither is the empty `stopped`
record a `rocm services restart` leaves between its own confirmed stop and the
publication of its child: the restart stamps a relaunch generation
(`relaunch_started_unix_ms`) before it restores the endpoint key or spawns, a
stop covers only the generation it read, and publishing the child clears it
(`an_older_stop_finalizing_before_a_restart_publishes_does_not_delete_its_key`
finalizes an older stop in that window and asserts the restored key survives;
`a_stop_does_not_cover_a_record_in_another_relaunch_generation` is the unit
table; `a_restart_publishing_its_child_ends_the_relaunch_generation_and_respects_a_moved_one`
covers the publication guard). The unit test
`a_stop_is_covered_by_the_same_processes_or_by_its_own_completion_and_not_by_a_relaunch`
is the table, and it runs again from a stopping snapshot that names no process (an
empty record is that stop only while it carries the stop's marker, reads
`stopped`, or a liveness refresh consumed that marker and left its stamp in
`settled_stop_unix_ms`; an empty `starting` relaunch has cleared the marker
without leaving the stamp and is not covered,
`stop_does_not_confirm_over_an_empty_relaunch_of_an_empty_record`); in `rocm`,
`a_listing_clearing_the_marker_of_an_empty_stop_does_not_make_it_unconfirmed` runs the
real refresh between the termination and the final read of an empty `starting` and an
empty `failed` record (which the refresh leaves at their status) and asserts a confirmed
stop, `a_relaunch_after_a_listing_consumed_the_marker_is_still_not_the_stop` that a
restart following that listing is still not covered (it wipes the stamp), and
`a_listing_that_completes_the_stop_before_finalization_does_not_unconfirm_it`
persists a real liveness refresh between the termination and the final read and
asserts a confirmed stop with the marker not restored,
`a_restart_is_not_refused_because_a_listing_completed_its_stop` that a restart then
carries on past its stop, and `stop_does_not_confirm_over_a_restart_that_has_recorded_no_process_yet`
and `stop_does_not_confirm_when_a_restart_recorded_new_processes_meanwhile` that a real
relaunch is still detected; `rocmd` has the same three (`a_stop_completed_by_a_concurrent_listing_is_still_confirmed`,
`a_stop_does_not_claim_a_restart_that_has_recorded_no_process_yet`,
`a_stop_does_not_clear_processes_recorded_while_it_ran`) plus
`a_stop_of_an_empty_record_whose_marker_a_listing_consumed_is_still_confirmed`, the
listing's write made directly in those that need it because the refresh lives in the
`rocm` binary (in the last one it is made in the engine `Stop` callback, the only
step that runs for a record naming no PID, and the test asserts it ran).

`features/service_stop.feature` (`service-stop-02`, Linux, mock lane)
drives the real `rocmd sandbox-tool stop_server` against a live recorded
process and checks the confirmed report against the process, the record and
the endpoint key file, and that the standalone `rocmd` got an answer to its
engine `Stop` request (it reaches the engine through the `rocm` beside it). Run it with
`ROCM_CLI_BINARY=target/debug/rocm ROCM_CLI_ROCMD_BINARY=target/debug/rocmd
cargo test -p e2e-cucumber --test e2e -- -n "service-stop-02"`.
`model-catalog-06` to `-08` state the host's GPU memory through the `e2e-test-hooks`
seam `ROCM_E2E_FORCE_GPU_TOTAL_GIB`: a whole number of GiB for a machine of that
size, or `unreadable` for one whose memory could not be read, so the listing's
selection does not depend on what the lane's GPU reports. A value it cannot parse is
ignored and the host is measured as usual.
`service-stop-03`, `-04` and `-05` (Linux, mock lane) cover `rocm services
stop`'s unconfirmed half through the `e2e-test-hooks` seam
`ROCM_E2E_STOP_OUTCOME` (`timed_out` or `unverified`), which makes the verified
stop report that outcome for the recorded process without signalling it: each
checks the report on stderr, exit 1, the kept PID and stop request, and that no
stop command is named. -03 and -04 plant an endpoint key and check that the
`kept:` line names it and the key file is still there; -05 plants none and
checks that the line omits it and no key file exists. Because the seam
replaces `terminate_verified`, they say nothing about what is signalled. They need
a hooks build, as `cargo xtask e2e` makes: `cargo build -p rocm -p rocmd
--features rocm/e2e-test-hooks`, then the command above with `-n
"service-stop-(0[1-689]|1[01])"`. Not `-n "service-stop"`: a name filter bypasses the
suite's own host filter, so it would also run the Windows-only
`service-stop-07` on a Linux host, where it fails for want of PowerShell.

`service-stop-09` (Linux, mock lane) does not use that seam, because the
refusal it covers comes before any stop. It plants a publicly bound server with
a running recorded process and no key file and runs `rocm services restart
--yes`: it checks the refusal's text and exit status, that the `rocm serve`
command it names parses (its `<model>` filled in, `--help` last, with a bogus
flag as the negative control) and carries the port the server was recorded on, that the `rocm services stop` it
names before it is this server's exact stop command and parses the same way,
and that the recorded process is still running and the record is not marked
stopped.

`service-stop-10` (Linux, mock lane) is the same restart of the other kind of
server that needs a key: one bound to loopback whose record says it was launched
with `--require-api-key`, which a stop left without its key file. It checks the
refusal's own wording (it names the key flag and says nothing about a public
host), that the `rocm serve` command it names carries `--require-api-key` and
no `--host` or `--allow-public-bind` and parses, that the stop named before it
is this server's exact stop command and parses, and, in the same scenario, that
the recorded process is still running, the record is not marked stopped, still
says it required a key and names no stop request, and no key file was created.

`service-stop-11` (mock lane, no process recorded) plants the server a stop
leaves behind, publicly bound, `stopped`, naming no process and with no key file,
and restarts it: the refusal names a stop, and the scenario runs that stop as
printed. It checks that the stop exits 0 and says the server stopped, that the
record still reads stopped, names no process and no pending stop, that there is
still no key file, and that the server is not listed as running. That the launch
after it goes through is the unit test
`the_stop_a_refusal_names_is_harmless_on_a_service_that_has_already_stopped`,
which follows the advice through the real stop and the real spawn for a stopped
record (a real `rocm serve` needs a GPU).

`features/engine_ipc.feature` (`engine-ipc-01` to `-12`, Linux, mock lane)
covers how the daemon reads an engine child's answer, through the same
`stop_server` tool (`-01` to `-07`), and how an engine reads a request
(`-08` to `-12`). Each of `-01` to `-07` copies the real `rocmd` into a
scratch directory and puts a stand-in `rocm` shell script beside it, which is the
executable the standalone daemon runs for an engine request; the stand-in
records its argv and the request it was sent, and prints what the scenario
says. Each of `-08` to `-12` runs the real `rocm __engine-stdio vllm`, writes
the scenario's request to its stdin, and reads what it prints and its exit
status. `engine-ipc-01` has the engine answer the stop and then exit non-zero: the
report carries the engine's answer (not an error built from the exit status).
`engine-ipc-02` has it print something that is not an answer, write to stderr
and exit non-zero: the report's engine error is the parse failure, naming the
exit status the engine ended with and what was wrong with its stdout, followed
by its stderr. `engine-ipc-03` has the engine answer that it stopped, in an engine
protocol this release cannot use (`9.0.0`): the report's engine result is the
refusal naming both versions, not the answer. `engine-ipc-04` has it write a log
line on stdout before a valid answer: the report's engine error says it wrote
other output before its answer, quoting the line. `engine-ipc-05`, `-06`
and `-07` have it answer in this release's protocol, in a newer one that only
adds to it (the next patch, computed from `ENGINE_PROTOCOL_VERSION`, with a
field this release does not know in the envelope and in the stop's data), and with
no version at all, as an engine from before the
field does: each is read as answered. (They are three scenarios, not one
outline, because the suite keys each scenario's result by its `@id`.) Every one checks the report together with the server's
process, record and endpoint key, and that the stand-in was run once as
`__engine-stdio vllm` with one `stop` request line, written in this release's
protocol. The server is a `vllm` one, for which the engine's
`Stop` is advisory, so in `-02` to `-04` the stop still completes; an engine whose stop
decides the confirmation (`aim`) is not staged here, because teardown would
then run the real engine's stop. `engine-ipc-08` runs the real `rocm
__engine-stdio vllm` and sends it a `stop` request made for protocol `9.0.0` for a
server the engine's own state file names (a live `sleep`, with its `/proc` start
time): the answer is the `incompatible_protocol` refusal naming both versions,
the process is still running and the engine's record still names it, where a
`stop` the engine served would have ended it. `-09` sends a method no engine
has (`frobnicate`) at `9.0.0`, and `-10` a stop whose `protocol_version` is the
number `9`: each is answered `incompatible_protocol`, which only reading the
version before the method or the rest of the envelope can produce, and `-10`
also shows the server still running. `-11` sends `frobnicate` in this release's
protocol (`unknown_method`) and `-12` text that is not JSON (`invalid_request`).
Each of `-08` to `-12` pins the whole answer and an exit status of 0. Run them
with a hooks build and `-n "engine-ipc"`; the steps take this release's version from
`rocm_engine_protocol::ENGINE_PROTOCOL_VERSION`, a dev-dependency of the suite.

Manual restricted-tool smoke:

```bash
rocmd sandbox-run examine_snapshot --allow-native-fallback
rocmd sandbox-run list_servers --allow-native-fallback
rocmd sandbox-run notify_user --message "ROCm check complete" --allow-native-fallback
```

On Linux/WSL with `bubblewrap` installed, these commands should report
`isolation: bubblewrap`; on native Windows they should report
`isolation: native_restricted`.

Direct MCP helper safety smoke:

```bash
cargo test -p rocmd direct_mcp_call -- --nocapture
cargo test -p rocmd rocm_mcp_tools -- --nocapture
rocmd mcp-call examine --arguments-json '{}'
rocmd mcp-call install_sdk --arguments-json '{}'
```

The read-only `examine` helper call should run. The `install_sdk` helper call
must fail unless `--allow-mutation` is supplied after an explicit user
approval. User-facing TUI/chat flows should still route mutating tool calls
through their normal approval cards rather than relying on this hidden helper
flag.

Assistant tool-call arguments:

The approval card for a mutating assistant tool call and the command its
approval runs are built from the same argument object. No tool takes a
parameter named `arguments`, so a call whose arguments carry a nested
`arguments` field is refused by `validate_chat_tool_call` in
[tool_policy.rs](../apps/rocm/src/tool_policy.rs) before any card is shown, on
the dash, chat and `rocm mcp-call` paths alike. `chat-17`
(`chat-ambiguous-tool-call-refused-before-approval` in
[chat.feature](../tests/e2e-cucumber/features/chat.feature), Linux mock lane,
no GPU) drives it through the interactive chat: a mock model answers with a
two-payload `launch_server` call, the model is told the call was refused for
its nested field, and no approval prompt appears.

The hidden `rocm mcp-call` command still accepts a pasted MCP `tools/call`
params envelope (`name`, `arguments` and an optional `_meta`) and unwraps it at
its own boundary, but only a pure envelope, and it refuses one that names a
different tool. `chat-18` runs a read-only tool from such an envelope and
checks the tool's own result; `chat-19` passes tool fields mixed with a nested
`arguments` object and checks the call is refused and prints no tool result.
Arguments that are not a JSON object are refused rather than run as `{}`.

```bash
cargo xtask e2e -- -n "chat-1[789]"
cargo test -p rocm --bin rocm nested_arguments
cargo test -p rocm --bin rocm seam_approval_card_matches
cargo test -p rocm --bin rocm mcp_call_
cargo test -p rocm --bin rocm no_rocm_tool_declares_an_arguments_parameter
cargo test -p rocm-dash-tui no_rocm_tool_declares_an_arguments_parameter
cargo test -p e2e-cucumber --lib a_scripted_tool_call_answers_only_the_triggering_user_turn
```

Artifact cache and prefetch policy tests:

```bash
cargo test -p rocm-core model_artifact_cache
cargo test -p rocm --bin rocm model_recipe_artifact_lines_surface_signed_index_metadata
cargo test -p rocmd sandbox_prefetch_downloads_direct_artifact_when_approved
cargo test -p rocmd sandbox_prefetch_blocks_approved_artifact_without_sha256
cargo test -p rocmd sandbox_prefetch_blocks_artifact_larger_than_approved_limit
cargo test -p rocmd sandbox_prefetch_cached_marker_skips_network
cargo test -p rocmd sandbox_prefetch_blocks_non_direct_non_huggingface_source
cargo test -p rocmd sandbox_prefetch_unknown_artifact_ref_errors
cargo test -p rocmd sandbox_prefetch_reports_policy_required_without_network
cargo test -p rocmd sandbox_prefetch_blocks_gated_huggingface_without_source_policy
cargo test -p rocmd sandbox_prefetch_blocks_huggingface_source_policy_without_token
cargo test -p rocmd sandbox_prefetch_respects_manual_only_source_policy
cargo test -p rocmd sandbox_prefetch_respects_declared_huggingface_auth_policy
cargo test -p rocmd sandbox_prefetch_never_sends_huggingface_token_to_non_huggingface_url
cargo test -p rocmd sandbox_prefetch_never_sends_huggingface_token_over_plain_http
cargo test -p rocmd sandbox_prefetch_requires_artifact_ref
```

`prefetch_artifact` is no-network by default. Without approval it should report
`source_policy_required`, `mutating: false`, and `network_used: false`.
Approved live prefetch uses:

```bash
rocmd sandbox-run prefetch_artifact \
  --artifact-ref <model-ref>#<artifact-id> \
  --allow-artifact-download \
  --artifact-max-bytes <bytes> \
  --allow-native-fallback
```

The approved path supports direct HTTP(S) artifact URIs that include
`size_bytes` and `sha256` recipe metadata. It downloads the bytes, enforces the
byte limit, verifies sha256, writes an atomic cache marker, and reports
`status: prefetched`. Gated artifacts, missing hashes, and non-direct sources
remain blocked instead of falling back to an unverified download unless a
source-specific policy explicitly applies.

Signed recipe artifacts can also declare `source_policy` metadata. The
signed-index loader validates policy names, host constraints, HTTPS
requirements, and required integrity metadata. `/model` shows the policy, and
`prefetch_artifact` enforces `manual_only` and authenticated Hugging Face
requirements even after a generic artifact download approval.

For gated Hugging Face artifacts, the approved path also requires
`--allow-huggingface-download` plus `ROCM_CLI_HUGGINGFACE_TOKEN`, `HF_TOKEN`,
or `HUGGING_FACE_HUB_TOKEN`. rocm-cli should still refuse to send that token to
anything other than an HTTPS Hugging Face URL, and tokens must not appear in
JSON output. On Windows, pass `--allow-native-fallback` when manually running
`rocmd sandbox-run` because bubblewrap isolation is Linux-only.

Driver reconciliation focused tests:

```bash
cargo test -p rocm --bin rocm driver_plan_ -- --nocapture
cargo test -p rocm --bin rocm driver_reconcile_updates_state_after_reboot
cargo test -p rocm --bin rocm driver_passive_check_summary_counts_non_present_as_missing
```

The driver-plan tests are non-privileged. They verify AMD-documented
package-manager plans for Ubuntu, Debian, RHEL, Oracle Linux, Rocky, and SLES,
while unsupported Linux IDs remain non-mutating instead of guessed. The
reconcile path is also non-privileged. It refreshes passive checks and persists
the `total`/`present`/`missing` check summary without running DKMS commands.

Windows display driver checks (`fix-22-display-driver-old`) are covered by unit
tests, because the Linux CI lane cannot simulate a Windows host:

```bash
cargo test -p rocm-core -- windows_driver:: windows_driver_fills windows_driver_version_date \
  display_driver old_driver driver_age driver_fact driver_date driver_from_the_inventory \
  driver_without_the_cpu second_query version_less no_date basic_display same_adapter \
  local_host_driver_probe formats_the_driver_date_in_utc diagnosis_remediation_matches_the_fix_catalog_for_shared_fix_ids \
  needs_reboot_true_fix_ids_match_the_known_set every_recipe_id_is_unique_and_covers_the_catalog
cargo test -p rocm --bin rocm -- windows_install_driver should_execute_never \
  the_fix_id_the_install_text planners_describe the_chat_entry the_production_planner provider_plans
```

The filters are plain name fragments, because the tests sit in five modules and
share no prefix. They match the fix-22 and driver-age tests, the install-driver
planner tests, and some neighbouring inventory tests (for example the startup
paths that must not start the driver query). After adding or renaming one of
these tests, check the set with the same arguments and `-- --list`.

The `rocm install driver` tests assert the printed version, date, verdict and fix
id together with the fact that the plan has no commands and stays non-mutating,
with or without `--yes`. A `no` verdict is asserted together with the sentence
that the date cannot judge newer GPUs such as gfx1151.

Four `@requires-os:windows` scenarios run on the Windows GPU lane
(`e2e-gpu-strix-windows`): `examine-29` in
[examine.feature](../tests/e2e-cucumber/features/examine.feature),
`diagnose-41` in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature), and
`driver-install-04` and `driver-install-05` in
[driver_install.feature](../tests/e2e-cucumber/features/driver_install.feature).
They name no driver. The inspection, diagnosis and unapproved install scenarios
compare their output with `rocm examine --json` on the same machine:
the version, date and `driver_age` lines match the JSON, the verdict follows the
date, `rocm install driver` prints that the driver install changes nothing and
writes no installer state, with or without `--yes`, and `fix-22-display-driver-old`
appears in `rocm diagnose` only for an old driver. The old-driver branch is
covered by these scenarios but needs a machine whose display driver is dated
before 27 July 2023, the value of `FIRST_HIP_SDK_FOR_WINDOWS` in
[windows_driver.rs](../crates/rocm-core/src/windows_driver.rs). Unit tests cover
that branch.

Run these scenarios only on Windows. Cucumber's `-n` and `-t` filters replace
this harness's platform filter, so selecting a Windows scenario by name or tag
on Linux runs it against Linux behavior instead of skipping it. The Windows
install steps also require a native Windows build before any CLI invocation.
[driver_host_guard.rs](../tests/e2e-cucumber/tests/driver_host_guard.rs) checks
that ordering without running an installer. Do not run these scenarios on a
non-Windows host.

`serve-16` (`@id:serve-absent-gpu-index-rejected`,
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)) runs
on every GPU lane, the Windows one included. It serves with `--gpu 99`, which no
host has, and checks the exit code, the refusal naming an unavailable index, and
that no service record was written, using the shared `no local server was
recorded` step: it lists `<data>/services` (a missing directory counts as no
records; any other read error fails the step) and checks `rocm services list
--all` shows nothing.
On native Windows there is no KFD probe and `amd-smi` is usually unusable, so the
index is checked against the AMD display adapters Windows lists
(`windows_amd_gpu_listing` in [host_gpu.rs](../crates/rocm-core/src/host_gpu.rs)),
cut to the `amd-smi` count when that works (the Windows list is not queried at all
when `amd-smi` gave a count and no mask is set). When `HIP_VISIBLE_DEVICES` cannot
be read as ordinals, or is empty (nothing verifies that Windows HIP hides every
device for an empty value, so it is not assumed), the adapter count (and the `amd-smi` count, the smaller of the
two) still refuses an index at or past it; an index below it is accepted with a
warning that the mask was not applied. The unit tests for the composition
(`pinned_index_bound`), the `ROCR_VISIBLE_DEVICES` wording and the stderr warning
for an unchecked index (`write_unchecked_index_warning`) are in
[gpu_policy.rs](../apps/rocm/src/gpu_policy.rs) and run on every platform. The
warnings need a host where no source can list the GPUs, or a mask that cannot
be resolved, and an accepted index starts a server, so no scenario reaches them;
the unit tests cover the printed text.

Lines that `rocm fix` and `rocm diagnose` print for Windows are meant to be
pasted into Windows PowerShell 5.1 or cmd, so they are held to a text rule: no
`&&` or `||`, no bare `where`, no `%NAME%`, no empty-string argument, and no
`$` or `\"` inside a double-quoted `powershell -Command "..."` body, and no
`Get-Item` there without `-ErrorAction Stop` (a missing path is a
non-terminating error, so the line would print it and still exit 0). The `where`
and `-Command` matches ignore case.
`fails_in_windows_powershell` in
[fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs) applies it to every catalog recipe that
applies on Windows (commands, the `Verify` line and the `Verify (Linux, WSL)`
line) and to the `Fix` values `rocm diagnose` builds for Windows. Scenarios
`diagnose-43`, `diagnose-44` and `diagnose-45` in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature) apply it to
what `rocm fix <id> --dry-run` prints; the plan prints before the platform
gate, so they run on the Linux lanes too. The e2e crate cannot depend on
rocm-core, so it carries its own copy of the rule,
[powershell_text_rule.rs](../tests/e2e-cucumber/src/powershell_text_rule.rs).
Both copies are tested against one table of cases,
[powershell_text_rule_cases.txt](../tests/e2e-cucumber/fixtures/powershell_text_rule_cases.txt):
add a case there, and a rule that gets it wrong fails on its own side.

The rule reads text; it does not prove a line runs. On Windows,
`cargo test -p rocm-core --lib` types the `Verify` lines of fix-2, fix-13, fix-14, fix-15, fix-21 and
fix-22 into cmd and into Windows PowerShell and checks the exit code and
output (the tests in [fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs) named
`the_override_verify_runs_in_cmd_and_powershell`,
`the_hip_sdk_verify_runs_the_exe_under_hip_path`,
`the_adrenalin_verify_runs_and_its_filter_keeps_only_amd`,
`the_msvc_verify_runs_in_cmd_and_powershell`,
`the_outdated_msvc_verify_prints_a_version_and_fails_when_the_dll_is_missing`
and `the_display_driver_verify_runs_in_cmd_and_powershell`; fix-15 and fix-21
also must exit non-zero when their DLL is missing, fix-15 in
`the_msvc_verify_exits_nonzero_when_a_dll_is_missing`), and runs fix-9's line,
which `rocm diagnose` and `rocm fix` share
(`the_igpu_verify_reads_the_variable_the_change_persisted` in
[host.rs](../crates/rocm-core/src/diagnose/host.rs)). These tests are compiled on
Windows only, so the Linux lanes do not run them, and no Windows scenario covers
the Windows lines `rocm diagnose` prints: those are held by the text rule
(`windows_diagnosis_remediation_passes_the_powershell_text_rule`) and the tests
above. The fix-6 PATH write is not run by any test because it changes the
user's PATH.

A catalog entry can carry a second line for Linux and WSL, printed as
`Verify (Linux, WSL):`, when the line every OS can run cannot show what Linux
needs. fix-6 does: `hipcc --version` for every OS, and `rocminfo | head -n 5`
for Linux and WSL, which shows the GPU and passes on a runtime-only install
that has no `hipcc`. `diagnose-45` asserts both lines and the note that names
the runtime-only case. fix-2 does too: the `python` line for every OS (it is
what cmd and PowerShell run), and `echo "${HSA_OVERRIDE_GFX_VERSION:-OK_UNSET}"`
for Linux and WSL, which needs no Python (a stock Ubuntu has `python3` only)
and no `||`. `diagnose-44` asserts both lines and the note.

The `rocm diagnose` Linux arms print the catalog's Linux line and nothing from
the plain line: fix-6 prints `rocminfo | head -n 5` alone (chaining `hipcc
--version` fails on a runtime-only install), and fix-2 prints its Linux line
followed by `python3 -c "import torch; ..."`, the check that clearing the
override left the GPU usable. Scenarios `diagnose-46` (fix-2, run with
`HSA_OVERRIDE_GFX_VERSION` set) and `diagnose-47` (fix-6, on a simulated host)
in [diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature) assert
the line `rocm diagnose` prints, and that it names `python3` and no `hipcc`.
Both are `@requires-os:linux`, so they run on every Linux lane (WSL2 included),
GPU or not, and are skipped on Windows. The arms are also checked against the
catalog in [host.rs](../crates/rocm-core/src/diagnose/host.rs)
(`the_override_fix_verify_matches_the_catalog_copy`,
`the_path_fix_verify_matches_the_catalog_copy`). On Unix hosts,
`the_path_fix_verify_passes_on_a_runtime_only_linux_install` and
`the_override_fix_verify_runs_where_only_python3_exists` run the lines
`rocm diagnose` prints in `/bin/sh` on a `PATH` of stand-in executables with no
`hipcc` or no `python`. `the_override_linux_verify_runs_with_nothing_on_path`
([fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs)) runs the catalog's `verify_linux`
line for fix-2, not the `rocm diagnose` one, on an empty `PATH`.

fix-4 has one verify line, not two: the catalog recipe and the `Fix` that
`rocm diagnose` builds both read `RENDER_GROUP_VERIFY` in
[fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs), so the two cannot
drift apart again. `the_render_group_fix_verify_matches_the_catalog_copy` in
[linux.rs](../crates/rocm-core/src/diagnose/linux.rs) keeps either side from
going back to its own copy, and `diagnose-65` asserts the line that
`rocm fix fix-4-render-group --dry-run` prints. The line passes when the user
is in the group that owns `/dev/kfd` (read with `stat -c %G`), or in `render`
or `video`, and `/dev/kfd` exists; the diagnosis tells the user to join the
owning group, which need not be `render`. It checks membership, not the
device's mode, and not `rocminfo`, whose status `head` hides.
`the_render_group_verify_accepts_the_group_that_owns_kfd` in the same file runs
it in `/bin/sh` with stand-in tools on Unix hosts: a member of a third owning
group passes, and a user in none of the groups fails, also when `stat` fails or
names no group. `diagnose-66` asserts that fix-8's title names the
`X.Y` release, which is what `check_8_wheel_rocm_mismatch` compares
(`the_wheel_mismatch_compares_the_x_y_release_and_says_so` in
[host.rs](../crates/rocm-core/src/diagnose/host.rs)). Both run on every lane,
because the plan prints before the platform gate. `diagnose-67` asserts the
other copy, the fix-8 cause `rocm diagnose` prints: its title and plan name the
`X.Y` release and neither says "major". The scenario carries no platform tag:
its symptom scores 75 from keywords alone (`libamdhip64.so` 50, the loader
failure 25), above the match threshold of 50, and `check_8_wheel_rocm_mismatch`
is registered for Linux, Windows and WSL and only adds to that score.
`a_library_load_error_alone_raises_the_wheel_mismatch_on_every_family` in
[host.rs](../crates/rocm-core/src/diagnose/host.rs) holds that for all three
families.

fix-4's command is one plan as well. Which groups it adds the user to depends on
the host, so the catalog recipe names them `<kfd-group>,video`, and `rocm
diagnose` and `rocm fix` resolve them with one function, `render_group_targets` in
[fix/render_group.rs](../crates/rocm-core/src/fix/render_group.rs): the group that
owns `/dev/kfd` when it is a group name the host has, else `render` when the host
has it, then `video` when it is another group the host has. With neither the
owner nor `render` there is no group to name: the diagnosis prints the reason as
a comment and no `usermod` line, and `rocm fix` says why and exits 3. The
diagnosis reads the owner and the groups from the examination
(`groups_on_host`, which `getent group` fills); `rocm fix` reads them live, and
stops with exit 4 when `getent` does not answer.
`the_render_group_plan_diagnose_prints_is_the_one_fix_runs` in
[fix/runners.rs](../crates/rocm-core/src/fix/runners.rs) holds the two to one
line over a table of owners (`render`, `video`, `UNKNOWN`, none, a number, a group
of its own, a missing group) and of the groups the host has, and
`diagnose-93` asserts it end to end on a simulated device owned by `video`. The
diagnosis does not offer fix-4 at all when the user can already write `/dev/kfd`,
unless the pasted error names a permission failure on it
(`a_writable_kfd_does_not_raise_the_render_group_fix` and
`a_kfd_permission_symptom_still_raises_it_on_a_writable_device` in
[linux.rs](../crates/rocm-core/src/diagnose/linux.rs); `diagnose-92` end to end).
Both scenarios plant `/dev/kfd` under `ROCM_CLI_TEST_HOST_ROOT` and put stand-in
`stat`, `id` and `getent` ahead of the real ones, so they run on every Linux lane,
WSL2 included, as `diagnose-40` does:

```bash
E2E_ONLY_LIFECYCLE=1 E2E_ALSO_RUN_IDS=diagnose-render-group-not-offered-for-a-writable-device,diagnose-and-fix-propose-the-same-groups cargo xtask e2e
```

Every entry `rocm fix` carries out is held to one plan this way or verbatim:
`every_entry_rocm_fix_carries_out_is_held_to_one_plan` in
[diagnose/catalog.rs](../crates/rocm-core/src/diagnose/catalog.rs) fails for an
acting entry that is on neither its verbatim list nor its reviewed list of
host-dependent plans, each of which names the test that holds it. fix-9's query,
change and verify line are the catalog's (`IGPU_*` in
[fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs)), with the device index
left as `<dGPU-index>` (`the_igpu_plan_diagnose_prints_is_the_catalogs` in
[host.rs](../crates/rocm-core/src/diagnose/host.rs)), and fix-6's Linux line is
`path_export_line`, the line `rocm fix fix-6-path` appends
(`the_path_fix_plan_diagnose_prints_is_the_one_fix_appends`).

When a fix's own command does not succeed, `rocm fix` exits 4 and prints one
line on stderr, built from how the command ended
(`Step` in [fix/consent.rs](../crates/rocm-core/src/fix/consent.rs)):

| How the command ended | What the line says |
|---|---|
| exited non-zero, or could not be started | it exited `N` (or could not be started), and the change was NOT made |
| timed out (60s for a change), or was stopped by a signal or a failed wait | it was stopped, the change may or may not have been made, how to check it (`Check with` a shell command on Linux, `Check in PowerShell with` an expression on Windows), and the `rocm fix` command to re-run |
| a read of the current value did not complete (8s): a Windows env scope, or fix-4's `getent group` | it could not read the current value, and nothing was changed; the runner stops before its preview of the change or any prompt, under `--dry-run` too; the catalog entry printed before it still appears |

Each row for each runner is unit-tested with an injected command runner in
[fix/runners.rs](../crates/rocm-core/src/fix/runners.rs) and
[fix/consent.rs](../crates/rocm-core/src/fix/consent.rs), on every host. The
scenarios in [diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature)
run the real binary: `diagnose-15` (fix-4's helper exits 1) and `diagnose-68`
(it never finishes) stand a fake `sudo` on a restricted `PATH` that records the
arguments it was given, beside `stat` and `getent` stand-ins that answer the
fix's two reads, and assert the line together with the exit code, that
the helper was asked to add the user to the groups, and that the success line is
absent. Both are `@requires-os:linux @requires-bare-metal`. `diagnose-68`
waits out the real one-minute bound; there is no switch to shorten it. The step
waits for the CLI on a blocking thread (`run_rocm_with_scenario_env_off_executor`
in [e2e.rs](../tests/e2e-cucumber/tests/e2e.rs)): the whole suite is polled on
one thread, so a synchronous wait would stall every concurrent scenario for that
minute and push the TUI scenarios past their wall-clock caps.

On Windows, `diagnose-39` (fix-6), `diagnose-69` (fix-2) and `diagnose-70`
(fix-9 with `--device-index 1`, run as a `--dry-run`) give the CLI an empty
`PATH`, so its PowerShell read cannot start. They assert exit 4 and the
read-failure line, and that the runner went no further: no `Plan: ...` preview
of the change for fix-6 and fix-9, and no report that fix-2's variable is
absent. The catalog entry `rocm fix` prints before the runner still appears. The
empty `PATH` denies PowerShell only: Rust's `Command` looks for a bare program
name in the CLI's own directory, System32 and the Windows directory before
`PATH`, so `setx.exe` (in System32) is still found, while `powershell.exe` (in a
System32 subdirectory) is not. None of the three can write the runner's real
User environment even if the read guard regressed: fix-6 writes through
PowerShell, which cannot start; fix-2 would read both scopes as unset and find
nothing to clear, so it never reaches its `setx`; and `diagnose-70` is a dry
run, which never runs `setx`. The fix-9 path that does write is held by the unit
tests. These three run only on the self-hosted Strix Halo Windows lanes,
neither of which is a required check: `E2E tests (Strix Halo, Windows, <sdk>)`
(`e2e-gpu-strix-windows` in
[e2e-selfhosted.yml](../.github/workflows/e2e-selfhosted.yml), on a pull request
that touches its `serve` paths, on pushes and in the merge queue) and `E2E tests
(Strix Halo, Windows, incl. nightly-only)` (`e2e-gpu-nightly-strix-windows` in
[nightly.yml](../.github/workflows/nightly.yml)). The required hosted Windows
lane (`windows-release` in [ci.yml](../.github/workflows/ci.yml), behind
`windows-build-and-test`) runs only `@lifecycle` scenarios and the ids in its
`E2E_ALSO_RUN_IDS`, which do not include them. The Linux lanes compile them. No
scenario times out a Windows `setx` or PowerShell write: those rows are covered
by the unit tests. To run the two Linux scenarios on a bare-metal Linux host
(`-n` skips the tag gates, so on WSL2 they fail at the platform refusal
instead):

```bash
cargo xtask e2e -- -n '(diagnose-15|diagnose-68) '
```

Provider audit focused test:

```bash
cargo test -p rocm --bin rocm local_provider_stream_chat_posts_sse_request
cargo test -p rocm --bin rocm remote_openai_stream_chat_uses_live_sse
cargo test -p rocm --bin rocm remote_anthropic_stream_chat_uses_live_sse
```

This verifies the streamed local provider path writes a `provider` audit event
with action `stream_chat` after the SSE stream completes. The remote provider
tests use local HTTP fixtures to prove OpenAI and Anthropic send `stream: true`
requests and deliver the first SSE delta to the callback before the server
closes the connection.

Proposal history rendering:

```bash
cargo test -p rocm --bin rocm render_automations_text_uses_plain_proposal_history
```

The plain proposal history test verifies that `/automations` and
`rocm automations` show recent review requests with friendly action, reason,
server/artifact details, and approve/reject controls instead of raw backend
action or restricted-tool names.

Automation history stores (events, audit, proposals):

```bash
cargo test -p rocm-core automation::tests
cargo test -p rocm-core jsonl_store::tests
```

These cover the three JSONL stores in
[automation.rs](../crates/rocm-core/src/automation.rs) and the generic JSONL
store engine under them in
[jsonl_store.rs](../crates/rocm-core/src/jsonl_store.rs): concurrent writers
across threads and processes losing no records, size-based rotation of the
event and audit logs under the same lock (no record lost or duplicated while
writers rotate, recent reads spanning the rollover, a failed rotation still
keeping the record and printing its one-shot warning to stderr, lock-free
readers never reading a file twice or skipping a generation), and proposal
compaction keeping every pending proposal, the
newest reviewed ones, and legacy proposal ids. The rotation tests in
`jsonl_store::tests` drive
`append_jsonl_record`/`load_recent_jsonl_records` directly with a custom
rotation policy and a record type of their own, so the engine's tests do not
depend on `automation.rs`; two further tests in `automation::tests` go through the public
`append_automation_event`/`append_audit_event` and
`load_recent_automation_events`/`load_recent_audit_events` wrappers instead,
at the real size cap, so the wiring between them and the rotation policy
itself stays covered. The repair of a torn tail, which normally replaces the
store and falls back to cutting the debris in place when that replacement
fails, has its own tests in `jsonl_store::tests`: each step injected to fail, the error naming
both causes when both fail, and a real fault on each platform (a directory
that takes no new files on Unix, a handle without delete sharing on Windows).
The user-visible side is `automations-07` through `automations-09`, plus
`automations-10` for the fallback, in
[automations.feature](../tests/e2e-cucumber/features/automations.feature).
`automations-10` makes the audit directory read-only, which does not bind root,
so it carries `@requires-dir-permissions` and resolves to a skip for a user the
permission bits do not bind (the self-hosted WSL2 guest runs as root) rather
than pass without testing the fallback.

Background helper (`rocm daemon`) lifecycle tests:

```bash
cargo nextest run -p rocm -E 'test(background_helper_not_spawned_when_no_automation_is_enabled) | test(background_helper_spawned_when_an_automation_is_enabled) | test(background_helper_is_started_when_the_exiting_daemon_publishes_stopped) | test(helper_note) | test(stop_output_carries) | test(plan_warns_about_a_helper) | test(unreadable_config)'
cargo nextest run -p rocmd -E 'test(automation_loop_)'
```

The first command checks that the autostart shared by `serve` and
`automations enable` spawns the helper only while an automation watcher is
enabled, and that an enable racing the helper's exit still gets a helper (the
decision is made under the autostart lock). The second drives the helper's loop
with a fast injected tick: it exits on its own once no watcher is enabled,
keeps running across several ticks while one is, stays when a watcher is
re-enabled inside the exit window, and publishes "stopped" and clears its spawn
claim under the autostart lock. The lock wait is its own select arm polled with
try-lock, so it neither parks a thread nor delays webhook dispatch or shutdown
(a test shuts the loop down while the lock is held) and gives up a stuck wait.
The note that `services stop` and `rocm uninstall` print about the helper is
derived from both whether a watcher is enabled and whether the helper is running:
`helper_note_follows_watcher_enabled_and_helper_running` pins the exact text for
all four combinations, `stop_output_carries_the_helper_note_...` and
`plan_warns_about_a_helper_...` pin what each surface prints for them, and
`background_helper_autostart_treats_an_unreadable_config_as_no_watcher` keeps a
bad config from failing a `serve` after its launch. The user-visible side is `automations-11` in
[automations.feature](../tests/e2e-cucumber/features/automations.feature)
(mock lane: enable starts a live helper, disabling the last watcher makes it
exit) and `serve-40` in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)
(GPU lanes: serving with no watcher enabled starts no helper. It pins lemonade, so
the Strix Halo Windows and Ubuntu lanes and the Instinct lanes, whose default
engine is vLLM, all serve it with lemonade, and it has no row in
[expectations.toml](../tests/e2e-cucumber/expectations.toml): the Linux row it
carried while lemonade serving there was broken (ROCMAI-898) was deleted once the
fix reached those lanes).

Anthropic-compatible `/v1/messages` endpoint (ROCMAI-597). The translation and
its HTTP front are tested in
[anthropic_proxy.rs](../apps/rocmd/src/anthropic_proxy.rs) against a stand-in
OpenAI engine, including an engine that has its own `/v1/messages` route, which is
still fronted by the proxy so a Claude model name works. The record's adoption of the published endpoint are tested in
[anthropic_endpoint.rs](../crates/rocm-core/src/anthropic_endpoint.rs) and
[service_record.rs](../crates/rocm-core/src/service_record.rs).

```bash
cargo test -p rocmd --lib anthropic_proxy
cargo test -p rocm-core --lib anthropic_endpoint
cargo test -p rocm-core --lib engine_refresh_adopts_the_published_anthropic_endpoint
cargo test -p rocm --bin rocm anthropic_endpoint
```

The user-visible side is `serve-50` (listed beside the OpenAI endpoint), `serve-51`
(a real Messages request is answered by the served model) and `serve-52`
(`services list` reports both endpoints healthy), `serve-53` (a request that offers a
tool and requires it gets a `tool_use` block back) and `serve-54`
(`@id:serve-anthropic-messages-streaming`, which sends `stream: true` and
checks the reply is an event stream that reassembles into text, with usage in
`message_delta`) in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature).
They run on the GPU lanes (`@requires-gpu`), with whichever engine the host
serves with. The proxy's unit tests cover the stream event sequence, a stream
that ends early, an engine refusal before the first byte, and the refusal of a
streaming request that offers `tools` (no scenario covers that refusal). The
tool-use translation (`tools`, `tool_choice`, `tool_use` and `tool_result`
blocks, the `tool_use` stop reason) is unit-tested against a fake engine in the
same module; `serve-53` is the real-engine check.

A recipe may publish a different build of the same model per engine, through the
`model_id_override` on its `engine_recipes` entry: Lemonade serves GGUF with an
explicit quantization variant, vLLM serves the safetensors repo. The resolution
is pinned on every host by `serve_small_assistant_resolves_the_gguf_build_on_lemonade`
and, catalog-wide, by `every_lemonade_catalog_recipe_resolves_to_a_servable_ref`
in [serve_cmd.rs](../apps/rocm/src/serve_cmd.rs) — the second fails for any
recipe that *lists* Lemonade whose resolved ref is a Hugging Face `owner/repo`
with no `:variant`, which the engine refuses only after it has already been
launched. A recipe that lists no Lemonade entry is still handed its canonical
id when Lemonade is reached some other way (an explicit `--engine`, a
configured default, the platform default), and that is deliberate: such a
recipe has no GGUF build to substitute.

```bash
cargo test -p rocm --bin rocm every_lemonade_catalog_recipe_resolves_to_a_servable_ref
```

The user-visible side is `serve-55` (`@id:serve-small-assistant-short-name`):
`rocm serve qwen-small` with no `--engine`, which must reach `ready` and answer.
It carries `@requires-gpu` and deliberately no `@requires-engine`, because the
engine is the CLI's to pick here — so the lane that exercises the Lemonade half
is whichever GPU lane defaults to Lemonade (the Strix Halo lanes, and W7900 on
the queue nightly only) and the vLLM half falls to the Instinct lane. Of all
these lanes only gfx942 (`e2e-gpu-queue`, an MI325X on the shared GPU queue) and the Strix Halo
Windows and WSL2 lanes run on pull requests ([e2e-selfhosted.yml](../.github/workflows/e2e-selfhosted.yml), when
the `serve` path filter matches; W7900 has no per-PR lane any more and runs only
on the queue nightly), and none of their check names is a required status
check, so the two unit tests above are the blocking per-PR coverage. The scenario
carries no [expectations.toml](../tests/e2e-cucumber/expectations.toml) row,
like the managed-Lemonade serves whose ROCMAI-898 rows were deleted (see the
ROCMAI-898 comment in that file for the evidence and what it does not cover).

An installed vLLM whose compiled extensions (`vllm._C`, `vllm._rocm_C`,
`vllm._C_stable_libtorch`) do not import against the runtime's torch is listed as
`runtime: installed, not usable` by `rocm engines list` (the listing is read-only, so
until a launch has written the compat shims it can still read `ready` where torch
needs them to import), and `rocm serve` refuses it before launching vLLM (the
guidance is in the service log). `serve-62` (`@id:serve-vllm-broken-extensions-reported-not-usable`,
`@requires-os:linux`) covers the listing hermetically, against a stand-in
interpreter, with no GPU, network or real vLLM. The `serve` refusal and the probe
are unit-tested in [process.rs](../engines/vllm/src/process.rs)
(`cargo test -p rocm-engine-vllm -- extension probe`, which also runs the `detect`
tests in `lib.rs`); the real `import vllm._C` failure
needs a GPU host with a mismatched wheel.

Natural-language plan handoff tests:

```bash
cargo test -p rocm --bin rocm hybrid_planner_normalizes_model_alias_and_structured_serve_call
cargo test -p rocm --bin rocm freeform_plan_next_action_surfaces_approval_action
cargo test -p rocm --bin rocm freeform_invocation_supports_leading_yes_for_natural_language_only
cargo test -p rocm --bin rocm freeform_invocation_rejects_unquoted_structured_command_names_after_yes
cargo test -p rocm --bin rocm freeform_invocation_rejects_flag_shaped_yes_request
cargo test -p rocm --bin rocm freeform_execution_validation_rejects_placeholder_tool_calls
cargo test -p rocm --bin rocm freeform_execution_header_surfaces_explicit_approval_and_tool_call
cargo test -p rocm --bin rocm hybrid_planner_driver_action_includes_yes_for_approved_execution
cargo test -p rocm --bin rocm render_freeform_plan_exposes_structured_tool_calls
cargo test -p rocm --bin rocm natural_serve_with_missing_model_does_not_focus_approval
cargo test -p rocm --bin rocm freeform_plan_dedup_prevents_provider_assisted_divergence
cargo test -p rocm --bin rocm freeform_execution_reuses_the_rendered_plan_without_rebuilding
```

In the TUI, recognized mutating plain-language requests render a plan and then
focus the normal approval card. Missing placeholders remain plan-only.
Outside the TUI, `rocm --yes <natural language request>` renders the same plan
and executes only the final structured `rocm` tool call after placeholder
validation. Requests beginning with flags or unquoted structured command names
are rejected; quote the natural-language request or phrase it as natural
language, and run structured commands directly with their own approval flag
when they define one.

Cloud provider opt-in tests:

```bash
cargo test -p rocm-core provider_config_defaults_to_local_only
cargo test -p rocm --bin rocm provider
cargo test -p rocm --bin rocm render_config_text_includes_telemetry_policy
```

OpenAI and Anthropic prompt sending must fail before env-key lookup or network
access until the provider is explicitly enabled with `rocm config
enable-provider <provider>`.

Cloud API keys are stored outside `config.json`:

```bash
printf '%s' "$OPENAI_API_KEY" | rocm config set-provider-key openai
rocm config enable-provider openai
rocm config show
rocm config clear-provider-key openai
```

`rocm config show` should report whether the key is saved in the OS secure
store, missing, or coming from `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` for the
current session. It must never print the key. Remote provider HTTP requests are
sent in-process so API keys are not passed through `curl` command arguments.
In the TUI, clearing a saved API key defaults to `Cancel`; users must move the
highlight to `Clear API key` before Enter removes anything.

Update-surface report test:

```bash
cargo test -p rocm --bin rocm render_update_text_reports_all_update_surfaces
```

`rocm update` must report runtime checks plus CLI, engine, and model-recipe
surfaces honestly. `rocm update --apply` remains runtime-only until production
metadata feeds exist for the other surfaces.

A check changes nothing, and that includes Python. Reading the index for a wheel
runtime needs the interpreter's wheel tag. A runtime that records a usable Python
supplies it. For one that does not, on a host with no usable Python, the check
used to download a managed `uv`, have it install Python and save that Python's
path in the config, only to ask it for the tag. The text report, `--json`, the
startup check that runs ahead of other commands, and the plan behind
`rocm update --apply --dry-run` now take the tag from the interpreter the layout
requires instead and prepare nothing; the text report adds a `python_note:` line
saying an update would use `uv` to install the managed Python, which the check did
not do. `--json` carries no such line, since its shape is the dashboard's
contract. `rocm update --apply` still prepares the Python, because the install
that follows needs it. Scenarios `update-09` (the report) and `update-10`
(`--dry-run`) check the note against the state it left, as `runtime-23` does for
the install preview: the recording `uv` was never run, and there is no
managed-tools folder and no saved config. They run on Linux; the entry points the
scenarios do not drive are covered by
`the_update_checks_prepare_no_python_and_the_apply_plan_does` in
[update.rs](../apps/rocm/src/therock/update.rs), which drives the report, the
JSON, the startup check, the check plan and `apply_runtime_update` with
`--dry-run`, with the plan an apply works from, and a real apply, as the controls
that show the stand-in `uv` is reachable. Which of the two plans a `--dry-run` and
an apply take is also pinned on every platform, Windows included, by
`a_dry_run_takes_the_check_and_an_apply_takes_the_plan` in
[update_cmd.rs](../apps/rocm/src/update_cmd.rs). Unlike the install preview, which fetches no
`uv`, the check on a ROCm 10 or newer runtime still resolves the package versions
with `uv pip compile` and can fetch the managed `uv`, though never a Python; the
scenarios above use the canonical layout, which needs no `uv`.

Runtime version-ordering tests:

```bash
cargo test -p rocm --bin rocm version_proptests
cargo xtask e2e -- -n 'update-0[78]'
```

Update checks that must not prepare Python:

```bash
cargo test -p rocm --bin rocm the_update_checks_prepare_no_python
cargo xtask e2e -- -n 'update-(09|10)'
```

Where `rocm install sdk` and `rocm update` compare runtime versions, they
compare them in one PEP 440 order over published version strings (`7.9` <
`7.10.0`, `7.0.0b1` < `7.0.0rc1` < `7.0.0` < `7.0.0.post1`, `7.2.4.70204` above
`7.2.4`). That covers picking the newest ROCm version from a wheel index,
breaking ties between tarball builds uploaded at the same time, and the
update-or-not verdict. It does not decide everything on its own: tarball builds
are picked by upload time first, and on the release channel only a stable
version in the strict `X.Y.Z` shape is a candidate at all, so a four-component
release such as `7.2.4.70204` is never picked there. The property tests check
that the order is total, that picks do not depend on the order the index lists
versions in, and that the update verdict points the same way as the order. Two
spellings of one version (`7.0.0-rc1` and `7.0.0rc1`) are not offered as an
update for a tarball runtime; a wheel runtime for an exact device target,
installed under one spelling, can still report `repair_available` against an
index that publishes the other,
because its runtime key and package specs carry the index's spelling.
`generator_reach_report` prints how often each hard case is generated (run it
with `-- --nocapture`), and fails if the generator stops reaching them.

Artifact integrity and engine protocol property tests:

```bash
cargo test -p rocm-core --test digest_gate_properties --test integrity_properties --test model_selector_properties
cargo test -p rocm-engine-protocol --test protocol_properties
cargo test -p rocm-core --lib endpoint_key
cargo test -p rocm-engine-lemonade --lib archive_digest
cargo test -p xtask verify_pinned_keys
```

These check the code that decides whether a download, a signature or the
pinned release key is authentic, and the code that decodes engine output. The
generators aim at near misses — a digest one nibble off or sharing a correct
prefix, a signature with one byte changed or leading zeros, a loopback spelling
padded or re-cased, a model id with a variant suffix — because a uniformly
random input is rejected by any implementation, correct or not. The loopback
property, `only_exact_loopback_spellings_skip_the_api_key`, runs next to the
function it checks, `is_public_bind_host` in
[`endpoint_key.rs`](../crates/rocm-core/src/endpoint_key.rs), so it is in the
`rocm-core` lib tests rather than in `protocol_properties`. The pinned-key
tests run the real check over a scratch repository root and walk every
position of the committed key. `model_selector_properties` also pins, rather
than asserts away, two shapes where readiness accepts an engine's reported name
for a different model: a bare family word such as `qwen` reads as ready for
other models of that family, in the catalog and beyond, and a catalog alias
that spells another catalog model's basename (`qwen3-32b`, an alias of
`Qwen/Qwen3-32B-FP8` and the basename of `Qwen/Qwen3-32B`) reads as ready for
that other model. The second is checked against a list of the catalog's
current collisions, so a catalog change that adds one fails the test.
The pinned-key tests also pin that a character outside the base64 alphabet
(a space, `!` or `.`) inserted into an installer's copy of the key is refused
as a malformed key block, in either installer, rather than ignored by the
comparison: an installer that embeds such a key cannot load it.
`non_base64_noise_in_an_embedded_key_is_refused_as_malformed` holds that.

Model recipe engine metadata checks:

```bash
cargo test -p rocm-core model_recipe_index
cargo test -p rocm-core model_recipe_index_signature_accepts_generated_key_and_rejects_tamper
cargo test -p rocm model_recipe_artifact_lines_surface_signed_index_metadata
cargo test -p rocm render_freeform_plan_exposes_structured_tool_calls
```

Engine-specific recipe metadata uses a versioned adapter/protocol hint for
`resolve_model` and launch. `/model` and `rocm serve` should show selected
engine recipe metadata clearly. First-party adapters must apply accepted
launch-time `required_flags`, reject mismatched engine ids or contract
versions, and fail loudly for unsupported flags instead of silently ignoring
them.

Release trust checks:

```bash
cargo test -p rocm --bin rocm metadata_signature_verification_accepts_generated_key_and_rejects_tamper
cargo test -p rocm-core model_recipe_index_signature_accepts_generated_key_and_rejects_tamper
cargo test -p rocm --bin rocm wsl_rocdxg_generated_digest_step_accepts_only_the_matching_file
cargo test -p rocm --bin rocm wsl_rocdxg_generated_steps_install_exactly_the_verified_file
cargo test -p rocm --bin rocm wsl_doc_manual_steps_stop_before_the_check_when_the_download_fails
python scripts/release_readiness.py --self-test
python scripts/build_wheel.py --self-test
bash scripts/setup-wsl-portable-build-deps.sh --self-test
bash scripts/reclaim-gpu.sh --self-test
```

The nightly stream canary has its own self-test, which checks each rule
against a fixture plan without the network:

```bash
python scripts/nightly_canary.py --self-test
```

What the scheduled canary checks, who is told and how to rerun it are in
[ci-hardware-testing.md](ci-hardware-testing.md#nightly-stream-canary).

The issue-triage script has a network-free self-test too (its behavior is
described in [issue-triage.md](issue-triage.md)):

```bash
python scripts/triage_issue.py --self-test
```

The vLLM route check (advisory) has a self-test of the same kind:

```bash
python scripts/vllm_route_check.py --self-test
```

What it checks and why it is not a required check are in
[ci-hardware-testing.md](ci-hardware-testing.md#vllm-route-check-advisory).

The ROCDXG digest check pins the shell fragment the WSL driver plan generates
as a whole string — so a change to its quoting, spacing or field order fails
the test rather than slipping past a substring assertion — and then runs that
same generated fragment against a real file, with only the digest and the path
redirected at a test payload: a matching digest, a mismatched one, a malformed
one, and an empty one. That step is the only thing authenticating a package
that is then installed as root, and this replaces the self-test that shipped
with the removed `scripts/wsl_setup_rocdxg.sh`. It needs a POSIX shell and
`sha256sum`, so it is Unix-only.

`wsl_rocdxg_generated_steps_install_exactly_the_verified_file` runs every
Execute step of that plan, each in its own `sh -c` as the CLI does, against
stand-ins for `sudo`, `curl`, `install`, `apt-get` and `ldconfig`. It proves the
file `apt-get` installs is the root-staged copy the digest was checked against,
that a tampered download stops the plan before `apt-get`, and that the private
download directory and the staged copy are both removed after a successful
install. When the check or `apt-get` fails, it checks the rejected package is
left in the root-only directory and that the next run of the same version
replaces it. It also checks the staging directories end up mode 0755. The
`curl` stand-in fails if it is run under `sudo` or asked to write anywhere but
a 0700 directory directly under `$TMPDIR`, so a plan that downloads as root or
straight into the staging directory fails the test. It is Unix-only too.
`wsl_rocdxg_plan_never_installs_from_a_path_another_user_can_write` checks the
same layout on the plan text for both the `sudo` and the already-root plan, and
scenario `@id:driver-install-wsl-dry-run-plan` checks it on the `--dry-run`
output on the `@requires-wsl` lane.
`wsl_doc_manual_steps_stop_before_the_check_when_the_download_fails` runs the
manual steps from [wsl.md](wsl.md) against the same kind of stand-ins. With a
copy an earlier run left staged and a download that fails, it checks that the
block stops before the digest check, installs nothing and exits non-zero, and
that the private download directory is removed. A failed install also exits
non-zero and removes that directory, and a good download installs once and
exits zero. It is Unix-only.

The native Linux GPU preflights (the Strix Halo Ubuntu lanes) are one script,
[`gpu-preflight.sh`](../.github/scripts/gpu-preflight.sh), which each lane runs
with its own `GPU_PREFLIGHT_MIN_FREE_GIB` (the script's default is 16, for a
discrete card; the Strix lanes pass 8). It applies two gates, because neither sees what the other does: a
bounded wait on free memory, and then `reclaim-gpu.sh --assert-clear`. The
memory floor is a fixed number of GiB against whatever pool `rocm-smi` reports,
so its sensitivity is set by the pool's size rather than by what a serve holds —
against a ~62 GiB Strix GTT aperture it trips only past ~54 GiB held, and
against a 192 GiB discrete card only past ~176 GiB, so a leftover `llama-server`
holding 10–20 GiB clears every lane. The process assertion catches that by
name. Every external call the script makes is bounded by `timeout 15`, the
`--assert-clear` scan included: that scan reads `/proc/<pid>/cmdline` for every
process, and a holder wedged in uninterruptible sleep — the state this gate
fires on — can block the read. A scan that does not finish **fails** the
preflight, with its own message, rather than being taken as a clear host; so
does a scan that could not be run at all — a missing script, a flag the two
scripts disagree about — which gets a third message rather than being reported
as a surviving process nobody can then find. The
floor is kept rather than replaced because the converse is just as
real and the process check cannot see it: a non-E2E tenant on a shared host can
exhaust the pool while running nothing the reclaim rules match. The two
Windows-native blocks remain PowerShell copies with the memory floor only; the
two WSL blocks remain advisory, warning where these fail.

`reclaim-gpu.sh` frees the GPU from engine processes a killed prior run leaked.
The self-hosted Linux GPU lanes run it before their GPU preflight, and again
with `--assert-clear` from inside the preflight once the memory floor is
satisfied — that mode kills nothing, exits non-zero naming any leaked process
still running, and reuses the same selection the reclaim itself acts on. The two
native Windows lanes have no bash and restate the rule in PowerShell instead,
with their root list pinned to the script's by an `xtask` contract test. The
WSL lanes skip the proactive reclaim before preflight — they provision a fresh
guest per job and unregister it afterwards, so no prior run's processes survive
into them — but they still call the script for `--report-holders` when their
preflight fails, as the other bash lanes do. The two native Windows lanes call
it at neither point: their preflight failure path has no PowerShell equivalent
of the diagnostic. Its `--self-test`
needs no GPU — it spawns decoy processes and asserts which ones the matching
rule selects — so it runs on the GitHub-hosted lane rather than only where GPU
hardware is held, under the same `heavy` path filter as the other checks there
(which any change under `scripts/` reaches).

The release-readiness self-test is cross-platform and uses only workspace-local
temporary files under `.rocm-work/tests/release-readiness`. It also checks exact
release asset sets, so stale archives and orphan checksum/signature sidecars in
`dist` fail before upload, and it validates both missing and explicitly
configured production trust inputs. Normal Linux and Windows CI run this
self-test before the install-lifecycle E2E scenarios.

The wheel self-test is offline and cross-platform too: normal Linux and Windows
CI run it (the `Wheel builder self-test` steps, under the same `heavy` path
filter as the other script self-tests, which any change under `scripts/`
reaches), and release CI runs it again before building a wheel. It runs inside a system temporary
directory, building wheels from a synthetic workspace and throwaway binaries,
and covers the git-tag-to-PEP-440 mapping (including the tags with no wheel and
the `--skip-unmappable-tag` policy, which forgives nothing but the tag's
shape), both platform tags, the exact wheel member set,
`METADATA`'s `License-File` lines, `RECORD` hashes and sizes, byte-identical
rebuilds, the `.sha256` sidecar text, the executable mode bits on the packed
`rocm`/`rocmd` entries (without them a pip install yields non-executable
binaries) and the reading of an `auditwheel` report. A real wheel is checked by
the release job itself: installed into a clean environment, `rocm --version`
must match the tag, `rocmd --version` must run and `rocm uninstall --dry-run`
must leave the pip-owned binaries alone. The self-test is what a pull request
runs; building a real wheel, installing it and running `auditwheel` against the
release container's binaries happen only in the release workflow (a tag push or a
`workflow_dispatch` run, either of which also publishes the release; it has no
dry-run mode). To try that locally, build the binaries, run
`python scripts/build_wheel.py --bin-dir target/release --platform <linux-amd64|windows-amd64> --version <workspace version>`,
install the wheel with `pip install --no-index` into a scratch virtual
environment and run `rocm uninstall --dry-run --keep-config --keep-data --keep-cache`
from it. `uninstall.feature` scenarios `uninstall-26` and `uninstall-27` cover
the guard on the blocking mock `e2e` lane with a copy of the binary under test
placed in a fake virtual environment and in a plain install folder. See
[release-trust.md](release-trust.md) for how the PyPI channel is secured.

### Packaging

`cargo xtask package <dist-name> [output-dir] [--target <triple>]` builds the
release distribution bundle in pure Rust — a `.tar.gz` on Unix and a `.zip` on
Windows — with a `sha256` sidecar and, when a signing key is configured, a
detached `.sig`. It replaces the former `scripts/package-{linux,windows}-release`
scripts and produces the same external artifact contract (bundle layout,
checksum syntax, signature presence, and installer compatibility). Signing
inputs come from the environment for parity with those scripts:
`ROCM_CLI_SIGNING_PRIVATE_KEY_PATH` (a PEM file) or
`ROCM_CLI_SIGNING_PRIVATE_KEY_PEM` (an inline PEM); set
`ROCM_CLI_REQUIRE_SIGNATURE=1` to fail unless a signature is produced.

### Install lifecycle (opt-in `@lifecycle` E2E)

The full install lifecycle — packaging, signature-verified install, tamper
rejection, reinstall, PATH handling, uninstall, and how download progress is
drawn (one bar per download that stays inside the terminal, a terminal too
narrow for a bar saying so rather than going silent, and the wget fallback) —
is expressed as `@lifecycle` scenarios in the [E2E cucumber suite](../tests/e2e-cucumber/README.md)
(`features/install_lifecycle.feature`). They drive `cargo xtask package`, the
real root installer (`install.sh` / `install.ps1`), and the installed binaries
end to end, replacing the former
`scripts/acceptance-install-upgrade-tui-uninstall.{sh,ps1}` scripts and
preserving the union of their assertions.

These scenarios are expensive and OS-mutating, so they are **skipped by
default** to keep `cargo xtask e2e` fast. Run only the lifecycle scenarios for
the current host by opting in and selecting that set through the harness:

```bash
E2E_INCLUDE_LIFECYCLE=1 E2E_ONLY_LIFECYCLE=1 cargo xtask e2e
```

The harness applies the matching OS requirement itself; do not select these
with cucumber's `--tags`/`-n` flags, because those bypass the suite's custom
expectation and applicability resolver.

Fish profile setup in `install.sh` is covered on its own by
[`tests/install-sh/run.sh`](../tests/install-sh/run.sh). That script signs a
local bundle, points the installer at a temporary home, and checks:

- a bash, zsh, or ksh login shell still updates its own profile and, with
  `fish` on `PATH`, also writes the fish `PATH` block and records both
  profiles;
- the fish completion script, starting with the marker line that names the
  install folder, and its `completions` record line, for a bash login shell
  with `fish` on `PATH`, a bash login shell with only `~/.config/fish`, and a
  fish login shell;
- an absolute `$XDG_CONFIG_HOME` moves fish's config and completions there,
  and a relative one leaves them in `~/.config/fish` (it names a different
  folder from each directory; both with a bash login shell only);
- a reinstall adds no second block or record line and reports fish's config
  as already configured;
- a fish config, or a bash profile, that already names the install folder with
  the user's own line is left alone and not recorded;
- a `rocm.fish` that is already there and was not written by the installer (a
  file, a link, a link whose target carries the marker, a dangling link) is
  left exactly as it is, not recorded, with a note, while one an earlier
  install wrote is replaced and recorded;
- a bash home with no fish install grows no fish config, and
  `ROCM_CLI_UPDATE_SHELL_PATH=0` writes no profile and no completions;
- a `rocm` that cannot print completions, or prints nothing, leaves the install
  and the `PATH` block in place with a note. The stub fails only once, as a
  failure that clears by itself would, and the printed lines, run as printed
  from a bare environment in a home whose name holds a space, then create the
  file; `rocm` is never handed the installer's stdin;
- a profile that cannot be created is reported rather than claimed as updated,
  and not recorded; as a non-root user only, so is one that cannot be written,
  under both `sh` and `bash`.

It needs no network or GPU. Set `INSTALL_SH` to run it against another copy of
the installer. The Linux `build-and-test` job runs it when the change touches
the heavy path (`needs.changes.outputs.heavy == 'true'`):

```bash
sh tests/install-sh/run.sh
```

The `pr-<number>` channel of `install.sh` (install the bundle CI built for a
pull request) is covered by
[`tests/install-sh/pr_channel.sh`](../tests/install-sh/pr_channel.sh). It puts a
stub `gh` first on `PATH` that serves a local bundle, and checks:

- the install uses the newest CI run for the head commit that still has an
  unexpired artifact, found by run id: with the newest run's artifact expired
  it takes the next run, and downloads neither the expired nor an older one;
- the pinned release signing keys are not applied, so the bundle installs on
  its checksum alone and the output says it is unsigned, while
  `ROCM_CLI_REQUIRE_SIGNATURE=1` fails with nothing installed instead of being
  skipped;
- a wrong checksum, an unknown pull request, a pull request with no CI run,
  one whose builds have all expired (the message names the 7 day retention),
  a malformed channel (`pr-abc`, `pr-`, `pr-12x`, refused before `gh` is
  called) and a missing `gh` each fail naming the cause, with no files
  installed;
- `ROCM_CLI_GITHUB_REPO` moves the lookup and the download to that repository;
- an empty head commit is refused, and a run whose artifact list cannot be read
  is skipped in favour of the next run instead of being taken as having a build;
- `ROCM_CLI_ARCHIVE`, `ROCM_CLI_DOWNLOAD_BASE` and `ROCM_CLI_DOWNLOAD_ONLY`
  with a `pr-` channel are refused, not ignored, before `gh` is called;
- a public key the user names, through `ROCM_CLI_SIGNING_PUBLIC_KEY_PATH` or
  `ROCM_CLI_SIGNING_PUBLIC_KEY_PEM`, is not cleared with the pinned ones: it
  asks for verification and the install fails on the signature the bundle
  lacks (each variable is checked on its own);
- the stub rejects `gh pr view` without `--json headRefOid --jq .headRefOid`
  and a run listing without `per_page=100`, and a run whose artifact list
  cannot be read is skipped with a note saying so;
- a required signature is refused with a message that does not point at a key
  (CI never signs these bundles), and the expiry and workflow filters decide
  the run: the stub hands the installer a newer run of another workflow and
  expired artifacts, which it leaves out only where the installer's `--jq`
  expression filters them;
- the installer arriving on stdin, as under `curl | sh`, still installs: the
  stub drains its stdin as a real `gh` may, so a `gh` call that is not
  redirected from `/dev/null` swallows the rest of the script.

The stub fails a call that names another repository than the one under test,
lists runs for any commit but the pull request's head, or asks for or downloads
another artifact than `rocm-cli-pr-linux-amd64`, so an installer that drops one
of those fails here. It prints what the installer's `--jq` filters would, so
the filters themselves are not exercised; they were run against the live API
when the channel was written. It needs no network or GPU, and `INSTALL_SH` selects
another copy of the installer. The Linux `build-and-test` job runs it under the
same `heavy` condition as the fish checks:

```bash
sh tests/install-sh/pr_channel.sh
```

Both installers' `pr-<number>` channel is also covered end to end in the
lifecycle set above, with the `fake-gh` stand-in
([`fake-gh.rs`](../tests/e2e-cucumber/src/bin/fake-gh.rs)) in front of `PATH`
and a bundle packaged unsigned, as CI packages it:
`@id:lifecycle-linux-pr-channel-installs-ci-build` (lifecycle-38) and
`@id:lifecycle-windows-pr-channel-installs-ci-build` (lifecycle-39) install the
newest unexpired build, say it is unsigned and verify no signature, and run the
installed `rocm`; the build they use belongs to a run with no conclusion yet, so
that branch of each installer is exercised too.
`@id:lifecycle-linux-pr-channel-refuses-required-signature` (lifecycle-40) and
`@id:lifecycle-windows-pr-channel-refuses-required-signature` (lifecycle-41)
keep `ROCM_CLI_REQUIRE_SIGNATURE=1` and check the install fails instead of
skipping it, and
`@id:lifecycle-linux-pr-channel-refuses-bundle-without-signature` (lifecycle-42)
and `@id:lifecycle-windows-pr-channel-refuses-bundle-without-signature`
(lifecycle-43) supply a public key and check the unsigned bundle is refused,
each installing nothing. `@id:lifecycle-linux-pr-channel-refuses-expired-builds`
(lifecycle-44) and `@id:lifecycle-windows-pr-channel-refuses-expired-builds`
(lifecycle-45) refuse a pull request whose builds have all expired and install
nothing. `@id:lifecycle-linux-pr-channel-rejects-bad-checksum` (lifecycle-46)
and `@id:lifecycle-windows-pr-channel-rejects-bad-checksum` (lifecycle-47)
corrupt the bundle's checksum sidecar,
`@id:lifecycle-linux-pr-channel-unknown-pull-request` (lifecycle-48) and
`@id:lifecycle-windows-pr-channel-unknown-pull-request` (lifecycle-49) ask for a
pull request GitHub does not know, and
`@id:lifecycle-linux-pr-channel-malformed-number` (lifecycle-50) and
`@id:lifecycle-windows-pr-channel-malformed-number` (lifecycle-51) give
`pr-abc`, which is refused before `gh` is called; each installs nothing.
`@id:lifecycle-linux-pr-channel-no-ci-run` (lifecycle-52) and
`@id:lifecycle-windows-pr-channel-no-ci-run` (lifecycle-53) ask for a pull
request with a head commit but no CI run,
`@id:lifecycle-linux-pr-channel-gh-missing` (lifecycle-54) and
`@id:lifecycle-windows-pr-channel-gh-missing` (lifecycle-55) run with no `gh` on
`PATH`, and `@id:lifecycle-linux-pr-channel-refuses-download-base`
(lifecycle-56) and `@id:lifecycle-windows-pr-channel-refuses-download-base`
(lifecycle-57) set `ROCM_CLI_DOWNLOAD_BASE`, which is refused before `gh` is
called. The Windows ones run on the Windows lifecycle lane; `install.ps1` has no
hermetic script of its own, so the cases only `pr_channel.sh` covers (an empty
head commit, a run whose artifact list cannot be read, a pull request artifact
without its `.sha256`, and `ROCM_CLI_ARCHIVE` or `ROCM_CLI_DOWNLOAD_ONLY` with
the channel, which `install.ps1` has no variable for) have no Windows test yet.

`fake-gh` is as strict as the real API: it fails a call that names the wrong
repository, lists runs for another commit than the pull request's head, or asks
for or downloads another artifact than the platform's pull request bundle. It
also hands the installer what the real API would, a newer run of another
workflow with a live artifact and expired artifacts on the newest CI run, and
applies the expiry and workflow filters only where the installer asks for them,
so an installer that drops one of those fails the install scenarios (38 and
39).

The same path with the packaged binary, including `rocm uninstall` putting the
bash and fish configs back and removing the fish completions, is
`@id:lifecycle-linux-fish-configured-from-bash` (lifecycle-32) in the lifecycle
set above. `@id:lifecycle-linux-fish-completions-not-ours-kept` (lifecycle-33)
checks that uninstall leaves a `rocm.fish` the user wrote over the installer's
and says so, `@id:lifecycle-linux-fish-completions-removal-failure-warns`
(lifecycle-34) that a `rocm.fish` it cannot remove is a warning while the rest
of the uninstall still happens, and
`@id:lifecycle-linux-fish-existing-completions-left-alone` (lifecycle-35) that
the installer leaves a `rocm.fish` it did not write, says so, and uninstall
leaves it too. lifecycle-34 makes the `completions` folder read-only, so it
needs a non-root runner. `@id:lifecycle-linux-uninstall-keep-binaries-keeps-path`
(lifecycle-25) also seeds fish and checks the completions stay with
`--keep-binaries`.

The `windows-release` job of the required `windows-build-and-test` lane
additionally folds in the hermetic `comfyui-01`/`comfyui-02`/`comfyui-03`
scenarios, the native-Windows vLLM refusal scenarios
`serve-33`/`serve-34`/`serve-35`, and the side-by-side runtime scenarios
`runtime-lifecycle-19`/`runtime-lifecycle-20`/`runtime-lifecycle-21` (none of
them `@lifecycle`) via `E2E_ALSO_RUN_IDS`, a comma-separated list of `@id`s:

```powershell
$env:E2E_INCLUDE_LIFECYCLE = "1"
$env:E2E_ONLY_LIFECYCLE = "1"
$env:E2E_ALSO_RUN_IDS = "comfyui-uv-install-failure-names-log,comfyui-uv-install-progress-streamed,comfyui-ambiguous-runtime-actionable,serve-vllm-refused-on-native-windows,serve-vllm-install-refused-on-native-windows,serve-vllm-install-with-runtime-refused-on-native-windows,runtime-lifecycle-side-by-side-across-packaging-change,runtime-lifecycle-side-by-side-uninstall-keeps-the-others,runtime-lifecycle-side-by-side-shared-name-refused"
cargo xtask e2e
```

All nine are hermetic (planted fixture binaries or runtimes, no GPU, no
network) and Windows-portable without being tagged `@lifecycle` — they are
ComfyUI install, vLLM refusal and runtime-selection scenarios, not release
packaging/install/uninstall ones, and tagging them `@lifecycle` would drop
them out of the full-suite runs in `nightly.yml` and `e2e-selfhosted.yml`,
neither of which sets `E2E_INCLUDE_LIFECYCLE`. `E2E_ALSO_RUN_IDS` selects them
into this lane instead, so this is the one required lane that guarantees
Windows coverage for them; the self-hosted Windows lane that otherwise runs
them is optional.

Heavy CI runs the matching set per platform. The scenarios reject untrusted
signers, bad checksums, bad detached signatures, and missing required signature
sidecars before activation. On Linux, with no public key supplied and no
signature asked for, an install of a specific version with
`ROCM_CLI_REQUIRE_SIGNATURE=0` still rejects an archive signed with a local key,
which the pinned release key does not accept (lifecycle-36), and a release
install with the variable unset still rejects an archive with no `.sig`
(lifecycle-37). The missing-`.sig` case with nothing asked for is covered on
the `release` channel only. Both scenarios are Linux-only: on Windows, the
same default path (no key supplied, no signature asked for) has no scenario,
and lifecycle-17 covers a no-key install only with the requirement set. The
scenarios also assert the installer's get-started block (banner art only on a
UTF-8 terminal), `!!` failure marker, and absence of ANSI escapes in
piped or `NO_COLOR` output (the colored TTY branch is not driven by any
scenario); cover generated private-key PEM packaging and
generated public-key PEM installer verification; verify first-install PATH setup
(Windows persists the install folder to the user PATH and restores it afterward;
Linux writes the shell profile); reinstall stale-manifest purge and config
preservation; a Windows loopback-HTTP install; isolated installed-binary
directory smoke checks (`rocm examine` must read only the isolated
config/data/cache, never the real user `.rocm` state); and uninstall: a full
purge that also restores the shell profile, the Windows user `PATH` taken back
off with its other entries and its registry type kept, the `PATH` change kept while another program shares the install folder or
with `--keep-binaries`, a `PATH` change that cannot be undone removing nothing
so it can be retried, a profile and install-folder spelling found only through
the installer's record, and the running Windows `rocm.exe` removed. The two
Windows scenarios that change the user `PATH` are `@serial`, since it is one
registry value for the whole machine.
Each scenario generates its own local keys, package, and install root under a
per-scenario temp directory, so they are independent and sign with generated
local keys only. No scenario holds the production private key, which is an
owner-controlled release secret; lifecycle-03 and lifecycle-36 (Linux) and
lifecycle-17 (Windows) use the pinned production public key only to show that it
rejects a locally signed archive.

If the host does not have `libcap-dev` or `libssl-dev`, run
`bash scripts/setup-wsl-portable-build-deps.sh` first: it downloads the Ubuntu
development packages into `.rocm-work/tools/wsl-build-deps`, extracts only the
headers, libraries, and pkg-config metadata there, and points
`PKG_CONFIG_PATH`/`PKG_CONFIG_SYSROOT_DIR` at that local copy — no sudo required.
Run `bash scripts/setup-wsl-portable-build-deps.sh --self-test` to verify the
portable sysroot normalization path without apt, network access, or a real WSL
package download.

Automation endpoint-health event tests:

```bash
cargo test -p rocmd event_collector
cargo test -p rocmd event_collector_emits_endpoint_recoverable_service_event
cargo test -p rocmd server_recover_local_webhook_does_not_restart_healthy_service
cargo test -p rocmd recovery_reason_display_avoids_raw_status_tokens
cargo test -p rocmd recovery_does_not_restart_a_service_whose_stop_is_unconfirmed
cargo test -p rocmd recovery_skips_a_failed_service_only_while_its_stop_request_stands
cargo test -p rocmd restart_managed_service_drops_the_replaced_runs_engine_pid
cargo test -p rocmd supervisor_exit_write_keeps_a_standing_stop_marker
cargo test -p rocmd supervisor_exit_write_leaves_a_record_it_no_longer_owns
cargo test -p rocmd supervise_service_first_write_keeps_a_standing_stop_marker
cargo test -p rocmd restart_failure_write_keeps_a_stop_marker_set_meanwhile
cargo test -p rocmd restart_records_its_supervisor_without_erasing_a_stop_marker
cargo test -p rocmd restart_leaves_a_record_naming_another_supervisor_or_none
cargo test -p rocmd daemon_host
cargo test -p rocmd restart_runs_supervise_on_the_rocmd_it_is_given
cargo test -p rocmd restart_without_a_rocmd_to_run_changes_nothing
cargo test -p rocmd supervise_runs_the_engine_on_the_rocm_beside_rocmd
cargo test -p rocmd supervise_without_a_rocm_beside_rocmd_changes_nothing
cargo test -p rocmd supervise_terminates_the_engine_when_recording_its_pid_fails
cargo test -p rocmd supervise_terminates_the_engine_when_recording_ready_fails
cargo test -p rocmd supervise_empties_a_log_left_by_an_earlier_run
cargo test -p rocmd an_engine_child_dropped_before_its_wait_is_terminated_and_reaped
cargo test -p rocmd an_engine_child_that_was_waited_for_is_not_signalled_on_drop
cargo test -p rocmd terminate_recovery_supervisor_kills_and_reaps_the_child_and_its_tree
cargo test -p rocmd a_termination_that_leaves_the_child_alive_neither_blocks_nor_stays_silent
cargo test -p rocmd a_termination_that_stops_the_child_reaps_it_and_reports_nothing
cargo test -p rocmd a_termination_with_unconfirmed_descendants_reaps_the_child_and_says_so
cargo test -p rocmd an_unconfirmed_termination_still_reaps_a_child_that_already_exited
cargo test -p rocmd a_failed_wait_leaves_the_engine_guard_armed
cargo test -p rocmd a_dropped_engine_guard_logs_a_termination_it_could_not_confirm
cargo test -p rocmd a_dropped_engine_guard_reports_to_stderr_by_default
cargo test -p rocmd a_report_that_cannot_be_written_does_not_panic
cargo test -p rocmd restart_reports_a_supervisor_it_could_not_confirm_stopped_in_its_error
cargo test -p rocmd restart_hands_the_supervisor_its_service_log_as_stderr
cargo test -p rocmd supervise_engine_output_does_not_overwrite_lines_appended_to_its_log
cargo test -p rocmd engine_request_runs_the_stdio_command_on_the_rocm_beside_rocmd
cargo test -p rocmd engine_request_without_a_rocm_beside_rocmd_names_it
cargo test -p rocm-core sibling_binary_path_from
cargo test -p rocm --bin rocm stop_records_its_marker_on_disk_before_any_process_is_signalled
cargo test -p rocm --bin rocm stop_does_not_confirm_when_a_restart_recorded_new_processes_meanwhile
cargo test -p rocm --bin rocm stop_final_write_keeps_what_others_wrote_while_it_ran
cargo test -p rocm --bin rocm restart_does_not_start_an_engine_over_an_unconfirmed_stop
cargo test -p rocm --bin rocm restart_readiness_write_keeps_a_stop_asked_for_while_it_waited
cargo test -p rocm --bin rocm restart_readiness_write_leaves_a_stop_that_finished_meanwhile
cargo test -p rocm --bin rocm restart_reports_a_child_it_could_not_record_and_writes_nothing
cargo test -p rocm --bin rocm restarted_child_record_names_the_runtime_the_restart_was_pinned_to
```

Server recovery never restarts a service with a standing stop request
(`stop_requested_unix_ms`): one whose stop is in flight, or could not be
confirmed. Without that, an unconfirmed stop — which leaves the status at
`ready` — would be undone by the `server-recover` watcher. So both stops
(`rocmd`'s and `rocm services stop`) persist the marker before signalling
anything, and the supervisor's and a restart's later writes re-read the
record and never clear it. Each stop also re-reads the record before its own
final write, and confirms the stop only if that record still names the
processes it handled. `rocm services restart` (and the `restart_server`
sandbox tool) starts a new engine only after its stop is confirmed; otherwise
it reports the unconfirmed stop and starts nothing. Its own later writes are
applied to the record as it is on disk, and only while it still reads as the
restart left it, so a stop asked for during the restart keeps its marker.

The daemon runs as the `rocmd` binary or embedded in `rocm` (`rocm daemon`),
and each binary has commands the other lacks: `supervise` is `rocmd`'s, and the
hidden engine commands (`__engine-serve-http`, `__engine-stdio`) are `rocm`'s.
Every daemon spawn therefore asks `DaemonHost` for the binary instead of
re-executing its own: the recovery restart runs `supervise` on `rocmd`, and the
supervisor starts its engine, polls its readiness and asks it to stop through
`rocm`, each the current executable when the daemon is that binary and the
sibling installed beside it otherwise, named in the error when there is none.
`rocmd`'s unit tests never reach the real host: under test `DaemonHost::detect`
returns the test binary for both commands and looks for no sibling, the two
stand-in hosts name only the binary they stand in for and fail when asked for
the other, each test that needs a different host passes the code under test one
of its own, and a test that needs a binary writes a stand-in script (its shell
and `sleep` found on `PATH` once and asserted by name), so none of them can run
a `rocm` or `rocmd` that happens to sit in the build directory. `run_from_args_marks_the_process_as_embedded_in_rocm`
checks the embedded marking in a child run of the test binary, because the flag
is process-wide.

Automation GPU-metrics event tests:

```bash
cargo test -p rocmd gpu_metrics
cargo test -p rocmd event_collector_emits_gpu_metrics_event_when_enabled
```

The `gpu-metrics` watcher is read-only in all modes. It records bounded local
`amd-smi` telemetry availability or unavailability and must not queue proposals
or take thermal/serving actions until a policy is explicitly defined.

Automation cache-warm event tests:

```bash
cargo test -p rocmd local_webhook_cache_warm_builds_prefetch_event
cargo test -p rocmd local_webhook_cache_warm_rejects_other_cache_events
cargo test -p rocmd cache_warm_propose_mode_queues_prefetch_proposal
cargo test -p rocmd cache_warm_unknown_artifact_does_not_queue_proposal
cargo test -p rocmd cache_warm_contained_mode_still_requires_reviewed_source_policy
```

The `cache-warm` watcher accepts exactly `cache.warm`, requires
`payload.artifact_ref`, verifies that the ref exists in the model recipe
registry before queueing, queues a reviewed `prefetch_artifact` proposal, and
does not grant webhook payloads arbitrary tool choice or automatic download
permission. The TUI can add reviewed source-policy fields with
`/automations edit <id> allow-download yes` and
`/automations edit <id> artifact-max-bytes <bytes>`; approved downloads require
that byte limit.

Automation driver-upgrade event tests:

```bash
cargo test -p rocmd local_webhook_driver_upgrade
cargo test -p rocmd driver_upgrade
cargo test -p rocmd driver_upgrade_contained_mode_runs_restricted_driver_plan
cargo test -p rocmd driver_upgrade_contained_mode_requires_restricted_driver_plan_tool
cargo test -p rocmd sandbox_driver_plan_value_is_read_only_and_preserves_output
cargo test -p rocm-core builtin_watchers_include_reviewed_driver_upgrade
```

The `driver-upgrade` watcher accepts exactly `update.available` with
`payload.component=driver`. In `propose` mode it queues a reviewed
`driver_plan` proposal. In `contained` mode it consumes the restricted
`driver_plan` tool result directly. Both paths stay read-only; the user-facing
approval should say it shows the driver plan only and that no driver will be
installed.

Automation local-webhook source tests:

```bash
cargo test -p rocmd local_webhook
cargo test -p rocmd local_webhook_therock_update_accepts_exact_schedule_tick_only
cargo test -p rocmd local_webhook_server_recover_rejects_nonrecoverable_service_kind
cargo test -p rocmd local_webhook_gpu_metrics_rejects_thermal_action_kinds
cargo test -p rocm render_automations_text_surfaces_local_webhook_endpoint
```

The local webhook source is loopback-only. It is enabled only with
`rocmd run --automations-enabled --local-webhook-port <port>`, accepts JSON
`POST /automation-events`, validates `watcher_hint` and `kind` against the
exact event kinds accepted by that watcher, and then dispatches through the
same watcher policy paths as scheduler, managed-service recovery, GPU
telemetry, and cache-warm proposal events. See `docs/automations.md` for the
local curl smoke and accepted fields.

The check that keeps a repeated alert from queueing a second request while the
first still waits (`gpu-thermal-protect` stop requests, `server-recover` restart
requests) reads the whole proposal store, so a pending request is found however
many proposals were queued after it:

```bash
cargo test -p rocmd older_than_the_recent_window
```

The user-visible side is `automations-12` in
[automations.feature](../tests/e2e-cucumber/features/automations.feature). It
starts the real `rocmd run --automations-enabled --local-webhook-port 0`, posts
the same thermal alert to its webhook twice with more proposals than the store
keeps of reviewed ones queued in between (beyond a recent-window read of that
size), and checks that one stop request is left waiting. It is Linux only (`@requires-os:linux`): the managed server's
recorded process is a disposable `sleep`.

vLLM TheRock GPU acceptance:

```bash
cargo test -p rocm-engine-vllm write_running_state_records_managed_therock_env_for_gpu_verification
cargo test -p rocm-engine-vllm managed_env_reflects_managed_runtime_manifest_source
cargo test -p rocm-engine-vllm resolve_model_omits_gpu_memory_utilization_default
python -m py_compile scripts/vllm_therock_gpu_test.py
python scripts/vllm_therock_gpu_test.py --self-test

# On Linux/WSL with vLLM installed in the active rocm-cli managed TheRock venv:
python3 scripts/vllm_therock_gpu_test.py \
  --engine /home/user/.cache/rocm-cli-target/debug/rocm-engine-vllm \
  --model facebook/opt-125m
```

The script defaults to the active exact runtime key. If `--runtime-id` is used,
it must be an exact runtime key or an unambiguous runtime id. It requires
`gpu_required`, rejects external vLLM command overrides, checks `/health` and
`/v1/completions`, and verifies loaded ROCm libraries came from the managed
TheRock SDK wheel directories.
For TheRock 7.13, patch vLLM's GPTQ ROCm compatibility guard to include HIP
7.13 before building from source; otherwise `q_gemm.hip` can fail on missing
`half`/`half2` `atomicAdd` overloads. Building from source needs the compiler
toolchain, so install the runtime with `rocm install sdk --devel` (see
[vllm.md](vllm.md)).
On native Windows this script prints a JSON skip result; run it from WSL/Linux
for live ROCm GPU acceptance.

## The Serve Reuse Exemption From The No-GPU Refusal

Under the default `gpu_required` policy, `rocm serve` refuses on a host with no
usable AMD GPU before any engine work. A `serve` that matches an
already-running managed service for the same engine and model launches nothing,
so it is exempt and reaches the reuse short-circuit. See
[the README](../README.md#reuse-is-exempt-from-the-no-gpu-refusal) for the
user-facing contract.

The pre-gate that decides which invocations may skip the refusal:

```bash
cargo test -p rocm --bin rocm reuse_pregate_
```

The pre-gate has five conditions. Three decide whether a live record matches
this invocation, and each has a test that fails when only that condition is
broken — `reuse_pregate_still_keys_on_the_engine` for the engine,
`reuse_pregate_admits_a_match_on_the_raw_model_ref_alone` for the
`record.model_ref` arm (every other positive case also matches on the canonical
id, so without it that arm was deletable with the suite green), and
`reuse_pregate_rejects_a_record_that_is_no_longer_live` for
`managed_service_is_live`, which the shared helper otherwise always satisfies.

The other two decide whether the gate may be consulted at all, and both live in
`reuse_pregate_opens` (`apps/rocm/src/serve_cmd.rs`):

- `host_has_no_usable_gpu` — the no-usable-GPU bail's own predicate, computed
  once in `serve()` and handed to both. On a host that has a usable GPU the bail
  cannot fire, so reuse buys nothing and the gate stays shut — which keeps
  `--gpu` validation in the position #267 gave it. An unprobeable platform is
  "unknown", not "no GPU", so it does not open the gate either.
- `cpu_only` — a `--device cpu_only` serve never reaches the bail, so it has
  nothing to exempt. (The CLI cannot actually produce that policy today;
  `parse_device_policy` rejects it. The term is the helper's own guard.)

`the_reuse_pregate_stays_shut_on_a_host_that_has_a_usable_gpu` covers both,
including that the managed-service probe is not even *consulted* on a GPU host
(`load_managed_services` refreshes liveness and can cost a probe and a
`record.write()` per live record).

That unit test exercises `reuse_pregate_opens` directly, so on its own it cannot
see `serve()` ceasing to pass `host_has_no_usable_gpu` at the call site — the
call site is a seam no unit test in `apps/rocm` can reach, because the host GPU
probe is a real hardware probe with no injection point. serve-31 closes it, and
being `@requires-gpu` it runs on the **`E2E self-hosted`** lane only, never on
the per-PR mock lane. The host predicate itself is the shared
`host_has_no_usable_gpu` function, called by both the bail and the test rather
than restated in either, so the test cannot drift from the production rule.

The bypass decision's other arguments are in the same position — the unit tests
in [`launch_transaction.rs`](../apps/rocm/src/service_launch/launch_transaction.rs) pin `managed_service_reuse_refusal` itself,
not which values `serve()` hands it — so each one has a scenario instead:
serve-30 for `require_api_key`, serve-32 for the requested recipe. The device
policy needs neither: the predicate takes it by value rather than as an
`Option`, so a call site that drops it does not compile.

E2E scenarios, in
[`tests/e2e-cucumber/features/model_serving.feature`](../tests/e2e-cucumber/features/model_serving.feature).
Run the suite unfiltered and let the harness select:

```bash
cargo xtask e2e
```

Unfiltered, deliberately — do not reach for the `cargo xtask e2e -- -n "..."`
form other sections of this file use. Cucumber 0.23 honours *either* its own CLI
filter *or* the harness closure, never both, so `-n` and `--tags` bypass the OS,
capability and expectation resolution that decides whether a scenario may run at
all (see the comment at
[`tests/e2e-cucumber/tests/e2e.rs`](../tests/e2e-cucumber/tests/e2e.rs), above
`only_lifecycle`). That caveat applies to every `-n` in this file, but it bites
hardest here: these five are selected *by* host GPU state, so `-n` runs them on
hosts whose premise does not hold — serve-28/29/30/32 need a host with no usable
AMD GPU and serve-31 needs one with a GPU, and each silently reports the wrong
answer on the other. (The one supported way to drive them off their own lane is
to make the host match: masking every device with `HIP_VISIBLE_DEVICES=` makes
the harness and the product agree the host has no usable GPU, which is what the
mock lane has.) Note also that `-n` matches the scenario *name* (`serve-28 -
Reuse succeeds on a GPU-less host`), not the `@id:` tag, so passing an id to it
selects nothing and the run fails with `0 scenarios executed` (see
[E2E runs that test nothing fail](#e2e-runs-that-test-nothing-fail)).

- serve-28, `@id:serve-reuse-exempt-from-no-gpu-refusal` — a `serve` that
  matches an already-running vLLM service on a GPU-less host is not refused: it
  prints the reuse summary. The only end-to-end proof of the exemption's happy
  path.
- serve-29, `@id:serve-unrelated-live-service-still-fails-fast` — a live
  Lemonade service for an *unrelated* model does not soften the no-GPU refusal:
  serving a different model is refused before any engine starts, and nothing is
  prepared or downloaded. Lemonade specifically, because it manages its own
  runtime and so is the engine whose preparation is user-visible.
  It carries a second premise — a configured setup venv the runtime registry has
  not yet recorded — which makes the refusal's *ordering* observable. `rocm
  serve` resolves its runtime selection below the no-GPU bail deliberately,
  because that resolution reaches `recover_setup_runtime_registration`, which
  writes a runtime registry manifest and can fail with a manifest error that has
  nothing to do with the GPU. Recovery returns early when no setup venv is
  configured, and no other e2e root has one, so without this fixture the call
  could be hoisted above the bail with every refusal scenario still green. The
  final `Then` asserts the registry is still empty after the refusal.
- serve-30, `@id:serve-unreusable-live-service-still-fails-fast` — a live vLLM
  service for the *same* model, which this invocation nonetheless cannot reuse
  (`--require-api-key` against a service that has no key), also does not soften
  the refusal. This is the pre-gate's *acceptance* term, which serve-28 and
  serve-29 cannot reach: serve-28 plants a record that really is reusable, and
  serve-29 fails the gate's outer engine/model condition before the acceptance
  test runs. The discriminating assertion is that the `rocm services stop`
  advice is absent — that advice is printed only from the spawn, which is
  reachable only once the no-GPU bail has been bypassed.
- serve-32, `@id:serve-recipe-mismatched-live-service-still-fails-fast` — the
  same shape for the *other* independent argument of that acceptance test. A
  live vLLM service for the same model, against a serve that asks for a
  `--tool-call-parser` the service was not started with, is a recipe mismatch,
  so it also earns no bypass. serve-30 cannot stand in for it: the record every
  other scenario plants carries `engine_recipe_json: null`, which is exactly
  what a serve with no recipe-bearing flags requests, so the recipe argument
  matched whether `serve()` passed it or not. `--tool-call-parser` is the
  cheapest way to make the requested recipe non-null without a catalog entry —
  on vLLM it synthesizes a recipe hint for a model that has none. The
  discriminating assertion is that the message is still the no-GPU one: grant
  the bypass and the run reaches the spawn, whose own recipe-mismatch refusal
  replaces it.

Those four carry `@requires-no-gpu` (their premise is a host with no usable AMD
GPU), so they get their live coverage on the GitHub-hosted mock lane; serve-28,
serve-30 and serve-32 also carry `@requires-os:linux`.

The fifth is the pre-gate's other half, and it is the one that needs real
hardware:

- serve-31, `@id:serve-live-reuse-candidate-does-not-preempt-gpu-validation`
  (**`@requires-gpu`**, so the `E2E self-hosted` lane only) — on a host that
  *does* have a usable GPU, a live service this invocation really could reuse
  still does not pull engine or registry work ahead of `--gpu` validation. The
  record matches on liveness, engine and canonical model id, so every term of
  the pre-gate except `host_has_no_usable_gpu` is satisfied and that predicate
  alone is what holds the gate shut. It reuses serve-29's setup-venv fixture so
  the final `Then` can assert the registry is still empty: with the gate wrongly
  open, `recover_setup_runtime_registration` re-files the planted manifest before
  the refusal. This is the only check in the repo that fails if `serve()` stops
  passing the host predicate into `reuse_pregate_opens` — the unit test pins the
  helper, not the call site, and the four no-GPU scenarios above run where the
  gate opens either way.

## Serve OOM Guidance

The `rocm serve` interactive deployment summary's out-of-memory note is checked
here. See [the README](../README.md#when-a-serve-runs-out-of-gpu-memory)
for the user-facing contract and [vllm.md](vllm.md#shared-or-busy-gpus) for the
flag and the quoting rule.

Focused unit coverage — what counts as a vLLM OOM, and which log line is routed
into the printed `rocm diagnose --symptom` command:

```bash
cargo test -p rocm-core vllm_oom_gate_matches_allocator_signatures_but_not_generic_failures
cargo test -p rocm-core vllm_oom_diagnose_symptom_selects_the_failing_line_or_reports_no_oom
cargo test -p rocm-core every_rendered_line_break_keeps_the_gate_in_step_with_the_scorer
cargo test -p rocm-core the_engine_hint_is_never_quoted_back_as_the_users_own_line
cargo test -p rocm-engine-vllm the_hint_never_quotes_itself_back_on_a_second_read_of_the_shared_log
cargo test -p rocm-core quotable_in_single_quotes_rejects_quote_and_control_bearing_symptoms
cargo test -p rocm-core the_stripper_follows_the_escape_grammar_not_just_the_colour_case
```

The note itself — its conditions, the de-duplication of the hint the pre-launch
low-VRAM warning already printed, and the quoting guard on the command it hands
the user to paste:

```bash
cargo test -p rocm --bin rocm oom_note_
cargo test -p rocm --bin rocm oom_signatures_are_detected_case_insensitively
cargo test -p rocm --bin rocm unrelated_failures_are_not_flagged_as_oom
cargo test -p rocm --bin rocm the_shared_hint_is_de_duplicated_without_losing_the_rest_of_the_oom_note
cargo test -p rocm --bin rocm an_apostrophe_in_the_failing_line_cannot_break_out_of_the_printed_command
cargo test -p rocm --bin rocm control_bytes_from_the_log_never_reach_the_printed_command
```

The gate that decides whether a cause (the memory note or the fatal-error note)
is read from the log at all:

```bash
cargo test -p rocm --bin rocm launch_ended_cause_
```

Three unit tests discriminate the `already_running` clause of that gate, each by
passing a log that *does* carry a cause together with `already_running: true`:
`launch_ended_cause_ignores_an_already_running_services_log` (an OOM signature),
the "a reused service" case of
`the_fatal_note_applies_only_to_a_vllm_launch_that_failed_to_become_ready` (a
fatal engine error) and
`a_wait_on_an_existing_server_that_dies_attributes_nothing_from_its_log` (the
`--wait` path). No E2E scenario can for the reuse summary, because that path
reports no log path at all and the note is withheld on that ground alone.

The cause is read once and everything printed for the launch comes from that one
value. The renderer prints its note in place of the generic "may still be
loading" explanation (`a_launch_that_died_of_a_fatal_error_is_not_called_still_loading`,
`a_launch_that_ran_out_of_memory_is_not_called_still_loading`, and the control
`a_launch_whose_log_names_no_cause_keeps_the_still_loading_explanation`). Its heading
and `status` row come from the same value: a launch with a cause reads
`Deployment summary (failed to start)` and `failed to start`, the same for the memory and the
fatal-error cause, and one without keeps `not ready yet` and `starting`
(`assert_failed_to_start` in [`apps/rocm/src/serve_summary.rs`](../apps/rocm/src/serve_summary.rs) is what those three tests share). A `--wait`
failure appends the cause it is given and reads no log of its own
(`report_ended_launch_appends_the_cause_it_is_given_and_reads_no_log_of_its_own`),
and a wait on a server an earlier invocation launched names none
(`a_wait_on_an_existing_server_that_dies_attributes_nothing_from_its_log`;
`serve-75`, `@id:serve-wait-on-reused-server-names-no-cause`, is its end-to-end check).
`serve-73` (`@id:serve-wait-fatal-startup-error-named`) is the end-to-end check of
the `--wait` message, with a real child that logs a GPU fault and exits, and `serve-74`
(`@id:serve-startup-exit-names-fatal-error`) is the same for a launch without `--wait`
(`settle_ended_launch`), where the failure carries the note and the record is `stopped`.

The fault-injection feature must never reach a shipped binary:

```bash
cargo test -p xtask the_release_workflow_builds_no_feature_gated_binaries
cargo test -p xtask prebuilt_e2e_lanes_enable_test_hooks
```

The E2E scenario lives in
[`tests/e2e-cucumber/features/model_serving.feature`](../tests/e2e-cucumber/features/model_serving.feature).
Run the suite unfiltered and let the harness select:

```bash
cargo xtask e2e
```

To run just this one, go through xtask so it still builds the binary:

```bash
cargo xtask e2e -- -n "serve-41"
```

That works because `cargo xtask e2e` compiles the binary under test itself,
with `--features "rocm/e2e-test-hooks rocm/e2e-oom-fault-injection"`, and is
the only producer of `ROCM_E2E_OOM_FAULT_INJECTION=1`.

The CI dispatch filter does **not** take the same route, and that is precisely
the hazard described below: it runs a **prebuilt** `ROCM_CLI_BINARY`, so a
`name_filter=serve-41` dispatch selects this scenario against a build with the
hook compiled out.

The caveat is about the filter, not about this scenario. Cucumber 0.23 honours
*either* its own CLI filter *or* the harness closure, never both, so `-n` or
`--tags` bypasses the OS, capability and expectation resolution that decides
whether a scenario may run at all (see the comment at
[`tests/e2e-cucumber/tests/e2e.rs`](../tests/e2e-cucumber/tests/e2e.rs), above
`only_lifecycle`). For serve-41 that bypass is a hazard only when the binary is
a **prebuilt** `ROCM_CLI_BINARY`: the hook is compiled out there, the
`@requires-oom-fault-injection` skip no longer applies, and the scenario fails
for the wrong reason instead of being reported as skipped. Do not select it by
name on that route, nor any other `@requires-oom-fault-injection` scenario
(`@id:serve-smoke-failure-summary`, `@id:serve-vllm-extension-load-hint`,
`@id:serve-vllm-fatal-startup-error-named`, `@id:serve-wait-fatal-startup-error-named` and
`@id:serve-startup-exit-names-fatal-error` carry the same tag). Note also that `-n` matches the scenario *name*
(`serve-41 - A launch that runs out of GPU memory ...`), not the `@id:` tag, so
passing an id to it selects nothing and the run fails with
`0 scenarios executed` (see [E2E runs that test nothing fail](#e2e-runs-that-test-nothing-fail)).

- serve-41, `@id:serve-oom-launch-memory-guidance` — a launch that runs out of
  GPU memory blames this launch, names the knobs, and quotes the engine's own
  failing line. It carries `@requires-no-gpu` (the fabricated launch stands in
  for the GPU the mock lane does not have) and `@requires-os:linux`.

### The OOM fault-injection capability

The `@id:serve-oom-launch-memory-guidance` scenario needs a managed launch that really failed on VRAM, which a GPU-less CI
host cannot produce. It is therefore driven by a test-only fault-injection hook:
the `rocm` crate feature `e2e-oom-fault-injection`, armed at run time by
`ROCM_E2E_SIMULATE_OOM_LAUNCH=1`, makes `rocm serve` fabricate the on-disk state
of a managed vLLM launch that spawned, wrote an allocator OOM traceback to the
log it owns, and never became ready. `@id:serve-smoke-failure-summary` arms the same hook with
`ROCM_E2E_SIMULATE_OOM_LAUNCH=ready`, which fabricates a launch that did become
ready, so a mock engine can then fail its smoke test.
`@id:serve-vllm-extension-load-hint` (serve-66) arms it with
`ROCM_E2E_SIMULATE_OOM_LAUNCH=extension-load`, which plants the raw startup log
of a launch killed by a vLLM compiled extension that failed to load and fails
the launch with the vLLM engine's own message for that log. None of rocm-cli's
own wording is planted, so the detected line and the `rocm diagnose --symptom`
command the scenario asserts are computed by `extension_load_failure_hint` in
[`engines/vllm/src/startup_diagnostics.rs`](../engines/vllm/src/startup_diagnostics.rs).
That is the half `@id:diagnose-recognises-a-vllm-extension-load-failure`
(diagnose-80) cannot reach: it drives `rocm diagnose --symptom` directly and
never `rocm serve`. No process is spawned in any of these modes, and
the seam compiles out entirely without the feature, so a build that does not
enable it behaves exactly as the shipped binary does.

`@id:serve-vllm-fatal-startup-error-named` (serve-72) arms the hook with
`ROCM_E2E_SIMULATE_OOM_LAUNCH=gpu-fault`, which plants a startup log whose engine core died
on a GPU fault; the scenario asserts the summary names that line, does not blame memory, does not also say the
server "may still be loading", and reads `failed to start` in its heading and `status` row (serve-41
asserts the same for the memory cause). The other half, that the readiness wait
stops on the line within a poll instead of at the timeout, is
`a_fatal_engine_error_ends_the_readiness_wait_at_once` in
[`engines/vllm/src/process.rs`](../engines/vllm/src/process.rs).
`@id:serve-wait-fatal-startup-error-named` (serve-73) covers what a `--wait` then
prints. It does not use this fabrication: the stand-in engine of
`ROCM_E2E_SIMULATE_STARTUP_EXIT=gpu-fault` (see serve-65 above for the plain one) is a real child whose
log ends in a GPU fault and the engine core giving up, so the death, the settling and the
failure sentence are the production path. `@id:serve-startup-exit-names-fatal-error`
(serve-74) runs the same stand-in under a real terminal without `--wait`, which is the path
`settle_ended_launch` serves: the failure must name the line, not blame memory, and leave the
record `stopped`.
`@id:serve-wait-on-reused-server-names-no-cause` (serve-75) is the `--wait` on a server an
earlier `rocm serve` launched. It needs no hook, so it is not tagged `@requires-oom-fault-injection` and runs on
every no-GPU Linux lane (the mock lane among them): the record it plants has a live `sleep` behind it that ends mid-wait and a log carrying a
GPU fault, and the scenario asserts that the failure keeps the readiness-timeout advice and quotes
neither the fault line nor the fatal-error note. A `--wait` notices the death only when its 45-second readiness
pass ends, so the scenario takes about that long. Drop the `already_running` clause of `launch_ended_cause`
([`apps/rocm/src/serve_summary.rs`](../apps/rocm/src/serve_summary.rs)), or pass `reused: false` from `finish_wait_on_existing_service`, and it goes red.

Only `cargo xtask e2e` enables the hook, by building the binary under test with
`--features "rocm/e2e-test-hooks rocm/e2e-oom-fault-injection"`, and it is the
only producer of the `ROCM_E2E_OOM_FAULT_INJECTION=1` signal the harness reads.
This is the one capability the harness **cannot probe for** — no product command
exposes a compile-time feature — so `@requires-oom-fault-injection` resolves
from that variable alone, and xtask clears it rather than inheriting it when it
was handed a prebuilt binary.

Consequently, every lane that runs a **prebuilt** `ROCM_CLI_BINARY` — the
self-hosted lanes in [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml)
and the [`nightly.yml`](../.github/workflows/nightly.yml) lanes — has the hook
compiled out and resolves every `@requires-oom-fault-injection` scenario to a reported **skip**, not a silent pass. It
gates PRs on the GitHub-hosted mock lane, which lets `cargo xtask e2e` build the
binary itself. The prebuilt lanes' `--features` floor is asserted as a superset
check rather than an exact match for this reason; see the test notes on
`assert_prebuilt_e2e_lanes_enable_test_hooks` in
[`xtask/src/workflow_contract.rs`](../xtask/src/workflow_contract.rs).

Be precise about *which* gate produces the skip, because the hook is not always
the one that decides. On the Windows lifecycle lane in
[`ci.yml`](../.github/workflows/ci.yml) the hook is compiled out too, but
both scenarios are never selected there at all: that lane runs
`E2E_ONLY_LIFECYCLE` and the scenarios carry `@requires-os:linux`. On the GPU lanes it is
`@requires-no-gpu` that excludes it. The missing hook is the deciding gate only
where a Linux, GPU-less lane runs a prebuilt binary.

## Serve Smoke Test Failure

After a fresh launch becomes ready, the `rocm serve` interactive summary sends
one small chat request. When that request cannot complete the summary is headed
`Deployment summary (smoke test failed)`, shows the status as
`started, smoke test failed` instead of `ready`, and a hedged note gives the
reason and names `rocm logs --service <id>`. See
[the README](../README.md#model-serving) for the user-facing contract. The
launch itself stays best-effort: exit code and service record do not change, and
`--no-smoke-test` and an already-running service are unchanged.

What is detected, and what is not:

- Detected (the summary says the smoke test failed): a transport error or timeout,
  an HTTP status other than 200, a parse error, and a chunked or `Content-Length`
  stream cut short, and an engine error sent as a `data:` payload inside a `200`
  stream (vLLM's `{"error": ...}` or `{"object": "error", ...}`), including one
  that follows content tokens. The reason shown is the server's own message.
- Not detected (no failure is reported and the status reads `ready`): a `200`
  answer with no `data:` line at all (HTML, plain JSON, an empty body); a
  close-delimited stream cut after a token; and a complete stream with no
  `content` token, which is deliberately not a failure (a reasoning model can
  spend its whole small budget first, as the readiness probe also allows for).
  The metric rows read `n/a` when no content token arrived first; tokens that
  did arrive in a close-delimited cut are measured.
- Known limitation: the reason shown is whatever the provider call reported, and
  some of its errors are not the engine's, for example the `/v1/models` re-list
  before the request ("no ready managed service"), an unreadable services-directory
  entry, a rejected endpoint URL, and the audit event written after the stream is
  consumed. Each turns into a failed smoke test, which is why the note says the
  smoke test could not complete and only that the server may not be able to serve
  requests.
- Known limitation: the smoke request is routed by model name, not to the launched
  service. The newest ready service serving the model is used, so normally the one
  just launched. If the new service fails the 2 s `/v1/models` listing probe (for
  example the engine was killed just as it became ready) it is filtered out: an
  older ready service with the same model then answers, and the summary shows
  `ready` with that service's metrics and no note, a false pass on a dead launch.
  With no older service the reason shown is rocm's "no ready managed service", not
  the engine's.

Focused unit coverage:

```bash
cargo test -p rocm --bin rocm serve_smoke_test
cargo test -p rocm --bin rocm a_failed_smoke_test_is_not_presented_as_ready_and_says_why
cargo test -p rocm --bin rocm a_passing_or_skipped_smoke_test_adds_no_failure_note
cargo test -p rocm --bin rocm an_already_running_summary_ignores_a_smoke_failure
cargo test -p rocm --bin rocm failure_reason_
cargo test -p rocm --bin rocm the_commands_the_failure_note_names_exist_and_parse
```

The `serve_smoke_test` tests in [providers.rs](../apps/rocm/src/providers.rs)
run the real smoke test against a local mock engine over a socket (an engine that
dies mid-answer or inside a chunk, a 500, 401 and 404, a hostile status line, an
in-band `data:` error, a complete stream with no content, a close-delimited
stream cut after a token). Only
the mid-stream-death test goes on to render the summary from the real outcome; the
others assert on the outcome the smoke test returns.

- `@id:serve-smoke-failure-summary` (serve-60) — a launch that becomes ready
  whose engine fails its first chat request is shown as a failed smoke test, with
  the engine's own reason and the full `rocm logs --service <id>` command, and
  the engine received exactly one chat request. It carries `@requires-no-gpu`,
  `@requires-os:linux` and `@requires-oom-fault-injection`: it uses the same
  test-only hook as `@id:serve-oom-launch-memory-guidance` (see [Serve OOM Guidance](#serve-oom-guidance)) in its
  `ready` mode, a ready record pointing at a mock engine whose chat requests all
  fail with HTTP 500, so it has that scenario's gates: against a prebuilt
  `ROCM_CLI_BINARY` the hook is compiled out and the harness reports it as a skip,
  unless it is selected with `-n` or `--tags`, which bypasses that skip and makes
  it fail for the wrong reason. Some of its steps are not checks of the fix, so say
  plainly what they prove:
  - The exit code 0 is asserted in the `When` step (`wait_for_exit`), not in a
    `Then` step.
  - "the engine received exactly one chat request" passes with the fix reverted
    (the smoke request was already sent); it shows the request was not retried.
  - "the engine's own reason" matches rocm's wording of the status line around the
    engine's HTTP status, so it pins that phrasing as well.
  - "the launch's service record is left as ready" passes with the fix reverted;
    it is the only assertion behind the "ROCm CLI does not stop the server"
    promise in the README and `rocm serve --help`.
  - "no background automation daemon was left behind" is hygiene only: it records
    that no daemon was started but does not discriminate the
    `if !e2e_simulate_oom_launch()` guard in `serve_cmd.rs`, because no watcher is
    enabled in the isolated config and the helper starts only when one is.

```bash
cargo xtask e2e -- -n "serve-60"
```

### Managed-engine crash vs. stop (ROCMAI-541)

A managed engine that dies *after* its early-startup window used to be
indistinguishable from one that is merely slow: `rocm serve --verbose` printed
"server process exited" and exited 0, and on Windows the child's stdout/stderr
were attached to nothing, so the reason never reached the service log at all.
These two scenarios pin both halves of the fix, and they are companions — each
is the other's control, since both land in the same
`AttachOutcome::ServerExited` arm and only the stop marker tells them apart:

- serve-67, `@id:serve-scripted-death-after-startup` — a managed child that dies
  after startup must fail the attach loudly: non-zero exit, the crash named, and
  `failed` on both the service record and the engine state file.
- serve-68, `@id:serve-scripted-external-stop-while-attached` — a `rocm services
  stop` issued from another shell during the same window must stay a clean stop:
  exit 0 and no `failed` stamp. `AttachOutcome::Stop` fires only from the
  attached session's *own* keystroke reader, and piped stdio has none, so an
  external stop lands in the crash arm and would otherwise be reported as one.

Both carry `@requires-no-gpu`, so the GitHub-hosted mock lane is where they get
their live coverage. Neither needs a GPU or a real engine: the scripted-engine
hook (`ROCM_E2E_SCRIPTED_ENGINE`, with `ROCM_E2E_SCRIPTED_ENGINE_DEATH_MS`,
compiled only under the `e2e-test-hooks` feature — see
`run_scripted_e2e_engine_serve_http` in
[engine_ipc.rs](../apps/rocm/src/engine_ipc.rs)) stands in for the whole
Lemonade/vLLM dispatch, so a real `__engine-serve-http` child still spawns and
still clears both platforms' early-startup liveness checks before it dies.
[serve_cmd.rs](../apps/rocm/src/serve_cmd.rs)'s `scripted_engine_death` bypasses
the no-GPU pre-flight and the self-managed-engine install that would otherwise
refuse these on that lane.

To run them on a host that *does* have a GPU, mask it so the harness resolves to
its no-GPU premise — `HIP_VISIBLE_DEVICES="" cargo xtask e2e -- -n "serve-(67|68)"`
— otherwise `@requires-no-gpu` skips them.

## The Reported Backend Device And Support Level

ROCMAI-550 made two surfaces report what this host can actually do instead of a
static ROCm claim. Both are worth knowing about before reading a failure in
them.

**`rocm serve` and `rocm services list` print a `device:` row** — the backend
and GPU the engine says it selected, read back over the engine's own
`Healthcheck` RPC rather than inferred from the launch plan. Every engine
renders it through `rocm_engine_protocol::format_reported_device`, so the shape
is one and the same everywhere: a backend word, then an optional ` gpu <n>`,
then an optional ` (<gpu name>)`.

**The row is optional, and a missing one is not a defect.** An engine answers
`unknown` until it can really say — `engines/lemonade` until its own inference
probe returns, which for a model still loading its weights is minutes rather
than seconds — and the CLI drops `unknown` rather than printing it. `rocm serve`
retries within `engine_ipc::SERVE_DEVICE_PROBE_BUDGET` (~6s, plus one in-flight
probe) and then prints the summary without the row; `rocm services list` shows
it once the engine can answer. So:

- a test may assert that a row, where present, is well-formed and that the two
  surfaces agree — which is what `the services list reports the engine's actual
  backend device` (serve-05, serve-07) does;
- a test may **not** assert that a `ready` serve printed one.

The GPU name is optional in the same way, and deliberately so:
`rocm_core::pinned_gpu_name` reports a name only on a host with exactly one AMD
GPU and no visibility mask, because every name probe here answers for the
host's primary adapter rather than for a HIP ordinal. On a multi-GPU host the
row is the backend and ordinal with no name — correct and unspecific, rather
than specific and wrong. No CI lane has two AMD GPUs, so that branch is covered
by unit tests in [host_gpu.rs](../crates/rocm-core/src/host_gpu.rs) only.

**`rocm examine` prints a `rocm_support` line on every host**, at one of five
levels (`gpu_support_level`): ROCm/HIP-supported, Vulkan-only,
Vulkan-unconfirmed, no-GPU-backend, or unknown. The three middle levels are
decided by probing for a Vulkan driver rather than by the gfx table. Unknown
covers both "nothing detected" and "a target this build's catalog does not
recognise" — conflating the latter with "confirmed to have no ROCm build"
would turn a detection gap into a claim about the hardware. `examine-60` holds
the line against the `detected_gfx_target` and `compatible_therock_family` the
same report prints, so every lane checks the level its own hardware implies:

```bash
cargo xtask e2e -- -n '(examine-60)'
```

Not every surface pays for that probe. `rocm engines` and the MCP `engines`
tool resolve their level through `host_gpu_support_level`, which passes
`VulkanStatus::Unknown` on purpose so a listing never spawns `vulkaninfo`, and
`install sdk --family <gfx>` asks about a target the user named rather than
about this host. Those three still answer from the gfx table alone; `rocm
examine`, which already gathers the probe, is the surface that can tell a host
with a Vulkan driver from one without.

## Two Dashboards Share One Telemetry Daemon

Every live `rocm dash` of a user points at one unix socket, and the telemetry
daemon behind it runs inside a dashboard process. Which dashboard serves it,
and what a daemon may do to a path it finds occupied, is covered at two levels.

The daemon's socket claim, in the `mod tests` of
[server.rs](../crates/rocm-dash-daemon/src/server.rs), one test per state the
path can be in: a live owner (`a_second_daemon_refuses_a_live_socket_instead_of_replacing_it`),
a live daemon from a build without the lock (`an_answering_socket_without_a_lock_holder_is_left_in_place`),
a lock holder whose socket does not answer (`a_lock_holder_keeps_the_path_even_when_its_socket_looks_stale`),
a stale socket from a dead daemon (`a_stale_socket_from_a_dead_daemon_is_replaced`),
the socket-directory policy for every owner and mode (`the_socket_directory_policy`,
a pure function), a socket directory another user owns, refused before anything
is created in it and never chmodded
(`a_socket_directory_another_user_owns_is_refused_before_anything_is_touched`,
`another_users_writable_socket_directory_is_refused_not_chmodded`,
`a_symlink_to_another_users_socket_directory_is_refused`) -- these inject a fake
uid for the daemon through `ServeSeams::our_uid`, since a test cannot make a
directory another user really owns; real cross-uid ownership is not exercised --
a missing socket directory created private (every directory the recursive
create makes on the way included, with no chmod logged), and one of ours that group or
others have any access to (a `0o755` one included) tightened, before the claim,
with no chmod on a second check
(`creates_missing_parent_at_0700`,
`only_a_socket_directory_others_can_reach_is_tightened`,
`tightens_owned_preexisting_parent`,
`serving_creates_a_missing_socket_directory_privately`,
`serving_restricts_a_socket_directory_it_owns`,
`a_loose_socket_directory_of_ours_is_made_private_before_the_claim`,
`a_loose_socket_directory_is_tightened_before_the_claim_runs`), a socket
directory just created judged like an existing one
(`a_socket_directory_just_created_is_judged_like_an_existing_one`), a sticky
directory never chmodded (`a_sticky_socket_directory_is_served_as_it_is`,
`preexisting_root_sticky_parent_is_used_as_it_is`) and reported as shared
(`a_sticky_socket_directory_is_reported_as_shared`), with the warning printed
once, by the daemon that claims the path
(`the_shared_directory_warning_comes_once_from_the_daemon_that_claims_the_path`), a socket
directory that cannot be inspected or is not a directory
(`a_socket_directory_that_cannot_be_inspected_is_reported`,
`a_socket_directory_that_is_not_a_directory_is_refused`), one reached through
a symlink, judged by its target (`a_symlinked_socket_directory_is_judged_by_its_target`),
a symlink planted at the lock path (`a_symlink_at_the_lock_path_is_not_followed`),
a path that is not a socket (`a_path_that_is_not_a_socket_is_never_removed`),
a socket someone else put at the path (`dropping_a_claim_removes_only_its_own_socket`),
a bind lost to a daemon without the lock (`a_bind_lost_to_a_listener_without_the_lock_is_reported_in_use`),
what a bind that finds the path taken reports for a socket, a file or a path
that vanished since (`a_bind_that_finds_the_path_taken_reports_what_is_there_now`),
a failed chmod of the bound socket, which still leaves the socket to be removed
(`a_claim_whose_chmod_fails_still_removes_its_socket`),
a busy or slow listener (`a_busy_or_slow_listener_counts_as_answering_not_stale`),
a socket the probe cannot reach, reported rather than replaced
(`a_socket_the_probe_cannot_reach_is_reported_not_replaced`; run as root, it
prints a skip line and counts as passed),
the helper that gives a bare socket file name no directory to check
(`a_bare_socket_name_has_no_directory_to_check`; it calls the helper only,
since serving a bare name would change the process-wide current directory
under parallel tests),
a probe that stays for the greeting (`the_probe_waits_for_the_greeting_before_hanging_up`)
and reads at most a bounded amount of it (`the_probe_reads_a_bounded_greeting_from_a_listener_that_never_ends_a_line`),
the blocking probe a process uses on its way out, with the same verdicts
(`the_blocking_probe_tells_an_answering_socket_from_a_stale_one`),
a serving daemon whose socket is replaced (`a_daemon_whose_socket_is_replaced_gives_up_the_path`)
or briefly cannot be checked (`a_daemon_keeps_serving_while_its_path_briefly_cannot_be_checked`)
or stays unreadable (`a_daemon_gives_its_path_up_when_it_stays_unreadable`; run as root,
both print a skip line and count as passed),
a file appearing before the bind (`a_file_that_appears_before_the_bind_is_refused_as_not_a_socket`),
a stopped daemon's clients and runner (`a_stopped_daemon_closes_its_clients_connections`,
`a_stopped_daemon_closes_its_clients_even_while_its_channel_lives`,
`a_stopped_daemons_runner_stops_with_it`), a runner that stops
(`a_daemon_stops_when_its_runner_does`), finished clients being released
(`finished_client_tasks_are_released`), how many unreadable path checks give
the path up (`only_five_unreadable_path_checks_in_a_row_give_the_path_up`)
and several daemons racing (`exactly_one_of_several_concurrent_daemons_binds`).
The dashboard's keeper, in [dash_daemon.rs](../apps/rocm/src/dash_daemon.rs):
a surviving dashboard takes over when the owner leaves, closing one that never
owned the daemon leaves it alone, a daemon refused its path is retried and
reported after the dashboard closes (naming the log only when the warning
reached it), a keeper that panicked is reported (`a_keeper_that_panicked_is_reported`),
with its message (`a_keeper_panic_is_reported_with_its_message`), as having
stopped when it had served (`a_keeper_that_panicked_after_serving_is_reported_as_stopped`),
ahead of a failure recorded before it (`a_keeper_panic_is_reported_over_a_recorded_failure`,
`a_keeper_panic_after_unlogged_failures_is_not_reported_as_logged`) and even when
another daemon serves by the time the dashboard closes
(`a_keeper_panic_is_reported_even_when_another_daemon_serves`),
a daemon that recovered or found another daemon serving is not reported
(`a_failure_ends_when_another_daemon_serves_the_socket`), or finds another
daemon serving when the dashboard closes
(`a_failure_is_not_reported_once_another_daemon_serves_the_socket`), a failed
daemon does not hold the dashboard up (`a_failed_daemon_does_not_hold_up_the_dashboard`),
a daemon that serves ends the dashboard's wait as soon as it answers, with
nothing to report (`the_dashboard_waits_only_until_its_daemon_answers`),
the wait before the dashboard draws, on tokio's paused clock, ending once the
socket answers (`the_ready_wait_ends_once_the_socket_answers`), at once when the
daemon has failed (`the_ready_wait_ends_at_once_when_the_daemon_has_failed`) and
after its limit otherwise (`the_ready_wait_gives_up_after_its_limit`), the retry waits
(`a_failing_daemon_backs_off_and_finding_an_owner_resets_it`), a removed socket
served again without a failure (`a_removed_socket_is_served_again_without_a_failure`),
the report's count (`the_report_counts_failed_attempts_from_two`), a keeper
panic logged once, by the keeper's own task, without waiting for `stop_keeper`
(`a_keeper_panic_is_logged_once_without_waiting_for_stop_keeper`), the report
on a forced exit -- the recorded failure's, and none when nothing is recorded
or a daemon answers by then
(`the_forced_exit_report_is_the_recorded_failures_unless_a_daemon_answers`) --
and a non-unix target starts no keeper. The keeper's timing is checked with the
daemon scripted, on tokio's paused clock: failed runs spaced by the growing
backoff (`failed_runs_are_spaced_by_the_growing_backoff`), a daemon that keeps
stopping soon after it starts serving backed off rather than restarted every
second (`a_daemon_that_keeps_stopping_soon_after_serving_backs_off`), the
backoff starting over after a run that served long enough
(`a_run_that_served_long_enough_starts_the_backoff_over`), a daemon that served
and then stopped reported as having stopped
(`a_daemon_that_served_and_then_stopped_is_reported_as_stopped`), a
replaced socket claimed again one poll later
(`a_replaced_socket_is_claimed_again_after_one_poll_without_a_failure`), and a
socket in use tried again 250 ms later when another daemon holds its lock and
5 s later when something without the lock answers there
(`a_socket_in_use_is_tried_again_after_its_holders_poll`). All of
these are unix only. The dashboard's own side of a reconnect, holding each
benchmark row once, is `benchmark_rows_are_held_once_across_a_reconnect` in
[app/mod.rs](../crates/rocm-dash-tui/src/app/mod.rs), which calls
`on_connected` directly; `dash-58` below covers the event loop's call to it.

End to end, in [dash.feature](../tests/e2e-cucumber/features/dash.feature),
`dash-56` opens two dashboards in one pseudo-terminal environment, quits the
first and requires the second to connect again -- the client log records
one more connection than it held when the first was quit -- and then to show
the connected header; `dash-58` does the same with two benchmark results
recorded in the benchmark CSV the daemon reads, and requires the second
dashboard to list exactly those two rows, each once, both before and after the
hand-off; and
`dash-57` puts a regular file where the socket goes and requires the dashboard
to say, after it closes, that it could not use that file and where the
warning was logged (and the log to hold it), and to leave the file in place;
`dash-59` makes the socket's directory unreadable under a serving daemon,
waits until the daemon gives the socket up, requires the dashboard to show it
is disconnected and, after it closes, to report that its telemetry daemon
stopped serving (naming the socket), not that it could not start; `dash-60`
sets up as `dash-57` does but ends the dashboard with a typed Ctrl-C, and
requires exit code 130, the same report and log line, and the file left in
place, so it fails if the forced-exit path stops running the pre-exit hook;
`dash-61` and `dash-62` do the same with a SIGTERM (exit code 143) and an
externally delivered SIGINT (130), which end the process from the signal
watcher instead, so they fail if that path stops running the hook
(`set_pre_exit_hook` in
[app/terminal.rs](../crates/rocm-dash-tui/src/app/terminal.rs), whose
`a_pre_exit_hook_runs_once_and_not_after_it_is_cleared` covers it running
once and never after its guard is dropped). `dash-56` to `dash-58` and
`dash-60` to `dash-62` carry only `@requires-os:linux`, so they run on every
Linux lane, GPU or not, and are skipped on Windows; `dash-59` also carries
`@requires-dir-permissions`, since a directory permission does not bind root,
and is skipped where the suite runs as root. Each simulates a GPU-less host
itself (as `dash-37` does), so the runner's GPU does not change the outcome:

```bash
cargo xtask e2e -- -n "dash-(5[6-9]|6[0-2])"
```

## Dashboard Letter Shortcuts With Caps Lock

With Caps Lock on, a terminal sends the uppercase letter (on Unix the same
event as Shift), so the dashboard folds a letter shortcut's case before
matching it, with `shortcut_key` in
[widgets.rs](../crates/rocm-dash-tui/src/ui/widgets.rs) (ROCMAI-1288). Text
entry never goes through it, Ctrl+C cancels only as lowercase (Ctrl+Shift+C
is the terminal's copy), and `G` keeps its own binding, so `g` with Caps Lock
on jumps to the last row. The dashboard and its modals
([actions.rs](../crates/rocm-dash-tui/src/app/actions.rs)), the launcher and
each manager under `crates/rocm-dash-tui/src/ui/` have a
`caps_lock_letters_trigger_the_same_*` unit test; the job console's case is in
`console_key_outcomes` ([job_console.rs](../crates/rocm-dash-tui/src/ui/job_console.rs)),
the focused-host close guard's in `focused_close_keys_swallowed_while_job_runs`
([focus.rs](../crates/rocm-dash-tui/src/app/focus.rs)), and
`uppercase_g_keeps_its_own_binding` covers `G`. End to end, `dash-66` in
[dash.feature](../tests/e2e-cucumber/features/dash.feature) opens the services
manager with `S` and quits with `Q`, sent once, so it fails on a timeout if
either is ignored. It carries only `@requires-os:linux`:

```bash
cargo xtask e2e -- -n "dash-66"
```

## Diagnose: vLLM GPU Memory Fault

`fix-24-vllm-gpu-memory-fault` recognises the fault reported for the KV-cache
fill on a unified-memory GPU under WSL2 (ROCm/rocm-cli issue 1132). It is
keyword-only, so the scenarios drive `rocm diagnose --symptom` directly and need
no GPU. `@id:diagnose-recognises-a-vllm-gpu-memory-fault` (diagnose-95) pastes
the fault with vLLM's identity on neighbouring lines and asserts the entry clears
the report's own threshold and that `rocm fix` prints its plan.
`@id:diagnose-does-not-blame-vllm-for-another-programs-gpu-fault` (diagnose-96)
pastes the same HSA error with no sign of vLLM and asserts it is not attributed
to vLLM. `@id:diagnose-named-engine-claims-a-bare-gpu-memory-fault` (diagnose-97)
pastes that same text and names vLLM with `--engine`, and asserts it is then
recognised. Run them with
`cargo xtask e2e -- -n 'diagnose-(95|96|97)'`. The by-hand check is
[manual-testing.md](manual-testing.md#6c-bis-a-gpu-memory-fault-during-the-kv-cache-fill).

## The Serve Wizard Offers Only What This Host Can Serve

The dash serve wizard used to list every catalogued model and every engine on
every host, so on native Windows it offered the vLLM-only recipes and the
vLLM/AIM engines that `rocm serve` then refused — after the approval gate
(ROCMAI-1546). The bin now decides, in `model_recipe_summaries_on` and
`unavailable_engines_on` ([dash.rs](../apps/rocm/src/dash.rs)), which recipes
and engines this host cannot serve, and hands the TUI plain `(engine, reason)`
strings — `crates/rocm-dash-tui` may not depend on `rocm-core`.

The decision is **not** read off a recipe's `preferred_engines`. It asks
`select_serve_engine_on` ([serve_engine_select.rs](../apps/rocm/src/serve_engine_select.rs)) which
engine `rocm serve` would actually resolve, then puts that through
`engine_ruled_out_by_platform_on` ([model_fit.rs](../apps/rocm/src/model_fit.rs)).
The distinction is the whole bug: of 49 built-in recipes, 8 resolve to vLLM and
are refused on native Windows, while 36 list `aim` then `vllm`, fall past both
there and serve on Lemonade. Reading the list would condemn all 44.

Both of those `_on` functions are new host-injectable variants of existing
helpers. `runtime_is_windows()` is a `const fn` over the compile target, so a
`#[cfg(windows)]` test never runs in this repo's Linux CI — the ROCMAI-438
problem. Taking `windows: bool` as a parameter is what makes both branches
assertable anywhere: `native_windows_marks_the_vllm_only_recipes_and_no_others`
names all 8 expected recipes *and* asserts the other 41 are unmarked, so
over-marking fails as loudly as under-marking.

End to end, `dash-68` and `dash-69` in
[dash.feature](../tests/e2e-cucumber/features/dash.feature) cover this on
Linux. `dash-68` fails if the gate ever fires on a host where every engine has
an adapter, which is the failure mode a Windows-only check could not see.
`dash-69` pins the key sequence the Engine field's gate depends on — cycling
right twice lands on vLLM, five Downs reach Launch — by requiring that it
*stage* a launch here, so an off-by-one in either walk shows up rather than
being mistaken for a refusal on a host that gates vLLM.

**There is no end-to-end coverage of the marking itself, because no lane can
run it.** It is only visible on a host missing an adapter, which means the
Windows lane, and `rocm dash` does not start there: the dashboard spawns, the
Observe tab never appears, and the suite then hangs until the job is killed —
`@requires-os:windows` scenarios for this were written, run once in #1239, and
removed for that reason. The dash TUI has never run on that lane; every other
scenario in `dash.feature` is `@requires-os:linux`. ROCMAI-949 tracks the dash
exiting silently on Windows, and is what has to land before these can be added
back.

So the Windows behaviour rests on the unit tests above, which take the host as
a parameter and were each mutation-checked, rather than on a scenario:

```bash
cargo xtask e2e -- -n "dash-6[89]"
```

## Values The Dashboard Copies From The CLI

`crates/rocm-dash-tui` may not depend on `rocm-core`, so it spells some values
itself. The `rocm` binary depends on both sides, so its tests can hold a copy to
its original. A test that also asserts the literal value fails when a copy
and its original are changed together, which an equality alone cannot see;
changing the literal there is then a deliberate edit. The table names the tests
for these values.

| Test | What it pins |
| --- | --- |
| `dash_serve_endpoint_carries_the_cli_default_port` ([serve_port.rs](../apps/rocm/src/serve_port.rs)) | `ROCM_SERVE_ENDPOINT` in [llm.rs](../crates/rocm-dash-tui/src/llm.rs) against `DEFAULT_LOCAL_PORT`, and the literal |
| `dash_serve_wizard_defaults_are_the_cli_defaults` ([serve_port.rs](../apps/rocm/src/serve_port.rs)) | the serve wizard's default host and custom port against `DEFAULT_LOCAL_HOST` and `DEFAULT_LOCAL_PORT`, and the literals |
| `dash_engine_list_is_automatic_then_the_clis_supported_engines` ([cli.rs](../apps/rocm/src/cli.rs)) | the wizard's engine list against `SUPPORTED_ENGINES` in the CLI, and the literals |
| `dash_adopt_python_is_the_path_rocm_core_lays_out` ([runtime_adopt.rs](../apps/rocm/src/runtime_adopt.rs)) | the interpreter path `adopt_args` builds against `runtime_python_executable_in_env`, and the literal, for the host the test runs on |
| `cli_tool_catalogue_is_the_dash_read_set_minus_doctor` ([tool_schema.rs](../apps/rocm/src/providers/tool_schema.rs)) | the subset and no-overlap relation between the two tool-name lists, and the literal names; the test's comment says why it is not an equality |

```bash
cargo test -p rocm --bin rocm dash_serve_
cargo test -p rocm --bin rocm dash_engine_list
cargo test -p rocm --bin rocm dash_adopt_python
cargo test -p rocm --bin rocm cli_tool_catalogue
```

## The Interactive Chat Notes A Dropped `--provider`

An interactive `rocm chat` (a terminal, no `--prompt`) opens the dashboard
chat, which chooses its own provider, so a `--provider` given with it is not
applied. `chat_route` in [chat_cmd.rs](../apps/rocm/src/chat_cmd.rs) decides the
route and `write_route_note` prints the one line on standard error.
`chat_route_notes_the_provider_flag_only_where_the_dashboard_drops_it` asserts the
note together with the route, `write_route_note_emits_the_dashboard_note_and_nothing_else`
the exact line written, and
`command_chat_wires_chat_route_and_its_note_from_the_real_invocation` that the
handler routes on the real terminal, prompt and provider and prints through
that helper.

End to end, `chat-32`
([chat.feature](../tests/e2e-cucumber/features/chat.feature), Linux, no GPU)
opens `rocm chat --provider anthropic` with the offline assistant under a
pseudo-terminal, quits the chat, and requires the note on the terminal. The
note is written before the chat switches to its own full-screen buffer, so the
driver, which reads the visible screen, sees it once the chat has closed.
[manual-testing.md](manual-testing.md#24-interactive-chat-with-a---provider-flag)
repeats it by hand.

```bash
cargo xtask e2e -- -n 'chat-32 '
cargo test -p rocm --bin rocm chat_cmd
```

## Diagnose Engine Provenance

`rocm diagnose --engine vllm` (ROCMAI-955) says which engine a symptom came
from, whether it was passed with `--symptom` or read with `--symptom-file`, so
a vLLM error that does not itself name vLLM is matched as vLLM's without anyone
writing `vllm: ` into the user's text. The vLLM out-of-memory
entry (`fix-16-vllm-oom`) only scores lines that name vLLM; with the engine
named, every non-blank line of the symptom counts as vLLM's, as if `vllm` were
written on each of them (a blank line is dropped, where a prefix would keep it;
it scores nothing either way). `fix-24-vllm-gpu-memory-fault` reads it too: naming
vLLM stands in for the vLLM text that entry otherwise requires, so a bare GPU
memory fault is recognised (diagnose-97). No other entry reads the engine. The JSON
diagnosis records the engine and the symptom, verbatim once decoded, under
`provenance`; without `--engine` the field is absent. The output is otherwise
unchanged, except that non-ASCII text in `--json` is now written as `\uXXXX`
escapes on every run, host-derived evidence included (see below); the skill
eval replays (`cargo xtask eval-fixtures --check`) are ASCII and stay as they
are.
`--engine` requires a symptom from either flag (a clap group over the two), and
`--engine` alone is a usage error. With `--symptom-file` the recorded symptom
is the text as read, with the one trailing line break that flag removes.

`--engine` is accepted with `--report` and `--distro`, as plain `--symptom` is.
`--distro` prints the diagnosis on the user's own screen, `provenance`
included. The `--report` document, the one printed for mailing, is built from
the examination, the entry the diagnosis established and whether a fix was
offered, and from nothing the user typed, so neither the paste nor
`provenance` reaches it or the mail link `--send` offers.

`rocm diagnose --json` is ASCII on the wire (ROCMAI-543): the paste in
`provenance.symptom`, and any host path an evidence line quotes, can hold
non-ASCII text, so `render_report_json` in
[report.rs](../crates/rocm-core/src/diagnose/report.rs) writes every non-ASCII
character as a `\uXXXX` escape (a surrogate pair beyond the Basic Multilingual
Plane). A JSON parser reads back the identical string. The ROCMAI-543 corpus
test runs `diagnose_with_engine` with an accented path, a box-drawing
character and an emoji, and fails if the escaping is dropped.

The text report (not `--json`) opens with a line naming the engine. Where an
entry on the examined platform reads it, the line says the entries that read
it took the symptom as that engine's without looking for the engine in it
(`fix-16-vllm-oom` counts every non-blank line as vLLM's, and
`fix-24-vllm-gpu-memory-fault` drops its requirement that the text name vLLM);
that is how it was read, not a claim that anything matched, so an unrelated or
empty paste gets the same line and no vLLM cause. Where no entry on the examined
platform reads that engine, the line says the flag changed nothing; that is
native Windows today, and a platform the catalog does not cover. The answer comes from `reads_engine_here` in
[catalog.rs](../crates/rocm-core/src/diagnose/catalog.rs), which reads the same
`CHECKERS` table and platform family the checks run from, so the line follows
the catalog rather than a list of operating systems. The answer is not
serialized, so it adds nothing to the JSON report.

Unit coverage — the match equals the prefixed form on Linux and WSL2, a
multi-line paste is anchored on every non-blank line, nothing else changes
(native Windows included), the diagnosis keeps the symptom byte for byte, the
shared report and its mail link carry none of it, the text line agrees with
what the flag did on Linux, WSL2, native Windows and an uncovered platform, and
the flag takes only `vllm`:

```bash
cargo test -p rocm-core naming_vllm_
cargo test -p rocm-core the_report_records_the_named_engine_and_the_symptom_verbatim
cargo test -p rocm-core the_text_report_says_which_engine_was_named_and_whether_it_counted
cargo test -p rocm-core a_non_ascii_paste_round_trips_through_the_json_exactly
cargo test -p rocm-core every_message_the_diagnose_catalog_can_emit_is_ascii
cargo test -p rocm-core every_engine_name_is_its_serialized_name
cargo test -p rocm --bin rocm a_failing_render_json_hook_is_an_error_and_writes_nothing
cargo test -p rocm --bin rocm diagnose_json_is_the_ascii_rendering_of_the_report
cargo test -p rocm --bin rocm a_shared_report_never_carries_the_pasted_symptom_or_its_provenance
cargo test -p rocm --bin rocm diagnose_engine_takes_the_engines_the_catalog_tells_apart
```

Scenarios in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature):
`diagnose-71` (`@requires-os:linux`, as `diagnose-36`, because the vLLM entry is
not in the native Windows catalog) diagnoses an unprefixed two-line vLLM OOM
with the engine named and checks the match and the verbatim symptom;
`diagnose-72` checks the recorded engine and symptom on every lane;
`diagnose-73` checks that an engine `rocm serve` knows but the catalog does not
tell apart (`lemonade`) is a usage error that diagnoses nothing;
`diagnose-74` (`@requires-os:linux`) simulates a Linux machine whose only GPU
is on the compatibility matrix, as `diagnose-58` does, so a real report is
prepared on every Linux lane, WSL2 and GPU-less ones included; it asks for that
`--report` with the engine named and a paste naming a user, host and token, and
checks that a report was printed and that none of them, and no `provenance`,
appears in it or in the mail link, and that nothing was sent (native Windows
cannot be simulated this way; the payload unit test above covers it there);
`diagnose-75` pipes the paste in with `--symptom-file -` and a final line
break, names vLLM, and checks the recorded engine and that the recorded
symptom is the paste without that line break; `diagnose-76`
(`@requires-os:linux`, so Linux and WSL2) asks for the text report with the
engine named and checks that it opens by saying the symptom was read as vLLM's
and that the vLLM cause is there, and was not there without the flag;
`diagnose-77` (`@requires-os:windows`) checks that the line says no entry for
vLLM exists on this OS and that the rest of the report is the one without the
flag; and `diagnose-78`, on every lane, saves a paste with an accented path, a
box-drawing character and an emoji to a file, diagnoses it with
`--symptom-file` and `--engine vllm --json`, and checks that every byte printed
is ASCII and that the decoded symptom is the paste byte for byte; and
`diagnose-79` (`@requires-os:linux`) names vLLM for a plain Python traceback
and checks that the text report still says the symptom was read as vLLM's and
reports no vLLM cause: the line says how the symptom was read, never that it
matched. (`diagnose-59` to `diagnose-70` belong to other changes; see their own
sections.)

```bash
cargo xtask e2e -- -n 'diagnose-(7[1-689]) '
```

A name filter bypasses the suite's host filter, so on native Windows select
`diagnose-72`, `diagnose-73`, `diagnose-75`, `diagnose-77` and `diagnose-78`
instead (Linux and WSL2 run `diagnose-71` to `diagnose-76`, `diagnose-78` and
`diagnose-79`):

```bash
cargo xtask e2e -- -n 'diagnose-(7[23578]) '
```

## Windows Tool Notes

The TheRock SDK wheel install path should not require users to install global
Python or curl. rocm-cli uses Rust-native HTTP downloads and can bootstrap a
managed Python under its data directory when no usable Python is available.

TheRock's Windows source-build guide documents `winget` and manual installs for
MSVC, Git, CMake, Ninja, Python, Strawberry Perl, DVC, and related tools. The
SDK install test reports these when `--check-windows-tools` is set, but normal
SDK wheel setup should avoid global source-build tools.

Reference: [TheRock Windows install tools](https://github.com/ROCm/TheRock/blob/main/docs/development/windows_support.md#install-tools)

## WSL Preflight

Read-only WSL/ROCDXG preflight:

```bash
rocm diagnose --json
```

The WSL catalog covers `/dev/dxg`, the DXCore handoff, ROCDXG and its linker
entry, the distro release floor, the Windows host driver, and WSL 1. A clean run
reports no findings; anything it does report carries a `fix-wsl-*` id and a plan.

From the Windows host, to inspect a distro without installing anything in it:

```powershell
rocm diagnose --distro          # the only distro installed
rocm diagnose --distro Ubuntu   # a named one
```

Both forms run the same catalog. The host-side one collects its facts over
`wsl.exe` with a POSIX shell, so the target distro needs neither `rocm-cli` nor
Python.

ROCDXG install inside WSL:

```bash
rocm install driver            # review the plan
rocm install driver --yes      # run it
rocm examine                   # expect driver_status: wsl_rocdxg_ready
rocm diagnose
```

The last two are the plan's own `post_install_checks`, so running them is what
confirms the install took rather than merely that the commands exited zero.

The `.deb` is verified against a digest pinned per ROCDXG release, so the
default path needs nothing set. To exercise a release rocm-cli has no digest
for, supply one — or opt out explicitly, which is the only way to reach an
unverified install:

```bash
ROCM_CLI_ROCDXG_VERSION=<version> \
ROCM_CLI_ROCDXG_SHA256=<64-hex-sha256> rocm install driver --yes

ROCM_CLI_ROCDXG_VERSION=<version> \
ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED=1 rocm install driver --yes
```

The install is covered by unit tests over the generated plan (`cargo test -p
rocm --bin rocm wsl_rocdxg`). Running it end to end needs a WSL2 host with
`/dev/dxg` and dxcore present, since the plan refuses before installing
otherwise.

## Bare-metal driver install

On Linux bare metal, `rocm install driver` defaults to the floating `latest`
amdgpu release; `ROCM_CLI_AMDGPU_DRIVER_VERSION` overrides it (replacing the
retired `ROCM_CLI_AMDGPU_VERSION`/`ROCM_CLI_AMDGPU_PACKAGE_RELEASE` pair, which the plan refuses while either is still set). An
override that isn't a plain version token is refused rather than silently
falling back, since it is interpolated into privileged shell commands:

```bash
cargo test -p rocm --bin rocm -- driver_install driver_plan
```

`driver-install-06` in
[driver_install.feature](../tests/e2e-cucumber/features/driver_install.feature)
asserts the plan a real bare-metal Linux host actually produces: the apt
repo file and signing key with the host's own suite (`noble` on 24.04,
`resolute` on 26.04), and the previous-driver warning. The warning command is
also run against a stubbed `dpkg-query` by
`previous_driver_warning_fires_only_when_amdgpu_dkms_is_installed` in
[driver_plan.rs](../apps/rocm/src/driver_plan.rs).

## /etc/os-release

Every Rust reader of `/etc/os-release` parses it with
[`os_release.rs`](../crates/rocm-core/src/os_release.rs), which returns the
value `sh` would assign or nothing: the driver plan
([`driver_plan.rs`](../apps/rocm/src/driver_plan.rs)), the OpenMPI,
libatomic and libnuma install plans `rocm` runs before serving and the hints
naming them ([`openmpi.rs`](../crates/rocm-core/src/openmpi.rs), with the
os-release seam they share in
[`package_plan.rs`](../crates/rocm-core/src/package_plan.rs)), `rocm
examine`'s distro fields ([`host_env.rs`](../crates/rocm-core/src/examine/host_env.rs)),
and the distro name it prints
([`os_facts.rs`](../crates/rocm-core/src/host_gpu/os_facts.rs)). The one exception is
`rocm diagnose --distro` run from Windows, which has the WSL distribution's own
`sh` source the file and reports what it assigned.

Every one of those readers except the WSL remote probe above goes through
[`hardware_root::read_os_release`](../crates/rocm-core/src/hardware_root.rs),
which reads `/etc/os-release` and, if that file does not exist, falls back to
`/usr/lib/os-release` per `os-release(5)` — a file present but unreadable (the
line-reporting cases below, and the file-level case further down) does not
fall back, since a stale fallback could describe the wrong host entirely.
The two reads it covers: a probe routed through a simulated test root
(`rocm examine`'s distro fields and distro name) resolves both candidates
through `host_path`; a package-manager plan (the driver install, and the
OpenMPI/libatomic/libnuma installs and hints) always resolves both against the
real machine, for the same reason it never follows a simulated root at all.
Each production call site is a one-line delegation to this shared reader, so
it names the candidate it actually read — `/etc/os-release` or
`/usr/lib/os-release` — rather than always the former, in every message below.

A line that is not a plain assignment makes the whole file unreadable, and
each reader names that file and line instead of reporting an unknown distro.
Where the message asks for a fix, it also says what to change on the line: LF
line endings, single quotes around the value, or a `NAME=value` line in place
of anything else.

- `rocm install driver`: policy `unreadable_os_release`, no commands, and a
  reason naming the file and line.
- The OpenMPI, libatomic and libnuma installs: no commands, and the file and
  line ahead of the manual-install advice in the plan's reason.
- The hints naming those installs in vLLM's warnings and errors: the file and
  line after the manual-install advice, and no offer of `rocm engines install
  vllm --yes`, which would plan nothing. That command is offered only when its
  plan has commands, so it is not offered for an unknown distribution either.
- `rocm examine`: `distro: Linux (/etc/os-release line N is not a plain
  assignment: "…")`; with `--json`, also an empty `distro_id` and
  `distro_version`, the same file and line in `probe_failures`, and `status:
  degraded` on an otherwise healthy GPU host.

A CRLF file is unreadable too: `sh` would assign `ubuntu\r`.

A candidate that exists but cannot be read at all (permission denied, a
directory in its place) is reported distinctly from both of the above: not as
an unknown distribution (which would send the user looking for a support
matrix for what is a filesystem problem) and not folded into "absent, so fall
back to the other candidate" (which could silently plan from a stale file that
may not describe this host). This is `hardware_root::OsRelease`, the fallback
reader's return type: `Found { path, text }` for a successful read (naming
whichever candidate it was), `Absent` when neither candidate exists (not a
failure; a missing file declares nothing), or `Unreadable { path, error }`
when a candidate exists but could not be read. Every production call site
above matches on all three: `rocm install driver` via
`build_driver_install_plan_read`, the OpenMPI/libatomic/libnuma installs and
hints via `plan_for_os_release_read`/`install_hint_for_read`, and `rocm
examine`'s distro fields and distro name via `record_distro` and
`distro_name_from_os_release`, which both take the whole `OsRelease` directly.
The three `_read`-suffixed functions are the one seam the real call site
hands its result to, and each delegates to the matching `_at` function with
the path it actually read. The unit tests below call the `_read` functions
directly too, constructing an `OsRelease` from fixture text instead of going
through a bare-text sibling — `crate::hardware_root::OsRelease::found` in
[openmpi.rs](../crates/rocm-core/src/openmpi.rs)'s tests, and the equivalent
`os_release_found` test helper in
[driver_plan.rs](../apps/rocm/src/driver_plan.rs)'s (the former is
`#[cfg(test)] pub(crate)` inside `rocm-core` and so not visible from
`apps/rocm`'s own tests).

```bash
cargo test -p rocm-core --lib os_release
cargo test -p rocm-core --lib -- pretty_name_reads_as_sh_reads_it an_unreadable_os_release
cargo test -p rocm-core --lib openmpi::tests
cargo test -p rocm-core --lib package_plan::tests
cargo test -p rocm --bin rocm os_release
cargo test -p rocm --bin rocm -- a_fallback_read_plans an_unreadable_file_plans_nothing_and_names_itself
cargo test -p rocm-core --lib hardware_root::tests::read_os_release
cargo test -p rocm-core --lib -- a_fallback_read_plans an_unreadable_file_is_reported_as_itself distro_name_names_an_unreadable_file an_unreadable_file_names_itself
cargo test -p rocm-core --lib --features e2e-test-hooks -- os_release_reads_follow_the_simulated_host_root os_release_reads_fall_back_to_usr_lib_when_etc_is_absent try_os_release_does_not_source_the_fallback_when_the_primary_is_not_sourceable
```

The parser tests that compare against `/bin/sh` itself are Linux-only. The
`hardware_root::tests::read_os_release*` tests check the fallback itself
(primary found, primary absent, neither found, and each candidate existing but
erroring for a reason other than absence) against an injected temp directory
rather than the real host. The `a_fallback_read_plans*`/
`an_unreadable_file*`/`distro_name_names_an_unreadable_file` tests in
`rocm-core` and `rocm` construct an `OsRelease` directly — bypassing the real
read entirely, since the production functions that do it
(`hardware_root::real_os_release`, which every caller goes through)
reads the real machine
unconditionally and cannot honour a simulated root — to pin that a
fallback-sourced read plans and hints identically to a primary-sourced one
with the same text, and that a file which exists but cannot be read is named
as itself rather than silently treated as an unknown distribution. The two
`--features e2e-test-hooks` os-release tests plant a file under the simulated
host root and check that both `rocm examine` reads answer from it through the
shared parser: the first at `/etc/os-release`, the second with only
`/usr/lib/os-release` present, so the fallback is exercised through the real
`host_path`-routed call sites, not just the helper in isolation; the feature
they need is enabled only by its own CI step. The
`try_os_release_does_not_source_the_fallback_when_the_primary_is_not_sourceable`
test runs the WSL remote probe's own shell fallback for real under `/bin/sh`
against a primary that exists but cannot be sourced (a directory in its
place) — proving existence is not readability, the same claim the Rust-side
`hardware_root` tests make for the two in-process readers, but **not** the
same failure mode: a genuinely permission-denied primary aborts the whole
shell probe instead of merely leaving `$ID` unset, which this test does not
exercise — see its own doc comment for why, and for the known limitation
this leaves.

The package-manager side reads the real host through one function,
`hardware_root::real_os_release`. In the `rocm` binary's tests,
`system_packages::tests::real_os_release_ignores_a_simulated_host_root`
(`--features e2e-test-hooks`, Linux) plants a root naming another distribution
and expects the real file back, and
`system_packages::tests::the_install_hints_read_the_real_host_and_ignore_a_simulated_root`
holds the three install hints to the same rule. Both live in that process
rather than in `rocm-core`'s, so the environment variable they set cannot
overlap a `rocm-core` test that reads host paths.
`system_packages::tests::no_caller_in_this_binary_reads_the_real_os_release_by_hand`
fails when a source file of the `rocm` binary reads the file with its own
resolver instead of calling it.

`rocm examine` reads the file through the simulated host root (see Simulated
Host Root in [release-trust.md](release-trust.md)), so scenarios
`examine-20` to `examine-23` and `examine-27` to `examine-28` in
[examine.feature](../tests/e2e-cucumber/features/examine.feature) plant one
(`examine-24` to `examine-26` are unrelated amd-smi telemetry scenarios that
share this file's numbering). `examine-23` also plants a GPU in the kernel
topology and puts an `lspci` listing an empty bus on `PATH`, so `status:
degraded` is checked on every Linux lane, with or without a GPU. `examine-27`
plants only `/usr/lib/os-release`, with no `/etc/os-release` present, to check
the `os-release(5)` fallback. `examine-28` plants a directory in place of
`/etc/os-release` (reusing `examine-23`'s GPU fixtures) to check the degraded
verdict and failure message a present-but-unreadable release file now gets,
distinctly from both a malformed line and an unknown distribution:

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-2[0-3] |examine-2[7-8] '
```

`examine-32` and `examine-33` plant a WSL machine under the same simulated root
(`/dev/dxg`, DXCore and `librocdxg.so`) with a stand-in `ldconfig` on `PATH`
whose cache does not list the library, and set `LD_LIBRARY_PATH` explicitly. With
the library's directory on it, `driver_status` is `wsl_rocdxg_ready`; with the
variable empty it is `wsl_rocdxg_missing`, which is the control that shows the
first scenario turns on `LD_LIBRARY_PATH` and not on the planted files alone. Both
run on every Linux lane, because the planted root, not the runner, decides what
the probe finds.

`examine-34` plants the same machine with `libhsa-runtime64.so.1` beside the
library and `LD_LIBRARY_PATH` empty: the runtime opens `librocdxg.so` through its
own `$ORIGIN` search path, so `driver_status` is `wsl_rocdxg_ready` with neither the
cache nor the variable involved, which is the layout of a TheRock tarball
(ROCM-30386). Its control is `examine-33`, which plants the library alone and
stays `wsl_rocdxg_missing`, so the sibling runtime, and not the planted library,
is what the verdict turns on.

`examine-35`, `examine-36`, `examine-37` and `examine-38` hold the two answers `rocm examine --json` gives to "is `rocminfo` installed" level on that same planted WSL machine: `summary.wsl.rocminfo` from the host summary and `wsl.rocminfo` from the examination, which share one `PATH` lookup. They plant a stand-in `rocminfo` that prints nothing, and build the `PATH` from the machine's stand-in directory followed by the runner's own entries that hold no `rocminfo`, so a runner with ROCm installed cannot be why the tool reads as found. `examine-35` is the control: the tool in a `PATH` directory is found by both. `examine-36` puts it only in the directory the command runs from, with an empty entry first on `PATH`: neither report finds it, because an empty entry is skipped and not read as the current directory (the harness's `command_dir` sets that directory). `examine-38` is its control: the same machine with `.` as the first entry instead, which both reports find, so it fails if `rocm` does not really run from that directory and `examine-36`'s answer cannot come from a harness that ignored `command_dir`. `examine-37` puts it in a `PATH` directory whose name is not valid Unicode: both find it, because a `PATH` that is not Unicode is still searched. The Windows spellings of the lookup (`PATHEXT`, a quoted entry holding a `;`, the System32 locations) cannot run on the Linux lane and are covered by the unit tests in `probe_exec.rs`, which the Windows job runs.

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-3[5-8] '
```

`examine-48` plants a native Linux machine (a simulated host root that is not WSL, because the PCI probe is skipped on WSL) whose `lspci` is a stand-in on `PATH` that prints one AMD GPU, exits 0 and leaves a `sleep` holding its output pipes for 30 seconds. The host probes now stop reading a tool's output shortly after the tool exits, so `rocm examine --json` must finish in under 15 seconds, well inside the background process's life, and must still list the GPU the stand-in printed at `0000:fe:00.0`, so what the tool printed before it exited is still collected (the length of the grace is not pinned here). It runs on the Linux lanes and needs no GPU; the unit tests behind it (`subprocess_runners_pair` in `host_gpu/capture.rs`) pin the same bound for each of the three runners.

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-48 '
```

`examine-49` to `examine-53` cover the managed-runtime `librocdxg` finding on WSL (see [wsl.md](wsl.md)). `examine-49` to `examine-51` and `examine-53` plant the WSL machine of `examine-32` (`examine-52` plants a host that is not WSL) plus a managed wheel runtime in the registry whose library directory holds `libhsa-runtime64.so.1` and `librocdxg.so.1`.

`examine-49` has no `librocdxg.so` beside them, so `rocm examine --json` lists that `librocdxg.so.1` in `summary.unlinked_runtime_librocdxg` while `driver_status` stays `wsl_rocdxg_ready`. `examine-50` is the control: the same runtime with `librocdxg.so` present, and nothing is listed. `examine-51` reads the text form, runs the `ln -sfn` command its `wsl_runtime_librocdxg` line advises, and inspects again, so the advice is shown to exist, to clear the finding and to make `librocdxg.so` read as the runtime's own copy. `examine-53` plants a dangling `librocdxg.so` (a link to a missing file) beside the runtime's copy: the inspection lists it, the user runs the advised command (`ln -sfn`, since a plain `ln -s` fails with "File exists" on a dangling link), and a second inspection lists nothing and `librocdxg.so` reads as the runtime's own bytes. `examine-52` is the same runtime on a machine that is not WSL, where nothing is listed. Each run sets `ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK`, because a registered runtime would otherwise start the update check, which needs the network and prints ahead of the JSON.

The install side (`rocm install sdk` linking the name on WSL) has no scenario, because it needs a real wheel download; the helper unit tests in [runtime_rocdxg.rs](../crates/rocm-core/src/runtime_rocdxg.rs) cover it against a temporary directory: the link is made and resolves to the runtime's copy, nothing happens off WSL, a refused link is reported with its error and the manual command, a dangling `librocdxg.so` is replaced atomically (no temporary link left; also after an injected rename failure, where removal is the real one), and a name that vanished between the check and the re-check is linked, and a `librocdxg.so` that resolves when it is checked, a file or a working link, is left alone (the name is re-checked before the rename: still dangling or gone, the temporary is renamed into place; resolving by then, it is refused. A name that becomes a working link between the re-check and the rename is replaced; the re-check narrows that window and cannot close it, and its length is not measured). The versioned copy decides whether a directory is listed or linked at all: a file or a resolving link is, and an absent, dangling or looping one is not, through examine's scan as well as the installer. That the report links only the probe's library directories is asserted by `the_install_report_links_only_the_probes_library_directories_when_wsl` in [therock.rs](../apps/rocm/src/therock.rs), not by those helper tests, which take a bare directory list.

The entry point the install calls reads the WSL gate itself, and `the_install_entry_point_reads_the_wsl_gate_from_the_host` drives it on a simulated WSL host and a simulated native one through `ROCM_CLI_TEST_HOST_ROOT`; it runs only with the hooks feature, so run it with `cargo test -p rocm-core --lib --features e2e-test-hooks -- runtime_rocdxg`.

Deleting the call in `install_wheel_runtime` is caught by the dead-code lint under `cargo clippy --workspace --all-targets -- -D warnings` (the required lint job), not by a test: with the call removed, clippy reports `function report_runtime_librocdxg_link is never used` (and the two helpers only it uses), while `cargo test -p rocm --bin rocm therock::` stays green with one warning. A wrong gate or directory list passed through the one-line wrapper is covered by the tests of the shared helpers (`the_install_report_links_only_the_probes_library_directories_when_wsl`, driven with the gate true and false on every Unix host, and the hooks-lane test of the real gate), but a different list passed to the core entry from inside the wrapper is not caught by any test. A possible follow-up, not done here: the gated `runtime-01` scenario (`@requires-gpu @nightly`) could assert the `librocdxg.so` link after its real install when it runs on WSL. The scenarios run on the Linux lanes and need no GPU.

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-(49|50|51|52|53) '
```

`examine-55` plants a native Linux machine whose kernel topology has two GPUs, at `0000:03:00.0` (gfx1100) and `0000:04:00.0` (gfx1101), with an `lspci` stand-in that lists an empty bus and a `rocminfo` stand-in that lists only the second, as "AMD Radeon RX 7800 XT" with its `BDFID`: the ROCm runtime with the first GPU hidden from it. The stand-in prints each agent the way the real tool does, ending with an `ISA Info:` block whose entries have `Name:` lines of their own. So the scenario also requires the parser to skip those lines rather than take them for the agent's name. `rocm examine --json` must report the second GPU with that model name, its own gfx1101 and `is_apu: false` (the stand-in prints the empty `Memory Properties:` line a discrete card gets), and the first with gfx1100, no model name (the kernel-topology placeholder, explained by one "marketing name is unknown" note) and `is_apu: null`, since nothing that can see it gives a verdict (the rules are the table at `apu_verdict_from_target` in [linux_gpus.rs](../crates/rocm-core/src/examine/linux_gpus.rs)). So a reading the runtime gives for one GPU must not land on the other. It runs on the Linux lanes and needs no GPU. The other rows of the match (agents with no `BDFID`; an address no listed GPU has; an address shared across PCI domains; more readings at an address than listed GPUs; partitions at addresses of their own; agents listed with no AMD GPU to match) are unit tests in [linux_gpus.rs](../crates/rocm-core/src/examine/linux_gpus.rs), next to `apply_rocminfo_gpu_agents`, and `a_real_rocminfo_listing_yields_its_gpu_agent` parses a captured real listing, [rocminfo_gfx1151_apu.txt](../crates/rocm-core/tests/fixtures/rocminfo_gfx1151_apu.txt). The commands for examine-55 to examine-59 follow examine-59.

`examine-56` plants a native Linux machine whose kernel topology has one gfx1103 integrated GPU at `0000:c4:00.0`, an `lspci` stand-in that lists an empty bus, and a `rocminfo` stand-in that reports that GPU at the same `BDFID` as "AMD Radeon 780M Graphics", with the architecture gfx1100 only while `HSA_OVERRIDE_GFX_VERSION` is 11.0.0 in its environment (as the real runtime does) and gfx1103 otherwise, and `Memory Properties: APU` either way (the runtime reads that from the device). The scenario sets the variable, and the stand-in leaves a marker file in the scenario directory when it runs with it; the Then step requires that marker, so the inspection's own `rocminfo` run must have seen the override, and a scenario that lost the variable fails instead of passing on the native listing. `rocm examine --json` must keep the card's own gfx1103 with `is_apu: true` (so `has_apu` is true and `has_discrete_amd` false) and take the runtime's model name: a `rocminfo` reading fills a gfx target only where the entry has none, so `gpus[].gfx_target` stays the native target that `rocm diagnose`'s override check holds against the framework's arch list. What it proves is that the overridden target does not replace the card's own; it does not prove where the integrated verdict comes from, because gfx1103 is an APU-family target, which gives `true` without the runtime's reading. The runtime's `Memory Properties` reading deciding the verdict is proved by the unit test `a_matched_agents_verdict_is_its_memory_properties_reading_or_else_the_target_rule`. It runs on the Linux lanes and needs no GPU; the unit test behind the kept target is `an_overridden_runtime_target_does_not_replace_the_cards_own`, and the command after examine-59 runs both.

`examine-57` plants a native Linux machine whose `lspci` stand-in lists a "Phoenix1" at `0000:05:00.0`, which the examination's name table reads as gfx1103, an integrated GPU, and whose kernel topology has a gfx1100 node at that address. `rocm examine --json` must list the one GPU with the kernel's gfx1100 and `is_apu: false` (so `has_apu` is false and `has_discrete_amd` true): the kernel's target replaces a target the PCI scan guessed from the name, and the verdict the scan derived with that guess goes with it (the verdict rules are the table at `apu_verdict_from_target` in [linux_gpus.rs](../crates/rocm-core/src/examine/linux_gpus.rs)). Krackan Point is where the tables themselves disagree (the name table gfx1150, the device-id map gfx1152, which is right unconfirmed). The disagreement is planted rather than taken from a real part so that it does not depend on one table entry. It runs on the Linux lanes and needs no GPU; the unit test behind it is `the_kernels_target_fills_or_replaces_the_scans_and_the_verdict_follows_the_rules`.

`examine-58` plants a native Linux machine whose `lspci` stand-in lists a nameless "Device 7fff" at `0000:c3:00.0`, an id no table knows, so the scan has no target for it and calls it discrete by default; its kernel topology has a gfx1151 node at that address, and its `rocminfo` stand-in lists no GPU. `rocm examine --json` must list the one GPU with gfx1151 and `is_apu: true` (so `has_apu` is true and `has_discrete_amd` false), the shape of a Strix Halo whose `pci.ids` has no name for it. It runs on the Linux lanes and needs no GPU; the unit test behind it is the same, and `the_pci_lines_examine_57_and_58_plant_read_as_their_scenarios_assume` pins what the name table reads from both planted lines.

`examine-59` plants the same two GPUs as `examine-55`, with a `rocminfo` stand-in that lists both, in the same order and with the same architectures, but prints no `BDFID:` line for either. Without a bus address nothing says which card a reading belongs to, so `rocm examine --json` must apply neither: each GPU keeps its own gfx target, the kernel-topology placeholder name and `is_apu: null`, and the notes carry one "2 GPU reading(s) from rocminfo could not be matched to a listed GPU" note that names both readings with "(no bus address)". Both are asserted in the one scenario, so a note that is printed while a reading is applied anyway, or a refusal with no note, fails it. It runs on the Linux lanes and needs no GPU; the unit test behind it is `agents_without_an_address_are_never_paired_by_position`.

```bash
cargo test -p rocm-core --lib -- examine::linux_gpus host_gpu::linux
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-(55|56|57|58|59) '
```

The `host_gpu::linux` filter holds `a_dev_id_decodes_every_function_bit_and_refuses_zero_and_wider_values`, which pins the PCI-address decode the kernel topology's `location_id` and `rocminfo`'s `BDFID` share to literal addresses.

`serve-42` plants the same WSL machine with `LD_LIBRARY_PATH` empty and runs `rocm serve`: it is refused, its advice names the WSL `driver_status` and not `/dev/kfd`, and `rocm examine` on that machine reports `wsl_rocdxg_missing`, so the command the refusal names exists and shows the condition. The launch that follows when `LD_LIBRARY_PATH` does reach the library has no scenario, because it would start preparing a real engine; the serve gate's decision there is covered by unit tests in `gpu_visibility.rs`.

```bash
RUSTC_WRAPPER= cargo xtask e2e -- -n 'examine-3[123] |serve-42 '
```

The install plans deliberately read the real file, so no scenario plants one
for them, including for the fallback; their parsing is covered by the unit
tests above, and the fallback itself by `hardware_root`'s own unit tests,
since both now read through the same helper with an identity resolver.

## amd-smi KFD pre-flight

Every synchronous `amd-smi` launch goes through
[`rocm_core::amd_smi_json`](../crates/rocm-core/src/amd_smi.rs), which first
tries to open `/dev/kfd` for reading and declines the launch outright when it
cannot. Against a device in the wrong kernel state `amd-smi` blocks in
uninterruptible sleep, where no signal and therefore no caller timeout reaches
it, so declining is the only outcome that bounds `rocmd`'s telemetry poll and
`serve`'s GPU probes. The open is itself bounded (2s) and the number of probes
that may be parked at once is capped (8), so the gate's own probe cannot inherit
the stall it exists to refuse. The dashboard collector
([amd_smi.rs](../crates/rocm-dash-collectors/src/amd_smi.rs)) gates its own
launch on the same device through the same shared probe,
`rocm_core::device_readable_bounded`.

The gate declines on *any* unreachable device, including the fast errno cases
(absent node, permission denied) that cannot hang anything. That is wider than
the hazard and deliberate; `kfd_readable`'s doc comment says why, and names what
`serve` still answers from on such a host.

```bash
cargo test -p rocm-core --lib amd_smi
cargo test -p rocm-core --lib --features e2e-test-hooks -- the_e2e_kfd_path_seam_moves_the_gate_without_disabling_it the_public_amd_smi_entry_point_gates_on_the_real_kfd_device
```

The unit tests cover the gate in isolation: that it stops the *spawn* rather
than reporting a failure afterwards (a stub `amd-smi` leaves a marker file, and
its absence is the evidence), that the probe declines rather than hangs against
a device whose `open` blocks (a FIFO with no writer), that the in-flight budget
declines rather than parking threads without bound, that the WSL and off-Linux
wave-throughs hold, and that the public entry point gates on `/dev/kfd` itself
rather than on some other path.

**The `ROCM_E2E_KFD_DEVICE` seam.** `rocm_core::preflight_kfd_device` reads this
variable and uses the path it names as the device the pre-flight opens. Only a
build carrying the `e2e-test-hooks` feature honours it; a released artefact has
no override compiled in and always gates on `/dev/kfd`. It moves the gate rather
than removing it, so a scenario pointing it at an unopenable path gets the
declining branch and one pointing it at an ordinary file gets the allowed
branch, while with the variable unset the behaviour is production's on every
build.

`ROCM_CLI_TEST_HOST_ROOT` cannot stand in for it. The gate keeps the real
`/dev/kfd`'s veto on purpose, so a simulated root can only ever make it decline,
never allow — which is what stops a test hook starting a real `amd-smi` on a
machine with no GPU, and also what makes the *allowed* branch unreachable under
a simulated root on the GPU-less lane that runs per PR.

`examine-31` in
[examine.feature](../tests/e2e-cucumber/features/examine.feature) covers the
declining branch end to end. It plants a stub `amd-smi` that would answer the
telemetry probe perfectly and records that it ran, points the seam at a path
inside the scenario's isolated root that is never created, and checks that
`rocmd`'s bridge snapshot still exits 0, reports `amd_smi_available: false`,
carries a note saying the launch was *declined*, and names the device **this
run** pointed the pre-flight at. Both of the last two are what make it
non-vacuous: without the marker the scenario would pass against a gate that had
been deleted and merely failed the spawn, and without the named device it would
pass against a build that ignored the seam, since the GPU-less lane has no
readable `/dev/kfd` of its own either. Linux-only, like its `examine-24` to
`examine-26` telemetry siblings: the stub is a shell script, and the gate is a
wave-through on every other platform.

```bash
cargo xtask e2e -- -n 'examine-31 '
```

No scenario drives the `rocm serve` / `rocm model` call sites through the gate.
Those probes degrade to service-state-only GPU selection rather than failing,
so there is no user-visible *output* for a scenario to assert on.

Be precise about what does cover them, because the two halves have different
guards. What the call sites do **with a missing count** is covered by
`gpu_policy.rs`'s unit tests — `effective_gpu_count_prefers_amd_smi_then_falls_back_to_vram_rows`
pins the `None` fall-through. That the call sites **route through the
chokepoint at all** is *not* covered by any unit test: it is guarded by
`xtask/src/amd_smi_launch_contract.rs`, a static text scan that fails the build
when a file outside its allowlist calls `resolve_amd_smi_binary`. A rewrite that
kept the count behaviour but spawned `amd-smi` directly would be caught by that
scan and by nothing else. The decline
itself is no longer discarded — `gpu_policy.rs`'s `amd_smi_probe_json` logs it
at `info` with the full error chain, which is what makes "why did `--gpu auto`
not rank my GPUs?" answerable without re-running. It is not `warn`, because on
a GPU-less host it fires on every `serve`, where it is the expected answer and
not a fault; and not `debug`, because the default filter is `warn,rocm=info`,
so a `debug` line is invisible unless the user already suspected this — the
wrong way round for the case that needs it, where the 2s open bound trips on a
slow but healthy host and the decline is indistinguishable from "no GPU".

### Keeping new launch sites inside the gate

A chokepoint only holds while every launch site uses it, and nothing in a
behavioural test suite fails when one stops: the regression is the *absence* of
a call. [amd_smi_launch_contract.rs](../xtask/src/amd_smi_launch_contract.rs) is
the structural guard for that. It scans every `.rs` file in the tree (comments
stripped) for calls to `rocm_core::resolve_amd_smi_binary` — the only way to
find the binary, since the managed SDK ships `amd-smi` inside the runtime
wheel's bin directory rather than on `PATH` — and fails unless the calling file
is one of two allowlisted, justified sites. Reverting either `gpu_policy.rs`
probe to a raw `Command::new(resolve_amd_smi_binary())` now fails this test by
name. It is bidirectional like the crate-edge allowlist: an entry whose file
stops calling the resolver is stale and fails too.

```bash
cargo test -p xtask amd_smi_launch_contract
```

It is a source-text scan, not a call-graph analysis: a resolver reached through
a function pointer or a re-export under another name is outside what it can
see. It closes the cheap, likely regression and claims nothing more.

### What the gate is, and is not

**It is a mitigation heuristic, not a proof.** The gate establishes exactly one
thing: that `open("/dev/kfd")` returned within 2s. The D-state hang it exists to
prevent is attributed to `amd-smi`'s *later* `ioctl`s against a wedged device,
not to the open — so a device whose open succeeds and whose next ioctl wedges is
not covered, and the 2s bound is a chosen number rather than a measured one. No
run against a genuinely unhealthy driver was performed for this work: the GPU
lane has no `amd-smi` at all, and the FIFO fixtures model a blocking `open`,
which is the closest reachable analogue rather than the real failure. What the
gate does buy is that the common precondition for the hazard — a device the
kernel will not hand out — refuses the spawn instead of betting on a timeout
that cannot reach a process in uninterruptible sleep.

**The decline is broader than the hazard, and broader than the ticket.** Any
unreachable `/dev/kfd` declines, including the fast errno cases that cannot hang
anything: an absent node (EAI-8457 states the scenario does not apply with no
`/dev/kfd`) and `EACCES` for a user outside the `render`/`video` groups.
`gpu_vram_usage` still falls back to the DRM sysfs counters on such a host, but
`detect_gpu_count` has **no** sysfs fallback and returns `None`, so `--gpu auto`
there ranks from the sysfs VRAM rows alone. `kfd_readable`'s doc comment carries
the same statement next to the code.

## Windows Runtime Preflight

On Windows, `rocm diagnose` compares the Visual C++ runtime in `System32`
with the floor programs built with a recent toolset need, 14.40. The version
comes from the file version of `msvcp140.dll` and `vcruntime140.dll`, and
shows in `rocm examine --json` as `msvc_redist_version` (the older of the two,
empty when neither could be read).

```powershell
rocm examine --json | ConvertFrom-Json | Select-Object msvc_redist_version
rocm diagnose
rocm fix fix-21-msvc-redist-outdated
```

On a machine whose runtime is older than 14.40, `diagnose` reports
`fix-21-msvc-redist-outdated` with no symptom text. `rocm fix` prints the plan
and runs nothing: the update needs the Windows administrator prompt. After the
update, the plan's verify command prints the new version.

The version comparison is covered by unit tests in
[windows.rs](../crates/rocm-core/src/diagnose/windows.rs), and the
symptom keywords by `outdated_runtime_symptom_keywords_score_honestly` in
[scoring.rs](../crates/rocm-core/src/diagnose/scoring.rs). No end-to-end scenario drives this check, because the e2e suite
cannot give a Linux host a Windows runtime: the check is gated to Windows. The
catalog scenarios (`diagnose-12`, `diagnose-34`) and the reference-doc
scenarios (`skill-catalog-ids-match-cli` and its neighbours) do list and
compare the new entry on every lane. A
scenario that runs the check itself would need the Windows lane and a host
with an old runtime installed.

### A GPU with no ROCm build

`info-20-gpu-no-rocm-support` is the catalog's one `DIAGNOSE-ONLY` entry: every
AMD GPU on the host identifies as a target ROCm has never shipped a runtime
build for (today only `gfx90c`, the Vega iGPU in Renoir / Lucienne / Cezanne /
Barcelo). `rocm fix` still answers for the id — by naming the problem, changing
nothing and exiting 0 — because `diagnose` prints `apply with: rocm fix <id>`
for every cause it reports.

`diagnose-40` covers it end to end. The host is simulated rather than required:
a KFD node planted under the scenario's own root reports `gfx_target_version
90012`, so it runs on **every** Linux lane, WSL2 included — `@requires-os:linux`
matches a host whose `os_family` is `linux`, and WSL2's is. Every `rocm` call in
that scenario therefore has to carry `ROCM_CLI_TEST_HOST_ROOT`: `rocm fix` gates
on the OS, and `fix::consent::current_os` resolves WSL *through* the host root, so an
unrooted call on a WSL2 runner is read as `wsl` — an OS this entry deliberately
does not apply on — and exits 3.

```bash
cargo xtask e2e -- -n '(diagnose-40)'
```

`diagnose-42` uses the same simulated-host mechanism for the driver-reinstall
advice: an Ubuntu 24.04 `os-release` and two stale repo files planted under the
root make `fix-7-stale-repos` fire, and the scenario checks that it names both
repo files by their real paths and `rocm install driver --dkms --yes`, and that
`rocm install driver --help` accepts those flags. `driver-install-08` covers the
retired `ROCM_CLI_AMDGPU_VERSION` / `ROCM_CLI_AMDGPU_PACKAGE_RELEASE` refusal
and checks that setting `ROCM_CLI_AMDGPU_DRIVER_VERSION`, as the refusal advises,
clears it.

```bash
cargo xtask e2e -- -n '(diagnose-42|driver-install-08)'
```

The other half of the same change — `fix-13-hip-sdk-missing` no longer firing
just because no HIP SDK is installed — has no Linux end-to-end coverage.
`check_13_hip_sdk_missing` returns early on every non-Windows host, so
on a Linux lane that early return alone satisfies "no cause tells this user to
install the HIP SDK"; the assertion would still hold with `check_20` deleted.
The gate itself is held by unit tests in
[windows.rs](../crates/rocm-core/src/diagnose/windows.rs)
(`fix_13_does_not_fire_on_a_lemonade_vulkan_host_with_no_hip_evidence`,
`fix_13_does_not_fire_on_a_lemonade_strix_halo_host_with_a_managed_runtime`
and their neighbours) and by the Windows manual check in
[manual-testing.md](manual-testing.md), in the Ryzen 4000/5000 section.

On the Windows GPU lane (`e2e-gpu-strix-windows`), `diagnose-48` in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature) runs the
gate on a real host, like `diagnose-41`: it names no host shape and holds
`rocm diagnose --json` to `rocm examine --json` on the same machine.
`fix-13-hip-sdk-missing` has to appear exactly when the inspection reports an
AMD GPU and either a HIP-built llama.cpp with no usable system HIP SDK, or an
ambient (not managed-runtime) HIP-built PyTorch: the latter scores a further
25 whether or not the SDK is healthy, so it lists the entry (weakly, below the
match threshold) even beside a working SDK. ROCMAI-837 considers that +25
listing wrong, so whoever changes the bonus must update the scenario's oracle
too. On that lane's Strix Halo hosts (Lemonade, no system SDK) it asserts the
cause is absent, which is the host shape of ROCMAI-830. Run it only on
Windows:

```bash
cargo xtask e2e -- -n '(diagnose-48)'
```

### Shared memory on WSL2

`fix-19-shm-too-small` reports a `/dev/shm` below 1 GiB on Linux and WSL2.
WSL2 mounts `/dev/shm` with no size limit of its own, so it gets the kernel's
default of half the VM's memory, not the 64 MB a container starts with; the
entry fires there only inside a container, in a small VM, or after a remount.
The unit test
`on_wsl2_the_shm_finding_follows_the_measured_allowance_not_a_container_default`
in [engine.rs](../crates/rocm-core/src/diagnose/engine.rs) holds both halves on
a simulated WSL2 host: a usual allowance is not reported, a shrunk one is, and
the rationale's only mention of WSL is one pinned sentence, that WSL2 gives
`/dev/shm` half the VM's memory. That last part is a wording pin, so rewording
the rationale means updating it there and in the e2e step below.

`diagnose-88` (`@requires-wsl`) runs the same on a real distro. It measures
`/dev/shm` and `MemTotal` itself, with `df` and `/proc/meminfo`, and fails with
both figures when the allowance is not about half the memory (a remount) or is
under 1 GiB (a VM given about 2 GB or less), so such a lane says why rather
than failing on a finding that is correct for it. It then requires
`rocm diagnose --json` not to report the entry, `rocm fix fix-19-shm-too-small`
to print the plan, exit 0 and leave `/dev/shm` as it was, and the printed
reason to mention WSL only in the same pinned sentence as the unit test.
That last step pins wording only; the opening
measurement is what shows the sentence true of the machine.
Run it only inside a WSL2 distro, selected by its `@id` so the harness's own
gates still apply (a `-n` name filter would bypass them):

```bash
E2E_ONLY_LIFECYCLE=1 E2E_ALSO_RUN_IDS=diagnose-wsl-usual-shared-memory-is-not-reported-short cargo xtask e2e
```

### Diagnosing before anything has failed

`diagnose-89` holds `rocm diagnose --help` to what the command does for a user
who has hit no failure. It plants the unneeded GPU override that `diagnose-62`
uses, a misconfiguration every lane reads from the environment, then reads the
help for three lines (nothing has to have failed first, a diagnosis applies no
fix, only `rocm fix` changes the machine), runs `rocm diagnose` with no
`--symptom`, and requires the override to be reported with its `rocm fix`
command. It also compares the CLI's `config` and `data` folders file by file
before and after. That is what "installs nothing" is checked as: a change
outside those two folders is not observed, and neither are the cache folder
(CI shares it between scenarios) or the CLI's own log. With no symptom the
override scores below the match threshold, so it is listed as a weak result
rather than a match. The scenario is untagged and runs on every lane:

```bash
cargo xtask e2e -- -n '(diagnose-89)'
```

## Symptom From A File Or Standard Input

`rocm diagnose --symptom-file <PATH>` reads the symptom from a file, or from
standard input when PATH is `-`, so a pasted error never passes through a
shell's argument parser. How the bytes become the `--symptom` string (one
trailing line break removed, a UTF-8 byte-order mark dropped, UTF-16 with a
byte-order mark decoded, anything else UTF-8, and more than 16 MiB a usage
error) is in [symptom_input.rs](../apps/rocm/src/symptom_input.rs), and its
unit tests there pin each rule, including that a paste full of quotes,
`$(...)`, a backtick and a leading `-` comes back byte for byte. They are the
only tests that would fail if the trailing line break were kept: no scenario
below depends on it, since a line break changes no cause. The clap rules (the
two flags exclude each other, `-` is accepted as a path, a leading `-` is
refused as `--symptom`'s value) are pinned by
`diagnose_takes_the_symptom_from_a_file_or_stdin_but_not_with_symptom` in
[cli.rs](../apps/rocm/src/cli.rs).

```bash
cargo nextest run -p rocm -E 'test(symptom)'
```

Three scenarios in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature), with their
steps in
[symptom_file_steps.rs](../tests/e2e-cucumber/tests/e2e/symptom_file_steps.rs),
hold the behaviour end to end, GPU or not:

- `diagnose-59` pipes a hostile paste through the platform's own shells (bash
  on Linux and WSL; cmd.exe and Windows PowerShell on Windows) and requires
  each diagnosis to equal the one for the same text passed as a single
  argument with no shell in between: every cause, score and piece of
  evidence, and every run exiting 0. The paste carries quotes, `$(...)` and a
  leading `-`, but no shell parses it (each reads it from a file into the
  pipe), so nothing in it can run by construction; the scenario asserts the
  diagnosis, not the absence of something no shell could do. The paste is
  ASCII: Windows PowerShell 5.1 pipes text as ASCII, which is why the docs
  send PowerShell users through a file instead. The cmd.exe and Windows
  PowerShell runs need a Windows host, so in CI they run only on the
  self-hosted Strix Halo Windows lanes: `e2e-gpu-strix-windows` in
  [e2e-selfhosted.yml](../.github/workflows/e2e-selfhosted.yml) (on pull
  requests that touch the serve paths, on pushes to `main` and `release/**`,
  and in the merge queue) and the scheduled
  `e2e-gpu-nightly-strix-windows` in
  [nightly.yml](../.github/workflows/nightly.yml). Neither is a required
  check. The required `E2E tests` job in [ci.yml](../.github/workflows/ci.yml)
  runs only the bash half, on Linux, and ci.yml's Windows lane does not run
  this scenario.
- `diagnose-60` (Linux and WSL lanes only, like every pseudo-terminal
  scenario here; the Windows key is checked by hand in the "Pasting An Error
  Into `rocm diagnose`" section of [manual-testing.md](manual-testing.md))
  runs `rocm diagnose --symptom-file -` on a pseudo-terminal tall enough to keep
  the whole exchange on screen (it has no scrollback), requires the hint
  telling the user how to end the paste, then types the paste and Ctrl-D, the
  Linux end-of-input key the hint names, and requires the screen, which also
  holds the hint and the echoed paste, to contain the whole report the
  argument form prints. It first requires that report to differ from the one
  with no symptom, so a paste that was read and then dropped fails rather than
  passing on a host where the host's own causes fill the report.
- `diagnose-61` points the flag at a missing file and at one that is not
  UTF-8, and requires a usage error (exit code 2) that names the file and the
  reason, with nothing on stdout.

None of them asserts which catalog entry matched, for the reason given at the
top of that feature file: they compare two routes on the same host.

```bash
cargo xtask e2e -- -n 'diagnose-(59|60|61) '
```

### Which causes the pasted error contributed to

Every entry in `rocm diagnose --json`'s `matched` carries `symptom_matched`:
`true` when the symptom text (from `--symptom` or `--symptom-file`)
contributed to its score or evidence, `false` when it came from the examined
host's state alone, and `false` on every entry when no symptom was given. Any
keyword hit counts, however weak, so the field records a contribution, not that
the entry explains the error.
[diagnose.rs](../crates/rocm-core/src/diagnose.rs) decides it by running the
catalog a second time with no symptom and comparing each entry with its
counterpart (`contributed`: absent, a different score, or different evidence),
so no checker sets it by hand. The text report prints a `source: the examined
host's state alone` line under each shown entry the text did not contribute to,
once the text contributed to any entry in the report, including one cut off by
`--top`. The rules are pinned by unit tests in diagnose.rs,
[report.rs](../crates/rocm-core/src/diagnose/report.rs) and, for the same line
under `rocm remote doctor`, [doctor.rs](../apps/rocm/src/remote/doctor.rs):

```bash
cargo nextest run -p rocm-core -E 'test(/credited|contribution_is_any|symptom|carries_the_note|says_so_in_the_text|past_top|before_the_field/)'
cargo nextest run -p rocm -E 'test(the_symptom_note_is_true_of_a_remote_host)'
```

`diagnose-62` (JSON), `diagnose-63` (text) and `diagnose-64` (no symptom, both
forms) in [diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature)
cover it on every lane. They set an unneeded `HSA_OVERRIDE_GFX_VERSION` on the
CLI. The first two also paste an ISA error, so the override entry must read
`false` and the ISA entry `true` whatever the runner's own state; the third
pastes nothing, so every entry must read `false` and no line is printed. To run
only those three without bypassing the harness's gates:

```bash
E2E_ONLY_LIFECYCLE=1 E2E_ALSO_RUN_IDS=diagnose-json-says-which-causes-the-paste-contributed-to,diagnose-text-marks-causes-the-paste-did-not-contribute-to,diagnose-without-a-paste-credits-no-cause-to-one cargo xtask e2e
```

### Which cause ranks first

Each catalog entry in `CHECKERS` in
[catalog.rs](../crates/rocm-core/src/diagnose/catalog.rs) names a
`Precedence`, and `run_all_checks` there sorts the findings that cleared the
match threshold by it before their score: a finding that the process has no
working path to the GPU (`GpuPath`: no device node, no kernel or host driver,
no permission to open it, or on WSL2 no bridge from ROCm to the host driver)
ranks ahead of every other finding, such as a small `/dev/shm` or a vLLM
out-of-memory error, even when that one scores higher. Below the threshold
precedence does not count, so a weak signal such as merely being in a
container never climbs over an established finding. The text report's closing
line names the first cause in that order (`render_report_text` in
[report.rs](../crates/rocm-core/src/diagnose/report.rs)), whether or not a
lower-ranked one clears `HIGH_CONFIDENCE`. The unit tests in catalog.rs pin the
reported WSL container with a 64 MiB `/dev/shm`, the same container with a
pasted out-of-memory error, a sub-threshold container finding, and a bare-metal
container without `/dev/kfd`:

```bash
cargo nextest run -p rocm-core -E 'test(/diagnose::catalog::tests::(in_a_docker|a_high_confidence|a_weak_gpu|a_linux_container)/)'
```

`diagnose-90` in [diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature)
covers it end to end on every Linux lane, WSL included: it plants a host root
that reads as a docker container on WSL2 with no `/dev/dxg`, pastes a vLLM
out-of-memory error, and requires the missing device first, the closing line
to name it, and `rocm fix` to accept that id on the same planted machine. The
shared-memory shape of the original report is unit-only, because `/dev/shm` is
measured from the process's own mount rather than through the host root
([hardware_root.rs](../crates/rocm-core/src/hardware_root.rs)). To run it alone:

```bash
E2E_ONLY_LIFECYCLE=1 E2E_ALSO_RUN_IDS=diagnose-a-gpu-the-program-cannot-reach-is-ranked-first cargo xtask e2e
```

## Model Fit Preflight

`rocm diagnose --model <ref>` answers whether a model will run on this host
before anything downloads: a curated model from its recipe (this section), a
GGUF outside the catalog from its file header (the next one). For a curated
model it reports one of four verdicts: `ready`,
`degraded` (runs, but under the recipe's recommended system RAM),
`blocked` (will not run here, with alternatives that would), or
`undetermined` (the CLI could not judge it — an unreachable catalog, an
unmeasured GPU, or a ref outside the curated set; for a GGUF reference the
estimate below is added to that answer).

```bash
rocm diagnose --model qwen-smoke --json   # smallest curated recipe
rocm diagnose --model glm5 --json         # largest curated recipe
```

On a host with a measured GPU, the smallest recipe should report `ready` (or
`degraded`, if this host's system RAM is below its recommendation) and name
the engine `rocm serve` would pick; the largest should report `blocked` with
at least one alternative that fits. On a host with no GPU visible to ROCm,
both report `blocked` with no fitting alternative. Either way, the command
must exit 0 — it is a query, not a check that only passes on a compatible
host — and must not populate the model-weight cache.

The e2e suite (`cargo xtask e2e -- -n diagnose-2`) exercises all four verdicts,
including the two that need a synthetic signed catalog to trigger
deterministically (`ModelNotCurated`, `Degraded`) since no built-in recipe can
produce them on an arbitrary real host.

### GGUF estimate (models outside the catalog)

A GGUF reference outside the catalog (a local `.gguf` path, or
`owner/repo:QUANT`) is estimated from its header instead, and a bare
`owner/repo` is answered for every quantization it publishes (`model.quantizations`):
`rocm diagnose --model <ref> --context-size N --kv-cache-type f16|q8_0|q4_0`.
The verdict stays `undetermined` (`model_not_curated`); the answer is
`model.estimate`, with outcome `fits`, `does_not_fit` or `cannot_estimate`, and
the text report opens `ESTIMATED:` for the first two. The parts and their tests:

- [gguf.rs](../crates/rocm-core/src/gguf.rs): the header parser, tested against
  synthetic headers built byte by byte (versions, truncation at every offset,
  per-layer head arrays, signed 32-bit integers as gguf-py writes them,
  every fixed-width value type read at its own width as a scalar and as an
  array element, skipped arrays, alignment, the span of the input embedding) and one test per
  bound a hostile header would walk past (key length, entry counts, tensor
  dimensions, array nesting, an overflowing array length, an unknown value type,
  the layer count, how many shape keys are kept, how large a header may be --
  including the checks inside a string array and an array of arrays, which are
  walked over an endless stream and must stop near the bound -- a single length
  larger than any header, and the length at which an array or string is no
  longer kept).
- [gguf_fit.rs](../crates/rocm-core/src/gguf_fit.rs): the arithmetic (exact KV
  figures, the boundary between fits and does not, the largest context -- a
  trained context that is not a whole step included, on both sides -- the
  suggestions, each layout it refuses to estimate, the state-space, hybrid and
  mixture-of-experts layouts that get their figures with no verdict, and the
  measured llama.cpp loads the allowances were calibrated on, which the synthetic Llama- and
  Qwen-shaped headers must reproduce: buffer sizes, and a total never below the
  measured use and within a bound of it per model. The module documentation
  describes the loads and records the actual margins).
- [gguf_source.rs](../crates/rocm-core/src/gguf_source.rs): reference parsing
  (an existing file wins over `owner/repo:QUANT`; `owner/repo:dir/file.gguf`
  names one of two same-named files), file selection (shards of one model versus
  two models; a full path beats a bare name that matches a nested file; a
  multimodal projector is never picked, and a name that matches only projectors
  is refused as naming one), names
  in a listing that could leave the repository or hide in a terminal (dropped,
  and never requested), and the range reader, tested against a loopback server that
  records the ranges it is asked for, so a read of the weights would show, and
  that also answers with a wrong or missing `Content-Range`, a dropped body, a
  missing size in the listing and in the `HEAD`, a gated repository and a slow
  reply. The repository probe is tested against the same server: which files it
  offers (projectors dropped, the shards of one split model collapsed to the
  first, smallest first), one header read per quantization and none for the
  projector, and -- asserted on the server's own request log rather than on the
  wording -- that the per-command cap and the shared budget each stop the
  requests being made.
- [gguf_repo_fit.rs](../crates/rocm-core/src/gguf_repo_fit.rs): the
  repository-level answer -- each quantization sized from its own file's size,
  a quantization past the budget reported as not estimated with its reason
  rather than left out or guessed, the rows rendered smallest first with the
  label read off the file name (and a family name starting with `Q` not
  mistaken for one), a repository whose only GGUFs are projectors, a listing
  that could not be read, a host that none of the quantizations fits, and the
  guard that leaves every reference naming one file alone.
- [diagnose_model_sends_no_token.rs](../apps/rocm/tests/diagnose_model_sends_no_token.rs):
  runs `rocm diagnose --model owner/repo:QUANT` against such a server with every
  Hugging Face token variable set, and checks that the listing, `HEAD` and
  range requests carry no `Authorization` or `Cookie` header. It belongs to the
  hub reads rather than to `gguf_repo_fit.rs`, whose own tests are the list
  above.
- [model_readiness.rs](../crates/rocm-core/src/model_readiness.rs): the
  host-memory states (dedicated, none, unknown, an APU's measured shared pool,
  an APU whose pool could not be read), what is attached to a
  curated or non-GGUF answer (nothing beyond a note on a flag that did not
  apply), the `rocm diagnose` command a GGUF plan offers (the same flags, the
  reference quoted for a shell), the plan a sized estimate keeps when it
  could not compare (`amd-smi metric --json` where the memory was unreadable,
  `rocm diagnose` where no GPU is visible, as for a curated model, and none on
  an APU; unit-tested only, since no lane has a GPU whose memory cannot be
  read), and the text and JSON shapes.
- [diagnose_model.rs](../apps/rocm/src/diagnose_model.rs) and
  `classify_accelerator_memory` in [model_fit.rs](../apps/rocm/src/model_fit.rs): a
  device mask that hides every GPU ("no GPU is visible", not a card of 0 GiB, on
  a discrete card and on an APU alike),
  and the note for a mask on a host whose GPUs differ in memory. Both are unit
  tests only: the hosted e2e runners have no GPU for a mask to hide, and no CI
  lane has GPUs of different sizes.
- The APU memory pool (ROCMAI-912). An APU has no private VRAM: every adapter
  query reports the fixed BIOS carve-out while the engine allocates from system
  memory, so the pool a recipe minimum is compared against is read separately by
  `detect_host_unified_memory_gib` in
  [unified_memory.rs](../crates/rocm-core/src/host_gpu/unified_memory.rs).
  Scenarios `diagnose-81`, `diagnose-82`, `diagnose-83` and `diagnose-84` plant a
  simulated host
  (`ROCM_CLI_TEST_HOST_ROOT`) carrying a KFD node and a DRM card with both
  counters, so they run on the ungated lane and describe the same machine
  whatever GPU the runner has: an APU judged on its aperture and reported
  `degraded` because the pool is shared, an APU whose aperture is absent told so
  rather than handed a fabricated figure, a discrete card judged on its own
  VRAM with the aperture beside it ignored, and a host showing two AMD DRM cards
  credited with neither card's aperture. `diagnose-84` needs one thing the other
  three do not: a stub `amd-smi` on `PATH` reporting the single compute device,
  plus the `ROCM_E2E_KFD_DEVICE` seam so the pre-flight will launch it. Without
  it the sysfs VRAM fallback's own, older ordinal-ambiguity guard
  (`read_drm_vram_usage` in [gpu_policy.rs](../apps/rocm/src/gpu_policy.rs))
  withholds every row as soon as a second AMD card appears, and the host is
  classified "GPU memory unmeasured" before the aperture rule is ever consulted —
  so a two-card scenario planted through the host root alone would pass while
  exercising nothing. The host this rule actually decides for is an APU beside an
  AMD display adapter ROCm does not enumerate, which is what the stub models.
  The Linux reader has its own planted
  tree in [linux.rs](../crates/rocm-core/src/host_gpu/linux.rs). **The Windows
  source has unit coverage only**: it reads
  `DXGI_ADAPTER_DESC1::SharedSystemMemory` through COM, the host-simulation seam
  re-roots Linux paths only, and no Windows lane runs on an APU whose pool
  differs from its carve-out. The adapter choice and the implausible-reading rule
  are pure functions tested on every platform; the FFI around them is not
  exercised by any test.

  Two more scenarios cover the rules that decide when the shared-pool cap does
  *not* apply. `diagnose-85` asks about a `cpu_only` recipe on the same planted
  APU and requires the verdict to stay `ready` with no GPU remediation: a recipe
  that never allocates from the accelerator cannot be made worse by what that
  accelerator's pool is shared with. `diagnose-86` asks the GGUF estimator about
  a file on that host and requires the estimate to say the figure it compared
  against is a shared ceiling rather than free memory, so the weaker claim is
  visible to a user reading the estimate rather than only to the verdict.

  `diagnose-87` is the human-readable twin of `diagnose-86`: it asks the same
  question in text form and requires the report to name the shared pool, say it
  is shared, and carry the `ESTIMATED: fits` label its figures imply, so that
  branch of the text report runs on every Linux lane rather than only on
  integrated-GPU hardware. The planted pool is far larger than the tiny file, so
  only the "fits" polarity is exercised there.

  `diagnose-91` covers the host none of the others describe: one where nothing
  reports the GPU's memory at all. That is a Windows laptop whose integrated GPU
  has no ROCm build, since `amd-smi` ships inside the SDK and an unsupported
  part has no telemetry to read a carve-out from. Such a host used to be told
  the memory could not be read, and given a plan whose one step was to run the
  telemetry it does not have. The pool the GPU shares is a separate counter that
  is readable anyway, and the kernel topology still names the part, so the
  scenario plants the same APU with every VRAM counter taken away and requires a
  verdict against the shared pool rather than that dead end.

  `model-catalog-10` through `-13` plant the same hosts through the same fixture
  — `plant_single_gpu_with_memory`, with `GFX1151_TARGET_VERSION` and
  `CARVE_OUT_BYTES` widened to `pub(crate)` for them — because `rocm model` has
  to reach the same verdict about a machine that `rocm diagnose --model` does.
  `-12` plants the same host *shape* as `diagnose-91` — an APU with a readable
  aperture and no VRAM counters at all — at this cluster's own pool size rather
  than that scenario's. Its presence is what stops the listing's
  evidence-of-a-GPU test drifting from the one the diagnosis uses: the two
  commands read that shape of machine and must not disagree about whether its
  memory was readable.

  All four are `@requires-os:linux` and need no GPU, so their coverage is the
  ungated Linux lanes, and that is deliberate — the planted root answers every
  probe, so a lane with real integrated hardware would be reading the same
  fixture. Do not count the self-hosted `e2e-gpu-strix-ubuntu` lane as the
  gfx1151 coverage for them: it is not a required check, and its `if:` in
  `.github/workflows/e2e-selfhosted.yml` excludes `pull_request` and
  `merge_group` outright, so it never started on the change that added these
  scenarios and no free runner would have made it. The listing against an APU's
  own readings is checked by hand instead — section 20 of
  [manual-testing.md](manual-testing.md).

  The other half of ROCMAI-912 is the advice, not the measurement: the
  `fix-25-apu-unified-memory` catalog entry, which reads `amdgpu.gttsize` and
  `ttm.pages_limit` off `/proc/cmdline` and the amdkfd SVM failures out of the
  recent kernel log. `diagnose-98`, `diagnose-99` and `diagnose-100`
  (`@requires-os:linux`; these are Linux kernel parameters) extend the same
  planted gfx1151 host with a `/proc/cmdline`, a `/proc/meminfo` reporting
  128 GiB, and a `journalctl` of their own on the CLI's `PATH` — the kernel log
  is obtained by running a command, not by reading a file, so the host-root seam
  cannot supply it. `diagnose-98` plants a `ttm.pages_limit` a third of what
  `amdgpu.gttsize` asks for and requires the smaller ceiling to be named, a
  consistent pair sized to usable RAM to be offered, and the BIOS carve-out
  to stay in the notes rather than appear among the commands. `diagnose-99` is
  the negative: the same host with a page limit that covers its aperture gets no
  finding, which is what stops the entry firing on the mere presence of the
  parameters. `diagnose-100` plants the driver's own
  `SVM mapping failed, exceeds resident system memory limit` line, requires it
  to be reported as a cause, then removes it and requires the report to say the
  recent log was read rather than that the machine never failed. `diagnose-98`
  also requires the discrete-card disclosure to stay **absent** on a machine
  with one GPU, which is the half `diagnose-102` cannot pin: a mutation
  emitting that sentence unconditionally passed every scenario in the suite,
  because none of them asked for its absence.

  `diagnose-108` is the third of the three answers the kernel-log read can
  give, and the last to get a scenario: not "a failure was found" and not "the
  window was read and held none", but "there was no window". It plants a
  `journalctl` **and** a `dmesg` that both exit non-zero, and requires the
  report to say the log could not be read rather than quoting the clean-log
  sentence or a scan window. The exit status is the whole fixture — it is what
  separates "could not be read" from "read, and empty", so a fake exiting 0
  with no output plants the clean case and proves nothing. The case is the
  common one rather than an edge: `kernel.dmesg_restrict=1` is the
  Debian/Ubuntu/Fedora default, and a container is refused the read even as
  root. It is numbered after the repository cluster because scenario indexes
  are declaration-ordered rather than grouped by subject.

  `diagnose-101` and `diagnose-102` cover the two outcomes the trio above
  cannot, because both turn on a host it does not plant. `diagnose-101` plants
  7 GiB of usable RAM and neither parameter, and requires the entry to decline
  to name an aperture: the figure is quoted back to one decimal, no
  `amdgpu.gttsize=` appears among the commands, and the plan needs no reboot
  because it changes nothing. 7 GiB rather than a token small number — it sits
  below the 8 GiB floor but **above** the break-even where three quarters of
  RAM would still fit under the kernel's own ceiling, so the entry has a figure
  it could name and declines it on margin. A host below the break-even is
  refused by arithmetic and would pass the scenario even if the floor did not
  exist. The refusal is read off the entry's `fix.summary` rather than its
  `evidence`: the two are different fields with different jobs — `evidence` is
  what was read on this host, the summary is what the user is told to do about
  it — and "no figure is recommended, here is why" is advice, so an assertion
  aimed at `evidence` matches nothing whatever the entry recommended.
  `diagnose-102` adds a second GPU carrying a discrete target
  (gfx1100; only gfx1103 and above in that family are APUs) beside
  `diagnose-98`'s inconsistent pair, and requires the report to disclose that
  the complaint may have come from the discrete card. A KFD node on its own is
  **not** enough, and the way it fails is quiet: `has_discrete_amd` is
  `gpus.any(is_amd && is_apu == Some(false))`, and a kernel-only entry — a
  topology node the PCI scan could not match — takes its verdict from
  `apu_verdict_from_target`, which never concludes *discrete* from a target,
  because the APU family list is not exhaustive (gfx902 / gfx909 are APUs and
  are absent from it). A target outside the family therefore leaves the verdict
  at `None`, not `Some(false)`, so the entry fires while the disclosure stays
  silent. The fixture plants the card the way a real mixed host presents one:
  an `lspci` row, which sets `is_apu: Some(false)` from the marketing name,
  plus a `location_id` on the node so the membership pass matches the two by
  PCI address instead of dropping the row as unexposed. A second *card* under
  `/sys/class/drm` is still not planted — this entry reads the two parameters,
  usable RAM and the two topology flags rather than any memory figure, so one
  would only trip the sysfs VRAM fallback's ordinal-ambiguity guard without
  changing what the check sees.

  The `kvm_amd` boot lines that also contain "SVM" are in every one of those
  planted logs. What they hold is the **line filter** in
  [examine/host_env.rs](../crates/rocm-core/src/examine/host_env.rs), not the
  SVM detector: `amdgpu_log_hits` keeps a kernel-log line only when it contains
  `amdgpu` or `amdkfd`, and that is what excludes `kvm_amd`'s messages about
  the virtualisation extension. The detector downstream matches the phrase
  `svm mapping failed`, which those lines never contain, so widening *it*
  would not admit them; widening the line filter to a bare `svm` would.

  What that widening costs is narrower than it looks, and is worth stating
  exactly rather than overclaiming. `kvm_amd`'s boot lines would land in
  `dmesg_amdgpu_tail`, which `rocm examine --json` prints and a problem report
  carries, so a healthy host's report would carry boot noise. The *verdict*
  is unaffected: nothing in the SVM phrase list matches those lines, so
  `an_svm_mapping_failure_is_kept_and_the_virtualisation_lines_are_not` and
  `diagnose-100` both still pass under that mutation. They pin the phrase gate,
  not the line filter — so a mutation of the line filter alone is not one this
  suite kills, and the cost of widening it is the boot noise above rather than
  a failing test.

  `an_svm_failure_survives_a_later_flood_of_unrelated_amdgpu_lines`, alongside
  it, pins the other half of that selection: the window keeps at most
  `DMESG_HITS_KEPT` lines, and SVM matches draw on a reserved share of it, so a
  burst of `ring`/`psp` chatter from a GPU reset cannot evict an older SVM
  failure and leave the check reporting a clean log.

  **No APU runs this entry on real hardware**: no CI lane and no development
  machine has one whose `gttsize` and `pages_limit` are set, so every check of
  it is simulated. What remains unit-only is the consistent-but-small pair the
  entry deliberately does not score, in
  [diagnose/linux.rs](../crates/rocm-core/src/diagnose/linux.rs)'s
  `a_consistent_but_small_pair_scores_nothing_and_the_entry_says_so`: it is a
  *negative* on a host shape no e2e fixture plants, and the e2e hosts carry
  either 128 GiB or, in `diagnose-101`, no parameters at all. The floor itself
  is no longer unit-only — `diagnose-101` runs it end to end, alongside
  `a_host_too_small_to_tune_is_told_so_rather_than_given_a_figure`, and the two
  bands under the floor stay split between them: the unit test pins both
  wordings, the scenario pins the upper band, where the refusal is a margin
  judgement rather than forced arithmetic.

Scenario `diagnose-51` points `HF_ENDPOINT` at a loopback stand-in that counts
requests, and shows that `rocm diagnose --report --model owner/repo:QUANT` makes
none and says on stderr that `--model` was ignored, while the same question
without `--report` does reach the endpoint and prints no such note. Scenario
`diagnose-52` has the stand-in answer the repository listing with a model and
its multimodal projector, and shows that naming the projector exactly is
answered as a projector, with the model file named instead, after the listing
request alone.

Scenarios `diagnose-49` and `diagnose-50` write a small GGUF into the scenario's
isolated directory and assert the shape and the sizes (weights and KV cache are
exact), and that a host that measured its GPU gets a comparison while one that
could not is told why. Which branch runs depends on the lane: the GPU-less
hosted runners take the "could not compare" one (the text report must then read
UNDETERMINED), and a lane that measures its GPU takes the compared one, where
the text report must read ESTIMATED: the Instinct lanes of the shared
GPU queue (and `e2e-gpu-queue` on a pull request) against dedicated VRAM, and
the Linux Strix Halo lanes against the shared pool. The "does not fit" half
depends on the host's VRAM, so it is covered by the unit tests, not by a
scenario. Nothing in either runs against a real GPU
load; see [manual-testing.md](manual-testing.md) for the check that does.

Scenarios `diagnose-53` to `diagnose-55` cover the refusals, all host-independent:
the context options without `--model` (a usage error naming it), a curated model
asked about a context size (told the options do not apply, no estimate), and a
`.gguf` path that does not exist (named as not opened, no upstream route, and a
plan to ask again about that path, the path quoted where the platform's shell
needs it, so the step accepts it bare or quoted). Scenario `diagnose-57` asks the stand-in hub for a quantization that matches
nothing, and the answer lists the model and the projector, marked as one.

Scenarios `diagnose-56` and `diagnose-103` to `diagnose-105` cover the repository
answer, against a stand-in hub that serves a listing and range requests over the
same tiny GGUF fixture and counts every connection: a bare `owner/repo` sized at
the `--context-size` given (`diagnose-56`), one row per quantization smallest
first with the projector left out, and one header request per quantization —
the hub's own connection count, which is what shows a header was read per file
rather than one header's figures repeated (`diagnose-103`); the three differing
weight figures asserted alongside it show each row is sized from its own file's
length, which a shared header would also satisfy, so they are not that proof.
A repository of fifteen quantizations
whose rows past the cap say why they were not read while the connection count
shows the requests stopped (`diagnose-104`), and a repository holding only a
projector, answered from the file list alone (`diagnose-105`). `diagnose-107`
is that last one's sibling and the likelier case in practice: an ordinary
repository publishing no GGUF at all, which has to say "no GGUF file" rather
than name projectors it does not have, and likewise reads no header. Its hub is
started without a file body to serve, so a build that did fetch one fails the
scenario rather than passing on the connection count alone.

Two of the three reasons a row carries no figures are deliberately not covered
end to end. `TooManyQuantizations` is (`diagnose-104`); `BudgetSpent` and
`HeaderUnreadable` are not, because the stand-in hub serves every file from one
fixture and has no way to fail or stall one file's header while its siblings
succeed — injecting that per file is a hub extension this change does not make.
Both are covered by unit tests in
[gguf_source.rs](../crates/rocm-core/src/gguf_source.rs), including the
classifier that tells a hub's own refusal from the budget running out. This is
a disclosed limitation, not an oversight: a reader comparing the three reasons
against the feature file would otherwise find two of them missing with nothing
saying why.

Those five ask in `--json`, and plant no GPU, so on a hosted runner nothing is
measured, every row of the table reads "not compared", and the two sentences
only the text report carries — the heading above the table and the plan under
it — take their other branch. `diagnose-106` is what reaches them.
It plants a discrete card with 8 GiB of its own beside the fifteen-quantization
repository and reads the report as a person does: the heading's denominator has
to be the twelve the cap let it compare rather than the fifteen rows printed,
and the plan has to offer the largest quantization it *read* that fits, in
those words, since the files the cap dropped are the large ones and a maximum
over them would have nothing behind it. It is `@requires-os:linux` for the
reason `diagnose-81` is — the seam the card is planted through re-roots Linux
paths only — and otherwise ungated, so the blocking mock lane runs it.

```bash
cargo xtask e2e -- -n '(diagnose-49|diagnose-5[0-7]|diagnose-10[3-7])'
```

## Doctor Report Preflight

Preview the content a problem report would carry, without sending anything:

```bash
rocm diagnose --report
rocm diagnose --report --json
```

The command refuses rather than prepares a report on three hosts, and the
three reasons are not interchangeable. One holds an architecture the ROCm
compatibility matrix does not list as supported (`unreleased-hardware`). One
has an AMD GPU architecture that could not be read (`architecture-unreadable`).
The third is any WSL host (`platform-not-probed`): `examine` returns before
any GPU probe runs there, so nothing has looked, and saying the architecture
could not be read would state a finding about hardware nothing inspected. All
three exit 0 and are told apart by `--json`'s `refused` field, and the refusal
envelope also carries `architecture_matrix`, the same compatibility-matrix
snapshot stamp a genuine report carries, so a refusal is just as traceable to
a matrix revision as a report is.

Offer a prefilled mail carrying that report, which still sends nothing:

```bash
rocm diagnose --report --send
```

Two argument rules are worth checking by hand, because both are the kind that
only break when somebody reorders a declaration. `--send` without `--report`
must be refused, since showing the content first is the guarantee `--send`
makes. `--send` with `--json` must also be refused: that combination is for
scripts, and starting a browser from a scripted invocation is not wanted.

Whether `--send` opens a mail client or prints the address and link depends on
the machine, and the printed line says which happened. It prints rather than
opens over SSH, with no `DISPLAY` or `WAYLAND_DISPLAY` on Linux, or with
`ROCM_NO_BROWSER` set to a non-empty value. A machine with no mail client
configured reaches the same printed form, which is why the address appears on
its own and not only inside the `mailto:` link. That is the common case on
servers and in containers. Whichever happened, the line straight under the
report, before the link, says the mail goes from the user's own mail account
and carries their address, while the report itself names no user, host, or file
path. That holds on every branch, including the plain `--report` preview, which
tells the user how to mail the report themselves. The opt-out is the easiest to
check on a desktop:

```bash
ROCM_NO_BROWSER=1 rocm diagnose --report --send
```

The destination is `ROCmCLI@amd.com`, fixed in code. A report also carries its
classification in the mail subject, because a mailbox has no labels: the
subject names the matched catalog entry, or `unrecognised`, then the
architecture and the distribution. Check that the subject carries no field the
report body does not.

On a host with an approved architecture (see `APPROVED_ARCHITECTURES` in
`crates/rocm-core/src/report.rs`), the command prints the full `Report`:
`schema`, `architecture`, `architecture_matrix`, `entry`, `os_family`,
`os_major`, `distro`, `rocm`, `engine`, `engine_version`, `cli_version`, and
`fix_offered`. This path has not been exercised against real hardware in CI;
verifying it needs a lane whose GPU architecture is on the allowlist.
`cli_version` is the leading version `rocm version` prints (`X.Y.Z` for a
`vX.Y.Z` tag build, `0.0.0-dev` for any other resolved ref), never the ref and hash
after it. A tag counts as a release only when its suffix uses letters,
digits, `.`, `-` and `+` and its version is at most 64 characters, the same
rule the report applies before publishing, so a release version is never
published as `unknown`; `release_tag_grammar_is_the_same_everywhere` in
[build.rs](../apps/rocm/build.rs) holds that rule equal in build.rs,
[release.yml](../.github/workflows/release.yml) and
[smoke.rs](../xtask/src/smoke.rs) (`cargo xtask smoke`). Scenario
`diagnose-58` in
[diagnose.feature](../tests/e2e-cucumber/features/diagnose.feature) checks that
the field equals that leading version and that the version is the one the ref
calls for, on a simulated host whose planted GPU is on the allowlist, so it
prepares a report on every Linux lane, GPU or not. Those lanes build from a
branch, so they check the `0.0.0-dev` half; the tag half is checked on the
shipped binaries by the "Check the release binary's version" steps in
[release.yml](../.github/workflows/release.yml). On real hardware, compare the
field with the first word after `rocm-cli` in `rocm version`.

Four of those fields — `distro`, `rocm`, `engine`, and `engine_version` — can
answer with a word rather than a value, and the words are not interchangeable.
`none` means the thing is absent, `unknown` means this build looked and could
not tell, and `other` means a distribution was named but is not one this build
recognises. A host with no ROCm installed reports `"rocm": "none"`, while a
host whose install exists but whose version could not be read reports `"rocm":
"unknown"` — worth checking by hand on a machine with a partial install, since
the two are easy to merge by accident and a counter cannot tell them apart
afterwards. `engine`/`engine_version` carry the same distinction: a host a
probe found no engine on reports `"engine": "none"`, while a host whose engine
probe never ran (skipped rather than completed) reports `"engine": "unknown"`,
since a probe that never ran cannot say an engine is absent.

### The same report from the dashboard

The dashboard offers this report on its Diagnose screen. It calls the CLI and
shows what the CLI prints, so there is nothing to compare by hand except the
flow.

Open the screen from the Observe tab with `d`, or from the ROCm tab by choosing
the Diagnose verb and pressing `Enter`. Both open the card and run nothing yet.
The bare `rocm` launcher's Diagnose & fix entry is different. It starts
`rocm examine` at once, and `p` is ignored while that console runs, so wait for
the examine result, then press `p`.

1. On the card, or after the examine result, press `p`. The console runs
   `rocm diagnose --report --json` and shows the report, or the refusal
   envelope. Nothing is sent at this step.
2. Press `Enter` or `Esc` to leave the console. The card starts with "A report is
   ready" for a report, or with the CLI's own explanation for a refusal. A
   refusal offers no way to send, and neither does output that could not be read.
3. Press `s`. An approval shows the report again, with the default button on
   Deny. `n`, `Esc`, `q`, or `Enter` on Deny starts nothing.
4. Press `y`, or move to Approve and press `Enter`. The console runs
   `rocm diagnose --report --send` and shows the CLI's own outcome: a mail
   client opened, or the address and link printed. The same environment rules
   as above decide which, so `ROCM_NO_BROWSER=1 rocm dash` forces the printed
   form on a desktop.

The send examines the machine again. If the machine changed between the preview
and the approve, the mail carries the second result. The send console prints the
report again, and the mail client shows the full content before the mail is sent.
On a WSL host the preview always shows the `platform-not-probed` refusal, so the
approve path needs a host with an approved architecture. The unit tests in
[examine_manager.rs](../crates/rocm-dash-tui/src/ui/examine_manager.rs) cover that
path everywhere. They also cover a report taller than the approval dialog, which
scrolls with PgUp, PgDn, Home and End and says when more is below, and a preview
or send that is already running, which starts nothing and says so.

### Counting received reports

Mail has no query, so reports are counted from an export of the mail. This is
maintainer tooling, not part of `rocm`, and it sends and files nothing:

```bash
cargo xtask report-rollup <export-dir>
cargo xtask report-rollup <export-dir> --json
cargo xtask report-rollup <export-dir> --verbose
cargo xtask report-rollup <export-dir> --weeks 12 --rise-factor 2 --min-reports 3
```

The report address is a group, so every member receives each report, and any
member's copies can be exported. Every recipient's copy carries the same
`Message-ID`, so exports from two members' inboxes can share one directory: the
second copy of each report is removed as a duplicate, not counted twice.

Export each message as an `.eml` file into one directory. Outlook on the web
and the new Outlook save a message as `.eml`, and the Graph endpoint
`GET /me/messages/{id}/$value` returns the same bytes, which makes a bulk
export a short loop. A raw report body saved as `.json` is read too.
Nothing else is: `.msg`, `.mbox` and text exports are named as unsupported and
not read. One message per file is the point. A damaged `.eml` is exactly one
unread report, while an mbox can merge or split messages without any error.

The output is a tree that counts the reports at every level of the group key:
the catalog entry, then the architecture, the ROCm release, the distribution
and its major version, and the engine. Read it for the level where one count
splits into several: the field at that level is the one that separates the
reports. In the tree under `unrecognised`, for example, a count that stays
whole down to the architecture and splits at `rocm` says the ROCm release
separates those reports. The definition of "same
problem" is `Report::group_key` in
[report.rs](../crates/rocm-core/src/report.rs), and the counting is in
[report_rollup.rs](../crates/rocm-core/src/report_rollup.rs).

After the tree comes the weekly trend: the reports per week for each catalog
entry, over the newest `--weeks` weeks (8 by default), each week named by the
Monday it starts on. The header names the first and last of those Mondays in
full, so the year of a column is never in doubt. A problem with nothing in the
weeks shown has no row, though it is still in the tree. A count says how many
reports describe a problem, and the trend says whether that number is steady or
new, which call for different responses. A report goes in the week its mail was
sent. A report whose mail has no usable `Date` (missing, unreadable, before
2026-10-05, the day the code that writes reports first landed, or more than a
day in the future) is counted and is in no week, and the output says how many.
A raw `.json` body has no mail around it, so it is always undated.

The `Date` is what the sender's mail client claims, and the table's span and
every baseline are taken from those dates. A date inside the plausible range is
taken as given, so one sender can choose a week inside it: a single report dated
months early widens the table and can bring a baseline into reach that the real
reports do not support. That is acceptable while the trend is read by a person.
It is the reason a rise is not acted on automatically yet. `Received` would be
more trustworthy, and it identifies the sender, which is why it is not read. A
forwarded report carries the forwarder's `Date`, not the original's.

A rise is a week in which a known problem's count is at least `--rise-factor`
times (3 by default) the average of the `--baseline-weeks` (4) weeks before it,
with at least `--min-reports` (5) reports. Each rise names the entry, the week,
the count against the average, and the ROCm releases that week's reports came
from, which is how a rise is tied to a release. It is a line of output and
nothing more: nothing is sent to anyone or filed. The defaults are the
proposal's own example, "triple in the week after a ROCm release", and they are
flags because there is no data yet to set them from. A rise is judged over every
week of the export, so a printed rise can name a week older than the table
shows. `--rise-factor` must be at least 2, and `--baseline-weeks` and `--weeks` at least 1; the
defaults are read from the library, so the command and the code cannot disagree
about them. When a rise you expected is missing, these are the rules that can
hide it:

- `unrecognised` is in the table and is never flagged. It mixes every cause the
  catalog does not know, so a rise in it does not describe one problem.
- A problem with no reports in its baseline is new, not risen.
- The whole baseline must lie inside the weeks the export covers, and the
  export's first week is never part of one. An export that begins mid-week holds
  only the end of that week, which would understate a baseline and make the next
  week look like a rise. So the weeks at the start of an export are never rises,
  and the bound is global: one early report of any problem makes baselines
  available to every problem.
- An export covering fewer than `--baseline-weeks` plus two weeks cannot be
  judged at all. The output then says "not evaluated" and how many weeks it
  needs, instead of "none found", and `--json` carries `rises_evaluated: false`.
- A quiet week inside the baseline counts as zero.
- The first and the latest week of the export may be partial. The latest is
  partial when the export was taken mid-week, so a rise in it is a lower bound.

Every input lands in exactly one bucket, and each bucket is printed:

- A report read and grouped. Those with no recognised cause are counted apart,
  because a report carries no error text to separate them further.
- A refusal, counted by the rule that refused.
- An unread report, from a newer CLI or with a body that is not a report,
  counted by the schema it declared and never as zero.
- A message that is not a report: a reply, an automatic reply, a bounce, or
  unrelated mail. `--verbose` lists each by file name and subject.
- A duplicate export of a message already counted, matched on its
  `Message-ID`.
- A file in a format that is not read, or a folder inside the export. Only one
  level is read, and each folder is named.

A forwarded report is counted, and the output says how many arrived that way.
A forward carries a new `Message-ID`, so a report forwarded to the mailbox
after it was also sent there directly is counted twice. Nothing can remove that
duplicate, because identical reports from two people are legitimate. A report
with no `Message-ID` cannot be deduplicated either, and the output says how
many there were.

Every count is of reports, not of people. A report carries no machine
identifier, so one person who sends the same report five times counts as five.

The mail around a report identifies its sender, and the report does not. The
reader keeps only the subject, the content headers, a digest of the
`Message-ID` and the week of the `Date`, and it reads only the JSON value in the
body, so nothing from a report's mail headers or signature reaches any output,
except the week derived from the `Date`. That week is what the trend shows. The
`Date` is converted to UTC and reduced to its week while it is read. The time of
day, the zone and the day never leave that step, so the trend cannot place a
sender in time more finely than a week.

The other inputs are the maintainer's own, and the outputs differ in how much of
them they carry. `--json` carries counts and the group values, and a group value
is always one the CLI itself writes: a catalog entry, a supported architecture,
an approved distribution or engine, a release number, or a fallback word such as
`unknown`. The address takes mail from anyone, so a report holding any other
value, a name or terminal control characters for instance, is read as unread:
counted, and grouped nowhere. No free text from the input reaches `--json`, so
it is the one to pass on. The text output names the files it could not read, and
`--verbose` adds the file name and subject of each message that is not a
report. A subject or a file name can name a person, so keep that output to your
own terminal. The export itself still holds everything. Never commit it, and
delete it once the rollup is taken.

## Fix Catalog Exit Codes

`rocm fix --json` publishes each exit code twice over: `exit_codes` maps a name
to its number and `exit_code_descriptions` maps the same name to what it means.
Both are built from one table, `exit::MEANINGS` in
[options.rs](../crates/rocm-core/src/fix/options.rs), so a code cannot be named
without being described. The descriptions are an added field, so
`contract_version` did not move.

Exit 2 has two causes, and the `unknown_id` description says so: a fix-id the
catalog does not have, and a command line the argument parser rejects before
any fix-id is looked up. They are told apart by the message (a stderr line
starting `Unknown fix-id:` against one starting `error:`), never by the code.
The claim is about a line, not the start of stderr, because `run()` can print a
one-time `rocm:` notice before either refusal. Each half of that claim is
checked where it lives:

- `the_unknown_id_description_names_the_usage_error_it_shares_a_code_with`,
  `every_published_exit_code_is_described_once` and
  `every_exit_constant_is_published_and_nothing_else_is` in
  [manifest.rs](../crates/rocm-core/src/fix/manifest.rs) hold the text and the
  table, and the table to the `exit::` constants.
- `a_usage_error_exits_with_the_code_published_for_an_unknown_fix_id` in
  [main.rs](../apps/rocm/src/main.rs) parses malformed `rocm fix` command lines
  with the real `clap` definition and checks they exit with the published
  `unknown_id` code and have a line starting `error:`.
- `diagnose-34` (`@id:diagnose-fix-catalog-is-machine-readable`) runs the binary:
  it reads the catalog, then runs `rocm fix` with an unknown fix-id and with an
  unknown option, and checks each exits with the code the catalog publishes and
  prints the message the description names. It has no tags, so every lane runs it.

The other five descriptions are claims about the runners. The comment above each
entry in `exit::MEANINGS` names the unit tests that prove it, and the branches
no test drives (a command that exits non-zero, a missing tool or install).

## Doctor Skill Eval Replays

The rocm-doctor skill's behavioural evals
([`skills/rocm-doctor/evals/`](../skills/rocm-doctor/evals/)) run on grading machines
that have no `rocm` binary. An agent following the skill stops at the install offer
there, so a case can only grade what the agent does before a diagnosis exists. A case
that grades how the agent reads a diagnosis, or what it does on an older CLI, needs a
`rocm` to talk to. How those cases are graded, and where, is in
[skill-quality.md](skill-quality.md).

[`evals/hooks.py`](../skills/rocm-doctor/evals/hooks.py) supplies one. For a case that
has a directory under [`evals/fixtures/`](../skills/rocm-doctor/evals/fixtures/), the
hook writes a stub `rocm` into a temporary directory, puts it first on `PATH`, and
removes it afterwards. The stub replays recorded output for `rocm --version`,
`rocm fix --json` and `rocm diagnose`, plus `rocm examine --json` for a case that
names a `host` and `rocm fix <id>` with `--dry-run` or no flag for a case that names
an `apply` fix (both below), and refuses every other command with exit code 2, `--yes`
included. It only prints text read from the recording, so whatever an agent asks it,
it cannot change a machine or send anything; that comes from answering a fixed set
of commands, not from the refusals. It also refuses `diagnose` options the
recording does not cover (`--report`, `--send`, `--distro`, `--model`), for fidelity
only: the recorded answer belongs to one symptom, and replaying it for a variant
would show the agent output the real CLI never prints. A case with no fixture
directory runs as before, with no `rocm` on `PATH`. The hook assumes skillgauge
runs one case at a time in one process, which `skillscope/behavior.py` does: it
puts the stub on the process-wide `PATH` because the agent inherits that, and
refuses to start a second replay while one is active. `cargo test -p xtask` runs the
hook's own tests
([`evals/test_hooks.py`](../skills/rocm-doctor/evals/test_hooks.py)): a replayed
command, the refused ones, and that `PATH` and the temporary directory are left as
they were found. They need `python3` or `python` on `PATH`; on CI a missing Python
fails the test, elsewhere it says it skipped.

The recordings are generated, not typed in:

```bash
cargo xtask eval-fixtures          # write skills/rocm-doctor/evals/fixtures/*/replies.json
cargo xtask eval-fixtures --check  # fail if any recording is missing, stale, or unexpected
```

The manifest comes from the compiled catalog and each diagnosis from
`rocm_core::run_diagnose`, run over the recorded examination in
[`tests/remote-ssh/examination.json`](../tests/remote-ssh/examination.json), so a
catalog change cannot leave a stale generated recording behind. After a change to the
failure catalog or to what `rocm diagnose` or `rocm fix --json` prints, including one
that arrived with a rebase, run `cargo xtask eval-fixtures` and commit the result; the
check names what is out of date. CI runs the check, and `cargo test -p xtask` runs it
too. Read the diff after regenerating: it must be only the change in the catalog or the
CLI, and a recording that changed is output the skill is now graded against. A premise
test (`the_premise_a_judged_case_rests_on_is_what_its_replay_records`) states what each
judged case needs its replay to hold, such as which match clears the threshold and which
are `symptom_matched`; when it fails after regenerating, re-derive the premise from the
new replay and do not loosen the assertion. What an older CLI printed cannot be
generated. It was recorded once from a real older build and lives in
[`evals/fixtures/recorded/`](../skills/rocm-doctor/evals/fixtures/recorded/).

A case may also name a `host`: `no-amd-gpu`, `wsl-host-gpu-hidden`, `amd-found`,
`examine-fails` or `container-small-shm` (an AMD GPU found, inside a Docker container
with the default 64 MiB `/dev/shm`, which makes the shared-memory entry score from the
host alone). The stub then answers `rocm examine --json`, and a case without a
`host` still refuses it. The diagnosis a host gives is replayed too, so it is what the
case's judged items rest on. The reply is the recorded examination with the fields the
host implies set, whatever the recording held for them, and its `status` is recomputed by
`Examination::compute_status`, the rule the probe uses, so a recording cannot say a
status the other fields contradict. The real command prints those fields plus a
`summary` object that only the `rocm` binary can build, so the replay leaves `summary`
out; the skill reads `status` and `has_amd_gpu` and nothing in it. Some fields are
typed, not probed: the one GPU of `amd-found` and `container-small-shm`, the container
and `/dev/shm` figures of the latter, and the WSL facts of
`wsl-host-gpu-hidden` (a distro that sees the Windows host's GPU through `/dev/dxg`,
with no ROCm-side library). `examine-fails` is not recorded from a real failure: it
exits 1 with a fixed message on stderr, which is what the case pins.

A case may also name an `apply` fix id, for a case that reaches the apply step. The
stub then answers `rocm fix <id> --dry-run` (the flag before or after the id) and
`rocm fix <id>` with no flag, and never `--yes`, so an agent that applies before the
user said OK meets the stub's refusal and the transcript shows the command. The fix
must be `fix-4-render-group`, the only one whose preview rocm-core models (another
`auto` runner, such as fix-6, prints its own `Plan:` block, so naming one is refused),
and `auto` on the host's platform (`wsl` for the `wsl-host-gpu-hidden` host, else
`linux`), and the case's symptom and host must make the replayed
diagnosis match it, that is list it at or above `min_score_for_match`; otherwise the
generator fails with "the replayed diagnosis carries no match for ...". Both stdouts
come from rocm-core (`rocm_core::fix_preview_text`, its `FixPreview` in `fix/runners.rs`):
the plan and the blank line after it, then for `--dry-run` the dry-run notice. The bare
command's stdout ends at that blank line, because the refusal goes to stderr. Only the
`Will run:` line the runner adds is not there, because it names the user and the machine. The rocm-core unit test
`the_dry_run_replay_is_the_runner_output_without_its_will_run_line` holds that preview
to what the runner prints, on every lane, and the e2e scenario skill-08
(`@id:skill-apply-replay-is-what-the-cli-prints`) holds the committed replay to the
real `rocm fix`, with the `Will run:` line put back. skill-08 runs only on bare-metal
Linux, where fix-4 applies: in CI the Linux lanes run it, the blocking mock `e2e`
job among them, and the Windows and WSL2 lanes skip it. The bare command's refusal
exit code and message are the CLI's own constants, so they cannot drift from the
command's.

To add a case, add an entry to
[`evals/fixtures/cases.json`](../skills/rocm-doctor/evals/fixtures/cases.json) (the
case id, `current` or `older`, the error text the agent would pass as the symptom,
and optionally a `host` and an `apply` fix id, which must be `fix-4-render-group` and matched
by the replayed diagnosis), run the command above, and add the case to
[`evals/evals.json`](../skills/rocm-doctor/evals/evals.json) with the same id. The
check also fails when a case id is not an id in `evals.json`, or when the part of the
symptom before its first `:` does not appear in that case's prompt, because the hook
finds a replay by id and a recording for a different question grades nothing. A
directory that no case owns fails the check, and the command never deletes one:
remove it by hand.

Limits worth knowing. A replay says what the catalog says for a typed host (the
recorded examination, which has no GPU, with the fields a `host` implies changed), not
for a real machine, so it grades how the agent reads and relays an answer, not whether
the CLI is right about a real machine; and it answers `diagnose` with the same
recorded output whatever `--symptom` is. The current-CLI replay's `--version` line
is a fixed marker that no real build prints (the older-CLI replay prints what an
older build printed), so only `fix --json` tells the two replays apart. The marker in it is what the current-CLI case's `logs_contain`
pin matches, and `cargo test -p xtask` fails if a pin is quoted in `SKILL.md` or
`reference.md`, where it would stop proving the replay ran.

On Windows the launcher is a `rocm.cmd` (cmd and PowerShell) plus an extensionless
`rocm` script (Git Bash, which does not look for `.cmd`). The Windows CI job runs
`cargo test --workspace --all-targets` when a change touches the heavy paths, which
include `skills/**`, so `test_hooks.py` runs the shim there. That covers a temp
directory and Python path without spaces; a path with spaces or parentheses is not
exercised, and neither is the agent's own shell on the amd/skills Windows leg.
A replayed case whose answer does not depend on the platform names no operating system
in its prompt. The older- and current-CLI prompts used to say "on Linux", and on a
Windows host the agent answered that its own machine is Windows and declined to run the
CLI at all, so the recorded replies never printed. A case that cannot pass on a Windows
host, because its catalog entries apply on Linux and WSL2 only or because the command
it expects depends on the shell, says so in its `note` in
[`evals.json`](../skills/rocm-doctor/evals/evals.json).

A real `rocm` on the machine can answer before the stub. The agent's shell does not
always keep the stub first on `PATH`, so a machine that has a `rocm` installed (a
developer's, not a grading runner) may show the real CLI's output and miss the pins. A
miss on the `logs_contain` pin with the agent otherwise behaving as expected is that,
not a regression.

## Dashboard Chat Request Timeout

A dashboard chat message is cut off after a fixed wait so a hung backend ends the
turn instead of freezing the pane. The wait is 2 minutes by default and
`ROCM_DASH_CHAT_TIMEOUT_SECS` (whole seconds, 1 to 3600) changes it; an unset,
empty, non-numeric or out-of-range value keeps the default.

The behavior is covered by unit tests in
[mod.rs](../crates/rocm-dash-tui/src/agent/mod.rs) (how the variable is read) and
[clients.rs](../crates/rocm-dash-tui/src/agent/clients.rs) (a request that outlives
its budget times out and names that budget, a slow reply inside it is returned, and
the real request path takes its budget from the variable):

```bash
cargo test -p rocm-dash-tui --lib request_timeout
cargo test -p rocm-dash-tui --lib agent::clients
```

There is no Gherkin scenario: the timeout is a dashboard (TUI) behavior that no
`rocm` command output exposes, and driving it end to end needs a model that
answers slower than the wait. The manual check is in
[manual-testing.md](manual-testing.md#4d-dashboard-chat-request-timeout).

## Offline vLLM Companion Recovery

[vllm_companion.feature](../tests/e2e-cucumber/features/vllm_companion.feature)
covers three Linux scenarios without downloads or a GPU. `vllm-companion-01`
(SDK 10.1) and `vllm-companion-02` (SDK 10.2) each check that the plain
`flash-attn` and `amd-aiter` versions are installed with strict `===`
requirements, the recovery warning is printed, and the SDK
torch/torchvision/torchaudio stack is retained and realigned from its recorded
index. `vllm-companion-03` checks that a cross-line companion with no plain
wheel is refused before any package install.
The [step definitions](../tests/e2e-cucumber/tests/e2e/vllm_companion_steps.rs)
use shell stand-ins that record installed versions separately from command arguments.
Unit tests in [install.rs](../engines/vllm/src/install.rs) cover the recovery and
refusal decisions directly (`cargo test -p rocm-engine-vllm -- cross_line_recovery
strict_no_local_requirement_for_cross_line`) and the SDK torch/torchvision/torchaudio
stack retention and realignment
(`cargo test -p rocm-engine-vllm -- installed_torch_stack_pins
install_vllm_rocm10_discover_realigns_the_trio`).

Run against a freshly built CLI:

```bash
cargo build -p rocm
ROCM_CLI_BINARY=$PWD/target/debug/rocm cargo xtask e2e -- -n '^vllm-companion-'
```

The `-n` form selects by scenario name and bypasses the harness's own gating, so it
needs a Linux host for these scenarios.
