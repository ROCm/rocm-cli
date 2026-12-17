<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

---
name: rocm-cli-oss-contribution
description: Safe, high-quality contribution workflow for upstream-facing work in rocm-cli. Activate before any upstream PR, issue, review reply, public fork push, or other external-facing GitHub action.
allowed-tools: Bash(git:*), Bash(gh:*), Bash(cargo:*), Bash(python:*), Bash(make:*), Read, Grep, Glob, Edit, Write
---

# AGENTS: Safe OSS Contribution Workflow For rocm-cli

Use this workflow for any upstream-facing work — PRs, issues, review replies, or public-fork branches — in this or any other public repository.
This is a blocking requirement before upstream-facing activity.

## 0) Activation And Scope

Activate this workflow before any of these actions:

- opening or editing an upstream PR
- opening or editing an upstream issue
- posting or editing an upstream comment or review reply
- pushing a branch intended for upstream

This workflow adds OSS safety and verification guardrails on top of normal dev flow.

## 1) Core Operating Rules

- Solve the reported problem, not an adjacent symptom.
- Be explicit about what is verified versus assumed.
- Never silently skip verification; if a check you are expected to run cannot run, state it clearly (§8 says which those are).
- Surface options and tradeoffs when multiple approaches are valid.
- Require explicit user approval for high-blast-radius actions:
  - force-pushes
  - opening/closing/merging PRs
  - public comments/review replies
  - changes to shared or public state
- Before proposing or executing a force-push, check the PR's live review/approval state — not just the user's go-ahead for the push itself:
  - query `gh pr view {pr} --repo OWNER/REPO --json reviews,reviewDecision` and check both fields, since `reviewDecision` alone can read `REVIEW_REQUIRED` even while a reviewer already holds a standing `APPROVED` or `CHANGES_REQUESTED` review
  - if either field shows a current reviewer opinion, flag it when asking the user for that force-push approval
  - whether the push itself dismisses an existing review depends on this repo's branch-protection or ruleset settings, not on which commit the review targeted — don't try to compute that yourself, and flag it anyway when unsure

## 2) Company Identity Required, Internal Content Forbidden

Identity requirements stay intact:

- use your employer's author/committer identity (when required)
- include DCO sign-off (`git commit -s`)
- keep commit signing enabled when configured; do not bypass with `--no-gpg-sign`, `-n`, or `--no-verify`

Signing and sign-off are **enforced** by the hooks and CI, not just policy:
[docs/commit-signatures.md](docs/commit-signatures.md) says how to set up signing and
register the key on GitHub, and [`.pre-commit-config.yaml`](.pre-commit-config.yaml) and
the `commit-signatures` job in [`ci.yml`](.github/workflows/ci.yml) run the checks.

Content restrictions for upstream surfaces:

- do not include internal/proprietary names, aliases, URLs, hostnames, gateways, cluster names, or registry paths
- do not include links to internal tracking systems or unrelated internal usernames
- bare Jira/EAI-style ticket IDs (e.g. `EAI-1234`) are permitted anywhere this rule applies; do not flag them
- apply this rule to PR titles/bodies, issue text, comments, review replies, commit messages, branch names, code comments, fixtures, and logs

Use neutral external framing (for example: "backend" or "gateway") rather than internal or vendor-specific ownership phrasing.

Leak scan before each upstream push/PR/comment batch:

```bash
INTERNAL_KEYWORDS_PATTERN='internal|confidential|proprietary|private|jira|confluence|\.corp|\.internal'
git diff <upstream-base>..HEAD \
  | grep -inE "$INTERNAL_KEYWORDS_PATTERN" \
  && echo "REVIEW each hit" || echo "diff clean"
```

This default pattern is intentionally generic so the workflow runs as-is. Refine `INTERNAL_KEYWORDS_PATTERN` with your organization's internal names and systems. Also manually review non-diff text surfaces (PR body, comments, issue text, branch name).

## 3) Reproduce First, Then Fix The Actual Issue

- reproduce the reported issue before claiming root cause or fix
- verify that the same reproduction passes after the change
- test boundary paths (non-default config, larger inputs, alternate trigger paths)
- do not relabel an adjacent improvement as "the fix" if the original repro still fails

Every bug fix ships with a regression test in the same change:

- test fails before fix and passes after fix
- choose unit/integration/e2e level based on where the bug lives
- if an e2e cannot run in default CI, state the gap in PR text and cover at another CI level

**User-observable behavior needs a scenario, not only a unit test.** This applies to
features as well as fixes. If the change alters what a user of the CLI can observe —
command output, exit codes, files or paths the CLI creates, or which runtime/engine it
selects — then that behavior must be covered by a Gherkin scenario in
`tests/e2e-cucumber/features/`, adding or updating the scenario and its step
definitions when no existing scenario already covers it:

- a unit test asserting the internal helper does NOT discharge this; it proves the
  function, not the behavior
- if a scenario for the behavior already exists, say in the PR text which `@id:` it is
  and that the change makes it pass — do not silently rely on it
- if the scenario can only run on a gated lane (`@requires-gpu`, `@nightly`), say so in
  the PR text and name the lane that will exercise it; moving an existing scenario out of
  an e2e run that gates a merge and onto such a lane is justified as §8 says
- purely internal changes (refactors, CI plumbing, docs) do not need one; say why in the
  PR text rather than leaving it unexplained

Run the scenarios with `cargo xtask e2e` (§8).

**A message about the CLI's own behavior is asserted together with the behavior.** When a
change adds or edits a line the CLI prints about what it just did, what it will do next,
or what the user must do to recover, the covering test asserts the message *and* the
resulting state in the same test. Three shapes need this:

- claims of an outcome ("this becomes the active default runtime", "nothing was saved")
- remediation advice naming a command — the named command must exist, accept those flags,
  and actually clear the condition that printed it
- promises that something will *not* happen ("no driver commands will be executed",
  "never stops servers automatically"), which no happy-path test exercises

A test that only pins the wording certifies the string, not the truth of it, and a pin
over a false claim holds the claim in place. Where the text genuinely has to be pinned on
its own, the assertion carries a comment naming the test that proves the behavior — see
`setup_reset_cli_output_is_plain_and_persists_first_time_prompt` in [`apps/rocm/src/setup_cmd.rs`](apps/rocm/src/setup_cmd.rs),
which pins the onboarding line and points at
`startup_focus_gate_only_opens_onboarding_for_explicit_setup_focus` for the behavior
itself.

The message and the code it describes are usually in different functions and often
different files, so nothing links them by construction. Where the printed line can be
derived from the same value the branch is taken on — as `preapproved_install_line` in
`apps/rocm/src/therock/consent.rs` derives it from the approval source — prefer that: a
message computed from the decision cannot disagree with it.

**A comment or doc line a change adds or edits that states how the code behaves is checked
against that code, and one that is the reason for a decision also names where the code
makes it true.** A decision such as narrowing a test's scope, documenting a limitation,
choosing a design, or dropping a guard often rests on one sentence: a reviewer who accepts
the sentence accepts the decision, and no test reads a comment. Before pushing, open the
code each claim describes and confirm it. Where the claim is the reason for a decision,
also name the place as a file and a function, constant or test
([runner.rs](crates/rocm-dash-daemon/src/runner.rs)'s `cycle_timestamp`), never as a line
number, which goes stale with the next edit above it. Where the decision rests on timing
or ordering, the claim names where the mechanism that enforces it is defined, not only
that one exists. State an invariant rather than a count: "every engine crate" survives a
new engine, where "the three engine crates" silently stops being true. When a review
finding makes you rewrite such a sentence, check the replacement the same way: a narrower
claim is harder to doubt, not more likely to be right.

**A new test is shown to fail when the code it covers is broken.** Before pushing, break
the branch under test (revert the guard, swap `max` for `sum`, replace `get(i)` with
`get(0)`) and confirm the test goes red. A test that stays green with its target removed
is not coverage. An assertion such as `contains("0.0%")` can be satisfied by unrelated
text on screen; assert the specific value. Fixtures hold values the real source can
produce, for example nothing above 4 GiB from a 32-bit WMI field.

**A new state flag, placeholder, or "loading" display starts from a state matrix.** Before
writing it, list every lifecycle state it can be observed in (for a streaming display:
initial, connecting, connected with no data yet, connected with an empty result,
disconnected before and after the first data, reconnect, replay end; a one-shot
progress placeholder has no reconnect or replay rows, so list the states it does have)
and write the expected output for each, with
a test per row. Every "pending" state needs an exit on every path that never delivers
data. Fixing only the state a reviewer named invites the next round to name its sibling;
when a finding is one instance of a class, fix the class and list the sibling cases in
the reply.

**A fix, guard or hardening applied at one place is checked against the other sites that
share its defect.** Code that does the same thing elsewhere keeps the old behavior: a guard
at one of several sites, or in a shared helper that a hand-rolled copy never calls, protects
nothing the others reach. Search for the defect itself (an unguarded write, an unbounded
read), not only for the symbol you changed, across the repository (scripts, workflows and
`cfg(windows)` branches count). The PR text names the pattern or command searched and where
it was run, and says for each other site found whether it was changed or left as it is,
and why: a site that must differ keeps its reason, and a site left for a follow-up is named.
A search that finds nothing is a complete answer once the PR text says how it was run. The
state-matrix rule above governs a missing lifecycle state; for a code site a reviewer names,
its disposition (changed, or left and why) goes in the reply to that thread as well as in
the PR text.

**Platform-gated code gets a test that runs on its gate.** When a `cfg(windows)` path
cannot be driven by e2e, put its logic behind a pure helper or an injectable function
(a script runner, a clock) so a unit test runs on the Windows CI job, including the error
and timeout paths. If a path stays untested, say which and why in the PR text.

**A value two programs or files act on is defined once, and the other reads it.** A
version tag or a sentinel string lives in one constant, or one file, that the other side
imports, loads or is generated from. A test ties the two sides together only where neither
can read the other: a workflow file and a Rust constant, say, where no build step passes
one to the other. Where one side can read the other, it reads, and no test is needed.

## 4) Live State Verification Before Any External Claim

Before each stateful decision or public status update:

- refresh remote state (`git fetch`)
- re-check PR status and checks with live `gh` queries
- verify review context against current PR head commit

Do not rely on stale memory, partial CI views, or prior snapshots.
Subagent reports are hypotheses until directly re-verified. When re-verifying, match the verification scope to the claim: if subagent claimed "tests pass", re-run the same test suite; if it claimed "no conflicts", do the rebase locally; if it claimed "leak-free", re-run the scan. A passing unit test asserting exact string content only proves the string is unchanged, not that the claim is true — re-derive the claim against the actual code path rather than accepting the test as proof.

After rebase/cherry-pick/merge, grep for conflict markers:

```bash
grep -rn "^<<<<<<<\|^=======\|^>>>>>>>" .
```

For leak scans, use upstream base `origin/main` (or upstream default branch if different):

```bash
INTERNAL_KEYWORDS_PATTERN='internal|confidential|proprietary|private|jira|confluence|\.corp|\.internal'
git diff origin/main..HEAD \
  | grep -inE "$INTERNAL_KEYWORDS_PATTERN" \
  && echo "REVIEW each hit" || echo "diff clean"
```

Planning and scratch artifacts are not repository documentation. Keep `plans/`,
implementation logs, and agent working notes out of commits; durable design
documentation belongs under `docs/`.

## 5) Investigate rocm-cli Before Editing

Understand existing patterns first:

- contributor and behavior docs in `README.md`, `docs/`, and `skills/`
- workspace topology from `Cargo.toml`
- sibling implementations in `apps/`, `crates/`, and `engines/`
- existing tests and conventions in `docs/testing.md`

Read the project's goals in the [Manifesto](README.md#manifesto) section of
`README.md` before planning a change. Where the approach a request or ticket
asks for would work against one of them (a manual workaround step, a build
installed for a GPU it was not built for), raise the conflict with the user
before implementing it. Where nobody can be asked, implement nothing that
conflicts, do the rest only where it stands on its own, and name the conflict
in the final report. The request states one need, and the goals are what the
project has decided to trade other needs against. The goals only govern
choices this file leaves open; every rule elsewhere in it, such as §6's ban on
silent CPU fallback, still binds whatever the user answers.

Fix at the correct layer (root cause), not by shrinking symptom visibility.
If approach choice is ambiguous, present alternatives and recommend one.

**One owner per fact.** The owner is what makes the fact true: the code,
config, workflow, help text or generated file, with the comments beside it; for
a policy no artifact enforces, the document that states it. A document states
intent, rules and how a user or an agent uses the product, and names the owner
of any detail the owner holds exactly (a figure, a name or version, the list of
flags, which job runs a check). Do not add text whose only job is to restate
such a detail, or a test whose only job is to hold a copy of it against its
owner (a copy of a helper function that has to stay is §6's case, whose test is
wanted): the copy drifts from what runs with nothing to notice, and the test
keeps it alive by making every change to the owner edit it too. When a change
leaves such a copy wrong, delete it and any assertion whose only job is to hold
it, and name the owner (§8 says what deleting a test owes), except the
transitional copies below. A copy that has to stay names its owner beside it; a
README names it by the command or setting a user knows, never a source symbol
(the README bullet below). Text with another job is not such a copy, whichever
document holds it: a step that tells a user what to run, or a statement of what
a file is for, is corrected in the same change that makes it wrong, never in a
follow-up.

**Transitional copies.** Copies held against their owner by a test exist today.
This paragraph governs them over the delete clause above until a change removes
them, and goes with them. Each stays: a change that makes one wrong corrects it
in that same change and keeps its test passing, and a change that touches one
names its owner beside it. Unless its bullet below says otherwise, a change may
remove one and its test (§8's rule on deleting a test applies), and none is
required to. The ban on adding more applies as to any copy. The examples are not the full list:

- the [reference.md](skills/rocm-doctor/reference.md) table and the
  [SKILL.md](skills/rocm-doctor/SKILL.md) sentences that §7's `reference.md`
  fixture bullet describes: they stay until ROCMAI-1822 decides on them
- the tests in [cli.rs](apps/rocm/src/cli.rs),
  [gguf_source.rs](crates/rocm-core/src/gguf_source.rs),
  [service_control.rs](apps/rocm/src/service_control.rs) and
  [uninstall_plan.rs](apps/rocm/src/uninstall_plan.rs) that hold a README or
  [manual-testing.md](docs/manual-testing.md) sentence to help text or a
  constant: ROCMAI-1885 removes each or states why it stays
- the tool-version pins in [CONTRIBUTING.md](CONTRIBUTING.md) and
  [MANIFEST.md](MANIFEST.md), which
  `pinned_tool_versions_match_across_docs_and_workflows` in
  [workflow_contract.rs](xtask/src/workflow_contract.rs) and
  `pinned_version_matches_ci_and_contributing` in
  [lychee.rs](xtask/src/lychee.rs) hold to the workflows and to the version
  constants in xtask
- the lane lists in the e2e README, which `e2e_readme_lane_lists_match_the_workflows`
  in [workflow_contract.rs](xtask/src/workflow_contract.rs) holds to the lanes
  the workflows declare

The pin tests also tie a workflow to a Rust constant (`ci.yml` to
`ABOUT_VERSION`, say). That is not a transitional copy but §3's case, where
neither side can read the other.

For the docs, PR text and commit messages a change touches or owes:

- when a command's flags, defaults, arguments, or observable behavior
  change, update its --help/doc comment in the same change: it owns the
  flags, defaults and arguments
- README.md and the pages under `docs/rocm-docs/` are written for someone
  installing and trying ROCm CLI: words a user would use, no source symbol
  names (function or type names), and no changelog wording (what changed or
  was fixed in a version), which belongs in the release notes
- cite a specific repo file in markdown as a link relative to the citing
  file — `[fix.rs](../crates/rocm-core/src/fix.rs)` from `docs/` — not as a
  bare backtick path: the link check ([lychee.toml](lychee.toml)) fails when a
  link's target is moved or deleted, but cannot see a bare path go stale.
  Point at a line by naming the symbol, never as `file.rs:42` (the check
  reads `:42` as part of the filename and fails); a `#L42` anchor on a
  source file passes but is never checked. Commit a newly linked file
  together with the link: CI sees only what is committed. Keep a mention
  bare when no tracked file is meant — a generic "don't grow `main.rs`", a deleted file named
  historically, a glob, gitignored or generated output such as cucumber's
  `report.json` — and where the rule does not apply: `.github/` (its
  templates become issue and PR bodies, where a relative link breaks),
  `docs/rocm-docs/` (Sphinx source built into a separate site;
  [lychee.toml](lychee.toml) says why the link check skips it), README.md and
  CONTRIBUTING.md, and a link leaving a skill folder in `skills/` (published or embedded elsewhere, §7). This covers citations you add or
  edit, not converting existing bare paths in an unrelated change
- when you add, rename or remove a production source file, update its entry in
  `docs/architecture.md` in the same change; `cargo xtask check-architecture-doc`
  fails on a file with no entry (§6), but not on an entry whose description
  went stale
- write the PR body from the final diff, not the first commit, and re-read it after
  every review-fix commit: it lists every user-visible change (including ones on other
  platforms), names the lane that exercises the new behavior, and states the reason when
  there is no scenario
- hold the branch's commit messages to the same bar: pull requests here are normally
  squash-merged with the branch's commit messages as the default squash body (rebase-merge
  is also enabled; either way each commit message lands in public history). Each
  describes what its own commit does, in words still true at the branch head. A message
  whose words a later commit made misleading — a cross-reference to a section, item or
  name that a later commit changed — is reworded before merge; a commit whose whole
  subject a later commit removed is folded into that commit or dropped instead. Either
  rewrites pushed commits, which needs a force-push, which needs approval (§1)

## 6) rocm-cli Architecture Guardrails

Current workspace members:

- apps: `apps/rocm`, `apps/rocmd`
- shared crates: `crates/rocm-core`, `crates/rocm-engine-protocol`
- engine crates: `engines/lemonade`, `engines/vllm`, `engines/aim`

Shared UI components — reuse rather than hand-rolling new ones. The CLI (`apps/rocm`) and the dash-TUI (`crates/rocm-dash-tui`) each have their own set; they are not interchangeable (see the naming-collision warning below). A few primitives live in `crates/rocm-core` instead of `apps/rocm`: `print_prompt`/`read_answer` are shared by the CLI and `rocm-core`'s own [`fix/consent.rs`](crates/rocm-core/src/fix/consent.rs), `require_yes_or_interactive` and the `recovery_hint.rs` helpers are used by the CLI, and `step_progress.rs` is there for the engine crates, which cannot depend on `apps/rocm`.

Shared (`crates/rocm-core`):

- [`confirm.rs`](crates/rocm-core/src/confirm.rs)'s **`print_prompt`**/**`read_answer`** — the shared `[y/N]` confirmation prompt: `print_prompt` writes and flushes a prompt (callers include their own trailing `[y/N]: `), `read_answer` reads a line and parses it as yes/no, and writes to the stream it is given a newline when the input ended without one and a line saying so when the answer was neither yes nor no (declined either way). Two fallible calls rather than one, so a caller can choose whether a failed write is fatal: [`fix/consent.rs`](crates/rocm-core/src/fix/consent.rs)'s `confirm()` attempts the read anyway, while [`uninstall_plan.rs`](apps/rocm/src/uninstall_plan.rs)'s `confirm_proceeding_with` and [`consent.rs`](apps/rocm/src/therock/consent.rs)'s `prompt_yes_no` treat it as fatal. A command that confirms a removal reaches the prompt through `confirm_proceeding_with(action)` (`confirm_uninstall` is its `uninstall` case), behind `require_yes_or_interactive` (below) or its `_with` form; [`fix/consent.rs`](crates/rocm-core/src/fix/consent.rs)'s `confirm()` additionally layers its own non-interactive short-circuit and refusal wording on top
- [`confirm.rs`](crates/rocm-core/src/confirm.rs)'s **`require_yes_or_interactive(yes, action)`** — the guard in front of a mutating command that confirms with that `[y/N]` prompt. `Ok(true)` means `--yes` already approved it (skip the prompt), `Ok(false)` means there is no `--yes` but a terminal, so the caller still asks, and otherwise it bails with `"{action} requires --yes outside an interactive terminal"`. A new `--yes`-gated command reuses it instead of re-deriving the `yes` / `interactive_terminal()` / `bail!` sequence. A command whose refusal needs a `Try:` footer calls `require_yes_or_interactive_with(yes, action, probe)` (the probe injected, so a test takes either side) and passes the refusal through `advise` (below), as `uninstall.rs`'s `approval` does. Not for a refusal that deliberately differs: [`therock/consent.rs`](apps/rocm/src/therock/consent.rs)'s `sdk_install_approval` names two consents that are not interchangeable, and [`fix/consent.rs`](crates/rocm-core/src/fix/consent.rs)'s `confirm()` has its own exit code and checks stdin only
- [`recovery_hint.rs`](crates/rocm-core/src/recovery_hint.rs)'s **`with_try`**/**`advise`**/**`try_command`**/**`without_backtrace`** — the `Try: <command>` footer a refusal ends with when one command clears it. Build it with `with_try(message, command)`, or `advise(error, command)` for an error a shared guard returned, rather than a hand-written `\n\nTry:` string, and read it back in a test with `try_command`. Not with `.context()`: `rocm` prints `Error: {e:?}`, which puts a context before its cause, so the footer would not come last. `advise` flattens the error into text, so never use it on one a caller downcasts. A test comparing a whole `{e:?}` rendering cuts anyhow's backtrace off with `without_backtrace` rather than its own `split_once`; the module docs say what each skips. Two-step advice (`rocm services prune`'s `Try:`/`Then:`) is not a footer and stays hand-written
- [`step_progress.rs`](crates/rocm-core/src/step_progress.rs)'s **`StepProgress`**/**`Sample`**/**`format_progress_suffix`** — plain-text progress for a long step run where `apps/rocm`'s spinners are out of reach, which includes every engine crate (`cargo xtask check-crate-edges` keeps an engine from depending on `apps/rocm`). `StepProgress::start(label)` writes a throttled progress line for each `report(&Sample)` and a heartbeat line after `HEARTBEAT_PERIOD` of silence, so a step is not quiet for longer than about ten seconds while that thread runs (one that cannot start leaves the step without a heartbeat and does not fail it); it writes whole lines, so a redirected log gets them, and stops its thread when dropped. `download_callback` has the shape `download_file_to_path_with_progress` takes. A step with no byte count still gets the heartbeat. `format_progress_suffix` is the one "bytes / total (percent)" formatter and `cli_progress.rs` paints with it too, so a new progress display reuses it rather than formatting its own. Not a replacement for the `cli_progress` spinners below: it never repaints a line in place, so a step the CLI itself runs on a terminal keeps using those

CLI:

- [`cli_progress.rs`](apps/rocm/src/cli_progress.rs)'s **`Spinner`** — a caller-driven indicator that only advances when the caller's own loop ticks it (e.g. `serve`'s HTTP-polling wait loop)
- [`cli_progress.rs`](apps/rocm/src/cli_progress.rs)'s **`AnimatedSpinner`** — progress that must keep animating between caller updates and can go quiet for long stretches (e.g. a download, or the ComfyUI/SDK extraction spinner)
- [`cli_report.rs`](apps/rocm/src/cli_report.rs)'s **`write_marked_row`** — one row of a listing that flags a row with a glyph and explains it in a `legend:` line: writes `{indent}{marker} {body}`, with a blank marker column when `marker` is `None`. The caller keeps its glyph constant, its legend and the shape of `body` (e.g. `rocm engines` and `rocm examine` for the default engine, `rocm runtimes list` for the active/rollback runtime); a new marked listing should reuse it rather than hand-roll the `if marked { GLYPH } else { " " }` prefix
- [`cli_report.rs`](apps/rocm/src/cli_report.rs)'s **`JsonOrText`**/**`print_json_or_text`** — a command with a `--json` flag that prints one value either way implements `JsonOrText` (`render_text` returns the whole text form) and calls `print_json_or_text(json, &value)`, which writes pretty JSON plus one newline or the text verbatim and returns an error if serialization or the write fails (e.g. `rocm storage report`, `rocm diagnose`); new commands should use it instead of writing `if json { serde_json::to_string_pretty(..) } else { .. }`, and existing `--json` call sites move over as they are touched. Streaming output, output whose JSON and text differ in shape, and commands that interleave other work (side effects, audit events) with the printing stay hand-written

dash-TUI, in `crates/rocm-dash-tui/src/ui/`:

- **[`approval.rs`](crates/rocm-dash-tui/src/ui/approval.rs)** — approval-state prompts
- **[`job_console.rs`](crates/rocm-dash-tui/src/ui/job_console.rs)**'s `draw_job_console`/`on_console_key` — the shared "a job is running" surface (streamed output, status header, Ctrl+C cancels/`q` always closes/Esc-Enter dismiss a finished job); every operational manager already routes through this instead of building its own console
- **[`spinner.rs`](crates/rocm-dash-tui/src/ui/spinner.rs)**'s `spinner_frame`/`parse_progress_pct` — the braille animation and percentage parsing `job_console.rs` renders with
- **[`panel.rs`](crates/rocm-dash-tui/src/ui/panel.rs)**'s `bento`/`popup` — bordered, titled panels; prefer these over an inline `Block::default()`. Popup geometry and framing live here too: `centered_rect`/`centered_width` size and place a popup, `draw_popup_frame` clears and frames it, and `grey_overlay` dims the backdrop
- **[`theme.rs`](crates/rocm-dash-tui/src/ui/theme.rs)**'s `StatusTone` and `Theme::tone_color` — the shared status→color mapping. A status enum gets one exhaustive `fn …_tone(status) -> StatusTone` beside them (`job_status_tone`, `instance_status_tone`) and a `Theme::…_color` wrapper (`job_status_color`, `instance_status_color`); screens call the wrapper (or `tone_color(…)` on a tone) instead of an inline `match … => theme.ok/warn/err`. To color a new status enum, add its tone function there rather than a bespoke match per screen
- **[`widgets.rs`](crates/rocm-dash-tui/src/ui/widgets.rs)**'s `apply_char_key`/`apply_char_key_filtered` — the append-only text-field edit (`Char` appends, `Backspace` pops one char); call it from a form's key handler instead of writing another `push`/`pop` match arm. The `_filtered` form takes a predicate to refuse some chars (a digits-only port); there is no cursor or mid-string editing. The Chat tab's input is the one exception: its keys are first mapped to a `KeyAction` by the pure, separately tested table in [`actions.rs`](crates/rocm-dash-tui/src/app/actions.rs), which also applies them. `cargo test -p xtask dash_text_edit_contract` ([`dash_text_edit_contract.rs`](xtask/src/dash_text_edit_contract.rs)) fails on a hand-rolled `push`/`pop` text edit under `crates/rocm-dash-tui/src/` outside `widgets.rs`; a new exception is a reviewed entry in that test's `ALLOWED` list. The same file's `shortcut_key` folds a letter to lowercase: match letter shortcuts on `shortcut_key(key.code)` so they still fire with Caps Lock on (which Unix terminals report exactly like Shift), and never pass text-entry keys through it.
- **[`scroll.rs`](crates/rocm-dash-tui/src/app/scroll.rs)**'s `ScrollState` (in `app/`, not `ui/`, beside the `AppState` scroll methods) — an offset plus its upper bound, whose `scroll_by(delta)` is the one "add a signed delta, clamp into `[0, max]`, saturate to `u16`" implementation. The job console (both axes), the LOGS dock and the instance Detail modal clamp through it; a new scrollable surface that keeps a `u16` offset with a known bound builds a `ScrollState` from them and stores `pos` back instead of repeating the `i32` clamp arithmetic. The chat transcript and the GPU list clamp with a `min()` against a measured bound and stay out of it
- **[`scroll.rs`](crates/rocm-dash-tui/src/app/scroll.rs)**'s `TailViewport` — the follow-the-tail measurement a surface fed by a *growing* buffer needs on top of clamping: given the rendered row count, the viewport height and last frame's offset, it answers where to render and whether the surface is still pinned to the newest row. The chat transcript and the job console share it, so "new output pulls the view down, scrolling back pauses that, returning to the bottom resumes it" is defined once. Only the renderer can call it — it is the only place that knows the laid-out viewport height — so the surface stores the three results back onto `AppState` for the key handlers and scrollbar hit-testing to read (`chat_scroll`/`chat_max_scroll`/`chat_follow`, `console_scroll`/`console_max_scroll`/`console_follow`). A surface whose content only grows at the tail should reuse this rather than re-deriving the follow rule; a fixed-size body has no tail to follow and stays on whatever it already clamps with — `ScrollState` for the instance Detail modal, and [`approval.rs`](crates/rocm-dash-tui/src/ui/approval.rs)'s `scrolled` for the approval and quit prompts, which clamp in the other order on purpose (that function's doc comment says why, and a named test enforces it)

**Two different components are both informally "the spinner"; they are not interchangeable.** The CLI's [`cli_progress.rs`](apps/rocm/src/cli_progress.rs) `Spinner`/`AnimatedSpinner` above is TTY/stderr-gated for a plain terminal and lives in `apps/rocm`. The dash-TUI's [`spinner.rs`](crates/rocm-dash-tui/src/ui/spinner.rs) above is a pure frame/percentage helper rendered through `job_console.rs` inside a ratatui frame loop, and lives in `crates/rocm-dash-tui`. A dash-TUI screen needs the latter.

Guardrails:

- new subsystems/subcommands: default their domain implementation to its own file from day one (full domain extraction, e.g. `therock.rs`/`comfyui.rs` — private `mod` in `apps/rocm`, accessed via qualified paths; the clap command enum usually goes in [`cli.rs`](apps/rocm/src/cli.rs) with the rest of the command tree, and its dispatch function goes in the domain module (`comfyui::run`) or a `*_cmd.rs` sibling, with only the top-level `dispatch()` match staying in `main.rs`; `bootstrap.rs` and `remote/mod.rs` are the exceptions that own their enum as well — see `docs/architecture.md`'s `bootstrap.rs` note), not growth inside `main.rs`/`lib.rs` awaiting a future extraction pass; see `docs/architecture.md` for the module map and the mechanical-relocation alternative used for dispatch-adjacent clusters
- `crates/rocm-engine-protocol` is a contract surface; verify all impacted engines after protocol changes
- first-party crate-layering invariants (e.g. `rocmd` must never depend on `rocm`) are enforced by `cargo xtask check-crate-edges` (`xtask/src/crate_edges.rs`); a new first-party dependency edge failing that check means the edge needs review, not a bypass
- source file size is checked by `cargo xtask check-module-size` ([`module_size.rs`](xtask/src/module_size.rs)): no source file may exceed 1,500 production lines (test-gated items excluded), with one limit for every file and no exemption mechanism. A PR that would push a file past it splits the file in the same change; do not raise the limit or opt a file out. A file over it is split before anything else merges, for the reason the module-size step's comment in [`ci.yml`](.github/workflows/ci.yml) gives
- every production source file (a `.rs` file under `apps/*/src`, `crates/*/src` or `engines/*/src`), and every `.rs` file under `xtask/src`, `tests/e2e-cucumber/src` and `tests/e2e-cucumber/tests`, has an entry in `docs/architecture.md`, enforced by `cargo xtask check-architecture-doc` ([architecture_doc.rs](xtask/src/architecture_doc.rs)). Add the entry in the same change as the file. The check has no exemption list: document the file. The check reads no prose, so keeping an entry's description true is still on you
- helper duplication is checked by `cargo xtask check-duplicate-helpers` ([`duplicate_helpers.rs`](xtask/src/duplicate_helpers.rs)). A copy it sees, or a function that reuses the name of a `pub` function in `crates/rocm-core` or `crates/rocm-engine-protocol`, fails it unless [`duplicate-helpers.toml`](duplicate-helpers.toml) lists the group with a reason; [`ci.yml`](.github/workflows/ci.yml) and [`.pre-commit-config.yaml`](.pre-commit-config.yaml) say where it runs. What it sees is a free function under `apps/`, `crates/` or `engines/` whose body spans five or more lines and whose signature and body are token-identical to one in another file. The module doc of `duplicate_helpers.rs` lists what it does not see (methods, nested and shorter functions, copies inside one file, a copy with a renamed parameter, near-copies, files elsewhere), and the search in the reuse bullet below and review cover those. Move the helper to the shared crate and call it from each place. An entry whose group is gone must be removed, so the list does not outlive the copies it names; most entries that exist today are debt waiting to be merged, one that cannot merge says why in its reason, and a new entry needs the bar the reuse bullet sets for a copy that has to stay. The failure text names every location, prints the entry to write, and says how to edit the entry of a group that moved
- preserve strict GPU-required behavior; do not introduce silent CPU fallback
- respect platform gates (for example, native Windows handling for vLLM)
- pin third-party GitHub Actions to a full commit SHA with a trailing `# vX.Y.Z` comment, never a moving tag (`@v2`, `@main`); a retagged or compromised action otherwise enters CI silently. Bump the SHA and comment together when upgrading
- before hand-rolling CLI output (completion reports, progress/spinner indicators, confirmation/approval prompts), check for and reuse the existing shared components (e.g. `apps/rocm/src/cli_report.rs::ActionReport`) instead of duplicating the pattern inline; extend the shared component if it doesn't yet cover the needed case
- before adding any other helper function (formatting, parsing, endpoint or path handling, a file or HTTP utility), look for one that already does the job: search the crate you are in, `crates/rocm-core` and `crates/rocm-engine-protocol` by name and by purpose, and read the shared components above. Use it, or extend it where it nearly fits. A helper that a second module or crate needs goes to the lowest crate both callers may depend on, normally `crates/rocm-core`, and is not copied: a copy keeps the old behavior when the original is fixed, so the callers of the copy do not get the fix. A copy that has to stay, such as the dash-TUI's `quote_display_arg` (the dash-TUI may not depend on `rocm-core`, see [`crate_edges.rs`](xtask/src/crate_edges.rs)), says why in a comment and is held equal to its original by a test, as the property test in [`shell_quote.rs`](apps/rocm/src/shell_quote.rs) holds that one. The duplicate-helpers bullet above says what its check does not see; for that the search here and review are all there is
- supported host platforms are Windows and Linux only (including WSL where documented)
- platforms outside Windows/Linux are unsupported; do not implement, debug, or "fix" unsupported-platform behavior
  - if a test fails only on unsupported platforms (e.g., macOS), skip or mark as out of scope; do not alter logic to make it pass
  - add a comment documenting why the test is skipped (e.g., `#[cfg_attr(not(target_os = "linux"), ignore)]`)
- subprocess and FFI code, checked before pushing:
  - a `tokio::process` child awaited under a `timeout` sets `kill_on_drop(true)`, so a
    timeout that fires does not leak it; children deliberately detached to outlive the
    CLI (`detach_background_command`) are exempt
  - blocking FFI runs under `spawn_blocking`, never on an async worker; a `timeout`
    around `spawn_blocking` drops only the join handle, so the thread still leaks:
    give the blocking call its own deadline or cancellation flag instead
  - DLLs load by absolute path, not by bare name
  - do not pair two independently ordered lists by index when they share an id;
    correlate by id. Where no id exists, positional pairing is allowed only as the last
    resort after every stronger identifier (device id, name) has been tried, as
    `fill_unidentified_gpus_from_hipinfo` in [windows.rs](crates/rocm-core/src/examine/windows.rs) does;
    otherwise degrade to "unknown", never to a guess on multi-adapter hosts
  - check the documented width and range of every WMI or Win32 field before trusting
    it (a 32-bit field saturates at 4 GiB)
  - choose a ticker's `MissedTickBehavior` deliberately (`rocmd` uses `Delay`, the dash
    daemon `Skip`), and do not let a slow source block the fast ones sharing its tick
    (the dash daemon's tick polls its sources serially and does not do this yet)

## 7) Local Assistant And Tool-Use Policy Consistency

When changing assistant-adjacent behavior, keep consistency with:

- `docs/llm-tool-use.md`
- `skills/rocm-cli-assistant/SKILL.md`
- `skills/rocm-doctor/SKILL.md` and `skills/rocm-doctor/reference.md`

Required consistency points:

- inspect state before proposing mutation
- mutating actions require approval flow
- avoid invented shell/package-manager commands in assistant behavior paths
- preserve built-in assistant constraints and no-CPU-fallback policy

### `skills/rocm-doctor/` — published from here, and a test fixture

`skills/rocm-cli-assistant/SKILL.md` is compiled into the binary
(`include_str!` in `apps/rocm/src/chat/turn.rs`) and put verbatim into the chat
system prompt, so it takes no YAML frontmatter. `skills/rocm-doctor/` is different
on two counts, and both change how you edit it:

- **This repo is its source of truth.** The skill is a thin driver over the
  `rocm` binary, so it is versioned with the binary and lives here.
  [`amd/skills`](https://github.com/amd/skills) vendors a copy under
  `skills/rocm-doctor`: its `.github/federation.json` declares
  `ROCm/rocm-cli` as a source, and a workflow there tracks `main` here. When
  this folder changes on `main`, that workflow opens a "Bump `rocm-doctor`" pull request in `amd/skills`, and the change reaches
  `amd/skills` only when that pull request is merged. So edit it here, and never edit
  the `amd/skills` copy directly — the next bump overwrites it. Those bump pull requests are also
  where the skill is graded; [docs/skill-quality.md](docs/skill-quality.md) says
  what runs there.
- **`reference.md` is an e2e fixture.** `tests/e2e-cucumber/features/rocm_doctor_skill.feature`
  parses its closed-catalog table and compares it to what `rocm fix` reports.
  The failure catalog itself is authoritative in [fix/catalog.rs](crates/rocm-core/src/fix/catalog.rs)
  (the `RECIPES` list) and [diagnose.rs](crates/rocm-core/src/diagnose.rs) with
  the modules it declares, such as [catalog.rs](crates/rocm-core/src/diagnose/catalog.rs)
  (each mode's checker and OS scoping) — adding, renaming, or re-scoping a
  failure mode means changing the CLI **first**, then the two docs. That feature is what
  catches you if you forget. Some sentences in
  [SKILL.md](skills/rocm-doctor/SKILL.md) are fixtures too: tests find them by a
  fixed phrase and read the number or list after it. The module doc of
  [skill_reference.rs](tests/e2e-cucumber/tests/skill_reference.rs) names those
  phrases and the test that reads each, so read it before rewording one. Scenario
  skill-07 holds the `contract_version` N that Phase 0 requires equal to the one
  `rocm fix --json` publishes, and skill-08 holds the apply replay in the skill's
  `evals/` equal to what `rocm fix` prints. Raise N only after a release
  publishes that contract. The skill is federated from `main`, and the installer
  that Phase 0 offers installs the release channel, so an earlier raise would
  make the published skill stop on every released CLI. N moves only for a
  removal or a type change, so an added flag, fix id or field never moves it
  and cannot tell the skill that the installed CLI lacks it. Text a change adds or edits in `SKILL.md` or
  `reference.md` that depends on such an addition names the release that first
  has it, or says no release has it yet and is revised when one does, as the
  `symptom_matched` note does ("absent before v0.3.0"): an agent on a released
  CLI follows the text and meets an exit 2 or a missing field. An
  addition is in a release when its pull request is in that tag's history, so
  look for its number there (`git log <tag> --grep='(#<n>)'`) and not with
  `git tag --contains`: releases are cut from `release/vX.Y.Z` by cherry-picking,
  so the commit that merged to `main` is in no tag. §5's transitional copies
  include the table and these sentences.

Files in the folder carry no license header; [licenserc.toml](licenserc.toml)
says why, and where the licence is stated instead.

These checks cover it, and they cover different things:

- **skillgauge** — whether the skill is well-formed for an agent runtime; the
  comments above its job and its step in [ci.yml](.github/workflows/ci.yml)
  say what it checks and how to reproduce it locally.
- **`rocm_doctor_skill.feature`** — whether the prose still describes the
  binary, as above.

## 8) Verification: Hooks And CI Gate

Gating is automated in two tiers, and the PR author is responsible for the checks passing.

A fact about CI or the hooks (which job, hook or stage runs a check, on which events or files, under which name, with which flags or version, and whether it is required) is owned by the workflow, config or code that runs it (§5), with a comment beside it where whoever changes that file reads it. A value a workflow and code both act on (a feature name) falls under §3's rule for a value two programs or files act on.

- Hooks run checks locally, before CI does. Install them as [CONTRIBUTING.md](CONTRIBUTING.md) says; [`.pre-commit-config.yaml`](.pre-commit-config.yaml) owns which hook runs at which stage, on which files, and why. A hook that skipped is a check CI still runs, so it needs no disclosure: saying exactly what was not run applies to the by-hand checks below.
- CI is the authority: the workflows under `.github/workflows/` (start at [`ci.yml`](.github/workflows/ci.yml)) own what runs where and when, and §12 says to drive it to green.
- `cargo test` does not run the e2e scenarios §3 requires ([`tests/e2e-cucumber/Cargo.toml`](tests/e2e-cucumber/Cargo.toml) says why). `cargo xtask e2e` runs the scenarios (`cargo xtask e2e -- -n <regex>` selects some while you write them); CI runs them, and [`classify-changes/action.yml`](.github/actions/classify-changes/action.yml) decides on which pull requests. A green run does not show that a gated scenario ran: see §3 and [the e2e README](tests/e2e-cucumber/README.md).
- When a change touches code or tests behind the `e2e-test-hooks` feature, run by hand the commands of the clippy and test steps in [`ci.yml`](.github/workflows/ci.yml) that name `e2e-test-hooks`; their comments say what each covers.

Beyond the hooks and CI, the by-hand checks you owe are the live acceptance runs and manual checks that [`docs/testing.md`](docs/testing.md) and [`docs/manual-testing.md`](docs/manual-testing.md) give for the area you touched, for example the nightly `serve-88` scenario of [`model_serving.feature`](tests/e2e-cucumber/features/model_serving.feature) on a GPU host (`E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e -- -n serve-88`). Where a step in either doc no longer matches `--help` or README.md, follow those and name the stale step in the PR text. A GPU is optional but recommended for engine work; where you have one, those runs must pass, and otherwise they are expected to fail gracefully with clear messaging. If such a check could not run, say exactly what was not run and why in the PR text. A check you find yourself running by hand every time belongs in a hook or a CI job, so add it there instead of to this file.

Deleting or weakening a test is a change in its own right: every crate has a committed
coverage floor in `coverage-floors.toml`, and `cargo xtask coverage` fails when one drops
below it. If a drop is legitimate, re-bless with `cargo xtask coverage --bless` and say in
the commit why — do not re-bless to clear a red check.

Moving a scenario out of an e2e run that gates a merge is a deletion too, in any change
including CI plumbing, and no coverage floor catches it. A tag that makes an existing
scenario skip there (`@nightly`, `@requires-gpu`; [expectation.rs](tests/e2e-cucumber/src/expectation.rs)
resolves each tag) removes its pre-merge coverage as surely as deleting it, though the
diff shows only a tag. Justify it as a deletion: the PR text names, for each direction the
behavior could be broken in (for a flag, hardcoded on and hardcoded off), which blocking
check still fails. A scenario that is the only pre-merge guard for a seam no unit test
reaches says so in a comment beside it, as
`@id:therock-next-09-wheel-devel-adds-the-toolchain` does; when such a scenario slows or
destabilizes a neighbor, fix the neighbor at its own layer instead of moving the guard.

## 9) Release Trust And Signing Requirements

For release-affecting changes, follow `docs/release-trust.md`. In brief:

- checksum sidecars are required
- detached signatures are required when release policy mandates them
- do not bypass required signature modes
- preserve metadata/index signature verification behavior when enabled

Production signing and trust roots are owner-controlled inputs; do not substitute ad hoc keys as production trust anchors.

See `docs/release-trust.md` for the full policy, key management, and signing workflows.

## 10) Vendored Upstream Trees

If a vendored upstream tree is introduced in the future, apply the following rules:

- keep vendored changes minimal and attributable
- do not assume root workspace checks cover vendored workspace behavior
- follow sync notes in the appropriate upstream-sync documentation for pin updates and rebuild workflow

## 11) PR/Issue/Review Conduct

- keep each PR scoped to one logical change
- write for maintainers unfamiliar with local context
- avoid AI-generated boilerplate footers
- do not resolve reviewer threads you did not author; reply with fix commit context
- if reviewed code must be updated, explain what changed since review
- before resuming review-feedback work on a PR you authored, first check for review comments with no reply yet (same `in_reply_to_id` cross-reference technique below)
- automated reviewers (e.g. Copilot) can post new findings on a commit that itself fixed earlier findings; after pushing a fix and replying to the original threads, re-fetch PR comments once more before treating the review round as closed
- to check whether a review comment already has a reply, do not call `gh api repos/OWNER/REPO/pulls/comments/$id/replies` (GET); it 404s. Fetch the full list (`gh api repos/OWNER/REPO/pulls/{pr}/comments --paginate`) and cross-reference each comment's `in_reply_to_id` against other comments' `id`s
- when reviewing a revision that answers review feedback, diff it whole against the revision you last reviewed, the same way the author does (**Review-fix commits** below), not only the lines your finding named: a remediation is written in a narrow window, gets the least scrutiny, and is where new defects arrive
- when reviewing, treat a comment or doc line in the diff that states how the code behaves as a claim to check against that code (§3), not as context; one that is the reason for a decision (§3 says which) is checked before you approve, including that it names where the code makes it true
- when reviewing, ask for the search and what became of each site when a PR fixes, guards or hardens one place (§3)
- when reviewing, look for an existing equivalent of every non-trivial helper the diff adds, in the places §6 names, before accepting it; one that exists is a finding whether the new helper is a verbatim copy or a near-copy
- when reviewing a change to README.md or a page under `docs/rocm-docs/`, check what it adds against the audience §5 states for them
- when reviewing, check the diff against "One owner per fact" (§5)
- when reviewing, before marking an objection blocking because it rests on a timing, ordering, concurrency or "this cannot happen" argument, name the mechanism it assumes and where that is defined (file and symbol); an objection whose mechanism you cannot locate is posted as a question, not a blocking finding
- when reviewing, read the commit messages as well as the diff: each lands in public history on `main`, in the squash commit's body or, under rebase-merge, as a commit of its own (§5)

**Review-fix commits** — a commit answering review feedback is reviewed by its author as a whole change:

- diff it against the head the reviewer saw (the `commit.oid` of the review it answers, from `gh pr view <pr> --json reviews`, §1), not only the lines the finding named, and say in the reply whether it changes behavior outside the finding
- once the base has moved into the branch since the review, by a rebase or by merging the base in, `git diff <reviewed-head>..HEAD` also shows everything the base gained. Fetch the PR's base branch (for a stacked PR, the branch it depends on, not `main`) and diff with `git range-diff origin/<base> <reviewed-head> HEAD` instead, reading in full each commit it marks new or changed. A commit it marks removed is either the base's old history, where the base was force-pushed, or a commit dropped from the branch since the review, so check which before setting one aside. `git range-diff` skips merge commits, so read a merge that resolved conflicts with `git show <merge>`
- once a force-push has taken the reviewed head off the branch, a clone that never had it fetches it by its full SHA first, while the host still retains it (`git fetch origin <reviewed-head>`)
- a review-fix commit does not widen what a documented user-facing option means or authorizes (a `--yes` that starts granting a second consent); where widening is needed, it is its own commit, described as such in the PR body, that changes the option's help text and docs together with its behavior

**Stacked and dependent PRs:**

- Keep stacked PRs in draft until dependencies merge upstream (i.e., this repo's main branch, not just local)
- After dependencies merge, rebase and move PR out of draft
- Use `git rebase -i` for meaningful commit messages; prefer individual commits over squash unless the PR is a single logical unit
- In PR body, clearly link to dependencies (e.g., "Depends on #123") and reference the target branch

## 12) CI Ownership: Drive To Green

Do not stop at opening/updating a PR.
Watch checks to completion and drive to all-green.

- inspect failing logs directly
- fix real regressions from your change
- handle infrastructure flakes by rerun or maintainer escalation with evidence
- ensure flakes are not hiding real code failures in other checks

A red check means "not ready" until resolved.

A review-fix commit is pushed like any other: run the §13 checklist before pushing it.

## 13) Upstream Pre-flight Checklist

Run this checklist before any upstream push, PR update, issue update, or public reply:

1. Live state refreshed (`git fetch`, fresh PR/check status query) — *§4*
2. Project conventions re-checked for touched area — *§5*
3. Issue reproduced; fix validated against same repro plus boundaries — *§3*
4. Regression test added and passing at the appropriate level — *§3*
5. User-observable behavior covered by a scenario (or its absence justified) — *§3*
6. Hooks installed; any by-hand check that could not run named in the PR text; CI and hook facts left in the files that run them — *§8*
7. Leak scan completed across diff and non-diff text surfaces — *§2*
8. Employer identity (if required), DCO sign-off, and commit-signing requirements preserved — *§2*
9. Scope remains one logical change at correct layer — *§11*
10. CI watched to completion and driven to green — *§12*
11. User approval obtained for any high-blast-radius external action — *§1*
12. Force-push's live review/approval state checked before proposing or executing one — *§1*
13. Review comments checked for unreplied threads before resuming review-feedback work — *§11*
14. New tests shown to fail when their target is broken; state matrix written for new state or placeholders; platform-gated logic covered by a test that runs on its gate — *§3*
15. PR body matches the final diff — *§5*
16. Subprocess/FFI checklist applied to any new process or driver call — *§6*
17. Comments and doc lines this change adds or edits that state how the code behaves checked against that code; each that is the reason for a decision names where the code makes it true — *§3*
18. Review-fix commits diffed whole against the reviewed head; no documented option widened inside one — *§11*
19. Any existing scenario moved out of an e2e run that gates a merge justified as a deletion — *§8*
20. Every commit message describes its own commit in words still true at the branch head — *§5*
21. A fix, guard or hardening applied at one place checked against the other sites that share its defect — *§3*
22. Every helper this change adds checked against existing ones before it was written; a copy that stays says why and has a test holding it equal to its original — *§6*
23. "One owner per fact" followed — *§5*

## 14) Related Internal Workflows

Use existing internal mechanics/workflows for implementation details such as commit, push, rebase, PR operations, and review-and-fix/dev-cycle automation where available.

## 15) Enforcement And Feedback

This workflow is advisory and human-enforced. Violations are addressed through:

- **Pre-push review**: Activate this workflow before pushing; review each step
- **Code review**: Upstream maintainers may request alignment if issues are found
- **CI gates**: required CI checks block merges; once the PR is open, drive every check to green (§12)
- **Incident response**: If a leak or policy violation reaches upstream, document the root cause and adjust workflow

This file defines OSS safety, verification, and publication guardrails for rocm-cli.
