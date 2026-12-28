<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ROCm CLI UX Guidelines

These guidelines are project constraints for user-facing ROCm CLI flows.

## Audience

- Assume most users are non-technical Windows users.
- Treat Linux users as non-technical unless a workflow explicitly targets
  developer/debug usage.
- Use simple English. Avoid runtime, wheel, environment, adapter, and command
  jargon in first-run UI unless there is no simpler accurate wording.

## First-Time Setup

- First-time setup must be a dedicated setup prompt/screen before the main TUI.
- Do not require users to know or type slash commands to complete setup.
- Do not use an LLM assistant for bootstrap/setup. Setup should be
  deterministic: choose folder, review install, run install, show success, then
  continue to the main TUI.
- First-time setup should focus on one job: installing the TheRock ROCm Python
  wheels into a managed Python venv.
- Prompt the user for the venv install location with a simple default.
- Show visible progress/log output for what is currently being installed.
- Bootstrap portable/local userland tools where feasible. Do not ask users to
  manually install Python, curl, Cargo, or similar prerequisites when rocm-cli
  can download and manage a local copy.
- Any mutating action must ask for explicit approval before it runs.
- No CPU fallback is allowed for GPU-required paths.

## Persistence

- First-time setup choices must persist across runs.
- Store user-facing setup settings in JSON under the user's home `.rocm`
  directory (`config_path` in [paths.rs](../crates/rocm-core/src/paths.rs)).
- Keep the persisted format readable and recoverable.

## Main TUI

- The normal TUI should be useful after setup, not a setup command cheat sheet.
- The default feel should be a friendly control room for laymen, not a dry log
  viewer. Use plain labels, color, motion/progress, and focused review cards to
  make the next action obvious.
- Verbosity is a hard no. First-view command output should be minimal and
  plain-English. The only intentionally verbose surface is the foreground
  install/progress card while pip or another installer is actively running.
- The Home dashboard should use real arrow-key action rows plus a plain-English
  detail pane. Do not render Home as a transcript-like block with a handmade
  prompt marker.
- Use overlapping modal-style cards whenever a user is making a focused
  decision or watching a contained operation, such as approvals, setup/install
  progress, log details, model tool-call review, command help, clear
  confirmation, quit confirmation, and short error/fix prompts. Keep ordinary
  browsing/list screens as stable panes so arrow-key navigation remains
  predictable.
- A visible modal-style card owns keyboard focus. While an install/progress
  card is open, arrows, Tab, Enter, and Esc must not operate hidden rows,
  slash completions, or prompt actions behind the card.
- Color should carry meaning: cyan for the active focus, green for ready/safe,
  yellow/orange for work in progress or caution, and AMD red only for real
  errors or destructive danger.
- "Work in progress" splits by whether the user is watching it right now. A
  foreground in-progress action the user's attention is on, such as a running
  job in the job console or Home activity feed, counts as the active focus and
  uses cyan/accent. A background in-progress state the user is not necessarily
  watching, such as an instance still starting up, uses yellow/orange/warn.
- Do not show a persistent Activity pane by default.
- Do not show a prompt/composer on screens where no assistant or server session
  exists. Use a main menu with clickable/arrow-key rows until the user starts or
  opens a chat session.
- Treat slash commands as entry points into navigable screens, not as wrappers
  around non-TUI command output.
- Typed slash commands with arguments should prefill the same guided screen
  whenever possible. For example, `/serve MODEL ...` should open the serve
  wizard with Start reachable by Enter, and `/model qwen` should highlight the
  matching model recipe in the model picker, not require prompt editing before
  the user can continue.
- Prefer arrow-key lists, Enter actions, Esc back, and clear footer hints over
  requiring users to type subcommands.
- When a screen has item actions such as install, remove, choose, stop,
  restart, send, edit, or back, expose those as selectable rows.
  Use F5 for ordinary refresh instead of adding a Refresh row, except on
  screens where checking for updates is the main task.
  Letter shortcuts may exist, but they must not be required or be the main
  instruction.
- Short-lived cards such as Help, Clear, and Quit must not replace the current
  screen. They should overlap it, consume arrow keys while open, close with
  Esc, and return the user to the same row they were on.
- Keep advanced setup/import/adopt actions behind a clearly selectable
  `Advanced options` row when the first-view task is ordinary setup or
  selection. The advanced screen must still be arrow-key navigable.
- Do not present rollback as a normal ROCm Installs action. Users should switch
  ROCm versions by choosing an installed item from the list; any legacy typed
  rollback path should explain that simpler picker flow.
- First-time setup folder selection must be arrow-friendly. Left/Right on the
  folder row should cycle easy folder choices; Enter may still open manual text
  entry for users who need a custom path.
- Folder pickers must also be mouse-friendly. Clicking a folder should select
  or open it directly, and the chosen path should be shown as a full path.
- Do not show internal launcher/cache/tool folders as attractive install
  choices. Keep the default install path simple and user-owned.
- Commands that send prompts or start provider work, such as `/chat <prompt>`,
  should show a review/send screen first unless the user is already in an
  explicit send action.
- Keep non-TUI commands available for scripting, automation, and debugging, but
  do not dump their raw text into the TUI as the primary experience.
- Put current operation state in the footer/status area. Show live command
  output in the active screen when it is part of the user's current task, and
  put history in explicit log views.
- Only show install/service logs in the foreground progress or details card for
  the active operation. Avoid duplicate background log text behind a modal.
- Do not let Back/Esc hide the screen that owns a mutating running command such
  as install, update, engine setup, service lifecycle, or automation approval.
  Keep live progress visible until the command finishes, then let the user
  leave.
- Passive background checks, such as Examine refresh, may be closed while they
  finish as long as they do not block later setup actions or dump output into
  the transcript.
- Examine must not interrupt an active install, update, service action, chat,
  plan, or approval. Keep the current screen visible and explain that Examine
  can run after the active work finishes.
- Usage/error text in the TUI should be a plain fix in the relevant screen.
  Reserve raw command syntax for explicit help or non-TUI command output.
- The `?` shortcut is contextual. It must not open command help while setup,
  install progress, approval cards, or chat input own the screen.
- Service lists in the TUI should show living services only by default. Failed
  or stopped history belongs behind explicit logs/details or a non-TUI
  `--all` style command.

## Command Navigability Baseline

All advertised slash commands should either perform a clear immediate action
(`/clear`, `/quit`, `/exit`) or open exactly one focused TUI surface. They must
not append raw command reports to the transcript as the primary experience.
Hidden compatibility aliases should follow the same navigability rules when
typed, even when they are intentionally left out of completions and help.

The slash commands are handled in `handle_slash_command` in
[slash.rs](../crates/rocm-dash-tui/src/app/slash.rs).

Acceptance for each command surface: opening the command shows a stable screen,
Up/Down and Tab/Shift+Tab move the current choice when there is more than one
row, Enter performs the primary action or opens details, PageUp/PageDown scroll
long details where that surface has a detail pane, Esc returns to Home when a
screen was opened from the dashboard, and mutating actions explain plainly what
will change before approval.

Command navigability follow-up notes:

- Keep primary panes free of raw backend labels after new command surfaces are
  added; raw command output belongs in Logs or explicit help/debug views.
- Hide advanced file locations in TUI first views by default and expose them
  through an explicit selectable row such as `Show file locations`.
- Keep backend labels such as wheels, tarballs, runtime keys, registries, and
  daemon policy out of first-visible TUI screens unless the user opens an
  explicit advanced/debug view.

## Default Command Output

The sections above are about the interactive screens: guided setup and the
dashboard. This section is the style of every other command, the ones that print
to a terminal and exit, such as `rocm install sdk`, `rocm serve`,
`rocm services` and `rocm examine`. It describes what those commands do today.
The flags, defaults and exact wording of one command belong to its `--help`
text, and the shared pieces to the files linked below, so they are named here and
not copied. The audience rules at the top apply to this output too.

### What happened

- Say what the command did or found in words a user would use, then stop. A
  command that finishes a change ends with a short summary of what was installed
  or changed and what is now active. Anything else it has to report, such as a
  warning or a note about something it left in place, comes before the summary,
  so the summary is the last thing on screen.
- A completion report is a headline with no indent and its details as indented
  `key: value` lines ([cli_report.rs](../apps/rocm/src/cli_report.rs),
  `ActionReport`). A listing is a heading per item with indented `key: value`
  rows under it, as in `rocm services list`. A listing that marks a row with a
  glyph explains it in a `legend:` line (`write_marked_row`, same file).
- The default output is short. `rocm examine` prints a result that fits one
  screen and names the commands for the longer forms. Detail a user does not need
  in order to act, such as folders, runtime keys and package lists, is left to
  `--verbose` or to the listing command that owns it.
- A command that asks before it changes the machine says what it will change,
  then asks `[y/N]` on stdout. An empty answer is no. `--yes` approves ahead of
  time. With neither a terminal on stdin and stdout nor `--yes`, the command
  refuses and changes nothing ([confirm.rs](../crates/rocm-core/src/confirm.rs),
  `require_yes_or_interactive`). `--dry-run`, where a command has it, prints the
  plan and changes nothing.

### The next command

- When there is one obvious next step, the output ends with a line naming it, as
  `rocm examine` and `rocm diagnose` do: ``Next step: run `rocm install sdk`.`` The
  command is written as the user would type it, with a `<placeholder>` only for a
  value the user has to choose. Where no `rocm` command applies, the line is left
  out rather than filled with a vague one.
- A listing row carries the command for that row: `rocm services list` ends each
  server with `logs:` and `stop:` or `restart:` lines, and `rocm diagnose` gives
  each cause an `apply with:` line.
- A refusal that knows the one command which clears it ends with a blank line and
  `Try: <command>`, built by [recovery_hint.rs](../crates/rocm-core/src/recovery_hint.rs).
  The footer names one command. Advice that takes two steps is written by hand.
- Every command the CLI advises must exist and accept the flags it is given;
  [advised_commands.rs](../apps/rocm/src/advised_commands.rs) runs the advice
  through the real argument parser ([AGENTS.md](../AGENTS.md) section 3 states
  the rule).

### `--verbose`

`--verbose` is a flag of single commands, not a global one, and a command's
`--help` says whether it has the flag and what it adds. Without it a command
prints the short form above.

- On `rocm examine`, `rocm model` and `rocm install sdk` it adds detail to the
  same output. `install sdk --dry-run` prints the whole plan with or without it,
  and `examine --verbose` cannot be combined with `--json`.
- On `rocm serve` it does something else: it keeps the terminal attached to the
  server and streams the engine log, the same as `--foreground`.

### `--json`

[json-output.md](json-output.md) owns the rules and the list of commands that
have `--json`. In short:

- It is opt-in per command, and leaving it out never changes the text.
- It prints one JSON document to stdout and nothing else. Progress, warnings and
  other diagnostics go to stderr, so a script can parse all of stdout.
- A failing command prints its error to stderr, prints nothing to stdout and
  exits 1 unless it documents its own code; errors are not JSON today. A command
  without `--json` rejects the flag as a usage error.
- A script reads `--json` and the exit code, not the text, which is written for a
  person.

### Streams, terminals and colour

- stdout carries the result the user asked for and, today, the `[y/N]` prompt.
  stderr carries errors, progress and status. An error is printed as
  `Error: <message>` on stderr and the command exits 1. Terminal control
  characters are removed from it first, because an error can quote text the CLI
  did not write.
- A spinner or status line for a long operation is drawn on stderr, and only when
  stderr is a terminal ([cli_progress.rs](../apps/rocm/src/cli_progress.rs)).
  Piped or redirected, nothing is drawn and no control characters are written.
- A command can print a different form when stdout is not a terminal. `rocm serve`
  shows an animated summary on a terminal and plain `key: value` lines, ending in
  `readiness: <status>`, when piped. The plain form leaves out the notes that
  only the summary carries.
- The CLI's own text has no colour. The escape sequences it writes are the cursor
  control of the terminal-only spinner and of `rocm logs --service <id> --follow`
  when stdout is a terminal. Help and usage errors are styled by clap's defaults.
  Colour that carries meaning is a dashboard rule, above.
- Text the CLI writes is kept to plain ASCII (`...` for an ellipsis, `-` for a
  dash), because a Windows console on a legacy code page turns other punctuation
  into garbage once output is redirected. Tests check this for several commands.
  The spinner is the exemption; the module doc of `cli_progress.rs` says why.

### Exit codes

- 0 is success. 1 is a failure, with the error on stderr. 2 is a command line the
  argument parser rejects, with a usage message on stderr before the command runs.
- A command that needs more says so in its own documentation: `rocm examine
  --check` exits 3 when the machine is not ready to run a model, and `rocm fix`
  publishes a set of its own.
- A typed no at a `[y/N]` prompt exits 5 in the commands that
  `DECLINED_EXIT_CODE` in [confirm.rs](../crates/rocm-core/src/confirm.rs) lists.
  A refusal for lack of a terminal and `--yes` exits 1 in those commands, and 5
  in `rocm fix`.
