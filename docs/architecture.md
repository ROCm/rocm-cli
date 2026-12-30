<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Architecture

This is the high-level map of rocm-cli: what the workspace members are for, how they fit together, where new code goes, and the rules that span more than one file. It is for a contributor who is new to the code base.

It does not describe individual source files: where a file's role needs stating, its `//!` module doc does ([AGENTS.md](../AGENTS.md) section 6 says what a module doc is for). A rule that a check enforces is owned by the check, and this document only names it.

## How the pieces fit

`rocm` is the binary users run. It holds the command line, the chat assistant and the launch of the dashboard, and it links the engine adapters, the dashboard crates and the `rocmd` library. The daemon crate and each engine crate also build binaries of their own. [rocm-core](../crates/rocm-core/src/lib.rs) is the base that `rocm`, `rocmd`, the engines and the dashboard collectors build on.

- **Engines.** Each engine crate is both a library and a standalone engine binary. `rocm` links the three built-in engines (`lemonade`, `vllm`, `aim`) and answers their requests in process. The managed server and the daemon reach them through `rocm`'s hidden `__engine-serve-http` and `__engine-stdio` commands. Any other engine executable (see [engine-plugins.md](engine-plugins.md)) is run with `stdio` and sent JSON on its stdin. [rocm-engine-protocol](../crates/rocm-engine-protocol/src/lib.rs) defines the envelopes these paths carry.
- **Background daemon.** `rocmd` runs the watchers, the managed-service supervisor and the MCP server. `rocm daemon` runs the same library inside `rocm`. The `supervise` command belongs to the `rocmd` binary, and the hidden engine commands belong to `rocm`; daemon code asks `DaemonHost` in [daemon_host.rs](../apps/rocmd/src/daemon_host.rs) which `rocm` and `rocmd` binary to spawn.
- **Anthropic proxy.** The translation proxy in [anthropic_proxy.rs](../apps/rocmd/src/anthropic_proxy.rs) is not a daemon task. `rocm` starts it on a thread of the process that owns the engine, from `run_builtin_engine_serve_http` in [engine_ipc.rs](../apps/rocm/src/engine_ipc.rs), so it lives and dies with the served model.
- **Dashboard.** `rocm dash` runs a separate telemetry daemon inside the dashboard process, through the keeper in [dash_daemon.rs](../apps/rocm/src/dash_daemon.rs): the daemon serves a Unix socket when no other open dashboard does, and an open dashboard takes it over when the owner exits. The daemon runs the collectors on tick cadences and streams NDJSON events over the socket. A replay, a demo and a focused host start no daemon. On Windows there is no daemon socket, and the TUI collects host and GPU metrics in process.
- **Tests and tooling.** `xtask` holds the repository tooling, and `tests/e2e-cucumber` drives the real binaries from Gherkin scenarios.

## Workspace members

Apps:

- **`apps/rocm`.** The `rocm` binary: the clap command tree, a handler module for most commands, and the domains behind them (runtimes and TheRock SDK installs, managed services, the chat assistant and freeform planner, ComfyUI, remote hosts, the dashboard launch).
- **`apps/rocmd`.** The `rocmd` binary and the daemon library `rocm daemon` embeds: the watcher loop and its built-in watchers, the managed-service supervisor, the MCP stdio server, the sandbox-tool runner and the local webhook source.

Shared crates:

- **`crates/rocm-core`.** The base library: host examination and diagnosis (`examine`, `host_gpu`, `diagnose`, `fix`), managed runtimes and service records, and the process, file, download and quoting primitives. Its [lib.rs](../crates/rocm-core/src/lib.rs) re-exports the names callers use as `rocm_core::` paths.
- **`crates/rocm-engine-protocol`.** The engine contract shared by `rocm`, `rocmd` and the engine crates: envelopes, protocol version rule, device and GPU-selection policy, engine-plugin discovery, the endpoint API-key carrier and the stdio client. It is a contract surface, so verify the engines a change affects.
- **`crates/rocm-deps`.** The pinned versions of the third-party runtimes rocm-cli manages, read from [runtime-deps.toml](../runtime-deps.toml) at the workspace root and turned into constants by [build.rs](../crates/rocm-deps/build.rs).

Engines (each exposes the engine protocol):

- **`engines/lemonade`.** Installs the embeddable Lemonade runtime and serves models through `lemond` or a packaged `llama-server`.
- **`engines/vllm`.** Installs vLLM into a managed TheRock runtime with `uv`, then launches, probes and stops the vLLM server.
- **`engines/aim`.** Runs models as Docker containers instead of host processes, so it has no venv, wheel or runtime archive to manage.

Dashboard crates:

- **`crates/rocm-dash-core`.** The pure layer: telemetry, benchmark and protocol types, the collector traits, the derivations over them and the `State` reducer. It has no rendering dependencies and no async types at its type boundary.
- **`crates/rocm-dash-collectors`.** The collectors that do I/O behind `rocm-dash-core`'s traits, and the benchmark load generator.
- **`crates/rocm-dash-daemon`.** The daemon library: [runner.rs](../crates/rocm-dash-daemon/src/runner.rs) drives the collectors and [server.rs](../crates/rocm-dash-daemon/src/server.rs) streams their output to TUI clients.
- **`crates/rocm-dash-tui`.** The dashboard client: the event loop and reducer (`app/`), the chat agent (`agent/`), the screens (`ui/`), and the daemon client and replay source. `rocm` runs it through `app::run`.

Tooling and tests:

- **`xtask`.** Repository tooling, run as `cargo xtask <command>`; each command has its own module, and [main.rs](../xtask/src/main.rs) holds the command tree and dispatch. The hook commands that do not need `rocm-core` are also built into a second binary, `xtask-hooks`, that does not link it; `cargo hooks <command>` runs it. A module named `*_contract.rs` holds static contract tests over repository files, which `cargo test -p xtask` runs.
- **`tests/e2e-cucumber`.** The black-box suite: Gherkin features under `features/` with Rust step definitions that drive `rocm` (and `rocmd` where a scenario needs it) against a mock server or real GPU serving. `cargo xtask e2e` runs it; its [README](../tests/e2e-cucumber/README.md) and [testing.md](testing.md) say how.
- **`crates/e2e-report`.** The HTML and markdown reporting for the suite. It is a separate crate so that `xtask` can use it without the harness's dependency tree.

## Where new code goes

A new subcommand or subsystem gets its own file from day one. It does not grow inside `main.rs` or `lib.rs` awaiting a later extraction.

- **`apps/rocm`.** [main.rs](../apps/rocm/src/main.rs) declares the modules as private `mod`s. A domain module is reached by qualified path (`comfyui::run`), and the `use crate::x::{...}` block in `main.rs` re-imports the handlers reached unqualified.
- **Clap definitions.** The root `Cli` and `Command` are in [cli.rs](../apps/rocm/src/cli.rs), the nested verb enums in [cli/subcommands.rs](../apps/rocm/src/cli/subcommands.rs) and the value enums behind arguments such as `--provider` in [cli_args.rs](../apps/rocm/src/cli_args.rs). Declaration order sets the order of the help lists. [bootstrap.rs](../apps/rocm/src/bootstrap.rs) and [remote/mod.rs](../apps/rocm/src/remote/mod.rs) own their enum and its dispatch instead.
- **Dispatch.** The top-level `dispatch()` in `main.rs` is the match over `Command`. Most arms hand the parsed command to the domain module (`comfyui::run`) or to a `*_cmd.rs` sibling (`engines()` in [engines_cmd.rs](../apps/rocm/src/engines_cmd.rs)); a few short arms have inline bodies.
- **Library crates.** A new subsystem in `rocm-core` is a module declared in [lib.rs](../crates/rocm-core/src/lib.rs): a `pub mod x;`, or a private `mod x;` plus a `pub use x::{...};` of the names callers use.
- **Size.** Source file size is limited and owned by `cargo xtask check-module-size`. A change that would cross the limit splits the file in the same change.
- **Property tests.** A `proptest!` block's saved failure cases are keyed by its source file, so moving the block leaves them behind unless they move in the same commit; [property-tests.md](testing/property-tests.md#saved-failure-cases) says how.

Two extraction patterns exist, and new code uses the first. A *domain extraction* moves a subsystem into its own file, which owns its types and is reached by qualified path (`therock.rs`, `comfyui.rs`, `providers.rs`). A *mechanical relocation* moves a `pub(crate) fn` out verbatim, with shared types staying at the crate root; it keeps a diff small and easy to review, and the moved code keeps the unqualified re-import form its call sites had (`update_cmd.rs`). A cluster that is large enough to own types takes them along. Which pattern a file arose under is not a rule it is judged by.

Before adding a helper, look for an existing one. A helper that two crates need goes to the lowest crate both may depend on, normally `rocm-core`. [AGENTS.md](../AGENTS.md) section 6 owns this rule and the other guardrails, among them strict GPU-required behavior, and `cargo xtask check-duplicate-helpers` reports copies.

## Rules that span files

Layering:

- **Crate edges.** `cargo xtask check-crate-edges` ([crate_edges.rs](../xtask/src/crate_edges.rs)) fails when a first-party dependency edge is missing from its allowlist, or listed but gone. Its module doc states the layering the list encodes. Dev-dependencies are exempt.
- **Import direction.** Where an import would close a module cycle that was broken on purpose, a rule in [module_import_contract.rs](../xtask/src/module_import_contract.rs) forbids it. It covers the freeform planner and the leaf modules it shares with `chat` in `apps/rocm`, which must not import `chat`, and the one-way order of the subprocess modules in `rocm-core`: [command_capture.rs](../crates/rocm-core/src/command_capture.rs), then [process.rs](../crates/rocm-core/src/process.rs), then [probe_exec.rs](../crates/rocm-core/src/probe_exec.rs), with `rocm_capture.rs` above the first two.

State and wire formats:

- **Engine state files.** `rocm_core::merge_json_state_file` and `rocm_core::write_json_state_file` ([endpoint_readiness.rs](../crates/rocm-core/src/endpoint_readiness.rs)) write an engine state file under one lock per state directory.
- **Atomic writes.** A new atomic file write or symlink swap goes through [atomic_write.rs](../crates/rocm-core/src/atomic_write.rs).
- **Engine startup markers.** The vLLM startup markers (`VLLM_OOM_DETECTED_PREFIX`, `VLLM_FATAL_STARTUP_DETECTED_PREFIX`) are constants in `rocm-core`, so the engine that writes them into its failure text and the `rocm-core` log-tail readers that recognise them share one definition.
- **vLLM port diagnostics.** On a Linux first launch the CLI hands the vLLM adapter a snapshot of the sockets on the engine's port in `HANDOVER_PORT_SNAPSHOT_ENV` (defined in `rocm-engine-protocol`, set in [spawn.rs](../apps/rocm/src/service_launch/spawn.rs) and read in [process.rs](../engines/vllm/src/process.rs)). The lines rocm writes at the head of a vLLM service log start with `LOG_LINE_PREFIX` ([port_sockets.rs](../crates/rocm-core/src/port_sockets.rs)), which [serve_progress.rs](../apps/rocm/src/serve_progress.rs) leaves out of the startup label.
- **Runtime registry.** `write_runtime_manifest` in [runtime_registry.rs](../apps/rocm/src/runtime_registry.rs) writes a registry entry. The serde shapes of `InstalledRuntimeManifest` and `ActiveRuntimeMarker` are on-disk contracts.
- **Dashboard recordings and wire.** `PersistedEntry` in [persist.rs](../crates/rocm-dash-core/src/persist.rs) is the recording format: the daemon writes it and the TUI replays it. `PROTOCOL_VERSION` in [protocol.rs](../crates/rocm-dash-core/src/protocol.rs) is the daemon-to-TUI wire version. The daemon and the TUI each keep a copy of the NDJSON framing, because the TUI does not depend on the daemon, so a framing change goes in both transport.rs files.

Policy:

- **GPU required.** There is no silent CPU fallback ([AGENTS.md](../AGENTS.md) section 6). For Lemonade the policy is in [device_policy.rs](../engines/lemonade/src/device_policy.rs) and [llamacpp_backend.rs](../engines/lemonade/src/llamacpp_backend.rs).
- **Failure catalog.** `RECIPES` in [fix/catalog.rs](../crates/rocm-core/src/fix/catalog.rs) and the `CHECKERS` table in [diagnose/catalog.rs](../crates/rocm-core/src/diagnose/catalog.rs) are the failure modes. Add or re-scope one in the CLI first, then in the `skills/rocm-doctor` docs (AGENTS.md section 7).
- **amd-smi.** [amd_smi.rs](../crates/rocm-core/src/amd_smi.rs) gates a launch of `amd-smi` on a bounded `/dev/kfd` pre-flight, and [amd_smi_launch_contract.rs](../xtask/src/amd_smi_launch_contract.rs) is the check on where the binary is resolved; its module doc states the rule.
- **Host facts.** [host_gpu.rs](../crates/rocm-core/src/host_gpu.rs) and [examine.rs](../crates/rocm-core/src/examine.rs) are two stacks that read some facts twice; [host-probing.md](host-probing.md) says which copy survives. [hardware_root.rs](../crates/rocm-core/src/hardware_root.rs) resolves host paths for the probes that use it, so the e2e suite, which runs a build with the `e2e-test-hooks` feature, can re-root them under a simulated host.

`apps/rocm` domains:

- **Chat and the freeform planner.** `chat/turn.rs` is the top of the `chat/` call graph, and `freeform_planner.rs` and the leaf modules it shares with `chat` never import `chat`. A freeform plan is built once and that value is executed, because a cloud planner may not be deterministic. `validate_serve_command_safety` in [tool_policy.rs](../apps/rocm/src/tool_policy.rs) holds the rules a model-proposed `serve` must pass.
- **Services.** Crash versus stop is decided from the stop markers, not from the `status` string ([managed_service_status.rs](../apps/rocm/src/managed_service_status.rs)). Every next-step hint that names a `rocm services` command is built in [service_hints.rs](../crates/rocm-core/src/service_hints.rs) in `rocm-core`; a guard test in [advised_commands.rs](../apps/rocm/src/advised_commands.rs) fails a hint typed anywhere else. The dashboard TUI cannot depend on `rocm-core`, so it keeps a copy in [ui/service_hints.rs](../crates/rocm-dash-tui/src/ui/service_hints.rs), held to the builders by a test in `apps/rocm`.
- **Dashboard seam.** `rocm-dash-tui` may not depend on `rocm-core` in normal builds. `rocm-core` data reaches it as plain values in `ResolvedArgs`, which [dash.rs](../apps/rocm/src/dash.rs) fills at launch, and through two traits: `RocmToolExecutor` ([tool_exec.rs](../crates/rocm-dash-tui/src/tool_exec.rs), implemented in [dash_seam.rs](../apps/rocm/src/dash_seam.rs)) and `ManagedRegistryProbe` ([registry_probe.rs](../crates/rocm-dash-tui/src/registry_probe.rs), implemented in [dash.rs](../apps/rocm/src/dash.rs)). A value the TUI copies from the CLI, such as the default serve port, is held equal to its original by a test in `apps/rocm`, which depends on both sides.
- **Dashboard approvals.** A mutating action in a manager screen stages an `ApprovalRequest` and the job starts on approval; the `rocm` CLI does the mutation. Chat tool calls go through a separate approval on the same modal. The bench-run form, which starts `rocm bench load`, starts without one.

## Shared components

Look here before hand-rolling output or UI, and read a component's source file for where it does not apply. The CLI and the dashboard have separate sets, and they are not interchangeable: the CLI spinner and the dashboard spinner are different components.

`rocm-core`:

- [confirm.rs](../crates/rocm-core/src/confirm.rs): the `[y/N]` prompt, shared by the CLI and [fix/consent.rs](../crates/rocm-core/src/fix/consent.rs), and `require_yes_or_interactive`, the guard in front of a `--yes`-gated command.
- [recovery_hint.rs](../crates/rocm-core/src/recovery_hint.rs): the `Try: <command>` footer of a refusal.
- [exit_code.rs](../crates/rocm-core/src/exit_code.rs): the exit codes `rocm` ends with. A command takes its code from this table.

CLI, in `apps/rocm`:

- [cli_report.rs](../apps/rocm/src/cli_report.rs): `ActionReport` for the completion report, `write_marked_row` for a listing with a marker column, and `JsonOrText` (or `print_json` / `write_json`, where the text form is built apart from the JSON value) for a `--json` flag.
- [cli_progress.rs](../apps/rocm/src/cli_progress.rs): `Spinner` and `AnimatedSpinner` for progress on a terminal.

Dashboard, in `crates/rocm-dash-tui/src/`:

- [ui/approval.rs](../crates/rocm-dash-tui/src/ui/approval.rs): the approval prompt.
- [ui/job_console.rs](../crates/rocm-dash-tui/src/ui/job_console.rs) and [ui/spinner.rs](../crates/rocm-dash-tui/src/ui/spinner.rs): the running-job surface and its progress display.
- [ui/panel.rs](../crates/rocm-dash-tui/src/ui/panel.rs): bordered panels, popups and their geometry.
- [ui/theme.rs](../crates/rocm-dash-tui/src/ui/theme.rs): the status-to-color mapping.
- [ui/widgets.rs](../crates/rocm-dash-tui/src/ui/widgets.rs): text-field editing and `shortcut_key` for letter shortcuts. `cargo test -p xtask dash_text_edit_contract` fails a hand-rolled text edit elsewhere.
- [app/scroll.rs](../crates/rocm-dash-tui/src/app/scroll.rs): `ScrollState` for a scrollable surface with a known bound.
