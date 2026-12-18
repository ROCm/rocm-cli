<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Plain-language requests, MCP, and telemetry

This page describes three interfaces that `rocm --help` does not explain: asking
`rocm` for something in plain words, connecting a Model Context Protocol (MCP)
client to `rocmd`, and the telemetry setting. ROCm CLI is a Tech Preview, and
all three might change.

## Plain-language requests

Quote a request and pass it to `rocm`:

```
rocm "what is the comfyui status"
```

`rocm` reads the request, works out which `rocm` command it asks for, and either
answers it or prints a plan. It does not start a chat and it does not use a
language model unless you configure a planner provider (see
[Provider-assisted plans](#provider-assisted-plans)).

### How `rocm` decides a request is plain language

The arguments are treated as a request when the first word is not the name of a
`rocm` command and does not start with `-`. Quote the whole request so that your
shell passes it as one argument. `rocm "serve qwen"` plans a launch, while
`rocm serve qwen` runs the `serve` command. A mistyped command name, such as
`instal` for `install`, gets the usual "did you mean" usage error and is not
planned.

The built-in matching looks for keywords. It recognizes requests to:

- serve a model, as in `rocm "serve qwen"`;
- install the ROCm SDK into a folder you name, as in
  `rocm "install TheRock into /path/to/folder"`. Without a folder it asks for
  one and plans nothing;
- install the driver, or on Windows report its state;
- check for updates. A request is an update request only when it contains the
  word update. Then `apply` or `upgrade` in the request makes the plan apply
  the update instead of only checking. A request such as "upgrade rocm" that
  does not contain the word update matches nothing and prints the no-action
  plan;
- uninstall;
- check ComfyUI status or logs, start ComfyUI, or install it;
- inspect or report the status of ROCm, the GPU, or this machine.

Any request that mentions the driver is planned as a driver request, even one
that only asks for its status. On Linux that plan ends with
`rocm install driver --yes`, which installs the driver, or with
`rocm install driver --dkms --yes` when the request also contains the word
dkms. To read the driver's state, run `rocm examine`.

### What you get back

Only two kinds of request are answered directly, without a plan: a request to
inspect or report the status of ROCm, the GPU, or this machine, which prints a
status summary, and a request for ComfyUI's status or logs. The ComfyUI example
above ends with `Nothing was changed.`

Every other request prints a request plan, including a request that only reads
state. A request to check for updates, for example, prints a plan whose one step
is `rocm update`, and does not run it. Printing a plan changes nothing. This is
the plan for `rocm "serve qwen"` on one machine:

```
request plan
  request: serve qwen
  planner: hybrid-parser-v1
  tool_schema: rocm-tools-v0
  intent: serve
  confidence: high
  approval: required before launch; plan rendering is read-only
  parsed:
    model: Qwen3-4B-Instruct-2507-GGUF
    engine: lemonade
    device_policy: gpu_required
    mode: managed
    model_alias: qwen
    recipe_source: recipe_index
    recipe_dtype: gguf
  plan:
    1. Inspect host/runtime state
       tool_call: rocm examine
       approval: not required
       reason: read-only inspection
    2. Show local model engines
       tool_call: rocm engines list
       approval: not required
       reason: read-only engine list
    3. Launch local endpoint
       tool_call: rocm serve Qwen3-4B-Instruct-2507-GGUF --engine lemonade --device gpu_required --managed
       approval: required
       reason: starts or changes a local serving process
  next_tool_call: rocm serve Qwen3-4B-Instruct-2507-GGUF --engine lemonade --device gpu_required --managed
  next_tool_approval: required
  note: Final execution must come from the structured tool call shown above.
  note: GPU-preferred recipe policies are treated as GPU required; no CPU fallback is implied.
  note: recommended local assistant path for low-VRAM ROCm machines
```

The model and engine in the plan depend on your machine and on the model
catalog, and the `parsed:` fields and the `note:` lines depend on the request
and the model too. Every step is an ordinary `rocm` command with its own
approval rules.
To act on the plan, run the `next_tool_call:` command yourself, or let `rocm` run
it as described below.

A request that matches nothing, such as `rocm "tell me a joke"`, prints a plan
with `No ROCm action selected.`, a note that suggests `rocm --help`, and exits
with status 0.

### Running the plan

Put `--yes` first to run the plan's next step:

```
rocm --yes "serve qwen"
```

- `--yes` must be the first argument. It is only accepted for plain-language
  requests; a structured command refuses it.
- Only the last step of the plan runs, the one printed as `next_tool_call:`. The
  read-only steps before it are shown and are not run.
- A step that still contains a placeholder such as `<model>` is not run.
- For an SDK install, `rocm` adds `--approve-replacing-active-default` so that
  the new runtime can replace the active one, and says so in the output. It does
  not add `--yes` to the install, so the system-package installs that need `sudo`
  are not approved.

The last step can change or remove things. For a driver request on Linux it is
`rocm install driver --yes` (`rocm install driver --dkms --yes` when the request
also contains the word dkms), and for an uninstall request it is
`rocm uninstall --yes`. Read the plan before you add `--yes`.

### Provider-assisted plans

When the built-in matching is not confident about a request, or leaves a
placeholder in the next step, and a planner provider is configured, `rocm` asks
that provider to choose one `rocm` call. Set one with
`rocm config set-planner-provider local|openai|anthropic`. A cloud provider also
needs `rocm config enable-provider <provider>` and a key from
`rocm config set-provider-key <provider>`.

- The request text and the built-in guess are sent to the provider. With
  `openai` or `anthropic` they leave your machine.
- The provider can choose only `examine`, `engines list`, `install sdk`,
  `install driver`, `update`, `serve`, or `uninstall`. The call must be a valid
  `rocm` command, and a `serve` call is checked against the serve safety rules.
  The call is checked before it is shown.
- `--yes` does not run a provider-assisted plan. Read the plan, then run the
  command it shows yourself.
- If the provider cannot resolve the request, the built-in plan is shown with a
  note saying why.

Without a planner provider, the built-in plan is always the one shown.

### Limits

- This is not a chat or a general assistant. Use `rocm chat` for a conversation.
- Only the requests listed above are recognized.
- `rocm --help` does not mention this mode.

The assistants in `rocm chat`, the dashboard, and the planner follow the rules in
[LLM tool use](https://github.com/ROCm/rocm-cli/blob/main/docs/llm-tool-use.md):
inspect first, and pause for approval before any change.

## Connect an MCP client

`rocmd` can serve ROCm CLI's tools to an MCP client. The server talks over
standard input and output, so the client starts it as a child process. It is not
meant to be run by hand in a terminal.

The command is:

```
rocmd mcp-server
```

The installer places `rocmd` next to `rocm`. Most clients that start a stdio
server ask for a command and its arguments: here the command is `rocmd`, or its
full path if the client does not use your `PATH`, and the argument is
`mcp-server`. How a particular client stores that setting differs from client to
client, and this page does not cover any one of them.

The server reads one JSON-RPC 2.0 message per line and writes one per line. It
answers `initialize`, `ping`, `tools/list`, and `tools/call`, advertises the
tools capability only, ignores notifications, and answers any other request with
a "method not found" error. It echoes the protocol version the client asks for and uses
`2025-03-26` when the client names none. A tool that runs a `rocm` command is
given two minutes to finish.

### Tools

Ten of the tools below run a `rocm` command. When the server is started as the
standalone `rocmd`, it runs them through the `rocm` installed in the same
folder; see [tools that run a `rocm` command](#tools-that-run-a-rocm-command).

Eleven tools only read:

| Tool | What it does |
|---|---|
| `examine` | Read the host summary. |
| `bridge_snapshot` | Read the host summary, engines, services, automations, and GPU data together. |
| `gpu_snapshot` | Read the `amd-smi` GPU snapshot, if `amd-smi` is available. |
| `engines` | List the serving engines and whether each is installed. |
| `services` | List the managed model servers and their status. |
| `service_logs` | Read the tail of a managed server's log (`service_id`, and `lines` up to 500). |
| `automations` | Read the automation status and recent events (`event_limit` up to 64). |
| `natural_language_plan` | Turn a plain-language request into a plan, the same text that `rocm` prints for a quoted request. It does not run the plan. |
| `rocm_command` | Run a read-only `rocm` command given as arguments. A command that changes state is refused. |
| `update_check` | Run `rocm update` to check for updates. |
| `install_sdk_dry_run` | Run `rocm install sdk --dry-run`. |

`rocm_command` accepts these `rocm` commands, and refuses every other one:

- `examine`, `version`, `model` (and its alias `models`), and `logs`, with any
  arguments;
- `update`, unless `--apply` is among the arguments;
- `uninstall`, only with `--dry-run`;
- `runtimes`, alone or with `list`, and `runtimes uninstall` or
  `runtimes remove` with `--dry-run`;
- `engines`, only with `list`;
- `services`, alone or with `list` or `logs`;
- `automations`, alone or with `list`;
- `config`, only with `show`;
- `comfyui`, alone or with `status` or `logs`;
- `storage`, alone or with `report`;
- `setup`, alone or with `status`;
- `remote`, only with `targets`, `doctor`, or `status`.

Only some of these have a subcommand named `status`: `comfyui`, `setup`, and
`remote`. The others take the `list`, `logs`, `show`, or `report` form shown
above.

The check also lets `comfyui log` (singular) through, but the CLI has no such
subcommand, so the call fails when the command runs.

It also accepts `daemon` with any arguments. That is a gap, not a read-only
command: `rocm daemon --status` only prints a snapshot, but `rocm daemon` alone
starts the automation supervisor in the foreground, so do not rely on
`rocm_command` to refuse it.

Six tools change state:

| Tool | What it does | `destructiveHint` |
|---|---|---|
| `install_sdk` | Install a TheRock SDK, with `--approve-replacing-active-default`. | true |
| `install_engine` | Run `rocm engines install`. | false |
| `launch_server` | Run `rocm serve --managed`. A host other than loopback is refused unless `allow_public_bind` is true. | true |
| `stop_server` | Stop a managed server. | true |
| `watcher_enable` | Run `rocm automations enable`. | false |
| `watcher_disable` | Run `rocm automations disable`. | false |

### The server does not ask for confirmation

Every tool lists `readOnlyHint` and `destructiveHint` in its annotations, and
the six tools above have `readOnlyHint: false`. The server itself does not ask
before it runs one: a `tools/call` for such a tool runs when it arrives. The
confirmation is the client's job. Configure your client to ask you before every
call to a tool whose `readOnlyHint` is false, and connect only clients you trust
to do so.

### Tools that run a `rocm` command

Ten of the tools run a `rocm` command: `examine`, `natural_language_plan`,
`rocm_command`, `update_check`, `install_sdk_dry_run`, `install_sdk`,
`install_engine`, `launch_server`, `watcher_enable`, and `watcher_disable`. When
the server is started as the standalone `rocmd`, it runs the command through
the `rocm` installed in the same folder as `rocmd`. Keep the two binaries
together: with no `rocm` there, the tool answers with an error that names the
file it looked for.

The other seven tools do not run `rocm`: `bridge_snapshot`,
`gpu_snapshot`, `engines`, `services`, `service_logs`, `automations`, and
`stop_server`.

### Calling a tool from a shell

Two commands are hidden from `--help`. Their behavior is not promised during the
Tech Preview.

- `rocmd mcp-call <tool> --arguments-json '{...}'` runs one tool and prints its
  result as JSON. `rocmd mcp-tools-json` prints the tool definitions.
- `rocm mcp-call <tool> --arguments-json '{...}'` does the same inside `rocm`.

Both refuse the six tools that change state unless you add `--allow-mutation`.

## Telemetry

`rocm config set-telemetry local|off` sets the telemetry mode. The default is
`local`, and the value is stored as `telemetry.mode` in `config.json`. The
command's help describes the two values like this:

- `local`: collect GPU telemetry on this machine only; nothing leaves the
  device.
- `off`: disable telemetry collection entirely.

Today the setting gates whether `rocmd` collects GPU data, in two places:

- the snapshots that `rocmd mcp-server` returns: the `gpu_snapshot` and
  `bridge_snapshot` tools;
- the automation watchers that `rocmd` runs: `gpu-metrics` and
  `gpu-thermal-protect` read the same GPU snapshot each time an enabled one of
  them is due.

With `local`, `rocmd` runs `amd-smi` on this machine to fill the GPU part of a
snapshot, whether a client asks for it or a watcher is due. With `off`, the GPU
part is replaced by a note that GPU telemetry is disabled by the configuration,
and `amd-smi` is not run. The `gpu-metrics` watcher then raises a
`gpu.metrics_unavailable` event that carries that note, and `gpu-thermal-protect`
has no readings, so it raises no thermal or memory pressure events. Turning
telemetry off therefore also stops those two watchers from acting on GPU data.

The tools of the same names in `rocm chat` do not collect GPU data in either
mode: their GPU part is always empty and `amd-smi` is never run. The setting
changes only the note they return, which is either that GPU telemetry is
disabled by the configuration, or a pointer to `rocm examine` for the local GPU
summary.

`rocm config show` and `rocm config set-telemetry` print what the mode means:

- `local`: `local amd-smi inspection only; no external reporting is implemented`
- `off`: `disabled; no local polling or external reporting is implemented`
- any other value: ``unknown mode treated as disabled; set `rocm config set-telemetry local|off` ``

The stored value is read with surrounding whitespace removed, and an empty value
counts as `local`. Hand edits of `config.json` such as `""`, `"   "`, or
`"LOCAL"` therefore still leave telemetry on. `local` and `off` are matched
without regard to case. Any other value, such as `"on"`, is treated as
disabled, and `rocm config show` prints the third line above for it.
`rocm config set-telemetry` accepts only `local` or `off`.

Nothing else reads the setting, apart from `rocm config` itself. `rocm examine`, `rocm dash` and its daemon
(configured under `dashboard.daemon` in `config.json`), downloads, the update
check, and the requests `rocm chat` sends to a provider you configured do not
read it.

`rocm diagnose --report` shows what this machine would contribute to a problem
report and sends nothing. `rocm diagnose --report --send` opens a prefilled mail
with that same content, and it leaves your machine only when you send it
yourself. See `rocm diagnose --help`.
