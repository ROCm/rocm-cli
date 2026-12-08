<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# E2E Tests (cucumber-rs)

Behavioral end-to-end tests using [cucumber-rs](https://github.com/cucumber-rs/cucumber) — Gherkin `.feature` files backed by Rust step functions.

## Architecture

```
.feature files (Gherkin)  →  step functions (Rust)  →  rocm / configured rocmd / mock server
```

Scenarios exercise `rocm` and, where required, an explicitly configured
`rocmd` as black boxes — no imports from the rocm-cli codebase. Mock-tier tests
use an in-process axum server; GPU-tier tests run real model serving.

## Prerequisites

- Rust toolchain (cargo)
- A Linux host, native or WSL2, or a native Windows host; the tags decide which scenarios apply on each ([CI lanes](#tags-and-per-scenario-expectations)). Every Windows CI lane sets `ROCM_CLI_BINARY`, so `cargo xtask e2e`'s own build step is not run on Windows in CI.
- For GPU-tier tests: an AMD GPU with ROCm drivers ([Running tests](#running-tests) says which `rocm` binary is tested)

## Directory layout

```
tests/e2e-cucumber/
├── Cargo.toml                    # crate definition, dependencies
├── README.md
├── expectations.toml             # per-scenario known-bug (xfail) matrix, keyed by @id
│
├── features/                     # .feature files — one per feature area
│   ├── chat.feature
│   ├── examine.feature
│   ├── model_serving.feature
│   ├── rocm_doctor_skill.feature # skill↔CLI contract (see below)
│   └── runtime_setup.feature
│
├── tests/                        # test binary + step modules
│   ├── e2e.rs                    # World struct, runner, expectation reconciliation, Drop cleanup
│   └── e2e/                      # step functions — one file per feature area
│       ├── chat_steps.rs
│       ├── examine_steps.rs
│       ├── planner_steps.rs      # planning-assistant scenarios (scripted chat mock)
│       ├── runtime_steps.rs
│       ├── serving_steps.rs
│       └── skill_steps.rs
│
└── src/                          # shared test infrastructure
    ├── lib.rs
    ├── capability.rs             # host capability probe (OS / GPU / effective engine)
    ├── expectation.rs            # tag parsing + pass/xfail/skip resolution
    └── mock_server.rs            # axum mock OpenAI server (fixed stub, or a scripted reply per chat request)
```

## Running tests

The `cargo xtask e2e` task builds the release `rocm` and `rocmd` binaries and
runs the suite. Extra arguments after `--` are forwarded to the cucumber CLI.

```bash
# All features:
cargo xtask e2e

# Filter by scenario name (bypasses capability gating; see below):
cargo xtask e2e -- -n "model name"

# Stop on first failure:
cargo xtask e2e -- --fail-fast

# With pre-built binaries (skips the build step). Build them with the test
# hooks, or the scenarios that need them fail for want of them. Without a
# `-n`/`--tags` filter, `@requires-oom-fault-injection` scenarios skip in this
# mode whatever the binary carries:
cargo build --release -p rocm -p rocmd --features rocm/e2e-test-hooks
ROCM_CLI_BINARY=./target/release/rocm \
ROCM_CLI_ROCMD_BINARY=./target/release/rocmd \
cargo xtask e2e
```

Prebuilt mode requires only `ROCM_CLI_BINARY` for scenarios that invoke
`rocm`. Scenarios backed by `rocmd`, such as artifact prefetch, additionally
require an explicit matching `ROCM_CLI_ROCMD_BINARY`; the harness does not
infer a sibling executable. Lifecycle packaging requires both prebuilt binaries
to be in the same directory because `xtask package` consumes one `ROCM_BIN_DIR`;
the harness rejects separate directories instead of silently packaging a
different `rocmd`.

The default run is fast: it excludes the expensive, OS-mutating `@lifecycle`
release-install scenarios (packaging + the real installer + install/uninstall).
Run only the matching lifecycle set for the current host through the harness:

```bash
E2E_INCLUDE_LIFECYCLE=1 E2E_ONLY_LIFECYCLE=1 cargo xtask e2e
```

On a machine with an AMD GPU, a plain run still skips every
`@requires-real-gpu` scenario: the default hardware mode is `simulated`. Opt in
to the real-hardware scenarios the way the self-hosted GPU lanes do:

```bash
E2E_HARDWARE=real cargo xtask e2e
```

To run roughly what [ci.yml](../../.github/workflows/ci.yml)'s `windows-release` job runs, which also folds in
the non-`@lifecycle` scenarios its `E2E_ALSO_RUN_IDS` names (the step's comment
says why, and the job's steps are the exact reference), run the following. Like
that job, it tests the plain release build, without the e2e test hooks:

```powershell
cargo build --release -p rocm -p rocmd -p rocm-engine-lemonade -p rocm-engine-vllm -p xtask
$env:ROCM_CLI_BINARY = "$PWD\target\release\rocm.exe"
$env:ROCM_CLI_ROCMD_BINARY = "$PWD\target\release\rocmd.exe"
$env:E2E_INCLUDE_LIFECYCLE = "1"
$env:E2E_ONLY_LIFECYCLE = "1"
$env:E2E_ALSO_RUN_IDS = "comfyui-uv-install-failure-names-log,comfyui-uv-install-progress-streamed,comfyui-ambiguous-runtime-actionable,serve-vllm-refused-on-native-windows,serve-vllm-install-refused-on-native-windows,serve-vllm-install-with-runtime-refused-on-native-windows,runtime-lifecycle-side-by-side-across-packaging-change,runtime-lifecycle-side-by-side-uninstall-keeps-the-others,runtime-lifecycle-side-by-side-shared-name-refused"
cargo xtask e2e
```

A green run does not show that every scenario ran: a scenario that resolves to skip, such as an opt-in set whose variable is not set or a capability the host lacks, leaves the run green. The run writes `results/platform.json` (`PlatformManifest` in [`src/expectation.rs`](src/expectation.rs)) with the probed host capability and every scenario's resolution, so a skipped scenario and its reason can be read there. A `-n`/`--tags` filter bypasses that resolution, as described under "Lane verdict" below, and a run with `ROCM_CLI_BINARY` set tests that prebuilt binary instead of building the change.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ROCM_CLI_BINARY` | set by `cargo xtask e2e` after its release build; otherwise `rocm` on PATH | Path to the rocm binary under test |
| `ROCM_CLI_ROCMD_BINARY` | set by `cargo xtask e2e` after its release build | Path to the rocmd binary required by rocmd-backed scenarios; explicit in prebuilt mode |
| `ROCM_CLI_CONFIG_DIR` | (temp dir) | Isolated config directory per scenario |
| `ROCM_CLI_DATA_DIR` | (temp dir) | Isolated data directory per scenario |
| `ROCM_CLI_CACHE_DIR` | (temp dir) | Isolated cache directory per scenario |
| `E2E_HARDWARE` | `simulated` | `simulated` or `real`. `real` also runs the `@requires-real-gpu` scenarios (on a host with a usable AMD GPU); any other value aborts the run. See ["Simulated and real GPU hardware"](#simulated-and-real-gpu-hardware) |
| `E2E_PROBE_TIMEOUT_SECS` | 120 | How long each capability-probe command (`rocm examine`, `rocm engines list`) may run before it is killed and the run is refused: whole seconds ≥ 1; anything else uses 120. The post-run version probe (`collect_versions`) uses the same deadline but fails quietly, only blanking the version columns, and does not refuse the run |
| `E2E_EXPECT_GPU` | unset (undeclared) | Whether the lane has a GPU: `1` = GPU expected, `0` = deliberately none, unset or empty = no claim; any other value fails the run. Set on every self-hosted CI lane; see "Lane verdict" below |

### Lane verdict

Scenarios that resolve to skip never reach `report.json`, so scenario results
alone cannot tell a lane that tested its GPU from one on which every GPU
scenario was skipped. The harness checks the run itself, before and after the
scenarios:

- **Before any scenario runs**, it fails when the capability probe could not
  read the binary under test, naming the command and saying why:
  `rocm examine` or `rocm engines list` could not be started (with the error),
  or could not be waited on, exited non-zero (with the exit
  status and the tail of its stderr), printed nothing, was still running after
  `E2E_PROBE_TIMEOUT_SECS` (default 120; it is killed, and the message gives
  the deadline and the stderr tail so far), or exited but left its output
  open, held by a process it started (with the stderr tail so far). On a lane
  that sets `E2E_EXPECT_GPU=1` it also fails when the probe found no usable AMD
  GPU, naming the detected gfx target, WSL flag, driver status and visibility
  mask it decided from. A run refused here writes no `platform.json`; its
  `report.json` is already there, empty, because `run_suite` in
  [`tests/e2e.rs`](tests/e2e.rs) creates it before calling
  `lane_verdict::preflight`, and on every self-hosted lane that ran its suite
  the results upload step is gated on `always()`, so the
  consolidated report shows the lane as EMPTY.
- **After the run**, it fails when no scenario executed (for example a `-n`
  filter that matches nothing), and on an `E2E_EXPECT_GPU=1` lane when no
  `@requires-gpu` (or `@requires-real-gpu`) scenario executed. GPU scenarios
  the run's own configuration leaves out (`@nightly`, `@merge-queue`, or
  anything outside an `E2E_ONLY_LIFECYCLE` selection) still count as resolved
  but never as executed, so `E2E_EXPECT_GPU=1` with `E2E_ONLY_LIFECYCLE=1` and
  no GPU scenario selected fails by design. The reason is also recorded as
  `lane_failure` in `platform.json`, so the consolidated report shows the lane
  as FAIL, even when every scenario it resolved was a skip, and gives the reason
  under "Needs attention: platforms" (in both the step summary and the HTML
  report) and in the lane's section of the HTML report.

`E2E_EXPECT_GPU=0` is for a lane that deliberately has no usable GPU, such as
the WSL lanes: the harness prints a note that `@requires-real-gpu` scenarios are not
applicable, and a note that the declaration is stale if the probe finds a GPU
anyway; neither fails the run. Both checks are in
[`src/lane_verdict.rs`](src/lane_verdict.rs).

A cucumber `-n`/`--name` or `--tags` filter on the command line replaces the
harness's own scenario filter, so the scenarios it selects run without the
capability gating, the opt-in sets and the expectation matrix described below,
and the after-run GPU check does not apply. Use it to run a known scenario on a
host that can satisfy it; use `E2E_ONLY_LIFECYCLE` with `E2E_ALSO_RUN_IDS` to
select scenarios with the gating kept.

## Simulated and real GPU hardware

The cucumber suite runs in one of two hardware modes, chosen by
`E2E_HARDWARE`:

- `simulated` (the default, and what every GitHub-hosted run uses) — a scenario
  that needs a GPU describes the host it wants itself, by planting a simulated
  one. Steps that would otherwise use the runner's own GPU — `a model is served
  in the background` and `a managed runtime is active` off a simulated machine —
  take the GPU-less path a GitHub-hosted runner takes (a mock server, no SDK
  install), so a GPU box runs the same checks. The host probes a simulated
  machine does not replace are listed below.
- `real` — set by the self-hosted GPU lanes and by the shared-GPU-queue lanes'
  [run-e2e-lane.sh](../../scripts/run-e2e-lane.sh). Scenarios tagged
  `@requires-real-gpu`, whose premise a simulated host cannot provide (a model
  generating tokens on a device, a runtime really installed for it, the real
  machine's own detection), run only here, and still only on a host with a
  usable AMD GPU.

Any other value aborts the run, so a misspelt `real` cannot silently skip the
real-GPU scenarios. A missing one would skip them just as quietly, so
`every_self_hosted_lane_runs_the_real_gpu_scenarios` in
[workflow_contract.rs](../../xtask/src/workflow_contract.rs) fails when a
self-hosted lane does not set `E2E_HARDWARE: real`, when a WSL lane does not
forward it through `WSLENV`, when anything else in a workflow sets it (a
GitHub-hosted job, the workflow-level `env:`, a `run:` script), or when
[run-e2e-lane.sh](../../scripts/run-e2e-lane.sh), which the shared-GPU-queue
lanes run, stops exporting it, exports it only after running the suite, or
names it on any other line. To run them locally on a GPU host:

```bash
E2E_HARDWARE=real cargo xtask e2e
```

A scenario describes its machine with a Given step — `a machine with an AMD
Instinct GPU`, `a machine with two AMD Instinct GPUs`, `a machine with eight AMD
Instinct GPUs`, `a bare-metal Linux
machine with an AMD GPU`, `a WSL machine with an AMD GPU passed through`, `a
Linux machine with no AMD GPU` (see
[simulated_host_steps.rs](tests/e2e/simulated_host_steps.rs)).
The step writes a directory laid out as the kernel lays out `/dev`, `/sys` and
`/proc` ([simulated_host.rs](src/simulated_host.rs)) and
hands it to the binary in `ROCM_CLI_TEST_HOST_ROOT`, which the hardware probes
read in place of `/`. Only an `e2e-test-hooks` build (which `cargo xtask e2e`
produces) honours it — see [release-trust.md](../../docs/release-trust.md).

The programs the CLI asks about the machine — `uname`, `lsmod`, `modinfo`,
`ldconfig`, `lspci`, `rocminfo`, `rocm_agent_enumerator`, `amd-smi`, `mpirun`,
`mokutil`, the kernel log (`journalctl`, `dmesg`), and the WSL interop shells
(`powershell.exe`, `powershell`, `pwsh.exe`, `cmd.exe`) — are taken off the
real `PATH` (`HOST_TOOLS` in the same file).
The ones the simulated machine has come back as the `fake-host-tool` stand-in,
answering from canned output stored in the same directory; the ones it lacks
are simply absent. The runner's own GPU scoping (`HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `ROCM_PATH`, ...) is unset and `HOME` points into the
scenario, so a GPU runner's GPUs, hardware tools and installs cannot answer
for the simulated machine. Every command on it also runs with
`ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK=1`, so the planted runtime is never
looked up online for a newer build (serve-11 asserts this). A `serve` on it
reaches the `fake-vllm` stand-in planted as the managed runtime's `vllm`. Container detection reads its markers
(`/.dockerenv`, `/run/.containerenv`, `/proc/1/cgroup`) under the same root, so a
simulated machine is never in a container.

What is not simulated: package-manager state (the ROCm repositories,
`dpkg`/`rpm`) and discovered ROCm installs, which the CLI prints and acts on;
and the identity of the user running the suite. The CLI still reads `$USER`, runs
the real `id -Gn` for the user's groups, and runs the real `stat` on the planted
device nodes, which are plain files owned by that user, so group membership
(`render`, `video`) and device access describe the runner, not the simulated
machine. The per-GPU VRAM fallback `serve` uses to pick a device when `amd-smi`
is missing reads the real `/sys/class/drm` (`gpu_vram_usage_sysfs` in
[gpu_policy.rs](../../apps/rocm/src/gpu_policy.rs)), so on a GPU box it sees the
runner's cards. No simulated scenario asserts on any of these. Simulated scenarios
carry `@requires-os:linux`: the Windows lane probes the registry, not a
filesystem.

A scenario on a simulated machine proves the CLI reads that machine correctly,
not that the real kernel still looks like it. Detection on the machine the
suite runs on is kept by twins that repeat a simulated scenario's assertions
on the real machine:

- `@id:examine-detects-this-machines-gpu-and-driver` repeats
  `@id:examine-detects-gpu-and-driver` on every GPU lane, the Windows one
  included (`@requires-real-gpu`).
- `@id:serve-masked-devices-fail-on-this-host` repeats
  `@id:serve-masked-devices-fail` on every Linux GPU lane
  (`@requires-real-gpu`).
- `@id:diagnose-real-wsl-never-reports-bare-metal-causes` repeats
  `@id:diagnose-wsl-never-reports-bare-metal-causes` on the WSL lane
  (`@requires-wsl`).
- `@id:serve-no-gpu-fails-fast-on-this-host` repeats
  `@id:serve-no-gpu-fails-fast` on any Linux host with no AMD GPU
  (`@requires-no-gpu @requires-os:linux`), such as the GitHub-hosted Linux
  runner. It is Linux only because off Linux there is no usable-GPU probe: a
  GPU-less Windows host is not refused today, so the GPU-required refusal has no
  Windows coverage.

The other moved scenarios have no twin: their premise (several GPUs, a WSL
remedy, a driver install plan) runs on the real machine only where a lane has
that hardware.

A simulated machine is only worth trusting while it is laid out the way the
kernel lays out a real one, so two `@nightly` scenarios
(`@id:examine-simulated-machine-matches-the-kernel`,
`@id:examine-simulated-wsl-machine-matches-wsl`) hold the planted layout
against a real GPU host and a real WSL2 distribution: on bare metal the device
nodes, the KFD properties each GPU node states, its `gpu_id` and render node,
the DRM cards and the shape of the `lspci` lines; on WSL2 `/dev/dxg`, DXCore and
the kernel string in `/proc/version`. They do not compare property values,
other `/proc` files or the stand-ins' canned output. When a kernel or driver update moves something,
they fail with the exact difference; update
[simulated_host.rs](src/simulated_host.rs) to match.

## Tags and per-scenario expectations

Without a `-n`/`--tags` filter, the harness resolves every scenario to **pass /
xfail / skip** at runtime from its capability tags plus the known-bug matrix,
then reconciles the actual result against that expectation.

Four tags tier the suite at runtime rather than by a `-t` filter, so a scenario
carrying one runs only where its opt-in is set: `@nightly` (`E2E_INCLUDE_NIGHTLY`),
`@lifecycle` (`E2E_INCLUDE_LIFECYCLE`), `@requires-docker` (`E2E_INCLUDE_DOCKER`)
and `@merge-queue` (`E2E_MERGE_QUEUE`).

A green unit or fixture run does not clear a flaky row of a real serving
scenario in [expectations.toml](expectations.toml): removing the row needs the
real scenario passing on suitable hardware.

### Naming

Each feature file has a short **key** that prefixes both its scenario names and
its ids. The key is usually the file's stem in kebab-case, but not always —
`install_lifecycle` uses `lifecycle`, `model_serving` uses `serve`, and
`dependency_guard` uses `deps-guard` — so `FEATURE_KEYS` in
`tests/feature_naming.rs` is the list, not this page.

Keys must also be **distinct between files**: `runtime_setup` owns `runtime`, so
`runtime_lifecycle` takes `runtime-lifecycle`. Two files sharing a key would emit
the same `<key>-01` index twice, which is exactly what the key exists to prevent.

- **Scenario name** — `Scenario: <key>-<NN> - <description>`, numbered
  sequentially in declaration order. The report sorts the grid's rows by this
  index, so it must match the order in the file. Without the key the index names
  nothing: every file used to number from 1, so "1" meant eight different
  scenarios.
- **`@id:`** — `<key>-<slug>`, so an id alone says which feature it belongs to.

`tests/feature_naming.rs` enforces all of this (sequential, unique suite-wide,
feature-qualified ids) in the ordinary `cargo test` run. Adding a feature file
means adding its key to `FEATURE_KEYS` there. The `feature-naming` hook in
[.pre-commit-config.yaml](../../.pre-commit-config.yaml) runs `feature_naming.rs`
at commit time; its comment there says which staged paths fire it.

Scenarios carry stable-id and capability tags:

| Tag | Meaning |
|---|---|
| `@id:<key>-<slug>` | Stable scenario id, prefixed with its feature's key. Keys the expectation matrix and the report grid; every scenario has one. |
| `@requires-gpu` | Needs a usable AMD GPU on the machine the suite runs on. No scenario carries it directly any more: a scenario that only needs the CLI to *see* a GPU plants a simulated machine (see ["Simulated and real GPU hardware"](#simulated-and-real-gpu-hardware) below), and one that needs to *use* the device takes `@requires-real-gpu`, which implies this gate. Resolves to **skip** (n/a) on a host with none — the mock job, or a WSL host whose ROCm passthrough is incomplete (`driver_status` other than `wsl_rocdxg_ready`), where the gfx target is reported but unreachable. On a lane that sets `E2E_EXPECT_GPU=1` a host with none fails the run instead; see "Lane verdict" above. |
| `@requires-real-gpu` | Needs a **physical** AMD GPU, not a simulated host — it serves a model on it, installs a runtime for it, or inspects the real machine. Implies `@requires-gpu`, and additionally resolves to **skip** unless the run sets `E2E_HARDWARE=real`, which only the GPU lanes do (the self-hosted ones and the shared-GPU-queue ones). Everywhere else (`E2E_HARDWARE` unset or `simulated`) GPU behaviour is exercised against a simulated host; see ["Simulated and real GPU hardware"](#simulated-and-real-gpu-hardware) below. |
| `@requires-bare-metal` | Premise is a **real** host running the in-tree amdgpu driver, so it does not hold under WSL2. Resolves to **skip** there. `@requires-os:linux` cannot express this: WSL2 reports an `os_family` of `linux`. A scenario that only needs the CLI to *see* a bare-metal machine plants one instead (`Given a bare-metal Linux machine with an AMD GPU`) and runs on every Linux lane. |
| `@requires-wsl` | The inverse: premise **is** a WSL2 host. Resolves to **skip** on native Linux, native Windows, and everything else. |
| `@requires-no-gpu` | Premise is a host with no usable AMD GPU (e.g. a GPU-required serve that must fail fast). The inverse of `@requires-gpu`: resolves to **skip** on a host that has one, so it runs on the GitHub-hosted mock job. To run one on a GPU host, mask the GPU so the CLI sees no usable GPU: `HIP_VISIBLE_DEVICES="" cargo xtask e2e -- -n "serve-(67\|68)"`. |
| `@requires-gfx-target` | Needs a detected chip name but not the GPU itself (e.g. a resolver dry-run). Resolves to **skip** where the probe found no gfx target; unlike `@requires-gpu` it can run on a WSL host whose GPU passthrough is not ready. |
| `@requires-dir-permissions` | Premise is a directory that refuses new files once its write bits are cleared. Resolves to **skip** for a user those bits do not bind: root, which is what the self-hosted WSL2 guest runs the suite as. The capability probe's `dir_permissions_bind` clears the write bits on a directory under the temp root and tries to create a file in it. `@requires-os:linux` cannot express this: root on Linux is still `linux`, and the scenario would pass without testing anything. Always **skip** on Windows, which has no such bits. |
| `@requires-case-sensitive-fs` | Premise is two files whose names differ only in letter case. Resolves to **skip** where the scenarios' temp root folds case. The capability probe's `case_sensitive_fs` writes two such names in its own temp dir, which follows `$TMPDIR` like every scenario's isolated root, and checks they stayed two files. `@requires-os:linux` cannot express this: `$TMPDIR` on Linux, WSL2 included, can sit on a casefolded directory or a mounted Windows drive. |
| `@requires-engine:<vllm\|lemonade>` | Pins the serve engine. Resolves to skip where that engine can't start (e.g. vLLM on a lemonade-only Strix host). |
| `@requires-os:<linux\|windows>` | Premise is OS-specific; skip on other OSes. |
| `@requires-oom-fault-injection` | Needs the `rocm` binary under test to carry the test-only `e2e-oom-fault-injection` hook, which fabricates a managed launch so `rocm serve`'s summary can be verified without a GPU: one that runs out of GPU memory (the OOM guidance), or, in its `ready` mode, one that becomes ready and then fails its smoke test, or one that dies on a vLLM compiled extension that failed to load, or whose engine core died on a GPU fault - and whatever modes are added next (`e2e_simulate_oom_launch` in [readiness.rs](../../apps/rocm/src/service_launch/readiness.rs) is the list). On Linux the same feature also carries a stand-in engine (`ROCM_E2E_SIMULATE_STARTUP_EXIT=1`) that logs a line and exits during startup, so the interactive startup wait's failure path runs for real; with `ROCM_E2E_SIMULATE_STARTUP_EXIT=gpu-fault` its log ends in a GPU fault and the engine core giving up, so a `--wait` whose server died of one runs for real (`serve-73`). Unlike every other capability this one **cannot be probed** — no product command exposes it — so `xtask e2e` reports it via `ROCM_E2E_OOM_FAULT_INJECTION=1`, set only when xtask compiled the binary itself with the feature. A prebuilt `ROCM_CLI_BINARY` (the self-hosted lanes' shipping release build) has the hook compiled out, so these scenarios resolve to **skip** there and run on the mock lane. A `-n` or `name_filter` selection bypasses that skip, so never select one of them by name against a prebuilt binary: it fails for the wrong reason instead of being skipped. `cargo xtask e2e -- -n "serve-41"` without `ROCM_CLI_BINARY` is safe, because xtask then builds the binary with the hook. `-n` matches the scenario name (`serve-41 - ...`), not its `@id:`. |
| `@serve-timeout:<secs>` | Lengthen the serve-readiness wait for a genuinely slow serve (e.g. a large model). A matching xfail row's `serve_timeout_secs` overrides it, even with a shorter value, which also lowers the CLI's own readiness caps. |
| `@nightly` | Expensive scenario skipped by default; included when `E2E_INCLUDE_NIGHTLY=1`. |
| `@lifecycle` | Expensive, OS-mutating release-lifecycle scenario (packaging + real installer + install/uninstall). Skipped by default; included when `E2E_INCLUDE_LIFECYCLE=1`. `E2E_ONLY_LIFECYCLE=1` selects only this set without bypassing expectation resolution. A caller can additionally fold specific non-`@lifecycle` scenarios into that restricted set via `E2E_ALSO_RUN_IDS` (comma-separated `@id`s), without tagging them `@lifecycle` — which would also pull them out of the full-suite lanes that don't set `E2E_INCLUDE_LIFECYCLE`. `ci.yml`'s `windows-release` job uses this to fold in the hermetic comfyui-01/02/03 scenarios, the native-Windows vLLM refusal scenarios serve-33/34/35, and the side-by-side runtime scenarios runtime-lifecycle-19/20/21. |
| `@requires-docker` | Premise is a second machine stood up as a container (the successful `rocm remote` paths). Resolves to **skip** unless `E2E_INCLUDE_DOCKER=1` is set, which the GitHub-hosted `E2E tests` lane does, and a container runtime answers. |
| `@merge-queue` | Heavy real-GPU serve, redundant with a cheaper per-engine canary on the PR path. Resolves to **skip** unless `E2E_MERGE_QUEUE` is set; [`e2e-selfhosted.yml`](../../.github/workflows/e2e-selfhosted.yml) sets it for `merge_group` events only. |

Known bugs are **not** tagged in the `.feature` files — they live in
`expectations.toml`, keyed by `@id`, each with a `when = { ... }` condition (e.g.
`effective_engine = "vllm"`), a `bug` reference, and a `reason`. A scenario that
matches a condition is expected to fail (xfail); if it then passes, that is an
**XPASS**. Deterministic XPASS is stale and must be removed; entries marked
`flaky = true` tolerate either outcome while still reporting the intermittent
bug. See `src/expectation.rs` for the resolver and `expectations.toml`'s header
for the condition grammar.

A scenario whose comment block says **"Expected to FAIL"** keeps that comment
directly above its `@id:` tag line, with no blank line between them. Two unit
tests in [`src/expectation.rs`](src/expectation.rs) hold the prose and the file to each other: a row
must name a scenario that exists, and such a comment must have a row. A blank
line breaks the binding, and the test then fails naming the comment's own file
and line. Delete the comment together with the row when the bug is fixed.

On a GPU host, a `serve` precondition that never publishes its model is
relaunched once — but only for a scenario expected to pass; a known bug keeps its
shortened `serve_timeout_secs` and fails on the first attempt. The stalled
service is stopped (whole engine process tree) before the relaunch, so the second
serve does not compete with the first for device memory, and the failure quotes
the service log tail plus the device's free-VRAM state, which is where the
engine's own reason for the stall is recorded.

The jobs in the table below run `cargo xtask e2e` over the whole suite. A
self-hosted dispatch can narrow that with `name_filter`; "Triggers" in
[ci-hardware-testing.md](../../docs/ci-hardware-testing.md#triggers) covers that
input and when each self-hosted job runs. Two `ci.yml` jobs outside the table
run a narrower selection: `build-and-test` only the `@lifecycle` scenarios, and
`windows-release` those plus the ones its `E2E_ALSO_RUN_IDS` names (the
`@lifecycle` row above lists them). The blocking mock job (`e2e`) lives in the
`CI` workflow (`ci.yml`); the self-hosted GPU jobs live in a separate
`E2E self-hosted` workflow (`e2e-selfhosted.yml`) so a job queued on an offline
self-hosted runner can never stall `ci.yml`'s merge-required checks:

| Job | Workflow | Platform | Blocking |
|---|---|---|---|
| `e2e` | `ci.yml` | Mock (no GPU, GitHub-hosted) | yes |
| `e2e-gpu-strix-ubuntu` | `e2e-selfhosted.yml` | Strix Halo / Ubuntu (self-hosted) | no |
| `e2e-gpu-strix-windows` | `e2e-selfhosted.yml` | Strix Halo / Windows (self-hosted) | no |
| `e2e-wsl` | `e2e-selfhosted.yml` | Strix Halo / Ubuntu under WSL2 (self-hosted) | no |

The table lists the self-hosted lanes, so it has no row for `e2e-gpu-queue`, the
same workflow's gfx942 lane: it runs on an MI325X of the shared GPU queue (the
report labels that cell MI300X) and is the only gfx942 check on a pull request
from this repository, since the self-hosted MI300X runners are retired. It
dispatches the queue's own run and publishes that run's release report, so it is
non-blocking like the lanes above, and `name_filter` and `include_nightly` do not
reach it ([ci-hardware-testing.md](../../docs/ci-hardware-testing.md) and
[nightly-on-the-queue.md](../../docs/nightly-on-the-queue.md) cover its triggers).

The blocking mock job passes when every applicable scenario is pass-or-xfail with
no XPASS or unexpected failure; the GPU jobs are non-blocking. Each workflow
consolidates its own platforms: `ci.yml`'s `e2e-report` the mock platform,
`e2e-selfhosted.yml`'s `e2e-report` the self-hosted platforms, and
`nightly.yml`'s `e2e-report-nightly` the nightly lanes below. `e2e-wsl` runs the suite in an
Ubuntu distro under WSL2 on the Strix Halo box, so `@requires-wsl` scenarios
(those about the real WSL2 machine; a scenario that only needs the CLI to *see*
WSL2 plants a simulated one and runs on every Linux lane) are eligible there,
and `@requires-bare-metal` scenarios resolve to skip.

The nightly workflow runs the Strix Halo hardware from the
table above as non-blocking lanes (`e2e-gpu-nightly-strix`,
`e2e-gpu-nightly-strix-windows`, `e2e-wsl-nightly`) with
`E2E_INCLUDE_NIGHTLY=1`, then consolidates them into the same cross-platform
grid. MI300X, R9700, MI350P and W7900 no longer have a self-hosted nightly lane in
`nightly.yml`: they run on the queue ([nightly-on-the-queue.md](../../docs/nightly-on-the-queue.md)),
and the nightly report adds the queue's lanes to that grid. The shared large-model scenario follows each lane's serve engine: it
serves `Qwen/Qwen3.6-27B` through vLLM on the Instinct lanes (MI300X, MI350P),
and the `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL` checkpoint (hardware-verified
on Strix Halo) through Lemonade on every other lane (Strix Halo, R9700, W7900).

Use the self-hosted E2E workflow dispatch to run the Lemonade model independently
on a ref (the GPU platform / `include_nightly` / `name_filter` inputs live on
`e2e-selfhosted.yml`, not `ci.yml`):

```bash
# Strix Halo Linux / Lemonade / Qwen3.6-35B-A3B-GGUF (UD-Q4_K_XL)
gh workflow run e2e-selfhosted.yml --ref <ref> \
  -f platform=strix-ubuntu \
  -f include_nightly=true \
  -f name_filter='large platform-specific model'

# Strix Halo Windows / Lemonade / Qwen3.6-35B-A3B-GGUF (UD-Q4_K_XL)
gh workflow run e2e-selfhosted.yml --ref <ref> \
  -f platform=strix-windows \
  -f include_nightly=true \
  -f name_filter='large platform-specific model'
```

The vLLM model (`Qwen/Qwen3.6-27B`, on the Instinct lanes) has no such dispatch:
those lanes run on the queue, whose dispatch does not take `include_nightly` or
`name_filter`. Run it on a gfx942 host with `E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e
-- --name 'large platform-specific model'`.

## From scenarios to tests

1. Write the `.feature` file with Gherkin scenarios (same words a user would use).
2. Add step functions in a `_steps.rs` file under `tests/e2e/`.
3. Add `pub mod <name>_steps;` to `tests/e2e.rs`.
4. Run with `cargo xtask e2e`.

The `.feature` file is both the spec and the test input — cucumber reads it at runtime and matches each step to a Rust function via `#[given]`/`#[when]`/`#[then]` annotations.

## Writing new tests

1. Write the Gherkin scenario in the appropriate `.feature` file (or create a new one for a new feature area).
2. Create a `_steps.rs` file if the feature area is new.
3. Implement step functions: Given = setup, When = action, Then = assertion.
4. Register the module in `tests/e2e.rs` with `pub mod <name>_steps;`.
5. Run to verify.
6. If a step needs to fake a subprocess the CLI shells out to (`uv`, a runtime's
   `python`, `tailscale`), add a `[[bin]]` under [`src/bin/`](src/bin/) rather
   than writing a shell/batch script: it builds on every platform cargo already
   targets. [`fixture_binary`](src/fixture_binary.rs)'s `fixture_binary()`
   locates it and `fixture_target_name()` names it; `install_fixture_binary` in
   [`tests/e2e.rs`](tests/e2e.rs) plants it (it needs the `rocm-core`
   dev-dependency the library target can't reach). See
   [`fake-uv`](src/bin/fake-uv.rs), [`fake-python`](src/bin/fake-python.rs),
   [`fake-tailscale`](src/bin/fake-tailscale.rs), and
   [`fake-gh`](src/bin/fake-gh.rs) for the pattern.
7. If a step asserts a GPU count, compare it against the GPUs the job can
   reach, not the cards on the PCI bus: see
   [GPU visibility on the hardware pool](../../docs/ci-hardware-testing.md#gpu-visibility-on-the-hardware-pool).
8. In a dashboard scenario, follow a step that ends on a bare Escape (such as
   `the user presses Escape`) with a `Then` that waits for the screen to show
   the Escape took effect. crossterm decodes an ESC that arrives in the same
   read as the next key together with it (ESC ESC is one Esc, ESC `q` is
   Alt+`q`), so a key sent straight after it can swallow it.
   [`tests/escape_steps.rs`](tests/escape_steps.rs) names the crossterm code,
   lists the steps that end on a bare Escape, and fails unless the next step is
   a `Then` in its `WAITING_THENS` list; a step goes on that list only if its
   definition waits for something the Escape changes, which the test cannot
   check. Inside a step, wait for the Escape to take effect before sending
   anything else.

## Design principles

- **Black-box only.** Step functions interact with `rocm` and explicitly configured `rocmd` through their CLIs and HTTP endpoints. No imports from the rocm-cli codebase. Where a scenario needs the CLI to know about a running server, it plants a managed-service record as plain JSON matching the on-disk schema (see `register_mock_service`) — the same file `rocm serve --managed` would write — rather than importing the record type. (A harness *unit* test may read a planted record back through `rocm_core::ManagedServiceRecord`, to tie the writer's field names to the ones the CLI reads; steps do not.)
- **Isolated state.** Each scenario uses isolated config, data, and cache directories. Tests never touch `~/.rocm`.
- **Behavioral language.** Feature files describe what users care about, not implementation details. How steps are implemented (mock vs real, which port, which API) stays in the step functions.
- **A scenario about a sequence of chat completions scripts them.** `MockServer::chat_requests` records every chat completion request body even with the fixed stub reply, so a scenario can count completions and read each prompt. A script makes a double ask visible in what the user sees as well: `MockServer::start_with_chat_script` hands out one distinct reply per chat completion request (on either the `/v1/chat/completions` or the unversioned `/chat/completions` route), so the plan that gets printed or returned shows which call produced it, and a request past the end of the script gets HTTP 500 (and is still recorded), so asking more often than scripted fails loudly instead of recycling a reply. Plant the service with `ServiceRecordOptions { inference_verified: true, .. }` so the CLI's own readiness probe does not consume the first scripted reply. `planner_steps.rs` is the worked example.
- **OS-assigned ports.** The mock server binds to `127.0.0.1:0` to avoid port conflicts between tests.
- **A message is asserted with the state it describes.** A `Then` step matching printed output ("no existing SDK was found", "becomes the active default runtime", "stop them with `rocm services stop <id> --yes`") asserts the resulting state in the same scenario — the file that was or was not written, the runtime that is or is not active, the advice's named command actually clearing the condition. Matching the text alone certifies the wording, not the truth of it, which is how a scenario passes over a CLI that is wrong about what it did. See AGENTS.md §3.

## The rocm-doctor skill contract

`rocm_doctor_skill.feature` is the one feature that treats a file in this repo as
an expected value. `skills/rocm-doctor/` is a published skill: this repo is its
source of truth, and the [`amd/skills`](https://github.com/amd/skills) catalog
vendors it from here. The skill owns no probe, no catalog and no fixes — all of
that ships inside the binary — so what it does own is a **contract**: which
fix-ids exist, which ones the CLI applies
itself, which machines each is for, which fields a diagnosis carries, which
confidence thresholds an agent reasons about, which verdicts `examine` can
return, where a report goes when nothing matched, and what `rocm fix` prints
for the fix its evals replay an agent applying.

`diagnose.feature` covers the same commands, so the division matters:

|  | expected value lives in | catches |
|---|---|---|
| `diagnose.feature` | the test suite (e.g. `CATALOG_FIX_IDS`) | the **CLI** drifting |
| `rocm_doctor_skill.feature` | [reference.md](../../skills/rocm-doctor/reference.md) (and, for `skill-07`, [SKILL.md](../../skills/rocm-doctor/SKILL.md); for `skill-08`, the skill's [eval replay](../../skills/rocm-doctor/evals/fixtures/rocm-apply-auto-fix-needs-consent/replies.json)) | the **document** drifting |

Only the second can notice that a published document has gone stale, and that is
the whole reason the feature exists. So anything already proven by
`diagnose.feature` — that a fix for another OS is declined without writing
anything, that the listing is complete, that a report says plainly whether a
cause was established — stays there and is **not** restated here. If a scenario
in this feature does not read `reference.md`, it is in the wrong file. The two
exceptions are `skill-07`, which reads
[SKILL.md](../../skills/rocm-doctor/SKILL.md) for the catalog contract number
that Phase 0 requires, and `skill-08`, which reads the replay of `rocm fix` the
skill's evals grade an agent against and compares it with the real command.

Reading that document as test data is a deliberate, narrow exception to
**Black-box only** above: the scenario steps import nothing from the rocm-cli
codebase — a *documentation artifact* is read as test data, and that artifact is
the thing under test. (The ordinary-`cargo test` guard
[skill_reference.rs](tests/skill_reference.rs) does import `rocm_core`, to compare
the names SKILL.md lists with what the CLI publishes.) `skill_steps.rs` parses the specific claims each scenario names —
the catalog table's cells, the auto-applicable prose line, the framework-routing
bullets, the diagnose fields and thresholds — rather than restating them as
constants, so editing one of those in `reference.md` starts being checked with
no code change, and every one of those parsers asserts it found something — a
heading it depends on being reworded upstream must fail loudly rather than
quietly reduce an assertion to a no-op. Free-standing prose outside those
spots — such as the paragraph on the unused `fix-20` number under the table —
is not parsed, so it can drift without failing anything here.
[skill_reference.rs](tests/skill_reference.rs) checks outside this feature the
catalog table's vocabulary, the failure-mode count in the catalog heading,
SKILL.md's "The other N ... print-only" count, and the exit-code, `fix` field
and `fix.class` names SKILL.md lists. Some sentences in SKILL.md are therefore
fixtures, found by the phrases in `e2e_cucumber::skill_anchors`
([src/lib.rs](src/lib.rs)); skill_reference.rs's module doc says which test reads
each, and a self-test there fails when a phrase listed in `skill_anchors::ALL` is
missing from that doc or from SKILL.md.

Two rules follow:

- The catalog is authoritative in [fix/catalog.rs](../../crates/rocm-core/src/fix/catalog.rs). When one of
  these scenarios fails, the CLI is right and the docs are what change.
- A skill-only edit must still run this job, so `skills/**` is in the `heavy`
  paths filter that gates the `e2e` job.

No scenario asserts whether a symptom matched, in either direction — that is not
a property this suite can hold still. The catalog scores several checkers from
**host state alone**, with no symptom keyword involved, so a runner with `amdgpu`
blacklisted is explained by `fix-5-amdgpu-load` whatever it is asked about; and
on a host the catalog rules out of scope (WSL2) nothing is scored at all. An
assertion either way would encode one runner's state.

Claims about *whether* a cause was established therefore live in
[diagnose.rs](../../crates/rocm-core/src/diagnose.rs) and the modules it
declares, such as [catalog.rs](../../crates/rocm-core/src/diagnose/catalog.rs),
where the `Examination` is constructed rather than probed. What this feature asserts holds on any host, so it is clean on WSL2,
the no-GPU lane, and the GPU lanes alike.
