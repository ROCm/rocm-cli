<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# CI hardware (GPU / WSL) testing

The hosted CI (`ubuntu-24.04` and `ubuntu-26.04`, `windows-latest`) builds and unit-tests every
shipping target natively, but GitHub-hosted runners have no AMD GPU. A
dedicated hardware layer covers that gap by running the same cucumber-rs E2E
suite on dedicated self-hosted runners with real AMD GPUs.

That hardware layer lives in its **own workflow**, `.github/workflows/e2e-selfhosted.yml`,
separate from the main `ci.yml`. The split is deliberate: a job queued on an
**offline** self-hosted runner cannot be cancelled by GitHub, so if it shared
`ci.yml`'s concurrency group a superseded run would hold that group and the
newer run's merge-required (GitHub-hosted) checks would sit pending forever
(observed on PR #138). Giving the self-hosted lanes their own workflow — and
thus their own concurrency group — means an offline runner can only ever stall
that workflow's own supersession, never `ci.yml`'s required checks (only
pull-request runs are superseded there). See `EAI-7548`.
[`workflow_contract.rs`](../xtask/src/workflow_contract.rs)'s
`self_hosted_workflow_owns_the_gpu_lanes` test checks that `e2e-gpu-strix-ubuntu` and `e2e-gpu-strix-windows` still appear as job keys in
`e2e-selfhosted.yml`, while its sibling `ci_yml_schedules_no_self_hosted_job`
asserts `ci.yml` has no `runs-on` carrying a self-hosted label, so a PR that
moves one of these lanes back into `ci.yml` fails CI rather than merging
unnoticed.

## The three-stage validation ladder

Three self-hosted GPU gates run at different points in a change's life. None
are required-status checks (see "Blocking vs. non-blocking" below); what
differs is when each runs and what hardware it covers.

| Rung | Workflow | Trigger | Lanes | Blocks a merge/tag? |
|---|---|---|---|---|
| Per-PR smoke gate | `e2e-selfhosted.yml` | `push`/`pull_request`/`merge_group` (see "Triggers") | The gfx942 queue lane `e2e-gpu-queue` (pull requests, pushes and dispatches; not `merge_group`) and the self-hosted jobs in the Platforms table below, except `e2e-gpu-strix-ubuntu`, which skips `pull_request` and `merge_group` (see below) | No — absent from the required-status-check list |
| Nightly coverage gate | `nightly.yml` | `schedule` (06:00 UTC daily) + `workflow_dispatch` | Strix Halo Ubuntu (`e2e-gpu-nightly-strix`), Windows (`e2e-gpu-nightly-strix-windows`) and WSL2 (`e2e-wsl-nightly`), each run against both the `release` and `nightly` package channel (`strategy.matrix.channel: [release, nightly]`, ROCMAI-429) | No — not part of any PR or push-to-main event |
| Release-candidate regression gate | `e2e-selfhosted.yml` | `push` to a `release/**` branch (ROCMAI-120/EAI-8761), ahead of cutting the `v*` tag `release.yml` publishes from | The full matrix: the gfx942 queue lane (one `current` leg) and every platform in the table below, including `e2e-gpu-strix-ubuntu`, which skips `pull_request` and `merge_group` but runs on a `release/**` push | No — same non-required status as the per-PR gate; a hardware signal for whoever cuts the tag, not an automated block |

R9700 and MI350P were dropped from the per-PR gate (ROCMAI-125) and moved to
the nightly-only rung. Their self-hosted nightly jobs, and W7900's, have since
been removed from `nightly.yml`: they never got a runner. The queue (below) is
the scheduled run of R9700 (`r9700s`), MI350P (`mi350p`) and W7900
(`w7900-dual`). The decommissioning of the runners themselves is separate.

The self-hosted MI300X runners (label `mi300x`) are
retired: no job targets that label any more, in `e2e-selfhosted.yml` or in
`nightly.yml`, and their lane (`e2e-gpu`), its settle and cancel jobs and its
nightly counterpart (`e2e-gpu-nightly`) are gone. gfx942 is covered on the shared
GPU queue instead, on an MI325X, and the queue's own nightly runs the Instinct
lanes, `mi300x` among them (see [nightly-on-the-queue.md](nightly-on-the-queue.md)).
The decommissioning of the runners themselves is separate.

A pull request runs on one Linux GPU target (gfx942) and one Windows GPU pool.
The Linux target is `e2e-gpu-queue`, which dispatches `queue-pr-run.yml` on the
shared GPU queue, where the run is on an MI325X, and publishes the queue run's
release report as the `e2e-gpu-report` cell. The report labels that cell MI300X:
an MI325X lane probes as `mi300x`.

The same lane runs where gfx942 would otherwise have no lane at all: on a push to
`main` or to a `release/**` branch, and on a manual dispatch from a branch
(`platform` `all` or `gfx942-queue`; `name_filter` and `include_nightly` do not
reach the queue). A tag, the merge queue, a fork's pull request and a Dependabot
pull request get no gfx942 lane: the merge queue does not wait for the check, and
the other two cannot dispatch (a fork's token cannot, and the queue only checks
out branches of this repository; Dependabot's is read-only). The queue tests a
branch as it is when its run starts, so a push or dispatch run first checks that
the branch tip is still the commit it was started for, and skips, saying so, when
a newer commit has moved it (for a push that commit has a run of its own; a
dispatch from a branch without one just ends skipped). The queue lane runs the
release channel once: unlike the Strix lanes, it has no `n-1`/`n-2` SDK-version
legs on a release-branch push.

The `E2E consolidated report (self-hosted)` job decides the gfx942 requirement
([`gfx942-gate.sh`](../.github/scripts/gfx942-gate.sh)). On a pull request the
queue lane takes (same repository, not Dependabot), gfx942 counts as passed only
when the lane passed **with an exported report**: a lane that ran and failed, one
that exported no report, and one that was skipped or cancelled all fail the check,
and a skipped lane is never a pass, so the check stays red until the lane has run
(re-run it once the queue's nightly window has passed, or once the repository
variable `QUEUE_PR_GATE` is set). On a push or a dispatch, gfx942 is not
required: a lane that ran and exported no report fails, and a skipped one (the
branch moved on) does not.

vLLM is the effective engine on the queue lane; gfx942 is the only target
of a pull request that runs it.
The Windows pool is the Strix Halo pool (`e2e-gpu-strix-windows` and
`e2e-wsl`). The Strix Halo
Ubuntu lane (`e2e-gpu-strix-ubuntu`) no longer starts on `pull_request` or in
the merge queue; it keeps its `push`/dispatch triggers and also runs nightly
(`e2e-gpu-nightly-strix` on the same shared Strix pool labels). There is no
W7900 lane in `e2e-selfhosted.yml` any more: W7900 is covered only by the
scheduled queue nightly's `w7900-dual` lane (see
[nightly-on-the-queue.md](nightly-on-the-queue.md)), not on `push`, `release/**`
or dispatch. Its first run, the 11-13 queue nightly
([run 43351651832](https://github.com/ROCm/rocm-cli/actions/runs/43351651832)),
got capacity at once and passed (`Done`, exit 0).

[`queue-run.yml`](../.github/workflows/queue-run.yml) runs GPU lanes on a
shared GPU queue, one per GPU model, so no runner holds a GPU for the length
of a job, and publishes the result;
[`nightly-queue.yml`](../.github/workflows/nightly-queue.yml) publishes a
finished run again. They cover the Linux GPU nightly on both the release and
the nightly channel; the Strix Halo lanes stay on the Strix pool, since the
queue has no Strix lane. See
[nightly-on-the-queue.md](nightly-on-the-queue.md).

## vLLM route check (advisory)

[`vllm-route-check.yml`](../.github/workflows/vllm-route-check.yml) runs on a
pull request that touches the resolver that picks the default SDK
([`therock.rs`](../apps/rocm/src/therock.rs) and everything under
[`therock/`](../apps/rocm/src/therock)), the vLLM engine's
[`wheel_builds.rs`](../engines/vllm/src/wheel_builds.rs) or
[`discover_builds.rs`](../engines/vllm/src/discover_builds.rs) (the build
tables), or the check itself (and on `workflow_dispatch`). On GitHub-hosted
`ubuntu-24.04`, with no GPU and no install, it runs
`rocm install sdk --channel <release|nightly> --family <gfx942|gfx950> --dry-run`
and reports when the selected ROCm SDK version has neither a discovery row nor a
static pin in those tables, matched the way the engine matches them (see
[`vllm_route_check.py`](../scripts/vllm_route_check.py)). Without a route
`rocm engines install vllm` refuses the runtime, and every vLLM-default Instinct
lane runs no scenarios on it: the nightly queue lanes lost their whole nightly
channel to this on the 10.3.0a SDKs.

It is **advisory and not a required check**. A finding shows as a warning and a
job summary, and the job stays green, so a known gap does not leave a permanent
red X on every pull request that touches those paths. The self-test, the build
and a check that cannot run at all still fail the job: the build tables no
longer parse, or a `rocm install sdk --dry-run` times out, fails or prints no
usable version. It resolves the live indexes, so it can warn on a pull request
that changed nothing, when an index moves to an SDK vLLM has no wheels for;
required, that would block unrelated merges. Read a warning
as "the default SDK has no vLLM build yet": add the discovery row once the
wheels are published, or wait for them. Locally, with a built `rocm`:
`python scripts/vllm_route_check.py --rocm target/release/rocm`.

## Nightly stream canary

[`nightly-canary.yml`](../.github/workflows/nightly-canary.yml) runs daily at
07:23 UTC (and on `workflow_dispatch`) on GitHub-hosted `ubuntu-24.04` and
`windows-2022`. It needs no GPU and installs nothing. For each of
`gfx1100` and `gfx1200` (plus `gfx950`, on Linux only: the Windows run does not
probe an Instinct target) it runs
`rocm install sdk --channel nightly --family <family> --dry-run` and checks the
plan with [`nightly_canary.py`](../scripts/nightly_canary.py):

- the channel, source URL and source layout generation are the
  current (next-layout) nightly ones, which an unpinned nightly install
  resolves to, read from [`source.rs`](../apps/rocm/src/therock/source.rs)
  rather than copied, so the earlier multi-arch endpoint, the stable stream or
  another channel taking part in nightly resolution fails the run. The probes
  name exact arches because that layout refuses a grouped family;
- the selected version is a dated nightly and its build is at most three days
  old, which is how a stream that stopped publishing, or a resolver stuck on an
  old train, shows up. No expected version is hard-coded;
- when the plan pins the package stack, `rocm` and every framework package's
  `+rocm` label name the one selected build, so a mixed-build stack fails;
- the dry run itself succeeds, so an unknown layout, a redirect or a missing or
  incomplete build fails with the resolver's own message.

It also reads the index's `rocm` listing and warns, without failing, when a
newer build is listed than the one selected: the resolver skips a build that is
not complete yet.

What it does not cover: the periodic hardware lane that installs the resolved
nightly and runs a real GPU operation (the per-channel legs of `nightly.yml`
are the closest thing today), and whether a newer listed build is complete.

**Who is told.** A failed scheduled run emails the person who last changed the
workflow's schedule and shows red on the Actions tab; nothing else routes the
alert yet. Whoever owns the nightly lanes (the `nightly.yml` owner) is the
owner of this one.

**Rerun.** Actions, "Nightly stream canary", "Run workflow". Locally, with a
built `rocm`: `python scripts/nightly_canary.py --rocm target/release/rocm`
(add `--family gfx1100` to probe one arch; `--self-test` runs the rules
against fixtures without the network).


The release-candidate rung's `release/**` trigger merged in PR #415, so
`e2e-selfhosted.yml` on `main` already triggers on `push: branches: [main,
"release/**"]`. On that trigger, every self-hosted GPU job additionally pins
`cargo xtask e2e-prewarm --release-label` to hold at `n-1`/`n-2` instead of
always tracking the channel's latest build (ROCMAI-430; see "Triggers"
below for the full `sdk_version: [current, n-1, n-2]` matrix mechanism).

## Install-to-first-token measurement

[`install-to-first-token.yml`](../.github/workflows/install-to-first-token.yml)
runs every Sunday at 12:00 UTC (and on `workflow_dispatch`) and measures how
long a clean machine takes from starting the rocm-cli installer to the first
streamed token from a served model. It follows the README
[Quickstart](../README.md#quickstart) on the release channel, with the
differences listed below, using
[`install_to_first_token.py`](../scripts/install_to_first_token.py) `measure`:

1. `install-cli`: the README's installer one-liner (`curl … install.sh | sh`
   on Linux, `irm … install.ps1 | iex` on Windows), then `rocm version`. The
   timer starts immediately before the one-liner.
2. `examine`: `rocm examine --json`, which names the GPU, the driver and the
   engine. The engine picks the Quickstart model: `qwen` on Lemonade,
   `Qwen/Qwen2.5-1.5B-Instruct` on vLLM.
3. `install-sdk`: `rocm install sdk --yes`, after which `rocm examine` must
   report `active_runtime_status: ready`.
4. `serve`: `rocm serve <model>`, then waiting until the endpoint
   `rocm services list --json` reports answers `GET /models`.
5. `first-token`: a `stream: true` chat completion to that endpoint. The timer
   stops at the first non-empty `delta.content`.

Where that differs from the Quickstart (`QUICKSTART_DIFFERENCES` in the script,
which the page prints too, and whose every entry the self-test checks against
the commands `measure` runs and the README text):

- `rocm install sdk --yes` instead of `rocm install sdk`: the job has no
  terminal to answer the confirmation prompt.
- `rocm examine --json` in Quickstart step 2 instead of `rocm examine`, to
  read the engine, GPU and driver; the check after the SDK install is the plain
  `rocm examine` the Quickstart shows.
- Instead of opening a new terminal, the folder the installer reports
  (`install_dir:`) is put first on `PATH` for every later command.
- After `rocm serve <model>` returns, it waits for the endpoint to answer
  `GET /models`. Unless both its output and its stderr are terminals,
  `rocm serve` stops waiting after a fixed budget whether or not the model is
  ready; on a terminal it follows the startup until the model is ready or a
  stall or its deadline ends the wait (`ServeStartupPolicy::for_background_serve`
  in [`serve_progress.rs`](../apps/rocm/src/serve_progress.rs)). The harness's
  output is not a terminal.
- Instead of `rocm chat`, it sends its own streamed chat request to that
  endpoint, since the timer stops at the first streamed token.
- Quickstart step 6, `rocm services stop <id> --yes`, is not timed, takes the
  id from `rocm services list --json`, and runs whenever `rocm serve` was
  started, after a step that failed too: the server outlives `rocm serve` and
  the harness, and a local run's machine is not thrown away the way a CI host
  is. A stop that fails is a warning in the job log, not on the page.

Each step has its own deadline (`STEP_DEADLINE_SECS` in the script), and their
sum stays under the measure job's `timeout-minutes` (the script's self-test
checks the workflow), so a step that hangs is recorded as the step it stopped
at rather than lost to the job timeout. A command still running at its step's
deadline is killed with its process group on Linux, or its process tree
(`taskkill /T`) on Windows. A process that left them is not reached: on Linux
the server `rocm serve` starts runs in a session of its own
(`detach_command_session` in
[`process.rs`](../crates/rocm-core/src/process.rs)), and on Windows it is no
longer in the tree once `rocm serve` has exited. That server is stopped with
`rocm services stop` instead (above). The script rewrites
its record whenever a step starts or ends, and the job uploads it under
`if: always()`, so a cancelled or timed-out job still names the step it was in.
A step that fails stops the run: only the waits in `serve` and `first-token`
poll the endpoint until their deadline, and no command is retried.

**Clean means** nothing from an earlier install in the folders this run
reads, checked before the timer starts (`find_leftovers` in the script):

- no `rocm` or `rocmd` on `PATH`, and none in the installer's folder
  (`ROCM_CLI_INSTALL_DIR`, or by default `~/.local/bin`, which on Windows is
  `%USERPROFILE%\.local\bin`);
- no rocm-cli folder: `~/.rocm` on both platforms, and the folder any of
  `ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR` or `ROCM_CLI_CACHE_DIR` names.
  Setting any of those three is reported too, since a machine following the
  Quickstart sets none of them;
- no Hugging Face cache: the Lemonade engine's model lookup
  (`hf_cache_roots_from` in
  [`direct_llama.rs`](../engines/lemonade/src/direct_llama.rs)) reads the
  folders `HUGGINGFACE_HUB_CACHE` and `HF_HOME` name and `~/.cache/huggingface`
  whatever they say. `HF_HUB_CACHE` is huggingface_hub's own setting, which
  nothing in this repository reads but the downloader the Lemonade server uses
  may, so its folder is checked too (not verified against that downloader);
- no uv cache or uv Python folder where rocm-cli would point uv: it names both
  on every uv call (`uv_command_env` in
  [`uv.rs`](../crates/rocm-core/src/uv.rs)), the cache as
  `ROCM_CLI_UV_CACHE_DIR`, else `UV_CACHE_DIR`, else a folder in its data
  folder, and the Python folder as `UV_PYTHON_INSTALL_DIR`, else a folder in its
  data folder. uv's own default folders (`~/.cache/uv`,
  `%LOCALAPPDATA%\uv\cache`) are never read on this path, so a cache there is
  not a leftover. `ROCM_CLI_UV_BINARY` being set is reported: rocm-cli would use
  that uv instead of installing its own (`find_uv_binary` in the same file).

A blank or whitespace-only variable counts as unset in this check; rocm-cli
reads the uv cache and Python variables that way too
(`meaningful_cache_dir` in [`uv.rs`](../crates/rocm-core/src/uv.rs)), and the
measure jobs blank only those. Not checked: caches nothing on this path is
known to read, such as `$XDG_CACHE_HOME/huggingface` (huggingface_hub's default
when `HF_HOME` is unset, which the measure jobs set), and other tools' caches
under the home folder, such as Triton's or MIOpen's.
By default the engines rocm-cli installs, Lemonade included, go in the data
folder (`engine_dir` in [`paths.rs`](../crates/rocm-core/src/paths.rs)), which
is `~/.rocm` unless `ROCM_CLI_DATA_DIR` moves it, and either is checked.

**Fresh caches.** The pool's hosts are fresh per job but come with shared
caches a new user does not have. The first runs of the measure jobs, before
they pointed the caches elsewhere, stopped at the clean check naming a Hugging
Face cache outside the home folder on both platforms (so one named by
`HF_HOME` or `HUGGINGFACE_HUB_CACHE`), and a uv cache on both. So each
measure job blanks `UV_CACHE_DIR`, `ROCM_CLI_UV_CACHE_DIR` and
`UV_PYTHON_INSTALL_DIR` in its own `env:`, which leaves rocm-cli on its own uv
folders inside `~/.rocm`, as for a new user (the clean check has made sure
`~/.rocm` does not exist), and its measure step sets `HF_HOME`, `HF_HUB_CACHE`
and `HUGGINGFACE_HUB_CACHE` to a folder in the job's temp folder that does not
exist yet. Those three are on the step because a job's own `env:` cannot use
the `runner` context the path needs.
`install_to_first_token_measures_with_fresh_caches` in
[`workflow_contract.rs`](../xtask/src/workflow_contract.rs) pins this. The uv
folders are not moved to the temp folder as well, because rocm-cli keeps uv's
cache beside the environments it fills so that uv can hardlink rather than copy
(the `uv_command_env` docs say why), and a temp folder on another mount would
time a slower install than a user gets. The check in those first runs looked
at `~/.cache/huggingface` only when `HF_HOME` was unset, so they may not have
looked there; it is checked now whatever `HF_HOME` says, so a pool host with a
cache there is still refused, and the next run may stop there.

A machine that is not clean is not timed; the page names what was found. On
Windows the harness's own Python is kept off the commands' `PATH`, since a
clean machine has none.

**Platforms.** The measure jobs run on the DevLab Dispatch Strix Halo pools the
per-PR Strix lanes use (`measure-strix-ubuntu`, `measure-strix-windows`; their
`runs-on` is pinned to `e2e-gpu-strix-ubuntu`'s and `e2e-gpu-strix-windows`'s
by `install_to_first_token_measures_on_the_per_pr_strix_pools` in
[`workflow_contract.rs`](../xtask/src/workflow_contract.rs)), where each job
gets a fresh host, with the shared caches described under **Fresh caches**. The
Windows job uses the host's `python`. MI300X on Ubuntu
and Strix Halo on WSL2 are on the page as not measured, with the reason "no
weekly run on this platform yet", until a job measures them (`TARGETS` in the
script).

**The wiki page.** The `publish-wiki` job writes one JSON record per platform
for the ISO week under `install-to-first-token/<week>/` in the wiki repository
and regenerates the
[Install to first token](https://github.com/ROCm/rocm-cli/wiki/Install-to-First-Token)
page from every record: newest week first, one column per platform, then each
week's step durations, GPU and driver. A re-run in the same week replaces that
week's records; earlier weeks are never rewritten. A platform whose job got no
runner (the settle job, the same
[`settle-e2e-lanes.sh`](../.github/scripts/settle-e2e-lanes.sh) the nightly
uses, reports it `abandoned` or `absent`) is shown as stopped at `runner`; one
whose job ended without uploading a record says so with the job's result. Only
scheduled and dispatched runs of `main` in this repository publish, and the
publish job is the only one with `contents: write`. A rejected push (a nightly
job pushed to the wiki first) is retried after fetching the wiki again.

A pull request from a branch of this repository that changes the workflow or
the script runs the measure jobs only, to try them; it never publishes. Their
`if:` skips a pull request from a fork or from Dependabot, as the e2e lanes do;
since a pull request runs its own copy of the workflow, that is not what keeps
a fork's code off the self-hosted pool (see [Fork safety](#fork-safety)).

**Who is told.** A failed scheduled run (a step stopped, the machine was not
clean, or publishing failed) emails the person who last changed the workflow's
schedule and shows red on the Actions tab; nothing else routes the alert yet.
Whoever owns the nightly lanes (the `nightly.yml` owner) owns this one.

**Rerun.** Actions, "Install to first token", "Run workflow" on `main`; a run
in the same week replaces that week's records. Locally, see
[testing.md](testing.md#install-to-first-token-measurement).

## Platforms

The E2E suite (BDD scenarios in Gherkin `.feature` files backed by Rust step
functions) runs as one job per platform. Each job's harness resolves every
scenario to pass / xfail / skip for that host from its `@id` and
`@requires-*` tags, a capability probe, and `expectations.toml` — there is no
separate tier flag or tag filter to maintain.

| Job | Workflow | Platform | Runner labels | GPU declared (`E2E_EXPECT_GPU`) |
|---|---|---|---|---|
| `e2e` | `ci.yml` | Mock (no GPU) | GitHub-hosted `ubuntu-24.04` and `ubuntu-26.04` | unset |
| `e2e-gpu-strix-ubuntu` | `e2e-selfhosted.yml` | Strix Halo (gfx1151) on Ubuntu | self-hosted `[self-hosted, linux, devlab-dispatch, strix-halo]` | `1` |
| `e2e-gpu-strix-windows` | `e2e-selfhosted.yml` | Strix Halo (gfx1151) on Windows 11 | self-hosted `[self-hosted, windows, devlab-dispatch, strix-halo]` | `1` |
| `e2e-wsl` | `e2e-selfhosted.yml` | Strix Halo (gfx1151) on Ubuntu under WSL2 | self-hosted `[self-hosted, windows, devlab-dispatch, strix-halo]` | `0` |

On `pull_request` and `merge_group`, `e2e-gpu-strix-ubuntu` is skipped; it still
runs on `push` and dispatch. Over 7 days 35% of its merge-queue jobs (98 of 281)
were cancelled at the 45 min cap; the check is not required and the queue does
not wait for it. On a
PR the other lanes above run: the Windows Strix Halo pool, beside the MI325X
queue gate `e2e-gpu-queue` described earlier.

The last column is the lane's declaration of whether it has a GPU. On a lane
that declares `1`, the harness fails before any scenario runs if its capability
probe finds no usable AMD GPU, and after the run if no `@requires-gpu` (or
`@requires-multi-gpu`) scenario executed; on every lane it fails if the probe
could not read the binary under test or if no scenario executed at all. `nightly.yml`'s self-hosted lanes
declare the same way (`0` only for `e2e-wsl-nightly`), as does every lane of
[`run-e2e-lane.sh`](../scripts/run-e2e-lane.sh). `every_self_hosted_lane_declares_whether_it_has_a_gpu`
in [`workflow_contract.rs`](../xtask/src/workflow_contract.rs) fails when a
self-hosted lane declares neither. See the [E2E README](../tests/e2e-cucumber/README.md)'s
"Lane verdict".

`e2e-gpu-strix-ubuntu` additionally runs a `strategy.matrix.channel: [release,
nightly]` axis: two concurrent legs on the same job, channel-suffixed artifact
names, so that lane proves the nightly package channel boots. It no longer runs
on `pull_request`, so on a PR no lane exercises the nightly channel; it runs on
`push`, dispatch and in `nightly.yml`'s channel matrix (ROCMAI-429).

All three Strix Halo lanes run on the AMD Ryzen DevLab Dispatch pool: a fresh
runner is registered per job and destroyed after, opt-in only via the
`devlab-dispatch` label, so the pool never picks up a job by accident even
though its hosts also carry `strix-halo`. `e2e-wsl` lands on the same
Windows hosts as `e2e-gpu-strix-windows` — it installs WSL2 and an
Ubuntu-24.04 distro fresh inside the job rather than needing a dedicated
`wsl`-labeled runner. That distro is unregistered between jobs by the pool's
own design (confirmed by its maintainer, along with `/dev/dxg` passthrough
working on these hosts), so every run pays a ~5min distro-install cost before
cloning the checkout into the guest's native filesystem to avoid building
against the slow DrvFs mount. The distro is deliberately left without ROCm's
WSL driver bridge — see "What the WSL distro needs" below.

The Strix Halo lanes in this table run on the DevLab Dispatch pool, and so do
their nightly counterparts: `nightly.yml`'s `e2e-gpu-nightly-strix` (Ubuntu),
`e2e-gpu-nightly-strix-windows` and `e2e-wsl-nightly` all use the same
`runs-on` labels as `e2e-gpu-strix-ubuntu`, `e2e-gpu-strix-windows` and
`e2e-wsl` (pinned by `nightly_devlab_dispatch_lanes_share_the_per_pr_pool_labels`
in `xtask/src/workflow_contract.rs`). The Ubuntu nightly lane used to pin the
static `native` label; that host is offline, so the lane sat queued until the
run cap and never ran. Whether a `native`- or `wsl`-labeled runner remains
registered no longer matters: nothing targets one.

Every label in a `runs-on` must narrow the pool to one kind of hardware. In
particular a lane pins a hardware label such as `strix-halo` (with
`devlab-dispatch`) rather than `amd-gpu`: `amd-gpu` is carried by AMD GPU runners
of more than one architecture, so it selects a mixed-silicon pool (it once let
the MI300X lane land on a Strix Halo host). `every_self_hosted_lane_pins_a_hardware_label` in
`xtask/src/workflow_contract.rs` enforces this, because the failure is quiet —
the lane simply passes on the wrong GPU and reports under the label it was
named for.

No workflow other than [`queue-run.yml`](../.github/workflows/queue-run.yml),
[`nightly-queue.yml`](../.github/workflows/nightly-queue.yml) and
[`queue-pr-run.yml`](../.github/workflows/queue-pr-run.yml) may name the
`queue-report` label.
The shared-queue publishing runner carries that label alone, without GitHub's
default `self-hosted`, OS and architecture labels, so a job reaches it only by
naming that label, and `queue_nightly_publisher_holds_no_credential` in
[`workflow_contract.rs`](../xtask/src/workflow_contract.rs) fails if another workflow on `main` names it
literally. A label assembled from an expression is not seen; the rule guards
against mistakes, not evasion. The runner is registered to this repository
alone, so no runner group reaches it. See
[nightly-on-the-queue.md](nightly-on-the-queue.md).

`e2e` is the blocking, GitHub-hosted mock job: `@requires-gpu` scenarios
resolve to skip here, and known bugs resolve to xfail from
`expectations.toml`. It is a required check and must stay green.

The self-hosted jobs (`e2e-gpu-strix-ubuntu`, `e2e-gpu-strix-windows`,
and `e2e-wsl`) run on AMD GPU systems, so they
exercise host/GPU detection, engine `detect`/`capabilities`, and live serving
scenarios that the mock job cannot. The WSL lane declares no usable GPU
(`E2E_EXPECT_GPU=0`) and its GPU preflight is advisory, as described below.

`e2e-wsl` runs on the DevLab Dispatch pool. Its WSL2/Ubuntu-24.04 distro is
built fresh inside every job (see above), so there is nothing of its own for
a reclaim step to clean up. The sibling Linux lane still carries a `Reclaim
GPU from stray E2E processes` step, retained from when that lane ran on a
static host rather than added for anything specific to the pool; both lanes
now pin the same `devlab-dispatch` label, so whether that step still earns
its place there is a separate, open question, not something this paragraph
answers. Beyond that, `e2e-wsl` otherwise mirrors the Linux lane: GPU
preflight, toolchain bootstrap, shared-runtime pre-warm, then the full suite
with no hand filtering. It covers WSL host detection, the
Windows-to-WSL execution boundary, and whatever GPU access WSL exposes on that
machine. The GPU preflight is advisory here precisely because GPU-on-WSL is
what the lane is proving out. The lane declares `E2E_EXPECT_GPU=0` (forwarded
into the guest through `WSLENV`), because its distro is deliberately left
without the driver bridge (see "What the WSL distro needs"): the capability
probe resolves `@requires-gpu` scenarios to not-applicable, the harness prints
a note saying so rather than failing, and the rest of the suite still runs. If
the probe finds a usable GPU anyway, the harness notes that the declaration is
stale and runs the GPU scenarios. Scenarios the product deliberately routes around on WSL carry
`@requires-bare-metal`;
scenarios whose premise *is* a WSL host carry `@requires-wsl`, and this is the
only lane that runs them.

`rocm diagnose` is no longer one of the things routed around: it carries a WSL
catalog of its own, so the `@requires-wsl` diagnose scenarios — that a WSL host
is never given a bare-metal cause, and that a WSL remedy is explained rather
than carried out — are proven here and nowhere else.

### What the WSL distro needs

The distro is fresh every job (see above), so the lane provisions it from
scratch each run: `pkg-config`, `build-essential`, `libcap-dev` and friends to
build the workspace, installed unconditionally — the guest always runs as
`root`, so there's no passwordless-sudo gate to check. `sudo` is on that list
anyway, because `rocm install driver` emits a hard `command -v sudo`
precondition into its WSL plan even for a root caller.

What the lane deliberately does *not* provision is ROCm's WSL driver bridge.
Installing ROCDXG is `rocm install driver`'s own job, and the `@requires-wsl`
driver scenarios assert on the plan that command produces — a lane that
pre-installed it would hand those scenarios a host already in the state the
command under test exists to reach. That costs no coverage today, because
`rocm-smi` is absent too, so `@requires-gpu` scenarios resolve to skip either
way (see `e2e-wsl`'s own step comments in `e2e-selfhosted.yml`). This is why
the lane declares `E2E_EXPECT_GPU=0`; a lane that provisions the bridge
declares `1` instead.

GPU coverage additionally needs ROCm's WSL passthrough to be complete —
`/dev/dxg` and dxcore alone are not enough, `librocdxg.so` must be present and
the loader must be able to find it (an `ldconfig` entry, a directory on
`LD_LIBRARY_PATH`, or the directory of the runtime that opens it) too. `rocm examine` reports the verdict as
`driver_status: wsl_rocdxg_ready`; anything else (`wsl_rocdxg_missing`,
`wsl_gpu_plumbing_missing`) means the runtime cannot reach the device even
though `detected_gfx_target` still names it, because that target is read from
the Windows-side driver. The capability probe keys `@requires-gpu` on the
driver verdict rather than the target for exactly this reason, so a distro
without the passthrough runs the non-GPU suite and reports the GPU scenarios as
not applicable, instead of failing them on a premise the host cannot meet.

Each workflow has its own consolidated report job. `ci.yml`'s `e2e-report`
covers the mock platform and is a required check, so it also carries a verdict:
its last step fails unless the `E2E tests` job concluded `success`. That is the
24.04 leg of the `e2e` matrix and the one required check; the step reads it from
the run's job list, not from `needs.e2e.result`, which aggregates both legs and
would make the non-required 26.04 leg block merges through this check. The step
fails closed when the job list cannot be read or no single job has that name,
and the job is produced whenever `e2e` is: when the lane's gate decides not to
run (a pull request matching no heavy path, a `clippy` that did not succeed,
or a `build-and-test` that reached no verdict) `E2E tests` runs no scenario and
concludes `success`, so this check reports
success and gates nothing beyond what `E2E tests` does;
`e2e-selfhosted.yml`'s `e2e-report` covers its self-hosted GPU platforms (a
pull request runs only the gfx942 (MI325X queue) and Windows Strix Halo pool lanes among them);
`nightly.yml`'s `e2e-report-nightly` covers a strict superset of those
platforms (it adds the Strix Halo Ubuntu, Windows and WSL2 nightly lanes) with the `@nightly` scenarios included. The
R9700, MI350P and W7900 nightlies run on the queue, whose lanes the report reads
separately (next paragraph). Each joins its platforms'
reports — including partial or failed runs — by scenario id into one HTML report
and GitHub step summary. Since ROCMAI-429 the report keys each column by
`(platform_slug, channel)` rather than platform alone, so `nightly.yml`'s
release/nightly channel matrix renders two columns per platform instead of
one channel's result silently overwriting the other.

`e2e-report-nightly` also reads the shared queue's nightly (below), which runs
R9700, MI350P, W7900 and the Instinct lanes of the queue's fleet. It fetches the
`queue-run-results` artifact of the newest queue run that tested `main` and
finished, and started, in the last 24 hours, and `cargo xtask e2e-queue-import`
puts each lane's reports among the others, as `MI325X (queue) Linux (release)`
and the like. A lane the queue does not block on is labelled `(queue, advisory)`
and does not count towards the release-readiness verdict; a blocking lane that
came back with no result is shown as `EMPTY` and does. The page opens with a
`Queue lanes` table. A missing or late queue run never fails the report: the
page says no queue lanes are in it. See
[The support matrix and the wiki](nightly-on-the-queue.md#the-support-matrix-and-the-wiki).

On `main`, the `publish-e2e-wiki` job in `nightly.yml` also copies the
consolidated nightly matrix to the `E2E-Support-Matrix` page of the repository
wiki, overwriting it each night (the page header names the run, commit and
date). It skips cancelled runs and runs that consolidated no platforms. It also
runs when `e2e-report-nightly` failed, which includes any lane's `release` or
`nightly` leg dying before it uploads its report: that is a broken nightly, and
the grid is then most worth reading. The page guard still leaves the previous
page in place when the consolidation has no platform table. One-time
setup: enable the wiki and save its first page in the GitHub web UI, because
GitHub does not create the wiki's git repository until then and the job fails
with that explanation until it exists.

Each row of that page is one lane and package channel. Its Platform cell lists
the ROCm, vLLM and lemonade versions the run served on, then the exact GFX
target and the package source (index URL and source layout generation) the
active runtime was installed from. Both are read from that runtime's own
registry record by the harness (`collect_versions` in
[`capability.rs`](../tests/e2e-cucumber/src/capability.rs)), never from a
workflow label, so a lane running on a legacy or different source shows that
source instead of the one the workflow meant. The harness reads the record with its own copy of the CLI's lookup (`wheel_composition_device_target` and the source-layout fallback), tied to it only by a comment, so a change to the record shape needs the harness updated by hand. A row omits the target or the
source when it has no managed runtime, when its runtime's record predates the
field, when the record carries none (a tarball runtime has no index URL, and a
wheel runtime whose device target was not resolved exactly has no target), or,
for the source, when a legacy record has no index URL. What
a lane skips on a given platform follows from the `@requires-*` tags above.

To reproduce a lane's result locally, pre-warm a runtimes tree from the same
target and source the Platform cell names and export `E2E_SHARED_RUNTIMES_DIR`
to it (see [the shared pre-warmed runtime](#the-shared-pre-warmed-runtime)).
Without that variable each scenario runs in its own isolated data directory,
sees no runtime, and installs one itself at the default channel (a multi-GiB
download that also occupies the GPU), so the run does not use the runtime you
installed. Install with `rocm install sdk --channel release|nightly`;
`--family` takes a family label such as `gfx110X-all`, not the exact target, and
no flag selects the package source, so treat the cell as what to compare
against, not what to pass. Then run a scenario that exercises the runtime, for
example `cargo xtask e2e -- -n "serve-05"` on a vLLM lane or `-n "serve-07"` on
a lemonade lane (the Strix Halo, R9700 and W7900 rows serve on lemonade). `-n` is a regex
over the scenario name, not a prefix, and not the `@id:` slug the report
anchors show. It skips the host capability checks, so pick a scenario whose
`@requires-*` tags (such as `@requires-engine:vllm`) your host meets; see
[testing.md](testing.md) for how to select a scenario.

`nightly.yml` also computes a mechanical GO/NO-GO release-readiness verdict
via `cargo xtask release-readiness`: it gates on the nightly Linux/Windows
build results, the consolidated E2E failure total, and the `e2e-report-nightly`
job's own result (so a lane that dies before uploading a report still fails
the gate), and buckets commits since the last release tag into
features/fixes/breaking changes. Unlike the wiki-publish jobs above, the
`release-readiness-nightly` and `release-readiness-narrative` jobs have no
`main`/repo guard — they run on any branch this workflow is dispatched on.
The narrative job drafts prose from those facts via `actions/ai-inference`
(needs a Copilot-licensed PAT in the `COPILOT_PAT` repo secret; allowed to
fail without blocking the table). `publish-release-readiness-wiki` then
publishes the verdict table, plus the narrative if one was produced, to the
`Release-Readiness` wiki page, gated on `main`/repo like `publish-e2e-wiki`
and sharing its one-time wiki setup and skip-on-degenerate-table guard. Like
`publish-e2e-wiki`, it still runs after its upstream job failed, and it also
publishes an explicit "evidence unavailable" notice when
`release-readiness-nightly` fails outright, instead of leaving the wiki showing
a stale verdict with no sign it's stale.

The lane artifacts are named canonically (`e2e-gpu-report`, `e2e-gpu-strix-ubuntu-n-1-report`,
`e2e-gpu-strix-ubuntu-n-2-report`, `e2e-gpu-strix-ubuntu-report`,
`e2e-gpu-strix-windows-n-1-report`, `e2e-gpu-strix-windows-n-2-report`,
`e2e-gpu-strix-windows-report`, `e2e-gpu-strix-wsl-n-1-report`,
`e2e-gpu-strix-wsl-n-2-report`, `e2e-gpu-strix-wsl-report`, `e2e-report`) in `ci.yml` and
`e2e-selfhosted.yml`, because the report derives each platform's name and OS
from the artifact name. The `-n-1`/`-n-2` suffixes are the non-`current` legs
of the per-PR `sdk_version` matrix (below, under "Triggers"); a `current`-leg
artifact keeps its pre-matrix name unchanged. `nightly.yml`'s self-hosted lanes run a `channel:
[release, nightly]` matrix and append the channel as the final segment before
the `-report` affix (e.g. `e2e-gpu-strix-windows-nightly-report`); the report
strips that segment before matching, so the platform/OS derivation is
unaffected, and the channel itself is read from each artifact's
`platform.json` (or, if absent, this suffix) to keep release and nightly runs
of the same platform in separate columns. An unrecognised name renders as a
guessed platform on Linux, which would report a Windows lane as Linux;
`xtask`'s `every_uploaded_e2e_artifact_has_a_name_the_report_can_label` guards
against it.

## GPU visibility on the hardware pool

A hardware job does not necessarily get every GPU its host has. On the
self-hosted pool, and on the shared GPU queue's Linux pods
([nightly-on-the-queue.md](nightly-on-the-queue.md)), the PCI bus listing
(`lspci`, `/sys/bus/pci`, and possibly `/sys/class/drm`) describes the whole
host. What the job can use can be narrower, and shows in what it can read
through the kernel's compute topology (`/sys/class/kfd/kfd/topology/nodes`)
and the render nodes (`/dev/dri/renderD*`). On the retired self-hosted MI300X lane a job had
seen eight AMD GPUs on the bus but one kernel GPU node and one render
device; on the MI350P and Radeon R9700 lanes, one kernel GPU node with
several AMD GPUs on the bus (their exact bus and render-device counts were
not recorded). What restricts a job is set outside this repository, by the
runner's or the queue's own isolation, which this repository cannot verify
([nightly-on-the-queue.md](nightly-on-the-queue.md#why-it-works-this-way)).
How many a job gets is a property of the runner, not of the change under
test, and can differ between lanes and over time.

Write a GPU-count assertion against what the job can reach, never against
the bus:

- compare against the KFD GPU nodes (nodes reporting a nonzero
  `gfx_target_version`: read from the node's `properties` file, or from a
  standalone `gfx_target_version` file where `properties` states none, as the
  product does), or against the AMD entries in
  `rocm examine --json`'s `gpus[]`, which is that set whenever KFD reports at
  least one GPU node: `examine` matches the kernel's GPU nodes to the PCI scan
  by address;
- do not assert that the bus count equals the reachable count, in either
  direction: when KFD reports at least one GPU node, AMD devices on the bus
  that the kernel does not expose appear only in a `notes` entry, not in
  `gpus[]`, and a partitioned Instinct shows
  several GPU nodes for one PCI address;
- derive the expected number from the host at run time rather than
  hard-coding it, and gate a premise of more than one GPU with
  `@requires-multi-gpu`, which counts those same KFD GPU nodes. It falls
  back to the amdgpu DRM cards where KFD lists no GPU node or `/dev/kfd`
  exists but its topology cannot be read, a hedge rather than a description
  of known hardware; on that fallback the count can describe the whole host
  rather than this job.

examine-17 (`@id:examine-lists-every-gpu-with-its-address-and-target` in
[examine.feature](../tests/e2e-cucumber/features/examine.feature), step
`assert_gpus_match_kfd_nodes` in
[examine_steps.rs](../tests/e2e-cucumber/tests/e2e/examine_steps.rs)) is the
worked example of comparing `gpus[]` with the KFD GPU nodes, though its step
reads `gfx_target_version` from `properties` only, without the standalone-file
fallback the first bullet describes. The product side is
`apply_kernel_gpu_membership` in
[linux_gpus.rs](../crates/rocm-core/src/examine/linux_gpus.rs). A red lane
where the bus and the kernel disagree is the environment, not a regression:
re-express the assertion, do not tag it out or weaken it.

## Engine is not an independently selectable axis

None of the tables above vary the serve engine as a matrix dimension, because
no workflow passes an explicit `--engine` or configures a `default_engine`,
so hardware/OS is what drives the engine the E2E harness expects by default
(`select_serve_engine` in [`serve_engine_select.rs`](../apps/rocm/src/serve_engine_select.rs)
checks explicit/configured overrides first, then the GPU-family preference
— but only if the model's recipe actually supports that engine — then the
recipe's own first preferred engine, and finally the platform default).
[`capability.rs`](../tests/e2e-cucumber/src/capability.rs)'s
`effective_serve_engine()` predicts what `rocm serve` would pick with no
`--engine` on a given host, re-implementing the product's
`preferred_serve_engine_for_host_gpu_summary`:

```rust
pub fn effective_serve_engine(gfx_target: Option<&str>, os_family: &str) -> String {
    if os_family.eq_ignore_ascii_case("windows") {
        return "lemonade".to_owned();
    }
    if family_prefers_vllm(gfx_target) {
        "vllm".to_owned()
    } else {
        "lemonade".to_owned()
    }
}
```

Any native Windows host resolves to `lemonade` (the vLLM adapter does not
run there; WSL reports `os_family` `"linux"` and stays vLLM-eligible);
otherwise `vllm` is only preferred for the `*-dcgpu` families and
`gfx906`/`gfx908`/`gfx90a`. Consequences for the lanes above:

- Strix Halo is `gfx1151` on every OS, so all three Strix lanes
  (Ubuntu, Windows, WSL2) and their nightly counterparts are lemonade-only —
  no matrix value turns a Strix lane into a vLLM lane.
- gfx942 is the only per-PR target where vLLM is the effective engine, so the
  per-PR vLLM lane is the gfx942 check, `e2e-gpu-queue` (an MI325X on the
  queue).
- Adding a vLLM lane to the default-engine lanes above means adding hardware
  from a vLLM-eligible family, not adding an `engine:` value to a workflow
  matrix. A scenario that needs a specific engine regardless of host pins it
  instead with `@requires-engine:<vllm|lemonade>`, which skips where that
  engine can't start.

## Triggers

The GPU jobs (in `e2e-selfhosted.yml`) run automatically on `push`,
`pull_request` (all lanes but `e2e-gpu-strix-ubuntu`), and
`merge_group` (the Windows Strix Halo and WSL2 lanes only: the gfx942 queue lane and
Strix Ubuntu are not required for merging and so are skipped in the merge queue rather
than left queued on limited capacity or hung at their cap after its PR
has merged) when the workflow's own `changes` job's
`serve` path filter is `true`. That job classifies paths
through the [classify-changes](../.github/actions/classify-changes/action.yml)
action that `ci.yml`'s `changes` job uses too, so both workflows read one
definition of each category. A new push to a pull request
cancels that PR's older run; push, `merge_group` and manual runs each get a
group of their own, so none is cancelled or replaced by another. The heavy
`@merge-queue` serves therefore no longer run on gfx942, the only per-PR vLLM
target (`e2e-gpu-queue`): they run only on the Windows Strix Halo and WSL2 lanes (both set
`E2E_MERGE_QUEUE` for `merge_group`), and the only vLLM serve
before a change lands is the per-PR canary (`serve-05`), which runs when the
`serve` filter matches. **The merge queue has no Linux GPU lane**: the gfx942
queue lane and Strix Ubuntu both skip `merge_group`, so it runs only Windows Strix and
WSL2. `push` fires on `main` and on any `release/**` branch, so pushing to a
release branch runs every lane (the gfx942 queue lane and the three Strix lanes; only the Strix lanes expand the `sdk_version` matrix below) ahead of
cutting the `v*` tag that `release.yml` builds/publishes from — this is the
release-candidate regression gate; `pull_request` fires against any base
branch. Merging or closing a pull request also starts a run (`closed` is a
listed `pull_request` activity type) that joins that PR's group and runs only a
no-op job, so it supersedes the PR's earlier run and frees runners where the
cancel completes. A run whose job is still queued for a runner may not finish
cancelling, so it can keep its place in the queue until the runner picks the
job up; no lane carries a stale-run guard to end itself.

On a release-branch push, every self-hosted GPU job additionally expands into
a `strategy.matrix.sdk_version` of `[current, n-1, n-2]` (ROCMAI-430) — three
legs, each pinning `cargo xtask e2e-prewarm --release-label <leg>` to a
different TheRock SDK version (`current` tracks the channel's latest;
`n-1`/`n-2` pin the prior two final releases, read at run time from the
release channel's package indexes by
[`xtask/src/rocm_releases.rs`](../xtask/src/rocm_releases.rs)). The lookup
merges the ROCm 7 and ROCm 10 indexes and fails if either is unreachable
(each listing is fetched with up to three `curl` retries), so a new release
moves the pins with no edit. The `changes` job resolves the pins once with
`cargo xtask release-pins` and hands them to every leg as `E2E_RELEASE_PINS`,
so all legs of one run pin the same versions even if a release is published
mid-run.
Off a release-branch push the matrix resolves to `[current]` only, so an
ordinary PR run is unaffected. Each leg uploads its own artifact (the
`-n-1`/`-n-2` suffix above); the pre-warm's runtime-key design lets all three
versions share one pre-warmed runtime tree rather than needing separate ones.
`e2e-gpu-strix-ubuntu` layers this `sdk_version` axis alongside its
pre-existing `channel` axis (ROCMAI-125) rather than replacing it, so a
release-branch push runs four of the six `channel` × `sdk_version`
combinations on that lane: the `nightly` channel is excluded from `n-1`/`n-2`,
because it only carries the latest (pre-)release builds and cannot resolve the
pinned released versions (`rocm install sdk` fails with "no mutually compatible
TheRock ... versions"); those versions are covered by the `release` channel.

`serve` is narrower than `heavy`: it matches only
paths that can change serve *behaviour* or the GPU E2E harness (the engines, the
serve code path in `apps/rocm`/`apps/rocmd`, `rocm-core`, the e2e-cucumber crate,
plus broad-dependency safety nets), **not** a blanket `**/*.rs`. So a Rust change
that cannot affect serving — e.g. a dashboard-only or unrelated-crate PR — skips
the heavy GPU matrix, while compile coverage for every crate still runs on
`ci.yml`'s always-on build/test lanes. Off `pull_request` (push/merge_group) the
filter is forced `true`, so the full matrix (minus the gfx942 queue lane and Strix Ubuntu
in the merge queue) always runs there. It is also forced `true` on a pull
request that changes a file that neither a category of the action nor its
`inert` list (files no gated job reads, such as the issue templates) names, so
a new kind of file runs the matrix until it is classified. Unlike the
pre-split layout the GPU jobs do **not** gate on the hosted `build-and-test` job
— cross-workflow `needs` is not possible, so each GPU job builds the `rocm`
binary itself as its first real step (a broken build fails that job fast and
non-fatally). `ci.yml`'s required `build-and-test` and mock `e2e` remain the
authoritative pre-merge build gate; `ci.yml`'s own `push` trigger stays
`main`-only, so it does not run on the release-branch commit itself — a
direct push or cherry-pick to a release branch is not covered by it. Coverage
instead comes from whatever pull request produced that commit
(`e2e-selfhosted.yml` gates on nothing but its own build, per the previous
paragraph, and the self-hosted lanes build the binary themselves rather than
compensating for the hosted gate).

They can also be triggered manually via `e2e-selfhosted.yml`'s
`workflow_dispatch`, independent of the `serve` gate, with these inputs:

- `platform` (choice: `all`, `gfx942-queue`, `strix-ubuntu`, `strix-windows`,
  `strix-wsl`) — which job(s) to run. `gfx942-queue`
  maps to `e2e-gpu-queue`, `strix-ubuntu` to `e2e-gpu-strix-ubuntu`, `strix-windows` to
  `e2e-gpu-strix-windows`, and `strix-wsl` to `e2e-wsl`. (The mock lane has its own `platform` input on `ci.yml`; it
  is not part of this workflow.)
- `name_filter` (string) — a scenario-name regex forwarded to the cucumber
  harness (`cargo xtask e2e -- --name <regex>`) so a dispatch can run a
  single scenario instead of the full suite. Empty runs everything applicable
  to the selected platform(s).
- `include_nightly` (boolean, default `false`) — opts a dispatch into
  `@nightly`-tagged scenarios (e.g. large-model serves, cold installs) that
  are otherwise skipped on a normal push/PR run to keep it fast.

Dispatch the GPU lanes with, e.g.:

```bash
gh workflow run e2e-selfhosted.yml --ref <ref> -f platform=gfx942-queue
```

## Nightly lanes that never get a runner

GitHub cannot time a job out while it waits for a runner: `timeout-minutes`
only counts once a runner has taken the job, and a job that is still queued
after 24 hours is cancelled. A lane whose runner pool is offline or saturated
therefore held `nightly.yml` pending for a day, and the report and readiness
jobs, which wait on every lane, never ran.

`nightly.yml` bounds that wait itself:

- `e2e-lanes-settled` stands in for the lanes in the report job's `needs`. It
  polls the run's own job list
  ([`settle-e2e-lanes.sh`](../.github/scripts/settle-e2e-lanes.sh)) and settles
  once every lane leg has finished or can be given up on: a leg still queued
  after `QUEUE_DEADLINE_MINUTES` (60, or the `queue_deadline_minutes` dispatch
  input) is abandoned unless another leg of the same lane has started or
  finished (a pool with one runner serves a lane's `release` and `nightly` legs
  one after the other, so the queued leg is waiting its turn, not unserved).
  A leg that started, or that is queued behind a started sibling, is waited for
  but abandoned at `HARD_DEADLINE_MINUTES` (240) so a hung runner cannot hold
  the wait either.
  A lane that starts just inside the queue deadline still has its full
  `timeout-minutes`, so the script refuses a queue deadline that, plus
  `LANE_RUN_MINUTES` (120), would pass the hard deadline: the input is whole
  minutes, at most 120.
- `e2e-report-nightly`, the readiness jobs and the wiki publishers then run on
  whatever finished. An abandoned lane has no report artifact, so the report
  job's missing-report check flags it by name, the consolidated grid shows the
  gap and readiness reads it as a failed report rather than as success.
- `cancel-abandoned-e2e-lanes` runs after every other job and cancels the run,
  which is what stops the abandoned legs from holding the run open until the
  24-hour limit. It runs only when something was abandoned or the settle job
  itself failed or was cancelled (nothing else bounds the wait then; GitHub
  reports a job killed by its own `timeout-minutes` as `cancelled`), and only
  after the report and readiness jobs are done, because cancelling the run also
  skips any job that is still gated on `!cancelled()`. The settle script fails
  itself when the run's job list stays unreadable for long enough to span the
  hard deadline, rather than polling until the job's cap.

To try a change to these jobs from a branch without publishing a nightly
release, dispatch the workflow with `skip_build` set:

```bash
gh workflow run nightly.yml --ref <branch> -f skip_build=true
```

Add `-f queue_deadline_minutes=5` to give up on lanes that have no runner after
five minutes, which exercises the give-up and cancel path without a long wait.

That skips the Linux and Windows builds and the release publish, and runs the
lanes, the report, readiness and the settle job. The wiki publishers run only
from `main`, so a `skip_build` dispatch from `main` still updates the wiki.

A lane added to `nightly.yml` must be added to the `LANES` list of
`e2e-lanes-settled`;
`nightly_report_reads_lanes_through_the_queue_deadline_job` fails until it is,
and also fails if a job waits on a lane directly. The per-PR workflow does not
use the settle script: its lanes stay in the report's `needs`.

## The shared pre-warmed runtime

Nearly every GPU serve scenario points its `data/runtimes` at one shared,
pre-warmed managed runtime tree (`E2E_SHARED_RUNTIMES_DIR`), so a multi-GiB
`rocm install sdk` happens once per runner instead of once per scenario. The tree
lives on the runner's workspace — persistent across runs on a long-lived
runner, rebuilt by the prewarm step below on each ephemeral
DevLab Dispatch pool run — survives `git clean`, and is namespaced
by source-layout generation (`e2e-prewarm-multi-arch-v2`) so a branch using a new
package layout cannot poison the cache consumed by code that only understands the
previous layout.

The tree may hold **more than one** runtime — the pre-warm installs a newer one
side by side when the channel index publishes it (below) — so scenarios must not
rely on the CLI auto-selecting a runtime, which it deliberately declines to do
once two are installed. Each scenario keeps its own config dir, so the pre-warm's
`--activate` is invisible to it; the precondition steps re-activate from the
tree's own `active.json`, which lives inside the shared tree and is therefore
visible through the symlink. Without that, a serve fails with `no active ROCm
runtime is configured` while the precondition still passes.

It is a **cache with invalidation and repair**, not a one-shot install. Each
self-hosted lane calls:

```bash
cargo xtask e2e-prewarm --channel release --prewarm-dir "$prewarm"
```

(`e2e-gpu-strix-ubuntu`'s two channel-matrix legs pass `--channel ${{
matrix.channel }}` instead, resolving to `release` or `nightly` per leg;
every other lane is release-only and keeps the literal `--channel release`
above.)

before the suite. `rocm update` compares both the channel version and the wheel
composition recorded in the runtime manifest (source-layout generation and exact
pinned package specs, including the `device-<target>` payload). A deterministic
composition fingerprint is part of each wheel runtime key, so a corrected
composition is installed beside — never over — the old environment. Each report
line also carries `target=<key>`: the runtime key an apply from that line would
produce, which on a superseded manifest is its already-installed replacement.
Pre-warm then:

- installs the SDK when nothing is present for that channel;
- installs a newer runtime **side-by-side** and activates it
  (`rocm update --apply --runtime <key> --activate`) when the index is ahead;
- replaces a same-version runtime side-by-side when its manifest has an older or
  missing wheel composition, then activates the composition-keyed replacement;
- treats that repair as complete while the matching replacement remains installed,
  so retained legacy manifests do not trigger repeated repairs or notifications;
- activates the runtime a reuse actually means — after a repair that is the
  replacement named by `target=`, not the superseded manifest the line belongs to;
- ensures the default engine is installed even when the runtime itself is reused;
- removes the active runtime before deciding when its Python cannot `import
  torchvision.ops` because torch and torchvision do not match (the
  `operator torchvision::nms does not exist` error) and the default engine
  imports torch, so the decision that follows installs afresh. It does not do
  this for a pre-warm pinned to an exact version, for a runtime the report
  marks `ahead_of_index`, or when `rocm update` cannot say which: the runtime
  stays, and the check below fails with the manual advice. Any other import
  failure is left for the check below. A mismatch that the engine install itself
  creates on a reused runtime is found by that check, fails this run, and is
  removed at the start of the next one;
- then fails the pre-warm if the active runtime's Python cannot `import
  torchvision.ops`, where the default engine imports torch (every engine but
  Lemonade; for Lemonade the finding is a warning). A mismatch would otherwise
  fail each vLLM serve scenario after its readiness timeout. The probe runs the
  runtime's own interpreter, which is where vLLM installs its packages, with the
  library directories the runtime's manifest records on the loader path, and is
  killed after 120 seconds. The error names the runtime; for a mismatch it says
  to run the pre-warm again, which removes the runtime and reinstalls, and for
  another failure, or a mismatch the repair declined, it gives the `rocm runtimes uninstall` command with the
  pre-warm tree's directories. If the runtime was installed by that same run,
  the installer produced the broken pair and the error says so instead. The
  check is skipped for a runtime with no torchvision, a tree with no active
  runtime or no recorded interpreter, and a shared library that fails to load
  when the manifest records no library directories to supply (a warning). An
  unreadable `active.json` or registry manifest, a marker without
  `runtime_key`, or an interpreter that will not start fails the pre-warm;
- reuses the existing tree when it is `up_to_date`, when it is `ahead_of_index`
  (a pinned build newer than the index must not be rolled back and cannot be
  reproduced from the index, so it is never offered a repair), or when freshness
  cannot be established at all — an unreachable index reuses and warns rather than
  re-downloading gigabytes or failing the lane;
- prunes with `rocm storage remove-old-installs` after any install, update, or
  repair, so the multi-version cache stays bounded.

The invocation above is what every lane in this tree runs today; see "The
three-stage validation ladder" above for the pin status and the pending
SDK-version-pin work (ROCMAI-430).

The runtime is always installed **in place**: `install sdk` bakes absolute paths
into the runtime manifest, so a tree that is moved after installation leaves every
serve pointing at a path that no longer exists.

This replaced an existence-only guard that never reinstalled, which had frozen both
MI300X runners (since retired) on a 16-day-old runtime and left drift from a fresh install untested
(`EAI-8057`). The decision logic lives in `xtask` rather than the workflows because
the pre-warm block is duplicated across multiple jobs in two shells;
[`xtask/src/e2e_prewarm.rs`](../xtask/src/e2e_prewarm.rs) carries unit tests for each freshness verdict, and the
`runtime-update-reports-freshness` scenario pins the `rocm update` output shape those tests assume.

A pre-warm invoked with `--version`/`--build-date` overrides most of the above: a
pin opts out of following the channel index's latest entirely, so the
update/reuse-at-latest logic above does not apply. `rocm update` always resolves
a channel to the index's latest version and has no notion of "stay on the
version I originally pinned," so a pinned run instead looks for an
already-installed runtime whose key names that exact pin. It still self-heals
that runtime's own stale composition via repair, but never follows
`update`/`repair` toward the index's latest key, and installs a fresh
side-by-side runtime only when no match is found. See
[`decide()`](../xtask/src/e2e_prewarm.rs)'s doc comment for the full rationale.

Two failures of the pre-warm's installs are not the lane's failure:

- **A server error from the index.** `rocm install sdk` and `rocm update --apply`
  are run again, up to four attempts a minute apart, when the CLI reports
  `HTTP 5xx while fetching <url>`. Anything else, a 404 included, fails on the
  first attempt.
- **vLLM refusing an unpinned nightly SDK** (`has no static build pin`). The pre-warm
  records the reason in `e2e-engine-not-applicable.txt` in the runtimes directory,
  and the suite reports the `@requires-gpu` scenarios that serve with vLLM (serve, bench and chat scenarios, and any that pin the engine) as not applicable
  instead of running each into the refusal; the chat scenarios without `@requires-gpu` (chat-06, chat-07) run against the mock server, and an expected-failure row keyed on the engine (chat-06's) is ignored for them. A pinned nightly, the release channel
  and every other engine's failure stay fatal. This is temporary: once vLLM wheels
  for the 10.3 SDK exist and the discover table in
  [`discover_builds.rs`](../engines/vllm/src/discover_builds.rs) has a 10.3 row,
  remove the marker file, `HostCapability::engine_not_applicable` and its two
  clauses in the harness: the not-applicable skip in `resolve` and the
  `engine_not_applicable` arm of `backs_background_model_with_mock`. That
  function's `!has_amd_gpu` arm stays: backing the background model with the
  mock on a host with no usable GPU is permanent, not part of this workaround.

## Blocking vs. non-blocking

The self-hosted jobs — `e2e-gpu-strix-ubuntu`,
`e2e-gpu-strix-windows`, and `e2e-wsl` — all run with
check names that are absent from branch protection's required-status-check
list (see below), so a hardware failure never gates a PR merge no matter how
it reports. They run with `continue-on-error: false`, so a real
regression shows red instead of always green. Their results also surface in
the self-hosted consolidated report for visibility. A lane that ran but uploaded
no report (it died before writing its results) fails the consolidated report
job, naming the lane, rather than silently dropping out of the grid (the gfx942
queue lane is decided by `gfx942-gate.sh`, see above); on a
`continue-on-error: true` lane that is the only red signal for such a failure.
The nightly report job applies the same check to every nightly lane.

A lane the harness failed after its run (no scenario executed, or no GPU
scenario, `@requires-gpu` or `@requires-multi-gpu`, on an `E2E_EXPECT_GPU=1`
lane) records the reason in its `platform.json`, and its row reads FAIL with the reason under "Needs
attention: platforms" (step summary and HTML report alike), even when every
scenario it resolved was a skip.

### Timeouts on the Strix lanes

Every Strix Halo lane raises two budgets rather than letting a slow host read
as a product failure: `E2E_SERVE_TIMEOUT_SECS` for serve readiness, and
`E2E_TUI_TIMEOUT_SECS` for the PTY-driven dashboard waits. On the pool-hosted
lanes this covers a busy or cold-starting pool host; `e2e-wsl` additionally
runs through WSL2's own virtualization overhead, which can make a wait that's
comfortable on native hardware run long. Both budgets only lengthen how long
a wait may take; a genuine hang still fails, just later.

**Required-check history.** These job names — and `E2E consolidated report
(self-hosted)` — used to be in `main`'s required-status-check list, where a
required check that *never reports* (because its self-hosted runner is
offline) is treated as missing and still blocks the merge, `continue-on-error`
notwithstanding. That branch-protection change has since landed (confirmed
2026-09-11): none of the self-hosted lane names, nor the self-hosted
consolidated report, are in the required list anymore (`ci.yml`'s own mock
`E2E tests` / `E2E consolidated report` are the required checks — similarly
prefixed but distinct from the self-hosted names above, so no name string
actually collides). An offline or unclaimed self-hosted runner can no longer
block a merge.

**Hosted Ubuntu images.** `build-and-test`, `test`, `e2e` and `remote-ssh`
each run on both `ubuntu-24.04` and `ubuntu-26.04`. The 24.04 legs keep the
check names these jobs always had, and three of those are required
(`build-and-test`, `Test (affected crates)`, `E2E tests`);
`remote control channel (containerised)` is not required on either image. The
26.04 legs report with an `(ubuntu-26.04)` suffix, and none of those names is a
required check yet (confirmed 2026-11-02), so a failure that occurs only on
26.04 shows red but does not block a merge. `E2E consolidated report` follows
the 24.04 `E2E tests` job only, so a failure on 26.04 alone leaves it green.
Making 26.04 blocking takes an admin adding `build-and-test (ubuntu-26.04)`,
`Test (affected crates) (ubuntu-26.04)` and `E2E tests (ubuntu-26.04)` to the
required list.

## Fork safety

Self-hosted runners are not used for untrusted fork pull requests: GitHub
does not dispatch self-hosted-runner jobs from an external fork's
`pull_request` event without approval (see the repository setting below). The hardware jobs only run
against branches and PRs within the repository (and on `workflow_dispatch`,
which requires write access to trigger), unless a maintainer approves a fork
run (see below). The approval setting is the safeguard: a job's own `if:`, such as
the fork check on `install-to-first-token.yml`'s measure jobs, comes from the
pull request's copy of the workflow, which a fork can change. A same-repo PR's token can be granted write scopes, and only the
GitHub-hosted queue lane `e2e-gpu-queue` holds one (`actions: write`, to dispatch
the queue run) in `e2e-selfhosted.yml`; the self-hosted jobs, which run PR code,
hold read scopes only. Whether GitHub requires approval for every fork run or only a first-time
contributor's is a repository setting, not something these workflows control.

That holds for every self-hosted runner here, and so does its limit: approval
does not change what an approved fork job may do, and labels do not restrict
which jobs reach a runner, so a job naming a runner's labels can run there.
Only the shared-queue publishing runner is built around that, by holding no
queue credential; see
[nightly-on-the-queue.md](nightly-on-the-queue.md#why-it-works-this-way).

## Notes

- The hardware jobs build and run **release** binaries: they assert
  functional behavior (device detection, engine launch, policy enforcement),
  not performance, so this is not a performance benchmark. Release-fidelity,
  `manylinux2014` (glibc 2.17) packaging validation is handled separately by
  the nightly/release pipeline.
- Each workflow's `e2e-report` job collects whatever ran in that workflow —
  including partial results from a cancelled or failed job — and renders one
  HTML report plus a step summary. `download-artifact@v8` flattens a
  single-match download straight into the artifacts directory (it uses the root
  path when exactly one artifact matches, regardless of the pattern), so after
  the split each report job usually has one artifact; `xtask e2e-report`'s
  discovery handles both the flattened and per-subdirectory layouts, labeling a
  root-level report from its `platform.json` slug.
