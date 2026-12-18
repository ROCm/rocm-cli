<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Nightly E2E on the shared GPU queue

The nightly GPU lanes can run on a shared queue of GPU workers: one lane per
GPU model in the queue's fleet. The run itself happens next to the queue, which
submits the lanes, waits for them and collects their results. The queue's lanes
cover the Linux GPU nightly: each lane runs the full suite on both the
`release` and the `nightly` channel, as the GPU jobs of
[`nightly.yml`](../.github/workflows/nightly.yml) do. Their results are trusted
the way those jobs' results are: the queue runs on the same infrastructure and
under the same access as the self-hosted runners, and neither signs what it
reports.

**The remaining gap is Strix Halo.** The queue has no Strix lane and runs Linux
pods. The Strix Halo nightlies (Ubuntu, Windows and WSL) stay on
the shared Strix pool; nothing here replaces them.

This page is the **contract** between this repository and the queue side: what
a lane must do to be reported, what the workflows here ask of the queue side,
and how to read the report. The queue side (how runs are started and executed,
the `queue-publish` command, the runner's allow-list) is maintained privately
with the queue, so nothing here can check what the page says of it. Whatever the
page says that side does, accepts, writes, refuses or keeps is its contract, not
a fact this repository holds, wherever it appears; a section that is wholly about
it opens with a line saying so. What this repository holds (schedules, limits,
names, timeouts) is stated by the file that owns it, listed under "Where the
facts live".

## Starting a run

[`queue-run.yml`](../.github/workflows/queue-run.yml) asks the queue side for a
run of one branch of this repository; the branch must exist, or the job fails at
once. The queue side refuses a second run while another one that is not a pull
request's is unfinished. A pull request's run is another kind of run and does
not hold the nightly back.

## Pull requests

A pull request from this repository runs its Instinct GPU check on the queue.
The gate job `e2e-gpu-queue` in
[`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml) holds no queue
credential and follows the run in short steps, each a dispatch of
[`queue-pr-step.yml`](../.github/workflows/queue-pr-step.yml) on `main`. The
queue side has to provide, for the publish command those workflows call:

- `--start <branch> --kind pr --detach` starts a pull request's run, with
  `--pr <number>` when there is a number. A pull request's run is a preset: one
  lane claimed by GPU family (any Instinct worker may take it, and the run
  records which model did), the `release` channel alone and no `@nightly`
  scenarios. The queue side has no nightly window, so a pull request's run goes
  at any hour. Once the new run's lanes are queued, it cancels that pull
  request's older runs of another commit.
- `--status <id>` and `--finish <id>` ask how the run is going and finish and
  publish it. `nightly-queue.yml` takes `--request <id>` to publish a given run.
  [`queue-pr-run.yml`](../.github/workflows/queue-pr-run.yml) takes
  `--start <branch> --kind pr` and waits for the whole run; it stays for a
  branch whose own gate still dispatches it.
- The runner's allow-list permits `queue-pr-step.yml`, as it is on `main`.

The gate and the queue side agree on the following. The queue side is not in
this repository, so the gate's tests pin the gate's half only (the
`queue_gate_script_*` tests in
[workflow_contract.rs](../xtask/src/workflow_contract.rs)):

- **The steps' files.** One line each, in the step's `queue-pr-run-results`:
  `request.txt` from the start (the run's request id), `status.txt` from a
  status (`running`, `ready` or `done`), and `pending.txt` from a status or a
  finish that is to be asked again (a line starting with `unanswered:` when the
  queue side could not answer). A step that ends `4` means "ask again later" and
  ends its job green; every other status stands.
- **A refusal.** A run the queue did not take leaves `refused.txt` in the start
  step's files, whose first line is the reason. A reason that begins `busy:`
  (the cap on pull request runs that have not finished, HTTP 409) is asked
  again after a pause; any other reason fails the gate and the gate shows it.
  The queue side also refuses when it has no healthy Instinct worker. A refusal
  is capacity, not a failing test, and is never a silent green.
- **The report.** The lane's directory is named for the model that took it, so
  its release-channel report is `<model>/release/results/report.json` in the
  finish step's files. The gate takes the one directory that has a release
  report; none, or more than one, fails it.
- **The hardware.** The queue side leaves `queue-hardware.json` beside the
  lane's `release` directory (`<model>/queue-hardware.json`): the GPU `model`, a
  `worker` id (up to 8 hex digits of a hash of the worker's name, which is not
  published), and `driver_version` and `rocm_version` from the worker's labels
  where it has them. The gate reads it as the gate job in
  [e2e-selfhosted.yml](../.github/workflows/e2e-selfhosted.yml) says, and the
  consolidated report as `parse_queue_hardware` in
  [sidecars.rs](../crates/e2e-report/src/consolidated/sidecars.rs) says.

The queue run tests the branch as it is when the run starts, not the pull
request's merge with its base.

**Going back.** The queue side goes live before the gate that uses it does.
To go back, revert the gate's change first; then, once no `queue-pr-step.yml`
run is queued or going, the queue side may go back too. A run the steps started
and nobody finished (its gate failed or was cancelled) can be finished and
published by dispatching
[`nightly-queue.yml`](../.github/workflows/nightly-queue.yml) by hand with its
request id, which the gate's summary gives as `Run:`.

## Publishing a finished run

`nightly-queue.yml` publishes a run that has already finished, by its request
id. It never starts a run, and it fails rather than reporting green when the
run has not finished, never existed, failed, was cancelled or discovered no
lanes. If a run's lanes are done, the queue side finishes it first. The queue
keeps a lane's files for about a day, so a run not finished by then loses them,
and keeps a finished run's results for two weeks.

## What a run executes

*This section is the queue side's contract. The files it links are this
repository's, and own what they state.*

Every run is asked for by a workflow here or by an operator on the queue side.
A run takes the inputs below. What each does, its default, and that any can be
overridden for one run is the queue side's:

- the branch of this repository to test. The run resolves it to a commit once,
  as it starts, and every lane checks out that commit, so all lanes test the
  same code however long each waits for a GPU. Only a branch can be named,
  never a commit id. A lane that cannot check the commit out fails, with the
  reason in its `lane.log`.
- the lane image, the container every lane runs. It must meet the product's
  minimum supported Linux release, which the GPU preflight checks inside the
  container: [ci-hardware-testing.md](ci-hardware-testing.md#self-hosted-runner-baseline)
  says what the floor is and where it is checked.
- the lane command, a single line run by `bash` under `set -euo pipefail` in
  that image, from the root of the checkout, with the commit in
  `ROCM_CLI_COMMIT`. The default is
  [`scripts/run-e2e-lane.sh`](../scripts/run-e2e-lane.sh), so what a lane runs
  is changed here, by a pull request, like any other test.
- the blocking lanes, which lanes can fail the run; left empty, every lane can.
- the excluded lanes, GPU models to leave out of this run.
- the wait, how long a lane may wait to be started before it is cancelled and
  reported as **incomplete** (no capacity). The queue side caps it, and a run
  given more does not start.
- the run time, how long a started lane may run, counted from its start, before
  it is cancelled and reported as **incomplete**. The queue side caps it too,
  and a run given more does not start.

The lane set is discovered, not listed: one lane per GPU model available in the
queue's fleet, minus any excluded. New hardware appears without any edit, and
hardware that is away does not produce a red lane, though a blocking lane that
was not discovered is reported as a warning, since that run did not test it. A
run that discovers no lanes fails. A discovered lane that is not blocking is
advisory: reported, but unable to fail the run. Promoting it is a deliberate
edit once it has run clean.

Every lane runs the same image and command; there is no per-lane variant.

## Output

*This section is the queue side's contract. The files it links are this
repository's, and own what they state.*

**A lane must write everything it wants reported directly into `/out`.** The
default command writes each channel's suite results to `/out/<channel>/results`,
and the nightly report reads `report.json`, `platform.json` and `commands.jsonl`
from there ([e2e_queue_import.rs](../xtask/src/e2e_queue_import.rs)), so a
replacement lane command has to keep writing them there.

- Each lane's `/out` lands in the workflow's artifact, one directory per lane,
  next to that lane's `lane.log` (the command's combined output).
- Files keep their paths under `/out`. `lane.log` is written by the harness; a
  lane must not use that name. Names ending in `.quarantine`, hidden files and
  anything under a hidden directory are never published.
- Anything a lane leaves elsewhere is not published. The queue records more than
  the suite asked for, including details of the machine that ran it, and the
  published results are public.
- Collected files are also scanned, and a file containing an identifier the
  queue side treats as infrastructure (any UUID, a private overlay-network
  address, a few internal names), in its content or its path, is withheld
  whole; the report's `scanned … withheld …` line says how many. The scan is a
  backstop, not the control: only writing to `/out`, and nothing identifying, is.

Widening what is collected is not the fix for a missing file; writing the file
to `/out` is. A lane passes when its command exits zero; capturing the
command's output into `lane.log` does not affect that status.

### Reading the matrix

The queue side draws the report, one row per lane and a summary. A lane is not simply pass or fail, and the distinction matters when deciding
whether to chase something:

| Outcome | Meaning | Fails the run? |
|---|---|---|
| **passed** | the command exited zero | no |
| **failed** | the lane's command or its container failed; lanes are not retried, so one failure is final. `lane.log` shows a test failure; a lane whose container never started, for example because its image could not be pulled, has no `lane.log` | yes |
| **incomplete** | no result: cancelled at the run's deadline, or no worker in the fleet could take it | yes |
| **missing** | discovered but never submitted | yes |
| **advisory** | any outcome but passed, on a lane that is not blocking | no |

The matrix is drawn before the lanes' files are collected, so a lane that
passed but whose files did not all come back, or that came back with nothing
from `/out`, is still counted as passed in it. A `no result` line after the
matrix names each such lane, and that line is what counts: a blocking lane
without a result fails the run. **incomplete** and **missing** point at queue
capacity or infrastructure rather than at a regression.

## The support matrix and the wiki

`nightly.yml`'s `e2e-report-nightly` job imports the queue's lanes into the
consolidated support matrix, the wiki page and the release-readiness verdict;
the files under "Where the facts live" say how. The run's job log is the only
place the queue says what it ran: its header (the tested branch at a commit, the
`blocking:` and `lanes:` lines) and the lane matrix after them. The import reads them, so a change to their format breaks it.

## Where the facts live

- [`queue-run.yml`](../.github/workflows/queue-run.yml) and
  [`nightly-queue.yml`](../.github/workflows/nightly-queue.yml): the nightly run
  (schedule and how it sits against the nightly's report job, why it must not be
  a required check, concurrency, the queue side's caps on a lane's wait and run
  time, timeout) and publishing a finished run.
- [`queue-pr-step.yml`](../.github/workflows/queue-pr-step.yml) and
  [`queue-pr-run.yml`](../.github/workflows/queue-pr-run.yml): a pull request's
  steps and its whole-run form, with their time limits.
- [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml): the gate job
  `e2e-gpu-queue`: triggers, concurrency, timeout, what it publishes.
- [`instinct-gate.sh`](../.github/scripts/instinct-gate.sh): when a pull
  request's Instinct GPU check passes.
- [`nightly.yml`](../.github/workflows/nightly.yml),
  [e2e_queue_import.rs](../xtask/src/e2e_queue_import.rs) and
  [release_readiness.rs](../xtask/src/release_readiness.rs): fetching the
  queue's lanes, importing them, and how they count towards the verdict.
- [`run-e2e-lane.sh`](../scripts/run-e2e-lane.sh) and the
  [E2E README](../tests/e2e-cucumber/README.md): the default lane command and
  the nightly lanes.
- [workflow_contract.rs](../xtask/src/workflow_contract.rs): the contract tests.
  The figures the job timeouts rest on (a lane's wait and run caps and the
  publish command's bounds) are the queue side's: the `QUEUE_PR_*` and
  `QUEUE_NIGHTLY_*` limits, `STEP_START_SECS`, `STEP_OVERHEAD_SECS`,
  `STEP_FINISH_CALL_SECS` and the bounds `publish_bound_secs` sums are copies of
  them, and a change to one on the queue side needs the same edit there. The
  gate's own figures are `STEP_BUSY_WAIT_SECS`, which
  `the_queue_job_timeouts_cover_the_publish_commands_bound` pins to
  [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml), and
  `STEP_INTERVAL_SECS`, which matches that file's status loop without a test
  pinning it. The other `QUEUE_*` constants describe this repository's own
  workflows and files.

## What the workflow requires

- Self-hosted Linux runners registered with the `queue-report` label alone,
  without GitHub's default `self-hosted`, OS and architecture labels, so only a
  job naming `queue-report` lands on them, each providing the queue side's
  publish command and read access to the queue side's results.
- At least one runner more than the jobs that hold one for a whole run at once
  (a full run's job and a `queue-pr-run.yml` job), or every pull request step
  waits until one ends. A job beyond the runners waits in GitHub's queue,
  outside the queue side's limits.
- A registered runner name and host name that do not identify internal
  infrastructure, since GitHub prints both into every job log.
- The runner is set up to run only the allow-listed queue workflows as they are
  on `main`, by a check on the runner that runs before any step. That check
  lives outside this repository, so nothing here can verify it; the runner is
  still treated as untrusted, as below.

The queue workflows require **no secret** and no permission, and contract tests
in [workflow_contract.rs](../xtask/src/workflow_contract.rs) keep it that way.

## Why it works this way

**The run happens next to the queue, not in a GitHub job.** Submitting work to
the queue needs a credential, and a GitHub job is the wrong place to hold one.
The runner is a persistent self-hosted machine on a public repository, and
runner labels are not an access control: any job that names the label can run
on it, including one from a branch or, after approval, a fork, and could read
or tamper with whatever the runner holds. Approval gates on environments only
govern jobs that name the environment, and restricting a runner to one workflow
or making it ephemeral needs organisation-level configuration. So the queue
credential stays with the queue side, and the runner has no credential for the
queue or the cluster, and no sudo.

**The report is trusted as the self-hosted runners' results are.** A job on the
runner can read every retained run's results, including runs started by hand
that were never published. That is the trust the self-hosted runners already
carry (their results are not signed either), and such a job still cannot reach
the queue or its credential.

**A run is asked for, not submitted, from here.** The runner asks the queue
side for a run of a branch, and the queue side starts it with its own
credential, believing the request because of where it comes from (the
allow-list above). The branch's lane command then runs in lane pods that have
no queue or cluster credential and mount neither the results volume nor the
runner's files, so the command can publish only what it writes to `/out`,
through the scan. What else a pod can reach is set by the queue's own
isolation, which this repository cannot verify.

**Results move by a shared volume, and a missing run is never green.** The
queue side writes each finished run's publishable files and the runner reads
them read-only, so no credential passes between the two. Publishing by origin
(only `/out`) is the main control on what reaches public results, with the scan
behind it. An unfinished run fails the job, and a job only ever publishes the
run it started or was given, so a nightly that stops running cannot keep
reporting an old pass.
