<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Nightly E2E on the shared GPU queue

The nightly GPU lanes can run on a shared queue of GPU workers: one lane per
GPU model in the queue's fleet. The run itself happens next to the queue, which
submits the lanes, waits for them and collects their results.
[`queue-run.yml`](../.github/workflows/queue-run.yml) starts a run of one
branch, waits for it and publishes it here: its lane matrix in the job log and
summary, the lanes' files as the `queue-run-results` artifact, and a pass or
fail. [`nightly-queue.yml`](../.github/workflows/nightly-queue.yml) publishes
a run that has already finished.

The queue's lanes cover the Linux GPU nightly: one lane per GPU model, each
running the full suite on both the `release` and the `nightly` channel, as the
GPU jobs of [`nightly.yml`](../.github/workflows/nightly.yml) do. Their results
are trusted the way those jobs' results are: the queue runs on the same
infrastructure and under the same access as the self-hosted runners, and
neither signs what it reports.

The lane set is whatever GPU models the queue has. The 11-13 run
([43351651832](https://github.com/ROCm/rocm-cli/actions/runs/43351651832)) discovered `mi300x`, `mi325x`, `mi350p`, `mi350x`,
`mi355x`, `r9700s` and `w7900-dual`; `w7900-dual` (W7900) is advisory, and it is
the only scheduled coverage of that hardware, since `e2e-selfhosted.yml` no
longer has a W7900 lane.

**The remaining gap is Strix Halo.** The queue has no Strix lane and runs Linux
pods, so the Strix Halo nightlies (Ubuntu, Windows and WSL) stay on the shared Strix pool,
in `nightly.yml` and [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml);
nothing here replaces them. Which checks are required before merging is a repository
setting, outside this page.

This page is the **contract** between this repository and the queue side: what
a lane must do to be reported, and how to read the report. The queue side —
how runs are started and executed, and the `queue-publish` command the
workflows call — is maintained privately with the queue, not in this
repository.

## Starting a run

Dispatch `queue-run.yml` with the branch to test (`main` by default); it also
runs every night at 02:17 UTC on `main`. The job asks the queue side for a run
of that branch, named for the job's run id and attempt, so re-running the job
starts a new run. Each lane may wait up to 4 h 10 min (15000 s, the run's wait limit below)
to be started, then run for up to 3 h (10800 s, its run limit below), however
long it waited. The job waits until every lane has finished or been
cancelled, then publishes the run as below. The job log starts with the run's inputs
(below). Only one run goes at a time: a second
dispatch waits for the first, and the queue side refuses one while another,
however started, is unfinished (a pull request's run, below, is not one of them: it is another kind
of run, with a limit of its own, and it does not hold the nightly back). GitHub keeps at most one job waiting, so a
third dispatch, or the nightly schedule, replaces a dispatch still waiting
and that one never runs. The branch must exist in this repository;
otherwise the job fails at once.

## Pull requests

A pull request from this repository also runs its Instinct GPU check on the queue,
on whichever Instinct GPU takes the lane (an MI325X, MI300X, MI350X, ...: the
queue claims by GPU family, not by model); it is the pull request's only Instinct
GPU check, since the self-hosted MI300X runners are retired. The same gate runs
for a push to `main` or to a `release/**` branch and for a manual dispatch from a
branch (`platform` `all` or `instinct-queue`), which would otherwise have no
Instinct lane; the queue pins those runs to the MI325X.
The gate job `e2e-gpu-queue` in
[`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml) runs on a
GitHub-hosted runner, holds no queue credential and needs only `actions: write`.
It follows the run in short steps, each a dispatch of
[`queue-pr-step.yml`](../.github/workflows/queue-pr-step.yml) on `main`, and
does the waiting itself:

- **start**, once (again only after a `busy:` refusal, see "A refusal" below),
  with the pull request's branch and, on a pull request, its number. The step leaves `request.txt`, the run's request id, or `refused.txt`
  when the queue did not take the run;
- **status**, every 5 minutes, with the request id. The step leaves
  `status.txt` (`running`, `ready` or `done`), or `pending.txt` when the queue
  side could not answer;
- **finish**, as soon as the status is `ready` or `done`, then every 2 minutes.
  The step leaves `pending.txt` while the queue side finishes the run, then the
  run's publication, and its job ends with the run's verdict.

Each step holds the queue's runner only for its call, so the runners do not
limit how many pull request runs go at once; the queue side does. The gate
publishes the release-channel report of the queue lane as `e2e-gpu-report`.
The consolidated report names that cell for the GPU the queue recorded as having
taken the lane (see *The hardware* below); without a record it falls back to
MI300X, since an MI325X lane probes as `mi300x`. Every step uploads what it left as the artifact
`queue-pr-run-results` from `queue-pr-step.yml`, and the finish step's is the
run's files, as `queue-run-results` is `queue-run.yml`'s.
[`queue-pr-run.yml`](../.github/workflows/queue-pr-run.yml), which waits for
the whole run on the queue's runner and uploads
`queue-pr-run-results` from `queue-pr-run.yml`, stays for a branch cut before
the gate moved to the steps (a `release/**` branch), whose own copy of the gate
still dispatches it.

A pull request's run is a preset of the queue side: one lane claimed by GPU
family (any Instinct worker may take it, and the run records which model did),
the
`release` channel alone and no `@nightly` scenarios, a lane that waits at most 100
minutes to be started and runs at most 75, and a limited number of such runs
at once (the queue side sets the limit). The queue side has no nightly window
(see *Merge order* below), so a pull request's run goes at any hour, the
nightly's included: the nightly's MI325X lane takes one GPU, and a pull
request's runs have a limit of their own on the queue side. The queue side does not
take a run when too many are going, or when it has no healthy Instinct worker: the
gate job then fails with the reason the queue gave (for too many going, after
waiting for a slot), which is capacity, not a failing test (the consolidated report's Instinct GPU check,
[`instinct-gate.sh`](../.github/scripts/instinct-gate.sh), counts a run the queue
refused as a lane that ran and failed). No refusal is a skip: a lane the queue
did not take is never a silent green (the one skip after a `busy:` refusal is a
push or a dispatch whose branch moved on while the gate waited, which is left to
the newer commit's run where there is one, as below). A superseded push to a pull request cancels the gate job, and
with it the step that job had going. The run it started is not cancelled from
here: the next push's start step carries the pull request's number, and once
the new run's lanes are on the queue the queue side cancels that pull request's
older runs of another commit. A gate cancelled with no new start after it (a
closed pull request, a cancel by hand, or a new push whose gate does not run,
such as one that changes nothing the lane tests) leaves its run's lanes to
their own budgets. The queue run tests the branch as it is when the run starts, not
the pull request's merge with its base: a fix that reached the base after the
branch was cut is in a run only once the branch has been brought up to date and
pushed, and re-running the gate job tests the same branch again. When a run
leaves no single release report and the branch is behind its base, the gate says
so; its wording is in [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml).
For a push or a dispatch the gate first
reads the branch's tip and, when a newer commit has moved it since the run was
started, skips with a note and dispatches nothing (a start sent again after a
`busy:` refusal checks the tip once more first, and a skip then leaves no run
taken): the queue would test that newer commit (which has a run of its own where this is a push; a dispatch from a branch
without one ends skipped). A tip it cannot read fails the job instead. A push's
run carries no pull request number, so nothing supersedes it: the gate job runs
one at a time per pushed branch (a job concurrency group that keeps every
waiting gate, `queue: max`), so pushes to `main` hold one place under the
queue's pull request cap, not one each, while each gate follows its run to the
end; a push gate that fails or is cancelled leaves its run to its budgets
beside the next one. A newer push's gate waits for the older
one's, then starts and skips if the branch has moved on since. A dispatch's gate
is not grouped.
A pull request from a fork gets no queue run, since
its token cannot dispatch, and neither does one from Dependabot, whose token is
read-only whatever the workflow asks for (its gate is skipped) and the queue only checks out branches of this
repository; neither has any other Instinct lane. `e2e-selfhosted.yml` is the only workflow that may name
`queue-pr-step.yml`, and on `main` no workflow dispatches `queue-pr-run.yml`; the
runner is set up to run them only as they are on `main`, never the pull
request's own copy of any workflow.

**Merge order.** The queue side (the runner's allow-list and the pull request
run kind) goes live before the gate does anything. The gate is switched by the
repository variable `QUEUE_PR_GATE`: until it is `true` the gate ends green with
a note in its summary, as a skip, not a pass of the Instinct GPU check, so on a pull
request that check stays red while no other lane covers an Instinct GPU. Set it once the queue
side is deployed.

The gate taking a pull request's run at night has the same order and no switch:
it needs the queue side to have dropped its nightly window, which the queue side
did before the gate stopped reading a nightly refusal as a skip. A queue side that still refused a
pull request's run at night would fail the gate with that reason, and the Instinct GPU
check with it. Neither the gate nor the consolidated report it feeds is a
required check.

The steps need more of the queue side than `queue-pr-run.yml` did: the runner
must allow `queue-pr-step.yml`, and its publish command must take `--detach`,
`--status` and `--finish`, and `--pr` with `--detach`. The switch cannot tell
which queue side is live, so
that queue side goes live before the gate's change to the steps reaches `main`;
without it every pull request's start step is refused on the runner and its
gate fails with "left no request id". To go back, revert the gate's change
first; then, once no `queue-pr-step.yml` run is queued or going, the queue side
may go back too. A run the steps started and nobody finished (its gate failed or
was cancelled) can be finished and published by dispatching `nightly-queue.yml`
by hand with its request id, which the gate's summary gives as `Run:`.

The gate and the queue side agree on what follows, and the queue side is not in
this repository, so the gate's tests pin the gate's half only (the
`queue_gate_script_*` tests in
[workflow_contract.rs](../xtask/src/workflow_contract.rs), whose fixtures use
the constants the script is checked against):

- **The steps' files.** One line each, in the step's `queue-pr-run-results`:
  `request.txt` from the start, `status.txt` from a status, and `pending.txt`
  from a status or a finish that is to be asked again (a line starting with
  `unanswered:` when the queue side could not answer). A step job that ends
  `4` ("ask again later") ends green; every other status stands, so a status
  or finish step that failed and left none of these is the queue side's final
  answer, which the gate takes after asking once more. A start is not asked
  twice, since a second start would be a second run: a start whose dispatch
  failed is sent again only once it has not appeared in 3 min. A start that
  was refused is the one exception, since no run was taken: see "A refusal".
- **A refusal.** A run the queue did not take leaves `refused.txt` in the start
  step's `queue-pr-run-results`, whose first line is the reason. Any reason
  fails the gate, and the gate shows it, except one that begins `busy:` (the
  cap on pull request runs that have not finished, HTTP 409): that start is
  sent again after a pause, for a bounded wait that
  [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml) sets, so the
  gate fails with that reason once the queue has stayed busy that long.
- **The report.** The pull request's lane is claimed by GPU family, not by one
  model, so its directory is named for the model that took it: the lane's
  release-channel report is `<model>/release/results/report.json` (for example
  `mi325x/release/results/report.json`) in the finish step's
  `queue-pr-run-results`, and its whole `results` directory is the job's report.
  The gate takes the one directory that has a release report, and says in the job
  summary which model it was. A run with none, or with more than one, fails the
  gate, and so does one whose single release report sits in a directory that is
  not a plain model name (lowercase letters, digits and inner hyphens, 20 at
  most): nothing is copied then, and the summary names no model.
- **The hardware.** The queue side also leaves `queue-hardware.json` beside the
  lane's `release` directory (`<model>/queue-hardware.json`): the GPU `model`, a
  `worker` id (up to 8 hex digits of a hash of the worker's name, which is not
  published), and `driver_version` and `rocm_version` from the worker's labels
  where it has them. The gate puts the model, the lane's gfx target (from the
  report's `platform.json`) and these at the top of the job summary, as
  `## E2E on <model> (<gfx target>)` and a line under it, also for a run that left
  no report, and copies the record beside the report it uploads. The consolidated
  report then names the lane for that GPU (`MI350X (queue)`, not the artifact's
  `MI300X`, and whatever the platform the lane probed was named) and adds the
  worker's id and host versions under it. Only the queue lane's gate strips a
  forged record: one of that name in the lane's own results, which the pull
  request's code writes, is removed before the report is uploaded, and the queue's
  is copied only where it sits in the directory of the model it names (the
  gate says `queue-hardware.json not taken` in its log otherwise, and the summary
  does not print its text). The
  consolidated report itself reads a `queue-hardware.json` beside any lane's
  report, and another lane's results are written by the pull request's code too,
  so a pull request could relabel that lane's row there. The label sets the row's
  platform and OS, so it also moves the row in the summary matrix and its column
  in the Command Coverage table. No pass/fail gate reads it, except that release
  readiness reads the `(queue, advisory)` marker of the platform cell, which a
  record replaces: a forged record on an advisory lane drops the marker and
  counts that lane's failures as blocking (fail-safe). A value that is
  not a plain model name, id or version is not printed (the gate shows `unknown`).
  The job is named `E2E tests (Instinct, queue)`, not for one model, since any
  Instinct GPU may take the lane. It was `E2E tests (MI325X, queue)`; that name was
  never a required status check of `main` (branch protection requires
  `E2E tests` and `E2E consolidated report`, other jobs), so the rename blocks no
  merge. The model and gfx target are in the summary and the consolidated report,
  and `instinct-gate.sh` says them in its message.
  The gate passes a pull request on a green report from any Instinct GPU. The model
  is the queue's word (the name of the lane's directory in its results) and has to
  be an Instinct model the gate knows (`instinct_target` in `instinct-gate.sh`:
  mi100, mi210, mi250, mi250x, mi300a, mi300x, mi325x, mi350p, mi350x, mi355x). The
  gfx target is the lane's own report's (`platform.json`, which the pull request's
  code writes), so it is only a cross-check: it has to be the target that model has
  (gfx908, gfx90a, gfx942 or gfx950), and a report that names another, or none,
  fails. A new Instinct model is added to that table by hand.

`queue-pr-step.yml` has no concurrency group: GitHub would cancel a step
still pending when another one of the group was dispatched, and the gate would
lose it.

## Publishing a finished run

Dispatch `nightly-queue.yml` with a run's `request_id` — the id its
`queue-run.yml` job printed — to publish that run again, for instance when that
job was cancelled while the run went on. Such a run was never finished, so if
its lanes are done the queue side finishes it first. Do that within a day of
its lanes finishing: the queue keeps a lane's files for about a day, and a run
not finished by then loses them. It never starts a run,
and there is no default: a run that did not happen cannot be published in its
place. It
fails, rather than reporting green, when:

- the named run has not finished, or never existed
- the run failed, could not start, was cancelled before it finished, or
  discovered no lanes at all

A finished run's results are kept for two weeks: each new run removes older
ones, so a finished run's `request_id` can be published again until then. An
uploaded artifact follows this repository's own artifact retention.

## What a run executes

Every run is asked for: by `queue-run.yml`, or by an operator on the queue
side. A run has six inputs; the queue side sets their defaults, and any of them
can be overridden for a single run (`queue-run.yml` sets the branch):

- the branch — the branch of this repository to test, `main` by default. The
  run resolves it to a commit once, as it starts, and every lane checks out
  that commit, so all lanes test the same code however long each waits for a
  GPU. The report's first line names the commit. Only a branch of this
  repository can be named, never a commit id. A lane that cannot check the
  commit out fails, with the reason in its `lane.log`.
- the lane image — the container every lane runs. It must meet the product's
  minimum supported Linux release as [README.md](../README.md) states it: the
  GPU preflight checks the image's glibc and libstdc++ inside the container,
  where the engine runs, and fails the lane on an older image or on one that
  lacks a tool the check runs (see
  [`host-baseline.sh`](../.github/scripts/host-baseline.sh)'s own "Needs on
  the host" comment for the list, and
  [ci-hardware-testing.md](ci-hardware-testing.md#self-hosted-runner-baseline)
  for the floor itself)
- the lane command — a single line run by `bash` under `set -euo pipefail` in
  that image, from the root of the checkout, with the commit in
  `ROCM_CLI_COMMIT`. The default is
  [`scripts/run-e2e-lane.sh`](../scripts/run-e2e-lane.sh), which builds
  once and runs the full suite from a cold start on each channel, so what a
  lane runs is changed here, by a pull request, like any other test
- the blocking lanes — which lanes can fail the run; left empty, every lane can
- the excluded lanes — GPU models to leave out of this run
- the wait — how long a lane may wait to be started before it is cancelled and
  reported as **incomplete** (no capacity); at most 15000
  seconds, and a run given more does not start
- the run time — how long a started lane may run, counted from its start,
  before it is cancelled and reported as **incomplete**; at most 10800
  seconds, and a run given more does not start

The lane set itself is discovered, not listed: one lane per GPU model available
in the queue's fleet, minus any excluded. New hardware appears without any
edit, and hardware that is away does not produce a red lane — though a
blocking lane that was not discovered is reported as a warning, since that run
did not test it. A run that discovers no lanes at all fails.

A discovered lane that is not blocking is advisory: reported, but unable to
fail the run. Promoting it is a deliberate edit once it has run clean.

Every lane runs the same image and command; there is no per-lane variant. The
channels are the command's, not the queue's: the default command runs the
`release` channel and then the `nightly` one (`E2E_CHANNELS`, default `release
nightly`), each with its own runtimes and its own suite run, so a lane takes
about twice as long as one channel would. That time has not been measured on a
queue lane from a cold start, so a lane that cannot finish both channels within
its run time (counted from its start, so waiting for a GPU does not use it)
is reported as **incomplete**; the run time can be raised for a run, up to its
limit (see the run's inputs above). Each channel starts with the GPU preflight, as each
channel's job in `nightly.yml` does, so a model server the previous channel's
suite left on the GPU is reclaimed first; the lane log shows it. Both always
run, so a failing channel does not hide the other, and the lane fails if either
did. The default command also declares that every lane has a GPU
(`E2E_EXPECT_GPU`, default `1`), so a channel whose suite finds no usable AMD
GPU, or runs no GPU scenario (`@requires-gpu` or `@requires-multi-gpu`), fails
instead of passing with every GPU scenario skipped; see "Lane verdict" in the
[E2E README](../tests/e2e-cucumber/README.md).

A lane starts cold, so its first steps fetch from the network: the build
packages, the rustup installer, the toolchain and the crates for the host
being built. The lane command tries each of those up to four times, and never
retries a build or a test. The pre-warm's package downloads and the suite's
model downloads are left to the tools doing them, so a model that downloads
more slowly than its scenario waits fails that scenario. The lane fetches only
the host's crates, so it refuses to start with `CARGO_BUILD_TARGET` set.

The queue is the only scheduled run of the MI300X, R9700, MI350P and W7900 lanes:
their self-hosted nightly jobs were removed from `nightly.yml`, the MI300X one
(`e2e-gpu-nightly`, with the self-hosted MI300X runners it ran on) last. The
lanes write only into the queue artifact, and the
`e2e-gpu-<channel>-report` artifacts that `nightly.yml`'s consolidated report
reads are not produced from them. The report fetches the queue's artifact
itself instead, so the support matrix, the `E2E-Support-Matrix` and
`Release-Readiness` wiki pages and the release-readiness verdict keep every
GPU the queue tests: see [The support matrix and the wiki](#the-support-matrix-and-the-wiki).

## Output

**A lane must write everything it wants reported directly into `/out`.** The
default command writes each channel's suite results to `/out/<channel>/results`.

- Each lane's `/out` lands in the workflow's artifact, `queue-run-results`
  from `queue-run.yml` or `nightly-queue-results` from `nightly-queue.yml`,
  one directory per lane, next to that lane's `lane.log` (the command's combined
  output).
- Files keep their paths under `/out`, subdirectories included. `lane.log` is
  written by the harness; a lane must not use that name. Names ending in
  `.quarantine`, hidden files and anything under a hidden directory are never
  published.
- Anything a lane leaves elsewhere is not published. The queue records more
  than the suite asked for, including details of the machine that ran it, and
  the published results are public.
- Collected files are also scanned, and a file containing an identifier the
  queue side treats as infrastructure — any UUID, a private overlay-network
  address, a few internal names — in its content or its path is withheld
  whole, a directory so named with everything in it, counted as one; the
  report's `scanned … withheld …` line says how many. The scan is a backstop, not the
  control: only writing to `/out`, and nothing identifying, is.

Widening what is collected is not the fix for a missing file; writing the file
to `/out` is.

The default command, when it exits non-zero once its arguments are accepted,
also writes `/out/lane-status.txt` (its exit status and the channels that
failed). It is not written on a pass, for a refused argument (a bad
`E2E_CHANNELS` or a set `CARGO_BUILD_TARGET`), or when a signal is sent to the script itself.

A lane passes when its command exits zero. Capturing the command's output into
`lane.log` does not affect that status.

### Reading the matrix

The report has one row per lane and a summary. A lane is not simply pass or
fail, and the distinction matters when deciding whether to chase something:

| Outcome | Meaning | Fails the run? |
|---|---|---|
| **passed** | the command exited zero | no |
| **failed** | the lane's command or its container failed; lanes are not retried, so one failure is final. `lane.log` shows a test failure; a lane whose container never started, for example because its image could not be pulled, has no `lane.log` | yes |
| **incomplete** | no result: cancelled at the run's deadline, or no worker in the fleet could take it | yes |
| **missing** | discovered but never submitted | yes |
| **advisory** | any outcome but passed, on a lane that is not blocking | no |

The matrix is drawn before the lanes' files are collected, so a lane that
passed but whose files did not all come back, or that came back with nothing
from `/out` (every lane that runs writes `lane.log` there), is still counted
as passed in it. A `no result` line after the matrix names each such lane, and
that line is what counts: a blocking lane without a result fails the run.

**incomplete** and **missing** fail the run because a blocking lane without a
result is not a pass, but they point at queue capacity or infrastructure
rather than at a regression.

## The support matrix and the wiki

`nightly.yml`'s `e2e-report-nightly` job builds the consolidated support
matrix, which `publish-e2e-wiki` publishes as the `E2E-Support-Matrix` wiki page
and `release-readiness-nightly` reads its GO/NO-GO verdict from. It also reads
the queue's lanes, from the queue's own results, so retiring a self-hosted
nightly lane that the queue covers drops no GPU from either page, and a GPU
that only the queue has (MI325X, MI350X, MI355X) is on them.

- **Which run.** The newest `queue-run-results` artifact of a run on this
  repository's `main` that finished, and started, in the last 24 hours,
  whatever the run's conclusion was: a red lane fails the run, and its artifact
  is still uploaded. The job finds the artifact by name, not through the
  workflow that makes it, because no other workflow may name that one (see
  below). The run also has to have tested `main`: a run started from `main` can
  be asked to test another branch (the `branch` input), and the job log names
  the branch it did. `queue-run.yml` starts at 02:17 UTC and the nightly
  starts at 06:00 UTC, its report job after its GPU lanes have finished, so a
  run that took under about three and a half hours is in the night's report. A
  run that is still going, that started on an earlier day or that tested
  another branch is not imported, and neither is a run published again by
  `nightly-queue.yml`. The job looks at the five newest runs of the window and
  takes the first that tested `main`, so a run of another branch does not hide
  an earlier run of `main`.
- **Which lanes, and whether each blocks.** The artifact holds the lanes'
  files and nothing else about the run, so the job reads the run's job log. Its
  lane matrix, and the `blocking:` and `lanes:` lines the queue prints above it,
  are the only place the queue says which lanes it ran or meant to run and which
  of them can fail the run (the `GATE` column). Only the tested branch and commit,
  those two header lines, the queue's "not in the fleet" warning, and each lane's
  name, phase, exit status and gate are taken from it, each checked against a
  strict pattern first. A lane whose name is not a plain lowercase word
  (letters, digits and dashes, and not ending in `-advisory`, `-release` or
  `-nightly`) is shown as `unnamed-row-1` (in the matrix), `unnamed-dir-1` (in
  the artifact) or `unnamed-header-1` (in the `blocking:` line) and so on, as a
  blocking lane with no result. Without the log nothing is imported.
- **What is imported.** For each lane and channel,
  `<lane>/<channel>/results/{report.json,platform.json,commands.jsonl}`, the
  three files the report reads, as an artifact named
  `e2e-queue-<lane>[-advisory]-<channel>-report`. The `lane.log`, the JUnit and
  HTML output and the harness diagnostics are not copied, and nothing the
  queue's scan withheld is brought back. The lane's `platform_slug` is replaced
  by `queue-<lane>-<channel>`: the slug is the report's column identity, and
  queue lanes of different models report the same one (an MI325X lane probes as
  `mi300x`, an MI350X or MI355X lane as `mi350p`). The lane command therefore
  has to keep writing those files to `/out/<channel>/results`, as
  [`scripts/run-e2e-lane.sh`](../scripts/run-e2e-lane.sh) does.
- **How it reads.** A queue row is labelled `MI325X (queue) Linux (release)`,
  so it is told apart from a lane of another model that reports the same slug, and a lane the queue
  does not block on is `MI325X (queue, advisory) Linux (release)`. The page
  opens with a `Queue lanes` table: one row per lane the queue ran or named,
  with its gate, phase, exit status and the channels that reported. A phase with
  a space in it, such as `Cancelled(no capacity)`, is read whole.
- **What counts towards the verdict.** The same as for the queue's own run,
  except for a lane the matrix leaves out (below), which the queue only warns
  about and this counts. A blocking lane's failures are in the `E2E` failure count. An advisory lane's are
  shown but left out of it. A lane that came back with no result, or whose
  channel is missing after it did not finish cleanly, is shown as `EMPTY` and
  counts for a blocking lane, because a blocking lane without a result is not
  a pass.
- **A lane the matrix leaves out.** The queue prints a `blocking:` line and a
  `lanes:` line above its lane matrix, and leaves a blocking lane that is not in
  the fleet out of the matrix (its log warns that the lane "is not in the fleet
  now"). The import counts every lane those two lines and that warning name, so such a lane is
  shown as `EMPTY` with its gate, counts as a failure when blocking, and is named
  with the reason under the `Queue lanes` table and below the
  release-readiness table. A blocking lane that is away from the fleet therefore reads `NO-GO`
  until it is back, though the queue's own run only warns. The `blocking:` line
  is trusted for a lane's gate only beside a matrix that was read, and an empty
  one is not trusted: a lane with no row then counts as blocking.
- **When there is nothing to import.** No run in the window, a run of another
  branch, an artifact or log that cannot be downloaded or an import that fails
  never fails the nightly report: the page opens with a `Queue lanes` note
  saying that no queue lanes are in it tonight and why, and the rest is built as
  before. A queue that never ran is not a pass, so the
  release-readiness verdict is `NO-GO` with the failing gate `queue lanes
  absent: <reason>`; its `E2E` row is marked "queue lanes missing" and a warning
  under the table names the reason.

What is public follows from the queue's own rules: the artifact is public and
already scanned, only three of its files are used, and the log is the public job
log.

## The jobs' time limits

A job that waits for a run on the queue side must not reach its GitHub time
limit before the publish command gives up: a job cut off by GitHub reads as
cancelled, not as a result, and publishes nothing. The publish command is kept
with the queue side, so its bounds are written here and held to the workflows
by `the_queue_job_timeouts_cover_the_publish_commands_bound` in
[workflow_contract.rs](../xtask/src/workflow_contract.rs). It follows a started
run, and asks to start one, for at most:

- the start, asked again for as long as the queue side is busy finishing another
  job's run: 3600 s of retries, a pause of 30 s and one last start call of 600 s
  (4230 s)
- the wait for the run, where its lanes wait at most `W` to be started and run
  at most `R`: `W` + `R` + 120 s for a cancelled lane to stop + 600 s for a
  passed lane's files + one poll (60 s) + one finish (1800 s)
- one more poll (60 s), one status call (60 s) and a last finish (1800 s)

For `queue-run.yml`, with `W` 15000 s and `R` 10800 s, the wait is 28380 s and
the whole is 34530 s, 576 min. Its `timeout-minutes` is 596: that, and 20 min
for the runner's own delays and the upload of the lanes' files, which the same
limit covers.

For `queue-pr-run.yml`, with `W` 6000 s and `R` 4500 s (a pull request's lanes,
as in "Pull requests" above), the wait is 13080 s and the whole is 19230 s, 321 min. Its
`timeout-minutes` is 341, by the same 20 min.

The gate job `e2e-gpu-queue` follows a pull request's run by its steps
(`queue-pr-step.yml`), on a GitHub-hosted runner, which ends a job after 360
min. Its `timeout-minutes` has to hold the longest such wait for the queue
side's preset: the gate's own wait for a slot when the queue refuses a start as
`busy:`, the start step, the run, the looks and finish steps. The comment above
that job in [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml) gives
the figures, and a test in `xtask` checks the margin they leave: it has to cover
a look queued behind another job's start, which can wait up to 1830 s. The
margin covers one such look, not every give-up the gate allows: a run whose
looks keep failing can reach the job's timeout before the gate's own error. A
preset whose sum does not fit 360 min needs a gate that does not hold a job for
the whole run. A step's own job, `queue-pr-step.yml`, has 40 min: a start's
1830 s and the upload.

## What the workflow requires

- self-hosted Linux runners registered with the `queue-report` label alone,
  without GitHub's default `self-hosted`, OS and architecture labels, so only a
  job naming `queue-report` lands on them, each providing
  the queue side's publish command and read access to the queue side's results.
  A full run's job (`queue-run.yml`) and a `queue-pr-run.yml` job hold a runner
  for as long as their run lasts; a pull request's step holds one for its call,
  up to 1830 s for a start queued behind other calls. So there is at least one
  runner more than the jobs that hold one for a whole run at once, or every
  step waits until one ends. A job beyond the runners
  waits in GitHub's queue, outside the queue side's limits; the gate gives up on
  a step that has waited 40 min for a runner, and on one that has not appeared
  3 min after its dispatch, saying so
- a registered runner name and host name that do not identify internal
  infrastructure, since GitHub prints both into every job log

The queue workflows require **no secret** and no permission, and contract tests in
[workflow_contract.rs](../xtask/src/workflow_contract.rs)
(`queue_nightly_publisher_holds_no_credential`, `queue_run_holds_no_credential`,
`queue_pr_run_holds_no_credential`, `queue_pr_step_holds_no_credential`)
keep it that way.

That test reads the workflow files on `main`. A workflow on another branch of
this repository can still name the runner's label, which is one reason the
runner holds no credential, below. On `main`, the tests also refuse any
other workflow that names the `queue-report` label or these workflows, so none
sends a job to the runner or waits on them by mistake. The runner is set up to
run only the allow-listed queue workflows as they are on `main`, by a check on the runner
that runs before any step. That check lives outside this repository, so
nothing here can verify it; the runner is still treated as untrusted, as above
and below. Whether this
workflow's check is required before merging is a repository setting the test
cannot see. It must not be: a manual-only workflow never reports on a pull
request, so requiring it would block every merge.

## Why it works this way

**The run happens next to the queue, not in a GitHub job.** Submitting work to
the queue needs a credential, and a GitHub job is the wrong place to hold one
here. The runner is a persistent self-hosted machine on a public repository,
and runner labels are not an access control: any job that names the label can
run on it, including one from a branch or, after approval, a fork. Such a job
could read whatever the runner holds, or tamper with it to capture what the
next job receives. Approval gates on environments only govern jobs that name
the environment, not jobs that run next to one. Restricting a runner to a single
workflow, or making it ephemeral, needs organisation-level configuration or a
token-minting credential. So the queue credential stays with the queue side,
and the runner has no credential for the queue or the cluster, and no sudo.

**What the report is trusted for.** The runner keeps its own registration with
GitHub between jobs, and a job on it can read every retained run's results,
including runs started by hand that were never published. That is the same trust
the self-hosted runners already carry: their nightly results are not signed
either, and the queue runs on the same infrastructure under the same access. A
job on this runner still cannot reach the queue or its credential. Each job also
receives GitHub's own short-lived runtime token, as on any runner.

**Results move by a shared volume, not a network call.** The queue side writes
each finished run's publishable files; the runner reads them read-only. No
credential is needed between the two, and the runner's only calls ask the
queue side to start a run, how it is going, and to finish it; none carries a
file.

**A run is asked for, not submitted, from here.** `queue-run.yml` holds no
credential and sends nothing to the queue: the runner, which sits next to the
queue side, asks it for a run of a branch, and the queue side starts it with
its own credential. It believes the request because of where it comes from,
which is why the runner is set up to run only the allow-listed queue workflows from `main`
(a setting outside this repository). A request can start a run of a branch
already in this repository, and that branch's lane command then runs in the
lane pods. The lane spec gives those pods no queue or cluster credential and
mounts neither the results volume nor the runner's files, so the command can
publish only what it writes to `/out`, through the scan above. What else a pod
can reach is set by the queue's own isolation, which this repository cannot
verify.

**Only `/out` is published, and a missing run is never green.** Publishing by
origin is the main control on what reaches public results, with the scan
behind it. An unfinished run fails the job, and a job only ever publishes the
run it started or was given, so a nightly that stops running cannot keep
reporting an old pass: the missing night shows as a missing scheduled job.

**Nothing public names the queue's infrastructure.** Runner names, labels,
paths, branches and this page use neutral names, per
[AGENTS.md](../AGENTS.md)'s rules for public content.
