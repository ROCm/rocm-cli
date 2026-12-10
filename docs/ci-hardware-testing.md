<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# CI hardware (GPU / WSL) testing

GitHub-hosted runners have no AMD GPU, so the blocking `e2e` job in
[`ci.yml`](../.github/workflows/ci.yml) skips the scenarios that need one. The
hardware lanes run the same suite on hosts with AMD GPUs, so GPU detection, the
engines and live serving are tested on real hardware.

Where to read about the lanes:

- [`e2e-selfhosted.yml`](../.github/workflows/e2e-selfhosted.yml): the hardware
  lanes outside the nightly run. Its header says what a pull request runs and
  why no lane blocks a merge.
- [`nightly.yml`](../.github/workflows/nightly.yml): the nightly lanes that run
  outside the queue, the consolidated support matrix and release readiness.
- [`queue-pr-step.yml`](../.github/workflows/queue-pr-step.yml),
  [`queue-pr-run.yml`](../.github/workflows/queue-pr-run.yml),
  [`queue-run.yml`](../.github/workflows/queue-run.yml) and
  [`nightly-queue.yml`](../.github/workflows/nightly-queue.yml): the shared GPU
  queue, whose nightly lanes `queue-run.yml` starts on a schedule
  ([nightly-on-the-queue.md](nightly-on-the-queue.md)).
- [`e2e_prewarm.rs`](../xtask/src/e2e_prewarm.rs): the runtime a lane installs
  once and shares between its scenarios.
- The [E2E README](../tests/e2e-cucumber/README.md): how a lane decides which
  scenarios apply to its host.

## Adding or changing hardware coverage

- To place a scenario on an existing lane, tag it rather than editing a
  workflow; the tag table in the [E2E README](../tests/e2e-cucumber/README.md)
  says what each tag means. A tag that makes an existing scenario skip on the
  blocking `e2e` job removes its pre-merge coverage, which
  [AGENTS.md](../AGENTS.md) section 8 treats as a deletion to justify.
- Treat a self-hosted runner as reachable by any job that names its labels, a
  fork's pull-request job included: a label routes jobs but is not an access
  control.
