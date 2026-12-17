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
- [`gpu_rerun_rate.rs`](../xtask/src/gpu_rerun_rate.rs): since no lane blocks
  the queue, re-running one there is never needed to land a pull request;
  `cargo xtask gpu-rerun-rate` counts how often it happens anyway, against the
  5% target its module comment names.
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

## Self-hosted runner baseline

Every native Linux GPU job that runs the shared GPU preflight must run on a host
that meets the product's own minimum supported Linux release, as
[README.md](../README.md) states it: the Ubuntu release it names, or on other
distributions the equivalent glibc, `GLIBCXX` and OpenSSL versions it names. The
baseline below asserts the glibc and `GLIBCXX` half of that floor; it does not
check OpenSSL. This page does not repeat the numbers; the script's `MIN_GLIBC`
and `MIN_GLIBCXX` hold them, and a test ties those to README.md (below). Below
that floor the Lemonade engine cannot load, and the suite would fail late, for
a reason it does not name.

[`host-baseline.sh`](../.github/scripts/host-baseline.sh) checks it. It reads
glibc from `getconf GNU_LIBC_VERSION` and the newest `GLIBCXX_3.4.N` from the
first x86-64 `libstdc++.so.6` in the loader cache (the host's system copy, not
one an engine's `LD_LIBRARY_PATH` might substitute), logs the distribution's name
without gating on it, and fails on any value it cannot read. This page does not
repeat what a host needs to run it either; the script's own "Needs on the
host" comment holds that list, and one missing tool fails the preflight. The
shared GPU
preflight, [`gpu-preflight.sh`](../.github/scripts/gpu-preflight.sh), runs it
once before its GPU gates, without retrying, so it covers every job that runs
that preflight: `e2e-gpu-strix-ubuntu` in `e2e-selfhosted.yml`,
`e2e-gpu-nightly-strix` in `nightly.yml`, and each channel of a
[shared-queue lane](nightly-on-the-queue.md), whose lane image must therefore
meet the floor too.

The CI glibc/`GLIBCXX` floor equals the product's on purpose. A runner below it
cannot run what users are told is supported, and a floor raised above it would
hide a break on the oldest host the product supports.
[`host_baseline_contract.rs`](../xtask/src/host_baseline_contract.rs) fails
when the script's constants and the README sentence's glibc/`GLIBCXX` pair
disagree, or when a place that restates the pair — [wsl.md](wsl.md), or the
WSL distro check and its fix recipe in `rocm-core` — disagrees with README.md, so
raising the CI floor is a change to the product's support floor, made as its
own decision rather than on the runners alone. The Ubuntu release those texts
also name (README.md, wsl.md, `WSL_MIN_UBUNTU` in `rocm-core`) is not compared
by any test, so raising the floor also means updating it by hand.

The WSL lanes meet the floor by construction: each run installs a fresh
Ubuntu-24.04 distro, and they do not run the shared
preflight. The native Windows lanes have no glibc. Their equivalent runtime
floor would be the Visual C++ runtime that `rocm diagnose` checks against
`MSVC_REDIST_MIN_VERSION` in
[`diagnose/windows.rs`](../crates/rocm-core/src/diagnose/windows.rs); no
Windows lane asserts it today.
