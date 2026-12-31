<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Runtime dependencies

rocm-cli installs third-party runtimes: the ROCm SDK and its PyTorch stack
from AMD's wheel indexes, vLLM, and Lemonade. This page describes how their
versions are pinned, locked, checked and kept current, and why it is built
the way it is.

## Layout

Everything lives under [`runtimes/`](../runtimes/):

| File | What it holds | Written by |
|---|---|---|
| [`mise.toml`](../runtimes/mise.toml) | Binary pins (Lemonade; uv as lock tooling), lock platforms, cooldown, task entry points | People, `cargo xtask bump-pins`, `mise upgrade --bump` |
| [`mise.lock`](../runtimes/mise.lock) | Per platform: version, download URL, SHA-256 | `mise lock`, `cargo xtask bump-pins` |
| [`profiles.toml`](../runtimes/profiles.toml) | Python runtime profiles and the policy their locks must meet | People |
| [`uv.toml`](../runtimes/uv.toml) | Which indexes uv resolves from | People |
| `locks/pylock.<profile>-<os>.toml` | One PEP 751 lock per profile and OS: every package, exact URL, SHA-256 | `cargo xtask deps lock` |
| [`bin/mise`](../runtimes/bin/mise), [`bin/mise.cmd`](../runtimes/bin/mise.cmd) | Wrappers (POSIX, Windows) that download a pinned, checksum-verified mise | `mise generate install-script` (see [MANIFEST.md](../MANIFEST.md)) |

[`rocm-deps`](../crates/rocm-deps/src/pins_gen.rs) turns `mise.lock` into
constants at build time, and the Lemonade adapter takes both the version it
downloads and the digest it checks from them, so the two can only move
together. The Python locks are not yet read by an installer; see
[What reads the locks](#what-reads-the-locks). Until they are, the installers
keep their own version tables, and tests in
[`profiles.rs`](../xtask/src/deps/profiles.rs) check that each profile pins
versions those tables accept. They compare versions, not indexes: the vLLM adapter installs its ROCm
10.1 build from AMD's staging host, while the lock resolves from the release
host.

## Commands

All from the repository root; `runtimes/bin/mise` (on Windows,
`runtimes\bin\mise.cmd`) needs no prior install. mise finds the tasks only
with `--cd runtimes`.

| Command | Does |
|---|---|
| `runtimes/bin/mise run --cd runtimes lock` | Re-lock at the current pins (network; downloads every AMD wheel, see below) |
| `runtimes/bin/mise run --cd runtimes update` | Move uv and the Python locks to the newest releases past the cooldown, then re-lock |
| `cargo xtask bump-pins propose` | Move Lemonade to its newest stable release |
| `cargo xtask deps check` | Verify every lock, offline (also run by `cargo test -p xtask`) |
| `cargo xtask deps verify-downloads` | Download every locked binary and check its SHA-256 |
| `cargo xtask deps diff --base <rev>` | Markdown table of what changed since `<rev>`, artifacts re-uploaded at the same version included |

To change a pin by hand, edit `mise.toml` or `profiles.toml`, run `lock`, and
commit everything under `runtimes/` together. A new profile has no lock until
one is generated, and `deps check` fails until then. To avoid the downloads,
push the edit and take the locks from the `runtime-locks` artifact, which the
CI job of that name uploads when what it re-locked differs from the commit.

## Two locks, two tools

### Binaries: mise

Lemonade's embeddable build and uv are GitHub release archives, not Python
packages. mise's `github` and `aqua` backends lock them per platform with a URL
and SHA-256, and mise comes with a bootstrap wrapper, so no binary has to be
repackaged or re-hosted.

No digest in the lock is taken on trust. mise takes Lemonade's from its own
version index, because Lemonade publishes no attestation, and what it records
about uv's attestation is only what the locking job wrote. So
`deps verify-downloads` hashes the release assets themselves, on every pull
request that changes `runtimes/` and before the weekly update opens one, and
`bump-pins` hashes the archives it proposes.

`mise lock` also exits successfully after writing a lock that cannot be used:
an entry without a URL, or the Windows archive locked for Linux. `deps check`
refuses both. It holds every asset to a release of the tool's own repository at
the locked version, too, since the weekly update commits a lock written by a job
that ran upstream code. The rules are in
[`mise_lock.rs`](../xtask/src/deps/mise_lock.rs).

### Python stacks: uv, one lock per OS

The SDK, torch and vLLM stacks are locked with `uv pip compile` into PEP 751
`pylock.toml` files. Each profile is locked once per OS because AMD's wheels
for one release do not declare the same dependencies everywhere: the Linux
`torch 2.13.0+rocm10.1.0` wheel requires `triton`, the Windows wheel does not,
and `triton` ships no Windows wheel. A single cross-platform lock, such as uv's
own `uv.lock`, records `triton` unconditionally and cannot be installed on
Windows.

mise's own `pypi` backend cannot lock these stacks for two reasons (checked
against mise 2026.12.22, which is newer than the one the wrappers download):

- it locks one dependency graph for every OS, which is the `triton` problem
  above;
- it refuses a graph holding a wheel without a SHA-256, and AMD's indexes
  publish none (see the next section).

A requirement pins one build where a version is not enough. AMD's indexes
serve the same version built for several ROCm lines, and
`torch==2.13.0+rocm10.1.0` is how a profile takes the build for its own line.

What a Python lock must satisfy is in [`check.rs`](../xtask/src/deps/check.rs).
In short: it was resolved from the inputs as they are now; every artifact is a
build of the package it is locked for, comes from PyPI or AMD, and fits the
profile's OS and Python; an AMD-only package comes from AMD; and a `+rocm`
build belongs to the profile's ROCm line. A common package that an AMD index
mirrors from PyPI may come from either: AMD's hosts are trusted for every
package, and [`uv.toml`](../runtimes/uv.toml) says why they are asked first.

## AMD's indexes publish no hashes

`stable.repo.amd.com` and `rocm.frameworks.amd.com` list wheels without
`#sha256=` fragments, so uv has to download a wheel to record its hash. For the
all-arch ROCm 10.1 SDK profile that is about 8 GiB of per-GPU device wheels per
OS, on every re-lock. Two things follow:

- locks are generated on GitHub-hosted runners. The `runtime-locks` job in
  [`ci.yml`](../.github/workflows/ci.yml) re-locks on a pull request that can
  change a lock, and the weekly update re-locks for itself. Everywhere else the
  gate is the offline `deps check`, which cannot tell whether uv would still
  resolve to the locked packages;
- the job is not a required check. It also goes red when AMD publishes a new
  build of a package no cutoff holds back, whatever the pull request changed.

[ROCm/TheRock#9733](https://github.com/ROCm/TheRock/issues/9733) asks for the
hashes. With them the re-lock is cheap enough to require.

## Cooldown

Updates wait as long as Dependabot's do, so a bad release can be found and
pulled first. mise applies the cooldown to uv, and `deps lock` resolves the
Python stacks at a cutoff that many days back. Each lock records its cutoff, so
an ordinary re-lock reproduces it. Two things are not held back:

- AMD-only packages. AMD's indexes publish no upload times, and uv treats an
  undated file as too new for any cutoff, so the packages `profiles.toml` names
  as AMD-only are exempt. They move as soon as AMD publishes them, and the
  weekly pull request's table shows it;
- Lemonade, which `bump-pins` moves to its newest stable release.

The previous lock is not handed to uv as version preferences. With these
indexes that does not converge: successive runs alternate between AMD's
mirrored version of a package and PyPI's.

## Keeping current

Each pin has one workflow that moves it:

- [`runtime-deps-update.yml`](../.github/workflows/runtime-deps-update.yml)
  moves uv and the Python locks. Resolving runs upstream code (uv builds the
  `rocm` sdist for its metadata), so that job cannot write; a second job checks
  its result with this repository's own code, and only then does a third open
  the pull request.
- [`lemonade-pin-bump.yml`](../.github/workflows/lemonade-pin-bump.yml) moves
  Lemonade. A Lemonade bump also re-reads what its Linux `lemond` needs from the
  host, which no lock records.

Both open their pull requests with `GITHUB_TOKEN`, so both need the repository
setting "Allow GitHub Actions to create and approve pull requests", and someone
has to close and reopen each pull request to start its checks. Each workflow's
header says what it does with a branch someone else has pushed to.

The weekly update keeps each Python requirement within its range
(`vllm==0.29.*` moves to a newer 0.29 build, not to 0.30), and a requirement
pinned to one build does not move. Widening a range, for a new torch minor or a
new ROCm line, is a reviewed edit to `profiles.toml`.

Dependabot cannot take this over: it does not read `mise.toml`
([dependabot-core#12320](https://github.com/dependabot/dependabot-core/issues/12320)),
its `uv` support reads only `pyproject.toml` and `uv.lock`, and it has an open
bug with an index chosen per package
([dependabot-core#14397](https://github.com/dependabot/dependabot-core/issues/14397)).
Renovate reads `mise.toml` but needs an organisation-level app install.

## What reads the locks

Lemonade only, through `rocm-deps`. The Python locks are the target for these
follow-ups, each its own change with its own scenarios:

1. `rocm install sdk` (release channel) installs from the SDK lock for the
   host's arch instead of resolving at install time.
2. vLLM installs from its lock, replacing the tables in
   [`discover_builds.rs`](../engines/vllm/src/discover_builds.rs) and
   [`wheel_builds.rs`](../engines/vllm/src/wheel_builds.rs). The vLLM and
   flash-attn builds that lock holds have known HIGH CVEs and are the newest AMD
   publishes for ROCm 10.1, so the pull-request security scan suppresses them
   for that one file, with an expiry, in
   [.trivyignore.yaml](../.github/scan_tools_configs/.trivyignore.yaml). This
   step must not ship them unpatched.
3. The uv rocm-cli installs takes its version and digest from `mise.lock`,
   replacing the separate pin in [`uv.rs`](../crates/rocm-core/src/uv.rs). That
   pin is held back on purpose, and its comment says why; the weekly update has
   no such limit, so it needs one first.
4. ComfyUI and the llama.cpp backend Lemonade aligns move into `mise.toml`.
5. Nightly channels stay unlocked: their indexes delete old builds, so they
   resolve at install time against the profile's ranges, and the resolved
   lock is kept with the install.

An installer that reads a Python lock also has to fix what its builds use. AMD
publishes `rocm` only as a source distribution, so installing from any of these
locks builds it. A `pylock.toml` does not say what a build needs, and uv
resolves that afresh when it installs, taking the newest `setuptools` it finds
even when the lock holds another version. Passing `--build-constraints` to uv
holds the build to chosen versions.

GPU drivers stay outside: kernel modules and the Windows driver installer are
system state that needs root, not a per-user runtime. The WSL user-space
library `librocdxg` needs no pin of its own for ROCm 10.1.0. That release's
runtime looks for `librocdxg.so.1` as well as `librocdxg.so`, and
`rocm-sdk-core` ships the first beside it, so it runs with neither a separate
package nor a link. On a host that does have a `librocdxg.so`, the runtime can
still find that one instead;
[`runtime_rocdxg.rs`](../crates/rocm-core/src/runtime_rocdxg.rs) says how the
install avoids it. PyTorch on Ubuntu 24.04 also needs the distribution's
`libgomp1`, which these locks do not cover.
