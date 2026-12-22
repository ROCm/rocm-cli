---
myst:
  html_meta:
    "description": "ROCm CLI release notes"
    "keywords": "ROCm CLI, release notes, ROCm"
---

<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ROCm CLI 0.3.1 release notes

These release notes describe notable changes since the previous ROCm CLI
release. For the full list, see the
[ROCm CLI releases](https://github.com/ROCm/rocm-cli/releases) on GitHub.

## Release highlights

ROCm CLI 0.3.1 expands `rocm diagnose` for integrated GPUs and project Python
environments, shortens default `rocm examine` output with a scriptable readiness
check, reports real GPU and backend support, and strengthens serving,
dashboard, and install/uninstall safety.

- **Broader diagnosis.** `rocm diagnose` reads symptoms from a file or standard
  input, accepts an engine name, evaluates integrated GPUs on their shared
  memory pool, inspects a project's Python environment, and flags CUDA device
  lists on mixed AMD and NVIDIA hosts.
- **Short and scriptable `rocm examine`.** `rocm examine` prints a short summary
  by default with a `Next step:` line (use `--verbose` for the full report), and
  `rocm examine --check` exits 3 when the host is not ready to serve.
- **Real GPU and backend support.** `rocm examine` and `rocm serve` report what
  the host can actually run, including distribution-packaged ROCm SDKs (`dpkg`
  and `rpm`), and model recommendations match the host's available GPU memory.
- **Safer serving and control.** Stopping or restarting a server at a terminal
  asks for confirmation, crashed servers cause `rocm serve` to fail instead of
  exiting 0, and `rocm serve` shows startup progress and the backend ROCm
  version.
- **Lemonade and vLLM reliability.** Lemonade is pinned to 2026.47.1 with a
  pre-serve test run of the llama.cpp backend, and ROCm 10.x vLLM installs
  smoke-test the `flash-attn` wheel.
- **Dashboard and installer improvements.** The dashboard Chat tab names and
  verifies the connected model, `m` toggles mouse capture so you can copy text,
  managed `uv` is pinned to 0.13.17, and installers support the `pr-<number>`
  channel.

## Added

- `rocm diagnose` reads symptom text from a file or standard input with
  `--symptom-file`, names the engine a symptom came from with `--engine`, and
  indicates per match whether the symptom text contributed.
- `rocm diagnose` evaluates an integrated GPU (APU) on the shared memory pool
  its engine allocates from, sizes the GTT aperture, and detects SVM mapping
  failures.
- `rocm diagnose` reports a CUDA device list that reaches ROCm programs on a
  machine with both AMD and NVIDIA GPUs, and reads a project's own Python
  environment with `--python`.
- `rocm examine --check` exits 3 after printing the report when the machine is
  not ready to serve a model, and `rocm examine --json` adds a
  `summary.readiness` object.
- `rocm examine` and `rocm diagnose` recognize a ROCm SDK installed from
  distribution packages (`dpkg` on Debian and Ubuntu, `rpm` on Fedora and RHEL)
  instead of reporting no SDK.
- `rocm examine` and `rocm serve` report the real GPU and backend support of the
  host instead of a static ROCm claim.
- `rocm examine` ends on a `Next step:` line, and its Driver line states in
  plain words what is missing on a WSL host.
- `rocm serve` names the ROCm version of the backend a server runs on.
- `rocm serve` shows progress while the server starts until it is ready or
  stalls, and `rocm install` shows Lemonade install progress.
- `rocm install sdk` quotes what `rocm diagnose` ranks first when no GPU is
  detected.
- The installer can install a pull request's CI build with the `pr-<number>`
  channel.
- Lemonade is pinned to 2026.47.1 (previously 2026.44.1) with the same glibc and
  OpenSSL requirements.
- The Lemonade llama.cpp backend is test-run after an install and before
  serving. A backend that fails to run or lists no GPU is refused immediately
  with the binary, command, and exit code instead of timing out later during
  readiness checks.
- ROCm 10.x vLLM installs smoke-test the `flash-attn` wheel.
- The dashboard names the connected model in the **Chat** tab and checks that
  the model is still served when the **Chat** tab opens.
- The dashboard adds an `m` key to release and restore mouse capture so terminal
  text can be selected and copied.
- Models are recommended and listed according to what the host can actually run,
  including on an integrated GPU's shared memory pool.
- Documentation adds a compatibility page, an environment variable reference,
  and an agent interfaces page covering plain-language requests, MCP setup, and
  telemetry.

## Changed

- Stopping or restarting a server from a terminal now asks for confirmation
  first.
- `rocm examine` prints a short result by default; use `--verbose` for the full
  report.
- `rocm examine --framework` now requires `--json`.
- `rocm uninstall` exits 5 when declined, and a refusal now ends with a `Try:`
  line.
- `rocm install sdk --channel` and `rocm runtimes adopt --channel` with an
  unknown channel now exit 2 as a usage error instead of 1.
- Managed `uv` is pinned to 0.13.17 instead of the latest release.
  `ROCM_CLI_UV_VERSION` still selects another release.
- Installs read the current stable and nightly TheRock hosts by default; earlier
  pins stay on the old hosts.
- A key-protected AIM endpoint now requires the key on every route, matching
  vLLM.

## Resolved issues

### Serving and services

- Fixed `rocm serve` exiting 0 when a managed server crashed. It now logs the
  crash, exits non-zero, and reports whether the server was crashed, killed, or
  stopped.
- Fixed the readiness wait for vLLM continuing after the engine logged a fatal
  error. It now stops and names the error, and `rocm serve --wait` and restarts
  notice a crashed engine on the next poll instead of waiting for the readiness
  timeout.
- Fixed AIM endpoints not requiring the endpoint key on every server route.
- Fixed AIM not waiting out a container removal that Docker reports as already
  in progress.
- Fixed a restart refusing its port while a lingering socket cleared.
- Fixed a Windows engine not being watched through its process handle and a
  concurrent stop being lost.
- Fixed `rocm serve` sizing the Lemonade context window too large on an
  integrated GPU and not warning about ROCm SDK 10.2.0 on WSL2.
- Fixed the vLLM memory reservation on an APU being larger than needed.
- Fixed Lemonade serving of registered models labeled `chat`, device-row backend
  family reporting, ROCm backend selection, repeated backend alignment retries,
  removing the installed runtime before the new one was extracted, install
  progress, and backend listing.
- Fixed a staged Lemonade ROCm root's version file leaving behind a temporary
  file if renaming failed.
- Fixed a truncated `running.json` blocking ComfyUI commands.
- Fixed ComfyUI keeping the `triton` package a runtime holds when `torch`
  requires another version.
- Fixed `rocm remote` acting on unvalidated session records.

### Install and uninstall

- Fixed `rocm install sdk` failing with "Invalid entry point name in
  `[console_scripts]`" when a newer `uv` was downloaded. Managed `uv` is now
  pinned to 0.13.17; `ROCM_CLI_UV_VERSION` still chooses another release.
- Fixed `rocm install sdk --channel` and `rocm runtimes adopt --channel` with an
  unknown channel failing inside the install with exit code 1. It is now a usage
  error with exit code 2 that lists the valid channels.
- Fixed `rocm install sdk --dry-run` succeeding where a real install would
  refuse.
- Fixed downloads not honoring the standard proxy variables.
- Fixed the managed Python being installed outside the data directory and its
  folder not resolving through symlinks.
- Fixed SDK `torch` pins and companion recovery for vLLM installs, and vLLM
  builds for another ROCm line being selected.
- Fixed an installed vLLM whose compiled extensions fail to import being
  reported as usable.
- Fixed runtime manifests risking partial writes during updates.
- Fixed the WSL ROCDXG package being staged in a world-readable directory.
- Fixed `install.sh` deleting a file outside the install folder or stopping when
  the previous install record held an entry with `..` in it. Both installers now
  read boolean switches such as `ROCM_CLI_REQUIRE_SIGNATURE` the same way, in
  any case.
- Fixed `rocm uninstall` refusals not saying how to proceed. Refusals now end
  with a `Try:` line, refuse protected roots, show sizes, and exit 5 when
  declined.
- Fixed `rocm uninstall` reporting `removed cache` while files remained on
  another disk when the config folder was a link to it. The entry is now left in
  place and listed as such.
- Fixed `rocm uninstall` failing on a directory symlink or junction root on
  Windows. The link is now unlinked without following it.
- Fixed the update check printing on stdout and breaking `--json`, and waiting
  for a `uv` download before an unrelated command ran.

### Detection and diagnosis

- Fixed `rocm examine` matching `rocminfo` readings by position instead of PCI
  address, and not identifying AMD GPUs by device ID.
- Fixed `rocm examine --framework` without `--json` silently dropping the flag.
  It is now a usage error that names the flag to add.
- Fixed `rocm examine --json` leaving `cpu_model` empty and `cpu_vendor` unknown
  on WSL.
- Fixed Granite Ridge integrated GPUs not being classified as integrated.
- Fixed `rocm diagnose` ranking, WSL2 `/dev/shm` claims, vLLM GPU memory faults,
  render-group plans, and `fix-1` evaluation.
- Fixed `rocm diagnose` reporting `amdgpu` as blacklisted for a malformed
  `blacklistamdgpu` line in `modprobe.d`.
- Fixed `rocm fix` and `rocm diagnose` exit codes being undocumented.
- Fixed the Doctor skill (`skills/rocm-doctor`) acting on behavior the CLI does
  not perform, and not routing a `torch` GPU failure with no vendor named.

### Dashboard and chat

- Fixed the dashboard chatting with the first model a server lists instead of
  the served model, and offering models and engines the host cannot serve.
- Fixed dashboard keys, prompts, and scrolling: the quit prompt on a short
  terminal, Caps Lock handling, the serve console `Esc` hint, streaming job
  dialogs, and the tiny-menu fallback.
- Fixed a surviving dashboard not taking over the telemetry daemon, and updated
  vLLM KV-cache and time per output token (TPOT) metric names.
- Fixed model output being able to rewrite the terminal or a pasted command line
  in chat.
- Fixed an OpenAI-compatible stream failing silently on an in-band error
  payload, and local context overflows in one-shot chat not being explained.
- Fixed chat saying no server is running when a ready server is not an
  assistant.

### Daemon and command output

- Fixed concurrent `rocm config` changes from two terminals undoing each other.
  Updates now take turns.
- Fixed the `rocmd` background daemon's MCP and sandbox tools running `rocmd`
  instead of the `rocm` binary installed beside it.
- Fixed `rocm`, `rocmd`, and the dashboard not reporting one labeled version.
- Fixed `rocm storage report` naming and measuring the wrong folder for the
  Hugging Face model cache when `HF_HOME` is unset.
- Fixed long command descriptions in `--help` not wrapping with a hanging
  indent.

## Known issues

- A dashboard that reconnects to the same daemon can show recent chart points
  twice: the daemon replays recent snapshots and the dashboard appends them to
  its existing history.
- Instinct serving on RHEL 9.6 can still require manual vLLM, OpenMPI, and
  `amdsmi` workarounds.
- ROCm SDK 10.2.0 on WSL2 (observed on Strix Halo with Lemonade 2026.44.1)
  copies between ordinary host memory and the GPU at roughly 20 MiB/s, so
  loading a large model takes many minutes and `rocm serve` with Lemonade can
  stop at its readiness timeout. `rocm serve` now sizes the context window for
  an integrated GPU and warns about SDK 10.2.0 on WSL2. Workaround: install ROCm
  SDK 10.1.0 with `rocm install sdk --version 10.1.0`, or run
  `rocm runtimes rollback` if a 10.1 runtime was the previous one.
