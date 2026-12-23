<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Developer Manual QA

Use this checklist to verify rocm-cli behavior as a developer or release
tester. On Windows, run these commands from PowerShell. On Linux or WSL, use
the same commands in a shell.

For normal users, keep the flow simple: install rocm-cli, run `rocm`, choose a
ROCm folder, approve setup, and then use the main TUI.

When validating release behavior, build and use the native per-OS binary for
the target you are testing:

```bash
cargo build --workspace --release
```

This writes `target/release/rocm.exe` on Windows and `target/release/rocm` on
Linux/WSL. Run the binary directly on each platform. On WSL/Linux the output
of `rocm examine --verbose` must report `os: linux` and `wsl: true`.

On WSL with a managed wheel runtime, also check `rocm examine --verbose`: it prints no
`wsl_runtime_librocdxg` line for a runtime installed by this build (the install
linked `librocdxg.so` beside the runtime's `libhsa-runtime64`), and for an older
runtime the line's `ln -sfn` command, once run, makes it disappear. Then run
`<runtime>/bin/python -I -c "import torch; print(torch.zeros(1, device='cuda'))"`.

Do not set `ROCM_CLI_THEROCK_FAMILY` during normal setup tests. rocm-cli should
detect the right TheRock package family or tell the user what is missing.

When testing this branch and you want all generated state inside the workspace,
set these environment variables before running commands:

```powershell
$repo = (Get-Location).Path
$env:ROCM_CLI_CONFIG_DIR = "$repo\.rocm-work\config"
$env:ROCM_CLI_DATA_DIR = "$repo\.rocm-work\data"
$env:ROCM_CLI_CACHE_DIR = "$repo\.rocm-work\cache"
```

Do not create those folders by hand. rocm-cli should create what it needs.
If you choose an explicit ROCm folder during setup or pass `--prefix`, the
TheRock pip cache should live inside that folder at
`<install-folder>\pip-cache`; rocm-cli should pass that location to pip and let
pip create it when downloads start. If you omit `--prefix`, rocm-cli should
choose a managed runtime folder and still place the pip cache inside that
runtime folder at `<managed-runtime-folder>\pip-cache`.

The `uv` package cache is separate from that pip cache and does **not** follow
`--prefix`. It lives at `<data-dir>\uv-cache` so it is reachable from the managed
environments without crossing a mount point and `uv` can hardlink into them. With
`--prefix` pointing somewhere that is a separate mount from `ROCM_CLI_DATA_DIR`,
`uv` falls back to copying packages; set `ROCM_CLI_UV_CACHE_DIR` to a folder on
the prefix mount to restore hardlinking. Note it is the mount, not the
filesystem: a bind mount is enough to trigger the fallback even when both paths
resolve to one underlying filesystem. Making `--prefix` do this automatically is
tracked separately.

The Python interpreters `uv python install` fetches live at `<data-dir>\python`, so
an isolated data dir is self-contained and deleting it removes them. An ambient
`UV_PYTHON_INSTALL_DIR` is honoured instead. Nothing in `rocm uninstall` looks for
it (unlike the `uv` and Hugging Face caches, which its review names), so that
directory is removed, without a warning, only if it happens to sit inside a folder
being removed.
Interpreters that an earlier version provisioned somewhere else stay where they
were and keep serving the installs that use them; they are not migrated or
cleaned up.

## 1. First-Time Setup

Start rocm-cli:

```powershell
rocm
```

Expected result:

- The launcher opens; choosing "Set up this system" there opens the setup
  screen. It does not open automatically before the main TUI, and the user
  does not need to type `/setup`.
- On the "Install ROCm SDK (pip)" step's Configure screen, the Folder row reads
  `(default managed folder · Tab to browse)` until a folder is chosen. `Tab`
  opens the folder picker; arrow keys choose, Enter opens or selects, Esc
  returns without losing the Configure screen or an already-chosen folder.
  Leaving the row unset installs to the default managed folder.
- On that same screen `←`/`→` toggle Release/Nightly, and `Tab` opens the
  folder picker rather than toggling the channel — the same Tab-to-browse
  binding the Install and Serve forms use.
- The setup asks for approval before installing anything.
- The setup shows what is being installed and shows progress.
- Install logs show only in the foreground progress card, with PageUp/PageDown
  and mouse-wheel scrolling.
- The setup installs ROCm into the folder chosen by the user.
- After a successful install, setup shows a simple success card and then
  continues to the main TUI.
- The setup saves choices so the next `rocm` run opens the main TUI.

If the first run opens the main TUI and expects the user to type `/setup`, this
test fails.

Quiet UI rule:

- First-view setup, engine, service, assistant, and ComfyUI screens should stay
  terse.
- Live pip/install logs belong only in the foreground progress card.
- Finished screens should not show raw command dumps, repeated `Output:`
  prefixes, hidden log paths, or stale background panes unless the user opens a
  log/details card.
- One Esc closes the focused card or asks to quit from the main menu.

After setup, check the machine state:

```powershell
rocm examine --verbose
rocm runtimes list
```

Expected result:

- `rocm examine --verbose` shows a managed runtime, and plain `rocm examine`
  says `1 ROCm install saved` in a report that fits one screen.
- `rocm runtimes list` shows the runtime key for the installed TheRock venv,
  and under it a `provenance:` line naming the `channel`, the package `source`,
  the `source_layout_generation` and the exact `device_target` the install
  printed. A fact recorded nowhere, or recorded blank, reads `unrecorded`;
  none is guessed (the target is never the family).
- `rocm examine --verbose` reports the same four facts for the active runtime
  as its `active_runtime_channel`, `active_runtime_source`,
  `active_runtime_source_layout_generation` and `active_runtime_device_target`
  lines.
- The active runtime is ready, or the output gives one clear next command.

Then read the same listing as JSON:

```powershell
rocm runtimes list --json | python -m json.tool
```

Expected result:

- `python -m json.tool` accepts the output and prints it back. Only stdout
  enters the pipeline (stderr still shows on the console), so this checks that
  stdout holds the document alone; a parse error means something else, such as
  a banner, progress or hint line, reached stdout.
- The runtime the text form marks `*` has `"active": true`, and it is the only
  one; the runtime marked `-`, if any, has `"rollback_target": true`.
- The runtime marked active is the one `rocm examine --verbose` reports: its
  `install_root` is the `active_runtime_root` that it prints.
- Each runtime's `provenance` object names the same `channel`, `source`,
  `source_layout_generation` and `device_target` as its `provenance:` line in
  the text, with `null` where the text shows `unrecorded`.

Optional: an unreadable settings file. Copy `config.json` from the config
directory aside, cut the original off part-way through, and run `rocm version`
without `ROCM_CLI_DATA_DIR` set. Expected result:

- The command fails and names `config.json`, saying it cannot be read, and
  explains the three ways out: repair it; set `ROCM_CLI_DATA_DIR` (it names the
  folder if the damaged file still shows it), after which commands that change
  settings still stop and others either stop or run on default settings; or
  rename it to the `config.json.broken` path it names, which resets every
  setting and leaves runtimes in a custom folder reachable only through
  `ROCM_CLI_DATA_DIR`.
- `config.json` is byte-for-byte what you left; nothing was saved over it.
- Restoring the copy makes `rocm runtimes list` show the same runtimes as before.

## 2. TheRock SDK Command-Line Install

This tests the command-line install path without using the TUI:

```powershell
rocm install sdk --channel release --format wheel --prefix .\.rocm-work\data\envs\default
rocm runtimes list
rocm runtimes activate <runtime_key>
rocm examine --verbose
```

Replace `<runtime_key>` with the exact key printed by `rocm runtimes list`. Keys
are matched exactly first; a selector that matches two installed keys only by
letter case is refused with both keys listed, so copy the key as printed.
Omit `--prefix` if you want rocm-cli to choose its standard managed folder.

Section 1 has already made a managed runtime the active default, so the
`install sdk` above will **ask for confirmation before it installs**: the new
install takes over as the active default. That is the expected behaviour, not a
regression. Answer the prompt to continue. The gate is not scoped to the family
or channel, so it asks even when this install targets a family this machine has
never held. To take the same step without a prompt — and this is required in a
non-interactive shell, where the command refuses instead of asking — re-run it
with `--approve-replacing-active-default`:

```powershell
rocm install sdk --channel release --format wheel --prefix .\.rocm-work\data\envs\default --approve-replacing-active-default
```

On Linux and WSL, use `--yes` only if you also want to approve installing
required system packages with `sudo`, which needs a terminal to answer a
password prompt. On native Windows that second consent buys nothing — the
system-package step returns early there — so `--approve-replacing-active-default`
is the whole approval this gate needs either way.

Expected result:

- On a machine with an active default runtime (the state section 1 leaves
  behind), the install prompts first and names what would be displaced;
  declining leaves the existing runtime untouched.
- In a non-interactive shell with neither approval flag, the install refuses
  rather than silently displacing the active default, and the error names
  `--approve-replacing-active-default` as the flag to add.
- With `--approve-replacing-active-default`, the install proceeds without
  asking and prints a line crediting that flag by name — not `--yes`.
- A finished install ends with two lines: `Installed ROCm SDK <version> for
  <family> (now the active runtime).` and an indented ``next step: run `rocm help` ...``.
  The version and family match the active runtime's row in `rocm runtimes list`,
  and the package plan (`package_specs:`, `site_packages:`, `manifest:`) is not
  printed. With `--verbose` it is printed, and the install still ends with those
  two lines.
- `rocm install sdk ... --dry-run` never prompts, whatever the active default
  is: the preview stops before the consent gate. It does refuse what the install
  would refuse before that gate: see the no-GPU line below. It prints its whole
  plan with or without `--verbose`.
- Which source a preview reads follows the request, and the plan's
  `canonical_source:`, `index_url:` and `source_layout_generation:` lines say so.
  With no pin, `--channel release --family gfx1200` reads
  `https://stable.repo.amd.com/rocm/whl-next` (`next-v1`) and `--channel nightly
  --family gfx1200` reads `https://nightly.repo.amd.com/rocm/whl-next`, at the
  newest build that has its PyTorch wheels (with a `warning:` line when a newer
  `rocm` build does not yet). Pinning an earlier release or nightly reads the
  earlier stream instead: `--version 7.14.1` reads
  `https://repo.amd.com/rocm/whl-multi-arch` (`multi-arch-v2`), and `--channel
  nightly --build-date 2026-08-19` reads
  `https://rocm.nightlies.amd.com/whl-multi-arch`, while `--build-date
  2026-09-01` reads the newest layout's nightly index. `--format tarball` with no
  pin reads `https://stable.repo.amd.com/rocm/core/tarball/` (or
  `https://nightly.repo.amd.com/rocm/core/tarball/` on the nightly channel), and
  `--format tarball --version 7.14.1` is refused, pointing to `--format wheel`.
  No unpinned install asks for a family label: `--family gfx120X-all` with no
  `--version` is refused naming `--family gfx1200`, while `--family gfx120X-all
  --version 7.14.1` previews from the earlier stream.
- On a host with no usable Python (a minimal container; run with `PATH` pointing
  at an empty folder and no `ROCM_CLI_PYTHON`) and a clean data folder,
  `rocm install sdk ... --dry-run` still prints a plan. Its `python_launcher:`
  line says `not prepared by this preview`, `python_source:` says `managed`,
  and a `python_note:` line says a real install would use `uv` to install the
  managed Python. Afterwards the data folder has no `tools` folder and the
  config folder has no `config.json`: the preview downloaded no `uv` or Python
  and saved no Python path. A real install on the same host does both. The
  plan's `command:` line shows `uv venv --python 3.12 ...` (a version, as no
  interpreter path exists yet), so it is not copy-pasteable verbatim: `uv`
  resolves `3.12` itself and may pick a different Python 3.12 than the managed
  one a real install prepares. This holds for every layout, and the version in
  that line follows the install: 3.12 for a ROCm 7 pin (`--version 7.14.1`),
  3.14 for the default and for ROCm 10 or newer. A preview of ROCm 10 or newer,
  which is what an install with no pin gets (`--family gfx1200`, or
  `--version 10.0.0 --family gfx1200`), needs `uv` to choose
  the `torch` and `torchvision` versions, so on a host with no `uv` installed it
  stops before that step: the data folder still has no `tools` folder, a
  `resolution_note:` line says why, and `target:`, `runtime_key:`,
  `package_specs:`, `command:` and `manifest:` read `not resolved by this
  preview`. Run the real install (or any command that fetches `uv`), then the
  preview again, and it prints the complete plan; so does a preview with
  `ROCM_CLI_UV_BINARY` naming a `uv`.
- On the same host, with a wheel runtime registered whose manifest records no
  usable Python, `rocm update` (also `--json` and `--dry-run`) still reports.
  The text report gives the runtime's verdict and a `python_note:` line saying
  an update would use `uv` to install the managed Python, which the report did
  not do. Afterwards the data folder has no `tools` folder and the config folder
  has no `config.json`. That holds for a canonical-layout runtime; for a ROCm 10
  or newer runtime these still resolve the package versions with `uv` and can
  fetch the managed `uv` into the data folder, and `uv` itself downloads a
  Python to run the compile when the machine has none (into the `python` folder
  of the data folder, or the one `UV_PYTHON_INSTALL_DIR` names).
  `rocm update --apply` on the same host does prepare the Python, since the
  install needs it.
- The check `rocm` runs before other commands (at most every 12 hours) prints
  nothing and downloads no `uv` or Python. With the same runtime registered, no
  check on record (no `therock/startup-update-check.json` in the cache folder)
  and a file named `python3` on `PATH` that is not a working interpreter,
  `rocm runtimes list` prints only its own listing, and afterwards the data
  folder has no `tools` folder and no `python` folder (or, where
  `UV_PYTHON_INSTALL_DIR` names one, that folder holds nothing new), and the
  config folder has no `config.json`. With a ROCm 10 or newer runtime registered
  and no `uv` installed, the check does not check it: the record reads
  `"status": "error"` and says the runtime needs `uv`, and `rocm update` is what
  checks that runtime (and can fetch `uv` to do it). With a `uv` installed, the
  check runs it once, for `uv pip compile`, and tells it not to download a
  Python: where the machine has a Python the record carries a verdict, and
  where it has none `uv` cannot read an environment and the record reads
  `"status": "error"`, with a message that starts "failed to resolve TheRock"
  and does not carry `uv`'s own text, and the folders above are still empty.
- With `ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP=1`, or a
  `ROCM_CLI_MANAGED_PYTHON_VERSION` whose Python the layout does not accept
  (such as `3.13` for the canonical layout), on the same host the preview fails
  with the install's own message. Its output before the failure states only
  what was found (for example that the `PATH` Python is not usable) and never
  says a real install would prepare or use a managed Python.
- `rocm install sdk --version 10.0.0 --family gfx1200 --python-version 3.12
  --dry-run` plans Python 3.12 (`python_wheel_tag: cp312`, and a managed Python
  3.12 in the note on a host with none), and nothing in the plan says 3.14.
  `--python-version 3.13` on a ROCm 7 install (`--version 7.14.1`) is refused, naming
  Python 3.12 as the one that install uses, and `--python-version 3.9` on a
  ROCm 10 install is refused naming 3.10 to 3.14. A real ROCm 10 install on a
  vLLM GPU family with `--python-version 3.12` skips the engine auto-install
  with a note, while a real ROCm 7 install on that family with `--python-version
  3.12` (the redundant, accepted value) still auto-installs vLLM.
- On the ROCm 10 runtime installed on Python 3.12 (including an install with
  no pin, which now resolves to ROCm 10 or newer), `rocm engines install vllm` names
  the wheel tag it needs, and `rocm update` of that runtime builds the new one
  on Python 3.12 again.
- rocm-cli creates or reuses a rocm-cli managed Python venv.
- pip installs pinned `rocm`, `torch`, and `torchvision` requirements with
  exactly one `device-<detected-gfx-target>` extra (`rocm` also requests
  `libraries`, and `devel` only when `--devel` is passed), alongside pinned
  `torchaudio` from the TheRock index. For ROCm 10, the plan's
  `torchaudio_selection:` line says whether that torchaudio is the
  hardware-verified build for the ROCm line (the vLLM ROCm 10.x row's exact
  torchaudio pin, when that row has one) or the newest published one, which it
  marks as not hardware-verified (a real install also logs that as a `Note:`).
  On a host with no detectable AMD GPU the preview prints its plan with
  `device_target: undetermined`, adds a `dry_run_refusal: a real install would
  fail: ...` line, and exits non-zero, because the real install refuses there
  rather than pulling every published device payload. Scenario `runtime-34`
  covers it; neither refusal tells you to use `--dry-run`.
- rocm-cli chooses the newest exact ROCm build suffix common to the SDK package
  and the PyTorch stack for the current Python/platform wheel tags, then pins
  all four packages in one pip transaction.
- The install does not ask for an external Python venv.
- Runtime validation uses TheRock's runtime package roots and
  `rocm_sdk.find_libraries`; `rocm-sdk path --root` is expected after the
  pinned `rocm[libraries,device-…]` install succeeds. The compiler toolchain is
  not required for validation to pass; `--devel` adds `devel` to those extras.
- `rocm examine --verbose` reports the active runtime as ready.
- `rocm runtimes activate <runtime_key>` ends its report with a count of the
  running local servers left on the previous runtime. Nothing is serving yet at
  this point, so it must read `services_on_previous_runtime: 0`. A fixed note
  about running services in place of that count means this test fails.
- On a WSL2 host, activating a ROCm SDK 10.2.0 runtime also prints a one-line
  `warning:` that names `rocm install sdk --version 10.1.0`; activating a 10.1.0
  runtime prints none. Elsewhere, no runtime prints it.
- On a WSL2 host with a ROCm SDK 10.2.0 runtime active, `rocm serve <model>
  --engine lemonade` prints the same one-line `warning:` on stderr before it
  launches the server (`rocm serve <model> --engine lemonade 2>/dev/null` shows the
  plan without it). The warning says a Lemonade server started directly is stopped
  once its log has been silent for 5 minutes. That holds only for a model `rocm`
  serves directly (a simple single-GGUF entry on Linux, as the README's "Choosing
  the model form" describes): for a registered name that goes through Lemonade's
  router, the warning is the same, and a silent load is not stopped by the engine.
- `rocm runtimes activate <runtime_key> --restart-services` without `--yes`
  refuses, names `--restart-services --yes` as the way to repeat it, and leaves
  the active runtime alone. Section 4 exercises the same report and the same
  flags with a server actually running.

Developer-only deterministic override:

```powershell
rocm install sdk --family gfx1200 --dry-run
```

Use `--family` only when a test needs a fixed package family. Do not use it for
normal user setup. The preview plans the default install; add `--devel` to plan
the opt-in compiler toolchain path instead.

### 2a. A GPU target with no ROCm build

Any machine can run this one; it needs no particular GPU. `gfx90c` is the Vega
iGPU in Renoir, Lucienne, Cezanne and Barcelo APUs, and ROCm publishes no build
for it:

```powershell
rocm install sdk --family gfx90c --dry-run
```

Expected result:

- The command fails. It says no ROCm SDK build exists for `gfx90c`, names
  `--family` as where the target came from, and states that nothing was
  installed and no other family was substituted.
- It offers **no** package family to try instead. A message listing
  `gfx110X-all`, `gfx90X-dcgpu` or any other family here is a regression: it
  invites installing a build for different silicon. In particular
  `gfx90X-dcgpu` appearing means the data-center catch-all has been reopened.
- It does not fall back to this machine's own GPU. On a host with a supported
  card, a run that succeeds and installs for that card is a regression — the
  named target must not be silently replaced.

On a Ryzen 4000 or 5000 machine whose Vega iGPU is the only GPU, four further
checks, which cannot be made anywhere else:

- `rocm examine --verbose` shows `detected_gfx_target: gfx90c` with an empty
  `compatible_therock_family`, plus a `rocm_support` line saying the GPU is
  detected but not supported by ROCm. A `<unknown>` target, or a missing
  `rocm_support` line, means detection regressed. That line is printed on
  **every** host, at one of five levels — ROCm/HIP-supported, Vulkan-only,
  Vulkan-unconfirmed, no-GPU-backend, or unknown — so on a supported card or a
  machine with no GPU it must still be there, saying the level that host's
  hardware implies rather than being absent.

  Which of the three middle levels this machine gets is **not** decided by the
  gfx table: `rocm examine` probes for a Vulkan driver, so the answer depends on
  what is installed. This is the check that cannot be made in CI, because no
  lane has this silicon. Walk it in both directions:

  - With the AMD display driver (Windows) or Mesa RADV (Linux) installed, the
    line says models can still run through Vulkan and **names the driver**, and
    `rocm examine --json` shows `summary.vulkan.status` as `available` with the
    device under `summary.vulkan.devices`. Then actually run
    `rocm serve <model> --engine lemonade` — the point of the claim is that it
    is true, and this is the only place it can be confirmed against real
    hardware.
  - With the driver removed but `vulkaninfo` still installed, expect the
    *could-not-confirm* wording on Linux rather than a confirmed absence, and it
    must **not** still name a driver. This is the known gap recorded on
    examine-62, measured rather than assumed: a real `vulkaninfo` with no
    reachable driver prints "Found no drivers!" and exits **1**, and the probe
    counts only an exit-0 run as having answered, so the host is classed
    inconclusive. Telling "no drivers" apart from "the tool is broken" needs the
    loader's own message, which the shared capture discards. Seeing "could not
    confirm" here is correct, not a regression.
  - With neither installed, the line says the check could not be made — the same
    level as the bullet above — and tells you to install a Vulkan driver, while
    pointing at running `vulkaninfo` yourself to see what it reports. It must
    **not** say the driver is absent, and it must **not** tell you to *install*
    `vulkaninfo`: on the host above, that tool is already there, so that advice
    could never clear the state. The absence claim is the Windows-laptop case
    ROCMAI-550 came from, and declaring absence there is the regression
    `VulkanUnconfirmed` exists to prevent.

  A software rasteriser (`lavapipe`, `swiftshader`) must never be reported as a
  GPU path in any of the three.
- A plain `rocm install sdk`, with no `--family`, gives the same refusal with
  the wording for a *detected* GPU rather than a requested one.
- `rocm diagnose` reports `info-20-gpu-no-rocm-support`, naming `gfx90c` and
  saying Vulkan-based engines still work, with a `DIAGNOSE-ONLY` /
  `no reliable fix` flag and an `apply with: rocm fix info-20-gpu-no-rocm-support`
  line. **`fix-13-hip-sdk-missing` ("HIP SDK not installed") must not be the
  top-ranked cause, and on a host with no HIP-built framework must not appear
  at all** — telling this user to download the HIP SDK is the regression
  ROCMAI-546 removed, and the download would not have helped. On **Windows**
  this is the only place the check can be made: `check_13_hip_sdk_missing`
  returns early on every non-Windows host, so the Linux e2e lane (`diagnose-40`)
  cannot distinguish a working gate from a deleted one.
- `rocm fix info-20-gpu-no-rocm-support --yes` exits 0, prints "This problem has
  no reliable fix, so this command changes nothing", and does **not** print
  "Copy the commands above". Anything installed, downloaded or written by that
  command is a regression.

On Windows, a hybrid laptop with both the Vega iGPU and a discrete card must
still report the discrete card from `rocm examine --verbose`; the iGPU is listed first by
WMI and must not hide it. With a HIP SDK installed, check the per-GPU targets
rather than only the list: each card must carry its own `gfx_target`, and a
discrete card reported as `gfx1035` with `is_apu: true` means the `hipInfo`
fallback paired an architecture line with the wrong GPU. On that machine
`rocm diagnose` must **not** report `info-20-gpu-no-rocm-support` at all — the
discrete card does have ROCm support, so the whole-machine claim is false.

On a Windows desktop with a supported RDNA2 iGPU and a discrete card (a Ryzen
7000 or 9000 CPU, which Windows lists as `AMD Radeon(TM) Graphics` with
`DEV_164E` or `DEV_13C0`, beside a Radeon card the tables recognize, such as
an RX 9070 XT), run `rocm examine --json`. Whichever adapter Windows lists
first, the summary's `detected_gfx_target` and the GPU name and version in
`driver.detail` must be the discrete card's, while `gpus[]` lists the iGPU as
`gfx1036` with `is_apu: true`. With `HIP_VISIBLE_DEVICES` and
`ROCR_VISIBLE_DEVICES` unset, `rocm diagnose` must report `fix-9-igpu-dgpu`.

On Linux, check that each GPU keeps its own identity when the ROCm runtime
cannot see all of them. On a host with two or more AMD GPUs and ROCm installed,
hide one card from the runtime and inspect:

```bash
ROCR_VISIBLE_DEVICES=0 rocm examine --json
```

Match the `gpus[]` entries by `pci_id` against `lspci -D`. Every listed card
must keep its own `gfx_target`, name and `is_apu`. The hidden card keeps the
`gfx_target` the kernel gives it, and does **not** carry the visible card's
model name or verdict; it may show the kernel-topology placeholder name. A
hidden card carrying another card's name, target or `is_apu` means `rocminfo`'s
agents were paired with the wrong GPU.

Then run `rocm examine --json` once with no override set, and once with
`HSA_OVERRIDE_GFX_VERSION` set to a value that names a different target from
every card's own (on a gfx1151 or gfx1103 host, `11.0.0`, which names gfx1100;
an override that names a card's own target cannot show anything). Every card's
`gfx_target` must be the same in both runs, the native one, and an integrated
GPU must still read `is_apu: true`. To read the native target from the kernel
instead, `grep gfx_target_version /sys/class/kfd/kfd/topology/nodes/*/properties`
gives a decimal value per GPU node: major is `v / 10000`, minor is
`(v / 100) % 100` and stepping is `v % 100`, with minor and stepping written as
hex digits, so `110001` is gfx1101 and `90010` is gfx90a.

## 2b. Bare-Metal Driver Install

On a real apt/dnf/zypper Linux host:

```bash
rocm install driver --dry-run
```

Expected result: the plan names the floating `latest` amdgpu release unless
`ROCM_CLI_AMDGPU_DRIVER_VERSION` is set, in which case it names that version
instead. A malformed override (e.g. containing a space or `'`) is refused with
a reason naming `ROCM_CLI_AMDGPU_DRIVER_VERSION`, not silently ignored.

On Ubuntu 22.04, 24.04 and 26.04 the apt source line names the matching suite
(`jammy`, `noble`, `resolute`). If `amdgpu-dkms` is already installed, the
first prepare command prints a "from a previous installation" warning; confirm
nothing is removed (`dpkg -s amdgpu-dkms` still reports installed afterwards).

## 2c. Fix Catalog Exit Codes

On any host, Windows or Linux:

```bash
rocm fix --json            # read exit_codes and exit_code_descriptions
rocm fix fix-does-not-exist; echo $?
rocm fix --no-such-option; echo $?
```

Expected result: every name under `exit_codes` also appears under
`exit_code_descriptions` with a sentence of text. Both later commands exit `2`,
the number `exit_codes.unknown_id` gives. The first prints a stderr line
`Unknown fix-id: fix-does-not-exist`; the second prints a stderr line starting
`error:` and never says `Unknown fix-id:`. A one-time `rocm:` notice (a moved
uv cache, a migrated dashboard config) may come first on either. The
`unknown_id` description says exactly that. A different exit code for either,
or a description that no longer mentions the malformed command line, is a
regression. In PowerShell read the code with `$LASTEXITCODE` instead of `$?`.

A negative device index depends on how it is written. The parser accepts
`rocm fix fix-9-igpu-dgpu --device-index=-1`, and the fix refuses it with exit
`3`, which the `not_applicable` description covers. With a space,
`--device-index -1` is read as an unknown option and exits `2` like any other
usage error, which the `unknown_id` description covers.

## 2d. Integrated or discrete

On a machine with an AMD integrated GPU, check what `rocm examine --json`
reports for it under `gpus`:

```bash
rocm examine --framework skip --json
```

Expected result:

- Each AMD GPU carries a `gfx_target`, and an integrated one carries
  `is_apu: true`. On a Ryzen 7000 desktop without a `G` suffix (Raphael) the
  iGPU is `gfx1036`; on a Ryzen 8000G desktop or a Ryzen 7040 or 8040 laptop
  (Phoenix, Hawk Point) `gfx1103`; on a Ryzen 6000 laptop `gfx1035`; on a
  Krackan Point laptop (Radeon 860M or 840M) `gfx1152`, never `gfx1150`; on a
  Ryzen 4000 or 5000 machine `gfx90c`; on a Ryzen 2000 or 3000 laptop (Raven
  Ridge or Picasso) `gfx902` or `gfx909`,
  which today only the kernel reports, so an `is_apu: false` there means the
  topology's target did not reach the verdict. With `amdgpu` not loaded such a
  laptop still reports an empty `gfx_target` and `is_apu: false`: no lookup
  table names Raven or Picasso, which is a known gap rather than a regression.
- A discrete card beside it carries `is_apu: false`, and `has_apu` and
  `has_discrete_amd` are both `true`. An iGPU reported with `is_apu: false`, or
  an iGPU-only machine with `has_discrete_amd: true`, is a regression unless
  the GPU's `gfx_target` is empty (an unidentified row is reported as discrete
  on purpose).
- On a machine whose only GPU is the iGPU, `rocm serve` does not warn about low
  VRAM.

## 3. Lemonade GPU Verification

Lemonade is the default local assistant/server engine. Serve a small assistant
model with the managed runtime:

```powershell
rocm serve qwen --engine lemonade --device gpu_required --port 11435
```

Expected result:

- The engine uses its selected supported GPU backend, ROCm or Vulkan. The
  deployment summary's `device:` row is the engine's own account of the backend
  it was launched on (Lemonade reads back the `backend_requested` it recorded and
  reports its family, so a `rocm-stable` or `rocm-nightly` llama.cpp build shows
  as `rocm`), so check it by reading that row rather than inferring it from the
  absence of a fallback warning. Every engine reports it in the same
  `<backend> [gpu <n>] [(<gpu name>)]` shape — so expect something like
  `rocm gpu 0 (AMD Instinct MI300X)`, with the ordinal omitted when the launch
  pinned none (no `--gpu`, nothing recorded in the engine's `gpu_indices`) and
  the name omitted when the host probe could not read one or the machine has
  more than one AMD GPU (where naming one could name the wrong one). `rocm
  services` shows the same `device` while it runs. The first word is the half
  that decides this check.
- When the engine is Lemonade on its ROCm backend, the deployment summary also has a
  `backend ROCm` row (no colon, like its other rows), and it names the ROCm version
  Lemonade pinned for that backend.
  Read the same version from `rocm services list` (`backend ROCm:`) and from the
  dashboard's instance detail (select the instance and open its detail; the
  `backend ROCm:` label sits on the line with `partition`, `quantization` and
  `vram`). After a fallback (see the alignment check below) all three name the
  version Lemonade pins, not the active runtime's, and that agreement across the
  three is the check for ROCMAI-790. There is no row for the Vulkan backend, and
  none before the server is ready: the engine publishes the version when it reports
  the server ready, so a `rocm serve` summary printed earlier than that has no row
  and `rocm services list` gains it once the server is up. After
  `rocm services restart`, the version is cleared and the next `rocm` command that
  reads the server (`rocm services list`) adopts the new process's, so the dashboard
  can show none until then. The scenario `serve-91` in
  [model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)
  covers the services-list row from a planted record, and each hop has a unit test:
  the engine's pin read (`backend_rocm_version` in
  [backend_alignment.rs](../engines/lemonade/src/backend_alignment.rs)), the engine's
  publication (the ready-state write in
  [router_serve.rs](../engines/lemonade/src/router_serve.rs) and
  [direct_llama.rs](../engines/lemonade/src/direct_llama.rs)), the record's adoption
  (`refresh_from_engine_state` in
  [service_record.rs](../crates/rocm-core/src/service_record.rs)), and the summary,
  list and dashboard renderers. What no test drives end to end is a real Lemonade
  falling back, which needs a host where the alignment fails, so this check stays
  manual.
- The whole `device:` row may be missing from the deployment summary, and that
  is not a failure of this check: the engine reports no device until it has
  verified it can serve, which a model still loading its weights has not. Run
  `rocm services list` and read the row there instead — the check is on what the
  row says, not on which surface said it first.
- The run does not fall back to CPU, and does not select a stale ROCm binary
  when the installed runtime selects Vulkan.
- If the GPU cannot be used, the command fails with a clear error.
- The OpenAI-compatible endpoint answers a simple chat request.
- `rocm services list` shows an `anthropic endpoint:` URL, and `POST <url>/v1/messages` with `{"model":"x","max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}` returns an Anthropic `message` that names the served model. The same request with `"stream":true` answers with `text/event-stream` (`message_start` through `message_stop`, text in `content_block_delta` events). A request with `tools` and `"tool_choice":{"type":"tool","name":"<tool>"}` returns a `tool_use` content block naming that tool with its arguments and `"stop_reason":"tool_use"`; sending the call back as a `tool_result` block gets the model's answer. Combining `"stream":true` with `tools` is refused with an `invalid_request_error`.

The same model without `--foreground` or `--verbose` is the interactive
summary. While the server starts, the status line follows the engine (a
download percent, a load line, or a wait for the model to serve) and keeps
updating past the first minute. It does not finish with
`Deployment summary (not ready yet)` while the server is still loading. A
ready server then prints the deployment summary. If that wait fails and the
process is still up, the message names `rocm logs --service <service-id>` and
`rocm services stop <service-id> --yes`, and `rocm services` still lists the
server.

A llama.cpp backend that dies at start with an access violation (`0xC0000005`
in `MSVCP140.dll`, from a Visual C++ runtime older than 14.40) no longer reaches
a running server at all. `rocm engines install lemonade` and `rocm serve`
test-run the backend with `--version` and `--list-devices` before trusting it,
so the refusal arrives in seconds, naming the binary, the exit code in decimal
and hexadecimal (or, on a Linux host where a signal killed the backend, the
signal, which is what there is instead of an exit code), and
`rocm fix fix-27-llamacpp-backend-crash` — whose Windows step is
`fix-21-msvc-redist-outdated`, which prints the update plan and changes nothing.
After the update, repeat the serve command above. A backend that starts but
lists no GPU device is refused with a different message and no fix id, pointing
at `rocm examine` and `rocm diagnose`. To get past either refusal on a host
where it is wrong, set `ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN` (any value,
the empty string included); the old behaviour returns with it — a readiness
wait that runs out minutes later with no exit code anywhere.

That server is in the background — `rocm serve` returns to the shell once it is
ready — so stop it before continuing, or it keeps the GPU and port 11435:

```powershell
rocm services stop <service-id> --yes
```

With it stopped, check that a catalogued recipe reaches Lemonade with a build
it can load, from a short name alone — no `--engine`, no quantization variant
typed by hand:

```powershell
rocm serve qwen-small --managed
```

Expected result:

- The resolved name is `Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M`, not the
  requested `qwen-small` and not the safetensors id
  `Qwen/Qwen2.5-1.5B-Instruct`. In a terminal that is the deployment summary's
  `resolved model` row, shown beside `requested model` because the two differ;
  pipe the command (`| Out-String` in PowerShell, `| cat` in a POSIX shell) to
  get the `serve plan` form carrying the same line.
- The service reaches `ready` and answers a chat request. On Windows in
  particular it must not exit immediately leaving an empty engine log: a
  safetensors-only id handed to Lemonade fails that way, inside the engine
  process, where the reason never reaches the terminal.
- The same name under `--engine vllm` resolves to `Qwen/Qwen2.5-1.5B-Instruct`
  instead (Linux or WSL, Instinct hardware).

Stop it again before moving on, so it does not hold the GPU and the port for
the checks below:

```powershell
rocm services stop <service-id> --yes
```

To check the recovery from a stale Lemonade backend pin (Windows or Linux with
a managed Lemonade runtime already installed and an active managed ROCm SDK):
the recovery only runs when the pinned `therock.version` equals the active
SDK's version; with no active SDK, or a different version, the install takes
other paths and simply fails or realigns. Edit
`resources/backend_versions.json` in the Lemonade runtime tree so that
`therock.version` is the active SDK's version and `llamacpp.rocm-stable` is a
build tag Lemonade does not ship, add an unrelated key, remove the installed
ROCm backend directory under `bin/llamacpp/`, and run
`rocm engines install lemonade`. Expected result:

- A warning says the pinned llama.cpp backend could not be installed and that the
  pins Lemonade ships were restored; the command exits 0 and installs the
  packaged backend.
- `therock.version` and `llamacpp.rocm-stable` in `backend_versions.json` hold the
  packaged values again, and the unrelated key is still there.

To check that a failed backend alignment is not repeated (Windows or native
Linux with a GPU Lemonade runs its ROCm backend on, and an active managed ROCm
SDK): build with `cargo build -p rocm --features rocm/e2e-test-hooks`, set
`ROCM_E2E_LEMONADE_ALIGNMENT_TARGET_VERSION=7.99.0` (a ROCm version Lemonade
publishes no backend for), and run `rocm engines install lemonade --reinstall`,
then `rocm engines install lemonade`. The variable also stops the release lookup
from answering, so the first install attempts the alignment instead of skipping it
as it does for a version the lookup shows no build ships; it prints a `Warning:
could not look up a llama.cpp build` line first. Expected result:

- The first install prints `Warning: could not align Lemonade's ROCm backend to
  7.99.0; falling back to the backend pinned for ROCm <pinned version>.`, naming the
  version Lemonade ships pinned, exits 0, and leaves
  `.rocm-cli-alignment-failed.json` in the Lemonade runtime tree. Before it, the
  one alignment attempt (the lookup that would name a newer llama.cpp build to try
  is not answering, so there is no second) prints `Warning: could not install ...
  for ROCm 7.99.0: <reason>`, which names the reason and gives no command to run,
  because the install carries on by itself. A `rocm serve` afterwards names that
  pinned ROCm version on its `backend ROCm` row.
- The second install prints no alignment warning and does not download or
  reinstall the backend (`Using installed Lemonade llamacpp:rocm backend.`). It
  prints `Lemonade's ROCm backend could not be aligned to ROCm 7.99.0 less than
  an hour ago; ...`, naming `rocm engines install lemonade --reinstall` and
  that an install run 24 hours from now or later tries it again, and exits 0.
- Running the first command again attempts the alignment again (the warning
  is back), because `--reinstall` removed the record with the runtime tree.
- Not a manual step: when preparing the pinned backend fails on the second
  install, its error says so, that the alignment was skipped because of the
  earlier failure, and that `rocm engines install lemonade --reinstall`
  re-extracts the runtime tree without that record; the record is kept and the
  skip line above is not printed. There is no way to make that install fail on
  demand, so this is covered by the unit test
  `a_skipped_alignment_whose_install_fails_reports_the_error_and_claims_nothing`
  in [backend_alignment.rs](../engines/lemonade/src/backend_alignment.rs).

To check what a Lemonade install says about its size (no download needed for
the refusal): with a build made with
`cargo build -p rocm --features rocm/e2e-test-hooks` (without that feature the
variable is ignored and the install really runs), set
`ROCM_E2E_LEMONADE_FREE_SPACE_BYTES=1048576` (1 MiB free), then in a fresh data
folder run `rocm engines install lemonade --yes`. Expected result:

- Before anything else it prints `Installing Lemonade <version> into <folder>`
  and a line giving the ROCm backend's download (up to about 4.4 GiB), disk use
  (up to about 25 GiB) and the free space on that drive.
- It then fails with `not enough free disk space to install Lemonade: ...
  Nothing was downloaded.`, and `<folder>` has no `downloads` or `runtime`
  subfolder.
- With `ROCM_E2E_LEMONADE_FREE_SPACE_BYTES=2147483648` (2 GiB) instead, it
  warns that only 2.0 GiB is free for a backend of up to about 4.4 GiB and
  carries on: Lemonade picks the backend after this point and a smaller one may
  fit. (Stop it before the download if you do not want one.)

To check that a reinstall keeps the installed Lemonade when it cannot finish:
with the Lemonade installed in the data folder, run
`rocm engines install lemonade --reinstall --yes` with
`ROCM_E2E_LEMONADE_FREE_SPACE_BYTES=1048576` on a build made with
`cargo build -p rocm --features rocm/e2e-test-hooks` (without that feature the
variable is ignored and the reinstall really runs). Expected result: the
same refusal as above, and the `runtime` folder is exactly as it was, with no
`runtime.staging` or `runtime.previous` beside it. Interrupting a real
reinstall during extraction (Ctrl+C) must likewise leave `runtime` working. It
can leave an `extract/<number>` folder, and `runtime.staging` if it was
interrupted while copying; only a later install that extracts again
(`--reinstall`, a new Lemonade version, or a missing server binary) clears
`runtime.staging`, and `rocm storage` counts both.

To check that Lemonade uses the active ROCm SDK instead of downloading a ROCm
runtime of its own (a GPU host where Lemonade selects `llamacpp:rocm`, with a
release SDK active that Lemonade's backend is built for, such as 10.1.x against
the pin in `resources/backend_versions.json`), run
`rocm engines install lemonade --yes` in a fresh data folder. Expected result:

- The install notice has a line `The active ROCm SDK (<version>) is offered to
  Lemonade as its ROCm runtime.`
- The backend install's progress lines (`Installing Lemonade llamacpp:rocm
  backend: [1/1] ...`) show `[1/1]` with the llama.cpp archive only, no `[2/2]`
  ROCm runtime step, and `<runtime>/bin` holds `llamacpp` and no `therock` or
  `therock-wheels` folder.
- On Linux, `<data>/engines/lemonade/sdk-root/<name>/lib/libamdhip64.so` links to
  the SDK's `libamdhip64.so.<N>`, and `.info/version` holds the SDK's version.
- `rocm serve Qwen3-0.6B-GGUF --engine lemonade --managed` is ready on
  the GPU, and `/proc/<llama-server pid>/maps` (Linux) names
  `libamdhip64`, `libhipblas` and `librocblas` from the SDK, not from the
  Lemonade tree. `Qwen3.5-0.8B-GGUF` serves through the router route the same way.
- With an SDK of another `major.minor` version (for example 10.2.0 against a 10.1
  pin that cannot be aligned), the notice says the same, but the backend install's
  progress lines show a `[2/2]` ROCm runtime file: Lemonade downloaded its own.
- On Windows, the same install shows `[1/1]`. The `lemond` that `rocm serve`
  starts afterwards is deliberately not given `ROCM_PATH` or the SDK's `PATH`
  entries (the Environment tab of Process Explorer's properties for
  `lemond.exe` shows the parent's values, not the SDK's `_rocm_sdk_core`
  folder), and `rocm serve Qwen3-0.6B-GGUF --engine lemonade --managed` loads
  the model.

To check the refusal of a Linux or WSL host too old for the pinned Lemonade
server (no download needed): the pinned build needs glibc 2.38 and OpenSSL 3
(`libssl.so.3`). On a real older host, such as Ubuntu 22.04 (glibc 2.35) or
Ubuntu 20.04 (glibc 2.31, OpenSSL 1.1 only), run
`rocm engines install lemonade --yes` in a fresh data folder. On a newer host,
use a build with the `rocm/e2e-test-hooks` feature and set `ROCM_E2E_LEMONADE_HOST_GLIBC=2.31` and
`ROCM_E2E_LEMONADE_HOST_OPENSSL=missing` first. Expected result:

- It fails with `this host's libraries are too old for the Lemonade <version>
  server: it needs glibc 2.38 or newer (this host's libc.so.6 provides up to
  GLIBC_<version>)`, followed
  on a host without OpenSSL 3 by `and OpenSSL 3.0.0 or newer (this host's loader
  cache has no libssl.so.3)`, then `Nothing was downloaded.`, and ends by
  naming `ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK=1` as the way to skip
  the check.
- The data folder's `engines/lemonade` has no `downloads` or `runtime`
  subfolder, and `rocm storage report` lists no Lemonade install.
- Run it again with `ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK=1`: it prints
  the same shortfall as a `warning:` ending `going ahead because
  ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK is set.` and goes on to install
  (on a real older host the server then fails to start).
- Where the pinned Lemonade is already installed, the refusal ends `Nothing was
  changed: the Lemonade <version> already installed in <folder> stays as it is,
  but its server cannot start on this host either.` instead, and that folder is
  unchanged.
- On Ubuntu 24.04 or newer the same command installs Lemonade as usual.

With room to spare, on Windows from an interactive console: install Lemonade
with no runtime active, then `rocm install sdk`, then `rocm serve <gguf-model>`.
Expected result:

- The serve prints the install notice for the runtime's own
  `engines\lemonade` folder, and says the data folder's copy is not reused.
- The backend download's progress (`Installing Lemonade llamacpp:rocm backend:
  [1/2] ...`, with how much of each file has arrived) appears on the serving
  terminal instead of a silent wait, because this serve installs the engine and its
  backend inside `rocm` itself, and while Lemonade reports nothing a `still running`
  line follows at least every ten seconds. Time the longest gap between the first
  `Installing Lemonade ...` line and the end of the install; it must stay under ten
  seconds (the steps before that first line print nothing of their own). This is the
  check for ROCMAI-788 on a real download.
  A backend that is only missing when an already-installed engine starts serving is
  installed inside the detached engine process instead, which writes the same lines
  to the server's log (`rocm services logs <service-id> --follow`), not to the
  terminal.
- `rocm storage report` lists both copies under `Engine installs`, with the data
  folder's one `not used right now` (and reclaimable) and the runtime's one `in use`.
- `rocm runtimes uninstall <runtime-key>` says Lemonade's install was inside the
  runtime and removed with it, and a following `rocm storage report` shows the
  remaining copy as `not recorded as installed`.

While the log stream is attached, verify detach and stop behave differently:

- Press `Ctrl+D`. The stream ends and the shell prompt returns, printing a
  "detached - server still running" note with the service id. Confirm the server
  is still up: `rocm services` lists it and the endpoint still answers a chat
  request. Stop it afterward with `rocm services stop <service-id> --yes`.
- Re-run the serve command and press `Ctrl+C` instead. The server shuts down,
  the command prints `Local server stopped` and exits 0, and `rocm services` no
  longer lists it as running. (A stop that cannot confirm the process exited
  prints `Local server stop not confirmed` on stderr and exits non-zero
  instead.)

### Windows `--gpu` index check

On a Windows machine with one AMD GPU, pin an index the machine does not have:

```powershell
rocm serve qwen --engine lemonade --gpu 7
rocm services
```

Expected result:

- `rocm serve` exits non-zero before starting anything, and says index 7 is not
  present and lists the usable indices (`[0]` here).
- `rocm services` shows no new server. Repeat with `--gpu 0` to confirm a real
  index still starts.
- With `HIP_VISIBLE_DEVICES=0` set (an ordinal the machine has), `--gpu 7`
  is refused as not available under that mask (it names `HIP_VISIBLE_DEVICES`
  only) and lists `[0]`. With only `ROCR_VISIBLE_DEVICES` set, which native
  Windows ignores, the refusal says the index is not present on this host and
  names no mask.
- With `HIP_VISIBLE_DEVICES=3` set (an ordinal past the one adapter, which
  cannot be resolved; an empty value is treated the same way), `--gpu 7` is still refused: it is past the adapter count
  whatever the mask says, and the message says the mask could not be resolved.
  `--gpu 0` is below the count, so it is accepted with a `warning:` line saying
  the index was checked only against the GPU count, not the mask (so this
  starts a server; stop it afterwards).
- On a machine with an AMD adapter the ROCm runtime does not support beside a
  supported one, the Windows list counts both, so `--gpu 1` can still pass the
  check; `amd-smi list`, when it works, lowers the bound.

If neither the Windows adapter list nor `amd-smi` can be read, `--gpu 7` is used
unchecked and `rocm serve` prints a `warning:` line on stderr saying the index
was not checked. The automated scenario for the refusal is `serve-16` on the
Windows GPU lane.

Omit `--port` on the default loopback host to exercise automatic selection:

```powershell
rocm serve qwen --engine lemonade --device gpu_required --managed
```

Expected result:

- The command picks the first free port in `11435`-`11535` instead of failing
  or always landing on `11435`. On a machine where other runs share the network,
  `ROCM_CLI_SERVE_PORT_RANGE=FIRST-LAST` makes it scan that window instead.
- `rocm services` shows the launched service bound to the port it picked, and
  the deployment summary's endpoint matches it.

With that service still running, try to launch a service for a different
model pinned to the same port. (The same model and engine would be reported as
already running instead, since an equivalent live service is reused before any
port check.)

```powershell
rocm serve <a-different-model> --engine lemonade --device gpu_required --managed --port <the-port-above>
```

Expected result:

- The command refuses up front, naming the service already holding that port
  and how to free it (`rocm services stop <service-id> --yes`), without
  spawning an engine process or writing a new record.

The default command, without `--foreground` or `--verbose`, leaves the server
in the background. While it starts, the status line follows the engine: a
download percent, a load line, or a wait for the model to serve. A model that
is still loading after 45 seconds (the old wait, which piped output or a redirected stderr still
uses) keeps that line; it is not replaced by a finished "not ready yet"
summary. The wait fails with a non-zero exit only when the engine fails or
exits, a download percent below 100 stops for 3 minutes, the endpoint has not listed the model with no
engine log for 5 minutes, a load line stops changing for 5 minutes, or 30
minutes pass. When the endpoint answers, the
command prints the deployment summary and returns to the shell. If the wait
fails and the process is still up, the message names `rocm logs --service
<service-id>` and `rocm services stop <service-id> --yes`, and `rocm services`
still lists the server.

### Windows display driver check

On a Windows machine with an AMD GPU, check what the CLI says about the display
driver:

```powershell
rocm examine --verbose
rocm diagnose
rocm install driver
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,DriverDate
```

Expected result:

- `rocm examine --verbose` prints `driver_version` and `driver_date`. Both match the
  `DriverVersion` and `DriverDate` that the last command prints.
- With a driver dated before 27 July 2023 (`FIRST_HIP_SDK_FOR_WINDOWS` in
  [windows_driver.rs](../crates/rocm-core/src/windows_driver.rs)), `driver_age` says it is older than the
  first HIP SDK for Windows and that the minimum driver version is not
  established. `rocm diagnose` lists `fix-22-display-driver-old` with a WEAK
  score, and its advice is AMD's support page and a restart after the install.
  The date is only a floor: it cannot judge newer GPUs such as gfx120X,
  gfx1150 and gfx1151, which may need newer drivers.
- With a newer driver, `driver_age` says it is not older, and `rocm diagnose`
  does not list `fix-22-display-driver-old`.
- `rocm install driver` prints the same version and date, an `outdated:` verdict,
  and the fix id when the driver is old. Next to `outdated: no` it says the date
  cannot judge newer GPUs such as gfx120X, gfx1150 and gfx1151. It installs nothing and prints no
  execution commands.

Automated end-to-end scenarios (`examine-29`, `diagnose-41`, `driver-install-04`
and `driver-install-05`) cover the lines, the verdict and the "installs nothing"
promise on the Windows GPU lane with whatever driver that machine has. Only the
old-driver branch needs this manual check: it needs a machine whose display
driver is dated before 27 July 2023. The logic is also covered by unit tests.

### Named models and dashboard discovery

On Linux or WSL, repeat the serving and inference check with a non-default
registered model and with its explicit checkpoint:

```bash
rocm serve qwen-smoke --engine lemonade --managed --port 11435
# Stop the test-owned service before reusing its port.
rocm services stop <service-id> --yes
rocm serve unsloth/Qwen3-0.6B-GGUF:Q4_0 --engine lemonade --managed --port 11435
```

`rocm serve` returns to the shell once the server is ready. Background is the
default, and `--managed` is accepted as an explicit synonym. Only `--foreground`
or `--verbose` attach to the log stream. Use `rocm services` to find the service id.

For each run, confirm that the endpoint answers inference for the requested
model and that `rocm dash` shows the managed model. A startup announcement alone
is not proof of a working endpoint. Stop only the services created by this check.
Simple single-GGUF catalog entries can use direct serving on Linux; registered
entries needing extra files or model-specific options stay with the router, as
does a registered checkpoint that is not a plain `owner/repo:variant`, such as
one whose variant is `*`.
Explicit checkpoints require the selected GPU backend and must not fall back to
another backend or CPU when it is missing.

For the complex registered-model check, stop your previous test service and run:

```bash
rocm serve Qwen3.5-0.8B-GGUF --engine lemonade --managed --port 11435
```

This catalog entry needs both its GGUF checkpoint and projector file. Confirm
that inference identifies the requested model and the engine state records
`load_response.method` as `lemonade-cli`, not a packaged direct-server launch.
Stop that service with `rocm services stop <service-id> --yes` and confirm its
endpoint closes. The automated equivalent is the nightly GPU scenario
`serve-lemonade-complex-registered-inference` in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature).

For a simple registered name on Linux, such as `Qwen3-0.6B-GGUF`, the engine
state records `load_response.method` as `lemonade-packaged-llama-server` and a
non-CPU `backend_requested`. The automated equivalent is
`serve-lemonade-simple-registered-direct-route` in the same feature file.

For external discovery on Linux or WSL, use a separately running Lemonade server
with a loaded model. The embedded dashboard daemon probes `127.0.0.1:13305` by
default. For a non-default endpoint, set these fields in the CLI's `config.json`
(`~/.rocm/config.json`, or `config.json` in the directory named by
`ROCM_CLI_CONFIG_DIR`), preserving other configuration:

```json
{
  "dashboard": {
    "daemon": {
      "enable_lemonade": true,
      "lemonade_host": "127.0.0.1",
      "lemonade_port": 13305
    }
  }
}
```

Confirm the following through the dashboard and the external server:

- Each loaded model appears, without creating a managed service record.
- With multiple loaded models, throughput is unavailable because endpoint-level
  last-request statistics cannot be attributed safely. A managed direct
  `llama-server` also shows unavailable throughput when it has no Lemonade stats API.
- A managed Lemonade server that answers its health route with 401 or 403 (API
  key required) stays listed with its registry status, no throughput, and no
  repeating health warning. External discovery still warns on such a response.
- A shown rate is the most recent completed request's rate and does not decay
  while the server is idle. The Instances table shows the legend `Lemonade: last req
  tok/s, not live` and the instance detail reads `last req: <rate>`
  instead of `gen: <rate>`; a managed Lemonade row in the Services overlay reads
  `req <rate>` instead of `gen <rate>` under the same legend, and its quick preview
  reads `last req <rate>`. A vLLM row shows neither. The row's tok/W shows `—`,
  not an efficiency computed from that rate. With only an idle Lemonade server
  loaded, the Home and Observe tok/s and tok/W heroes show no throughput instead
  of repeating that rate. At 80 columns the legend, the instance detail's freshness
  line and the empty Instances state are all still readable.
- The engine pane distinguishes managed installation from external availability,
  even when GPU telemetry is unavailable. It reads the managed-runtime status once,
  when the dashboard starts. After you install Lemonade from the Engines overlay,
  restart the dashboard to see the new status. When the status cannot be read, the
  pane says "unknown, run `rocm engines list`", and that command prints each
  engine's detect result.
- Unloading a model removes it from the running-model list; reloading restores it.
  A healthy but unloaded server does not claim a running model.
- In Observe, open Services with `s`. External models are not managed-service
  targets. With only external models, the list reports no managed services;
  pressing `s` or `r` stages no approval and starts no job. Close the list with
  Escape and confirm the external endpoint is still reachable.
- Closing the dashboard also leaves the external server reachable.
- Setting `enable_lemonade` to `false` disables external discovery on the next
  embedded-daemon launch; managed service records remain visible.

Native Windows runs no embedded daemon, so it has no external discovery. These
dashboard checks apply to Linux and WSL, not the native Windows CLI.

## 4. Local Server Records

After a managed or foreground serve attempt, inspect local server records:

```powershell
rocm services
rocm services list --all
rocm services logs <service-id>
rocm services logs <service-id> --follow
rocm serve <model> --wait   # waits past 45s and returns once the server answers or its engine gives up (also for a matching server still starting; an already-serving one returns at once)
```

Expected result:

- `rocm services` lists only living local servers, but its `Status:` line
  counts the whole registry, so a failed or stopped record is counted as
  `N not running` even though no row for it is shown.
- When such records exist, `rocm services` ends with a `Past attempts:` block
  giving their count and three runnable commands: `See them: rocm services list
  --all`, `Read the newest: rocm services logs <service-id>` (with the id of the
  newest record that is no longer running) and `Reclaim the space: rocm services
  prune`. Paste the `Read the newest:` line as-is and confirm it opens the logs
  for that attempt.
- On a machine that has never served, `rocm services` prints no `Past attempts:`
  block at all.
- `rocm services list --all` shows saved history, including the failed or
  stopped attempts the default view hides.
- `rocm services logs <service-id> --follow` prints the recent output, then new
  output as it arrives (a download bar redraws on one terminal row), and returns
  by itself with `Service <id> is <status>; stopped following.` once the server
  stops (exit non-zero if it ended `failed`), with a `Service <id> is ready.`
  line when it finishes starting; Ctrl-C ends the follow and the server keeps running.
  On a terminal, a `Ctrl-C stops following, the server keeps running. Following <id>` line stays on the
  row directly under the newest output (and under the download bar) as the log
  grows; piped, stdout carries only the log text and the hint (once), ready and
  stopped-following lines go to stderr. A server already `failed` when the follow
  starts also exits non-zero.
- `rocm serve <model> --wait` keeps waiting past 45 seconds and returns once the
  server answers or its engine gives up (vLLM and AIM: 5 minutes by default, override
  with `ROCM_CLI_VLLM_READY_TIMEOUT_SECS` / `ROCM_CLI_AIM_READY_TIMEOUT_SECS`). If the server is killed or stopped meanwhile, it exits non-zero
  with `the server exited before it became ready` and a `rocm logs --service`
  pointer, and the record shows `stopped`. A vLLM engine that logs a fatal error
  during startup (the lines are listed in
  [docs/vllm.md](vllm.md#fatal-engine-errors-during-startup)) gives up within seconds
  of that line, not at the timeout, tears down its server and records the
  failure. `--wait` checks that the server is still running on every poll, so
  it notices on its next poll rather than up to a further readiness pass. It
  names that log line instead of advising a longer timeout.
  A `--wait` on a server an earlier `rocm serve` launched names no cause when it dies
  and keeps the readiness-timeout advice.
  When the deployment summary is printed for such a launch, its heading and `status` row
  read `failed to start` instead of `not ready yet` and `starting`, it carries the same
  note, and it does not also say the server "may still be loading". A launch that ran out
  of GPU memory is framed the same way.
- The logs command shows the exact service failure or startup output.
- The log views tell an empty log from one they could not show, and each view
  reads its own files, so check each separately. In a Linux or WSL shell,
  `head -c 5000000 /dev/zero | tr '\0' x > <file>` makes a file that is one line
  of more than 4 MiB without a line break:
  - A server's log. Write that file over the log file named on the `Log file:`
    line of `rocm services logs <service-id>` (by default `services/<service-id>.log`
    under the data folder), then run `rocm services logs <service-id>` or
    `rocm logs --service <service-id>`: both print `Recent output: none shown;
    the newest line is longer than the 4 MiB a log view reads`, not `no output
    yet`. Truncate the file to nothing and both print `Recent output: no output
    yet` again.
  - The `rocm logs` browser, which does not read a server's log: it lists the
    activity log and the files under `logs/cli/` and `logs/tui/` in the data
    folder (the `Folder:` and `Command logs:` lines of `rocm logs` name them).
    Write that file to `logs/cli/probe.log` there, run `rocm logs`, and expect
    `command log probe.log: <no output shown from CLI action log: the newest line
    is longer than the 4 MiB a log view reads>` in the `Lines:` list, not `No logs
    found yet.`. The same file written over the activity log instead gives
    `Recent activity: none shown; the newest line is longer than the 4 MiB a log
    view reads`, not `no activity yet`.
  - `rocm comfyui logs`, which reads the saved ComfyUI logs from the `logs/`
    folder beside the install's `source/` folder under its runtime (where
    `start` and `install` write), and from `apps/comfyui/logs/` in the data
    folder too: write the file in the `logs/` folder beside `source/` and
    expect `No output shown: the newest line is longer than the 4 MiB a log
    view reads.`; an empty file there gives `The saved log is empty.`.
  - A stray byte that is not valid text in any of these logs shows the readable
    lines with a replacement character, not a `failed to read` line.
- The `service_logs` tool (`rocm mcp-call service_logs --arguments-json
  '{"service_id":"<service-id>","lines":50}'`) reads the same server log as
  `rocm services logs` and answers with one of three summaries: `has no log
  output yet` for an empty log, `has log output, but none is shown` with the same
  4 MiB clause for the over-long line above, or `Read the last N line(s)`. Its
  structured reply carries `lines` (the number returned, such as 3 for a
  three-line log), `lines_requested` (the 50 asked for) and
  `newest_line_exceeds_read_bound`.
- `rocm storage report` lists these records under `local server records` with
  the folder that holds them; no `rocm storage` command deletes them, and the
  row's note points at `rocm services prune` to reclaim the space.
- The assistant reads the same report without approval: `rocm mcp-call
  rocm_command --arguments-json '{"args":["storage","report"]}'` prints it in
  `structuredContent.stdout` (scenario `storage-02`).
- Stop and restart require explicit approval: `--yes` approves in advance, and
  at a terminal without it they ask `[y/N]` (default: no), naming the server:

```powershell
rocm services stop <service-id> --yes
rocm services restart <service-id> --yes
```

  At a terminal, run `rocm services stop <service-id>` with no flag and check
  that it asks `Stop local server ... [y/N]:`. Pressing Enter or `n` must print
  `nothing was stopped`, exit 0, and leave `rocm services list` showing the
  server; `y` stops it. Repeat for `rocm services restart <service-id>` (Enter
  or `n` prints `nothing was restarted`). With the output piped (into `cat`, or
  `more` on Windows), each must refuse with
  `requires --yes outside an interactive terminal`, a `Try:` line naming the
  command with `--yes`, and exit 1, leaving the server running.

`stop` prints `Local server stopped` only once every recorded process is
confirmed gone; otherwise it prints `Local server stop not confirmed` on stderr,
keeps the record and any endpoint key, and exits non-zero. It names each
process that, or a process under it, did not exit. It also names one that did
exit while a process under it may still be running (`not confirmed: process
<pid> (<role>) exited, but a process under it may still be running`, or on
Linux, for a stop that needed no `SIGKILL`, `... exited when asked to stop, but
not every process under it could be seen ...`): on Windows because taking the
processes under it down did not complete, and on Linux because they were not all
seen, the process table having been unreadable for the process or having kept
changing while it was read. On Linux a stop that had to escalate to `SIGKILL`
and did not see the tree whole prints the first of those two lines, as it does
on Windows. For an engine that ends its own process when asked to stop (vLLM)
the stop also reports `not confirmed: the engine's own stop ended its process,
but could not confirm that the processes under it are gone`, because by the time
the recorded processes are signalled the server's process is already gone.
Those Linux cases are hard to produce by hand: `service-stop-18` stages the
first, `service-stop-19` the second and `service-stop-20` the third, and the
unit tests in [proc_lifecycle.rs](../crates/rocm-core/src/proc_lifecycle.rs)
cover the stop itself. On Windows it names one that was already gone when that
step ran
with no other recorded process confirmed gone (`not confirmed: process <pid>
(<role>) was already gone when the processes under it were to be taken down`).
For one it could not verify, it names an operating-system command to check on
it. It never prints a `retry:` line.

`restart` starts the server again only once its stop has confirmed every
recorded process gone; otherwise it reports that and starts nothing. On the
default `127.0.0.1` host it then re-checks the port, and when nothing listens on
the port but it still cannot be bound it waits, printing
`waiting up to 75s for 127.0.0.1:<port>: nothing is listening on it, but it
cannot be bound yet` on stderr, before refusing it. That state needs a stopped
server whose listener did not set `SO_REUSEADDR`, so it is not reproduced by hand
here; the `runtime-lifecycle-12` scenario on the GPU lane exercises it.

On Windows the stop takes the engine's process tree down with the recorded
process (`taskkill /T /F`, which has to finish within the stop's grace period of
10 seconds, or the stop is not confirmed), and it checks the recorded process
against the creation time written when the server started, so a process that has
since taken the same PID is left alone and reported as `identity_mismatch`. A
process it cannot verify, on either platform, is not signalled and is named with
the check the host has: `ps -p <pid> -o pid,args` on Linux and WSL, and
`tasklist /FI "PID eq <pid>"` on Windows. There are two ways to be unverifiable:
the recorded start-time can no longer be read back from a running process, or
(Windows only) the PID cannot be queried at all, as for a live process the
account may not open. The text of `rocm services stop` does not list a per-process
outcome for the stopping process itself; the JSON answer of the sandbox
`stop_server` tool does, in `pid_outcomes`, as `self` (never signalled, counted
as stopped).

**An engine that dies at startup.** On Windows and Linux alike, a managed
engine that exits within its first 200 ms fails `rocm serve --managed`
instead of reporting a server that is still starting.
To see it without a broken engine, build the CLI with its test hooks and arm
the scripted death, which makes the spawned engine reject its arguments:

```powershell
cargo build -p rocm --features e2e-test-hooks
$env:ROCM_E2E_MANAGED_ENGINE_STARTUP_FAILURE = "1"
./target/debug/rocm serve qwen --engine lemonade --managed
./target/debug/rocm services list --all
```

Expected result:

- The serve exits non-zero with `managed engine exited immediately with status
  ...; inspect <log path>`, where `<log path>` is the service's own log, plus a
  tail of that log when the engine wrote anything to it. On Windows the status
  is the engine's exit code too.
- `rocm services list --all` shows the attempt as `stopped`. Running the same
  `rocm serve` again fails again with the same `managed engine exited
  immediately ...` error, rather than reporting the earlier attempt as already
  running, and `rocm services list --all` then shows two `stopped` records.
- An engine that dies later than that — while loading its runtime or model —
  is not caught by this check; the serve then waits for readiness and reports
  the service as still starting, as before.

Unset the variable afterwards; a build without `--features e2e-test-hooks`
ignores it.

To see the stop-during-start case, run `rocm serve <model> --managed` in one
terminal and, while it is still waiting for the server, `rocm services stop
<service-id> --yes` from another. The serve exits non-zero with an error that
begins "a stop was requested for managed service `<service-id>` while it was
starting". Which advice follows depends on how far the stop has got:

- If the stop has finished, the record reads `stopped`, `rocm services list
  --all` shows the service as `stopped`, and the error ends "start it again with
  `rocm serve`".
- If the stop is still running (it can take tens of seconds), the record still
  reads as live (`starting`, `running` or `ready`), and a new `rocm serve` for
  the same model would reuse the service being stopped. The error then names
  `rocm services stop <service-id> --yes` to run first. It waits for the
  processes; once it reports the service stopped, `rocm services list --all`
  shows `stopped` and `rocm serve` launches anew. A stop that cannot confirm the
  processes gone says so and leaves the service live.

This is the usual result, not a certain one: the launch reads the record and
writes its readiness verdict as two separate steps, and a stop takes no lock on
the record, so a stop that lands between the two is overwritten by the verdict
and the serve reports the server as it found it.

#### Windows host check

The `windows-debug` job runs the workspace unit tests, which include two
`#[cfg(windows)]` tests in `proc_lifecycle.rs` that stop a real `ping` process
through the PID hold, the creation-time read and the System32 `taskkill`. It does
not run any scenario, and nothing there stages the unrun parts: the end-to-end
tree kill of a parent with a child (`service-stop-07`), a real unopenable
process (the `OpenProcess` failure codes), and `taskkill` exiting 128 or failing
or stalling. None of these has been run on a Windows host, and no Windows result
is claimed. On a Windows host with a `--features rocm/e2e-test-hooks` debug
build and `ROCM_CLI_BINARY` set, run the scenarios that apply to Windows:
`cargo test -p e2e-cucumber --test e2e -- -n "service-stop-0[178]"` (`-01`
plants PID 0, `-07` is Windows-only, `-08` runs on every OS) and
`cargo test -p e2e-cucumber --test e2e -- -n "service-unqueryable-01"`, and
record the result. Do not select `service-stop-02` to `-06` or
`service-unqueryable-02`: they are Linux-only (they need `sleep` or `/proc`),
and `-n` bypasses the harness's OS filter, so they would fail for want of the
platform rather than for any defect.

#### A record that stays unverified

If the server is gone but its recorded PID has been taken by a process this
account cannot open, `rocm` cannot tell the two apart, and it treats that as
possibly running, which is the safe direction: the record never reconciles to
`stopped`, `rocm services remove` and `rocm services prune` refuse it, and
`rocm services stop` keeps reporting `unverified`. To clear it:

1. Run the check command the stop printed. If the process is this server's, end it
   yourself (from an elevated prompt if the account may not), then run
   `rocm services`; the record reconciles and its endpoint key is dropped.
2. If it is an unrelated process, run `rocm services remove <service-id> --force
   --yes`. The refusal of a plain `remove` names exactly this command. `--force`
   applies only when a stop was requested (the stop that reported `unverified`
   did that), no recorded process is confirmed running, and at least one could
   not be queried; a process `rocm` can see running is never forced past. The
   command says which process could not be queried and that, if it is still
   running, it keeps running, and it deletes the record, its log, its engine
   state and its endpoint key. The server can no longer be restarted afterwards.
   `rocm services prune` has no `--force`: it leaves such a record alone and lists it
   under `Left alone` with this exact command.
   If the record still reads `ready` and nobody has run `rocm services stop` on it,
   `--force` is refused and the refusal names that stop first; run it (it reports
   the process unverified and records the request), then the forced removal. This is
   the intended order, not a gap: `--force` never removes a record nobody tried to stop.

The rest of this section needs a **vLLM** server running, on Linux or WSL, and
two runtimes to move it between. Nothing earlier in this document sets either
up: section 3 serves Lemonade and then stops it on each of its branches, the
block just above stops whatever was left, and section 2 leaves one runtime.

**Get two distinct runtime keys.** A wheel runtime key is built from the
channel, the version and a fingerprint of the exact packages installed, in the
shape `release-wheel-multi-arch-<version>-<hash>`; `--prefix` is not part of it.
A second `rocm install sdk` with the same options therefore resolves to the same
key and replaces the first runtime instead of adding one. Change something that
is part of the package set. `--devel` does that: per its help text, passing it
over a plain install of the same version creates a second side-by-side runtime
and activates it. Leave `--prefix` off so the new runtime gets its own managed
folder rather than reusing section 2's:

```powershell
rocm install sdk --channel release --format wheel --devel --approve-replacing-active-default
rocm runtimes list
```

If section 2's runtime was itself installed with `--devel`, drop `--devel` here
and pass `--version <other-version>` instead, using a version the release
channel publishes. `rocm runtimes list` must now show two keys. Call the one
section 2 left `<runtime_key_a>` and the new one `<runtime_key_b>`, copied as
printed.

**Install vLLM into each runtime.** vLLM is installed per runtime, into that
runtime's own `engines` folder, so a runtime without it can neither serve nor
receive a moved server; skipping this makes the steps below fail early:

```bash
rocm engines install vllm --runtime-id <runtime_key_a> --yes
rocm engines install vllm --runtime-id <runtime_key_b> --yes
```

`--yes` approves the system-package installs vLLM needs (OpenMPI, libatomic and
libnuma), which can call `sudo`. `engines install` never asks for confirmation:
without `--yes`, a Linux host with root or passwordless `sudo` installs a
missing package anyway, and one that would need a password prints the commands
to run while the install continues. With `--yes`, a failed OpenMPI install is an
error; a failed libatomic or libnuma install only warns. On Windows these
installs are skipped. If the
`install sdk` report above already printed an `engine auto-install` block for
vLLM, that runtime has it; `--reinstall` is the flag that forces a reinstall
when the engine already exists.

`rocm engines list` runs an extension-import probe in the runtime's Python for an
installed vLLM (a vLLM with no known Python is not probed), which can take up to a
minute. If the vLLM wheel was built against a
different torch than the runtime's, the list shows `runtime: installed, not usable`
with the failing extension in the notes (the listing writes nothing, so on a host
where torch needs a compat shim that no launch has written yet it can still read
`ready`), and the vLLM engine process
exits before starting vLLM. `rocm serve` then reports the server as not ready, and
`rocm logs` for the service shows why, rather than failing during engine start-up.

**Start from runtime A.** Make it the active runtime and start a server on it.
`--runtime-id` names the runtime explicitly, so the server's recorded runtime
does not depend on any saved engine preference:

```bash
rocm runtimes activate <runtime_key_a>
rocm serve Qwen/Qwen3.5-4B --engine vllm --device gpu_required --managed --runtime-id <runtime_key_a>
rocm services
```

`rocm services` must list it as running before you go on; note its service id.
Re-running section 3's Lemonade command instead does not work here: Lemonade
brings its own runtime and is deliberately never counted by the reconciler, so
every step below would report `services_on_previous_runtime: 0`, print no
`note:` line to read the next command from, and verify nothing.

Switching runtimes does not move a server that is already running. Activate
runtime B without the restart flag and read what the report says about the
server you just started:

```powershell
rocm services
rocm runtimes activate <runtime_key_b>
```

The server keeps serving on the runtime it started with, so the report must
read `services_on_previous_runtime: 1` and name it with
`recorded_runtime=<runtime_key_a>`. Move it with the command the report's own
note gives you — which is a second `activate` of the key that is *already*
active:

```powershell
rocm runtimes activate <runtime_key_b> --restart-services --yes
rocm runtimes list
```

That report must read `services_restarted: 1` (or, if the server had not
answered an inference request within the 45-second wait,
`services_restarted_not_yet_serving: 1`; see `rocm services logs <service-id>`)
and `changed_from_runtime_key: <unchanged>`.

Run these in this order. Each step sets up the next, and a step run against a
runtime the server is already recorded on has nothing to move: the reconciler
only restarts servers whose recorded runtime differs from the one being
activated, so it would report `services_on_previous_runtime: 0`, print no
`services_restarted:` line, and verify nothing.

That second command is the no-op-activation case on purpose: it moves the
servers without moving the runtime, and it must leave the rollback target
alone. `rocm runtimes list` must still show one afterwards — an activation that
cleared it would break the `next step: if this causes problems, run rocm
runtimes rollback` line printed directly beneath the note.

Now the server is recorded on `<runtime_key_b>`, so rolling back is a real
switch away from it and exercises the same restart path from the other command.
It restarts the server onto `<runtime_key_a>`, which is why that runtime needed
vLLM too:

```powershell
rocm runtimes rollback --restart-services --yes
```

Expected result:

- The activation report counts the running servers left on the previous runtime
  under `services_on_previous_runtime: <n>` and names each one as
  `- <service-id> engine=<engine> recorded_runtime=<runtime_key>`, then says
  they keep serving on their recorded runtime until they are restarted, naming
  `rocm runtimes activate <runtime_key> --restart-services --yes` as the way to
  move them.
- A Lemonade server is never counted, because that engine brings its own
  runtime: with only Lemonade serving, the count stays
  `services_on_previous_runtime: 0`. That is why the steps above start a vLLM
  server — it is what makes the count non-zero. A server started with `--env-id`
  is counted just like any
  other: the `env_id` recorded in the service record is not a pin and does not
  exempt it from `services_on_previous_runtime`.
- A running server whose record names no runtime is counted apart, under
  `services_with_unrecorded_runtime:`.
- Re-activating the already-active runtime with `--restart-services --yes`
  stops and respawns each counted server onto it, listing them under
  `services_restarted: <n>` and dropping them from
  `services_on_previous_runtime`, while `rocm runtimes list` still marks the
  same rollback target as before.
- The rollback switches back and restarts each counted server onto the runtime
  it restored, listing them under `services_restarted: <n>`; `rocm services`
  shows them running again.
- A server that fails to restart is named under
  `services_restart_failed: <n>`, its record is put back on the runtime it last
  ran on, and the command exits with an error instead of reporting success. The
  error names the servers read back as stopped separately from the ones read
  back as still live: a stopped one shows as stopped in `rocm services` and
  drops out of `services_on_previous_runtime`, while a live one keeps serving
  and stays counted there. These steps can only produce the stopped branch —
  the live branch needs a running server bound to a public host whose endpoint
  key is gone, which nothing here creates, and it is covered by the unit tests.
  Verify the stopped branch against `rocm services`.

Then delete a record you no longer want. Removal is destructive and cannot be
undone, so read the log first:

```powershell
rocm services logs <service-id>
rocm services remove <service-id> --yes
rocm services prune --dry-run
rocm services prune --dry-run --any-age
rocm services prune --yes --any-age
rocm services prune --any-age --older-than-hours 0
```

Expected result:

- `rocm services remove` on a *running* server fails and tells you to run
  `rocm services stop <service-id> --yes` first; nothing is deleted.
- Without `--yes` both commands fail and print the command to repeat.
- After a successful removal, `rocm services list --all` no longer lists the
  record, `rocm services logs <service-id>` fails, and all of
  `<data>/services/<service-id>.json`, `<data>/services/<service-id>.log`,
  `<data>/engines/<engine>/state/<service-id>.json`, any
  `<data>/services/<service-id>.endpoint-key`, and any
  `<data>/services/<service-id>.endpoint-key.tmp-<pid>-<millis>-<n>` (a copy
  of the key an interrupted save left behind) are gone; the summary's
  `files removed:` count includes that copy.
- `<data>/services/launch.lock` is untouched — it is shared by every launch.
- `rocm services prune --dry-run` prints the plan and removes nothing. (It still
  refreshes each record against the real processes, so a record whose server has
  since died can have its status corrected on disk; nothing is deleted.)
- `rocm services prune` leaves running servers alone and says how many it
  skipped, and also removes leftover engine state files, logs, endpoint keys
  and interrupted-save key copies whose record is gone.
- With no age argument, a record written in the last 24 hours is left alone, and
  the output both counts it ("too recent, kept: 1") and names the flag to
  include it: `rocm services prune --any-age --yes`.
- `--any-age` then removes that same record. `--older-than-hours 0` is the
  equivalent long form.
- `--any-age` together with `--older-than-hours` is rejected by the argument
  parser rather than one of them silently winning.
- A record whose server died long ago but has not been listed since is still
  removed by a plain `rocm services prune --yes`: age is read from the record
  file as it was before the command refreshed it, not after.
- A prune running during a launch does not delete the starting server's endpoint
  key. `rocm serve` writes `<data>/services/<id>.endpoint-key` before it writes
  `<id>.json`, and `prune` waits on the shared `<data>/services/launch.lock` that
  `serve` holds across both writes. Start `rocm serve --managed ...` and, while
  it is still coming up, run `rocm services prune --any-age --yes` from a second
  shell: the prune shows `Waiting for a launch already under way…` on a terminal
  and blocks until the launch has published its record — as long as that takes,
  with no timeout — then leaves that service's key and record alone (reporting it
  under "still running, left alone") while still removing every other non-running
  record. `--dry-run` waits in exactly the same way. Run in the other order, a
  `serve` started while a prune is scanning waits for the prune instead — the
  same lock, the same cost, in the other direction.
- `rocm services prune --dry-run` on a machine that has never served creates
  `<data>/services/` and an empty `launch.lock` (the lock the wait above needs),
  and reports that nothing would be removed. That is the only thing a preview
  writes.

With a model still managed-serving (`rocm serve --managed ...`), open the
dashboard or the pre-dashboard launcher and press `q` (or the Esc menu's
`Quit` row, or `/quit` from chat):

```powershell
rocm dash
rocm
```

Expected result:

- A prompt appears naming the serving model and warning that it may
  still be running in the background after you quit, with the real
  `rocm services stop <service-id> --yes` command (the actual id, not a
  placeholder) to stop it first. On Windows the dashboard has no
  `rocmdashd` unix socket, so it reads the same managed-service registry the
  launcher does: the prompt names the model there too. Within the first
  second after `rocm serve` registers a service, before the dashboard's next
  registry read, it may show the stop command and id without the model's name.
- From the dashboard (not the launcher), the prompt also offers `s`: pressing
  it closes the prompt and opens the Services overlay, pre-focused on the
  serving model, so you can stop it there through the overlay's own
  approval+job flow, on Windows too. The offer appears once the dashboard
  lists the service as managed; for a service started a moment earlier it is
  absent and the printed stop command is the way to stop it. The launcher's
  copy of the prompt does not show this hint or respond to `s` — it has no
  live Services overlay to jump to.
- Declining (`n`/Esc) returns to where you were — the dashboard, or the
  launcher's own front door, whichever you pressed `q` from. Any plain modal
  that was open when you pressed `q` (the Esc menu, Options, Detail, Theme
  Picker, Help, …) is closed along with the prompt, not restored. A manager
  overlay (Services, the Serve wizard, …) can never be the thing that was
  open in this state at all: its own `q` is consumed by that overlay first, so
  the prompt only ever opens with none of them open. For most overlays that `q`
  closes them outright; on the Serve wizard's console for a launch that is
  still starting, it opens that wizard's own "leave the running serve?"
  confirmation instead, and only answering `y` there leaves — so reaching this
  quit prompt from it takes one extra keystroke.
- In a short window (shrink the terminal to roughly twelve rows before
  pressing `q`) the prompt still names the model and still shows the
  `rocm services stop <service-id> --yes` line under it. It used to paint the
  `— stop it first:` bullet and cut the command on the row directly beneath,
  with nothing on screen saying anything had been dropped. Where the body is
  longer than even a full-height prompt can hold — several models serving at
  once — the row under the buttons reads `More to read: PgUp/PgDn scroll ·
  Home/End jump · row N of M`, and those keys move the text without answering
  the prompt: only `y`/`n`/Enter/Esc decide it.
- Confirming (`y`/Enter) exits immediately, and `rocm services list --all`
  afterward still shows the model as `ready`/`running` — quitting never
  stops it.
- With nothing being served, `q` exits immediately with no prompt, same as
  before this behavior existed.

Now reach the same dashboard FROM the launcher instead (`rocm` → `Open full
dashboard →`), with the same model still managed-serving, and press `q` inside
that escalated session:

Expected result:

- No prompt appears here — this inner session's own `q` returns straight to
  the launcher's front-door menu. The launcher's own `q` (pressed again, at
  that menu) is what asks "May still be serving — quit anyway?", with a fresh,
  on-disk read of the registry backing that decision. Approving it there is
  what actually exits the process. Seeing the prompt twice for one quit
  decision — once inside the dashboard, once more at the launcher, with the
  first one's "yes" not actually exiting anything — is the bug this fixes
  (issue #145).

#### Endpoint key permissions

A server's API key file must be readable by the user who started it and nobody
else. On Linux, serve with a key and check the file's mode:

```bash
rocm serve <model> --managed --require-api-key
stat -c '%a %U' <data>/services/<service-id>.endpoint-key
```

Expected result: `600` and your user name.

On native Windows a key-protected `rocm serve` has no engine that can run
behind it: Lemonade refuses a key-protected bind there, vLLM does not run
natively, and `--engine aim` stores the key but its server then cannot
start, because rocm-cli supports AIM GPU passthrough only on Linux and WSL and
AIM serves only on a GPU. (What happens to that service's key file when the
launch fails has not been verified on a Windows host.) Check instead
`rocm remote serve <machine> <model>`, which stores its session key with the
same owner-only file. From PowerShell, after it reports the endpoint:

```powershell
icacls <data>\remote-sessions\<session-id>.endpoint-key
```

Expected result: exactly one entry, for your own account, with `(F)` and no
`(I)` (inherited) flag — no `Administrators`, `SYSTEM`, `Users` or
`Authenticated Users` entry, even when `<data>` is a folder those can read.

#### Remote session records

`rocm remote` keeps one record per session under `<data>/remote-sessions/`.
These checks need no second machine. On Linux, after any `rocm remote serve`
(or with a record copied in by hand), check the directory's mode:

```bash
stat -c '%a %U' <data>/remote-sessions
```

Expected result: `700` and your user name.

Then make a record unusable and list the sessions. Copy a record aside first;
these steps edit it:

```bash
cp <data>/remote-sessions/<session-id>.json /tmp/record.json
sed -i 's/"remote_cli": *"[^"]*"/"remote_cli": "rocm; true #"/' \
  <data>/remote-sessions/<session-id>.json
rocm remote status
rocm remote stop <session-id>
```

Expected result:

- `status` prints `warning: ignoring a remote session record: refusing to act
  on <path>: remote session names an unexpected remote CLI "rocm; true #"`,
  with the remedy to set `"remote_cli"` back to `"rocm"` or
  `"$HOME/.local/bin/rocm"`. It does not say `No remote sessions have been
  started`; it says `1 remote session record(s) were refused` and that the
  machine may still be serving a model. It exits 0 (scenario `remote-17`).
- `stop` names the same record, exits non-zero and leaves the file in place
  (scenario `remote-18`).
- Following the remedy (set `"remote_cli"` back, or restore the copy) makes
  `status` list the session again.
- With a second record for the same machine on another port, `rocm remote stop
  <short machine name>` and `rocm remote stop <full peer name>` are refused as
  matching the refused record too, and stop nothing (scenarios `remote-21`,
  `remote-22`).
- Renaming the record to another session's name, or replacing it with a FIFO
  (`mkfifo <data>/remote-sessions/x.json`), makes `status` refuse it and
  return at once rather than hang.
- Run as root with `sudo -E rocm remote status`, the records are refused as
  owned by another user, with advice to run `rocm remote` as that user.

The assistant's `rocm_command` tool has to be approved before it runs `rocm
remote doctor`, which opens an ssh session to a machine the model named. Without
a model, the hidden `mcp-call` entry point makes the same call:

```bash
rocm mcp-call rocm_command --arguments-json '{"args":["remote","doctor","<machine>"]}'
```

Expected result: the call exits non-zero, saying it must be rerun with
`--allow-mutation` only after explicit user approval (scenario `remote-23`); in
the chat it is an approval card instead. No ssh session is opened to
`<machine>`: `pgrep -a ssh` shows none while the call runs. `rocm remote
targets` and `rocm remote status` are not run by the chat or dashboard
assistant yet and are refused there as unsupported. `rocmd`'s `rocm_command`
tool is a separate surface with no such executor, and it still runs both as
read-only calls.

### 4a. Dashboard Doctor Report

On a machine whose hardware `rocm diagnose --report` can describe (see
`rocm diagnose --report --json` for what it says on yours), open the dashboard
and go to the Observe tab, then press `d` to open the Diagnose screen:

```powershell
rocm dash
```

Expected result:

- The Diagnose card ends with `Prepare a Doctor report (p). It is shown first,
  and nothing is sent.` The footer reads `Enter/r run · p report · Esc close`.
  There is no send hint yet.
- `p` runs the read-only preview (`rocm diagnose --report --json`) in a console
  and prints the report. Press Enter or Esc to dismiss the console.
- If the CLI prepared a report, the card now says `A report is ready` and the
  footer adds `s review & send`. If the CLI refused (hardware that is not on the
  published list, an unreadable architecture, a WSL host), the card shows the
  CLI's own explanation, says no report was prepared, and the footer has no
  `s review & send`. Pressing `s` then does nothing.
- `s` does not send. It opens a review dialog titled `Report this diagnosis`
  that shows the full report, and `Deny` is the selected button. Its second
  line, above the report, says the mail goes from your own mail account and
  carries your address, so that is on screen before you approve, without
  scrolling. Check that nothing else happened: no mail client opened and no job
  started.
- In the dialog, PgUp and PgDn scroll one page, Home and End jump to the top and
  the bottom. A muted `More to read` line with the row position appears only
  while the report is longer than the dialog. Up and Down do not scroll.
- Decline with `n`, Esc, `q`, or Enter on `Deny`. The dialog closes, no mail
  client opens, and the report is still ready: press `s` to review it again.
- Approve with `y` (or Tab to `Approve`, then Enter). Only now does the
  dashboard run `rocm diagnose --report --send`, which opens a prefilled mail in
  your mail client, or on a machine with no mail client prints the address and
  the link. The mail is not sent until you send it from the mail client. The
  send examines the machine again, so the mail can differ slightly from the
  preview if the machine changed in between. In the console, the line straight
  under the report says the mail goes from your own mail account and carries
  your address, and that the report itself names no user, host, or file path.
  Check that the report above it bears that out.

On an 80x24 terminal, repeat the steps up to the dialog: the card shows the
outcome (report ready or refusal) without scrolling. From the bare `rocm`
launcher's Diagnose & fix entry, `rocm examine --verbose` starts at once and `p` is
ignored until it finishes.

From the CLI, `ROCM_NO_BROWSER=1 rocm diagnose --report --send` prints the
address and link instead of opening a mail client; check that the subject
carries no field the report body does not. On a machine with a partial ROCm
install whose version cannot be read, check that the report says
`"rocm": "unknown"` and not `"none"`, which means absent: the two are easy to
merge by accident and a count cannot tell them apart afterwards. Check that
`--send` is refused together with `--json`, which is for scripts and must not
start a mail client (diagnose-31 covers `--send` without `--report`).

### 4b. Dashboard Live GPU/CPU/Memory On Windows

On a native Windows machine with an AMD GPU (no `rocmdashd` socket exists
there, so the dashboard collects in-process):

```powershell
rocm dash
```

Expected result:

- Within a few seconds the Home tab shows live CPU and memory figures and a
  GPU card with utilization and VRAM, updating about once a second. Until the
  first reading arrives the GPU area shows a "Detecting GPU…" placeholder
  rather than 0.0%.
- On a host with exactly one real display adapter, VRAM total, temperature,
  power and clock are filled in when the AMD driver's `amdadlx64.dll` is
  present. With more than one adapter (for example a hybrid laptop) VRAM
  total stays unmeasured and shows `—` in the Home hero and in the GPU wall
  sidebar, never `0.0%`.
- The hero's `T/S` row reads `—`, never `0` or `-0`: a managed server is
  listed with no throughput telemetry behind it, so no rate is ever measured
  there.
- With a managed server running (`rocm serve`, then `rocm services list`
  showing it `ready`), the Home tab's `Running` count, the Serving tab's
  `Running now` list and the Observe tab list that server within a few seconds
  of `rocm dash` opening, not "Nothing running". After `rocm services stop`
  it drops off within a few seconds. Its throughput stays unmeasured.
- Utilization rises under GPU load (run a Lemonade or ComfyUI job) and falls
  back when it ends.
- Hiding `amdadlx64.dll` (for example on a non-AMD GPU host) leaves
  utilization and VRAM usage working and temperature/power/clock at their
  unmeasured values, with no crash.
- Leave the dashboard open for at least 30 minutes on an AMD host with the
  driver's `amdadlx64.dll` present. It must keep running and keep updating
  temperature, power and clock. ADLX is initialised once for the whole
  session; initialising it on every tick made the driver's `atiadlxx.dll`
  abort the process (exit code `0xC0000409`) with no message. If the
  dashboard still exits silently, Event Viewer > Windows Logs > Application
  shows an `Application Error` entry for `rocm.exe` naming the faulting
  module and offset.
- No other output of this section needs a daemon: `rocm dash` must not report
  a failed daemon connection.

### 4c. Dashboard Hero In A Short Terminal

**Any platform.** The hero's row dropping is terminal layout, not a
Windows-specific path, so this reproduces on Linux and WSL too.

Open a terminal about 22 to 24 rows tall — the VS Code panel is one — and
run:

```
rocm dash
```

Expected result:

- The hero still shows utilization, VRAM, temperature and power. It never
  renders as an empty box with only its "Node throughput · …" title.
- As the terminal gets shorter the hero loses rows from the bottom only: the
  held legend first, then `T/S`. Enlarging it brings them back.
- With a model served whose figures are a scrape window old, the `*` held
  marker and the `* = held (prior scrape window)` legend explaining it appear
  and disappear **together** as the terminal is resized. A `*` on a reading
  with no legend anywhere on screen is a bug; so is the legend with nothing
  marked.
- The Hardware tab's GPU header has no room for a legend, so it spells the
  same condition out: `eff 0.50 tok/W (held)`. It sits right after the GPU
  count, so on an 80-column terminal the partition and VRAM text clips before
  it does. A held figure that shows no `(held)` there is a bug.

  Check this one by **starting tall and shrinking**, not at the 22-to-24 rows
  above. The legend is the first row the hero drops, and the marker is gated on
  the legend fitting — so at 22 to 24 rows neither is on screen and there is
  nothing to compare. Start around 30 rows, confirm both are present, then
  shrink past the drop and confirm both go at once.

### 4d. Dashboard Chat Request Timeout

The first chat message to a local model reads the whole system prompt and tool
list, which can take tens of seconds on modest hardware. With a model served by
`rocm serve`, open the dashboard chat and send a message:

```powershell
rocm dash
```

Expected result:

- A first message that needs 20 to 60 seconds to answer is answered, not cut off.
- To see the timeout itself, shorten the wait and send a message the model cannot
  answer in time:

  ```powershell
  $env:ROCM_DASH_CHAT_TIMEOUT_SECS = "5"
  rocm dash
  ```

  The turn ends with `request timed out after 5s (set ROCM_DASH_CHAT_TIMEOUT_SECS
  to allow longer)`.
- An unusable value (`0`, `abc`, `99999`) keeps the 2 minute default instead of
  disabling the wait. Clear the override with
  `Remove-Item Env:ROCM_DASH_CHAT_TIMEOUT_SECS` afterwards.

### 4e. Two Dashboards At Once

**Linux or WSL only.** There is no daemon socket on Windows.

Open two terminals and run `rocm dash` in each, the first one first. Then quit
the first dashboard with `q`.

Expected result:

- Both headers read `connected · <host> · rocm daemon <version>` while both
  are open (widen the terminal if the header is cut off before it).
- After the first dashboard quits, the second one's header may read
  `disconnected` for a moment, then reads `connected · ... · rocm daemon` again
  within a few seconds, and its figures keep updating. A second dashboard that
  stays `disconnected` is the bug this checks for.
- Expected costs of the hand-off, not bugs: the second dashboard's GPU
  figures can stay empty for a while after it reconnects -- up to about 15
  seconds, the daemon's 5 s `amd-smi` detection limit plus its 10 s limit on
  the first system query -- because the daemon that took over detects the GPU
  from scratch. Its charts keep the history they had: the new daemon starts
  with nothing to replay, so nothing is added twice. Its benchmark list is
  rebuilt from the benchmark CSV, so each row appears once. A dashboard opened
  after the hand-off gets only what the new daemon has recorded since it took
  over (it keeps the last 30 snapshots, about 30 seconds). `rocm dash` records
  sessions unless the session file cannot be opened (then it logs a warning
  and records nothing), so the daemon that took over starts a new
  `session-*.ndjson` file in `telemetry` under the data directory.
- Not part of the hand-off, a known issue: a dashboard that reconnects to the
  *same* daemon gets that daemon's up to 30 most recent snapshots replayed and
  appends them, so a few recent chart points can appear twice.
- The same holds when the first dashboard is killed instead of quit
  (`kill -9 <pid>` from a third terminal).
- Quitting the second dashboard as well leaves no `rocmdashd.sock` in the
  socket directory (`$XDG_RUNTIME_DIR` when it is set); the
  `rocmdashd.sock.lock` file beside it is expected to stay.
- Opening a dashboard while a regular file sits at the socket path leaves the
  file in place; the dashboard opens at once (it does not wait for a daemon
  that has already failed) and the header reads `disconnected`. After
  quitting, `rocm dash` prints, below the restored terminal, that its
  telemetry daemon could not start because that path is not a socket (with
  the number of failed attempts in a row, when it has retried), and names the
  log directory (`logs` under the data directory: `~/.rocm/logs`, unless
  `ROCM_CLI_DATA_DIR` is set or `config.json` records a managed root, which
  then holds the data directory), whose `rocm-cli.log.<date>` files hold one
  warning per failed attempt. With `RUST_LOG`
  set to drop warnings, the line about the log is left out. Opened from the
  bare `rocm` launcher instead, the dashboard writes the same lines to the
  main screen once it has restored the terminal, and the launcher then
  switches back to its own alternate screen, a separate buffer, so the lines
  are seen when the launcher itself exits.
- The same report is printed when that dashboard is ended with Ctrl-C instead
  of quit (exit code 130), or with `kill -INT` or `kill -TERM` from another
  terminal (130 or 143): the terminal is restored first and the lines follow
  it. A crash of the dashboard's own supervision of its telemetry daemon is
  not reported on these exits; it is still in the client log, which the
  supervising task writes as it crashes (`spawn_logging_panic` in
  [dash_daemon.rs](../apps/rocm/src/dash_daemon.rs)).
- A daemon that served and then stopped is reported after quitting as having
  *stopped serving* rather than as unable to start. To see it, give a single
  dashboard a throwaway socket directory of your own rather than your real
  `$XDG_RUNTIME_DIR`: `d=$(mktemp -d)`, then `XDG_RUNTIME_DIR=$d rocm dash`;
  from another terminal run `chmod 000 "$d"`, wait about 15 seconds, quit the
  dashboard, then `chmod 700 "$d"` and `rm -r "$d"` (the socket and its lock
  stay behind: a daemon removes its socket only while it can still see it is
  its own). Do not run this as root, which `chmod 000` does not stop. Nothing is
  reported when, by the time the dashboard closes, another dashboard's daemon
  serves the socket -- except a crash of the dashboard's own supervision of
  its telemetry daemon, which is always reported when the dashboard is quit
  (on Ctrl-C or a signal it is only logged; see the bullet above).
- A `unix:` socket path set in `dashboard.tui.connect` in `config.json` has
  its directory restricted to mode `0700` when you own that directory and it
  is not sticky (a sticky one such as `/tmp` keeps its mode), so point it at
  a dedicated directory, not `$HOME` or one you share. To see it:
  `d=$(mktemp -d); chmod 755 "$d"`, set `dashboard.tui.connect` to
  `unix:$d/rocmdashd.sock` (with `$d` expanded), open and quit `rocm dash`,
  then `stat -c %a "$d"` prints `700` and the day's `rocm-cli.log.<date>`
  file holds one `restricted socket directory to mode 0700` line naming `$d`
  and `from=0755`; opening it again adds no such line. Restore the setting
  and `rm -r "$d"` afterwards.

### 4f. An Attached Serve That Crashes (ROCMAI-541)

Check that a managed engine dying under `--verbose` is reported rather than
swallowed. This is the behavior that regressed on Windows, where the child's
output reached nothing, so run it there if you can.

```powershell
rocm serve <model> --verbose
```

Kill the engine from a second shell while the first is still streaming — on
Windows, end the `rocm` child running `__engine-serve-http` in Task Manager; on
Linux, `kill -9` the `supervisor_pid` that `rocm services list --all --json`
reports for the service (the text listing prints no pid).

Expected result:

- the first shell prints why it stopped, quoting the end of the service log —
  not a bare `server process exited`;
- it exits **non-zero** (`$LASTEXITCODE`, or `echo $?`);
- `rocm services list --all` shows the record as `failed`, and `rocm services
  logs <service-id>` ends with the engine's own error. Killing that process
  also kills the one that would write a `rocm:` note on how the server ended, so
  there is none here.

To see that note, serve with `--engine vllm` (Linux or WSL) and kill the vLLM
server itself, the child of that process, after it has reported ready. On Linux
that is the `engine_pid` that `rocm services list --all --json` reports for the
service. The log then ends with a line like `rocm: vLLM server (pid <pid>) ended
<n>s after it reported ready: signal: 9 (SIGKILL)`, and the record is `failed`.
Only vLLM writes it.

Then repeat, but stop it deliberately from the second shell with `rocm services
stop <service-id>` instead of killing it. That is the control: the attached
shell must exit **0** and report a stop rather than a crash. The log carries a
`rocm: stop of service <service-id> requested by rocm (pid <pid>) at unix_ms=<n>`
line, which is the stop being recorded and not a crash.

On the record, expect the stop itself **not** to be what marks it `failed` — but
do not read a `failed` record here as an automatic bug. The Lemonade and vLLM
adapters see a SIGTERM'd server as an unsuccessful exit and write `failed` to
the engine state file themselves, which `refresh_from_engine_state` reads back
into the record. This is the only place that can be observed at all, since every
automated stop test uses the scripted engine or a planted record. If you do see
`failed`, read the service log: an adapter's own error there is the adapter's
verdict, whereas a *rocm* "exited unexpectedly" line for a stop you asked for is
the real regression.

### 4g. The Serve Wizard On A Host With No vLLM (ROCMAI-1546)

**Native Windows only.** This checks that the dash serve wizard refuses what the
CLI refuses, instead of offering it and failing after the approval gate. On
Linux and WSL every engine is available, so nothing here is marked and the
section proves nothing — that is the control, not a pass.

```powershell
rocm dash
```

Open the Observe tab, press `w` for the serve wizard, and with the Model field
focused press Enter to open the recipe picker.

Expected result in the picker:

- the recipes this machine can serve are listed **first**;
- below them, the vLLM-only recipes — `Qwen/Qwen3.6-27B` and
  `google/gemma-4-31B-it` are the two featured ones — are dimmed and read
  `unavailable: vllm has no adapter on native Windows; serve it from WSL or
  Linux` in place of the usual `engine:` column;
- they are still listed and still findable: typing `gemma` narrows to them
  rather than hiding them;
- pressing Enter on one does **not** fill the Model field or stage a launch; the
  wizard says why and the picker stays open to choose something else.

Then Esc back to the form, expand `Advanced settings`, and cycle Engine to
`vllm`. Expect the row to read `unavailable: …`, the collapsed summary to say
`Customized · engine needs attention`, and Launch to refuse with the same
WSL-or-Linux guidance — for any model, including one Lemonade could serve.

The case worth checking deliberately, because it is the one a careless fix gets
wrong: a recipe listing AIM first and vLLM second (`meta-llama/Llama-3.3-70B-Instruct`)
must stay **available** here. On native Windows the CLI falls past both and
serves it on Lemonade, so marking it would be a false refusal.

## 5. Reuse Is Exempt From The No-GPU Refusal

**Linux or WSL only.** Unlike the rest of this file, the commands below are
bash, not PowerShell, and they pin `--engine vllm`, which is unsupported on
native Windows. The behaviour itself is not platform-specific; only this recipe
for reproducing it is. On native Windows, substitute `--engine lemonade`
throughout and set the mask with `$env:HIP_VISIBLE_DEVICES = ""` (and clear it
with `Remove-Item Env:HIP_VISIBLE_DEVICES` afterwards).

This is a change to a refusal you may be relying on, so check both halves. Mask
every device to stand in for a host with no usable AMD GPU — the same condition
the refusal names.

1. With a GPU visible, start a server and let it become ready:

   ```bash
   rocm serve <model> --engine vllm --managed
   ```

2. Re-run the *same* command with every device masked:

   ```bash
   HIP_VISIBLE_DEVICES= rocm serve <model> --engine vllm --managed
   ```

   Expected result: it does **not** refuse. The summary reports the service was
   already running and hands back its endpoint. Nothing is launched and no GPU
   is pinned.

3. With the same mask, check the two terms of the pre-gate *separately*. The
   gate (`any_live_managed_service_for_model`) tests the engine first and only
   then the model, so one command that changes both cannot tell you which term
   held the gate shut — a different-engine run is refused whatever the model
   name, and would pass even if the model term had been deleted.

   3a. **Same engine, different model.** This is the run that actually exercises
   the model term. Pick a name that does **not** overlap the running one as a
   substring — if the live service is `qwen3-8b-instruct`, do not use `qwen`:

   ```bash
   HIP_VISIBLE_DEVICES= rocm serve <a non-overlapping model> --engine vllm --managed
   ```

   Expected result: `no usable AMD GPU detected; rocm serve requires a GPU under
   the gpu_required policy ...`, and the refusal comes *first* — no engine
   preparation, no download, no runtime manifest written. A live service for
   another model must not soften the refusal or pull engine work in front of it.

   The non-overlapping name matters: model matching is deliberately lenient, so
   an overlapping name (`qwen` against a live `qwen3-8b-instruct`) *does* let
   engine preparation run before the refusal. That is documented behaviour, not
   a defect — see the reuse section of the README — so testing this step with an
   overlapping name proves nothing.

   3b. **Different engine.** Lemonade is the self-managing engine whose
   preparation is user-visible, so this is where a missing refusal would show:

   ```bash
   HIP_VISIBLE_DEVICES= rocm serve <model> --engine lemonade --managed
   ```

   Expected result: the same refusal, and still first — no
   `Preparing lemonade for GPU serving...` line and no embeddable download. Note
   that the model name is irrelevant here: the engine mismatch alone shuts the
   gate, which is exactly why 3a is a separate run.

4. Stop the service (`rocm services stop <service-id> --yes`) and repeat step 2.

   Expected result: with nothing left to reuse, the masked run refuses with the
   same message as step 3a.

## 6. vLLM Serve Memory Guidance

Needs a Linux or WSL host where the vLLM engine can start. The behaviour under
test is described in
[the README](../README.md#when-a-serve-runs-out-of-gpu-memory); the automated
coverage is serve-41 (`@id:serve-oom-launch-memory-guidance`) in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature),
the `oom_note_` and `launch_ended_cause_` tests in
[serve_summary.rs](../apps/rocm/src/serve_summary.rs), and what counts as a
vLLM OOM in [vllm_oom.rs](../crates/rocm-core/src/vllm_oom.rs).

### 6a. The out-of-memory note

Force a launch that cannot fit — either a model larger than the card, or the
same model with the whole card reserved while another workload holds memory:

```bash
rocm serve <model too large for this GPU> --engine vllm --gpu-memory-utilization 1
```

Run it in an interactive terminal, with no `--verbose` and no redirection, so
you get the default deployment summary.

Expected result:

- The summary reports the server did not become ready, and carries a `note:`
  saying the serve attempt ran out of GPU memory.
- The note names both knobs: `--gpu-memory-utilization` and `--gpu <index>`. This
  launch passed `--gpu-memory-utilization 1`, so the advice names that fraction
  and says to go below it; on a launch that passed no value it is vLLM's own
  default advice, with the `(0, 1]` domain spelled out and a worked `0.5`.
- It states that lowering the reservation will not help if the model simply does
  not fit, and points at a smaller or quantized model instead.
- It ends with a runnable `rocm diagnose --symptom '…'`. Paste that line
  unchanged: it must run and report the vLLM out-of-memory cause, not "no known
  cause".
- The `--symptom` value is one balanced single-quoted argument. If your failing
  log line carried an apostrophe, the command falls back to the canonical
  `vllm: …` symptom rather than your line — that is correct, and your real line
  is still in `rocm services logs <service-id>`.
- If your failing line carried terminal **colour codes**, expect the *rendered
  row* — the line as the terminal drew it, escapes gone — not the canonical
  symptom. The note reads the log after the engine has echoed its tail back into
  it as rendered rows, so that row is what it quotes. Do not mark this a failure:
  the engine's own failure message *does* fall back to the canonical symptom for
  the same line, so the two surfaces can print different `--symptom` arguments
  for one failure and both are correct (see
  [When a serve runs out of GPU memory](../README.md#when-a-serve-runs-out-of-gpu-memory)
  in the README; pinned by
  `the_colourised_round_trip_quotes_the_row_the_terminal_drew`).
- If the pre-launch low-VRAM warning already printed the
  `--gpu-memory-utilization` advice for this GPU, the OOM note does not repeat
  that sentence, but still carries the confirmation, the model-too-large caveat,
  and the `diagnose` command.

### 6b. Where the note is deliberately absent

None of these is a bug; check each so the note's scope is not mistaken for
flakiness:

```bash
rocm serve <same model> --engine vllm --gpu-memory-utilization 1 | cat
rocm serve <same model> --engine vllm --gpu-memory-utilization 1 --verbose
```

- Piped or redirected: the plain machine-readable form ends at
  `readiness: starting` and carries no *post-launch* note. It does still print
  the pre-launch planning lines above that, so on a tight card you will see the
  low-VRAM `note:` with the same `--gpu-memory-utilization` sentence — check
  that what is missing is the OOM note (the "ran out of GPU memory"
  confirmation and the `rocm diagnose --symptom` command), not every `note:`.
- `--verbose` (or `--foreground`): the engine log streams in your terminal, so
  you read the traceback directly instead.
- A server that becomes ready, and one that is still loading its model while its
  endpoint is already up, both carry no memory note.
- A failure that is not a memory failure (serve a nonexistent model id) carries
  no memory note either — it must not be dressed up as one.
- Re-running `rocm serve` against an already-running service prints the
  already-running summary with no memory note, whatever that service's own log
  contains. Read that service's log with `rocm services logs <service-id>`.

### 6c. A vLLM compiled extension that did not load

Needs a Linux host whose glibc is older than the managed vLLM wheel was built
against (for example Debian 12, glibc 2.36, with a wheel that needs 2.38). The
behaviour is described in
[Compiled extension load failures](vllm.md#compiled-extension-load-failures).

```bash
rocm serve <model> --engine vllm --verbose --foreground
```

Expected result:

- The serve fails, and the startup failure message ends with
  `Detected a vLLM compiled extension that failed to load (...)`. The line in
  the parentheses is the `Failed to import from vllm._...` warning, which names
  the missing `GLIBC_2.NN` or library, even though the echoed 80-line tail
  above it shows only the API server's traceback.
- It then prints `rocm diagnose --symptom '...'`. Paste that line unchanged: it
  must report `fix-23-vllm-extension-load` first.
- `rocm fix fix-23-vllm-extension-load` prints the plan and exits 0 without
  changing anything. Running its step 2 inside `rocm engines shell vllm` raises
  the loader's own `ImportError` for the extension that failed.
- A serve that fails for any other reason does not print the paragraph.

### 6c-bis. A GPU memory fault during the KV-cache fill

Needs no GPU: the symptom text alone drives the match. The behaviour is described
in [GPU memory faults while the KV cache is filled](vllm.md#gpu-memory-faults-while-the-kv-cache-is-filled).

```bash
rocm diagnose --symptom 'vllm: HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION in at::native::FillFunctor<signed char>'
rocm diagnose --symptom 'HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION in at::native::FillFunctor<signed char>'
rocm diagnose --symptom 'HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION in at::native::FillFunctor<signed char>' --engine vllm
rocm fix fix-24-vllm-gpu-memory-fault
```

Expected result (Linux or WSL2):

- The first command reports `fix-24-vllm-gpu-memory-fault` as a cause that
  cleared the match threshold.
- The second, which never names vLLM, does not report it.
- The third is the same text with `--engine vllm`, which says it is vLLM's, and
  reports it as the first does.
- The fourth prints the plan, whose `Commands:` block is a comment line
  (`$ # Reserve a smaller share of GPU memory for the KV cache:`) followed by
  `$ rocm serve <model> --engine vllm --gpu-memory-utilization 0.3`, and exits 0
  without changing anything or starting a server.

### 6d. The tensorizer upgrade on Python 3.14

Needs a Linux or WSL host with a ROCm 10.1.0 runtime on Python 3.14 (the only
published vLLM build for that line). On a fresh runtime:

```bash
rocm install sdk --channel release --version 10.1.0 --yes
rocm engines install vllm --runtime-id <that runtime>
```

The install output carries a warning that vLLM's pinned tensorizer cannot be
imported and was upgraded, then `dependency_check: expected_divergence` with a
`note:` naming the tensorizer release the runtime holds and `action: none`, not
`dependency_check: violated`. Confirm with
`<runtime>/bin/python -c "import tensorizer.serialization"`, which must import
cleanly. Run the install a second time: no upgrade warning, the same
`expected_divergence` block, and vLLM is not reinstalled. `rocm serve` must then
get past engine start-up (it no longer fails with
`KeyError: 'crypto_stream_salsa20_NONCEBYTES'`).

On some GPU families `rocm install sdk` installs vLLM itself
(`maybe_auto_install_sdk_preferred_engine`), so the same upgrade warning and the
`expected_divergence` block appear at the end of that command, a step earlier;
the `rocm engines install vllm` that follows then shows the block without the
warning, and nothing more needs doing.

### 6e. Naming the engine instead of editing the error

Take the failing line from 6a without any `vllm` in it (the
`torch.OutOfMemoryError: HIP out of memory ...` line from
`rocm services logs <service-id>`), and diagnose it as is, then with the engine
named:

```bash
rocm diagnose --symptom '<the line, unedited>' --json
rocm diagnose --symptom '<the line, unedited>' --engine vllm --json
```

Expected result:

- The first reports no vLLM out-of-memory cause: the line alone could be any
  PyTorch program's.
- The second reports `fix-16-vllm-oom`, with the same score and evidence as
  `rocm diagnose --symptom 'vllm: <the line>' --json`, and its `provenance`
  holds `"engine": "vllm"` and your line exactly as you passed it once the
  JSON is decoded. A line with non-ASCII text in it (an accented path, a
  box-drawing character) prints as `\uXXXX` escapes, and every byte of the
  output is ASCII; `python -c "import json,sys;
  print(json.load(sys.stdin)['provenance']['symptom'])"` prints it back as
  you pasted it.
- `--engine lemonade` (or any other value) is refused with a usage error that
  lists `vllm`, and nothing is diagnosed. `--engine` with neither `--symptom`
  nor `--symptom-file` is refused too.
- In bash, `rocm diagnose --symptom-file - --engine vllm --json <<'EOF'`, then
  the line and `EOF`, gives the same result as the second command, and its
  `provenance.symptom` is your line without the heredoc's final line break.

Then ask what a report would carry, with a line that names something of yours
(a home-directory path or the host name) appended to the paste:

```bash
rocm diagnose --engine vllm --report \
  --symptom '<the line> at /home/<you>/serve.py on <host>'
```

Expected result: the report (or, on hardware not on the compatibility matrix,
the refusal) and the mail link under it carry no part of your paste and no
`provenance`. On bare-metal Linux with a GPU on the matrix, its `entry` is
`fix-16-vllm-oom`, which is the only thing the paste contributes (WSL is not
inspected for a report yet, and native Windows has no vLLM entry). It says
nothing has been sent. Do not add `--send` for this check unless you mean to
open a mail.

Last, the text report, with no `--json`:

```bash
rocm diagnose --symptom '<the line, unedited>' --engine vllm
```

Expected result: the first line names the engine. On Linux and WSL it reads
`Engine: vllm (named with --engine; the entries that read it took the symptom
as vllm's without looking for vllm in it).` and the vLLM out-of-memory cause follows. The line says how
the symptom was read, not that anything matched: with an unrelated paste (a
plain Python traceback) it is the same line and no vLLM cause follows. On native
Windows it reads `Engine: vllm (named with --engine; no entry for vllm exists
on this OS, so the flag changed nothing).`, and the rest of the report is the
same as without `--engine`.

### 6f. The APU memory default

Needs an APU host (for example Strix Halo, native or WSL2) with no discrete GPU
beside it and neither `HIP_VISIBLE_DEVICES` nor `ROCR_VISIBLE_DEVICES` set. Run
without `--gpu-memory-utilization`:

```bash
rocm serve <small model> --engine vllm
```

Expected result:

- The serve prints a `note:` saying vLLM was given a smaller memory reservation,
  and the service record the launch wrote, `<data>/services/<service-id>.json`,
  carries `--gpu-memory-utilization 0.3` among the `required_flags` of its
  `engine_recipe_json`. Do not look for it on the plain form's
  `engine_recipe_required_flags:` line: that line prints the recipe as requested,
  before the launch decides the default under the launch lock, so it does not
  show the 0.3.
- With that server still running, run the same plain `rocm serve <small model>
  --engine vllm` again: it reuses that server, because the server was started with
  exactly the recipe this request produces (the default included), and the output
  still carries the `note:` about the 0.3 reservation. The exemption that lets a
  server started *without* the default be reused as it is needs one started by a
  build that predates the default, so it has no manual step on a current build;
  serve-79 and the unit tests in
  [`launch_recipe.rs`](../apps/rocm/src/service_launch/launch_recipe.rs) cover it.
- Still with that server running, run `rocm serve <small model> --engine vllm
  --gpu-memory-utilization 0.8`: it is refused over "different serve options",
  because the running server's recipe carries 0.3 and this request's carries 0.8.
- Stop that server (`rocm services stop <service id> --yes`) and run the 0.8
  command again: it launches a new server, whose recipe carries 0.8, and no
  default note is printed.
- The same note is printed on the other outputs. Piped (`rocm serve ... | cat`) it
  is a `note:` line in the plain output; with `--verbose` (or `--foreground`) it
  is printed before the engine log starts streaming; and `rocm serve <small model>
  --engine vllm --verbose` against the server still running from above says the
  model is already being served and notes the reservation it runs with.
  Scenarios serve-84, serve-85 and serve-86 (respectively) cover these; this step
  is for a real host.
- On a host with more than one usable GPU (a discrete one beside the APU), no
  default is applied and no note is printed. Neither is it when
  `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` is set, whatever the mask leaves:
  the APU's ordinal alone, the discrete card's alone, a UUID. An APU-only host
  that sets a mask keeps vLLM's own default too; that is the cost of not guessing
  which GPU a mask leaves. If the usable set cannot be read and no mask is set it
  counts as one GPU and the default is applied. Scenarios serve-81 (two usable
  GPUs), serve-82 (a mask keeping the APU), serve-87 (a mask keeping the discrete
  card) and serve-80 (a UUID mask on an APU-only host) cover these against a
  planted kernel topology (they are in
  [model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature),
  where the comment above serve-80 says why); this step is for a real host.
- A model whose catalog recipe already sets `--gpu-memory-utilization` keeps
  that value and prints no default note. No recipe in
  [model_catalog.json](../crates/rocm-core/src/model_catalog.json) sets one today,
  so there is no manual step; the unit test
  `the_default_never_overrides_a_value_the_user_or_recipe_chose` covers it.
- A model larger than 0.3 of the machine's memory fails to start under the
  default; the `note:` printed with the default says a larger value is needed.
  The out-of-memory note that follows does not repeat that announcement as advice,
  and does not say that vLLM reserves ~90%: the `note:` is the one place the
  summary says `rocm-cli` limited the reservation to 0.3. The engine's own failure
  message in the service log states the 0.3 and suggests a value below it.

## 7. vLLM Endpoint Key Coverage

Needs a Linux or WSL host where the vLLM engine can start. Check that an
endpoint key covers every route the vLLM server answers, not only `/v1`:

```bash
export ROCM_SERVE_API_KEY=manual-test-key
rocm serve Qwen/Qwen3.5-0.8B --engine vllm --require-api-key --managed
PORT=<the port the deployment summary's endpoint shows>
curl -s -o /dev/null -w '%{http_code}\n' -X POST "http://127.0.0.1:$PORT/invocations" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-0.8B","messages":[{"role":"user","content":"hi"}]}'
curl -s -o /dev/null -w '%{http_code}\n' -X POST "http://127.0.0.1:$PORT/tokenize" \
  -H 'Content-Type: application/json' -d '{"model":"Qwen/Qwen3.5-0.8B","prompt":"hi"}'
curl -s -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:$PORT/health"
```

Expected result:

- The `/invocations` and `/tokenize` calls print `401`.
- Repeating them with `-H "Authorization: Bearer $ROCM_SERVE_API_KEY"` prints
  `200`.
- The `/health` call prints `200` without the key. `GET`/`HEAD /health` and
  CORS preflights are the only requests the server answers without it.

Stop the service afterwards (`rocm services stop <service-id> --yes`). The
automated scenario is the `@nightly` `serve-vllm-key-guards-every-route` in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature),
which runs after merge in the nightly runs on Instinct GPUs (MI300X and MI350P,
on the shared GPU queue).

## 8. ComfyUI Verification

ComfyUI is managed as an app surface. It should start a local web server and
show the URL to open:

```powershell
rocm comfyui install --yes
rocm comfyui start --yes --port 18188
rocm comfyui status
rocm comfyui stop --yes
```

Expected result:

- ComfyUI installs without replacing the managed ROCm GPU package stack.
- The server starts on `http://127.0.0.1:18188`.
- Status shows the local URL and current state.
- Stop shuts down the saved process.

Reinstall over a used install. Put a file in the folder `rocm comfyui
models-path` prints, save a workflow in the UI, generate one image, stop
ComfyUI, then:

```powershell
rocm comfyui install --reinstall --dry-run
rocm comfyui install --reinstall
```

Expected result:

- The dry run prints `reinstall: replaces the ComfyUI code in <folder>`,
  `keeps:` naming the preserved folders the install has (from `models, user,
  output, input, custom_nodes, datasets, extra_model_paths.yaml`),
  `leaves in place:`, and either `sets aside:` or, for an install made before
  rocm-cli recorded what its release shipped, `replaces:`. Its
  `install command:` ends in `--reinstall`. The ComfyUI folder is not changed.
- The reinstall prints `kept:` naming the folders the install already had,
  and the model file, the saved workflow and the image are all still there
  afterwards, unchanged. Put a file such as `styles.csv` at the top of that
  folder first: it is listed under `left in place:` and still there after.
  For an install made before the record, the reinstall also prints
  `replaced:` naming the code entries it deleted.
- With the network disconnected (and no archive cached under the ComfyUI
  folder's `downloads/`), the reinstall fails and the existing install and
  your files are untouched.
- With ComfyUI started (`rocm comfyui start`), the dry run prints a `note:`
  that the reinstall is refused until `rocm comfyui stop`. The reinstall is
  then refused and names `rocm comfyui stop`; after running that, the
  reinstall goes ahead.
- With no archive cached, start ComfyUI (`rocm comfyui start`) from another
  terminal while the reinstall is still downloading: once the download
  finishes, the reinstall is refused before it replaces any code, names
  `rocm comfyui stop`, and the ComfyUI folder is unchanged.
- A download that is not a ComfyUI release (no `main.py` in its top folder)
  is hard to produce by hand; `comfyui-13` serves one and checks that the
  reinstall fails saying so, leaves the install as it was and does not keep
  the download.
- With ComfyUI stopped (which removes rocm-cli's saved record of it), create
  `apps/comfyui/state/running.json` under rocm-cli's data folder containing
  only `{`: the reinstall prints a `Note:` that it cannot tell whether ComfyUI
  is running, and goes ahead.
- With the same one-character `running.json` in place and nothing listening on
  port 8188, `rocm comfyui status` succeeds, shows `status: unknown` under `Running` with a note naming the file,
  and names `rocm comfyui stop` as the next step; `rocm comfyui logs` still
  shows the saved logs; `rocm comfyui stop` prints `status: unknown`, says it
  moved the file to `running.json.unreadable` beside it, stopped no process
  and checked only `http://127.0.0.1:8188` (so a ComfyUI started on another
  address is not covered), names where the record is kept, and exits 0.
  `running.json` is gone afterwards and `rocm comfyui status` no longer
  reports it.
- With the same file in place and something listening on
  `http://127.0.0.1:8188` (a ComfyUI started outside rocm-cli, or
  `python -m http.server 8188`), `rocm comfyui status` says something answers
  there and advises stopping it first, or moving `running.json` aside by hand
  if what answers is not ComfyUI; `rocm comfyui stop` leaves `running.json` in
  place and exits non-zero. Once the listener is stopped, `rocm comfyui stop`
  moves the file aside as above.
- With a directory created at `running.json` instead, `rocm comfyui status`,
  `rocm comfyui stop` and `rocm comfyui install --reinstall --dry-run` fail
  naming `failed to read …/running.json` rather than reporting no record.
- If the reinstall fails after the new code is in place (on a host where the
  AMD GPU check fails, say), the error names what was replaced or set aside
  and `rocm comfyui install --runtime-id <key>`; once the cause is fixed, that
  command finishes the install and `rocm comfyui status` shows
  `installed: yes`.

Interrupting the code swap itself is hard to time by hand; the unit test
`interrupted_swap_converges_when_run_again` stops it at every step instead.

For the stricter developer GPU test, run the nightly scenario `comfyui-24` from
a source checkout on a host with an AMD GPU:

```powershell
$env:E2E_INCLUDE_NIGHTLY = "1"
cargo xtask e2e -- -n comfyui-24
```

The scenario works in a ROCm CLI state folder of its own, so it leaves your
installed runtimes and ComfyUI alone; only the system packages that
`rocm install sdk` itself may add are shared with the host. It installs a
managed ROCm runtime and ComfyUI there, downloads a small checkpoint of about 2 GiB, starts ComfyUI,
checks that it runs on the AMD GPU and not the CPU, and has it draw a picture
through the ComfyUI HTTP API. The picture is saved under the results folder of
`tests/e2e-cucumber`. A normal `cargo xtask e2e` run skips it. Name it with
`-n` only on a GPU host: a name selection bypasses the gates that skip it
elsewhere.

## 9. Optional Cloud Provider Key

Local ROCm use does not need a cloud provider key. If you want to test OpenAI or
Anthropic provider setup, save the key through stdin so it does not land in
shell history:

```powershell
$env:OPENAI_API_KEY | rocm config set-provider-key openai
rocm config enable-provider openai
rocm config show
```

Expected result:

- `rocm config show` says the key is saved in the OS secure store, or that the
  current session is using `OPENAI_API_KEY`.
- The key value itself is never printed.
- `config.json`, logs, and examine output do not contain the key.

To remove the saved key:

```powershell
rocm config clear-provider-key openai
```

## 10. Optional Provider-Assisted Planning

Most users should leave this off. To test ambiguity resolution with an already
running local provider service:

```powershell
rocm config set-planner-provider local
rocm "serve a model"
```

Only a request the deterministic planner cannot settle is sent to the provider.
`serve a model` names no model, so it is; `start a local model` resolves to the
validated default model on its own and never consults the provider.

Expected result:

- The rendered plan says `planner: hybrid-parser-v1 + provider:local` only if
  the local provider returned a valid structured `rocm` tool call.
- The plan still asks for review before mutating actions.
- `rocm --yes "serve a model"` refuses to auto-run a provider-assisted
  plan; run the displayed structured command directly after reviewing it.
- A plan whose command carries a value a Windows shell reads as syntax inside
  single quotes, such as `'`, `&` or `%` (the full set is in
  [llm-tool-use.md](llm-tool-use.md)), is not shown:
  the CLI falls back to its own plan and its note says to supply that value
  yourself. The same holds for `rocm chat --tools --prompt …`, where the
  assistant's request is refused with that message on stderr and no
  `advanced manual command:` line is printed. A folder in a request the CLI
  recognises itself (`install therock into D:\R&D\rocm`) is shown as typed;
  in other wording the folder reaches the CLI through the assistant's request
  and is refused like any value the assistant chose.

To turn provider-assisted planning back off:

```powershell
rocm config clear-planner-provider
```

## 11. Uninstall

Run this last, on a machine installed with the release installer (not a
`cargo` build, whose binaries uninstall leaves alone):

```powershell
rocm uninstall --dry-run
rocm uninstall
```

Expected result:

- The dry run lists the binaries (on Windows, `rocm.exe` is marked as deleted
  as the command exits), on Linux the `shell completions` file
  `completions/rocm.fish` in fish's config folder (`$XDG_CONFIG_HOME/fish`
  when that is an absolute path, else `~/.config/fish`) when the installer
  wrote one, and, under `PATH changes from the installer that would be
  undone:`, each shell profile the installer wrote (Linux, including fish's
  `config.fish` when fish was installed) or the user `PATH` entry (Windows).
  It removes nothing, and at a
  terminal ends with `Nothing was removed. To remove these items, run it again
  without --dry-run.` Running the same command again without `--dry-run` asks
  `[y/N]` and, on yes, removes what was listed (scenario `uninstall-07`). With
  its output piped to a file or another command, or its input redirected, it
  lists the same items and omits that last line (scenario `uninstall-08`).
- After confirming, the install folder holds no `rocm`/`rocmd` files, the
  fish completion script is gone (its `completions` folder stays), and a new
  terminal no longer gets the install folder on `PATH` from the installer's
  change.
- If another program lives in the install folder, the review instead says
  `PATH change left in place` and names it, and the `PATH` change stays; the
  fish completion script still goes.
- If you already have your own `completions/rocm.fish` (or a link there) when
  you run the installer, it prints `note: fish completions not installed: …
  already exists and was not written by this installer`, changes nothing, and
  a later uninstall leaves the file (scenario `lifecycle-35`).
- If you replace `rocm.fish` with your own file before uninstalling (for
  example `rocm completions fish > <that path>`, which writes no installer
  marker line), the review lists it under `Left alone:` as not written by the
  installer, and the file stays (scenario `lifecycle-33`).
- If the `completions` folder cannot be written to (`chmod 0555` it), the
  uninstall prints `warning: could not remove shell completions <path>`,
  still removes everything else, and ends with `uninstall complete`
  (scenario `lifecycle-34`).
- With `rocm uninstall --keep-binaries`, the review says the `PATH` change and
  fish completions stay too, and they do (scenario `lifecycle-25`).
- Run from a Python environment (a `pyvenv.cfg` at the environment's root, or a
  `RECORD` in its `site-packages` listing the executable, as `pip`, `pipx` and
  `uv tool` leave), `rocm uninstall --dry-run` says `binary removal skipped
  because <path> sits in a Python environment` and names `pip uninstall
  rocm-cli`, `pipx uninstall rocm-cli` and `uv tool uninstall rocm-cli`. No
  binary and no `PATH` change is planned, and `--force-dev-binaries` does not
  change that (scenario `uninstall-26`). The same binary in an ordinary install
  folder is still planned for removal (scenario `uninstall-27`). To check it by
  hand, `python -m venv /tmp/v`, copy `rocm` and `rocmd` into `/tmp/v/bin`
  (`Scripts` on Windows) and run
  `/tmp/v/bin/rocm uninstall --dry-run --keep-config --keep-data --keep-cache`.
  A Windows `pipx` or `uv tool` launcher copied to a folder with no Python
  environment around it is not recognised.
- On a home folder ROCm CLI never touched, the dry run says
  `Nothing managed by rocm-cli would be removed.` and leaves the home folder
  empty (scenario `uninstall-06`): run
  `HOME=$(mktemp -d) rocm uninstall --keep-binaries --dry-run`, then `ls -A`
  on that folder. It adds no line about how to remove anything (scenario
  `uninstall-09`).
- On Linux or WSL, with the config folder a link to another folder that also
  holds the cache (the layout of a config folder moved to a bigger disk,
  scenario `uninstall-35`), the cache is left in place, and neither the review
  nor the run calls it removed. Use a scratch home, so every folder is inside it:

  ```bash
  scratch=$(mktemp -d)
  mkdir -p "$scratch/bigdisk/rocm/cache"
  echo cached > "$scratch/bigdisk/rocm/cache/keep.txt"
  ln -s "$scratch/bigdisk/rocm" "$scratch/.rocm"
  env HOME="$scratch" ROCM_CLI_CONFIG_DIR="$scratch/.rocm" \
    ROCM_CLI_DATA_DIR="$scratch/data" ROCM_CLI_CACHE_DIR="$scratch/.rocm/cache" \
    rocm uninstall --keep-binaries --keep-data --yes
  ls "$scratch/bigdisk/rocm/cache"   # expect keep.txt
  ```

  The review lists the config link for removal and says under `Left alone:`
  that the cache is `behind the link` and `really at` the other folder, and that
  you can delete it yourself; the run
  prints `removed config` and no `removed cache` line. For the case where a
  data folder holds the cache (scenario `uninstall-36`), make a fresh scratch
  home as above and run the same command with the data folder set to where the
  link points and `--keep-data` left out:

  ```bash
  env HOME="$scratch" ROCM_CLI_CONFIG_DIR="$scratch/.rocm" \
    ROCM_CLI_DATA_DIR="$scratch/bigdisk/rocm" ROCM_CLI_CACHE_DIR="$scratch/.rocm/cache" \
    rocm uninstall --keep-binaries --yes
  ```

  The review says under `Please review:` that the cache goes with the data
  folder, and `"$scratch/bigdisk/rocm"` is gone afterwards.

  For a cache written with a `..` before the link (scenario `uninstall-37`), which
  the review does not match to the link, make a fresh scratch home and name the
  folders so the cache path sorts after the link:

  ```bash
  scratch=$(mktemp -d)
  mkdir -p "$scratch/bigdisk/rocm/cache" "$scratch/stepping-stone"
  echo cached > "$scratch/bigdisk/rocm/cache/keep.txt"
  ln -s "$scratch/bigdisk/rocm" "$scratch/linked-rocm"
  env HOME="$scratch" ROCM_CLI_CONFIG_DIR="$scratch/linked-rocm" \
    ROCM_CLI_DATA_DIR="$scratch/data" \
    ROCM_CLI_CACHE_DIR="$scratch/stepping-stone/../linked-rocm/cache" \
    rocm uninstall --keep-binaries --keep-data --yes
  ls "$scratch/bigdisk/rocm/cache"   # expect keep.txt
  ```

  The review lists the cache for removal, since it does not see it behind the
  link, and the run prints `removed config` and then
  `warning: left cache … in place`, naming where the cache really is.

  The other two outcomes for a folder cut off this way, `warning: could not check
  whether … was removed` (the place the review recorded for it cannot be read)
  and `warning: could not tell whether … was removed` (the review recorded no
  place for it), need a place that cannot be read after the review or an entry
  with no recorded place, which none of the layouts above produces. The unit
  tests `an_entry_whose_recorded_location_cannot_be_read_is_not_reported_removed`
  and `an_entry_with_no_recorded_place_is_not_reported_removed` in `uninstall.rs`
  cover them; there is no manual run.
- With a `rocm remote` session record that is refused (see *Remote session
  records* in section 4), the dry run warns that it `could not be used and may
  still name models running on remote machines`, names the file, and says
  `rocm remote stop` cannot reach it (scenario `uninstall-18`).
- Passing `--force` to `rocm uninstall` is refused with a message that says it
  is not an option and points to `--yes`, and ends with a `Try:` line that is
  your command with `--yes` in place of `--force` (scenario `uninstall-17`); a near miss such as `--forc` is an
  unknown-argument error (exit 2). Neither
  suggests `--force-dev-binaries` (scenario `uninstall-10`).
  `rocm uninstall --help` ends with examples that start with a dry run
  (scenario `uninstall-11`).
- Without `--yes` and without a terminal, the command prints the same review,
  then refuses with `uninstall requires --yes outside an interactive terminal`
  and exit code 1, and removes nothing. The refusal ends with
  `Try: rocm uninstall --keep-binaries --yes`, the same command with `--yes`
  added (scenario `uninstall-16`). On Linux or WSL, check it with no
  terminal attached. A regression would delete real settings, data and cache,
  so the command points `HOME` at a scratch folder itself, and the `Try:` line
  is run in that same scratch `HOME`. The folder needs something to remove: on
  an empty one the command reports that there is nothing to remove and exits 0,
  so it never reaches the refusal. `ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR`
  and `ROCM_CLI_CACHE_DIR` take precedence over `HOME`, so each command runs
  without them. With `RUST_BACKTRACE` set, a backtrace is printed after the
  `Try:` line:

  ```bash
  scratch=$(mktemp -d) && mkdir -p "$scratch/.rocm" && touch "$scratch/.rocm/x"   # something to remove
  env -u ROCM_CLI_CONFIG_DIR -u ROCM_CLI_DATA_DIR -u ROCM_CLI_CACHE_DIR HOME="${scratch:?}" \
    rocm uninstall --keep-binaries < /dev/null   # expect the refusal and its Try: line; exit 1
  env -u ROCM_CLI_CONFIG_DIR -u ROCM_CLI_DATA_DIR -u ROCM_CLI_CACHE_DIR HOME="${scratch:?}" \
    rocm uninstall --keep-binaries --yes         # the Try: line; removes what was listed
  ```

  At a terminal, the same command asks `[y/N]` and treats Enter as no. Type
  `maybe` and it cancels after printing `"maybe" is not yes or no; treating it
  as no.`; an answer longer than 40 characters is shown cut to its first 40,
  with `...` after the closing quote. Press Ctrl-D and `uninstall cancelled`
  appears on a line of its own, not after the prompt. Nothing is removed in
  either case, and `echo $?` straight after prints 5: the status `rocm fix`
  also ends with when its confirmation is declined, and the one `rocm runtimes
  uninstall` and `rocm storage remove-downloads` / `remove-old-installs` end
  with too. Answer `y` and it prints 0. The same prompt is shared by `rocm fix`
  and the SDK-overwrite prompt, so the same answers are read the same way there;
  the status above is not yet applied to the SDK-overwrite prompt, because its
  decline returns a plan result from `rocm install sdk` rather than an error, so
  that command still ends with 0 after a no (the `SdkInstallApproval::PromptOverwrite`
  arms in [therock.rs](../apps/rocm/src/therock.rs)).

  Before the question, the review lists each folder with its size, for example
  `config: <path> (12.3 GiB)`, and says that removal is permanent. The size
  should be close to `du -sl --apparent-size` of the same folder: `-l` counts a
  hard-linked file once per name, as the review does (the managed `uv` cache
  hard-links packages into environments, so without `-l` `du` reads lower). `du`
  can also count the folders themselves, so a small difference is expected. On
  the default layout the cache folder sits inside `~/.rocm` and its line says it
  is already counted in the config entry. A `--yes` run (without `--dry-run`)
  shows no size at all.

  On a large install, several GiB spread over many files, a spinner shows on
  stderr while it measures. Check both sides of it: at a terminal,
  `rocm uninstall --dry-run > /dev/null` redirects only stdout, so the spinner
  must still show on the terminal and be gone when the command ends; and
  `rocm uninstall --dry-run 2>/dev/null` and `rocm uninstall --dry-run 2>&1 |
  cat` must show none, because stderr is then not a terminal. A folder you made
  a link to another place (`ln -s`) shows as `a link: this entry unlinks it and
  does not follow it`, and answering `y` leaves the target in place. Make the
  link point inside the config folder instead (the cache setting a link to a
  folder under the config folder) and the line reads the same, but answering
  `y` removes the target with the config folder, because that entry removes
  the whole folder.

## 12. AIM (Docker) Engine Verification

Linux/WSL2 only, and requires a reachable Docker daemon (`docker info` must
succeed). The catalog entry used below has profiles for Radeon PRO W7900 and
Radeon AI PRO R9700 (`gfx110X-all`, `gfx120X-all`) only; on a GPU of another
family, such as Strix Halo or an Instinct card, `rocm serve` refuses it, so use
the raw image form further down. Other boards of a supported family (for
example an RX 7900 XTX) are not refused: the CLI prints a note that the pinned
profile targets the W7900 / R9700 and names `--engine-env AIM_PROFILE_ID` to
override it.

```bash
rocm serve aim-qwen3.5-9b --engine aim --managed
rocm services list --all          # note the service id, e.g. aim-<model>-<millis>
rocm services stop <service-id> --yes
docker ps -a --filter name=rocm-aim-
rocm services restart <service-id> --yes
```

A cold start downloads the model weights inside the container, which can exceed
the engine's default 5-minute readiness wait. Raise it with
`ROCM_CLI_AIM_READY_TIMEOUT_SECS=<seconds>` (a positive integer) in the
environment of `rocm serve`. Stopping or failing a start removes the container
and its downloaded weights, so a retry downloads them again.

`aim-qwen3.5-9b` (canonical id `Qwen/Qwen3.5-9B`) is the catalog entry
(`rocm model --verbose`). It supplies the pinned image and, for the detected GPU
family, `AIM_PROFILE_ID`; on a GPU the image has no profile for (for example
Strix Halo or an Instinct card) `rocm serve` refuses with the supported
families. An image whose smallest profile needs several GPUs on the detected
family is refused, because `rocm serve` gives an engine one GPU. None of these
GPU checks run when the host's GPU family cannot be detected or with
`--device cpu_only`. To serve a raw image
reference instead, which skips these catalog checks, pass the profile yourself:

```bash
rocm serve amdenterpriseai/aim-radeon-qwen-qwen3-5-9b:0.12.0-preview --engine aim \
  --managed --engine-env AIM_PROFILE_ID=vllm-w7900-bf16-tp1-latency
```

`--engine-env KEY=VALUE` is stored with the service record, so use it for
non-secret values only. For a secret such as a gated model's `HF_TOKEN`, export
it and pass the bare name (`export HF_TOKEN=...`, then `--engine-env HF_TOKEN`):
it is forwarded from your environment and never stored. A gated model
(`rocm model --verbose` shows the `HF_TOKEN` note) is refused before
anything is pulled if no token was passed. `--engine-env` is
ignored by the other engines (the command prints a note saying so).

Expected result:

- The command pulls/starts an AIM Docker container (first run takes longer
  while the image is pulled) and the model is reachable on the printed port
  once the service shows `ready`. The model name to send is the one printed as
  the API model, which is the name the container serves, not the image
  reference.
- `rocm services list --all` shows the service's engine as `aim`, and the
  service stays `ready` while the container runs.
- Stopping the service stops and removes the container; `docker ps -a` no
  longer lists it, and `rocm services restart` brings the same service id back
  up.
- Killing the container directly (`docker kill rocm-aim-<service-id>`) makes the
  service read `failed` rather than `stopped`, so rocmd's recovery restarts it.
- On native Windows, the same command fails explicitly instead of falling
  back to another engine.

To check that an endpoint key covers every route of an AIM container, not only
`/v1`, serve the same raw image behind a key and repeat the calls from section
7 against it:

```bash
export ROCM_SERVE_API_KEY=manual-test-key
rocm serve amdenterpriseai/aim-radeon-qwen-qwen3-5-9b:0.12.0-preview --engine aim \
  --managed --engine-env AIM_PROFILE_ID=vllm-w7900-bf16-tp1-latency --require-api-key
docker inspect --format '{{json .Mounts}}' rocm-aim-<service-id>
```

Expected result:

- The service reaches `ready`, and `docker inspect` shows the engine's
  `python` directory mounted read-only at `/opt/rocm-cli/python`.
- With `Qwen/Qwen3.5-9B` as the model, the `/invocations` and `/tokenize` calls
  from section 7 print `401` without the key and `200` with
  `-H "Authorization: Bearer $ROCM_SERVE_API_KEY"`; `/health` prints `200`
  without it.
- If the image does not apply `AIM_ENGINE_ARGS`, the serve fails instead,
  naming `POST /tokenize` and the status it answered, and the container is
  removed.

The automated scenario is the `@nightly` `serve-aim-key-guards-every-route` in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature),
which runs only on a nightly host with Docker and a Radeon or Strix Halo GPU.

## 12. Background Automation Helper

The helper (`rocm daemon`) runs only while an automation watcher is enabled.
Start from a fresh config (all watchers off) and use a scratch
`ROCM_CLI_CONFIG_DIR`/`ROCM_CLI_DATA_DIR` if you do not want to touch yours.

```bash
rocm automations enable gpu-metrics --mode observe
rocm daemon --status
rocm automations disable gpu-metrics
```

Expected result:

- Enabling prints `helper: started background automation daemon`, and a
  `rocm daemon` process (Windows: `rocm.exe daemon`; Linux: `ps`) is running.
  `rocm automations` reports the background service as `running`.
- After disabling the only watcher, the process exits by itself within a few
  seconds (the loop ticks every 5 seconds) and `rocm automations` reports it
  `stopped`. Nothing needs to be killed.
- With no watcher enabled (the default), `rocm serve` of a model starts no
  `rocm daemon` process at all, and `rocm services stop <service-id> --yes`
  prints no note about a helper.
- With a watcher enabled, `rocm services stop <service-id> --yes` leaves the
  helper running and says so: its `note:` line names the enabled watcher and
  the `rocm automations disable <watcher>` command that ends it. `rocm uninstall
  --dry-run` carries the same warning, ending `uninstall does not stop it`.
- Re-enabling a watcher right after disabling the last one (within the few
  seconds before the helper exits) still ends with a helper running: enable
  waits for an exiting helper to finish, then starts a new one.

### 12a. Restricted Tools Run By Hand

```bash
rocmd sandbox-run examine_snapshot --allow-native-fallback
rocmd sandbox-run list_servers --allow-native-fallback
rocmd sandbox-run notify_user --message "ROCm check complete" --allow-native-fallback
rocmd mcp-call examine --arguments-json '{}'
rocmd mcp-call install_sdk --arguments-json '{}'
```

Expected result: the `sandbox-run` commands report `isolation: bubblewrap` on
Linux or WSL with `bubblewrap` installed, and `isolation: native_restricted` on
native Windows. The `install_sdk` call fails and names `--allow-mutation`, which
only an explicit user approval may add.

The `examine` call answers with the full report: `isError` is `false` and the
text has a `driver_status:` line. `rocmd` runs the `rocm` installed beside it
for this and for every other tool that runs a `rocm` command, so it needs both
binaries in one folder (the release bundle and `target/release/` have them).
With no `rocm` beside it the call exits with an error that names the file it
looked for. The scenario `examine-85` in
[examine.feature](../tests/e2e-cucumber/features/examine.feature) covers the
`examine` call.

## 13. Context-Size Estimate for a GGUF Model

Needs a host with a Radeon GPU and network access to Hugging Face. A discrete
card is what the figures below were calibrated on; an APU is also estimated,
but against the shared memory pool its engine allocates from, so its report
carries a note that the figure compared with is a ceiling the operating system
draws on too, and only an APU whose pool could not be read answers
`undetermined`. The point is to check the
estimate against what a real load uses: the compute buffer and runtime reserve
were calibrated on one GPU and one engine build (an MI300X with llama.cpp b9752),
so a different GPU or build can differ. How close the estimate came on them is
recorded in the module documentation of
[gguf_fit.rs](../crates/rocm-core/src/gguf_fit.rs), not repeated here.

```bash
rocm diagnose --model <owner>/<repo>:Q4_K_M --context-size 8192
```

Expected result:

- The first lines say the header was read and the weights were not downloaded,
  and the header read finishes in seconds.
- The report opens `ESTIMATED: fits at 8192 tokens` or `ESTIMATED: does not fit
  at 8192 tokens`, and lists weights, KV cache, compute buffer, runtime reserve
  and the total, with this GPU's dedicated VRAM (on an APU, its shared pool) and
  the largest context that fits.
- Repeat with `--kv-cache-type q8_0` and `q4_0`: the KV cache figure shrinks to
  about 53% and 28% of the `f16` one.
- Serve the same file with llama.cpp's `llama-server` at the same `--ctx-size`
  (with `-fa on` and `--n-gpu-layers 99`, and `--cache-type-k`/`--cache-type-v` if changed) and compare the total in
  the report with the GPU memory it uses once loaded (`amd-smi metric`). The
  estimate should be at or a little above the real figure; if it is below it, or
  far above, report the model and both figures.
- `llama-server` at the reported largest context should load. The one check of
  this kind made so far was on a single MI300X, with a second process holding
  most of the card's memory so that about 15.1-15.5 GiB could still be allocated
  (the process's `amd-smi` baselines were 181092 and 180738 MiB used of 196592),
  for a Llama-3.1-8B Q4_K_M with an f16 cache. The card was described to
  `rocm diagnose` as one with 15854 MiB, for which the estimate was 79872 tokens
  (77056 tokens for 15500 MiB). `llama-server` loaded at 80896, 83968, 84992 and
  86016 tokens (used memory grew by 15449, 15837, 15788 and 15767 MiB) and failed
  to allocate at 87040, 90112 and 93184, so the real limit was between 86016 and
  87040 tokens and the estimate was about 7-8% under it (79872 is 7.1% under
  86016 and 8.2% under 87040). The load at 86016 tokens is the calibration load
  "made with the card almost full" in
  [gguf_fit.rs](../crates/rocm-core/src/gguf_fit.rs)'s module documentation,
  which says how the estimate compared with it. The baseline moved
  by 354 MiB between runs, so those used-memory figures are good to a few
  hundred MiB at best. That is one model on one card, not a bound; a different
  model, GPU or build can land elsewhere. At a size well above what loads, the
  report should say `does not fit` and list what would make it fit.
- `rocm serve` still takes no context-size option, and the report names
  llama.cpp's options only as llama.cpp's. On an integrated GPU the serve itself
  does choose a window — see the `Context window:` check below — so the size the
  report estimated and the size the model is served with need not agree.

Then ask about the repository itself, with no `:QUANT`:

```bash
rocm diagnose --model <owner>/<repo> --context-size 8192
```

Expected result:

- The report opens `ESTIMATED: N of M quantizations fit at 8192 tokens` and
  lists them smallest first, each row naming its quantization, the size of its
  file and whether it fits.
- The sizes match what the repository shows on Hugging Face, and the rows
  carry different totals: one header is read per file, so two quantizations
  must not report the same figure.
- A repository publishing more quantizations than one command reads (how many
  that is, `rocm diagnose --help` says under `--model`) lists the rest as not
  estimated, saying that only that many smallest are read in one command and to
  ask about one of them by name.
- No `mmproj-*.gguf` appears as a quantization.
- The whole thing finishes within the budget `rocm diagnose --help` states under
  `--model`, or says which quantizations the budget did not reach.
- Asking about one of the quantizations by name (`<owner>/<repo>:<QUANT>`)
  gives the full breakdown for it, and its total agrees with that row.

Also check the refusals: a repository that does not
exist says it was not found; a `.gguf` path that does not exist says it could
not be opened and does not point at the upstream tracker; and naming a vision
model's `mmproj-*.gguf` file on Hugging Face (`owner/repo:mmproj-....gguf`) says
it is a multimodal projector, not a model, names the model file instead, and
does not suggest `rocm serve` for the projector. None downloads
anything.

Finally, `rocm diagnose --report --model <owner>/<repo>:Q4_K_M --context-size
8192` prints the report with no model section, and stderr says that `--model,
--context-size were ignored` and nothing about the model was fetched.

## 14. Pasting An Error Into `rocm diagnose`

`rocm diagnose --symptom-file` takes a pasted error without shell quoting.
Copy a line that would break an argument, for example:

```text
-v "HSA_STATUS_ERROR_INVALID_ISA" isn't it? $(echo ran > ran.txt) & echo ran > ran.txt
```

Then, in an empty directory, hand it over in each shell you have:

- bash (Linux or WSL): run `rocm diagnose --symptom-file - <<'EOF'`, paste,
  then type `EOF` on its own line.
- PowerShell (5.1 and 7): `Get-Clipboard -Raw > error.txt`, then
  `rocm diagnose --symptom-file error.txt`. Not `Get-Clipboard | rocm ...`:
  Windows PowerShell 5.1 pipes text to a program as ASCII and turns every
  other character into `?`.
- cmd.exe: save the paste to `error.txt` with an editor, then
  `rocm diagnose --symptom-file error.txt`.
- Any shell, nothing piped in: `rocm diagnose --symptom-file -`, paste at the
  prompt, and end the input as the hint printed on the first line says.
- A file named `-`: save the paste as `-` and run
  `rocm diagnose --symptom-file ./-`. It reports the same causes; a bare `-`
  would read standard input instead.

Expected result:

- Each run reports the same causes as `rocm diagnose --symptom-file error.txt`
  with the paste saved in `error.txt`, and exits 0.
- No `ran.txt` appears in the directory.
- `rocm diagnose --symptom-file no-such-file.txt`, the same flag on a binary
  file (an image, say) and on a file larger than 16 MiB each print one error
  naming the file and why, then the `Usage: rocm diagnose` line, and exit 2.
- In Windows PowerShell 5.1, `Get-Clipboard -Raw > error.txt` writes UTF-16;
  the same command reading that file still reports the same causes, and a
  paste with a non-ASCII character in it (`é`, `→`, a typographic quote)
  reports the same causes as in PowerShell 7.

## 15. Which Causes a Pasted Error Contributed To

`rocm diagnose --symptom` scores the catalog from the examined host's state and
the pasted text together, so a finding about the host can outrank the entry the
paste added to. Each match says whether the paste contributed to its score or
evidence; any keyword hit counts, however weak, so this is not a verdict that
the match explains the error. On any host (PowerShell:
`$env:HSA_OVERRIDE_GFX_VERSION = "11.0.0"` instead of the prefix):

```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0 rocm diagnose --symptom 'HSA_STATUS_ERROR_INVALID_ISA' --json
HSA_OVERRIDE_GFX_VERSION=11.0.0 rocm diagnose --symptom 'HSA_STATUS_ERROR_INVALID_ISA'
HSA_OVERRIDE_GFX_VERSION=11.0.0 rocm diagnose --json
```

- In the first, every entry in `matched` carries `symptom_matched`:
  `fix-2-unset-override` (raised by the override alone) is `false`, and
  `fix-1-arch` (raised by the pasted ISA error) is `true`.
- In the second, `fix-2-unset-override` has a line `source: the examined
  host's state alone; the symptom text did not contribute to it`, and
  `fix-1-arch` does not.
- In the third, with no `--symptom`, the field is still present and `false` on
  every entry, and the text form (the same command without `--json`) prints no
  `source:` line.

The e2e scenarios `diagnose-62`, `diagnose-63` and `diagnose-64` run these three
checks on every lane. On a desktop with an AMD APU beside a discrete AMD GPU
whose torch covers only the discrete one, `fix-9-igpu-dgpu` is credited with
the paste instead of `fix-1-arch` (see 15b).

### 15a. A GPU the container cannot reach ranks first

On WSL2 with Docker, start a container without the GPU device, which also
leaves it Docker's default 64 MiB `/dev/shm`, and diagnose from inside it with
a Linux `rocm` binary mounted in:

```bash
docker run --rm -v "$(command -v rocm)":/usr/local/bin/rocm:ro ubuntu:24.04 rocm diagnose
```

- `#1` is `fix-wsl-1-gpu-not-exposed`, whose evidence says this is a container
  that was not given `/dev/dxg`, even though `fix-19-shm-too-small` below it
  scores higher.
- The closing line tells you to run `rocm fix fix-wsl-1-gpu-not-exposed` and
  calls it the top-ranked cause; it does not name the shared-memory fix. Before
  ROCMAI-785 both the ranking and that line put `fix-19-shm-too-small` first.

The e2e scenario `diagnose-90` runs the ranking on a planted host on every
Linux lane, with a pasted out-of-memory error as the higher-scoring finding,
because a planted host cannot shrink `/dev/shm`.

### 15b. The architecture cause on an APU plus discrete GPU desktop

On Linux with an AMD APU beside an AMD discrete GPU (a Ryzen 7000 desktop with a
Radeon RX 7000 card, say), no managed runtime active for these three commands
(`rocm examine --json` shows `framework_source` as `path`), and a PyTorch ROCm wheel on `PATH` whose
`torch.cuda.get_arch_list()` names the discrete GPU's target and not the
integrated one's, with no `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` or
`CUDA_VISIBLE_DEVICES` in the environment:

```bash
rocm diagnose --json
rocm diagnose --symptom 'HSA_STATUS_ERROR_INVALID_ISA' --json
HIP_VISIBLE_DEVICES=0 rocm diagnose --symptom 'HSA_STATUS_ERROR_INVALID_ISA' --json
```

- In the first two, `fix-1-arch` is not in `matched` and `fix-9-igpu-dgpu` is:
  the integrated GPU is the one `fix-9-igpu-dgpu` advises hiding, so a wheel
  without it is not a fault, and an ISA error on this host is that GPU's.
- In the third, with a device mask set, `fix-1-arch` names the integrated
  GPU's target as missing from the arch list. Which GPU the mask leaves visible
  is not read, so its commands are comments only.

On a simulated desktop on every Linux lane, `diagnose-101` runs the first,
`diagnose-105` runs the second with a rocBLAS paste, `diagnose-102` runs the
third with `HIP_VISIBLE_DEVICES=1` and nothing pasted, and `diagnose-103`
checks that `CUDA_VISIBLE_DEVICES` counts as a mask. `diagnose-104` checks the
remedy for a managed runtime's torch, and the fix-1 unit tests in
[host.rs](../crates/rocm-core/src/diagnose/host.rs) cover its other routes on
fixtures. What a fixture cannot show is the install on real hardware: where
`fix-1-arch` advises `rocm install sdk --family <target>` as the line to run
(the torch it judged is a managed runtime's), run it, then check that `rocm
examine --json`'s `framework_arch_list` names the target.

## 16. Dashboard Chat With A Small-Context Local Model

Needs a local OpenAI-compatible endpoint serving a model with a small context
— llama.cpp's default `n_ctx` is 32768, which is the case this checks. The
point is that an answer survives a tool call that returns a lot of text.

```bash
rocm dash
```

In the Chat tab, ask `which LLMs can this machine support`, which is the
question that makes the model call `rocm_command` with `["model"]`.

Expected result:

- A written answer listing recommended models. Not
  `chat request failed: ... 400 Bad Request`, and not a raw JSON error body.
- The same question asked of `rocm mcp-call` returns the curated list, and the
  per-recipe diagnostics only when asked for:

  ```bash
  echo '{"args":["model"]}' > args.json
  rocm mcp-call rocm_command --arguments-file args.json | wc -c
  echo '{"args":["model","--verbose"]}' > args.json
  rocm mcp-call rocm_command --arguments-file args.json | wc -c
  ```

  The first is a few kilobytes and matches what `rocm model` prints in a
  terminal; the second is far larger.

- To see the truncation path, ask something that makes the model read a long
  service log (`rocm_command` with `["logs"]` on a host with a lot of history).
  The model's answer should say the output was partial and point at running the
  command in a terminal — it must not present a cut list as a complete one.

- To see the overflow message, point the Chat tab at an endpoint with a very
  small context (for example a `llama-server --ctx-size 2048` serving any small
  GGUF) and send any message. The transcript should read `This request is
  larger than the model's context window (N of M tokens). The assistant's
  built-in instructions and any long ROCm check result both count toward it.
  Try a more specific question, or use a model served with a larger context.`
  — and `rocm-cli.log` should still carry the provider's own body with
  `exceed_context_size_error` in it.

- The one-shot CLI reads the same way against the same endpoint:

  ```bash
  rocm chat --prompt "which LLMs can this machine support"
  ```

  `Error:` should be followed by that same sentence and nothing else — not
  `local provider returned HTTP/1.1 400 Bad Request`, and not the engine's JSON
  body. A refusal with no actionable cause is left as the engine wrote it and
  reads as `local provider returned <status line>: <the engine's body>`; the
  body is the part that used to be dropped, so whatever an endpoint refuses
  with here, the status line must never be the whole message.

  Both front ends are automated against a mock — `chat-24` drives the Chat tab
  and `chat-39` the one-shot CLI, asserting the same markers from the same
  constants — so what is left to check by hand here is that a real engine's
  refusal is recognised at all, not that the sentence is worded right.

- To see the context chosen on an integrated GPU (a Ryzen 4000/5000 laptop on
  Windows, whose Vega iGPU has no ROCm build, is the case it was written for),
  serve the built-in assistant (`rocm serve Qwen3-4B-Instruct-2507-GGUF`) and
  read the service log from `rocm services logs <service-id>`. It should show
  `Context window: N tokens, chosen from the model file and the X GiB of memory
  this integrated GPU shares with the operating system.` (N a multiple of 256,
  no more than 32768, and above the roughly 4,400 tokens the Chat tab's own
  prompt takes), followed by Lemonade's `n_ctx_slot = N` with the same N, not the
  4096 it picks when it cannot read memory. A plain greeting in the Chat tab
  should get an answer rather than the overflow message. On a host with a
  discrete GPU the `Context window:` line must be absent.

## 17. Serve Smoke Test Failure

Needs any engine `rocm serve` can start (the behaviour is not vLLM-specific) and
an interactive terminal: the smoke test and its summary run only there. The
behaviour under test is described in
[the README](../README.md#model-serving); the automated coverage is serve-60
(`@id:serve-smoke-failure-summary`) in
[model_serving.feature](../tests/e2e-cucumber/features/model_serving.feature)
and the `serve_smoke_test` tests in [providers.rs](../apps/rocm/src/providers.rs).

The repeatable route is the E2E scenario, which needs no GPU but runs on Linux
and WSL only (`@requires-os:linux`):

```bash
cargo xtask e2e -- -n "serve-60"
```

(`@id:serve-smoke-failure-summary`.)

By hand, a failing first chat request is hard to provoke (the engine has to pass
its readiness probe and then fail or die on the first chat request), so check the
points below when you see it, for example after an engine is killed right as it
becomes ready:

- The heading reads `Deployment summary (smoke test failed)`, not
  `Deployment summary`.
- The `status` row reads `started, smoke test failed`, not `ready`.
- `time to first token` and `throughput (approx)` read `n/a`, and a `note:` line
  gives a one-line reason and names `rocm logs --service <id>`.
- The command exits 0 and ROCm CLI does not stop the server. If the engine died
  there is no server left: `rocm logs --service <id>` still shows its output, and
  the next `rocm services list` finds the engine gone and records the service as
  `stopped` (or `failed` for AIM), so it drops out of the default list and shows only under
  `rocm services list --all`. If the engine is still up and only the chat request
  failed, the service stays listed and its recorded status stays `ready`.
- `rocm serve <model> --no-smoke-test` prints the plain `Deployment summary` with
  no smoke-test note, and re-running against an already-running service prints
  the `(already running)` summary with no smoke-test note.
- An error the engine sends as a `data:` payload inside a `200` stream is
  detected: the summary reads `started, smoke test failed` with the engine's
  message. Some failures are deliberately not detected and still read as `ready`
  (a `200` answer with no `data:` line, a close-delimited stream cut after a
  token); the full list is in the docs of `run_smoke_test` and `SmokeOutcome`
  in [serve_summary.rs](../apps/rocm/src/serve_summary.rs).
- A reasoning model that spends its small token budget before emitting any
  content is not a failure: the summary stays `ready` with the two metric rows
  `n/a` and no smoke-test note.

## 18. `rocm fix` When A Step Does Not Finish Or A Read Fails

The automated scenarios (`diagnose-15`, `diagnose-68` on bare-metal Linux;
`diagnose-39`, `diagnose-69`, `diagnose-70` on Windows) cover these; repeat
them by hand on a release build.

Linux, a helper that never finishes. Stand a hanging `sudo` in for the real
one, on a `PATH` that holds nothing else (so the run is not as root and changes
no group). The fix reads the owner of `/dev/kfd` and the host's groups before it
runs anything, so `stat` and `getent` stand-ins answer `render`, and `render`
and `video`:

```bash
ROCM=$(command -v rocm)
FAKE=$(mktemp -d)
printf '#!/bin/sh\nexec /bin/sleep 600\n' > "$FAKE/sudo"
printf '#!/bin/sh\nexit 1\n' > "$FAKE/usermod"
printf '#!/bin/sh\necho "crw-rw----|root|render"\n' > "$FAKE/stat"
printf '#!/bin/sh\necho render:x:110:\necho video:x:44:\n' > "$FAKE/getent"
chmod +x "$FAKE/sudo" "$FAKE/usermod" "$FAKE/stat" "$FAKE/getent"
PATH="$FAKE" "$ROCM" fix fix-4-render-group --yes; echo "exit $?"
```

Expected result:

- After about a minute, stderr says ``sudo usermod timed out after 60s and was
  stopped; group membership may or may not have changed. Check with
  `id -nG <user>`, then re-run `rocm fix fix-4-render-group` if it did not.``
- The exit code is 4. Nothing says `NOT changed`, and there is no
  `Added <user> to render,video.` line.
- `pgrep -f 'sleep 600'` finds nothing afterwards.

Linux, no group to name. Make `stat` answer `UNKNOWN` (a group with no name)
and take `render` out of the `getent` stand-in, then preview the fix:

```bash
printf '#!/bin/sh\necho "crw-rw----|root|UNKNOWN"\n' > "$FAKE/stat"
printf '#!/bin/sh\necho video:x:44:\nexit 2\n' > "$FAKE/getent"
PATH="$FAKE" "$ROCM" fix fix-4-render-group --dry-run; echo "exit $?"
```

Expected result: there is no `Will run:` line, stderr says ``No group to add
<user> to: /dev/kfd is owned by 'UNKNOWN', which is not a group name, and the
host has no 'render' group. Nothing was changed.``, and the exit code is 3.
With the `getent` stand-in removed, stderr instead says ``Could not read the
current group database: getent could not be started: it was not found; nothing
was changed.`` and the exit code is 4.

Windows, a read that fails. In a PowerShell window, empty `PATH` for that window
only and start `rocm.exe` by its full path:

```powershell
$rocm = (Get-Command rocm).Source
$env:Path = ''
& $rocm fix fix-2-unset-override --yes; "exit $LASTEXITCODE"
& $rocm fix fix-9-igpu-dgpu --device-index 1 --dry-run; "exit $LASTEXITCODE"
& $rocm fix fix-2-unset-override --dry-run; "exit $LASTEXITCODE"
& $rocm fix fix-6-path --dry-run; "exit $LASTEXITCODE"
```

Expected result:

- fix-2 prints `Could not read the current User HSA_OVERRIDE_GFX_VERSION:
  PowerShell could not be started: it was not found; nothing was changed.` on
  stderr and exits 4. It does not print `No persistent HSA_OVERRIDE_GFX_VERSION
  found` or `You're done`.
- fix-9, a dry run here, prints the same line for `HIP_VISIBLE_DEVICES`, exits
  4, and prints no `Plan: persist HIP_VISIBLE_DEVICES` line (the catalog entry
  that starts `Fix:` is still printed before it). It is run as a dry
  run because the empty `PATH` hides PowerShell but not `setx.exe`: a fix-9 that
  wrongly went on would set your real User-scope value.
- The fix-2 dry run stops the same way: exit 4 and the read-failure line, after
  the catalog entry, with no `The CLI runs (arguments, not a line to paste)`
  line.
- fix-6 (needs a HIP SDK install; without one it exits 3 before reading)
  prints `Could not read the current User PATH: PowerShell
  could not be started: it was not found; nothing was changed.`, exits 4, and
  prints no `Plan: prepend` line.
- Close the window afterwards; the empty `PATH` was only that window's.

## 19. Settings Changed From Several Terminals At Once

Commands that change settings take turns on `config.json`, so none of them
undoes another's change. Scenario `config-12` checks this on the mock lane; this
is the same check by hand. It runs on a scratch config, data and cache folder,
set only inside the loops, so your own settings and audit log are untouched and
your shell is left as it was. The scratch folder is removed at the end.

In PowerShell:

```powershell
$scratch = Join-Path $env:TEMP "rocm-config-race"
$jobs = @(
  @('set-default-engine', 'lemonade', 'aim', 'default_engine'),
  @('set-telemetry', 'local', 'off', 'telemetry.mode'),
  @('set-permissions', 'ask', 'full-access', 'permissions.mode')
) | ForEach-Object {
  Start-Job -ArgumentList $_, $scratch -ScriptBlock {
    param($w, $scratch)
    $env:ROCM_CLI_CONFIG_DIR = "$scratch\config"
    $env:ROCM_CLI_DATA_DIR = "$scratch\data"
    $env:ROCM_CLI_CACHE_DIR = "$scratch\cache"
    $lost = 0
    $failed = 0
    for ($i = 0; $i -lt 50; $i++) {
      $value = $w[1 + ($i % 2)]
      if ($i -gt 0) {
        $json = Get-Content "$scratch\config\config.json" -Raw | ConvertFrom-Json
        $found = $json
        foreach ($part in $w[3].Split('.')) { $found = $found.$part }
        $previous = ($w[1 + (($i - 1) % 2)]).Replace('-', '_')
        if ($found -ne $previous) { $lost++ }
      }
      rocm config $w[0] $value | Out-Null
      if ($LASTEXITCODE -ne 0) { $failed++ }
    }
    "$($w[0]): lost $lost, failed $failed"
  }
}
$jobs | Wait-Job | Receive-Job
Get-ChildItem "$scratch\config" | Select-Object -ExpandProperty Name
Remove-Item -Recurse -Force $scratch
```

In WSL or on Linux (needs `jq`):

```bash
scratch=$(mktemp -d)
writer() {  # setter, its two values, where the setting sits in config.json
  local lost=0 failed=0 i value previous
  for i in $(seq 0 49); do
    if [ $((i % 2)) -eq 0 ]; then value=$2 previous=$3; else value=$3 previous=$2; fi
    if [ "$i" -gt 0 ] && [ "$(jq -r "$4" "$scratch/config/config.json")" != "${previous//-/_}" ]; then
      lost=$((lost + 1))
    fi
    ROCM_CLI_CONFIG_DIR=$scratch/config ROCM_CLI_DATA_DIR=$scratch/data \
      ROCM_CLI_CACHE_DIR=$scratch/cache rocm config "$1" "$value" >/dev/null \
      || failed=$((failed + 1))
  done
  echo "$1: lost $lost, failed $failed"
}
writer set-default-engine lemonade aim .default_engine &
writer set-telemetry local off .telemetry.mode &
writer set-permissions ask full-access .permissions.mode &
wait
ls "$scratch/config"
rm -rf "$scratch"
```

Expected result:

- Each loop prints `lost 0, failed 0`.
- The scratch config folder lists `config.json` and `config.json.lock`; the
  lock file is expected and stays beside the settings.

## 20. Curated Models Narrowed To This Machine

Needs three hosts to be meaningful: a large discrete GPU (an MI300X), a small
discrete GPU (a 16 GiB Radeon or similar), and **an APU** (a Ryzen 7 4700U, a
Strix Halo, or any integrated part). The mock lane covers the logic against a
planted host — a simulated APU's sysfs under `ROCM_CLI_TEST_HOST_ROOT`.

Do not read the self-hosted `e2e-gpu-strix-ubuntu` lane as covering the APU
case. It is where these scenarios *would* run on real gfx1151 hardware, but it
is not a required check and it never starts on a pull request at all: its `if:`
in `.github/workflows/e2e-selfhosted.yml` excludes `pull_request` and
`merge_group` outright, leaving `push` to `main`/`release/**`, dispatch and
nightly. So it did not run on the change that wrote this section, and a free
runner would not have changed that. Even when it does run it proves less than it
looks: the planted root answers every probe there too, so the CLI is reading the
fixture rather than the machine under it. This section is the only check of the
listing against an APU's *own* readings, and nothing in CI substitutes for it.

The APU case is the one this section was waiting on. `rocm` now reads an
integrated part's shared pool through `Unified { gtt_total_gib }` (`rocmai-912`
/ #1054), so an APU is narrowed on that pool rather than taking the unmeasured
branch. The pool is a ceiling the operating system draws on too, which is why
the listing qualifies it rather than presenting it as memory set aside for the
model.

```bash
rocm model
```

Expected result, on the large host:

- The large models are still listed — the 54 GiB and 62 GiB recipes appear, not
  only the small ones.
- The listing ends with `Narrowed to what this machine can run`, possibly
  followed by a count of further models that also fit.

Expected result, on the small host:

- The models listed are ones this machine's GPU memory can hold. On a 16 GiB
  discrete card that means the smaller recipes, and none of the 17 GiB-and-larger
  ones.
- No row says `needs a larger GPU`: a recommendation and a refusal cannot both
  be true of the same row.

Expected result, on the APU host:

- The models listed are ones its shared pool can hold. On a 4700U, whose pool
  reads around 7.7 GiB, that means the small GGUF recipes and none of the
  17 GiB-and-larger ones.
- The closing note names the narrowing *and* says the memory is shared:
  `That figure is a ceiling on memory this GPU shares with the operating system,
  not memory set aside for it: how much is free depends on what else is running.`
- Cross-check the figure it narrowed on -- `rocm model --verbose` prints it as
  `reason: shared GPU memory pool N GiB`, on each row that declares a minimum;
  the recipes declaring none say so instead, and the curated listing carries no
  number at all -- against `rocm diagnose --model <model>` on the same host. Off
  WSL the two read the pool through the same classifier, so a disagreement is a
  bug in one of the two call sites. On WSL they are allowed to differ, for the
  reason `host_model_listing_facts` documents: the listing takes a gfx target as
  evidence of a GPU, where the diagnosis asks the examination's `rocm_sees_gpu`.

Expected result, on a host whose GPU memory cannot be read (no amd-smi reading,
a GPU the CLI cannot measure, or an APU whose aperture is unreadable — an older
kernel, a container, a driver that does not report it):

- The list is *not* narrowed, and ends with `This machine's GPU memory could not
  be read, so these are not filtered to what it can run.` An unmeasured machine
  must not be told its options are narrow — and sharing memory is not the same
  as having a readable amount of it.

Then ask the assistant the same question, which must get the same answer:

```bash
echo '{"args":["model"]}' > args.json
rocm mcp-call rocm_command --arguments-file args.json
```

- The recipes listed match what `rocm model` printed in the terminal, narrowing
  and closing note included.

## 21. Uninstall Safety

Run these in a throwaway home on Linux or WSL, never against your real one, and
only with `--dry-run` where the step says so. Each block starts a fresh sandbox:

```bash
export SANDBOX=$(mktemp -d)
export HOME=$SANDBOX/users/home ROCM_CLI_CONFIG_DIR=$SANDBOX/users/home/.rocm/config \
  ROCM_CLI_DATA_DIR=$SANDBOX/users/home/.rocm/data ROCM_CLI_CACHE_DIR=$SANDBOX/users/home/.rocm/cache
mkdir -p "$HOME/Documents" "$ROCM_CLI_CONFIG_DIR"
echo keep > "$HOME/Documents/keep.txt"
```

A protected data folder is refused (dry run only):

```bash
ROCM_CLI_DATA_DIR=/ rocm uninstall --dry-run --keep-binaries
```

Expected result: the review lists `data: / is the top of the filesystem (set
by ROCM_CLI_DATA_DIR)` under "Refused", never under the items to remove, ends
with `This uninstall would be refused. Point ROCM_CLI_DATA_DIR at a folder of
ROCm CLI's own, or re-run with --keep-data ...`, and the command exits
non-zero.

The home folder as the data folder is refused for real, and the advised flag
works:

```bash
ROCM_CLI_DATA_DIR=$HOME rocm uninstall --yes --keep-binaries
ROCM_CLI_DATA_DIR=$HOME rocm uninstall --yes --keep-binaries --keep-data
```

Expected result: the first command exits non-zero with `uninstall refused,
nothing was removed: the data folder <home> is your home folder (set by
ROCM_CLI_DATA_DIR) ...`, and `$HOME/Documents/keep.txt` and the config folder
are both still there. The second exits 0, removes the config folder, and leaves
`keep.txt` alone.

The same holds when the setting does not spell out the home folder:

```bash
(cd "$HOME" && ROCM_CLI_DATA_DIR=. rocm uninstall --yes --keep-binaries)
```

Expected result: exit non-zero with `the data folder . is your home folder
(set by ROCM_CLI_DATA_DIR; resolves to <home>)`, and `keep.txt` is still there.

In the dashboard, `/uninstall --keep-data` previews and `/uninstall --apply
--keep-data` runs the uninstall with the data folder left out; with
`ROCM_CLI_DATA_DIR=$HOME` the preview no longer reports a refusal. With
`setup.therock_venv` pointing at the home folder instead (and
`ROCM_CLI_DATA_DIR` unset), the dashboard's refusal names
`setup.therock_venv`, not `ROCM_CLI_DATA_DIR`, and leads with `--keep-data`.

A folder outside the home folder needs ROCm CLI's marker:

```bash
mkdir -p "$SANDBOX/srv/rocm"
ROCM_CLI_DATA_DIR=$SANDBOX/srv/rocm rocm uninstall --dry-run --keep-binaries
touch "$SANDBOX/srv/rocm/.rocm-cli-root"
ROCM_CLI_DATA_DIR=$SANDBOX/srv/rocm rocm uninstall --dry-run --keep-binaries
```

Expected result: the first preview refuses the data folder as `outside your
home folder and not marked as ROCm CLI's own` and names the
`.rocm-cli-root` file to create; after creating it, the second lists the data
folder for removal. A system folder such as `/usr/local`, or a shared one such
as `/var/lib` or `/opt`, is refused in a dry run whatever is in it, and the
refusal does not offer the marker.

A shared cache inside the cache folder is named as deleted (dry run):

```bash
mkdir -p "$HOME/.cache/uv" "$HOME/.cache/huggingface/hub"
ROCM_CLI_CACHE_DIR=$HOME/.cache rocm uninstall --dry-run --keep-binaries
```

Expected result: under "Please review", `the uv package cache WILL BE DELETED`
and `downloaded model files WILL BE DELETED`, each naming the cache folder and
`--keep-cache`. With the default cache folder the same two caches are reported
as `not removed` instead.

A symlinked cache folder written with a trailing slash is unlinked, not
emptied:

```bash
mkdir -p "$SANDBOX/real-cache" && touch "$SANDBOX/real-cache/keep"
ln -s "$SANDBOX/real-cache" "$SANDBOX/rocm-cache"
ROCM_CLI_CACHE_DIR=$SANDBOX/rocm-cache/ \
  rocm uninstall --yes --keep-binaries --keep-config --keep-data
```

Expected result: exit 0, `removed cache <sandbox>/rocm-cache`, the link is
gone, and `real-cache/keep` is still there.

## 22. vLLM SDK 10.1 Retained Stack and 10.2 Discovery

On a Linux or WSL host with a supported AMD GPU and an installed ROCm 10.1
wheel runtime, record that runtime's exact `torch`, `torchvision`, and
`torchaudio` versions before reinstalling vLLM. Run
`rocm engines install vllm --runtime-id <runtime_key> --yes --reinstall`.
Verify the three versions remain unchanged, retain their `+rocm10.1` local
tags, and are realigned from the wheel index recorded in the runtime manifest
rather than rediscovered by series. The selection is implemented by
`torch_stack_pins` and `torch_index_url_for` in
[install.rs](../engines/vllm/src/install.rs).

If the companion index resolves a wheel tagged for another ROCm line and
serves the same release as a plain wheel, check that the recovery warning
names the original pin and strict `===` replacement and the installed
companion has the plain version. If the plain wheel is absent, expect refusal
before package installation. Finally, serve a small model with vLLM on that
runtime and confirm GPU inference succeeds. The offline checks are the
scenarios in
[vllm_companion.feature](../tests/e2e-cucumber/features/vllm_companion.feature);
they do not replace this live GPU acceptance check.

Where a ROCm 10.2 wheel runtime is also installed, and the highest `0.32` vLLM
build on the 10.2 row's `vllm_index_url` (in
[discover_builds.rs](../engines/vllm/src/discover_builds.rs)) is a `.rocm103`
one, run the same reinstall with that runtime's key. Check that the install
output notes the skipped `.rocm103` builds, and that
`<runtime>/bin/python -c "import importlib.metadata as m; print(m.version('vllm'))"`
prints a version that does not end in `.rocm103`.

## 23. One-Shot Local Chat With No Built-In Assistant Running

The automated scenarios (`chat-26` to `chat-30`) cover these against a mock
server; repeat them by hand with a real one. Start a server for any model that
is not the built-in assistant, for example
`rocm serve 'unsloth/Qwen3-0.6B-GGUF:Q4_K_M' --engine lemonade --wait`, and make
sure the built-in assistant (`Qwen3-4B-Instruct-2507-GGUF`) is not running.

```bash
rocm chat --provider local --prompt "What is 17*23?"; echo "exit=$?"
rocm chat --tools --provider local --prompt "What is 17*23?"; echo "exit=$?"
rocm chat --provider local --model nobody/serves-this --prompt "Hello"; echo "exit=$?"
rocm chat --tools --provider local --model '<name>' --prompt "What is 17*23?"; echo "exit=$?"
```

Expected result for each: nothing on standard output, exit non-zero, and an
error on stderr that says a local server is running and lists it by the name
`--model` takes. The first prints a `rocm chat --provider local --model <name>
--prompt …` command, and running that command answers. The second prints the
same command without `--tools` and says why it is left out. The third says no
ready server serves `nobody/serves-this`. The fourth, with `<name>` the
server's name from that list, says `--tools` uses only the built-in assistant
even when `--model` names another model, and does not say "Without --model".
With no server running at all, the first command prints `No local assistant is
running yet.` on stderr and exits non-zero.

## 24. Interactive Chat With A `--provider` Flag

The automated scenario (`chat-32`) drives this through a pseudo-terminal with
the offline assistant; repeat it by hand in a real terminal. The interactive
chat chooses its own provider, so a `--provider` given with it is not applied.

```bash
rocm chat --provider anthropic
```

Expected result: the chat opens. The terminal switches to the chat's own
screen, so the one line the command wrote to stderr before that, `note:
--provider is not applied in the interactive chat, which chooses its own
provider; switch with /provider <name>`, is on the normal screen and is read
when you quit the chat with `/quit` and the terminal returns to it.
Inside the chat, `/provider <name>` switches the provider. Repeat with
`rocm chat` (no flag): no note. Repeat with `rocm chat --provider anthropic
--prompt "Hello"` or with input piped in: no note, and the flag is honored.

## 25. A Machine With An AMD GPU And An NVIDIA GPU

The automated scenarios (`diagnose-106` to `diagnose-110`) simulate this machine
with a stand-in `lspci` on Linux. Repeat the checks below on a real machine with
one card of each vendor, on Linux and on Windows, the platform no scenario
covers; the entry does not run on WSL2, and on Linux it needs `lspci`
(pciutils). Start from a shell with none of `CUDA_VISIBLE_DEVICES`,
`HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` set, since a CUDA setup often
exports the first from a shell profile.

```bash
rocm diagnose --json
CUDA_VISIBLE_DEVICES=1 rocm diagnose --json
CUDA_VISIBLE_DEVICES=1 HIP_VISIBLE_DEVICES=1 rocm diagnose --json
CUDA_VISIBLE_DEVICES=1 HIP_VISIBLE_DEVICES=0 rocm diagnose --json
CUDA_VISIBLE_DEVICES= rocm diagnose --json '--symptom=RuntimeError: No HIP GPUs are available'
CUDA_VISIBLE_DEVICES=1 rocm diagnose --json "--symptom=ValueError: Inconsistent GPU visibility env vars: HIP_VISIBLE_DEVICES='0' vs CUDA_VISIBLE_DEVICES='1'."
```

On Windows, set each variable in PowerShell (`$env:CUDA_VISIBLE_DEVICES = '1'`)
before the same command, and remove both with
`Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue`
before the next one. PowerShell cannot hold an empty variable (assigning `''`
removes it), so skip the empty-list check there.

Expected result:

- With no variable set, and with the same list in both, `matched` does not list
  `fix-26-mixed-vendor-gpus`.
- With `CUDA_VISIBLE_DEVICES=1` alone, it is listed below `min_score_for_match`
  with evidence containing `CUDA_VISIBLE_DEVICES=1 is set and
  HIP_VISIBLE_DEVICES is unset`.
- With `HIP_VISIBLE_DEVICES=0` beside it, it is listed on Linux with evidence
  containing `are both set and differ`, and not listed on Windows.
- With the pasted no-device error under an empty list, and with the pasted vLLM
  refusal on Linux, it clears `min_score_for_match`, `has_match` is true, and
  its evidence ends with `the pasted error is the failure this setting
  produces`. On Windows the pasted vLLM refusal leaves it below
  `min_score_for_match`: vLLM does not run there.

On a machine that also has an AMD APU, `fix-9-igpu-dgpu` says `runtime sees BOTH
GPUs` with no variable set, and not with any of them set; on Windows,
`ROCR_VISIBLE_DEVICES` does not count, since Windows HIP has no ROCr layer.

Then check the claim the entry rests on with `hipInfo`, which lists the devices
HIP sees and reads no device variable of its own: on Windows
`& "$env:HIP_PATH\bin\hipInfo.exe"`, on Linux `hipInfo` where the ROCm install
has it. On a machine with one AMD GPU and `HIP_VISIBLE_DEVICES` unset, it lists
no device with `CUDA_VISIBLE_DEVICES=1`, and the AMD GPU with the variable
unset. Any other result means HIP no longer reads `CUDA_VISIBLE_DEVICES` the
way the entry says it does.

## 26. Diagnosing A Project's Own Python Environment

The automated scenarios `diagnose-111`, `diagnose-116`, `diagnose-119`
and `diagnose-120` answer the torch probe with a stand-in
interpreter, and `diagnose-112` to `diagnose-115` and `diagnose-117` are hints
and refusals that read no project torch, so a real
torch is checked here, on a machine with an AMD GPU ROCm supports and no
NVIDIA GPU. Make two environments outside any managed runtime.

Linux:

```bash
python3 -m venv cpu-env
cpu-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m venv rocm-env
rocm-env/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm<X.Y>
```

With `<X.Y>` the ROCm release `rocm examine --verbose` reports, or a different one to
test a mismatch. ROCm 10 has no released PyTorch index yet: use
`--pre` and `whl/nightly/rocm10.0` for it.

Windows (PowerShell), with the ROCm wheel from TheRock's Windows index for
your HIP SDK release in place of the second install line:

```powershell
py -m venv cpu-env
cpu-env\Scripts\python.exe -m pip install torch torch-directml
py -m venv rocm-env
rocm-env\Scripts\python.exe -m pip install torch --index-url <TheRock Windows index>
```

Run `rocm diagnose --python cpu-env --top 30`, then
`rocm diagnose --python rocm-env --top 30`, then activate `cpu-env`
(`source cpu-env/bin/activate`, or `cpu-env\Scripts\Activate.ps1`) and run
`rocm diagnose --top 30` with no flag.

Expected result:

- Each `--python` report opens with `Python environment:` and the
  interpreter it read (`from --python`), then the torch version and its build.
- For `cpu-env`, the build is `a CPU-only build` (on Windows, `a CPU-only
  build, with torch-directml beside it`), `HIP runtime library loaded` is
  `none found`, and `fix-8-wheel-rocm` is listed with `torch <version> is a
  CPU-only build` and a note to run `pip` as that environment's interpreter.
- For `rocm-env`, the build is `a ROCm build (HIP <version>)` and
  `HIP runtime library loaded` names the `libamdhip64.so` (`amdhip64_*.dll` on
  Windows) torch loaded, inside `rocm-env`'s packages. `fix-8-wheel-rocm` is
  not listed for it whatever the system's release: a torch that loads its own
  HIP from its Python packages is not compared with the system's.
- The activated run prints no `Python environment:` line and reads the
  managed runtime's torch, or the `python` on `PATH` with no runtime. A note
  on stderr names `rocm diagnose --python <cpu-env>`, the path quoted for the
  shell; pasting that command reads `cpu-env`.
- Inside `rocm engines shell <engine>`, `rocm diagnose` prints no
  `Python environment:` line: that environment is the CLI's own.
- `rocm diagnose --python no-such-dir` prints `--python: no Python interpreter
  at ...` and exits non-zero. With `VIRTUAL_ENV` set to a folder that holds no
  interpreter, `rocm diagnose` prints no note.
- On Windows, make a third environment as `cpu-env` was made, inside a folder
  whose name has an accented letter (an `e` with an acute accent), and repeat
  the `--python` run and the activated run with it from a console on the OEM
  code page (`chcp 437`). Every line is plain ASCII: the letter prints as
  `\u{e9}`, and in place of the path the note gives two
  commands, one with `$env:VIRTUAL_ENV` for PowerShell and one with
  `"%VIRTUAL_ENV%\."` for `cmd.exe`. Pasting the one for your shell reads that
  environment.

## 27. An APU's Unified Memory Limits (Linux)

Needs a machine whose only AMD GPU is integrated — a Strix Halo, Strix Point,
Phoenix or Rembrandt part. Nothing in CI has one, and the e2e scenarios
(`diagnose-126` to `diagnose-130`, and `diagnose-136`) plant a simulated one,
so this is the only
check of `fix-25-apu-unified-memory` against real firmware and a real driver.

First, read what the machine has:

```bash
cat /proc/cmdline
rocm examine --json | grep -E 'gttsize|pages_limit|system_ram_gib'
rocm diagnose --top 20
```

Expected result: `amdgpu_gttsize_mib`, `ttm_pages_limit` and `system_ram_gib`
report what `/proc/cmdline` and `free -g` say — `null` for a parameter the
command line does not carry. On a machine with neither parameter set,
`rocm diagnose` lists `fix-25-apu-unified-memory` with a WEAK score: an
untuned aperture is a tuning opportunity, not a fault, so it must not be
reported as an established cause.

Then make the pair disagree. Add both parameters to
`GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, with the page limit
deliberately too small for the aperture (`256` pages per MiB), run
`sudo update-grub` and reboot:

```text
amdgpu.gttsize=32768 ttm.pages_limit=2097152
```

Expected result: `rocm diagnose` reports `fix-25-apu-unified-memory` as a
match, and its evidence names `capped at 8192 MiB` — the ceiling the page limit
really imposes, not the 32768 MiB the aperture asks for. The plan offers a pair
sized to this machine's usable RAM (three quarters of it, rounded down to a
whole GiB, with the page limit the MiB figure x 256), says it needs sudo and a
reboot, and leaves the BIOS carve-out in the notes rather than among the
commands. `rocm fix fix-25-apu-unified-memory` prints the plan and changes
nothing. The evidence also says the pair was read off the boot command line, and
that either parameter can instead be set as a module option in
`/etc/modprobe.d/` — which is in force from module load and never appears on
`/proc/cmdline`, so one reported as "not set" may still be in force. Check that
sentence is present on this host, and check it is present again after removing
both parameters from `GRUB_CMDLINE_LINUX_DEFAULT` and rebooting: the arm that
reports neither parameter set is the one the caveat matters most on.

Then confirm the values it points at. `cat /sys/module/ttm/parameters/pages_limit`
(or `/sys/module/amdttm/parameters/pages_limit` with the out-of-tree driver) and
`cat /sys/module/amdgpu/parameters/gttsize` show what is actually in force,
whichever way it was set, so they should agree with the command line on this
host. Note which of the two TTM directories exists here. Writing to
`pages_limit` is *not* a way to change the aperture: it is mode `0644`, but its
only live reader is `ttm_tt_populate`'s swap-out loop, and both the GTT aperture
and KFD's `max_ttm_mem_limit` are fixed at init — a GRUB edit plus a reboot
remains the only route, which is what the plan offers.

"Usable" rather than "installed" is the figure to check it against: the pair is
sized from `MemTotal`, which is what `free -g` totals and is already net of the
BIOS carve-out, so on a board with 32 GiB fitted and a 4 GiB carve-out the plan
sizes against roughly 28 GiB, not 32. That is deliberate — the kernel derives
its own host-memory ceiling from the same number. On a machine with less than
about 8 GiB usable the plan offers no pair at all and says why instead; an APU
small enough to hit that is unlikely to be on hand, so it is covered by unit
tests rather than here.

Finally, apply the pair the plan offered, reboot, and run the verify line it
printed:

```bash
grep -o 'amdgpu\.gttsize=[0-9]*' /proc/cmdline && grep -o '\(amd\)\?ttm\.pages_limit=[0-9]*' /proc/cmdline
```

Expected result: it prints both parameters with the values the plan offered,
and exits 0. Worth checking the other half too, because the point of the `&&`
is that one parameter is not enough: drop `ttm.pages_limit` from
`GRUB_CMDLINE_LINUX_DEFAULT`, reboot, and the same line must print only
`amdgpu.gttsize` and exit non-zero. With both set, `rocm diagnose` no longer
reports the entry as a match. Then load a model
larger than the old ceiling but inside the new one (`rocm serve <model>`) and
check the kernel log:

```bash
journalctl -k --no-pager -n 400 | grep -i 'svm mapping failed'
```

Expected result: nothing. Before the change, loading that model prints
`amdgpu: SVM mapping failed, exceeds resident system memory limit` and
`rocm diagnose` quotes that line back as the cause. On a machine where the line
is in an older boot's log rather than this one's, the report must say the
*recent* kernel log was read — it must never say the machine has had no such
failure.
