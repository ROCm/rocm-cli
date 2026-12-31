<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ROCm CLI

![ROCm](https://img.shields.io/badge/ROCm-Enabled-green)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.TXT)

```
 ██████╗  ██████╗  ██████╗███╗   ███╗     ██████╗██╗     ██╗
 ██╔══██╗██╔═══██╗██╔════╝████╗ ████║    ██╔════╝██║     ██║
 ██████╔╝██║   ██║██║     ██╔████╔██║    ██║     ██║     ██║
 ██╔══██╗██║   ██║██║     ██║╚██╔╝██║    ██║     ██║     ██║
 ██║  ██║╚██████╔╝╚██████╗██║ ╚═╝ ██║    ╚██████╗███████╗██║
 ╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝     ╚═╝     ╚═════╝╚══════╝╚═╝

        Local AI on AMD GPUs — one install, zero setup
```

ROCm CLI is a command-line tool for setting up and running local AI on AMD GPUs, with a
full-screen terminal user interface (TUI) dashboard for GPU telemetry, model serving, and chat.

It ships as prebuilt binaries (`rocm` and `rocmd`) for Linux and Windows
(x86_64), needs no Python, Rust, or existing ROCm install, and includes
inference engine adapters for Lemonade, vLLM, and AIM.

<!-- GitHub-only: every docs/rocm-docs/ wrapper that includes README text
starts at or below the platform-support-table-start marker (install/installation.md
and compatibility.md start exactly at it), so the site never links to itself.
Keep this link above the marker. -->
For the full documentation, see the
[ROCm CLI documentation](https://rocm.docs.amd.com/projects/rocm-cli/en/latest/).

> [!IMPORTANT]
> **Tech Preview:** This software is provided as-is, without warranty or
> guarantee of stability. APIs, commands, and behavior might change without
> notice. Intended for experimentation and early feedback only.

<!-- platform-support-table-start -->
| Platform | Prebuilt binary | Notes |
|---|---|---|
| Linux (x86_64) | Yes | Ubuntu 24.04 or newer; full support |
| Windows (x86_64) | Yes | Engine support and the live dashboard differ from Linux; see below |
| WSL2 (x86_64) | Yes (Linux binary) | Ubuntu 24.04 or newer |
| macOS | No | No official installer, release, CI, or QA coverage |
<!-- platform-support-table-end -->

For WSL2 setup and diagnosis, see [docs/wsl.md](docs/wsl.md).

Which engines run on which platform is in the
[compatibility matrix](https://rocm.docs.amd.com/projects/rocm-cli/en/latest/compatibility.html).
What the live dashboard shows on Windows, which is less than on Linux and WSL2,
is in [Interactive interfaces](#interactive-interfaces).

The minimum supported Linux release, native or under WSL2, is Ubuntu 24.04. On
other distributions the equivalent requirement is glibc 2.38 with
`GLIBCXX_3.4.32`, and OpenSSL 3.0.0 or newer (`libssl.so.3`): that is what the
Lemonade release ROCm CLI pins is linked against. A newer Lemonade release can
need a newer glibc and OpenSSL than this, which is why ROCm CLI installs the
pinned release and not the latest.
Ubuntu 22.04 ships glibc 2.35 and cannot run the Lemonade engine; Ubuntu 24.04
provides glibc 2.39, `GLIBCXX_3.4.33` and OpenSSL 3.0.13.

On an older host, `rocm engines install lemonade` stops before downloading
anything and says what falls short: the glibc version Lemonade needs and the
newest the host's `libc.so.6` provides, or that the host has no `libssl.so.3`,
the library of OpenSSL 3. That check reads glibc and OpenSSL only;
`GLIBCXX_3.4.32` (libstdc++) is not checked. Where Lemonade is already
installed, the same check refuses to reinstall it or start it, and says the
installed copy was left as it is.

The check reads the `ldconfig` cache. A host that provides these libraries some
other way (`LD_LIBRARY_PATH`, a Nix or Guix profile) can set
`ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK=1`: the shortfall is then printed
as a warning and Lemonade goes ahead.

## Manifesto

ROCm CLI exists to make an AMD GPU the easiest place to run AI, not the
hardest. These are the goals we build toward. As a Tech Preview the tool does
not meet all of them yet; where it falls short, that is a bug to fix, not a
different goal.

1. **From bare metal to inference in minutes.** A fresh machine with an AMD
   GPU should get to a served model in a few commands and a few minutes (see
   [Driver installation](#driver-installation) and
   [Configure ROCm and serve a model](#configure-rocm-and-serve-a-model)). A
   step that needs a manual workaround is a gap in the tool, not homework for
   the user.
2. **Every AMD GPU, with an honest answer.** We aim to support the whole AMD
   line: Instinct accelerators in the datacenter, Radeon cards on the desk,
   and Ryzen AI APUs such as Strix Halo in laptops and mini-PCs, on Linux,
   Windows, and WSL2. Where we know a GPU has no ROCm build, we say so rather
   than install one meant for a different GPU.
3. **Rock solid.** Correctness comes before features. We test on real AMD
   hardware and review new user-visible behavior against an executable
   scenario. Releases are checksummed and signed, and the install scripts
   verify what they download. A failure partway through should never leave
   your system half-changed.
4. **The GPU or nothing.** There is no CPU fallback. If a model cannot run
   on your GPU, serving fails rather than quietly running it somewhere
   slower. Use `rocm diagnose --model` to check before you download.
5. **Your machine, your call.** Nothing you have should disappear without
   your say-so. `rocm uninstall`, `rocm runtimes uninstall` and the
   `rocm storage` removals show the plan and ask first, and `--yes` gives that
   approval in advance for scripts.
6. **When it breaks, it tells you how to fix it.** `rocm diagnose` and
   `rocm fix` match known failures against a catalog with a stable id for
   each. Where a fix is safe to automate, `rocm fix` applies it after asking.
   Otherwise it prints the steps to take, or says plainly that no fix exists.
   You do not have to wait for it to break: `rocm diagnose` checks the machine
   as it is and installs nothing, and no fix is applied until you run
   `rocm fix`.
7. **Built for people, scripts, and agents alike.** A launcher and a live
   dashboard for people, `--json` output from `examine`, `diagnose`, `fix`
   and other inspection commands for scripts, and the
   [`rocm-doctor` skill](https://github.com/amd/skills/tree/main/skills/rocm-doctor)
   so AI agents can diagnose and repair a setup with the same `rocm diagnose`
   and `rocm fix` commands a person would.
8. **Open by default.** MIT-licensed and developed in the open, with its
   documentation kept in the same repository as the code it describes.
9. **Extensible, from local to remote.** ROCm CLI should grow with the
   open-source ecosystem, adopting new inference engines, ROCm-based
   libraries, and tooling for safe, scalable agentic AI (such as agent
   sandboxing and fleet orchestration) as supported, validated extensions. It
   should also take you from your own machine to remote GPU compute without
   switching tools; `rocm remote` (preview) is the first step there.

## Demos

### ROCm CLI

Inspect the environment, discover engines and models, find a running service,
and chat with a locally served model:

![ROCm CLI demo](https://raw.githubusercontent.com/ROCm/rocm-cli/media/cli.gif)

### ROCm Console

Explore simulated GPU telemetry, model serving, and offline chat in the
full-screen Console:

![ROCm Console demo](https://raw.githubusercontent.com/ROCm/rocm-cli/media/console.gif)

<!--
The GIFs above are generated in CI and served from the orphan `media` branch;
they are never committed to source branches. See docs/demos.md to regenerate or
add a demo. Until the demo-gifs workflow has run once, these links 404.
-->

## Installation

The installer downloads a prebuilt bundle, verifies its SHA-256 checksum and
its detached signature against the release public key pinned in the installer,
installs the `rocm` and `rocmd` binaries into `~/.local/bin`, and adds that
directory to your shell `PATH`.

On Linux, when fish is installed (`fish` is on `PATH`, or fish's config folder
already exists), the installer also adds that directory to `PATH` in fish's
`config.fish` and installs fish completions. It does this even when the login
shell is bash, zsh, or ksh. A `completions/rocm.fish` that is already there and
that the installer did not write (your own file, or a link) is left as it is:
the installer prints a note that completions were not installed, and
`rocm uninstall` leaves it too.

To keep the installer from changing your shell profiles, set
`ROCM_CLI_UPDATE_SHELL_PATH=0`. The installer variables, which include where
fish's config folder is and how the installers read their on/off values, are
listed in
[Environment variables](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/environment-variables.md#installer-variables).
Rerun the installer any time to upgrade.
`rocm uninstall` removes the binaries and the fish completions the installer
wrote for them, and undoes the `PATH` change too when no other program lives
in that directory.

### Linux and WSL2 (x86_64)

```bash
curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh
```

This tracks the default `release` channel. For nightly builds, pass the
`nightly` channel instead:

```bash
curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh -s -- nightly
```

The channel here is the one the `rocm` binary comes from. It is separate from
the ROCm SDK channel: `rocm install sdk --channel release|nightly` picks which
TheRock stream the SDK comes from, whichever channel installed the binary.

### Windows (x86_64, PowerShell)

```powershell
irm https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.ps1 | iex
```

This tracks the default `release` channel. For nightly builds, set
`ROCM_CLI_CHANNEL` to `nightly` first:

```powershell
$env:ROCM_CLI_CHANNEL = "nightly"
irm https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.ps1 | iex
```

As on Linux, this is the binary's channel only. The ROCm SDK channel is chosen
separately with `rocm install sdk --channel`.

### Try a pull request's build

CI builds a bundle for each pull request that changes code, and the installers
can install it by pull request number. The pull request's CI run shows the
exact command on its summary page, under "Try this PR's build". This needs the
[GitHub CLI](https://cli.github.com) signed in (`gh auth login`, or
`GH_TOKEN` set), because GitHub only serves workflow artifacts to signed-in
users.

```bash
curl -fsSL https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.sh | sh -s -- pr-1234
```

```powershell
$env:ROCM_CLI_CHANNEL = "pr-1234"
irm https://raw.githubusercontent.com/ROCm/rocm-cli/main/install.ps1 | iex
Remove-Item Env:ROCM_CLI_CHANNEL
```

The installer installs the build of the pull request's latest commit and
prints the commit and the CI run it came from, with the run's result. Whether
a failed run still has a build depends on the platform: the Linux build is a
separate job, so a failing test elsewhere in the run leaves it in place, but a
failure in the lint or formatting checks that gate it leaves none, and the
Windows build is packaged after that job's install lifecycle checks, so a
failure there leaves none either. Builds are unsigned and unreviewed, so only the download's checksum is
verified, and asking for a signature (`ROCM_CLI_REQUIRE_SIGNATURE=1`, `true`,
`yes` or `on` in any case, or a
signing key) fails instead of being skipped. They are kept for 7 days, so an
older pull request needs a new push or a re-run. `ROCM_CLI_GITHUB_REPO` points
the lookup at a fork. `ROCM_CLI_DOWNLOAD_BASE` cannot be combined with a pull
request channel in either installer, nor can `ROCM_CLI_ARCHIVE` or
`ROCM_CLI_DOWNLOAD_ONLY` in `install.sh`, the only one that has them.

### Verify the installation

If `rocm` is not found, open a new terminal so the updated `PATH` takes effect, then run:

```bash
rocm version
```

The output shows the ROCm CLI version with its release tag or branch and commit
hash, the ROCm SDK that ROCm CLI would use on this computer, and the GPU driver
version. A build from a release tag `vX.Y.Z` (optionally with a suffix such as
`-rc.1`) leads with the tag without its `v`, such as
`0.3.0 (tag v0.3.0, commit 07f72bb)`; a build from any other branch or ref,
`main` and feature branches included, leads with `0.0.0-dev` and reads
`(branch main, commit <hash>)`; a nightly leads with the next minor version,
such as `0.4.0-nightly.20261203`; a build whose ref cannot be determined shows
`(ref unknown, commit <hash>)`. `rocmd --version` prints that same line, and the
dashboard header shows its leading version. A successful install prints the CLI
version line. The SDK and driver lines read `not detected` when none is found,
which is expected on a computer where you haven't installed ROCm or a driver
yet.

If your shell can't find the `rocm` command, for example with
`rocm: command not found`, confirm that the install directory is on your `PATH`.
The directory is `~/.local/bin` on Linux, `%USERPROFILE%\.local\bin` on Windows,
or the folder you set with `ROCM_CLI_INSTALL_DIR`.

### Python package (not published yet)

The release workflow also builds `rocm-cli` as a Python wheel for Linux x86_64
and Windows x86_64: the same prebuilt `rocm` and `rocmd` binaries that are in
the signed release archives, with no Python code and no source distribution.
The wheels are built and tested on every release, but publishing them to PyPI
is switched off until the project name is registered and its publisher is
configured, so `pip install rocm-cli` does not work yet. Use the installers
above.

A binary that a Python package manager installed is left alone by
`rocm uninstall`, which says to remove it with `pip uninstall rocm-cli`,
`pipx uninstall rocm-cli`, or `uv tool uninstall rocm-cli` instead. The one
layout it cannot recognize is a Windows `pipx` or `uv tool` install run from the
launcher those tools copy into `%USERPROFILE%\.local\bin`, a folder with no
Python environment above it. Use the same `pipx` or `uv tool` command for that
install. See `docs/release-trust.md` for how this channel is secured.

## Build from source

Building requires [Rust](https://rustup.rs/); the pinned toolchain in
`rust-toolchain.toml` installs automatically through `rustup`.

```bash
git clone https://github.com/ROCm/rocm-cli
cd rocm-cli
cargo build --release
```

This produces the two binaries under `target/release/`:

- `rocm`: the CLI and interactive interfaces
- `rocmd`: the background daemon: it runs the watchers and the managed-service
  supervisor, and serves the [MCP tools](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/agent-interfaces.md#connect-an-mcp-client) (the dashboard's telemetry daemon runs
  inside `rocm dash` itself, not in `rocmd`)

Run without installing:

```bash
cargo run --release --bin rocm -- examine
```

Or copy the release binaries onto your `PATH`:

```bash
install -m 0755 target/release/rocm target/release/rocmd ~/.local/bin/
```

See [CONTRIBUTING.md](https://github.com/ROCm/rocm-cli/blob/main/CONTRIBUTING.md) for the full development setup, test
commands, and commit-signing requirements.

## Quickstart

This quickstart takes you from installing ROCm CLI to getting a chat reply from
a model served on your GPU.

Before you start, you need:

- **A supported AMD GPU with its driver in place.** `rocm examine` (step 2)
  tells you whether ROCm CLI can see the GPU, and its ROCm support line says
  whether ROCm supports it. AMD publishes the hardware and
  operating systems it supports in its
  [ROCm system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html).
  - Linux: Ubuntu 24.04 or newer (see the
    [platform support notes](#rocm-cli) at the top of this README for other
    distributions), with the `amdgpu` kernel driver loaded.
    `rocm install driver --dkms` prints a plan for installing it and changes
    nothing until you add `--yes`. Applying the plan needs `sudo`.
  - WSL2: Windows 11 with the AMD Adrenalin driver that supports WSL, Ubuntu
    24.04 or newer inside WSL, and ROCDXG installed in WSL. `rocm install driver`
    plans the ROCDXG install and applies it with `--yes`, which needs `sudo`.
    See the [WSL guide](https://github.com/ROCm/rocm-cli/blob/main/docs/wsl.md).
  - Windows: the AMD display driver. `rocm install driver` reports its version
    and age and installs nothing.
- **A network connection.** The ROCm runtime, the serving engine, and the model
  are all downloaded.
- **Disk space and time for large downloads.** `rocm install sdk` fetches a ROCm
  runtime and a PyTorch stack, and each runtime keeps its own multi-gigabyte
  folder. The Lemonade engine, used on Ryzen AI and Radeon GPUs, installs on the
  first `rocm serve` and prints its size first: up to about 4.4 GiB to download
  and 25 GiB on disk when it brings its own ROCm runtime, and much less when it
  can use the SDK from step 3 (one install, on a Linux gfx1151 host, measured
  1.4 GB; see [Inference engines](#inference-engines)).
  `rocm serve` then fetches the model, a few GB for the models in this
  quickstart. The compiler toolchain (`--devel`) is not needed here and roughly doubles the SDK
  download.

Follow these steps:

1. Install ROCm CLI with the command for your platform in
   [Installation](#installation). Then, if `rocm` is not found, open a new terminal and confirm that
   `rocm version` prints the CLI version.

2. Check the GPU, the ROCm runtime, and the serving engine:

   ```
   rocm examine --verbose
   ```

   Plain `rocm examine` prints a short result that fits one screen; `--verbose`
   prints the full report. Two lines in the full report decide the next steps.
   For example, on a Radeon or Ryzen AI GPU:

   ```
     active_runtime_status: ready
     effective_default_engine: lemonade
   ```

   On an Instinct GPU, the second line reads `effective_default_engine: vllm`
   instead. vLLM isn't available on native Windows, so Windows always uses
   `lemonade`. The lines mean:

   - `active_runtime_status`: `ready` means a managed ROCm runtime is already
     active, so you can skip step 3. `unset` means no managed ROCm runtime is
     active yet, so continue with step 3. Any other value means a runtime is
     recorded but can't be used:
     - `unusable (<reason>)` gives the reason the runtime fails ROCm CLI's
       check. Continue with step 3 to install a runtime that replaces it.
     - `missing_manifest` means the manifest of the configured runtime is
       missing. Continue with step 3 to install a runtime that replaces it.
     - `ambiguous_runtime_id` means the default runtime ID matches more than one
       installed runtime. Run `rocm runtimes activate <runtime_key>` with one of
       the keys on the `active_runtime_matches` line.

     `rocm runtimes list` shows each installed runtime and its status.
   - `effective_default_engine`: `lemonade` or `vllm`. The engine decides which
     model you serve in step 4.

   If the output, on the line under the `ROCm setup check` heading, says
   `AMD GPU not detected yet`, ROCm CLI
   cannot see a GPU, and `rocm serve` in step 4 refuses to run without a usable
   one. Fix that first by running:

   ```
   rocm diagnose
   ```

   `rocm diagnose` checks this machine against known failures, such as no
   device node, no kernel or host driver, no permission to open the GPU, or on
   WSL2 no path to the Windows driver. For each match it prints an `id:` and an
   `apply with:` command. `rocm fix <fix-id>` makes the change when it can be
   automated, after asking, and otherwise prints the steps to run yourself. Run
   `rocm examine` again once the GPU shows up. On a machine
   with no AMD GPU installed, `rocm diagnose` can still list a driver cause,
   such as `amdgpu` not loaded, whose fix does not make a GPU appear.
   If nothing matches, the report says where to file the problem.

   If the GPU is detected but the ROCm support line says it is not supported
   by ROCm, step 3 stops with a message that no ROCm SDK build exists for it.
   See
   [GPUs with no ROCm build](https://github.com/ROCm/rocm-cli/blob/main/README.md#gpus-with-no-rocm-build).

3. Install a managed ROCm runtime:

   ```
   rocm install sdk
   ```

   This downloads TheRock ROCm wheels and a matching PyTorch stack into a
   managed environment. Run `rocm examine --verbose` again and confirm that
   `active_runtime_status` reports `ready`.

4. Serve a model in the form your engine accepts:

   - `lemonade` (Ryzen AI and Radeon GPUs) serves GGUF models:

     ```
     rocm serve qwen
     ```

   - `vllm` (Instinct GPUs) serves safetensors models:

     ```
     rocm serve Qwen/Qwen2.5-1.5B-Instruct
     ```

   The server runs in the background. When it's ready, `rocm serve` prints a
   deployment summary with the endpoint, the service ID, and the commands that
   stop the service and show its logs.

5. Send the model a prompt. Pass the same model name you served:

   - `lemonade`:

     ```
     rocm chat --provider local --model qwen --prompt "Explain ROCm in one sentence"
     ```

   - `vllm`:

     ```
     rocm chat --provider local --model Qwen/Qwen2.5-1.5B-Instruct --prompt "Explain ROCm in one sentence"
     ```

   To open the interactive chat instead, run `rocm chat` with no options. Chat
   is a preview feature.

6. Stop the server. List the running servers:

   ```
   rocm services list
   ```

   Each server has a `stop:` line with its full command. Run that command. It
   has this form:

   ```
   rocm services stop <service-id> --yes
   ```

If a step fails, run `rocm diagnose`. It changes nothing, and `rocm fix` is the
step that does. To report a problem, open an
[issue](https://github.com/ROCm/rocm-cli/issues). Report a vulnerability
privately as described in
[SECURITY.md](https://github.com/ROCm/rocm-cli/blob/main/SECURITY.md).
Third-party license notices are in
[THIRD_PARTY_NOTICES.txt](https://github.com/ROCm/rocm-cli/blob/main/THIRD_PARTY_NOTICES.txt).

ROCm CLI keeps its settings, runtimes, engines, logs, and caches under `~/.rocm`
(`%USERPROFILE%\.rocm` on Windows). The config and data folders are both
`~/.rocm`, and the cache folder is `~/.rocm/cache`. `rocm examine --verbose`
prints the three folders as `config_dir`, `data_dir`, and `cache_dir`, and
`ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR`, and `ROCM_CLI_CACHE_DIR` move them.
`rocm uninstall` lists what it will remove and asks first.

For other models and engine options, see
[Configure ROCm and serve a model](#configure-rocm-and-serve-a-model) and
[Model serving](#model-serving).

## First run

Launch ROCm CLI with no arguments:

```
rocm
```

With no arguments on an interactive terminal, `rocm` opens the **launcher**, a
small front-door menu that gets you to the common tasks:

- **Set up this system**: install or update ROCm
- **Serve a model**: run a model on your GPU
- **Diagnose & fix**: check GPU, driver, and ROCm
- **Chat**: talk to a local or API-backed model
- **Open full dashboard →**: escalate into the live dashboard (`rocm dash`)

Pick a row with the arrow keys and `Enter`. Press `q` or `Ctrl-C` to quit.
`Ctrl-C` quits from the launcher and the dashboard alike and restores your
terminal.

The one exception is the dashboard's console for a **running** job, where
`Ctrl-C` keeps its existing meaning of "cancel this job" and does not quit. Once
that job finishes, `Ctrl-C` quits there too.

If a model is still being served, quitting asks for confirmation first. This
covers `q`, the Esc menu's `Quit` row, and `/quit` or `/exit` in chat, from the
launcher or from a dashboard or chat session opened directly.

The prompt names the model and the `rocm services stop <id> --yes` command to
stop it. From the dashboard, press `s` instead to jump straight to the Services
overlay and stop it there.

At the prompt:

- Decline (`n` or Esc) to return to where you were.
- Confirm (`y` or Enter) to quit anyway. The model keeps running in the
  background.

Unlike `q`, `Ctrl-C` always quits immediately without asking, with the same
running-job exception as above. See
[Developer manual QA](https://github.com/ROCm/rocm-cli/blob/main/docs/manual-testing.md)
for the Windows and launcher-hosted-session details.

On a non-interactive terminal (or piped output), `rocm` prints a one-shot status
summary instead of opening the launcher.

## Interactive interfaces

`rocm` ships two terminal UIs built on [ratatui](https://ratatui.rs/):

### The launcher (`rocm`)

The lightweight hub described above. It runs the guided **Set up**, **Serve**,
**Diagnose**, and **Chat** flows in place, and hands off to the full dashboard
when you need live instruments. This is the default surface for everyday use.

### The dashboard (`rocm dash`)

The full-screen telemetry dashboard shows every instrument and action on one screen.
On Linux/WSL it runs its telemetry daemon inside the dashboard itself, with no
separate service to start. Several dashboards open at once share one daemon,
and when the dashboard running it closes, one that is still open takes it
over, so the others reconnect and keep their chart history. After that
hand-off the GPU figures can stay empty for a while (up to about 15 seconds on
some hosts) while the new daemon detects the GPU again. A dashboard that
reconnects to the same daemon can show some recent chart points twice; the
[release notes](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/release-notes.md)
list it under Known issues.

If the daemon was failing when you quit the dashboard
(it could not start, or stopped serving and had not recovered), and no other
dashboard's daemon is serving by then, the dashboard says why after you quit
it, however you opened it (`rocm dash`, interactive `rocm chat`, or the bare
`rocm` launcher), and also when you end it with Ctrl-C or it gets SIGINT or
SIGTERM. If the dashboard's own supervision of its telemetry daemon crashes,
that is reported even when another dashboard's daemon is serving, when you
quit the dashboard; on Ctrl-C or a signal it is only written to the log
files under the data directory's `logs` folder, as it happens. The
dashboard presents five tabs (switch with `Tab`/`Shift+Tab` or number keys
`1`–`5`):

| Tab | What it shows |
|---|---|
| **Home** | At-a-glance status: GPU, active runtime, running servers |
| **ROCm** | Guided ROCm and runtime actions with inline details |
| **Serving** | Start, inspect, and manage model servers |
| **Observe** | Live GPU utilization, instances, and benchmark telemetry |
| **Chat** | Assistant chat backed by a local server or configured provider |

Live mode works on Windows too, showing GPU/CPU/memory and the managed servers
`rocm services list` reports. Per-server throughput and Docker-discovered
instances need the `rocmdashd` Unix domain socket, which Windows lacks, so they
are Linux/WSL2 only and only Linux and WSL2 get the full live view.
Use `rocm dash --demo` for a synthetic session that runs
anywhere without a GPU or daemon.

On Linux and WSL, the embedded daemon also discovers loaded models from a
separately running local Lemonade server at `127.0.0.1:13305`. Native Windows
runs no embedded daemon (the dashboard collects its GPU, CPU and memory figures
itself), so it has no external discovery.

To use another endpoint, set `dashboard.daemon.lemonade_host` and
`dashboard.daemon.lemonade_port` in `config.json`. To disable external
discovery, set `dashboard.daemon.enable_lemonade` to `false`. The file is
`~/.rocm/config.json`, or `config.json` in the directory named by
`ROCM_CLI_CONFIG_DIR`. Editing it is the only way to set these fields.

Discovery works as follows:

- A healthy server with no loaded models does not count as a running model.
- Discovery does not register an external server as a managed service or give
  ROCm CLI ownership of its process.
- External models are visible in Observe, but are excluded from the Services
  stop/restart controls.

The tok/s figure for a Lemonade model is the rate of the endpoint's most recent
completed request, not live throughput: it stays the same while the server is
idle. The dashboard explains it in two places:

- A legend (`Lemonade: last req tok/s, not live`) under the Instances table and
  the Services overlay rows.
- A `last req` prefix in the instance detail and the quick preview.

Because the figure is not live, the node-wide totals (the tok/W and tok/s heroes
on Home and Observe) and the per-instance tok/W leave it out, and the agent
snapshot marks it with `gen_tps_last_request`.

A managed Lemonade server that requires an API key stays listed with its
registry status and throughput unavailable; the dashboard never reads the key.

The engine pane distinguishes a ROCm CLI-managed Lemonade installation from an
externally running server. When installation detection is unavailable, it shows
an unchecked status ("unknown, run `rocm engines list`") instead of claiming
Lemonade is not installed. Installation status does not depend on GPU telemetry.
It is read once, when the dashboard starts. After you install Lemonade from the
Engines overlay, restart the dashboard to refresh it.

## Configure ROCm and serve a model

Before serving a model, check whether a managed ROCm runtime is already
configured:

```
rocm examine --verbose
```

When `active_runtime_status` reports `ready`, you can serve a model now. A
machine can also have an existing ROCm install that `rocm examine --verbose`
reports as `legacy_rocm_status: detected_unmanaged`, alongside the managed
runtime. On Linux, including WSL, a ROCm Core SDK that your distribution
installed from its own packages (Debian, Ubuntu, Fedora or RHEL) is found too.
It lives under `/usr`, so it has no path to list: `rocm examine --verbose` reports it
as `legacy_rocm_status: detected_distro` and shows its version and package on the
`distro_rocm` line. `rocm diagnose` and `rocm version` report the same install.
If the machine also has an install under `/opt`, both are reported. An rpm
`rocm-core` package from AMD is AMD's own install and is not reported this way.
If an AMD driver repository (such as the `amdgpu.list` that
`rocm install driver` writes) is also present, the SDK is still found, and `rocm diagnose` still offers its
AMD repository repair on that host. To
install a runtime, or to get a different version or configuration, run:

```
rocm install sdk
```

This downloads TheRock ROCm wheels and a matching PyTorch stack into a managed
environment. Running `rocm install sdk` creates a managed runtime alongside any
legacy install.

Without `--version`, `rocm install sdk` installs the newest stable release
from `stable.repo.amd.com`, and `--channel nightly` installs the
newest nightly build from `nightly.repo.amd.com`. Earlier releases stay
installable by pinning them: `--version 7.14.1` installs the ROCm 7.14.1 release,
and `--channel nightly --build-date 2026-08-19` installs a nightly from before
the nightly channel moved on 2026-08-23. A pin can also name a release line
instead of one build, for any major: `--version 10.1` installs the newest
release of the 10.1 line — `10.1.2` rather than `10.1.0` once both are
published — and never a prerelease of it, the same way `--version 7.14` installs
the newest release of the 7.14 line, while `--version 10.1.0` installs that one
build and nothing else. If ROCm CLI can't tell which exact GPU architecture this
computer has, or you want a different one, also add `--family` with the raw
`gfx` code from `rocm examine --verbose`. For example: `--family gfx1200`.

On WSL, wheel runtime installs and updates (`rocm install sdk`,
`rocm update --apply`) also link `librocdxg.so` to the runtime's own
`librocdxg.so.1`, so the runtime loads its own copy instead of an older host
`librocdxg` (it also replaces a dangling `librocdxg.so`). For a runtime
installed earlier, `rocm examine --verbose` prints a `wsl_runtime_librocdxg`
line with the command that does the same (see
[WSL](https://github.com/ROCm/rocm-cli/blob/main/docs/wsl.md)).

Running `rocm install sdk` when a managed runtime is already the active default
asks first, because the new install takes over as the active default; see
[ROCm installation](https://github.com/ROCm/rocm-cli/blob/main/README.md#rocm-installation)
for that gate, the flags that approve it without a prompt, and the ROCm 10 and
newer requirements.

After the install finishes, serve a model:

```
rocm serve qwen
```

`qwen` is a built-in alias for a small GGUF assistant model, served by the
Lemonade engine on Ryzen AI and Radeon GPUs. On Instinct GPUs, which serve
through vLLM, pass a safetensors model instead, such as
`rocm serve Qwen/Qwen2.5-1.5B-Instruct`.

You can also serve any compatible Hugging Face model directly. See
[Model serving](#model-serving) for the GGUF versus safetensors rule, because which
form works depends on the engine your GPU selects.

## Quick reference

Commands marked [preview] work but are outside the Tech Preview's supported
scope: treat them as unfinished and do not depend on their behavior yet.

| Command | Description |
|---|---|
| `rocm` | Open the launcher menu (setup, serve, diagnose, chat, dashboard) |
| `rocm examine` | Check GPU, ROCm install, and managed folders; `--check` exits non-zero when the machine is not ready to run a model |
| `rocm diagnose` | Match this machine against known ROCm, PyTorch, and llama.cpp failure modes |
| `rocm diagnose --model <model>` | Say whether a model will run here, before downloading it; for a GGUF, estimate the largest context that fits |
| `rocm diagnose --report` | Show what this machine would contribute to a problem report, and send nothing |
| `rocm fix [<fix-id>]` | Apply a fix reported by `rocm diagnose` |
| `rocm install sdk` | Install TheRock ROCm wheels into a managed Python environment |
| `rocm install driver` | Install the AMD kernel driver on Linux; on Windows, report the display driver version and age (installs nothing) |
| `rocm update` | Check for a newer ROCm package; `rocm update --apply` installs it. The check installs no Python and changes no runtime, but on a ROCm 10 or newer wheel runtime it can download the managed `uv` |
| `rocm runtimes list` | List the ROCm runtimes ROCm CLI knows about; the same command group activates, rolls back, uninstalls, imports and adopts them |
| `rocm engines list` | List the local inference engines; the same command group installs an engine and opens a shell in its environment |
| `rocm model` | Show recommended local models and what this machine can run |
| `rocm serve <model>` | Start a local OpenAI-compatible model server (plus an Anthropic `/v1/messages` endpoint, streaming or not) |
| `rocm services list` | Show the running model servers; the same command group shows their logs and stops, restarts, removes and prunes them |
| `rocm logs` | Browse and search recent ROCm CLI logs, or follow one server's log with `rocm logs --service <service-id> --follow` |
| `rocm remote serve <machine> <model>` | [preview] Serve a model on another GPU machine over your private network |
| `rocm dash` | Open the full-screen telemetry dashboard |
| `rocm bench load --endpoint <url>` | Load-test a local OpenAI-compatible endpoint |
| `rocm chat` | [preview] Chat with a configured assistant provider |
| `rocm comfyui status` | [preview] Show whether ComfyUI is installed and running; the same command group installs, starts and stops it |
| `rocm automations list` | [preview] List the optional background checks (watchers) and their IDs; the same command group enables and disables them |
| `rocm daemon` | Run the background supervisor that runs enabled automation watchers; it is started for you when a watcher is enabled |
| `rocm storage` | Show what ROCm CLI is storing on disk, and free space it no longer needs |
| `rocm config show` | Show saved settings; the same command group changes them |
| `rocm uninstall` | Remove ROCm CLI-managed files from this computer; it lists them and asks first unless you pass `--yes` |
| `rocm setup status` | Show first-time setup state |
| `rocm version` | Print the ROCm CLI version and commit, plus the ROCm SDK and GPU driver in use |
| `rocm completions <shell>` | Print a shell completion script (bash, zsh, fish, elvish, powershell) |

## Commands

### Examine

```
rocm examine [--verbose | --json [--framework auto|pytorch|llama-cpp|skip]] [--check]
```

Checks this computer's GPU, ROCm install, engines, and managed setup
folders. Run this command first to see whether a system is ready and what
`rocm install sdk` and `rocm serve` will see.

By default it prints a short result that fits one screen: whether a GPU and a
ROCm install were found, the driver state (with what is missing when the driver
is not ready), and whether ROCm can use the GPU. `--verbose` prints the full
report instead: every host detail, the runtime state, and the engine inventory.

Both reports end with a `Next step:` line naming the command to run next for
this machine:

- `rocm diagnose` when no GPU is detected or, on WSL, the GPU setup is not complete.
- `rocm install sdk` when the GPU is supported by ROCm and no SDK is installed.
- `rocm install sdk --family <arch>` (your GPU's arch) when an SDK for a
  different GPU is installed, so that one is not picked again.
- `rocm serve <model>` once the SDK is installed, or for a GPU this version does
  not recognize.
- `rocm serve <model> --engine lemonade` for a GPU that only the Vulkan backend
  can use.

A command with `<model>` explains that it stands for a model name and that
`rocm model` lists recommended ones. The `Next step:` line is omitted when no
`rocm` command applies (when no Vulkan driver was found, or when the Vulkan
driver could not be confirmed).

`--json` emits the machine-readable report for diagnosis tooling. `--verbose`
and `--json` cannot be combined, because the JSON report is always the full one.
The keys this README names, such as `active_runtime_status` and
`effective_default_engine`, are in the full report.

To check the same machine against the catalog of known failure modes, before
anything has failed or after, run `rocm diagnose` (see
[Diagnose and fix](#diagnose-and-fix)). `--framework` requires `--json` and
controls which ML framework the JSON report probes for its ROCm build and
compiled GPU architectures:

- `auto` (the default) tries PyTorch, then falls back to llama.cpp.
- `pytorch` or `llama-cpp` probe only that framework.
- `skip` runs no framework probe at all, which is fastest and still enough to
  answer GPU and driver questions.

The human-readable report does not probe a framework, so `--framework` without
`--json` is refused.

To test from a script whether this machine is ready to run a model, pass
`--check`: the command prints the report as usual and exits with code 3 when the
machine is not ready. Without `--check`, `rocm examine` exits 0 whatever it
finds, and a non-zero exit means the examination could not run. The `--json`
report carries the same answer in `summary.readiness`:

| Field | Meaning |
|---|---|
| `ready` | `true` when a model can be served here now |
| `state` | `ready`, `runtime-missing`, `gpu-not-visible`, `vulkan-only`, `unrecognized-gpu`, `vulkan-unconfirmed` or `no-gpu-backend` |
| `next_step` | The `rocm` command the `Next step:` line names, or `null` when no `rocm` command applies |

A machine is ready when a GPU is visible and a ROCm runtime built for it is
installed (`ready`), or when a GPU that ROCm has no build for has a Vulkan driver
(`vulkan-only`). A GPU this version does not recognize is not ready, because
nothing here shows that it works; the `Next step:` line still suggests trying
`rocm serve <model>`. An existing ROCm install that ROCm CLI did not set up does
not make a machine ready, because `rocm serve` uses the runtimes ROCm CLI manages.

On Windows, the full human-readable report also shows the AMD display driver's
`driver_version` and `driver_date`, and a `driver_age` line. `driver_age`
compares the driver date with the release of the first HIP SDK for Windows
(27 July 2023).

AMD publishes no minimum driver version for the HIP SDK or for the Lemonade
Vulkan backend, so this is a hint to look at the driver, not a statement that
the driver is broken. The date is only a floor: it cannot judge newer GPUs such
as gfx120X, gfx1150, and gfx1151, which might need newer drivers.

`rocm diagnose` lists the same finding as `fix-22-display-driver-old` with a
WEAK score. Its advice is AMD's support page and a restart after the install.
The entry is advice about the host, not a cause of any reported symptom, so
when nothing else matches, `rocm diagnose` still says where to file it
upstream.

ROCm CLI never installs drivers on Windows. The Vulkan driver version is not
shown.

### Diagnose and fix

```
rocm diagnose [--symptom TEXT [--engine vllm] | --symptom-file PATH [--engine vllm]] [--top N] [--json] [--python PATH | --distro [NAME] | --report [--send]]
rocm diagnose --model <model> [--context-size N] [--kv-cache-type f16|q8_0|q4_0] [--json]
rocm fix [<fix-id>] [--yes] [--dry-run] [--device-index N] [--json]
```

`diagnose` matches this machine against a fixed catalog of known
ROCm, PyTorch, and llama.cpp misconfigurations and ranks what it finds. It can
only recognize failure modes that are in the catalog: no match means "not
recognized", not "nothing is wrong". In that case it points you at where to
report the symptom.

Nothing has to have failed first. With no `--symptom`, `diagnose` examines the
machine as it is and reports any catalogued misconfiguration it finds, so you
can run it before you install or serve anything. A diagnosis applies no fix and
installs nothing; `rocm fix` is the step that changes the machine. Run that way
on a machine where nothing matched, the report says no known misconfiguration
matched and still lists the issue tracker to use; that pointer matters only if
you have a failure to report. A few failure modes show only
in the error a failing run prints (a vLLM out-of-memory error, for one), so
pass that text with `--symptom` once you have it.

Each result prints an `id:` and an `apply with:` command. The leading `#1`, `#2`
are ranking positions for reading order only. `rocm fix` takes the id, not the
position.

Results that clear the match threshold come first. Among them, a cause that
leaves the GPU unreachable (no device node, no kernel or host driver, no
permission to open it, or on WSL2 no path from ROCm to the Windows driver) is
listed before any other, whatever the scores; the rest follow by score. The
closing line names the first cause listed.

`rocm diagnose` takes these flags:

- `--symptom` takes raw error text to sharpen keyword scoring. Your shell
  reads that text first: quotes, `$(...)` and a leading `-` in a pasted error
  can be changed, run, or taken as a flag.
- `--symptom-file PATH` reads the same text from a file instead, or from
  standard input when PATH is `-`, so no quoting is needed (a file named `-`
  is passed as `./-`). It cannot be combined with `--symptom`. The text that
  arrives is matched as `--symptom` would match it, minus one trailing line
  break.

  A UTF-8 byte-order mark is dropped, and a UTF-16 file with a byte-order mark
  (what Windows PowerShell's `>` writes) is decoded; anything else must be
  UTF-8. A file that cannot be read, input that is not text, or input larger
  than 16 MiB is a usage error (exit code 2).

  With nothing piped in, paste the error at the terminal and end it with Ctrl-D
  at the start of a line (Ctrl-Z then Enter on Windows).

  ```bash
  # bash (Linux, WSL): the quoted 'EOF' keeps the shell out of the paste
  rocm diagnose --symptom-file - <<'EOF'
  <paste the error here>
  EOF
  ```

  ```powershell
  # PowerShell: save the clipboard to a file first. Windows PowerShell 5.1
  # pipes text to a program as ASCII, so `Get-Clipboard | rocm ...` would
  # turn every non-ASCII character in the error into "?".
  Get-Clipboard -Raw > error.txt
  rocm diagnose --symptom-file error.txt
  ```

  ```bat
  :: cmd.exe: save the error to a file first
  rocm diagnose --symptom-file error.txt
  ```

- With either flag, a finding about the examined host can still outrank the
  entry the text added to. Each match therefore says whether the text
  contributed to its score or evidence: `symptom_matched` in `--json` (always
  present, `false` when neither `--symptom` nor `--symptom-file` was given).
  Any keyword hit counts, however weak, so `true` means the text contributed,
  not that the match explains the error.

  In the human-readable output, a `source: the examined host's state alone`
  line marks each shown match the text did not contribute to, once the text
  contributed to any match in the report. That includes a match past `--top`,
  so all the rows shown can carry the line when the only match the text
  contributed to was cut off.

- `--engine` names the engine the symptom came from (only `vllm` is
  accepted; it needs `--symptom` or `--symptom-file`).

  An engine's own error is often a line any program could print, such as a
  PyTorch out-of-memory error, so the vLLM entries do not claim a bare one: the
  out-of-memory entry (`fix-16-vllm-oom`) claims only lines that name vLLM, and
  the GPU memory fault entry (`fix-24-vllm-gpu-memory-fault`) needs the paste to
  name vLLM somewhere. With `--engine vllm`, `fix-16-vllm-oom` treats every
  non-blank line of the symptom as vLLM's and `fix-24-vllm-gpu-memory-fault` no
  longer requires the paste to name vLLM, so the error is matched without
  editing it. Writing `vllm` into the symptom text still works too.

  The text report opens with a line naming the engine; where no entry on this
  OS reads it (native Windows has no vLLM entry), that line says the flag
  changed nothing.

  In `--json`, the diagnosis records the engine and the symptom under
  `provenance`, exactly as given once decoded (for `--symptom-file`, the text
  read minus one trailing line break). On the wire `--json` is ASCII: any
  non-ASCII character in the paste is written as a `\uXXXX` escape, so a
  Windows console shows no mojibake and any JSON parser reads the paste back
  unchanged. A `--report` never carries either: it names only the cause the
  diagnosis established, so paths or host names in a pasted log stay out of
  what you might mail.
- On Windows, `diagnose` also checks the age of the Visual C++ runtime, not
  only whether it is there. The runtime in `System32` must be 14.40 or newer
  (`fix-21-msvc-redist-outdated`). Programs built with a recent toolset, such
  as the llama.cpp server that Lemonade installs, crash with an access
  violation in `MSVCP140.dll` on an older one. `rocm examine --json` shows the
  version it read as `msvc_redist_version`. `rocm fix` only prints the update
  plan, including a `winget install` line; it never runs the install.
- On Linux, `diagnose` also checks how much system memory an integrated GPU is
  allowed to use (`fix-25-apu-unified-memory`). An APU has no VRAM of its own,
  and its share of system memory is capped by three settings: the
  `amdgpu.gttsize` kernel parameter, the `ttm.pages_limit` kernel parameter
  (`amdttm.pages_limit` where the out-of-tree `amdgpu-dkms` packages are
  installed), and the BIOS carve-out.

  - **Memory ceilings and RAM floors:** The two kernel parameters use different
    units (`gttsize` counts MiB, `pages_limit` counts 4 KiB pages), so a
    `pages_limit` below `gttsize` x 256 caps the aperture however large
    `gttsize` reads. `rocm diagnose` names that smaller ceiling specifically
    and offers both parameters sized to usable RAM (`MemTotal`, which is
    already net of the carve-out and is the same figure the kernel derives its
    own host-memory ceiling from). Because the carve-out is a firmware setting,
    it is given as advice instead of as a command to run.

    Below about 8 GiB of usable RAM no pair is offered at all, and the plan
    says which of two reasons applies: below about 6.4 GiB the refusal is
    forced because three quarters of that RAM is arithmetically above the
    kernel's own ceiling; between 6.4 and 8 GiB the share fits only by a
    fraction of a GiB against a ceiling the kernel recomputes from what the
    carve-out and running workloads leave, so declining is described as a
    margin judgment. The usable-RAM figure is printed to one decimal, because
    an 8 GiB board commonly reports around 7.6 GiB after the firmware carve-out
    and rounding that to "8" would contradict the 8 GiB floor named in the same
    sentence.
  - **Where parameter values come from:** `rocm examine --json` shows the values
    it read as `amdgpu_gttsize_mib`, `ttm_pages_limit`, and `system_ram_gib`.
    The two parameters come from `/proc/cmdline`, the command line this kernel
    booted with. Both are consumed once at init (the aperture is sized in
    `amdgpu_ttm_init` and KFD snapshots the page limit in
    `amdgpu_amdkfd_gpuvm_init_mem_limits`), so the command line is the value in
    force for each.

    What `/proc/cmdline` does not show is either parameter set as a module
    option (`options ttm pages_limit=…`, `options amdgpu gttsize=…` in
    `/etc/modprobe.d/`): those are in force from module load and never appear
    there, so a parameter the report calls "not set" might still be in force.
    `/sys/module/ttm/parameters/pages_limit` (or
    `/sys/module/amdttm/parameters/` where the out-of-tree driver is installed)
    and `/sys/module/amdgpu/parameters/gttsize` show the values actually in
    force, whichever way they were set. The diagnosis notes this beside the
    pair it reports on every host, not only where the command line carried one.
  - **Kernel log and SVM checks:** The same entry reports the kernel's
    `SVM mapping failed, exceeds resident system memory limit` line when it
    appears in the recent kernel log. Only a bounded window of that log is
    read, so its absence is reported as "not in the log that was read", never
    as "this machine has never failed". It also checks for the driver's other
    SVM line, `already allocated by SVM`, but weights it lower and words it
    differently: that line indicates an address collision with an existing SVM
    range instead of a refused reservation, so on its own it is corroboration
    and does not carry the entry to a verdict.

    An unreadable log is reported separately instead of as a clean scan: with
    `kernel.dmesg_restrict=1` (the default on Debian, Ubuntu, and Fedora), an
    unprivileged run is refused by both `journalctl -k` and `dmesg`, and the
    report says the log was not read. It names both recovery paths: running
    with `sudo`, or reading the log on the host when running inside a container
    (which is refused the host's kernel log even as root). Being unable to read
    the log is recorded in `kernel_log_unreadable` instead of as a probe
    failure, so it never turns `rocm examine`'s `status` to `degraded`.
  - **Mixed integrated and discrete GPUs:** On a machine with a discrete AMD
    GPU alongside the integrated one, the report notes this explicitly: the two
    kernel parameters are host-wide and the kernel log is matched by text, so
    nothing it reads can identify which GPU the complaint came from.
- Where the text report prints a path or version read from the host (a
  finding's evidence, a fix's lines, the `--python` header) or names one in
  the `--python` refusal or the activated-environment note, each non-ASCII
  character is written as an escape such as `\u{e9}`, so a Windows console
  on the OEM code page shows no mojibake. A fix command that would need one
  is printed commented out, because the escaped name would not paste back; the
  same `rocm diagnose` command with `--json` holds it exactly once the JSON
  is decoded. A verify line that would need one says it is not runnable as
  printed.
- `--top` caps how many matches are shown in the human-readable output
  (default 5). `--json` always emits the full, untruncated report.
- `--python PATH` points the PyTorch checks at a Python environment of your
  own, such as the one a ComfyUI install brings: pass its interpreter, or the
  folder holding it (as `bin/python`, `Scripts\python.exe` on Windows, or
  directly). Without it, the active managed runtime's interpreter is read, or
  else the `python` on `PATH`. Nothing in the environment is changed.

  - **Activated environments (`VIRTUAL_ENV`):** An activated environment of your
    own is never read as a project environment automatically; instead, a note on
    stderr names the `--python` command for it. Where the path would not paste
    back as written (outside plain ASCII, or on Windows holding `$`, a backtick,
    `%`, or `"`), the command names the variable instead: `"$VIRTUAL_ENV"`, or
    on Windows one command with `$env:VIRTUAL_ENV` for PowerShell and one with
    `"%VIRTUAL_ENV%\."` for `cmd.exe`. (With no managed runtime, its interpreter
    is still the `python` on `PATH`, which is read as such.) Environments the
    CLI manages, such as the one `rocm engines shell` activates, get no note.
  - **What is checked:** The report opens with the interpreter it read, that
    torch's build, and the HIP runtime library torch loaded
    (`python_environment` in `--json`). `fix-8-wheel-rocm` reports a torch
    built for another ROCm release than the system's (unless it loads its own
    HIP from its Python packages), and also a CPU-only, DirectML, or CUDA torch
    beside an AMD GPU whose detected target ROCm builds for when no NVIDIA GPU
    is present (with a device-visibility variable set on a host with multiple
    AMD GPU targets, every visible target must have a build, because which GPU
    torch uses cannot be read). That second case requires GPU detection, which a
    diagnosis run inside WSL2 does not perform. Its notes instruct running the
    reinstall with that environment's interpreter.
  - **Flag conflicts:** `--python` cannot be combined with `--distro` (which
    examines another machine, where this host's Python environment does not
    apply) or with `--report` (which records the established cause, not which
    environment it was read from).
- `--distro` diagnoses a WSL distribution from the Windows host instead of
  this machine (nothing needs to be installed inside the distribution; name
  it only when more than one is installed). Inspecting remotely this way
  skips checks that need to read the distribution's own environment
  (`HSA_OVERRIDE_GFX_VERSION`, `PATH`, the framework and ROCm pairing) and the
  library and shared-memory checks (`fix-18-comgr-conflict`,
  `fix-19-shm-too-small`). Run `rocm diagnose` inside the distribution for
  those.
- `--report` shows exactly what this machine would contribute to a problem
  report, and sends nothing. There is no automatic transport, and there will be
  none: a report leaves a machine only by its owner's own action. A `--model`
  given with it is not assessed (a report carries no model verdict), so a GGUF
  reference is not looked up on Hugging Face for it.
- `--send`, which requires `--report`, additionally offers a prefilled mail
  carrying that report. It still sends nothing: the mail opens already filled
  in with the content `--report` just printed, addressed to `ROCmCLI@amd.com`,
  and it leaves the machine only when you send it yourself. Requiring
  `--report` is what guarantees the content is shown before the mail is
  offered. The mail goes from your own mail account, so it carries your
  address even though the report does not, and the CLI says so each time it
  offers one.

The `--report` content is deliberately narrow. It consists of:

- A schema version
- The matched entry
- Whether a fix was offered for it
- The GPU architecture
- The compatibility matrix snapshot it was checked against
- The OS family, distribution, and major version
- The ROCm release
- The inference engine and its release
- The CLI version

It carries no host name, user name, file path, or error text. Two values are
generalized first:

- The ROCm release and the inference engine's release are each cut back to a
  release, so a build number that would narrow toward one machine never
  appears there. The CLI's own version is the exception, because it names the
  tool that wrote the report instead of something read off the machine.

  That value is the version `rocm version` leads with, without the ref and
  commit hash that follow it there, because a local branch name is text from
  the machine. A release tag's suffix may only use letters, digits, `.`, `-`
  and `+`, and the version is at most 64 characters, so a release always
  reports its version here. A tag outside those rules is not treated as a
  release, and the release workflow refuses it. Anything else that reaches the
  report outside those rules is reported as `unknown`.
- The distribution is checked against a list of known names instead of being
  repeated from the machine.

No report is produced in two cases, and the CLI says why each time:

- The hardware is not on AMD's published compatibility matrix.
- The machine is WSL. The CLI does not inspect the GPU on WSL yet, so it
  cannot confirm that the hardware is on the compatibility matrix, and it says
  that instead of claiming the architecture could not be read.

With `--send`, a mail client opens only when you asked and the machine looks
like a desktop you are at. Over SSH, with no display, or with `ROCM_NO_BROWSER`
set, the address and the link are printed instead, which is also what happens
on a machine with no mail client. `--send` is not combinable with `--json`,
which exists for scripts, and a script is not a person who can read a mail
before sending it. A mail carries your address, which the report itself does
not. The dashboard offers the same path on its Diagnose screen: `p` shows the
report, and `s` asks before it runs `--report --send`.

`fix` applies a known fix by the `id:` that `diagnose` reported, not the
ranking position noted above, which isn't a stable name. Run it with no id
to list the whole catalog.

Each fix carries a marker saying what happens on
this machine: AUTO (this command carries out the change), NEEDS-ARG (it will,
once given the argument it names), PRINT-ONLY (it prints the steps for you to
run yourself, usually because the right command depends on a choice only you
can make, sometimes because it also needs sudo or a reboot), or DIAGNOSE-ONLY
(no reliable fix exists, so running it names the problem, changes nothing, and
exits 0). `info-20-gpu-no-rocm-support` is the entry marked DIAGNOSE-ONLY
today: a GPU that ROCm has never shipped a runtime build for is a fact about the
hardware, not something an install or a setting can put right.

`rocm fix` takes these flags:

- `--dry-run` shows a fix's plan without changing anything. On Windows,
  `fix-2-unset-override`, `fix-6-path` and `fix-9-igpu-dgpu --device-index N`
  read the current value of the variable they change before planning, so a dry
  run whose read fails stops with exit 4 and shows no plan. It still prints the
  fix's catalog entry, which describes the fix in general terms (for
  `fix-9-igpu-dgpu`, a `setx HIP_VISIBLE_DEVICES <dGPU-index>` template) and is
  not a preview of the change on this machine.
- `--yes` skips the interactive confirmation once you've reviewed it. Without
  it, a fix that changes files or settings asks `[y/N]` (default: no). When
  stdin or stdout is not a terminal (a script, or output piped to another
  command) it prints the plan and refuses with exit code 5, changing nothing;
  answering no also exits 5. Fixes that only print steps
  never ask.
- `--device-index` pins the discrete GPU index for `fix-9-igpu-dgpu`, marked
  NEEDS-ARG; without it, that fix only prints the `rocminfo` (Linux) or
  `hipInfo.exe` (Windows) query needed to find the index and makes no change.
- `--json`, used without a fix id, prints the catalog manifest as JSON. It
  applies no fix and exits 0. Together with a fix id it is refused, with exit
  code 1. The manifest names every exit code `rocm fix` returns
  (`exit_codes`, name to number) and says what each means
  (`exit_code_descriptions`, name to text).

Exit code 2 has two causes:

- `unknown_id`: a fix id the catalog does not have, refused with a stderr line
  starting `Unknown fix-id:`.
- A malformed command line (an unknown option, a missing value, or a value the
  argument parser cannot read, such as a non-number for `--device-index`),
  refused by the parser with a stderr line starting `error:`.

A one-time `rocm:` notice can come before either line. A script that needs to
know which happened reads the message, not the code.

A negative device index depends on how it is written: `--device-index=-1` is
accepted by the parser and the fix refuses it with exit 3, while
`--device-index -1` (with a space) is read as an unknown option `-1`, a usage
error that exits 2.

A fix that runs a command and fails exits 4 and says why on stderr. That
includes a command that does not finish within its time limit (one minute):
the CLI stops it and exits 4. The change might have been made in part or might
still finish, so the message says how to check it (on Windows, an expression
to run in PowerShell) and names the `rocm fix` command to re-run if it was not
made.

On Windows, when `fix-2-unset-override`, `fix-6-path` or
`fix-9-igpu-dgpu --device-index N` cannot read the current value of the
variable it changes, it stops before changing anything, also with exit 4. Under
`--dry-run` it stops the same way, before showing the change it would make.

### ROCm installation

```
rocm install sdk    [--channel release|nightly] [--format wheel|tarball]
                    [--version x.y.z|x.y | --build-date YYYY-MM-DD]
                    [--family gfx1100] [--prefix PATH] [--devel] [--dry-run]
                    [--python-version X.Y] [--verbose]
                    [--approve-replacing-active-default] [--yes]

rocm install driver [--dkms] [--yes] [--dry-run] [--reconcile]

rocm update         [--apply] [--runtime KEY] [--activate] [--dry-run]
                    [--json] [--timeout-secs SECS] [--yes]
```

`install sdk` downloads TheRock ROCm wheels into a Python environment managed
by ROCm CLI. Without `--version` it installs the newest stable release, ROCm 10
or newer, and a pin installs an earlier one: a ROCm 7 release, for example. The
steps under ROCm 10 and newer, below, say what that layout needs.

When it finishes, `install sdk` ends with a short summary: the ROCm SDK version
and GPU family it installed, that this is now the active runtime, and the next
command to run. The summary comes last, after whatever else the install prints:
the progress of an engine it installs for your GPU, and anything it did to your
machine that the summary alone would not tell you, such as leaving in place a
PyTorch because `ROCM_CLI_DISABLE_TORCH_ALIGNMENT` is set, or linking a
library for WSL. Pass `--verbose` to also print the install's details: where
the packages came from, the resolved package list, and the folders and manifest
it wrote. `--dry-run` prints the whole plan, with or without `--verbose`.

To remove ROCm CLI and what it manages, see
[Logs and cleanup](#logs-and-cleanup).

#### GPUs with no ROCm build

Some AMD GPUs are detected but have no ROCm SDK build at all. The Vega iGPU in
Renoir, Lucienne, Cezanne, and Barcelo APUs (the Radeon Vega graphics in Ryzen
4000 and 5000 mobile and desktop parts, reported as `gfx90c`) is one of them.

For these, `install sdk` stops and says no ROCm SDK build exists for that GPU,
instead of listing package families to try. It does the same when you name such
a target yourself with `--family gfx90c`: the request is refused, and no other
family is substituted for it. `rocm examine` reports the same conclusion on its
ROCm support line, which the full report (`--verbose`) keys as `rocm_support`
(see [Examine](#examine)).

These GPUs can still work with the Vulkan backend, which needs no ROCm SDK.
Whether they *do* depends on a Vulkan driver being installed, so `rocm
examine` looks for one instead of assuming it. It reads the Vulkan ICD
manifests (the Khronos `Drivers` registry key on Windows) and, where available,
enumerates devices with `vulkaninfo`. A software rasterizer such as lavapipe or
swiftshader does not count as a GPU driver.

`rocm examine` prints that ROCm support line on **every** host, not only this
case, at one of five levels:

| Level | Meaning |
| --- | --- |
| ROCm/HIP-supported | A TheRock package family covers this GPU. |
| Vulkan-only | No ROCm build, **and** either a Vulkan GPU driver was found here, or the platform cannot be probed for one at all (anything other than Linux and Windows, or a summary from an older `rocm remote doctor` that predates the probe). The ROCm support line says which of the two it is, and only names a driver when one was actually found. |
| Vulkan-unconfirmed | No ROCm build, and the probe could not reach an answer: nothing was found, and at least one of the two sources (the ICD/registry listing or `vulkaninfo`) never answered. Either one can be the source that went unread (on Windows the registry read is a separate PowerShell call that can fail on its own), and the `vulkan:` line of `rocm examine --verbose` names which. |
| no GPU backend | No ROCm build, **and** the probe looked and found no Vulkan GPU driver. This takes `vulkaninfo`'s own answer: the ICD listing is not exhaustive on either platform, so it never denies a driver by itself. |
| unknown | No GPU detected, or a target this build's catalog does not recognize. |

The last row is a detection gap instead of a verdict about the hardware, which
is why it is not reported as "no ROCm build". Vulkan-unconfirmed is kept
separate from "no GPU backend" for the same reason in the other direction: on
Windows the Khronos `Drivers` key is legacy and `vulkaninfo` is rarely on PATH,
so a working machine can land there, and it has not earned a confirmed "no".

`rocm examine --json` reports the evidence behind this in a `summary.vulkan`
object (status, ICD manifests found, devices enumerated). The host summary is
flattened into the document's `summary` member, so the object is there and not
at the top level. The field is optional, so an older `rocm remote doctor`
summary that predates it reads as unknown instead of as a false "no Vulkan".

The probe runs wherever ROCm CLI gathers the full host summary, not on
`rocm examine` alone: the text and JSON of `rocm examine`, `rocm install driver`
and its `--reconcile` form, the assistant's free-form answers, its MCP tools and
its bridge snapshot, and the host snapshot, MCP tools, and sandbox of `rocmd`.
Each of those pays one `vulkaninfo` run (or, on Windows, one registry read) per
gather.

A runtime install that only needs the GPU target skips the probe. Nothing is
recorded for `vulkan` then, which reads as unknown instead of as a false "no
Vulkan".

`rocm engines` and the `rocm diagnose` finding `info-20-gpu-no-rocm-support` still
speak from the gfx table alone, so they can name Vulkan on a host where `rocm
examine` would say otherwise; spawning `vulkaninfo` (and PowerShell on Windows)
was judged too expensive for a plain listing command.

On such an integrated GPU, `rocm serve` on Lemonade chooses the llama.cpp
context window itself. Lemonade sizes it from the memory it can see and, when
it can see none (it logs `memory undetectable, returning 4096`), uses 4096
tokens whatever the model, which is less than the assistant's own prompt. `rocm`
reads the model's GGUF header (from the cached file, using the first shard for a
split model whose shards are all present, or by a header-only range request to
Hugging Face before the model is downloaded), estimates the largest context that
fits in 75% of the pool the GPU shares with the operating system, and serves with
that, at most 32768 tokens. This happens on both serving paths: the window
reaches `lemonade load` as `--ctx-size`, or a directly launched `llama-server` as
the same argument. The chosen size is written to the service log as
`Context window: N tokens, ...`.

A recipe that carries its own `--ctx-size` keeps it, and a discrete GPU is not
affected. Where the window cannot be chosen (the header cannot be read, the
model's memory is not something the estimate measures such as a
mixture-of-experts or state-space model or a header missing a figure the
estimate needs, or the model so nearly fills the pool that nothing larger than
Lemonade's own 4096-token fallback fits), the model is served exactly as it
would have been, and the service log says which of those it was on a
`Context window: left to the engine to choose, because ...` line. The
4096-token floor is deliberate: a smaller computed window would replace
Lemonade's number with a worse one.

#### Compiler toolchain (--devel)

Pass `--devel` to also install the compiler and headers needed to build GPU
code. This roughly doubles the download.

`--devel` isn't an addition to an existing runtime. A runtime is identified by
the packages it was installed from, so running `rocm install sdk` and later
`rocm install sdk --devel` at the same version leaves you with **two**
side-by-side runtimes. The second is a fresh full install, not a toolchain
bolted onto the first, and it becomes active.

To tell the two apart:

- `rocm runtimes list` marks each runtime `toolchain=included` or
  `toolchain=excluded`.
- `rocm examine --verbose` reports the active runtime's toolchain as
  `active_runtime_toolchain`.
- `rocm storage remove-old-installs` counts the two kinds separately, so
  neither evicts the other.

To reclaim the space, uninstall the one you don't want with
`rocm runtimes uninstall <runtime-key>`.

#### Approval prompt

If no managed runtime is the active default, `install sdk` doesn't prompt.
Otherwise it asks first, because the new install becomes the active default.
The prompt applies to any install, including a `--family` or `--channel` you
haven't installed before, as it does for a same-family upgrade.

To approve without a prompt, for example in scripts or CI, where the prompt
would otherwise refuse:

- `--approve-replacing-active-default` approves the change of active default.
  The refusal message recommends it, and ROCm CLI's own non-interactive
  surfaces (chat, MCP, and the dashboard) pass it.
- `--yes` gives the same approval and also approves installing required system
  packages, such as OpenMPI for vLLM. That requires `sudo`, so use it only where
  something can answer a sudo password prompt. An unattended job can't, unless
  it has passwordless sudo configured.

#### Install location

In the default managed install root, the root and its manifest are keyed by
version. An upgrade or downgrade keeps the previous install on disk. Only a
same-version reinstall reuses the same root.

`--prefix` changes this. The folder you name is used as-is for every version, so
successive installs into one prefix replace each other in place. If the venv
already there no longer runs its own Python, it is removed outright and rebuilt.
The approval prompt doesn't cover this, because it asks only about changing the
active default runtime, not about what a named prefix loses.

#### Which Python `install sdk` uses

ROCm CLI picks the Python from the ROCm version it installs. ROCm 7 installs
use Python 3.12. ROCm 10 and newer use Python 3.14 by default, because vLLM,
flash-attn and amd-aiter for ROCm 10 are published for 3.14 only. The ROCm 10
SDK and PyTorch wheels are also published for 3.10 to 3.14, so an install that
doesn't need vLLM can choose one:

```
rocm install sdk --version 10.1.0 --family gfx1200 --python-version 3.12
```

With a Python other than 3.14, the SDK and PyTorch install and run, but vLLM
doesn't: the engine install that normally follows an SDK install on a vLLM GPU
is skipped with a note, and `rocm engines install vllm` refuses that runtime.
Re-run the install without `--python-version` to move it to 3.14. An update
keeps the Python the runtime was installed with.

`--python-version` applies to ROCm 10 and newer wheel installs only. A ROCm 7
install is built for Python 3.12 and refuses any other. A Python that doesn't
match the install is refused instead of used, so `ROCM_CLI_PYTHON` (an
interpreter of your own) and `ROCM_CLI_MANAGED_PYTHON_VERSION` (the version
ROCm CLI prepares itself) must name a Python the install accepts.

If you see Python 3.14 without asking for it, the install resolved to ROCm 10
or newer. That happens with a pin of ROCm 10 or newer (`--version 10.1.0`, or
`--version 10.1` for that line's newest release), and also with no `--version`
at all, because the newest build of both channels is ROCm 10 or newer. The install
prints which Python it chose, and `--dry-run` shows it without installing it.

#### ROCm 10 and newer

ROCm 10 and newer ship from a different source layout than ROCm 7: stable
releases from `stable.repo.amd.com` and nightlies from `nightly.repo.amd.com`.
That is the layout an install reads unless it asks for something older. The
installs that read it are a stable pin of ROCm 10 or newer, a nightly pinned to
a build date of 2026-08-23 or later, and an install with no pin at all.

The earlier release stream (`repo.amd.com`) and the earlier nightly stream
(`rocm.nightlies.amd.com`), which stopped receiving builds on 2026-08-22, are
read only when you pin something that exists only there: a ROCm 7 release, or a
nightly from before 2026-08-23.

ROCm 10 and newer select their device payload by exact GPU architecture. When
ROCm CLI can't resolve one for this computer (it detects only a family of GPUs,
or none), or you want to target a different GPU, also pass `--family` with the
raw `gfx` code instead of a family label:

```
rocm install sdk --version 10.1.0 --family gfx1200 --dry-run
```

The `--dry-run` preview installs nothing: it downloads no `uv`, prepares no
Python, creates no `tools` folder and adds no runtime. It does fetch the package
index to resolve the plan and keeps a copy in the cache folder, and writes
ROCm CLI's log and audit entry. For ROCm 10 and
newer, `uv pip compile` is what chooses the `torch` and `torchvision`
versions, so the preview runs a `uv` that is already installed and gives the
complete plan. With none installed it can't, and it says so in a
`resolution_note:` line: the package specs, runtime key, install folder, manifest
and `command:` (everything made from those versions) read `not resolved by this
preview`, and a real install fetches `uv` and resolves them.

A family label such as `--family gfx120X-all` is rejected for those versions
instead of being resolved to a guess, because the ROCm 10 packages publish one
payload per exact arch and there is no bucket payload to fall back to. Run
`rocm examine --verbose` to see the arch this machine reports. If ROCm CLI detects a GPU
family but not the exact arch, the error names the command to re-run. If it
detects no GPU, pass the raw `gfx` code yourself. The earlier ROCm 7 releases
still publish family payloads, so `--family gfx120X-all --version 7.14.1`
installs one.

An install with no pin on the nightly channel takes the newest build that has a
complete PyTorch stack. A nightly `rocm` build is published before its PyTorch
wheels, so when the newest one has none yet, the install uses the build before it
and prints a warning naming both.

A tarball catalog can be pinned only in this layout, so `--format tarball
--version 7.14.1` is refused and points to `--format wheel`, which can.

For ROCm 10, `install sdk` pins torchaudio itself, because its metadata names no
ROCm build. It picks the build in this order:

- When a torchaudio release has been verified on hardware for the requested
  ROCm line, it pins that build. This is the exact torchaudio the vLLM ROCm 10.x
  install pins for that line, where the line's pins record one instead of a
  series.
- Otherwise, or when that build isn't published for the requested ROCm version
  on this Python and platform, it pins the newest build published for that ROCm
  version.
- When the requested version publishes no torchaudio for this Python and
  platform, the install stops with an error.

When it pins the newest build, the `torchaudio_selection:` line in the plan says
that build isn't hardware-verified, as a `Note:` in a real install's log does.
Newest isn't always right: the index has published a CPU-only torchaudio under
the same `+rocm` label as working builds.

It then asks `uv` to resolve Torch and torchvision from their published
dependency metadata alongside the pinned torchaudio. For a ROCm line the vLLM
ROCm 10.x install also supports (10.0 and 10.1), the request is bounded to the
Torch and torchvision series that install pairs for that line (for 10.1, torch
2.13 and torchvision 0.28), because the newest torch on the index can pair with
a torchvision that fails to import. The `version_resolution_specs:` line in the
plan shows the bound. Before it creates or
changes a managed runtime, it validates that every selected framework package
carries the same ROCm build identifier.

`rocm update` keeps a runtime on the layout it was installed from. A runtime
installed from an earlier stream is not moved to the newest layout, and those
streams no longer publish new builds, so reinstall with `rocm install sdk` to
move it. `install sdk` doesn't quietly retry against the other layout when a
lookup finds nothing; it tells you what it couldn't find instead.

#### Behind a corporate proxy

Some networks re-sign HTTPS traffic with their own root certificate. There,
`rocm install sdk` can fail with an untrusted-certificate error (`UnknownIssuer`)
while it reads the package index or looks up the ROCm 10 package metadata, and
the error then ends with advice for it. Which variable helps depends on what
failed: the metadata lookup, which runs `uv`, can be fixed with either variable
below, while a download that ROCm CLI makes itself, such as the package index
lookup, is fixed only by `SSL_CERT_FILE` (or by adding the root certificate to
the operating system's store). Set the variable, then run the command again.

`SSL_CERT_FILE` names a PEM file. It replaces the certificates that are
trusted, so the file must hold your system's CA bundle plus your organization's
root certificate. It works for ROCm CLI's own downloads and for `uv`:

```bash
export SSL_CERT_FILE=/path/to/bundle.pem
```

```powershell
$env:SSL_CERT_FILE = "C:\path\to\bundle.pem"
```

`UV_SYSTEM_CERTS` makes `uv` trust the operating system's certificate store,
where your organization's root is usually already installed. It affects `uv`
only and needs `uv` 0.11 or newer; older versions read `UV_NATIVE_TLS=true`
instead:

```bash
export UV_SYSTEM_CERTS=true
```

```powershell
$env:UV_SYSTEM_CERTS = "true"
```

The proxy variables (`HTTPS_PROXY` and the others) are covered in the
[Proxies](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/environment-variables.md#proxies)
section of the environment variables page.

#### Driver installation

`install driver` previews or installs Linux AMD driver support. On bare metal,
it prints a non-mutating plan and changes nothing unless you pass `--dkms`,
which plans the DKMS install; add `--yes` to apply it. On WSL2 there is no
DKMS flow: the command plans the ROCDXG install instead, and `--yes` applies it
without `--dkms` (see [Install ROCDXG in WSL](https://github.com/ROCm/rocm-cli/blob/main/docs/wsl.md#install-rocdxg-in-wsl)).

The DKMS plan covers the Ubuntu, Debian, RHEL, Oracle Linux, Rocky Linux and
SLES releases AMD documents for its driver. That list is wider than the Linux
releases ROCm CLI supports, which are Ubuntu 24.04 or newer (see the platform
table): a plan for another release installs the kernel driver only and does not
mean the rest of ROCm CLI runs there. Ubuntu 22.04, for one, ships a glibc that
is too old for the Lemonade engine.

On bare metal it defaults to the floating `latest` amdgpu release; set
`ROCM_CLI_AMDGPU_DRIVER_VERSION` to pin a specific one. This replaces the older
`ROCM_CLI_AMDGPU_VERSION`/`ROCM_CLI_AMDGPU_PACKAGE_RELEASE` pair, which pinned a
fixed default and are no longer read; the plan is refused while either is still
set, so an old pin is never silently turned into `latest`.

On Ubuntu, the plan uses the `repo.radeon.com/amdgpu` suite matching the
release (`jammy` 22.04, `noble` 24.04, `resolute` 26.04). If `amdgpu-dkms` from
a previous installation is already present, the plan's first command prints a
warning naming the removal command (`apt-get autoremove -y amdgpu-dkms`); it
never removes the old driver itself, and the install continues after the
warning. This applies to every apt-based distro the DKMS flow covers (Ubuntu
and Debian 12/13).

On dnf hosts (RHEL, Oracle Linux, and Rocky Linux) and zypper hosts (SLES), the
plan follows the same repository-based flow: it imports the AMD key, writes a
package-manager repository file, and installs `amdgpu-dkms` with `dnf` or
`zypper`.

Approving (`--yes`) a plan that is `supported: false` (an
undocumented distro, or a refused version override) installs nothing and exits
non-zero, after printing the plan.

`install driver` never asks for confirmation. Without `--yes`, in a terminal or
not, it prints the plan, changes nothing, and exits 0. A plan that would install
something is marked `approval: required`.

On Windows, `install driver` is validate-only: it installs and changes nothing,
with or without `--yes`, and it starts no driver command. It prints the AMD
display driver version and date, and whether the date is older than the first
HIP SDK for Windows, 27 July 2023 (`outdated: yes`, `no` or `unknown`). Next to
`outdated: no` it repeats that the date cannot judge newer GPUs such as
gfx120X, gfx1150, and gfx1151. For an
old driver it also names the fix id `fix-22-display-driver-old`. Run
`rocm diagnose` for the advice. AMD publishes no minimum driver version, so an
old date is a hint to look at the driver, not a finding that it is broken. See
[Examine](#examine).

#### Updates

`update` checks for a newer ROCm package.

| Flag | Description |
| --- | --- |
| `--apply` | Installs the update. Never prompts and needs no approval flag, because selecting a runtime to update is the approval. Leaves the active default alone unless you add `--activate`. |
| `--dry-run` | Previews what `--apply` would do and installs no runtime. Like the check, it can download the managed `uv` on a ROCm 10 or newer wheel runtime. Doesn't require `--apply`. |
| `--runtime`, `--activate` | Require `--apply` or `--dry-run`. |
| `--json` | Prints the check result as JSON instead of text. Conflicts with `--apply` and `--dry-run`. |
| `--timeout-secs` | Bounds the network calls of the check. Requires `--json`. Conflicts with `--apply`. |
| `--yes` | Accepted for consistency with other mutating commands, but grants nothing on `update`. The approval line the update path prints never credits it. |

### Runtime management

Manage multiple side-by-side ROCm runtimes:

```
rocm runtimes list [--json]
rocm runtimes activate <runtime-key> [--restart-services [--yes]]
rocm runtimes rollback [--restart-services [--yes]]
rocm runtimes uninstall <runtime-key> [--yes] [--dry-run]
rocm runtimes import <manifest-file> [--replace]
rocm runtimes adopt --python <path> [--root <path>] [--runtime-id ID]
                    [--runtime-key KEY] [--channel release|nightly] [--replace]
```

`list` shows each runtime's version (with its build date when the version
encodes one), GPU family, mode, and whether it carries the compiler toolchain
(`toolchain=included|excluded`).

A `provenance:` line under each runtime names where it came from:

- `channel`: the runtime's channel. An adopted runtime's channel is
  the one adoption recorded: the channel `--channel` or `--runtime-id` named, or
  `release` when neither names one.
- `source`: the package source it was installed from, which is the wheel index,
  or the downloaded archive for a tarball install (the recorded package index,
  else the artifact URL). An adopted runtime installed nothing, so it shows
  `source=unrecorded`.
- `source_layout_generation`: the recorded layout field, else the wheel
  composition's.
- `device_target`: the exact target its packages were installed for (the
  recorded target, else the `device-<target>` extra in the package specs). A
  tarball or family-wide install shows `device_target=unrecorded`.

The values are the ones the runtime's manifest recorded, and nothing is guessed
from other facts: the target is never the family. A fact recorded nowhere prints
as `unrecorded`. For the layout and target, the value is the same recorded field
`rocm update` uses; the listing trims it and also prints a blank one as
`unrecorded`.

`rocm examine --verbose` reports the same four facts for the active runtime as
`active_runtime_channel`, `active_runtime_source`,
`active_runtime_source_layout_generation` and `active_runtime_device_target`.

Runtimes are told apart by the packages they were installed from, not by
version alone, so one version can appear more than once: a `--devel` install
and a plain one of the same version are two separate runtimes, as are two
installs that resolved different GPU device payloads.

`list --json` prints the same listing as one JSON document on stdout for
scripts: each runtime with its key, version, mode, status and toolchain, its
`provenance` as an object with the same four facts, and `active` and
`rollback_target` flags in place of the `*` and `-` markers. Unset values,
including a provenance fact the text shows as `unrecorded`, are `null`. Fields
may be added in later releases; existing ones are not renamed or removed.

`activate` and `rollback` change which runtime the next install or server
picks up. A server that is already running is not moved: it keeps serving on
the runtime it started with until it is restarted. Both commands count the
servers they leave behind and name each one, from what those servers themselves
recorded:

```
  services_on_previous_runtime: 2
    - svc-a engine=vllm recorded_runtime=<old-runtime-key>
    - svc-b engine=vllm recorded_runtime=<old-runtime-key>
  note: those keep serving on their recorded runtime until they are restarted; run `rocm runtimes activate <runtime-key> --restart-services --yes` to move them
```

When nothing is left behind the count is `services_on_previous_runtime: 0`. A
running server whose record names no runtime is counted separately under
`services_with_unrecorded_runtime:`, because what it loaded cannot be read back
from the record. Only servers on an engine that brings its own runtime
(`lemonade`) are never counted. An `env_id` recorded in a service record is not
a pin and does not exempt the server.

The same summary appears in the `rocm install sdk` and
`rocm update --apply --activate` reports. Those commands activate a runtime
without taking `--restart-services` themselves, so the note names the
`rocm runtimes activate` invocation that does, instead of a flag to add to
whatever was just run.

On a WSL2 host, `activate`, `rollback`, `rocm update --apply --activate`,
`rocm install sdk` and a Lemonade `rocm serve` print a one-line `warning:` (on
stderr for `serve`) when the runtime is ROCm SDK 10.2.0, which loaded models far
more slowly than 10.1.0 on the host it was measured on. It names
`rocm install sdk --version 10.1.0` and `rocm runtimes activate <runtime-key>` as
the way back; see [docs/wsl.md](https://github.com/ROCm/rocm-cli/blob/main/docs/wsl.md).

The note's command re-activates the runtime that is already active, which moves
the servers without moving the runtime. Re-activating the active runtime prints
`changed_from_runtime_key: <unchanged>` and keeps the existing rollback target.

Add `--restart-services` to move those servers onto the newly active runtime
instead of leaving them behind; each one is put on the new runtime and then
restarted. Moving a server also clears any `env_id` stored in its record; the
engine writes its own back on the next launch. That restarts running servers,
so it requires `--yes` and never prompts, even at a terminal, unlike
`rocm services restart <service-id>`, which asks there.

After each restart the command waits up to 45 seconds for the server to answer
an inference request, and the summary lists the outcomes separately:

```
  services_restarted: 1
    - svc-a
  services_restarted_not_yet_serving: 1
    - svc-b status=starting (check `rocm services logs svc-b` if it does not come up)
  services_restart_failed: 1
    - svc-c: <error>
```

- `services_restarted` lists servers that answered an inference request.
- `services_restarted_not_yet_serving` lists servers that were respawned but had
  not answered when the wait ended. The command still exits 0 for these; if one
  does not come up, check `rocm services logs <service-id>`.
- `services_restart_failed` lists servers that could not be restarted, and the
  command exits with an error.

Servers are handled one at a time and a failure does not stop the rest: every
failure is named in the summary and its record is put back on the runtime it
last ran on. After a failure the server is read back: one that is still live
stays counted under `services_on_previous_runtime`, and one that is not is
reported as stopped by the attempt. The error says which is which. Read
`rocm services logs <service-id>` first (a restart that just failed is likely
to fail the same way again), then start a stopped server with
`rocm services restart <service-id> --yes` once the cause is fixed.

`runtimes uninstall` prompts `[y/N]` (default: no) unless `--yes` is passed.
Outside an interactive terminal it prints the plan and refuses with exit code 1,
removing nothing, so `--yes` is required there. Answering no removes nothing and
exits with code 5, the status `rocm uninstall` and `rocm fix` use when a
confirmation is declined. `--dry-run` prints the plan and
exits without prompting or making changes.

`rocm comfyui install` puts ComfyUI inside the runtime's own folder, so
`runtimes uninstall` removes ComfyUI, and your data in it, along with the
runtime; the folders are listed in the
[ComfyUI reference](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/commands/comfyui.md).
The plan names them before you confirm. A ComfyUI that is running from the
runtime, or whose saved run record cannot be parsed, makes the uninstall refuse
until you run `rocm comfyui stop`, which says what to do first if something
still answers on ComfyUI's default address. For an external or imported
runtime, whose folder is never removed, ComfyUI stays.

`import` registers a runtime from a runtime manifest file, the JSON record
ROCm CLI keeps for a runtime, without installing or copying anything. The
manifest must name a runtime key and a runtime id, and describe a runtime that
can be activated, or the import fails. The runtime is recorded as read-only, so
`rocm runtimes uninstall` only unregisters it, and `--replace` overwrites an
existing record with the same key. Activate it afterwards with
`rocm runtimes activate <runtime-key>`.

`adopt` registers an existing TheRock-based Python environment as a managed
runtime. It does not work with standard ROCm package installs (for example,
`/opt/rocm`); use `rocm install sdk` instead. Without `--root`, the environment
folder is the one that holds the `--python` interpreter's `bin` (or `Scripts`)
folder; an interpreter anywhere else is refused until you pass `--root`.

### Disk space

Each ROCm runtime keeps its own multi-gigabyte folder, so installing or
updating a few times adds up. `rocm storage` shows where the space went and
frees the parts that are safe to remove:

```
rocm storage [report [--json]]
rocm storage remove-old-installs [--keep N] [--dry-run] [--yes]
rocm storage remove-downloads [--dry-run] [--yes]
```

Both removal commands list what they would remove, then ask `[y/N]` (default:
no) unless `--yes` is passed. Outside an interactive terminal, when there is
something to remove, they refuse with exit code 1 and remove nothing, so `--yes`
is required there. Answering no removes nothing and exits with code 5, the status
`rocm uninstall` and `rocm fix` use when a confirmation is declined. `--dry-run`
never asks.

`remove-old-installs` keeps the two most recent installs for each channel,
format, GPU family, and toolchain choice, and never touches the install in use,
the rollback target, or a folder ROCm CLI did not create. "Most recent" means
most recently installed instead of highest version, so after a deliberate
downgrade the older version counts as the newer install.

Because the count applies per channel, format, GPU family, and toolchain
choice, a machine that has tried several channels keeps `--keep` installs for
each of them. A runtime-only install never evicts a `--devel` one, because the
two are separate runtimes serving different purposes instead of newer and
older versions of the same thing. Anything it declines to remove is listed with
the reason, and `--dry-run` shows the whole plan without changing anything. If an
install cannot be removed once the plan is confirmed (a ComfyUI started in it
meanwhile, say), the command names it and the reason, still removes the others,
and exits with code 1.

`remove-downloads` clears cached archives that ROCm CLI can download again. A
cache folder that is a link to somewhere else is left alone instead of being
followed. The two archive rows the report prints are tagged
`note: can be downloaded again; safe to remove`, so it is visible which rows
`remove-downloads` acts on.

The report also lists `Engine installs`: each Lemonade copy on disk and its
size. Lemonade installs into the active ROCm runtime's own folder when one is
active and into the data folder otherwise, so a machine that installed
Lemonade before its first SDK can hold two full copies (about 25 GiB each when
Lemonade downloaded a ROCm runtime of its own; see
[Inference engines](#inference-engines)).

The copy Lemonade runs from is `in use`. A copy it is not using right now is
marked `not used right now`, which is not a promise it stays unused. Because
Lemonade installs into the active ROCm runtime's folder, a copy inside a ROCm
install is reused as soon as that install becomes active, and is never marked
reclaimable. Only the data folder's copy, which no ROCm install owns, is marked
reclaimable. Nothing removes it automatically: delete its `runtime`,
`downloads` and `extract` folders, and the `runtime.staging` and
`runtime.previous` folders if an interrupted reinstall left them, to free the
space.

A copy is only called unused when Lemonade's install record points at another
copy that is really there. If the record names a folder with no install, or
cannot be read, the report says so and marks no copy reclaimable.

A copy inside a runtime folder also counts toward that runtime's size.
`rocm runtimes uninstall` removes it with the runtime and clears Lemonade's
install record, so Lemonade is no longer recorded as installed. The uninstall
says so when the record could not be cleared. When the record could not be
read, it names `rocm engines install lemonade`, which rewrites the record and
keeps a current install. For an external or imported runtime, uninstall only
unregisters it, so its Lemonade copy stays and the report does not say
otherwise.

The report also lists `local server records`: one JSON record plus the engine's
log for each `rocm serve --managed` launch, kept after the server stops.
`rocm services list --all` lists them, and no `rocm storage` command removes
them. It also lists the `uv` package cache, the Hugging Face model cache, and
downloaded models. Those last three are shared with other tools, and no
`rocm storage` command removes them. `rocm uninstall` removes downloaded models
along with the data directory. On a default installation, keeping them takes
both `--keep-data` and `--keep-config`; see [Logs and cleanup](#logs-and-cleanup).

### Inference engines

```
rocm engines list
rocm engines install <engine> [--runtime-id KEY] [--python-version X.Y] [--reinstall]
                             [--yes]
rocm engines shell <engine>   [--runtime-id KEY | --env-id ID] [--shell PATH]
```

Supported engines: `lemonade`, `vllm`, `aim`.

`shell` opens an interactive shell with an engine's Python environment
activated: `VIRTUAL_ENV` is set and the environment's `bin` folder (`Scripts`
on Windows) comes first on `PATH`. Use it to inspect or debug an engine
install. It needs an interactive terminal, starts the shell named by `SHELL`
(`COMSPEC` on Windows) unless `--shell` names another, and `exit` or Ctrl-D
leaves it. The environment comes from `--env-id`, an existing environment that
is opened as it is, or from a runtime: `--runtime-id`, else the active runtime,
else the engine's configured preference, else the default runtime. Choosing a
runtime runs the same engine install as `engines install` first, so the engine
is set up there if it was not already. `--runtime-id` and `--env-id` cannot be
combined.

`rocm engines install lemonade` also keeps Lemonade's llama.cpp backend paired
with the ROCm SDK in use, and rewrites the two pins it owns
(`therock.version` and `llamacpp.rocm-stable` in `resources/backend_versions.json`)
to do so. If installing an already-pinned backend fails, it restores those two
pins from the cached Lemonade archive (it does not download), prints a warning,
and installs once more. When the backend cannot be aligned to the active ROCm
version, the install keeps the backend Lemonade pins. For 24 hours after that,
an install with the same ROCm version, pin and Lemonade version reuses that
backend without trying the alignment again; if preparing it fails,
the error says the alignment was skipped and why.
`rocm engines install lemonade --reinstall` re-extracts Lemonade without that
record, so it tries the alignment again sooner. See
[Lemonade backend alignment](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md#lemonade-backend-alignment-on-engine-install) for the details and for
`ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT`, which turns all of this off.

Once the backend is installed, ROCm CLI runs it briefly (`--version` and
`--list-devices`) before trusting it, and does the same again when `rocm serve`
picks a route. A backend that is installed and whose libraries all resolve can
still die the instant it starts, and that used to surface only as a readiness
wait running out minutes later with no exit code in it. So an install that
would previously have succeeded now fails when the backend will not run,
naming the binary, the exit code in decimal and hexadecimal (or, when a signal
killed the backend and so left no exit code, that signal), and a fix to
apply; a backend that runs but lists no GPU device is refused too, instead of
served on the CPU. Set `ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN` (any value,
an empty one included) to skip both runs on a host where they are wrong about a
backend that does work. See
[Lemonade backend test run](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md#lemonade-backend-test-run).

Lemonade's ROCm backend also needs a ROCm runtime, and unless it is given one
it downloads its own: several gigabytes, separate from the managed SDK. ROCm
CLI offers it the active SDK instead, through `ROCM_PATH`, and Lemonade uses
the SDK when its `major.minor` ROCm version matches the one the backend is
built for (the pin above, which ROCm CLI sets to the SDK's version where it
can). Then only the llama.cpp backend is downloaded; on a Linux gfx1151 host
the whole Lemonade tree measured 1.4 GB, not the 25 GiB of one that carries its
own ROCm runtime.

On Linux, the SDK's wheel layout has no unversioned `libamdhip64.so`, which is
what Lemonade looks for, so ROCm CLI stages a small root of its own in
`<data>/engines/lemonade/sdk-root` whose `lib/libamdhip64.so` links to the
SDK's HIP library and whose `.info/version` copies the SDK's version; the
libraries llama.cpp loads still come from the SDK.

An SDK whose version differs (for example, one newer than any Lemonade
llama.cpp ROCm build) is not reused: Lemonade downloads its own ROCm runtime,
and `rocm storage report` lists it with the rest of the Lemonade tree. The
install notice below says whether the SDK is offered. On Windows, only the
install is given the SDK; the `lemond` that `rocm serve` starts is not (see
[Lemonade and the active ROCm SDK](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md#lemonade-and-the-active-rocm-sdk)).

Before Lemonade writes a new install, whether from
`rocm engines install lemonade` or the first `rocm serve` that needs it, it
prints:

- The folder it is installing into
- The download (up to about 4.4 GiB) and disk use (up to about 25 GiB) of its
  llama.cpp ROCm backend with a ROCm runtime of its own
- Whether the active ROCm SDK is offered to Lemonade as its ROCm runtime, and
  that the sizes above do not apply when Lemonade uses it
- Any Lemonade install it is not reusing

The backend figures are upper bounds: Lemonade picks the backend after the
install starts, and a smaller one needs less. So it stops before downloading
only when the drive cannot hold Lemonade itself (about 16 MiB). With less room
than the ROCm backend or the finished install, it warns and continues.

An install that replaces the existing one (`--reinstall`, or a new Lemonade
version) deletes it before the backend is downloaded, so its space counts as
free for that download and the notice says so. The new Lemonade is extracted
beside the old one and swapped in only once that succeeds, so a failed
extraction leaves the existing install in place.

While the backend installs, `rocm` prints progress on stderr as Lemonade
reports it: which file of how many, how much of it has arrived, a percentage
when Lemonade knows the file's size, and the rate and time left once they can
be told. A file gets a line at most every five seconds, apart from its first
and (when Lemonade knows the file's size) its last. When Lemonade reports
nothing, `rocm` prints a line every eight seconds saying the install is still
running and for how long, so the output is not quiet for more than about ten
seconds. The Lemonade engine's own download is reported the same way, and its
extraction, which reports no bytes, prints the `still running` line.

Progress lines go to the stderr of the process that runs the step: `rocm`
itself when it installs the engine and its backend (so redirecting stderr to a
file keeps them), and the server's own log when only the backend is missing as
an installed engine starts serving, because that runs inside the detached
engine process (read that log with `rocm services logs <service-id>`). Some
steps print nothing of their own and are not covered by this: waiting for the
server to start, checking the downloaded engine archive's checksum, and
restoring the packaged backend pins, which extracts the archive again.

A backend install that has heard nothing from Lemonade for fifteen minutes is
given up on, and `rocm` does not send the request a second time when Lemonade
may still be running the first or has already said the install was complete; a
failure Lemonade reports before that is retried once.

`--yes` approves the system-package installs vLLM needs (OpenMPI, libatomic and
libnuma), including a `sudo` password prompt. `engines install` never asks for
confirmation. Without `--yes`, a Linux host with root or passwordless `sudo`
installs a missing package anyway, and one that would need a password prints the
commands to run while the install continues. With `--yes`, a failed OpenMPI
install is an error; a failed libatomic or libnuma install only warns. On
Windows these installs are skipped.

### Will a model run here?

Ask before downloading anything:

```
rocm diagnose --model <model> [--context-size N] [--kv-cache-type f16|q8_0|q4_0] [--json]
```

Answers from the curated recipe and this machine's GPU, in seconds. It
downloads no weights. For a curated model it makes no network call. The
verdict is `ready`, `degraded`, `blocked`, or `undetermined`. A `ready` answer
also names the engine `rocm serve` would use; a `blocked` one names curated
models that would run here instead.

`undetermined` is a real answer, not a failure. You get it when any of these is
true:

- The recipe catalog could not be read.
- This machine's GPU memory could not be measured. On an integrated GPU (APU)
  that means the shared memory pool its engine allocates from could not be read
  on this host, which is a narrower statement than "no reading at all" and is
  reported as such.
- The model is not one of the curated recipes. [`rocm model --verbose`](#curated-models)
  lists all of them, including recipes hidden from the default list.

None of these says anything about whether the model fits, so none of them is
reported as though it did. `rocm serve` still accepts a model outside the
catalog, but for anything other than a GGUF, `diagnose` cannot tell you in
advance how it will go.

An integrated GPU whose pool **can** be read is judged on that pool, the
memory its engine actually allocates from, not the small VRAM carve-out the
BIOS reserves. That includes a host with no `amd-smi`, such as a Windows
machine whose GPU has no ROCm build: its gfx target says it is an integrated
GPU, and the pool is read without `amd-smi`. That pool is shared with the operating system, so it is a
ceiling and not an allocation: a model that fits under it is answered
`degraded` instead of `ready`, with the reason, because nothing here measures
how much of the pool is free. A model larger than the ceiling is `blocked`, and
the report says that freeing memory will not raise it.

#### A GGUF model outside the catalog

Pass a local `.gguf` path, or `owner/repo:QUANT` for a file on Hugging Face.
After the colon, give a quantization such as `owner/repo:Q4_K_M`, or an exact
file name ending in `.gguf`. Include the file's directory when the file is in
one and another file shares its name: `owner/repo:dir/model-Q4_K_M.gguf`. A
bare name means the file at the top of the repository when there is one.

Some references are handled specially:

- On Hugging Face, a multimodal projector (an `mmproj` file shipped beside a
  vision model) is never picked as the model. Naming one by its file name is
  answered as such, with the repository's model files named instead. A local
  projector file is not recognized as one; it is read like any other GGUF.
- A file that exists on this machine is read as that file even when its name
  looks like `owner/repo:QUANT`.
- A bare `owner/repo`, with no quantization, names a repository instead of a
  file, and is answered for every quantization it publishes. See
  [a whole repository at once](#a-whole-repository-at-once) below.

Instead of a recipe's minimum, `diagnose` reads the file's header, which holds
the layer count, the KV head count and head width, and the tensor shapes. For a
remote file that is one listing request for the repository (up to 16 MiB, to
find the file and its size), a `HEAD` request for a file the listing does not
size, then a few megabytes fetched by HTTP range request. The weights are never
downloaded.

Set `HF_ENDPOINT` to use a mirror. A remote read has an overall time budget
(`rocm diagnose --help` gives it under `--model`), so on a slow link it can
take that long to fail. No token is sent, so a gated or private repository
cannot be read.

It then estimates weights, plus the KV cache at `--context-size` (default 4096)
and `--kv-cache-type` (default `f16`), plus a compute buffer and a runtime
reserve, against this GPU's dedicated VRAM (or, on an integrated GPU, against
the shared memory pool its engine allocates from):

```
rocm diagnose --model owner/repo:Q4_K_M --context-size 32768 --kv-cache-type q8_0
```

The answer is labeled `ESTIMATED: fits at N tokens` or
`ESTIMATED: does not fit at N tokens`, never `ready` or `blocked`: in `--json`
the `verdict` stays `undetermined` and the figures are under `model.estimate`.
It reports the largest context that fits with that KV cache type.

When the file does not fit at the size you asked for, it lists what would make
it fit:

- A smaller context
- A q8_0 or q4_0 KV cache (llama.cpp needs flash attention for a quantized V
  cache, and the estimate assumes it is on)
- A smaller quantization
- Keeping some layers on the CPU

Those are llama.cpp options (`--ctx-size`, `--cache-type-k`/`-v`,
`--n-gpu-layers`): **`rocm serve` does not take a context size, KV cache type
or GPU layer count yet**, so none of them is printed as a `rocm serve` command.
On an integrated GPU `rocm serve` does size the context window itself, from the
memory the GPU shares with the operating system (see
[GPUs with no ROCm build](#gpus-with-no-rocm-build)); that window is chosen for
the host, not for the context size estimated here, so the two can differ.

The estimate is built from these parts:

- **KV cache:** exact for a plain full-attention model.
- **Weights:** the file's own size from its tensor offsets, less the input
  embedding, which llama.cpp keeps in host memory. The exception is a model
  with tied embeddings (no separate output layer): llama.cpp uses the same
  tensor for the output layer on the GPU, so there it is counted. That case
  was not measured, and counting it can only overstate the figure.
- **Compute buffer and runtime reserve:** the only allowances. They are
  calibrated against real loads of two dense full-attention models on one
  MI300X with llama.cpp b9752, flash attention on: a Llama-3.1-8B-shaped and a
  Qwen2.5-1.5B-shaped GGUF, each with its own output layer. No
  mixture-of-experts, state-space, hybrid or sliding-window model was among
  them.

Another GPU, engine build or batch size can miss by more, so leave headroom.

A sliding-window model still gets a verdict: its KV cache is sized as if every
layer attended over the whole context, which can only overstate it. The
following get the figures, shown with this GPU's memory, but no fits /
does-not-fit verdict (`cannot_estimate`), because a "fits" that is too low
would be worse than no answer:

- A state-space or hybrid model, whose recurrent state is not counted, and a
  mixture-of-experts model, whose compute buffer was not measured (reason
  `unmeasured_layout`). Many current open models are mixture-of-experts or
  hybrid, so for a large share of them this gives the memory figures and leaves
  the comparison to the reader.
- A header without the feed-forward or embedding width, which size the compute
  buffer (reason `missing_metadata`).

The figures are compared with the total dedicated VRAM of the GPU with the most
of it that ROCm can see (or, on an integrated GPU, with the shared memory pool
its engine allocates from), the same figure a curated model's minimum is
compared with, not with what other processes have left free. Where memory cannot be
read, the memory the model needs is shown and nothing is compared.

When a device-visibility variable (`HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`) is set on a host whose GPUs
differ in memory, the figure may be for a different card. The mapping between
the mask and `amd-smi`'s numbering has not been checked on a multi-GPU machine,
and the report says so.

The memory figures are whole MiB, each rounded up, and the verdict is decided on
their sum, so what is printed always adds up. The largest context is also
capped at the context length the model was trained for.

How the flags apply:

- `--context-size` takes 1 to 16777216 tokens.
- Passing `--context-size` or `--kv-cache-type` for a curated model changes
  nothing, because a recipe's memory minimum is fixed; the report says so.
- Under `--report` the model is not assessed at all, so nothing is fetched for
  it, and `--context-size` and `--kv-cache-type` are ignored along with
  `--model`. A note on stderr names the flags that were ignored.

On an integrated GPU (APU) the comparison is made against the shared pool its
engine allocates from, with a note that the figure is a ceiling on memory the
operating system draws on too, so a `fits` there means "the machine would allow
this at best".

On a host with no GPU, an unreadable one, or an APU whose pool could not be
read, the answer stays `undetermined` but still shows what the file needs.
Layouts the formula does not describe (a file that is one shard of a split
model, latent attention, a model with no attention layers) are reported as such
instead of being estimated.

##### A whole repository at once

A GGUF repository usually publishes the same model at a dozen quantizations,
and picking one before you know which your GPU can hold is guesswork. Name the
repository with no `:QUANT` and every quantization in it is answered at once:

```
rocm diagnose --model owner/repo
```

The report lists them smallest first, each with its quantization, the size of
its file and its verdict, so the one a modest machine can run is at the top.
`--context-size` and `--kv-cache-type` apply to every row, and each row's
figures are built the same way, from the same parts, as the single-file
estimate above. What a row does not carry is the breakdown: it gives the
total, and asking about that quantization by name (`owner/repo:QUANT`) gives
the parts and the list of what would make it fit.

Each row is read from its own file's header: the weights are a file's size less
*its* header, so one quantization's header is never reused to size another.
That costs one request per quantization, so the read is bounded twice:
the smallest quantizations only, up to a cap, and the same time budget for the
whole repository (`rocm diagnose --help` gives both figures under `--model`).
Rows that cannot be sized fall into three distinct cases:

- **Not estimated (past the cap or time budget):** Listed with the reason and
  never guessed. Naming that quantization on its own reads and sizes it on a
  fresh budget outside the cap.
- **Reached but unreadable** (a gated or private repository, a missing file, or
  a header that will not parse): Listed separately and **not** offered the
  name-it-alone remedy, because asking for the same file again fails the same
  way; act on the reason shown on its row.
- **Read but not sizeable** (for example, one shard of a split model that
  carries metadata without weights): Listed separately too, because naming it
  alone gives the same answer instead of a size.

The header line counts only the quantizations this host's memory produced a
verdict for, so it never reports as "does not fit" a file that was never read
or one whose layout the estimate declines to judge; each says so on its own
row instead. A multimodal projector is not a language model and is left out,
and a repository whose only GGUF files are projectors says so instead of
showing an empty list.

The memory every row was weighed against is stated once under the table, with
the same disclosure the single-file answer carries: on an integrated GPU the
figure is a ceiling on a pool **shared with the operating system**, not
dedicated VRAM, and memory other processes already hold is not subtracted from
it. A host whose memory was never compared gets no such figure: the line
saying nothing was compared gives the reason instead of a number the
answer cannot stand behind. Where no `--context-size` was passed, the table
also says which default it sized every row at.

### Curated models

```
rocm model [--verbose]
```

`rocm model` (alias `rocm models`) lists the recommended local models, grouped by
the hardware they target. The recommendations are narrowed to the models this
machine's GPU memory can hold, at most three per hardware group, and the listing
says how many further curated models also fit. Where none of them fit it says so
instead of printing an empty list, and where this machine's GPU memory could not
be read the list is not narrowed at all and says it is not host-specific: an
unmeasured machine is never told its options are narrow.

An integrated GPU allocates from a pool it shares with the operating system
instead of from memory set aside for it, so that pool is the figure its list is
narrowed against (not the smaller BIOS carve-out such a part usually also
reports as VRAM), and the closing line says so: how much of that pool is free
depends on what else is running. A machine whose shared pool cannot be read
counts as unmeasured and is not narrowed: sharing memory and having a readable
amount of it are different things. `--verbose` names the figure the same way, as
a shared pool instead of as VRAM.

Pass `--verbose` to list every recipe, including ones hidden from the default
list and ones too large for this machine, with details such as aliases, data
type, minimum GPU memory, and preferred engines. The AMD Inference Microservices (AIM) Docker
images are among the hidden recipes: `--verbose` shows each one's supported GPU
families, the GPU count it needs per family, and whether it needs a Hugging Face
token (`requires_hf_token=yes`), and
`rocm serve <model> --engine aim` runs it (needs a reachable Docker daemon).
AIM entries are hand-maintained and record when they were last verified;
`rocm model --verbose` warns when one is over 180 days old (see
`docs/aim-catalog.md`).

### Model serving

Start a local OpenAI-compatible model server:

```
rocm serve <model> [--engine lemonade|vllm|aim]
                   [--device gpu_required|gpu_preferred]
                   [--gpu auto|<index>]
                   [--runtime-id KEY | --env-id ID]
                   [--host HOST] [--port PORT]
                   [--verbose] [--foreground | --managed] [--wait]
                   [--no-smoke-test]
                   [--allow-public-bind] [--require-api-key] [--api-key KEY]
                   [--temperature TEMP] [--top-p PROB] [--max-tokens N]
                   [--gpu-memory-utilization FRACTION] [--tool-call-parser NAME]
                   [--engine-env KEY=VALUE]...
```

Alongside the OpenAI-compatible endpoint, a served model gets an
Anthropic-compatible `/v1/messages` endpoint. It is shown as
`anthropic endpoint:` in `rocm services list` and in the interactive
`rocm serve` summary (a fresh launch waits briefly for it; if it is not there
yet, check `rocm services list`). `rocm services list` marks the endpoint
`(not responding)` when a ready service's endpoint does not answer.

It is a text-and-tools endpoint that answers both plain and `stream: true`
requests. It is a base URL: point an Anthropic client at it
(`ANTHROPIC_BASE_URL=<url>`) and send your endpoint key, if the service has
one, as `x-api-key` (the translation front also accepts a bearer token).

`rocm` runs a translation front on its own port, inside the serving process, so
it starts and stops with the service. It fronts the engine even when the engine
has its own `/v1/messages` route, because that route only accepts the served
model's name. Whatever model name the client sends, the served model answers,
and the reply names it.

The translation covers:

- Text turns, system prompts, `max_tokens`, `temperature`, `top_p`, `top_k` and
  `stop_sequences`
- Tool use: `tools` and `tool_choice` (including `disable_parallel_tool_use`),
  `tool_use` and `tool_result` blocks in the conversation, and `tool_use`
  blocks with the `tool_use` stop reason in the reply

Whether the model calls a tool depends on the engine. vLLM needs
`--tool-call-parser <name>` (and auto tool choice) for any `tool_choice` (`any`
and a named tool included); without one, it answers a request that names a
tool with a 400.

A streaming request is answered with Anthropic server-sent events built from
the engine's streamed chunks, but streaming a request that defines `tools` is
refused. Extended thinking, server tools (web search and the like), and image
or other non-text content blocks are refused with an Anthropic
`invalid_request_error` instead of being ignored.

`--engine aim` runs the model in a Docker container instead of a host
process; it requires a reachable Docker daemon and is Linux/WSL2 only.
`ROCM_CLI_AIM_READY_TIMEOUT_SECS` raises the 5-minute readiness wait for a
cold-start model download.

`--engine-env` passes an extra environment variable through to the engine's
own process/container (repeatable); currently only `aim` consumes these (for
example, `AIM_PROFILE_ID`). Handle secrets as follows:

- `KEY=VALUE` values are visible in the detached child's argv and in
  `rocm services list --json`, so do not put secrets there.
- Pass a bare `KEY` (for example, `--engine-env HF_TOKEN`) to forward the value
  from your current environment without storing it.
- A service restarted by the daemon after a crash (with the `server-recover`
  automation enabled) inherits the daemon's environment, not yours, so a
  forwarded secret must also be set there.

#### Ports and hosts

`--port` is optional on the default loopback host (`127.0.0.1`): omit it and
`rocm serve` picks the first free port in `11435`-`11535`, checking both
rocm-cli's own records and the OS. The non-interactive plan output (piped
output, or the Dash approval card) shows `Port: automatic; endpoint shown
after launch` while the launch is in flight and prints the concrete endpoint
once the port is actually leased; the interactive deployment summary table
only ever shows the final resolved endpoint.

Where several runs share one machine's network, set
`ROCM_CLI_SERVE_PORT_RANGE=FIRST-LAST` (for example `12000-12019`) to make
the automatic choice scan that window instead of `11435`-`11535`. An empty value
counts as not set. A value that is not two ports in that form, with the first
not above the last, makes an automatic `rocm serve` fail instead of falling back
to the default window; an explicit `--port` ignores it.

Pass `--port` explicitly to pin one; on `127.0.0.1`, an explicit loopback port
already reserved by another managed service is rejected up front, naming that
service and how to free it (`rocm services stop <service-id> --yes`). A port
held by an untracked process is rejected too, but without naming the holder.

`--host` to anything other than the default loopback address (`localhost`,
`::1`, `0.0.0.0`, or any other address) requires an explicit `--port`:
automatic selection only probes `127.0.0.1` and cannot promise a free port
anywhere else. An explicit `--port` on such a host is refused when a live
managed service already holds that port on the same address (`localhost` counts
as both loopback addresses) or on a wildcard listener that covers it (`0.0.0.0`
for IPv4 addresses, `::` for any); the OS is not probed on such a host, so any
other clash is reported by the engine when it starts.

`rocm services restart` and `rocmd`'s automatic recovery are deliberately
stricter about hosts than that launch check: they refuse to bring a service
back on a port that any other live managed service has recorded, whatever host
that service is bound to, because a `0.0.0.0` listener also covers the loopback
address.

#### Other serve options

`--gpu-memory-utilization` (a fraction above 0.0 and up to 1.0 of each GPU's
total video RAM, or VRAM) and `--tool-call-parser` (for example `hermes`,
`llama3_json`, or `mistral`, which also turns on automatic tool choice) apply to
vLLM only. Lower
the memory fraction when a small model shouldn't reserve most of a large card.
Without `--gpu-memory-utilization`, vLLM applies its own default, except on an
APU whose GPU shares system memory (such as Strix Halo), where `rocm serve`
asks for 0.3 and prints a `note:` saying so. That default is not applied on a
host with more than one usable GPU, nor when `HIP_VISIBLE_DEVICES` or
`ROCR_VISIBLE_DEVICES` is set (a host whose usable GPUs cannot be read counts as
having one, so the default is still applied there), nor when the model's catalog recipe already sets
`--gpu-memory-utilization` (that value is kept), nor when a running server of the
model was started without it and is reused as it is, provided the rest of its
recorded options match the request
([details](https://github.com/ROCm/rocm-cli/blob/main/docs/vllm.md#apus-whose-gpu-shares-system-memory)).
Pass the flag to choose another value, for example
`--gpu-memory-utilization 0.8`.

`--require-api-key` makes a loopback endpoint require an API key too, which
matters when something else republishes the port. A public bind generates a key
automatically unless you supply one. The key is kept in a file under the data
directory that only your user account can read. Set `ROCM_SERVE_API_KEY` instead of
passing `--api-key`, so the secret stays out of your shell history and the
process table.

With the vLLM and AIM engines, an endpoint bound to a public interface
(`--allow-public-bind`), or served with `--require-api-key`, answers only
clients that present its API key as an `Authorization: Bearer` header. That
holds on every route the server answers, not just the OpenAI `/v1` API,
including vLLM's own `/invocations`, `/tokenize` and `/metrics`. The exceptions
are `GET`/`HEAD /health` and CORS preflights: the `/health` liveness check
stays open.

An AIM container gets this check through `AIM_ENGINE_ARGS`. One whose image does
not apply it fails to start and its container is removed, instead of serving
with only `/v1` protected. A key-protected AIM launch also refuses to start when
it cannot read the image's config, or when `AIM_ENGINE_ARGS` (from
`--engine-env` or the image) is not a JSON object or already names a
`middleware`.

Because `/metrics` is covered, `rocm dash` cannot read engine metrics from a
key-protected vLLM server: it leaves that server's KV-cache, queue, throughput
and latency figures empty and keeps showing a warning such as
`vllm scrape: 1 failed (last: transport: GET http://<host>:<port>/metrics: status 401 Unauthorized)`.

`rocm bench load` sends no API key, so it cannot benchmark a key-protected
endpoint on any engine.

`--temperature` (>= 0.0), `--top-p` (0.0-1.0), and `--max-tokens` (> 0) set
server-wide sampling defaults for the launched engine. They apply only to
`vllm` and `lemonade`; other engines reject them. For vLLM they are folded
into a single `--override-generation-config` JSON object (`--max-tokens` maps
to vLLM's `max_new_tokens`); for Lemonade they pass straight through as
llama.cpp's `--temperature`, `--top-p`, and `--n-predict` flags. Each control
is optional and independent, so omit any of them to keep the engine's own
default.

#### Reusing a running service

`rocm serve` only reuses an already-running service for the same engine and
model if its sampling controls (and other recipe settings) match the ones
requested this time; otherwise it errors out instead of silently serving with
different settings. If you previously started a service with `--temperature`
(or another sampling flag) and now run `rocm serve` for the same model without
flags, or with different ones, stop the existing service first (`rocm
services stop <service-id> --yes`) or match the original flags.

Likewise, an explicit `--port` that differs from the port the running service
is already on is refused instead of silently ignored; omit `--port` to reuse
the running service, or stop it first to serve on the new port.

#### Foreground, background, and waiting

By default the server runs in the background under ROCm CLI's supervision. For a
fresh launch in a terminal it first prints the service id, how to follow its log
(`rocm logs --service <service-id> --follow`) and, for a public bind, the API
key.

While it starts, the status line follows the engine: a download, a weight load,
or the latest log line, until the server is ready or that wait fails (the engine
exits, a download stops advancing, or the startup deadline passes). When the
server is ready it prints a deployment summary: a table with the status, the
engine and the backend device the engine reports (for example
`rocm gpu 0 (AMD Instinct MI300X)`, or `vulkan (AMD Radeon Graphics)` where the
engine pinned no GPU ordinal), the full inference endpoint, the API-qualified
model name, and a quick smoke test (time to first token and approximate tokens
per second). The device is read back from the running engine, so it is that
engine's own account of the backend it was launched on instead of an
independent measurement of the hardware. `rocm services` reports the same
`device` for each running service.

When the engine reports the ROCm version it pinned for its GPU backend, the
summary adds a `backend ROCm` row naming it, `rocm services list` shows the same
version on a `backend ROCm:` line, and the dashboard's instance detail names it
too. Lemonade reports it for its ROCm backend, as the version its pin named when the
server became ready. That is the active ROCm runtime's version after a successful
alignment, and the version Lemonade pins when the alignment failed and `rocm serve`
fell back to the pinned backend, so a fallback is stated instead of assumed away.
Every start of the server reports its own, and a later reinstall does not change what
a running server shows. A restart clears the old value, and the new one is picked up
by the next `rocm` command that reads the server (`rocm serve`, `rocm services`), so
the dashboard can show none for a restarted or recovered server until then.

On an interactive terminal, if the smoke test cannot complete, the summary is
headed `(smoke test failed)`, shows the status as `started, smoke test failed`
instead of `ready`, and a note gives the reason and points at
`rocm logs --service <id>`. ROCm CLI does not stop the server, and the command
still exits 0.

The smoke test is one small chat request. It fails on:

- a refused connection, a timeout, or an HTTP error status other than 200;
- a streamed `data:` line that is not valid JSON, an error reported inside the
  response stream, or a response that ends before its declared length or
  chunked framing is complete; or
- errors on ROCm CLI's own side (finding no ready local service to send the
  request to, failing to read an entry in the services directory, or failing to
  write its audit-log entry after the stream).

An answer with no text is not a failure, because a reasoning model can spend its
small token budget before emitting any; the figures are then empty.

The smoke test cannot detect a 200 response that carries no stream data (an
HTML page or plain JSON) or a stream with no length or chunked framing that the
server closes partway through after any token, so the summary reads `ready` for
those. Because the request is addressed by model name, if the new server is
dead while an older ready server serves the same model name, that older server
answers and the summary reads `ready` with its figures.

A model that is still loading is not reported as a finished "not ready"
summary. The wait fails, and `rocm serve` exits non-zero, when:

- the engine reports failure or its process exits;
- a download percent stops advancing for 3 minutes (a line at 100% counts as
  loading);
- the endpoint has not listed the model and there is no engine log for 5
  minutes;
- a load log line stops changing for 5 minutes with the endpoint not yet listing
  the model; or
- 30 minutes have passed in all.

A stall leaves the server running: the message names
`rocm logs --service <service-id>` and `rocm services stop <service-id> --yes`,
and the background helper does not restart a live server for being slow until
those 30 minutes pass.

Engine log lines shown on the status line have credentials (the endpoint key,
`--api-key` and token values, `hf_` tokens) masked. Once the server lists the
model, the wait checks whether it can answer with a one-token request, first
right away and then at growing intervals up to every 15 seconds.

The device line is omitted when the engine cannot say yet. A server is reported
ready as soon as it answers, which can be before it has finished loading the
model, and until then the engine does not know which device it ended up on;
`rocm serve` waits for it instead of holding your terminal (up to about 14
seconds worst case: a 6-second device probe, plus Lemonade's 8-second inference
probe), and `rocm services` shows it once it is known. The GPU name is omitted
on a machine with more than one AMD GPU, where naming one of them could name the
wrong one.

Piped output, or a stderr that is not a terminal (`2>log`), keeps the 45-second
wait and reports the server as it stood then. Control returns to your shell with
the server still running; manage it later with `rocm services` (below).

`--verbose` (or `--foreground`) instead attaches to the server in the current
terminal and streams every engine log line. Use it to debug a startup problem.
The server still runs as a managed background process, so while streaming you
can:

- Press `Ctrl-D` to detach. The log stream stops, your shell comes back, and
  the server keeps running. Manage it afterward with `rocm services`.
- Press `Ctrl-C` to stop the server instead. If the stop answers that it
  could not confirm the server's process exited, the command prints the same
  report as `rocm services stop` on stderr and exits with an error. If the stop
  itself fails, the command says why on stderr, signals the server process
  directly and exits 0; if that signal fails too, it says so on stderr.

If the server dies on its own while you are attached, `rocm serve` exits
**non-zero** and prints why, quoting the end of the service log, and the service
is left marked `failed`. Stopping it deliberately (Ctrl-C here, or `rocm
services stop` from another shell) is not a crash: the service is never marked
`failed`, and the command exits 0 once the stop is confirmed. The one exception
is the unconfirmed-stop case described above, which still exits with an error:
that is a stop whose outcome is unknown, not a stop reported as a failure.

The same rule holds on **every** path a managed engine can die on, not only the
attached one. A background `rocm serve` whose child dies during the readiness
wait, a `rocm serve --wait` whose server dies before it answers, and a `rocm
services restart` whose engine dies on start all fail loudly: non-zero exit, the
reason, and both the service record and the engine state file left `failed`.
The readiness-wait and restart paths quote the failing lines straight from the
service log; `--wait` names the log to read instead of quoting it. A death that was *asked for* (`rocm services stop`, or
`rocm dash`'s stop action) is reported as a stop on all of them instead, and
rocm itself marks nothing `failed` for it.

A stop is not always a zero exit. `rocm serve --wait` exits non-zero when a stop
ends its wait, because the thing it was asked to wait for (the server becoming
ready) did not happen. It says `the server for service <id> was stopped before
it became ready`, not that the server failed to come up, and leaves the record
`stopped` instead of `failed`. See the `--wait` description below.

One caveat, because rocm is not the only writer. The Lemonade and vLLM engine
adapters treat a server that a termination signal ended as an unsuccessful exit
and write `failed` to the engine state file themselves, and ROCm CLI reads that
status back into the record. A deliberate stop of a Lemonade or vLLM server can
therefore still show `failed`. That status is the engine adapter's report, not
the result of the stop-versus-crash check above: `rocm logs --service
<service-id>` shows how the server ended.

The distinction is made from the stop's own recorded evidence, not from the
record's status: a reconciliation that merely notices the processes are gone
writes `stopped` too, and that is not proof anyone asked for it.

`--managed` is the explicit form of the default background behavior.
`--no-smoke-test` skips the post-startup inference probe.

`--wait` keeps `rocm serve` waiting until the server answers requests or its
engine gives up (vLLM and AIM after 5 minutes by default; raise it with
`ROCM_CLI_VLLM_READY_TIMEOUT_SECS` / `ROCM_CLI_AIM_READY_TIMEOUT_SECS`), with no
CLI-side stall limit or deadline, instead of the default wait above:

- **Server exits during wait:** If the server exits before answering, `--wait`
  ends non-zero instead of waiting forever. A crash or kill fails with an
  error pointing at the server's logs and leaves the record `failed`; a
  deliberate `rocm services stop` reports that the server was stopped before it
  became ready and leaves it `stopped`.
- **vLLM fatal startup errors:** A vLLM engine that logs a fatal error while
  starting (the engine core failing to start, or a GPU fault; see
  [Fatal engine errors during startup](https://github.com/ROCm/rocm-cli/blob/main/docs/vllm.md#fatal-engine-errors-during-startup)
  for the lines that count) gives up within seconds instead of at the timeout,
  tears down its server, and records the failure. `--wait` checks that the
  server is still running on every poll, so it reports that failure on its next
  poll and names the line. When waiting on a server an earlier `rocm serve`
  launched, it names no cause and keeps the readiness-timeout advice.
- **Lemonade startup limits:** A Lemonade `llama-server` started directly stops
  once it exits (reported at once), after 5 minutes without new log output, or
  after 30 minutes, and the failure quotes the end of its log. A model Lemonade
  loads through its router (see [Choosing the model form](#choosing-the-model-form))
  has no such stop in the engine; the interactive wait still gives up after 5
  minutes of silence while loading and leaves that server running.
- **Interrupting and reusing:** Ctrl-C ends the wait and leaves the server
  starting in the background; a generated API key (public bind) is printed when
  the wait begins so interrupting does not lose it. `--wait` cannot be combined
  with `--foreground` or `--verbose`. When the model is already being served
  and still starting, it waits on that server instead (an already-serving one
  is reported at once). Watch the download with
  `rocm logs --service <id> --follow` from another terminal.

#### Choosing the model form

Which model form to pass depends on the engine your GPU selects. The Lemonade
engine (Ryzen AI or Radeon) serves llama.cpp **GGUF** models. Pass a GGUF repo
with an explicit quantization variant, for example,
`rocm serve unsloth/Qwen3-0.6B-GGUF:Q4_0`. Lemonade also accepts
registered GGUF names such as `Qwen3-0.6B-GGUF`, or the `qwen-smoke` alias.

On Linux, direct serving resolves simple single-GGUF entries from the installed
Lemonade catalog. Entries needing additional files or model-specific options,
well-formed entries of an unrecognized shape, and registered names on Windows
use Lemonade's router instead. That includes a registered checkpoint that is not
a plain `owner/repo:variant`, such as one whose variant is `*`.

Explicit `owner/repo:variant` references require the selected GPU llama-server
backend. Direct serving uses that backend, including Vulkan when supported; it
does not select a stale ROCm binary merely because it is on disk. When Lemonade
selects a GPU backend other than ROCm, such as Vulkan, serving names that
backend instead of presenting it as ROCm. Neither route silently substitutes
the default model.

On Linux, if Lemonade's router fails to load or verify a registered model, `rocm
serve` stops the router and serves that model directly through the llama-server of
the backend Lemonade selected, when the catalog entry resolves to a simple
checkpoint. The serve log names the failure and the backend. This never uses a CPU
backend: with no GPU llama-server for the selected backend, or on Windows, the
router's error is returned and the service is marked failed. A server that did not
become ready, a failed backend selection and a later server exit are never retried.

The vLLM engine (Instinct) serves
**safetensors** repos, such as `rocm serve Qwen/Qwen2.5-0.5B-Instruct`.
A safetensors-only id has no GGUF build, so serving it through Lemonade fails
instead of silently substituting a different model.

The exception is a catalog recipe that lists Lemonade (`rocm model --verbose`):
it records the build each engine it lists should serve, so one name works on
each of them. `rocm serve qwen-small` gets the quantized GGUF build on Lemonade
and the safetensors repo on vLLM, and `resolved model` in the output names
which one it picked. A recipe that lists only vLLM, such as the `Qwen/Qwen2.5-0.5B-Instruct`
above, gives Lemonade nothing to fall back on and still fails there.

Some models (such as Llama) are gated and require Hugging Face authentication.
Log in with `huggingface-cli login` or set `HF_TOKEN` in your environment
before serving gated models. The exception is `--engine aim`, whose container
does not read your environment on its own: export `HF_TOKEN` and pass
`--engine-env HF_TOKEN` (see above), or `rocm serve` refuses a gated AIM image
before pulling anything.

#### Choosing a GPU

`--gpu` selects which AMD GPU the server runs on:

- **`auto` (the default):** probes per-GPU VRAM (through `amd-smi`, or the
  amdgpu DRM sysfs counters when `amd-smi` is not installed) and picks the
  lowest-numbered GPU that is idle and not already used by another ROCm CLI
  server (managed or foreground), falling back to the GPU with the most free
  memory.
- **A single index (`--gpu 1`):** pins a specific device. An index the machine
  does not have is refused before anything starts, and the error lists the
  indices that exist.

On Windows, the index check has these details:

- The index is checked against the AMD display adapters Windows reports (and
  against the `amd-smi` count when that works, whichever is lower). That list
  can include an adapter the ROCm runtime does not support, so the check can
  still accept an index the runtime cannot use; it is a guard against a
  mistyped index, not a guarantee the device is usable.
- If neither the Windows list nor `amd-smi` can be read, the index is used
  unchecked and `rocm serve` prints a warning on stderr saying so.

If a visibility mask is set but cannot be applied (on Windows
`HIP_VISIBLE_DEVICES` holding an empty value, a UUID, or an ordinal past the
adapters Windows lists; on Linux a mask when the GPU lists could not be read but
`amd-smi` still gives a count), the index is still refused when it is at or past
the GPU count, and one below the count is accepted with a warning that the mask
was not applied. When `amd-smi` gives a count and no mask is set, the Windows
list is not queried.

The selected GPU is exposed to the engine through `HIP_VISIBLE_DEVICES`. Serving
one model across multiple GPUs is not supported. Because selection uses the
`amd-smi` ordinal but is applied through `HIP_VISIBLE_DEVICES`, ROCm CLI warns
when `ROCR_VISIBLE_DEVICES` is set, because the two orderings can diverge.

#### Reuse is exempt from the no-GPU refusal

Under the default `gpu_required` policy, `rocm serve` on a host with no usable
AMD GPU fails fast with `no usable AMD GPU detected`, before any engine is
prepared or downloaded. A `rocm serve` that matches an **already-running
managed service for the same engine and model** skips that refusal and prints
the reuse summary instead. So on a GPU-less host, `rocm serve <model>` can
succeed when a matching service is already running, and fails fast otherwise.

The exemption is limited to that case, and nothing else about `gpu_required`
changes. The reused service was vetted against the policy at its own launch,
and the reusing invocation launches no process and does no GPU work. A live
service for a different engine does not soften the refusal, and neither does one
for a model whose name does not overlap. Those still fail fast with the usual
message and prepare nothing.

Matching the engine and model is necessary but not sufficient. The exemption
applies only when the service would *actually* be reused, and that is decided by
exactly the predicate the launch itself applies. All of these must hold:

- The recipe settings match (the sampling-control rule under
  [Model serving](#model-serving) above).
- A `--require-api-key` request is satisfiable by a service that already has a
  key.
- The service's recorded device policy satisfies this one: a `gpu_required`
  serve is not reused from a service recorded as `cpu_only`. That is the only
  policy pair refused; any other combination, including a record that predates
  the field and so names no policy at all, is accepted. (No `rocm serve` can
  record a `cpu_only` service today. `--device cpu_only` is refused outright
  because CPU is not a fallback path here, so that term is a guard, not a
  refusal you will meet.)

A live service that fails any of those is not reusable, so it buys no bypass:
`rocm serve` refuses on the GPU instead, which is the accurate message and
leaves your running server alone. (Telling you to stop it and re-run would not
help: the re-run would have nothing left to reuse and would hit the same GPU
refusal.)

Two limits are worth stating exactly, because they are easy to read as stronger
than they are:

- **Model names are matched leniently.** The check that decides whether reuse is
  even worth asking about uses the same two-way substring match the service
  listings use, so a live `qwen3-8b-instruct` service opens it for
  `rocm serve qwen`. On a GPU-less host that invocation then does engine
  preparation (possibly printing `Preparing <engine> for GPU serving...` and
  installing) *before* the refusal it ultimately gets, and if that preparation
  fails you get its error instead of the GPU one.

  Leniency is deliberate: tightening it would silently break legitimate reuse
  by short name. Only a model name that does not overlap is guaranteed to
  refuse first with nothing prepared.
- **The exemption does not apply with an explicit `--gpu <index>`.** It skips
  the no-usable-GPU bail, not the pinned-index check that follows it. That
  check refuses *every* index on a host with no usable GPU, because there is no
  visible ordinal for one to name. So `rocm serve <model> --gpu 0` is refused on
  a GPU-less host whether or not a reusable service is running, and so is
  any other index, such as `--gpu 1`. The exemption applies under the default
  `--gpu auto`.

#### When a serve runs out of GPU memory

When a vLLM serve that **this command launched** fails to become ready and its
engine log shows an out-of-memory (OOM) failure, the deployment summary adds a
note confirming the attempt ran out of GPU memory. The note names the two knobs
that can fix it (`--gpu-memory-utilization <fraction greater than 0 and at most
1>` and `--gpu <index>`), warns that lowering the reservation will not help if
the model does not fit, and prints a
`rocm diagnose --symptom '<your failing line>'` command for the full
busy-GPU-versus-model-too-large breakdown.

That advice follows what the launch ran with: it is written for vLLM's own
default reservation (about 90% of the GPU's memory), and for a launch that
carried `--gpu-memory-utilization` (including the 0.3 `rocm serve` applies on a
GPU that shares system memory), it names that fraction and points below it
instead. The summary also says when `rocm serve` chose it (the engine's own
failure message cannot tell, so it only states the fraction). A failing line
that cannot be placed in a shell-quoted argument intact (one containing an
apostrophe, for instance) is replaced by a canonical vLLM OOM symptom, which
reports the same cause.

One case makes the deployment summary and the engine's own failure message print
different commands for the same failure, and both commands are sound: a failing
line that carries **terminal control bytes**. These are escape sequences, such
as vLLM's colorized logger output, a repaint that moves the cursor (`ESC[1A`),
or one that clears the row (`ESC[2K`). The engine's failure message refuses the
raw line and falls back to the canonical symptom. The serve summary reads the
log *after* the engine has echoed its tail into it as the rows a terminal would
have drawn, so the note quotes that rendered row (real text the terminal
printed, carrying no control bytes) instead.

A bare carriage-return repaint is not that case. The log is split on `\r`, so
the allocator line comes back as a clean segment carrying no escape, and the two
surfaces quote it identically.

For the `--gpu-memory-utilization` flag and the quoting rule each printed
command follows, see the
[vLLM adapter page](https://github.com/ROCm/rocm-cli/blob/main/docs/vllm.md).

The note is deliberately narrow, so its absence is not evidence that memory was
fine. It appears only when all of the following hold:

- The engine is vLLM. It is the only engine with `--gpu-memory-utilization`.
- You are looking at the **interactive deployment summary**, the default
  background managed launch with a terminal on stdout. A piped, redirected, or
  otherwise scripted run prints the plain machine-readable form
  (`readiness: <status>`), which carries no *post-launch* notes. It still
  prints the pre-launch planning lines, including the low-VRAM `note:` when
  amd-smi reports a tight card, so a `note:` in piped output is never this one.
  With `--verbose` or `--foreground`, the engine log streams in your terminal
  instead, where the traceback is already in front of you. Either way, the log is on
  disk: `rocm services logs <service-id>`.
- The service **failed to become ready** (recorded status `starting`). A `ready`
  service, or a `running` one whose endpoint is up while the model is still
  loading, is healthy and is never given memory advice.
- The log tail carries a real allocator failure: `HIP out of memory`,
  `CUDA out of memory`, `hipErrorOutOfMemory`, or a `torch.OutOfMemoryError`
  corroborated by an allocator message. A bare "out of memory" phrase from the
  kernel OOM killer or an unrelated subprocess does not qualify, and a failure
  with no memory signature is never dressed up as one.
- **This** invocation launched the process. A `rocm serve` that reuses an
  already-running service launches nothing, and its summary carries no log path
  at all, so the running service's log is never read and this invocation is
  never blamed for another process's failure. Read that service's own log with
  `rocm services logs <service-id>` instead.
- **The failing line is still near the end of the log.** The summary reads a
  fixed tail of the engine log, and it reads it *after* the engine has appended
  its own failure message (which echoes that same tail back) to the file. A
  launch that OOMs and then logs another ~80 lines of shutdown can therefore push
  the allocator line out of the window the summary sees, and no note appears even
  though the engine's own message (in `rocm services logs <service-id>`, or in
  `--verbose`/`--foreground` output) names the OOM. The engine's message is the
  authority on whether the launch ran out of memory; this note is the convenience
  copy.

If the pre-launch low-VRAM warning already printed the
`--gpu-memory-utilization` advice for the selected GPU, the OOM note drops that
one sentence instead of repeating it. The rest of the note (the confirmation,
the model-too-large caveat, and the `diagnose` command) still appears.

A vLLM launch that fails to become ready with one of the fatal engine errors
that end a `--wait` early (see above) in the tail of its log, and no allocator
failure, gets a different note instead: it quotes the first such line, says the
server cannot recover so waiting longer or raising the readiness timeout will
not help, and points at `rocm examine` for the GPU and driver state. It is
printed instead of the memory note, never next to it: a log that carries an
allocator failure gets the memory note, even though the engine core also logs
`EngineCore failed to start` after it.

Apart from the allocator failure, the conditions above apply to it too, and a
`--wait` that ends on the server's death appends it to its failure like the
memory note (except when waiting on a server an earlier `rocm serve` launched,
which names no cause). A summary carrying either note is headed
`Deployment summary (failed to start)` with a `failed to start` status row
instead of `not ready yet` and `starting`, and omits the "may still be loading"
explanation. The
[vLLM adapter page](https://github.com/ROCm/rocm-cli/blob/main/docs/vllm.md)
lists the lines.

Manage background servers started with `--managed`:

```
rocm services list [--all] [--json]
rocm services logs <service-id> [--follow]
rocm services stop <service-id> [--yes]
rocm services restart <service-id> [--yes]
rocm services remove <service-id> --yes [--force]
rocm services prune [--older-than-hours <n> | --any-age] [--dry-run] [--yes]
```

`rocm services list --json` prints the stored records. A field with no value is
`null`, except a few keys that a record leaves out until it has a value for
them; read a missing one as unknown. `rocm services list --help` names those
keys.

`stop` and `restart` ask `[y/N]` (default: no) in an interactive terminal,
naming the server and its model, and `--yes` skips the question. Answering no
changes nothing and exits 0 with `nothing was stopped` or `nothing was
restarted`. Outside a terminal without `--yes` they refuse with exit 1, change
nothing, and end with the same command plus `--yes`.

`stop` reports a server stopped only once every recorded process is confirmed
gone. If it cannot confirm that, it prints `Local server stop not confirmed` on
stderr and exits with an error. It keeps the record, which still names the
processes, and any endpoint key, which the server might still be enforcing.

It names each process that, or a process under it, did not exit after it was
signaled. On Windows it also names a process that did exit (or was already
gone) when taking the processes under it down:

- Did not complete
- Found nothing, and no other recorded process is confirmed gone

It names it because, in either case, one of the processes under it might
still be running.

For a process it could not verify as the server's (its recorded start-time can
no longer be read back, or, on Windows, `rocm` cannot query it at all), it
signals nothing and names an operating-system command to check on it. It does
not suggest running the stop again: when only a process under the recorded one
survived, a second stop can report the server stopped while that process still
runs.

`list` asks each running server which backend and GPU it is actually on, so it
can take a few seconds instead of returning instantly. With the built-in
engines the query is capped in total (about 18 seconds worst case, however many
servers are listed), and a server that does not answer in time simply omits its
`device` line instead of holding up the rest of the list. That cap applies
only to built-in engines: an external plugin engine is run as a child process
and waited on without a deadline, so one that never exits can hold the listing
indefinitely. Asking about servers in `rocm chat` prints the same list and
shares the same behavior.

`list --json` does not ask each server which backend and GPU it is on: it emits
the stored service records, which have no `device` field. It still refreshes
each record's status first, so for a ready or running service it can query the
server's model list and, when no inference check has been recorded for that
service yet, send one small inference request (capped at 8 seconds). It is not
instant on a host with servers running.

`restart` starts a server again only once its stop has confirmed that every
recorded process is gone; if the stop cannot confirm that, it says so, starts
nothing, and leaves the stop request recorded.

After the stop confirms, `restart` first gives a lingering socket time to
clear. On the default `127.0.0.1` host, a port that nothing listens on but that
still cannot be bound, because the stopped server's last connection is closing,
is waited for, for a bounded time (`rocm services restart --help` gives it),
with a line on stderr saying so; a port something does listen on is refused at
once. Then `restart` takes the same
launch lock `rocm serve` uses and re-checks the port before it respawns: if
another live managed service is now recorded on that port, or (on the default
`127.0.0.1` host only) the port is bound by another process, it refuses and the
service stays stopped (`rocm services list` shows it). The lock wait is bounded
(5 seconds), unlike `rocm serve`'s: if a launch still holds the lock,
`restart` fails saying the server was stopped but not restarted and names
`rocm services restart <id> --yes` to run once that launch finishes.

`remove` deletes one record that is no longer running, together with its log,
its engine state file, its endpoint key file, and any copy of that key an
interrupted save left behind. A running server is refused, so stop it first.
`prune` does the same in bulk, always leaves running servers alone, and
additionally clears leftover files whose record is already gone.

A server counts as running while any process it recorded might be running. On
Windows that includes one `rocm` cannot query (a live process the account may
not open): `remove` and `prune` refuse such a record until that process is
gone.

`remove <service-id> --force --yes` is the way out for exactly that case. It
removes the record when a stop was requested, no recorded process is confirmed
running, and at least one could not be queried, and it says which one. It never
removes a record whose process `rocm` can see running. `prune` has no
`--force`, but when it leaves such a record alone it lists it with the exact
`remove --force --yes` command. `docs/manual-testing.md` walks through it.

Removal destroys both the log and the `restart` option for the records it
takes, so `prune` only considers records untouched for 24 hours. Age is
measured from when the record file was last written, so a stop, a restart, or a
status correction all count as touching it. Pass `--older-than-hours <n>` for a
different threshold, or `--any-age` to take every record that is not running
however recent. That is the flag `prune` names in its own summary when it
reports how many records it kept for being too recent. The two cannot be
combined.

A file whose record has not been written *yet* belongs to a server
that is still starting, not to something left behind, so `prune` waits for any
managed launch already under way to finish publishing its record before it looks
at the directory. That wait lasts as long as the launch does and has no timeout,
so it is usually imperceptible but is not bounded: on an interactive terminal
`prune` prints `Waiting for a launch already under way…` while it waits,
including under `--dry-run`. That notice goes to stderr and is suppressed when
stderr is not a terminal, so a piped or scripted prune waits silently. The same
lock runs in the other direction, so a `rocm serve`
started while a `prune` is scanning waits for the prune.

`--json` prints the service records verbatim, for scripting and for the remote
orchestration below.

### Remote machines (preview)

Run a model on a different GPU machine and reach it from your own. Both machines
join a [Tailscale](https://tailscale.com) network; the GPU machine serves the
model on its own loopback address and publishes that port onto the network, so
the endpoint keeps working after the command exits and answers from any of your
machines instead of only the one that started it.

```console
rocm remote targets [--tag <tag>]
rocm remote doctor <machine> [--symptom <text>] [--top <n>] [--ssh-port <port>]
rocm remote serve <machine> <model> [--engine <engine>] [--gpu <index>]
                                    [--ssh-port <port>] [--remote-port <port>]
                                    [--tailnet-port <port>] [--channel <channel>]
                                    [--install-rocm]
rocm remote status [<session>]
rocm remote attach <session>
rocm remote stop <session> [--force]
```

`targets` lists machines on your network. It does not check whether they can
actually serve, which is what `doctor` is for. `serve` prepares the machine
(installing the CLI if it is missing), starts the model, publishes the endpoint
and prints the address together with an API key.

Options of `serve`, besides the engine and GPU choice:

- `--ssh-port` is the SSH port for the control channel. `doctor` takes it too.
- `--remote-port` is the loopback port the model server binds on the remote
  machine (default 11434).
- `--tailnet-port` is the port the remote machine publishes to your network
  (default 8000).
- `--channel` is the release channel to install the CLI from when the remote
  machine does not have it (default `release`). It is not matched to the
  channel of this CLI, so name it if your machines should track something other
  than release.
- `--install-rocm` installs ROCm on the remote machine if it has none. Without
  it, `serve` stops and says to install ROCm there first.

`doctor` shows at most `--top` findings (default 5).

**The endpoint is reachable by every machine on your network that your network's
access rules allow**, not just yours. That API key is what stops anyone else
from using it, so `rocm remote` always sets one. This differs from local serving, which is
credential-free because only your own machine can reach it.

`status` reports the model and the endpoint separately, because either can fail
alone: a healthy model with no endpoint needs `attach`, not a restart. `stop`
withdraws the endpoint and stops the model, and keeps the session listed if it
cannot confirm both. Use `--force` to forget one whose machine is gone.

Sessions are recorded under the data directory in `remote-sessions/`, which is
created accessible to your user only on Linux. `serve` refuses to use a
directory owned by another user and says so before preparing the machine. If
`remote-sessions` is a link to a directory other users can access, it is
refused instead of changed; restrict the target directory with `chmod 700`.

A session record is skipped with a warning instead of acted on if it:

- names a remote command other than the ones `serve` writes;
- has a session id containing anything other than lowercase letters, digits,
  and `-`, or is not named after its own session id;
- is not a regular file; or
- on Linux, is owned by another user (including running `rocm remote` under
  `sudo` against your own records; run it as the user who created the
  session).

Refused records affect `status`, `stop`, and `serve`:

- `status` with no session named counts refused records instead of reporting no
  sessions, because the model a refused record describes might still be running.
- `stop` cannot reach a refused record, and a session name matching both a
  refused record's file name and a usable session is refused as ambiguous. Only
  the record's file name (which holds the peer name) is compared, so an ssh
  alias or IP address cannot match a refused record; use the exact session id
  when one is refused.
- `serve` on the machine and port a refused record names refuses with that
  record's warning instead of offering `stop`.


Removing a record forgets the session but does not stop it on the machine.

Communication with the machine uses your existing `ssh` setup. Set
`ROCM_REMOTE_SSH_CONFIG` to point at a configuration file other than the
default.

### Dashboard

```
rocm dash [--demo] [--replay <file>]
```

Full-screen TUI with Home, ROCm, Serving, Observe,
and Chat tabs. It shows GPU
utilization graphs, active serving instances, benchmark results, guided actions,
and a chat tab backed by any configured provider. See
[Interactive interfaces](#interactive-interfaces) for the tab breakdown.

For `rocm dash`:

- `--demo` runs a deterministic synthetic session with no GPU or daemon needed.
  It works on all platforms.
- `--replay <file>` replays a recorded newline-delimited JSON (NDJSON) session.
- Live mode works on Windows too, with a reduced view; see
  [Interactive interfaces](https://github.com/ROCm/rocm-cli/blob/main/README.md#interactive-interfaces)
  for what is missing.

### Bench

```
rocm bench load --endpoint URL [--model NAME] [--concurrency N,N,...]
                [--isl N] [--osl N] [--requests N] [--out FILE] [--auto-ramp]
```

Saturates a local OpenAI-compatible endpoint and reports rough client-side
throughput. It is a local smoke test, **not** an official ROCm or AMD benchmark.
`load` measures raw serving throughput with synthetic single-shot requests
(the vLLM `benchmark_serving` shape); it does not reproduce agent-shaped,
multi-turn, long-context tool traffic and isn't comparable to `*-agent-bench`
quality harnesses.

Flags and output for `rocm bench load`:

- `--endpoint` is the OpenAI-compatible URL shown by `rocm services list` (a
  plain host address without `/v1` also works). Only `http://` is accepted;
  `https://` endpoints are rejected outright, because the load generator has no
  Transport Layer Security (TLS) backend compiled in.
- `--concurrency` sweeps a comma-separated list of levels (default
  `1,8,32,64`, each 1-128); `--auto-ramp` ignores `--concurrency` and instead
  ramps `1,2,4,8,16,32,64,128` automatically, stopping early once generation
  throughput plateaus or the request queue backs up.
- `--isl` and `--osl` (input and output sequence length, default 1024 each) accept
  1-32768, and `--requests` (default 128) accepts 1-10000.
- Results are written to `--out` (default `<data-dir>/bench/results.csv`,
  where `<data-dir>` is `~/.rocm` unless overridden). This is intended to
  match the path the daemon tails to feed the dashboard's **Observe** tab. The
  CLI's default output path and the daemon's tailed path are computed
  independently. If either the CLI's data directory or the daemon's
  `bench_results_dir` config has been customized, confirm that they still point
  at the same file.

### Chat (preview)

```
rocm chat [--provider local|openai|anthropic] [--model NAME] [--prompt TEXT] [--tools]
          [--temperature TEMP] [--top-p PROB] [--max-tokens N]
```

Chat with an AI provider from the terminal. In an interactive terminal,
`rocm chat` without `--prompt` opens the dashboard chat, where you switch
providers with `/provider <name>`. With `--prompt`, or with input piped to
standard input, it sends one prompt and prints the reply.

A request in plain words, such as `rocm "what is the comfyui status"`, is [answered or planned](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/agent-interfaces.md#plain-language-requests) without starting a chat.

- `--provider` selects `local` (a model that `rocm serve` runs on this machine,
  the default), `openai`, or `anthropic`. A cloud provider needs setup
  first: run `rocm config enable-provider <provider>` and
  `rocm config set-provider-key <provider>`. See [Configuration](#configuration).
- Without `--model`, `local` uses only the built-in assistant model
  (`Qwen3-4B-Instruct-2507-GGUF` on Lemonade) and fails if that model is not
  being served. Any other model that `rocm serve` runs needs `--model`.
- `--tools` lets an OpenAI-compatible provider request ROCm tool calls.
- `--provider`, `--model`, and `--tools` apply to the one-prompt form. The
  dashboard chat ignores them; when `--provider` is given there, one note on
  standard error says it is not applied and to use `/provider <name>`.
- `--temperature`, `--top-p`, and `--max-tokens` are optional sampling controls
  forwarded to the request. Each is independent, so omit any of them to use the
  provider's default.
- A dashboard chat message waits up to 2 minutes for the whole reply, including
  any tool calls. The first message to a local model can take tens of seconds
  while the model reads the system prompt and tool list. Set
  `ROCM_DASH_CHAT_TIMEOUT_SECS` to a whole number of seconds from 1 to 3600 to
  change the wait; an unset, empty, non-numeric or out-of-range value keeps the
  2 minutes.
  The timeout message names the wait that applied and this variable.

With `--prompt`, the reply and tool output are printed with terminal escape
sequences and invisible characters removed, so a reply cannot hide part of a
line, retitle the window or write the clipboard; text it tried to hide is
shown. Every `rocm` error report is printed the same way. A change the assistant asks for with `--tools` is not made from
`--prompt`: it is shown as an `advanced manual command:` line, quoted for a
POSIX shell. A value the assistant chose, in that line or in a plan it asked
for, is refused if it holds a character a Windows shell reads as syntax even
inside those quotes, such as `'`, `&` or `%`; the message tells you to run the
command yourself with that value. A folder the CLI takes from your own
request, such as `install therock into <folder>`, is shown as you typed it; a
folder that reaches the CLI through the assistant's request is held to the
rule, even if you named it first.
See [LLM tool use](https://github.com/ROCm/rocm-cli/blob/main/docs/llm-tool-use.md)
for the exact set.

With `--provider local` and no `--model`, `--prompt` uses only the built-in
assistant (`Qwen3-4B-Instruct-2507-GGUF`). When it is not running but another
local server is ready, the command fails with an error on stderr that says a
server is running, lists each ready server by the name `--model` accepts and
prints the `rocm chat --provider local --model <name> --prompt …` command that
uses it. `--tools` always uses the built-in assistant, even when `--model`
names another model, so with `--tools` that command leaves `--tools` out and
the error says why. A `--model` that no ready server serves
gets the same list. When nothing can answer the prompt, the prompt is not sent
and the exit code is non-zero. With no server at all the error on stderr says
"No local assistant is running yet." and how to start one. With `--tools`, a
read-only status question can still be answered from the CLI's own checks and
exits 0.

In the interactive chat session, if no local engine is reachable and no API
key or URL is configured, chat falls back to the no-key ChatGPT OAuth sign-in.
That backend ignores all three sampling flags and logs a warning saying so. The
non-interactive `--prompt` and piped-input path never reaches this fallback.

### ComfyUI (preview)

Install and manage ComfyUI for image generation (alias: `rocm comfy`):

```
rocm comfyui install    [--runtime-id KEY] [--reinstall] [--dry-run] [--yes]
rocm comfyui start      [--host HOST] [--port PORT] [--no-open-browser] [--yes]
rocm comfyui stop       [--yes]
rocm comfyui status
rocm comfyui logs       [--lines N]
rocm comfyui models-path
```

The options, what `install --reinstall` deletes, keeps and sets aside, and how
the commands behave when ROCm CLI's saved record of a running ComfyUI cannot be
read are described in the
[ComfyUI reference](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/commands/comfyui.md).

### Automations (preview)

```
rocm automations list
rocm automations enable <watcher-id>  [--mode observe|propose|contained]
rocm automations disable <watcher-id>
```

Automations are optional background checks, called watchers, that can propose or
apply changes automatically. `list` shows the available watchers and their IDs.
`enable` turns one on, and `--mode` sets how far it can act:

- `observe` reports what it finds and changes nothing.
- `propose` queues a suggested change for you to approve, for watchers that can
  make one.
- `contained` lets a watcher act on its own only where that is safe. Today only
  `server-recover` does: it restarts a managed service that failed. The other
  watchers stay review-gated or record only in this mode.

Enabled watchers run in a background helper process (`rocm daemon`), which
`enable` starts, and `rocm serve` starts too while any watcher is on. All
watchers are off by default, so serving a model starts no helper. The helper
exits on its own within a few seconds once no watcher is enabled; disable each
enabled watcher to stop it. `rocm daemon --status` shows whether it is running.
The helper is not tied to a service: while a watcher is enabled it outlives
`rocm services stop`, and that command, like `rocm uninstall`, says so.

### Configuration

Show or change ROCm CLI's saved settings: the default engine and runtime,
which runtime each engine prefers, [the local GPU telemetry mode](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/agent-interfaces.md#telemetry), and the
provider used for ambiguous natural-language plans, and which cloud assistant
providers are enabled for `rocm chat --prompt` and planning (including storing
their API keys). The settings you
change with environment variables instead are listed, with their defaults, in
[Environment variables](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/environment-variables.md).

```
rocm config show
rocm config set-default-engine <engine>
rocm config clear-default-engine
rocm config set-default-runtime <runtime-id>
rocm config clear-default-runtime
rocm config set-engine <engine> [--runtime-id KEY | --env-id ID | --clear]
rocm config set-telemetry local|off
rocm config set-planner-provider <provider>
rocm config clear-planner-provider
rocm config enable-provider <provider>
rocm config disable-provider <provider>
rocm config set-provider-key <provider>
rocm config clear-provider-key <provider>
```

Settings live in `config.json` in the config directory and are replaced in one
step, so an interrupted save leaves the previous file instead of a truncated
one. On Windows, a replace that fails part-way can instead leave the new
settings in a `config.json.tmp-*` file beside it, which the error names: rename
it back to `config.json` before running another command.

Commands that change settings at the same time, from two terminals or a script,
take turns. Each reads the file only once the previous change is saved, so none
of them undoes another's change. One that waits more than 30 seconds for its
turn stops with an error saying it did not save its change to the file.

The turn-taking goes through `config.json.lock` beside the file, so a config
directory where that file cannot be created, such as a read-only one, refuses
every settings change. The lock file can stay there and must not be deleted
while a command is running.

If the file exists but cannot be read (a bad hand edit, for example), ROCm CLI
reports it and does not save over it, so the settings in it are never replaced
with defaults. Unless `ROCM_CLI_DATA_DIR` is set, the file also records where
runtimes are kept. When it is too damaged to read even that, commands stop and
say how to recover (`rocm diagnose` still runs).

Repairing the file restores everything. Meanwhile, setting `ROCM_CLI_DATA_DIR`
points commands back at your runtimes' folder; the error names the folder when
the file still shows it. Until the file is repaired, any command that changes
settings still stops on it, and other commands either stop too or run on
default settings.

To start over instead, rename the file yourself. The error names the exact file
it read (under `ROCM_CLI_CONFIG_DIR` when that is set) and a name to give it,
`config.json.broken` beside it; ROCm CLI does not rename or move it for you.
That resets every setting to its default, and runtimes in a custom folder then
need `ROCM_CLI_DATA_DIR`, which the error names when the file recorded that
folder.

### Setup

```
rocm setup status
rocm setup reset
```

Manage first-time setup state. `status` shows whether first-time setup has
completed. `reset` clears the recorded completed or dismissed state. Nothing
auto-triggers onboarding from this alone; to open it manually, run `rocm dash`,
switch to the **Observe** tab, and press `n`. ROCm installs, API keys, and
provider settings are left untouched.

### Logs and cleanup

```
rocm logs [--service <service-id> [--follow]] [--search TERM ...] [QUERY ...]
rocm services logs <service-id> [--follow]

rocm uninstall [--yes] [--dry-run]
               [--keep-binaries] [--keep-config] [--keep-data] [--keep-cache]
               [--force-dev-binaries]
```

`--follow` (`-f`) keeps printing a server's new log output, such as a model
download's progress:

- It runs until the server stops. A server that ends `failed` makes the command
  exit non-zero. A server that is already `failed` when the follow starts also
  exits non-zero, after printing its log.
- It prints `Service <id> is ready.` when the server finishes starting.
- `Ctrl-C` ends the follow and leaves the server running. On a terminal, a
  line stays on the row under the newest output:
  `Ctrl-C stops following, the server keeps running. Following <id>`
- With piped or redirected output, stdout carries the log text alone. The hint
  (once), the `is ready.` line, and the `stopped following.` line go to stderr.

`rocm uninstall` removes four categories of files that ROCm CLI manages on this
computer: its binaries, configuration, data, and caches. It lists what it will
do and asks `[y/N]` (default: no) before doing it.

Each folder in the list shows its size, the total size of the files below it (a
file with several names counts once per name), so you can see what an entry
such as `~/.rocm` contains before you answer. Measuring a large install can
take several seconds, and longer the first time after a while; at a terminal a
spinner on stderr shows while it does.

Size reporting details:

- A size followed by `or more` means part of the folder could not be read, and
  `size unknown` means none of it could.
- A folder inside another listed folder (such as the cache folder inside
  `~/.rocm`) says so instead of repeating a size already counted there, and a
  folder listed twice under two spellings of the same location is counted once.
- A folder that is a link is shown as one: that entry unlinks it and does not
  follow it, so what it points to is removed only if it is, or lies inside,
  another folder in the listing (such as a cache link into the config folder),
  and then with that folder.

A run with `--yes`, or one outside a terminal without it (which is refused), is
not measured, because nobody is deciding on the sizes; a `--dry-run` always is.
On every run that will remove something (with or without the question), the
review notes that removal is permanent: nothing is moved to a trash and ROCm
CLI keeps no copy. (A `--dry-run` removes nothing, so it omits this line.)

Only `y` or `yes` proceeds. Enter, `n` and `no` cancel: it prints
`uninstall cancelled`, removes nothing and exits with code 5, the status `rocm
fix` also uses when a confirmation is declined, so a script can tell a decline
from success (0) and from a failure (1). Any other answer cancels the same way,
after a line saying that the answer was not understood and is treated as no. The
refusal outside a terminal keeps exit code 1, as described below.

Use `--dry-run` to only list, and `--yes` to skip the confirmation. There is no
`--force`: passing it is refused, ending with a `Try:` line that repeats your
command with `--yes` in its place. `--force-dev-binaries` is a separate opt-in
for development builds. At a terminal, a dry run that finds something to remove
ends by saying to run the same command again without `--dry-run`. With nothing
to remove, or when stdin or stdout is not a terminal (its output is piped or its
input is redirected), it says nothing about a next step.

It does not create the folders it reports on: with `--keep-binaries`, on a
computer where ROCm CLI never ran, it says there is nothing to remove. Outside
an interactive terminal, when there is something to remove, it refuses with
exit code 1 and removes nothing unless you pass `--yes`. The refusal ends with a
`Try:` line that is the same command with `--yes` added.

Run either `Try:` line in the same environment as the refused command. It
repeats the flags, not variables such as `HOME` or `ROCM_CLI_CONFIG_DIR` set in
front of the command, and without them it removes the default folders.

Each `--keep-*` flag skips the removal of one category:

- `--keep-binaries` keeps the installed ROCm CLI binaries.
- `--keep-config` keeps your saved settings.
- `--keep-data` keeps app data such as logs, services, engines, downloaded
  models, the managed ROCm SDK installs, the managed Python interpreters
  (`<data-dir>/python`), and the managed `uv` package cache.
- `--keep-cache` keeps the caches under the cache directory. It doesn't cover
  the managed `uv` package cache, which `--keep-data` controls.

By default, the configuration and data directories are both `~/.rocm`, and the
cache directory is `~/.rocm/cache`. The `ROCM_CLI_CONFIG_DIR`,
`ROCM_CLI_DATA_DIR`, and `ROCM_CLI_CACHE_DIR` environment variables move them;
when only `ROCM_CLI_DATA_DIR` is set, the cache directory moves with it, to
`<data directory>/cache`. A cache that an earlier version kept at `~/.rocm/cache`
while only `ROCM_CLI_DATA_DIR` was set is no longer used or removed by
`rocm uninstall`. Delete it by hand if you don't need it. `uninstall` removes a
category's directory unless you keep that category, so on a default
installation a flag doesn't protect its files by itself. To keep your settings
and data, pass `--keep-config` and `--keep-data` together. Run with `--dry-run`
first to confirm what is kept.

The binaries it removes include the running `rocm.exe` on Windows. It also
undoes the `PATH` change the installer made: the marked block in your shell
profile, or the user `PATH` entry the Windows installer recorded adding. That
change stays when other programs live in the same folder, because they might rely
on it (the review names them), and with `--keep-binaries`. A `PATH` line you
wrote yourself is never touched. The `PATH` change is undone first: if it can't
be, nothing is removed, so you can fix the cause and run `rocm uninstall` again.
Each step is reported as it finishes, so if a later step fails, the output
still shows what was already removed. A folder that a link removed earlier cut
off from its path is the one exception: it is reported once the other steps
have had their turn, because a later step can still remove the place it is in,
and it is reported even if a later step fails.

On Linux it also removes the fish completion script (`completions/rocm.fish`
in fish's config folder) that the installer recorded writing, even when the
`PATH` change stays for other programs, and keeps it with `--keep-binaries`.

The installer starts that file with a line naming the folder it installed into,
and uninstall removes the file only when that line names its own folder. A
`rocm.fish` you wrote yourself, a link, or one another install folder wrote
since is left in place, and the review says so under `Left alone:`. If the
file cannot be removed, uninstall prints a warning naming it and carries on,
because the completions are only a convenience; delete it yourself then.

If a config, data, or cache folder is a link to somewhere else (for example a
cache moved to a bigger disk), `rocm uninstall` removes the link and does not
follow it, whether or not the setting ends in a `/`. The target folder is left
alone unless it is, or lies inside, another folder being removed (a cache link
into the config folder, say).

On Linux or WSL, when that link is itself being removed, a folder spelled
through it (such as the default cache at `~/.rocm/cache` when `~/.rocm` is the
link) cannot be reached by that path once the link is gone, because removals
run in the order of the paths as written. In that case:

- `rocm uninstall` does not remove it by that path; the review lists it under
  `Left alone:` with its real location, notes that it can be deleted by hand,
  and does not report it as removed.
- If another folder being removed holds it (for example, a config or data
  folder set to the link's target), the review notes under `Please review:`
  that it goes with that folder.
- This follows how the settings are written: the same cache written as its real
  location is removed, and so is a cache spelled through the link when no
  setting names the link (by default that takes `--keep-config` and
  `--keep-data` together).
- A spelling the review does not match to the link — such as one with a `..`
  before the link (`x/../.rocm/cache`) or another link pointing at the config
  link itself — is not set aside: if it sorts after the link, the run says it
  left that folder in place, and if it sorts before the link, it is removed
  through the link. Another link pointing straight at the config link's target
  stays reachable, so what is spelled through it is removed.

When `rocm uninstall` cannot tell what became of a folder cut off like this, it
says so instead of calling it removed. If the place the review recorded for it
cannot be read, it prints `warning: could not check whether … was removed`, with
the error and where the folder is recorded. If the review recorded no place for
it, it prints `warning: could not tell whether … was removed`. In both cases,
look at the folder yourself.

If `rocm uninstall` cannot check whether one of those folders is there (for
example, a link on the way loops back on itself), it stops with an error naming
the folder before anything is removed.

When you run `rocm` from a cargo `target` build, `uninstall` skips binary
removal. Pass `--force-dev-binaries` to remove the ROCm CLI binaries in that build
directory. It also skips binary removal when `rocm` runs from a Python
environment that a package manager (`pip`, `pipx`, `uv tool`) may own, and names
the command that removes it (`pip uninstall rocm-cli`); `--force-dev-binaries`
does not change that.

Before removing anything, `uninstall` prints warnings, among them:

- Managed service records exist. `uninstall` doesn't stop their background
  processes.
- Remote sessions exist. For each one, run `rocm remote stop <session>` first.
  Otherwise the model keeps running on the remote machine with its endpoint
  published, and the record that tracked it is gone.
- Remote session records exist that `rocm remote` refuses to use.
  `rocm remote stop` cannot reach them, so check each machine they name before
  uninstalling.

It also names the shared caches: a `uv` package cache that `UV_CACHE_DIR` or
the default `~/.cache/uv` points to, and the Hugging Face model cache. One that
lives outside the folders being removed is left in place; delete it yourself if
you no longer need it. If one sits inside a folder being removed (for example
`ROCM_CLI_CACHE_DIR=~/.cache`), the review says it WILL BE DELETED before you
confirm, and which `--keep-` flag keeps it.

The Python interpreters ROCm CLI provisions live in `<data-dir>/python` and go
with the data folder, so `--keep-data` keeps them. Unlike the `uv` and model
caches above, the interpreter folder is not named in the review. If
`UV_PYTHON_INSTALL_DIR` is already set in the environment, ROCm CLI does not set
it and `uv` uses that folder instead of `<data-dir>/python`; `uninstall` has no
check of its own for it, so it is deleted, without a warning, only when it
happens to sit inside a config, data, or cache folder being removed, and left
alone otherwise. Interpreters that an earlier version provisioned somewhere else
stay where they were: they are not migrated or cleaned up, and `uninstall` does
not touch them.

`rocm uninstall` removes a config, data, or cache folder inside your home
folder as usual. It never removes:

- `/`, your home folder, or a folder that contains it;
- `/usr`, `/etc`, `/boot`, `/bin`, `/sbin`, `/lib`, `/lib32`, `/lib64`, `/libx32`, `/sys`, `/proc`, `/dev`,
  `/run`, `/media`, `/snap`, `/mnt/wsl`, `/mnt/wslg`, or anything inside them (on Windows, `Windows`,
  `Program Files`, `Program Files (x86)`, and `ProgramData` on the system drive,
  and the same folders on a drive WSL mounts at `/mnt/<drive>`);
- a folder other programs share: anything directly under `/` (`/opt`, `/srv`,
  `/tmp`, ...), `/var/lib`, `/var/cache`, `/var/log`, `/var/tmp`, or a mounted
  drive itself (`/mnt/c`);
- another user's home folder (anything under `/home`, `/Users`, `C:\Users`,
  or a WSL drive's `Users`, or beside your own home, that is not inside yours).

Anywhere else outside your home folder (`/opt/rocm-cli`, `/srv/rocm`,
`/mnt/d/rocm`, or another disk), it removes a folder only if it carries a
`.rocm-cli-root` file. ROCm CLI writes that file only into a folder it creates
itself: the config, data, and cache folders when setup, the first log line, or
the first config save creates them; the cache folder its download metadata or a
vLLM install first writes to; and an SDK `--prefix` it creates. A folder that
already existed, was made by hand, was made by an earlier release, or was
created by some other command is not marked and is refused until you create the
file or keep the folder.

The check inspects where a folder really lives as well as how it is written, so
`ROCM_CLI_DATA_DIR=.` run from your home folder, a home reached through a
linked parent folder, or a system folder reached through a link is caught too.
A setting naming a file or a link instead of a folder is judged by where its
folder really is: with `~/x` linked to `/etc`, `~/x/config.json` is refused as
`/etc/config.json` (the link itself is only unlinked, never followed). If an
existing system folder cannot be resolved, the uninstall is refused as
unresolvable.

If a folder is refused (for example `ROCM_CLI_DATA_DIR=/`, or an SDK installed
with `--prefix ~`), the review lists it under "Refused" with why and the
setting it came from, the command exits with an error, and nothing is removed.
The message says what clears it: re-run with the `--keep-config`,
`--keep-data`, or `--keep-cache` flag to leave that folder in place; point the
`ROCM_CLI_*_DIR` variable it came from elsewhere; or, for an unmarked folder
that is ROCm CLI's, create the `.rocm-cli-root` file it names. For a folder
set by `setup.therock_venv`, use `--keep-data`: moving that setting would leave
the SDK installed there behind. The same flags work in the dashboard's
`/uninstall` and in the assistant's preview, and their refusals name the same
setting. Between the review and the removal, each folder is resolved again;
if it now points somewhere else, the uninstall stops instead.
`rocm runtimes uninstall` and `rocm storage remove-old-installs` keep their own
rule for runtime folders.

### Shell completions

`rocm completions <shell>` prints a completion script for the given shell to
stdout. Supported shells are `bash`, `zsh`, `fish`, `elvish`, and `powershell`.

```
rocm completions <bash|zsh|fish|elvish|powershell>
```

Install the script for your shell.

For bash, per user with no `sudo`, run the following command. Add the line to
`~/.bashrc` to persist it:

```bash
source <(rocm completions bash)
```

For bash, system-wide, run the following command. It requires the
`bash-completion` package:

```bash
rocm completions bash | sudo tee /etc/bash_completion.d/rocm > /dev/null
```

For zsh, per user, the directory must be on `$fpath` and `compinit` must run:

```bash
mkdir -p ~/.zsh/completions
rocm completions zsh > ~/.zsh/completions/_rocm
```

Then add these lines to `~/.zshrc`, before `compinit`:

```zsh
fpath=(~/.zsh/completions $fpath)
autoload -Uz compinit && compinit
```

For fish, the Linux installer writes this file when fish is installed (in fish's
config folder, which `XDG_CONFIG_HOME` sets: see the
[installer variables](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/environment-variables.md#installer-variables)).
To refresh it, run the installer again. A file you write with the command below carries no installer
marker line, so `rocm uninstall` leaves it in place:

```bash
mkdir -p ~/.config/fish/completions
rocm completions fish > ~/.config/fish/completions/rocm.fish
```

For elvish, run the following commands once. Running them again appends a
duplicate block to `rc.elv`:

```text
mkdir -p ~/.config/elvish
rocm completions elvish >> ~/.config/elvish/rc.elv
```

For PowerShell, the following command applies to the current session only. To
persist it, append the output to `$PROFILE`:

```powershell
rocm completions powershell | Out-String | Invoke-Expression
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## More docs

- [Architecture overview](https://github.com/ROCm/rocm-cli/blob/main/docs/architecture.md)
- [Testing and verification](https://github.com/ROCm/rocm-cli/blob/main/docs/testing.md)
- [Developer manual QA](https://github.com/ROCm/rocm-cli/blob/main/docs/manual-testing.md)
- [Engine plugin policy](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md)
- [vLLM adapter](https://github.com/ROCm/rocm-cli/blob/main/docs/vllm.md)
- [UX guidelines and CLI output style](https://github.com/ROCm/rocm-cli/blob/main/docs/ux-guidelines.md)
- [JSON output](https://github.com/ROCm/rocm-cli/blob/main/docs/json-output.md)
- [LLM tool use](https://github.com/ROCm/rocm-cli/blob/main/docs/llm-tool-use.md)
- [Automations](https://github.com/ROCm/rocm-cli/blob/main/docs/automations.md)
- [Host probing](https://github.com/ROCm/rocm-cli/blob/main/docs/host-probing.md), a snapshot of how host detection is split across the CLI's two probing stacks, not maintained documentation
- [Release notes](https://github.com/ROCm/rocm-cli/blob/main/docs/rocm-docs/release-notes.md)
