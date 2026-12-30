<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Environment variables

This page lists the environment variables that `rocm`, `rocmd` and the two
installers read and that you can set to change how they behave. Each entry gives
the default, which is what happens when the variable is not set, and what the
variable does.

A variable whose name starts with `ROCM_` and that is not listed here is internal
plumbing, a build stamp, a ROCm runtime variable that ROCm CLI sets for the engines
it starts (such as `ROCM_SDK_ROOT`) or a switch for tests. That covers `ROCM_E2E_*`,
`ROCM_TEST_*`, any name containing `TEST`, and any other name that only a build
made for end-to-end tests reads (such as `ROCM_CLI_COMFYUI_SOURCE_ARCHIVE_URL_OVERRIDE`).
Do not rely on it: it can change or
disappear without notice. The list is kept by hand and is not yet checked against
the source by a test.

## How values are read

- **Any value:** the switch is on whenever the variable is set, even to an empty
  string. Unset the variable to turn it off. Setting it to `0` does not.
- **Affirmative value:** `1`, `true`, `yes` or `on`. Anything else, including `0`
  and `false`, leaves the switch off. Most
  switches match these without regard to case. The exceptions are
  `ROCM_CLI_REQUIRE_METADATA_SIGNATURE` and `ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED`:
  they accept each word in lower case or all upper case only (`TRUE`, but not
  `True`). The installers' switches (`ROCM_CLI_REQUIRE_SIGNATURE`,
  `ROCM_CLI_DOWNLOAD_ONLY`, `ROCM_CLI_UPDATE_SHELL_PATH` and
  `ROCM_CLI_UPDATE_USER_PATH`) follow the next rule instead.
- **Installer switch:** `install.sh` and `install.ps1` read these the same way.
  `1`, `true`, `yes`, or `on` turns the switch on and `0`, `false`, `no`, or `off`
  turns it off, without regard to case and ignoring spaces, tabs, and line breaks around the value. An
  unset, empty, or blank variable keeps the switch's default. Any other value,
  such as a misspelling like `ture`, stops the installer with an error that
  names the variable, before it downloads or changes anything, instead of being
  read as on or off.
- **Number of seconds:** a whole number greater than zero. A value that is blank,
  zero, or not a number is ignored and the default applies.
- **Paths:** an empty value counts as unset, with two exceptions. An empty
  `ROCM_CLI_PYTHON` is not searched past: the install stops with an error that
  names the variable. An empty `ROCM_CLI_VLLM_COMMAND` does not fall back to
  `VLLM_COMMAND` or the other ways of finding vLLM: it is an error. Unset these
  two, instead of setting them to nothing, to get the default.

Where a command-line flag sets the same thing as a variable, the entry says which
one wins.

## Folders and data

ROCm CLI keeps its settings, data and caches in three folders. By default the
configuration and data folders are both `~/.rocm` and the cache folder is
`~/.rocm/cache` (`%USERPROFILE%\.rocm` on Windows). See
[Logs and cleanup](commands.md#logs-and-cleanup) for what `rocm uninstall` removes
from each of them.

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_CONFIG_DIR` | `~/.rocm` | Moves the configuration folder, which holds `config.json`. The installers also read it to find where to create a starter `config.json` when there is none. |
| `ROCM_CLI_DATA_DIR` | `~/.rocm`, or the folder named by `setup.therock_venv` in `config.json` | Moves the data folder: runtimes, engines, logs, service records and downloaded models. The variable wins over `setup.therock_venv`. |
| `ROCM_CLI_CACHE_DIR` | `<data folder>/cache` | Moves the cache folder. When only `ROCM_CLI_DATA_DIR` is set, the cache folder follows it to `<data folder>/cache`. |

## Python and uv

ROCm CLI uses a managed copy of [uv](https://docs.astral.sh/uv/) to create
environments and to install Python when the machine has no suitable interpreter.

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_PYTHON` | not set | Path of the Python interpreter to use for ROCm setup. It must be usable for the install being made, or the install stops with an error that names the variable. When it is not set, ROCm CLI looks for a suitable interpreter on `PATH`, then uses its saved managed Python, then prepares a managed one. `rocm engines shell` also sets it; see [Set by ROCm CLI](#set-by-rocm-cli). |
| `ROCM_CLI_MANAGED_PYTHON_VERSION` | the version the install requires | The Python version ROCm CLI prepares when it needs a managed Python. A blank value is ignored. An install refuses a version whose wheels do not match what it needs. |
| `ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP` | off | With an affirmative value, a machine with no usable interpreter is refused instead of getting a managed Python. |
| `ROCM_CLI_UV_BINARY` | not set | Path of a `uv` you already have. ROCm CLI uses it as it is and never downloads, locks or replaces it. A value that is empty or does not name an existing file is ignored. |
| `ROCM_CLI_UV_VERSION` | the release this ROCm CLI pins | The `uv` release ROCm CLI downloads: an exact release number such as `0.8.4`, or `latest` for the newest one. `latest` is fetched once and the copy is reused until you delete `tools/uv/latest` in the data folder. The default is a pinned release so that a new `uv` cannot break `rocm install sdk` before it has been checked. `uv` 0.14 and newer, whether chosen here or named with `ROCM_CLI_UV_BINARY`, refuses wheels that declare a script named `amdclang++`, which the 10.2.0 ROCm SDK wheels do. A blank value counts as unset. |
| `ROCM_CLI_UV_TIMEOUT_SECS` | `600` | Network timeout for `uv`, in seconds. ROCm CLI passes it to `uv` as `UV_HTTP_TIMEOUT`. |
| `ROCM_CLI_PIP_TIMEOUT_SECS` | `600` | The older name for `ROCM_CLI_UV_TIMEOUT_SECS`, used only when that one is not set. |
| `ROCM_CLI_UV_CACHE_DIR` | `<data folder>/uv-cache` | Folder for the `uv` package cache. It wins over `UV_CACHE_DIR`. A blank value is ignored. |
| `UV_CACHE_DIR` | not set | Used for the `uv` package cache when `ROCM_CLI_UV_CACHE_DIR` is not set. A blank value is ignored. |
| `UV_PYTHON_INSTALL_DIR` | `<data folder>/python` | Where `uv` puts the interpreters ROCm CLI installs. A value that is not blank is kept as it is; otherwise ROCm CLI sets the managed folder. |

## ROCm runtimes and updates

See [ROCm installation](commands.md#rocm-installation) and
[Runtime management](commands.md#runtime-management).

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_THEROCK_FAMILY` | not set | The GPU architecture or family that `rocm install sdk` installs for. `--family` wins over it. After both, ROCm CLI uses the family of the active managed runtime, then the one it detects on this machine. A value it does not recognize is ignored. A target that has no ROCm build, such as `gfx90c`, is refused with an error. |
| `ROCM_CLI_DISABLE_STARTUP_UPDATE_CHECK` | off | With any value, ROCm CLI does not check for a newer ROCm package for the active runtime when it starts, and the dashboard skips its own update check. Without it the startup check runs at most every 12 hours. Each request it makes to a package index waits at most 2 seconds, and it makes several in a row; with a ROCm 10 or newer runtime and a `uv` installed it also runs `uv pip compile`, which is given 8 seconds in all. It downloads no `uv` or Python, not even through an installed `uv`, so with a ROCm 10 or newer runtime and no `uv` installed it does not check that runtime (`rocm update` does). It never prints anything, so `--json` output stays parseable with the check on. |
| `ROCM_CLI_DISABLE_TORCH_ALIGNMENT` | off | With any value, ROCm CLI does not choose or replace the torch build in a runtime. When `rocm install sdk` runs over an environment that already holds a torch it can read, `torch`, `torchvision` and `torchaudio` are left out of the install, and `triton` stays with them. An environment with no readable torch still gets the full stack. The step that aligns torch after the install is skipped, and a torch that differs from the one vLLM pins is not treated as damage for `rocm engines install vllm` to repair. This does not stop `rocm engines install vllm` from installing the torch build that vLLM pins when it installs or reinstalls vLLM. The runtime is still checked and problems are still reported. |
| `ROCM_PATH` | not set | Names an existing ROCm install. When `rocm examine` looks for ROCm installs that ROCm CLI does not manage, the one named here ranks first. |

## Inference engines

See [Inference engines](commands.md#inference-engines) and [vLLM adapter](engines/vllm.md).

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_VLLM_COMMAND`, `VLLM_COMMAND` | not set | Path of a `vllm` executable, or a name found on `PATH`, to use as the vLLM runtime. It is checked first, before `ROCM_CLI_VLLM_PYTHON`, a managed runtime or `vllm` on `PATH`. A path that is not a file, or a name not on `PATH`, is an error. `ROCM_CLI_VLLM_COMMAND` wins over `VLLM_COMMAND`. Linux and WSL2 only. |
| `ROCM_CLI_VLLM_PYTHON`, `VLLM_PYTHON` | not set | Path of a Python interpreter whose environment has vLLM installed. It is used only when it names an existing file, and the `vllm` command must sit beside it. It is checked after `ROCM_CLI_VLLM_COMMAND` and before the managed runtimes. `ROCM_CLI_VLLM_PYTHON` wins over `VLLM_PYTHON`. Linux and WSL2 only. |
| `ROCM_CLI_VLLM_ENFORCE_EAGER` | on | vLLM is launched with `--enforce-eager`, which turns off CUDA graphs, because graph replay hangs gfx94x GPUs during decode. Set it to `0`, `false`, `no` or `off` to turn CUDA graphs back on. |
| `ROCM_CLI_VLLM_READY_TIMEOUT_SECS` | `300` | How long `rocm serve` waits for vLLM to become ready before it ends the process tree. A number of seconds. |
| `ROCM_CLI_AIM_READY_TIMEOUT_SECS` | `300` | The same wait for an AIM container. A number of seconds. |
| `ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT` | off | With any value, `rocm engines install lemonade` does not align Lemonade's llama.cpp ROCm backend with the active ROCm SDK, and Lemonade keeps the backend it pins. See [Lemonade backend alignment](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md#lemonade-backend-alignment-on-engine-install). |
| `ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK` | off | With any value, a host whose glibc or OpenSSL is too old for Lemonade gets a warning and Lemonade goes ahead, instead of being refused. Linux only. The check reads the `ldconfig` cache, so this is for hosts that provide the libraries another way. |
| `ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN` | off | With any value, `rocm engines install lemonade` and `rocm serve` do not test-run the installed llama.cpp backend (`llama-server --version` and `--list-devices`) before trusting it. Without it, a backend that will not start, or that starts and lists no GPU device, is refused there instead of failing minutes later at a readiness wait. See [Lemonade backend test run](https://github.com/ROCm/rocm-cli/blob/main/docs/engine-plugins.md#lemonade-backend-test-run). |

## Serving, GPUs and downloads

See [Model serving](commands.md#model-serving).

| Variable | Default | What it does |
|---|---|---|
| `ROCM_SERVE_API_KEY` | not set | The endpoint API key for `rocm serve`, used when `--api-key` is not given. `--api-key` wins. A blank value is ignored. Set it instead of passing `--api-key` so the key stays out of your shell history and the process table. The key, from either source, is enforced only on a public bind or when `--require-api-key` is also passed. On the default loopback bind it is ignored and the endpoint stays open, so pass `--require-api-key` when something republishes the local port. |
| `ROCM_CLI_SERVE_PORT_RANGE` | not set | The window `rocm serve` scans for a free port when you leave out `--port`, as `FIRST-LAST` (for example `12000-12019`), both ports included. Without it the window is `11435`-`11535`. Use it where several runs share one machine's network, so each stays on its own ports, and keep the window as small as the run needs: `rocm serve` tries each port in it in turn, skipping ports already in use, until one is free; any other bind error stops the scan. An empty value counts as not set. A value that is not two plain port numbers in that form, with no `+` and no spaces around the dash and the first not above the last, makes an automatic `rocm serve` fail instead of using the default window. An explicit `--port` ignores it. |
| `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` | not set | ROCm's own GPU masks. `rocm serve` finds the usable GPUs by applying `ROCR_VISIBLE_DEVICES` first, which hides physical GPUs and numbers the rest from 0, and then `HIP_VISIBLE_DEVICES`, which selects within that renumbered set. It checks `--gpu` against the result, so with four GPUs, `ROCR_VISIBLE_DEVICES=2,3` and `HIP_VISIBLE_DEVICES=1`, `--gpu 1` names physical GPU 3. It exports the selected GPU to the engine through `HIP_VISIBLE_DEVICES`, and warns when `ROCR_VISIBLE_DEVICES` is set because the two numberings can differ. On native Windows only `HIP_VISIBLE_DEVICES` is a mask. |
| `CUDA_VISIBLE_DEVICES` | not set | When this or either variable above is set, `rocm diagnose --model` says that the GPU memory it compared with may be for a different card on a host whose GPUs differ in memory. |
| `HF_TOKEN` | not set | A Hugging Face token. A gated AIM image needs it forwarded with `rocm serve --engine aim --engine-env HF_TOKEN`; without it `rocm serve` refuses before pulling the image. `rocmd sandbox-run` also reads it; see the last row of this table. |
| `HF_ENDPOINT` | `https://huggingface.co` | The Hugging Face base URL, for example a mirror. `rocm diagnose --model` and the context-window sizing that `rocm serve` does for Lemonade use it to read a GGUF file's header. A trailing `/` is dropped and a blank value is ignored. |
| `HF_HOME` | `~/.cache/huggingface` | Where `rocm storage report` and `rocm uninstall` look for the shared Hugging Face model cache. With it set, both use `$HF_HOME/hub`. When it is not set, both use `~/.cache/huggingface/hub`, except that `rocm uninstall` uses `HUGGINGFACE_HUB_CACHE` first if that is set, which `rocm storage report` does not read. |
| `ROCM_CLI_HUGGINGFACE_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | not set | Read only by `rocmd sandbox-run --allow-huggingface-download`, which uses the first of `ROCM_CLI_HUGGINGFACE_TOKEN`, `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` that is not blank, for authenticated Hugging Face downloads. The token is sent only to HTTPS Hugging Face URLs. |

## Chat and dashboard

See [Chat](commands.md#chat-preview) and [Interactive interfaces](getting-started.md#interactive-interfaces).

`rocm chat` has two forms. In a terminal, without `--prompt`, it opens the
interactive dashboard chat, which chooses its own provider and ignores `--provider`
and `--model`. With `--prompt`, a piped prompt or no terminal, it sends one
request, which this page calls one-shot chat. The entries below say which form
reads each variable.

| Variable | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | not set | The API key for `rocm chat --provider openai` or `anthropic` in one-shot chat. A value that is not blank wins over a key saved with `rocm config set-provider-key`. With neither, the command stops and says to save a key. The dashboard chat reads them too, with differences: its Anthropic provider also falls back to a saved key, but its OpenAI-compatible provider reads only the environment (`ROCMDASH_CHAT_API_KEY`, then `OPENAI_API_KEY`) and never a saved key. When a key is missing, it shows an error in the chat instead of stopping the command. |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` | `https://api.openai.com/v1/chat/completions`, `https://api.anthropic.com/v1/messages` | The endpoint one-shot chat sends requests to for that provider. A trailing `/` is dropped and a blank value is ignored. The dashboard chat reads `OPENAI_BASE_URL` only for the endpoint it detects when it starts; after an explicit `/provider openai` switch it uses OpenAI's own address. These are `rocm chat`'s own provider settings, not a way to publish an endpoint: to point another application at a model `rocm serve` is running, set the variable of that name in that application's environment, and see [Connect an external client](connect-external-clients.md) for which URL it takes. |
| `ROCM_CLI_OPENAI_MODEL`, `ROCM_CLI_ANTHROPIC_MODEL` | not set | The model one-shot chat uses for that provider when `--model` is not given. `--model` wins. With neither, the command stops and asks for a model. The dashboard chat does not read these variables. |
| `ROCM_DASH_CHAT_TIMEOUT_SECS` | `120` | How long one dashboard chat message waits for the whole reply, including tool calls. A whole number of seconds from 1 to 3600. |

## Remote machines and reports

See [Remote machines](commands.md#remote-machines-preview) and
[Diagnose and fix](commands.md#diagnose-and-fix).

| Variable | Default | What it does |
|---|---|---|
| `ROCM_REMOTE_SSH_CONFIG` | not set | A different `ssh` configuration file for `rocm remote`, passed to `ssh` as `-F`. A blank value is ignored. |
| `ROCM_NO_BROWSER` | not set | With any value that is not blank, `rocm diagnose --report --send` does not try to open a mail client. It prints the address and the link instead. |
| `ROCM_CLI_DEBUG_COMMAND_CAPTURE` | off | With an affirmative value, the host probes that capture a command's output print a line to stderr when the command fails, times out or cannot start, or when its output may be incomplete. See [Host probing](https://github.com/ROCm/rocm-cli/blob/main/docs/host-probing.md). |

## Proxies

The commands that download files follow the standard proxy variables, each also
in lower case, and the lower-case name wins when both are set. That covers,
among others, the managed `uv`, the SDK tarball catalog and archives, ComfyUI
and Lemonade installs, the AIM image metadata hint and the `rocmd` artifact
prefetch. Some requests still connect directly: downloads of GGUF model metadata
from the Hugging Face hub, the provider requests of `rocm chat`, the
`rocm bench load` model probe and the `rocmd` Anthropic bridge. (The dashboard
chat's own clients read the proxy variables themselves.) The `pip` and `uv`
steps of an install read the same variables themselves, and `rocmd` reads the
environment it was started with. The last two rows, `SSL_CERT_FILE` and
`UV_SYSTEM_CERTS`, are not proxy routing: they say which certificates to trust
on a network that re-signs HTTPS traffic.

| Variable | Default | What it does |
|---|---|---|
| `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` | not set | The proxy for `https://` URLs, for `http://` URLs, and for either when the specific one is not set. A blank value counts as unset. Only an `http://` proxy address works: an `https://` address is reported once on stderr and the request goes direct, and a `socks5://` address makes the request fail. |
| `NO_PROXY` | not set | Comma-separated hosts that skip the proxy: `example.com` and `.example.com` cover the host and its subdomains, `*` covers everything, and `host:port` limits an entry to one port (a URL without a port is on 80 or 443). A CIDR range is not interpreted. |
| `SSL_CERT_FILE` | not set | A PEM file of trusted root certificates, for networks that re-sign HTTPS traffic. Read by ROCm CLI's downloads and by `uv`. See "Behind a corporate proxy" in [ROCm installation](commands.md#rocm-installation) for what the file must hold. |
| `UV_SYSTEM_CERTS` | not set | Set to `true` to make `uv` trust the operating system's certificate store. Read by `uv` only. See "Behind a corporate proxy" in [ROCm installation](commands.md#rocm-installation) for the `uv` versions that read it. |

For example:

```bash
export HTTPS_PROXY=http://proxy.example.com:3128
export NO_PROXY=localhost,.example.com
rocm install sdk
```

Requests to `localhost` and other loopback addresses never use the proxy. A
proxy URL may carry credentials (`http://user:password@host:port`), which are
sent for `https://` downloads; a plain `http://` download through an
authenticated proxy is sent without them. The proxy is chosen from the URL a
request starts at, so a redirect to another host keeps it.

## Installer variables

These are read by `install.sh` and `install.ps1`, not by `rocm`. See
[Installing ROCm CLI](install/installation.md) for what the installers do,
including the `PATH` change and the fish completions.

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_CHANNEL` | `release` | The release channel, `nightly`, or `pr-<number>`. Read by `install.ps1` only; `install.sh` takes the channel as its first argument. |
| `ROCM_CLI_INSTALL_DIR` | `~/.local/bin` (`%USERPROFILE%\.local\bin` on Windows) | Where the `rocm` and `rocmd` binaries are installed. |
| `ROCM_CLI_UPDATE_SHELL_PATH` | `1` | An installer switch. Off skips the `PATH` change: `install.sh` changes no shell profile, fish's `config.fish` and the fish completions included, and `install.ps1` skips the user `PATH` change. |
| `ROCM_CLI_UPDATE_USER_PATH` | `1` | An installer switch, read by `install.ps1` only: off skips the user `PATH` change. |
| `ROCM_CLI_SHELL_NAME` | the name of the shell in `SHELL`, or `sh` when it is not set | Read by `install.sh`: the shell whose profile receives the `PATH` change, for a run where `SHELL` does not name your shell, such as a container. A blank value counts as unset. |
| `ROCM_CLI_SHELL_PROFILE` | the profile of that shell: `~/.bashrc` for bash, `~/.zshrc` for zsh, `~/.kshrc` for ksh, fish's `config.fish`, and `~/.profile` for any other | Read by `install.sh`: the profile file that receives the `PATH` change. A blank value counts as unset. It replaces only the login shell's profile; fish's configuration is still updated when fish is installed. |
| `ROCM_CLI_GITHUB_REPO` | `ROCm/rocm-cli` | The GitHub repository the installer reads releases from, for example a fork. |
| `XDG_CONFIG_HOME` | `~/.config` | Read by `install.sh`: when it is an absolute path, fish's configuration folder is `$XDG_CONFIG_HOME/fish`, otherwise `~/.config/fish`. |
| `GH_TOKEN` | not set | Not read by the installers themselves. A `pr-<number>` channel downloads a CI artifact through the GitHub CLI, which uses `GH_TOKEN` when it is set. The GitHub CLI can instead be signed in with `gh auth login`. |
| `NO_COLOR` | not set | With a non-empty value, the installers print no color. |

## Advanced operator overrides

These exist for private mirrors, fixture servers and operators who manage trust
roots themselves. A stray value can redirect a real install to an untrusted host,
so the ROCm download source overrides need a second, deliberate opt-in. Read
[Release trust](https://github.com/ROCm/rocm-cli/blob/main/docs/release-trust.md)
before setting any of them.

### Download sources

`ROCM_CLI_THEROCK_ALLOW_BASE_OVERRIDE` must be set to a value that is not blank
for any of the next eight variables to take effect. Without it they are ignored.
A blank value for one of the eight means its default applies.

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_THEROCK_ALLOW_BASE_OVERRIDE` | not set | Turns on the eight source overrides below. |
| `ROCM_CLI_THEROCK_RELEASE_PIP_BASE` | `https://repo.amd.com/rocm/whl-multi-arch` | Wheel index for the earlier release stream, used for ROCm 7 releases. |
| `ROCM_CLI_THEROCK_RELEASE_TARBALL_BASE` | `https://repo.amd.com/rocm/tarball/` | Tarball catalog for the earlier release stream. |
| `ROCM_CLI_THEROCK_NIGHTLY_PIP_BASE` | `https://rocm.nightlies.amd.com/whl-multi-arch` | Wheel index for the earlier nightly stream. |
| `ROCM_CLI_THEROCK_NIGHTLY_TARBALL_BASE` | `https://rocm.nightlies.amd.com/tarball/` | Tarball catalog for the earlier nightly stream. |
| `ROCM_CLI_THEROCK_NEXT_PIP_BASE` | `https://stable.repo.amd.com/rocm/whl-next` | Wheel index for ROCm 10 and newer releases. |
| `ROCM_CLI_THEROCK_NEXT_TARBALL_BASE` | `https://stable.repo.amd.com/rocm/core/tarball/` | Tarball catalog for ROCm 10 and newer releases. |
| `ROCM_CLI_THEROCK_NEXT_NIGHTLY_PIP_BASE` | `https://nightly.repo.amd.com/rocm/whl-next` | Wheel index for ROCm 10 and newer nightly builds. |
| `ROCM_CLI_THEROCK_NEXT_NIGHTLY_TARBALL_BASE` | `https://nightly.repo.amd.com/rocm/core/tarball/` | Tarball catalog for ROCm 10 and newer nightly builds. |
| `ROCM_CLI_VLLM_ROCM_INDEX_URL` | the built-in index for the runtime's ROCm version | Wheel index for `rocm engines install vllm`. It must have the form `https://wheels.vllm.ai/rocm/<version>/<abi>`, because the build is pinned from the URL. Any other form is rejected with an error. |
| `ROCM_CLI_DOWNLOAD_BASE` | the release assets of `ROCM_CLI_GITHUB_REPO` on GitHub | Read by the installers: the base URL they download the bundle, its checksum and its signature from. It cannot be combined with a `pr-<number>` channel. |
| `ROCM_CLI_ARCHIVE` | not set | Read by `install.sh`: install from this local archive instead of downloading one. It cannot be combined with `ROCM_CLI_DOWNLOAD_ONLY` or a `pr-<number>` channel. |
| `ROCM_CLI_ARCHIVE_EXTENSION` | `zip` | Read by `install.ps1`: the file extension of the release bundle to download. A `pr-<number>` channel always downloads a `.zip`, whatever this says. |
| `ROCM_CLI_DOWNLOAD_ONLY` | off | An installer switch, read by `install.sh`: when on, the installer verifies the bundle and saves it, with its checksum and signature files, to `ROCM_CLI_DOWNLOAD_DIR` instead of installing it. `rocm remote` uses this. It cannot be combined with `ROCM_CLI_ARCHIVE` or a `pr-<number>` channel. |
| `ROCM_CLI_DOWNLOAD_DIR` | the current folder | Read by `install.sh` in download-only mode: where the bundle is saved. |
| `ROCM_CLI_TARGET_OS`, `ROCM_CLI_TARGET_ARCH` | what `uname -s` and `uname -m` report | Read by `install.sh`: the platform to fetch a bundle for, so a download-only run can fetch for another machine. |

### Signatures and trust roots

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_REQUIRE_SIGNATURE` | off | An installer switch, read by both installers: when on, the install fails unless the bundle's signature verifies. While a release key is pinned in the installer, release installs verify the signature whether or not this is set. A `pr-<number>` build is unsigned, so a signature cannot be required for it. |
| `ROCM_CLI_SIGNING_PUBLIC_KEY_PATH`, `ROCM_CLI_SIGNING_PUBLIC_KEY_PEM` | the release key pinned in the installer | Read by the installers: a public key, as a file or as inline PEM text, that replaces the pinned release keys instead of adding to them. |
| `ROCM_CLI_REQUIRE_METADATA_SIGNATURE` | off | With an affirmative value, `rocm` requires a verified signature on the ROCm package metadata it downloads. It needs a key from the next two variables. |
| `ROCM_CLI_METADATA_PUBLIC_KEY_PATH`, `ROCM_CLI_METADATA_PUBLIC_KEY_PEM` | not set | The key, as a file or inline PEM text, used to verify that metadata. Setting either turns verification on. The path wins when both are set. The file must exist. |
| `ROCM_CLI_MODEL_RECIPE_INDEX_PATH` | the model catalog built into `rocm` | Path of a signed model recipe index that replaces the built-in catalog. It needs `ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH`; without it loading the index is an error. |
| `ROCM_CLI_MODEL_RECIPE_INDEX_PUBLIC_KEY_PATH` | not set | The public key that verifies the signed model recipe index. |
| `ROCM_CLI_MODEL_RECIPE_INDEX_SIGNATURE_PATH` | the index path with `.sig` added | The detached signature of the model recipe index. |
| `ROCM_CLI_REQUIRE_MODEL_RECIPE_SIGNATURE` | off | With an affirmative value, using the built-in catalog is an error: a signed index must be configured with `ROCM_CLI_MODEL_RECIPE_INDEX_PATH`. |

### Driver installs

| Variable | Default | What it does |
|---|---|---|
| `ROCM_CLI_AMDGPU_DRIVER_VERSION` | `latest` | The amdgpu driver release that the bare-metal Linux plan of `rocm install driver` uses. An empty value counts as unset, but a value of only spaces does not and makes the plan unsupported. Only letters, digits and `.`, `_` and `-` are accepted; any other value makes the plan unsupported. |
| `ROCM_CLI_AMDGPU_VERSION`, `ROCM_CLI_AMDGPU_PACKAGE_RELEASE` | not set | No longer read. While either is set to a value that is not empty, the driver plan is refused, so an old pin is not silently replaced by `latest`. Unset them and use `ROCM_CLI_AMDGPU_DRIVER_VERSION`. |
| `ROCM_CLI_ROCDXG_VERSION` | `1.2.2` | The ROCDXG release that the WSL2 plan of `rocm install driver` installs. An empty value counts as unset. The value must start with a letter or digit and may otherwise hold only letters, digits and `.`, `+`, `-` and `~`; any other value refuses the plan. |
| `ROCM_CLI_ROCDXG_SHA256` | the digest pinned for that release | The SHA-256 digest, as 64 hexadecimal characters, that the downloaded ROCDXG package must match. It wins over the pinned digest and lets you install a release newer than the pinned list. A blank value is ignored, and capital letters are accepted. A value in any other form refuses the plan. |
| `ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED` | off | With an affirmative value, a ROCDXG release with no known digest is installed without verifying it. The package is installed as root, so use this only when you accept that. |

## Set by ROCm CLI

`rocm engines shell` starts a shell in an engine's environment and sets these
variables for it. You do not set them, but you can read them there:

| Variable | Value |
|---|---|
| `VIRTUAL_ENV` | The engine environment's folder. |
| `ROCM_CLI_ENGINE` | The engine name. |
| `ROCM_CLI_ENV_ID` | The engine environment's ID. |
| `ROCM_CLI_RUNTIME_ID` | The ROCm runtime's ID. |

The shell also gets `ROCM_CLI_PYTHON` set to the environment's Python interpreter,
`ROCM_CLI_CONFIG_DIR`, `ROCM_CLI_DATA_DIR` and `ROCM_CLI_CACHE_DIR` set to the
folders in use, and the environment's `bin` folder first on `PATH`.

When the shell is zsh, ROCm CLI also points `ZDOTDIR` at a small folder of its own so
that the prompt is marked, and sets `ROCM_CLI_ORIG_ZDOTDIR` to the `ZDOTDIR` you had,
when that was not blank. The generated startup files read your own `.zshenv` and
`.zshrc` from there, or from your home folder when it is blank or not set.

On Linux and WSL2 the shell also gets `VIRTUAL_ENV_PROMPT` set to `(rocm:<engine>) `, for
prompt tools that read it. For a shell other than bash or zsh, or when the zsh or
bash prompt files cannot be written, `PS1` is set to `(rocm:<engine>) $ ` instead.
