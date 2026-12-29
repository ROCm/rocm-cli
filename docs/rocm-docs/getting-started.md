<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Getting started with ROCm CLI

## Quickstart

<!-- The introduction with its prerequisites, step 1, the paragraph in step 2
     about a GPU that ROCm does not support, and the closing paragraph are
     deliberate copies of the README text, with the cross-references retargeted
     to this site. The two includes between them use the end of README step 1,
     the start of that step 2 paragraph, its closing link and the start of the
     closing paragraph as anchors; edit both together. -->
This quickstart takes you from installing ROCm CLI to getting a chat reply from
a model served on your GPU.

Before you start, you need:

- **A supported AMD GPU with its driver in place.** `rocm examine` (step 2)
  tells you whether ROCm CLI can see the GPU, and its ROCm support line says
  whether ROCm supports it. AMD publishes the hardware and operating systems it
  supports in its
  [ROCm system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html).
  - Linux: Ubuntu 24.04 or newer (see
    [Installing ROCm CLI](install/installation.md) for other distributions),
    with the `amdgpu` kernel driver loaded. `rocm install driver --dkms` prints
    a plan for installing it and changes nothing until you add `--yes`.
    Applying the plan needs `sudo`.
  - WSL2: Windows 11 with the AMD Adrenalin driver that supports WSL, Ubuntu
    24.04 or newer inside WSL, and ROCDXG installed in WSL. `rocm install driver`
    plans the ROCDXG install and applies it with `--yes`, which needs `sudo`.
    See [ROCm CLI on WSL2](install/wsl.md).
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
  1.4 GB; see [Inference engines](commands.md#inference-engines)). `rocm serve` then
  fetches the model, a few GB for the models in this quickstart. The compiler
  toolchain (`--devel`) is not needed here and roughly doubles the SDK
  download.

Follow these steps:

1. Install ROCm CLI with the command for your platform in
   [Installing ROCm CLI](install/installation.md). Then, if `rocm` is not found, open a new terminal and
   confirm that `rocm version` prints the CLI version.

```{include} ../../README.md
:start-after: "`rocm version` prints the CLI version."
:end-before: "If the GPU is detected but the ROCm support line says it is not supported"
```

   If the GPU is detected but the ROCm support line says it is not supported
   by ROCm, step 3 stops with a message that no ROCm SDK build exists for it.
   See "GPUs with no ROCm build" under
   [ROCm installation](commands.md#rocm-installation).

```{include} ../../README.md
:start-after: "README.md#gpus-with-no-rocm-build)."
:end-before: "For other models and engine options, see"
```

For other models and engine options, see
[Configure ROCm and serve a model](#configure-rocm-and-serve-a-model) and
[Model serving](commands.md#model-serving).

The following recording shows the CLI inspecting the environment and chatting
with a locally served model:

![ROCm CLI demo](https://raw.githubusercontent.com/ROCm/rocm-cli/media/cli.gif)

## First run

```{include} ../../README.md
:start-after: "## First run"
:end-before: "## Interactive interfaces"
```

## Interactive interfaces

```{include} ../../README.md
:start-after: "## Interactive interfaces"
:end-before: "## Configure ROCm and serve a model"
```

The following recording shows the full-screen Console exploring simulated GPU
telemetry, model serving, and offline chat:

![ROCm Console demo](https://raw.githubusercontent.com/ROCm/rocm-cli/media/console.gif)

## Configure ROCm and serve a model

```{include} ../../README.md
:start-after: "## Configure ROCm and serve a model"
:end-before: "Running `rocm install sdk` when a"
```

<!-- The prose below is a deliberate copy of the README sentence, with the
     cross-reference retargeted to this site. The end of the sentence is then
     reused as the `:start-after:` anchor for the next include, which also
     matches the original sentence in README.md; edit both together. -->
Running `rocm install sdk` when a managed runtime is already the active default
asks first, because the new install takes over as the active default; see
[ROCm installation](commands.md#rocm-installation) for that gate, the flags
that approve it without a prompt, and the ROCm 10 and newer requirements.

```{include} ../../README.md
:start-after: "newer requirements."
:end-before: "You can also serve any compatible Hugging Face model directly"
```

You can also serve any compatible Hugging Face model directly. See
[Model serving](commands.md#model-serving) for the GGUF versus safetensors rule,
because which form works depends on the engine your GPU selects.

```{include} ../../README.md
:start-after: "form works depends on the engine your GPU selects."
:end-before: "## Commands"
```
