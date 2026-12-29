<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Command reference

This page describes each `rocm` command, its options, and what it does. For a
short list of the commands and what each is for, see
[Getting started](getting-started.md).

```{include} ../../README.md
:start-after: "## Commands"
:end-before: "`install driver` previews or installs Linux AMD driver support."
```

<!-- The paragraph below is a deliberate copy of the README "Driver
     installation" opener, with the WSL link retargeted to this site. The
     includes around it are anchored on its first sentence and on the end of its
     last line; edit it and the README together. -->
`install driver` previews or installs Linux AMD driver support. On bare metal,
it prints a non-mutating plan and changes nothing unless you pass `--dkms`,
which plans the DKMS install; add `--yes` to apply it. On WSL2 there is no
DKMS flow: the command plans the ROCDXG install instead, and `--yes` applies it
without `--dkms` (see [Install ROCDXG in WSL](install/wsl.md#install-rocdxg-in-wsl)).

```{include} ../../README.md
:start-after: "install-rocdxg-in-wsl))."
:end-before: "and a chat tab backed by any configured provider."
```

and a chat tab backed by any configured provider. See
[Interactive interfaces](getting-started.md#interactive-interfaces) for the
tab breakdown.

```{include} ../../README.md
:start-after: "for the tab breakdown."
:end-before: "A request in plain words, such as"
```

<!-- The paragraph below is a deliberate copy of the README paragraph that
     follows the `rocm chat` synopsis, with the link retargeted to this site.
     The includes around it are anchored on its first words and on the end of
     its last line; edit it and the README together. -->
A request in plain words, such as `rocm "what is the comfyui status"`, is [answered or planned](agent-interfaces.md#plain-language-requests) without starting a chat.

```{include} ../../README.md
:start-after: "without starting a chat."
:end-before: "Show or change ROCm CLI's saved settings"
```

<!-- The paragraph below is a deliberate copy of the opening paragraph of the
     README "Configuration" section, with its two links retargeted to this
     site. The includes around it are anchored on its first words and on the end
     of its last line; edit it and the README together. -->
Show or change ROCm CLI's saved settings: the default engine and runtime,
which runtime each engine prefers, [the local GPU telemetry mode](agent-interfaces.md#telemetry), and the
provider used for ambiguous natural-language plans, and which cloud assistant
providers are enabled for `rocm chat --prompt` and planning (including storing
their API keys). The settings you
change with environment variables instead are listed, with their defaults, in
[Environment variables](environment-variables.md).

```{include} ../../README.md
:start-after: "environment-variables.md)."
:end-before: "## Contributing"
```

## Command pages

Some commands have a page of their own:

- [ComfyUI](commands/comfyui.md)
