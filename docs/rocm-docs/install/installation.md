<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Installing ROCm CLI

ROCm CLI ships as prebuilt binaries (`rocm` and `rocmd`). Platform support:

```{include} ../../../README.md
:start-after: "<!-- platform-support-table-start -->"
:end-before: "<!-- platform-support-table-end -->"
```

For WSL2 setup and diagnosis, see [ROCm CLI on WSL2](wsl.md).

<!-- The paragraph below is a retargeted copy of the README paragraph after the
     platform table. The include after it is anchored on the end of that
     paragraph's last sentence; edit it and the README together. -->
Which engines run on which platform is in the
[compatibility matrix](../compatibility.md). What the live dashboard shows on
Windows, which is less than on Linux and WSL2, is in
[Interactive interfaces](../getting-started.md#interactive-interfaces).

```{include} ../../../README.md
:start-after: "is in [Interactive interfaces](#interactive-interfaces)."
:end-before: "## Manifesto"
```

```{include} ../../../README.md
:start-after: "## Installation"
:end-before: "- `rocm`: the CLI and interactive interfaces"
```

<!-- The list below is a deliberate copy of the README list of the two binaries
     that `cargo build --release` produces, with the MCP tools link retargeted
     to this site. The includes around it are anchored on its first line and on
     the end of its last line; edit it and the README together. -->
- `rocm`: the CLI and interactive interfaces
- `rocmd`: the background daemon: it runs the watchers and the managed-service
  supervisor, and serves the [MCP tools](../agent-interfaces.md#connect-an-mcp-client) (the dashboard's telemetry daemon runs
  inside `rocm dash` itself, not in `rocmd`)

```{include} ../../../README.md
:start-after: "inside `rocm dash` itself, not in `rocmd`)"
:end-before: "See [CONTRIBUTING.md]"
```

See [Contributing](../about/contributing.md) for the full development setup, test
commands, and commit-signing requirements.

## Behind a proxy

Downloads follow the standard proxy variables. [Proxies](../environment-variables.md#proxies)
says what they cover, which proxy addresses work and what `NO_PROXY` accepts. For
a network that re-signs HTTPS traffic with its own root certificate, see
"Behind a corporate proxy" in [ROCm installation](../commands.md#rocm-installation).

## Uninstall ROCm CLI

To remove ROCm CLI and what it manages:

```bash
rocm uninstall
```

Pass `--dry-run` first to preview what it removes. For the full flag list, see
[Logs and cleanup](../commands.md#logs-and-cleanup).
