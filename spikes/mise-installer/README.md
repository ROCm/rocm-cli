<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Trial: mise as the installer under rocm-cli

This branch tests whether [mise](https://mise.jdx.dev/) could download, verify and
install what rocm-cli needs: release binaries, Python stacks and containers. It is
evidence for a decision. Nothing here is meant to be merged or used.

It builds on the locks in [`runtimes/`](../../runtimes/), which it does not change.

## How it works

- `run.py` downloads one pinned mise, checks its SHA-256 and gives it private
  directories. It also removes the user's `MISE_*` and `UV_*` settings, which mise
  and uv would otherwise obey. Together these keep it apart from the user's own mise.
- `catalog/` holds one `mise.toml` and `mise.lock` per thing to install.
- `plugins/` is a small mise plugin for Python stacks. mise downloads a
  `pylock.toml` file and checks it against `mise.lock`. The plugin keeps the
  packages for one GPU, and uv installs them, checking each against its hash.
  The `rocm` package has no wheel, so uv builds it. Its build tool is pinned to the
  version and hashes in the same lock.

A plugin can also carry its lock files itself (`plugins/demo-bundled/`). Nothing is
then downloaded but the packages, so a reinstall works offline, which it does not
when mise has to fetch the lock file. `mise.lock` then holds only the version, and
the plugin checks the lock file's hash. The hash sits beside the file, so this
catches damage, not someone who can change the plugin: whoever ships it has to sign it.

The caller names the GPU in `ROCM_GFX_TARGET`. When the lock has packages per GPU,
the plugin refuses one that is not covered. mise itself does not know the GPU, so the
plugin records it, and `mise install` reinstalls the stack when it has changed.
`mise exec` does not check. A switch that fails, without a network for example, leaves
no working stack behind, because the old one is removed first.

## Run it

It needs Python 3.12 and an empty directory to work in.

```sh
python3 spikes/mise-installer/run.py --suite core --root /path/to/empty
ROCM_GFX_TARGET=gfx1151 python3 spikes/mise-installer/run.py --suite gpu --root /path/to/empty2
ROCM_GFX_TARGET=gfx1151 python3 spikes/mise-installer/run.py --suite container --root /path/to/empty3
python3 spikes/mise-installer/run.py --suite distros --root /path/to/empty4
```

| Suite | Checks | Needs |
|---|---|---|
| `core` | install, refusal of an unknown GPU, tampering, update, rollback, removal, isolation, offline reinstall, disk space of a second copy | Linux or Windows |
| `gpu` | the locked ROCm stack runs PyTorch on the GPU, a second copy shares its files, a changed GPU is noticed, the build tool is checked | Linux or Windows, an AMD GPU, several GB |
| `wsl2` | the same as `gpu`, and whether a missing library name is what hides the GPU | WSL2, an AMD GPU, several GB |
| `container` | a ROCm image pinned by digest sees the GPU | Linux, podman, an AMD GPU |
| `distros` | the core checks in clean Debian, Ubuntu, Fedora and AlmaLinux images | Linux, podman |

The lock files are read from GitHub at a fixed commit. `--local-locks` serves the
locks from this checkout instead.

PyTorch on Linux and in WSL2 needs `libgomp.so.1` from the host. A new Ubuntu does not
have it until `libgomp1` is installed, and `import torch` fails without it.

Lemonade needs `libdrm_amdgpu` and OpenSSL 3 from the host, and on Linux a recent C
and C++ library (glibc 2.38). The bare images in `distros` lack some or all of these,
so there it is installed but does not start. The report lists what each one lacks and
does not count it as a failure of the installer.
