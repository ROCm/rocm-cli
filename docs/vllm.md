<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# vLLM adapter

`rocm-engine-vllm` is a first-party adapter for vLLM. It is intended for Linux
and WSL ROCm GPU serving.

`rocm engines install vllm` installs vLLM into a ROCm CLI-managed runtime.
`rocm serve --engine vllm` never installs it, and the adapter does not run CPU
mode. To serve with a vLLM that you installed or built yourself, make the
`vllm` command visible to ROCm CLI: put it on `PATH`, or set
`ROCM_CLI_VLLM_COMMAND` or `ROCM_CLI_VLLM_PYTHON`.

Native Windows vLLM serving is skipped in this adapter. On native Windows,
`rocm serve --engine vllm`, `rocm engines install vllm` and
`rocm engines shell vllm` refuse up front with a non-zero exit, before any
runtime check, download, or launch; `rocm engines list` shows the same decision
as `runtime: unsupported_native_windows`. Use WSL or Linux for vLLM ROCm
serving, or the Lemonade engine (`--engine lemonade`). No CPU fallback is used.

The `rocm dash` serve wizard honours the same decision rather than offering a
choice the launch would then refuse. Its model picker marks a recipe this host
cannot serve, sorts it below the servable ones, and names the reason instead of
a preferred engine; choosing one explains why rather than staging a launch. Its
Engine field still lists every engine, but a gated one shows `unavailable: …`
and Launch refuses with the same WSL-or-Linux guidance. Which recipes those are
is not read off the catalog's `preferred_engines`: the wizard asks the same
resolver `rocm serve` uses, so a recipe listing `aim` then `vllm` — which falls
past both on native Windows and lands on Lemonade — stays available.

That verdict is taken once, when the dash starts. The host's OS cannot change
under it, but a configured `default_engine` can: setting one from the dash's
own engine manager does not re-mark the list, so restart `rocm dash` after
changing it to see the result.

On Linux and WSL, an installed vLLM is also checked by importing its compiled
extensions (`vllm._C`, `vllm._rocm_C`, `vllm._C_stable_libtorch`) after `torch`,
in the runtime's own Python. A wheel built against a different torch than the
one beside it fails that import: `rocm engines list` then shows
`runtime: installed, not usable` with the failing module, and
`rocm serve --engine vllm` starts no server: the engine process exits before starting
vLLM, and `rocm logs` for the service shows the same guidance. The check is
best-effort and reports nothing when it cannot run (a vLLM found through
`ROCM_CLI_VLLM_COMMAND` or on `PATH`, where no Python interpreter is known, a
`torch` that does not import, a probe that fails for another reason
or exceeds one minute); an extension absent from the wheel is not a failure.

If you install vLLM into a ROCm CLI-managed TheRock runtime yourself instead of
with `rocm engines install vllm`, build it from source against that runtime's
TheRock PyTorch stack. A prebuilt vLLM ROCm wheel that you install by hand can
replace the TheRock torch packages or target a different ROCm soname set; that
is not a valid no-fallback setup for ROCm CLI GPU serving.
`rocm engines install vllm` handles the torch packages itself (see "Torch
alignment on engine install").

Building from source compiles HIP sources, so it needs the ROCm compiler
toolchain. That is opt-in: install the runtime with `rocm install sdk --devel`,
or the build fails on a missing compiler. A runtime installed without `--devel`
can still *serve* an already-built vLLM.

## Torch alignment on engine install

Installing an engine into a managed TheRock runtime can change the torch in that
runtime. Two installers write torch into the same environment: the SDK install
writes TheRock's build, and the engine install then writes the build from its own
index. So `rocm engines install` settles which one stays and prints the result
as a `torch_alignment:` line.

A torch that already executes a GPU kernel against the installed SDK is kept
exactly as it is, whichever installer put it there. Otherwise the runtime is
moved to the SDK's *build* of the torch *release* that the engine pins: the
release comes from the engine, which was built against it, and the build comes
from the SDK, whose libraries it has to load. A `device_check:` line reports
what the result can actually do, and a realignment also reports what the runtime
could do before it.

Set `ROCM_CLI_DISABLE_TORCH_ALIGNMENT` to keep whatever torch is installed and
skip the replacement:

```bash
ROCM_CLI_DISABLE_TORCH_ALIGNMENT=1 rocm engines install vllm --yes
```

Any value works, including an empty one: the variable being set is the signal.
The install then reports `torch_alignment: disabled`, naming both the build it
would have installed and the one it kept. The device check still runs, so an
opt-out that leaves the runtime unable to serve says so instead of failing later
during serving.

The opt-out covers the packages the SDK installs together with torch
(torchvision, torchaudio and triton) as well. vLLM pins an exact build of each.
The install check spares them when it settled on a torch divergence, and the
engine's built-in repair spares them whenever the opt-out is set. In both cases
they are reported as expected divergences instead of violations, and vLLM is
not reinstalled over them, because that reinstall would put the engine's own
torch back. The trade-off: under the opt-out a genuinely broken torchvision,
torchaudio or triton (including one that is not installed at all) is neither
reported as a violation nor repaired.

The opt-out also applies to `rocm install sdk` run over a runtime that already
holds torch. That command normally hands `uv` the SDK's `torch`, `torchvision`
and `torchaudio` along with `rocm`, which replaces the stack the engine or you
installed (and `triton` with it). With the variable set it asks for the ROCm
packages alone and leaves the torch stack where it is: the plan prints a
`torch_kept:` line naming the torch it found. `rocm install sdk --dry-run`
runs nothing from the install folder, so it cannot ask the environment which
torch it holds: the commands it shows install the full stack, and where the
environment may be reused its `torch_kept:` line says it cannot tell.

A runtime with no torch yet, or an environment recreated for another Python,
still gets the full stack, because there is nothing to keep. The runtime's
recorded composition (and so its runtime key and `rocm update` comparison) is
unchanged.

Use it when you are deliberately running a torch that the alignment would
replace, such as a locally built wheel, a version under test, or a stack pinned
for a reproduction. It is an escape hatch, not a supported configuration: the
resulting combination is not validated against the supported matrix, and a
runtime that cannot execute a kernel will fail at serving time.

## ROCm 10.x wheel discovery

For every ROCm SDK version outside a discovery major (today, everything but
10.x), `rocm engines install vllm` pins a fixed vLLM wheel and index URL. Any
ROCm SDK 10.x version is different: AMD
publishes vLLM, flash-attn, and amd-aiter there under a rotating dev-tag
filename (for example
`vllm-0.27.1.dev5+rocm10.0.0.gf46a9dfe2.d20260826-cp314-cp314-linux_x86_64.whl`),
so there is no fixed filename to pin in the adapter.

The wheel's own tag shows the other thing that changes on this route: ROCm
10.x's vLLM, flash-attn, and amd-aiter are published for **`cp314` only**, unlike
every earlier ROCm SDK version's `cp312` wheels. ROCm CLI provisions a matching
interpreter for a 10.x install automatically. By default, a Python already on
`PATH`, or already installed as ROCm CLI's managed Python, is rejected if it is
not `cp314`, with a message naming the required tag; with `--python-version`
(below) the tag it names is the one you chose.

Python 3.14 is the default for a ROCm 10.x SDK install, not a limit of the SDK:
the SDK and torch wheels are published for 3.10 to 3.14, and `rocm install sdk
--python-version` picks one of them for an install that does not need vLLM. The
vLLM install then refuses that runtime; re-running the install with
`--python-version 3.14` moves it back.

This route is selected by `major.minor`, so `10.0.0`, `10.1.0` and `10.2.0`
discover through *different* rows, each pinning its own vLLM minor. `10.0.0` reads
vLLM from the production index; `10.1.0` and `10.2.0` read it from a separate
staging host, where AMD stages their vLLM builds.

The `10.0.0` row takes its torch stack from the stable `whl-next` index.

The `10.1.0` row does not discover its torch stack by series anymore. It keeps
the torch, torchvision and torchaudio the SDK install already resolved, checks
them against the row's series and the SDK's ROCm line, and then realigns to
those exact builds from the index the runtime manifest recorded. When no
manifest for the SDK's interpreter recorded an index, it falls back to the
row's stable `whl-next` index.

The `10.2.0` row does not discover its torch stack. It keeps the torch,
torchvision and torchaudio the SDK install already resolved (`torch 2.14.*`,
torchvision `0.29.*`, torchaudio `2.11.*`, all `+rocm10.2.0aDATE`) and checks
them against the row's series and the SDK's ROCm line. It then realigns to those
exact builds from the index the SDK was installed from, which is the one its
runtime manifest records: a nightly SDK uses the nightly index and a release SDK
the release one. When no manifest for the SDK's interpreter recorded one, or the
registry could not be read, it uses the row's nightly index. The install output
says which index it used.

A series match would not work there: the nightly index serves 10.2 and 10.3
builds side by side, and the newest `torch 2.14.*` is a `+rocm10.3` build. The
staging host's `+rocm10.2.0rcN` torch is not used either: it requires
`rocm==10.2.0rc2` and `amd-torch-device-gfx*==...rc2` payloads that staging does
not serve.

The row has been installed and imported (`import vllm._C`) against a 10.2 SDK.
A GPU serve has been run on WSL2 only, with the runtime linked to its own
`librocdxg.so`, and never against a release SDK. The 10.2 vLLM wheel is
published for `linux_x86_64` only. The nightly channel resolves to ROCm 10.3,
which has no row, so vLLM does not install on it. The staging host does publish
10.3 vLLM builds (`.rocm103`), in the same `0.32` series as the 10.2 ones
(`.rocm102`).

One value flows the other way. A row's exact torchaudio pin, where it has one
instead of a series, is also the hardware-verified build `rocm install sdk` pins
for that ROCm line. The install reads it from this table instead of copying it,
so set an exact torchaudio only for a build confirmed on hardware.

Patch and any dev or pre-release suffix are still ignored within a row, because
AMD rotates those constantly.

The install resolves each package's current wheel, including torch, from the
row's index with `uv pip install --dry-run --reinstall`, parses the version it
reports it would install, then reinstalls pinned to that exact version.

`tensorizer` is not discovered or pinned this way. It has no ROCm-specific
build, and vLLM's own wheel metadata already declares an exact tensorizer
dependency, so it is left to vLLM's own dependency resolution instead of
risking a conflicting pin of its own.

Every resolved pin that carries a `+rocmX.Y` local version is checked against
the SDK's own major.minor before installing, so an index that happens to serve
more than one ROCm line at once cannot silently install the wrong line's wheel
onto this SDK.

For `vllm`, the series match takes the highest version in the series, which
can be a build for another ROCm line when one index serves two lines in one
series. When the build that discovery finds names another ROCm line, the
installer excludes that exact build (`vllm==<series>.*,!=<version>+<local>`)
and asks again, until it finds a build for the SDK's own line. A build found
that way whose local version names no ROCm line (a plain, `+cpu` or git-only
build) is refused rather than installed. The install output notes the builds it
skipped. Past a fixed number of exclusions it stops, and the error still names
the cross-line build. When nothing for the SDK's line is left in the series,
the error lists the builds it excluded, followed by `uv`'s own error.

For `flash-attn` and `amd-aiter`, when discovery sees a pin whose
`+rocmX.Y` local tag names another ROCm line but the same index also serves a
plain wheel for that release, the installer retries that release as
`pkg===<release>` (no local tag) from the same index and uses it if it matches.
If that retry is unavailable, the original cross-line pin is still refused.

If AMD's index has no compatible build for a package, the resolver fails and the
install fails instead of falling back to an unpinned or CPU install.

One package is checked after the install instead. vLLM's wheel pins
`tensorizer==2.10.1`, which cannot be imported under Python 3.14
(`KeyError: 'crypto_stream_salsa20_NONCEBYTES'`), and ROCm 10.1.0's vLLM is
published for Python 3.14 only. The install, and every later
`rocm engines install vllm` on a managed runtime, imports
`tensorizer.serialization` with the runtime's Python, under the environment the
server is launched with (including `PYTHONPATH`) and with color switched off.
A tensorizer that imports keeps vLLM's pin. When that import fails inside
tensorizer itself, the install upgrades tensorizer to 2.12.1 with `--no-deps`
and imports it again. A torch or shared-library failure is not tensorizer's and
is left to the device check.

When this run installed vLLM (a first install, `--reinstall`, or a repair), any
of these cases fails the install with the exception, instead of ending in a
startup crash at `rocm serve`:

- A failed upgrade
- A check that cannot run
- A tensorizer that still cannot be imported after the upgrade

On a runtime this run did not install vLLM into, the same three cases are
warnings, so an install that used to be a no-op (for example offline) stays one.
A later `rocm engines install vllm` on a runtime whose upgrade failed only
warns, and `rocm serve` on it keeps failing until an install succeeds: retrying
after a failed install is deliberately not fatal.

The check runs inside the engine install, before the CLI realigns the runtime's
torch. If torch cannot load against the SDK at that moment, the probe sees a
torch failure instead of tensorizer's, reads it as not tensorizer's and leaves
tensorizer alone; the next `rocm engines install vllm` checks again.

Because the upgraded release no longer matches vLLM's exact pin,
`uv pip check` reports it, and `dependency_check` shows it as
`expected_divergence` (not `violated`), with a note naming the tensorizer release
the runtime holds. A reinstall is not needed to keep it: the install re-checks
tensorizer and upgrades it again, provided torch can load when the check runs
(see above).

The check has two side effects:

- It imports torch and tensorizer under the environment the server is launched
  with, which can write the launch's compatibility shims. A
  `rocm engines install vllm` on an existing managed runtime is therefore not
  free of side effects.
- On the `rocm install sdk` auto-install path, a refused tensorizer upgrade can
  still print `dependency_check: satisfied` beside the refusal error, because a
  refused upgrade keeps vLLM's own pin and `uv pip check` only compares declared
  metadata. The refusal text carries the truth; that output is deliberately
  left as it is.

The probe and the upgrade each have a five-minute timeout.

When the install discovered a `flash-attn` build (including the plain wheel
that replaces a cross-line one), it then checks that the wheel loads. The
check runs in the runtime's own interpreter, under the environment the server
is launched with. It imports `flash_attn_2_cuda` and runs a small fp16
`flash_attn_func` forward on a visible GPU. An import or forward that fails
fails the install, and the message names the wheel file. The index serves
`flash-attn` without a ROCm local version, so a rebuild of the same release
replaces the wheel under the same name; this check is what notices one that no
longer loads. The same check runs on a repeat `rocm engines install vllm`
against a runtime on a discovery line that needs no install, so a wheel that
failed once is not reported as installed on the next run. With no GPU visible, or a torch that does not import, the
install keeps going with a warning that the wheel was not exercised. The
check never runs the forward on the CPU. The install warnings also name the
wheel file, the sha256 the index lists for that file (or why it is
unavailable), and whether the version carries a ROCm tag. The check pins no
hash and refuses no wheel.

`flash-attn` and `amd-aiter` are the exception to the per-package series match
above. The vLLM wheel declares the exact builds of both that it was built
against, and the index keeps publishing newer ones it does not accept (for
example `amd-aiter 0.1.24.post1` beside a vLLM that depends on a `0.1.22` dev
build), so pinning each package's newest release can name a combination the
vLLM wheel itself rules out.

After the vLLM pin is discovered, the install resolves that exact vLLM with
`uv pip install --dry-run` and takes the `flash-attn` and `amd-aiter` versions
the resolver reports. It does so only when the vLLM index serves that exact
version on its own. A dependency vLLM leaves unpinned can resolve to a PyPI
build instead, and is never used as the pin. Otherwise the series match above
decides, as before.

The resolve probe and the confirmation only improve on the series match, so
neither can make an install fail that would have worked without them. If the
probe fails, or the vLLM index does not confirm a build the probe named,
`flash-attn` and `amd-aiter` fall back to the series match, and the reason is
reported in the install warnings. The confirmation is tried twice, so one
transient network error is not enough to fall back. If the install then fails
with those fallback pins, the same reasons are appended to the error after the
install's own failure, because the series match is the combination this step
exists to avoid.

Once the pins are chosen, the install of vllm, flash-attn, and amd-aiter also
resolves vLLM's own
plain-PyPI transitive dependencies (for example, `lm-format-enforcer`), which
AMD's index doesn't host. A generated `uv.toml` sets `ignore-error-codes = [403]`
for that index so `uv` falls through to PyPI for those instead of treating the
index's 403 as fatal.

The full-dependency resolve in that install can also pull in an unconstrained `torch`
from PyPI, undoing the exact ROCm pin just installed, and transitively an
unconstrained `torchvision` and `torchaudio` with it. The install re-pins all
three back to the exact builds discovered above immediately afterwards.

The re-pin also covers AMD's per-GPU-architecture device-kernel plugins
(`amd-torch-device-gfx*`, `amd-torchvision-device-gfx*`): each is versioned in
lockstep with its own base package but resolved independently of it, so the
full-dependency install can leave one ahead of the base package it ships
kernels for. The install reads `uv pip freeze`, and re-pins every such plugin
it finds to its own base package's resolved release. The mismatch is invisible
at install time and only surfaces at serve time, as a HIP "Cannot find Symbol"
crash.

Every other ROCm SDK version, including 7.2.3, keeps using the static pin
table. An SDK version with no matching row there falls back to the table's
default pin, *unless* its major release matches a discovery-table entry. In that
case, guessing the default pin would very likely install an ABI-incompatible
build, so the install fails closed instead. The error message names the
detected version and points at `ROCM_CLI_VLLM_ROCM_INDEX_URL` as the way to
install anyway.

## Discovery paths and checks

Supported discovery paths:

- `ROCM_CLI_VLLM_COMMAND=path_to_vllm`, where `path_to_vllm` is the absolute path to the `vllm` executable
- `ROCM_CLI_VLLM_PYTHON=path_to_python`, where `path_to_python` is the absolute path to a Python interpreter that has a sibling `vllm` command
- the active ROCm CLI-managed TheRock runtime, if vLLM has been installed into
  that Python environment
- `vllm` on `PATH`

Useful checks:

```bash
rocm-engine-vllm detect
rocm-engine-vllm capabilities
rocm-engine-vllm resolve-model Qwen/Qwen3.5-4B --device-policy gpu_required
```

## GPU acceptance check

On a Linux or WSL host with a GPU and a ROCm CLI-managed TheRock runtime that
has vLLM installed, run the nightly scenario that serves a model and inspects
the running server:

```bash
E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e -- -n serve-88
```

The scenario is `serve-88` in `tests/e2e-cucumber/features/model_serving.feature`.
It does the following:

- Serves a model on the GPU through `rocm serve` with the active runtime.
- Reads the running vLLM server's process from `rocm services list --json` and
  the engine state file it points at.
- Checks that the server process environment points at the managed TheRock SDK
  and carries the runtime id the service was started for.
- Checks that the ROCm libraries the server process loaded (the HIP runtime and
  the BLAS libraries) come from the managed SDK directories.

Whether the server answers `/health` and a completion request is covered by the
other serving scenarios, and the GPU-required policy (no CPU fallback) by the
engine's own tests; this scenario adds the process-level checks.

### Source build notes

On WSL, the tested source build needed vLLM ROCm platform detection to use
TheRock PyTorch device data when `amdsmi` is unavailable, and needed vLLM's
ROCm GPTQ half-atomic compatibility path enabled for TheRock 7.13 headers.

On the MI300X/gfx942 TheRock 7.13 runtime, current vLLM source required the
GPTQ compatibility guard in
`csrc/libtorch_stable/quantization/gptq/compat.cuh` to include HIP 7.13:

```diff
-    (defined(USE_ROCM) && (HIP_VERSION_MAJOR * 100 + HIP_VERSION_MINOR) < 713)
+    (defined(USE_ROCM) && (HIP_VERSION_MAJOR * 100 + HIP_VERSION_MINOR) <= 713)
```

Without that patch, `q_gemm.hip` fails to compile because TheRock 7.13 headers
do not expose the `half`/`half2` `atomicAdd` overloads used by vLLM's GPTQ
kernel. With the patch, the live acceptance harness passed on
`facebook/opt-125m` and verified HIP and BLAS libraries loaded from the managed
TheRock SDK wheel directories.

## Serve a model

Serve a model through ROCm CLI:

```bash
rocm serve Qwen/Qwen3.5-4B --engine vllm --device gpu_required --managed
```

## GPU selection

Use `--gpu` to choose the AMD GPU vLLM runs on:

```bash
# Default: first free GPU (auto)
rocm serve Qwen/Qwen3.5-4B --engine vllm --managed

# Pin a specific GPU
rocm serve Qwen/Qwen3.5-4B --engine vllm --gpu 1 --managed
```

ROCm CLI pins the device through `HIP_VISIBLE_DEVICES`. Serving one model across
multiple GPUs is not supported.

## GPU memory

vLLM claims a fixed fraction of each GPU's **total** video RAM (VRAM) for
weights plus KV cache. The fraction is not based on the free VRAM, and it is not
scaled to the model. On a large card, a small model therefore still reserves a large slice.

ROCm CLI sets no `--gpu-memory-utilization` of its own on a discrete GPU, so
vLLM's own default applies unless a value comes from somewhere else: either a
model's catalog recipe or, taking precedence over it, the flag below. The one
exception is an APU whose GPU shares system memory, described next:

```bash
rocm serve <model> --engine vllm --gpu-memory-utilization 0.3 --managed
```

The value is a fraction in `(0, 1]` of total device VRAM. Lower it to leave room
for a display, another workload, or a second server. Raise it to give a large
model more KV cache. It applies to vLLM only and is ignored, with a note in the
serve output, for other engines. An out-of-range or unparsable value fails the
command instead of falling back silently.

Earlier releases pinned this to `0.80` to leave display or WSL headroom. That
pin is gone, so on a discrete GPU an unchanged command now reserves vLLM's own
(higher) default; on an APU it reserves 0.3 (see below). Pass
`--gpu-memory-utilization 0.8` to restore the previous reservation.

### APUs whose GPU shares system memory

On a unified-memory APU (Strix Halo, for example) vLLM's default is a share of
the machine's memory, not of a card's own: on a 108 GiB device it sized a ~98 GiB
KV cache for a 0.6B model, and on a Strix Halo under WSL2 that crashed the engine
during startup in 3 of 4 runs at the default, with
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (see
[#1132](https://github.com/ROCm/rocm-cli/issues/1132)). The same host served in both
runs it was given `--gpu-memory-utilization 0.3`. That is one report, the one
[GPU memory faults while the KV cache is filled](#gpu-memory-faults-while-the-kv-cache-is-filled)
describes below: its "three of three later runs" are three of those four, the
fourth being an earlier immediate retry that passed.

So when the host's GPU is an APU part and you pass no `--gpu-memory-utilization`
(and the model's recipe sets none), `rocm serve` starts vLLM with 0.3 and prints
a `note:` saying it did. This is a workaround for that fault, not a tuned value:
the fault is not proven to depend on the size, and 0.3 is the only fraction that
was reported to work. Pass `--gpu-memory-utilization 0.8` (or any fraction in
`(0, 1]`) to choose your own; an explicit value is never changed.

The reservation covers the weights plus the KV cache, so 0.3 of the machine's
memory is also a ceiling on the model: a model larger than that share (a 32B
FP8 model on a 108 GiB pool, for example) fails to start under the default.
Raise the value with `--gpu-memory-utilization` for such a model; the `note:`
`rocm serve` prints about the default says so. The out-of-memory advice shown
after a failed start follows what the launch ran with: for a launch that
`rocm serve` limited to 0.3 it says so and suggests a value below 0.3, or freeing
memory other applications hold, instead of describing vLLM's own ~90% default.

A vLLM server for the same model that is already running with the recipe you
ask for, for example one started before this default existed, is reused as it is:
the default is not added to the request, so it cannot make `rocm serve` refuse
the running server over "different serve options". Whether the default is added
is settled from the matching server the launch finds while it holds the launch
lock, in the same step that decides between reusing a server and spawning one
(`apps/rocm/src/service_launch/launch_recipe.rs`), and not from an earlier look: a server that
exits after `rocm serve` starts but before the lock is taken does not cost the
new launch its default.

It applies only when `rocm serve` can attribute the APU to the server's GPU. The
host's one detected target names a part (the lowest-numbered GPU in the kernel's
compute topology, read without any GPU visibility mask), not necessarily the GPU
the server will use, so the default is not applied, and vLLM keeps its own, in
either of these cases:

- More than one GPU is usable (a discrete GPU beside the APU). "Usable" is
  `rocm_core::usable_amd_gpu_indices`: the GPUs in the kernel's compute topology
  after the visibility mask. Pinning the launch with `--gpu <index>` does not
  change the count: on a host with an APU and a discrete card and no mask, that
  launch keeps vLLM's default even when the index is the APU's, because nothing
  here says which of the usable GPUs the detected target names.
- `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` is set, whatever it leaves.
  On an APU beside a discrete card, a mask keeping only the discrete card also
  leaves one usable GPU while the target still names the APU, so one GPU after the
  mask does not say which GPU it is, and applying the default would cap a discrete
  card at the APU's share. Telling the two apart would mean re-applying the mask to
  the topology in HIP order, which `rocm serve` does not do. The cost is that an
  APU-only host that sets a mask keeps vLLM's default too; pass
  `--gpu-memory-utilization` there to choose a value.

When the usable set cannot be read at all and no mask is set, it counts as one GPU
and the default is applied: `rocm serve` fails open there, because the APU target
is then the only evidence it has. In practice that is a Linux host whose kernel
compute topology and DRM devices are both unreadable. Native Windows, the other
platform without the topology, does not reach this decision: `rocm serve` refuses
vLLM there before the usable GPUs are read, and WSL2 reads them through its own
probe.

The default is also not added when the model's catalog recipe already sets
`--gpu-memory-utilization`: the recipe's value is kept, as an explicit flag's is.

### Shared or busy GPUs

Because the reservation is a fraction of **total** VRAM, it ignores memory
already held by other workloads. On a shared multi-GPU node the default can
collide with in-use memory and the engine fails with `HIP out of memory` even for
a tiny model. ROCm CLI helps in three ways:

- **Auto-selection avoids busy cards.** `--gpu auto` ranks GPUs by free VRAM and
  skips heavily used ones. When `amd-smi` is not installed, it falls back to the
  amdgpu DRM sysfs counters
  (`/sys/class/drm/card*/device/mem_info_vram_{total,used}`), so selection still
  works on stripped-down container images with a single GPU. That fallback
  withholds telemetry on a multi-GPU host, because its `card<N>` numbering is
  not guaranteed to match HIP's device ordinal there.
- **The serve summary warns on low free VRAM.** When the selected GPU is already
  heavily used, `rocm serve` prints a note. The note appears before launch on
  the plain path, or in the post-readiness summary in the default interactive
  mode. For vLLM, the note also points to `--gpu-memory-utilization` as the fix.
- **Out-of-memory (OOM) failures hint the workaround.** When a startup failure log shows an
  out-of-memory error, the failure message suggests retrying with a smaller
  reservation, such as `--gpu-memory-utilization 0.5`, or targeting a less busy
  GPU with `--gpu <index>`. That wording is for a launch on vLLM's own default
  reservation. A launch that carried a reservation is told the fraction it had
  and to go below it. The summary `rocm serve` prints says that `rocm-cli`
  applied the fraction when it did so itself on a GPU that shares system memory,
  once, in the note announcing the default, which its out-of-memory note then
  does not repeat;
  the vLLM engine's own failure message reads only its argv and cannot tell a
  default from a chosen value, so it states that the launch ran with the fraction
  and not who chose it. `rocm diagnose`, which reads a
  pasted error and not a launch, adds that on such a GPU `rocm serve` already
  reserves 0.3. It also points to `rocm diagnose --symptom '<the
  error>'` for the full conditional remediation (busy GPU versus a model that
  does not fit). "Shows an out-of-memory error" means a line carrying an allocator-shaped
  signature: `HIP out of memory`, `CUDA out of memory`, `hipErrorOutOfMemory`,
  or a `torch.OutOfMemoryError` corroborated by an allocator message. A bare
  `HIP error: out of memory`, a kernel OOM-killer line, or vLLM's generic
  `EngineCore` wrapper deliberately gets no memory hint: each of those also
  appears for failures that have nothing to do with memory, and the same
  threshold governs `rocm diagnose`, so hinting here would contradict the
  diagnosis there.

  The printed command quotes your actual failing line when it can be rendered as
  one intact single-quoted argument; a line carrying an apostrophe or terminal
  control bytes falls back to the canonical symptom below instead of handing you
  a command whose quoting the log text broke. The `rocm serve` summary's
  out-of-memory note applies that same guard, from the same shared helper, to the
  same engine log, so neither surface can hand you a half-quoted command the
  other would reject.

  Sharing the guard is not the same as the two always printing the *same*
  command, and for a **colorized** line they do not. The reads happen in this
  order:

  1. The engine reads the log first, refuses the raw escape-bearing line, and
     prints the canonical symptom.
  2. Its failure message then echoes the log tail back into that same shared
     file as the rows a terminal would have drawn.
  3. The serve summary reads afterwards, so the note quotes that rendered row
     instead.

  Both arguments are sound: the row is text the terminal really printed, it
  carries no control bytes, and anything the guard accepts is diagnosable. They
  are two reads of a file that changed in between, not a disagreement about the
  rule.

  Lines ROCm CLI wrote into that log itself are skipped when picking the line,
  so the note quotes *your* error instead of the hint printed above it: the
  supervisor and the engine share one log file, and the engine's failure (hint
  included) is appended to it after the error that caused it.

Explicitly, the workaround for an OOM on a shared card is:

```bash
rocm serve <model> --engine vllm --gpu-memory-utilization 0.5
# optionally target a specific, less busy GPU by index
rocm serve <model> --engine vllm --gpu 1 --gpu-memory-utilization 0.5
# for the full breakdown of a busy GPU versus a model that is too large, pass the error to diagnose
rocm diagnose --symptom 'vllm: torch.OutOfMemoryError: HIP out of memory'
```

The `vllm: ` in that symptom is what lets the diagnosis claim the line for
vLLM: the line on its own is what any PyTorch program prints. To diagnose your
own failing line without editing it, name the engine instead:
`rocm diagnose --symptom '<the error>' --engine vllm`.

## Engine import failures

A startup failure can also come from the engine failing to import, with no
memory problem at all. The failure message then names the failing line and
points at `rocm diagnose --symptom '<the error>'`.

The hint fires only when the log tail has one of two kinds of line:

- A library line is a line that contains `libtorch_cuda.so` and also contains
  `OSError:` or `ImportError:`, compared without regard to case. It does not
  have to start with that text, because the real line begins with a process
  prefix such as `(EngineCore pid=412)`. A warning that quotes the exception in
  its repr form, such as `ImportError('libtorch_cuda.so ...')`, does not count.
  A warning written with a colon, such as
  `... with ImportError: libtorch_cuda.so ...`, does count, and it can raise the
  hint when the real failure is something else.
- A traceback frame is a line that contains `file "` and
  `_optional_torch_c_dlpack`, compared without regard to case. A log line that
  only mentions the `_optional_torch_c_dlpack` module, such as a `UserWarning`,
  does not fire the hint.

The library line wins when both are present, and when several lines name the
library the last one is quoted.

Any other startup failure prints only the log tail, except an out-of-memory
failure, which prints the memory hint above. If a failure matches both, both
paragraphs are printed, the memory hint first.

The printed command quotes the failing line when it can be rendered as one
intact single-quoted argument and `rocm diagnose` recognizes it. Otherwise it
quotes the canonical import symptom,
`OSError: libtorch_cuda.so: cannot open shared object file`. Two cases fall back
this way:

- A line with an apostrophe.
- A frame that does not score on its own, such as `... in <module>`, which names
  only the shim module and scores below the match threshold.

A loader frame that ends in `in load_torch_c_dlpack_extension` also names the
extension, so it scores on its own and is quoted as it is.

When a frame alone does not score, the command quotes a canonical symptom that
your log did not contain. The command then always reports a cause, and your own
line stays visible in the message above it.

The command only reports. On Linux and WSL it matches the conditional
engine-reinstall remediation (`fix-17-torch-dlpack`), which `rocm fix` prints
and does not run.

## Compiled extension load failures

vLLM ships compiled extensions (`vllm/_C*.abi3.so`, `vllm/_rocm_C.abi3.so`,
`vllm/_moe_C*.abi3.so`). When one of them cannot be loaded, vLLM logs a warning
such as
``Failed to import from vllm._C_stable_libtorch with ImportError("...: version `GLIBC_2.38' not found ...")``
and carries on. The engine fails later, on the first op that extension would
have registered:
`AttributeError: '_OpNamespace' '_C' object has no attribute 'get_cuda_view_from_cpu_tensor'`.
A common cause is an extension built against a newer glibc than the host has,
for example a wheel that needs glibc 2.38 on Debian 12 (glibc 2.36). A
reinstall downloads the same wheel, so it does not help.

The startup failure message then adds a paragraph that names the failure and
points at `rocm diagnose`:

```text
Detected a vLLM compiled extension that failed to load (<line>).
For conditional remediation, run `rocm diagnose --symptom '<symptom>'`.
```

- **When it fires.** The hint needs the `AttributeError` for an op missing from
  one of vLLM's own op namespaces (`_C`, `_rocm_C`, `_moe_C`, `_C_cache_ops`,
  and so on). An op missing from a PyTorch namespace such as `_c10d_functional`
  does not count. The warning alone does not fire it either, because vLLM
  continues past the warning and the launch may have failed for another reason.
- **How far back it looks.** The echoed log tail is the last 80 lines, and by
  the time the engine gives up the API server's own traceback fills them. This
  hint therefore reads up to the last 2000 lines of the startup log. The engine
  creates that log afresh for each launch, so the wider window still covers only
  the launch that failed.
- **The line it names.** The last `Failed to import from vllm.` warning, when
  the log has one, because it names the cause (a glibc version, a missing
  library). Otherwise the `AttributeError` line.
- **The command it prints.** It quotes the `AttributeError` line when that line
  is one intact single-quoted argument that `rocm diagnose` recognises. The real
  line quotes its namespace and op name, so in practice the command quotes the
  canonical symptom,
  `vllm: AttributeError: _OpNamespace _C object has no attribute get_cuda_view_from_cpu_tensor`.

### What `rocm diagnose` needs to see

`_C` is the ordinary name for a compiled extension across the PyTorch ecosystem
— torchvision, xformers, bitsandbytes, apex, detectron2 and mmcv all ship one,
and all raise the same `AttributeError: '_OpNamespace' '_C' object has no
attribute '...'` when theirs fails to load. `rocm diagnose` therefore scores that
line only when the text also identifies vLLM: the word `vllm`, vLLM's
`EngineCore` process prefix, or one of its own extension names (`_rocm_C`,
`_moe_C`, `_C_cache_ops`, `_C_stable_libtorch`). A real log line carries one of
those — the error arrives as
`(EngineCore pid=629513) ERROR ... AttributeError: '_OpNamespace' '_C' ...` — and
so does the command the startup hint prints. A bare `AttributeError` line copied
out on its own does not: paste the surrounding log lines with it, or run the
command the startup failure printed.

The other signals this entry scores (`Failed to import from vllm._...`, a
`vllm/_*.abi3.so` path, `GLIBC_2.NN' not found`) need no such context; a glibc
error on its own stays a weak signal, well below the match threshold, because
any binary can print one.

On Linux and WSL that command matches `fix-23-vllm-extension-load`. The fix is
print-only: `rocm fix` prints a plan that imports each extension inside
`rocm engines shell vllm` to name the one that fails and why, and does not
change anything.

## Fatal engine errors during startup

vLLM's API-server process stays alive and silent after its engine core dies, so
a readiness wait that only watched the process would find out at its timeout.
The engine's readiness wait follows the startup log too and stops at the first
line that contains one of these, compared without regard to case (the list is
`FATAL_STARTUP_MARKERS` in
`crates/rocm-core/src/vllm_fatal.rs`; this is the one place
the user-facing docs spell it out):

- `EngineCore failed to start`, the wrapper vLLM logs when the engine core gives up
- `HSA_STATUS_ERROR_`
- `GPU stall detected`
- `hipErrorIllegalAddress`
- `illegal memory access`

The line named is the first one that carries one of the four specific markers,
wherever the wrapper is: vLLM logs the wrapper with `logger.exception`, which
writes it before the traceback, so for a fault raised as a Python exception the
cause (for example `RuntimeError: HIP error: hipErrorIllegalAddress`) comes after
the wrapper, while a fault the GPU runtime aborts on is printed before it. The
wrapper is named only when no other marker is in the log. The wait therefore
holds a wrapper found with no cause beside it for one more poll, to give the
traceback that follows it the chance to arrive, before it names the wrapper. A
line longer than 300 characters is cut. The `Detected a fatal engine error (` message
the wait fails with, which the supervisor writes back into the same log, is not
read as a second failure.

The line is matched as a substring with no log-level check, so a line that
carries one of those strings from a launch that would have recovered also ends
the wait. The wrapper marker covers any engine core death, not only a GPU fault.

The engine's wait stops within its 500 ms poll of the line (a wrapper alone one
poll later), then tears down the server and records the failure. `rocm serve
--wait` checks that the server is still running on every poll too, so its own
failure follows on its next poll rather than up to a further readiness pass.

When the launch failed to become ready, `rocm serve` adds a note quoting that
line, saying the server cannot recover so a longer wait or readiness timeout will
not help, and pointing at `rocm examine` for the GPU and driver state. A
`--wait` that ends on the server's death then omits the readiness-timeout advice
it gives for other deaths. The note shares the memory note's gates (vLLM, this
invocation launched the process, the line within the log tail it reads) and is
printed instead of it: a log with an allocator failure (see
[GPU memory](#gpu-memory)) gets the memory note, and its `--wait` failure keeps
the readiness-timeout advice, even though the engine core also logs the wrapper
after it. That advice is the wording every `--wait` death had before the fatal
note existed; the memory note beside it names the fix for that death.

The deployment summary that `rocm serve` prints for a launch that is not ready
carries the note in place of its generic "may still be loading" explanation,
which tells the user the server may recover: a launch whose log says what it died
of is not still loading. Its heading and `status` row say so too, reading
`Deployment summary (failed to start)` and `failed to start` rather than
`not ready yet` and `starting`. This holds for the memory note too. A `--wait` on a
server an earlier `rocm serve` launched names no cause when it dies, because the
note is attributed only to the invocation that launched the process.

## GPU memory faults while the KV cache is filled

On a unified-memory GPU such as Strix Halo, vLLM's default reservation is a large
share of the machine's memory: about 98 GiB of KV cache on a 108 GiB device, for a
0.6B model. On one WSL2/ROCDXG host with a ROCm 10.2 nightly runtime, that fill
intermittently crashed the engine right after `GPU KV cache size: ...`, with
`GPU stall detected ... possible device memory fault`,
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in the KV-cache zero fill and
`torch.AcceleratorError: illegal memory access` in `create_kv_cache_views`.
Three of three later runs failed at the default (an earlier immediate retry had
passed, so 3 of 4 in all) and two of two passed with
`--gpu-memory-utilization 0.3`. This is the report that [APUs whose GPU shares
system memory](#apus-whose-gpu-shares-system-memory) turns into a default. The
cause is not established; it is thought to be
in the runtime's memory mapping or the torch/HIP build, not in rocm-cli.

The `GPU stall detected`, `HSA_STATUS_ERROR_` and `illegal memory access` lines are
also among the markers that end `rocm serve`'s readiness wait early (see [Fatal engine errors during startup](#fatal-engine-errors-during-startup)),
so a launch that hits this fault fails with the named line instead of at its timeout.

`rocm diagnose --symptom '<those lines>'` matches `fix-24-vllm-gpu-memory-fault`
on Linux and WSL. The text must also identify vLLM (the word `vllm`, the
`EngineCore` process prefix, or `create_kv_cache_views`), because the HSA and
torch lines on their own are what any ROCm program prints when it faults. Naming
the engine with `--engine vllm` stands in for that text on this entry, as it does
on `fix-16-vllm-oom`: you have said the paste is vLLM's, so the fault line alone is
enough. It does not on `fix-23-vllm-extension-load`. Without `--engine`, the word
is looked for anywhere in the paste, not on the fault line itself, so a paste that
mentions vLLM and also holds another program's fault gets the same verdict. The fix
is print-only: `rocm fix fix-24-vllm-gpu-memory-fault` prints
`rocm serve <model> --engine vllm --gpu-memory-utilization 0.3` and changes
nothing. That is a workaround that asks for less memory. On a GPU that shares
system memory `rocm serve` already applies 0.3 when you chose no value, so there
the plan also prints a command with a smaller fraction to try. If the engine still
faults at a small value, the fault is below vLLM, so report it with the runtime
version and the full log.

## Tool calling

The chat tab in the terminal user interface (TUI) attaches tool definitions to
every chat request. vLLM rejects
those with HTTP 400 unless it is launched with `--enable-auto-tool-choice` **and**
a matching `--tool-call-parser`. vLLM does not auto-detect the parser, and the
parser is model-specific, so ROCm CLI never guesses one:

- **Built-in catalog models** carry the correct parser in their recipe metadata,
  so tool calling works out of the box. For example, the Qwen family uses
  `hermes` and Llama 3 uses `llama3_json`.
- **Other models** (arbitrary Hugging Face repos, or a catalog model forced onto
  vLLM without authored metadata) need an explicit parser:

  ```bash
  rocm serve <model> --engine vllm --tool-call-parser hermes --managed
  ```

  `--tool-call-parser` implies `--enable-auto-tool-choice`, overrides any catalog
  default, and applies to vLLM only. Common values: `hermes`, `llama3_json`,
  `mistral`. Without it, plain chat still works but tool calls return HTTP 400.

## Related resources

- [vLLM ROCm installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [AMD ROCm AI ecosystem: vLLM](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html)
