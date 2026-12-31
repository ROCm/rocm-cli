<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# WSL Support Notes

This note tracks the WSL path for `rocm-cli` with TheRock-managed Python
virtual environments and ROCDXG (`librocdxg`).

## Prerequisites

The AMD WSL path is:

1. Windows 11 with the AMD Adrenalin WSL-capable driver.
2. WSL2 with Ubuntu 24.04 or newer. Ubuntu 22.04 is not supported: it ships
   glibc 2.35, below what the Lemonade embeddable build that ROCm CLI pins
   requires (glibc 2.38 and `GLIBCXX_3.4.32`), so the Lemonade engine cannot
   start there. Ubuntu 24.04 provides glibc 2.39 and `GLIBCXX_3.4.33`.
3. ROCDXG (`librocdxg`) installed inside WSL.
4. A TheRock runtime installed by ROCm CLI into a managed Python venv.

To run a read-only preflight check from inside the distro:

```bash
rocm diagnose
rocm diagnose --json
```

To check a distro from Windows without installing anything in it, see
[Diagnosing a WSL host](#diagnosing-a-wsl-host) later on this page.

## Install ROCDXG In WSL

Use the CLI:

```bash
rocm install driver            # print the plan
rocm install driver --yes      # run it
```

On WSL2 this installs ROCDXG instead of Linux DKMS. There is no in-tree
amdgpu driver to build, because the GPU comes from the Windows host driver
through `/dev/dxg`.

The plan is printed for review first and only runs with
`--yes`, the same as on bare metal. It checks `/dev/dxg` and dxcore before
touching anything, installs the release package, runs `ldconfig`, and then
verifies that `/opt/rocm/lib/librocdxg.so` exists and is visible to the linker.
No reboot is needed: ROCDXG is userspace.

Confirm afterwards with `rocm examine --verbose`, which should report
`driver_status: wsl_rocdxg_ready`. Plain `rocm examine` says the same in its
`Driver:` line (`WSL GPU setup complete`).

The download is verified before it is installed. `rocm install driver` carries a
SHA-256 digest for each published ROCDXG release and checks the `.deb` against
it; on a mismatch the plan stops before `apt install` runs the package's
maintainer scripts as root. Nothing needs to be set for this.

The check covers the exact file root installs. The `.deb` is downloaded without
`sudo`, as whoever runs `rocm`, into a private `mktemp -d` directory, copied by
root into `/var/cache/rocm-cli/rocdxg/` (which only root can write), checked
there, then installed from there and removed. It is never staged under a fixed
name in a shared directory such as `/tmp`, where another local user could
replace it between the check and the install. A package that fails the check,
or that `apt` fails to install, is left in that root-only directory; the next
run for the same version replaces it, and `sudo rm -f
/var/cache/rocm-cli/rocdxg/*.deb` clears what an abandoned version left.

To install a release other than the pinned one, set `ROCM_CLI_ROCDXG_VERSION`.
Because ROCm CLI has no digest for a release it predates, supply one:

```bash
ROCM_CLI_ROCDXG_VERSION=<version> \
ROCM_CLI_ROCDXG_SHA256=<64-hex-sha256> rocm install driver --yes
```

`ROCM_CLI_ROCDXG_SHA256` also overrides the pinned digest for a known version.
To install without verifying, you must opt in explicitly. The plan then prints
a warning that names the version it does not check:

```bash
ROCM_CLI_ROCDXG_VERSION=<version> \
ROCM_CLI_ROCDXG_ALLOW_UNVERIFIED=1 rocm install driver --yes
```

Without one of those, an unpinned version is refused instead of being installed
unverified.

### Doing it by hand

The equivalent manual steps, for reference or for a host where the CLI is not
installed yet.

- **Verify on the root-owned copy:** Do not skip the `sha256sum -c` check,
  because `apt install` runs the package's maintainer scripts as root, and run
  it on the root-owned copy instead of on a file in `/tmp` that another user
  could swap after it is checked.
- **Stop on first failure and clean up:** Each command in the chain runs only
  if the previous one succeeded, so a failed download stops before the check
  instead of reinstalling an earlier staged copy. The chain runs in a subshell
  whose exit removes the private download directory either way, and its exit
  status is the chain's, so a failed download, check, or install does not
  report success.
- **Use a pinned digest when available:** `rocm install driver` checks the
  root-owned copy against a digest pinned in the ROCm CLI source
  (`ROCDXG_PINNED_DIGESTS` in `apps/rocm/src/driver_plan/rocdxg.rs`), which
  also catches a replaced release asset; a digest read from the release page at
  install time catches only a corrupted download. For a version listed in
  `ROCDXG_PINNED_DIGESTS`, use the pinned digest.

Set `ROCDXG_VERSION` to the release you want and `ROCDXG_SHA256` to its digest:

```bash
ROCDXG_VERSION=<version>
ROCDXG_SHA256=<64-hex-sha256>
sudo apt-get update
sudo apt-get install -y ca-certificates curl
ROCDXG_DEB="rocdxg-roct_${ROCDXG_VERSION}_amd64.deb"
ROCDXG_STAGED="/var/cache/rocm-cli/rocdxg/${ROCDXG_DEB}"
(
  d="$(mktemp -d)" && trap 'rm -rf "$d"' EXIT &&
  sudo install -d -m 0755 -o root -g root /var/cache/rocm-cli /var/cache/rocm-cli/rocdxg &&
  curl -L --fail -o "$d/${ROCDXG_DEB}" \
    "https://github.com/ROCm/librocdxg/releases/download/v${ROCDXG_VERSION}/${ROCDXG_DEB}" &&
  sudo install -m 0644 "$d/${ROCDXG_DEB}" "${ROCDXG_STAGED}" &&
  printf '%s  %s\n' "${ROCDXG_SHA256}" "${ROCDXG_STAGED}" | sha256sum -c - &&
  sudo apt install -y "${ROCDXG_STAGED}" &&
  sudo rm -f "${ROCDXG_STAGED}" &&
  sudo ldconfig
)
```

To build from source instead, set `win_sdk` to the Windows SDK version installed
on your host. The version in this example can differ from yours:

```bash
git clone https://github.com/ROCm/librocdxg.git
cd librocdxg
export win_sdk="/mnt/c/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0"
if [ -f "${win_sdk}/shared/dxcore_interface.h" ]; then
  win_sdk_include="${win_sdk}/shared"
elif [ -f "${win_sdk}/um/dxcore_interface.h" ]; then
  win_sdk_include="${win_sdk}/um"
else
  echo "DXCore headers were not found under ${win_sdk}" >&2
  exit 1
fi
mkdir -p build
cd build
cmake .. -DWIN_SDK="${win_sdk_include}"
make -j"$(nproc)"
sudo make install
sudo ldconfig
```

If you use a legacy ROCm release instead of the managed TheRock runtime, set:

```bash
export HSA_ENABLE_DXG_DETECTION=1
```

TheRock 7.13 and newer should not require this variable, but setting it on a
newer release is harmless.

## TheRock Runtime Env In WSL

`rocm-cli` should continue to own the Python venv. Do not rely on an externally
created venv such as `D:\ROCm\venv`.

The WSL activation environment for HIP applications that do not preload ROCm
the way PyTorch does must include the managed TheRock runtime package paths and
WSL DXCore path. With the managed `rocm[libraries]` install, these paths
come from the rocm-cli runtime manifest, `rocm-sdk path --root`, and
`rocm_sdk.find_libraries(...)`. `rocm[libraries]` is enough to run a pre-built
HIP application; compiling one from source under WSL needs the compiler and
headers, so run `rocm install sdk --devel` instead.

```bash
export ROCM_ROOT="<managed _rocm_sdk_core or devel root from the runtime manifest>"
export ROCM_PATH="${ROCM_ROOT}"
export ROCM_HOME="${ROCM_ROOT}"
export HIP_PATH="${ROCM_ROOT}"
export PATH="<managed TheRock bin dirs>:${PATH}"
export LD_LIBRARY_PATH="<managed TheRock library dirs>:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
```

For `rocm-cli`, the command itself should resolve the managed runtime manifest
and apply that environment before launching HIP apps such as Lemonade's bundled
`llama.cpp` backend. Users should not have to hand-export these values.

## Known Issue: ROCm SDK 10.2.0 Loads Models Slowly

On one WSL2 host (a gfx1151 GPU), ROCm SDK 10.2.0 copied pageable host memory to
the GPU at about 20 MiB/s, where 10.1.0 on the same host managed at least several
hundred MiB/s.
Loading a large model, which is mostly such copies, can then take far longer than
usual, and `rocm serve` stays not-ready while its server is still loading. The
slowdown is in the runtime instead of in ROCm CLI; it is tracked in
[issue 1143](https://github.com/ROCm/rocm-cli/issues/1143). Other GPUs and newer
10.2.x builds have not been measured.

On that host, with the environment `rocm serve` gives the server, loading
`gemma-4-26B-A4B` (`Q4_K_M`, 16.9 GB) took about 14 minutes on 10.2.0 and 16 seconds on
10.1.0. Both 10.2.0 attempts then stopped with a GPU memory fault
(`illegal memory access`) while the server warmed up, before it ever answered, so
waiting out the load did not produce a working server. Setting
`GPU_STAGING_BUFFER_SIZE=256`, which removes the slowdown in a pageable-copy test,
did not shorten the model load (about 14 minutes with it too). These are two runs
of one model on one host.

`rocm runtimes activate`, `rocm runtimes rollback`, `rocm update --apply --activate`,
`rocm install sdk` and a Lemonade `rocm serve` print a `warning:` when the runtime
they act on is SDK 10.2.0 on a WSL2 host. To move to 10.1.0, run
`rocm install sdk --version 10.1.0`, or `rocm runtimes activate <runtime_key>` for
a 10.1.0 runtime that `rocm runtimes list` already shows.

`rocm serve` with a Lemonade `llama-server` that `rocm` starts directly no longer
gives up on a server after a fixed two minutes. It waits while the server's log
keeps growing, up to the same 30 minutes the rest of the CLI follows a start for,
and stops a server whose log has been silent for five minutes, or that has exited.
The failure says which of those happened, whether the server was still running,
and quotes the end of its log.

`llama-server` writes nothing to its log while it copies the model to the GPU, so
a load that is slow enough to take more than five minutes (several GiB at 20 MiB/s)
is still stopped by that silence limit when the server was started directly. The
wait that an interactive `rocm serve` shows gives up after the same silence too,
but it leaves the server running and says so. A model that Lemonade loads through
its router, which is what a registered name on Windows, or one needing additional
files or model-specific options, gets, has no such silence limit in `rocm`'s
engine. The limit is not raised,
because the measurement above ended in a fault after the load. Moving to 10.1.0 is
the way past it.

### Where the silence limit is enforced (maintainer note)

The limit is `SERVE_SILENT_LOAD_LIMIT` in
[endpoint_readiness.rs](../crates/rocm-core/src/endpoint_readiness.rs). The engine
applies it, and stops the server, only for a server it starts directly: through
`DIRECT_SERVER_READY_POLICY` in
[direct_llama.rs](../engines/lemonade/src/direct_llama.rs). The router route in
[router_serve.rs](../engines/lemonade/src/router_serve.rs) does not read it. The
interactive wait that `rocm serve` runs applies it to any engine through
`SILENT_LOAD` in [serve_progress.rs](../apps/rocm/src/serve_progress.rs), and
`ServeStartupStop::leaves_server_running` there is why that wait leaves a silent
server running instead of stopping it. The warning text in
[runtime_advisory.rs](../apps/rocm/src/runtime_advisory.rs) is printed before the
route is known, so it says only that a server started directly is stopped. Giving
the router route a stop of its own is a separate change. This subsection is not
published on the docs site (its include ends before it), because its relative links
point at source files outside that site.

## Diagnosing A WSL Host

`rocm diagnose` has a separate set of
WSL checks, called the WSL catalog, distinct from the bare-metal Linux ones.
The bare-metal checks (render group, `/dev/kfd`, `modprobe amdgpu`, `iommu=pt`)
never run here: WSL has no `amdgpu` module and no `/dev/kfd`, so a finding
naming one would send you after a fault that cannot exist on this platform.

Run `rocm diagnose`, or `rocm diagnose --json` for machine-readable output.

The WSL catalog does not check for build tools or Python `venv` support, so a
distro missing only those reports clean here.

The WSL entries, in the order a broken stack usually reveals them:

| Fix id | Reported when |
| --- | --- |
| `fix-wsl-7-wsl1` | The distro runs under WSL 1, which has no GPU path at all |
| `fix-wsl-1-gpu-not-exposed` | `/dev/dxg` is missing. Names which of the three causes applies: a container started without the device, a distro with no WSL GPU support wired in, or the Windows host driver |
| `fix-wsl-2-dxcore-missing` | `libdxcore.so` is absent or off the loader path |
| `fix-wsl-3-rocdxg-missing` | ROCDXG is not installed in the distro |
| `fix-wsl-4-rocdxg-not-linked` | ROCDXG is installed but the loader has no way to find it: it is absent from the linker cache and from the `LD_LIBRARY_PATH` of the shell running the check, and is not in the same directory as a `libhsa-runtime64` |
| `fix-wsl-5-distro-too-old` | The distro release is below the floor in the [prerequisites](#prerequisites) above |
| `fix-wsl-6-host-driver-too-old` | The distro-side plumbing is complete but the Windows host driver is missing or too old |

Every entry above except `fix-wsl-5-distro-too-old` means nothing in the distro
can reach the GPU, so when one of them clears the match threshold it is listed
before any other finding, including one that scores higher, such as
`fix-19-shm-too-small` in a container started without `/dev/dxg`, and the
closing line names the first one listed.

Ten entries that are not WSL-specific also run on WSL: `fix-1-arch`,
`fix-2-unset-override`, `fix-6-path`, `fix-8-wheel-rocm`, `fix-16-vllm-oom`,
`fix-17-torch-dlpack`, `fix-18-comgr-conflict`, `fix-19-shm-too-small`,
`fix-23-vllm-extension-load`, and `fix-24-vllm-gpu-memory-fault`.
`fix-16-vllm-oom`, `fix-17-torch-dlpack`, `fix-23-vllm-extension-load` and
`fix-24-vllm-gpu-memory-fault` are driven by the error text you pass with `--symptom` (or `--symptom-file`) and
read nothing from the environment or the ROCm install. `fix-18-comgr-conflict` and
`fix-19-shm-too-small` apply when you run `rocm diagnose` inside the distro. A
`--distro` run skips both (see
[Diagnose a distro from Windows](#diagnose-a-distro-from-windows) later in this
section).

`fix-19-shm-too-small` is not a WSL entry. WSL2 mounts `/dev/shm` with no size
limit of its own, so it gets half the VM's memory, which on a VM of ordinary
size is well above the 1 GiB the entry reports below. It fires on WSL2 only
when the allowance is under 1 GiB: inside a container running in the distro
(Docker's default is 64 MiB), after a remount, or in a VM given about 2 GB or
less in `.wslconfig` (`/dev/shm` is half the memory the kernel reports, and the
kernel keeps part of what the VM is given for itself). Its guidance names the
container and bare-metal cases; outside a container, under WSL2 the remedy is
the host one, remounting `/dev/shm` larger and adding the matching
`/etc/fstab` line inside the distro.

`fix-18-comgr-conflict` also applies on WSL2: a wheel copy and a system copy of
the code object manager library collide there exactly as they do on bare
metal, through the same `LD_LIBRARY_PATH`/loader-cache search, so the finding
is not specific to either platform.

Every WSL remedy is print-only.
`rocm fix <id>` shows the commands and
does not run them: they either install packages with `sudo`, edit loader configuration, or
belong to the Windows host, and none of that meets the bar an auto-applied fix
has to clear. On WSL the CLI carries out exactly one catalog entry itself,
`fix-6-path`, which is not one of the WSL entries.

Two checks deliberately stay silent when they cannot be sure, so you can trust
the report:

- `fix-wsl-6` **abstains** when WSL interop cannot reach the Windows host, rather
  than reading "could not ask" as "driver is too old". Inside a container, or
  with interop switched off, the host driver is reported as unknown and no
  finding blames it. It also abstains on WSL 1, which has no GPU path for a
  driver to serve.
- `fix-wsl-5` **abstains** when the distro release cannot be parsed. An
  unreadable release is not evidence of a supported one, but it is not evidence
  of an old one either. It also abstains on any distro other than Ubuntu, because
  the floor is defined only for Ubuntu.

### Diagnose a distro from Windows

To inspect a distro without installing anything in it, install ROCm CLI on
Windows (see the Windows steps in the
[installation guide](../README.md#windows-x86_64-powershell))
and run this from PowerShell:

```powershell
rocm diagnose --distro          # the only distro installed
rocm diagnose --distro Ubuntu   # a named distro
```

Name the distro whenever more than one is installed. Without a name, the
command stops and lists the installed distros.

ROCm CLI runs on Windows and calls `wsl.exe` to run a short read-only script
inside the distro and collect diagnostic data. It then checks that data against
the WSL catalog, except for the checks that need data it cannot collect.
Nothing is installed in the distro, and neither ROCm CLI nor Python needs to be
there. That matters because the distro you are checking is usually not set up
yet.

The script runs under `/bin/sh -c` through `wsl.exe --exec`. That shell is
non-login and non-interactive, so it never reads your shell profile, and it
collects a fixed set of data. This leaves four limits:

- **Fixed ROCm locations.** The script looks for the ROCDXG files only in the
  conventional ROCm roots (`/opt/rocm*`, `/usr/local/rocm*`) and cannot honor a
  `$ROCM_PATH` set elsewhere.
- **`rocminfo` on the default PATH only.** The script finds `rocminfo` with
  `command -v`, and the default WSL `PATH` has neither `/opt/rocm/bin` nor a
  TheRock virtual environment. When the script does not find `rocminfo`, the
  `fix-wsl-6` case "plumbing complete but no GPU enumerated" cannot fire, so
  `--distro` can miss a host-driver fault that `rocm diagnose` inside the
  distro reports.
- **No environment checks.** The script collects no environment, so the checks
  that read one do not run: `HSA_OVERRIDE_GFX_VERSION`, `PATH`, and the
  framework and ROCm version pairing. That includes `LD_LIBRARY_PATH`: a
  library the loader reaches only through that variable is not in the linker
  cache, so `--distro` can still report `fix-wsl-4` for an install that
  `rocm diagnose` inside the distro finds healthy. A library beside its runtime,
  the layout of a TheRock tarball, is a file check, so `--distro` does see that
  one. The finding's evidence says
  the variable could not be checked from outside the distribution, instead of
  claiming it was.
- **No library or shared-memory checks.** The script does not collect the data
  that `fix-18-comgr-conflict` and `fix-19-shm-too-small` need, so those two do
  not run either.

`--distro` therefore reports on the WSL GPU stack only. For a full diagnosis,
run `rocm diagnose` inside the distro. `--distro` also cannot be combined with
`--model` or `--report`, because both describe the machine running the command.

If the command reports `could not inspect '<name>'; the distribution may be
stopped or unreachable`, `wsl.exe` could not run the script in the distro. To
see WSL's own error message, run:

```powershell
wsl -d <name> --exec /bin/sh -c "echo ok"
```

Resolve that error first, then run `rocm diagnose --distro` again.

If it reports `could not inspect '<name>'; wsl.exe timed out after <n> s, so the
probe inside the distribution did not finish`, the distribution did not stop:
it was slow to start, or a command in the probe did not finish in time. Where the
distribution has a `timeout` command, the probe gives `rocminfo` a limit of its
own, well under the limit for the whole probe, so a `rocminfo` that hangs no
longer causes this refusal. The diagnosis runs on the other facts instead, and
its only effect on the findings is that the `fix-wsl-6` case "plumbing complete
but no GPU enumerated" has no evidence from this distribution, as when
`rocminfo` is not found; `rocm diagnose --distro` does not print that `rocminfo`
did not answer. A `rocminfo` that needs more than its own limit is read the same
way, where before the probe waited for it until the limit for the whole probe.
Where the distribution has no `timeout` command, `rocminfo` has no limit inside
the probe and a hang in it is one way to get this refusal, so it is the first
thing to check. To see how long `rocminfo` takes in the distro, run it there:

```powershell
wsl -d <name> --exec rocminfo
```

If it hangs, or takes more than a few seconds, fix that first, then run
`rocm diagnose --distro` again. If it answers at once, the time went into
starting the distribution: run the `echo ok` command above once to start it, then
run `rocm diagnose --distro` again.

## What `rocm examine` Reports On WSL

`rocm examine` detects WSL cheaply and reports the following. The default text
report is short: the `Driver:` line and, when the driver is not ready, what is
missing. The full text report (`rocm examine --verbose`) shows a subset of the
list below, and four items appear only in `rocm examine --json`; they are marked
below. The names in backticks are the keys of the full text report.

- `wsl: true`
- WSL distro and version
- whether the release clears the supported floor (`--json` only)
- WSL major version, 1 or 2 (`--json` only)
- `/dev/dxg` presence
- `/usr/lib/wsl/lib/libdxcore.so` presence
- `librocdxg.so` presence, resolved across every ROCm install instead of
  assuming `/opt/rocm`, and counted as present when it is in a directory on
  `LD_LIBRARY_PATH` even if no ROCm install holds it (the `wsl_librocdxg` line
  stays `false` for such a library; `driver_status` and the `missing` detail
  treat it as found)
- `librocdxg` linker-cache visibility from `ldconfig -p`
- whether `librocdxg.so` is in a directory on `LD_LIBRARY_PATH`
  (`wsl_librocdxg_on_ld_library_path`). The loader searches that variable
  before the cache, so an install exported there is reachable without a cache
  entry
- whether `librocdxg.so` is in the same `lib` directory as a `libhsa-runtime64`
  (`wsl_librocdxg_beside_runtime`). The runtime opens `librocdxg.so` by name and
  searches its own directory (`$ORIGIN`; the wheel runtimes' `libhsa-runtime64.so.1`
  carries it as a `DT_RPATH`, per `readelf -d`), so a TheRock tarball under `/opt/rocm-<version>`,
  which keeps the two side by side and registers nothing with `ldconfig`, loads
  with neither the cache nor the variable. `driver_status` is
  `wsl_rocdxg_ready` when any of the three sources finds the library, and
  `wsl_rocdxg_missing` only when none does
- a managed wheel runtime whose own `librocdxg.so.1` its runtime does not load
  (`wsl_runtime_librocdxg` in the text form, `summary.unlinked_runtime_librocdxg`
  in `--json`; printed only when there is one). See
  [Wheel runtimes and the host librocdxg](#wheel-runtimes-and-the-host-librocdxg)
  later in this section
- the Windows host AMD driver version, when WSL interop can reach the host
  (`--json` only)
- whether `HSA_ENABLE_DXG_DETECTION` is set (`--json` only)
- managed TheRock runtime count and active default runtime

The driver, device-node, and group probes stay skipped, and `gpus` is empty on
WSL, even on a healthy host, because it describes the bare-metal view. In the
`--json` output, `has_amd_gpu` follows the GPU target the Windows side reports,
the same value behind the text report's "AMD GPU detected" line, so the two
forms agree. It says an AMD display adapter exists, not that ROCm can enumerate
it from inside the distro: `rocm_sees_gpu` under `wsl` answers that. `has_apu`
and `has_discrete_amd` stay `false`: the Windows side reports a gfx target, not
a listing that says whether the part is an APU or a discrete card, so
`has_amd_gpu: true` beside both `false` is the expected WSL shape.

### Wheel runtimes and the host librocdxg

A wheel runtime ships `librocdxg.so.1` beside `libhsa-runtime64`, but the
runtime opens `librocdxg.so`. The wheel does not ship that name, and a
`librocdxg.so` that is a link to a missing file counts as absent: the loader's
`open` fails on a broken link as on an absent file. Either way, the runtime
loads the host's copy.

A host `rocdxg-roct` older than the runtime expects then fails at first GPU use.
For example, ROCm 10.2 and 10.3 nightly runtimes fail against `rocdxg-roct`
1.2.2 with `undefined symbol: hsaKmtSetPersistingCacheSize`, then a segmentation
fault. Meanwhile `driver_status` still reads `wsl_rocdxg_ready`, which describes
the host's plumbing.

On WSL, wheel runtime installs and updates (`rocm install sdk`,
`rocm update --apply`) link `librocdxg.so` to the runtime's own copy. Tarballs
ship both names, and an adopted runtime is never linked. For a runtime installed
earlier, the `wsl_runtime_librocdxg` line names the
`ln -sfn librocdxg.so.1 <runtime lib>/librocdxg.so` command that does the same.
The `-fn` makes it also replace a dangling `librocdxg.so`.

The install replaces a dangling `librocdxg.so` atomically, and leaves alone a
`librocdxg.so` that resolves when it is checked. It checks the name again before
the replacement and refuses if the name resolves by then. A name that becomes a
working link between that final check and the rename is still replaced.

Detection and linking have these limits:

- The versioned name is the fixed `librocdxg.so.1`. A wheel whose soname
  changes is not detected or linked.
- A dangling `librocdxg.so` beside a runtime with no `librocdxg.so.1` is not
  detected.
- A `librocdxg.so.1` that is itself dangling or a link loop is not listed or
  linked either, and is deliberately not reported (nothing valid to link to).

The mechanism (the unversioned open skipping the runtime's directory and landing
on `/opt/rocm/lib`) was observed with `LD_DEBUG=libs` on the 10.2 nightly. Which
component requests `hsaKmtSetPersistingCacheSize` is not identified.

The line is a pointer, not a verdict: it appears for every such runtime,
including ones that work with the host's copy, because the files alone do not
say which symbols the runtime needs.

## How `rocm serve` finds the GPU on WSL

On WSL `rocm serve` does not look for `/dev/kfd`, which does not exist there.
Under the default `gpu_required` policy it asks the same question
`rocm examine` answers, whether the WSL GPU path is ready
(`driver_status: wsl_rocdxg_ready` in `rocm examine --verbose`): one usable device when it is, none when it
is not, with `HIP_VISIBLE_DEVICES` and `ROCR_VISIBLE_DEVICES` still applied on
top. `--gpu auto` therefore selects GPU 0 on a ready host.

When the path is not ready, `serve` refuses with `no usable AMD GPU detected`
before any engine is prepared. On WSL its advice is to run `rocm examine --verbose`,
check that `driver_status` is `wsl_rocdxg_ready`, and run `rocm diagnose` to see
what is missing.

A `librocdxg.so` that the loader finds through `LD_LIBRARY_PATH`, or beside the
runtime that opens it, counts as ready wherever it lives. A library in a
non-ROCm directory, such as a source build in your home directory, is counted
once its directory is on `LD_LIBRARY_PATH`. A TheRock tarball places the library
beside the runtime and needs nothing exported. For a library that sits alone,
export its `lib` directory in the shell that runs `rocm` (see
[What `rocm examine` Reports On WSL](#what-rocm-examine-reports-on-wsl)).

## Install UX Recommendations

`rocm install sdk` inside WSL should:

- default to a managed pip venv, same as native Linux and Windows
- avoid installing global WSL packages unless the user explicitly approves
- fail clearly when WSL GPU prerequisites are absent
- after install, validate `python -m rocm_sdk version`,
  `python -m rocm_sdk targets`, runtime library discovery through
  `rocm_sdk.find_libraries`, and at least one HIP-visible GPU probe when
  ROCDXG is ready

`rocm setup` in WSL should offer a staged plan:

1. Verify WSL/DXCore.
2. Explain missing ROCDXG if absent.
3. Ask before any `sudo apt install` or `sudo make install`.
4. Install TheRock into a managed venv.
5. Install a serving engine (Lemonade or vLLM).
6. Run a tiny GPU smoke test with CPU fallback disabled.

## Non-Destructive Tests

Safe tests that do not mutate global WSL state:

- `rocm diagnose --json`
- `rocm diagnose --distro <name>` from the Windows host
- `cargo test -p rocm-core wsl` for the catalog's own tests
- `rocm install sdk --channel release --format wheel --dry-run` inside WSL with
  isolated `ROCM_CLI_*` directories

Gated tests that require explicit opt-in because they may download packages or
need `sudo`:

- install ROCDXG `.deb`
- build ROCDXG from source
- install TheRock wheels into a fresh managed WSL venv
- install a serving engine (Lemonade or vLLM)
- run tiny inference on GPU
