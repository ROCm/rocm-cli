<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Engine Plugins

rocm-cli discovers serving engine adapters as executable files.

Search order:

1. `<data_dir>/engines/plugins`
2. `<data_dir>/engines`
3. Packaged sibling binaries installed beside `rocm`

The first directory is the preferred location for external adapters. Use a
binary name in the form `rocm-engine-<engine>` on Linux/WSL and
`rocm-engine-<engine>.exe` on Windows.

Packaged first-party adapters are `lemonade`, `vllm`, and `aim`. Linux/WSL-only
ROCm GPU adapters (such as `vllm` and `aim`) fail explicitly on native Windows
instead of selecting a CPU fallback.

The engine-selecting commands (`rocm serve --engine`, `rocm engines
install`/`shell`, `rocm config set-engine`/`set-default-engine`) currently accept
only the built-in `lemonade`, `vllm`, and `aim` engines. Discovery still lists
external plugins under the search directories above, but selecting one by name
from the CLI is not supported while the engine set is limited to the built-ins.

The `lemonade` adapter uses Lemonade embeddable and prefers Lemonade's
`llamacpp:rocm` backend, falling back to `llamacpp:vulkan` when ROCm is
unsupported. rocm-cli does not use a CPU fallback for this path.

## The stdio protocol contract

An adapter run as `rocm-engine-<engine> stdio` (and `rocm __engine-stdio
<engine>`, which serves the built-in ones) reads one JSON request envelope on
stdin, to its end, and writes one JSON response envelope on stdout. The client
that sends it is [`stdio_client.rs`](../crates/rocm-engine-protocol/src/stdio_client.rs),
shared by `rocm` and `rocmd`; the version rule is in
[`protocol_version.rs`](../crates/rocm-engine-protocol/src/protocol_version.rs).

**Every envelope names its protocol.** Requests and responses carry
`protocol_version`, the `MAJOR.MINOR.PATCH` version of the engine protocol the
side that wrote it speaks (`ENGINE_PROTOCOL_VERSION`, `0.1.0` today; `rocm
examine --verbose` prints it as `protocol:`). `0.1.0` is the baseline: the release that
introduced the field speaks the same format as the messages written before it.
So an envelope without the field is read as `0.1.0`, and an adapter or a daemon
from an earlier release keeps working with this one.

**Compatibility is the caret rule.** While the major is `0`, two versions are
compatible when their major and minor match (`0.1.0` and `0.1.9` are, `0.1.0`
and `0.2.0` are not); from `1.0.0` on, when their major matches. The patch never
decides. A version must be three dot-separated plain decimal numbers, each
without a leading zero (`0` itself aside) and fitting in 64 bits; anything else
is unreadable and incompatible with everything.

**When the version is raised.**

- An addition an older peer can ignore (a new optional field, a new method
  that only an engine ever offers) raises the patch.
- A new method a client may send raises the minor while the major is `0`, and
  the major after that, because an older engine cannot decode it. The exception
  is a method the client sends only to engines whose capabilities say they have
  it.
- A removal or a type change (a field dropped, renamed, made required or given
  another type) raises the minor while the major is `0`, and the major after
  that.

**What each side does with a mismatch.**

- An adapter reads the request's version before anything else in it, its method
  included. A request it cannot serve, including one whose `protocol_version`
  is present and neither a string nor `null`, gets an error envelope with code
  `incompatible_protocol`, whatever its method, and nothing else happens. A
  `protocol_version` of `null` is read like a missing one, as `0.1.0`. A
  request in a protocol it can serve that names a method it does not have gets
  `unknown_method`, and input that is not a request envelope (including JSON
  that is not an object) gets `invalid_request`. Each of these is an answer on
  stdout. Input that is not valid UTF-8 is not read as a request: the adapter
  exits with an error and prints no answer. An answer whose payload cannot be
  serialized is replaced by an error envelope with code
  `response_serialization_failed`.
- The client checks a response's version before anything else in it, `ok`
  and the shape of the rest included, whenever stdout is a single JSON object.
  An answer in a protocol it cannot use is an error that names both versions,
  even when it reports success or does not otherwise decode.
- Before an `install` or a `launch`, the requests that install or start
  something, the client first sends `capabilities` (with an empty object as its
  payload) through the same path, on the same environment minus the request
  for progress, and checks the version of that answer. The `install` or
  `launch` is sent only when that answer is in a compatible protocol and is not
  an error; otherwise the error says the request was not sent and why (the
  engine's version, or the reason its capabilities could not be read). Nothing
  is cached: each such request checks again. The check is made by the shared
  client, for an engine binary it runs: `rocm` answers its built-in engines in
  its own process, with no check, and no shipped command sends an install or
  launch to an engine outside it today. The other methods are sent as they are
  and only their answer is checked. `stop` is one of them on purpose: it starts
  no extra child for a check first, so a stop is never held behind one. An
  adapter that checks the version refuses a `stop` made for a protocol it
  cannot serve, before reading its payload. An adapter from before the field
  ignores the version and acts on the `stop`; its answer names no version and
  reads as `0.1.0`, so the client accepts it while this release's protocol is
  `0.1.x` and refuses it once the protocol is past that. When the daemon stops
  a server and the engine's answer is refused, the report carries that error
  as the engine's result; the daemon
  still signals the server's recorded processes itself, so for a `vllm` server
  the stop completes, while for an `aim` server, whose stop only the engine can
  confirm, it is left unconfirmed.

**Stdout holds only the answer.** The whole of stdout must parse as one
response envelope, a JSON object, pretty-printed over many lines or not. Anything else there,
such as a log line before the answer, makes the answer unreadable, and the
error says so, quoting the other output (or, when there is no answer at all,
the start of stdout). The rule for an adapter is to write its logs and progress
to stderr, which the client collects and shows when a request fails. The
first-party adapters do not hold it everywhere yet. Known cases where a child
process they start can write to the adapter's stdout:

- `aim` runs `docker pull` with inherited stdout when it starts a container.
- `lemonade`, when it is given no log file, lets the Lemonade server it starts,
  the Lemonade CLI it runs to pull or load a model, and a packaged `llama-server`
  it runs directly on a GGUF file inherit stdout. Its llama.cpp backend install
  is an HTTP request to that server, and the progress it prints goes to stderr.
- `vllm` leaves the server's stdout inherited when it is given no log file.

These are known and not yet changed.

## Lemonade backend alignment on engine install

Lemonade's `resources/backend_versions.json` pins which ROCm SDK version its
`llamacpp:rocm` backend downloads. On Linux/WSL and Windows, `rocm engines
install lemonade` attempts to rewrite that pin to match the active ROCm SDK so
the backend it installs is paired with the SDK actually in use, rather than
whatever version Lemonade shipped pinned to. The attempt is skipped outright
on any other OS, where no mechanism exists to verify whether a backend
actually resolves its ROCm libraries, left alone when the active SDK reports
a nightly version rather than a plain `X.Y.Z` the alignment can match against
(or no active SDK version can be determined at all, or Lemonade's packaged
pin can't be read), skipped when the pin already matches the active version,
skipped while an earlier attempt for the same versions is recorded as failed
(see the paragraph on remembered failures below), and skipped on a host where
Lemonade would select `llamacpp:vulkan` instead of `llamacpp:rocm` regardless
(WSL2 being the documented case, and also the fallback if that probe itself
fails), since no rewrite can make an unsupported ROCm build resolve there.

Before it downloads anything, the rewrite lists the 30 newest
`lemonade-sdk/llama.cpp` releases on GitHub (an unauthenticated
`api.github.com` call, subject to GitHub's public rate limit) to learn which
builds ship the archive for the active ROCm version, so it does not download
an archive that is not there (each such download would 404 and be retried).

The rewrite tries two builds in order. The first keeps Lemonade's own pinned
llama.cpp release and just repoints it at the active ROCm version — a
deliberate, reproducible pin. It is skipped when GitHub shows that release
ships no archive for the active ROCm version: from the listing, or, since
Lemonade's pin is usually older than the 30 newest releases, from one more
`api.github.com` call for the release with that tag (no such release counts as
no archive). It is still attempted when neither the listing nor that call can be
fetched. If that attempt fails to resolve against the
installed backend's shared libraries — for example because that release never
shipped an asset for the active ROCm version — the second installs the
most recently published listed release that ships the llama.cpp archive for the active
ROCm version's `major.minor` on this platform
(`llama-<tag>-bin-ubuntu-rocm-<major.minor>-x64.tar.gz` on Linux,
`llama-<tag>-bin-win-rocm-<major.minor>-x64.zip` on Windows). The newest
release alone is not used, because a release can be published without its
ROCm archives. The second attempt is skipped when none of the 30 ships that
archive, when the listing cannot be fetched, and when the build it finds is the
one Lemonade already pins (the first attempt tried that build). When the first
attempt is skipped and the second has no build either, because upstream has not
published an archive for that ROCm version yet, no backend is downloaded for the
alignment: a warning says so, `backend_versions.json` is left as it is, and the
backend Lemonade pins installs as it would without alignment. The pin follows the
SDK on a later install once a build ships. That second
build is a moving target, not a pin: which llama.cpp commit actually gets
installed depends on when the install ran, and the version installed is not
recorded anywhere `rocm examine`/`rocm version` report. An attempt that cannot
be verified against the installed backend's shared libraries reverts to whichever version
was pinned before the attempt — the packaged pin on a fresh install or after
`--reinstall`, but whatever alignment last wrote otherwise — rather than
being kept.

A failed alignment is remembered so that it is not repeated on every install.
The revert puts back a pin that still differs from the active ROCm version, so
without that every later `rocm engines install lemonade`, and every `rocm serve`
that installs Lemonade, would download both builds and force-reinstall the
pinned backend again. When the revert's install succeeds, the attempt (the
active ROCm version, the pins it started from, the llama.cpp builds tried and
the Lemonade version) is recorded in
`.rocm-cli-alignment-failed.json` in the Lemonade runtime tree. For the next 24
hours an install for the same active ROCm version, pin and Lemonade version
does not attempt the alignment: it installs the backend already
pinned without forcing a reinstall, so a backend already installed is reused,
and prints a line saying the alignment could not be done, when it failed, and
how many hours from now an install tries it again (nothing retries on its own).
If preparing that pinned backend fails (which can happen before anything is
installed, for example when `lemond` does not start), the error says so and that
the alignment was skipped because of the earlier failure, and says that `rocm
engines install lemonade --reinstall` re-extracts the runtime tree without the
record, so it tries the alignment again (downloading the backend again); the
line it adds says only what that command does, not that it fixes the error
beneath. Run at any time, the same command tries the alignment again at once.
A different active ROCm version, a new
Lemonade version (which also re-extracts the tree), or a record 24 hours old or
older (or dated in the future) runs the alignment as before, and an
alignment that succeeds removes the record. The record is consulted only when an
install could align: not with the opt-out set, on an unsupported platform, with
no active ROCm version or an unreadable pin, or when the pin already equals the
active ROCm version, all of which leave it untouched and say nothing about it.
Past those checks, and before the backend probe starts `lemond`, a record that
applies skips the alignment, and one that cannot be read is removed with a
warning; if it cannot be removed either, the warning says so and names `rocm
engines install lemonade --reinstall`, which removes it. A record that cannot be
written leaves the next install to try again, also with a warning. Setting
`ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT` neither reads nor changes the
record. The record does not note the rocm-cli version, so upgrading rocm-cli
does not clear it: it still expires after 24 hours, and `--reinstall` clears it
sooner.

A pin an earlier alignment kept can go stale: the llama.cpp or TheRock build it
names may later be withdrawn upstream. When the pin already equals the active
ROCm version the install does not attempt another alignment, so if installing
that pinned backend fails, `rocm engines install lemonade` restores the two pins
alignment writes (`therock.version` and `llamacpp.rocm-stable`) in
`resources/backend_versions.json` from the embeddable archive it was extracted
from (digest-verified; the file is rewritten atomically and every other entry
in it is kept) and installs once more against Lemonade's own pins, printing a
warning that says so. This changes what a plain install does: it can rewrite
those two pins and replace the selected backend, where it used to report the
failure and leave both alone.

The restore never downloads. It reads the cached copy of the embeddable archive
that the same install verified a moment earlier (under `downloads/` next to the
runtime tree). If that copy is gone or no longer matches its digest, the restore
is skipped, a warning says why, and the original install error is reported. The
same applies when the pin file exists but cannot be read (it is left as it is,
never treated as absent), when the pins already hold the packaged values, when the
install failed after Lemonade had said it was complete (a second request for the
same backend can be answered as done from the runtime already in place), or when
the restore fails for any other reason: there is no second attempt and the
original install error is reported unchanged.

The retry is a forced reinstall of the selected backend into the shared tree.
Like alignment's own revert, it sets the existing ROCm backend directories aside
first and puts them back if the retry fails. The ROCm backend entries are listed
before the first attempt, and after a failed retry anything that was not in that
list (a partial build the failed attempts left) is removed once the directories
are back. Any install failure but one after Lemonade said it was complete starts
the restore, including a transient network or disk error, so when the second attempt fails too, its error is reported (the
first error is in the warning) and the previous `backend_versions.json` is put
back.

Known limitation, shared with alignment's own revert: between setting the
directories aside and putting them back, the working backend exists only under a
`.pre-alignment` name. If the process is killed in that window the directory
stays there and nothing recovers it automatically, because the runtime tree is
shared between processes and a leftover aside cannot be told from another
process's install in progress. Run `rocm engines install lemonade --reinstall`
to rebuild the tree.

The previous `backend_versions.json` is held in memory only while the retry runs.
If the process is killed in that window the packaged pins stay on disk and the
previous bytes are lost; the next install runs alignment against the packaged
pins again. The recovery applies only to the case above (the kept pin equals the
active ROCm version): with no active SDK, an unreadable pin file, or a failed
backend probe, the install uses what the file pins and does not restore.

Setting the variable below skips this recovery along with the alignment.

Set `ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT` to keep whatever
`backend_versions.json` already pins and skip the rewrite — any value works,
including an empty one, since the variable being set is the signal:

```bash
ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT=1 rocm engines install lemonade --yes
```

Use it if you have hand-edited `backend_versions.json` to pin a specific
version, matching that file's own documented use as a first-party
customization point. It does not change whether the SDK is offered to Lemonade
(next section); with the pin left where it is, the SDK is reused only when its
version matches that pin.

## Lemonade backend test run

The alignment above only establishes that the backend's libraries *resolve*
(`ldd` on Linux, a DLL search on Windows). Neither check runs the program, and
a backend whose libraries all resolve can still die the instant it starts —
Lemonade 11.5.1's packaged Vulkan `llama-server` did exactly that on Windows,
with `0xC0000005`, against a Visual C++ runtime older than the build needed.

So the selected `llama-server` is run twice and briefly before it is trusted,
once by `rocm engines install lemonade` after the backend is installed and
`lemond` has been stopped, and once by `rocm serve` after it has chosen a route
and before that route launches anything. The two runs are `--version`, which a
working server answers in milliseconds, and `--list-devices`, which also
answers whether the backend can see a GPU at all. Either run is given ten
seconds before it counts as stuck and is stopped.

**This is a new way for an install that previously succeeded to fail.** A
backend that is installed, whose libraries resolve, and that Lemonade is
willing to report as installed is now refused when it will not run: the
install stops with the binary it ran, the command, the exit code in decimal and
hexadecimal, and `apply with: rocm fix fix-27-llamacpp-backend-crash`, which
explains the usual causes. A backend a signal killed has no exit code, and the
refusal names the signal instead (`signal: 11 (SIGSEGV)`); everything else about
the message is the same. A backend that runs but lists no GPU device is also
refused, with no fix id — serving it would run the model on the CPU, which the
GPU-required policy does not allow — and points at `rocm examine` and
`rocm diagnose` instead. A backend with no `llama-server` to run at all is not
failed by either check: the router path serves through `lemond` and never
touches one.

`rocm serve` records what the run found in the service state, as
`backend_state` and `backend_test_run`, so a service that never reached `ready`
can be told apart from one whose backend was never checked. The four states are
`verified` (it ran and listed a GPU), `skipped` (the opt-out below), `unusable`
(it was run and would not serve), and `uncheckable` — the check itself could
not be carried out, a `TMPDIR` that is full or read-only being the case to
picture. The last is deliberately not `unusable`: the backend was never run, so
nothing is known about it, and the refusal says so and names no fix.

Set `ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN` to skip both runs — any value
works, including an empty one, since the variable being set is the signal:

```bash
ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN=1 rocm engines install lemonade --yes
```

Use it on a host where the run is wrong about a backend that does work. It
repairs nothing: the server that would not run is then started anyway, and the
failure moves back to where it was before this check existed — minutes later,
at a readiness wait, with no exit code in it. `rocm serve` records
`backend_state: skipped` rather than `verified` when it is set, so nothing
later reads the opt-out as a backend that passed.

## Lemonade and the active ROCm SDK

Lemonade's `llamacpp:rocm` backend install downloads a ROCm runtime of its own
(TheRock wheels, or a tarball where Python is not usable) unless
`BackendUtils::resolve_rocm_root` finds a ROCm root it accepts. It reads
`ROCM_PATH` first, takes a root with a HIP runtime library in it, and then
`has_matching_system_rocm_runtime` accepts that root when the root's version
file (`.info/version`, `share/rocm/version` or `version`) names the same
`major.minor` as `backend_versions.json`'s `therock.version`, or when the root
has no version file. The engine sets `ROCM_PATH` for every process it starts
for Lemonade (`lemonade_process_environment_vars` in
[process.rs](../engines/lemonade/src/process.rs)), except the Windows `lemond`
start that logs its output (see below), and the alignment above sets
the pin to the SDK's version, so the managed SDK is reused whenever the two
versions match. [sdk_root.rs](../engines/lemonade/src/sdk_root.rs) covers the
one part of the probe the SDK does not meet:

- On Windows the SDK root's `bin` holds `amdhip64_7.dll`, which the probe
  accepts, so `ROCM_PATH` is the SDK root itself for the install.
- On Linux the probe wants an unversioned `libamdhip64.so` in `lib` or `lib64`
  and the wheel layout has only `libamdhip64.so.7`. The engine stages
  `<data>/engines/lemonade/sdk-root/<digest of the SDK root>/` with
  `lib/libamdhip64.so` linking to the SDK's library and `.info/version` copied
  from the SDK, and sets `ROCM_PATH` to it. Nothing else is read from that
  folder: the libraries llama.cpp loads come from the SDK through the loader
  paths the engine sets (`LD_LIBRARY_PATH` on Linux, `PATH` on Windows).
- An SDK with no readable version file is not staged, because a root with none
  is accepted for any version. An SDK for which no root can be staged, or
  staging fails, leaves `ROCM_PATH` at the SDK root and Lemonade downloads its
  own runtime, as it did before.

A different `major.minor` is not reused: Lemonade downloads its own runtime
(measured on Linux with a 10.2.0 SDK against the 10.1 pin when the alignment
could not find a 10.2 llama.cpp build). Only the SDK's own `_rocm_sdk_core`
version file is read for the comparison, so a nightly SDK whose build string
carries a date suffix compares by what that file records (`10.1.0` for
`10.1.0a20260822`).

Since the check is Lemonade's, the engine does not duplicate it: the install
notice says the SDK is offered and what happens when its version does not
match, and the `[1/1]` or `[2/2]` in the backend install's progress lines shows
which happened.
On Windows the SDK's `amdhip64_7.dll` and `amd_comgr_3.dll` are not copied next
to Lemonade's server as Lemonade does for its own runtime, so the driver's
copies in `System32` load; the other libraries come from the SDK.

The Windows `lemond` start that logs its output, which is how `rocm serve`
starts the Lemonade server on the router route, is given `HIP_VISIBLE_DEVICES` and `LEMONADE_API_KEY` (it was
given no variables at all before) but not `ROCM_PATH` or the SDK's `PATH`
entries. With `ROCM_PATH` set, `lemond` 2026.44.1 took the SDK as its ROCm
runtime and refused to load a model from a runtime directory longer than the SDK
install allows (155 characters against a limit of 117 in the Windows end-to-end
job), which the same job did not hit without it. Until that limit is understood
the serving `lemond` runs with the parent's environment for the SDK, as it did
before; the install still offers the SDK as described above.

## Pinned runtime versions

The versions of the third-party runtimes rocm-cli downloads are pinned in
`runtime-deps.toml` at the repository root — one `[runtime.<name>]` table per
runtime. That file is the only place a runtime version is written down:
archive names, download URLs, and the dashboard's offline fallback are all
derived from it, so the tree cannot end up holding two different versions of
the same runtime. A Lemonade bump also records the new release's archive
digests (`EMBEDDABLE_LINUX_SHA256` and `EMBEDDABLE_WINDOWS_SHA256` in
[install.rs](../engines/lemonade/src/install.rs)): the downloaded archive is
checked against them, and a digest cannot be derived from the version. It also
re-reads what the new Linux `lemond` needs from the host, the newest `GLIBC_*`
and `OPENSSL_*` versions `objdump -T lemond` lists, into `LINUX_LEMOND_NEEDS`
beside those digests; a unit test fails until that record names the new Linux
archive. A bump also means re-reading the `POST /api/v1/install` request and the
`progress`, `complete` and `error` events that
[backend_install.rs](../engines/lemonade/src/backend_install.rs) sends and follows
itself: nothing fails if a newer release changes them. On Linux,
`rocm engines install lemonade` refuses a host whose glibc
or OpenSSL is older than that before downloading anything, and the engine
refuses to start that `lemond` on such a host
([host_libraries.rs](../engines/lemonade/src/host_libraries.rs)). For each
library that falls short, the message names the version needed and what the
host has: its version, read from the library the `ldconfig` cache lists, or
that the cache has no such library at all. A host with only OpenSSL 1.1 has no
`libssl.so.3`, so it reads that way. A host whose cache cannot be read, or
whose library does not parse, is not refused. A refused install says what it
left undone: "Nothing was downloaded." for a fresh install, or that the
Lemonade already installed there stays as it is. Because only the `ldconfig`
cache is read, a host that provides OpenSSL 3 or glibc outside it
(`LD_LIBRARY_PATH`, a Nix or Guix profile, a user prefix, a stale cache) is
refused although `lemond` could load there; setting
`ROCM_CLI_DISABLE_LEMONADE_HOST_LIBRARY_CHECK` (any value) turns both refusals
into a warning, and the refusal message names it. The pinned
Lemonade release needs glibc 2.38 and OpenSSL 3.0.0, which Ubuntu
24.04 meets; the `lemond` of 2026.45.3 and 2026.46.2 needs glibc 2.43 and
OpenSSL 3.2.0, which it does not, so the pin went from 2026.44.1 straight to
2026.47.1.

`rocm engines list` shows the exact plugin directories for the current host.
The same output is available in the TUI with `/engine`.

Installer policy:

- `install.sh` and `install.ps1` update only the rocm-cli binary install
  directory (its binaries, `.rocm-cli-manifest`, and the `.rocm-cli-path-edit`
  record of the `PATH` change they made) and that `PATH` change itself: a
  marked block in the login shell's profile, plus fish's `config.fish`
  when fish is installed, or the user `PATH` on Windows. When fish is
  installed, `install.sh` also writes the fish completion script to
  `completions/rocm.fish` in fish's config folder (`$XDG_CONFIG_HOME/fish`,
  else `~/.config/fish`), starting with a line naming the install folder, and
  records it, so `rocm uninstall` removes it with the binaries. Uninstall
  leaves a `rocm.fish` that does not start with that line for its own folder.
  The installer itself leaves an existing `rocm.fish` (or link) that does not
  start with that marker as it is, prints a note, and records nothing for it.
  A custom `ROCM_CLI_SHELL_PROFILE` replaces only the login shell's profile;
  fish's is still updated.
- External plugins under the rocm-cli data directory are not touched by
  install or upgrade.
- `rocm uninstall` removes the data directory by default. Use
  `rocm uninstall --keep-data --keep-config` when external plugins, managed
  runtimes, service records, or model cache entries should be preserved. On the
  default layout the configuration and data directories are the same
  directory, so both flags are needed.

No fallback engine is selected automatically. If an engine adapter is missing
or cannot satisfy the requested device policy, the command must fail until the
requested engine is installed or the user explicitly selects a different one.
