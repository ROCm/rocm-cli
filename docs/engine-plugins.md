<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Engine Plugins

The first-party engines are compiled into `rocm` and run in-process (see
[architecture.md](architecture.md)). No `rocm-engine-<engine>` binary is packaged or
installed today (see "Shipped Binaries" in [MANIFEST.md](../MANIFEST.md)).

The engine code still looks for an optional external adapter, an executable named
`rocm-engine-<engine>` (`.exe` on Windows), in `<data_dir>/engines/plugins`, then
`<data_dir>/engines`, and then beside the `rocm` binary. The first directory
is the preferred location for external adapters: when the same adapter name is
found in both data-dir directories, the one in `<data_dir>/engines/plugins`
wins, and the copy beside the `rocm` binary is used only when neither data-dir
directory has one. No `rocm` command installs one there, so this applies only
to an adapter someone built and placed. `rocm engines
list` shows the data-dir directories for the current host. They are owned by
`engine_plugin_dirs` in [paths.rs](../crates/rocm-core/src/paths.rs), and the
sibling lookup by [binary_paths.rs](../crates/rocm-core/src/binary_paths.rs).

The engine-selecting commands accept only the built-in engines listed in
`SUPPORTED_ENGINES` in [cli.rs](../apps/rocm/src/cli.rs). An external adapter
cannot be selected by name from the CLI while the engine set is limited to the
built-ins.

GPU-required adapters fail explicitly where they are not supported, such as
`vllm` and `aim` on native Windows, instead of selecting a CPU fallback.

## The stdio protocol contract

An adapter run as `rocm-engine-<engine> stdio` reads one JSON request envelope
on stdin and writes one JSON response envelope on stdout. Version compatibility
and when to raise the version are owned by
[protocol_version.rs](../crates/rocm-engine-protocol/src/protocol_version.rs);
the client rules, including the capabilities check before `install` and
`launch`, are owned by
[stdio_client.rs](../crates/rocm-engine-protocol/src/stdio_client.rs). Why
`stop` is left out of that check is documented on `requires_protocol_handshake`
in [lib.rs](../crates/rocm-engine-protocol/src/lib.rs).

An adapter's request and response envelopes are `EngineRequestEnvelope` and
`EngineResponseEnvelope` in [lib.rs](../crates/rocm-engine-protocol/src/lib.rs);
`answer_engine_request` in
[protocol_version.rs](../crates/rocm-engine-protocol/src/protocol_version.rs)
documents how a request is answered.

An adapter writes only its answer to stdout and its logs and progress to
stderr; the rule is stated in the module documentation of
[stdio_client.rs](../crates/rocm-engine-protocol/src/stdio_client.rs).

## Lemonade backend alignment on engine install

Lemonade pins which ROCm SDK version its `llamacpp:rocm` backend downloads.
`rocm engines install lemonade` tries to rewrite that pin to the active ROCm
SDK, so the backend is paired with the SDK in use. An attempt that cannot be
verified against the installed backend's shared libraries is reverted rather
than kept.

- [backend_alignment.rs](../engines/lemonade/src/backend_alignment.rs) owns
  when the alignment is attempted or skipped
  (`prepare_llamacpp_backend_for_active_rocm`), which builds it tries and why
  the newest release alone is not used (`newest_llamacpp_tag_with_asset`), and
  the known limitation of a backend left under a `.pre-alignment` name
  (`install_pinned_backend_or_restore_packaged_pins`).
- [alignment_record.rs](../engines/lemonade/src/alignment_record.rs) owns the
  record of a failed alignment and how long it suppresses a retry
  (`ALIGNMENT_FAILURE_RECORD`, `ALIGNMENT_RETRY_AFTER`).
- The newest-build fallback is a moving target, not a pin: which llama.cpp
  build it installs depends on when the install ran.
- `ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT` opts out, for a hand-edited
  `backend_versions.json`; it also skips the pin recovery. It is described for
  users in [environment-variables.md](rocm-docs/environment-variables.md).

## Lemonade backend test run

The alignment only establishes that the backend's libraries resolve. A backend
whose libraries all resolve can still die the instant it starts, so the
selected `llama-server` is run briefly before it is trusted, by
`rocm engines install lemonade` and by `rocm serve`. The run, and why it also
refuses a backend that lists no GPU device, are owned by
[backend_probe.rs](../engines/lemonade/src/backend_probe.rs).

This is a new way for an install that previously succeeded to fail: a backend
that is installed and reported as installed is refused when it will not run.
`rocm serve` records the outcome as `backend_state` and `backend_test_run` in
the service state; `record_backend_test_run` in
[lib.rs](../engines/lemonade/src/lib.rs) owns the states. The opt-out is
`ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN`
([environment-variables.md](rocm-docs/environment-variables.md)). It repairs
nothing: the failure moves back to a readiness wait.

## Lemonade and the active ROCm SDK

Lemonade's `llamacpp:rocm` backend install downloads a ROCm runtime of its own
unless it accepts a ROCm root. The engine points `ROCM_PATH` at the managed SDK
so Lemonade can reuse it when its version matches the backend's pin. How the SDK is offered on each OS is
owned by [sdk_root.rs](../engines/lemonade/src/sdk_root.rs). The Windows
`lemond` start that logs its output is deliberately not given the SDK; the
reason is documented on `without_sdk_vars` in
[process.rs](../engines/lemonade/src/process.rs).

## Pinned runtime versions

The versions of the third-party runtimes rocm-cli downloads are pinned in
[runtime-deps.toml](../runtime-deps.toml), whose header owns the single-source
rule and what a bump also records. A Lemonade bump records its archive digests
and the host library needs of its Linux `lemond` in
[install.rs](../engines/lemonade/src/install.rs). `cargo xtask bump-pins`
records all of that when a newer stable release exists and checks that the
pinned release's archives still resolve; the
[lemonade-pin-bump](../.github/workflows/lemonade-pin-bump.yml) workflow runs it
and opens the pull request.

A bump also means re-reading the `POST /api/v1/install` request and the
`progress`, `complete` and `error` events that
[backend_install.rs](../engines/lemonade/src/backend_install.rs) sends and
follows itself: nothing fails if a newer release changes them, so that stays
with the reviewer of the bump pull request.

## Installer policy

- `install.sh` and `install.ps1` do not touch external plugins under the
  rocm-cli data directory, and neither does upgrade.
- `rocm uninstall` removes the data directory by default. Use
  `rocm uninstall --keep-data --keep-config` to preserve external plugins,
  managed runtimes, service records, and model cache entries
  (`rocm uninstall --help` lists the flags).

No fallback engine is selected automatically. If an engine adapter is missing
or cannot satisfy the requested device policy, the command must fail until the
requested engine is installed or the user explicitly selects a different one.
