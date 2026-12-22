<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Demo screencasts

The README embeds two terminal demos: **ROCm CLI**, a first-use journey, and
**ROCm Console**, a tour of the full-screen TUI with simulated telemetry. Both are
[VHS](https://github.com/charmbracelet/vhs) tapes in `docs/tapes/`, rendered in CI and
published to the orphan **`media`** branch; GIFs are never committed to source
branches. `cargo xtask demos` sets up the environment before VHS starts (see the
module doc of [demos.rs](../xtask/src/demos.rs)), and the
[demo-gifs workflow](../.github/workflows/demo-gifs.yml) renders and publishes.

The Console needs no ROCm hardware: `rocm dash --demo` marks its telemetry
**SIMULATED DATA**. `--chat-mock`, which `--help` does not list, gives it a
deterministic offline chat reply; a message containing "install the sdk" instead
surfaces the mock's tool-approval prompt (`MockAgentClient` in
[clients.rs](../crates/rocm-dash-tui/src/agent/clients.rs)).

## Regenerate

Install VHS and its runtime dependencies (`ttyd`, `ffmpeg`, and Chrome), then
run from the repository root:

```bash
# Render both demos, building the binaries first.
cargo xtask demos

# Render one demo.
cargo xtask demos cli
cargo xtask demos console

# Reuse release binaries already present in target/release.
cargo xtask demos --skip-build
```

Set `ROCM_BIN_DIR` to use binaries from another directory. `ROCM_DEMO_MODEL`
changes the model the mock service advertises; the CLI tape's `--model`
argument must match it (both default to the same identifier), so override
them together if you change one.

Running `rocm-demo-env` directly (instead of through `cargo xtask demos`) skips
the wrapper's `ROCM_MOCK_CHAT_REPLY` export, so the mock server's chat replies
fall back to a generic test stub; set `ROCM_MOCK_CHAT_REPLY` yourself for a
realistic chat response.

> [!NOTE]
> Browser-backed VHS GIF rendering can hang under WSL2. On WSL2, run the Rust
> tests and command-level checks locally, then use the `demo-gifs` GitHub Actions
> workflow for the actual GIF render.

## Add or change a demo

1. Keep each tape a pure command/key sequence; put environment orchestration in
   `xtask/src/demos.rs`.
2. When adding a new tape, add its name to the `DEMOS` list in that module.
3. Reference the published GIF as
   `https://raw.githubusercontent.com/ROCm/rocm-cli/media/<name>.gif`.
4. Verify the story without relying on GPU hardware, model downloads, or
   non-loopback services.

## Stale README image

GitHub proxies README images through a cache; append a release-based query
parameter if a regenerated image appears stale.
