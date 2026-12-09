<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Review instructions for rocm-cli

The repository's contribution and review rules are in `AGENTS.md` at the repository root; apply them when reviewing. This file repeats only the rule that review most often misses.

## Reuse before adding

- When a diff adds a helper function (formatting, parsing, endpoint or path handling, a file or HTTP utility), look for an existing one that does the same job: in the same crate, in `crates/rocm-core`, in `crates/rocm-engine-protocol`, and among the shared components that `AGENTS.md` section 6 lists.
- Report an existing equivalent as a finding, whether the new helper is a verbatim copy or a near-copy, and name where the existing one lives.
- A helper that a second module or crate needs belongs in the lowest crate both callers may depend on, normally `crates/rocm-core`. The dashboard TUI (`crates/rocm-dash-tui`) may not depend on `rocm-core`, so a copy there is allowed when a comment says why and a test holds it equal to the original.
- Do not ask for a shared helper where the code is used in one place only.
