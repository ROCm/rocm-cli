<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Review instructions for rocm-cli

The repository's contribution and review rules are in `AGENTS.md` at the repository root; apply them when reviewing. The one rule below is repeated because it needs a search the diff does not show.

## Reuse before adding

- When a diff adds a helper function (formatting, parsing, endpoint or path handling, a file or HTTP utility), look for an existing one that does the same job: in the same crate, in `crates/rocm-core`, in `crates/rocm-engine-protocol`, and among the shared components that `AGENTS.md` section 6 says to reuse (see the overview in `docs/architecture.md` and the modules' `//!` docs).
- Report an existing equivalent as a finding and name where it lives. A repository check fails the verbatim copies it can see; the module doc of `xtask/src/duplicate_helpers.rs` says which, and lists what it cannot see. The value of this search is in that remainder.
- A helper that a second module or crate needs belongs in the lowest crate both callers may depend on, normally `crates/rocm-core`. Where the layering rules in `AGENTS.md` section 6 keep a crate from depending on `rocm-core`, a copy is allowed when a comment says why and a test holds it equal to the original.
- Do not ask for a shared helper where the code is used in one place only.
