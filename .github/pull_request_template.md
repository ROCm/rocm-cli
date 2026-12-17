<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

- [ ] If this PR fixes a bug, searched `tests/e2e-cucumber/expectations.toml` for the fixed ticket ID and removed/narrowed any now-stale xfail rows.
- [ ] If this PR adds a new subcommand or subsystem, its domain implementation lives in its own file per `docs/architecture.md` (the clap declaration in `cli.rs` and the dispatch wiring in `main.rs`/`lib.rs` are expected, not a violation).
- [ ] If this PR adds, renames or removes a production source file (or a `.rs` file under `xtask/src` or `tests/e2e-cucumber`), `docs/architecture.md` has the matching entry (`cargo xtask check-architecture-doc` fails otherwise), and the prose of any entry whose file changed role still describes it, which the check cannot verify.
- [ ] Every new or changed user-facing message was read against the code path that runs after it, and its test asserts the resulting state — not only the wording — per AGENTS.md §3. Covers claims of an outcome, remediation advice naming a command, and promises that something will *not* happen.
- [ ] Comments and doc lines this PR adds or changes that state how the code behaves were checked against that code, and each that is the reason for a decision names the file and the function, constant or test that makes it true (AGENTS.md §3).
- [ ] If this PR applies a fix, guard or hardening at one place, it was checked against the other sites that share its defect, and the PR text names the search and what became of each site (AGENTS.md §3).
- [ ] If this PR adds a helper function, an existing one was searched for first in the same crate, `crates/rocm-core`, `crates/rocm-engine-protocol` and the shared components AGENTS.md §6 lists. A helper a second module or crate needs lives in the lowest crate both may depend on, and a copy that has to stay says why and is held equal to its original by a test (AGENTS.md §6).
- [ ] Every copy of an owned detail this PR touches was deleted or names its owner, and the PR adds no test whose only job is to hold one (AGENTS.md §5; §7 says which copies stay).
- [ ] Any existing scenario this PR moves out of an e2e run that gates a merge (for example by a tag) is justified as a deletion (AGENTS.md §8).
- [ ] Commits answering review feedback were diffed whole against the reviewed head and widen no documented user-facing option's meaning or authority (AGENTS.md §11).
- [ ] Every commit message on the branch describes what its own commit does in words still true at the branch head (AGENTS.md §5).
