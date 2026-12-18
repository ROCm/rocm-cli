<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

- [ ] If this PR fixes a bug, searched `tests/e2e-cucumber/expectations.toml` for the fixed ticket ID and removed/narrowed any now-stale xfail rows.
- [ ] If this PR adds a new subcommand or subsystem, its domain implementation lives in its own file per `docs/architecture.md` (the clap declaration in `cli.rs` and the dispatch wiring in `main.rs`/`lib.rs` are expected, not a violation).
- [ ] If this PR adds, renames or removes a production source file (or a `.rs` file under `xtask/src` or `tests/e2e-cucumber`), `docs/architecture.md` has the matching entry (`cargo xtask check-architecture-doc` fails otherwise), and the prose of any entry whose file changed role still describes it, which the check cannot verify.
- [ ] Every new or changed user-facing message is asserted together with the state it describes (AGENTS.md §3).
- [ ] Comments and doc lines this PR adds or changes that state how the code behaves were checked against that code (AGENTS.md §3).
- [ ] A fix, guard or hardening applied at one place was checked against the other sites that share its defect, and the PR text records the search (AGENTS.md §3).
- [ ] A helper function this PR adds was checked against existing ones first (AGENTS.md §6).
- [ ] A copy of another file's fact that this PR leaves wrong was deleted, or corrected here where it has to stay (AGENTS.md §5).
- [ ] Any existing scenario this PR moves out of an e2e run that gates a merge is justified as a deletion (AGENTS.md §8).
- [ ] Commits answering review feedback were diffed whole against the reviewed head and widen no documented option's meaning or what it authorizes (AGENTS.md §11).
- [ ] Every commit message on the branch describes its own commit and is still true at the branch head (AGENTS.md §5).
