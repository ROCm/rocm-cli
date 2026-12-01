<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# Capability-tagged scenarios name their OS

Part of the [testing guide](../testing.md).

A capability tag (`@requires-gpu`, `@requires-engine:<e>`, `@requires-docker`
and the rest) asks what the host has, not which OS it runs, so the Windows GPU
lane runs every `@requires-gpu` scenario. A scenario whose premise exists on
one OS only also carries `@requires-os:<os>`, or `@requires-wsl` where the
premise is WSL2 itself. `@requires-os:linux` still admits WSL2, which reports
itself as Linux, so add `@requires-bare-metal` too when WSL2 lacks the
interface. examine-17 is the case that prompted this: its step reads the KFD
topology, found none on the Windows lane, and passed without asserting
anything.

[platform_tags.rs](../../tests/e2e-cucumber/tests/platform_tags.rs) reads the
`.feature` files the e2e harness reads by default (every `*.feature` under
`tests/e2e-cucumber/features/`, recursively, extension in any case), expands
Scenario Outlines the way cucumber does, and parses each scenario's tags with
the harness's own `ScenarioDecl::from_tags`. A capability tag there is any
`@requires-*` tag `ScenarioDecl` reads except `@requires-os:<os>` and
`@requires-wsl`, the two that decide the OS. It fails on:

- a capability-tagged scenario with neither OS-deciding tag whose `@id` is not
  in its `ALLOWED_ANY_OS` list, including one with no `@id` at all
- two scenarios with the same `@id`
- a tag `ScenarioDecl` reads on a `Feature:` or `Rule:` line, which it never
  sees there: the harness builds each scenario's `ScenarioDecl` from that
  scenario's own tags. Other tags there are not reported, since cucumber's own
  runner reads Feature and Rule tags for `@serial`, `@retry` and `--tags`
- finding no `.feature` file, or no scenario, which would leave every other
  check passing over nothing
- an `ALLOWED_ANY_OS` entry that is listed twice, has an empty reason, names no
  scenario, names one with no capability tag, or names one whose tags already
  decide its OS

Each entry's reason says why the scenario's steps hold on every OS a lane runs
it on. The guard checks only that the OS is decided: whether a Linux scenario
also needs `@requires-bare-metal` is left to review, and it pins that tag only
on examine-17. Run it on its own with:

```bash
cargo test -p e2e-cucumber --test platform_tags
```

It reads tags, not steps, so whether an entry's reason is still true is a
review question: a step that starts reading something only one OS has turns
its entry wrong without failing anything here. Where it runs: the
`windows-debug` job runs `cargo test --workspace --all-targets` on every pull
request that changes Rust or a `.feature` file, both of which its `heavy` path
filter matches, so a tag-only edit is checked there. The Linux `test` job
(`Test (affected crates)`) runs it whenever `cargo xtask affected` selects
`e2e-cucumber`, which any change under `tests/e2e-cucumber/` does, a `.feature`
file included, since that path also passes the job's `rust` path filter. The
pre-push hook does not run `e2e-cucumber`'s tests.
