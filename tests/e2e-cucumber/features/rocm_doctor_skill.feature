Feature: The ROCm Doctor skill's instructions match the CLI they drive

  # `skills/rocm-doctor/` is a published skill this repo is the source of truth
  # for; the amd/skills catalog vendors it from here. The skill owns no probe, no
  # catalog and no fixes — all of that ships inside the `rocm` binary, and the
  # skill holds no copy of the catalog: it asks the CLI at run time. What it DOES
  # own is a contract about what a diagnosis carries and which trackers it
  # routes to, and the scenarios here hold those claims to the CLI.
  #
  # The catalog is authoritative in `crates/rocm-core`. When one of these fails,
  # the CLI is right and the document is what changes: `reference.md`,
  # `SKILL.md` for skill-04, or for skill-05 the eval replay, which
  # `cargo xtask eval-fixtures` records again.
  #
  # Scope is deliberately narrow: EVERY scenario here compares the CLI against
  # the published document, and nothing else belongs. Claims proven elsewhere
  # are not restated. `diagnose.feature` already owns the CLI's own behaviour —
  # that a fix meant for another OS is declined without changing anything
  # (`@id:diagnose-fix-inapplicable-here-is-declined-not-attempted`), that the
  # catalog listing is complete against an in-test list
  # (`@id:diagnose-fix-catalog-is-complete`), and that a report says plainly whether a
  # cause was established (`@id:diagnose-json-states-when-nothing-matched`).
  # The exit-code and confirm-before-mutating contract is unit tested in
  # `crates/rocm-core/src/fix/runners.rs`, where a declined consent or a failed write
  # can be driven directly.
  #
  # The distinction that earns this feature its place: those tests compare the
  # CLI against expectations written in the test suite, so they catch the CLI
  # drifting. Only these scenarios catch the DOCUMENT drifting, because only
  # here is a published document itself the expected value: `reference.md`,
  # for skill-04 the contract number that `SKILL.md` declares, and for skill-05
  # the replay the skill's evals grade an agent against.
  #
  # Every scenario changes nothing: no GPU, no serve, no download, no mutation.
  # Skills 01 to 04 are queries that run on the blocking mock lane with no
  # capability tags. skill-05 runs `rocm fix` itself, against stand-in helpers,
  # and only on bare-metal Linux, where that fix applies; its comment says why.

  @id:skill-diagnosis-matches-what-the-skill-documents
  Scenario: skill-01 - A diagnosis carries everything the skill tells an agent to read
    Given the ROCm Doctor skill as it is published
    And a user who reports a recognised ROCm failure
    When an agent asks the CLI to diagnose that report for tooling
    Then the diagnosis carries every field the skill names
    And its confidence thresholds are the ones the skill reasons about

  @id:skill-examine-verdicts-are-documented
  Scenario: skill-02 - Inspecting the machine returns a verdict the skill documents
    Given the ROCm Doctor skill as it is published
    When an agent inspects the machine for tooling
    Then the inspection succeeds whatever it finds
    And its verdict is one the skill documents

  # When nothing matched, the skill sends the user upstream. That is only
  # followable if the address the CLI hands over is one `reference.md`'s
  # Framework routing section lists, so this is the last claim in `reference.md`
  # that the binary can be held to.
  #
  # The scenario is about the ADDRESS, not about nothing having matched. Whether
  # a report goes unexplained is not a property this suite can hold still: the
  # catalog scores several checkers from host state alone, so a runner with (for
  # instance) amdgpu blacklisted explains the host whatever symptom it is given.
  # That half is pinned in `crates/rocm-core/src/diagnose.rs`, where the host can
  # be constructed instead of probed.
  @id:skill-escalation-target-matches-cli
  Scenario: skill-03 - The upstream tracker the CLI hands back is one the skill documents
    Given the ROCm Doctor skill as it is published
    And a user who reports a failure with no catalog keyword in it
    When an agent asks the CLI to diagnose that report for tooling
    Then the CLI routes the report to a tracker the skill documents

  # The one scenario here that reads `SKILL.md` for a claim of its own. Phase 0
  # tells an agent to stop when the installed CLI publishes a catalog contract
  # older than the one the skill requires, and that number has to sit in the
  # text the agent follows. A requirement ahead of the binary would make the
  # skill refuse every current CLI, so this holds the declared number to what
  # `rocm fix --json` really publishes. The two must be equal: the check has no
  # upper bound, so a CLI that publishes a higher number would pass Phase 0 even
  # though a raised contract means the catalog removed or changed something. The
  # scenario turns red at that bump, so the skill is read again first.
  #
  # Whether an agent obeys the stop is behaviour, not text. The skill's evals
  # grade it where they replay a recorded older CLI
  # (`rocm-older-cli-stops-before-diagnosing`), which needs a model run, so this
  # scenario holds only the declared number.
  @id:skill-required-contract-is-the-one-the-cli-publishes
  Scenario: skill-04 - The skill requires the same catalog contract that the CLI publishes
    Given the ROCm Doctor skill as it is published
    When a tool asks the CLI for its catalog in machine-readable form
    Then the contract the skill requires is the one the CLI publishes

  # The skill's evals grade an agent that reaches the apply step against a
  # replay of `rocm fix fix-4-render-group`: the preview, and the refusal an
  # agent's shell meets without `--yes`. The replay is generated from rocm-core
  # (`fix_preview_text`), whose unit test holds it to the runner's own lines;
  # this holds the committed replay to the real command, so the plan, the layout
  # around it, the refusal and the exit codes cannot drift from what the binary
  # prints. The replay leaves out the one line that names the user (`Will run:`),
  # so the comparison puts it back where the CLI prints it.
  #
  # The fix's helpers are stand-ins on a PATH that holds nothing else, so the
  # same `sudo usermod` line is printed on every host and nothing is changed
  # even if the CLI did run them. `fix-4-render-group` applies on bare-metal
  # Linux only, so the scenario runs there: on WSL2 the CLI refuses it as the
  # wrong platform before the runner prints anything. The rocm-core unit test
  # (`the_dry_run_replay_is_the_runner_output_without_its_will_run_line`) runs
  # on every lane.
  @id:skill-apply-replay-is-what-the-cli-prints @requires-os:linux @requires-bare-metal
  Scenario: skill-05 - The fix replies the skill's evals replay are what the CLI prints
    Given the fix the skill's evals replay an agent applying
    And a machine where carrying out that fix would only be recorded
    When an agent previews that fix and then asks for it without the user's agreement
    Then each reply the evals replay is what the CLI printed, less the line naming the user
    And the fix changed nothing
