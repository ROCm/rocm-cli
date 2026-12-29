Feature: Diagnosing failures and listing fixes

  # `rocm diagnose` matches a symptom string against a closed catalog of known
  # ROCm/PyTorch/llama.cpp failure modes, and `rocm fix` lists or previews the
  # remediations. Both are black-box and GPU-independent (no serve, no download,
  # no mutation), so every scenario here runs on the mock lane / per-PR tier.
  #
  # The catalog is platform-gated (linux, windows and wsl each select their own
  # entries), so these scenarios do NOT assert a specific fix-id — the top match
  # is environment-dependent. They assert the SHAPE of a diagnosis (a scored match
  # with an id and a plan) and the query/refusal contracts.
  #
  # These two used to carry @requires-bare-metal, because WSL2 ran no catalog at
  # all and so had no premise for a match. WSL2 has its own entries now, and the
  # symptom-keyword checks that were always valid there run too, so both hold on
  # every supported platform and the tag is gone.
  @id:diagnose-matches-known-symptom
  Scenario: diagnose-01 - Diagnosing a recognised failure reports a likely cause and a fix
    Given a user who hit a known ROCm failure
    When the user asks the CLI to diagnose that symptom
    Then the CLI reports a likely cause with a suggested fix
    And every reported cause comes with a command that applies it
    And every reported cause states its remediation flags

  @id:diagnose-always-offers-a-way-forward
  Scenario: diagnose-02 - Diagnosing any failure always gives the user a way to escalate
    Given a user who hit a failure the CLI does not recognise
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the CLI always points to somewhere the problem can be reported

  @id:diagnose-json-has-match-flag
  Scenario: diagnose-03 - A diagnosis is available in machine-readable form for tooling
    Given a user who hit a known ROCm failure
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the result is machine-readable and identifies the matched cause

  @id:diagnose-fix-lists-known-recipes
  Scenario: diagnose-04 - The user can see every fix the CLI knows how to apply
    When the user asks the CLI which fixes it offers
    Then the CLI lists the fixes it can apply
    And each fix indicates whether the CLI can apply it automatically
    And the listing explains what those indicators mean

  # This scenario exercises `rocm fix <id> --dry-run` (print_recipe's `Flags:`
  # line), not the `rocm diagnose` report itself -- see diagnose-01's "states
  # its remediation flags" step for the equivalent `flags:` line on that
  # surface.
  @id:diagnose-fix-dry-run-changes-nothing
  Scenario: diagnose-05 - Previewing a fix explains the change without making it
    Given a user who has chosen a known fix
    When the user previews that fix without applying it
    Then the CLI describes what the fix would change
    And nothing on the machine is changed
    And the preview states plainly that this fix is manual only

  @id:diagnose-fix-unknown-id-rejected
  Scenario: diagnose-06 - Asking for a fix the CLI does not know is refused clearly
    Given a user who names a fix the CLI does not offer
    When the user asks the CLI to apply that fix
    Then the CLI refuses and explains that the fix is not recognised

  # A diagnosis ranks causes `#1`, `#2`; reaching for that number here is the
  # natural mistake, and it used to get the same bare "unknown id" as a typo.
  @id:diagnose-fix-position-argument-rejected
  Scenario: diagnose-07 - Asking for a fix by its position in the diagnosis is corrected
    Given a user who refers to a cause by its position in the diagnosis
    When the user asks the CLI to apply that fix
    Then the CLI refuses and explains that a position is not a fix-id

  # The one gate standing between `rocm fix` and an edited machine, and until now
  # it had no end-to-end coverage. The scenario gives the CLI a home directory it
  # owns, so the file the fix would edit is one the scenario can read back: the
  # refusal must not depend on what is in the runner's dotfiles, and a regression
  # here must not be able to reach them.
  # Linux-only because the assertion is "the file is untouched": on Windows the
  # same recipe persists through `setx` into the user environment, which the
  # suite cannot plant or read back safely. The gate itself is shared code, so
  # this still guards it — just not the Windows persistence step.
  #
  # @requires-bare-metal on top of that: the scenario needs a fix that both
  # applies here AND reaches the consent gate, and only fix-9 does that on a host
  # with nothing installed. fix-9 does not apply on WSL2 — a single device with
  # no topology cannot have an iGPU/dGPU collision — so there the run stops at
  # the wrong-platform refusal before the gate is ever reached. That is designed
  # behaviour, not a bug, so it is a skip rather than an xfail. The gate is
  # shared code and stays covered by the mock and Linux GPU lanes.
  @id:diagnose-fix-requires-agreement-before-changing-anything @requires-os:linux @requires-bare-metal
  Scenario: diagnose-08 - A fix that changes the machine is not applied without agreement
    Given a user who has chosen a fix that would change the machine
    When the user asks the CLI to apply it without agreeing to the change
    Then the CLI refuses and explains that it needs agreement
    And the file the fix would have changed is untouched

  # The other half of diagnose-03, and the half every host can prove. A caller
  # cannot read "did anything match?" off the size of the list: every checker
  # that fires at all is reported, including ones scoring too low to act on,
  # and several open with a nonzero score for a situation that is merely
  # POTENTIALLY relevant — being in a container, having an APU beside a
  # discrete GPU. So a healthy machine hands back a non-empty list of things
  # that are not wrong with it. A caller treating that as a diagnosis proposes
  # a fix for a machine with nothing wrong, and never routes the user onward.
  @id:diagnose-json-states-when-nothing-matched
  Scenario: diagnose-09 - A tool is told plainly when no cause was established
    Given a user who hit a failure the CLI does not recognise
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the result states that no cause was established
    And the CLI always points to somewhere the problem can be reported

  # Host-agnostic on purpose: the scenario asks the CLI what it makes of this
  # platform and then holds it to the matching half of the contract. A caller
  # decides whether to diagnose at all from this verdict, and nothing pinned it
  # before — the suite only ever SKIPPED the bare-metal scenarios on WSL2, which
  # proves nothing about what gets reported there.
  #
  # Be precise about where each half runs, because the halves are not equal.
  # Every lane CI runs — mock, the GPU lanes, and the WSL2 lane on Strix Halo —
  # is a covered platform, so what CI proves is the covered half plus the
  # cross-check against the host report. Both of those can fail, which is the bar
  # an assertion has to clear to be worth writing. An earlier version of this
  # scenario returned early on a covered platform and asserted nothing at all.
  #
  # The uncovered half no longer means WSL2: that platform has its own entries
  # now. It means a host that is neither Linux, Windows nor WSL, which no lane
  # runs, so that half is exercised by the unit tests rather than here.
  @id:diagnose-states-whether-the-platform-is-covered
  Scenario: diagnose-10 - A platform the catalog does not cover says so and routes onward
    Given a user who hit a known ROCm failure
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the result says whether this platform is covered
    And a platform that is not covered is given no diagnosis
    And a platform that is covered gets a verdict that follows the evidence
    And the CLI always points to somewhere the problem can be reported

  # A fix that cannot run here is a different outcome from one that failed, and
  # from one the user declined — a caller that cannot tell them apart reports a
  # broken machine when the truth is "wrong operating system". The scenario
  # picks whichever catalog entry belongs to the OTHER platform, so it carries
  # the same weight on the Linux and Windows lanes.
  @id:diagnose-fix-inapplicable-here-is-declined-not-attempted
  Scenario: diagnose-11 - A fix meant for another operating system is declined, not attempted
    Given a user who has chosen a fix meant for a different operating system
    When the user asks the CLI to apply that fix
    Then the CLI declines because the fix does not apply to this machine
    And nothing on the machine is changed

  # diagnose-04 proves the listing works; this proves it is COMPLETE. Which
  # failure modes exist, and which of them the CLI will carry out itself, are
  # part of the published contract rather than private detail — so a mode added
  # or removed is a change to what callers were promised, and it should not be
  # possible to make it quietly. This is deliberately the brittle test that
  # breaks when the catalog changes; that break is the notification. Do not
  # loosen it.
  @id:diagnose-fix-catalog-is-complete
  Scenario: diagnose-12 - The CLI offers every fix its catalog documents
    When the user asks the CLI which fixes it offers
    Then every fix the catalog documents is listed
    And only the fixes the CLI can carry out itself are marked as such

  # This failure mode is reachable ONLY from the error text. The fact that
  # decides it is the torch version inside the managed runtime, which the host
  # examination does not read — so unlike every other entry there is no
  # structural signal to fall back on, and a symptom that does not score is a
  # symptom that gets the render-group false lead instead. That makes "the text
  # scores" the whole behaviour, which is why it is asserted directly here.
  #
  # The assertion is that the entry CLEARS the report's own threshold, not that
  # it ranks first: a runner with a real fault of its own (a blacklisted amdgpu)
  # legitimately scores higher for any symptom, so a ranking assertion would be
  # a test of the runner's health. Clearing the threshold comes from the keyword
  # alone and holds on every host.
  #
  # @requires-os:linux because the vLLM engine does not run on native Windows.
  # The checker is registered for linux and wsl, and it reads only the symptom
  # text, so the scenario holds on the WSL lane too. It is not tagged
  # @requires-bare-metal, which would skip it exactly where the WSL entry was
  # added. Following the diagnosis to the fix it named proves the recipe applies
  # on the host the report was produced on.
  @id:diagnose-recognises-the-engine-import-failure @requires-os:linux
  Scenario: diagnose-13 - A vLLM engine-startup import failure is recognised from its error text
    Given a user who hit the vLLM engine-startup import failure
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the CLI reports the engine-startup import failure as an established cause
    And the CLI can act on the fix named for the engine-startup import failure

  # Every other recipe in the catalog is a flat sequence for one shell. This one
  # is not: `rocm engines shell vllm` opens an INTERACTIVE subshell, the two
  # probes are meant to run inside it, and the reinstall replaces the very
  # environment that subshell is standing in, so it must not run there. The CLI
  # renders every command line with the same `$` prefix, so ordering alone said
  # none of that, and a user pasting the block wholesale was left depending on
  # terminal stdin buffering to land each line in the right shell. What the user
  # can observe is the printed plan, so that is what is asserted.
  #
  # Deliberately not OS-gated even though the fix applies on Linux and WSL only:
  # the plan is printed before the fix's own platform gate is reached, so the
  # text under test is identical on every lane and the Windows lane exercises it
  # too. The step therefore asserts the printed block and not the exit code,
  # which does differ (0 on Linux and WSL, where the fix applies, and 3 on
  # Windows, where it does not).
  @id:diagnose-fix-says-which-shell-each-step-runs-in
  Scenario: diagnose-14 - A fix whose steps span two shells says which shell each step runs in
    Given a user who has chosen the fix for the engine-startup import failure
    When the user previews that fix without applying it
    Then the printed plan says which shell each step runs in

  # diagnose-08/-11 cover the refusal branches (no agreement, wrong OS); this
  # covers the third failure shape a fix can hit -- an approved, applicable fix
  # whose underlying command itself fails (e.g. `usermod` exiting non-zero).
  # Until now that branch of `fix-4-render-group` had no e2e coverage: a
  # regression could move the explanation back to stdout, or off exit code 4,
  # while every other listed scenario kept passing. Linux-only because the
  # recipe itself is `applies_on: LINUX_ONLY`.
  #
  # @requires-bare-metal on top of that, same reasoning as diagnose-08:
  # `fix-4-render-group`'s `applies_on` does not include `wsl`, so on a WSL2
  # host the CLI refuses it as the wrong platform before ever invoking the
  # (faked) `usermod` — there is no command-failure branch to reach there.
  #
  # The Then step also holds the claim against the state: the stand-in records
  # that it was asked to add the user to the groups, and the success line is
  # absent, so "NOT changed" is said about a change that was attempted and
  # refused, not about one that never ran or quietly went through.
  @id:diagnose-fix-command-failure-reported-on-stderr @requires-os:linux @requires-bare-metal
  Scenario: diagnose-15 - A fix whose helper command fails explains why, on stderr, with exit code 4
    Given a user who has approved a fix whose helper command will fail
    When the user asks the CLI to apply the approved fix
    Then the CLI reports the command failure on stderr with exit code 4

  # diagnose-08 proves the non-interactive refusal (nothing is a terminal, so
  # `interactive_terminal()`, which needs stdin and stdout both, is false); this
  # proves the sibling branch on a real terminal — the CLI must print the
  # confirmation prompt, read the typed answer, and, on anything but y/yes,
  # decline the same way. That branch has no piped-stdin equivalent: a real TTY
  # is required to reach it at all, so this is the one scenario in the suite
  # driven through the pseudo-terminal harness instead of piped stdin.
  # Linux-only for the same reason diagnose-08 is: the recipe under test
  # (`fix-9-igpu-dgpu`) only appends a shell rc file on Linux.
  #
  # @requires-bare-metal for the same reason as diagnose-08: `fix-9-igpu-dgpu`
  # does not apply on WSL2 (no per-device topology to collide over there), so
  # the run stops at the wrong-platform refusal before the confirmation prompt
  # is ever printed.
  @id:diagnose-fix-interactive-decline-reported @requires-os:linux @requires-bare-metal
  Scenario: diagnose-16 - Declining the confirmation prompt on a real terminal is reported the same way
    Given a user who has chosen a fix that would change the machine
    When the user is asked interactively to apply it and types no
    Then the CLI declines on the terminal and explains that it needs agreement
    And the file the fix would have changed is untouched

  # WSL2 reaches the GPU through /dev/dxg and the Windows host driver, so the
  # bare-metal questions — render group, /dev/kfd, modprobe amdgpu — have no
  # answer there and any finding naming one would be a false positive. This is
  # the guard on the platform split; it is what makes covering WSL2 safe rather
  # than merely louder. @requires-os:linux would not express it: WSL2 is linux.
  @id:diagnose-wsl-never-reports-bare-metal-causes @requires-wsl
  Scenario: diagnose-17 - A WSL machine is never given a bare-metal cause
    Given a user who hit a known ROCm failure
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then no reported cause is one that only exists on bare-metal Linux
    And the result says this platform is covered

  # The remedies for a WSL GPU problem mostly live on the Windows host or install
  # packages with sudo, so none of them are ones the CLI carries out. A caller
  # that could not tell "explained" from "attempted" would report a changed
  # machine when nothing was touched.
  @id:diagnose-wsl-fix-is-explained-not-attempted @requires-wsl
  Scenario: diagnose-18 - A WSL remedy is explained rather than carried out
    Given a user who has chosen a WSL remedy that belongs on the Windows host
    When the user asks the CLI to apply that fix
    Then the CLI explains the remedy instead of carrying it out
    And nothing on the machine is changed

  # `rocm diagnose` can be pointed at another machine — a WSL distribution, from
  # the Windows host. The dangerous failure is not an error, it is a SILENT
  # fallback: reporting on the local machine when the user asked about a
  # different one hands them a verdict about the wrong host, and nothing in the
  # output says so. This holds everywhere, because "that machine is not reachable
  # from here" is as true on Linux, where there is no wsl.exe at all, as it is on
  # a Windows host that has no such distribution.
  @id:diagnose-unreachable-machine-is-refused-not-substituted
  Scenario: diagnose-19 - Asking about a machine that cannot be reached is refused, not substituted
    Given a user who asks to diagnose a machine that does not exist
    When the user asks the CLI to diagnose that machine
    Then the CLI refuses and explains that it could not reach that machine
    And no diagnosis of this machine is reported

  # diagnose-05 only proves the manual/zero-optional-flags wording, because
  # PREVIEW_FIX_ID (fix-1-arch) needs none of sudo/reboot/re-login. The
  # sudo+re-login combination only exists on a fix gated to bare-metal Linux
  # (fix-4-render-group), so it needs its own scenario.
  #
  # Unlike diagnose-14, this one IS OS-gated. `print_recipe` still runs before
  # the fix's own platform gate (see `apply` in fix.rs), but the Flags: line it
  # prints comes from the recipe's class on the *running* host's OS
  # (`print_recipe` hands `current_os()` to the plan builder, which asks
  # `FixRecipe::class_on_os`). "AUTO" only renders where `fix-4-render-group` is
  # actually `Auto` -- bare-metal Linux. Everywhere else (`applies_on` has no
  # other member) that lookup falls back to PRINT-ONLY, the generic "this
  # fix does not apply here" answer diagnose-11 already covers -- not a second,
  # platform-specific behaviour worth asserting under this scenario's name.
  #
  # The step still asserts only the printed Flags: text, never the exit code --
  # `fix-4-render-group` gates its own dry-run on host state ($USER,
  # `usermod`/`sudo` on PATH), so unlike PREVIEW_FIX_ID its exit code is not
  # guaranteed to be 0 even on Linux.
  @id:diagnose-fix-preview-states-required-flags @requires-os:linux @requires-bare-metal
  Scenario: diagnose-20 - Previewing a fix that needs sudo and a re-login says so, and that it's auto-applicable here
    Given a user who has chosen a fix that needs sudo and a re-login
    When the user previews that fix without applying it
    Then the preview states that the fix requires sudo and a re-login
    And the preview states that the CLI can run it automatically
  # `--model` answers the question that comes before the other two: given this
  # machine and that model, will it run. The point is that it answers in seconds
  # and downloads no weights (a curated model fetches nothing at all), so the user
  # is not told by a download that failed.
  #
  # Host-agnostic in the same way diagnose-10 is, and for the same reason. The
  # verdict depends on what this machine can measure of its own GPU, which
  # differs per lane, so the scenario asks the CLI what it measured and then
  # holds it to the matching half of the contract. Each half can fail, which is
  # the bar an assertion has to clear: a lane that could not measure its GPU --
  # whether because there is no GPU at all, an engine this platform's gate
  # rules out, or a GPU whose memory the CLI cannot read -- exercises the
  # "told why, not that the model is incompatible" half, the GPU lanes the
  # "measured and it does not fit" half. What holds everywhere is that a model
  # no machine could serve is never called ready, and that asking costs no
  # download.
  @id:diagnose-model-too-large-is-refused-with-something-that-fits
  Scenario: diagnose-21 - A model this machine cannot serve is refused before anything is downloaded
    Given a user asking about a model no single machine could serve
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the model is never reported as ready
    And a machine that measured its GPU is told the model will not run, and what would
    And a machine that could not measure its GPU is told why, rather than that the model is incompatible
    And the human-readable answer names what would run instead
    And no model weights were fetched

  # The other half of the verdict, and the one a user acts on: a model that does
  # fit has to say which engine would serve it, because that is what `rocm serve`
  # will pick and the user has no other way to know before starting it.
  @id:diagnose-model-that-fits-is-ready-and-names-the-engine
  Scenario: diagnose-22 - A model this machine can serve is reported ready, with the engine that would serve it
    Given a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then a machine with enough measured GPU memory is told the model is ready
    And the answer names the engine that would serve it
    And a machine that could not measure its GPU is told why, rather than that the model is incompatible

  # The failure this guards is not an error, it is a WRONG ANSWER that reads like
  # a real one. If a recipe catalog that cannot be read is scored as though it
  # had been, the user is told their machine cannot run a model when the truth is
  # that the CLI never found out what the model needs — and they go looking for
  # hardware they may already have. Deterministic on every lane: the catalog
  # source is pointed at a path that does not exist.
  @id:diagnose-model-unreachable-catalog-is-not-an-incompatible-model
  Scenario: diagnose-23 - A recipe catalog that cannot be read is not reported as an incompatible model
    Given a machine that cannot reach the model recipe catalog
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the CLI reports that it could not determine the answer
    And the reason given is the unreachable catalog, not the model
    And nothing is claimed about whether the model fits this machine

  # A model outside the curated catalog is not a model this CLI has judged
  # incompatible -- it is one the CLI never had the metadata to judge at all.
  # Folding the two together would tell a user "this will not run" about a
  # model that might run fine, on the strength of nothing. Deterministic on
  # every lane: the catalog is read successfully, it simply carries no recipe
  # by this name.
  @id:diagnose-model-not-curated-is-undetermined-not-blocked
  Scenario: diagnose-24 - A model outside the curated catalog is undetermined, not blocked
    Given a user asking about a model the curated catalog does not carry
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the CLI reports that it could not determine the answer
    And the reason given is that the model is not curated, not that it does not fit
    And nothing is claimed about whether the model fits this machine

  # `degraded` exists so a model that runs, but below what the recipe
  # recommends, is never folded into the same answer as one that will not run
  # at all -- a user who is about to accept slower loading deserves a different
  # word than one being turned away. The fixture recipe needs almost no GPU
  # memory (so it clears the fit check on any lane that measured a GPU) but
  # recommends more system RAM than any real test host has, so the RAM
  # softening is the only thing left to trigger. A machine with no GPU still
  # cannot serve it at all, so that half is asserted the same way diagnose-21
  # and diagnose-22 already do.
  @id:diagnose-model-below-recommended-ram-is-degraded-not-blocked
  Scenario: diagnose-25 - A model that runs below its recommended system RAM is degraded, not blocked
    Given a user asking about a model that recommends far more system RAM than this host has
    When the user asks the CLI whether that model would run, in machine-readable form
    Then a machine with enough measured GPU memory to run it is told the model is degraded
    And a machine that could not measure its GPU is told why, rather than that the model is incompatible

  # `--model` and `--distro` together used to be refused only when the probe
  # happened to come back looking remote, so the refusal tracked a derived
  # examination property rather than the flag itself. Keyed on the flag now:
  # the refusal fires before any probe runs at all, so this holds even with no
  # `wsl.exe` on PATH and no distribution installed -- every lane proves it,
  # not only a WSL host.
  @id:diagnose-model-with-distro-is-refused-not-answered-for-the-local-host
  Scenario: diagnose-26 - Asking --model with --distro is refused before answering for the wrong machine
    Given a user who asks --model together with --distro
    When the user asks the CLI to diagnose with both flags
    Then the CLI refuses and says --model answers for this machine, not the one --distro names
    And no model verdict is reported

  # One entry behaves differently depending on the machine: it persists the
  # change on Windows, and on Linux it only reports where the value is set,
  # because the code that would write it takes no options and never does.
  # The listing said "the CLI will run this" on both, so a user on Linux — and
  # an agent reading the same listing — was told a change was coming that never
  # came. Host-independent on purpose: the assertion is that the listing agrees
  # with the machine in front of it, whichever machine that is.
  @id:diagnose-fix-applicability-is-per-machine
  Scenario: diagnose-27 - A fix that only explains itself here is not advertised as one the CLI will run
    Given a fix the CLI carries out on one kind of machine and only explains on another
    When the user asks the CLI which fixes it offers
    Then that fix is shown as what it does on this machine

  # The other half of the same defect. This entry does have a fix and the CLI
  # will carry it out, but not until it is told which device to pin; asked
  # plainly it prints the query that identifies one and stops. It was marked as
  # a fix the CLI applies, so the report of a change that never happened looked
  # like success.
  # @requires-bare-metal because the entry under test is scoped to bare-metal
  # Linux and Windows. On WSL it is refused at the platform gate instead, which
  # is a different contract with its own scenario — and the right one, since the
  # catalog does not claim this remedy applies there.
  @id:diagnose-fix-needing-an-argument-says-so @requires-bare-metal
  Scenario: diagnose-28 - A fix that needs more information says what it needs and changes nothing
    Given a user who has chosen a fix that cannot run until it is told what to act on
    When the user asks the CLI to apply it without saying what to act on
    Then the CLI names what it still needs and reports no change

  # Nothing here sends a report: the CLI only ever offers a prefilled mail that
  # the user sends themselves. What these two prove is the part that has to be
  # right before anything is offered: that the machine can see exactly what
  # would be published, and that asking produces either a report or a stated
  # refusal and never a silent send.
  #
  # Host-independent on purpose, and the branches land on different lanes. A
  # lane with an AMD GPU on the compatibility matrix exercises the prepared
  # report; a lane without one exercises the unreadable-architecture refusal,
  # which is the case the mock lane actually has. The WSL lane reaches neither:
  # `examine` returns before any GPU probe there, so it refuses because the
  # platform was never inspected, whatever hardware it holds. Saying "a lane
  # without an allowlisted GPU exercises the refusal" would be wrong for that
  # lane, and would record the guard as firing correctly when it fired for an
  # unrelated structural reason. Written so that whichever branch a lane
  # reaches is a real assertion rather than a skip.
  @id:diagnose-report-is-shown-and-not-sent
  Scenario: diagnose-29 - Asking what a report would say shows it and sends nothing
    When the user asks the CLI what a report would carry
    Then the CLI either shows the whole report or says why it will not prepare one
    And the CLI states that nothing has been sent

  # The rule this guards is that a report is assembled field by field, never by
  # copying a larger structure. The unit tests sweep for planted markers; this
  # asserts the same property against whatever this real machine happens to be,
  # which is the case a fixture cannot reproduce.
  @id:diagnose-report-carries-no-identifying-detail
  Scenario: diagnose-30 - What a report would carry never identifies the machine
    When the user asks the CLI what a report would carry in machine-readable form
    Then the answer names no user, no host, and no file path

  # `--send` promises the report is always read before its form is offered.
  # That promise only holds if asking for the form without asking to see the
  # report first is refused outright, before anything about this machine is
  # examined — so this is the same exit code any other argument mistake gets,
  # not a diagnosis outcome, and it is true on every host and every lane.
  @id:diagnose-send-without-report-is-refused
  Scenario: diagnose-31 - Asking the CLI for a way to send a report, without asking to see it first, is refused
    When the user asks the CLI for a way to send a report, without asking to see the report first
    Then the CLI refuses and explains that the report must be requested too

  # Forces the same headless shape a server or container presents: no display,
  # no forwarded display, no override asking for a browser anyway. Linux-only
  # because the CLI only reads the environment for this decision on Linux;
  # Windows and macOS always treat a user as present, so there is no
  # environment that forces this branch on those hosts.
  #
  # Host-independent beyond that, and for the same structural reason
  # diagnose-29 and diagnose-30 are: the WSL lane refuses before any GPU
  # probe, and most other lanes have no GPU on the compatibility matrix
  # either, so a report is prepared on some lanes and refused on others.
  # Written so whichever branch a lane reaches is a real assertion rather
  # than a skip.
  #
  # The last step pairs the notice with its proof. The mail leaves from the
  # user's own account, so the CLI says it carries their address, and says the
  # report itself names no user, host, or file path. That second half is
  # checked against this run's own output, not taken from the wording.
  @id:diagnose-send-on-a-headless-machine-prints-instead-of-opening @requires-os:linux
  Scenario: diagnose-32 - Asking to send on a machine with no desktop prints the address and a link instead of starting a mail client
    When the user asks the CLI for a way to send a report, with no desktop available to open it on
    Then the CLI either shows the whole report or says why it will not prepare one
    And the CLI states that nothing has been sent
    And the CLI prints the address to mail and a link, and starts nothing
    And the CLI says the mail carries the user's own address, and the report names no user, host, or file path

  # HIP compiles device code at run time through a library a machine can hold
  # more than one copy of. When the copy that loads belongs to a different
  # installation than the runtime, compilation fails with an error naming
  # neither. Both remedies — remove one stack, or reorder the search path — can
  # break a working Python environment, and which is right depends on which
  # stack the user means to keep. So the CLI states them and changes nothing.
  #
  # The conflict itself cannot be provoked here: the suite cannot install a
  # second ROCm stack, and the detection rule is proven by unit tests that build
  # the machine state directly. What this pins is the half that matters if the
  # entry ever stops being advisory — that asking for it changes nothing and
  # recommends neither option.
  #
  # `@requires-os:linux` because `fix-18-comgr-conflict` is registered for
  # `["linux", "wsl"]` (comgr and LD_LIBRARY_PATH are POSIX-loader concepts, not
  # Windows ones). Unlike diagnose-20's preview, this step applies the fix for
  # real, so it goes through the fix's own platform gate and would be refused
  # for the wrong reason -- "wrong OS", not "advisory" -- on a native Windows
  # lane. `@requires-os:linux` matches WSL2 too, which is where this fix does
  # apply.
  @id:diagnose-fix-comgr-conflict-is-advisory-only @requires-os:linux
  Scenario: diagnose-33 - The fix for a shadowed compilation library changes nothing and recommends nothing
    Given a user who has chosen the fix for a shadowed compilation library
    When the user asks the CLI to apply that fix
    Then the CLI explains that it will not make the change itself
    And the CLI offers both options without ranking them

  # The skill that drives this CLI states, in prose, which entries exist and what
  # the CLI does with each. Every one of those is a copy of something the binary
  # already knows, and a copy can go stale silently. This is the machine-readable
  # form that replaces the copying — what a tool reads instead of parsing the
  # listing meant for people.
  #
  # A meaning is only worth publishing if it is true, so the last two steps run
  # the CLI and hold the published text to what it does. Exit 2 is the one code
  # with two causes: a fix-id the catalog does not have, and a command line the
  # argument parser rejects before any fix-id is looked up. They share the code
  # on purpose (a code of its own would change what existing readers of 2
  # receive), so the catalog has to say so and say how to tell them apart.
  @id:diagnose-fix-catalog-is-machine-readable
  Scenario: diagnose-34 - A tool can read the catalog without parsing prose, and the shared exit code 2 can be told apart
    When a tool asks the CLI for its catalog in machine-readable form
    Then the catalog names every entry and what the CLI does with each
    And it gives the meaning of every exit code the CLI can return
    And asking for a fix it does not offer exits with the code the catalog describes for that
    And a malformed command line exits with that same code, as the catalog warns, and is told apart by its message

  # `--json` describes the whole catalog, so pairing it with one entry is a
  # question with no answer. Refusing beats ignoring the flag: a caller that
  # asked for machine-readable output and silently got something else has no way
  # to notice.
  @id:diagnose-fix-catalog-json-rejects-a-fix-id
  Scenario: diagnose-35 - Asking to apply one fix in machine-readable form is refused
    Given a user who has chosen a known fix
    When the user asks the CLI to apply that fix in machine-readable form
    Then the CLI refuses and explains that the two cannot be combined

  # vLLM runs on Linux and WSL, but not native Windows. This scenario is
  # GPU-independent: it supplies the captured startup error as symptom text and
  # proves the public diagnosis output preserves both branches of the remedy.
  @id:diagnose-vllm-oom-is-conditional @requires-os:linux
  Scenario: diagnose-36 - A vLLM startup OOM receives conditional remediation
    Given a user whose vLLM server ran out of GPU memory
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the diagnosis identifies the vLLM startup OOM
    And the OOM remedy distinguishes a busy GPU from a model that does not fit
    # A report that names `rocm fix <id>` and a `rocm fix` that then refuses that
    # id leaves the user worse off than no fix path at all. The two halves are
    # selected by separate platform lists -- the checker's, and the recipe's
    # against the RUNNING os, where WSL2 is its own family -- so they can
    # disagree while each looks right alone. Every Linux lane runs this step; the
    # WSL one is where the two lists can differ.
    And the CLI can act on the fix the diagnosis named

  # `--symptom` is where a user pastes a raw terminal capture, and a terminal
  # capture is full of line advances that are not `\n`: a progress bar repaints
  # with `\r`, and curses- and `rich`-style progress UIs move down with `ESC E`,
  # `ESC D` or `CSI n B` (terminfo's `nel`, `ind` and `cud1`). If those are not
  # line boundaries the whole paste collapses into a single line, a `vllm`
  # mention anywhere in it anchors another engine's OOM, and the user is told
  # with high confidence that vLLM ran out of memory -- quoting the other
  # engine's error text back as the evidence for it. A confidently wrong cause is
  # worse than no cause, so this is pinned at the level the user sees it.
  @id:diagnose-vllm-oom-not-attributed-across-rendered-lines @requires-os:linux
  Scenario: diagnose-37 - Another engine's OOM is not blamed on a vLLM mention elsewhere in the paste
    Given a user who pasted a capture naming vLLM and another engine's OOM on separate rendered lines
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then no vLLM startup OOM is reported

  # Round 2 of ROCMAI-449 (`fix-6-path`): the escaped-write fix
  # (`ps_single_quote_escape` in crates/rocm-core/src/quoting.rs) is unit-tested
  # against the exact script string that gets built, but only a real Windows
  # host with a real `powershell.exe` can prove the escaped script still
  # parses and the value it carries survives the round trip. This also covers
  # the user-observable behaviour round 1 (`cb9f748d`) introduced -- the
  # PowerShell write in place of `setx`, and prepend- rather than
  # append-ordering -- which had no e2e coverage of any kind before this.
  #
  # Real, not mocked: every other fix-recipe e2e mock in this suite (see
  # `fake_executable::write_fake_executable` in diagnose-15/-16) stands a fake
  # in for an external helper like `usermod`/`sudo`, never for the thing under
  # test. There is no precedent for faking `powershell.exe`/`setx.exe` itself,
  # so this runs the real write against the real User-scope PATH and restores
  # it afterward via `LifecycleState`'s `Drop` -- the same mechanism
  # lifecycle-13's `install.ps1` PATH scenario already uses for the same
  # machine-global state.
  @id:diagnose-fix-path-prepends-with-apostrophe-intact @requires-os:windows
  Scenario: diagnose-38 - Fixing a missing PATH entry prepends it and survives an apostrophe already on the real PATH
    Given a Windows host with a HIP SDK install and an apostrophe already on the real User PATH
    When the user asks the CLI to apply the approved fix
    Then the CLI used PowerShell's SetEnvironmentVariable, not setx, to update the User PATH
    And the HIP SDK bin dir is prepended on the real User PATH, apostrophe intact

  # The headline behaviour `cb9f748d` fixed: before it, a failed PATH read was
  # silently treated as an empty PATH, and the write that followed replaced
  # the user's entire real User PATH with just the SDK's bin dir. This denies
  # the CLI's own PowerShell resolution (one of the three real causes
  # `ps_env_scope`'s doc comment names -- "PowerShell missing") rather than
  # faking the read failing, so the abort this proves is a real one, not a
  # simulated one, and it never touches the real User PATH at all, so no
  # capture/restore is needed here. diagnose-69 and diagnose-70 hold fix-2 and
  # fix-9 to the same rule. The empty `PATH` denies PowerShell only: Rust's
  # `Command` looks in System32 before `PATH`, so `setx.exe` is still found,
  # while `powershell.exe`, in a System32 subdirectory, is not.
  @id:diagnose-fix-path-aborts-on-unreadable-user-path @requires-os:windows
  Scenario: diagnose-39 - A fix-6-path run that cannot read the real User PATH aborts instead of wiping it
    Given a Windows host with a HIP SDK install and no way to resolve PowerShell
    When the user asks the CLI to apply the approved fix
    Then the CLI aborts the PATH fix with exit code 4 and changes nothing

  # The ticket's host: a laptop whose only AMD GPU is a Vega iGPU ROCm has never
  # shipped a runtime build for. The point of the whole change is what such a
  # machine is told, and before it the top-ranked answer was "install the HIP
  # SDK" -- a download that would not have helped, on a host whose default
  # engine does not use HIP at all.
  #
  # The host is simulated rather than required: a KFD node planted under the
  # scenario's own root reports gfx_target_version 90012 (gfx90c), and a
  # stand-in `lspci` lists an empty bus so the runner's real cards are not
  # described. The same mechanism `examine-23` uses, so this runs on every Linux
  # lane, GPU or not -- WSL2 included, since `@requires-os:linux` matches a host
  # whose `os_family` is `linux` and WSL2's is. Every `rocm` call in the scenario
  # therefore has to carry the planted host root, or the WSL2 lane answers about
  # itself instead of about the simulated machine.
  @id:diagnose-unsupported-gpu-is-explained-not-fixed @requires-os:linux
  Scenario: diagnose-40 - A GPU with no ROCm build is explained, and nothing is offered to install
    Given a machine whose only GPU is one ROCm has no build for
    When the user asks the CLI to diagnose that machine's state
    Then the diagnosis names the architecture and says Vulkan still works
    And that cause offers no fix to apply, and says so
    And no cause tells this user to install the HIP SDK

  # On Windows an AMD display driver dated before 27 July 2023 gets advice, not a
  # finding: the entry scores below the match threshold. The scenario names no
  # driver. It holds `diagnose` to what `rocm examine --json` reports on the same
  # machine, so it passes with a current driver (no advice) and with an old one
  # (advice present). The old-driver branch needs such a machine and is not
  # exercised here.
  @id:diagnose-windows-display-driver-advice-follows-the-inspection @requires-os:windows @requires-gpu
  Scenario: diagnose-41 - On Windows the diagnosis agrees with the inspection about the old display driver
    Given a machine with an AMD GPU
    When the user diagnoses this machine in machine-readable form, with no symptom
    Then the diagnosis offers the old display driver advice only when the inspection reports an old driver

  # The remediation text names a command and the files to move aside, so it is
  # checked against a simulated Ubuntu 24.04 machine (os-release and two stale
  # repo files planted under the host root, as in diagnose-40) rather than the
  # runner's own distro: the advice depends on the distro and the runner's is
  # not fixed. The named command is then held to existing and accepting the
  # flags it is advised with; its behaviour is covered by driver-install-06.
  @id:diagnose-stale-repos-advice-names-the-driver-reinstall @requires-os:linux
  Scenario: diagnose-42 - Stale repo advice on Ubuntu 24.04 names the planted repo files and a driver reinstall that exists
    Given an Ubuntu 24.04 machine with two stale ROCm repo files
    When the user diagnoses that machine with a stale repo symptom
    Then the stale repo cause names both planted repo files and the driver reinstall command
    And the advised driver reinstall command accepts the flags it is advised with

  # The verify line of the MSVC runtime fix is shown to users of Windows
  # PowerShell 5.1 and of cmd. `&&` and `||` are syntax errors in the first, a
  # bare `where` is `Where-Object` there, it does not expand `%NAME%`, and in a
  # `powershell -Command "..."` body it takes neither `\"` as an escaped quote
  # nor `$_` (the outer shell expands it).
  # Deliberately not OS-gated: the plan is printed before the fix's platform
  # gate, so the text is the same on every lane, and the scenario asserts the
  # printed lines and not the exit code. It does not run the line. The test
  # `the_msvc_verify_runs_in_cmd_and_powershell` in
  # crates/rocm-core/src/fix/catalog.rs does that, and only on Windows.
  @id:diagnose-msvc-verify-line-text-is-powershell-safe
  Scenario: diagnose-43 - The lines printed for the MSVC runtime fix avoid the constructs known to break in Windows PowerShell, and the verify line is a PowerShell command
    Given a user who has chosen the fix for the missing MSVC runtime
    When the user previews that fix without applying it
    Then the printed commands and verify line avoid the constructs known to break in Windows PowerShell
    And the printed verify command is a PowerShell command that selects FileVersion

  # The same check for the two other fixes whose lines are shown on Windows
  # and were written for one shell: the override fix's verify line used
  # `env | grep ... ||`, and the PATH fix's verify line used `rocminfo | head
  # && ...`. The override fix's Linux line is `echo "${HSA_OVERRIDE_GFX_VERSION:-OK_UNSET}"`:
  # it has no `||`, which the rule refuses on a line a Windows user sees, and it
  # needs no `python`, which a stock Ubuntu lacks. The override fix also used to print `setx HSA_OVERRIDE_GFX_VERSION ""`,
  # and Windows PowerShell 5.1 drops the empty argument, so setx failed with
  # "Invalid syntax" and cleared nothing; the step refuses an empty-string
  # argument too. Text only, like diagnose-43. `the_override_verify_runs_in_cmd_and_powershell`
  # in crates/rocm-core/src/fix/catalog.rs runs the override verify line, on Windows.
  # These three scenarios see what `rocm fix <id> --dry-run` prints from the
  # catalog. The `Fix` values `rocm diagnose` builds for Windows are held to the
  # same text rule by `windows_diagnosis_remediation_passes_the_powershell_text_rule`
  # in crates/rocm-core/src/diagnose/catalog.rs, and a printed line the rule passes is
  # still not proven to run: the Windows-only tests named above do that.
  @id:diagnose-override-fix-lines-are-powershell-safe
  Scenario: diagnose-44 - The lines printed for the GPU override fix avoid the constructs known to break in Windows PowerShell
    Given a user who has chosen the fix for the GPU override
    When the user previews that fix without applying it
    Then the printed commands and verify line avoid the constructs known to break in Windows PowerShell
    And the printed Linux verify line reads the override without needing Python
    And the printed notes say a stock Linux install has python3 and not python

  @id:diagnose-path-fix-lines-are-powershell-safe
  Scenario: diagnose-45 - The lines printed for the PATH fix avoid the constructs known to break in Windows PowerShell
    Given a user who has chosen the fix for ROCm missing from PATH
    When the user previews that fix without applying it
    Then the printed commands and verify line avoid the constructs known to break in Windows PowerShell
    And the printed Linux verify line shows the GPU without needing a compiler
    And the printed notes say a runtime-only Linux install has no hipcc

  # The three scenarios above see `rocm fix <id> --dry-run`, which prints the
  # catalog's lines. `rocm diagnose` builds its own `Fix` values and prints the
  # verify line from them, so the line a user reads after a diagnosis is checked
  # here, on Linux, where it can be told apart from the catalog's by running
  # the binary. The exact line is asserted, and that it names `python3`: a stock
  # Ubuntu has no `python`. Text only: the line is run by
  # `the_override_fix_verify_runs_where_only_python3_exists` in
  # crates/rocm-core/src/diagnose/host.rs, on Unix hosts. The Windows arms of these
  # printed lines are held by `windows_diagnosis_remediation_passes_the_powershell_text_rule`
  # (text) and the Windows-only `*_verify_runs_*` tests in
  # crates/rocm-core/src/fix/catalog.rs (run); there is no Windows scenario for them.
  @id:diagnose-override-verify-line-names-python3 @requires-os:linux
  Scenario: diagnose-46 - The verify line printed for the GPU override cause reads the override and uses python3
    Given a Linux machine whose shell has a GPU override set
    When the user diagnoses that machine with a page fault symptom
    Then the override cause prints a verify line that reads the override and checks torch with python3

  # The fix-6 Linux arm used to chain `hipcc --version` after `rocminfo`, which
  # fails on a runtime-only install even with PATH fixed. The host is simulated
  # as in diagnose-40 and the symptom is what raises the cause.
  @id:diagnose-path-verify-line-is-rocminfo-alone @requires-os:linux
  Scenario: diagnose-47 - The verify line printed for the PATH cause is rocminfo alone, with no hipcc
    Given a simulated Linux machine with ROCm missing from PATH
    When the user diagnoses that machine with a rocminfo not found symptom
    Then the PATH cause prints a verify line that shows the GPU with rocminfo alone

  # A missing system HIP SDK is a fault only when something on the machine calls
  # into it: a HIP-built PyTorch from outside a managed runtime, or a HIP-built
  # llama.cpp on PATH. Lemonade's bundled llama.cpp does not, and a managed
  # TheRock runtime brings its own HIP. On v0.2.1 a healthy Windows Strix Halo
  # serving through Lemonade was still told "install the HIP SDK" as its #1
  # cause, before and after `rocm install sdk`. Like diagnose-41 the scenario
  # names no host shape: it holds `diagnose` to what `rocm examine --json`
  # reports on the same machine, so on the self-hosted Windows GPU lanes (Strix
  # Halo, Lemonade, no system SDK) it asserts the cause is absent. The arm where
  # an ambient HIP framework needs the SDK is held by the unit test
  # `fix_13_does_not_fire_on_a_lemonade_strix_halo_host_with_a_managed_runtime`
  # in crates/rocm-core/src/diagnose/windows.rs. The oracle also counts a weak listing
  # (below the match threshold) as present, which is what production does for
  # an ambient HIP torch beside a healthy SDK; ROCMAI-837 considers that +25
  # bonus wrong, so whoever changes it must update this scenario's oracle too.
  @id:diagnose-windows-hip-sdk-advice-follows-the-inspection @requires-os:windows @requires-gpu
  Scenario: diagnose-48 - On Windows the diagnosis lists the HIP SDK cause only when the inspection finds something that needs it
    Given a machine with an AMD GPU
    When the user diagnoses this machine in machine-readable form, with no symptom
    Then the diagnosis lists the HIP SDK cause only when the inspection finds something that needs it

  # A GGUF outside the catalog has no recipe, so there is no tested minimum to
  # compare. Its header still says how many layers it has, how many KV heads and
  # how wide, and the file's size is the weights: enough to estimate memory at a
  # chosen context size. (That a remote file is read for its header alone is
  # asserted by the gguf_source unit test that serves an 8 GiB file and records
  # every range; a local file is only opened, so no step here could see a
  # download.) The answer must stay
  # visibly an estimate -- a different outcome from the closed verdict, and a
  # different word -- because a figure derived from metadata and allowances
  # calibrated on one GPU is not a model that was loaded. The file is a few kilobytes of header and a
  # tiny weight region, so the scenario is deterministic on every lane; the
  # comparison with GPU memory is host-specific and asserted per half, as
  # diagnose-21 and diagnose-22 do.
  @id:diagnose-model-gguf-is-estimated-from-its-header-not-judged
  Scenario: diagnose-49 - A GGUF outside the catalog is sized from its header and reported as an estimate, not a verdict
    Given a user asking about a small GGUF file on this machine
    When the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in machine-readable form
    Then the answer is an estimate under its own outcome, and the verdict stays undetermined
    And the estimate sizes the file's weights and its KV cache at that context
    And a machine that measured its GPU is told whether the estimate fits, and one that could not is told why

  # The human-readable half of diagnose-49: the label is what a reader sees
  # first, and READY or BLOCKED over a figure derived from metadata would claim
  # a certainty the estimate does not have.
  @id:diagnose-model-gguf-estimate-is-labelled-in-the-text-report
  Scenario: diagnose-50 - The text report labels a GGUF estimate as an estimate and never calls the file ready or blocked
    Given a user asking about a small GGUF file on this machine
    When the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in human-readable form
    Then the report is labelled an estimate, or undetermined with the figures, and is never ready or blocked

  # `--report` promises that nothing leaves the machine. A GGUF reference such as
  # owner/repo:Q4_K_M is read from Hugging Face, which would put the model's name
  # on the wire, so a prepared report must not assess the model at all. The
  # second half proves the endpoint is wired in: without `--report` the same
  # question does reach it, and the note about ignoring the model is not shown.
  @id:diagnose-report-never-reaches-the-hub-for-a-model
  Scenario: diagnose-51 - A prepared problem report never asks the hub about a model
    Given a Hugging Face endpoint that records every request made to it
    When the user asks the CLI to prepare a problem report that names a model on that endpoint
    Then no request reached the endpoint
    And the CLI says the model was ignored rather than assessed
    When the user asks the CLI the same model question without preparing a report
    Then the endpoint was asked about the model
    And the CLI does not say the model was ignored

  # A llama.cpp vision model ships its multimodal projector (mmproj) beside the
  # model. Naming the projector exactly is answered for what it is, with the
  # model file named instead, rather than as a file the repository lacks; and
  # it is refused from the listing alone, before any header is read.
  @id:diagnose-a-projector-named-exactly-is-answered-as-a-projector
  Scenario: diagnose-52 - Naming a model's multimodal projector says what it is and names the model
    Given a Hugging Face repository that holds a model and its multimodal projector
    When the user asks the CLI whether the projector file would run, naming it exactly
    Then the CLI says the file is a multimodal projector and names the model file instead
    And the endpoint was asked only for the repository's file list

  # The context options describe the model being asked about. Without --model
  # they would be accepted and do nothing, so the CLI refuses them as a usage
  # error before anything runs.
  @id:diagnose-context-options-need-a-model
  Scenario: diagnose-53 - The context options are refused without a model to apply them to
    When the user asks the CLI for a context size or a KV cache type without naming a model
    Then the CLI refuses each as a usage error that names --model

  # A curated model's memory minimum comes from its recipe and is fixed, so a
  # context size cannot change the answer. The report says so instead of
  # silently ignoring the option, and makes no estimate.
  @id:diagnose-context-options-do-not-apply-to-a-curated-model
  Scenario: diagnose-54 - A curated model is told the context options do not apply to it
    When the user asks the CLI whether the smallest curated model would run at 8192 tokens, in machine-readable form
    Then the answer says the context options do not apply to a curated recipe, and carries no estimate

  # A .gguf path that does not exist is a path to check, not a model to report
  # upstream: the answer names the path, gives no upstream route, and its plan
  # is to ask again once the path is right.
  @id:diagnose-a-missing-gguf-path-is-a-path-to-check
  Scenario: diagnose-55 - A GGUF path that does not exist is answered as a path to check, not a model to report
    When the user asks the CLI whether a GGUF file that does not exist would run, in machine-readable form
    Then the answer says the file could not be opened and offers no upstream route
    And the plan is to ask again about that path

  # owner/repo with no :QUANT names a repository, and every file in it is a
  # different model. The CLI used to answer that by asking the user to pick one
  # blind; it now sizes each of them, and `--context-size` applies to every row
  # rather than to nothing. The repository is named with no quantization and the
  # context size is asked for, so a row sized at the default would show.
  @id:diagnose-a-bare-repository-with-a-context-size-sizes-every-quantization
  Scenario: diagnose-56 - A bare repository with a context size sizes every quantization at that size
    Given a Hugging Face repository publishing three quantizations and a multimodal projector
    When the user asks the CLI about a repository with no quantization at 8192 tokens, in machine-readable form
    Then every quantization was sized at 8192 tokens

  # A quantization that matches nothing lists what the repository does hold,
  # and a multimodal projector is among the files listed, marked as one, rather
  # than left out: a user looking at the hub sees it there too.
  @id:diagnose-a-quantization-that-matches-nothing-lists-every-gguf
  Scenario: diagnose-57 - A quantization that matches nothing lists the repository's files, projectors marked
    Given a Hugging Face repository that holds a model and its multimodal projector
    When the user asks the CLI about a quantization the repository does not hold
    Then the CLI says nothing matches and lists the model and the projector, marked as a projector

  # A report names the CLI that wrote it with the same leading version
  # `rocm version` prints, and only that one token: the ref and hash after it
  # can carry a local branch name. The step also checks that version against
  # the one `rocm version`'s ref calls for (`X.Y.Z` for a `vX.Y.Z` tag,
  # `0.0.0-dev` for any other ref), so both surfaces regressing to the same
  # frozen workspace version would fail too. A CI lane resolves a branch, never
  # a tag, so only the `0.0.0-dev` half runs here; the tag half is checked on the
  # release binaries by release.yml's "Check the release binary's version" steps
  # and by the `format_cli_version_*` unit tests in build-support/version.rs. The host
  # is simulated as in diagnose-40, with a released GPU instead, so a report is
  # prepared on every Linux lane rather than only on one whose own GPU is on the
  # matrix.
  @id:diagnose-report-names-the-cli-version @requires-os:linux
  Scenario: diagnose-58 - A problem report names the CLI version that rocm version prints
    Given a simulated Linux machine whose only GPU is a released one
    When the user asks the CLI what that machine's report would carry in machine-readable form
    Then the report names the CLI version that `rocm version` leads with

  # A pasted error is hostile to every shell's argument parser: bash and
  # PowerShell run a `$(...)` even inside double quotes, a stray quote ends the
  # argument early, cmd.exe has no single quotes at all, and an error that
  # starts with `-` is read as a flag. `--symptom-file -` takes the paste on
  # standard input instead, so the shell only ever parses the fixed command.
  # Each platform's own shells do the piping -- bash on Linux and WSL, cmd.exe
  # and Windows PowerShell on Windows -- and each result is compared with the
  # same text handed over as one argument with no shell involved. The paste
  # matches a catalog entry that scores on every platform, so the comparison is
  # between two real diagnoses rather than two empty ones; which entry it is,
  # is not asserted (see the note at the top of this file). Nothing in the
  # paste can run or be read as a flag: each shell only reads it from a file
  # (cat, type, Get-Content) into the pipe and never parses it. That holds by
  # how the paste is handed over, so it is stated here rather than asserted.
  @id:diagnose-a-piped-paste-is-diagnosed-as-pasted
  Scenario: diagnose-59 - A pasted error piped to the diagnosis is diagnosed the same as if it had been passed safely
    Given a pasted error containing quotes, a command substitution and a leading minus sign
    When the user pipes it to the diagnosis instead of passing it as an argument
    Then the diagnosis matches the same failure modes as the same text passed safely as an argument

  # Typing `rocm diagnose --symptom-file -` with nothing piped in leaves the CLI
  # waiting on the terminal. It says so, and how to end the paste; the user
  # pastes, ends it the way they were told, and the terminal then contains the
  # whole report the same text passed as an argument gets, below the hint and
  # the echoed paste. The step first requires that report to differ from the
  # one without any symptom, so a paste that was read and then dropped cannot
  # pass.
  # @requires-os:linux like every other pseudo-terminal scenario in this suite:
  # on Windows the step hangs under the harness's pseudo-console before the
  # paste is diagnosed (not investigated further; the console is started with
  # cursor inheritance, which waits on a reply the screen emulator does not
  # send). That leaves the Windows half of the hint (Ctrl-Z then Enter) without
  # an e2e check; docs/manual-testing.md's "Pasting An Error Into `rocm diagnose`"
  # section covers it by hand.
  @id:diagnose-a-paste-at-the-terminal-is-explained-and-diagnosed @requires-os:linux
  Scenario: diagnose-60 - Pasting the error at the terminal is explained, and the paste is diagnosed when the user ends it
    Given a pasted error containing quotes, a command substitution and a leading minus sign
    When the user asks to paste the error at the terminal, pastes it and ends it as told
    Then the CLI told the user how to end the paste
    And the terminal shows the whole report the same text passed safely as an argument gets

  @id:diagnose-an-unreadable-error-file-is-a-usage-error
  Scenario: diagnose-61 - An error file that cannot be read, or is not text, is refused as a usage error
    Given an error file that does not exist and one that is not text
    When the user asks the CLI to diagnose the error in each file
    Then each is refused as a usage error that names the file and says why
    And nothing is diagnosed

  # A diagnosis scores the catalog from two sources at once: what the examined
  # host shows, and the error the user pasted. A finding about the host can
  # outrank the entry the paste added to, so the ranking alone does not say
  # which entries the paste contributed to, and a tool reading the result needs
  # that said per entry. "Contributed" is all it says: any keyword hit counts,
  # however weak, so it is not a verdict that the entry explains the error. The
  # misconfiguration is an unneeded GPU override in the environment the CLI
  # examines, which every lane reads the same way, so this holds on Linux,
  # Windows and WSL alike. The paste is an ISA error, whose keyword weight
  # outlasts what the runner's own torch can subtract from the cause it raises
  # and which names nothing the override entry reads, so the two answers cannot
  # depend on the runner. One
  # runner would differ, and none in CI is known to: a desktop with an AMD APU
  # beside a discrete AMD GPU, no device mask, and a torch that covers the
  # discrete GPU only. There the architecture cause steps back for the
  # integrated-GPU cause, which the paste is credited to instead (the unit test
  # an_isa_error_beside_a_set_aside_igpu_ranks_fix_9_not_fix_1).
  @id:diagnose-json-says-which-causes-the-paste-contributed-to
  Scenario: diagnose-62 - A tool can tell which causes the pasted error contributed to
    Given a machine with a known misconfiguration in its environment
    And a pasted error that describes a different failure
    When the user asks for a diagnosis with that paste, in machine-readable form
    Then the paste is reported as not contributing to the misconfiguration on the machine
    And the paste is reported as contributing to the cause it describes

  # The same answer, for a person. Only the cause the paste did not contribute
  # to is marked, and the mark appears only because the paste contributed to
  # something else in the same report.
  @id:diagnose-text-marks-causes-the-paste-did-not-contribute-to
  Scenario: diagnose-63 - The human-readable diagnosis marks a cause the pasted error did not contribute to
    Given a machine with a known misconfiguration in its environment
    And a pasted error that describes a different failure
    When the user asks for a diagnosis with that paste
    Then the misconfiguration on the machine is marked as found from the host alone
    And the cause the pasted error describes carries no such mark

  # With nothing pasted, nothing in a paste contributed to anything. A tool is
  # still told so on every entry rather than the answer being left out, because
  # a missing answer is what a CLI too old to give one prints. A person is told
  # nothing: the mark would sit on every cause and say nothing. The host is the
  # one diagnose-62 uses, so at least one cause is listed on every lane, and
  # both forms are asserted against it.
  @id:diagnose-without-a-paste-credits-no-cause-to-one
  Scenario: diagnose-64 - Without a pasted error no cause is credited to one, and none is marked
    Given a machine with a known misconfiguration in its environment
    When the user asks for a diagnosis without pasting an error, in machine-readable form
    Then every listed cause is reported as not contributed to by a paste
    When the user asks for a diagnosis without pasting an error
    Then no listed cause is marked as found from the host alone

  # fix-4's verify line was kept in two copies, and only the one `rocm diagnose`
  # printed listed `/dev/kfd`, so `rocm fix` told the user to check less than the
  # diagnosis did. Both now print one line. Like diagnose-43 to -45 this sees
  # `rocm fix <id> --dry-run`, which prints the plan before the platform gate, so
  # it runs on every lane. That `rocm diagnose` prints the same line is held by a
  # unit test, because the diagnosis only fires on a Linux host.
  @id:diagnose-render-group-verify-line-shows-who-owns-the-gpu-device
  Scenario: diagnose-65 - The verify line printed for the render-group fix shows who owns the GPU compute device
    Given a user who has chosen the fix for a missing render group
    When the user previews that fix without applying it
    Then the printed verify line checks the user belongs to the group that owns the GPU compute device, and shows that group

  # fix-8 compares the framework's ROCm version with the system's at X.Y, the
  # granularity PyTorch's wheel indexes are published at, but its titles said
  # "major". Text only; the comparison itself is unit tested.
  @id:diagnose-wheel-mismatch-fix-names-the-release-it-compares
  Scenario: diagnose-66 - The fix for a mismatched framework wheel names the part of the version it compares
    Given a user who has chosen the fix for a framework wheel built for another ROCm release
    When the user previews that fix without applying it
    Then the printed title names the X.Y release, not the major version

  # diagnose-66 sees the `rocm fix` plan; this is the other copy, the cause that
  # `rocm diagnose` prints. The library-load error in the report raises it on
  # its own, so it is listed on every lane whatever ROCm the runner has.
  @id:diagnose-wheel-mismatch-cause-names-the-release-it-compares
  Scenario: diagnose-67 - Diagnosing a failed load of the ROCm runtime library names the release the framework and the system must share
    When the user diagnoses this machine with a ROCm runtime library load failure
    Then the wheel mismatch cause and its plan name the X.Y release, not the major version

  # The sibling of diagnose-15 the reported bug was about: the helper command
  # never finishes. The CLI stops it at the fix's one-minute bound, but it can
  # only stop the command it started (`sudo`), so the change may still have
  # been made. Before ROCMAI-345 this was reported as "usermod exited 124;
  # group membership NOT changed." -- naming no timeout and claiming a state
  # nobody had checked. The stand-in records its arguments and then sleeps far
  # past the bound, so the scenario waits out the real minute: there is no
  # test-only way to shorten it, on purpose, so the bound under test is the one
  # users get. Same lane as diagnose-15, for the same reasons.
  @id:diagnose-fix-command-timeout-says-change-may-be-partial @requires-os:linux @requires-bare-metal
  Scenario: diagnose-68 - A fix whose helper command never finishes says the change may be partial and how to check it
    Given a user who has approved a fix whose helper command never finishes
    When the user asks the CLI to apply the approved fix
    Then the CLI reports on stderr, with exit code 4, that the helper was stopped after a minute, how to check the change and which fix to re-run
    And the CLI claims neither that the change was made nor that nothing changed
    And the helper was asked to add the user to the render and video groups

  # A User-scope read that cannot complete used to be taken as "not set": with
  # nothing in the Machine scope either, fix-2 printed that no persistent
  # override was found and the user was done, and exited 0, on a machine that
  # may still carry it. Same real "PowerShell missing" cause as diagnose-39.
  # Applied for real: should the guard regress, both reads would read as unset
  # and fix-2 would find nothing to clear, so the runner's User environment is
  # never written.
  @id:diagnose-fix-override-aborts-on-unreadable-user-scope @requires-os:windows
  Scenario: diagnose-69 - Clearing the GPU override stops when the saved value cannot be read, instead of calling it gone
    Given a Windows host where PowerShell cannot be found
    And a user who has chosen the fix for the GPU override
    When the user asks the CLI to apply the approved fix
    Then the CLI stops with exit code 4, saying it could not read the saved override and that nothing was changed
    And the CLI does not report the override as already gone

  # The same failed read made fix-9 skip its "already set" guard and overwrite
  # a User-scope device setting the user may have chosen on purpose. Previewed
  # rather than applied: the empty PATH hides PowerShell but not setx.exe, so
  # an applied fix-9 whose guard regressed would set HIP_VISIBLE_DEVICES on the
  # runner itself, with nothing to restore it. The preview reads the setting
  # before planning, the same way the apply does, and a preview never runs
  # setx. So this holds the stop and what the preview prints: the catalog entry
  # still appears, the change it would make does not. That an applied fix-9
  # writes nothing after a failed read is held by the unit tests in
  # fix/runners.rs (`pin_device_read_timeout_stops_before_setx`,
  # `a_read_that_exits_non_zero_stops_every_windows_fix_without_writing`).
  @id:diagnose-fix-igpu-aborts-on-unreadable-user-scope @requires-os:windows
  Scenario: diagnose-70 - A dry run of the discrete-GPU pin that cannot read the saved device setting stops with exit code 4 and previews no change
    Given a Windows host where PowerShell cannot be found
    And a user who has chosen the fix that hides the integrated GPU
    When the user previews that fix for the second GPU
    Then the CLI stops with exit code 4, saying it could not read the saved device setting and that nothing was changed
    And the fix's catalog entry is printed, but not the device setting it would save

  # ROCMAI-955. A vLLM error is often an ordinary PyTorch line that does not say
  # vLLM, and the vLLM entry will not claim a line that does not, so the
  # rocm-doctor skill tells an agent to write `vllm: ` in front of the user's
  # paste (it moves to naming the engine in a later change). The user can now
  # say where the paste came from instead, and the paste is used, and reported,
  # exactly as given. @requires-os:linux for the reason given on
  # diagnose-36: the vLLM entry is not in the native Windows catalog. Writing
  # `vllm` into the paste still matches as before; diagnose-36 covers that form.
  @id:diagnose-named-engine-matches-the-paste-unedited @requires-os:linux
  Scenario: diagnose-71 - A pasted vLLM error is matched as vLLM's when the user names the engine, and not edited
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user asks the CLI to diagnose that symptom, naming vLLM as the engine it came from
    Then the diagnosis identifies the vLLM startup OOM
    And the symptom in the report is exactly what the user pasted

  # The record of where the paste came from does not depend on whether this
  # machine's catalog has an entry for that engine, so it holds on every lane,
  # native Windows included.
  @id:diagnose-named-engine-is-recorded-in-the-report
  Scenario: diagnose-72 - The report says which engine the user named and keeps the paste as given
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user asks the CLI to diagnose that symptom, naming vLLM as the engine it came from
    Then the report says the user named vLLM as the source of the symptom
    And the symptom in the report is exactly what the user pasted

  # Only the engines the catalog tells apart are accepted. An engine `rocm
  # serve` knows but the catalog does not would change nothing, so it is
  # refused rather than accepted and silently ignored.
  @id:diagnose-unknown-engine-is-refused
  Scenario: diagnose-73 - Naming an engine the diagnosis cannot tell apart is refused
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user asks the CLI to diagnose that symptom, naming an engine the diagnosis does not know
    Then the CLI refuses the engine, names the ones it accepts, and diagnoses nothing

  # `--engine` makes the diagnosis repeat the user's paste, verbatim, and
  # `--report` is built from that diagnosis. A paste can carry the user's own
  # paths and host names, and the report is the document printed for mailing,
  # so the paste must not reach it: the report names the cause it established
  # and nothing the user typed. The machine is simulated as in diagnose-58, a
  # Linux host whose only GPU is on the compatibility matrix, so a real report
  # is prepared on every Linux lane (WSL2 included, GPU or not) and the check
  # runs against it, not against a refusal that never quotes the paste. Native
  # Windows cannot be simulated this way; the payload unit test
  # `a_shared_report_never_carries_the_pasted_symptom_or_its_provenance` holds
  # the same property on every platform.
  @id:diagnose-named-engine-paste-stays-out-of-the-report @requires-os:linux
  Scenario: diagnose-74 - A report asked for with a named engine carries nothing the user pasted
    Given a simulated Linux machine whose only GPU is a released one
    And a user who pasted a vLLM error that names their own machine
    When the user asks the CLI what a report would carry, naming vLLM as the engine the error came from
    Then the CLI either shows the whole report or says why it will not prepare one
    And the CLI states that nothing has been sent
    And nothing the user pasted appears in what the CLI printed

  # `--engine` needs a symptom, and `--symptom-file` supplies one as much as
  # `--symptom` does, so the two are accepted together. The paste is piped in
  # with the line break a shell or editor adds at the end; the symptom the
  # report records is the text as `--symptom-file` reads it, with that one line
  # break removed and nothing else changed. Holds on every lane: the record of
  # where the paste came from does not depend on this machine's catalog.
  @id:diagnose-named-engine-takes-a-piped-paste
  Scenario: diagnose-75 - A vLLM error piped to the diagnosis is taken as vLLM's when the user names the engine
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user pipes it to the diagnosis, naming vLLM as the engine it came from
    Then the report says the user named vLLM as the source of the symptom
    And the symptom in the report is exactly what the user pasted

  # The text report says which engine `--engine` named, and whether any entry on
  # this machine reads it. Linux and WSL2 have the vLLM out-of-memory entry, so
  # the line says the symptom was read as vLLM's, and the step checks that
  # the vLLM entry is in the report. Native Windows has no vLLM entry, so the
  # line says the flag changed nothing (diagnose-77), and that step checks that
  # the report is otherwise the one the same paste gets without the flag. The
  # line is derived from the catalog table the checks run from, not from a list
  # of operating systems, so each half runs on the lanes its claim is about.
  @id:diagnose-named-engine-is-stated-in-the-text-report @requires-os:linux
  Scenario: diagnose-76 - The text report names the engine and says the symptom was read as that engine's
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user asks the CLI to diagnose that symptom as text, naming vLLM as the engine it came from
    Then the report says the symptom was read as vLLM's, and the vLLM out-of-memory cause is reported

  @id:diagnose-named-engine-without-an-entry-says-it-changed-nothing @requires-os:windows
  Scenario: diagnose-77 - On a machine with no entry for the named engine, the text report says the flag changed nothing
    Given a user who pasted a vLLM out-of-memory error that does not name vLLM
    When the user asks the CLI to diagnose that symptom as text, naming vLLM as the engine it came from
    Then the report says no entry for vLLM exists on this OS, and the diagnosis is the one without the flag

  # `provenance.symptom` repeats the paste verbatim, and a paste can hold text
  # no catalog message does: an accented path, the box-drawing characters a
  # `rich` traceback frames itself with, an emoji. On a Windows console using
  # the OEM code page raw UTF-8 shows as mojibake, so `--json` is ASCII on the
  # wire: each non-ASCII character is written as a `\u` escape, which every JSON
  # parser decodes back to the identical text. Holds on every lane. The paste
  # goes in through a file because a shell would get to it first otherwise.
  @id:diagnose-named-engine-json-is-ascii-and-keeps-the-paste
  Scenario: diagnose-78 - A pasted error with non-ASCII text is printed as ASCII JSON and reads back unchanged
    Given a user whose pasted vLLM error contains non-ASCII text, saved to a file
    When the user asks the CLI to diagnose that file in machine-readable form, naming vLLM as the engine
    Then every byte the CLI printed is ASCII
    And the symptom in the report reads back exactly as the file held it

  # The line in diagnose-76 says how the symptom was read, not that it matched.
  # With an error that has nothing to do with vLLM (a plain Python traceback)
  # the same line appears, and the report holds no vLLM cause: naming the engine
  # never makes a paste match on its own. Linux and WSL2, where the vLLM entry
  # exists and so reads the engine; native Windows says the flag changed nothing
  # instead (diagnose-77).
  @id:diagnose-named-engine-claims-no-match-for-an-unrelated-paste @requires-os:linux
  Scenario: diagnose-79 - Naming vLLM for an error that is not vLLM's says how it was read and reports no vLLM cause
    Given a user who pasted a Python error that has nothing to do with vLLM
    When the user asks the CLI to diagnose that symptom as text, naming vLLM as the engine it came from
    Then the report says the symptom was read as vLLM's, and no vLLM cause is reported

  # A vLLM compiled extension that failed to load (for example one built against
  # a newer glibc than the host has) surfaces at engine start as an op missing
  # from `torch.ops`. Before fix-23 the catalog had nothing for that line, so the
  # report was the sub-threshold noise diagnose-13 describes. The symptom is the
  # real line, apostrophes and process prefix included, because that is what a
  # user copies out of the log; the threshold assertion follows diagnose-13 for
  # the same reason.
  #
  # @requires-os:linux, not @requires-bare-metal, for diagnose-13's reasons: the
  # checker is registered for linux and wsl and reads only the symptom text.
  @id:diagnose-recognises-a-vllm-extension-load-failure @requires-os:linux
  Scenario: diagnose-80 - A vLLM compiled extension that failed to load is recognised from its error text
    Given a user who hit a vLLM compiled-extension load failure
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the CLI reports the vLLM compiled-extension load failure as an established cause
    And the CLI can act on the fix named for the vLLM compiled-extension load failure

  # ROCMAI-912. An APU has no private VRAM: every adapter query reports the
  # fixed BIOS carve-out as the device's memory (512 MiB on a Ryzen 7 4700U,
  # ~4 GiB on a Strix Halo) while the engine allocates out of system memory the
  # GPU is given an aperture onto. Comparing a recipe's minimum against the
  # carve-out refuses nearly every curated model on machines that serve them,
  # which is why `--model` used to answer "could not determine" on every APU.
  #
  # The aperture IS readable -- `mem_info_gtt_total` beside the carve-out on
  # Linux, `DXGI_ADAPTER_DESC1::SharedSystemMemory` on Windows -- so the figure
  # the verdict is reached against is that one. The host is simulated, as in
  # diagnose-40: a kernel topology naming a gfx1151 part and a DRM card
  # carrying both counters, so the scenario describes the same machine on every
  # lane rather than whatever GPU the runner has. Linux-gated because the
  # simulation seam re-roots Linux paths only. On Windows, the adapter choice
  # and the implausible-reading rule are pure functions in
  # `host_gpu/unified_memory.rs`, unit-tested on every platform. The Windows
  # Strix Halo lane reaches the DXGI read through the `--model` scenarios, but
  # their steps accept an unreadable pool, so no test checks the reading. The
  # readings of a real APU are checked by hand in section 20 of
  # docs/manual-testing.md.
  @id:diagnose-model-an-apu-is-measured-on-its-shared-pool @requires-os:linux
  Scenario: diagnose-81 - An integrated GPU is judged on the pool it allocates from, not its carve-out
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the memory the answer was reached against is the shared pool, not the carve-out
    And the model is reported as degraded, because the pool is shared rather than set aside

  # The other half: the pool is readable in general, not on every host. An
  # older kernel exposes no `mem_info_gtt_total`, and a container may pass no
  # DRM device through. That host must be told the figure could not be read --
  # not handed installed system RAM, which over-estimates in the one direction
  # that produces a confident wrong "it fits", and not the generic
  # "could not measure the GPU" either, whose remedy is to run `amd-smi` again:
  # `amd-smi` already answered here, with the wrong pool, and would answer
  # identically forever.
  @id:diagnose-model-an-unreadable-shared-pool-is-said-not-guessed @requires-os:linux
  Scenario: diagnose-82 - An integrated GPU whose pool cannot be read is told so, not given a number
    Given a machine whose only GPU shares system memory, with the pool it may use unreadable
    And a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the CLI reports that it could not determine the answer
    And the reason given is that the shared pool could not be read, and no memory figure is claimed

  # The hazard the aperture read introduces. `mem_info_gtt_total` exists on a
  # discrete card too, so the figure reaches the classification on every host.
  # A discrete card must be judged on its own VRAM and nothing else: added to
  # it, an 8 GiB card would answer as 68 GiB and every model would "fit";
  # replacing it would judge the card on a pool it never allocates from. The
  # planted machine carries a large aperture beside a small VRAM figure, so a
  # verdict reached on either wrong number is visible in the report.
  @id:diagnose-model-a-discrete-card-is-never-credited-with-the-aperture @requires-os:linux
  Scenario: diagnose-83 - A discrete GPU is judged on its own VRAM, never on the system-memory aperture
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the memory the answer was reached against is the card's own VRAM alone

  # The other half of the aperture's attribution problem, and the one a user can
  # see. `mem_info_gtt_total` is per device; the verdict answers for one device.
  # On a host showing two AMD DRM cards there is no way to tell from the file
  # which figure belongs to the part the engine would allocate from, so neither
  # is reported -- the user gets "could not determine" instead of a confident
  # number that might describe the other card. `two_amd_cards_leave_the_gtt_aperture_unattributable`
  # proves the reader does that; this proves the CLI does.
  #
  # The machine is an APU beside a second AMD card that ROCm does not enumerate
  # as a compute device, which is the shape where this rule is the one that
  # decides. On a two-card host with no `amd-smi` at all, the sysfs VRAM
  # fallback's own older ordinal-ambiguity guard (`read_drm_vram_usage`)
  # withholds every row first, and the answer is "GPU memory unmeasured" before
  # the aperture is ever consulted -- so the scenario plants a stub `amd-smi`
  # reporting the one compute device, alongside the two cards in sysfs. The
  # premise it rests on is diagnose-81: the same APU with the same readable
  # 60 GiB aperture, alone, does get a figure.
  @id:diagnose-model-two-amd-cards-leave-the-pool-unattributable @requires-os:linux
  Scenario: diagnose-84 - An integrated GPU beside a second AMD card is credited with neither pool
    Given a machine whose integrated GPU shares system memory beside a second AMD card
    And a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the CLI reports that it could not determine the answer
    And neither card's aperture is offered as the pool the model would use

  # Who the shared-pool softening is allowed to speak about. It is the last
  # thing the assessment does, and it used to fire on the host alone: every
  # `Ready` verdict on an APU was downgraded, told "this host's integrated GPU
  # has no dedicated VRAM" and handed a plan about closing programs and
  # serving. For a `cpu_only` recipe that is advice about a device the model
  # never touches -- the engine allocates from system memory, so what the
  # accelerator's pool is shared with cannot make it worse, and the report
  # volunteers GPU evidence no earlier branch put there.
  #
  # No shipped recipe is `cpu_only` today (all 49 are `gpu_required` or
  # `gpu_preferred`), so the catalog is planted: a signed recipe index -- the
  # only way the CLI loads one, as `model-catalog-03` does -- carrying the
  # smallest curated recipe twice, once as shipped and once with its device
  # policy and GPU minimum removed. Both halves are asked on the SAME host in
  # the same scenario, because the first assertion alone would pass just as
  # happily against a shared-pool check someone had deleted outright; the
  # second is the premise that makes the first mean something.
  @id:diagnose-model-a-cpu-only-recipe-is-not-softened-by-a-pool-it-never-uses @requires-os:linux
  Scenario: diagnose-85 - A CPU-only recipe is not softened by a shared pool it never allocates from
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a recipe catalog offering the smallest curated model CPU-only beside a copy that needs the GPU
    When the user asks the CLI whether the CPU-only recipe would run, in machine-readable form
    Then the model is reported ready, with no GPU evidence and nothing to remediate
    When the user asks the CLI whether the copy that needs the GPU would run, in machine-readable form
    Then the model is reported as degraded, because the pool is shared rather than set aside

  # The same distinction one layer down, for a model the catalog has no recipe
  # for. A GGUF outside the catalog is answered with an estimate (diagnose-49),
  # and that estimate prints the host's memory beside the model's parts with
  # nothing to tell the two kinds of number apart. On an APU the figure is the
  # ceiling on a pool the operating system draws on too, so a bare "fits"
  # against it means "this machine would allow it at best", not "this much is
  # waiting for it" -- and nothing in the estimate measured how much of the
  # pool is free. The note is the only place a reader is told which kind of
  # number they are looking at, and it reaches `--json` on the estimate itself.
  #
  # Same planted APU as diagnose-81, same tiny GGUF as diagnose-49. The
  # aperture is asserted as the figure compared against, not merely that some
  # note exists: a host that fell back to `cannot_estimate` would carry no
  # figure at all and this scenario would be describing nothing.
  @id:diagnose-model-a-gguf-estimate-says-its-pool-is-shared @requires-os:linux
  Scenario: diagnose-86 - A GGUF estimate on an integrated GPU is told the figure is a shared ceiling, not free memory
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a user asking about a small GGUF file on this machine
    When the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in machine-readable form
    Then the estimate is compared against the shared pool's ceiling, and says the pool is shared

  # The human-readable half of diagnose-86. The text report words the shared
  # pool differently from a card's dedicated VRAM, and the label step of
  # diagnose-50 used to recognise only the dedicated wording, so a correct
  # ESTIMATED label on an integrated GPU (the Strix Halo lanes) failed it as
  # "undetermined". Planting the APU puts that branch under every lane.
  @id:diagnose-model-a-gguf-text-estimate-says-its-pool-is-shared @requires-os:linux
  Scenario: diagnose-87 - The text report of a GGUF estimate on an integrated GPU is labelled and says the pool is shared
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a user asking about a small GGUF file on this machine
    When the user asks the CLI whether that file would run at 2048 tokens with a q8_0 KV cache, in human-readable form
    Then the text report compares the estimate with the shared pool's ceiling and says the pool is shared
    And the report is labelled an estimate, or undetermined with the figures, and is never ready or blocked

  # WSL2 mounts /dev/shm with no size limit of its own, so it gets the kernel's
  # default of half the VM's memory -- not the 64 MB a container starts with.
  # The CLI and the docs used to say WSL2 ships that container default, which
  # sent a WSL user who read the fix looking for a shortage their machine did
  # not have. The check itself always read the measured size. What this checks
  # is that the diagnosis agrees with the machine in front of it, and that the
  # reason the fix prints says only one thing about WSL2, the pinned sentence
  # that it gives /dev/shm half the VM's memory -- a wording pin; the first
  # step's measurement is what shows that sentence true of this machine. The
  # fix is still offered on WSL2, because a container in the distro, a small
  # VM or a remount can shrink the allowance; the unit test
  # `on_wsl2_the_shm_finding_follows_the_measured_allowance_not_a_container_default`
  # holds that a shrunk allowance there is still reported.
  #
  # @requires-wsl, not @requires-os:linux: the premise is WSL2's own default, and
  # a bare-metal lane would be asserting something about a different platform.
  # The first step measures the allowance and the VM's memory itself, and fails
  # with both figures when the allowance is not about half the memory (a
  # remount) or is under 1 GiB (a VM given about 2 GB or less), so such a lane
  # says why.
  @id:diagnose-wsl-usual-shared-memory-is-not-reported-short @requires-wsl
  Scenario: diagnose-88 - A WSL machine with its usual shared memory is not told it is short, and the fix explains what WSL2 gives it
    Given a WSL machine whose shared memory is the usual half of its memory
    When the user asks for a diagnosis without pasting an error, in machine-readable form
    Then the shared memory allowance is not reported as too small
    When the user asks the CLI to apply the fix for a shared memory allowance that is too small
    Then the CLI explains that it will not make the change itself
    And nothing on the machine is changed
    And this machine's shared memory allowance is what it was
    And the reason the fix gives says WSL2 normally gives half the VM's memory

  # `rocm diagnose --help` tells a user who has hit no failure that the command
  # is for them too: with no `--symptom` it reports what it finds on the
  # machine as it is, and a diagnosis applies no fix and installs nothing. The
  # help line alone would only pin the wording, so the same scenario holds the
  # command to both halves of it. The machine carries the unneeded GPU override
  # diagnose-62 plants, a misconfiguration every lane reads from the
  # environment, so a diagnosis with nothing pasted has something to find on
  # Linux, Windows and WSL alike. "Installs nothing" is checked as what the CLI
  # owns: its settings and data folders, where a saved setting or an installed
  # runtime would land, are compared file by file before and after. The cache
  # folder is left out, because CI shares it between scenarios running at once,
  # and so is the CLI's own log, which every command opens.
  # Changes outside the CLI's folders are not observed here. What keeps a
  # diagnosis from applying a fix is that `rocm_core::apply_fix` has one
  # caller, `fix` in apps/rocm/src/diagnose_cmd.rs, which only `rocm fix`
  # dispatches to (diagnose-08 holds that a fix asks first).
  @id:diagnose-runs-before-a-failure-and-installs-nothing
  Scenario: diagnose-89 - A user who has hit no failure is told to diagnose anyway, and the diagnosis finds a misconfiguration and installs nothing
    Given a machine with a known misconfiguration in its environment
    When the user asks how to diagnose this machine
    Then the help says the machine can be diagnosed before anything has failed, and that only a fix changes it
    When the user diagnoses the machine without describing a failure
    Then the misconfiguration on the machine is reported, with a fix to apply
    And the CLI's own settings and installs are left as they were

  # A container on WSL that was started without the GPU device cannot reach the
  # GPU at all, and until that is put right nothing the report says about the
  # workload can be tried. The pasted out-of-memory error scores far higher,
  # though, and the report used to rank it first and close with "Next step:
  # run `rocm fix fix-16-vllm-oom`", sending the user to tune memory on a GPU
  # their container cannot see (ROCMAI-785).
  #
  # The machine is planted: a host root whose kernel string reads as WSL2, with
  # a docker marker and no `/dev/dxg`, which every Linux lane can stand up.
  # The report the ticket came from had a 64 MiB `/dev/shm` outranking the
  # missing device instead, and that shape cannot be planted: `/dev/shm` is
  # measured from this process's own mount, deliberately not through the host
  # root (`hardware_root.rs`). The out-of-memory finding stands in for it as the
  # higher-scoring finding, and being HIGH it also reaches the closing line's
  # "Next step" branch, which the shared-memory one would not. The
  # shared-memory host is pinned in rocm-core by
  # `in_a_docker_container_on_wsl_without_a_gpu_the_missing_device_ranks_first`.
  @id:diagnose-a-gpu-the-program-cannot-reach-is-ranked-first @requires-os:linux
  Scenario: diagnose-90 - A GPU the program cannot reach is ranked first and named as the next step
    Given a container on a WSL machine that was started without the GPU
    And a user whose vLLM server ran out of GPU memory
    When the user asks the CLI to diagnose that symptom on that machine
    Then the cause ranked first is that the GPU is not exposed to the container, above the out-of-memory finding that scores higher
    And the closing advice names that cause, and the CLI accepts the fix it names on that machine

  # The host the pool read exists for, and the one none of diagnose-81 to
  # diagnose-87 describes: a machine where nothing reports the GPU's memory at
  # all. That is a Windows laptop whose integrated GPU has no ROCm build --
  # `amd-smi` ships inside the SDK, so an unsupported part has no telemetry to
  # read a carve-out from. Such a host used to be told "the GPU memory on this
  # host could not be read", with a plan whose one step was to run the telemetry
  # it does not have; every one of those machines got the same dead end.
  #
  # The pool the GPU shares is a different counter and is readable without any
  # of that, and the kernel topology still names the part, which is what says
  # the pool belongs to a GPU that allocates from it rather than to a discrete
  # card beside it. So the answer is a verdict against the pool, as on any other
  # integrated GPU.
  #
  # Simulated as the same APU and the same 60 GiB pool diagnose-81 plants, with
  # every VRAM counter taken away: that is the Linux spelling of the shape, so
  # it runs on lanes that have no Windows APU. Linux-gated for the reason
  # diagnose-81 is -- the simulation seam re-roots Linux paths only.
  @id:diagnose-model-an-apu-with-no-memory-telemetry-is-still-measured @requires-os:linux
  Scenario: diagnose-91 - An integrated GPU whose memory nothing reports is still judged on the pool it shares
    Given a machine whose only GPU shares system memory and reports no memory telemetry
    And a user asking about the smallest curated model
    When the user asks the CLI whether that model would run, in machine-readable form
    Then the memory the answer was reached against is the pool the GPU shares
    And the model is reported as degraded, because the pool is shared rather than set aside

  # A device the user can already read and write is not a group-membership
  # problem, whatever groups the user is in. The render-group cause only ever
  # added score for missing groups, so it was offered here, with a closing
  # "run `rocm fix fix-4-render-group`" directive asking for sudo and a
  # re-login. A pasted permission error on the device still raises it; that
  # half is unit tested (`a_kfd_permission_symptom_still_raises_it_on_a_writable_device`
  # in crates/rocm-core/src/diagnose/linux.rs).
  #
  # The host is simulated like diagnose-40's: a `/dev/kfd` planted under the
  # scenario's own root, and stand-in `stat`, `id` and `getent` ahead of the
  # real ones, so the device's mode and owner, the user's groups and the groups
  # the host has are the scenario's on every lane. The Then step first checks
  # that the CLI's own inspection sees the device as writable by a user in no
  # GPU group, the state that used to raise the cause. Not `@requires-bare-metal`:
  # with the planted root a WSL2 lane examines the simulated machine, as it
  # does in diagnose-40.
  @id:diagnose-render-group-not-offered-for-a-writable-device @requires-os:linux
  Scenario: diagnose-92 - A GPU device the user can already open is not diagnosed as a group-membership problem
    Given a machine whose GPU compute device every user can read and write, with the user in no GPU group
    When the user asks the CLI to diagnose the machine, in machine-readable form
    Then adding the user to a GPU group is not offered as a cause

  # `rocm diagnose` printed a `usermod` line built from the device's owning
  # group (`video,video` here) while `rocm fix fix-4-render-group` ran its own
  # hard-coded `render,video`, so the user approved one command and got another.
  # Both now come from one resolver, which names only groups the host has. The
  # device belongs to `video`, not the usual `render`, which is where the two
  # used to differ. Simulated as in diagnose-92; the preview runs nothing, and
  # the stand-in `sudo` and `usermod` would only record and fail if it did.
  @id:diagnose-and-fix-propose-the-same-groups @requires-os:linux
  Scenario: diagnose-93 - The diagnosis and the fix it names propose adding the user to the same groups
    Given a machine whose GPU compute device belongs to the video group, which the user is not in
    When the user compares the diagnosis with a preview of the fix it names
    Then both propose adding the user to the device's own group, once, in the same command

  # A proposed remedy has to name a group that exists on the machine. When the
  # device belongs to a group the local group database does not name, `stat`
  # answers the literal `UNKNOWN`, and the diagnosis used to print that lookup
  # failure as a group the user could join. Fixed by #302 (EAI-8240): the
  # lookup failure now falls back to `render`. This guards the fix.
  #
  # The device is a plain file under a simulated host root and a stand-in `stat`
  # answers for it, and a stand-in `getent` holds the machine's group database
  # (`render` and `video`), so neither the lane's own groups nor its GPU matter:
  # this runs on every Linux lane, GPU or not -- WSL2
  # included, as `@requires-os:linux` matches a host whose `os_family` is
  # `linux` and WSL2's is. Every `rocm` call in the scenario carries the planted
  # host root.
  @id:diagnose-commands-name-a-real-group @requires-os:linux
  Scenario: diagnose-94 - Every group named in a diagnosis is one the machine recognises
    Given a machine whose GPU device belongs to a group the machine cannot name
    When the user diagnoses a device-permission failure on that machine
    Then every group named in the remedy exists on the machine

  # A GPU memory fault while vLLM fills its KV cache (ROCm/rocm-cli issue 1132).
  # Before fix-24 the catalog had nothing for these lines and the report said no
  # known misconfiguration matched. The symptom is the real shape of the log: the
  # HSA error on one line and vLLM's identity on its neighbours, as in a pasted
  # log. Like diagnose-80, @requires-os:linux and not @requires-bare-metal: the
  # checker is registered for linux and wsl and reads only the symptom text.
  @id:diagnose-recognises-a-vllm-gpu-memory-fault @requires-os:linux
  Scenario: diagnose-95 - A GPU memory fault during the vLLM KV-cache fill is recognised from its log text
    Given a user who hit a vLLM GPU memory fault while the KV cache was filled
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then the CLI reports the vLLM GPU memory fault as an established cause
    And the CLI can act on the fix named for the vLLM GPU memory fault

  # The other half. The HSA error is what any ROCm program prints when it
  # faults, and the remedy here is a vLLM flag, so the same fault with no sign of
  # vLLM in the text must not be blamed on it.
  @id:diagnose-does-not-blame-vllm-for-another-programs-gpu-fault @requires-os:linux
  Scenario: diagnose-96 - A GPU memory fault with nothing identifying vLLM is not attributed to it
    Given a user who hit a GPU memory fault in a program that is not vLLM
    When the user asks the CLI to diagnose that symptom in machine-readable form
    Then no vLLM GPU memory fault is reported

  # The fault line carries no sign of vLLM, which is why diagnose-96 does not
  # blame it. A user who says the paste came from vLLM has supplied what the text
  # lacks (as with the out-of-memory entry, diagnose-71), so it is recognised
  # without anyone editing the paste. Same text as diagnose-96, so the two
  # scenarios differ only in the engine being named.
  @id:diagnose-named-engine-claims-a-bare-gpu-memory-fault @requires-os:linux
  Scenario: diagnose-97 - A GPU memory fault is recognised as vLLM's when the user names the engine
    Given a user who pasted a GPU memory fault that does not name vLLM
    When the user asks the CLI to diagnose that symptom, naming vLLM as the engine it came from
    Then the CLI reports the vLLM GPU memory fault as an established cause

  # A framework build that lacks this GPU's kernels also shows up as HIP
  # refusing the kernel file it was given, and as rocBLAS or hipBLASLt not
  # finding the TensileLibrary file for the GPU's target. The assertion is that
  # the paste contributed to the architecture cause, not that the cause ranks
  # or matches: on a lane whose own torch covers its GPU, check_1_arch_not_in_wheel
  # subtracts 30, and each paste's keyword weight is above that, so the cause
  # stays listed and credited to the paste on every lane. One
  # runner would differ, and none in CI is known to: a desktop with an AMD APU
  # beside a discrete AMD GPU, no device mask, and a torch that covers the
  # discrete GPU only. There the architecture cause steps back for the
  # integrated-GPU cause, which the paste is credited to instead (the unit test
  # an_isa_error_beside_a_set_aside_igpu_ranks_fix_9_not_fix_1).
  @id:diagnose-invalid-kernel-file-is-traced-to-the-build-arch-list
  Scenario: diagnose-98 - An invalid kernel file error contributes to the framework-architecture cause
    Given a pasted error saying the GPU's kernel file is invalid
    When the user asks for a diagnosis with that paste, in machine-readable form
    Then the paste is reported as contributing to the cause it describes

  @id:diagnose-missing-tensile-library-is-traced-to-the-build-arch-list
  Scenario: diagnose-99 - A missing math-library kernel file contributes to the framework-architecture cause
    Given a pasted error saying the math library has no kernel file for the GPU
    When the user asks for a diagnosis with that paste, in machine-readable form
    Then the paste is reported as contributing to the cause it describes

  # The architecture cause names a PyTorch build for the GPU's own target, as
  # the alternative to reinstalling the torch that failed: a torch the CLI
  # cannot import may be one of the user's own, which only a reinstall where it
  # is fixes. The host is simulated as in diagnose-58, with a Strix Halo
  # (gfx1151) as its only GPU, a Python with no torch and llama.cpp binaries
  # that answer nothing ahead of the runner's, so neither the runner's card nor
  # its frameworks decide the remedy. The named command is then held to
  # existing and accepting the flag it is named with. A managed runtime's torch
  # gets the install as the line to run, which diagnose-104 covers.
  @id:diagnose-arch-remedy-installs-for-the-gpus-own-target @requires-os:linux
  Scenario: diagnose-100 - With no PyTorch the CLI can read, the remedy for an ISA error names a build for the GPU's own target
    Given a simulated Linux machine whose only GPU is a Strix Halo, with no PyTorch the CLI can import
    When the user diagnoses that machine with an error saying the GPU code does not match the GPU
    Then the architecture cause names the SDK install for that GPU's own target beside a reinstall of torch
    And the named SDK install command accepts the flag it is named with

  # On a desktop with an APU beside a discrete GPU, the integrated GPU is the
  # one the integrated-GPU cause advises hiding, and upstream PyTorch wheels do
  # not cover it. A torch that covers the discrete GPU is then not at fault,
  # and the architecture cause must not rank "reinstall torch" first with
  # nothing pasted. The desktop is simulated: a native Linux root whose kernel
  # topology has a gfx1103 and a gfx1100, a `rocminfo` stand-in that reports
  # the first as an APU, and a `python` stand-in whose torch lists gfx1100
  # alone. Every device mask is cleared, so a runner's own mask cannot decide
  # the answer.
  @id:diagnose-arch-cause-sets-aside-the-integrated-gpu @requires-os:linux
  Scenario: diagnose-101 - A PyTorch build that covers the discrete GPU is not blamed for the integrated one beside it
    Given a simulated desktop with an integrated and a discrete AMD GPU whose PyTorch covers only the discrete one
    When the user diagnoses that desktop with no GPU hidden from the runtime
    Then the architecture cause is not reported, and the integrated-GPU cause is

  # Once a device mask is set the user has chosen which GPU the runtime uses,
  # and which one an index names is not read, so the integrated GPU is judged
  # too. Its target is missing from the build, so the cause is reported, but
  # every line of its remedy is a comment: an install keyed on the integrated
  # GPU would leave a discrete GPU the user chose without kernels.
  @id:diagnose-arch-cause-judges-every-gpu-behind-a-device-mask @requires-os:linux
  Scenario: diagnose-102 - Behind a device mask, the architecture cause names the integrated GPU and runs nothing
    Given a simulated desktop with an integrated and a discrete AMD GPU whose PyTorch covers only the discrete one
    When the user diagnoses that desktop with a device mask set
    Then the architecture cause names the integrated GPU's target and gives no command to run

  # The HIP runtime honours CUDA_VISIBLE_DEVICES as well as its own masks, so a
  # GPU picked through it may already leave the integrated GPU hidden, and the
  # integrated-GPU cause cannot say the runtime sees both. It is still listed,
  # since the pairing itself is still there.
  @id:diagnose-igpu-cause-reads-cuda-visible-devices-as-a-mask @requires-os:linux
  Scenario: diagnose-103 - With a GPU picked through CUDA_VISIBLE_DEVICES, the integrated-GPU cause does not claim the runtime sees both GPUs
    Given a simulated desktop with an integrated and a discrete AMD GPU whose PyTorch covers only the discrete one
    When the user diagnoses that desktop with the GPU picked through CUDA_VISIBLE_DEVICES
    Then the integrated-GPU cause does not claim the runtime sees both GPUs

  # Where the torch judged is a managed runtime's, the architecture cause's
  # remedy installs PyTorch built for the GPU's own target as the line to run,
  # and its verify line reads the managed runtime that install makes. The host
  # is the simulated Strix Halo of diagnose-100, with a runtime record whose
  # interpreter answers the torch probe with an arch list that lacks gfx1151.
  # The advised command is then held to existing and accepting the flag it is
  # advised with.
  @id:diagnose-arch-remedy-installs-for-a-managed-runtime @requires-os:linux
  Scenario: diagnose-104 - For a managed runtime's PyTorch, the remedy installs a build for the GPU's own target
    Given a simulated Linux machine whose only GPU is a Strix Halo, with a managed runtime whose PyTorch lacks it
    When the user diagnoses that machine with an error saying the GPU code does not match the GPU
    Then the architecture cause tells the user to install the SDK for that GPU's own target
    And the advised SDK install command accepts the flag it is advised with

  # On the desktop of diagnose-101, an ISA error from the integrated GPU is
  # that GPU's to answer, by hiding it. rocBLAS follows its failure with the
  # list of library files it has, which names the discrete GPU's target too;
  # the paste is still the integrated GPU's.
  @id:diagnose-igpu-isa-error-goes-to-the-igpu-cause @requires-os:linux
  Scenario: diagnose-105 - An ISA error from the integrated GPU is credited to the integrated-GPU cause
    Given a simulated desktop with an integrated and a discrete AMD GPU whose PyTorch covers only the discrete one
    When the user diagnoses that desktop with rocBLAS's error for the integrated GPU pasted
    Then the paste is credited to the integrated-GPU cause, not the architecture cause

  # A machine with an AMD GPU and an NVIDIA GPU, simulated rather than required:
  # a stand-in `lspci` ahead on PATH lists one card of each vendor, and an empty
  # host root (the mechanism diagnose-40 uses) keeps the runner's KFD nodes out
  # and has a WSL2 lane examined as Linux. Every `rocm` run starts without the
  # runner's GPU-visibility variables and gets only the ones the scenario sets.
  # HIP reads CUDA_VISIBLE_DEVICES whenever HIP_VISIBLE_DEVICES is unset, so a
  # list set for the NVIDIA card also picks the AMD ones. With no error pasted
  # the entry is advice: it says what HIP reads without predicting which GPUs
  # that leaves, so it scores below the match threshold. Linux only: Windows
  # lists its GPUs through WMI, which no scenario stands in for, so the Windows
  # side of `check_26_mixed_vendor_gpus` is covered by the unit tests in
  # crates/rocm-core/src/diagnose/host.rs.
  @id:diagnose-mixed-vendor-cuda-list-reaches-hip @requires-os:linux
  Scenario: diagnose-106 - On a machine with AMD and NVIDIA GPUs, a CUDA device list that HIP reads is listed as advice with a plan that removes it
    Given a machine with an AMD GPU and an NVIDIA GPU, with a CUDA device list set and no HIP one
    When the user asks the CLI to diagnose that simulated machine, in machine-readable form
    Then the CLI lists the CUDA device list reaching HIP as advice, not as a cause
    And the fix named for it prints a plan that takes the list away from ROCm programs
    And once CUDA_VISIBLE_DEVICES is unset the entry is no longer listed

  # fix-9 says the runtime sees both AMD GPUs only when nothing narrows what HIP
  # sees, and a CUDA list HIP reads does. The simulated machine adds an AMD APU
  # (a Radeon 780M, which the marketing-name table places as an APU) to the one
  # in diagnose-106.
  @id:diagnose-igpu-entry-counts-a-cuda-list-hip-reads @requires-os:linux
  Scenario: diagnose-107 - With an APU, a discrete AMD GPU and an NVIDIA GPU, a CUDA device list keeps fix-9 from saying HIP sees both AMD GPUs
    Given a machine with an AMD APU, an AMD discrete GPU and an NVIDIA GPU, with a CUDA device list set and no HIP one
    When the user asks the CLI to diagnose that simulated machine, in machine-readable form
    Then the integrated-GPU entry does not say the runtime sees both AMD GPUs

  # vLLM refuses to start when HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES
  # differ, and `rocm serve` sets the first for its vLLM engine, so with a CUDA
  # list in the shell the refusal is this setting's on any machine: the pasted
  # error turns the advice into the cause, and the text report names its fix as
  # the next step. Same simulated machine as diagnose-106. The advice side of the
  # text report (never the top-ranked cause) is held by a unit test,
  # `the_mixed_vendor_entry_is_advice_and_keeps_the_upstream_route` in
  # diagnose/host.rs: on a real runner other host entries outrank the advice
  # score, so a scenario could not tell the two apart.
  @id:diagnose-mixed-vendor-vllm-refusal-is-the-cause @requires-os:linux
  Scenario: diagnose-108 - On a machine with AMD and NVIDIA GPUs, vLLM's refusal of differing device lists is reported as caused by the CUDA list
    Given a machine with an AMD GPU and an NVIDIA GPU, with a CUDA device list set and no HIP one
    When the user pastes "ValueError: Inconsistent GPU visibility env vars: HIP_VISIBLE_DEVICES='0' vs CUDA_VISIBLE_DEVICES='1'." into a diagnosis of that simulated machine, in machine-readable form
    Then the CLI reports the CUDA device list "1" as the established cause
    And the text report names its fix as the next step

  # An empty CUDA list, with HIP_VISIBLE_DEVICES unset, is the list HIP reads,
  # and it selects no GPU on any machine (rocclr's flag loader stores the empty
  # value as a space). A no-device error pasted under it is that setting's.
  @id:diagnose-mixed-vendor-empty-cuda-list-is-the-cause-of-no-device @requires-os:linux
  Scenario: diagnose-109 - On a machine with AMD and NVIDIA GPUs, a no-device error under an empty CUDA device list is reported as caused by it
    Given a machine with an AMD GPU and an NVIDIA GPU, with CUDA_VISIBLE_DEVICES set empty and no HIP one
    When the user pastes "RuntimeError: No HIP GPUs are available" into a diagnosis of that simulated machine, in machine-readable form
    Then the CLI reports the CUDA device list "" as the established cause

  # An empty HIP_VISIBLE_DEVICES is set, not unset: HIP reads it and sees no
  # GPU, so fix-9 must not say the runtime sees both AMD GPUs. Same simulated
  # machine as diagnose-107.
  @id:diagnose-igpu-entry-counts-an-empty-hip-list @requires-os:linux
  Scenario: diagnose-110 - With an APU, a discrete AMD GPU and an NVIDIA GPU, an empty HIP_VISIBLE_DEVICES keeps fix-9 from saying HIP sees both AMD GPUs
    Given a machine with an AMD APU, an AMD discrete GPU and an NVIDIA GPU, with HIP_VISIBLE_DEVICES set empty
    When the user asks the CLI to diagnose that simulated machine, in machine-readable form
    Then the integrated-GPU entry does not say the runtime sees both AMD GPUs

  # ROCMAI-915: an app that brings its own Python (ComfyUI, for one) can run a
  # CPU-only torch while the GPU sits idle, and `rocm diagnose` read only the
  # managed runtime's interpreter or the `python` on PATH. `--python` points
  # the framework checks at the app's environment. The environment's
  # interpreter is a stand-in that answers the torch probe as a CPU-only wheel
  # does, and the GPU is planted in the kernel topology, so no lane needs a
  # torch or a GPU. Linux only: the stand-in is a shell script. The planted
  # root has no `/dev/dxg`, so a WSL2 lane examines the planted machine too.
  @id:diagnose-python-flag-reads-a-project-envs-cpu-only-torch @requires-os:linux
  Scenario: diagnose-111 - Diagnosing a project's own Python environment reports its CPU-only torch and which interpreter was read
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CPU-only build
    And the user has activated that Python environment
    When the user diagnoses this machine for that Python environment
    Then the report opens with that environment's interpreter, named by --python, and its CPU-only torch
    And the wheel mismatch cause names the CPU-only torch and says to reinstall with the interpreter --python named
    And the CLI does not suggest diagnosing the activated environment with --python

  # The same environment, activated rather than named: `rocm diagnose` with no
  # flag does not read it as a project environment. With no managed runtime its
  # interpreter is first on PATH, so its torch is read as the PATH one: no
  # report header for it, and none of the checks kept for a project
  # environment, such as a CPU-only torch beside the AMD GPU. A note names the
  # `--python` command that does. The environment's folder has a space in its
  # path, so the command must be quoted to paste.
  # The forms for Windows (cmd.exe, PowerShell, and the variable-name fallback
  # for a path holding `$`, a backtick, `%` or `"`) have unit tests on the
  # quoting function but no scenario of their own: the stand-in interpreter is
  # a shell script and `Scripts\python.exe` cannot be one, so a Windows lane has
  # no environment to activate without a real Python, which these lanes do not
  # carry.
  @id:diagnose-virtual-env-is-named-not-read @requires-os:linux
  Scenario: diagnose-112 - Diagnosing from an activated Python environment names the command that checks it
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CPU-only build
    And the user has activated that Python environment
    When the user asks the CLI to diagnose that machine's state
    Then the report does not describe the activated environment as a project environment
    And the CLI names the command that diagnoses the activated environment, ready to paste

  # A path that holds no interpreter is refused rather than replaced by another
  # one: the user asked about that environment by name.
  @id:diagnose-python-flag-refuses-a-path-with-no-interpreter
  Scenario: diagnose-113 - Naming a Python environment that holds no interpreter is refused
    When the user diagnoses this machine for a Python environment that does not exist
    Then the CLI refuses, naming the path where it found no Python interpreter

  # `--python` reads an environment on this machine, so it is refused beside
  # `--distro`, which examines another machine, and beside `--report`, whose
  # payload describes the host and never one project. Both are usage errors
  # refused before the path is looked at, so the environment need not exist and
  # every lane runs them.
  @id:diagnose-python-flag-is-refused-with-distro
  Scenario: diagnose-114 - Naming a Python environment while examining another machine is refused
    When the user names a Python environment together with --distro
    Then the CLI refuses it as a usage error naming --python and --distro, before the path is looked at

  @id:diagnose-python-flag-is-refused-with-report
  Scenario: diagnose-115 - Naming a Python environment for a shared report is refused
    When the user names a Python environment together with --report
    Then the CLI refuses it as a usage error naming --python and --report, before the path is looked at

  # What `rocm diagnose` prints stays ASCII (ROCMAI-543), or a Windows console
  # on the OEM code page shows mojibake, and an environment's path is the
  # user's: an accented user or project name puts one outside ASCII. The report
  # escapes the letter; the hint names the `VIRTUAL_ENV` variable, since an
  # escaped path would not paste back. Linux only, as diagnose-111 and
  # diagnose-112 are.
  @id:diagnose-python-flag-reports-a-non-ascii-path-in-ascii @requires-os:linux
  Scenario: diagnose-116 - Diagnosing a Python environment in a folder with a non-ASCII name prints only ASCII
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment in a folder with a non-ASCII name, whose torch is a CPU-only build
    When the user diagnoses this machine for that Python environment
    Then the report names that environment's interpreter with the non-ASCII letter escaped, and prints only ASCII

  @id:diagnose-virtual-env-with-a-non-ascii-path-is-named-through-the-variable @requires-os:linux
  Scenario: diagnose-117 - An activated environment in a folder with a non-ASCII name is named through VIRTUAL_ENV
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment in a folder with a non-ASCII name, whose torch is a CPU-only build
    And the user has activated that Python environment
    When the user asks the CLI to diagnose that machine's state
    Then the CLI names the command that diagnoses the activated environment through VIRTUAL_ENV, and prints only ASCII

  # A fix command naming that kind of folder cannot be both ASCII and runnable:
  # pasted, the escaped name adds a folder that does not exist. fix-6 builds its
  # `export PATH` line from the ROCm install, so the install is planted in such
  # a folder; the line is printed escaped and commented out, and `--json` from
  # the same command holds it as built.
  @id:diagnose-a-fix-command-naming-a-non-ascii-folder-is-commented-out @requires-os:linux
  Scenario: diagnose-118 - A fix command that names a folder with a non-ASCII name is printed commented out, and --json holds it
    Given a simulated Linux machine with ROCm missing from PATH
    And the ROCm install it names is in a folder with a non-ASCII name
    When the user diagnoses that machine with a rocminfo not found symptom, as text and as JSON
    Then the PATH cause prints its commands naming that folder escaped and commented out, and prints only ASCII
    And the JSON from the same diagnosis holds those commands with the folder's real name

  # The other two builds with no ROCm in them: a CUDA wheel, and a CPU-only one
  # that runs on DirectML. Each is a different cause text for the same fix.
  @id:diagnose-python-flag-reads-a-project-envs-cuda-torch @requires-os:linux
  Scenario: diagnose-119 - Diagnosing a project's own Python environment reports its CUDA torch
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CUDA build
    When the user diagnoses this machine for that Python environment
    Then the wheel mismatch cause names the CUDA torch and says to reinstall with the interpreter --python named

  @id:diagnose-python-flag-reads-a-project-envs-directml-torch @requires-os:linux
  Scenario: diagnose-120 - Diagnosing a project's own Python environment reports its DirectML torch
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CPU-only build with torch-directml beside it
    When the user diagnoses this machine for that Python environment
    Then the wheel mismatch cause names the DirectML torch and says to reinstall with the interpreter --python named

  # The recipe `rocm fix fix-1-arch` prints is what a diagnosis of a torch read
  # from `--python` points at, and its `pip` lines are bare: they change
  # whichever environment is on PATH. Its notes say to run them as the
  # interpreter of the environment the diagnosis read.
  @id:diagnose-arch-fix-notes-name-the-interpreter-for-pip
  Scenario: diagnose-121 - The arch fix's notes tell the user to run its pip lines as the interpreter of the environment that was diagnosed
    Given a user who has chosen a known fix
    When the user previews that fix without applying it
    Then the printed notes say to run its pip lines as the diagnosed environment's interpreter

  # An environment the CLI itself manages is activated by `rocm engines shell`
  # and by a ComfyUI launch, and is the managed runtime's business, so the
  # note about `--python` is left out. Two places hold one: the CLI's data
  # folder, and the engine environments' root, which the
  # ROCM_CLI_ENGINE_ENVS_ROOT variable moves elsewhere. diagnose-112 is the
  # control: the same environment, kept anywhere else, is named.
  @id:diagnose-virtual-env-in-the-data-folder-gets-no-hint @requires-os:linux
  Scenario: diagnose-122 - Diagnosing from an activated environment in the CLI's own data folder does not suggest --python
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CPU-only build, kept in the CLI's own data folder
    And the user has activated that Python environment
    When the user asks the CLI to diagnose that machine's state
    Then the CLI does not suggest diagnosing the activated environment with --python

  @id:diagnose-virtual-env-under-the-engine-environments-root-gets-no-hint @requires-os:linux
  Scenario: diagnose-123 - Diagnosing from an activated environment under the engine environments' root does not suggest --python
    Given a machine with an AMD GPU planted in its kernel topology
    And a project Python environment whose torch is a CPU-only build, kept under the engine environments' root
    And the user has activated that Python environment
    When the user asks the CLI to diagnose that machine's state
    Then the CLI does not suggest diagnosing the activated environment with --python

  # A CUDA torch beside an AMD GPU is the wheel mismatch of diagnose-119, unless
  # an NVIDIA GPU is in the machine too: the torch may be meant for that card,
  # so the cause is not raised. The machine of diagnose-119 with an NVIDIA GPU
  # on its PCI bus added is the control.
  @id:diagnose-python-flag-leaves-a-cuda-torch-beside-an-nvidia-gpu-alone @requires-os:linux
  Scenario: diagnose-124 - A project environment's CUDA torch is not reported as a wheel mismatch on a machine that also has an NVIDIA GPU
    Given a machine with an AMD GPU planted in its kernel topology and an NVIDIA GPU on its PCI bus
    And a project Python environment whose torch is a CUDA build
    When the user diagnoses this machine for that Python environment
    Then the wheel mismatch cause is not reported

  # A device-visibility variable picks the GPU torch runs on, which `rocm
  # diagnose` cannot read. With a second AMD GPU that ROCm has no build for, the
  # CPU-only torch of diagnose-111 may be running on that one, so no ROCm
  # reinstall is named for it. diagnose-111 is the control: the same machine
  # and torch without the second GPU.
  @id:diagnose-python-flag-names-no-reinstall-behind-a-device-list-that-may-pick-an-unbuilt-gpu @requires-os:linux
  Scenario: diagnose-125 - A project environment's CPU-only torch is not reported as a wheel mismatch when a device list may leave a GPU ROCm has no build for
    Given a machine with an AMD GPU planted in its kernel topology
    And a second AMD GPU that ROCm has no build for planted beside it, with the HIP device list set to pick one
    And a project Python environment whose torch is a CPU-only build
    When the user diagnoses this machine for that Python environment
    Then the wheel mismatch cause is not reported

  # ROCMAI-912. An integrated GPU has no VRAM of its own: what it may allocate
  # is capped by `amdgpu.gttsize` (MiB), by `ttm.pages_limit` (4 KiB pages) and
  # by the BIOS carve-out. The two kernel parameters are in different units, so
  # a page limit below `gttsize x 256` silently caps the aperture however large
  # `gttsize` reads -- and the user, who can see both parameters set on
  # /proc/cmdline, has no way to tell. Naming the smaller ceiling is the single
  # most useful thing this entry does, which is why the fixture sets a gttsize
  # that is already the figure the CLI would recommend: the finding can only be
  # about the page limit.
  #
  # The machine is planted (`ROCM_CLI_TEST_HOST_ROOT`, honoured only by
  # `e2e-test-hooks` builds): a gfx1151 KFD node and DRM card for the
  # integrated GPU, a /proc/cmdline carrying the pair and a /proc/meminfo
  # reporting 128 GiB, so the advice is sized against a machine the lane does
  # not have. @requires-os:linux because these are Linux kernel parameters;
  # the catalog scopes the entry to bare-metal Linux for the same reason.
  #
  # No APU runs this entry on real hardware: no CI lane and no development
  # machine has one whose `gttsize` and `pages_limit` are set, so every check of
  # it here is simulated, and the by-hand check on a Ryzen APU is section 25 of
  # `docs/manual-testing.md`. The one outcome that stays unit-only is the
  # consistent-but-small pair the entry deliberately does not score
  # (`a_consistent_but_small_pair_scores_nothing_and_the_entry_says_so` in
  # `crates/rocm-core/src/diagnose/linux.rs`): it is a negative on a host shape
  # no fixture here plants, since these hosts carry either 128 GiB or, in
  # diagnose-129, no parameters at all.
  #
  # Run this cluster alone with
  # `cargo xtask e2e -- -n 'diagnose-(9[89]|10[0128]) '`.
  @id:diagnose-apu-page-limit-caps-the-aperture @requires-os:linux
  Scenario: diagnose-126 - An integrated GPU whose page limit undercuts its aperture is told which one decides
    Given an integrated-GPU machine whose GTT aperture and TTM page limit disagree with each other
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then the CLI names the page limit as the ceiling that really applies
    And the CLI offers a consistent pair sized to usable RAM, needing sudo and a reboot
    And the BIOS carve-out is given as advice rather than as a command to run
    And the report does not blame a discrete card the machine does not have

  # The other direction, and the reason diagnose-126 means anything: the same
  # planted machine with a page limit that covers its aperture, and the same
  # clean kernel log, is correctly configured. An entry that fired on the mere
  # presence of the parameters would pass diagnose-126 and fail here.
  @id:diagnose-apu-agreeing-limits-are-not-a-fault @requires-os:linux
  Scenario: diagnose-127 - An integrated GPU whose two limits agree is not told to change them
    Given an integrated-GPU machine whose GTT aperture and TTM page limit agree
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then no unified-memory cause is reported for that machine

  # The kernel's own verdict. When a host-memory reservation is refused, amdkfd
  # prints "SVM mapping failed, exceeds resident system memory limit" and the
  # model load stalls with nothing in userspace naming a cause. The kernel log
  # is read by running `journalctl`, not by reading a file, so the scenario
  # stands its own `journalctl` on the CLI's PATH.
  #
  # The second half is the honesty requirement: the probe reads a bounded
  # window of the log and keeps a bounded number of matches out of it, so a
  # failure from an earlier run is not there to find. The report must say the
  # recent log was read rather than that the machine never failed.
  @id:diagnose-apu-svm-mapping-failure-is-detected @requires-os:linux
  Scenario: diagnose-128 - An SVM mapping failure in the kernel log is reported, and its absence is not over-claimed
    Given an integrated-GPU machine whose kernel log reports an SVM mapping failure
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then the CLI reports the kernel's own SVM mapping failure as the cause
    When that machine's kernel log no longer carries the failure, and the CLI is asked again
    Then the report says only that the recent log was read, not that the machine never failed

  # The floor. Everything above is planted at 128 GiB, so the outcome a small
  # APU actually gets -- no figure at all -- was reachable only in unit tests
  # until now, and it is the one a user on an 8 GiB handheld meets first.
  #
  # The planted host has 7 GiB: below the 8 GiB floor, but above the break-even
  # where three quarters of RAM would still fit under the kernel's own ceiling.
  # That band is the one worth running end to end, because the entry has a
  # figure it could name and declines it on margin; a host below the break-even
  # is refused by arithmetic and would pass even if the floor did not exist.
  # Neither kernel parameter is set, which is the state such a machine ships in.
  @id:diagnose-apu-too-small-for-an-aperture @requires-os:linux
  Scenario: diagnose-129 - An integrated GPU with too little RAM is told so instead of being given a figure
    Given an integrated-GPU machine with too little RAM to be given an aperture
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then the CLI declines to name an aperture and says the machine is too small

  # A mixed machine. `amdgpu.gttsize` and `ttm.pages_limit` are host-wide and
  # the kernel log is matched by text, so on a host carrying a discrete AMD card
  # beside the integrated one nothing the entry reads can say which GPU the
  # complaint belongs to. The report has to disclose that rather than quietly
  # attribute it to the APU -- the finding is still worth making, and the
  # alternative of suppressing it on every mixed machine loses a real diagnosis.
  #
  # The parameters disagree exactly as in diagnose-126, so the only difference
  # between the two scenarios is the second card and the sentence it buys.
  @id:diagnose-apu-discrete-card-ambiguity-is-disclosed @requires-os:linux
  Scenario: diagnose-130 - A discrete card beside the integrated one is disclosed as a possible owner of the fault
    Given an integrated-GPU machine that also carries a discrete AMD card
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then the CLI names the page limit as the ceiling that really applies
    And the report says the discrete card may be the one that is complaining

  # The question a user who does not know which quantization to pick actually
  # has. A GGUF repository publishes the same model a dozen times over at sizes
  # that differ by a factor of five, and naming one of them is what the CLI used
  # to require. Naming the repository now answers for every quantization in it.
  #
  # The projector is the control: a repository's mmproj file is a GGUF, is not a
  # language model, and must neither be sized nor fetched. The request count is
  # the other one, and it is what pins the design decision behind the whole
  # feature: one header request per quantization, counted by the hub itself, is
  # what shows a header was read per file rather than one header's figures
  # repeated. The weights assertion beside it is a weaker claim deliberately --
  # the hub serves one fixture for every range request, so all three headers are
  # identical and each row's weights are its own declared length less that
  # shared offset. Three different figures therefore follow from three declared
  # sizes whether or not a header was fetched per file, which is exactly why the
  # connection count and not the figures is the proof a shortcut would break.
  #
  # Run the repository cluster alone with
  # `cargo xtask e2e -- -n 'diagnose-(56|10[3-7]) '`.
  @id:diagnose-a-bare-repository-answers-for-every-quantization
  Scenario: diagnose-131 - A repository named without a quantization is answered for every quantization it publishes
    Given a Hugging Face repository publishing three quantizations and a multimodal projector
    When the user asks the CLI whether that repository would run, in machine-readable form
    Then every quantization is answered in its own right, smallest first, and the projector is not among them
    And the endpoint was asked for the file list and one header per quantization

  # A header per quantization is a request per quantization, so a repository of
  # a hundred files would be a hundred requests. The cap stops the reading, and
  # the quantizations past it are rows that say why they were not read rather
  # than rows left out -- an answer that silently listed only the ones it read
  # would read as the whole repository.
  #
  # The request count is the assertion that matters: the wording can be printed
  # by a build that went on fetching regardless.
  #
  # This is the only one of the three "not estimated" reasons covered end to
  # end, and the carve-out is deliberate rather than an omission. The budget
  # running out and a header the hub refuses both need one file's request to
  # fail or stall while its siblings succeed, and the stand-in hub serves every
  # file from a single fixture with no way to single one out; adding that is a
  # hub extension this change does not make. Both are covered by unit tests in
  # `crates/rocm-core/src/gguf_source.rs`, including the classifier that tells
  # the hub's own refusal from the clock. Said here so that comparing the three
  # reasons against this file does not read as two of them being forgotten.
  @id:diagnose-a-repository-past-the-probe-cap-says-which-were-not-read
  Scenario: diagnose-132 - A repository with more quantizations than one command reads stops asking and says which it did not read
    Given a Hugging Face repository publishing fifteen quantizations
    When the user asks the CLI whether that repository would run, in machine-readable form
    Then the quantizations past the cap are reported as not estimated, with the reason
    And the endpoint was asked for no more headers than the cap allows

  # The empty case, which must not read like a complete one. A repository whose
  # only GGUF is a multimodal projector has nothing a context estimate applies
  # to, and a table with no rows under it would read as "nothing fits". It says
  # which kind of nothing it found, and reads no header to find out: the file
  # list alone settles it, as diagnose-52 relies on for a projector named
  # exactly.
  @id:diagnose-a-repository-of-only-projectors-has-nothing-to-size
  Scenario: diagnose-133 - A repository whose only GGUF files are multimodal projectors is told it holds no language model
    Given a Hugging Face repository that holds only a multimodal projector
    When the user asks the CLI whether that repository would run, in machine-readable form
    Then the CLI says the repository holds no language model, and no header was read

  # The two sentences a person reads off a repository answer, and the only ones
  # of it a machine never sees: the heading above the table and the plan under
  # it. diagnose-131 to diagnose-133 ask in `--json`, where no heading is
  # rendered, and they plant no GPU -- so on a hosted runner nothing is
  # measured, every row reads "not compared", and both sentences take their
  # other branch. Neither was reached by any scenario before this one.
  #
  # So this plants a discrete card with memory of its own, and asks the
  # fifteen-quantization repository of diagnose-132 in the form a person reads.
  # Both halves of the fixture are load-bearing. The card is what makes the
  # rows comparisons rather than bare requirements, so the heading exists at
  # all; and the cap leaves three of the fifteen unread, which is what makes
  # the heading's denominator and the row count different numbers -- a heading
  # counting rows would say fifteen over a table where three say they were
  # never read. The same unread rows are why the plan may not say "the largest
  # that fits": the largest files are the ones the cap dropped, and a maximum
  # over files this command never saw would be a claim it has no basis for.
  #
  # @requires-os:linux for the reason diagnose-81 is: the simulation seam the
  # card is planted through re-roots Linux paths only. It is otherwise ungated
  # and runs on the blocking mock lane.
  @id:diagnose-a-repository-answer-counts-and-plans-from-what-it-compared @requires-os:linux
  Scenario: diagnose-134 - A repository answer on a machine with measurable memory counts and plans from what it actually compared
    Given a Hugging Face repository publishing fifteen quantizations
    And a machine whose only GPU is a discrete card with memory of its own
    When the user asks the CLI whether that repository would run, and reads the report
    Then the heading counts the quantizations that were compared, not every row of the table
    And the plan offers the largest quantization it read that fits, and says that is what it is

  # The other kind of nothing, and the likeliest one to meet a real user: an
  # ordinary repository that publishes no GGUF at all, named with
  # `--model owner/repo` by someone who assumed it held one. diagnose-133 is
  # its sibling and covers the projectors-only half of the same branch; this is
  # the half that says "no GGUF file" instead, and the two send a reader
  # somewhere different -- "convert or find a GGUF build" against "this one has
  # no language model in it".
  #
  # It reads no header either, for the same reason: the file list settles it.
  @id:diagnose-a-repository-with-no-gguf-file-has-nothing-to-size
  Scenario: diagnose-135 - A repository that publishes no GGUF file at all is told so, rather than told it holds only projectors
    Given a Hugging Face repository that publishes no GGUF file at all
    When the user asks the CLI whether that repository would run, in machine-readable form
    Then the CLI says the repository holds no GGUF file, and no header was read

  # The third of the three answers the kernel-log read can give, and the only
  # one with no scenario until now: not "a failure was found" (diagnose-128's
  # first half) and not "the window was read and held none" (its second), but
  # "there was no window". The code keeps the three apart deliberately --
  # `svm_evidence`'s own comment says so -- because the claim being corrected
  # is a claim about what was looked at, and a host whose log nobody could open
  # must not be told what a scan of it found.
  #
  # It is the common case, not an edge: `kernel.dmesg_restrict=1` is the
  # Debian/Ubuntu/Fedora default, so an unprivileged run lands here, and a
  # container is refused the read even as root. Both readers are planted to
  # exit non-zero, because it is the *exit status* of the `dmesg` fallback that
  # separates "could not be read" from "read, and empty" -- a fake exiting 0
  # with no output would plant the clean case and prove nothing.
  #
  # The parameters disagree exactly as in diagnose-126, so the entry still has a
  # finding to carry; an unreadable log scores nothing and must neither create
  # a verdict nor destroy one. Numbered after the repository cluster rather
  # than beside diagnose-126..115 because the indexes are declaration-ordered.
  @id:diagnose-apu-unreadable-kernel-log-is-not-reported-as-clean @requires-os:linux
  Scenario: diagnose-136 - A kernel log that could not be read is reported as unread rather than as clean
    Given an integrated-GPU machine whose kernel log cannot be read at all
    When the user asks the CLI to diagnose that machine's memory limits, in machine-readable form
    Then the report says the kernel log could not be read, rather than that it was clean

  # The repository answer on the host it was built for, which no scenario asked
  # before this one. diagnose-134 plants a discrete card, and the ones before it
  # plant no GPU at all -- so every repository scenario so far has read the
  # dedicated-VRAM wording or no memory sentence at all, and the shared-pool
  # branch of the same sentence was never rendered end to end.
  #
  # It matters more here than on any other surface. An integrated GPU's figure
  # is a ceiling on memory shared with the operating system, not VRAM it owns,
  # and the single-file and curated paths have disclosed that for several
  # releases. The whole-repository path printed a bare "fits: about N needed"
  # against the same pool and said nothing -- so the APU user this feature was
  # added for was the one user it withheld the caveat from.
  #
  # The assertion is the disclosure beside a real verdict, not the verdict: a
  # host whose pool could not be read reaches "not compared" and would satisfy
  # a looser check without ever rendering the branch. The aperture is planted
  # readable for that reason, as diagnose-81 plants it.
  #
  # @requires-os:linux for the reason diagnose-134 is: the seam the GPU is
  # planted through re-roots Linux paths only.
  @id:diagnose-a-repository-answer-on-an-apu-discloses-the-shared-pool @requires-os:linux
  Scenario: diagnose-137 - A repository answer on an integrated GPU says the pool it compared against is shared with the operating system
    Given a Hugging Face repository publishing three quantizations and a multimodal projector
    And a machine whose only GPU is integrated and shares system memory
    When the user asks the CLI whether that repository would run, and reads the report
    Then the repository answer says the pool is shared with the operating system, not dedicated VRAM

  # Most `rocm` commands check whether the active runtime has an update before
  # they run, at most once every 12 hours. When that check finds no Python it
  # can use, it used to say so on standard output, in front of a `--json`
  # document, and the document stopped parsing. Any `--json` command is open to
  # it, so the check is held quiet; this scenario stands for them all,
  # `diagnose` being where the line was first seen.
  #
  # The machine is that of diagnose-104, with the check left switched on: a
  # runtime is registered, so the check is due, and the only Python on the PATH
  # is a stand-in that cannot serve it, which is what makes the check say so.
  # Nothing else is on the PATH and managed Python is off, so the check ends
  # there on any runner, without reaching the network. The scenario has a cache
  # folder of its own, so a record from an earlier run cannot make the check
  # skip, and it reads the check's record to see that the check did run.
  @id:diagnose-json-has-nothing-ahead-of-it-from-the-startup-update-check @requires-os:linux
  Scenario: diagnose-138 - A startup update check that finds no usable Python leaves --json output as one document
    Given a simulated Linux machine whose only GPU is a Strix Halo, with a managed runtime and no Python it can use
    When the user diagnoses this machine in machine-readable form with the startup update check on
    Then the startup update check ran and found no Python it could use
    And the output is a single JSON document and nothing else

  # `rocm diagnose` and `rocm examine` read one detector for the SDK, so a machine
  # whose ROCm Core SDK came from the distribution is one machine to both. What
  # `rocm diagnose --report` says about the installed ROCm is its `rocm` field: the
  # release, or `none` where no SDK was found, which is what it said of such a
  # machine before the distribution's package was read. The report needs a GPU the
  # compatibility matrix lists, planted through the host-root seam; the runner's
  # own `/opt/rocm` would still be read, hence no usable GPU. Linux only.
  @id:diagnose-recognises-a-distribution-packaged-sdk @requires-os:linux @requires-no-gpu
  Scenario: diagnose-139 - A diagnosis report names a distribution-packaged ROCm Core SDK instead of reporting none
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    And the machine has a GPU the compatibility matrix lists
    When the user asks the CLI what that machine's report would carry in machine-readable form
    Then the report names the distribution's ROCm release and does not say none

  # An AMD driver repository labels the install method `repo-native` whatever else
  # is installed, so the report cannot tell the distribution's SDK from that label.
  # A package whose version cannot be read leaves nothing else to tell it by.
  @id:diagnose-recognises-a-distribution-packaged-sdk-beside-an-amd-repository @requires-os:linux @requires-no-gpu
  Scenario: diagnose-140 - A diagnosis report counts an unversioned distribution-packaged ROCm Core SDK beside AMD's driver repository
    Given an Ubuntu machine with a ROCm Core package whose version cannot be read
    And the machine has AMD's driver repository configured
    And the machine has a GPU the compatibility matrix lists
    When the user asks the CLI what that machine's report would carry in machine-readable form
    Then the report says a ROCm release is installed without naming it, rather than none

  # `rocm diagnose --distro` inspects a WSL distribution from the Windows host by
  # running one script inside it with `wsl.exe`, under one limit for the whole run.
  # A `rocminfo` that never finished inside the distribution used to end as that
  # limit: the command refused with "could not inspect" and every fact the script
  # had read was lost. Now only the GPU listing is cut off and the diagnosis is made
  # from the rest. The machine is a stand-in `wsl.exe` on the PATH that lists one
  # distribution and runs the script it is given for real, against a planted
  # distribution root whose release is Ubuntu 22.04, below the supported floor, a
  # fact the script reads after the point where `rocminfo` hangs. It runs on Linux
  # (a WSL guest included, whose own `wsl.exe` the planted one precedes); on Windows
  # the real `wsl.exe` is the one found. The run lasts the script's own limit for
  # `rocminfo`, about fifteen seconds, which cannot be shortened from outside.
  @id:diagnose-distro-with-a-rocminfo-that-never-finishes-is-still-diagnosed @requires-os:linux
  Scenario: diagnose-141 - A WSL distribution whose rocminfo never finishes is still diagnosed from the facts read beside it
    Given a WSL distribution below the supported release whose rocminfo never finishes
    When the user diagnoses that distribution in machine-readable form
    Then the diagnosis completes and does not refuse the inspection
    And the diagnosis reports the distribution's release as below the supported floor

  # diagnose-08 has no terminal on any stream and diagnose-16 has one on all
  # three; this is the one between them, a person at a terminal who pipes the
  # command's output into another (`rocm fix ... | tee fix.log`). The question
  # would go into the pipe where nobody reads it, so the fix is refused the way
  # it is for a script, with the same exit code, and nothing is asked. It is the
  # one prompting command that used to ask here: every other one already refused.
  # Linux-only and @requires-bare-metal for the reasons diagnose-08 gives.
  @id:diagnose-fix-refuses-when-its-output-is-piped @requires-os:linux @requires-bare-metal
  Scenario: diagnose-142 - A fix run from a terminal with its output piped is refused rather than asked about
    Given a user who has chosen a fix that would change the machine
    When the user asks the CLI to apply it from a terminal with its output piped, without agreeing to the change
    Then the CLI refuses and explains that it needs agreement
    And the CLI did not ask for confirmation
    And the file the fix would have changed is untouched
