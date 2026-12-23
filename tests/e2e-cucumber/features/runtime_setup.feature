Feature: Runtime configuration

  # The acceptance criterion for the runtime-only default, kept engine-agnostic
  # on purpose: every GPU lane must check that a fresh install registers,
  # activates, still carries an inference engine, and omits the compiler
  # toolchain. Pinning this to one engine would drop that check on the lanes
  # where that engine is not the effective one.
  #
  # The last two Thens are the same fact from the two surfaces that can
  # disagree: what the install recorded, and what the diagnostic tells the user
  # it recorded. The toolchain is now something a user can end up without, so
  # `rocm examine` staying silent about it is its own defect.
  #
  # ROCMAI-780. This is also the one real install that runs with no flag, so it
  # is where a plain `rocm install sdk` is held to ending with a summary that
  # says which version and target is now active, and to leaving the package plan
  # out: a first-run user could not tell from 30-odd lines of metadata that the
  # install had worked. The summary's version and target are compared with what
  # `rocm runtimes list` shows for the active runtime, so a summary of the right
  # shape over a runtime that was never activated fails. Scenario
  # `runtime-install-sdk-verbose-ends-with-the-summary` holds `--verbose` to the
  # same ending with the plan present.
  @id:runtime-install-sdk-active @requires-gpu @nightly
  Scenario: runtime-01 - Installing the SDK makes it the active runtime
    Given a machine with no CLI-managed runtimes
    When the user installs the SDK
    Then a runtime is registered
    And the runtime is set as active
    And the install ends by naming what was installed as the active runtime and what to run next
    And the install output leaves out the package plan
    And the runtime includes an inference engine
    And the runtime excludes the compiler toolchain
    And the inspection reports the active runtime has no compiler toolchain

  # Dogfooding #17: re-provisioning was observed writing inside the previous
  # runtime, producing a recursively nested `runtimes/wheel/.../runtimes/wheel/`
  # path that bloats paths and breaks `services/*.log` globs. Assert the active
  # runtime's folder path has no such recursive segment. GPU-gated (needs a real
  # install so the folder path is populated).
  @id:runtime-path-not-nested @requires-gpu
  Scenario: runtime-02 - The managed runtime path is not nested inside another runtime
    Given a managed runtime is active
    When the user inspects the system in full detail
    Then the managed runtime folder path is not recursively nested

  # The SDK and the engine share one Python environment and both write torch into
  # it, so a second `install sdk` could leave a torch that one of the two cannot
  # use. Every health surface still reported `ready` and the install still exited
  # 0 — the first signal was a serve failure naming neither. The runtime now
  # settles on the SDK's build of the release the engine pins, so this asserts the
  # outcome that actually matters rather than the wording of a check: can the
  # runtime still reach the GPU afterwards. Needs a real SDK install, a real engine
  # install, and a second SDK install, so it runs on the nightly GPU lane.
  # `@requires-engine:vllm` because only vLLM shares the runtime environment;
  # Lemonade manages its own.
  #
  # The second Then is not a restatement of the first. A runtime the alignment never
  # touched can still open a device, so the device check alone cannot distinguish
  # "settled correctly" from "skipped entirely" — and skipping is the regression the
  # gate in front of the settle step would produce. Only the alignment block
  # separates them, and it is the one part of this path with no other e2e coverage.
  # It reads the block's verdict rather than one string, because a torch that has
  # already run a GPU kernel with this SDK is kept instead of rewritten and reports
  # a `retained_*` verdict — settled, with nothing installed.
  # On a ROCm 10.x runtime the vLLM install pins torch itself and the engine's own
  # metadata declares none, so the verdict is `not_applicable (vllm does not pin
  # torch)`; the step accepts it only after asking the runtime's interpreter that
  # the installed vLLM really requires no torch.
  # Nothing compared a pin there, and the device check only proves torch can run a
  # kernel, so the same step also imports torch, torchvision, vLLM and its compiled
  # extensions in the runtime: a reinstall that leaves a torch and torchvision pair
  # unable to register their operators, or a torch the vLLM build does not match,
  # fails here instead of passing and breaking every serve.
  @id:runtime-sdk-reinstall-keeps-engine-consistent @requires-gpu @requires-engine:vllm @nightly
  Scenario: runtime-03 - Reinstalling the SDK leaves the installed engine able to use the GPU
    Given a managed runtime with an inference engine already installed
    When the user installs the SDK again
    Then the runtime can still use the GPU
    And the torch alignment settled rather than being skipped

  # `ROCM_CLI_DISABLE_TORCH_ALIGNMENT` is the exit for the machine where the stack
  # the alignment settles on — the SDK's build of the release the engine pins —
  # does not work. That stack is not validated against the supported matrix, and
  # the alignment runs on every path that installs an engine, so without the
  # opt-out a torch the user installed deliberately is replaced again by the next
  # command and the only remaining exit is to stop using the CLI.
  #
  # Nothing asserted it from the user's side. The unit tests reach the gate
  # directly, and a gate that is honoured in isolation but bypassed by the install
  # path around it looks identical to a working one from every surface a user can
  # see. This is the same reinstall as scenario 4 with the opt-out set, so what
  # differs between them is exactly the variable.
  #
  # Four claims, because the opt-out is only coherent if all four hold: torch
  # was not rewritten by the alignment; the SDK install itself did not rewrite
  # it either — it hands `uv` the torch requirements too, so
  # before it honoured the opt-out the engine's torch was replaced by the SDK's
  # build in the same command that reported the opt-out, and a GPU on which that
  # build opens no device failed the install; the divergence the opt-out
  # deliberately leaves behind is not then sold back to that user as a runtime to
  # repair by reinstalling the engine — an instruction that would undo what they
  # asked for; and the checks the opt-out does not suppress still run, because it
  # suppresses the correction, not the diagnosis.
  #
  # Same lane as scenario 4 and for the same reasons: a real SDK install and a
  # real engine, on the serialized nightly GPU runners. `@requires-engine:vllm`
  # because only vLLM shares the runtime environment the alignment writes into.
  @id:runtime-torch-alignment-opt-out @requires-gpu @requires-engine:vllm @nightly
  Scenario: runtime-04 - Opting out of the torch alignment keeps the torch the user installed
    Given a managed runtime with an inference engine already installed
    And the user has opted out of realigning torch
    When the user installs the SDK again
    Then the torch alignment reports the opt-out instead of rewriting torch
    And the SDK install leaves the torch the runtime held as it was
    And the install does not offer to reinstall the engine over the kept torch
    And the runtime's device health is still reported

  # The GPU E2E lanes no longer install the shared runtime once and keep it
  # forever: `xtask e2e-prewarm` asks `rocm update` whether the channel index has
  # published a newer version, and installs it side-by-side when it has (EAI-8057).
  # That makes CI depend on the freshness line this scenario pins. A unit test on a
  # hand-written fixture cannot catch the renderer drifting away from the parser —
  # only running the real command can, which is why this is a scenario and not just
  # an xtask test. Cheap enough for the per-PR lanes: one CLI call against the
  # already-installed shared runtime. `status=error` is an ACCEPTED outcome, so an
  # offline runner reports honestly instead of flaking.
  @id:runtime-update-reports-freshness @requires-gpu
  Scenario: runtime-05 - The update check reports the active runtime's freshness
    Given a managed runtime is active
    When the user checks for runtime updates
    Then the report states the runtime's freshness against the channel index

  # The install used to record the path it was handed rather than the folder the
  # files land in, so reaching `data/runtimes` through a link made the runtime name
  # a folder that disappeared with the link — taking every console-script shebang
  # in the environment with it, while the files stayed where they were written
  # (rocm-cli#315). The E2E harness itself creates exactly that link when a scenario
  # opts into the shared pre-warmed runtime, so the shared tree on a runner was the
  # thing being poisoned. Previewing the install is enough to pin this and needs no
  # GPU and no download: the planned folder is resolved before the preview prints
  # it, so a regression shows up in the plan. `--family` is supplied because
  # without a GPU there is no target to detect.
  #
  # `@nightly` is not about this scenario's own cost — it runs in about eight
  # seconds, nearly all of it resolving the channel index. It is that the no-GPU
  # mock lane runs 64 scenarios at once, and that much concurrent network work is
  # enough to push `eai-7960-gen-tps-held-after-scrape-failure` and
  # `eai-7960-gen-tps-expiry-boundary` past the validity window they assert on
  # (measured: both fail 3/3 with this scenario on the mock lane, and pass with the
  # very same scenario once the suite is serialized). Those two are timing-fragile
  # under load, which is their own problem to fix; until then this runs on the
  # nightly lanes, where a GPU is present and scenarios are serialized.
  @id:runtime-install-records-the-real-folder @nightly
  Scenario: runtime-06 - Previewing an install through a linked runtimes folder names the real folder
    Given a machine whose runtimes folder is a link to somewhere else
    And a uv is already installed
    When the user previews an SDK install
    Then the planned runtime folder is inside the folder the link points at
    And the planned runtime folder is not expressed through the link

  # Linux-only: the step adopts a standard `/opt/rocm` install with a Unix python
  # path. On Windows those paths don't exist (the CLI resolves `/usr/bin/python3`
  # to a bogus `C:/usr/bin/python3` and errors on the missing path before it can
  # emit the install-type guidance), so the scenario's premise doesn't hold there.
  @id:runtime-adopt-preexisting-rejected @requires-os:linux
  Scenario: runtime-07 - Adopting a pre-existing ROCm install is rejected with guidance
    Given a machine with a standard ROCm install
    When the user tries to adopt the existing install
    Then the adoption is refused
    And the error explains which install types can be adopted

  # Both channels resolve from one aggregate index each, so the provenance the
  # preview prints is the whole of what the user can check before committing to a
  # multi-GiB install. This pins the nightly half: the source that was selected,
  # the version that came back from it, and the layout generation that source was
  # read as. With no pin that is the newest layout's nightly index
  # (`nightly.repo.amd.com`); runtime-31 pins the earlier stream. `--family` is
  # an exact arch so the scenario needs no GPU, and `@nightly` because it
  # resolves the real index over the network — the same cost that keeps scenario
  # runtime-06 off the unserialized mock lane.
  @id:runtime-resolve-canonical-nightly @nightly
  Scenario: runtime-08 - Previewing a nightly SDK install reports the newest layout's provenance
    Given a uv is already installed
    When the user dry-runs a nightly SDK install for a known family
    Then the SDK preview reports next-layout nightly provenance

  # The release channel is where this went wrong in the field (rocm-cli#271). The
  # resolver read a per-family index, `repo.amd.com/rocm/whl/{family}`, which is
  # frozen at 7.13.0 and has no device payloads at all, so every release install
  # got a stale SDK and a bare `rocm[libraries,devel]` — no GPU backend in it.
  # Both halves are fixed by the same model: one flat aggregate index for the
  # channel (now `stable.repo.amd.com` for an unpinned install; runtime-32 pins
  # the earlier release stream), and the device payload for the chip this host
  # actually has.
  #
  # The obvious regression test for that history is the one that does not work.
  # Asserting the broken per-family URL is *absent* passes with the bug present:
  # the old resolver only ever printed a candidate it failed on, and the stale
  # per-family index succeeded, so the URL never reached stdout either way. These
  # Thens assert the positives instead — which source was selected, which version
  # came back from it, which device payload the plan asks for. On the old resolver
  # the first reports a per-family URL and the second finds no device payload.
  #
  # The two Thens are not one claim split in half. A preview can name the right
  # source and still ask for the wrong payload — that is exactly what the earlier
  # attempt at this fix did on Instinct hosts, resolving the aggregate correctly
  # and then requesting every device wheel ROCm publishes. Only the second Then
  # separates them.
  #
  # `@requires-gfx-target` is narrower than `@requires-gpu`: this preview only
  # needs a detected chip name and never opens the device. It therefore runs on
  # WSL hosts that can read the Windows-side target before ROCm passthrough is
  # ready, while mock hosts with no target skip it.
  @id:runtime-resolve-canonical-release @requires-gfx-target
  Scenario: runtime-09 - Previewing a release SDK install resolves the newest layout's aggregate for this GPU
    Given a machine with an AMD GPU
    And a uv is already installed
    When the user dry-runs a release SDK install for this host
    Then the SDK preview reports next-layout release provenance
    And the SDK preview requests the device payload for this host's GPU

  # `rollback` can only ever undo one step, not walk a history. A unit test on
  # `render_long_help()` proves clap renders the NOTE, but not that the built
  # binary prints it to a real user (examine.feature:15-18 sets this precedent
  # for `--help` text). No runtime state needed, so this runs on the mock lane.
  @id:runtime-rollback-help-states-single-level-limit
  Scenario: runtime-10 - Stating rollback's single-level limit in --help
    When the user asks for rollback help
    Then the help states that rollback remembers only one runtime

  # Installing over the active default managed runtime must not silently
  # displace it. Outside an interactive terminal (as every e2e invocation
  # is here), `install sdk` with neither consent flag must refuse rather than
  # proceed, and the refusal has to name the flag the caller should actually
  # reach for: `--approve-replacing-active-default`, not `--yes`, which would
  # additionally approve a `sudo` system-package install no script can answer.
  # GPU-gated because the precondition needs a GPU to have a runtime active.
  # The refusal is not free: the gate reports the version relation, so
  # it runs after the Python launcher is resolved and the channel index is read.
  # Both are already warm here — the `Given` installed a runtime, so the launcher
  # resolves to the saved managed Python rather than bootstrapping uv, and the
  # index read is cached — but on a cold host the launcher step can still fetch.
  # What the refusal does bail before is the SDK and torch download and any
  # change on disk.
  @id:runtime-install-sdk-overwrite-requires-yes @requires-gpu
  Scenario: runtime-11 - Reinstalling the SDK over an existing runtime without consent is refused
    Given a managed runtime is active
    When the user reinstalls the SDK without confirming
    Then the reinstall is refused
    And the error explains how to approve the replacement non-interactively

  # Companion to Scenario runtime-11: with --yes the same reinstall proceeds and the
  # runtime stays registered and active afterward. Nightly-gated in addition to
  # GPU because, unlike Scenario runtime-11, this exercises a real second SDK install.
  # The registered/active Thens hold from the Given alone, so the approval Then
  # is what actually distinguishes this from a no-op: it fails if --yes ever
  # regresses to a refusal or silently takes the fresh-install path.
  @id:runtime-install-sdk-overwrite-with-yes @requires-gpu @nightly
  Scenario: runtime-12 - Reinstalling the SDK over an existing runtime with --yes proceeds
    Given a managed runtime is active
    When the user reinstalls the SDK with --yes
    Then the install reports that --yes approved replacing the existing runtime
    And a runtime is registered
    And the runtime is set as active

  # The case a family-and-channel-scoped gate waved through. Activation is
  # global — whatever finishes installing last becomes the active default, no
  # matter which family it was built for — so installing a family this host has
  # never held displaces the active runtime exactly as a same-family reinstall
  # does, and has to ask exactly as loudly. Scenario runtime-11 cannot catch
  # this: it reinstalls the same family, so it passes under both the old
  # family-scoped gate and this one.
  #
  # No `@nightly` despite the second family: like Scenario runtime-11 this is a
  # refusal, so it bails before the multi-GiB download and costs a resolve, not
  # an install. The third Then is what separates a correct refusal from an
  # unrelated failure (a bad family name would also exit non-zero and could also
  # name the consent flags in a usage line): only the real gate names the
  # runtime it would replace.
  #
  # `@requires-os:linux` because the second family has to arrive by the tarball
  # format to reach the gate at all, and tarball installs are refused outright on
  # Windows. A wheel install picks its device payload from the GPU this host
  # reports and refuses a family that target does not belong to *before* the
  # consent gate — correctly, since that install could never have worked — so on
  # a GPU host the wheel path answers with a target error and the displacement
  # never comes up. The tarball path takes the family it is given, consults no
  # host target, and reaches the same gate. What is lost on Windows is this
  # cross-family case only: Scenario runtime-11 still covers the refusal there.
  @id:runtime-install-sdk-other-family-requires-yes @requires-gpu @requires-os:linux
  Scenario: runtime-13 - Installing a different GPU family while a runtime is active is refused without consent
    Given a managed runtime is active
    When the user installs a different GPU family without confirming
    Then the reinstall is refused
    And the error explains how to approve the replacement non-interactively
    And the error names the active default runtime it would replace

  # `--yes` approves two unrelated things: replacing the active default runtime,
  # and running `sudo` to install required system packages such as OpenMPI for
  # vLLM. ROCm CLI's own non-interactive surfaces (chat, MCP, the dashboard)
  # spawn `rocm` with null stdin, so they need the first and can never answer a
  # password prompt for the second; they pass the narrow flag instead. A reader
  # who believes the two flags are synonyms will reach for `--yes` from a script
  # and get a sudo prompt nothing can answer, so `--help` has to state the
  # difference (Scenario runtime-10 sets the precedent for pinning help text
  # that a unit test on `render_long_help()` cannot prove reaches a real user).
  # No runtime state needed, so this runs on the mock lane.
  @id:runtime-install-sdk-help-separates-consents
  Scenario: runtime-14 - Stating that the non-interactive consent flag does not approve sudo in --help
    When the user asks for SDK install help
    Then the help offers a consent flag that does not approve system-package installs

  # `rocm --yes <request>` prints the planned command twice — once under `request
  # plan`, once under `execution` — and the two deliberately disagree: the plan
  # render is shared with the no-`--yes` review path, which must never hand a
  # human a pre-approved command, so the replacement consent is injected only
  # after it. What the operator sees, though, is a consent flag appearing on the
  # command that runs and nowhere on the command they were shown, which reads as
  # something approved behind their back. The `note:` under the execution
  # `tool_call:` is the only place that difference is explained, and it is
  # command output, so a unit test on the renderer does not discharge it.
  #
  # The three Thens are one claim only if the note can be trusted on its own. It
  # cannot: a note saying "this differs from the plan above" is a lie if the two
  # lines actually agree, and a plan line that already carried the flag would
  # make the note false without changing its text. So the first two Thens pin the
  # difference the third one describes.
  #
  # The install itself must not run — on the GPU lanes this request resolves to a
  # real multi-GiB SDK pull — and these assertions are about output the CLI
  # prints *before* it dispatches. The Given makes the first step of `install
  # sdk` (finding a Python) fail, which is deterministic, offline, writes
  # nothing, and happens after the header is on stdout. That is also why the When
  # tolerates a non-zero exit. No runtime state needed, so this runs on the mock
  # lane and every other lane identically.
  @id:runtime-freeform-yes-discloses-injected-consent
  Scenario: runtime-15 - Disclosing the consent added to a natural-language install approved with --yes
    Given the CLI cannot reach a usable Python
    When the user approves a natural-language SDK install with --yes
    Then the request plan shows an install command carrying no replacement consent
    And the executed command carries the replacement consent
    And the execution section says the consent came from the user's --yes

  # Lemonade's llama.cpp backend re-pins itself to match the ROCm SDK rocm-cli
  # actually installed (Tier 1: point the pinned build at it; Tier 2: the newest
  # build that ships an archive for that ROCm version; revert to the packaged
  # default if neither verifies). The unit tests exercise that state machine
  # directly against injected install/align steps, but nothing else asserts that
  # `rocm engines install lemonade` ends with a ROCm backend paired with the SDK
  # on a real GPU -- this is the one part of that path with no other e2e
  # coverage.
  #
  # Which route a lane takes depends on its SDK. A release SDK other than
  # Lemonade's packaged pin (2026.47.1's TheRock 10.1.0) is meant to be aligned,
  # with the CLI saying so. An SDK that already is the packaged pin (ROCm 10.1)
  # needs no alignment and gets none; a nightly SDK is never aligned and keeps
  # the packaged pin. The Then accepts each route and fails a revert, or an
  # alignment the install does not report: it reads the pin the installed
  # runtime tree holds and compares it with the active runtime's version.
  # `--reinstall` re-extracts the packaged embeddable, resetting
  # `backend_versions.json` to its pinned defaults, so this does not depend on
  # what an earlier scenario left in a shared runtime tree.
  #
  # `@requires-engine:lemonade` because vLLM shares the SDK's own runtime
  # environment and has no llama.cpp backend to align; `@nightly` for the same
  # reason as the vLLM torch-alignment scenarios above -- a real managed SDK
  # and a real backend download, not something to repeat on every PR.
  #
  # The advice `rocm serve` prints for a missing llama-server is `rocm engines
  # install lemonade --reinstall`. The Givens install Lemonade and delete the
  # selected backend's llama-server, so the last Then can only pass if the
  # reinstall put it back. Only the selected backend's binary is deleted, so a
  # general damaged-runtime repair is not tested, and the Linux direct route,
  # where that advice mostly fires, is not exercised here.
  @id:runtime-lemonade-backend-alignment-reported @requires-gpu @requires-os:windows @requires-engine:lemonade @nightly
  Scenario: runtime-16 - Reinstalling Lemonade pairs its ROCm backend with the active SDK
    Given a managed runtime is active
    And the lemonade engine is installed
    And the selected Lemonade backend's llama-server binary has been deleted
    When the user reinstalls the lemonade engine
    Then Lemonade's ROCm backend is paired with the active SDK
    And the selected Lemonade backend's llama-server binary is installed

  # `ROCM_CLI_DISABLE_LEMONADE_BACKEND_ALIGNMENT` is the exit for a hand-edited
  # `backend_versions.json` -- the alignment runs on every Lemonade install, so
  # without the opt-out a manual pin is silently overwritten the next time the
  # engine is installed. Mirrors the vLLM torch-alignment opt-out (scenario 4)
  # and its reasoning: a gate honoured only by the unit tests looks identical to
  # a working one from every surface a user can see, so this asserts it from the
  # CLI's own output -- the second Then does the enforcement proving (it reads
  # the packaged pin and checks for the alignment/revert log lines); the first
  # Then only proves the CLI read the variable and named it, which is a weaker
  # claim on its own. Same lane as scenario 16 and for the same reason -- a real
  # managed SDK and a real backend, on the serialized nightly GPU runners.
  @id:runtime-lemonade-backend-alignment-opt-out @requires-gpu @requires-engine:lemonade @nightly
  Scenario: runtime-17 - Opting out of the Lemonade backend alignment keeps the packaged pin
    Given a managed runtime is active
    And the user has opted out of realigning Lemonade's backend
    When the user reinstalls the lemonade engine
    Then the CLI reports that Lemonade's backend alignment was skipped by the opt-out
    And the packaged pin survives the install

  # The other half: that a runtime installed without the toolchain can actually
  # serve. vLLM compiles Triton kernels at runtime, which is the case most
  # likely to need `devel`, so it is the one worth proving end to end.
  @id:runtime-install-sdk-serves-without-toolchain @requires-gpu @requires-engine:vllm @nightly
  Scenario: runtime-18 - A runtime-only SDK install serves vLLM inference
    Given a machine with no CLI-managed runtimes
    When the user installs the SDK
    Then the runtime excludes the compiler toolchain
    When the user serves a model on GPU from the installed runtime
    And the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model

  # gfx90c -- the Vega iGPU in Renoir/Lucienne/Cezanne/Barcelo APUs -- has no
  # TheRock build. It used to normalize through the loose `gfx90` arm to the
  # data-center family `gfx90X-dcgpu`, so on a Ryzen 4000/5000 laptop a plain
  # `rocm install sdk` resolved a data-center SDK for a mobile iGPU.
  #
  # The honest scenario would run on such a laptop, and there is no lane with
  # one: no CI runner has a Vega APU, and detection reads real sysfs/WMI with no
  # override to fake a target with (see `detect_host_gfx_target`). What is
  # reachable from any lane is the refusal through the other door the user can
  # open -- naming the target explicitly. The two doors do not print the same
  # sentence (`unsupported_host_gpu_message` says "detected"; this one names
  # where the target was asked from), but they share the wording the Thens pin
  # and both are gated on the same `gfx_target_has_no_rocm_build`.
  #
  # So this scenario is evidence that the refusal reaches the user intact
  # through the `--family` door. The detected-host door -- the one a real Ryzen
  # 4000/5000 laptop opens -- has no end-to-end lane at all; it is covered at
  # unit level only.
  #
  # The scenario is evidence about the *mapping* too, but only transitively,
  # and only because of how the predicate is written: it answers `true` only
  # when `normalize_therock_family` also answers `None`, so deleting the gfx90c
  # arm there turns the refusal off at both doors at once. Were the predicate to
  # name gfx90c on its own, the explicit door would keep refusing from its own
  # copy of the target name and this scenario would stay green through exactly
  # the regression it exists to catch. Both halves of that are measured, not
  # assumed -- see the mutant list above `gfx_target_has_no_rocm_build_names_only_gfx90c`
  # in crates/rocm-core/src/gfx_target.rs. The direct, non-transitive evidence about the mapping is
  # the unit tests, and `no_rocm_build_implies_no_therock_family` is what keeps
  # the predicate from drifting away from it.
  #
  # Asserting only that the command fails would pass on the old code too: an
  # unrecognized `--family` already fell through to host detection and failed on
  # the no-GPU lane for an unrelated reason. So the Thens pin which refusal it
  # is. The first catches a reopened catch-all: with the gfx90c arm gone the
  # target resolves to `gfx90X-dcgpu` and no refusal is printed, so "no ROCm SDK
  # build" is absent however the run then ends. The second guards the weaker
  # failure where a refusal is printed but still dangles a family name in front
  # of the user.
  #
  # ROCMAI-550 added a third Then. Having taken every package family away, the
  # refusal now has to leave the user somewhere to go, and it points at `rocm
  # examine`. That is a remediation line naming a command, so AGENTS.md §3 wants
  # it asserted where the refusal is actually produced rather than only against
  # the formatter -- this is the one door of the two that a lane can open, so it
  # is asserted here. It also pins the negative: this branch refuses a requested
  # target before probing the host at all, so it must not predict which backend
  # serving would use on a runner whose own GPU is ROCm-capable.
  @id:runtime-install-sdk-refuses-unsupported-gpu-target
  Scenario: runtime-19 - Asking for a GPU target ROCm does not build is refused outright
    When the user dry-runs an SDK install for the gfx90c Vega iGPU
    Then the install is refused as having no ROCm build for that GPU
    And the refusal offers no package family to install instead
    And the refusal points at examining what this host supports

  # When the machine already has its own (unmanaged) ROCm and that ROCm is newer
  # than the SDK the install picks, the preview says why the older SDK is
  # selected. Such a host often reports its version with a packaging build
  # number on the end, which must not stop the CLI from reading it.
  #
  # Linux-only: `--format tarball` is rejected outright on Windows. Hermetic:
  # the catalog is a loopback fixture and `--family` is named, so no GPU and no
  # network are needed and this runs on the ordinary E2E lane.
  #
  # Technical details: the host install is planted under the scenario's root
  # and exported as ROCM_PATH; its `.info/version` reads `10.5.1-33`. The
  # catalog serves one release tarball, ROCm 10.0.0, for `gfx120X-all`.
  @id:runtime-install-preview-notes-newer-host-rocm @requires-os:linux
  Scenario: runtime-20 - Previewing an install on a host with newer ROCm explains why the older SDK is selected
    Given a release tarball catalog whose newest ROCm is older than the host's
    And a machine whose own ROCm install reports a newer version with a packaging build number
    When the user previews a tarball SDK install
    Then the preview explains that the host's newer ROCm is passed over for the selected SDK
    And the preview installed no runtime

  # A host version the CLI cannot read is "can't tell", and "can't tell" is
  # never "newer". The regression this pins: a suffix that merely starts with a
  # digit was dropped whole, so the host was read as a plain, newer release and
  # the preview claimed so. runtime-20 is what makes the absence below
  # evidence: it shows the same preview printing the note when the host
  # version is readable and newer.
  #
  # Technical details: `.info/version` reads `10.5.1-33rc1`, which with its
  # suffix dropped would be `10.5.1`, newer than the catalog's 10.0.0.
  @id:runtime-install-preview-ignores-unreadable-host-rocm @requires-os:linux
  Scenario: runtime-21 - Previewing an install on a host whose ROCm version cannot be read makes no newer-host claim
    Given a release tarball catalog whose newest ROCm is older than the host's
    And a machine whose own ROCm install reports a version with an unreadable build suffix
    When the user previews a tarball SDK install
    Then the preview selects the newest SDK in the catalog
    And the preview does not claim the host's ROCm is newer
    And the preview installed no runtime

  # The `tool_call:` lines `rocm <request>` prints are the command the operator
  # reviews before re-running with `--yes`, and the one that then runs. Their
  # quoter used to wrap a value only when it held whitespace, so a folder whose
  # name carries a lone `'` rendered bare and left a line no shell can parse —
  # the operator was shown something that denotes no argv at all. The
  # assertion reads each line back through a POSIX word-splitter and demands
  # `--prefix` followed by exactly the requested folder: what the line has to
  # mean, rather than one spelling of it. (A space alone does not distinguish
  # the two quoters on this surface — the old one wrapped whitespace — which is
  # why the folder name carries a quote.)
  #
  # The argv the dispatched install receives is not observable here: the Given
  # stops it on its first step, as in runtime-15, and for the same reasons —
  # offline, instant, writes nothing, identical on every lane. The executed
  # `tool_call:` line is the closest observable account of it.
  @id:runtime-freeform-prefix-with-quote-is-one-argument
  Scenario: runtime-22 - A natural-language install into a folder named with a quote keeps the folder one argument
    Given the CLI cannot reach a usable Python
    When the user approves a natural-language SDK install into a folder whose name has a quote
    Then the request plan names that folder as a single argument
    And the executed command names that folder as a single argument

  # A preview is a promise that nothing on the machine changes. On a host with
  # no usable Python the install needs one, and the preview used to go and get
  # it: it downloaded a managed `uv`, had `uv` install Python, and saved that
  # Python's path in the configuration, all before printing a plan. The assistant's
  # `install_sdk_dry_run` tool reaches the same code. Now the preview reports that
  # a managed Python would be prepared and prepares nothing.
  #
  # The preview's own note says it prepared nothing, so the Then checks that note
  # and the state together. The evidence is the recording `uv`: the CLI reaches
  # it only by going on to prepare a Python, so its log not existing means no
  # preparation was attempted, with no network needed. Beside it the Then checks
  # that no managed tools folder and no configuration exist; a tool archive in the
  # scenario's cache is checked too, but only as a backstop, since the stand-in
  # `uv` is returned before any download could start. The first Then shows the
  # preview still got as far as a plan, so the absences are not just a command
  # that stopped early.
  #
  # The guarantee is the canonical layout's. A preview of a ROCm 10 or newer wheel
  # resolves its package versions with `uv pip compile` and so can fetch the
  # managed `uv` (creating the `tools` folder) on a clean host, though it still
  # prepares no Python; this scenario is not that case and does not claim it.
  #
  # Linux only: the empty-`PATH` host is built for the Linux search order. The
  # decision itself is unit-tested against an injected resolver environment on
  # every platform, the Windows CI job included
  # (`a_dry_run_decides_from_an_injected_environment_on_every_platform` in
  # `apps/rocm/src/therock/python.rs`, which needs no interpreter); the Windows
  # search order and a Windows run of this preview are not covered by a test.
  #
  # Technical details: the fixture serves one canonical release index, `PATH` is a
  # single empty folder, `ROCM_CLI_UV_BINARY` names a stand-in that appends its
  # arguments to a log file, and `ROCM_CLI_CACHE_DIR` is a folder of this
  # scenario's own, so a tool archive left in the cache the suite shares across
  # scenarios and runs cannot trip the backstop check.
  @id:runtime-install-preview-prepares-no-python @requires-os:linux
  Scenario: runtime-23 - Previewing an SDK install on a host with no usable Python prepares no Python
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    When the user previews a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the preview says a real install would prepare a managed Python
    And the preview prepared no Python, as it says
    And the preview installed no runtime

  # A preview must not announce a plan the install would refuse.
  # `ROCM_CLI_MANAGED_PYTHON_VERSION` can name a Python other than the one the
  # wheels need (3.12 for this layout); a real install prepares it, finds its
  # wheel tag is wrong and refuses. The preview refuses by the same rule instead
  # of saying it would prepare 3.13, and still prepares nothing on the way to
  # refusing, which the last Then checks against the folders, as runtime-23 does.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23. The tag rule is
  # unit-tested on every platform
  # (`a_managed_python_version_is_read_as_the_wheel_tag_it_reports` in
  # `apps/rocm/src/therock/python.rs`).
  @id:runtime-install-preview-refuses-unusable-managed-python @requires-os:linux
  Scenario: runtime-24 - Previewing an SDK install is refused when the install would refuse the managed Python version
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the managed Python version is overridden to 3.13
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the install fails
    And the preview is refused because the install would refuse that Python

  # The sibling of runtime-24 for the policy refusal. A preview must not say what
  # a real install would do on a path where it would do nothing. Here the host's
  # only Python cannot serve the install and managed Python is switched off with
  # `ROCM_CLI_DISABLE_MANAGED_PYTHON_BOOTSTRAP`, so a real install refuses; the
  # preview used to print that it would use ROCm CLI's managed Python first. It
  # now prints the finding about the PATH Python, neutrally, and then the same
  # refusal as the install, with no line predicting anything. The state is checked
  # as in runtime-23. Every other combination of PATH Python, saved Python,
  # bootstrap policy and version override is pinned by the unit test
  # `a_dry_runs_whole_python_output_follows_one_decision_in_every_state` in
  # `apps/rocm/src/therock/python.rs`, which asserts each row's complete output.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23, with `fake-python`
  # planted on it as the unusable interpreter.
  @id:runtime-install-preview-refuses-disabled-managed-python @requires-os:linux
  Scenario: runtime-25 - Previewing an SDK install is refused when managed Python is disabled and the host's Python is unusable
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the only Python on the host's path is not usable
    And managed Python bootstrap is disabled
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the install fails
    And the preview is refused because managed Python is disabled, without a promise

  # `rocm runtimes adopt --python` takes the environment folder from where the
  # interpreter sits: the folder that holds its `bin` (or `Scripts`) folder. An
  # interpreter anywhere else has no environment folder to infer, and a guess (the
  # interpreter's grandparent, which is what the command used to adopt) would
  # register a folder that is not an environment as a runtime. The command refuses
  # instead and names the flag that supplies the folder; nothing is saved.
  #
  # Linux-only: the stand-in interpreter is a POSIX shell script. The "adopts with
  # --root" half is covered by the unit test
  # `adopt_request_without_an_inferred_root_asks_for_root`, which shows an explicit
  # root clears the refusal; adopting for real needs a genuine ROCm SDK environment.
  @id:runtime-adopt-outside-a-venv-asks-for-root @requires-os:linux
  Scenario: runtime-26 - Adopting a Python that sits outside any environment's bin folder asks for --root
    Given a Python interpreter that sits outside any environment's bin folder
    When the user adopts that interpreter without naming an environment folder
    Then the adoption is refused
    And the refusal asks for the environment folder with --root
    And no runtime is registered

  # A preview of a ROCm 10 or newer wheel has `uv pip compile` choose the torch
  # and torchvision versions: nothing else does, and the plan's package specs, its
  # runtime key and its command are made of them. When a `uv` is already there the
  # preview must still run it, so the plan is the one a real install would print.
  # This pins that half of the contract next to runtime-28, where no `uv` is there,
  # so that skipping the step on a clean host cannot become skipping it everywhere.
  #
  # The recording `uv` is the one named by `ROCM_CLI_UV_BINARY`, so it counts as
  # present, and it answers `uv pip compile` with the fixture's four pinned
  # versions. Its log is the evidence the compile ran, once, and the plan
  # carries the versions it printed.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23 (the Python the
  # preview would prepare is not what this scenario is about).
  @id:runtime-install-preview-of-rocm-10-uses-the-uv-that-is-present @requires-os:linux
  Scenario: runtime-27 - Previewing a ROCm 10 SDK install with a uv already present resolves the package versions with it
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv answers uv pip compile with the ROCm 10 fixture's versions
    When the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0
    Then the preview requests the gfx1200 device extras
    And the preview resolved the versions with the uv that was present
    And the preview installed no runtime

  # A preview is a promise that nothing on the machine changes, and runtime-23 held
  # the Python half of it. The other half is `uv`: a preview of a ROCm 10 or newer
  # wheel used to go and fetch the managed `uv` (creating the data folder's `tools`
  # folder) because `uv pip compile` is the one step that knows the torch and
  # torchvision versions. On a host with no `uv` the preview now runs nothing and
  # downloads nothing. It prints what it can know without `uv` (the ROCm version,
  # the torchaudio pin, the requirements `uv` would be asked about), says in a
  # `resolution_note:` line and a progress line what it did not do, and marks the
  # lines made from the missing versions as not resolved rather than printing a
  # guess. A real install and `rocm update` still fetch `uv` as they always did.
  #
  # The Then checks the message and the state together: with no `uv` to log, the
  # evidence is the folders. No managed `tools` folder, no tool archive in the
  # scenario's own cache, no saved configuration, and no torch version anywhere in
  # the output, so the unresolved lines are not covering for a guess. runtime-27
  # is the other polarity: with a `uv` present the compile still runs.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23. The decision is
  # unit-tested for every combination of layout, who may fetch `uv` and whether one
  # is present by `the_version_step_is_decided_by_layout_access_and_a_present_uv_alone`
  # in `apps/rocm/src/therock/resolve/uv_access.rs`, and the plan's wording (written
  # by `apps/rocm/src/therock/wheel_plan.rs`) by the tests in
  # `apps/rocm/src/therock/resolve/wheel.rs`, on every platform.
  @id:runtime-install-preview-of-rocm-10-fetches-no-uv @requires-os:linux
  Scenario: runtime-28 - Previewing a ROCm 10 SDK install on a host with no uv fetches none and says what it did not resolve
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no uv and no usable Python
    When the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0
    Then the preview says it did not resolve the ROCm 10 package versions, as it says
    And the preview installed no runtime

  # ROCm 10 installs use Python 3.14 because vLLM, flash-attn and amd-aiter for
  # ROCm 10 exist for it alone, but the SDK and PyTorch wheels are published for
  # older Pythons too. `--python-version` lets an install that does not need vLLM
  # pick one. The preview must plan what the install would do with it: the
  # requested interpreter and its wheel tag, not the default's, with the same
  # resolution as runtime-27. Only the plan is asserted here; no scenario runs
  # resolution with the chosen interpreter.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23.
  @id:runtime-install-preview-of-rocm-10-honours-python-version @requires-os:linux
  Scenario: runtime-29 - Previewing a ROCm 10 SDK install with --python-version plans that Python and not the default
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv answers uv pip compile with the ROCm 10 fixture's versions
    When the user previews a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0 on Python 3.12
    Then the preview plans Python 3.12 and its cp312 wheel tag and not the default

  # The flag is a choice among the interpreters the layout is published for, so a
  # request for one it is not published for is refused instead of ignored: a
  # canonical (ROCm 7) install, whose one interpreter is 3.12. This scenario covers
  # that refusal; the ROCm 10 refusal (a Python the index has no wheels for) is
  # unit-tested only. The refusal names the Python that is allowed, and nothing is
  # prepared on the way to it.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23. Each combination of
  # layout and version is also unit-tested on every platform
  # (`python_version_is_a_choice_among_the_layouts_published_pythons` in
  # `apps/rocm/src/therock/python.rs`).
  @id:runtime-install-refuses-python-version-it-cannot-honour @requires-os:linux
  Scenario: runtime-30 - Previewing an SDK install with a --python-version the layout is not published for is refused
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release on Python 3.13
    Then the install fails
    And the preview is refused because the layout has no wheels for that Python, and prepared none

  # The other half of runtime-08. The newest layout took over the nightly channel
  # on 2026-08-23; the earlier stream (`rocm.nightlies.amd.com`) stopped the day
  # before, so a build from before then exists only there. Pinning one must
  # keep resolving it, from that stream and read as that stream's layout, rather
  # than failing against the newest layout's index. `@nightly` for the same
  # reason as runtime-08: it resolves the real index.
  @id:runtime-resolve-earlier-nightly @nightly
  Scenario: runtime-31 - Previewing a nightly SDK install pinned to an earlier build reports the earlier stream's provenance
    When the user dry-runs a nightly SDK install pinned to a build from the earlier stream
    Then the SDK preview reports canonical nightly provenance

  # The other half of runtime-09: an earlier ROCm 7 release is published only on
  # the earlier stream (`repo.amd.com`), so pinning one has to keep reading it,
  # while the unpinned install of runtime-09 reads the newest layout. Same
  # `@requires-gfx-target` as runtime-09, since the preview detects the chip.
  @id:runtime-resolve-earlier-release @requires-gfx-target
  Scenario: runtime-32 - Previewing a release SDK install pinned to an earlier ROCm 7 release reports the earlier stream's provenance
    Given a machine with an AMD GPU
    When the user dry-runs a release SDK install pinned to an earlier ROCm 7 release
    Then the SDK preview reports canonical release provenance

  # ROCMAI-437. When Lemonade's ROCm backend cannot be aligned to the active ROCm
  # version, the install reverts to the pinned backend and force-reinstalls it.
  # The revert leaves the pin different from the active version, so before the
  # failure was remembered every later install (and every `rocm serve` that
  # installs Lemonade) ran both tiers' downloads and the forced reinstall again.
  # The first install here is the failure; the second is the one under test.
  # The failure is remembered for 24 hours; the unit tests in
  # engines/lemonade/src/backend_alignment.rs cover expiry, another ROCm
  # version, an unreadable record, a failed install
  # after the skip, and the opt-out.
  #
  # Technical details: the version the alignment targets is overridden to
  # 7.99.0 through the `rocm/e2e-test-hooks` variable
  # ROCM_E2E_LEMONADE_ALIGNMENT_TARGET_VERSION, so every tier fails on every lane
  # without planting a runtime in the shared runtime tree. The same variable stops
  # the engine's lookup of which llama.cpp builds ship an archive from answering:
  # an honest lookup finds that none ships 7.99.0 and skips the alignment, so no
  # tier would fail and nothing would be recorded. The Given's reinstall
  # starts from a clean runtime tree; that `--reinstall` removes the record, as
  # the notice says, is unit-tested by
  # `reinstall_removes_the_record_of_a_failed_alignment` in
  # engines/lemonade/src/install.rs, since on a fresh runner there is no record
  # for this scenario's reinstall to remove. Same lane as runtime-16 and
  # runtime-17: a real managed SDK and real backend downloads. `@requires-bare-metal` because under WSL2
  # Lemonade selects its Vulkan backend and never attempts the alignment.
  @id:runtime-lemonade-backend-alignment-failure-remembered @requires-gpu @requires-bare-metal @requires-engine:lemonade @nightly
  Scenario: runtime-33 - A Lemonade backend that could not be aligned is not retried by the next install
    Given a managed runtime is active
    And the active ROCm version is one Lemonade publishes no backend build for
    And reinstalling Lemonade has already failed to align its backend to that version
    When the user installs the Lemonade engine
    Then the install reuses Lemonade's pinned backend without trying the alignment again
    And the user is told the alignment failed and how to try it again

  # A preview is not allowed to succeed on a plan the real install refuses. A
  # real wheel install needs the exact `device-<target>` of the GPU it runs on and
  # refuses without one; the preview used to print a whole plan (carrying
  # `device-<undetermined>` in its package specs) and exit 0, and the refusal then
  # sent the user back to `--dry-run`. Now the preview prints the same plan, says a
  # real install would fail and why, and exits non-zero.
  #
  # `@requires-no-gpu`: on a host that detects a GPU the target is determined and
  # the preview is rightly a success. The real install's refusal text (no
  # `--dry-run` advice, the command it names is `rocm examine`) is asserted by the
  # unit test `the_undetermined_target_refusal_offers_no_dead_end` in
  # `apps/rocm/src/therock.rs`; a real install here would first have to prepare a
  # Python.
  @id:runtime-install-preview-refused-without-a-gpu-target @requires-no-gpu
  Scenario: runtime-34 - Previewing an SDK install on a host with no GPU target fails the way the install would
    Given a canonical release pip index fixture
    When the user tries to preview a wheel SDK install for family gfx120X-all pinned to an earlier ROCm 7 release
    Then the install fails
    And the preview says a real install would fail for want of a GPU target, and still shows the plan

  # ROCMAI-783. On a host where no AMD GPU is visible, a plain `rocm install
  # sdk` used to open with "Re-run with an explicit package family" and 17
  # family names, and only a second failure, after the user had picked one,
  # showed the real cause. The first failure now says that no GPU was detected,
  # names the likely cause, and points at `rocm diagnose` before it offers any
  # family.
  #
  # The refusal names `rocm diagnose` as the way to find the cause, so the
  # scenario also runs it and requires a ranked cause: a pointer to a command
  # that found nothing would not clear what printed it. No `--family` is passed,
  # so the refusal comes from host detection. `@requires-no-gpu` because a
  # runner with a GPU resolves a family and never reaches it, and
  # `@requires-os:linux` because the likely-cause line and `rocm diagnose`'s
  # ranking are the Linux ones, and `@requires-bare-metal` because a WSL host
  # with the Windows-side driver reports its gfx target even when the distro has
  # no path to the device, so the install resolves a family there (the
  # Strix Halo WSL2 lane did) while the harness counts that host as GPU-less.
  # The WSL and Windows cause lines are covered by
  # `no_detected_gpu_message_names_cause_and_diagnose_before_families` in
  # apps/rocm/src/therock/family.rs only.
  @id:runtime-install-sdk-without-gpu-names-cause @requires-no-gpu @requires-bare-metal @requires-os:linux
  Scenario: runtime-35 - An SDK install on a host with no visible GPU says why and points at diagnose
    When the user installs the SDK without naming a package family
    Then the install is refused because no AMD GPU was detected
    And the refusal names the likely cause and `rocm diagnose` before any package family
    And running `rocm diagnose` reports a ranked cause

  # ROCMAI-783. The second refusal, from a pinned install whose device target
  # cannot be determined, said to run `rocm examine` and nothing more. When the
  # cause is that no GPU target was detected it now also names `rocm diagnose`,
  # and the scenario runs it for a ranked cause. Bare-metal Linux only, for the
  # reasons runtime-35 gives: a WSL host reports a target of another family, which
  # `rocm diagnose` does not rank, so that refusal leaves the pointer out
  # (`the_undetermined_target_refusal_names_diagnose_only_for_a_missing_gpu` in
  # `apps/rocm/src/therock.rs`).
  @id:runtime-install-preview-refusal-points-at-diagnose @requires-no-gpu @requires-bare-metal @requires-os:linux
  Scenario: runtime-36 - A refused SDK install for want of a GPU target points at diagnose
    Given a canonical release pip index fixture
    When the user tries to preview a wheel SDK install for family gfx120X-all pinned to an earlier ROCm 7 release
    Then the install fails
    And the refusal says no GPU target was detected and points at `rocm diagnose`
    And running `rocm diagnose` reports a ranked cause

  # ROCMAI-1850. runtime-35 and runtime-36 name `rocm diagnose` and leave the user
  # to run it. The refusals now also quote the finding it ranks first, with no
  # prompt: `rocm diagnose` only reads the machine, so there is nothing to ask
  # consent for, and a script, CI and an agent get the same text as a terminal.
  # The exit code is unchanged. The quoted line is "ranked first", not "the reason
  # no GPU was found", because the catalog ranks every finding on the host. The
  # host is simulated, an empty host root, so this runs on any Linux runner, GPU
  # or not, and is the guard for the family refusal in
  # `unresolved_family_message` (apps/rocm/src/therock/family.rs), which no unit
  # test drives through a real probe. The message's wording and its order are pinned
  # by `no_detected_gpu_message_quotes_what_diagnose_ranks_first_after_the_pointer`.
  @id:runtime-install-sdk-without-gpu-quotes-what-diagnose-ranks-first @requires-os:linux
  Scenario: runtime-37 - An SDK install with no visible GPU quotes the finding diagnose ranks first
    Given a simulated Linux host that has no AMD GPU and is not WSL2
    When the user installs the SDK without naming a package family on that host
    Then the install is refused because no AMD GPU was detected
    And the refusal quotes what `rocm diagnose` ranks first on that host
    And the refusal asked no question and still failed

  # ROCMAI-1850. The same for the second refusal, a pinned earlier build whose
  # device target cannot be determined (`undetermined_target_refusal` in
  # apps/rocm/src/therock.rs), which the preview reports and a real install makes.
  @id:runtime-install-preview-quotes-what-diagnose-ranks-first @requires-os:linux
  Scenario: runtime-38 - A refused SDK preview for want of a GPU target quotes the finding diagnose ranks first
    Given a canonical release pip index fixture
    And a simulated Linux host that has no AMD GPU and is not WSL2
    When the user tries to preview a wheel SDK install for family gfx120X-all pinned to an earlier ROCm 7 release
    Then the install fails
    And the refusal says no GPU target was detected and points at `rocm diagnose`
    And the refusal quotes what `rocm diagnose` ranks first on that host
    And the refusal asked no question and still failed

  # The install's own output ends in a device check, which shows that torch can
  # open a GPU, and runtime-01 reads the manifest only for the compiler toolchain.
  # Nothing asked a fresh runtime what someone using the SDK asks first: does
  # `rocm_sdk` report a version and the GPU targets it carries, does it find the
  # HIP and hipBLAS libraries as files on disk, does the manifest say the SDK
  # imported and name the distributions it is made of, and are PyTorch and the SDK
  # distributions installed in the runtime's interpreter. The Thens read that
  # interpreter and the manifest, not the text the install printed, so they hold
  # when that text is reworded. A real SDK install on a GPU host, on the serialized
  # nightly lanes with runtime-01.
  @id:runtime-install-sdk-leaves-a-working-sdk @requires-gpu @nightly
  Scenario: runtime-39 - A freshly installed SDK runtime resolves its libraries and records what it holds
    Given a machine with no CLI-managed runtimes
    When the user installs the SDK
    Then the runtime's SDK reports a version and its GPU targets
    And the runtime's SDK resolves the HIP and hipBLAS libraries to files on disk
    And the runtime's manifest records a working SDK probe and the SDK distributions it installed
    And the runtime holds torch, torchvision, torchaudio and the SDK distributions

  # `rocm install sdk` runs its own Python through `uv`, and when that step failed the
  # error opened with the command line (`uv python install 3.12 failed with exit
  # status: 1`), which says what ran and not what the install was doing. The error now
  # opens with a sentence naming the step, the Python the SDK runs on, and keeps the
  # command line beneath it for anyone searching for it. The Then steps check the words
  # and the state together: the sentence is the first line of the error, the command
  # follows it, and the failed step left no managed Python record and no runtime behind,
  # which is what saying the step failed claims.
  #
  # `fake-uv` fails every command here, so the Python step is the first thing the
  # install asks of it; the pip index fixture lets the install get that far. Linux only,
  # for the same empty-`PATH` host as uninstall-28. The wording is also unit-tested in
  # `apps/rocm/src/therock/python.rs`, on Unix hosts only: that test is `cfg(unix)`
  # because its stand-in `uv` is a shell script, so no test of this message runs on
  # Windows.
  @id:runtime-install-sdk-python-failure-names-the-step @requires-os:linux
  Scenario: runtime-40 - An SDK install whose managed Python cannot be prepared says which step failed and leaves nothing behind
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv fails every command
    When the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the install fails
    And uv was asked to install a managed Python
    And the failure opens by saying the Python the SDK runs on could not be prepared, with the uv command beneath it
    And no managed Python was recorded and no runtime was installed

  # The package lookup for ROCm 10 and newer failed with "published ROCm X package
  # metadata is not jointly installable", and nothing on the screen said what "ROCm X"
  # is: X is the Roman numeral, not a version anyone types. The messages now say "ROCm
  # 10 and newer", the words the documentation uses, and the first cause the error lists
  # is a sentence naming the lookup (the headline above it is the resolver's own "failed
  # to resolve ... runtime", which this change leaves as it is). The Then steps check the
  # words and the state together: that first cause names the lookup, "ROCm X" is in
  # neither stream, the recording uv's log shows `uv pip compile` is what failed, and the
  # preview installed nothing. A preview is used because it runs the same lookup as an install and needs
  # no Python, as runtime-27 shows with a uv that answers.
  #
  # Linux only, for the same empty-`PATH` host as runtime-27. The wording is also
  # unit-tested in `apps/rocm/src/therock/resolve/wheel.rs`, on Unix hosts only: that
  # test is `cfg(unix)` because its stand-in `uv` is a shell script, so no test of
  # this message runs on Windows.
  @id:runtime-install-rocm-10-lookup-failure-names-the-lookup @requires-os:linux
  Scenario: runtime-41 - A failed package lookup for ROCm 10 and newer says what it was looking up in words
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv fails every command
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0
    Then the install fails
    And the first cause the failure lists says the package versions for ROCm 10 and newer could not be looked up
    And the recording uv was asked to compile the package versions
    And the preview installed no runtime

  # ROCMAI-780. A finished install now prints a short summary unless `--verbose`
  # asks for the metadata, so the flag has to be findable where a user looks for
  # it. The help also says a preview always shows its plan, which is a claim
  # about behavior: `runtime-install-preview-verbose-prints-the-plan` proves it.
  # No runtime state is needed, so this runs on the mock lane.
  @id:runtime-install-sdk-help-offers-verbose
  Scenario: runtime-42 - Stating in --help what --verbose adds to an SDK install
    When the user asks for SDK install help
    Then the help offers a flag that adds the install's details and says a preview always shows its plan

  # ROCMAI-780. The plan is what a preview exists to show, so asking for details
  # changes nothing about it: the same source, index and layout lines print, and
  # nothing claims an install happened. The preview of therock-next-01 is the
  # same request without the flag. No uv is installed on purpose: the plan is
  # then partly unresolved, which still prints every line asserted here and
  # needs no download.
  @id:runtime-install-preview-verbose-prints-the-plan
  Scenario: runtime-43 - Previewing an SDK install with --verbose still prints the whole plan
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    When the user previews a wheel SDK install for arch gfx1200 with no version pin, asking for its details
    Then the preview resolves the ROCm 10 pip index
    And the preview reports the next source layout generation
    And the preview is marked as a dry run and claims nothing was installed

  # ROCMAI-780. The ending is the same with the flag as without it: a user who
  # asks for the details still gets told, last, what was installed and what to do
  # next. Reinstalls over an active runtime like runtime-12, and is on its lane
  # for the same reason: a real second SDK install.
  @id:runtime-install-sdk-verbose-ends-with-the-summary @requires-gpu @nightly
  Scenario: runtime-44 - An SDK install run with --verbose prints its details and still ends with the summary
    Given a managed runtime is active
    When the user reinstalls the SDK with --yes and asks for its details
    Then the install output carries the package plan and the folders it wrote
    And the install ends by naming what was installed as the active runtime and what to run next

  # ROCMAI-778. A ROCm 10 preview has `uv pip compile` read the package index. When
  # that fails on the certificate the preview used to say the published metadata
  # "is not jointly installable", a version conflict that no change to the
  # environment clears. It now says the metadata could not be read, and names
  # `SSL_CERT_FILE`. Run again with `UV_SYSTEM_CERTS=true`, the other variable the
  # guidance offers, the preview completes with the success runtime-27 asserts. The
  # recording `uv` does not read the certificates `UV_SYSTEM_CERTS` selects.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23.
  @id:runtime-install-preview-untrusted-certificate-is-not-a-conflict @requires-os:linux
  Scenario: runtime-45 - A ROCm 10 preview that uv fails on an untrusted certificate is not reported as a version conflict
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv answers uv pip compile with the ROCm 10 fixture's versions
    And the network re-signs HTTPS with a certificate uv does not trust
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0, keeping the environment for a second try
    Then the install fails
    And the failure says the package metadata could not be read and names SSL_CERT_FILE, and does not call it a version conflict
    And the failure does not suggest another channel or format
    And the preview installed no runtime
    When the user previews again with UV_SYSTEM_CERTS set to true
    Then the preview requests the gfx1200 device extras
    And uv was asked to resolve the versions twice and the second try completed the preview

  # ROCMAI-778. runtime-45 shows `UV_SYSTEM_CERTS` clears the failure; the guidance
  # also names `UV_NATIVE_TLS=true` for a uv older than 0.11, and this shows that
  # variable clears it as well: the same preview, run again with it set, completes
  # with the success runtime-45 asserts. The recording `uv` does not read the
  # certificates `UV_NATIVE_TLS` selects.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23.
  @id:runtime-install-preview-untrusted-certificate-cleared-by-the-older-uv-variable @requires-os:linux
  Scenario: runtime-46 - A ROCm 10 preview that uv fails on an untrusted certificate is cleared by the variable older uv versions read
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv answers uv pip compile with the ROCm 10 fixture's versions
    And the network re-signs HTTPS with a certificate uv does not trust
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to ROCm 10.0.0, keeping the environment for a second try
    Then the install fails
    And the failure names UV_NATIVE_TLS as the variable for an older uv
    And the failure does not suggest another channel or format
    And the preview installed no runtime
    When the user previews again with UV_NATIVE_TLS set to true
    Then the preview requests the gfx1200 device extras
    And uv was asked to resolve the versions twice and the second try completed the preview

  # ROCMAI-778. runtime-45 and runtime-46 cover `uv`; this covers the CLI's own
  # downloads. Behind a proxy that re-signs HTTPS, the CLI's read of the package
  # index fails with `invalid peer certificate: UnknownIssuer`, and the failure
  # now ends with what to do: add the root certificate to the operating system's
  # certificate store, or set `SSL_CERT_FILE` to a PEM file that holds it.
  #
  # The index is served over real TLS by a certificate authority the CLI does not
  # know, so the error text comes from the CLI's HTTP client and not from a
  # string the test wrote, and the advice is checked against what the CLI does:
  # the same preview, run again with `SSL_CERT_FILE` naming the authority's file,
  # gets past the certificate check. The server's own log backs both halves: it
  # records the first preview refusing its certificate, and no second refusal.
  # The test server cannot answer a folder URL with the folder's `index.html`, so
  # the second preview still fails, on the layout of the index it is given; only
  # how far it got is asserted. The Given clears `SSL_CERT_FILE` and
  # `SSL_CERT_DIR` from the CLI's environment so a runner that sets one cannot
  # make the first preview pass. `uv` is not involved: the recording `uv` only
  # gives the host the empty-`PATH` shape of runtime-23, and a preview never
  # runs it.
  #
  # Linux only: the fixture makes its certificates and serves them by running the
  # `openssl` command-line tool, and fails the scenario, naming it, where that is
  # missing. The guidance for the operating system's store, and its Windows
  # spelling, are unit-tested in `crates/rocm-core/src/untrusted_certificate.rs`.
  @id:runtime-install-preview-untrusted-index-certificate-names-the-fix @requires-os:linux
  Scenario: runtime-47 - A preview that cannot verify the package index's certificate names the fix for the CLI's own downloads, and it works
    Given the canonical release pip index served over HTTPS by a certificate authority the CLI does not trust
    And a host with no usable Python and a recording uv
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release, keeping the environment for the next try
    Then the install fails
    And the failure ends with the CLI's guidance for a certificate authority it does not trust
    And the failure does not suggest another channel or format
    And the preview installed no runtime
    And the server logged the CLI refusing its certificate
    When the user previews again with SSL_CERT_FILE naming the certificate authority's file
    Then the second preview got past the certificate check and read the package index

  # A failed read of the package index that is not a certificate failure used to
  # reach the user as the bare transport error, with nothing saying which step
  # of the install was reading it. It now starts with the sentence every other
  # failure of that resolution starts with, and keeps the cause after it. The
  # index is a real loopback server that holds no listing, so the 404 is the
  # server's own answer and not a string the test wrote.
  #
  # The host has no usable Python and a recording `uv`, as in runtime-47, so what
  # the preview reports about Python does not depend on the machine it runs on;
  # a preview never runs that `uv`, and `--family` is named, so no GPU is needed.
  @id:runtime-install-preview-index-not-found-names-the-step
  Scenario: runtime-48 - A preview whose package index has no listing says which step could not read it
    Given a release package index that has no listing for any package
    And a host with no usable Python and a recording uv
    When the user tries to preview a wheel SDK install for arch gfx1200 with no version pin
    Then the install fails
    And the failure names the step that read the package index and says the index answered not found
    And the preview installed no runtime

  # The same for the tarball catalog, whose failed read named no step either. The
  # catalog's address is one nothing listens on, so the failure is a refused
  # connection and not an HTTP status: the sentence has to name the step and the
  # address whatever the cause was.
  #
  # Linux only: `--format tarball` is rejected outright on Windows.
  @id:runtime-install-preview-catalog-unreachable-names-the-step @requires-os:linux
  Scenario: runtime-49 - A preview whose tarball catalog cannot be reached says which step could not read it
    Given a release tarball catalog at an address nothing listens on
    When the user tries to preview a tarball SDK install for arch gfx1200 with no version pin
    Then the install fails
    And the failure names the step that read the tarball catalog and the catalog's address
    And the preview installed no runtime

  # A request pinned into the earlier release stream reads that stream's `rocm`
  # listing first, ahead of choosing a Python, and that read named no step
  # either. Same server and same sentence as runtime-48, reached by the other
  # route.
  @id:runtime-install-preview-pinned-index-not-found-names-the-step
  Scenario: runtime-50 - A preview pinned to an earlier release whose package index has no listing says which step could not read it
    Given a release package index that has no listing for any package
    And a host with no usable Python and a recording uv
    When the user tries to preview a wheel SDK install for arch gfx1200 pinned to an earlier ROCm 7 release, keeping the environment for the next try
    Then the install fails
    And the failure names the step that read the package index and says the index answered not found
    And the preview installed no runtime

  # ROCMAI-778. Behind a proxy that re-signs HTTPS, an SDK install step that runs
  # `uv` used to end on `uv python install 3.12 failed with exit status: 1`. `uv`
  # keeps the terminal for its progress bars, so the CLI never reads what it
  # printed (the error itself is on the screen above) and cannot tell whether
  # `uv` failed on a certificate. The failure now ends with the advice, worded as
  # applying if `uv`'s output reports an untrusted certificate, and naming the
  # two settings that make `uv` trust the proxy, `SSL_CERT_FILE` and
  # `UV_SYSTEM_CERTS`.
  #
  # The message and the claim it makes are checked together: the same install is
  # run again with `SSL_CERT_FILE` set, as advised, and gets past the step that
  # failed (the log shows `python find`, which only runs once `python install`
  # has succeeded) with no certificate failure left. The recording `uv` cannot
  # supply a usable interpreter, so the second install still fails further on;
  # what is asserted is that it passed the certificate check, not that it
  # completed. The recording `uv` does not read the file `SSL_CERT_FILE` names.
  # The Given clears `SSL_CERT_FILE`, `UV_SYSTEM_CERTS` and `UV_NATIVE_TLS` from the
  # CLI's environment so a runner that sets one cannot make the first install
  # pass. The wording and both shells' spellings are unit-tested in
  # `crates/rocm-core/src/untrusted_certificate.rs`.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23.
  @id:runtime-install-sdk-untrusted-certificate-names-the-fix @requires-os:linux
  Scenario: runtime-51 - An SDK install that uv fails on an untrusted certificate names the variables that fix it, and they do
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the network re-signs HTTPS with a certificate uv does not trust
    When the user tries to install a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release, keeping the environment for a second try
    Then the install fails
    And the failure says the advice applies if uv's output reports an untrusted certificate, and names SSL_CERT_FILE and UV_SYSTEM_CERTS after what uv failed to do
    And the install went no further than uv's request for a managed Python
    And no runtime was installed
    When the user installs again with SSL_CERT_FILE naming a certificate bundle
    Then the second install got past the certificate check and asked uv for the next step

  # ROCMAI-778. The advice above is shown for every failed `uv` step at a terminal,
  # because the CLI does not read `uv`'s output there. A failure that is not about
  # a certificate must therefore not claim to be one: the advice stays worded as
  # a condition, and the sentence the CLI uses when it has read a certificate
  # failure is absent. The certain wording, for output the CLI did read, is
  # unit-tested in `apps/rocm/src/therock/python.rs`.
  #
  # Linux only, for the same empty-`PATH` host as runtime-40.
  @id:runtime-install-sdk-other-uv-failure-claims-no-certificate-failure @requires-os:linux
  Scenario: runtime-52 - A uv failure that is not about a certificate does not claim to be one
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv fails every command
    When the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the install fails
    And the failure does not state that uv could not verify a certificate
    And the failure words its certificate advice as applying only if uv's output reports one

  # ROCMAI-778. Keeping `uv`'s output on the terminal is what keeps the progress
  # bars it draws there, which `uv` does only when its stderr is a terminal. This
  # runs the install under a real terminal with a `uv` that says what its stderr
  # is. A `uv` whose stderr the CLI had piped, to read it, would say it is not a
  # terminal and draw no bars. The recording `uv` fails on a certificate so the
  # install ends without further steps.
  #
  # Linux only, for the same empty-`PATH` host as runtime-23.
  @id:runtime-install-sdk-gives-uv-the-terminal-for-its-progress @requires-os:linux
  Scenario: runtime-53 - At a terminal, uv is given the terminal for its progress output during an SDK install
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the network re-signs HTTPS with a certificate uv does not trust
    And the recording uv says whether its stderr is a terminal
    When the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release under a real terminal
    Then the terminal shows that uv was given the terminal for its progress output
    And the install under the terminal then fails
