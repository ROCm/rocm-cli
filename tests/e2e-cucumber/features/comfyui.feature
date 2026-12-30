Feature: ComfyUI install reports progress, makes failures actionable and preserves the runtime

  # `rocm comfyui install` shells out to `uv` to resolve ComfyUI's Python
  # dependencies. A failed resolve (a version conflict, a yanked release, a
  # flaky index) is the most likely real-world break, and it is deterministic
  # without a GPU or a terminal -- so it is the scenario to cover instead of the
  # unit test that used to be the only coverage for this failure message: it
  # proves the CLI's stderr names the exact install log a user needs to read
  # next, not just that the string got built correctly in isolation.
  #
  # The runtime, its rocm_sdk probe, the Python interpreter and `uv` itself are
  # all planted so the scenario is hermetic: no GPU, no network, no real
  # package resolution.
  #
  # This scenario and comfyui-02/-03 below are hermetic and Windows-portable
  # (no `@requires-os:linux`), but nothing in required CI ran them on Windows
  # until the `windows-release` job of the required `windows-build-and-test` lane
  # started selecting their ids explicitly via `E2E_ALSO_RUN_IDS` (see the
  # comment on that job's `Acceptance install lifecycle` step in `ci.yml`, and
  # tests/e2e-cucumber/README.md to run it locally) — before that, Windows
  # coverage depended entirely on the optional, self-hosted
  # `e2e-selfhosted.yml` lane.
  @id:comfyui-uv-install-failure-names-log
  Scenario: comfyui-01 - A failed dependency install names the log it wrote
    Given a ready ROCm runtime with a ComfyUI checkout pending dependencies
    And the ComfyUI dependency install with uv fails
    When the user installs ComfyUI
    Then the CLI fails and names the install log it wrote

  # The install progress spinner is TTY-gated and a no-op off a terminal, so a
  # piped/CI install relies on `uv`'s own output being streamed through
  # instead -- without it, a multi-minute dependency resolve would print
  # nothing at all, indistinguishable from a hang. This scenario's harness
  # runs non-interactively by construction, so it can assert that streaming
  # directly, on the success path (the failure path is `comfyui-01` above).
  #
  # This scenario also runs the install through to a saved manifest (unlike
  # comfyui-01, which fails before one is written), so it doubles as the e2e
  # coverage for `folder:` naming the ComfyUI source checkout consistently in
  # both `install` and `status` output -- a user-observable line that AGENTS.md
  # requires a Gherkin scenario for, not just the unit tests that assert each
  # command's `folder:` line in isolation.
  @id:comfyui-uv-install-progress-streamed
  Scenario: comfyui-02 - A dependency install streams progress output
    Given a ready ROCm runtime with a ComfyUI checkout pending dependencies
    And the ComfyUI dependency install with uv prints progress and succeeds
    When the user installs ComfyUI
    Then the CLI succeeds and shows the install progress
    And the install output's folder: line names the ComfyUI source checkout
    When the user checks ComfyUI status
    Then status names the same ComfyUI source folder as the install

  # `rocm comfyui install` picks the ROCm runtime to install into. When more than
  # one managed runtime is ready and none is activated as the default, the CLI
  # refuses to guess — the same all-or-nothing policy `serve` uses. That refusal
  # is surfaced in `rocm comfyui install`'s command output, where `--runtime-id`
  # and `rocm runtimes activate` apply and the `/runtimes` pointer is for the same
  # text read from a terminal. This scenario asserts that CLI surface only: the
  # refusal does not reach the TUI chat. Both halves of that are machine-checked
  # — that a non-zero `rocm` exit arrives as a captured `isError: true` envelope
  # rather than as an error, by
  # `seam_execute_approved_captures_a_failing_command_as_a_result`
  # (`apps/rocm/src/dash_seam.rs`, which replays a real refusing subprocess), and
  # that such an envelope is then collapsed out of the chat, by
  # `approved_command_failure_stays_a_collapsed_envelope`
  # (`crates/rocm-dash-tui/src/app/tool_approval.rs`). The reasoning is written out at the
  # seam that decides it (`execute_approved` in `apps/rocm/src/dash_seam.rs`).
  #
  # No GPU is needed: runtime readiness is filesystem + manifest state, so the
  # scenario plants two ready wheel runtimes and asserts the refusal names every
  # remediation and lists both keys.
  @id:comfyui-ambiguous-runtime-actionable
  Scenario: comfyui-03 - ComfyUI install refuses an ambiguous runtime choice and names every remediation
    Given two ready ROCm runtimes and no active default
    When the user installs ComfyUI without choosing a runtime
    Then ComfyUI install is refused as ambiguous
    And the refusal offers the /runtimes picker
    And the refusal names the --runtime-id flag
    And the refusal names rocm runtimes activate
    And the refusal lists both runtime keys

  # `download_and_extract_source` reports its download the same way TheRock's
  # tarball install does (`cli_progress::AnimatedSpinner`), but its extraction
  # is an in-process `GzDecoder`/`tar` unpack with no separate progress phase —
  # unlike TheRock's subprocess `tar -xf`, it never renders its own frame. This
  # proves the download half end to end: a real `rocm` binary, under a real
  # PTY, fetching from a server paced slowly enough to observe an intermediate
  # progress frame, and confirms the spinner line is gone once the process
  # exits. See `download_progress_pty.feature` for the TheRock counterpart.
  # @serial: same reasoning as `download_progress_pty.feature`'s
  # `download-progress-01` — this scenario's intermediate progress frame
  # depends on real wall-clock pacing that CPU contention from up to 63
  # concurrently-running scenarios can starve away entirely.
  # Note: "Fetching ComfyUI source archive…" is short enough to never
  # truncate at 80 columns, so this scenario does not exercise the
  # label-truncation fix in `cli_progress::assemble_status_line` — the
  # tarball scenario in `download_progress_pty.feature` is the regression
  # test for that.
  # The fixture also switches the CLI's startup update check off. The planted
  # runtime would otherwise make the check run first, before the install
  # reaches its download: it searches for a Python on the PATH and queries the
  # package index (each request waits up to 2s, and on the ROCm 10 layout it
  # also runs a `uv` that is installed, though it never fetches one), and on a
  # slow network that eats into the 30s wait for the intermediate frame.
  # Linux-only: this scenario drives `rocm` under a real PTY, the same
  # suite-wide limitation `dash.feature`'s header comment documents
  # (portable-pty compiles on Windows via ConPTY, but that path isn't yet
  # promoted to a blocking contract) — unrelated to this file's other
  # scenarios, whose own Linux gate is explained below.
  @id:comfyui-source-download-shows-live-progress @requires-os:linux @serial
  Scenario: comfyui-04 - The source-archive download spinner renders progress and clears on completion
    Given a paced ComfyUI source archive fixture
    When the user installs ComfyUI under a real terminal
    Then the terminal shows an intermediate ComfyUI download progress frame
    And the ComfyUI install exits cleanly
    And the final terminal screen shows no ComfyUI download spinner line

  # `--reinstall` used to delete ComfyUI's whole `source/` folder before it
  # downloaded anything. That folder is where ComfyUI keeps the user's models
  # (the `models path:` the CLI prints), saved workflows (`user/`), generated
  # images (`output/`), uploads (`input/`), installed custom nodes and an
  # `extra_model_paths.yaml`, because `rocm comfyui start` runs ComfyUI from it
  # without redirecting any of them. A reinstall now replaces only the code
  # around those. These scenarios plant a used install, then reinstall from a
  # loopback archive server: the success path, the path where the download
  # fails, the dry run, a reinstall attempted while ComfyUI runs (also one
  # started during the download), an interrupted reinstall, a user's entry set
  # aside, a failure after the new code is in place, and a download that is
  # not a ComfyUI release. Each asserts what the CLI prints together with what
  # is actually on disk afterwards. Only three of these still need the POSIX
  # shell and stay `@requires-os:linux`: comfyui-11's GPU-check failing
  # transition plants a `#!/bin/sh` script (its passing-again half uses the
  # Windows-portable `fake-python` stand-in, like every other scenario here),
  # and comfyui-08/comfyui-12 each start their stand-in running ComfyUI
  # process through `sh -c` (see `spawn_stand_in`). comfyui-05/-06/-07/-09/-10/-13
  # plant the same Windows-portable `fake-python` stand-in `comfyui-01`/`-02`/`-03`
  # use and have no shell dependency of their own, so they now run on both
  # platforms too (#697).
  #
  # rocm-cli's saved record of a ComfyUI it started is unreadable here. It
  # names no process, so `stop` cannot stop one either (it only sets the
  # record aside, comfyui-20); the record must not block the reinstall, and
  # the reinstall says it could not tell.
  @id:comfyui-reinstall-keeps-user-data
  Scenario: comfyui-05 - Reinstalling ComfyUI replaces its code and keeps the user's own files
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And a newer ComfyUI release is available to download
    And rocm-cli's saved record of the ComfyUI it started cannot be parsed
    When the user reinstalls ComfyUI
    Then the reinstall reports the user's folders as kept and they still hold the user's files
    And ComfyUI's code is the newer release
    And the reinstall lists the code it replaced
    And the reinstall says it could not tell whether ComfyUI was running

  @id:comfyui-reinstall-failed-download-changes-nothing
  Scenario: comfyui-06 - A ComfyUI reinstall whose download fails leaves the existing install untouched
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And the ComfyUI release download fails
    When the user reinstalls ComfyUI
    Then the reinstall fails
    And the existing ComfyUI code and the user's files are untouched

  @id:comfyui-reinstall-dry-run-names-kept-folders
  Scenario: comfyui-07 - A ComfyUI reinstall dry run says what it replaces and keeps
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    When the user previews reinstalling ComfyUI
    Then the preview says the ComfyUI code is replaced and names the kept folders
    And the preview's install command includes --reinstall
    And the existing ComfyUI code and the user's files are untouched

  # The running ComfyUI keeps the old code loaded and keeps writing into the
  # folder a reinstall changes, so the reinstall is refused until it is
  # stopped. The dry run says so first. The refusal names `rocm comfyui stop`;
  # the scenario runs exactly that and proves the same reinstall then goes
  # through. Once it is reinstalled, a ComfyUI started from it that has not
  # answered on its port yet is "starting" to a plain-words status question,
  # which must not advise starting a second one. (A ComfyUI that is still
  # starting also blocks a reinstall; the unit test
  # `reinstall_is_refused_while_comfyui_starts_until_it_is_stopped` covers it.)
  #
  # Steps that set up state in the middle of a scenario are `Given`, as in
  # comfyui-09 and comfyui-11.
  @id:comfyui-reinstall-refused-while-running @requires-os:linux
  Scenario: comfyui-08 - A ComfyUI reinstall waits until the running ComfyUI is stopped
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And a newer ComfyUI release is available to download
    And the ComfyUI that rocm-cli started is running from that install and answering on its port
    When the user previews reinstalling ComfyUI
    Then the preview says the reinstall is refused until ComfyUI is stopped
    And the existing ComfyUI code and the user's files are untouched
    When the user reinstalls ComfyUI
    Then the reinstall is refused and names rocm comfyui stop
    And the reinstall was refused before it downloaded anything
    And the existing ComfyUI code and the user's files are untouched
    When the user stops ComfyUI
    And the user reinstalls ComfyUI
    Then the reinstall reports the user's folders as kept and they still hold the user's files
    And ComfyUI's code is the newer release
    Given a ComfyUI started by rocm-cli is still loading from that install
    When the user asks in plain words for ComfyUI's status
    Then the answer says ComfyUI is installed and starting and does not advise starting it

  # A reinstall killed while it replaces the code leaves a half-replaced
  # folder. `start` must not launch it; it names the install command that
  # finishes the reinstall, and the scenario runs that exact command (read from
  # the CLI's own message) and proves the condition is cleared. `status` and
  # the answer to a natural-language status question both name that command
  # rather than `start` until then.
  @id:comfyui-interrupted-reinstall-blocks-start
  Scenario: comfyui-09 - ComfyUI will not start a half-replaced install until the reinstall is finished
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And a newer ComfyUI release is available to download
    When the user reinstalls ComfyUI
    Then the reinstall reports the user's folders as kept and they still hold the user's files
    Given the reinstall was cut short while replacing ComfyUI's code
    When the user starts ComfyUI
    Then start refuses and names the command that finishes the reinstall
    And ComfyUI status reports the interrupted reinstall
    And the plain-words status answer names that command instead of start
    When the user runs the command start named
    Then ComfyUI status no longer reports an interrupted reinstall
    And the plain-words status answer no longer reports an interrupted reinstall
    And ComfyUI's code is the newer release
    And the user's own files are untouched

  # A newer release can start shipping a name the user already uses at the top
  # of `source/`. The install recorded what its release shipped, so the
  # reinstall knows that entry is the user's: it renames it and says where,
  # instead of deleting it as old code.
  @id:comfyui-reinstall-sets-aside-colliding-entry
  Scenario: comfyui-10 - Reinstalling ComfyUI renames a folder of the user's that the new release also ships
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And the user keeps an app folder there that the installed ComfyUI release did not ship
    And a newer ComfyUI release that ships an app folder is available to download
    When the user reinstalls ComfyUI
    Then the reinstall reports the user's folders as kept and they still hold the user's files
    And the reinstall reports the user's app folder as set aside and it still holds the user's files
    And ComfyUI's code is the newer release

  # A reinstall can fail after the new code is in place: here the runtime's
  # GPU check fails. The success report that would have listed what was
  # replaced is never printed, so the error names it, together with the
  # command that finishes the install. The scenario runs that command, read
  # from the error, once the GPU check passes again.
  @id:comfyui-reinstall-failing-after-swap-names-the-finish @requires-os:linux
  Scenario: comfyui-11 - A ComfyUI reinstall that fails after replacing the code says what it replaced and how to finish
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And a newer ComfyUI release is available to download
    And the runtime's AMD GPU check fails
    When the user reinstalls ComfyUI
    Then the reinstall fails and names what it replaced and the command that finishes the install
    And ComfyUI's code is the newer release
    And the user's own files are untouched
    Given the runtime's AMD GPU check passes again
    When the user runs the command the reinstall named
    Then ComfyUI is installed and its AMD GPU check is ready
    And the user's own files are untouched

  # The reinstall checks that no ComfyUI runs from the folder before it
  # downloads, and again just before it replaces the code: a ComfyUI started
  # during a long download would otherwise be running the code the swap
  # replaces. Here it is started once the download has begun, so only the
  # second check can catch it. `rocm comfyui stop`, which the refusal names,
  # then lets the same reinstall through.
  @id:comfyui-reinstall-rechecks-running-before-swap @requires-os:linux
  Scenario: comfyui-12 - A ComfyUI started while a reinstall downloads stops the reinstall before it replaces any code
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And a newer ComfyUI release is available, and ComfyUI is started from that install while it downloads
    When the user reinstalls ComfyUI
    Then the reinstall is refused and names rocm comfyui stop
    And the newer release had downloaded before the reinstall was refused
    And the existing ComfyUI code and the user's files are untouched
    When the user stops ComfyUI
    And the user reinstalls ComfyUI
    Then the reinstall reports the user's folders as kept and they still hold the user's files
    And ComfyUI's code is the newer release

  # A download that unpacks but has no main.py is not installed: the reinstall
  # would otherwise remove the installed code and put nothing startable in its
  # place. It is not kept either, so the next attempt downloads again.
  @id:comfyui-reinstall-rejects-download-without-main-py
  Scenario: comfyui-13 - A ComfyUI reinstall whose download is not a ComfyUI release leaves the install untouched
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And the newer ComfyUI release offered for download has no main.py
    When the user reinstalls ComfyUI
    Then the reinstall fails saying the download is not a ComfyUI release, and does not keep it
    And the existing ComfyUI code and the user's files are untouched

  # EAI-8051: `rocm comfyui install` installs ComfyUI's dependencies INTO the
  # machine's managed ROCm runtime. Before #298 nothing constrained the torch stack,
  # so a transitive dependency could pull CUDA `nvidia-*` wheels into the runtime
  # and displace its ROCm torch, leaving a CUDA build with no AMD GPU support --
  # installing an optional app broke the base. #298 now pins the torch stack with
  # a `uv --constraint` file; this scenario guards against that regressing.
  #
  # The contract: after installing an optional app, the machine's ROCm runtime must
  # still be a ROCm runtime — its torch, torchvision and torchaudio versions are unchanged and
  # no `nvidia-*` CUDA distribution is ADDED to it. The runtime may already carry
  # `nvidia-*` wheels before the install (the gfx942/gfx950 lanes hold 15, issue
  # #1154), so the scenario records that baseline and compares against it instead of
  # requiring none. The consequence is a gap on such a runtime: a CUDA torch whose
  # `nvidia-*` dependencies are names the baseline already has adds none, so there the
  # exact torch-stack version comparison is the check that catches it. Since #298 the install exits 0,
  # so the scenario also requires that. It is also the step that catches a revert
  # of #298 (the post-install GPU probe then bails and the install exits non-zero),
  # so do not relax it as a mere premise: a bail-out (no runtime, download failure)
  # would otherwise leave the runtime trivially unchanged and report green having
  # installed nothing. It further requires the runtime's package set to have GROWN,
  # because a zero exit code alone still permits an empty filtered requirement list,
  # which skips the dependency install outright. Together those two make the
  # runtime-health checks the ADDITIONAL contract on top of an install that really
  # happened, not a substitute for it.
  #
  # Genuinely destructive and expensive: it needs a real managed runtime (a
  # multi-GiB SDK install) and mutates it, so it runs ONLY on a GPU host, behind
  # @nightly, against this scenario's own isolated runtime prefix (it must never
  # share a runtime tree with other scenarios — it may corrupt it). Gated
  # @requires-gpu @nightly, like runtime-install-sdk-active, which also does a
  # real `install sdk`. NOT @lifecycle: that tag is for OS-mutating
  # release scenarios and no lane sets E2E_INCLUDE_LIFECYCLE on a GPU host, so
  # combining it with @nightly would make this scenario unreachable on every lane;
  # its Given step runs the same `install sdk --yes` as runtime-01, so it does the same
  # host-level work: system-package consent, the torch system libraries, and the
  # preferred-engine auto install (for vLLM families a sudo OpenMPI package install when
  # missing, then a full vLLM engine install into the runtime), which adds nightly time;
  # otherwise it touches only its own isolated runtime prefix.
  #
  # Native Linux only: @requires-os:linux keeps Windows out, and
  # @requires-bare-metal keeps WSL2 out (it reports linux, so the first tag alone
  # would not). WSL2 is excluded because no run of `comfyui install` there has
  # been seen, not because the amdgpu premise is known to be absent; no ticket
  # tracks lifting that gate. Separately, if Windows is ever admitted, note the
  # `nvidia-*` check has no teeth there (PyPI's Windows torch wheels are CPU
  # builds).
  #
  # Never select it with `-n`/`--name` or the self-hosted dispatch's
  # `name_filter`: either bypasses every gate above, so on WSL2, Windows or a
  # host with no GPU it would still run the real install. Run it through the
  # nightly opt-in (`E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e`) on a bare-metal
  # Linux AMD GPU host.
  @id:comfyui-install-preserves-the-rocm-runtime @requires-gpu @nightly @requires-os:linux @requires-bare-metal
  Scenario: comfyui-14 - Installing ComfyUI does not replace the ROCm runtime with a CUDA one
    Given a machine with a managed ROCm runtime
    And the runtime has torch
    When the user installs ComfyUI without choosing a runtime
    Then the ComfyUI install succeeds
    And ComfyUI's dependencies were installed into the runtime
    And the runtime's torch stack is unchanged
    And no nvidia-* packages were added to the runtime

  # With no runtime chosen, `rocm comfyui install` uses the one ready runtime,
  # and it finds it the way `rocm serve` and `rocm engines install` do: it
  # recovers the runtime `rocm setup` created first. A runtime whose registry
  # entry was lost, but whose install tree still holds its own manifest and that
  # setup names, therefore counts as the ready runtime, instead of the install
  # refusing with "Install ROCm first" while setup has finished. The real run
  # writes the lost registry entry back (comfyui-16); a `--dry-run` preview
  # names the same runtime but leaves the registry as it found it, because it
  # promises not to change files (this scenario). The preview prints the
  # `--runtime-id` of the command it would run, which is how it shows the
  # choice; comfyui-17 runs that command as printed. No GPU is needed: readiness
  # is filesystem and manifest state.
  @id:comfyui-install-finds-the-runtime-setup-created
  Scenario: comfyui-15 - A ComfyUI install preview finds the runtime setup created without writing the registry
    Given a ready ROCm runtime that setup created and the registry has forgotten
    When the user previews a ComfyUI install without choosing a runtime
    Then the preview selects that runtime
    And the runtime registry still has no entry for it

  # The real run of the same install: it uses the runtime setup created and
  # writes its lost registry entry back, so the runtime it installed into is one
  # `rocm runtimes list` shows afterwards. The ComfyUI checkout is already in
  # place and asks for nothing beyond the torch stack the runtime provides, so
  # the install needs no network and no package index.
  @id:comfyui-install-restores-the-runtime-setup-created
  Scenario: comfyui-16 - A ComfyUI install restores the registry entry of the runtime setup created
    Given a ready ROCm runtime that setup created and the registry has forgotten
    And a ComfyUI checkout that needs nothing beyond the runtime's torch stack
    When the user installs ComfyUI without choosing a runtime
    Then the install uses the runtime setup created
    And the runtime registry has an entry for it again

  # The preview's `install command:` line is how it shows the choice, so it has
  # to be a command that works from the state the preview left, where the
  # registry still has no entry for the runtime it named. Its `--runtime-id` is
  # an explicit choice, which finds the runtime setup created the same way a
  # missing choice does, instead of refusing with "Install ROCm first". Run as
  # printed, the command installs into that runtime and writes the entry back.
  @id:comfyui-install-preview-command-works-as-printed
  Scenario: comfyui-17 - The install command a ComfyUI install preview prints works from the state the preview left
    Given a ready ROCm runtime that setup created and the registry has forgotten
    And a ComfyUI checkout that needs nothing beyond the runtime's torch stack
    When the user previews a ComfyUI install without choosing a runtime
    Then the runtime registry still has no entry for it
    When the user runs the install command the preview printed
    Then the install uses the runtime setup created
    And the runtime registry has an entry for it again

  # The same printed command, when the registry cannot take the entry back (a
  # file stands where its directory should be, which stops an administrator as
  # well; a read-only directory would not). The preview writes nothing, so it
  # still succeeds and names the runtime. The real run finds that runtime the
  # same way, fails to restore its entry, and says so, rather than answering
  # "Install ROCm first" as if setup had left no runtime. The registry is left as
  # it was. A read-only registry directory with other runtimes in it, the other
  # way to reach this, is covered by a unit test: the suite can run as root, for
  # whom a read-only directory is writable.
  @id:comfyui-install-reports-a-registry-it-cannot-write
  Scenario: comfyui-18 - The install command a ComfyUI install preview prints reports a registry that cannot take the runtime back
    Given a ready ROCm runtime that setup created and the registry has forgotten
    And a ComfyUI checkout that needs nothing beyond the runtime's torch stack
    And the runtime registry cannot be written
    When the user previews a ComfyUI install without choosing a runtime
    Then the preview selects that runtime
    When the user runs the install command the preview printed
    Then the install is refused because the runtime's registry entry could not be restored
    And the runtime registry is as it was

  # With no runtime chosen, a setup folder whose runtime can no longer be used
  # (here its interpreter is gone) is not a ready runtime and cannot change which
  # runtimes are ready, so it does not stop an install that has exactly one ready
  # runtime registered: the install uses that one, as a choice that names it
  # does, and the unusable setup runtime is not written into the registry. Its
  # own error is reported only when no registered runtime is ready (a unit
  # test). No GPU is needed: readiness is filesystem and manifest state.
  @id:comfyui-install-uses-the-ready-runtime-beside-an-unusable-setup-runtime
  Scenario: comfyui-19 - A setup runtime that is no longer usable does not stop a ComfyUI install that has one ready runtime
    Given a ready ROCm runtime in the registry
    And a setup folder whose runtime is no longer usable
    When the user previews a ComfyUI install without choosing a runtime
    Then the preview selects the registered runtime
    And the runtime registry holds only the registered runtime

  # A truncated or empty record of the ComfyUI rocm-cli started used to make
  # `status`, `logs` and `stop` fail outright, and nothing the CLI offered
  # cleared it. `status` and the plain-words status answer now say the running
  # state is unknown and name `rocm comfyui stop` as the next step, and `logs`
  # still shows the run log `start` wrote beside the install's `source` folder
  # under the runtime, which it used to miss once the record could not be
  # parsed. The scenario runs that step as `status` printed it and proves what
  # it promises: with nothing answering on ComfyUI's default address the record
  # is moved aside to `running.json.unreadable`, no process is stopped (the
  # record names none), and `status` afterwards no longer reports it. The
  # default address is pointed at a free port so a ComfyUI the host runs
  # itself cannot change the outcome. Unit tests pin the rest:
  # `comfyui/process.rs` (stop over an empty record, a record that cannot be
  # moved aside, and that no process is stopped) and `comfyui.rs` (status and
  # the chat answer over an empty record, a read error that is not a parse
  # error, and the atomic writes that stop `start` leaving a record cut short).
  @id:comfyui-unreadable-run-record-keeps-status-logs-and-stop-working
  Scenario: comfyui-20 - ComfyUI status, logs and stop keep working when rocm-cli's record of the ComfyUI it started cannot be parsed
    Given ComfyUI is installed into a ROCm runtime rocm-cli manages
    And a run log saved when rocm-cli started that ComfyUI
    And rocm-cli's saved record of the ComfyUI it started cannot be parsed
    And nothing answers on ComfyUI's default address
    When the user checks ComfyUI status
    Then status says it cannot tell whether the ComfyUI rocm-cli started is running
    When the user asks in plain words for ComfyUI's status
    Then the answer says it cannot tell whether ComfyUI is running and does not advise starting it
    When the user reads the ComfyUI logs
    Then the logs show that run log
    When the user runs the stop that status advised
    Then stop says it stopped nothing and set the unreadable record aside
    And ComfyUI status no longer reports an unreadable record

  # With something answering on ComfyUI's default address, rocm-cli cannot
  # tell whether that is the ComfyUI its unreadable record was about, so
  # `stop` keeps the record, says only that address was checked, and exits
  # non-zero, telling the user to stop what answers there first or, if it is
  # not that ComfyUI, to move the record aside by hand. The scenario takes the
  # first way and proves the same stop then goes through; the unit test
  # `stop_over_an_unreadable_record_keeps_it_while_something_answers` in
  # `comfyui/process.rs` proves the second.
  @id:comfyui-unreadable-run-record-kept-while-something-answers
  Scenario: comfyui-21 - ComfyUI stop keeps an unreadable record while something answers on ComfyUI's default address
    Given rocm-cli's saved record of the ComfyUI it started cannot be parsed
    And something answers on ComfyUI's default address
    When the user checks ComfyUI status
    Then status says something answers there and advises stopping it before running stop again
    When the user asks the assistant about ComfyUI while no assistant model is running
    Then the assistant's summary says it cannot tell whether ComfyUI is running and why
    When the user stops ComfyUI while its record cannot be parsed
    Then stop fails, keeps the record and says to stop what answers there first
    Given what answered on ComfyUI's default address has stopped
    When the user stops ComfyUI while its record cannot be parsed
    Then stop says it stopped nothing and set the unreadable record aside
    And ComfyUI status no longer reports an unreadable record

  # A ComfyUI that answers on the default address but that rocm-cli has no
  # record of starting is running. Asked in chat with no assistant model
  # running, rocm-cli answers from its own read-only `comfyui status` call and
  # prints a deterministic "ROCm CLI summary"; that summary must say running,
  # as the plain-words status answer does, not "not running". No model is
  # involved: the chat falls back to the read-only tools.
  @id:comfyui-assistant-summary-running-outside-rocm-cli
  Scenario: comfyui-22 - The assistant's summary calls a ComfyUI rocm-cli did not start running
    Given something answers on ComfyUI's default address
    When the user asks the assistant about ComfyUI while no assistant model is running
    Then the assistant's summary says ComfyUI is running but was not started by rocm-cli

  # `rocm comfyui install` pins the runtime's torch stack to its installed versions
  # (comfyui-14) by handing `uv` a constraint file. A managed ROCm torch also
  # requires one exact `triton` build, and a runtime that has vLLM holds the
  # `triton` vLLM requires instead, so `uv` had to resolve torch's own requirement
  # for a `triton` no index serves and the install failed with "no version of
  # triton" on every Instinct GPU lane (comfyui-14 there). The CLI now also hands
  # `uv` an override that names the installed `triton`, so the install leaves it
  # where it is. An override also replaces any other requirement on `triton`, such
  # as one ComfyUI's own requirements file may come to make, so the install log
  # records such a requirement. This scenario checks what the CLI hands `uv`, what
  # it leaves on disk and what it logs; that `uv` then resolves is what comfyui-14
  # checks on a real runtime, which only a GPU host with vLLM has, behind @nightly.
  @id:comfyui-install-keeps-the-triton-the-runtime-holds
  Scenario: comfyui-23 - A ComfyUI install keeps the triton a runtime holds when torch requires another
    Given a ready ROCm runtime with a ComfyUI checkout pending dependencies
    And the runtime holds torch 2.14.0 and a triton other than the one torch requires
    And ComfyUI's requirements ask for a triton version
    And the ComfyUI dependency install with uv records its arguments and succeeds
    When the user installs ComfyUI
    Then the CLI succeeds
    And uv was told to hold the runtime's torch stack and take its installed triton as torch's requirement
    And the install log records the requirement the override replaced

  # What the manual ComfyUI GPU acceptance script checked, run for real: a
  # ComfyUI installed into the machine's managed ROCm runtime starts through
  # `rocm comfyui start`, runs on the AMD GPU and never on the CPU, and draws a
  # picture. In order, it checks that the install, start, status and log text
  # say the AMD GPU is ready and never speak of a CPU fallback, that ComfyUI's
  # own `/system_stats` lists an AMD GPU and not only a CPU, that its
  # `/object_info` lists the checkpoint, and that `/prompt` turns a
  # text-to-image workflow into a PNG or JPEG file (saved under the results
  # folder), then that `rocm comfyui stop` leaves nothing answering.
  # comfyui-14 checks the install alone; the stand-in scenarios above cannot
  # show what a real ComfyUI reports about its device.
  #
  # Genuinely expensive: a real managed runtime (the SDK install the Given step
  # runs), ComfyUI's dependencies, a download of the small Stable Diffusion
  # checkpoint of about 2 GiB into this scenario's own ComfyUI folder, and a
  # real start that loads torch on the GPU. It runs ONLY on a GPU host, behind
  # @nightly, against this scenario's own isolated runtime prefix, because the
  # install writes into the runtime (comfyui-14 is why that matters). Like
  # comfyui-14 it spends the SDK install once for all its checks, so the picture
  # and the device checks are one scenario and not two.
  #
  # State is isolated the way every scenario's is: its own config and data
  # folders, with the runtime installed into them by the Given step. The manual
  # script's `--copy-runtime-state-from` (copy the machine's runtime registry
  # into the isolated state) has no equivalent on purpose: the scenario spends
  # an install of its own instead, so it never reads or writes the machine's
  # real runtimes. Only the download caches are shared between scenarios.
  #
  # Not pinned to an operating system: the manual script handled Linux, WSL and
  # Windows, so the lanes of all three take it. It has not run on any lane yet;
  # a host where it fails for a reason of its own gets a row in
  # `expectations.toml`, not a tag that hides it.
  #
  # Select it by name or tag only on a GPU host. `-n`/`--name`, `--tags` and the
  # self-hosted dispatch's `name_filter` each bypass the gates above, so
  # elsewhere it fails at the SDK install (there is no GPU to choose a package
  # family for) instead of skipping, and on a GPU host outside the nightly lanes
  # it runs the whole install and download. Run it through the nightly opt-in
  # (`E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e -- -n comfyui-24`) on a GPU host.
  @id:comfyui-runs-on-the-amd-gpu-and-draws-a-picture @requires-gpu @nightly
  Scenario: comfyui-24 - ComfyUI started on the managed ROCm runtime runs on the AMD GPU and draws a picture
    Given a machine with a managed ROCm runtime
    When the user installs ComfyUI without choosing a runtime
    Then the ComfyUI install succeeds
    And the install output reports a ready AMD GPU and names rocm comfyui start as the next step
    When the checkpoint for the picture workflow is placed in ComfyUI's models folder
    And the user starts ComfyUI on a free local port without opening a browser
    Then the start output reports a ready AMD GPU, the address asked for and no browser opened
    And ComfyUI's HTTP endpoint answers and reports an AMD GPU rather than only a CPU
    And ComfyUI status says it is running at that address
    And ComfyUI's logs show a saved app log
    And ComfyUI lists the checkpoint the picture workflow loads
    When the user has ComfyUI draw the picture through its HTTP API
    Then ComfyUI returned a picture
    When the user stops ComfyUI
    Then ComfyUI no longer answers and rocm-cli reports it stopped

  # `rocm comfyui start` and `install` first check the AMD GPU with a Python that
  # imports PyTorch and lists the GPUs, and `start` waits for ComfyUI to answer
  # only after that check returns. The check used to have no deadline, so a Python
  # that never returned held the command forever, and a serialized GPU lane with
  # it. It now has one (five minutes), and a check that does not finish is an
  # error, never a probe that reports no GPU: it says so, says no CPU mode was
  # used, and names `rocm examine`. The scenario's Python never returns and the
  # check is given three seconds, through a hook that only a build with the e2e
  # hooks carries (the real deadline is not waited for). It proves the message, that
  # the command the message names runs, and the state `start` leaves: the Python it
  # started is ended, no record or run log was written, and nothing answers on the
  # port. No GPU is needed, so it runs wherever the other offline ComfyUI
  # scenarios do; a `rocm` built without the hooks (the lifecycle lane's, which
  # runs only its own scenarios) would wait the full five minutes, which the
  # scenario's own bound turns into a failure.
  @id:comfyui-gpu-check-that-never-finishes-ends-start
  Scenario: comfyui-25 - A GPU check that never finishes ends `rocm comfyui start` with an error and leaves nothing running
    Given ComfyUI is installed into a ROCm runtime rocm-cli manages
    And the Python ComfyUI runs on never finishes the GPU check
    And the GPU check is given 3 seconds to finish
    When the user starts ComfyUI on a free local port and waits for the command to end
    Then start ends with an error saying the GPU check did not finish within 3 seconds
    And the Python that was checking the GPU was ended
    And rocm-cli saved no record of a started ComfyUI and nothing answers on that port
    When the user runs the command the error named
    Then that command succeeds and says whether the AMD GPU is detected

  # `rocm comfyui install` puts ComfyUI's code and the user's models,
  # workflows and outputs inside the ROCm runtime's own folder, so removing the
  # runtime removes them. The plan the confirmation is asked over names them,
  # and once the folder is gone neither of the records rocm-cli keeps of
  # ComfyUI (the install's and the run's, under the data folder) still points
  # into it: `status` reads them and says nothing is installed. The unit tests
  # in `runtime_uninstall.rs` and `storage.rs` pin the rest: a read-only
  # runtime's ComfyUI and records are left alone, and a record that cannot be
  # read or deleted is reported instead of called cleared.
  @id:comfyui-runtime-uninstall-names-comfyui-and-clears-its-records
  Scenario: comfyui-26 - Uninstalling the ROCm runtime that holds ComfyUI names it and the user's data and leaves no record of it
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And ComfyUI is installed into a ROCm runtime rocm-cli manages
    And the ROCm runtime holding that ComfyUI was installed by rocm-cli
    And rocm-cli's saved record is of a ComfyUI that has exited
    When the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall plan named ComfyUI's code and the user's data as removed with the runtime
    And the runtime folder is gone and the uninstall says ComfyUI went with it
    And no record of ComfyUI points at the removed folder
    And the uninstall says it removed the saved record of the ComfyUI that had exited

  # A running ComfyUI keeps writing into the folder the uninstall deletes, so
  # the uninstall is refused until it is stopped, as a reinstall is
  # (comfyui-08). The refusal names `rocm comfyui stop`; the scenario runs
  # exactly that and proves the same uninstall then goes through.
  @id:comfyui-runtime-uninstall-refused-while-running @requires-os:linux
  Scenario: comfyui-27 - Uninstalling the ROCm runtime waits until the ComfyUI running from it is stopped
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And ComfyUI is installed into a ROCm runtime rocm-cli manages
    And the ROCm runtime holding that ComfyUI was installed by rocm-cli
    And the ComfyUI that rocm-cli started is running from that install and answering on its port
    When the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall is refused and names rocm comfyui stop
    And the runtime, its ComfyUI and the user's files are untouched
    When the user stops ComfyUI
    And the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall plan named ComfyUI's code and the user's data as removed with the runtime
    And the runtime folder is gone and the uninstall says ComfyUI went with it
    And no record of ComfyUI points at the removed folder

  # With rocm-cli's record of the ComfyUI it started cut short, it cannot tell
  # whether one runs from the runtime, and the uninstall would delete the
  # user's data under it, so it is refused as for a running one (comfyui-27).
  # What the refusal advises follows what `stop` will do (comfyui-20 and
  # comfyui-21): with something answering on ComfyUI's default address `stop`
  # keeps the record, so the refusal says to stop what answers there first;
  # otherwise `stop` sets the record aside, and then the same uninstall goes
  # through. The check made again right before the folder is deleted guards a
  # window with no pause in it (the prompt's own window is covered by the plan
  # being derived again after the answer), so a scenario cannot hold it open;
  # `apply_checks_the_folder_again_when_the_plan_saw_no_comfyui` in
  # `runtime_uninstall.rs` plans first and plants the ComfyUI afterwards.
  @id:comfyui-runtime-uninstall-refused-over-unreadable-run-record
  Scenario: comfyui-28 - Uninstalling the ROCm runtime waits while rocm-cli cannot tell whether the ComfyUI it started is running
    Given a ComfyUI install holding the user's models, workflows, images and custom nodes
    And ComfyUI is installed into a ROCm runtime rocm-cli manages
    And the ROCm runtime holding that ComfyUI was installed by rocm-cli
    And rocm-cli's saved record of the ComfyUI it started cannot be parsed
    And something answers on ComfyUI's default address
    When the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall is refused because it cannot tell whether ComfyUI runs, and says to stop what answers there first
    And the runtime, its ComfyUI and the user's files are untouched
    Given what answered on ComfyUI's default address has stopped
    When the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall is refused because it cannot tell whether ComfyUI runs, and names rocm comfyui stop
    When the user stops ComfyUI while its record cannot be parsed
    Then stop says it stopped nothing and set the unreadable record aside
    When the user uninstalls the ROCm runtime holding ComfyUI
    Then the uninstall plan named ComfyUI's code and the user's data as removed with the runtime
    And the runtime folder is gone and the uninstall says ComfyUI went with it
    And no record of ComfyUI points at the removed folder
