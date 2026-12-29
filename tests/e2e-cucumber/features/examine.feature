Feature: GPU detection and system inspection

  # A release tag `vX.Y.Z` is reported as `X.Y.Z (tag vX.Y.Z, commit <hash>)`.
  # Any other resolved ref, including `main`, is reported as `0.0.0-dev (branch
  # <ref>, commit <hash>)` rather than the unpublished workspace package
  # version. The step checks that shape.
  @id:examine-version
  Scenario: examine-01 - The CLI reports its version
    When the user asks for the version through every CLI surface
    Then matching traceable version strings are returned

  @id:examine-engines-list
  Scenario: examine-02 - The CLI lists all supported engines
    When the user lists available engines
    Then all supported engines are listed

  # EAI-7383: keep the top-level command list alphabetized so it remains easy to
  # scan as commands are added or reordered in the source declaration.
  @id:examine-help-lists-subcommands-alphabetically
  Scenario: examine-03 - The help output lists subcommands in alphabetical order
    When the user asks for help
    Then the subcommands are listed in alphabetical order

  # The target assertion is a cross-check, not a tautology: the expectation comes
  # from the KFD topology in sysfs, while `examine` reaches its answer through the
  # CLI's own probe. Detection used to look for `gfx_target_version` as a standalone
  # file, which no kernel exposes, and silently fell back to decoding a GC IP
  # version -- naming an MI300X `gfx943` instead of `gfx942`. Only the GPU lane can
  # exercise this; there is no KFD topology to read on the mock lane.
  @id:examine-detects-gpu-and-driver @requires-gpu
  Scenario: examine-04 - System inspection detects the GPU and driver
    Given a machine with an AMD GPU
    When the user inspects the system in full detail
    Then the inspection reports which GPU is installed
    And the inspection names the GPU target that the kernel reports
    And the inspection reports that the driver is available

  # `examine` used to report a hardcoded platform constant as the default engine,
  # so on Instinct it named Lemonade while `serve` selected vLLM. The assertion is
  # host-agnostic: it compares what `examine` reports against the engine the
  # harness works out for this host from the GPU family and OS, so it resolves to
  # vLLM on Instinct and Lemonade on Strix Halo and on the no-GPU lane without
  # naming either. The harness derives its answer from the GPU probe rather than
  # from `examine`, so this is a cross-check and not a tautology.
  @id:examine-reports-host-default-engine
  Scenario: examine-05 - System inspection names the engine this machine serves on
    When the user inspects the system in full detail
    Then the inspection names the engine this host serves on by default

  # No GPU needed: the install is planted by the harness (`plant_unmanaged_rocm`,
  # written precisely so this does not depend on an ambient `/opt/rocm`), and
  # every assertion here is about how a detected install is reported, not about
  # hardware. Dropping `@requires-gpu` gains per-PR mock-lane coverage for the
  # reporting this scenario exists to pin.
  @id:examine-distinguishes-unmanaged-rocm
  Scenario: examine-06 - System inspection distinguishes CLI-managed from pre-existing ROCm
    Given a machine with a ROCm install that was not set up by the CLI
    When the user inspects the system in full detail
    Then the inspection reports the install as pre-existing
    And the inspection names that install's version
    And the inspection does not claim nothing is installed
    And the inspection suggests setting up a CLI-managed install

  # The machine-readable form is a separate code path, not a re-rendering of the
  # human one: it used to answer before the CLI had loaded its paths or config,
  # putting every CLI-side fact out of reach. Eleven things the human report
  # states had no field in it at all — among them which engine this host will
  # serve on and whether an existing ROCm install was found. Since fixed (those
  # facts now travel under `summary`), and this is what holds the two forms
  # level: tooling reads this one, and it must not drift back into being the
  # weaker of the two.
  @id:examine-machine-readable-report
  Scenario: examine-07 - What the inspection tells a tool matches what it tells a person
    When the user inspects the system both in full detail and for scripting
    Then the machine-readable form states everything the readable one does

  # The harness parses the human text rather than this form because of a defect
  # this scenario caught, and says so in capability.rs — on a real MI300X the
  # machine-readable form reported no AMD GPU on a machine that has one, while
  # Strix Halo (gfx1151) agreed. That workaround makes the disagreement
  # load-bearing: every host capability the suite resolves comes from scraped
  # text, so if the two forms ever diverge again, every capability-keyed
  # expectation silently resolves against the wrong host. Since fixed; this is
  # the guard that keeps it fixed. On WSL2 the same disagreement came from the
  # skipped hardware probes (the machine-readable form said no GPU beside a
  # human report naming a gfx target); `has_amd_gpu` now follows that target
  # there, so this runs on WSL2 hosts too.
  @id:examine-both-forms-agree-on-gpu
  Scenario: examine-08 - Both forms of the inspection agree about the GPU
    When the user inspects the system both in full detail and for scripting
    Then both reports agree on whether this machine has an AMD GPU
    And both reports agree on whether this platform is in scope

  # `examine` is an inspector: the outcome says whether it managed to look, not
  # whether it liked what it saw. Finding no GPU is a finding, not a failure.
  # This is the mock lane's to prove — it is the one lane with nothing to find.
  @id:examine-reports-without-failing
  Scenario: examine-09 - Inspecting a machine reports what it finds without failing
    When the user inspects the system in full detail
    Then the inspection completes successfully
    And it states a verdict for this machine

  # Leaving the frameworks out is the variant pinned here: the outcome is
  # identical on every host, whereas asserting that a *named* framework was
  # probed would depend on what happens to be installed.
  #
  # @requires-bare-metal because the probe never reaches its framework step on
  # WSL2 — it returns as soon as it recognises the platform — so `framework`
  # stays "unknown" there whatever the flag says. That the probe gives up that
  # early is its own defect, tracked separately; this scenario is about whether
  # the choice is reachable, and it cannot answer that where no choice is acted
  # on at all.
  @id:examine-can-skip-framework-probing @requires-bare-metal
  Scenario: examine-10 - The user can leave the frameworks out of the inspection
    When the user inspects the system without probing frameworks
    Then the inspection reports that it skipped the frameworks
    And it still states a verdict for this machine

  # The inverse of `@requires-bare-metal`: WSL2 reports an os_family of `linux`,
  # so `@requires-os:linux` cannot express "only where the host really is WSL".
  # Runs only on the WSL lane; everywhere else the premise does not exist.
  @id:examine-detects-wsl @requires-wsl
  Scenario: examine-11 - System inspection recognizes a WSL host
    Given the CLI is running in WSL
    When the user inspects the system in full detail
    Then the inspection reports Linux as the operating system
    And the inspection reports that the host is WSL

  # The dry-run plan used to print the raw `${ROCM_CLI_AMDGPU_VERSION:-7.2.4}`
  # shell placeholder on its `repo_version:` line instead of the effective version,
  # so the preview a user reviews before approving disagreed with what the install
  # would actually pull. The plan is rendered on every Linux host regardless of
  # GPU (the driver is not yet installed when you preview it), so the mock lane
  # pins this without hardware.
  @id:examine-install-driver-dry-run-resolves-repo-version @requires-os:linux
  Scenario: examine-12 - The driver install dry-run shows the effective repo version
    When the user previews the driver install plan
    Then the plan's repo version is a concrete version, not a shell placeholder

  # `rocm engines list` prefixes the engine this machine serves on with `*`,
  # with nothing else on the page explaining what it means. This asserts the
  # printed legend actually names the glyph, and that the marked engine
  # matches the host's independently-derived default, so the rendered marker
  # and its explanation can't drift apart silently.
  @id:examine-engines-list-shows-default-engine-legend
  Scenario: examine-13 - Listing engines explains the default-engine marker
    When the user lists available engines
    Then the engine listing explains the default-engine marker
    And the host's default engine is marked in the listing

  # `rocm examine`'s own engine_inventory block prefixes the effective default
  # engine with the same `*` marker, via a renderer separate from `engines
  # list`'s (see `append_examine_engine_inventory` vs
  # `render_engine_inventory_text_with_paths`, both in
  # apps/rocm/src/examine_report_text.rs) — the
  # two used to be able to drift apart. examine-13 only ever drove `engines
  # list`, leaving this second renderer's legend unexercised end-to-end.
  @id:examine-shows-default-engine-legend
  Scenario: examine-14 - Inspecting the system explains the default-engine marker
    When the user inspects the system in full detail
    Then the inspection explains the default-engine marker
    And the host's default engine is marked in the inspection's engine inventory

  # In the managed configuration torch is installed only inside the active
  # runtime, so a probe that resolves its interpreter from `PATH` reports
  # `framework: unknown` for a machine that has a working one — and the
  # machine-readable form is the only surface that reports a framework at all,
  # so there is nothing to cross-check it against.
  #
  # `Given a managed runtime is active` is what lets this scenario fail. Without
  # it the world's `<data>/runtimes` stays isolated and empty by design (see
  # `E2eWorld::default`), no interpreter resolves, and any assertion would land
  # on the `PATH` fallback — holding whether the fix is present or reverted.
  # That precondition is also why this is `@requires-gpu`: the step installs the
  # SDK, so only a GPU lane exercises it.
  #
  # `framework_source` is what check_8 reads to decide whether comparing this
  # torch against the *system* ROCm means anything, so it is the field worth
  # pinning rather than the versions themselves.
  @id:examine-framework-names-the-interpreter-that-answered @requires-gpu
  Scenario: examine-15 - The framework report describes the runtime the engines will use
    Given a managed runtime is active
    When the user inspects the system both in full detail and for scripting
    Then the framework report names the runtime's interpreter
  # EAI-8950. The text form repairs a lost registry entry from the install tree
  # before rendering (`recover_setup_runtime_registration`), so it names the
  # folder; `--json` skips that call because it writes, and used to answer
  # `active_runtime_root: null` with no folder anywhere in the document. The
  # folder is reachable from config without the registry and without writing,
  # which is what these fields carry.
  #
  # The order of the two runs is load-bearing: the `Given` plants an install
  # tree the text form CAN repair from, so running it first would hand `--json`
  # an `active_runtime_root` it is supposed to have no way to resolve. The
  # machine-readable form goes FIRST, while the registry is still empty; the
  # text form follows so the two answers can be held against each other.
  #
  # No GPU needed: config and install tree are planted, and the isolated
  # registry is empty by design (see `E2eWorld::default`) — which is precisely
  # the missing-entry state under test.
  @id:examine-json-names-the-setup-runtime-folder
  Scenario: examine-16 - The scripting form names the setup runtime folder unaided
    Given setup names a runtime folder the registry has forgotten
    When the user inspects the system for scripting before reading in full detail
    Then the machine-readable form names the setup runtime folder
    And it does not pass that folder off as the active runtime's

  # EAI-8449: Instinct parts enumerate under PCI class 1200 ("Processing
  # accelerators") rather than a display class, so the lspci probe skipped them
  # and the machine-readable form fell back to a single topology-sourced entry
  # carrying no PCI address -- one row for an eight-GPU MI300X host. Neither
  # examine-04 nor examine-08 noticed, because both assert `detected_gfx_target`
  # and `has_amd_gpu`, which that fallback still satisfied. So this reads
  # `gpus[]` itself, cross-checked against the kernel's own GPU node count
  # rather than against a fixed number, which keeps it host-agnostic.
  #
  # It also reads `gpus[].gfx_target`, which is the observable end of the second
  # half of that fix: `lspci` resolves a target from the marketing name, and on
  # an Instinct host `pci.ids` frequently spells that "Device 74a1", so without
  # `rocminfo` the per-node target the kernel reports is the only thing that can
  # fill the field. Where the name does resolve a target, the kernel's target
  # replaces it (see examine-57).
  #
  # The step no-ops where a premise does not hold -- no readable KFD topology,
  # no `lspci` to supply PCI addresses, or a topology whose nodes disagree on a
  # target -- because on such a host the answer it would otherwise flag is the
  # correct one.
  @id:examine-lists-every-gpu-with-its-address-and-target @requires-gpu
  Scenario: examine-17 - The machine-readable report lists every GPU the kernel sees
    Given a machine with an AMD GPU
    When the user inspects the system both in full detail and for scripting
    Then it lists one AMD GPU per kernel GPU node, each with its PCI address and gfx target

  # HIP compiles device code at run time through a library a machine can hold
  # more than one copy of — a system ROCm install and a ROCm Python wheel each
  # ship one, and this CLI installs the second itself. When the copy that loads
  # is not the one the active runtime needs, compilation fails with an error
  # naming neither the library nor the second copy. Nothing looked past the
  # first match before, so the second copy could not be seen at all.
  #
  # No GPU needed: the suite cannot install a second ROCm stack, so it cannot
  # prove the two-copy case. What every lane can prove is that the inspection
  # answers the question at all rather than staying silent, and that finding
  # none is reported as a finding rather than a failure — which is the case
  # the mock lane actually has. The two-copy behaviour is proven by unit tests
  # that build the directory layout directly.
  #
  # `@requires-os:linux` because `probe_comgr` only runs for `os_family`
  # "linux" or "wsl" (see `examine.rs`); on native Windows it is never called,
  # so `comgr_paths: []` and `comgr_selected: null` would hold by nothing more
  # than `Examination`'s own defaults, and the assertions below would pass
  # whether the probe ran and found nothing or never ran at all. WSL reports
  # `os_family` "linux" (see `expectation.rs`), so this still runs there.
  @id:examine-reports-code-object-manager-copies @requires-os:linux
  Scenario: examine-18 - The inspection says which code object manager libraries the machine holds
    When the user inspects the system in machine-readable form
    Then the inspection lists the code object manager libraries it found
    And it names which of them would load, or says it found none
    And it lists the HIP runtime libraries the machine holds the same way
    And it names which HIP runtime copy would load, or says it found none

  # The copy this CLI installs itself, which is the case the whole entry exists
  # for: the install path puts ROCm wheels into a managed environment, so a user
  # on a host that already carries system ROCm ends up holding both copies
  # having done nothing unusual.
  #
  # `@requires-gpu` because the precondition installs the SDK, and only a GPU
  # lane does that. This is the half the unit tests cannot reach: they build the
  # directory layout by hand, so they prove the search understands a layout we
  # described, not that it matches the one the installer actually produces. A
  # real managed runtime is the only thing that distinguishes those.
  #
  # `@requires-os:linux` because `probe_comgr` only ever looks for `libamd_comgr`
  # and `libamdhip64` -- ELF shared-object names, found via `LD_LIBRARY_PATH`,
  # the loader cache, or an install root's `lib/` tree. None of that exists on
  # native Windows, which ships `.dll`s under other names, so the assertion
  # that a managed runtime's library must be found does not hold there. WSL
  # reports `os_family` "linux" (see `expectation.rs`), so this still runs on
  # the WSL lane, where the managed runtime really does carry a `.so`. This
  # matches `check_18_comgr_conflict`'s own `&["linux", "wsl"]` gate in
  # diagnose/catalog.rs -- the same boundary, stated once there and once here.
  @id:examine-finds-the-managed-runtimes-own-compilation-library @requires-gpu @requires-os:linux
  Scenario: examine-19 - The inspection finds the compilation library the CLI installed itself
    Given a managed runtime is active
    When the user inspects the system in machine-readable form
    Then the inspection attributes a code object manager library to that runtime

  # The distro fields are read from `/etc/os-release` as `sh` reads it (see
  # `rocm_core::os_release`). These plant the file under a simulated host root
  # (`ROCM_CLI_TEST_HOST_ROOT`, honoured only by the `e2e-test-hooks` build that
  # `cargo xtask e2e` and every prebuilt full-suite lane use), so they describe a
  # machine other than the runner. The driver plan cannot be exercised this way:
  # `rocm install driver` builds a plan that runs against the real machine, so it
  # deliberately reads the real `/etc/os-release` (`real_os_release` in
  # `hardware_root.rs`, whose test in `system_packages.rs` pins that it ignores
  # a simulated host root); the plan built from it is covered by the unit tests
  # in `driver_plan.rs`.
  #
  # The planted distributions are ones no CI runner or developer host here runs,
  # so a probe that read the real file instead would report a different one.
  #
  # `@requires-os:linux` because only the Linux probe reads `/etc/os-release`.
  # On WSL the planted root holds no WSL signals, so the inspection reads the
  # planted file the same way there.
  @id:examine-reads-single-quoted-os-release @requires-os:linux
  Scenario: examine-20 - The inspection names a distribution whose release file uses single quotes
    Given a machine whose release file quotes every value in single quotes
    When the user inspects that machine in machine-readable form
    Then the inspection reports the distribution "rhel" version "9.4" named "Red Hat Enterprise Linux 9.4 (Plow)"
    And the inspection reports the distribution family "fedora"
    And the inspection reports no trouble reading the release file

  @id:examine-reads-last-os-release-assignment @requires-os:linux
  Scenario: examine-21 - The inspection names the distribution a repeated release-file entry ends on
    Given a machine whose release file names one distribution and then another
    When the user inspects that machine in machine-readable form
    Then the inspection reports the distribution "rocky" version "9.5" named "Rocky Linux 9.5 (Blue Onyx)"
    And the inspection reports no trouble reading the release file

  @id:examine-reports-unreadable-os-release @requires-os:linux
  Scenario: examine-22 - The inspection says which line of an unreadable release file it could not read
    Given a machine whose release file runs a command on line 3
    When the user inspects that machine in machine-readable form
    Then the inspection reports no distribution
    And the inspection says line 3 of the release file is not a plain assignment, in its failures and in the distribution name

  # The verdict needs a GPU to degrade from: without one it is `no-amd-gpu`
  # whatever the release file says. The planted root supplies one through the
  # kernel topology (a KFD node, which the topology probe reads under the
  # simulated root), and a stand-in `lspci` on PATH reports an empty PCI bus so a
  # runner without `lspci` does not add a failure of its own. A real GPU's
  # `lspci` entry would not match the planted node's address either way. So this
  # runs on every Linux lane, GPU or not, and the release file is the only thing
  # that can degrade the verdict.
  @id:examine-degrades-on-unreadable-os-release @requires-os:linux
  Scenario: examine-23 - An unreadable release file degrades the verdict on a machine with a GPU
    Given a GPU machine whose release file runs a command on line 3
    When the user inspects that machine in machine-readable form
    Then the inspection's verdict is degraded, and its only failure is line 3 of the release file

  # ROCMAI-448. `rocmd` captured child output by waiting for the child to exit
  # and only then draining its pipes, so a child that wrote more than one OS
  # pipe buffer (~64KiB) blocked in `write`, never exited, and was killed at the
  # timeout. The probe runs under a 2s budget, so on a multi-GPU host -- where
  # `amd-smi static -a -g all --json` comfortably clears that buffer -- GPU
  # telemetry reported `amd_smi_available: false`, permanently, with a note
  # reading `failed to launch amd-smi static -a -g all --json`. The note blamed
  # the launch rather than the timeout that actually happened, because
  # `gather_gpu_snapshot` rendered only the outermost context; it now uses
  # `{error:#}` and carries the cause. That answer feeds `rocmd
  # bridge-snapshot`, the `gpu_snapshot` and `bridge_snapshot` MCP tools, and
  # the automation watcher. (Not `examine_snapshot`: that sandbox tool returns
  # an `ExamineSummary` only and never reads this snapshot.)
  #
  # The size of the output is the whole premise, so the stub emits ~203KiB --
  # over three buffers. A stub that printed a few hundred bytes would pass
  # against the defect and test nothing.
  #
  # No GPU needed, and deliberately so: the symptom needs a multi-GPU host to
  # occur naturally, which would strand this on a lane that does not run per-PR.
  # A stub `amd-smi` on `PATH` reaches the same code, but only because the step
  # also points `HOME` at the isolated root. `resolve_amd_smi_binary` tries
  # `default_data_dir()/runtimes/registry` and then the home fallbacks, and both
  # resolve through `runtime_home_dir()` -- the real `$HOME`. `isolate_env` does
  # set `ROCM_CLI_DATA_DIR`, but that does not redirect any of this:
  # `default_data_dir()` never reads that variable. Without the overridden
  # `HOME`, a host with a managed SDK under `~/.rocm` would run the real
  # `amd-smi` and this scenario would fail for an unrelated reason.
  # Linux-only because the stub is a shell script.
  @id:examine-telemetry-survives-large-amd-smi-output @requires-os:linux
  Scenario: examine-24 - GPU telemetry survives an amd-smi that outruns the pipe buffer
    Given amd-smi reports more output than a pipe buffer holds
    When the daemon gathers a bridge snapshot
    Then the snapshot reports amd-smi as available and carries every GPU it described

  # The other side of examine-24's note, and the reason the note needs a size
  # limit. When the probe really does time out, `{error:#}` renders the whole
  # chain -- including `run_with_timeout`'s quote of what the child printed.
  # With an amd-smi that prints a snapshot's worth of JSON and only then
  # stalls, that quote is the entire payload, and the note is not a terminal
  # message: `record_gpu_metrics` copies it into the automation-event and audit
  # JSONL files every 60s, neither ever rotated or capped. Unbounded, the logs
  # grew by the payload's size every minute, forever. So the note must name
  # the timeout, keep enough of the child's output to be worth reading, say
  # that it was shortened -- and stay small.
  #
  # Asserted here rather than only as a unit test because the note's journey is
  # the point: the bound lives in `rocm-core`'s `run_with_timeout` and the
  # claim being made is about what `rocmd` finally reports.
  #
  # Same stub mechanics and the same `HOME` caveat as examine-24 above.
  @id:examine-telemetry-note-is-bounded-when-amd-smi-stalls @requires-os:linux
  Scenario: examine-25 - A stalled amd-smi leaves a bounded note that names the timeout
    Given amd-smi prints more than a pipe buffer holds and then stalls
    When the daemon gathers a bridge snapshot
    Then the snapshot reports amd-smi as unavailable with a bounded note naming the timeout

  # The snapshot asks amd-smi twice -- `static`, then `monitor` -- and reports
  # the first failure it meets. examine-25 covers a `static` that stalls, which
  # returns before `monitor` is ever run; this is the other branch, and it is
  # the one a real multi-GPU host hits more often, because `monitor -g all`
  # carries per-GPU telemetry for every device.
  #
  # The result is a half-degraded snapshot rather than an absent one: amd-smi
  # answered, so it is available and its `static` data stands; only the second
  # probe is missing, and the note is the sole record of why. That note goes to
  # the same automation and audit logs on the same 60s cycle, so it needs the
  # same bound and the same account of the cause -- naming the launch alone
  # would send a reader looking for a missing binary.
  #
  # Same stub mechanics and the same `HOME` caveat as examine-24 above, except
  # that the stub answers the two probes differently.
  @id:examine-telemetry-note-names-the-stalled-monitor-probe @requires-os:linux
  Scenario: examine-26 - A stalled monitor probe keeps the static data and explains itself
    Given amd-smi answers the first probe and then stalls on the second
    When the daemon gathers a bridge snapshot
    Then the snapshot keeps the first probe's GPUs and explains the second with a bounded note naming the timeout

  # `os-release(5)` says to read `/etc/os-release` and, if it does not exist,
  # fall back to `/usr/lib/os-release`. This plants a simulated host root with
  # only the fallback path populated, so a reader that stopped after the first
  # candidate would see no file at all and report an unknown distribution.
  @id:examine-falls-back-to-usr-lib-os-release @requires-os:linux
  Scenario: examine-27 - The inspection falls back to /usr/lib/os-release when /etc/os-release is absent
    Given a machine whose release file exists only at /usr/lib/os-release
    When the user inspects that machine in machine-readable form
    Then the inspection reports the distribution "ubuntu" version "24.04" named "Ubuntu 24.04 LTS"
    And the inspection reports no trouble reading the release file

  # Before this change, a release file that exists but cannot be read (not
  # absent, so no fallback candidate is tried either) silently produced an
  # empty, unreported distro with no failure recorded. It now reports the
  # file as itself, distinctly from both an unknown distribution and a
  # malformed line it never reached. A directory in place of the file is a
  # non-`NotFound` read error that needs no root privilege, unlike a
  # mode-000 file, which CI running as root would read anyway.
  @id:examine-degrades-on-unreadable-release-file @requires-os:linux
  Scenario: examine-28 - An unreadable release file degrades the verdict on a machine with a GPU
    Given a GPU machine whose release file cannot be read
    When the user inspects that machine in machine-readable form
    Then the inspection's verdict is degraded, and its only failure says the release file could not be read

  # `examine` on Windows adds the AMD display driver's version, date and an age
  # line. Windows only: the driver comes from the Windows adapter inventory, so
  # no other platform has these lines. `@requires-gpu` so that a driver exists
  # to be read. The scenario names no driver: it holds the readable form to the
  # machine-readable one, and holds the verdict to the date, so it passes on a
  # machine with an old driver and on one with a current driver, and fails only
  # if the CLI calls a driver old that is not. Whether a driver dated before
  # 27 July 2023 is reported as old needs such a machine and is not covered here.
  @id:examine-windows-driver-version-date-and-age @requires-os:windows @requires-gpu
  Scenario: examine-29 - On Windows the inspection reports the display driver and judges its age by its date
    Given a machine with an AMD GPU
    When the user inspects the system both in full detail and for scripting
    Then the inspection reports the display driver's version and date as the machine-readable form does
    And the inspection calls the driver old only when its date is before 27 July 2023

  # `rocm_install_method` used to report "amdgpu-install"/"tarball-or-other";
  # renamed to "repo-native"/"runfile-or-tarball" alongside the switch away
  # from the amdgpu-install wrapper. It also feeds fix-12's applicability
  # score (not which remediation commands it renders -- that comes from the
  # package family and distro, not this field), so a silent revert of the
  # rename would misfire there without any test catching it -- this pins the
  # JSON contract directly rather than only
  # asserting the human-readable form (examine-06), which never named it. A
  # whitelist rather than one pinned value keeps this hermetic: which method
  # actually fires depends on this host's real ROCm repo markers (some
  # developer machines and self-hosted GPU runners have them, a clean mock
  # lane does not), not just on the install this scenario plants. No GPU
  # needed: the install is planted by the harness (`plant_unmanaged_rocm`),
  # same as examine-06. Linux/WSL only, like examine-12: `probe_rocm_install`
  # only runs there, so `rocm_install_method` is empty on Windows.
  @id:examine-reports-a-current-install-method-name @requires-os:linux
  Scenario: examine-30 - System inspection reports a current install-method name, not the retired amdgpu-install naming
    Given a machine with a ROCm install that was not set up by the CLI
    When the user inspects the system in machine-readable form
    Then the inspection reports a current install-method name

  # The other side of examine-24/25/26, and the user-observable half of the
  # `/dev/kfd` pre-flight (EAI-8457): where those three prove a healthy device
  # still reaches amd-smi, this proves an unopenable one stops the launch from
  # happening at all. (Declared after examine-30 rather than beside them because
  # the scenario index is per-feature and in declaration order.) On a host in
  # that state amd-smi can park in
  # uninterruptible sleep, where no signal and therefore no timeout reaches it,
  # so "declined" is the only outcome that bounds the daemon's 60s telemetry
  # poll. The snapshot degrades; the command still succeeds.
  #
  # Non-vacuity is the whole difficulty here, and it is carried in two places.
  # The stub amd-smi would answer this probe perfectly and records that it ran,
  # so the marker's absence is what distinguishes "refused before the spawn"
  # from "spawned and failed" -- deleting the gate makes this scenario fail
  # rather than merely changing a message. And the note must name the device
  # this run pointed the pre-flight at: the lane that runs this per PR has no
  # `/dev/kfd` of its own, so a build that ignored the seam would decline for
  # the host's own reasons and otherwise look identical.
  #
  # The seam is `ROCM_E2E_KFD_DEVICE`, honoured only by an `e2e-test-hooks`
  # build (`rocm_core::preflight_kfd_device`), and it moves the device the gate
  # opens rather than skipping the gate. `ROCM_CLI_TEST_HOST_ROOT` cannot stand
  # in for it: the gate keeps the real node's veto on purpose, so a simulated
  # root can only ever make it decline -- which is this branch, but leaves
  # examine-24/25/26 unable to reach amd-smi on a GPU-less runner at all.
  # Linux-only, like its three siblings: the stub is a shell script, and the
  # gate is a wave-through on every other platform.
  # `@requires-bare-metal`, not just `@requires-os:linux`: WSL2 reports an
  # os_family of `linux`, so the Linux tag matches there — but on a WSL host
  # with a usable GPU `kfd_readable`'s wave-through short-circuits the device
  # open entirely, and the decline this scenario asserts never happens. The
  # premise is a host where the `/dev/kfd` open is what decides.
  @id:examine-telemetry-declines-an-unopenable-kfd-device @requires-os:linux @requires-bare-metal
  Scenario: examine-31 - An unopenable KFD device stops amd-smi being launched at all
    Given the KFD device cannot be opened
    When the daemon gathers a bridge snapshot
    Then the snapshot says amd-smi was never launched and names the device

  # ROCDXG is found by the dynamic loader through LD_LIBRARY_PATH as well as
  # through the linker cache, and a TheRock tarball under /opt/rocm-<version> is
  # reachable only the first way: nothing registers it with `ldconfig`. The
  # inspection used to require the cache entry regardless, so a working WSL GPU
  # read `wsl_rocdxg_missing` and the CLI refused to serve on it (ROCMAI-870).
  #
  # The planted root supplies `/dev/dxg`, DXCore and the library under
  # `/opt/rocm`, and a stand-in `ldconfig` on PATH answers with a cache that
  # does not list it, so the verdict rests on LD_LIBRARY_PATH alone on every
  # Linux lane, WSL or not. The `@id:examine-rocdxg-missing-without-loader-path`
  # scenario below is its control: the same machine without the variable.
  @id:examine-rocdxg-ready-from-ld-library-path @requires-os:linux
  Scenario: examine-32 - The inspection reports ROCDXG ready when the loader reaches it through LD_LIBRARY_PATH
    Given a WSL machine whose ROCDXG library is on LD_LIBRARY_PATH but not in the linker cache
    When the user inspects that machine in machine-readable form
    Then the inspection reports the ROCDXG driver status "wsl_rocdxg_ready"
    And the inspection reports the ROCDXG library as on LD_LIBRARY_PATH and not in the linker cache
    And the inspection's driver detail does not send the user to register the library with ldconfig

  @id:examine-rocdxg-missing-without-loader-path @requires-os:linux
  Scenario: examine-33 - The inspection reports ROCDXG missing when neither the linker cache nor LD_LIBRARY_PATH reaches it
    Given a WSL machine whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user inspects that machine in machine-readable form
    Then the inspection reports the ROCDXG driver status "wsl_rocdxg_missing"
    And the inspection reports the ROCDXG library as in neither the linker cache nor LD_LIBRARY_PATH
    And the inspection's driver detail says the library is missing from the linker cache

  # A TheRock tarball keeps librocdxg.so beside libhsa-runtime64, which opens it by
  # name and searches its own `$ORIGIN` directory, so the loader finds it from the runtime's own
  # directory: no linker-cache entry and no LD_LIBRARY_PATH. ROCM-30386 reported such
  # a machine as `wsl_rocdxg_missing` while its `rocminfo` enumerated the GPU. The
  # control is `examine-33`, the same machine with the library alone.
  @id:examine-rocdxg-ready-beside-runtime @requires-os:linux
  Scenario: examine-34 - The inspection reports ROCDXG ready when the library sits beside the runtime that opens it
    Given a WSL machine whose ROCDXG library sits beside the ROCm runtime but is in neither the linker cache nor LD_LIBRARY_PATH
    When the user inspects that machine in machine-readable form
    Then the inspection reports the ROCDXG driver status "wsl_rocdxg_ready"
    And the inspection reports the ROCDXG library as beside the runtime and in neither the linker cache nor LD_LIBRARY_PATH
    And the inspection's driver detail does not send the user to register the library with ldconfig

  # `rocm examine --json` asks twice whether `rocminfo` is installed on WSL: the
  # host summary (`summary.wsl.rocminfo`) and the examination (`wsl.rocminfo`).
  # They used to use two different PATH lookups and could disagree; they now use
  # one, and these scenarios hold the two answers level on the cases where
  # the old lookups differed. The planted WSL machine is the one `examine-32` uses
  # (a simulated host root with `/dev/dxg`); the runner's own PATH entries that
  # hold a `rocminfo` are left out, so a runner with ROCm installed cannot be the
  # reason a tool reads as found. The stand-in `rocminfo` prints nothing, so the
  # scenarios are about whether the tool is found, not whether it sees a GPU.
  #
  # The control: a `rocminfo` in a PATH directory is found by both.
  @id:examine-rocminfo-on-path-is-found-by-both-reports @requires-os:linux
  Scenario: examine-35 - Both reports find a rocminfo that sits in a PATH directory
    Given a WSL machine whose rocminfo is in a PATH directory
    When the user inspects that machine in machine-readable form
    Then both reports say rocminfo is installed

  # An empty PATH entry is not the current directory for this lookup: a file named
  # `rocminfo` in the directory the command runs from is not "installed". The
  # summary's old lookup read the entry as the current directory and said it was,
  # while the examination's said it was not. The cost is that a program the CLI
  # starts by bare name can still resolve from the current directory through the
  # operating system, which the lookup does not follow.
  @id:examine-rocminfo-in-working-directory-is-not-installed @requires-os:linux
  Scenario: examine-36 - Neither report reads an empty PATH entry as the working directory
    Given a WSL machine whose only rocminfo is in the directory the command runs from, with an empty entry on PATH
    When the user inspects that machine in machine-readable form
    Then both reports say rocminfo is not installed

  # A PATH that is not valid Unicode is searched. The examination's old lookup read
  # PATH as a `String`, which fails on it, and so found no tool at all while the
  # summary's old lookup still searched it.
  @id:examine-rocminfo-on-a-path-that-is-not-unicode-is-found @requires-os:linux
  Scenario: examine-37 - Both reports search a PATH that is not valid Unicode
    Given a WSL machine whose rocminfo sits in a PATH directory with a name that is not valid Unicode
    When the user inspects that machine in machine-readable form
    Then both reports say rocminfo is installed

  # The control for `examine-36`: the same machine, with `.` as the first PATH
  # entry instead of an empty one. A `.` entry is an ordinary directory, so the
  # lookup finds the stand-in in the working directory. That only happens if the
  # `rocm` child really runs from it, so this scenario fails when the harness does
  # not apply the working directory, and `examine-36`'s "not installed" is then
  # meaningful: the two differ in nothing but the entry.
  @id:examine-rocminfo-in-working-directory-named-on-path-is-found @requires-os:linux
  Scenario: examine-38 - Both reports find a rocminfo in the working directory when PATH names it
    Given a WSL machine whose only rocminfo is in the directory the command runs from, with that directory named on PATH
    When the user inspects that machine in machine-readable form
    Then both reports say rocminfo is installed

  # kfd is linked into `amdgpu` (`HSA_AMD` is a `bool` Kconfig option), so a
  # healthy machine never lists an `amdkfd` module. The report used to read
  # that as "kfd missing". Each scenario plants a module list naming `amdgpu`
  # only, so the answer can come only from the kernel's kfd interfaces.
  @id:examine-reports-kfd-built-into-the-kernel @requires-os:linux
  Scenario: examine-39 - The inspection reports kfd on a machine whose module list has no amdkfd
    Given a machine whose kernel exposes kfd but lists no amdkfd module
    When the user inspects that machine in machine-readable form
    Then the inspection reports kfd as loaded

  # A negative control for examine-39, not proof of the fix: it passes with
  # the fix reverted too, and fails if the kfd check reports true regardless.
  @id:examine-reports-kfd-absent-without-kfd-interfaces @requires-os:linux
  Scenario: examine-40 - The inspection reports kfd as not loaded on a machine without it
    Given a machine whose kernel has no kfd and lists no amdkfd module
    When the user inspects that machine in machine-readable form
    Then the inspection reports kfd as not loaded

  # amdgpu built into the kernel is absent from `lsmod` too, so it was read as
  # "module not loaded" and `rocm diagnose` scored that, plus a DKMS failure
  # and Secure Boot, as evidence. `/sys/bus/pci/drivers/amdgpu` exists for a loaded
  # module and a built-in driver alike. The machine also has a ROCm install
  # and Secure Boot enabled, so the evidence lines are reachable if the flag
  # regresses.
  @id:examine-reports-amdgpu-built-into-the-kernel @requires-os:linux
  Scenario: examine-41 - A built-in amdgpu is reported as loaded and diagnose finds no driver fault
    Given a machine whose kernel has amdgpu built in and lists no amdgpu module
    When the user inspects and diagnoses that machine
    Then the inspection reports amdgpu as loaded
    And the diagnosis cites no missing amdgpu module, DKMS failure or Secure Boot evidence

  # With no module list at all (`lsmod` fails and `/proc/modules` is empty),
  # the kernel's kfd interfaces still answer: kfd is linked into amdgpu, so
  # `/dev/kfd` reports both drivers as loaded rather than leaving them unknown.
  @id:examine-reports-drivers-from-kfd-without-a-module-list @requires-os:linux
  Scenario: examine-42 - The inspection reports kfd and amdgpu from the kernel's kfd node when no module list can be read
    Given a machine whose kernel exposes kfd but whose module list cannot be read
    When the user inspects that machine in machine-readable form
    Then the inspection reports kfd as loaded
    And the inspection reports amdgpu as loaded

  # `rocm examine --json` reads the kernel release twice: the host summary
  # (`summary.kernel`, which the text form prints as `kernel:`) and the examination
  # (`kernel_release`, which the WSL version check and the kernel-dependent
  # diagnoses read). They used to run `uname -r` separately, with different limits
  # and different rules for a failed or malformed answer, and could disagree. They
  # share one read now, so one `--json` run holds the two level on a specific
  # value, not only on both being filled, and the stand-in counts its calls to show
  # that the run asked for the release once: the summary takes the examination's
  # read, so a transient failure cannot make the two fields disagree and a hung
  # `uname` costs one timeout.
  #
  # The stand-in `uname` is planted first on PATH, so the scenario describes a
  # kernel no runner has. It runs on every Linux lane, native or WSL, because both
  # stacks read `uname -r` on both; Windows is out of scope, where the examination
  # leaves `kernel_release` empty and the summary reads `cmd /C ver`.
  @id:examine-reports-one-kernel-release-in-both-forms @requires-os:linux
  Scenario: examine-43 - The summary and the examination report the same kernel release
    Given a machine whose uname reports a kernel release
    When the user inspects that machine in machine-readable form
    Then the summary and the examination report that kernel release
    And that run asked uname for the kernel release once

  # A `uname` that fails is not trusted for what it printed first: the examination
  # used to keep that release while the summary dropped it. Neither reports a
  # kernel now, and a failed read is not a probe failure, so a host without a
  # usable `uname` does not read as degraded.
  @id:examine-reports-no-kernel-release-from-a-failing-uname @requires-os:linux
  Scenario: examine-44 - Neither report keeps a kernel release from a uname that failed
    Given a machine whose uname prints a kernel release and then fails
    When the user inspects that machine in machine-readable form
    Then neither the summary nor the examination reports a kernel release, and neither calls it a failure

  # `rocm examine --json` reads the CPU twice: the host summary (`summary.cpu`,
  # which the text form prints as `cpu:`) and the examination (`cpu_model` and
  # `cpu_vendor`). They used to read `/proc/cpuinfo` separately and spelled the
  # same model differently; they share one reader now, so one `--json` run holds
  # the two level on a specific value, not only on both being filled.
  #
  # The planted machine is a simulated host root holding only a `/proc/cpuinfo`,
  # so the scenario describes a CPU no runner has, and it is not WSL whatever the
  # runner is: this comparison is scoped to hosts where `is_wsl` is false, and
  # `examine-47` holds the same two reports level on a WSL host. The model
  # in `/proc/cpuinfo` has repeated spaces, which the examination used to keep and
  # the summary to collapse. Native Windows reads the same CPU through the system
  # inventory and cannot run on this lane; the unit tests in
  # `crates/rocm-core/src/host_gpu/os_facts.rs` cover it.
  @id:examine-reports-one-cpu-in-both-forms @requires-os:linux
  Scenario: examine-45 - The summary and the examination report the same CPU model and its vendor
    Given a machine that is not WSL whose cpuinfo names an AMD CPU with repeated spaces in its model
    When the user inspects that machine in machine-readable form
    Then the summary and the examination report that CPU model, and the examination reports its vendor as amd

  # A board whose cpuinfo has a `Hardware` line and no `model name` (an Arm board)
  # showed a CPU in the summary and none in the examination. Both read the
  # `Hardware` line now, and the vendor stays unknown because such a file names
  # none.
  @id:examine-reports-a-hardware-line-cpu-in-both-forms @requires-os:linux
  Scenario: examine-46 - Both reports name a CPU that cpuinfo gives only as Hardware
    Given a machine that is not WSL whose cpuinfo has a Hardware line and no model name
    When the user inspects that machine in machine-readable form
    Then the summary and the examination report that CPU model, and the examination reports its vendor as unknown

  # On WSL the examination used to return before it read the CPU, so `cpu_model`
  # was empty and `cpu_vendor` was `unknown` while the summary showed the CPU.
  # It reads the CPU through the same reader as every other Linux host now, so
  # the two reports agree on a WSL host too. The planted machine has a
  # `/dev/dxg`, which is what makes it WSL, and the same cpuinfo as `examine-45`.
  # The other two scenarios compare the two reports on hosts that are not WSL.
  @id:examine-reports-one-cpu-in-both-forms-on-wsl @requires-os:linux
  Scenario: examine-47 - On WSL the summary and the examination report the same CPU model and its vendor
    Given a WSL machine whose cpuinfo names an AMD CPU
    When the user inspects that machine in machine-readable form
    Then on WSL the summary and the examination report that CPU model, and the examination reports its vendor as amd

  # The host probes' subprocess helpers used to read a tool's output until every
  # holder of the pipe had closed it, so a tool that left a background process
  # behind (a helper the tool starts and does not wait for) held the whole
  # inspection until that process exited, however quickly the tool itself did.
  # They now stop reading shortly after the tool exits, and the inspection keeps
  # what the tool printed before that. The stand-in `lspci` prints one AMD GPU,
  # exits 0 and leaves a `sleep` holding its output for 30 seconds; the
  # inspection must finish well inside that and still list the GPU, so what the
  # tool printed before it exited is still collected. It does not pin the length
  # of the grace: that is the unit tests' (`subprocess_runners_pair`).
  # The short listing is also a note and not a failure: the inspection says the
  # PCI list may be incomplete and records no `lspci` failure.
  @id:examine-lspci-leaving-a-background-process-does-not-hold-up-the-inspection @requires-os:linux
  Scenario: examine-48 - A PCI listing tool that leaves a background process behind does not hold up the inspection
    Given a machine whose lspci prints a GPU and leaves a background process holding its output open
    When the user inspects that machine in machine-readable form and the time it takes is measured
    Then the inspection finishes long before the background process does
    And the inspection lists the GPU that lspci printed
    And the inspection notes that the PCI list may be incomplete without reporting a failure

  # A ROCm wheel ships `librocdxg.so.1` beside `libhsa-runtime64`, but the HSA
  # runtime opens `librocdxg.so`, a name the wheel does not ship, so on WSL2 it
  # loads the host's librocdxg and never the copy it was built with. A 10.2 or
  # newer nightly runtime then fails at first GPU use against a host
  # `rocdxg-roct` 1.2.2 (`undefined symbol: hsaKmtSetPersistingCacheSize`), while
  # `driver_status` still reads `wsl_rocdxg_ready`. The inspection lists such a
  # copy; the control is the same runtime with `librocdxg.so` beside it. The
  # install side of the same change (`rocm install sdk` linking the name) needs a
  # real wheel download and is covered by unit tests only.
  @id:examine-lists-a-runtime-librocdxg-its-runtime-does-not-load @requires-os:linux
  Scenario: examine-49 - The inspection lists a managed runtime's librocdxg that its own runtime does not load
    Given a WSL machine with a managed runtime that ships only a versioned librocdxg
    When the user inspects that machine in machine-readable form
    Then the inspection reports the ROCDXG driver status "wsl_rocdxg_ready"
    And the inspection lists that runtime's librocdxg as one its own runtime does not load

  @id:examine-lists-no-runtime-librocdxg-when-the-runtime-loads-its-own @requires-os:linux
  Scenario: examine-50 - The inspection lists nothing when the runtime has librocdxg.so beside its own copy
    Given a WSL machine with a managed runtime that has librocdxg.so beside its own copy
    When the user inspects that machine in machine-readable form
    Then the inspection lists no runtime librocdxg that its own runtime does not load

  # The advice names a command: it has to exist and has to clear the finding.
  @id:examine-runtime-librocdxg-advice-clears-the-finding @requires-os:linux
  Scenario: examine-51 - Running the command the inspection advises clears the runtime librocdxg finding
    Given a WSL machine with a managed runtime that ships only a versioned librocdxg
    When the user runs the command the inspection advises for that runtime's librocdxg and inspects again
    Then the inspection lists no runtime librocdxg that its own runtime does not load

  # The finding is advice about the WSL loader path; a native host with the same
  # runtime gets none.
  @id:examine-lists-no-runtime-librocdxg-off-wsl @requires-os:linux
  Scenario: examine-52 - The inspection lists no runtime librocdxg on a machine that is not WSL
    Given a machine that is not WSL with a managed runtime that ships only a versioned librocdxg
    When the user inspects that machine in machine-readable form
    Then the inspection lists no runtime librocdxg that its own runtime does not load

  # A broken `librocdxg.so` link is as bad as none: the loader's open() fails on
  # it as on a missing file and the runtime loads the host's copy (observed with
  # LD_DEBUG=libs on the 10.2 nightly, which still exited 139). The inspection
  # lists it, and the advised command (which must replace a dangling link, so a
  # plain `ln -s` is not enough) leaves the name reading as the runtime's own copy.
  @id:examine-lists-a-dangling-runtime-librocdxg-link-and-the-advice-clears-it @requires-os:linux
  Scenario: examine-53 - A dangling librocdxg.so link is listed and the advised command replaces it
    Given a WSL machine with a managed runtime whose librocdxg.so is a link to a missing file
    When the user inspects that machine in machine-readable form
    Then the inspection lists that runtime's librocdxg as one its own runtime does not load
    When the user runs the command the inspection advises for that runtime's librocdxg and inspects again
    Then the inspection lists no runtime librocdxg that its own runtime does not load

  # `examine` reports the active runtime's channel, package source, source layout
  # and exact GPU target in the same words and from the same manifest fields as
  # the `provenance:` line `rocm runtimes list` prints for it
  # (`runtime-lifecycle-22`). The planted manifest needs no GPU or download, so
  # this runs on the mock lane.
  @id:examine-reports-where-the-active-runtime-came-from
  Scenario: examine-54 - Examining the system says where the active runtime came from
    Given the active runtime is a nightly runtime installed for one exact GPU
    When the user inspects the system in full detail
    Then the runtime state names the channel, package source, source layout and exact GPU target that runtime was installed from
  # ROCMAI-40. The ROCm runtime can be told to show only some of a machine's
  # GPUs (a visibility mask, for example to hide an integrated GPU), and the
  # GPUs it lists then have to be matched to the ones the machine has. They were
  # matched by list position, so with the first GPU hidden its entry took the
  # second GPU's model name, architecture and integrated/discrete verdict, and
  # the second kept none. Each is now matched by its own PCI address. The machine
  # is simulated: a native Linux root whose kernel topology has two GPUs, at
  # 0000:03:00.0 (gfx1100) and 0000:04:00.0 (gfx1101), an `lspci` stand-in that
  # lists an empty bus, and a `rocminfo` stand-in that lists only the second, as
  # "AMD Radeon RX 7800 XT" with that card's `BDFID`. The other rows (no address
  # from the runtime, counts that differ, an address in two PCI domains, a
  # partitioned card) are the unit tests in `examine/linux_gpus.rs`.
  @id:examine-each-gpu-keeps-its-own-reading @requires-os:linux
  Scenario: examine-55 - A GPU the ROCm runtime cannot see does not borrow another GPU's identity
    Given a machine with two AMD GPUs of which the ROCm runtime can see only the second
    When the user inspects that machine in machine-readable form
    Then the second GPU is reported with the model name the runtime gave it, its own architecture and as a discrete GPU
    And the first GPU is reported with its own architecture, no model name and no claim about whether it is integrated

  # ROCMAI-40. `HSA_OVERRIDE_GFX_VERSION` makes the ROCm runtime report another
  # GPU architecture than the card's own -- a common workaround for a card the
  # runtime does not support -- and `rocminfo` inherits it. The runtime's reading
  # is matched to the card by PCI address and supplies the model name, but it
  # does not replace the architecture the card already has from the kernel, or
  # the integrated/discrete verdict that follows from it, so `rocm diagnose`'s
  # override check holds the card's native architecture against the framework's
  # arch list. The machine is simulated: a native Linux root whose kernel
  # topology has one gfx1103 integrated GPU at 0000:c4:00.0, an `lspci` stand-in
  # that lists an empty bus, and a `rocminfo` stand-in that, like the real
  # runtime, reports that GPU as gfx1100 at the same address only while
  # HSA_OVERRIDE_GFX_VERSION is 11.0.0, which the scenario sets, and as an APU
  # either way. The stand-in leaves a marker when it runs with the override,
  # and the scenario requires it, so it cannot pass on the native listing.
  # What it proves is that the overridden target does not replace the card's
  # own. It does not prove where the integrated verdict comes from: gfx1103 is
  # an APU under the target rule as well, so the runtime's `Memory Properties`
  # reading deciding the verdict is proved by the unit test
  # `a_matched_agents_verdict_is_its_memory_properties_reading_or_else_the_target_rule`.
  @id:examine-overridden-runtime-target-keeps-native @requires-os:linux
  Scenario: examine-56 - A runtime told to report a different GPU architecture does not change the architecture reported for the card
    Given a machine whose integrated GPU the ROCm runtime is told to report as another architecture
    When the user inspects that machine in machine-readable form
    Then the integrated GPU is reported with its own architecture and as integrated
    And the integrated GPU is reported with the model name the runtime gave it

  # ROCMAI-40. The PCI scan can only look a GPU's architecture up, by its
  # device id and, for an id it does not know, by its model name, and a lookup
  # can be wrong (Krackan Point's name used to read as gfx1150, while its
  # device id says gfx1152). The kernel states the architecture of each GPU it
  # exposes, so where the two disagree at the same PCI address the kernel's is
  # reported, and the integrated/discrete verdict follows it. The machine is
  # simulated so the disagreement does not depend on any one table entry: a
  # native Linux root whose `lspci` stand-in lists a "Phoenix2" (a device id
  # the PCI-id table lacks, whose name the name table reads as gfx1103,
  # integrated) at 0000:05:00.0, and whose kernel topology has a gfx1100 node
  # at that address.
  @id:examine-kernel-architecture-outranks-the-name-guess @requires-os:linux
  Scenario: examine-57 - The kernel's architecture is reported over one guessed from the GPU's model name
    Given a machine whose PCI listing names a GPU model the kernel reports as another architecture
    When the user inspects that machine in machine-readable form
    Then the GPU is reported with the architecture the kernel gives it, as a discrete GPU

  # ROCMAI-40. When the PCI listing cannot name a GPU at all (no model name
  # either table knows, as on the Strix Halo of ROCm/rocm-cli#449 at the time
  # it was filed, before its device id joined the table), the
  # scan has no architecture for it and calls it discrete by default. The
  # kernel's architecture fills that gap, and when it is an integrated GPU's the
  # GPU is reported as integrated. This scenario covers the host where the ROCm
  # runtime lists no GPU; a runtime that does list it states the verdict itself
  # (unit-tested in `examine/linux_gpus.rs`). The machine is simulated: a native
  # Linux root whose `lspci` stand-in lists a nameless "Device 7fff" at 0000:c3:00.0 (an id no table
  # knows, so the gap does not depend on one table entry), whose kernel
  # topology has a gfx1151 node at that address, and whose `rocminfo` stand-in
  # lists no GPU.
  @id:examine-kernel-architecture-fills-an-unnamed-gpu @requires-os:linux
  Scenario: examine-58 - A GPU the PCI listing cannot name takes the kernel's architecture and is reported as integrated
    Given a machine whose PCI listing cannot name its GPU and whose kernel reports an integrated architecture for it
    When the user inspects that machine in machine-readable form
    Then the unnamed GPU is reported with the kernel's architecture, as an integrated GPU

  # ROCMAI-40. Without a bus address in the ROCm runtime's listing, nothing says
  # which card a reading belongs to. Pairing the readings with the listed GPUs
  # by position would be a guess, and on a multi-GPU host a wrong guess puts one
  # card's model name and architecture on another, so the readings are not
  # applied to any GPU and the inspection says so. The machine is simulated: a
  # native Linux root whose kernel topology has two GPUs, at 0000:03:00.0
  # (gfx1100) and 0000:04:00.0 (gfx1101), an `lspci` stand-in that lists an
  # empty bus, and a `rocminfo` stand-in that lists both GPUs in the same order
  # and with the same architectures but prints no `BDFID:` line for either.
  @id:examine-unaddressed-runtime-readings-are-reported-not-guessed @requires-os:linux
  Scenario: examine-59 - GPU readings the ROCm runtime does not tie to a card are reported, not guessed
    Given a machine with two AMD GPUs whose ROCm runtime lists both without saying which card is which
    When the user inspects that machine in machine-readable form
    Then each GPU is reported with its own architecture and no model name
    And the inspection says the runtime's readings could not be matched to a listed GPU


  # ROCMAI-550. `rocm examine` answers "can this machine run ROCm?" with a
  # `rocm_support` line on EVERY host -- the ROCm-capable runners and the no-GPU
  # mock lane included, not only the Vulkan-only hosts the ticket started from.
  # Other surfaces send people here for that answer (`lemonade_engine_note` in
  # apps/rocm/src/main.rs tells an unclassifiable host to run `rocm examine`), so
  # silence there is a dead end rather than a smaller report.
  #
  # Deliberately untagged: the line's content is keyed to what this host turns
  # out to be, so the lanes disagreeing about their GPUs is the coverage rather
  # than an obstacle to it. The assertion is a cross-check and not a tautology --
  # the claim is held against `detected_gfx_target` and
  # `compatible_therock_family` from the same report, so a line reading "full
  # ROCm/HIP support" on the mock lane, or "not supported by ROCm" on an MI300X,
  # fails here.
  @id:examine-reports-this-hosts-rocm-support-level
  Scenario: examine-60 - System inspection says whether this machine's GPU is supported by ROCm
    When the user inspects the system in full detail
    Then the inspection states this host's ROCm support level
    And the support level agrees with the GPU the inspection detected
    And the support level leaves a command that fits this host

  # The `VulkanOnly` door needs a Renoir/Cezanne Vega APU and no runner has one,
  # but it does not need the hardware: only the two signals the CLI reads for it
  # -- a KFD node naming the target, and the host's Vulkan driver state -- both
  # of which the harness can plant. So these run on the ungated mock lane, which
  # is the lane that has neither.
  #
  # Each pins one of the answers a probe can reach where inference from the gfx
  # table reaches only one: "no ROCm build" does not mean "Vulkan then" on a
  # machine nobody has looked at, and these scenarios are what keep those
  # answers distinguishable.
  @id:examine-names-the-vulkan-driver-an-unsupported-gpu-can-use @requires-os:linux
  Scenario: examine-61 - A GPU the official stack rejects is told which way it can still run models
    Given a machine whose GPU has no official support but has a working Vulkan driver
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection reports that models can still run through Vulkan
    And the inspection names the Vulkan driver it found

  # What this plants is the exit-0-and-empty shape, not a driverless host. A
  # host with no driver at all fails to create a Vulkan instance and exits
  # non-zero, which the probe reads as a source that did not answer -- so such
  # a host is reported as inconclusive, not as a confirmed absence. Confirmed
  # absence is deliberately the narrower claim (see `VulkanStatus::Absent` for
  # why a failing probe must not be promoted to one), and this scenario covers
  # that narrower claim rather than the driverless host.
  @id:examine-does-not-promise-vulkan-without-a-driver @requires-os:linux
  Scenario: examine-62 - A machine with no way to run models is not told it has one
    Given a machine whose GPU has no official support and no Vulkan driver
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not claim models can run through Vulkan
    And the inspection says no Vulkan driver was found

  # A software renderer is a complete Vulkan implementation that runs on the
  # CPU. Counting it would put a GPU-required run on the processor while
  # reporting a GPU path - the one outcome the no-fallback rule exists to
  # prevent, reached through a backend rather than a policy change.
  @id:examine-does-not-count-a-software-renderer-as-a-gpu-path @requires-os:linux
  Scenario: examine-63 - A software renderer does not count as a way to run on the GPU
    Given a machine whose GPU has no official support and only a software renderer
    When the user inspects that machine in full detail
    Then the inspection does not claim models can run through Vulkan
    And the inspection says the only renderer it found runs on the CPU

  # The shape examine-62 does not reach. examine-62 plants a `vulkaninfo` that
  # runs and reports no devices, which is the only shape that earns a confirmed
  # absence; this host has no `vulkaninfo` to ask at all, and must be told the
  # check could not be made rather than either promised Vulkan or declared to
  # have nothing.
  #
  # Known gap, measured rather than assumed: a real `vulkaninfo` on a Linux host
  # with no reachable driver does NOT produce examine-62's shape. It prints
  # "Found no drivers!" and exits 1, which this probe classifies as
  # inconclusive — so such a host lands at *this* scenario's level rather than
  # examine-62's. Telling "no drivers" apart from "the tool is broken" needs the
  # loader's own message, which the shared capture discards.
  @id:examine-cannot-confirm-vulkan-without-vulkaninfo @requires-os:linux
  Scenario: examine-64 - A machine that cannot be checked for Vulkan is not told either way
    Given a machine whose GPU has no official support and no way to check Vulkan
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not claim models can run through Vulkan
    And the inspection says it could not confirm whether a Vulkan driver is there

  # examine-63 with one thing changed: the manifest beside the software renderer
  # names a real GPU driver. That is the common `render`-group permission shape
  # -- the driver is installed, and the user's own account cannot open the
  # device, so the loader falls back to llvmpipe -- and it is the one case where
  # the device evidence must NOT be allowed to deny the driver. "No Vulkan GPU
  # driver was found - install one" would contradict the `icds` field of the
  # same report and name an install the host has already done.
  #
  # The pair is the test: examine-63 and this scenario plant the same
  # enumeration and differ only in the manifest, so an implementation that reads
  # the devices before the manifests passes one and fails the other instead of
  # collapsing both into a confirmed absence.
  @id:examine-does-not-deny-an-installed-vulkan-driver-a-software-renderer-masks @requires-os:linux
  Scenario: examine-65 - An installed GPU driver masked by a software renderer is not reported as missing
    Given a machine whose GPU has no official support and a Vulkan driver masked by a software renderer
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not say a Vulkan driver is missing
    And the inspection names the installed Vulkan driver it could not confirm

  # NOT covered end to end: the one-line banner at the top of `rocm engines`.
  #
  # A pair of scenarios was written for it and removed again. They planted a GPU
  # the official stack rejects and differed only in whether a Vulkan driver
  # answered, on the premise that the banner would say "Vulkan" for one and
  # "a GPU is required" for the other. It cannot: `rocm engines` resolves its
  # level through `host_gpu_support_level`, which passes
  # `VulkanStatus::Unknown` on purpose so the listing stays cheap and never
  # spawns `vulkaninfo`. Both hosts therefore read `VulkanOnly` from the gfx
  # table alone. The no-driver arm failed, and the driver arm passed for a
  # reason that had nothing to do with the driver it planted.
  #
  # So the banner's wording stays unit-tested against `GpuSupportLevel`
  # literals. Covering it end to end means either driving `rocm examine`'s
  # banner (it does probe) or giving the listing a probe, which is the cost
  # decision recorded on `host_gpu_support_level`.

  # The remaining three arms of the "a GPU driver is installed, but nothing
  # confirms it reaches a GPU" split. examine-65 covers the fourth (a software
  # renderer masking it); all four render the same `vulkan:` status and differ
  # only in the sentence that tells the user what to do next, so the status
  # alone cannot tell them apart and each needs its own scenario (AGENTS.md
  # section 3).
  #
  # This one enumerates real hardware that is simply not AMD. It must not be
  # reported as a missing driver, and must not be told to install `vulkaninfo`
  # -- the tool ran and answered.
  @id:examine-names-a-non-amd-enumeration-as-such @requires-os:linux
  Scenario: examine-66 - A machine whose only Vulkan device is not an AMD GPU is told exactly that
    Given a machine whose GPU has no official support and a Vulkan driver that enumerates only non-AMD hardware
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not say a Vulkan driver is missing
    And the inspection says none of the enumerated devices is an AMD GPU

  # `vulkaninfo` ran, exited 0 and listed nothing. The answer is in hand, so
  # sending this user to install `vulkaninfo` would name a tool they already
  # have -- the usual cause is a `render`-group permission problem.
  @id:examine-does-not-send-an-answered-host-after-vulkaninfo @requires-os:linux
  Scenario: examine-67 - A machine whose Vulkan driver enumerates nothing is not sent to install vulkaninfo
    Given a machine whose GPU has no official support and a Vulkan driver that enumerates nothing
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not say a Vulkan driver is missing
    And the inspection says vulkaninfo ran and listed no device

  # examine-67 with one thing changed: no `vulkaninfo` on the host at all. This
  # is the only one of the four where "install `vulkaninfo` to confirm" is true,
  # and the pair is the test -- an implementation that stops distinguishing
  # "answered empty" from "never ran" passes one and fails the other.
  @id:examine-asks-an-unanswered-host-to-install-vulkaninfo @requires-os:linux
  Scenario: examine-68 - A machine with a Vulkan driver but no vulkaninfo is asked to install it
    Given a machine whose GPU has no official support and a Vulkan driver but no way to enumerate
    When the user inspects that machine in full detail
    Then the inspection reports the GPU as unsupported by the official stack
    And the inspection does not say a Vulkan driver is missing
    And the inspection asks for vulkaninfo to confirm

  # The help's own worked examples are the first thing a new user copies, so a
  # model named there has to be one this CLI can serve. The check accepts either
  # form the README documents, a name the model listing knows or an explicit
  # `owner/repo` reference, so it does not prescribe which model the examples use.
  #
  # The help used to name a model the CLI could not resolve; #296 (EAI-8011)
  # swapped it for a catalog alias. This guards that fix.
  #
  # Known limit: the scenario reads only `rocm help` and `rocm serve --help`, and
  # checks the `rocm serve <model>` examples in them, so a model named in another
  # command's examples (a `rocm chat` example, say) is not checked here.
  @id:examine-help-serve-example-names-a-resolvable-model
  Scenario: examine-69 - Every model the help offers as an example is one the CLI can resolve
    When the user reads the serve examples the help offers
    Then every model named there is one the CLI can resolve

  # Running the CLI with no subcommand and running its dashboard command open two
  # different screens. When the help describes them as one, a reader cannot learn
  # what the plain command does or that there is anything else to reach.
  #
  # The help used to call the plain command the dashboard; #296 (EAI-8011) now
  # describes it as the launcher. This guards that fix, and reads the one sentence
  # about the plain command rather than the whole help, so a mention of the
  # dashboard elsewhere in it does not trip the check.
  @id:examine-help-describes-the-default-command
  Scenario: examine-70 - The help tells the two ways of opening a screen apart
    When the user asks for help
    Then running the CLI with no subcommand is not described as the dashboard command

  # Whether a GPU is integrated decides what a user sees: `rocm diagnose`
  # raises `fix-9-igpu-dgpu` from `is_apu` only on a host with both an
  # integrated and a discrete AMD GPU, and on a single-GPU host whose target is
  # an APU family (whose "VRAM" is a BIOS carve-out of system RAM) `rocm serve`
  # withholds its low-VRAM warning and `rocm diagnose --model` does not judge
  # the fit against the carve-out; those two ask the same `gfx_is_apu_family`
  # predicate `is_apu` is derived from. Every AMD GPU on this bus
  # used to be misreported: the PCI scan ignored the `[1002:xxxx]` device id,
  # so a GPU `pci.ids` cannot name ("Device") got no architecture; `examine`
  # kept its own name table, which called Krackan Point gfx1150 (it is gfx1152)
  # and knew the Renoir codename only as "some APU" and Mendocino not at all;
  # gfx1037 was not classified as integrated; and neither table named the
  # Ryzen 9000 desktop's Granite Ridge iGPU (`13c0`) by its device id or its
  # name, so it read as a discrete card with no architecture. Its row carries
  # both, as a current `pci.ids` prints it; the unit tests in `gfx_target` and
  # `examine::linux_gpus` pin each lookup on its own. The Ryzen AI Max's Strix
  # Halo iGPU (`1586`) was the same again: not in the name table either, and
  # at the time ROCm/rocm-cli#449 was filed `pci.ids` had no entry for it, so
  # its row is planted bare, like Raphael's.
  #
  # The host is simulated, so this runs on every Linux lane, GPU or not. A
  # stand-in `lspci` on PATH lists the seven GPUs as `lspci -nn -D` prints
  # them, a stand-in `rocminfo` lists no agents, and the simulated host root
  # has no kernel topology, so the PCI scan alone names every card. (What
  # `rocminfo` adds is covered by `examine-55` to `examine-59`.)
  @id:examine-tells-integrated-gpus-from-discrete-ones @requires-os:linux
  Scenario: examine-71 - The inspection tells integrated GPUs from discrete ones by the part they are
    Given a machine whose PCI bus lists a Radeon RX 7900 XTX and six integrated AMD GPUs
    When the user inspects that machine in machine-readable form
    Then the inspection names each GPU's architecture and reports only the RX 7900 XTX as discrete
    And the inspection reports the machine as having both an integrated and a discrete AMD GPU

  # A Raven Ridge or Picasso integrated GPU is named by no lookup table: its
  # device id is not in the device-id table and `pci.ids`' "Raven Ridge" is not
  # in the name table. Its architecture reaches the CLI only from the kernel's
  # GPU topology, which reports gfx902. The report used to take that
  # architecture but keep the PCI scan's "not an APU" default, so a Raven
  # laptop with a discrete card reported no integrated GPU and
  # `fix-9-igpu-dgpu` could not fire on it.
  #
  # The host is simulated, so this runs on every Linux lane, GPU or not: a
  # stand-in `lspci` lists the two GPUs, a stand-in `rocminfo` lists no agents,
  # and the simulated host root carries a kernel topology node for each card.
  @id:examine-classifies-an-igpu-from-the-kernel-topology @requires-os:linux
  Scenario: examine-72 - An integrated GPU that only the kernel identifies is reported as integrated
    Given a machine with a Raven Ridge integrated GPU and a discrete AMD GPU that only the kernel identifies
    When the user inspects that machine in machine-readable form
    Then the inspection reports the Raven Ridge GPU as an integrated gfx902 and the other card as discrete
    And the inspection reports the machine as having both an integrated and a discrete AMD GPU

  # The same where no PCI scan answers at all: an ordinary ROCm container ships
  # no `pciutils`, so the kernel's topology is the only list of GPUs, and a
  # card listed from it alone is integrated when its architecture is in an APU
  # family and carries no verdict otherwise (the kernel states no packaging).
  # Mendocino's gfx1037 was in no APU family, so such a host reported no
  # integrated GPU. Simulated as `examine-72` is, with a stand-in `lspci` that
  # lists nothing and no PCI address on either topology node.
  @id:examine-classifies-gpus-only-the-kernel-lists @requires-os:linux
  Scenario: examine-73 - An integrated GPU that only the kernel lists is reported as integrated
    Given a machine whose only list of GPUs is the kernel's, naming a Mendocino integrated GPU and a Radeon RX 9070 XT
    When the user inspects that machine in machine-readable form
    Then the inspection reports the Mendocino GPU as integrated and makes no claim about the RX 9070 XT
    And the inspection reports the machine as having an integrated AMD GPU and no discrete one

  # A description longer than the terminal used to wrap back to column 0, so its
  # tail read as the start of another command. clap's `wrap_help` feature (the
  # workspace `Cargo.toml`) is what turns on wrapping and the hanging indent. The
  # longest command row is a little over 100 characters, so examine-74 and
  # examine-75 are widths at which a description must wrap; without the feature
  # both fail (nothing wraps, and a row is wider than the terminal). examine-76 is
  # the control the other way: a terminal wide enough for every row must not be
  # wrapped, and it passes with or without the feature. `COLUMNS` carries the width
  # because the harness reads a pipe. One scenario per width, not an outline: the
  # harness keys results by `@id`.
  @id:examine-help-wraps-long-descriptions-in-an-80-column-terminal
  Scenario: examine-74 - A long command description continues under its column in an 80-column terminal
    Given a terminal 80 columns wide
    When the user asks for help
    Then some command descriptions continue on a second line
    And every continuation line is aligned under the description column
    And no line of the help is wider than 80 columns

  @id:examine-help-wraps-long-descriptions-in-a-100-column-terminal
  Scenario: examine-75 - A long command description continues under its column in a 100-column terminal
    Given a terminal 100 columns wide
    When the user asks for help
    Then some command descriptions continue on a second line
    And every continuation line is aligned under the description column
    And no line of the help is wider than 100 columns

  @id:examine-help-leaves-descriptions-whole-in-a-200-column-terminal
  Scenario: examine-76 - A wide terminal shows each command description on one line
    Given a terminal 200 columns wide
    When the user asks for help
    Then no command description continues on a second line
    And no line of the help is wider than 200 columns

  # ROCMAI-774. `rocm examine` used to print every host detail on every run, so
  # the answer scrolled off the screen. The default is now a short result, and
  # the details are behind `--verbose`. The scenarios above that assert on a
  # detail say "in full detail"; these say "checks", which is the default form.
  #
  # The hosts are simulated, so these run on every Linux lane, GPU or not: a
  # KFD node names the GPU, a stand-in `lspci` lists nothing, and the planted
  # root carries (or lacks) the `amdgpu` module. A ready machine is the case the
  # ticket measures; the other two are the ones a bare summary would have
  # silenced.
  @id:examine-short-report-for-a-ready-machine @requires-os:linux
  Scenario: examine-77 - A machine that is ready gets its answer on one screen
    Given a machine with a supported AMD GPU and a working driver
    When the user checks the machine
    Then the short report is printed with a successful exit
    And the report fits on one screen
    And the report says the GPU has full ROCm support
    And the report lists no per-field details

  # The driver line says the driver is not ready; what is missing used to be a
  # line among sixty. The comparison is with the full report's own reading, so
  # the short one cannot make up a reason.
  @id:examine-short-report-says-what-the-driver-lacks @requires-os:linux
  Scenario: examine-78 - A machine whose driver is not ready is told what is missing
    Given a WSL machine whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user checks the machine and then asks for the full report
    Then the report says the driver is not ready
    And the report says what is missing from the driver, as the full report does
    And the report fits on one screen

  # The `rocm_support` verdict is the one fact in the details a short report
  # must not lose: the header calls a gfx90c "detected", and only the verdict
  # says ROCm cannot use it.
  @id:examine-short-report-keeps-the-support-verdict @requires-os:linux
  Scenario: examine-79 - A GPU that ROCm cannot use is still called out without the full report
    Given a machine whose GPU has no official support but has a working Vulkan driver
    When the user checks the machine and then asks for the full report
    Then the report says the GPU is not supported by ROCm, as the full report does
    And the report fits on one screen

  @id:examine-full-report-extends-the-short-one @requires-os:linux
  Scenario: examine-80 - The full report is the short result followed by every detail
    Given a machine with a supported AMD GPU and a working driver
    When the user checks the machine and then asks for the full report
    Then the full report opens with the lines the short report opens with and goes on to the details

  @id:examine-short-report-says-how-to-get-more
  Scenario: examine-81 - The short report says how to get the full report
    When the user checks the machine
    Then the report names how to get the full report and the machine-readable one
    And asking for the full report the way the report says gives the full report
    And asking for the machine-readable report the way the report says gives the machine-readable report

  @id:examine-refuses-the-full-and-machine-readable-reports-together
  Scenario: examine-82 - Asking for the full report and the machine-readable report together is refused
    When the user asks for the full report and the machine-readable report together
    Then the command is refused and the refusal names both options

  # On Windows the report's GPU target comes from the summary's adapter
  # inventory and the machine-readable list of GPUs from the examination's, two
  # stacks that read the same adapters, so the target the report names has to be
  # carried by an AMD GPU in the list. It holds the two level; it does not show
  # that they share one query (a unit test does). A hosted lane has no GPU, so
  # this runs on the self-hosted Windows GPU lane only.
  @id:examine-windows-listed-gpu-matches-the-reported-target @requires-os:windows @requires-gpu
  Scenario: examine-83 - On Windows the GPU the report names is listed in the machine-readable form
    Given a machine with an AMD GPU
    When the user inspects the system both in full detail and for scripting
    Then the report names the machine's GPU target
    And the machine-readable form lists an AMD GPU with that same target

  # `rocmd` once printed the frozen workspace package version (0.1.0) while
  # `rocm` printed its release tag, so one install reported two versions. Both
  # binaries resolve the version in `build-support/version.rs`; this checks the
  # supervisor prints the same string as the CLI. It needs the rocmd binary the
  # `cargo xtask e2e` harness builds (ROCM_CLI_ROCMD_BINARY).
  @id:examine-supervisor-reports-the-cli-version
  Scenario: examine-84 - The supervisor reports the same version as the CLI
    When the user asks the CLI and the supervisor for their versions
    Then the supervisor reports the version string the CLI reports

  # The supervisor offers an `examine` tool to MCP clients, and answers it with
  # the full report of `rocm examine --verbose`, which it gets by running `rocm`.
  # It used to run itself instead, so a client got the supervisor's "unrecognized
  # subcommand" refusal in place of a report. It needs the `rocmd` the
  # `cargo xtask e2e` harness builds (ROCM_CLI_ROCMD_BINARY) with the `rocm`
  # under test installed beside it, as both are in a release directory.
  @id:examine-supervisor-examine-tool-answers-with-the-cli-report
  Scenario: examine-85 - The supervisor's examine tool answers with the full report
    When a tool-using client calls the examine tool through the supervisor
    Then the supervisor answers with the full report and no error

  # `blacklistamdgpu`, with no whitespace after the directive, is not a modprobe
  # directive, so a file holding only that line blacklists nothing; a file with
  # a real `blacklist amdgpu` line is still reported. The unit test
  # `blacklist_amdgpu_detection` pins the line grammar; this pins what a user
  # sees in `rocm examine`, whose field `rocm diagnose` reads.
  @id:examine-blacklistamdgpu-without-whitespace-is-not-a-blacklist @requires-os:linux
  Scenario: examine-86 - A modprobe line with no whitespace after the directive is not reported as a blacklist
    Given a machine whose modprobe configuration has a real blacklist and a malformed one
    When the user inspects that machine in machine-readable form
    Then the inspection reports amdgpu as blacklisted only in the file with the real blacklist

  # A ROCm Core SDK installed from the distribution's own packages lives under
  # `/usr`, not under the `/opt/rocm` roots the unmanaged-install search walks, so
  # `examine` used to report no SDK on it at all and greet the user with "No ROCm
  # installs saved yet". The fixture is a simulated host root per distribution: its
  # `os-release`, and the installed-package record its package manager keeps. dpkg's
  # is a text file under the host root; rpm's is a database, so the fixture puts a
  # stand-in `rpm` first on PATH that answers the one query the CLI makes. Linux
  # only, and `@requires-no-gpu` (the mock lane): a GPU host can carry a real
  # `/opt/rocm`, which the unmanaged-install search still reads from the real
  # filesystem and which would change the version these scenarios expect. One
  # scenario per distribution because each family records the package differently.
  @id:examine-recognises-a-distribution-packaged-sdk-on-ubuntu @requires-os:linux @requires-no-gpu
  Scenario: examine-87 - A ROCm Core SDK installed from Ubuntu's packages is recognised
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection shows the SDK's version
    And the inspection does not claim nothing is installed

  @id:examine-recognises-a-distribution-packaged-sdk-on-debian @requires-os:linux @requires-no-gpu
  Scenario: examine-88 - A ROCm Core SDK installed from Debian's packages is recognised
    Given a Debian machine with the ROCm Core SDK installed from its distribution packages
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection shows the SDK's version
    And the inspection does not claim nothing is installed

  @id:examine-recognises-a-distribution-packaged-sdk-on-rhel @requires-os:linux @requires-no-gpu
  Scenario: examine-89 - A ROCm Core SDK installed from RHEL's packages is recognised
    Given a RHEL machine with the ROCm Core SDK installed from its distribution packages
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection shows the SDK's version
    And the inspection does not claim nothing is installed

  @id:examine-recognises-a-distribution-packaged-sdk-on-fedora @requires-os:linux @requires-no-gpu
  Scenario: examine-90 - A ROCm Core SDK installed from Fedora's packages is recognised
    Given a Fedora machine with the ROCm Core SDK installed from its distribution packages
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection shows the SDK's version
    And the inspection does not claim nothing is installed

  # The distribution's SDK is reported, and the CLI's own runtime stays on offer:
  # the two live side by side, as a pre-existing `/opt/rocm` does (examine-06).
  @id:examine-offers-a-managed-install-beside-a-distribution-sdk @requires-os:linux @requires-no-gpu
  Scenario: examine-91 - A CLI-managed install is still offered beside a distribution-packaged SDK
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection suggests setting up a CLI-managed install

  # The other side of examine-87..90: a host root with a package record that holds
  # no ROCm Core package must not be reported as having one. Skipped where a GPU is
  # usable: those hosts can carry a real `/opt/rocm`, which the unmanaged-install
  # search still reads from the real filesystem, and that would be a ROCm install
  # this scenario's premise denies.
  @id:examine-still-reports-no-sdk-where-none-is-installed @requires-os:linux @requires-no-gpu
  Scenario: examine-92 - A machine with no ROCm Core SDK is still reported as having none
    Given a machine with no ROCm Core SDK installed
    When the user inspects that machine in full detail
    Then the inspection reports no SDK
    And the inspection reports that nothing is installed

  # An AMD driver repository (`rocm install driver` writes `amdgpu.list`) does not
  # say whose ROCm Core package is installed: Debian and Ubuntu name the
  # distribution's `librocm-core1` where AMD's is `rocm-core`, so the
  # distribution's SDK is still reported beside it. The install-method label is a
  # deliberate, known limitation: a repository marker has always labelled the host
  # `repo-native`, and it still does, so the repository repair in `rocm diagnose` is
  # unchanged.
  @id:examine-reports-a-distribution-sdk-beside-an-amd-driver-repository @requires-os:linux @requires-no-gpu
  Scenario: examine-93 - A distribution SDK is still reported on a machine with AMD's driver repository
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    And the machine has AMD's driver repository configured
    When the user inspects that machine both in full detail and for scripting
    Then the inspection reports the SDK as installed from the distribution
    And the inspection does not claim nothing is installed
    And the inspection shows it saw AMD's driver repository
    And the inspection labels the install as AMD's repository install, as it always has

  # A ROCm root a person put under `/opt` is its own install with its own version.
  # The distribution's package is a second one, and the inspection reports both.
  @id:examine-reports-a-distribution-sdk-beside-a-path-install @requires-os:linux @requires-no-gpu
  Scenario: examine-94 - A distribution SDK and a pre-existing install are both reported
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    And the machine also has a ROCm install that was not set up by the CLI
    When the user inspects that machine in full detail
    Then the inspection reports the SDK as installed from the distribution
    And the inspection reports the install as pre-existing
    And the inspection names that install's version

  # On an rpm host the package name is shared with AMD's own `rocm-core`, so the
  # package's vendor says whose it is: AMD's is AMD's install, which the CLI
  # reports through the other probes, and not one the distribution installed.
  @id:examine-does-not-take-amds-rocm-core-for-the-distributions @requires-os:linux @requires-no-gpu
  Scenario: examine-95 - A ROCm Core package from AMD's repository is not reported as the distribution's
    Given a RHEL machine with the ROCm Core package installed from AMD's repository
    When the user inspects that machine in full detail
    Then the inspection reports no SDK
    And the inspection reports that nothing is installed

  # `rocm version` reads the same detection as `rocm examine`, so a machine whose
  # only SDK is the distribution's package is not told it has none.
  @id:examine-version-reports-a-distribution-packaged-sdk @requires-os:linux @requires-no-gpu
  Scenario: examine-96 - The version command reports a ROCm Core SDK installed from the distribution's packages
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    When the user asks that machine for its versions
    Then the version output names the SDK and its version as installed from the distribution

  # A ROCm root a person put under `/opt` and the distribution's package are two
  # installs, and the version command names both rather than one in place of the other.
  @id:examine-version-reports-a-path-install-beside-a-distribution-sdk @requires-os:linux @requires-no-gpu
  Scenario: examine-97 - The version command reports a pre-existing install and the distribution's SDK together
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    And the machine also has a ROCm install that was not set up by the CLI
    When the user asks that machine for its versions
    Then the version output names both the pre-existing install and the distribution's SDK

  # An install whose version cannot be read is still an install, and the version
  # command says so, not that none was found.
  @id:examine-version-reports-a-path-install-whose-version-is-unreadable @requires-os:linux @requires-no-gpu
  Scenario: examine-98 - The version command reports a pre-existing install whose version cannot be read
    Given a machine with no ROCm Core SDK installed
    And the machine also has a ROCm install whose version cannot be read
    When the user asks that machine for its versions
    Then the version output names the install and says its version is unknown

  # A package whose version cannot be read is still the distribution's SDK, and the
  # inspection says so without inventing a version.
  @id:examine-reports-a-distribution-sdk-whose-version-is-unreadable @requires-os:linux @requires-no-gpu
  Scenario: examine-99 - A distribution SDK whose version cannot be read is reported without a version
    Given an Ubuntu machine with a ROCm Core package whose version cannot be read
    When the user inspects that machine in full detail
    Then the inspection reports the distribution's SDK without a version
    And the inspection does not claim nothing is installed

  @id:examine-version-reports-a-distribution-sdk-whose-version-is-unreadable @requires-os:linux @requires-no-gpu
  Scenario: examine-100 - The version command reports a distribution SDK whose version cannot be read
    Given an Ubuntu machine with a ROCm Core package whose version cannot be read
    When the user asks that machine for its versions
    Then the version output names the distribution's SDK and says its version is unknown

  # `rocm <request>` answers a plain question about ROCm from the same detection.
  # With the CLI's own runtime ready and active, it says which one is in use rather
  # than leaving the distribution's SDK to be mistaken for it.
  @id:examine-plain-answer-separates-the-managed-runtime-from-a-distribution-sdk @requires-os:linux @requires-no-gpu
  Scenario: examine-101 - A plain question about ROCm separates the managed runtime from the distribution's SDK
    Given an Ubuntu machine with the ROCm Core SDK installed from its distribution packages
    And a ready managed ROCm runtime is active
    When the user asks in plain words what ROCm is installed
    Then the answer says the managed runtime is in use and not the distribution's SDK

  # ROCMAI-775. The report used to end on a static paragraph (on WSL) or on the
  # pointer to the full report, whatever state the machine was in. It now ends on
  # the command to run next, chosen from the same facts as the support sentence
  # above it, so a machine whose GPU is out of reach is sent to `rocm diagnose`
  # and not to an SDK install that could not work yet. A GPU with no `rocm`
  # command to name (no Vulkan driver) gets no closing line.
  #
  # The out-of-reach case has two shapes, each with a scenario: no GPU target at
  # all, and a target the Windows host reported while the distro's own GPU path
  # is not ready. Only the second reaches the clause that lets a driver that is
  # not ready outrank a detected target.
  @id:examine-report-ends-on-the-install-for-a-ready-machine @requires-os:linux
  Scenario: examine-102 - A machine that is ready but has no SDK is told to install one
    Given a machine with a supported AMD GPU and a working driver
    When the user checks the machine and then asks for the full report
    Then the report ends by telling the user to run "rocm install sdk"
    And the full report ends by telling the user to run "rocm install sdk"

  @id:examine-report-ends-on-diagnose-when-the-gpu-is-out-of-reach @requires-os:linux
  Scenario: examine-103 - A machine whose GPU is out of reach is told to diagnose it first
    Given a WSL machine whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user checks the machine
    Then the driver line says "WSL GPU setup incomplete: ROCm GPU library (librocdxg) missing or not usable"
    And the report ends by telling the user to run "rocm diagnose"

  @id:examine-report-ends-on-the-vulkan-engine-for-an-unsupported-gpu @requires-os:linux
  Scenario: examine-104 - A GPU that only Vulkan can use is pointed at the Vulkan engine
    Given a machine whose GPU has no official support but has a working Vulkan driver
    When the user checks the machine
    Then the report ends by telling the user to run "rocm serve <model> --engine lemonade"

  @id:examine-report-ends-on-diagnose-for-a-host-gpu-the-distro-cannot-reach @requires-os:linux
  Scenario: examine-105 - A GPU the Windows host reports but the distro cannot reach is sent to diagnose, not to an install
    Given a WSL machine whose Windows host has an AMD GPU but whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user checks the machine
    Then the report says an AMD GPU was detected
    And the report does not send the user to install an SDK or serve a model
    And the report ends by telling the user to run "rocm diagnose"

  # A negative control, not proof of the feature: no report printed a
  # `Next step:` line before it existed, so this passes with the feature reverted
  # too, and fails if that state starts printing a command. The state-by-state
  # decision, including this one, is held by
  # `the_next_step_command_follows_the_state_of_the_host` in `rocm-core`.
  @id:examine-report-names-no-next-step-without-a-rocm-command @requires-os:linux
  Scenario: examine-106 - A GPU with no Vulkan driver and no ROCm support gets no closing command
    Given a machine whose GPU has no official support and no Vulkan driver
    When the user checks the machine
    Then the report names no next step

  # The cross-check of examine-60 on a host where it matters and no GPU runner
  # may be at hand to show it: a GPU target and a covering package family, with
  # the WSL driver path not ready. The support line then sends the user to
  # `rocm diagnose` and neither claims full support nor offers an install, which
  # is what the real WSL runner reported once the closing line landed. It
  # examines the planted machine ("that machine"; "the system" is the runner,
  # whose environment the planted one does not reach) and asserts that a GPU was
  # detected first: without that the cross-check would pass through its no-GPU
  # branch and never reach the WSL one.
  @id:examine-support-level-yields-to-a-wsl-path-that-is-not-ready @requires-os:linux
  Scenario: examine-107 - The support level sends a WSL host with a GPU path that is not ready to diagnose it
    Given a WSL machine whose Windows host has an AMD GPU but whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user inspects that machine in full detail
    Then the report says an AMD GPU was detected
    And the support level agrees with the GPU the inspection detected
    And the support level leaves a command that fits this host

  # The `Driver:` line says in plain words how far the distro's GPU setup goes,
  # for each of the three WSL statuses. The one for a ROCDXG library that is
  # missing or not usable is pinned by the scenario that sends such a machine to
  # `rocm diagnose`; these two pin the other two, for a machine whose setup is
  # complete and for one with no GPU device or library at all.
  @id:examine-driver-line-says-the-wsl-setup-is-complete @requires-os:linux
  Scenario: examine-108 - A WSL machine whose GPU setup is complete says so in plain words
    Given a WSL machine whose ROCDXG library is on LD_LIBRARY_PATH but not in the linker cache
    When the user checks the machine
    Then the driver line says "WSL GPU setup complete"

  @id:examine-driver-line-says-the-wsl-gpu-device-or-library-is-missing @requires-os:linux
  Scenario: examine-109 - A WSL machine with no GPU device or library says so in plain words
    Given a WSL machine with no GPU device or library
    When the user checks the machine
    Then the driver line says "WSL GPU setup incomplete: GPU device or library missing"
    And the report ends by telling the user to run "rocm diagnose"

  # The other three states the closing line can name a command in, each a
  # planted machine on the mock lane (no GPU needed): a ready machine whose
  # managed SDK is for its own GPU is sent to serve, one whose managed SDK is for
  # another GPU is sent to install the right one with `--family` (a bare
  # `rocm install sdk` would resolve to the installed family again), and a GPU
  # this version does not recognize is sent to serve too.
  @id:examine-report-ends-on-serve-when-the-sdk-is-installed @requires-os:linux
  Scenario: examine-110 - A machine with the SDK for its GPU installed is told to serve a model
    Given a machine with a supported AMD GPU, a working driver and the ROCm SDK for that GPU installed
    When the user checks the machine and then asks for the full report
    Then the report ends by telling the user to run "rocm serve <model>"
    And the full report ends by telling the user to run "rocm serve <model>"

  @id:examine-report-ends-on-install-with-family-for-another-gpus-sdk @requires-os:linux
  Scenario: examine-111 - A machine with an SDK for a different GPU is told which family to install
    Given a machine with a supported AMD GPU, a working driver and a ROCm SDK installed for a different GPU
    When the user checks the machine
    Then the report ends by telling the user to run "rocm install sdk --family gfx1100"

  @id:examine-report-ends-on-serve-for-a-gpu-this-version-does-not-recognize @requires-os:linux
  Scenario: examine-112 - A GPU this version does not recognize is told to serve a model
    Given a machine with an AMD GPU this version does not recognize and a working driver
    When the user checks the machine
    Then the report ends by telling the user to run "rocm serve <model>"

  # `rocm examine --check` and the `readiness` object of `--json` are one answer
  # to "can a model be served here", read from the same decision as the closing
  # `Next step:` line. The exit code is opt-in: the plain forms keep exiting 0
  # for a machine that is not ready (examine-117, examine-118), because callers
  # such as `rocm remote doctor` examine machines that are not ready on purpose.
  @id:examine-check-fails-for-a-machine-without-a-gpu @requires-os:linux
  Scenario: examine-113 - A script learns that a machine without a GPU is not ready
    Given a machine with no AMD GPU
    When a script checks whether the machine is ready
    Then the check reports the machine as not ready, distinctly from an error
    And the report ends by telling the user to run "rocm diagnose"

  @id:examine-check-fails-for-a-gpu-without-a-rocm-runtime @requires-os:linux
  Scenario: examine-114 - A machine with a working GPU but no ROCm runtime is not ready
    Given a machine with a supported AMD GPU and a working driver
    When a script checks whether the machine is ready and reads the machine-readable report
    Then the check reports the machine as not ready, distinctly from an error
    And the machine-readable report says the machine is not ready
    And the machine-readable report gives the reason "runtime-missing"
    And the machine-readable report names "rocm install sdk" as the next step

  @id:examine-check-passes-for-a-ready-machine @requires-os:linux
  Scenario: examine-115 - A machine with a GPU, its driver and a ROCm runtime for that GPU is ready
    Given a machine with a supported AMD GPU, a working driver and a ROCm runtime installed for that GPU
    When a script checks whether the machine is ready and reads the machine-readable report
    Then the check succeeds
    And the machine-readable report says the machine is ready
    And the machine-readable report names "rocm serve <model>" as the next step

  @id:examine-check-fails-when-wsl-cannot-reach-the-host-gpu @requires-os:linux
  Scenario: examine-116 - On WSL, a GPU the Windows host sees but the distro cannot reach is not ready
    Given a WSL machine whose Windows host has an AMD GPU but whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When a script checks whether the machine is ready and reads the machine-readable report
    Then the check reports the machine as not ready, distinctly from an error
    And the machine-readable report gives the reason "gpu-not-visible"
    And the machine-readable report names "rocm diagnose" as the next step

  @id:examine-without-check-still-succeeds-when-not-ready @requires-os:linux
  Scenario: examine-117 - Without the check, a machine that is not ready is still reported without failing
    Given a machine with no AMD GPU
    When the user checks the machine
    Then the short report is printed with a successful exit
    And the report ends by telling the user to run "rocm diagnose"

  @id:examine-json-without-check-still-succeeds-when-not-ready @requires-os:linux
  Scenario: examine-118 - The machine-readable report of a machine that is not ready is printed without failing
    Given a machine with no AMD GPU
    When the user inspects that machine in machine-readable form
    Then the machine-readable report is printed with a successful exit
    And the machine-readable report says the machine is not ready

  @id:examine-check-passes-for-a-gpu-that-only-vulkan-can-use @requires-os:linux
  Scenario: examine-119 - A GPU with no ROCm build but a working Vulkan driver is ready for the Vulkan engine
    Given a machine whose GPU has no official support but has a working Vulkan driver
    When a script checks whether the machine is ready and reads the machine-readable report
    Then the check succeeds
    And the machine-readable report says the machine is ready
    And the machine-readable report names "rocm serve <model> --engine lemonade" as the next step

  # Only the machine-readable report probes a framework, so `--framework` used
  # to be accepted on the short and full reports and do nothing. Naming one now
  # needs `--json`, as asking for both reports needs one of them left out
  # (`examine-82`). Leaving the flag off keeps working in every other scenario
  # here, and `--framework skip --json` in the ones that inspect a machine for
  # scripting.
  @id:examine-refuses-a-framework-choice-without-the-machine-readable-report
  Scenario: examine-120 - Naming a framework without asking for the machine-readable report is refused
    When the user names a framework without asking for the machine-readable report
    Then the command is refused and asking for the machine-readable report as well gives it
    And naming a framework together with the full report is refused too

  # `lspci` is the one probe that lists a machine's GPUs, and a hung one used to
  # be recorded as "returned non-zero", an exit it never made. The stand-in
  # never answers, so the run lasts the probe's own limit (a few seconds), the
  # inspection must finish well inside the stand-in's 120 s sleep, and it must
  # name the timeout. A slow `lspci` that exits 0 is
  # `examine-48`'s, and a hung `rocminfo` on WSL is `examine-122`'s; the native
  # Linux `rocminfo` and the framework probes have unit tests and no scenario yet.
  @id:examine-lspci-that-never-answers-is-reported-as-timed-out @requires-os:linux
  Scenario: examine-121 - A PCI listing tool that never answers is reported as having timed out
    Given a machine whose lspci never answers
    When the user inspects that machine in machine-readable form and the time it takes is measured
    Then the inspection succeeds without waiting for lspci to answer
    And the inspection reports that lspci timed out and not that it returned non-zero

  # On WSL the examination runs `rocminfo` itself to learn whether the runtime
  # sees a GPU. A run that hit its limit used to read as "no GPU seen", which the
  # WSL diagnosis then blames on the Windows host driver, so the stand-in never
  # answers and the report must leave the question open and say why. The planted
  # WSL machine is the one `examine-35` uses, and the run lasts the probe's own
  # limit, which is the same few seconds as `examine-121`'s.
  @id:examine-wsl-rocminfo-that-never-answers-leaves-gpu-visibility-open @requires-os:linux
  Scenario: examine-122 - On WSL a rocminfo that never answers leaves the question of GPU visibility open
    Given a WSL machine whose rocminfo never answers
    When the user inspects that machine in machine-readable form and the time it takes is measured
    Then the inspection succeeds without waiting for rocminfo to answer
    And the inspection reports that rocminfo timed out and does not say that no GPU is visible

  # A distribution's own ROCm Core package is read by asking `rpm`, and a hung
  # `rpm` used to read as "no such package", so the machine was reported as having
  # no SDK when it may have one. The stand-in hangs only when asked about
  # `rocm-core` (it exits 1 at once, printing nothing, for the runtime package the
  # examination also asks about). The probe's limit is 8 seconds and the examination and the
  # summary each ask, so the scenario takes about 16 seconds; no harness hook
  # shortens that limit, which is why `examine-121` and `examine-122` also run to
  # it. The planted GPU is what lets the failure grade the verdict `degraded`
  # rather than `no-amd-gpu`.
  @id:examine-rpm-that-never-answers-about-rocm-core-is-reported-as-timed-out @requires-os:linux
  Scenario: examine-123 - A package manager that never answers about the ROCm Core package is reported as having timed out
    Given a Linux machine with an AMD GPU whose rpm never answers when asked about the ROCm Core package
    When the user inspects that machine in machine-readable form, waiting out the package query's limit, and the time it takes is measured
    Then the inspection succeeds without waiting for rpm to answer
    And the inspection reports that the package query timed out and could not check the distribution's ROCm Core package
    And the inspection's verdict is degraded

  # The same machine with an `rpm` that answers at once that it has no such
  # package: the machine has no distribution SDK, which is an answer and not a
  # failure, so the report says nothing about the query.
  @id:examine-rpm-without-the-rocm-core-package-is-not-a-failure @requires-os:linux
  Scenario: examine-124 - A package manager that has no ROCm Core package is not reported as a failure
    Given a Linux machine with an AMD GPU whose rpm says the ROCm Core package is not installed
    When the user inspects that machine in machine-readable form
    Then the inspection reports no distribution package and says nothing about the package query

  # The groups the user belongs to are read by asking `id`, and a hung `id` used to
  # read as "the user is in neither the render nor the video group", which the
  # diagnosis took as evidence for adding them to it. The stand-in hangs only when
  # asked for the group list. The probe's limit is 3 seconds, so the scenario takes
  # a few seconds more than that.
  @id:examine-group-listing-that-never-answers-is-not-reported-as-missing-the-render-group @requires-os:linux
  Scenario: examine-125 - A group lookup that never answers is not reported as the user being outside the render group
    Given a Linux machine with an AMD GPU whose group listing command never answers
    When the user inspects that machine in machine-readable form, without holding up the other scenarios, and the time it takes is measured
    Then the inspection succeeds without waiting for the group listing to answer
    And the inspection says the group lookup timed out and does not say the user is outside the render or video group

  # The runtime package is looked up by asking the package manager, and a hung one
  # used to read as "no package installed through the package manager", so the
  # install method could be reported as none, or as an installer's, when it may be a
  # package. The probe's limit is 8 seconds. The planted GPU is what lets the
  # failure grade the verdict `degraded`.
  @id:examine-package-manager-that-never-answers-about-the-runtime-package-is-reported-as-timed-out @requires-os:linux
  Scenario: examine-126 - A package manager that never answers about the ROCm runtime package is reported as having timed out
    Given a Linux machine with an AMD GPU whose dpkg never answers when asked about the ROCm runtime package
    When the user inspects that machine in machine-readable form, without holding up the other scenarios, and the time it takes is measured
    Then the inspection succeeds without waiting for dpkg to answer
    And the inspection reports that the package query timed out and could not check whether the ROCm runtime package is installed
    And the inspection's verdict is degraded

  # The kernel build line of the machine is read by asking `uname -v`, and a hung
  # one used to leave whatever part of the line had arrived as the machine's
  # version. The stand-in prints half a line and hangs only when asked for the
  # version, so the machine's release, which is read separately, is still read. The
  # probe's limit is 5 seconds.
  @id:examine-kernel-build-line-that-never-arrives-is-not-reported-in-part @requires-os:linux
  Scenario: examine-127 - A kernel build line that never finishes arriving is not reported in part
    Given a Linux machine whose uname prints half the kernel build line and never finishes when asked for it
    When the user inspects that machine in machine-readable form, without holding up the other scenarios, and the time it takes is measured
    Then the inspection succeeds without waiting for uname to finish
    And the inspection reports no kernel build line and says it was not read
