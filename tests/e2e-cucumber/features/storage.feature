Feature: Storage cleanup

  # `rocm storage remove-downloads` deletes files ROCm CLI can fetch again. Its
  # `--help` promises that, without --yes and outside a terminal, it prints what
  # it would remove and refuses rather than asking or assuming an answer. The
  # piped runs of the harness have no terminal, so storage-01 is that case.
  #
  # `remove-old-installs` reaches the same gate through the same function; the
  # refusal is checked here for `remove-downloads` only, and the shared gate has
  # its own unit test (`removal_requires_yes_when_there_is_no_terminal_to_prompt`).
  # What the two commands ask at a terminal is not shared, so each has its own
  # scenarios below (storage-04 to -07): the question names what that command
  # removes, and the files are checked after the answer, because a question that
  # named the wrong action, or an answer that did not decide, would pass any test
  # of the gate alone. For `remove-old-installs` that takes three runtimes ROCm
  # CLI installed itself, planted as plain manifests: the default keeps the two
  # most recent of a kind (`DEFAULT_KEEP` and `retention_group` in `storage.rs`),
  # so the oldest is the one a yes removes.
  # A no ends with the status for a declined confirmation, which the two
  # default-answer scenarios (storage-05 and storage-07) check beside the files.
  #
  # Linux only, like `uninstall.feature`: the refusal itself is not
  # platform-specific, but nothing here has been run on Windows, so the claim is
  # not made there. The questions are answered on a pseudo-terminal.

  @id:storage-remove-downloads-refused-without-yes-outside-terminal @requires-os:linux
  Scenario: storage-01 - Removing downloaded files without confirming outside a terminal is refused and removes nothing
    Given ROCm CLI has a downloaded file on disk
    When the user removes the downloaded files without confirming
    Then the removal is refused and the user is told to confirm explicitly
    And the downloaded file is still there

  # The assistant reads the same report through its `rocm_command` tool (here
  # without a model, through the hidden `rocm mcp-call`). Both classifiers call
  # `storage report` read-only, but the chat's in-process executor had no arm for
  # it and refused it as unsupported.
  @id:storage-assistant-reads-the-disk-report
  Scenario: storage-02 - The assistant can read what ROCm CLI keeps on disk
    When the assistant asks what ROCm CLI is keeping on disk
    Then the report says which of its folders can be downloaded again

  # `rocm storage report` also measures two caches it shares with other tools,
  # uv's and Hugging Face's, and walks the real ones under the user's home unless
  # told otherwise. They can hold gigabytes, and the harness runs a step on the
  # one thread every concurrent scenario is polled on, so a report that walked
  # them held every dashboard scenario beside it past its quit timeout. The
  # report scenarios therefore give it caches of their own, and this plants a
  # file in each and pins that the report measures those and no others.
  @id:storage-report-measures-the-scenarios-own-shared-caches
  Scenario: storage-03 - The disk report measures the scenario's own copies of the caches shared with other tools
    Given the caches shared with other tools hold a file each
    When the user asks what ROCm CLI is keeping on disk
    Then the report measures the scenario's own copies of the caches shared with other tools

  @id:storage-remove-downloads-asks-first-and-a-yes-removes-them @requires-os:linux
  Scenario: storage-04 - At a terminal, removing downloaded files asks first and a yes removes them and nothing else
    Given ROCm CLI has a downloaded file on disk
    And ROCm CLI also has a file in its cache folder that is not a download
    When the user removes the downloaded files at a terminal and answers yes
    Then the CLI asks whether to proceed with removing the downloaded files
    And the downloaded file is gone
    And the file that is not a download is still there

  @id:storage-remove-downloads-default-answer-removes-nothing @requires-os:linux
  Scenario: storage-05 - At a terminal, accepting the default answer when asked about removing downloaded files removes nothing
    Given ROCm CLI has a downloaded file on disk
    And ROCm CLI also has a file in its cache folder that is not a download
    When the user removes the downloaded files at a terminal and accepts the default answer
    Then the CLI asks whether to proceed with removing the downloaded files
    And the CLI says nothing was removed
    And the command ends with the status for a declined confirmation, not the one for success
    And the downloaded file is still there
    And the file that is not a download is still there

  @id:storage-remove-old-installs-asks-first-and-a-yes-removes-the-oldest @requires-os:linux
  Scenario: storage-06 - At a terminal, removing old installs asks first and a yes removes the oldest and keeps the two newest
    Given three ROCm runtimes of one kind that ROCm CLI installed itself, at different times
    When the user removes the old installs at a terminal and answers yes
    Then the CLI asks whether to proceed with removing the old installs
    And the oldest runtime is gone and the two newest are kept

  @id:storage-remove-old-installs-default-answer-removes-nothing @requires-os:linux
  Scenario: storage-07 - At a terminal, accepting the default answer when asked about removing old installs removes nothing
    Given three ROCm runtimes of one kind that ROCm CLI installed itself, at different times
    When the user removes the old installs at a terminal and accepts the default answer
    Then the CLI asks whether to proceed with removing the old installs
    And the CLI says nothing was removed
    And the command ends with the status for a declined confirmation, not the one for success
    And all three runtimes are still installed

  # ROCm CLI keeps its own uv cache under its data folder, so a uv cache at uv's
  # default location is the user's own, shared with every other uv project, and
  # the CLI says nothing about it and never suggests removing it. A notice about
  # it used to print on the first run after ROCm CLI's own cache folder appeared,
  # which is what this sets up. The run gets a home of its own, and the settings
  # that move the cache are cleared: `E2E_SHARED_UV_CACHE_DIR` makes the harness
  # set `UV_CACHE_DIR`, which would have silenced the notice and hidden it.
  @id:storage-says-nothing-about-the-users-own-uv-cache @requires-os:linux
  Scenario: storage-08 - A uv cache the user keeps for other projects is not mentioned once ROCm CLI has its own
    Given the user already has a uv cache of their own at uv's default location
    And ROCm CLI has already created its own uv cache folder
    When the user runs a ROCm CLI command with no setting that moves the uv cache
    Then the CLI says nothing about the user's own uv cache
