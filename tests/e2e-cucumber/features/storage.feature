Feature: Storage cleanup

  # `rocm storage remove-downloads` deletes files ROCm CLI can fetch again. Its
  # `--help` promises that, without --yes and outside a terminal, it prints what
  # it would remove and refuses rather than asking or assuming an answer. The
  # harness runs the binary with no terminal, so storage-01 is that case;
  # storage-02 is the one that runs on a terminal and answers the prompt.
  #
  # `remove-old-installs` reaches the same gate through the same function; it is
  # not given its own scenario because planting an old runtime install is a
  # much larger fixture than planting a download; the shared gate has its own
  # unit test (`removal_requires_yes_when_there_is_no_terminal_to_prompt`).
  #
  # Linux only, like `uninstall.feature`: the refusal itself is not
  # platform-specific, but nothing here has been run on Windows, so the claim is
  # not made there.

  @id:storage-remove-downloads-refused-without-yes-outside-terminal @requires-os:linux
  Scenario: storage-01 - Removing downloaded files without confirming outside a terminal is refused and removes nothing
    Given ROCm CLI has a downloaded file on disk
    When the user removes the downloaded files without confirming
    Then the removal is refused and the user is told to confirm explicitly
    And the downloaded file is still there

  # The prompt behind `remove-downloads` is the one `rocm uninstall` and
  # `runtimes uninstall` ask, and a no ends the same way for all of them. The
  # decline is shared with `remove-old-installs` through `confirm_removal` in
  # `apps/rocm/src/storage.rs`, which that command's own removal reaches too; it
  # has no scenario of its own for the reason given above.
  @id:storage-remove-downloads-declined-at-a-terminal @requires-os:linux
  Scenario: storage-02 - Declining the removal of downloaded files tells the caller nothing was removed
    Given ROCm CLI has a downloaded file on disk
    When the user is asked to confirm removing the downloaded files on a real terminal and types no
    Then the user is told nothing was removed
    And the command ends with the status for a declined confirmation, not the one for success
    And the downloaded file is still there

  # The assistant reads the same report through its `rocm_command` tool (here
  # without a model, through the hidden `rocm mcp-call`). Both classifiers call
  # `storage report` read-only, but the chat's in-process executor had no arm for
  # it and refused it as unsupported.
  @id:storage-assistant-reads-the-disk-report
  Scenario: storage-03 - The assistant can read what ROCm CLI keeps on disk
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
  Scenario: storage-04 - The disk report measures the scenario's own copies of the caches shared with other tools
    Given the caches shared with other tools hold a file each
    When the user asks what ROCm CLI is keeping on disk
    Then the report measures the scenario's own copies of the caches shared with other tools
