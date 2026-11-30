Feature: Storage cleanup

  # `rocm storage remove-downloads` deletes files ROCm CLI can fetch again. Its
  # `--help` promises that, without --yes and outside a terminal, it prints what
  # it would remove and refuses rather than asking or assuming an answer. The
  # harness runs the binary with no terminal, so storage-01 is that case.
  #
  # `remove-old-installs` reaches the same gate through the same function; the
  # gate is not given a second scenario for it, since the shared gate has its
  # own unit test (`removal_requires_yes_when_there_is_no_terminal_to_prompt`).
  # storage-02 covers which old installs `remove-old-installs` deletes.
  #
  # Linux only, like `uninstall.feature`: neither behaviour is
  # platform-specific, but nothing here has been run on Windows, so the claim is
  # not made there.

  @id:storage-remove-downloads-refused-without-yes-outside-terminal @requires-os:linux
  Scenario: storage-01 - Removing downloaded files without confirming outside a terminal is refused and removes nothing
    Given ROCm CLI has a downloaded file on disk
    When the user removes the downloaded files without confirming
    Then the removal is refused and the user is told to confirm explicitly
    And the downloaded file is still there

  # `remove-old-installs` deletes an old install's folder only when it is one
  # of the runtime folders ROCm CLI installs in its own data folder, or holds
  # the `.rocm-cli-root` file ROCm CLI writes into a folder it creates. An old
  # install elsewhere without that file (an SDK `--prefix` from a release that
  # wrote none) is left alone, registry entry included, since `rocm runtimes
  # uninstall` would refuse it, and the line saying so names the file that
  # would change that; the second half follows that advice.
  # The three planted installs are ones ROCm CLI owns, each with its record
  # copied into its own folder as an install leaves it, so the folder's location
  # and the marker are the only things that differ. Mock lane: no SDK or GPU.
  @id:storage-remove-old-installs-keeps-unmarked-folder-elsewhere @requires-os:linux
  Scenario: storage-02 - Removing old installs leaves an old install in a folder ROCm CLI cannot show it created
    Given three installs of one ROCm runtime, the oldest in a folder outside ROCm CLI's data folder that is not marked as ROCm CLI's
    When the user removes old installs, keeping only the newest, and confirms
    Then the old install in ROCm CLI's data folder is removed
    And the oldest install is left in place and still registered, and the user is told why and which file would let it be removed
    And the newest install is kept
    When the user creates the file that line names and removes old installs again, confirming
    Then the oldest install is removed as well

  # Some folders are never deleted, whatever marks them: the top of the
  # filesystem, a system location, and the user's home folder or one containing
  # it. That is judged on where a folder really is, links resolved, as well as
  # on how its record spells it, so an old install whose record names a link
  # to the home folder (a hand-edited or damaged record can) is left alone even
  # though its home folder holds a `.rocm-cli-root` file. The scenario runs the
  # command with a home folder of its own, so nothing here touches the runner's.
  # Linux only, like storage-02: the link is a symlink. Mock lane.
  @id:storage-remove-old-installs-never-removes-a-linked-home @requires-os:linux
  Scenario: storage-03 - Removing old installs never removes an old install whose folder is really the user's home folder
    Given three installs of one ROCm runtime, the oldest recorded at a link that leads to the user's home folder
    When the user removes old installs, keeping only the newest, and confirms
    Then the old install in ROCm CLI's data folder is removed
    And the oldest install is left alone and still registered, and the user is told it cannot be removed safely because its folder is their home folder
    And the user's home folder keeps all its files
    And the newest install is kept
