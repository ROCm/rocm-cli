Feature: Lemonade installs on disk

  # Lemonade manages its own runtime, and where it installs depends on whether a
  # ROCm runtime is active: into the data folder when none is, into that
  # runtime's own folder when one is. So `rocm engines install lemonade` before
  # `rocm install sdk`, then `rocm serve` after it, leaves two full copies of
  # roughly 25 GiB each, and the second one used to arrive silently from
  # `rocm serve` (ROCMAI-825). These scenarios cover what the user is now told
  # about that: what an install needs before it starts, both copies in the disk
  # report, and the install record when a runtime holding a copy is removed.
  #
  # A new feature file rather than appended scenarios: these are about one
  # behaviour area, Lemonade's footprint on disk, which spans `engines install`,
  # `storage report` and `runtimes uninstall`.
  #
  # None downloads anything or needs a GPU, so all run on the mock lane every PR.
  # lemonade-installs-01 and -02 need the `rocm/e2e-test-hooks` build
  # `cargo xtask e2e` makes, to report a nearly full drive without filling a
  # real one; lemonade-installs-07, -08 and -09 need it to report old host
  # libraries on a host whose libraries are new.

  @id:lemonade-installs-refused-without-space
  Scenario: lemonade-installs-01 - A Lemonade install the drive cannot hold is refused before downloading
    Given the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user installs the Lemonade engine
    Then the Lemonade install is refused before anything is downloaded
    And the user is told what the Lemonade install needs and where it would go

  # `rocm serve` reaches the same install on its own, which is how the second
  # copy used to appear without a word. The free-space override also stands in
  # for the GPU the no-GPU lane does not have, as serve-18's failure hook does.
  @id:lemonade-installs-serve-refused-without-space
  Scenario: lemonade-installs-02 - Serving with Lemonade on a drive that cannot hold it is refused before downloading
    Given the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user serves a model with Lemonade
    Then the Lemonade install is refused before anything is downloaded
    And the user is told what the Lemonade install needs and where it would go

  @id:lemonade-installs-storage-lists-both-copies
  Scenario: lemonade-installs-03 - The disk report lists both Lemonade copies and flags the unused one
    Given Lemonade was installed in the data folder and again inside a ROCm install
    When the user asks what ROCm CLI is keeping on disk
    Then the report lists both Lemonade installs with their sizes
    And the report flags the data folder's Lemonade install as unused

  @id:lemonade-installs-runtime-uninstall-clears-record
  Scenario: lemonade-installs-04 - Removing the ROCm install that held Lemonade clears its install record
    Given Lemonade was installed in the data folder and again inside a ROCm install
    When the user uninstalls the ROCm install holding Lemonade
    Then the CLI says Lemonade's install was removed with that ROCm install
    And Lemonade is no longer recorded as installed

  @id:lemonade-installs-dangling-record-keeps-the-survivor
  Scenario: lemonade-installs-05 - A record naming a folder with no install does not make the surviving copy reclaimable
    Given the ROCm install that held Lemonade is gone and only the data folder's copy is left
    When the user asks what ROCm CLI is keeping on disk
    Then the report does not call the surviving Lemonade copy unused or reclaimable

  @id:lemonade-installs-read-only-runtime-keeps-its-copy
  Scenario: lemonade-installs-06 - Uninstalling a read-only ROCm install leaves its Lemonade copy, and the report says so
    Given a read-only ROCm install holds a Lemonade copy
    When the user asks what ROCm CLI is keeping on disk
    Then the report does not say that copy is removed with its ROCm install
    When the user uninstalls the ROCm install holding Lemonade
    Then that Lemonade copy is still on disk

  # The pinned Linux Lemonade server links against a minimum glibc and OpenSSL.
  # On an older host it used to exit with a loader error that reached the user
  # only as "Lemonade server did not become ready"; the install now refuses
  # first and names, for each library, what it needs and what the host has. The
  # host reported is Ubuntu 20.04-like: glibc 2.31, and OpenSSL 1.1 only, so no
  # libssl.so.3. Linux only: Windows has no such floor.
  #
  # The same refusal also guards starting the Lemonade server itself. No
  # scenario reaches that one: `rocm serve` runs this install check first, a
  # Linux serve with a packaged llama-server never starts the Lemonade server,
  # and the mock lane has no GPU for serve to resolve. The unit tests in
  # engines/lemonade/src/process.rs cover it.
  @id:lemonade-installs-refused-on-too-old-host-libraries @requires-os:linux
  Scenario: lemonade-installs-07 - A Lemonade install on a host with too old a glibc and no OpenSSL 3 is refused before downloading
    Given this host's glibc is older than the pinned Lemonade server needs and it has no OpenSSL 3
    When the user installs the Lemonade engine
    Then the Lemonade install is refused for the host's libraries before anything is downloaded

  # A host can provide OpenSSL 3 or glibc outside the loader cache the check
  # reads (LD_LIBRARY_PATH, a Nix or Guix profile, a user prefix), and the
  # refusal names an opt-out for it. The opt-out must actually get the install
  # past the check: here it goes on until the drive, reported nearly full, stops
  # it before any download, which proves the host-library check let it through
  # without fetching anything.
  @id:lemonade-installs-host-library-check-opt-out @requires-os:linux
  Scenario: lemonade-installs-08 - Turning the host-library check off lets a Lemonade install go ahead with a warning
    Given this host's glibc is older than the pinned Lemonade server needs and it has no OpenSSL 3
    And the user has turned off the Lemonade host-library check
    And the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user installs the Lemonade engine
    Then the user is warned that the host's libraries are too old and the install went ahead
    And the Lemonade install is refused before anything is downloaded

  # A re-run of the install where the pinned Lemonade is already in place has
  # nothing to download, so "Nothing was downloaded." would describe a branch the
  # install was never on. The refusal says the installed copy was left as it is
  # instead, and it was.
  @id:lemonade-installs-refused-on-too-old-host-libraries-when-installed @requires-os:linux
  Scenario: lemonade-installs-09 - Re-running a Lemonade install on a host too old for it leaves the installed copy as it is
    Given this host's glibc is older than the pinned Lemonade server needs and it has no OpenSSL 3
    And the pinned Lemonade is already installed in the data folder
    When the user installs the Lemonade engine
    Then the Lemonade install is refused for the host's libraries and the installed copy is left as it is

  # A ROCm install whose folder ROCm CLI cannot show it created (outside its
  # data folder, with no `.rocm-cli-root` file, as an SDK `--prefix` from an
  # older release leaves it) cannot be uninstalled: the uninstall is refused,
  # so its folder, and the Lemonade copy inside it, stay. The report says so,
  # and names the file that would let the uninstall go ahead, instead of
  # calling the install external. The planted install is otherwise one ROCm
  # CLI owns, with its record copied into its folder as an install leaves it,
  # so where the folder is and the missing file are what keep it.
  @id:lemonade-installs-unmarked-runtime-keeps-its-copy
  Scenario: lemonade-installs-10 - A ROCm install ROCm CLI cannot show it created keeps its Lemonade copy, since uninstalling it is refused, and the report says why
    Given a ROCm install outside ROCm CLI's data folder, in a folder not marked as ROCm CLI's, holds a Lemonade copy
    When the user asks what ROCm CLI is keeping on disk
    Then the report says uninstalling that ROCm install is refused, so its Lemonade copy stays, and names the file that would let it be removed
    When the user tries to uninstall the ROCm install holding Lemonade
    Then the uninstall of that ROCm install is refused
    And that Lemonade copy is still on disk

  # The other half of lemonade-installs-10: the advice in that report is true.
  # Creating the file it names before uninstalling lets the uninstall go ahead
  # and remove the folder, and the Lemonade copy inside it, as it does for a
  # folder ROCm CLI installed in its own data folder.
  @id:lemonade-installs-marked-runtime-loses-its-copy
  Scenario: lemonade-installs-11 - Following the report's advice lets uninstalling that ROCm install remove its Lemonade copy too
    Given a ROCm install outside ROCm CLI's data folder, in a folder not marked as ROCm CLI's, holds a Lemonade copy
    When the user asks what ROCm CLI is keeping on disk
    And the user creates the file the report names for that ROCm install
    And the user uninstalls the ROCm install holding Lemonade
    Then the CLI says Lemonade's install was removed with that ROCm install
