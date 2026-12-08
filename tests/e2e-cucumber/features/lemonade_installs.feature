Feature: Lemonade installs on disk

  # Lemonade manages its own runtime, and where it installs depends on whether a
  # ROCm runtime is active: into the data folder when none is, into that
  # runtime's own folder when one is. So `rocm engines install lemonade` before
  # `rocm install sdk`, then `rocm serve` after it, leaves two full copies of
  # roughly 25 GiB each with its own ROCm runtime, and the second one used to arrive silently from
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
  # libraries on a host whose libraries are new; lemonade-installs-10, -11 and
  # -12 need it for the nearly full drive again, which stops them before
  # anything is downloaded, and lemonade-installs-13 needs it to report a
  # nearly full drive for a reinstall.
  #
  # Room for Lemonade but not for its multi-gigabyte ROCm backend only warns, and
  # has no scenario because one would have to start the download:
  # `only_space_below_the_smallest_install_refuses_and_less_than_the_rocm_backend_warns`
  # in engines/lemonade/src/footprint.rs covers it. A copy inside another
  # registered runtime is never marked reclaimable, since it is reused when that
  # runtime becomes active: `a_copy_inside_another_registered_runtime_is_not_offered_for_deletion`
  # in apps/rocm/src/storage.rs. A name filter skips the OS gates, so run them
  # alone with the host's own set: on Linux
  # `cargo xtask e2e -- -n "lemonade-installs-(0[1-9]|1[013]) "`, on Windows
  # `cargo xtask e2e -- -n "lemonade-installs-(0[1-6]|12) "`.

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

  # Lemonade downloads a ROCm runtime of its own, several gigabytes, unless it is
  # given a ROCm root it accepts, and the install is where the user is told
  # which of the two happens (issue #1139). On Linux the managed SDK's
  # wheel layout is not a root Lemonade accepts: it looks for an unversioned
  # `libamdhip64.so` and the SDK has `libamdhip64.so.7`. So ROCm CLI stages a
  # small root of its own, and says the SDK is offered when it hands Lemonade a
  # root Lemonade accepts: one it staged here, or on Windows the SDK's own
  # root, which is accepted as it is and has no root staged. The message and the
  # staged root are asserted together. That
  # Lemonade then takes the root and skips its download is Lemonade's own
  # decision, so it cannot be seen without a real backend download: it is
  # checked by hand (docs/manual-testing.md, section 3's Lemonade install
  # checks) and by the unit tests in engines/lemonade/src/sdk_root.rs, which
  # mirror Lemonade's probe. Linux only: the staged root exists only there;
  # lemonade-installs-12 covers the Windows side, where nothing is staged.
  @id:lemonade-installs-offers-the-active-sdk @requires-os:linux
  Scenario: lemonade-installs-10 - A Lemonade install says the active ROCm SDK is offered to it and stages the root Lemonade accepts
    Given a ROCm SDK is active that has the Linux wheel layout and a version file
    And the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user installs the Lemonade engine
    Then the user is told the active ROCm SDK is offered to Lemonade as its ROCm runtime
    And the root staged for that SDK links to the SDK's HIP library and carries its version
    And the Lemonade install is refused before anything is downloaded

  # A root with no version file is accepted by Lemonade for any ROCm version, so
  # ROCm CLI does not stage one for an SDK whose version it cannot read. The
  # install then says nothing about offering the SDK, because it is not
  # offered: Lemonade downloads its own runtime, as it did before.
  @id:lemonade-installs-does-not-claim-an-sdk-it-cannot-offer @requires-os:linux
  Scenario: lemonade-installs-11 - A Lemonade install does not say the active ROCm SDK is offered when its version cannot be read
    Given a ROCm SDK is active that has the Linux wheel layout and no version file
    And the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user installs the Lemonade engine
    Then the user is not told an ROCm SDK is offered to Lemonade and no root is staged
    And the Lemonade install is refused before anything is downloaded

  # On Windows the SDK's own root is one Lemonade accepts (`bin\amdhip64_7.dll`),
  # so the install says the SDK is offered and stages nothing. The hook that
  # stops the install before a download is the one lemonade-installs-01 already
  # runs on Windows, so this scenario carries no more of the Windows lane than
  # that one does. That Lemonade then takes the root is its own decision, as in
  # lemonade-installs-10.
  @id:lemonade-installs-offers-the-windows-sdk-as-it-is @requires-os:windows
  Scenario: lemonade-installs-12 - A Lemonade install on Windows says the active ROCm SDK is offered to it and stages nothing
    Given a ROCm SDK is active that has the Windows wheel layout and a version file
    And the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user installs the Lemonade engine
    Then the user is told the active ROCm SDK is offered to Lemonade as its ROCm runtime
    And no root is staged for that SDK
    And the Lemonade install is refused before anything is downloaded

  # A reinstall extracts the new Lemonade beside the installed one and swaps it
  # in only once that works, so the old copy's space is not free for the
  # extraction. On a drive with less room than any install needs, the reinstall
  # is refused, and the installed copy, which the refusal must not touch, stays.
  # That a reinstall whose extraction fails keeps the installed copy is covered
  # by the unit tests in engines/lemonade/src/install.rs: the archive's digest is
  # pinned, so a scenario cannot hand the install a corrupt one.
  # The pinned version is read from a refusal on an old host, as in
  # lemonade-installs-09, so this is Linux only; the host-library check is then
  # turned off so the reinstall reaches the space check.
  @id:lemonade-installs-reinstall-refused-without-space-keeps-installed-copy @requires-os:linux
  Scenario: lemonade-installs-13 - A Lemonade reinstall the drive cannot hold is refused and leaves the installed copy as it is
    Given this host's glibc is older than the pinned Lemonade server needs and it has no OpenSSL 3
    And the pinned Lemonade is already installed in the data folder
    And the installed Lemonade is larger than the free space an install needs
    And the user has turned off the Lemonade host-library check
    And the drive for a new Lemonade install cannot hold even Lemonade itself
    When the user reinstalls the Lemonade engine
    Then the Lemonade reinstall is refused and the installed copy is left as it is
