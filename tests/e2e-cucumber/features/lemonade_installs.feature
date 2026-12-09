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
  # anything is downloaded, lemonade-installs-13 needs it to report a nearly
  # full drive for a reinstall, and lemonade-installs-14 to -20, about the
  # backend install (what it shows, how it ends and the key its request carries),
  # need it to send the install to a stand-in server (see the comment above them).
  #
  # Room for Lemonade but not for its multi-gigabyte ROCm backend only warns, and
  # has no scenario because one would have to start the download:
  # `only_space_below_the_smallest_install_refuses_and_less_than_the_rocm_backend_warns`
  # in engines/lemonade/src/footprint.rs covers it. A copy inside another
  # registered runtime is never marked reclaimable, since it is reused when that
  # runtime becomes active: `a_copy_inside_another_registered_runtime_is_not_offered_for_deletion`
  # in apps/rocm/src/storage.rs. A name filter skips the OS gates, so run them
  # alone with the host's own set: on Linux
  # `cargo xtask e2e -- -n "lemonade-installs-(0[1-9]|1[013-9]|20) "`, on Windows
  # `cargo xtask e2e -- -n "lemonade-installs-(0[1-6]|12|1[4-9]|20) "`.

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

  # What the user sees while `rocm serve` installs Lemonade's llama.cpp backend
  # (ROCMAI-788). The install used to run `lemonade backends install` and print
  # whatever it printed, and that command draws nothing for a file whose size
  # Lemonade does not know, so a 3.3 GB backend sat silent for half an hour.
  # ROCm CLI now asks the Lemonade server to install the backend and reports the
  # progress itself.
  #
  # A stand-in Lemonade server answers the install request with a scripted
  # stream, so these download nothing, need no GPU and run on the blocking mock
  # lane. They need the `rocm/e2e-test-hooks` build `cargo xtask e2e` makes: it
  # sends the install request to the stand-in, shortens the ten seconds of
  # silence a user is allowed to one second, and shortens how long a silent
  # Lemonade is waited on from fifteen minutes to two seconds. That the real
  # limit is no more than ten seconds is held by a unit test in
  # crates/rocm-core/src/step_progress.rs. The scripted install ends once the
  # backend is installed instead of going on to fetch an engine onto the test
  # host, so serving itself stops there, as in serve-18.
  #
  # What they reach is `install_backend_with_retry` (the install client with its one
  # retry, in engines/lemonade/src/llamacpp_backend.rs), called by the scripted step
  # the hook adds, and not the serve-time caller
  # `ensure_best_llamacpp_backend_with_parent`, which router_serve.rs calls inside the
  # detached engine process and which needs a real runtime. That caller reaches the
  # same function; where its output goes (the service log) is what
  # docs/manual-testing.md checks by hand.
  #
  # The engine package's own download and extraction have no scenario: the URL and
  # digest are pinned, so the lane cannot hand the install a stand-in. The unit tests
  # `the_engine_download_reports_how_much_has_arrived` and
  # `an_extraction_is_reported_from_its_start_to_the_engine_being_in_place` in
  # engines/lemonade/src/install.rs cover them.
  @id:lemonade-installs-backend-download-shows-progress @requires-no-gpu
  Scenario: lemonade-installs-14 - A Lemonade backend download shows which file is arriving and how much of it has arrived
    Given Lemonade's backend install downloads two files and does not know the size of the second
    When the user serves a model and Lemonade installs its backend
    Then the user sees the first file, which of the two it is, and how much of it has arrived with its percentage
    And the user sees the second file and how much of it has arrived, with no percentage
    And the backend install completes

  @id:lemonade-installs-quiet-backend-install-keeps-talking @requires-no-gpu
  Scenario: lemonade-installs-15 - A backend install that goes quiet still tells the user it is working
    Given Lemonade's backend install goes quiet for several seconds after its first progress
    When the user serves a model and Lemonade installs its backend
    Then the user is told again and again that the backend install is still running, and for how long
    And no such notice comes after the install has finished

  @id:lemonade-installs-failed-backend-install-says-why-and-starts-over @requires-no-gpu
  Scenario: lemonade-installs-16 - A failed backend install says why, and its retry counts from the start
    Given Lemonade's backend install fails once with a reason and then succeeds
    When the user serves a model and Lemonade installs its backend
    Then the user is told the reason Lemonade gave for the failure
    And Lemonade was asked to install the backend twice
    And the second attempt's progress starts from its own beginning
    And the backend install completes

  # A stalled stream may leave `lemond` still running the install, which a second
  # request could run beside (`NotRetried` in engines/lemonade/src/backend_install.rs).
  @id:lemonade-installs-stalled-backend-install-is-given-up-on @requires-no-gpu
  Scenario: lemonade-installs-17 - A Lemonade that stops answering does not hold serving forever
    Given Lemonade's backend install stops sending anything after it starts
    When the user serves a model and Lemonade installs its backend
    Then serving stops with an error saying Lemonade sent nothing and does not ask it to install again

  # Lemonade says `complete` when the last runtime step is done and then checks
  # the install, which can still fail, so only the end of its stream finishes it
  # (`follow_install_stream` in engines/lemonade/src/backend_install.rs).
  @id:lemonade-installs-failure-after-complete-still-fails @requires-no-gpu
  Scenario: lemonade-installs-18 - A failure Lemonade reports after saying the install completed still fails it
    Given Lemonade's backend install says it completed and then reports a failure
    When the user serves a model and Lemonade installs its backend
    Then serving stops with the reason Lemonade gave and does not ask it to install again
    And the backend install does not complete

  # A `lemond` started from an environment that holds `LEMONADE_API_KEY` requires
  # it, and the backend install request is the one `rocm` sends it, so the request
  # carries that key (`install_api_key` in engines/lemonade/src/backend_install.rs).
  # The stand-in enforces no key and records the header the request carried.
  @id:lemonade-installs-environment-key-is-presented @requires-no-gpu
  Scenario: lemonade-installs-19 - A Lemonade API key in the environment is presented by the backend install
    Given Lemonade's backend install succeeds
    And the user's environment holds a Lemonade API key
    When the user serves a model and Lemonade installs its backend
    Then Lemonade was asked to install the backend with that key
    And the backend install completes

  # A key the install request cannot carry (a header takes visible ASCII, space and
  # tab) is refused once, before a request is sent, and never printed
  # (`install_api_key` in engines/lemonade/src/backend_install.rs).
  @id:lemonade-installs-unsendable-environment-key-is-refused @requires-no-gpu
  Scenario: lemonade-installs-20 - A Lemonade API key the install cannot send is refused without being shown or retried
    Given Lemonade's backend install succeeds
    And the user's environment holds a Lemonade API key with a character an HTTP header cannot carry
    When the user serves a model and Lemonade installs its backend
    Then serving stops saying the Lemonade API key cannot be sent
    And Lemonade was not asked to install the backend
