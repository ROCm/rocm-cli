Feature: Disk space on a wheel SDK install

  # `rocm install sdk` (the default wheel format) hands the download to `uv`,
  # and a full disk used to surface as a bare "uv exited with status 2" partway
  # through, with no word about space before it started (ROCMAI-686). These
  # scenarios cover what the user is now told: a warning before the install when
  # a drive it writes to has less free space than a fixed floor, and a full-disk
  # error naming the folder on that drive when `uv` runs out of space anyway.
  # Each scenario keeps `uv`'s cache on the runtime's mount, so the runtime's
  # folder is the one target; which of two targets on different drives is named
  # is unit-tested in apps/rocm/src/therock/process.rs.
  #
  # The wheel sizes are not known before `uv` resolves them, so the floor
  # (`WHEEL_INSTALL_FLOOR_BYTES` in crates/rocm-core/src/disk_space.rs) is a low,
  # unmeasured lower bound: the install only warns below it and never refuses,
  # which is why the warning scenario also checks that the install went on to run
  # `uv pip install`.
  #
  # None downloads anything or needs a GPU, so all run on the mock lane every PR.
  # Python and `uv` are stand-ins (`fake-python`, `fake-uv`) that carry the
  # install as far as `uv pip install` and fail it there as each scenario asks,
  # so no runtime is ever installed. The free space comes from the
  # `rocm/e2e-test-hooks` override `cargo xtask e2e` builds in, not a full drive.
  # Linux only, because the stand-in Python does not answer the script-file
  # probes the install runs on Windows; Windows' full-disk code (os error 112) is
  # unit-tested in crates/rocm-core/src/disk_space.rs and
  # apps/rocm/src/therock/process.rs.

  Background:
    Given a canonical release pip index fixture
    And a host whose Python and uv can carry a wheel SDK install up to the package download

  @id:sdk-install-disk-space-warns-below-the-floor @requires-os:linux
  Scenario: sdk-install-disk-space-01 - A wheel SDK install on a drive below the floor warns and still goes on
    Given the drive for the SDK install has less free space than the wheel install's floor
    And the package download fails for a reason other than disk space
    When the user installs a wheel SDK for arch gfx1200
    Then the user is warned that the drive may be too small, naming the runtime's folder and both sizes
    And the install still goes on to download the packages

  # The other polarity of -01, so the warning cannot become unconditional, and
  # the other half of -03: a `uv` failure that is not a full disk keeps its
  # exit-status error rather than being reported as one.
  @id:sdk-install-disk-space-quiet-with-room @requires-os:linux
  Scenario: sdk-install-disk-space-02 - A wheel SDK install with room to spare says nothing about space
    Given the drive for the SDK install has plenty of free space
    And the package download fails for a reason other than disk space
    When the user installs a wheel SDK for arch gfx1200
    Then the user is not warned about free space
    And the install fails with uv's exit status and not as a full disk

  @id:sdk-install-disk-space-full-disk-is-named @requires-os:linux
  Scenario: sdk-install-disk-space-03 - A wheel SDK install that fills the disk says so and names the runtime's folder
    Given the drive for the SDK install has plenty of free space
    And the disk fills up while the packages are installed
    When the user installs a wheel SDK for arch gfx1200
    Then the install fails saying the disk ran out of space in the runtime's folder
    And uv's own messages are shown
    And no SDK runtime is registered
