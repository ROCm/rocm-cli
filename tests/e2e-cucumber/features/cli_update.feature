Feature: Notice of a newer rocm-cli release

  # After a command finishes in a terminal, `rocm` says once a day when a newer
  # rocm-cli release is published, and `rocm update` reports the same on its
  # `cli:` line. The check is notify-only: rocm-cli is updated by re-running its
  # installer. These scenarios drive the real binary against a loopback stand-in
  # for the GitHub "latest release" API that counts the requests it answers, so
  # a scenario can show whether the CLI looked a release up at all, not only
  # whether it printed something.
  #
  # Hook dependency: the e2e binary is not a tagged release (on a release-tag
  # run the harness makes it count as none for every other scenario), so it
  # would never check. The `rocm/e2e-test-hooks` build `cargo xtask e2e` makes reads
  # ROCM_CLI_RELEASE_CHECK_VERSION_OVERRIDE (the release the binary counts as)
  # and ROCM_CLI_RELEASE_CHECK_URL_OVERRIDE (where the latest release is
  # looked up); production builds read neither.
  #
  # The release is "installed" the way the installer leaves it: a copy of the
  # binary under test in the scenario's own `~/.local/bin` with the installer's
  # manifest beside it, which is what makes the notice name the installer.
  # Each scenario keeps the check's record in a cache folder of its own, so
  # lanes that share one cache across scenarios cannot leak a record from one
  # scenario into another.
  #
  # No GPU and no network: mock lane ("E2E tests"), every PR. The scenarios that
  # need a terminal run under a pseudo-terminal and carry `@requires-os:linux`,
  # as the dash ones do; the rest have no OS tag. Those that need the lookup to
  # finish inside the CLI's two-second bound are `@serial`, so the mock lane's
  # 64 concurrent scenarios cannot starve that lookup into a dropped notice.

  @id:cli-update-notice-names-newer-release-and-remedy @requires-os:linux @serial
  Scenario: cli-update-01 - A user on an older release is told about the newer one and how to update
    Given a rocm-cli release older than the latest published release
    When the user runs a command in a terminal
    Then the user is told which newer release is available and which release they have
    And the user is told to re-run the installer to update

  @id:cli-update-no-notice-on-latest @requires-os:linux @serial
  Scenario: cli-update-02 - A user on the latest release sees no notice
    Given a rocm-cli release that matches the latest published release
    When the user runs a command in a terminal
    Then the latest release was looked up
    And no update notice is shown

  # `rocm completions` prints a script a shell sources, so it is one of the
  # commands that never check.
  @id:cli-update-completions-not-checked @requires-os:linux
  Scenario: cli-update-03 - Generating shell completions does not look for a newer release
    Given a rocm-cli release older than the latest published release
    When the user generates shell completions in a terminal
    Then no newer release is looked up
    And no update notice is shown

  @id:cli-update-disabled @requires-os:linux
  Scenario: cli-update-04 - A user who turned off startup update checks is neither checked nor notified
    Given a rocm-cli release older than the latest published release
    And the user has turned off startup update checks
    When the user runs a command in a terminal
    Then no newer release is looked up
    And no update notice is shown

  @id:cli-update-recent-check-reused @requires-os:linux @serial
  Scenario: cli-update-05 - A recent check is reused rather than repeated
    Given a rocm-cli release older than the latest published release
    And the user was told about the newer release a moment ago
    When the user runs another command in a terminal
    Then no newer release is looked up again
    And the notice is not repeated

  @id:cli-update-not-checked-without-terminal
  Scenario: cli-update-06 - A command whose output a script captures does not look for a newer release
    Given a rocm-cli release older than the latest published release
    When a script runs a command and captures its output
    Then no newer release is looked up
    And the output carries no update notice

  @id:cli-update-unreachable-source-is-silent @requires-os:linux @serial
  Scenario: cli-update-07 - An unreachable release source does not disturb the command
    Given a rocm-cli release whose release source cannot be reached
    When the user runs a command in a terminal
    Then the command succeeds with its usual output
    And no update notice or error about the check is shown

  # `rocmd`'s update watcher reads any `status=update_available` in this
  # report as a ROCm runtime update, so the CLI line must not say it.
  @id:cli-update-report-names-newer-release @serial
  Scenario: cli-update-08 - The update report says a newer rocm-cli release exists
    Given a rocm-cli release older than the latest published release
    When the user checks for updates
    Then the report names the latest rocm-cli release and says this one is older
    And the report does not claim a runtime update is available
