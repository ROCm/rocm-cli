Feature: Release install lifecycle

  # The full release lifecycle — packaging, signature-verified install, tamper
  # rejection, reinstall, PATH handling, and uninstall — expressed as black-box
  # scenarios that drive `xtask package`, the real root installer
  # (install.sh / install.ps1), and the installed binaries. These replace the
  # former scripts/acceptance-install-upgrade-tui-uninstall.{sh,ps1}.
  #
  # Every scenario is tagged @lifecycle and is SKIPPED by default so the fast
  # `cargo xtask e2e` suite stays fast. Run the current host's set explicitly:
  #   E2E_INCLUDE_LIFECYCLE=1 E2E_ONLY_LIFECYCLE=1 cargo xtask e2e
  # They are also expensive and OS-mutating, so heavy CI runs them per platform.
  #
  # Scenarios are independent: each packages its own bundle, generates its own
  # signing key, and installs into its own directory rooted in the scenario's
  # temp dir, so ordering never affects the outcome. No scenario holds the
  # production private key; lifecycle-03, -17 and -36 use the pinned production
  # public key only to show it rejects a locally signed archive. Cargo's release build cache
  # is shared naturally. The exception is the Windows user PATH, one registry
  # value for the whole machine: the scenarios that change it are @serial, so
  # none captures it while another has it changed.
  #
  # CONSTRAINT: no @lifecycle scenario may depend on a scripted failure seam
  # (anything gated behind the `rocm/e2e-test-hooks` feature). ci.yml's Windows
  # lane runs these against binaries built WITHOUT that feature, deliberately,
  # so it installs what a release installs. A scenario that reached a seam would
  # fail on Windows only — the hook-carrying Linux lane would stay green — which
  # is a confusing way to learn about it. Keep such scenarios in the always-on
  # suite instead, where the hooks are compiled in.

  # ── Packaging + signature-verified install (Linux) ────────────────────

  @id:lifecycle-linux-install-signed-keypath @lifecycle @requires-os:linux
  Scenario: lifecycle-01 - Linux - a bundle signed with a key file installs, verifies, and sets up the shell profile
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file updating the shell profile
    Then the installer reports the signature verified
    And the installer reports the shell profile updated
    And the installed rocm and rocmd binaries are present
    And the install manifest is present
    And the seeded config does not pin a serving engine
    And the shell profile lists the install directory

  @id:lifecycle-linux-install-signed-pem @lifecycle @requires-os:linux
  Scenario: lifecycle-02 - Linux - a bundle signed with an inline PEM installs and verifies
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key PEM
    And the signed bundle is installed with the public key PEM
    Then the installer reports the signature verified
    And the installed rocm binary is present
    And the install manifest is present

  # ── Trust rejection: untrusted key, bad checksum, bad/missing signature ─

  @id:lifecycle-linux-reject-untrusted-key @lifecycle @requires-os:linux
  Scenario: lifecycle-03 - Linux - an install with no public key falls back to the pinned trust root and rejects an untrusted signer
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with no public key supplied
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-linux-reject-bad-checksum @lifecycle @requires-os:linux
  Scenario: lifecycle-04 - Linux - a tampered checksum is rejected before activation
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle checksum sidecar is corrupted
    And the signed bundle is installed with the public key file
    Then the install fails reporting checksum verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-linux-reject-bad-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-05 - Linux - a tampered signature is rejected before activation
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is corrupted
    And the signed bundle is installed with the public key file
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-linux-reject-missing-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-06 - Linux - a missing signature is rejected when a signature is required
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is removed
    And the signed bundle is installed with the public key file
    Then the install fails reporting the required signature is missing
    And no binaries are activated in the target directory

  # ── Reinstall: stale-manifest purge, config preservation, PATH idempotency ─

  @id:lifecycle-linux-reinstall-purges-stale @lifecycle @requires-os:linux
  Scenario: lifecycle-07 - Linux - reinstalling purges a stale prior entry and preserves config
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the shell profile updated
    When a stale engine entry is recorded in the prior install
    And the user changes the default engine to vllm in the installed config
    And the signed bundle is reinstalled with the shell profile updated
    Then the installer reports removing the previous install
    And the stale engine entry is gone
    And the install manifest is present
    And the preserved config still selects the vllm default engine
    And the shell profile has exactly one rocm-cli PATH marker

  # ── Installed-binary PTY, shell-profile / XDG, and uninstall ────────────

  @id:lifecycle-linux-installed-binary-pty @lifecycle @requires-os:linux
  Scenario: lifecycle-08 - Linux - the installed binary opens and exits interactive chat through a pseudo-terminal
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the public key file
    When the default engine is set to vllm in the installed config
    And the installed rocm opens interactive chat through a pseudo-terminal
    Then the installed interactive chat surface is displayed
    When the user quits the installed interactive chat
    Then the installed interactive chat exits successfully
    And the installed config still selects the vllm default engine

  @id:lifecycle-linux-uninstall-full-purge @lifecycle @requires-os:linux
  Scenario: lifecycle-09 - Linux - uninstall removes binaries, manifest, XDG state, and the installer's PATH change
    Given a freshly built release tree
    And a generated signing keypair
    And the shell profile already holds the user's own settings
    And a signed bundle installed with the shell profile updated
    And the installed binary has isolated XDG directories with state
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the install manifest is gone
    And the isolated XDG config, data, and cache state is gone
    And the shell profile is back to the user's own settings
    And the record of the installer's PATH change is gone

  # ── Windows user-PATH restoration, loopback HTTP install, isolated smoke ─

  @id:lifecycle-windows-install-signed @lifecycle @requires-os:windows
  Scenario: lifecycle-10 - Windows - a signed zip installs and verifies with native crypto
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    Then the installer reports the signature verified
    And the installed rocm and rocmd binaries are present
    And the install manifest is present

  @id:lifecycle-windows-key-rotation-fallback @lifecycle @requires-os:windows
  Scenario: lifecycle-11 - Windows - a malformed current trust root falls through to the valid next key
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And an installer fixture has a malformed current key and the generated public key next
    And the signed bundle is installed through the pinned-key fixture
    Then the installer reports the signature verified
    And the installer says the bundle archive was checked against the pinned release key
    And the installed rocm binary is present

  @id:lifecycle-windows-all-pinned-keys-malformed @lifecycle @requires-os:windows
  Scenario: lifecycle-12 - Windows - all malformed pinned trust roots fail deterministically
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And an installer fixture has malformed current and next keys
    And the signed bundle is installed through the pinned-key fixture
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-updates-user-path @lifecycle @requires-os:windows @serial
  Scenario: lifecycle-13 - Windows - a default install updates the user PATH and restores it afterwards
    Given a freshly built release tree
    And a generated signing keypair
    And the user PATH is captured for restoration
    When the release is packaged and signed with the private key file
    And the signed bundle is installed updating the user PATH
    Then the installer reports the user PATH updated
    And the installer reports the installer process PATH updated
    And the install directory is on the user PATH

  @id:lifecycle-windows-verifies-without-openssl @lifecycle @requires-os:windows
  Scenario: lifecycle-14 - Windows - the installer verifies with native crypto when openssl is absent from PATH
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file and openssl removed from PATH
    Then the installer reports the signature verified
    And the installed rocm binary is present
    And the install manifest is present

  @id:lifecycle-windows-rejects-bad-signature-without-openssl @lifecycle @requires-os:windows
  Scenario: lifecycle-15 - Windows - a bad signature is rejected with native crypto when openssl is absent from PATH
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is corrupted
    And the signed bundle is installed with the public key file and openssl removed from PATH
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-reinstall-purges-stale @lifecycle @requires-os:windows
  Scenario: lifecycle-16 - Windows - reinstalling purges a stale prior entry
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the public key file
    When a stale engine entry is recorded in the prior install
    And the signed bundle is reinstalled with the public key file
    Then the installer reports removing the previous install
    And the stale engine entry is gone
    And the install manifest is present

  @id:lifecycle-windows-reject-untrusted-key @lifecycle @requires-os:windows
  Scenario: lifecycle-17 - Windows - an install with no public key rejects an untrusted signer
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with no public key supplied
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-reject-bad-checksum @lifecycle @requires-os:windows
  Scenario: lifecycle-18 - Windows - a tampered checksum is rejected before activation
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle checksum sidecar is corrupted
    And the signed bundle is installed with the public key file
    Then the install fails reporting checksum verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-reject-bad-signature @lifecycle @requires-os:windows
  Scenario: lifecycle-19 - Windows - a tampered signature is rejected before activation
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is corrupted
    And the signed bundle is installed with the public key file
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-reject-missing-signature @lifecycle @requires-os:windows
  Scenario: lifecycle-20 - Windows - a missing signature is rejected when a signature is required
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is removed
    And the signed bundle is installed with the public key file
    Then the install fails reporting the required signature is missing
    And no binaries are activated in the target directory

  @id:lifecycle-windows-http-install @lifecycle @requires-os:windows
  Scenario: lifecycle-21 - Windows - a signed bundle installs over a loopback HTTP download
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed over a loopback HTTP server with the public key file
    Then the installer reports the signature verified
    And the installed rocm binary is present
    And the install manifest is present

  @id:lifecycle-windows-installed-binary-smoke @lifecycle @requires-os:windows
  Scenario: lifecycle-22 - Windows - the installed binary honors isolated directories and removes itself on uninstall
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the public key file
    And the installed binary has isolated directories with state
    When the installed rocm version runs
    Then the installed command exits successfully
    When the installed rocm engines list runs
    Then the installed command exits successfully
    When the installed rocmd status runs
    Then the installed command exits successfully
    When the installed rocm examine runs with the isolated environment
    Then examine reads only the isolated config, data, and cache directories
    When the user uninstalls from the installed binary keeping config data and cache
    Then the installed rocm binary that ran uninstall is gone
    And the non-running installed rocmd binary is gone
    And the install manifest is gone

  # ── Uninstall: the installer's PATH change ──────────────────────────────

  @id:lifecycle-linux-uninstall-keeps-shared-path @lifecycle @requires-os:linux
  Scenario: lifecycle-23 - Linux - uninstall keeps the shell PATH change while another program shares the install directory
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the shell profile updated
    And the installed binary has isolated XDG directories with state
    And another program is installed in the install directory
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the other program is still in the install directory
    And the shell profile still adds the install directory to PATH
    And uninstall reports keeping the PATH change for the other program
    And the record of the installer's PATH change is still in the install directory

  @id:lifecycle-windows-uninstall-restores-user-path @lifecycle @requires-os:windows @serial
  Scenario: lifecycle-24 - Windows - uninstall takes the install directory back off the user PATH and keeps the rest of it
    Given a freshly built release tree
    And a generated signing keypair
    And the user PATH is captured for restoration
    And a signed bundle installed updating the user PATH
    And the user PATH also holds an entry that uses an environment variable
    And the installed binary has isolated directories with state
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the install directory is not on the user PATH
    And the user PATH still holds that entry and is still stored expandable
    And the record of the installer's PATH change is gone

  @id:lifecycle-linux-uninstall-keep-binaries-keeps-path @lifecycle @requires-os:linux
  Scenario: lifecycle-25 - Linux - uninstall that keeps the binaries keeps the shell PATH change and the fish completions
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And fish is set up with its own settings
    And a signed bundle installed with the shell profile updated
    And the installed binary has isolated XDG directories with state
    When the user uninstalls from the installed binary keeping the binaries
    Then the installed command exits successfully
    And uninstall reports keeping the PATH change with the binaries
    And the installed rocm and rocmd binaries are present
    And the shell profile still adds the install directory to PATH
    And the fish completions are still in place
    And the record of the installer's PATH change is still in the install directory

  @id:lifecycle-linux-uninstall-path-failure-keeps-binaries @lifecycle @requires-os:linux
  Scenario: lifecycle-26 - Linux - uninstall that cannot undo the PATH change removes nothing, so it can be retried
    Given a freshly built release tree
    And a generated signing keypair
    And the shell profile already holds the user's own settings
    And a signed bundle installed with the shell profile updated
    And the installed binary has isolated XDG directories with state
    And the shell profile cannot be rewritten
    When the user uninstalls from the installed binary
    Then uninstall fails saying the PATH change could not be undone
    And the isolated XDG config, data, and cache state is still present
    And the installed rocm and rocmd binaries are present
    And the shell profile still adds the install directory to PATH
    And the record of the installer's PATH change is still in the install directory
    When the shell profile can be rewritten again
    And the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the shell profile is back to the user's own settings
    And the record of the installer's PATH change is gone

  @id:lifecycle-linux-uninstall-follows-the-installer-record @lifecycle @requires-os:linux
  Scenario: lifecycle-27 - Linux - uninstall undoes the PATH change in a profile it finds only through the installer's record
    Given a freshly built release tree
    And a generated signing keypair
    And the install directory is reached through a link
    And the installer writes its PATH lines to a shell profile the user chose
    And the shell profile already holds the user's own settings
    And a signed bundle installed with the shell profile updated
    And the installed binary has isolated XDG directories with state
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the shell profile is back to the user's own settings
    And the record of the installer's PATH change is gone

  # ── Installer output: banner, hint, markers, color gating ───────────────
  # The harness captures the installer through pipes, so these prove the piped
  # (no-color) contract. The colored TTY branch is not driven here: the PTY
  # driver exposes the emulated screen, which has already resolved escape
  # sequences, so it cannot assert on raw ANSI bytes.

  @id:lifecycle-linux-install-output-banner-and-hint @lifecycle @requires-os:linux
  Scenario: lifecycle-28 - Linux - a piped install prints the get-started block without the art, and a hint that names the installed binary, with no ANSI escapes
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    Then the installer prints the get-started block
    And the installer output has no banner art
    And the installer next-step hint names the installed rocm binary
    And the installer output has no ANSI escapes

  # Regression guard only: piped output already disables color before NO_COLOR
  # is consulted, so this does not exercise the NO_COLOR check itself.
  @id:lifecycle-linux-install-output-no-color-env @lifecycle @requires-os:linux
  Scenario: lifecycle-29 - Linux - NO_COLOR keeps the installer output free of ANSI escapes
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file and NO_COLOR set
    Then the installer prints the get-started block
    And the installer output has no banner art
    And the installer output has no ANSI escapes

  @id:lifecycle-linux-install-failure-marker @lifecycle @requires-os:linux
  Scenario: lifecycle-30 - Linux - an installer failure is marked with the !! prefix and carries no ANSI escapes when piped
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the bundle checksum sidecar is corrupted
    And the signed bundle is installed with the public key file
    Then the install fails reporting checksum verification failed
    And the installer failure line is marked with the !! prefix
    And the installer output has no ANSI escapes

  @id:lifecycle-windows-install-output-banner @lifecycle @requires-os:windows
  Scenario: lifecycle-31 - Windows - a piped install prints the get-started block with a hint that names the installed binary, and no ANSI escapes
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    Then the installer prints the get-started block
    And the installer output has no banner art
    And the installer next-step hint names the installed rocm binary
    And the installer output has no ANSI escapes

  @id:lifecycle-linux-fish-configured-from-bash @lifecycle @requires-os:linux
  Scenario: lifecycle-32 - Linux - a bash login shell on a machine with fish also gets fish's PATH and completions, and uninstall undoes both
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And the shell profile already holds the user's own settings
    And fish is set up with its own settings
    And a signed bundle installed with the shell profile updated
    Then the fish config adds the install directory to PATH once
    And the fish completions for the installed rocm are in place
    When the signed bundle is reinstalled with the shell profile updated
    Then the fish config adds the install directory to PATH once
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the shell profile is back to the user's own settings
    And the fish config is back to the user's own settings
    And the fish completions for the uninstalled rocm are gone
    And the record of the installer's PATH change is gone

  @id:lifecycle-linux-fish-completions-not-ours-kept @lifecycle @requires-os:linux
  Scenario: lifecycle-33 - Linux - uninstall leaves fish completions the installer did not write, and says so
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And fish is set up with its own settings
    And a signed bundle installed with the shell profile updated
    And the user has replaced the fish completions with their own
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the fish config is back to the user's own settings
    And uninstall leaves the user's own fish completions in place and says why

  # Makes the completions folder read-only, so it needs a runner that is not root.
  @id:lifecycle-linux-fish-completions-removal-failure-warns @lifecycle @requires-os:linux
  Scenario: lifecycle-34 - Linux - fish completions that cannot be removed are a warning, and the rest of the uninstall still happens
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And fish is set up with its own settings
    And a signed bundle installed with the shell profile updated
    And the fish completions folder cannot be written to
    When the user uninstalls from the installed binary
    Then uninstall warns that the fish completions could not be removed and still finishes
    And the installed rocm and rocmd binaries are gone
    And the fish config is back to the user's own settings
    And the record of the installer's PATH change is gone

  @id:lifecycle-linux-fish-existing-completions-left-alone @lifecycle @requires-os:linux
  Scenario: lifecycle-35 - Linux - the installer leaves a rocm.fish it did not write, says so, and uninstall leaves it too
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And fish is set up with its own settings
    And the user already has their own fish completions
    And a signed bundle installed with the shell profile updated
    Then the installer leaves the user's own fish completions and says why
    And the fish config adds the install directory to PATH once
    When the user uninstalls from the installed binary
    Then the installed rocm and rocmd binaries are gone
    And the user's own fish completions are untouched

  # ── Default trust: the pinned release key with no signature requested ──
  #
  # Both are Linux only. On Windows this default path (no key supplied, no
  # signature asked for) has no scenario: lifecycle-17 covers a no-key install
  # only with the requirement set.
  #
  # Every other install here asks for a signature (ROCM_CLI_REQUIRE_SIGNATURE=1),
  # so lifecycle-03 and -06 stay green under a regression that only bites when
  # nobody asked. These two run as a user does, without asking:
  #
  # - lifecycle-36 installs a specific version with the variable set to 0, so
  #   only the pinned-key fallback is left to force the check (the release
  #   channel's own signature requirement does not apply). It catches an
  #   installer that verifies only when ROCM_CLI_REQUIRE_SIGNATURE is set, and
  #   one that verifies only when a signature is required, not merely when a
  #   key resolves.
  # - lifecycle-37 is a release install with the variable unset and no .sig. It
  #   catches an installer that verifies only when ROCM_CLI_REQUIRE_SIGNATURE is
  #   set, and one that tolerates a missing .sig unless that variable is set,
  #   which lifecycle-36 (the .sig is there) and lifecycle-06 (the variable is
  #   set) both miss. It does not catch an installer that verifies only when a
  #   signature is required: the release channel's signature floor requires one,
  #   which masks that regression here.
  #
  # Neither can detect removal of the release channel's signature floor: while a
  # release key is pinned, a resolved key already forces the check. Nor does
  # lifecycle-36 check that the harness passes its channel through: if the step
  # silently ran a release install instead, the floor would force the same
  # rejection, and the second regression above would go unnoticed.

  @id:lifecycle-linux-default-rejects-untrusted-signer @lifecycle @requires-os:linux
  Scenario: lifecycle-36 - Linux - installing a specific version with the signature requirement turned off still checks the pinned release key and rejects an untrusted signer
    Given a freshly built release tree
    And a generated signing keypair
    And the user has turned the installer's signature requirement off
    When the release is packaged and signed with the private key file
    And a specific version of the signed bundle is installed with no public key supplied
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-linux-default-rejects-missing-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-37 - Linux - a release install that asks for nothing still rejects a bundle with no signature
    Given a freshly built release tree
    And a generated signing keypair
    And the user has not asked the installer to require a signature
    When the release is packaged and signed with the private key file
    And the bundle signature sidecar is removed
    And the signed bundle is installed with no public key supplied
    Then the install fails reporting the required signature is missing
    And no binaries are activated in the target directory

  # ── Pull request channel: pr-<number> installs the bundle CI built ──────
  # CI packages a bundle for each pull request unsigned, so the channel trusts
  # its checksum alone and says so. `fake-gh` stands in for the signed-in GitHub
  # CLI the real channel needs: it reports three CI runs for the pull request,
  # the newest with an expired build, and serves the bundle packaged here.
  #
  # `tests/install-sh/pr_channel.sh` covers more of `install.sh`'s channel than
  # these do. `install.ps1` has no hermetic script of its own, so the cases of
  # `pr_channel.sh` that no `lifecycle-windows-*` scenario reaches have no
  # Windows test; among them an empty head commit, a run whose artifact list
  # cannot be read, and a fork repository (`ROCM_CLI_GITHUB_REPO`, which
  # `install_pr_channel_with` in lifecycle_steps.rs removes from the installer's
  # environment on every OS). Its `ROCM_CLI_ARCHIVE` and
  # `ROCM_CLI_DOWNLOAD_ONLY` cases have no Windows counterpart: `install.ps1`
  # reads neither variable.

  @id:lifecycle-linux-pr-channel-installs-ci-build @lifecycle @requires-os:linux
  Scenario: lifecycle-38 - Linux - the pr channel installs the newest unexpired CI build of a pull request on its checksum alone
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed
    Then the installer names pull request 1048 and the CI run it installed from
    And the installer says the build is unsigned and verifies no signature
    And only the newest unexpired run was downloaded
    And the installed rocm and rocmd binaries are present
    And the install manifest is present
    When the installed rocm version runs
    Then the installed command exits successfully

  @id:lifecycle-windows-pr-channel-installs-ci-build @lifecycle @requires-os:windows
  Scenario: lifecycle-39 - Windows - the pr channel installs the newest unexpired CI build of a pull request on its checksum alone
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed
    Then the installer names pull request 1048 and the CI run it installed from
    And the installer says the build is unsigned and verifies no signature
    And only the newest unexpired run was downloaded
    And the installed rocm and rocmd binaries are present
    And the install manifest is present
    When the installed rocm version runs
    Then the installed command exits successfully

  # CI does not sign a pull request bundle, so asking for a signature anyway is
  # refused rather than skipped, whether it is asked for as a requirement or by
  # supplying a key to verify with. Nothing is installed either way.

  @id:lifecycle-linux-pr-channel-refuses-required-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-40 - Linux - the pr channel refuses to skip a required signature, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed requiring a signature
    Then the install fails because a signature cannot be required for a pull request build
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-refuses-required-signature @lifecycle @requires-os:windows
  Scenario: lifecycle-41 - Windows - the pr channel refuses to skip a required signature, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed requiring a signature
    Then the install fails because a signature cannot be required for a pull request build
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-refuses-bundle-without-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-42 - Linux - the pr channel refuses an unsigned bundle when a public key is supplied, and installs nothing
    Given a freshly built release tree
    And a generated signing keypair
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed with the public key file
    Then the install fails because the pull request bundle has no signature
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-refuses-bundle-without-signature @lifecycle @requires-os:windows
  Scenario: lifecycle-43 - Windows - the pr channel refuses an unsigned bundle when a public key is supplied, and installs nothing
    Given a freshly built release tree
    And a generated signing keypair
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed with the public key file
    Then the install fails because the pull request bundle has no signature
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-refuses-expired-builds @lifecycle @requires-os:linux
  Scenario: lifecycle-44 - Linux - the pr channel refuses a pull request whose CI builds have all expired, and installs nothing
    Given a freshly built release tree
    And CI has only expired builds for pull request 1048
    When the pull request channel pr-1048 is installed
    Then the install fails reporting no downloadable build for pull request 1048
    And nothing was downloaded from CI
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-refuses-expired-builds @lifecycle @requires-os:windows
  Scenario: lifecycle-45 - Windows - the pr channel refuses a pull request whose CI builds have all expired, and installs nothing
    Given a freshly built release tree
    And CI has only expired builds for pull request 1048
    When the pull request channel pr-1048 is installed
    Then the install fails reporting no downloadable build for pull request 1048
    And nothing was downloaded from CI
    And no binaries are activated in the target directory

  # A bundle that does not match its checksum, a pull request GitHub does not
  # know, and a channel that is not pr-<number> are each refused before anything
  # is activated, and the last before the GitHub CLI is even called.

  @id:lifecycle-linux-pr-channel-rejects-bad-checksum @lifecycle @requires-os:linux
  Scenario: lifecycle-46 - Linux - the pr channel rejects a bundle whose checksum does not match, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the checksum sidecar of the pull request bundle is corrupted
    And the pull request channel pr-1048 is installed
    Then the install fails reporting checksum verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-rejects-bad-checksum @lifecycle @requires-os:windows
  Scenario: lifecycle-47 - Windows - the pr channel rejects a bundle whose checksum does not match, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the checksum sidecar of the pull request bundle is corrupted
    And the pull request channel pr-1048 is installed
    Then the install fails reporting checksum verification failed
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-unknown-pull-request @lifecycle @requires-os:linux
  Scenario: lifecycle-48 - Linux - the pr channel names a pull request GitHub does not know, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed
    Then the install fails reporting that pull request 1048 could not be found
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-unknown-pull-request @lifecycle @requires-os:windows
  Scenario: lifecycle-49 - Windows - the pr channel names a pull request GitHub does not know, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed
    Then the install fails reporting that pull request 1048 could not be found
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-malformed-number @lifecycle @requires-os:linux
  Scenario: lifecycle-50 - Linux - a channel that is not pr-<number> is refused before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the channel pr-abc is installed
    Then the install fails reporting that pr-abc is not a pull request channel
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-malformed-number @lifecycle @requires-os:windows
  Scenario: lifecycle-51 - Windows - a channel that is not pr-<number> is refused before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the channel pr-abc is installed
    Then the install fails reporting that pr-abc is not a pull request channel
    And gh was never called
    And no binaries are activated in the target directory

  # Three more refusals, each before anything is activated: a pull request CI
  # never started a run for, a machine without the GitHub CLI the channel
  # needs, and a download base, which the channel refuses because its build
  # comes from CI rather than from release assets.

  @id:lifecycle-linux-pr-channel-no-ci-run @lifecycle @requires-os:linux
  Scenario: lifecycle-52 - Linux - the pr channel names a pull request CI has not run for, and installs nothing
    Given a freshly built release tree
    And CI has not run for pull request 1048
    When the pull request channel pr-1048 is installed
    Then the install fails reporting no CI run was found for pull request 1048
    And nothing was downloaded from CI
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-no-ci-run @lifecycle @requires-os:windows
  Scenario: lifecycle-53 - Windows - the pr channel names a pull request CI has not run for, and installs nothing
    Given a freshly built release tree
    And CI has not run for pull request 1048
    When the pull request channel pr-1048 is installed
    Then the install fails reporting no CI run was found for pull request 1048
    And nothing was downloaded from CI
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-gh-missing @lifecycle @requires-os:linux
  Scenario: lifecycle-54 - Linux - the pr channel names the missing GitHub CLI, and installs nothing
    Given a freshly built release tree
    And the GitHub CLI is not installed
    When the pull request channel pr-1048 is installed
    Then the install fails reporting the GitHub CLI is missing
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-gh-missing @lifecycle @requires-os:windows
  Scenario: lifecycle-55 - Windows - the pr channel names the missing GitHub CLI, and installs nothing
    Given a freshly built release tree
    And the GitHub CLI is not installed
    When the pull request channel pr-1048 is installed
    Then the install fails reporting the GitHub CLI is missing
    And no binaries are activated in the target directory

  @id:lifecycle-linux-pr-channel-refuses-download-base @lifecycle @requires-os:linux
  Scenario: lifecycle-56 - Linux - the pr channel refuses a download base before gh is called, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed with a download base
    Then the install fails because a download base cannot be used with a pull request build
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-windows-pr-channel-refuses-download-base @lifecycle @requires-os:windows
  Scenario: lifecycle-57 - Windows - the pr channel refuses a download base before gh is called, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed with a download base
    Then the install fails because a download base cannot be used with a pull request build
    And gh was never called
    And no binaries are activated in the target directory

  # ── Download progress rendering ────────────────────────────────────────

  @id:lifecycle-linux-progress-single-line @lifecycle @requires-os:linux
  Scenario: lifecycle-58 - Linux - a download draws one progress bar that stays inside the terminal
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed through a pseudo-terminal narrower than COLUMNS
    Then every download progress frame stays within the terminal
    And the finished screen shows one completed bar per download
    And the installed rocm binary is present

  @id:lifecycle-linux-progress-narrow-terminal @lifecycle @requires-os:linux
  Scenario: lifecycle-59 - Linux - a terminal too narrow for a bar downloads quietly and says why
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed through a terminal too narrow for a progress bar
    Then the installer reports that the terminal is too narrow for a progress bar
    And the installed rocm binary is present

  @id:lifecycle-linux-progress-wget-fallback @lifecycle @requires-os:linux
  Scenario: lifecycle-60 - Linux - the wget fallback keeps its progress bar inside the terminal
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed through a pseudo-terminal with curl unavailable
    Then every download progress frame stays within the terminal
    And the download prints no request logging around the bar
    And the installed rocm binary is present

  @id:lifecycle-linux-progress-piped-into-shell @lifecycle @requires-os:linux
  Scenario: lifecycle-61 - Linux - piping the installer into a shell still sizes the bar from the terminal
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed by piping the installer into a shell
    Then every download progress frame stays within the terminal
    And each completed bar spans the measured terminal width
    And the installed rocm binary is present

  @id:lifecycle-linux-progress-unsized-terminal @lifecycle @requires-os:linux
  Scenario: lifecycle-62 - Linux - a terminal reporting no size still gets a progress bar
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed where the terminal reports no size
    Then the installer still draws a progress bar
    And each completed bar spans the measured terminal width
    And the installed rocm binary is present

  @id:lifecycle-linux-progress-zero-padded-columns @lifecycle @requires-os:linux
  Scenario: lifecycle-63 - Linux - a zero-padded COLUMNS does not abort the install
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with a zero-padded COLUMNS and no way to measure
    Then every download progress frame stays within the terminal
    And the installed rocm binary is present

  # A reinstall deletes the files the previous install recorded. The record is a
  # plain file a user can edit or a crash can corrupt, so an entry that climbs out
  # of the install directory must not take a file outside it along. install.ps1
  # refuses the same entry, but no Windows scenario feeds it one (lifecycle-16
  # only purges an ordinary stale entry). The other entry shapes are covered by
  # tests/install-sh/run.sh; lifecycle-07 is this scenario's Linux sibling.
  @id:lifecycle-linux-reinstall-refuses-record-entry-outside-install-dir @lifecycle @requires-os:linux
  Scenario: lifecycle-64 - Linux - a reinstall does not delete a file outside the install directory named by a recorded entry with ..
    Given a freshly built release tree
    And a generated signing keypair
    And a signed bundle installed with the shell profile updated
    When a recorded entry climbs out of the install directory with .. to a file beside it
    And a stale engine entry is recorded in the prior install
    And the signed bundle is reinstalled with the shell profile updated
    Then the installer reports skipping the recorded entry outside the install directory
    And the file outside the install directory is still there
    And the stale engine entry is gone
    And the installed rocm binary is present

  # ── Boolean environment switches ─────────────────────────────────────────
  # Both installers read ROCM_CLI_REQUIRE_SIGNATURE (and the PATH switches)
  # through one rule: 1, true, yes or on turns a switch on and 0, false, no or
  # off turns it off, whatever the case, and any other value is refused by name
  # before anything is downloaded. install.sh once matched `true` and `TRUE`
  # only, so `True` silently meant off and a pull request bundle with no
  # signature installed although one was asked for. The pull request channel is
  # where that shows, because it is the one path that has no signature to find.
  # `tests/install-sh/pr_channel.sh` runs the same spellings through install.sh
  # one by one, whitespace padding included; these scenarios put a mixed-case
  # spelling and an unrecognised value through both installers, and
  # `ROCM_CLI_UPDATE_USER_PATH` through install.ps1, which is the one that reads
  # it. `ROCM_CLI_DOWNLOAD_ONLY` is install.sh's alone, so only Linux has a
  # scenario for it.

  @id:lifecycle-linux-switch-mixed-case-requires-signature @lifecycle @requires-os:linux
  Scenario: lifecycle-65 - Linux - a signature required as ROCM_CLI_REQUIRE_SIGNATURE=True is refused for a pull request build, as =1 is, and installs nothing
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    When the pull request channel pr-1048 is installed with ROCM_CLI_REQUIRE_SIGNATURE set to "True"
    Then the install fails because a signature cannot be required for a pull request build
    And no binaries are activated in the target directory

  # A spelled-out off for the shell PATH switch, which install.ps1 also reads. The
  # installer once read only a literal 0 as off, so `Off` left the user PATH edited.
  @id:lifecycle-windows-switch-spelled-off-keeps-user-path-shell @lifecycle @requires-os:windows @serial
  Scenario: lifecycle-66 - Windows - ROCM_CLI_UPDATE_SHELL_PATH=Off leaves the user PATH alone
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    And the user PATH is captured for restoration
    When the pull request channel pr-1048 is installed with ROCM_CLI_UPDATE_SHELL_PATH set to "Off"
    Then the installer does not touch the user PATH
    And the installed rocm and rocmd binaries are present

  @id:lifecycle-linux-switch-unrecognised-signature-value @lifecycle @requires-os:linux
  Scenario: lifecycle-67 - Linux - an unrecognised ROCM_CLI_REQUIRE_SIGNATURE value is refused by name before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed with ROCM_CLI_REQUIRE_SIGNATURE set to "ture"
    Then the install fails naming ROCM_CLI_REQUIRE_SIGNATURE and the value "ture" as not a recognised switch value
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-windows-switch-unrecognised-signature-value @lifecycle @requires-os:windows
  Scenario: lifecycle-68 - Windows - an unrecognised ROCM_CLI_REQUIRE_SIGNATURE value is refused by name before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed with ROCM_CLI_REQUIRE_SIGNATURE set to "ture"
    Then the install fails naming ROCM_CLI_REQUIRE_SIGNATURE and the value "ture" as not a recognised switch value
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-linux-switch-unrecognised-path-value @lifecycle @requires-os:linux
  Scenario: lifecycle-69 - Linux - an unrecognised ROCM_CLI_UPDATE_SHELL_PATH value is refused by name before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed with ROCM_CLI_UPDATE_SHELL_PATH set to "maybe"
    Then the install fails naming ROCM_CLI_UPDATE_SHELL_PATH and the value "maybe" as not a recognised switch value
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-windows-switch-unrecognised-path-value @lifecycle @requires-os:windows
  Scenario: lifecycle-70 - Windows - an unrecognised ROCM_CLI_UPDATE_USER_PATH value is refused by name before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed with ROCM_CLI_UPDATE_USER_PATH set to "maybe"
    Then the install fails naming ROCM_CLI_UPDATE_USER_PATH and the value "maybe" as not a recognised switch value
    And gh was never called
    And no binaries are activated in the target directory

  @id:lifecycle-linux-switch-unrecognised-download-only-value @lifecycle @requires-os:linux
  Scenario: lifecycle-71 - Linux - an unrecognised ROCM_CLI_DOWNLOAD_ONLY value is refused by name before gh is called, and installs nothing
    Given a freshly built release tree
    And a GitHub CLI stand-in that knows no pull requests
    When the pull request channel pr-1048 is installed with ROCM_CLI_DOWNLOAD_ONLY set to "ture"
    Then the install fails naming ROCM_CLI_DOWNLOAD_ONLY and the value "ture" as not a recognised switch value
    And gh was never called
    And no binaries are activated in the target directory

  # A spelled-out off for the user PATH switch. The scenario captures the user
  # PATH first so that a regression that did edit it is restored afterwards.
  @id:lifecycle-windows-switch-spelled-off-keeps-user-path @lifecycle @requires-os:windows @serial
  Scenario: lifecycle-72 - Windows - ROCM_CLI_UPDATE_USER_PATH=False leaves the user PATH alone
    Given a freshly built release tree
    And CI built a bundle for pull request 1048 whose newest run has expired
    And the user PATH is captured for restoration
    When the pull request channel pr-1048 is installed with ROCM_CLI_UPDATE_USER_PATH set to "False"
    Then the installer does not touch the user PATH
    And the installed rocm and rocmd binaries are present

  # ── What the installer says it wrote, and what it verified ───────────
  #
  # The wording is the installers' to own; these scenarios hold each statement
  # to the state it describes: a listed file exists, the archive named is the
  # one that was installed, and the folder named is the one the installed tool
  # reports (lifecycle-75; lifecycle-77 repeats only the wording, which is the
  # same on Windows). The line naming the pinned release key is not reachable
  # with a key the user supplies: lifecycle-11 reaches it through the
  # PowerShell installer's pinned-key fixture, and tests/install-sh/run.sh does
  # the same for install.sh with a copy that pins its own test key.

  @id:lifecycle-linux-install-lists-its-records @lifecycle @requires-os:linux
  Scenario: lifecycle-73 - Linux - a finished install lists the install manifest beside the programs, and names no record of edits when it made none
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    Then the installer lists the install manifest beside the installed programs
    And the installer names no record of edits because it made none

  @id:lifecycle-linux-signature-line-names-archive-and-key @lifecycle @requires-os:linux
  Scenario: lifecycle-74 - Linux - the signature line says which archive was checked and that the user's own key was used
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key PEM
    And the signed bundle is installed with the public key PEM
    Then the installer says the bundle archive was checked against the key the user supplied

  @id:lifecycle-linux-install-says-where-files-live @lifecycle @requires-os:linux
  Scenario: lifecycle-75 - Linux - the installer says where ROCm CLI keeps its files, and the installed tool keeps them there
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    And the installed rocm examine runs with the default folders
    Then the installer says where ROCm CLI keeps its files
    And the installed rocm keeps its data and cache in the folder the installer named

  @id:lifecycle-linux-install-names-its-edit-record @lifecycle @requires-os:linux
  Scenario: lifecycle-76 - Linux - an install that edits the shell profile names the record of that edit
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file updating the shell profile
    Then the installer names the record of the edits it made

  @id:lifecycle-windows-install-states-records-key-and-folder @lifecycle @requires-os:windows
  Scenario: lifecycle-77 - Windows - the installer lists its install manifest, names the archive and key it verified, and says where ROCm CLI keeps its files
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file
    Then the installer lists the install manifest beside the installed programs
    And the installer says the bundle archive was checked against the key the user supplied
    And the installer says where ROCm CLI keeps its files

  @id:lifecycle-windows-install-names-its-edit-record @lifecycle @requires-os:windows @serial
  Scenario: lifecycle-78 - Windows - an install that adds the install folder to the user PATH names the record of that edit
    Given a freshly built release tree
    And a generated signing keypair
    And the user PATH is captured for restoration
    When the release is packaged and signed with the private key file
    And the signed bundle is installed updating the user PATH
    Then the installer names the record of the edits it made

  # `tests/install-sh/run.sh` covers the other combinations of what the closing
  # hint is chosen from; see its closing-hint block.
  @id:lifecycle-linux-install-no-restart-when-rocm-on-path @lifecycle @requires-os:linux
  Scenario: lifecycle-79 - Linux - reinstalling where rocm already works says no restart is needed
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And a signed bundle installed with the shell profile updated
    And the install directory is already on the terminal's PATH
    When the signed bundle is reinstalled with the shell profile updated
    Then the installer reports the shell profile already configured
    And the installer says no restart is needed
    And rocm runs by name in that same terminal

  @id:lifecycle-linux-install-new-terminal-when-path-changed @lifecycle @requires-os:linux
  Scenario: lifecycle-80 - Linux - a first install that adds rocm to the PATH asks for a new terminal
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file updating the shell profile
    Then the installer asks for a new terminal
    And a new terminal that reads the shell profile runs rocm by name

  @id:lifecycle-linux-install-unsaved-profile-names-the-binary @lifecycle @requires-os:linux
  Scenario: lifecycle-81 - Linux - a profile that cannot be saved does not promise that a new terminal will help
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And the shell profile cannot be created
    When the release is packaged and signed with the private key file
    And the signed bundle is installed with the public key file updating the shell profile
    Then the installer does not ask for a new terminal
    And the installer next-step hint names the installed rocm binary
    And the installed rocm binary runs by its path

  @id:lifecycle-linux-install-new-terminal-when-profile-predates-terminal @lifecycle @requires-os:linux
  Scenario: lifecycle-82 - Linux - a profile set up before this terminal started still asks for a new terminal
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And a signed bundle installed with the shell profile updated
    When the signed bundle is reinstalled with the shell profile updated
    Then the installer reports the shell profile already configured
    And the installer asks for a new terminal
    And a new terminal that reads the shell profile runs rocm by name

  @id:lifecycle-linux-install-new-terminal-when-another-rocm-comes-first @lifecycle @requires-os:linux
  Scenario: lifecycle-83 - Linux - a different rocm that comes first does not count as rocm already working
    Given a freshly built release tree
    And a generated signing keypair
    And the login shell is bash
    And a signed bundle installed with the shell profile updated
    And the install directory is already on the terminal's PATH
    And another rocm comes first on the terminal's PATH
    When the signed bundle is reinstalled with the shell profile updated
    Then the installer asks for a new terminal
    And rocm by name in that same terminal is still the other rocm
    And a new terminal that reads the shell profile runs rocm by name

  @id:lifecycle-windows-well-formed-current-key-falls-through @lifecycle @requires-os:windows
  Scenario: lifecycle-84 - Windows - a well-formed current key that does not match falls through to the next key
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And an installer fixture has the committed current release key and the generated public key next
    And the signed bundle is installed through the pinned-key fixture
    Then the installer reports the signature verified
    And the installer says the bundle archive was checked against the pinned release key
    And the installed rocm binary is present

  @id:lifecycle-windows-no-pinned-key-matches @lifecycle @requires-os:windows
  Scenario: lifecycle-85 - Windows - a bundle signed with a key in neither pinned slot is refused
    Given a freshly built release tree
    And a generated signing keypair
    When the release is packaged and signed with the private key file
    And an installer fixture has the committed current and next release keys
    And the signed bundle is installed through the pinned-key fixture
    Then the install fails reporting signature verification failed
    And no binaries are activated in the target directory
