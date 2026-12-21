Feature: Uninstall

  # `rocm uninstall` removes the config, data and cache folders ROCm CLI uses.
  # `install_lifecycle.feature` covers a full uninstall of a released install,
  # but those scenarios are @lifecycle (skipped by default, OS-mutating). These
  # cover what the plan does with the folders it is pointed at, so they run on
  # the mock lane every PR.
  #
  # Every scenario passes --keep-binaries (the binary under test must survive)
  # and points HOME, the cache folder, the uv cache and the Hugging Face cache
  # at the scenario's own folder, so an uninstall can never reach the runner's
  # shared caches. The one setting that names a folder outside it, a data
  # folder of `/`, is only ever previewed with --dry-run.
  #
  # The link scenarios that only plant and remove a link run on both
  # platforms: `remove_path` now falls back to `remove_dir` when `remove_file`
  # rejects a directory symlink or junction, the case Windows needs that Unix's
  # `unlink` never distinguishes (ROCMAI-709). Their Windows coverage rests on
  # a non-blocking lane (`tests/e2e-cucumber/README.md`'s job table), and
  # `link_directory`'s own doc comment says why that lane commonly takes the
  # junction branch rather than a real symlink. `uninstall_plan.rs`'s own
  # `a_directory_symlink_or_junction_root_is_unlinked_not_followed` is what
  # pins both kinds and both spellings together on every Windows run.
  # Every link scenario here runs on both platforms unless its own comment
  # says otherwise.

  @id:uninstall-trailing-slash-link-unlinks-only
  Scenario: uninstall-01 - A linked cache folder written with a trailing slash is unlinked, not emptied
    Given the cache folder is a link to another folder holding the user's files
    When the user uninstalls only the cache, writing its folder with a trailing slash
    Then the uninstall succeeds
    And the uninstall reports the cache link as removed
    And the cache link is gone
    And the folder the link pointed to still holds the user's files

  @id:uninstall-dangling-link-is-removed
  Scenario: uninstall-02 - A cache folder that is a broken link is listed and really removed
    Given the cache folder is a link to a folder that no longer exists
    When the user uninstalls only the cache
    Then the uninstall succeeds
    And the uninstall reports the cache link as removed
    And the cache link is gone

  # Linux-only, unlike uninstall-01/-02/-31/-32/-33 above and below: this pins
  # ELOOP detection while *checking* a self-referencing link, before `rocm
  # uninstall` ever reaches `remove_path` — a different layer from the
  # `remove_file`/`remove_dir` choice ROCMAI-709 fixed, and not proven the same
  # on Windows.
  @id:uninstall-unreadable-root-stops-before-removing @requires-os:linux
  Scenario: uninstall-03 - A cache folder that cannot be checked stops the uninstall before anything is removed
    Given the config folder holds the user's files
    And the cache folder is reached through a link that points at itself
    When the user uninstalls the config and the cache
    Then the uninstall fails
    And the error names the cache folder it could not check
    And the config folder still holds the user's files

  # `rocm uninstall --help` promises that, without --yes and outside a terminal,
  # the command prints the plan and refuses rather than asking or assuming an
  # answer. The harness runs the binary with no terminal, so this is that case.
  @id:uninstall-refused-without-yes-outside-terminal @requires-os:linux
  Scenario: uninstall-04 - Uninstalling without confirming outside a terminal is refused and removes nothing
    Given the config folder holds the user's files
    When the user uninstalls the config without confirming
    Then the uninstall is refused and the user is told to confirm explicitly
    And the config folder still holds the user's files

  # An install isolated by ROCM_CLI_CONFIG_DIR and ROCM_CLI_DATA_DIR alone,
  # with no ROCM_CLI_CACHE_DIR, keeps its cache inside its data folder. It once
  # fell back to the default `~/.rocm/cache`, so `rocm storage` reported the
  # default install's cache and `rocm uninstall` deleted it.
  @id:uninstall-moved-data-folder-keeps-its-own-cache
  Scenario: uninstall-05 - With only the config and data folders set, the cache folder is the data folder's own
    Given a default install's cache folder in the user's home holds the user's files
    And the data folder's own cache folder holds a cache file
    When the user asks what ROCm CLI keeps on disk with only the config and data folders set
    Then the storage report names the cache folder inside the data folder
    When the user uninstalls with only the config and data folders set
    Then the uninstall succeeds
    And the uninstall does not name the default install's cache folder
    And the data folder's own cache folder is gone
    And the default install's cache folder still holds the user's files

  # `rocm uninstall --dry-run` shows what would be removed without changing
  # anything. It once started the file logger first, which created the data
  # folder's `logs` folder, and then listed that folder as the one thing to
  # remove, so a machine ROCm CLI had never touched looked installed. The
  # promise is two-sided: the plan says there is nothing to remove, and the
  # folders it would have removed are still absent afterwards.
  @id:uninstall-dry-run-on-an-untouched-machine-creates-nothing
  Scenario: uninstall-06 - A dry run on a machine ROCm CLI never touched reports nothing to remove and creates nothing
    Given ROCm CLI has never created its folders in the user's home
    When the user dry-runs an uninstall
    Then the uninstall succeeds
    And the uninstall reports that nothing would be removed
    And ROCm CLI has still not created its folders

  # A dry run run by a person at a terminal ends by saying to run it again
  # without `--dry-run`. It once said "Choose Review uninstall", a control the
  # command line does not have. The promise is the line and the state together:
  # the dry run removes nothing, and running the same command again, as the
  # line says and answering its prompt, removes what was listed.
  @id:uninstall-dry-run-at-a-terminal-says-to-run-it-again-to-remove @requires-os:linux
  Scenario: uninstall-07 - At a terminal, a dry run removes nothing and running it again without --dry-run removes what it listed
    Given the config folder holds the user's files
    When the user dry-runs an uninstall of only the config at a terminal
    Then the uninstall succeeds
    And the dry run says to run it again without --dry-run
    And the config folder still holds the user's files
    When the user runs it again without --dry-run at a terminal and answers yes
    Then the uninstall succeeds
    And the config folder is gone

  # A run whose stdin or stdout is not a terminal (a script, the dashboard's
  # `/uninstall`, the daemon's `rocm_command` tool) has no one to tell to run it
  # again: the real step belongs to whatever drives it. It lists what it would
  # remove, offers no step, and removes nothing.
  @id:uninstall-dry-run-outside-a-terminal-offers-no-next-step
  Scenario: uninstall-08 - Outside a terminal, a dry run lists what it would remove and offers no step to remove it
    Given the config folder holds the user's files
    When the user dry-runs an uninstall of only the config
    Then the uninstall succeeds
    And the dry run lists the config folder
    And the dry run offers no step to remove anything
    And the config folder still holds the user's files

  # With nothing to remove there is nothing to approve, so even a person at a
  # terminal is offered no step. A config folder that is kept and still holds
  # the user's files shows the "nothing to remove" is true.
  @id:uninstall-dry-run-with-nothing-to-remove-offers-no-next-step @requires-os:linux
  Scenario: uninstall-09 - At a terminal, a dry run with nothing to remove offers no step to remove it
    Given the config folder holds the user's files
    When the user dry-runs an uninstall that keeps everything at a terminal
    Then the uninstall succeeds
    And the uninstall reports that nothing would be removed
    And the dry run offers no step to remove anything
    And the config folder still holds the user's files

  # `--force` is a natural guess for skipping the confirmation, and the nearest
  # real flag by name is `--force-dev-binaries`, which removes the binaries of a
  # development build. `--force` is refused with the flag to use instead, a near
  # miss of it never suggests the destructive flag, and nothing is removed.
  @id:uninstall-mistyped-force-is-not-answered-with-a-destructive-flag
  Scenario: uninstall-10 - A mistyped --force is refused without pointing at the flag that removes development binaries
    Given the config folder holds the user's files
    When the user uninstalls the config with --force
    Then the uninstall is refused and told to use --yes instead
    And the config folder still holds the user's files
    When the user uninstalls the config with a near miss of --force
    Then the error does not point at the flag that removes development binaries
    And the config folder still holds the user's files

  @id:uninstall-help-shows-a-dry-run-before-the-real-run
  Scenario: uninstall-11 - The uninstall help shows a dry run before the real run
    When the user asks for the uninstall help
    Then the help shows a dry run before the real run

  # The assistant's uninstall preview (the `rocm_command` tool of the chat
  # assistant and the dashboard, called here without a model through the hidden
  # `rocm mcp-call`) renders the same plan as a dry run, but it has no command
  # line to offer, so it says that removal needs approval. It is the one run here
  # made without --keep-binaries: the preview reads the --keep-* flags but
  # removes nothing, and it is made without --allow-mutation, so a call that
  # would remove something is refused.
  @id:uninstall-assistant-preview-says-removal-needs-approval
  Scenario: uninstall-12 - The assistant's uninstall preview lists what it would remove, says removal needs approval, and removes nothing
    Given the config folder holds the user's files
    When the assistant previews an uninstall
    Then the preview succeeds
    And the preview lists the config folder
    And the preview shows how much space the config folder holds
    And the preview says removal needs approval
    And the config folder still holds the user's files

  # The `[y/N]` prompt is shared with `rocm fix` and the SDK-overwrite prompt;
  # `rocm uninstall` is the one that is cheap to isolate, so the shared helper's
  # behaviour is pinned here. A prompt is only reached on a real terminal (without
  # one the command is refused, see uninstall-04), so these run under a
  # pseudo-terminal. An answer that is neither yes nor no used to be declined with
  # no sign it was not understood, and ending the input (Ctrl-D) left the
  # cancellation on the prompt line because no newline had been echoed.
  # A no also ends the command with the declined status (exit 5, the code `rocm fix`
  # publishes as `declined`), which each of these asserts beside the state it leaves.
  # `rocm runtimes uninstall` and `rocm storage remove-downloads` and `remove-old-installs` end a no the same way
  # (runtime-lifecycle-37, storage-05, storage-07). The SDK-overwrite prompt does not yet: its decline
  # returns a plan result from `rocm install sdk`, so no scenario asserts a status for it.
  @id:uninstall-unrecognized-answer-is-declined-and-said-so @requires-os:linux
  Scenario: uninstall-13 - An answer that is neither yes nor no is declined, and the user is told so
    Given the config folder holds the user's files
    When the user is asked to confirm an uninstall on a real terminal and types an answer that is neither yes nor no
    Then the user is told the answer was not understood and is treated as no
    And the uninstall is reported as cancelled
    And the command ends with the status for a declined confirmation, not the one for success
    And the config folder still holds the user's files

  @id:uninstall-end-of-input-cancels-on-a-fresh-line @requires-os:linux
  Scenario: uninstall-14 - Ending the input at the confirmation prompt cancels on a fresh line
    Given the config folder holds the user's files
    When the user is asked to confirm an uninstall on a real terminal and ends the input instead of answering
    Then the cancellation is reported on its own line, not on the prompt line
    And the command ends with the status for a declined confirmation, not the one for success
    And the config folder still holds the user's files

  # The other side of uninstall-13: a deliberate no is not an error to explain.
  @id:uninstall-plain-no-is-declined-without-complaint @requires-os:linux
  Scenario: uninstall-15 - Answering no is declined without any complaint
    Given the config folder holds the user's files
    When the user is asked to confirm an uninstall on a real terminal and types no
    Then the uninstall is reported as cancelled
    And the command ends with the status for a declined confirmation, not the one for success
    And the user is not told the answer was misunderstood
    And the config folder still holds the user's files

  # A refusal that knows the command which completes the uninstall ends with it
  # as a `Try:` line. The promise is the line and the state together: running
  # the line as printed removes what the refused run listed, and keeps what it
  # kept. Linux-only like uninstall-04, whose refusal it starts from.
  @id:uninstall-refusal-names-the-command-that-completes-it @requires-os:linux
  Scenario: uninstall-16 - Running the command a refused uninstall suggests removes what was listed and keeps what was kept
    Given the config folder holds the user's files
    And the data folder holds the user's files
    When the user uninstalls the config without confirming
    Then the uninstall is refused and the user is told to confirm explicitly
    And the refusal ends by suggesting the same uninstall, confirmed
    When the user runs the command the refusal suggests
    Then the uninstall succeeds
    And the config folder is gone
    And the data folder still holds the user's files

  # The other side of uninstall-10: `--force` is refused, and the line it ends
  # with is the command the user meant, `--yes` in place of `--force`. Unlike
  # uninstall-16 it is not Linux-only: `--force` is refused in dispatch, before
  # any terminal check, so it behaves the same on every lane.
  @id:uninstall-force-refusal-names-the-command-that-completes-it
  Scenario: uninstall-17 - Running the command a refused --force suggests removes the config folder and keeps the data folder
    Given the config folder holds the user's files
    And the data folder holds the user's files
    When the user uninstalls the config with --force
    Then the uninstall is refused and told to use --yes instead
    And the refusal ends by suggesting the same uninstall, confirmed
    When the user runs the command the refusal suggests
    Then the uninstall succeeds
    And the config folder is gone
    And the data folder still holds the user's files

  # A session record `rocm remote` refuses to use may still describe a model
  # running on another machine, and `rocm remote stop` cannot reach it, so the
  # uninstall review names it rather than deleting its last trace unannounced.
  @id:uninstall-dry-run-names-refused-remote-session-record
  Scenario: uninstall-18 - A dry run names a refused remote session record that stop cannot reach
    Given the data folder holds a session record that names a remote command this tool never writes
    When the user dry-runs an uninstall
    Then the uninstall succeeds
    And the uninstall warns about the refused remote session record

  # Linux-only: on Windows `/` names the current drive's root and renders as
  # `\`, so this line would read differently. The Windows drive-root refusal is
  # covered only by rocm-core's `windows_roots_follow_the_system_drive`
  # unit test, not end to end.
  @id:uninstall-filesystem-root-refused @requires-os:linux
  Scenario: uninstall-19 - A data folder set to the top of the filesystem is refused
    Given the data folder is set to the top of the filesystem
    When the user previews an uninstall
    Then the uninstall is refused because the data folder "/" is "the top of the filesystem"
    And the refusal names ROCM_CLI_DATA_DIR as where the data folder came from
    And the refusal advises re-running with --keep-data

  @id:uninstall-home-refused-nothing-removed
  Scenario: uninstall-20 - A data folder set to the home folder is refused, nothing is removed, and the advised flag works
    Given the data folder is set to the user's home folder, which holds the user's files
    When the user uninstalls
    Then the uninstall is refused because the data folder "<home>" is "your home folder"
    And the refusal says nothing was removed
    And the refusal says ROCm CLI never removes that folder itself
    And the refusal advises re-running with --keep-data
    And the user's files in the home folder are still there
    And the config folder is still there
    When the user uninstalls again with the flag the refusal advised
    Then the uninstall succeeds
    And the user's files in the home folder are still there
    And the config folder is gone

  @id:uninstall-shared-cache-inside-root-warned
  Scenario: uninstall-21 - Shared caches inside the cache folder are named as deleted before anything is removed
    Given the cache folder is set to the user's own cache folder, which holds the uv and model caches
    When the user previews an uninstall
    Then the review warns that the uv and model caches will be deleted with the cache folder
    And the uv cache is still there after the preview
    When the user uninstalls keeping the cache
    Then the uninstall succeeds
    And the uv cache is still there
    When the user uninstalls
    Then the uninstall succeeds
    And the uv cache is gone

  # The text of `.` is not the home folder, but the folder it names is. Linux-
  # only like uninstall-01/-02 in what it claims: the resolution goes through
  # the same symlink-following call, which nothing verifies on Windows.
  @id:uninstall-dot-from-home-refused @requires-os:linux
  Scenario: uninstall-22 - A data folder of `.` run from the home folder is refused and nothing is removed
    Given the data folder is set to `.`, and the user is in their home folder, which holds their files
    When the user uninstalls from their home folder
    Then the refusal says the data folder "." resolves to the home folder
    And the refusal says nothing was removed
    And the user's files in the home folder are still there
    And the config folder is still there

  # A real folder outside the home folder is only removed when ROCm CLI marked
  # it as its own. The refusal says how to mark it, and does not claim ROCm CLI
  # never removes it; marking it clears the refusal and a real run removes it.
  # Linux-only: on Windows the scenario root sits inside the runner's own user
  # folder, where a folder outside the scenario home is another user's home.
  @id:uninstall-unmarked-folder-refused-until-marked @requires-os:linux
  Scenario: uninstall-23 - A data folder outside home without ROCm CLI's marker is refused until the advised marker exists
    Given the data folder is a folder outside the home folder without ROCm CLI's marker
    When the user uninstalls
    Then the refusal says nothing was removed
    And the refusal does not say ROCm CLI never removes that folder
    And the data folder outside the home folder is still there
    When the user previews an uninstall
    Then the refusal advises creating the marker if the folder is ROCm CLI's
    When the user creates the marker the refusal named
    And the user previews an uninstall
    Then the preview plans to remove the data folder
    When the user uninstalls
    Then the uninstall succeeds
    And the data folder outside the home folder is gone

  # The dashboard and the assistant run an approved `rocm uninstall` as a
  # child process with the folders pinned. The refusal must still name the
  # setting the folder really came from.
  @id:uninstall-dashboard-names-the-real-setting
  Scenario: uninstall-24 - From the dashboard, a refusal names setup.therock_venv rather than a pinned variable
    Given setup.therock_venv points at the user's home folder, which holds their files
    When the dashboard runs an approved uninstall
    Then the refusal names setup.therock_venv and advises --keep-data, not a variable the user never set
    And the user's files in the home folder are still there
    And the config folder is still there

  # A setting that names a file rather than a folder is judged by where its
  # folder really is: a file spelled inside home but reached through a link to
  # a system location is refused, and nothing is removed. The link points at
  # `/proc`, where nothing can be unlinked even by root, so a regression could
  # not damage the runner.
  # Linux-only: it needs `/proc`.
  @id:uninstall-file-through-linked-folder-refused @requires-os:linux
  Scenario: uninstall-25 - A data setting naming a file reached through a link to a system folder is refused
    Given the data folder setting names a file through a link in the home folder to /proc
    When the user uninstalls
    Then the refusal says that file really is in a protected system location
    And the refusal says nothing was removed
    And the config folder is still there
    And the link in the home folder is still there

  # `pip install rocm-cli` puts the real `rocm` and `rocmd` in the Python
  # environment's script folder and records them in the wheel's RECORD. Removing
  # them behind pip's back leaves pip reporting a package it can no longer
  # remove, so a binary run from such an environment is left to its package
  # manager; the same binary in an ordinary install folder is still removed. Both
  # are dry runs from a copy of the binary under test, so nothing is removed and
  # the copy is checked to still be there. Windows `pipx` and `uv tool` copy the
  # launcher into a folder with no Python environment around it, which this
  # cannot tell from an ordinary install; docs/release-trust.md says so.
  @id:uninstall-leaves-python-installed-binaries-to-pip
  Scenario: uninstall-26 - A binary inside a Python environment is left to its package manager
    Given a copy of the CLI inside a Python virtual environment
    When the user dry-runs an uninstall from the copy in the Python environment
    Then the uninstall leaves the binaries to the package manager and names its commands
    And the copy in the Python environment is still there

  @id:uninstall-still-plans-an-ordinary-install-for-removal
  Scenario: uninstall-27 - A binary in an ordinary install folder is still planned for removal
    Given a copy of the CLI in a plain install folder with no Python environment around it
    When the user dry-runs an uninstall from the copy in the plain install folder
    Then the uninstall plans to remove the binary
    And the copy in the plain install folder is still there

  # The Python `uv` installs for an SDK install lives in the data folder, in
  # `python`, not in uv's own default folder under the home folder. It once went
  # to the home folder, so deleting an isolated data folder, or running
  # `rocm uninstall`, left an interpreter of several hundred megabytes behind that
  # nothing named. The promise is the placement and what uninstall does with it,
  # held together: a real `rocm install sdk` has `uv` put its interpreter inside
  # the data folder, `--keep-data` leaves it and a full uninstall removes it.
  #
  # Technical details: `fake-uv` makes the interpreter folder where the CLI says
  # (`UV_PYTHON_INSTALL_DIR`) and, were the CLI to say nothing, in uv's default
  # folder inside the scenario's home. It cannot supply a usable interpreter, so the
  # install stops once `uv python find` names none; that is after the Python step,
  # which is all this scenario needs of it. Linux only, for the same empty-`PATH`
  # host as runtime-23. Runs on the mock `e2e` job. The environment the CLI gives
  # `uv` is also unit-tested on every platform, including the launcher and registry
  # switches (`python_install_env_turns_launchers_and_registry_off_on_every_platform`
  # in `apps/rocm/src/therock/python.rs`): that proves the switches are handed to
  # `uv`, not that a real `uv` honours them, which `fake-uv` does not read.
  @id:uninstall-managed-python-lives-in-the-data-folder @requires-os:linux
  Scenario: uninstall-28 - The Python uv installs goes into the data folder, which --keep-data keeps and a full uninstall removes
    Given a canonical release pip index fixture
    And a host with no usable Python and a recording uv
    And the recording uv puts an interpreter where the CLI tells it to
    When the user installs a wheel SDK for arch gfx1200 pinned to an earlier ROCm 7 release
    Then the install fails
    And uv was asked to install a managed Python
    And the interpreter uv installed is inside the data folder and not in uv's own default folder
    When the user uninstalls keeping the data folder
    Then the uninstall succeeds
    And the interpreter uv installed is still there
    When the user uninstalls
    Then the uninstall succeeds
    And the interpreter uv installed is gone

  # The question is only answerable if the review shows what is being decided
  # on. The size is the apparent size of the files below each listed folder
  # (`measure_path` in `disk_usage.rs`, the walk `rocm storage` also uses). One
  # round figure, not the whole tree's exact byte count, so nothing else in the
  # folder moves it. The progress spinner shown while sizes are measured goes to
  # stderr and is cleared before the review prints, and on the trees a scenario
  # plants the walk ends in milliseconds, so no scenario can catch it on screen:
  # its lifecycle is unit-tested in `uninstall_plan.rs`
  # (`progress_spans_the_walk_and_is_gone_before_the_sizes_return`) and the
  # spinner itself in `cli_progress.rs`.
  # Linux only: the size is platform-neutral code, but nothing here has been
  # run on Windows, so the claim is not made there.
  @id:uninstall-review-shows-what-each-entry-holds @requires-os:linux
  Scenario: uninstall-29 - The review shows how much space an entry holds
    Given the config folder holds a file of two mebibytes
    When the user previews an uninstall
    Then the review shows the config folder holds 2.0 MiB

  # The sentence is only true because removal deletes and keeps no copy, which
  # the property test `uninstall_removes_exactly_what_the_review_lists`
  # (`apps/rocm/src/deletion_properties.rs`) proves against a real sandbox; this
  # scenario answers no, so it pins only the text and its order. The terminal is
  # the only place a question follows, so this is where the order is checked.
  @id:uninstall-review-says-removal-is-permanent @requires-os:linux
  Scenario: uninstall-30 - The user is told removal cannot be undone before being asked
    Given the config folder holds the user's files
    When the user is asked to confirm an uninstall on a real terminal and types no
    Then the review says removal cannot be undone before the question is asked
    And the config folder still holds the user's files

  # Removal unlinks a link and never follows it (uninstall-01 proves that), so
  # crediting the link with its target's size would overstate what goes. The line
  # says what this entry does and promises nothing about the target, because
  # whether the target survives depends on the other entries (uninstall-33).
  @id:uninstall-review-shows-a-link-as-a-link
  Scenario: uninstall-31 - A linked cache folder is shown as a link that is unlinked, not as its target's size
    Given the cache folder is a link to another folder holding the user's files
    When the user previews an uninstall of only the cache
    Then the review shows the cache as a link that is unlinked and not followed

  # The same line when the link points into the config folder, which the
  # uninstall removes whole: the review must not tell the user the target is
  # kept, and uninstall-33 shows it is not.
  @id:uninstall-review-does-not-promise-a-link-target-inside-the-config
  Scenario: uninstall-32 - A cache link into the config folder is not said to keep its target
    Given the cache folder is a link to a folder inside the config folder
    When the user previews an uninstall of the config and the linked cache
    Then the review shows the linked cache as a link that is unlinked and not followed
    And the review does not say what the link points to is kept

  @id:uninstall-link-target-inside-the-config-goes-with-it
  Scenario: uninstall-33 - A folder a cache link points to inside the config folder is removed with the config folder
    Given the cache folder is a link to a folder inside the config folder
    When the user uninstalls the config and the linked cache
    Then the uninstall succeeds
    And the folder inside the config folder that the link pointed to is gone

  # With no `HF_HOME`, the report measured `~/.cache/huggingface`, the folder
  # above the one Hugging Face downloads models into, while with `HF_HOME` set it
  # measured `$HF_HOME/hub`. So the size it printed for the default install was
  # not the size of the model cache, and the path beside it named the wrong
  # folder. The unit test `model_cache_is_the_hub_folder_whether_or_not_hf_home_is_set`
  # in `apps/rocm/src/storage.rs` covers the choice of folder; this is the
  # command's own output. The report runs in the scenario's own HOME.
  @id:uninstall-storage-report-names-the-default-hugging-face-hub-folder
  Scenario: uninstall-34 - Without a Hugging Face setting, the storage report names the hub folder inside the user's home
    Given a Hugging Face model cache in the user's home holds a downloaded model
    When the user asks what ROCm CLI keeps on disk with no Hugging Face cache setting
    Then the storage report names the Hugging Face model cache as the hub folder in the user's home

  # A config folder moved to a bigger disk and left behind as a link
  # (`~/.rocm`) is the README's own example, and the default cache sits inside it.
  # Removal unlinks the link and never follows it (uninstall-01 proves that), so
  # the cache stops resolving by the path the review prints. Listing it as removed
  # and then reporting `removed cache` told the user a lie: the files are still on
  # the other disk. The review says it is left in place and where it really is, and
  # the run agrees with it. The review line and the resulting state are asserted
  # together because the review's claim is the thing to hold to the behaviour.
  # Linux only, unlike the link scenarios above: the matching compares the paths
  # as written, and nothing here has been run on Windows, where a directory
  # junction can stand for the link and the case of a path can differ, so the
  # claim is not made there.
  @id:uninstall-leaves-an-entry-behind-a-planned-link @requires-os:linux
  Scenario: uninstall-35 - A cache reached through a linked config folder is left in place and not reported as removed
    Given the config folder is a link to another folder that also holds the cache
    When the user uninstalls the linked config and the cache behind it
    Then the uninstall succeeds
    And the review says the cache behind the link is left in place
    And the linked config folder is gone
    And the cache behind the link still holds its files
    And the uninstall does not report the cache as removed

  # The same linked config folder, but a data folder set to where the link
  # points: it removes that folder whole, the cache behind the link inside it. The
  # review must not promise the cache stays (uninstall-35) when it does not, and
  # says under `Please review:` that it goes with the data folder, since it is a
  # removal. One real run holds the review line, its section and the resulting
  # state together, as uninstall-35 does. Linux only, for the reason it gives.
  @id:uninstall-entry-behind-a-link-goes-with-the-folder-that-holds-it @requires-os:linux
  Scenario: uninstall-36 - A cache behind a linked config folder goes with a data folder that holds it, and the review says so
    Given the config folder is a link to another folder that also holds the cache
    When the user uninstalls the linked config with the data folder set to where it points
    Then the uninstall succeeds
    And the review says the cache goes with the data folder that holds it
    And the linked config folder is gone
    And the folder the linked config points to is gone with the cache in it

  # A cache setting the plan cannot match to the link, because it is written with a
  # `..` that is not folded, is not set aside, and is listed for removal. It sorts
  # after the link, so the link goes first and the cache stops resolving by that
  # path; the run then says it left the cache in place where it still is, and its
  # files survive. The scenario holds the run's line and the state together.
  # Linux only, for the reason uninstall-35 gives.
  @id:uninstall-run-leaves-a-cut-off-entry-in-place @requires-os:linux
  Scenario: uninstall-37 - A cache the plan did not match to the linked config is reported as left in place by the run
    Given the config folder is a link to another folder that also holds the cache
    And a plain folder in the home folder
    When the user uninstalls the linked config and the cache written with a step back out of that folder
    Then the uninstall succeeds
    And the review lists the cache for removal
    And the run says it left the cache in place where it still is
    And the linked config folder is gone
    And the cache behind the link still holds its files
    And the uninstall does not report the cache as removed
