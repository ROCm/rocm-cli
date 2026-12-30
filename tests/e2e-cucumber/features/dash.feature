Feature: Interactive dashboard

  # These scenarios drive the real interactive TUI through a pseudo-terminal —
  # the crossterm raw-mode event loop that a piped command can't reach. Linux
  # only for now: portable-pty compiles on Windows via ConPTY, but that path is
  # not yet promoted to a blocking contract (tracked as a follow-up).

  # #534: the ROCm view's `Runs:` line is a command a user can copy into a
  # shell, and it named `rocm doctor`, a subcommand that does not exist. The
  # unit test beside the action list checks each label against what its screen
  # runs; the diagnose steps here check the line the user actually sees. They
  # extend this journey rather than open another dashboard session, which would
  # add load to the no-GPU lane's timing-sensitive dash scenarios.
  @id:dash-opens-and-navigates @requires-os:linux
  Scenario: dash-01 - A user opens the dashboard and navigates to ROCm setup
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the user opens the ROCm view
    Then ROCm setup actions are displayed
    When the user selects the ROCm diagnose action
    Then the diagnose action says it runs rocm examine
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-chat-offline-reply @requires-os:linux
  Scenario: dash-02 - A user receives a response in interactive chat
    Given interactive chat uses an offline assistant
    When the user opens interactive chat
    And the user sends a message about GPU health
    Then the assistant's GPU status response is displayed
    When the user quits interactive chat
    Then interactive chat exits successfully

  @id:dash-loading-service-status @requires-os:linux
  Scenario: dash-03 - The dashboard reports a model that is still loading as loading
    Given a managed model is still loading
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is shown as loading rather than ready
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-managed-service-metrics @requires-os:linux
  Scenario: dash-04 - Observe displays metrics from a managed model
    Given a managed model exposes serving metrics
    When the user opens the dashboard
    And the user opens the Observe view
    Then live serving metrics are displayed for the managed model
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-help-guidance @requires-os:linux
  Scenario: dash-05 - A user can discover dashboard help and next-step guidance
    When the user opens the dashboard with demo data
    And the user opens dashboard help
    Then navigation and next-step guidance are displayed
    And the backdrop behind the popup is dimmed
    When the user closes dashboard help
    And the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-command-palette-navigation @requires-os:linux
  Scenario: dash-06 - A user navigates to Serving through the command palette
    When the user opens the dashboard with demo data
    And the user opens the command palette
    Then dashboard destinations are displayed
    When the user chooses Serving
    Then Serving actions are displayed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-managed-service-visible @requires-os:linux
  Scenario: dash-07 - A managed model is visible in the dashboard
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the managed services overlay
    Then the Services overlay lists the managed model with its port
    When the user asks to stop the listed service
    Then a stop approval prompt names the managed model and its port
    When the user declines the approval prompt
    And the user closes the managed services overlay
    And the user quits the dashboard
    Then the dashboard exits successfully


  @id:dash-gen-tps-held-after-scrape-failure @requires-os:linux
  Scenario: dash-08 - Gen throughput stays visible for the validity window after a scrape failure
    # EAI-7960 principal regression: after establishing a positive gen_tps
    # baseline through the scripted mock, a single /metrics transport failure
    # must NOT immediately clear the displayed "tok/s" value. Observation time is
    # held before the failure is injected, because a free-running logical clock
    # still advances with the daemon's wall-clock-paced cycles: a scenario
    # descheduled on a loaded runner would otherwise reach the assertion below
    # after the window had honestly expired and call that a regression.
    Given a managed model exposes scripted serving metrics
    And dashboard observation time is deterministic
    When the user opens the dashboard
    And the user opens the Observe view
    Then positive generation throughput is displayed for the managed model
    When dashboard observation time is held
    And the metrics endpoint fails transiently
    Then generation throughput remains visible within the validity window
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-gen-tps-expiry-boundary @requires-os:linux
  Scenario: dash-09 - Gen throughput expires after the validity window following sustained failure
    # EAI-7960 expiry-boundary scenario: immediately after the first failed
    # scrape, gen_tps remains visible as Held. Stepping the held clock past
    # clamp(3 × instance_tick, 6 s, 30 s) then makes the daemon publish an
    # expired value. Neither boundary is defined by wall time: the clock is held
    # across the first, and only this scenario's explicit step crosses the second.
    Given a managed model exposes scripted serving metrics
    And dashboard observation time is deterministic
    When the user opens the dashboard
    And the user opens the Observe view
    Then positive generation throughput is displayed for the managed model
    When dashboard observation time is held
    And the metrics endpoint fails transiently
    Then generation throughput remains visible within the validity window
    When the validity window has elapsed
    Then generation throughput is no longer displayed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-launcher-shows-live-serving-instance @requires-os:linux
  Scenario: dash-10 - The launcher front door shows a live serving model rather than idle
    # EAI-8190 regression: bare `rocm` opens the launcher front door, which
    # reads the managed-service registry (`launcher_serving_instances`) the same
    # way `rocm services` does. A model already serving must surface as
    # "Serving <model>", not the "Idle — nothing serving" state the front door
    # showed before the fix, which drove this whole PR.
    Given a running managed model is available locally
    When the user opens the launcher
    Then the launcher shows the model serving
    When the user quits the launcher
    Then the launcher exits successfully

  # Characterization coverage: this scenario observes that Escape closes the
  # manager on a non-domain tab, but the services manager's own event-loop arm
  # would close it on root Esc even without the tab-independent back-out path
  # this PR generalized, so a revert of that change would not turn this red.
  # The discriminating regression test for that change is the unit test
  # `back_out_requires_an_open_manager_on_any_tab` in crates/rocm-dash-tui's
  # app/overlays.rs, which does fail on revert.
  @id:dash-manager-escape-closes-on-any-tab @requires-os:linux
  Scenario: dash-11 - Escape closes a manager overlay on any tab
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the services manager
    Then the services manager is displayed
    When the user presses Escape
    Then the services manager is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-chat-approval-defaults-to-deny @requires-os:linux
  Scenario: dash-12 - A surfaced tool call defaults to Deny and confirming without moving denies it
    Given interactive chat uses an offline assistant
    When the user opens interactive chat
    And the user sends a message that triggers a tool approval
    Then a tool approval prompt is displayed
    When the user confirms the approval prompt without moving the cursor
    Then the tool call is shown as declined
    When the user quits interactive chat
    Then interactive chat exits successfully

  @id:dash-instance-detail-dims-backdrop @requires-os:linux
  Scenario: dash-13 - Opening instance detail dims the screen behind the popup
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens instance detail
    Then instance details are displayed
    And the backdrop behind the popup is dimmed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-chat-idle-escape-opens-menu @requires-os:linux
  Scenario: dash-14 - Escape opens the menu when idle on the Chat tab
    When the user opens the dashboard with demo data
    And the user opens the Chat view
    When the user presses Escape
    Then the dashboard menu is displayed
    When the user presses Escape
    Then the dashboard menu is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-theme-picker-dims-backdrop @requires-os:linux
  Scenario: dash-15 - Opening the theme picker dims the screen behind it
    When the user opens the dashboard with demo data
    And the user opens the theme picker
    Then the backdrop behind the popup is dimmed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # EAI-8366: `--replay <missing>` must fail fast — validate the path BEFORE the
  # dashboard takes over the terminal, printing a clear error and exiting
  # non-zero. Driven through a PTY (like the rest of this file): the fail-fast
  # property is unobservable through a pipe, and under a real terminal the pre-fix
  # binary enters the alt-screen and hangs, which this scenario pins.
  @id:dash-replay-missing-file-fails-fast @requires-os:linux
  Scenario: dash-16 - Replaying a missing recording fails before entering the dashboard
    When the user replays a recording that does not exist
    Then the dashboard is refused before taking over the terminal
    And the user is told the replay file was not found

  @id:dash-sigterm-restores-terminal @requires-os:linux
  Scenario: dash-17 - A SIGTERM restores the terminal and exits 143
    # Core regression for this PR: a SIGTERM to a running dashboard (e.g. a
    # supervisor stopping it) must run the restore path — leave the alternate
    # screen and show the cursor — and report the conventional 128+15 exit code,
    # rather than dying on the default disposition and leaving a broken terminal.
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the dashboard receives a SIGTERM
    Then the dashboard exits from the signal with code 143
    And the terminal is restored to the normal screen

  @id:dash-sigint-restores-terminal @requires-os:linux
  Scenario: dash-18 - A SIGINT restores the terminal and exits 130
    # An externally delivered SIGINT (`kill -INT` from another process) takes the
    # same restore path and reports the conventional 128+2 exit code. This is NOT
    # the typed Ctrl-C gesture: raw mode clears ISIG, so that keystroke never
    # becomes a signal — dash-20 covers it as the key event it actually is.
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the dashboard receives a SIGINT
    Then the dashboard exits from the signal with code 130
    And the terminal is restored to the normal screen

  @id:dash-launcher-sigterm-restores-terminal-across-a-session @requires-os:linux
  Scenario: dash-19 - A SIGTERM to the launcher hub restores the terminal after a session
    # EAI-7194 launcher-hub regression: bare `rocm` is a persistent hub whose
    # process outlives each session's Tokio runtime. Tokio never unregisters the
    # libc signal handler it installs, so a per-session watcher goes deaf the
    # moment its runtime is dropped — leaving the synchronous launcher menu
    # (itself in raw mode) unable to restore the terminal on a SIGTERM delivered
    # after the user's first flow: an unkillable, worse form of the bug this PR
    # fixes. A single process-lifetime watcher, installed once for the whole hub,
    # must keep every window killable. The process under test here is the
    # launcher hub, not a dashboard, so the outcome steps are the launcher's.
    # This drives a full session round-trip — open the dashboard, quit back to
    # the menu — before signalling, so it exercises the across-session path a
    # single-session scenario cannot. (The startup ordering — listeners
    # registered before raw mode — is covered by construction:
    # `spawn_termination_watcher` is called before `enable_raw_mode`; a 20
    # ms-polled PTY scenario cannot observe that microsecond window, so none is
    # claimed for it.)
    When the user opens the launcher
    Then the launcher front door is displayed
    When the user opens the dashboard from the launcher
    Then the dashboard home view is displayed
    When the user quits back to the launcher
    Then the launcher front door is displayed
    When the launcher receives a SIGTERM
    Then the launcher exits from the signal with code 143
    And the terminal is restored to the normal screen

  @id:dash-ctrl-c-restores-terminal @requires-os:linux
  Scenario: dash-20 - Typing Ctrl-C in the dashboard restores the terminal and exits 130
    # The gesture a user actually performs, and the one nothing covered. While
    # the TUI holds the terminal in raw mode the driver's ISIG translation is off
    # (ENABLE_PROCESSED_INPUT on Windows), so this keystroke is delivered to the
    # process as the byte 0x03 — an ordinary key event — and never becomes a
    # SIGINT. The signal watcher therefore cannot see it: before this was handled
    # as a key, pressing Ctrl-C in the dashboard did nothing at all and left the
    # user in a raw-mode terminal. The step sends the literal byte, not a signal,
    # so it fails if the handling regresses to relying on the signal path.
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the user presses Ctrl-C in the dashboard
    Then the dashboard exits from the keystroke with code 130
    And the terminal is restored to the normal screen

  @id:dash-launcher-ctrl-c-restores-terminal @requires-os:linux
  Scenario: dash-21 - Typing Ctrl-C at the launcher front door restores the terminal and exits 130
    # The same keystroke at the hub's synchronous menu. That loop is a separate
    # key loop from the dashboard's and had no Ctrl-C handling at all, so the
    # gesture left bare `rocm` sitting at the front door in raw mode. Both loops
    # must route it through the one restore path, or the key means different
    # things in the two windows of the same process.
    When the user opens the launcher
    Then the launcher front door is displayed
    When the user presses Ctrl-C in the launcher
    Then the launcher exits from the keystroke with code 130
    And the terminal is restored to the normal screen

  @id:dash-instance-detail-scroll-hint @requires-os:linux
  Scenario: dash-22 - Instance detail shows a scroll hint when content overflows
    # Opening the Observe view already enlarges the terminal (so other
    # journeys can assert the detail popup's full layout); even the demo
    # fixtures' launch_args/env_vars overflow that size, but this scenario
    # needs the args/env panes to overflow specifically once shrunk further,
    # so the assertion right before the shrink pins that starting point.
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens instance detail
    Then the instance detail footer does not show the scroll hint
    When the user shrinks the terminal until the detail body overflows
    Then the instance detail footer shows the scroll hint
    And the instance detail body shows a scrollbar
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #75/#441: the Configure step's Folder row (`Tab` opens the shared
  # FolderBrowser) is a unit/snapshot-tested render, but nothing before this
  # drove it through the real crossterm event loop. The final Then is not a
  # restatement of "the browser opened" — that only proves the popup rendered,
  # not that confirming a folder actually changes what Configure stages, which
  # is the behaviour #75 restores.
  @id:dash-onboarding-configure-folder-browse @requires-os:linux
  Scenario: dash-23 - The onboarding Configure step opens the install-folder browser
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens onboarding setup
    Then the onboarding welcome screen is displayed
    When the user continues past the onboarding welcome screen
    Then the onboarding setup choices are displayed
    When the user chooses to install the ROCm SDK
    Then the SDK Configure step is displayed
    When the user browses for an install folder
    Then the install-folder browser is displayed
    When the user chooses the current folder
    Then the Configure step shows the chosen folder instead of the placeholder
    When the user closes onboarding setup
    And the user quits the dashboard
    Then the dashboard exits successfully

  # EAI-8450: the amd-smi device pre-flight only ever checked bare-metal
  # `/dev/kfd`, so under WSL2 (no such device node — GPU access goes through
  # WSLg's `/dev/dxg` instead) the dashboard always reported no GPU, even with
  # a real one passed through. `@requires-wsl` rather than `@requires-gpu`
  # alone: the premise under test is the WSL detection path specifically.
  # Currently skipped on every CI lane — no WSL lane carries a real GPU yet
  # (tracked separately in #223) — but still runs locally on WSL hardware.
  @id:dash-reports-wsl-gpu-telemetry @requires-wsl @requires-gpu
  Scenario: dash-24 - Dashboard displays GPU telemetry through WSL
    When the user opens the dashboard
    Then the dashboard reports live GPU telemetry
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #501: proves TuiSession::spawn_in (see its doc comment) threads the
  # given directory into the live child. Spawns into a scenario-owned
  # folder, plants a child directory with a space in its name, and asserts
  # the real folder browser lists that child by its fixed-length entry
  # label rather than the host-length-dependent header path (see
  # ADOPT_SCENARIO_CHILD's doc comment). The space is in the child's name,
  # not the scenario's own cwd — it exercises the browser's whitespace
  # rendering; a whitespace path through spawn_in itself remains follow-up
  # work tracked in #693.
  @id:dash-onboarding-adopt-honors-spawn-cwd @requires-os:linux
  Scenario: dash-25 - Adopt existing opens the folder browser rooted at the session's own working directory
    When the user opens the dashboard in a scenario-owned folder
    And the user opens the Observe view
    And the user opens onboarding setup
    Then the onboarding welcome screen is displayed
    When the user continues past the onboarding welcome screen
    Then the onboarding setup choices are displayed
    When the user chooses to adopt an existing folder
    Then the existing-folder browser lists the scenario folder's contents
    When the user closes onboarding setup
    And the user quits the dashboard
    Then the dashboard exits successfully

  # #145: quitting used to leave a served model running in the background
  # with no warning at all. Declining first, then confirming, in the same
  # scenario pins both halves of the fix with one launch.
  @id:dash-quit-confirm-when-serving @requires-os:linux
  Scenario: dash-26 - Quitting while a model is being served asks for confirmation first
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    And the quit prompt shows the real stop command for the managed model
    When the user declines the quit prompt
    Then the managed model is displayed
    When the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    And the quit prompt offers to open Services for the serving model
    When the user presses s to manage the serving model
    Then the services overlay opens showing the managed model
    When the user closes the managed services overlay
    And the user quits the dashboard
    Then the dashboard exits successfully
    And the managed model is still listed as running

  # #145: the launcher front door is a second, independent quit entry point
  # from the dashboard's own — same bug (quitting silently left a served
  # model running), same fix. Mirrors dash-26 for the launcher's copy of the
  # prompt: declining first, then confirming, pins both halves with one launch.
  @id:dash-launcher-quit-confirm-when-serving @requires-os:linux
  Scenario: dash-27 - Quitting the launcher while a model is being served asks for confirmation first
    Given a running managed model is available locally
    When the user opens the launcher
    Then the launcher shows the model serving
    When the user tries to quit the launcher
    Then the launcher asks whether to quit while a model is still being served
    And the quit prompt shows the real stop command for the managed model
    When the user declines the quit prompt
    Then the launcher shows the model serving
    When the user quits the launcher
    Then the launcher exits successfully
    And the managed model is still listed as running

  # AGENTS.md §3: the quit prompt's remediation line names a real, fillable
  # command (`dash-26` already pins the exact string) — prove it actually
  # works, not just that the text is right. This runs the literal command a
  # user would copy from the prompt and checks the registry `rocm services`
  # itself reads, independent of whether the TUI's own live view has caught up
  # to the external change by the time the scenario ends.
  @id:dash-quit-prompt-stop-command-actually-works @requires-os:linux
  Scenario: dash-28 - Running the quit prompt's printed stop command actually stops the model
    Given a running managed model is available locally
    And the managed model's record points at a disposable process
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    And the quit prompt shows the real stop command for the managed model
    When the user declines the quit prompt
    And the user runs the quit prompt's stop command
    Then the managed model is no longer listed as running
    And the disposable process has exited
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #145: `/quit` in chat shares the exact same `request_quit` gate as the
  # dashboard's `q` and the launcher's own `q`, but had no scenario coverage of
  # its own before this — only the `q` path did. `rocm chat` is the same
  # dashboard with the Chat tab focused (`run_chat` calls the same
  # `run_async`), so the model being served here is exactly as real as it is
  # in dash-26.
  @id:dash-chat-quit-confirm-when-serving @requires-os:linux
  Scenario: dash-29 - Quitting chat with /quit while a model is being served asks for confirmation first
    Given a running managed model is available locally
    And interactive chat uses an offline assistant
    When the user opens interactive chat
    And the user tries to quit chat
    Then the dashboard asks whether to quit while a model is still being served
    When the user declines the quit prompt
    And the user sends a message about GPU health without refocusing the input
    Then the assistant's GPU status response is displayed
    When the user quits interactive chat
    Then interactive chat exits successfully
    And the managed model is still listed as running

  # #145: the launcher is a persistent hub — escalating into the full
  # dashboard ("Open full dashboard") and quitting FROM THERE used to ask
  # "May still be serving — quit anyway?" a second time, and approving it only
  # returned to the launcher menu, which then immediately asked the identical
  # question again on its own next `q` — a prompt whose "yes" didn't actually
  # exit the process at all. Only the launcher's own copy of the prompt may
  # ever govern the real exit; the escalated dashboard's own `q` must return
  # straight to the launcher menu with no prompt of its own.
  @id:dash-launcher-hosted-dashboard-quit-is-not-asked-twice @requires-os:linux
  Scenario: dash-30 - Quitting a dashboard opened from the launcher does not ask twice
    Given a running managed model is available locally
    When the user opens the launcher
    Then the launcher shows the model serving
    When the user opens the dashboard from the launcher
    And the user quits back to the launcher
    Then the launcher shows the model serving
    When the user tries to quit the launcher
    Then the launcher asks whether to quit while a model is still being served
    When the user quits the launcher
    Then the launcher exits successfully
    And the managed model is still listed as running

  # #145: `run_chat`'s own `launcher_hosted` flag must get the exact same
  # double-prompt suppression `run`'s does (dash-30) — escalating into Chat
  # from the launcher (the other hosted route, `launcher_route_hosts_session`)
  # and quitting FROM THERE must return straight to the launcher menu with no
  # quit-confirm prompt of its own; only the launcher's own copy may ever
  # govern the real exit.
  @id:dash-launcher-hosted-chat-quit-is-not-asked-twice @requires-os:linux
  Scenario: dash-31 - Quitting chat opened from the launcher does not ask twice
    Given a running managed model is available locally
    When the user opens the launcher
    Then the launcher shows the model serving
    When the user opens chat from the launcher
    And the user quits chat back to the launcher
    Then the launcher shows the model serving
    When the user tries to quit the launcher
    Then the launcher asks whether to quit while a model is still being served
    When the user quits the launcher
    Then the launcher exits successfully
    And the managed model is still listed as running

  # README's "First run" section promises `Ctrl-C` always quits immediately
  # without asking, even while a model is still being served — unlike
  # `q`/Esc/`/quit`, which all route through the confirm-before-quit gate
  # (dash-26). dash-20 already covers the keystroke with nothing serving;
  # this is the "will not happen" half AGENTS.md §3 asks for: with a model
  # serving, Ctrl-C must still exit on the spot rather than opening the
  # prompt dash-26 pins — both before that prompt has been triggered, and
  # (the production event loop puts the Ctrl-C arm ahead of the quit-confirm
  # arm in its match, a relationship only re-opening the dashboard and
  # triggering the prompt first can actually exercise) while it is already
  # open. `press_ctrl_c_and_wait` waits for process exit, so a quit-confirm
  # prompt intercepting the keystroke instead would time either half out, not
  # silently pass it.
  @id:dash-ctrl-c-skips-the-quit-confirm-while-serving @requires-os:linux
  Scenario: dash-32 - Ctrl-C quits immediately even while a model is being served
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user presses Ctrl-C in the dashboard
    Then the dashboard exits from the keystroke with code 130
    And the terminal is restored to the normal screen
    And the managed model is still listed as running
    When the user opens the dashboard
    Then the dashboard home view is displayed
    When the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    When the user presses Ctrl-C in the dashboard
    Then the dashboard exits from the keystroke with code 130
    And the managed model is still listed as running

  # `quit_and_wait`'s own retry loop answers "y" to any quit-confirm prompt it
  # sees (`tui_driver.rs`), so every other scenario that quits through it
  # would silently swallow a regression that opened the prompt when nothing
  # is being served — a corrupted `AppState::has_live_instance` falsely
  # reporting live would just get auto-confirmed away. This is the one
  # scenario that bypasses that helper (`the user tries to quit the
  # dashboard` sends a bare `q` and resolves nothing) and asserts the
  # negative directly: with `--demo` serving no model at all, `q` must exit
  # on the very first keystroke, with the quit-confirm prompt never opening
  # to be auto-answered.
  @id:dash-quit-skips-confirm-with-nothing-serving @requires-os:linux
  Scenario: dash-33 - Quitting with nothing serving exits immediately, without asking
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the user tries to quit the dashboard
    Then the dashboard exits immediately with no quit confirmation

  # #145 / AGENTS.md §3: the Esc-menu "Quit" row shares `request_quit` with
  # every other quit gesture (`actions.rs`'s `KeyAction::MenuActivate` arm),
  # but until now that sharing was only proven at the unit level — mutating
  # the row's own `return request_quit(state)` back to `return true` fails no
  # scenario, only unit tests (`quitting_from_the_esc_menu_opens_the_same_confirm_prompt`
  # et al). This scenario reaches the row the way a user would: Esc opens the
  # menu, and navigating to and activating "Quit" asks the same quit-confirm
  # prompt every other entry point does.
  @id:dash-esc-menu-quit-row-confirms-when-serving @requires-os:linux
  Scenario: dash-34 - Choosing Quit from the Esc menu while a model is being served asks for confirmation first
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user presses Escape
    Then the dashboard menu is displayed
    When the user selects Quit from the dashboard menu
    Then the dashboard asks whether to quit while a model is still being served
    When the user declines the quit prompt
    Then the managed model is displayed
    When the user quits the dashboard
    Then the dashboard exits successfully
    And the managed model is still listed as running

  # gpu_compact_line (the one-line-per-GPU row the Hardware/Observe GPU section
  # renders once it's too tight for the full bordered panels — see
  # `plan_gpu_rows` in hardware.rs) divided vram_used_mb/vram_total_mb by 1024
  # (binary arithmetic) but printed the result labeled "GB" (implying SI/
  # decimal units) instead of "GiB" (#673 — the same mislabeling class as #190,
  # pinned for a different formatter in automations-05). The demo session's 8
  # GPUs already force this row onto the compact layout at any terminal size
  # the other dash scenarios use, but the Observe tab nests the GPU section
  # inside a 35%-height split of the tab body, which stays too short to show
  # any GPU rows at all until the terminal is grown well past the sizes those
  # other scenarios need — hence the extra resize here.
  @id:dash-gpu-vram-uses-binary-units @requires-os:linux
  Scenario: dash-35 - The compact GPU row shows VRAM in binary units
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user grows the terminal until the GPU section shows compact rows
    Then the GPU section reports VRAM in binary units
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #693: dash-25 proves `spawn_in` threads a scenario-owned folder into the
  # real browser, but its whitespace case lives in a CHILD entry under that
  # folder (`ADOPT_SCENARIO_CHILD`), not in the `spawn_in` cwd itself — so it
  # never drives #500's `quote_display_arg` fix through the real
  # approval-preview render a user actually sees. Here the scenario's own
  # root IS the whitespace path: `spawn_in`'s cwd has a space in its own
  # name, onboarding's Adopt flow resolves its browser start from that exact
  # cwd (`std::env::current_dir()` in `activate_choice`), and choosing
  # "[ use this folder ]" stages an approval whose `--root` argument is that
  # same whitespace path. #500 already has widget-level `TestBackend`
  # snapshot coverage of the quoting in isolation
  # (`approval_snapshot_quotes_args_containing_spaces` in
  # `crates/rocm-dash-tui/tests/wave0_job_bridge.rs`); this is the missing
  # black-box proof that the real wizard renders it quoted too.
  @id:dash-onboarding-adopt-whitespace-cwd-quotes-approval-preview @requires-os:linux
  Scenario: dash-36 - Adopting a folder whose own path contains a space quotes it in the approval preview
    When the user opens the dashboard in a scenario folder whose own name has a space
    And the user opens the Observe view
    And the user opens onboarding setup
    Then the onboarding welcome screen is displayed
    When the user continues past the onboarding welcome screen
    Then the onboarding setup choices are displayed
    When the user chooses to adopt an existing folder
    Then the existing-folder browser is displayed
    When the user chooses the current folder
    Then the approval preview quotes the whitespace-containing root path
    When the user denies the adopt approval and closes onboarding setup
    And the user quits the dashboard
    Then the dashboard exits successfully

  # Exercises the hero's "no GPU telemetry" rendering (see
  # `gpu_data_unavailable`/`node_throughput_title` in
  # `crates/rocm-dash-tui/src/ui/tabs/home.rs`) with a *real* embedded daemon,
  # not `--demo` (whose fixture always has 8 GPUs and can never reach this
  # state). The runner's own hardware must not decide the outcome (a WSL host
  # with a usable GPU skips the `/dev/kfd` pre-flight, and any host whose user
  # can read `/dev/kfd` passes it), so the scenario runs on a simulated GPU-less
  # host (`ROCM_CLI_TEST_HOST_ROOT`, honoured only by the `e2e-test-hooks`
  # build): the daemon's pre-flight and WSL reachability probe follow that
  # empty root, `detect_with_binary` returns `None`, and every snapshot reports
  # zero GPUs. The other half of that state machine, the transient "pending"
  # placeholder shown before the first snapshot arrives at all, is not covered
  # here (the unit test `gpu_telemetry_pending_while_connected_but_no_snapshot_yet`
  # pins it): it closes in well under a second and there's no hook to freeze the daemon
  # mid-handshake, so asserting on it would be asserting on a race. Nothing is
  # served either, so the T/S row must read "—" too: an empty sum of rates is
  # -0.0 in Rust, which used to render as "-0".
  @id:dash-reports-no-gpu-telemetry @requires-os:linux
  Scenario: dash-37 - The hero shows placeholders, not fake zeros, when no GPU is detected
    Given a machine with no GPU
    When the user opens the dashboard
    Then the dashboard home view is displayed
    And the hero reports no GPU telemetry available
    And the hero reports no generation throughput
    When the user quits the dashboard
    Then the dashboard exits successfully

  # The Diagnose screen offers the same Doctor report the CLI prepares, and the
  # review comes first. Whether a report can be prepared is a property of the
  # machine, not of the dashboard: hardware that is not on AMD's published list,
  # an architecture that cannot be read, and a WSL host all get a refusal, and
  # only an approved architecture gets a report. So this scenario does not pin
  # which outcome this machine produces. It reads whether the CLI refused from
  # the preview, then checks the card against that: a report is offered for
  # sending exactly when the CLI printed one, and a refusal shows the CLI's own
  # explanation. The card puts that outcome first. This scenario runs at the
  # detail size that "the user opens the Observe view" selects (120x40); the
  # cramped 80x24 case is covered by the unit test in
  # `crates/rocm-dash-tui/src/ui/examine_manager.rs`.
  #
  # The scenario opens the send review with `s` and then declines it. It never
  # approves, so no mail client is ever opened from a test. What the review must
  # say before anyone can approve is checked here: the mail goes from the user's
  # own account and carries their address, stated above the report so it is on
  # screen with Approve. On a lane where the CLI refused, `s` opens nothing, and
  # that is checked instead. The approve path, and the promise that no send
  # starts before an approve, are asserted where the key sequence can be driven
  # directly: the unit tests in `crates/rocm-dash-tui/src/ui/examine_manager.rs`.
  @id:dash-doctor-report-is-reviewed-before-sending @requires-os:linux
  Scenario: dash-38 - A user reviews a Doctor report in the dashboard before anything is sent
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the Diagnose screen
    And the user prepares a Doctor report
    Then the report is displayed for review
    When the user leaves the report review
    Then the dashboard offers to send a report only if the CLI prepared one
    When the user asks to review the report for sending
    Then the review says the mail carries the user's own address before showing the report
    When the user declines the send
    And the user closes the Diagnose screen
    And the user quits the dashboard
    Then the dashboard exits successfully

  # #286: the header's warning badge counted warnings but gave no way to read
  # them, and while a GPU is reported the text is drawn nowhere else in the
  # dashboard. A recording supplies one warning next to a working GPU so the
  # scenario needs no daemon and no particular host hardware; the user reads
  # the text from the badge with `!`. The click on the badge, and its refusal
  # over an open modal, a manager overlay or focused chat input, are asserted by
  # the unit tests in `crates/rocm-dash-tui/src/app/` and `ui/header.rs`, where a
  # mouse event can be sent directly. The key needs no such gate: it is only
  # reached when nothing else owns the keyboard, which is the event loop's
  # existing arm order and is not re-tested here.
  @id:dash-warning-badge-opens-the-warning @requires-os:linux
  Scenario: dash-39 - A user reads the warning behind the header badge
    When the user opens the dashboard replaying a recording that reports a warning
    Then the header shows that one warning is reported
    When the user opens the warnings
    Then the warning text is displayed
    And the backdrop behind the popup is dimmed
    When the user presses Escape
    Then the warning text is no longer displayed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #771: the Services manager painted every row's status in the "ok" color, so
  # a stopped or failed service looked as healthy as a running one. A recording
  # supplies one service per lifecycle state, so the scenario needs no daemon
  # and no GPU. The scenario compares the colors the user sees rather than
  # naming a theme's RGB values: running, starting and stopped must all differ,
  # and stopped and failed, which are both errors, must match. A status cell
  # is read only from a row that also carries its model name, and every such
  # row must agree, because the Instances tab behind the overlay can show the
  # same words; so no layout order can hide a wrong color. The mapping from
  # every status to its tone is covered by the unit tests in
  # `crates/rocm-dash-tui/src/ui/theme.rs`.
  @id:dash-services-status-colored-by-state @requires-os:linux
  Scenario: dash-40 - The Services manager colors each service's status by its state
    When the user opens the dashboard replaying a recording with running, starting, stopped and failed services
    And the user opens the Observe view
    And the user opens the services manager
    Then the services manager is displayed
    And each service's status is colored by its state
    When the user quits the dashboard
    Then the dashboard exits successfully

  # The Home "Running" tile counts a service that is still coming up and shows
  # its stage, so a fresh serve is visible before the readiness probe passes.
  # The seeded record is the one dash-03 uses (`starting` / `loading`).
  @id:dash-home-lists-starting-service @requires-os:linux
  Scenario: dash-41 - Home counts a still-loading model as running and shows its stage
    Given a managed model is still loading
    When the user opens the dashboard
    Then the Home view counts the managed model as running and shows it as loading
    When the user quits the dashboard
    Then the dashboard exits successfully

  # ROCMAI-196: the instance detail modal's "recent throughput" panel is
  # fed from the dashboard's snapshot history. The scripted-metrics managed
  # model gives real scraped ticks, so this scenario asserts only a populated
  # row. The idle and no-data placeholders and the short-terminal collapse
  # are pinned by render tests in `ui/instance_detail.rs`.
  @id:dash-instance-detail-recent-throughput @requires-os:linux
  Scenario: dash-42 - Instance detail lists recent throughput samples for a serving model
    Given a managed model exposes scripted serving metrics
    When the user opens the dashboard
    And the user opens the Observe view
    Then positive generation throughput is displayed for the managed model
    When the user opens instance detail
    Then instance details are displayed
    And the instance detail lists recent throughput samples
    When the user quits the dashboard
    Then the dashboard exits successfully

  # The dashboard follows the managed-service registry on a timer. A pass that
  # cannot read the registry says nothing about the services in it, so it must
  # not retire the model that is on screen: the header warns that the registry
  # is not being read, and the model stays. The registry is made unreadable by
  # adding one record that cannot be opened (a link to itself), in a single step
  # that leaves the model's own record in place, so no poll of the registry can
  # see it empty or absent, and no permission setup of the runner (running as
  # root) can make it readable. A registry that reads but is empty does retire
  # a service; that contrast, the recovery path and the once-per-streak log
  # line are asserted by the daemon's own tests in
  # `crates/rocm-dash-daemon/tests/`, where the loop runs without a terminal.
  @id:dash-managed-model-survives-unreadable-registry @requires-os:linux
  Scenario: dash-43 - A managed model stays on screen while its registry cannot be read
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the managed-service registry becomes unreadable
    Then the header warns that the registry is not being read
    And the managed model stays displayed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # The same registry failure, from the other side: a service whose record can be
  # read is still added while some other record cannot be opened. The dashboard
  # reads what it can and retires nothing, so a model that is started beside a
  # stale unreadable record appears on screen (and the first model stays). The
  # daemon's own tests in `crates/rocm-dash-daemon/tests/` assert the rest of the
  # matrix: a record removed during the failure is not retired until the registry
  # reads in full, and a record that becomes unreadable is not announced again
  # when it reads again.
  @id:dash-new-model-appears-beside-unreadable-record @requires-os:linux
  Scenario: dash-44 - A newly served model appears while another record in the registry cannot be read
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the managed-service registry becomes unreadable
    And another managed model is served
    Then the other managed model is displayed
    And the managed model stays displayed
    When the user quits the dashboard
    Then the dashboard exits successfully


  @id:dash-serve-wizard-opens-collapsed @requires-os:linux
  Scenario: dash-45 - Opening the serve wizard shows only the model, Advanced settings, and Launch
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    Then the serve wizard shows only the model, Advanced settings, and Launch
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-serve-wizard-escape-cancels-edit-without-closing @requires-os:linux
  Scenario: dash-46 - Escape cancels an in-progress host edit without closing the serve wizard
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user expands the serve wizard's Advanced settings
    And the user starts editing the serve wizard's Host field
    And the user types "nope" into the serve wizard
    And the user presses Escape
    Then the serve wizard is still open with the host unchanged
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-serve-wizard-automatic-form-stages-bare-serve @requires-os:linux
  Scenario: dash-47 - An automatic serve form stages a bare serve command with an automatic port
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user types "demo-model" into the serve wizard
    And the user presses Down 2 times in the serve wizard
    And the user presses Enter in the serve wizard
    Then the serve wizard asks to approve "serve demo-model" with an automatic port
    When the user presses Escape
    Then the serve wizard approval closes and the wizard stays open
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-serve-wizard-refuses-custom-host-with-automatic-port @requires-os:linux
  Scenario: dash-48 - A custom host with an automatic port is refused in the form
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user types "demo-model" into the serve wizard
    And the user presses Down 1 times in the serve wizard
    And the user presses Enter in the serve wizard
    And the user presses Down 3 times in the serve wizard
    And the user presses Enter in the serve wizard
    And the user types "localhost" into the serve wizard
    And the user presses Enter in the serve wizard
    And the user presses Down 3 times in the serve wizard
    And the user presses Enter in the serve wizard
    Then the serve wizard refuses to launch and says "set Port to Custom"
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-serve-wizard-refuses-public-host @requires-os:linux
  Scenario: dash-49 - A public host is refused in the form with the CLI pointer
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user types "demo-model" into the serve wizard
    And the user presses Down 1 times in the serve wizard
    And the user presses Enter in the serve wizard
    And the user presses Down 3 times in the serve wizard
    And the user presses Enter in the serve wizard
    And the user types "0.0.0.0" into the serve wizard
    And the user presses Enter in the serve wizard
    And the user presses Down 3 times in the serve wizard
    And the user presses Enter in the serve wizard
    Then the serve wizard refuses to launch and says "Dash serves on loopback only"
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # #796: on an idle host the Observe CPU panel drew a few scattered dots
  # instead of a graph. Any sample whose fill rounded below one braille dot row
  # was dropped, which on an idle machine is nearly every sample. The widget
  # tests pin the dot maths; this scenario pins what the user sees, since the
  # regression was only ever visible as a picture. The recording reports 2%
  # overall and 1% per core, the idle host the demo generator never produces:
  # that generator oscillates around 28%, far above the rounding that caused
  # the bug. Entries two seconds apart, enough to outlast the scenario's waits,
  # make up the recording, a technique dash-39 introduced.
  #
  # Observe gives its CPU slot about four rows, too few for the separate
  # per-core box, so the dashboard keeps the box carrying history and folds the
  # core count into its title. Both halves of that are asserted here: the count
  # survived the dropped box, and the idle trace is a line rather than a gap.
  @id:dash-idle-cpu-graph-is-continuous @requires-os:linux
  Scenario: dash-50 - The CPU graph stays a line when the host is idle
    When the user opens the dashboard replaying an idle host
    When the user opens the Observe view
    Then the CPU graph is drawn as a continuous line
    And the CPU box reports the host's core count
    When the user quits the dashboard
    Then the dashboard exits successfully

  # The other half of #796's layout change. dash-50 replays a 64-core host,
  # which leaves the slot too narrow to split, so the per-core box is dropped
  # and nothing there exercises the side-by-side layout.
  #
  # The core count decides this, not the terminal: the split wants two columns
  # per core on each half, and widening does not help, because Observe grows
  # side docks past a certain width and its centre column comes out *narrower*
  # than at the detail geometry. So this replays a 16-core host at the same
  # geometry dash-50 uses.
  @id:dash-cpu-boxes-side-by-side @requires-os:linux
  Scenario: dash-51 - A modest core count puts the CPU graph beside the per-core strip
    When the user opens the dashboard replaying an idle 16-core host
    When the user opens the Observe view
    Then the CPU graph and the per-core strip sit side by side
    When the user quits the dashboard
    Then the dashboard exits successfully

  # Real engine acceptance: the protocol fixtures of dash-53/54 prove neither
  # GPU inference nor an engine install. The "managed runtime installed"
  # wording is also pinned before merge by the unit tests in
  # crates/rocm-dash-tui/src/ui/tabs/pane.rs that check that string, such as
  # `lemonade_line_glyph_is_check_only_when_installed`.
  @id:dash-lemonade-managed-inference-journey @requires-os:linux @requires-gpu @requires-engine:lemonade
  Scenario: dash-52 - A real managed Lemonade GPU model responds to inference and appears in the dashboard
    Given a managed runtime is active
    And the dashboard watches only managed services
    And a GGUF model is being served on lemonade
    Then the model responds to inference requests
    When the user opens the dashboard
    And the user opens the Observe view
    Then the real managed Lemonade model is displayed
    When the user opens instance detail
    Then the managed model's instance detail shows it ready on the port it was served on
    When the user closes instance detail
    And the user selects engine status in the Serving view
    Then Lemonade is shown as a managed runtime installation
    When the user quits the dashboard
    Then the dashboard exits successfully
    And the model responds to inference requests

  # The external Lemonade server is an in-process fixture thread the dashboard
  # cannot stop, so its request log (only a `GET` of health or stats allowed) is
  # what catches a load, unload or stop sent to a server ROCm CLI does not own.
  # These two scenarios turn Lemonade discovery on with their own port
  # (`configure_lemonade_discovery` in dash_steps.rs); every other dash scenario
  # turns it off, and the unset-key default is left to
  # `dashboard_daemon_defaults_enable_local_lemonade_discovery` in
  # crates/rocm-core/src/config.rs (the serde default) and
  # `lemonade_discovery_defaults_and_overrides_reach_daemon` in apps/rocm/src/dash.rs.
  @id:dash-lemonade-external-protocol-discovery @requires-os:linux
  Scenario: dash-53 - External Lemonade protocol discovery displays every loaded model without adopting the service
    Given an external Lemonade server has two models loaded
    When the user opens the dashboard
    And the user opens the Observe view
    Then both loaded models are displayed with throughput shown as unknown
    When the user opens the managed services overlay
    Then the Services overlay has no managed servers
    When the user attempts to stop and restart the external models
    Then the Services overlay closes without an approval prompt or job
    And both loaded models are still displayed
    And the external server received no lifecycle request and no managed record exists
    When the user selects engine status in the Serving view
    Then Lemonade is shown as externally running without a managed installation
    When the user quits the dashboard
    Then the dashboard exits successfully
    And the external server received no lifecycle request and no managed record exists

  @id:dash-lemonade-external-protocol-transitions @requires-os:linux
  Scenario: dash-54 - External Lemonade protocol models disappear on unload, return on reload, and disappear again when the server stops responding
    Given an external Lemonade server has two models loaded
    When the user opens the dashboard
    And the user opens the Observe view
    Then both loaded models are displayed with throughput shown as unknown
    When the external Lemonade server unloads its second model
    Then only the first model is displayed, with its throughput
    When the external Lemonade server unloads every model
    Then no loaded model is displayed and none are reported as discovered
    When the external Lemonade server loads both models again
    Then both loaded models are displayed with throughput shown as unknown
    And the external server received no lifecycle request and no managed record exists
    When the external Lemonade server stops responding
    Then no loaded model is displayed and none are reported as discovered
    When the user selects engine status in the Serving view
    Then Lemonade returns to the managed installation status without external availability

  # ROCMAI-1042: on a short terminal the Esc menu drew its bordered modal and
  # nothing inside it — the wordmark plus all three rows did not fit, and the
  # only guard was all-or-nothing. The selection stayed live behind the empty
  # box, so ↑/↓ and Enter still worked on rows nobody could see.
  #
  # dash-34 already opens this menu, but only at the default geometry, where
  # the logo layout fits and the bug is invisible. The unit sweep beside
  # `ui/menu.rs` covers every height against the layout functions; this is the
  # one place the real event loop, the real SIGWINCH resize and the real
  # terminal are in the picture, which is where the empty box was actually
  # seen.
  #
  # The box at this size holds two of the three rows, so what is asserted is
  # the SELECTED row — drawn with its cursor and its whole label, before and
  # after a move. That covers both halves of the fix: the fallback draws
  # instead of returning, and its width floor keeps what it draws legible.
  @id:dash-esc-menu-survives-a-short-terminal @requires-os:linux
  Scenario: dash-55 - The Esc menu still shows its selected action on a terminal too short for the logo
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    When the user shrinks the terminal below the Esc menu's logo layout
    And the user presses Escape
    Then the dashboard menu shows Options as the selected action
    When the user moves the dashboard menu selection down
    Then the dashboard menu shows Help as the selected action
    When the user presses Escape
    Then the dashboard menu is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # Every live dashboard of a user shares one telemetry socket, and the daemon
  # behind it runs inside whichever dashboard got there first. Closing that
  # dashboard used to strand every other open one on "disconnected" until it
  # was restarted; now a dashboard that is still open takes the daemon over
  # and reconnects. Runs on the same simulated GPU-less host as dash-37, so
  # the outcome does not depend on the runner's hardware. Unix only: there is
  # no daemon socket on Windows.
  @id:dash-second-session-survives-first-closing @requires-os:linux
  Scenario: dash-56 - Closing one dashboard leaves another open dashboard connected
    Given a machine with no GPU
    When the user opens the dashboard
    Then the dashboard is connected to its telemetry daemon
    When the user opens a second dashboard
    Then the second dashboard is connected to its telemetry daemon
    When the user quits the first dashboard
    Then the first dashboard exits successfully
    And the second dashboard is connected to its telemetry daemon again

  # A dashboard whose telemetry daemon cannot start says so once it closes,
  # on the terminal it gives back, rather than inside the dashboard where the
  # message would be drawn over. Something that is not a socket at the socket
  # path is one such case: the daemon refuses to replace it, and the dashboard
  # must say which path and why, and leave it alone. Same simulated GPU-less
  # host as dash-37; Unix only, as there is no daemon socket on Windows.
  @id:dash-reports-unusable-telemetry-socket-on-exit @requires-os:linux
  Scenario: dash-57 - A dashboard whose telemetry daemon could not start says why after it closes
    Given a machine with no GPU
    And a file that is not a socket sits where the dashboard's telemetry socket goes
    When the user opens the dashboard
    And the user quits the dashboard
    Then the dashboard exits successfully
    And the dashboard reports that its telemetry daemon could not use that file
    And that file is left in place

  # A daemon that takes over from one that stopped reads the benchmark results
  # file from the start and sends a dashboard that connects to it every row
  # again, so a dashboard that stays open through the hand-off must not add
  # those rows to the ones it already lists. Same simulated GPU-less host as
  # dash-37; Unix only, as there is no daemon socket on Windows.
  @id:dash-handoff-lists-each-benchmark-result-once @requires-os:linux
  Scenario: dash-58 - A dashboard that stays open through a hand-off lists each benchmark result once
    Given a machine with no GPU
    And two benchmark results have been recorded
    When the user opens the dashboard
    Then the dashboard is connected to its telemetry daemon
    When the user opens a second dashboard
    And the user opens the Observe view of the second dashboard
    Then the second dashboard lists each recorded benchmark result once
    When the user quits the first dashboard
    Then the first dashboard exits successfully
    And the second dashboard is connected to its telemetry daemon again
    And the second dashboard still lists each recorded benchmark result once

  # A daemon that served and then stopped for good is reported as having
  # stopped serving, not as unable to start. Its socket's directory becoming
  # unreadable is one way: the daemon can no longer check that the path is its
  # own and gives it up, and no client can reach it any more. A directory
  # permission does not bind root, so `@requires-dir-permissions` skips this
  # where the suite runs as root. Same simulated GPU-less host as dash-37.
  @id:dash-reports-telemetry-daemon-that-stopped-serving @requires-os:linux @requires-dir-permissions
  Scenario: dash-59 - A dashboard whose telemetry daemon stopped serving says so after it closes
    Given a machine with no GPU
    When the user opens the dashboard
    Then the dashboard is connected to its telemetry daemon
    When the folder holding the dashboard's telemetry socket stops being readable
    And the dashboard stays open until its telemetry daemon stops serving
    Then the dashboard shows it is disconnected from its telemetry daemon
    When the user quits the dashboard
    Then the dashboard exits successfully
    And the dashboard reports that its telemetry daemon stopped serving

  # The same report when the dashboard is ended with Ctrl-C instead of quit.
  # A typed Ctrl-C, like a SIGINT or SIGTERM, ends the process inside the
  # dashboard, so nothing after it in `rocm dash` runs; the report is printed
  # from that exit path instead, once the terminal is restored. Same setup as
  # dash-57; the dashboard is drawn (and so in raw mode, where Ctrl-C is a key)
  # before the keystroke is sent.
  @id:dash-reports-unusable-telemetry-socket-on-ctrl-c @requires-os:linux
  Scenario: dash-60 - A dashboard ended with Ctrl-C still says why its telemetry daemon could not start
    Given a machine with no GPU
    And a file that is not a socket sits where the dashboard's telemetry socket goes
    When the user opens the dashboard
    Then the dashboard shows it is disconnected from its telemetry daemon
    When the user presses Ctrl-C in the dashboard
    Then the dashboard exits from the keystroke with code 130
    And the dashboard reports that its telemetry daemon could not use that file
    And that file is left in place

  # The same report when the dashboard is ended by a SIGTERM (a supervisor
  # stopping it): the signal watcher ends the process inside the dashboard and
  # prints the report from there, as for dash-60. Same setup as dash-57.
  @id:dash-reports-unusable-telemetry-socket-on-sigterm @requires-os:linux
  Scenario: dash-61 - A dashboard ended by a SIGTERM still says why its telemetry daemon could not start
    Given a machine with no GPU
    And a file that is not a socket sits where the dashboard's telemetry socket goes
    When the user opens the dashboard
    Then the dashboard shows it is disconnected from its telemetry daemon
    When the dashboard receives a SIGTERM
    Then the dashboard exits from the signal with code 143
    And the dashboard reports that its telemetry daemon could not use that file
    And that file is left in place

  # The same for an externally delivered SIGINT (`kill -INT`), which takes the
  # signal watcher's path, not the typed Ctrl-C of dash-60. Same setup as
  # dash-57.
  @id:dash-reports-unusable-telemetry-socket-on-sigint @requires-os:linux
  Scenario: dash-62 - A dashboard ended by a SIGINT still says why its telemetry daemon could not start
    Given a machine with no GPU
    And a file that is not a socket sits where the dashboard's telemetry socket goes
    When the user opens the dashboard
    Then the dashboard shows it is disconnected from its telemetry daemon
    When the dashboard receives a SIGINT
    Then the dashboard exits from the signal with code 130
    And the dashboard reports that its telemetry daemon could not use that file
    And that file is left in place

  # The launcher's "Serve a model" row opens a FOCUSED HOST — the serve form as
  # the only thing in a window with no tab shell and no background
  # (`run_focused`, `app/focus.rs`), which is a different route from every
  # dash-45..dash-49 scenario above: those all open the full dashboard with
  # demo data and reach the same form through the Observe tab's `w`. Nothing
  # covered the launcher route, so the focused host's own close policy — the
  # `q`/Esc gate in `focused_close_key_blocked` and the
  # `focused_should_exit` ejection that hands control back to the menu — was
  # only ever asserted by unit tests against the helpers.
  #
  # KNOWN GAP, and it is a real one rather than a covered case: this scenario
  # does NOT reach the half of that policy that only shows up while a launch
  # job is actually RUNNING in the console (Esc raising the leave
  # confirmation, and approving it stopping the launch). It opens the form and
  # backs straight out, so it passes whether or not that behaviour works.
  # Reaching a running console means really spawning `rocm serve`, which on
  # the no-GPU lane this scenario runs on is refused in well under a second
  # (`serve-13`), so the console would already be terminal by the time a
  # keystroke landed — and no step in this harness drives a launch through
  # the wizard's console even on the GPU lane (dash-52 serves its model from
  # a fixture, not from the form). So no lane, gated or not, can currently
  # drive it. AGENTS.md's e2e rule lists three ways out — an existing
  # scenario, a gated lane, or a purely internal change — and none of them is
  # this one, so the rule is left UNDISCHARGED rather than satisfied. The
  # behaviour is covered a level down, in `ui/serve_wizard.rs`'s
  # `focused_host_leave_says_it_stops_the_launch_and_actually_stops_it`, which
  # asserts the rendered wording and the job's fate in one test — which that
  # same rule says is not a substitute. Closing this needs harness work to
  # drive a launch through the form on a GPU lane.
  #
  # What is asserted here is the route and the window it opens in: the form
  # arrives with the focused host's own "Esc  back to menu" footer (drawn by
  # `ui::draw_focused`, which the full dashboard never draws), and Esc at the
  # form's root really does return to the front door rather than quitting the
  # process.
  @id:dash-launcher-serve-row-opens-a-focused-window @requires-os:linux
  Scenario: dash-63 - Serving a model from the launcher opens the form in its own window and Escape returns to the menu
    When the user opens the launcher
    And the user chooses to serve a model from the launcher
    Then the serve form is shown in a window that offers the way back to the menu
    When the user presses Escape
    Then the launcher front door is displayed
    When the user quits the launcher
    Then the launcher exits successfully


  # ROCMAI-1050: at a short window height the prompt painted the
  # "<model> — stop it first:" bullet and cut the command on the line directly
  # beneath it, with nothing on screen saying anything had been dropped — the
  # dashboard named a remedy it did not show. `dash-26` pins the same
  # assertion at the default geometry; this is the short-window case, which is
  # where the line was actually lost.
  @id:dash-quit-confirm-survives-a-short-terminal @requires-os:linux
  Scenario: dash-64 - The quit prompt still shows the stop command on a short terminal
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user shrinks the terminal to a short window
    And the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    And the quit prompt shows the real stop command for the managed model
    When the user declines the quit prompt
    And the user quits the dashboard
    Then the dashboard exits successfully
    And the managed model is still listed as running

  # ROCMAI-1050's other half, and the one dash-64 cannot reach. Growing the
  # popup only fixes the bodies that now fit; a body that still does not fit
  # must SAY so and name the keys that move it, or a silent cut is
  # indistinguishable from the original bug — the dashboard naming a remedy it
  # does not show. Two served models at twelve rows is past what even the grown
  # popup holds, so this is the overflow case on real geometry rather than a
  # fabricated one. The unit test
  # `a_body_that_still_overflows_says_so_and_names_the_keys`
  # pins the same rule against a synthetic body; this proves a user can actually
  # reach it.
  @id:dash-quit-confirm-overflow-names-its-keys @requires-os:linux
  Scenario: dash-65 - A quit prompt too tall for the window says so and names the keys that scroll it
    Given a running managed model is available locally
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When another managed model is served
    Then the other managed model is displayed
    When the user shrinks the terminal to a short window
    And the user tries to quit the dashboard
    Then the dashboard asks whether to quit while a model is still being served
    And the quit prompt says there is more to read and names the keys that scroll it
    When the user declines the quit prompt
    And the user quits the dashboard

  # ROCMAI-1288: with Caps Lock on, the terminal sends the uppercase letter, and
  # the letter shortcuts matched only the lowercase one, so `S` did not open the
  # services manager and `Q` did not quit. A PTY cannot toggle Caps Lock; the
  # steps send the uppercase byte, which is what the terminal delivers with it on.
  @id:dash-caps-lock-letter-shortcuts @requires-os:linux
  Scenario: dash-66 - Letter shortcuts still work with Caps Lock on
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the services manager with Caps Lock on
    Then the services manager is displayed
    When the user presses Escape
    Then the services manager is closed
    When the user quits the dashboard with Caps Lock on
    Then the dashboard exits successfully

  # ROCMAI-1476: Activity uses the shared console, so a bounded snapshot that
  # overflows the terminal should open at its last line and still scroll back.
  @id:dash-dialog-follows-newest-output @requires-os:linux
  Scenario: dash-67 - A dialog streaming a job's output opens at the newest output, not the oldest
    Given recorded command logs with more output than a dialog window can show
    When the user opens the dashboard
    And the user opens the Observe view
    And the user opens the logs dialog
    And the user shrinks the terminal so the dialog cannot show everything
    Then the dialog is showing the end of the output rather than its beginning
    When the user scrolls the dialog back to the beginning
    Then the dialog is showing the beginning of the output
    When the user scrolls the dialog to the end
    Then the dialog is showing the end of the output rather than its beginning
    When the user quits the dashboard
    Then the dashboard exits successfully

  # ROCMAI-1546: the serve wizard offered every catalogued model and every
  # engine on every host, so on native Windows it presented vLLM-only models
  # and the vLLM/AIM engines that `rocm serve` then refused. The marking itself
  # is only visible on a host missing an adapter, which no lane can run: that
  # is the Windows lane, where `rocm dash` does not start (the Observe tab never
  # appears and the suite hangs until the job is killed; `@requires-os:windows`
  # scenarios for this were run once in #1239 and removed). ROCMAI-949, the
  # dash exiting silently on Windows, has to land before they can come back;
  # until then the Windows behaviour rests on the host-parameterised unit tests
  # in apps/rocm/src/dash.rs (`native_windows_marks_the_vllm_only_recipes_and_no_others`).
  # So what is checked here is the other direction: a gate
  # that fired unconditionally would mark something on a host where every
  # engine runs, and this catches that.
  @id:dash-serve-wizard-marks-nothing-where-every-engine-runs @requires-os:linux
  Scenario: dash-68 - Nothing is marked where every engine has an adapter
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user opens the model list
    Then the model list marks nothing as unavailable
    And the model list offers "Qwen/Qwen3.6-27B" normally
    When the user presses Escape
    Then the model list closes and the serve wizard stays open
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # Pins the key sequence the Engine field's gate depends on: cycling right
  # twice lands on vLLM and five Downs reach Launch. On a host with every
  # adapter that must stage the launch, so an off-by-one in either walk shows
  # up here rather than being mistaken for a refusal on a host that gates vLLM.
  @id:dash-serve-wizard-stages-a-launch-where-the-engine-runs @requires-os:linux
  Scenario: dash-69 - The same keys stage a vLLM launch where vLLM has an adapter
    When the user opens the dashboard with demo data
    And the user opens the Observe view
    And the user opens the serve wizard
    And the user types "demo-model" into the serve wizard
    And the user expands the serve wizard's Advanced settings
    And the user presses Down 1 times in the serve wizard
    And the user presses Right 2 times in the serve wizard
    And the user presses Down 5 times in the serve wizard
    And the user presses Enter in the serve wizard
    Then the serve wizard stages a launch on "vllm"
    When the user presses Escape
    Then the serve wizard approval closes and the wizard stays open
    When the user presses Escape
    Then the serve wizard is closed
    When the user quits the dashboard
    Then the dashboard exits successfully

  # ROCMAI-405: `m` must change the terminal's REAL mouse-tracking mode, not
  # merely the footer's claim about it. The direction of the write (does `m`
  # enable when it should disable) is already pinned by a unit test
  # (`apply_mouse_capture_dispatch_writes_the_direction_it_reports`); what
  # only a real PTY can check is the rest of the wiring that test cannot
  # reach — the keystroke actually being read by the real event loop, its
  # drain actually running, and the bytes actually landing on a real stdout
  # that a real terminal parses — using `vt100` (the PTY emulator this suite
  # already drives), which tracks the three mode-setting DEC private modes
  # `rocm dash` writes into its own `Screen`.
  #
  # The footer label is asserted alongside the tracking mode at each step, so
  # the two are checked against each other on a real terminal rather than only
  # in separate in-process tests: a footer that said "mouse" over a released
  # terminal, or the reverse, fails here.
  @id:dash-mouse-capture-toggle-changes-the-real-terminal-mode @requires-os:linux
  Scenario: dash-70 - Releasing and restoring mouse capture changes the terminal's real tracking mode
    When the user opens the dashboard with demo data
    Then the dashboard home view is displayed
    And the terminal's mouse-tracking mode is on
    And the footer says mouse capture is on
    When the user toggles mouse capture
    Then the terminal's mouse-tracking mode is off
    And the footer says mouse capture is off
    When the user toggles mouse capture
    Then the terminal's mouse-tracking mode is on
    And the footer says mouse capture is on
    When the user quits the dashboard
    Then the dashboard exits successfully

  @id:dash-activity-snapshot @requires-os:linux
  Scenario: dash-71 - Logs opens and searches recent activity and highlights the focused pane
    Given recorded command logs with more output than a dialog window can show
    And a running managed model is available locally
    And the dashboard uses colored output
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the Logs tab with its number key
    Then recent activity appears without opening a source
    When the user searches recent activity for needle
    Then only the matching activity line is displayed
    When the user opens the activity log info
    Then activity info shows the query, sample size, and locations
    When the user closes the activity log info and presses Escape again
    Then the unfiltered activity snapshot returns
    When the user presses Escape again and moves down a source
    Then the managed service is selected in Sources
    When the user presses Down in Sources
    Then the activity snapshot and its selected source are displayed
    When the user presses Up in Sources
    Then the managed service is selected in Sources

  @id:dash-serving-live-logs @requires-os:linux
  Scenario: dash-72 - Serving Logs follows the selected managed service
    Given a running managed model is available locally
    And the managed model has a saved log line
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the Logs tab with its number key
    Then the Logs tab shows its sources
    When the user opens Logs from the Serving actions
    And the user opens the selected service log
    Then the saved service log line is displayed under a compact header
    When the user opens the service log info
    Then the service info shows its metadata and log locations
    When the user closes the service log info
    And the service writes another log line
    Then the new service log line appears in the dashboard

  @id:dash-logs-mouse-controls @requires-os:linux
  Scenario: dash-73 - Logs opens sources and info and scrolls output with the mouse
    Given recorded command logs with more output than a dialog window can show
    And a running managed model is available locally
    And the managed model has enough log lines to scroll
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the Logs tab with its number key
    Then the Logs tab shows its sources
    When the user clicks "e2e-mock" in Logs
    Then the saved service log line is displayed under a compact header
    When the user scrolls up over "▸ e2e-mock" in Logs
    Then the activity source is selected while the service output stays visible
    When the user scrolls up over "▸ ROCm activity" in Logs
    Then the managed service is selected in Sources
    When the user scrolls down over "▸ e2e-mock" in Logs
    Then the activity source is selected while the service output stays visible
    When the user clicks "i open info" in Logs
    Then the service info shows its metadata and log locations
    When the user clicks "Esc close info" in Logs
    Then the saved service log line is displayed under a compact header
    When the user scrolls up over "Service booted" in Logs
    Then the service log shows older lines and following is paused
    When the user scrolls down over "(Paused)" in Logs
    Then the saved service log line is displayed under a compact header
    When the user clicks "ROCm activity" in Logs
    Then the activity snapshot and its selected source are displayed

  @id:dash-logs-copy-line @requires-os:linux
  Scenario: dash-74 - Logs colors severity labels and copies the full selected line
    Given a running managed model is available locally
    And the managed model has log lines with severity and an off-screen suffix
    And a CLI lifecycle warning has been saved
    And the dashboard uses colored output
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the Logs tab with its number key
    Then the Logs tab shows its sources
    And the lifecycle warning has a distinct level color in activity
    When the user clicks "e2e-mock" in Logs
    Then only the service severity labels are colored
    When the user selects a log line with Up
    Then the service log is paused with a copy hint
    When the user presses Enter in the log output
    Then the clipboard receives the full error line
    When the user selects a log line with Up
    And the user presses Enter in the log output
    Then the clipboard receives the warning line
    When the user selects a log line with Up
    And the user presses Enter in the log output
    Then the empty line leaves the clipboard unchanged
    When the user presses End in the log output
    Then the service log resumes following

  @id:dash-service-log-search @requires-os:linux
  Scenario: dash-75 - Service log search filters the live stream and copies a matching row
    Given a running managed model is available locally
    And the managed model has matching and nonmatching log lines
    When the user opens the dashboard
    And the user opens the Observe view
    Then the managed model is displayed
    When the user opens the Logs tab with its number key
    Then the Logs tab shows its sources
    When the user clicks "e2e-mock" in Logs
    Then the service search fixture lines are visible
    When the user searches service output for "alpha"
    Then the live service log shows only matching lines
    When the service writes a matching and a nonmatching log line
    Then the live service search includes the new matching line
    When the user selects a log line with Up
    And the user selects a log line with Up
    And the user presses Enter in the log output
    Then the clipboard receives the earlier matching service line
    When the user presses Escape
    Then the service filter remains active after the selection clears
    When the user presses Escape
    Then clearing the service search restores all lines
    When the user searches service output for "missing"
    Then the service search has no matches and is still following
    When the service writes a line containing the missing term
    Then the service search shows the new matching line
