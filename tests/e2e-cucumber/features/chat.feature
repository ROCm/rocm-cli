Feature: Chat and endpoint detection

  @id:chat-served-model-discoverable
  Scenario: chat-01 - A served model is discoverable through the services list
    Given a model is being served
    And the model is registered with the CLI
    When the user checks for running services
    Then the served model is listed

  # Driven through the interactive TUI (a pseudo-terminal): the privacy notice
  # lives on the chat consent gate, which only the real terminal path renders.
  # The model is registered so the CLI discovers it on its OS-assigned port and
  # offers it — the notice must precede any request. (Previously an
  # untestable-black-box gap.)
  @id:chat-privacy-notice-accurate @requires-os:linux
  Scenario: chat-02 - The privacy notice is shown before using a local endpoint
    Given a model is being served locally
    And the model is registered with the CLI
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    And the privacy notice is shown before any message is sent
    When the user quits interactive chat
    Then interactive chat exits successfully

  @id:chat-managed-model-interactive @requires-os:linux
  Scenario: chat-03 - Interactive chat uses a running managed model
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the user sends a message to the managed model
    Then the managed model's response is displayed
    And the mock received the typed prompt
    When the user quits interactive chat
    Then interactive chat exits successfully

  # The reported defect was not a bad model, it was a blind one: the dashboard
  # assistant was never told which machine it was answering for, so it answered
  # platform questions from pretraining ("ROCm is not compatible with Windows").
  # Asserts what the CLI sends, not what the model replies — a 4B model's wording
  # is not deterministic, but what it is told is entirely ours.
  @id:chat-assistant-is-told-which-machine-it-is-on @requires-os:linux
  Scenario: chat-04 - The assistant is told what machine it is running on
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the user sends a message to the managed model
    Then the assistant is told which operating system this machine runs
    And the assistant is told which GPU this machine has
    When the user quits interactive chat
    Then interactive chat exits successfully

  @id:chat-endpoint-shown-in-services
  Scenario: chat-05 - A served model's endpoint is shown in the services list
    Given a model is being served
    And the model is registered with the CLI
    When the user lists running services
    Then the served model endpoint is listed

  # Runs on every lane: `a model with tool calling enabled is served in the
  # background` does a real `rocm serve` on a GPU host, and is backed by
  # MockServer where `HostCapability::backs_background_model_with_mock` holds
  # (no GPU, or the lane's engine not applicable). The
  # assertion (a tools-bearing request is accepted) is engine-agnostic, so no GPU
  # is required — dropping @requires-gpu gives this per-PR mock-lane coverage.
  # "Tool calling enabled" is what makes a real vLLM serve able to accept the
  # request at all: vLLM answers HTTP 400 to tools unless it was launched with a
  # tool-call parser, and the host's model has no catalog recipe to supply one,
  # so the step passes `--tool-call-parser` (docs/vllm.md, "Tool calling").
  @id:chat-tool-definitions-accepted
  Scenario: chat-06 - Chat requests that include tool definitions are accepted
    Given a managed runtime is active
    And a model with tool calling enabled is served in the background
    When a chat request with tool definitions is sent
    Then the chat response is successful

  # Runs on every lane (see chat-06): real serve on a GPU host, MockServer where
  # the background model is mock-backed. Asserts only that a served model returns a non-empty
  # reply, which is engine-agnostic — real generation is covered by the
  # @requires-gpu serve-*-inference scenarios.
  @id:chat-end-to-end-local-model
  Scenario: chat-07 - End-to-end chat through a locally served model
    Given a managed runtime is active
    And a model is served in the background
    And the served model has been detected
    When the user sends a chat message
    Then the chat response is successful
    And the response contains a model-generated reply

  # Exercises the `rocm chat` CLI itself (one-shot `--prompt` via the local
  # provider), not just the model endpoint over HTTP — so the command surface
  # reports `rocm chat` as covered. Runs on mock (no GPU): the local provider
  # resolves the planted managed-service record and talks to the mock server.
  @id:chat-cli-oneshot-prompt
  Scenario: chat-08 - The chat CLI answers a one-shot prompt against a local server
    Given a model is being served
    And the model is registered with the CLI
    When the user sends a one-shot chat prompt through the CLI
    Then the CLI prints the assistant's reply

  # `rocm chat --help` documents `echo "…" | rocm chat` — the prompt is read
  # from stdin when `--prompt` is omitted. This drives that path (piped stdin,
  # no `--prompt`) and asserts the assistant reply is produced, proving stdin is
  # consumed and routed through the same send path as `--prompt`. The piped text
  # is indented and trailing-spaced, so the second assertion also proves it
  # reaches the model unaltered apart from the newline the shell appends —
  # indentation is meaningful to a model and must not be trimmed away.
  @id:chat-cli-stdin-prompt
  Scenario: chat-09 - The chat CLI reads a one-shot prompt from stdin
    Given a model is being served
    And the model is registered with the CLI
    When the user pipes a one-shot chat prompt through the CLI
    Then the CLI prints the assistant's reply
    And the model receives the piped prompt with its whitespace intact

  # A request the CLI cannot plan on its own is handed to the configured local
  # planning assistant, whose answers are not the same twice. Asking twice would
  # let the plan the user reads and the plan that gets acted on come from two
  # different answers, so the assistant must be asked exactly once and the plan
  # shown must be its answer. The assistant here answers differently each time
  # it is asked, which is what makes a second ask visible. `--yes` never runs a
  # plan the assistant produced, so what this scenario can show about "acted on"
  # is that the request is refused with nothing executed; the comparison of the
  # plan shown with the action reported is chat-12, and the `--yes` path's own
  # reuse of the rendered plan is covered by the unit tests
  # `freeform_plan_dedup_prevents_provider_assisted_divergence` and
  # `freeform_execution_reuses_the_rendered_plan_without_rebuilding`.
  @id:chat-freeform-yes-plans-once
  Scenario: chat-10 - A vague request approved with --yes consults the planning assistant once
    Given a local planning assistant that suggests a different plan each time it is asked
    When the user approves a vague natural-language request with --yes
    Then the planning assistant was asked exactly once
    And the plan shown is the one the planning assistant gave
    And the request is refused rather than run without review

  # The same guarantee through the other path that plans a request: the chat
  # assistant asking for it to be planned. The chat only reports that the plan
  # was made, so the count of requests is what shows it was made once.
  @id:chat-assistant-plan-tool-plans-once
  Scenario: chat-11 - Asking the chat assistant to plan a vague request consults the planning assistant once
    Given a local chat assistant that hands a vague request to the planning assistant, which suggests a different plan each time it is asked
    When the user asks the chat assistant in one-shot chat for help with a vague request
    Then the planning assistant was asked exactly once
    And the chat reports that the request was planned

  # The plan a tool-using client is shown and the action it is told would run
  # next both come out of the same reply, so they can be compared: planning the
  # request twice would let the text describe one answer and the action carry
  # the other. Both must be the planning assistant's first answer, and the
  # action must say it came from the assistant.
  @id:chat-plan-tool-text-matches-action
  Scenario: chat-12 - A client asking for a vague request to be planned gets the same plan as text and as action
    Given a local planning assistant that suggests a different plan each time it is asked
    When a tool-using client asks the CLI to plan a vague request
    Then the planning assistant was asked exactly once
    And the plan text returned is the one the planning assistant gave
    And the action returned is the one the planning assistant gave

  # A `serve` the planning assistant proposes is held to the same four rules as
  # one the chat assistant proposes: no CPU device, no public bind, loopback host
  # only, and managed serving. The CLI does not show an unsafe plan from the
  # assistant, it falls back to its own plan and says why, and nothing is run.
  # The message is asserted with the plan shown, which is the behavior it
  # describes: the assistant's serve names a model the CLI's own plan never
  # would, so that model must not appear anywhere in the output.
  @id:chat-planning-assistant-cpu-serve-refused
  Scenario: chat-13 - A plan that serves on the CPU is refused, not shown
    Given a local planning assistant that suggests serving a model with "--device cpu --managed"
    When the user asks the CLI to plan a vague request
    Then the planning assistant was asked exactly once
    And the CLI plans the request itself and says the planning assistant's plan "cannot request CPU execution; ROCm GPU execution is required"

  @id:chat-planning-assistant-public-bind-serve-refused
  Scenario: chat-14 - A plan that binds the server publicly is refused, not shown
    Given a local planning assistant that suggests serving a model with "--allow-public-bind --managed"
    When the user asks the CLI to plan a vague request
    Then the planning assistant was asked exactly once
    And the CLI plans the request itself and says the planning assistant's plan "cannot request public network binding"

  @id:chat-planning-assistant-non-local-host-serve-refused
  Scenario: chat-15 - A plan that binds a non-local host is refused, not shown
    Given a local planning assistant that suggests serving a model with "--host 0.0.0.0 --managed"
    When the user asks the CLI to plan a vague request
    Then the planning assistant was asked exactly once
    And the CLI plans the request itself and says the planning assistant's plan "cannot request non-local host `0.0.0.0`"

  @id:chat-planning-assistant-unmanaged-serve-refused
  Scenario: chat-16 - A plan that serves in the foreground is refused, not shown
    Given a local planning assistant that suggests serving a model with "--foreground"
    When the user asks the CLI to plan a vague request
    Then the planning assistant was asked exactly once
    And the CLI plans the request itself and says the planning assistant's plan "must request managed serving with --managed"

  # The approval card is the user's only say over what an assistant tool call
  # does, so the card and the command its approval runs must be the same one.
  # A tool call carrying a second set of arguments nested inside the first is
  # ambiguous about which it means: it is refused before any card is shown,
  # and the model is told why, instead of showing one command and running the
  # other.
  @id:chat-ambiguous-tool-call-refused-before-approval @requires-os:linux
  Scenario: chat-17 - A tool call carrying two sets of arguments is refused before any approval prompt
    Given a running managed model answers a request to start a server with a tool call carrying two sets of arguments
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the user asks the managed model to start a model server
    Then the model is told the tool call was refused
    And no tool approval prompt is displayed
    When the user quits interactive chat
    Then interactive chat exits successfully

  # `rocm mcp-call` is how a tool-using client runs a ROCm tool directly. A
  # client may hand over the tool-call request it was given whole, with the
  # tool's name beside its arguments; the CLI then runs the tool that request
  # names, with the arguments inside it.
  @id:chat-mcp-call-runs-a-whole-tool-call-request
  Scenario: chat-18 - A whole tool-call request handed to the CLI runs the tool it names
    When a tool-using client hands the CLI a whole tool-call request to check a path that exists
    Then the tool reports that path as an existing directory

  # The same refusal as chat-17, on the direct path: a request holding a
  # second set of arguments nested beside the first is refused rather than
  # run with either set.
  @id:chat-mcp-call-refuses-two-sets-of-arguments
  Scenario: chat-19 - A direct tool request carrying two sets of arguments is refused and runs nothing
    When a tool-using client asks the CLI to check a path with a second set of arguments nested inside the first
    Then the CLI refuses the request for its nested arguments
    And no tool result is printed

  # PR #1041 pointed the chat `model` tool at the curated `rocm model` listing
  # instead of the 58k-token `--verbose` dump, which was right: the dump was
  # more than a locally served model's whole context. The deterministic "ROCm
  # CLI summary" block was gated on a string only the dump printed, so it
  # silently stopped appearing for model questions — and the curated listing is
  # grouped by hardware target and names only large models, so on a small GPU
  # the answer named nothing that fits. The block names the ~4 GiB local
  # assistant by name, and this drives the real `rocm chat` turn end to end:
  # the CLI's own fallback runs the model tool, so a regression in either the
  # tool's renderer or the summary's gate shows up here. The same turn must also
  # list the check it ran under "ROCm checks used": the live assistant's chat-40
  # cannot say so, since its model chooses whether to ask for a tool.
  @id:chat-model-question-shows-the-rocm-cli-summary
  Scenario: chat-20 - Asking what models this machine can run shows the deterministic ROCm CLI summary
    Given a local chat assistant that answers a model question in words
    When the user asks in one-shot chat which models this machine can run
    Then the chat shows a ROCm CLI summary naming the low-VRAM local assistant
    And the chat lists the ROCm check it ran

  # A reply is model output, and model output is not trusted: it may carry
  # terminal escape sequences that conceal part of a line, retitle the window
  # or write the clipboard. `rocm chat --prompt` prints the reply to a terminal,
  # so what reaches it must be what the user sees: the concealed part shown in
  # plain text, the sequences and their payloads gone, and a sequence left
  # open costing only the rest of its own line. Runs on mock (no GPU).
  @id:chat-cli-reply-escapes-stripped
  Scenario: chat-21 - The chat CLI shows a reply's hidden text instead of passing on its escape sequences
    Given a local chat assistant whose reply hides part of itself with terminal escape sequences
    When the user sends a one-shot chat prompt through the CLI
    Then the CLI output carries no terminal escape sequence
    And the hidden part of the reply is shown in plain text

  # The command lines the chat prints for the user to approve or paste are
  # POSIX-quoted, which Windows shells do not read the same way: `cmd.exe`
  # gives `&` its meaning even inside single quotes. So a value the assistant
  # chose may not carry one, and the user is told to supply it themselves; the
  # same folder from the user is theirs to use, and the install preview they
  # run keeps it as one argument. The pip index fixture and the installed `uv`
  # are therock-next-15's (an unpinned preview reads the ROCm 10 index, which
  # needs a `uv` to resolve), so the preview resolves without network or GPU.
  # That the refused call installed nothing is checked by the chat-turn unit
  # tests in apps/rocm/src/providers.rs, not here. Runs on mock (no GPU).
  @id:chat-assistant-value-unsafe-to-paste-refused
  Scenario: chat-22 - A folder the chat assistant chose that a Windows shell would split is refused, not offered to paste
    Given a canonical release pip index fixture and a ROCm 10 pip index fixture
    And a uv is already installed
    And a local chat assistant that asks to install ROCm into a folder whose name holds an ampersand
    When the user asks the chat assistant with ROCm tools a question in one-shot chat
    Then the CLI refuses the assistant's folder and tells the user to supply it themselves
    And no command line holding that folder is offered to paste
    When the user previews that install into the same folder themselves
    Then the dry-run command line names the folder with an ampersand as a single argument

  # The plan `natural_language_plan` returns for a request the assistant wrote
  # turns words of that request into the values on its `tool_call:` lines,
  # which are offered to paste, so the plan is held to the rule chat-22's call
  # is: a folder with an ampersand in it is refused before the plan is shown.
  # Planning runs no install, so no pip index is needed. Runs on mock (no GPU).
  @id:chat-assistant-plan-unsafe-to-paste-refused
  Scenario: chat-23 - A plan for the chat assistant's request that names a folder a Windows shell would split is refused, not shown
    Given a local chat assistant that asks for a plan to install ROCm into a folder whose name holds an ampersand
    When the user asks the chat assistant with ROCm tools a question in one-shot chat
    Then the CLI refuses the plan for the assistant's request
    And no command line holding that folder is offered to paste

  # What the user is told when their turn does not fit the window the model was
  # served with. The transcript used to show the provider's raw refusal -- a
  # status line, an error type and two token counts -- which says nothing about
  # what happened or what to do next. The window is often the engine's own
  # small default, and the assistant's built-in instructions and tool
  # definitions fill it before any tool result is added, so the replacement
  # names both causes and blames neither.
  #
  # The unit tests beside that sentence fabricate the provider's body, so
  # nothing held the Chat tab to actually reaching the rewrite against an
  # endpoint that returns one; the whole rewrite could be bypassed with every
  # test still green. This drives the real TUI against a mock endpoint that
  # refuses the way a llama.cpp-backed server does.
  @id:chat-context-overflow-is-explained-in-plain-language @requires-os:linux
  Scenario: chat-24 - A request larger than the model's context window is explained in plain language
    Given a running managed model that refuses a request larger than its context window
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the user sends a message to the managed model
    Then the user is told the request is larger than the model's context window and what counts toward it
    And none of the provider's wire detail is shown
    When the user quits interactive chat
    Then interactive chat exits successfully

  # A Lemonade server lists every model downloaded on the host, not the one it
  # has loaded, so the first id on `/v1/models` is whichever sorts first on disk.
  # Asking for that one makes Lemonade evict the served model and load it
  # instead, at whatever context window it picks for itself — on a host whose
  # memory it cannot read, 4096 tokens, which is smaller than the Chat tab's own
  # opening prompt. The window `rocm serve` sized is then gone and the first turn
  # fails.
  #
  # The unit tests beside the picker drive it directly, so nothing held the real
  # TUI to putting the served model's id on the wire. This asserts on the body
  # the endpoint actually received.
  @id:chat-talks-to-the-served-model-not-the-first-listed @requires-os:linux
  Scenario: chat-25 - The chat talks to the served model, not the first one the server lists
    Given a running managed model whose server lists another model first
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the user sends a message to the managed model
    Then the chat request names the model the service was launched with
    When the user quits interactive chat
    Then interactive chat exits successfully

  # `rocm chat --provider local` without `--model` answers only through the
  # built-in assistant, so a ready server serving another model used to be
  # reported as "no local assistant is running" and the command exited 0 with
  # nothing sent. Now the CLI fails, says a server is running, lists each ready
  # server by the name `--model` accepts and prints the command that uses it.
  # The scenario asserts the message together with the state it describes: the
  # served model received no request. Runs on mock (no GPU).
  @id:chat-local-ready-other-server-is-named
  Scenario: chat-26 - A ready server that is not the built-in assistant is named, with the command that uses it
    Given a model is being served
    And the model is registered with the CLI
    When the user sends a one-shot chat prompt through the CLI without naming a model
    Then the CLI fails and nothing is printed to standard output
    And the CLI says a local server is running and prints the chat command naming that model
    And the served model never received the prompt
    When the user runs the chat command the CLI printed
    Then the CLI prints the assistant's reply
    And the served model received the prompt

  # With no server at all the guidance to start one stays, but the command now
  # fails like any other that could not do what was asked, with the message on
  # stderr. Runs on mock (no GPU).
  @id:chat-local-no-server-fails
  Scenario: chat-27 - With no local server running the chat CLI fails and says no local assistant is running
    When the user sends a one-shot chat prompt through the CLI without naming a model
    Then the CLI fails and nothing is printed to standard output
    And the CLI says on stderr that no local assistant is running yet

  # `--tools` always talks to the built-in assistant, so the command offered for
  # the ready server cannot keep it; the message says why rather than dropping
  # the flag silently. Runs on mock (no GPU).
  @id:chat-local-ready-other-server-with-tools
  Scenario: chat-28 - With ROCm tools and a ready server that is not the built-in assistant, the advice drops --tools and says why
    Given a model is being served
    And the model is registered with the CLI
    When the user sends a one-shot chat prompt with ROCm tools through the CLI without naming a model
    Then the CLI fails and nothing is printed to standard output
    And the CLI offers a chat command for that model without --tools and says why
    And the served model never received the prompt

  # A `--model` no ready server serves used to read as a missing server too.
  # The error now lists what is ready. Runs on mock (no GPU).
  @id:chat-local-unserved-model-lists-ready-servers
  Scenario: chat-29 - Naming a model no ready server serves lists the servers that are ready
    Given a model is being served
    And the model is registered with the CLI
    When the user sends a one-shot chat prompt through the CLI naming a model no server serves
    Then the CLI fails and nothing is printed to standard output
    And the CLI says no ready server serves that model and lists the ready one
    And the served model never received the prompt

  # `--tools` uses the built-in assistant even when `--model` names a ready
  # server, so the request fails; the message must say so rather than tell a
  # user who passed `--model` that they passed none. Runs on mock (no GPU).
  @id:chat-local-tools-ignores-a-ready-model
  Scenario: chat-30 - With ROCm tools and --model naming a ready server, the advice says --tools uses only the built-in assistant
    Given a model is being served
    And the model is registered with the CLI
    When the user sends a one-shot chat prompt with ROCm tools through the CLI naming the served model
    Then the CLI fails and nothing is printed to standard output
    And the CLI says --tools uses only the built-in assistant, not that no model was given
    And the CLI offers a chat command for that model without --tools and says why
    And the served model never received the prompt

  # The model name was only ever on the consent gate, which is gone the moment
  # the user accepts it — from then on the panel said just "Chat". With
  # `/detect` and `/provider` both able to swap the backend mid-session, a user
  # had no way to tell which model answered.
  #
  # The unit tests beside the title build its text directly, so nothing held the
  # real TUI to putting that text on screen once a live backend was attached.
  # This drives the real terminal and reads the name off the rendered panel.
  @id:chat-names-the-connected-model @requires-os:linux
  Scenario: chat-31 - The chat names the model it is connected to
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    Then the chat names the model that is answering
    When the user quits interactive chat
    Then interactive chat exits successfully

  # `rocm chat --provider` is not applied by the interactive chat, which
  # chooses its own provider. The CLI says so on standard error before the chat
  # takes over the terminal, and `chat_route` in chat_cmd.rs decides it; this
  # drives the real terminal path, which a unit test cannot reach. The note is
  # written before the chat switches to its own screen, and the driver reads the
  # visible screen, so the note is checked after the chat has closed. Runs on
  # mock (no GPU); run it alone with `cargo xtask e2e -- -n 'chat-32 '`.
  # Section 24 of docs/manual-testing.md repeats it by hand.
  @id:chat-interactive-notes-unapplied-provider-flag @requires-os:linux
  Scenario: chat-32 - Interactive chat says --provider is not applied and how to switch
    Given interactive chat uses an offline assistant
    When the user opens interactive chat naming the Anthropic provider
    And the user quits interactive chat
    Then interactive chat exits successfully
    And the terminal shows that --provider was not applied and how to switch

  # `/provider openai|anthropic` can rename the tab the same way: the title
  # follows whichever backend is actually answering, not the endpoint the
  # user last accepted (chat-31's own point). That switch is deliberately NOT
  # driven as a Gherkin scenario here — it is covered only by the unit test
  # `the_rendered_name_follows_the_backend_not_the_configured_endpoint`
  # (`crates/rocm-dash-tui/src/ui/tabs/chat.rs`). Reaching that path for real
  # means constructing a client against the real cloud provider's hardcoded
  # base URL (`OPENAI_BASE_URL` in `crates/rocm-dash-tui/src/app/chat.rs`),
  # which first needs a real credential — no lane this suite runs on holds
  # one, and a test-only bypass on that one path would weaken the
  # exact guarantee the hardcoding exists for: that `/provider openai` really
  # does talk to the real cloud, never a local stand-in wearing its name.

  # A local engine the user already accepted can be swapped out mid-session
  # for a different one via `/detect`, and the tab has to follow it the same
  # way it followed the first — this is the chat-31 guarantee under a second
  # accept, not a new one. The unit tests beside the title build its text
  # directly, so nothing holds the real `/detect accept` round trip to
  # rebuilding the live backend and re-reading its name; this drives the real
  # terminal through both accepts and reads the name off the panel each time.
  #
  # Technical details: both engines are the usual `running managed model`
  # mock (`MockServer::start`/`setup_managed_model` in `dash_steps.rs`), each
  # on its own OS-assigned port, registered as a managed service. The second
  # registration overwrites the first's record (`write_service_record_with`
  # always writes the one file `e2e-mock.json`), which is what makes
  # `/detect`'s registry-first lookup (`detect_managed_chat` in
  # `crates/rocm-dash-tui/src/app/chat.rs`) find the second engine without
  # ever TCP-probing a well-known port — a deliberate choice over binding a
  # mock to one of those ports, which would risk colliding with whatever a
  # real host already has listening there. `/detect` then `/detect accept`,
  # typed through the pty as ordinary chat input, drive the same slash-command
  # path a user would.
  @id:chat-local-engine-switch-renames-the-tab @requires-os:linux
  Scenario: chat-33 - Detecting and accepting a different local engine renames the tab to that engine's model
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    Then the chat names the model that is answering
    Given a different local engine is now available
    When the user detects and accepts a local engine
    Then the chat names the newly connected model
    When the user quits interactive chat
    Then interactive chat exits successfully

  # An endpoint can be reachable and able to answer chat without ever saying
  # which model it is running — an empty `/v1/models` listing is not the same
  # failure as `chat-27`'s "no server running". The caption this first drives
  # is the same one the unit test
  # `title_marks_the_placeholder_as_a_model_the_endpoint_never_named` builds
  # directly, so nothing held the real TUI to actually reaching it against an
  # endpoint that behaves this way end to end. Narrowing the terminal
  # afterward reaches the other branch its sibling unit test,
  # `a_narrowed_placeholder_title_never_strands_the_bare_placeholder`, checks:
  # that the caption drops to its short "(model unknown)" stand-in — never a
  # truncated placeholder id that would read as a real model name — once the
  # panel is too narrow for the full caveat.
  #
  # Technical details: `MockServer::start_reporting_no_model` serves chat
  # normally but returns an empty `/v1/models` list. The endpoint is wired in
  # through `dashboard.tui.chat_url` in the scenario's isolated config.json,
  # not `OPENAI_BASE_URL` — the pty driver (`tui_driver.rs`) deliberately
  # strips that and the other provider-credential env vars on every spawn, so
  # these interactive journeys can never pick up a cloud backend by accident.
  # No managed-service record is registered, so startup resolves through the
  # *configured*-endpoint path (`chat_runtime.rs`'s
  # `StartupChatOutcome::Configured`), not local managed-service discovery.
  # The narrowing step resizes to the chat panel's own width-30 case
  # (`tui_driver.rs`'s `use_narrow_chat_size`, matched to the unit test's own
  # width-30 case), not the width-12 case that drops the caption to the bare
  # "Chat" prefix — one narrowed branch is enough to prove the real TUI
  # reaches `transcript_title`'s narrow-width code at all.
  @id:chat-unreported-model-is-captioned-as-unresolved @requires-os:linux
  Scenario: chat-34 - An endpoint that never reports a model is captioned as unreported
    Given a local endpoint that never reports which model it is serving
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    Then the chat captions the connection as a model the endpoint never named
    When the user shrinks the terminal until the chat title narrows
    Then the chat's caption narrows but still never names a model
    When the user quits interactive chat
    Then interactive chat exits successfully

  # A model id long enough to overrun the panel is shortened rather than left
  # to blow out the frame or be silently dropped — the unit test
  # `a_long_model_name_is_shortened_to_the_panel_width` builds the cut
  # directly; this drives the real terminal to reach it with a real model name
  # and confirms the dropped tail is actually gone from the screen, not merely
  # from the string the title function returned.
  #
  # Technical details: reuses `running managed model`'s setup
  # (`setup_managed_model`'s shape in `dash_steps.rs`) with a model id long
  # enough that even the pty's ordinary 80-column geometry (`tui_driver.rs`'s
  # default `ROWS`/`COLS`) already overruns `transcript_title`'s budget
  # (`chat.rs`'s `TITLE_FRAME_COST` subtracted from the panel width), so no
  # resize is needed for this scenario.
  @id:chat-long-model-name-is-shortened-not-dropped @requires-os:linux
  Scenario: chat-35 - A model name too long for the terminal is shortened rather than dropped
    Given a running managed model whose name is longer than the chat panel is wide
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    Then the chat names a shortened form of the model, not its full name
    When the user quits interactive chat
    Then interactive chat exits successfully

  # The dashboard's own view of what is running comes from the managed-service
  # registry, which is blind to an endpoint it never registered — one restored
  # from config, or an engine started outside the CLI. For those the tab kept
  # presenting a usable chat surface after the model stopped, and only the
  # transport error from a sent message revealed it. The model here is stopped
  # by stopping the server itself rather than by removing its record, so the
  # registry cannot be what notices.
  @id:chat-stopped-model-reported-on-return @requires-os:linux
  Scenario: chat-36 - Returning to the Chat view reports a model that stopped while the user was away
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the served model stops
    And the user leaves the Chat view and returns to it
    Then the Chat view reports that the model is no longer served
    When the user quits interactive chat
    Then interactive chat exits successfully

  @id:chat-stopped-model-refuses-the-message @requires-os:linux
  Scenario: chat-37 - A message to a stopped model is refused rather than failing against it
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the served model stops
    And the user leaves the Chat view and returns to it
    And the user sends a message to the stopped model
    Then the user is told the model is no longer served and how to reconnect
    When the user quits interactive chat
    Then interactive chat exits successfully

  # `/chat <prompt>` is a second way to send, and it dispatches from inside the
  # slash branch — which the refusal used to sit below, so this route reached
  # the dead endpoint and produced the raw transport error the scenario above
  # exists to prevent. A separate scenario rather than another send appended to
  # chat-37: the refusal from that scenario's first message is still on screen,
  # so asserting it again there would pass whatever this route did.
  @id:chat-stopped-model-refuses-the-slash-command @requires-os:linux
  Scenario: chat-38 - A /chat command to a stopped model is refused like any other message
    Given a running managed model is available locally
    When the user opens interactive chat
    Then the local endpoint is shown for confirmation
    When the user accepts the local endpoint
    And the served model stops
    And the user leaves the Chat view and returns to it
    And the user sends a message to the stopped model with the /chat command
    Then the user is told the model is no longer served and how to reconnect
    When the user quits interactive chat
    Then interactive chat exits successfully

  # chat-24's refusal, on the other front end. `rocm chat --prompt` takes the
  # buffered provider funnel, and before ROCMAI-1407 that funnel discarded the
  # engine's body entirely: the user saw "local provider returned HTTP/1.1 400
  # Bad Request" and nothing else, while the Chat tab explained the same
  # failure in a sentence. The rewrite now lives in one shared place so both
  # front ends say the identical thing — which is what a scenario per front end
  # can check and a unit test cannot: the unit tests call the provider entry
  # points directly, so they stay green whether or not the command ever reaches
  # them.
  #
  # Drives the same mock chat-24 drives, so the two differ only in the front
  # end, and asserts the same markers out of the same constants rather than a
  # second copy of the sentence — two copies could agree with themselves while
  # the front ends disagreed. Runs on mock (no GPU); run it alone with
  # `cargo xtask e2e -- -n 'chat-39 '`.
  #
  # Untagged, unlike chat-24: that scenario drives a pty and so is Linux-only,
  # but this one runs the CLI as a plain subprocess against an axum mock and a
  # planted JSON service record, with nothing platform-specific in either — the
  # same mechanism the untagged chat-26..30 use.
  @id:chat-one-shot-context-overflow-is-explained-in-plain-language
  Scenario: chat-39 - A one-shot request larger than the model's context window is explained in plain language
    Given a running managed model that refuses a request larger than its context window
    When the user sends a one-shot chat prompt through the CLI to the refusing model
    Then the CLI fails and nothing is printed to standard output
    And the one-shot chat error says the request is larger than the model's context window and what counts toward it
    And the one-shot chat error shows none of the provider's wire detail

  # The live half of the local assistant: chat-26 .. chat-30 and chat-39 show how
  # `rocm chat --provider local` fails and what it says, against a mock; this is
  # the turn that works, against the real built-in assistant. A Lemonade server is
  # started for it under the `gpu_required` policy, and the scenario checks that
  # the record it left says so, that the server itself lists the model loaded on a
  # GPU backend (ROCm or Vulkan, never the CPU), and that `rocm chat --tools
  # --provider local` answers from it: the reply carries the provider and the
  # tools-on status rows and none of the CLI's "nothing is serving" messages nor
  # a CPU path. Stopping the server is the scenario teardown's.
  #
  # Not asserted: that the model asks for a ROCm tool. It is the model's choice, so
  # the reply may say "none requested". That the turn lists the checks it ran is
  # chat-20's, where a mock makes the tool call certain. It serves the real 4B
  # assistant model, so it runs at night on a GPU host (`@nightly`), and a cold
  # download gets the long serve timeout. Run it alone with
  # `E2E_INCLUDE_NIGHTLY=1 cargo xtask e2e -- -n chat-40`.
  @id:chat-local-assistant-answers-from-a-gpu-service @requires-gpu @requires-engine:lemonade @nightly @serve-timeout:1200
  Scenario: chat-40 - ROCm-tool chat is answered by the built-in assistant served on the GPU
    Given a managed runtime is active
    And the built-in assistant is being served on lemonade under the GPU-required policy
    Then the built-in assistant's service record shows a ready lemonade server under the GPU-required policy
    And the lemonade server reports the built-in assistant's model loaded on a GPU backend
    When the user sends a one-shot chat prompt with ROCm tools through the CLI to the built-in assistant on the GPU
    Then the reply comes from the local provider with ROCm tools enabled and names no CPU path

  # chat-40 waits for the assistant's service record. A service that failed or died
  # after serving is not live, and the plain services listing leaves out every
  # record that is not, so only the full listing (`--all`) lets the wait name the
  # failure at once instead of reading the service as missing for its whole two
  # minutes. This holds the wait to the full listing on every lane, with a record
  # and no server: the reading chat-40 takes must sort the failed record as failed.
  # Runs on mock (no GPU).
  @id:chat-live-assistant-check-sees-a-failed-service
  Scenario: chat-41 - The check on the live assistant's service sees a failed service instead of a missing one
    Given the built-in assistant's service has failed
    Then the live assistant check finds that service failed, not missing

  # chat-40's steps that can fail once the service has started end in one message
  # builder, so that a failed run keeps what tells a slow generation from a crashed
  # server: the engine's log, which teardown deletes with the scenario's temporary
  # folder. This runs that builder on a failed service with a log and no GPU, and
  # finds the log copied into the results folder. It covers the builder, not which
  # step calls it.
  @id:chat-live-assistant-failure-keeps-the-engine-log
  Scenario: chat-42 - A failed live assistant step keeps the service's engine log in the results
    Given the built-in assistant's service has failed and left an engine log
    Then a failed live assistant step reports the service and keeps its engine log in the results
