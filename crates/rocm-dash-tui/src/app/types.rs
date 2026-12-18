// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Shared type and enum definitions for the dashboard reducer: `Focus`,
//! `ResolvedArgs`, connection/tab/chat/replay state, `Modal`, `UpdateStatus`,
//! `PaneFocus`, `ScrollTarget`, the slash/plan/approval payload types, and the Esc-menu,
//! palette and options navigation data (`MENU_ITEMS`, `PALETTE_DESTS`, `OPTIONS_TABS`). No
//! `AppState` access — split out of `app/mod.rs` to keep the core reducer
//! focused.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Focus {
    /// First-run onboarding (install / adopt ROCm) — the launcher's
    /// `Set up this system` row and `rocm bootstrap setup`.
    Setup,
    /// The serve-a-model wizard — the launcher's `Serve a model` row.
    Serve,
    /// Read-only `rocm examine` environment check — the launcher's
    /// `Diagnose & fix` row. Auto-runs on open.
    Examine,
}

/// Args after CLI + config resolution. Consumed by `run`.
#[derive(Debug, Clone)]
pub struct ResolvedArgs {
    pub connect: String,
    pub token: Option<String>,
    pub theme: String,
    /// When `Some`, replay events from a file instead of connecting to a
    /// live daemon. Mutually exclusive with `connect` (enforced by clap).
    pub replay: Option<std::path::PathBuf>,
    /// Which tab is active when the TUI opens. `Chat` for the chat-first launch
    /// (bare `rocm` / `rocm chat`); `Home` for the dashboard (`rocm dash`).
    pub initial_tab: ActiveTab,
    /// When `Some`, run as a *focused host*: open exactly the overlay for this
    /// flow, skip the embedded daemon + chat backend, render overlay-only, and
    /// exit back to the launcher when the overlay is closed at its root. `None`
    /// (the default) is the normal full dashboard — every path stays unchanged.
    pub focus: Option<Focus>,
    /// `true` when this session was opened FROM the pre-dashboard launcher
    /// (`apps/rocm::dash::run_launcher`'s own loop — `LauncherRoute::Dashboard`
    /// / `LauncherRoute::Chat`), which outlives this session and redraws its
    /// own menu once it returns. The launcher's own `q`/Esc already shares
    /// this session's quit-confirm gate (`request_quit`), backed by a fresh
    /// registry read taken at the top of that menu pass (not a frozen,
    /// launch-time snapshot — issue #145; see `ui::launcher::launcher_state`'s
    /// doc comment for why that one read is a `StaticManagedRegistrySnapshot`
    /// rather than the dashboard's own continuously-live probe), so it is the
    /// one that actually governs process exit when `true`. This
    /// session's own `q`/Esc/`/quit`/`/exit`/Esc-menu Quit row must then skip
    /// its own confirm and exit immediately — otherwise it asks "May still be
    /// serving — quit anyway?", the user says yes, control returns to the
    /// launcher loop, and the launcher immediately asks the exact same
    /// question again on its OWN next `q` — a prompt whose "yes" didn't
    /// actually exit anything. `false` for a directly-launched `rocm dash` /
    /// `rocm chat`, which owns its own quit decision outright.
    pub launcher_hosted: bool,
    /// Chat endpoint base URL, CLI-flag value already merged over config.
    pub chat_url: Option<String>,
    /// Chat model, CLI-flag value already merged over config.
    pub chat_model: Option<String>,
    /// Custom auth header NAME (CLI-flag value merged over config), e.g.
    /// `Ocp-Apim-Subscription-Key` for Azure APIM gateways.
    pub chat_auth_header: Option<String>,
    /// Sampling temperature for chat requests, CLI-flag value merged over
    /// config. `None` leaves the endpoint default untouched.
    pub chat_temperature: Option<f32>,
    /// Nucleus-sampling `top_p` for chat requests, CLI merged over config.
    pub chat_top_p: Option<f32>,
    /// Max generated tokens for chat requests, CLI merged over config.
    pub chat_max_tokens: Option<u32>,
    /// Chat endpoint base URL from the environment (`OPENAI_BASE_URL`).
    /// A separate, lower-precedence tier than `chat_url`.
    pub chat_env_url: Option<String>,
    /// Chat api key, sourced from the environment ONLY (never TOML/CLI/source).
    /// Used by the local/OpenAI backends.
    pub chat_api_key: Option<String>,
    /// Anthropic API key, sourced by the bin (env-first then OS secure store —
    /// NEVER argv) and carried in-process via this seam. `None` when absent;
    /// the Anthropic backend then surfaces an actionable error on switch.
    pub anthropic_api_key: Option<String>,
    /// Pre-consent to using the detected endpoint (`--chat-yes`), skipping the
    /// one-time in-TUI prompt for the demo.
    pub chat_auto_consent: bool,
    /// Use the offline `MockAgentClient` for chat (`--chat-mock`) — a
    /// deterministic, fully-offline demo with no live LLM.
    pub chat_mock: bool,
    /// Built-in model recipes for the serve wizard's picker (Phase 3 Wave 1).
    /// Adapted by the bin (`apps/rocm`, which has `rocm-core`) so this crate
    /// needs no `rocm-core` dep. Empty when none are available.
    pub model_recipes: Vec<crate::ui::model_picker::ModelRecipeSummary>,
    /// Serve engines this host has no adapter for, as `(engine, reason)`.
    /// Decided by the bin from the same platform gate `rocm serve` enforces, so
    /// the wizard cannot offer an engine the launch would then refuse. Empty
    /// when every engine is available.
    pub unavailable_engines: Vec<(String, String)>,
    /// Registered ROCm runtimes for the runtime manager (Phase 3 Wave 2).
    /// Adapted by the bin (`apps/rocm`, which has `rocm-core`) so this crate
    /// needs no `rocm-core` dep. Empty when none are available.
    pub runtimes: Vec<crate::ui::runtime_manager::RuntimeSummary>,
    /// Background checks for the automations manager (Phase 3 Wave 3). Adapted
    /// by the bin. Empty when none are available.
    pub automations: Vec<crate::ui::automations_manager::AutomationSummary>,
    /// System prompt for the chat assistant: the ROCm tool-use prompt plus this
    /// machine's detected facts (OS, WSL, AMD GPU, available engines). Composed
    /// by the bin (`apps/rocm`, which has `rocm-core`) so this crate needs no
    /// `rocm-core` dep. `None` for demo/replay/`--chat-mock`, which have no bin
    /// seam and keep the agent's built-in default preamble.
    pub chat_system_prompt: Option<String>,
    /// Bin-injected tool-executor seam; None for demo/replay/mock — dash behaves
    /// as today. Stored here (Phase 2 plumbing); Phase 3 will use it.
    pub tool_executor: Option<crate::tool_exec::SharedRocmToolExecutor>,
    /// Daemon-tailed bench CSV path (`config.dashboard.daemon.bench_results_dir`).
    ///
    /// When `Some`, the bench-run form defaults `--out` to this path so appended
    /// rows appear live in the bench tab. Adapted by the bin (owns `rocm-core`).
    pub bench_results_dir: Option<std::path::PathBuf>,
    /// Managed-service records that are no longer running, counted from the
    /// registry by the bin at launch (the same seam `model_recipes` / `runtimes`
    /// / `automations` use - a snapshot, not a live feed). The services overlay
    /// only ever renders the live instances the daemon surfaces, so without this
    /// a host whose servers had all failed showed an empty overlay and no sign
    /// that any record existed. 0 when there are none.
    pub services_past_attempts: usize,
    /// Bin-injected live registry-read seam (issue #145): whether anything is
    /// currently serving, and which ids a `rocm services stop <id> --yes` can
    /// actually reach. Read live, at the moment `AppState::has_live_instance`
    /// / `has_stoppable_managed_instance_with` / `ui::quit_confirm::quit_confirm_body_with`
    /// actually need an answer — never a one-shot snapshot frozen at launch
    /// the way `services_past_attempts` is. A host whose dashboard-embedded
    /// daemon client never connects at all (Windows) gets a correct "is
    /// anything live" answer from this for the entire session rather than
    /// only a launch-time guess (`has_live_instance`'s own doc comment). On a
    /// host where the daemon does connect, a model started mid-session (e.g.
    /// via the Serve wizard) is reflected the next time the *stop-command* or
    /// `s`-gating questions are consulted — `has_stoppable_managed_instance_with`
    /// and `quit_confirm_open_services_key` always read this live — but NOT
    /// the next time "is anything serving" itself is asked: once a real
    /// daemon snapshot has landed, `has_live_instance_with` stops consulting
    /// this field for that question and trusts `instances` alone (its own doc
    /// comment explains why). Injected `Some` on
    /// every bin path, including `--demo`/`--replay`/`--chat-mock` — this is
    /// never `None`. `--demo`/`--replay` are made safe by
    /// `AppState::simulated` short-circuiting `has_live_instance` before
    /// this is ever consulted; `--chat-mock` is NOT `simulated` (it mocks
    /// only the chat completion backend, not instance state) and
    /// deliberately IS live-read, so quitting while a real managed model
    /// serves still warns (see dash-29). See
    /// `registry_probe::ManagedRegistryProbe`.
    pub managed_registry_probe: Option<crate::registry_probe::SharedManagedRegistryProbe>,
    /// Launch-time managed Lemonade installation verdict from the bin's built-in
    /// Detect method. None means unavailable/unknown, never not installed.
    /// Separate from live external-serving telemetry and GPU system metadata.
    pub lemonade_managed_installed: Option<bool>,
}

impl ResolvedArgs {
    /// The optional sampling controls (temperature/top_p/max_tokens) resolved
    /// for chat, bundled for the agent builders. CLI-over-config merge already
    /// happened in the bin, so these are the final values.
    pub(crate) const fn inference_params(&self) -> crate::agent::InferenceParams {
        crate::agent::InferenceParams {
            temperature: self.chat_temperature,
            top_p: self.chat_top_p,
            max_tokens: self.chat_max_tokens,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub enum ConnState {
    #[default]
    Initial,
    Connecting,
    Connected {
        host: String,
        version: String,
    },
    Disconnected {
        reason: String,
    },
}

impl ConnState {
    const IN_PROCESS_PREFIX: &'static str = "in-process/";

    /// The `daemon_version` the Windows in-process collector reports; the one
    /// producer of the tag [`Self::is_in_process`] looks for.
    pub fn in_process_version(version: &str) -> String {
        format!("{}{version}", Self::IN_PROCESS_PREFIX)
    }

    /// True for the Windows in-process collector (see
    /// `client::connect_and_run`'s `#[cfg(windows)]` arm), which tags its
    /// `daemon_version` this way since there's no real `rocmdashd` behind
    /// it — its instances come only from the managed-service registry
    /// (`AppState::set_managed_instances`), never from discovery.
    pub fn is_in_process(&self) -> bool {
        matches!(self, Self::Connected { version, .. } if version.starts_with(Self::IN_PROCESS_PREFIX))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ActiveTab {
    // 5-tab IA. Home is the default; ROCm and Serving are the two domain tabs
    // (Actions list + inline Details); Observe folds the host/instance/bench
    // telemetry; Chat is the assistant. The former single Action tab is gone —
    // its guided verbs are split across ROCm + Serving.
    #[default]
    Home,
    Rocm,
    Serving,
    Observe,
    Chat,
}

impl ActiveTab {
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Home => Self::Rocm,
            Self::Rocm => Self::Serving,
            Self::Serving => Self::Observe,
            Self::Observe => Self::Chat,
            Self::Chat => Self::Home,
        }
    }
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Home => Self::Chat,
            Self::Rocm => Self::Home,
            Self::Serving => Self::Rocm,
            Self::Observe => Self::Serving,
            Self::Chat => Self::Observe,
        }
    }
    pub const fn from_digit(d: char) -> Option<Self> {
        match d {
            '1' => Some(Self::Home),
            '2' => Some(Self::Rocm),
            '3' => Some(Self::Serving),
            '4' => Some(Self::Observe),
            '5' => Some(Self::Chat),
            _ => None,
        }
    }
}

/// Who authored a chat turn. Plain TUI-local data — `rocm-dash-core` carries
/// no chat types; chat is owned by the TUI crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    User,
    Agent,
    Error,
    /// Operational notice generated by the TUI itself (e.g. "switched to
    /// local"), rendered in the transcript but **never** sent to the model —
    /// `build_messages` drops it so it can't masquerade as a prior assistant
    /// turn and corrupt the model's context.
    System,
}

/// One line in the chat transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn {
    pub role: ChatRole,
    pub content: String,
}

impl ChatTurn {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }
    pub fn agent(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Agent,
            content: content.into(),
        }
    }
    pub fn error(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Error,
            content: content.into(),
        }
    }
    /// A TUI-generated operational notice. Rendered but dropped from the LLM
    /// history by [`build_messages`](crate::agent::build_messages).
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }
}

/// Consent state for using the auto-detected LLM endpoint. The chat surface
/// asks once before any request leaves the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatConsent {
    /// No endpoint detected from any source — actionable empty-state.
    #[default]
    Unavailable,
    /// Endpoint detected; awaiting the user's one-time accept/decline.
    Pending,
    /// User accepted — chat is enabled.
    Accepted,
    /// User declined — chat stays off until re-enabled.
    Declined,
}

/// Whether the endpoint backing the chat can answer a request.
///
/// Decided from two sources. The managed-instance registry distinguishes all
/// four states, but only sees a loopback endpoint served by an instance this
/// dashboard registered. [`ChatProbe`] covers the rest — an endpoint restored
/// from config, a local engine nobody registered — at the cost of telling only
/// "answering" from "silent".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatEndpointHealth {
    /// Answering, or not an endpoint whose health we can observe.
    Serving,
    /// Registered but still coming up — a request is worth waiting on.
    Starting,
    /// Stopped, or gone from the registry entirely.
    Stopped,
    /// Registered and reporting a failure.
    Failed,
}

/// What asking the chat endpoint for its served models last established.
///
/// The registry cannot see an endpoint it never registered, so without this a
/// `chat_url` restored from config, or an engine started outside the CLI, reads
/// as serving until a message is sent into it and comes back a transport error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatProbe {
    /// Not asked yet, or the endpoint changed since the last answer. Carries no
    /// opinion, so the registry alone decides.
    #[default]
    Unknown,
    /// Answered when last asked.
    ///
    /// Intentionally inert today: every read of `chat_probe` asks only whether
    /// it is [`ChatProbe::Down`], so `Alive` and `Unknown` both fall through to
    /// the registry's account of the endpoint. The two are kept distinct
    /// because they differ in what they know — `Unknown` has no evidence,
    /// `Alive` has a fresh answer — so a consumer that needs the distinction
    /// (rechecking a never-answered endpoint sooner, say) finds it recorded
    /// rather than having to reintroduce it.
    Alive,
    /// Did not answer when last asked.
    Down,
}

impl ChatEndpointHealth {
    /// The sentence shown while a request waits on this endpoint, or `None`
    /// when it is serving and the plain spinner applies.
    pub const fn wait_reason(self) -> Option<&'static str> {
        match self {
            Self::Serving => None,
            Self::Starting => Some("the model is still starting up — hang tight"),
            Self::Stopped => Some("the endpoint has stopped — restart the service to chat"),
            Self::Failed => Some("the endpoint reported an error — check the service logs"),
        }
    }

    /// Whether a message must be refused rather than sent.
    ///
    /// `Starting` still sends: it is the one state the endpoint is expected to
    /// leave on its own, and refusing there would turn a wait into an error.
    /// The other two are known not to answer, so sending only buys a transport
    /// error the user cannot act on.
    pub const fn blocks_send(self) -> bool {
        matches!(self, Self::Stopped | Self::Failed)
    }
}

/// Inputs `handle_key` needs to interpret keys on the Chat tab without holding
/// `&AppState` (keeps the function pure and unit-testable).
#[derive(Debug, Clone, Copy)]
pub struct ChatKeyCtx {
    pub focused: bool,
    pub consent: ChatConsent,
    /// A locally-detected endpoint is awaiting use/dismiss — its keys take
    /// precedence over the normal consent prompt.
    pub offer_pending: bool,
}

impl Default for ChatKeyCtx {
    fn default() -> Self {
        // Default to a usable, unfocused surface for tests that don't exercise
        // consent/insert specifics.
        Self {
            focused: false,
            consent: ChatConsent::Accepted,
            offer_pending: false,
        }
    }
}

/// Replay scrubber state. Only present when `--replay` was given.
#[derive(Debug, Clone)]
pub struct ReplayState {
    pub controller: crate::replay::ReplayController,
    pub paused: bool,
    pub speed: f64,
    /// Current playhead in seconds since the start of the recording.
    pub elapsed_s: u64,
    /// Total length of the recording in seconds.
    pub total_s: u64,
}

impl ReplayState {
    pub const fn new(controller: crate::replay::ReplayController) -> Self {
        Self {
            controller,
            paused: false,
            speed: 1.0,
            elapsed_s: 0,
            total_s: 0,
        }
    }
}

/// Format a duration in seconds as `M:SS` (or `H:MM:SS` past an hour).
pub fn format_mmss(secs: u64) -> String {
    if secs >= 3600 {
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h}:{m:02}:{s:02}")
    } else {
        let m = secs / 60;
        let s = secs % 60;
        format!("{m}:{s:02}")
    }
}

/// Which chat LLM backend is active. The dash can switch live via `/provider`
/// (Phase 8); every backend calls the SAME ROCm tools through the seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ChatProvider {
    /// The auto-detected local OpenAI-compatible endpoint (or the no-key ChatGPT
    /// OAuth default). This is the launch default and reuses the inline build.
    #[default]
    Local,
    /// OpenAI's hosted Chat Completions API (`OPENAI_API_KEY`).
    Openai,
    /// Anthropic's Claude API (`ANTHROPIC_API_KEY`).
    Anthropic,
}

/// What accepting a detected endpoint optimistically replaced, carried on the
/// `chat_endpoint_rebuild` edge so a failed rebuild can put all of it back.
///
/// One payload rather than a provider on the edge and the rest in fields of
/// their own: the three are captured together and restored together, and the
/// endpoint half was the piece that went missing while only the provider was
/// carried — the live agent stayed on the old backend while `chat_llm`, which
/// every liveness question is asked about, kept pointing at the candidate that
/// failed to build.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ChatEndpointRebuild {
    /// The provider active before the optimistic switch to `Local`.
    pub(crate) provider: ChatProvider,
    /// The endpoint `chat_llm` held before the offer replaced it — the one the
    /// live `agent` is built from, and so the one a revert has to restore.
    pub(crate) llm: Option<crate::llm::LlmConfig>,
    /// Whether the registry had been seen holding that endpoint's port. The
    /// accept clears the latch so the new endpoint starts with its own
    /// history; a revert hands the old endpoint its history back.
    pub(crate) endpoint_managed: bool,
    /// What the registry last said about that endpoint's port. Travels with
    /// `endpoint_managed` because the two are read together: the latch says
    /// whether the port was ever watched, and this says what was last seen
    /// there, which `refresh_chat_endpoint_health` compares the live
    /// observation against to decide the registry has changed its mind.
    /// Restoring one without the other would leave the old endpoint's latch
    /// beside a stale opinion about the candidate that failed to build.
    pub(crate) endpoint_registered: Option<ChatEndpointHealth>,
}

impl ChatProvider {
    /// Parse the `/provider <name>` argument (case-insensitive). `None` for an
    /// unrecognized name so the handler can hint instead of switching silently.
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "local" => Some(Self::Local),
            "openai" => Some(Self::Openai),
            "anthropic" => Some(Self::Anthropic),
            _ => None,
        }
    }

    /// The lowercase label used in turns and hints.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Openai => "openai",
            Self::Anthropic => "anthropic",
        }
    }
}

/// Actionable empty-state shown when a chat is submitted with no agent built
/// (no detected endpoint and no provider key). Surfaced as an error turn — never
/// an error dump or a panic — and names the two concrete recovery actions.
pub(crate) const NO_CHAT_BACKEND_MSG: &str = "no chat backend is configured. Press d to detect a local engine, or use \
     /provider openai|anthropic with the matching API key set.";

/// Result of routing a chat-input line through the slash-command handler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlashOutcome {
    /// The line was a slash command and was handled in-reducer (state mutated,
    /// or a slash-tool request raised). It must NOT be sent to the LLM.
    Handled,
    /// The line is not a slash command — fall through to normal agent dispatch.
    NotCommand,
}

/// A pending read-only slash command that needs the bin executor (no overlay).
/// `submit_chat` sets it; the event loop drains it once, off the async thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlashToolRequest {
    /// Tool name to execute across the seam (e.g. `rocm_command`).
    pub name: String,
    /// JSON args for the tool (e.g. `{"args":["model"]}`).
    pub args: serde_json::Value,
    /// Human label for the chat turn header (e.g. `model`).
    pub label: String,
}

/// The structured next action from a natural-language plan (Phase 7).
///
/// Plain data mirrored from the bin's `plan_freeform_request_with_context`
/// so the reducer can decide whether to hand a complete mutating action to the
/// approval modal. A placeholder action (`has_placeholders`) stays plan-only.
/// `pub` (not `pub(crate)`) because it is a payload of the `pub`
/// [`crate::client::ClientMsg`] enum (mirrors [`crate::tool_exec::ApprovalIntent`]);
/// the reducer entrypoints that consume it stay crate-private.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedAction {
    /// The rocm CLI argv to run (e.g. `["install","sdk","--prefix","/x"]`).
    pub args: Vec<String>,
    /// Whether the planned action mutates local ROCm state (needs approval).
    pub approval_required: bool,
    /// Whether any arg is still a `<placeholder>` (the plan is incomplete).
    pub has_placeholders: bool,
    /// Whether a planner provider produced this plan. Provider-assisted plans
    /// stay review-only (never auto-forwarded to execution), mirroring the
    /// bin's `validate_freeform_execution_action` guard.
    pub provider_assisted: bool,
}

/// A surfaced mutating-tool approval awaiting the operator's decision (Phase 4).
/// Reusable for any [`crate::tool_exec::ApprovalIntent`] (the same modal serves
/// later phases: update/uninstall, permissions, plan). The modal owns keyboard
/// focus while `Some`; on Approve the `(name, arguments)` are replayed through
/// `execute_approved`; on Deny/Cancel nothing runs.
#[derive(Debug, Clone)]
pub(crate) struct PendingApproval {
    pub req: crate::ui::approval::ApprovalRequest,
    pub choice: crate::ui::approval::ApprovalChoice,
    /// Tool name to re-execute on Approve (the validator already accepted it).
    pub name: String,
    /// JSON args for the approved re-execution.
    pub arguments: serde_json::Value,
}

/// Modal overlays. Only one is shown at a time, on top of the active tab body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Modal {
    #[default]
    None,
    Help,
    Detail,
    ThemePicker,
    /// btop-style Esc main menu (Options / Help / Quit).
    Menu,
    /// "Go to…" command palette (tab/destination switch).
    Palette,
    /// Tabbed Options panel (General / CPU / GPU / Engines).
    Options,
    /// Global 2-column keyboard reference (distinct from the contextual `?`).
    GlobalHelp,
    /// The daemon's current warnings in full — what the header `⚠ N` badge counts.
    Warnings,
}

/// Reduction of a completed `rocm update --json` check, for the Home tab's
/// Updates tile. Distinct from `update_manager`'s interactive job state — this
/// tracks the periodic background check only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateStatus {
    /// No check has completed yet (startup, or `state.simulated`).
    Unknown,
    NoManagedRuntimes,
    UpToDate,
    UpdateAvailable {
        latest_version: String,
    },
    Error,
}

/// Where a domain tab's (ROCm/Serving) keyboard focus currently sits. Shared by
/// both tabs; each keeps its own selection cursor (`rocm_sel`/`serving_sel`).
///
/// Lives here, not in `scrollbar.rs`: `scrollbar.rs` defined this type but
/// never used it. Moving it out, together with [`ScrollTarget`], removes
/// `actions.rs`'s only import from `scrollbar.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaneFocus {
    /// Browsing the Actions list (left column).
    #[default]
    Actions,
    /// Inside the Details pane (right column), ready to start the operation.
    Detail,
}

/// Which scrollable surface a drawn scrollbar controls. Lets a mouse click on a
/// scrollbar track write the right offset field.
///
/// Lives here, not in `scrollbar.rs`: `actions.rs`'s `KeyAction::ScrollGrab`
/// variant carries one, so the type has to be visible to `actions.rs` without
/// `actions.rs` importing it from `scrollbar.rs`. The reverse `use` edge
/// stays — `scrollbar.rs` still imports `KeyAction`/`handle_mouse`/
/// `tab_bar_hit` from `actions.rs` (plus `apply_action`, under `cfg(test)`)
/// — that's the one direct `use`-level edge this module boundary keeps.
/// `actions.rs` still reaches `ScrollDrag` indirectly, through the
/// `scroll_drag` field it types on `AppState` (defined in `mod.rs`, e.g.
/// `state.scroll_drag = None`; `actions.rs` never touches the
/// `ScrollbarHandle`/`FooterChip`-typed fields) — reading or writing a
/// field never requires importing its type, so this
/// move doesn't touch that coupling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrollTarget {
    /// Job console vertical (`console_scroll`).
    Console,
    /// Job console horizontal (`console_hscroll`).
    ConsoleH,
    /// Wide-layout LOGS dock (`dock_logs_scroll`, tail-anchored / inverted).
    DockLogs,
    /// Chat transcript (`chat_scroll`).
    Chat,
    /// Instance detail modal's launch_args/env_vars panes (`instance_detail_scroll`).
    InstanceDetail,
}

impl ScrollTarget {
    /// Whether this target's displayed position is tail-anchored (its track
    /// position is the inverse of its stored offset — see `DockLogs`'s doc
    /// comment). An exhaustive `match`, not an equality check against a
    /// single variant: the latter would let a future tail-anchored variant
    /// fall through to the non-inverted branch with no compiler signal.
    pub(crate) const fn is_tail_anchored(self) -> bool {
        match self {
            Self::DockLogs => true,
            Self::Console | Self::ConsoleH | Self::Chat | Self::InstanceDetail => false,
        }
    }

    /// Every variant, in declaration order — the one list a test iterates to
    /// mean "every `ScrollTarget`" (e.g. `scrollbar.rs`'s
    /// `scroll_target_variants_round_trip_through_dispatch`), instead of each
    /// call site re-typing its own copy that can silently drift from this
    /// enum. Not itself exhaustiveness-checked against the variant list —
    /// stable Rust has no mechanism for that without a derive macro this
    /// crate doesn't depend on — so a new variant still needs a manual
    /// addition here, same as any other list of all variants would.
    /// `cfg(test)`: no non-test code needs "every target" today.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 5] = [
        Self::Console,
        Self::ConsoleH,
        Self::DockLogs,
        Self::Chat,
        Self::InstanceDetail,
    ];
}

/// One selectable row of the Esc main menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuItem {
    Options,
    Help,
    Quit,
}

impl MenuItem {
    /// The text the menu draws for this row.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Options => "Options",
            Self::Help => "Help",
            Self::Quit => "Quit",
        }
    }
}

/// Esc-menu rows, top to bottom.
///
/// The one list the menu is built from: the wrap bound of
/// `KeyAction::MenuMove` and the row an activation runs (`app/actions.rs`),
/// and the rows, labels and reserved height `draw_menu` paints
/// (`ui/menu.rs`), all read it. A new row is added here and gets an
/// arm in the `KeyAction::MenuActivate` match, which the compiler requires
/// for every `MenuItem`. A `MenuItem` left out of this list is not caught by
/// the compiler (stable Rust cannot check that without a derive macro this
/// crate doesn't depend on), the same limit as `ScrollTarget::ALL` above.
pub const MENU_ITEMS: &[MenuItem] = &[MenuItem::Options, MenuItem::Help, MenuItem::Quit];

/// Command-palette destinations (label, tab).
pub const PALETTE_DESTS: &[(&str, ActiveTab)] = &[
    ("Home", ActiveTab::Home),
    ("ROCm", ActiveTab::Rocm),
    ("Serving", ActiveTab::Serving),
    ("Observe", ActiveTab::Observe),
    ("Chat", ActiveTab::Chat),
];

/// Options panel tabs.
pub const OPTIONS_TABS: &[&str] = &["General", "CPU", "GPU", "Engines"];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_support::args_with_anthropic_key;

    #[test]
    fn in_process_version_is_recognised_by_is_in_process() {
        let in_process = ConnState::Connected {
            host: "localhost".into(),
            version: ConnState::in_process_version("1.2.3"),
        };
        assert!(in_process.is_in_process());
        let daemon = ConnState::Connected {
            host: "localhost".into(),
            version: "1.2.3".into(),
        };
        assert!(!daemon.is_in_process());
    }

    #[test]
    fn from_digit_maps_five_to_chat() {
        // 5-tab digit map; Chat is now '5', '6'/'0' are out of range.
        assert_eq!(ActiveTab::from_digit('1'), Some(ActiveTab::Home));
        assert_eq!(ActiveTab::from_digit('5'), Some(ActiveTab::Chat));
        assert_eq!(ActiveTab::from_digit('6'), None);
        assert_eq!(ActiveTab::from_digit('0'), None);
    }

    #[test]
    fn format_mmss_renders_minutes_and_hours() {
        assert_eq!(format_mmss(0), "0:00");
        assert_eq!(format_mmss(7), "0:07");
        assert_eq!(format_mmss(65), "1:05");
        assert_eq!(format_mmss(599), "9:59");
        assert_eq!(format_mmss(3600), "1:00:00");
        assert_eq!(format_mmss(3661), "1:01:01");
    }

    // --- Slash-command dispatch (Phase 3 nav/session + read-only) ---

    // --- Focused host (Phase 2): default-off focus flag hosts one overlay ---

    #[test]
    fn resolved_args_focus_defaults_none() {
        // The focus flag is additive and off by default in every constructor, so
        // existing dash/chat behavior is byte-identical.
        assert!(args_with_anthropic_key(None).focus.is_none());
    }
}
