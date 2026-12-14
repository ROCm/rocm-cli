// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The live chat backend the tick loop owns: which [`AgentClient`] answers the
//! next chat turn, and the snapshot of the auto-detected local one that
//! `/provider local` restores. Split out of `app/event_loop.rs`, where the two
//! were loop locals threaded through the startup block and three drains.
//!
//! [`ChatRuntime::start`] resolves the backend once before the first frame, and
//! one `drain_*` method per one-shot edge on `AppState` (`provider_switch`,
//! `chat_endpoint_rebuild`, `chat_dispatch`) consumes that edge. The detect and
//! persist edges do not touch the backend and stay in `event_loop`.
//!
//! [`chat_error_message`] sits on the dispatch edge: it turns a failed round
//! trip into the line the transcript shows, rewriting a provider context
//! overflow into plain language and leaving every other error as it is.

use tokio::sync::mpsc;

use crate::agent::AgentClient;
use crate::client::ClientMsg;

use super::chat::{
    self, StartupChatOutcome, build_chat_agent, build_local_agent, detect_local_chat,
    discover_configured_chat_model, startup_chat_outcome,
};
use super::focus::should_skip_daemon;
use super::types::{ChatProvider, ChatTurn, NO_CHAT_BACKEND_MSG, ResolvedArgs};
use super::{AppState, ProviderSwitch};

type SharedAgent = std::sync::Arc<dyn AgentClient>;

/// Turn a backend error into the line the Chat tab shows.
///
/// Most errors are already readable and pass through unchanged. The one that
/// is not is a context overflow: the provider answers HTTP 400 with its own
/// JSON body, and the transcript used to show the whole thing — status line,
/// error type, token counts and all — which tells a user nothing about what
/// happened or what to do next. That one case is rewritten into a sentence
/// that names the cause and a way forward, and the raw body is logged so the
/// detail is still available in `rocm-cli.log`.
fn chat_error_message(raw: &str) -> String {
    let Some(message) = context_overflow_message(raw) else {
        return raw.to_owned();
    };
    // Only on the rewritten path: an error shown verbatim is already logged
    // by the backend, and this is the one case where what the user sees no
    // longer contains what a maintainer would need.
    tracing::warn!(error = %raw, "chat request exceeded the model's context");
    message
}

/// The plain-language form of a provider context-overflow error, or `None`
/// when `raw` is some other failure.
///
/// Matches on the provider's own error type rather than on the HTTP status:
/// a 400 covers many unrelated mistakes, and only this one has a cause the
/// user can act on. The token counts come out of the same body; a body that
/// omits them still gets the sentence, without the numbers.
///
/// The sentence does not blame a tool result: the body does not say whether
/// one was involved, and a small window (4,096 tokens, what Lemonade
/// auto-tuned on a Vega iGPU) is already full from the assistant's own
/// instructions and tool definitions before any tool runs. It names both
/// causes, so it is true for either.
fn context_overflow_message(raw: &str) -> Option<String> {
    if !raw.contains("exceed_context_size_error") {
        return None;
    }
    let counts = json_number_field(raw, "n_prompt_tokens")
        .zip(json_number_field(raw, "n_ctx"))
        .map(|(used, available)| {
            format!(
                " ({} of {} tokens)",
                group_thousands(used),
                group_thousands(available)
            )
        })
        .unwrap_or_default();
    Some(format!(
        "This request is larger than the model's context window{counts}. \
         The assistant's built-in instructions and any long ROCm check result \
         both count toward it. Try a more specific question, or use a model \
         served with a larger context."
    ))
}

/// Read `"<field>": <integer>` out of a JSON fragment embedded in a longer
/// message. Deliberately not a full parse: the body arrives wrapped in the
/// backend's own error prose, so there is no single value to deserialize.
fn json_number_field(raw: &str, field: &str) -> Option<u64> {
    let needle = format!("\"{field}\"");
    let after = raw.split_once(&needle)?.1;
    let after = after.trim_start().strip_prefix(':')?.trim_start();
    let digits = after
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|digits| !digits.is_empty())?;
    digits.parse().ok()
}

/// `53820` → `53,820`. The counts are the point of the message, and an
/// ungrouped five-digit number next to another one is hard to compare at a
/// glance.
fn group_thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(super) struct ChatRuntime {
    /// The backend the next submit is routed to; `None` when none could be
    /// built, in which case a submit surfaces an error turn.
    agent: Option<SharedAgent>,
    /// The auto-detected local backend, kept so `/provider local` can restore it
    /// after a switch to a remote provider. Without this, switching to OpenAI
    /// and back to local would leave `agent` pointing at the OpenAI backend
    /// (silent wrong-backend bug) — `build_chat_agent(Local)` returns `None` by
    /// design (Local is the backend built at startup), so the caller must restore the
    /// saved clone here. `Option<Arc<…>>` clone is a cheap Arc refcount bump.
    local_agent: Option<SharedAgent>,
}

impl ChatRuntime {
    /// Resolve the chat backend. `--chat-mock` short-circuits detection with a
    /// deterministic offline MockAgentClient (no live LLM, no network); otherwise
    /// we auto-detect the endpoint (the std-TCP probe runs once on a blocking
    /// thread before the first frame) and build the Rig backend.
    pub(super) async fn start(
        state: &mut AppState,
        args: &ResolvedArgs,
        chat_tx: &mpsc::UnboundedSender<ClientMsg>,
    ) -> Self {
        let agent: Option<SharedAgent> = if should_skip_daemon(args.focus) {
            // Focused host: Setup/Serve/Diagnose never chat. Skip endpoint detection
            // and backend construction entirely — no probe, no network, no OAuth
            // default. `chat_llm` stays `None` and the Chat tab is never drawn here.
            None
        } else if args.chat_mock {
            let mock_cfg = crate::llm::LlmConfig {
                base_url: "mock://offline-demo".to_string(),
                model: "mock-agent".to_string(),
                model_named: true,
                api_key: None,
                auth_header: None,
            };
            // The transcript title comes from the agent, not from this config
            // (`sync_active_model` → `transcript_title`), so the agent below is
            // given this config's own model rather than a second literal beside
            // it that could drift from it.
            let mock_model = mock_cfg.model.clone();
            state.set_chat_config(Some(mock_cfg), true);
            Some(std::sync::Arc::new(
                crate::agent::MockAgentClient::with_tool_call_and_approval_trigger(
                    "GPU-2 is running hot: 87% util, 71°C, drawing 250 W (90 GB/192 GB VRAM).",
                    "gpu_status",
                    "install the sdk",
                    crate::tool_exec::ApprovalIntent {
                        title: "Install TheRock ROCm SDK?".to_string(),
                        body: vec![
                            "install_sdk --channel release --format wheel --prefix ~/rocm-sdk"
                                .to_string(),
                        ],
                        name: "install_sdk".to_string(),
                        arguments: serde_json::json!({
                            "channel": "release",
                            "format": "wheel",
                            "prefix": "~/rocm-sdk",
                        }),
                    },
                    chat_tx.clone(),
                )
                .with_model(mock_model),
            ) as SharedAgent)
        } else {
            // An endpoint we launched ourselves (managed-services registry) takes
            // priority over the well-known default port — this is how a tool-launched
            // engine on a non-default port (e.g. vLLM on :11435) is found. It does
            // NOT override an explicitly configured `chat_url`/env URL, so config
            // precedence is preserved (we only consult the registry when neither is
            // set, i.e. where the well-known default would otherwise be probed).
            // When neither an explicit URL (CLI/config) nor an env URL is set, run
            // the SAME full local-engine detection the manual 'd' path uses:
            // registry-first (an engine we launched ourselves, on whatever port it
            // bound), then a probe of the well-known Lemonade/vLLM/rocm-serve
            // ports (parallelized — see `llm::detect_local_endpoint` — so a cold
            // start with no server doesn't pay 3x the probe timeout), plus a
            // best-effort served-model fetch. This is what lets a local server win
            // over the ChatGPT cloud default at startup instead of only the single
            // well-known :8000 port that a bare `resolve_llm_config` probe covers.
            //
            // Gate on `chat_api_key.is_none()` too: local detection returns a
            // keyless `detected_llm_config` (api_key/auth_header forced to None),
            // so firing it when the user configured a key would SILENTLY DROP that
            // key and 401 at request time. A configured key means "use my
            // configured backend", so skip the swap and let `resolve_llm_config`
            // carry the key through its normal precedence.
            let detection_ran = chat::should_detect_local_chat(
                args.chat_url.as_deref(),
                args.chat_env_url.as_deref(),
                args.chat_api_key.as_deref(),
            );
            let detected = if detection_ran {
                detect_local_chat(state.tool_executor.clone()).await
            } else {
                None
            };
            let probe_target = args
                .chat_url
                .clone()
                .or_else(|| args.chat_env_url.clone())
                .unwrap_or_else(|| crate::llm::DEFAULT_CHAT_BASE_URL.to_string());
            // A detected endpoint (managed or probed) is already verified. When
            // detection ran and found nothing it already probed the well-known
            // vLLM :8000 port (== `DEFAULT_CHAT_BASE_URL`), so re-probing the same
            // fallback target here is redundant and just burns another probe
            // timeout on a cold start — treat that as unreachable directly.
            // Otherwise (an explicit URL/env/key path) TCP-probe the target.
            let startup_outcome = startup_chat_outcome(detection_ran, detected.is_some());
            let probe_ok = match startup_outcome {
                StartupChatOutcome::Local => true,
                StartupChatOutcome::OAuth => false,
                StartupChatOutcome::Configured => tokio::task::spawn_blocking(move || {
                    crate::llm::probe_endpoint(&probe_target, crate::llm::PROBE_TIMEOUT)
                })
                .await
                .unwrap_or(false),
            };
            let llm = detected.or_else(|| {
                crate::llm::resolve_llm_config(
                    args.chat_url.as_deref(),
                    args.chat_model.as_deref(),
                    None,
                    None,
                    args.chat_api_key.as_deref(),
                    args.chat_env_url.as_deref(),
                    args.chat_auth_header.as_deref(),
                    probe_ok,
                )
            });
            // A *configured* URL (CLI/env) with no explicit model resolves to the
            // `local-model` placeholder, which 404s on servers that register the
            // model under its real id. Only the `Configured` outcome needs this — the `Local` outcome already
            // carries a `/v1/models`-discovered model from `detect_local_chat`, and
            // `OAuth` has no config. Discovery is gated inside the helper on
            // `probe_ok` (an unreachable endpoint is never probed nor replaced) and
            // on the absence of an explicit model (config precedence wins).
            let llm = match llm {
                Some(cfg) if startup_outcome == StartupChatOutcome::Configured => Some(
                    discover_configured_chat_model(cfg, args.chat_model.as_deref(), probe_ok).await,
                ),
                other => other,
            };
            state.set_chat_config(llm, args.chat_auto_consent);
            // No reachable local endpoint AND no key/url configured → the no-key
            // ChatGPT OAuth default (device-code login surfaced in the chat tab).
            // This restores the no-key login the vendored Codex path provided; it
            // takes NO api_key (env-only invariant untouched — OAuth, not a key).
            let no_key_no_endpoint = startup_outcome == StartupChatOutcome::OAuth;
            if no_key_no_endpoint {
                let oauth_tx = chat_tx.clone();
                crate::agent::ChatGptAgentClient::new(
                    args.chat_model.clone(),
                    args.inference_params(),
                    move |url, code| {
                        let _ = oauth_tx.send(ClientMsg::ChatReply {
                            text: format!(
                                "To enable chat, sign in to ChatGPT: open {url} and enter the code {code}"
                            ),
                        });
                    },
                    state.tool_executor.clone(),
                    Some(chat_tx.clone()),
                )
                .ok()
                .map(|c| c.with_preamble(args.chat_system_prompt.clone()))
                .map(|c| std::sync::Arc::new(c) as SharedAgent)
            } else {
                // A build failure leaves `agent` None; a submit surfaces an error turn.
                match &state.chat_llm {
                    Some(cfg) => build_local_agent(
                        cfg.clone(),
                        args.inference_params(),
                        state.tool_executor.clone(),
                        chat_tx.clone(),
                        args.chat_system_prompt.clone(),
                    )
                    .ok(),
                    None => None,
                }
            }
        };

        let local_agent = agent.clone();
        let rt = Self { agent, local_agent };
        rt.sync_active_model(state);
        rt
    }

    /// Mirror the live backend's model id onto `AppState` for the renderer,
    /// which cannot reach the agent (it lives here, not on the state).
    ///
    /// Called at every site that assigns `self.agent`, and reading from
    /// whichever agent ended up installed, so the revert-on-failure paths need
    /// no handling of their own.
    fn sync_active_model(&self, state: &mut AppState) {
        state.chat_active_model = self.agent.as_ref().map(|a| a.model().to_string());
        state.chat_model_is_placeholder = self
            .agent
            .as_ref()
            .is_some_and(|a| a.model_is_placeholder());
    }

    /// Drain a `/provider` switch (Phase 8). Rebuild the live `agent` for the
    /// newly-selected backend. `Local` restores the backend `start` saved
    /// (it owns the auto-detect probe). `Openai`/`Anthropic` are built
    /// from `ResolvedArgs` keys (in-process seam, never argv). A build failure
    /// (e.g. missing key) leaves `agent` unchanged and surfaces an actionable
    /// error turn. Construction only — no network until the next submit.
    pub(super) fn drain_provider_switch(
        &mut self,
        state: &mut AppState,
        args: &ResolvedArgs,
        chat_tx: &mpsc::UnboundedSender<ClientMsg>,
    ) {
        if let Some(ProviderSwitch { previous, target }) = state.provider_switch.take() {
            match target {
                ChatProvider::Local => {
                    // Restore the auto-detected local backend saved in
                    // `ChatRuntime::start`. `build_chat_agent(Local)` returns None by
                    // design, so the restore must happen here — otherwise a prior
                    // `/provider openai` would leave requests routed to OpenAI.
                    self.agent = self.local_agent.clone();
                    state
                        .chat
                        .push(ChatTurn::system("switched to local".to_string()));
                }
                ChatProvider::Openai | ChatProvider::Anthropic => {
                    if let Some(new_agent) =
                        build_chat_agent(target, args, state.tool_executor.clone(), chat_tx.clone())
                    {
                        self.agent = Some(new_agent);
                        state
                            .chat
                            .push(ChatTurn::system(format!("switched to {}", target.label())));
                    } else {
                        // Revert the optimistic `active_provider` set by the slash
                        // handler back to the provider active BEFORE the switch
                        // attempt — not unconditionally Local — so the displayed
                        // provider stays honest (e.g. a failed openai→anthropic
                        // switch stays on openai). `agent` is never reassigned on a
                        // failed build, so it already matches `previous`; the two
                        // stay consistent (no stale-remote routing under a wrong
                        // label).
                        state.active_provider = previous;
                        state.forget_chat_probe();
                        if previous == ChatProvider::Local {
                            // The revert lands back on the local endpoint with
                            // no verdict, and the user never left the Chat tab,
                            // so nothing else would ask — same gap the slash
                            // handler closes for a deliberate switch back.
                            state.on_local_provider_restored();
                        }
                        let hint = if target == ChatProvider::Anthropic {
                            "anthropic requires ANTHROPIC_API_KEY in env or secure store"
                        } else {
                            "openai requires OPENAI_API_KEY in the environment"
                        };
                        state.chat.push(ChatTurn::error(format!(
                            "could not switch to {}: {hint}",
                            target.label()
                        )));
                    }
                }
            }
            self.sync_active_model(state);
        }
    }

    /// Drain the endpoint-rebuild edge (Phase 8 sibling). An accepted
    /// detected-local offer must re-point the LIVE `agent` — and the
    /// `/provider local` restore snapshot — at the new local backend.
    /// `accept_detect_offer` swaps `chat_llm` to the auth-free local config
    /// but stays I/O-free, so without this the stale startup agent keeps
    /// routing chat to the cloud gateway (wrong-backend 401 bug). The edge
    /// carries everything the optimistic switch replaced — the provider, the
    /// endpoint, and the registry latch
    /// ([`ChatEndpointRebuild`](super::types::ChatEndpointRebuild)); on failure
    /// we put all three back (mirrors the `provider_switch` drain, including
    /// its re-arm of the liveness question when the revert lands back on
    /// `Local`) so the tab never shows `Local` while `agent` still points
    /// elsewhere, and no liveness question is ever asked about an endpoint the
    /// chat does not use. Construction only — no network until submit.
    ///
    /// Only the failure arm re-arms the liveness question, and that is
    /// deliberate rather than the same gap left half-closed.
    /// [`AppState::accept_detect_offer`] — the only thing that raises this
    /// edge — asks on its way out, and `event_loop` drains this edge *before*
    /// `chat_probe_dispatch`, so on success the question it raised is still
    /// standing and goes out against the endpoint just accepted; asking again
    /// here could only no-op against `chat_probing`. The revert is different
    /// because `forget_chat_probe` withdraws that question, which is precisely
    /// what would otherwise leave nothing asking.
    pub(super) fn drain_endpoint_rebuild(
        &mut self,
        state: &mut AppState,
        args: &ResolvedArgs,
        chat_tx: &mpsc::UnboundedSender<ClientMsg>,
    ) {
        if let Some(replaced) = state.chat_endpoint_rebuild.take() {
            // `revert` restores the optimistic switch and surfaces an actionable
            // error turn so the tab does not sit on `Local` with the old agent.
            let revert = |state: &mut AppState, msg: String| {
                state.active_provider = replaced.provider;
                // The endpoint goes back with the provider. The build failed,
                // so `agent`/`local_agent` are still the ones built from the
                // endpoint `accept_detect_offer` replaced; leaving `chat_llm`
                // on the failed candidate would aim every later liveness
                // question — the probe's `base_url` and the registry's port
                // correlation alike — at an address the chat does not use, so
                // a healthy chat could be reported stopped and its messages
                // refused. Restored *before* `on_local_provider_restored`
                // below, which asks about whatever `chat_llm` then holds.
                state.chat_llm.clone_from(&replaced.llm);
                state.chat_endpoint_managed = replaced.endpoint_managed;
                // The registry's opinion goes back with the latch it is read
                // beside: restoring only the latch would leave the old
                // endpoint watched against what was last seen on the failed
                // candidate's port, and `refresh_chat_endpoint_health` would
                // read a change where nothing moved, or miss one where it did.
                state.chat_endpoint_registered = replaced.endpoint_registered;
                state.forget_chat_probe();
                if replaced.provider == ChatProvider::Local {
                    // `accept_detect_offer` captures the provider *before* forcing
                    // `Local`, so `Local` is reachable here: `/detect` run from a
                    // chat already on the local provider, then accepted. The
                    // revert then lands back on `Local` with the verdict
                    // discarded and the user still on the Chat tab, so nothing
                    // else asks — and `chat_endpoint_health` falls through to a
                    // registry that reports `Serving` for any endpoint it never
                    // tracked, letting a message dispatch against an endpoint
                    // whose liveness was never established. Same gap
                    // `drain_provider_switch` closes on its own revert.
                    state.on_local_provider_restored();
                }
                state.chat.push(ChatTurn::error(msg));
            };
            match state.chat_llm.clone() {
                Some(cfg) => {
                    match build_local_agent(
                        cfg,
                        args.inference_params(),
                        state.tool_executor.clone(),
                        chat_tx.clone(),
                        args.chat_system_prompt.clone(),
                    ) {
                        Ok(arc) => {
                            self.agent = Some(arc.clone());
                            // Refresh the restore snapshot so a later `/provider
                            // local` restores THIS accepted backend, not the
                            // stale startup one.
                            self.local_agent = Some(arc);
                            state
                                .chat
                                .push(ChatTurn::system("switched to local".to_string()));
                        }
                        Err(e) => revert(
                            state,
                            format!("could not switch to the detected local endpoint: {e}"),
                        ),
                    }
                }
                // Edge raised but `chat_llm` is None (shouldn't happen after a
                // real accept, but don't leave the tab stuck on `Local` with the
                // old agent and no feedback).
                None => revert(
                    state,
                    "could not switch to the detected local endpoint: no endpoint configured"
                        .to_string(),
                ),
            }
            self.sync_active_model(state);
        }
    }

    /// Spawn the agent round-trip on the submit edge — keeps `apply_action`
    /// I/O-free. `chat_dispatch` is raised once by `submit_chat`; consume it
    /// so the in-flight request is spawned exactly once (not every tick).
    pub(super) fn drain_dispatch(
        &self,
        state: &mut AppState,
        chat_tx: &mpsc::UnboundedSender<ClientMsg>,
    ) {
        if state.chat_dispatch {
            state.chat_dispatch = false;
            match self.agent.clone() {
                Some(agent) => {
                    let history = state.chat.clone();
                    let snapshot = state.state_snapshot();
                    let reply_tx = chat_tx.clone();
                    tokio::spawn(async move {
                        let msg = match agent.complete(&history, snapshot).await {
                            Ok(text) => ClientMsg::ChatReply { text },
                            Err(e) => ClientMsg::ChatError {
                                message: chat_error_message(&e.to_string()),
                            },
                        };
                        let _ = reply_tx.send(msg);
                    });
                }
                None => state.on_chat_error(NO_CHAT_BACKEND_MSG.to_string()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::super::test_support::{args_with_anthropic_key, st};
    use super::super::types::{ChatEndpointRebuild, Focus};
    use super::*;
    use crate::agent::MockAgentClient;
    use crate::app::{ChatConsent, ChatProbe, ChatRole};

    fn mock(reply: &str) -> SharedAgent {
        Arc::new(MockAgentClient::new(reply))
    }

    fn is(slot: Option<&SharedAgent>, agent: &SharedAgent) -> bool {
        slot.is_some_and(|a| Arc::ptr_eq(a, agent))
    }

    fn channel() -> (
        mpsc::UnboundedSender<ClientMsg>,
        mpsc::UnboundedReceiver<ClientMsg>,
    ) {
        mpsc::unbounded_channel()
    }

    fn last_turn(state: &AppState) -> &ChatTurn {
        state.chat.last().expect("a transcript turn was pushed")
    }

    /// An endpoint at `base_url`, optionally carrying an auth header. A header
    /// name `http::HeaderName` rejects is how a build is made to fail on
    /// demand — a stand-in, since a detected endpoint is auth-free in
    /// practice, but it is the only deterministic way into the `Err` arm.
    fn endpoint(base_url: &str, auth_header: Option<&str>) -> crate::llm::LlmConfig {
        crate::llm::LlmConfig {
            base_url: base_url.to_string(),
            model: "m".to_string(),
            model_named: true,
            api_key: auth_header.map(|_| "k".to_string()),
            auth_header: auth_header.map(ToString::to_string),
        }
    }

    /// The rebuild edge for a test that cares only about the provider half of
    /// what the optimistic switch replaced. Tests about the endpoint half
    /// build the payload themselves.
    fn rebuild_from(provider: ChatProvider) -> ChatEndpointRebuild {
        ChatEndpointRebuild {
            provider,
            llm: None,
            endpoint_managed: false,
            endpoint_registered: None,
        }
    }

    async fn next_msg(rx: &mut mpsc::UnboundedReceiver<ClientMsg>) -> ClientMsg {
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a chat message arrives within 5 s")
            .expect("the channel stays open")
    }

    // --- start ---------------------------------------------------------------

    #[tokio::test]
    async fn a_focused_host_builds_no_backend_and_leaves_chat_unconfigured() {
        let mut s = st();
        let (tx, _rx) = channel();
        let mut args = args_with_anthropic_key(None);
        args.focus = Some(Focus::Examine);
        // `chat_mock` would build an agent if the focus gate were skipped.
        args.chat_mock = true;

        let rt = ChatRuntime::start(&mut s, &args, &tx).await;

        assert!(rt.agent.is_none() && rt.local_agent.is_none());
        assert!(s.chat_llm.is_none());
        assert_eq!(s.chat_consent, ChatConsent::Unavailable);
    }

    #[tokio::test]
    async fn chat_mock_builds_the_offline_agent_with_consent_and_saves_it_as_the_local_one() {
        let mut s = st();
        let (tx, mut rx) = channel();
        let mut args = args_with_anthropic_key(None);
        args.chat_mock = true;

        let rt = ChatRuntime::start(&mut s, &args, &tx).await;

        let agent = rt.agent.clone().expect("the mock backend is built");
        assert!(
            is(rt.local_agent.as_ref(), &agent),
            "`/provider local` restores it"
        );
        let cfg = s.chat_llm.as_ref().expect("the mock config is installed");
        assert_eq!(cfg.base_url, "mock://offline-demo");
        assert_eq!(cfg.model, "mock-agent");
        assert_eq!(s.chat_consent, ChatConsent::Accepted);
        // Startup is the first thing a user sees, so the name has to be
        // published here and not only once a switch republishes it.
        assert_eq!(
            s.chat_active_model.as_deref(),
            Some("mock-agent"),
            "startup publishes the backend's model for the chat tab to name, \
             and it is the one the mock endpoint advertises"
        );

        let reply = agent
            .complete(&[ChatTurn::user("hello")], s.state_snapshot())
            .await
            .unwrap();
        assert!(reply.contains("GPU-2 is running hot"), "got: {reply}");

        // The approval trigger is wired to the loop's chat channel.
        agent
            .complete(
                &[ChatTurn::user("Please install the SDK")],
                s.state_snapshot(),
            )
            .await
            .unwrap();
        match rx.try_recv() {
            Ok(ClientMsg::ChatApprovalRequired { intent }) => {
                assert_eq!(intent.name, "install_sdk");
            }
            _ => panic!("the approval request must reach the loop's chat channel"),
        }
    }

    #[tokio::test]
    async fn an_explicit_endpoint_is_used_without_local_detection() {
        // An unreachable loopback URL: the probe is refused at once, so nothing
        // is detected, and the configured URL is carried through as the backend.
        let mut s = st();
        let (tx, _rx) = channel();
        let mut args = args_with_anthropic_key(None);
        args.chat_url = Some("http://127.0.0.1:1/v1".to_string());
        args.chat_model = Some("my-model".to_string());

        let rt = ChatRuntime::start(&mut s, &args, &tx).await;

        let cfg = s
            .chat_llm
            .as_ref()
            .expect("the configured endpoint is kept");
        assert_eq!(cfg.base_url, "http://127.0.0.1:1/v1");
        assert_eq!(cfg.model, "my-model");
        assert_eq!(s.chat_consent, ChatConsent::Pending, "no --chat-yes");
        let agent = rt.agent.clone().expect("a backend is built for it");
        assert!(is(rt.local_agent.as_ref(), &agent));

        args.chat_auto_consent = true;
        let mut s2 = st();
        let _ = ChatRuntime::start(&mut s2, &args, &tx).await;
        assert_eq!(s2.chat_consent, ChatConsent::Accepted, "--chat-yes");
    }

    // --- drain_provider_switch -----------------------------------------------

    #[test]
    fn switching_to_a_keyed_remote_provider_replaces_only_the_live_agent() {
        let (tx, _rx) = channel();
        let local = mock("local");
        let mut rt = ChatRuntime {
            agent: Some(local.clone()),
            local_agent: Some(local.clone()),
        };
        let mut s = st();
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Local,
            target: ChatProvider::Anthropic,
        });
        let args = args_with_anthropic_key(Some("dummy-anthropic-key"));

        rt.drain_provider_switch(&mut s, &args, &tx);

        assert!(s.provider_switch.is_none(), "the edge is consumed");
        assert!(!is(rt.agent.as_ref(), &local), "the live agent was rebuilt");
        assert!(rt.agent.is_some());
        assert!(
            is(rt.local_agent.as_ref(), &local),
            "the restore snapshot is kept"
        );
        assert_eq!(last_turn(&s), &ChatTurn::system("switched to anthropic"));
    }

    #[test]
    fn a_failed_switch_keeps_the_agent_and_reverts_to_the_previous_provider() {
        let (tx, _rx) = channel();
        let current = mock("openai-backed");
        let mut rt = ChatRuntime {
            agent: Some(current.clone()),
            local_agent: None,
        };
        let mut s = st();
        // The slash handler optimistically set Anthropic; Openai was active.
        s.active_provider = ChatProvider::Anthropic;
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Openai,
            target: ChatProvider::Anthropic,
        });
        let args = args_with_anthropic_key(None);

        rt.drain_provider_switch(&mut s, &args, &tx);

        assert!(
            is(rt.agent.as_ref(), &current),
            "no stale-remote re-routing"
        );
        assert_eq!(
            s.active_provider,
            ChatProvider::Openai,
            "not forced to Local"
        );
        assert_eq!(last_turn(&s).role, ChatRole::Error);
        assert_eq!(
            last_turn(&s).content,
            "could not switch to anthropic: anthropic requires ANTHROPIC_API_KEY in env or secure store"
        );

        // The OpenAI hint names its own variable.
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Local,
            target: ChatProvider::Openai,
        });
        rt.drain_provider_switch(&mut s, &args, &tx);
        assert_eq!(
            last_turn(&s).content,
            "could not switch to openai: openai requires OPENAI_API_KEY in the environment"
        );
    }

    /// A failed switch reverts to the provider that was active before it, and
    /// where that is `Local` the revert lands back on the local endpoint with
    /// the verdict already discarded. Nothing else asks while the user stays on
    /// the Chat tab, so without a fresh question the registry-only fallback
    /// reports an endpoint it never tracked as serving.
    #[test]
    fn a_failed_switch_back_to_local_asks_the_endpoint_again() {
        let (tx, _rx) = channel();
        let local = mock("local");
        let mut rt = ChatRuntime {
            agent: Some(local.clone()),
            local_agent: Some(local),
        };
        let mut s = st();
        s.set_chat_config(
            Some(crate::llm::LlmConfig {
                base_url: "http://127.0.0.1:8000/v1".into(),
                model: "m".into(),
                model_named: true,
                api_key: None,
                auth_header: None,
            }),
            true,
        );
        // The slash handler optimistically set Anthropic; Local was active.
        s.active_provider = ChatProvider::Anthropic;
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Local,
            target: ChatProvider::Anthropic,
        });
        s.chat_probe_dispatch = false;
        s.chat_probing = false;

        rt.drain_provider_switch(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(s.active_provider, ChatProvider::Local, "precondition");
        assert!(
            s.chat_probe_dispatch,
            "the revert must ask the local endpoint afresh"
        );
        assert!(s.chat_probing);
    }

    /// The stand-in travels as a flag on the config, not as a recognisable
    /// string, so a model genuinely called `local-model` is reported as named.
    #[test]
    fn whether_the_model_is_a_stand_in_follows_the_config_not_the_id() {
        let agent_for = |model: &str, model_named: bool| -> SharedAgent {
            Arc::new(
                crate::agent::RigAgentClient::new(
                    crate::llm::LlmConfig {
                        base_url: "http://127.0.0.1:8000/v1".to_string(),
                        model: model.to_string(),
                        model_named,
                        api_key: None,
                        auth_header: None,
                    },
                    crate::agent::InferenceParams::default(),
                    None,
                    None,
                )
                .expect("build rig client"),
            )
        };

        // Nothing named one: the endpoint stayed silent and the resolver's
        // stand-in went on the wire.
        let mut s = st();
        ChatRuntime {
            agent: Some(agent_for(crate::llm::DEFAULT_CHAT_MODEL, false)),
            local_agent: None,
        }
        .sync_active_model(&mut s);
        assert!(s.chat_model_is_placeholder);

        // The same id, but configured or reported by name — captioning this
        // "the endpoint reported no model" would be false.
        let mut s = st();
        ChatRuntime {
            agent: Some(agent_for(crate::llm::DEFAULT_CHAT_MODEL, true)),
            local_agent: None,
        }
        .sync_active_model(&mut s);
        assert!(!s.chat_model_is_placeholder);
    }

    #[test]
    fn switching_provider_republishes_the_model_the_new_backend_sends() {
        let (tx, _rx) = channel();
        let local: SharedAgent = Arc::new(MockAgentClient::new("local").with_model("Llama-3.2-3B"));
        let mut rt = ChatRuntime {
            agent: Some(local.clone()),
            local_agent: Some(local),
        };
        let mut s = st();
        s.chat_active_model = Some("Llama-3.2-3B".to_string());
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Local,
            target: ChatProvider::Anthropic,
        });

        rt.drain_provider_switch(&mut s, &args_with_anthropic_key(Some("dummy-key")), &tx);

        // The renderer reads this field; left stale it would keep naming the
        // local model while Anthropic answers.
        assert_eq!(
            s.chat_active_model.as_deref(),
            rt.agent.as_ref().map(|a| a.model()),
            "the published model follows the installed backend"
        );
        assert_ne!(s.chat_active_model.as_deref(), Some("Llama-3.2-3B"));
    }

    #[test]
    fn a_failed_switch_leaves_the_published_model_on_the_backend_still_serving() {
        let (tx, _rx) = channel();
        let current: SharedAgent = Arc::new(MockAgentClient::new("r").with_model("gpt-5"));
        let mut rt = ChatRuntime {
            agent: Some(current),
            local_agent: None,
        };
        let mut s = st();
        // Deliberately stale, and different from what the serving backend
        // reports: a drain that republishes must correct it to "gpt-5", and
        // one that skips the sync leaves this untouched. Seeding it with
        // "gpt-5" instead would pass either way.
        s.chat_active_model = Some("stale-from-an-earlier-switch".to_string());
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Openai,
            target: ChatProvider::Anthropic,
        });

        // No key, so the build fails and `agent` is never reassigned.
        rt.drain_provider_switch(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            s.chat_active_model.as_deref(),
            Some("gpt-5"),
            "a failed switch still republishes the backend that is serving, so \
             the chat never names one that is not answering"
        );
    }

    /// The revert puts the previous provider back, and the liveness verdict
    /// has to go back with it. The optimistic switch already discarded the
    /// verdict taken against the local endpoint; a `Down` re-established by an
    /// answer still in flight, or left over, would report the restored backend
    /// dead without anything having asked the endpoint it is now using.
    #[test]
    fn a_failed_switch_discards_the_liveness_verdict_along_with_the_provider() {
        let (tx, _rx) = channel();
        let current = mock("openai-backed");
        let mut rt = ChatRuntime {
            agent: Some(current),
            local_agent: None,
        };
        let mut s = st();
        s.active_provider = ChatProvider::Anthropic; // the optimistic switch
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Local,
            target: ChatProvider::Anthropic,
        });
        s.chat_probe = ChatProbe::Down;
        s.chat_probing = true;

        rt.drain_provider_switch(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            s.active_provider,
            ChatProvider::Local,
            "precondition: the keyless switch failed and reverted"
        );
        assert_eq!(s.chat_probe, ChatProbe::Unknown);
        assert!(
            !s.chat_probing,
            "and the stale question is no longer counted as in flight"
        );
    }

    /// Same rule on the other revert path: the detected endpoint could not be
    /// built, so the provider goes back and the verdict about the endpoint
    /// that acceptance discarded must not be the one left standing.
    #[test]
    fn a_failed_endpoint_rebuild_discards_the_liveness_verdict_along_with_the_provider() {
        let (tx, _rx) = channel();
        let stale = mock("cloud");
        let mut rt = ChatRuntime {
            agent: Some(stale.clone()),
            local_agent: Some(stale),
        };
        let mut s = st();
        s.chat_llm = None;
        s.chat_endpoint_rebuild = Some(rebuild_from(ChatProvider::Anthropic));
        s.active_provider = ChatProvider::Local; // the optimistic switch
        s.chat_probe = ChatProbe::Down;
        s.chat_probing = true;

        rt.drain_endpoint_rebuild(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            s.active_provider,
            ChatProvider::Anthropic,
            "precondition: the rebuild failed and reverted"
        );
        assert_eq!(s.chat_probe, ChatProbe::Unknown);
        assert!(
            !s.chat_probing,
            "and the stale question is no longer counted as in flight"
        );
    }

    #[test]
    fn switching_back_to_local_restores_the_saved_local_agent() {
        let (tx, _rx) = channel();
        let local = mock("local");
        let remote = mock("remote");
        let mut rt = ChatRuntime {
            agent: Some(remote),
            local_agent: Some(local.clone()),
        };
        let mut s = st();
        s.provider_switch = Some(ProviderSwitch {
            previous: ChatProvider::Openai,
            target: ChatProvider::Local,
        });
        let args = args_with_anthropic_key(None);

        rt.drain_provider_switch(&mut s, &args, &tx);

        assert!(is(rt.agent.as_ref(), &local));
        assert_eq!(last_turn(&s), &ChatTurn::system("switched to local"));
    }

    #[test]
    fn a_provider_drain_with_no_switch_pending_changes_nothing() {
        let (tx, _rx) = channel();
        let local = mock("local");
        let mut rt = ChatRuntime {
            agent: Some(local.clone()),
            local_agent: Some(local.clone()),
        };
        let mut s = st();
        rt.drain_provider_switch(&mut s, &args_with_anthropic_key(None), &tx);
        assert!(is(rt.agent.as_ref(), &local));
        assert!(s.chat.is_empty());
    }

    // --- drain_endpoint_rebuild ----------------------------------------------

    #[test]
    fn an_accepted_local_endpoint_repoints_the_agent_and_the_restore_snapshot() {
        let (tx, _rx) = channel();
        let stale = mock("cloud");
        let mut rt = ChatRuntime {
            agent: Some(stale.clone()),
            local_agent: Some(stale.clone()),
        };
        let mut s = st();
        s.chat_llm = Some(crate::llm::LlmConfig {
            base_url: "http://127.0.0.1:8000/v1".to_string(),
            model: "m".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        });
        s.chat_endpoint_rebuild = Some(rebuild_from(ChatProvider::Openai));
        s.active_provider = ChatProvider::Local;
        let args = args_with_anthropic_key(None);

        rt.drain_endpoint_rebuild(&mut s, &args, &tx);

        assert!(s.chat_endpoint_rebuild.is_none(), "the edge is consumed");
        let rebuilt = rt.agent.clone().expect("a new local backend is built");
        assert!(
            !Arc::ptr_eq(&rebuilt, &stale),
            "not the stale startup agent"
        );
        assert!(
            is(rt.local_agent.as_ref(), &rebuilt),
            "snapshot refreshed too"
        );
        assert_eq!(
            s.active_provider,
            ChatProvider::Local,
            "no revert on success"
        );
        assert_eq!(last_turn(&s), &ChatTurn::system("switched to local"));
    }

    #[test]
    fn accepting_a_detected_endpoint_republishes_its_model() {
        let (tx, _rx) = channel();
        let stale: SharedAgent = Arc::new(MockAgentClient::new("cloud").with_model("gpt-5"));
        let mut rt = ChatRuntime {
            agent: Some(stale.clone()),
            local_agent: Some(stale),
        };
        let mut s = st();
        s.chat_active_model = Some("gpt-5".to_string());
        s.chat_llm = Some(crate::llm::LlmConfig {
            base_url: "http://127.0.0.1:13305/v1".to_string(),
            model: "Qwen3-Coder-30B".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        });
        s.chat_endpoint_rebuild = Some(rebuild_from(ChatProvider::Openai));
        s.active_provider = ChatProvider::Local;

        rt.drain_endpoint_rebuild(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            s.chat_active_model.as_deref(),
            Some("Qwen3-Coder-30B"),
            "the newly accepted engine's model is what the chat now names"
        );
    }

    /// `accept_detect_offer` captures the provider active *before* it forces
    /// `Local`, so a `/detect accept` from a chat already on `Local` carries
    /// `Local` as `previous`. A failed rebuild then reverts to `Local` with the
    /// verdict discarded and the user still on the Chat tab — the sibling case
    /// `drain_provider_switch` already re-arms for, and the one
    /// `drain_endpoint_rebuild`'s own doc comment claimed parity on.
    ///
    /// The build is made to fail with a header name `http::HeaderName` rejects
    /// (see [`endpoint`]). That is a stand-in — a detected endpoint is
    /// auth-free in practice — but it is the only deterministic way into the
    /// `Err` arm, and the arm is what is under test, not the reason it was
    /// taken.
    ///
    /// The candidate and the endpoint it replaced are given **different**
    /// addresses on purpose. Sharing one would let this pass while the revert
    /// left `chat_llm` on the failed candidate, since the question would then
    /// be raised about an address that happened to be the right one anyway —
    /// which is exactly how that gap went unnoticed.
    #[test]
    fn a_failed_rebuild_back_onto_local_asks_the_endpoint_it_kept_using() {
        let (tx, _rx) = channel();
        let stale = mock("cloud");
        let mut rt = ChatRuntime {
            agent: Some(stale.clone()),
            local_agent: Some(stale),
        };
        let mut s = st();
        s.chat_consent = crate::app::ChatConsent::Accepted;
        s.chat_llm = Some(endpoint(
            "http://127.0.0.1:8001/v1",
            Some("not a header name"),
        ));
        s.chat_endpoint_rebuild = Some(ChatEndpointRebuild {
            provider: ChatProvider::Local,
            llm: Some(endpoint("http://127.0.0.1:8000/v1", None)),
            endpoint_managed: true,
            endpoint_registered: Some(crate::app::ChatEndpointHealth::Serving),
        });
        s.active_provider = ChatProvider::Local;

        rt.drain_endpoint_rebuild(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            last_turn(&s).role,
            ChatRole::Error,
            "precondition: the rebuild failed and reverted"
        );
        assert_eq!(s.active_provider, ChatProvider::Local);
        assert!(
            s.chat_probe_dispatch,
            "a revert onto the local endpoint must ask it whether it serves; \
             nothing else will while the user stays on the tab"
        );
        assert!(s.chat_probing);
        assert_eq!(
            s.chat_llm.as_ref().map(|c| c.base_url.as_str()),
            Some("http://127.0.0.1:8000/v1"),
            "and it must ask about the endpoint the live agent is still on, \
             not the candidate that failed to build"
        );
        assert!(
            s.chat_endpoint_managed,
            "the old endpoint's registry history comes back with it; cleared, \
             a later disappearance of its port reads as never-watched"
        );
    }

    /// The same rule driven the way a user reaches it, rather than from a
    /// hand-built edge: `/detect accept` swaps `chat_llm` to the candidate
    /// optimistically, and the rebuild that follows fails. The live `agent` is
    /// then still the one built from the endpoint the accept replaced, so the
    /// endpoint has to go back with it — `chat_llm` is what
    /// `ask_whether_endpoint_serves` asks about and what
    /// `chat_endpoint_port` correlates the registry against, and left on the
    /// failed candidate both would be judging an address the chat never uses.
    #[test]
    fn a_failed_accept_leaves_the_endpoint_the_agent_is_built_from() {
        let (tx, _rx) = channel();
        let live = mock("local");
        let mut rt = ChatRuntime {
            agent: Some(live.clone()),
            local_agent: Some(live.clone()),
        };
        let mut s = st();
        s.chat_consent = crate::app::ChatConsent::Accepted;
        s.active_provider = ChatProvider::Local;
        s.chat_llm = Some(endpoint("http://127.0.0.1:8000/v1", None));
        s.chat_endpoint_managed = true;
        s.chat_endpoint_registered = Some(crate::app::ChatEndpointHealth::Serving);
        s.chat_detect_offer = Some(endpoint(
            "http://127.0.0.1:13305/v1",
            Some("not a header name"),
        ));

        s.accept_detect_offer();
        assert_eq!(
            s.chat_llm.as_ref().map(|c| c.base_url.as_str()),
            Some("http://127.0.0.1:13305/v1"),
            "precondition: the accept swapped the endpoint optimistically"
        );
        assert_eq!(
            s.chat_endpoint_registered, None,
            "precondition: and dropped the registry's opinion about the old port"
        );

        rt.drain_endpoint_rebuild(&mut s, &args_with_anthropic_key(None), &tx);

        assert_eq!(
            last_turn(&s).role,
            ChatRole::Error,
            "precondition: the rebuild failed"
        );
        assert!(
            is(rt.agent.as_ref(), &live) && is(rt.local_agent.as_ref(), &live),
            "precondition: the live agent was never repointed"
        );
        assert_eq!(
            s.chat_llm.as_ref().map(|c| c.base_url.as_str()),
            Some("http://127.0.0.1:8000/v1"),
            "so the endpoint every liveness question reads must be that agent's"
        );
        assert!(s.chat_endpoint_managed, "with its registry history intact");
        assert_eq!(
            s.chat_endpoint_registered,
            Some(crate::app::ChatEndpointHealth::Serving),
            "and the opinion that history is compared against, or the next \
             refresh reads a change where nothing moved"
        );
    }

    #[test]
    fn a_rebuild_with_no_endpoint_reverts_the_provider_and_keeps_the_agent() {
        let (tx, _rx) = channel();
        let stale = mock("cloud");
        let mut rt = ChatRuntime {
            agent: Some(stale.clone()),
            local_agent: Some(stale.clone()),
        };
        let mut s = st();
        s.chat_llm = None;
        s.chat_endpoint_rebuild = Some(rebuild_from(ChatProvider::Anthropic));
        s.active_provider = ChatProvider::Local; // the optimistic switch
        let args = args_with_anthropic_key(None);

        rt.drain_endpoint_rebuild(&mut s, &args, &tx);

        assert!(s.chat_endpoint_rebuild.is_none());
        assert_eq!(s.active_provider, ChatProvider::Anthropic);
        assert!(is(rt.agent.as_ref(), &stale) && is(rt.local_agent.as_ref(), &stale));
        assert_eq!(last_turn(&s).role, ChatRole::Error);
        assert_eq!(
            last_turn(&s).content,
            "could not switch to the detected local endpoint: no endpoint configured"
        );
    }

    // --- drain_dispatch ------------------------------------------------------

    #[tokio::test]
    async fn a_submit_spawns_exactly_one_round_trip_and_posts_the_reply() {
        let (tx, mut rx) = channel();
        let rt = ChatRuntime {
            agent: Some(mock("pong")),
            local_agent: None,
        };
        let mut s = st();
        s.chat.push(ChatTurn::user("ping"));
        s.chat_dispatch = true;

        rt.drain_dispatch(&mut s, &tx);

        assert!(!s.chat_dispatch, "the edge is consumed");
        match next_msg(&mut rx).await {
            ClientMsg::ChatReply { text } => assert_eq!(text, "pong"),
            _ => panic!("expected the agent's reply"),
        }
        // No edge raised: a second drain must not spawn another request.
        rt.drain_dispatch(&mut s, &tx);
        assert!(
            tokio::time::timeout(Duration::from_millis(150), rx.recv())
                .await
                .is_err(),
            "no second round-trip"
        );
    }

    #[tokio::test]
    async fn a_failing_agent_posts_an_error_message() {
        let (tx, mut rx) = channel();
        let rt = ChatRuntime {
            agent: Some(Arc::new(MockAgentClient::failing())),
            local_agent: None,
        };
        let mut s = st();
        s.chat.push(ChatTurn::user("ping"));
        s.chat_dispatch = true;

        rt.drain_dispatch(&mut s, &tx);

        match next_msg(&mut rx).await {
            ClientMsg::ChatError { message } => {
                assert!(message.contains("mock failure"), "got: {message}");
            }
            _ => panic!("expected an error message"),
        }
    }

    // --- error messages ------------------------------------------------------

    /// The body a local llama.cpp-style server answers a too-large request
    /// with, wrapped in the backend prose the Chat tab used to show verbatim.
    const CONTEXT_OVERFLOW_ERROR: &str = "chat request failed: CompletionError: HttpError: \
         Invalid status code 400 Bad Request with message: \
         {\"error\":{\"code\":400,\"message\":\"request (53820 tokens) exceeds the available \
         context size (32768 tokens), try increasing it\",\
         \"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":53820,\"n_ctx\":32768}}";

    /// In-memory `tracing` writer so a test can read back what was logged.
    #[derive(Clone, Default)]
    struct LogCapture(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for LogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl tracing_subscriber::fmt::MakeWriter<'_> for LogCapture {
        type Writer = Self;
        fn make_writer(&self) -> Self::Writer {
            self.clone()
        }
    }

    #[test]
    fn a_context_overflow_reads_as_plain_language_and_keeps_the_raw_body_in_the_log() {
        let logs = LogCapture::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish();
        let guard = tracing::subscriber::set_default(subscriber);
        let message = chat_error_message(CONTEXT_OVERFLOW_ERROR);
        drop(guard);

        // What the user reads says what happened and what to do about it…
        assert_eq!(
            message,
            "This request is larger than the model's context window \
             (53,820 of 32,768 tokens). The assistant's built-in instructions and \
             any long ROCm check result both count toward it. Try a more specific \
             question, or use a model served with a larger context."
        );
        // …and none of the provider's wire detail.
        for noise in ["HttpError", "400", "exceed_context_size_error", "n_ctx"] {
            assert!(
                !message.contains(noise),
                "`{noise}` leaked into the chat message: {message}"
            );
        }
        // The detail is not lost: it is in the log a maintainer reads.
        let logged = String::from_utf8(logs.0.lock().unwrap().clone()).expect("utf-8 log");
        assert!(
            logged.contains("exceed_context_size_error") && logged.contains("n_prompt_tokens"),
            "the raw provider body must still reach rocm-cli.log, got: {logged}"
        );
    }

    #[test]
    fn a_context_overflow_without_token_counts_still_reads_as_plain_language() {
        let message = chat_error_message(
            "chat request failed: HttpError: 400 {\"error\":{\"type\":\"exceed_context_size_error\"}}",
        );
        assert!(
            message.starts_with("This request is larger than the model's context window"),
            "{message}"
        );
        assert!(
            !message.contains('('),
            "with no counts in the body the sentence carries no numbers: {message}"
        );
    }

    #[test]
    fn every_other_backend_error_is_left_alone() {
        // Only the one error with an actionable cause is rewritten; rewriting
        // the rest would hide detail the user needs to report a real fault.
        for raw in [
            "chat request failed: connection refused",
            "request timed out after 120s",
            "failed to build chat client: no endpoint configured",
            // A 400 that is not a context overflow keeps its own text.
            "chat request failed: HttpError: Invalid status code 400 Bad Request",
        ] {
            assert_eq!(chat_error_message(raw), raw);
        }
    }

    #[tokio::test]
    async fn a_submit_with_no_backend_surfaces_the_no_backend_error_turn() {
        let (tx, mut rx) = channel();
        let rt = ChatRuntime {
            agent: None,
            local_agent: None,
        };
        let mut s = st();
        s.chat.push(ChatTurn::user("ping"));
        s.chat_sending = true;
        s.chat_dispatch = true;

        rt.drain_dispatch(&mut s, &tx);

        assert!(!s.chat_dispatch);
        assert!(!s.chat_sending, "the pending indicator is cleared");
        assert_eq!(last_turn(&s), &ChatTurn::error(NO_CHAT_BACKEND_MSG));
        assert!(rx.try_recv().is_err(), "nothing was spawned");
    }
}
