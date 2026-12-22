// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `AgentClient` backend implementations: Rig (OpenAI-compatible), ChatGPT
//! (OAuth device-code), Anthropic (Claude), and the in-memory `MockAgentClient`.
//!
//! The shared seam types (`StateSnapshot`, `AgentError`, `AgentClient`,
//! `InferenceParams`, `request_timeout`) live in `agent/mod.rs`; the rig `Tool`
//! registration these backends call into lives in `agent::tools`.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use rocm_dash_core::chat_template::local_model_should_disable_thinking;
use tracing::{error, info, warn};

use crate::app::{ChatRole, ChatTurn};
use crate::client::ClientMsg;
use crate::llm::LlmConfig;
use crate::tool_exec::SharedRocmToolExecutor;

use tokio::sync::mpsc::UnboundedSender;

use super::tools::{
    FiredLog, register_rocm_mutating_tools, register_rocm_read_tools, register_telemetry_tools,
};
use super::{AgentClient, AgentError, DeltaSink, InferenceParams, StateSnapshot, request_timeout};

/// Max tool-calling turns the model may take before producing a final answer.
const MAX_TOOL_TURNS: usize = 5;

/// Max tokens the model may emit in its final answer. Shared by all three
/// backends (RigAgentClient, ChatGptAgentClient, AnthropicAgentClient) so the
/// budget is defined once. `u64` to match rig's `AgentBuilder::max_tokens`.
/// Used as the fallback when no explicit `--max-tokens` is configured.
const MAX_AGENT_TOKENS: u64 = 1024;

/// Apply the optional sampling controls, plus any chat-template defaults the
/// named model needs, to a fresh Rig `AgentBuilder`.
///
/// `max_tokens` always resolves to a concrete value (the CLI override or the
/// shared [`MAX_AGENT_TOKENS`] default). `temperature` maps to the builder's
/// native `.temperature()`. The rest have no dedicated builder method in
/// rig-core and ride in `.additional_params(..)`, which the provider flattens
/// into the request body:
///
/// - `top_p`, when supplied;
/// - `chat_template_kwargs.enable_thinking = false`, when `model` names a
///   model whose chat template would otherwise reason without a budget (see
///   [`local_model_should_disable_thinking`]). `model` is `Some` only for the
///   OpenAI-compatible backend, which is the one that can be pointed at a
///   locally served model.
///
/// Both are collected into ONE object and set with a single
/// `.additional_params(..)` call, because rig-core 0.38.1's builder *replaces*
/// that field rather than merging into it — calling it twice silently drops
/// whatever the first call set. An empty object is not sent at all, so a
/// request with neither knob set stays byte-for-byte what it was.
fn apply_inference_params<M, P>(
    builder: rig::agent::AgentBuilder<M, P>,
    params: &InferenceParams,
    model: Option<&str>,
) -> rig::agent::AgentBuilder<M, P>
where
    M: rig::completion::CompletionModel,
    P: rig::agent::PromptHook<M>,
{
    let mut builder = builder.max_tokens(params.max_tokens.map_or(MAX_AGENT_TOKENS, u64::from));
    if let Some(temperature) = params.temperature {
        builder = builder.temperature(f64::from(temperature));
    }
    let mut additional = serde_json::Map::new();
    if let Some(top_p) = params.top_p {
        additional.insert("top_p".to_string(), serde_json::json!(top_p));
    }
    if model.is_some_and(local_model_should_disable_thinking) {
        additional.insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({ "enable_thinking": false }),
        );
    }
    if !additional.is_empty() {
        builder = builder.additional_params(serde_json::Value::Object(additional));
    }
    builder
}

/// The exact text of the warning `ChatGptAgentClient::complete` logs when
/// `temperature`/`top_p`/`max_tokens` is set. Shared with the test below so
/// the regression test asserts the SAME message the operator actually sees,
/// rather than a copy that can silently drift from it.
const CHATGPT_DROPPED_PARAMS_WARNING: &str =
    "temperature/top_p/max_tokens are ignored by the ChatGPT backend";

fn validate_chatgpt_inference_params(params: &InferenceParams) -> Result<(), AgentError> {
    if params.temperature.is_some() && params.top_p.is_some() {
        return Err(AgentError::Build(
            "ChatGPT Responses accepts either temperature or top_p, not both".to_string(),
        ));
    }
    Ok(())
}

/// Default system preamble for the dashboard assistant.
///
/// The fallback only — a live dash replaces it via `with_preamble` with the
/// bin-composed prompt, which carries the ROCm tool-use rules AND this
/// machine's detected facts. This text stands alone for demo/replay/`--chat-mock`,
/// which have no bin seam to compose one.
const DEFAULT_PREAMBLE: &str = "You are the rocm-dash assistant, embedded in a terminal dashboard for AMD \
     Instinct GPU telemetry and benchmarks. Use the provided tools (gpu_status, \
     list_instances, bench_summary, tokens_per_watt) to answer questions about \
     live GPU, serving instance, and benchmark state. Prefer short, direct answers.";

/// Give one backend a `with_preamble` override for its system prompt.
///
/// All three backends carry the same `preamble: String`, and all three must
/// accept the bin's host-grounded prompt or the grounding would depend on which
/// provider the operator happened to pick. One macro keeps that parity the way
/// the tool-registration helpers already do.
///
/// An override is applied post-construction rather than as a `new` parameter so
/// the constructors keep their signatures; `None` or a blank string leaves
/// [`DEFAULT_PREAMBLE`] in place, which is what demo/replay/`--chat-mock` pass.
// All three clients carry an `H` (HTTP client) type parameter, defaulted to
// the live provider's `reqwest::Client` for production use and swapped for
// `rig::test_utils::RecordingHttpClient` in tests (see
// `rig_agent_client_complete_forwards_params_to_the_wire` /
// `anthropic_agent_client_complete_forwards_params_to_the_wire` /
// `chatgpt_agent_client_complete_forwards_model_and_instructions_to_the_wire`).
// Neither method below touches `self.client`, so no bound on `H` is needed;
// the optional `<$h>` just reproduces whichever of the two forms `$ty` takes.
macro_rules! impl_with_preamble {
    ($ty:ident $(<$h:ident>)?) => {
        impl $(<$h>)? $ty $(<$h>)? {
            #[must_use]
            pub fn with_preamble(mut self, preamble: Option<String>) -> Self {
                if let Some(prompt) = preamble.filter(|p| !p.trim().is_empty()) {
                    self.preamble = prompt;
                }
                self
            }

            /// The system prompt this client sends. Test-only: it exists so the
            /// override can be pinned without a network round-trip.
            #[cfg(test)]
            pub(crate) fn preamble(&self) -> &str {
                &self.preamble
            }
        }
    };
}

impl_with_preamble!(RigAgentClient<H>);
impl_with_preamble!(ChatGptAgentClient<H>);
impl_with_preamble!(AnthropicAgentClient<H>);

/// Map our TUI-local turns to Rig messages, preserving role + order.
///
/// `Error` and `System` turns are UI-local annotations and are never sent to the
/// model (a `System` notice like "switched to local" is not something the
/// assistant said, so forwarding it would corrupt the model's context). Pure: no
/// I/O.
pub fn build_messages(turns: &[ChatTurn]) -> Vec<rig::completion::Message> {
    turns
        .iter()
        .filter_map(|t| match t.role {
            ChatRole::User => Some(rig::completion::Message::user(t.content.clone())),
            ChatRole::Agent => Some(rig::completion::Message::assistant(t.content.clone())),
            ChatRole::Error | ChatRole::System => None,
        })
        .collect()
}

/// Append a "via: tool, tool" annotation so the operator can see which tools
/// fired. Deduplicates, preserving first-seen order. Pure.
pub fn annotate_reply(reply: String, fired: &[String]) -> String {
    if fired.is_empty() {
        return reply;
    }
    let mut seen: Vec<String> = Vec::new();
    for s in fired {
        if !seen.contains(s) {
            seen.push(s.clone());
        }
    }
    format!("{reply}\n⚙ via: {}", seen.join(", "))
}

/// Drive a built rig prompt request to completion under the shared
/// [`request_timeout`] budget, then annotate the reply with the tools that
/// fired.
///
/// The shared `complete()` tail, called from [`run_agent_request`] — the one
/// call site all three backends (RigAgentClient, ChatGptAgentClient,
/// AnthropicAgentClient) now go through. Their `req` types differ (rig
/// typestate), so this is generic over `IntoFuture<Output = Result<String, E>>`
/// with a `Display` error. A timeout maps to [`AgentError::Timeout`]; a backend
/// error maps to [`AgentError::Request`]; success is annotated with the fired
/// tools. ONE definition of the tail.
///
/// `backend` tags the lifecycle trace events (request-start / completion /
/// error / timeout) so a hung or failing chat is traceable to a specific
/// provider in the client log. The elapsed time logged on success covers the
/// whole request, first token to last; the separate first-token instant is
/// logged by [`collect_stream`], which is the only place that can see it.
async fn finish_agent_request<F, E>(
    backend: &'static str,
    req: F,
    fired: &FiredLog,
) -> Result<String, AgentError>
where
    F: std::future::IntoFuture<Output = Result<String, E>>,
    E: std::fmt::Display,
{
    finish_agent_request_within(request_timeout(), backend, req, fired).await
}

/// [`finish_agent_request`] with the budget passed in, so a test can drive the
/// timeout path without touching the process environment.
async fn finish_agent_request_within<F, E>(
    budget: std::time::Duration,
    backend: &'static str,
    req: F,
    fired: &FiredLog,
) -> Result<String, AgentError>
where
    F: std::future::IntoFuture<Output = Result<String, E>>,
    E: std::fmt::Display,
{
    let started = Instant::now();
    info!(backend, "chat request start");
    let reply = match tokio::time::timeout(budget, req.into_future()).await {
        Err(_) => {
            warn!(
                backend,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "chat request timed out"
            );
            return Err(AgentError::Timeout(budget.as_secs()));
        }
        Ok(Err(e)) => {
            error!(
                backend,
                elapsed_ms = started.elapsed().as_millis() as u64,
                error = %e,
                "chat request failed"
            );
            return Err(AgentError::Request(e.to_string()));
        }
        Ok(Ok(reply)) => reply,
    };
    let fired_tools = fired.lock().map(|g| g.clone()).unwrap_or_default();
    info!(
        backend,
        elapsed_ms = started.elapsed().as_millis() as u64,
        reply_len = reply.len(),
        skills_fired = fired_tools.len(),
        "chat request complete"
    );
    Ok(annotate_reply(reply, &fired_tools))
}

/// Drive one `complete()` call from a preamble'd `AgentBuilder` through to a
/// reply string: apply the sampling knobs, register the SAME three tool sets
/// (telemetry, ROCm read, ROCm mutating) in the SAME order, build the
/// prompt request with the shared history/turn-limit, and hand off to
/// [`finish_agent_request`].
///
/// The ONE definition of what used to be triplicated across
/// `RigAgentClient::complete`, `ChatGptAgentClient::complete`, and
/// `AnthropicAgentClient::complete` (ROCMAI-200). Each backend still builds its
/// own agent (client/model construction and any backend-specific setup, e.g.
/// ChatGPT's device-code auth, differ) and still owns its own backend tag; the
/// `history` split (and its `AgentError::Empty` case) lives here, the one
/// shared site. A backend with ordering constraints (ChatGPT's auth must not
/// run on an empty history) does its own cheap `history.is_empty()` guard
/// first — see `ChatGptAgentClient::complete` — without needing the split.
///
/// `model` carries the model id for the OpenAI-compatible backend, the one
/// that can be pointed at a locally served model, so
/// [`apply_inference_params`] can add the chat-template defaults such a model
/// needs. The hosted backends pass `None`: their models are never served
/// locally, and an unrecognised key on a hosted request is a needless risk.
///
/// `deltas` receives the answer text as the model generates it. The request is
/// a streaming one for every backend, tools attached and all: `collect_stream`
/// below drains `rig`'s multi-turn stream, which carries tool calls and their
/// results as stream items of their own and runs the tool loop to the final
/// answer, so nothing is lost by streaming a tool-capable request.
///
/// The CLI's own non-dash chat path deliberately does the opposite and drops
/// `tools` from a streaming body (`rocm_tools && !stream` in
/// `openai_chat_request_body_with_stream`, `apps/rocm/src/providers/wire.rs`).
/// That is a limitation of that client, not of the engine: its SSE reader,
/// `parse_openai_sse_line` in the same file, reads only `delta.content` and
/// `message.content` and has no `tool_calls` branch, so a model answering a
/// streaming request with a tool call would have that call silently discarded.
/// Here `rig` models tool calls, so the same request is safe.
#[allow(clippy::too_many_arguments)]
async fn run_agent_request<M, P>(
    agent: rig::agent::AgentBuilder<M, P>,
    params: &InferenceParams,
    model: Option<&str>,
    executor: Option<&SharedRocmToolExecutor>,
    approval_tx: Option<&UnboundedSender<ClientMsg>>,
    history: &[ChatTurn],
    snapshot: StateSnapshot,
    backend: &'static str,
    deltas: DeltaSink<'_>,
) -> Result<String, AgentError>
where
    M: rig::completion::CompletionModel + 'static,
    M::StreamingResponse: rig::completion::GetTokenUsage,
    P: rig::agent::PromptHook<M> + 'static,
{
    use rig::streaming::StreamingPrompt;

    let Some((last, prior)) = history.split_last() else {
        return Err(AgentError::Empty);
    };

    let snap = Arc::new(snapshot);
    let fired: FiredLog = Arc::new(Mutex::new(Vec::new()));

    let agent = apply_inference_params(agent, params, model);
    // Telemetry tools (shared registration site).
    let agent = register_telemetry_tools(agent, &snap, &fired);
    // Read-only ROCm machine-inspection tools (forward across the seam).
    let agent = register_rocm_read_tools(agent, executor, &fired);
    // Mutating ROCm tools (surface approval; never execute in the rig loop).
    let agent = register_rocm_mutating_tools(agent, executor, approval_tx, &fired).build();

    // `multi_turn` is the streaming spelling of the non-streaming path's
    // `max_turns`: the same budget of tool-calling round trips before the
    // model has to answer.
    let prompt = last.content.clone();
    let prior = build_messages(prior);
    // One future that opens the stream AND drains it, so the shared budget in
    // `finish_agent_request` covers the whole generation rather than just the
    // moment the response headers arrive.
    let req = async move {
        let stream = agent
            .stream_prompt(prompt)
            .multi_turn(MAX_TOOL_TURNS)
            .with_history(prior)
            .await;
        collect_stream(stream, backend, deltas)
            .await
            .map_err(streaming_error_text)
    };

    finish_agent_request(backend, req, &fired).await
}

/// The user-facing text of a rig streaming failure, with rig's own outer
/// wrapper stripped.
///
/// `StreamingError::Prompt` is `#[error("PromptError: {0}")]` over the
/// `PromptError` the non-streaming path used to return directly, so passing it
/// to `AgentError::Request` ("chat request failed: {0}") would prefix every
/// failure twice — the turn limit would read `chat request failed: PromptError:
/// MaxTurnError: (reached max turn limit: 5)` where it used to stop at
/// `MaxTurnError:`. The inner error is what the user could already act on;
/// naming the rig type that carried it is not. The other arms
/// (`Completion`, `Tool`) are siblings of `Prompt` rather than a wrapper over
/// a `PromptError` the way `Prompt(Box<PromptError>)` is, so there is no
/// doubled prefix to strip and they are left as rig writes them.
fn streaming_error_text(err: rig::agent::StreamingError) -> String {
    match err {
        rig::agent::StreamingError::Prompt(inner) => inner.to_string(),
        other => other.to_string(),
    }
}

/// Drain one rig multi-turn stream: push every answer-text delta into
/// `deltas` as it arrives and return the final turn's assembled text.
///
/// The returned string is the SAME thing the non-streaming `prompt().await`
/// used to return — the text of the turn the model finished on — so
/// everything downstream of [`run_agent_request`] (the fired-tools
/// annotation, the error mapping, the reducer's finalise step) is unchanged.
/// The sink is strictly an early view of it.
///
/// One consequence worth naming: in a tool-calling request the model may emit
/// text in an intermediate turn and then answer differently in the final one.
/// Those intermediate deltas are shown as they arrive and then replaced when
/// the final reply lands, which is the honest rendering — the UI never
/// invents text, and what is left on screen is what the model actually
/// answered.
///
/// Reasoning deltas are deliberately dropped rather than shown: they are the
/// model's scratchpad, not its answer. (`rig` 0.38.1 reads
/// `choice.delta.reasoning_content` while vLLM 0.35 emits
/// `choice.delta.reasoning`, so for a locally served model they do not arrive
/// at all — a mismatch upstream of this crate, and not one this function
/// should paper over.)
async fn collect_stream<R>(
    mut stream: rig::agent::StreamingResult<R>,
    backend: &'static str,
    deltas: DeltaSink<'_>,
) -> Result<String, rig::agent::StreamingError>
where
    R: Clone + Unpin + rig::completion::GetTokenUsage,
{
    use futures::StreamExt;
    use rig::agent::MultiTurnStreamItem;
    use rig::streaming::StreamedAssistantContent;

    let started = Instant::now();
    let mut first_token_logged = false;
    let mut streamed = String::new();
    let mut final_text: Option<String> = None;

    while let Some(item) = stream.next().await {
        match item? {
            MultiTurnStreamItem::StreamAssistantItem(StreamedAssistantContent::Text(chunk)) => {
                if !first_token_logged {
                    first_token_logged = true;
                    info!(
                        backend,
                        ttft_ms = started.elapsed().as_millis() as u64,
                        "chat first token"
                    );
                }
                streamed.push_str(&chunk.text);
                deltas(&chunk.text);
            }
            MultiTurnStreamItem::FinalResponse(final_response) => {
                final_text = Some(final_response.response().to_string());
            }
            // Tool calls, tool results, per-call usage, and reasoning are all
            // part of getting to the answer rather than the answer itself.
            _ => {}
        }
    }

    // A provider that ends the stream without a final response still produced
    // the text we streamed; show that rather than an empty reply.
    Ok(final_text.unwrap_or(streamed))
}

/// Live Rig-backed client for an OpenAI-compatible endpoint. The Rig client is
/// constructed once; the agent + tools are rebuilt per request from the
/// captured snapshot.
///
/// Generic over the HTTP client (`H`, defaulted to the real `reqwest::Client`)
/// so a test can swap in `rig::test_utils::RecordingHttpClient` and drive the
/// real `complete()` method over a scripted wire response instead of a live
/// endpoint — see `rig_agent_client_complete_forwards_params_to_the_wire`.
pub struct RigAgentClient<H = reqwest::Client> {
    client: rig::providers::openai::CompletionsClient<H>,
    model: String,
    /// Carried from the config: `model` is sent either way, but the Chat tab
    /// captions a stand-in differently from an id something actually named.
    model_is_placeholder: bool,
    preamble: String,
    /// Optional sampling controls (temperature/top_p/max_tokens).
    params: InferenceParams,
    /// Bin-injected tool executor (None for tests / no live seam).
    executor: Option<SharedRocmToolExecutor>,
    /// Channel to surface mutating-tool approval intents to the app (None for
    /// tests / no live seam). Mutating tools post here instead of executing.
    approval_tx: Option<UnboundedSender<ClientMsg>>,
}

impl RigAgentClient<reqwest::Client> {
    pub fn new(
        cfg: LlmConfig,
        params: InferenceParams,
        executor: Option<SharedRocmToolExecutor>,
        approval_tx: Option<UnboundedSender<ClientMsg>>,
    ) -> Result<Self, AgentError> {
        // Custom-auth gateway (e.g. Azure APIM `Ocp-Apim-Subscription-Key`):
        // the key goes in a custom header, NOT `Authorization: Bearer`. Rig
        // still requires an api_key, so pass a dummy Bearer the gateway ignores.
        let custom_headers = match (cfg.auth_header.as_deref(), cfg.api_key.as_deref()) {
            (Some(name), Some(key)) => Some(auth_header_map(name, key)?),
            _ => None,
        };
        // Bearer carries the real key ONLY in the standard (no custom header)
        // case; otherwise a dummy (local endpoints / custom-header gateways).
        let bearer = match (&custom_headers, cfg.api_key.as_deref()) {
            (None, Some(key)) => key.to_string(),
            _ => "sk-no-key".to_string(),
        };

        // `.api_key()` sets the builder typestate, so it must be in the chain;
        // `.base_url()` / `.http_headers()` return Self and can follow.
        let mut builder = rig::providers::openai::CompletionsClient::builder()
            .api_key(&bearer)
            .base_url(&cfg.base_url);
        if let Some(headers) = custom_headers {
            builder = builder.http_headers(headers);
        }

        let client = builder
            .build()
            .map_err(|e| AgentError::Build(e.to_string()))?;
        Ok(Self {
            client,
            model: cfg.model,
            model_is_placeholder: !cfg.model_named,
            preamble: DEFAULT_PREAMBLE.to_string(),
            params,
            executor,
            approval_tx,
        })
    }
}

/// Build a single-entry `HeaderMap` carrying the gateway's custom auth header.
/// The value is marked sensitive so the HTTP stack won't log it; errors never
/// embed the key value.
fn auth_header_map(name: &str, value: &str) -> Result<http::HeaderMap, AgentError> {
    let header_name = http::HeaderName::from_bytes(name.as_bytes())
        .map_err(|e| AgentError::Build(format!("invalid chat_auth_header name: {e}")))?;
    let mut header_value = http::HeaderValue::from_str(value)
        .map_err(|_| AgentError::Build("invalid auth header value".to_string()))?;
    header_value.set_sensitive(true);
    let mut map = http::HeaderMap::new();
    map.insert(header_name, header_value);
    Ok(map)
}

#[async_trait]
impl<H> AgentClient for RigAgentClient<H>
where
    H: rig::http_client::HttpClientExt + Clone + Default + std::fmt::Debug + Send + Sync + 'static,
{
    fn model(&self) -> &str {
        &self.model
    }

    fn model_is_placeholder(&self) -> bool {
        self.model_is_placeholder
    }

    async fn complete(
        &self,
        history: &[ChatTurn],
        snapshot: StateSnapshot,
        deltas: DeltaSink<'_>,
    ) -> Result<String, AgentError> {
        use rig::client::CompletionClient;

        let agent = self.client.agent(&self.model).preamble(&self.preamble);
        run_agent_request(
            agent,
            &self.params,
            Some(self.model.as_str()),
            self.executor.as_ref(),
            self.approval_tx.as_ref(),
            history,
            snapshot,
            "rig-openai",
            deltas,
        )
        .await
    }
}

/// Derives [`ChatGptAgentClient::new`]'s OAuth token-cache directory from
/// `$HOME` (falling back to `$USERPROFILE` on Windows), without reading the
/// process environment itself — a pure function over the two candidate
/// values, so the derivation (precedence, empty-value handling, and the
/// "home directory not found" error) is unit-testable without mutating or
/// depending on the real environment.
///
/// This precedence (prefer `$HOME`) differs from `rocm-core`'s
/// `runtime_home_dir`, which prefers `$USERPROFILE` on Windows — under Git
/// Bash/MSYS the ChatGPT token cache can therefore land under a different
/// home than the rest of `~/.rocm`. Pre-existing, and left as-is: fixing it
/// is a behavior change outside this function's own scope.
fn token_dir_from_home(
    home: Option<std::ffi::OsString>,
    home_fallback: Option<std::ffi::OsString>,
) -> Result<std::path::PathBuf, AgentError> {
    home.filter(|v| !v.is_empty())
        .or_else(|| home_fallback.filter(|v| !v.is_empty()))
        .map(|h| {
            std::path::PathBuf::from(h)
                .join(".rocm")
                .join("data")
                .join("chatgpt-tokens")
        })
        .ok_or_else(|| {
            AgentError::Build(
                "home directory not found ($HOME/$USERPROFILE unset); \
                 cannot safely store OAuth tokens"
                    .to_string(),
            )
        })
}

/// No-key ChatGPT backend over Rig's native `chatgpt` OAuth provider.
///
/// This is the no-key default that restores the ChatGPT device-login the vendored Codex
/// path provided. It takes NO api_key (the env-only key invariant is untouched:
/// this path authenticates with an OAuth device-code flow, not a key). The
/// `on_device_code` callback surfaces the verification URL + user code so the
/// chat tab can show the operator how to sign in; the resulting token is
/// persisted by the provider so re-launches don't re-prompt.
///
/// Generic over the HTTP client (`H`, defaulted to the real `reqwest::Client`)
/// so a test can swap in `rig::test_utils::RecordingHttpClient` and drive the
/// real `complete()` method over a scripted wire response instead of a live
/// endpoint — see `chatgpt_agent_client_complete_forwards_model_and_instructions_to_the_wire`.
/// `new`/`new_with_env`/`new_in` stay on the concrete `reqwest::Client` impl,
/// since they always build the live OAuth device-code client; only a test
/// constructs the struct literal directly with another `H`.
pub struct ChatGptAgentClient<H = reqwest::Client> {
    client: rig::providers::chatgpt::Client<H>,
    model: String,
    preamble: String,
    /// Optional sampling controls (temperature/top_p/max_tokens).
    params: InferenceParams,
    /// Bin-injected tool executor (None for tests / no live seam).
    executor: Option<SharedRocmToolExecutor>,
    /// Channel to surface mutating-tool approval intents to the app (None for
    /// tests / no live seam).
    approval_tx: Option<UnboundedSender<ClientMsg>>,
}

impl ChatGptAgentClient<reqwest::Client> {
    /// Build the OAuth client. `model` defaults to the provider's Codex model.
    /// `on_device_code(verification_uri, user_code)` is invoked during the first
    /// `authorize()` (device-code flow). No network I/O happens here — login is
    /// deferred to the first `complete()`.
    pub fn new<F>(
        model: Option<String>,
        params: InferenceParams,
        on_device_code: F,
        executor: Option<SharedRocmToolExecutor>,
        approval_tx: Option<UnboundedSender<ClientMsg>>,
    ) -> Result<Self, AgentError>
    where
        F: Fn(String, String) + Send + Sync + 'static,
    {
        Self::new_with_env(
            |k| std::env::var_os(k),
            model,
            params,
            on_device_code,
            executor,
            approval_tx,
        )
    }

    /// As [`Self::new`], but takes the `$HOME`/`$USERPROFILE` lookup as a
    /// function instead of reading the process environment directly.
    ///
    /// This is the seam a test needs to pin `new`'s own wiring into
    /// [`token_dir_from_home`]: `new_with_env`'s only non-test caller,
    /// `Self::new`, is one line, so without it a test can only exercise the
    /// real environment, which can't tell a correct call apart from a
    /// `HOME`/`USERPROFILE` swap on a host where only one of the two is ever
    /// set (every Linux CI runner). See
    /// `chatgpt_new_with_env_derives_token_dir_from_distinct_home_and_userprofile`.
    pub(crate) fn new_with_env<F, L>(
        lookup: L,
        model: Option<String>,
        params: InferenceParams,
        on_device_code: F,
        executor: Option<SharedRocmToolExecutor>,
        approval_tx: Option<UnboundedSender<ClientMsg>>,
    ) -> Result<Self, AgentError>
    where
        F: Fn(String, String) + Send + Sync + 'static,
        L: Fn(&str) -> Option<std::ffi::OsString>,
    {
        // Store OAuth tokens in a user-owned directory so the plaintext
        // access/refresh tokens are not readable by other local users.
        // Refuse to fall back to a predictable temp path: a pre-existing
        // directory there could be owned by another user.
        let token_dir = token_dir_from_home(
            lookup("HOME"),
            lookup("USERPROFILE"), // Windows
        )?;
        Self::new_in(
            token_dir,
            model,
            params,
            on_device_code,
            executor,
            approval_tx,
        )
    }

    /// As [`Self::new`], but takes the token-cache directory directly instead
    /// of deriving it from `$HOME`/`$USERPROFILE`.
    ///
    /// This is the test seam `xtask/src/env_mutation_contract.rs` recommends
    /// over mutating the process environment: a test can point the OAuth
    /// token cache at a throwaway directory without touching `$HOME` at all,
    /// so it never races the other tests that read it via [`Self::new`].
    pub(crate) fn new_in<F>(
        token_dir: std::path::PathBuf,
        model: Option<String>,
        params: InferenceParams,
        on_device_code: F,
        executor: Option<SharedRocmToolExecutor>,
        approval_tx: Option<UnboundedSender<ClientMsg>>,
    ) -> Result<Self, AgentError>
    where
        F: Fn(String, String) + Send + Sync + 'static,
    {
        use rig::providers::chatgpt;
        #[cfg(unix)]
        {
            // Create with mode 0o700 up-front so the directory is never
            // world-accessible even for the brief window before set_permissions.
            // The subsequent set_permissions call tightens pre-existing dirs.
            use std::os::unix::fs::DirBuilderExt;
            use std::os::unix::fs::PermissionsExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&token_dir)
                .map_err(|e| AgentError::Build(format!("cannot create token cache dir: {e}")))?;
            if let Err(e) =
                std::fs::set_permissions(&token_dir, std::fs::Permissions::from_mode(0o700))
            {
                tracing::warn!(dir = %token_dir.display(), error = %e, "could not restrict token cache dir permissions");
            }
        }
        #[cfg(not(unix))]
        std::fs::create_dir_all(&token_dir)
            .map_err(|e| AgentError::Build(format!("cannot create token cache dir: {e}")))?;
        // The closure param is the provider's `DeviceCodePrompt` (its `auth`
        // module is private, so we let inference name it); its `verification_uri`
        // and `user_code` fields are public.
        let client = chatgpt::Client::builder()
            .oauth()
            .token_dir(token_dir)
            .on_device_code(move |p| on_device_code(p.verification_uri, p.user_code))
            .build()
            .map_err(|e| AgentError::Build(e.to_string()))?;
        Ok(Self {
            client,
            model: model.unwrap_or_else(|| chatgpt::GPT_5_3_CODEX.to_string()),
            preamble: DEFAULT_PREAMBLE.to_string(),
            params,
            executor,
            approval_tx,
        })
    }
}

#[async_trait]
impl<H> AgentClient for ChatGptAgentClient<H>
where
    H: rig::http_client::HttpClientExt + Clone + Default + std::fmt::Debug + Send + Sync + 'static,
{
    fn model(&self) -> &str {
        &self.model
    }

    fn model_is_placeholder(&self) -> bool {
        // This backend resolves its provider's real default; never a stand-in.
        false
    }

    async fn complete(
        &self,
        history: &[ChatTurn],
        snapshot: StateSnapshot,
        deltas: DeltaSink<'_>,
    ) -> Result<String, AgentError> {
        use rig::agent::AgentBuilder;
        use rig::providers::chatgpt::ResponsesCompletionModel;

        // Cheap pre-check: reject an empty history before device login or
        // network I/O. `run_agent_request` re-derives this from `history`
        // itself (the one shared split site); this guard only exists for the
        // ordering, not the check.
        if history.is_empty() {
            return Err(AgentError::Empty);
        }

        // OpenAI's Responses API defines temperature and top_p as mutually
        // exclusive. Reject the combination before device login or network I/O.
        validate_chatgpt_inference_params(&self.params)?;

        // rig-core's ChatGPT provider unconditionally zeroes temperature,
        // max_output_tokens, and additional_parameters.top_p in its own
        // `create_request` before the request reaches the wire, regardless of
        // what `self.params` holds (tracked upstream in rig-core, not fixable
        // here — see https://github.com/ROCm/rocm-cli/issues/664). Warn so the
        // operator knows these flags are silently ignored for this backend.
        if self.params.temperature.is_some()
            || self.params.top_p.is_some()
            || self.params.max_tokens.is_some()
        {
            warn!(
                backend = "chatgpt-oauth",
                temperature = ?self.params.temperature,
                top_p = ?self.params.top_p,
                max_tokens = ?self.params.max_tokens,
                "{CHATGPT_DROPPED_PARAMS_WARNING}"
            );
        }

        // Device-code login on first use; the provider caches the token after.
        // A failed/declined sign-in is an Auth error (distinct from a build
        // failure), surfaced as a clear error turn — never leaks the token.
        self.client
            .authorize()
            .await
            .map_err(|e| AgentError::Auth(e.to_string()))?;

        let model = ResponsesCompletionModel::new(self.client.clone(), self.model.clone());
        let agent = AgentBuilder::new(model).preamble(&self.preamble);
        run_agent_request(
            agent,
            &self.params,
            None,
            self.executor.as_ref(),
            self.approval_tx.as_ref(),
            history,
            snapshot,
            "chatgpt-oauth",
            deltas,
        )
        .await
    }
}

/// Live Rig-backed client for Anthropic's Claude API.
///
/// Mirrors [`RigAgentClient`]: the Rig client is constructed once; the agent +
/// the SAME ROCm read/mutating tool set are rebuilt per request from the
/// captured snapshot, so tool + approval parity holds across every backend. The
/// key rides in `x-api-key` (handled inside the provider) — never in `base_url`
/// or the request path — so no key leaks into [`AgentError`] strings.
///
/// Generic over the HTTP client (`H`, defaulted to the real `reqwest::Client`)
/// so a test can swap in `rig::test_utils::RecordingHttpClient` and drive the
/// real `complete()` method over a scripted wire response instead of a live
/// endpoint — see `anthropic_agent_client_complete_forwards_params_to_the_wire`.
pub struct AnthropicAgentClient<H = reqwest::Client> {
    client: rig::providers::anthropic::Client<H>,
    model: String,
    preamble: String,
    /// Optional sampling controls (temperature/top_p/max_tokens).
    params: InferenceParams,
    /// Bin-injected tool executor (None for tests / no live seam).
    executor: Option<SharedRocmToolExecutor>,
    /// Channel to surface mutating-tool approval intents to the app (None for
    /// tests / no live seam). Mutating tools post here instead of executing.
    approval_tx: Option<UnboundedSender<ClientMsg>>,
}

impl AnthropicAgentClient<reqwest::Client> {
    /// Build the Anthropic client from an [`LlmConfig`]. `api_key` is required
    /// (env / secure-store sourced by the bin and carried in-process via the
    /// seam — never argv). `base_url` is intentionally ignored: the provider's
    /// own default (`https://api.anthropic.com`) is used. An empty `model`
    /// falls back to [`CLAUDE_SONNET_4_6`](rig::providers::anthropic::completion::CLAUDE_SONNET_4_6).
    /// No network I/O happens here — the request is deferred to `complete()`.
    pub fn new(
        cfg: LlmConfig,
        params: InferenceParams,
        executor: Option<SharedRocmToolExecutor>,
        approval_tx: Option<UnboundedSender<ClientMsg>>,
    ) -> Result<Self, AgentError> {
        let key = cfg
            .api_key
            .as_deref()
            .ok_or_else(|| AgentError::Build("anthropic requires ANTHROPIC_API_KEY".to_string()))?;
        // Builder typestate: `.api_key()` then `.build()`. Leave base_url at the
        // provider default so we never point Claude at a non-Anthropic host.
        let client = rig::providers::anthropic::Client::builder()
            .api_key(key)
            .build()
            .map_err(|e| AgentError::Build(e.to_string()))?;
        let model = if cfg.model.is_empty() {
            rig::providers::anthropic::completion::CLAUDE_SONNET_4_6.to_string()
        } else {
            cfg.model
        };
        Ok(Self {
            client,
            model,
            preamble: DEFAULT_PREAMBLE.to_string(),
            params,
            executor,
            approval_tx,
        })
    }
}

#[async_trait]
impl<H> AgentClient for AnthropicAgentClient<H>
where
    H: rig::http_client::HttpClientExt + Clone + Default + std::fmt::Debug + Send + Sync + 'static,
{
    fn model(&self) -> &str {
        &self.model
    }

    fn model_is_placeholder(&self) -> bool {
        // This backend resolves its provider's real default; never a stand-in.
        false
    }

    async fn complete(
        &self,
        history: &[ChatTurn],
        snapshot: StateSnapshot,
        deltas: DeltaSink<'_>,
    ) -> Result<String, AgentError> {
        use rig::client::CompletionClient;

        // Tool registration is delegated to run_agent_request, the single
        // shared site all three backends (RigAgentClient, ChatGptAgentClient,
        // AnthropicAgentClient) now call: the SAME telemetry tools +
        // every ROCm read + mutating tool, so capability and approval
        // behavior are uniform across backends.
        let agent = self.client.agent(&self.model).preamble(&self.preamble);
        run_agent_request(
            agent,
            &self.params,
            None,
            self.executor.as_ref(),
            self.approval_tx.as_ref(),
            history,
            snapshot,
            "anthropic",
            deltas,
        )
        .await
    }
}

/// When the last user turn contains `phrase` (case-insensitive), the mock
/// surfaces `intent` for approval over `tx` — mirroring what a real
/// `rocm_mutating_tool!`'s `call()` does from inside the rig tool loop — instead
/// of returning the normal canned reply. Lets `--chat-mock` drive e2e coverage
/// of the deny-by-default approval modal without a live model or a real
/// [`crate::tool_exec::RocmToolExecutor`].
struct MockApprovalTrigger {
    phrase: String,
    intent: crate::tool_exec::ApprovalIntent,
    tx: UnboundedSender<ClientMsg>,
}

/// Deterministic in-memory client for tests and the offline demo. Never touches
/// the network. Can emit a canned tool-calling-style answer (cites a tool).
pub struct MockAgentClient {
    reply: String,
    fail: bool,
    cited: Vec<String>,
    approval: Option<MockApprovalTrigger>,
    /// Reported by [`AgentClient::model`]; `None` falls back to
    /// [`MOCK_MODEL`]. `Option` so `failing()` can stay a `const fn`.
    model: Option<String>,
}

/// Model id the offline mock reports when none was set.
const MOCK_MODEL: &str = "mock";

impl MockAgentClient {
    /// A mock that returns a fixed canned reply.
    pub fn new(reply: impl Into<String>) -> Self {
        Self {
            reply: reply.into(),
            fail: false,
            cited: Vec::new(),
            approval: None,
            model: None,
        }
    }

    /// Report `model` instead of the default, so a test can tell two mock
    /// backends apart by the name the UI would show for each.
    #[must_use]
    pub fn with_model(self, model: impl Into<String>) -> Self {
        Self {
            model: Some(model.into()),
            ..self
        }
    }

    /// A mock that returns a canned reply annotated as if `tool_name` fired —
    /// drives the offline tool-calling demo deterministically.
    pub fn with_tool_call(reply: impl Into<String>, tool_name: impl Into<String>) -> Self {
        Self {
            reply: reply.into(),
            fail: false,
            cited: vec![tool_name.into()],
            approval: None,
            model: None,
        }
    }

    /// Like [`Self::with_tool_call`], but when the last user message contains
    /// `phrase` (case-insensitive) the mock instead sends `intent` over
    /// `approval_tx` as a `ClientMsg::ChatApprovalRequired` and replies with a
    /// "surfaced for approval" note — no tool actually executes.
    pub fn with_tool_call_and_approval_trigger(
        reply: impl Into<String>,
        tool_name: impl Into<String>,
        phrase: impl Into<String>,
        intent: crate::tool_exec::ApprovalIntent,
        approval_tx: UnboundedSender<ClientMsg>,
    ) -> Self {
        Self {
            approval: Some(MockApprovalTrigger {
                phrase: phrase.into().to_lowercase(),
                intent,
                tx: approval_tx,
            }),
            ..Self::with_tool_call(reply, tool_name)
        }
    }

    /// A mock whose `complete` always fails (to exercise the error path).
    pub const fn failing() -> Self {
        Self {
            reply: String::new(),
            fail: true,
            cited: Vec::new(),
            approval: None,
            model: None,
        }
    }
}

/// Feed `text` into `deltas` the way a served model would: in small pieces,
/// in order.
///
/// The offline mock knows its whole answer before it is asked, so without
/// this `--chat-mock` (and every test that drives it) would exercise a
/// one-lump arrival no live backend ever produces. Splits after each
/// whitespace run, so each chunk carries its own trailing space and the
/// pieces concatenate back to `text` byte for byte.
fn emit_mock_deltas(text: &str, deltas: DeltaSink<'_>) {
    for chunk in text.split_inclusive(char::is_whitespace) {
        deltas(chunk);
    }
}

#[async_trait]
impl AgentClient for MockAgentClient {
    fn model(&self) -> &str {
        self.model.as_deref().unwrap_or(MOCK_MODEL)
    }

    fn model_is_placeholder(&self) -> bool {
        false
    }

    async fn complete(
        &self,
        history: &[ChatTurn],
        _snapshot: StateSnapshot,
        deltas: DeltaSink<'_>,
    ) -> Result<String, AgentError> {
        if self.fail {
            return Err(AgentError::Request("mock failure".to_string()));
        }
        if history.is_empty() {
            return Err(AgentError::Empty);
        }
        if let Some(trigger) = &self.approval {
            let fires = matches!(
                history.last(),
                Some(t) if t.role == ChatRole::User
                    && t.content.to_lowercase().contains(&trigger.phrase)
            );
            if fires {
                if let Err(e) = trigger.tx.send(ClientMsg::ChatApprovalRequired {
                    intent: trigger.intent.clone(),
                }) {
                    warn!(error = %e, "mock approval trigger dropped: receiver gone");
                }
                let surfaced = "This action needs operator approval; it has been surfaced to \
                           the operator."
                    .to_string();
                emit_mock_deltas(&surfaced, deltas);
                return Ok(surfaced);
            }
        }
        // The mock has the whole answer up front, so the deltas carry the
        // reply WITHOUT the fired-tools annotation: that line is appended by
        // the caller once the reply is complete, which is exactly how a live
        // backend behaves, and is what the reducer's finalise step is for.
        emit_mock_deltas(&self.reply, deltas);
        Ok(annotate_reply(self.reply.clone(), &self.cited))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    use rig::wasm_compat::WasmCompatSend;

    use crate::agent::{
        DISCARD_DELTAS, ROCM_MUTATING_TOOL_NAMES, ROCM_READ_TOOL_NAMES, TELEMETRY_TOOL_NAMES,
        fixture_snapshot,
    };

    /// A request still running when its budget ends is reported as a timeout
    /// that names the budget it was actually given, not a fixed number.
    #[tokio::test]
    async fn a_request_that_outlives_its_budget_times_out_naming_that_budget() {
        let fired: FiredLog = Arc::new(Mutex::new(Vec::new()));
        let never = std::future::pending::<Result<String, String>>();

        let err =
            finish_agent_request_within(std::time::Duration::from_secs(1), "test", never, &fired)
                .await
                .expect_err("a request that never answers must time out");

        assert!(matches!(err, AgentError::Timeout(1)), "{err:?}");
    }

    /// The other half of the budget: a reply that arrives after a delay but
    /// inside the budget reaches `annotate_reply` rather than the timeout arm.
    /// The budget is passed in here, so this pins the in-budget branch, not the
    /// default's size — `the_budget_and_its_upper_bound_are_the_values_the_docs_promise`
    /// in `agent` is what holds the 2 minutes.
    #[tokio::test]
    async fn a_slow_reply_inside_its_budget_is_returned_not_cancelled() {
        let fired: FiredLog = Arc::new(Mutex::new(Vec::new()));
        let slow = async {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            Ok::<String, String>("hello".to_owned())
        };

        let reply =
            finish_agent_request_within(std::time::Duration::from_secs(30), "test", slow, &fired)
                .await
                .expect("a reply inside the budget must be returned");

        assert!(reply.contains("hello"), "{reply}");
    }

    /// Serializes the tests that write `ROCM_DASH_CHAT_TIMEOUT_SECS`, as the
    /// repo's environment-mutation contract (`xtask`'s `env_mutation_contract`)
    /// requires of any test that calls `set_var`.
    static CHAT_TIMEOUT_ENV_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// The wiring the two tests above cannot see: that the real request path
    /// takes its budget from `ROCM_DASH_CHAT_TIMEOUT_SECS`. They hand
    /// `finish_agent_request_within` a budget directly, and `parse_request_timeout`
    /// is tested on its own, so a `finish_agent_request` that went back to a fixed
    /// constant would pass every one of them. This drives `finish_agent_request`
    /// itself, with a request that never answers, and expects the 1 s the
    /// environment asked for, not the 2 minute default.
    ///
    /// A plain `#[test]` that builds its own runtime, rather than a
    /// `#[tokio::test]`: the lock has to be held across the whole run, and a
    /// `std` mutex guard held over an `.await` is what `clippy::await_holding_lock`
    /// rejects.
    #[test]
    fn the_request_path_honours_the_chat_timeout_environment_variable() {
        let _guard = CHAT_TIMEOUT_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: serialized against the other writers by
        // `CHAT_TIMEOUT_ENV_TEST_LOCK`. The tests that only read the variable,
        // through `finish_agent_request`, are offline and finish in milliseconds,
        // inside the 1 s it holds for.
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var(crate::agent::REQUEST_TIMEOUT_ENV, "1");
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let fired: FiredLog = Arc::new(Mutex::new(Vec::new()));
            let never = std::future::pending::<Result<String, String>>();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("build a runtime for the request");

            let err = runtime
                .block_on(finish_agent_request("test", never, &fired))
                .expect_err("a request that never answers must time out");

            assert!(matches!(err, AgentError::Timeout(1)), "{err:?}");
        }));
        // Restored before the result is surfaced, so a failed assertion cannot
        // leave the override set for the rest of the test binary.
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var(crate::agent::REQUEST_TIMEOUT_ENV);
        }
        result.unwrap();
    }

    /// A throwaway, never-pre-existing directory for
    /// `ChatGptAgentClient::new_in`'s OAuth token cache, so a test builds a
    /// ChatGPT client without ever touching the developer's real `$HOME` (and
    /// without the "Permission denied" a read-only `$HOME` would otherwise
    /// cause). `tag` only needs to be unique among the directories a single
    /// test creates. `new_in` creates the directory up front, and the client
    /// keeps reading and writing `auth.json` under it for its whole lifetime
    /// (inside `authorize()`) — callers must keep the guard alive for as long
    /// as the client itself is in use, not just until construction returns.
    ///
    /// "Never-pre-existing" is enforced, not assumed: a process-wide counter
    /// is folded into the name (pids are reused across processes and
    /// `ThreadId` numbering restarts in every process, so pid+tid alone can
    /// collide), and the call panics if the resulting path already exists —
    /// because `new_in`'s directory creation is `recursive(true)` precisely
    /// so it can reuse an already-there `.rocm/data` on a real `$HOME`, so it
    /// would silently reuse a leftover test directory too, which could let a
    /// stale `auth.json` slip a test onto the cached-token fast path it means
    /// to avoid.
    fn fresh_token_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rocm-dash-chatgpt-{tag}-{}-{:?}-{n}",
            std::process::id(),
            std::thread::current().id()
        ));
        assert!(
            !dir.exists(),
            "fresh_token_dir must be never-pre-existing, but {} already exists \
             (likely leaked by a crashed prior run); remove it before re-running \
             the suite",
            dir.display()
        );
        dir
    }

    /// Removes a [`fresh_token_dir`] directory when dropped — including on an
    /// early return or a test panic — so a failing `ChatGptAgentClient::new_in`
    /// call can't leak the directory into the OS temp dir.
    struct TokenDirGuard(std::path::PathBuf);

    impl Drop for TokenDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A [`crate::tool_exec::RocmToolExecutor`] double that records every
    /// non-`watcher_disable` call name it receives (standing in for a real
    /// read-tool invocation) and surfaces `watcher_disable` as
    /// `ApprovalRequired` (standing in for a real mutating-tool invocation,
    /// whose `call()` forwards that outcome over `approval_tx` — see
    /// `rocm_mutating_tool!` in `agent::tools`). Shared by
    /// `run_agent_request_forwards_executor_and_approval_channel` and the
    /// per-backend `*_complete_forwards_executor_and_approval_channel` wire
    /// tests below, which all need the same executor/approval-channel
    /// forwarding proof, just reached through a different call site.
    #[derive(Debug)]
    struct RecordingExec {
        read_calls: Arc<Mutex<Vec<String>>>,
    }
    impl crate::tool_exec::RocmToolExecutor for RecordingExec {
        fn execute_model_call(
            &self,
            name: &str,
            args: &serde_json::Value,
        ) -> crate::tool_exec::RocmToolOutcome {
            self.execute(name, args)
        }
        fn execute(&self, name: &str, args: &Value) -> crate::tool_exec::RocmToolOutcome {
            if name == "watcher_disable" {
                crate::tool_exec::RocmToolOutcome::ApprovalRequired(
                    crate::tool_exec::ApprovalIntent {
                        title: "Disable watcher".to_string(),
                        body: vec!["watcher_disable".to_string()],
                        name: name.to_string(),
                        arguments: args.clone(),
                    },
                )
            } else {
                self.read_calls.lock().unwrap().push(name.to_string());
                crate::tool_exec::RocmToolOutcome::Result(json!({ "doctor": "ok" }))
            }
        }
        fn execute_approved(&self, name: &str, _args: &Value) -> crate::tool_exec::RocmToolOutcome {
            panic!("execute_approved must never run inside the rig tool loop (got {name})");
        }
    }

    #[test]
    fn build_messages_preserves_role_and_order_and_drops_errors() {
        let turns = vec![
            ChatTurn::user("first user"),
            ChatTurn::agent("first agent"),
            ChatTurn::error("local error annotation"),
            ChatTurn::user("second user"),
        ];
        let msgs = build_messages(&turns);
        assert_eq!(msgs.len(), 3);
        let dbg = format!("{msgs:?}");
        let i_first_user = dbg.find("first user").expect("first user present");
        let i_first_agent = dbg.find("first agent").expect("first agent present");
        let i_second_user = dbg.find("second user").expect("second user present");
        assert!(i_first_user < i_first_agent);
        assert!(i_first_agent < i_second_user);
        assert!(!dbg.contains("local error annotation"));
    }

    #[test]
    fn annotate_reply_appends_deduped_tools() {
        let r = annotate_reply("hi".into(), &["gpu_status".into(), "gpu_status".into()]);
        assert!(r.contains("hi"));
        assert!(r.contains("via: gpu_status"));
        // No fired tools → unchanged.
        assert_eq!(annotate_reply("hi".into(), &[]), "hi");
    }

    #[tokio::test]
    async fn mock_tool_calling_answer_cites_tool() {
        // The offline "what's GPU-2 doing?" demo path — no live LLM.
        let agent =
            MockAgentClient::with_tool_call("GPU-2 is at 87% util, 71°C, 250 W.", "gpu_status");
        let history = vec![ChatTurn::user("what's GPU-2 doing?")];
        let reply = agent
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("mock reply");
        assert!(reply.contains("87% util"));
        assert!(
            reply.contains("gpu_status"),
            "reply cites the tool that fired"
        );
    }

    #[tokio::test]
    async fn mock_error_path_is_err_not_panic() {
        let agent = MockAgentClient::failing();
        let history = vec![ChatTurn::user("hi")];
        let err = agent
            .complete(&history, StateSnapshot::default(), DISCARD_DELTAS)
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Request(_)));
    }

    #[tokio::test]
    async fn mock_empty_history_is_empty_error() {
        let agent = MockAgentClient::new("x");
        let err = agent
            .complete(&[], StateSnapshot::default(), DISCARD_DELTAS)
            .await
            .unwrap_err();
        assert!(matches!(err, AgentError::Empty));
    }

    #[tokio::test]
    async fn approval_trigger_does_not_refire_on_follow_up() {
        // Hand-builds the history shape that `app::on_approval_result`
        // produces in production (it appends the approved-action result as
        // an Agent turn, not a new User turn) and feeds it straight to
        // `MockAgentClient::complete` — this does not call
        // `on_approval_result` itself. It pins the mock's own approval
        // trigger to key off the *last* turn only, so a follow-up call
        // seeing `[User(trigger), Agent(result)]` does not re-surface
        // approval a second time.
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel::<ClientMsg>();
        let agent = MockAgentClient::with_tool_call_and_approval_trigger(
            "all good",
            "gpu_status",
            "install the sdk",
            crate::tool_exec::ApprovalIntent {
                title: "Install TheRock ROCm SDK?".to_string(),
                body: vec!["install_sdk".to_string()],
                name: "install_sdk".to_string(),
                arguments: json!({}),
            },
            tx,
        );

        let first = vec![ChatTurn::user("please install the sdk")];
        let reply = agent
            .complete(&first, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("mock reply");
        assert!(reply.contains("surfaced to"));

        let follow_up = vec![
            ChatTurn::user("please install the sdk"),
            ChatTurn::agent("Installed successfully."),
        ];
        let reply = agent
            .complete(&follow_up, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("mock reply");
        assert!(
            !reply.contains("surfaced to"),
            "approval trigger re-fired on the automatic follow-up: {reply}"
        );
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn rig_client_stores_inference_params() {
        // Construction is offline (no network until complete()), so this pins
        // that the sampling knobs survive into the client that applies them to
        // every request builder. A default (all-None) client leaves them unset.
        let cfg = LlmConfig {
            base_url: "http://127.0.0.1:8000/v1".to_string(),
            model: "local-model".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        let params = InferenceParams {
            temperature: Some(0.25),
            top_p: Some(0.5),
            max_tokens: Some(512),
        };
        let client =
            RigAgentClient::new(cfg.clone(), params, None, None).expect("build rig client");
        assert_eq!(client.params, params);
        let client_default =
            RigAgentClient::new(cfg, InferenceParams::default(), None, None).expect("build");
        assert_eq!(client_default.params, InferenceParams::default());
    }

    #[test]
    fn a_bin_composed_prompt_replaces_the_default_preamble() {
        // Construction is offline, so this pins that the host-grounded prompt
        // the bin composes actually reaches the field every request's system
        // message is built from — and that demo/replay/mock, which pass None,
        // keep the standalone default.
        let cfg = LlmConfig {
            base_url: "http://127.0.0.1:8000/v1".to_string(),
            model: "local-model".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        let grounded = "You are ROCm CLI's local assistant. Operating system: Linux.";
        let client = RigAgentClient::new(cfg.clone(), InferenceParams::default(), None, None)
            .expect("build rig client")
            .with_preamble(Some(grounded.to_string()));
        assert_eq!(client.preamble(), grounded);

        for absent in [None, Some(String::new()), Some("   ".to_string())] {
            let fallback = RigAgentClient::new(cfg.clone(), InferenceParams::default(), None, None)
                .expect("build rig client")
                .with_preamble(absent.clone());
            assert_eq!(
                fallback.preamble(),
                DEFAULT_PREAMBLE,
                "no usable prompt ({absent:?}) must leave the built-in default"
            );
        }

        // Same for the other two backends: grounding must not depend on which
        // provider the operator picked, so all three accept the override.
        let token_dir = fresh_token_dir("grounding");
        let _cleanup = TokenDirGuard(token_dir.clone());
        let chatgpt = ChatGptAgentClient::new_in(
            token_dir,
            None,
            InferenceParams::default(),
            |_url, _code| {},
            None,
            None,
        )
        .expect("build chatgpt oauth client")
        .with_preamble(Some(grounded.to_string()));
        assert_eq!(chatgpt.preamble(), grounded);

        let anthropic = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: String::new(),
                model_named: true,
                api_key: Some("dummy".to_string()),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client")
        .with_preamble(Some(grounded.to_string()));
        assert_eq!(anthropic.preamble(), grounded);
    }

    #[test]
    fn token_dir_from_home_prefers_home_over_userprofile() {
        let dir = token_dir_from_home(Some("/home/alice".into()), Some("C:\\Users\\alice".into()))
            .expect("HOME is set");
        assert_eq!(
            dir,
            std::path::PathBuf::from("/home/alice")
                .join(".rocm")
                .join("data")
                .join("chatgpt-tokens")
        );
    }

    #[test]
    fn token_dir_from_home_falls_back_to_userprofile_when_home_unset() {
        let dir = token_dir_from_home(None, Some("C:\\Users\\alice".into()))
            .expect("USERPROFILE fallback is set");
        assert_eq!(
            dir,
            std::path::PathBuf::from("C:\\Users\\alice")
                .join(".rocm")
                .join("data")
                .join("chatgpt-tokens")
        );
    }

    #[test]
    fn token_dir_from_home_treats_empty_values_as_unset() {
        // An empty env var (e.g. `HOME=` in a stripped-down container) must
        // not be treated as a valid home directory.
        let err = token_dir_from_home(Some("".into()), Some("".into()))
            .expect_err("empty HOME and USERPROFILE must not count as set");
        assert!(matches!(err, AgentError::Build(_)));
        assert!(err.to_string().contains("home directory not found"));
    }

    #[test]
    fn token_dir_from_home_falls_back_to_userprofile_when_home_is_empty() {
        // `token_dir_from_home_treats_empty_values_as_unset` above only tries
        // an empty HOME alongside an empty USERPROFILE; a mutation that short-
        // circuits to the "unset" error as soon as `home` is empty — without
        // trying the fallback at all — would stay green there. This pins the
        // fallback firing when HOME is empty but USERPROFILE is actually set.
        let dir = token_dir_from_home(Some("".into()), Some("C:\\Users\\alice".into()))
            .expect("empty HOME must still fall back to a set USERPROFILE");
        assert_eq!(
            dir,
            std::path::PathBuf::from("C:\\Users\\alice")
                .join(".rocm")
                .join("data")
                .join("chatgpt-tokens")
        );
    }

    #[test]
    fn token_dir_from_home_errors_when_neither_is_set() {
        let err =
            token_dir_from_home(None, None).expect_err("must fail without $HOME or $USERPROFILE");
        assert!(matches!(err, AgentError::Build(_)));
        assert!(err.to_string().contains("$HOME/$USERPROFILE unset"));
    }

    /// `token_dir_from_home` itself is fully covered above, but every test
    /// that used to exercise [`ChatGptAgentClient::new`]'s own derivation —
    /// `std::env::var_os("HOME")`/`"USERPROFILE"` into that function — moved
    /// to [`ChatGptAgentClient::new_in`], which takes the directory directly
    /// and so proves nothing about `new`'s wiring to it. Production calls
    /// `new(...).ok()`, so a broken wiring would silently leave chat without
    /// an agent with nothing to catch it.
    ///
    /// Reads the real environment opportunistically (whatever `$HOME`/
    /// `$USERPROFILE` happen to be on the test runner) instead of asserting
    /// a specific directory, and checks `new`'s own outcome agrees with
    /// `token_dir_from_home` fed the same two values — so this needs no env
    /// mutation and cannot race the other tests that read `$HOME` via `new`.
    ///
    /// This *does* write under the real `$HOME`/`$USERPROFILE`, the same as
    /// any other call to `new`: `new_in` creates the token-cache directory up
    /// front (`new`'s own doc comment's "No network I/O happens here" is
    /// about the OAuth login, not the filesystem). On success this also
    /// checks that the directory `token_dir_from_home` derives is the one
    /// `new` actually created, which a bare `is_ok()`/`is_err()` comparison
    /// would miss. (A precedence bug inside `token_dir_from_home` itself is
    /// already covered by the dedicated `token_dir_from_home_*` tests above,
    /// since both `expected` and `new` feed it the same two values in the
    /// same order.) Cleanup removes every path segment this call created —
    /// not just the leaf — stopping at the first ancestor that already
    /// existed, so a `$HOME` with no prior `.rocm` directory at all doesn't
    /// leak one. Each created segment is removed individually with
    /// `remove_dir` (not `remove_dir_all`), deepest first: a plain
    /// `remove_dir_all` on the shallowest missing ancestor — which on a
    /// fresh runner can be `~/.rocm` itself — would delete anything another
    /// process wrote under it in this window (a parallel test binary, or a
    /// real `rocm` run on a developer machine); `remove_dir` only removes a
    /// directory this call made and that is still empty, so an unexpected
    /// concurrent write aborts the cleanup at that level instead of being
    /// silently deleted. Where `$HOME` exists but isn't writable, `new` is
    /// expected to fail with `Build("cannot create token cache dir…")`; that
    /// still counts as agreement; a failure for any other reason does not.
    ///
    /// This does NOT catch a `HOME`/`USERPROFILE` swap at `new`'s call site:
    /// on every host where only one of the two is ever set (every Linux CI
    /// runner, since `USERPROFILE` is Windows-only), `token_dir_from_home`'s
    /// own fallback makes the swapped call land on the same directory as the
    /// correct one. See
    /// `chatgpt_new_with_env_derives_token_dir_from_distinct_home_and_userprofile`
    /// below for that case, which sets both to distinct values deterministically.
    #[test]
    fn chatgpt_new_agrees_with_token_dir_from_home_on_the_real_environment() {
        let expected =
            token_dir_from_home(std::env::var_os("HOME"), std::env::var_os("USERPROFILE"));
        // Every ancestor of `expected` that doesn't exist yet, deepest
        // first — `new_in`'s `DirBuilder::recursive(true)` may create more
        // than just the leaf, and cleanup must remove exactly what it
        // created, one empty directory at a time (see doc comment above).
        let cleanup_dirs: Vec<std::path::PathBuf> = expected
            .as_ref()
            .ok()
            .map(|dir| {
                let mut created = Vec::new();
                let mut p: &std::path::Path = dir.as_path();
                while !p.exists() {
                    created.push(p.to_path_buf());
                    match p.parent() {
                        Some(parent) => p = parent,
                        None => break,
                    }
                }
                created
            })
            .unwrap_or_default();
        let result = ChatGptAgentClient::new(
            None,
            InferenceParams::default(),
            |_, _| panic!("device-code callback must not fire during construction"),
            None,
            None,
        );
        match &expected {
            Ok(dir) => match result {
                Ok(_) => {
                    assert!(
                        dir.is_dir(),
                        "new() succeeded but did not create the directory \
                         token_dir_from_home derived: {}",
                        dir.display()
                    );
                    for d in &cleanup_dirs {
                        // Ignore errors: a non-empty directory (something
                        // else wrote into it concurrently) just stops the
                        // cleanup at that level rather than deleting it.
                        let _ = std::fs::remove_dir(d);
                    }
                }
                Err(AgentError::Build(msg)) if msg.contains("cannot create token cache dir") => {
                    // `$HOME` exists but isn't writable on this runner — not
                    // a wiring bug, so this still counts as agreement.
                }
                Err(e) => {
                    panic!("token_dir_from_home succeeded but new() failed unexpectedly: {e}")
                }
            },
            Err(_) => assert!(
                matches!(result, Err(AgentError::Build(_))),
                "token_dir_from_home failed on this environment but new() did not"
            ),
        }
    }

    /// Pins `new`'s wiring into `token_dir_from_home` deterministically: two
    /// distinct, freshly-generated temp directories stand in for `$HOME` and
    /// `$USERPROFILE`, so a swap at `new`'s call site is caught on every
    /// host, unlike the real-environment test above, which can't tell a swap
    /// apart from a correct call wherever only one of the two is ever set.
    ///
    /// This always supplies `HOME`, so it cannot catch a typo'd
    /// `"USERPROFILE"` lookup key: `token_dir_from_home`'s own precedence
    /// means the fallback value is never read when `HOME` is set, so the
    /// wrong key and the right key produce the same directory here. See
    /// `chatgpt_new_with_env_falls_back_to_userprofile_when_home_is_unset`
    /// below for that case.
    #[test]
    fn chatgpt_new_with_env_derives_token_dir_from_distinct_home_and_userprofile() {
        let home_root = fresh_token_dir("new-with-env-home");
        let profile_root = fresh_token_dir("new-with-env-profile");
        let _cleanup_home = TokenDirGuard(home_root.clone());
        let _cleanup_profile = TokenDirGuard(profile_root.clone());

        let home_os = home_root.clone().into_os_string();
        let profile_os = profile_root.clone().into_os_string();
        let result = ChatGptAgentClient::new_with_env(
            move |k| match k {
                "HOME" => Some(home_os.clone()),
                "USERPROFILE" => Some(profile_os.clone()),
                _ => None,
            },
            None,
            InferenceParams::default(),
            |_, _| panic!("device-code callback must not fire during construction"),
            None,
            None,
        );
        if let Err(e) = &result {
            panic!("expected new_with_env to succeed: {e}");
        }

        let expected_dir = home_root.join(".rocm").join("data").join("chatgpt-tokens");
        assert!(
            expected_dir.is_dir(),
            "new_with_env must create the token dir under HOME, not USERPROFILE: {}",
            expected_dir.display()
        );
        assert!(
            !profile_root.join(".rocm").exists(),
            "new_with_env must not have written anything under USERPROFILE when HOME is set"
        );
    }

    /// Companion to the test above: that one always supplies `HOME`, so the
    /// `USERPROFILE` fallback through `new_with_env` is never taken, and a
    /// typo'd `"USERPROFILE"` lookup key at the call site goes undetected
    /// (the lookup falls through to `None`, same as the untouched key would
    /// when `HOME` already satisfies `token_dir_from_home`). This sets
    /// `HOME` to `None` and `USERPROFILE` to a distinct, freshly-generated
    /// temp directory, so the fallback path itself — and a typo in the
    /// `USERPROFILE` lookup key — are both exercised and caught: a typo
    /// makes the lookup return `None` for both variables, which
    /// `token_dir_from_home` rejects.
    #[test]
    fn chatgpt_new_with_env_falls_back_to_userprofile_when_home_is_unset() {
        let profile_root = fresh_token_dir("new-with-env-profile-only");
        let _cleanup_profile = TokenDirGuard(profile_root.clone());

        let profile_os = profile_root.clone().into_os_string();
        let result = ChatGptAgentClient::new_with_env(
            move |k| match k {
                "USERPROFILE" => Some(profile_os.clone()),
                _ => None,
            },
            None,
            InferenceParams::default(),
            |_, _| panic!("device-code callback must not fire during construction"),
            None,
            None,
        );
        if let Err(e) = &result {
            panic!("expected new_with_env to fall back to USERPROFILE when HOME is unset: {e}");
        }

        let expected_dir = profile_root
            .join(".rocm")
            .join("data")
            .join("chatgpt-tokens");
        assert!(
            expected_dir.is_dir(),
            "new_with_env must create the token dir under USERPROFILE when HOME is unset: {}",
            expected_dir.display()
        );
    }

    #[test]
    fn chatgpt_rejects_temperature_and_top_p_together() {
        let params = InferenceParams {
            temperature: Some(0.25),
            top_p: Some(0.5),
            max_tokens: None,
        };
        let error = validate_chatgpt_inference_params(&params)
            .expect_err("Responses API must reject mutually exclusive controls");
        assert!(matches!(error, AgentError::Build(_)));
        assert!(error.to_string().contains("either temperature or top_p"));

        assert!(
            validate_chatgpt_inference_params(&InferenceParams {
                temperature: Some(0.25),
                ..InferenceParams::default()
            })
            .is_ok()
        );
        assert!(
            validate_chatgpt_inference_params(&InferenceParams {
                top_p: Some(0.5),
                ..InferenceParams::default()
            })
            .is_ok()
        );
    }

    /// Manual-demo verification of the live Rig path (tool-calling) against a
    /// local OpenAI-compatible endpoint. NOT run in CI (no live LLM). Run with:
    /// `cargo test -p rocm-dash-tui --lib rig_round_trip -- --ignored`
    /// after starting a local endpoint (e.g. vLLM/Ollama at 127.0.0.1:8000/v1).
    #[tokio::test]
    #[ignore = "requires a live local OpenAI-compatible endpoint"]
    async fn rig_round_trip_against_local_endpoint() {
        let cfg = LlmConfig {
            base_url: "http://127.0.0.1:8000/v1".to_string(),
            model: "local-model".to_string(),
            model_named: true,
            api_key: None,
            auth_header: None,
        };
        let client = RigAgentClient::new(cfg, InferenceParams::default(), None, None)
            .expect("build rig client");
        let history = vec![ChatTurn::user("What's GPU-2 doing? Use the tools.")];
        let reply = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("live reply");
        assert!(!reply.is_empty());
    }

    /// Live round-trip against an OpenAI-compatible endpoint with a custom auth
    /// header. NOT run in CI. Configure via environment variables:
    /// - `LLM_TEST_BASE_URL` (required): base URL of the endpoint
    /// - `LLM_TEST_API_KEY` (required): API key or subscription key
    /// - `LLM_TEST_AUTH_HEADER` (optional): auth header name; defaults to `Authorization` Bearer
    /// - `LLM_TEST_MODEL` (optional): model name; defaults to `gpt-4o-mini`
    ///
    /// Run with:
    /// `cargo test -p rocm-dash-tui --lib rig_round_trip_against_custom_endpoint -- --ignored --nocapture`
    #[tokio::test]
    #[ignore = "requires LLM_TEST_BASE_URL and LLM_TEST_API_KEY environment variables"]
    async fn rig_round_trip_against_custom_endpoint() {
        let base_url = std::env::var("LLM_TEST_BASE_URL").expect("set LLM_TEST_BASE_URL");
        let key = std::env::var("LLM_TEST_API_KEY").expect("set LLM_TEST_API_KEY");
        let auth_header = std::env::var("LLM_TEST_AUTH_HEADER").ok();
        let model = std::env::var("LLM_TEST_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let cfg = LlmConfig {
            base_url,
            model,
            model_named: true,
            api_key: Some(key),
            auth_header,
        };
        let client = RigAgentClient::new(cfg, InferenceParams::default(), None, None)
            .expect("build rig client");
        let history = vec![ChatTurn::user("Reply with exactly: gateway ok")];
        let reply = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("gateway reply");
        assert!(!reply.is_empty());
    }

    #[test]
    fn chatgpt_oauth_client_builds_offline_without_taking_a_key() {
        // Construction is offline (login is deferred to authorize() in
        // complete()); the device-code callback is wired but not yet invoked.
        // Crucially, the constructor signature takes NO api_key — the env-only
        // key invariant is structurally preserved on the no-key path.
        let fired = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = fired.clone();
        let token_dir = fresh_token_dir("offline-no-key");
        let _cleanup = TokenDirGuard(token_dir.clone());
        let client = ChatGptAgentClient::new_in(
            token_dir,
            Some("gpt-5.3-codex".to_string()),
            InferenceParams::default(),
            move |url, code| {
                // Would surface in the chat tab during a real device-code login.
                sink.lock().unwrap().push(format!("{url}|{code}"));
            },
            None,
            None,
        )
        .expect("build chatgpt oauth client");
        assert_eq!(client.model, "gpt-5.3-codex");
        // No network happened, so the handler has not fired yet.
        assert!(fired.lock().unwrap().is_empty());
    }

    #[test]
    fn chatgpt_oauth_client_defaults_model_when_none() {
        let token_dir = fresh_token_dir("default-model");
        let _cleanup = TokenDirGuard(token_dir.clone());
        let client = ChatGptAgentClient::new_in(
            token_dir,
            None,
            InferenceParams::default(),
            |_url, _code| {},
            None,
            None,
        )
        .expect("build chatgpt oauth client");
        assert_eq!(
            client.model,
            rig::providers::chatgpt::GPT_5_3_CODEX,
            "the no-key default uses the provider's Codex model"
        );
    }

    /// The token cache holds plaintext OAuth access/refresh tokens, so
    /// `new_in` creates its directory at mode `0o700` (owner-only) rather
    /// than leaving it world- or group-accessible. That mode-setting code
    /// pre-dates this PR and moved into `new_in` unchanged, but nothing
    /// asserted it — `new_in` now makes it a one-line check.
    ///
    /// The directory is pre-created at `0o755` before `new_in` runs, so this
    /// pins the `set_permissions` tightening branch specifically: against a
    /// brand-new (never-pre-existing) directory, the initial
    /// `DirBuilder::mode(0o700)` call alone would already leave the dir at
    /// `0o700`, and this test couldn't tell the tightening branch apart from
    /// removing it outright.
    #[cfg(unix)]
    #[test]
    fn chatgpt_new_in_creates_token_dir_with_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let token_dir = fresh_token_dir("owner-only-mode");
        let _cleanup = TokenDirGuard(token_dir.clone());
        std::fs::create_dir_all(&token_dir).expect("pre-create token dir");
        std::fs::set_permissions(&token_dir, std::fs::Permissions::from_mode(0o755))
            .expect("relax token dir to 0o755 before new_in tightens it");

        let _client = ChatGptAgentClient::new_in(
            token_dir.clone(),
            None,
            InferenceParams::default(),
            |_url, _code| {},
            None,
            None,
        )
        .expect("build chatgpt oauth client");

        let mode = std::fs::metadata(&token_dir)
            .expect("token dir should exist after new_in")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            mode, 0o700,
            "token cache dir must be owner-only (0o700), got {mode:o}"
        );
    }

    /// `ChatGptAgentClient::complete`'s empty-history guard (clients.rs, ahead
    /// of its param validation and device-code `authorize()`) is otherwise
    /// protected only by a comment. Pin it: an empty history must return
    /// `AgentError::Empty` without the device-code callback ever firing.
    ///
    /// Builds via [`ChatGptAgentClient::new_in`] with a fresh, token-free
    /// directory instead of `ChatGptAgentClient::new`'s real `$HOME`: a
    /// developer machine already signed in to ChatGPT has a cached token
    /// there, and against that real cache, deleting the guard entirely would
    /// still return `Empty` for the wrong reason — `authorize()` runs first
    /// regardless, returns early via the cached token without firing the
    /// device-code callback, and only then does `run_agent_request`'s own
    /// `history.split_last()` check reject the empty history. This test
    /// would pass without ever exercising the dedicated guard it exists to
    /// catch. `new_in` takes the directory directly, so no process-wide
    /// `$HOME` mutation (and no lock against the other tests that read it
    /// via `new`) is needed at all.
    ///
    /// This closes that gap but not a second one: rig-core's device-code
    /// endpoints (`auth.openai.com`) are compile-time constants with no
    /// override hook, so on a host with real internet access and the guard
    /// removed, this test would reach OpenAI's real auth service and poll for
    /// up to 15 minutes before failing. The `complete()` call below is
    /// wrapped in a 5s timeout so that regression still fails fast here.
    #[tokio::test]
    async fn chatgpt_empty_history_is_empty_error_without_auth() {
        let fired = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = fired.clone();

        let token_dir = fresh_token_dir("empty-history");
        let _cleanup = TokenDirGuard(token_dir.clone());
        let client = ChatGptAgentClient::new_in(
            token_dir,
            None,
            InferenceParams::default(),
            move |url, code| {
                sink.lock().unwrap().push(format!("{url}|{code}"));
            },
            None,
            None,
        )
        .expect("build chatgpt oauth client");

        let err = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            client.complete(&[], fixture_snapshot(), DISCARD_DELTAS),
        )
        .await
        .expect("complete() must not hang past 5s even if its empty-history guard regresses")
        .expect_err("empty history must be rejected");
        assert!(matches!(err, AgentError::Empty));
        assert!(
            fired.lock().unwrap().is_empty(),
            "device-code callback must not fire on the empty-history short-circuit"
        );
    }

    /// Each backend reports the id it will actually put on the wire. The TUI
    /// titles the chat with this, so a getter reading the wrong field names a
    /// model nobody is talking to.
    #[test]
    fn every_backend_reports_the_model_it_sends() {
        let rig = RigAgentClient::new(
            LlmConfig {
                base_url: "http://127.0.0.1:8000/v1".to_string(),
                model: "Qwen3-Coder-30B".to_string(),
                model_named: true,
                api_key: None,
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build rig client");
        assert_eq!(AgentClient::model(&rig), "Qwen3-Coder-30B");
        assert!(
            !AgentClient::model_is_placeholder(&rig),
            "a named config yields a named model"
        );

        // The Anthropic backend resolves its own default from an empty model,
        // which is the case no other layer can report.
        let anthropic = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: String::new(),
                model_named: true,
                api_key: Some("dummy".to_string()),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client");
        assert_eq!(
            AgentClient::model(&anthropic),
            rig::providers::anthropic::completion::CLAUDE_SONNET_4_6
        );
        assert!(
            !AgentClient::model_is_placeholder(&anthropic),
            "the provider's own default is a real id, not a stand-in"
        );

        let named = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: "claude-opus-4-7".to_string(),
                model_named: true,
                api_key: Some("dummy".to_string()),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client");
        assert_eq!(AgentClient::model(&named), "claude-opus-4-7");

        let unnamed = RigAgentClient::new(
            LlmConfig {
                base_url: "http://127.0.0.1:8000/v1".to_string(),
                model: crate::llm::DEFAULT_CHAT_MODEL.to_string(),
                model_named: false,
                api_key: None,
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build rig client");
        assert!(
            AgentClient::model_is_placeholder(&unnamed),
            "an unnamed config yields the stand-in"
        );

        let token_dir = fresh_token_dir("reports-model");
        let _cleanup = TokenDirGuard(token_dir.clone());
        let oauth = ChatGptAgentClient::new_in(
            token_dir,
            None,
            InferenceParams::default(),
            |_url, _code| {},
            None,
            None,
        )
        .expect("build chatgpt oauth client");
        assert_eq!(
            AgentClient::model(&oauth),
            rig::providers::chatgpt::GPT_5_3_CODEX
        );
        assert!(!AgentClient::model_is_placeholder(&oauth));

        assert_eq!(AgentClient::model(&MockAgentClient::new("r")), "mock");
        assert!(!AgentClient::model_is_placeholder(&MockAgentClient::new(
            "r"
        )));
        assert_eq!(
            AgentClient::model(&MockAgentClient::new("r").with_model("m-1")),
            "m-1"
        );
    }

    #[test]
    fn anthropic_backend_constructs_and_is_agentclient() {
        // Offline construction with a dummy key (no network until complete()).
        // An empty model falls back to CLAUDE_SONNET_4_6.
        let client = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: String::new(),
                model_named: true,
                api_key: Some("dummy".to_string()),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client");
        assert_eq!(
            client.model,
            rig::providers::anthropic::completion::CLAUDE_SONNET_4_6,
            "empty model defaults to Claude Sonnet"
        );
        // It is usable behind the swappable `AgentClient` seam (object-safe).
        let _erased: Arc<dyn AgentClient> = Arc::new(client);
    }

    #[test]
    fn anthropic_requires_key() {
        // No api_key → a Build error naming the env var; nothing constructs.
        // (The Ok variant isn't Debug, so let-else rather than unwrap_err.)
        let Err(err) = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: String::new(),
                model_named: true,
                api_key: None,
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        ) else {
            panic!("expected a Build error without a key");
        };
        assert!(matches!(err, AgentError::Build(_)));
        assert!(
            err.to_string().contains("ANTHROPIC_API_KEY"),
            "error names the required env var: {err}"
        );
    }

    #[test]
    fn anthropic_honors_explicit_model() {
        let client = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: "claude-opus-4-7".to_string(),
                model_named: true,
                api_key: Some("dummy".to_string()),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client");
        assert_eq!(client.model, "claude-opus-4-7");
    }

    #[test]
    fn all_backends_register_same_rocm_tools() {
        // Contract: every backend's complete() registers the SAME three tool
        // sets — telemetry (register_telemetry_tools), read ROCm
        // (register_rocm_read_tools), and mutating ROCm
        // (register_rocm_mutating_tools) — so capability + approval parity holds
        // across local/openai/anthropic. This enumerates the canonical sets that
        // those shared helpers register; the helper call sites now live in one
        // place, `run_agent_request`, which RigAgentClient, ChatGptAgentClient,
        // and AnthropicAgentClient all call into.
        // `run_agent_request_registers_tool_sets_and_enforces_turn_limit` below
        // asserts those tools are actually sent on the wire from that one site.
        //
        // Telemetry set: register_telemetry_tools registers exactly the
        // tools in TELEMETRY_TOOL_NAMES (GpuStatus, ListInstances, BenchSummary,
        // TokensPerWatt). Pinning the size here means the telemetry
        // registration can't silently diverge from the canonical set.
        assert_eq!(
            TELEMETRY_TOOL_NAMES.len(),
            4,
            "canonical telemetry set size"
        );
        for n in TELEMETRY_TOOL_NAMES {
            assert!(!n.is_empty(), "empty telemetry tool name");
            // Telemetry tools are disjoint from both ROCm sets.
            assert!(
                !ROCM_READ_TOOL_NAMES.contains(&n),
                "telemetry tool {n} collides with read set"
            );
            assert!(
                !ROCM_MUTATING_TOOL_NAMES.contains(&n),
                "telemetry tool {n} collides with mutating set"
            );
        }
        assert_eq!(
            ROCM_READ_TOOL_NAMES.len(),
            14,
            "canonical read-tool set size"
        );
        assert_eq!(
            ROCM_MUTATING_TOOL_NAMES.len(),
            6,
            "canonical mutating-tool set size"
        );
        // The two sets are disjoint (no tool is both read and mutating).
        for n in ROCM_MUTATING_TOOL_NAMES {
            assert!(
                !ROCM_READ_TOOL_NAMES.contains(&n),
                "tool {n} is in both sets"
            );
        }
        // Every name is non-empty (a registered tool must have a NAME).
        for n in ROCM_READ_TOOL_NAMES
            .iter()
            .chain(ROCM_MUTATING_TOOL_NAMES.iter())
        {
            assert!(!n.is_empty(), "empty tool name in canonical set");
        }
    }

    /// Offline (no network) coverage for `run_agent_request` itself — the
    /// helper `MockAgentClient`-backed tests above never reach, since
    /// `MockAgentClient::complete` is independent mock logic that bypasses it
    /// entirely. Drives it through rig-core's `test_utils::MockCompletionModel`
    /// instead of a real provider.
    ///
    /// Scripts more tool-call turns than [`MAX_TOOL_TURNS`] so the agent loop
    /// can never produce a final answer and must exhaust the turn limit —
    /// that's what forces every registered tool set through `run_agent_request`
    /// onto the wire (the model only ever sees tool definitions on the request
    /// it's given) and pins `run_agent_request`'s `.max_turns(MAX_TOOL_TURNS)`
    /// call, both of which no ignored round-trip test and no `MockAgentClient`
    /// test exercises.
    #[tokio::test]
    async fn run_agent_request_registers_tool_sets_and_enforces_turn_limit() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let turns: Vec<Vec<MockStreamEvent>> = (0..MAX_TOOL_TURNS + 5)
            .map(|i| {
                vec![MockStreamEvent::tool_call(
                    format!("call_{i}"),
                    "gpu_status",
                    json!({}),
                )]
            })
            .collect();
        let model = MockCompletionModel::from_stream_turns(turns);
        let recorded = model.clone();
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);

        let params = InferenceParams::default();
        let history = [ChatTurn::user("loop forever")];

        let err = run_agent_request(
            agent,
            &params,
            None,
            None,
            None,
            &history,
            fixture_snapshot(),
            "mock-test",
            DISCARD_DELTAS,
        )
        .await
        .expect_err("a tool-call-only script must exhaust the turn limit");
        let AgentError::Request(msg) = err else {
            panic!("expected AgentError::Request wrapping rig's MaxTurnsError, got {err:?}");
        };
        // Pinned whole, not `contains`: the point is that the streaming path
        // surfaces the SAME sentence the non-streaming `prompt()` one did,
        // with no second `PromptError:` wrapper in front of it
        // (`streaming_error_text`). A `contains` passed either way.
        assert_eq!(
            msg,
            format!("MaxTurnError: (reached max turn limit: {MAX_TOOL_TURNS})"),
            "the turn-limit failure must read as rig's PromptError does, unwrapped"
        );

        // The model actually received the registered tool definitions on the
        // wire — proves run_agent_request's three register_* calls ran, not
        // just that they type-check.
        let requests = recorded.requests();
        let sent_tool_names: std::collections::BTreeSet<&str> = requests
            .first()
            .expect("at least one request was sent before the turn limit was hit")
            .tools
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        // Exactly the canonical registry reaches the model: nothing registered
        // outside the three name tables (the retired `list_skills` and
        // `skill_plan` included), and nothing in them left unregistered. A new
        // tool is added to its table in the same change, which keeps this true.
        let expected_tool_names: std::collections::BTreeSet<&str> = TELEMETRY_TOOL_NAMES
            .iter()
            .chain(ROCM_READ_TOOL_NAMES.iter())
            .chain(ROCM_MUTATING_TOOL_NAMES.iter())
            .copied()
            .collect();
        assert_eq!(
            sent_tool_names, expected_tool_names,
            "the tool names sent on the wire must equal the canonical registry"
        );

        // Sanity bound on the request count: enough to have tried every
        // scripted turn up to the limit, not an early bail-out or a runaway
        // loop. The script above is deliberately longer than this bound
        // (MAX_TOOL_TURNS + 5 turns scripted, vs. MAX_TOOL_TURNS + 2 expected
        // requests) so the turn limit — not running out of scripted turns —
        // is what ends the loop; rig-core 0.38.1's own +1/-1 internal
        // bookkeeping is what fixes the request count at MAX_TOOL_TURNS + 2.
        assert_eq!(
            recorded.request_count(),
            MAX_TOOL_TURNS + 2,
            "rig-core 0.38.1 fixes the request count at MAX_TOOL_TURNS + 2"
        );
    }

    /// Offline coverage for the parts of `run_agent_request`'s wiring the test
    /// above does not reach: it drives a default-params, single-turn history
    /// through the turn-limit error path, so it would still pass with
    /// `apply_inference_params` dropped, the wrong end of `history` split off,
    /// a swapped prompt source, or the wrong `fired` log handed to
    /// `finish_agent_request` — none of those change a default `InferenceParams`
    /// or an empty `prior` slice.
    ///
    /// This test instead scripts a successful run: a history with two prior
    /// turns plus the live prompt, and non-default temperature/top_p/max_tokens.
    /// It asserts directly on the `CompletionRequest` `MockCompletionModel`
    /// recorded — chat history (order and content), the prompt, and every
    /// sampling field `apply_inference_params` sets — plus that a successful
    /// reply carries the `fired`-log annotation for the tool the script calls.
    #[tokio::test]
    async fn run_agent_request_forwards_history_and_params_and_annotates_reply() {
        use rig::completion::Message;
        use rig::completion::message::UserContent;
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let model = MockCompletionModel::from_stream_turns([
            vec![MockStreamEvent::tool_call(
                "call_0",
                "gpu_status",
                json!({}),
            )],
            vec![
                MockStreamEvent::text("GPU 0 "),
                MockStreamEvent::text("is healthy."),
            ],
        ]);
        let recorded = model.clone();
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);

        let params = InferenceParams {
            temperature: Some(0.4),
            top_p: Some(0.2),
            max_tokens: Some(256),
        };
        let history = [
            ChatTurn::user("first, check gpu 0"),
            ChatTurn::agent("checked once already"),
            ChatTurn::user("check gpu 0 again"),
        ];

        let reply = run_agent_request(
            agent,
            &params,
            None,
            None,
            None,
            &history,
            fixture_snapshot(),
            "mock-test",
            DISCARD_DELTAS,
        )
        .await
        .expect("scripted tool call then text turn should succeed");

        assert!(
            reply.contains("⚙ via: gpu_status"),
            "reply should carry the fired-tool annotation: {reply}"
        );

        let requests = recorded.requests();
        let first = requests.first().expect("at least one request was sent");

        // Sampling knobs: all three of apply_inference_params's branches ran.
        assert_eq!(first.temperature, Some(f64::from(0.4_f32)));
        assert_eq!(first.max_tokens, Some(256));
        let top_p = first
            .additional_params
            .as_ref()
            .and_then(|v| v.get("top_p"))
            .and_then(serde_json::Value::as_f64);
        assert_eq!(top_p, Some(f64::from(0.2_f32)));

        // History: the preamble (rig's own leading system message), then
        // build_messages(prior) (the first two turns), then the live prompt
        // (the third turn, `last.content`) appended by rig itself — proves
        // `history.split_last()` split the right way and `last.content` (not
        // `prior`) became the prompt.
        let chat_history: Vec<Message> = first.chat_history.iter().cloned().collect();
        assert_eq!(chat_history.len(), 4, "got: {chat_history:?}");
        assert_eq!(chat_history[1], Message::user("first, check gpu 0"));
        assert_eq!(chat_history[2], Message::assistant("checked once already"));
        let Message::User { content } = &chat_history[3] else {
            panic!(
                "expected the live prompt as a trailing user message, got {:?}",
                chat_history[3]
            );
        };
        assert!(matches!(
            content.first(),
            UserContent::Text(t) if t.text == "check gpu 0 again"
        ));

        // The snapshot `run_agent_request` hands to `register_telemetry_tools`
        // reaches `gpu_status`'s own output, not just the fired-tool log: the
        // second request (after the tool call) must carry the tool result
        // derived from `fixture_snapshot()`'s GPUs, not an empty/default one.
        let second = requests
            .get(1)
            .expect("a follow-up request should carry the tool result");
        let second_history: Vec<Message> = second.chat_history.iter().cloned().collect();
        let tool_result_text = second_history
            .iter()
            .find_map(|m| match m {
                Message::User { content } => content.iter().find_map(|c| match c {
                    UserContent::ToolResult(r) => r.content.iter().find_map(|c| match c {
                        rig::completion::message::ToolResultContent::Text(t) => {
                            Some(t.text.clone())
                        }
                        rig::completion::message::ToolResultContent::Image(_) => None,
                    }),
                    _ => None,
                }),
                _ => None,
            })
            .expect("follow-up request should carry a tool-result message");
        assert!(
            tool_result_text.contains("gpu-1"),
            "tool result should carry fixture_snapshot()'s GPU data, got: {tool_result_text}"
        );
    }

    /// Pins the one remaining branch inside `run_agent_request` the two tests
    /// above never take: an empty history. Both Rig and Anthropic now reach
    /// `AgentError::Empty` only through `history.split_last()` here (ChatGPT
    /// still has its own earlier guard) — nothing calls `run_agent_request`
    /// with `&[]`, so a swap to a different error, or a change that lets an
    /// empty history reach the model, would stay green.
    #[tokio::test]
    async fn run_agent_request_returns_empty_for_an_empty_history() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let model = MockCompletionModel::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
        let recorded = model.clone();
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);

        let err = run_agent_request(
            agent,
            &InferenceParams::default(),
            None,
            None,
            None,
            &[],
            fixture_snapshot(),
            "mock-test",
            DISCARD_DELTAS,
        )
        .await
        .expect_err("an empty history must be rejected before any request is built");

        assert!(matches!(err, AgentError::Empty), "got: {err:?}");
        assert_eq!(
            recorded.request_count(),
            0,
            "no request should reach the model for an empty history"
        );
    }

    /// The ticket's first acceptance criterion, at the backend seam: answer
    /// text is handed over in the pieces the model produced it in, while the
    /// request is still running, and the return value is still the whole
    /// reply.
    #[tokio::test]
    async fn the_answer_reaches_the_sink_in_pieces_and_still_returns_whole() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let model = MockCompletionModel::from_stream_turns([[
            MockStreamEvent::text("GPU 0 "),
            MockStreamEvent::text("is healthy."),
        ]]);
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);
        let (seen, sink) = recording_sink();

        let reply = run_agent_request(
            agent,
            &InferenceParams::default(),
            None,
            None,
            None,
            &[ChatTurn::user("check gpu 0")],
            fixture_snapshot(),
            "mock-test",
            &sink,
        )
        .await
        .expect("the scripted stream should succeed");

        assert_eq!(
            recorded(&seen),
            ["GPU 0 ", "is healthy."],
            "each scripted chunk must be handed over on its own — one entry \
             holding the whole answer means it was assembled before the UI \
             saw any of it"
        );
        assert_eq!(reply, "GPU 0 is healthy.");
    }

    /// Tool traffic is not answer text. A request that calls a tool before
    /// answering streams only what the model said to the operator, and the
    /// finished reply still carries the fired-tool annotation — which rides
    /// the return value, never the deltas, so the reducer's finalise step is
    /// what puts it on screen.
    #[tokio::test]
    async fn a_tool_calling_request_streams_the_answer_not_the_tool_traffic() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let model = MockCompletionModel::from_stream_turns([
            vec![MockStreamEvent::tool_call(
                "call_0",
                "gpu_status",
                json!({}),
            )],
            vec![
                MockStreamEvent::text("GPU 0 "),
                MockStreamEvent::text("is healthy."),
            ],
        ]);
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);
        let (seen, sink) = recording_sink();

        let reply = run_agent_request(
            agent,
            &InferenceParams::default(),
            None,
            None,
            None,
            &[ChatTurn::user("check gpu 0")],
            fixture_snapshot(),
            "mock-test",
            &sink,
        )
        .await
        .expect("a tool call then a text turn should succeed");

        assert_eq!(
            recorded(&seen),
            ["GPU 0 ", "is healthy."],
            "the tool call itself is not something to show as an answer"
        );
        assert!(
            reply.starts_with("GPU 0 is healthy.") && reply.contains("⚙ via: gpu_status"),
            "the annotation belongs to the finished reply, not the stream: {reply}"
        );
    }

    /// A stream that dies part-way is still an error — but whatever it
    /// delivered first was really said, so the backend must have handed that
    /// over before failing. The reducer test
    /// `a_stream_that_fails_part_way_keeps_its_text_and_stops_the_spinner`
    /// is the other half: it pins that the partial answer is kept on screen.
    #[tokio::test]
    async fn a_stream_that_fails_part_way_has_already_handed_over_what_it_said() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let model = MockCompletionModel::from_stream_turns([[
            MockStreamEvent::text("GPU 0 "),
            MockStreamEvent::error("the endpoint went away"),
        ]]);
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);
        let (seen, sink) = recording_sink();

        let err = run_agent_request(
            agent,
            &InferenceParams::default(),
            None,
            None,
            None,
            &[ChatTurn::user("check gpu 0")],
            fixture_snapshot(),
            "mock-test",
            &sink,
        )
        .await
        .expect_err("a stream that errors must not be reported as a reply");

        assert!(matches!(err, AgentError::Request(_)), "{err:?}");
        assert_eq!(
            recorded(&seen),
            ["GPU 0 "],
            "the text that arrived before the failure still reached the UI"
        );
    }

    /// The offline mock streams too, so `--chat-mock` (and the journeys built
    /// on it) exercise the same arrival path a served model does rather than
    /// a one-lump reply no backend produces.
    #[tokio::test]
    async fn the_offline_mock_hands_over_its_reply_before_annotating_it() {
        let (seen, sink) = recording_sink();

        let reply = MockAgentClient::with_tool_call("GPU 2 is hot", "gpu_status")
            .complete(
                &[ChatTurn::user("how hot is it?")],
                StateSnapshot::default(),
                &sink,
            )
            .await
            .expect("the mock answers");

        let pieces = recorded(&seen);
        assert!(pieces.len() > 1, "the mock must not answer in one lump");
        assert_eq!(
            pieces.concat(),
            "GPU 2 is hot",
            "the pieces must reassemble to the reply byte for byte"
        );
        assert!(
            reply.contains("⚙ via: gpu_status") && !pieces.concat().contains("⚙ via"),
            "the annotation rides the finished reply, not the deltas: {reply}"
        );
    }

    /// Pins the other wiring `run_agent_request` moved to its one shared
    /// site: the optional ROCm tool executor and the mutating-tool approval
    /// channel. Both tests above pass `None` for each, so a dropped forward —
    /// e.g. `None` replacing `executor`/`approval_tx` at the call into
    /// `register_rocm_read_tools`/`register_rocm_mutating_tools` — would stay
    /// green. Scripts one read-tool call and one mutating-tool call through a
    /// real executor + channel and asserts both reached their registered
    /// tool: the executor saw the read call, `approval_tx` received the
    /// mutating call's approval intent, and the reply names both tools.
    #[tokio::test]
    async fn run_agent_request_forwards_executor_and_approval_channel() {
        use rig::test_utils::{MockCompletionModel, MockStreamEvent};

        let read_calls = Arc::new(Mutex::new(Vec::new()));
        let exec: SharedRocmToolExecutor = Arc::new(RecordingExec {
            read_calls: read_calls.clone(),
        });
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ClientMsg>();

        let model = MockCompletionModel::from_stream_turns([
            vec![MockStreamEvent::tool_call("call_0", "doctor", json!({}))],
            vec![MockStreamEvent::tool_call(
                "call_1",
                "watcher_disable",
                json!({ "watcher": "w1" }),
            )],
            vec![MockStreamEvent::text("done")],
        ]);
        let agent = rig::agent::AgentBuilder::new(model).preamble(DEFAULT_PREAMBLE);
        let history = [ChatTurn::user("do stuff")];

        let reply = run_agent_request(
            agent,
            &InferenceParams::default(),
            None,
            Some(&exec),
            Some(&tx),
            &history,
            fixture_snapshot(),
            "mock-test",
            DISCARD_DELTAS,
        )
        .await
        .expect("scripted read + mutating calls then a text turn should succeed");

        assert!(
            reply.contains("doctor") && reply.contains("watcher_disable"),
            "reply should annotate both tools that fired: {reply}"
        );
        assert_eq!(
            read_calls.lock().unwrap().as_slice(),
            ["doctor".to_string()],
            "the read tool must have reached the injected executor"
        );

        match rx
            .try_recv()
            .expect("approval intent must be posted for the mutating call")
        {
            ClientMsg::ChatApprovalRequired { intent } => {
                assert_eq!(intent.name, "watcher_disable");
                assert_eq!(intent.arguments["watcher"], "w1");
            }
            other => panic!("expected ChatApprovalRequired, got {other:?}"),
        }
    }

    /// Captures the `backend` field off every tracing event
    /// `finish_agent_request` emits (`info!(backend, "chat request
    /// start"/"chat request complete")`), for tests that need to assert
    /// which backend tag a `complete()` call site actually used. The tag
    /// never rides on the wire — `finish_agent_request`'s doc comment says
    /// it only "tags the lifecycle trace events" — so a captured HTTP
    /// request (`RecordingHttpClient`) can't see a swapped tag; this is the
    /// one seam that can.
    #[derive(Default)]
    struct CapturedBackendTags(Mutex<Vec<String>>);

    impl CapturedBackendTags {
        fn snapshot(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    impl tracing::Subscriber for CapturedBackendTags {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct BackendFieldVisitor<'a>(&'a Mutex<Vec<String>>);
            impl tracing::field::Visit for BackendFieldVisitor<'_> {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "backend" {
                        self.0.lock().unwrap().push(value.to_string());
                    }
                }
                fn record_debug(
                    &mut self,
                    _field: &tracing::field::Field,
                    _value: &dyn std::fmt::Debug,
                ) {
                }
            }
            event.record(&mut BackendFieldVisitor(&self.0));
        }

        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// One tracing event's level, `backend` tag (if any), and message text —
    /// captured by [`CapturedWarnEvents`].
    struct CapturedEvent {
        level: tracing::Level,
        backend: Option<String>,
        message: Option<String>,
    }

    /// Unlike [`CapturedBackendTags`] (which records only the `backend`
    /// field's value and is blind to level/message), this captures each
    /// event's level and message text too, so a test can assert the SPECIFIC
    /// warn-level diagnostic fired — not merely that `complete()` produced
    /// one extra `chatgpt-oauth`-tagged event of any level and any text.
    /// Counting tags alone would stay green if `warn!` were silently changed
    /// to `info!`, or if the message text were altered or removed, since
    /// `CapturedBackendTags` ignores both.
    #[derive(Default)]
    struct CapturedWarnEvents(Mutex<Vec<CapturedEvent>>);

    impl CapturedWarnEvents {
        /// Count of events at exactly WARN level, tagged `chatgpt-oauth`,
        /// whose message is exactly [`CHATGPT_DROPPED_PARAMS_WARNING`].
        fn dropped_params_warning_count(&self) -> usize {
            self.0
                .lock()
                .unwrap()
                .iter()
                .filter(|e| {
                    e.level == tracing::Level::WARN
                        && e.backend.as_deref() == Some("chatgpt-oauth")
                        && e.message.as_deref() == Some(CHATGPT_DROPPED_PARAMS_WARNING)
                })
                .count()
        }
    }

    impl tracing::Subscriber for CapturedWarnEvents {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct EventVisitor {
                backend: Option<String>,
                message: Option<String>,
            }
            impl tracing::field::Visit for EventVisitor {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "backend" {
                        self.backend = Some(value.to_string());
                    }
                }
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    // tracing wraps a `Display` message in an internal type
                    // whose `Debug` impl forwards straight to `Display`, so
                    // `{value:?}` yields the exact message text here (this is
                    // also why `tracing-subscriber`'s own fmt layer shows
                    // plain, unquoted messages despite reading them through
                    // `record_debug`).
                    if field.name() == "message" {
                        self.message = Some(format!("{value:?}"));
                    }
                }
            }
            let mut visitor = EventVisitor {
                backend: None,
                message: None,
            };
            event.record(&mut visitor);
            self.0.lock().unwrap().push(CapturedEvent {
                level: *event.metadata().level(),
                backend: visitor.backend,
                message: visitor.message,
            });
        }

        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// Ensures at least one always-interested [`tracing::Subscriber`] has
    /// been registered as the process-wide global default before any test
    /// installs its own thread-local one via [`tracing::subscriber::set_default`].
    ///
    /// Without this, the very first time one of `finish_agent_request`'s
    /// `info!(backend, ..)` callsites registers in the process, tracing-core
    /// caches that callsite's `Interest` by asking `dispatcher::get_default()`
    /// on whichever thread happens to trigger the registration — and with no
    /// global default and no thread-local override yet in scope on that
    /// thread, the answer is "never interested". A thread-local `set_default`
    /// elsewhere *does* rebuild interest for every already-registered
    /// callsite against every registered dispatcher, so this can self-heal —
    /// but only if nothing re-poisons the callsite afterward. Under threaded
    /// `cargo test`, a concurrent subscriber-less thread can still be the one
    /// that wins the race to trigger that first registration *after* the
    /// capturing test's own rebuild, caching "never interested" again with no
    /// further rebuild to follow. A permanent global default with
    /// `enabled() -> true` makes that condition — "no one is interested
    /// yet" — impossible from process start, regardless of which thread
    /// races which test. Its own capture buffer is never read; only the
    /// thread-local override installed below is.
    fn warm_tracing_interest_cache() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let _ = tracing::subscriber::set_global_default(CapturedBackendTags::default());
        });
    }

    /// Drives `client.complete(history, ..)` under a [`CapturedBackendTags`]
    /// subscriber and returns the reply plus every "backend" tag the
    /// lifecycle trace events recorded — the shared tail of
    /// `rig_agent_client_complete_forwards_params_to_the_wire`,
    /// `anthropic_agent_client_complete_forwards_params_to_the_wire`, and
    /// `chatgpt_agent_client_complete_forwards_model_and_instructions_to_the_wire`,
    /// which otherwise differ only in which concrete client type they drive.
    async fn complete_capturing_backend_tags(
        client: &impl AgentClient,
        history: &[ChatTurn],
    ) -> (String, Vec<String>, Vec<String>) {
        warm_tracing_interest_cache();
        let backend_tags = Arc::new(CapturedBackendTags::default());
        let tracing_guard = tracing::subscriber::set_default(backend_tags.clone());
        let (seen, sink) = recording_sink();
        let reply = client
            .complete(history, fixture_snapshot(), &sink)
            .await
            .expect("scripted single-turn reply should succeed");
        drop(tracing_guard);
        (reply, recorded(&seen), backend_tags.snapshot())
    }

    /// A [`DeltaSink`] that remembers every piece it is handed, in order,
    /// plus a handle to read them back.
    ///
    /// Order and PIECES are the point: a single recorded entry holding the
    /// whole answer means it was assembled before the UI ever saw any of it,
    /// which is exactly the behaviour streaming replaces.
    fn recording_sink() -> (Arc<Mutex<Vec<String>>>, impl Fn(&str) + Send + Sync) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let writer = Arc::clone(&seen);
        let sink = move |text: &str| match writer.lock() {
            Ok(mut guard) => guard.push(text.to_string()),
            Err(poisoned) => poisoned.into_inner().push(text.to_string()),
        };
        (seen, sink)
    }

    /// The pieces a [`recording_sink`] has been handed so far.
    fn recorded(seen: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
        match seen.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Projects the success type out of a `Result`, so [`WireBytes`] below
    /// can name it.
    trait ResultOk {
        type Ok;
    }

    impl<T, E> ResultOk for Result<T, E> {
        type Ok = T;
    }

    /// `bytes::Bytes`, named without adding a dependency on the `bytes` crate.
    ///
    /// [`rig::http_client::HttpClientExt`]'s signatures are written in terms
    /// of that type, so anything implementing the trait has to name it, and
    /// rig re-exports neither the crate nor the type. Recovering it from the
    /// item type of rig's own SSE byte stream leaves the dependency list
    /// exactly as it was.
    type WireBytes =
        <<rig::http_client::sse::BoxedStream as futures::Stream>::Item as ResultOk>::Ok;

    /// An HTTP double that BOTH records the request and answers it with
    /// scripted server-sent events.
    ///
    /// `complete()` issues a streaming request for every backend, and none of
    /// rig 0.38.1's own doubles covers both halves: `RecordingHttpClient`
    /// records the request but answers `send_streaming` with a 501, while
    /// `MockStreamingClient` / `SequencedStreamingHttpClient` stream but
    /// record nothing. The tests below assert on the request body AND need a
    /// reply, so they need both at once.
    ///
    /// The scripted events are returned on EVERY call, which is what lets a
    /// tool-call script repeat until the agent loop hits its turn limit.
    #[derive(Clone, Debug, Default)]
    struct RecordingSseHttpClient {
        requests: Arc<Mutex<Vec<WireBytes>>>,
        sse: Arc<Vec<u8>>,
    }

    impl RecordingSseHttpClient {
        fn new(sse: impl Into<Vec<u8>>) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                sse: Arc::new(sse.into()),
            }
        }

        /// The bodies that reached the wire, in order.
        fn request_bodies(&self) -> Vec<WireBytes> {
            match self.requests.lock() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        }

        /// The single request this double was expected to see, as JSON.
        fn only_request_body(&self) -> serde_json::Value {
            let bodies = self.request_bodies();
            assert_eq!(bodies.len(), 1, "exactly one request should have been sent");
            serde_json::from_slice(&bodies[0]).expect("request body is JSON")
        }
    }

    impl rig::http_client::HttpClientExt for RecordingSseHttpClient {
        fn send<T, U>(
            &self,
            _req: rig::http_client::Request<T>,
        ) -> impl std::future::Future<
            Output = rig::http_client::Result<
                rig::http_client::Response<rig::http_client::LazyBody<U>>,
            >,
        > + WasmCompatSend
        + 'static
        where
            T: Into<WireBytes> + WasmCompatSend,
            U: From<WireBytes> + WasmCompatSend + 'static,
        {
            // Every backend's completion path streams now; a unary call here
            // is a regression to fail on, not something to serve.
            std::future::ready(Err(rig::http_client::Error::InvalidStatusCode(
                http::StatusCode::NOT_IMPLEMENTED,
            )))
        }

        fn send_multipart<U>(
            &self,
            _req: rig::http_client::Request<rig::http_client::MultipartForm>,
        ) -> impl std::future::Future<
            Output = rig::http_client::Result<
                rig::http_client::Response<rig::http_client::LazyBody<U>>,
            >,
        > + WasmCompatSend
        + 'static
        where
            U: From<WireBytes> + WasmCompatSend + 'static,
        {
            std::future::ready(Err(rig::http_client::Error::InvalidStatusCode(
                http::StatusCode::NOT_IMPLEMENTED,
            )))
        }

        fn send_streaming<T>(
            &self,
            req: rig::http_client::Request<T>,
        ) -> impl std::future::Future<
            Output = rig::http_client::Result<rig::http_client::StreamingResponse>,
        > + WasmCompatSend
        where
            T: Into<WireBytes> + WasmCompatSend,
        {
            let (_parts, body) = req.into_parts();
            let body: WireBytes = body.into();
            match self.requests.lock() {
                Ok(mut guard) => guard.push(body),
                Err(poisoned) => poisoned.into_inner().push(body),
            }
            let sse = self.sse.clone();
            async move {
                let chunk = WireBytes::from(sse.as_ref().clone());
                let bytes =
                    futures::stream::iter(vec![Ok::<WireBytes, rig::http_client::Error>(chunk)]);
                let boxed: rig::http_client::sse::BoxedStream = Box::pin(bytes);
                rig::http_client::Response::builder()
                    .status(http::StatusCode::OK)
                    .header(http::header::CONTENT_TYPE, "text/event-stream")
                    .body(boxed)
                    .map_err(rig::http_client::Error::Protocol)
            }
        }
    }

    /// Wrap `frames` as one `data:` event each. `done` appends the
    /// `[DONE]` sentinel OpenAI-shaped streams end with and Anthropic's does
    /// not.
    fn sse_body(frames: &[String], done: bool) -> Vec<u8> {
        let mut body = String::new();
        for frame in frames {
            body.push_str("data: ");
            body.push_str(frame);
            body.push_str("\n\n");
        }
        if done {
            body.push_str("data: [DONE]\n\n");
        }
        body.into_bytes()
    }

    /// An OpenAI chat-completions stream that answers with `parts`, one SSE
    /// frame each, then stops — the shape a served model actually sends, so
    /// a test can tell "arrived in pieces" from "arrived in one lump".
    fn openai_text_sse(parts: &[&str]) -> Vec<u8> {
        let mut frames: Vec<String> = parts
            .iter()
            .map(|part| {
                json!({
                    "choices": [{ "delta": { "content": part, "tool_calls": [] } }],
                    "usage": null,
                })
                .to_string()
            })
            .collect();
        frames.push(
            json!({
                "choices": [{ "delta": { "tool_calls": [] }, "finish_reason": "stop" }],
                "usage": null,
            })
            .to_string(),
        );
        sse_body(&frames, true)
    }

    /// An OpenAI chat-completions stream that calls every `(id, name,
    /// arguments)` in `calls` and then stops for the results.
    fn openai_tool_call_sse(calls: &[(&str, &str, &str)]) -> Vec<u8> {
        let mut frames: Vec<String> = calls
            .iter()
            .enumerate()
            .map(|(index, (id, name, arguments))| {
                json!({
                    "choices": [{
                        "delta": { "tool_calls": [{
                            "index": index,
                            "id": id,
                            "function": { "name": name, "arguments": arguments },
                        }] },
                        "finish_reason": null,
                    }],
                    "usage": null,
                })
                .to_string()
            })
            .collect();
        frames.push(
            json!({
                "choices": [{ "delta": { "tool_calls": [] }, "finish_reason": "tool_calls" }],
                "usage": null,
            })
            .to_string(),
        );
        sse_body(&frames, true)
    }

    /// The `message_start` frame every Anthropic stream opens with.
    fn anthropic_message_start() -> String {
        json!({
            "type": "message_start",
            "message": {
                "id": "msg-test",
                "role": "assistant",
                "content": [],
                "model": "test-model",
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": 1, "output_tokens": 0 },
            },
        })
        .to_string()
    }

    /// The `message_delta` + `message_stop` frames every Anthropic stream
    /// closes with.
    fn anthropic_message_end(stop_reason: &str) -> Vec<String> {
        vec![
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": null },
                "usage": { "output_tokens": 2 },
            })
            .to_string(),
            json!({ "type": "message_stop" }).to_string(),
        ]
    }

    /// An Anthropic message stream that answers with `parts`, one
    /// `text_delta` each.
    fn anthropic_text_sse(parts: &[&str]) -> Vec<u8> {
        let mut frames = vec![
            anthropic_message_start(),
            json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" },
            })
            .to_string(),
        ];
        for part in parts {
            frames.push(
                json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": part },
                })
                .to_string(),
            );
        }
        frames.push(json!({ "type": "content_block_stop", "index": 0 }).to_string());
        frames.extend(anthropic_message_end("end_turn"));
        sse_body(&frames, false)
    }

    /// An Anthropic message stream that calls every `(id, name, arguments)`
    /// in `calls`, each as its own `tool_use` content block.
    fn anthropic_tool_call_sse(calls: &[(&str, &str, &str)]) -> Vec<u8> {
        let mut frames = vec![anthropic_message_start()];
        for (index, (id, name, arguments)) in calls.iter().enumerate() {
            frames.push(
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": { "type": "tool_use", "id": id, "name": name, "input": {} },
                })
                .to_string(),
            );
            frames.push(
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": arguments },
                })
                .to_string(),
            );
            frames.push(json!({ "type": "content_block_stop", "index": index }).to_string());
        }
        frames.extend(anthropic_message_end("tool_use"));
        sse_body(&frames, false)
    }

    /// A preamble distinct from [`DEFAULT_PREAMBLE`], so the
    /// forwards-params-to-the-wire tests below can tell "the client's own
    /// `preamble` field landed on the wire" apart from "the production
    /// default happened to land on the wire" — the two are indistinguishable
    /// if the test builds its client with `DEFAULT_PREAMBLE` itself.
    const TEST_PREAMBLE: &str = "test-only preamble, distinct from the production default";

    /// Build a `RigAgentClient` whose HTTP client is a
    /// [`RecordingSseHttpClient`] scripted with one successful OpenAI chat
    /// completion, returning both so the caller can drive a real `complete()`
    /// and then read the request that reached the wire.
    ///
    /// `RigAgentClient<H>`'s `H` (HTTP client) type parameter — defaulted to
    /// the live `reqwest::Client` for production — exists for exactly this.
    ///
    /// The answer is scripted in two pieces so the test seam is the same
    /// shape as a served model's: a stream, not a single blob.
    fn rig_client_over_recorded_response(
        model: &str,
        params: InferenceParams,
    ) -> (
        RigAgentClient<RecordingSseHttpClient>,
        RecordingSseHttpClient,
    ) {
        let http_client = RecordingSseHttpClient::new(openai_text_sse(&["GPU 0 ", "is healthy."]));
        let rig_client = rig::providers::openai::CompletionsClient::builder()
            .api_key("sk-test")
            .base_url("http://rocm-dash-tui-test.invalid")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let client = RigAgentClient {
            client: rig_client,
            model: model.to_string(),
            model_is_placeholder: false,
            preamble: TEST_PREAMBLE.to_string(),
            params,
            executor: None,
            approval_tx: None,
        };
        (client, http_client)
    }

    /// Asserts the `model`/`temperature`/`max_tokens` fields a captured wire
    /// request carries, shared by the two forwards-params-to-the-wire tests
    /// below. Each caller separately asserts where its provider places the
    /// preamble, since that location differs by wire format.
    fn assert_forwarded_params(
        body: &serde_json::Value,
        model: &str,
        temperature: f32,
        max_tokens: u64,
    ) {
        assert_eq!(
            body["model"].as_str(),
            Some(model),
            "complete() must forward &self.model, not a hardcoded one: {body}"
        );
        assert_eq!(
            body["temperature"].as_f64(),
            Some(f64::from(temperature)),
            "complete() must forward &self.params, not a default: {body}"
        );
        assert_eq!(body["max_tokens"].as_u64(), Some(max_tokens));
    }

    /// Pins `RigAgentClient::complete`'s own call site: that it forwards
    /// `&self.params` (not a default) and the `"rig-openai"` backend tag
    /// into `run_agent_request`. The test above drives `run_agent_request`
    /// directly with a `MockCompletionModel`, which proves the shared helper
    /// forwards correctly but says nothing about whether `complete()`
    /// actually passes it `&self.params` rather than, say,
    /// `&InferenceParams::default()`, or the right tag — a swap at that one
    /// call site stays green under every other test in this file; only a
    /// real `complete()` round-trip catches it — over
    /// [`rig_client_over_recorded_response`]'s scripted HTTP double rather
    /// than a live endpoint.
    #[tokio::test]
    async fn rig_agent_client_complete_forwards_params_to_the_wire() {
        let (client, http_client) = rig_client_over_recorded_response(
            "test-model",
            InferenceParams {
                temperature: Some(0.4),
                top_p: None,
                max_tokens: Some(256),
            },
        );

        let history = [ChatTurn::user("check gpu 0")];
        let (reply, deltas, tags) = complete_capturing_backend_tags(&client, &history).await;
        assert_eq!(reply, "GPU 0 is healthy.");
        assert_eq!(
            deltas,
            ["GPU 0 ", "is healthy."],
            "complete() must forward the caller's delta sink, not drop it: the \
             answer has to reach the UI in the pieces the model sent"
        );

        let body = http_client.only_request_body();
        assert_forwarded_params(&body, "test-model", 0.4, 256);
        assert_eq!(
            body["messages"][0]["role"].as_str(),
            Some("system"),
            "preamble must land as the first message, as a system message: {body}"
        );
        assert!(
            body["messages"][0].to_string().contains(TEST_PREAMBLE),
            "complete() must forward &self.preamble, not a default: {body}"
        );

        assert!(
            !tags.is_empty() && tags.iter().all(|t| t == "rig-openai"),
            "complete() must tag its lifecycle trace events \"rig-openai\", got {tags:?}"
        );
    }

    /// Drive one `RigAgentClient::complete` round-trip over a scripted
    /// OpenAI-compatible response and hand back the JSON body that reached
    /// the wire. The chat-template tests below care only about the body, so
    /// they skip the reply/backend-tag assertions
    /// `rig_agent_client_complete_forwards_params_to_the_wire` makes over the
    /// same seam.
    async fn rig_wire_request_body(model: &str, params: InferenceParams) -> serde_json::Value {
        let (client, http_client) = rig_client_over_recorded_response(model, params);
        let history = [ChatTurn::user("check gpu 0")];
        complete_capturing_backend_tags(&client, &history).await;

        http_client.only_request_body()
    }

    /// A model whose chat template reasons without a budget must be told to
    /// stop: the request body carries
    /// `chat_template_kwargs.enable_thinking = false`, so the answer the
    /// operator asked for is generated instead of an unbounded reasoning
    /// trace that can consume the whole request deadline.
    ///
    /// The `top_p` half of this is not incidental. rig-core 0.38.1's
    /// `AgentBuilder::additional_params` **replaces** rather than merges, so
    /// adding the chat-template object as a second call would silently drop
    /// `top_p` — a configured sampling knob vanishing off the wire, with
    /// nothing else in this file to notice. Both must arrive together.
    #[tokio::test]
    async fn rig_agent_client_disables_unbounded_thinking_without_dropping_top_p() {
        let body = rig_wire_request_body(
            "unsloth/Qwen3-1.7B-GGUF:Q4_K_M",
            InferenceParams {
                temperature: Some(0.4),
                top_p: Some(0.2),
                max_tokens: Some(256),
            },
        )
        .await;

        assert_eq!(
            body["chat_template_kwargs"]["enable_thinking"].as_bool(),
            Some(false),
            "a hybrid-thinking model must be sent enable_thinking=false: {body}"
        );
        assert_eq!(
            body["top_p"].as_f64(),
            Some(f64::from(0.2_f32)),
            "top_p must survive alongside chat_template_kwargs, not be replaced by it: {body}"
        );
    }

    /// The other half of the contract: every other model keeps the serving
    /// endpoint's own chat-template defaults. The key is absent from the body
    /// entirely — not sent as `true` — so a hosted backend that rejects an
    /// unrecognised field is never handed one.
    #[tokio::test]
    async fn rig_agent_client_sends_no_chat_template_kwargs_for_other_models() {
        let body = rig_wire_request_body(
            "test-model",
            InferenceParams {
                temperature: Some(0.4),
                top_p: Some(0.2),
                max_tokens: Some(256),
            },
        )
        .await;

        assert!(
            body.get("chat_template_kwargs").is_none(),
            "a model with no hybrid thinking mode must get no chat_template_kwargs: {body}"
        );
        assert_eq!(
            body["top_p"].as_f64(),
            Some(f64::from(0.2_f32)),
            "top_p must still reach the wire on its own: {body}"
        );
    }

    /// As `rig_agent_client_complete_forwards_params_to_the_wire`, for
    /// `AnthropicAgentClient::complete`'s call site.
    #[tokio::test]
    async fn anthropic_agent_client_complete_forwards_params_to_the_wire() {
        let http_client =
            RecordingSseHttpClient::new(anthropic_text_sse(&["GPU 0 ", "is healthy."]));
        let anthropic_client = rig::providers::anthropic::Client::builder()
            .api_key("sk-ant-test")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let client = AnthropicAgentClient {
            client: anthropic_client,
            model: "test-model".to_string(),
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams {
                temperature: Some(0.4),
                top_p: None,
                max_tokens: Some(256),
            },
            executor: None,
            approval_tx: None,
        };

        let history = [ChatTurn::user("check gpu 0")];
        let (reply, deltas, tags) = complete_capturing_backend_tags(&client, &history).await;
        assert_eq!(reply, "GPU 0 is healthy.");
        assert_eq!(
            deltas,
            ["GPU 0 ", "is healthy."],
            "complete() must forward the caller's delta sink, not drop it: the \
             answer has to reach the UI in the pieces the model sent"
        );

        let body = http_client.only_request_body();
        assert_forwarded_params(&body, "test-model", 0.4, 256);
        assert!(
            body["system"].to_string().contains(TEST_PREAMBLE),
            "complete() must forward &self.preamble, not a default: {body}"
        );

        assert!(
            !tags.is_empty() && tags.iter().all(|t| t == "anthropic"),
            "complete() must tag its lifecycle trace events \"anthropic\", got {tags:?}"
        );
    }

    /// Pins `RigAgentClient::complete`'s forwarding of `self.executor` /
    /// `self.approval_tx` into `run_agent_request` — distinct from
    /// `run_agent_request_forwards_executor_and_approval_channel`, which
    /// proves the shared helper forwards correctly but drives it directly
    /// with a `MockCompletionModel`, so it says nothing about whether
    /// `complete()` actually passes its own `self.executor`/`self.approval_tx`
    /// into that call rather than, say, `None, None` — a swap at this call
    /// site stays green under every other test in this file, including the
    /// two `*_forwards_params_to_the_wire` tests above, which build their
    /// client with `executor: None, approval_tx: None`. Scripts one response
    /// with both a read-tool call (`doctor`) and a mutating-tool call
    /// (`watcher_disable`); the scripted stream repeats on every turn, so the
    /// agent loop keeps re-issuing both calls until it exhausts
    /// `MAX_TOOL_TURNS` and returns a turn-limit error — the test only needs
    /// each tool to have fired at least once before that happens.
    #[tokio::test]
    async fn rig_agent_client_complete_forwards_executor_and_approval_channel() {
        let http_client = RecordingSseHttpClient::new(openai_tool_call_sse(&[
            ("call_0", "doctor", "{}"),
            ("call_1", "watcher_disable", r#"{"watcher":"w1"}"#),
        ]));
        let rig_client = rig::providers::openai::CompletionsClient::builder()
            .api_key("sk-test")
            .base_url("http://rocm-dash-tui-test.invalid")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let read_calls = Arc::new(Mutex::new(Vec::new()));
        let exec: SharedRocmToolExecutor = Arc::new(RecordingExec {
            read_calls: read_calls.clone(),
        });
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ClientMsg>();

        let client = RigAgentClient {
            client: rig_client,
            model: "test-model".to_string(),
            model_is_placeholder: false,
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams::default(),
            executor: Some(exec),
            approval_tx: Some(tx),
        };

        let history = [ChatTurn::user("do stuff")];
        let err = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect_err("a tool-call-only script must exhaust the turn limit");
        assert!(
            matches!(err, AgentError::Request(_)),
            "expected run_agent_request's turn limit to be hit, got {err:?}"
        );

        assert!(
            read_calls.lock().unwrap().iter().any(|n| n == "doctor"),
            "complete() must forward &self.executor (not None): the read tool \
             never reached the recording executor"
        );
        match rx
            .try_recv()
            .expect("approval intent must be posted for the mutating call")
        {
            ClientMsg::ChatApprovalRequired { intent } => {
                assert_eq!(intent.name, "watcher_disable");
            }
            other => panic!("expected ChatApprovalRequired, got {other:?}"),
        }
    }

    /// As `rig_agent_client_complete_forwards_executor_and_approval_channel`,
    /// for `AnthropicAgentClient::complete`'s call site.
    #[tokio::test]
    async fn anthropic_agent_client_complete_forwards_executor_and_approval_channel() {
        let http_client = RecordingSseHttpClient::new(anthropic_tool_call_sse(&[
            ("call_0", "doctor", "{}"),
            ("call_1", "watcher_disable", r#"{"watcher":"w1"}"#),
        ]));
        let anthropic_client = rig::providers::anthropic::Client::builder()
            .api_key("sk-ant-test")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let read_calls = Arc::new(Mutex::new(Vec::new()));
        let exec: SharedRocmToolExecutor = Arc::new(RecordingExec {
            read_calls: read_calls.clone(),
        });
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ClientMsg>();

        let client = AnthropicAgentClient {
            client: anthropic_client,
            model: "test-model".to_string(),
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams::default(),
            executor: Some(exec),
            approval_tx: Some(tx),
        };

        let history = [ChatTurn::user("do stuff")];
        let err = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect_err("a tool-call-only script must exhaust the turn limit");
        assert!(
            matches!(err, AgentError::Request(_)),
            "expected run_agent_request's turn limit to be hit, got {err:?}"
        );

        assert!(
            read_calls.lock().unwrap().iter().any(|n| n == "doctor"),
            "complete() must forward &self.executor (not None): the read tool \
             never reached the recording executor"
        );
        match rx
            .try_recv()
            .expect("approval intent must be posted for the mutating call")
        {
            ClientMsg::ChatApprovalRequired { intent } => {
                assert_eq!(intent.name, "watcher_disable");
            }
            other => panic!("expected ChatApprovalRequired, got {other:?}"),
        }
    }

    /// Builds the SSE bytes `rig-core`'s ChatGPT provider expects: the
    /// `events` the stream emitted while the answer was being written,
    /// followed by the single `response.completed` event wrapping a full
    /// `responses_api::CompletionResponse`. Every field that struct requires
    /// is given an explicit (usually null/empty) value rather than omitted,
    /// since `#[serde(flatten)]` on `additional_parameters` does not reliably
    /// tolerate missing keys the way a non-flattened `Option` field does.
    /// `output` is the finished content; `events` is how it got there.
    fn chatgpt_sse(events: Vec<String>, output: serde_json::Value) -> Vec<u8> {
        let response = json!({
            "id": "resp-test",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "error": null,
            "incomplete_details": null,
            "instructions": null,
            "max_output_tokens": null,
            "model": "test-model",
            "usage": null,
            "output": output,
            "tools": [],
            "background": null,
            "text": null,
            "include": null,
            "top_p": null,
            "truncation": null,
            "user": null,
            "metadata": {},
            "parallel_tool_calls": null,
            "previous_response_id": null,
            "reasoning": null,
            "service_tier": null,
            "store": null,
        });
        let event = json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": response,
        });
        let mut frames = events;
        frames.push(
            serde_json::to_string(&event).expect("serialize chatgpt response.completed event"),
        );
        sse_body(&frames, true)
    }

    /// A ChatGPT Responses stream that answers with `parts`, one
    /// `response.output_text.delta` each, then completes.
    fn chatgpt_text_sse(parts: &[&str]) -> Vec<u8> {
        let events = parts
            .iter()
            .enumerate()
            .map(|(seq, part)| {
                json!({
                    "type": "response.output_text.delta",
                    "item_id": "msg-test",
                    "output_index": 0,
                    "content_index": 0,
                    "sequence_number": seq,
                    "delta": part,
                })
                .to_string()
            })
            .collect();
        chatgpt_sse(
            events,
            json!([{
                "type": "message",
                "id": "msg-test",
                "role": "assistant",
                "status": "completed",
                "content": [{ "type": "output_text", "text": parts.concat() }],
            }]),
        )
    }

    /// A ChatGPT Responses stream that calls every `(id, call_id, name,
    /// arguments)` in `calls` and then completes.
    fn chatgpt_tool_call_sse(calls: &[(&str, &str, &str, &str)]) -> Vec<u8> {
        let items: Vec<serde_json::Value> = calls
            .iter()
            .map(|(id, call_id, name, arguments)| {
                json!({
                    "type": "function_call",
                    "id": id,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                    "status": "completed",
                })
            })
            .collect();
        let events = items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                json!({
                    "type": "response.output_item.done",
                    "output_index": index,
                    "sequence_number": index,
                    "item": item,
                })
                .to_string()
            })
            .collect();
        chatgpt_sse(events, serde_json::Value::Array(items))
    }

    /// As `rig_agent_client_complete_forwards_params_to_the_wire` /
    /// `anthropic_agent_client_complete_forwards_params_to_the_wire`, for
    /// `ChatGptAgentClient::complete`'s call site. Uses rig-core 0.38.1's
    /// `ChatGPTAuth::AccessToken` variant, which skips device-code entirely
    /// (`auth_context()` returns immediately, no I/O), and `chatgpt::Client<H>`'s
    /// existing generic HTTP client — the completion path is a single unary
    /// `self.client.send(req)` whose body happens to be parsed as SSE text,
    /// not a `send_streaming` call, so `RecordingHttpClient` (a unary double)
    /// can serve it directly.
    ///
    /// Deliberately NOT asserted: `temperature`/`top_p`/`max_tokens`. Unlike
    /// Rig/Anthropic, rig-core's ChatGPT provider's own `create_request`
    /// unconditionally zeroes `temperature`, `max_output_tokens`, and
    /// `additional_parameters.top_p` before the request ever reaches the
    /// wire — regardless of what `self.params` holds. So a
    /// `&self.params` → `&InferenceParams::default()` swap at this call site
    /// is architecturally unobservable through the request body; the
    /// assertion below pins that absence instead, so a future rig-core
    /// upgrade that stops zeroing them doesn't silently leave params
    /// unpinned again — if it ever fires, replace it with a real
    /// params-forwarding assertion. (The dropped flags themselves are a
    /// pre-existing ChatGPT backend limitation, not something this test
    /// should paper over; tracked as <https://github.com/ROCm/rocm-cli/issues/664>.)
    ///
    /// Also NOT covered: this test builds `ChatGptAgentClient` from a struct
    /// literal with `AccessToken` auth, so `self.client.authorize()` returns
    /// immediately without ever reaching its `Err` arm. A broken mapping from
    /// a failed `authorize()` to `AgentError::Auth` would stay green here.
    #[tokio::test]
    async fn chatgpt_agent_client_complete_forwards_model_and_instructions_to_the_wire() {
        let response_body = chatgpt_text_sse(&["GPU 0 ", "is healthy."]);
        let http_client = RecordingSseHttpClient::new(response_body);
        let chatgpt_client = rig::providers::chatgpt::Client::builder()
            .api_key("test-access-token")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let client = ChatGptAgentClient {
            client: chatgpt_client,
            model: "test-model".to_string(),
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams {
                temperature: Some(0.4),
                top_p: None,
                max_tokens: Some(256),
            },
            executor: None,
            approval_tx: None,
        };

        let history = [ChatTurn::user("check gpu 0")];
        let (reply, deltas, tags) = complete_capturing_backend_tags(&client, &history).await;
        assert_eq!(reply, "GPU 0 is healthy.");
        assert_eq!(
            deltas,
            ["GPU 0 ", "is healthy."],
            "complete() must forward the caller's delta sink, not drop it: the \
             answer has to reach the UI in the pieces the model sent"
        );

        let body = http_client.only_request_body();
        assert_eq!(
            body["model"].as_str(),
            Some("test-model"),
            "complete() must forward &self.model, not a hardcoded one: {body}"
        );
        assert!(
            body["instructions"]
                .as_str()
                .is_some_and(|s| s.contains(TEST_PREAMBLE)),
            "complete() must forward &self.preamble, not a default: {body}"
        );
        let obj = body.as_object().expect("request body is a JSON object");
        assert!(
            !obj.contains_key("temperature") && !obj.contains_key("max_output_tokens"),
            "rig-core's ChatGPT provider is expected to zero temperature/\
             max_output_tokens before the wire (see doc comment above); if \
             this now fails, rig-core stopped doing that and params forwarding \
             needs a real assertion here: {body}"
        );

        assert!(
            !tags.is_empty() && tags.iter().all(|t| t == "chatgpt-oauth"),
            "complete() must tag its lifecycle trace events \"chatgpt-oauth\", got {tags:?}"
        );
    }

    /// Builds a `ChatGptAgentClient` wired to a `RecordingHttpClient` that
    /// replies with a single scripted turn, for the
    /// `chatgpt_agent_client_complete_warns_when_dropped_params_are_set` test
    /// below. Shared so both the non-default and the default-params run
    /// drive the exact same request/response shape; only `params` differs.
    /// Returns the `RecordingHttpClient` too, so the caller can inspect the
    /// actual wire request and check that the warned-about fields are
    /// omitted, not just that the diagnostic fired.
    fn chatgpt_client_for_dropped_params_warning_test(
        params: InferenceParams,
    ) -> (
        ChatGptAgentClient<RecordingSseHttpClient>,
        RecordingSseHttpClient,
    ) {
        let response_body = chatgpt_text_sse(&["GPU 0 ", "is healthy."]);
        let http_client = RecordingSseHttpClient::new(response_body);
        let chatgpt_client = rig::providers::chatgpt::Client::builder()
            .api_key("test-access-token")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        (
            ChatGptAgentClient {
                client: chatgpt_client,
                model: "test-model".to_string(),
                preamble: TEST_PREAMBLE.to_string(),
                params,
                executor: None,
                approval_tx: None,
            },
            http_client,
        )
    }

    /// Regression test for <https://github.com/ROCm/rocm-cli/issues/664>:
    /// rig-core's ChatGPT provider silently zeroes `temperature`,
    /// `max_output_tokens`, and `top_p` before the wire (pinned by
    /// `chatgpt_agent_client_complete_forwards_model_and_instructions_to_the_wire`
    /// above), so `ChatGptAgentClient::complete` must instead warn the
    /// operator that these flags are ignored for this backend.
    ///
    /// Uses [`CapturedWarnEvents`], not [`CapturedBackendTags`]: a bare
    /// "chatgpt-oauth tag count went up by one" assertion stays green even if
    /// `warn!` were silently changed to `info!`, or the message text altered
    /// or removed — `CapturedBackendTags` ignores both level and message.
    /// [`CapturedWarnEvents::dropped_params_warning_count`] instead requires
    /// an EXACT match: WARN level, the `chatgpt-oauth` tag, AND the literal
    /// [`CHATGPT_DROPPED_PARAMS_WARNING`] text — so the test proves the
    /// SPECIFIC diagnostic fired, not merely that some extra event did.
    ///
    /// Each of `temperature`, `top_p`, and `max_tokens` is set ALONE in its
    /// own run (never paired with another) so a single dropped `.is_some()`
    /// disjunct in the production `if` — including the exact "forgot the
    /// `top_p` check" shape this issue is about — fails exactly one of these
    /// three cases instead of staying green under all of them. `top_p` can't
    /// be paired with `temperature` here regardless: ChatGPT Responses
    /// rejects that combination before the warn check ever runs (see
    /// `validate_chatgpt_inference_params`), which is also why the pre-existing
    /// `..._forwards_model_and_instructions_to_the_wire` test above never sets
    /// `top_p`.
    ///
    /// Each isolated case also inspects the actual wire request and asserts
    /// `temperature`/`max_output_tokens`/`top_p` are all absent from it — the
    /// warning's own claim, checked alongside the diagnostic rather than
    /// assumed.
    #[tokio::test]
    async fn chatgpt_agent_client_complete_warns_when_dropped_params_are_set() {
        warm_tracing_interest_cache();
        let history = [ChatTurn::user("check gpu 0")];

        let (default_client, default_http) =
            chatgpt_client_for_dropped_params_warning_test(InferenceParams::default());
        let default_warn_events = Arc::new(CapturedWarnEvents::default());
        let tracing_guard = tracing::subscriber::set_default(default_warn_events.clone());
        let reply = default_client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("scripted single-turn reply should succeed");
        drop(tracing_guard);
        assert_eq!(reply, "GPU 0 is healthy.");
        assert_eq!(
            default_warn_events.dropped_params_warning_count(),
            0,
            "InferenceParams::default() must not emit the dropped-params warning"
        );
        let default_body = default_http.only_request_body();
        let default_obj = default_body
            .as_object()
            .expect("request body is a JSON object");
        for key in ["temperature", "max_output_tokens", "top_p"] {
            assert!(
                !default_obj.contains_key(key),
                "default params: {key} should not be on the wire either way: {default_body}"
            );
        }

        let isolated_cases = [
            (
                "temperature alone",
                InferenceParams {
                    temperature: Some(0.4),
                    top_p: None,
                    max_tokens: None,
                },
            ),
            (
                "top_p alone",
                InferenceParams {
                    temperature: None,
                    top_p: Some(0.9),
                    max_tokens: None,
                },
            ),
            (
                "max_tokens alone",
                InferenceParams {
                    temperature: None,
                    top_p: None,
                    max_tokens: Some(256),
                },
            ),
        ];

        for (label, params) in isolated_cases {
            let (client, http) = chatgpt_client_for_dropped_params_warning_test(params);
            let warn_events = Arc::new(CapturedWarnEvents::default());
            let tracing_guard = tracing::subscriber::set_default(warn_events.clone());
            let reply = client
                .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
                .await
                .expect("scripted single-turn reply should succeed");
            drop(tracing_guard);
            assert_eq!(reply, "GPU 0 is healthy.", "case: {label}");
            assert_eq!(
                warn_events.dropped_params_warning_count(),
                1,
                "case {label}: setting it alone must emit the dropped-params \
                 warning exactly once"
            );

            let body = http.only_request_body();
            let obj = body.as_object().expect("request body is a JSON object");
            for key in ["temperature", "max_output_tokens", "top_p"] {
                assert!(
                    !obj.contains_key(key),
                    "case {label}: {key} must be absent from the wire request \
                     (rig-core zeroes it before sending) even though the \
                     warning fired for the dropped param: {body}"
                );
            }
        }
    }

    /// As `rig_agent_client_complete_forwards_executor_and_approval_channel`,
    /// for `ChatGptAgentClient::complete`'s call site.
    #[tokio::test]
    async fn chatgpt_agent_client_complete_forwards_executor_and_approval_channel() {
        let response_body = chatgpt_tool_call_sse(&[
            ("fc-0", "call_0", "doctor", "{}"),
            ("fc-1", "call_1", "watcher_disable", r#"{"watcher":"w1"}"#),
        ]);
        let http_client = RecordingSseHttpClient::new(response_body);
        let chatgpt_client = rig::providers::chatgpt::Client::builder()
            .api_key("test-access-token")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let read_calls = Arc::new(Mutex::new(Vec::new()));
        let exec: SharedRocmToolExecutor = Arc::new(RecordingExec {
            read_calls: read_calls.clone(),
        });
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ClientMsg>();

        let client = ChatGptAgentClient {
            client: chatgpt_client,
            model: "test-model".to_string(),
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams::default(),
            executor: Some(exec),
            approval_tx: Some(tx),
        };

        let history = [ChatTurn::user("do stuff")];
        let err = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect_err("a tool-call-only script must exhaust the turn limit");
        assert!(
            matches!(err, AgentError::Request(_)),
            "expected run_agent_request's turn limit to be hit, got {err:?}"
        );

        assert!(
            read_calls.lock().unwrap().iter().any(|n| n == "doctor"),
            "complete() must forward &self.executor (not None): the read tool \
             never reached the recording executor"
        );
        match rx
            .try_recv()
            .expect("approval intent must be posted for the mutating call")
        {
            ClientMsg::ChatApprovalRequired { intent } => {
                assert_eq!(intent.name, "watcher_disable");
            }
            other => panic!("expected ChatApprovalRequired, got {other:?}"),
        }
    }

    /// Pins that `ChatGptAgentClient::complete`'s own call site forwards
    /// `&self.params` into `validate_chatgpt_inference_params` and rejects
    /// before any wire request — `chatgpt_rejects_temperature_and_top_p_together`
    /// only drives the bare helper function and proves nothing about whether
    /// `complete()` actually calls it.
    #[tokio::test]
    async fn chatgpt_agent_client_complete_rejects_temperature_and_top_p_before_any_wire_request() {
        let http_client = RecordingSseHttpClient::new(Vec::new());
        let chatgpt_client = rig::providers::chatgpt::Client::builder()
            .api_key("test-access-token")
            .http_client(http_client.clone())
            .build()
            .expect("build client over the recording HTTP double");

        let client = ChatGptAgentClient {
            client: chatgpt_client,
            model: "test-model".to_string(),
            preamble: TEST_PREAMBLE.to_string(),
            params: InferenceParams {
                temperature: Some(0.4),
                top_p: Some(0.5),
                max_tokens: None,
            },
            executor: None,
            approval_tx: None,
        };

        let history = [ChatTurn::user("check gpu 0")];
        let err = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect_err("mutually exclusive temperature/top_p must be rejected");
        assert!(matches!(err, AgentError::Build(_)));
        assert!(err.to_string().contains("either temperature or top_p"));
        assert!(
            http_client.request_bodies().is_empty(),
            "complete() must reject before sending any request to the wire"
        );
    }

    /// Live round-trip against Anthropic's Claude API. NOT run in CI (network +
    /// a real key). Run with:
    /// `ANTHROPIC_API_KEY=… cargo test -p rocm-dash-tui --lib anthropic_round_trip -- --ignored --nocapture`
    #[tokio::test]
    #[ignore = "requires ANTHROPIC_API_KEY environment variable + network"]
    async fn anthropic_round_trip() {
        let key = std::env::var("ANTHROPIC_API_KEY").expect("set ANTHROPIC_API_KEY");
        let client = AnthropicAgentClient::new(
            LlmConfig {
                base_url: String::new(),
                model: String::new(),
                model_named: true,
                api_key: Some(key),
                auth_header: None,
            },
            InferenceParams::default(),
            None,
            None,
        )
        .expect("build anthropic client");
        let history = vec![ChatTurn::user("Reply with exactly: anthropic ok")];
        let reply = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("anthropic reply");
        assert!(!reply.is_empty());
    }

    /// Live no-key device-code round-trip against ChatGPT. NOT run in CI
    /// (interactive OAuth + network). Run with:
    /// `cargo test -p rocm-dash-tui --lib chatgpt_oauth_round_trip -- --ignored --nocapture`
    /// then complete the device login in a browser.
    #[tokio::test]
    #[ignore = "interactive ChatGPT OAuth device-code login + network"]
    async fn chatgpt_oauth_round_trip() {
        let client = ChatGptAgentClient::new(
            None,
            InferenceParams::default(),
            |url, code| {
                eprintln!("Sign in: open {url} and enter code {code}");
            },
            None,
            None,
        )
        .expect("build chatgpt oauth client");
        let history = vec![ChatTurn::user("Reply with exactly: oauth ok")];
        let reply = client
            .complete(&history, fixture_snapshot(), DISCARD_DELTAS)
            .await
            .expect("oauth reply");
        eprintln!("ChatGPT OAuth reply: {reply}");
        assert!(!reply.is_empty());
    }
}
